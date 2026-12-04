"""Authorized successor recording followed by a retryable, separate graph stage.

The successor Memory must already exist through the ordinary archive and
Memory path. This service never invents a Reflection or copies an old Memory.
"""
from __future__ import annotations

import sqlite3
import time
from contextlib import closing
from dataclasses import asdict
from pathlib import Path

from .graph_evidence import validate_graph_evidence
from .graph_loader import load_graph_input
from .graph_service import GraphService
from .knowledge_governance_query import read_verified_governance
from .knowledge_governance_write import _database, _read_database, _digest, _json, _now, _stored_json
from .knowledge_governance_write import _verify_review_source_snapshot
from .knowledge_governance_adjudication import (
    GovernanceAdjudicationService,
    _verified_history as _verified_adjudications,
)
from .knowledge_recovery_execution_models import (
    GovernanceRecoveryExecutionPlan, RecoveryApprovalCredential,
    RecoveryApprovalVerifier, RecoveryExecutionError, RecoveryExecutionRecord,
    VerifiedRecoveryApproval,
)
from .knowledge_recovery_execution_schema import RECOVERY_SCHEMA_VERSION, SCHEMA


def _plan_body(plan: GovernanceRecoveryExecutionPlan) -> dict:
    body = asdict(plan)
    for key in ("recovery_id", "plan_digest", "prepared_at"):
        body.pop(key)
    return body


def _successor_evidence(database: Path, memory_id: str, version: int):
    try:
        with closing(_read_database(database)) as db:
            latest = db.execute("SELECT MAX(version) FROM memory_versions WHERE memory_id=?",
                                (memory_id,)).fetchone()[0]
        if latest != version:
            raise RecoveryExecutionError("successor_version_changed")
        bundle = load_graph_input(database, memory_id, version=version)
        evidence = validate_graph_evidence(bundle, reflections_database=database)
    except RecoveryExecutionError:
        raise
    except Exception as error:
        raise RecoveryExecutionError("successor_evidence_unverifiable") from error
    if (bundle.memory_version.version != version
            or bundle.memory.source_scene_run_id is None
            or bundle.scene_run is None
            or bundle.scene_run.scene_run_id != bundle.memory.source_scene_run_id
            or evidence.scene is None or evidence.issues
            or len(evidence.authoritative_reflections) != 1
            or not evidence.authoritative_reflections[0].authority_verified
            or not evidence.authoritative_reflections[0].record_matched
            or evidence.authoritative_reflections[0].status != "verified"
            or len([fact for fact in evidence.experiment_facts
                    if fact.level == "result_recomputed" and fact.status == "completed"]) < 2):
        raise RecoveryExecutionError("successor_evidence_unverifiable")
    return bundle, evidence


def _observed_successor_graph(graph: GraphService,
                              plan: GovernanceRecoveryExecutionPlan) -> bool:
    """Check a linked observed experiment without using diagnostic hypotheses."""
    matches = {}
    truncated = False
    for relation_type, source_type, target_type in (
            ("EVALUATED_IN", "Strategy", "Experiment"),
            ("PRODUCED", "Experiment", "Outcome")):
        if relation_type not in plan.expected_relation_types:
            continue
        result = graph.query_governed_graph(
            memory_id=plan.successor_memory_id,
            memory_version=plan.successor_memory_version,
            relation_type=relation_type, status="observed", limit=100)
        if not result.governance_snapshot_verified:
            raise RecoveryExecutionError("successor_governance_unverifiable")
        truncated = truncated or result.total_verified > len(result.relations)
        matches[relation_type] = {
            relation.relation.target_entity_id if relation_type == "EVALUATED_IN"
            else relation.relation.source_entity_id
            for relation in result.relations
            if (relation.governance_state is None
                and relation.relation.memory_id == plan.successor_memory_id
                and relation.relation.memory_version == plan.successor_memory_version
                and relation.relation.status == "observed"
                and relation.relation.source_entity_type == source_type
                and relation.relation.target_entity_type == target_type
                and relation.relation.evidence_refs)
        }
    if set(matches) != set(plan.expected_relation_types):
        raise RecoveryExecutionError("recovery_relation_types_invalid")
    linked = bool(set.intersection(*matches.values()))
    if not linked and truncated:
        raise RecoveryExecutionError("successor_graph_query_window_exceeded")
    return linked


def _event_hash(seq: int, recovery_id: str, state: str, reason: str | None,
                created_at: str) -> str:
    return _digest((1, seq, recovery_id, state, reason, created_at))


def _schema_identity(db: sqlite3.Connection, instance_id: str) -> None:
    definitions = {row[0]: row[1] for row in db.execute(
        "SELECT name,sql FROM sqlite_master WHERE type IN ('table','trigger')")}
    for statement in SCHEMA:
        name = statement.split()[2]
        if definitions.get(name) != statement:
            raise RecoveryExecutionError("recovery_schema_unavailable")
    row = db.execute("SELECT schema_version,database_instance_id FROM knowledge_recovery_meta WHERE id=1").fetchone()
    if (row is None or row[0] != RECOVERY_SCHEMA_VERSION or row[1] != instance_id
            or db.execute("SELECT COUNT(*) FROM knowledge_recovery_meta").fetchone()[0] != 1):
        raise RecoveryExecutionError("recovery_schema_unavailable")


def _history(db: sqlite3.Connection, instance_id: str) -> tuple[RecoveryExecutionRecord, ...]:
    """Verify every immutable row and state event before returning any result."""
    try:
        _schema_identity(db, instance_id)
        rows = db.execute("SELECT * FROM knowledge_recovery_successions").fetchall()
        events = db.execute("SELECT * FROM knowledge_recovery_events ORDER BY event_seq").fetchall()
        by_id = {row["recovery_id"]: row for row in rows}
        if len(by_id) != len(rows) or len(events) < len(rows):
            raise RecoveryExecutionError("recovery_history_corrupt")
        adjudications = {r.adjudication_id: r for r in _verified_adjudications(db, instance_id)}
        last_seq = 0
        state_by_id = {}
        for event in events:
            seq, recovery_id, state, reason = (event["event_seq"], event["recovery_id"],
                                                event["state"], event["reason"])
            old = state_by_id.get(recovery_id)
            if (recovery_id not in by_id or type(seq) is not int or seq != last_seq + 1
                    or state not in ({"pending_graph"} if old is None else
                                     {"failed", "completed"} if old == "pending_graph" else
                                     {"pending_graph"} if old == "failed" else set())
                    or event["event_hash"] != _event_hash(seq, recovery_id, state, reason,
                                                          event["created_at"])):
                raise RecoveryExecutionError("recovery_history_corrupt")
            last_seq = seq
            state_by_id[recovery_id] = state
        if set(state_by_id) != set(by_id):
            raise RecoveryExecutionError("recovery_history_corrupt")
        sequence = db.execute("SELECT seq FROM sqlite_sequence WHERE name='knowledge_recovery_events'").fetchone()
        if sequence and sequence[0] != last_seq:
            raise RecoveryExecutionError("recovery_history_corrupt")
        result = []
        last_event = {e["recovery_id"]: e for e in events}
        for row in rows:
            plan_data = _stored_json(row["plan_json"])
            plan_data["expected_relation_types"] = tuple(plan_data["expected_relation_types"])
            plan = GovernanceRecoveryExecutionPlan(**plan_data)
            record_body = {key: row[key] for key in row.keys() if key != "record_hash"}
            adjudication = adjudications.get(plan.adjudication_id)
            if (plan.recovery_id != row["recovery_id"]
                    or plan.plan_digest != _digest(_plan_body(plan))
                    or plan.recovery_id != "recovery_" + plan.plan_digest
                    or _json(asdict(plan)) != row["plan_json"]
                    or row["record_hash"] != _digest(record_body)
                    or (row["original_memory_id"], row["original_memory_version"])
                       != (plan.original_memory_id, plan.original_memory_version)
                    or (row["successor_memory_id"], row["successor_memory_version"])
                       != (plan.successor_memory_id, plan.successor_memory_version)
                    or row["verified_evidence_digest"] != plan.verified_evidence_digest
                    or row["adjudication_id"] != plan.adjudication_id
                    or row["plan_digest"] != plan.plan_digest
                    or adjudication is None
                    or adjudication.adjudication_digest != plan.adjudication_digest
                    or adjudication.case.case_id != plan.case_id
                    or adjudication.case.case_digest != plan.case_digest
                    or adjudication.case.database_instance_id != plan.database_instance_id
                    or adjudication.case.source_governance_action_id != plan.source_governance_action_id
                    or (plan.original_memory_id, plan.original_memory_version)
                       not in adjudication.case.target_memory_versions
                    or adjudication.decision.decision != "confirm_conflict"):
                raise RecoveryExecutionError("recovery_history_corrupt")
            snapshot = _verify_review_source_snapshot(
                db, plan.source_governance_action_id, instance_id=instance_id)
            if snapshot is not None and snapshot.review_id != adjudication.case.original_review_id:
                raise RecoveryExecutionError("recovery_history_corrupt")
            event = last_event[plan.recovery_id]
            result.append(RecoveryExecutionRecord(plan.recovery_id, plan,
                          row["approval_id"], row["actor_id"], row["issuer"],
                          row["created_at"], event["state"], event["event_seq"],
                          event["reason"]))
        return tuple(result)
    except RecoveryExecutionError:
        raise
    except (sqlite3.Error, ValueError, TypeError, KeyError) as error:
        raise RecoveryExecutionError("recovery_history_corrupt") from error


class GovernanceRecoveryService:
    """Fail-closed recovery writer, with a separate graph completion stage."""

    def __init__(self, database: Path) -> None:
        self.database = Path(database)
        self._approval_verifier: RecoveryApprovalVerifier | None = None

    @classmethod
    def _from_trusted_application(cls, database: Path, verifier: RecoveryApprovalVerifier):
        if verifier is None or not callable(getattr(verifier, "verify", None)):
            raise TypeError("trusted recovery verifier required")
        service = cls(database)
        service._approval_verifier = verifier
        return service

    def initialize(self) -> str:
        with closing(_database(self.database)) as db:
            try:
                db.execute("BEGIN IMMEDIATE")
                snapshot = read_verified_governance(db)
                _verified_adjudications(db, snapshot.database_instance_id)
                exists = db.execute("SELECT 1 FROM sqlite_master WHERE name='knowledge_recovery_meta'").fetchone()
                if not exists:
                    for statement in SCHEMA:
                        db.execute(statement)
                    db.execute("INSERT INTO knowledge_recovery_meta VALUES (1,1,?)",
                               (snapshot.database_instance_id,))
                _history(db, snapshot.database_instance_id)
                db.commit()
                return snapshot.database_instance_id
            except BaseException:
                db.rollback()
                raise

    def prepare_recovery(self, *, adjudication_id: str, original_memory_id: str,
                         original_memory_version: int, successor_memory_id: str,
                         successor_memory_version: int, reason: str) -> GovernanceRecoveryExecutionPlan:
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("recovery reason required")
        with closing(_read_database(self.database)) as db:
            db.execute("BEGIN")
            snapshot = read_verified_governance(db)
            adjudications = _verified_adjudications(db, snapshot.database_instance_id)
            record = next((r for r in adjudications if r.adjudication_id == adjudication_id), None)
            if record is None or record.decision.decision != "confirm_conflict":
                raise RecoveryExecutionError("adjudication_not_confirmed")
            try:
                GovernanceAdjudicationService(self.database)._recheck_case(record.case, db)
            except Exception as error:
                raise RecoveryExecutionError("original_case_no_longer_verifiable") from error
            if ((original_memory_id, original_memory_version)
                    not in record.case.target_memory_versions):
                raise RecoveryExecutionError("original_target_mismatch")
            marker = snapshot.for_target(original_memory_id, original_memory_version)
            if marker.state != "conflict_flagged" or marker.action_id != record.case.source_governance_action_id:
                raise RecoveryExecutionError("original_governance_changed")
            old = db.execute("SELECT source_scene_run_id FROM memories WHERE memory_id=?",
                             (original_memory_id,)).fetchone()
            if old is None:
                raise RecoveryExecutionError("original_memory_missing")
            old_run = old[0]
            if snapshot.for_target(successor_memory_id, successor_memory_version).state is not None:
                raise RecoveryExecutionError("successor_governance_flagged")
            db.rollback()
        bundle, evidence = _successor_evidence(self.database, successor_memory_id,
                                               successor_memory_version)
        if (bundle.memory.memory_id == original_memory_id
                or bundle.memory.source_scene_run_id == old_run):
            raise RecoveryExecutionError("independent_scene_run_required")
        old_experiments = {experiment for claim in record.case.compared_claims
                           for experiment in claim.experiment_ids}
        if old_experiments & {fact.experiment_id for fact in evidence.experiment_facts}:
            raise RecoveryExecutionError("successor_experiment_not_independent")
        payload = dict(database_instance_id=record.case.database_instance_id,
                       adjudication_id=record.adjudication_id,
                       adjudication_digest=record.adjudication_digest,
                       case_id=record.case.case_id, case_digest=record.case.case_digest,
                       source_governance_action_id=record.case.source_governance_action_id,
                       original_memory_id=original_memory_id,
                       original_memory_version=original_memory_version,
                       successor_memory_id=successor_memory_id,
                       successor_memory_version=successor_memory_version,
                       successor_scene_run_id=bundle.memory.source_scene_run_id,
                       verified_evidence_digest=evidence.fingerprint, reason=reason.strip(),
                       expected_relation_types=("EVALUATED_IN", "PRODUCED"))
        digest = _digest(payload)
        return GovernanceRecoveryExecutionPlan("recovery_" + digest, digest,
                                               **payload, prepared_at=_now())

    def _approval(self, plan: GovernanceRecoveryExecutionPlan,
                  credential: RecoveryApprovalCredential) -> VerifiedRecoveryApproval:
        if self._approval_verifier is None:
            raise RecoveryExecutionError("approval_verifier_unconfigured")
        if not isinstance(credential, RecoveryApprovalCredential):
            raise RecoveryExecutionError("approval_invalid")
        try:
            claim = self._approval_verifier.verify(credential)
        except Exception as error:
            raise RecoveryExecutionError("approval_invalid") from error
        if (not isinstance(claim, VerifiedRecoveryApproval)
                or any(getattr(claim, name) != getattr(credential, name)
                       for name in VerifiedRecoveryApproval.__dataclass_fields__)
                or type(claim.issued_at) is not int or type(claim.expires_at) is not int
                or not claim.issued_at <= time.time() < claim.expires_at):
            raise RecoveryExecutionError("approval_expired_or_invalid")
        if (claim.plan_digest != plan.plan_digest
                or claim.database_instance_id != plan.database_instance_id
                or (claim.original_memory_id, claim.original_memory_version)
                   != (plan.original_memory_id, plan.original_memory_version)
                or (claim.successor_memory_id, claim.successor_memory_version)
                   != (plan.successor_memory_id, plan.successor_memory_version)
                or "recovery:commit" not in claim.scopes):
            raise RecoveryExecutionError("approval_scope_denied")
        return claim

    @staticmethod
    def _append_event(db: sqlite3.Connection, recovery_id: str,
                      state: str, reason: str | None) -> None:
        last = db.execute("SELECT seq FROM sqlite_sequence WHERE name='knowledge_recovery_events'").fetchone()
        seq = (last[0] if last else 0) + 1
        now = _now()
        db.execute("INSERT INTO knowledge_recovery_events VALUES (?,?,?,?,?,?)",
                   (seq, recovery_id, state, reason, now,
                    _event_hash(seq, recovery_id, state, reason, now)))

    def commit_recovery(self, plan: GovernanceRecoveryExecutionPlan,
                        approval: RecoveryApprovalCredential) -> RecoveryExecutionRecord:
        if not isinstance(plan, GovernanceRecoveryExecutionPlan) or plan.plan_digest != _digest(_plan_body(plan)):
            raise RecoveryExecutionError("recovery_plan_mismatch")
        claim = self._approval(plan, approval)
        try:
            with closing(_database(self.database)) as db:
                try:
                    db.execute("BEGIN IMMEDIATE")
                    snapshot = read_verified_governance(db)
                    if snapshot.database_instance_id != plan.database_instance_id:
                        raise RecoveryExecutionError("database_instance_mismatch")
                    history = _history(db, snapshot.database_instance_id)
                    prior = next((r for r in history if r.recovery_id == plan.recovery_id), None)
                    if prior:
                        if prior.approval_id == claim.approval_id:
                            db.commit()
                            return prior
                        raise RecoveryExecutionError("recovery_identity_conflict")
                    if any(r.approval_id == claim.approval_id for r in history):
                        raise RecoveryExecutionError("approval_replay")
                    fresh = self.prepare_recovery(
                        adjudication_id=plan.adjudication_id,
                        original_memory_id=plan.original_memory_id,
                        original_memory_version=plan.original_memory_version,
                        successor_memory_id=plan.successor_memory_id,
                        successor_memory_version=plan.successor_memory_version,
                        reason=plan.reason)
                    if fresh.plan_digest != plan.plan_digest:
                        raise RecoveryExecutionError("recovery_plan_stale")
                    if time.time() >= claim.expires_at:
                        raise RecoveryExecutionError("approval_expired_or_invalid")
                    created = _now()
                    values = dict(recovery_id=plan.recovery_id,
                                  original_memory_id=plan.original_memory_id,
                                  original_memory_version=plan.original_memory_version,
                                  successor_memory_id=plan.successor_memory_id,
                                  successor_memory_version=plan.successor_memory_version,
                                  adjudication_id=plan.adjudication_id,
                                  plan_digest=plan.plan_digest,
                                  verified_evidence_digest=plan.verified_evidence_digest,
                                  approval_id=claim.approval_id, actor_id=claim.actor_id,
                                  issuer=claim.issuer, plan_json=_json(asdict(plan)),
                                  created_at=created)
                    values["record_hash"] = _digest(values)
                    columns = tuple(values)
                    db.execute("INSERT INTO knowledge_recovery_successions (" + ",".join(columns) + ") VALUES ("
                               + ",".join("?" for _ in columns) + ")",
                               tuple(values[name] for name in columns))
                    self._append_event(db, plan.recovery_id, "pending_graph", None)
                    result = next(r for r in _history(db, snapshot.database_instance_id)
                                  if r.recovery_id == plan.recovery_id)
                    db.commit()
                    return result
                except BaseException:
                    db.rollback()
                    raise
        except RecoveryExecutionError:
            raise
        except sqlite3.Error as error:
            raise RecoveryExecutionError("recovery_database_busy" if "locked" in str(error).lower()
                                         else "recovery_storage_failed") from error

    def get_recovery_record(self, recovery_id: str) -> RecoveryExecutionRecord | None:
        with closing(_read_database(self.database)) as db:
            db.execute("BEGIN")
            snapshot = read_verified_governance(db)
            return next((r for r in _history(db, snapshot.database_instance_id)
                         if r.recovery_id == recovery_id), None)

    def get_successor(self, original_memory_id: str,
                      original_memory_version: int) -> tuple[RecoveryExecutionRecord, ...]:
        with closing(_read_database(self.database)) as db:
            db.execute("BEGIN")
            snapshot = read_verified_governance(db)
            return tuple(r for r in _history(db, snapshot.database_instance_id)
                         if (r.plan.original_memory_id, r.plan.original_memory_version)
                         == (original_memory_id, original_memory_version))

    def run_graph_build(self, recovery_id: str, provider) -> RecoveryExecutionRecord:
        record = self.get_recovery_record(recovery_id)
        if record is None:
            raise RecoveryExecutionError("recovery_not_found")
        if record.status == "completed":
            return record
        if record.status not in {"pending_graph", "failed"}:
            raise RecoveryExecutionError("recovery_status_invalid")
        try:
            fresh = self.prepare_recovery(
                adjudication_id=record.plan.adjudication_id,
                original_memory_id=record.plan.original_memory_id,
                original_memory_version=record.plan.original_memory_version,
                successor_memory_id=record.plan.successor_memory_id,
                successor_memory_version=record.plan.successor_memory_version,
                reason=record.plan.reason)
            if fresh.plan_digest != record.plan.plan_digest:
                raise RecoveryExecutionError("recovery_plan_stale")
            graph = GraphService(self.database)
            bundle, evidence = _successor_evidence(
                self.database, record.plan.successor_memory_id,
                record.plan.successor_memory_version)
            if (bundle.memory.source_scene_run_id != record.plan.successor_scene_run_id
                    or evidence.fingerprint != record.plan.verified_evidence_digest):
                raise RecoveryExecutionError("successor_evidence_changed")
            if not _observed_successor_graph(graph, record.plan):
                build = graph.build_memory_graph(
                    record.plan.successor_memory_id, provider, force_reextract=True)
                if (build.status != "completed"
                        and not (build.status == "skipped" and build.error_code == "already_built")):
                    raise RecoveryExecutionError("successor_graph_build_failed")
            if not _observed_successor_graph(graph, record.plan):
                raise RecoveryExecutionError("successor_graph_not_visible")
            target_status, reason = "completed", None
        except Exception as error:
            target_status = "failed"
            reason = error.code if isinstance(error, RecoveryExecutionError) else type(error).__name__
        with closing(_database(self.database)) as db:
            try:
                db.execute("BEGIN IMMEDIATE")
                snapshot = read_verified_governance(db)
                current = next((r for r in _history(db, snapshot.database_instance_id)
                                if r.recovery_id == recovery_id), None)
                if current is None:
                    raise RecoveryExecutionError("recovery_not_found")
                if current.status == "completed":
                    db.commit()
                    return current
                if target_status == "completed":
                    fresh = self.prepare_recovery(
                        adjudication_id=current.plan.adjudication_id,
                        original_memory_id=current.plan.original_memory_id,
                        original_memory_version=current.plan.original_memory_version,
                        successor_memory_id=current.plan.successor_memory_id,
                        successor_memory_version=current.plan.successor_memory_version,
                        reason=current.plan.reason)
                    if fresh.plan_digest != current.plan.plan_digest:
                        raise RecoveryExecutionError("recovery_plan_stale")
                    _, fresh_evidence = _successor_evidence(
                        self.database, current.plan.successor_memory_id,
                        current.plan.successor_memory_version)
                    if fresh_evidence.fingerprint != current.plan.verified_evidence_digest:
                        raise RecoveryExecutionError("successor_evidence_changed")
                    if not _observed_successor_graph(GraphService(self.database), current.plan):
                        raise RecoveryExecutionError("successor_graph_not_visible")
                if current.status == "failed":
                    self._append_event(db, recovery_id, "pending_graph", "retry")
                self._append_event(db, recovery_id, target_status, reason)
                result = next(r for r in _history(db, snapshot.database_instance_id)
                              if r.recovery_id == recovery_id)
                db.commit()
                return result
            except BaseException:
                db.rollback()
                raise
