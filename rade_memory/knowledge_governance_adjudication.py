"""Human adjudication ledger; it never changes governance or knowledge state.

The default service cannot commit. A deployment must supply an independently
trusted approval verifier through its composition boundary. Hashes detect
inconsistent SQLite history; they are not signatures or trusted timestamps.
"""

from __future__ import annotations

import json
import re
import sqlite3
import time
from contextlib import closing
from dataclasses import asdict, replace
from pathlib import Path

from .knowledge_conflict_models import KnowledgeClaimSource, StrategyProfile, TrustedStructuredClaim
from .knowledge_governance import KnowledgeGovernanceService
from .knowledge_governance_query import read_verified_governance
from .knowledge_governance_write import (
    _database, _digest, _json, _meta, _now, _read_database,
    _stored_json, _verify_action_history, _verify_review_source_snapshot,
)
from .knowledge_governance_write_models import GovernanceWriteError, GovernanceTarget
from .knowledge_governance_adjudication_models import (
    DECISIONS, VERDICT_DECISIONS, AdjudicationApprovalCredential,
    AdjudicationApprovalVerifier, AdjudicationError, GovernanceAdjudicationCase,
    GovernanceAdjudicationDecision, GovernanceAdjudicationPlan,
    GovernanceAdjudicationRecord, VerifiedAdjudicationApproval,
)
from .knowledge_governance_adjudication_schema import (
    ADJUDICATION_SCHEMA_VERSION, SCHEMA, STRUCTURES,
)
from .knowledge_governance_recovery_models import GovernanceRecoveryPlan
from .migrations import SCHEMA_VERSION, current_schema_version


def _case_payload(case: GovernanceAdjudicationCase) -> dict:
    data = asdict(case)
    for name in ("case_id", "case_digest", "prepared_at"):
        data.pop(name)
    return data


def _recovery_payload(plan: GovernanceRecoveryPlan) -> dict:
    data = asdict(plan)
    for name in ("recovery_plan_id", "recovery_plan_digest", "created_at"):
        data.pop(name)
    return data


def _plan_payload(plan: GovernanceAdjudicationPlan) -> dict:
    return {
        "case_digest": plan.case.case_digest,
        "database_instance_id": plan.database_instance_id,
        "target_memory_versions": plan.target_memory_versions,
        "decision": asdict(plan.decision),
        "recovery_plan_digest": (plan.recovery_plan.recovery_plan_digest
                                  if plan.recovery_plan else None),
        "integrity_version": plan.integrity_version,
    }


def _case_from_json(value: dict) -> GovernanceAdjudicationCase:
    data = dict(value)
    claims = []
    for original in data["compared_claims"]:
        claim = dict(original)
        for name in ("reference_profile", "alternative_profile"):
            claim[name] = StrategyProfile(**claim[name])
        for name in ("experiment_ids", "source_refs"):
            claim[name] = tuple(tuple(x) if isinstance(x, list) else x for x in claim[name])
        claims.append(TrustedStructuredClaim(**claim))
    data["compared_claims"] = tuple(claims)
    for name in ("source_governance_event_sequences", "target_governance_states",
                 "reason_codes", "trusted_claim_ids", "source_fingerprints"):
        data[name] = tuple(data[name])
    for name in ("target_memory_versions", "evidence_refs"):
        data[name] = tuple(tuple(item) for item in data[name])
    return GovernanceAdjudicationCase(**data)


def _recovery_from_json(value: dict | None) -> GovernanceRecoveryPlan | None:
    if value is None:
        return None
    data = dict(value)
    data["proposed_evidence_refs"] = tuple(tuple(x) for x in data["proposed_evidence_refs"])
    data["source_fingerprints"] = tuple(data["source_fingerprints"])
    return GovernanceRecoveryPlan(**data)


def _plan_from_json(value: dict) -> GovernanceAdjudicationPlan:
    data = dict(value)
    data["case"] = _case_from_json(data["case"])
    decision = dict(data["decision"])
    decision["supporting_evidence_refs"] = tuple(tuple(x) for x in decision["supporting_evidence_refs"])
    data["decision"] = GovernanceAdjudicationDecision(**decision)
    data["recovery_plan"] = _recovery_from_json(data["recovery_plan"])
    data["target_memory_versions"] = tuple(tuple(x) for x in data["target_memory_versions"])
    return GovernanceAdjudicationPlan(**data)


def _event_body(seq: int, adjudication_id: str, case_id: str, decision: str,
                instance_id: str, created_at: str) -> tuple:
    return (1, seq, adjudication_id, case_id, decision, instance_id, created_at)


_RECORD_COLUMNS = (
    "adjudication_id", "adjudication_digest", "database_instance_id", "case_id",
    "case_digest", "source_governance_action_id",
    "source_governance_event_sequences_json", "original_review_id",
    "original_assessment_id", "current_review_id", "current_assessment_id",
    "policy_version", "target_memory_versions_json", "decision", "rationale",
    "source_fingerprints_json", "trusted_claim_ids_json", "evidence_refs_json",
    "recovery_plan_json", "plan_json", "approval_id", "actor_id", "issuer",
    "committed_at", "event_hash", "integrity_version",
)


def _record_hash(row: dict | sqlite3.Row) -> str:
    return _digest({name: row[name] for name in _RECORD_COLUMNS})


def _schema_identity(db: sqlite3.Connection, instance_id: str) -> None:
    try:
        definitions = {row[0]: row[1] for row in db.execute(
            "SELECT name,sql FROM sqlite_master WHERE type IN ('table','trigger')")}
        names = set(definitions)
        if not STRUCTURES.issubset(names):
            raise AdjudicationError("adjudication_schema_unavailable")
        for statement in SCHEMA:
            name = statement.split()[2]
            if definitions.get(name) != statement:
                raise AdjudicationError("adjudication_schema_incomplete")
        row = db.execute("SELECT schema_version,database_instance_id FROM knowledge_governance_adjudication_meta WHERE id=1").fetchone()
        if row is None or row[0] != ADJUDICATION_SCHEMA_VERSION:
            raise AdjudicationError("adjudication_schema_unavailable")
        if row[1] != instance_id:
            raise AdjudicationError("database_instance_mismatch")
        if db.execute("SELECT COUNT(*) FROM knowledge_governance_adjudication_meta").fetchone()[0] != 1:
            raise AdjudicationError("adjudication_history_corrupt")
    except sqlite3.Error as error:
        raise AdjudicationError("adjudication_schema_unavailable") from error


def _verified_history(db: sqlite3.Connection, instance_id: str) -> tuple[GovernanceAdjudicationRecord, ...]:
    """Verify every adjudication and event, including unrelated older rows."""
    _schema_identity(db, instance_id)
    try:
        rows = db.execute("SELECT * FROM knowledge_governance_adjudications ORDER BY committed_at,adjudication_id").fetchall()
        events = db.execute("SELECT * FROM knowledge_governance_adjudication_events ORDER BY event_seq").fetchall()
        if len(rows) != len(events):
            raise AdjudicationError("adjudication_history_corrupt")
        by_id = {row["adjudication_id"]: row for row in rows}
        if len(by_id) != len(rows):
            raise AdjudicationError("adjudication_history_corrupt")
        seen = set()
        records = []
        last_seq = 0
        for event in events:
            seq = event["event_seq"]
            row = by_id.get(event["adjudication_id"])
            if (row is None or seq <= last_seq or type(seq) is not int
                    or event["integrity_version"] != 1 or row["integrity_version"] != 1
                    or event["database_instance_id"] != instance_id
                    or row["database_instance_id"] != instance_id
                    or event["case_id"] != row["case_id"]
                    or event["decision"] != row["decision"]
                    or event["created_at"] != row["committed_at"]):
                raise AdjudicationError("adjudication_history_corrupt")
            last_seq = seq
            body = _event_body(seq, row["adjudication_id"], row["case_id"],
                               row["decision"], instance_id, row["committed_at"])
            event_hash = _digest(body)
            if (event["event_hash"] != event_hash
                    or event["event_id"] != "adjudication_event_" + event_hash
                    or row["event_hash"] != event_hash
                    or row["record_hash"] != _record_hash(row)):
                raise AdjudicationError("adjudication_history_corrupt")
            plan = _plan_from_json(_stored_json(row["plan_json"]))
            if (_json(asdict(plan)) != row["plan_json"]
                    or plan.adjudication_digest != _digest(_plan_payload(plan))
                    or plan.adjudication_id != row["adjudication_id"]
                    or row["adjudication_digest"] != plan.adjudication_digest
                    or plan.case.case_digest != _digest(_case_payload(plan.case))
                    or plan.case.case_id != row["case_id"]
                    or plan.case.case_digest != row["case_digest"]
                    or plan.case.database_instance_id != instance_id
                    or row["source_governance_action_id"] != plan.case.source_governance_action_id
                    or _stored_json(row["source_governance_event_sequences_json"]) != list(plan.case.source_governance_event_sequences)
                    or row["original_review_id"] != plan.case.original_review_id
                    or row["original_assessment_id"] != plan.case.original_assessment_id
                    or row["current_review_id"] != plan.case.current_review_id
                    or row["current_assessment_id"] != plan.case.current_assessment_id
                    or row["policy_version"] != plan.case.policy_version
                    or _stored_json(row["target_memory_versions_json"]) != [list(x) for x in plan.target_memory_versions]
                    or row["decision"] != plan.decision.decision
                    or row["rationale"] != plan.decision.rationale
                    or _stored_json(row["source_fingerprints_json"]) != list(plan.case.source_fingerprints)
                    or _stored_json(row["trusted_claim_ids_json"]) != list(plan.case.trusted_claim_ids)
                    or _stored_json(row["evidence_refs_json"]) != [list(x) for x in plan.decision.supporting_evidence_refs]
                    or _stored_json(row["recovery_plan_json"]) != (json.loads(_json(asdict(plan.recovery_plan))) if plan.recovery_plan else None)):
                raise AdjudicationError("adjudication_history_corrupt")
            if plan.recovery_plan is not None and plan.recovery_plan.recovery_plan_digest != _digest(_recovery_payload(plan.recovery_plan)):
                raise AdjudicationError("adjudication_history_corrupt")
            source_action, source_events = _verify_action_history(
                db, plan.case.source_governance_action_id, instance_id=instance_id)
            if (source_action is None
                    or source_action.integrity_version != 2
                    or tuple(item["event_seq"] for item in source_events)
                       != plan.case.source_governance_event_sequences
                    or tuple((mid, ver) for mid, ver, _ in source_action.target_states)
                       != plan.case.target_memory_versions):
                raise AdjudicationError("adjudication_history_corrupt")
            key = (plan.case.case_digest, row["approval_id"])
            if key in seen:
                raise AdjudicationError("adjudication_history_corrupt")
            seen.add(key)
            records.append(GovernanceAdjudicationRecord(
                row["adjudication_id"], row["adjudication_digest"], plan.case,
                plan.decision, plan.recovery_plan, row["approval_id"], row["actor_id"],
                row["issuer"], row["committed_at"], seq))
        return tuple(records)
    except AdjudicationError:
        raise
    except (ValueError, TypeError, KeyError, sqlite3.Error, json.JSONDecodeError) as error:
        raise AdjudicationError("adjudication_history_corrupt") from error


class GovernanceAdjudicationService:
    """Default-closed adjudication service over one existing authority SQLite file."""

    def __init__(self, database: Path) -> None:
        self.database = Path(database)
        self._approval_verifier: AdjudicationApprovalVerifier | None = None

    @classmethod
    def _from_trusted_application(cls, database: Path,
                                  verifier: AdjudicationApprovalVerifier):
        if verifier is None or not callable(getattr(verifier, "verify", None)):
            raise TypeError("trusted adjudication verifier required")
        service = cls(database)
        service._approval_verifier = verifier
        return service

    @property
    def production_adjudication_enabled(self) -> bool:
        return self._approval_verifier is not None

    def initialize(self) -> str:
        if current_schema_version(self.database) != SCHEMA_VERSION:
            raise AdjudicationError("domain_schema_unavailable")
        with closing(_database(self.database)) as db:
            try:
                db.execute("BEGIN IMMEDIATE")
                snapshot = read_verified_governance(db)
                present = db.execute("SELECT 1 FROM sqlite_master WHERE name='knowledge_governance_adjudication_meta'").fetchone()
                if not present:
                    for statement in SCHEMA:
                        db.execute(statement)
                    db.execute("INSERT INTO knowledge_governance_adjudication_meta VALUES (1,1,?)",
                               (snapshot.database_instance_id,))
                _verified_history(db, snapshot.database_instance_id)
                db.commit()
                return snapshot.database_instance_id
            except BaseException:
                db.rollback()
                raise

    def _fresh_case(self, db: sqlite3.Connection, memory_id: str,
                    memory_version: int) -> GovernanceAdjudicationCase:
        snapshot = read_verified_governance(db)
        marker = snapshot.for_target(memory_id, memory_version)
        if marker.state not in {"needs_review", "conflict_flagged"} or marker.action_id is None:
            raise AdjudicationError("adjudication_target_unflagged")
        result, events = _verify_action_history(db, marker.action_id,
                                                 instance_id=snapshot.database_instance_id)
        if result is None or result.integrity_version != 2:
            raise AdjudicationError("legacy_event_sequence_unbound")
        row = db.execute("SELECT * FROM knowledge_governance_actions WHERE action_id=?",
                         (marker.action_id,)).fetchone()
        targets = tuple(GovernanceTarget(**item) for item in _stored_json(row["targets_json"]))
        target_pairs = tuple((item.memory_id, item.memory_version) for item in targets)
        if not target_pairs or (memory_id, memory_version) not in target_pairs:
            raise AdjudicationError("stale_adjudication_case")
        states = []
        for target, event in zip(targets, events):
            current = snapshot.for_target(target.memory_id, target.memory_version)
            if current.action_id != marker.action_id or current.event_seq != event["event_seq"]:
                raise AdjudicationError("stale_adjudication_case")
            if current.state != event["new_state"]:
                raise AdjudicationError("stale_adjudication_case")
            states.append(current.state)
        original_review = _verify_review_source_snapshot(
            db, marker.action_id, instance_id=snapshot.database_instance_id)
        if original_review is not None:
            if (original_review.review_id != row["review_id"]
                    or original_review.assessment_id != row["assessment_id"]):
                raise AdjudicationError("review_source_snapshot_mismatch")
            source_pairs = original_review.memory_versions
        else:
            # Pre-5D.5 actions have no source snapshot. The old target-only
            # reconstruction remains fail-closed unless it reproduces the IDs.
            source_pairs = target_pairs
        sources = tuple(KnowledgeClaimSource(*pair) for pair in source_pairs)
        review = KnowledgeGovernanceService(self.database).review_conflict(sources)
        if review.verdict == "unverifiable":
            raise AdjudicationError("current_evidence_unverifiable")
        # A snapshot supplies the original complete input set. Legacy actions
        # are accepted only when their target-only set reproduces the IDs.
        if review.review_id != row["review_id"]:
            raise AdjudicationError("original_review_sources_unrecoverable")
        if review.assessment_id != row["assessment_id"]:
            raise AdjudicationError("stale_adjudication_case")
        if not review.compared_claims:
            raise AdjudicationError("insufficient_evidence_no_authoritative_target")
        actual_targets = tuple(sorted(
            (claim.memory_id, claim.memory_version, claim.reflection_id,
             claim.source_fingerprint) for claim in review.compared_claims))
        if actual_targets != tuple((t.memory_id, t.memory_version, t.reflection_id,
                                    t.source_fingerprint) for t in targets):
            raise AdjudicationError("stale_adjudication_case")
        for target in targets:
            current_version = db.execute("SELECT MAX(version) FROM memory_versions WHERE memory_id=?",
                                         (target.memory_id,)).fetchone()[0]
            reflection = db.execute("SELECT source_reflection_id FROM memories WHERE memory_id=?",
                                    (target.memory_id,)).fetchone()
            if current_version != target.memory_version or reflection is None or reflection[0] != target.reflection_id:
                raise AdjudicationError("stale_adjudication_case")
        refs = tuple(sorted({ref for claim in review.compared_claims for ref in claim.source_refs}))
        payload = dict(
            database_instance_id=snapshot.database_instance_id,
            governance_schema_version=snapshot.governance_schema_version,
            source_governance_action_id=marker.action_id,
            source_governance_event_sequences=tuple(event["event_seq"] for event in events),
            target_memory_versions=target_pairs,
            target_governance_states=tuple(states),
            original_review_id=row["review_id"],
            original_assessment_id=row["assessment_id"],
            current_review_id=review.review_id,
            current_assessment_id=review.assessment_id,
            policy_version=review.policy_version,
            current_verdict=review.verdict,
            reason_codes=review.reason_codes,
            trusted_claim_ids=review.claim_ids,
            source_fingerprints=review.source_fingerprints,
            evidence_refs=refs,
            compared_claims=review.compared_claims,
        )
        skeleton = GovernanceAdjudicationCase("case_" + "0" * 64, "0" * 64,
                                              **payload, prepared_at=_now())
        digest = _digest(_case_payload(skeleton))
        return replace(skeleton, case_id="case_" + digest, case_digest=digest)

    def prepare_case(self, memory_id: str, memory_version: int) -> GovernanceAdjudicationCase:
        if not isinstance(memory_id, str) or not memory_id.strip() or type(memory_version) is not int or memory_version < 1:
            raise ValueError("valid memory_id and positive memory_version required")
        if current_schema_version(self.database) != SCHEMA_VERSION:
            raise AdjudicationError("domain_schema_unavailable")
        with closing(_read_database(self.database)) as db:
            db.execute("BEGIN")
            try:
                result = self._fresh_case(db, memory_id, memory_version)
                return result
            except GovernanceWriteError as error:
                raise AdjudicationError(error.code) from error
            finally:
                db.rollback()

    def _recheck_case(self, case: GovernanceAdjudicationCase, db: sqlite3.Connection | None = None) -> None:
        if not isinstance(case, GovernanceAdjudicationCase) or case.case_digest != _digest(_case_payload(case)):
            raise AdjudicationError("case_digest_mismatch")
        if db is None:
            fresh = self.prepare_case(*case.target_memory_versions[0])
        else:
            fresh = self._fresh_case(db, *case.target_memory_versions[0])
        if fresh.case_digest != case.case_digest:
            raise AdjudicationError("stale_adjudication_case")

    def prepare_recovery_plan(self, case: GovernanceAdjudicationCase, *,
                              memory_id: str, memory_version: int,
                              proposed_content: str,
                              proposed_evidence_refs: tuple[tuple[str, str], ...],
                              proposed_change_reason: str,
                              recovery_rationale: str) -> GovernanceRecoveryPlan:
        self._recheck_case(case)
        if (memory_id, memory_version) not in case.target_memory_versions:
            raise AdjudicationError("recovery_target_mismatch")
        if not isinstance(proposed_content, str) or not proposed_content.strip() or len(proposed_content.encode("utf-8")) > 65536:
            raise ValueError("proposed content must be nonempty and at most 64 KiB")
        if not proposed_change_reason.strip() or not recovery_rationale.strip():
            raise ValueError("recovery reason required")
        refs = tuple(sorted(set(proposed_evidence_refs)))
        target_claim = next((claim for claim in case.compared_claims
                             if (claim.memory_id, claim.memory_version)
                             == (memory_id, memory_version)), None)
        if (target_claim is None or not refs
                or not set(refs).issubset(target_claim.source_refs)):
            raise AdjudicationError("recovery_evidence_untrusted")
        with closing(_read_database(self.database)) as db:
            db.execute("BEGIN")
            self._recheck_case(case, db)
            current = db.execute("SELECT MAX(version) FROM memory_versions WHERE memory_id=?",
                                 (memory_id,)).fetchone()[0]
            if current != memory_version:
                raise AdjudicationError("stale_adjudication_case")
        payload = dict(case_id=case.case_id, database_instance_id=case.database_instance_id,
                       original_memory_id=memory_id, original_memory_version=memory_version,
                       source_governance_action_id=case.source_governance_action_id,
                       proposed_content=proposed_content,
                       proposed_evidence_refs=refs,
                       source_fingerprints=case.source_fingerprints,
                       proposed_change_reason=proposed_change_reason,
                       expected_next_version=current + 1,
                       recovery_rationale=recovery_rationale, write_permitted=False)
        digest = _digest(payload)
        return GovernanceRecoveryPlan("recovery_" + digest, digest, **payload,
                                      created_at=_now())

    def prepare_decision(self, case: GovernanceAdjudicationCase, decision: str,
                         rationale: str, supporting_evidence_refs: tuple[tuple[str, str], ...] = (),
                         recovery_plan: GovernanceRecoveryPlan | None = None) -> GovernanceAdjudicationPlan:
        self._recheck_case(case)
        if decision not in DECISIONS:
            raise ValueError("unsupported adjudication decision")
        if decision == "propose_superseding_version":
            if recovery_plan is None:
                raise AdjudicationError("recovery_plan_required")
            if (recovery_plan.case_id != case.case_id
                    or recovery_plan.database_instance_id != case.database_instance_id
                    or recovery_plan.recovery_plan_digest != _digest(_recovery_payload(recovery_plan))):
                raise AdjudicationError("recovery_plan_mismatch")
            if recovery_plan.proposed_evidence_refs and not set(recovery_plan.proposed_evidence_refs).issubset(case.evidence_refs):
                raise AdjudicationError("recovery_evidence_untrusted")
        elif recovery_plan is not None:
            raise AdjudicationError("unexpected_recovery_plan")
        if decision != "propose_superseding_version" and VERDICT_DECISIONS.get(case.current_verdict) != decision:
            raise AdjudicationError("decision_verdict_mismatch")
        refs = tuple(sorted(set(supporting_evidence_refs)))
        if not set(refs).issubset(case.evidence_refs):
            raise AdjudicationError("adjudication_evidence_untrusted")
        choice = GovernanceAdjudicationDecision(decision, rationale.strip(), refs)
        skeleton = GovernanceAdjudicationPlan("adjudication_" + "0" * 64, "0" * 64,
                                              case, choice, recovery_plan,
                                              case.database_instance_id,
                                              case.target_memory_versions, _now())
        digest = _digest(_plan_payload(skeleton))
        return replace(skeleton, adjudication_id="adjudication_" + digest,
                       adjudication_digest=digest)

    def _approval(self, plan: GovernanceAdjudicationPlan,
                  credential: AdjudicationApprovalCredential) -> VerifiedAdjudicationApproval:
        if self._approval_verifier is None:
            raise AdjudicationError("approval_verifier_unconfigured")
        if not isinstance(credential, AdjudicationApprovalCredential):
            raise AdjudicationError("approval_invalid")
        try:
            claim = self._approval_verifier.verify(credential)
        except Exception as error:
            raise AdjudicationError("approval_invalid") from error
        if not isinstance(claim, VerifiedAdjudicationApproval):
            raise AdjudicationError("approval_invalid")
        for name in VerifiedAdjudicationApproval.__dataclass_fields__:
            if getattr(claim, name) != getattr(credential, name):
                raise AdjudicationError("approval_claim_mismatch")
        if (not all(isinstance(getattr(claim, name), str) and getattr(claim, name)
                    for name in ("issuer", "approval_id", "actor_id", "nonce", "key_id"))
                or type(claim.issued_at) is not int or type(claim.expires_at) is not int
                or not claim.issued_at <= time.time() < claim.expires_at):
            raise AdjudicationError("approval_expired_or_invalid")
        if (claim.adjudication_digest != plan.adjudication_digest
                or claim.database_instance_id != plan.database_instance_id
                or claim.case_id != plan.case.case_id
                or claim.case_digest != plan.case.case_digest
                or claim.decision != plan.decision.decision):
            raise AdjudicationError("approval_plan_mismatch")
        if (claim.target_memory_versions != plan.target_memory_versions
                or "decision:" + plan.decision.decision not in claim.scopes
                or any("memory:" + mid + ":" + str(ver) not in claim.scopes
                       for mid, ver in plan.target_memory_versions)):
            raise AdjudicationError("approval_scope_denied")
        return claim

    def commit_adjudication(self, plan: GovernanceAdjudicationPlan,
                            approval: AdjudicationApprovalCredential) -> GovernanceAdjudicationRecord:
        if self._approval_verifier is None:
            raise AdjudicationError("approval_verifier_unconfigured")
        if not isinstance(plan, GovernanceAdjudicationPlan) or plan.adjudication_digest != _digest(_plan_payload(plan)):
            raise AdjudicationError("adjudication_digest_mismatch")
        if plan.case.case_digest != _digest(_case_payload(plan.case)):
            raise AdjudicationError("case_digest_mismatch")
        claim = self._approval(plan, approval)
        try:
            with closing(_database(self.database)) as db:
                try:
                    db.execute("BEGIN IMMEDIATE")
                    snapshot = read_verified_governance(db)
                    if snapshot.database_instance_id != plan.database_instance_id:
                        raise AdjudicationError("database_instance_mismatch")
                    records = _verified_history(db, snapshot.database_instance_id)
                    prior = next((r for r in records if r.adjudication_id == plan.adjudication_id), None)
                    if prior is not None:
                        if (prior.approval_id == claim.approval_id and prior.actor_id == claim.actor_id
                                and prior.issuer == claim.issuer):
                            db.commit()
                            return replace(prior, action_status="already_committed")
                        raise AdjudicationError("adjudication_identity_conflict")
                    if any(r.approval_id == claim.approval_id for r in records):
                        raise AdjudicationError("approval_replay")
                    if any(r.case.case_digest == plan.case.case_digest for r in records):
                        raise AdjudicationError("case_already_adjudicated")
                    self._recheck_case(plan.case, db)
                    if VERDICT_DECISIONS.get(plan.case.current_verdict) != plan.decision.decision and plan.decision.decision != "propose_superseding_version":
                        raise AdjudicationError("decision_verdict_mismatch")
                    if plan.recovery_plan is not None:
                        if plan.recovery_plan.recovery_plan_digest != _digest(_recovery_payload(plan.recovery_plan)):
                            raise AdjudicationError("recovery_plan_mismatch")
                        if plan.recovery_plan.case_id != plan.case.case_id:
                            raise AdjudicationError("recovery_plan_mismatch")
                        next_version = db.execute("SELECT MAX(version)+1 FROM memory_versions WHERE memory_id=?",
                                                  (plan.recovery_plan.original_memory_id,)).fetchone()[0]
                        if next_version != plan.recovery_plan.expected_next_version:
                            raise AdjudicationError("stale_adjudication_case")
                    if time.time() >= claim.expires_at:
                        raise AdjudicationError("approval_expired_or_invalid")
                    seq_row = db.execute("SELECT seq FROM sqlite_sequence WHERE name='knowledge_governance_adjudication_events'").fetchone()
                    highest = db.execute("SELECT MAX(event_seq) FROM knowledge_governance_adjudication_events").fetchone()[0]
                    seq = max(seq_row[0] if seq_row else 0, highest or 0) + 1
                    committed = _now()
                    event_hash = _digest(_event_body(seq, plan.adjudication_id, plan.case.case_id,
                                                     plan.decision.decision,
                                                     plan.database_instance_id, committed))
                    values = dict(
                        adjudication_id=plan.adjudication_id,
                        adjudication_digest=plan.adjudication_digest,
                        database_instance_id=plan.database_instance_id,
                        case_id=plan.case.case_id,
                        case_digest=plan.case.case_digest,
                        source_governance_action_id=plan.case.source_governance_action_id,
                        source_governance_event_sequences_json=_json(plan.case.source_governance_event_sequences),
                        original_review_id=plan.case.original_review_id,
                        original_assessment_id=plan.case.original_assessment_id,
                        current_review_id=plan.case.current_review_id,
                        current_assessment_id=plan.case.current_assessment_id,
                        policy_version=plan.case.policy_version,
                        target_memory_versions_json=_json(plan.target_memory_versions),
                        decision=plan.decision.decision,
                        rationale=plan.decision.rationale,
                        source_fingerprints_json=_json(plan.case.source_fingerprints),
                        trusted_claim_ids_json=_json(plan.case.trusted_claim_ids),
                        evidence_refs_json=_json(plan.decision.supporting_evidence_refs),
                        recovery_plan_json=_json(asdict(plan.recovery_plan) if plan.recovery_plan else None),
                        plan_json=_json(asdict(plan)),
                        approval_id=claim.approval_id,
                        actor_id=claim.actor_id,
                        issuer=claim.issuer,
                        committed_at=committed,
                        event_hash=event_hash,
                        integrity_version=1,
                    )
                    values["record_hash"] = _record_hash(values)
                    columns = tuple(values)
                    db.execute("INSERT INTO knowledge_governance_adjudications (" + ",".join(columns)
                               + ") VALUES (" + ",".join("?" for _ in columns) + ")",
                               tuple(values[name] for name in columns))
                    db.execute("INSERT INTO knowledge_governance_adjudication_events VALUES (?,?,?,?,?,?,?,?,?)",
                               (seq, "adjudication_event_" + event_hash, plan.adjudication_id,
                                plan.case.case_id, plan.decision.decision,
                                plan.database_instance_id, committed, event_hash, 1))
                    result = next(r for r in _verified_history(db, snapshot.database_instance_id)
                                  if r.adjudication_id == plan.adjudication_id)
                    db.commit()
                    return result
                except BaseException:
                    db.rollback()
                    raise
        except (AdjudicationError, GovernanceWriteError):
            raise
        except sqlite3.Error as error:
            raise AdjudicationError("database_busy" if "locked" in str(error).lower()
                                    else "adjudication_storage_unavailable") from error

    def _read_records(self) -> tuple[GovernanceAdjudicationRecord, ...]:
        with closing(_read_database(self.database)) as db:
            try:
                db.execute("BEGIN")
                snapshot = read_verified_governance(db)
                return _verified_history(db, snapshot.database_instance_id)
            finally:
                db.rollback()

    def get_adjudication(self, adjudication_id: str) -> GovernanceAdjudicationRecord | None:
        if not isinstance(adjudication_id, str) or not re.fullmatch(r"adjudication_[0-9a-f]{64}", adjudication_id):
            raise ValueError("invalid adjudication ID")
        return next((r for r in self._read_records() if r.adjudication_id == adjudication_id), None)

    def list_adjudications(self, memory_id: str | None = None,
                           limit: int = 20) -> tuple[GovernanceAdjudicationRecord, ...]:
        if memory_id is not None and (not isinstance(memory_id, str) or not memory_id):
            raise ValueError("invalid memory ID")
        if type(limit) is not int or not 1 <= limit <= 100:
            raise ValueError("limit must be between 1 and 100")
        records = self._read_records()
        if memory_id is not None:
            records = tuple(r for r in records if any(mid == memory_id for mid, _ in r.case.target_memory_versions))
        return tuple(sorted(records, key=lambda r: r.event_seq, reverse=True)[:limit])

    def get_latest_adjudication(self, memory_id: str,
                                memory_version: int) -> GovernanceAdjudicationRecord | None:
        if not isinstance(memory_id, str) or not memory_id or type(memory_version) is not int or memory_version < 1:
            raise ValueError("invalid versioned memory ID")
        matching = (record for record in self._read_records()
                    if (memory_id, memory_version) in record.case.target_memory_versions)
        return max(matching, key=lambda record: record.event_seq, default=None)

    def get_recovery_plan(self, adjudication_id: str) -> GovernanceRecoveryPlan | None:
        record = self.get_adjudication(adjudication_id)
        return record.recovery_plan if record is not None else None
