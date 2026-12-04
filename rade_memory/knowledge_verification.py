"""Conservative read-only verification of persisted graph relations.

Only GraphService can authorize a persisted relation. SQL below checks that
its current representation still agrees with independently reconstructed 4B
facts and 4C anchors; it never authorizes a relation by itself.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from pathlib import Path

from .graph_evidence import ExperimentFact, validate_graph_evidence
from .database import sqlite_file_uri
from .graph_extractor import _anchors
from .graph_loader import load_graph_input
from .graph_service import GraphRelationView, GraphService, GraphServiceError
from .graph_writer import _identifier
from .knowledge_verification_models import KnowledgeVerificationDecision
from .knowledge_governance_write_models import GovernanceWriteError
from .read_budget import connect_readonly, remaining


class _CannotVerify(Exception):
    def __init__(self, code: str) -> None:
        self.code = code


_SERVICE_REJECTIONS = frozenset({
    "graph_verification_budget_exceeded", "graph_provenance_unverifiable",
    "graph_evidence_incomplete", "stale_graph", "graph_snapshot_changed",
})


def _connect(path: Path) -> sqlite3.Connection:
    db = connect_readonly(sqlite_file_uri(path, mode="ro"), timeout=3)
    try:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA query_only=ON")
        if remaining() is None:
            db.execute("PRAGMA busy_timeout=3000")
        return db
    except BaseException:
        db.close()
        raise


def _version_state(db: sqlite3.Connection, memory_id: str, version: int) -> tuple:
    memory = db.execute("SELECT * FROM memories WHERE memory_id=?", (memory_id,)).fetchone()
    record = db.execute("SELECT * FROM memory_versions WHERE memory_id=? AND version=?",
                        (memory_id, version)).fetchone()
    if memory is None or record is None:
        raise _CannotVerify("memory_version_unavailable")
    return tuple(memory), tuple(record)


def _json_object(value: object) -> dict:
    try:
        parsed = json.loads(value)
    except (TypeError, ValueError):
        raise _CannotVerify("graph_metadata_invalid") from None
    if not isinstance(parsed, dict):
        raise _CannotVerify("graph_metadata_invalid")
    return parsed


def _read_current(db: sqlite3.Connection, view: GraphRelationView, evidence) -> tuple[dict, dict]:
    """Cross-check a trusted view against one short SQLite read transaction."""
    row = db.execute("SELECT * FROM graph_relations WHERE relation_id=?", (view.relation_id,)).fetchone()
    if row is None or (row["source_entity_id"], row["target_entity_id"], row["relation_type"], row["status"]) != (
            view.source_entity_id, view.target_entity_id, view.relation_type, view.status):
        raise _CannotVerify("relation_changed")
    props = _json_object(row["properties_json"])
    if (props.get("memory_id") != view.memory_id or props.get("memory_version") != view.memory_version
            or props.get("evidence_fingerprint") != evidence.fingerprint
            or row["relation_id"] != _identifier("relation", view.memory_id, view.memory_version,
                                                 view.source_entity_id, view.target_entity_id, view.relation_type)):
        raise _CannotVerify("relation_changed")

    links = db.execute("SELECT evidence_id,source_type,source_id FROM knowledge_evidence "
                       "WHERE subject_type='graph_relation' AND subject_id=? ORDER BY source_type,source_id,evidence_id",
                       (view.relation_id,)).fetchall()
    pairs = tuple((item["source_type"], item["source_id"]) for item in links)
    if (not pairs or len(set(pairs)) != len(pairs) or pairs != tuple(sorted(view.evidence_refs))
            or any(item["evidence_id"] != _identifier("evidence", "graph_relation", view.relation_id,
                                                       item["source_type"], item["source_id"]) for item in links)):
        raise _CannotVerify("relation_evidence_changed")

    anchors = {item.local_id: item for item in _anchors(evidence)}
    endpoints = []
    for entity_id, expected_type in ((view.source_entity_id, view.source_entity_type),
                                     (view.target_entity_id, view.target_entity_type)):
        entity = db.execute("SELECT * FROM graph_entities WHERE entity_id=?", (entity_id,)).fetchone()
        if entity is None or entity["entity_type"] != expected_type:
            raise _CannotVerify("entity_anchor_unverifiable")
        metadata = _json_object(entity["properties_json"])
        local_id = metadata.get("local_id")
        candidate = anchors.get(local_id)
        if (not isinstance(local_id, str) or candidate is None or metadata.get("origin") != "deterministic"
                or metadata.get("memory_id") != view.memory_id
                or metadata.get("memory_version") != view.memory_version
                or metadata.get("evidence_fingerprint") != evidence.fingerprint
                or entity_id != _identifier("entity", view.memory_id, view.memory_version, expected_type, local_id)
                or entity["canonical_key"] != entity_id
                or candidate.entity_type != expected_type or candidate.name != entity["name"]
                or candidate.description != entity["description"]
                or dict(candidate.anchor or {}) != metadata.get("anchor")
                or dict(candidate.properties) != metadata.get("properties")):
            raise _CannotVerify("entity_anchor_unverifiable")
        endpoints.append(dict(candidate.anchor or {}))
    return endpoints[0], endpoints[1]


def _fact(evidence, experiment_id: object) -> ExperimentFact:
    matches = [item for item in evidence.experiment_facts if item.experiment_id == experiment_id]
    if len(matches) != 1:
        raise _CannotVerify("experiment_identity_unverifiable")
    return matches[0]


def _assess_business(trusted: GraphRelationView, evidence, source_anchor: dict,
                     target_anchor: dict, refs: tuple) -> tuple[str, str, str, str]:
    if trusted.relation_type == "EVALUATED_IN" and trusted.status == "observed":
        if trusted.source_entity_type != "Strategy" or trusted.target_entity_type != "Experiment":
            raise _CannotVerify("relation_endpoint_mismatch")
        fact = _fact(evidence, target_anchor.get("experiment_id"))
        if (source_anchor.get("strategy_id") != fact.strategy_id or not fact.strategy_id
                or target_anchor.get("strategy_id") != fact.strategy_id
                or fact.submission_event_id is None
                or ("interaction_event", fact.submission_event_id) not in refs):
            raise _CannotVerify("strategy_experiment_mismatch")
        return "evidence_consistent", "submission_strategy_matched", "strategy_experiment_association", "not_applicable"
    if trusted.relation_type == "PRODUCED" and trusted.status == "observed":
        if trusted.source_entity_type != "Experiment" or trusted.target_entity_type != "Outcome":
            raise _CannotVerify("relation_endpoint_mismatch")
        fact = _fact(evidence, source_anchor.get("experiment_id"))
        if (target_anchor.get("experiment_id") != fact.experiment_id
                or source_anchor.get("strategy_id") != fact.strategy_id
                or target_anchor.get("allocation_document_id") != fact.allocation_document_id
                or fact.status != "completed" or fact.level not in {"reported_completed", "result_recomputed"}
                or fact.expected_value is None or fact.completion_event_id is None
                or ("interaction_event", fact.completion_event_id) not in refs):
            raise _CannotVerify("experiment_outcome_mismatch")
        return "evidence_consistent", fact.level, "experiment_outcome_association", fact.level
    return "insufficient_evidence", "full_claim_semantics_unverified", "trusted_local_evidence_only", "not_applicable"


class KnowledgeVerifier:
    """Verify a bounded, already trusted graph relation without writing data."""

    def __init__(self, database: Path) -> None:
        self.database = Path(database)

    def verify_relation(self, *, memory_id: str, relation_id: str,
                        memory_version: int | None = None,
                        require_governance: bool = False) -> KnowledgeVerificationDecision:
        if not isinstance(memory_id, str) or not memory_id.strip():
            raise ValueError("memory_id must be a nonempty string")
        if not isinstance(relation_id, str) or not relation_id.strip():
            raise ValueError("relation_id must be a nonempty string")
        if memory_version is not None and (type(memory_version) is not int or memory_version < 1):
            raise ValueError("memory_version must be a positive integer")
        if type(require_governance) is not bool:
            raise ValueError("require_governance must be boolean")
        target_version = memory_version
        trusted: GraphRelationView | None = None
        governance_state: str | None = None
        governance_integrity_verified = False

        def decision(verdict: str, code: str, *, refs=(), scope="none", level="not_applicable",
                     fingerprint=None) -> KnowledgeVerificationDecision:
            governance_checked = governance_integrity_verified and (
                verdict != "unverifiable" or code in {
                    "governance_needs_review", "governance_conflict_flagged"})
            return KnowledgeVerificationDecision(
                memory_id, relation_id, target_version, trusted.status if trusted else None,
                verdict, (code,), refs, False, scope, level, fingerprint,
                governance_state, governance_checked)

        if not self.database.is_file():
            return decision("unverifiable", "database_unavailable")
        observer = None
        try:
            observer = _connect(self.database)
            journal_mode = observer.execute("PRAGMA journal_mode").fetchone()[0]
            if not isinstance(journal_mode, str) or journal_mode.lower() not in {
                    "wal", "delete", "truncate", "persist", "memory", "off"}:
                raise _CannotVerify("sqlite_snapshot_unavailable")
            before = observer.execute("PRAGMA data_version").fetchone()[0]
            with closing(_connect(self.database)) as db:
                db.execute("BEGIN")
                if target_version is None:
                    target_version = db.execute("SELECT MAX(version) FROM memory_versions WHERE memory_id=?",
                                                (memory_id,)).fetchone()[0]
                if type(target_version) is not int or target_version < 1:
                    raise _CannotVerify("memory_version_unavailable")
                initial_state = _version_state(db, memory_id, target_version)
                db.rollback()

            try:
                views = GraphService(self.database).query_graph(
                    memory_id=memory_id, memory_version=target_version,
                    include_hypotheses=True, limit=100)
            except GraphServiceError as error:
                code = str(error)
                raise _CannotVerify(code if code in _SERVICE_REJECTIONS else "trusted_query_unavailable") from None
            trusted = next((item for item in views if item.relation_id == relation_id), None)
            if trusted is None:
                raise _CannotVerify("target_not_in_verified_query_window")
            try:
                evidence = validate_graph_evidence(
                    load_graph_input(self.database, memory_id, version=target_version),
                    reflections_database=self.database)
            except Exception:
                raise _CannotVerify("source_evidence_unverifiable") from None
            if observer.execute("PRAGMA data_version").fetchone()[0] != before:
                raise _CannotVerify("concurrent_database_change")

            def check_current() -> tuple[dict, dict]:
                nonlocal governance_state, governance_integrity_verified
                with closing(_connect(self.database)) as db:
                    try:
                        db.execute("BEGIN")
                        if _version_state(db, memory_id, target_version) != initial_state:
                            raise _CannotVerify("memory_version_changed")
                        if memory_version is None:
                            latest = db.execute("SELECT MAX(version) FROM memory_versions WHERE memory_id=?",
                                                (memory_id,)).fetchone()[0]
                            if latest != target_version:
                                raise _CannotVerify("memory_version_changed")
                        anchors = _read_current(db, trusted, evidence)
                        if require_governance:
                            from .knowledge_governance_query import read_verified_governance
                            snapshot = read_verified_governance(db)
                            marker = snapshot.for_target(memory_id, target_version)
                            governance_state = marker.state
                            governance_integrity_verified = True
                            if marker.state in {"needs_review", "conflict_flagged"}:
                                raise _CannotVerify("governance_" + marker.state)
                        return anchors
                    finally:
                        db.rollback()

            source_anchor, target_anchor = check_current()
            if observer.execute("PRAGMA data_version").fetchone()[0] != before:
                raise _CannotVerify("concurrent_database_change")

            refs = tuple(sorted(trusted.evidence_refs))
            verdict, code, scope, level = _assess_business(
                trusted, evidence, source_anchor, target_anchor, refs)
            if observer.execute("PRAGMA data_version").fetchone()[0] != before:
                raise _CannotVerify("concurrent_database_change")
            # Finish the short read transaction before the final check: in
            # DELETE mode it must not hold a read lock while a writer commits.
            check_current()
            if observer.execute("PRAGMA data_version").fetchone()[0] != before:
                raise _CannotVerify("concurrent_database_change")
            return decision(verdict, code, refs=refs, scope=scope, level=level,
                            fingerprint=evidence.fingerprint)
        except _CannotVerify as error:
            return decision("unverifiable", error.code)
        except GovernanceWriteError as error:
            return decision("unverifiable", error.code)
        except sqlite3.Error:
            return decision("unverifiable", "sqlite_snapshot_unavailable")
        except Exception:
            return decision("unverifiable", "verification_unavailable")
        finally:
            if observer is not None:
                observer.close()

    def verify_governed_relation(self, *, memory_id: str, relation_id: str,
                                 memory_version: int | None = None) -> KnowledgeVerificationDecision:
        """Require verified governance without changing legacy 5A callers."""
        return self.verify_relation(memory_id=memory_id, relation_id=relation_id,
                                    memory_version=memory_version, require_governance=True)
