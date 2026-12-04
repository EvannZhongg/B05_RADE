"""Append-only governance ledger; never mutates authoritative knowledge tables.

The public service is read-only until a trusted application assembly supplies
an approval verifier. No production verifier is bundled with this package.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
import uuid
from contextlib import closing
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Protocol

from .knowledge_conflict_models import KnowledgeClaimSource
from .knowledge_governance import KnowledgeGovernanceService
from .knowledge_governance_models import KnowledgeGovernanceReview
from .knowledge_governance import serialize_review, parse_review
from .knowledge_governance_write_models import (
    DECISION_VERDICTS, GOVERNANCE_STATES, STATE_DECISIONS,
    ApprovalCredential, GovernanceTarget, GovernanceWriteError,
    KnowledgeGovernanceActionPlan, KnowledgeGovernanceActionResult, VerifiedApproval,
)
from .migrations import SCHEMA_VERSION, current_schema_version
from .database import resolved_database_path, sqlite_file_uri


GOVERNANCE_SCHEMA_VERSION = 2
EVENT_INTEGRITY_VERSION = 2
_STRUCTURES = frozenset({
    "knowledge_governance_meta", "knowledge_governance_actions",
    "knowledge_governance_state_events", "governance_actions_immutable_update",
    "governance_actions_immutable_delete", "governance_events_immutable_update",
    "governance_events_immutable_delete", "governance_meta_immutable_update",
    "governance_meta_immutable_delete",
})

_SCHEMA = (
    """CREATE TABLE knowledge_governance_meta (
        id INTEGER PRIMARY KEY CHECK (id=1),
        schema_version INTEGER NOT NULL CHECK (schema_version=2),
        database_instance_id TEXT NOT NULL UNIQUE CHECK(length(database_instance_id)=32)
    )""",
    """CREATE TABLE knowledge_governance_actions (
        action_id TEXT PRIMARY KEY,
        action_digest TEXT NOT NULL UNIQUE,
        database_instance_id TEXT NOT NULL,
        review_id TEXT NOT NULL,
        assessment_id TEXT NOT NULL,
        policy_version TEXT NOT NULL,
        decision TEXT NOT NULL CHECK(decision IN ('flag_conflict','request_review','record_scope_separation','record_consistency')),
        approval_id TEXT NOT NULL UNIQUE,
        actor_id TEXT NOT NULL,
        issuer TEXT NOT NULL,
        reason TEXT NOT NULL,
        reason_codes_json TEXT NOT NULL CHECK(json_valid(reason_codes_json)),
        source_fingerprints_json TEXT NOT NULL CHECK(json_valid(source_fingerprints_json)),
        targets_json TEXT NOT NULL CHECK(json_valid(targets_json)),
        expected_states_json TEXT NOT NULL CHECK(json_valid(expected_states_json)),
        committed_at TEXT NOT NULL,
        event_hash TEXT NOT NULL,
        integrity_version INTEGER NOT NULL DEFAULT 2 CHECK(integrity_version IN (1,2))
    )""",
    """CREATE TABLE knowledge_governance_state_events (
        event_seq INTEGER PRIMARY KEY AUTOINCREMENT,
        event_id TEXT NOT NULL UNIQUE,
        action_id TEXT NOT NULL REFERENCES knowledge_governance_actions(action_id),
        memory_id TEXT NOT NULL,
        memory_version INTEGER NOT NULL CHECK(memory_version>0),
        previous_state TEXT CHECK(previous_state IS NULL OR previous_state IN ('needs_review','conflict_flagged')),
        new_state TEXT NOT NULL CHECK(new_state IN ('needs_review','conflict_flagged')),
        created_at TEXT NOT NULL,
        event_hash TEXT NOT NULL,
        integrity_version INTEGER NOT NULL DEFAULT 2 CHECK(integrity_version IN (1,2)),
        UNIQUE(action_id,memory_id,memory_version),
        FOREIGN KEY(memory_id,memory_version) REFERENCES memory_versions(memory_id,version)
    )""",
    "CREATE INDEX governance_events_target ON knowledge_governance_state_events(memory_id,memory_version,event_seq DESC)",
    "CREATE TRIGGER governance_actions_immutable_update BEFORE UPDATE ON knowledge_governance_actions BEGIN SELECT RAISE(ABORT,'immutable governance action'); END",
    "CREATE TRIGGER governance_actions_immutable_delete BEFORE DELETE ON knowledge_governance_actions BEGIN SELECT RAISE(ABORT,'immutable governance action'); END",
    "CREATE TRIGGER governance_events_immutable_update BEFORE UPDATE ON knowledge_governance_state_events BEGIN SELECT RAISE(ABORT,'immutable governance event'); END",
    "CREATE TRIGGER governance_events_immutable_delete BEFORE DELETE ON knowledge_governance_state_events BEGIN SELECT RAISE(ABORT,'immutable governance event'); END",
    "CREATE TRIGGER governance_meta_immutable_update BEFORE UPDATE ON knowledge_governance_meta BEGIN SELECT RAISE(ABORT,'immutable governance identity'); END",
    "CREATE TRIGGER governance_meta_immutable_delete BEFORE DELETE ON knowledge_governance_meta BEGIN SELECT RAISE(ABORT,'immutable governance identity'); END",
)

_REVIEW_SOURCE_SCHEMA = """CREATE TABLE IF NOT EXISTS knowledge_governance_review_sources (
    action_id TEXT PRIMARY KEY REFERENCES knowledge_governance_actions(action_id),
    database_instance_id TEXT NOT NULL,
    review_id TEXT NOT NULL,
    assessment_id TEXT NOT NULL,
    memory_versions_json TEXT NOT NULL CHECK(json_valid(memory_versions_json)),
    review_json BLOB NOT NULL,
    source_digest TEXT NOT NULL CHECK(length(source_digest)=64),
    created_at TEXT NOT NULL
)"""
_REVIEW_SOURCE_TRIGGER = "CREATE TRIGGER IF NOT EXISTS governance_review_sources_immutable_update BEFORE UPDATE ON knowledge_governance_review_sources BEGIN SELECT RAISE(ABORT,'immutable review sources'); END"
_REVIEW_SOURCE_DELETE_TRIGGER = "CREATE TRIGGER IF NOT EXISTS governance_review_sources_immutable_delete BEFORE DELETE ON knowledge_governance_review_sources BEGIN SELECT RAISE(ABORT,'immutable review sources'); END"


class GovernanceApprovalVerifier(Protocol):
    """Trusted deployment boundary; verify a signed credential without consuming it."""

    def verify(self, credential: ApprovalCredential) -> VerifiedApproval: ...


def _json(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _stored_json(value: str) -> object:
    """Reject byte-level changes hidden by equivalent JSON parsing."""
    parsed = json.loads(value)
    if _json(parsed) != value:
        raise ValueError("noncanonical governance JSON")
    return parsed


def _digest(value: object) -> str:
    return hashlib.sha256(_json(value).encode("utf-8")).hexdigest()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def _database(path: Path, *, timeout: float = 5.0) -> sqlite3.Connection:
    if str(path) == ":memory:" or not path.is_file():
        raise GovernanceWriteError("database_unavailable")
    resolved = resolved_database_path(path)
    db = sqlite3.connect(sqlite_file_uri(path, mode="rw"), uri=True, timeout=timeout,
                         isolation_level=None)
    try:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        db.execute(f"PRAGMA busy_timeout={int(timeout * 1000)}")
        databases = db.execute("PRAGMA database_list").fetchall()
        main = next((row[2] for row in databases if row[1] == "main"), None)
        if main is None or resolved_database_path(Path(main)) != resolved or len(databases) != 1:
            raise GovernanceWriteError("multiple_authoritative_databases_unsupported")
        return db
    except BaseException:
        db.close()
        raise


def _read_database(path: Path) -> sqlite3.Connection:
    if str(path) == ":memory:" or not path.is_file():
        raise GovernanceWriteError("database_unavailable")
    db = sqlite3.connect(sqlite_file_uri(path, mode="ro"), uri=True, timeout=5.0,
                         isolation_level=None)
    try:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA query_only=ON")
        db.execute("PRAGMA busy_timeout=5000")
        return db
    except BaseException:
        db.close()
        raise


def _targets(review: KnowledgeGovernanceReview) -> tuple[GovernanceTarget, ...]:
    items = tuple(GovernanceTarget(c.memory_id, c.memory_version,
                                   c.reflection_id, c.source_fingerprint)
                  for c in review.compared_claims)
    if len({(t.memory_id, t.memory_version) for t in items}) != len(items):
        raise GovernanceWriteError("ambiguous_authoritative_target")
    return tuple(sorted(items, key=lambda t: (t.memory_id, t.memory_version)))


def _ensure_review_source_schema(db: sqlite3.Connection) -> None:
    db.execute(_REVIEW_SOURCE_SCHEMA)
    db.execute(_REVIEW_SOURCE_TRIGGER)
    db.execute(_REVIEW_SOURCE_DELETE_TRIGGER)


def _review_source_digest(action_id: str, instance_id: str,
                          review: KnowledgeGovernanceReview, payload: bytes) -> str:
    return _digest({"action_id": action_id, "database_instance_id": instance_id,
                    "review_id": review.review_id, "assessment_id": review.assessment_id,
                    "memory_versions": review.memory_versions,
                    "review_sha256": hashlib.sha256(payload).hexdigest()})


def _verify_review_source_snapshot(db: sqlite3.Connection, action_id: str,
                                   *, instance_id: str | None = None,
                                   expected_review: KnowledgeGovernanceReview | None = None) -> KnowledgeGovernanceReview | None:
    """Return the atomically captured Review, or None for pre-5D.5 actions."""
    try:
        row = db.execute("SELECT * FROM knowledge_governance_review_sources WHERE action_id=?",
                         (action_id,)).fetchone()
    except sqlite3.Error as error:
        raise GovernanceWriteError("review_source_schema_unavailable") from error
    if row is None:
        return None
    if instance_id is None:
        instance_id = _meta(db, allow_legacy=True)[1]
    try:
        payload = bytes(row["review_json"])
        review = parse_review(payload)
        versions = _stored_json(row["memory_versions_json"])
    except (ValueError, TypeError, KeyError, json.JSONDecodeError) as error:
        raise GovernanceWriteError("review_source_snapshot_corrupt") from error
    if (row["database_instance_id"] != instance_id
            or row["review_id"] != review.review_id
            or row["assessment_id"] != review.assessment_id
            or tuple(tuple(item) for item in versions) != review.memory_versions
            or serialize_review(review) != payload
            or row["source_digest"] != _review_source_digest(action_id, instance_id, review, payload)
            or expected_review is not None and review != expected_review):
        raise GovernanceWriteError("review_source_snapshot_mismatch")
    return review


def _plan_payload(plan: KnowledgeGovernanceActionPlan) -> dict:
    # Timestamps and approval claims are intentionally outside deterministic identity.
    return {
        "database_instance_id": plan.database_instance_id,
        "review_id": plan.review_id,
        "assessment_id": plan.assessment_id,
        "policy_version": plan.policy_version,
        "decision": plan.decision,
        "targets": [asdict(target) for target in plan.targets],
        "expected_current_states": plan.expected_current_states,
        "source_fingerprints": plan.review.source_fingerprints,
        "reason_codes": plan.review.reason_codes,
        "reason": plan.reason,
        "integrity_version": plan.integrity_version,
    }


def _verified_current_state(db: sqlite3.Connection, memory_id: str, version: int) -> str | None:
    states, legacy = _verified_history(db)
    target = (memory_id, version)
    if target in legacy:
        raise GovernanceWriteError("legacy_event_sequence_unbound")
    return states.get(target)


def _meta(db: sqlite3.Connection, *, allow_legacy: bool = False) -> tuple[int, str]:
    try:
        row = db.execute("SELECT schema_version,database_instance_id "
                         "FROM knowledge_governance_meta WHERE id=1").fetchone()
    except sqlite3.Error as error:
        raise GovernanceWriteError("governance_schema_unavailable") from error
    if row is None or row[0] not in ({1, 2} if allow_legacy else {GOVERNANCE_SCHEMA_VERSION}):
        raise GovernanceWriteError("governance_schema_unavailable")
    return row[0], row[1]


def _verify_action_history(db: sqlite3.Connection, action_id: str,
                           *, retry: bool = False,
                           instance_id: str | None = None) -> tuple[KnowledgeGovernanceActionResult | None, tuple]:
    """Validate one complete action using the hash format recorded with it."""
    row = db.execute("SELECT * FROM knowledge_governance_actions WHERE action_id=?", (action_id,)).fetchone()
    if row is None:
        return None, ()
    if instance_id is None:
        instance_id = _meta(db, allow_legacy=True)[1]
    if row["database_instance_id"] != instance_id:
        raise GovernanceWriteError("database_instance_mismatch")
    version = row["integrity_version"] if "integrity_version" in row.keys() else 1
    if type(version) is not int or version not in {1, 2}:
        raise GovernanceWriteError("governance_integrity_version_unsupported")
    try:
        targets = _stored_json(row["targets_json"])
        expected = _stored_json(row["expected_states_json"])
        payload = {
            "database_instance_id": row["database_instance_id"],
            "review_id": row["review_id"],
            "assessment_id": row["assessment_id"],
            "policy_version": row["policy_version"],
            "decision": row["decision"],
            "targets": targets,
            "expected_current_states": expected,
            "source_fingerprints": _stored_json(row["source_fingerprints_json"]),
            "reason_codes": _stored_json(row["reason_codes_json"]),
            "reason": row["reason"],
        }
        if version == 2:
            payload["integrity_version"] = version
        if (row["action_digest"] != _digest(payload)
                or row["action_id"] != "governance_action_" + row["action_digest"]
                or row["decision"] not in DECISION_VERDICTS
                or not isinstance(targets, list) or not targets
                or not isinstance(expected, list) or len(expected) != len(targets)
                or any(value is not None and value not in GOVERNANCE_STATES for value in expected)):
            raise GovernanceWriteError("governance_history_corrupt")
        trusted_targets = tuple(GovernanceTarget(**item) for item in targets)
        if (trusted_targets != tuple(sorted(set(trusted_targets), key=lambda t: (t.memory_id, t.memory_version)))
                or len({(t.memory_id, t.memory_version) for t in trusted_targets}) != len(trusted_targets)):
            raise GovernanceWriteError("governance_history_corrupt")
        events = db.execute("SELECT * FROM knowledge_governance_state_events "
                            "WHERE action_id=? ORDER BY event_seq", (action_id,)).fetchall()
        if len(events) != (len(targets) if row["decision"] in STATE_DECISIONS else 0):
            raise GovernanceWriteError("governance_history_corrupt")
        prior_seq = 0
        desired_state = ("conflict_flagged" if row["decision"] == "flag_conflict"
                         else "needs_review" if row["decision"] == "request_review" else None)
        if ((row["decision"] == "request_review" and any(value is not None for value in expected))
                or (row["decision"] == "flag_conflict"
                    and any(value == "conflict_flagged" for value in expected))):
            raise GovernanceWriteError("governance_history_corrupt")
        for index, event in enumerate(events):
            seq = event["event_seq"]
            target = trusted_targets[index]
            event_version = event["integrity_version"] if "integrity_version" in event.keys() else 1
            if (type(seq) is not int or seq <= prior_seq or event_version != version
                    or event["action_id"] != action_id
                    or (event["memory_id"], event["memory_version"]) != (target.memory_id, target.memory_version)
                    or event["previous_state"] != expected[index]
                    or event["new_state"] != desired_state):
                raise GovernanceWriteError("governance_history_corrupt")
            prior_seq = seq
            body = ((version, seq, action_id, event["memory_id"], event["memory_version"],
                     event["previous_state"], event["new_state"], event["created_at"])
                    if version == 2 else
                    (action_id, event["memory_id"], event["memory_version"],
                     event["previous_state"], event["new_state"], event["created_at"]))
            event_digest = _digest(body)
            if event["event_id"] != "governance_event_" + event_digest or event["event_hash"] != event_digest:
                raise GovernanceWriteError("governance_history_corrupt")
        aggregate = (_digest([{"event_seq": event["event_seq"], "event_id": event["event_id"],
                               "event_hash": event["event_hash"]} for event in events])
                     if version == 2 else _digest([event["event_hash"] for event in events]))
        if row["event_hash"] != aggregate:
            raise GovernanceWriteError("governance_history_corrupt")
        states = tuple((target.memory_id, target.memory_version, desired_state or old)
                       for target, old in zip(trusted_targets, expected))
        result = KnowledgeGovernanceActionResult(
            row["action_id"], row["action_digest"], row["review_id"], row["assessment_id"],
            row["decision"], "already_committed" if retry else "committed", states,
            row["actor_id"], row["issuer"], row["approval_id"], row["committed_at"],
            tuple(event["event_seq"] for event in events), version)
        return result, tuple(events)
    except GovernanceWriteError:
        raise
    except (ValueError, TypeError, KeyError, sqlite3.Error) as error:
        raise GovernanceWriteError("governance_history_corrupt") from error


def _read_result(db: sqlite3.Connection, action_id: str,
                 *, retry: bool = False) -> KnowledgeGovernanceActionResult | None:
    return _verify_action_history(db, action_id, retry=retry)[0]


def _verified_history(db: sqlite3.Connection) -> tuple[dict[tuple[str, int], str], set[tuple[str, int]]]:
    """Scan all actions in one SQLite snapshot, including zero-event actions.

    An entirely deleted action and all its events leave no in-database anchor;
    detecting that requires an external authenticated checkpoint.
    """
    instance_id = _meta(db, allow_legacy=True)[1]
    try:
        orphan = db.execute("SELECT 1 FROM knowledge_governance_state_events e LEFT JOIN "
                            "knowledge_governance_actions a ON a.action_id=e.action_id "
                            "WHERE a.action_id IS NULL LIMIT 1").fetchone()
        actions = db.execute("SELECT action_id FROM knowledge_governance_actions ORDER BY action_id").fetchall()
    except sqlite3.Error as error:
        raise GovernanceWriteError("governance_schema_unavailable") from error
    if orphan:
        raise GovernanceWriteError("governance_history_corrupt")
    timeline = []
    legacy = set()
    for action in actions:
        result, events = _verify_action_history(db, action["action_id"], instance_id=instance_id)
        for event in events:
            target = (event["memory_id"], event["memory_version"])
            if result.integrity_version == 1:
                legacy.add(target)
            timeline.append((event["event_seq"], target, event["previous_state"], event["new_state"]))
    states: dict[tuple[str, int], str] = {}
    for _, target, previous, state in sorted(timeline):
        if states.get(target) != previous:
            raise GovernanceWriteError("governance_history_corrupt")
        states[target] = state
    return states, legacy


class GovernanceWriteService:
    """Separate append-only ledger. Ordinary construction is permanently read-only."""

    def __init__(self, database: Path, governance_service: KnowledgeGovernanceService | None = None):
        self.database = Path(database)
        self.governance_service = governance_service or KnowledgeGovernanceService(self.database)
        self._approval_verifier: GovernanceApprovalVerifier | None = None

    @classmethod
    def _from_trusted_application(cls, database: Path, verifier: GovernanceApprovalVerifier,
                                  governance_service: KnowledgeGovernanceService | None = None):
        """Internal composition point; never expose it as a request parameter."""
        if verifier is None or not callable(getattr(verifier, "verify", None)):
            raise TypeError("trusted approval verifier required")
        service = cls(database, governance_service)
        service._approval_verifier = verifier
        return service

    @property
    def production_write_enabled(self) -> bool:
        return self._approval_verifier is not None

    def _same_authority(self) -> None:
        service = self.governance_service
        if (str(self.database) == ":memory:" or not self.database.is_file()
                or Path(service.database).resolve() != self.database.resolve()
                or Path(service.reflections_database).resolve() != self.database.resolve()):
            raise GovernanceWriteError("multiple_authoritative_databases_unsupported")

    def initialize(self) -> str:
        """Initialize v2 or validate and migrate a genuine v1 governance ledger."""
        self._same_authority()
        if current_schema_version(self.database) != SCHEMA_VERSION:
            raise GovernanceWriteError("domain_schema_unavailable")
        with closing(_database(self.database)) as db:
            try:
                db.execute("BEGIN IMMEDIATE")
                existing = db.execute("SELECT name FROM sqlite_master WHERE name='knowledge_governance_meta'").fetchone()
                if existing:
                    old_version, instance_id = _meta(db, allow_legacy=True)
                    found = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE name LIKE 'knowledge_governance_%' OR name LIKE 'governance_%_immutable_%'")}
                    if not _STRUCTURES.issubset(found):
                        raise GovernanceWriteError("governance_schema_incomplete")
                    if old_version == 1:
                        # v1 event_seq was not hashed. Verify only what v1 can
                        # prove; retain original hashes and mark old rows v1.
                        _verified_history(db)
                        db.execute("ALTER TABLE knowledge_governance_actions ADD COLUMN "
                                   "integrity_version INTEGER NOT NULL DEFAULT 1 CHECK(integrity_version IN (1,2))")
                        db.execute("ALTER TABLE knowledge_governance_state_events ADD COLUMN "
                                   "integrity_version INTEGER NOT NULL DEFAULT 1 CHECK(integrity_version IN (1,2))")
                        db.execute("DROP TRIGGER governance_meta_immutable_update")
                        db.execute("DROP TRIGGER governance_meta_immutable_delete")
                        db.execute("DROP TABLE knowledge_governance_meta")
                        db.execute(_SCHEMA[0])
                        db.execute("INSERT INTO knowledge_governance_meta VALUES (1,2,?)", (instance_id,))
                        for trigger in _SCHEMA[-2:]:
                            db.execute(trigger)
                    else:
                        action_columns = {r[1] for r in db.execute("PRAGMA table_info(knowledge_governance_actions)")}
                        event_columns = {r[1] for r in db.execute("PRAGMA table_info(knowledge_governance_state_events)")}
                        if "integrity_version" not in action_columns or "integrity_version" not in event_columns:
                            raise GovernanceWriteError("governance_schema_incomplete")
                else:
                    for statement in _SCHEMA:
                        db.execute(statement)
                    instance_id = uuid.uuid4().hex
                    db.execute("INSERT INTO knowledge_governance_meta VALUES (1,?,?)",
                               (GOVERNANCE_SCHEMA_VERSION, instance_id))
                _ensure_review_source_schema(db)
                _verified_history(db)
                for source_row in db.execute("SELECT action_id FROM knowledge_governance_review_sources"):
                    action_row = db.execute("SELECT review_id,assessment_id FROM knowledge_governance_actions WHERE action_id=?",
                                            (source_row[0],)).fetchone()
                    if action_row is None:
                        raise GovernanceWriteError("review_source_snapshot_corrupt")
                    review = _verify_review_source_snapshot(db, source_row[0], instance_id=instance_id)
                    if (review.review_id, review.assessment_id) != tuple(action_row):
                        raise GovernanceWriteError("review_source_snapshot_mismatch")
                db.commit()
                return instance_id
            except BaseException:
                db.rollback()
                raise

    def prepare_action(self, review: KnowledgeGovernanceReview, decision: str,
                       reason: str) -> KnowledgeGovernanceActionPlan:
        self._same_authority()
        if not isinstance(review, KnowledgeGovernanceReview) or decision not in DECISION_VERDICTS:
            raise ValueError("invalid review or decision")
        expected = DECISION_VERDICTS[decision]
        if review.verdict not in ((expected,) if isinstance(expected, str) else expected):
            raise GovernanceWriteError("decision_verdict_mismatch")
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("reason must be nonempty")
        current = self.governance_service.review_conflict(
            tuple(KnowledgeClaimSource(*item) for item in review.memory_versions))
        if current != review or current.verdict == "unverifiable":
            raise GovernanceWriteError("stale_or_untrusted_review")
        targets = _targets(current)
        if not targets:
            raise GovernanceWriteError("insufficient_evidence_no_authoritative_target")
        with closing(_read_database(self.database)) as db:
            db.execute("BEGIN")
            _, instance_id = _meta(db)
            states = tuple(_verified_current_state(db, t.memory_id, t.memory_version) for t in targets)
        plan = KnowledgeGovernanceActionPlan(
            "governance_action_" + "0" * 64, "0" * 64, instance_id, current,
            current.review_id, current.assessment_id, current.policy_version,
            decision, targets, states, reason.strip(), _now(), EVENT_INTEGRITY_VERSION)
        digest = _digest(_plan_payload(plan))
        return replace(plan, action_id="governance_action_" + digest, action_digest=digest)

    def _approval(self, plan: KnowledgeGovernanceActionPlan,
                  credential: ApprovalCredential) -> VerifiedApproval:
        verifier = self._approval_verifier
        if verifier is None:
            raise GovernanceWriteError("approval_verifier_unconfigured")
        if not isinstance(credential, ApprovalCredential):
            raise GovernanceWriteError("approval_invalid")
        try:
            claim = verifier.verify(credential)
        except Exception as error:
            raise GovernanceWriteError("approval_invalid") from error
        if not isinstance(claim, VerifiedApproval):
            raise GovernanceWriteError("approval_invalid")
        for name in ("issuer", "approval_id", "actor_id", "action_digest", "database_instance_id",
                     "scopes", "target_memory_versions", "issued_at", "expires_at", "nonce", "key_id"):
            if getattr(claim, name) != getattr(credential, name):
                raise GovernanceWriteError("approval_claim_mismatch")
        if (not all(isinstance(x, str) and x for x in (claim.issuer, claim.approval_id,
                claim.actor_id, claim.nonce)) or type(claim.issued_at) is not int
                or type(claim.expires_at) is not int or not claim.issued_at <= time.time() < claim.expires_at):
            raise GovernanceWriteError("approval_expired_or_invalid")
        if claim.action_digest != plan.action_digest or claim.database_instance_id != plan.database_instance_id:
            raise GovernanceWriteError("approval_action_mismatch")
        targets = tuple((t.memory_id, t.memory_version) for t in plan.targets)
        if (claim.target_memory_versions != targets or not isinstance(claim.scopes, tuple)
                or "decision:" + plan.decision not in claim.scopes
                or any("memory:" + mid + ":" + str(version) not in claim.scopes for mid, version in targets)):
            raise GovernanceWriteError("approval_scope_denied")
        return claim

    def _validate_plan(self, plan: KnowledgeGovernanceActionPlan) -> None:
        if not isinstance(plan, KnowledgeGovernanceActionPlan):
            raise ValueError("invalid action plan")
        if plan.action_digest != _digest(_plan_payload(plan)):
            raise GovernanceWriteError("action_digest_mismatch")
        if plan.targets != _targets(plan.review):
            raise GovernanceWriteError("action_targets_mismatch")
        expected = DECISION_VERDICTS[plan.decision]
        if plan.review.verdict not in ((expected,) if isinstance(expected, str) else expected):
            raise GovernanceWriteError("decision_verdict_mismatch")

    def _insert_event(self, db: sqlite3.Connection, values: tuple) -> int:
        cursor = db.execute("INSERT INTO knowledge_governance_state_events "
                            "(event_seq,event_id,action_id,memory_id,memory_version,previous_state,new_state,created_at,event_hash,integrity_version) "
                            "VALUES (?,?,?,?,?,?,?,?,?,?)", values)
        return cursor.lastrowid

    def commit_action(self, plan: KnowledgeGovernanceActionPlan,
                      approval: ApprovalCredential) -> KnowledgeGovernanceActionResult:
        if self._approval_verifier is None:
            raise GovernanceWriteError("approval_verifier_unconfigured")
        self._same_authority()
        self._validate_plan(plan)
        claim = self._approval(plan, approval)  # External verification occurs before the write lock.
        try:
            with closing(_database(self.database)) as db:
                try:
                    db.execute("BEGIN IMMEDIATE")
                    if _meta(db)[1] != plan.database_instance_id:
                        raise GovernanceWriteError("database_instance_mismatch")
                    _verified_history(db)
                    prior = db.execute("SELECT action_id,action_digest,approval_id,actor_id,issuer "
                                       "FROM knowledge_governance_actions WHERE action_id=? OR approval_id=?",
                                       (plan.action_id, claim.approval_id)).fetchall()
                    if prior:
                        if (len(prior) == 1 and prior[0]["action_id"] == plan.action_id
                                and prior[0]["action_digest"] == plan.action_digest
                                and prior[0]["approval_id"] == claim.approval_id
                                and prior[0]["actor_id"] == claim.actor_id
                                and prior[0]["issuer"] == claim.issuer):
                            result = _read_result(db, plan.action_id, retry=True)
                            db.commit()
                            return result
                        raise GovernanceWriteError("approval_replay_or_action_identity_conflict")
                    sources = tuple(KnowledgeClaimSource(*item) for item in plan.review.memory_versions)
                    fresh = self.governance_service.review_conflict(sources)
                    if fresh != plan.review or fresh.verdict == "unverifiable":
                        raise GovernanceWriteError("stale_or_untrusted_review")
                    if _targets(fresh) != plan.targets:
                        raise GovernanceWriteError("action_targets_mismatch")
                    if time.time() >= claim.expires_at:
                        raise GovernanceWriteError("approval_expired_or_invalid")
                    for target, expected in zip(plan.targets, plan.expected_current_states):
                        row = db.execute("SELECT source_reflection_id FROM memories WHERE memory_id=?",
                                         (target.memory_id,)).fetchone()
                        current_version = db.execute("SELECT MAX(version) FROM memory_versions WHERE memory_id=?",
                                                     (target.memory_id,)).fetchone()[0]
                        if row is None or current_version != target.memory_version:
                            raise GovernanceWriteError("historical_source_version")
                        if row[0] != target.reflection_id:
                            raise GovernanceWriteError("reflection_identity_changed")
                        current_state = _verified_current_state(db, target.memory_id, target.memory_version)
                        if current_state != expected:
                            raise GovernanceWriteError("state_precondition_failed")
                        if plan.decision == "request_review" and current_state is not None:
                            raise GovernanceWriteError("state_transition_forbidden")
                        if plan.decision == "flag_conflict" and current_state == "conflict_flagged":
                            raise GovernanceWriteError("state_transition_forbidden")
                    committed = _now()
                    state = ("conflict_flagged" if plan.decision == "flag_conflict" else
                             "needs_review" if plan.decision == "request_review" else None)
                    events = []
                    if plan.decision in STATE_DECISIONS:
                        last_sequence = db.execute(
                            "SELECT seq FROM sqlite_sequence WHERE name='knowledge_governance_state_events'").fetchone()
                        highest = db.execute("SELECT MAX(event_seq) FROM knowledge_governance_state_events").fetchone()[0]
                        next_sequence = max(last_sequence[0] if last_sequence else 0, highest or 0) + 1
                        for target, previous in zip(plan.targets, plan.expected_current_states):
                            payload = (EVENT_INTEGRITY_VERSION, next_sequence, plan.action_id,
                                       target.memory_id, target.memory_version, previous, state, committed)
                            events.append((next_sequence, "governance_event_" + _digest(payload), plan.action_id,
                                           target.memory_id, target.memory_version, previous, state,
                                           committed, _digest(payload), EVENT_INTEGRITY_VERSION))
                            next_sequence += 1
                    aggregate = _digest([{"event_seq": item[0], "event_id": item[1],
                                          "event_hash": item[8]} for item in events])
                    db.execute("INSERT INTO knowledge_governance_actions VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                               (plan.action_id, plan.action_digest, plan.database_instance_id,
                                plan.review_id, plan.assessment_id, plan.policy_version, plan.decision,
                                claim.approval_id, claim.actor_id, claim.issuer, plan.reason,
                                _json(plan.review.reason_codes), _json(plan.review.source_fingerprints),
                                _json([asdict(t) for t in plan.targets]),
                                _json(plan.expected_current_states), committed, aggregate,
                                EVENT_INTEGRITY_VERSION))
                    sequences = tuple(self._insert_event(db, item) for item in events)
                    if len(sequences) != (len(plan.targets) if state else 0):
                        raise GovernanceWriteError("event_count_mismatch")
                    if db.execute("SELECT 1 FROM sqlite_master WHERE name='knowledge_governance_review_sources'").fetchone() is None:
                        raise GovernanceWriteError("review_source_schema_unavailable")
                    review_bytes = serialize_review(fresh)
                    db.execute("INSERT INTO knowledge_governance_review_sources VALUES (?,?,?,?,?,?,?,?)",
                               (plan.action_id, plan.database_instance_id, fresh.review_id,
                                fresh.assessment_id, _json(fresh.memory_versions), review_bytes,
                                _review_source_digest(plan.action_id, plan.database_instance_id,
                                                      fresh, review_bytes), committed))
                    result = _read_result(db, plan.action_id)
                    db.commit()
                    return result
                except BaseException:
                    db.rollback()
                    raise
        except GovernanceWriteError:
            raise
        except sqlite3.OperationalError as error:
            raise GovernanceWriteError("database_busy" if "locked" in str(error).lower() else
                                       "sqlite_write_failed") from error
        except sqlite3.IntegrityError as error:
            raise GovernanceWriteError("governance_integrity_conflict") from error

    def get_action(self, action_id: str) -> KnowledgeGovernanceActionResult | None:
        if not isinstance(action_id, str) or not action_id.startswith("governance_action_"):
            raise ValueError("invalid action ID")
        with closing(_read_database(self.database)) as db:
            db.execute("BEGIN")
            _meta(db)
            _verified_history(db)
            return _read_result(db, action_id)

    def get_current_state(self, memory_id: str, memory_version: int) -> str | None:
        if not isinstance(memory_id, str) or not memory_id or type(memory_version) is not int or memory_version < 1:
            raise ValueError("invalid governance target")
        with closing(_read_database(self.database)) as db:
            db.execute("BEGIN")
            _meta(db)
            return _verified_current_state(db, memory_id, memory_version)

    def list_actions(self, memory_id: str | None = None, limit: int = 20) -> tuple[KnowledgeGovernanceActionResult, ...]:
        if type(limit) is not int or not 1 <= limit <= 100:
            raise ValueError("invalid history limit")
        with closing(_read_database(self.database)) as db:
            db.execute("BEGIN")
            _meta(db)
            # Verify the complete action set before filtering. A zero-event
            # action has no second index that could expose a corrupted target.
            _verified_history(db)
            if memory_id is None:
                rows = db.execute("SELECT action_id FROM knowledge_governance_actions "
                                  "ORDER BY committed_at DESC,action_id DESC LIMIT ?", (limit,)).fetchall()
            else:
                if not isinstance(memory_id, str) or not memory_id:
                    raise ValueError("invalid memory ID")
                rows = db.execute("SELECT a.action_id FROM knowledge_governance_actions a WHERE EXISTS "
                                  "(SELECT 1 FROM json_each(a.targets_json) t WHERE "
                                  "json_extract(t.value,'$.memory_id')=?) "
                                  "ORDER BY a.committed_at DESC,a.action_id DESC LIMIT ?",
                                  (memory_id, limit)).fetchall()
            return tuple(_read_result(db, row[0]) for row in rows)
