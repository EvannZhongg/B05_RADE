"""Conservative candidate facts from archived terminal errors.

These records describe an observed failure. They do not infer a cause,
remedy, or independent experiment, and never become graph authority.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path

from .database import sqlite_file_uri, transaction
from .knowledge_governance_query import read_verified_governance
from .migrations import SCHEMA_VERSION, current_schema_version
from .summarizer import _json, _now, _write_memories


TERMINAL_FAILURES = frozenset({"failed", "timed_out", "cancelled", "interrupted"})


def _identity(document_id: str) -> str:
    return "failure_fact_" + hashlib.sha256(document_id.encode("ascii")).hexdigest()


def _event_identity(event_id: str) -> str:
    return "failure_event_" + hashlib.sha256(event_id.encode("utf-8")).hexdigest()


def _claim(run_id: str, status: str, document_id: str, error_type: str) -> dict[str, object]:
    observation = f"Scene task {run_id} ended as {status} with {error_type}."
    return {
        "memory_type": "failure_lesson", "title": f"Observed {error_type} ({status})",
        "summary": observation, "problem": observation, "cause": "", "strategy": "",
        "outcome": status, "experience_rule": "Inspect the linked error before proposing a remedy.",
        "scenario_features": {},
        "applicable_conditions": {"observed_run_status": status, "observed_stage": "scene_task"},
        "confidence": 0.0, "status": "candidate",
        "source_scene_run_id": run_id, "source_error_document_id": document_id,
        "generated_method": "deterministic_failure_fact_v1",
        "evidence": [{"source_type": "raw_document", "source_id": document_id,
                      "description": "Archived terminal task error"}],
    }


def _event_claim(run_id: str, status: str, event_id: str, event_type: str,
                 payload_hash: str) -> dict[str, object]:
    observation = f"Scene task {run_id} recorded {event_type} while its final status was {status}."
    return {
        "memory_type": "failure_lesson", "title": f"Observed {event_type}",
        "summary": observation, "problem": observation, "cause": "", "strategy": "",
        "outcome": event_type, "experience_rule": "Inspect the linked event before proposing a remedy.",
        "scenario_features": {},
        "applicable_conditions": {"observed_run_status": status, "observed_stage": event_type},
        "confidence": 0.0, "status": "candidate",
        "source_scene_run_id": run_id, "source_event_id": event_id,
        "source_payload_sha256": payload_hash,
        "generated_method": "deterministic_failure_event_v1",
        "evidence": [{"source_type": "interaction_event", "source_id": event_id,
                      "description": "Archived failed tool or experiment event"}],
    }


class FailureExperienceService:
    def __init__(self, database: Path) -> None:
        self.database = Path(database)

    def record(self, scene_run_id: str) -> str | None:
        """Create at most one candidate for an authentic archived task error."""
        if current_schema_version(self.database) != SCHEMA_VERSION:
            raise ValueError("domain-memory database must be initialized")
        with transaction(self.database) as db:
            governance = read_verified_governance(db)
            run = db.execute("SELECT status FROM scene_runs WHERE scene_run_id=?",
                             (scene_run_id,)).fetchone()
            if run is None or run["status"] not in TERMINAL_FAILURES:
                return None
            rows = db.execute(
                "SELECT document_id,content,content_hash FROM raw_documents "
                "WHERE scene_run_id=? AND document_type='error' ORDER BY document_id",
                (scene_run_id,),
            ).fetchall()
            if len(rows) != 1:
                return None
            row = rows[0]
            if hashlib.sha256(row["content"].encode("utf-8")).hexdigest() != row["content_hash"]:
                raise ValueError("archived failure document hash differs")
            try:
                error = json.loads(row["content"])
            except (TypeError, ValueError):
                return None
            error_type = error.get("type") if isinstance(error, dict) else None
            if (not isinstance(error_type, str) or not error_type
                    or len(error_type) > 128 or not error_type.isidentifier()):
                return None
            memory_id = _identity(row["document_id"])
            claim = _claim(scene_run_id, run["status"], row["document_id"], error_type)
            existing = db.execute("SELECT memory_id FROM memories WHERE memory_id=?",
                                  (memory_id,)).fetchone()
            if existing is not None:
                self._verify_existing(db, governance, memory_id, claim)
                return memory_id
            if governance.for_target(memory_id, 1).state is not None:
                raise ValueError("failure candidate is blocked by governance")
            _write_memories(db, scene_run_id, [claim], method="deterministic",
                            memory_ids=(memory_id,), change_reason="Observed archived task failure")
            now = _now()
            db.execute("INSERT INTO summary_runs VALUES (?, 'deterministic', 'completed', NULL, ?, ?) "
                       "ON CONFLICT(scene_run_id,summary_method) DO UPDATE SET "
                       "status='completed',error_message=NULL,updated_at=excluded.updated_at",
                       (scene_run_id, now, now))
            return memory_id

    def record_events(self, scene_run_id: str) -> tuple[str, ...]:
        """Capture failed tool/experiment events from a completed run as facts."""
        if current_schema_version(self.database) != SCHEMA_VERSION:
            raise ValueError("domain-memory database must be initialized")
        with transaction(self.database) as db:
            governance = read_verified_governance(db)
            run = db.execute("SELECT status FROM scene_runs WHERE scene_run_id=?",
                             (scene_run_id,)).fetchone()
            if run is None or run["status"] != "completed":
                return ()
            events = db.execute(
                "SELECT event_id,event_type,payload_json FROM interaction_events "
                "WHERE scene_run_id=? AND event_type IN ('tool_failed','job_failed') "
                "ORDER BY sequence_no,event_id LIMIT 100",
                (scene_run_id,),
            ).fetchall()
            ids = []
            for event in events:
                try:
                    payload = json.loads(event["payload_json"])
                except (TypeError, ValueError):
                    continue
                if not isinstance(payload, dict) or payload.get("status") != "failed":
                    continue
                event_id = event["event_id"]
                memory_id = _event_identity(event_id)
                claim = _event_claim(scene_run_id, run["status"], event_id,
                                     event["event_type"],
                                     hashlib.sha256(event["payload_json"].encode("utf-8")).hexdigest())
                existing = db.execute("SELECT 1 FROM memories WHERE memory_id=?",
                                      (memory_id,)).fetchone()
                if existing is not None:
                    self._verify_existing(db, governance, memory_id, claim)
                else:
                    if governance.for_target(memory_id, 1).state is not None:
                        raise ValueError("failure event candidate is blocked by governance")
                    _write_memories(db, scene_run_id, [claim], method="deterministic",
                                    memory_ids=(memory_id,),
                                    change_reason="Observed archived failed tool or experiment")
                ids.append(memory_id)
            if ids:
                now = _now()
                db.execute("INSERT INTO summary_runs VALUES (?, 'deterministic', 'completed', NULL, ?, ?) "
                           "ON CONFLICT(scene_run_id,summary_method) DO UPDATE SET "
                           "status='completed',error_message=NULL,updated_at=excluded.updated_at",
                           (scene_run_id, now, now))
            return tuple(ids)

    @staticmethod
    def _verify_existing(db: sqlite3.Connection, governance, memory_id: str,
                         claim: dict[str, object]) -> None:
        row = db.execute("SELECT memory_type,source_scene_run_id,source_reflection_id,"
                         "summary_method,status FROM memories WHERE memory_id=?", (memory_id,)).fetchone()
        version = db.execute("SELECT version,content_json FROM memory_versions WHERE memory_id=?",
                             (memory_id,)).fetchall()
        refs = db.execute("SELECT source_type,source_id FROM knowledge_evidence "
                          "WHERE subject_type='memory' AND subject_id=?", (memory_id,)).fetchall()
        reference = claim["evidence"][0]
        if (tuple(row) != ("failure_lesson", claim["source_scene_run_id"], None,
                           "deterministic", "candidate") or len(version) != 1
                or tuple(version[0]) != (1, _json(claim))
                or [tuple(ref) for ref in refs] != [(reference["source_type"], reference["source_id"])]
                or governance.for_target(memory_id, 1).state is not None):
            raise ValueError("existing failure candidate differs from archived evidence")

    def query(self, *, limit: int = 5) -> tuple[dict[str, object], ...]:
        """Return only candidates that still match their source and governance."""
        if type(limit) is not int or not 1 <= limit <= 20:
            raise ValueError("limit must be between 1 and 20")
        if current_schema_version(self.database) != SCHEMA_VERSION:
            return ()
        db = sqlite3.connect(sqlite_file_uri(self.database, mode="ro"), uri=True, timeout=0.1)
        db.row_factory = sqlite3.Row
        try:
            db.execute("PRAGMA query_only=ON")
            db.execute("BEGIN")
            governance = read_verified_governance(db)
            rows = db.execute(
                "SELECT m.memory_id,m.source_scene_run_id,v.content_json "
                "FROM memories m JOIN memory_versions v ON v.memory_id=m.memory_id AND v.version=1 "
                "WHERE m.summary_method='deterministic' AND m.memory_type='failure_lesson' "
                "AND m.status='candidate' ORDER BY m.created_at DESC,m.memory_id LIMIT ?",
                (limit * 4,),
            ).fetchall()
            result = []
            for row in rows:
                try:
                    stored = json.loads(row["content_json"])
                except (TypeError, ValueError):
                    continue
                if isinstance(stored, dict) and stored.get("generated_method") == "deterministic_failure_event_v1":
                    event = db.execute(
                        "SELECT event_id,event_type,payload_json FROM interaction_events "
                        "WHERE event_id=? AND scene_run_id=?",
                        (stored.get("source_event_id"), row["source_scene_run_id"]),
                    ).fetchone()
                    run = db.execute("SELECT status FROM scene_runs WHERE scene_run_id=?",
                                     (row["source_scene_run_id"],)).fetchone()
                    if event is None or run is None or run["status"] != "completed" or event["event_type"] not in {
                        "tool_failed", "job_failed"
                    }:
                        continue
                    try:
                        payload = json.loads(event["payload_json"])
                    except (TypeError, ValueError):
                        continue
                    if not isinstance(payload, dict) or payload.get("status") != "failed":
                        continue
                    claim = _event_claim(row["source_scene_run_id"], run["status"],
                                         event["event_id"], event["event_type"],
                                         hashlib.sha256(event["payload_json"].encode("utf-8")).hexdigest())
                    if row["memory_id"] != _event_identity(event["event_id"]) or row["content_json"] != _json(claim):
                        continue
                    try:
                        self._verify_existing(db, governance, row["memory_id"], claim)
                    except ValueError:
                        continue
                    result.append({"memory_id": row["memory_id"], "memory_version": 1,
                                   "memory_type": "failure_lesson", "status": "candidate",
                                   "observed_status": "completed", "observed_stage": event["event_type"],
                                   "error_type": None, "source_scene_run_id": row["source_scene_run_id"],
                                   "evidence_refs": [["interaction_event", event["event_id"]]],
                                   "cause_verified": False, "remedy_verified": False})
                    if len(result) == limit:
                        break
                    continue
                document = db.execute(
                    "SELECT document_id,content,content_hash FROM raw_documents "
                    "WHERE scene_run_id=? AND document_type='error'",
                    (row["source_scene_run_id"],),
                ).fetchall()
                run = db.execute("SELECT status FROM scene_runs WHERE scene_run_id=?",
                                 (row["source_scene_run_id"],)).fetchone()
                if len(document) != 1 or run is None or run["status"] not in TERMINAL_FAILURES:
                    continue
                source = document[0]
                if hashlib.sha256(source["content"].encode("utf-8")).hexdigest() != source["content_hash"]:
                    continue
                try:
                    error = json.loads(source["content"])
                except (TypeError, ValueError):
                    continue
                error_type = error.get("type") if isinstance(error, dict) else None
                if not isinstance(error_type, str) or not error_type.isidentifier():
                    continue
                claim = _claim(row["source_scene_run_id"], run["status"], source["document_id"], error_type)
                if row["memory_id"] != _identity(source["document_id"]) or row["content_json"] != _json(claim):
                    continue
                try:
                    self._verify_existing(db, governance, row["memory_id"], claim)
                except ValueError:
                    continue
                result.append({"memory_id": row["memory_id"], "memory_version": 1,
                               "memory_type": "failure_lesson", "status": "candidate",
                               "observed_status": run["status"], "observed_stage": "scene_task",
                               "error_type": error_type,
                               "source_scene_run_id": row["source_scene_run_id"],
                               "evidence_refs": [["raw_document", source["document_id"]]],
                               "cause_verified": False, "remedy_verified": False})
                if len(result) == limit:
                    break
            return tuple(result)
        finally:
            db.rollback()
            db.close()
