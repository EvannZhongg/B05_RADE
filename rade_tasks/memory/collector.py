"""Explicit archival of a scene run's original evidence into domain memory."""

import json
import sqlite3
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from typing import Protocol

from .database import encode_json as _json, transaction, utc_now
from .migrations import SCHEMA_VERSION, current_schema_version


TERMINAL = {"completed", "failed", "timed_out", "cancelled", "interrupted"}
STATUSES = TERMINAL | {"running"}


class CollectionConflict(ValueError):
    """An immutable source identity already names different archived evidence."""


class EvidenceEvent(Protocol):
    """Immutable event fields needed by the scene evidence archive."""

    event_id: str
    seq: int
    event_type: str
    turn_id: str | None
    tool_call_id: str | None
    payload: dict[str, object]
    timestamp_utc: datetime


def _utc(value: datetime) -> str:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("Journal timestamp must be timezone-aware")
    return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def make_document(run_id: str, kind: str, source_id: str, content: str, *,
              digest: str | None = None, source_path: str | None = None,
              metadata: dict[str, object] | None = None) -> tuple[object, ...]:
    identity = _json([run_id, kind, source_id])
    document_id = sha256(identity.encode("utf-8")).hexdigest()
    return (document_id, run_id, digest, kind, content,
            sha256(content.encode("utf-8")).hexdigest(), source_path,
            _json(metadata or {}), utc_now())


def _insert_document(db: sqlite3.Connection, row: tuple[object, ...]) -> bool:
    existing = db.execute("SELECT * FROM raw_documents WHERE document_id = ?", (row[0],)).fetchone()
    if existing is not None:
        fields = ("scene_run_id", "scene_digest", "document_type", "content", "content_hash",
                  "source_path", "metadata_json")
        if tuple(existing[field] for field in fields) != row[1:8]:
            raise CollectionConflict(f"raw document identity conflict: {row[0]}")
        return False
    db.execute("""INSERT INTO raw_documents
        (document_id, scene_run_id, scene_digest, document_type, content, content_hash,
         source_path, metadata_json, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""", row)
    return True


def _task_events(events: tuple[EvidenceEvent, ...], task_id: str) -> list[EvidenceEvent]:
    return [event for event in events if event.event_type == "application_scene_task"
            and event.payload.get("task_id") == task_id]


def _run_values(session_id: str, task: dict[str, object], events: tuple[EvidenceEvent, ...]) -> tuple[object, ...]:
    task_id = task.get("task_id")
    if not isinstance(task_id, str) or not task_id:
        raise ValueError("task_id is required for a scene run")
    history = _task_events(events, task_id)
    status = task.get("status")
    if status not in STATUSES:
        raise ValueError(f"unsupported scene task status: {status}")
    starts = [event for event in history if event.payload.get("status") == "running"]
    finishes = [event for event in history if event.payload.get("status") == status and status in TERMINAL]
    return (
        task_id, session_id, task.get("scene_digest"), task.get("filename"),
        _json(task["scene_scope"]) if task.get("scene_scope") is not None else None, task.get("mode"), status,
        task.get("baseline_experiment_id"), task.get("experiment_id"),
        task.get("baseline_expected_value"), task.get("expected_value"),
        _utc(starts[0].timestamp_utc) if starts else None,
        _utc(finishes[-1].timestamp_utc) if finishes else None,
        _json(task["error"]) if task.get("error") is not None else None,
    )


_RUN_COLUMNS = ("scene_run_id", "session_id", "scene_digest", "scene_filename", "scene_scope_json", "mode", "status",
                "baseline_experiment_id", "selected_experiment_id", "baseline_expected_value",
                "final_expected_value", "started_at", "finished_at", "error_json")


def _upsert_run(db: sqlite3.Connection, values: tuple[object, ...]) -> None:
    existing = db.execute("SELECT * FROM scene_runs WHERE scene_run_id = ?", (values[0],)).fetchone()
    if existing is None:
        db.execute(f"INSERT INTO scene_runs ({', '.join(_RUN_COLUMNS)}) VALUES ({', '.join('?' for _ in values)})", values)
        return
    if existing["session_id"] != values[1]:
        raise CollectionConflict(f"scene run session conflict: {values[0]}")
    if existing["status"] in TERMINAL and values[6] == "running":
        return
    if existing["status"] in TERMINAL and values[6] != existing["status"]:
        raise CollectionConflict(f"scene run terminal status conflict: {values[0]}")
    merged = []
    for field, incoming in zip(_RUN_COLUMNS, values):
        old = existing[field]
        if old is not None and incoming is not None and old != incoming and field not in {"status"}:
            raise CollectionConflict(f"scene run field conflict: {values[0]}.{field}")
        merged.append(incoming if incoming is not None else old)
    if tuple(existing[field] for field in _RUN_COLUMNS) != tuple(merged):
        db.execute(f"UPDATE scene_runs SET {', '.join(f'{field} = ?' for field in _RUN_COLUMNS[1:])} "
                   "WHERE scene_run_id = ?", (*merged[1:], values[0]))


def _event_owner(event: EvidenceEvent, known_tasks: set[str]) -> str | None:
    if event.event_type == "application_scene_task":
        owner = event.payload.get("task_id")
        return owner if isinstance(owner, str) else None
    if event.event_type == "job_submitted":
        details = event.payload.get("details")
        owner = details.get("task_id") if isinstance(details, dict) else None
        if isinstance(owner, str):
            if event.turn_id is not None and event.turn_id != owner:
                raise CollectionConflict(f"Job task identity conflict: {event.event_id}")
            return owner
    return event.turn_id if event.turn_id in known_tasks else None


def _insert_events(db: sqlite3.Connection, session_id: str, task_id: str,
                   events: tuple[EvidenceEvent, ...]) -> int:
    known_tasks = {str(event.payload["task_id"]) for event in events
                   if event.event_type == "application_scene_task" and isinstance(event.payload.get("task_id"), str)}
    known_tasks.update(event.payload["details"]["task_id"] for event in events
                       if event.event_type == "job_submitted"
                       and isinstance(event.payload.get("details"), dict)
                       and isinstance(event.payload["details"].get("task_id"), str))
    known_tasks.add(task_id)
    count = 0
    for event in events:
        owner = _event_owner(event, known_tasks)
        if owner is not None and owner != task_id:
            continue
        row = (event.event_id, task_id if owner == task_id else None, session_id, event.seq,
               event.event_type, event.turn_id, event.tool_call_id, _json(event.payload),
               _utc(event.timestamp_utc))
        existing = db.execute("SELECT * FROM interaction_events WHERE event_id = ? OR "
                              "(session_id = ? AND sequence_no = ?)",
                              (event.event_id, session_id, event.seq)).fetchone()
        fields = ("event_id", "scene_run_id", "session_id", "sequence_no", "event_type", "turn_id",
                  "tool_call_id", "payload_json", "timestamp_utc")
        if existing is not None:
            if any(existing[field] != value for field, value in zip(fields, row)
                   if field != "scene_run_id"):
                raise CollectionConflict(f"Journal event identity conflict: {event.event_id}")
            if existing["scene_run_id"] is None and row[1] is not None:
                db.execute("UPDATE interaction_events SET scene_run_id = ? WHERE event_id = ?",
                           (row[1], event.event_id))
            elif existing["scene_run_id"] is not None and row[1] is not None and existing["scene_run_id"] != row[1]:
                raise CollectionConflict(f"Journal event ownership conflict: {event.event_id}")
            continue
        db.execute(f"INSERT INTO interaction_events ({', '.join(fields)}) "
                   "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", row)
        count += 1
    return count


def _reflection_documents(path: Path, session_id: str, task_id: str,
                          digest: str | None) -> list[tuple[object, ...]]:
    if not path.is_file():
        return []
    db = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
    try:
        if db.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'reflections'").fetchone() is None:
            return []
        records = db.execute("SELECT reflection_id, payload FROM reflections").fetchall()
    finally:
        db.close()
    documents = []
    for reflection_id, payload in records:
        data = json.loads(payload)
        source = data.get("source")
        if not isinstance(source, dict) or source.get("session_id") != session_id or source.get("task_id") != task_id:
            continue
        if digest is not None and source.get("scene_digest") != digest:
            raise CollectionConflict(f"reflection scene digest conflict: {reflection_id}")
        documents.append(make_document(task_id, "reflection", reflection_id, payload, digest=digest,
                                   metadata={"source": "reflections.payload", "reflection_id": reflection_id,
                                             "status": data.get("status"),
                                             "reference_experiment_id": data.get("proposal", {}).get("reference_experiment_id"),
                                             "experiment_id": data.get("proposal", {}).get("experiment_id")}))
    return documents


def resolve_task_snapshot(task: dict[str, object], events: tuple[EvidenceEvent, ...]) -> dict[str, object]:
    task_id = task.get("task_id")
    if isinstance(task_id, str) and task.get("status") == "running":
        terminal = [event for event in _task_events(events, task_id) if event.payload.get("status") in TERMINAL]
        if terminal:
            return dict(terminal[-1].payload)
    return task


def archive_scene_run(database: Path, session_id: str, task: dict[str, object],
                      events: tuple[EvidenceEvent, ...], documents: list[tuple[object, ...]], *,
                      reflections_database: Path | None = None) -> dict[str, int]:
    """Atomically retain one scene task's state, events and immutable source documents."""
    if current_schema_version(database) != SCHEMA_VERSION:
        raise ValueError("domain-memory database must be initialized before collection")
    values = _run_values(session_id, task, events)
    task_id, digest = str(values[0]), values[2]
    if reflections_database is not None:
        documents = [*documents, *_reflection_documents(reflections_database, session_id, task_id, digest)]
    with transaction(database) as db:
        _upsert_run(db, values)
        event_count = _insert_events(db, session_id, task_id, events)
        document_count = sum(_insert_document(db, row) for row in documents)
    return {"events_inserted": event_count, "documents_inserted": document_count}
