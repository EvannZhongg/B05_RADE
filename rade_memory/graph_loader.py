"""Read one consistent, unverified graph input snapshot from SQLite."""

import json
import sqlite3
from pathlib import Path

from .graph_models import (
    EvidenceReference,
    EvidenceResolution,
    GraphInputBundle,
    InteractionEventRecord,
    KnowledgeEvidenceRecord,
    MemoryRecord,
    MemoryVersionRecord,
    RawDocumentRecord,
    SceneRunRecord,
)
from .migrations import SCHEMA_VERSION
from .database import sqlite_file_uri
from .read_budget import connect_readonly, remaining


class GraphLoadError(ValueError):
    """Unable to load a consistent graph input snapshot."""


def _reference_items(text: str) -> tuple[EvidenceReference, ...]:
    """Keep each array item's exact JSON slice, order, and duplicate occurrences."""
    try:
        parsed = json.loads(text)
    except (json.JSONDecodeError, ValueError) as error:
        raise GraphLoadError("invalid memory version evidence_json") from error
    if not isinstance(parsed, dict) or not isinstance(parsed.get("evidence"), list):
        return ()

    decoder = json.JSONDecoder()

    def skip(position: int) -> int:
        while position < len(text) and text[position].isspace():
            position += 1
        return position

    position = skip(0) + 1  # opening top-level object
    slices: list[tuple[str, object]] = []
    while True:
        position = skip(position)
        if text[position] == "}":
            break
        key, position = decoder.raw_decode(text, position)
        position = skip(position)
        position = skip(position + 1)  # colon
        if key == "evidence" and text[position] == "[":
            position += 1
            current: list[tuple[str, object]] = []
            while True:
                position = skip(position)
                if text[position] == "]":
                    position += 1
                    break
                start = position
                item, position = decoder.raw_decode(text, position)
                current.append((text[start:position], item))
                position = skip(position)
                if text[position] == ",":
                    position += 1
                else:
                    position += 1  # closing array bracket
                    break
            slices = current  # JSON parsing selects the last duplicate object key.
        else:
            _, position = decoder.raw_decode(text, position)
        position = skip(position)
        if text[position] == ",":
            position += 1
        else:
            break

    def field(item: object, name: str) -> str | None:
        value = item.get(name) if isinstance(item, dict) else None
        return value if isinstance(value, str) else None

    return tuple(EvidenceReference(raw, field(item, "source_type"), field(item, "source_id"),
                                   field(item, "description")) for raw, item in slices)


def _schema_version(db: sqlite3.Connection) -> None:
    exists = db.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'schema_version'").fetchone()
    if exists is None:
        raise GraphLoadError("domain-memory schema_version table is missing")
    row = db.execute("SELECT version FROM schema_version WHERE id = 1").fetchone()
    if row is None or row["version"] != SCHEMA_VERSION:
        raise GraphLoadError("unsupported domain-memory schema version")


def _load(db: sqlite3.Connection, memory_id: str, version: int | None) -> GraphInputBundle:
    _schema_version(db)
    row = db.execute("SELECT * FROM memories WHERE memory_id = ?", (memory_id,)).fetchone()
    if row is None:
        raise GraphLoadError(f"memory not found: {memory_id}")
    current_memory = dict(row)
    if version is None:
        row = db.execute("SELECT * FROM memory_versions WHERE memory_id = ? "
                         "ORDER BY version DESC LIMIT 1", (memory_id,)).fetchone()
    else:
        row = db.execute("SELECT * FROM memory_versions WHERE memory_id = ? AND version = ?",
                         (memory_id, version)).fetchone()
    if row is None:
        raise GraphLoadError(f"memory version not found: {memory_id}, version={version}")
    memory_version = MemoryVersionRecord(**dict(row))
    snapshot = db.execute(
        "SELECT memory_row_json FROM memory_version_snapshots WHERE memory_id=? AND version=?",
        (memory_id, memory_version.version),
    ).fetchone()
    if snapshot is not None:
        try:
            historical = json.loads(snapshot[0])
            if (not isinstance(historical, dict) or set(historical) != set(current_memory)
                    or historical["memory_id"] != memory_id
                    or any(historical[key] != current_memory[key] for key in
                           ("source_scene_run_id", "source_reflection_id", "summary_method", "created_at"))):
                raise ValueError("historical memory identity differs")
            memory = MemoryRecord(**historical)
        except (TypeError, ValueError, KeyError) as error:
            raise GraphLoadError("invalid historical memory row snapshot") from error
    else:
        memory = MemoryRecord(**current_memory)
    try:
        json.loads(memory_version.content_json)
    except (json.JSONDecodeError, ValueError) as error:
        raise GraphLoadError("invalid memory version content_json") from error

    scene_run = None
    run_documents: tuple[RawDocumentRecord, ...] = ()
    run_events: tuple[InteractionEventRecord, ...] = ()
    if memory.source_scene_run_id is not None:
        run_row = db.execute("SELECT * FROM scene_runs WHERE scene_run_id = ?",
                             (memory.source_scene_run_id,)).fetchone()
        if run_row is not None:
            scene_run = SceneRunRecord(**dict(run_row))
            run_documents = tuple(RawDocumentRecord(**dict(item)) for item in db.execute(
                "SELECT * FROM raw_documents WHERE scene_run_id = ? ORDER BY created_at, document_id",
                (scene_run.scene_run_id,)))
            run_events = tuple(InteractionEventRecord(**dict(item)) for item in db.execute(
                "SELECT * FROM interaction_events WHERE scene_run_id = ? ORDER BY sequence_no, event_id",
                (scene_run.scene_run_id,)))

    references = (_reference_items(memory_version.evidence_json)
                  if memory_version.evidence_json is not None else ())
    resolutions = []
    for reference in references:
        document = event = None
        if reference.source_type == "raw_document" and reference.source_id is not None:
            item = db.execute("SELECT * FROM raw_documents WHERE document_id = ?",
                              (reference.source_id,)).fetchone()
            if item is not None:
                document = RawDocumentRecord(**dict(item))
        elif reference.source_type == "interaction_event" and reference.source_id is not None:
            item = db.execute("SELECT * FROM interaction_events WHERE event_id = ?",
                              (reference.source_id,)).fetchone()
            if item is not None:
                event = InteractionEventRecord(**dict(item))
        resolutions.append(EvidenceResolution(reference, document, event))
    evidence_links = tuple(KnowledgeEvidenceRecord(**dict(item)) for item in db.execute(
        "SELECT * FROM knowledge_evidence WHERE subject_type = 'memory' AND subject_id = ? "
        "ORDER BY created_at, evidence_id", (memory_id,)))
    return GraphInputBundle(memory, memory_version, scene_run, run_documents, run_events,
                            references, tuple(resolutions), evidence_links)


def load_graph_input(database: Path, memory_id: str, *, version: int | None = None) -> GraphInputBundle:
    """Load a version and its raw references in one read-only SQLite transaction."""
    database = Path(database)
    if not database.is_file():
        raise GraphLoadError(f"database not found: {database}")
    if version is not None and (type(version) is not int or version < 1):
        raise GraphLoadError("version must be a positive integer")
    try:
        db = connect_readonly(sqlite_file_uri(database, mode="ro"),
                              timeout=5.0, isolation_level=None)
    except sqlite3.Error as error:
        raise GraphLoadError(f"cannot open database: {error}") from error
    try:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA query_only = ON")
        if remaining() is None:
            db.execute("PRAGMA busy_timeout = 5000")
        db.execute("BEGIN")
        result = _load(db, memory_id, version)
        db.rollback()
        return result
    except sqlite3.Error as error:
        db.rollback()
        raise GraphLoadError(f"cannot read graph input: {error}") from error
    except BaseException:
        db.rollback()
        raise
    finally:
        db.close()
