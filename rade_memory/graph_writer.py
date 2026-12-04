"""Atomic, version-scoped persistence of already validated graph relations."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from .database import transaction
from .graph_candidate_models import GraphExtractionResult
from .graph_evidence import EvidenceValidationError, ValidatedEvidenceBundle, validate_graph_evidence
from .graph_loader import GraphLoadError, load_graph_input
from .graph_validation_models import GraphValidationResult
from .graph_validator import GraphValidationError, GraphValidator
from .migrations import SCHEMA_VERSION


class GraphWriteError(RuntimeError):
    """A graph submission could not be committed without changing trusted facts."""


@dataclass(frozen=True)
class GraphWriteResult:
    memory_id: str
    memory_version: int
    evidence_fingerprint: str
    entity_ids: tuple[str, ...]
    relation_ids: tuple[str, ...]
    inserted_entities: int
    reused_entities: int
    inserted_relations: int
    reused_relations: int
    inserted_evidence: int
    reused_evidence: int


def _plain(value: object) -> object:
    if isinstance(value, Mapping):
        if not all(isinstance(key, str) for key in value):
            raise GraphWriteError("graph properties contain a non-string key")
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise GraphWriteError("graph properties are not JSON-compatible")


def _json(value: object) -> str:
    try:
        return json.dumps(_plain(value), ensure_ascii=False, sort_keys=True,
                          separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError, OverflowError, RecursionError) as error:
        raise GraphWriteError("graph properties cannot be serialized as finite JSON") from error


def _identifier(kind: str, *parts: object) -> str:
    return f"graph_{kind}_{hashlib.sha256(_json([f'rade.graph.{kind}.v1', *parts]).encode('utf-8')).hexdigest()}"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")


def _same_row(db: sqlite3.Connection, table: str, key: str, identifier: str,
              columns: tuple[str, ...], expected: tuple[object, ...]) -> bool:
    # Table and column names are fixed internal constants; values are bound.
    row = db.execute(f"SELECT {','.join(columns)} FROM {table} WHERE {key}=?", (identifier,)).fetchone()
    if row is None:
        return False
    if tuple(row) != expected:
        raise GraphWriteError(f"existing {table} row conflicts with deterministic identity")
    return True


class GraphWriter:
    """Commit 4D.1 decisions to an existing SQLite v1 database, without inference."""

    def __init__(self, database: Path, *, reflections_database: Path | None = None) -> None:
        self.database = Path(database)
        self.reflections_database = (Path(reflections_database)
                                     if reflections_database is not None else None)

    def write(self, evidence: ValidatedEvidenceBundle, extraction: GraphExtractionResult,
              validation: GraphValidationResult, *,
              check_cancelled: Callable[[], None] | None = None) -> GraphWriteResult:
        if (not isinstance(evidence, ValidatedEvidenceBundle)
                or not isinstance(extraction, GraphExtractionResult)
                or not isinstance(validation, GraphValidationResult)):
            raise GraphWriteError("4B evidence, 4C extraction, and 4D validation are required")
        memory_id = evidence.source.memory.memory_id
        version = evidence.source.memory_version.version
        fingerprint = evidence.fingerprint
        if (memory_id != extraction.memory_id or memory_id != validation.memory_id
                or version != extraction.memory_version or version != validation.memory_version
                or fingerprint != extraction.evidence_fingerprint
                or fingerprint != validation.evidence_fingerprint):
            raise GraphWriteError("graph input memory, version, or evidence fingerprint differs")
        if not self.database.is_file():
            raise GraphWriteError("graph database does not exist")
        if (self.reflections_database is not None
                and self.reflections_database.resolve() != self.database.resolve()):
            raise GraphWriteError("external reflection database has no atomic snapshot with graph database")
        cancelled = check_cancelled or (lambda: None)
        cancelled()
        try:
            with transaction(self.database) as db:
                schema = db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='schema_version'").fetchone()
                if schema is None:
                    raise GraphWriteError("domain-memory schema is missing")
                row = db.execute("SELECT version FROM schema_version WHERE id=1").fetchone()
                if row is None or row[0] != SCHEMA_VERSION:
                    raise GraphWriteError("unsupported domain-memory schema version")
                row = db.execute("SELECT MAX(version) FROM memory_versions WHERE memory_id=?", (memory_id,)).fetchone()
                if row is None or row[0] is None:
                    raise GraphWriteError("memory has no current version")
                if row[0] != version:
                    raise GraphWriteError("memory version changed before graph commit")

                # BEGIN IMMEDIATE prevents another writer from changing the database
                # until all read-only 4A/4B/4D checks and inserts have completed.
                fresh = validate_graph_evidence(
                    load_graph_input(self.database, memory_id, version=version),
                    reflections_database=self.reflections_database)
                if fresh.fingerprint != fingerprint:
                    raise GraphWriteError("graph evidence snapshot changed before commit")
                expected_validation = GraphValidator().validate(fresh, extraction)
                if expected_validation != validation:
                    raise GraphWriteError("graph validation result differs from deterministic 4D decision")
                cancelled()

                entities = {item.local_id: item for item in expected_validation.entities}
                used = {local_id for relation in expected_validation.accepted_relations
                        for local_id in (relation.source_local_id, relation.target_local_id)}
                entity_ids: dict[str, str] = {}
                inserted_entities = reused_entities = 0
                for local_id, entity in entities.items():
                    if local_id not in used:
                        continue
                    identifier = _identifier("entity", memory_id, version, entity.entity_type, local_id)
                    canonical_key = identifier
                    properties = _json({
                        "memory_id": memory_id, "memory_version": version,
                        "evidence_fingerprint": fingerprint, "local_id": local_id,
                        "origin": entity.origin, "anchor": entity.anchor,
                        "properties": entity.properties,
                    })
                    values = (entity.entity_type, entity.name, entity.description,
                              canonical_key, properties)
                    if _same_row(db, "graph_entities", "entity_id", identifier,
                                 ("entity_type", "name", "description", "canonical_key", "properties_json"), values):
                        reused_entities += 1
                    else:
                        db.execute("INSERT INTO graph_entities VALUES (?,?,?,?,?,?,?)",
                                   (identifier, *values, _now()))
                        inserted_entities += 1
                    entity_ids[local_id] = identifier
                    cancelled()

                relation_ids = []
                inserted_relations = reused_relations = 0
                inserted_evidence = reused_evidence = 0
                current_sources = {
                    ("raw_document", item.record.document_id)
                    for item in fresh.validated_documents if item.direct_reference
                } | {
                    ("interaction_event", item.record.event_id)
                    for item in fresh.validated_events
                }
                for relation in expected_validation.accepted_relations:
                    if relation.status not in {"hypothesis", "observed"} or not relation.evidence_refs:
                        raise GraphWriteError("accepted relation has unsupported status or no evidence")
                    source_id = entity_ids[relation.source_local_id]
                    target_id = entity_ids[relation.target_local_id]
                    identifier = _identifier("relation", memory_id, version, source_id,
                                             target_id, relation.relation_type)
                    properties = _json({
                        "memory_id": memory_id, "memory_version": version,
                        "evidence_fingerprint": fingerprint,
                        "reason_codes": relation.reason_codes,
                    })
                    values = (source_id, target_id, relation.relation_type, None,
                              relation.status, properties)
                    exists = _same_row(db, "graph_relations", "relation_id", identifier,
                                       ("source_entity_id", "target_entity_id", "relation_type",
                                        "confidence", "status", "properties_json"), values)
                    wanted = set()
                    for ref in relation.evidence_refs:
                        pair = (ref.source_type, ref.source_id)
                        if pair not in current_sources:
                            raise GraphWriteError("relation cites a source outside the current verified evidence")
                        wanted.add((_identifier("evidence", "graph_relation", identifier, *pair), *pair))
                    existing = {
                        (row[0], row[1], row[2])
                        for row in db.execute(
                            "SELECT evidence_id,source_type,source_id FROM knowledge_evidence "
                            "WHERE subject_type='graph_relation' AND subject_id=?", (identifier,))
                    }
                    if exists:
                        if existing != wanted:
                            raise GraphWriteError("existing graph relation evidence differs")
                        reused_relations += 1
                    else:
                        if existing:
                            raise GraphWriteError("orphan graph relation evidence conflicts")
                        db.execute("INSERT INTO graph_relations VALUES (?,?,?,?,?,?,?,?)",
                                   (identifier, *values, _now()))
                        inserted_relations += 1
                    for evidence_id, source_type, source_id_value in sorted(wanted):
                        evidence_values = ("graph_relation", identifier, source_type,
                                           source_id_value, None)
                        if _same_row(db, "knowledge_evidence", "evidence_id", evidence_id,
                                     ("subject_type", "subject_id", "source_type", "source_id", "description"),
                                     evidence_values):
                            reused_evidence += 1
                        else:
                            db.execute("INSERT INTO knowledge_evidence VALUES (?,?,?,?,?,?,?)",
                                       (evidence_id, *evidence_values, _now()))
                            inserted_evidence += 1
                        cancelled()
                    relation_ids.append(identifier)
                    cancelled()
                cancelled()
                return GraphWriteResult(memory_id, version, fingerprint,
                                        tuple(entity_ids.values()), tuple(relation_ids),
                                        inserted_entities, reused_entities,
                                        inserted_relations, reused_relations,
                                        inserted_evidence, reused_evidence)
        except (sqlite3.Error, GraphLoadError, EvidenceValidationError,
                GraphValidationError) as error:
            raise GraphWriteError(f"graph commit failed: {type(error).__name__}") from error
