"""Explicit coordination and read-only access for RADE's graph pipeline."""

from __future__ import annotations

import sqlite3
import json
import re
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from agent_core.llm import LLMProvider
from agent_core.turn_control import AgentCancelled
from agent_core.session import Session
from agent_core.workspace import Workspace

from .collector import collect_scene_run
from .database import sqlite_file_uri
from .graph_evidence import validate_graph_evidence
from .graph_extractor import GraphExtractor, _allowed_refs, _anchors
from .graph_candidate_models import CandidateEvidenceRef, GraphEntityCandidate, GraphRelationCandidate, GraphExtractionResult
from .graph_loader import load_graph_input
from .graph_validator import GraphValidator
from .graph_writer import GraphWriteResult, GraphWriter, _identifier
from .migrations import SCHEMA_VERSION, current_schema_version, initialize_database
from .summarizer import MemorySummarizer
from .read_budget import connect_readonly, check_deadline


class GraphServiceError(RuntimeError):
    """The shared graph service is unavailable or received an invalid request."""


class _ReadSnapshot(sqlite3.Connection):
    """Read connection with an independent SQLite commit observer."""


@dataclass(frozen=True)
class MemoryGraphResult:
    memory_id: str
    status: str
    entity_count: int = 0
    relation_count: int = 0
    observed_count: int = 0
    hypothesis_count: int = 0
    rejected_count: int = 0
    error_code: str | None = None
    write_result: GraphWriteResult | None = None


@dataclass(frozen=True)
class GraphPipelineResult:
    scene_run_id: str
    status: str
    memory_ids: tuple[str, ...] = ()
    successful_memories: int = 0
    failed_memories: int = 0
    skipped_memories: int = 0
    entity_count: int = 0
    relation_count: int = 0
    observed_count: int = 0
    hypothesis_count: int = 0
    error_codes: tuple[str, ...] = ()
    results: tuple[MemoryGraphResult, ...] = ()


@dataclass(frozen=True)
class GraphRelationView:
    relation_id: str
    source_entity_id: str
    source_entity_type: str
    target_entity_id: str
    target_entity_type: str
    relation_type: str
    status: str
    memory_id: str
    memory_version: int
    evidence_refs: tuple[tuple[str, str], ...]
    status_note: str | None = None


class GraphService:
    """Compose existing components; never make an LLM result authoritative."""

    def __init__(self, database: Path, *, reflections_database: Path | None = None) -> None:
        self.database = Path(database)
        self.reflections_database = (Path(reflections_database) if reflections_database is not None
                                     else self.database)
        if self.reflections_database.resolve() != self.database.resolve():
            raise GraphServiceError("external reflection database cannot share an atomic graph snapshot")

    def initialize(self) -> None:
        """Explicitly add v1 memory tables to the existing authority database."""
        initialize_database(self.database)

    def _require_schema(self) -> None:
        if current_schema_version(self.database) != SCHEMA_VERSION:
            raise GraphServiceError("shared knowledge database requires schema version 1")

    def _verified_existing(self, db: sqlite3.Connection, memory_id: str, version: int):
        """Verify a whole persisted version without trusting a selected relation alone."""
        rows = db.execute(
            "SELECT r.* FROM graph_relations AS r WHERE "
            "(json_extract(r.properties_json,'$.memory_id')=? AND "
            "json_extract(r.properties_json,'$.memory_version')=?) OR EXISTS ("
            "SELECT 1 FROM graph_entities AS e WHERE e.entity_id IN "
            "(r.source_entity_id,r.target_entity_id) AND "
            "json_extract(e.properties_json,'$.memory_id')=? AND "
            "json_extract(e.properties_json,'$.memory_version')=?) "
            "ORDER BY r.relation_id LIMIT 501",
            (memory_id, version, memory_id, version)).fetchall()
        if len(rows) > 500:
            raise GraphServiceError("graph_verification_budget_exceeded")
        if not rows:
            return (), {}
        # The read transaction pins graph rows. data_version detects a commit
        # while 4A/4B use their own read connections to load authority data.
        before = db._monitor_version
        try:
            evidence = validate_graph_evidence(
                load_graph_input(self.database, memory_id, version=version),
                reflections_database=self.database)
        except Exception as error:
            raise GraphServiceError("stale_graph") from error
        if db._monitor.execute("PRAGMA data_version").fetchone()[0] != before:
            raise GraphServiceError("graph_snapshot_changed")
        fingerprint = evidence.fingerprint
        if not re.fullmatch(r"[0-9a-f]{64}", fingerprint):
            raise GraphServiceError("stale_graph")
        try:
            anchors = _anchors(evidence)
        except Exception as error:
            raise GraphServiceError("stale_graph") from error
        by_anchor = {item.local_id: item for item in anchors}
        direct_refs = _allowed_refs(evidence)
        verified = {}
        for row in rows:
            try:
                props = json.loads(row["properties_json"])
            except (TypeError, ValueError) as error:
                raise GraphServiceError("graph_evidence_incomplete") from error
            if (not isinstance(props, dict) or props.get("memory_id") != memory_id
                    or props.get("memory_version") != version):
                raise GraphServiceError("graph_evidence_incomplete")
            stored = props.get("evidence_fingerprint")
            if not isinstance(stored, str) or not re.fullmatch(r"[0-9a-f]{64}", stored):
                raise GraphServiceError("graph_evidence_incomplete")
            if stored != fingerprint:
                raise GraphServiceError("stale_graph")
            if row["status"] not in {"observed", "hypothesis"}:
                raise GraphServiceError("graph_evidence_incomplete")
            endpoints = []
            for entity_id in (row["source_entity_id"], row["target_entity_id"]):
                entity = db.execute("SELECT * FROM graph_entities WHERE entity_id=?", (entity_id,)).fetchone()
                if entity is None:
                    raise GraphServiceError("graph_evidence_incomplete")
                try:
                    metadata = json.loads(entity["properties_json"])
                except (TypeError, ValueError) as error:
                    raise GraphServiceError("graph_evidence_incomplete") from error
                if (not isinstance(metadata, dict) or metadata.get("memory_id") != memory_id
                        or metadata.get("memory_version") != version
                        or metadata.get("evidence_fingerprint") != fingerprint):
                    raise GraphServiceError("graph_evidence_incomplete")
                local_id = metadata.get("local_id")
                if (not isinstance(local_id, str) or entity_id != _identifier(
                        "entity", memory_id, version, entity["entity_type"], local_id)
                        or entity["canonical_key"] != entity_id):
                    raise GraphServiceError("graph_evidence_incomplete")
                if metadata.get("origin") == "deterministic":
                    candidate = by_anchor.get(local_id)
                    if (candidate is None or candidate.entity_type != entity["entity_type"]
                            or candidate.name != entity["name"] or candidate.description != entity["description"]
                            or dict(candidate.anchor or {}) != metadata.get("anchor")
                            or dict(candidate.properties) != metadata.get("properties")):
                        raise GraphServiceError("stale_graph")
                elif metadata.get("origin") == "llm":
                    if (entity["entity_type"] not in {"Problem", "Cause"}
                            or metadata.get("anchor") is not None or metadata.get("properties") != {}):
                        raise GraphServiceError("graph_evidence_incomplete")
                    candidate = GraphEntityCandidate(local_id, entity["entity_type"], entity["name"],
                                                     entity["description"], origin="llm")
                else:
                    raise GraphServiceError("graph_evidence_incomplete")
                endpoints.append(candidate)
            if row["relation_id"] != _identifier("relation", memory_id, version,
                                                  row["source_entity_id"], row["target_entity_id"],
                                                  row["relation_type"]):
                raise GraphServiceError("graph_evidence_incomplete")
            links = db.execute(
                "SELECT evidence_id,source_type,source_id FROM knowledge_evidence "
                "WHERE subject_type='graph_relation' AND subject_id=? ORDER BY source_type,source_id",
                (row["relation_id"],)).fetchall()
            if not links:
                raise GraphServiceError("graph_evidence_incomplete")
            refs = tuple(CandidateEvidenceRef(link["source_type"], link["source_id"]) for link in links)
            if (len(set(refs)) != len(refs) or any(
                    link["evidence_id"] != _identifier("evidence", "graph_relation", row["relation_id"],
                                                        link["source_type"], link["source_id"])
                    for link in links)):
                raise GraphServiceError("graph_evidence_incomplete")
            if any(ref not in direct_refs for ref in refs):
                raise GraphServiceError("graph_evidence_incomplete")
            source, target = endpoints
            # 4E stores relation links but not the original Problem/Cause links.
            # A relation cannot lend its own links to an LLM entity to prove
            # that those same links support the relation.  Until independent
            # entity provenance is persisted, these historical rows cannot be
            # restored as trusted graph results.
            if source.origin == "llm" or target.origin == "llm":
                raise GraphServiceError("graph_provenance_unverifiable")
            candidate = GraphRelationCandidate(source.local_id, target.local_id,
                                               row["relation_type"], "persisted relation", refs)
            entities = {item.local_id: item for item in anchors}
            entities[source.local_id] = source
            entities[target.local_id] = target
            extraction = GraphExtractionResult(memory_id, version, fingerprint,
                                               tuple(entities.values()), (candidate,), 0)
            try:
                decision = GraphValidator().validate(evidence, extraction)
            except Exception as error:
                raise GraphServiceError("graph_evidence_incomplete") from error
            if (len(decision.accepted_relations) != 1 or decision.rejected_relations
                    or decision.accepted_relations[0].status != row["status"]
                    or list(decision.accepted_relations[0].reason_codes) != props.get("reason_codes")):
                raise GraphServiceError("graph_evidence_incomplete")
            verified[row["relation_id"]] = tuple((ref.source_type, ref.source_id) for ref in refs)
        if db._monitor.execute("PRAGMA data_version").fetchone()[0] != before:
            raise GraphServiceError("graph_snapshot_changed")
        return tuple(rows), verified

    def archive_scene_task(self, session: Session, task: dict[str, object], *,
                           events=None, files: Workspace | None = None, scene=None,
                           output_directory: Path | None = None) -> dict[str, int]:
        self._require_schema()
        if task.get("status") not in {"completed", "failed", "timed_out", "cancelled", "interrupted"}:
            raise GraphServiceError("scene task must have a recorded terminal status before archival")
        snapshot = tuple(session.journal if events is None else events)
        if not any(event.event_type == "application_scene_task"
                   and event.payload.get("task_id") == task.get("task_id")
                   and event.payload.get("status") == task.get("status") for event in snapshot):
            raise GraphServiceError("scene task terminal journal event is missing")
        return collect_scene_run(self.database, session, task, events=snapshot, files=files, scene=scene,
                                 reflections_database=self.database, output_directory=output_directory)

    def build_memory_graph(self, memory_id: str, provider: LLMProvider, *,
                           check_cancelled: Callable[[], None] | None = None,
                           force_reextract: bool = False) -> MemoryGraphResult:
        self._require_schema()
        if not isinstance(memory_id, str) or not memory_id:
            raise GraphServiceError("memory_id is required")
        if provider is None:
            raise GraphServiceError("model provider is required")
        cancelled = check_cancelled or (lambda: None)
        cancelled()
        bundle = load_graph_input(self.database, memory_id)
        version = bundle.memory_version.version
        with self._read_connection() as db:
            latest = db.execute("SELECT MAX(version) FROM memory_versions WHERE memory_id=?",
                                (memory_id,)).fetchone()[0]
            if latest != version:
                raise GraphServiceError("stale_graph")
            existing, _ = self._verified_existing(db, memory_id, version)
            if existing and not force_reextract:
                return MemoryGraphResult(memory_id, "skipped", relation_count=len(existing),
                                         error_code="already_built")
        evidence = validate_graph_evidence(bundle, reflections_database=self.database)
        cancelled()
        extraction = GraphExtractor(provider).extract(evidence, check_cancelled=cancelled)
        cancelled()
        validation = GraphValidator().validate(evidence, extraction)
        write_result = GraphWriter(self.database, reflections_database=self.database).write(
            evidence, extraction, validation, check_cancelled=cancelled)
        accepted = validation.accepted_relations
        return MemoryGraphResult(memory_id, "completed", len(write_result.entity_ids),
                                 len(write_result.relation_ids),
                                 sum(item.status == "observed" for item in accepted),
                                 sum(item.status == "hypothesis" for item in accepted),
                                 len(validation.rejected_relations), write_result=write_result)

    def build_scene_graph(self, scene_run_id: str, provider: LLMProvider, *,
                          check_cancelled: Callable[[], None] | None = None,
                          force_reextract: bool = False) -> GraphPipelineResult:
        self._require_schema()
        if not isinstance(scene_run_id, str) or not scene_run_id:
            raise GraphServiceError("scene_run_id is required")
        with self._read_connection() as db:
            row = db.execute("SELECT status,mode FROM scene_runs WHERE scene_run_id=?", (scene_run_id,)).fetchone()
        if row is None:
            raise GraphServiceError("archived scene run not found")
        if row[0] not in {"completed", "failed", "timed_out", "cancelled", "interrupted"}:
            raise GraphServiceError("scene run is not terminal")
        if row[1] != "rethink":
            return GraphPipelineResult(scene_run_id, "skipped", error_codes=("norethink_no_graph",))
        if provider is None:
            raise GraphServiceError("model provider is required")
        cancelled = check_cancelled or (lambda: None)
        cancelled()
        summary = MemorySummarizer(provider).summarize(self.database, scene_run_id,
                                                       check_cancelled=cancelled)
        cancelled()
        if summary.status != "completed":
            return GraphPipelineResult(scene_run_id, "failed" if summary.status == "failed" else "skipped",
                                       error_codes=(f"summary_{summary.status}",))
        if not summary.memory_ids:
            return GraphPipelineResult(scene_run_id, "skipped", error_codes=("no_memories",))
        results: list[MemoryGraphResult] = []
        for memory_id in summary.memory_ids:
            cancelled()
            try:
                results.append(self.build_memory_graph(memory_id, provider,
                                                       check_cancelled=cancelled,
                                                       force_reextract=force_reextract))
            except (AgentCancelled, KeyboardInterrupt, SystemExit):
                raise
            except Exception as error:
                # Expose only a type code; archived/model text may contain secrets.
                code = str(error) if isinstance(error, GraphServiceError) and str(error) in {
                    "stale_graph", "graph_evidence_incomplete", "graph_provenance_unverifiable",
                    "graph_snapshot_changed",
                    "graph_verification_budget_exceeded"} else type(error).__name__
                results.append(MemoryGraphResult(memory_id, "failed", error_code=code))
        successful = sum(item.status == "completed" for item in results)
        failed = sum(item.status == "failed" for item in results)
        skipped = sum(item.status == "skipped" for item in results)
        status = ("partial" if failed and successful else "failed" if failed else
                  "completed" if successful else "skipped")
        return GraphPipelineResult(scene_run_id, status, tuple(summary.memory_ids),
                                   successful, failed, skipped,
                                   sum(item.entity_count for item in results),
                                   sum(item.relation_count for item in results),
                                   sum(item.observed_count for item in results),
                                   sum(item.hypothesis_count for item in results),
                                   tuple(item.error_code for item in results if item.error_code),
                                   tuple(results))

    @contextmanager
    def _read_connection(self):
        check_deadline()
        self._require_schema()
        uri = sqlite_file_uri(self.database, mode="ro")
        monitor = connect_readonly(uri, timeout=5)
        try:
            db = connect_readonly(uri, timeout=5, factory=_ReadSnapshot)
        except BaseException:
            monitor.close()
            raise
        try:
            db._monitor = monitor
            db._monitor_version = monitor.execute("PRAGMA data_version").fetchone()[0]
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA query_only=ON")
            db.execute("BEGIN")
            yield db
            if monitor.execute("PRAGMA data_version").fetchone()[0] != db._monitor_version:
                raise GraphServiceError("graph_snapshot_changed")
        finally:
            db.rollback()
            db.close()
            monitor.close()

    def query_graph(self, *, memory_id: str | None = None, scene_digest: str | None = None,
                    entity_type: str | None = None, relation_type: str | None = None,
                    status: str | None = None, include_hypotheses: bool = False,
                    memory_version: int | None = None, limit: int = 20) -> tuple[GraphRelationView, ...]:
        if type(limit) is not int or not 1 <= limit <= 100:
            raise GraphServiceError("limit must be between 1 and 100")
        with self._read_connection() as db:
            return self._query_graph_in_snapshot(
                db, memory_id=memory_id, scene_digest=scene_digest, entity_type=entity_type,
                relation_type=relation_type, status=status, include_hypotheses=include_hypotheses,
                memory_version=memory_version, limit=limit)

    def _query_graph_in_snapshot(self, db: sqlite3.Connection, *, memory_id: str | None = None,
                                 scene_digest: str | None = None, entity_type: str | None = None,
                                 relation_type: str | None = None, status: str | None = None,
                                 include_hypotheses: bool = False, memory_version: int | None = None,
                                 limit: int | None = None) -> tuple[GraphRelationView, ...]:
        if memory_version is not None and (type(memory_version) is not int or memory_version < 1
                                           or memory_id is None):
            raise GraphServiceError("historical version requires memory_id and a positive version")
        if entity_type is not None and entity_type not in {
            "Scenario", "Problem", "Cause", "Strategy", "Experiment", "Outcome", "Experience"
        }:
            raise GraphServiceError("invalid entity_type")
        if relation_type is not None and relation_type not in {
            "HAS_PROBLEM", "MAY_BE_CAUSED_BY", "ADDRESSES", "EVALUATED_IN", "PRODUCED",
            "SUPPORTS", "APPLIES_TO", "DERIVED_FROM", "OBSERVED_IN"
        }:
            raise GraphServiceError("invalid relation_type")
        if status is not None and status not in {"observed", "hypothesis"}:
            raise GraphServiceError("invalid relation status")
        if status == "hypothesis" and not include_hypotheses:
            raise GraphServiceError("hypothesis requires include_hypotheses=True")
        clauses = ["r.status IN ('observed','hypothesis')" if include_hypotheses else "r.status='observed'"]
        params: list[object] = []
        for expression, value in (("m.memory_id", memory_id), ("s.scene_digest", scene_digest),
                                  ("r.relation_type", relation_type), ("r.status", status)):
            if value is not None:
                clauses.append(expression + "=?")
                params.append(value)
        if entity_type is not None:
            clauses.append("(src.entity_type=? OR dst.entity_type=?)")
            params.extend((entity_type, entity_type))
        if memory_version is None:
            clauses.append("json_extract(r.properties_json,'$.memory_version')="
                           "(SELECT MAX(version) FROM memory_versions WHERE memory_id=m.memory_id)")
        else:
            clauses.append("json_extract(r.properties_json,'$.memory_version')=?")
            params.append(memory_version)
        statement = (
            "SELECT r.relation_id,r.source_entity_id,src.entity_type AS source_type,"
            "r.target_entity_id,dst.entity_type AS target_type,r.relation_type,r.status,"
            "m.memory_id,json_extract(r.properties_json,'$.memory_version') AS memory_version "
            "FROM graph_relations AS r JOIN graph_entities AS src ON src.entity_id=r.source_entity_id "
            "JOIN graph_entities AS dst ON dst.entity_id=r.target_entity_id "
            "JOIN memories AS m ON m.memory_id=json_extract(r.properties_json,'$.memory_id') "
            "LEFT JOIN scene_runs AS s ON s.scene_run_id=m.source_scene_run_id "
            "WHERE " + " AND ".join(clauses) + " ORDER BY r.created_at,r.relation_id"
        )
        rows = db.execute(statement, params).fetchall()
        groups = {(row["memory_id"], row["memory_version"]) for row in rows}
        scope = []
        scope_params: list[object] = []
        if memory_id is not None:
            scope.append("m.memory_id=?")
            scope_params.append(memory_id)
        if scene_digest is not None:
            scope.append("s.scene_digest=?")
            scope_params.append(scene_digest)
        if memory_version is None:
            scope.append("json_extract(e.properties_json,'$.memory_version')="
                         "(SELECT MAX(version) FROM memory_versions WHERE memory_id=m.memory_id)")
        else:
            scope.append("json_extract(e.properties_json,'$.memory_version')=?")
            scope_params.append(memory_version)
        known_groups = db.execute(
            "SELECT DISTINCT m.memory_id,json_extract(e.properties_json,'$.memory_version') "
            "FROM graph_entities AS e JOIN memories AS m ON "
            "m.memory_id=json_extract(e.properties_json,'$.memory_id') "
            "LEFT JOIN scene_runs AS s ON s.scene_run_id=m.source_scene_run_id WHERE "
            + " AND ".join(scope) + " LIMIT 101", scope_params).fetchall()
        if len(known_groups) > 100:
            raise GraphServiceError("graph_verification_budget_exceeded")
        known_set = {(row[0], row[1]) for row in known_groups}
        groups.update(known_set)
        if len(groups) > 100:
            raise GraphServiceError("graph_verification_budget_exceeded")
        if any(not isinstance(item[0], str) or type(item[1]) is not int for item in groups):
            raise GraphServiceError("graph_evidence_incomplete")
        verified = {}
        for group_memory, group_version in sorted(groups):
            _, group_refs = self._verified_existing(db, group_memory, group_version)
            if (group_memory, group_version) in known_set and not group_refs:
                raise GraphServiceError("graph_evidence_incomplete")
            verified.update(group_refs)
        result = []
        for row in rows if limit is None else rows[:limit]:
            refs = verified.get(row["relation_id"])
            if refs is None:
                raise GraphServiceError("graph_evidence_incomplete")
            result.append(GraphRelationView(
                row["relation_id"], row["source_entity_id"], row["source_type"],
                row["target_entity_id"], row["target_type"], row["relation_type"],
                row["status"], row["memory_id"], row["memory_version"],
                refs,
                "候选关系，尚未获得充分证据证明" if row["status"] == "hypothesis" else None))
        return tuple(result)

    def query_governed_graph(self, *, memory_id: str | None = None, scene_digest: str | None = None,
                             entity_type: str | None = None, relation_type: str | None = None,
                             status: str | None = None, include_hypotheses: bool = False,
                             memory_version: int | None = None, limit: int = 20,
                             include_flagged: bool = False):
        """Return verified graph rows with governance from one SQLite snapshot."""
        from .knowledge_governance_query import read_verified_governance
        from .knowledge_governance_query_models import (
            GovernedGraphQueryResult, GovernedGraphRelationView,
        )

        if type(limit) is not int or not 1 <= limit <= 100:
            raise GraphServiceError("limit must be between 1 and 100")
        if type(include_flagged) is not bool:
            raise GraphServiceError("include_flagged must be boolean")
        with self._read_connection() as db:
            relations = self._query_graph_in_snapshot(
                db, memory_id=memory_id, scene_digest=scene_digest,
                entity_type=entity_type, relation_type=relation_type, status=status,
                include_hypotheses=include_hypotheses, memory_version=memory_version,
                limit=None)
            snapshot = read_verified_governance(db)
            included = []
            excluded_review = excluded_conflict = unflagged = 0
            for relation in relations:
                marker = snapshot.for_target(relation.memory_id, relation.memory_version)
                disposition = ("review_required" if marker.state == "needs_review" else
                               "conflict_flagged" if marker.state == "conflict_flagged" else
                               "not_flagged")
                if marker.state is None:
                    unflagged += 1
                elif not include_flagged:
                    if marker.state == "needs_review":
                        excluded_review += 1
                    else:
                        excluded_conflict += 1
                    continue
                if len(included) < limit:
                    included.append(GovernedGraphRelationView(
                        relation, marker.state, disposition,
                        marker.action_id, marker.event_seq))
            return GovernedGraphQueryResult(
                tuple(included), unflagged, excluded_review, excluded_conflict,
                len(relations), snapshot.verified)
