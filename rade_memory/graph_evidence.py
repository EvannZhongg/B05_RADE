"""Deterministic validation of a loaded graph evidence snapshot; no graph writes."""

import json
import math
import sqlite3
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path

from rade_tasks.evaluation import evaluate
from rade_tasks.knowledge import _evidence_pair_key
from rade_tasks.scene import SceneState

from .graph_models import GraphInputBundle, InteractionEventRecord, RawDocumentRecord
from .database import sqlite_file_uri
from .read_budget import connect_readonly


class EvidenceValidationError(ValueError):
    """A cited source is missing, contradictory, or structurally invalid."""


@dataclass(frozen=True)
class EvidenceIssue:
    code: str
    source_id: str | None
    reason: str


@dataclass(frozen=True)
class ValidatedDocument:
    record: RawDocumentRecord
    direct_reference: bool = True
    level: str = "integrity_verified"


@dataclass(frozen=True)
class ValidatedEvent:
    record: InteractionEventRecord
    payload: dict
    level: str = "integrity_verified"


@dataclass(frozen=True)
class AuthoritativeReflection:
    document_id: str
    reflection_id: str
    status: str
    payload: dict
    knowledge_id: str | None
    knowledge_version: int | None
    record_matched: bool
    authority_verified: bool
    fingerprint: str


@dataclass(frozen=True)
class ExperimentFact:
    experiment_id: str
    status: str
    level: str
    strategy_id: str | None
    submission_event_id: str | None
    completion_event_id: str | None
    allocation_document_id: str | None
    expected_value: float | None
    reason: str | None


@dataclass(frozen=True)
class ValidatedEvidenceBundle:
    source: GraphInputBundle
    validated_documents: tuple[ValidatedDocument, ...]
    validated_events: tuple[ValidatedEvent, ...]
    scene: SceneState | None
    scene_document_id: str | None
    authoritative_reflections: tuple[AuthoritativeReflection, ...]
    experiment_facts: tuple[ExperimentFact, ...]
    issues: tuple[EvidenceIssue, ...]
    fingerprint: str


def _parse(text: str, label: str):
    try:
        return json.loads(text, parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))
    except (ValueError, TypeError) as error:
        raise EvidenceValidationError(f"invalid {label}: {error}") from error


def _canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _fingerprint(value: object) -> str:
    return sha256(_canonical(value).encode("utf-8")).hexdigest()


def _authority_row_fingerprint(row: sqlite3.Row, archived: dict) -> str:
    fields = dict(row)
    # The new column is a migration index for old payloads. Including it in
    # their fingerprint would invalidate previously written trusted graphs.
    if "evidence_pair_key" not in archived:
        fields.pop("evidence_pair_key", None)
    return _fingerprint(fields)


def _identifier(kind: str, value: object) -> str:
    # KnowledgeService._encode uses default separators, unlike snapshot canonicalization.
    encoded = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)
    return f"{kind}_{sha256(encoded.encode('utf-8')).hexdigest()}"


def _references(bundle: GraphInputBundle) -> tuple[tuple[str, str, str | None], ...]:
    version = bundle.memory_version
    if version.evidence_json is None:
        raise EvidenceValidationError("current version evidence_json is unavailable")
    value = _parse(version.evidence_json, "evidence_json")
    if not isinstance(value, dict) or set(value) != {"evidence"} or not isinstance(value["evidence"], list) or not value["evidence"]:
        raise EvidenceValidationError("current version evidence must be a nonempty array")
    refs = []
    for item in value["evidence"]:
        if (not isinstance(item, dict) or set(item) != {"source_type", "source_id", "description"}
                or item["source_type"] not in {"raw_document", "interaction_event"}
                or not isinstance(item["source_id"], str) or not item["source_id"].strip()
                or (item["description"] is not None and not isinstance(item["description"], str))):
            raise EvidenceValidationError("invalid current version evidence reference")
        refs.append((item["source_type"], item["source_id"], item["description"]))
    identities = [(kind, key) for kind, key, _ in refs]
    if len(set(identities)) != len(identities):
        raise EvidenceValidationError("duplicate current version evidence reference")
    content = _parse(version.content_json, "content_json")
    if not isinstance(content, dict) or content.get("evidence") != value["evidence"]:
        raise EvidenceValidationError("content_json and evidence_json disagree")
    if len(bundle.evidence_resolutions) != len(refs) or len(bundle.evidence_references) != len(refs):
        raise EvidenceValidationError("loaded evidence reference count differs")
    for parsed, reference, resolution in zip(refs, bundle.evidence_references, bundle.evidence_resolutions):
        if parsed != (reference.source_type, reference.source_id, reference.description) or resolution.reference != reference:
            raise EvidenceValidationError("loaded evidence reference differs from current version")
    linked = {(link.source_type, link.source_id) for link in bundle.evidence_links
              if link.subject_type == "memory" and link.subject_id == bundle.memory.memory_id}
    if not set(identities).issubset(linked):
        raise EvidenceValidationError("current evidence is not linked to memory")
    return tuple(refs)


def _document(record: RawDocumentRecord, run_id: str) -> dict:
    if record.scene_run_id != run_id:
        raise EvidenceValidationError(f"document belongs to another scene run: {record.document_id}")
    if sha256(record.content.encode("utf-8")).hexdigest() != record.content_hash:
        raise EvidenceValidationError(f"document SHA-256 mismatch: {record.document_id}")
    metadata = _parse(record.metadata_json, "document metadata")
    if not isinstance(metadata, dict):
        raise EvidenceValidationError(f"document metadata is not an object: {record.document_id}")
    return metadata


def _event(record: InteractionEventRecord, run_id: str, session_id: str) -> dict:
    if record.scene_run_id != run_id or record.session_id != session_id:
        raise EvidenceValidationError(f"event belongs to another task or session: {record.event_id}")
    payload = _parse(record.payload_json, "event payload")
    if not isinstance(payload, dict):
        raise EvidenceValidationError(f"event payload is not an object: {record.event_id}")
    if record.event_type == "application_scene_task" and payload.get("task_id") != run_id:
        raise EvidenceValidationError(f"task identity mismatch: {record.event_id}")
    if record.event_type.startswith("job_") and payload.get("kind") == "experiment":
        expected_status = {"job_submitted": "submitted", "job_started": "running",
                           "job_completed": "completed", "job_failed": "failed",
                           "job_cancelled": "cancelled"}.get(record.event_type)
        if expected_status is not None and payload.get("status") != expected_status:
            raise EvidenceValidationError(f"experiment event status mismatch: {record.event_id}")
        if record.turn_id != run_id:
            raise EvidenceValidationError(f"experiment turn identity mismatch: {record.event_id}")
        details = payload.get("details")
        if record.event_type == "job_submitted" and (not isinstance(details, dict) or details.get("task_id") != run_id):
            raise EvidenceValidationError(f"experiment task identity mismatch: {record.event_id}")
    return payload


def _scene(bundle: GraphInputBundle) -> tuple[SceneState | None, str | None, tuple[EvidenceIssue, ...], tuple[RawDocumentRecord, ...]]:
    run = bundle.scene_run
    if run is None:
        return None, None, (EvidenceIssue("scene_not_available", None, "scene run is missing"),), ()
    records = tuple(doc for doc in bundle.run_documents if doc.document_type == "scene")
    if not records:
        return None, None, (EvidenceIssue("scene_not_available", None, "original scene document is absent"),), ()
    if len(records) != 1:
        raise EvidenceValidationError("multiple scene documents for one run")
    record = records[0]
    metadata = _document(record, run.scene_run_id)
    digest = sha256(record.content.encode("utf-8")).hexdigest()
    if (not isinstance(run.scene_digest, str) or not run.scene_digest
            or digest != run.scene_digest or record.scene_digest != digest or metadata.get("digest") != digest):
        raise EvidenceValidationError("original scene digest mismatch")
    try:
        scene = SceneState(record.content)
    except (ValueError, TypeError, OverflowError) as error:
        raise EvidenceValidationError(f"invalid original scene: {error}") from error
    return scene, record.document_id, (), (record,)


def _scope(scene: SceneState) -> dict[str, str]:
    workers, tasks = len(scene.snapshot.P), len(scene.snapshot.v)
    density = scene.query("P.positive_fraction")
    return {"task_scale": "small" if tasks < 100 else "large",
            "worker_capacity": "below_task_count" if workers < tasks else "at_least_task_count",
            "candidate_density": "sparse" if density < .25 else "dense"}


def _authority(path: Path | None, record: RawDocumentRecord, metadata: dict,
               bundle: GraphInputBundle, scene: SceneState | None) -> tuple[AuthoritativeReflection | None, EvidenceIssue | None]:
    archived = _parse(record.content, "archived reflection")
    if not isinstance(archived, dict):
        raise EvidenceValidationError("archived reflection must be an object")
    reflection_id = archived.get("reflection_id")
    if (metadata.get("source") != "reflections.payload" or not isinstance(reflection_id, str)
            or metadata.get("reflection_id") != reflection_id
            or reflection_id != bundle.memory.source_reflection_id):
        raise EvidenceValidationError("archived reflection identity mismatch")
    source = archived.get("source")
    run = bundle.scene_run
    if (run is None or not isinstance(source, dict) or source.get("session_id") != run.session_id
            or source.get("task_id") != run.scene_run_id or source.get("scene_digest") != run.scene_digest
            or record.scene_digest != run.scene_digest):
        raise EvidenceValidationError("reflection scene or session identity mismatch")
    if path is None:
        return None, EvidenceIssue("authority_not_available", record.document_id, "reflections_database was not provided")
    path = Path(path)
    if not path.is_file():
        return None, EvidenceIssue("authority_not_available", record.document_id, "reflections database does not exist")
    try:
        db = connect_readonly(sqlite_file_uri(path, mode="ro"), timeout=5.0)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA query_only=ON")
        db.execute("BEGIN")
        try:
            table = db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='reflections'").fetchone()
            if table is None:
                return None, EvidenceIssue("authority_not_available", record.document_id, "reflections table is missing")
            columns = {row[1] for row in db.execute("PRAGMA table_info(reflections)")}
            if not {"reflection_id", "knowledge_id", "version", "scene_digest", "direction", "payload"}.issubset(columns):
                raise EvidenceValidationError("reflections table schema differs")
            row = db.execute("SELECT * FROM reflections WHERE reflection_id=?", (reflection_id,)).fetchone()
            if row is None:
                return None, EvidenceIssue("authority_not_available", record.document_id, "authoritative reflection is missing")
            authoritative = _parse(row["payload"], "authoritative reflection")
            if not isinstance(authoritative, dict) or authoritative != archived:
                raise EvidenceValidationError("archived and authoritative reflection payload differ")
            base = {k: v for k, v in archived.items()
                    if k not in {"reflection_id", "knowledge_id", "knowledge_version", "duplicate_of"}}
            if _identifier("reflection", base) != reflection_id or row["scene_digest"] != run.scene_digest:
                raise EvidenceValidationError("reflection identity or scene digest differs")
            status = archived.get("status")
            if status not in {"verified", "rejected"} or metadata.get("status") != status:
                raise EvidenceValidationError("reflection status differs")
            if status == "rejected":
                if (row["knowledge_id"] is not None or row["version"] is not None or row["direction"] is not None
                        or any(k in archived for k in ("knowledge_id", "knowledge_version", "duplicate_of"))):
                    raise EvidenceValidationError("rejected reflection row claims verified knowledge")
                fact = AuthoritativeReflection(record.document_id, reflection_id, status, archived, None, None,
                                               True, False, _authority_row_fingerprint(row, archived))
                return fact, EvidenceIssue("reflection_rejected", record.document_id, "authoritative reflection is rejected")
            if scene is None:
                return None, EvidenceIssue("authority_limited", record.document_id, "original scene is unavailable for knowledge identity")
            proposal, items = archived.get("proposal"), archived.get("evidence")
            if (not isinstance(proposal, dict) or not isinstance(items, list) or len(items) != 2
                    or not all(isinstance(item, dict) for item in items)):
                raise EvidenceValidationError("verified reflection comparison is incomplete")
            by_id = {item.get("experiment_id"): item for item in items}
            reference_id, candidate_id = proposal.get("reference_experiment_id"), proposal.get("experiment_id")
            if (len(by_id) != 2 or set(by_id) != {reference_id, candidate_id}
                    or not all(isinstance(key, str) and key for key in by_id)):
                raise EvidenceValidationError("reflection experiment identity differs")
            if not all(isinstance(item.get("profile"), dict) for item in items):
                raise EvidenceValidationError("reflection strategy profile is missing")
            try:
                pair_key = _evidence_pair_key(source, items)
            except (ValueError, TypeError, KeyError) as error:
                raise EvidenceValidationError("reflection evidence pair identity is invalid") from error
            stored_pair = archived.get("evidence_pair_key")
            if stored_pair is not None and stored_pair != pair_key:
                raise EvidenceValidationError("reflection evidence pair key differs")
            has_pair_column = "evidence_pair_key" in columns
            if stored_pair is not None and not has_pair_column:
                raise EvidenceValidationError("new reflection lacks evidence pair constraint")
            if has_pair_column and row["version"] is not None and row["evidence_pair_key"] != pair_key:
                raise EvidenceValidationError("authoritative evidence pair key differs")
            ordered = sorted(items, key=lambda item: json.dumps(item["profile"], sort_keys=True, ensure_ascii=False, allow_nan=False))
            direction = _compare_scores(ordered[1].get("expected_value"), ordered[0].get("expected_value"))
            observed = _compare_scores(by_id[candidate_id].get("expected_value"), by_id[reference_id].get("expected_value"))
            if (observed != archived.get("observed_effect") or observed != proposal.get("expected_value_effect")
                    or ordered[0]["profile"] == ordered[1]["profile"]):
                raise EvidenceValidationError("reflection observed effect differs")
            knowledge_id = _identifier("knowledge", (_scope(scene), ordered[0]["profile"], ordered[1]["profile"]))
            version = archived.get("knowledge_version")
            if row["knowledge_id"] != knowledge_id or archived.get("knowledge_id") != knowledge_id or type(version) is not int or version < 1:
                raise EvidenceValidationError("reflection knowledge identity differs")
            duplicate_of = archived.get("duplicate_of")
            if duplicate_of is None:
                if row["version"] != version or row["direction"] != direction:
                    raise EvidenceValidationError("reflection version or direction differs")
            else:
                prior = db.execute("SELECT * FROM reflections "
                                   "WHERE reflection_id=?", (duplicate_of,)).fetchone()
                if (not isinstance(duplicate_of, str) or prior is None or prior["knowledge_id"] != knowledge_id
                        or prior["version"] != version or prior["scene_digest"] != run.scene_digest
                        or prior["direction"] != direction or row["version"] is not None or row["direction"] is not None):
                    raise EvidenceValidationError("duplicate reflection target or row fields differ")
                if stored_pair is not None and (not has_pair_column or prior["evidence_pair_key"] != pair_key):
                    raise EvidenceValidationError("duplicate reflection evidence pair differs")
            revision = db.execute("SELECT scope,payload FROM knowledge_revisions WHERE knowledge_id=? AND version=?",
                                  (knowledge_id, version)).fetchone()
            if revision is None or _parse(revision["scope"], "knowledge scope") != _scope(scene):
                raise EvidenceValidationError("knowledge revision is missing or has wrong scope")
            revision_payload = _parse(revision["payload"], "knowledge revision")
            if (not isinstance(revision_payload, dict) or revision_payload.get("knowledge_id") != knowledge_id
                    or revision_payload.get("version") != version
                    or revision_payload.get("reference") != ordered[0]["profile"]
                    or revision_payload.get("alternative") != ordered[1]["profile"]
                    or revision_payload.get("scope") != _scope(scene)
                    or not isinstance(revision_payload.get("observations"), dict)
                    or direction not in revision_payload["observations"]):
                raise EvidenceValidationError("knowledge revision content differs")
            # Independently replay versioned observations. A revision's own
            # observations map cannot authorize its count or status by itself.
            history = db.execute(
                "SELECT reflection_id,version,scene_digest,direction,payload"
                + (",evidence_pair_key " if has_pair_column else " ") +
                "FROM reflections WHERE knowledge_id=? AND version IS NOT NULL "
                "AND version<=? ORDER BY version",
                (knowledge_id, version),
            ).fetchall()
            if [item["version"] for item in history] != list(range(1, version + 1)):
                raise EvidenceValidationError("knowledge revision history is incomplete")
            counts: dict[str, int] = {}
            seen_pairs: set[str] = set()
            for item in history:
                history_payload = _parse(item["payload"], "knowledge observation")
                if (not isinstance(history_payload, dict) or history_payload.get("knowledge_id") != knowledge_id
                        or history_payload.get("knowledge_version") != item["version"]
                        or history_payload.get("duplicate_of") is not None
                        or item["direction"] not in {"improved", "regressed", "unchanged"}):
                    raise EvidenceValidationError("knowledge observation history differs")
                history_base = {key: value for key, value in history_payload.items()
                                if key not in {"reflection_id", "knowledge_id", "knowledge_version", "duplicate_of"}}
                if (_identifier("reflection", history_base) != item["reflection_id"]
                        or history_payload.get("reflection_id") != item["reflection_id"]
                        or history_payload.get("status") != "verified"):
                    raise EvidenceValidationError("knowledge observation identity differs")
                historical_source, historical_evidence = history_payload.get("source"), history_payload.get("evidence")
                if not isinstance(historical_source, dict) or not isinstance(historical_evidence, list):
                    raise EvidenceValidationError("knowledge observation source differs")
                try:
                    historical_key = _evidence_pair_key(historical_source, historical_evidence)
                    historical_ordered = sorted(historical_evidence,
                        key=lambda value: json.dumps(value["profile"], sort_keys=True,
                                                     ensure_ascii=False, allow_nan=False))
                    historical_direction = _compare_scores(
                        historical_ordered[1]["expected_value"], historical_ordered[0]["expected_value"])
                except (ValueError, TypeError, KeyError, IndexError) as error:
                    raise EvidenceValidationError("knowledge observation comparison differs") from error
                if (historical_key in seen_pairs or historical_source.get("scene_digest") != item["scene_digest"]
                        or history_payload.get("evidence_pair_key", historical_key) != historical_key
                        or ("evidence_pair_key" in history_payload and not has_pair_column)
                        or (has_pair_column and item["evidence_pair_key"] != historical_key)
                        or historical_direction != item["direction"]
                        or [part["profile"] for part in historical_ordered] !=
                           [revision_payload["reference"], revision_payload["alternative"]]):
                    raise EvidenceValidationError("knowledge observation evidence differs")
                seen_pairs.add(historical_key)
                counts[item["direction"]] = counts.get(item["direction"], 0) + 1
            expected_status = "verified" if len(counts) == 1 else "conflicted"
            if revision_payload["observations"] != counts or revision_payload.get("status") != expected_status:
                raise EvidenceValidationError("knowledge observation count or status differs")
            fact = AuthoritativeReflection(record.document_id, reflection_id, status, archived,
                                           knowledge_id, version, True, True,
                                           _authority_row_fingerprint(row, archived))
            return fact, None
        finally:
            db.rollback()
            db.close()
    except sqlite3.Error as error:
        raise EvidenceValidationError(f"cannot read authoritative reflection: {error}") from error


def _compare_scores(candidate: object, reference: object) -> str:
    if not all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)
               for x in (candidate, reference)):
        raise EvidenceValidationError("reflection expected value is not finite")
    if math.isclose(candidate, reference, rel_tol=1e-12, abs_tol=1e-12):
        return "unchanged"
    return "improved" if candidate > reference else "regressed"


def _experiments(bundle: GraphInputBundle, events: tuple[ValidatedEvent, ...],
                 scene: SceneState | None) -> tuple[tuple[ExperimentFact, ...], tuple[EvidenceIssue, ...], tuple[RawDocumentRecord, ...]]:
    run = bundle.scene_run
    grouped: dict[str, list[ValidatedEvent]] = {}
    for event in events:
        if event.record.event_type not in {"job_submitted", "job_started", "job_completed", "job_failed", "job_cancelled"}:
            continue
        payload = event.payload
        if payload.get("kind") != "experiment":
            continue
        job_id = payload.get("job_id")
        if not isinstance(job_id, str) or not job_id:
            raise EvidenceValidationError(f"experiment event lacks job_id: {event.record.event_id}")
        grouped.setdefault(job_id, []).append(event)
    facts, issues, auxiliary = [], [], []
    for experiment_id, stream in sorted(grouped.items()):
        stream.sort(key=lambda item: item.record.sequence_no)
        types = [item.record.event_type for item in stream]
        if types.count("job_submitted") > 1 or sum(t in {"job_completed", "job_failed", "job_cancelled"} for t in types) > 1:
            raise EvidenceValidationError(f"contradictory experiment events: {experiment_id}")
        if "job_submitted" in types and types[0] != "job_submitted":
            raise EvidenceValidationError(f"experiment events out of order: {experiment_id}")
        if "job_started" in types and "job_completed" in types and types.index("job_started") > types.index("job_completed"):
            raise EvidenceValidationError(f"experiment completion precedes start: {experiment_id}")
        submitted = next((item for item in stream if item.record.event_type == "job_submitted"), None)
        completed = next((item for item in stream if item.record.event_type == "job_completed"), None)
        details = submitted.payload.get("details") if submitted else None
        strategy_id = details.get("strategy_id") if isinstance(details, dict) else None
        if strategy_id is not None and not isinstance(strategy_id, str):
            raise EvidenceValidationError(f"experiment strategy identity invalid: {experiment_id}")
        if completed is None:
            status = ("failed" if "job_failed" in types else "cancelled" if "job_cancelled" in types
                      else "running" if "job_started" in types else "submitted" if submitted else "unknown")
            facts.append(ExperimentFact(experiment_id, status, "integrity_verified", strategy_id,
                                        submitted.record.event_id if submitted else None, None, None, None,
                                        "no completed result"))
            continue
        if submitted is not None and completed.record.sequence_no <= submitted.record.sequence_no:
            raise EvidenceValidationError(f"experiment completion order invalid: {experiment_id}")
        summary = completed.payload.get("result_summary")
        if not isinstance(summary, dict) or completed.payload.get("status") != "completed":
            issues.append(EvidenceIssue("result_unverified", completed.record.event_id, "completion lacks result_summary"))
            facts.append(ExperimentFact(experiment_id, "completed", "integrity_verified", strategy_id,
                                        submitted.record.event_id if submitted else None,
                                        completed.record.event_id, None, None, "result_summary unavailable"))
            continue
        if submitted is None:
            issues.append(EvidenceIssue("submission_not_available", completed.record.event_id,
                                        "completion has no cited submission identity"))
            facts.append(ExperimentFact(experiment_id, "completed", "integrity_verified", None,
                                        None, completed.record.event_id, None, None,
                                        "experiment submission unavailable"))
            continue
        if (not isinstance(details, dict)
                or any(not isinstance(details.get(key), str) or not details[key]
                       for key in ("strategy_id", "config_id", "version", "seed"))):
            issues.append(EvidenceIssue("profile_unverified", submitted.record.event_id,
                                        "experiment submission lacks a complete strategy profile"))
            facts.append(ExperimentFact(experiment_id, "completed", "integrity_verified", None,
                                        submitted.record.event_id, completed.record.event_id, None, None,
                                        "strategy profile unavailable"))
            continue
        metrics = summary.get("metrics")
        score = metrics.get("expected_value") if isinstance(metrics, dict) else None
        result_ref, digest = summary.get("result_ref"), summary.get("allocation_digest")
        if (summary.get("status") != "completed" or summary.get("valid") is not True
                or not isinstance(score, (int, float)) or isinstance(score, bool) or not math.isfinite(score)
                or not isinstance(result_ref, str) or not result_ref
                or not isinstance(digest, str) or len(digest) != 64
                or any(ch not in "0123456789abcdef" for ch in digest.lower())):
            issues.append(EvidenceIssue("result_unverified", completed.record.event_id, "completed result fields are invalid"))
            facts.append(ExperimentFact(experiment_id, "completed", "integrity_verified", strategy_id,
                                        submitted.record.event_id if submitted else None,
                                        completed.record.event_id, None, None, "completed metrics are invalid"))
            continue
        allocations = []
        for doc in bundle.run_documents:
            if doc.document_type != "experiment" or doc.source_path != result_ref:
                continue
            metadata = _document(doc, run.scene_run_id)
            if metadata.get("source") == "ExperimentRunner allocation":
                if metadata.get("experiment_id") != experiment_id:
                    raise EvidenceValidationError(f"allocation experiment identity differs: {experiment_id}")
                allocations.append((doc, metadata))
        if len(allocations) > 1:
            raise EvidenceValidationError(f"multiple allocation documents: {experiment_id}")
        if not allocations:
            issues.append(EvidenceIssue("allocation_not_available", experiment_id, "completion is recorded but allocation was not archived"))
            facts.append(ExperimentFact(experiment_id, "completed", "reported_completed", strategy_id,
                                        submitted.record.event_id if submitted else None,
                                        completed.record.event_id, None, float(score), "allocation not available"))
            continue
        doc, metadata = allocations[0]
        if (metadata.get("allocation_digest") != digest
                or sha256(doc.content.encode("utf-8")).hexdigest() != digest):
            raise EvidenceValidationError(f"allocation digest differs: {experiment_id}")
        auxiliary.append(doc)
        if scene is None:
            issues.append(EvidenceIssue("scene_not_available", experiment_id, "allocation cannot be independently evaluated"))
            level = "reported_completed"
        else:
            allocation = _parse(doc.content, "allocation")
            if not isinstance(allocation, dict) or set(allocation) != {"allocation"}:
                raise EvidenceValidationError(f"allocation structure invalid: {experiment_id}")
            try:
                evaluated = evaluate(scene.snapshot, allocation["allocation"])["expected_value"]
            except (ValueError, TypeError, OverflowError) as error:
                raise EvidenceValidationError(f"allocation invalid for scene: {experiment_id}") from error
            if not math.isclose(evaluated, score, rel_tol=1e-12, abs_tol=1e-12):
                raise EvidenceValidationError(f"allocation score differs: {experiment_id}")
            level = "result_recomputed"
        facts.append(ExperimentFact(experiment_id, "completed", level, strategy_id,
                                    submitted.record.event_id if submitted else None,
                                    completed.record.event_id, doc.document_id, float(score), None))
    return tuple(facts), tuple(issues), tuple(auxiliary)


def validate_graph_evidence(bundle: GraphInputBundle, *,
                            reflections_database: Path | None = None) -> ValidatedEvidenceBundle:
    """Validate cited evidence without changing the 4A snapshot or any database."""
    refs = _references(bundle)
    run = bundle.scene_run
    if run is None or bundle.memory.source_scene_run_id != run.scene_run_id:
        raise EvidenceValidationError("memory source scene run is missing")
    docs, events, issues, authorities = [], [], [], []
    for (kind, source_id, _), resolution in zip(refs, bundle.evidence_resolutions):
        record = resolution.raw_document if kind == "raw_document" else resolution.interaction_event
        if record is None:
            raise EvidenceValidationError(f"current evidence does not exist: {kind}:{source_id}")
        if kind == "raw_document":
            metadata = _document(record, run.scene_run_id)
            if record.scene_digest is not None and record.scene_digest != run.scene_digest:
                raise EvidenceValidationError(f"document scene digest differs: {record.document_id}")
            if record.document_type == "experiment" and metadata.get("source") == "Session Journal":
                origin_id = metadata.get("event_id")
                origin = next((item for item in bundle.run_events if item.event_id == origin_id), None)
                original_payload = _event(origin, run.scene_run_id, run.session_id) if origin is not None else None
                if (original_payload is None or metadata.get("event_type") != origin.event_type
                        or metadata.get("experiment_id") != original_payload.get("job_id")
                        or _parse(record.content, "experiment document") != original_payload):
                    raise EvidenceValidationError(f"archived experiment document differs from journal: {record.document_id}")
            docs.append(ValidatedDocument(record))
        else:
            payload = _event(record, run.scene_run_id, run.session_id)
            events.append(ValidatedEvent(record, payload))
    scene, scene_document_id, scene_issues, scene_docs = _scene(bundle)
    issues.extend(scene_issues)
    for doc in scene_docs:
        if all(item.record.document_id != doc.document_id for item in docs):
            docs.append(ValidatedDocument(doc, direct_reference=False))
    # A verified reflection's knowledge identity depends on the real scene scope.
    for item in docs:
        if item.record.document_type != "reflection":
            continue
        metadata = _parse(item.record.metadata_json, "reflection metadata")
        authority, issue = _authority(reflections_database, item.record, metadata, bundle, scene)
        if authority:
            authorities.append(authority)
        if issue:
            issues.append(issue)
    facts, experiment_issues, auxiliary = _experiments(bundle, tuple(events), scene)
    issues.extend(experiment_issues)
    fact_by_id = {fact.experiment_id: fact for fact in facts}
    for authority in authorities:
        if not authority.authority_verified:
            continue
        for observation in authority.payload["evidence"]:
            fact = fact_by_id.get(observation["experiment_id"])
            if fact is None:
                issues.append(EvidenceIssue("experiment_not_available", observation["experiment_id"],
                                            "authoritative comparison has no cited journal experiment"))
                continue
            if (fact.completion_event_id is not None and fact.submission_event_id is None
                    and any(other.submission_event_id is not None and other.experiment_id != fact.experiment_id
                            for other in facts)):
                raise EvidenceValidationError("reflection experiment completion conflicts with cited submission identity")
            profile = observation["profile"]
            if (fact.strategy_id is not None and fact.strategy_id != profile.get("strategy_id")):
                raise EvidenceValidationError("reflection strategy differs from journal submission")
            if fact.submission_event_id is not None:
                submitted = next(item for item in events if item.record.event_id == fact.submission_event_id)
                details = submitted.payload["details"]
                if (any(details.get(key) != profile.get(key) for key in ("strategy_id", "config_id", "version"))
                        or details.get("seed") != str(profile.get("seed"))):
                    raise EvidenceValidationError("reflection strategy profile differs from journal submission")
            if (fact.expected_value is not None and not math.isclose(
                    fact.expected_value, observation["expected_value"], rel_tol=1e-12, abs_tol=1e-12)):
                raise EvidenceValidationError("reflection score differs from journal completion")
            if fact.completion_event_id is not None and fact.expected_value is not None:
                completed = next(item for item in events if item.record.event_id == fact.completion_event_id)
                summary = completed.payload["result_summary"]
                if (summary.get("result_ref") != observation.get("result_ref")
                        or summary.get("allocation_digest") != observation.get("allocation_digest")):
                    raise EvidenceValidationError("reflection result identity differs from journal completion")
    snapshot = {
        "memory": asdict(bundle.memory), "memory_version": asdict(bundle.memory_version),
        "scene_run": asdict(run), "references": [asdict(item) for item in bundle.evidence_references],
        "documents": [asdict(item.record) for item in docs],
        "events": [asdict(item.record) for item in events],
        "auxiliary_allocations": [asdict(item) for item in auxiliary],
        "authorities": [asdict(item) for item in authorities],
        "facts": [asdict(item) for item in facts],
        "issues": [asdict(item) for item in issues],
    }
    return ValidatedEvidenceBundle(bundle, tuple(docs), tuple(events), scene, scene_document_id,
                                   tuple(authorities), facts, tuple(issues), _fingerprint(snapshot))
