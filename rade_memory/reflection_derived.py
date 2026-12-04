"""Deterministic, evidence-bound memory creation from an archived reflection.

This is an explicit service entry point. Runtime scheduling remains separate.
"""

import hashlib
import json
import sqlite3
from pathlib import Path

from rade_tasks.knowledge import _scope

from .database import transaction
from .graph_evidence import EvidenceValidationError, validate_graph_evidence
from .graph_loader import _load
from .knowledge_governance_query import read_verified_governance
from .knowledge_governance_write_models import GovernanceWriteError
from .migrations import SCHEMA_VERSION, current_schema_version
from .summarizer import SummaryError, SummaryResult, _json, _now, _write_memories


METHOD = "reflection_derived"
ALGORITHM_VERSION = 2


class GovernanceSummaryError(SummaryError):
    """A verified governance decision prevents derived Memory creation."""

    def __init__(self, code: str, message: str):
        self.code = code
        super().__init__(message)


def classify_experiment_status(status: str) -> str:
    """Classify archived experiment states without promoting an incomplete run."""
    return {
        "completed": "completed",
        "failed": "failure_evidence",
        "timed_out": "timeout_evidence",
        "timeout": "timeout_evidence",
        "interrupted": "interruption_evidence",
        "cancelled": "cancellation_evidence",
        "running": "incomplete",
        "submitted": "incomplete",
    }.get(status, "incomplete")


def _identity(reflection_id: str, version: int, algorithm_version: int = ALGORITHM_VERSION) -> str:
    source = json.dumps([METHOD, algorithm_version, reflection_id, version],
                        ensure_ascii=False, separators=(",", ":"))
    return METHOD + "_" + hashlib.sha256(source.encode("utf-8")).hexdigest()


class ReflectionDerivedSummarizer:
    """Create one candidate memory per verified reflection and revision version."""

    def summarize(self, database: Path, reflection_id: str) -> SummaryResult:
        database = Path(database)
        if current_schema_version(database) != SCHEMA_VERSION:
            raise SummaryError("domain-memory database must be initialized")
        try:
            with transaction(database) as db:
                governance = read_verified_governance(db)
                documents = db.execute(
                    "SELECT document_id,scene_run_id,content FROM raw_documents "
                    "WHERE document_type='reflection' "
                    "AND json_extract(metadata_json,'$.reflection_id')=?",
                    (reflection_id,),
                ).fetchall()
                if len(documents) != 1:
                    raise SummaryError("exactly one archived reflection is required")
                document = documents[0]
                run_id = document["scene_run_id"]
                run = db.execute("SELECT status FROM scene_runs WHERE scene_run_id=?", (run_id,)).fetchone()
                if run is None or run["status"] != "completed":
                    raise SummaryError("scene run is not completed")
                try:
                    archived = json.loads(document["content"])
                except (TypeError, ValueError) as error:
                    raise SummaryError("archived reflection is invalid") from error
                if (not isinstance(archived, dict) or archived.get("reflection_id") != reflection_id
                        or archived.get("status") != "verified"):
                    raise SummaryError("reflection is not verified")
                knowledge_id, version = archived.get("knowledge_id"), archived.get("knowledge_version")
                if not isinstance(knowledge_id, str) or type(version) is not int or version < 1:
                    raise SummaryError("knowledge revision identity is unavailable")
                revision = db.execute(
                    "SELECT status FROM knowledge_revisions WHERE knowledge_id=? AND version=?",
                    (knowledge_id, version),
                ).fetchone()
                latest = db.execute(
                    "SELECT status FROM knowledge_revisions WHERE knowledge_id=? "
                    "ORDER BY version DESC LIMIT 1", (knowledge_id,),
                ).fetchone()
                if (revision is None or revision["status"] != "verified"
                        or latest is None or latest["status"] != "verified"):
                    raise SummaryError("knowledge revision is unavailable or conflicted")
                prior = db.execute(
                    "SELECT memory_id FROM memories WHERE source_reflection_id=? AND summary_method=?",
                    (reflection_id, METHOD),
                ).fetchall()
                if len(prior) > 1:
                    raise SummaryError("multiple derived memories claim one reflection")
                memory_id = prior[0]["memory_id"] if prior else _identity(reflection_id, version)
                governed_version = db.execute(
                    "SELECT MAX(version) FROM memory_versions WHERE memory_id=?", (memory_id,)
                ).fetchone()[0] or 1
                governed_state = governance.for_target(memory_id, governed_version).state
                if governed_state in {
                    "needs_review", "conflict_flagged"
                }:
                    raise GovernanceSummaryError(governed_state, "derived Memory is blocked by governance")
                if prior and memory_id not in {_identity(reflection_id, version, 1),
                                               _identity(reflection_id, version, 2)}:
                    raise SummaryError("derived memory source identity differs")
                existing = db.execute("SELECT source_scene_run_id,source_reflection_id,summary_method,status,"
                                      "memory_type,title,summary,strategy,outcome,experience_rule "
                                      "FROM memories WHERE memory_id=?", (memory_id,)).fetchone()
                if existing is not None:
                    if (existing["source_scene_run_id"] != run_id
                            or existing["source_reflection_id"] != reflection_id
                            or existing["summary_method"] != METHOD or existing["status"] != "candidate"):
                        raise SummaryError("existing derived memory identity differs")
                    latest_memory_version = db.execute(
                        "SELECT MAX(version) FROM memory_versions WHERE memory_id=?", (memory_id,)
                    ).fetchone()[0]
                    if (latest_memory_version is None or latest_memory_version < 1
                            or latest_memory_version > 100):
                        raise SummaryError("derived memory version is unexpected")
                    evidence = validate_graph_evidence(_load(db, memory_id, latest_memory_version),
                                                       reflections_database=database)
                    _require_evidence(evidence, reflection_id, knowledge_id, version)
                    content = json.loads(evidence.source.memory_version.content_json)
                    if (not isinstance(content, dict)
                            or content.get("source_reflection_id") != reflection_id
                            or content.get("source_scene_run_id") != run_id
                            or content.get("source_experiment_ids") != sorted(
                                item["experiment_id"] for item in archived["evidence"])
                            or content.get("source_knowledge_revision_ids") != [[knowledge_id, version]]
                            or content.get("generated_method") != METHOD):
                        raise SummaryError("existing derived memory version differs")
                    enriched = _enrich(evidence, reflection_id, knowledge_id, version, content)
                    if latest_memory_version == 1 and content.get("algorithm_version") == 1:
                        if memory_id != _identity(reflection_id, version, 1):
                            raise SummaryError("legacy derived memory identity differs")
                        current_row = db.execute("SELECT * FROM memories WHERE memory_id=?", (memory_id,)).fetchone()
                        db.execute("INSERT INTO memory_version_snapshots VALUES (?,?,?)",
                                   (memory_id, 1, _json(dict(current_row))))
                        _update_memory(db, memory_id, enriched)
                        db.execute("INSERT INTO memory_versions VALUES (?,?,?,?,?,?)",
                                   (memory_id, 2, _json(enriched), "Algorithm v2: verified scene and strategy enrichment",
                                    _json({"evidence": enriched["evidence"]}), _now()))
                        validate_graph_evidence(_load(db, memory_id, 2), reflections_database=database)
                    elif (any(content.get(field) != enriched.get(field) for field in
                              ("memory_type", "title", "strategy", "outcome", "experience_rule",
                               "scenario_features", "applicable_conditions",
                               "reference_strategy_profile", "candidate_strategy_profile",
                               "reference_expected_value", "candidate_expected_value", "observed_effect"))
                          or any(existing[field] != content[field] for field in
                                 ("memory_type", "title", "summary", "strategy", "outcome",
                                  "experience_rule"))
                          or (latest_memory_version > 1 and not content.get("merged_source_memory_ids")
                              and memory_id != _identity(reflection_id, version, 1))):
                        raise SummaryError("existing derived memory version differs")
                    return SummaryResult("completed", run_id, (memory_id,))

                # These IDs locate candidate sources only. The validator below
                # independently authenticates their content and relationships.
                refs = [{"source_type": "raw_document", "source_id": document["document_id"],
                         "description": "archived authoritative reflection"}]
                scene_docs = db.execute("SELECT document_id FROM raw_documents "
                                        "WHERE scene_run_id=? AND document_type='scene'", (run_id,)).fetchall()
                if len(scene_docs) != 1:
                    raise SummaryError("original scene is unavailable")
                refs.append({"source_type": "raw_document", "source_id": scene_docs[0]["document_id"],
                             "description": "original scene"})
                try:
                    observations = archived["evidence"]
                    experiment_ids = {item["experiment_id"] for item in observations}
                except (TypeError, KeyError) as error:
                    raise SummaryError("reflection experiment identities are invalid") from error
                if len(experiment_ids) != 2 or not all(isinstance(item, str) and item for item in experiment_ids):
                    raise SummaryError("reflection requires two distinct experiments")
                for event in db.execute("SELECT event_id,event_type,payload_json FROM interaction_events "
                                        "WHERE scene_run_id=? ORDER BY sequence_no,event_id", (run_id,)):
                    if event["event_type"] not in {"job_submitted", "job_started", "job_completed",
                                                   "job_failed", "job_cancelled"}:
                        continue
                    payload = json.loads(event["payload_json"])
                    if payload.get("kind") == "experiment" and payload.get("job_id") in experiment_ids:
                        refs.append({"source_type": "interaction_event", "source_id": event["event_id"],
                                     "description": "archived experiment event"})
                for allocation in db.execute(
                    "SELECT document_id,metadata_json FROM raw_documents "
                    "WHERE scene_run_id=? AND document_type='experiment'", (run_id,)
                ):
                    metadata = json.loads(allocation["metadata_json"])
                    if (metadata.get("source") == "ExperimentRunner allocation"
                            and metadata.get("experiment_id") in experiment_ids):
                        refs.append({"source_type": "raw_document", "source_id": allocation["document_id"],
                                     "description": "archived allocation"})
                memory = {
                    "memory_type": "evaluation_lesson",
                    "title": f"Scene {run_id}: verified comparison {reflection_id}",
                    "summary": "Candidate memory from a verified comparison in this archived scene.",
                    "problem": None, "cause": None, "strategy": None, "outcome": None,
                    "experience_rule": "Only the cited experiments in this scene were compared.",
                    "scenario_features": {}, "applicable_conditions": {},
                    "confidence": None, "status": "candidate", "evidence": refs,
                    "source_reflection_id": reflection_id,
                    "source_scene_run_id": run_id,
                    "source_experiment_ids": sorted(experiment_ids),
                    "source_knowledge_revision_ids": [[knowledge_id, version]],
                    "generated_method": METHOD, "algorithm_version": ALGORITHM_VERSION,
                }
                _write_memories(db, run_id, [memory], method=METHOD, memory_ids=(memory_id,),
                                change_reason="Initial verified reflection summary")
                evidence = validate_graph_evidence(_load(db, memory_id, 1),
                                                   reflections_database=database)
                memory = _enrich(evidence, reflection_id, knowledge_id, version, memory)
                _update_memory(db, memory_id, memory)
                db.execute("UPDATE memory_versions SET content_json=? WHERE memory_id=? AND version=1",
                           (_json(memory), memory_id))
                # The final persisted version, including its wording, must still pass.
                validate_graph_evidence(_load(db, memory_id, 1), reflections_database=database)
                now = _now()
                db.execute("INSERT INTO summary_runs (scene_run_id,summary_method,status,error_message,created_at,updated_at) "
                           "VALUES (?,?,'completed',NULL,?,?) ON CONFLICT(scene_run_id,summary_method) "
                           "DO UPDATE SET status='completed',error_message=NULL,updated_at=excluded.updated_at",
                           (run_id, METHOD, now, now))
                return SummaryResult("completed", run_id, (memory_id,))
        except (sqlite3.Error, EvidenceValidationError, GovernanceWriteError,
                KeyError, TypeError, ValueError) as error:
            if isinstance(error, SummaryError):
                raise
            raise SummaryError(f"reflection evidence cannot be verified: {error}") from error


def _require_evidence(evidence, reflection_id: str, knowledge_id: str, version: int) -> tuple[str, str]:
    authorities = [item for item in evidence.authoritative_reflections
                   if item.reflection_id == reflection_id and item.authority_verified
                   and item.knowledge_id == knowledge_id and item.knowledge_version == version]
    if len(authorities) != 1:
        raise SummaryError("reflection authority could not be independently verified")
    observations = authorities[0].payload["evidence"]
    facts = {fact.experiment_id: fact for fact in evidence.experiment_facts}
    if len(observations) != 2 or any(
        item["experiment_id"] not in facts
        or facts[item["experiment_id"]].status != "completed"
        or facts[item["experiment_id"]].level != "result_recomputed"
        or facts[item["experiment_id"]].submission_event_id is None
        or facts[item["experiment_id"]].completion_event_id is None
        or facts[item["experiment_id"]].strategy_id != item["profile"]["strategy_id"]
        for item in observations
    ):
        raise SummaryError("both reflection experiments require independently recomputed results")
    proposal = authorities[0].payload["proposal"]
    candidate_id, reference_id = proposal["experiment_id"], proposal["reference_experiment_id"]
    candidate, reference = facts[candidate_id], facts[reference_id]
    return candidate.strategy_id, (
        f"In this scene, experiment {candidate_id} scored {candidate.expected_value} "
        f"and experiment {reference_id} scored {reference.expected_value}; "
        f"observed effect: {authorities[0].payload['observed_effect']}."
    )


def _enrich(evidence, reflection_id: str, knowledge_id: str, version: int,
            content: dict) -> dict:
    _require_evidence(evidence, reflection_id, knowledge_id, version)
    if evidence.scene is None or evidence.source.scene_run is None:
        raise SummaryError("verified scene is unavailable")
    authority = next(item for item in evidence.authoritative_reflections
                     if item.reflection_id == reflection_id and item.authority_verified)
    proposal = authority.payload["proposal"]
    observations = {item["experiment_id"]: item for item in authority.payload["evidence"]}
    candidate_id = proposal["experiment_id"]
    reference_id = proposal["reference_experiment_id"]
    candidate, reference = observations[candidate_id], observations[reference_id]
    facts = {item.experiment_id: item for item in evidence.experiment_facts}
    scope = _scope(evidence.scene)
    statistics = evidence.scene.summary()
    candidate_profile = candidate["profile"]
    reference_profile = reference["profile"]
    effect = authority.payload["observed_effect"]
    enriched = dict(content)
    enriched.update({
        "algorithm_version": ALGORITHM_VERSION,
        "strategy": _json({"reference": reference_profile, "candidate": candidate_profile}),
        "scenario_features": {
            "workers": statistics["W"]["count"], "tasks": statistics["T"]["count"],
            "positive_fraction": statistics["P"]["positive_fraction"],
            "positive_probability_median": statistics["P"]["positive_probability_median"],
            "value_median": statistics["V"]["value_distribution"]["median"],
            "scope": scope,
        },
        "applicable_conditions": {"observed_scope": scope,
                                  "transferability": "untested",
                                  "requires_local_experiment": True},
        "reference_experiment_id": reference_id,
        "candidate_experiment_id": candidate_id,
        "reference_strategy_profile": reference_profile,
        "candidate_strategy_profile": candidate_profile,
        "reference_expected_value": facts[reference_id].expected_value,
        "candidate_expected_value": facts[candidate_id].expected_value,
        "observed_effect": effect,
        "source_scene_digest": evidence.source.scene_run.scene_digest,
        "knowledge_id": knowledge_id,
        "knowledge_version": version,
    })
    enriched["outcome"] = (
        f"In this scene, experiment {candidate_id} scored {facts[candidate_id].expected_value} "
        f"and experiment {reference_id} scored {facts[reference_id].expected_value}; "
        f"observed effect: {effect}."
    )
    enriched["summary"] = enriched["outcome"]
    enriched["experience_rule"] = (
        f"In the observed {scope['task_scale']} scene with {statistics['W']['count']} workers "
        f"and {statistics['T']['count']} tasks, strategy {candidate_profile['strategy_id']} "
        f"was compared with {reference_profile['strategy_id']}; the measured effect was {effect}. "
        "Transfer to another scene is untested and requires a local experiment. "
        "跨场景迁移尚未验证。"
    )
    return enriched


def _update_memory(db: sqlite3.Connection, memory_id: str, content: dict) -> None:
    db.execute("UPDATE memories SET summary=?,strategy=?,outcome=?,experience_rule=?,"
               "scenario_features_json=?,applicable_conditions_json=?,updated_at=? WHERE memory_id=?",
               (content["summary"], content["strategy"], content["outcome"],
                content["experience_rule"], _json(content["scenario_features"]),
                _json(content["applicable_conditions"]), _now(), memory_id))
