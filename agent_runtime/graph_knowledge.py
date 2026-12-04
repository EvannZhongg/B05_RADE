"""Bounded, read-only retrieval of verified graph observations for a scene."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from pathlib import Path
from time import monotonic

from rade_memory.graph_evidence import validate_graph_evidence
from rade_memory.database import sqlite_file_uri
from rade_memory.graph_extractor import _anchors
from rade_memory.graph_loader import load_graph_input
from rade_memory.graph_writer import _identifier
from rade_memory.knowledge_verification import KnowledgeVerifier
from rade_memory.read_budget import ReadDeadlineExceeded, check_deadline, connect_readonly, read_deadline
from rade_tasks.scene import SceneState


def _distance(current: SceneState, previous: SceneState) -> float:
    a, b = current.summary(), previous.summary()
    def scale(x: float, y: float) -> float:
        return abs(x - y) / (1 + abs(x) + abs(y))
    def fraction(x: float | None, y: float | None) -> float:
        return abs(x - y) if x is not None and y is not None else 1.0
    return round(
        2 * scale(a["W"]["count"], b["W"]["count"])
        + 2 * scale(a["T"]["count"], b["T"]["count"])
        + 3 * fraction(a["P"]["positive_fraction"], b["P"]["positive_fraction"])
        + fraction(a["P"]["positive_probability_median"], b["P"]["positive_probability_median"])
        + scale(a["V"]["value_distribution"]["median"], b["V"]["value_distribution"]["median"]), 6)


def related_graph_knowledge(service, database: Path, scene: SceneState, scene_digest: str,
                            *, limit: int = 5, time_budget_seconds: float = 2.0) -> dict:
    """SQL only proposes candidates; GraphService and 4B authorize each result."""
    if type(limit) is not int or not 1 <= limit <= 10:
        raise ValueError("limit must be between 1 and 10")
    if not 0 < time_budget_seconds <= 10:
        raise ValueError("time budget must be between 0 and 10 seconds")
    deadline = monotonic() + time_budget_seconds
    with read_deadline(deadline):
        try:
            return _related_graph_knowledge(service, database, scene, scene_digest,
                                            limit=limit, deadline=deadline)
        except (ReadDeadlineExceeded, sqlite3.Error) as error:
            timed_out = monotonic() >= deadline
            return {"knowledge": [], "candidate_count": 0, "limited": timed_out,
                    "unverifiable_candidates": 1,
                    "warning": "graph_knowledge_timeout" if timed_out else "graph_database_unavailable"}


def _related_graph_knowledge(service, database: Path, scene: SceneState,
                             scene_digest: str, *, limit: int, deadline: float) -> dict:
    check_deadline()
    if not database.is_file():
        return {"knowledge": [], "candidate_count": 0, "limited": False}
    uri = sqlite_file_uri(database, mode="ro")
    with closing(connect_readonly(uri, timeout=5.0)) as db:
        db.execute("PRAGMA query_only=ON")
        rows = db.execute(
            "SELECT m.memory_id FROM memories AS m JOIN scene_runs AS s "
            "ON s.scene_run_id=m.source_scene_run_id "
            "WHERE s.status='completed' AND s.scene_digest IS NOT NULL "
            "AND s.scene_digest<>? ORDER BY m.updated_at DESC,m.memory_id LIMIT 17",
            (scene_digest,)).fetchall()
    limited = len(rows) > 16
    matches = []
    unverifiable_candidates = 0
    expired = False
    for (memory_id,) in rows[:16]:
        if monotonic() >= deadline:
            limited = True
            expired = True
            break
        # A damaged candidate is not a knowledge result. Other candidates remain usable.
        try:
            governed = service.query_governed_graph(
                memory_id=memory_id, status="observed", limit=100,
                include_hypotheses=False, include_flagged=False)
            if (not governed.governance_snapshot_verified or governed.total_verified > 100
                    or not governed.relations):
                continue
            versions = {item.relation.memory_version for item in governed.relations}
            if len(versions) != 1:
                continue
            version = versions.pop()
            bundle = load_graph_input(database, memory_id, version=version)
            evidence = validate_graph_evidence(bundle, reflections_database=database)
            source = bundle.scene_run
            if (evidence.issues or evidence.scene is None or source is None
                    or source.status != "completed" or source.scene_digest == scene_digest
                    or source.scene_run_id != bundle.memory.source_scene_run_id
                    or not any(f.level == "result_recomputed" and f.status == "completed"
                               for f in evidence.experiment_facts)):
                continue
            # Recheck the same fixed version after the separate evidence read.
            fresh = service.query_governed_graph(
                memory_id=memory_id, memory_version=version, status="observed",
                limit=100, include_hypotheses=False, include_flagged=False)
            if (not fresh.governance_snapshot_verified
                    or tuple(fresh.relations) != tuple(governed.relations)):
                continue
            facts = {f.experiment_id: f for f in evidence.experiment_facts
                     if f.level == "result_recomputed" and f.status == "completed"}
            experiment_entities = {}
            for anchor in _anchors(evidence):
                if anchor.entity_type == "Experiment":
                    business_id = dict(anchor.anchor or {}).get("experiment_id")
                    if business_id in facts:
                        entity_id = _identifier("entity", memory_id, version,
                                                "Experiment", anchor.local_id)
                        experiment_entities[entity_id] = facts[business_id]
            observations = []
            for reflection in evidence.authoritative_reflections:
                if reflection.authority_verified and reflection.record_matched and reflection.status == "verified":
                    payload = reflection.payload
                    observation = {
                        "observed_effect": payload.get("observed_effect"),
                        "profiles": [item.get("profile") for item in payload.get("evidence", [])
                                     if isinstance(item, dict) and isinstance(item.get("profile"), dict)],
                    }
                    if len(json.dumps(observation, ensure_ascii=False)) <= 1000:
                        observations.append(observation)
            score = _distance(scene, evidence.scene)
            source_summary = evidence.scene.summary()
            current_summary = scene.summary()
            conditions = json.loads(bundle.memory.applicable_conditions_json)
            if len(json.dumps(conditions, ensure_ascii=False)) > 1000:
                conditions = None
            for item in fresh.relations:
                relation = item.relation
                if relation.relation_type not in {"EVALUATED_IN", "PRODUCED"}:
                    continue
                experiment_entity = (relation.target_entity_id if relation.relation_type == "EVALUATED_IN"
                                     else relation.source_entity_id)
                fact = experiment_entities.get(experiment_entity)
                if fact is None:
                    continue
                decision = KnowledgeVerifier(database).verify_governed_relation(
                    memory_id=memory_id, relation_id=relation.relation_id,
                    memory_version=version)
                if (decision.verdict != "evidence_consistent"
                        or decision.source_fingerprint != evidence.fingerprint
                        or not decision.governance_integrity_verified):
                    continue
                check_deadline()
                matches.append((score, relation.relation_id, {
                    "memory_id": relation.memory_id,
                    "memory_version": version,
                    "source_scene_run_id": source.scene_run_id,
                    "source_scene_digest": source.scene_digest,
                    "source_experiment_id": fact.experiment_id,
                    "source_strategy_id": fact.strategy_id,
                    "source_expected_value": fact.expected_value,
                    "result_verification_level": decision.result_verification_level,
                    "relation_id": relation.relation_id,
                    "relation_type": relation.relation_type,
                    "source_entity_id": relation.source_entity_id,
                    "target_entity_id": relation.target_entity_id,
                    "relation_status": relation.status,
                    "governance_disposition": item.governance_disposition,
                    "evidence_refs": [list(ref) for ref in relation.evidence_refs],
                    "memory_status": bundle.memory.status,
                    "applicability_conditions": conditions,
                    "applicability_semantics_verified": False,
                    "source_scale": {"workers": source_summary["W"]["count"],
                                     "tasks": source_summary["T"]["count"]},
                    "source_candidate_density": source_summary["P"]["positive_fraction"],
                    "scale_differs": (source_summary["W"]["count"] != current_summary["W"]["count"]
                                      or source_summary["T"]["count"] != current_summary["T"]["count"]),
                    "similarity_distance": score,
                    "verified_observations": observations[:2],
                    "claim_semantics_verified": False,
                }))
        except ReadDeadlineExceeded:
            limited = True
            expired = True
            break
        except (OSError, ValueError, RuntimeError, sqlite3.Error):
            unverifiable_candidates += 1
            if monotonic() >= deadline:
                limited = True
                expired = True
                break
            continue
    matches.sort(key=lambda item: (item[0], item[1]))
    selected = [item[2] for item in matches[:limit]]
    output_limited = False
    while selected and len(json.dumps(selected, ensure_ascii=False).encode("utf-8")) > 16384:
        selected.pop()
        output_limited = True
    timed_out = expired or monotonic() >= deadline
    result = {"knowledge": selected, "candidate_count": len(rows),
              "limited": limited or timed_out or len(matches) > limit or output_limited,
              "unverifiable_candidates": unverifiable_candidates}
    if timed_out:
        result["warning"] = "graph_knowledge_timeout"
    elif unverifiable_candidates:
        result["warning"] = "graph_candidate_unverifiable"
    return result
