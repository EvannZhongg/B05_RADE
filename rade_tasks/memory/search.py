"""Retrieve candidate experience while retaining its validation and source evidence."""

import json
import sqlite3
import re
from contextlib import closing
from pathlib import Path

from .migrations import SCHEMA_VERSION, current_schema_version


def _sources(db: sqlite3.Connection, memory_id: str, references: list[dict] | None = None) -> dict:
    reflections = set()
    profiles = {}
    allowed = {(ref["source_type"], ref["source_id"]) for ref in references} if references is not None else None
    for row in db.execute(
        """SELECT d.document_type, d.content, e.source_type, e.source_id FROM knowledge_evidence e
           JOIN raw_documents d ON d.document_id = e.source_id
           WHERE e.subject_type = 'memory' AND e.subject_id = ? AND e.source_type = 'raw_document'
             AND d.document_type = 'reflection'""", (memory_id,),
    ):
        if allowed is not None and (row["source_type"], row["source_id"]) not in allowed:
            continue
        reflection = json.loads(row["content"])
        reflections.add(reflection["reflection_id"])
        for evidence in reflection.get("evidence", []):
            profile = evidence["profile"]
            profiles[json.dumps(profile, sort_keys=True)] = profile
    for row in db.execute(
        """SELECT submitted.payload_json, e.source_type, e.source_id FROM knowledge_evidence e
           JOIN interaction_events completed ON e.source_type = 'interaction_event' AND completed.event_id = e.source_id
           JOIN interaction_events submitted ON submitted.scene_run_id = completed.scene_run_id
             AND submitted.event_type = 'job_submitted'
             AND json_extract(submitted.payload_json, '$.job_id') = json_extract(completed.payload_json, '$.job_id')
           WHERE e.subject_type = 'memory' AND e.subject_id = ?""", (memory_id,),
    ):
        if allowed is not None and (row["source_type"], row["source_id"]) not in allowed:
            continue
        details = json.loads(row[0]).get("details", {})
        if {"strategy_id", "config_id", "version", "parameters", "seed"} <= details.keys():
            profile = {key: details[key] for key in ("strategy_id", "config_id", "version")}
            profile.update(parameters=json.loads(details["parameters"]), seed=int(details["seed"]))
            profiles[json.dumps(profile, sort_keys=True)] = profile
    return {"source_reflection_ids": sorted(reflections), "strategy_profiles": list(profiles.values())}


def search_memories(database: Path, scope: dict[str, str], query: str, limit: int) -> list[dict]:
    if current_schema_version(database) != SCHEMA_VERSION:
        return []
    terms = set(re.findall(r"\w+", query.casefold()))
    with closing(sqlite3.connect(f"{database.resolve().as_uri()}?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        rows = db.execute(
            """SELECT m.*, r.scene_scope_json,
                      (SELECT v.content_json FROM memory_versions v WHERE v.memory_id = m.memory_id
                       ORDER BY v.version DESC LIMIT 1) AS content_json FROM memories m
               JOIN scene_runs r ON r.scene_run_id = m.source_scene_run_id
               WHERE m.status IN ('candidate', 'needs_review')
                 AND json_extract(r.scene_scope_json, '$.worker_capacity') = ?
                 AND json_extract(r.scene_scope_json, '$.candidate_density') = ?
                 AND NOT EXISTS (
                     SELECT 1 FROM knowledge_evidence e
                     JOIN raw_documents d ON e.source_type = 'raw_document' AND d.document_id = e.source_id
                     JOIN reflections f ON f.reflection_id = json_extract(d.content, '$.reflection_id')
                     JOIN knowledge_revisions k ON k.knowledge_id = f.knowledge_id
                     WHERE e.subject_type = 'memory' AND e.subject_id = m.memory_id
                       AND d.document_type = 'reflection' AND k.status = 'conflicted'
                       AND k.version = (SELECT MAX(version) FROM knowledge_revisions WHERE knowledge_id = k.knowledge_id)
                 )
               ORDER BY m.created_at DESC, m.memory_id""",
            (scope["worker_capacity"], scope["candidate_density"]),
        ).fetchall()
        found = []
        for row in rows:
            text = " ".join(str(row[field] or "") for field in
                            ("title", "summary", "problem", "cause", "strategy", "outcome", "experience_rule", "scene_scope_json")).casefold()
            matches = {term for term in terms if term in text}
            if terms and not matches:
                continue
            item = {key: row[key] for key in ("memory_id", "title", "summary", "experience_rule",
                                             "confidence", "status", "source_scene_run_id")}
            item["summary"] = (item["summary"] or "")[:400]
            item["experience_rule"] = (item["experience_rule"] or "")[:600]
            outcomes = json.loads(row["content_json"])["measured_outcomes"]
            item["measured_outcomes"] = outcomes[:2]
            item["measured_outcome_count"] = len(outcomes)
            sources = _sources(db, row["memory_id"])
            item["source_reflection_ids"] = sources["source_reflection_ids"][:5]
            item["details_available"] = True
            item["match_score"] = len(matches) / len(terms) if terms else 0.0
            same_scale = json.loads(row["scene_scope_json"])["task_scale"] == scope["task_scale"]
            item["same_scale"] = same_scale
            found.append(item)
    found.sort(key=lambda item: (not item["same_scale"], -item["match_score"]))
    # Full text and additional measurements remain accessible through explain.
    selected, size = [], 2
    for item in found:
        length = len(json.dumps(item, ensure_ascii=False)) + 2
        if size + length > 8000:
            continue
        selected.append(item)
        size += length
        if len(selected) == limit:
            break
    return selected


def explain_memory(database: Path, memory_id: str, version: int | None) -> dict:
    if current_schema_version(database) != SCHEMA_VERSION:
        raise ValueError(f"Unknown memory ID: {memory_id}")
    with closing(sqlite3.connect(f"{database.resolve().as_uri()}?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        row = db.execute(
            """SELECT m.source_scene_run_id, v.version, v.content_json FROM memories m
               JOIN memory_versions v ON v.memory_id = m.memory_id
               WHERE m.memory_id = ? AND v.version = COALESCE(?, v.version)
               ORDER BY v.version DESC LIMIT 1""", (memory_id, version),
        ).fetchone()
        if row is None:
            raise ValueError(f"Unknown memory ID or version: {memory_id}")
        memory = json.loads(row["content_json"])
        evidence = []
        for ref in memory["evidence"]:
            table, column = (("raw_documents", "document_id")
                                      if ref["source_type"] == "raw_document"
                                      else ("interaction_events", "event_id"))
            source = db.execute(f"SELECT 1 FROM {table} WHERE {column} = ?", (ref["source_id"],)).fetchone()
            if source is None:
                raise ValueError("Memory source evidence is unavailable")
            # Source IDs allow inspection without returning a large raw matrix or full Journal payload.
            evidence.append({**ref, "available": True})
        return {"memory_id": memory_id, "version": row["version"],
                "source_scene_run_id": row["source_scene_run_id"], **memory, "evidence": evidence,
                **_sources(db, memory_id, memory["evidence"])}
