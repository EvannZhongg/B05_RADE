"""Retrieve candidate experience while retaining its validation and source evidence."""

import json
import sqlite3
from contextlib import closing
from pathlib import Path

from .migrations import SCHEMA_VERSION, current_schema_version


def search_memories(database: Path, scope: dict[str, str], query: str, limit: int) -> list[dict]:
    if current_schema_version(database) != SCHEMA_VERSION:
        return []
    terms = query.casefold().split()
    with closing(sqlite3.connect(f"{database.resolve().as_uri()}?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        rows = db.execute(
            """SELECT m.*, r.scene_scope_json FROM memories m
               JOIN scene_runs r ON r.scene_run_id = m.source_scene_run_id
               WHERE m.status IN ('candidate', 'needs_review')
                 AND json_extract(r.scene_scope_json, '$.worker_capacity') = ?
                 AND json_extract(r.scene_scope_json, '$.candidate_density') = ?
                 AND NOT EXISTS (
                     SELECT 1 FROM reflections f JOIN knowledge_revisions k ON k.knowledge_id = f.knowledge_id
                     WHERE f.reflection_id = m.source_reflection_id AND k.status = 'conflicted'
                       AND k.version = (SELECT MAX(version) FROM knowledge_revisions WHERE knowledge_id = k.knowledge_id)
                 )
               ORDER BY m.created_at DESC, m.memory_id""",
            (scope["worker_capacity"], scope["candidate_density"]),
        ).fetchall()
        found = []
        for row in rows:
            text = " ".join(str(row[field] or "") for field in
                            ("title", "summary", "problem", "cause", "strategy", "outcome", "experience_rule")).casefold()
            if terms and not all(term in text for term in terms):
                continue
            item = {key: row[key] for key in ("memory_id", "title", "summary", "experience_rule",
                                             "confidence", "status", "source_scene_run_id")}
            item["scenario_features"] = json.loads(row["scenario_features_json"])
            item["applicable_conditions"] = json.loads(row["applicable_conditions_json"])
            same_scale = json.loads(row["scene_scope_json"])["task_scale"] == scope["task_scale"]
            item["same_scale"] = same_scale
            found.append(item)
    # Preserve newest-first ordering within the preferred scale.
    found.sort(key=lambda item: not item["same_scale"])
    return found[:limit]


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
            source = db.execute(f"SELECT 1 FROM {table} WHERE {column} = ? AND scene_run_id = ?",
                                (ref["source_id"], row["source_scene_run_id"])).fetchone()
            if source is None:
                raise ValueError("Memory source evidence is unavailable")
            # Source IDs allow inspection without returning a large raw matrix or full Journal payload.
            evidence.append({**ref, "available": True})
        return {"memory_id": memory_id, "version": row["version"],
                "source_scene_run_id": row["source_scene_run_id"], **memory, "evidence": evidence}
