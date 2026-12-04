"""Bounded read-only retrieval of locally verified Memory candidates."""

import json
import sqlite3
from pathlib import Path
from time import monotonic

from rade_tasks.knowledge import _scope
from rade_tasks.scene import SceneState

from .database import sqlite_file_uri
from .evolution import _trusted, _verify_merge
from .knowledge_governance_query import read_verified_governance
from .knowledge_governance_write_models import GovernanceWriteError
from .migrations import SCHEMA_VERSION, current_schema_version
from .read_budget import ReadDeadlineExceeded, check_deadline, connect_readonly, read_deadline


class MemoryRetriever:
    def __init__(self, database: Path) -> None:
        self.database = Path(database)

    def query(self, scene: SceneState, *, text_query: str | None = None,
              limit: int = 5, time_budget_seconds: float = 2.0) -> dict:
        if type(limit) is not int or not 1 <= limit <= 5:
            raise ValueError("limit must be between 1 and 5")
        if (text_query is not None and (not isinstance(text_query, str) or len(text_query) > 200)):
            raise ValueError("text_query must be at most 200 characters")
        if not 0 < time_budget_seconds <= 10:
            raise ValueError("time_budget_seconds must be between 0 and 10")
        deadline = monotonic() + time_budget_seconds
        try:
            with read_deadline(deadline):
                if not self.database.is_file() or current_schema_version(self.database) != SCHEMA_VERSION:
                    return {"experiences": [], "sources": [], "fts5_available": False,
                            "limited": False, "warning": "memory_database_unavailable"}
                return self._query(scene, text_query, limit)
        except (ReadDeadlineExceeded, sqlite3.Error, OSError, GovernanceWriteError):
            return {"experiences": [], "sources": [], "fts5_available": False,
                    "limited": True, "warning": "memory_retrieval_unavailable"}

    def _query(self, scene: SceneState, text_query: str | None, limit: int) -> dict:
        uri = sqlite_file_uri(self.database, mode="ro")
        db = connect_readonly(uri, timeout=0.1, isolation_level=None)
        monitor = connect_readonly(uri, timeout=0.1, isolation_level=None)
        db.row_factory = sqlite3.Row
        try:
            monitor_version = monitor.execute("PRAGMA data_version").fetchone()[0]
            db.execute("PRAGMA query_only=ON")
            db.execute("BEGIN")
            governance = read_verified_governance(db)
            state = db.execute("SELECT fts5_available FROM memory_search_state WHERE id=1").fetchone()
            fts_available = bool(state and state[0])
            candidate_ids = [row[0] for row in db.execute(
                "SELECT m.memory_id FROM memories AS m JOIN scene_runs AS s "
                "ON m.source_scene_run_id=s.scene_run_id "
                "WHERE m.status IN ('candidate','validated') AND s.status='completed' "
                "ORDER BY m.updated_at DESC,m.memory_id LIMIT 65")]
            limited = len(candidate_ids) > 64
            candidate_ids = candidate_ids[:64]
            hits: set[str] = set()
            mode = None
            phrase = text_query.strip() if text_query else ""
            if phrase:
                check_deadline()
                if fts_available:
                    try:
                        # A quoted phrase is passed as a parameter, never SQL syntax.
                        match = '"' + phrase.replace('"', '""') + '"'
                        hits = {row[0] for row in db.execute(
                            "SELECT m.memory_id FROM memory_fts AS f JOIN memories AS m ON m.rowid=f.rowid "
                            "WHERE memory_fts MATCH ? LIMIT 33", (match,))}
                        mode = "fts5"
                    except sqlite3.Error:
                        fts_available = False
                if not fts_available:
                    escaped = phrase.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
                    pattern = "%" + escaped + "%"
                    hits = {row[0] for row in db.execute(
                        "SELECT memory_id FROM memories WHERE "
                        "(title LIKE ? ESCAPE '\\' OR summary LIKE ? ESCAPE '\\' "
                        "OR strategy LIKE ? ESCAPE '\\' OR experience_rule LIKE ? ESCAPE '\\') LIMIT 33",
                        (pattern,) * 4)}
                    mode = "like"
                limited = limited or len(hits) > 32
                # Text matches displace recent candidates within the same
                # verification budget; they never expand it to 96 records.
                candidate_ids = list(dict.fromkeys(
                    [*sorted(hits)[:32], *candidate_ids]))[:64]
            current_scope = _scope(scene)
            results = []
            invalid = 0
            for memory_id in candidate_ids:
                check_deadline()
                try:
                    bundle, _, content, status = _trusted(db, self.database, memory_id, governance)
                    if status != "verified":
                        continue
                    merged = content.get("merged_source_memory_ids")
                    if merged:
                        if not _verify_merge(db, self.database, bundle, content, governance):
                            invalid += 1
                            continue
                    elif db.execute(
                        "SELECT 1 FROM memory_evolution_links WHERE source_memory_id=? "
                        "AND relation_type='merged_into' LIMIT 1", (memory_id,),
                    ).fetchone():
                        continue
                    observed = content["applicable_conditions"]["observed_scope"]
                    same_scope = observed == current_scope
                    reasons = ["same_observed_scope" if same_scope else "different_scope_requires_experiment"]
                    if memory_id in hits:
                        reasons.append("text_" + mode)
                    if merged:
                        reasons.append("independent_local_observations")
                    references = [[item["source_type"], item["source_id"]]
                                  for item in content["evidence"]]
                    result = {
                        "memory_id": memory_id, "memory_version": bundle.memory_version.version,
                        "title": content["title"][:256], "summary": content["summary"][:500],
                        "strategy": content["strategy"][:1000],
                        "experience_rule": content["experience_rule"][:500],
                        "applicable_conditions": content["applicable_conditions"],
                        "scenario_features": content["scenario_features"],
                        "status": bundle.memory.status,
                        "source_scene_run_id": content["source_scene_run_id"],
                        "source_reflection_id": content["source_reflection_id"],
                        "source_experiment_ids": content["source_experiment_ids"],
                        "source_knowledge_revision_ids": content["source_knowledge_revision_ids"],
                        "candidate_strategy_profile": content["candidate_strategy_profile"],
                        "reference_strategy_profile": content["reference_strategy_profile"],
                        "evidence_refs": references, "match_reasons": reasons,
                        "transferability_verified": False,
                    }
                    results.append((0 if bundle.memory.status == "validated" else 1,
                                    0 if same_scope else 1, 0 if memory_id in hits else 1,
                                    memory_id, result))
                except (ValueError, sqlite3.Error, KeyError, TypeError):
                    invalid += 1
                    continue
            if monitor.execute("PRAGMA data_version").fetchone()[0] != monitor_version:
                return {"experiences": [], "sources": [], "fts5_available": fts_available,
                        "limited": True, "warning": "memory_snapshot_changed"}
            check_deadline()
            results.sort(key=lambda item: item[:4])
            selected = [item[4] for item in results[:limit]]
            while selected and len(json.dumps(selected, ensure_ascii=False).encode("utf-8")) > 16384:
                selected.pop()
                limited = True
            return {"experiences": selected,
                    "sources": ["structured"] + ([mode] if mode else []),
                    "fts5_available": fts_available,
                    "limited": limited or len(results) > limit,
                    **({"warning": "memory_candidate_unverifiable"} if invalid else {})}
        finally:
            db.rollback()
            db.close()
            monitor.close()
