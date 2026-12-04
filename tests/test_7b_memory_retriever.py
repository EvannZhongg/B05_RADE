"""Read-only retrieval keeps local evidence and transfer limits visible."""

import json
import sqlite3
import time

from rade_memory import MemoryEvolutionService, MemoryRetriever, ReflectionDerivedSummarizer
from rade_tasks.scene import SceneState
from test_7a2_evidence_merge import two_memories
from test_7a1_reflection_derived import complete_archive
from test_graph_evidence import SCENE, archive


def test_structure_and_text_retrieve_candidate(two_memories):
    database, first_id, second_id = two_memories
    before = database.read_bytes()
    result = MemoryRetriever(database).query(SceneState(SCENE), text_query="strategy-a", limit=5)
    assert {item["memory_id"] for item in result["experiences"]} == {first_id, second_id}
    assert result["fts5_available"] is True
    assert "fts5" in result["sources"]
    assert all(item["status"] == "candidate" and item["transferability_verified"] is False
               and "same_observed_scope" in item["match_reasons"] for item in result["experiences"])
    assert database.read_bytes() == before


def test_merged_source_is_not_recommended_twice(two_memories):
    database, first_id, second_id = two_memories
    merged = MemoryEvolutionService(database).evolve_memory(second_id)
    result = MemoryRetriever(database).query(SceneState(SCENE), limit=5)
    assert [item["memory_id"] for item in result["experiences"]] == [merged.canonical_memory_id]
    assert result["experiences"][0]["memory_version"] == merged.memory_version
    assert "independent_local_observations" in result["experiences"][0]["match_reasons"]


def test_tampered_memory_is_excluded(two_memories):
    database, first_id, second_id = two_memories
    with sqlite3.connect(database) as db:
        db.execute("UPDATE memories SET summary='This is always optimal' WHERE memory_id=?", (first_id,))
    result = MemoryRetriever(database).query(SceneState(SCENE), limit=5)
    assert first_id not in {item["memory_id"] for item in result["experiences"]}
    assert result.get("warning") == "memory_candidate_unverifiable"


def test_sql_metacharacters_are_data(two_memories):
    database, _, _ = two_memories
    result = MemoryRetriever(database).query(SceneState(SCENE), text_query="%' OR 1=1 --", limit=5)
    assert isinstance(result["experiences"], list)
    assert result["fts5_available"] in {True, False}


def test_like_fallback_is_explicit(two_memories):
    database, first_id, second_id = two_memories
    with sqlite3.connect(database) as db:
        for trigger in ("memory_fts_insert", "memory_fts_update", "memory_fts_delete"):
            db.execute(f"DROP TRIGGER {trigger}")
        db.execute("DROP TABLE memory_fts")
        db.execute("UPDATE memory_search_state SET fts5_available=0")
    result = MemoryRetriever(database).query(SceneState(SCENE), text_query="strategy-a")
    assert result["fts5_available"] is False
    assert "like" in result["sources"]
    assert {item["memory_id"] for item in result["experiences"]} == {first_id, second_id}


def test_chinese_phrase_is_searchable(two_memories):
    database, first_id, second_id = two_memories
    result = MemoryRetriever(database).query(SceneState(SCENE), text_query="跨场景迁移尚未验证")
    assert {item["memory_id"] for item in result["experiences"]} == {first_id, second_id}
    assert any(reason.startswith("text_") for item in result["experiences"]
               for reason in item["match_reasons"])


def test_fts_update_trigger_and_damaged_index_falls_back_to_like(two_memories):
    database, first_id, second_id = two_memories
    with sqlite3.connect(database) as db:
        rowid, title = db.execute(
            "SELECT rowid,title FROM memories WHERE memory_id=?", (first_id,)
        ).fetchone()
        db.execute("UPDATE memories SET title='uniquefieldmarker' WHERE memory_id=?", (first_id,))
        assert db.execute("SELECT rowid FROM memory_fts WHERE memory_fts MATCH 'uniquefieldmarker'").fetchone() == (rowid,)
        db.execute("UPDATE memories SET title=? WHERE memory_id=?", (title, first_id))
        assert db.execute("SELECT rowid FROM memory_fts WHERE memory_fts MATCH 'uniquefieldmarker'").fetchone() is None
        # The state flag intentionally remains true to exercise a damaged index.
        db.execute("DROP TABLE memory_fts")
    result = MemoryRetriever(database).query(SceneState(SCENE), text_query="strategy-a")
    assert result["fts5_available"] is False
    assert "like" in result["sources"]
    assert {item["memory_id"] for item in result["experiences"]} == {first_id, second_id}


def test_expired_schema_read_never_returns_positive(monkeypatch, two_memories):
    database, _, _ = two_memories
    def slow_schema(_database):
        time.sleep(0.02)
        return 4
    monkeypatch.setattr("rade_memory.retriever.current_schema_version", slow_schema)
    result = MemoryRetriever(database).query(SceneState(SCENE), time_budget_seconds=0.001)
    assert result["experiences"] == []
    assert result["warning"] == "memory_retrieval_unavailable"
