import json
import sqlite3
from dataclasses import replace

import pytest

from agent_runtime.memory_summarizer import MemorySummarizer
from rade_tasks.knowledge import KnowledgeService, scene_scope
from rade_tasks.scene import SceneState
from test_knowledge import comparison
from test_memory_summarizer import archive, _memory, _provider


def _prepare(archive):
    path, ids = archive
    scene = SceneState('{"P":[[0.8,0.7],[1,0]],"v":[10,10]}')
    with sqlite3.connect(path) as db:
        db.execute("UPDATE scene_runs SET scene_scope_json = ?", (json.dumps(scene_scope(scene)),))
    result = MemorySummarizer(_provider(_memory("raw_document", ids["scene"]))).summarize(path, "run-a")
    assert result.status == "completed"
    return path, scene, result.memory_ids[0]


def test_search_and_explain_preserve_candidate_status_and_evidence(archive):
    path, scene, memory_id = _prepare(archive)
    service = KnowledgeService(path)
    found = service.search(scene)
    assert found["knowledge"] == []
    memory, = found["memories"]
    assert memory["memory_id"] == memory_id and memory["status"] == "candidate"
    assert memory["same_scale"] is True
    detail = service.explain(memory_id)
    assert detail["version"] == 1 and detail["source_scene_run_id"] == "run-a"
    assert detail["evidence"][0]["available"] is True
    assert service.search(scene, query="sparse strategy")["memories"] == [memory]
    assert service.search(scene, query="unrelated")["memories"] == []


def test_search_uses_observed_scope_and_filters_rejected_memories(archive):
    path, scene, memory_id = _prepare(archive)
    service = KnowledgeService(path)
    # Model-generated features claim sparse choices, while the authentic scene is dense.
    sparse = SceneState('{"P":[[0,0,0,0,0],[1,0,0,0,0]],"v":[10,10,10,10,10]}')
    assert service.search(sparse)["memories"] == []
    with sqlite3.connect(path) as db:
        db.execute("UPDATE memories SET status = 'rejected' WHERE memory_id = ?", (memory_id,))
    assert service.search(scene)["memories"] == []


def test_same_scale_ranks_before_newer_cross_scale_memory(archive):
    path, scene, _ = _prepare(archive)
    _, ids = archive
    MemorySummarizer(_provider(_memory("raw_document", ids["other"]))).summarize(path, "run-b")
    with sqlite3.connect(path) as db:
        scope = {**scene_scope(scene), "task_scale": "large"}
        db.execute("UPDATE scene_runs SET scene_scope_json = ? WHERE scene_run_id = 'run-b'", (json.dumps(scope),))
    found = KnowledgeService(path).search(scene)["memories"]
    assert [item["source_scene_run_id"] for item in found] == ["run-a", "run-b"]
    assert [item["same_scale"] for item in found] == [True, False]


def test_verified_knowledge_conflict_suppresses_derived_candidate(archive):
    path, scene, memory_id = _prepare(archive)
    service = KnowledgeService(path)
    proposal, source, original, records = comparison((10, 10), "supported")
    reflection = service.propose(proposal, source, original, records.__getitem__)
    with sqlite3.connect(path) as db:
        db.execute("UPDATE memories SET source_reflection_id = ? WHERE memory_id = ?",
                   (reflection["reflection_id"], memory_id))
    assert len(service.search(scene)["memories"]) == 1
    proposal, source, contradictory, records = comparison((10, 0), "conflicting")
    service.propose(replace(proposal, expected_value_effect="unchanged"), source, contradictory, records.__getitem__)
    assert service.search(scene) == {"knowledge": [], "memories": []}


@pytest.mark.parametrize("arguments", [{"query": 5}, {"query": "x" * 501}, {"limit": True}, {"limit": 0}])
def test_search_rejects_invalid_arguments(archive, arguments):
    path, scene, _ = _prepare(archive)
    with pytest.raises(ValueError):
        KnowledgeService(path).search(scene, **arguments)
