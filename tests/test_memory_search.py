import json
import sqlite3
from dataclasses import replace

import pytest

from agent_runtime.memory_summarizer import MemorySummarizer
from rade_tasks.knowledge import KnowledgeService, scene_scope
from rade_tasks.scene import SceneState
from test_knowledge import comparison
from test_memory_summarizer import archive, _memory, _provider, _add_document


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
    matched, = service.search(scene, query="sparse strategy")["memories"]
    assert matched["memory_id"] == memory_id and matched["match_score"] == 1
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
    with sqlite3.connect(path) as db:
        other_id = _add_document(db, "run-b", "scene", '{"P":[[1]],"v":[10]}')
        scope = {**scene_scope(scene), "task_scale": "large"}
        db.execute("UPDATE scene_runs SET scene_scope_json = ? WHERE scene_run_id = 'run-b'", (json.dumps(scope),))
    assert MemorySummarizer(_provider(_memory("raw_document", other_id))).summarize(path, "run-b").status == "completed"
    found = KnowledgeService(path).search(scene)["memories"]
    assert [item["source_scene_run_id"] for item in found] == ["run-a", "run-b"]
    assert [item["same_scale"] for item in found] == [True, False]


def test_verified_knowledge_conflict_suppresses_derived_candidate(archive):
    path, scene, memory_id = _prepare(archive)
    service = KnowledgeService(path)
    proposal, source, original, records = comparison((10, 10), "supported")
    reflection = service.propose(proposal, source, original, records.__getitem__)
    with sqlite3.connect(path) as db:
        document_id = _add_document(db, "run-a", "reflection", json.dumps(reflection))
        db.execute("INSERT INTO knowledge_evidence VALUES ('link', 'memory', ?, 'raw_document', ?, NULL, 'now')",
                   (memory_id, document_id))
    assert len(service.search(scene)["memories"]) == 1
    proposal, source, contradictory, records = comparison((10, 0), "conflicting")
    service.propose(replace(proposal, expected_value_effect="unchanged"), source, contradictory, records.__getitem__)
    assert service.search(scene) == {"knowledge": [], "memories": []}


def test_conflict_in_any_of_multiple_reflection_sources_suppresses_memory(archive):
    path, ids = archive
    service = KnowledgeService(path)
    proposal, source, scene, records = comparison((10, 10), "supported")
    first = service.propose(proposal, source, scene, records.__getitem__)
    proposal, source, second_scene, records = comparison((10, 9), "second")
    records = {key: (replace(record, strategy_id="another"), allocation) for key, (record, allocation) in records.items()}
    second = service.propose(proposal, source, second_scene, records.__getitem__)
    with sqlite3.connect(path) as db:
        db.execute("UPDATE scene_runs SET scene_scope_json = ?", (json.dumps(scene_scope(scene)),))
        first_doc = _add_document(db, "run-a", "reflection", json.dumps(first))
        second_doc = _add_document(db, "run-a", "reflection", json.dumps(second))
    memory = _memory("raw_document", first_doc)
    memory["evidence"].append({"source_type": "raw_document", "source_id": second_doc, "description": "Second comparison"})
    assert MemorySummarizer(_provider(memory)).summarize(path, "run-a").status == "completed"
    candidate, = service.search(scene)["memories"]
    assert set(candidate["source_reflection_ids"]) == {first["reflection_id"], second["reflection_id"]}
    proposal, source, contradictory, records = comparison((10, 0), "contradiction")
    service.propose(replace(proposal, expected_value_effect="unchanged"), source, contradictory, records.__getitem__)
    assert service.search(scene)["memories"] == []
    assert len(service.search(scene)["knowledge"]) == 1


@pytest.mark.parametrize("arguments", [{"query": 5}, {"query": "x" * 501}, {"limit": True}, {"limit": 0}])
def test_search_rejects_invalid_arguments(archive, arguments):
    path, scene, _ = _prepare(archive)
    with pytest.raises(ValueError):
        KnowledgeService(path).search(scene, **arguments)
