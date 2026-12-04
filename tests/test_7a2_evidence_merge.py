"""Independent runs accumulate only verified local observations."""

import json
import sqlite3
from hashlib import sha256

import pytest

from rade_memory import GraphService, GovernanceWriteService, MemoryEvolutionService, ReflectionDerivedSummarizer, load_graph_input, validate_graph_evidence
from rade_tasks.evaluation import evaluate
from rade_tasks.experiments import ExperimentRecord
from rade_tasks.knowledge import KnowledgeService, ReflectionProposal, ReflectionSource
from rade_tasks.scene import SceneState
from test_7a1_reflection_derived import complete_archive
from test_graph_evidence import SCENE, SCENE_DIGEST, encoded, put_doc, put_event, archive
from test_graph_service import PipelineFakeProvider


@pytest.fixture
def two_memories(complete_archive, request):
    database, first = complete_archive
    scene_text = getattr(request, "param", SCENE)
    scene_digest = sha256(scene_text.encode()).hexdigest()
    scene = SceneState(scene_text)
    if scene_text != SCENE:
        with sqlite3.connect(database) as db:
            db.execute("UPDATE scene_runs SET scene_digest=? WHERE scene_run_id='run-b'", (scene_digest,))
            db.execute("UPDATE raw_documents SET scene_digest=?,content=?,content_hash=?,metadata_json=? "
                       "WHERE document_id='other-scene'",
                       (scene_digest, scene_text, scene_digest, encoded({"digest": scene_digest})))
    profiles = {"baseline-b": ("strategy-b", "config-baseline", [None, 1], "baseline-b.json"),
                "candidate-b": ("strategy-a", "config-a", [0, None], "candidate-b.json")}
    def lookup(experiment_id):
        strategy, config, allocation, path = profiles[experiment_id]
        document = encoded({"allocation": allocation})
        record = ExperimentRecord(experiment_id, strategy, config, "1", 7, 30,
                                  scene_digest, "run-b", "completed", 1.0, 1.0, True,
                                  evaluate(scene.snapshot, allocation), None, path,
                                  sha256(document.encode()).hexdigest())
        return record, allocation
    second = KnowledgeService(database).propose(
        ReflectionProposal("hypothesis-b", "conclusion-b", "baseline-b", "candidate-b", "improved"),
        ReflectionSource("session-b", "run-b", "scene.json", scene_digest, "scene.json"), scene, lookup)
    assert second["status"] == "verified"
    assert second["knowledge_id"] == first["knowledge_id"]
    with sqlite3.connect(database) as db:
        for index, (experiment_id, (strategy, config, allocation, path)) in enumerate(profiles.items()):
            content = encoded({"allocation": allocation})
            digest = sha256(content.encode()).hexdigest()
            put_doc(db, f"{experiment_id}-allocation", "experiment", content, run="run-b",
                    source_path=path, digest=scene_digest,
                    metadata={"source": "ExperimentRunner allocation", "experiment_id": experiment_id,
                              "allocation_digest": digest})
            put_event(db, f"{experiment_id}-submitted", index * 3 + 10, "job_submitted",
                      {"job_id": experiment_id, "kind": "experiment", "status": "submitted",
                       "details": {"task_id": "run-b", "strategy_id": strategy,
                                   "config_id": config, "version": "1", "seed": "7"}},
                      run="run-b", session="session-b", turn="run-b")
            put_event(db, f"{experiment_id}-started", index * 3 + 11, "job_started",
                      {"job_id": experiment_id, "kind": "experiment", "status": "running"},
                      run="run-b", session="session-b", turn="run-b")
            put_event(db, f"{experiment_id}-completed", index * 3 + 12, "job_completed",
                      {"job_id": experiment_id, "kind": "experiment", "status": "completed",
                       "result_summary": {"status": "completed", "valid": True,
                                          "metrics": {"expected_value": evaluate(scene.snapshot, allocation)["expected_value"]},
                                          "result_ref": path, "allocation_digest": digest}},
                      run="run-b", session="session-b", turn="run-b")
        put_doc(db, "reflection-doc-b", "reflection", encoded(second), run="run-b",
                digest=scene_digest,
                metadata={"source": "reflections.payload", "reflection_id": second["reflection_id"],
                          "status": second["status"]})
    service = ReflectionDerivedSummarizer()
    first_id, = service.summarize(database, first["reflection_id"]).memory_ids
    second_id, = service.summarize(database, second["reflection_id"]).memory_ids
    GovernanceWriteService(database).initialize()
    return database, first_id, second_id


def test_merge_preserves_sources_and_old_version(two_memories):
    database, first_id, second_id = two_memories
    service = MemoryEvolutionService(database)
    graph = GraphService(database)
    for memory_id in (first_id, second_id):
        assert graph.build_memory_graph(memory_id, PipelineFakeProvider()).status == "completed"
    historical = {memory_id: graph.query_graph(memory_id=memory_id, memory_version=1)
                  for memory_id in (first_id, second_id)}
    assert all(historical.values())
    prior_fingerprint = validate_graph_evidence(load_graph_input(database, first_id),
                                                reflections_database=database).fingerprint
    result = service.evolve_memory(second_id)
    assert result.status == "merged"
    assert set(result.source_memory_ids) == {first_id, second_id}
    assert service.evolve_memory(first_id).status == "unchanged"
    with sqlite3.connect(database) as db:
        assert db.execute("SELECT COUNT(*) FROM memory_evolution_links").fetchone()[0] == 2
        versions = [row[0] for row in db.execute("SELECT version FROM memory_versions WHERE memory_id=? ORDER BY version",
                                                 (result.canonical_memory_id,))]
        assert versions == [1, 2]
        content = json.loads(db.execute("SELECT content_json FROM memory_versions WHERE memory_id=? AND version=2",
                                        (result.canonical_memory_id,)).fetchone()[0])
        assert len(content["merged_observations"]) == 2
        assert {item["scene_run_id"] for item in content["merged_observations"]} == {"run-a", "run-b"}
    assert validate_graph_evidence(load_graph_input(database, first_id, version=1),
                                   reflections_database=database).fingerprint == prior_fingerprint
    for memory_id, relations in historical.items():
        assert graph.query_graph(memory_id=memory_id, memory_version=1) == relations


def test_corrupt_source_blocks_merge(two_memories):
    database, first_id, second_id = two_memories
    with sqlite3.connect(database) as db:
        db.execute("UPDATE raw_documents SET content='{}' WHERE document_id='candidate-b-allocation'")
    with pytest.raises(ValueError):
        MemoryEvolutionService(database).evolve_memory(first_id)
    with sqlite3.connect(database) as db:
        assert db.execute("SELECT COUNT(*) FROM memory_evolution_links").fetchone()[0] == 0


@pytest.mark.parametrize("two_memories", ['{"P":[[1,0],[0,1]],"v":[11,5]}'], indirect=True)
def test_distinct_scene_keeps_each_scope_and_observation(two_memories):
    database, first_id, second_id = two_memories
    result = MemoryEvolutionService(database).evolve_memory(first_id)
    with sqlite3.connect(database) as db:
        content = json.loads(db.execute("SELECT content_json FROM memory_versions "
                                        "WHERE memory_id=? AND version=?",
                                        (result.canonical_memory_id, result.memory_version)).fetchone()[0])
    assert {item["independence"] for item in content["merged_observations"]} == {
        "same_scene_repetition", "cross_scene_observation"}
    assert len({item["scene_digest"] for item in content["merged_observations"]}) == 2
