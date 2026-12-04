import json
import sqlite3
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import replace
from hashlib import sha256

import pytest

from rade_tasks.evaluation import evaluate
from rade_tasks.experiments import ExperimentRecord
from rade_tasks.knowledge import KnowledgeService, ReflectionProposal, ReflectionSource
from rade_tasks.scene import SceneState


def comparison(values: tuple[int, int], session: str, *, workers: int = 2, tasks: int = 2):
    text = json.dumps({
        "P": [[0.8, 0.7] + [0.5] * (tasks - 2), [1, 0] + [0.5] * (tasks - 2)]
        + [[0.5] * tasks] * (workers - 2),
        "v": [*values, *([0] * (tasks - 2))],
    })
    scene = SceneState(text)
    source = ReflectionSource(session, f"{session}-task", "scene1_1.json", sha256(text.encode()).hexdigest(),
                              "scenes/snapshot/scene1_1.json")
    records = {}
    for config, allocation in (("default", [0, 0]), ("reverse", [1, 0])):
        allocation.extend([None] * (workers - 2))
        record = ExperimentRecord(
            experiment_id=f"{session}-{config}", strategy_id="greedy", config_id=config,
            version="1.0", seed=0, timeout_seconds=30, scene_digest=source.scene_digest,
            task_id=source.task_id, status="completed", elapsed_seconds=0.01, solver_elapsed_seconds=0.01,
            valid=True, metrics=evaluate(scene.snapshot, allocation), diagnostic=None, result_ref=f"{config}.json",
            allocation_digest=f"{config}-digest",
        )
        records[record.experiment_id] = record, allocation
    proposal = ReflectionProposal(
        "Trying reverse order could distribute workers across both tasks.",
        "Reverse order improved measured expected value.",
        f"{session}-default", f"{session}-reverse", "improved",
    )
    return proposal, source, scene, records


def test_verified_reflections_are_persisted_deduplicated_and_versioned(tmp_path):
    database = tmp_path / "knowledge.sqlite3"
    service = KnowledgeService(database)
    proposal, source, scene, records = comparison((10, 10), "first")
    first = service.propose(proposal, source, scene, records.__getitem__)
    assert first["status"] == "verified"
    assert first["knowledge_version"] == 1
    assert first["source"]["task_id"] == source.task_id
    assert first["evidence"][1]["expected_value"] == 17
    assert service.propose(proposal, source, scene, records.__getitem__) == first

    # The same execution pair in the opposite order remains one observation.
    service = KnowledgeService(database)
    proposal = replace(proposal, experiment_id=proposal.reference_experiment_id,
                       reference_experiment_id=proposal.experiment_id, expected_value_effect="regressed")
    duplicate = service.propose(proposal, source, scene, records.__getitem__)
    assert duplicate["duplicate_of"] == first["reflection_id"]
    assert service.explain(duplicate["reflection_id"]) == duplicate

    proposal, source, scene, records = comparison((10, 9), "second")
    knowledge_id = first["knowledge_id"]
    entry, = service.query(scene)
    assert entry["knowledge_id"] == knowledge_id
    assert entry["version"] == 1
    assert service.explain(knowledge_id)["recent_evidence"] == [first]
    second = service.propose(proposal, source, scene, records.__getitem__)
    assert second["knowledge_id"] == knowledge_id
    assert second["knowledge_version"] == 2
    assert service.explain(knowledge_id)["observations"] == {"improved": 2}
    assert service.explain(knowledge_id, version=1)["recent_evidence"] == [first]

    proposal, source, scene, records = comparison((10, 0), "conflict")
    conflicting = service.propose(
        replace(proposal, expected_value_effect="unchanged"), source, scene, records.__getitem__,
    )
    assert conflicting["status"] == "verified"
    assert service.query(scene) == []
    latest = service.explain(knowledge_id)
    assert latest["status"] == "conflicted"
    assert latest["version"] == 3
    assert latest["observations"] == {"improved": 2, "unchanged": 1}
    assert latest["recent_evidence"] == [conflicting, second, first]
    assert service.explain(knowledge_id, version=2)["status"] == "verified"


def test_query_transfers_between_scales_and_preserves_structural_filters(tmp_path):
    service = KnowledgeService(tmp_path / "knowledge.sqlite3")
    proposal, source, small, records = comparison((10, 10), "small", workers=50, tasks=20)
    first = service.propose(proposal, source, small, records.__getitem__)
    _, _, large, _ = comparison((10, 9), "large", workers=500, tasks=200)
    transferred, = service.query(large)
    assert transferred["knowledge_id"] == first["knowledge_id"]
    assert transferred["scope"]["task_scale"] == "small"

    # Both scales have evidence for the same profiles, with different effects.
    proposal, source, large, records = comparison((10, 0), "large", workers=500, tasks=200)
    local = service.propose(replace(proposal, expected_value_effect="unchanged"), source, large, records.__getitem__)
    assert local["knowledge_id"] != first["knowledge_id"]
    assert [entry["knowledge_id"] for entry in service.query(large)] == [local["knowledge_id"]]
    assert [entry["knowledge_id"] for entry in service.query(small)] == [first["knowledge_id"]]

    sparse = SceneState(json.dumps({"P": [[0] * 200] * 500, "v": [10] * 200}))
    _, _, below_capacity, _ = comparison((10, 10), "fewer-workers", workers=100, tasks=200)
    assert service.query(sparse) == []
    assert service.query(below_capacity) == []

    proposal, source, large, records = comparison((10, 8), "conflict", workers=500, tasks=200)
    service.propose(proposal, source, large, records.__getitem__)
    assert service.explain(local["knowledge_id"])["status"] == "conflicted"
    assert service.query(large) == []
    assert [entry["knowledge_id"] for entry in service.query(small)] == [first["knowledge_id"]]


def test_query_ranks_local_scale_before_more_frequent_transferred_evidence(tmp_path):
    service = KnowledgeService(tmp_path / "knowledge.sqlite3")
    for index, value in enumerate((10, 9)):
        proposal, source, small, records = comparison((10, value), f"small-{index}", workers=50, tasks=20)
        transfer = service.propose(proposal, source, small, records.__getitem__)
    assert transfer["knowledge_version"] == 2

    proposal, source, large, records = comparison((10, 8), "large", workers=500, tasks=200)
    records = {
        key: (replace(record, version="2.0"), allocation) for key, (record, allocation) in records.items()
    }
    local = service.propose(proposal, source, large, records.__getitem__)
    assert [entry["knowledge_id"] for entry in service.query(large)] == [
        local["knowledge_id"], transfer["knowledge_id"],
    ]
    assert [entry["knowledge_id"] for entry in service.query(large, limit=1)] == [local["knowledge_id"]]
    assert [entry["knowledge_id"] for entry in service.query(small)] == [
        transfer["knowledge_id"], local["knowledge_id"],
    ]


@pytest.mark.parametrize(("record_changes", "allocation", "claim", "reason"), [
    ({"task_id": "other"}, [1, 0], "improved", "current scene task"),
    ({"experiment_id": "other"}, [1, 0], "improved", "different experiment identity"),
    ({"scene_digest": "other"}, [1, 0], "improved", "current scene task"),
    ({"status": "running"}, [1, 0], "improved", "completed, valid"),
    ({}, None, "improved", "completed, valid"),
    ({}, [True, 0], "improved", "task index"),
    ({"metrics": {"expected_value": 100}}, [1, 0], "improved", "inconsistent"),
    ({}, [1, 0], "regressed", "measured effect improved"),
])
def test_invalid_evidence_never_promotes_knowledge(tmp_path, record_changes, allocation, claim, reason):
    service = KnowledgeService(tmp_path / "knowledge.sqlite3")
    proposal, source, scene, records = comparison((10, 10), "run")
    record, _ = records[proposal.experiment_id]
    records[record.experiment_id] = replace(record, **record_changes), allocation
    result = service.propose(replace(proposal, expected_value_effect=claim), source, scene, records.__getitem__)
    assert result["status"] == "rejected"
    assert reason in result["reason"]
    assert service.explain(result["reflection_id"]) == result
    assert service.query(scene) == []


def test_concurrent_writers_create_one_revision_per_observation(tmp_path):
    database = tmp_path / "knowledge.sqlite3"

    def submit(index):
        proposal, source, scene, records = comparison((10, 10), f"run-{index}")
        return KnowledgeService(database).propose(proposal, source, scene, records.__getitem__)

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(submit, range(8)))
    assert len({result["knowledge_id"] for result in results}) == 1
    assert all("duplicate_of" not in result for result in results)
    assert {result["knowledge_version"] for result in results} == set(range(1, 9))
    assert KnowledgeService(database).explain(results[0]["knowledge_id"])["observations"] == {"improved": 8}


def test_same_pair_changed_text_and_reversed_order_do_not_add_observations(tmp_path):
    database = tmp_path / "knowledge.sqlite3"
    service = KnowledgeService(database)
    proposal, source, scene, records = comparison((10, 10), "one-pair")
    first = service.propose(proposal, source, scene, records.__getitem__)
    rewritten = service.propose(replace(proposal, conclusion="Different wording"),
                                source, scene, records.__getitem__)
    reversed_proposal = replace(proposal, reference_experiment_id=proposal.experiment_id,
                                experiment_id=proposal.reference_experiment_id,
                                expected_value_effect="regressed")
    reversed_result = service.propose(reversed_proposal, source, scene, records.__getitem__)
    assert rewritten["duplicate_of"] == reversed_result["duplicate_of"] == first["reflection_id"]
    assert service.explain(first["knowledge_id"])["observations"] == {"improved": 1}
    with sqlite3.connect(database) as db:
        assert db.execute("SELECT count(*) FROM knowledge_revisions").fetchone()[0] == 1


def test_reusing_experiment_id_in_another_pair_is_rejected(tmp_path):
    database = tmp_path / "knowledge.sqlite3"
    service = KnowledgeService(database)
    proposal, source, scene, records = comparison((10, 10), "shared")
    first = service.propose(proposal, source, scene, records.__getitem__)
    other, other_source, _, other_records = comparison((10, 10), "other")
    other_records[proposal.reference_experiment_id] = records[proposal.reference_experiment_id]
    shared = replace(other, reference_experiment_id=proposal.reference_experiment_id)
    # Same business ID in another task is rejected by normal task identity
    # checking before it can masquerade as an independent execution.
    rejected = service.propose(shared, other_source, scene, other_records.__getitem__)
    assert rejected["status"] == "rejected"
    assert service.explain(first["knowledge_id"])["observations"] == {"improved": 1}


def _submit_shared_pair(database, wording):
    proposal, source, scene, records = comparison((10, 10), "same-process-pair")
    return KnowledgeService(database).propose(
        replace(proposal, conclusion=wording), source, scene, records.__getitem__)


def test_two_processes_cannot_create_two_observations_for_one_pair(tmp_path):
    database = tmp_path / "knowledge.sqlite3"
    with ProcessPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(_submit_shared_pair, (database, database), ("first", "second")))
    assert len([item for item in results if "duplicate_of" not in item]) == 1
    first = next(item for item in results if "duplicate_of" not in item)
    assert KnowledgeService(database).explain(first["knowledge_id"])["observations"] == {"improved": 1}


def test_same_pair_changed_record_cannot_rewrite_authoritative_evidence(tmp_path):
    database = tmp_path / "knowledge.sqlite3"
    service = KnowledgeService(database)
    proposal, source, scene, records = comparison((10, 10), "same-pair-conflict")
    first = service.propose(proposal, source, scene, records.__getitem__)
    record, allocation = records[proposal.experiment_id]
    records[proposal.experiment_id] = replace(record, result_ref="changed.json"), allocation
    with pytest.raises(ValueError, match="conflicts with an earlier"):
        service.propose(replace(proposal, conclusion="different text"),
                        source, scene, records.__getitem__)
    assert service.explain(first["knowledge_id"])["observations"] == {"improved": 1}
