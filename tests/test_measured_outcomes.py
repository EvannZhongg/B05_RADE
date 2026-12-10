"""Retained portfolio scores must keep their arm attribution through knowledge retrieval."""

from copy import deepcopy
import json
import sqlite3

import pytest

from agent_runtime.memory_summarizer import MemorySummarizer
from rade_tasks.experiments import measured_outcome
from rade_tasks.knowledge import KnowledgeService, scene_scope
from rade_tasks.memory.summaries import summarize_measured_run
from rade_tasks.scene import SceneState
from test_memory_summarizer import archive, _add_event, _memory, _provider


CONFIGURATION = {
    "strategy_id": "hls_block_mix", "config_id": "default", "version": "c" * 64,
    "parameters": json.dumps({"rounds": 128, "block_size": 32}), "seed": "42",
    "incumbent_experiment_id": "fast",
}
RESULT = {
    "status": "completed", "valid": True, "metrics": {"expected_value": 5321.285066980429},
    "analysis": {"ablation": {
        "selected_arm": "continuation", "comparable": True,
        "budget_seconds_per_arm": 10,
        "attribution": "paired_measurement_not_causal_proof_of_switch_implementation",
        "mechanism_delta": 3.024689108910934,
        "versus_continuation_delta": -19.3756838438494,
        "arms": {
            "enabled": {"expected_value": 5301.90938313658},
            "disabled": {"expected_value": 5298.884694027669},
            "continuation": {"expected_value": 5321.285066980429},
        },
    }},
}


def measured_archive(archive, result):
    path, _ = archive
    scene = SceneState('{"P":[[0.8,0.7],[1,0]],"v":[10,10]}')
    with sqlite3.connect(path) as db:
        db.execute("UPDATE scene_runs SET scene_scope_json = ? WHERE scene_run_id = 'run-a'",
                   (json.dumps(scene_scope(scene)),))
        _add_event(db, "run-a", "job_submitted", {
            "job_id": "selected", "kind": "experiment", "details": CONFIGURATION,
        })
        event_id = _add_event(db, "run-a", "job_completed", {
            "job_id": "selected", "kind": "experiment", "elapsed_seconds": 40,
            "result_summary": result,
        })
    return path, scene, event_id


def test_reported_continuation_winner_survives_deterministic_summary_query_and_explain(archive):
    path, scene, _ = measured_archive(archive, RESULT)
    summary = summarize_measured_run(path, "run-a")
    assert summary.status == "completed", summary.error
    service = KnowledgeService(path)
    found, = service.search(scene)["memories"]
    detail = service.explain(found["memory_id"])
    assert "continuation" in found["title"]
    assert found["summary"].startswith("Selected arm continuation; expected value 5321.285066980429")
    assert found["measured_outcomes"] == detail["measured_outcomes"]
    outcome, = found["measured_outcomes"]
    assert json.loads(detail["outcome"])["selected_arm"] == "continuation"
    assert outcome["expected_value"] == RESULT["metrics"]["expected_value"]
    assert outcome["ablation"]["arm_expected_values"]["enabled"] == 5301.90938313658
    assert outcome["ablation"]["versus_continuation_delta"] == -19.3756838438494
    assert outcome["ablation"]["mechanism_delta"] == 3.024689108910934
    assert outcome["recipe_scope"] == "submitted_experiment"
    assert outcome["incumbent_experiment_id"] == "fast"
    assert outcome["recipe"]["parameters"] == {"rounds": 128, "block_size": 32}
    assert outcome["recipe"]["seed"] == 42
    assert json.loads(detail["strategy"]) == outcome["recipe"]
    assert summarize_measured_run(path, "run-a").memory_ids == summary.memory_ids


@pytest.mark.parametrize("selected", ["enabled", "disabled", "continuation"])
@pytest.mark.parametrize("comparable", [True, False])
def test_winner_and_incomplete_ablation_keep_independent_scores(archive, selected, comparable):
    result = deepcopy(RESULT)
    result["analysis"]["ablation"].update(selected_arm=selected, comparable=comparable)
    result["metrics"]["expected_value"] = result["analysis"]["ablation"]["arms"][selected]["expected_value"]
    if not comparable:
        result["status"] = "timed_out"
        result["analysis"]["ablation"]["attribution"] = "incomplete_ablation"
        # Raw differences must never masquerade as equal-budget evidence.
        result["analysis"]["ablation"]["observed_mechanism_delta"] = 3.024689108910934
    path, scene, _ = measured_archive(archive, result)
    summary = summarize_measured_run(path, "run-a")
    assert summary.status == "completed", summary.error
    memory, = KnowledgeService(path).search(scene)["memories"]
    outcome, = memory["measured_outcomes"]
    assert outcome["selected_arm"] == selected
    assert outcome["expected_value"] == result["metrics"]["expected_value"]
    assert outcome["ablation"]["comparable"] is comparable
    if not comparable:
        assert outcome["status"] == "timed_out"
        assert outcome["ablation"]["mechanism_delta"] is None
        assert outcome["ablation"]["versus_continuation_delta"] is None
    assert outcome["ablation"]["arm_expected_values"] == {
        key: arm["expected_value"] for key, arm in RESULT["analysis"]["ablation"]["arms"].items()
    }


def test_llm_receives_and_persists_the_same_server_measured_outcome(archive):
    path, scene, event_id = measured_archive(archive, RESULT)
    provider = _provider(_memory("interaction_event", event_id))
    summary = MemorySummarizer(provider).summarize(path, "run-a")
    assert summary.status == "completed", summary.error
    evidence = json.loads(provider.requests[0].messages[0].content)["evidence"]
    content = next(item["content"] for item in evidence if item["source_id"] == event_id)
    found, = KnowledgeService(path).search(scene)["memories"]
    assert found["measured_outcomes"] == [content["outcome"]]
    assert content["outcome"]["selected_arm"] == "continuation"
    assert "measured_outcomes" not in json.loads(provider.content)["memories"][0]


def test_direct_and_missing_results_do_not_invent_an_authored_winner():
    direct = measured_outcome("direct", CONFIGURATION, {"status": "completed", "valid": True,
                                                       "metrics": {"expected_value": 10}})
    assert direct["selected_arm"] == "direct" and direct["ablation"] is None
    missing = measured_outcome("failed", CONFIGURATION, {"status": "failed"})
    assert missing["selected_arm"] is None and missing["expected_value"] is None
    assert missing["ablation"] is None


def test_partial_ablation_preserves_only_the_verified_arm(archive):
    result = deepcopy(RESULT)
    ablation = result["analysis"]["ablation"]
    ablation.update(selected_arm="enabled", comparable=False, attribution="incomplete_ablation")
    ablation["arms"] = {"enabled": ablation["arms"]["enabled"]}
    result.update(status="timed_out", metrics={"expected_value": 5301.90938313658})
    path, scene, _ = measured_archive(archive, result)
    assert summarize_measured_run(path, "run-a").status == "completed"
    memory, = KnowledgeService(path).search(scene)["memories"]
    outcome, = memory["measured_outcomes"]
    assert outcome["selected_arm"] == "enabled" and outcome["status"] == "timed_out"
    assert outcome["ablation"]["arm_expected_values"] == {"enabled": 5301.90938313658}
    assert outcome["ablation"]["mechanism_delta"] is None
    assert outcome["ablation"]["versus_continuation_delta"] is None


def test_query_keeps_attribution_when_text_is_truncated_and_bounds_measurements(archive):
    path, scene, event_id = measured_archive(archive, RESULT)
    references = [{"source_type": "interaction_event", "source_id": event_id, "description": "winner"}]
    with sqlite3.connect(path) as db:
        for index in range(3):
            config = {**CONFIGURATION, "parameters": json.dumps({"rounds": index})}
            job_id = f"other-{index}"
            _add_event(db, "run-a", "job_submitted", {"kind": "experiment", "job_id": job_id, "details": config})
            ref = _add_event(db, "run-a", "job_completed", {"kind": "experiment", "job_id": job_id, "result_summary": RESULT})
            references.append({"source_type": "interaction_event", "source_id": ref, "description": "other"})
    memory = _memory("interaction_event", event_id)
    memory.update(summary="long " * 200, evidence=references)
    assert MemorySummarizer(_provider(memory)).summarize(path, "run-a").status == "completed"
    service = KnowledgeService(path)
    found, = service.search(scene)["memories"]
    assert len(found["summary"]) == 400
    assert found["measured_outcome_count"] == 4 and len(found["measured_outcomes"]) == 2
    assert found["measured_outcomes"][0]["experiment_id"] == "selected"
    assert found["measured_outcomes"][0]["selected_arm"] == "continuation"
    assert len(service.explain(found["memory_id"])["measured_outcomes"]) == 4
