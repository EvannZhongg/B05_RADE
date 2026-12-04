"""Independent chronological real-SQLite transfer chains."""

import json
import sqlite3

import pytest

from test_graph_runtime_integration import host_setup
from test_knowledge_usage_trace import LinkedKnowledgeProvider


CASES = (
    ("similar", None,
     {"P": [[0.1, 0.1], [0.3, 0.1]], "v": [10, 8]},
     {"P": [[0.11, 0.1], [0.3, 0.1]], "v": [10, 8]}),
    ("probability_shift", None,
     {"P": [[0.8, 0.2], [0.1, 0.7]], "v": [10, 8]},
     {"P": [[0.75, 0.25], [0.15, 0.65]], "v": [10, 8]}),
    ("small_to_large", None,
     {"P": [[0.1, 0.1, 0], [0.3, 0.1, 0.2], [0.2, 0.4, 0.1]], "v": [10, 8, 5]},
     {"P": [[0.11, 0.1, 0], [0.31, 0.1, 0.2], [0.2, 0.41, 0.1]], "v": [10, 8, 5]}),
    ("large_to_small",
     {"P": [[0.5, 0, 0.1], [0.5, 1, 0.1], [0.2, 0.3, 0.4]], "v": [10, 3, 5]},
     {"P": [[0.1, 0.1], [0.3, 0.1]], "v": [10, 8]},
     {"P": [[0.11, 0.1], [0.3, 0.1]], "v": [10, 8]}),
    ("value_shift", None,
     {"P": [[0.1, 0.1], [0.3, 0.1]], "v": [4, 20]},
     {"P": [[0.11, 0.1], [0.3, 0.1]], "v": [5, 19]}),
    ("negative_current_experiment", None,
     {"P": [[0.1, 0.3], [0.3, 0.5]], "v": [10, 8]},
     {"P": [[0.11, 0.3], [0.3, 0.5]], "v": [10, 8]}),
)


def run_chain(tmp_path, name, first_scene, second_scene, third_scene):
    host, root, inputs = host_setup(
        tmp_path, graph={"enabled": True, "auto_archive": True, "auto_build": True})
    plane = host.planes.ensure(host.sessions)
    provider = LinkedKnowledgeProvider()
    plane.provider = provider
    plane.agent._provider = provider
    plane.agent._context._provider = provider
    results = []
    try:
        if first_scene is not None:
            (inputs / "scene1_1.json").write_text(json.dumps(first_scene), encoding="utf-8")
        for label, filename, scene in (("A", "scene1_1.json", None),
                                       ("B", "scene1_2.json", second_scene),
                                       ("C", "scene1_3.json", third_scene)):
            if scene is not None:
                (inputs / filename).write_text(json.dumps(scene), encoding="utf-8")
            outcome = host.run_scene_task(label, filename, inputs, root / "output", mode="rethink")
            task = outcome.task
            assert task["status"] == "completed", task
            events = [event.payload for event in host.sessions.session.journal
                      if event.payload.get("scene_run_id") == task["task_id"]]
            summary = next(item for item in events if "knowledge_usage_level" in item)
            linked = [event for event in host.sessions.session.journal
                      if event.event_type == "application_graph_knowledge_referenced"
                      and event.payload.get("scene_run_id") == task["task_id"]]
            linked_value = None
            if linked:
                observed = plane.tool_context.experiments.get(
                    linked[0].payload["current_experiment_id"])
                if isinstance(observed.get("metrics"), dict):
                    linked_value = observed["metrics"]["expected_value"]
            results.append({"label": label, "scene_run_id": task["task_id"],
                            "P1": task["baseline_expected_value"], "P2": task["expected_value"],
                            "delta": task["expected_value"] - task["baseline_expected_value"],
                            "retrieved": summary["verified_memory_count"] >= 1,
                            "level": summary["knowledge_usage_level"],
                            "linked_experiments": summary["linked_experiment_count"],
                            "linked_experiment_value": linked_value,
                            "selected": summary["selected_knowledge_experiment_id"]})
        assert results[1]["retrieved"] and results[1]["linked_experiments"] >= 1
        assert results[2]["retrieved"]
        with sqlite3.connect(root / "knowledge.sqlite3") as db:
            assert db.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
            assert db.execute("SELECT COUNT(*) FROM memories WHERE source_scene_run_id=?",
                              (results[1]["scene_run_id"],)).fetchone()[0] >= 1
            assert db.execute("PRAGMA foreign_key_check").fetchall() == []
        return {"name": name, "status": "PASS", "scenes": results,
                "causal_knowledge_benefit_proven": False}
    finally:
        host.close()


@pytest.mark.parametrize("name,first,second,third", CASES)
def test_independent_transfer_chains(tmp_path, name, first, second, third):
    result = run_chain(tmp_path, name, first, second, third)
    assert len({item["scene_run_id"] for item in result["scenes"]}) == 3
    if name == "negative_current_experiment":
        current = result["scenes"][1]
        assert current["linked_experiment_value"] < current["P1"]
        assert current["P2"] == current["P1"]
        assert current["selected"] is None
