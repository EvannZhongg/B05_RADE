"""6D provenance checks for knowledge-linked experiment selection."""

from dataclasses import replace

import pytest

from agent_core.session import Session
from agent_runtime.knowledge_usage_trace import KnowledgeUsageTrace
from rade_tasks.experiments import ExperimentRecord
from rade_tasks.results import SceneResult
from rade_tasks.scene import SceneState
from test_graph_runtime_integration import host_setup
from test_knowledge_usage_trace import LinkedKnowledgeProvider, SOURCE


SCENE = SceneState('{"P":[[0.5]],"v":[10]}').snapshot
SELECTED = SceneResult("job-1", [0], 5.0)


def record(**changes):
    original = ExperimentRecord("job-1", "marginal_greedy", "default", "1", 0, 30,
                                "current-digest", "current-run", "completed", 1.0, 1.0,
                                True, {"expected_value": 5.0}, None, "ref", "digest")
    return replace(original, **changes)


def trace_with_source():
    session = Session()
    trace = KnowledgeUsageTrace(session, "current-run", "current-run", "current-digest")
    trace.retrieved({"knowledge": [SOURCE]}, presented=True)
    return trace, session


@pytest.mark.parametrize("change", [
    {"task_id": "other-run"}, {"scene_digest": "other-digest"},
    {"strategy_id": "other-strategy"},
])
def test_cross_scene_and_strategy_experiment_cannot_link(change):
    trace, _ = trace_with_source()
    with pytest.raises(ValueError, match="current scene"):
        trace.link_experiment("relation-1", "marginal_greedy", record(**change))
    assert trace.summary()["knowledge_usage_level"] == 1


def test_unpresented_text_and_conflicting_relation_cannot_link():
    trace = KnowledgeUsageTrace(Session(), "current-run", "current-run", "current-digest")
    trace.retrieved({"knowledge": [SOURCE]}, presented=False)
    with pytest.raises(ValueError, match="presented"):
        trace.validate_relation("relation-1", "marginal_greedy")
    trace.retrieved({"knowledge": [SOURCE]}, presented=True)
    trace.retrieved({"knowledge": [{**SOURCE, "source_memory_version": 2,
                                     "memory_version": 2}]}, presented=True)
    with pytest.raises(ValueError, match="presented"):
        trace.validate_relation("relation-1", "marginal_greedy")
    assert trace.summary()["selected_knowledge_experiment_id"] is None


def test_duplicate_and_conflicting_experiment_id_cannot_pollute_trace():
    trace, session = trace_with_source()
    trace.link_experiment("relation-1", "marginal_greedy", record())
    before = len(session.journal)
    trace.link_experiment("relation-1", "marginal_greedy", record())
    assert len(session.journal) == before
    trace.retrieved({"knowledge": [{**SOURCE, "relation_id": "relation-2"}]}, presented=True)
    with pytest.raises(ValueError, match="conflicting source"):
        trace.link_experiment("relation-2", "marginal_greedy", record())


def test_only_completed_valid_selected_and_recomputed_experiment_reaches_level_three():
    trace, session = trace_with_source()
    trace.link_experiment("relation-1", "marginal_greedy", record())
    trace.experiment_result("job-1", {"experiment_id": "job-1", "strategy_id": "marginal_greedy",
                                      "status": "running", "valid": None})
    trace.selected(SELECTED, record(), SCENE)
    assert trace.summary()["knowledge_usage_level"] == 2
    trace.experiment_result("job-1", {"experiment_id": "job-1", "strategy_id": "marginal_greedy",
                                      "status": "failed", "valid": False})
    trace.selected(SELECTED, record(), SCENE)
    assert trace.summary()["knowledge_usage_level"] == 2
    complete = {"experiment_id": "job-1", "strategy_id": "marginal_greedy",
                "status": "completed", "valid": True}
    trace.experiment_result("job-1", complete)
    count = len(session.journal)
    trace.experiment_result("job-1", complete)
    assert len(session.journal) == count
    trace.selected(SceneResult("other-job", [0], 5.0), record(), SCENE)
    trace.selected(SceneResult("job-1", [0], 6.0), record(), SCENE)
    trace.selected(SELECTED, record(metrics={"expected_value": 4.0}), SCENE)
    trace.selected(SELECTED, record(status="cancelled"), SCENE)
    assert trace.summary()["knowledge_usage_level"] == 2
    trace.selected(SELECTED, record(), SCENE)
    assert trace.summary()["knowledge_usage_level"] == 3
    assert trace.summary()["selected_knowledge_evaluation_value"] == 5.0
    chosen = [event.payload for event in session.journal
              if event.event_type == "application_knowledge_strategy_selected"]
    assert len(chosen) == 1
    assert chosen[0]["final_selection_id"] == "job-1"
    assert chosen[0]["evaluation_value"] == 5.0
    assert chosen[0]["evidence_refs"] == SOURCE["evidence_refs"]
    trace.selected(SELECTED, record(), SCENE)
    assert len([event for event in session.journal
                if event.event_type == "application_knowledge_strategy_selected"]) == 1


def test_real_sqlite_selection_keeps_scene_task_as_last_journal_event(tmp_path):
    host, root, inputs = host_setup(
        tmp_path, graph={"enabled": True, "auto_archive": True, "auto_build": True})
    plane = host.planes.ensure(host.sessions)
    provider = LinkedKnowledgeProvider()
    plane.provider = provider
    plane.agent._provider = provider
    plane.agent._context._provider = provider
    try:
        a = host.run_scene_task("a", "scene1_1.json", inputs, root / "output", mode="rethink")
        assert a.task["status"] == "completed"
        (inputs / "scene1_2.json").write_text(
            '{"P":[[0.1,0.1],[0.3,0.1]],"v":[10,8]}', encoding="utf-8")
        b = host.run_scene_task("b", "scene1_2.json", inputs, root / "output", mode="rethink")
        assert b.task["status"] == "completed"
        events = [event for event in host.sessions.session.journal
                  if event.payload.get("scene_run_id") == b.task["task_id"]]
        selection = [event.payload for event in events
                     if event.event_type == "application_knowledge_strategy_selected"]
        assert selection and selection[0]["final_selection_id"] == b.task["experiment_id"]
        assert selection[0]["evaluation_value"] == pytest.approx(b.task["expected_value"])
        summary = [event.payload for event in events
                   if event.event_type == "application_knowledge_usage_summary"]
        assert summary[0]["knowledge_usage_level"] == 3
        assert host.sessions.session.journal[-1].event_type == "application_scene_task"
    finally:
        host.close()
