"""Structured knowledge-use provenance; no free-text or raw SQL authorization."""

import json
from pathlib import Path

import pytest

from agent_core.llm import LLMResponse
from agent_core.session import Session
from agent_core.tools import ToolCall
from agent_runtime.knowledge_usage_trace import KnowledgeUsageTrace
from test_graph_knowledge_integration import KnowledgeUsingProvider
from test_graph_runtime_integration import host_setup
from test_graph_runtime_integration import attach_fake_provider
from agent_runtime.graph_knowledge import related_graph_knowledge
from rade_memory import GraphService
from rade_tasks.scene import SceneState
from rade_tasks.experiments import ExperimentRecord
from rade_tasks.results import SceneResult


SOURCE = {
    "memory_id": "memory-1", "memory_version": 1,
    "source_scene_run_id": "scene-a", "relation_id": "relation-1",
    "source_strategy_id": "marginal_greedy", "relation_status": "observed",
    "governance_disposition": "not_flagged",
    "evidence_refs": [["raw_document", "source-1"]],
}


def test_levels_require_structured_link_completed_experiment_and_selection():
    session = Session()
    trace = KnowledgeUsageTrace(session, "scene-b", "turn-b", "digest-b")
    record = ExperimentRecord("experiment-b", "marginal_greedy", "default", "1", 0, 30,
                              "digest-b", "scene-b", "completed", 1.0, 1.0, True,
                              {"expected_value": 5.0}, None, "ref", "digest")
    scene = SceneState('{"P":[[0.5]],"v":[10]}').snapshot
    trace.retrieved({"knowledge": [SOURCE]}, presented=True)
    assert trace.summary()["knowledge_usage_level"] == 1
    with pytest.raises(ValueError, match="presented matching strategy"):
        trace.validate_relation("invented-relation", "marginal_greedy")
    with pytest.raises(ValueError, match="presented matching strategy"):
        trace.validate_relation("relation-1", "other_strategy")
    trace.validate_relation("relation-1", "marginal_greedy")
    trace.link_experiment("relation-1", "marginal_greedy", record)
    assert trace.summary()["knowledge_usage_level"] == 2
    trace.experiment_result("experiment-b", {"experiment_id": "experiment-b",
                                             "strategy_id": "marginal_greedy",
                                             "status": "failed", "valid": False})
    trace.selected(SceneResult("experiment-b", [0], 5.0), record, scene)
    assert trace.summary()["knowledge_usage_level"] == 2
    trace.experiment_result("experiment-b", {"experiment_id": "experiment-b",
                                             "strategy_id": "marginal_greedy",
                                             "status": "completed", "valid": True})
    trace.selected(SceneResult("experiment-b", [0], 5.0), record, scene)
    summary = trace.summary()
    assert summary["knowledge_usage_level"] == 3
    assert summary["knowledge_influence_unproven"] is True
    assert summary["selected_knowledge_experiment_id"] == "experiment-b"
    events = [e for e in session.journal if e.event_type.startswith("application_")]
    assert any(e.event_type == "application_knowledge_strategy_selected" for e in events)
    assert all(e.payload["relation_id"] == "relation-1" for e in events)


def test_malformed_and_flagged_sources_do_not_enter_trace():
    session = Session()
    trace = KnowledgeUsageTrace(session, "scene", "turn")
    trace.retrieved({"knowledge": [{**SOURCE, "governance_disposition": "conflict_flagged"},
                                   {**SOURCE, "governance_disposition": "needs_review"},
                                   {**SOURCE, "evidence_refs": []},
                                   {**SOURCE, "relation_status": "hypothesis"}]}, presented=True)
    assert trace.summary()["verified_memory_count"] == 0
    assert not session.journal


def test_retrieval_without_presentation_cannot_authorize_experiment_link():
    trace = KnowledgeUsageTrace(Session(), "scene", "turn")
    trace.retrieved({"knowledge": [SOURCE]}, presented=False)
    assert trace.summary()["knowledge_usage_level"] == 0
    with pytest.raises(ValueError, match="presented matching strategy"):
        trace.validate_relation("relation-1", "marginal_greedy")


class LinkedKnowledgeProvider(KnowledgeUsingProvider):
    def __init__(self):
        super().__init__()
        self.third_scene_queried = False

    def stream(self, request, on_text_delta, on_reasoning_delta=None):
        if request.tools:
            users = [message for message in request.messages if message.role == "user"]
            current = str(users[-1].content) if users else ""
            if ('"filename": "scene1_3.json"' in current
                    and not self.third_scene_queried):
                self.third_scene_queried = True
                self.tool_names.append("knowledge_query")
                return LLMResponse(None, tool_calls=(ToolCall("graph-c", "knowledge_query", {"limit": 5}),))
            if '"filename": "scene1_2.json"' in current and self.stage == 1:
                tool_messages = [message for message in request.messages if message.role == "tool"]
                response = json.loads(str(tool_messages[-1].content))
                knowledge = response.get("output", {}).get("graph_knowledge", [])
                if knowledge:
                    source = knowledge[0]
                    self.stage = 2
                    self.tool_names.append("experiment_run")
                    return LLMResponse(None, tool_calls=(ToolCall("experiment-b", "experiment_run", {
                        "strategy_id": source["source_strategy_id"], "config_id": "reverse",
                        "source_relation_id": source["relation_id"]}),))
        return super().stream(request, on_text_delta, on_reasoning_delta)


def test_real_sqlite_graph_tool_and_experiment_emit_checked_trace(tmp_path):
    host, root, inputs = host_setup(
        tmp_path, graph={"enabled": True, "auto_archive": True, "auto_build": True})
    plane = host.planes.ensure(host.sessions)
    provider = LinkedKnowledgeProvider()
    plane.provider = provider
    plane.agent._provider = provider
    plane.agent._context._provider = provider
    try:
        first = host.run_scene_task("a", "scene1_1.json", inputs, root / "output", mode="rethink")
        assert first.task["status"] == "completed"
        (inputs / "scene1_2.json").write_text(
            '{"P":[[0.6,0],[0.4,0.9]],"v":[11,4]}', encoding="utf-8")
        second = host.run_scene_task("b", "scene1_2.json", inputs, root / "output", mode="rethink")
        assert second.task["status"] == "completed", second.task
        summaries = [e.payload for e in host.sessions.session.journal
                     if e.event_type == "application_knowledge_usage_summary"
                     and e.payload["scene_run_id"] == second.task["task_id"]]
        assert len(summaries) == 1
        assert summaries[0]["knowledge_usage_level"] >= 2
        references = [e for e in host.sessions.session.journal
                      if e.event_type == "application_graph_knowledge_referenced"
                      and e.payload["scene_run_id"] == second.task["task_id"]]
        assert references and references[0].payload["source_memory_id"]
        assert references[0].payload["evidence_refs"]
        assert summaries[0]["knowledge_influence_unproven"] is True
    finally:
        host.close()


def test_cross_scale_graph_observation_remains_unverified_for_applicability(tmp_path):
    host, root, inputs = host_setup(
        tmp_path, graph={"enabled": True, "auto_archive": True, "auto_build": True})
    attach_fake_provider(host)
    try:
        first = host.run_scene_task("a", "scene1_1.json", inputs, root / "output", mode="rethink")
        assert first.task["status"] == "completed"
    finally:
        host.close()
    database = root / "knowledge.sqlite3"
    large = SceneState((Path(__file__).resolve().parents[1]
                        / "input/scene2_1.json").read_text(encoding="utf-8"))
    result = related_graph_knowledge(GraphService(database), database, large,
                                     "different-scene-digest", limit=5)
    assert result["knowledge"]
    assert all(item["scale_differs"] and item["applicability_semantics_verified"] is False
               for item in result["knowledge"])
    trace = KnowledgeUsageTrace(Session(), "large-scene", "turn")
    trace.retrieved(result, presented=True)
    assert trace.summary()["knowledge_usage_level"] == 1
    assert trace.summary()["selected_knowledge_experiment_id"] is None
