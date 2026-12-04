"""Real SQLite checks for bounded graph knowledge retrieval."""

import json
import sqlite3
from hashlib import sha256

from agent_core.llm import LLMResponse
from agent_core.tools import ToolCall
from agent_runtime.graph_knowledge import related_graph_knowledge
from agent_runtime.knowledge_tools import GraphKnowledgeQueryTool
from agent_runtime.scene_input import SceneInput
from agent_runtime.scene_tool import SceneToolContext
from rade_memory import GraphService
from rade_tasks.scene import SceneState

from test_knowledge_recovery_e2e import (
    DeterministicRecoveryProvider, _prepared_recovery, _recovery_approval,
)
from test_graph_runtime_integration import attach_fake_provider, host_setup
from test_graph_service import PipelineFakeProvider


class KnowledgeUsingProvider(PipelineFakeProvider):
    """Only model decisions are deterministic; tools and persistence are real."""

    def __init__(self):
        super().__init__()
        self.stage = 0
        self.tool_names = []
        self.agent_requests = []
        self.used_graph_source = None

    def stream(self, request, on_text_delta, on_reasoning_delta=None):
        if request.tools:
            self.agent_requests.append(request)
            users = [message for message in request.messages if message.role == "user"]
            current = str(users[-1].content) if users else ""
            if '"filename": "scene1_2.json"' in current:
                if self.stage == 0:
                    self.stage = 1
                    self.tool_names.append("knowledge_query")
                    return LLMResponse(None, tool_calls=(ToolCall("graph-b", "knowledge_query", {"limit": 5}),))
                if self.stage == 1:
                    tool_messages = [message for message in request.messages if message.role == "tool"]
                    response = json.loads(str(tool_messages[-1].content))
                    knowledge = response.get("output", {}).get("graph_knowledge", [])
                    if not knowledge:
                        return LLMResponse("No trustworthy graph knowledge to test")
                    source = knowledge[0]
                    self.used_graph_source = source["source_scene_run_id"]
                    self.stage = 2
                    self.tool_names.append("experiment_run")
                    return LLMResponse(None, tool_calls=(ToolCall("experiment-b", "experiment_run", {
                        "strategy_id": source["source_strategy_id"], "config_id": "reverse"}),))
                if self.stage == 2:
                    tool_messages = [message for message in request.messages if message.role == "tool"]
                    response = json.loads(str(tool_messages[-1].content))
                    experiment_id = response.get("output", {}).get("experiment_id")
                    if isinstance(experiment_id, str):
                        self.stage = 3
                        self.tool_names.append("experiment_get")
                        return LLMResponse(None, tool_calls=(ToolCall("result-b", "experiment_get", {
                            "experiment_id": experiment_id}),))
            return LLMResponse("Done")
        return super().stream(request, on_text_delta, on_reasoning_delta)


def test_broken_graph_database_fails_closed_at_tool_boundary(tmp_path):
    database = tmp_path / "invalid.sqlite3"
    database.write_bytes(b"not a SQLite database")
    raw = '{"P":[[0.6,0.1],[0.2,0.9]],"v":[11,4]}'
    state = SceneState(raw)
    scene = SceneInput(raw, state, sha256(raw.encode()).hexdigest(), "scene1_1.json", "scene")

    class BrokenGraph:
        def query_related_knowledge(self, scene, *, limit):
            return related_graph_knowledge(None, database, scene.state, scene.digest, limit=limit)

    context = SceneToolContext(workspace=None, session=None, scene=scene, graph=BrokenGraph())
    result = GraphKnowledgeQueryTool().execute({}, context)
    assert result == {"knowledge": [], "candidate_count": 0, "limited": False,
                      "unverifiable_candidates": 1,
                      "warning": "graph_database_unavailable"}


def test_other_scene_receives_governed_observation_with_source(tmp_path):
    path, _, _, _, _, successor, recovery, plan = _prepared_recovery(tmp_path)
    record = recovery.commit_recovery(plan, _recovery_approval(plan))
    assert recovery.run_graph_build(record.recovery_id, DeterministicRecoveryProvider()).status == "completed"
    current = SceneState('{"P":[[0.6,0.1],[0.2,0.9]],"v":[11,4]}')
    result = related_graph_knowledge(GraphService(path), path, current, "different-scene", limit=5)
    assert result["knowledge"]
    assert any(item["memory_id"] == successor.memory_id for item in result["knowledge"])
    for item in result["knowledge"]:
        assert item["source_scene_run_id"] != ""
        assert item["source_scene_digest"] != "different-scene"
        assert item["relation_status"] == "observed"
        assert item["governance_disposition"] == "not_flagged"
        assert item["evidence_refs"]
        assert item["source_experiment_id"]
        assert item["source_strategy_id"]
        assert item["source_expected_value"] is not None
        assert item["applicability_semantics_verified"] is False


def test_same_scene_digest_is_not_cross_scene_knowledge(tmp_path):
    path, _, _, _, _, successor, recovery, plan = _prepared_recovery(tmp_path)
    record = recovery.commit_recovery(plan, _recovery_approval(plan))
    assert recovery.run_graph_build(record.recovery_id, DeterministicRecoveryProvider()).status == "completed"
    from rade_memory import load_graph_input
    source = load_graph_input(path, successor.memory_id, version=1)
    current = SceneState('{"P":[[0.6,0.1],[0.2,0.9]],"v":[11,4]}')
    result = related_graph_knowledge(GraphService(path), path, current,
                                     source.scene_run.scene_digest, limit=5)
    assert all(item["memory_id"] != successor.memory_id for item in result["knowledge"])


def test_runtime_presents_bounded_unified_knowledge_before_rethink(tmp_path):
    host, root, inputs = host_setup(
        tmp_path, graph={"enabled": True, "auto_archive": True, "auto_build": True})
    provider = attach_fake_provider(host)
    try:
        first = host.run_scene_task("first", "scene1_1.json", inputs, root / "output",
                                    mode="rethink")
        assert first.task["status"] == "completed"
        assert "graph_knowledge_retrieved" not in first.task
        (inputs / "scene1_2.json").write_text(
            '{"P":[[0.6,0],[0.4,0.9]],"v":[11,4]}', encoding="utf-8")
        second = host.run_scene_task("second", "scene1_2.json", inputs, root / "output",
                                     mode="rethink")
        assert second.task["status"] == "completed", second.task
        assert "graph_knowledge_retrieved" not in second.task
        agent_requests = [request for request in provider.calls if request.tools]
        assert any("knowledge_query" in {tool.name for tool in request.tools}
                   for request in agent_requests)
        assert any('"prior_knowledge"' in str(message.content)
                   for request in agent_requests for message in request.messages)
        third = host.run_scene_task("third", "scene1_1.json", inputs,
                                    root / "output-third", mode="norethink")
        assert third.task["status"] == "completed"
        assert "graph_knowledge_retrieved" not in third.task
    finally:
        host.close()


def test_three_scene_chain_uses_graph_then_real_experiment(tmp_path):
    host, root, inputs = host_setup(
        tmp_path, graph={"enabled": True, "auto_archive": True, "auto_build": True})
    plane = host.planes.ensure(host.sessions)
    provider = KnowledgeUsingProvider()
    plane.provider = provider
    plane.agent._provider = provider
    plane.agent._context._provider = provider
    try:
        a = host.run_scene_task("a", "scene1_1.json", inputs, root / "output", mode="rethink")
        assert a.task["status"] == "completed"
        (inputs / "scene1_2.json").write_text(
            '{"P":[[0.6,0],[0.4,0.9]],"v":[11,4]}', encoding="utf-8")
        b = host.run_scene_task("b", "scene1_2.json", inputs, root / "output", mode="rethink")
        assert b.task["status"] == "completed", b.task
        assert "graph_knowledge_retrieved" not in b.task
        assert provider.used_graph_source == a.task["task_id"]
        assert provider.tool_names == ["knowledge_query", "experiment_run", "experiment_get"]
        (inputs / "scene1_3.json").write_text(
            '{"P":[[0.61,0],[0.39,0.88]],"v":[12,4]}', encoding="utf-8")
        c = host.run_scene_task("c", "scene1_3.json", inputs, root / "output", mode="rethink")
        assert c.task["status"] == "completed", c.task
        assert "graph_knowledge_retrieved" not in c.task
        assert len({a.task["task_id"], b.task["task_id"], c.task["task_id"]}) == 3
        with sqlite3.connect(root / "knowledge.sqlite3") as db:
            assert db.execute("SELECT COUNT(*) FROM scene_runs WHERE scene_run_id IN (?,?,?)",
                              (a.task["task_id"], b.task["task_id"], c.task["task_id"])).fetchone()[0] == 3
            assert db.execute("SELECT COUNT(*) FROM memories WHERE source_scene_run_id=?",
                              (b.task["task_id"],)).fetchone()[0] >= 1
            assert db.execute("SELECT COUNT(*) FROM interaction_events WHERE scene_run_id=? "
                              "AND event_type='job_submitted'",
                              (b.task["task_id"],)).fetchone()[0] >= 2
            assert db.execute("SELECT COUNT(*) FROM interaction_events WHERE scene_run_id=? "
                              "AND event_type='job_completed'",
                              (b.task["task_id"],)).fetchone()[0] >= 2
    finally:
        host.close()
