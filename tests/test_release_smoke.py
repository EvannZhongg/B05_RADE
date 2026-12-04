"""Release checks for post-terminal graph work and the decision-use boundary."""

import json
from pathlib import Path

from agent_core.llm import LLMResponse
from agent_core.tools import ToolCall
from agent_runtime.host import RuntimeHost
from rade_memory import GovernanceWriteService
from tests.bridge_fixtures import open_session_message
from test_graph_service import PipelineFakeProvider


class QueryOnlyProvider(PipelineFakeProvider):
    """Exercise the unified tool without changing the selected allocation."""

    def __init__(self):
        super().__init__()
        self.queried = False

    def stream(self, request, on_text_delta, on_reasoning_delta=None):
        if request.tools and not self.queried:
            users = [message for message in request.messages if message.role == "user"]
            if users and '"filename": "scene1_2.json"' in str(users[-1].content):
                self.queried = True
                self.calls.append(request)
                return LLMResponse(None, tool_calls=(ToolCall("knowledge-b", "knowledge_query", {}),))
        return super().stream(request, on_text_delta, on_reasoning_delta)


def _two_scenes(tmp_path, *, enabled):
    root = tmp_path.resolve()
    root.mkdir(parents=True, exist_ok=True)
    open_session_message(root)
    inputs = root / "input"
    inputs.mkdir()
    (inputs / "scene1_1.json").write_text(
        '{"P":[[0.5,0],[0.5,1]],"v":[10,3]}', encoding="utf-8")
    (inputs / "scene1_2.json").write_text(
        '{"P":[[0.7,0],[0.1,0.9]],"v":[10,3]}', encoding="utf-8")
    if enabled:
        (root / "graph_pipeline.json").write_text(json.dumps(
            {"enabled": True, "auto_archive": True, "auto_build": True}), encoding="utf-8")
    host = RuntimeHost(root)
    host.open_session()
    plane = host.planes.ensure(host.sessions)
    fake = QueryOnlyProvider()
    plane.provider = fake
    plane.agent._provider = fake
    plane.agent._context._provider = fake
    return host, fake, inputs, root / "output"


def test_two_scene_graph_query_is_injected_only_when_enabled(tmp_path):
    measurements = []
    for enabled in (False, True):
        host, fake, inputs, outputs = _two_scenes(tmp_path / str(enabled), enabled=enabled)
        queries = []
        original = host.graph.query_graph
        related = []
        original_related = host.graph.query_related_knowledge
        def counted(**filters):
            queries.append(filters)
            return original(**filters)
        def counted_related(*args, **kwargs):
            related.append(kwargs)
            return original_related(*args, **kwargs)
        host.graph.query_graph = counted
        host.graph.query_related_knowledge = counted_related
        try:
            first = host.run_scene_task("scene-a", "scene1_1.json", inputs, outputs, mode="rethink")
            assert first.task["status"] == "completed"
            if enabled:
                GovernanceWriteService(host.graph.database).initialize()
                assert host.query_graph(scene_digest=first.task["scene_digest"])
            query_count_before_b = len(queries)
            second = host.run_scene_task("scene-b", "scene1_2.json", inputs, outputs, mode="rethink")
            assert second.task["status"] == "completed"
            # Runtime prefetches for both rethink scenes; the model also calls
            # the unified tool once. Disabled graph mode never queries graph.
            assert fake.queried is True
            assert [item["limit"] for item in related] == ([3, 3, 5] if enabled else [])
            assert len(queries) == query_count_before_b
            measurements.append((Path(first.task["output_path"]).read_bytes(),
                                 Path(second.task["output_path"]).read_bytes(),
                                 first.task["expected_value"], second.task["expected_value"]))
            assert len(fake.calls) >= 2
        finally:
            host.close()
    assert measurements[0] == measurements[1]
