"""Fair isolated deterministic A/B/C harness on real graph SQLite state."""

import sqlite3
import pytest

from agent_core.llm import LLMResponse
from agent_core.tools import ToolCall
from experiments.knowledge_ab_benchmark import run_comparison
from test_graph_runtime_integration import attach_fake_provider, host_setup
from test_graph_service import PipelineFakeProvider


class QueryOnlyProvider(PipelineFakeProvider):
    """Make the deterministic benchmark request the unified knowledge tool."""

    def __init__(self):
        super().__init__()
        self.queried = False

    def stream(self, request, on_text_delta, on_reasoning_delta=None):
        if request.tools and not self.queried:
            self.queried = True
            self.calls.append(request)
            return LLMResponse(None, tool_calls=(ToolCall("knowledge-b", "knowledge_query", {}),))
        return super().stream(request, on_text_delta, on_reasoning_delta)


def test_three_groups_use_same_historical_snapshot_and_valid_outputs(tmp_path):
    host, root, inputs = host_setup(
        tmp_path / "seed", graph={"enabled": True, "auto_archive": True, "auto_build": True})
    attach_fake_provider(host)
    try:
        historical = host.run_scene_task("seed", "scene1_1.json", inputs, root / "output",
                                         mode="rethink")
        assert historical.task["status"] == "completed"
    finally:
        host.close()
    source = tmp_path / "scene1_2.json"
    source.write_text('{"P":[[0.6,0],[0.4,0.9]],"v":[11,4]}', encoding="utf-8")
    output = run_comparison(root / "knowledge.sqlite3", source, tmp_path / "comparison",
                            provider_factory=QueryOnlyProvider)
    groups = output["groups"]
    assert len(groups) == 3
    assert all(item["status"] == "completed" and item["final_allocation_valid"]
               for item in groups.values())
    assert len({item["P1"] for item in groups.values()}) == 1
    assert groups["B_rethink_with_graph"]["verified_memory_count"] >= 1
    assert groups["B_rethink_with_graph"]["knowledge_usage_level"] == 1
    assert groups["B_rethink_with_graph"]["P2_minus_P1"] == 0
    assert groups["B_rethink_with_graph"]["experiment_count"] == 1
    assert groups["A_rethink_without_graph"]["knowledge_usage_level"] is None
    assert output["causal_knowledge_benefit_proven"] is False
    # A/B/C write only their own copied databases; the seed remains unchanged.
    with sqlite3.connect(root / "knowledge.sqlite3") as db:
        assert db.execute("SELECT COUNT(*) FROM scene_runs").fetchone()[0] == 1


def test_configured_model_path_requires_explicit_contest_credentials(tmp_path, monkeypatch):
    for name in ("RADE_MODEL", "RADE_BASE_URL", "RADE_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    database = tmp_path / "seed.sqlite3"
    sqlite3.connect(database).close()
    scene = tmp_path / "scene1_1.json"
    scene.write_text('{"P":[[1]],"v":[1]}', encoding="utf-8")
    with pytest.raises(ValueError, match="rethink requires RADE_MODEL"):
        run_comparison(database, scene, tmp_path / "output")
