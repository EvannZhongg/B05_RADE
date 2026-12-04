"""The existing tool returns original knowledge plus bounded Memory candidates."""

from hashlib import sha256
from types import SimpleNamespace

from agent_runtime.knowledge_tools import KnowledgeQueryTool
from agent_runtime.scene_input import SceneInput
from agent_runtime.scene_tool import SceneToolContext
from rade_tasks.scene import SceneState
from test_7a2_evidence_merge import two_memories
from test_7a1_reflection_derived import complete_archive
from test_graph_evidence import SCENE, archive


def test_tool_preserves_knowledge_and_adds_memory(two_memories):
    database, first_id, second_id = two_memories
    state = SceneState(SCENE)
    scene = SceneInput(SCENE, state, sha256(SCENE.encode()).hexdigest(), "scene.json", "run-c")
    original = [{"knowledge_id": "existing-structured"}]
    knowledge = SimpleNamespace(_database=database, query=lambda current, limit: original)
    context = SceneToolContext(workspace=None, session=None, scene=scene, knowledge=knowledge)
    result = KnowledgeQueryTool().execute({"limit": 5, "text_query": "strategy-a"}, context)
    assert result["knowledge"] is original
    assert {item["memory_id"] for item in result["experiences"]} == {first_id, second_id}
    assert result["retrieval"]["fts5_available"] is True
    assert result["graph_knowledge"] == []


def test_graph_query_runs_once_and_failure_keeps_structured(two_memories):
    database, first_id, _ = two_memories
    state = SceneState(SCENE)
    scene = SceneInput(SCENE, state, sha256(SCENE.encode()).hexdigest(), "scene.json", "run-c")
    knowledge = SimpleNamespace(_database=database, query=lambda current, limit: [{"knowledge_id": "k"}])
    class Graph:
        calls = 0
        def query_related_knowledge(self, scene, *, limit):
            self.calls += 1
            return {"knowledge": [{"memory_id": first_id, "relation_id": "r",
                                    "relation_type": "PRODUCED", "relation_status": "observed",
                                    "governance_disposition": "not_flagged", "evidence_refs": []}]}
    graph = Graph()
    context = SceneToolContext(workspace=None, session=None, scene=scene, knowledge=knowledge, graph=graph)
    result = KnowledgeQueryTool().execute({}, context)
    assert graph.calls == 1
    assert result["knowledge"] == [{"knowledge_id": "k"}]
    assert "graph" in result["retrieval"]["sources"]
    assert any(item["memory_id"] == first_id and item.get("graph_relations") for item in result["experiences"])

    class Broken:
        def query_related_knowledge(self, scene, *, limit):
            raise OSError("unavailable")
    broken = SceneToolContext(workspace=None, session=None, scene=scene, knowledge=knowledge, graph=Broken())
    fallback = KnowledgeQueryTool().execute({}, broken)
    assert fallback["knowledge"] == [{"knowledge_id": "k"}]
    assert "trusted_graph_unavailable" in fallback["retrieval"]["warnings"]
