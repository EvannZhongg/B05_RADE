"""Bind the scene knowledge service to the active Agent turn."""

import sqlite3
from typing import cast

from agent_core.tools import JSONValue, Tool, ToolDefinition, ToolExecutionContext
from rade_memory.retriever import MemoryRetriever
from rade_memory.failure_experience import FailureExperienceService
from rade_tasks.knowledge import EXPECTED_VALUE_EFFECTS, ReflectionProposal, ReflectionSource

from .scene_tool import SceneToolContext


class _KnowledgeTool(Tool):
    def available(self, context: ToolExecutionContext) -> bool:
        return (
            isinstance(context, SceneToolContext)
            and context.knowledge is not None and context.scene is not None and context.experiments is not None
        )


class KnowledgeQueryTool(_KnowledgeTool):
    name = "knowledge_query"
    concurrent = True

    def available(self, context: ToolExecutionContext) -> bool:
        return (super().available(context) and isinstance(context, SceneToolContext)
                and context.knowledge_query_enabled)

    def definition(self, context: ToolExecutionContext) -> ToolDefinition:
        return ToolDefinition(
            name=self.name,
            description=(
                "Find verified strategy profile comparisons for scenes in the same worker capacity and "
                "candidate density categories. Same-scale evidence ranks first. Comparisons from the other "
                "task scale are candidates for testing on the current scene. Observations describe the "
                "effect of the alternative relative to the reference. Candidate Memory "
                "and governed graph observations are included when available; transfer still requires local testing. "
                "Observed failure facts may appear as candidates without verified causes or remedies."
            ),
            parameters={
                "type": "object",
                "properties": {"limit": {"type": "integer", "minimum": 1, "maximum": 20},
                               "text_query": {"type": "string", "maxLength": 200}},
                "additionalProperties": False,
            },
        )

    def execute(self, arguments: dict[str, JSONValue], context: ToolExecutionContext) -> JSONValue:
        assert isinstance(context, SceneToolContext) and context.knowledge is not None and context.scene is not None
        if not context.knowledge_query_enabled:
            raise RuntimeError("long-term-memory query is disabled")
        if arguments.keys() - {"limit", "text_query"}:
            raise ValueError("knowledge_query accepts only limit and text_query")
        limit = cast(int, arguments.get("limit", 5))
        warnings = []
        try:
            structured = context.knowledge.query(context.scene.state, limit=limit)
        except (OSError, sqlite3.Error):
            structured = []
            warnings.append("structured_knowledge_unavailable")
        database = context.knowledge._database
        result = MemoryRetriever(database).query(
            context.scene.state, text_query=cast(str | None, arguments.get("text_query")),
            limit=min(limit, 5))
        try:
            failure_experiences = FailureExperienceService(database).query(limit=min(limit, 5))
        except (OSError, RuntimeError, ValueError, sqlite3.Error):
            failure_experiences = ()
            warnings.append("failure_experience_unavailable")
        if context.usage_trace is not None:
            context.usage_trace.present_memories(result["experiences"])
        graph_result = {"knowledge": []}
        if context.graph is not None:
            try:
                graph_result = context.graph.query_related_knowledge(context.scene, limit=min(limit, 5))
                if context.usage_trace is not None:
                    context.usage_trace.retrieved(graph_result, presented=True)
            except (OSError, RuntimeError, ValueError, sqlite3.Error):
                warnings.append("trusted_graph_unavailable")
        graph_by_memory = {}
        for item in graph_result.get("knowledge", []):
            if isinstance(item, dict) and isinstance(item.get("memory_id"), str):
                graph_by_memory.setdefault(item["memory_id"], []).append(item)
        for item in result["experiences"]:
            relations = graph_by_memory.get(item["memory_id"], [])
            if relations:
                item["graph_relations"] = [
                    {"relation_id": relation.get("relation_id"),
                     "relation_type": relation.get("relation_type"),
                     "relation_status": relation.get("relation_status"),
                     "governance_disposition": relation.get("governance_disposition"),
                     "source_memory_id": relation.get("memory_id"),
                     "source_memory_version": relation.get("memory_version"),
                     "evidence_refs": relation.get("evidence_refs")}
                    for relation in relations[:3]]
        if result.get("warning"):
            warnings.append(result["warning"])
        if graph_result.get("warning"):
            warnings.append(graph_result["warning"])
        return {"knowledge": structured, "experiences": result["experiences"],
                "failure_experiences": list(failure_experiences),
                "retrieval": {"sources": result["sources"] + (["graph"] if graph_by_memory else [])
                              + (["failure_fact"] if failure_experiences else []),
                              "fts5_available": result["fts5_available"],
                              "limited": result["limited"] or bool(graph_result.get("limited")),
                              "warnings": warnings},
                "graph_knowledge": graph_result.get("knowledge", [])}


class GraphKnowledgeQueryTool(Tool):
    name = "graph_knowledge_query"
    concurrent = True

    def available(self, context: ToolExecutionContext) -> bool:
        return (isinstance(context, SceneToolContext) and context.scene is not None
                and context.graph is not None)

    def definition(self, context: ToolExecutionContext) -> ToolDefinition:
        return ToolDefinition(
            name=self.name,
            description=("Find bounded observed graph relations from other scenes. "
                         "Similarity ranks candidates; every returned relation has passed "
                         "the governed graph query. These observations are hypotheses "
                         "for experiments here, not general causal rules."),
            parameters={"type": "object", "properties": {
                "limit": {"type": "integer", "minimum": 1, "maximum": 10}},
                "additionalProperties": False},
        )

    def execute(self, arguments: dict[str, JSONValue], context: ToolExecutionContext) -> JSONValue:
        assert isinstance(context, SceneToolContext) and context.scene is not None
        assert context.graph is not None
        if arguments.keys() - {"limit"}:
            raise ValueError("graph_knowledge_query accepts only limit")
        limit = arguments.get("limit", 5)
        if type(limit) is not int or not 1 <= limit <= 10:
            raise ValueError("limit must be between 1 and 10")
        try:
            result = context.graph.query_related_knowledge(context.scene, limit=limit)
            if context.usage_trace is not None:
                context.usage_trace.retrieved(result, presented=True)
            return result
        except (OSError, RuntimeError, ValueError, sqlite3.Error):
            return {"knowledge": [], "candidate_count": 0, "limited": False,
                    "warning": "trusted_graph_unavailable"}


class ReflectionProposeTool(_KnowledgeTool):
    name = "reflection_propose"

    def definition(self, context: ToolExecutionContext) -> ToolDefinition:
        return ToolDefinition(
            name=self.name,
            description=(
                "Submit a hypothesis and conclusion after comparing completed experiments from this scene task. "
                "Provide two distinct strategy profiles and the measured effect on expected value of "
                "experiment_id relative to reference_experiment_id. The Runtime verifies the allocations and scores."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "hypothesis": {"type": "string", "minLength": 1, "maxLength": 2000},
                    "conclusion": {"type": "string", "minLength": 1, "maxLength": 2000},
                    "reference_experiment_id": {"type": "string", "minLength": 1, "maxLength": 128},
                    "experiment_id": {"type": "string", "minLength": 1, "maxLength": 128},
                    "expected_value_effect": {"type": "string", "enum": list(EXPECTED_VALUE_EFFECTS)},
                },
                "required": [
                    "hypothesis", "conclusion", "reference_experiment_id", "experiment_id", "expected_value_effect",
                ],
                "additionalProperties": False,
            },
        )

    def execute(self, arguments: dict[str, JSONValue], context: ToolExecutionContext) -> JSONValue:
        assert isinstance(context, SceneToolContext) and context.knowledge is not None
        assert context.scene is not None and context.experiments is not None
        task_id = context.session.current_turn_id
        if task_id is None:
            raise ValueError("reflection_propose requires an active scene turn")
        scene = context.scene
        source = ReflectionSource(context.session.session_id, task_id, scene.filename, scene.digest, scene.source_path)
        return context.knowledge.propose(
            ReflectionProposal(**arguments), source, scene.state, context.experiments.evidence,
        )


class KnowledgeExplainTool(_KnowledgeTool):
    name = "knowledge_explain"
    concurrent = True

    def definition(self, context: ToolExecutionContext) -> ToolDefinition:
        return ToolDefinition(
            name=self.name,
            description="Inspect a knowledge revision or reflection, its validation status and source experiments.",
            parameters={
                "type": "object",
                "properties": {
                    "id": {"type": "string", "minLength": 1},
                    "version": {"type": "integer", "minimum": 1},
                },
                "required": ["id"],
                "additionalProperties": False,
            },
        )

    def execute(self, arguments: dict[str, JSONValue], context: ToolExecutionContext) -> JSONValue:
        assert isinstance(context, SceneToolContext) and context.knowledge is not None
        if arguments.keys() - {"id", "version"}:
            raise ValueError("knowledge_explain accepts only id and version")
        identifier, version = arguments.get("id"), arguments.get("version")
        if not isinstance(identifier, str) or not identifier.strip():
            raise ValueError("id must be a non-empty string")
        if "version" in arguments and (type(version) is not int or version < 1):
            raise ValueError("version must be a positive integer")
        return context.knowledge.explain(identifier.strip(), version=version)
