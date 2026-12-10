"""Bind the scene knowledge service to the active Agent turn."""

from typing import cast

from agent_core.tools import JSONValue, Tool, ToolDefinition, ToolExecutionContext
from rade_tasks.knowledge import EXPECTED_VALUE_EFFECTS, ReflectionProposal, ReflectionSource, profile_validation

from .scene_tool import SceneToolContext


class _KnowledgeTool(Tool):
    def resolve_profiles(self, value, context: SceneToolContext):
        if isinstance(value, list):
            return [self.resolve_profiles(item, context) for item in value]
        if isinstance(value, dict):
            if {"strategy_id", "config_id", "version", "parameters", "seed"} <= value.keys():
                profile = context.experiments.strategies.availability(value)
                observations = context.knowledge.strategy_observations(value)
                observations.extend({"details": job.details, "result_summary": job.result_summary or {}}
                                    for job in context.session.jobs.values() if job.kind == "experiment")
                profile["validation"] = profile_validation(value, observations, context.scene.digest)
                return profile
            return {key: self.resolve_profiles(item, context) for key, item in value.items()}
        return value

    def available(self, context: ToolExecutionContext) -> bool:
        return (
            isinstance(context, SceneToolContext)
            and context.knowledge is not None and context.scene is not None and context.experiments is not None
        )


class KnowledgeQueryTool(_KnowledgeTool):
    name = "knowledge_query"
    concurrent = True

    def definition(self, context: ToolExecutionContext) -> ToolDefinition:
        return ToolDefinition(
            name=self.name,
            description=(
                "Search verified strategy comparisons and evidence-linked candidate experience for scenes in the same worker capacity and "
                "candidate density categories. Same-scale evidence ranks first. Comparisons from the other "
                "task scale are candidates for testing on the current scene. Observations describe the "
                "effect of the alternative relative to the reference. Reuse the returned configuration's "
                "parameters and seed along with strategy_id, config_id and exact version when testing it. "
                "available only confirms the code and configuration can be loaded; it does not validate scene compatibility. "
                "Inspect validation.current_scene and validated_shapes/failed_shapes. Untested scene shapes require testing; "
                "version_failed_shapes also reports failures of this code version under other configurations. "
                "do not repeat a failed configuration without editing it. No cross-scene generalization is guaranteed. "
                "Memories are unvalidated hypotheses, including failure lessons; test them with current-scene experiments. "
                "The optional query ranks candidate text by matching terms (any term can match), including scene categories. "
                "In measured_outcomes, expected_value is the score of selected_arm. "
                "ablation.mechanism_delta is enabled minus disabled; versus_continuation_delta is enabled minus continuation. "
                "Equal-budget deltas are available when comparable=true. "
                "Use recipe's strategy_id, config_id, version, parameters and seed with experiment_run. "
                "Results include at most two measured outcomes per memory; use knowledge_explain for full text and remaining measurements."
            ),
            parameters={
                "type": "object",
                "properties": {"limit": {"type": "integer", "minimum": 1, "maximum": 20},
                               "query": {"type": "string", "maxLength": 500}},
                "additionalProperties": False,
            },
        )

    def execute(self, arguments: dict[str, JSONValue], context: ToolExecutionContext) -> JSONValue:
        assert isinstance(context, SceneToolContext) and context.knowledge is not None and context.scene is not None
        if arguments.keys() - {"limit", "query"}:
            raise ValueError("knowledge_query accepts only limit and query")
        limit = cast(int, arguments.get("limit", 5))
        return self.resolve_profiles(context.knowledge.search(context.scene.state, query=arguments.get("query", ""), limit=limit), context)


class ReflectionProposeTool(_KnowledgeTool):
    name = "reflection_propose"

    def definition(self, context: ToolExecutionContext) -> ToolDefinition:
        return ToolDefinition(
            name=self.name,
            description=(
                "Submit a hypothesis and conclusion after comparing completed experiments from this scene task. "
                "verified applies only to numerical comparisons; explanation_status remains untested. "
                "Inspect automatic analysis.ablation before attributing gains to a new mechanism. "
                "Compare two effective configurations differing in strategy/config IDs, parameters or seed, "
                "and provide the measured effect on expected value of "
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
            description="Inspect a knowledge revision, reflection or candidate memory, its status and source evidence IDs.",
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
        return self.resolve_profiles(context.knowledge.explain(identifier.strip(), version=version), context)
