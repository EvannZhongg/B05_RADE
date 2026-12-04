"""Tools for discovering strategies, submitting experiments and reading evaluations."""

from agent_core.tools import JSONValue, Tool, ToolDefinition, ToolExecutionContext

from .scene_tool import SceneToolContext


class StrategyListTool(Tool):
    name = "strategy_list"
    concurrent = True

    def available(self, context: ToolExecutionContext) -> bool:
        return isinstance(context, SceneToolContext) and context.experiments is not None

    def definition(self, context: ToolExecutionContext) -> ToolDefinition:
        return ToolDefinition(
            name=self.name,
            description="List available allocation strategies, configuration IDs, parameter schemas, seeds and time budgets.",
            parameters={"type": "object", "properties": {}, "additionalProperties": False},
        )

    def execute(self, arguments: dict[str, JSONValue], context: ToolExecutionContext) -> JSONValue:
        assert isinstance(context, SceneToolContext) and context.experiments is not None
        if arguments:
            raise ValueError("strategy_list takes no arguments")
        return {"strategies": context.experiments.registry.discover()}


class ExperimentRunTool(Tool):
    name = "experiment_run"

    def available(self, context: ToolExecutionContext) -> bool:
        return (
            isinstance(context, SceneToolContext)
            and context.experiments is not None and context.scene is not None
            and context.deadline is not None
        )

    def definition(self, context: ToolExecutionContext) -> ToolDefinition:
        return ToolDefinition(
            name=self.name,
            description=(
                "Start a background allocation experiment for the active scene using IDs from strategy_list. "
                "Returns an experiment ID and submission status. After the job result arrives, use "
                "experiment_get to read the evaluation. The experiment produces an intermediate result. "
                "If a governed graph observation directly motivated this strategy, pass its source_relation_id "
                "to record an explicit, checked association. For a presented Memory strategy, pass "
                "source_memory_id and source_memory_version instead; omit both otherwise."
            ),
            parameters={
                "type": "object",
                "properties": {"strategy_id": {"type": "string"}, "config_id": {"type": "string"},
                               "source_relation_id": {"type": "string"},
                               "source_memory_id": {"type": "string"},
                               "source_memory_version": {"type": "integer", "minimum": 1}},
                "required": ["strategy_id", "config_id"],
                "additionalProperties": False,
            },
        )

    def execute(self, arguments: dict[str, JSONValue], context: ToolExecutionContext) -> JSONValue:
        assert isinstance(context, SceneToolContext) and context.experiments is not None
        assert context.scene is not None and context.deadline is not None
        if arguments.keys() - {"strategy_id", "config_id", "source_relation_id",
                               "source_memory_id", "source_memory_version"}:
            raise ValueError("experiment_run has unsupported arguments")
        strategy_id, config_id = arguments.get("strategy_id"), arguments.get("config_id")
        if not isinstance(strategy_id, str) or not strategy_id or not isinstance(config_id, str) or not config_id:
            raise ValueError("strategy_id and config_id must be non-empty strings")
        turn_id = context.session.current_turn_id
        if turn_id is None:
            raise ValueError("experiment_run requires an active scene turn")
        relation_id = arguments.get("source_relation_id")
        memory_id = arguments.get("source_memory_id")
        memory_version = arguments.get("source_memory_version")
        if (memory_id is None) != (memory_version is None):
            raise ValueError("Memory identity requires both ID and version")
        if memory_id is not None and (not isinstance(memory_id, str) or not memory_id
                                      or type(memory_version) is not int or memory_version < 1):
            raise ValueError("source Memory identity is invalid")
        if relation_id is not None and memory_id is not None:
            raise ValueError("one experiment may cite only one structured source")
        if relation_id is not None and (not isinstance(relation_id, str) or not relation_id):
            raise ValueError("source_relation_id must be a non-empty string")
        if (relation_id is not None or memory_id is not None) and context.usage_trace is None:
            raise ValueError("knowledge usage trace is unavailable")
        # Validate the association before submitting the experiment; an
        # invalid relation must not create an untracked side effect.
        if relation_id is not None:
            context.usage_trace.validate_relation(relation_id, strategy_id)
        if memory_id is not None:
            context.usage_trace.validate_memory(memory_id, memory_version, strategy_id, config_id)
        result = context.experiments.submit(strategy_id, config_id, context.scene, turn_id, deadline=context.deadline)
        if relation_id is not None:
            record, _ = context.experiments.evidence(result["experiment_id"])
            context.usage_trace.link_experiment(relation_id, strategy_id, record)
        if memory_id is not None:
            record, _ = context.experiments.evidence(result["experiment_id"])
            context.usage_trace.link_memory(memory_id, memory_version, strategy_id, config_id, record)
        return result


class ExperimentGetTool(Tool):
    name = "experiment_get"
    concurrent = True

    def available(self, context: ToolExecutionContext) -> bool:
        return isinstance(context, SceneToolContext) and context.experiments is not None

    def definition(self, context: ToolExecutionContext) -> ToolDefinition:
        return ToolDefinition(
            name=self.name,
            description=(
                "Get an experiment's status, validity, metrics, diagnostic and result reference in this run. "
                "A successful experiment returns a result_ref relative to the run's files directory, usable with read_file. "
                "Pass baseline_experiment_id to also compare expected values for the same scene snapshot."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "experiment_id": {"type": "string"},
                    "baseline_experiment_id": {"type": "string"},
                },
                "required": ["experiment_id"],
                "additionalProperties": False,
            },
        )

    def execute(self, arguments: dict[str, JSONValue], context: ToolExecutionContext) -> JSONValue:
        assert isinstance(context, SceneToolContext) and context.experiments is not None
        if arguments.keys() - {"experiment_id", "baseline_experiment_id"}:
            raise ValueError("experiment_get accepts only experiment_id and baseline_experiment_id")
        experiment_id = arguments.get("experiment_id")
        if not isinstance(experiment_id, str) or not experiment_id:
            raise ValueError("experiment_id must be a non-empty string")
        baseline = arguments.get("baseline_experiment_id")
        if "baseline_experiment_id" in arguments and (not isinstance(baseline, str) or not baseline):
            raise ValueError("baseline_experiment_id must be a non-empty string")
        result = context.experiments.get(experiment_id, baseline)
        if context.usage_trace is not None:
            context.usage_trace.experiment_result(experiment_id, result)
        return result
