"""Tools for discovering strategies, submitting experiments and reading evaluations."""

from agent_core.tools import JSONValue, Tool, ToolDefinition, ToolExecutionContext

from .scene_tool import SceneToolContext
from .strategies import REGISTRATION_SCHEMA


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
        return {"strategies": context.experiments.strategies.discover()}


class StrategyRegisterTool(Tool):
    name = "strategy_register"

    def available(self, context: ToolExecutionContext) -> bool:
        return isinstance(context, SceneToolContext) and context.experiments is not None

    def definition(self, context: ToolExecutionContext) -> ToolDefinition:
        return ToolDefinition(
            name=self.name,
            description=(
                "Register a Python solver written with write_file or shell in this run's files directory. "
                "source_path is relative to that directory. The standalone file must define "
                "solve(scene, parameters, *, seed) (or the named function), returning one zero-based task "
                "index or None per original row of scene.P; scene.v contains task values. "
                "Declare parameter_schema as JSON Schema and profiles keyed by config_id, each containing "
                "parameters, seed and timeout_seconds. Registration snapshots the code, assigns its SHA-256 "
                "as version, and persists only in this run. Use experiment_run to execute and tune parameters. "
                "After editing code, register the same strategy_id again to replace its current definition; "
                "already submitted experiments retain their snapshots. Built-in IDs cannot be replaced."
            ),
            parameters=REGISTRATION_SCHEMA,
        )

    def execute(self, arguments: dict[str, JSONValue], context: ToolExecutionContext) -> JSONValue:
        assert isinstance(context, SceneToolContext) and context.experiments is not None
        return context.experiments.strategies.register(arguments)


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
                "Optionally override profile parameters and seed to test an adjustment. "
                "Parameters merge over profile defaults and must satisfy the strategy's parameter_schema. "
                "Returns an experiment ID and submission status. After the job result arrives, use "
                "experiment_get to read the evaluation. The experiment produces an intermediate result."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "strategy_id": {"type": "string"}, "config_id": {"type": "string"},
                    "parameters": {"type": "object", "additionalProperties": True},
                    "seed": {"type": "integer", "minimum": 0},
                },
                "required": ["strategy_id", "config_id"],
                "additionalProperties": False,
            },
        )

    def execute(self, arguments: dict[str, JSONValue], context: ToolExecutionContext) -> JSONValue:
        assert isinstance(context, SceneToolContext) and context.experiments is not None
        assert context.scene is not None and context.deadline is not None
        if arguments.keys() - {"strategy_id", "config_id", "parameters", "seed"}:
            raise ValueError("experiment_run accepts only strategy_id, config_id, parameters and seed")
        strategy_id, config_id = arguments.get("strategy_id"), arguments.get("config_id")
        if not isinstance(strategy_id, str) or not strategy_id or not isinstance(config_id, str) or not config_id:
            raise ValueError("strategy_id and config_id must be non-empty strings")
        if "parameters" in arguments and not isinstance(arguments["parameters"], dict):
            raise ValueError("parameters must be an object")
        if "seed" in arguments and (type(arguments["seed"]) is not int or arguments["seed"] < 0):
            raise ValueError("seed must be a non-negative integer")
        turn_id = context.session.current_turn_id
        if turn_id is None:
            raise ValueError("experiment_run requires an active scene turn")
        return context.experiments.submit(
            strategy_id, config_id, context.scene, turn_id, deadline=context.deadline,
            parameters=arguments.get("parameters"), seed=arguments.get("seed"),
        )


class ExperimentGetTool(Tool):
    name = "experiment_get"
    concurrent = True

    def available(self, context: ToolExecutionContext) -> bool:
        return isinstance(context, SceneToolContext) and context.experiments is not None

    def definition(self, context: ToolExecutionContext) -> ToolDefinition:
        return ToolDefinition(
            name=self.name,
            description=(
                "Get status, actual parameters/seed, validity, coverage, idle-worker count, five weakest "
                "positive-value tasks, structured validation errors or timeout cause, and result reference. "
                "A successful experiment returns a result_ref relative to the run's files directory, usable with read_file. "
                "Pass baseline_experiment_id to compare total and per-task expected values for the same scene. "
                "Low contribution is not proof of a bad allocation; inspect task value, success and candidate counts."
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
        return context.experiments.get(experiment_id, baseline)
