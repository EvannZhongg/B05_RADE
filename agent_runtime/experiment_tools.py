"""Submit algorithm experiments and deliver evaluated results."""

from jsonschema import Draft202012Validator, ValidationError

from agent_core.tools import JSONValue, Tool, ToolDefinition, ToolExecutionContext

from .scene_tool import SceneToolContext
from .strategies import REGISTRATION_SCHEMA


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
                "Submit an allocation experiment using the strategies supplied in the scene prompt. "
                "To submit new or edited Python code, also supply source_path, description, parameter_schema "
                "and profiles; function defaults to solve(scene, parameters, *, seed), returning one zero-based "
                "task index or None per original row of scene.P. Each profile declares parameters, seed and "
                "timeout_seconds. The runtime registers a SHA-256 source snapshot before submitting the job. "
                "Reusing an authored strategy_id updates future experiments; built-in IDs cannot be replaced. "
                "Without source_path, use an existing registered strategy. Optional parameters override profile "
                "defaults and must satisfy parameter_schema; seed can also be overridden. "
                "Returns the experiment ID and any registration. Job completion automatically delivers validity, "
                "metrics, diagnostics, actual configuration and result_ref, with a bounded comparison to the scene "
                "baseline or optional baseline_experiment_id. No follow-up query is needed; the Agent waits for "
                "pending jobs automatically. Results are intermediate allocations, validated before final export."
            ),
            parameters={
                "type": "object",
                "properties": {
                    **REGISTRATION_SCHEMA["properties"],
                    "config_id": {"type": "string", "minLength": 1},
                    "parameters": {"type": "object", "additionalProperties": True},
                    "seed": {"type": "integer", "minimum": 0},
                    "baseline_experiment_id": {"type": "string", "minLength": 1},
                },
                "required": ["strategy_id", "config_id"],
                "additionalProperties": False,
            },
        )

    def execute(self, arguments: dict[str, JSONValue], context: ToolExecutionContext) -> JSONValue:
        assert isinstance(context, SceneToolContext) and context.experiments is not None
        assert context.scene is not None and context.deadline is not None
        try:
            Draft202012Validator(self.definition(context).parameters).validate(arguments)
        except ValidationError as error:
            raise ValueError(error.message) from error
        strategy_id, config_id = arguments["strategy_id"], arguments["config_id"]
        registration = {key: value for key, value in arguments.items() if key in REGISTRATION_SCHEMA["properties"]}
        if "source_path" not in arguments and registration.keys() - {"strategy_id"}:
            raise ValueError("Registration fields require source_path")
        turn_id = context.session.current_turn_id
        if turn_id is None:
            raise ValueError("experiment_run requires an active scene turn")
        return context.experiments.submit(
            strategy_id, config_id, context.scene, turn_id, deadline=context.deadline,
            parameters=arguments.get("parameters"), seed=arguments.get("seed"),
            registration=registration if "source_path" in arguments else None,
            baseline_experiment_id=arguments.get("baseline_experiment_id", context.baseline_experiment_id),
        )
