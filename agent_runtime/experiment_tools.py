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
                "Submit experiments as one batch; each item requires strategy_id and creates an independent Job. "
                "Omit config_id to use the strategy's named default profile; strategies without a default "
                "require an explicit config_id from the scene prompt. A rejected item does not stop other items. "
                "For existing strategies supply optional parameters/seed. "
                "When reusing knowledge, also supply its exact version; only available versions can execute. "
                "To submit new or edited Python code, put source_path, description, parameter_schema "
                "and profiles with strategy_id in the batch registrations list (one per strategy_id); "
                "function defaults to solve(scene, parameters, *, seed), returning one zero-based "
                "task index per original row of scene.P, assigning every processing unit. Each profile declares parameters, seed and "
                "timeout_seconds. The runtime registers an immutable execution version including source and profiles. "
                "Reusing an authored strategy_id updates future experiments; built-in IDs cannot be replaced. "
                "All registrations and execution snapshots are prepared before any Job starts. "
                "Registrations are durable side effects even if a later submission fails. "
                "Omit registrations when reusing existing strategies. Optional parameters override profile "
                "defaults and must satisfy parameter_schema; seed can also be overridden. "
                "Returns batch_id, registrations and per-request experiment_id or rejection. "
                "Cancel one experiment with job_control(job_id), or the whole batch with job_control(action=cancel, group_id=batch_id). "
                "Every experiment shares the scene deadline, including time waiting for resources. "
                "Job completion automatically delivers validity, "
                "metrics, diagnostics, actual configuration and result_ref, with a bounded comparison to the scene "
                "baseline or optional baseline_experiment_id. No follow-up query is needed; the Agent waits for "
                "pending jobs automatically. Results are intermediate allocations, validated before final export."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "registrations": {"type": "array", "maxItems": 32, "items": REGISTRATION_SCHEMA},
                    "experiments": {
                        "type": "array", "minItems": 1, "maxItems": 32,
                        "items": {
                            "type": "object",
                            "properties": {
                                "strategy_id": {"type": "string", "minLength": 1},
                                "version": {"type": "string", "minLength": 1},
                                "config_id": {"type": "string", "minLength": 1, "default": "default",
                                              "description": "Profile to execute; omitted means the named default profile."},
                                "parameters": {"type": "object", "additionalProperties": True},
                                "seed": {"type": "integer", "minimum": 0},
                                "baseline_experiment_id": {"type": "string", "minLength": 1},
                            },
                            "required": ["strategy_id"],
                            "additionalProperties": False,
                        },
                    },
                },
                "required": ["experiments"],
                "additionalProperties": False,
            },
        )

    def execute(self, arguments: dict[str, JSONValue], context: ToolExecutionContext) -> JSONValue:
        assert isinstance(context, SceneToolContext) and context.experiments is not None
        assert context.scene is not None and context.deadline is not None
        try:
            Draft202012Validator(self.definition(context).parameters).validate(arguments)
        except ValidationError as error:
            raise ValueError(f"{error.message}. Use {{experiments: [{{strategy_id, config_id?, "
                             "version?, parameters?, seed?}}], registrations?: [...] }.") from error
        turn_id = context.session.current_turn_id
        if turn_id is None:
            raise ValueError("experiment_run requires an active scene turn")
        return context.experiments.submit_batch(
            arguments["experiments"], context.scene, turn_id, deadline=context.deadline,
            registrations=arguments.get("registrations"),
            baseline_experiment_id=context.baseline_experiment_id,
        )
