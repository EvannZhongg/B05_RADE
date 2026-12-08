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
                "Derive all seeds from the incoming scene; reusable code must not embed allocations from a previous scene. "
                "Authored contract v3: solve(scene, parameters, *, seed, incumbent, deadline, mechanism_enabled), "
                "returning list[int] with one zero-based "
                "task index per original row of scene.P, assigning every processing unit. Each profile declares parameters, seed and "
                "timeout_seconds. The runtime registers an immutable execution version including source and profiles. "
                "scene.P is tuple[tuple[int | float, ...], ...] and scene.v is tuple[int | float, ...]; "
                "use numpy.asarray before .shape. "
                "incumbent is the best validated allocation for this task at submission, copied for every call. "
                "Do not modify any input; return a complete allocation scoring at least as well as incumbent. "
                "deadline is absolute time.monotonic(); if expired return incumbent.copy(). "
                "mechanism_enabled=False must disable only your added mechanism while preserving existing search. "
                "Each authored worker discovers declared NumPy, SciPy optimize/linalg/sparse and public block helper "
                "imports, including inside solve, and initializes them before loading your module or starting "
                "cooperative deadlines. Initialization still consumes the "
                "profile's total timeout; it is measured separately in analysis.preflight_timings and each arm's timings. "
                "Prefer module-level imports for additional dependencies. A 20ms property deadline is checked only "
                "after this supported initialization; expired-deadline calls have a 120ms return allowance. "
                "A cooperative overrun records a warning immediately and validation continues within the hard budget. "
                "Correctness and deadline compliance are separate: illegal output, input mutation or incumbent regression "
                "reject the candidate; a timing warning alone does not. Warnings join the next normal request, without interrupting generation. "
                "Runtime first checks tiny rectangular, P=0/P=1 and single-task cases under a hard process limit; "
                "Failures identify dependency_initialization/source_loading/property_checks/solving, actual and "
                "allowed probe timing, and source frames. kind=solver_entry locates a post-return timing failure; "
                "kind=exception is an exception line. Read the run-relative diagnostic_ref for details. "
                "Then it automatically runs enabled/disabled/old-local-search continuation with identical starting "
                "allocation, seed and per-arm time budget. All three share the profile timeout; use deadline as the limit. "
                "Inspect analysis.properties.deadline_compliant and analysis.ablation.comparable separately from validity. "
                "If any arm exceeds its solve quota, comparable=false and equal-budget deltas are null; observed deltas "
                "remain measurements, not evidence of equal-budget improvement. "
                "The best legal arm is retained, including over-quota arms; selected_arm identifies its origin. "
                "Hard timeout or cancellation stops processes and retains completed verified arms for delivery. "
                "Full arm allocations and completed checks are in evidence_ref. "
                "Public helpers: rade_tasks.algorithms.implementations.hungarian_local_search.improve_allocation "
                "(scene, allocation, *, deadline) and block_cycle.improve_blocks "
                "(scene, allocation, *, seed, deadline, rounds=128, block_size=32). Both return new lists; capture the return. "
                "NumPy and SciPy are installed. scipy.optimize.linear_sum_assignment(weights, maximize=True) "
                "is exact only for the specified linear matching subproblem, not the full nonlinear objective. "
                "Reusing an authored strategy_id updates future experiments; built-in IDs cannot be replaced. "
                "All registrations and execution snapshots are prepared before any Job starts. "
                "Registrations are durable side effects even if a later submission fails. "
                "Omit registrations when reusing existing strategies. Optional parameters override profile "
                "defaults and must satisfy parameter_schema; seed can also be overridden. "
                "Returns batch_id, registrations and per-request experiment_id or rejection. "
                "Cancel one experiment with job_control(job_id), or the whole batch with job_control(action=cancel, group_id=batch_id). "
                "timeout_seconds covers the experiment from submission, including queue and resource wait. "
                "Every experiment also shares the scene deadline. "
                "During scene search, submit at most the available slots (two maximum), after prior jobs complete. "
                "Search allows up to four batches. Low gain in a repeated strategy_id allows one switch to untested "
                "strategy IDs; changing seed, parameters, profile or version stays in the same family. "
                "Runtime waits for Jobs and stops on stagnation, certified gap, batch limit or search deadline; "
                "reasoning and tool preparation share that search budget, with no separate idle cutoff. "
                "No reflection is required for delivery. "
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
            path = ("/".join(map(str, error.absolute_path)) or "$")[:160]
            detail = str(error.validator_value)[:160]
            if error.validator == "additionalProperties" and isinstance(error.instance, dict):
                detail = "unexpected fields: " + ", ".join(sorted(error.instance.keys() - error.schema.get("properties", {}).keys()))[:160]
            raise ValueError(f"Invalid experiment_run at {path}: schema rule {error.validator}. "
                             f"Constraint: {detail}. Use {{experiments: [{{strategy_id, config_id?, "
                             "version?, parameters?, seed?}}], registrations?: [...] }.") from error
        turn_id = context.session.current_turn_id
        if turn_id is None:
            raise ValueError("experiment_run requires an active scene turn")
        if context.search is not None:
            return context.search.submit(
                arguments["experiments"], context.scene, registrations=arguments.get("registrations"),
                baseline_experiment_id=context.baseline_experiment_id,
            )
        return context.experiments.submit_batch(
            arguments["experiments"], context.scene, turn_id, deadline=context.deadline,
            registrations=arguments.get("registrations"),
            baseline_experiment_id=context.baseline_experiment_id,
        )
