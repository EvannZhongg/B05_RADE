"""Inspect and cancel background work belonging to the parent Session."""

from ..base import JSONValue, Tool, ToolDefinition
from ..context import ToolExecutionContext
from ...turn_control import TurnControl


class JobControlTool(Tool):
    name = "job_control"

    def available(self, context: ToolExecutionContext) -> bool:
        return context.jobs is not None

    def definition(self, context: ToolExecutionContext) -> ToolDefinition:
        return ToolDefinition(
            name=self.name,
            description=(
                "Manage background jobs in this session. Supply job_id for one job, "
                "or group_id with cancel to cancel every job in an experiment batch. "
                "Active job IDs and statuses are provided automatically in the "
                "[Active Jobs] context. get waits for an active job to reach a terminal state "
                "without additional model calls, then returns its snapshot. New user steering interrupts the wait. "
                "cancel requests cancellation "
                "and returns the current snapshot (running work may still be stopping). "
                "Snapshots include original details, elapsed_seconds excluding queue "
                "time, bounded progress, error and result_summary, never full output "
                "or the subagent's final report. completed means execution returned, "
                "not that a shell command succeeded: check result_summary.exit_code "
                "and timed_out. Recovered interrupted jobs cannot be cancelled; "
                "their elapsed_seconds is null when the actual duration is unknown. "
                "Full results are delivered automatically; do not poll for reports."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["get", "cancel"]},
                    "job_id": {
                        "type": "string",
                        "description": "The job to inspect or cancel.",
                    },
                    "group_id": {"type": "string", "minLength": 1},
                },
                "required": ["action"],
                "oneOf": [
                    {"required": ["job_id"], "not": {"required": ["group_id"]}},
                    {"required": ["group_id"], "not": {"required": ["job_id"]},
                     "properties": {"action": {"const": "cancel"}}},
                ],
                "additionalProperties": False,
            },
        )

    def execute(
        self, arguments: dict[str, JSONValue], context: ToolExecutionContext,
    ) -> JSONValue:
        jobs = context.jobs
        if jobs is None:
            raise RuntimeError("job manager is unavailable")
        if not set(arguments) <= {"action", "job_id", "group_id"}:
            raise ValueError("job_control accepts only action, job_id or group_id")
        action = arguments.get("action")
        if action not in ("get", "cancel"):
            raise ValueError("job_control action must be get or cancel")
        if "group_id" in arguments:
            group_id = arguments["group_id"]
            if action != "cancel" or "job_id" in arguments or not isinstance(group_id, str) or not group_id.strip():
                raise ValueError("group cancellation requires only action=cancel and a non-empty group_id")
            return {"group_id": group_id, "jobs": [job.to_dict() for job in jobs.cancel_group(group_id)]}
        job_id = arguments.get("job_id")
        if not isinstance(job_id, str) or not job_id.strip():
            raise ValueError("job_control get/cancel requires a non-empty 'job_id'")
        snapshot = jobs.get(job_id) if action == "get" else jobs.cancel(job_id)
        if action == "get":
            while snapshot.status in {"submitted", "running"}:
                if context.cancellation is not None:
                    context.cancellation.raise_if_cancelled()
                    if isinstance(context.cancellation, TurnControl) and context.cancellation.has_pending_steering:
                        return {"job": snapshot.to_dict(), "wait_interrupted_by": "steering"}
                snapshot = jobs.wait_for_job(job_id)
        return {"job": snapshot.to_dict()}
