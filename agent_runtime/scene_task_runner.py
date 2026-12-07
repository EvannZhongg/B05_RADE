"""Run one reflective scene task through the shared execution plane."""

import json
from copy import deepcopy
from collections import deque
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from time import monotonic
from typing import Callable
from uuid import uuid4

from agent_core import AgentCancelled, JobManager, Session, TokenUsage, ToolResultEvent, TurnControl, Workspace, runtime_error_info
from agent_core.atomic import atomic_write_bytes
from agent_core.hooks import HookRejectedError
from rade_tasks.algorithms.builtin import BUILTIN_STRATEGIES
from rade_tasks.knowledge import KnowledgeService
from rade_tasks.memory.migrations import initialize_database
from rade_tasks.memory.summaries import summarize_measured_run
from rade_tasks.results import select_result

from .callbacks import RuntimeCallbacks
from .config import load_scene_task_config
from .execution_plane import ExecutionPlane
from .experiments import ExperimentRunner
from .memory_collector import collect_scene_run
from .scene_input import DEFAULT_SCENE_MODE, prepare_scene_input, validate_scene_mode
from .scene_search import SceneSearch


def latest_scene_task(session: Session, *, recover: bool = False) -> dict[str, object] | None:
    for event in reversed(session.journal):
        if event.event_type == "application_scene_task":
            task = dict(event.payload)
            if recover and task["status"] == "running":
                task.update(status="interrupted", error=asdict(runtime_error_info(
                    RuntimeError("The scene task was interrupted before it finished"),
                )))
            return task
    return None


@dataclass(frozen=True)
class SceneTaskOutcome:
    task: dict[str, object]
    usage: TokenUsage | None = None
    startup_failed: bool = False
    runtime_warnings: tuple[str, ...] = ()


class SceneTaskRunner:
    def __init__(self, callbacks: RuntimeCallbacks, knowledge: KnowledgeService, config_path: Path) -> None:
        self.callbacks = callbacks
        self._knowledge = knowledge
        self._config_path = config_path
        self._memory_database = config_path.parent / "knowledge.sqlite3"
        self.turn_id: str | None = None
        self.task_id: str | None = None
        self.control: TurnControl | None = None
        self._reflection_control: TurnControl | None = None
        self._lock = Lock()
        self._queued: dict[str, object] = {}
        self._pending_steers: dict[str, deque[tuple[str, str]]] = {}
        self._pending_cancels: set[str] = set()
        self._shutdown = False

    def enqueue(self, turn_id: str, mode: object = DEFAULT_SCENE_MODE) -> None:
        with self._lock:
            self._queued[turn_id] = mode

    def steer(self, turn_id: str, steer_id: str, text: str) -> bool:
        with self._lock:
            if self.control is not None and turn_id == self.turn_id:
                return (
                    not self.control.cancelled and self._reflection_control is not None
                    and self._reflection_control.steer(steer_id, text)
                )
            if self._queued.get(turn_id) == "rethink" and not self._shutdown:
                self._pending_steers.setdefault(turn_id, deque()).append((steer_id, text))
                return True
            return False

    def cancel(self, turn_id: str) -> bool:
        with self._lock:
            if self.control is not None and turn_id == self.turn_id:
                return self.control.cancel()
            if turn_id in self._queued:
                self._pending_cancels.add(turn_id)
            return False

    def shutdown(self) -> bool:
        with self._lock:
            self._shutdown = True
            return self.control.cancel() if self.control is not None else False

    def run(
        self,
        turn_id: str,
        filename: object,
        input_directory: Path,
        output_directory: Path,
        session: Session,
        files: Workspace,
        ensure_plane: Callable[[TurnControl], ExecutionPlane],
        *,
        mode: object = DEFAULT_SCENE_MODE,
    ) -> SceneTaskOutcome:
        started_at = monotonic()
        deadline: float | None = None
        budget_exhausted = False
        reflection_deadline: float | None = None
        policy_stop: str | None = None

        def deadline_reached() -> bool:
            nonlocal budget_exhausted
            if deadline is not None and monotonic() >= deadline:
                budget_exhausted = True
            return budget_exhausted

        control = TurnControl()
        execution_control = TurnControl(lambda: control.cancelled or deadline_reached())
        reflection_control = TurnControl(
            lambda: execution_control.cancelled or policy_stop is not None
            or (reflection_deadline is not None and monotonic() >= reflection_deadline),
        ) if mode == "rethink" else None
        task_id = uuid4().hex
        with self._lock:
            if self.turn_id is not None:
                raise RuntimeError("a scene task is already running")
            self.turn_id = turn_id
            self.task_id = task_id
            self.control = control
            self._reflection_control = reflection_control
            self._queued.pop(turn_id, None)
            steers = self._pending_steers.pop(turn_id, ())
            if reflection_control is not None:
                for steer_id, steer_text in steers:
                    reflection_control.steer(steer_id, steer_text)
            if turn_id in self._pending_cancels or self._shutdown:
                control.cancel()
            self._pending_cancels.discard(turn_id)
        task: dict[str, object] = {
            "task_id": task_id,
            "filename": filename if isinstance(filename, str) else "",
            "mode": mode if mode in ("rethink", "norethink") else DEFAULT_SCENE_MODE,
            "status": "running",
        }
        plane = None
        jobs = None
        baseline_jobs = None
        scene = None
        assembling = False
        startup_failed = False
        usage = None
        experiments = None
        baseline_id = None
        warnings: list[str] = []
        timeout_error = None
        reflection_started = False
        task["reflection"] = {"status": "skipped", "error": None, "stop_reason": None}
        try:
            try:
                session.record_application_event("scene_task", deepcopy(task))
                execution_control.raise_if_cancelled()
                config = load_scene_task_config(self._config_path)
                deadline = started_at + config.budget_seconds
                execution_control.raise_if_cancelled()
                mode = validate_scene_mode(mode)
                if not isinstance(filename, str):
                    raise ValueError("scene_task_start requires a scene filename")
                scene = prepare_scene_input(input_directory, filename, files)
                task["scene_digest"] = scene.digest
                prompt = json.loads(scene.text)
                prompt["mode"] = mode
                baseline_jobs = jobs = JobManager(session)
                jobs.set_update_callback(self.callbacks.on_job_update)
                experiments = ExperimentRunner(BUILTIN_STRATEGIES, jobs, files,
                                               strategy_directory=self._config_path.parent / "strategies")
                if mode == "norethink":
                    session.add_item("user", json.dumps(prompt, ensure_ascii=False, indent=2),
                                     timestamp_utc=datetime.now(timezone.utc))
                self.callbacks.on_phase("running", ())
                execution_control.raise_if_cancelled()
                submission = experiments.submit(
                    config.baseline_strategy_id, config.baseline_config_id, scene, task_id, deadline=deadline,
                )
                baseline_id = submission["experiment_id"]
                assert isinstance(baseline_id, str)
                while jobs.get(baseline_id).status in {"submitted", "running"}:
                    execution_control.raise_if_cancelled()
                    jobs.wait_for_update(task_id)
                jobs.drain_updates(task_id)
                execution_control.raise_if_cancelled()
                baseline = experiments.get(baseline_id)
                baseline_reason = baseline["diagnostic"]["message"] if baseline["diagnostic"] else baseline["status"]
                if baseline["status"] == "timed_out":
                    raise TimeoutError(str(baseline_reason))
                baseline_metrics = baseline["metrics"]
                if not baseline["valid"] or not isinstance(baseline_metrics, dict):
                    raise ValueError(f"Baseline solver failed: {baseline_reason}")
                if mode == "rethink":
                    # Baseline artifacts and Job records survive model assembly failures.
                    baseline_jobs.close()
                    reflection_started = True
                    task["reflection"]["status"] = "running"
                    assembling = True
                    plane = ensure_plane(execution_control)
                    assembling = False
                    execution_control.raise_if_cancelled()
                    assert plane.jobs is not None
                    assert plane.tool_context is not None and plane.agent is not None
                    assert reflection_control is not None
                    jobs = plane.jobs
                    experiments = plane.tool_context.experiments
                    assert experiments is not None
                    self.callbacks.on_phase("running", plane.runtime_warnings)
                    plane.runtime_warnings = ()
                    # Establish a cheap improved allocation before exposing the scene to the model.
                    reserve = min(5.0, config.budget_seconds * 0.1)
                    now = monotonic()
                    reflection_deadline = min(deadline - reserve, now + max(120.0, 0.45 * (deadline - now)))
                    if baseline["strategy_id"] == "hungarian_local_search" and baseline["config_id"] == "fast":
                        fast = baseline_id
                    else:
                        fast = experiments.submit(
                            "hungarian_local_search", "fast", scene, task_id, deadline=reflection_deadline,
                            baseline_experiment_id=baseline_id,
                        )["experiment_id"]
                    while jobs.get(fast).status in {"submitted", "running"}:
                        execution_control.raise_if_cancelled()
                        jobs.wait_for_update(task_id)
                    jobs.drain_updates(task_id)
                    search = SceneSearch(experiments, session, task_id, reflection_deadline, sum(scene.state.snapshot.v))
                    prompt.update(
                        baseline=baseline,
                        initial_fast=experiments.get(fast),
                        search=search.progress(),
                        strategies=experiments.strategies.discover(),
                        objective=(
                            "Use knowledge_query to search verified comparisons and candidate experience. "
                            "Candidate memories require current-scene experiments; never treat their confidence as a score. "
                            "The runtime has already tested hungarian_local_search/fast. Start from its feedback; "
                            "do not repeat it or read the full matrix before forming a specific hypothesis. "
                            "Use at most four additional experiment batches, each limited to available slots. "
                            "Prefer one justified thorough or seeded candidate over duplicate matching algorithms. "
                            "Low gain in a repeated strategy_id indicates a stalled family, not a global optimum. "
                            "If family_switch_required is true, test one untried strategy_id, using algorithm_write/edit "
                            "and registration for a justified different neighborhood when needed, or finish. "
                            "Changing only seed, parameters, profile or version does not change the strategy family. "
                            "After that switch, low gain in a repeated family stops further experiments; "
                            "record one evidence-supported reflection and finish with brief prose. "
                            "The latest Scene Search context refreshes before every model call; tools recheck budget at submission. "
                            "Job completion automatically supplies evaluated "
                            "metrics, diagnostics and a bounded comparison to the baseline. Inspect this feedback and adjust schema-valid "
                            "parameters or seed when testing a hypothesis. Submit supported findings with "
                            "reflection_propose. The runtime "
                            "will validate and export the best completed allocation when this turn ends or the "
                            "scene deadline is reached."
                        ),
                    )
                    tools = plane.select_main_tools(replace(
                        plane.tool_context, scene=scene, deadline=deadline, knowledge=self._knowledge,
                        baseline_experiment_id=baseline_id, search=search,
                    ))

                    def on_reflection_event(event):
                        nonlocal policy_stop
                        self.callbacks.on_event(event, task_id)
                        if (isinstance(event, ToolResultEvent) and event.tool_result.name == "reflection_propose"
                                and event.tool_result.error is None and event.tool_result.output.get("status") == "verified"):
                            progress = search.progress()
                            if progress["stop_reason"] and not progress["pending_experiments"]:
                                policy_stop = progress["stop_reason"]

                    reflection = plane.agent.run(
                        json.dumps(prompt, ensure_ascii=False, indent=2),
                        turn_id=task_id,
                        turn_control=reflection_control,
                        on_event=on_reflection_event,
                        tools=tools,
                        runtime_context=lambda: "[Scene Search]\n" + json.dumps(search.progress()),
                    )
                    usage = reflection.usage
                    task["reflection"].update(status="completed", stop_reason=search.progress()["stop_reason"])
                    execution_control.raise_if_cancelled()
            except (KeyboardInterrupt, AgentCancelled):
                if control.cancelled or (not budget_exhausted and policy_stop is None and not (
                    reflection_deadline is not None and monotonic() >= reflection_deadline
                )):
                    raise
                task["reflection"].update(status="stopped", stop_reason=policy_stop or "search_budget_reserved_for_delivery")
            except TimeoutError as error:
                startup_failed = assembling
                if reflection_started and not deadline_reached():
                    task["reflection"].update(status="failed", error=asdict(runtime_error_info(error)))
                    warnings.append(f"Scene reflection failed; delivering the best verified allocation: {error}")
                else:
                    timeout_error = error
            except HookRejectedError as error:
                task["reflection"].update(status="failed", error=asdict(runtime_error_info(error)))
                raise
            except Exception as error:
                startup_failed = assembling
                if not reflection_started:
                    raise
                task["reflection"].update(status="failed", error=asdict(runtime_error_info(error)))
                warnings.append(f"Scene reflection failed; delivering the best verified allocation: {error}")

            # Stop workers before selecting from this task's durable allocations.
            if jobs is not None:
                jobs.cancel_and_discard(task_id)
            control.raise_if_cancelled()
            result = None
            result_error = None
            if scene is not None and experiments is not None:
                if baseline_id is not None:
                    task["baseline_experiment_id"] = baseline_id
                    baseline = experiments.get(baseline_id)
                    if baseline["valid"] and isinstance(baseline["metrics"], dict):
                        task["baseline_expected_value"] = baseline["metrics"]["expected_value"]
                candidate_ids = [
                    job.job_id for job in session.jobs.values()
                    if job.kind == "experiment" and job.turn_id == task_id
                ]
                try:
                    result = select_result(scene.state.snapshot, experiments.allocations(scene, candidate_ids))
                except ValueError as error:
                    if timeout_error is None and not deadline_reached():
                        raise
                    result_error = asdict(runtime_error_info(error))
            if deadline_reached():
                timeout_error = TimeoutError(f"Scene task exceeded {config.budget_seconds} seconds")
            if timeout_error is not None:
                task.update(status="timed_out", error=asdict(runtime_error_info(timeout_error)))
                if result_error is not None:
                    task["error"]["details"] = {"result_error": result_error}
            if result is not None:
                output_path = output_directory / mode / filename
                data = result.to_json()
                # Commit is the point after which user cancellation can no longer win.
                control.finish()
                control.raise_if_cancelled()
                atomic_write_bytes(output_path, data)
                task.update(
                    status="timed_out" if timeout_error is not None else "completed",
                    output_path=str(output_path), expected_value=result.expected_value,
                    experiment_id=result.experiment_id,
                )
        except (KeyboardInterrupt, AgentCancelled):
            task.update(status="cancelled", error=None)
            if reflection_started:
                task["reflection"].update(status="stopped", stop_reason="user_cancelled")
        except Exception as error:
            startup_failed = assembling
            task.update(status="failed", error=asdict(runtime_error_info(error)))
        finally:
            experience_started = monotonic()
            task["solving_elapsed_seconds"] = experience_started - started_at
            task["experience"] = {"status": "skipped", "memory_ids": [], "elapsed_seconds": 0.0, "error": None}
            summarize = task["status"] in {"completed", "timed_out"} and plane is not None and plane.scene_memory is not None
            if summarize:
                task["experience"] = {**task["experience"], "status": "processing"}
                archive_control = TurnControl(lambda: self._shutdown)
                with self._lock:
                    self.control = archive_control
                    self._reflection_control = None
            measured = None
            try:
                if jobs is not None and task["status"] not in {"completed", "timed_out"}:
                    jobs.cancel_and_discard(task_id)
                task["elapsed_seconds"] = monotonic() - started_at
                try:
                    session.record_application_event("scene_task", deepcopy(task))
                except (OSError, ValueError) as error:
                    warnings.append(f"Could not persist scene task status: {error}")
                try:
                    initialize_database(self._memory_database)
                    collect_scene_run(
                        self._memory_database, session, task, files=files, scene=scene,
                        reflections_database=self._memory_database, output_directory=output_directory,
                    )
                    if summarize:
                        self.callbacks.on_phase("running", ())
                        archive_control.raise_if_cancelled()
                        measured = summarize_measured_run(self._memory_database, task_id)
                        summary = measured
                        summary_status = "skipped"
                        summary_error = measured.error
                        if task.get("output_path") is not None:
                            archive_deadline = monotonic() + 60.0

                            def check_archive_cancelled():
                                archive_control.raise_if_cancelled()
                                if monotonic() >= archive_deadline:
                                    raise AgentCancelled

                            plane.scene_memory.on_call = lambda call: session.auxiliary_model_completed(
                                call, model=plane.provider.model_name, turn_id=task_id,
                            )
                            try:
                                summary = plane.scene_memory.summarize(
                                    self._memory_database, task_id, check_cancelled=check_archive_cancelled,
                                )
                                summary_status = "empty" if summary.status == "completed" and not summary.memory_ids else summary.status
                                summary_error = summary.error
                            except AgentCancelled:
                                summary_status = "cancelled" if archive_control.cancelled else "timed_out"
                                summary_error = "Experience extraction cancelled" if archive_control.cancelled else "Experience extraction exceeded 60 seconds"
                        memory_ids = tuple(dict.fromkeys((*measured.memory_ids, *summary.memory_ids)))
                        task["experience"] = {
                            "status": summary_status,
                            "memory_ids": list(memory_ids), "elapsed_seconds": monotonic() - experience_started,
                            "error": summary_error,
                        }
                        if summary.status == "failed":
                            warnings.append(f"Scene experience summary failed: {summary.error}")
                except AgentCancelled:
                    task["experience"] = {"status": "cancelled", "memory_ids": list(measured.memory_ids) if measured else [],
                                          "elapsed_seconds": monotonic() - experience_started,
                                          "error": "Experience summary cancelled"}
                except Exception as error:
                    task["experience"] = {"status": "failed", "memory_ids": list(measured.memory_ids) if measured else [],
                                          "elapsed_seconds": monotonic() - experience_started, "error": str(error)}
                    warnings.append(f"Scene experience archival failed: {error}")
            finally:
                task["elapsed_seconds"] = monotonic() - started_at
                try:
                    session.record_application_event("scene_task", deepcopy(task))
                except (OSError, ValueError) as error:
                    warnings.append(f"Could not persist scene experience status: {error}")
                try:
                    if baseline_jobs is not None:
                        baseline_jobs.close()
                finally:
                    with self._lock:
                        self.control = None
                        self._reflection_control = None
                        self.turn_id = None
                        self.task_id = None
        return SceneTaskOutcome(task, usage, startup_failed, tuple(warnings))
