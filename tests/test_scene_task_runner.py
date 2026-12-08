"""Deadline delivery uses only verified results belonging to the current task."""

import json
from pathlib import Path
from time import monotonic, sleep
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from agent_core import AgentRunResult, JobManager, Session, Workspace
from agent_runtime.callbacks import RuntimeCallbacks
from agent_runtime.experiments import ExperimentRunner
from agent_runtime.scene_task_runner import SceneTaskRunner
from agent_runtime.scene_tool import SceneToolContext
from rade_tasks.algorithms.builtin import BUILTIN_STRATEGIES
from rade_tasks.execution import ExecutionResult
from rade_tasks.knowledge import KnowledgeService
from rade_tasks.memory.summaries import SummaryResult


@pytest.fixture
def scene_run(tmp_path, monkeypatch):
    monkeypatch.setattr("agent_runtime.scene_task_runner.upper_bound", lambda scene, **kwargs: {"value": 100.0})
    config = tmp_path / "agent_config.json"
    config.write_text(json.dumps({"scene_task": {
        "budget_seconds": 5, "baseline_strategy_id": "marginal_greedy",
    }}), encoding="utf-8")
    source = tmp_path / "scene1_0_2_2.json"
    source.write_text('{"P":[[0.8,0.7],[1,0]],"v":[10,10]}', encoding="utf-8")
    (tmp_path / "files").mkdir()
    files = Workspace(tmp_path / "files")
    session = Session("run")
    runner = SceneTaskRunner(RuntimeCallbacks(), KnowledgeService(tmp_path / "knowledge.sqlite3"), config)
    # The runner's synthetic deadline is advanced explicitly by each test.
    # Keep real subprocess setup/scheduling from expiring that synthetic budget.
    clock = SimpleNamespace(now=monotonic() + 3600)
    monkeypatch.setattr("agent_runtime.scene_task_runner.monotonic", lambda: clock.now)
    jobs = JobManager(session)
    experiments = ExperimentRunner(BUILTIN_STRATEGIES, jobs, files)
    plane = SimpleNamespace(
        jobs=jobs, agent=Mock(), provider=SimpleNamespace(model_name="fake"),
        scene_memory=Mock(summarize=Mock(return_value=SummaryResult("completed", "task"))), runtime_warnings=(),
        tool_context=SceneToolContext(workspace=files, session=session, experiments=experiments),
        select_main_tools=lambda context: context,
    )

    def run(mode="rethink", *, setup_seconds=0):
        def ensure_plane(_control):
            clock.now += setup_seconds
            return plane
        return runner.run("request", source.name, tmp_path, tmp_path / "output", session, files,
                          ensure_plane, mode=mode)

    try:
        yield SimpleNamespace(run=run, runner=runner, clock=clock, jobs=jobs, experiments=experiments,
                              plane=plane, session=session, files=files, root=tmp_path)
    finally:
        jobs.close()


@pytest.mark.parametrize("case, value", [
    ("best", 17), ("foreign", 17), ("corrupt", 17),
    ("cancel", 17), ("keyboard_cancel", 17), ("export_failure", None), ("selection_deadline", 17),
])
def test_deadline_result_selection_and_delivery(scene_run, monkeypatch, case, value):
    run = scene_run
    candidate_ids = []
    pending_ids = []

    def reflect(_prompt, *, turn_id, turn_control, tools, **_kwargs):
        candidate = run.experiments.submit(
            "global_marginal_greedy", "default", tools.scene,
            "another-task" if case == "foreign" else turn_id, deadline=tools.deadline,
        )["experiment_id"]
        run.jobs.wait_for_turn("another-task" if case == "foreign" else turn_id)
        candidate_ids.append(candidate)
        if case == "corrupt":
            result_ref = run.experiments.get(candidate)["result_ref"]
            run.files.resolve_path(result_ref).write_text('{"allocation":[999,0]}', encoding="utf-8")
        # A later, worse candidate must not replace the best one.
        run.experiments.submit("marginal_greedy", "default", tools.scene, turn_id, deadline=tools.deadline)
        run.jobs.wait_for_turn(turn_id)

        def pending(job):
            while True:
                job.cancellation.raise_if_cancelled()
                sleep(.01)

        pending_ids.append(run.jobs.submit(
            "experiment", turn_id, pending,
            details=run.jobs.get(tools.baseline_experiment_id).details,
        ).job_id)
        if case != "selection_deadline":
            run.clock.now += 5
        if case == "cancel":
            assert run.runner.cancel("request")
        if case == "keyboard_cancel":
            raise KeyboardInterrupt
        turn_control.raise_if_cancelled()
        return AgentRunResult("done")

    run.plane.agent.run.side_effect = reflect
    if case == "selection_deadline":
        from rade_tasks.results import select_result

        def select(*args):
            result = select_result(*args)
            run.clock.now += 5
            return result

        monkeypatch.setattr("agent_runtime.scene_task_runner.select_result", select)
    output = run.root / "output" / "rethink" / "scene1_0_2_2.json"
    if case == "export_failure":
        output.parent.mkdir(parents=True)
        output.write_text('{"results":[1,1]}', encoding="utf-8")
        from agent_core.atomic import atomic_write_bytes

        def fail_export(path, data):
            if path == output:
                raise OSError("disk full")
            atomic_write_bytes(path, data)

        monkeypatch.setattr("agent_runtime.scene_task_runner.atomic_write_bytes", fail_export)
    outcome = run.run()
    task = outcome.task
    assert task["status"] == {"cancel": "cancelled", "keyboard_cancel": "cancelled", "export_failure": "failed"}.get(case, "timed_out")
    assert run.session.journal[-1].payload == task
    assert run.jobs.get(pending_ids[0]).status == "cancelled"
    assert not run.jobs.list()
    run.plane.scene_memory.summarize.assert_not_called()
    if case == "corrupt":
        assert len(outcome.runtime_warnings) == 1
        assert "allocation SHA256 mismatch" in outcome.runtime_warnings[0]
    else:
        assert outcome.runtime_warnings == ()
    if value is not None:
        assert task["expected_value"] == value
        assert task["baseline_expected_value"] == 10
        if case in {"cancel", "keyboard_cancel"}:
            assert task["error"] is None
        else:
            assert task["error"]["type"] == "TimeoutError"
        assert Path(task["output_path"]) == output
        assert json.loads(output.read_text(encoding="utf-8")) == {"results": [2, 1] if value == 17 else [1, 1]}
        assert task["experiment_id"] != candidate_ids[0]  # The earlier fast result already attained 17.
        assert run.experiments.get(task["experiment_id"])["config_id"] == "fast"
    else:
        assert "output_path" not in task and "expected_value" not in task
        if case == "export_failure":
            assert task["error"]["message"] == "disk full"
            assert json.loads(output.read_text(encoding="utf-8")) == {"results": [1, 1]}
        else:
            assert not output.exists()


@pytest.mark.parametrize("mode", ["rethink", "norethink"])
def test_completed_baseline_is_exported_when_deadline_prevents_reflection(scene_run, mode):
    from agent_core import JobStatusEvent
    run = scene_run

    def finish_at_deadline(event, _turn_id):
        # Advance only after the allocation and terminal Job state are durable.
        if isinstance(event, JobStatusEvent) and event.kind == "experiment" and event.status == "completed":
            run.clock.now += 5

    run.runner.callbacks = RuntimeCallbacks(on_event=finish_at_deadline)
    run.jobs.set_update_callback(run.runner.callbacks.on_job_update)
    outcome = run.run(mode)
    assert outcome.task["status"] == "timed_out"
    assert outcome.task["expected_value"] == outcome.task["baseline_expected_value"] == 10
    assert outcome.task["experiment_id"] == outcome.task["baseline_experiment_id"]
    assert json.loads(Path(outcome.task["output_path"]).read_text(encoding="utf-8")) == {"results": [1, 1]}
    assert run.session.journal[-1].payload == outcome.task
    assert outcome.runtime_warnings == ()
    run.plane.agent.run.assert_not_called()


@pytest.mark.parametrize("mode", ["rethink", "norethink"])
def test_deadline_without_any_valid_allocation_does_not_reuse_old_output(scene_run, monkeypatch, mode):
    run = scene_run

    def timeout(*_args, **_kwargs):
        run.clock.now += 5
        return ExecutionResult("timed_out", 5, diagnostic={"code": "solver_timeout", "message": "expired"})

    monkeypatch.setattr("agent_runtime.experiments.execute_strategy", timeout)
    output = run.root / "output" / mode / "scene1_0_2_2.json"
    output.parent.mkdir(parents=True)
    output.write_text('{"results":[2,1]}', encoding="utf-8")
    outcome = run.run(mode)
    assert outcome.task["status"] == "timed_out"
    assert "output_path" not in outcome.task
    assert "no valid allocation" in outcome.task["error"]["details"]["result_error"]["message"]
    assert json.loads(output.read_text(encoding="utf-8")) == {"results": [2, 1]}
    assert run.session.journal[-1].payload == outcome.task
    assert outcome.runtime_warnings == ()
    run.plane.agent.run.assert_not_called()


@pytest.mark.parametrize("status", ["completed", "failed"])
def test_measured_evidence_is_immediate_and_model_summary_is_never_called(scene_run, monkeypatch, status):
    from agent_runtime.scene_task_runner import latest_scene_task
    run = scene_run
    run.plane.agent.run.return_value = AgentRunResult("done")

    def measured(database, task_id):
        assert Path(run.root / "output/rethink/scene1_0_2_2.json").exists()
        assert latest_scene_task(run.session)["status"] == "completed"
        run.clock.now += .01
        return SummaryResult(status, task_id, ("measured",), "injected" if status == "failed" else None)

    monkeypatch.setattr("agent_runtime.scene_task_runner.summarize_measured_run", measured)
    outcome = run.run()
    assert outcome.task["status"] == "completed"
    assert outcome.task["experience"]["status"] == status
    assert outcome.task["experience"]["memory_ids"] == ["measured"]
    assert outcome.task["elapsed_seconds"] - outcome.task["solving_elapsed_seconds"] == pytest.approx(.01)
    run.plane.scene_memory.summarize.assert_not_called()
    assert latest_scene_task(run.session) == outcome.task


@pytest.mark.parametrize("error_type", ["request", "stream", "timeout"])
def test_provider_failure_delivers_verified_fast_and_keeps_failure_evidence(scene_run, error_type):
    from agent_core import ProviderRequestError, ProviderStreamError
    run = scene_run
    run.plane.provider = SimpleNamespace(model_name="fake")
    run.plane.scene_memory.summarize.return_value = SummaryResult("completed", "task")
    error = TimeoutError("injected provider timeout") if error_type == "timeout" else (ProviderRequestError if error_type == "request" else ProviderStreamError)(
        "injected provider failure", details={"http_status": 500},
    )
    run.plane.agent.run.side_effect = error
    outcome = run.run()
    assert outcome.task["status"] == "completed"
    assert outcome.task["reflection"]["status"] == "failed"
    assert outcome.task["reflection"]["error"]["details"] == ({} if error_type == "timeout" else {"http_status": 500})
    assert outcome.task["expected_value"] == 17
    assert outcome.task["experience"]["memory_ids"]
    assert json.loads(Path(outcome.task["output_path"]).read_text()) == {"results": [2, 1]}
    assert run.session.journal[0].payload["reflection"]["status"] == "skipped"


def test_fast_baseline_is_reused_instead_of_rerunning_the_same_profile(scene_run):
    run = scene_run
    (run.root / "agent_config.json").write_text(json.dumps({"scene_task": {
        "budget_seconds": 5, "baseline_strategy_id": "hungarian_local_search", "baseline_config_id": "fast",
    }}))
    run.plane.agent.run.return_value = AgentRunResult("done")
    run.plane.provider = SimpleNamespace(model_name="fake")
    run.plane.scene_memory.summarize.return_value = SummaryResult("completed", "task")
    outcome = run.run()
    assert outcome.task["status"] == "completed"
    assert len(run.session.jobs) == 1
    assert outcome.task["expected_value"] == outcome.task["baseline_expected_value"] == 17


@pytest.mark.parametrize("proposal_status, pending, stopped", [("verified", 0, True), ("verified", 1, False), ("rejected", 0, True)])
def test_policy_stop_waits_for_jobs_without_requiring_a_verified_reflection(scene_run, proposal_status, pending, stopped):
    from agent_core import ToolResult, ToolResultEvent
    run = scene_run
    run.plane.provider = SimpleNamespace(model_name="fake")
    run.plane.scene_memory.summarize.return_value = SummaryResult("completed", "task")

    def reflect(_prompt, *, on_event, tools, turn_control, **kwargs):
        tools.search.progress = lambda: {"stop_reason": "batch_limit_reached", "pending_experiments": pending}
        on_event(ToolResultEvent(ToolResult("proposal", "reflection_propose", output={"status": proposal_status}), 1, 1))
        assert turn_control.cancelled is stopped
        turn_control.raise_if_cancelled()
        return AgentRunResult("done")

    run.plane.agent.run.side_effect = reflect
    outcome = run.run()
    assert outcome.task["status"] == "completed"
    assert outcome.task["reflection"]["status"] == ("stopped" if stopped else "completed")


@pytest.mark.parametrize("budget, setup_seconds, expected_window", [(600, 0, 270), (600, 20, 261), (90, 0, 85), (90, 20, 65), (10, 0, 9)])
def test_search_window_uses_remaining_budget_and_preserves_short_scene_deadline(scene_run, budget, setup_seconds, expected_window):
    run = scene_run
    (run.root / "agent_config.json").write_text(json.dumps({"scene_task": {
        "budget_seconds": budget, "baseline_strategy_id": "marginal_greedy",
    }}))

    def reflect(_prompt, *, tools, turn_control, **kwargs):
        assert tools.search.deadline - run.clock.now == pytest.approx(expected_window)
        if expected_window > 120:
            run.clock.now += 121
            turn_control.raise_if_cancelled()
        return AgentRunResult("done")

    run.plane.agent.run.side_effect = reflect
    outcome = run.run(setup_seconds=setup_seconds)
    assert outcome.task["status"] == "completed"
    assert outcome.task["reflection"]["status"] == "completed"


def test_long_first_reasoning_and_algorithm_preparation_stop_only_at_search_deadline(scene_run, monkeypatch):
    run = scene_run
    monkeypatch.setattr("agent_runtime.scene_search.monotonic", lambda: run.clock.now)
    (run.root / "agent_config.json").write_text(json.dumps({"scene_task": {
        "budget_seconds": 600, "baseline_strategy_id": "marginal_greedy",
    }}))

    def reflect(_prompt, *, tools, runtime_context, turn_control, turn_id, **kwargs):
        # A slow first request and subsequent code preparation are both useful
        # work even though no authored experiment has been submitted yet.
        run.clock.now += 90
        turn_control.raise_if_cancelled()
        assert json.loads(runtime_context().split("\n", 1)[1])["stop_reason"] is None
        run.clock.now += 60
        turn_control.raise_if_cancelled()
        submission = tools.search.submit([{"strategy_id": "global_marginal_greedy"}], tools.scene,
                                         registrations=None, baseline_experiment_id=tools.baseline_experiment_id)
        assert "experiment_id" in submission["experiments"][0]
        run.jobs.wait_for_turn(turn_id)
        run.clock.now = tools.search.deadline + .01
        turn_control.raise_if_cancelled()
        pytest.fail("the existing search deadline must still cancel the model")

    run.plane.agent.run.side_effect = reflect
    outcome = run.run()
    assert outcome.task["status"] == "completed"
    assert outcome.task["reflection"]["status"] == "stopped"
    assert outcome.task["reflection"]["stop_reason"] == "search_budget_reserved_for_delivery"
    assert Path(outcome.task["output_path"]).exists()


def test_model_archive_cannot_delay_delivery_or_next_scene(scene_run):
    run = scene_run
    run.plane.agent.run.return_value = AgentRunResult("done")
    run.plane.scene_memory.summarize.side_effect = AssertionError("must not call model extraction")
    first = run.run().task
    second = run.run().task
    assert first["status"] == second["status"] == "completed"
    assert first["task_id"] != second["task_id"]
    assert first["experience"]["memory_ids"] and second["experience"]["memory_ids"]
    assert first["elapsed_seconds"] == first["solving_elapsed_seconds"]
    assert second["elapsed_seconds"] == second["solving_elapsed_seconds"]
    run.plane.scene_memory.summarize.assert_not_called()


def test_certified_gap_stops_without_a_model_completion_or_reflection(scene_run, monkeypatch):
    run = scene_run
    monkeypatch.setattr("agent_runtime.scene_task_runner.upper_bound", lambda scene, **kwargs: {"value": 17.0 + 1e-9})

    def reflect(_prompt, *, runtime_context, **kwargs):
        runtime_context()
        raise AssertionError("model call must not be reached")

    run.plane.agent.run.side_effect = reflect
    task = run.run().task
    assert task["status"] == "completed"
    assert task["reflection"]["status"] == "stopped"
    assert task["reflection"]["stop_reason"] == "certified_gap_below_threshold"
    assert task["search"]["certified_absolute_gap"] < 1e-8


@pytest.mark.parametrize("error", [
    ValueError("Missing environment variable: LLM_MODEL"),
    RuntimeError("invalid model configuration"),
    TimeoutError("model assembly timed out"),
])
def test_assembly_failure_delivers_current_baseline(scene_run, error):
    run = scene_run

    def ensure_plane(_control):
        baseline, = run.session.jobs.values()
        assert baseline.status == "completed"
        raise error

    outcome = run.runner.run(
        "request", "scene1_0_2_2.json", run.root, run.root / "output", run.session, run.files, ensure_plane,
    )
    task = outcome.task
    assert task["status"] == "completed"
    assert outcome.startup_failed
    assert task["reflection"]["status"] == "failed"
    assert task["reflection"]["error"]["message"] == str(error)
    assert task["expected_value"] == task["baseline_expected_value"] == 10
    assert task["experiment_id"] == task["baseline_experiment_id"]
    assert json.loads(Path(task["output_path"]).read_text()) == {"results": [1, 1]}
    assert run.session.journal[-1].payload == task
    assert len(outcome.runtime_warnings) == 1
    run.plane.agent.run.assert_not_called()


@pytest.mark.parametrize("stop", ["cancel", "deadline"])
def test_stop_during_assembly_preserves_cancellation_and_timeout(scene_run, stop):
    run = scene_run

    def ensure_plane(control):
        if stop == "cancel":
            assert run.runner.cancel("request")
        else:
            run.clock.now += 5
        control.raise_if_cancelled()

    task = run.runner.run(
        "request", "scene1_0_2_2.json", run.root, run.root / "output", run.session, run.files, ensure_plane,
    ).task
    output = run.root / "output/rethink/scene1_0_2_2.json"
    assert task["status"] == ("cancelled" if stop == "cancel" else "timed_out")
    assert output.exists()
    assert task["expected_value"] == task["baseline_expected_value"] == 10
    assert task["output_path"] == str(output)
