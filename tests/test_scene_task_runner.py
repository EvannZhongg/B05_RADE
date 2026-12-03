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
        jobs=jobs, agent=Mock(), scene_memory=Mock(), runtime_warnings=(),
        tool_context=SceneToolContext(workspace=files, session=session, experiments=experiments),
        select_main_tools=lambda context: context,
    )

    def run(mode="rethink"):
        return runner.run("request", source.name, tmp_path, tmp_path / "output", session, files,
                          lambda control: plane, mode=mode)

    try:
        yield SimpleNamespace(run=run, runner=runner, clock=clock, jobs=jobs, experiments=experiments,
                              plane=plane, session=session, files=files, root=tmp_path)
    finally:
        jobs.close()


@pytest.mark.parametrize("case, value", [
    ("best", 17), ("foreign", 10), ("corrupt", 10),
    ("cancel", None), ("export_failure", None), ("selection_deadline", 17),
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
        monkeypatch.setattr("agent_runtime.scene_task_runner.atomic_write_bytes",
                            Mock(side_effect=OSError("disk full")))
    outcome = run.run()
    task = outcome.task
    assert task["status"] == {"cancel": "cancelled", "export_failure": "failed"}.get(case, "timed_out")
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
        assert task["error"]["type"] == "TimeoutError"
        assert Path(task["output_path"]) == output
        assert json.loads(output.read_text(encoding="utf-8")) == {"results": [2, 1] if value == 17 else [1, 1]}
        assert task["experiment_id"] == (candidate_ids[0] if value == 17 else task["baseline_experiment_id"])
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

    def timeout(*_args):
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


@pytest.mark.parametrize("status, memory_ids, expected", [("completed", ("memory-one",), "completed"),
                                                        ("completed", (), "empty"), ("failed", (), "failed")])
def test_experience_status_and_total_time_survive_result_delivery(scene_run, status, memory_ids, expected):
    from agent_runtime.scene_task_runner import latest_scene_task

    run = scene_run
    run.plane.provider = SimpleNamespace(model_name="fake")
    run.plane.agent.run.return_value = AgentRunResult("done")

    def summarize(database, task_id, **kwargs):
        assert (run.root / "output" / "rethink" / "scene1_0_2_2.json").is_file()
        assert latest_scene_task(run.session)["experience"]["status"] == "processing"
        run.clock.now += 2
        return SummaryResult(status, task_id, memory_ids, "invalid response" if status == "failed" else None)

    run.plane.scene_memory.summarize.side_effect = summarize
    outcome = run.run()
    assert outcome.task["status"] == "completed"
    assert outcome.task["experience"]["status"] == expected
    assert outcome.task["experience"]["memory_ids"] == list(memory_ids)
    assert outcome.task["experience"]["elapsed_seconds"] == 2
    assert outcome.task["elapsed_seconds"] == outcome.task["solving_elapsed_seconds"] + 2
    assert latest_scene_task(run.session) == outcome.task
