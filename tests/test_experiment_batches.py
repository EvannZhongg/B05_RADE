import json
from pathlib import Path
from threading import BoundedSemaphore, Event, Lock
from time import monotonic
from unittest.mock import patch
from zipfile import ZipFile

import pytest

from agent_core import JobManager, Session
from agent_core.execution import CommandExecutionResult
from agent_runtime.experiment_tools import ExperimentRunTool
from agent_runtime.experiments import ExperimentRunner
from agent_runtime.scene_tool import SceneToolContext
from agent_core.atomic import atomic_write_bytes
from agent_core.tools import ToolExecutionContext
from agent_core.tools.builtin.job_control import JobControlTool
from rade_tasks.algorithms.builtin import BUILTIN_STRATEGIES
from test_run_strategies import CODE, registration, run


def trial(**changes):
    return {"strategy_id": "authored", "config_id": "default", **changes}


def submit(run, requests, **kwargs):
    runner, scene, _, turn_id, _, _ = run
    return runner.submit_batch(requests, scene, turn_id, deadline=monotonic() + 30, **kwargs)


def test_batch_has_independent_results_rejections_and_durable_provenance(run):
    runner, scene, session, turn_id, jobs, files = run
    context = SceneToolContext(workspace=files, session=session, experiments=runner, scene=scene, deadline=monotonic() + 30)
    batch = ExperimentRunTool().execute({
        "experiments": [trial(), trial(config_id="missing"), trial(parameters={"task": 1})],
        "registrations": [registration()],
    }, context)
    first, rejected, last = batch["experiments"]
    assert rejected["status"] == "rejected" and "Unknown config_id" in rejected["error"]
    assert "experiment_id" not in rejected
    assert first["experiment_id"] != last["experiment_id"]
    jobs.wait_for_turn(turn_id)
    reference, candidate = (runner.get(item["experiment_id"]) for item in (first, last))
    assert reference["metrics"]["expected_value"] == 17
    assert candidate["metrics"]["expected_value"] == 17
    assert reference["result_ref"] != candidate["result_ref"]
    assert reference["version"] == candidate["version"] == batch["registrations"]["authored"]["version"]
    assert reference["provenance"]["code_digest"] == candidate["provenance"]["code_digest"]
    assert candidate["provenance"]["request_id"] == last["request_id"]
    assert json.loads(candidate["provenance"]["request"])["parameters"] == {"task": 1}
    assert candidate["provenance"]["execution"]["effective_timeout_seconds"] <= 10
    request_path = Path(batch["request_ref"])
    saved_request = json.loads(request_path.read_text())
    assert saved_request["experiments"][1] == trial(config_id="missing")
    assert saved_request["request_ids"] == [item["request_id"] for item in batch["experiments"]]
    events = [json.loads(line) for line in request_path.with_name("audit.jsonl").read_text().splitlines()]
    assert any(item["event"] == "submission_rejected" and item["request_id"] == rejected["request_id"] for item in events)
    jobs.drain_updates(turn_id)
    restored = Session(session.session_id)
    for event in session.journal:
        restored.apply_event(event)
    recovered_jobs = JobManager(restored)
    try:
        recovered = ExperimentRunner(BUILTIN_STRATEGIES, recovered_jobs, runner._files)
        assert recovered.get(last["experiment_id"]) == candidate
        assert {item.status for item in recovered_jobs.cancel_group(batch["batch_id"])} == {"completed"}
    finally:
        recovered_jobs.close()


def test_thread_pool_submission_failure_retains_a_failed_job_and_continues(run):
    runner, _, session, turn_id, jobs, _ = run
    original = jobs._executor.submit
    calls = 0

    def reject_second(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("injected queue rejection")
        return original(*args, **kwargs)

    with patch.object(jobs._executor, "submit", side_effect=reject_second):
        batch = submit(run, [trial(), trial(), trial()], registrations=[registration()])
    jobs.wait_for_turn(turn_id)
    first, failed, last = batch["experiments"]
    assert failed["status"] == "failed"
    assert runner.get(failed["experiment_id"])["status"] == "failed"
    assert "queue rejection" in runner.get(failed["experiment_id"])["diagnostic"]["message"]
    assert runner.get(first["experiment_id"])["valid"] and runner.get(last["experiment_id"])["valid"]
    events = [event.event_type for event in session.journal if event.payload.get("job_id") == failed["experiment_id"]]
    assert events == ["job_submitted", "job_failed"]


def test_partial_registration_writes_are_audited_and_other_strategies_continue(run):
    runner, _, _, turn_id, jobs, files = run

    def fail_definition(path, data):
        if path.name == "definition.json":
            raise OSError("injected definition failure")
        atomic_write_bytes(path, data)

    with patch("agent_runtime.strategies.atomic_write_bytes", side_effect=fail_definition):
        batch = submit(run, [trial(), trial(strategy_id="marginal_greedy")],
                       registrations=[registration()])
    jobs.wait_for_turn(turn_id)
    assert batch["experiments"][0]["status"] == "rejected"
    assert "injected definition failure" in batch["registration_errors"]["authored"]
    assert runner.get(batch["experiments"][1]["experiment_id"])["valid"]
    assert not (files.path.parent / "strategies.json").exists()
    events = [json.loads(line) for line in Path(batch["request_ref"]).with_name("audit.jsonl").read_text().splitlines()]
    completed = [Path(event["path"]) for event in events if event["event"] == "write_completed"]
    assert len(completed) == 2 and all(path.is_file() for path in completed)
    assert any(event["event"] == "write_started" and event["path"].endswith("definition.json") for event in events)
    assert not any(event["event"] == "write_completed" and event["path"].endswith("definition.json") for event in events)


def test_published_registration_survives_later_job_submission_failure(run):
    runner, _, _, _, jobs, files = run
    with patch.object(jobs._executor, "submit", side_effect=RuntimeError("queue closed")):
        batch = submit(run, [trial()], registrations=[registration()])
    assert batch["experiments"][0]["status"] == "failed"
    version = batch["registrations"]["authored"]["version"]
    assert runner.strategies.discover()[-1]["version"] == version
    assert json.loads((files.path.parent / "strategies.json").read_text())["authored"]["version"] == version


def test_queued_batch_pins_sources_profiles_and_worker_code_before_later_edits(run):
    runner, _, _, turn_id, jobs, files = run
    slots = BoundedSemaphore(1)
    slots.acquire()
    released = False
    original_code = files.resolve_path("solver.py").read_bytes()
    try:
        with patch("agent_runtime.experiments.EXPERIMENT_SLOTS", slots):
            batch = submit(run, [trial(), trial(parameters={"task": 1})], registrations=[registration()])
            version = batch["registrations"]["authored"]["version"]
            files.resolve_path("solver.py").write_text(CODE.replace('parameters["task"]', "1"))
            later = runner.strategies.register(registration(profiles={
                "default": {"parameters": {"task": 1}, "seed": 42, "timeout_seconds": 4},
            }))
            assert later["version"] != version
            files.resolve_path(f"strategies/{version}/solver.py").write_text("raise RuntimeError('edited snapshot')")
            slots.release()
            released = True
            jobs.wait_for_turn(turn_id)
    finally:
        if not released:
            slots.release()
    first, second = (runner.get(item["experiment_id"]) for item in batch["experiments"])
    assert first["version"] == second["version"] == version
    assert first["timeout_seconds"] == second["timeout_seconds"] == 10
    assert first["metrics"]["expected_value"] == 17
    assert second["metrics"]["expected_value"] == 17
    with ZipFile(first["provenance"]["code_ref"]) as archive:
        assert archive.read("solver.py") == original_code


def test_individual_cancel_and_batch_cancel_leave_other_batch_members_alive(run):
    runner, _, session, turn_id, jobs, files = run
    slots = BoundedSemaphore(1)
    slots.acquire()
    with patch("agent_runtime.experiments.EXPERIMENT_SLOTS", slots):
        try:
            one = submit(run, [trial(), trial()], registrations=[registration()])
            two = submit(run, [trial(), trial()])
            cancelled, kept = one["experiments"]
            jobs.cancel(cancelled["experiment_id"])
            context = ToolExecutionContext(workspace=files, session=session, jobs=jobs)
            response = JobControlTool().execute({"action": "cancel", "group_id": two["batch_id"]}, context)
            assert response["group_id"] == two["batch_id"] and len(response["jobs"]) == 2
        finally:
            slots.release()
        jobs.wait_for_turn(turn_id)
    assert runner.get(cancelled["experiment_id"])["diagnostic"]["cancelled_by"] == "job"
    assert runner.get(kept["experiment_id"])["valid"] is True
    for item in two["experiments"]:
        record = runner.get(item["experiment_id"])
        assert record["status"] == "cancelled" and record["diagnostic"]["cancelled_by"] == "group"
    assert len(session.jobs) == 4


def test_waiting_for_resources_counts_against_global_deadline(run):
    runner, scene, _, turn_id, jobs, _ = run
    slots = BoundedSemaphore(1)
    slots.acquire()
    with patch("agent_runtime.experiments.EXPERIMENT_SLOTS", slots), patch("agent_runtime.experiments.HostCommandExecutor") as executor:
        try:
            batch = runner.submit_batch([trial()], scene, turn_id, deadline=monotonic() + .2,
                                        registrations=[registration()])
            jobs.wait_for_turn(turn_id)
        finally:
            slots.release()
        executor.return_value.execute.assert_not_called()
    result = runner.get(batch["experiments"][0]["experiment_id"])
    assert result["status"] == "timed_out"
    assert result["diagnostic"]["timed_out_by"] == "budget"
    assert result["solver_elapsed_seconds"] == 0


def test_cancellation_after_global_deadline_is_recorded_as_timeout(run):
    runner, scene, _, turn_id, jobs, _ = run
    slots = BoundedSemaphore(1)
    slots.acquire()
    with patch("agent_runtime.experiments.EXPERIMENT_SLOTS", slots):
        try:
            batch = runner.submit_batch([trial()], scene, turn_id, deadline=monotonic() + 30,
                                        registrations=[registration()])
            experiment_id = batch["experiments"][0]["experiment_id"]
            with patch("agent_core.jobs.monotonic", return_value=monotonic() + 60):
                jobs.cancel_turn(turn_id)
        finally:
            slots.release()
        jobs.wait_for_turn(turn_id)
    assert runner.get(experiment_id)["status"] == "timed_out"
    assert jobs.get(experiment_id).result_summary["cancellation_reason"] == "deadline"


def test_duplicate_registrations_reject_before_any_side_effect(run):
    runner, _, session, _, _, files = run
    requests = [trial(), trial()]
    registrations = [registration(), registration()]
    with pytest.raises(ValueError):
        submit(run, requests, registrations=registrations)
    assert not session.jobs and not (files.path.parent / "strategies.json").exists()
    assert not runner._audit_root.exists()


def test_short_profiles_dispatch_first_and_response_keeps_original_order(run):
    runner, _, _, turn_id, jobs, _ = run
    dispatched = []
    original = runner._dispatch

    def dispatch(strategy, config_id, *args, **kwargs):
        dispatched.append(config_id)
        return original(strategy, config_id, *args, **kwargs)

    definition = registration(profiles={name: {"parameters": {"task": 0}, "seed": 0, "timeout_seconds": timeout}
                                        for name, timeout in (("long", 20), ("short", 5), ("medium", 10))})
    with patch.object(runner, "_dispatch", side_effect=dispatch):
        result = submit(run, [trial(config_id=name) for name in ("long", "short", "medium")], registrations=[definition])
    jobs.wait_for_turn(turn_id)
    assert dispatched == ["short", "medium", "long"]
    assert [runner.get(item["experiment_id"])["config_id"] for item in result["experiments"]] == ["long", "short", "medium"]


def test_strategy_only_requests_get_generated_ids_and_preserve_original_request(run):
    runner, scene, session, turn_id, jobs, files = run
    context = SceneToolContext(workspace=files, session=session, experiments=runner, scene=scene, deadline=monotonic() + 30)
    tool = ExperimentRunTool()
    item_schema = tool.definition(context).parameters["properties"]["experiments"]["items"]
    assert item_schema["required"] == ["strategy_id"]
    assert "request_id" not in item_schema["properties"]
    arguments = {"experiments": [{"strategy_id": "marginal_greedy"}, {"strategy_id": "marginal_greedy"}]}
    first = tool.execute(arguments, context)
    second = tool.execute(arguments, context)
    jobs.wait_for_turn(turn_id)
    submissions = first["experiments"] + second["experiments"]
    assert len({item["request_id"] for item in submissions}) == 4
    assert len({item["experiment_id"] for item in submissions}) == 4
    assert arguments == {"experiments": [{"strategy_id": "marginal_greedy"}, {"strategy_id": "marginal_greedy"}]}
    for batch in (first, second):
        saved = json.loads(Path(batch["request_ref"]).read_text())
        assert saved["experiments"] == arguments["experiments"]
        assert saved["request_ids"] == [item["request_id"] for item in batch["experiments"]]
        for item in batch["experiments"]:
            result = runner.get(item["experiment_id"])
            assert result["valid"] and result["config_id"] == "default"
            assert result["provenance"]["request_id"] == item["request_id"]
            assert json.loads(result["provenance"]["request"]) == {"strategy_id": "marginal_greedy"}


def test_caller_supplied_request_id_is_rejected_before_side_effects(run):
    runner, scene, session, turn_id, _, files = run
    context = SceneToolContext(workspace=files, session=session, experiments=runner, scene=scene, deadline=monotonic() + 30)
    request = {"strategy_id": "marginal_greedy", "request_id": "caller-assigned"}
    with pytest.raises(ValueError, match="request_id"):
        ExperimentRunTool().execute({"experiments": [request]}, context)
    with pytest.raises(ValueError, match="request_id"):
        runner.submit_batch([request], scene, turn_id, deadline=monotonic() + 30)
    assert not session.jobs and not runner._audit_root.exists()


def test_strategy_without_named_default_requires_configuration_and_other_items_continue(run):
    runner, scene, session, turn_id, jobs, files = run
    context = SceneToolContext(workspace=files, session=session, experiments=runner, scene=scene, deadline=monotonic() + 30)
    batch = ExperimentRunTool().execute({"experiments": [
        {"strategy_id": "hungarian_local_search"},
        {"strategy_id": "hungarian_local_search", "config_id": "fast"},
    ]}, context)
    rejected, submitted = batch["experiments"]
    assert rejected["status"] == "rejected"
    assert "Available configurations: fast, thorough" in rejected["error"]
    jobs.wait_for_turn(turn_id)
    assert runner.get(submitted["experiment_id"])["valid"]


def test_process_start_failure_never_runs_solver(run):
    runner, _, _, turn_id, jobs, files = run
    marker = files.path / "executed"
    files.resolve_path("solver.py").write_text(
        f"from pathlib import Path\nPath({str(marker)!r}).touch()\n" + CODE, encoding="utf-8",
    )
    with patch("agent_core.execution.process.subprocess.Popen", side_effect=OSError("process unavailable")):
        batch = submit(run, [trial()], registrations=[registration()])
        jobs.wait_for_turn(turn_id)
    assert "experiment_id" in batch["experiments"][0], batch
    result = runner.get(batch["experiments"][0]["experiment_id"])
    assert result["status"] == "failed" and "process unavailable" in result["diagnostic"]["message"]
    assert not marker.exists()


def test_oversized_solver_output_is_rejected_before_loading_spool(run):
    runner, _, _, turn_id, jobs, files = run
    files.resolve_path("solver.py").write_text("import sys; sys.__stdout__.write('x' * 100000)\n" + CODE)
    batch = submit(run, [trial()], registrations=[registration()])
    jobs.wait_for_turn(turn_id)
    result = runner.get(batch["experiments"][0]["experiment_id"])
    assert result["status"] == "failed"
    assert "output exceeded" in result["diagnostic"]["message"]


def test_resource_admission_is_shared_across_batches_and_independent_of_job_threads(run):
    runner, _, _, turn_id, jobs, _ = run
    release, entered_two, entered_third = Event(), Event(), Event()
    lock = Lock()
    active = peak = calls = 0

    def execute(*args, **kwargs):
        nonlocal active, peak, calls
        with lock:
            calls += 1
            active += 1
            peak = max(peak, active)
            if active == 2:
                entered_two.set()
            if active == 3:
                entered_third.set()
        try:
            assert release.wait(5)
            return CommandExecutionResult("solver", 0, json.dumps({"properties": {"status": "passed", "elapsed_seconds": 0},
                                                                    "allocation": [0, 0], "elapsed_seconds": 0,
                                                                    "deadline": {"deadline_compliant": True}, "timings": {}}), "")
        finally:
            with lock:
                active -= 1

    with patch("agent_runtime.experiments.HostCommandExecutor") as executor:
        executor.return_value.execute.side_effect = execute
        try:
            one = submit(run, [trial(), trial()], registrations=[registration()])
            two = submit(run, [trial(), trial()])
            assert entered_two.wait(3)
            assert not entered_third.wait(.1)
        finally:
            release.set()
        jobs.wait_for_turn(turn_id)
    assert calls == 16 and peak == 2
    assert all(runner.get(item["experiment_id"])["valid"] for batch in (one, two) for item in batch["experiments"])


def test_one_solver_failure_or_profile_timeout_does_not_cancel_siblings(run):
    runner, _, _, turn_id, jobs, files = run
    files.resolve_path("solver.py").write_text(
        "from time import sleep\n"
        "def solve(scene, parameters, *, seed, incumbent, deadline, mechanism_enabled):\n"
        "    mode = parameters['mode']\n"
        "    if mode == 'timeout': sleep(60)\n"
        "    if mode == 'error': raise RuntimeError('solver error')\n"
        "    if mode == 'invalid': return [True, 0]\n"
        "    return incumbent.copy()\n"
    )
    modes = ["good", "invalid", "error", "timeout"]
    definition = registration(parameter_schema={
        "type": "object", "properties": {"mode": {"enum": modes}}, "required": ["mode"],
    }, profiles={mode: {"parameters": {"mode": mode}, "seed": 42,
                        "timeout_seconds": 1 if mode == "timeout" else 10} for mode in modes})
    batch = submit(run, [trial(config_id=mode) for mode in modes], registrations=[definition])
    jobs.wait_for_turn(turn_id)
    results = [runner.get(item["experiment_id"]) for item in batch["experiments"]]
    assert [result["status"] for result in results] == ["completed", "failed", "failed", "timed_out"]
    assert results[-1]["diagnostic"]["timed_out_by"] == "profile"
    assert results[0]["valid"] is True and all(result["result_ref"] is None for result in results[1:])


def test_registration_failure_does_not_implicitly_reuse_an_old_version(run):
    runner, _, _, turn_id, jobs, _ = run
    old = runner.strategies.register(registration())
    batch = submit(run, [trial(), trial(version=old["version"])],
                   registrations=[registration(source_path="missing.py")])
    jobs.wait_for_turn(turn_id)
    rejected, explicit = batch["experiments"]
    assert rejected["status"] == "rejected" and "Registration failed" in rejected["error"]
    assert runner.get(explicit["experiment_id"])["valid"]
