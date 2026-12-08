"""Regressions for bounded, evidence-driven experiment and knowledge feedback."""

import json
import sqlite3
from dataclasses import replace
from threading import BoundedSemaphore, Event, Thread
from time import monotonic

import pytest
from jsonschema import Draft202012Validator

from agent_core import JobControlTool, JobManager, Session, ToolExecutionContext, Workspace
from agent_core.turn_control import AgentCancelled, TurnControl
from agent_runtime.experiment_tools import ExperimentRunTool
from agent_runtime.knowledge_tools import KnowledgeExplainTool
from agent_runtime.memory_summarizer import MemorySummarizer
from agent_runtime.scene_tool import SceneToolContext
from rade_tasks.knowledge import KnowledgeService, scene_scope
from rade_tasks.memory.migrations import initialize_database
from rade_tasks.scene import SceneState
from test_memory_summarizer import archive, _add_document, _add_event, _memory, _provider
from test_run_strategies import run, registration
from test_scene_task_runner import scene_run


def test_cross_shape_failure_is_visible_in_current_and_archived_knowledge(run, tmp_path):
    runner, scene, session, turn_id, jobs, files = run
    files.resolve_path("solver.py").write_text(
        "def solve(scene, parameters, *, seed, incumbent, deadline, mechanism_enabled):\n"
        "    from time import monotonic\n"
        "    if monotonic() >= deadline or len(scene.P) < 10: return incumbent.copy()\n"
        "    a = [0] * 50\n"
        "    for i, task in enumerate(a): scene.P[i][task]\n"
        "    return a\n", encoding="utf-8",
    )
    definition = registration(parameter_schema={"type": "object", "additionalProperties": False},
                              profiles={"default": {"parameters": {}, "seed": 0, "timeout_seconds": 10}})
    registered = runner.strategies.register(definition)
    profile = {"strategy_id": "authored", "config_id": "default", "version": registered["version"], "parameters": {}, "seed": 0}
    original = replace(scene, state=SceneState(json.dumps({"P": [[0.5] * 20] * 50, "v": [1] * 20})), digest="original")
    changed = replace(scene, state=SceneState(json.dumps({"P": [[0.5] * 30] * 40, "v": [1] * 30})), digest="changed")
    for current in (original, changed):
        runner.submit("authored", "default", current, turn_id, deadline=monotonic() + 30)
        jobs.wait_for_turn(turn_id)
    database = tmp_path / "knowledge.sqlite3"
    initialize_database(database)
    service = KnowledgeService(database)
    context = SceneToolContext(workspace=files, session=session, experiments=runner, scene=changed, knowledge=service)
    resolved = KnowledgeExplainTool().resolve_profiles(profile, context)
    assert resolved["available"] is True
    assert resolved["validation"] == {"current_scene": "failed", "validated_shapes": [[50, 20]],
                                      "failed_shapes": [[40, 30]], "version_failed_shapes": [[40, 30]],
                                      "generalization": "unverified"}
    # Archive the execution evidence; a new Session must see the same failure.
    with sqlite3.connect(database) as db:
        db.execute("INSERT INTO scene_runs (scene_run_id, session_id) VALUES ('archived', 's')")
        for event in session.journal:
            if event.event_type in {"job_submitted", "job_completed"}:
                _add_event(db, "archived", event.event_type, event.payload)
    fresh = replace(context, session=Session("fresh"))
    assert KnowledgeExplainTool().resolve_profiles(profile, fresh)["validation"] == resolved["validation"]
    # Identical dimensions with different data still require a current-scene experiment.
    untested = replace(fresh, scene=replace(changed, digest="different-data"))
    assert KnowledgeExplainTool().resolve_profiles(profile, untested)["validation"]["current_scene"] == "untested"
    variant = KnowledgeExplainTool().resolve_profiles({**profile, "seed": 1}, fresh)["validation"]
    assert variant["current_scene"] == "untested" and variant["failed_shapes"] == []
    assert variant["version_failed_shapes"] == [[40, 30]]


@pytest.mark.parametrize("explicit_revision", [False, True])
def test_memory_revisions_converge_and_preserve_per_run_evidence(archive, explicit_revision):
    path, ids = archive
    scope = json.dumps({"task_scale": "small", "worker_capacity": "at_least_task_count", "candidate_density": "dense"})
    with sqlite3.connect(path) as db:
        db.execute("UPDATE scene_runs SET scene_scope_json = ?", (scope,))
        other = _add_document(db, "run-b", "scene", '{"P":[[1]],"v":[10]}')
    first = MemorySummarizer(_provider(_memory("raw_document", ids["scene"]))).summarize(path, "run-a")
    memory = _memory("raw_document", other)
    if explicit_revision:
        memory.update(revision_of=first.memory_ids[0], experience_rule="Refined rule with fresh evidence")
    second = MemorySummarizer(_provider(memory)).summarize(path, "run-b")
    assert first.memory_ids == second.memory_ids
    service = KnowledgeService(path)
    current = service.explain(first.memory_ids[0])
    assert current["version"] == 2 and current["source_scene_run_id"] == "run-b"
    assert {ref["source_id"] for ref in current["evidence"]} == {ids["scene"], other}
    historical = service.explain(first.memory_ids[0], version=1)
    assert historical["source_scene_run_id"] == "run-a"
    assert [ref["source_id"] for ref in historical["evidence"]] == [ids["scene"]]
    replay = MemorySummarizer(_provider(memory)).summarize(path, "run-a")
    assert replay.memory_ids == first.memory_ids
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT COUNT(*) FROM memories").fetchone()[0] == 1
        assert db.execute("SELECT COUNT(*) FROM memory_versions").fetchone()[0] == 2


def test_query_uses_partial_matches_scope_terms_and_bounded_payload(archive):
    path, ids = archive
    scene = SceneState('{"P":[[1]],"v":[10]}')
    with sqlite3.connect(path) as db:
        db.execute("UPDATE scene_runs SET scene_scope_json = ?", (json.dumps(scene_scope(scene)),))
    MemorySummarizer(_provider(_memory("raw_document", ids["scene"]))).summarize(path, "run-a")
    service = KnowledgeService(path)
    found = service.search(scene, query="task allocation expected value dense small")["memories"]
    assert len(found) == 1 and found[0]["match_score"] > 0
    assert len(json.dumps(found, ensure_ascii=False)) < 8100
    assert "strategy_profiles" not in found[0]
    assert service.explain(found[0]["memory_id"])["experience_rule"]


def test_many_long_memories_have_a_fixed_query_budget(archive):
    from test_memory_summarizer import _add_run
    path, _ = archive
    scene = SceneState('{"P":[[1]],"v":[10]}')
    for number in range(12):
        run_id = f"long-{number}"
        with sqlite3.connect(path) as db:
            _add_run(db, run_id)
            db.execute("UPDATE scene_runs SET scene_scope_json = ? WHERE scene_run_id = ?",
                       (json.dumps(scene_scope(scene)), run_id))
            document = _add_document(db, run_id, "scene", '{"P":[[1]],"v":[10]}')
        memory = _memory("raw_document", document)
        memory.update(summary="s" * 1200, experience_rule="r" * 1190 + str(number))
        assert MemorySummarizer(_provider(memory)).summarize(path, run_id).status == "completed"
    result = KnowledgeService(path).search(scene, limit=20)["memories"]
    assert 0 < len(result) < 12
    assert len(json.dumps(result, ensure_ascii=False)) <= 8000
    assert len(KnowledgeService(path).explain(result[0]["memory_id"])["experience_rule"]) > 600


def test_resource_wait_uses_profile_budget_without_starting_process(run, monkeypatch):
    runner, scene, _, turn_id, jobs, _ = run
    from unittest.mock import Mock
    slots = BoundedSemaphore(1)
    slots.acquire()
    monkeypatch.setattr("agent_runtime.experiments.EXPERIMENT_SLOTS", slots)
    execute = Mock(side_effect=AssertionError("queued experiment must not execute"))
    monkeypatch.setattr("agent_runtime.experiments.execute_strategy", execute)
    runner.strategies.register(registration(profiles={"default": {"parameters": {"task": 0}, "seed": 42, "timeout_seconds": 1}}))
    started = monotonic()
    try:
        handle = runner.submit("authored", "default", scene, turn_id, deadline=started + 30)
        jobs.wait_for_turn(turn_id)
    finally:
        slots.release()
    result = runner.get(handle["experiment_id"])
    assert result["status"] == "timed_out"
    assert result["diagnostic"]["timed_out_by"] == "profile"
    assert result["diagnostic"]["phase"] == "waiting_for_resources"
    assert result["provenance"]["execution"]["resource_wait_seconds"] >= .8
    assert monotonic() - started < 4
    execute.assert_not_called()


def test_profile_expires_while_thread_pool_is_full(run):
    from agent_runtime.experiments import ExperimentRunner
    runner, scene, session, turn_id, _, files = run
    release, entered = Event(), Event()
    jobs = JobManager(session, max_workers=1)
    def occupy(_job):
        entered.set()
        release.wait(5)
    jobs.submit("shell", "another-turn", occupy, details={})
    assert entered.wait(2)
    queued_runner = ExperimentRunner((), jobs, files)
    queued_runner.strategies.register(registration(profiles={"default": {"parameters": {"task": 0}, "seed": 42, "timeout_seconds": 1}}))
    try:
        started = monotonic()
        handle = queued_runner.submit("authored", "default", scene, turn_id, deadline=started + 30)
        jobs.wait_for_turn(turn_id)
        result = queued_runner.get(handle["experiment_id"])
        assert result["status"] == "timed_out" and result["diagnostic"]["timed_out_by"] == "profile"
        assert result["diagnostic"]["phase"] == "queued"
        assert monotonic() - started < 3
        assert not release.is_set()
        assert not any(event.event_type == "job_started" and event.payload["job_id"] == handle["experiment_id"]
                       for event in session.journal)
    finally:
        release.set()
        jobs.close()


def test_schema_error_does_not_echo_invalid_value(run):
    runner, scene, session, _, _, files = run
    context = SceneToolContext(workspace=files, session=session, experiments=runner, scene=scene, deadline=monotonic() + 30)
    with pytest.raises(ValueError) as raised:
        ExperimentRunTool().execute({"experiments": "PRIVATE_PAYLOAD" * 1000}, context)
    assert "experiments" in str(raised.value) and "type" in str(raised.value)
    assert "PRIVATE_PAYLOAD" not in str(raised.value) and len(str(raised.value)) < 400


def test_job_get_waits_for_terminal_and_retains_automatic_delivery(tmp_path):
    session = Session("s")
    jobs = JobManager(session)
    release = Event()
    context = ToolExecutionContext(workspace=Workspace(tmp_path), session=session, jobs=jobs)
    results = []
    handle = jobs.submit("shell", "turn", lambda job: release.wait(5), details={})
    waiting = Thread(target=lambda: results.append(JobControlTool().execute({"action": "get", "job_id": handle.job_id}, context)))
    waiting.start()
    try:
        waiting.join(.15)
        assert waiting.is_alive() and not results
        release.set()
        waiting.join(2)
        assert results[0]["job"]["status"] == "completed"
        assert any(update.terminal for update in jobs.drain_updates("turn"))
    finally:
        release.set()
        waiting.join(2)
        jobs.close()


def test_job_wait_respects_turn_cancellation(tmp_path):
    session = Session("s")
    jobs = JobManager(session)
    release = Event()
    control = TurnControl()
    context = ToolExecutionContext(workspace=Workspace(tmp_path), session=session, jobs=jobs, cancellation=control)
    handle = jobs.submit("shell", "turn", lambda job: release.wait(5), details={})
    control.cancel()
    try:
        with pytest.raises(AgentCancelled):
            JobControlTool().execute({"action": "get", "job_id": handle.job_id}, context)
    finally:
        release.set()
        jobs.close()


def test_job_wait_yields_for_steering_without_consuming_it(tmp_path):
    session = Session("s")
    jobs = JobManager(session)
    release = Event()
    control = TurnControl()
    context = ToolExecutionContext(workspace=Workspace(tmp_path), session=session, jobs=jobs, cancellation=control)
    handle = jobs.submit("shell", "turn", lambda job: release.wait(5), details={})
    assert control.steer("steer", "Change approach")
    try:
        result = JobControlTool().execute({"action": "get", "job_id": handle.job_id}, context)
        assert result["wait_interrupted_by"] == "steering"
        assert result["job"]["status"] in {"submitted", "running"}
        assert control.drain_steering()[0].text == "Change approach"
    finally:
        release.set()
        jobs.close()


def test_plan_schema_expresses_outcome_invariant(tmp_path):
    from agent_core import UpdatePlanTool
    schema = UpdatePlanTool().definition(None).parameters
    validator = Draft202012Validator(schema)
    for status in ("pending", "in_progress", "completed", "blocked"):
        errors = list(validator.iter_errors({"goal": "g", "steps": [{"id": "s", "title": "t", "status": status, "outcome": "result"}]}))
        assert bool(errors) == (status in {"pending", "in_progress"})


def test_expired_scene_with_delivery_keeps_measured_facts_without_model_extraction(scene_run):
    from agent_core import AgentRunResult
    run = scene_run
    def reflect(*_args, **_kwargs):
        run.clock.now += 5
        return AgentRunResult("done")
    run.plane.agent.run.side_effect = reflect
    outcome = run.run()
    assert outcome.task["status"] == "timed_out" and outcome.task["output_path"]
    assert outcome.task["experience"]["status"] == "completed"
    assert len(outcome.task["experience"]["memory_ids"]) == 1
    run.plane.scene_memory.summarize.assert_not_called()
    memory = KnowledgeService(run.root / "knowledge.sqlite3").explain(outcome.task["experience"]["memory_ids"][0])
    assert memory["status"] == "candidate" and "17.0" in memory["summary"]
    assert memory["strategy_profiles"][0]["strategy_id"] == "hungarian_local_search"


def test_model_summary_is_not_in_scene_delivery_path(scene_run):
    from agent_core import AgentRunResult
    from types import SimpleNamespace
    run = scene_run
    run.plane.provider = SimpleNamespace(model_name="fake")
    run.plane.agent.run.return_value = AgentRunResult("done")
    def expire(_database, _task_id, *, check_cancelled):
        run.clock.now += 60
        check_cancelled()
    run.plane.scene_memory.summarize.side_effect = expire
    outcome = run.run()
    assert outcome.task["status"] == "completed"
    assert outcome.task["experience"]["status"] == "completed"
    run.plane.scene_memory.summarize.assert_not_called()
    assert outcome.task["elapsed_seconds"] == outcome.task["solving_elapsed_seconds"]
    assert outcome.task["experience"]["memory_ids"]


def test_regression_feedback_is_explicit(run):
    runner, scene, _, turn_id, jobs, _ = run
    baseline = runner.submit("global_marginal_greedy", "default", scene, turn_id, deadline=monotonic() + 30)["experiment_id"]
    jobs.wait_for_turn(turn_id)
    candidate = runner.submit("marginal_greedy", "default", scene, turn_id, deadline=monotonic() + 30, baseline_experiment_id=baseline)["experiment_id"]
    jobs.wait_for_turn(turn_id)
    comparison = runner.get(candidate, baseline)["comparison"]
    assert comparison["expected_value_delta"] == -7
    assert comparison["below_baseline"] is True and comparison["expected_value_effect"] == "regressed"
