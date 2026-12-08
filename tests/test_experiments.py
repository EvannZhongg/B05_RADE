import json
import os
import sqlite3
import tempfile
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from time import monotonic, sleep
from unittest.mock import patch

import pytest

from agent_core import JsonlSessionStore, JobManager, LLMResponse, Session, ToolCall, Workspace
from agent_core.execution import CommandExecutionResult
from agent_runtime.config import SceneTaskConfig
from agent_runtime.experiments import ExperimentRunner
from agent_runtime.scene_input import prepare_scene_input
from rade_tasks.algorithms.base import Strategy, StrategyProfile
from rade_tasks.algorithms.implementations.marginal_greedy import solve
from rade_tasks.algorithms.builtin import BUILTIN_STRATEGIES
from rade_tasks.algorithms.registry import StrategyRegistry
from rade_tasks.knowledge import KnowledgeService, ReflectionProposal, ReflectionSource
from rade_tasks.results import select_result
from rade_tasks.scene import SceneState
from tests.bridge_fixtures import BridgeTestCase, background_results, emitted, open_session_message
from test_memory_summarizer import _memory


@pytest.fixture
def strategy(tmp_path, monkeypatch):
    (tmp_path / "test_experiment_solver.py").write_text(
        "from pathlib import Path\n"
        "from time import sleep\n"
        "def solve(scene, parameters, *, seed):\n"
        "    assert scene.P == ((0.8, 0.7), (1, 0)) and scene.v in ((10, 10), (10, 9))\n"
        "    assert seed == 42\n"
        "    mode = parameters['mode']\n"
        "    if mode in ('timeout', 'cancel'):\n"
        f"        Path({str(tmp_path / 'test_experiment_solver.started')!r}).touch()\n"
        "        sleep(60)\n"
        "    if mode == 'error':\n"
        "        raise RuntimeError('solver error')\n"
        "    return [{'baseline': 0, 'candidate': 1, 'invalid': True}[mode], 0]\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("PYTHONPATH", str(tmp_path), prepend=os.pathsep)
    return Strategy(
        strategy_id="fixture",
        version="1.2.3",
        description="Test the experiment lifecycle",
        entrypoint="test_experiment_solver:solve",
        parameter_schema={
            "type": "object",
            "properties": {"mode": {"enum": ["baseline", "candidate", "invalid", "timeout", "cancel", "error"]}},
            "required": ["mode"],
            "additionalProperties": False,
        },
        profiles={
            mode: StrategyProfile({"mode": mode}, seed=42, timeout_seconds=1 if mode == "timeout" else 10)
            for mode in ("baseline", "candidate", "invalid", "timeout", "cancel", "error")
        },
    )


@pytest.fixture
def experiment_run(tmp_path, strategy):
    store = JsonlSessionStore(tmp_path / "runs")
    run_directory = store.session_directory("run")
    files_path = run_directory / "files"
    files_path.mkdir(parents=True)
    files = Workspace(files_path)
    source = tmp_path / "scene1_0_2_2.json"
    source.write_text('{"P":[[0.8,0.7],[1,0]],"v":[10,10]}', encoding="utf-8")
    with store.open_journal("run") as sink:
        session = Session("run")
        session.attach_journal_sink(sink)
        turn_id = session.begin_turn("scene")
        jobs = JobManager(session)
        try:
            runner = ExperimentRunner((strategy,), jobs, files)
            scene = prepare_scene_input(tmp_path, source.name, files)
            yield runner, scene, turn_id, jobs, files, monotonic() + 60
        finally:
            jobs.close()


@pytest.mark.parametrize(
    ("mode", "status", "diagnostic"),
    [("invalid", "invalid", "task index"), ("timeout", "timed_out", "Exceeded"), ("error", "failed", "solver error")],
)
def test_invalid_results_and_process_errors_are_recorded(experiment_run, mode, status, diagnostic):
    runner, scene, turn_id, jobs, files, deadline = experiment_run
    experiment_id = runner.submit("fixture", mode, scene, turn_id, deadline=deadline)["experiment_id"]
    jobs.wait_for_turn(turn_id)
    result = runner.get(experiment_id)
    assert result["status"] == status, result
    assert result["valid"] is (False if status == "invalid" else None)
    assert diagnostic.casefold() in result["diagnostic"]["message"].casefold()
    if mode == "timeout":
        assert result["diagnostic"]["timed_out_by"] == "profile"
        assert result["diagnostic"]["profile_timeout_seconds"] == 1
        assert result["diagnostic"]["budget_remaining_seconds"] > 1
    elif mode == "invalid":
        assert result["diagnostic"]["errors"][0]["worker_index"] == 0
    assert result["elapsed_seconds"] > 0
    assert result["solver_elapsed_seconds"] > 0
    assert result["result_ref"] is None
    assert not list((files.path / "experiments").rglob("allocation.json"))
    feedback = next(update.output for update in jobs.drain_updates(turn_id)
                    if update.job_id == experiment_id and update.status == "completed")
    assert feedback["status"] == status
    assert feedback["diagnostic"] == result["diagnostic"]
    assert feedback["metrics"] is None and feedback["result_ref"] is None
    assert "task_metrics" not in feedback


def test_discovery_and_submission_validate_profiles(experiment_run):
    runner, scene, turn_id, jobs, _, deadline = experiment_run
    strategy, = runner.strategies.registry.discover()
    assert strategy["version"] == "1.2.3"
    assert "enum" in strategy["parameter_schema"]["properties"]["mode"]
    assert {config["config_id"] for config in strategy["configs"]} == {
        "baseline", "candidate", "invalid", "timeout", "cancel", "error",
    }
    for strategy_id, config_id, error in (
        ("missing", "baseline", "Unknown strategy_id"),
        ("fixture", "missing", "Unknown config_id"),
    ):
        with pytest.raises(ValueError, match=error):
            runner.submit(strategy_id, config_id, scene, turn_id, deadline=deadline)
    assert jobs.drain_updates(turn_id) == ()


def test_parameter_overrides_merge_with_profile_without_mutating_defaults():
    registry = StrategyRegistry(BUILTIN_STRATEGIES, max_timeout_seconds=3600)
    strategy, profile = registry.resolve(
        "hungarian_local_search", "fast", parameters={"restarts": 8}, seed=123,
    )
    assert profile.parameters == {"budget_seconds": 2, "restarts": 8}
    assert profile.seed == 123 and profile.timeout_seconds == 5
    profile.parameters["budget_seconds"] = 1
    assert strategy.profiles["fast"].parameters == {"budget_seconds": 2, "restarts": 4}
    assert registry.resolve("hungarian_local_search", "fast")[1].seed == 0


@pytest.mark.parametrize("parameters", [
    {"budget_seconds": 0}, {"budget_seconds": float("nan")}, {"budget_seconds": float("inf")},
    {"restarts": -1}, {"restarts": 1.5}, {"restarts": True},
])
def test_local_search_override_schema_and_finite_json_are_enforced(parameters):
    registry = StrategyRegistry(BUILTIN_STRATEGIES, max_timeout_seconds=3600)
    with pytest.raises(ValueError):
        registry.resolve("hungarian_local_search", "fast", parameters=parameters)


@pytest.mark.parametrize("overrides", [
    {"parameters": {"mode": "unknown"}}, {"parameters": {"unexpected": 1}},
    {"parameters": []}, {"parameters": {"mode": float("nan")}},
    {"seed": True}, {"seed": -1}, {"seed": 1.0},
])
def test_invalid_overrides_never_submit_a_job(experiment_run, overrides):
    runner, scene, turn_id, jobs, _, deadline = experiment_run
    with pytest.raises(ValueError):
        runner.submit("fixture", "baseline", scene, turn_id, deadline=deadline, **overrides)
    assert jobs.drain_updates(turn_id) == ()


def test_overridden_parameters_and_seed_reach_the_worker(experiment_run, strategy):
    _, scene, turn_id, jobs, files, deadline = experiment_run
    strategy = replace(strategy, profiles={"default": StrategyProfile({"mode": "baseline"}, 0, 10)})
    runner = ExperimentRunner((strategy,), jobs, files)
    parameters = {"mode": "candidate"}
    experiment_id = runner.submit(
        "fixture", "default", scene, turn_id, deadline=deadline, parameters=parameters, seed=42,
    )["experiment_id"]
    parameters["mode"] = "invalid"
    jobs.wait_for_turn(turn_id)
    result = runner.get(experiment_id)
    assert result["valid"] is True, result
    assert result["parameters"] == {"mode": "candidate"} and result["seed"] == 42
    assert result["metrics"]["expected_value"] == 17
    assert strategy.profiles["default"].seed == 0


def test_can_cancel_a_running_solver(experiment_run, tmp_path):
    runner, scene, turn_id, jobs, files, deadline = experiment_run
    experiment_id = runner.submit("fixture", "cancel", scene, turn_id, deadline=deadline)["experiment_id"]
    started = tmp_path / "test_experiment_solver.started"
    deadline = monotonic() + 5
    while not started.is_file() and monotonic() < deadline:
        sleep(0.01)
    assert started.is_file()
    running = runner.get(experiment_id)
    assert running["status"] == "running"
    assert running["valid"] is None
    assert running["result_ref"] is None
    jobs.cancel_and_discard(turn_id)
    result = runner.get(experiment_id)
    assert result["status"] == "cancelled"
    assert result["result_ref"] is None
    assert not list((files.path / "experiments").rglob("allocation.json"))


def test_comparison_rejects_different_source_snapshots(experiment_run, tmp_path):
    runner, scene, turn_id, jobs, files, deadline = experiment_run
    baseline = runner.submit("fixture", "baseline", scene, turn_id, deadline=deadline)["experiment_id"]
    source = tmp_path / "scene1_0_2_2.json"
    source.write_text(source.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    changed = prepare_scene_input(tmp_path, source.name, files)
    with pytest.raises(ValueError, match="same scene snapshot"):
        runner.submit("fixture", "candidate", changed, turn_id, deadline=deadline,
                      baseline_experiment_id=baseline)
    candidate = runner.submit("fixture", "candidate", changed, turn_id, deadline=deadline)["experiment_id"]
    jobs.wait_for_turn(turn_id)
    with pytest.raises(ValueError, match="same scene snapshot"):
        runner.get(candidate, baseline)


def test_invalid_experiment_cannot_be_used_as_a_submission_baseline(experiment_run):
    runner, scene, turn_id, jobs, _, deadline = experiment_run
    baseline = runner.submit("fixture", "invalid", scene, turn_id, deadline=deadline)["experiment_id"]
    jobs.wait_for_turn(turn_id)
    with pytest.raises(ValueError, match="completed valid experiment"):
        runner.submit("fixture", "candidate", scene, turn_id, deadline=deadline,
                      baseline_experiment_id=baseline)
    assert len(jobs.drain_updates(turn_id)) == 3


def test_marginal_greedy_accounts_for_previous_assignments_and_breaks_ties_by_task_index():
    scene = SceneState('{"P":[[0.5,0.5,1],[0.5,0.5,1],[0,0,1]],"v":[10,10,-1]}').snapshot
    assert solve(scene, {}, seed=0) == [0, 1, 0]


def test_builtin_baseline_is_discoverable_and_runs_in_the_worker(experiment_run):
    _, scene, turn_id, jobs, files, deadline = experiment_run
    runner = ExperimentRunner(BUILTIN_STRATEGIES, jobs, files)
    strategy = next(item for item in runner.strategies.registry.discover()
                    if item["strategy_id"] == SceneTaskConfig().baseline_strategy_id)
    assert strategy["strategy_id"] == "multi_round_hungarian"
    profile = strategy["configs"][0]
    assert profile["config_id"] == "default"

    experiment_id = runner.submit(
        strategy["strategy_id"], profile["config_id"], scene, turn_id, deadline=deadline,
    )["experiment_id"]
    jobs.wait_for_turn(turn_id)
    result = runner.get(experiment_id)
    assert result["valid"] is True, result
    assert result["metrics"]["expected_value"] == 17.0
    allocation = json.loads((files.path / result["result_ref"]).read_text(encoding="utf-8"))
    assert allocation == {"allocation": [1, 0]}


def test_hungarian_local_improvement_is_compared_adopted_and_retained_as_knowledge(experiment_run, tmp_path):
    _, _, turn_id, jobs, files, deadline = experiment_run
    path = tmp_path / "scene1_0_5_3.json"
    path.write_text(json.dumps({
        "P": [[.8, 1, .5], [.5, .2, .2], [0, .5, 1], [.8, 1, 0], [.5, 1, 1]],
        "v": [10, 10, 10],
    }), encoding="utf-8")
    scene = prepare_scene_input(tmp_path, path.name, files)
    runner = ExperimentRunner(BUILTIN_STRATEGIES, jobs, files)
    baseline_id = runner.submit(
        SceneTaskConfig().baseline_strategy_id, "default", scene, turn_id, deadline=deadline,
    )["experiment_id"]
    candidate_id = runner.submit(
        "hungarian_local_search", "fast", scene, turn_id, deadline=deadline,
    )["experiment_id"]
    jobs.wait_for_turn(turn_id)
    comparison = runner.get(candidate_id, baseline_id)
    assert comparison["valid"] is True, comparison
    assert comparison["comparison"]["baseline_expected_value"] == pytest.approx(29.5)
    assert comparison["comparison"]["expected_value_delta"] >= .3 - 1e-10
    selected = select_result(scene.state.snapshot, runner.allocations(scene, [baseline_id, candidate_id]))
    assert selected.experiment_id == candidate_id
    assert json.loads(selected.to_json())["results"] == [task + 1 for task in runner.evidence(candidate_id)[1]]
    service = KnowledgeService(tmp_path / "knowledge.sqlite3")
    reflection = service.propose(
        ReflectionProposal(
            "Pair swaps can escape a matching solution with no improving single relocation.",
            "The verified local search improved the matching seed.",
            baseline_id, candidate_id, "improved",
        ),
        ReflectionSource("run", turn_id, scene.filename, scene.digest, scene.source_path),
        scene.state, runner.evidence,
    )
    assert reflection["status"] == "verified", reflection
    knowledge, = service.search(scene.state)["knowledge"]
    assert {knowledge[key]["strategy_id"] for key in ("reference", "alternative")} == {
        "multi_round_hungarian", "hungarian_local_search",
    }


def test_solver_uses_remaining_budget_when_its_job_starts(experiment_run):
    runner, scene, turn_id, jobs, _, _ = experiment_run
    start = monotonic()
    with (
        patch("agent_runtime.experiments.monotonic", return_value=start + 4.75),
        patch("agent_runtime.experiments.HostCommandExecutor") as executor,
    ):
        executor.return_value.execute.return_value = CommandExecutionResult(
            "solver", -1, "", "", timed_out=True,
        )
        active = runner.submit("fixture", "cancel", scene, turn_id, deadline=start + 5)
        expired = runner.submit("fixture", "cancel", scene, turn_id, deadline=start + 4)
        jobs.wait_for_turn(turn_id)

    assert executor.return_value.execute.call_count == 1
    assert executor.return_value.execute.call_args.args[1] == 0.25
    assert runner.get(active["experiment_id"])["status"] == "timed_out"
    assert runner.get(expired["experiment_id"])["status"] == "timed_out"
    assert {k: v for k, v in runner.get(active["experiment_id"])["diagnostic"].items() if k != "diagnostic_ref"} == {
        "code": "solver_timeout", "message": "Exceeded 0.25 seconds",
        "profile_timeout_seconds": 10, "budget_remaining_seconds": .25, "timed_out_by": "budget",
        "stage_timeout_seconds": .25,
        "phase": "executing",
        "execution_stage": "builtin",
    }
    assert runner.get(expired["experiment_id"])["diagnostic"]["budget_remaining_seconds"] == 0


def test_500_task_feedback_is_bounded_and_full_metrics_survive_restore(experiment_run, tmp_path, monkeypatch):
    runner, _, turn_id, jobs, files, deadline = experiment_run
    probabilities = [[0.0] * 500 for _ in range(20)]
    for worker, row in enumerate(probabilities):
        row[worker], row[worker + 20] = .5, .9
    (tmp_path / "scene1_0_20_500.json").write_text(json.dumps({"P": probabilities, "v": [10] * 500}), encoding="utf-8")
    scene = prepare_scene_input(tmp_path, "scene1_0_20_500.json", files)
    (tmp_path / "large_projection_solver.py").write_text(
        'def solve(scene, parameters, *, seed):\n'
        '    return [i + parameters["offset"] for i in range(len(scene.P))]\n', encoding="utf-8",
    )
    monkeypatch.setenv("PYTHONPATH", str(tmp_path), prepend=os.pathsep)
    runner.strategies.registry.register(Strategy(
        strategy_id="large", version="1", description="Feedback projection fixture",
        entrypoint="large_projection_solver:solve",
        parameter_schema={"type": "object", "properties": {"offset": {"type": "integer"}},
                          "required": ["offset"], "additionalProperties": False},
        profiles={"default": StrategyProfile({"offset": 0}, seed=0, timeout_seconds=10)},
    ))
    baseline_id = runner.submit("large", "default", scene, turn_id, deadline=deadline)["experiment_id"]
    jobs.wait_for_turn(turn_id)
    candidate_id = runner.submit("large", "default", scene, turn_id, deadline=deadline,
                                 parameters={"offset": 20}, baseline_experiment_id=baseline_id)["experiment_id"]
    jobs.wait_for_turn(turn_id)
    feedback = next(update.output for update in jobs.drain_updates(turn_id)
                    if update.job_id == candidate_id and update.status == "completed")
    assert feedback["valid"] is True and feedback["metrics"]["expected_value"] == 180
    assert "task_metrics" not in feedback and "next" not in feedback
    comparison = feedback["comparison"]
    assert comparison["expected_value_delta"] == 80
    assert comparison["improved_task_count"] == comparison["regressed_task_count"] == 20
    assert comparison["unchanged_task_count"] == 460
    assert len(comparison["top_improvements"]) == len(comparison["top_regressions"]) == 5
    assert comparison["top_regressions"][0]["expected_value_delta"] < 0
    assert "task_deltas" not in comparison
    assert len(json.dumps(feedback)) < 7000
    assert len(jobs.get(candidate_id).result_summary["task_metrics"]) == 500
    restored = JsonlSessionStore(files.path.parent.parent).load("run")
    restored_jobs = JobManager(restored)
    try:
        restored_runner = ExperimentRunner((), restored_jobs, files)
        diagnostic = restored_runner.get(candidate_id, baseline_id)
        assert len(diagnostic["comparison"]["task_deltas"]) == 500
        assert len(restored_jobs.get(candidate_id).result_summary["task_metrics"]) == 500
    finally:
        restored_jobs.close()


class TestExperimentBridge(BridgeTestCase):
    @pytest.fixture(autouse=True)
    def solver(self, strategy):
        self.strategy = strategy
        with patch("agent_runtime.scene_task_runner.upper_bound", return_value={"value": 100.0}):
            yield

    def test_scene_tools_submit_evaluate_compare_and_restore(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        bridge, stdout = self.make_bridge([], root)
        message = open_session_message(root, agent_config={
            "max_same_tool_calls": 5,
            "output_reserve_tokens": 100,
            "scratch_workspace_root": str(root / "scratch"),
            "scene_task": {"baseline_strategy_id": "marginal_greedy"},
            "main_agent": {"tools": {"read_file": True}},
        })
        bridge.open_session(message)
        inputs = root / "input"
        inputs.mkdir(exist_ok=True)
        source = inputs / "scene1_0_2_2.json"
        source.write_text('{"P":[[0.8,0.7],[1,0]],"v":[10,10]}', encoding="utf-8")

        def respond(request, *_):
            if not request.tools:
                evidence = json.loads(request.messages[0].content)["evidence"]
                document = next(item for item in evidence if item["evidence_type"] == "reflection")
                return LLMResponse(json.dumps({"memories": [_memory("raw_document", document["source_id"])]}))
            names = {tool.name for tool in request.tools}
            self.assertNotIn("remember", names)
            self.assertTrue({
                "algorithm_write", "algorithm_edit", "experiment_run", "read_file",
                "knowledge_query", "reflection_propose", "knowledge_explain",
            } <= names)
            assert not {"strategy_list", "strategy_register", "experiment_get"} & names
            session = bridge.host.sessions.session
            prompt = json.loads(session.items[0].content)
            assert [strategy["strategy_id"] for strategy in prompt["strategies"]] == [
                *(strategy.strategy_id for strategy in BUILTIN_STRATEGIES), "fixture",
            ]
            results = {
                item.tool_call_id: json.loads(item.content)["output"]
                for item in bridge.host.sessions.session.items if item.role == "tool"
            }
            if "query" not in results:
                return LLMResponse(content=None, tool_calls=(ToolCall("query", "knowledge_query", {}),))
            assert results["query"]["knowledge"] == []
            if "baseline" not in results:
                source.unlink()
                return LLMResponse(content=None, tool_calls=(ToolCall(
                    "baseline", "experiment_run", {"experiments": [
                        {"strategy_id": "fixture", "config_id": "baseline"}]},
                ),))
            baseline_id = results["baseline"]["experiments"][0]["experiment_id"]
            feedback = background_results(session)
            if baseline_id not in feedback:
                return LLMResponse(content="Waiting for baseline")
            if "candidate" not in results:
                assert feedback[baseline_id]["metrics"]["expected_value"] == 10
                return LLMResponse(content=None, tool_calls=(ToolCall(
                    "candidate", "experiment_run", {"experiments": [{
                        "strategy_id": "fixture", "config_id": "baseline",
                        "parameters": {"mode": "candidate"}, "seed": 42,
                        "baseline_experiment_id": baseline_id,
                    }]},
                ),))
            if "reflection" in results:
                return LLMResponse(content="Evaluated")
            if "read-allocation" in results:
                return LLMResponse(content=None, tool_calls=(ToolCall("reflection", "reflection_propose", {
                    "hypothesis": "Different assignments could improve expected value.",
                    "conclusion": "The candidate profile improved expected value by 7.",
                    "reference_experiment_id": results["baseline"]["experiments"][0]["experiment_id"],
                    "experiment_id": results["candidate"]["experiments"][0]["experiment_id"],
                    "expected_value_effect": "improved",
                }),))
            candidate_id = results["candidate"]["experiments"][0]["experiment_id"]
            if candidate_id in feedback:
                return LLMResponse(content=None, tool_calls=(ToolCall(
                    "read-allocation", "read_file", {"path": feedback[candidate_id]["result_ref"]},
                ),))
            return LLMResponse(content="Waiting for candidate")

        with (patch("agent_runtime.plane_manager.BUILTIN_STRATEGIES", (*BUILTIN_STRATEGIES, self.strategy)),
              patch("agent_runtime.scene_search.SceneSearch.MIN_GAIN_FRACTION", -1)):
            plane = bridge.host.planes.ensure(bridge.host.sessions)
            with (
                patch.object(plane.provider, "count_input_tokens", return_value=1),
                patch.object(plane.provider, "stream_cancellable", side_effect=respond),
            ):
                bridge.run_scene_task({"turn_id": "scene", "scene_input": source.name, "mode": "rethink"})

        events = emitted(stdout)
        assert events[-1]["type"] == "scene_task_completed", events[-1]
        session = bridge.host.sessions.session
        results = {
            item.tool_call_id: json.loads(item.content)["output"]
            for item in session.items if item.role == "tool"
        }
        assert results["candidate"]["experiments"][0] == {
            "request_id": results["candidate"]["experiments"][0]["request_id"],
            "experiment_id": results["candidate"]["experiments"][0]["experiment_id"], "status": "submitted", "elapsed_seconds": 0.0,
        }
        comparison = background_results(session)[results["candidate"]["experiments"][0]["experiment_id"]]
        assert comparison["valid"] is True
        assert comparison["seed"] == 42
        assert comparison["version"] == "1.2.3"
        assert comparison["parameters"] == {"mode": "candidate"}
        assert comparison["config_id"] == "baseline"
        assert comparison["metrics"] == {
            "expected_value": 17.0, "total_value": 20, "assigned_workers": 2,
            "unassigned_workers": 0, "covered_tasks": 2,
            "weakest_tasks": [
                {"task_index": 1, "value": 10, "assigned_workers": 1, "candidate_workers": 1,
                 "success_probability": .7, "expected_value": 7.0},
                {"task_index": 0, "value": 10, "assigned_workers": 1, "candidate_workers": 2,
                 "success_probability": 1.0, "expected_value": 10.0},
            ],
        }
        assert comparison["comparison"]["baseline_expected_value"] == 10.0
        assert comparison["comparison"]["expected_value_delta"] == 7.0
        assert comparison["comparison"]["improved_task_count"] == 1
        assert comparison["comparison"]["unchanged_task_count"] == 1
        assert comparison["comparison"]["top_improvements"] == [
            {"task_index": 1, "baseline_expected_value": 0.0, "expected_value": 7.0,
             "expected_value_delta": 7.0, "assigned_workers_delta": 1},
        ]
        result_ref = comparison["result_ref"]
        assert result_ref.startswith("experiments/")
        assert json.loads((plane.files.path / result_ref).read_text(encoding="utf-8")) == {"allocation": [1, 0]}
        assert not (plane.files.path.parent / "experiments").exists()
        assert results["read-allocation"]["path"] == result_ref
        assert '1| {"allocation": [1, 0]}' in results["read-allocation"]["content"]
        result = events[-1]["task"]
        assert result["status"] == "completed"
        assert result["baseline_expected_value"] == 10.0
        assert result["expected_value"] == 17.0
        assert result["experiment_id"] == json.loads(session.items[0].content)["initial_fast"]["experiment_id"]
        reflection = results["reflection"]
        assert reflection["status"] == "verified"
        assert reflection["source"] == {
            "session_id": session.session_id, "task_id": result["task_id"], "filename": source.name,
            "scene_digest": result["scene_digest"],
            "source_path": json.loads(session.items[0].content)["source_path"],
        }
        assert reflection["evidence"][1]["experiment_id"] == results["candidate"]["experiments"][0]["experiment_id"]
        output_path = root / "output" / "rethink" / source.name
        assert Path(result["output_path"]) == output_path
        assert json.loads(output_path.read_text(encoding="utf-8")) == {"results": [2, 1]}

        restored = bridge.host.sessions.store.load(session.session_id)
        assert next(event.payload for event in reversed(restored.journal)
                    if event.event_type == "application_scene_task") == result
        assert restored.journal[-1].event_type == "application_scene_task"
        assert not any(event.event_type == "memory_completed" for event in restored.journal)
        assert result["experience"]["memory_ids"]
        assert restored.journal[-1].payload["status"] == "completed"
        jobs = JobManager(restored)
        self.addCleanup(jobs.close)
        runner = ExperimentRunner((), jobs, plane.files)
        restored_result = runner.get(results["candidate"]["experiments"][0]["experiment_id"], results["baseline"]["experiments"][0]["experiment_id"])
        assert restored_result["metrics"] == comparison["metrics"]
        assert len(restored_result["comparison"]["task_deltas"]) == 2
        assert len(jobs.get(results["candidate"]["experiments"][0]["experiment_id"]).result_summary["task_metrics"]) == 2

        second_source = inputs / "scene1_1_2_2.json"
        second_source.write_text('{"P":[[0.8,0.7],[1,0]],"v":[10,9]}', encoding="utf-8")
        other_bridge, other_stdout = self.make_bridge([], root)
        other_bridge.open_session(message)
        other_session = other_bridge.host.sessions.session
        assert other_session.session_id != session.session_id

        def reuse_knowledge(_request, *_):
            if not _request.tools:
                return LLMResponse('{"memories":[]}')
            results = {
                item.tool_call_id: json.loads(item.content)["output"]
                for item in other_session.items if item.role == "tool"
            }
            if "query" not in results:
                return LLMResponse(content=None, tool_calls=(ToolCall("query", "knowledge_query", {}),))
            knowledge, = results["query"]["knowledge"]
            assert knowledge["knowledge_id"] == reflection["knowledge_id"]
            memory = next(item for item in results["query"]["memories"] if item["title"] == "Observed strategy")
            assert memory["status"] == "candidate"
            if "memory-explain" not in results:
                return LLMResponse(tool_calls=(ToolCall(
                    "memory-explain", "knowledge_explain", {"id": memory["memory_id"]},
                ),), content=None)
            assert results["memory-explain"]["source_scene_run_id"] == result["task_id"]
            assert results["memory-explain"]["evidence"][0]["available"] is True
            if "explain" not in results:
                return LLMResponse(content=None, tool_calls=(ToolCall(
                    "explain", "knowledge_explain", {"id": knowledge["knowledge_id"], "version": 1},
                ),))
            expected = {**reflection, "evidence": [
                {**item, "profile": {**item["profile"], "available": True, "validation": {
                    "current_scene": "untested", "validated_shapes": [[2, 2]],
                    "failed_shapes": [], "version_failed_shapes": [], "generalization": "unverified",
                }}} for item in reflection["evidence"]
            ]}
            assert results["explain"]["recent_evidence"] == [expected]
            if "reuse" not in results:
                profile = knowledge["alternative"]
                return LLMResponse(content=None, tool_calls=(ToolCall("reuse", "experiment_run", {"experiments": [{
                    "strategy_id": profile["strategy_id"], "config_id": profile["config_id"],
                    "parameters": profile["parameters"], "seed": profile["seed"], "version": profile["version"],
                }]}),))
            return LLMResponse(content="Found prior evidence")

        with patch("agent_runtime.plane_manager.BUILTIN_STRATEGIES", (*BUILTIN_STRATEGIES, self.strategy)):
            other_plane = other_bridge.host.planes.ensure(other_bridge.host.sessions)
            with (
                patch.object(other_plane.provider, "count_input_tokens", return_value=1),
                patch.object(other_plane.provider, "stream_cancellable", side_effect=reuse_knowledge),
            ):
                other_bridge.run_scene_task({"turn_id": "reuse", "scene_input": second_source.name})
        terminal = emitted(other_stdout)[-1]
        assert terminal["type"] == "scene_task_completed", terminal
        assert terminal["task"]["expected_value"] == pytest.approx(16.3)
        assert terminal["task"]["experiment_id"] != terminal["task"]["baseline_experiment_id"]


class TestSceneSearchBridge(BridgeTestCase):
    def test_stalled_local_search_can_register_and_test_a_new_family_before_stopping(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        bridge, stdout = self.make_bridge([], root)
        bridge.open_session(open_session_message(root, agent_config={
            "max_same_tool_calls": 5, "output_reserve_tokens": 100,
            "scratch_workspace_root": str(root / "scratch"),
            "memory": {"enabled": False}, "scene_task": {"baseline_strategy_id": "marginal_greedy"},
            "main_agent": {"tools": {}},
        }))
        source = root / "input/scene1_0_2_2.json"
        source.write_text('{"P":[[0.8,0.7],[1,0]],"v":[10,10]}', encoding="utf-8")
        session = bridge.host.sessions.session

        def respond(request, *_):
            results = {item.tool_call_id: json.loads(item.content)["output"] for item in session.items if item.role == "tool"}
            progress = json.loads(request.messages[-1].content.split("\n", 1)[1])
            if progress["pending_experiments"]:
                return LLMResponse(content="Waiting for measured feedback")
            if "local" not in results:
                return LLMResponse(None, tool_calls=(ToolCall("local", "experiment_run", {"experiments": [
                    {"strategy_id": "hungarian_local_search", "config_id": "fast", "seed": 1},
                ]}),))
            if "blocked" not in results:
                assert progress["family_switch_required"] and progress["stop_reason"] is None
                return LLMResponse(None, tool_calls=(ToolCall("blocked", "experiment_run", {"experiments": [
                    {"strategy_id": "hungarian_local_search", "config_id": "thorough"},
                ]}),))
            assert results["blocked"]["status"] == "not_submitted"
            if "write" not in results:
                return LLMResponse(None, tool_calls=(ToolCall("write", "algorithm_write", {
                    "path": "algorithms/row_max.py",
                    "content": "def solve(scene, parameters, *, seed, incumbent, deadline, mechanism_enabled):\n"
                               "    return incumbent.copy()\n",
                }),))
            if "novel" not in results:
                return LLMResponse(None, tool_calls=(ToolCall("novel", "experiment_run", {
                    "registrations": [{"strategy_id": "row_max", "source_path": "algorithms/row_max.py",
                        "description": "Independent row-wise selection fixture", "parameter_schema": {"type": "object"},
                        "profiles": {"default": {"parameters": {}, "seed": 0, "timeout_seconds": 5}}}],
                    "experiments": [{"strategy_id": "row_max"}],
                }),))
            if "repeat" not in results:
                assert not progress["last_batch_repeated_family"] and progress["stop_reason"] is None
                return LLMResponse(None, tool_calls=(ToolCall("repeat", "experiment_run", {"experiments": [
                    {"strategy_id": "row_max", "seed": 1},
                ]}),))
            assert progress["stop_reason"] == "marginal_gain_below_threshold"
            prompt = json.loads(next(item.content for item in session.items if item.role == "user"))
            return LLMResponse(None, tool_calls=(ToolCall("reflection", "reflection_propose", {
                "hypothesis": "Independent row maxima may lose value when several workers select the same task.",
                "conclusion": "The independently evaluated row_max allocation regressed on this scene.",
                "reference_experiment_id": prompt["initial_fast"]["experiment_id"],
                "experiment_id": results["repeat"]["experiments"][0]["experiment_id"],
                "expected_value_effect": "regressed",
            }),))

        plane = bridge.host.planes.ensure(bridge.host.sessions)
        with (patch("agent_runtime.scene_task_runner.upper_bound", return_value={"value": 100.0}),
              patch.object(plane.provider, "count_input_tokens", return_value=1),
              patch.object(plane.provider, "stream_cancellable", side_effect=respond)):
            bridge.run_scene_task({"turn_id": "search", "scene_input": source.name})
        terminal = emitted(stdout)[-1]
        assert terminal["type"] == "scene_task_completed", terminal
        assert terminal["task"]["expected_value"] == 17
        assert terminal["task"]["reflection"]["status"] == "stopped", terminal["task"]["reflection"]
        assert terminal["task"]["reflection"]["stop_reason"] == "marginal_gain_below_threshold"
        assert [job.details["strategy_id"] for job in session.jobs.values()] == [
            "marginal_greedy", "hungarian_local_search", "hungarian_local_search", "row_max", "row_max",
        ]


class TestSceneModes(BridgeTestCase):
    def test_norethink_runs_only_the_baseline_without_an_agent_or_knowledge(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        bridge, stdout = self.make_bridge([], root)
        bridge.open_session(open_session_message(root))
        with (
            patch.object(bridge.host.planes, "ensure", side_effect=AssertionError("Agent assembly")),
            patch.object(KnowledgeService, "_connect", side_effect=AssertionError("knowledge access")),
        ):
            bridge.run_scene_task({"turn_id": "baseline", "scene_input": "scene1_0_2_2.json", "mode": "norethink"})

        terminal = emitted(stdout)[-1]
        assert terminal["type"] == "scene_task_completed", terminal
        assert terminal["usage"] is None
        task = terminal["task"]
        assert task["mode"] == "norethink"
        assert task["experiment_id"] == task["baseline_experiment_id"]
        assert task["expected_value"] == task["baseline_expected_value"]
        output = root / "output" / "norethink" / "scene1_0_2_2.json"
        assert Path(task["output_path"]) == output
        assert json.loads(output.read_text(encoding="utf-8")) == {"results": [1, 2]}
        assert not (root / "output" / "rethink").exists()
        with closing(sqlite3.connect(root / "knowledge.sqlite3")) as db:
            assert db.execute("SELECT mode FROM scene_runs").fetchone()[0] == "norethink"
            assert db.execute("SELECT COUNT(*) FROM summary_runs").fetchone()[0] == 0
            assert db.execute("SELECT COUNT(*) FROM memories").fetchone()[0] == 0
        session = bridge.host.sessions.session
        assert len(session.jobs) == 1
        assert not session.turns
        restored = bridge.host.sessions.store.load(session.session_id)
        assert restored.journal[-1].payload == task
        assert json.loads(restored.items[0].content)["filename"] == "scene1_0_2_2.json"

    def test_unknown_mode_fails_without_assembling_the_agent(self):
        bridge, stdout = self.make_bridge([])
        bridge.open_session(open_session_message(bridge.host.config_directory))
        with patch.object(bridge.host.planes, "ensure", side_effect=AssertionError("Agent assembly")):
            bridge.run_scene_task({"turn_id": "invalid", "scene_input": "scene1_0_2_2.json", "mode": "../rethink"})
        terminal = emitted(stdout)[-1]
        assert terminal["type"] == "scene_task_failed"
        assert terminal["error"]["message"] == "mode must be norethink or rethink"

    def test_queued_baseline_only_task_rejects_steering_and_accepts_cancel(self):
        bridge, stdout = self.make_bridge([])
        bridge.open_session(open_session_message(bridge.host.config_directory))
        bridge.submit({
            "type": "scene_task_start", "turn_id": "baseline",
            "scene_input": "scene1_0_2_2.json", "mode": "norethink",
        })
        bridge.submit({"type": "user_steer", "turn_id": "baseline", "steer_id": "s", "text": "try another profile"})
        bridge.submit({"type": "cancel", "turn_id": "baseline"})
        bridge.run_scene_task(bridge.read_message())
        assert emitted(stdout)[-4]["type"] == "scene_task_received"
        assert emitted(stdout)[-3]["type"] == "user_steer_rejected"
        assert emitted(stdout)[-1]["type"] == "scene_task_cancelled"
        assert not bridge.host.sessions.session.jobs
