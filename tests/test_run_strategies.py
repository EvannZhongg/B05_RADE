import json
import os
import subprocess
import tempfile
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from time import monotonic, sleep
from unittest.mock import patch

import pytest

from agent_core import JobManager, LLMResponse, Session, ToolCall, Workspace
from agent_core.atomic import atomic_write_bytes
from agent_core.tools import ToolSet
from agent_runtime.experiment_tools import ExperimentRunTool
from agent_runtime.experiments import ExperimentRunner
from agent_runtime.scene_input import prepare_scene_input
from agent_runtime.scene_tool import SceneToolContext
from rade_tasks.algorithms.builtin import BUILTIN_STRATEGIES
from rade_tasks.algorithms.registry import StrategyRegistry
from tests.bridge_fixtures import BridgeTestCase, background_results, emitted, open_session_message


CODE = '''from dataclasses import dataclass
from time import monotonic
from rade_tasks.evaluation import evaluate

@dataclass
class Choice:
    task: int

def solve(scene, parameters, *, seed, incumbent, deadline, mechanism_enabled):
    if monotonic() >= deadline or scene.P != ((0.8, 0.7), (1, 0)):
        return incumbent.copy()
    print("solver diagnostic")
    assert scene.P == ((0.8, 0.7), (1, 0))
    assert scene.v == (10, 10)
    assert seed == 42
    candidate = [Choice(parameters["task"]).task, 0]
    return candidate if evaluate(scene, candidate)["expected_value"] >= evaluate(scene, incumbent)["expected_value"] else incumbent.copy()
'''


def registration(**overrides):
    return {
        "strategy_id": "authored", "source_path": "solver.py", "description": "Agent-authored solver",
        "parameter_schema": {
            "type": "object", "properties": {"task": {"type": "integer", "enum": [0, 1]}},
            "required": ["task"], "additionalProperties": False,
        },
        "profiles": {"default": {"parameters": {"task": 0}, "seed": 42, "timeout_seconds": 10}},
        **overrides,
    }


@pytest.fixture
def run(tmp_path):
    files_path = tmp_path / "run" / "files"
    files_path.mkdir(parents=True)
    files = Workspace(files_path)
    files.resolve_path("solver.py").write_text(CODE, encoding="utf-8")
    session = Session("run")
    turn_id = session.begin_turn("scene")
    source = tmp_path / "scene1_0_2_2.json"
    source.write_text('{"P":[[0.8,0.7],[1,0]],"v":[10,10]}', encoding="utf-8")
    jobs = JobManager(session)
    try:
        runner = ExperimentRunner(BUILTIN_STRATEGIES, jobs, files)
        yield runner, prepare_scene_input(tmp_path, source.name, files), session, turn_id, jobs, files
    finally:
        jobs.close()


@pytest.mark.skipif(os.name != "nt", reason="Windows command tree integration")
def test_solver_child_is_reaped_before_valid_result_is_persisted(run):
    runner, scene, _, turn_id, jobs, files = run
    marker = files.resolve_path("child.json")
    child = (
        "import json,os,time; from pathlib import Path; "
        f"Path({str(marker)!r}).write_text(json.dumps([os.getpid(), str(Path.cwd())])); "
        "time.sleep(60)"
    )
    files.resolve_path("solver.py").write_text(
        "import subprocess,sys,time\nfrom pathlib import Path\n"
        "def solve(scene, parameters, *, seed, incumbent, deadline, mechanism_enabled):\n"
        "    if time.monotonic() >= deadline or len(scene.P) != 2 or len(scene.v) != 2: return incumbent.copy()\n"
        f"    subprocess.Popen([sys.executable, '-c', {child!r}])\n"
        "    deadline = time.monotonic() + 5\n"
        f"    while not Path({str(marker)!r}).exists() and time.monotonic() < deadline: time.sleep(.01)\n"
        "    return incumbent.copy()\n",
        encoding="utf-8",
    )
    try:
        runner.strategies.register(registration())
        submitted = runner.submit("authored", "default", scene, turn_id, deadline=monotonic() + 30)
        jobs.wait_for_turn(turn_id)
        result = runner.get(submitted["experiment_id"])
        assert result["status"] == "completed", result["diagnostic"]
        assert result["valid"] is True
        assert result["metrics"]["expected_value"] == 17
        assert json.loads(files.resolve_path(result["result_ref"]).read_text()) == {"allocation": [1, 0]}
        _, working_directory = json.loads(marker.read_text())
        assert not Path(working_directory).exists()
    finally:
        if marker.exists():
            pid, _ = json.loads(marker.read_text())
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def test_registry_registration_validates_profiles_and_owns_its_definitions():
    registry = StrategyRegistry((), max_timeout_seconds=30)
    strategy = deepcopy(BUILTIN_STRATEGIES[0])
    registry.register(strategy)
    strategy.profiles["default"].parameters["reverse_workers"] = True
    resolved, _ = registry.resolve(strategy.strategy_id, "default")
    assert resolved.profiles["default"].parameters == {}
    resolved.parameter_schema.clear()
    assert registry.discover()[0]["parameter_schema"]["type"] == "object"
    with pytest.raises(ValueError, match="duplicate"):
        registry.register(strategy)
    invalid = replace(strategy, strategy_id="invalid", profiles={})
    with pytest.raises(ValueError, match="at least one"):
        registry.register(invalid)


def test_source_edits_reregistration_and_restore_preserve_submitted_versions(run):
    runner, scene, session, turn_id, jobs, files = run
    first = runner.strategies.register(registration())
    files.resolve_path("solver.py").write_text(CODE.replace('parameters["task"]', '1'), encoding="utf-8")
    # Submitting after an edit still runs the registered snapshot.
    old = runner.submit("authored", "default", scene, turn_id, deadline=monotonic() + 30)["experiment_id"]
    second = runner.strategies.register(registration())
    assert first["version"] != second["version"]
    assert files.resolve_path(first["snapshot_ref"]).read_text(encoding="utf-8") == CODE
    assert not any(strategy.strategy_id == "authored" for strategy in BUILTIN_STRATEGIES)
    jobs.wait_for_turn(turn_id)
    assert runner.get(old)["metrics"]["expected_value"] == 17
    assert runner.get(old)["version"] == first["version"]
    assert first["snapshot_ref"] in jobs.get(old).details["entrypoint"].replace("\\", "/")

    restored = ExperimentRunner(BUILTIN_STRATEGIES, jobs, files)
    assert restored.strategies.discover() == runner.strategies.discover()
    current = restored.submit("authored", "default", scene, turn_id, deadline=monotonic() + 30)["experiment_id"]
    jobs.wait_for_turn(turn_id)
    assert restored.get(current)["metrics"]["expected_value"] == 17
    assert restored.get(current)["version"] == second["version"]


def test_authored_experiment_uses_verified_best_incumbent_and_paired_controls(run):
    runner, scene, _, turn_id, jobs, files = run
    weak = runner.submit("marginal_greedy", "default", scene, turn_id, deadline=monotonic() + 30)["experiment_id"]
    strong = runner.submit("global_marginal_greedy", "default", scene, turn_id, deadline=monotonic() + 30)["experiment_id"]
    jobs.wait_for_turn(turn_id)
    jobs.drain_updates(turn_id)
    assert not jobs.list()
    candidate = runner.submit("authored", "default", scene, turn_id, deadline=monotonic() + 30,
                              registration=registration(), baseline_experiment_id=weak)["experiment_id"]
    jobs.wait_for_turn(turn_id)
    record = runner.get(candidate)
    assert record["provenance"]["incumbent_experiment_id"] == strong
    assert record["provenance"]["incumbent_allocation_digest"] == runner.evidence(strong)[0].allocation_digest
    assert record["analysis"]["properties"]["status"] == "passed"
    ablation = record["analysis"]["ablation"]
    assert ablation["mechanism_delta"] == ablation["versus_continuation_delta"] == 0
    assert ablation["incumbent_expected_value"] == 17
    assert ablation["budget_seconds_per_arm"] > 0
    assert set(ablation["arms"]) == {"enabled", "disabled", "continuation"}
    assert all("allocation" not in arm for arm in ablation["arms"].values())
    evidence = json.loads(files.resolve_path(record["analysis"]["evidence_ref"]).read_text())
    assert len(evidence["properties"]["measurements"]) == record["analysis"]["properties"]["measurement_count"] == 88
    assert "measurements" not in record["analysis"]["properties"]
    assert evidence["incumbent"] == [1, 0]
    assert all(arm["allocation"] == [1, 0] for arm in evidence["ablation"]["arms"].values())


def test_shape_error_returns_reproducible_counterexample_and_authored_line(run):
    runner, scene, _, turn_id, jobs, files = run
    files.resolve_path("solver.py").write_text(
        "def solve(scene, parameters, *, seed, incumbent, deadline, mechanism_enabled):\n"
        "    return scene.P.shape\n", encoding="utf-8")
    candidate = runner.submit("authored", "default", scene, turn_id, deadline=monotonic() + 30,
                              registration=registration())["experiment_id"]
    jobs.wait_for_turn(turn_id)
    diagnostic = runner.get(candidate)["diagnostic"]
    assert diagnostic["code"] == "contract_failed" and diagnostic["phase"] == "property_checks"
    assert diagnostic["counterexample"]["P"] == [[0]]
    assert diagnostic["source_frames"][-1]["line"] == 2
    assert "scene.P.shape" in diagnostic["source_frames"][-1]["source"]
    assert files.resolve_path(diagnostic["diagnostic_ref"]).is_file()


def test_cold_in_solve_scipy_import_is_initialized_outside_probe_deadlines(run):
    runner, scene, _, turn_id, jobs, files = run
    files.resolve_path("solver.py").write_text(
        "from time import monotonic\n"
        "def solve(scene, parameters, *, seed, incumbent, deadline, mechanism_enabled):\n"
        "    if monotonic() >= deadline: return incumbent.copy()\n"
        "    if mechanism_enabled:\n"
        "        from scipy.optimize import linear_sum_assignment\n"
        "        from rade_tasks.algorithms.implementations.block_cycle import improve_blocks\n"
        "        return improve_blocks(scene, incumbent, seed=seed, deadline=deadline, rounds=2)\n"
        "    return incumbent.copy()\n", encoding="utf-8")
    trial = runner.submit("authored", "default", scene, turn_id, deadline=monotonic() + 60,
                          registration=registration(profiles={"default": {
                              "parameters": {"task": 0}, "seed": 42, "timeout_seconds": 30}}))["experiment_id"]
    jobs.wait_for_turn(turn_id)
    result = runner.get(trial)
    assert result["status"] == "completed", result["diagnostic"]
    assert result["analysis"]["properties"]["checks"] == 88
    assert result["analysis"]["properties"]["maximum_probe_seconds"] < .12
    timing = result["analysis"]["preflight_timings"]
    assert timing["dependency_initialization_seconds"] > 0
    assert "scipy.optimize" in timing["dependency_imports_seconds"]
    assert timing["source_loading_seconds"] >= 0
    assert all("timings" in arm for arm in result["analysis"]["ablation"]["arms"].values())


def test_real_probe_overrun_warns_while_running_then_completes_validation(run):
    runner, scene, session, turn_id, jobs, files = run
    files.resolve_path("solver.py").write_text(
        "from time import monotonic, sleep\n"
        "def solve(scene, parameters, *, seed, incumbent, deadline, mechanism_enabled):\n"
        "    if monotonic() >= deadline: return incumbent.copy()\n"
        "    if scene.P == ((0,),): sleep(.18)\n"
        "    return incumbent.copy()\n", encoding="utf-8")
    trial = runner.submit("authored", "default", scene, turn_id, deadline=monotonic() + 30,
                          registration=registration())["experiment_id"]
    until = monotonic() + 5
    while monotonic() < until:
        if any(event.event_type == "job_progress" for event in session.journal):
            break
        sleep(.01)
    assert jobs.get(trial).status == "running"
    progress = next(event.payload["progress"] for event in session.journal if event.event_type == "job_progress")
    live_evidence = json.loads(files.resolve_path(progress["evidence_ref"]).read_text())
    assert len(live_evidence["warnings"]) >= 1
    jobs.wait_for_turn(turn_id)
    result = runner.get(trial)
    assert result["status"] == "completed" and result["valid"]
    properties = result["analysis"]["properties"]
    assert properties["checks"] == 88 and properties["correctness"] == "passed"
    assert properties["deadline_compliant"] is False
    assert properties["deadline_violation_count"] > 0
    assert properties["maximum_overrun_seconds"] > 0
    assert result["analysis"]["ablation"]["comparable"] is True


def test_preflight_hard_stop_preserves_completed_probe_measurements(run):
    runner, scene, _, turn_id, jobs, files = run
    files.resolve_path("solver.py").write_text(
        "from time import sleep\ncalls = 0\n"
        "def solve(scene, parameters, *, seed, incumbent, deadline, mechanism_enabled):\n"
        "    global calls\n"
        "    calls += 1\n"
        "    if calls == 2: sleep(.04)\n"
        "    if calls == 3: sleep(60)\n"
        "    return incumbent.copy()\n", encoding="utf-8")
    trial = runner.submit("authored", "default", scene, turn_id, deadline=monotonic() + 30,
                          registration=registration(profiles={"default": {
                              "parameters": {"task": 0}, "seed": 0, "timeout_seconds": 2}}))["experiment_id"]
    jobs.wait_for_turn(turn_id)
    result = runner.get(trial)
    assert result["status"] == "timed_out" and not result["valid"]
    properties = result["analysis"]["properties"]
    assert properties["checks"] == properties["measurement_count"] == 2
    assert properties["deadline_compliant"] is False
    evidence = json.loads(files.resolve_path(result["analysis"]["evidence_ref"]).read_text())
    assert len(evidence["properties"]["measurements"]) == 2


def test_authored_source_initialization_exception_has_its_own_stage(run):
    runner, scene, _, turn_id, jobs, files = run
    files.resolve_path("solver.py").write_text("raise RuntimeError('source initialization failed')\n", encoding="utf-8")
    trial = runner.submit("authored", "default", scene, turn_id, deadline=monotonic() + 30,
                          registration=registration())["experiment_id"]
    jobs.wait_for_turn(turn_id)
    diagnostic = runner.get(trial)["diagnostic"]
    assert diagnostic["phase"] == "source_loading"
    assert diagnostic["code"] == "solver_failed"
    assert diagnostic["source_frames"][-1]["line"] == 1
    assert diagnostic["source_frames"][-1]["kind"] == "exception"


def test_over_quota_arm_is_deliverable_but_cannot_establish_equal_budget_gain(run):
    runner, scene, _, turn_id, jobs, files = run
    files.resolve_path("solver.py").write_text(
        "from time import monotonic, sleep\n"
        "def solve(scene, parameters, *, seed, incumbent, deadline, mechanism_enabled):\n"
        "    if scene.P != ((.8,.7),(1,0)) or monotonic() >= deadline: return incumbent.copy()\n"
        "    if mechanism_enabled:\n"
        "        sleep(max(0, deadline-monotonic()) + .1)\n"
        "        return [1,0]\n"
        "    return incumbent.copy()\n", encoding="utf-8")
    trial = runner.submit("authored", "default", scene, turn_id, deadline=monotonic() + 30,
                          registration=registration())["experiment_id"]
    jobs.wait_for_turn(turn_id)
    result = runner.get(trial)
    assert result["status"] == "completed" and result["valid"]
    ablation = result["analysis"]["ablation"]
    assert ablation["comparable"] is False
    assert ablation["mechanism_delta"] is None and ablation["versus_continuation_delta"] is None
    assert ablation["observed_mechanism_delta"] == 7
    assert ablation["arms"]["enabled"]["correctness"] == "passed"
    assert ablation["arms"]["enabled"]["deadline"]["overrun_seconds"] > 0
    assert ablation["arms"]["enabled"]["deadline"]["deadline_compliant"] is False
    assert result["metrics"]["expected_value"] == 17


@pytest.mark.parametrize("stop", ["timeout", "cancel"])
def test_hard_stop_retains_completed_verified_arm(run, stop):
    runner, scene, _, turn_id, jobs, files = run
    marker = files.resolve_path("second-arm")
    files.resolve_path("solver.py").write_text(
        "from pathlib import Path\nfrom time import sleep\n"
        "def solve(scene, parameters, *, seed, incumbent, deadline, mechanism_enabled):\n"
        "    if scene.P != ((.8,.7),(1,0)): return incumbent.copy()\n"
        "    if mechanism_enabled: return [1,0]\n"
        f"    Path({str(marker)!r}).touch()\n"
        "    sleep(60)\n", encoding="utf-8")
    trial = runner.submit("authored", "default", scene, turn_id, deadline=monotonic() + 30,
                          registration=registration(profiles={"default": {
                              "parameters": {"task": 0}, "seed": 0, "timeout_seconds": 4}}))["experiment_id"]
    if stop == "cancel":
        until = monotonic() + 5
        while not marker.exists() and monotonic() < until:
            sleep(.01)
        assert marker.exists()
        jobs.cancel(trial)
    jobs.wait_for_turn(turn_id)
    result = runner.get(trial)
    assert result["status"] == ("cancelled" if stop == "cancel" else "timed_out")
    if stop == "timeout":
        assert result["diagnostic"]["profile_timeout_seconds"] == 4
        assert 0 < result["diagnostic"]["stage_timeout_seconds"] < 4
    assert result["valid"] is True and result["metrics"]["expected_value"] == 17
    assert list(runner.allocations(scene, [trial])) == [(trial, [1, 0])]
    assert result["analysis"]["properties"]["checks"] == 88
    assert result["analysis"]["ablation"]["comparable"] is False
    assert set(result["analysis"]["ablation"]["arms"]) == {"enabled"}


def test_other_run_executes_exact_shared_version_after_current_registration_changes(run, tmp_path):
    runner, scene, _, turn_id, jobs, files = run
    first = runner.strategies.register(registration())
    files.resolve_path("solver.py").write_text(CODE.replace('parameters["task"]', '1'), encoding="utf-8")
    second = runner.strategies.register(registration())
    other_path = tmp_path / "other" / "files"
    other_path.mkdir(parents=True)
    other_files = Workspace(other_path)
    other = ExperimentRunner(BUILTIN_STRATEGIES, jobs, other_files)
    assert "authored" not in {item["strategy_id"] for item in other.strategies.discover()}
    first_id = other.submit("authored", "default", scene, turn_id, deadline=monotonic() + 30, version=first["version"])["experiment_id"]
    second_id = other.submit("authored", "default", scene, turn_id, deadline=monotonic() + 30, version=second["version"])["experiment_id"]
    jobs.wait_for_turn(turn_id)
    assert other.get(first_id)["metrics"]["expected_value"] == 17
    assert other.get(second_id)["metrics"]["expected_value"] == 17
    assert other.get(first_id)["version"] == first["version"]
    assert other_files.resolve_path(first["snapshot_ref"]).read_text(encoding="utf-8") == CODE


@pytest.mark.parametrize("corruption", ["source", "metadata", "json"])
def test_missing_or_corrupt_shared_version_is_unavailable_and_never_submits(run, corruption):
    runner, scene, _, turn_id, jobs, files = run
    definition = runner.strategies.register(registration())
    profile = {"strategy_id": "authored", "config_id": "default", "parameters": {"task": 0}, "seed": 42, "version": "0" * 64}
    assert runner.strategies.availability(profile)["available"] is False
    with pytest.raises(ValueError, match="Unavailable strategy version"):
        runner.submit("authored", "default", scene, turn_id, deadline=monotonic() + 30, version=profile["version"])
    shared_source = files.path.parent.parent / "strategies" / definition["version"] / "solver.py"
    if corruption == "source":
        shared_source.write_text("corrupt source", encoding="utf-8")
    else:
        shared_source.with_name("definition.json").write_text('{}' if corruption == "metadata" else 'not json', encoding="utf-8")
    profile["version"] = definition["version"]
    assert runner.strategies.availability(profile)["available"] is False
    with pytest.raises(ValueError, match="integrity"):
        runner.submit("authored", "default", scene, turn_id, deadline=monotonic() + 30, version=definition["version"])
    assert not jobs.list()


def test_knowledge_query_reuses_authored_version_without_importing_on_read(run, tmp_path):
    from agent_runtime.knowledge_tools import KnowledgeQueryTool
    from rade_tasks.knowledge import KnowledgeService, ReflectionProposal, ReflectionSource

    runner, scene, session, turn_id, jobs, files = run
    definition = runner.strategies.register(registration())
    baseline = runner.submit("marginal_greedy", "default", scene, turn_id, deadline=monotonic() + 30)["experiment_id"]
    authored = runner.submit("authored", "default", scene, turn_id, deadline=monotonic() + 30, parameters={"task": 1})["experiment_id"]
    jobs.wait_for_turn(turn_id)
    knowledge = KnowledgeService(tmp_path / "knowledge.sqlite3")
    knowledge.propose(ReflectionProposal("Try a different allocation", "Measured improvement", baseline, authored, "improved"),
                      ReflectionSource(session.session_id, turn_id, scene.filename, scene.digest, scene.source_path),
                      scene.state, runner.evidence)
    other_path = tmp_path / "other" / "files"
    other_path.mkdir(parents=True)
    other_files = Workspace(other_path)
    other = ExperimentRunner(BUILTIN_STRATEGIES, jobs, other_files)
    context = SceneToolContext(workspace=other_files, session=session, experiments=other, knowledge=knowledge,
                               scene=scene, deadline=monotonic() + 30)
    found = KnowledgeQueryTool().execute({}, context)
    profiles = [entry[key] for entry in found["knowledge"] for key in ("reference", "alternative")]
    profile, = [item for item in profiles if item["strategy_id"] == "authored"]
    assert profile["available"] is True and profile["version"] == definition["version"]
    assert not other_files.resolve_path(definition["snapshot_ref"]).exists()
    result = ExperimentRunTool().execute({"experiments": [{**{
        key: profile[key] for key in ("strategy_id", "config_id", "version", "parameters", "seed")}}]}, context)
    jobs.wait_for_turn(turn_id)
    assert other.get(result["experiments"][0]["experiment_id"])["metrics"]["expected_value"] == 17
    assert other_files.resolve_path(definition["snapshot_ref"]).is_file()


def test_continuation_winner_memory_returns_an_executable_experiment_recipe(run, tmp_path):
    from agent_runtime.knowledge_tools import KnowledgeQueryTool, KnowledgeExplainTool
    from rade_tasks.knowledge import KnowledgeService, scene_scope
    from rade_tasks.memory.collector import archive_scene_run, make_document
    from rade_tasks.memory.migrations import initialize_database
    from rade_tasks.memory.summaries import summarize_measured_run

    runner, scene, session, turn_id, jobs, files = run
    baseline = runner.submit("marginal_greedy", "default", scene, turn_id, deadline=monotonic() + 30)["experiment_id"]
    jobs.wait_for_turn(turn_id)
    candidate = runner.submit("authored", "default", scene, turn_id, deadline=monotonic() + 30,
                              registration=registration())["experiment_id"]
    jobs.wait_for_turn(turn_id)
    record = runner.get(candidate)
    assert record["outcome"]["selected_arm"] == "continuation"
    assert record["outcome"]["expected_value"] == 17
    assert record["outcome"]["ablation"]["arm_expected_values"]["enabled"] == 10
    database = tmp_path / "knowledge.sqlite3"
    initialize_database(database)
    task = {"task_id": turn_id, "status": "completed", "mode": "rethink", "scene_digest": scene.digest,
            "filename": scene.filename, "scene_scope": scene_scope(scene.state), "experiment_id": candidate,
            "baseline_experiment_id": baseline, "baseline_expected_value": 10, "expected_value": 17}
    archive_scene_run(database, session.session_id, task, tuple(session.journal),
                      [make_document(turn_id, "scene", "input", json.dumps({"P": scene.state.snapshot.P,
                                                                          "v": scene.state.snapshot.v}))])
    assert summarize_measured_run(database, turn_id).status == "completed"
    knowledge = KnowledgeService(database)
    other_path = tmp_path / "other" / "files"
    other_path.mkdir(parents=True)
    other_files = Workspace(other_path)
    other = ExperimentRunner(BUILTIN_STRATEGIES, jobs, other_files)
    context = SceneToolContext(workspace=other_files, session=session, experiments=other, knowledge=knowledge,
                               scene=scene, deadline=monotonic() + 30)
    memory, = KnowledgeQueryTool().execute({}, context)["memories"]
    outcome, = memory["measured_outcomes"]
    recipe = outcome["recipe"]
    assert outcome["selected_arm"] == "continuation"
    assert recipe["strategy_id"] == "authored" and recipe["version"] == record["version"]
    assert recipe["available"] is True and recipe["validation"]["current_scene"] == "validated"
    detail = KnowledgeExplainTool().execute({"id": memory["memory_id"]}, context)
    assert detail["measured_outcomes"] == memory["measured_outcomes"]
    # The existing experiment API executes the recipe, with the new task's incumbent.
    request = {key: recipe[key] for key in ("strategy_id", "config_id", "version", "parameters", "seed")}
    submitted = ExperimentRunTool().execute({"experiments": [request]}, context)
    jobs.wait_for_turn(turn_id)
    repeated = other.get(submitted["experiments"][0]["experiment_id"])
    assert repeated["status"] == "completed" and repeated["metrics"]["expected_value"] == 17
    assert repeated["outcome"]["recipe"] == request


def test_experiment_schema_rejects_flat_registration_and_accepts_reuse(run):
    from jsonschema import Draft202012Validator

    runner, scene, session, _, _, files = run
    context = SceneToolContext(workspace=files, session=session, experiments=runner, scene=scene, deadline=monotonic() + 30)
    validator = Draft202012Validator(ExperimentRunTool().definition(context).parameters)
    assert validator.is_valid({"experiments": [{"strategy_id": "marginal_greedy", "config_id": "default"}]})
    assert not validator.is_valid({"strategy_id": "marginal_greedy", "config_id": "default", "description": "reuse", "profiles": {}})
    assert not validator.is_valid({"strategy_id": "authored", "config_id": "default", "registration": {"description": "incomplete"}})


@pytest.mark.parametrize("change", [
    {"source_path": "../other-run/solver.py"}, {"source_path": "missing.py"},
    {"strategy_id": "marginal_greedy"}, {"parameter_schema": {"type": "unknown"}},
    {"profiles": {}}, {"profiles": {"default": {"parameters": {"task": 5}, "seed": 0, "timeout_seconds": 10}}},
    {"profiles": {"default": {"parameters": {}, "seed": True, "timeout_seconds": 10}}},
    {"profiles": {"default": {"parameters": {"task": 0}, "seed": 0, "timeout_seconds": 0}}},
    {"unexpected": "field"},
])
def test_bad_batch_registration_does_not_change_current_registration(run, change):
    runner, scene, session, _, jobs, files = run
    original = runner.strategies.register(registration())
    manifest = (files.path.parent / "strategies.json").read_bytes()
    context = SceneToolContext(workspace=files, session=session, experiments=runner, scene=scene,
                               deadline=monotonic() + 30)
    tools = ToolSet((ExperimentRunTool(),), context)
    definition = registration(**change)
    result = tools.execute(ToolCall("run", "experiment_run", {
        "registrations": [definition],
        "experiments": [{"strategy_id": definition["strategy_id"], "config_id": "default"}],
    }))
    if result.error is None:
        assert result.output["registration_errors"]
        assert result.output["experiments"][0]["status"] == "rejected"
    assert jobs.list() == ()
    assert (files.path.parent / "strategies.json").read_bytes() == manifest
    assert runner.strategies.discover()[-1] == original


def test_registration_does_not_execute_code_in_host_and_syntax_errors_do_not_publish(run):
    runner, _, _, _, _, files = run
    source = files.resolve_path("solver.py")
    source.write_text("raise RuntimeError('only in worker')\n" + CODE, encoding="utf-8")
    runner.strategies.register(registration())
    source.write_text("def solve(:", encoding="utf-8")
    with pytest.raises(SyntaxError):
        runner.strategies.register(registration(strategy_id="broken"))
    with pytest.raises(ValueError, match="Unknown strategy_id"):
        runner.strategies.registry.resolve("broken", "default")


def test_failed_manifest_write_does_not_publish_new_definition(run):
    runner, _, _, _, jobs, files = run
    original = runner.strategies.register(registration())
    manifest = (files.path.parent / "strategies.json").read_bytes()
    files.resolve_path("solver.py").write_text(CODE.replace('parameters["task"]', '1'), encoding="utf-8")
    def write(path, data):
        if path.name == "strategies.json":
            raise OSError("manifest write failed")
        atomic_write_bytes(path, data)

    with patch("agent_runtime.strategies.atomic_write_bytes", side_effect=write):
        with pytest.raises(OSError, match="manifest write failed"):
            runner.strategies.register(registration())
    assert runner.strategies.discover()[-1] == original
    assert (files.path.parent / "strategies.json").read_bytes() == manifest
    assert ExperimentRunner(BUILTIN_STRATEGIES, jobs, files).strategies.discover()[-1] == original


def test_named_entrypoint_and_reregistered_profile_are_used_in_later_turn(run):
    runner, scene, session, turn_id, jobs, files = run
    files.resolve_path("solver.py").write_text(CODE.replace("def solve(", "def allocate("), encoding="utf-8")
    original = runner.strategies.register(registration(function="allocate"))
    updated = runner.strategies.register(registration(function="allocate", profiles={
        "tuned": {"parameters": {"task": 1}, "seed": 42, "timeout_seconds": 10},
    }))
    assert original["version"] != updated["version"]
    session.finish_turn("completed", turn_id)
    next_turn = session.begin_turn("next scene")
    experiment = runner.submit("authored", "tuned", scene, next_turn, deadline=monotonic() + 30)["experiment_id"]
    jobs.wait_for_turn(next_turn)
    assert runner.get(experiment)["parameters"] == {"task": 1}
    assert runner.get(experiment)["metrics"]["expected_value"] == 17


def test_single_tool_submission_registers_runs_and_preserves_earlier_code(run):
    runner, scene, session, turn_id, jobs, files = run
    context = SceneToolContext(workspace=files, session=session, experiments=runner, scene=scene,
                               deadline=monotonic() + 30)
    tools = ToolSet((ExperimentRunTool(),), context)
    arguments = {"experiments": [{"strategy_id": "authored", "config_id": "default"}],
                 "registrations": [registration()]}
    first = tools.execute(ToolCall("first", "experiment_run", arguments))
    assert first.error is None
    jobs.wait_for_turn(turn_id)
    first_id = first.output["experiments"][0]["experiment_id"]
    assert runner.get(first_id)["metrics"]["expected_value"] == 17
    files.resolve_path("solver.py").write_text(CODE.replace('parameters["task"]', '1'), encoding="utf-8")
    second = tools.execute(ToolCall("second", "experiment_run", {
        **arguments, "experiments": [{**arguments["experiments"][0], "baseline_experiment_id": first_id}],
    }))
    assert second.error is None
    jobs.wait_for_turn(turn_id)
    second_id = second.output["experiments"][0]["experiment_id"]
    assert first.output["registrations"]["authored"]["version"] != second.output["registrations"]["authored"]["version"]
    assert runner.get(first_id)["metrics"]["expected_value"] == 17
    assert runner.get(second_id)["metrics"]["expected_value"] == 17
    completed = {update.job_id: update.output for update in jobs.drain_updates(turn_id) if update.status == "completed"}
    assert completed[second_id]["comparison"]["expected_value_delta"] == 0
    assert completed[second_id]["version"] == second.output["registrations"]["authored"]["version"]
    assert jobs.get(second_id).details["baseline_experiment_id"] == first_id


@pytest.mark.parametrize("existing", [False, True])
@pytest.mark.parametrize("overrides", [
    {"config_id": "missing"}, {"parameters": {"task": 2}}, {"parameters": []},
    {"parameters": {"unexpected": 1}}, {"parameters": {"task": float("nan")}},
    {"seed": True}, {"seed": -1}, {"seed": 1.0},
])
def test_invalid_submission_profile_does_not_publish_registration(run, existing, overrides):
    runner, scene, session, turn_id, jobs, files = run
    if existing:
        runner.strategies.register(registration())
        files.resolve_path("solver.py").write_text(CODE.replace('parameters["task"]', '1'), encoding="utf-8")
    original_registry = runner.strategies.registry
    original_definitions = runner.strategies.discover()
    original_files = {path: path.read_bytes() for path in files.path.parent.rglob("*") if path.is_file()}
    with pytest.raises(ValueError):
        runner.submit("authored", scene=scene, turn_id=turn_id, deadline=monotonic() + 30,
                      registration=registration(), **{"config_id": "default", **overrides})
    assert runner.strategies.registry is original_registry
    assert runner.strategies.discover() == original_definitions
    assert {path: path.read_bytes() for path in files.path.parent.rglob("*") if path.is_file()} == original_files
    assert ExperimentRunner(BUILTIN_STRATEGIES, jobs, files).strategies.discover() == original_definitions
    assert not session.jobs
    assert jobs.drain_updates(turn_id) == ()


@pytest.mark.parametrize("arguments", [
    {}, {"experiments": []},
    {"strategy_id": "authored", "config_id": "default"},
    {"experiments": [{"config_id": "default"}]},
    {"experiments": [{"strategy_id": "authored", "config_id": "default", "seed": True}]},
    {"experiments": [{"strategy_id": "authored", "config_id": "default", "unexpected": True}]},
    {"experiments": [{"strategy_id": "authored", "config_id": "default", "registration": {}}]},
    {"registrations": [registration(profiles={})], "experiments": [
        {"strategy_id": "authored", "config_id": "default"}]},
])
def test_submission_schema_errors_are_concise_value_errors(run, arguments):
    runner, scene, session, _, jobs, files = run
    context = SceneToolContext(workspace=files, session=session, experiments=runner, scene=scene,
                               deadline=monotonic() + 30)
    tool = ExperimentRunTool()
    with pytest.raises(ValueError) as caught:
        tool.execute(arguments, context)
    assert type(caught.value) is ValueError
    assert "Failed validating" not in str(caught.value)
    result = ToolSet((tool,), context).execute(ToolCall("invalid", "experiment_run", arguments))
    assert result.error.type == "ValueError"
    assert result.error.message == str(caught.value)
    assert not session.jobs
    assert not (files.path.parent / "strategies.json").exists()
    assert not runner._audit_root.exists()


def test_registration_schema_errors_are_value_errors_for_direct_callers(run):
    runner, _, _, _, _, files = run
    with pytest.raises(ValueError, match="'source_path' is a required property") as caught:
        runner.strategies.register({"strategy_id": "authored"})
    assert type(caught.value) is ValueError
    assert "Failed validating" not in str(caught.value)
    assert not (files.path.parent / "strategies.json").exists()


@pytest.mark.parametrize("fields", [
    {"description": "metadata without source"}, {"source_path": "solver.py"},
    {"profiles": {}}, {"baseline_experiment_id": "unknown"}, {"unexpected": True},
])
def test_invalid_combined_submission_does_not_start_jobs(run, fields):
    runner, scene, session, _, jobs, files = run
    context = SceneToolContext(workspace=files, session=session, experiments=runner, scene=scene,
                               deadline=monotonic() + 30)
    tools = ToolSet((ExperimentRunTool(),), context)
    result = tools.execute(ToolCall("run", "experiment_run", {
        "strategy_id": "authored", "config_id": "default", **fields,
    }))
    assert result.error is not None
    assert jobs.list() == ()
    assert not (files.path.parent / "strategies.json").exists()


@pytest.mark.parametrize(("body", "status", "code"), [
    ("return [True, 0]", "failed", "contract_failed"),
    ("raise RuntimeError('authored error')", "failed", "contract_failed"),
    ("from time import sleep; sleep(60)", "timed_out", "solver_timeout"),
])
def test_authored_solvers_use_existing_validation_errors_and_timeouts(run, body, status, code):
    runner, scene, _, turn_id, jobs, files = run
    files.resolve_path("solver.py").write_text(f"def solve(scene, parameters, *, seed, incumbent, deadline, mechanism_enabled):\n    {body}\n", encoding="utf-8")
    runner.strategies.register(registration(profiles={
        "default": {"parameters": {"task": 0}, "seed": 42,
                    "timeout_seconds": 1 if status == "timed_out" else 10},
    }))
    experiment = runner.submit("authored", "default", scene, turn_id, deadline=monotonic() + 30)["experiment_id"]
    jobs.wait_for_turn(turn_id)
    result = runner.get(experiment)
    assert result["status"] == status, result
    assert result["diagnostic"]["code"] == code
    assert result["result_ref"] is None


def test_authored_solver_cancellation_stops_existing_job(run):
    runner, scene, _, turn_id, jobs, files = run
    marker = files.path / "started"
    files.resolve_path("solver.py").write_text(
        f"from pathlib import Path\nfrom time import sleep\n"
        f"def solve(scene, parameters, *, seed, incumbent, deadline, mechanism_enabled):\n    Path({str(marker)!r}).touch()\n    sleep(60)\n",
        encoding="utf-8",
    )
    runner.strategies.register(registration())
    experiment = runner.submit("authored", "default", scene, turn_id, deadline=monotonic() + 30)["experiment_id"]
    deadline = monotonic() + 5
    while not marker.exists() and monotonic() < deadline:
        sleep(.01)
    assert marker.exists()
    jobs.cancel_and_discard(turn_id)
    assert runner.get(experiment)["status"] == "cancelled"


class TestAuthoredSolverBridge(BridgeTestCase):
    def test_agent_writes_registers_tunes_exports_and_registration_stays_in_its_run(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        bridge, stdout = self.make_bridge([], root)
        message = open_session_message(root, agent_config={
            "max_same_tool_calls": 5,
            "output_reserve_tokens": 100,
            "scratch_workspace_root": str(root / "scratch"),
            "scene_task": {"baseline_strategy_id": "marginal_greedy"},
            "memory": {"enabled": False},
            "main_agent": {"tools": {}},
        })
        bridge.open_session(message)
        (root / "input" / "scene1_0_2_2.json").write_text(
            '{"P":[[0.8,0.7],[1,0]],"v":[10,10]}', encoding="utf-8",
        )
        plane = bridge.host.planes.ensure(bridge.host.sessions)
        code = '''import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_array

def solve(scene, parameters, *, seed, incumbent, deadline, mechanism_enabled):
    from time import monotonic
    from rade_tasks.evaluation import evaluate
    if monotonic() >= deadline: return incumbent.copy()
    assert seed == 42
    np.testing.assert_allclose(np.linalg.solve([[3., 1.], [1., 2.]], [9., 8.]), [2., 3.])
    weights = np.asarray(scene.P) * np.asarray(scene.v)
    np.testing.assert_allclose(csr_array(weights).toarray(), weights)
    rows, tasks = linear_sum_assignment(weights, maximize=True)
    allocation = np.full(len(scene.P), parameters["task"], dtype=np.int64)
    allocation[rows] = tasks
    candidate = allocation.tolist()
    return candidate if evaluate(scene, candidate)["expected_value"] >= evaluate(scene, incumbent)["expected_value"] else incumbent.copy()
'''
        steps = [
            ToolCall("write", "algorithm_write", {"path": "algorithms/solver.py", "content": code}),
            ToolCall("run", "experiment_run", {
                "registrations": [registration(source_path="algorithms/solver.py")],
                "experiments": [{"strategy_id": "authored", "config_id": "default", "parameters": {"task": 1}, "seed": 42}],
            }),
        ]

        def respond(request, *_):
            names = {tool.name for tool in request.tools}
            assert {"algorithm_write", "algorithm_edit", "experiment_run"} <= names
            assert not {"shell", "write_file", "edit_file", "strategy_register", "strategy_list", "experiment_get"} & names
            if steps:
                return LLMResponse(content=None, tool_calls=(steps.pop(0),))
            results = {
                item.tool_call_id: json.loads(item.content)
                for item in bridge.host.sessions.session.items if item.role == "tool"
            }
            assert all(result["ok"] for result in results.values()), results
            assert len(results["run"]["output"]["registrations"]["authored"]["version"]) == 64
            feedback = background_results(bridge.host.sessions.session)
            experiment_id = results["run"]["output"]["experiments"][0]["experiment_id"]
            if experiment_id not in feedback:
                return LLMResponse(content="Waiting for evaluation")
            assert feedback[experiment_id]["metrics"]["expected_value"] == 17
            assert feedback[experiment_id]["comparison"]["expected_value_delta"] == 7
            assert "task_metrics" not in feedback[experiment_id]
            return LLMResponse(content="Solver evaluated")

        with (
            patch("agent_runtime.scene_task_runner.upper_bound", return_value={"value": 100.0}),
            patch.object(plane.provider, "count_input_tokens", return_value=1),
            patch.object(plane.provider, "stream_cancellable", side_effect=respond),
        ):
            bridge.run_scene_task({"turn_id": "scene", "scene_input": "scene1_0_2_2.json", "mode": "rethink"})
        terminal = emitted(stdout)[-1]
        assert terminal["type"] == "scene_task_completed", terminal
        assert terminal["task"]["expected_value"] == 17
        assert json.loads(Path(terminal["task"]["output_path"]).read_text(encoding="utf-8")) == {"results": [2, 1]}

        # A forced Runtime assembly reloads this run's registration, including parameter defaults.
        rebuilt = bridge.host.planes.ensure(bridge.host.sessions, force=True)
        strategy, profile = rebuilt.tool_context.experiments.strategies.registry.resolve("authored", "default")
        assert profile.parameters == {"task": 0} and profile.seed == 42
        assert Path(strategy.entrypoint.rsplit(":", 1)[0]).is_file()
        other_bridge, _ = self.make_bridge([], root)
        other_bridge.open_session(message)
        other_plane = other_bridge.host.planes.ensure(other_bridge.host.sessions)
        assert other_plane.files != rebuilt.files
        assert "authored" not in {
            item["strategy_id"] for item in other_plane.tool_context.experiments.strategies.discover()
        }
        with pytest.raises(ValueError, match="Unknown strategy_id"):
            other_plane.tool_context.experiments.strategies.registry.resolve("authored", "default")
