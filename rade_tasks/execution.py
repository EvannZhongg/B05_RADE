"""Execute a registered strategy under its profile budget and evaluate its output."""

import json
import sys
import traceback
import inspect
import ast
from copy import deepcopy
from collections.abc import Callable
from contextlib import redirect_stdout
from dataclasses import dataclass
from importlib import import_module
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from time import monotonic
from typing import Literal
from threading import Lock

from .algorithms.base import Solver, Strategy, StrategyProfile
from .evaluation import AllocationValidationError, evaluate
from .scene import SceneSnapshot


@dataclass(frozen=True)
class ExecutionResult:
    status: Literal["completed", "failed", "timed_out", "invalid", "cancelled"]
    elapsed_seconds: float
    allocation: list[int] | None = None
    metrics: dict[str, object] | None = None
    task_metrics: list[dict[str, object]] | None = None
    diagnostic: dict[str, object] | None = None
    evidence: dict[str, object] | None = None


class StrategyTimeout(TimeoutError):
    def __init__(self, profile_timeout_seconds: int, budget_remaining_seconds: float) -> None:
        remaining = max(0.0, budget_remaining_seconds)
        message = (
            "Scene task budget expired before the solver started" if remaining == 0
            else f"Exceeded {min(profile_timeout_seconds, remaining):.3g} seconds"
        )
        self.diagnostic = {
            "code": "solver_timeout", "message": message,
            "profile_timeout_seconds": profile_timeout_seconds,
            "budget_remaining_seconds": remaining,
            "timed_out_by": "budget" if remaining <= profile_timeout_seconds else "profile",
        }
        super().__init__(message)


def retain_verified_result(status, elapsed, scene, evidence, diagnostic):
    """Hard stops retain completed, independently verified arms for delivery."""
    ablation = evidence.get("ablation", {})
    arms = ablation.get("arms", {})
    ablation.update(comparable=False, attribution="incomplete_ablation", mechanism_delta=None,
                    versus_continuation_delta=None)
    if not arms:
        return ExecutionResult(status, elapsed, diagnostic=diagnostic, evidence=evidence)
    selected = max(arms, key=lambda name: arms[name]["expected_value"])
    ablation["selected_arm"] = selected
    allocation = arms[selected]["allocation"]
    metrics = evaluate(scene, allocation, detailed=True)
    return ExecutionResult(status, elapsed, allocation=allocation, metrics=metrics,
                           task_metrics=metrics.pop("task_metrics"), diagnostic=diagnostic, evidence=evidence)


def execute_strategy(
    strategy: Strategy,
    profile: StrategyProfile,
    scene: SceneSnapshot,
    run_process: Callable[[tuple[str, ...], int, bytes], str],
    *, incumbent: list[int] | None = None, deadline: float | None = None,
    evidence: dict | None = None,
) -> ExecutionResult:
    request = {
        "P": scene.P,
        "v": scene.v,
        "parameters": profile.parameters,
        "seed": profile.seed,
    }
    command = (sys.executable, "-P", "-m", "rade_tasks.execution", strategy.entrypoint)
    started = monotonic()
    deadline = min(deadline if deadline is not None else float("inf"), started + profile.timeout_seconds)
    authored = Path(strategy.entrypoint.rsplit(":", 1)[0]).is_absolute()
    evidence = evidence if evidence is not None else {}
    stage = "builtin"

    def run(payload, timeout):
        response = json.loads(run_process(command, timeout, json.dumps(payload, allow_nan=False).encode("utf-8")))
        if not isinstance(response, dict):
            raise ValueError("Worker response must be an object")
        if not response.get("diagnostic") and ("properties" if payload["mode"] == "check" else "allocation") not in response:
            raise ValueError("Worker response is missing its result")
        return response

    try:
        if authored:
            if incumbent is None:
                raise ValueError("Authored improvements require a validated incumbent")
            incumbent_value = float(evaluate(scene, incumbent)["expected_value"])
            evidence["incumbent"] = incumbent.copy()
            stage = "preflight"
            check_started = monotonic()
            check = run({**request, "mode": "check"}, deadline - monotonic())
            if check.get("diagnostic"):
                if "properties" in check:
                    evidence["properties"] = check["properties"]
                return ExecutionResult("failed", monotonic() - started, diagnostic=check["diagnostic"], evidence=evidence)
            evidence["properties"] = check["properties"]
            evidence["preflight_timings"] = check["timings"]
            remaining = deadline - monotonic()
            initialization_cost = monotonic() - check_started - check["properties"]["elapsed_seconds"]
            reserve = min(remaining * .5, max(2.0, 3 * initialization_cost + .5))
            budget = (remaining - reserve) / 3
            if budget <= 0:
                raise StrategyTimeout(profile.timeout_seconds, remaining)
            arms = {}
            # Rotate order with seed to avoid always favoring the first arm.
            order = ["enabled", "disabled", "continuation"]
            offset = profile.seed % 3
            order = order[offset:] + order[:offset]
            evidence["ablation"] = {
                "seed": profile.seed, "budget_seconds_per_arm": budget, "order": order,
                "incumbent_expected_value": incumbent_value, "arms": arms,
                "comparable": False, "mechanism_delta": None, "versus_continuation_delta": None,
                "attribution": "incomplete_ablation",
            }
            for arm in order:
                stage = arm
                response = run({**request, "mode": arm, "incumbent": incumbent,
                                "budget_seconds": budget}, deadline - monotonic())
                if response.get("diagnostic"):
                    arms[arm] = {"correctness": "failed", "diagnostic": response["diagnostic"],
                                 "deadline": response.get("deadline"), "elapsed_seconds": response.get("elapsed_seconds")}
                    return ExecutionResult("failed", monotonic() - started, diagnostic=response["diagnostic"],
                                           evidence=evidence)
                allocation = response["allocation"]
                value = float(evaluate(scene, allocation)["expected_value"])
                if value < incumbent_value - 1e-12 * max(1.0, abs(incumbent_value)):
                    raise ValueError(f"{arm} regressed below validated incumbent")
                arms[arm] = {"allocation": allocation, "expected_value": value,
                             "correctness": "passed", "deadline": response["deadline"],
                             "elapsed_seconds": response["elapsed_seconds"], "timings": response["timings"]}
            comparable = all(arm["deadline"]["deadline_compliant"] for arm in arms.values())
            evidence["ablation"].update(
                comparable=comparable,
                observed_mechanism_delta=arms["enabled"]["expected_value"] - arms["disabled"]["expected_value"],
                observed_versus_continuation_delta=arms["enabled"]["expected_value"] - arms["continuation"]["expected_value"],
                mechanism_delta=(arms["enabled"]["expected_value"] - arms["disabled"]["expected_value"]) if comparable else None,
                versus_continuation_delta=(arms["enabled"]["expected_value"] - arms["continuation"]["expected_value"]) if comparable else None,
                attribution="paired_measurement_not_causal_proof_of_switch_implementation" if comparable else "solve_budget_exceeded",
            )
            selected = max(arms, key=lambda name: arms[name]["expected_value"])
            evidence["ablation"]["selected_arm"] = selected
            output = {"allocation": arms[selected]["allocation"]}
        else:
            output = run({**request, "mode": "builtin"}, profile.timeout_seconds)
        if output.get("diagnostic"):
            return ExecutionResult("failed", monotonic() - started, diagnostic=output["diagnostic"], evidence=evidence)
    except StrategyTimeout as error:
        diagnostic = {**error.diagnostic, "execution_stage": stage}
        if authored and monotonic() < deadline:
            diagnostic.update(timed_out_by="preflight" if stage == "preflight" else "ablation_arm",
                              message=("Preflight process exceeded its allowance during dependency initialization, "
                                       "source loading or property checks; no cooperative timing verdict is available"
                                       if stage == "preflight" else f"Bounded {stage} process exceeded its time allowance"))
        return retain_verified_result("timed_out", monotonic() - started, scene, evidence, diagnostic)
    except RuntimeError as error:
        return ExecutionResult("failed", monotonic() - started,
                               diagnostic={"code": "solver_failed", "message": str(error)}, evidence=evidence)
    except (ValueError, KeyError, TypeError, OverflowError) as error:
        return ExecutionResult("invalid", monotonic() - started,
                               diagnostic={"code": "invalid_output", "message": str(error)}, evidence=evidence)
    elapsed = monotonic() - started

    try:
        allocation = output["allocation"]
        json.dumps(allocation, allow_nan=False)
        metrics = evaluate(scene, allocation, detailed=True)
    except AllocationValidationError as error:
        return ExecutionResult("invalid", elapsed, diagnostic={
            "code": "invalid_allocation", "message": str(error), "errors": error.errors,
        })
    except (ValueError, OverflowError) as error:
        return ExecutionResult("invalid", elapsed,
                               diagnostic={"code": "invalid_output", "message": str(error)})
    task_metrics = metrics.pop("task_metrics")
    return ExecutionResult("completed", elapsed, allocation=allocation, metrics=metrics,
                           task_metrics=task_metrics, evidence=evidence)


def main() -> None:
    module, function = sys.argv[1].rsplit(":", 1)
    request = json.load(sys.stdin.buffer)
    progress_lock = Lock()

    def report(progress):
        if "progress_path" in request:
            with progress_lock, open(request["progress_path"], "a", encoding="utf-8") as stream:
                stream.write(json.dumps(progress, allow_nan=False) + "\n")
    scene = SceneSnapshot(tuple(tuple(row) for row in request["P"]), tuple(request["v"]))
    timings = {}
    phase = "dependency_initialization"
    phase_started = monotonic()
    active_dependency = None
    solve = None
    timing = {}
    try:
        with redirect_stdout(sys.stderr):
            if Path(module).is_absolute():
                # Discover supported imports even inside solve. Identity solvers
                # should not pay for numerical libraries they never reference.
                dependencies = set()
                supported = ("numpy", "scipy.optimize", "scipy.linalg", "scipy.sparse",
                             "rade_tasks.algorithms.implementations.block_cycle")
                for node in ast.walk(ast.parse(Path(module).read_bytes(), filename=module)):
                    if isinstance(node, ast.Import):
                        names = [item.name for item in node.names]
                    elif isinstance(node, ast.ImportFrom) and not node.level and node.module:
                        names = [node.module, *[f"{node.module}.{item.name}" for item in node.names]]
                    else:
                        continue
                    for name in names:
                        dependencies.update(dependency for dependency in supported
                                            if name == dependency or name.startswith(dependency + "."))
                        if name == "scipy":
                            dependencies.update(("scipy.optimize", "scipy.linalg", "scipy.sparse"))
                imports = {}
                timings["dependency_imports_seconds"] = imports
                # Keep native initialization in the worker's main thread and
                # charge it to the total process/profile allowance.
                for dependency in supported:
                    if dependency not in dependencies:
                        continue
                    active_dependency = dependency
                    started = monotonic()
                    import_module(dependency)
                    imports[dependency] = monotonic() - started
                timings["dependency_initialization_seconds"] = sum(imports.values())
                active_dependency = None
            phase = "source_loading"
            phase_started = started = monotonic()
            if Path(module).is_absolute():
                spec = spec_from_file_location("_rade_run_solver", module)
                if spec is None or spec.loader is None:
                    raise ValueError(f"Cannot load solver file: {module}")
                loaded = module_from_spec(spec)
                sys.modules[spec.name] = loaded
                spec.loader.exec_module(loaded)
            else:
                loaded = import_module(module)
            solve: Solver = getattr(loaded, function)
            timings["source_loading_seconds"] = monotonic() - started
            from .algorithm_checks import check_algorithm, checked_solve, timed_call

            mode = request["mode"]
            if mode == "check":
                phase = "property_checks"
                phase_started = monotonic()
                result = {"properties": check_algorithm(solve, request["parameters"], request["seed"], report=report)}
            elif mode == "builtin":
                phase = "solving"
                phase_started = monotonic()
                result = {"allocation": solve(scene, request["parameters"], seed=request["seed"])}
            else:
                phase = "solving"
                phase_started = monotonic()
                budget = request["budget_seconds"]
                started = monotonic()
                deadline = started + budget
                parameters = deepcopy(request["parameters"])
                timing = {}
                if mode == "continuation":
                    from .algorithms.implementations.hungarian_local_search import solve as continuation
                    allocation, timing = timed_call(
                        lambda: continuation(scene, {"budget_seconds": budget, "restarts": 32},
                                             seed=request["seed"], incumbent=request["incumbent"], deadline=deadline),
                        budget_seconds=budget, report=report, details={"phase": "solving", "arm": mode})
                else:
                    allocation = checked_solve(solve, scene, parameters, seed=request["seed"],
                                               incumbent=request["incumbent"], deadline=deadline,
                                               mechanism_enabled=mode == "enabled", report=report, timing=timing,
                                               details={"phase": "solving", "arm": mode})
                result = {"allocation": allocation, "elapsed_seconds": timing["elapsed_seconds"], "deadline": timing}
    except Exception as error:
        from .algorithm_checks import ContractViolation

        frames = traceback.extract_tb(error.__traceback__)
        cause = error.__cause__
        if cause is not None:
            frames += traceback.extract_tb(cause.__traceback__)
        user_frames = [{"file": "solver.py", "line": frame.lineno, "function": frame.name,
                        "source": (frame.line or "")[:240], "kind": "exception"}
                       for frame in frames if Path(frame.filename).name == Path(module).name][-6:]
        if (not user_frames and inspect.isfunction(solve) and solve.__code__.co_filename == module):
            lines, line_number = inspect.getsourcelines(solve)
            user_frames = [{"file": "solver.py", "line": line_number, "function": function,
                            "source": lines[0].strip()[:240], "kind": "solver_entry"}]
        result = {"diagnostic": {"code": "contract_failed" if isinstance(error, ContractViolation) else "solver_failed",
                                  "phase": phase, "worker_mode": request["mode"],
                                  "phase_elapsed_seconds": monotonic() - phase_started,
                                  "active_dependency": active_dependency,
                                  "message": f"{type(error).__name__}: {error}"[:1000],
                                  "source_frames": user_frames, "timings": timings}}
        if isinstance(error, ContractViolation):
            result["properties"] = error.properties
            result["diagnostic"].update(property=error.property_name, counterexample=error.case,
                                       timing=error.timing,
                                       minimality="smallest failing fixture/assignment in ordered suite")
    result["timings"] = timings
    if timing:
        result["deadline"] = timing
        result["elapsed_seconds"] = timing["elapsed_seconds"]
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
