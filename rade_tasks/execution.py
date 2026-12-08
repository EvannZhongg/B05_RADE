"""Execute a registered strategy under its profile budget and evaluate its output."""

import json
import sys
import traceback
from copy import deepcopy
from collections.abc import Callable
from contextlib import redirect_stdout
from dataclasses import dataclass
from importlib import import_module
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from time import monotonic
from typing import Literal

from .algorithms.base import Solver, Strategy, StrategyProfile
from .evaluation import AllocationValidationError, evaluate
from .scene import SceneSnapshot


@dataclass(frozen=True)
class ExecutionResult:
    status: Literal["completed", "failed", "timed_out", "invalid"]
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


def execute_strategy(
    strategy: Strategy,
    profile: StrategyProfile,
    scene: SceneSnapshot,
    run_process: Callable[[tuple[str, ...], int, bytes], str],
    *, incumbent: list[int] | None = None, deadline: float | None = None,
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
    evidence = {}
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
            stage = "property_checks"
            check = run({**request, "mode": "check"}, min(3.0, max(.1, (deadline - monotonic()) / 2)))
            if check.get("diagnostic"):
                return ExecutionResult("failed", monotonic() - started, diagnostic=check["diagnostic"])
            evidence["properties"] = check["properties"]
            remaining = deadline - monotonic()
            reserve = min(2.0, remaining * .2)
            budget = (remaining - reserve) / 3
            if budget <= 0:
                raise StrategyTimeout(profile.timeout_seconds, remaining)
            arms = {}
            # Rotate order with seed to avoid always favoring the first arm.
            order = ["enabled", "disabled", "continuation"]
            offset = profile.seed % 3
            order = order[offset:] + order[:offset]
            for arm in order:
                stage = arm
                response = run({**request, "mode": arm, "incumbent": incumbent,
                                "budget_seconds": budget}, budget + reserve / 3)
                if response.get("diagnostic"):
                    return ExecutionResult("failed", monotonic() - started, diagnostic=response["diagnostic"],
                                           evidence=evidence)
                allocation = response["allocation"]
                value = float(evaluate(scene, allocation)["expected_value"])
                if value < incumbent_value - 1e-12 * max(1.0, abs(incumbent_value)):
                    raise ValueError(f"{arm} regressed below validated incumbent")
                arms[arm] = {"allocation": allocation, "expected_value": value,
                             "elapsed_seconds": response["elapsed_seconds"]}
            evidence["ablation"] = {
                "seed": profile.seed, "budget_seconds_per_arm": budget, "order": order,
                "incumbent_expected_value": incumbent_value,
                "arms": arms,
                "mechanism_delta": arms["enabled"]["expected_value"] - arms["disabled"]["expected_value"],
                "versus_continuation_delta": arms["enabled"]["expected_value"] - arms["continuation"]["expected_value"],
                "attribution": "paired_measurement_not_causal_proof_of_switch_implementation",
            }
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
            diagnostic.update(timed_out_by="property_checks" if stage == "property_checks" else "ablation_arm",
                              message=f"Bounded {stage} process exceeded its time allowance")
        return ExecutionResult("timed_out", monotonic() - started, diagnostic=diagnostic, evidence=evidence)
    except RuntimeError as error:
        return ExecutionResult("failed", monotonic() - started,
                               diagnostic={"code": "solver_failed", "message": str(error)})
    except (ValueError, KeyError, TypeError, OverflowError) as error:
        return ExecutionResult("invalid", monotonic() - started,
                               diagnostic={"code": "invalid_output", "message": str(error)})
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
    scene = SceneSnapshot(tuple(tuple(row) for row in request["P"]), tuple(request["v"]))
    try:
        with redirect_stdout(sys.stderr):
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
            from .algorithm_checks import check_algorithm, checked_solve

            mode = request["mode"]
            if mode == "check":
                result = {"properties": check_algorithm(solve, request["parameters"], request["seed"])}
            elif mode == "builtin":
                result = {"allocation": solve(scene, request["parameters"], seed=request["seed"])}
            else:
                budget = request["budget_seconds"]
                started = monotonic()
                deadline = started + budget
                parameters = deepcopy(request["parameters"])
                if mode == "continuation":
                    from .algorithms.implementations.hungarian_local_search import solve as continuation
                    allocation = continuation(scene, {"budget_seconds": budget, "restarts": 32},
                                              seed=request["seed"], incumbent=request["incumbent"], deadline=deadline)
                else:
                    allocation = checked_solve(solve, scene, parameters, seed=request["seed"],
                                               incumbent=request["incumbent"], deadline=deadline,
                                               mechanism_enabled=mode == "enabled")
                if monotonic() > deadline + .1:
                    raise ValueError("cooperative_deadline_exceeded")
                result = {"allocation": allocation, "elapsed_seconds": monotonic() - started}
    except Exception as error:
        from .algorithm_checks import ContractViolation

        frames = traceback.extract_tb(error.__traceback__)
        cause = error.__cause__
        if cause is not None:
            frames += traceback.extract_tb(cause.__traceback__)
        user_frames = [{"file": "solver.py", "line": frame.lineno, "function": frame.name,
                        "source": (frame.line or "")[:240]}
                       for frame in frames if Path(frame.filename).name == Path(module).name][-6:]
        result = {"diagnostic": {"code": "contract_failed" if isinstance(error, ContractViolation) else "solver_failed",
                                  "phase": request["mode"], "message": f"{type(error).__name__}: {error}"[:1000],
                                  "source_frames": user_frames}}
        if isinstance(error, ContractViolation):
            result["diagnostic"].update(property=error.property_name, counterexample=error.case,
                                       minimality="smallest failing fixture/assignment in ordered suite")
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
