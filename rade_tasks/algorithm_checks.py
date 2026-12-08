"""Small reproducible contract probes for authored improvement algorithms."""

from copy import deepcopy
from itertools import product
from math import fsum, isclose, prod
from time import monotonic
from threading import Event, Timer

from .evaluation import evaluate
from .scene import SceneSnapshot


class ContractViolation(ValueError):
    def __init__(self, property_name: str, case: dict, timing: dict, properties: dict) -> None:
        self.property_name, self.case, self.timing = property_name, case, timing
        self.properties = properties
        super().__init__(property_name)


def timed_call(call, *, budget_seconds, report, details, grace_seconds=0.0):
    """Measure only the solver call; a soft threshold never interrupts it."""
    started = monotonic()
    warned = Event()

    def measurement():
        elapsed = monotonic() - started
        return {"elapsed_seconds": elapsed, "budget_seconds": budget_seconds,
                "maximum_seconds": max(0.0, budget_seconds) + grace_seconds,
                "overrun_seconds": max(0.0, elapsed - budget_seconds),
                "deadline_compliant": elapsed <= max(0.0, budget_seconds) + grace_seconds}

    def warn():
        warned.set()
        report({"warning": {"code": "cooperative_deadline_exceeded", **details, **measurement()}})

    timer = Timer(max(0.0, budget_seconds) + grace_seconds, warn)
    timer.daemon = True
    timer.start()
    try:
        result = call()
        timing = measurement()
    finally:
        timer.cancel()
        timer.join()
    if not timing["deadline_compliant"]:
        if not warned.is_set():
            warn()
        # The threshold event and final elapsed time are independent facts.
        report({"deadline_violation": {"code": "cooperative_deadline_exceeded", **details, **timing}})
    return result, timing


def checked_solve(solve, scene, parameters, *, seed, incumbent, deadline, mechanism_enabled,
                  report=lambda progress: None, timing=None, details=None, grace_seconds=0.0):
    original = deepcopy((scene, parameters, incumbent))
    before = float(evaluate(scene, incumbent)["expected_value"])
    result, measured = timed_call(
        lambda: solve(scene, parameters, seed=seed, incumbent=incumbent,
                      deadline=deadline, mechanism_enabled=mechanism_enabled),
        budget_seconds=max(0.0, deadline - monotonic()), report=report,
        details=details or {}, grace_seconds=grace_seconds,
    )
    if timing is not None:
        timing.update(measured)
    if (scene, parameters, incumbent) != original:
        raise ValueError("input_mutation")
    score = float(evaluate(scene, result)["expected_value"])
    independent = fsum(scene.v[j] * (1 - prod(1 - scene.P[i][j]
                       for i, task in enumerate(result) if task == j)) for j in range(len(scene.v)))
    if not isclose(score, independent, rel_tol=1e-12, abs_tol=1e-12):
        raise ValueError("objective_recomputation")
    if score < before - 1e-12 * max(1.0, abs(before)):
        raise ValueError("incumbent_regression")
    return result


def check_algorithm(solve, parameters, seed, *, report=lambda progress: None):
    # Ordered by size. All assignments on these fixtures are probed, so the
    # reported failure is the smallest failing fixture/assignment in this suite.
    cases = [SceneSnapshot(((0,),), (1,)), SceneSnapshot(((1,),), (1,)),
             SceneSnapshot(((0, 1),), (1, 2)), SceneSnapshot(((1,), (0,)), (2,)),
             SceneSnapshot(((1, 0), (0, 1), (1, 1)), (2, 1)),
             SceneSnapshot(((0, .5, 1), (1, .25, 0)), (1, 2, 5))]
    count = 0
    suite_started = monotonic()
    first_probe_seconds = None
    max_probe_seconds = 0.0
    violations = []
    measurements = []

    def properties(status="running"):
        return {"status": status, "checks": count, "correctness": status,
                "deadline_compliant": not violations, "deadline_violations": violations.copy(),
                "measurements": measurements.copy(),
                "elapsed_seconds": monotonic() - suite_started,
                "first_probe_seconds": first_probe_seconds, "maximum_probe_seconds": max_probe_seconds,
                "counterexample_scope": "smallest failing fixture in the ordered finite suite; not global minimality"}

    def progress(update):
        if "deadline_violation" in update:
            violations.append(update["deadline_violation"])
        report(update)
    for scene in cases:
        for allocation in product(range(len(scene.v)), repeat=len(scene.P)):
            for enabled in (False, True):
                for expired in (True, False):
                    case = {"P": scene.P, "v": scene.v, "incumbent": list(allocation),
                            "seed": seed, "parameters": parameters, "mechanism_enabled": enabled,
                            "budget_seconds": 0 if expired else .02}
                    started = monotonic()
                    timing = {}
                    try:
                        result = checked_solve(solve, scene, deepcopy(parameters), seed=seed,
                                               incumbent=list(allocation),
                                               deadline=started + case["budget_seconds"],
                                               mechanism_enabled=enabled, report=progress, timing=timing,
                                               details={"phase": "property_checks", "case": case,
                                                        "completed_checks": count},
                                               grace_seconds=.12 if expired else 0.0)
                        if expired and result != list(allocation):
                            timing["deadline_compliant"] = False
                            violation = {"code": "expired_deadline_must_preserve_incumbent",
                                         "phase": "property_checks", "case": case, **timing}
                            violations.append(violation)
                            report({"warning": violation})
                    except Exception as error:
                        raise ContractViolation(str(error), case, {
                            "probe_elapsed_seconds": monotonic() - started,
                            "cooperative_budget_seconds": case["budget_seconds"],
                            "maximum_probe_seconds": .12 if expired else .02,
                            "completed_checks": count,
                        }, properties("failed")) from error
                    elapsed = timing["elapsed_seconds"]
                    if first_probe_seconds is None:
                        first_probe_seconds = elapsed
                    max_probe_seconds = max(max_probe_seconds, elapsed)
                    count += 1
                    measurements.append({"case": case, "allocation": result, "correctness": "passed",
                                         "expected_value": evaluate(scene, result)["expected_value"], "deadline": timing})
                    report({"properties": properties()})
    return properties("passed")
