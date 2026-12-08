"""Small reproducible contract probes for authored improvement algorithms."""

from copy import deepcopy
from itertools import product
from math import fsum, isclose, prod
from time import monotonic

from .evaluation import evaluate
from .scene import SceneSnapshot


class ContractViolation(ValueError):
    def __init__(self, property_name: str, case: dict) -> None:
        self.property_name, self.case = property_name, case
        super().__init__(property_name)


def checked_solve(solve, scene, parameters, *, seed, incumbent, deadline, mechanism_enabled):
    original = deepcopy((scene, parameters, incumbent))
    before = float(evaluate(scene, incumbent)["expected_value"])
    result = solve(scene, parameters, seed=seed, incumbent=incumbent,
                   deadline=deadline, mechanism_enabled=mechanism_enabled)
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


def check_algorithm(solve, parameters, seed):
    # Ordered by size. All assignments on these fixtures are probed, so the
    # reported failure is the smallest failing fixture/assignment in this suite.
    cases = [SceneSnapshot(((0,),), (1,)), SceneSnapshot(((1,),), (1,)),
             SceneSnapshot(((0, 1),), (1, 2)), SceneSnapshot(((1,), (0,)), (2,)),
             SceneSnapshot(((1, 0), (0, 1), (1, 1)), (2, 1)),
             SceneSnapshot(((0, .5, 1), (1, .25, 0)), (1, 2, 5))]
    count = 0
    for scene in cases:
        for allocation in product(range(len(scene.v)), repeat=len(scene.P)):
            for enabled in (False, True):
                for expired in (True, False):
                    case = {"P": scene.P, "v": scene.v, "incumbent": list(allocation),
                            "seed": seed, "parameters": parameters, "mechanism_enabled": enabled,
                            "budget_seconds": 0 if expired else .02}
                    started = monotonic()
                    try:
                        result = checked_solve(solve, scene, deepcopy(parameters), seed=seed,
                                               incumbent=list(allocation),
                                               deadline=started + case["budget_seconds"],
                                               mechanism_enabled=enabled)
                        if expired and result != list(allocation):
                            raise ValueError("expired_deadline_must_preserve_incumbent")
                        if monotonic() - started > .12:
                            raise ValueError("cooperative_deadline_exceeded")
                    except Exception as error:
                        raise ContractViolation(str(error), case) from error
                    count += 1
    return {"status": "passed", "checks": count,
            "counterexample_scope": "smallest failing fixture in the ordered finite suite; not global minimality"}
