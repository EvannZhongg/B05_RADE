from copy import deepcopy
from itertools import product
import random
import builtins
from time import monotonic

import pytest

from rade_tasks.algorithm_checks import ContractViolation, check_algorithm
from rade_tasks.algorithms.implementations.block_cycle import improve_blocks
from rade_tasks.algorithms.implementations.multi_round_hungarian import maximum_weight_matching, scipy_matching
from rade_tasks.bounds import upper_bound
from rade_tasks.evaluation import evaluate
from rade_tasks.scene import SceneSnapshot


def test_three_cycle_escapes_relocation_and_pair_trap():
    from scipy.optimize import linear_sum_assignment
    from rade_tasks.algorithms.implementations.hungarian_local_search import improve_allocation
    scene = SceneSnapshot(((.6, .9, .1), (.1, .6, .9), (.9, .1, .6)), (1, 1, 1))
    initial = [0, 1, 2]
    assert improve_allocation(scene, initial, deadline=monotonic() + 1) == initial
    result = improve_blocks(scene, initial, seed=0, deadline=monotonic() + 3, rounds=1, block_size=3)
    assert evaluate(scene, result)["expected_value"] == pytest.approx(2.7)
    assert initial == [0, 1, 2]


def test_bounds_dominate_exhaustive_optima_including_certainty_and_negative_values():
    rng = random.Random(20261208)
    for certain in (False, True):
        for _ in range(16):
            probabilities = (0, .1, .5, .9, 1) if certain else (0, .1, .5, .9)
            scene = SceneSnapshot(tuple(tuple(rng.choice(probabilities) for _ in range(3)) for _ in range(4)),
                                  tuple(rng.choice((-1, 0, 1, 5)) for _ in range(3)))
            optimum = max(float(evaluate(scene, list(a))["expected_value"]) for a in product(range(3), repeat=4))
            assert upper_bound(scene)["value"] >= optimum - 1e-12


def test_bound_in_runtime_never_imports_native_numeric_libraries(monkeypatch):
    original = builtins.__import__

    def import_without_native(name, *args, **kwargs):
        if name.split(".")[0] in {"numpy", "scipy"}:
            raise AssertionError("native libraries must stay in numerical workers")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", import_without_native)
    scene = SceneSnapshot(((.5, .5),) * 3, (10, 10))
    assert 12.5 <= upper_bound(scene)["value"] < 13
    assert upper_bound(scene, deadline=monotonic() - 1)["value"] >= 12.5


def test_scipy_rectangular_kernel_has_same_linear_optimum():
    rng = random.Random(8)
    for n, m in [(1, 4), (4, 1), (3, 7), (7, 3), (5, 5)]:
        weights = [[rng.randrange(-3, 4) for _ in range(m)] for _ in range(n)]
        original = deepcopy(weights)
        python, scipy = maximum_weight_matching(weights), scipy_matching(weights)
        assert sum(weights[i][j] for i, j in python) == sum(weights[i][j] for i, j in scipy)
        assert weights == original


def test_contract_suite_accepts_identity_and_returns_small_reproducer_for_shape_bug():
    def identity(scene, parameters, *, seed, incumbent, deadline, mechanism_enabled):
        return incumbent.copy()
    assert check_algorithm(identity, {}, 0)["checks"] > 50

    def wrong_shape(scene, parameters, *, seed, incumbent, deadline, mechanism_enabled):
        return scene.P.shape
    with pytest.raises(ContractViolation) as failure:
        check_algorithm(wrong_shape, {}, 0)
    assert failure.value.case["P"] == ((0,),)
    assert "shape" in str(failure.value)


@pytest.mark.parametrize("kind", ["mutate", "regress", "expired"])
def test_contract_suite_rejects_mutation_regression_and_expired_work(kind):
    def broken(scene, parameters, *, seed, incumbent, deadline, mechanism_enabled):
        if kind == "mutate":
            parameters["changed"] = True
        if kind == "expired" and len(scene.v) > 1:
            return [(j + 1) % len(scene.v) for j in incumbent]
        return [0] * len(scene.P) if kind == "regress" else incumbent.copy()
    with pytest.raises(ContractViolation):
        check_algorithm(broken, {}, 0)
