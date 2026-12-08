from copy import deepcopy
from itertools import product
import random
import builtins
from time import monotonic
from threading import Event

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


@pytest.mark.parametrize("kind", ["mutate", "regress"])
def test_contract_suite_rejects_mutation_and_regression(kind):
    def broken(scene, parameters, *, seed, incumbent, deadline, mechanism_enabled):
        if kind == "mutate":
            parameters["changed"] = True
        return [0] * len(scene.P) if kind == "regress" else incumbent.copy()
    with pytest.raises(ContractViolation):
        check_algorithm(broken, {}, 0)


def test_legal_improvement_after_expired_deadline_is_a_timing_violation_only():
    def improve(scene, parameters, *, seed, incumbent, deadline, mechanism_enabled):
        return [1] if scene.P == ((0, 1),) else incumbent.copy()

    properties = check_algorithm(improve, {}, 0)
    assert properties["correctness"] == "passed" and properties["checks"] == 88
    assert properties["deadline_compliant"] is False
    assert any(item["code"] == "expired_deadline_must_preserve_incumbent"
               for item in properties["deadline_violations"])


def test_slow_probe_reports_before_return_and_keeps_checks_when_later_output_is_invalid():
    warning = Event()
    calls = 0
    updates = []

    def slow_then_invalid(scene, parameters, *, seed, incumbent, deadline, mechanism_enabled):
        nonlocal calls
        calls += 1
        if calls == 2:
            assert warning.wait(1), "soft warning must arrive while the solver is still running"
        return [] if calls == 3 else incumbent.copy()

    def report(update):
        updates.append(update)
        if "warning" in update and update["warning"].get("completed_checks") == 1:
            warning.set()

    with pytest.raises(ContractViolation) as failure:
        check_algorithm(slow_then_invalid, {}, 0, report=report)
    assert failure.value.properties["checks"] == 2
    assert len(failure.value.properties["measurements"]) == 2
    assert failure.value.properties["measurements"][1]["deadline"]["deadline_compliant"] is False
    assert failure.value.properties["correctness"] == "failed"
    assert failure.value.properties["deadline_compliant"] is False
    assert failure.value.properties["deadline_violations"][0]["overrun_seconds"] > 0
    assert any("properties" in update and update["properties"]["checks"] == 2 for update in updates)
