"""Admission distinguishes a repeated-family plateau from an unexplored neighborhood."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from agent_runtime.scene_search import SceneSearch


def search(monkeypatch):
    clock = SimpleNamespace(now=100)
    monkeypatch.setattr("agent_runtime.scene_search.monotonic", lambda: clock.now)
    records = {"baseline": {"experiment_id": "baseline", "strategy_id": "matching", "status": "completed", "valid": True,
                            "metrics": {"expected_value": 80}},
               "fast": {"experiment_id": "fast", "strategy_id": "local", "status": "completed", "valid": True,
                        "metrics": {"expected_value": 90}}}
    jobs = {key: SimpleNamespace(job_id=key, kind="experiment", turn_id="current") for key in records}
    # A different task's stronger result must not determine the current task's gain.
    jobs["foreign"] = SimpleNamespace(job_id="foreign", kind="experiment", turn_id="other")
    experiments = Mock()
    experiments.get.side_effect = records.__getitem__

    def dispatch(requests, *_args, **_kwargs):
        results = []
        for request in requests:
            key = f"candidate-{len(records)}"
            records[key] = {"experiment_id": key, "strategy_id": request["strategy_id"], "status": "running", "valid": None, "metrics": None}
            jobs[key] = SimpleNamespace(job_id=key, kind="experiment", turn_id="current")
            results.append({"experiment_id": key})
        return {"experiments": results}

    experiments.submit_batch.side_effect = dispatch
    policy = SceneSearch(experiments, SimpleNamespace(jobs=jobs), "current", 120, 100)
    return policy, records, clock


def submit(policy, strategy, **changes):
    return policy.submit([{"strategy_id": strategy, **changes}], None, registrations=None, baseline_experiment_id="baseline")


def finish(records, submission, value):
    for item in submission["experiments"]:
        records[item["experiment_id"]].update(status="completed", valid=True, metrics={"expected_value": value})


def test_repeated_family_stall_allows_a_switch_and_first_new_family_observation(monkeypatch):
    policy, records, _ = search(monkeypatch)
    first = submit(policy, "local", config_id="thorough")
    assert policy.progress()["next_action"] == "wait_for_feedback"
    assert submit(policy, "wide")["status"] == "not_submitted"
    finish(records, first, 90.005)
    progress = policy.progress()
    assert progress["stop_reason"] is None
    assert progress["last_batch_repeated_family"] and progress["family_switch_required"]
    assert progress["best_expected_value"] == 90.005
    assert progress["last_batch_gain"] < progress["minimum_gain"]
    assert submit(policy, "local", seed=8)["status"] == "not_submitted"
    policy.experiments.submit_batch.assert_called_once()

    second = submit(policy, "wide")
    finish(records, second, 90.005)
    progress = policy.progress()
    assert progress["stop_reason"] is None  # A new neighborhood gets its own observation.
    assert not progress["last_batch_repeated_family"] and not progress["family_switch_required"]
    assert progress["family_switches_remaining"] == 0

    third = submit(policy, "wide", seed=1)
    finish(records, third, 90.005)
    assert policy.progress()["stop_reason"] == "marginal_gain_below_threshold"
    assert submit(policy, "another")["status"] == "not_submitted"


@pytest.mark.parametrize("changes", [{"seed": 1}, {"parameters": {"restarts": 128}}, {"config_id": "thorough"}, {"version": "new-code"}])
def test_seed_profile_parameter_and_version_changes_do_not_bypass_family_stagnation(monkeypatch, changes):
    policy, records, _ = search(monkeypatch)
    finish(records, submit(policy, "local"), 90)
    result = submit(policy, "local", **changes)
    assert result["status"] == "not_submitted"
    policy.experiments.submit_batch.assert_called_once()


def test_unseen_low_gain_family_and_failed_solve_do_not_establish_convergence(monkeypatch):
    policy, records, _ = search(monkeypatch)
    finish(records, submit(policy, "wide"), 70)
    assert not policy.progress()["family_switch_required"]
    assert policy.progress()["stop_reason"] is None
    failed = submit(policy, "local")
    records[failed["experiments"][0]["experiment_id"]].update(status="failed", valid=False)
    assert not policy.progress()["last_batch_repeated_family"]
    assert policy.progress()["stop_reason"] is None


def test_four_batches_can_continue_improving_without_being_cut_at_two(monkeypatch):
    policy, records, _ = search(monkeypatch)
    for index in range(4):
        result = submit(policy, "local")
        finish(records, result, 91 + index)
        assert policy.progress()["batches_remaining"] == 3 - index
    assert policy.progress()["best_expected_value"] == 94
    assert policy.progress()["stop_reason"] == "batch_limit_reached"
    assert submit(policy, "wide")["status"] == "not_submitted"


def test_submission_rechecks_time_and_slots_without_registration_side_effects(monkeypatch):
    policy, _, clock = search(monkeypatch)
    assert policy.submit([{}, {}, {}], None, registrations=[{}], baseline_experiment_id="baseline")["status"] == "not_submitted"
    assert policy.progress()["remaining_search_seconds"] == 20
    clock.now = 121
    assert policy.progress()["remaining_search_seconds"] == 0
    result = policy.submit([{}], None, registrations=[{}], baseline_experiment_id="baseline")
    assert result["reason"] == "search_budget_reserved_for_delivery"
    policy.experiments.submit_batch.assert_not_called()


def test_long_reasoning_and_preparation_use_search_budget_without_idle_cutoff(monkeypatch):
    policy, records, clock = search(monkeypatch)
    policy.deadline = 1000
    policy.progress()
    clock.now += 180
    assert policy.progress()["stop_reason"] is None
    submission = submit(policy, "new_algorithm")
    finish(records, submission, 91)
    clock.now += 180
    assert policy.progress()["stop_reason"] is None
    clock.now = 1000
    assert policy.progress()["stop_reason"] == "search_budget_reserved_for_delivery"

    policy, records, clock = search(monkeypatch)
    policy.deadline = 1000
    submission = submit(policy, "local")
    clock.now += 46
    assert policy.progress()["pending_experiments"] == 1
    assert policy.progress()["stop_reason"] is None
    finish(records, submission, 91)
    assert policy.progress()["stop_reason"] is None


def test_certified_gap_and_numerical_batch_comparisons(monkeypatch):
    policy, records, clock = search(monkeypatch)
    policy.upper_bound = {"kind": "test", "value": 90.00001}
    assert policy.progress()["stop_reason"] == "certified_gap_below_threshold"
    policy.upper_bound = {"kind": "test", "value": 100}
    candidate = submit(policy, "local")
    finish(records, candidate, 92)
    comparison, = policy.progress()["comparisons"]
    assert comparison["before"] == 90 and comparison["after"] == 92 and comparison["gain"] == 2
