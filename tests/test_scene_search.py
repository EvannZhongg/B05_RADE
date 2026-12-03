"""Admission and stopping depend on current-scene measurements, not model claims."""
from types import SimpleNamespace
from unittest.mock import Mock

from agent_runtime.scene_search import SceneSearch


def search(monkeypatch):
    clock = SimpleNamespace(now=100)
    monkeypatch.setattr("agent_runtime.scene_search.monotonic", lambda: clock.now)
    records = {"baseline": {"experiment_id": "baseline", "status": "completed", "valid": True,
                            "metrics": {"expected_value": 80}},
               "fast": {"experiment_id": "fast", "status": "completed", "valid": True,
                        "metrics": {"expected_value": 90}}}
    jobs = {key: SimpleNamespace(job_id=key, kind="experiment", turn_id="current") for key in records}
    # A different task's stronger result must not determine the current task's gain.
    jobs["foreign"] = SimpleNamespace(job_id="foreign", kind="experiment", turn_id="other")
    experiments = Mock()
    experiments.get.side_effect = records.__getitem__
    policy = SceneSearch(experiments, SimpleNamespace(jobs=jobs), "current", 120, 100)
    return policy, records, jobs, clock


def test_low_gain_is_measured_against_pre_batch_best_and_stops_new_submissions(monkeypatch):
    policy, records, jobs, _ = search(monkeypatch)
    policy.experiments.submit_batch.return_value = {"experiments": [{"experiment_id": "candidate"}]}
    records["candidate"] = {"experiment_id": "candidate", "status": "running", "valid": None, "metrics": None}
    result = policy.submit([{"strategy_id": "s"}], None, registrations=None, baseline_experiment_id="baseline")
    jobs["candidate"] = SimpleNamespace(job_id="candidate", kind="experiment", turn_id="current")
    assert result["search"]["best_expected_value"] == 90
    assert policy.submit([{}], None, registrations=None, baseline_experiment_id="baseline")["status"] == "not_submitted"
    records["candidate"].update(status="completed", valid=True, metrics={"expected_value": 90.005})
    progress = policy.progress()
    assert progress["stop_reason"] == "marginal_gain_below_threshold"
    assert progress["best_expected_value"] == 90.005
    assert progress["last_batch_gain"] < progress["minimum_gain"]
    assert policy.submit([{}], None, registrations=None, baseline_experiment_id="baseline")["status"] == "not_submitted"
    policy.experiments.submit_batch.assert_called_once()


def test_submission_rechecks_time_and_slots_without_registration_side_effects(monkeypatch):
    policy, _, _, clock = search(monkeypatch)
    assert policy.submit([{}, {}, {}], None, registrations=[{}], baseline_experiment_id="baseline")["status"] == "not_submitted"
    assert policy.progress()["remaining_search_seconds"] == 20
    clock.now = 121
    assert policy.progress()["remaining_search_seconds"] == 0
    result = policy.submit([{}], None, registrations=[{}], baseline_experiment_id="baseline")
    assert result["reason"] == "search_budget_reserved_for_delivery"
    policy.experiments.submit_batch.assert_not_called()
