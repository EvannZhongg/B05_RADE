"""Model feedback preserves decisions without repeating accumulated evidence."""

from copy import deepcopy
import json

import pytest

from agent_runtime.experiment_feedback import progress_notification, result_notification, summarize_analysis


def warning(index):
    return {"code": "cooperative_deadline_exceeded", "phase": "property_checks",
            "elapsed_seconds": .04 + index, "budget_seconds": .02, "overrun_seconds": .02 + index,
            "completed_checks": index,
            "case": {"P": [[.5]], "v": [10], "incumbent": [0], "seed": 0,
                     "parameters": {"unrelated_payload": "x" * 20000},
                     "mechanism_enabled": True, "budget_seconds": .02}}


def test_many_warnings_have_bounded_feedback_and_complete_evidence():
    warnings = [warning(index) for index in range(22)]
    evidence = {"warnings": warnings, "incumbent": [0] * 500,
                "properties": {"correctness": "passed", "checks": 88, "deadline_compliant": False,
                               "measurements": [{"allocation": [0]}] * 88, "deadline_violations": warnings},
                "ablation": {"comparable": False, "mechanism_delta": None,
                             "observed_mechanism_delta": 5,
                             "arms": {"enabled": {"allocation": [0] * 500, "expected_value": 10}}}}
    original = deepcopy(evidence)
    notification = progress_notification(evidence, "experiments/one/evidence.json", "check")
    assert len(json.dumps(notification)) < 2000
    assert notification["warning_summary"]["count"] == 22
    assert notification["warning_summary"]["maximum_overrun_seconds"] == 21.02
    assert len(notification["warning_summary"]["samples"]) <= 3
    assert "unrelated_payload" not in json.dumps(notification)
    summary = summarize_analysis(evidence)
    assert summary["properties"]["measurement_count"] == 88
    assert summary["properties"]["deadline_violation_count"] == 22
    assert summary["properties"]["correctness"] == "passed"
    assert summary["ablation"]["comparable"] is False
    assert summary["ablation"]["mechanism_delta"] is None
    assert summary["ablation"]["observed_mechanism_delta"] == 5
    assert evidence == original


@pytest.mark.parametrize("effect", ["regressed", "unchanged", "unavailable"])
def test_unhelpful_results_keep_outcome_and_diagnostic_without_detailed_task_deltas(effect):
    output = {"status": "failed" if effect == "unavailable" else "completed", "valid": effect != "unavailable",
              "strategy_id": "candidate", "parameters": {"rounds": 2},
              "diagnostic": {"code": "input_mutation", "diagnostic_ref": "experiments/one/diagnostic.json"},
              "comparison": {"expected_value_effect": effect, "expected_value_delta": -1,
                             "regressed_task_count": 3, "top_improvements": [1], "top_regressions": [2]},
              "provenance": {"request": "audit"}, "execution": {"started_at": "now"},
              "analysis": {"evidence_ref": "experiments/one/evidence.json", "preflight_timings": {"numpy": 1},
                           "ablation": {"comparable": False, "arms": {"enabled": {"timings": {"numpy": 1},
                                                                                     "expected_value": 10}}}}}
    feedback = result_notification(output)
    assert feedback["status"] == output["status"] and feedback["valid"] == output["valid"]
    assert feedback["diagnostic"] == output["diagnostic"]
    assert feedback["parameters"] == output["parameters"]
    assert feedback["comparison"]["expected_value_effect"] == effect
    assert feedback["comparison"]["regressed_task_count"] == 3
    assert "top_regressions" not in feedback["comparison"]
    assert "provenance" not in feedback and "execution" not in feedback
    assert output["analysis"]["preflight_timings"] == {"numpy": 1}
