"""Experiment records and comparisons over independently evaluated allocations."""

from collections.abc import Callable
from copy import deepcopy
from dataclasses import asdict, dataclass, field
import json
from math import isclose


@dataclass(frozen=True)
class ExperimentRecord:
    experiment_id: str
    strategy_id: str
    config_id: str
    parameters: dict[str, object]
    version: str
    seed: int
    timeout_seconds: int
    scene_digest: str
    task_id: str
    status: str
    elapsed_seconds: float | None
    solver_elapsed_seconds: float | None
    valid: bool | None
    metrics: dict[str, object] | None
    task_metrics: list[dict[str, object]] | None
    diagnostic: dict[str, object] | None
    result_ref: str | None
    allocation_digest: str | None
    provenance: dict[str, object] = field(default_factory=dict)
    analysis: dict[str, object] = field(default_factory=dict)

    @property
    def outcome(self) -> dict:
        record = asdict(self)
        return measured_outcome(self.experiment_id, record, record)


def measured_outcome(experiment_id: str, configuration: dict, result: dict) -> dict:
    """Describe the retained result separately from the submitted experiment recipe.

    An authored experiment returns the best of three arms. Its recipe reruns that
    experiment with a current-scene incumbent; it does not execute only the winner.
    """
    recipe = {key: configuration[key] for key in ("strategy_id", "config_id", "version")}
    parameters = configuration["parameters"]
    recipe.update(parameters=json.loads(parameters) if isinstance(parameters, str) else deepcopy(parameters),
                  seed=int(configuration["seed"]))
    score = (result.get("metrics") or {}).get("expected_value")
    ablation = (result.get("analysis") or {}).get("ablation")
    comparison = None
    if ablation is not None:
        comparable = ablation["comparable"]
        comparison = {
            "arm_expected_values": {name: arm.get("expected_value") for name, arm in ablation["arms"].items()},
            "comparable": comparable,
            "mechanism_delta": ablation["mechanism_delta"] if comparable else None,
            "versus_continuation_delta": ablation["versus_continuation_delta"] if comparable else None,
            "attribution": ablation["attribution"],
            "budget_seconds_per_arm": ablation["budget_seconds_per_arm"],
        }
    return {
        "experiment_id": experiment_id, "status": result.get("status"), "valid": result.get("valid"),
        "selected_arm": ablation.get("selected_arm") if ablation is not None else "direct" if score is not None else None,
        "expected_value": score, "ablation": comparison,
        "recipe_scope": "submitted_experiment", "recipe": recipe,
        "incumbent_experiment_id": configuration.get("incumbent_experiment_id")
                                   or configuration.get("provenance", {}).get("incumbent_experiment_id"),
    }


def query_experiment(
    lookup: Callable[[str], ExperimentRecord], experiment_id: str, baseline_experiment_id: str | None,
) -> dict:
    experiment = lookup(experiment_id)
    result = asdict(experiment)
    result["outcome"] = experiment.outcome
    del result["scene_digest"]
    del result["task_id"]
    del result["allocation_digest"]
    del result["task_metrics"]
    if baseline_experiment_id is None:
        return result

    baseline = lookup(baseline_experiment_id)
    if baseline.scene_digest != experiment.scene_digest:
        raise ValueError("Baseline and experiment must use the same scene snapshot")
    result["comparison"] = compare_experiment(experiment.metrics, experiment.task_metrics, baseline, detailed=True)
    return result


def compare_experiment(
    metrics: dict | None, task_metrics: list[dict] | None, baseline: ExperimentRecord, *, detailed: bool = False,
) -> dict:
    """Compare evaluated evidence, bounding task feedback for the normal Agent loop."""
    score = metrics["expected_value"] if metrics is not None else None
    baseline_score = baseline.metrics["expected_value"] if baseline.metrics is not None else None
    result = {
        "baseline_experiment_id": baseline.experiment_id,
        "baseline_status": baseline.status,
        "baseline_expected_value": baseline_score,
        "expected_value_delta": (
            score - baseline_score if score is not None and baseline_score is not None else None
        ),
    }
    delta = result["expected_value_delta"]
    result["expected_value_effect"] = (
        "unavailable" if delta is None else
        "unchanged" if isclose(score, baseline_score, rel_tol=1e-12, abs_tol=1e-12) else
        "improved" if delta > 0 else "regressed"
    )
    result["below_baseline"] = result["expected_value_effect"] == "regressed"
    deltas = [
        {
            "task_index": task["task_index"],
            "baseline_expected_value": reference["expected_value"],
            "expected_value": task["expected_value"],
            "expected_value_delta": task["expected_value"] - reference["expected_value"],
            "assigned_workers_delta": task["assigned_workers"] - reference["assigned_workers"],
        }
        for task, reference in zip(task_metrics, baseline.task_metrics)
    ] if task_metrics is not None and baseline.task_metrics is not None else None
    if detailed:
        result["task_deltas"] = deltas
    elif deltas is not None:
        improvements = sorted((task for task in deltas if task["expected_value_delta"] > 0),
                              key=lambda task: (-task["expected_value_delta"], task["task_index"]))
        regressions = sorted((task for task in deltas if task["expected_value_delta"] < 0),
                             key=lambda task: (task["expected_value_delta"], task["task_index"]))
        result.update(
            improved_task_count=len(improvements), regressed_task_count=len(regressions),
            unchanged_task_count=len(deltas) - len(improvements) - len(regressions),
            top_improvements=improvements[:5], top_regressions=regressions[:5],
        )
    return result
