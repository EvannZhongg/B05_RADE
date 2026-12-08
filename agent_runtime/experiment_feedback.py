"""Bound model feedback while keeping complete experiment evidence on disk."""

from copy import deepcopy


def summarize_warnings(warnings: list[dict], completed: list[dict]) -> dict:
    groups = {}
    for warning in warnings:
        key = (warning["code"], warning.get("phase"), warning.get("arm"))
        group = groups.setdefault(key, {"code": key[0], "phase": key[1], "arm": key[2], "count": 0})
        group["count"] += 1
    records = [*warnings, *completed]
    samples = []
    if records:
        for record in (records[0], max(records, key=lambda item: item.get("overrun_seconds", 0)), records[-1]):
            sample = {key: record[key] for key in (
                "code", "phase", "arm", "completed_checks", "elapsed_seconds", "budget_seconds",
                "maximum_seconds", "overrun_seconds",
            ) if key in record}
            case = record.get("case")
            if case is not None:
                sample["case"] = {"shape": [len(case["P"]), len(case["v"])],
                                  "seed": case["seed"], "mechanism_enabled": case["mechanism_enabled"],
                                  "budget_seconds": case["budget_seconds"]}
            if sample not in samples:
                samples.append(sample)
    return {"count": len(warnings), "groups": list(groups.values()),
            "maximum_overrun_seconds": max((item.get("overrun_seconds", 0) for item in records), default=0),
            "samples": samples}


def summarize_analysis(evidence: dict) -> dict:
    analysis = deepcopy(evidence)
    analysis.pop("incumbent", None)
    properties = analysis.get("properties", {})
    measurements = properties.pop("measurements", None)
    if measurements is not None:
        properties["measurement_count"] = len(measurements)
    violations = properties.pop("deadline_violations", [])
    if violations:
        properties["deadline_violation_count"] = len(violations)
        properties["maximum_overrun_seconds"] = max(item.get("overrun_seconds", 0) for item in violations)
    warnings = analysis.pop("warnings", [])
    completed = analysis.pop("deadline_violations", [])
    if warnings or violations or completed:
        analysis["warning_summary"] = summarize_warnings(warnings, [*violations, *completed])
    for arm in analysis.get("ablation", {}).get("arms", {}).values():
        arm.pop("allocation", None)
    return analysis


def progress_notification(evidence: dict, evidence_ref: str, worker_mode: str) -> dict:
    analysis = summarize_analysis(evidence)
    properties = analysis.get("properties", {})
    return {"worker_mode": worker_mode,
            "properties": {"checks": properties.get("checks", 0), "correctness": properties.get("correctness", "running"),
                           "deadline_compliant": properties.get("deadline_compliant")},
            "warning_summary": analysis["warning_summary"], "evidence_ref": evidence_ref}


def result_notification(output: dict) -> dict:
    result = deepcopy(output)
    for key in ("provenance", "entrypoint", "execution"):
        result.pop(key, None)
    analysis = result.get("analysis", {})
    analysis.pop("preflight_timings", None)
    for arm in analysis.get("ablation", {}).get("arms", {}).values():
        arm.pop("timings", None)
    comparison = result.get("comparison", {})
    if comparison.get("expected_value_effect") != "improved":
        comparison.pop("top_improvements", None)
        comparison.pop("top_regressions", None)
    return result
