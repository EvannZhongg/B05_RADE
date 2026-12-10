"""Compact domain facts for experience extraction; raw archives stay intact."""

import json

from ..scene import SceneState
from ..experiments import measured_outcome


def _profile(profile: dict) -> dict:
    result = {key: profile[key] for key in ("strategy_id", "config_id", "version", "seed", "timeout_seconds") if key in profile}
    parameters = profile.get("parameters", {})
    if isinstance(parameters, str):
        parameters = json.loads(parameters)
    result["parameters"] = parameters if len(json.dumps(parameters)) <= 2048 else {"omitted": "Large parameter set; inspect archived evidence"}
    return result


def summary_content(kind: str, content: object) -> dict:
    """Project only measured outcomes, effective configurations and reflection claims."""
    if kind == "scene":
        return {"scene_statistics": SceneState(content if isinstance(content, str) else json.dumps(content)).summary()}
    if isinstance(content, str):
        content = json.loads(content)
    if kind == "final_result":
        return {"delivered": True}
    if kind == "reflection":
        proposal = content.get("proposal", {})
        return {
            **{key: content[key] for key in ("reflection_id", "knowledge_id", "status", "observed_effect", "reason") if key in content},
            "proposal": {key: value[:2000] if isinstance(value, str) else value for key, value in proposal.items()
                         if key in {"hypothesis", "conclusion", "experiment_id", "reference_experiment_id", "expected_value_effect"}},
            "evidence": [{"experiment_id": item.get("experiment_id"), "expected_value": item.get("expected_value"),
                          "profile": _profile(item.get("profile", {})), "outcome": item.get("outcome")}
                         for item in content.get("evidence", [])[:2]],
        }
    if kind in {"job_completed", "job_failed", "job_cancelled", "job_interrupted"}:
        result = content.get("result_summary") or {}
        metrics = result.get("metrics") or {}
        comparison = result.get("comparison") or {}
        return {
            "experiment_id": content.get("job_id"), "status": result.get("status", kind.removeprefix("job_")),
            "configuration": _profile(content.get("configuration", {})),
            "valid": result.get("valid"), "elapsed_seconds": content.get("elapsed_seconds"),
            "metrics": {key: metrics[key] for key in ("expected_value", "total_value", "assigned_workers", "covered_tasks") if key in metrics},
            "comparison": {key: comparison[key] for key in ("baseline_experiment_id", "baseline_expected_value", "expected_value_delta") if key in comparison},
            "diagnostic": str(result.get("diagnostic") or content.get("error") or "")[:800],
            "outcome": measured_outcome(content["job_id"], content["configuration"], {
                           **result, "status": result.get("status", kind.removeprefix("job_")),
                       })
                       if content.get("configuration") else None,
        }
    if kind == "error":
        return {key: str(content[key])[:800] for key in ("type", "code", "message") if key in content}
    raise ValueError(f"Unsupported summary evidence: {kind}")
