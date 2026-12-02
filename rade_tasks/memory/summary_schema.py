"""One schema for constrained generation and local candidate validation."""


def _object(properties: dict) -> dict:
    return {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}


SUMMARY_SCHEMA = _object({
    "memories": {
        "type": "array", "maxItems": 1,
        "items": _object({
            "memory_type": {"type": "string", "enum": ["strategy_lesson", "failure_lesson", "scenario_pattern",
                                                           "constraint_lesson", "evaluation_lesson", "decision_lesson"]},
            "title": {"type": "string", "minLength": 1},
            "summary": {"type": "string", "minLength": 1},
            "problem": {"type": ["string", "null"]},
            "cause": {"type": ["string", "null"]},
            "strategy": {"type": ["string", "null"]},
            "outcome": {"type": ["string", "null"]},
            "experience_rule": {"type": "string", "minLength": 1},
            "scenario_features": _object({
                "task_scale": {"type": "string", "enum": ["small", "large"]},
                "worker_capacity": {"type": "string", "enum": ["below_task_count", "at_least_task_count"]},
                "candidate_density": {"type": "string", "enum": ["sparse", "dense"]},
            }),
            "applicable_conditions": _object({"conditions": {"type": "array", "items": {"type": "string"}}}),
            "confidence": {"type": "number", "minimum": 0, "maximum": 1},
            "status": {"type": "string", "enum": ["candidate", "needs_review"]},
            "evidence": {
                "type": "array", "minItems": 1,
                "items": _object({
                    "source_type": {"type": "string", "enum": ["raw_document", "interaction_event"]},
                    "source_id": {"type": "string"},
                    "description": {"type": ["string", "null"]},
                }),
            },
        }),
    },
})
