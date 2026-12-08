"""Built-in allocation strategies assembled by the Runtime."""

from .base import Strategy, StrategyProfile


BUILTIN_STRATEGIES = (
    Strategy(
        strategy_id="marginal_greedy",
        version="2.0.0",
        description=(
            "Visit processing units in original row order (default) or reverse row order "
            "and assign each to the task with the largest increase in expected value."
        ),
        entrypoint="rade_tasks.algorithms.implementations.marginal_greedy:solve",
        parameter_schema={
            "type": "object", "properties": {"reverse_workers": {"type": "boolean"}},
            "additionalProperties": False,
        },
        profiles={
            "default": StrategyProfile(parameters={}, seed=0, timeout_seconds=30),
            "reverse": StrategyProfile(parameters={"reverse_workers": True}, seed=0, timeout_seconds=30),
        },
    ),
    Strategy(
        strategy_id="global_marginal_greedy",
        version="2.0.0",
        description=(
            "Repeatedly choose the largest marginal gain across all unassigned "
            "processing units and tasks; ties use original row, then column order."
        ),
        entrypoint="rade_tasks.algorithms.implementations.global_marginal_greedy:solve",
        parameter_schema={"type": "object", "properties": {}, "additionalProperties": False},
        profiles={"default": StrategyProfile(parameters={}, seed=0, timeout_seconds=30)},
    ),
    Strategy(
        strategy_id="multi_round_hungarian",
        version="3.0.0",
        description=(
            "Repeat maximum-weight Hungarian matching on current marginal gains. "
            "Each round is optimal for its weights; the full allocation is a heuristic."
        ),
        entrypoint="rade_tasks.algorithms.implementations.multi_round_hungarian:solve",
        parameter_schema={"type": "object", "properties": {"kernel": {"enum": ["python", "scipy"]}},
                          "additionalProperties": False},
        profiles={"default": StrategyProfile(parameters={}, seed=0, timeout_seconds=30),
                  "scipy": StrategyProfile(parameters={"kernel": "scipy"}, seed=0, timeout_seconds=30)},
    ),
    Strategy(
        strategy_id="hungarian_local_search",
        version="2.0.0",
        description=(
            "Start from multi-round Hungarian matching, then improve expected value with "
            "single-worker relocations and two-worker task swaps. Verify every accepted move; "
            "seed controls perturbed restarts and the best allocation never regresses. "
            "fast uses a 2-second budget; thorough uses 30 seconds, including matching."
        ),
        entrypoint="rade_tasks.algorithms.implementations.hungarian_local_search:solve",
        parameter_schema={
            "type": "object",
            "properties": {
                "budget_seconds": {
                    "type": "number", "exclusiveMinimum": 0,
                    "description": "Cooperative search budget including matching; the selected profile's process timeout still applies.",
                },
                "restarts": {
                    "type": "integer", "minimum": 0,
                    "description": "Maximum perturbed restarts after improving the matching seed; seed controls perturbations.",
                },
            },
            "required": ["budget_seconds", "restarts"],
            "additionalProperties": False,
        },
        profiles={
            "fast": StrategyProfile(parameters={"budget_seconds": 2, "restarts": 4},
                                    seed=0, timeout_seconds=5),
            "thorough": StrategyProfile(parameters={"budget_seconds": 30, "restarts": 32},
                                        seed=0, timeout_seconds=35),
        },
    ),
    Strategy(
        strategy_id="multi_round_min_cost_flow",
        version="2.0.0",
        description=(
            "Repeat unit-capacity minimum-cost flow matching on current marginal gains. "
            "Each round is optimal for its weights; the full allocation is a heuristic."
        ),
        entrypoint="rade_tasks.algorithms.implementations.multi_round_min_cost_flow:solve",
        parameter_schema={"type": "object", "properties": {}, "additionalProperties": False},
        profiles={"default": StrategyProfile(parameters={}, seed=0, timeout_seconds=300)},
    ),
)

