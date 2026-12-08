"""Contracts for task allocation algorithms and their configurations."""

from dataclasses import dataclass
from typing import Protocol

from ..scene import SceneSnapshot


class Solver(Protocol):
    """Solve using Python directly or by adapting a separate executable."""

    def __call__(
        self, scene: SceneSnapshot, parameters: dict[str, object], *, seed: int,
    ) -> list[int]:
        """Return a new list with one zero-based task index per original row of P.

        Do not modify scene or parameters. Return the allocation itself, not
        metrics; execution independently validates and evaluates the result.
        """
        ...


class ImprovementSolver(Protocol):
    """Authored contract v3: immutable inputs, warm start and isolated mechanism."""

    def __call__(self, scene: SceneSnapshot, parameters: dict[str, object], *, seed: int,
                 incumbent: list[int], deadline: float, mechanism_enabled: bool) -> list[int]:
        """Return a complete nonregressing allocation before monotonic deadline.

        P and v are tuples. Copy incumbent before changing it. An expired
        deadline returns its unchanged copy. Disable only the new mechanism
        when mechanism_enabled=False, retaining identical initialization and
        existing search. Consume the return values of improvement functions.
        """
        ...


@dataclass(frozen=True)
class StrategyProfile:
    parameters: dict[str, object]
    seed: int
    timeout_seconds: int


@dataclass(frozen=True)
class Strategy:
    strategy_id: str
    version: str
    description: str
    entrypoint: str  # Installed module or absolute Python file, followed by :function.
    parameter_schema: dict[str, object]
    profiles: dict[str, StrategyProfile]
