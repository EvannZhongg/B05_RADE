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
