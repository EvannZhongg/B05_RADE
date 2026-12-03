"""Register strategies and validate the configurations exposed to the Agent."""

import json
from copy import deepcopy
from dataclasses import replace

from jsonschema import Draft202012Validator, SchemaError, ValidationError

from .base import Strategy, StrategyProfile


class StrategyRegistry:
    def __init__(self, strategies: tuple[Strategy, ...], *, max_timeout_seconds: int) -> None:
        self._strategies: dict[str, Strategy] = {}
        self._max_timeout_seconds = max_timeout_seconds
        for strategy in strategies:
            self.register(strategy)

    def register(self, strategy: Strategy) -> None:
        """Validate and publish a solver definition without importing its code."""
        strategy_id = strategy.strategy_id
        if not strategy_id or strategy_id in self._strategies:
            raise ValueError(f"Invalid or duplicate strategy_id: {strategy_id!r}")
        try:
            Draft202012Validator.check_schema(strategy.parameter_schema)
        except SchemaError as error:
            raise ValueError(error.message) from error
        if not strategy.profiles:
            raise ValueError("A strategy must declare at least one profile")
        for config_id, profile in strategy.profiles.items():
            if not config_id:
                raise ValueError("config_id must be non-empty")
            self._validate_profile(strategy, profile)
        self._strategies[strategy_id] = deepcopy(strategy)

    def discover(self) -> list[dict]:
        strategies = []
        for strategy in self._strategies.values():
            configs = []
            for config_id, profile in strategy.profiles.items():
                configs.append({
                    "config_id": config_id,
                    "parameters": deepcopy(profile.parameters),
                    "seed": profile.seed,
                    "timeout_seconds": profile.timeout_seconds,
                })
            strategies.append({
                "strategy_id": strategy.strategy_id,
                "version": strategy.version,
                "description": strategy.description,
                "parameter_schema": deepcopy(strategy.parameter_schema),
                "configs": configs,
            })
        return strategies

    def resolve(
        self, strategy_id: str, config_id: str, *,
        parameters: dict[str, object] | None = None, seed: int | None = None,
    ) -> tuple[Strategy, StrategyProfile]:
        strategy = self._strategies.get(strategy_id)
        if strategy is None:
            raise ValueError(f"Unknown strategy_id: {strategy_id}")
        profile = strategy.profiles.get(config_id)
        if profile is None:
            raise ValueError(f"Unknown config_id for strategy {strategy_id}: {config_id}. "
                             f"Available configurations: {', '.join(strategy.profiles)}")
        if parameters is not None and not isinstance(parameters, dict):
            raise ValueError("parameters must be an object")
        effective = deepcopy(profile.parameters)
        if parameters is not None:
            effective.update(deepcopy(parameters))
        profile = replace(profile, parameters=effective, seed=profile.seed if seed is None else seed)
        try:
            self._validate_profile(strategy, profile)
        except ValueError as error:
            raise ValueError(f"Invalid profile {strategy_id}/{config_id}: {error}") from error
        return deepcopy(strategy), profile

    def _validate_profile(self, strategy: Strategy, profile: StrategyProfile) -> None:
        if type(profile.seed) is not int or profile.seed < 0:
            raise ValueError("seed must be a non-negative integer")
        timeout = profile.timeout_seconds
        if type(timeout) is not int or not 1 <= timeout <= self._max_timeout_seconds:
            raise ValueError(f"timeout_seconds must be an integer in [1, {self._max_timeout_seconds}]")
        try:
            Draft202012Validator(strategy.parameter_schema).validate(profile.parameters)
            json.dumps(profile.parameters, allow_nan=False)
        except ValidationError as error:
            raise ValueError(error.message) from error
        except TypeError as error:
            raise ValueError(str(error)) from error
