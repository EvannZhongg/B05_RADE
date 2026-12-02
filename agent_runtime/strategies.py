"""Persist solver registrations and source snapshots within one run."""

import json
from copy import deepcopy
from hashlib import sha256

from jsonschema import Draft202012Validator, ValidationError

from agent_core import Workspace
from agent_core.atomic import atomic_write_bytes
from agent_core.execution.process import MAX_COMMAND_TIMEOUT_SECONDS
from rade_tasks.algorithms.base import Strategy, StrategyProfile
from rade_tasks.algorithms.registry import StrategyRegistry


REGISTRATION_SCHEMA = {
    "type": "object",
    "properties": {
        "strategy_id": {"type": "string", "minLength": 1},
        "source_path": {"type": "string", "minLength": 1},
        "function": {"type": "string", "pattern": "^[A-Za-z_][A-Za-z0-9_]*$"},
        "description": {"type": "string", "minLength": 1},
        "parameter_schema": {"type": "object"},
        "profiles": {
            "type": "object", "minProperties": 1,
            "propertyNames": {"minLength": 1},
            "additionalProperties": {
                "type": "object",
                "properties": {
                    "parameters": {"type": "object"},
                    "seed": {"type": "integer", "minimum": 0},
                    "timeout_seconds": {
                        "type": "integer", "minimum": 1, "maximum": MAX_COMMAND_TIMEOUT_SECONDS,
                    },
                },
                "required": ["parameters", "seed", "timeout_seconds"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["strategy_id", "source_path", "description", "parameter_schema", "profiles"],
    "additionalProperties": False,
}


class RunStrategies:
    def __init__(self, builtins: tuple[Strategy, ...], files: Workspace) -> None:
        self._builtins = builtins
        self._files = files
        self._manifest = files.path.parent / "strategies.json"
        self._entries = json.loads(self._manifest.read_text(encoding="utf-8")) if self._manifest.exists() else {}
        self.registry = self._build_registry(self._entries)

    def _build_registry(self, entries: dict) -> StrategyRegistry:
        registry = StrategyRegistry(self._builtins, max_timeout_seconds=MAX_COMMAND_TIMEOUT_SECONDS)
        for entry in entries.values():
            registry.register(Strategy(
                strategy_id=entry["strategy_id"], version=entry["version"],
                description=entry["description"],
                entrypoint=f'{self._files.resolve_path(entry["snapshot_ref"])}:{entry["function"]}',
                parameter_schema=entry["parameter_schema"],
                profiles={name: StrategyProfile(**profile) for name, profile in entry["profiles"].items()},
            ))
        return registry

    def register(
        self, arguments: dict, *, config_id: str | None = None,
        parameters: dict[str, object] | None = None, seed: int | None = None,
    ) -> dict:
        try:
            Draft202012Validator(REGISTRATION_SCHEMA).validate(arguments)
        except ValidationError as error:
            raise ValueError(error.message) from error
        strategy_id = arguments["strategy_id"]
        if any(strategy.strategy_id == strategy_id for strategy in self._builtins):
            raise ValueError(f"Cannot replace built-in strategy: {strategy_id}")
        source = self._files.resolve_path(arguments["source_path"])
        if source.suffix != ".py":
            raise ValueError("source_path must refer to a Python .py file within this run's files directory")
        code = source.read_bytes()
        # Syntax validation must not execute Agent-authored code in the host process.
        compile(code, str(source), "exec")
        version = sha256(code).hexdigest()
        snapshot_ref = f"strategies/{version}/solver.py"
        entry = {**deepcopy(arguments), "version": version, "snapshot_ref": snapshot_ref}
        entry.setdefault("function", "solve")
        entries = {**self._entries, strategy_id: entry}
        registry = self._build_registry(entries)
        if config_id is not None:
            registry.resolve(strategy_id, config_id, parameters=parameters, seed=seed)
        atomic_write_bytes(self._files.resolve_path(snapshot_ref), code)
        atomic_write_bytes(self._manifest, json.dumps(entries, allow_nan=False).encode("utf-8"))
        self._entries, self.registry = entries, registry
        return next(item for item in self.discover() if item["strategy_id"] == strategy_id)

    def discover(self) -> list[dict]:
        strategies = self.registry.discover()
        for strategy in strategies:
            entry = self._entries.get(strategy["strategy_id"])
            if entry is not None:
                strategy.update(source_path=entry["source_path"], snapshot_ref=entry["snapshot_ref"])
        return strategies
