"""Register current run strategies and resolve immutable shared execution versions."""

import json
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import re
from collections.abc import Callable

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


def _execution_version(entry: dict) -> str:
    definition = {key: entry[key] for key in ("strategy_id", "parameter_schema", "profiles", "function", "source_digest", "contract_version")}
    return sha256(json.dumps(definition, sort_keys=True, allow_nan=False).encode("utf-8")).hexdigest()


class RunStrategies:
    def __init__(self, builtins: tuple[Strategy, ...], files: Workspace, directory: Path) -> None:
        self._builtins = builtins
        self._files = files
        self._directory = directory
        self._manifest = files.path.parent / "strategies.json"
        self._entries = json.loads(self._manifest.read_text(encoding="utf-8")) if self._manifest.exists() else {}
        self.registry = self._build_registry(self._entries)

    def _strategy(self, entry: dict) -> Strategy:
        return Strategy(
            strategy_id=entry["strategy_id"], version=entry["version"], description=entry["description"],
            entrypoint=f'{self._files.resolve_path(entry["snapshot_ref"])}:{entry["function"]}',
            parameter_schema=entry["parameter_schema"],
            profiles={name: StrategyProfile(**profile) for name, profile in entry["profiles"].items()},
        )

    def _build_registry(self, entries: dict) -> StrategyRegistry:
        registry = StrategyRegistry(self._builtins, max_timeout_seconds=MAX_COMMAND_TIMEOUT_SECONDS)
        for entry in entries.values():
            registry.register(self._strategy(entry))
        return registry

    def register(
        self, arguments: dict, *, config_id: str | None = None,
        parameters: dict[str, object] | None = None, seed: int | None = None,
        source_code: bytes | None = None,
        audit: Callable[[str, dict], None] | None = None,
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
        code = source.read_bytes() if source_code is None else source_code
        # Syntax validation must not execute Agent-authored code in the host process.
        compile(code, str(source), "exec")
        entry = {**deepcopy(arguments), "source_digest": sha256(code).hexdigest(),
                 "function": arguments.get("function", "solve"), "contract_version": 3}
        version = _execution_version(entry)
        snapshot_ref = f"strategies/{version}/solver.py"
        entry.update(version=version, snapshot_ref=snapshot_ref)
        entries = {**self._entries, strategy_id: entry}
        registry = self._build_registry(entries)
        if config_id is not None:
            registry.resolve(strategy_id, config_id, parameters=parameters, seed=seed)
        writes = [
            (self._files.resolve_path(snapshot_ref), code),
            (self._directory / version / "solver.py", code),
            (self._directory / version / "definition.json", json.dumps(entry, allow_nan=False).encode("utf-8")),
            (self._manifest, json.dumps(entries, allow_nan=False).encode("utf-8")),
        ]
        for path, data in writes:
            if audit is not None:
                audit("write_started", {"path": str(path), "digest": sha256(data).hexdigest()})
            atomic_write_bytes(path, data)
            if path == self._manifest:
                self._entries, self.registry = entries, registry
            if audit is not None:
                audit("write_completed", {"path": str(path), "digest": sha256(data).hexdigest()})
        return next(item for item in self.discover() if item["strategy_id"] == strategy_id)

    def resolve(self, strategy_id: str, config_id: str, *, version: str | None = None,
                parameters: dict | None = None, seed: int | None = None,
                materialize: bool = True) -> tuple[Strategy, StrategyProfile]:
        if version is None and strategy_id in self._entries:
            version = self._entries[strategy_id]["version"]
        if version is None or any(item.strategy_id == strategy_id for item in self._builtins):
            strategy, profile = self.registry.resolve(strategy_id, config_id, parameters=parameters, seed=seed)
            if version is not None and strategy.version != version:
                raise ValueError(f"Unavailable strategy version: {strategy_id}@{version}; available version is {strategy.version}")
            return strategy, profile
        if not re.fullmatch(r"[0-9a-f]{64}", version):
            raise ValueError("Authored strategy version must be the SHA-256 execution version returned by registration")
        directory = self._directory / version
        try:
            entry = json.loads((directory / "definition.json").read_text(encoding="utf-8"))
            code = (directory / "solver.py").read_bytes()
            if (entry["strategy_id"] != strategy_id or entry["version"] != version or _execution_version(entry) != version
                    or sha256(code).hexdigest() != entry["source_digest"] or entry["snapshot_ref"] != f"strategies/{version}/solver.py"):
                raise ValueError(f"Strategy snapshot integrity check failed: {strategy_id}@{version}")
            strategy = self._strategy(entry)
        except FileNotFoundError:
            raise ValueError(f"Unavailable strategy version: {strategy_id}@{version}; register its source before testing") from None
        except (KeyError, TypeError, json.JSONDecodeError) as error:
            raise ValueError(f"Strategy snapshot integrity check failed: {strategy_id}@{version}") from error
        registry = StrategyRegistry((strategy,), max_timeout_seconds=MAX_COMMAND_TIMEOUT_SECONDS)
        strategy, profile = registry.resolve(strategy_id, config_id, parameters=parameters, seed=seed)
        if materialize:
            atomic_write_bytes(self._files.resolve_path(entry["snapshot_ref"]), code)
        return strategy, profile

    def availability(self, profile: dict) -> dict:
        try:
            self.resolve(profile["strategy_id"], profile["config_id"], version=profile["version"],
                         parameters=profile["parameters"], seed=profile["seed"], materialize=False)
        except (ValueError, OSError) as error:
            return {**profile, "available": False, "unavailable_reason": str(error)}
        return {**profile, "available": True}

    def discover(self) -> list[dict]:
        strategies = self.registry.discover()
        for strategy in strategies:
            entry = self._entries.get(strategy["strategy_id"])
            if entry is not None:
                strategy.update(source_path=entry["source_path"], snapshot_ref=entry["snapshot_ref"])
        return strategies
