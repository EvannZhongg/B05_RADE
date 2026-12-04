"""Runtime switches for optional domain-memory work.

The Session Journal and reflection verification are core Runtime services and
are intentionally outside these switches.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class MemoryPipelineConfig:
    enabled: bool = True
    archive_enabled: bool = True
    quick_summary_enabled: bool = True
    deep_summary_enabled: bool = False
    failure_experience_enabled: bool = True
    graph_enabled: bool = True
    evolution_enabled: bool = True
    query_enabled: bool = True
    database_path: Path | None = None
    generation_limit: int = 20
    recovery_limit: int = 500
    generation_time_budget_seconds: int = 10
    recovery_time_budget_seconds: int = 30


def load_memory_pipeline_config(directory: Path) -> MemoryPipelineConfig:
    path = Path(directory) / "long_term_memory.json"
    if not path.is_file():
        return MemoryPipelineConfig(database_path=Path(directory) / "knowledge.sqlite3")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("long_term_memory.json must contain a JSON object")
    allowed = {name for name in MemoryPipelineConfig.__dataclass_fields__}
    if set(data) - allowed:
        raise ValueError("long_term_memory.json has unknown configuration fields")
    flags = ("enabled", "archive_enabled", "quick_summary_enabled", "deep_summary_enabled",
             "failure_experience_enabled", "graph_enabled", "evolution_enabled",
             "query_enabled")
    if any(name in data and type(data[name]) is not bool for name in flags):
        raise ValueError("long-term-memory switches must be booleans")
    for name, upper in (("generation_limit", 100), ("recovery_limit", 500),
                        ("generation_time_budget_seconds", 120),
                        ("recovery_time_budget_seconds", 120)):
        value = data.get(name, getattr(MemoryPipelineConfig(), name))
        if type(value) is not int or not 1 <= value <= upper:
            raise ValueError(f"long_term_memory.{name} must be between 1 and {upper}")
    configured = data.get("database_path", "knowledge.sqlite3")
    if not isinstance(configured, str) or not configured.strip():
        raise ValueError("long_term_memory.database_path must be a nonempty path")
    database = Path(configured)
    if not database.is_absolute():
        database = Path(directory) / database
    return MemoryPipelineConfig(**{name: data[name] for name in flags if name in data},
                                database_path=database,
                                generation_limit=data.get("generation_limit", 20),
                                recovery_limit=data.get("recovery_limit", 500),
                                generation_time_budget_seconds=data.get("generation_time_budget_seconds", 10),
                                recovery_time_budget_seconds=data.get("recovery_time_budget_seconds", 30))
