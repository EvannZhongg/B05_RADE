"""Read a verified governance snapshot on the caller's SQLite transaction."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping

from .knowledge_governance_write import GovernanceWriteError, _meta, _verified_history


@dataclass(frozen=True)
class GovernanceStateView:
    state: str | None
    action_id: str | None
    event_seq: int | None


@dataclass(frozen=True)
class VerifiedGovernanceSnapshot:
    database_instance_id: str
    governance_schema_version: int
    states: Mapping[tuple[str, int], GovernanceStateView]
    legacy_targets: frozenset[tuple[str, int]]
    verified: bool = True

    def for_target(self, memory_id: str, memory_version: int) -> GovernanceStateView:
        target = (memory_id, memory_version)
        if target in self.legacy_targets:
            raise GovernanceWriteError("legacy_event_sequence_unbound")
        return self.states.get(target, GovernanceStateView(None, None, None))


def read_verified_governance(db: sqlite3.Connection) -> VerifiedGovernanceSnapshot:
    """Use the caller's snapshot; never authorize from raw governance rows alone."""
    version, instance_id = _meta(db)
    states, legacy = _verified_history(db)
    latest: dict[tuple[str, int], GovernanceStateView] = {}
    for row in db.execute(
        "SELECT memory_id,memory_version,new_state,action_id,event_seq "
        "FROM knowledge_governance_state_events ORDER BY event_seq"
    ):
        key = (row["memory_id"], row["memory_version"])
        latest[key] = GovernanceStateView(row["new_state"], row["action_id"], row["event_seq"])
    if {key: value.state for key, value in latest.items()} != states:
        raise GovernanceWriteError("governance_history_corrupt")
    return VerifiedGovernanceSnapshot(instance_id, version, MappingProxyType(latest), frozenset(legacy))
