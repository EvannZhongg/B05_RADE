"""Immutable results from governance-aware graph queries."""

from __future__ import annotations

from dataclasses import dataclass

from .graph_service import GraphRelationView


@dataclass(frozen=True)
class GovernedGraphRelationView:
    relation: GraphRelationView
    governance_state: str | None
    governance_disposition: str
    governance_action_id: str | None
    governance_event_seq: int | None


@dataclass(frozen=True)
class GovernedGraphQueryResult:
    relations: tuple[GovernedGraphRelationView, ...]
    unflagged_count: int
    excluded_needs_review: int
    excluded_conflict_flagged: int
    total_verified: int
    governance_snapshot_verified: bool
