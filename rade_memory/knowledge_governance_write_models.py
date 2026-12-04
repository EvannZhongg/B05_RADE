"""Immutable plans and committed results for the separate governance ledger."""

from __future__ import annotations

import re
from dataclasses import dataclass

from .knowledge_governance_models import KnowledgeGovernanceReview


DECISION_VERDICTS = {
    "flag_conflict": "conflict_detected",
    "request_review": ("mixed_evidence", "insufficient_evidence"),
    "record_scope_separation": "not_comparable",
    "record_consistency": "consistent",
}
STATE_DECISIONS = frozenset({"flag_conflict", "request_review"})
GOVERNANCE_STATES = frozenset({"needs_review", "conflict_flagged"})


@dataclass(frozen=True)
class GovernanceTarget:
    memory_id: str
    memory_version: int
    reflection_id: str
    source_fingerprint: str

    def __post_init__(self) -> None:
        if (not isinstance(self.memory_id, str) or not self.memory_id
                or type(self.memory_version) is not int or self.memory_version < 1
                or not isinstance(self.reflection_id, str) or not self.reflection_id
                or re.fullmatch(r"[0-9a-f]{64}", self.source_fingerprint) is None):
            raise ValueError("invalid authoritative governance target")


@dataclass(frozen=True)
class KnowledgeGovernanceActionPlan:
    action_id: str
    action_digest: str
    database_instance_id: str
    review: KnowledgeGovernanceReview
    review_id: str
    assessment_id: str
    policy_version: str
    decision: str
    targets: tuple[GovernanceTarget, ...]
    expected_current_states: tuple[str | None, ...]
    reason: str
    created_at: str
    integrity_version: int = 2

    def __post_init__(self) -> None:
        if (re.fullmatch(r"governance_action_[0-9a-f]{64}", self.action_id) is None
                or re.fullmatch(r"[0-9a-f]{64}", self.action_digest) is None
                or self.action_id != "governance_action_" + self.action_digest
                or re.fullmatch(r"[0-9a-f]{32}", self.database_instance_id) is None
                or not isinstance(self.review, KnowledgeGovernanceReview)
                or self.review_id != self.review.review_id
                or self.assessment_id != self.review.assessment_id
                or self.policy_version != self.review.policy_version
                or self.decision not in DECISION_VERDICTS
                or not isinstance(self.targets, tuple) or not self.targets
                or any(not isinstance(item, GovernanceTarget) for item in self.targets)
                or self.targets != tuple(sorted(set(self.targets), key=lambda t: (t.memory_id, t.memory_version)))
                or not isinstance(self.expected_current_states, tuple)
                or len(self.expected_current_states) != len(self.targets)
                or any(item is not None and item not in GOVERNANCE_STATES
                       for item in self.expected_current_states)
                or not isinstance(self.reason, str) or not self.reason.strip()
                or not isinstance(self.created_at, str) or not self.created_at):
            raise ValueError("invalid governance action plan")
        if type(self.integrity_version) is not int or self.integrity_version != 2:
            raise ValueError("unsupported new action integrity version")


@dataclass(frozen=True)
class ApprovalCredential:
    issuer: str
    approval_id: str
    actor_id: str
    action_digest: str
    database_instance_id: str
    scopes: tuple[str, ...]
    target_memory_versions: tuple[tuple[str, int], ...]
    issued_at: int
    expires_at: int
    nonce: str
    key_id: str
    signature: str


@dataclass(frozen=True)
class VerifiedApproval:
    """Claims returned by the trusted deployment verifier, never by a request."""

    issuer: str
    approval_id: str
    actor_id: str
    action_digest: str
    database_instance_id: str
    scopes: tuple[str, ...]
    target_memory_versions: tuple[tuple[str, int], ...]
    issued_at: int
    expires_at: int
    nonce: str
    key_id: str


@dataclass(frozen=True)
class KnowledgeGovernanceActionResult:
    action_id: str
    action_digest: str
    review_id: str
    assessment_id: str
    decision: str
    action_status: str
    target_states: tuple[tuple[str, int, str | None], ...]
    actor_id: str
    issuer: str
    approval_id: str
    committed_at: str
    event_sequences: tuple[int, ...]
    integrity_version: int = 2

    def __post_init__(self) -> None:
        if self.action_status not in {"committed", "already_committed"}:
            raise ValueError("invalid governance action result")
        if type(self.integrity_version) is not int or self.integrity_version not in {1, 2}:
            raise ValueError("unsupported governance integrity version")


class GovernanceWriteError(RuntimeError):
    """Expected, fail-closed rejection with a stable machine-readable code."""

    def __init__(self, code: str):
        self.code = code
        super().__init__(code)
