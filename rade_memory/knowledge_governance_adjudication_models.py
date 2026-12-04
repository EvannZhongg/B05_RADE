"""Immutable, version-bound human adjudication snapshots and approvals."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Protocol

from .knowledge_conflict_models import TrustedStructuredClaim, VERDICTS
from .knowledge_governance_recovery_models import GovernanceRecoveryPlan


DECISIONS = frozenset({
    "confirm_conflict", "dismiss_conflict", "insufficient_evidence",
    "scope_separation", "propose_superseding_version",
})
VERDICT_DECISIONS = {
    "conflict_detected": "confirm_conflict",
    "consistent": "dismiss_conflict",
    "mixed_evidence": "insufficient_evidence",
    "insufficient_evidence": "insufficient_evidence",
    "not_comparable": "scope_separation",
}


class AdjudicationError(RuntimeError):
    """Fail-closed rejection with a stable machine-readable code."""

    def __init__(self, code: str):
        self.code = code
        super().__init__(code)


@dataclass(frozen=True)
class GovernanceAdjudicationCase:
    case_id: str
    case_digest: str
    database_instance_id: str
    governance_schema_version: int
    source_governance_action_id: str
    source_governance_event_sequences: tuple[int, ...]
    target_memory_versions: tuple[tuple[str, int], ...]
    target_governance_states: tuple[str, ...]
    original_review_id: str
    original_assessment_id: str
    current_review_id: str
    current_assessment_id: str
    policy_version: str
    current_verdict: str
    reason_codes: tuple[str, ...]
    trusted_claim_ids: tuple[str, ...]
    source_fingerprints: tuple[str, ...]
    evidence_refs: tuple[tuple[str, str], ...]
    compared_claims: tuple[TrustedStructuredClaim, ...]
    prepared_at: str

    def __post_init__(self) -> None:
        if (not re.fullmatch(r"case_[0-9a-f]{64}", self.case_id)
                or not re.fullmatch(r"[0-9a-f]{64}", self.case_digest)
                or self.case_id != "case_" + self.case_digest
                or not re.fullmatch(r"[0-9a-f]{32}", self.database_instance_id)
                or self.governance_schema_version != 2
                or not re.fullmatch(r"governance_action_[0-9a-f]{64}", self.source_governance_action_id)
                or not self.source_governance_event_sequences
                or any(type(x) is not int or x < 1 for x in self.source_governance_event_sequences)
                or not self.target_memory_versions
                or tuple(sorted(set(self.target_memory_versions))) != self.target_memory_versions
                or len(self.target_governance_states) != len(self.target_memory_versions)
                or any(x not in {"needs_review", "conflict_flagged"} for x in self.target_governance_states)
                or self.current_verdict not in VERDICTS or self.current_verdict == "unverifiable"
                or not self.original_review_id or not self.current_review_id
                or not self.original_assessment_id or not self.current_assessment_id
                or not self.policy_version or not self.prepared_at
                or not self.reason_codes or not self.compared_claims
                or any(not isinstance(c, TrustedStructuredClaim) for c in self.compared_claims)
                or self.trusted_claim_ids != tuple(c.claim_id for c in self.compared_claims)
                or self.source_fingerprints != tuple(c.source_fingerprint for c in self.compared_claims)
                or {pair for pair in self.target_memory_versions} != {
                    (c.memory_id, c.memory_version) for c in self.compared_claims}):
            raise ValueError("invalid adjudication case")


@dataclass(frozen=True)
class GovernanceAdjudicationDecision:
    decision: str
    rationale: str
    supporting_evidence_refs: tuple[tuple[str, str], ...]

    def __post_init__(self) -> None:
        if self.decision not in DECISIONS or not isinstance(self.rationale, str) or not self.rationale.strip():
            raise ValueError("invalid adjudication decision")
        if (not isinstance(self.supporting_evidence_refs, tuple)
                or any(type(ref) is not tuple or len(ref) != 2
                       or ref[0] not in {"raw_document", "interaction_event"}
                       or not isinstance(ref[1], str) or not ref[1]
                       for ref in self.supporting_evidence_refs)):
            raise ValueError("invalid adjudication references")


@dataclass(frozen=True)
class GovernanceAdjudicationPlan:
    adjudication_id: str
    adjudication_digest: str
    case: GovernanceAdjudicationCase
    decision: GovernanceAdjudicationDecision
    recovery_plan: GovernanceRecoveryPlan | None
    database_instance_id: str
    target_memory_versions: tuple[tuple[str, int], ...]
    prepared_at: str
    integrity_version: int = 1

    def __post_init__(self) -> None:
        if (not re.fullmatch(r"adjudication_[0-9a-f]{64}", self.adjudication_id)
                or self.adjudication_id != "adjudication_" + self.adjudication_digest
                or not isinstance(self.case, GovernanceAdjudicationCase)
                or not isinstance(self.decision, GovernanceAdjudicationDecision)
                or self.recovery_plan is not None
                and not isinstance(self.recovery_plan, GovernanceRecoveryPlan)
                or self.database_instance_id != self.case.database_instance_id
                or self.target_memory_versions != self.case.target_memory_versions
                or self.integrity_version != 1 or not self.prepared_at):
            raise ValueError("invalid adjudication plan")


@dataclass(frozen=True)
class AdjudicationApprovalCredential:
    issuer: str
    approval_id: str
    actor_id: str
    adjudication_digest: str
    database_instance_id: str
    case_id: str
    case_digest: str
    decision: str
    target_memory_versions: tuple[tuple[str, int], ...]
    scopes: tuple[str, ...]
    issued_at: int
    expires_at: int
    nonce: str
    key_id: str
    signature: str


@dataclass(frozen=True)
class VerifiedAdjudicationApproval:
    issuer: str
    approval_id: str
    actor_id: str
    adjudication_digest: str
    database_instance_id: str
    case_id: str
    case_digest: str
    decision: str
    target_memory_versions: tuple[tuple[str, int], ...]
    scopes: tuple[str, ...]
    issued_at: int
    expires_at: int
    nonce: str
    key_id: str


class AdjudicationApprovalVerifier(Protocol):
    def verify(self, credential: AdjudicationApprovalCredential) -> VerifiedAdjudicationApproval: ...


@dataclass(frozen=True)
class GovernanceAdjudicationRecord:
    adjudication_id: str
    adjudication_digest: str
    case: GovernanceAdjudicationCase
    decision: GovernanceAdjudicationDecision
    recovery_plan: GovernanceRecoveryPlan | None
    approval_id: str
    actor_id: str
    issuer: str
    committed_at: str
    event_seq: int
    action_status: str = "committed"

    def __post_init__(self) -> None:
        if (self.action_status not in {"committed", "already_committed"}
                or not self.adjudication_id or not self.approval_id
                or not self.actor_id or not self.issuer
                or type(self.event_seq) is not int or self.event_seq < 1):
            raise ValueError("invalid adjudication record")
