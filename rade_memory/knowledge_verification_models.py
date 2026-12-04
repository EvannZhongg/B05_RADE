"""Read-only, scoped conclusions about persisted graph facts."""

from dataclasses import dataclass


VERDICTS = frozenset({"evidence_consistent", "insufficient_evidence", "conflict_detected", "unverifiable"})
RESULT_LEVELS = frozenset({"not_applicable", "reported_completed", "result_recomputed"})


@dataclass(frozen=True)
class KnowledgeVerificationDecision:
    memory_id: str
    relation_id: str
    memory_version: int | None
    original_status: str | None
    verdict: str
    reason_codes: tuple[str, ...]
    evidence_refs: tuple[tuple[str, str], ...] = ()
    claim_semantics_verified: bool = False
    verification_scope: str = "none"
    result_verification_level: str = "not_applicable"
    source_fingerprint: str | None = None
    governance_state: str | None = None
    governance_integrity_verified: bool = False

    def __post_init__(self) -> None:
        if self.verdict not in VERDICTS or self.result_verification_level not in RESULT_LEVELS:
            raise ValueError("invalid knowledge verification decision")
        if self.verdict == "unverifiable" and (self.evidence_refs or self.claim_semantics_verified):
            raise ValueError("unverifiable decisions cannot certify evidence")
