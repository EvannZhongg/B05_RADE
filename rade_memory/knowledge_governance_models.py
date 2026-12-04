"""Immutable advisory results for read-only knowledge governance."""

from __future__ import annotations

import re
from dataclasses import dataclass

from .knowledge_conflict_models import TrustedStructuredClaim, VERDICTS


POLICY_VERSION = "5D.1-v1"
RECOMMENDATIONS = frozenset({
    "manual_review_required", "retain_current_state", "collect_more_evidence",
    "separate_scopes", "request_more_evidence", "block_governance_action",
})
VERDICT_RECOMMENDATION = {
    "conflict_detected": "manual_review_required",
    "consistent": "retain_current_state",
    "mixed_evidence": "collect_more_evidence",
    "not_comparable": "separate_scopes",
    "insufficient_evidence": "request_more_evidence",
    "unverifiable": "block_governance_action",
}
KNOWLEDGE_REVISION_STATUSES = frozenset({"verified", "conflicted"})
GRAPH_RELATION_STATUSES = frozenset({"hypothesis", "observed", "validated", "rejected"})


@dataclass(frozen=True)
class KnowledgeGovernanceReview:
    review_id: str
    policy_version: str
    assessment_id: str
    memory_versions: tuple[tuple[str, int], ...]
    knowledge_ids: tuple[str, ...]
    scene_digests: tuple[str, ...]
    verdict: str
    recommendation: str
    reason_codes: tuple[str, ...]
    claim_ids: tuple[str, ...]
    compared_claims: tuple[TrustedStructuredClaim, ...]
    source_fingerprints: tuple[str, ...]
    comparison_basis: tuple[str, ...]
    requires_manual_review: bool
    write_permitted: bool = False

    def __post_init__(self) -> None:
        if re.fullmatch(r"governance_[0-9a-f]{64}", self.review_id) is None:
            raise ValueError("invalid governance review ID")
        if self.policy_version != POLICY_VERSION:
            raise ValueError("unsupported governance policy version")
        if not isinstance(self.assessment_id, str) or not self.assessment_id.startswith("assessment_"):
            raise ValueError("invalid assessment ID")
        if self.verdict not in VERDICTS or self.recommendation not in RECOMMENDATIONS:
            raise ValueError("invalid governance verdict or recommendation")
        if self.recommendation != VERDICT_RECOMMENDATION[self.verdict]:
            raise ValueError("recommendation disagrees with trusted verdict")
        if type(self.requires_manual_review) is not bool or self.write_permitted is not False:
            raise ValueError("governance review cannot authorize writes")
        if (not isinstance(self.memory_versions, tuple) or not self.memory_versions
                or any(not isinstance(item, tuple) or len(item) != 2
                       or not isinstance(item[0], str) or not item[0]
                       or type(item[1]) is not int or item[1] < 1
                       for item in self.memory_versions)
                or tuple(sorted(set(self.memory_versions))) != self.memory_versions):
            raise ValueError("invalid versioned governance sources")
        for values in (self.knowledge_ids, self.scene_digests, self.reason_codes,
                       self.claim_ids,
                       self.source_fingerprints, self.comparison_basis):
            if (not isinstance(values, tuple) or any(not isinstance(item, str) or not item
                                                      for item in values)):
                raise ValueError("invalid governance evidence fields")
        if not self.reason_codes:
            raise ValueError("governance review requires a reason")
        if (not isinstance(self.compared_claims, tuple)
                or any(not isinstance(item, TrustedStructuredClaim) for item in self.compared_claims)):
            raise ValueError("invalid governance claims")
        if (self.claim_ids != tuple(item.claim_id for item in self.compared_claims)
                or self.source_fingerprints != tuple(item.source_fingerprint for item in self.compared_claims)
                or self.knowledge_ids != tuple(sorted({item.knowledge_id for item in self.compared_claims}))
                or self.scene_digests != tuple(sorted({item.scene_digest for item in self.compared_claims}))):
            raise ValueError("governance evidence identifiers disagree")
        if self.verdict == "unverifiable" and (self.compared_claims or self.source_fingerprints):
            raise ValueError("unverifiable review cannot certify claims")


@dataclass(frozen=True)
class KnowledgeTransitionAssessment:
    review_id: str
    target_kind: str
    current_status: str
    proposed_status: str
    reason_codes: tuple[str, ...]
    requires_manual_review: bool
    write_permitted: bool = False

    def __post_init__(self) -> None:
        if self.target_kind not in {"knowledge_revision", "graph_relation"}:
            raise ValueError("invalid governance target kind")
        statuses = (KNOWLEDGE_REVISION_STATUSES if self.target_kind == "knowledge_revision"
                    else GRAPH_RELATION_STATUSES)
        if self.current_status not in statuses or self.proposed_status not in statuses:
            raise ValueError("status is outside target namespace")
        if (re.fullmatch(r"governance_[0-9a-f]{64}", self.review_id) is None
                or not isinstance(self.reason_codes, tuple) or not self.reason_codes
                or any(not isinstance(item, str) or not item for item in self.reason_codes)
                or type(self.requires_manual_review) is not bool or self.write_permitted is not False):
            raise ValueError("invalid read-only transition assessment")
