"""Immutable, read-only claims and conflict assessments for Phase 5C."""

from dataclasses import dataclass
import math
import re


VERDICTS = frozenset({
    "conflict_detected", "consistent", "mixed_evidence", "not_comparable",
    "insufficient_evidence", "unverifiable",
})
EFFECTS = frozenset({"improved", "regressed", "unchanged"})


@dataclass(frozen=True)
class StrategyProfile:
    strategy_id: str
    config_id: str
    version: str
    seed: int

    def __post_init__(self) -> None:
        if any(not isinstance(getattr(self, field), str) or not getattr(self, field)
               for field in ("strategy_id", "config_id", "version")):
            raise ValueError("incomplete strategy profile")
        if type(self.seed) is not int:
            raise ValueError("strategy seed must be an integer")


@dataclass(frozen=True)
class KnowledgeClaimSource:
    memory_id: str
    memory_version: int

    def __post_init__(self) -> None:
        if not isinstance(self.memory_id, str) or not self.memory_id.strip():
            raise ValueError("memory_id must be nonempty")
        if type(self.memory_version) is not int or self.memory_version < 1:
            raise ValueError("memory_version must be a positive integer")


@dataclass(frozen=True)
class TrustedStructuredClaim:
    claim_id: str
    knowledge_id: str
    scene_digest: str
    reference_profile: StrategyProfile
    alternative_profile: StrategyProfile
    reference_expected_value: float
    alternative_expected_value: float
    observed_effect: str
    experiment_ids: tuple[str, str]
    reflection_id: str
    memory_id: str
    memory_version: int
    source_fingerprint: str
    verification_level: str
    source_refs: tuple[tuple[str, str], ...]

    def __post_init__(self) -> None:
        if any(not isinstance(getattr(self, field), str) or not getattr(self, field)
               for field in ("claim_id", "knowledge_id", "scene_digest", "reflection_id",
                             "memory_id", "source_fingerprint")):
            raise ValueError("incomplete claim identity")
        if type(self.memory_version) is not int or self.memory_version < 1:
            raise ValueError("invalid claim memory version")
        if (not isinstance(self.reference_profile, StrategyProfile)
                or not isinstance(self.alternative_profile, StrategyProfile)):
            raise ValueError("invalid claim profiles")
        if (re.fullmatch(r"[0-9a-f]{64}", self.scene_digest) is None
                or re.fullmatch(r"[0-9a-f]{64}", self.source_fingerprint) is None):
            raise ValueError("invalid claim source fingerprint or scene digest")
        if self.reference_profile == self.alternative_profile or self.observed_effect not in EFFECTS:
            raise ValueError("invalid claim comparison")
        if (not isinstance(self.experiment_ids, tuple) or len(self.experiment_ids) != 2
                or any(not isinstance(item, str) or not item for item in self.experiment_ids)
                or len(set(self.experiment_ids)) != 2):
            raise ValueError("claim requires two distinct experiments")
        if (not isinstance(self.source_refs, tuple) or not self.source_refs
                or any(not isinstance(item, tuple) or len(item) != 2
                       or item[0] not in {"raw_document", "interaction_event"}
                       or not isinstance(item[1], str) or not item[1]
                       for item in self.source_refs)):
            raise ValueError("invalid claim source references")
        if any(not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value)
               for value in (self.reference_expected_value, self.alternative_expected_value)):
            raise ValueError("claim scores must be finite")
        expected_effect = ("unchanged" if math.isclose(
            self.alternative_expected_value, self.reference_expected_value,
            rel_tol=1e-12, abs_tol=1e-12) else
            "improved" if self.alternative_expected_value > self.reference_expected_value
            else "regressed")
        if self.observed_effect != expected_effect:
            raise ValueError("claim effect disagrees with recomputed values")
        if self.verification_level != "result_recomputed":
            raise ValueError("trusted claim requires recomputed results")


@dataclass(frozen=True)
class KnowledgeConflictAssessment:
    assessment_id: str
    knowledge_id: str | None
    scene_digest: str | None
    profile_pair: tuple[StrategyProfile, StrategyProfile] | None
    verdict: str
    reason_codes: tuple[str, ...]
    compared_claims: tuple[TrustedStructuredClaim, ...]
    source_fingerprints: tuple[str, ...]
    comparison_basis: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.verdict not in VERDICTS or not self.reason_codes:
            raise ValueError("invalid conflict assessment")
