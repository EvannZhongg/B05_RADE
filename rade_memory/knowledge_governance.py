"""Read-only, deterministic advice over fresh Phase 5C assessments.

Reviews are snapshots, not authority. Neither reviews nor transition checks
grant a database write permission or certify full natural-language semantics.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from contextlib import closing
from dataclasses import asdict, fields
from pathlib import Path
from typing import Iterable

from .knowledge_conflict import KnowledgeConflictDetector
from .database import sqlite_file_uri
from .knowledge_conflict_models import KnowledgeClaimSource, StrategyProfile, TrustedStructuredClaim
from .knowledge_governance_models import (
    GRAPH_RELATION_STATUSES, KNOWLEDGE_REVISION_STATUSES, POLICY_VERSION,
    KnowledgeGovernanceReview, KnowledgeTransitionAssessment,
)


_POLICY = {
    "conflict_detected": ("manual_review_required", True),
    "consistent": ("retain_current_state", False),
    "mixed_evidence": ("collect_more_evidence", True),
    "not_comparable": ("separate_scopes", True),
    "insufficient_evidence": ("request_more_evidence", True),
    "unverifiable": ("block_governance_action", True),
}


class KnowledgeGovernanceError(RuntimeError):
    """A fresh 5C assessment could not be obtained; no advice was issued."""


def _json_bytes(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def _review_id(payload: dict) -> str:
    return "governance_" + hashlib.sha256(_json_bytes(payload)).hexdigest()


def _readonly(path: Path) -> sqlite3.Connection:
    db = sqlite3.connect(sqlite_file_uri(path, mode="ro"), uri=True, timeout=3.0)
    try:
        db.execute("PRAGMA query_only=ON")
        db.execute("PRAGMA busy_timeout=3000")
        return db
    except BaseException:
        db.close()
        raise


def _build_review(sources: tuple[KnowledgeClaimSource, ...], assessment,
                  *, guard_failure: str | None = None) -> KnowledgeGovernanceReview:
    verdict = "unverifiable" if guard_failure else assessment.verdict
    recommendation, manual = _POLICY[verdict]
    claims = () if guard_failure or verdict == "unverifiable" else assessment.compared_claims
    payload = {
        "policy_version": POLICY_VERSION,
        "assessment_id": assessment.assessment_id,
        "memory_versions": tuple((item.memory_id, item.memory_version) for item in sources),
        "knowledge_ids": tuple(sorted({item.knowledge_id for item in claims})),
        "scene_digests": tuple(sorted({item.scene_digest for item in claims})),
        "verdict": verdict,
        "recommendation": recommendation,
        "reason_codes": ((guard_failure,) + tuple(assessment.reason_codes) if guard_failure else
                         tuple(assessment.reason_codes) + ("governance_" + verdict,)),
        "claim_ids": tuple(item.claim_id for item in claims),
        "compared_claims": tuple(claims),
        "source_fingerprints": tuple(item.source_fingerprint for item in claims),
        "comparison_basis": () if guard_failure else tuple(assessment.comparison_basis),
        "requires_manual_review": manual,
        "write_permitted": False,
    }
    return KnowledgeGovernanceReview(_review_id(asdict_payload(payload)), **payload)


def asdict_payload(payload: dict) -> dict:
    return {key: tuple(asdict(item) for item in value) if key == "compared_claims" else value
            for key, value in payload.items()}


def serialize_review(review: KnowledgeGovernanceReview) -> bytes:
    """Canonical historical snapshot; bytes never authenticate current knowledge."""
    if not isinstance(review, KnowledgeGovernanceReview):
        raise TypeError("expected KnowledgeGovernanceReview")
    value = asdict(review)
    identifier = value.pop("review_id")
    if identifier != _review_id(value):
        raise ValueError("governance review identity mismatch")
    value["review_id"] = identifier
    return _json_bytes(value)


def _unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate governance JSON field")
        result[key] = value
    return result


def parse_review(payload: bytes) -> KnowledgeGovernanceReview:
    """Parse an untrusted historical snapshot. Consumers must reverify it."""
    if not isinstance(payload, bytes) or len(payload) > 65536:
        raise ValueError("invalid governance JSON size")
    value = json.loads(payload.decode("utf-8"), object_pairs_hook=_unique_pairs,
                       parse_constant=lambda _: (_ for _ in ()).throw(ValueError("nonfinite JSON")))
    if not isinstance(value, dict) or set(value) != {item.name for item in fields(KnowledgeGovernanceReview)}:
        raise ValueError("invalid governance JSON fields")
    claims = []
    if not isinstance(value["compared_claims"], list):
        raise ValueError("invalid governance claims")
    for raw in value["compared_claims"]:
        if not isinstance(raw, dict) or set(raw) != {item.name for item in fields(TrustedStructuredClaim)}:
            raise ValueError("invalid governance claim fields")
        for key in ("reference_profile", "alternative_profile"):
            profile = raw[key]
            if not isinstance(profile, dict) or set(profile) != {item.name for item in fields(StrategyProfile)}:
                raise ValueError("invalid governance profile")
            raw[key] = StrategyProfile(**profile)
        for key in ("experiment_ids", "source_refs"):
            if not isinstance(raw[key], list):
                raise ValueError("invalid governance claim sequence")
            raw[key] = tuple(tuple(item) if key == "source_refs" else item for item in raw[key])
        claims.append(TrustedStructuredClaim(**raw))
    value["compared_claims"] = tuple(claims)
    for key in ("memory_versions", "knowledge_ids", "scene_digests", "reason_codes", "claim_ids",
                "source_fingerprints", "comparison_basis"):
        if not isinstance(value[key], list):
            raise ValueError("invalid governance sequence")
        value[key] = (tuple(tuple(item) for item in value[key]) if key == "memory_versions"
                      else tuple(value[key]))
    review = KnowledgeGovernanceReview(**value)
    if serialize_review(review) != payload:
        raise ValueError("noncanonical governance JSON")
    return review


class KnowledgeGovernanceService:
    """Issue advice from current 5C verification, never a write capability."""

    def __init__(self, database: Path, reflections_database: Path | None = None) -> None:
        self.database = Path(database)
        self.reflections_database = (Path(reflections_database) if reflections_database is not None
                                     else self.database)

    def review_conflict(self, sources: Iterable[KnowledgeClaimSource]) -> KnowledgeGovernanceReview:
        supplied = tuple(sources)
        if not supplied or any(not isinstance(item, KnowledgeClaimSource) for item in supplied):
            raise ValueError("sources must be explicit versioned KnowledgeClaimSource values")
        if len(set(supplied)) != len(supplied):
            raise ValueError("duplicate governance source")
        ordered = tuple(sorted(supplied, key=lambda item: (item.memory_id, item.memory_version)))
        observer = None
        before = None
        try:
            observer = _readonly(self.database)
            before = observer.execute("PRAGMA data_version").fetchone()[0]
        except (OSError, sqlite3.Error):
            if observer is not None:
                observer.close()
            observer = None
        try:
            try:
                assessment = KnowledgeConflictDetector(
                    self.database, reflections_database=self.reflections_database).assess_conflicts(ordered)
            except Exception as error:
                raise KnowledgeGovernanceError("fresh 5C assessment failed") from error
            guard_failure = "governance_observer_unavailable" if observer is None else None
            if observer is not None:
                try:
                    if observer.execute("PRAGMA data_version").fetchone()[0] != before:
                        guard_failure = "governance_database_changed"
                except sqlite3.Error:
                    guard_failure = "governance_observer_unavailable"
            return _build_review(ordered, assessment, guard_failure=guard_failure)
        finally:
            if observer is not None:
                observer.close()

    def assess_proposed_transition(
        self, review: KnowledgeGovernanceReview, *, target_kind: str,
        current_status: str, proposed_status: str,
    ) -> KnowledgeTransitionAssessment:
        if not isinstance(review, KnowledgeGovernanceReview):
            raise TypeError("review must be a KnowledgeGovernanceReview")
        if target_kind not in {"knowledge_revision", "graph_relation"}:
            raise ValueError("invalid governance target kind")
        statuses = (KNOWLEDGE_REVISION_STATUSES if target_kind == "knowledge_revision"
                    else GRAPH_RELATION_STATUSES)
        if current_status not in statuses or proposed_status not in statuses:
            raise ValueError("status is outside target namespace")
        # Never trust caller-supplied review or status as current database state.
        sources = tuple(KnowledgeClaimSource(*item) for item in review.memory_versions)
        current = self.review_conflict(sources)
        reasons = ["read_only_phase", "caller_status_unverified"]
        if current != review or current.verdict == "unverifiable":
            reasons.append("stale_or_untrusted_review")
        if current_status == proposed_status:
            reasons.append("no_state_change")
        else:
            reasons.append("state_change_requires_separate_authority")
            if target_kind == "graph_relation" and proposed_status == "validated":
                reasons.append("claim_semantics_not_verified")
            if target_kind == "graph_relation" and proposed_status == "rejected":
                reasons.append("graph_rejection_not_inferred_from_conflict")
            if target_kind == "knowledge_revision":
                reasons.append("historical_revision_immutable")
        # A read-only metadata check can identify historical sources, but it
        # cannot authorize any transition or establish a global atomic state.
        try:
            with closing(_readonly(self.database)) as db:
                for source in sources:
                    latest = db.execute("SELECT MAX(version) FROM memory_versions WHERE memory_id=?",
                                        (source.memory_id,)).fetchone()[0]
                    if latest != source.memory_version:
                        reasons.append("historical_source_version")
                        break
        except (OSError, sqlite3.Error):
            reasons.append("current_version_unavailable")
        return KnowledgeTransitionAssessment(review.review_id, target_kind, current_status,
                                             proposed_status, tuple(reasons),
                                             current.requires_manual_review or len(reasons) > 2)
