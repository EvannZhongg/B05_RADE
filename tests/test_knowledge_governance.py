"""Phase 5D.1 advisory decisions over real 5C SQLite evidence."""

import sqlite3
from dataclasses import FrozenInstanceError, replace

import pytest

from rade_memory import (GraphService, KnowledgeClaimSource, KnowledgeConflictDetector,
                         KnowledgeGovernanceService, KnowledgeVerificationAuditService)
from rade_memory.knowledge_governance import (KnowledgeGovernanceError, parse_review,
                                               serialize_review)
from rade_memory.knowledge_governance_models import POLICY_VERSION
from test_knowledge_conflict import SCENE_2, _dataset, tables


@pytest.mark.parametrize(("effects", "overrides", "expected_verdict", "recommendation"), [
    (("improved", "regressed"), None, "conflict_detected", "manual_review_required"),
    (("improved", "improved"), None, "consistent", "retain_current_state"),
    (("improved", "unchanged"), None, "mixed_evidence", "collect_more_evidence"),
    (("improved", "regressed"), {2: {"scene_text": SCENE_2}}, "not_comparable", "separate_scopes"),
    (("improved", "regressed"), {2: {"seed": 8}}, "not_comparable", "separate_scopes"),
    (("improved",), None, "insufficient_evidence", "request_more_evidence"),
    (("improved", "improved"), {2: {"with_allocation": False, "build_graph": False}},
     "insufficient_evidence", "request_more_evidence"),
    (("improved", "improved"), {2: {"duplicate_text": True, "build_graph": False}},
     "insufficient_evidence", "request_more_evidence"),
])
def test_real_sqlite_governance_matrix(tmp_path, effects, overrides, expected_verdict, recommendation):
    path, sources, _ = _dataset(tmp_path, effects, overrides)
    before = tables(path)
    review = KnowledgeGovernanceService(path).review_conflict(sources)
    assert review.verdict == expected_verdict
    assert review.recommendation == recommendation
    assert review.write_permitted is False
    assert review.policy_version == POLICY_VERSION
    assert review.assessment_id == KnowledgeConflictDetector(path).assess_conflicts(sources).assessment_id
    assert review.memory_versions == tuple(sorted((s.memory_id, s.memory_version) for s in sources))
    assert review.claim_ids == tuple(item.claim_id for item in review.compared_claims)
    assert before == tables(path)
    with pytest.raises(FrozenInstanceError):
        review.recommendation = "validated"
    if review.verdict in {"conflict_detected", "consistent"}:
        assert len(review.compared_claims) >= 2
        assert all(claim.reflection_id and len(claim.experiment_ids) == 2
                   and claim.verification_level == "result_recomputed"
                   for claim in review.compared_claims)


def test_order_independence_repeated_identity_and_json(tmp_path):
    path, sources, _ = _dataset(tmp_path, ("improved", "improved"))
    service = KnowledgeGovernanceService(path)
    first = service.review_conflict(sources)
    reverse = service.review_conflict(reversed(sources))
    assert first == reverse
    assert first.review_id == service.review_conflict(sources).review_id
    wire = serialize_review(first)
    assert parse_review(wire) == first
    assert serialize_review(parse_review(wire)) == wire


def test_untrusted_json_rejected_and_never_authorizes(tmp_path):
    path, sources, _ = _dataset(tmp_path)
    review = KnowledgeGovernanceService(path).review_conflict(sources)
    wire = serialize_review(review)
    with pytest.raises(ValueError):
        parse_review(wire.replace(b'"write_permitted":false', b'"write_permitted":true'))
    with pytest.raises(ValueError):
        parse_review(wire.replace(b'"recommendation":', b'"extra":1,"recommendation":'))
    with pytest.raises(ValueError):
        parse_review(wire.replace(b'"recommendation":', b'"verdict":"consistent","recommendation":'))
    with pytest.raises(ValueError):
        parse_review(wire + b" ")
    with pytest.raises(ValueError):
        parse_review(wire.replace(POLICY_VERSION.encode(), b"future-policy"))
    with pytest.raises(ValueError):
        parse_review(wire.replace(b'"manual_review_required"', b'"unknown_recommendation"'))


def test_missing_and_tampered_authority_block_governance(tmp_path):
    path, sources, _ = _dataset(tmp_path)
    with sqlite3.connect(path) as db:
        db.execute("DELETE FROM reflections WHERE reflection_id=(SELECT source_reflection_id "
                   "FROM memories WHERE memory_id=?)", (sources[1].memory_id,))
    review = KnowledgeGovernanceService(path).review_conflict(sources)
    assert review.verdict == "unverifiable"
    assert review.recommendation == "block_governance_action"
    assert not review.compared_claims and not review.source_fingerprints


def test_allocation_tampering_blocks_governance(tmp_path):
    path, sources, _ = _dataset(tmp_path)
    with sqlite3.connect(path) as db:
        db.execute("UPDATE raw_documents SET content='{}' WHERE document_id='run-2-alt-allocation'")
    assert KnowledgeGovernanceService(path).review_conflict(sources).recommendation == "block_governance_action"


def test_historical_audit_cannot_authorize_missing_source(tmp_path):
    path, sources, _ = _dataset(tmp_path)
    view = next(item for item in GraphService(path).query_graph(
        memory_id=sources[0].memory_id, memory_version=1, limit=100)
        if item.relation_type == "PRODUCED")
    historical = KnowledgeVerificationAuditService(path, tmp_path / "audit").verify_and_record(
        memory_id=sources[0].memory_id, relation_id=view.relation_id, memory_version=1)
    assert historical.verdict == "evidence_consistent"
    with sqlite3.connect(path) as db:
        db.execute("DELETE FROM raw_documents WHERE document_id='run-2-reflection'")
    assert KnowledgeGovernanceService(path).review_conflict(sources).recommendation == "block_governance_action"


def test_explicit_historical_versions_and_stale_gate(tmp_path):
    path, sources, _ = _dataset(tmp_path, ("improved", "improved"))
    service = KnowledgeGovernanceService(path)
    review = service.review_conflict(sources)
    with sqlite3.connect(path) as db:
        db.execute("INSERT INTO memory_versions SELECT memory_id,2,content_json,change_reason,evidence_json,created_at "
                   "FROM memory_versions WHERE memory_id=? AND version=1", (sources[0].memory_id,))
    current = service.review_conflict(sources)
    assert current.verdict == "consistent"
    assert current.memory_versions == review.memory_versions
    gate = service.assess_proposed_transition(review, target_kind="graph_relation",
                                              current_status="hypothesis", proposed_status="validated")
    assert "historical_source_version" in gate.reason_codes
    assert gate.write_permitted is False


@pytest.mark.parametrize(("target", "current", "proposed", "expected"), [
    ("graph_relation", "hypothesis", "validated", "claim_semantics_not_verified"),
    ("graph_relation", "observed", "rejected", "graph_rejection_not_inferred_from_conflict"),
    ("knowledge_revision", "verified", "conflicted", "historical_revision_immutable"),
    ("knowledge_revision", "verified", "verified", "no_state_change"),
])
def test_transition_namespace_and_deny_all(tmp_path, target, current, proposed, expected):
    path, sources, _ = _dataset(tmp_path)
    service = KnowledgeGovernanceService(path)
    review = service.review_conflict(sources)
    before = tables(path)
    gate = service.assess_proposed_transition(review, target_kind=target,
                                              current_status=current, proposed_status=proposed)
    assert gate.write_permitted is False and expected in gate.reason_codes
    assert "caller_status_unverified" in gate.reason_codes
    assert before == tables(path)


@pytest.mark.parametrize(("target", "current", "proposed"), [
    ("knowledge_revision", "hypothesis", "verified"),
    ("graph_relation", "verified", "validated"),
    ("memory", "candidate", "validated"),
    ("graph_relation", "hypothesis", "unrecognized"),
])
def test_invalid_transition_namespace_rejected(tmp_path, target, current, proposed):
    path, sources, _ = _dataset(tmp_path)
    service = KnowledgeGovernanceService(path)
    review = service.review_conflict(sources)
    with pytest.raises(ValueError):
        service.assess_proposed_transition(review, target_kind=target,
                                           current_status=current, proposed_status=proposed)


def test_stale_or_forged_review_never_grants_write(tmp_path):
    path, sources, _ = _dataset(tmp_path)
    service = KnowledgeGovernanceService(path)
    review = service.review_conflict(sources)
    with sqlite3.connect(path) as db:
        db.execute("DELETE FROM raw_documents WHERE document_id='run-2-reflection'")
    gate = service.assess_proposed_transition(review, target_kind="graph_relation",
                                              current_status="hypothesis", proposed_status="validated")
    assert "stale_or_untrusted_review" in gate.reason_codes
    assert gate.write_permitted is False
    forged = replace(review, reason_codes=review.reason_codes + ("forged",))
    forged_gate = service.assess_proposed_transition(forged, target_kind="graph_relation",
                                                     current_status="hypothesis", proposed_status="validated")
    assert forged_gate.write_permitted is False
    assert "stale_or_untrusted_review" in forged_gate.reason_codes


@pytest.mark.parametrize("bad", [(), ("x",), (KnowledgeClaimSource("x", 1), KnowledgeClaimSource("x", 1))])
def test_invalid_sources_are_programmer_errors(tmp_path, bad):
    path, _, _ = _dataset(tmp_path)
    with pytest.raises(ValueError):
        KnowledgeGovernanceService(path).review_conflict(bad)
    with pytest.raises(ValueError):
        KnowledgeClaimSource("x", 0)


def test_missing_database_and_separate_authority_fail_closed(tmp_path):
    missing = tmp_path / "missing.sqlite3"
    source = KnowledgeClaimSource("m", 1)
    review = KnowledgeGovernanceService(missing).review_conflict((source,))
    assert review.verdict == "unverifiable" and review.recommendation == "block_governance_action"
    path, sources, _ = _dataset(tmp_path)
    other = tmp_path / "other.sqlite3"
    other.write_bytes(path.read_bytes())
    review = KnowledgeGovernanceService(path, reflections_database=other).review_conflict(sources)
    assert review.verdict == "unverifiable"


def test_database_change_during_governance_blocks_positive_result(tmp_path, monkeypatch):
    path, sources, _ = _dataset(tmp_path)
    original = KnowledgeConflictDetector.assess_conflicts

    def mutate(detector, supplied):
        result = original(detector, supplied)
        with sqlite3.connect(path) as db:
            db.execute("UPDATE memories SET updated_at='changed' WHERE memory_id=?", (sources[0].memory_id,))
        return result

    monkeypatch.setattr(KnowledgeConflictDetector, "assess_conflicts", mutate)
    review = KnowledgeGovernanceService(path).review_conflict(sources)
    assert review.verdict == "unverifiable"
    assert review.reason_codes[0] == "governance_database_changed"
    assert review.recommendation == "block_governance_action"
    assert not review.compared_claims and not review.source_fingerprints


def test_unexpected_detector_exception_is_not_positive_advice(tmp_path, monkeypatch):
    path, sources, _ = _dataset(tmp_path)

    def broken(*_args, **_kwargs):
        raise RuntimeError("detector failed")

    monkeypatch.setattr(KnowledgeConflictDetector, "assess_conflicts", broken)
    with pytest.raises(KnowledgeGovernanceError):
        KnowledgeGovernanceService(path).review_conflict(sources)


def test_exclusive_sqlite_lock_fails_closed(tmp_path):
    path, sources, _ = _dataset(tmp_path)
    with sqlite3.connect(path, timeout=1.0) as blocker:
        blocker.execute("BEGIN EXCLUSIVE")
        review = KnowledgeGovernanceService(path).review_conflict(sources)
        assert review.verdict == "unverifiable"
        assert review.recommendation == "block_governance_action"
        assert not review.compared_claims
        blocker.rollback()


def test_policy_version_and_model_invariants(tmp_path):
    path, sources, _ = _dataset(tmp_path, ("improved", "improved"))
    review = KnowledgeGovernanceService(path).review_conflict(sources)
    with pytest.raises(ValueError, match="policy version"):
        replace(review, policy_version="5D.2-v1")
    with pytest.raises(ValueError, match="disagrees"):
        replace(review, recommendation="manual_review_required")
    with pytest.raises(ValueError, match="identifiers disagree"):
        replace(review, claim_ids=())
    with pytest.raises(ValueError, match="cannot authorize writes"):
        replace(review, write_permitted=True)
