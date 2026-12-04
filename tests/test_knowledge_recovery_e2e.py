"""Real SQLite preflight for the 5D.5 conflict, governance and case chain."""

from contextlib import closing
from dataclasses import asdict, replace
import hashlib
import hmac
import json
import os
import sqlite3
import time

import pytest
from agent_core.llm import LLMResponse

from rade_memory import (GovernanceAdjudicationService, GovernanceRecoveryService,
                         GraphService, KnowledgeClaimSource, RecoveryApprovalCredential,
                         RecoveryExecutionError, VerifiedRecoveryApproval,
                         load_graph_input, validate_graph_evidence)
from rade_memory.summarizer import MemorySummarizer
from rade_memory.knowledge_local_approval import LocalApprovalIssuer, LocalApprovalVerifier
from rade_memory.knowledge_governance_write import GovernanceWriteService
from rade_memory.knowledge_governance_write_models import GovernanceWriteError
from rade_memory.knowledge_governance_write import _json, _verify_review_source_snapshot
from test_knowledge_conflict import _add_claim, TwoExperimentProvider
from test_knowledge_governance_adjudication import (
    TestAdjudicationVerifier, _credential as adjudication_credential,
)
from test_graph_governance_runtime import _runtime
from test_knowledge_governance_write import _approval, _prepare, _services


_KEY = b"test-only-recovery-approval-key"


class DeterministicRecoveryProvider(TwoExperimentProvider):
    """Deterministic model output; archive, 4B and GraphWriter remain real."""

    def stream(self, request, on_text_delta, on_reasoning_delta=None):
        if request.system_prompt.startswith("# RADE 长期经验"):
            source = json.loads(request.messages[0].content)
            refs = [{"source_type": item["source_type"],
                     "source_id": item["source_id"], "description": "archived evidence"}
                    for item in source["evidence"]]
            memory = {"memory_type": "strategy_lesson", "title": "New independent observation",
                      "summary": "A new experiment was completed", "problem": None,
                      "cause": None, "strategy": None, "outcome": None,
                      "experience_rule": "Retest in a comparable scene",
                      "scenario_features": {}, "applicable_conditions": {},
                      "confidence": 0.5, "status": "candidate", "evidence": refs}
            return LLMResponse(json.dumps({"memories": [memory]}))
        return super().stream(request, on_text_delta, on_reasoning_delta)


def _new_successor(path, index=3):
    _add_claim(path, index, "improved", build_graph=False)
    summary = MemorySummarizer(DeterministicRecoveryProvider()).summarize(path, f"run-{index}")
    assert summary.status == "completed" and len(summary.memory_ids) == 1
    return KnowledgeClaimSource(summary.memory_ids[0], 1)


def _prepared_recovery(tmp_path):
    path, sources, _, _, governor, review, _ = _services(tmp_path)
    action_plan = _prepare(governor, review)
    governor.commit_action(action_plan, _approval(action_plan))
    adjudicator = GovernanceAdjudicationService._from_trusted_application(
        path, TestAdjudicationVerifier())
    adjudicator.initialize()
    case = adjudicator.prepare_case(sources[0].memory_id, 1)
    decision = adjudicator.prepare_decision(case, "confirm_conflict", "confirmed")
    formal = adjudicator.commit_adjudication(decision, adjudication_credential(decision))
    successor = _new_successor(path)
    recovery = GovernanceRecoveryService._from_trusted_application(path, TestRecoveryVerifier())
    recovery.initialize()
    plan = recovery.prepare_recovery(
        adjudication_id=formal.adjudication_id,
        original_memory_id=sources[0].memory_id, original_memory_version=1,
        successor_memory_id=successor.memory_id, successor_memory_version=1,
        reason="independent new experiment")
    return path, sources, governor, adjudicator, formal, successor, recovery, plan


class TestRecoveryVerifier:
    __test__ = False

    def verify(self, credential):
        value = asdict(credential)
        signature = value.pop("signature")
        if not hmac.compare_digest(signature, hmac.new(
                _KEY, _json(value).encode(), hashlib.sha256).hexdigest()):
            raise ValueError("bad test approval")
        return VerifiedRecoveryApproval(**value)


def _recovery_approval(plan, *, expires=None, approval_id="recovery-test-1"):
    value = dict(issuer="test-recovery-issuer", approval_id=approval_id,
                 actor_id="reviewer-1", plan_digest=plan.plan_digest,
                 database_instance_id=plan.database_instance_id,
                 original_memory_id=plan.original_memory_id,
                 original_memory_version=plan.original_memory_version,
                 successor_memory_id=plan.successor_memory_id,
                 successor_memory_version=plan.successor_memory_version,
                 scopes=("recovery:commit",), issued_at=int(time.time()) - 10,
                 expires_at=int(time.time()) + 300 if expires is None else expires,
                 nonce="test-nonce", key_id="test-key")
    signature = hmac.new(_KEY, _json(value).encode(), hashlib.sha256).hexdigest()
    return RecoveryApprovalCredential(**value, signature=signature)


def _local_request(test_credential):
    value = asdict(test_credential)
    for field in ("signature", "issuer", "approval_id", "issued_at", "expires_at",
                  "nonce", "key_id"):
        value.pop(field)
    return value


def test_e01_e06_conflict_governance_case_and_one_adjudication(tmp_path):
    path, sources, _, _, writer, review, _ = _services(tmp_path)
    assert review.verdict == "conflict_detected"
    assert len(review.compared_claims) == 2
    assert len({claim.scene_digest for claim in review.compared_claims}) == 1
    assert len({claim.knowledge_id for claim in review.compared_claims}) == 1
    assert len({claim.reflection_id for claim in review.compared_claims}) == 2
    print("CONFLICT_DETECTED")
    plan = _prepare(writer, review)
    action = writer.commit_action(plan, _approval(plan))
    assert action.action_status == "committed"
    print("GOVERNANCE_FLAG_COMMITTED")
    with closing(sqlite3.connect(path)) as db:
        db.row_factory = sqlite3.Row
        saved = _verify_review_source_snapshot(db, action.action_id,
                                               instance_id=plan.database_instance_id)
        assert saved == review
    graph = GraphService(path)
    assert graph.query_governed_graph(include_hypotheses=True).relations == ()
    adjudication = GovernanceAdjudicationService(path)
    adjudication.initialize()
    case = adjudication.prepare_case(sources[0].memory_id, 1)
    assert case.current_verdict == "conflict_detected"
    approved = GovernanceAdjudicationService._from_trusted_application(
        path, TestAdjudicationVerifier())
    decision = approved.prepare_decision(case, "confirm_conflict", "confirmed")
    formal = approved.commit_adjudication(decision, adjudication_credential(decision))
    assert formal.decision.decision == "confirm_conflict"
    print("ADJUDICATION_COMMITTED")

    successor = _new_successor(path)
    verified = validate_graph_evidence(load_graph_input(path, successor.memory_id, version=1),
                                       reflections_database=path)
    assert verified.authoritative_reflections[0].authority_verified
    assert len([f for f in verified.experiment_facts if f.level == "result_recomputed"]) == 2
    print("NEW_EVIDENCE_VERIFIED")
    recovery = GovernanceRecoveryService(path)
    recovery.initialize()
    recovery_plan = recovery.prepare_recovery(
        adjudication_id=formal.adjudication_id,
        original_memory_id=sources[0].memory_id, original_memory_version=1,
        successor_memory_id=successor.memory_id, successor_memory_version=1,
        reason="independent new experiment")
    assert recovery_plan.verified_evidence_digest == verified.fingerprint
    credential = _recovery_approval(recovery_plan)
    with pytest.raises(RecoveryExecutionError, match="approval_verifier_unconfigured"):
        recovery.commit_recovery(recovery_plan, credential)
    writer = GovernanceRecoveryService._from_trusted_application(path, TestRecoveryVerifier())
    with pytest.raises(RecoveryExecutionError):
        writer.commit_recovery(recovery_plan, _recovery_approval(recovery_plan, expires=0))
    with pytest.raises(RecoveryExecutionError):
        writer.commit_recovery(recovery_plan, replace(credential, signature="0" * 64))
    committed = writer.commit_recovery(recovery_plan, credential)
    assert committed.status == "pending_graph"
    print("RECOVERY_COMMITTED")
    assert writer.commit_recovery(recovery_plan, credential).recovery_id == committed.recovery_id
    assert writer.get_successor(sources[0].memory_id, 1) == (committed,)
    failed = writer.run_graph_build(committed.recovery_id, object())
    assert failed.status == "failed"
    completed = writer.run_graph_build(committed.recovery_id, DeterministicRecoveryProvider())
    assert completed.status == "completed"
    assert writer.get_recovery_record(committed.recovery_id) == completed
    new_relations = graph.query_governed_graph(
        memory_id=successor.memory_id, memory_version=1,
        include_hypotheses=True, limit=100)
    assert new_relations.relations and new_relations.governance_snapshot_verified
    print("SUCCESSOR_KNOWLEDGE_VERIFIED")
    assert graph.query_governed_graph(
        memory_id=sources[0].memory_id, memory_version=1,
        include_hypotheses=True).relations == ()
    host = _runtime(tmp_path, path)
    try:
        assert host.query_graph(memory_id=sources[0].memory_id,
                                include_hypotheses=True) == ()
        runtime_new = host.query_governed_graph(
            memory_id=successor.memory_id, memory_version=1,
            include_hypotheses=True)
        assert runtime_new.governance_snapshot_verified and runtime_new.relations
        assert host.query_graph(memory_id=successor.memory_id,
                                include_hypotheses=True)
        print("GOVERNED_QUERY_PASS")
    finally:
        host.close()
    assert approved.get_adjudication(formal.adjudication_id) == formal
    assert writer.get_successor(sources[0].memory_id, 1)[0].plan.successor_memory_id == successor.memory_id
    print("E2E_PASS")


def test_local_approval_signer_and_verifier_cover_all_three_write_boundaries(tmp_path):
    key_file = tmp_path / "operator.key"
    key_file.write_bytes(os.urandom(32))
    policy_file = tmp_path / "operators.json"
    policy_file.write_text(json.dumps({"reviewer-1": [
        "governance:flag_conflict", "adjudication:confirm_conflict",
        "recovery:commit"]}), encoding="utf-8")
    issuer = LocalApprovalIssuer(key_file, policy_file, issuer="local-operator")
    verifier = LocalApprovalVerifier(key_file, policy_file, issuer="local-operator")
    path, sources, _, _, _, review, _ = _services(tmp_path)
    writer = GovernanceWriteService._from_trusted_application(path, verifier)
    action_plan = writer.prepare_action(review, "flag_conflict", "operator reviewed")
    action_approval = issuer.sign_request("governance", _local_request(_approval(action_plan)))
    action = writer.commit_action(action_plan, action_approval)
    adjudication = GovernanceAdjudicationService._from_trusted_application(path, verifier)
    adjudication.initialize()
    case = adjudication.prepare_case(sources[0].memory_id, 1)
    decision = adjudication.prepare_decision(case, "confirm_conflict", "operator confirmed")
    adjudication_approval = issuer.sign_request(
        "adjudication", _local_request(adjudication_credential(decision)))
    formal = adjudication.commit_adjudication(decision, adjudication_approval)
    successor = _new_successor(path)
    recovery = GovernanceRecoveryService._from_trusted_application(path, verifier)
    recovery.initialize()
    plan = recovery.prepare_recovery(
        adjudication_id=formal.adjudication_id,
        original_memory_id=sources[0].memory_id, original_memory_version=1,
        successor_memory_id=successor.memory_id, successor_memory_version=1,
        reason="new independent evidence")
    credential = issuer.sign_request("recovery", _local_request(_recovery_approval(plan)))
    record = recovery.commit_recovery(plan, credential)
    assert record.status == "pending_graph"
    assert action.action_id == case.source_governance_action_id
    assert recovery.run_graph_build(record.recovery_id, DeterministicRecoveryProvider()).status == "completed"


def test_review_snapshot_insert_failure_rolls_back_action_and_events(tmp_path):
    path, _, _, _, governor, review, _ = _services(tmp_path)
    plan = _prepare(governor, review)
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("""CREATE TRIGGER reject_snapshot BEFORE INSERT ON knowledge_governance_review_sources
                      BEGIN SELECT RAISE(ABORT,'injected snapshot failure'); END""")
    with pytest.raises(GovernanceWriteError, match="governance_integrity_conflict"):
        governor.commit_action(plan, _approval(plan))
    with closing(sqlite3.connect(path)) as db:
        for table in ("knowledge_governance_actions", "knowledge_governance_state_events",
                      "knowledge_governance_review_sources"):
            assert db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] == 0


def test_corrupt_review_snapshot_rejects_formal_case(tmp_path):
    path, sources, _, _, governor, review, _ = _services(tmp_path)
    plan = _prepare(governor, review)
    governor.commit_action(plan, _approval(plan))
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("DROP TRIGGER governance_review_sources_immutable_update")
        db.execute("UPDATE knowledge_governance_review_sources SET source_digest=?", ("0" * 64,))
    with pytest.raises(Exception, match="review_source_snapshot_mismatch"):
        GovernanceAdjudicationService(path).prepare_case(sources[0].memory_id, 1)


def test_recovery_event_failure_rolls_back_succession(tmp_path):
    path, _, _, _, _, _, recovery, plan = _prepared_recovery(tmp_path)
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("""CREATE TRIGGER reject_recovery_event BEFORE INSERT ON knowledge_recovery_events
                      BEGIN SELECT RAISE(ABORT,'injected recovery failure'); END""")
    with pytest.raises(RecoveryExecutionError, match="recovery_storage_failed"):
        recovery.commit_recovery(plan, _recovery_approval(plan))
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("SELECT COUNT(*) FROM knowledge_recovery_successions").fetchone()[0] == 0
        assert db.execute("SELECT COUNT(*) FROM knowledge_recovery_events").fetchone()[0] == 0


def test_new_evidence_change_rejects_prepared_recovery(tmp_path):
    path, _, _, _, _, successor, recovery, plan = _prepared_recovery(tmp_path)
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("UPDATE raw_documents SET content='{}' WHERE scene_run_id='run-3' AND document_type='reflection'")
    with pytest.raises(RecoveryExecutionError, match="successor_evidence_unverifiable"):
        recovery.commit_recovery(plan, _recovery_approval(plan))
    assert recovery.get_successor(plan.original_memory_id, 1) == ()


def test_approval_replay_on_different_successor_is_rejected(tmp_path):
    path, _, _, _, formal, _, recovery, plan = _prepared_recovery(tmp_path)
    approval = _recovery_approval(plan)
    recovery.commit_recovery(plan, approval)
    next_successor = _new_successor(path, index=4)
    second = recovery.prepare_recovery(
        adjudication_id=formal.adjudication_id,
        original_memory_id=plan.original_memory_id, original_memory_version=1,
        successor_memory_id=next_successor.memory_id, successor_memory_version=1,
        reason="another independent experiment")
    with pytest.raises(RecoveryExecutionError, match="approval_scope_denied"):
        recovery.commit_recovery(second, approval)
    with pytest.raises(RecoveryExecutionError, match="approval_replay"):
        recovery.commit_recovery(second, _recovery_approval(second))
    assert len(recovery.get_successor(plan.original_memory_id, 1)) == 1
