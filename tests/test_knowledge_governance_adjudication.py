"""5D.4 tests over real file-backed SQLite, 5C claims and 5D.2 approvals."""

from __future__ import annotations

import hashlib
import hmac
import json
import gc
import sqlite3
import time
from dataclasses import FrozenInstanceError, asdict, replace
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing

import pytest

from rade_memory import (
    AdjudicationApprovalCredential, AdjudicationError,
    GovernanceAdjudicationService, GraphService, KnowledgeVerifier,
    VerifiedAdjudicationApproval,
)
from rade_memory.knowledge_governance_write_models import GovernanceWriteError
from rade_memory.knowledge_governance_write import _json
from test_knowledge_conflict import tables
from test_knowledge_governance_query import _fixture, _mark
from test_knowledge_governance_write import _approval, _prepare, _services


_TEST_KEY = b"test-only-adjudication-key-not-for-production"


@pytest.fixture(autouse=True)
def _collect_sqlite_fixtures():
    # Baseline fixture helpers use sqlite3 connection context managers, which
    # commit but do not close. Collect those handles before another test starts
    # a warnings.catch_warnings() section.
    yield
    gc.collect()


class TestAdjudicationVerifier:
    __test__ = False

    def verify(self, credential):
        fields = asdict(credential)
        signature = fields.pop("signature")
        if (fields["issuer"] != "test-issuer"
                or not hmac.compare_digest(signature, hmac.new(
                    _TEST_KEY, _json(fields).encode(), hashlib.sha256).hexdigest())):
            raise ValueError("invalid test approval")
        return VerifiedAdjudicationApproval(**fields)


def _credential(plan, *, approval_id="approval-1", scopes=None, expires=None):
    fields = dict(
        issuer="test-issuer", approval_id=approval_id, actor_id="reviewer-1",
        adjudication_digest=plan.adjudication_digest,
        database_instance_id=plan.database_instance_id,
        case_id=plan.case.case_id, case_digest=plan.case.case_digest,
        decision=plan.decision.decision,
        target_memory_versions=plan.target_memory_versions,
        scopes=scopes if scopes is not None else (
            "decision:" + plan.decision.decision,
            *("memory:" + mid + ":" + str(ver)
              for mid, ver in plan.target_memory_versions)),
        issued_at=int(time.time()) - 10,
        expires_at=int(time.time()) + 300 if expires is None else expires,
        nonce="test-nonce", key_id="test-key",
    )
    signature = hmac.new(_TEST_KEY, _json(fields).encode(), hashlib.sha256).hexdigest()
    return AdjudicationApprovalCredential(**fields, signature=signature)


def _ready(tmp_path, *, effects=("improved", "regressed"), journal="delete"):
    path, sources, _, _, service, review, _ = _services(
        tmp_path, effects, journal=journal)
    decision = "flag_conflict" if review.verdict == "conflict_detected" else "request_review"
    gov_plan = _prepare(service, review, decision)
    service.commit_action(gov_plan, _approval(gov_plan))
    adjudication = GovernanceAdjudicationService(path)
    case = adjudication.prepare_case(sources[0].memory_id, sources[0].memory_version)
    return path, sources, adjudication, case


def _plan_and_credential(adjudication, case, *, decision=None, approval_id="approval-1"):
    decision = decision or ("confirm_conflict" if case.current_verdict == "conflict_detected"
                            else "insufficient_evidence")
    plan = adjudication.prepare_decision(case, decision, "human reviewed the trusted evidence",
                                         case.evidence_refs[:1])
    return plan, _credential(plan, approval_id=approval_id)


def test_d4_01_conflict_case_comes_from_verified_multi_target_action(tmp_path):
    path, sources, service, review, graph, original = _fixture(tmp_path)
    gov_plan, gov_result = _mark(service, review)
    adjudication = GovernanceAdjudicationService(path)
    before = tables(path)
    case = adjudication.prepare_case(sources[0].memory_id, 1)
    assert case.source_governance_action_id == gov_plan.action_id
    assert case.source_governance_event_sequences == gov_result.event_sequences
    assert case.target_memory_versions == tuple((s.memory_id, 1) for s in sources)
    assert case.current_verdict == "conflict_detected"
    assert case.original_review_id == case.current_review_id == review.review_id
    assert len(case.compared_claims) == 2 and case.source_fingerprints
    assert tables(path) == before
    assert GraphService(path).query_graph(include_hypotheses=True) == original
    with pytest.raises(FrozenInstanceError):
        case.current_verdict = "consistent"


@pytest.mark.parametrize("effects,expected", [
    (("improved", "unchanged"), "mixed_evidence"),
    (("improved",), "insufficient_evidence"),
])
def test_d4_02_review_case_reuses_real_5c_claims(tmp_path, effects, expected):
    path, sources, _, _, service, review, _ = _services(tmp_path, effects)
    assert review.verdict == expected
    gov_plan = _prepare(service, review, "request_review")
    service.commit_action(gov_plan, _approval(gov_plan))
    adjudication = GovernanceAdjudicationService(path)
    case = adjudication.prepare_case(sources[0].memory_id, 1)
    assert case.current_verdict == expected
    assert case.target_governance_states == ("needs_review",) * len(sources)
    plan, _ = _plan_and_credential(adjudication, case)
    assert plan.decision.decision == "insufficient_evidence"


def test_d4_03_default_closed_commit_idempotency_and_unchanged_authority(tmp_path):
    path, sources, default, case = _ready(tmp_path)
    default.initialize()
    assert not default.production_adjudication_enabled
    plan, credential = _plan_and_credential(default, case)
    with pytest.raises(AdjudicationError, match="approval_verifier_unconfigured"):
        default.commit_adjudication(plan, credential)
    service = GovernanceAdjudicationService._from_trusted_application(
        path, TestAdjudicationVerifier())
    before = {k: v for k, v in tables(path).items()
              if not k.startswith("knowledge_governance_adjudication") and k != "sqlite_sequence"}
    first = service.commit_adjudication(plan, credential)
    with closing(sqlite3.connect(path)) as db, db:
        stored = db.execute(
            "SELECT original_assessment_id,current_assessment_id,policy_version "
            "FROM knowledge_governance_adjudications WHERE adjudication_id=?",
            (first.adjudication_id,),
        ).fetchone()
        assert stored == (case.original_assessment_id, case.current_assessment_id,
                          case.policy_version)
    second = service.commit_adjudication(plan, credential)
    assert first.action_status == "committed" and second.action_status == "already_committed"
    assert first.adjudication_id == second.adjudication_id
    assert service.get_adjudication(first.adjudication_id) == first
    assert service.list_adjudications(sources[0].memory_id) == (first,)
    assert service.get_latest_adjudication(sources[0].memory_id, 1) == first
    assert service.get_recovery_plan(first.adjudication_id) is None
    after = {k: v for k, v in tables(path).items()
             if not k.startswith("knowledge_governance_adjudication") and k != "sqlite_sequence"}
    assert before == after
    assert GraphService(path).query_governed_graph(include_hypotheses=True).relations == ()


@pytest.mark.parametrize("mutation", [
    "bad_signature", "wrong_digest", "wrong_instance", "wrong_case", "wrong_decision",
    "wrong_target", "missing_scope", "expired",
])
def test_d4_04_approval_binding_rejects_mutations(tmp_path, mutation):
    path, _, _, case = _ready(tmp_path)
    service = GovernanceAdjudicationService._from_trusted_application(path, TestAdjudicationVerifier())
    service.initialize()
    plan, credential = _plan_and_credential(service, case)
    if mutation == "bad_signature":
        credential = replace(credential, signature="0" * 64)
    else:
        fields = asdict(credential)
        fields.pop("signature")
        if mutation == "wrong_digest": fields["adjudication_digest"] = "0" * 64
        if mutation == "wrong_instance": fields["database_instance_id"] = "f" * 32
        if mutation == "wrong_case": fields["case_digest"] = "0" * 64
        if mutation == "wrong_decision": fields["decision"] = "dismiss_conflict"
        if mutation == "wrong_target": fields["target_memory_versions"] = (("other", 1),)
        if mutation == "missing_scope": fields["scopes"] = ()
        if mutation == "expired": fields["expires_at"] = int(time.time()) - 1
        signature = hmac.new(_TEST_KEY, _json(fields).encode(), hashlib.sha256).hexdigest()
        credential = AdjudicationApprovalCredential(**fields, signature=signature)
    with pytest.raises(AdjudicationError):
        service.commit_adjudication(plan, credential)
    assert service.list_adjudications() == ()


def test_d4_05_recovery_proposal_is_read_only_and_bound_to_sources(tmp_path):
    path, sources, service, case = _ready(tmp_path)
    service.initialize()
    before = tables(path)
    mid, ver = case.target_memory_versions[0]
    recovery = service.prepare_recovery_plan(
        case, memory_id=mid, memory_version=ver,
        proposed_content=json.dumps({"title": "pending successor"}),
        proposed_evidence_refs=case.evidence_refs[:2],
        proposed_change_reason="new evidence review", recovery_rationale="manual proposal")
    assert recovery.write_permitted is False
    assert recovery.expected_next_version == ver + 1
    assert tables(path) == before
    with pytest.raises(AdjudicationError, match="recovery_evidence_untrusted"):
        service.prepare_recovery_plan(
            case, memory_id=mid, memory_version=ver, proposed_content="{}",
            proposed_evidence_refs=(("raw_document", "invented"),),
            proposed_change_reason="reason", recovery_rationale="reason")
    plan = service.prepare_decision(case, "propose_superseding_version",
                                    "proposal only", case.evidence_refs[:1], recovery)
    writer = GovernanceAdjudicationService._from_trusted_application(
        path, TestAdjudicationVerifier())
    record = writer.commit_adjudication(plan, _credential(plan))
    assert writer.get_recovery_plan(record.adjudication_id) == recovery
    with closing(sqlite3.connect(path)) as db, db:
        assert db.execute("SELECT MAX(version) FROM memory_versions WHERE memory_id=?",
                          (mid,)).fetchone()[0] == ver


@pytest.mark.parametrize("decision", ["dismiss_conflict", "scope_separation", "insufficient_evidence"])
def test_d4_06_unreachable_decisions_do_not_bypass_verdict(tmp_path, decision):
    _, _, service, case = _ready(tmp_path)
    with pytest.raises(AdjudicationError, match="decision_verdict_mismatch"):
        service.prepare_decision(case, decision, "human reason")


@pytest.mark.parametrize("mutation", ["action", "event", "schema", "instance"])
def test_d4_07_governance_corruption_blocks_case(tmp_path, mutation):
    path, sources, service, case = _ready(tmp_path)
    with closing(sqlite3.connect(path)) as db, db:
        if mutation == "action":
            db.execute("DROP TRIGGER governance_actions_immutable_update")
            db.execute("UPDATE knowledge_governance_actions SET reason='tampered'")
        elif mutation == "event":
            db.execute("DROP TRIGGER governance_events_immutable_update")
            db.execute("UPDATE knowledge_governance_state_events SET event_seq=event_seq+20")
        elif mutation == "schema":
            db.execute("DROP TRIGGER governance_meta_immutable_delete")
            db.execute("DELETE FROM knowledge_governance_meta")
        else:
            db.execute("DROP TRIGGER governance_meta_immutable_update")
            db.execute("UPDATE knowledge_governance_meta SET database_instance_id=?", ("f" * 32,))
    with pytest.raises((AdjudicationError, RuntimeError)):
        service.prepare_case(sources[0].memory_id, 1)


@pytest.mark.parametrize("mutation", ["row", "event", "meta", "missing_event"])
def test_d4_08_adjudication_history_corruption_blocks_every_read(tmp_path, mutation):
    path, sources, _, case = _ready(tmp_path)
    writer = GovernanceAdjudicationService._from_trusted_application(
        path, TestAdjudicationVerifier())
    writer.initialize()
    plan, credential = _plan_and_credential(writer, case)
    record = writer.commit_adjudication(plan, credential)
    with closing(sqlite3.connect(path)) as db, db:
        if mutation == "row":
            db.execute("DROP TRIGGER adjudications_immutable_update")
            db.execute("UPDATE knowledge_governance_adjudications SET rationale='tampered'")
        elif mutation == "event":
            db.execute("DROP TRIGGER adjudication_events_immutable_update")
            db.execute("UPDATE knowledge_governance_adjudication_events SET event_seq=event_seq+20")
        elif mutation == "meta":
            db.execute("DROP TRIGGER adjudication_meta_immutable_update")
            db.execute("UPDATE knowledge_governance_adjudication_meta SET database_instance_id=?",
                       ("f" * 32,))
        else:
            db.execute("DROP TRIGGER adjudication_events_immutable_delete")
            db.execute("DELETE FROM knowledge_governance_adjudication_events")
    with pytest.raises(AdjudicationError):
        writer.get_adjudication(record.adjudication_id)
    with pytest.raises(AdjudicationError):
        writer.list_adjudications()


@pytest.mark.parametrize("table", [
    "knowledge_governance_adjudications", "knowledge_governance_adjudication_events",
    "knowledge_governance_adjudication_meta",
])
@pytest.mark.parametrize("action", ["UPDATE", "DELETE"])
def test_d4_09_immutable_ledger_triggers(tmp_path, table, action):
    path, _, _, case = _ready(tmp_path)
    writer = GovernanceAdjudicationService._from_trusted_application(
        path, TestAdjudicationVerifier())
    writer.initialize()
    plan, credential = _plan_and_credential(writer, case)
    writer.commit_adjudication(plan, credential)
    with closing(sqlite3.connect(path)) as db, db:
        statement = (f"UPDATE {table} SET rowid=rowid" if action == "UPDATE"
                     else f"DELETE FROM {table}")
        with pytest.raises(sqlite3.IntegrityError):
            db.execute(statement)


def test_d4_10_missing_schema_read_does_not_initialize(tmp_path):
    path, sources, service, case = _ready(tmp_path)
    with pytest.raises(AdjudicationError, match="adjudication_schema_unavailable"):
        service.list_adjudications()
    with closing(sqlite3.connect(path)) as db, db:
        assert db.execute("SELECT 1 FROM sqlite_master WHERE name='knowledge_governance_adjudication_meta'").fetchone() is None


def test_d4_11_unflagged_and_fake_version_cannot_create_case(tmp_path):
    path, sources, _, _, _, _, _ = _services(tmp_path)
    service = GovernanceAdjudicationService(path)
    with pytest.raises(AdjudicationError, match="adjudication_target_unflagged"):
        service.prepare_case(sources[0].memory_id, 1)
    with pytest.raises(AdjudicationError, match="adjudication_target_unflagged"):
        service.prepare_case("invented", 1)
    with pytest.raises(AdjudicationError, match="adjudication_target_unflagged"):
        service.prepare_case(sources[0].memory_id, 99)


@pytest.mark.parametrize("mutation", ["case_id", "source_fingerprint", "verdict", "event_seq"])
def test_d4_12_mutated_case_cannot_prepare_plan(tmp_path, mutation):
    _, _, service, case = _ready(tmp_path)
    if mutation == "case_id":
        changed = replace(case, case_id="case_" + "0" * 64,
                          case_digest="0" * 64)
    elif mutation == "source_fingerprint":
        claim = replace(case.compared_claims[0], source_fingerprint="0" * 64)
        changed = replace(case, compared_claims=(claim, *case.compared_claims[1:]),
                          source_fingerprints=("0" * 64, *case.source_fingerprints[1:]))
    elif mutation == "verdict":
        changed = replace(case, current_verdict="consistent")
    else:
        changed = replace(case, source_governance_event_sequences=(999, *case.source_governance_event_sequences[1:]))
    with pytest.raises(AdjudicationError, match="case_digest_mismatch"):
        service.prepare_decision(changed, "confirm_conflict", "reason")


@pytest.mark.parametrize("mutation", ["reflection", "source", "version", "graph_ref"])
def test_d4_13_source_or_version_change_stales_case(tmp_path, mutation):
    path, sources, service, case = _ready(tmp_path)
    with closing(sqlite3.connect(path)) as db, db:
        if mutation == "reflection":
            db.execute("UPDATE memories SET source_reflection_id='invented' WHERE memory_id=?",
                       (sources[0].memory_id,))
        elif mutation == "source":
            db.execute("UPDATE raw_documents SET content='{}' WHERE document_type='reflection'")
        elif mutation == "version":
            db.execute("INSERT INTO memory_versions SELECT memory_id,2,content_json,change_reason,evidence_json,created_at "
                       "FROM memory_versions WHERE memory_id=? AND version=1", (sources[0].memory_id,))
        else:
            db.execute("DELETE FROM knowledge_evidence WHERE subject_type='graph_relation' "
                       "AND subject_id=(SELECT relation_id FROM graph_relations LIMIT 1)")
    with pytest.raises(AdjudicationError):
        service.prepare_decision(case, "confirm_conflict", "reason")


def test_d4_14_unrelated_governance_corruption_blocks_case(tmp_path):
    path, sources, service, case = _ready(tmp_path)
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("DROP TRIGGER governance_actions_immutable_update")
        db.execute("UPDATE knowledge_governance_actions SET reason='changed'")
    with pytest.raises(AdjudicationError):
        service.prepare_case(sources[0].memory_id, 1)


@pytest.mark.parametrize("mutation", ["wrong_signature", "wrong_case", "wrong_approval", "wrong_targets"])
def test_d4_15_plan_or_approval_replay_is_rejected(tmp_path, mutation):
    path, _, _, case = _ready(tmp_path)
    writer = GovernanceAdjudicationService._from_trusted_application(path, TestAdjudicationVerifier())
    writer.initialize()
    plan, credential = _plan_and_credential(writer, case)
    first = writer.commit_adjudication(plan, credential)
    if mutation == "wrong_signature":
        credential = replace(credential, signature="0" * 64)
        with pytest.raises(AdjudicationError, match="approval_invalid"):
            writer.commit_adjudication(plan, credential)
    elif mutation == "wrong_case":
        other = writer.prepare_decision(case, "confirm_conflict", "different rationale")
        with pytest.raises(AdjudicationError, match="adjudication_identity_conflict"):
            writer.commit_adjudication(plan, _credential(plan, approval_id="other-approval"))
        with pytest.raises(AdjudicationError, match="approval_replay"):
            writer.commit_adjudication(other, _credential(other))
    elif mutation == "wrong_approval":
        with pytest.raises(AdjudicationError, match="adjudication_identity_conflict"):
            writer.commit_adjudication(plan, _credential(plan, approval_id="other-approval"))
    else:
        with pytest.raises(ValueError, match="invalid adjudication plan"):
            replace(plan, target_memory_versions=(("other", 1),))
    assert writer.get_adjudication(first.adjudication_id) == first


def test_d4_16_same_case_cannot_receive_different_formal_decision(tmp_path):
    path, _, _, case = _ready(tmp_path)
    writer = GovernanceAdjudicationService._from_trusted_application(path, TestAdjudicationVerifier())
    writer.initialize()
    first, credential = _plan_and_credential(writer, case)
    writer.commit_adjudication(first, credential)
    second = writer.prepare_decision(case, "confirm_conflict", "different rationale")
    with pytest.raises(AdjudicationError, match="case_already_adjudicated"):
        writer.commit_adjudication(second, _credential(second, approval_id="second-approval"))


@pytest.mark.parametrize("journal", ["wal", "delete"])
def test_d4_17_two_threads_one_case_commit_once(tmp_path, journal):
    path, _, _, case = _ready(tmp_path, journal=journal)
    writer = GovernanceAdjudicationService._from_trusted_application(path, TestAdjudicationVerifier())
    writer.initialize()
    plan, credential = _plan_and_credential(writer, case)
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: writer.commit_adjudication(plan, credential), range(2)))
    assert {item.action_status for item in results} == {"committed", "already_committed"}
    assert len(writer.list_adjudications()) == 1


@pytest.mark.parametrize("table", [
    "knowledge_governance_adjudications", "knowledge_governance_adjudication_events",
    "knowledge_governance_adjudication_meta",
])
def test_d4_18_replaced_immutability_trigger_is_detected(tmp_path, table):
    path, _, service, case = _ready(tmp_path)
    service.initialize()
    names = {
        "knowledge_governance_adjudications": "adjudications_immutable_update",
        "knowledge_governance_adjudication_events": "adjudication_events_immutable_update",
        "knowledge_governance_adjudication_meta": "adjudication_meta_immutable_update",
    }
    name = names[table]
    with closing(sqlite3.connect(path)) as db, db:
        db.execute(f"DROP TRIGGER {name}")
        db.execute(f"CREATE TRIGGER {name} BEFORE UPDATE ON {table} BEGIN SELECT 1; END")
    with pytest.raises(AdjudicationError, match="adjudication_schema_incomplete"):
        service.list_adjudications()


def test_d4_19_recovery_evidence_must_belong_to_selected_memory(tmp_path):
    _, _, service, case = _ready(tmp_path)
    first, second = case.compared_claims
    other_only = next(ref for ref in second.source_refs if ref not in first.source_refs)
    with pytest.raises(AdjudicationError, match="recovery_evidence_untrusted"):
        service.prepare_recovery_plan(
            case, memory_id=first.memory_id, memory_version=first.memory_version,
            proposed_content="{}", proposed_evidence_refs=(other_only,),
            proposed_change_reason="reason", recovery_rationale="reason")


def test_d4_20_unrelated_adjudication_corruption_blocks_idempotent_retry(tmp_path):
    path, _, _, case = _ready(tmp_path)
    writer = GovernanceAdjudicationService._from_trusted_application(path, TestAdjudicationVerifier())
    writer.initialize()
    plan, credential = _plan_and_credential(writer, case)
    writer.commit_adjudication(plan, credential)
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("DROP TRIGGER adjudication_events_immutable_update")
        db.execute("UPDATE knowledge_governance_adjudication_events SET event_hash='0'")
    with pytest.raises(AdjudicationError):
        writer.commit_adjudication(plan, credential)


def test_d4_21_event_insert_failure_rolls_back_adjudication(tmp_path):
    path, _, _, case = _ready(tmp_path)
    writer = GovernanceAdjudicationService._from_trusted_application(path, TestAdjudicationVerifier())
    writer.initialize()
    plan, credential = _plan_and_credential(writer, case)
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("""CREATE TRIGGER reject_adjudication_event
                      BEFORE INSERT ON knowledge_governance_adjudication_events
                      BEGIN SELECT RAISE(ABORT, 'injected event failure'); END""")
    with pytest.raises(AdjudicationError, match="adjudication_storage_unavailable"):
        writer.commit_adjudication(plan, credential)
    with closing(sqlite3.connect(path)) as db, db:
        assert db.execute("SELECT COUNT(*) FROM knowledge_governance_adjudications").fetchone()[0] == 0
        assert db.execute("SELECT COUNT(*) FROM knowledge_governance_adjudication_events").fetchone()[0] == 0
        db.execute("DROP TRIGGER reject_adjudication_event")
    assert writer.commit_adjudication(plan, credential).action_status == "committed"
