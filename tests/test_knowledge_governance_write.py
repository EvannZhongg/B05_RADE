"""5D.2 ledger tests use genuine file-backed authority and real 5C validation."""

from __future__ import annotations

import hashlib
import hmac
import json
import multiprocessing
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace

import pytest

from rade_memory import (
    ApprovalCredential, GovernanceWriteError, GovernanceWriteService,
    KnowledgeGovernanceService, KnowledgeVerifier, VerifiedApproval,
)
from rade_memory.knowledge_governance_write import _json
from test_knowledge_conflict import _add_claim, _dataset, tables


_TEST_KEY = b"test-only-governance-key-never-used-by-production"


class TestApprovalVerifier:
    """Test-only HMAC issuer. No production installer or default uses this class."""

    __test__ = False

    def verify(self, credential):
        if (credential.issuer != "test-issuer" or credential.key_id != "test-key"
                or credential.actor_id not in {"reviewer-1", "reviewer-2"}):
            raise ValueError("untrusted test issuer, key or actor")
        fields = asdict(credential)
        signature = fields.pop("signature")
        expected = hmac.new(_TEST_KEY, _json(fields).encode(), hashlib.sha256).hexdigest()
        if not hmac.compare_digest(signature, expected):
            raise ValueError("invalid test signature")
        return VerifiedApproval(**fields)


def _approval(plan, *, approval_id="approval-1", actor_id="reviewer-1", expires=None):
    targets = tuple((t.memory_id, t.memory_version) for t in plan.targets)
    fields = dict(issuer="test-issuer", approval_id=approval_id, actor_id=actor_id,
                  action_digest=plan.action_digest, database_instance_id=plan.database_instance_id,
                  scopes=("decision:" + plan.decision,
                          *("memory:" + mid + ":" + str(ver) for mid, ver in targets)),
                  target_memory_versions=targets, issued_at=int(time.time()) - 10,
                  expires_at=int(time.time()) + 300 if expires is None else expires,
                  nonce="test-nonce", key_id="test-key")
    signature = hmac.new(_TEST_KEY, _json(fields).encode(), hashlib.sha256).hexdigest()
    return ApprovalCredential(**fields, signature=signature)


def _services(tmp_path, effects=("improved", "regressed"), overrides=None, *, journal="delete"):
    path, sources, reflections = _dataset(tmp_path, effects, overrides)
    with sqlite3.connect(path) as db:
        db.execute("PRAGMA journal_mode=" + journal)
    governance = KnowledgeGovernanceService(path)
    closed = GovernanceWriteService(path, governance)
    instance = closed.initialize()
    service = GovernanceWriteService._from_trusted_application(path, TestApprovalVerifier(), governance)
    review = governance.review_conflict(sources)
    return path, sources, reflections, closed, service, review, instance


def _prepare(service, review, decision="flag_conflict", reason="human review requested"):
    return service.prepare_action(review, decision, reason)


def _authority_tables(path):
    return {name: rows for name, rows in tables(path).items()
            if not name.startswith("knowledge_governance_") and name != "sqlite_sequence"}


def _worker(path, plan, credential, queue):
    service = GovernanceWriteService._from_trusted_application(path, TestApprovalVerifier())
    try:
        result = service.commit_action(plan, credential)
        queue.put(result.action_status)
    except GovernanceWriteError as error:
        queue.put(error.code)


def test_d2_01_default_closed_and_explicit_schema(tmp_path):
    path, sources, _, closed, service, review, instance = _services(tmp_path)
    assert len(instance) == 32 and service.production_write_enabled and not closed.production_write_enabled
    plan = _prepare(closed, review)
    with pytest.raises(GovernanceWriteError, match="approval_verifier_unconfigured"):
        closed.commit_action(plan, _approval(plan))
    assert closed.get_current_state(sources[0].memory_id, 1) is None
    assert closed.initialize() == instance


@pytest.mark.parametrize("effects,decision,verdict,state", [
    (("improved", "regressed"), "flag_conflict", "conflict_detected", "conflict_flagged"),
    (("improved", "unchanged"), "request_review", "mixed_evidence", "needs_review"),
    (("improved",), "request_review", "insufficient_evidence", "needs_review"),
    (("improved", "improved"), "record_consistency", "consistent", None),
])
def test_d2_real_evidence_decision_and_original_tables(tmp_path, effects, decision, verdict, state):
    path, sources, _, _, service, review, _ = _services(tmp_path, effects)
    assert review.verdict == verdict
    before = _authority_tables(path)
    plan = _prepare(service, review, decision)
    assert tuple((t.memory_id, t.memory_version) for t in plan.targets) == tuple(
        (c.memory_id, c.memory_version) for c in review.compared_claims)
    result = service.commit_action(plan, _approval(plan))
    assert result.action_status == "committed"
    assert len(result.event_sequences) == (len(plan.targets) if state else 0)
    assert result.event_sequences == tuple(sorted(result.event_sequences))
    assert all(service.get_current_state(t.memory_id, t.memory_version) == state for t in plan.targets)
    assert before == _authority_tables(path)
    assert service.get_action(plan.action_id) == result
    assert service.list_actions(limit=1) == (result,)
    assert service.list_actions(plan.targets[0].memory_id, 1) == (result,)


def test_d2_not_comparable_is_action_without_state_events(tmp_path):
    path, _, _, _, service, review, _ = _services(
        tmp_path, overrides={2: {"seed": 8}})
    assert review.verdict == "not_comparable"
    plan = _prepare(service, review, "record_scope_separation")
    result = service.commit_action(plan, _approval(plan))
    assert result.event_sequences == ()
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT COUNT(*) FROM knowledge_governance_state_events").fetchone()[0] == 0


def test_d2_empty_trusted_targets_do_not_write(tmp_path):
    path, sources, _, _, service, review, _ = _services(
        tmp_path, ("improved", "improved"), {2: {"with_allocation": False, "build_graph": False}})
    assert review.verdict == "insufficient_evidence" and not review.compared_claims
    with pytest.raises(GovernanceWriteError, match="insufficient_evidence_no_authoritative_target"):
        _prepare(service, review, "request_review")
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT COUNT(*) FROM knowledge_governance_actions").fetchone()[0] == 0
        assert db.execute("SELECT COUNT(*) FROM knowledge_governance_state_events").fetchone()[0] == 0


def test_d2_unverifiable_cannot_write_and_review_cannot_grant_permission(tmp_path):
    path, sources, _, _, service, review, _ = _services(tmp_path)
    assert review.write_permitted is False
    with sqlite3.connect(path) as db:
        db.execute("DELETE FROM raw_documents WHERE document_id='run-2-reflection'")
    current = KnowledgeGovernanceService(path).review_conflict(sources)
    assert current.verdict == "unverifiable"
    with pytest.raises(GovernanceWriteError, match="stale_or_untrusted_review"):
        _prepare(service, review)
    with pytest.raises(ValueError):
        service.prepare_action(current, "block_governance_action", "do not write")


def test_d2_approval_binding_and_replay(tmp_path):
    path, _, _, _, service, review, _ = _services(tmp_path)
    plan = _prepare(service, review)
    credential = _approval(plan)
    with pytest.raises(GovernanceWriteError, match="approval_invalid"):
        service.commit_action(plan, replace(credential, signature="wrong"))
    with pytest.raises(GovernanceWriteError, match="approval_expired_or_invalid"):
        expired = _approval(plan, expires=int(time.time()) - 1)
        service.commit_action(plan, expired)
    with pytest.raises(GovernanceWriteError, match="approval_action_mismatch"):
        bad = replace(credential, action_digest="0" * 64)
        bad_fields = asdict(bad); bad_fields.pop("signature")
        bad = replace(bad, signature=hmac.new(_TEST_KEY, _json(bad_fields).encode(), hashlib.sha256).hexdigest())
        service.commit_action(plan, bad)
    first = service.commit_action(plan, credential)
    assert service.commit_action(plan, credential).action_status == "already_committed"
    changed_plan = replace(plan, reason="different reason")
    with pytest.raises(GovernanceWriteError, match="action_digest_mismatch"):
        service.commit_action(changed_plan, credential)
    with pytest.raises(GovernanceWriteError, match="approval_replay_or_action_identity_conflict"):
        service.commit_action(plan, _approval(plan, actor_id="reviewer-2"))
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT COUNT(*) FROM knowledge_governance_actions").fetchone()[0] == 1
    assert first.event_sequences


def test_d2_scopes_and_database_instance_binding(tmp_path):
    _, _, _, _, service, review, _ = _services(tmp_path)
    plan = _prepare(service, review)
    credential = _approval(plan)
    for bad in (replace(credential, database_instance_id="0" * 32),
                replace(credential, scopes=()),
                replace(credential, target_memory_versions=())):
        fields = asdict(bad); fields.pop("signature")
        signed = replace(bad, signature=hmac.new(_TEST_KEY, _json(fields).encode(), hashlib.sha256).hexdigest())
        with pytest.raises(GovernanceWriteError):
            service.commit_action(plan, signed)


def test_d2_deterministic_digest_excludes_timestamp_and_approval(tmp_path):
    _, _, _, _, service, review, _ = _services(tmp_path)
    first = _prepare(service, review)
    second = _prepare(service, review)
    assert first.action_digest == second.action_digest and first.action_id == second.action_id
    assert _approval(first, approval_id="a").action_digest == _approval(first, approval_id="b").action_digest


def test_d2_distinct_action_with_old_precondition_rejected(tmp_path):
    path, _, _, _, service, review, _ = _services(tmp_path)
    first = _prepare(service, review, reason="first")
    second = _prepare(service, review, reason="second")
    assert first.action_id != second.action_id
    service.commit_action(first, _approval(first, approval_id="approval-first"))
    with pytest.raises(GovernanceWriteError, match="state_precondition_failed"):
        service.commit_action(second, _approval(second, approval_id="approval-second"))
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT COUNT(*) FROM knowledge_governance_actions").fetchone()[0] == 1


def test_d2_upgrade_needs_review_to_conflict_flagged(tmp_path):
    path, sources, _, _, service, review, _ = _services(tmp_path, ("improved", "unchanged"))
    first = _prepare(service, review, "request_review")
    service.commit_action(first, _approval(first, approval_id="review-approval"))
    third, _ = _add_claim(path, 3, "regressed")
    expanded = KnowledgeGovernanceService(path).review_conflict((*sources, third))
    assert expanded.verdict == "conflict_detected"
    second = _prepare(service, expanded, "flag_conflict")
    result = service.commit_action(second, _approval(second, approval_id="conflict-approval"))
    assert len(result.event_sequences) == 3
    assert all(service.get_current_state(t.memory_id, t.memory_version) == "conflict_flagged"
               for t in second.targets)


def test_d2_memory_version_and_source_change_block(tmp_path):
    path, sources, _, _, service, review, _ = _services(tmp_path)
    plan = _prepare(service, review)
    with sqlite3.connect(path) as db:
        db.execute("INSERT INTO memory_versions SELECT memory_id,2,content_json,change_reason,evidence_json,created_at "
                   "FROM memory_versions WHERE memory_id=? AND version=1", (sources[0].memory_id,))
    with pytest.raises(GovernanceWriteError, match="historical_source_version"):
        service.commit_action(plan, _approval(plan))
    with sqlite3.connect(path) as db:
        db.execute("DELETE FROM memory_versions WHERE memory_id=? AND version=2", (sources[0].memory_id,))
        db.execute("DELETE FROM raw_documents WHERE document_id='run-2-reflection'")
    with pytest.raises(GovernanceWriteError, match="stale_or_untrusted_review"):
        service.commit_action(plan, _approval(plan))


def test_d2_rejects_separate_reflection_database(tmp_path):
    path, _, _, _, _, _, _ = _services(tmp_path)
    copy = tmp_path / "other.sqlite3"
    copy.write_bytes(path.read_bytes())
    governance = KnowledgeGovernanceService(path, reflections_database=copy)
    service = GovernanceWriteService(path, governance)
    with pytest.raises(GovernanceWriteError, match="multiple_authoritative_databases_unsupported"):
        service.initialize()


def test_d2_immutable_actions_events_meta(tmp_path):
    path, _, _, _, service, review, _ = _services(tmp_path)
    plan = _prepare(service, review)
    service.commit_action(plan, _approval(plan))
    with sqlite3.connect(path) as db:
        for sql in (
            "UPDATE knowledge_governance_actions SET reason='x'",
            "DELETE FROM knowledge_governance_actions",
            "UPDATE knowledge_governance_state_events SET new_state='needs_review'",
            "DELETE FROM knowledge_governance_state_events",
            "UPDATE knowledge_governance_meta SET database_instance_id='x'",
        ):
            with pytest.raises(sqlite3.IntegrityError):
                db.execute(sql)
        with pytest.raises(sqlite3.IntegrityError):
            db.execute("INSERT INTO knowledge_governance_state_events "
                       "(event_id,action_id,memory_id,memory_version,new_state,created_at,event_hash) "
                       "VALUES ('bad',?,?,1,'validated','now','hash')", (plan.action_id, plan.targets[0].memory_id))


def test_d2_injected_insert_failure_rolls_back_all_targets(tmp_path, monkeypatch):
    path, _, _, _, service, review, _ = _services(tmp_path)
    plan = _prepare(service, review)
    original = service._insert_event
    count = 0

    def fail_second(db, values):
        nonlocal count
        count += 1
        if count == 2:
            raise RuntimeError("injected failure")
        return original(db, values)

    monkeypatch.setattr(service, "_insert_event", fail_second)
    with pytest.raises(RuntimeError, match="injected failure"):
        service.commit_action(plan, _approval(plan))
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT COUNT(*) FROM knowledge_governance_actions").fetchone()[0] == 0
        assert db.execute("SELECT COUNT(*) FROM knowledge_governance_state_events").fetchone()[0] == 0


@pytest.mark.parametrize("journal", ["wal", "delete"])
def test_d2_thread_race_and_journal_modes(tmp_path, journal):
    path, _, _, _, service, review, _ = _services(tmp_path, journal=journal)
    plan = _prepare(service, review)
    credential = _approval(plan)
    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = list(pool.map(lambda _: service.commit_action(plan, credential).action_status, range(2)))
    assert sorted(outcomes) == ["already_committed", "committed"]
    with sqlite3.connect(path) as db:
        assert db.execute("PRAGMA journal_mode").fetchone()[0] == journal
        assert db.execute("SELECT COUNT(*) FROM knowledge_governance_state_events").fetchone()[0] == 2


def test_d2_process_race_single_approval(tmp_path):
    path, _, _, _, service, review, _ = _services(tmp_path, journal="wal")
    plan = _prepare(service, review)
    credential = _approval(plan)
    context = multiprocessing.get_context("spawn")
    queue = context.Queue()
    processes = [context.Process(target=_worker, args=(path, plan, credential, queue)) for _ in range(2)]
    for process in processes:
        process.start()
    for process in processes:
        process.join(45)
        assert process.exitcode == 0
    assert sorted(queue.get(timeout=3) for _ in processes) == ["already_committed", "committed"]


def test_d2_exclusive_lock_wait_is_bounded(tmp_path):
    path, _, _, _, service, review, _ = _services(tmp_path, journal="delete")
    plan = _prepare(service, review)
    with sqlite3.connect(path) as blocker:
        blocker.execute("BEGIN EXCLUSIVE")
        start = time.monotonic()
        with pytest.raises(GovernanceWriteError) as error:
            service.commit_action(plan, _approval(plan))
        assert error.value.code in {"database_busy", "stale_or_untrusted_review"}
        assert time.monotonic() - start < 15
        blocker.rollback()


def test_d2_read_interfaces_do_not_create_missing_database(tmp_path):
    missing = tmp_path / "absent.sqlite3"
    service = GovernanceWriteService(missing)
    with pytest.raises(GovernanceWriteError):
        service.get_action("governance_action_" + "0" * 64)
    assert not missing.exists()


def test_d2_5a_interface_still_operates_after_ledger_write(tmp_path):
    path, sources, _, _, service, review, _ = _services(tmp_path)
    plan = _prepare(service, review)
    service.commit_action(plan, _approval(plan))
    assert KnowledgeGovernanceService(path).review_conflict(sources) == review
    assert KnowledgeVerifier(path) is not None


@pytest.mark.parametrize("field", [
    "signature", "issuer", "actor_id", "action_digest", "database_instance_id",
    "scopes", "target_memory_versions", "issued_at", "expires_at", "key_id",
])
def test_d2_approval_claim_fails_closed(tmp_path, field):
    path, _, _, _, service, review, _ = _services(tmp_path)
    plan = _prepare(service, review)
    credential = _approval(plan)
    bad_value = {
        "signature": "wrong", "issuer": "untrusted-issuer", "actor_id": "unauthorized",
        "action_digest": "0" * 64, "database_instance_id": "0" * 32,
        "scopes": (), "target_memory_versions": (),
        "issued_at": int(time.time()) + 100, "expires_at": int(time.time()) - 1,
        "key_id": "wrong-key",
    }[field]
    bad = replace(credential, **{field: bad_value})
    if field != "signature":
        values = asdict(bad); values.pop("signature")
        bad = replace(bad, signature=hmac.new(_TEST_KEY, _json(values).encode(), hashlib.sha256).hexdigest())
    with pytest.raises(GovernanceWriteError):
        service.commit_action(plan, bad)
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT COUNT(*) FROM knowledge_governance_actions").fetchone()[0] == 0


@pytest.mark.parametrize("field,value", [
    ("action_id", "governance_action_" + "0" * 64),
    ("action_digest", "0" * 64),
    ("database_instance_id", "0" * 32),
    ("review_id", "governance_" + "0" * 64),
    ("assessment_id", "assessment_" + "0" * 64),
    ("decision", "request_review"),
    ("expected_current_states", ("needs_review", "needs_review")),
    ("reason", "substituted justification"),
])
def test_d2_tampered_action_plan_rejected(tmp_path, field, value):
    path, _, _, _, service, review, _ = _services(tmp_path)
    plan = _prepare(service, review)
    try:
        altered = replace(plan, **{field: value})
    except ValueError:
        pass
    else:
        with pytest.raises((ValueError, GovernanceWriteError)):
            service.commit_action(altered, _approval(plan))
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT COUNT(*) FROM knowledge_governance_actions").fetchone()[0] == 0


@pytest.mark.parametrize("case", [
    "flag_on_consistent", "review_on_conflict", "scope_on_conflict",
    "consistency_on_mixed", "second_flag", "second_review",
])
def test_d2_decision_and_state_transition_matrix(tmp_path, case):
    effects = (("improved", "improved") if case == "flag_on_consistent" else
               ("improved", "unchanged") if case in {"consistency_on_mixed", "second_review"}
               else ("improved", "regressed"))
    path, _, _, _, service, review, _ = _services(tmp_path, effects)
    wrong = {
        "flag_on_consistent": "flag_conflict", "review_on_conflict": "request_review",
        "scope_on_conflict": "record_scope_separation", "consistency_on_mixed": "record_consistency",
    }
    if case in wrong:
        with pytest.raises(GovernanceWriteError, match="decision_verdict_mismatch"):
            _prepare(service, review, wrong[case])
    else:
        decision = "flag_conflict" if case == "second_flag" else "request_review"
        first = _prepare(service, review, decision, "first")
        service.commit_action(first, _approval(first, approval_id="first-approval"))
        second = _prepare(service, review, decision, "second")
        with pytest.raises(GovernanceWriteError, match="state_transition_forbidden"):
            service.commit_action(second, _approval(second, approval_id="second-approval"))
        with sqlite3.connect(path) as db:
            assert db.execute("SELECT COUNT(*) FROM knowledge_governance_actions").fetchone()[0] == 1


@pytest.mark.parametrize("case", [
    "invalid_state", "missing_memory_fk", "duplicate_event", "invalid_action_json",
    "update_action", "delete_meta",
])
def test_d2_sqlite_ledger_constraints(tmp_path, case):
    path, _, _, _, service, review, _ = _services(tmp_path)
    plan = _prepare(service, review)
    service.commit_action(plan, _approval(plan))
    with sqlite3.connect(path) as db:
        db.execute("PRAGMA foreign_keys=ON")
        if case in {"invalid_state", "missing_memory_fk", "duplicate_event"}:
            first_event = db.execute("SELECT event_id FROM knowledge_governance_state_events LIMIT 1").fetchone()[0]
            event_id = first_event if case == "duplicate_event" else "new-event-" + case
            memory_id = "missing-memory" if case == "missing_memory_fk" else plan.targets[0].memory_id
            state = "validated" if case == "invalid_state" else "needs_review"
            statement = ("INSERT INTO knowledge_governance_state_events "
                         "(event_id,action_id,memory_id,memory_version,previous_state,new_state,created_at,event_hash) "
                         "VALUES (?,?,?,1,NULL,?,'now','hash')")
            arguments = (event_id, plan.action_id, memory_id, state)
        elif case == "invalid_action_json":
            cursor = db.execute("SELECT * FROM knowledge_governance_actions LIMIT 1")
            columns = [item[0] for item in cursor.description]
            values = dict(zip(columns, cursor.fetchone()))
            values.update(action_id="different-action", action_digest="different-digest",
                          approval_id="different-approval", reason_codes_json="not-json")
            statement = ("INSERT INTO knowledge_governance_actions (" + ",".join(columns)
                         + ") VALUES (" + ",".join("?" for _ in columns) + ")")
            arguments = tuple(values[name] for name in columns)
        elif case == "update_action":
            statement, arguments = "UPDATE knowledge_governance_actions SET reason='forged'", ()
        else:
            statement, arguments = "DELETE FROM knowledge_governance_meta", ()
        with pytest.raises(sqlite3.IntegrityError):
            db.execute(statement, arguments)


@pytest.mark.parametrize("case", [
    "invalid_action_id", "invalid_memory_id", "invalid_memory_version",
    "invalid_history_limit", "invalid_history_memory",
])
def test_d2_query_argument_validation(tmp_path, case):
    _, _, _, _, service, _, _ = _services(tmp_path)
    with pytest.raises(ValueError):
        if case == "invalid_action_id":
            service.get_action("../bad")
        elif case == "invalid_memory_id":
            service.get_current_state("", 1)
        elif case == "invalid_memory_version":
            service.get_current_state("m-1", 0)
        elif case == "invalid_history_limit":
            service.list_actions(limit=101)
        else:
            service.list_actions(memory_id="")


@pytest.mark.parametrize("table,trigger,statement", [
    ("action", "governance_actions_immutable_update",
     "UPDATE knowledge_governance_actions SET reason='modified outside service'"),
    ("event", "governance_events_immutable_update",
     "UPDATE knowledge_governance_state_events SET new_state='needs_review'"),
])
def test_d2_external_history_corruption_is_detected(tmp_path, table, trigger, statement):
    path, _, _, _, service, review, _ = _services(tmp_path)
    plan = _prepare(service, review)
    service.commit_action(plan, _approval(plan))
    # Simulates a database-file administrator bypassing the application trigger.
    # SHA-256 detects the mismatch but is not an authenticated signature.
    with sqlite3.connect(path) as db:
        db.execute("DROP TRIGGER " + trigger)
        db.execute(statement)
    with pytest.raises(GovernanceWriteError, match="governance_history_corrupt"):
        service.get_action(plan.action_id)


def test_d2_schema_initialization_failure_rolls_back(tmp_path, monkeypatch):
    import rade_memory.knowledge_governance_write as writer

    path, _, _, _, _, _, _ = _services(tmp_path)
    with sqlite3.connect(path) as db:
        for name in ("knowledge_governance_state_events", "knowledge_governance_actions",
                     "knowledge_governance_meta"):
            db.execute("DROP TABLE " + name)
    monkeypatch.setattr(writer, "_SCHEMA", writer._SCHEMA[:1] + ("INVALID SQL",))
    with pytest.raises(sqlite3.OperationalError):
        GovernanceWriteService(path).initialize()
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT name FROM sqlite_master WHERE name='knowledge_governance_meta'").fetchone() is None


@pytest.mark.parametrize("journal", ["wal", "delete"])
def test_d2_different_actions_race_same_targets(tmp_path, journal):
    path, _, _, _, service, review, _ = _services(tmp_path, journal=journal)
    first = _prepare(service, review, reason="reason one")
    second = _prepare(service, review, reason="reason two")
    inputs = ((first, _approval(first, approval_id="approval-one")),
              (second, _approval(second, approval_id="approval-two")))

    def attempt(item):
        try:
            return service.commit_action(*item).action_status
        except GovernanceWriteError as error:
            return error.code

    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = list(pool.map(attempt, inputs))
    assert sorted(outcomes) == ["committed", "state_precondition_failed"]
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT COUNT(*) FROM knowledge_governance_actions").fetchone()[0] == 1
        assert db.execute("SELECT COUNT(*) FROM knowledge_governance_state_events").fetchone()[0] == 2


# Phase 5D.2.1: every state-dependent path must validate complete event history.
def _tamper_ledger(path, sql, *, table="knowledge_governance_state_events", foreign_keys=False):
    trigger = ("governance_events_immutable_update" if table.endswith("events")
               else "governance_actions_immutable_update")
    with sqlite3.connect(path) as db:
        if not foreign_keys:
            db.execute("PRAGMA foreign_keys=OFF")
        db.execute("DROP TRIGGER " + trigger)
        db.execute("PRAGMA ignore_check_constraints=ON")
        db.execute(sql)


@pytest.mark.parametrize("decision,effects,state", [
    ("flag_conflict", ("improved", "regressed"), "conflict_flagged"),
    ("request_review", ("improved", "unchanged"), "needs_review"),
    ("record_consistency", ("improved", "improved"), None),
])
def test_d21_verified_state_and_zero_event_actions(tmp_path, decision, effects, state):
    path, _, _, _, service, review, _ = _services(tmp_path, effects)
    plan = _prepare(service, review, decision)
    assert service.get_current_state(plan.targets[0].memory_id, 1) is None
    result = service.commit_action(plan, _approval(plan))
    assert result.integrity_version == 2
    assert len(result.event_sequences) == (len(plan.targets) if state else 0)
    assert service.get_current_state(plan.targets[0].memory_id, 1) == state
    assert service.get_action(plan.action_id).integrity_version == 2
    assert service.list_actions(memory_id=plan.targets[0].memory_id)[0].integrity_version == 2


@pytest.mark.parametrize("column,value", [
    ("event_seq", "event_seq+100"),
    ("event_seq", "0"),
    ("event_id", "'forged-event'"),
    ("event_hash", "'forged-hash'"),
    ("previous_state", "'needs_review'"),
    ("new_state", "'needs_review'"),
    ("memory_id", "'different-memory'"),
    ("memory_version", "2"),
    ("action_id", "'missing-action'"),
    ("created_at", "'changed-time'"),
])
def test_d21_event_tampering_rejected_by_all_reads(tmp_path, column, value):
    path, _, _, _, service, review, _ = _services(tmp_path)
    plan = _prepare(service, review)
    service.commit_action(plan, _approval(plan))
    sql = f"UPDATE knowledge_governance_state_events SET {column}={value} WHERE event_seq=(SELECT MIN(event_seq) FROM knowledge_governance_state_events)"
    _tamper_ledger(path, sql)
    target = plan.targets[0]
    for call in (lambda: service.get_action(plan.action_id),
                 lambda: service.get_current_state(target.memory_id, target.memory_version),
                 lambda: service.list_actions(memory_id=target.memory_id)):
        with pytest.raises(GovernanceWriteError, match="governance_history_corrupt"):
            call()
    with pytest.raises(GovernanceWriteError, match="governance_history_corrupt"):
        _prepare(service, review, reason="new plan after corruption")


@pytest.mark.parametrize("corruption", [
    "delete_event", "extra_event", "replace_target", "aggregate_hash", "action_digest",
    "version_marker", "swap_sequence",
])
def test_d21_action_event_set_corruption_rejected(tmp_path, corruption):
    path, _, _, _, service, review, _ = _services(tmp_path)
    plan = _prepare(service, review)
    service.commit_action(plan, _approval(plan))
    with sqlite3.connect(path) as db:
        if corruption == "delete_event":
            db.execute("DROP TRIGGER governance_events_immutable_delete")
            db.execute("DELETE FROM knowledge_governance_state_events WHERE event_seq=(SELECT MIN(event_seq) FROM knowledge_governance_state_events)")
        elif corruption == "extra_event":
            db.execute("PRAGMA foreign_keys=OFF")
            db.execute("INSERT INTO knowledge_governance_state_events "
                       "(event_id,action_id,memory_id,memory_version,previous_state,new_state,created_at,event_hash,integrity_version) "
                       "VALUES ('extra-event',?,'extra-memory',1,NULL,'conflict_flagged','now','hash',2)",
                       (plan.action_id,))
        elif corruption == "replace_target":
            db.execute("DROP TRIGGER governance_events_immutable_update")
            db.execute("UPDATE knowledge_governance_state_events SET memory_id='other-memory' "
                       "WHERE event_seq=(SELECT MIN(event_seq) FROM knowledge_governance_state_events)")
        elif corruption == "aggregate_hash":
            db.execute("DROP TRIGGER governance_actions_immutable_update")
            db.execute("UPDATE knowledge_governance_actions SET event_hash='changed'")
        elif corruption == "action_digest":
            db.execute("DROP TRIGGER governance_actions_immutable_update")
            db.execute("UPDATE knowledge_governance_actions SET reason='changed'")
        elif corruption == "version_marker":
            db.execute("DROP TRIGGER governance_actions_immutable_update")
            db.execute("PRAGMA ignore_check_constraints=ON")
            db.execute("UPDATE knowledge_governance_actions SET integrity_version=3")
        else:
            db.execute("DROP TRIGGER governance_events_immutable_update")
            db.execute("UPDATE knowledge_governance_state_events SET event_seq=event_seq+100 "
                       "WHERE event_seq=(SELECT MIN(event_seq) FROM knowledge_governance_state_events)")
    error_code = ("governance_integrity_version_unsupported" if corruption == "version_marker"
                  else "governance_history_corrupt")
    with pytest.raises(GovernanceWriteError, match=error_code):
        service.get_current_state(plan.targets[0].memory_id, 1)
    with pytest.raises(GovernanceWriteError, match=error_code):
        service.list_actions()


def test_d21_write_path_rejects_corrupt_prior_history(tmp_path):
    path, _, _, _, service, review, _ = _services(tmp_path)
    first = _prepare(service, review)
    service.commit_action(first, _approval(first))
    _tamper_ledger(path, "UPDATE knowledge_governance_state_events SET event_seq=event_seq+50")
    with pytest.raises(GovernanceWriteError, match="governance_history_corrupt"):
        service.commit_action(first, _approval(first))


def _legacy_v1_database(tmp_path, *, with_events=True):
    """Build the exact v1 hashing/layout shape for portable migration tests."""
    from rade_memory.knowledge_governance_write import _digest

    effects = ("improved", "regressed") if with_events else ("improved", "improved")
    path, sources, _ = _dataset(tmp_path, effects)
    review = KnowledgeGovernanceService(path).review_conflict(sources)
    targets = tuple(sorted((dict(memory_id=c.memory_id, memory_version=c.memory_version,
                                 reflection_id=c.reflection_id, source_fingerprint=c.source_fingerprint)
                            for c in review.compared_claims), key=lambda x: x["memory_id"]))
    expected = [None] * len(targets)
    decision = "flag_conflict" if with_events else "record_consistency"
    instance = "a" * 32
    reason = "legacy v1 record"
    payload = dict(database_instance_id=instance, review_id=review.review_id,
                   assessment_id=review.assessment_id, policy_version=review.policy_version,
                   decision=decision, targets=targets, expected_current_states=expected,
                   source_fingerprints=review.source_fingerprints,
                   reason_codes=review.reason_codes, reason=reason)
    digest = _digest(payload)
    action_id = "governance_action_" + digest
    created = "2026-01-01T00:00:00+00:00"
    events = []
    if with_events:
        for target in targets:
            event_hash = _digest((action_id, target["memory_id"], target["memory_version"],
                                  None, "conflict_flagged", created))
            events.append(("governance_event_" + event_hash, action_id, target["memory_id"],
                           target["memory_version"], None, "conflict_flagged", created, event_hash))
    aggregate = _digest([item[-1] for item in events])
    with sqlite3.connect(path) as db:
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("CREATE TABLE knowledge_governance_meta(id INTEGER PRIMARY KEY CHECK(id=1),schema_version INTEGER NOT NULL CHECK(schema_version=1),database_instance_id TEXT NOT NULL UNIQUE CHECK(length(database_instance_id)=32))")
        db.execute("CREATE TABLE knowledge_governance_actions(action_id TEXT PRIMARY KEY,action_digest TEXT NOT NULL UNIQUE,database_instance_id TEXT NOT NULL,review_id TEXT NOT NULL,assessment_id TEXT NOT NULL,policy_version TEXT NOT NULL,decision TEXT NOT NULL,approval_id TEXT NOT NULL UNIQUE,actor_id TEXT NOT NULL,issuer TEXT NOT NULL,reason TEXT NOT NULL,reason_codes_json TEXT NOT NULL,source_fingerprints_json TEXT NOT NULL,targets_json TEXT NOT NULL,expected_states_json TEXT NOT NULL,committed_at TEXT NOT NULL,event_hash TEXT NOT NULL)")
        db.execute("CREATE TABLE knowledge_governance_state_events(event_seq INTEGER PRIMARY KEY AUTOINCREMENT,event_id TEXT NOT NULL UNIQUE,action_id TEXT NOT NULL REFERENCES knowledge_governance_actions(action_id),memory_id TEXT NOT NULL,memory_version INTEGER NOT NULL,previous_state TEXT,new_state TEXT NOT NULL,created_at TEXT NOT NULL,event_hash TEXT NOT NULL,UNIQUE(action_id,memory_id,memory_version),FOREIGN KEY(memory_id,memory_version) REFERENCES memory_versions(memory_id,version))")
        for table, label in (("knowledge_governance_actions", "actions"),
                             ("knowledge_governance_state_events", "events"),
                             ("knowledge_governance_meta", "meta")):
            for action in ("update", "delete"):
                db.execute(f"CREATE TRIGGER governance_{label}_immutable_{action} BEFORE {action.upper()} ON {table} BEGIN SELECT RAISE(ABORT,'immutable'); END")
        db.execute("INSERT INTO knowledge_governance_meta VALUES (1,1,?)", (instance,))
        db.execute("INSERT INTO knowledge_governance_actions VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                   (action_id, digest, instance, review.review_id, review.assessment_id,
                    review.policy_version, decision, "legacy-approval", "legacy-actor", "legacy-issuer",
                    reason, _json(review.reason_codes), _json(review.source_fingerprints),
                    _json(targets), _json(expected), created, aggregate))
        for event in events:
            db.execute("INSERT INTO knowledge_governance_state_events "
                       "(event_id,action_id,memory_id,memory_version,previous_state,new_state,created_at,event_hash) "
                       "VALUES (?,?,?,?,?,?,?,?)", event)
    return path, action_id, targets[0]["memory_id"], tuple(item[-1] for item in events)


@pytest.mark.parametrize("with_events", [True, False])
def test_d21_v1_migration_preserves_hashes_and_marks_version(tmp_path, with_events):
    path, action_id, memory_id, hashes = _legacy_v1_database(tmp_path, with_events=with_events)
    service = GovernanceWriteService(path)
    identity = service.initialize()
    assert identity == "a" * 32 and service.initialize() == identity
    history = service.get_action(action_id)
    assert history.integrity_version == 1
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT schema_version FROM knowledge_governance_meta").fetchone()[0] == 2
        assert tuple(item[0] for item in db.execute("SELECT event_hash FROM knowledge_governance_state_events ORDER BY event_seq")) == hashes
    if with_events:
        with pytest.raises(GovernanceWriteError, match="legacy_event_sequence_unbound"):
            service.get_current_state(memory_id, 1)
    else:
        assert service.get_current_state(memory_id, 1) is None


def test_d21_migration_failure_rolls_back_without_rewriting_legacy(tmp_path, monkeypatch):
    import rade_memory.knowledge_governance_write as writer

    path, action_id, _, hashes = _legacy_v1_database(tmp_path)
    monkeypatch.setattr(writer, "_SCHEMA", ("INVALID DDL",) + writer._SCHEMA[1:])
    with pytest.raises(sqlite3.OperationalError):
        GovernanceWriteService(path).initialize()
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT schema_version FROM knowledge_governance_meta").fetchone()[0] == 1
        assert "integrity_version" not in {item[1] for item in db.execute("PRAGMA table_info(knowledge_governance_actions)")}
        assert tuple(item[0] for item in db.execute("SELECT event_hash FROM knowledge_governance_state_events ORDER BY event_seq")) == hashes


def test_d21_corrupt_legacy_refuses_migration(tmp_path):
    path, _, _, _ = _legacy_v1_database(tmp_path)
    with sqlite3.connect(path) as db:
        db.execute("DROP TRIGGER governance_actions_immutable_update")
        db.execute("UPDATE knowledge_governance_actions SET reason='forged'")
        db.execute("CREATE TRIGGER governance_actions_immutable_update BEFORE UPDATE ON knowledge_governance_actions BEGIN SELECT RAISE(ABORT,'immutable'); END")
    with pytest.raises(GovernanceWriteError):
        GovernanceWriteService(path).initialize()
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT schema_version FROM knowledge_governance_meta").fetchone()[0] == 1


@pytest.mark.parametrize("field,value", [
    ("reason", "'forged'"),
    ("targets_json", "'[]'"),
    ("expected_states_json", "'[]'"),
    ("source_fingerprints_json", "'[]'"),
    ("reason_codes_json", "'[]'"),
    ("assessment_id", "'forged-assessment'"),
    ("policy_version", "'forged-policy'"),
    ("decision", "'record_consistency'"),
])
def test_d21_action_identity_tamper_fails_all_reads(tmp_path, field, value):
    path, _, _, _, service, review, _ = _services(tmp_path)
    plan = _prepare(service, review)
    service.commit_action(plan, _approval(plan))
    _tamper_ledger(path, f"UPDATE knowledge_governance_actions SET {field}={value}",
                   table="knowledge_governance_actions")
    for call in (lambda: service.get_action(plan.action_id),
                 lambda: service.get_current_state(plan.targets[0].memory_id, 1),
                 lambda: service.list_actions(memory_id=plan.targets[0].memory_id)):
        with pytest.raises(GovernanceWriteError, match="governance_history_corrupt"):
            call()


@pytest.mark.parametrize("damage", ["missing_action", "orphan_event", "zero_event_target_hidden"])
def test_d21_global_scan_detects_discoverability_failures(tmp_path, damage):
    effects = ("improved", "improved") if damage == "zero_event_target_hidden" else ("improved", "regressed")
    decision = "record_consistency" if damage == "zero_event_target_hidden" else "flag_conflict"
    path, _, _, _, service, review, _ = _services(tmp_path, effects)
    plan = _prepare(service, review, decision)
    service.commit_action(plan, _approval(plan))
    with sqlite3.connect(path) as db:
        db.execute("PRAGMA foreign_keys=OFF")
        if damage == "missing_action":
            db.execute("DROP TRIGGER governance_actions_immutable_delete")
            db.execute("DELETE FROM knowledge_governance_actions")
        elif damage == "orphan_event":
            db.execute("INSERT INTO knowledge_governance_state_events "
                       "(event_id,action_id,memory_id,memory_version,previous_state,new_state,created_at,event_hash,integrity_version) "
                       "VALUES ('orphan','absent','other',1,NULL,'needs_review','now','hash',2)")
        else:
            db.execute("DROP TRIGGER governance_actions_immutable_update")
            db.execute("UPDATE knowledge_governance_actions SET targets_json='[]'")
    for call in (lambda: service.get_current_state(plan.targets[0].memory_id, 1),
                 lambda: service.list_actions(memory_id=plan.targets[0].memory_id)):
        with pytest.raises(GovernanceWriteError, match="governance_history_corrupt"):
            call()


def test_d21_legacy_sequence_tamper_cannot_be_upgraded_to_v2(tmp_path):
    path, action_id, memory_id, hashes = _legacy_v1_database(tmp_path)
    with sqlite3.connect(path) as db:
        db.execute("DROP TRIGGER governance_events_immutable_update")
        db.execute("UPDATE knowledge_governance_state_events SET event_seq=event_seq+50 "
                   "WHERE event_seq=(SELECT MAX(event_seq) FROM knowledge_governance_state_events)")
        db.execute("CREATE TRIGGER governance_events_immutable_update BEFORE UPDATE ON knowledge_governance_state_events BEGIN SELECT RAISE(ABORT,'immutable'); END")
    service = GovernanceWriteService(path)
    service.initialize()
    assert service.get_action(action_id).integrity_version == 1
    with pytest.raises(GovernanceWriteError, match="legacy_event_sequence_unbound"):
        service.get_current_state(memory_id, 1)
    with sqlite3.connect(path) as db:
        assert tuple(item[0] for item in db.execute("SELECT event_hash FROM knowledge_governance_state_events ORDER BY event_seq")) == hashes


def test_d21_new_hash_binds_version_and_sequence(tmp_path):
    from rade_memory.knowledge_governance_write import _digest

    path, _, _, _, service, review, _ = _services(tmp_path)
    plan = _prepare(service, review)
    service.commit_action(plan, _approval(plan))
    with sqlite3.connect(path) as db:
        row = db.execute("SELECT event_seq,event_id,action_id,memory_id,memory_version,previous_state,new_state,created_at,event_hash,integrity_version FROM knowledge_governance_state_events ORDER BY event_seq LIMIT 1").fetchone()
    version, seq, event_id, action_id, mid, mv, previous, state, created, event_hash = (
        row[9], row[0], row[1], row[2], row[3], row[4], row[5], row[6], row[7], row[8])
    assert version == 2 and seq > 0
    assert event_hash == _digest((version, seq, action_id, mid, mv, previous, state, created))
    assert event_id == "governance_event_" + event_hash
    assert event_hash != _digest((version, seq + 1, action_id, mid, mv, previous, state, created))


def test_d21_legacy_state_blocks_new_action_preparation(tmp_path):
    path, _, _, _ = _legacy_v1_database(tmp_path)
    service = GovernanceWriteService(path)
    service.initialize()
    with sqlite3.connect(path) as db:
        source = db.execute("SELECT memory_id,version FROM memory_versions ORDER BY memory_id").fetchall()
    from rade_memory import KnowledgeClaimSource
    review = KnowledgeGovernanceService(path).review_conflict(tuple(KnowledgeClaimSource(*row) for row in source))
    with pytest.raises(GovernanceWriteError, match="legacy_event_sequence_unbound"):
        service.prepare_action(review, "flag_conflict", "not allowed on legacy state")


def test_d21_global_sequence_gap_is_accepted_for_new_events(tmp_path):
    path, sources, _, _, service, review, _ = _services(tmp_path, ("improved", "unchanged"))
    first = _prepare(service, review, "request_review")
    service.commit_action(first, _approval(first, approval_id="gap-first"))
    with sqlite3.connect(path) as db:
        db.execute("UPDATE sqlite_sequence SET seq=seq+10 WHERE name='knowledge_governance_state_events'")
    third, _ = _add_claim(path, 3, "regressed")
    later = KnowledgeGovernanceService(path).review_conflict((*sources, third))
    second = _prepare(service, later, "flag_conflict", "new evidence after gap")
    result = service.commit_action(second, _approval(second, approval_id="gap-second"))
    assert min(result.event_sequences) > max(service.get_action(first.action_id).event_sequences) + 1
    assert service.get_current_state(second.targets[0].memory_id, 1) == "conflict_flagged"


def test_d21_legacy_zero_event_can_coexist_with_new_v2_action(tmp_path):
    path, old_action, _, _ = _legacy_v1_database(tmp_path, with_events=False)
    service = GovernanceWriteService(path)
    service.initialize()
    with sqlite3.connect(path) as db:
        sources = db.execute("SELECT memory_id,version FROM memory_versions ORDER BY memory_id").fetchall()
    from rade_memory import KnowledgeClaimSource
    review = KnowledgeGovernanceService(path).review_conflict(tuple(KnowledgeClaimSource(*row) for row in sources))
    trusted = GovernanceWriteService._from_trusted_application(path, TestApprovalVerifier())
    plan = trusted.prepare_action(review, "record_consistency", "new decision after migration")
    result = trusted.commit_action(plan, _approval(plan, approval_id="new-v2-approval"))
    assert result.integrity_version == 2 and result.event_sequences == ()
    assert service.get_action(old_action).integrity_version == 1
    assert service.get_current_state(plan.targets[0].memory_id, 1) is None


def test_d21_list_limit_does_not_hide_corrupt_older_action(tmp_path):
    path, _, _, _, service, review, _ = _services(tmp_path, ("improved", "improved"))
    old = _prepare(service, review, "record_consistency", "old reason")
    service.commit_action(old, _approval(old, approval_id="old-approval"))
    new = _prepare(service, review, "record_consistency", "new reason")
    service.commit_action(new, _approval(new, approval_id="new-approval"))
    _tamper_ledger(path, "UPDATE knowledge_governance_actions SET reason='forged' "
                   "WHERE action_id='" + old.action_id + "'", table="knowledge_governance_actions")
    with pytest.raises(GovernanceWriteError, match="governance_history_corrupt"):
        service.list_actions(limit=1)


@pytest.mark.parametrize("journal", ["wal", "delete"])
def test_d21_two_processes_allocate_distinct_event_sequences(tmp_path, journal):
    path, sources, _, _, service, first_review, _ = _services(tmp_path, journal=journal)
    third, _ = _add_claim(path, 3, "improved")
    fourth, _ = _add_claim(path, 4, "regressed")
    second_review = KnowledgeGovernanceService(path).review_conflict((third, fourth))
    first = _prepare(service, first_review, reason="first independent group")
    second = _prepare(service, second_review, reason="second independent group")
    assert set((t.memory_id, t.memory_version) for t in first.targets).isdisjoint(
        (t.memory_id, t.memory_version) for t in second.targets)
    before = _authority_tables(path)
    context = multiprocessing.get_context("spawn")
    queue = context.Queue()
    processes = [
        context.Process(target=_worker, args=(path, plan,
                        _approval(plan, approval_id=f"parallel-{index}"), queue))
        for index, plan in enumerate((first, second), start=1)
    ]
    for process in processes:
        process.start()
    for process in processes:
        process.join(45)
        assert process.exitcode == 0
    assert [queue.get(timeout=3) for _ in processes] == ["committed", "committed"]
    sequences = service.get_action(first.action_id).event_sequences + service.get_action(second.action_id).event_sequences
    assert len(sequences) == 4 and len(set(sequences)) == 4
    assert all(service.get_current_state(item.memory_id, item.memory_version) == "conflict_flagged"
               for item in (*sources, third, fourth))
    assert before == _authority_tables(path)


@pytest.mark.parametrize("field", [
    "targets_json", "expected_states_json", "source_fingerprints_json", "reason_codes_json",
])
def test_d21_noncanonical_json_mutation_is_corruption(tmp_path, field):
    path, _, _, _, service, review, _ = _services(tmp_path)
    plan = _prepare(service, review)
    service.commit_action(plan, _approval(plan))
    _tamper_ledger(path, f"UPDATE knowledge_governance_actions SET {field}={field}||' '",
                   table="knowledge_governance_actions")
    with pytest.raises(GovernanceWriteError, match="governance_history_corrupt"):
        service.get_current_state(plan.targets[0].memory_id, 1)


# Phase 5D.2.2: a successful digest must not replace ledger-wide or business checks.
def _d22_insert_coherent_action(path, plan, *, decision, expected, instance_id=None,
                                reason="forged coherent history"):
    from rade_memory.knowledge_governance_write import _digest, _plan_payload

    payload = _plan_payload(plan)
    payload.update(decision=decision, expected_current_states=tuple(expected), reason=reason)
    if instance_id is not None:
        payload["database_instance_id"] = instance_id
    digest = _digest(payload)
    action_id = "governance_action_" + digest
    created = "2026-11-28T00:00:00+00:00"
    state = ("needs_review" if decision == "request_review" else
             "conflict_flagged" if decision == "flag_conflict" else None)
    events = []
    with sqlite3.connect(path) as db:
        db.execute("PRAGMA foreign_keys=ON")
        last = db.execute("SELECT COALESCE(MAX(event_seq),0) FROM knowledge_governance_state_events").fetchone()[0]
        if state is not None:
            for index, (target, previous) in enumerate(zip(plan.targets, expected), start=1):
                seq = last + index
                body = (2, seq, action_id, target.memory_id, target.memory_version,
                        previous, state, created)
                event_hash = _digest(body)
                events.append((seq, "governance_event_" + event_hash, action_id,
                               target.memory_id, target.memory_version, previous, state,
                               created, event_hash, 2))
        aggregate = _digest([{"event_seq": event[0], "event_id": event[1],
                              "event_hash": event[8]} for event in events])
        db.execute("INSERT INTO knowledge_governance_actions VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                   (action_id, digest, payload["database_instance_id"], plan.review_id,
                    plan.assessment_id, plan.policy_version, decision,
                    "forged-approval-" + digest[:12], "test-actor", "test-issuer", reason,
                    _json(plan.review.reason_codes), _json(plan.review.source_fingerprints),
                    _json([asdict(target) for target in plan.targets]), _json(tuple(expected)),
                    created, aggregate, 2))
        for event in events:
            db.execute("INSERT INTO knowledge_governance_state_events "
                       "(event_seq,event_id,action_id,memory_id,memory_version,previous_state,new_state,created_at,event_hash,integrity_version) "
                       "VALUES (?,?,?,?,?,?,?,?,?,?)", event)
    return action_id


@pytest.mark.parametrize("damage", ["other_action", "zero_event", "orphan", "missing_event"])
def test_d22_get_action_checks_entire_ledger(tmp_path, damage):
    effects = ("improved", "improved") if damage == "zero_event" else ("improved", "regressed")
    decision = "record_consistency" if damage == "zero_event" else "flag_conflict"
    path, _, _, _, service, review, _ = _services(tmp_path, effects)
    healthy = _prepare(service, review, decision, "healthy action")
    service.commit_action(healthy, _approval(healthy, approval_id="healthy-approval"))
    damaged = _prepare(service, review, decision, "damaged action")
    service.commit_action(damaged, _approval(damaged, approval_id="damaged-approval")) if decision == "record_consistency" else None
    with sqlite3.connect(path) as db:
        db.execute("PRAGMA foreign_keys=OFF")
        if damage in {"other_action", "zero_event"}:
            if damage == "other_action":
                # A second independent record without a state event.
                other = _d22_insert_coherent_action(path, healthy, decision="record_consistency",
                                                    expected=(None,) * len(healthy.targets))
                damaged_id = other
            else:
                damaged_id = damaged.action_id
            db.execute("DROP TRIGGER governance_actions_immutable_update")
            db.execute("UPDATE knowledge_governance_actions SET reason='corrupt' WHERE action_id=?",
                       (damaged_id,))
        elif damage == "orphan":
            db.execute("INSERT INTO knowledge_governance_state_events "
                       "(event_id,action_id,memory_id,memory_version,previous_state,new_state,created_at,event_hash,integrity_version) "
                       "VALUES ('orphan','missing-action','missing-memory',1,NULL,'needs_review','now','hash',2)")
        else:
            db.execute("DROP TRIGGER governance_events_immutable_delete")
            db.execute("DELETE FROM knowledge_governance_state_events WHERE event_seq=(SELECT MIN(event_seq) FROM knowledge_governance_state_events)")
    with pytest.raises(GovernanceWriteError, match="governance_history_corrupt"):
        service.get_action(healthy.action_id)
    with pytest.raises(GovernanceWriteError, match="governance_history_corrupt"):
        service.get_action("governance_action_" + "f" * 64)


def test_d22_missing_action_returns_none_only_after_full_validation(tmp_path):
    path, _, _, _, service, review, _ = _services(tmp_path)
    plan = _prepare(service, review)
    result = service.commit_action(plan, _approval(plan))
    assert service.get_action(plan.action_id) == result
    assert service.get_action("governance_action_" + "f" * 64) is None
    assert service.get_action(plan.action_id) == service.list_actions()[0]


@pytest.mark.parametrize("first_decision,first_effects,forged_decision,previous,accepted", [
    ("request_review", ("improved", "unchanged"), "request_review", "needs_review", False),
    ("flag_conflict", ("improved", "regressed"), "flag_conflict", "conflict_flagged", False),
    ("flag_conflict", ("improved", "regressed"), "request_review", "conflict_flagged", False),
    ("request_review", ("improved", "unchanged"), "flag_conflict", "needs_review", True),
])
def test_d22_coherent_hash_does_not_authorize_invalid_transition(
        tmp_path, first_decision, first_effects, forged_decision, previous, accepted):
    path, _, _, _, service, review, _ = _services(tmp_path, first_effects)
    first = _prepare(service, review, first_decision)
    service.commit_action(first, _approval(first))
    forged_id = _d22_insert_coherent_action(
        path, first, decision=forged_decision,
        expected=(previous,) * len(first.targets))
    if accepted:
        assert service.get_action(forged_id).integrity_version == 2
        assert service.get_current_state(first.targets[0].memory_id, 1) == "conflict_flagged"
    else:
        for call in (lambda: service.get_action(forged_id),
                     lambda: service.get_action(first.action_id),
                     lambda: service.get_current_state(first.targets[0].memory_id, 1),
                     lambda: service.list_actions()):
            with pytest.raises(GovernanceWriteError, match="governance_history_corrupt"):
                call()


@pytest.mark.parametrize("decision,effects", [
    ("flag_conflict", ("improved", "regressed")),
    ("record_consistency", ("improved", "improved")),
])
def test_d22_coherent_foreign_instance_action_rejected(tmp_path, decision, effects):
    path, _, _, _, service, review, instance_id = _services(tmp_path, effects)
    plan = _prepare(service, review, decision)
    other_id = "f" * 32 if instance_id != "f" * 32 else "e" * 32
    forged_id = _d22_insert_coherent_action(path, plan, decision=decision,
                                            expected=plan.expected_current_states,
                                            instance_id=other_id)
    for call in (lambda: service.get_action(forged_id),
                 lambda: service.get_action("governance_action_" + "e" * 64),
                 lambda: service.get_current_state(plan.targets[0].memory_id, 1),
                 lambda: service.list_actions()):
        with pytest.raises(GovernanceWriteError, match="database_instance_mismatch"):
            call()


def test_d22_idempotent_retry_rejects_other_corrupt_action(tmp_path):
    path, _, _, _, service, review, _ = _services(tmp_path, ("improved", "improved"))
    first = _prepare(service, review, "record_consistency", "first action")
    service.commit_action(first, _approval(first, approval_id="first-approval"))
    second = _prepare(service, review, "record_consistency", "second action")
    service.commit_action(second, _approval(second, approval_id="second-approval"))
    _tamper_ledger(path, "UPDATE knowledge_governance_actions SET reason='corrupt' "
                   "WHERE action_id='" + second.action_id + "'", table="knowledge_governance_actions")
    with pytest.raises(GovernanceWriteError, match="governance_history_corrupt"):
        service.commit_action(first, _approval(first, approval_id="first-approval"))


@pytest.mark.parametrize("legacy,with_events", [(True, True), (True, False), (False, True)])
def test_d22_meta_identity_mismatch_rejected_across_history_versions(tmp_path, legacy, with_events):
    if legacy:
        path, action_id, memory_id, _ = _legacy_v1_database(tmp_path, with_events=with_events)
        service = GovernanceWriteService(path)
        service.initialize()
    else:
        path, _, _, _, service, review, _ = _services(tmp_path)
        plan = _prepare(service, review)
        service.commit_action(plan, _approval(plan))
        action_id, memory_id = plan.action_id, plan.targets[0].memory_id
    with sqlite3.connect(path) as db:
        db.execute("DROP TRIGGER governance_meta_immutable_update")
        db.execute("UPDATE knowledge_governance_meta SET database_instance_id=?",
                   ("f" * 32,))
    for call in (lambda: service.get_action(action_id),
                 lambda: service.get_current_state(memory_id, 1),
                 lambda: service.list_actions()):
        with pytest.raises(GovernanceWriteError, match="database_instance_mismatch"):
            call()


def test_d22_v1_identity_mismatch_blocks_migration(tmp_path):
    path, _, _, _ = _legacy_v1_database(tmp_path)
    with sqlite3.connect(path) as db:
        db.execute("DROP TRIGGER governance_meta_immutable_update")
        db.execute("UPDATE knowledge_governance_meta SET database_instance_id=?", ("f" * 32,))
        db.execute("CREATE TRIGGER governance_meta_immutable_update BEFORE UPDATE ON "
                   "knowledge_governance_meta BEGIN SELECT RAISE(ABORT,'immutable'); END")
    with pytest.raises(GovernanceWriteError, match="database_instance_mismatch"):
        GovernanceWriteService(path).initialize()
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT schema_version FROM knowledge_governance_meta").fetchone()[0] == 1


def test_d22_action_copied_between_instances_is_rejected(tmp_path):
    first_dir, second_dir = tmp_path / "first", tmp_path / "second"
    first_dir.mkdir()
    second_dir.mkdir()
    path1, _, _, _, service1, review1, identity1 = _services(first_dir, ("improved", "improved"))
    path2, _, _, _, service2, _, identity2 = _services(second_dir, ("improved", "improved"))
    assert identity1 != identity2
    plan = _prepare(service1, review1, "record_consistency")
    service1.commit_action(plan, _approval(plan))
    with sqlite3.connect(path1) as source, sqlite3.connect(path2) as target:
        row = source.execute("SELECT * FROM knowledge_governance_actions WHERE action_id=?",
                             (plan.action_id,)).fetchone()
        target.execute("INSERT INTO knowledge_governance_actions VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", row)
    with pytest.raises(GovernanceWriteError, match="database_instance_mismatch"):
        service2.get_action(plan.action_id)


@pytest.mark.parametrize("path_kind", ["prepare", "commit", "retry"])
def test_d22_write_paths_reject_foreign_history(tmp_path, path_kind):
    path, _, _, _, service, review, identity = _services(tmp_path, ("improved", "improved"))
    plan = _prepare(service, review, "record_consistency", "legitimate")
    if path_kind == "retry":
        service.commit_action(plan, _approval(plan, approval_id="legitimate-approval"))
    other_id = "f" * 32 if identity != "f" * 32 else "e" * 32
    _d22_insert_coherent_action(path, plan, decision="record_consistency",
                                expected=plan.expected_current_states,
                                instance_id=other_id)
    if path_kind == "prepare":
        operation = lambda: service.prepare_action(review, "record_consistency", "next")
    else:
        operation = lambda: service.commit_action(plan, _approval(plan, approval_id="legitimate-approval"))
    with pytest.raises(GovernanceWriteError, match="database_instance_mismatch"):
        operation()


@pytest.mark.parametrize("journal", ["wal", "delete"])
def test_d22_history_reads_and_original_tables_in_journal_modes(tmp_path, journal):
    path, sources, _, _, service, review, _ = _services(tmp_path, journal=journal)
    before = _authority_tables(path)
    plan = _prepare(service, review)
    result = service.commit_action(plan, _approval(plan))
    assert service.get_action(plan.action_id) == result
    assert service.list_actions() == (result,)
    assert all(service.get_current_state(item.memory_id, item.memory_version)
               == "conflict_flagged" for item in sources)
    assert before == _authority_tables(path)
    with sqlite3.connect(path) as db:
        assert db.execute("PRAGMA journal_mode").fetchone()[0] == journal


def test_d22_get_action_validation_and_read_share_wal_snapshot(tmp_path, monkeypatch):
    import rade_memory.knowledge_governance_write as writer

    path, _, _, _, service, review, _ = _services(tmp_path, ("improved", "improved"), journal="wal")
    plan = _prepare(service, review, "record_consistency")
    result = service.commit_action(plan, _approval(plan))
    with sqlite3.connect(path) as db:
        db.execute("DROP TRIGGER governance_actions_immutable_update")
    original = writer._verified_history
    fired = False

    def mutate_after_validation(db):
        nonlocal fired
        value = original(db)
        if not fired:
            fired = True
            with sqlite3.connect(path, timeout=2) as other:
                other.execute("UPDATE knowledge_governance_actions SET reason='changed' "
                              "WHERE action_id=?", (plan.action_id,))
        return value

    monkeypatch.setattr(writer, "_verified_history", mutate_after_validation)
    assert service.get_action(plan.action_id) == result
    with pytest.raises(GovernanceWriteError, match="governance_history_corrupt"):
        service.get_action(plan.action_id)


@pytest.mark.parametrize("field,value,error_code", [
    ("reason", "'changed'", "governance_history_corrupt"),
    ("targets_json", "'[]'", "governance_history_corrupt"),
    ("expected_states_json", "'[]'", "governance_history_corrupt"),
    ("event_hash", "'changed'", "governance_history_corrupt"),
    ("integrity_version", "3", "governance_integrity_version_unsupported"),
    ("database_instance_id", "'ffffffffffffffffffffffffffffffff'", "database_instance_mismatch"),
    ("source_fingerprints_json", "'[]'", "governance_history_corrupt"),
])
def test_d22_unrelated_zero_event_corruption_blocks_get_action(tmp_path, field, value, error_code):
    path, _, _, _, service, review, identity = _services(tmp_path, ("improved", "improved"))
    healthy = _prepare(service, review, "record_consistency", "healthy record")
    service.commit_action(healthy, _approval(healthy, approval_id="healthy"))
    other = _prepare(service, review, "record_consistency", "other record")
    service.commit_action(other, _approval(other, approval_id="other"))
    if field == "database_instance_id" and identity == "f" * 32:
        value = "'eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee'"
    with sqlite3.connect(path) as db:
        db.execute("DROP TRIGGER governance_actions_immutable_update")
        db.execute("PRAGMA ignore_check_constraints=ON")
        db.execute(f"UPDATE knowledge_governance_actions SET {field}={value} WHERE action_id=?",
                   (other.action_id,))
    with pytest.raises(GovernanceWriteError, match=error_code):
        service.get_action(healthy.action_id)


def test_d22_legacy_corruption_blocks_unrelated_v2_action(tmp_path):
    path, legacy_id, _, _ = _legacy_v1_database(tmp_path, with_events=False)
    service = GovernanceWriteService(path)
    service.initialize()
    with sqlite3.connect(path) as db:
        pairs = db.execute("SELECT memory_id,version FROM memory_versions ORDER BY memory_id").fetchall()
    from rade_memory import KnowledgeClaimSource
    review = KnowledgeGovernanceService(path).review_conflict(
        tuple(KnowledgeClaimSource(*pair) for pair in pairs))
    trusted = GovernanceWriteService._from_trusted_application(path, TestApprovalVerifier())
    new = _prepare(trusted, review, "record_consistency", "new v2 action")
    trusted.commit_action(new, _approval(new, approval_id="v2-approval"))
    with sqlite3.connect(path) as db:
        db.execute("DROP TRIGGER governance_actions_immutable_update")
        db.execute("UPDATE knowledge_governance_actions SET reason='corrupt' WHERE action_id=?",
                   (legacy_id,))
    with pytest.raises(GovernanceWriteError, match="governance_history_corrupt"):
        service.get_action(new.action_id)


def test_d22_get_action_rejects_missing_governance_meta(tmp_path):
    path, _, _, _, service, review, _ = _services(tmp_path)
    plan = _prepare(service, review)
    service.commit_action(plan, _approval(plan))
    with sqlite3.connect(path) as db:
        db.execute("DROP TRIGGER governance_meta_immutable_delete")
        db.execute("DELETE FROM knowledge_governance_meta")
    with pytest.raises(GovernanceWriteError, match="governance_schema_unavailable"):
        service.get_action(plan.action_id)


def test_d22_coherent_illegal_transition_blocks_initialize(tmp_path):
    path, _, _, _, service, review, _ = _services(tmp_path, ("improved", "unchanged"))
    first = _prepare(service, review, "request_review")
    service.commit_action(first, _approval(first))
    _d22_insert_coherent_action(path, first, decision="request_review",
                                expected=("needs_review",) * len(first.targets))
    with pytest.raises(GovernanceWriteError, match="governance_history_corrupt"):
        service.initialize()


def test_d22_coherent_illegal_transition_blocks_prepare(tmp_path):
    path, _, _, _, service, review, _ = _services(tmp_path, ("improved", "unchanged"))
    first = _prepare(service, review, "request_review")
    service.commit_action(first, _approval(first))
    _d22_insert_coherent_action(path, first, decision="request_review",
                                expected=("needs_review",) * len(first.targets))
    with pytest.raises(GovernanceWriteError, match="governance_history_corrupt"):
        service.prepare_action(review, "request_review", "new action")
