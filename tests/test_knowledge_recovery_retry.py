"""Real SQLite recovery retries and trustworthy graph completion checks."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace
import json
import sqlite3

import pytest

from agent_core.llm import LLMResponse
from rade_memory import GraphService, GovernanceRecoveryService
from test_knowledge_recovery_e2e import (
    DeterministicRecoveryProvider, _prepared_recovery, _recovery_approval,
)


def _committed(tmp_path):
    path, _, _, _, _, successor, recovery, plan = _prepared_recovery(tmp_path)
    record = recovery.commit_recovery(plan, _recovery_approval(plan))
    assert record.status == "pending_graph"
    return path, successor, recovery, record


def _event_count(path):
    with closing(sqlite3.connect(path)) as db:
        return db.execute("SELECT COUNT(*) FROM knowledge_recovery_events").fetchone()[0]


def _relations(path, successor, *, include_hypotheses=False):
    return GraphService(path).query_governed_graph(
        memory_id=successor.memory_id, memory_version=1,
        include_hypotheses=include_hypotheses, limit=100)


class OnlyEvaluationProvider(DeterministicRecoveryProvider):
    def stream(self, request, on_text_delta, on_reasoning_delta=None):
        response = super().stream(request, on_text_delta, on_reasoning_delta)
        if request.system_prompt.startswith("You are the RADE knowledge graph"):
            data = json.loads(response.content)
            data["relations"] = [relation for relation in data["relations"]
                                 if relation["relation_type"] == "EVALUATED_IN"]
            return LLMResponse(json.dumps(data))
        return response


class HypothesisOnlyProvider(DeterministicRecoveryProvider):
    def stream(self, request, on_text_delta, on_reasoning_delta=None):
        if request.system_prompt.startswith("You are the RADE knowledge graph"):
            context = json.loads(request.messages[0].content)
            fact = next(item for item in context["experiment_facts"]
                        if item["completion_event_id"])
            outcome = next(item["local_id"] for item in context["anchors"]
                           if item["entity_type"] == "Outcome"
                           and item["anchor"]["experiment_id"] == fact["experiment_id"])
            proposal = {"entities": [], "relations": [{
                "source_local_id": outcome, "target_local_id": "a_experience",
                "relation_type": "SUPPORTS", "rationale": "local result only",
                "evidence_refs": [{"source_type": "interaction_event",
                                   "source_id": fact["completion_event_id"]}],
            }]}
            self.calls.append(request)
            return LLMResponse(json.dumps(proposal))
        return super().stream(request, on_text_delta, on_reasoning_delta)


def test_r01_first_build_completes_with_observed_relations(tmp_path):
    path, successor, recovery, record = _committed(tmp_path)
    done = recovery.run_graph_build(record.recovery_id, DeterministicRecoveryProvider())
    assert done.status == "completed"
    assert {item.relation.relation_type for item in _relations(path, successor).relations} >= {
        "EVALUATED_IN", "PRODUCED"}


def test_r02_query_failure_after_real_write_recovers_without_rebuild(tmp_path, monkeypatch):
    path, successor, recovery, record = _committed(tmp_path)
    original_query = GraphService.query_governed_graph
    calls = 0

    def fail_after_build(self, **filters):
        nonlocal calls
        calls += 1
        if calls == 3:
            raise RuntimeError("injected confirmation failure")
        return original_query(self, **filters)

    monkeypatch.setattr(GraphService, "query_governed_graph", fail_after_build)
    failed = recovery.run_graph_build(record.recovery_id, DeterministicRecoveryProvider())
    monkeypatch.setattr(GraphService, "query_governed_graph", original_query)
    assert calls >= 3 and failed.status == "failed"
    assert {item.relation.relation_type for item in _relations(path, successor).relations} >= {
        "EVALUATED_IN", "PRODUCED"}

    def no_rebuild(*args, **kwargs):
        raise AssertionError("existing verified graph must not be rebuilt")

    monkeypatch.setattr(GraphService, "build_memory_graph", no_rebuild)
    assert recovery.run_graph_build(record.recovery_id, object()).status == "completed"
    assert _event_count(path) == 4  # pending, failed, pending retry, completed


def test_r03_completed_event_failure_leaves_pending_then_retries(tmp_path, monkeypatch):
    path, successor, recovery, record = _committed(tmp_path)
    original = GovernanceRecoveryService._append_event

    def fail_completed(db, recovery_id, state, reason):
        if state == "completed":
            raise sqlite3.OperationalError("injected event storage failure")
        return original(db, recovery_id, state, reason)

    monkeypatch.setattr(GovernanceRecoveryService, "_append_event", staticmethod(fail_completed))
    with pytest.raises(sqlite3.OperationalError, match="injected"):
        recovery.run_graph_build(record.recovery_id, DeterministicRecoveryProvider())
    monkeypatch.setattr(GovernanceRecoveryService, "_append_event", staticmethod(original))
    assert recovery.get_recovery_record(record.recovery_id).status == "pending_graph"
    assert _event_count(path) == 1
    assert _relations(path, successor).relations

    def no_rebuild(*args, **kwargs):
        raise AssertionError("existing verified graph must not be rebuilt")

    monkeypatch.setattr(GraphService, "build_memory_graph", no_rebuild)
    assert recovery.run_graph_build(record.recovery_id, object()).status == "completed"
    assert _event_count(path) == 2


def test_r04_partial_graph_is_completed_by_verified_reextraction(tmp_path):
    path, successor, recovery, record = _committed(tmp_path)
    assert recovery.run_graph_build(record.recovery_id, OnlyEvaluationProvider()).status == "failed"
    assert {item.relation.relation_type for item in _relations(path, successor).relations} == {
        "EVALUATED_IN"}
    retry = recovery.run_graph_build(record.recovery_id, DeterministicRecoveryProvider())
    assert retry.status == "completed"
    assert {item.relation.relation_type for item in _relations(path, successor).relations} >= {
        "EVALUATED_IN", "PRODUCED"}
    with closing(sqlite3.connect(path)) as db:
        before = db.execute("SELECT COUNT(*) FROM graph_relations").fetchone()[0]
    assert recovery.run_graph_build(record.recovery_id, object()) == retry
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("SELECT COUNT(*) FROM graph_relations").fetchone()[0] == before


def test_r05_hypothesis_only_never_completes(tmp_path):
    path, successor, recovery, record = _committed(tmp_path)
    result = recovery.run_graph_build(record.recovery_id, HypothesisOnlyProvider())
    assert result.status == "failed"
    assert _relations(path, successor).relations == ()
    candidates = _relations(path, successor, include_hypotheses=True).relations
    assert candidates and all(item.relation.status == "hypothesis" for item in candidates)


def test_r06_changed_successor_evidence_rejected(tmp_path):
    path, _, recovery, record = _committed(tmp_path)
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("UPDATE raw_documents SET content='{}' "
                   "WHERE scene_run_id='run-3' AND document_type='reflection'")
    failed = recovery.run_graph_build(record.recovery_id, DeterministicRecoveryProvider())
    assert failed.status == "failed"
    assert _event_count(path) == 2


def test_r07_completed_repetition_is_history_only_and_idempotent(tmp_path):
    path, _, recovery, record = _committed(tmp_path)
    done = recovery.run_graph_build(record.recovery_id, DeterministicRecoveryProvider())
    count = _event_count(path)
    assert recovery.run_graph_build(record.recovery_id, object()) == done
    assert _event_count(path) == count
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("SELECT COUNT(*) FROM knowledge_recovery_successions").fetchone()[0] == 1


def test_r08_two_concurrent_retry_confirmations_do_not_duplicate(tmp_path):
    path, successor, recovery, record = _committed(tmp_path)
    assert GraphService(path).build_memory_graph(
        successor.memory_id, DeterministicRecoveryProvider()).status == "completed"
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: GovernanceRecoveryService(path).run_graph_build(
            record.recovery_id, object()), range(2)))
    assert all(item.status == "completed" for item in results)
    assert len({item.recovery_id for item in results}) == 1
    assert _event_count(path) == 2
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("SELECT COUNT(*) FROM knowledge_recovery_successions").fetchone()[0] == 1
