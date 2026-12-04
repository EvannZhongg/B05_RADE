"""The graph lookup budget includes SQLite waits and nested read work."""

import sqlite3
import time
from contextlib import closing

import pytest

import agent_runtime.graph_knowledge as graph_lookup
from agent_runtime.graph_knowledge import related_graph_knowledge
from rade_memory import GraphService
from rade_memory.knowledge_verification import KnowledgeVerifier
from rade_memory.migrations import initialize_database
from rade_memory.read_budget import connect_readonly, read_deadline
from rade_tasks.scene import SceneState
from test_knowledge_recovery_e2e import (
    DeterministicRecoveryProvider, _prepared_recovery, _recovery_approval,
)


SCENE = SceneState('{"P":[[0.6,0.1],[0.2,0.9]],"v":[11,4]}')


def test_empty_real_database_finishes_within_budget(tmp_path):
    database = tmp_path / "knowledge.sqlite3"
    initialize_database(database)
    start = time.monotonic()
    result = related_graph_knowledge(None, database, SCENE, "current", time_budget_seconds=0.5)
    assert time.monotonic() - start < 0.5
    assert result["knowledge"] == []
    assert result["candidate_count"] == 0


def test_exclusive_sqlite_lock_fails_closed_without_waiting_five_seconds(tmp_path):
    database = tmp_path / "knowledge.sqlite3"
    initialize_database(database)
    locker = sqlite3.connect(database, timeout=0)
    try:
        locker.execute("PRAGMA journal_mode=DELETE")
        locker.execute("BEGIN EXCLUSIVE")
        start = time.monotonic()
        result = related_graph_knowledge(None, database, SCENE, "current", time_budget_seconds=0.2)
        assert time.monotonic() - start < 0.5
        assert result["knowledge"] == []
        assert result["warning"] in {"graph_database_unavailable", "graph_knowledge_timeout"}
    finally:
        locker.rollback()
        locker.close()


def test_wal_writer_does_not_turn_read_into_a_five_second_wait(tmp_path):
    database = tmp_path / "knowledge.sqlite3"
    initialize_database(database)
    writer = sqlite3.connect(database, timeout=0)
    try:
        writer.execute("PRAGMA journal_mode=WAL")
        writer.execute("BEGIN IMMEDIATE")
        start = time.monotonic()
        result = related_graph_knowledge(None, database, SCENE, "current", time_budget_seconds=0.2)
        assert time.monotonic() - start < 0.5
        assert result["knowledge"] == []
    finally:
        writer.rollback()
        writer.close()


def test_recursive_sqlite_query_is_interrupted_at_shared_deadline(tmp_path):
    database = tmp_path / "knowledge.sqlite3"
    initialize_database(database)
    start = time.monotonic()
    with read_deadline(start + 0.05):
        db = connect_readonly(database.resolve().as_uri() + "?mode=ro", timeout=5)
        try:
            try:
                db.execute(
                    "WITH RECURSIVE numbers(n) AS (SELECT 1 UNION ALL "
                    "SELECT n+1 FROM numbers WHERE n<100000000) "
                    "SELECT sum(n) FROM numbers"
                ).fetchone()
            except sqlite3.OperationalError as error:
                assert "interrupt" in str(error).lower()
            else:
                raise AssertionError("long SQLite read unexpectedly completed")
        finally:
            db.close()
    assert time.monotonic() - start < 0.5


@pytest.fixture(scope="module")
def verified_candidate(tmp_path_factory):
    path, _, _, _, _, _, recovery, plan = _prepared_recovery(
        tmp_path_factory.mktemp("graph-budget"))
    record = recovery.commit_recovery(plan, _recovery_approval(plan))
    assert recovery.run_graph_build(record.recovery_id,
                                    DeterministicRecoveryProvider()).status == "completed"
    return path


def _long_sqlite_read(database):
    with closing(connect_readonly(database.resolve().as_uri() + "?mode=ro", timeout=5)) as db:
        db.execute(
            "WITH RECURSIVE numbers(n) AS (SELECT 1 UNION ALL "
            "SELECT n+1 FROM numbers WHERE n<100000000) SELECT sum(n) FROM numbers"
        ).fetchone()


@pytest.mark.parametrize("stage", ("graph_service", "evidence", "verifier"))
def test_nested_stage_cannot_outlive_shared_read_budget(verified_candidate, monkeypatch, stage):
    database = verified_candidate
    calls = []
    if stage == "graph_service":
        service = GraphService(database)
        original = service.query_governed_graph

        def slow_service(**kwargs):
            calls.append(stage)
            _long_sqlite_read(database)
            return original(**kwargs)

        monkeypatch.setattr(service, "query_governed_graph", slow_service)
    else:
        service = GraphService(database)
        if stage == "evidence":
            original = graph_lookup.validate_graph_evidence

            def slow_evidence(*args, **kwargs):
                calls.append(stage)
                _long_sqlite_read(database)
                return original(*args, **kwargs)

            monkeypatch.setattr(graph_lookup, "validate_graph_evidence", slow_evidence)
        else:
            original = KnowledgeVerifier.verify_governed_relation

            def slow_verifier(self, **kwargs):
                calls.append(stage)
                _long_sqlite_read(database)
                return original(self, **kwargs)

            monkeypatch.setattr(KnowledgeVerifier, "verify_governed_relation", slow_verifier)
    start = time.monotonic()
    result = related_graph_knowledge(service, database, SCENE, "different-scene",
                                     time_budget_seconds=2.0)
    elapsed = time.monotonic() - start
    assert calls == [stage], (stage, calls, result)
    assert elapsed < 2.5, (stage, elapsed)
    assert result["knowledge"] == []
    assert result["limited"] is True
    assert result["warning"] == "graph_knowledge_timeout"
