"""Cross-session recovery and governance safety on real SQLite databases."""

import shutil
import json
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import pytest

from agent_runtime.host import RuntimeHost
from rade_memory import GovernanceWriteService, GraphService, ReflectionDerivedSummarizer, SummaryError
from rade_memory.memory_generation import MemoryGenerationService
from rade_memory.read_budget import read_deadline
from agent_runtime.graph_integration import GraphIntegration
from tests.bridge_fixtures import open_session_message

from test_7a1_reflection_derived import complete_archive
from test_7b1_governance import _flag_review
from test_graph_evidence import archive
from test_graph_runtime_integration import host_setup


def test_new_session_recovers_old_unarchived_terminal(tmp_path):
    host, root, inputs = host_setup(tmp_path)
    first_id = host.sessions.session.session_id
    outcome = host.run_scene_task("old", "scene1_1.json", inputs, root / "output", mode="norethink")
    assert outcome.task["status"] == "completed"
    assert not (root / "knowledge.sqlite3").exists()
    host.close()

    next_host = RuntimeHost(root)
    try:
        assert next_host.open_session() is False
        assert next_host.sessions.session.session_id != first_id
        with sqlite3.connect(root / "knowledge.sqlite3") as db:
            assert db.execute("SELECT status FROM scene_runs WHERE scene_run_id=?",
                              (outcome.task["task_id"],)).fetchone() == ("completed",)
            assert db.execute("SELECT COUNT(*) FROM scene_runs WHERE scene_run_id=?",
                              (outcome.task["task_id"],)).fetchone() == (1,)
    finally:
        next_host.close()


def test_new_session_processes_existing_persistent_job(complete_archive, tmp_path):
    database, reflection = complete_archive
    GovernanceWriteService(database).initialize()
    assert MemoryGenerationService(database).discover("run-a") == 1
    root = tmp_path / "runtime"
    root.mkdir()
    open_session_message(root)
    shutil.copyfile(database, root / "knowledge.sqlite3")
    host = RuntimeHost(root)
    try:
        assert host.open_session() is False
        with sqlite3.connect(root / "knowledge.sqlite3") as db:
            assert db.execute("SELECT status FROM memory_generation_jobs WHERE reflection_id=?",
                              (reflection["reflection_id"],)).fetchone() == ("completed",)
    finally:
        host.close()


def test_new_session_marks_old_running_task_interrupted(tmp_path):
    host, root, _ = host_setup(tmp_path)
    old_id = host.sessions.session.session_id
    host.sessions.session.record_application_event("scene_task", {
        "task_id": "abandoned-task", "filename": "scene1_1.json",
        "mode": "rethink", "status": "running"})
    host.close()
    next_host = RuntimeHost(root)
    try:
        assert next_host.open_session() is False
        assert next_host.sessions.session.session_id != old_id
        with sqlite3.connect(root / "knowledge.sqlite3") as db:
            assert db.execute("SELECT status FROM scene_runs WHERE scene_run_id='abandoned-task'").fetchone() == (
                "interrupted",)
            assert db.execute("SELECT COUNT(*) FROM memories WHERE summary_method='reflection_derived'").fetchone()[0] == 0
            assert db.execute("SELECT COUNT(*) FROM memories WHERE memory_type='failure_lesson' AND status='candidate'").fetchone()[0] == 1
        old = next_host.sessions.store.load(old_id, recover=False)
        assert any(event.event_type == "application_scene_task" and
                   event.payload.get("status") == "interrupted" for event in old.journal)
    finally:
        next_host.close()


def test_direct_summarizer_rejects_governance_flagged_memory(complete_archive):
    database, reflection = complete_archive
    GovernanceWriteService(database).initialize()
    memory_id, = ReflectionDerivedSummarizer().summarize(database, reflection["reflection_id"]).memory_ids
    _flag_review(database, memory_id)
    with pytest.raises(SummaryError, match="governance"):
        ReflectionDerivedSummarizer().summarize(database, reflection["reflection_id"])


def test_graph_query_retries_short_sqlite_lock_as_one_verified_read(tmp_path):
    database = tmp_path / "knowledge.sqlite3"
    GraphService(database).initialize()
    GovernanceWriteService(database).initialize()
    (tmp_path / "graph_pipeline.json").write_text(json.dumps({"enabled": True}), encoding="utf-8")
    with sqlite3.connect(database, timeout=1) as writer:
        writer.execute("PRAGMA journal_mode=DELETE")
        writer.execute("BEGIN EXCLUSIVE")
        with ThreadPoolExecutor(max_workers=1) as pool:
            def query():
                with read_deadline(time.monotonic() + 1):
                    return GraphIntegration(tmp_path).query_governed_graph()
            future = pool.submit(query)
            time.sleep(0.08)
            writer.rollback()
            result = future.result(timeout=2)
    assert result.governance_snapshot_verified is True
    assert result.relations == ()


@pytest.mark.parametrize("journal", ["WAL", "DELETE"])
def test_background_memory_write_and_governed_graph_read_share_database(
        complete_archive, tmp_path, journal):
    source, _ = complete_archive
    database = tmp_path / "knowledge.sqlite3"
    shutil.copyfile(source, database)
    with sqlite3.connect(database) as db:
        db.execute(f"PRAGMA journal_mode={journal}")
    (tmp_path / "graph_pipeline.json").write_text(json.dumps({"enabled": True}), encoding="utf-8")
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(MemoryGenerationService(database).process, "run-a")
        snapshots = [GraphIntegration(tmp_path).query_governed_graph() for _ in range(3)]
        outcomes = future.result(timeout=10)
    assert all(item.governance_snapshot_verified for item in snapshots)
    assert len(outcomes) == 1 and outcomes[0].status == "completed"


def test_expired_final_attempt_does_not_remain_running(complete_archive):
    database, reflection = complete_archive
    service = MemoryGenerationService(database)
    assert service.discover("run-a") == 1
    stale = (datetime.now(timezone.utc) - timedelta(seconds=130)).isoformat()
    with sqlite3.connect(database) as db:
        db.execute("UPDATE memory_generation_jobs SET status='running',attempts=3,updated_at=?",
                   (stale,))
    assert service.process("run-a") == ()
    with sqlite3.connect(database) as db:
        assert db.execute("SELECT status,last_error_code FROM memory_generation_jobs "
                          "WHERE reflection_id=?", (reflection["reflection_id"],)).fetchone() == (
                              "permanently_failed", "lease_expired_after_max_attempts")
