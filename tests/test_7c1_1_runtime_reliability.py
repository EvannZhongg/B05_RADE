"""Runtime recovery boundaries on persisted Journals and real SQLite queues."""

import json
import shutil
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from threading import Event
from types import SimpleNamespace

import pytest

from agent_runtime.graph_integration import GraphIntegration
from agent_runtime.host import RuntimeHost
from agent_runtime.knowledge_tools import KnowledgeQueryTool
from agent_runtime.memory_lifecycle import MemoryLifecycle
from agent_runtime.scene_input import SceneInput
from agent_runtime.scene_tool import SceneToolContext
from rade_memory import (GraphService, GovernanceWriteService, KnowledgeGovernanceService,
                         ReflectionDerivedSummarizer)
from rade_memory.evolution import (MemoryEvolutionError, MemoryEvolutionGovernanceError,
                                   MemoryEvolutionService)
from rade_memory.graph_evidence import EvidenceValidationError
from rade_memory.graph_service import GraphServiceError
from rade_memory.knowledge_governance_write_models import GovernanceWriteError
from rade_memory.knowledge_conflict_models import KnowledgeClaimSource
from rade_memory.memory_generation import MemoryGenerationService, _governance_code
from rade_memory.summarizer import SummaryError, SummaryResult
from rade_tasks.scene import SceneState

from test_7a1_reflection_derived import complete_archive
from test_7a2_evidence_merge import two_memories
from test_7b1_governance import _flag_review
from test_knowledge_conflict import TwoExperimentProvider, _add_claim
from test_knowledge_governance_write import TestApprovalVerifier, _approval
from test_graph_evidence import archive
from test_graph_runtime_integration import host_setup
from test_knowledge_governance_query import _fixture
from tests.bridge_fixtures import open_session_message


@pytest.mark.parametrize("journal", ["WAL", "DELETE"])
@pytest.mark.parametrize("first_error", [sqlite3.OperationalError("database is locked"),
                                          sqlite3.OperationalError("database is busy"),
                                          GraphServiceError("graph_snapshot_changed")])
def test_agent_knowledge_query_retries_full_governed_read(tmp_path, monkeypatch, journal, first_error):
    database, _, _, _, _, _ = _fixture(tmp_path)
    with sqlite3.connect(database) as db:
        db.execute(f"PRAGMA journal_mode={journal}")
    (tmp_path / "graph_pipeline.json").write_text(json.dumps({"enabled": True}), encoding="utf-8")
    raw = '{"P":[[0.6,0.1],[0.2,0.9]],"v":[11,4]}'
    scene = SceneInput(raw, SceneState(raw), sha256(raw.encode()).hexdigest(), "scene1_2.json", "scene")
    graph = GraphIntegration(tmp_path)
    graph.database = database
    knowledge = SimpleNamespace(_database=database, query=lambda current, limit: [])
    context = SceneToolContext(workspace=None, session=None, scene=scene,
                               knowledge=knowledge, graph=graph)
    original = GraphService.query_governed_graph
    calls = []

    def flaky(self, **filters):
        calls.append(filters)
        if len(calls) == 1:
            raise first_error
        return original(self, **filters)

    monkeypatch.setattr(GraphService, "query_governed_graph", flaky)
    result = KnowledgeQueryTool().execute({"limit": 5}, context)
    assert len(calls) >= 2
    assert "trusted_graph_unavailable" not in result["retrieval"]["warnings"]


def test_agent_knowledge_query_does_not_retry_governance_rejection(tmp_path, monkeypatch):
    database, _, _, _, _, _ = _fixture(tmp_path)
    (tmp_path / "graph_pipeline.json").write_text(json.dumps({"enabled": True}), encoding="utf-8")
    raw = '{"P":[[0.6,0.1],[0.2,0.9]],"v":[11,4]}'
    scene = SceneInput(raw, SceneState(raw), sha256(raw.encode()).hexdigest(), "scene1_2.json", "scene")
    graph = GraphIntegration(tmp_path)
    graph.database = database
    knowledge = SimpleNamespace(_database=database, query=lambda current, limit: [])
    context = SceneToolContext(workspace=None, session=None, scene=scene,
                               knowledge=knowledge, graph=graph)
    calls = []

    def reject(self, **filters):
        calls.append(filters)
        raise GovernanceWriteError("governance_history_corrupt")

    monkeypatch.setattr(GraphService, "query_governed_graph", reject)
    result = KnowledgeQueryTool().execute({}, context)
    assert len(calls) == len({call["memory_id"] for call in calls})
    assert result["graph_knowledge"] == []
    assert "graph_candidate_unverifiable" in result["retrieval"]["warnings"]


@pytest.mark.parametrize("journal", ["WAL", "DELETE"])
def test_agent_knowledge_query_survives_real_concurrent_writer(tmp_path, monkeypatch, journal):
    database, _, _, _, _, _ = _fixture(tmp_path)
    with sqlite3.connect(database) as db:
        db.execute(f"PRAGMA journal_mode={journal}")
    (tmp_path / "graph_pipeline.json").write_text(json.dumps({"enabled": True}), encoding="utf-8")
    raw = '{"P":[[0.6,0.1],[0.2,0.9]],"v":[11,4]}'
    scene = SceneInput(raw, SceneState(raw), sha256(raw.encode()).hexdigest(), "scene1_2.json", "scene")
    graph = GraphIntegration(tmp_path)
    graph.database = database
    knowledge = SimpleNamespace(_database=database, query=lambda current, limit: [])
    context = SceneToolContext(workspace=None, session=None, scene=scene,
                               knowledge=knowledge, graph=graph)
    original = GraphService.query_governed_graph
    entered = Event()
    launched = False

    def writer():
        with sqlite3.connect(database, timeout=1) as db:
            db.execute("BEGIN EXCLUSIVE")
            entered.set()
            time.sleep(0.08)
            db.rollback()

    with ThreadPoolExecutor(max_workers=1) as pool:
        def concurrent_read(self, **filters):
            nonlocal launched
            if not launched:
                launched = True
                pool.submit(writer)
                assert entered.wait(1)
            return original(self, **filters)
        monkeypatch.setattr(GraphService, "query_governed_graph", concurrent_read)
        result = KnowledgeQueryTool().execute({}, context)
    assert launched
    assert "trusted_graph_unavailable" not in result["retrieval"]["warnings"]


def test_agent_graph_retry_budget_is_bounded(tmp_path, monkeypatch):
    database, _, _, _, _, _ = _fixture(tmp_path)
    (tmp_path / "graph_pipeline.json").write_text(json.dumps({"enabled": True}), encoding="utf-8")
    raw = '{"P":[[0.6,0.1],[0.2,0.9]],"v":[11,4]}'
    scene = SceneInput(raw, SceneState(raw), sha256(raw.encode()).hexdigest(), "scene1_2.json", "scene")
    graph = GraphIntegration(tmp_path)
    graph.database = database
    knowledge = SimpleNamespace(_database=database, query=lambda current, limit: [])
    context = SceneToolContext(workspace=None, session=None, scene=scene,
                               knowledge=knowledge, graph=graph)
    calls = []
    def locked(self, **filters):
        calls.append(filters)
        raise sqlite3.OperationalError("database is locked")
    monkeypatch.setattr(GraphService, "query_governed_graph", locked)
    started = time.monotonic()
    result = KnowledgeQueryTool().execute({}, context)
    assert 1 < len(calls) and time.monotonic() - started < 3.5
    assert result["graph_knowledge"] == []


@pytest.mark.parametrize("total", [1001, 1205])
def test_persisted_journal_replays_every_terminal_task(tmp_path, monkeypatch, total):
    host, root, _ = host_setup(tmp_path)
    session_id = host.sessions.session.session_id
    try:
        for index in range(total):
            host.sessions.session.record_application_event("scene_task", {
                "task_id": f"historical-{index}", "status": "failed", "mode": "rethink"})
    finally:
        host.close()
    seen = []
    monkeypatch.setattr(MemoryLifecycle, "archive",
                        lambda self, session, task, files, scene=None, output_directory=None,
                        schedule_generation=True:
                        seen.append((task["task_id"], schedule_generation)))
    restored = RuntimeHost(root)
    try:
        assert restored.open_session(session_id)
        assert len(seen) == total and len(set(seen)) == total
        assert all(not scheduled for _, scheduled in seen)
        report = restored.memory_lifecycle.recovery_reports[0]
        assert (report.discovered, report.processed, report.archived, report.remaining) == (
            total, total, total, 0)
    finally:
        restored.close()


def _seed_jobs(database, count):
    service = MemoryGenerationService(database)
    assert service.discover("run-a") == 1
    with sqlite3.connect(database) as db:
        row = db.execute("SELECT scene_run_id,knowledge_id,knowledge_version,algorithm_version "
                         "FROM memory_generation_jobs LIMIT 1").fetchone()
        db.executemany(
            "INSERT INTO memory_generation_jobs "
            "(reflection_id,scene_run_id,knowledge_id,knowledge_version,algorithm_version,"
            "status,attempts,last_error_code,updated_at) VALUES (?,?,?,?,?,'pending',0,NULL,?)",
            [(f"synthetic-{index:04d}", *row, f"2026-01-01T00:00:{index % 60:02d}+00:00")
             for index in range(count - 1)],
        )
    return service


@pytest.mark.parametrize("count", [1, 99, 100, 101, 205, 500, 501])
def test_startup_queue_budget_and_next_startup_progress(complete_archive, monkeypatch, count):
    database, _ = complete_archive
    GovernanceWriteService(database).initialize()
    service = _seed_jobs(database, count)
    monkeypatch.setattr(ReflectionDerivedSummarizer, "summarize",
                        lambda self, database, reflection_id: SummaryResult("completed", "run-a", ()))
    first = service.recover_pending()
    assert first.scanned == first.processed == first.completed == min(count, 500)
    assert first.failed == 0
    assert first.remaining == max(0, count - 500)
    assert first.budget_reached is (count > 500)
    second = service.recover_pending()
    assert second.completed == max(0, count - 500)
    assert second.remaining == 0
    with sqlite3.connect(database) as db:
        assert db.execute("SELECT COUNT(*) FROM memory_generation_jobs WHERE status='completed'").fetchone()[0] == count
        assert db.execute("SELECT MAX(attempts) FROM memory_generation_jobs").fetchone()[0] == 1


def test_retryable_job_is_attempted_once_per_startup(complete_archive, monkeypatch):
    database, _ = complete_archive
    GovernanceWriteService(database).initialize()
    service = _seed_jobs(database, 1)
    def fail(self, database, reflection_id):
        raise SummaryError("evidence unavailable")
    monkeypatch.setattr(ReflectionDerivedSummarizer, "summarize", fail)
    first = service.recover_pending()
    assert (first.processed, first.failed, first.remaining) == (1, 1, 1)
    with sqlite3.connect(database) as db:
        assert db.execute("SELECT attempts,status FROM memory_generation_jobs").fetchone() == (1, "retryable_failed")


def test_runtime_startup_spends_one_500_job_budget(complete_archive, tmp_path, monkeypatch):
    database, _ = complete_archive
    GovernanceWriteService(database).initialize()
    _seed_jobs(database, 501)
    root = tmp_path / "runtime"
    root.mkdir()
    open_session_message(root)
    shutil.copyfile(database, root / "knowledge.sqlite3")
    monkeypatch.setattr(ReflectionDerivedSummarizer, "summarize",
                        lambda self, database, reflection_id: SummaryResult("completed", "run-a", ()))
    first = RuntimeHost(root)
    try:
        first.open_session()
        result = first.memory_lifecycle.generation_recovery
        assert (result.processed, result.remaining, result.budget_reached) == (500, 1, True)
        assert "memory_generation_remaining:1" in first.drain_recovery_warnings()
    finally:
        first.close()
    second = RuntimeHost(root)
    try:
        second.open_session()
        assert second.memory_lifecycle.generation_recovery.completed == 1
        assert second.memory_lifecycle.generation_recovery.remaining == 0
    finally:
        second.close()


def test_structured_governance_cause_is_blocked(complete_archive, monkeypatch):
    database, _ = complete_archive
    GovernanceWriteService(database).initialize()
    service = _seed_jobs(database, 1)
    def blocked(self, database, reflection_id):
        try:
            raise GovernanceWriteError("legacy_event_sequence_unbound")
        except GovernanceWriteError as error:
            raise SummaryError("wrapped source failure") from error
    monkeypatch.setattr(ReflectionDerivedSummarizer, "summarize", blocked)
    outcome, = service.process("run-a")
    assert (outcome.status, outcome.error_code) == (
        "blocked_governance", "legacy_event_sequence_unbound")
    assert service.process("run-a") == ()


@pytest.mark.parametrize("error,expected", [
    (sqlite3.OperationalError("database is locked"), "retryable_failed"),
    (sqlite3.OperationalError("no such table: missing"), "permanently_failed"),
    (RuntimeError("unexpected Runtime failure"), "permanently_failed"),
])
def test_generation_retries_only_known_transient_errors(complete_archive, monkeypatch,
                                                        error, expected):
    database, _ = complete_archive
    GovernanceWriteService(database).initialize()
    service = _seed_jobs(database, 1)
    def fail(self, database, reflection_id):
        raise error
    monkeypatch.setattr(ReflectionDerivedSummarizer, "summarize", fail)
    outcome, = service.process("run-a")
    assert outcome.status == expected
    with sqlite3.connect(database) as db:
        assert db.execute("SELECT status,attempts FROM memory_generation_jobs").fetchone() == (
            expected, 1)


def test_direct_governance_flag_blocks_generation(complete_archive):
    database, reflection = complete_archive
    GovernanceWriteService(database).initialize()
    memory_id, = ReflectionDerivedSummarizer().summarize(database, reflection["reflection_id"]).memory_ids
    _flag_review(database, memory_id)
    service = MemoryGenerationService(database)
    outcome, = service.process("run-a")
    assert outcome.status == "blocked_governance" and outcome.error_code == "needs_review"


def test_evolution_raises_structured_governance_error(two_memories):
    database, first_id, second_id = two_memories
    _flag_review(database, first_id)
    with pytest.raises(MemoryEvolutionGovernanceError) as exc_info:
        MemoryEvolutionService(database).evolve_memory(second_id)
    assert exc_info.value.code == "needs_review"


def test_conflict_flagged_evolution_keeps_structured_code(two_memories):
    database, first_id, second_id = two_memories
    assert GraphService(database).build_memory_graph(
        first_id, TwoExperimentProvider()).status == "completed"
    other, _ = _add_claim(database, "opposing", "improved",
                          alternative_config="config-baseline")
    governance = KnowledgeGovernanceService(database)
    review = governance.review_conflict((KnowledgeClaimSource(first_id, 1), other))
    assert review.verdict == "conflict_detected"
    service = GovernanceWriteService._from_trusted_application(
        database, TestApprovalVerifier(), governance)
    plan = service.prepare_action(review, "flag_conflict", "test opposing evidence")
    service.commit_action(plan, _approval(plan))
    with pytest.raises(MemoryEvolutionGovernanceError) as exc_info:
        MemoryEvolutionService(database).evolve_memory(second_id)
    assert exc_info.value.code == "conflict_flagged"


def test_evolution_governance_block_survives_generation_queue(two_memories, monkeypatch):
    database, first_id, second_id = two_memories
    _flag_review(database, first_id)
    service = _seed_jobs(database, 1)
    monkeypatch.setattr(ReflectionDerivedSummarizer, "summarize",
                        lambda self, database, reflection_id: SummaryResult(
                            "completed", "run-a", (second_id,)))
    outcome, = service.process("run-a")
    assert (outcome.status, outcome.error_code) == ("blocked_governance", "needs_review")
    with sqlite3.connect(database) as db:
        row = db.execute("SELECT status,attempts,last_error_code FROM memory_generation_jobs").fetchone()
        assert row == ("blocked_governance", 1, "needs_review")
        assert db.execute("SELECT COUNT(*) FROM memory_versions WHERE memory_id=?", (second_id,)).fetchone()[0] == 1
    assert service.process("run-a") == ()


@pytest.mark.parametrize("journal", ["WAL", "DELETE"])
def test_real_summarizer_queue_blocks_governed_evolution(two_memories, journal):
    database, first_id, second_id = two_memories
    with sqlite3.connect(database) as db:
        assert db.execute(f"PRAGMA journal_mode={journal}").fetchone()[0].upper() == journal
        reflection_id, = db.execute(
            "SELECT source_reflection_id FROM memories WHERE memory_id=?", (second_id,)
        ).fetchone()
        db.execute("DELETE FROM memory_versions WHERE memory_id=?", (second_id,))
        db.execute("DELETE FROM memories WHERE memory_id=?", (second_id,))
    _flag_review(database, first_id)
    service = MemoryGenerationService(database)
    outcome, = service.process("run-b")
    assert outcome.reflection_id == reflection_id
    assert (outcome.status, outcome.error_code) == ("blocked_governance", "needs_review")
    assert outcome.memory_ids == (second_id,)
    with sqlite3.connect(database) as db:
        assert db.execute("SELECT status,attempts,last_error_code FROM memory_generation_jobs "
                          "WHERE reflection_id=?", (reflection_id,)).fetchone() == (
                              "blocked_governance", 1, "needs_review")
        assert db.execute("SELECT status FROM memories WHERE memory_id=?", (second_id,)).fetchone() == (
            "candidate",)
        assert db.execute("SELECT COUNT(*) FROM memory_versions WHERE memory_id=?", (second_id,)).fetchone()[0] == 1
        assert db.execute("SELECT COUNT(*) FROM memory_evolution_links").fetchone()[0] == 0
        assert db.execute("SELECT COUNT(*) FROM memories WHERE status='validated'").fetchone()[0] == 0
        assert db.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        assert db.execute("PRAGMA foreign_key_check").fetchall() == []
    assert service.process("run-b") == ()


def test_structured_evolution_code_survives_multiple_causes():
    try:
        try:
            raise MemoryEvolutionGovernanceError("conflict_flagged")
        except MemoryEvolutionGovernanceError as error:
            raise MemoryEvolutionError("inner wrapper") from error
    except MemoryEvolutionError as error:
        try:
            raise MemoryEvolutionError("outer wrapper") from error
        except MemoryEvolutionError as outer:
            assert _governance_code(outer) == "conflict_flagged"


@pytest.mark.parametrize("error", [MemoryEvolutionError("unverified evidence"),
                                        EvidenceValidationError("source evidence is missing"),
                                        sqlite3.OperationalError("database is locked"),
                                        ValueError("incompatible memory")])
def test_ordinary_evolution_errors_do_not_become_governance(two_memories, monkeypatch, error):
    database, _, second_id = two_memories
    service = _seed_jobs(database, 1)
    monkeypatch.setattr(ReflectionDerivedSummarizer, "summarize",
                        lambda self, database, reflection_id: SummaryResult(
                            "completed", "run-a", (second_id,)))
    def fail(self, memory_id):
        raise error
    monkeypatch.setattr(MemoryEvolutionService, "evolve_memory", fail)
    outcome, = service.process("run-a")
    assert outcome.status == "retryable_failed"
    assert outcome.error_code == "evolution_" + type(error).__name__
    assert _governance_code(error) is None


def test_corrupt_evolution_evidence_is_not_governance(two_memories):
    database, first_id, second_id = two_memories
    with sqlite3.connect(database) as db:
        db.execute("UPDATE raw_documents SET content='{}' WHERE document_id='baseline-allocation'")
    with pytest.raises(ValueError) as exc_info:
        MemoryEvolutionService(database).evolve_memory(second_id)
    assert _governance_code(exc_info.value) is None


def test_corrupt_governance_history_blocks_existing_job(complete_archive):
    database, reflection = complete_archive
    GovernanceWriteService(database).initialize()
    service = MemoryGenerationService(database)
    assert service.discover("run-a") == 1
    memory_id, = ReflectionDerivedSummarizer().summarize(database, reflection["reflection_id"]).memory_ids
    _flag_review(database, memory_id)
    with sqlite3.connect(database) as db:
        db.execute("DROP TRIGGER governance_actions_immutable_update")
        db.execute("UPDATE knowledge_governance_actions SET reason='tampered'")
    outcome, = service.process("run-a")
    assert (outcome.status, outcome.error_code) == (
        "blocked_governance", "governance_history_corrupt")
    with sqlite3.connect(database) as db:
        assert db.execute("SELECT status,last_error_code FROM memory_generation_jobs").fetchone() == (
            "blocked_governance", "governance_history_corrupt")


def test_recovery_warnings_survive_scene_and_are_consumed(tmp_path):
    host, root, inputs = host_setup(tmp_path)
    try:
        host.recovery_warnings += ("session_recovery_deferred:1", "memory_generation_remaining:2")
        result = host.run_scene_task("normal", "scene1_1.json", inputs, root / "output", mode="norethink")
        assert result.task["status"] == "completed"
        assert host.drain_recovery_warnings() == (
            "session_recovery_deferred:1", "memory_generation_remaining:2")
        assert host.drain_recovery_warnings() == ()
    finally:
        host.close()
