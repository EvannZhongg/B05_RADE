"""Real SQLite scheduling, evidence verification, and Runtime terminal archival."""

import sqlite3
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from threading import Event

import pytest

from agent_runtime.knowledge_usage_trace import KnowledgeUsageTrace
from agent_runtime.host import RuntimeHost
from agent_runtime.scene_task_runner import _safe_task_error
from agent_core.session import Session
from agent_core.llm import LLMResponse
from agent_core.tools import ToolCall
from rade_memory import GovernanceWriteService
from rade_memory.memory_generation import MemoryGenerationService
from rade_memory.migrations import current_schema_version
from rade_tasks.experiments import ExperimentRecord

from test_7a1_reflection_derived import complete_archive
from test_graph_evidence import archive
from test_graph_runtime_integration import host_setup
from test_graph_runtime_integration import attach_fake_provider
from test_graph_service import PipelineFakeProvider
from test_7b1_governance import _flag_review


def _process_job(database):
    return MemoryGenerationService(database).process("run-a")


def test_verified_reflection_generates_once_without_model(complete_archive, monkeypatch):
    database, reflection = complete_archive
    GovernanceWriteService(database).initialize()
    monkeypatch.setattr("rade_memory.summarizer.AuxiliaryCallTracker",
                        lambda *a, **k: (_ for _ in ()).throw(AssertionError("model called")))
    service = MemoryGenerationService(database)
    first = service.process("run-a")
    assert len(first) == 1 and first[0].status == "completed"
    assert first[0].reflection_id == reflection["reflection_id"]
    assert len(first[0].memory_ids) == 1
    assert service.process("run-a") == ()
    with sqlite3.connect(database) as db:
        assert db.execute("SELECT attempts,status FROM memory_generation_jobs").fetchone() == (1, "completed")
        assert db.execute("SELECT COUNT(*) FROM memories WHERE summary_method='reflection_derived'").fetchone()[0] == 1


def test_missing_evidence_never_generates_memory(complete_archive):
    database, _ = complete_archive
    GovernanceWriteService(database).initialize()
    with sqlite3.connect(database) as db:
        db.execute("DELETE FROM raw_documents WHERE document_id='baseline-allocation'")
    service = MemoryGenerationService(database)
    for _ in range(3):
        outcome, = service.process("run-a")
        assert outcome.status in {"retryable_failed", "permanently_failed"}
    assert service.process("run-a") == ()
    with sqlite3.connect(database) as db:
        assert db.execute("SELECT attempts,status FROM memory_generation_jobs").fetchone() == (3, "permanently_failed")
        assert db.execute("SELECT COUNT(*) FROM memories WHERE summary_method='reflection_derived'").fetchone()[0] == 0


def test_concurrent_processors_share_one_job(complete_archive):
    database, _ = complete_archive
    GovernanceWriteService(database).initialize()
    service = MemoryGenerationService(database)
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: service.process("run-a"), range(2)))
    assert sum(len(result) for result in results) == 1
    with sqlite3.connect(database) as db:
        assert db.execute("SELECT COUNT(*) FROM memories WHERE summary_method='reflection_derived'").fetchone()[0] == 1


def test_two_processes_share_one_persistent_job(complete_archive):
    database, _ = complete_archive
    GovernanceWriteService(database).initialize()
    with ProcessPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(_process_job, (database, database)))
    assert sum(len(result) for result in results) == 1
    with sqlite3.connect(database) as db:
        assert db.execute("SELECT attempts,status FROM memory_generation_jobs").fetchone() == (1, "completed")
        assert db.execute("SELECT COUNT(*) FROM memories WHERE summary_method='reflection_derived'").fetchone()[0] == 1


def test_failed_runtime_archives_without_positive_memory(tmp_path, monkeypatch):
    host, root, inputs = host_setup(tmp_path)
    try:
        from agent_runtime.experiments import ExperimentRunner
        def fail(*args, **kwargs):
            raise RuntimeError("synthetic solver failure")
        monkeypatch.setattr(ExperimentRunner, "submit", fail)
        result = host.run_scene_task("failure", "scene1_1.json", inputs, root / "output", mode="rethink")
        assert result.task["status"] == "failed"
        assert current_schema_version(root / "knowledge.sqlite3") == 4
        with sqlite3.connect(root / "knowledge.sqlite3") as db:
            assert db.execute("SELECT status FROM scene_runs WHERE scene_run_id=?",
                              (result.task["task_id"],)).fetchone() == ("failed",)
            assert db.execute("SELECT COUNT(*) FROM memories WHERE summary_method='reflection_derived'").fetchone()[0] == 0
            assert db.execute("SELECT COUNT(*) FROM memories WHERE memory_type='failure_lesson' AND status='candidate'").fetchone()[0] == 1
            assert db.execute("SELECT COUNT(*) FROM memory_generation_jobs").fetchone()[0] == 0
    finally:
        host.close()


@pytest.mark.parametrize("error,expected", [(RuntimeError("solver failed"), "failed"),
                                            (TimeoutError("solver timeout"), "timed_out")])
def test_terminal_failure_classes_keep_positive_memory_empty(tmp_path, monkeypatch, error, expected):
    host, root, inputs = host_setup(tmp_path)
    try:
        from agent_runtime.experiments import ExperimentRunner
        monkeypatch.setattr(ExperimentRunner, "submit", lambda *args, **kwargs: (_ for _ in ()).throw(error))
        result = host.run_scene_task("failure", "scene1_1.json", inputs, root / "output", mode="rethink")
        assert result.task["status"] == expected
        with sqlite3.connect(root / "knowledge.sqlite3") as db:
            assert db.execute("SELECT status FROM scene_runs WHERE scene_run_id=?",
                              (result.task["task_id"],)).fetchone() == (expected,)
            assert db.execute("SELECT COUNT(*) FROM memory_generation_jobs").fetchone()[0] == 0
    finally:
        host.close()


def test_cancelled_task_archives_without_memory(tmp_path):
    host, root, inputs = host_setup(tmp_path)
    try:
        host.scene_tasks.enqueue("cancelled")
        host.scene_tasks.cancel("cancelled")
        result = host.run_scene_task("cancelled", "scene1_1.json", inputs, root / "output", mode="rethink")
        assert result.task["status"] == "cancelled"
        with sqlite3.connect(root / "knowledge.sqlite3") as db:
            assert db.execute("SELECT status FROM scene_runs WHERE scene_run_id=?",
                              (result.task["task_id"],)).fetchone() == ("cancelled",)
            assert db.execute("SELECT COUNT(*) FROM memories WHERE summary_method='reflection_derived'").fetchone()[0] == 0
            assert db.execute("SELECT COUNT(*) FROM memories WHERE memory_type='failure_lesson'").fetchone()[0] == 0
    finally:
        host.close()


def test_running_journal_becomes_interrupted_on_restart(tmp_path):
    host, root, _ = host_setup(tmp_path)
    session_id = host.sessions.session.session_id
    host.sessions.session.record_application_event("scene_task", {
        "task_id": "interrupted-task", "filename": "scene1_1.json", "mode": "rethink", "status": "running"})
    host.close()
    restored = RuntimeHost(root)
    try:
        assert restored.open_session(session_id)
        with sqlite3.connect(root / "knowledge.sqlite3") as db:
            assert db.execute("SELECT status FROM scene_runs WHERE scene_run_id=?",
                              ("interrupted-task",)).fetchone() == ("interrupted",)
            assert db.execute("SELECT COUNT(*) FROM memories WHERE summary_method='reflection_derived'").fetchone()[0] == 0
            assert db.execute("SELECT COUNT(*) FROM memories WHERE memory_type='failure_lesson' AND status='candidate'").fetchone()[0] == 1
    finally:
        restored.close()


def test_memory_reference_requires_presented_profile_and_real_scene():
    trace = KnowledgeUsageTrace(Session(), "new-scene", "new-scene", "digest")
    memory = {"memory_id": "source-memory", "memory_version": 2, "status": "candidate",
              "candidate_strategy_profile": {"strategy_id": "marginal_greedy", "config_id": "default"},
              "source_scene_run_id": "old-scene", "evidence_refs": [["raw_document", "source"]],
              "transferability_verified": False}
    trace.present_memories([memory])
    assert trace.summary()["presented_memory_count"] == 1
    with pytest.raises(ValueError, match="presented matching"):
        trace.validate_memory("source-memory", 3, "marginal_greedy", "default")
    with pytest.raises(ValueError, match="presented matching"):
        trace.validate_memory("source-memory", 2, "marginal_greedy", "reverse")
    trace.validate_memory("source-memory", 2, "marginal_greedy", "default")
    record = ExperimentRecord("new-experiment", "marginal_greedy", "default", "1", 0, 30,
                              "digest", "new-scene", "completed", 1.0, 1.0, True,
                              {"expected_value": 5.0}, None, "ref", "digest")
    trace.link_memory("source-memory", 2, "marginal_greedy", "default", record)
    assert trace.summary()["memory_linked_experiment_count"] == 1
    assert all(event.payload["relation_id"] is None for event in trace.session.journal)
    trace.finalize_memories()
    assert not any(event.event_type == "application_memory_knowledge_ignored"
                   for event in trace.session.journal)


def test_terminal_error_redacts_secret_material():
    info = _safe_task_error(ValueError("Authorization: Bearer private-secret; api_key=sk-abcdefghi"))
    assert info["type"] == "ValueError"
    assert "private-secret" not in info["message"]
    assert "sk-abcdefghi" not in info["message"]
    assert info["details"] == {}


class ReflectionProvider(PipelineFakeProvider):
    def __init__(self, *, invalid_effect=False):
        super().__init__()
        self.invalid_effect = invalid_effect
        self.stage = 0
        self.candidate_id = None
        self.polls = 0
        self.prompt = None
        self.memory_source = None

    def stream(self, request, on_text_delta, on_reasoning_delta=None):
        if not request.tools:
            return super().stream(request, on_text_delta, on_reasoning_delta)
        self.calls.append(request)
        if self.prompt is None:
            user = next(message for message in reversed(request.messages) if message.role == "user"
                        and message.content and message.content.lstrip().startswith("{"))
            self.prompt = __import__("json").loads(user.content)
        prompt = self.prompt
        if self.stage == 0:
            self.stage = 1
            experiences = prompt.get("prior_knowledge", {}).get("experiences", [])
            if experiences:
                self.memory_source = experiences[0]
                profile = self.memory_source["candidate_strategy_profile"]
                return LLMResponse(None, tool_calls=(ToolCall("candidate", "experiment_run", {
                    "strategy_id": profile["strategy_id"], "config_id": profile["config_id"],
                    "source_memory_id": self.memory_source["memory_id"],
                    "source_memory_version": self.memory_source["memory_version"]}),))
            return LLMResponse(None, tool_calls=(ToolCall("candidate", "experiment_run", {
                "strategy_id": "marginal_greedy", "config_id": "reverse"}),))
        tool = next(message for message in reversed(request.messages) if message.role == "tool")
        output = __import__("json").loads(tool.content).get("output", {})
        if self.stage == 1:
            self.candidate_id = output["experiment_id"]
            self.stage = 2
        if self.stage == 2:
            if output.get("status") == "completed" and output.get("metrics"):
                candidate = output["metrics"]["expected_value"]
                baseline = prompt["baseline"]["metrics"]["expected_value"]
                effect = "improved" if candidate > baseline else "regressed" if candidate < baseline else "unchanged"
                if self.invalid_effect:
                    effect = "unchanged" if effect != "unchanged" else "improved"
                self.stage = 3
                return LLMResponse(None, tool_calls=(ToolCall("reflection", "reflection_propose", {
                    "hypothesis": "A different profile may change expected value",
                    "conclusion": "The local comparison measures the profile effect",
                    "reference_experiment_id": prompt["baseline"]["experiment_id"],
                    "experiment_id": self.candidate_id,
                    "expected_value_effect": effect}),))
            self.polls += 1
            assert self.polls < 5, output
            time.sleep(1)
            return LLMResponse(None, tool_calls=(ToolCall(f"get-{self.polls}", "experiment_get", {
                "experiment_id": self.candidate_id}),))
        return LLMResponse("Done")


def test_runtime_terminal_archive_generates_candidate_memory(tmp_path):
    host, root, inputs = host_setup(tmp_path)
    try:
        plane = host.planes.ensure(host.sessions)
        provider = ReflectionProvider()
        plane.provider = provider
        plane.agent._provider = provider
        plane.agent._context._provider = provider
        result = host.run_scene_task("reflect", "scene1_1.json", inputs, root / "output", mode="rethink")
        assert result.task["status"] == "completed", result.task.get("error")
        assert host.memory_lifecycle.drain() == ()
        with sqlite3.connect(root / "knowledge.sqlite3") as db:
            assert db.execute("SELECT COUNT(*) FROM reflections WHERE version IS NOT NULL").fetchone()[0] == 1
            assert db.execute("SELECT COUNT(*) FROM memory_generation_jobs WHERE status='completed'").fetchone()[0] == 1
            assert db.execute("SELECT COUNT(*) FROM memories WHERE summary_method='reflection_derived'").fetchone()[0] == 1
            assert db.execute("PRAGMA foreign_key_check").fetchall() == []
        assert not any(call.system_prompt.startswith("# RADE 长期经验") for call in provider.calls)
    finally:
        host.close()


def test_memory_generation_does_not_delay_committed_scene_return(tmp_path, monkeypatch):
    host, root, inputs = host_setup(tmp_path)
    entered, release = Event(), Event()
    original = MemoryGenerationService.process

    def delayed(self, *args, **kwargs):
        entered.set()
        assert release.wait(10)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(MemoryGenerationService, "process", delayed)
    try:
        plane = host.planes.ensure(host.sessions)
        provider = ReflectionProvider()
        plane.provider = provider
        plane.agent._provider = provider
        plane.agent._context._provider = provider
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(host.run_scene_task, "reflect", "scene1_1.json",
                                 inputs, root / "output", mode="rethink")
            try:
                assert entered.wait(10)
                result = future.result(timeout=2)
                assert result.task["status"] == "completed"
            finally:
                release.set()
        assert host.memory_lifecycle.drain() == ()
    finally:
        release.set()
        host.close()


def test_rejected_reflection_never_schedules_memory(tmp_path):
    host, root, inputs = host_setup(tmp_path)
    try:
        plane = host.planes.ensure(host.sessions)
        provider = ReflectionProvider(invalid_effect=True)
        plane.provider = provider
        plane.agent._provider = provider
        plane.agent._context._provider = provider
        result = host.run_scene_task("reflect", "scene1_1.json", inputs, root / "output", mode="rethink")
        assert result.task["status"] == "completed", result.task.get("error")
        with sqlite3.connect(root / "knowledge.sqlite3") as db:
            assert db.execute("SELECT COUNT(*) FROM reflections WHERE version IS NOT NULL").fetchone()[0] == 0
            assert db.execute("SELECT COUNT(*) FROM memory_generation_jobs").fetchone()[0] == 0
            assert db.execute("SELECT COUNT(*) FROM memories").fetchone()[0] == 0
    finally:
        host.close()


def test_two_scene_runtime_retrieves_and_uses_memory_without_promoting_it(tmp_path):
    host, root, inputs = host_setup(tmp_path)
    try:
        plane = host.planes.ensure(host.sessions)
        first_provider = ReflectionProvider()
        plane.provider = first_provider
        plane.agent._provider = first_provider
        plane.agent._context._provider = first_provider
        first = host.run_scene_task("first", "scene1_1.json", inputs, root / "output", mode="rethink")
        assert first.task["status"] == "completed", first.task.get("error")
        (inputs / "scene1_2.json").write_text('{"P":[[0.6,0],[0.4,0.9]],"v":[11,4]}', encoding="utf-8")
        second_provider = ReflectionProvider()
        plane.provider = second_provider
        plane.agent._provider = second_provider
        plane.agent._context._provider = second_provider
        second = host.run_scene_task("second", "scene1_2.json", inputs, root / "output", mode="rethink")
        assert second.task["status"] == "completed", second.task.get("error")
        assert host.memory_lifecycle.drain() == ()
        assert second_provider.memory_source is not None
        assert second_provider.memory_source["status"] == "candidate"
        events = [event for event in host.sessions.session.journal
                  if event.event_type == "application_memory_knowledge_referenced"
                  and event.payload.get("scene_run_id") == second.task["task_id"]]
        assert len(events) == 1
        assert events[0].payload["source_memory_id"] == second_provider.memory_source["memory_id"]
        assert events[0].payload["source_memory_version"] == second_provider.memory_source["memory_version"]
        assert events[0].payload["relation_id"] is None
        with sqlite3.connect(root / "knowledge.sqlite3") as db:
            assert db.execute("SELECT COUNT(*) FROM memories WHERE summary_method='reflection_derived'").fetchone()[0] == 2
            assert db.execute("SELECT COUNT(*) FROM memory_generation_jobs WHERE status='completed'").fetchone()[0] == 2
            assert db.execute("SELECT COUNT(*) FROM memory_evolution_links WHERE relation_type='merged_into'").fetchone()[0] == 1
        (inputs / "scene1_3.json").write_text('{"P":[[0.7,0.1],[0.3,0.8]],"v":[12,5]}', encoding="utf-8")
        third_provider = PipelineFakeProvider()
        plane.provider = third_provider
        plane.agent._provider = third_provider
        plane.agent._context._provider = third_provider
        third = host.run_scene_task("third", "scene1_3.json", inputs, root / "output", mode="rethink")
        assert third.task["status"] == "completed", third.task.get("error")
        assert any(event.event_type == "application_memory_knowledge_ignored"
                   and event.payload.get("scene_run_id") == third.task["task_id"]
                   for event in host.sessions.session.journal)
    finally:
        host.close()


def test_restart_replays_terminal_archive_and_generation(tmp_path):
    host, root, inputs = host_setup(tmp_path)
    session_id = host.sessions.session.session_id
    try:
        plane = host.planes.ensure(host.sessions)
        provider = ReflectionProvider()
        plane.provider = provider
        plane.agent._provider = provider
        plane.agent._context._provider = provider
        host.scene_tasks._post_completed = None  # simulate crash after terminal journal commit
        result = host.run_scene_task("first", "scene1_1.json", inputs, root / "output", mode="rethink")
        assert result.task["status"] == "completed", result.task.get("error")
        with sqlite3.connect(root / "knowledge.sqlite3") as db:
            assert db.execute("SELECT name FROM sqlite_master WHERE name='scene_runs'").fetchone() is None
    finally:
        host.close()
    restored = RuntimeHost(root)
    try:
        assert restored.open_session(session_id)
        with sqlite3.connect(root / "knowledge.sqlite3") as db:
            assert db.execute("SELECT status FROM scene_runs WHERE scene_run_id=?",
                              (result.task["task_id"],)).fetchone() == ("completed",)
            assert db.execute("SELECT COUNT(*) FROM memory_generation_jobs WHERE status='completed'").fetchone()[0] == 1
            assert db.execute("SELECT COUNT(*) FROM memories WHERE summary_method='reflection_derived'").fetchone()[0] == 1
        assert restored.memory_lifecycle.recover(restored.sessions.session, restored.sessions.files) == ()
    finally:
        restored.close()


def test_governance_flag_prevents_runtime_memory_presentation(tmp_path):
    host, root, inputs = host_setup(tmp_path)
    try:
        plane = host.planes.ensure(host.sessions)
        provider = ReflectionProvider()
        plane.provider = provider
        plane.agent._provider = provider
        plane.agent._context._provider = provider
        first = host.run_scene_task("first", "scene1_1.json", inputs, root / "output", mode="rethink")
        assert first.task["status"] == "completed", first.task.get("error")
        assert host.memory_lifecycle.drain() == ()
        with sqlite3.connect(root / "knowledge.sqlite3") as db:
            memory_id = db.execute("SELECT memory_id FROM memories WHERE summary_method='reflection_derived'").fetchone()[0]
        _flag_review(root / "knowledge.sqlite3", memory_id)
        (inputs / "scene1_2.json").write_text('{"P":[[0.6,0],[0.4,0.9]],"v":[11,4]}', encoding="utf-8")
        second_provider = ReflectionProvider()
        plane.provider = second_provider
        plane.agent._provider = second_provider
        plane.agent._context._provider = second_provider
        second = host.run_scene_task("second", "scene1_2.json", inputs, root / "output", mode="rethink")
        assert second.task["status"] == "completed", second.task.get("error")
        assert host.memory_lifecycle.drain() == ()
        assert second_provider.memory_source is None
        assert not any(event.event_type == "application_memory_knowledge_presented"
                       and event.payload.get("scene_run_id") == second.task["task_id"]
                       for event in host.sessions.session.journal)
    finally:
        host.close()
