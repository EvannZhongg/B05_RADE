"""7D recovery and failure facts use the real Journal and SQLite path."""

import hashlib
import json
import sqlite3
import subprocess
import sys
from types import SimpleNamespace

from agent_core.session import Session
from agent_runtime.knowledge_tools import KnowledgeQueryTool
from agent_runtime.memory_config import load_memory_pipeline_config
from agent_runtime.scene_task_runner import latest_scene_task
from agent_runtime.scene_tool import SceneToolContext
from agent_runtime.scene_input import SceneInput
from rade_memory.failure_experience import FailureExperienceService
from rade_memory.memory_generation import MemoryGenerationService
from rade_memory import GovernanceWriteService
from rade_tasks.scene import SceneState
from test_graph_runtime_integration import host_setup
from test_graph_evidence import archive, put_event
from test_7a1_reflection_derived import complete_archive


def test_commit_intent_requires_matching_output(tmp_path):
    session = Session("recovery")
    output = tmp_path / "output" / "rethink" / "scene.json"
    output.parent.mkdir(parents=True)
    running = {"task_id": "task-1", "status": "running", "mode": "rethink"}
    completed = {**running, "status": "completed", "filename": "scene.json",
                 "output_path": str(output), "experiment_id": "experiment-1"}
    data = b'{"allocation":[]}'
    session.record_application_event("scene_task", running)
    session.record_application_event("scene_commit_intent", {
        "task_id": "task-1", "task": completed,
        "output_sha256": hashlib.sha256(data).hexdigest(),
    })
    assert latest_scene_task(session, recover=True)["status"] == "interrupted"
    output.write_bytes(data)
    assert latest_scene_task(session, recover=True) == completed
    output.write_bytes(b"tampered")
    assert latest_scene_task(session, recover=True)["status"] == "interrupted"


def test_real_process_exit_after_output_recovers_terminal_and_sqlite(tmp_path):
    root = tmp_path.resolve()
    program = """
import os
from pathlib import Path
from agent_runtime.config import initialize_config_directory
from agent_runtime.host import RuntimeHost
import agent_runtime.scene_task_runner as runner
root = Path(os.environ['RADE_TEST_ROOT'])
initialize_config_directory(root)
inputs = root / 'inputs'
inputs.mkdir()
(inputs / 'scene1_1.json').write_text('{"P":[[0.5,0],[0.5,1]],"v":[10,3]}', encoding='utf-8')
host = RuntimeHost(root)
host.open_session()
original = runner.atomic_write_bytes
def interrupt(path, data):
    original(path, data)
    os._exit(71)
runner.atomic_write_bytes = interrupt
outcome = host.run_scene_task('turn', 'scene1_1.json', inputs, root / 'output', mode='norethink')
print(outcome.task, flush=True)
"""
    import os
    env = {**os.environ, "RADE_TEST_ROOT": str(root)}
    result = subprocess.run([sys.executable, "-c", program], env=env,
                            capture_output=True, text=True, timeout=40)
    assert result.returncode == 71, result.stderr + result.stdout
    assert (root / "output" / "norethink" / "scene1_1.json").is_file()
    from agent_runtime.host import RuntimeHost
    host = RuntimeHost(root)
    try:
        assert host.open_session() is False
        with sqlite3.connect(root / "knowledge.sqlite3") as db:
            assert db.execute("SELECT COUNT(*) FROM scene_runs WHERE status='completed'").fetchone()[0] == 1
            assert db.execute("SELECT COUNT(*) FROM raw_documents WHERE document_type='final_result'").fetchone()[0] == 1
    finally:
        host.close()


def test_real_process_exit_after_source_checkpoint_archives_interruption(tmp_path):
    root = tmp_path.resolve()
    program = """
import os
from pathlib import Path
from agent_runtime.config import initialize_config_directory
from agent_runtime.host import RuntimeHost
from agent_core.session import Session
root = Path(os.environ['RADE_TEST_ROOT'])
initialize_config_directory(root)
inputs = root / 'inputs'
inputs.mkdir()
(inputs / 'scene1_1.json').write_text('{"P":[[0.5,0],[0.5,1]],"v":[10,3]}', encoding='utf-8')
host = RuntimeHost(root)
host.open_session()
original = Session.record_application_event
def interrupt(self, name, payload):
    original(self, name, payload)
    if name == 'scene_task' and payload.get('status') == 'running' and payload.get('scene_digest'):
        os._exit(72)
Session.record_application_event = interrupt
host.run_scene_task('turn', 'scene1_1.json', inputs, root / 'output', mode='norethink')
"""
    import os
    result = subprocess.run([sys.executable, "-c", program],
                            env={**os.environ, "RADE_TEST_ROOT": str(root)},
                            capture_output=True, text=True, timeout=40)
    assert result.returncode == 72, result.stderr + result.stdout
    assert not (root / "output" / "norethink" / "scene1_1.json").exists()
    from agent_runtime.host import RuntimeHost
    host = RuntimeHost(root)
    try:
        assert host.open_session() is False
        with sqlite3.connect(root / "knowledge.sqlite3") as db:
            assert db.execute("SELECT COUNT(*) FROM scene_runs WHERE status='interrupted'").fetchone()[0] == 1
            assert db.execute("SELECT COUNT(*) FROM raw_documents WHERE document_type='scene'").fetchone()[0] == 1
            assert db.execute("SELECT COUNT(*) FROM memories WHERE status='validated'").fetchone()[0] == 0
    finally:
        host.close()


def test_failure_candidate_recovers_after_archive_process_exit(tmp_path):
    root = tmp_path.resolve()
    program = """
import os
from pathlib import Path
from agent_runtime.config import initialize_config_directory
from agent_runtime.host import RuntimeHost
from agent_runtime.experiments import ExperimentRunner
from rade_memory.failure_experience import FailureExperienceService
root = Path(os.environ['RADE_TEST_ROOT'])
initialize_config_directory(root)
inputs = root / 'inputs'
inputs.mkdir()
(inputs / 'scene1_1.json').write_text('{"P":[[0.5,0],[0.5,1]],"v":[10,3]}', encoding='utf-8')
host = RuntimeHost(root)
host.open_session()
def fail(*args, **kwargs):
    raise RuntimeError('solver failed')
ExperimentRunner.submit = fail
def interrupt(self, scene_run_id):
    os._exit(73)
FailureExperienceService.record = interrupt
host.run_scene_task('turn', 'scene1_1.json', inputs, root / 'output', mode='norethink')
"""
    import os
    result = subprocess.run([sys.executable, "-c", program],
                            env={**os.environ, "RADE_TEST_ROOT": str(root)},
                            capture_output=True, text=True, timeout=40)
    assert result.returncode == 73, result.stderr + result.stdout
    with sqlite3.connect(root / "knowledge.sqlite3") as db:
        assert db.execute("SELECT COUNT(*) FROM scene_runs WHERE status='failed'").fetchone()[0] == 1
        assert db.execute("SELECT COUNT(*) FROM memories").fetchone()[0] == 0
    from agent_runtime.host import RuntimeHost
    host = RuntimeHost(root)
    try:
        assert host.open_session() is False
        assert len(FailureExperienceService(root / "knowledge.sqlite3").query()) == 1
        assert host.memory_lifecycle.recover_other_sessions(host.sessions.store,
                                                              host.sessions.session.session_id) == ()
        assert len(FailureExperienceService(root / "knowledge.sqlite3").query()) == 1
    finally:
        host.close()


def test_failure_fact_is_idempotent_and_never_verified(tmp_path, monkeypatch):
    host, root, inputs = host_setup(tmp_path)
    try:
        from agent_runtime.experiments import ExperimentRunner
        def fail(*_args, **_kwargs):
            raise RuntimeError("synthetic solver failure")
        monkeypatch.setattr(ExperimentRunner, "submit", fail)
        outcome = host.run_scene_task("failure", "scene1_1.json", inputs, root / "output", mode="rethink")
        assert outcome.task["status"] == "failed"
        database = root / "knowledge.sqlite3"
        service = FailureExperienceService(database)
        first = service.record(outcome.task["task_id"])
        assert service.record(outcome.task["task_id"]) == first
        failures = service.query()
        assert len(failures) == 1
        assert failures[0]["memory_id"] == first
        assert failures[0]["cause_verified"] is False
        assert failures[0]["remedy_verified"] is False
        raw = (inputs / "scene1_1.json").read_text(encoding="utf-8")
        scene = SceneInput(raw, SceneState(raw), hashlib.sha256(raw.encode()).hexdigest(),
                           "scene1_1.json", "scene")
        knowledge = SimpleNamespace(_database=database, query=lambda *_a, **_k: [])
        context = SceneToolContext(workspace=None, session=None, scene=scene, knowledge=knowledge)
        tool_result = KnowledgeQueryTool().execute({}, context)
        assert tool_result["failure_experiences"] == list(failures)
        assert tool_result["experiences"] == []
        assert "failure_fact" in tool_result["retrieval"]["sources"]
        with sqlite3.connect(database) as db:
            row = db.execute("SELECT memory_type,status,summary_method,cause,strategy FROM memories").fetchone()
            assert row == ("failure_lesson", "candidate", "deterministic", "", "")
            assert db.execute("SELECT COUNT(*) FROM memory_versions").fetchone()[0] == 1
            assert db.execute("SELECT COUNT(*) FROM knowledge_evidence").fetchone()[0] == 1
            assert db.execute("SELECT COUNT(*) FROM graph_relations").fetchone()[0] == 0
    finally:
        host.close()


def test_failure_fact_rejects_damaged_source(tmp_path, monkeypatch):
    host, root, inputs = host_setup(tmp_path)
    try:
        from agent_runtime.experiments import ExperimentRunner
        monkeypatch.setattr(ExperimentRunner, "submit", lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("failed")))
        outcome = host.run_scene_task("failure", "scene1_1.json", inputs, root / "output", mode="rethink")
        database = root / "knowledge.sqlite3"
        service = FailureExperienceService(database)
        assert service.query()
        with sqlite3.connect(database) as db:
            db.execute("UPDATE raw_documents SET content=? WHERE document_type='error' AND scene_run_id=?",
                       (json.dumps({"type": "OtherError"}), outcome.task["task_id"]))
        assert service.query() == ()
    finally:
        host.close()


def test_failure_candidate_cannot_become_authoritative_graph_claim(tmp_path, monkeypatch):
    host, root, inputs = host_setup(tmp_path)
    try:
        from agent_runtime.experiments import ExperimentRunner
        from rade_memory import GraphService, KnowledgeGovernanceService
        from rade_memory.knowledge_conflict_models import KnowledgeClaimSource
        from test_knowledge_conflict import TwoExperimentProvider
        monkeypatch.setattr(ExperimentRunner, "submit", lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("failed")))
        host.run_scene_task("failure", "scene1_1.json", inputs, root / "output", mode="rethink")
        database = root / "knowledge.sqlite3"
        service = FailureExperienceService(database)
        memory_id = service.query()[0]["memory_id"]
        graph = GraphService(database)
        graph.build_memory_graph(memory_id, TwoExperimentProvider())
        review = KnowledgeGovernanceService(database).review_conflict(
            (KnowledgeClaimSource(memory_id, 1),))
        assert review.verdict == "unverifiable"
        assert "authoritative_reflection_unavailable" in review.reason_codes
        assert service.query()[0]["status"] == "candidate"
    finally:
        host.close()


def test_completed_scene_tool_failure_becomes_separate_candidate(archive):
    GovernanceWriteService(archive).initialize()
    with sqlite3.connect(archive) as db:
        put_event(db, "tool-failure-1", 20, "tool_failed",
                  {"status": "failed", "name": "experiment_get", "error": "temporary failure"})
    service = FailureExperienceService(archive)
    first = service.record_events("run-a")
    assert len(first) == 1
    assert service.record_events("run-a") == first
    facts = service.query()
    assert len(facts) == 1
    assert facts[0]["observed_stage"] == "tool_failed"
    assert facts[0]["evidence_refs"] == [["interaction_event", "tool-failure-1"]]
    assert facts[0]["cause_verified"] is False
    with sqlite3.connect(archive) as db:
        db.execute("UPDATE interaction_events SET payload_json=? WHERE event_id='tool-failure-1'",
                   (json.dumps({"status": "failed", "name": "experiment_get", "error": "changed"}),))
    assert service.query() == ()


def test_structured_query_database_failure_is_explicit(tmp_path):
    raw = '{"P":[[0.6,0.1],[0.2,0.9]],"v":[11,4]}'
    scene = SceneInput(raw, SceneState(raw), hashlib.sha256(raw.encode()).hexdigest(),
                       "scene.json", "scene")
    def locked(_scene, *, limit):
        raise sqlite3.OperationalError("database is locked")
    knowledge = SimpleNamespace(_database=tmp_path / "absent.sqlite3", query=locked)
    context = SceneToolContext(workspace=None, session=None, scene=scene, knowledge=knowledge)
    result = KnowledgeQueryTool().execute({}, context)
    assert result["knowledge"] == []
    assert "structured_knowledge_unavailable" in result["retrieval"]["warnings"]


def test_memory_config_switches_and_shared_database_path(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    (root / "long_term_memory.json").write_text(json.dumps({
        "enabled": False, "database_path": "domain/custom.sqlite3",
        "generation_limit": 4, "recovery_limit": 6,
    }), encoding="utf-8")
    config = load_memory_pipeline_config(root)
    assert config.enabled is False
    assert config.database_path == root / "domain" / "custom.sqlite3"
    assert config.generation_limit == 4
    from agent_runtime.host import RuntimeHost
    host = RuntimeHost(root)
    try:
        assert host.graph.database == host.memory_lifecycle.database
        assert host.graph.database == host.scene_tasks._knowledge._database
        assert host.scene_tasks._graph is None
        assert host.scene_tasks._knowledge_query_enabled is False
        import pytest
        with pytest.raises(RuntimeError, match="deep summary is disabled"):
            host.summarize_scene("absent")
    finally:
        host.close()
    assert not config.database_path.exists()


def test_memory_config_rejects_invalid_dependency_values(tmp_path):
    path = tmp_path / "long_term_memory.json"
    path.write_text('{"recovery_limit": 0}', encoding="utf-8")
    import pytest
    with pytest.raises(ValueError, match="recovery_limit"):
        load_memory_pipeline_config(tmp_path)
    path.write_text('{"query_enabled": "false"}', encoding="utf-8")
    with pytest.raises(ValueError, match="switches"):
        load_memory_pipeline_config(tmp_path)


def test_quick_summary_switch_archives_but_does_not_queue(tmp_path):
    root = tmp_path.resolve()
    from agent_runtime.config import initialize_config_directory
    from agent_runtime.host import RuntimeHost
    from test_7c_memory_generation import ReflectionProvider
    from tests.bridge_fixtures import open_session_message
    open_session_message(root)
    (root / "long_term_memory.json").write_text(json.dumps({
        "quick_summary_enabled": False,
    }), encoding="utf-8")
    inputs = root / "inputs"
    inputs.mkdir()
    (inputs / "scene1_1.json").write_text('{"P":[[0.5,0],[0.5,1]],"v":[10,3]}', encoding="utf-8")
    host = RuntimeHost(root)
    try:
        host.open_session()
        plane = host.planes.ensure(host.sessions)
        provider = ReflectionProvider()
        plane.provider = provider
        plane.agent._provider = provider
        plane.agent._context._provider = provider
        outcome = host.run_scene_task("reflect", "scene1_1.json", inputs, root / "output", mode="rethink")
        assert outcome.task["status"] == "completed", outcome.task.get("error")
        with sqlite3.connect(root / "knowledge.sqlite3") as db:
            assert db.execute("SELECT COUNT(*) FROM raw_documents WHERE document_type='reflection'").fetchone()[0] == 1
            assert db.execute("SELECT COUNT(*) FROM memory_generation_jobs").fetchone()[0] == 0
    finally:
        host.close()


def test_evolution_switch_does_not_block_verified_candidate(complete_archive):
    database, _ = complete_archive
    GovernanceWriteService(database).initialize()
    outcome = MemoryGenerationService(database, evolve=False).process("run-a")
    assert len(outcome) == 1 and outcome[0].status == "completed"
    with sqlite3.connect(database) as db:
        assert db.execute("SELECT COUNT(*) FROM memories WHERE summary_method='reflection_derived'").fetchone()[0] == 1
        assert db.execute("SELECT COUNT(*) FROM memory_evolution_links").fetchone()[0] == 0


def test_generation_time_budget_leaves_work_for_recovery(complete_archive):
    database, _ = complete_archive
    GovernanceWriteService(database).initialize()
    service = MemoryGenerationService(database)
    assert service.process("run-a", time_budget_seconds=1e-9) == ()
    recovered = service.recover_pending(limit=5)
    assert recovered.completed == 1
    assert recovered.remaining == 0


def test_archive_switch_keeps_failure_out_of_domain_database(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    from tests.bridge_fixtures import open_session_message
    from agent_runtime.host import RuntimeHost
    from agent_runtime.experiments import ExperimentRunner
    open_session_message(root)
    (root / "long_term_memory.json").write_text(json.dumps({"archive_enabled": False}), encoding="utf-8")
    inputs = root / "inputs"
    inputs.mkdir()
    (inputs / "scene1_1.json").write_text('{"P":[[0.5,0],[0.5,1]],"v":[10,3]}', encoding="utf-8")
    monkeypatch.setattr(ExperimentRunner, "submit", lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("failed")))
    host = RuntimeHost(root)
    try:
        host.open_session()
        outcome = host.run_scene_task("failure", "scene1_1.json", inputs, root / "output", mode="rethink")
        assert outcome.task["status"] == "failed"
        assert not (root / "knowledge.sqlite3").exists()
    finally:
        host.close()


def test_failure_switch_retains_raw_error_without_candidate(tmp_path, monkeypatch):
    host, root, inputs = host_setup(tmp_path)
    from agent_runtime.experiments import ExperimentRunner
    monkeypatch.setattr(ExperimentRunner, "submit", lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("failed")))
    host.memory_lifecycle.config = __import__("dataclasses").replace(
        host.memory_lifecycle.config, failure_experience_enabled=False)
    try:
        outcome = host.run_scene_task("failure", "scene1_1.json", inputs, root / "output", mode="rethink")
        assert outcome.task["status"] == "failed"
        with sqlite3.connect(root / "knowledge.sqlite3") as db:
            assert db.execute("SELECT COUNT(*) FROM raw_documents WHERE document_type='error'").fetchone()[0] == 1
            assert db.execute("SELECT COUNT(*) FROM memories").fetchone()[0] == 0
    finally:
        host.close()


def test_query_switch_disables_tool_execution(tmp_path):
    raw = '{"P":[[0.6,0.1],[0.2,0.9]],"v":[11,4]}'
    scene = SceneInput(raw, SceneState(raw), hashlib.sha256(raw.encode()).hexdigest(),
                       "scene.json", "scene")
    knowledge = SimpleNamespace(_database=tmp_path / "absent.sqlite3", query=lambda *_a, **_k: [])
    context = SceneToolContext(workspace=None, session=None, scene=scene, knowledge=knowledge,
                               knowledge_query_enabled=False)
    assert not KnowledgeQueryTool().available(context)
    import pytest
    with pytest.raises(RuntimeError, match="query is disabled"):
        KnowledgeQueryTool().execute({}, context)


def test_quick_and_deep_summary_share_source_identity_without_duplicate_authority(complete_archive):
    database, reflection = complete_archive
    from rade_memory import ReflectionDerivedSummarizer, MemorySummarizer
    from test_memory_summarizer import _memory, _provider
    quick = ReflectionDerivedSummarizer().summarize(database, reflection["reflection_id"])
    with sqlite3.connect(database) as db:
        reflection_document_id = db.execute(
            "SELECT document_id FROM raw_documents WHERE document_type='reflection' "
            "AND json_extract(metadata_json,'$.reflection_id')=?",
            (reflection["reflection_id"],),
        ).fetchone()[0]
    deep = MemorySummarizer(_provider(_memory("raw_document", reflection_document_id))).summarize(database, "run-a")
    assert quick.status == deep.status == "completed"
    with sqlite3.connect(database) as db:
        rows = db.execute("SELECT memory_id,summary_method,source_reflection_id,source_scene_run_id "
                          "FROM memories WHERE memory_id IN (?,?)", (*quick.memory_ids, *deep.memory_ids)).fetchall()
        assert len(rows) == 2
        assert {row[1] for row in rows} == {"reflection_derived", "llm_extended"}
        assert {row[2] for row in rows} == {reflection["reflection_id"]}
        assert {row[3] for row in rows} == {"run-a"}
        assert db.execute("SELECT COUNT(DISTINCT subject_id) FROM knowledge_evidence WHERE subject_type='memory' "
                          "AND source_type='raw_document' AND source_id=? AND subject_id IN (?,?)",
                          (reflection_document_id, *quick.memory_ids, *deep.memory_ids)).fetchone()[0] == 2
