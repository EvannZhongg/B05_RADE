"""Real RuntimeHost/SceneTaskRunner paths with opt-in graph processing."""

import json
import sqlite3
from pathlib import Path

import pytest

from agent_core.turn_control import AgentCancelled
from agent_runtime.graph_integration import load_graph_pipeline_config
from agent_runtime.host import RuntimeHost
from rade_memory import GraphPipelineResult, GovernanceWriteService
from rade_memory.migrations import current_schema_version
from tests.bridge_fixtures import open_session_message
from test_graph_service import PipelineFakeProvider


def host_setup(tmp_path, *, graph=None):
    root = tmp_path.resolve()
    root.mkdir(parents=True, exist_ok=True)
    open_session_message(root)
    inputs = root / "input"
    inputs.mkdir(exist_ok=True)
    (inputs / "scene1_1.json").write_text('{"P":[[0.5,0],[0.5,1]],"v":[10,3]}', encoding="utf-8")
    if graph is not None:
        (root / "graph_pipeline.json").write_text(json.dumps(graph), encoding="utf-8")
    host = RuntimeHost(root)
    host.open_session()
    return host, root, inputs


def attach_fake_provider(host):
    plane = host.planes.ensure(host.sessions)
    fake = PipelineFakeProvider()
    plane.provider = fake
    plane.agent._provider = fake
    plane.agent._context._provider = fake
    return fake


def test_default_off_keeps_original_norethink_output_and_no_graph_database(tmp_path):
    host, root, inputs = host_setup(tmp_path)
    try:
        assert load_graph_pipeline_config(root).enabled is False
        result = host.run_scene_task("baseline", "scene1_1.json", inputs, root / "output", mode="norethink")
        assert result.task["status"] == "completed" and result.runtime_warnings == ()
        assert json.loads(Path(result.task["output_path"]).read_text(encoding="utf-8")) == {"allocation": [0, 1]}
        assert not (root / "knowledge.sqlite3").exists()
        with pytest.raises(RuntimeError, match="disabled"):
            host.query_graph()
    finally:
        host.close()


def test_opt_in_norethink_archives_only_after_output_and_terminal(tmp_path):
    host, root, inputs = host_setup(tmp_path, graph={"enabled": True, "auto_archive": True,
                                                "auto_build": True})
    try:
        result = host.run_scene_task("baseline", "scene1_1.json", inputs, root / "output", mode="norethink")
        assert result.task["status"] == "completed"
        assert Path(result.task["output_path"]).is_file()
        assert current_schema_version(root / "knowledge.sqlite3") == 4
        with sqlite3.connect(root / "knowledge.sqlite3") as db:
            row = db.execute("SELECT status,mode,final_expected_value FROM scene_runs WHERE scene_run_id=?",
                             (result.task["task_id"],)).fetchone()
            assert row == ("completed", "norethink", result.task["expected_value"])
            assert db.execute("SELECT COUNT(*) FROM memories").fetchone()[0] == 0
            assert db.execute("SELECT COUNT(*) FROM graph_relations").fetchone()[0] == 0
            assert db.execute("SELECT COUNT(*) FROM raw_documents WHERE document_type='final_result'").fetchone()[0] == 1
        assert host.graph.last_result is None
    finally:
        host.close()


def test_real_rethink_runtime_experiment_to_graph_query(tmp_path):
    host, root, inputs = host_setup(tmp_path, graph={"enabled": True, "auto_archive": True,
                                                "auto_build": True})
    fake = attach_fake_provider(host)
    try:
        result = host.run_scene_task("reflect", "scene1_1.json", inputs, root / "output", mode="rethink")
        assert result.task["status"] == "completed", result.task
        assert result.runtime_warnings == (), result.runtime_warnings
        output_path = Path(result.task["output_path"])
        original_output = output_path.read_bytes()
        assert json.loads(original_output) == {"allocation": [0, 1]}
        assert result.task["expected_value"] == 8.0
        assert host.graph.last_result is not None
        assert host.graph.last_result.status == "completed"
        assert host.graph.last_result.observed_count >= 1
        assert host.graph.last_result.hypothesis_count >= 1
        GovernanceWriteService(root / "knowledge.sqlite3").initialize()
        observed = host.query_graph(scene_digest=result.task["scene_digest"])
        assert observed and all(item.status == "observed" for item in observed)
        all_relations = host.query_graph(scene_digest=result.task["scene_digest"],
                                         include_hypotheses=True)
        assert any(item.status == "hypothesis" and item.status_note for item in all_relations)
        assert output_path.read_bytes() == original_output
        with sqlite3.connect(root / "knowledge.sqlite3") as db:
            assert db.execute("SELECT status,selected_experiment_id FROM scene_runs WHERE scene_run_id=?",
                              (result.task["task_id"],)).fetchone() == (
                                  "completed", result.task["experiment_id"])
            assert db.execute("SELECT COUNT(*) FROM graph_relations").fetchone()[0] >= 2
            assert db.execute("PRAGMA foreign_key_check").fetchall() == []
        assert sum(request.system_prompt.startswith("You are the RADE knowledge graph") for request in fake.calls) >= 1
    finally:
        host.close()


def test_graph_failure_does_not_change_committed_competition_result(tmp_path):
    host, root, inputs = host_setup(tmp_path, graph={"enabled": True, "auto_archive": True,
                                                "auto_build": True})
    fake = attach_fake_provider(host)
    fake.fail_summary = True
    try:
        result = host.run_scene_task("reflect", "scene1_1.json", inputs, root / "output", mode="rethink")
        assert result.task["status"] == "completed"
        output = Path(result.task["output_path"])
        assert output.is_file() and json.loads(output.read_text(encoding="utf-8")) == {"allocation": [0, 1]}
        assert result.task["expected_value"] == 8.0
        assert host.graph.last_result is not None and host.graph.last_result.status == "failed"
        with sqlite3.connect(root / "knowledge.sqlite3") as db:
            assert db.execute("SELECT status FROM scene_runs WHERE scene_run_id=?",
                              (result.task["task_id"],)).fetchone()[0] == "completed"
            assert db.execute("SELECT COUNT(*) FROM graph_relations").fetchone()[0] == 0
    finally:
        host.close()


def test_invalid_graph_config_after_terminal_is_isolated(tmp_path):
    host, root, inputs = host_setup(tmp_path, graph={"enabled": True, "auto_archive": False,
                                                "auto_build": True})
    try:
        result = host.run_scene_task("baseline", "scene1_1.json", inputs, root / "output", mode="norethink")
        assert result.task["status"] == "completed"
        assert result.runtime_warnings == ("Graph post-processing failed; scene result remains completed",)
        assert Path(result.task["output_path"]).is_file()
    finally:
        host.close()


def test_post_processing_error_clears_previous_graph_result(tmp_path):
    host, root, inputs = host_setup(tmp_path, graph={"enabled": True, "auto_archive": True})
    host.graph.last_result = GraphPipelineResult("earlier-task", "completed")
    (root / "graph_pipeline.json").write_text('{"auto_build": true}', encoding="utf-8")
    try:
        result = host.run_scene_task("next", "scene1_1.json", inputs, root / "output", mode="norethink")
        assert result.task["status"] == "completed"
        assert result.runtime_warnings == ("Graph post-processing failed; scene result remains completed",)
        assert host.graph.last_result is None
        assert Path(result.task["output_path"]).is_file()
    finally:
        host.close()


def test_explicit_graph_build_after_runtime_archive(tmp_path):
    host, root, inputs = host_setup(tmp_path, graph={"enabled": True, "auto_archive": True,
                                                "auto_build": False})
    fake = attach_fake_provider(host)
    try:
        result = host.run_scene_task("reflect", "scene1_1.json", inputs, root / "output", mode="rethink")
        assert result.task["status"] == "completed"
        assert host.graph.last_result is None
        with sqlite3.connect(root / "knowledge.sqlite3") as db:
            assert db.execute("SELECT COUNT(*) FROM graph_relations").fetchone()[0] == 0
        built = host.build_scene_graph(result.task["task_id"], fake)
        assert built.status == "completed" and built.observed_count >= 1
        GovernanceWriteService(root / "knowledge.sqlite3").initialize()
        assert len(host.query_graph(scene_digest=result.task["scene_digest"])) >= 1
    finally:
        host.close()


def test_two_tasks_in_one_session_keep_separate_journal_ownership(tmp_path):
    host, root, inputs = host_setup(tmp_path, graph={"enabled": True, "auto_archive": True,
                                                "auto_build": False})
    try:
        first = host.run_scene_task("one", "scene1_1.json", inputs, root / "output", mode="norethink")
        second = host.run_scene_task("two", "scene1_1.json", inputs, root / "output", mode="norethink")
        assert first.task["task_id"] != second.task["task_id"]
        assert first.task["status"] == second.task["status"] == "completed"
        with sqlite3.connect(root / "knowledge.sqlite3") as db:
            runs = db.execute("SELECT scene_run_id,session_id FROM scene_runs ORDER BY scene_run_id").fetchall()
            assert len(runs) == 2 and len({row[1] for row in runs}) == 1
            for task in (first.task, second.task):
                count = db.execute("SELECT COUNT(*) FROM interaction_events WHERE scene_run_id=?",
                                   (task["task_id"],)).fetchone()[0]
                assert count >= 3
    finally:
        host.close()


def test_restored_session_does_not_reassign_older_task_events(tmp_path):
    host, root, inputs = host_setup(tmp_path, graph={"enabled": True, "auto_archive": True,
                                                "auto_build": False})
    try:
        first = host.run_scene_task("before-restart", "scene1_1.json", inputs, root / "output",
                                    mode="norethink")
        session_id = host.sessions.session.session_id
        assert first.task["status"] == "completed"
        with sqlite3.connect(root / "knowledge.sqlite3") as db:
            first_count = db.execute("SELECT COUNT(*) FROM interaction_events WHERE scene_run_id=?",
                                     (first.task["task_id"],)).fetchone()[0]
            assert first_count > 0
    finally:
        host.close()

    (inputs / "scene1_2.json").write_bytes((inputs / "scene1_1.json").read_bytes())
    restored = RuntimeHost(root)
    try:
        assert restored.open_session(session_id) is True
        second = restored.run_scene_task("after-restart", "scene1_2.json", inputs, root / "output",
                                         mode="norethink")
        assert second.task["status"] == "completed"
        assert second.task["task_id"] != first.task["task_id"]
        with sqlite3.connect(root / "knowledge.sqlite3") as db:
            assert db.execute("SELECT COUNT(*) FROM interaction_events WHERE scene_run_id=?",
                              (first.task["task_id"],)).fetchone()[0] == first_count
            assert db.execute("SELECT COUNT(*) FROM interaction_events WHERE scene_run_id=?",
                              (second.task["task_id"],)).fetchone()[0] > 0
            assert db.execute("SELECT COUNT(*) FROM scene_runs WHERE session_id=?",
                              (session_id,)).fetchone()[0] == 2
    finally:
        restored.close()


def test_same_scene_output_is_identical_with_graph_disabled_or_enabled(tmp_path):
    results = []
    for name, graph in (("off", None), ("on", {"enabled": True, "auto_archive": True,
                                                "auto_build": True})):
        host, root, inputs = host_setup(tmp_path / name, graph=graph)
        try:
            task = host.run_scene_task("baseline", "scene1_1.json", inputs, root / "output",
                                       mode="norethink").task
            results.append((Path(task["output_path"]).read_bytes(), task["expected_value"]))
        finally:
            host.close()
    assert results[0] == results[1]


def test_runtime_close_cancels_future_graph_processing(tmp_path):
    host, root, _ = host_setup(tmp_path, graph={"enabled": True, "auto_archive": True,
                                              "auto_build": False})
    host.close()
    with pytest.raises(AgentCancelled):
        host.graph.build_scene_graph("future-run", PipelineFakeProvider())
