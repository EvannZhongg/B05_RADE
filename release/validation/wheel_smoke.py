"""Run the installed 4F wheel through Runtime and the full SQLite graph path."""

import json
import sqlite3
import sys
import tempfile
from pathlib import Path

root = Path(__file__).resolve().parents[3]
source = root / "B05_RADE-main"
sys.path.insert(0, str(root / "isolated"))
sys.path.insert(1, str(source / "tests"))
sys.path.insert(2, str(source))

import agent_runtime
import rade_memory
from rade_memory import (GraphService, GraphWriter, GraphValidator, GraphExtractor,
                         load_graph_input, validate_graph_evidence, MemorySummarizer)
from agent_runtime.graph_integration import GraphIntegration
from test_graph_runtime_integration import host_setup, attach_fake_provider

assert Path(agent_runtime.__file__).resolve().is_relative_to(root / "isolated")
assert Path(rade_memory.__file__).resolve().is_relative_to(root / "isolated")
assert all((GraphService, GraphWriter, GraphValidator, GraphExtractor,
            load_graph_input, validate_graph_evidence, MemorySummarizer, GraphIntegration))

with tempfile.TemporaryDirectory(dir=root, ignore_cleanup_errors=True) as temporary:
    host, config, inputs = host_setup(
        Path(temporary), graph={"enabled": True, "auto_archive": True, "auto_build": True})
    provider = attach_fake_provider(host)
    try:
        outcome = host.run_scene_task("installed-wheel", "scene1_1.json", inputs,
                                      config / "output", mode="rethink")
        assert outcome.task["status"] == "completed" and outcome.runtime_warnings == ()
        output = Path(outcome.task["output_path"])
        before = output.read_bytes()
        assert json.loads(before) == {"allocation": [0, 1]}
        assert host.graph.last_result.status == "completed"
        assert host.graph.last_result.observed_count >= 1
        assert host.graph.last_result.hypothesis_count >= 1
        assert host.query_graph(scene_digest=outcome.task["scene_digest"])
        assert output.read_bytes() == before
        with sqlite3.connect(config / "knowledge.sqlite3") as db:
            assert db.execute("SELECT COUNT(*) FROM graph_relations").fetchone()[0] >= 2
            assert db.execute("PRAGMA foreign_key_check").fetchall() == []
        print("installed wheel Runtime -> Collector -> Summarizer -> 4A-4E -> query: PASS")
        print("rade_memory:", rade_memory.__file__)
        print("agent_runtime:", agent_runtime.__file__)
        print("model calls:", len(provider.calls))
    finally:
        host.close()

from rade_memory import GraphServiceError
from rade_memory.graph_writer import _identifier
from test_graph_evidence import archive, tables
from test_graph_validator import with_problem, p_and_c, pipeline, relation

with tempfile.TemporaryDirectory(dir=root, ignore_cleanup_errors=True) as temporary:
    database = archive.__wrapped__(Path(temporary))
    with_problem(database)
    evidence, extraction, _ = pipeline(database, entities=p_and_c(), relations=[
        relation("p1", "c1", "MAY_BE_CAUSED_BY", ("raw_document", "problem-error"))])
    decision = GraphValidator().validate(evidence, extraction)
    assert len(decision.accepted_relations) == 1
    written = GraphWriter(database).write(evidence, extraction, decision)
    service = GraphService(database)
    try:
        service.query_graph(memory_id="m", include_hypotheses=True)
    except GraphServiceError as error:
        assert str(error) == "graph_provenance_unverifiable"
    else:
        raise AssertionError("unrecoverable LLM entity provenance was trusted")
    relation_id = written.relation_ids[0]
    with sqlite3.connect(database) as db:
        db.execute("INSERT INTO knowledge_evidence VALUES (?,?,?,?,?,?,?)", (
            _identifier("evidence", "graph_relation", relation_id, "interaction_event", "submitted"),
            "graph_relation", relation_id, "interaction_event", "submitted", None,
            "2026-01-01T00:00:00Z"))
    before = tables(database)
    try:
        service.query_graph(memory_id="m", include_hypotheses=True)
    except GraphServiceError as error:
        assert str(error) == "graph_provenance_unverifiable"
    else:
        raise AssertionError("polluted causal relation was trusted")
    assert tables(database) == before
    print("installed wheel causal provenance fail-closed and read-only: PASS")
