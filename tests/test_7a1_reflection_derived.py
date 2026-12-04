"""Real SQLite and original evaluate() coverage for the fast summary path."""

import json
import sqlite3
from hashlib import sha256

import pytest

from rade_memory import GovernanceWriteService, ReflectionDerivedSummarizer, SummaryError, load_graph_input, validate_graph_evidence
from rade_tasks.evaluation import evaluate
from rade_tasks.scene import SceneState
from test_graph_evidence import SCENE, add_allocation, add_reflection, archive, encoded, put_doc, put_event


@pytest.fixture
def complete_archive(archive):
    add_allocation(archive)
    baseline = encoded({"allocation": [None, 1]})
    score = evaluate(SceneState(SCENE).snapshot, [None, 1])["expected_value"]
    assert score == 5.0
    digest = sha256(baseline.encode()).hexdigest()
    with sqlite3.connect(archive) as db:
        put_doc(db, "baseline-allocation", "experiment", baseline, source_path="baseline.json",
                metadata={"source": "ExperimentRunner allocation", "experiment_id": "baseline",
                          "allocation_digest": digest})
        put_event(db, "baseline-submitted", 5, "job_submitted",
                  {"job_id": "baseline", "kind": "experiment", "status": "submitted",
                   "details": {"task_id": "run-a", "strategy_id": "strategy-b",
                               "config_id": "config-baseline", "version": "1", "seed": "7"}})
        put_event(db, "baseline-started", 6, "job_started",
                  {"job_id": "baseline", "kind": "experiment", "status": "running"})
        put_event(db, "baseline-completed", 7, "job_completed",
                  {"job_id": "baseline", "kind": "experiment", "status": "completed",
                   "result_summary": {"status": "completed", "valid": True,
                                      "metrics": {"expected_value": score},
                                      "result_ref": "baseline.json", "allocation_digest": digest}})
    reflection = add_reflection(archive)
    assert reflection["status"] == "verified"
    GovernanceWriteService(archive).initialize()
    return archive, reflection


def test_real_chain_and_persistent_idempotency(complete_archive):
    database, reflection = complete_archive
    service = ReflectionDerivedSummarizer()
    first = service.summarize(database, reflection["reflection_id"])
    second = ReflectionDerivedSummarizer().summarize(database, reflection["reflection_id"])
    assert first == second
    assert first.status == "completed" and len(first.memory_ids) == 1
    evidence = validate_graph_evidence(load_graph_input(database, first.memory_ids[0]),
                                       reflections_database=database)
    assert len(evidence.authoritative_reflections) == 1
    assert all(fact.level == "result_recomputed" for fact in evidence.experiment_facts)
    with sqlite3.connect(database) as db:
        row = db.execute("SELECT source_reflection_id,summary_method,status,confidence FROM memories WHERE memory_id=?",
                         first.memory_ids).fetchone()
        assert row == (reflection["reflection_id"], "reflection_derived", "candidate", None)
        assert db.execute("SELECT COUNT(*) FROM memories WHERE summary_method='reflection_derived'").fetchone()[0] == 1
        assert db.execute("SELECT COUNT(*) FROM memory_versions WHERE memory_id=?", first.memory_ids).fetchone()[0] == 1
        assert db.execute("SELECT COUNT(*) FROM knowledge_revisions").fetchone()[0] == 1


def test_fast_path_does_not_enter_model_call_tracker(complete_archive, monkeypatch):
    database, reflection = complete_archive
    def forbidden(*args, **kwargs):
        raise AssertionError("fast summary attempted an auxiliary model call")
    monkeypatch.setattr("rade_memory.summarizer.AuxiliaryCallTracker", forbidden)
    assert ReflectionDerivedSummarizer().summarize(database, reflection["reflection_id"]).status == "completed"


def test_missing_allocation_rolls_back(complete_archive):
    database, reflection = complete_archive
    with sqlite3.connect(database) as db:
        db.execute("DELETE FROM raw_documents WHERE document_id='baseline-allocation'")
    with pytest.raises(SummaryError, match="recomputed"):
        ReflectionDerivedSummarizer().summarize(database, reflection["reflection_id"])
    with sqlite3.connect(database) as db:
        assert db.execute("SELECT COUNT(*) FROM memories WHERE summary_method='reflection_derived'").fetchone()[0] == 0


def test_rejected_reflection_cannot_create_memory(archive):
    reflection = add_reflection(archive)
    with sqlite3.connect(archive) as db:
        db.execute("UPDATE raw_documents SET content=?,content_hash=? WHERE document_id='reflection-doc'",
                   ('{}', sha256(b'{}').hexdigest()))
    with pytest.raises(SummaryError):
        ReflectionDerivedSummarizer().summarize(archive, reflection["reflection_id"])


def test_evidence_corruption_rejects_existing_memory(complete_archive):
    database, reflection = complete_archive
    ReflectionDerivedSummarizer().summarize(database, reflection["reflection_id"])
    with sqlite3.connect(database) as db:
        db.execute("UPDATE raw_documents SET content='{}' WHERE document_id='baseline-allocation'")
    with pytest.raises(SummaryError):
        ReflectionDerivedSummarizer().summarize(database, reflection["reflection_id"])


def test_existing_memory_content_is_not_silently_trusted(complete_archive):
    database, reflection = complete_archive
    memory_id, = ReflectionDerivedSummarizer().summarize(database, reflection["reflection_id"]).memory_ids
    with sqlite3.connect(database) as db:
        row = db.execute("SELECT content_json FROM memory_versions WHERE memory_id=?", (memory_id,)).fetchone()
        content = json.loads(row[0])
        content["summary"] = "Unsupported generalization"
        db.execute("UPDATE memory_versions SET content_json=? WHERE memory_id=?",
                   (encoded(content), memory_id))
    with pytest.raises(SummaryError, match="version differs"):
        ReflectionDerivedSummarizer().summarize(database, reflection["reflection_id"])


def test_existing_memory_row_is_not_silently_trusted(complete_archive):
    database, reflection = complete_archive
    memory_id, = ReflectionDerivedSummarizer().summarize(database, reflection["reflection_id"]).memory_ids
    with sqlite3.connect(database) as db:
        db.execute("UPDATE memories SET summary='Unsupported generalization' WHERE memory_id=?", (memory_id,))
    with pytest.raises(SummaryError, match="version differs"):
        ReflectionDerivedSummarizer().summarize(database, reflection["reflection_id"])
