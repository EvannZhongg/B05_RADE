"""5D.3.1 Runtime consumers must use the verified governance read path."""

import json
import sqlite3
import threading
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from agent_runtime.graph_integration import GraphIntegration
from agent_runtime.host import RuntimeHost
from rade_memory import (GraphService, GovernanceWriteService,
                         KnowledgeConflictDetector, KnowledgeVerifier)
from rade_memory.graph_service import GraphServiceError
from rade_memory.knowledge_verification_audit import KnowledgeVerificationAuditService
from rade_memory.knowledge_governance_write_models import GovernanceWriteError
from test_knowledge_conflict import TwoExperimentProvider, tables
from test_knowledge_governance_query import _fixture, _mark


def _runtime(tmp_path, database):
    (tmp_path / "graph_pipeline.json").write_text(
        json.dumps({"enabled": True}), encoding="utf-8")
    host = RuntimeHost(tmp_path)
    host.graph.database = database
    return host


def test_d31_runtime_full_and_legacy_query_are_governed(tmp_path):
    path, _, service, review, graph, original = _fixture(tmp_path)
    host = _runtime(tmp_path, path)
    try:
        full = host.query_governed_graph(include_hypotheses=True)
        assert full.governance_snapshot_verified
        assert tuple(item.relation for item in full.relations) == original
        assert host.query_graph(include_hypotheses=True) == original
        assert host.graph.query_graph(include_hypotheses=True) == original
        assert all(item.governance_disposition == "not_flagged" for item in full.relations)
        _mark(service, review)
        assert host.query_graph(include_hypotheses=True) == ()
        flagged = host.query_governed_graph(include_hypotheses=True)
        assert flagged.relations == () and flagged.excluded_conflict_flagged == len(original)
        assert graph.query_graph(include_hypotheses=True) == original
    finally:
        host.close()


@pytest.mark.parametrize("entry", ["host", "integration"])
@pytest.mark.parametrize("include_flagged", [True, 1, None, "true"])
def test_d31_runtime_rejects_unapproved_diagnostics(tmp_path, entry, include_flagged):
    path, _, _, _, _, _ = _fixture(tmp_path)
    host = _runtime(tmp_path, path)
    try:
        target = host if entry == "host" else host.graph
        for query in (target.query_graph, target.query_governed_graph):
            with pytest.raises(ValueError, match="cannot include flagged"):
                query(include_flagged=include_flagged)
        assert target.query_graph(include_flagged=False)
    finally:
        host.close()


def test_d31_missing_governance_schema_fails_closed(tmp_path):
    from test_knowledge_conflict import _dataset

    path, _, _ = _dataset(tmp_path)
    host = _runtime(tmp_path, path)
    try:
        assert GraphService(path).query_graph(include_hypotheses=True)
        with pytest.raises(GovernanceWriteError, match="governance_schema_unavailable"):
            host.query_graph(include_hypotheses=True)
        with pytest.raises(GovernanceWriteError, match="governance_schema_unavailable"):
            host.query_governed_graph(include_hypotheses=True)
        with sqlite3.connect(path) as db:
            assert not db.execute("SELECT 1 FROM sqlite_master WHERE name='knowledge_governance_meta'").fetchone()
    finally:
        host.close()


def test_d31_runtime_rejects_corrupt_ledger_without_partial_rows(tmp_path):
    path, _, service, review, _, _ = _fixture(tmp_path)
    _mark(service, review)
    host = _runtime(tmp_path, path)
    try:
        with sqlite3.connect(path) as db:
            db.execute("DROP TRIGGER governance_actions_immutable_update")
            db.execute("UPDATE knowledge_governance_actions SET reason='tampered'")
        with pytest.raises(GovernanceWriteError, match="governance_history_corrupt"):
            host.query_graph(include_hypotheses=True)
        with pytest.raises(GovernanceWriteError, match="governance_history_corrupt"):
            host.query_governed_graph(include_hypotheses=True)
    finally:
        host.close()


def test_d31_disabled_pipeline_remains_disabled(tmp_path):
    integration = GraphIntegration(tmp_path)
    with pytest.raises(RuntimeError, match="disabled"):
        integration.query_graph()
    with pytest.raises(RuntimeError, match="disabled"):
        integration.query_governed_graph()
    assert not integration.database.exists()


def test_d31_runtime_reads_leave_authority_unchanged(tmp_path):
    path, _, service, review, _, _ = _fixture(tmp_path)
    _mark(service, review)
    host = _runtime(tmp_path, path)
    try:
        before = tables(path)
        host.query_graph(include_hypotheses=True)
        host.query_governed_graph(include_hypotheses=True)
        assert tables(path) == before
    finally:
        host.close()


def test_d31_same_memory_versions_do_not_inherit_governance(tmp_path):
    path, sources, service, review, graph, _ = _fixture(tmp_path)
    memory_id = sources[0].memory_id
    _mark(service, review)
    with sqlite3.connect(path) as db:
        db.execute(
            "INSERT INTO memory_versions SELECT memory_id,2,content_json,change_reason,"
            "evidence_json,created_at FROM memory_versions WHERE memory_id=? AND version=1",
            (memory_id,))
    built = graph.build_memory_graph(memory_id, TwoExperimentProvider())
    assert built.status == "completed"
    first = graph.query_governed_graph(memory_id=memory_id, memory_version=1,
                                       include_hypotheses=True)
    second = graph.query_governed_graph(memory_id=memory_id, memory_version=2,
                                        include_hypotheses=True)
    diagnostic = graph.query_governed_graph(memory_id=memory_id, memory_version=1,
                                            include_hypotheses=True, include_flagged=True)
    assert first.relations == () and first.excluded_conflict_flagged > 0
    assert diagnostic.relations and all(item.governance_state == "conflict_flagged"
                                        for item in diagnostic.relations)
    assert second.relations and all(item.governance_disposition == "not_flagged"
                                    for item in second.relations)
    relation = second.relations[0].relation
    decision = KnowledgeVerifier(path).verify_relation(
        memory_id=memory_id, relation_id=relation.relation_id, memory_version=2)
    assert decision.verdict != "unverifiable"


def test_d31_history_and_conflict_reassessment_keep_raw_evidence(tmp_path):
    path, sources, service, review, graph, original = _fixture(tmp_path)
    _mark(service, review)
    view = original[0]
    raw = KnowledgeVerifier(path).verify_relation(
        memory_id=view.memory_id, relation_id=view.relation_id,
        memory_version=view.memory_version)
    governed = KnowledgeVerifier(path).verify_governed_relation(
        memory_id=view.memory_id, relation_id=view.relation_id,
        memory_version=view.memory_version)
    assert raw.verdict != "unverifiable"
    assert governed.verdict == "unverifiable"
    assert governed.reason_codes == ("governance_conflict_flagged",)
    with TemporaryDirectory(dir=Path(__file__).parents[1]) as audit_directory:
        record = KnowledgeVerificationAuditService(path, Path(audit_directory)).verify_and_record(
            memory_id=view.memory_id, relation_id=view.relation_id,
            memory_version=view.memory_version)
        assert record.verdict == raw.verdict
    conflict = KnowledgeConflictDetector(path).assess_conflicts(sources)
    assert conflict.verdict == "conflict_detected"
    assert graph.query_graph(memory_id=view.memory_id,
                             memory_version=view.memory_version)


@pytest.mark.parametrize("mutation", [
    "entity_type", "entity_anchor", "relation_endpoint", "missing_ref",
    "wrong_ref_source", "missing_raw_source", "changed_reflection",
])
def test_d31_runtime_rejects_tampered_graph_evidence(tmp_path, mutation):
    path, _, _, _, graph, original = _fixture(tmp_path)
    host = _runtime(tmp_path, path)
    assert host.query_graph(include_hypotheses=True) == original
    with sqlite3.connect(path) as db:
        relation = db.execute(
            "SELECT relation_id,source_entity_id FROM graph_relations ORDER BY relation_id LIMIT 1"
        ).fetchone()
        entity_id = relation[1]
        if mutation == "entity_type":
            db.execute("UPDATE graph_entities SET entity_type='Cause' WHERE entity_id=?",
                       (entity_id,))
        elif mutation == "entity_anchor":
            props = json.loads(db.execute(
                "SELECT properties_json FROM graph_entities WHERE entity_id=?",
                (entity_id,)).fetchone()[0])
            props["memory_version"] = 99
            db.execute("UPDATE graph_entities SET properties_json=? WHERE entity_id=?",
                       (json.dumps(props), entity_id))
        elif mutation == "relation_endpoint":
            other = db.execute("SELECT entity_id FROM graph_entities WHERE entity_id<>? LIMIT 1",
                               (entity_id,)).fetchone()[0]
            db.execute("UPDATE graph_relations SET source_entity_id=? WHERE relation_id=?",
                       (other, relation[0]))
        elif mutation in {"missing_ref", "wrong_ref_source"}:
            if mutation == "missing_ref":
                db.execute("DELETE FROM knowledge_evidence WHERE subject_type='graph_relation' "
                           "AND subject_id=?", (relation[0],))
            else:
                db.execute("UPDATE knowledge_evidence SET source_id='missing-event' "
                           "WHERE subject_type='graph_relation' AND subject_id=?", (relation[0],))
        elif mutation == "missing_raw_source":
            db.execute("DELETE FROM raw_documents WHERE document_type='scene'")
        else:
            db.execute("UPDATE raw_documents SET content='{}' "
                       "WHERE document_type='reflection'")
    before = tables(path)
    try:
        with pytest.raises(GraphServiceError):
            host.query_graph(include_hypotheses=True)
        assert tables(path) == before
    finally:
        host.close()


@pytest.mark.parametrize("journal", ["wal", "delete"])
@pytest.mark.parametrize("change", ["governance", "graph", "memory_version"])
def test_d31_concurrent_commit_never_mixes_snapshots(tmp_path, journal, change):
    path, sources, service, review, graph, original = _fixture(tmp_path, journal=journal)
    host = _runtime(tmp_path, path)
    host.graph.service = lambda: graph
    original_read = graph._query_graph_in_snapshot
    started = threading.Event()
    finished = threading.Event()
    errors = []
    worker = None

    def commit():
        try:
            started.set()
            if change == "governance":
                _mark(service, review)
            else:
                with sqlite3.connect(path, timeout=5) as db:
                    if change == "graph":
                        db.execute("UPDATE memories SET title=title||' changed' "
                                   "WHERE memory_id=?", (sources[0].memory_id,))
                    else:
                        db.execute(
                            "INSERT INTO memory_versions SELECT memory_id,2,content_json,"
                            "change_reason,evidence_json,created_at FROM memory_versions "
                            "WHERE memory_id=? AND version=1", (sources[0].memory_id,))
        except Exception as error:
            errors.append(error)
        finally:
            finished.set()

    def concurrent_read(db, **filters):
        nonlocal worker
        result = original_read(db, **filters)
        worker = threading.Thread(target=commit)
        worker.start()
        assert started.wait(1)
        finished.wait(0.5)
        return result

    graph._query_graph_in_snapshot = concurrent_read
    try:
        try:
            first = host.query_graph(include_hypotheses=True)
        except (GraphServiceError, sqlite3.OperationalError) as error:
            assert "changed" in str(error) or "locked" in str(error)
        else:
            # A pre-commit, internally consistent snapshot is permitted.
            assert first == original
    finally:
        if worker is not None:
            worker.join(timeout=7)
        graph._query_graph_in_snapshot = original_read
        host.close()
    assert finished.is_set()
    if journal == "delete":
        # The read lock may make the bounded writer fail before publication.
        assert all((isinstance(error, sqlite3.OperationalError)
                    and "locked" in str(error))
                   or (isinstance(error, GovernanceWriteError)
                       and error.code == "database_busy")
                   for error in errors), repr(errors)
    else:
        assert not errors


def test_d31_delete_exclusive_lock_is_bounded(tmp_path):
    import time

    path, _, _, _, graph, _ = _fixture(tmp_path, journal="delete")
    host = _runtime(tmp_path, path)
    lock = sqlite3.connect(path)
    try:
        lock.execute("BEGIN EXCLUSIVE")
        start = time.monotonic()
        with pytest.raises((GraphServiceError, sqlite3.OperationalError)):
            host.query_graph(include_hypotheses=True)
        assert time.monotonic() - start < 15
    finally:
        lock.rollback()
        lock.close()
        host.close()
