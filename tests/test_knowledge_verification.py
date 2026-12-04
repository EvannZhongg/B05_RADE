"""5A verification through real R1 SQLite, 4B, 4D, 4E, and 4F.2."""

import json
import sqlite3
import threading
from dataclasses import FrozenInstanceError

import pytest

from rade_memory import (GraphService, GraphValidator, GraphWriter, KnowledgeVerifier,
                         load_graph_input, validate_graph_evidence)
from rade_memory.graph_candidate_models import (CandidateEvidenceRef, GraphExtractionResult,
                                                GraphRelationCandidate)
from rade_memory.graph_extractor import _anchors
from rade_tasks.evaluation import evaluate
from rade_tasks.scene import SceneState
from test_graph_evidence import SCENE, add_allocation, archive, put_event, ref, set_refs, tables
from test_graph_service import PipelineFakeProvider
from test_graph_validator import p_and_c, pipeline, relation, with_problem
from rade_memory.graph_writer import _identifier
import rade_memory.knowledge_verification as verification_module


def _build(path):
    result = GraphService(path).build_memory_graph("m", PipelineFakeProvider())
    assert result.status == "completed"
    return {item.relation_type: item for item in GraphService(path).query_graph(
        memory_id="m", memory_version=1, include_hypotheses=True, limit=100)}


def test_anchor_preflight_and_reported_completed(archive):
    evidence = validate_graph_evidence(load_graph_input(archive, "m", version=1),
                                       reflections_database=archive)
    fact, = evidence.experiment_facts
    anchors = {item.entity_type: item for item in _anchors(evidence)
               if item.entity_type in {"Strategy", "Experiment", "Outcome"}}
    assert (anchors["Strategy"].anchor["strategy_id"],
            anchors["Experiment"].anchor["experiment_id"],
            anchors["Outcome"].anchor["experiment_id"]) == (
                fact.strategy_id, fact.experiment_id, fact.experiment_id)
    views = _build(archive)
    verifier = KnowledgeVerifier(archive)
    evaluated = verifier.verify_relation(memory_id="m", relation_id=views["EVALUATED_IN"].relation_id)
    produced = verifier.verify_relation(memory_id="m", relation_id=views["PRODUCED"].relation_id)
    assert evaluated.verdict == "evidence_consistent"
    assert evaluated.verification_scope == "strategy_experiment_association"
    assert evaluated.result_verification_level == "not_applicable"
    assert produced.verdict == "evidence_consistent"
    assert produced.result_verification_level == "reported_completed"
    assert produced.claim_semantics_verified is False
    assert evaluated.evidence_refs and produced.evidence_refs
    assert views["EVALUATED_IN"].source_entity_id != fact.strategy_id
    assert views["PRODUCED"].source_entity_id != fact.experiment_id
    with pytest.raises(FrozenInstanceError):
        produced.verdict = "conflict_detected"


def test_recomputed_level_requires_original_evaluator(archive):
    add_allocation(archive)
    fact, = validate_graph_evidence(load_graph_input(archive, "m"),
                                    reflections_database=archive).experiment_facts
    assert fact.level == "result_recomputed"
    assert evaluate(SceneState(SCENE).snapshot, [0, None])["expected_value"] == fact.expected_value
    views = _build(archive)
    decision = KnowledgeVerifier(archive).verify_relation(memory_id="m",
                                                         relation_id=views["PRODUCED"].relation_id)
    assert decision.verdict == "evidence_consistent"
    assert decision.result_verification_level == "result_recomputed"


def test_supports_keeps_full_claim_unverified(archive):
    views = _build(archive)
    decision = KnowledgeVerifier(archive).verify_relation(memory_id="m",
                                                         relation_id=views["SUPPORTS"].relation_id)
    assert views["SUPPORTS"].status == "hypothesis"
    assert decision.verdict == "insufficient_evidence"
    assert not decision.claim_semantics_verified


def test_applies_to_remains_a_hypothesis_with_real_scene_evidence(archive):
    evidence, extraction, _ = pipeline(archive, relations=[
        relation("a_experience", "a_scenario", "APPLIES_TO", ("raw_document", "scene"))])
    validation = GraphValidator().validate(evidence, extraction)
    assert len(validation.accepted_relations) == 1
    assert validation.accepted_relations[0].status == "hypothesis"
    GraphWriter(archive).write(evidence, extraction, validation)
    view, = GraphService(archive).query_graph(memory_id="m", memory_version=1,
                                             include_hypotheses=True)
    result = KnowledgeVerifier(archive).verify_relation(memory_id="m", relation_id=view.relation_id)
    assert result.verdict == "insufficient_evidence"
    assert result.claim_semantics_verified is False


def test_query_window_and_unknown_id_are_unverifiable(archive):
    views = _build(archive)
    verifier = KnowledgeVerifier(archive)
    result = verifier.verify_relation(memory_id="m", relation_id="graph_relation_missing")
    assert result.verdict == "unverifiable"
    assert result.reason_codes == ("target_not_in_verified_query_window",)
    assert result.evidence_refs == ()
    assert verifier.verify_relation(memory_id="m", relation_id=views["PRODUCED"].relation_id,
                                    memory_version=2).verdict == "unverifiable"


def test_explicit_historical_version_remains_isolated(archive):
    views = _build(archive)
    with sqlite3.connect(archive) as db:
        db.execute("INSERT INTO memory_versions SELECT memory_id,2,content_json,change_reason,evidence_json,created_at "
                   "FROM memory_versions WHERE memory_id='m' AND version=1")
    verifier = KnowledgeVerifier(archive)
    old = verifier.verify_relation(memory_id="m", relation_id=views["PRODUCED"].relation_id,
                                   memory_version=1)
    current = verifier.verify_relation(memory_id="m", relation_id=views["PRODUCED"].relation_id)
    assert old.verdict == "evidence_consistent" and old.memory_version == 1
    assert current.verdict == "unverifiable" and current.memory_version == 2


@pytest.mark.parametrize("mutation", [
    "missing_link", "extra_link", "wrong_link_id", "corrupt_document", "wrong_scene",
    "wrong_fingerprint", "wrong_business_id",
])
def test_source_or_graph_evidence_tamper_is_unverifiable(archive, mutation):
    views = _build(archive)
    target = views["PRODUCED"]
    with sqlite3.connect(archive) as db:
        if mutation == "missing_link":
            db.execute("DELETE FROM knowledge_evidence WHERE subject_type='graph_relation' AND subject_id=?",
                       (target.relation_id,))
        elif mutation == "extra_link":
            db.execute("INSERT INTO knowledge_evidence VALUES (?,?,?,?,?,?,?)",
                       (_identifier("evidence", "graph_relation", target.relation_id, "interaction_event", "submitted"),
                        "graph_relation", target.relation_id, "interaction_event", "submitted", None, "t"))
        elif mutation == "wrong_link_id":
            db.execute("UPDATE knowledge_evidence SET evidence_id='forged-link' WHERE subject_type='graph_relation' "
                       "AND subject_id=?", (target.relation_id,))
        elif mutation == "corrupt_document":
            db.execute("UPDATE raw_documents SET content='tampered' WHERE document_id='scene'")
        elif mutation == "wrong_scene":
            db.execute("UPDATE interaction_events SET scene_run_id='run-b' WHERE event_id='completed'")
        elif mutation == "wrong_business_id":
            row = db.execute("SELECT properties_json FROM graph_entities WHERE entity_id=?",
                             (target.source_entity_id,)).fetchone()
            props = json.loads(row[0])
            props["anchor"]["experiment_id"] = "forged-experiment"
            db.execute("UPDATE graph_entities SET properties_json=? WHERE entity_id=?",
                       (json.dumps(props), target.source_entity_id))
        else:
            props = json.loads(db.execute("SELECT properties_json FROM graph_relations WHERE relation_id=?",
                                          (target.relation_id,)).fetchone()[0])
            props["evidence_fingerprint"] = "0" * 64
            db.execute("UPDATE graph_relations SET properties_json=? WHERE relation_id=?",
                       (json.dumps(props), target.relation_id))
    result = KnowledgeVerifier(archive).verify_relation(memory_id="m", relation_id=target.relation_id)
    assert result.verdict == "unverifiable"
    assert result.evidence_refs == ()
    assert result.claim_semantics_verified is False


def test_unrecoverable_llm_provenance_cannot_authorize_structured_relation(archive):
    with_problem(archive)
    views = _build(archive)
    evidence, extraction, _ = pipeline(archive, entities=p_and_c(), relations=[
        relation("p1", "c1", "MAY_BE_CAUSED_BY", ("raw_document", "problem-error"))])
    validation = GraphValidator().validate(evidence, extraction)
    assert len(validation.accepted_relations) == 1
    GraphWriter(archive).write(evidence, extraction, validation)
    result = KnowledgeVerifier(archive).verify_relation(memory_id="m",
                                                       relation_id=views["EVALUATED_IN"].relation_id)
    assert result.verdict == "unverifiable"
    assert result.reason_codes == ("graph_provenance_unverifiable",)


@pytest.mark.parametrize("column,value", [
    ("status", "rejected"),
    ("source_entity_id", "unchanged"),
])
def test_persisted_relation_tamper_is_unverifiable(archive, column, value):
    views = _build(archive)
    target = views["PRODUCED"]
    with sqlite3.connect(archive) as db:
        db.execute(f"UPDATE graph_relations SET {column}=? WHERE relation_id=?",
                   (value, target.relation_id))
    result = KnowledgeVerifier(archive).verify_relation(memory_id="m", relation_id=target.relation_id)
    assert result.verdict == "unverifiable"
    assert result.evidence_refs == ()


def test_read_only_verification_does_not_change_domain_rows(archive):
    views = _build(archive)
    before = tables(archive)
    verifier = KnowledgeVerifier(archive)
    first = verifier.verify_relation(memory_id="m", relation_id=views["PRODUCED"].relation_id)
    second = verifier.verify_relation(memory_id="m", relation_id=views["PRODUCED"].relation_id)
    assert first == second and first.verdict == "evidence_consistent"
    assert tables(archive) == before


def test_corrupt_score_is_unverifiable_not_conflict(archive):
    views = _build(archive)
    with sqlite3.connect(archive) as db:
        row = db.execute("SELECT payload_json FROM interaction_events WHERE event_id='completed'").fetchone()
        payload = json.loads(row[0])
        payload["result_summary"]["metrics"]["expected_value"] = -100
        db.execute("UPDATE interaction_events SET payload_json=? WHERE event_id='completed'",
                   (json.dumps(payload),))
    result = KnowledgeVerifier(archive).verify_relation(memory_id="m",
                                                       relation_id=views["PRODUCED"].relation_id)
    assert result.verdict == "unverifiable"
    assert result.result_verification_level == "not_applicable"


def test_recorded_score_disagrees_with_original_evaluation(archive):
    add_allocation(archive)
    views = _build(archive)
    with sqlite3.connect(archive) as db:
        row = db.execute("SELECT payload_json FROM interaction_events WHERE event_id='completed'").fetchone()
        payload = json.loads(row[0])
        payload["result_summary"]["metrics"]["expected_value"] = 9.0
        db.execute("UPDATE interaction_events SET payload_json=? WHERE event_id='completed'",
                   (json.dumps(payload),))
    assert evaluate(SceneState(SCENE).snapshot, [0, None])["expected_value"] == 10.0
    with pytest.raises(Exception, match="allocation score differs"):
        validate_graph_evidence(load_graph_input(archive, "m"), reflections_database=archive)
    result = KnowledgeVerifier(archive).verify_relation(memory_id="m",
                                                       relation_id=views["PRODUCED"].relation_id)
    assert result.verdict == "unverifiable"
    assert result.result_verification_level == "not_applicable"


@pytest.mark.parametrize("mutation", [
    "version", "version_content", "status", "evidence", "anchor", "fingerprint", "unrelated",
])
def test_wal_concurrent_commit_is_detected(archive, monkeypatch, mutation):
    views = _build(archive)
    with sqlite3.connect(archive) as db:
        assert db.execute("PRAGMA journal_mode=WAL").fetchone()[0].lower() == "wal"
    original = GraphService.query_graph
    entered, resume = threading.Event(), threading.Event()

    def gated_query(service, **kwargs):
        result = original(service, **kwargs)
        entered.set()
        assert resume.wait(5)
        return result

    monkeypatch.setattr(GraphService, "query_graph", gated_query)
    result_box = []
    worker = threading.Thread(target=lambda: result_box.append(
        KnowledgeVerifier(archive).verify_relation(memory_id="m", relation_id=views["PRODUCED"].relation_id)))
    worker.start()
    assert entered.wait(5)
    with sqlite3.connect(archive, timeout=2) as db:
        if mutation == "version":
            db.execute("INSERT INTO memory_versions SELECT memory_id,2,content_json,change_reason,evidence_json,created_at "
                       "FROM memory_versions WHERE memory_id='m' AND version=1")
        elif mutation == "version_content":
            db.execute("UPDATE memory_versions SET content_json=json_set(content_json,'$.title','changed') "
                       "WHERE memory_id='m' AND version=1")
        elif mutation == "status":
            db.execute("UPDATE graph_relations SET status='rejected' WHERE relation_id=?",
                       (views["PRODUCED"].relation_id,))
        elif mutation == "evidence":
            db.execute("DELETE FROM knowledge_evidence WHERE subject_type='graph_relation' "
                       "AND subject_id=?", (views["PRODUCED"].relation_id,))
        elif mutation == "anchor":
            db.execute("UPDATE graph_entities SET properties_json='{}' WHERE entity_id=?",
                       (views["PRODUCED"].target_entity_id,))
        elif mutation == "fingerprint":
            db.execute("UPDATE raw_documents SET content='changed' WHERE document_id='scene'")
        else:
            db.execute("INSERT INTO graph_entities VALUES ('unrelated-v5','Scenario','x',NULL,NULL,'{}','t')")
    resume.set()
    worker.join(7)
    assert not worker.is_alive() and len(result_box) == 1
    assert result_box[0].verdict == "unverifiable"
    assert result_box[0].evidence_refs == ()


def test_default_version_is_fixed_before_trusted_query(archive, monkeypatch):
    views = _build(archive)
    observed = []
    original = GraphService.query_graph

    def recorded_query(service, **kwargs):
        observed.append(kwargs["memory_version"])
        return original(service, **kwargs)

    monkeypatch.setattr(GraphService, "query_graph", recorded_query)
    result = KnowledgeVerifier(archive).verify_relation(memory_id="m",
                                                       relation_id=views["EVALUATED_IN"].relation_id)
    assert observed == [1]
    assert result.memory_version == 1 and result.verdict == "evidence_consistent"


def test_4a_and_4b_receive_same_fixed_version(archive, monkeypatch):
    views = _build(archive)
    loaded, validated = [], []
    original_load = verification_module.load_graph_input
    original_validate = verification_module.validate_graph_evidence

    def record_load(database, memory_id, *, version):
        loaded.append(version)
        return original_load(database, memory_id, version=version)

    def record_validate(bundle, *, reflections_database):
        validated.append(bundle.memory_version.version)
        return original_validate(bundle, reflections_database=reflections_database)

    monkeypatch.setattr(verification_module, "load_graph_input", record_load)
    monkeypatch.setattr(verification_module, "validate_graph_evidence", record_validate)
    result = KnowledgeVerifier(archive).verify_relation(memory_id="m",
                                                       relation_id=views["PRODUCED"].relation_id)
    assert result.verdict == "evidence_consistent"
    assert loaded == [1] and validated == [1]


@pytest.mark.parametrize("missing", ["local_id", "origin", "anchor"])
def test_missing_persisted_anchor_field_is_unverifiable(archive, missing):
    views = _build(archive)
    with sqlite3.connect(archive) as db:
        row = db.execute("SELECT properties_json FROM graph_entities WHERE entity_id=?",
                         (views["EVALUATED_IN"].source_entity_id,)).fetchone()
        value = json.loads(row[0])
        del value[missing]
        db.execute("UPDATE graph_entities SET properties_json=? WHERE entity_id=?",
                   (json.dumps(value), views["EVALUATED_IN"].source_entity_id))
    result = KnowledgeVerifier(archive).verify_relation(memory_id="m",
                                                       relation_id=views["EVALUATED_IN"].relation_id)
    assert result.verdict == "unverifiable"


def test_read_lock_does_not_deadlock_verifier(archive):
    views = _build(archive)
    with sqlite3.connect(archive) as db:
        assert db.execute("PRAGMA journal_mode=DELETE").fetchone()[0].lower() == "delete"
    lock = sqlite3.connect(archive, timeout=.1, isolation_level=None)
    try:
        lock.execute("BEGIN EXCLUSIVE")
        result = KnowledgeVerifier(archive).verify_relation(
            memory_id="m", relation_id=views["PRODUCED"].relation_id)
        assert result.verdict == "unverifiable"
        assert result.reason_codes == ("sqlite_snapshot_unavailable",)
    finally:
        lock.rollback()
        lock.close()


def test_delete_journal_read_transaction_can_block_writer_without_false_detection(archive):
    views = _build(archive)
    with sqlite3.connect(archive) as db:
        assert db.execute("PRAGMA journal_mode=DELETE").fetchone()[0].lower() == "delete"
    reader = sqlite3.connect(archive, timeout=.1, isolation_level=None)
    writer = sqlite3.connect(archive, timeout=.1, isolation_level=None)
    try:
        reader.execute("BEGIN")
        reader.execute("SELECT count(*) FROM graph_relations").fetchone()
        writer.execute("BEGIN IMMEDIATE")
        writer.execute("INSERT INTO graph_entities VALUES ('lock-test','Scenario','x',NULL,NULL,'{}','t')")
        with pytest.raises(sqlite3.OperationalError, match="locked"):
            writer.commit()
        writer.rollback()
        reader.rollback()
        decision = KnowledgeVerifier(archive).verify_relation(
            memory_id="m", relation_id=views["PRODUCED"].relation_id)
        assert decision.verdict == "evidence_consistent"
        with sqlite3.connect(archive) as db:
            assert db.execute("SELECT 1 FROM graph_entities WHERE entity_id='lock-test'").fetchone() is None
    finally:
        reader.close()
        writer.close()


def test_missing_database_is_not_created(tmp_path):
    missing = tmp_path / "missing.sqlite3"
    result = KnowledgeVerifier(missing).verify_relation(memory_id="m", relation_id="r")
    assert result.verdict == "unverifiable" and not missing.exists()


def _build_many_submissions(archive, additional):
    with sqlite3.connect(archive) as db:
        refs = json.loads(db.execute("SELECT evidence_json FROM memory_versions WHERE memory_id='m'").fetchone()[0])["evidence"]
        for index in range(additional):
            event_id = f"submitted-{index:03}"
            put_event(db, event_id, index + 10, "job_submitted",
                      {"job_id": f"experiment-{index:03}", "kind": "experiment", "status": "submitted",
                       "details": {"task_id": "run-a", "strategy_id": f"strategy-{index:03}",
                                   "config_id": "config", "version": "1", "seed": "7"}})
            refs.append(ref("interaction_event", event_id))
        set_refs(db, refs)
    evidence = validate_graph_evidence(load_graph_input(archive, "m"), reflections_database=archive)
    anchors = _anchors(evidence)
    by_strategy = {item.anchor["strategy_id"]: item for item in anchors if item.entity_type == "Strategy"}
    by_experiment = {item.anchor["experiment_id"]: item for item in anchors if item.entity_type == "Experiment"}
    relations = tuple(GraphRelationCandidate(
        by_strategy[fact.strategy_id].local_id, by_experiment[fact.experiment_id].local_id,
        "EVALUATED_IN", "submitted strategy", (CandidateEvidenceRef("interaction_event", fact.submission_event_id),))
        for fact in evidence.experiment_facts if fact.strategy_id and fact.submission_event_id)
    assert len(relations) == additional + 1
    extraction = GraphExtractionResult("m", 1, evidence.fingerprint, anchors, relations, 0)
    validation = GraphValidator().validate(evidence, extraction)
    assert len(validation.accepted_relations) == additional + 1
    written = GraphWriter(archive).write(evidence, extraction, validation)
    assert len(written.relation_ids) == additional + 1
    return written


def test_101st_real_relation_stays_outside_verified_query_window(archive):
    written = _build_many_submissions(archive, 100)
    visible = GraphService(archive).query_graph(memory_id="m", memory_version=1,
                                                include_hypotheses=True, limit=100)
    assert len(visible) == 100
    hidden = next(item for item in written.relation_ids if item not in {row.relation_id for row in visible})
    result = KnowledgeVerifier(archive).verify_relation(memory_id="m", relation_id=hidden)
    assert result.verdict == "unverifiable"
    assert result.reason_codes == ("target_not_in_verified_query_window",)


def test_graph_service_budget_is_not_bypassed(archive):
    written = _build_many_submissions(archive, 500)
    result = KnowledgeVerifier(archive).verify_relation(memory_id="m", relation_id=written.relation_ids[0])
    assert result.verdict == "unverifiable"
    assert result.reason_codes == ("graph_verification_budget_exceeded",)


@pytest.mark.parametrize("relation_type", ["EVALUATED_IN", "PRODUCED", "SUPPORTS"])
def test_late_wal_commit_after_business_validation_is_rejected(archive, monkeypatch, relation_type):
    """Real 4E/4F.2 reads finish before a different WAL connection commits."""
    views = _build(archive)
    with sqlite3.connect(archive) as db:
        assert db.execute("PRAGMA journal_mode=WAL").fetchone()[0].lower() == "wal"
    entered, resume = threading.Event(), threading.Event()
    if hasattr(verification_module, "_assess_business"):
        original = verification_module._assess_business

        def gated_business(*args, **kwargs):
            outcome = original(*args, **kwargs)
            entered.set()
            assert resume.wait(10)
            return outcome

        monkeypatch.setattr(verification_module, "_assess_business", gated_business)
    else:
        # 5A baseline has direct branch returns; its result construction is
        # immediately after business validation and the final old version check.
        original = verification_module.KnowledgeVerificationDecision

        def gated_decision(*args, **kwargs):
            if args[4] != "unverifiable":
                entered.set()
                assert resume.wait(10)
            return original(*args, **kwargs)

        monkeypatch.setattr(verification_module, "KnowledgeVerificationDecision", gated_decision)
    results = []
    worker = threading.Thread(target=lambda: results.append(
        KnowledgeVerifier(archive).verify_relation(
            memory_id="m", relation_id=views[relation_type].relation_id)))
    worker.start()
    try:
        assert entered.wait(10), "business validation did not reach the gate"
        with sqlite3.connect(archive, timeout=2) as writer:
            writer.execute("UPDATE graph_relations SET status='rejected' WHERE relation_id=?",
                           (views[relation_type].relation_id,))
            assert writer.total_changes == 1
        with sqlite3.connect(archive) as witness:
            assert witness.execute("SELECT status FROM graph_relations WHERE relation_id=?",
                                   (views[relation_type].relation_id,)).fetchone()[0] == "rejected"
    finally:
        resume.set()
        worker.join(12)
    assert not worker.is_alive() and len(results) == 1
    assert results[0].verdict == "unverifiable"
    assert results[0].reason_codes == ("concurrent_database_change",)
    assert results[0].evidence_refs == ()
    assert results[0].result_verification_level == "not_applicable"


@pytest.mark.parametrize("relation_type,recomputed,expected,level", [
    ("EVALUATED_IN", False, "evidence_consistent", "not_applicable"),
    ("PRODUCED", False, "evidence_consistent", "reported_completed"),
    ("PRODUCED", True, "evidence_consistent", "result_recomputed"),
    ("SUPPORTS", False, "insufficient_evidence", "not_applicable"),
])
def test_late_business_gate_without_commit_keeps_original_decision(
        archive, monkeypatch, relation_type, recomputed, expected, level):
    if recomputed:
        add_allocation(archive)
    views = _build(archive)
    with sqlite3.connect(archive) as db:
        assert db.execute("PRAGMA journal_mode=WAL").fetchone()[0].lower() == "wal"
    before = tables(archive)
    entered, resume = threading.Event(), threading.Event()
    original = verification_module._assess_business

    def gated_business(*args, **kwargs):
        outcome = original(*args, **kwargs)
        entered.set()
        assert resume.wait(10)
        return outcome

    monkeypatch.setattr(verification_module, "_assess_business", gated_business)
    results = []
    worker = threading.Thread(target=lambda: results.append(
        KnowledgeVerifier(archive).verify_relation(
            memory_id="m", relation_id=views[relation_type].relation_id)))
    worker.start()
    try:
        assert entered.wait(10)
    finally:
        resume.set()
        worker.join(12)
    assert not worker.is_alive() and len(results) == 1
    assert (results[0].verdict, results[0].result_verification_level) == (expected, level)
    assert tables(archive) == before


def test_delete_mode_final_lock_is_bounded_and_not_misreported_as_commit(
        archive, monkeypatch):
    views = _build(archive)
    with sqlite3.connect(archive) as db:
        assert db.execute("PRAGMA journal_mode=DELETE").fetchone()[0].lower() == "delete"
    entered, resume = threading.Event(), threading.Event()
    original = verification_module._assess_business

    def gated_business(*args, **kwargs):
        outcome = original(*args, **kwargs)
        entered.set()
        assert resume.wait(10)
        return outcome

    monkeypatch.setattr(verification_module, "_assess_business", gated_business)
    results = []
    worker = threading.Thread(target=lambda: results.append(
        KnowledgeVerifier(archive).verify_relation(
            memory_id="m", relation_id=views["PRODUCED"].relation_id)))
    worker.start()
    lock = sqlite3.connect(archive, timeout=.1, isolation_level=None)
    try:
        assert entered.wait(10)
        lock.execute("BEGIN EXCLUSIVE")
        resume.set()
        worker.join(7)
        assert not worker.is_alive() and len(results) == 1
        assert results[0].verdict == "unverifiable"
        assert results[0].reason_codes == ("sqlite_snapshot_unavailable",)
        assert results[0].evidence_refs == ()
    finally:
        lock.rollback()
        lock.close()
        resume.set()
        worker.join(12)
    assert KnowledgeVerifier(archive).verify_relation(
        memory_id="m", relation_id=views["PRODUCED"].relation_id).verdict == "evidence_consistent"


def test_wal_commit_during_final_read_transaction_is_detected_after_rollback(
        archive, monkeypatch):
    views = _build(archive)
    with sqlite3.connect(archive) as db:
        assert db.execute("PRAGMA journal_mode=WAL").fetchone()[0].lower() == "wal"
    entered, resume = threading.Event(), threading.Event()
    original = verification_module._read_current
    reads = 0

    def gated_final_read(*args, **kwargs):
        nonlocal reads
        result = original(*args, **kwargs)
        reads += 1
        if reads == 2:
            entered.set()
            assert resume.wait(10)
        return result

    monkeypatch.setattr(verification_module, "_read_current", gated_final_read)
    results = []
    worker = threading.Thread(target=lambda: results.append(
        KnowledgeVerifier(archive).verify_relation(
            memory_id="m", relation_id=views["PRODUCED"].relation_id)))
    worker.start()
    try:
        assert entered.wait(10)
        with sqlite3.connect(archive, timeout=2) as writer:
            writer.execute("UPDATE graph_relations SET status='rejected' WHERE relation_id=?",
                           (views["PRODUCED"].relation_id,))
            assert writer.total_changes == 1
        with sqlite3.connect(archive) as witness:
            assert witness.execute("SELECT status FROM graph_relations WHERE relation_id=?",
                                   (views["PRODUCED"].relation_id,)).fetchone()[0] == "rejected"
    finally:
        resume.set()
        worker.join(12)
    assert not worker.is_alive() and len(results) == 1 and reads == 2
    assert results[0].verdict == "unverifiable"
    assert results[0].reason_codes == ("concurrent_database_change",)
    assert results[0].evidence_refs == ()
