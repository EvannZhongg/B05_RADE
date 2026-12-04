"""4E writes only the current 4B/4C/4D.1 result through real SQLite."""

import json
import multiprocessing
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError, replace
from pathlib import Path

import pytest

from rade_memory import (GraphExtractor, GraphWriteError, GraphWriter, GraphValidator,
                         load_graph_input, validate_graph_evidence)
from rade_memory.graph_candidate_models import CandidateEvidenceRef, GraphRelationCandidate
from rade_memory.graph_validation_models import ValidatedRelation
from rade_memory.graph_writer import _json
from test_graph_evidence import (archive, add_allocation, add_reflection, encoded,
                                 ref, set_refs, tables)
from test_graph_extractor import FakeProvider, output
from test_graph_validator import (add_second_real_experiment, p_and_c, pipeline,
                                  relation, with_problem)


def snapshot(path, *, relations=None, authority=None):
    if relations is None:
        relations = [
            relation("a_strategy_1", "a_experiment_1", "EVALUATED_IN",
                     ("interaction_event", "submitted")),
            relation("a_experiment_1", "a_outcome_1", "PRODUCED",
                     ("interaction_event", "completed")),
            relation("a_outcome_1", "a_experience", "SUPPORTS",
                     ("interaction_event", "completed")),
        ]
    evidence, extraction, _ = pipeline(path, relations=relations, authority=authority)
    validation = GraphValidator().validate(evidence, extraction)
    return evidence, extraction, validation


def graph_rows(path):
    with sqlite3.connect(path) as db:
        return (
            db.execute("SELECT * FROM graph_entities ORDER BY entity_id").fetchall(),
            db.execute("SELECT * FROM graph_relations ORDER BY relation_id").fetchall(),
            db.execute("SELECT * FROM knowledge_evidence WHERE subject_type='graph_relation' ORDER BY evidence_id").fetchall(),
        )


def _process_write(path):
    evidence, extraction, validation = snapshot(Path(path))
    result = GraphWriter(Path(path)).write(evidence, extraction, validation)
    return result.inserted_relations, result.reused_relations


def test_real_chain_writes_only_accepted_and_is_idempotent(archive):
    evidence, extraction, validation = snapshot(archive)
    assert [item.status for item in validation.accepted_relations] == ["observed", "observed", "hypothesis"]
    original = tables(archive)
    writer = GraphWriter(archive)
    first = writer.write(evidence, extraction, validation)
    saved = graph_rows(archive)
    second = writer.write(evidence, extraction, validation)
    third = writer.write(evidence, extraction, validation)
    assert (first.inserted_entities, first.inserted_relations, first.inserted_evidence) == (4, 3, 3)
    assert (first.reused_entities, first.reused_relations, first.reused_evidence) == (0, 0, 0)
    assert (second.inserted_entities, second.inserted_relations, second.inserted_evidence) == (0, 0, 0)
    assert (second.reused_entities, second.reused_relations, second.reused_evidence) == (4, 3, 3)
    assert second == third
    assert first.entity_ids == second.entity_ids and first.relation_ids == second.relation_ids
    assert first.memory_id == "m" and first.memory_version == 1
    assert first.evidence_fingerprint == evidence.fingerprint
    assert graph_rows(archive) == saved
    assert sorted(row[5] for row in saved[1]) == ["hypothesis", "observed", "observed"]
    assert all(row[4] is None for row in saved[1])
    assert {row[1] for row in saved[2]} == {"graph_relation"}
    assert {row[2] for row in saved[2]} == set(first.relation_ids)
    assert {row[3] for row in saved[2]} == {"interaction_event"}
    assert {row[4] for row in saved[2]} == {"submitted", "completed"}
    with sqlite3.connect(archive) as db:
        assert db.execute("PRAGMA foreign_key_check").fetchall() == []
        assert db.execute("SELECT COUNT(*) FROM knowledge_evidence WHERE subject_type='memory'").fetchone()[0] == len(original["knowledge_evidence"])
    for name in ("memories", "memory_versions", "scene_runs", "raw_documents", "interaction_events"):
        assert tables(archive)[name] == original[name]
    with pytest.raises(FrozenInstanceError):
        first.memory_id = "changed"


def test_empty_or_rejected_only_result_does_not_create_orphan_entities(archive):
    for relations in ([], [relation("a_strategy_1", "a_outcome_1", "PRODUCED",
                                    ("interaction_event", "completed"))]):
        evidence, extraction, validation = snapshot(archive, relations=relations)
        before = tables(archive)
        result = GraphWriter(archive).write(evidence, extraction, validation)
        assert result.entity_ids == result.relation_ids == ()
        assert result.inserted_entities == result.inserted_relations == result.inserted_evidence == 0
        assert before == tables(archive)


@pytest.mark.parametrize("change", ["observed", "refs", "accepted", "rejected", "fingerprint",
                                         "extraction_memory", "validation_version"])
def test_forged_or_mismatched_inputs_are_rejected_without_writes(archive, change):
    evidence, extraction, validation = snapshot(archive)
    if change == "observed":
        relations = list(validation.accepted_relations)
        relations[-1] = replace(relations[-1], status="observed")
        validation = replace(validation, accepted_relations=tuple(relations))
    elif change == "refs":
        relations = list(validation.accepted_relations)
        relations[0] = replace(relations[0], evidence_refs=(CandidateEvidenceRef("interaction_event", "completed"),))
        validation = replace(validation, accepted_relations=tuple(relations))
    elif change == "accepted":
        validation = replace(validation, accepted_relations=validation.accepted_relations[:-1])
    elif change == "rejected":
        validation = replace(validation, rejected_relations=validation.rejected_relations + ("fake",))
    elif change == "fingerprint":
        validation = replace(validation, evidence_fingerprint="fake")
    elif change == "extraction_memory":
        extraction = replace(extraction, memory_id="other")
    else:
        validation = replace(validation, memory_version=2)
    before = tables(archive)
    with pytest.raises(GraphWriteError):
        GraphWriter(archive).write(evidence, extraction, validation)
    assert before == tables(archive)


def test_missing_database_and_wrong_schema_are_rejected(archive, tmp_path):
    evidence, extraction, validation = snapshot(archive)
    missing = tmp_path / "missing.sqlite3"
    with pytest.raises(GraphWriteError, match="does not exist"):
        GraphWriter(missing).write(evidence, extraction, validation)
    assert not missing.exists()
    with sqlite3.connect(archive) as db:
        db.execute("UPDATE schema_version SET version=2")
    with pytest.raises(GraphWriteError, match="schema version"):
        GraphWriter(archive).write(evidence, extraction, validation)
    assert graph_rows(archive)[1:] == ([], [])


@pytest.mark.parametrize("mutation", ["version", "evidence_json", "document", "document_hash",
                                       "deleted_document", "deleted_event", "event"])
def test_stale_memory_or_evidence_snapshot_is_rejected(archive, mutation):
    evidence, extraction, validation = snapshot(archive)
    with sqlite3.connect(archive) as db:
        if mutation == "version":
            row = db.execute("SELECT content_json,change_reason,evidence_json,created_at FROM memory_versions WHERE memory_id='m'").fetchone()
            db.execute("INSERT INTO memory_versions VALUES ('m',2,?,?,?,?)", row)
        elif mutation == "evidence_json":
            db.execute("UPDATE memory_versions SET evidence_json=? WHERE memory_id='m'",
                       (encoded({"evidence": [ref("interaction_event", "submitted")]}),))
        elif mutation == "document":
            db.execute("UPDATE raw_documents SET content='changed' WHERE document_id='scene'")
        elif mutation == "document_hash":
            db.execute("UPDATE raw_documents SET content_hash='0' WHERE document_id='scene'")
        elif mutation == "deleted_document":
            db.execute("DELETE FROM raw_documents WHERE document_id='scene'")
        elif mutation == "deleted_event":
            db.execute("DELETE FROM interaction_events WHERE event_id='completed'")
        else:
            db.execute("UPDATE interaction_events SET payload_json='{}' WHERE event_id='completed'")
    before = tables(archive)
    with pytest.raises(GraphWriteError):
        GraphWriter(archive).write(evidence, extraction, validation)
    assert before == tables(archive)


def test_matching_allocation_is_persisted_as_relation_evidence(archive):
    add_allocation(archive)
    with sqlite3.connect(archive) as db:
        refs = json.loads(db.execute("SELECT evidence_json FROM memory_versions WHERE memory_id='m'").fetchone()[0])["evidence"]
        set_refs(db, refs + [ref("raw_document", "allocation")])
    proposed = [relation("a_experiment_1", "a_outcome_1", "PRODUCED",
                         ("interaction_event", "completed"), ("raw_document", "allocation"))]
    evidence, extraction, validation = snapshot(archive, relations=proposed)
    assert validation.accepted_relations[0].status == "observed"
    assert evidence.experiment_facts[0].level == "result_recomputed"
    result = GraphWriter(archive).write(evidence, extraction, validation)
    assert result.inserted_evidence == 2
    assert {(row[3], row[4]) for row in graph_rows(archive)[2]} == {
        ("interaction_event", "completed"), ("raw_document", "allocation")}


def test_4d1_pollution_cannot_be_restored_by_forged_validation(archive):
    add_second_real_experiment(archive)
    evidence, extraction, validation = snapshot(archive, relations=[])
    strategy = next(x for x in extraction.entities if x.entity_type == "Strategy" and x.anchor["strategy_id"] == "strategy-a")
    experiment = next(x for x in extraction.entities if x.entity_type == "Experiment" and x.anchor["experiment_id"] == "candidate")
    polluted = GraphRelationCandidate(strategy.local_id, experiment.local_id, "EVALUATED_IN", "mixed",
                                      (CandidateEvidenceRef("interaction_event", "submitted"),
                                       CandidateEvidenceRef("interaction_event", "baseline-submitted")))
    extraction = replace(extraction, relations=(polluted,))
    correct = GraphValidator().validate(evidence, extraction)
    assert correct.accepted_relations == ()
    forged = replace(correct, accepted_relations=(ValidatedRelation(
        strategy.local_id, experiment.local_id, "EVALUATED_IN", "observed",
        polluted.evidence_refs, ("submission_strategy_matched",)),), rejected_relations=())
    before = tables(archive)
    with pytest.raises(GraphWriteError, match="validation result"):
        GraphWriter(archive).write(evidence, extraction, forged)
    assert before == tables(archive)


@pytest.mark.parametrize("table,column,new_value", [
    ("graph_entities", "name", "forged"),
    ("graph_relations", "status", "validated"),
    ("knowledge_evidence", "source_id", "forged"),
])
def test_existing_entity_relation_and_evidence_conflicts_rollback(archive, table, column, new_value):
    evidence, extraction, validation = snapshot(archive)
    writer = GraphWriter(archive)
    writer.write(evidence, extraction, validation)
    key_column = {"graph_entities": "entity_id", "graph_relations": "relation_id",
                  "knowledge_evidence": "evidence_id"}[table]
    with sqlite3.connect(archive) as db:
        key = db.execute(f"SELECT {key_column} FROM {table} WHERE {key_column} LIKE 'graph_%' LIMIT 1").fetchone()[0]
        db.execute(f"UPDATE {table} SET {column}=? WHERE {key_column}=?", (new_value, key))
    before = tables(archive)
    with pytest.raises(GraphWriteError):
        writer.write(evidence, extraction, validation)
    assert before == tables(archive)


@pytest.mark.parametrize("stage", ["graph_entities", "graph_relations", "knowledge_evidence"])
def test_sqlite_insert_fault_rolls_back_all_graph_rows(archive, stage):
    evidence, extraction, validation = snapshot(archive)
    with sqlite3.connect(archive) as db:
        db.execute(f"CREATE TRIGGER fail_graph_insert BEFORE INSERT ON {stage} BEGIN SELECT RAISE(ABORT,'injected'); END")
    before = tables(archive)
    with pytest.raises(GraphWriteError):
        GraphWriter(archive).write(evidence, extraction, validation)
    assert before == tables(archive)


@pytest.mark.parametrize("failure", [RuntimeError("cancelled"), KeyboardInterrupt()])
def test_cancellation_and_keyboard_interrupt_roll_back(archive, failure):
    evidence, extraction, validation = snapshot(archive)
    count = 0
    def cancel():
        nonlocal count
        count += 1
        if count == 5:
            raise failure
    before = tables(archive)
    with pytest.raises(type(failure)):
        GraphWriter(archive).write(evidence, extraction, validation, check_cancelled=cancel)
    assert before == tables(archive)


def test_two_threads_commit_once(archive):
    evidence, extraction, validation = snapshot(archive)
    writer = GraphWriter(archive)
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: writer.write(evidence, extraction, validation), range(2)))
    assert sorted(item.inserted_relations for item in results) == [0, 3]
    assert sorted(item.reused_relations for item in results) == [0, 3]
    assert len(graph_rows(archive)[1]) == 3 and len(graph_rows(archive)[2]) == 3


def test_two_processes_commit_once(archive):
    with multiprocessing.get_context("spawn").Pool(2) as pool:
        results = pool.map(_process_write, [str(archive), str(archive)])
    assert sorted(results) == [(0, 3), (3, 0)]
    assert len(graph_rows(archive)[1]) == 3 and len(graph_rows(archive)[2]) == 3


def test_external_reflection_database_is_rejected(archive, tmp_path):
    evidence, extraction, validation = snapshot(archive)
    outside = tmp_path / "external.sqlite3"
    outside.write_bytes(archive.read_bytes())
    with pytest.raises(GraphWriteError, match="no atomic snapshot"):
        GraphWriter(archive, reflections_database=outside).write(evidence, extraction, validation)


def test_changed_authoritative_reflection_is_rejected(archive):
    add_reflection(archive)
    evidence, extraction, validation = snapshot(
        archive, relations=[relation("a_experience", "a_outcome_1", "DERIVED_FROM",
                                    ("raw_document", "reflection-doc"))], authority=archive)
    assert validation.accepted_relations[0].status == "observed"
    with sqlite3.connect(archive) as db:
        db.execute("UPDATE reflections SET payload='{}'")
    before = tables(archive)
    with pytest.raises(GraphWriteError):
        GraphWriter(archive, reflections_database=archive).write(evidence, extraction, validation)
    assert before == tables(archive)


def test_nonfinite_json_and_sql_injection_like_name(archive):
    with pytest.raises(GraphWriteError, match="finite JSON"):
        _json({"score": float("nan")})
    # The name is persisted as a bound value; it cannot execute SQL.
    evidence, extraction, validation = snapshot(archive)
    with sqlite3.connect(archive) as db:
        db.execute("UPDATE memories SET title=? WHERE memory_id='m'", ("x'); DROP TABLE memories; --",))
    # The changed memory snapshot must be loaded afresh before a valid commit.
    fresh_evidence, fresh_extraction, fresh_validation = snapshot(archive)
    GraphWriter(archive).write(fresh_evidence, fresh_extraction, fresh_validation)
    with sqlite3.connect(archive) as db:
        assert db.execute("SELECT COUNT(*) FROM memories").fetchone()[0] == 1


def test_all_seven_entity_and_nine_relation_types_use_existing_schema(archive):
    add_reflection(archive)
    with_problem(archive)
    proposed = [
        relation("a_scenario", "p1", "HAS_PROBLEM", ("raw_document", "problem-error")),
        relation("p1", "c1", "MAY_BE_CAUSED_BY", ("raw_document", "problem-error")),
        relation("a_strategy_1", "p1", "ADDRESSES", ("raw_document", "problem-error"),
                 ("interaction_event", "submitted")),
        relation("a_strategy_1", "a_experiment_1", "EVALUATED_IN",
                 ("interaction_event", "submitted")),
        relation("a_experiment_1", "a_outcome_1", "PRODUCED",
                 ("interaction_event", "completed")),
        relation("a_outcome_1", "a_experience", "SUPPORTS",
                 ("interaction_event", "completed"), ("raw_document", "reflection-doc")),
        relation("a_experience", "a_scenario", "APPLIES_TO", ("raw_document", "scene")),
        relation("a_experience", "a_outcome_1", "DERIVED_FROM",
                 ("raw_document", "reflection-doc")),
        relation("p1", "a_scenario", "OBSERVED_IN", ("raw_document", "problem-error")),
    ]
    evidence, extraction, _ = pipeline(archive, entities=p_and_c(), relations=proposed, authority=archive)
    validation = GraphValidator().validate(evidence, extraction)
    assert validation.rejected_relations == ()
    assert len(validation.accepted_relations) == 9
    before = tables(archive)
    result = GraphWriter(archive, reflections_database=archive).write(evidence, extraction, validation)
    assert result.inserted_entities == 7 and result.inserted_relations == 9
    assert {row[1] for row in graph_rows(archive)[0] if row[0] in result.entity_ids} == {
        "Scenario", "Problem", "Cause", "Strategy", "Experiment", "Outcome", "Experience"}
    assert {row[3] for row in graph_rows(archive)[1]} == {
        "HAS_PROBLEM", "MAY_BE_CAUSED_BY", "ADDRESSES", "EVALUATED_IN", "PRODUCED",
        "SUPPORTS", "APPLIES_TO", "DERIVED_FROM", "OBSERVED_IN"}
    assert all(row[5] in {"observed", "hypothesis"} for row in graph_rows(archive)[1])
    assert GraphWriter(archive, reflections_database=archive).write(evidence, extraction, validation).inserted_relations == 0
    assert tables(archive)["memories"] == before["memories"]


def test_memory_and_version_scoped_ids_do_not_merge(archive):
    def submit(memory_id):
        evidence = validate_graph_evidence(load_graph_input(archive, memory_id))
        extraction = GraphExtractor(FakeProvider(output([], [relation(
            "a_strategy_1", "a_experiment_1", "EVALUATED_IN",
            ("interaction_event", "submitted"))]))).extract(evidence)
        validation = GraphValidator().validate(evidence, extraction)
        return GraphWriter(archive).write(evidence, extraction, validation)

    first = submit("m")
    with sqlite3.connect(archive) as db:
        old = db.execute("SELECT content_json,change_reason,evidence_json,created_at FROM memory_versions WHERE memory_id='m'").fetchone()
        db.execute("INSERT INTO memory_versions VALUES ('m',2,?,?,?,?)", old)
    second = submit("m")
    assert second.memory_version == 2
    assert set(first.entity_ids).isdisjoint(second.entity_ids)
    assert set(first.relation_ids).isdisjoint(second.relation_ids)
    with sqlite3.connect(archive) as db:
        memory = list(db.execute("SELECT * FROM memories WHERE memory_id='m'").fetchone())
        memory[0] = "m2"
        db.execute("INSERT INTO memories VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", memory)
        db.execute("INSERT INTO memory_versions VALUES ('m2',1,?,?,?,?)", old)
        db.execute("INSERT INTO knowledge_evidence "
                   "SELECT evidence_id||'-m2','memory','m2',source_type,source_id,description,created_at "
                   "FROM knowledge_evidence WHERE subject_type='memory' AND subject_id='m'")
    another = submit("m2")
    assert another.memory_id == "m2" and another.memory_version == 1
    assert set(first.entity_ids).isdisjoint(another.entity_ids)
    assert set(second.entity_ids).isdisjoint(another.entity_ids)
    assert set(first.relation_ids).isdisjoint(another.relation_ids)
    assert len(graph_rows(archive)[1]) == 3


def test_write_lock_timeout_has_no_partial_commit(archive):
    evidence, extraction, validation = snapshot(archive)
    before = tables(archive)
    blocker = sqlite3.connect(archive, isolation_level=None)
    try:
        blocker.execute("BEGIN IMMEDIATE")
        with pytest.raises(GraphWriteError, match="OperationalError"):
            GraphWriter(archive).write(evidence, extraction, validation)
    finally:
        blocker.rollback()
        blocker.close()
    assert before == tables(archive)
