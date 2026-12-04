"""4D rules exercised through the real SQLite -> 4A -> 4B -> 4C path."""

import json
import sqlite3
from dataclasses import FrozenInstanceError, replace
from hashlib import sha256

import pytest

from rade_memory import (GraphValidationError, GraphValidator, GraphExtractor,
                         load_graph_input, validate_graph_evidence)
from rade_memory.graph_candidate_models import (CandidateEvidenceRef, GraphEntityCandidate,
                                                GraphRelationCandidate)
from test_graph_evidence import (archive, add_allocation, add_reflection, encoded,
                                 put_doc, put_event, ref, set_refs, tables)
from test_graph_extractor import FakeProvider, output, problem


def cited(kind, source_id):
    return {"source_type": kind, "source_id": source_id}


def relation(source, target, kind, *refs):
    return {"source_local_id": source, "target_local_id": target,
            "relation_type": kind, "rationale": "model suggestion, not proof",
            "evidence_refs": [cited(*item) for item in refs]}


def pipeline(path, *, entities=(), relations=(), authority=None):
    evidence = validate_graph_evidence(load_graph_input(path, "m"), reflections_database=authority)
    provider = FakeProvider(output(list(entities), list(relations)))
    extraction = GraphExtractor(provider).extract(evidence)
    return evidence, extraction, provider


def check(path, *, entities=(), relations=(), authority=None):
    evidence, extraction, provider = pipeline(path, entities=entities, relations=relations,
                                               authority=authority)
    return GraphValidator().validate(evidence, extraction), evidence, extraction, provider


def with_problem(path):
    with sqlite3.connect(path) as db:
        put_doc(db, "problem-error", "error", '{"error":"allocation failed"}')
        refs = json.loads(db.execute("SELECT evidence_json FROM memory_versions WHERE memory_id='m'").fetchone()[0])["evidence"]
        set_refs(db, refs + [ref("raw_document", "problem-error")])
        content = json.loads(db.execute("SELECT content_json FROM memory_versions WHERE memory_id='m'").fetchone()[0])
        content["problem"] = "allocation failed"
        db.execute("UPDATE memory_versions SET content_json=? WHERE memory_id='m'", (encoded(content),))


def p_and_c():
    shared = [cited("raw_document", "problem-error")]
    return [problem(name="allocation failed", evidence_refs=shared), problem(local_id="c1", entity_type="Cause",
                                                    name="possible cause", evidence_refs=shared)]


def assert_one(result, status=None, reason=None):
    if status is None:
        assert result.accepted_relations == ()
        assert len(result.rejected_relations) == 1
        assert result.rejected_relations[0].reason_code == reason
    else:
        assert result.rejected_relations == ()
        assert len(result.accepted_relations) == 1
        assert result.accepted_relations[0].status == status
        if reason:
            assert reason in result.accepted_relations[0].reason_codes


def test_valid_empty_result_and_no_database_change(archive):
    before = tables(archive)
    result, evidence, extraction, provider = check(archive)
    assert result.memory_id == "m" and result.memory_version == 1
    assert result.evidence_fingerprint == evidence.fingerprint
    assert result.entities == extraction.entities
    assert result.accepted_relations == result.rejected_relations == ()
    assert provider.streamed == 1
    assert before == tables(archive)
    with pytest.raises(FrozenInstanceError):
        result.memory_id = "forged"
    with pytest.raises((TypeError, AttributeError)):
        result.entities[-1].anchor["level"] = "result_recomputed"


@pytest.mark.parametrize("field,value", [
    ("memory_id", "other"), ("memory_version", 2), ("evidence_fingerprint", "forged")])
def test_snapshot_identity_mismatch_is_global_error(archive, field, value):
    evidence, extraction, _ = pipeline(archive)
    with pytest.raises(GraphValidationError, match="identity|fingerprint"):
        GraphValidator().validate(evidence, replace(extraction, **{field: value}))


@pytest.mark.parametrize("mutation", [
    "duplicate_local_id", "missing_anchor", "forged_scene", "forged_strategy",
    "forged_experiment_status", "forged_experiment_strategy", "forged_outcome_score",
    "forged_outcome_level", "forged_experience_version", "fake_llm_anchor",
    "fake_llm_origin", "missing_problem_ref", "historical_problem_ref"])
def test_entity_identity_and_evidence_fail_closed(archive, mutation):
    evidence, extraction, _ = pipeline(archive)
    entities = list(extraction.entities)
    by_type = {item.entity_type: index for index, item in enumerate(entities)}
    if mutation == "duplicate_local_id":
        entities.append(entities[0])
    elif mutation == "missing_anchor":
        entities.pop()
    elif mutation.startswith("forged_"):
        field = mutation.removeprefix("forged_")
        if field == "scene":
            index = by_type["Scenario"]
            entities[index] = replace(entities[index], anchor={"scene_run_id": "other"})
        elif field == "strategy":
            index = by_type["Strategy"]
            entities[index] = replace(entities[index], anchor={"strategy_id": "invented", "level": "integrity_verified"})
        elif field.startswith("experiment"):
            index = by_type["Experiment"]
            anchor = dict(entities[index].anchor)
            anchor["status" if field.endswith("status") else "strategy_id"] = "forged"
            entities[index] = replace(entities[index], anchor=anchor)
        elif field.startswith("outcome"):
            index = by_type["Outcome"]
            if field.endswith("score"):
                entities[index] = replace(entities[index], properties={"expected_value": 999})
            else:
                anchor = dict(entities[index].anchor)
                anchor["level"] = "result_recomputed"
                entities[index] = replace(entities[index], anchor=anchor)
        else:
            index = by_type["Experience"]
            entities[index] = replace(entities[index], anchor={"memory_id": "m", "memory_version": 2,
                                                                "level": "candidate"})
    else:
        if mutation == "fake_llm_anchor":
            item = GraphEntityCandidate("p1", "Problem", "problem", evidence_refs=(CandidateEvidenceRef("raw_document", "scene"),),
                                        origin="llm", anchor={"level": "observed"})
        elif mutation == "fake_llm_origin":
            item = GraphEntityCandidate("p1", "Problem", "problem", evidence_refs=(CandidateEvidenceRef("raw_document", "scene"),),
                                        origin="deterministic")
        elif mutation == "missing_problem_ref":
            item = GraphEntityCandidate("p1", "Problem", "problem", origin="llm")
        else:
            item = GraphEntityCandidate("p1", "Problem", "problem", evidence_refs=(CandidateEvidenceRef("raw_document", "old-error"),),
                                        origin="llm")
        entities.append(item)
    with pytest.raises(GraphValidationError):
        GraphValidator().validate(evidence, replace(extraction, entities=tuple(entities)))


@pytest.mark.parametrize("kind,source,target,refs,expected", [
    ("EVALUATED_IN", "a_strategy_1", "a_experiment_1", (("interaction_event", "submitted"),), "observed"),
    ("PRODUCED", "a_experiment_1", "a_outcome_1", (("interaction_event", "completed"),), "observed"),
    ("SUPPORTS", "a_outcome_1", "a_experience", (("interaction_event", "completed"),), "hypothesis"),
    ("APPLIES_TO", "a_experience", "a_scenario", (("raw_document", "scene"),), "hypothesis"),
])
def test_structured_relations_and_conservative_status(archive, kind, source, target, refs, expected):
    result, _, _, _ = check(archive, relations=[relation(source, target, kind, *refs)])
    assert_one(result, expected)
    if kind == "PRODUCED":
        assert "reported_completed" in result.accepted_relations[0].reason_codes
    if kind == "EVALUATED_IN":
        assert "submission_strategy_matched" in result.accepted_relations[0].reason_codes


@pytest.mark.parametrize("kind,source,target,refs", [
    ("HAS_PROBLEM", "a_scenario", "p1", (("raw_document", "problem-error"),)),
    ("OBSERVED_IN", "p1", "a_scenario", (("raw_document", "problem-error"),)),
    ("MAY_BE_CAUSED_BY", "p1", "c1", (("raw_document", "problem-error"),)),
    ("ADDRESSES", "a_strategy_1", "p1", (("raw_document", "problem-error"), ("interaction_event", "submitted"))),
])
def test_problem_and_cause_relations_remain_hypotheses(archive, kind, source, target, refs):
    with_problem(archive)
    result, _, _, _ = check(archive, entities=p_and_c(), relations=[relation(source, target, kind, *refs)])
    assert_one(result, "hypothesis")


@pytest.mark.parametrize("kind,source,target,refs", [
    ("HAS_PROBLEM", "a_scenario", "p1", (("raw_document", "problem-error"),)),
    ("OBSERVED_IN", "p1", "a_scenario", (("raw_document", "problem-error"),)),
    ("MAY_BE_CAUSED_BY", "p1", "c1", (("raw_document", "problem-error"),)),
    ("ADDRESSES", "a_strategy_1", "p1", (("raw_document", "problem-error"),)),
    ("EVALUATED_IN", "a_strategy_1", "a_experiment_1", (("interaction_event", "submitted"),)),
    ("PRODUCED", "a_experiment_1", "a_outcome_1", (("interaction_event", "completed"),)),
    ("SUPPORTS", "a_outcome_1", "a_experience", (("interaction_event", "completed"),)),
    ("APPLIES_TO", "a_experience", "a_scenario", (("raw_document", "scene"),)),
    ("DERIVED_FROM", "a_experience", "a_outcome_1", (("interaction_event", "completed"),)),
])
def test_every_reverse_direction_is_rejected(archive, kind, source, target, refs):
    with_problem(archive)
    evidence, extraction, _ = pipeline(archive, entities=p_and_c())
    forged = GraphRelationCandidate(target, source, kind, "reverse", tuple(CandidateEvidenceRef(*r) for r in refs))
    result = GraphValidator().validate(evidence, replace(extraction, relations=(forged,)))
    assert_one(result, reason="invalid_relation_direction")


@pytest.mark.parametrize("refs,reason", [
    ((), "missing_direct_evidence"),
    ((("raw_document", "old-error"),), "evidence_not_current_direct"),
    ((("raw_document", "other-scene"),), "evidence_not_current_direct"),
    ((("raw_document", "missing"),), "evidence_not_current_direct"),
    ((("raw_document", "allocation"),), "evidence_not_current_direct"),
    ((("raw_document", "scene"), ("raw_document", "scene")), "duplicate_evidence_reference"),
    ((("raw_document", "scene"),), "completion_evidence_missing"),
])
def test_relation_evidence_must_be_direct_unique_and_relevant(archive, refs, reason):
    evidence, extraction, _ = pipeline(archive)
    forged = GraphRelationCandidate("a_experiment_1", "a_outcome_1", "PRODUCED", "claimed",
                                    tuple(CandidateEvidenceRef(*r) for r in refs))
    result = GraphValidator().validate(evidence, replace(extraction, relations=(forged,)))
    assert_one(result, reason=reason)


def test_undefined_endpoint_and_duplicate_relation_have_codes(archive):
    evidence, extraction, _ = pipeline(archive)
    valid = GraphRelationCandidate("a_strategy_1", "a_experiment_1", "EVALUATED_IN", "submitted",
                                   (CandidateEvidenceRef("interaction_event", "submitted"),))
    unknown = replace(valid, target_local_id="missing")
    result = GraphValidator().validate(evidence, replace(extraction, relations=(valid, valid, unknown)))
    assert len(result.accepted_relations) == 1
    assert [item.reason_code for item in result.rejected_relations] == ["duplicate_relation", "undefined_endpoint"]


def test_submitted_only_proves_participation_not_outcome(archive):
    with sqlite3.connect(archive) as db:
        db.execute("DELETE FROM interaction_events WHERE event_id IN ('started','completed')")
        set_refs(db, [ref("raw_document", "scene"), ref("interaction_event", "submitted")])
    result, evidence, extraction, _ = check(archive, relations=[relation("a_strategy_1", "a_experiment_1", "EVALUATED_IN",
                                                                    ("interaction_event", "submitted"))])
    assert_one(result, "observed")
    assert not any(item.entity_type == "Outcome" for item in result.entities)
    fake_outcome = GraphEntityCandidate("a_outcome_1", "Outcome", "forged", origin="deterministic",
                                        anchor={"experiment_id": "candidate", "level": "result_recomputed"})
    with pytest.raises(GraphValidationError):
        GraphValidator().validate(evidence, replace(extraction, entities=extraction.entities + (fake_outcome,)))


@pytest.mark.parametrize("terminal", ["running", "failed", "cancelled"])
def test_incomplete_experiment_cannot_produce_outcome(archive, terminal):
    with sqlite3.connect(archive) as db:
        db.execute("DELETE FROM interaction_events WHERE event_id IN ('started','completed')")
        references = [ref("raw_document", "scene"), ref("interaction_event", "submitted")]
        if terminal != "running":
            put_event(db, terminal, 2, "job_" + terminal, {"job_id": "candidate", "kind": "experiment", "status": terminal})
            references.append(ref("interaction_event", terminal))
        else:
            put_event(db, "started-again", 2, "job_started", {"job_id": "candidate", "kind": "experiment", "status": "running"})
            references.append(ref("interaction_event", "started-again"))
        set_refs(db, references)
    result, evidence, extraction, _ = check(archive)
    assert not any(item.entity_type == "Outcome" for item in result.entities)
    assert evidence.experiment_facts[0].status == terminal
    assert evidence.experiment_facts[0].expected_value is None
    assert extraction.relations == ()


def test_recomputed_level_is_preserved_without_score_change(archive):
    add_allocation(archive)
    result, evidence, _, _ = check(archive, relations=[relation("a_experiment_1", "a_outcome_1", "PRODUCED",
                                                              ("interaction_event", "completed"))])
    assert_one(result, "observed", "result_recomputed")
    assert evidence.experiment_facts[0].expected_value == 10.0
    assert result.entities[-1].properties["expected_value"] == 10.0


def test_real_reflection_provenance_does_not_prove_free_text_support(archive):
    add_reflection(archive)
    relations = [relation("a_outcome_1", "a_experience", "SUPPORTS",
                          ("interaction_event", "completed"), ("raw_document", "reflection-doc")),
                 relation("a_experience", "a_outcome_1", "DERIVED_FROM", ("raw_document", "reflection-doc"))]
    result, evidence, _, _ = check(archive, relations=relations, authority=archive)
    assert evidence.authoritative_reflections[0].authority_verified is True
    assert [item.status for item in result.accepted_relations] == ["hypothesis", "observed"]
    assert result.rejected_relations == ()


@pytest.mark.parametrize("rule", [
    "failed to improve expected value", "unable to improve", "期望价值提升不明显",
    "没有明显改善", "no change", "没有变化"])
def test_negated_experience_rule_never_becomes_observed(archive, rule):
    add_reflection(archive)
    with sqlite3.connect(archive) as db:
        content = json.loads(db.execute("SELECT content_json FROM memory_versions WHERE memory_id='m'").fetchone()[0])
        content["experience_rule"] = rule
        db.execute("UPDATE memory_versions SET content_json=? WHERE memory_id='m'", (encoded(content),))
    result, _, _, _ = check(archive, relations=[relation("a_outcome_1", "a_experience", "SUPPORTS",
                                                          ("interaction_event", "completed"),
                                                          ("raw_document", "reflection-doc"))], authority=archive)
    assert_one(result, "hypothesis", "authority_verified_semantics_unproven")


def test_missing_authority_remains_hypothesis(archive):
    add_reflection(archive)
    result, evidence, _, _ = check(archive, relations=[relation("a_outcome_1", "a_experience", "SUPPORTS",
                                                              ("interaction_event", "completed"),
                                                              ("raw_document", "reflection-doc"))])
    assert evidence.authoritative_reflections == ()
    assert_one(result, "hypothesis")


def test_unrelated_scene_document_does_not_prove_problem(archive):
    result, _, _, _ = check(archive, entities=[problem()], relations=[relation("a_scenario", "p1", "HAS_PROBLEM",
                                                                          ("raw_document", "scene"))])
    assert_one(result, reason="problem_evidence_missing")


def test_unrelated_error_document_does_not_support_fabricated_problem(archive):
    with_problem(archive)
    candidate = problem(name="invented radiation failure",
                        evidence_refs=[cited("raw_document", "problem-error")])
    result, _, _, _ = check(archive, entities=[candidate], relations=[relation(
        "a_scenario", "p1", "HAS_PROBLEM", ("raw_document", "problem-error"))])
    assert_one(result, reason="problem_evidence_missing")


def test_deterministic_validation_has_no_model_or_database_side_effects(archive, monkeypatch):
    evidence, extraction, provider = pipeline(archive, relations=[relation("a_strategy_1", "a_experiment_1", "EVALUATED_IN",
                                                                            ("interaction_event", "submitted"))])
    before = tables(archive)
    streamed = provider.streamed
    def prohibited(*_args, **_kwargs):
        raise AssertionError("GraphValidator must not open SQLite or source files")
    monkeypatch.setattr(sqlite3, "connect", prohibited)
    monkeypatch.setattr("pathlib.Path.open", prohibited)
    first = GraphValidator().validate(evidence, extraction)
    second = GraphValidator().validate(evidence, extraction)
    assert first == second and provider.streamed == streamed
    monkeypatch.undo()
    assert before == tables(archive)


def test_addesses_requires_cited_submission_as_well_as_problem(archive):
    with_problem(archive)
    result, _, _, _ = check(archive, entities=p_and_c(), relations=[relation(
        "a_strategy_1", "p1", "ADDRESSES", ("raw_document", "problem-error"))])
    assert_one(result, reason="strategy_submission_evidence_missing")


@pytest.mark.parametrize("kind,source,target,required", [
    ("EVALUATED_IN", "a_strategy_1", "a_experiment_1", "submission_evidence_missing"),
    ("PRODUCED", "a_experiment_1", "a_outcome_1", "completion_evidence_missing"),
    ("SUPPORTS", "a_outcome_1", "a_experience", "completion_evidence_missing"),
])
def test_unrelated_current_source_cannot_prove_experiment_relation(archive, kind, source, target, required):
    result, _, _, _ = check(archive, relations=[relation(source, target, kind, ("raw_document", "scene"))])
    assert_one(result, reason=required)


def test_historical_and_auxiliary_documents_are_not_direct_relations(archive):
    add_allocation(archive)
    evidence, extraction, _ = pipeline(archive)
    for identifier in ("old-error", "allocation", "other-scene"):
        candidate = GraphRelationCandidate("a_experiment_1", "a_outcome_1", "PRODUCED", "untrusted",
                                           (CandidateEvidenceRef("raw_document", identifier),))
        result = GraphValidator().validate(evidence, replace(extraction, relations=(candidate,)))
        assert_one(result, reason="evidence_not_current_direct")


def test_model_output_document_cannot_be_evidence(archive):
    with sqlite3.connect(archive) as db:
        put_doc(db, "model-note", "model_output", "AI claims result")
        refs = json.loads(db.execute("SELECT evidence_json FROM memory_versions WHERE memory_id='m'").fetchone()[0])["evidence"]
        set_refs(db, refs + [ref("raw_document", "model-note")])
    evidence, extraction, _ = pipeline(archive)
    candidate = GraphRelationCandidate("a_experiment_1", "a_outcome_1", "PRODUCED", "AI said so",
                                       (CandidateEvidenceRef("raw_document", "model-note"),))
    result = GraphValidator().validate(evidence, replace(extraction, relations=(candidate,)))
    assert_one(result, reason="evidence_not_current_direct")


def test_auxiliary_scene_is_context_not_direct(archive):
    with sqlite3.connect(archive) as db:
        set_refs(db, [ref("interaction_event", "submitted"), ref("interaction_event", "started"),
                      ref("interaction_event", "completed")])
    evidence, extraction, _ = pipeline(archive)
    scenario = next(item for item in extraction.entities if item.entity_type == "Scenario")
    assert scenario.evidence_refs == ()
    candidate = GraphRelationCandidate("a_experience", "a_scenario", "APPLIES_TO", "context only",
                                       (CandidateEvidenceRef("raw_document", "scene"),))
    result = GraphValidator().validate(evidence, replace(extraction, relations=(candidate,)))
    assert_one(result, reason="evidence_not_current_direct")


def test_rejected_reflection_cannot_support_even_as_hypothesis(archive):
    from rade_tasks.knowledge import KnowledgeService, ReflectionProposal, ReflectionSource
    from rade_tasks.scene import SceneState
    from test_graph_evidence import SCENE, SCENE_DIGEST

    def no_experiment(_identifier):
        raise ValueError("experiment missing")

    rejected = KnowledgeService(archive).propose(
        ReflectionProposal("hypothesis", "conclusion", "baseline", "candidate", "improved"),
        ReflectionSource("session-a", "run-a", "scene.json", SCENE_DIGEST, "scene.json"),
        SceneState(SCENE), no_experiment)
    assert rejected["status"] == "rejected"
    with sqlite3.connect(archive) as db:
        put_doc(db, "rejected-doc", "reflection", encoded(rejected),
                metadata={"source": "reflections.payload", "reflection_id": rejected["reflection_id"],
                          "status": "rejected"})
        db.execute("UPDATE memories SET source_reflection_id=? WHERE memory_id='m'", (rejected["reflection_id"],))
        refs = json.loads(db.execute("SELECT evidence_json FROM memory_versions WHERE memory_id='m'").fetchone()[0])["evidence"]
        set_refs(db, refs + [ref("raw_document", "rejected-doc")])
    result, evidence, _, _ = check(archive, relations=[relation("a_outcome_1", "a_experience", "SUPPORTS",
                                                              ("interaction_event", "completed"),
                                                              ("raw_document", "rejected-doc"))], authority=archive)
    assert evidence.authoritative_reflections[0].status == "rejected"
    assert_one(result, reason="reflection_rejected")


def test_derived_from_without_provenance_is_rejected(archive):
    result, _, _, _ = check(archive, relations=[relation("a_experience", "a_outcome_1", "DERIVED_FROM",
                                                      ("interaction_event", "completed"))])
    assert_one(result, reason="source_link_missing")


def test_reflection_identity_mismatch_is_rejected_by_4b(archive):
    add_reflection(archive)
    with sqlite3.connect(archive) as db:
        db.execute("UPDATE memories SET source_reflection_id='forged' WHERE memory_id='m'")
    from rade_memory import EvidenceValidationError
    with pytest.raises(EvidenceValidationError, match="identity"):
        validate_graph_evidence(load_graph_input(archive, "m"), reflections_database=archive)


def test_valid_and_invalid_candidates_are_separated_without_mutation(archive):
    evidence, extraction, _ = pipeline(archive)
    valid = GraphRelationCandidate("a_strategy_1", "a_experiment_1", "EVALUATED_IN", "observed?",
                                   (CandidateEvidenceRef("interaction_event", "submitted"),))
    invalid = GraphRelationCandidate("a_experiment_1", "a_strategy_1", "EVALUATED_IN", "observed?",
                                     (CandidateEvidenceRef("interaction_event", "submitted"),))
    original = replace(extraction, relations=(valid, invalid))
    first = GraphValidator().validate(evidence, original)
    second = GraphValidator().validate(evidence, original)
    assert first == second
    assert len(first.accepted_relations) == len(first.rejected_relations) == 1
    assert first.accepted_relations[0].status == "observed"
    assert first.rejected_relations[0].reason_code == "invalid_relation_direction"
    assert original.relations == (valid, invalid)
    with pytest.raises(FrozenInstanceError):
        first.accepted_relations[0].status = "validated"


def test_result_copies_entity_containers(archive):
    evidence, extraction, _ = pipeline(archive)
    result = GraphValidator().validate(evidence, extraction)
    assert result.entities is not extraction.entities
    assert result.entities[0] is not extraction.entities[0]
    assert result.entities[0].anchor == extraction.entities[0].anchor
    with pytest.raises((TypeError, AttributeError)):
        result.entities[0].anchor["scene_run_id"] = "other"


@pytest.mark.parametrize("source_type,source_id,reason", [
    ("alien", "scene", "invalid_evidence_reference"),
    ("raw_document", "", "invalid_evidence_reference"),
    ("interaction_event", "unknown", "evidence_not_current_direct"),
])
def test_invalid_evidence_reference_has_explicit_code(archive, source_type, source_id, reason):
    evidence, extraction, _ = pipeline(archive)
    candidate = GraphRelationCandidate("a_experiment_1", "a_outcome_1", "PRODUCED", "forged",
                                       (CandidateEvidenceRef(source_type, source_id),))
    result = GraphValidator().validate(evidence, replace(extraction, relations=(candidate,)))
    assert_one(result, reason=reason)


def test_missing_original_scene_cannot_create_scenario_anchor(archive):
    with sqlite3.connect(archive) as db:
        db.execute("DELETE FROM raw_documents WHERE document_id='scene'")
        set_refs(db, [ref("interaction_event", "submitted"), ref("interaction_event", "started"),
                      ref("interaction_event", "completed")])
    result, evidence, _, _ = check(archive)
    assert evidence.scene is None
    assert all(item.entity_type != "Scenario" for item in result.entities)


def test_unverified_completed_payload_cannot_create_outcome(archive):
    with sqlite3.connect(archive) as db:
        payload = json.loads(db.execute("SELECT payload_json FROM interaction_events WHERE event_id='completed'").fetchone()[0])
        payload.pop("result_summary")
        db.execute("UPDATE interaction_events SET payload_json=? WHERE event_id='completed'", (encoded(payload),))
    result, evidence, _, _ = check(archive)
    assert evidence.experiment_facts[0].level == "integrity_verified"
    assert evidence.experiment_facts[0].expected_value is None
    assert all(item.entity_type != "Outcome" for item in result.entities)


def test_verified_reflection_without_authority_keeps_derived_from_tentative(archive):
    add_reflection(archive)
    result, evidence, _, _ = check(archive, relations=[relation("a_experience", "a_outcome_1", "DERIVED_FROM",
                                                              ("raw_document", "reflection-doc"))])
    assert evidence.authoritative_reflections == ()
    assert_one(result, "hypothesis", "authority_not_verified")


@pytest.mark.parametrize("kind,source,target,refs", [
    ("HAS_PROBLEM", "a_scenario", "p1", (("raw_document", "problem-error"),)),
    ("MAY_BE_CAUSED_BY", "p1", "c1", (("raw_document", "problem-error"),)),
    ("ADDRESSES", "a_strategy_1", "p1", (("raw_document", "problem-error"), ("interaction_event", "submitted"))),
    ("OBSERVED_IN", "p1", "a_scenario", (("raw_document", "problem-error"),)),
])
def test_model_rationale_cannot_upgrade_problem_relation(archive, kind, source, target, refs):
    with_problem(archive)
    proposed = relation(source, target, kind, *refs)
    proposed["rationale"] = "verified observed high confidence proven"
    result, _, _, _ = check(archive, entities=p_and_c(), relations=[proposed])
    assert_one(result, "hypothesis")


def test_model_rationale_cannot_upgrade_supports(archive):
    add_reflection(archive)
    proposed = relation("a_outcome_1", "a_experience", "SUPPORTS",
                        ("interaction_event", "completed"), ("raw_document", "reflection-doc"))
    proposed["rationale"] = "verified observed high confidence proven"
    result, _, _, _ = check(archive, relations=[proposed], authority=archive)
    assert_one(result, "hypothesis", "authority_verified_semantics_unproven")


def test_model_status_attribute_cannot_override_validation(archive):
    evidence, extraction, _ = pipeline(archive)
    candidate = GraphRelationCandidate("a_outcome_1", "a_experience", "SUPPORTS", "validated",
                                       (CandidateEvidenceRef("interaction_event", "completed"),))
    object.__setattr__(candidate, "status", "validated")
    result = GraphValidator().validate(evidence, replace(extraction, relations=(candidate,)))
    assert_one(result, "hypothesis")


@pytest.mark.parametrize("forged_status", ["completed", "validated", "successful"])
def test_experiment_anchor_cannot_be_promoted_from_submitted(archive, forged_status):
    with sqlite3.connect(archive) as db:
        db.execute("DELETE FROM interaction_events WHERE event_id IN ('started','completed')")
        set_refs(db, [ref("raw_document", "scene"), ref("interaction_event", "submitted")])
    evidence, extraction, _ = pipeline(archive)
    entities = list(extraction.entities)
    index = next(i for i, entity in enumerate(entities) if entity.entity_type == "Experiment")
    fake = dict(entities[index].anchor)
    fake["status"] = forged_status
    entities[index] = replace(entities[index], anchor=fake)
    with pytest.raises(GraphValidationError, match="forged deterministic anchor"):
        GraphValidator().validate(evidence, replace(extraction, entities=tuple(entities)))


def test_computed_outcome_score_cannot_be_changed_after_4b(archive):
    add_allocation(archive)
    evidence, extraction, _ = pipeline(archive)
    entities = list(extraction.entities)
    index = next(i for i, entity in enumerate(entities) if entity.entity_type == "Outcome")
    entities[index] = replace(entities[index], properties={"expected_value": 11.0})
    with pytest.raises(GraphValidationError, match="forged deterministic anchor"):
        GraphValidator().validate(evidence, replace(extraction, entities=tuple(entities)))


@pytest.mark.parametrize("bad_field,bad_value", [
    ("source_local_id", []), ("target_local_id", None),
    ("relation_type", 10), ("rationale", " "),
])
def test_malformed_relation_fields_have_rejection_code(archive, bad_field, bad_value):
    evidence, extraction, _ = pipeline(archive)
    candidate = GraphRelationCandidate("a_strategy_1", "a_experiment_1", "EVALUATED_IN", "submitted",
                                       (CandidateEvidenceRef("interaction_event", "submitted"),))
    result = GraphValidator().validate(evidence, replace(extraction, relations=(replace(candidate, **{bad_field: bad_value}),)))
    assert_one(result, reason="invalid_relation_fields")


def add_second_real_experiment(path):
    with sqlite3.connect(path) as db:
        put_event(db, "baseline-submitted", 4, "job_submitted",
                  {"job_id": "baseline", "kind": "experiment", "status": "submitted",
                   "details": {"task_id": "run-a", "strategy_id": "strategy-b",
                               "config_id": "config-baseline", "version": "1", "seed": "7"}})
        put_event(db, "baseline-started", 5, "job_started",
                  {"job_id": "baseline", "kind": "experiment", "status": "running"})
        digest = sha256(encoded({"allocation": [None, 1]}).encode()).hexdigest()
        put_event(db, "baseline-completed", 6, "job_completed",
                  {"job_id": "baseline", "kind": "experiment", "status": "completed",
                   "result_summary": {"status": "completed", "valid": True,
                                      "metrics": {"expected_value": 5.0},
                                      "result_ref": "baseline.json", "allocation_digest": digest}})
        refs = json.loads(db.execute("SELECT evidence_json FROM memory_versions WHERE memory_id='m'").fetchone()[0])["evidence"]
        set_refs(db, refs + [ref("interaction_event", "baseline-submitted"),
                             ref("interaction_event", "baseline-started"),
                             ref("interaction_event", "baseline-completed")])


def test_two_real_experiments_reject_cross_strategy_relation(archive):
    add_second_real_experiment(archive)
    result, evidence, _, _ = check(archive, relations=[relation(
        "a_strategy_1", "a_experiment_1", "EVALUATED_IN",
        ("interaction_event", "baseline-submitted"))])
    assert {fact.strategy_id for fact in evidence.experiment_facts} == {"strategy-a", "strategy-b"}
    assert_one(result, reason="strategy_experiment_mismatch")


def test_verified_reflection_rejects_wrong_experiment_outcome(archive):
    add_reflection(archive)
    add_second_real_experiment(archive)
    result, evidence, _, _ = check(archive, relations=[relation(
        "a_outcome_1", "a_experience", "SUPPORTS",
        ("interaction_event", "baseline-completed"),
        ("raw_document", "reflection-doc"))], authority=archive)
    assert evidence.authoritative_reflections[0].authority_verified
    assert_one(result, reason="reflection_identity_mismatch")


def test_reflection_from_other_scene_cannot_reach_4d(archive):
    from rade_memory import EvidenceValidationError
    result = add_reflection(archive, task_id="run-b", session_id="session-b")
    assert result["status"] == "verified"
    with sqlite3.connect(archive) as db:
        db.execute("UPDATE raw_documents SET scene_run_id='run-a' WHERE document_id='reflection-doc-b'")
        db.execute("UPDATE memories SET source_reflection_id=? WHERE memory_id='m'", (result["reflection_id"],))
        refs = json.loads(db.execute("SELECT evidence_json FROM memory_versions WHERE memory_id='m'").fetchone()[0])["evidence"]
        set_refs(db, refs + [ref("raw_document", "reflection-doc-b")])
    with pytest.raises(EvidenceValidationError, match="scene|session"):
        validate_graph_evidence(load_graph_input(archive, "m"), reflections_database=archive)


def test_reflection_and_journal_score_contradiction_cannot_reach_4d(archive):
    from rade_memory import EvidenceValidationError
    add_reflection(archive)
    with sqlite3.connect(archive) as db:
        payload = json.loads(db.execute("SELECT payload_json FROM interaction_events WHERE event_id='completed'").fetchone()[0])
        payload["result_summary"]["metrics"]["expected_value"] = 11.0
        db.execute("UPDATE interaction_events SET payload_json=? WHERE event_id='completed'", (encoded(payload),))
    with pytest.raises(EvidenceValidationError, match="score"):
        validate_graph_evidence(load_graph_input(archive, "m"), reflections_database=archive)


def test_wrong_allocation_cannot_become_recomputed_outcome(archive):
    from rade_memory import EvidenceValidationError
    add_allocation(archive, content='{"allocation":[1,0]}')
    with pytest.raises(EvidenceValidationError, match="digest|score"):
        validate_graph_evidence(load_graph_input(archive, "m"))


def test_4a_4b_4c_inputs_remain_equal_after_validation(archive):
    evidence, extraction, _ = pipeline(archive)
    before_source = repr(evidence.source)
    before_evidence = repr(evidence)
    before_extraction = repr(extraction)
    result = GraphValidator().validate(evidence, extraction)
    assert result.entities
    assert repr(evidence.source) == before_source
    assert repr(evidence) == before_evidence
    assert repr(extraction) == before_extraction


def test_4d1_mixed_experiment_submissions_are_rejected(archive):
    add_second_real_experiment(archive)
    evidence, extraction, _ = pipeline(archive)
    strategy = next(item for item in extraction.entities
                    if item.entity_type == "Strategy" and item.anchor["strategy_id"] == "strategy-a")
    experiment = next(item for item in extraction.entities
                      if item.entity_type == "Experiment" and item.anchor["experiment_id"] == "candidate")
    candidate = GraphRelationCandidate(
        strategy.local_id, experiment.local_id, "EVALUATED_IN", "candidate",
        (CandidateEvidenceRef("interaction_event", "submitted"),
         CandidateEvidenceRef("interaction_event", "baseline-submitted")))
    result = GraphValidator().validate(evidence, replace(extraction, relations=(candidate,)))
    assert result.accepted_relations == ()
    assert result.rejected_relations[0].reason_code == "irrelevant_relation_evidence"


def test_4d1_completed_result_with_unrelated_error_is_rejected(archive):
    with sqlite3.connect(archive) as db:
        put_doc(db, "problem-error", "error", '{"error":"unrelated failure"}')
        refs = json.loads(db.execute("SELECT evidence_json FROM memory_versions WHERE memory_id='m'").fetchone()[0])["evidence"]
        set_refs(db, refs + [ref("raw_document", "problem-error")])
    evidence, extraction, _ = pipeline(archive)
    candidate = GraphRelationCandidate(
        "a_experiment_1", "a_outcome_1", "PRODUCED", "completed",
        (CandidateEvidenceRef("interaction_event", "completed"),
         CandidateEvidenceRef("raw_document", "problem-error")))
    result = GraphValidator().validate(evidence, replace(extraction, relations=(candidate,)))
    assert result.accepted_relations == ()
    assert result.rejected_relations[0].reason_code == "irrelevant_relation_evidence"


def test_4d1_other_experiment_completion_cannot_join_produced(archive):
    add_second_real_experiment(archive)
    evidence, extraction, _ = pipeline(archive)
    experiment = next(item for item in extraction.entities
                      if item.entity_type == "Experiment" and item.anchor["experiment_id"] == "candidate")
    outcome = next(item for item in extraction.entities
                   if item.entity_type == "Outcome" and item.anchor["experiment_id"] == "candidate")
    candidate = GraphRelationCandidate(
        experiment.local_id, outcome.local_id, "PRODUCED", "completed",
        (CandidateEvidenceRef("interaction_event", "completed"),
         CandidateEvidenceRef("interaction_event", "baseline-completed")))
    result = GraphValidator().validate(evidence, replace(extraction, relations=(candidate,)))
    assert result.accepted_relations == ()
    assert result.rejected_relations[0].reason_code == "irrelevant_relation_evidence"


def test_4d1_correct_structured_evidence_still_observed(archive):
    evidence, extraction, _ = pipeline(archive)
    relations = (
        GraphRelationCandidate("a_strategy_1", "a_experiment_1", "EVALUATED_IN", "submitted",
                               (CandidateEvidenceRef("interaction_event", "submitted"),)),
        GraphRelationCandidate("a_experiment_1", "a_outcome_1", "PRODUCED", "completed",
                               (CandidateEvidenceRef("interaction_event", "completed"),)),
    )
    result = GraphValidator().validate(evidence, replace(extraction, relations=relations))
    assert [item.status for item in result.accepted_relations] == ["observed", "observed"]
    assert result.rejected_relations == ()


@pytest.mark.parametrize("kind,source,target,good,extra", [
    ("EVALUATED_IN", "a_strategy_1", "a_experiment_1", "submitted", "problem-error"),
    ("PRODUCED", "a_experiment_1", "a_outcome_1", "completed", "problem-error"),
    ("SUPPORTS", "a_outcome_1", "a_experience", "completed", "problem-error"),
    ("APPLIES_TO", "a_experience", "a_scenario", "scene", "problem-error"),
])
def test_4d1_error_document_cannot_ride_on_unrelated_relation(archive, kind, source, target, good, extra):
    with sqlite3.connect(archive) as db:
        put_doc(db, "problem-error", "error", '{"error":"unrelated failure"}')
        refs = json.loads(db.execute("SELECT evidence_json FROM memory_versions WHERE memory_id='m'").fetchone()[0])["evidence"]
        set_refs(db, refs + [ref("raw_document", "problem-error")])
    evidence, extraction, _ = pipeline(archive)
    good_kind = "raw_document" if good == "scene" else "interaction_event"
    candidate = GraphRelationCandidate(source, target, kind, "mixed",
                                       (CandidateEvidenceRef(good_kind, good),
                                        CandidateEvidenceRef("raw_document", extra)))
    result = GraphValidator().validate(evidence, replace(extraction, relations=(candidate,)))
    assert result.accepted_relations == ()
    assert [item.reason_code for item in result.rejected_relations] == ["irrelevant_relation_evidence"]


def test_4d1_addresess_rejects_other_strategy_submission(archive):
    with_problem(archive)
    add_second_real_experiment(archive)
    evidence, extraction, _ = pipeline(archive, entities=p_and_c())
    strategy = next(item for item in extraction.entities
                    if item.entity_type == "Strategy" and item.anchor["strategy_id"] == "strategy-a")
    candidate = GraphRelationCandidate(strategy.local_id, "p1", "ADDRESSES", "mixed",
                                       (CandidateEvidenceRef("raw_document", "problem-error"),
                                        CandidateEvidenceRef("interaction_event", "submitted"),
                                        CandidateEvidenceRef("interaction_event", "baseline-submitted")))
    result = GraphValidator().validate(evidence, replace(extraction, relations=(candidate,)))
    assert result.accepted_relations == ()
    assert result.rejected_relations[0].reason_code == "irrelevant_relation_evidence"


@pytest.mark.parametrize("kind,source,target", [
    ("HAS_PROBLEM", "a_scenario", "p1"),
    ("OBSERVED_IN", "p1", "a_scenario"),
    ("MAY_BE_CAUSED_BY", "p1", "c1"),
])
def test_4d1_problem_relations_reject_unrelated_current_event(archive, kind, source, target):
    with_problem(archive)
    evidence, extraction, _ = pipeline(archive, entities=p_and_c())
    candidate = GraphRelationCandidate(source, target, kind, "mixed",
                                       (CandidateEvidenceRef("raw_document", "problem-error"),
                                        CandidateEvidenceRef("interaction_event", "completed")))
    result = GraphValidator().validate(evidence, replace(extraction, relations=(candidate,)))
    assert result.accepted_relations == ()
    assert result.rejected_relations[0].reason_code == "irrelevant_relation_evidence"


def test_4d1_derived_from_rejects_other_experiment_completion(archive):
    add_reflection(archive)
    add_second_real_experiment(archive)
    evidence, extraction, _ = pipeline(archive, authority=archive)
    outcome = next(item for item in extraction.entities
                   if item.entity_type == "Outcome" and item.anchor["experiment_id"] == "candidate")
    candidate = GraphRelationCandidate("a_experience", outcome.local_id, "DERIVED_FROM", "mixed",
                                       (CandidateEvidenceRef("raw_document", "reflection-doc"),
                                        CandidateEvidenceRef("interaction_event", "baseline-completed")))
    result = GraphValidator().validate(evidence, replace(extraction, relations=(candidate,)))
    assert result.accepted_relations == ()
    assert result.rejected_relations[0].reason_code == "irrelevant_relation_evidence"


def test_4d1_supports_rejects_other_experiment_completion(archive):
    add_reflection(archive)
    add_second_real_experiment(archive)
    evidence, extraction, _ = pipeline(archive, authority=archive)
    outcome = next(item for item in extraction.entities
                   if item.entity_type == "Outcome" and item.anchor["experiment_id"] == "candidate")
    candidate = GraphRelationCandidate(outcome.local_id, "a_experience", "SUPPORTS", "mixed",
                                       (CandidateEvidenceRef("interaction_event", "completed"),
                                        CandidateEvidenceRef("raw_document", "reflection-doc"),
                                        CandidateEvidenceRef("interaction_event", "baseline-completed")))
    result = GraphValidator().validate(evidence, replace(extraction, relations=(candidate,)))
    assert result.accepted_relations == ()
    assert result.rejected_relations[0].reason_code == "irrelevant_relation_evidence"


def test_4d1_polluted_relation_does_not_block_valid_relation(archive):
    with sqlite3.connect(archive) as db:
        put_doc(db, "problem-error", "error", '{"error":"unrelated failure"}')
        refs = json.loads(db.execute("SELECT evidence_json FROM memory_versions WHERE memory_id='m'").fetchone()[0])["evidence"]
        set_refs(db, refs + [ref("raw_document", "problem-error")])
    evidence, extraction, _ = pipeline(archive)
    good = GraphRelationCandidate("a_strategy_1", "a_experiment_1", "EVALUATED_IN", "submitted",
                                  (CandidateEvidenceRef("interaction_event", "submitted"),))
    polluted = GraphRelationCandidate("a_experiment_1", "a_outcome_1", "PRODUCED", "mixed",
                                      (CandidateEvidenceRef("interaction_event", "completed"),
                                       CandidateEvidenceRef("raw_document", "problem-error")))
    before = tables(archive)
    candidate = replace(extraction, relations=(good, polluted))
    first = GraphValidator().validate(evidence, candidate)
    second = GraphValidator().validate(evidence, candidate)
    assert first == second
    assert [item.status for item in first.accepted_relations] == ["observed"]
    assert [item.reason_code for item in first.rejected_relations] == ["irrelevant_relation_evidence"]
    assert first.evidence_fingerprint == evidence.fingerprint
    assert candidate.relations == (good, polluted)
    assert before == tables(archive)


def test_4d1_matching_allocation_can_support_produced(archive):
    add_allocation(archive)
    with sqlite3.connect(archive) as db:
        refs = json.loads(db.execute("SELECT evidence_json FROM memory_versions WHERE memory_id='m'").fetchone()[0])["evidence"]
        set_refs(db, refs + [ref("raw_document", "allocation")])
    evidence, extraction, _ = pipeline(archive)
    fact, = evidence.experiment_facts
    assert fact.level == "result_recomputed"
    assert fact.allocation_document_id == "allocation"
    candidate = GraphRelationCandidate(
        "a_experiment_1", "a_outcome_1", "PRODUCED", "verified result",
        (CandidateEvidenceRef("interaction_event", "completed"),
         CandidateEvidenceRef("raw_document", "allocation")))
    result = GraphValidator().validate(evidence, replace(extraction, relations=(candidate,)))
    assert result.rejected_relations == ()
    assert result.accepted_relations[0].status == "observed"
    assert result.accepted_relations[0].evidence_refs == candidate.evidence_refs


def test_4d1_other_experiment_allocation_cannot_support_produced(archive):
    add_second_real_experiment(archive)
    baseline_content = encoded({"allocation": [None, 1]})
    with sqlite3.connect(archive) as db:
        put_doc(db, "baseline-allocation", "experiment", baseline_content,
                source_path="baseline.json",
                metadata={"source": "ExperimentRunner allocation", "experiment_id": "baseline",
                          "allocation_digest": sha256(baseline_content.encode()).hexdigest()})
        refs = json.loads(db.execute("SELECT evidence_json FROM memory_versions WHERE memory_id='m'").fetchone()[0])["evidence"]
        set_refs(db, refs + [ref("raw_document", "baseline-allocation")])
    evidence, extraction, _ = pipeline(archive)
    assert next(f for f in evidence.experiment_facts if f.experiment_id == "baseline").allocation_document_id == "baseline-allocation"
    experiment = next(item for item in extraction.entities
                      if item.entity_type == "Experiment" and item.anchor["experiment_id"] == "candidate")
    outcome = next(item for item in extraction.entities
                   if item.entity_type == "Outcome" and item.anchor["experiment_id"] == "candidate")
    candidate = GraphRelationCandidate(
        experiment.local_id, outcome.local_id, "PRODUCED", "mixed results",
        (CandidateEvidenceRef("interaction_event", "completed"),
         CandidateEvidenceRef("raw_document", "baseline-allocation")))
    result = GraphValidator().validate(evidence, replace(extraction, relations=(candidate,)))
    assert result.accepted_relations == ()
    assert result.rejected_relations[0].reason_code == "irrelevant_relation_evidence"


@pytest.mark.parametrize("kind,extra", [
    ("EVALUATED_IN", "baseline-submitted"),
    ("PRODUCED", "baseline-completed"),
])
def test_4d1_wrong_experiment_reference_preserves_required_evidence_error(
        archive, kind, extra):
    add_second_real_experiment(archive)
    evidence, extraction, _ = pipeline(archive)
    entity_type = "Strategy" if kind == "EVALUATED_IN" else "Experiment"
    anchor_key = "strategy_id" if kind == "EVALUATED_IN" else "experiment_id"
    anchor_value = "strategy-a" if kind == "EVALUATED_IN" else "candidate"
    source = next(item.local_id for item in extraction.entities
                  if item.entity_type == entity_type and item.anchor[anchor_key] == anchor_value)
    target_type = "Experiment" if kind == "EVALUATED_IN" else "Outcome"
    target = next(item.local_id for item in extraction.entities
                  if item.entity_type == target_type and item.anchor["experiment_id"] == "candidate")
    candidate = GraphRelationCandidate(source, target, kind, "wrong experiment",
                                       (CandidateEvidenceRef("interaction_event", extra),))
    result = GraphValidator().validate(evidence, replace(extraction, relations=(candidate,)))
    assert result.accepted_relations == ()
    assert result.rejected_relations[0].reason_code == (
        "submission_evidence_missing" if kind == "EVALUATED_IN" else "completion_evidence_missing")
