"""Phase 5C uses real SQLite, KnowledgeService, graph persistence, and 5A."""

import hashlib
import json
import sqlite3
from dataclasses import FrozenInstanceError, replace

import pytest

from agent_core.llm import LLMResponse
from rade_memory import (GraphService, KnowledgeClaimSource, KnowledgeConflictDetector,
                         KnowledgeVerifier, load_graph_input, validate_graph_evidence)
from rade_memory.migrations import initialize_database
from rade_tasks.evaluation import evaluate
from rade_tasks.experiments import ExperimentRecord
from rade_tasks.knowledge import KnowledgeService, ReflectionProposal, ReflectionSource
from rade_tasks.scene import SceneState
from test_graph_service import PipelineFakeProvider
from test_graph_evidence import NOW, SCENE, encoded, ref, tables


SCENE_2 = '{"P":[[0.8,0],[0,0.8]],"v":[10,5]}'


def _digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _document(db, document_id, run, digest, kind, content, metadata, source_path=None):
    db.execute("INSERT INTO raw_documents VALUES (?,?,?,?,?,?,?,?,?)",
               (document_id, run, digest, kind, content, _digest(content),
                source_path, encoded(metadata), NOW))


def _event(db, event_id, run, session, sequence, kind, payload):
    db.execute("INSERT INTO interaction_events VALUES (?,?,?,?,?,?,?,?,?)",
               (event_id, run, session, sequence, kind, run, None, encoded(payload), NOW))


class TwoExperimentProvider(PipelineFakeProvider):
    def stream(self, request, on_text_delta, on_reasoning_delta=None):
        if not request.system_prompt.startswith("You are the RADE knowledge graph"):
            return super().stream(request, on_text_delta, on_reasoning_delta)
        context = json.loads(request.messages[0].content)
        anchors = context["anchors"]
        def local(kind, key, value):
            return next(item["local_id"] for item in anchors
                        if item["entity_type"] == kind and item["anchor"].get(key) == value)
        relations = []
        for fact in context["experiment_facts"]:
            if not fact["submission_event_id"] or not fact["completion_event_id"]:
                continue
            strategy = local("Strategy", "strategy_id", fact["strategy_id"])
            experiment = local("Experiment", "experiment_id", fact["experiment_id"])
            outcome = local("Outcome", "experiment_id", fact["experiment_id"])
            relations.extend((
                {"source_local_id": strategy, "target_local_id": experiment,
                 "relation_type": "EVALUATED_IN", "rationale": "submission",
                 "evidence_refs": [{"source_type": "interaction_event",
                                    "source_id": fact["submission_event_id"]}]},
                {"source_local_id": experiment, "target_local_id": outcome,
                 "relation_type": "PRODUCED", "rationale": "completion",
                 "evidence_refs": [{"source_type": "interaction_event",
                                    "source_id": fact["completion_event_id"]}]},
            ))
        self.calls.append(request)
        return LLMResponse(json.dumps({"entities": [], "relations": relations}, ensure_ascii=False))


def _add_claim(path, index, effect, *, scene_text=SCENE, seed=7, version="1",
               config_suffix="", with_allocation=True, build_graph=True,
               reverse_proposal=False, duplicate_text=False,
               alternative_config: str | None = None):
    run, session, memory = f"run-{index}", f"session-{index}", f"m-{index}"
    digest = _digest(scene_text)
    scene = SceneState(scene_text)
    ref_allocation = [None, 1] if effect == "improved" else [0, None]
    alt_allocation = [0, None] if effect == "improved" else [None, 1]
    if effect == "unchanged":
        ref_allocation = alt_allocation = [0, None]
    allocations = {f"{run}-ref": ref_allocation, f"{run}-alt": alt_allocation}
    profiles = {f"{run}-ref": ("strategy-a", "config-a" + config_suffix),
                f"{run}-alt": ("strategy-b", alternative_config or "config-b" + config_suffix)}

    def lookup(experiment_id):
        allocation = allocations[experiment_id]
        strategy, config = profiles[experiment_id]
        content = encoded({"allocation": allocation})
        record = ExperimentRecord(
            experiment_id, strategy, config, version, seed, 30, digest, run,
            "completed", 1.0, 1.0, True, evaluate(scene.snapshot, allocation), None,
            f"{experiment_id}.json", _digest(content))
        return record, allocation

    reference_id, alternative_id = f"{run}-ref", f"{run}-alt"
    claimed_effect = effect
    if reverse_proposal:
        reference_id, alternative_id = alternative_id, reference_id
        claimed_effect = {"improved": "regressed", "regressed": "improved",
                          "unchanged": "unchanged"}[effect]
    proposal = ReflectionProposal("hypothesis", "conclusion", reference_id, alternative_id,
                                  claimed_effect)
    authority = KnowledgeService(path)
    source = ReflectionSource(session, run, "scene.json", digest, "scene.json")
    if duplicate_text:
        first = authority.propose(proposal, source, scene, lookup)
        proposal = replace(proposal, conclusion="same experiment pair, different wording")
    reflection = authority.propose(proposal, source, scene, lookup)
    if duplicate_text:
        assert reflection["duplicate_of"] == first["reflection_id"]
    assert reflection["status"] == "verified"
    references = []
    with sqlite3.connect(path) as db:
        db.execute("INSERT INTO scene_runs VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                   (run, session, digest, "scene.json", "rethink", "completed",
                    f"{run}-ref", f"{run}-alt", None, None, NOW, NOW, None))
        scene_doc = f"{run}-scene"
        _document(db, scene_doc, run, digest, "scene", scene_text,
                  {"source": "SceneInput.source_path", "digest": digest})
        references.append(ref("raw_document", scene_doc))
        sequence = 0
        for experiment_id in allocations:
            record, allocation = lookup(experiment_id)
            strategy, config = profiles[experiment_id]
            submitted, completed = f"{experiment_id}-submitted", f"{experiment_id}-completed"
            sequence += 1
            _event(db, submitted, run, session, sequence, "job_submitted",
                   {"job_id": experiment_id, "kind": "experiment", "status": "submitted",
                    "details": {"task_id": run, "strategy_id": strategy, "config_id": config,
                                "version": version, "seed": str(seed)}})
            sequence += 1
            _event(db, completed, run, session, sequence, "job_completed",
                   {"job_id": experiment_id, "kind": "experiment", "status": "completed",
                    "result_summary": {"status": "completed", "valid": True,
                                       "metrics": record.metrics, "result_ref": record.result_ref,
                                       "allocation_digest": record.allocation_digest}})
            references.extend((ref("interaction_event", submitted), ref("interaction_event", completed)))
            if with_allocation:
                _document(db, f"{experiment_id}-allocation", run, digest, "experiment",
                          encoded({"allocation": allocation}),
                          {"source": "ExperimentRunner allocation", "experiment_id": experiment_id,
                           "allocation_digest": record.allocation_digest}, record.result_ref)
        reflection_doc = f"{run}-reflection"
        _document(db, reflection_doc, run, digest, "reflection", encoded(reflection),
                  {"source": "reflections.payload", "reflection_id": reflection["reflection_id"],
                   "status": "verified"})
        references.append(ref("raw_document", reflection_doc))
        db.execute("INSERT INTO memories VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                   (memory, "strategy_lesson", run, reflection["reflection_id"],
                    "title", "summary", None, None, None, None, None, "{}", "{}",
                    0.5, "candidate", "llm_extended", NOW, NOW))
        db.execute("INSERT INTO memory_versions VALUES (?,?,?,?,?,?)",
                   (memory, 1, encoded({"title": "title", "evidence": references}),
                    "initial", encoded({"evidence": references}), NOW))
        for offset, item in enumerate(references):
            db.execute("INSERT INTO knowledge_evidence VALUES (?, 'memory', ?, ?, ?, ?, ?)",
                       (f"link-{index}-{offset}", memory, item["source_type"],
                        item["source_id"], item["description"], NOW))
    evidence = validate_graph_evidence(load_graph_input(path, memory, version=1),
                                       reflections_database=path)
    assert evidence.authoritative_reflections[0].authority_verified
    if build_graph:
        result = GraphService(path).build_memory_graph(memory, TwoExperimentProvider())
        assert result.status == "completed", result
    return KnowledgeClaimSource(memory, 1), reflection


def _dataset(tmp_path, effects=("improved", "regressed"), overrides=None):
    path = tmp_path / "authority.sqlite3"
    initialize_database(path)
    sources = []
    reflections = []
    for index, effect in enumerate(effects, 1):
        options = (overrides or {}).get(index, {})
        source, reflection = _add_claim(path, index, effect, **options)
        sources.append(source)
        reflections.append(reflection)
    return path, tuple(sources), tuple(reflections)


def test_c01_opposite_authoritative_recomputed_claims_conflict(tmp_path):
    path, sources, reflections = _dataset(tmp_path)
    before = tables(path)
    result = KnowledgeConflictDetector(path).assess_conflicts(sources)
    assert result.verdict == "conflict_detected" and result.reason_codes == ("opposite_recomputed_effects",)
    assert {claim.observed_effect for claim in result.compared_claims} == {"improved", "regressed"}
    assert {claim.reflection_id for claim in result.compared_claims} == {r["reflection_id"] for r in reflections}
    assert all(claim.verification_level == "result_recomputed" and len(claim.source_refs) >= 7
               for claim in result.compared_claims)
    assert before == tables(path)
    with pytest.raises(FrozenInstanceError):
        result.verdict = "consistent"


def test_reversed_proposal_direction_is_normalized(tmp_path):
    path, sources, reflections = _dataset(
        tmp_path, overrides={2: {"reverse_proposal": True}})
    assert reflections[1]["observed_effect"] == "improved"
    result = KnowledgeConflictDetector(path).assess_conflicts(sources)
    assert result.verdict == "conflict_detected"
    assert result.compared_claims[1].observed_effect == "regressed"


def test_c02_independent_same_direction_claims_are_consistent(tmp_path):
    path, sources, reflections = _dataset(tmp_path, ("improved", "improved"))
    assert all("duplicate_of" not in item for item in reflections)
    assert [item["knowledge_version"] for item in reflections] == [1, 2]
    result = KnowledgeConflictDetector(path).assess_conflicts(sources)
    assert result.verdict == "consistent" and result.reason_codes == ("same_recomputed_effect",)
    assert len(result.compared_claims) == 2


def test_c02_three_independent_same_direction_claims(tmp_path):
    path, sources, reflections = _dataset(tmp_path, ("improved", "improved", "improved"))
    assert [item["knowledge_version"] for item in reflections] == [1, 2, 3]
    result = KnowledgeConflictDetector(path).assess_conflicts(sources)
    assert result.verdict == "consistent"
    assert len({claim.reflection_id for claim in result.compared_claims}) == 3


def test_c03_same_coarse_scope_different_digest_not_comparable(tmp_path):
    path, sources, _ = _dataset(tmp_path, ("improved", "regressed"),
                                overrides={2: {"scene_text": SCENE_2}})
    result = KnowledgeConflictDetector(path).assess_conflicts(sources)
    assert result.verdict == "not_comparable"
    assert result.reason_codes == ("different_scene_digest",)
    assert result.compared_claims[0].knowledge_id == result.compared_claims[1].knowledge_id


def test_c04_profile_version_change_not_comparable(tmp_path):
    path, sources, _ = _dataset(tmp_path, overrides={2: {"version": "2"}})
    result = KnowledgeConflictDetector(path).assess_conflicts(sources)
    assert result.verdict == "not_comparable"
    assert result.reason_codes == ("different_strategy_profile",)


def test_c04_config_change_not_comparable(tmp_path):
    path, sources, _ = _dataset(tmp_path, overrides={2: {"config_suffix": "-new"}})
    result = KnowledgeConflictDetector(path).assess_conflicts(sources)
    assert result.verdict == "not_comparable"
    assert result.reason_codes == ("different_strategy_profile",)


def test_c05_seed_change_not_comparable(tmp_path):
    path, sources, _ = _dataset(tmp_path, overrides={2: {"seed": 8}})
    result = KnowledgeConflictDetector(path).assess_conflicts(sources)
    assert result.verdict == "not_comparable"
    assert result.reason_codes == ("different_strategy_profile",)


def test_c06_duplicate_reflection_is_not_independent(tmp_path):
    path, sources, reflections = _dataset(tmp_path, ("improved", "improved"),
                                          overrides={2: {"duplicate_text": True, "build_graph": False}})
    assert "duplicate_of" in reflections[1]
    assert KnowledgeConflictDetector(path).assess_conflicts(sources).verdict == "insufficient_evidence"


def test_c07_improved_and_unchanged_are_mixed(tmp_path):
    path, sources, _ = _dataset(tmp_path, ("improved", "unchanged"))
    assert KnowledgeConflictDetector(path).assess_conflicts(sources).verdict == "mixed_evidence"


def test_c08_reported_completion_is_insufficient(tmp_path):
    path, sources, _ = _dataset(tmp_path, overrides={2: {"with_allocation": False, "build_graph": False}})
    result = KnowledgeConflictDetector(path).assess_conflicts(sources)
    assert result.verdict == "insufficient_evidence" and "result_not_recomputed" in result.reason_codes


def test_c09_missing_authority_is_unverifiable(tmp_path):
    path, sources, _ = _dataset(tmp_path)
    with sqlite3.connect(path) as db:
        db.execute("DELETE FROM reflections WHERE reflection_id=(SELECT source_reflection_id FROM memories WHERE memory_id=?)",
                   (sources[1].memory_id,))
    assert KnowledgeConflictDetector(path).assess_conflicts(sources).verdict == "unverifiable"


def test_c10_tampered_reflection_is_unverifiable(tmp_path):
    path, sources, _ = _dataset(tmp_path)
    with sqlite3.connect(path) as db:
        db.execute("UPDATE reflections SET payload='{}' WHERE reflection_id=(SELECT source_reflection_id FROM memories WHERE memory_id=?)",
                   (sources[1].memory_id,))
    assert KnowledgeConflictDetector(path).assess_conflicts(sources).verdict == "unverifiable"


def test_c11_allocation_hash_mismatch_is_unverifiable(tmp_path):
    path, sources, _ = _dataset(tmp_path)
    with sqlite3.connect(path) as db:
        db.execute("UPDATE raw_documents SET content='{}' WHERE document_id='run-2-alt-allocation'")
    assert KnowledgeConflictDetector(path).assess_conflicts(sources).verdict == "unverifiable"


def test_c12_score_mismatch_is_unverifiable(tmp_path):
    path, sources, _ = _dataset(tmp_path)
    with sqlite3.connect(path) as db:
        row = db.execute("SELECT payload_json FROM interaction_events WHERE event_id='run-2-alt-completed'").fetchone()
        payload = json.loads(row[0]); payload["result_summary"]["metrics"]["expected_value"] += 1
        db.execute("UPDATE interaction_events SET payload_json=? WHERE event_id='run-2-alt-completed'",
                   (encoded(payload),))
    assert KnowledgeConflictDetector(path).assess_conflicts(sources).verdict == "unverifiable"


def test_c13_llm_text_alone_cannot_form_claim(tmp_path):
    path, sources, _ = _dataset(tmp_path)
    with sqlite3.connect(path) as db:
        db.execute("UPDATE memories SET source_reflection_id=NULL,summary='alternative is worse' WHERE memory_id=?",
                   (sources[1].memory_id,))
    assert KnowledgeConflictDetector(path).assess_conflicts(sources).verdict == "unverifiable"


def test_c14_graph_relation_alone_cannot_form_claim(tmp_path):
    path, sources, _ = _dataset(tmp_path)
    with sqlite3.connect(path) as db:
        db.execute("DELETE FROM raw_documents WHERE document_id='run-2-reflection'")
    assert KnowledgeConflictDetector(path).assess_conflicts(sources).verdict == "unverifiable"


def test_c15_audit_record_cannot_authorize_missing_source(tmp_path):
    path, sources, _ = _dataset(tmp_path)
    from rade_memory import KnowledgeVerificationAuditService
    view = next(v for v in GraphService(path).query_graph(memory_id=sources[1].memory_id,
        memory_version=1, limit=100) if v.relation_type == "PRODUCED")
    audit = KnowledgeVerificationAuditService(path, tmp_path / "audit")
    historical = audit.verify_and_record(memory_id=sources[1].memory_id, relation_id=view.relation_id)
    assert historical.verdict == "evidence_consistent"
    with sqlite3.connect(path) as db:
        db.execute("DELETE FROM raw_documents WHERE document_id='run-2-reflection'")
    assert KnowledgeConflictDetector(path).assess_conflicts(sources).verdict == "unverifiable"


def test_c16_explicit_memory_version_is_fixed(tmp_path):
    path, sources, _ = _dataset(tmp_path)
    with sqlite3.connect(path) as db:
        db.execute("INSERT INTO memory_versions SELECT memory_id, 2, content_json, change_reason, evidence_json, created_at "
                   "FROM memory_versions WHERE memory_id=? AND version=1", (sources[0].memory_id,))
    result = KnowledgeConflictDetector(path).assess_conflicts(sources)
    assert result.verdict == "conflict_detected"
    assert {claim.memory_version for claim in result.compared_claims} == {1}


def test_c17_concurrent_commit_is_rejected(tmp_path, monkeypatch):
    path, sources, _ = _dataset(tmp_path)
    import rade_memory.knowledge_conflict as module
    original = module.GraphService.query_graph
    triggered = False

    def changed(service, **kwargs):
        nonlocal triggered
        result = original(service, **kwargs)
        if not triggered:
            triggered = True
            with sqlite3.connect(path) as db:
                db.execute("UPDATE memories SET updated_at=? WHERE memory_id=?",
                           ("2026-01-02T00:00:00Z", sources[0].memory_id))
        return result

    monkeypatch.setattr(module.GraphService, "query_graph", changed)
    result = KnowledgeConflictDetector(path).assess_conflicts(sources)
    assert result.verdict == "unverifiable" and "concurrent_database_change" in result.reason_codes


def test_c18_read_only_and_missing_graph(tmp_path):
    path, sources, _ = _dataset(tmp_path, overrides={2: {"build_graph": False}})
    before = tables(path)
    result = KnowledgeConflictDetector(path).assess_conflicts(sources)
    assert result.verdict == "unverifiable"
    assert before == tables(path)


def test_unverifiable_source_takes_priority_over_incomplete_source(tmp_path):
    path, sources, _ = _dataset(tmp_path, overrides={1: {"with_allocation": False,
                                                       "build_graph": False}})
    with sqlite3.connect(path) as db:
        db.execute("DELETE FROM raw_documents WHERE document_id='run-2-reflection'")
    for ordered in (sources, tuple(reversed(sources))):
        result = KnowledgeConflictDetector(path).assess_conflicts(ordered)
        assert result.verdict == "unverifiable"
