"""4F service tests exercise the unchanged graph stages and real SQLite."""

import json
import sqlite3
from pathlib import Path
from dataclasses import replace

import pytest

from agent_core.llm import LLMProvider, LLMResponse
from agent_core.session import Session
from agent_core.turn_control import AgentCancelled
from rade_memory import GraphService, GraphServiceError
from rade_memory import GraphValidator, GraphWriter, validate_graph_evidence, load_graph_input
from rade_memory.graph_candidate_models import CandidateEvidenceRef, GraphRelationCandidate
from rade_memory.graph_writer import _identifier
from rade_memory.migrations import current_schema_version
from rade_tasks.knowledge import KnowledgeService
from rade_tasks.scene import SceneState
from test_graph_evidence import SCENE, SCENE_DIGEST, archive, add_reflection, encoded, tables, put_event, set_refs
from test_graph_extractor import output
from test_graph_extractor import FakeProvider
from test_graph_validator import with_problem, p_and_c, pipeline, relation


def graph_output(context):
    facts = [item for item in context["experiment_facts"]
             if item["strategy_id"] and item["submission_event_id"] and item["completion_event_id"]
             and item["expected_value"] is not None]
    if not facts:
        return output()
    fact = facts[0]
    anchors = context["anchors"]
    def local(kind, key=None, value=None):
        return next(item["local_id"] for item in anchors if item["entity_type"] == kind
                    and (key is None or item["anchor"][key] == value))
    strategy = local("Strategy", "strategy_id", fact["strategy_id"])
    experiment = local("Experiment", "experiment_id", fact["experiment_id"])
    outcome = local("Outcome", "experiment_id", fact["experiment_id"])
    def ref(source_id):
        return {"source_type": "interaction_event", "source_id": source_id}
    relations = [
        {"source_local_id": strategy, "target_local_id": experiment, "relation_type": "EVALUATED_IN",
         "rationale": "submission", "evidence_refs": [ref(fact["submission_event_id"])]},
        {"source_local_id": experiment, "target_local_id": outcome, "relation_type": "PRODUCED",
         "rationale": "completion", "evidence_refs": [ref(fact["completion_event_id"])]},
        {"source_local_id": outcome, "target_local_id": local("Experience"), "relation_type": "SUPPORTS",
         "rationale": "candidate experience", "evidence_refs": [ref(fact["completion_event_id"])]},
    ]
    return output([], relations)


class PipelineFakeProvider(LLMProvider):
    def __init__(self, *, fail_graph=False, fail_summary=False):
        self.calls = []
        self.fail_graph = fail_graph
        self.fail_summary = fail_summary

    @property
    def max_context_tokens(self):
        return 100000

    @property
    def max_output_tokens(self):
        return 4096

    def count_input_tokens(self, request):
        return len(request.messages[0].content) // 4 if request.messages else 1

    def stream(self, request, on_text_delta, on_reasoning_delta=None):
        self.calls.append(request)
        if request.system_prompt.startswith("You are the RADE knowledge graph"):
            if self.fail_graph:
                raise RuntimeError("provider unavailable")
            return LLMResponse(graph_output(json.loads(request.messages[0].content)))
        if request.system_prompt.startswith("# RADE 长期经验"):
            if self.fail_summary:
                raise RuntimeError("provider unavailable")
            source = json.loads(request.messages[0].content)
            events = source["evidence"]
            submitted = next((item for item in events if item["evidence_type"] == "job_submitted"), None)
            completed = next((item for item in events if item["evidence_type"] == "job_completed"), None)
            if submitted is None or completed is None:
                return LLMResponse('{"memories":[]}')
            refs = [{"source_type": "interaction_event", "source_id": item["source_id"],
                     "description": "archived experiment event"} for item in (submitted, completed)]
            memory = {"memory_type": "strategy_lesson", "title": "Observed candidate experiment",
                      "summary": "A completed experiment was recorded", "problem": None, "cause": None,
                      "strategy": "Use the recorded strategy", "outcome": "A result was recorded",
                      "experience_rule": "For a comparable scene, test this strategy again",
                      "scenario_features": {"task_scale": "small"},
                      "applicable_conditions": {"task_scale": "small"}, "confidence": 0.5,
                      "status": "candidate", "evidence": refs}
            return LLMResponse(json.dumps({"memories": [memory]}))
        return LLMResponse("Done")


def test_service_memory_graph_and_read_only_query(archive):
    service = GraphService(archive)
    provider = PipelineFakeProvider()
    before = tables(archive)
    result = service.build_memory_graph("m", provider)
    assert result.status == "completed"
    assert (result.relation_count, result.observed_count, result.hypothesis_count) == (3, 2, 1)
    assert result.write_result.inserted_relations == 3
    assert service.build_memory_graph("m", provider).status == "skipped"
    assert len(provider.calls) == 1
    observed = service.query_graph(memory_id="m")
    assert len(observed) == 2 and all(item.status == "observed" for item in observed)
    assert all(item.evidence_refs for item in observed)
    assert {item.relation_type for item in service.query_graph(scene_digest=SCENE_DIGEST,
                                                               include_hypotheses=True)} == {
        "EVALUATED_IN", "PRODUCED", "SUPPORTS"}
    hypothesis = service.query_graph(memory_id="m", status="hypothesis", include_hypotheses=True)
    assert len(hypothesis) == 1 and hypothesis[0].status_note
    assert len(service.query_graph(entity_type="Outcome", relation_type="PRODUCED", limit=1)) == 1
    assert service.query_graph(entity_type="Cause") == ()
    with pytest.raises(GraphServiceError):
        service.query_graph(status="hypothesis")
    for table in ("memories", "memory_versions", "scene_runs", "raw_documents", "interaction_events"):
        assert before[table] == tables(archive)[table]


def test_service_rejects_uninitialized_database_and_bad_query(tmp_path):
    service = GraphService(tmp_path / "missing.sqlite3")
    with pytest.raises(GraphServiceError, match="schema"):
        service.query_graph()
    assert not service.database.exists()
    service.initialize()
    assert current_schema_version(service.database) == 4
    service.initialize()
    with pytest.raises(GraphServiceError):
        service.query_graph(limit=101)
    with pytest.raises(GraphServiceError):
        service.query_graph(memory_version=1)
    with pytest.raises(GraphServiceError):
        service.query_graph(relation_type="'; DROP TABLE memories; --")
    with sqlite3.connect(service.database) as db:
        assert db.execute("SELECT COUNT(*) FROM memories").fetchone()[0] == 0


def test_shared_database_preserves_authoritative_reflection(archive):
    reflection = add_reflection(archive)
    before = tables(archive)
    service = GraphService(archive)
    service.initialize()
    assert current_schema_version(archive) == 4
    knowledge = KnowledgeService(archive)
    assert knowledge.query(SceneState(SCENE))
    assert knowledge.explain(reflection["knowledge_id"])
    result = service.build_memory_graph("m", PipelineFakeProvider())
    assert result.status == "completed"
    with sqlite3.connect(archive) as db:
        assert db.execute("SELECT COUNT(*) FROM reflections").fetchone()[0] == len(before["reflections"])
        assert db.execute("SELECT COUNT(*) FROM knowledge_revisions").fetchone()[0] == len(before["knowledge_revisions"])


def test_scene_summary_and_graph_build_statuses(archive):
    service = GraphService(archive)
    provider = PipelineFakeProvider()
    result = service.build_scene_graph("run-a", provider)
    assert result.status == "completed" and len(result.memory_ids) == 1
    assert (result.successful_memories, result.failed_memories, result.relation_count) == (1, 0, 3)
    assert result.observed_count == 2 and result.hypothesis_count == 1
    # The fixture also contains an older unbuilt memory on this run. The
    # completed-summary lookup discovers it on the second call.
    assert service.build_scene_graph("run-a", provider).status == "completed"
    calls_after_second = len(provider.calls)
    assert service.build_scene_graph("run-a", provider).status == "skipped"
    assert len(provider.calls) == calls_after_second
    with sqlite3.connect(archive) as db:
        db.execute("UPDATE scene_runs SET mode='norethink' WHERE scene_run_id='run-b'")
    before_calls = len(provider.calls)
    assert service.build_scene_graph("run-b", provider).error_codes == ("norethink_no_graph",)
    assert len(provider.calls) == before_calls


def test_failed_summary_never_claims_completion(archive):
    result = GraphService(archive).build_scene_graph("run-a", PipelineFakeProvider(fail_summary=True))
    assert result.status == "failed" and result.memory_ids == ()
    assert result.error_codes == ("summary_failed",)
    with sqlite3.connect(archive) as db:
        assert db.execute("SELECT status FROM summary_runs WHERE scene_run_id='run-a'").fetchone()[0] == "failed"


def test_external_authority_is_refused(archive, tmp_path):
    with pytest.raises(GraphServiceError, match="external reflection"):
        GraphService(archive, reflections_database=tmp_path / "other.sqlite3")


@pytest.mark.parametrize("filter_name", ["memory_id", "scene_digest"])
def test_query_uses_bound_parameters(archive, filter_name):
    service = GraphService(archive)
    service.build_memory_graph("m", PipelineFakeProvider())
    assert service.query_graph(**{filter_name: "' OR 1=1 --"}) == ()
    with sqlite3.connect(archive) as db:
        assert db.execute("SELECT COUNT(*) FROM graph_relations").fetchone()[0] == 3


def test_partial_scene_result_keeps_success_and_failure_distinct(archive):
    with sqlite3.connect(archive) as db:
        row = list(db.execute("SELECT * FROM memories WHERE memory_id='m'").fetchone())
        row[0] = "bad-memory"
        db.execute("INSERT INTO memories VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", row)
        version = list(db.execute("SELECT * FROM memory_versions WHERE memory_id='m'").fetchone())
        version[0] = "bad-memory"
        version[4] = encoded({"evidence": []})
        db.execute("INSERT INTO memory_versions VALUES (?,?,?,?,?,?)", version)
        db.execute("INSERT INTO summary_runs VALUES ('run-a','llm_extended','completed',NULL,"
                   "'2026-01-01T00:00:00Z','2026-01-01T00:00:00Z')")
    result = GraphService(archive).build_scene_graph("run-a", PipelineFakeProvider())
    assert result.status == "partial"
    assert result.successful_memories == 1 and result.failed_memories == 1
    assert result.relation_count == 3
    assert {item.status for item in result.results} == {"completed", "failed"}
    assert result.error_codes == ("EvidenceValidationError",)


def test_two_valid_memories_in_one_scene_are_both_built(archive):
    with sqlite3.connect(archive) as db:
        memory = list(db.execute("SELECT * FROM memories WHERE memory_id='m'").fetchone())
        memory[0] = "second-memory"
        db.execute("INSERT INTO memories VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", memory)
        version = list(db.execute("SELECT * FROM memory_versions WHERE memory_id='m'").fetchone())
        version[0] = "second-memory"
        db.execute("INSERT INTO memory_versions VALUES (?,?,?,?,?,?)", version)
        for index, row in enumerate(db.execute(
                "SELECT * FROM knowledge_evidence WHERE subject_type='memory' AND subject_id='m'")):
            copied = list(row)
            copied[0] = f"second-memory-evidence-{index}"
            copied[2] = "second-memory"
            db.execute("INSERT INTO knowledge_evidence VALUES (?,?,?,?,?,?,?)", copied)
        db.execute("INSERT INTO summary_runs VALUES ('run-a','llm_extended','completed',NULL,"
                   "'2026-01-01T00:00:00Z','2026-01-01T00:00:00Z')")
    result = GraphService(archive).build_scene_graph("run-a", PipelineFakeProvider())
    assert result.status == "completed"
    assert result.successful_memories == 2 and result.failed_memories == 0
    assert set(result.memory_ids) == {"m", "second-memory"}
    assert len(GraphService(archive).query_graph(memory_id="second-memory",
                                                 include_hypotheses=True)) == 3


def test_skipped_summarizer_does_not_call_graph_model(archive):
    with sqlite3.connect(archive) as db:
        run = list(db.execute("SELECT * FROM scene_runs WHERE scene_run_id='run-a'").fetchone())
        run[0] = "empty-run"
        db.execute("INSERT INTO scene_runs VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)", run)
    provider = PipelineFakeProvider()
    result = GraphService(archive).build_scene_graph("empty-run", provider)
    assert result.status == "skipped" and result.error_codes == ("summary_skipped",)
    assert result.memory_ids == () and provider.calls == []


def test_current_version_query_excludes_history_unless_requested(archive):
    service = GraphService(archive)
    service.build_memory_graph("m", PipelineFakeProvider())
    assert len(service.query_graph(memory_id="m")) == 2
    with sqlite3.connect(archive) as db:
        version = list(db.execute("SELECT * FROM memory_versions WHERE memory_id='m'").fetchone())
        version[1] = 2
        db.execute("INSERT INTO memory_versions VALUES (?,?,?,?,?,?)", version)
    assert service.query_graph(memory_id="m") == ()
    assert len(service.query_graph(memory_id="m", memory_version=1)) == 2


def test_graph_model_failure_is_reported_without_relations(archive):
    result = GraphService(archive).build_scene_graph("run-a", PipelineFakeProvider(fail_graph=True))
    assert result.status == "failed" and result.failed_memories == 1
    assert result.relation_count == 0 and result.error_codes == ("RuntimeError",)
    with sqlite3.connect(archive) as db:
        assert db.execute("SELECT COUNT(*) FROM graph_relations").fetchone()[0] == 0


def test_no_memories_is_explicitly_skipped(archive):
    class EmptySummaryProvider(PipelineFakeProvider):
        def stream(self, request, on_text_delta, on_reasoning_delta=None):
            if request.system_prompt.startswith("# RADE 长期经验"):
                self.calls.append(request)
                return LLMResponse('{"memories":[]}')
            return super().stream(request, on_text_delta, on_reasoning_delta)
    result = GraphService(archive).build_scene_graph("run-a", EmptySummaryProvider())
    assert result.status == "skipped" and result.error_codes == ("no_memories",)
    assert result.memory_ids == ()


def test_archive_requires_true_terminal_journal_event(archive):
    service = GraphService(archive)
    session = Session("session-a")
    task = {"task_id": "run-a", "status": "completed", "mode": "rethink"}
    before = tables(archive)
    with pytest.raises(GraphServiceError, match="terminal journal"):
        service.archive_scene_task(session, task)
    assert before == tables(archive)


def test_cancellation_propagates_without_graph_rows(archive):
    service = GraphService(archive)
    before = tables(archive)
    with pytest.raises(AgentCancelled):
        service.build_scene_graph("run-a", PipelineFakeProvider(),
                                  check_cancelled=lambda: (_ for _ in ()).throw(AgentCancelled()))
    assert before == tables(archive)


def test_rejected_4d_candidate_never_becomes_database_relation(archive):
    bad = output([], [{"source_local_id": "a_strategy_1", "target_local_id": "a_experiment_1",
                       "relation_type": "EVALUATED_IN", "rationale": "wrong source",
                       "evidence_refs": [{"source_type": "interaction_event", "source_id": "completed"}]}])
    result = GraphService(archive).build_memory_graph("m", FakeProvider(bad))
    assert result.status == "completed" and result.rejected_count == 1
    assert result.relation_count == 0 and result.write_result.inserted_relations == 0
    with sqlite3.connect(archive) as db:
        assert db.execute("SELECT COUNT(*) FROM graph_relations").fetchone()[0] == 0


def test_invalid_graph_model_output_cannot_write(archive):
    before = tables(archive)
    with pytest.raises(Exception):
        GraphService(archive).build_memory_graph("m", FakeProvider("not json"))
    assert before == tables(archive)


def test_graph_writer_fault_is_failed_memory_without_partial_rows(archive):
    with sqlite3.connect(archive) as db:
        db.execute("CREATE TRIGGER fail_relation BEFORE INSERT ON graph_relations "
                   "BEGIN SELECT RAISE(ABORT,'injected'); END")
        db.execute("INSERT INTO summary_runs VALUES ('run-a','llm_extended','completed',NULL,"
                   "'2026-01-01T00:00:00Z','2026-01-01T00:00:00Z')")
    before = tables(archive)
    result = GraphService(archive).build_scene_graph("run-a", PipelineFakeProvider())
    assert result.status == "failed" and result.error_codes == ("GraphWriteError",)
    assert before == tables(archive)


def test_context_budget_failure_is_explicit_and_has_no_graph(archive):
    class TinyProvider(PipelineFakeProvider):
        @property
        def max_context_tokens(self):
            return 1
    result = GraphService(archive).build_scene_graph("run-a", TinyProvider())
    assert result.status == "failed" and result.error_codes == ("summary_failed",)
    with sqlite3.connect(archive) as db:
        assert db.execute("SELECT COUNT(*) FROM graph_relations").fetchone()[0] == 0


def test_query_is_read_only_and_survives_database_reopen(archive):
    service = GraphService(archive)
    service.build_memory_graph("m", PipelineFakeProvider())
    first = service.query_graph(memory_id="m", include_hypotheses=True)
    assert len(first) == 3
    with service._read_connection() as db:
        with pytest.raises(sqlite3.OperationalError):
            db.execute("DELETE FROM graph_relations")
    reopened = GraphService(archive)
    assert reopened.query_graph(memory_id="m", include_hypotheses=True) == first
    with sqlite3.connect(archive) as db:
        db.execute("UPDATE raw_documents SET content=? WHERE document_id="
                   "(SELECT source_id FROM knowledge_evidence WHERE subject_type='memory' "
                   "AND subject_id='m' AND source_type='raw_document' LIMIT 1)",
                   ("private-payload-for-test-only",))
    with pytest.raises(GraphServiceError, match="stale_graph"):
        reopened.query_graph(memory_id="m", include_hypotheses=True)
    assert "private-payload-for-test-only" not in repr(first)


def test_scene_error_code_does_not_echo_provider_secret(archive):
    class SecretFailureProvider(PipelineFakeProvider):
        def stream(self, request, on_text_delta, on_reasoning_delta=None):
            if request.system_prompt.startswith("You are the RADE knowledge graph"):
                raise RuntimeError("secret-token-for-test-only")
            return super().stream(request, on_text_delta, on_reasoning_delta)

    result = GraphService(archive).build_scene_graph("run-a", SecretFailureProvider())
    assert result.status == "failed"
    assert result.error_codes == ("RuntimeError",)
    assert "secret-token-for-test-only" not in repr(result)


def test_stale_version_content_blocks_reuse_and_trusted_query(archive):
    service = GraphService(archive)
    provider = PipelineFakeProvider()
    assert service.build_memory_graph("m", provider).status == "completed"
    original = json.loads(sqlite3.connect(archive).execute(
        "SELECT content_json FROM memory_versions WHERE memory_id='m' AND version=1").fetchone()[0])
    original["title"] = "changed after graph commit"
    with sqlite3.connect(archive) as db:
        db.execute("UPDATE memory_versions SET content_json=? WHERE memory_id='m' AND version=1",
                   (encoded(original),))
        assert db.execute("SELECT COUNT(*) FROM graph_relations").fetchone()[0] == 3
    with pytest.raises(GraphServiceError, match="stale_graph"):
        service.build_memory_graph("m", provider)
    with pytest.raises(GraphServiceError, match="stale_graph"):
        service.query_graph(memory_id="m")
    assert len(provider.calls) == 1


def test_missing_observed_links_block_reuse_and_trusted_query(archive):
    service = GraphService(archive)
    provider = PipelineFakeProvider()
    result = service.build_memory_graph("m", provider)
    observed = service.query_graph(memory_id="m")
    assert result.status == "completed" and observed
    with sqlite3.connect(archive) as db:
        db.execute("DELETE FROM knowledge_evidence WHERE subject_type='graph_relation' AND subject_id=?",
                   (observed[0].relation_id,))
        assert db.execute("SELECT COUNT(*) FROM graph_relations").fetchone()[0] == 3
    with pytest.raises(GraphServiceError, match="graph_evidence_incomplete"):
        service.query_graph(memory_id="m")
    with pytest.raises(GraphServiceError, match="graph_evidence_incomplete"):
        service.build_memory_graph("m", provider)
    assert len(provider.calls) == 1


@pytest.mark.parametrize("mutation,error_code", [
    ("missing_fingerprint", "graph_evidence_incomplete"),
    ("different_fingerprint", "stale_graph"),
    ("wrong_entity_version", "graph_evidence_incomplete"),
    ("wrong_relation_endpoint", "graph_evidence_incomplete"),
    ("wrong_source_type", "graph_evidence_incomplete"),
    ("missing_source_id", "graph_evidence_incomplete"),
    ("duplicate_source", "graph_evidence_incomplete"),
    ("unrelated_experiment", "graph_evidence_incomplete"),
    ("missing_submission", "graph_evidence_incomplete"),
    ("missing_completion", "graph_evidence_incomplete"),
    ("missing_hypothesis_source", "graph_evidence_incomplete"),
])
def test_corrupted_persisted_graph_fails_closed(archive, mutation, error_code):
    service = GraphService(archive)
    provider = PipelineFakeProvider()
    assert service.build_memory_graph("m", provider).status == "completed"
    with sqlite3.connect(archive) as db:
        db.row_factory = sqlite3.Row
        rows = db.execute("SELECT relation_id,relation_type,source_entity_id,properties_json "
                          "FROM graph_relations ORDER BY relation_id").fetchall()
        relation = rows[0]
        if mutation in {"missing_fingerprint", "different_fingerprint"}:
            props = json.loads(relation["properties_json"])
            if mutation == "missing_fingerprint":
                props.pop("evidence_fingerprint")
            else:
                props["evidence_fingerprint"] = "0" * 64
            db.execute("UPDATE graph_relations SET properties_json=? WHERE relation_id=?",
                       (encoded(props), relation["relation_id"]))
        elif mutation == "wrong_entity_version":
            row = db.execute("SELECT properties_json FROM graph_entities WHERE entity_id=?",
                             (relation["source_entity_id"],)).fetchone()
            props = json.loads(row[0]); props["memory_version"] = 99
            db.execute("UPDATE graph_entities SET properties_json=? WHERE entity_id=?",
                       (encoded(props), relation["source_entity_id"]))
        elif mutation == "wrong_relation_endpoint":
            other = db.execute("SELECT entity_id FROM graph_entities WHERE entity_id<>? LIMIT 1",
                               (relation["source_entity_id"],)).fetchone()[0]
            db.execute("UPDATE graph_relations SET source_entity_id=? WHERE relation_id=?",
                       (other, relation["relation_id"]))
        else:
            target_type = ("SUPPORTS" if mutation == "missing_hypothesis_source" else
                           "PRODUCED" if mutation == "missing_completion" else "EVALUATED_IN")
            relation_id = db.execute("SELECT relation_id FROM graph_relations WHERE relation_type=?",
                                     (target_type,)).fetchone()[0]
            link = db.execute("SELECT evidence_id,source_id FROM knowledge_evidence WHERE "
                              "subject_type='graph_relation' AND subject_id=? LIMIT 1",
                              (relation_id,)).fetchone()
            if mutation in {"missing_submission", "missing_completion", "missing_hypothesis_source"}:
                db.execute("DELETE FROM knowledge_evidence WHERE subject_type='graph_relation' "
                           "AND subject_id=?", (relation_id,))
            elif mutation == "wrong_source_type":
                db.execute("UPDATE knowledge_evidence SET source_type='invalid' WHERE evidence_id=?", (link[0],))
            elif mutation == "missing_source_id":
                db.execute("UPDATE knowledge_evidence SET source_id='missing-event' WHERE evidence_id=?", (link[0],))
            elif mutation == "duplicate_source":
                db.execute("INSERT INTO knowledge_evidence SELECT 'duplicate-link',subject_type,subject_id,"
                           "source_type,source_id,description,created_at FROM knowledge_evidence WHERE evidence_id=?",
                           (link[0],))
            elif mutation == "unrelated_experiment":
                db.execute("UPDATE knowledge_evidence SET source_id='baseline-submitted' WHERE evidence_id=?",
                           (link[0],))
    before = tables(archive)
    with pytest.raises(GraphServiceError, match=error_code):
        service.query_graph(memory_id="m", include_hypotheses=True, limit=1)
    with pytest.raises(GraphServiceError, match=error_code):
        service.build_memory_graph("m", provider, force_reextract=True)
    assert tables(archive) == before
    assert len(provider.calls) == 1


def test_completed_event_change_invalidates_reuse_and_query(archive):
    service = GraphService(archive)
    provider = PipelineFakeProvider()
    service.build_memory_graph("m", provider)
    with sqlite3.connect(archive) as db:
        row = db.execute("SELECT payload_json FROM interaction_events WHERE event_id='completed'").fetchone()
        payload = json.loads(row[0])
        payload["details"] = {**payload.get("details", {}), "changed_after_graph": True}
        db.execute("UPDATE interaction_events SET payload_json=? WHERE event_id='completed'",
                   (encoded(payload),))
    with pytest.raises(GraphServiceError, match="stale_graph"):
        service.build_memory_graph("m", provider)
    with pytest.raises(GraphServiceError, match="stale_graph"):
        service.query_graph(memory_id="m")
    assert len(provider.calls) == 1


def test_history_query_stays_version_scoped_and_detects_old_evidence_change(archive):
    service = GraphService(archive)
    service.build_memory_graph("m", PipelineFakeProvider())
    with sqlite3.connect(archive) as db:
        version = list(db.execute("SELECT * FROM memory_versions WHERE memory_id='m'").fetchone())
        version[1] = 2
        db.execute("INSERT INTO memory_versions VALUES (?,?,?,?,?,?)", version)
    assert service.query_graph(memory_id="m") == ()
    assert len(service.query_graph(memory_id="m", memory_version=1)) == 2
    with sqlite3.connect(archive) as db:
        db.execute("UPDATE memory_versions SET content_json=? WHERE memory_id='m' AND version=1",
                   (encoded({"title": "tampered old version"}),))
    with pytest.raises(GraphServiceError, match="stale_graph"):
        service.query_graph(memory_id="m", memory_version=1)


def test_query_verifies_group_before_limit_and_only_once(archive, monkeypatch):
    service = GraphService(archive)
    service.build_memory_graph("m", PipelineFakeProvider())
    checks = []
    original = GraphService._verified_existing
    def counted(self, db, memory_id, version):
        checks.append((memory_id, version))
        return original(self, db, memory_id, version)
    monkeypatch.setattr(GraphService, "_verified_existing", counted)
    assert len(service.query_graph(memory_id="m", include_hypotheses=True, limit=1)) == 1
    assert checks == [("m", 1)]
    with sqlite3.connect(archive) as db:
        relation_id = db.execute("SELECT relation_id FROM graph_relations WHERE relation_type='SUPPORTS'").fetchone()[0]
        db.execute("DELETE FROM knowledge_evidence WHERE subject_type='graph_relation' AND subject_id=?",
                   (relation_id,))
    with pytest.raises(GraphServiceError, match="graph_evidence_incomplete"):
        service.query_graph(memory_id="m", limit=1)


def test_read_snapshot_rejects_concurrent_evidence_commit(archive, monkeypatch):
    service = GraphService(archive)
    service.build_memory_graph("m", PipelineFakeProvider())
    with sqlite3.connect(archive) as db:
        db.execute("PRAGMA journal_mode=WAL")
    original = __import__("rade_memory.graph_service", fromlist=["validate_graph_evidence"])
    validate = original.validate_graph_evidence
    once = []
    def concurrent(bundle, *, reflections_database):
        result = validate(bundle, reflections_database=reflections_database)
        if not once:
            once.append(True)
            with sqlite3.connect(archive) as db:
                db.execute("UPDATE memory_versions SET content_json=? WHERE memory_id='m' AND version=1",
                           (encoded({"title": "changed during verification"}),))
        return result
    monkeypatch.setattr(original, "validate_graph_evidence", concurrent)
    with pytest.raises(GraphServiceError, match="graph_snapshot_changed"):
        service.query_graph(memory_id="m")


def test_multiple_relation_fingerprints_cannot_be_partially_trusted(archive):
    service = GraphService(archive)
    service.build_memory_graph("m", PipelineFakeProvider())
    with sqlite3.connect(archive) as db:
        relation = db.execute("SELECT relation_id,properties_json FROM graph_relations "
                              "WHERE relation_type='SUPPORTS'").fetchone()
        props = json.loads(relation[1]); props["evidence_fingerprint"] = "f" * 64
        db.execute("UPDATE graph_relations SET properties_json=? WHERE relation_id=?",
                   (encoded(props), relation[0]))
    with pytest.raises(GraphServiceError, match="stale_graph"):
        service.query_graph(memory_id="m", status="observed")


def test_query_never_downgrades_corrupt_observed_or_changes_database(archive):
    service = GraphService(archive)
    service.build_memory_graph("m", PipelineFakeProvider())
    with sqlite3.connect(archive) as db:
        relation_id = db.execute("SELECT relation_id FROM graph_relations WHERE status='observed' LIMIT 1").fetchone()[0]
        db.execute("DELETE FROM knowledge_evidence WHERE subject_type='graph_relation' AND subject_id=?",
                   (relation_id,))
    before = tables(archive)
    with pytest.raises(GraphServiceError, match="graph_evidence_incomplete"):
        service.query_graph(memory_id="m", include_hypotheses=True)
    assert tables(archive) == before
    assert all(row[5] == "observed" for row in before["graph_relations"] if row[0] == relation_id)


def test_query_rejects_conflicting_memory_version_identity(archive):
    service = GraphService(archive)
    service.build_memory_graph("m", PipelineFakeProvider())
    with sqlite3.connect(archive) as db:
        row = db.execute("SELECT relation_id,properties_json FROM graph_relations LIMIT 1").fetchone()
        props = json.loads(row[1]); props["memory_version"] = 2
        db.execute("UPDATE graph_relations SET properties_json=? WHERE relation_id=?",
                   (encoded(props), row[0]))
    # The altered row cannot be silently included in the current version.
    # A direct ID scan is required because the version predicate no longer matches.
    with pytest.raises(GraphServiceError, match="graph_evidence_incomplete"):
        service.query_graph(memory_id="m", include_hypotheses=True)


def test_scene_result_preserves_stale_graph_code(archive):
    service = GraphService(archive)
    service.build_memory_graph("m", PipelineFakeProvider())
    with sqlite3.connect(archive) as db:
        db.execute("INSERT INTO summary_runs VALUES ('run-a','llm_extended','completed',NULL,"
                   "'2026-01-01T00:00:00Z','2026-01-01T00:00:00Z')")
        db.execute("UPDATE memory_versions SET content_json=? WHERE memory_id='m' AND version=1",
                   (encoded({"title": "changed after commit"}),))
    result = service.build_scene_graph("run-a", PipelineFakeProvider())
    assert result.status == "failed"
    assert result.error_codes == ("stale_graph",)
    assert result.failed_memories == 1 and result.successful_memories == 0


@pytest.mark.parametrize("entry", ["query", "reuse", "forced_reextract"])
@pytest.mark.parametrize("source_type,source_id,error_code", [
    ("interaction_event", "submitted", "graph_provenance_unverifiable"),
    ("interaction_event", "completed", "graph_provenance_unverifiable"),
    ("interaction_event", "other-submitted", "graph_provenance_unverifiable"),
    ("raw_document", "old-error", "graph_evidence_incomplete"),
])
def test_persisted_causal_relation_rejects_circular_submitted_source(
        archive, entry, source_type, source_id, error_code):
    with_problem(archive)
    if source_id == "other-submitted":
        with sqlite3.connect(archive) as db:
            put_event(db, "other-submitted", 5, "job_submitted",
                      {"job_id": "other-candidate", "kind": "experiment", "status": "submitted",
                       "details": {"task_id": "run-a", "strategy_id": "strategy-b",
                                   "config_id": "config-b", "version": "1", "seed": "8"}})
            current = json.loads(db.execute("SELECT evidence_json FROM memory_versions "
                                            "WHERE memory_id='m' AND version=1").fetchone()[0])["evidence"]
            set_refs(db, current + [{"source_type": "interaction_event",
                                     "source_id": "other-submitted", "description": "source"}])
    evidence, extraction, _ = pipeline(
        archive, entities=p_and_c(), relations=[relation(
            "p1", "c1", "MAY_BE_CAUSED_BY", ("raw_document", "problem-error"))])
    decision = GraphValidator().validate(evidence, extraction)
    assert len(decision.accepted_relations) == 1
    assert decision.accepted_relations[0].status == "hypothesis"
    written = GraphWriter(archive).write(evidence, extraction, decision)
    service = GraphService(archive)
    # The original LLM entity references were not persisted by 4E.  Even a
    # legitimate historical causal relation must fail closed on recovery.
    original_rows = tables(archive)
    with pytest.raises(GraphServiceError, match="graph_provenance_unverifiable"):
        service.query_graph(memory_id="m", include_hypotheses=True)
    unused_provider = PipelineFakeProvider()
    with pytest.raises(GraphServiceError, match="graph_provenance_unverifiable"):
        service.build_memory_graph("m", unused_provider)
    assert unused_provider.calls == []
    assert tables(archive) == original_rows
    original_fingerprint = validate_graph_evidence(load_graph_input(archive, "m")).fingerprint
    polluted = replace(extraction, relations=(GraphRelationCandidate(
        "p1", "c1", "MAY_BE_CAUSED_BY", "unrelated submission",
        (CandidateEvidenceRef("raw_document", "problem-error"),
         CandidateEvidenceRef(source_type, source_id))),))
    rejected = GraphValidator().validate(evidence, polluted)
    assert rejected.accepted_relations == ()
    assert rejected.rejected_relations[0].reason_code in {
        "irrelevant_relation_evidence", "evidence_not_current_direct"}
    relation_id = written.relation_ids[0]
    with sqlite3.connect(archive) as db:
        assert db.execute("SELECT COUNT(*) FROM interaction_events WHERE event_id='submitted'").fetchone()[0] == 1
        db.execute("INSERT INTO knowledge_evidence VALUES (?,?,?,?,?,?,?)", (
            _identifier("evidence", "graph_relation", relation_id, source_type, source_id),
            "graph_relation", relation_id, source_type, source_id, None,
            "2026-01-01T00:00:00Z"))
        assert db.execute("SELECT COUNT(*) FROM graph_relations").fetchone()[0] == 1
    assert validate_graph_evidence(load_graph_input(archive, "m")).fingerprint == original_fingerprint
    snapshot = tables(archive)
    if entry == "query":
        with pytest.raises(GraphServiceError, match=error_code):
            service.query_graph(memory_id="m", include_hypotheses=True)
    else:
        provider = PipelineFakeProvider()
        with pytest.raises(GraphServiceError, match=error_code):
            service.build_memory_graph("m", provider, force_reextract=entry == "forced_reextract")
        assert provider.calls == []
    assert tables(archive) == snapshot


def test_structured_relations_remain_queryable_and_reusable_after_provenance_fix(archive):
    service = GraphService(archive)
    provider = PipelineFakeProvider()
    assert service.build_memory_graph("m", provider).status == "completed"
    before = tables(archive)
    observed = service.query_graph(memory_id="m")
    assert {item.relation_type for item in observed} == {"EVALUATED_IN", "PRODUCED"}
    assert all(item.status == "observed" for item in observed)
    repeated = service.build_memory_graph("m", provider)
    assert (repeated.status, repeated.error_code) == ("skipped", "already_built")
    assert len(provider.calls) == 1
    assert tables(archive) == before


def test_structured_relation_rejects_unrelated_current_direct_source(archive):
    service = GraphService(archive)
    provider = PipelineFakeProvider()
    assert service.build_memory_graph("m", provider).status == "completed"
    with sqlite3.connect(archive) as db:
        relation_id = db.execute("SELECT relation_id FROM graph_relations WHERE relation_type='PRODUCED'").fetchone()[0]
        db.execute("INSERT INTO knowledge_evidence VALUES (?,?,?,?,?,?,?)", (
            _identifier("evidence", "graph_relation", relation_id, "interaction_event", "submitted"),
            "graph_relation", relation_id, "interaction_event", "submitted", None,
            "2026-01-01T00:00:00Z"))
    before = tables(archive)
    with pytest.raises(GraphServiceError, match="graph_evidence_incomplete"):
        service.query_graph(memory_id="m", relation_type="EVALUATED_IN", limit=1)
    with pytest.raises(GraphServiceError, match="graph_evidence_incomplete"):
        service.build_memory_graph("m", provider, force_reextract=True)
    assert len(provider.calls) == 1
    assert tables(archive) == before


def test_mixed_structured_and_unrecoverable_llm_graph_fails_as_a_group(archive):
    with_problem(archive)
    service = GraphService(archive)
    provider = PipelineFakeProvider()
    assert service.build_memory_graph("m", provider).status == "completed"
    evidence, extraction, _ = pipeline(
        archive, entities=p_and_c(), relations=[relation(
            "p1", "c1", "MAY_BE_CAUSED_BY", ("raw_document", "problem-error"))])
    decision = GraphValidator().validate(evidence, extraction)
    assert len(decision.accepted_relations) == 1
    GraphWriter(archive).write(evidence, extraction, decision)
    before = tables(archive)
    with pytest.raises(GraphServiceError, match="graph_provenance_unverifiable"):
        service.query_graph(memory_id="m", relation_type="EVALUATED_IN", limit=1)
    with pytest.raises(GraphServiceError, match="graph_provenance_unverifiable"):
        service.build_memory_graph("m", provider)
    assert len(provider.calls) == 1
    assert tables(archive) == before
