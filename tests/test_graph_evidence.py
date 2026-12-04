"""Evidence validation against real SQLite v1 records and KnowledgeService rows."""

import json
import sqlite3
from contextlib import closing
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import pytest

from rade_memory import EvidenceValidationError, load_graph_input, validate_graph_evidence
from rade_memory.migrations import initialize_database
from rade_tasks.evaluation import evaluate
from rade_tasks.experiments import ExperimentRecord
from rade_tasks.knowledge import KnowledgeService, ReflectionProposal, ReflectionSource
from rade_tasks.scene import SceneState


SCENE = '{"P":[[1,0],[0,1]],"v":[10,5]}'
SCENE_DIGEST = sha256(SCENE.encode()).hexdigest()
NOW = "2026-01-01T00:00:00Z"


def encoded(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def ref(kind, source_id):
    return {"source_type": kind, "source_id": source_id, "description": "source"}


def put_doc(db, document_id, kind, content, *, run="run-a", metadata=None, digest=SCENE_DIGEST,
            source_path=None):
    db.execute("INSERT INTO raw_documents VALUES (?,?,?,?,?,?,?,?,?)",
               (document_id, run, digest, kind, content, sha256(content.encode()).hexdigest(),
                source_path, encoded(metadata or {}), NOW))


def put_event(db, event_id, sequence, kind, payload, *, run="run-a", session="session-a", turn="run-a"):
    db.execute("INSERT INTO interaction_events VALUES (?,?,?,?,?,?,?,?,?)",
               (event_id, run, session, sequence, kind, turn, None, encoded(payload), NOW))


def set_refs(db, references, *, version=1):
    content = json.loads(db.execute("SELECT content_json FROM memory_versions WHERE memory_id='m' AND version=?",
                                    (version,)).fetchone()[0])
    content["evidence"] = references
    db.execute("UPDATE memory_versions SET content_json=?,evidence_json=? WHERE memory_id='m' AND version=?",
               (encoded(content), encoded({"evidence": references}), version))
    for index, item in enumerate(references):
        if not isinstance(item, dict) or not isinstance(item.get("source_id"), str):
            continue
        db.execute("INSERT OR REPLACE INTO knowledge_evidence VALUES (?,'memory','m',?,?,?,?)",
                   (f"link-{version}-{index}", item.get("source_type", "unknown"), item["source_id"],
                    item.get("description"), NOW))


@pytest.fixture
def archive(tmp_path):
    path = tmp_path / "memory 空格 #.sqlite3"
    initialize_database(path)
    with sqlite3.connect(path) as db:
        db.execute("INSERT INTO scene_runs VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                   ("run-a", "session-a", SCENE_DIGEST, "scene.json", "rethink", "completed",
                    "baseline", "candidate", 5.0, 10.0, NOW, NOW, None))
        db.execute("INSERT INTO scene_runs VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                   ("run-b", "session-b", SCENE_DIGEST, "scene.json", "rethink", "completed",
                    None, None, None, None, NOW, NOW, None))
        put_doc(db, "scene", "scene", SCENE, metadata={"digest": SCENE_DIGEST,
                                                         "source": "SceneInput.source_path"})
        put_doc(db, "old-error", "error", '{"message":"old"}')
        put_doc(db, "other-scene", "scene", SCENE, run="run-b", metadata={"digest": SCENE_DIGEST})
        put_event(db, "submitted", 1, "job_submitted",
                  {"job_id": "candidate", "kind": "experiment", "status": "submitted",
                   "details": {"task_id": "run-a", "strategy_id": "strategy-a", "config_id": "config-a",
                               "version": "1", "seed": "7"}})
        put_event(db, "started", 2, "job_started",
                  {"job_id": "candidate", "kind": "experiment", "status": "running"})
        put_event(db, "completed", 3, "job_completed",
                  {"job_id": "candidate", "kind": "experiment", "status": "completed",
                   "result_summary": {"status": "completed", "valid": True,
                                      "metrics": {"expected_value": 10.0}, "result_ref": "allocation.json",
                                      "allocation_digest": sha256(b'{"allocation":[0,null]}').hexdigest()}})
        put_event(db, "other-event", 4, "job_submitted",
                  {"job_id": "other", "kind": "experiment", "status": "submitted",
                   "details": {"task_id": "run-b"}}, run="run-b", session="session-b", turn="run-b")
        db.execute("INSERT INTO memories VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                   ("m", "strategy_lesson", "run-a", None, "title", "summary", None, None, None,
                    None, None, "{}", "{}", 0.5, "candidate", "llm_extended", NOW, NOW))
        references = [ref("raw_document", "scene"), ref("interaction_event", "submitted"),
                      ref("interaction_event", "started"), ref("interaction_event", "completed")]
        db.execute("INSERT INTO memory_versions VALUES (?,?,?,?,?,?)",
                   ("m", 1, encoded({"title": "title", "evidence": references}), "initial",
                    encoded({"evidence": references}), NOW))
        set_refs(db, references)
        db.execute("INSERT INTO graph_entities VALUES ('unchanged','Scenario','scene',NULL,NULL,'{}',?)", (NOW,))
    return path


def verified(path, *, authority=None):
    return validate_graph_evidence(load_graph_input(path, "m"), reflections_database=authority)


def modify_document(db, document_id, *, content=None, metadata=None, digest=None):
    row = db.execute("SELECT content,metadata_json,scene_digest FROM raw_documents WHERE document_id=?",
                     (document_id,)).fetchone()
    content = row[0] if content is None else content
    metadata = row[1] if metadata is None else encoded(metadata)
    digest = row[2] if digest is None else digest
    db.execute("UPDATE raw_documents SET content=?,content_hash=?,metadata_json=?,scene_digest=? WHERE document_id=?",
               (content, sha256(content.encode()).hexdigest(), metadata, digest, document_id))


def add_allocation(path, *, content='{"allocation":[0,null]}'):
    with sqlite3.connect(path) as db:
        put_doc(db, "allocation", "experiment", content, source_path="allocation.json",
                metadata={"source": "ExperimentRunner allocation", "experiment_id": "candidate",
                          "allocation_digest": sha256(content.encode()).hexdigest()})


def add_reflection(path, *, authority_path=None, task_id="run-a", session_id="session-a"):
    authority_path = authority_path or path
    scene = SceneState(SCENE)
    profiles = {"baseline": ("strategy-b", [None, 1], 5.0),
                "candidate": ("strategy-a", [0, None], 10.0)}
    def lookup(experiment_id):
        strategy, allocation, score = profiles[experiment_id]
        config = "config-a" if experiment_id == "candidate" else "config-baseline"
        result_ref = "allocation.json" if experiment_id == "candidate" else "baseline.json"
        record = ExperimentRecord(experiment_id, strategy, config, "1", 7, 30,
                                  SCENE_DIGEST, task_id, "completed", 1.0, 1.0, True,
                                  evaluate(scene.snapshot, allocation), None, result_ref,
                                  sha256(b'{"allocation":[0,null]}').hexdigest() if experiment_id == "candidate"
                                  else sha256(encoded({"allocation": allocation}).encode()).hexdigest())
        return record, allocation
    result = KnowledgeService(authority_path).propose(
        ReflectionProposal("hypothesis", "conclusion", "baseline", "candidate", "improved"),
        ReflectionSource(session_id, task_id, "scene.json", SCENE_DIGEST, "scene.json"),
        scene, lookup)
    with sqlite3.connect(path) as db:
        document_id = "reflection-doc" if task_id == "run-a" else "reflection-doc-b"
        put_doc(db, document_id, "reflection", encoded(result), run=task_id,
                metadata={"source": "reflections.payload", "reflection_id": result["reflection_id"],
                          "status": result["status"]})
        if task_id == "run-a":
            db.execute("UPDATE memories SET source_reflection_id=? WHERE memory_id='m'", (result["reflection_id"],))
            refs = json.loads(db.execute("SELECT evidence_json FROM memory_versions WHERE memory_id='m'").fetchone()[0])["evidence"]
            refs.append(ref("raw_document", "reflection-doc"))
            set_refs(db, refs)
    return result


def tables(path):
    with closing(sqlite3.connect(path)) as db:
        # FTS5 virtual/shadow tables are a rebuildable index, not authority rows;
        # some shadow tables are WITHOUT ROWID and cannot use the ordering below.
        names = [row[0] for row in db.execute("SELECT name FROM sqlite_master "
                                                "WHERE type='table' AND name NOT LIKE 'memory_fts%' ORDER BY name")]
        return {name: db.execute(f'SELECT * FROM "{name}" ORDER BY rowid').fetchall() for name in names}


def test_valid_bundle_and_levels(archive):
    result = verified(archive)
    assert len(result.validated_documents) == 1
    assert len(result.validated_events) == 3
    assert result.scene is not None and result.scene_document_id == "scene"
    fact, = result.experiment_facts
    assert fact.status == "completed" and fact.level == "reported_completed"
    assert fact.strategy_id == "strategy-a" and fact.expected_value == 10.0
    assert any(item.code == "allocation_not_available" for item in result.issues)


@pytest.mark.parametrize("mutation", [
    "null", "empty", "not_array", "missing_type", "empty_id", "unknown_type", "duplicate",
    "extra", "content_mismatch", "unlinked", "missing_source", "nan", "description_number",
])
def test_current_version_reference_failures(archive, mutation):
    with sqlite3.connect(archive) as db:
        refs = json.loads(db.execute("SELECT evidence_json FROM memory_versions WHERE memory_id='m'").fetchone()[0])["evidence"]
        if mutation == "null": db.execute("UPDATE memory_versions SET evidence_json=NULL")
        elif mutation == "empty": set_refs(db, [])
        elif mutation == "not_array": db.execute("UPDATE memory_versions SET evidence_json='{\"evidence\":{}}'")
        elif mutation == "missing_type": refs[0].pop("source_type"); set_refs(db, refs)
        elif mutation == "empty_id": refs[0]["source_id"] = ""; set_refs(db, refs)
        elif mutation == "unknown_type": refs[0]["source_type"] = "alien"; set_refs(db, refs)
        elif mutation == "duplicate": refs.append(refs[0]); set_refs(db, refs)
        elif mutation == "extra": refs[0]["extra"] = "x"; set_refs(db, refs)
        elif mutation == "content_mismatch": db.execute("UPDATE memory_versions SET evidence_json='{\"evidence\":[{\"source_type\":\"raw_document\",\"source_id\":\"scene\",\"description\":\"x\"}]}'")
        elif mutation == "unlinked": db.execute("DELETE FROM knowledge_evidence WHERE source_id='scene'")
        elif mutation == "missing_source": db.execute("DELETE FROM raw_documents WHERE document_id='scene'")
        elif mutation == "nan":
            db.execute("PRAGMA ignore_check_constraints=ON")
            db.execute("UPDATE memory_versions SET evidence_json='{\"evidence\":[NaN]}'")
        else: refs[0]["description"] = 9; set_refs(db, refs)
    with pytest.raises(EvidenceValidationError):
        verified(archive)


def test_historical_links_do_not_become_current_evidence(archive):
    with sqlite3.connect(archive) as db:
        db.execute("INSERT INTO knowledge_evidence VALUES ('historical','memory','m','raw_document','old-error',NULL,?)", (NOW,))
        modify_document(db, "old-error", content="tampered historical")
        db.execute("UPDATE raw_documents SET content_hash='wrong' WHERE document_id='old-error'")
    result = verified(archive)
    assert "old-error" not in {item.record.document_id for item in result.validated_documents}


@pytest.mark.parametrize("mutation", [
    "bad_hash", "other_run_doc", "other_run_event", "session_mismatch", "turn_mismatch",
    "task_mismatch", "scene_content", "scene_metadata", "scene_document_digest", "scene_run_digest",
    "bad_scene_structure", "newline_changed",
])
def test_source_integrity_and_ownership_failures(archive, mutation):
    with sqlite3.connect(archive) as db:
        if mutation == "bad_hash": db.execute("UPDATE raw_documents SET content_hash='wrong' WHERE document_id='scene'")
        elif mutation == "other_run_doc": db.execute("UPDATE raw_documents SET scene_run_id='run-b' WHERE document_id='scene'")
        elif mutation == "other_run_event": db.execute("UPDATE interaction_events SET scene_run_id='run-b' WHERE event_id='submitted'")
        elif mutation == "session_mismatch": db.execute("UPDATE interaction_events SET session_id='wrong' WHERE event_id='submitted'")
        elif mutation == "turn_mismatch": db.execute("UPDATE interaction_events SET turn_id='run-b' WHERE event_id='submitted'")
        elif mutation == "task_mismatch":
            payload = json.loads(db.execute("SELECT payload_json FROM interaction_events WHERE event_id='submitted'").fetchone()[0])
            payload["details"]["task_id"] = "run-b"
            db.execute("UPDATE interaction_events SET payload_json=? WHERE event_id='submitted'", (encoded(payload),))
        elif mutation == "scene_content": modify_document(db, "scene", content=SCENE + " ")
        elif mutation == "scene_metadata": modify_document(db, "scene", metadata={"digest": "wrong"})
        elif mutation == "scene_document_digest": db.execute("UPDATE raw_documents SET scene_digest='wrong' WHERE document_id='scene'")
        elif mutation == "scene_run_digest": db.execute("UPDATE scene_runs SET scene_digest='wrong' WHERE scene_run_id='run-a'")
        elif mutation == "bad_scene_structure":
            text = '{"P":[],"v":[1]}'
            digest = sha256(text.encode()).hexdigest()
            modify_document(db, "scene", content=text, metadata={"digest": digest}, digest=digest)
            db.execute("UPDATE scene_runs SET scene_digest=? WHERE scene_run_id='run-a'", (digest,))
        else: modify_document(db, "scene", content=SCENE + "\n")
    with pytest.raises(EvidenceValidationError):
        verified(archive)


@pytest.mark.parametrize("text", ["\ufeff" + SCENE, SCENE + "\r\n", SCENE + "\n"])
def test_original_scene_bytes_preserved_and_verified(archive, text):
    digest = sha256(text.encode()).hexdigest()
    with sqlite3.connect(archive) as db:
        modify_document(db, "scene", content=text, metadata={"digest": digest}, digest=digest)
        db.execute("UPDATE scene_runs SET scene_digest=? WHERE scene_run_id='run-a'", (digest,))
    result = verified(archive)
    assert result.scene is not None and result.scene_document_id == "scene"
    assert next(item for item in result.validated_documents if item.record.document_id == "scene").record.content == text


def test_missing_scene_is_limited_for_other_evidence(archive):
    with sqlite3.connect(archive) as db:
        refs = [ref("interaction_event", "submitted"), ref("interaction_event", "completed")]
        db.execute("DELETE FROM knowledge_evidence")
        set_refs(db, refs)
        db.execute("DELETE FROM raw_documents WHERE document_type='scene' AND scene_run_id='run-a'")
    result = verified(archive)
    assert result.scene is None and any(issue.code == "scene_not_available" for issue in result.issues)
    assert result.experiment_facts[0].level == "reported_completed"


def test_auxiliary_scene_is_not_marked_as_direct_memory_evidence(archive):
    with sqlite3.connect(archive) as db:
        refs = [ref("interaction_event", "submitted"), ref("interaction_event", "completed")]
        db.execute("DELETE FROM knowledge_evidence")
        set_refs(db, refs)
    result = verified(archive)
    scene_doc = next(item for item in result.validated_documents if item.record.document_id == "scene")
    assert not scene_doc.direct_reference
    assert all(ref.source_id != "scene" for ref in result.source.evidence_references)


def test_allocation_recomputed_with_existing_evaluator(archive):
    add_allocation(archive)
    result = verified(archive)
    assert result.experiment_facts[0].level == "result_recomputed"
    assert result.experiment_facts[0].allocation_document_id == "allocation"


@pytest.mark.parametrize("mutation", ["digest", "invalid_allocation", "score", "metadata_digest"])
def test_allocation_conflicts_are_hard_errors(archive, mutation):
    add_allocation(archive)
    with sqlite3.connect(archive) as db:
        if mutation == "digest":
            modify_document(db, "allocation", content='{ "allocation":[0,null]}')
        elif mutation == "invalid_allocation":
            content = '{"allocation":[99,null]}'
            digest = sha256(content.encode()).hexdigest()
            modify_document(db, "allocation", content=content,
                            metadata={"source": "ExperimentRunner allocation", "experiment_id": "candidate",
                                      "allocation_digest": digest})
            payload = json.loads(db.execute("SELECT payload_json FROM interaction_events WHERE event_id='completed'").fetchone()[0])
            payload["result_summary"]["allocation_digest"] = digest
            db.execute("UPDATE interaction_events SET payload_json=? WHERE event_id='completed'", (encoded(payload),))
        elif mutation == "score":
            payload = json.loads(db.execute("SELECT payload_json FROM interaction_events WHERE event_id='completed'").fetchone()[0])
            payload["result_summary"]["metrics"]["expected_value"] = 3.0
            db.execute("UPDATE interaction_events SET payload_json=? WHERE event_id='completed'", (encoded(payload),))
        else: modify_document(db, "allocation", metadata={"source": "ExperimentRunner allocation",
                                                              "experiment_id": "candidate", "allocation_digest": "wrong"})
    with pytest.raises(EvidenceValidationError):
        verified(archive)


@pytest.mark.parametrize("mutation", ["missing_summary", "invalid", "nonfinite", "wrong_status"])
def test_invalid_completion_is_not_reported_as_valid_result(archive, mutation):
    with sqlite3.connect(archive) as db:
        payload = json.loads(db.execute("SELECT payload_json FROM interaction_events WHERE event_id='completed'").fetchone()[0])
        if mutation == "missing_summary": payload.pop("result_summary")
        elif mutation == "invalid": payload["result_summary"]["valid"] = False
        elif mutation == "nonfinite": payload["result_summary"]["metrics"]["expected_value"] = "NaN"
        else: payload["result_summary"]["status"] = "failed"
        db.execute("UPDATE interaction_events SET payload_json=? WHERE event_id='completed'", (encoded(payload),))
    result = verified(archive)
    assert result.experiment_facts[0].level == "integrity_verified"
    assert any(issue.code == "result_unverified" for issue in result.issues)


def test_submission_and_start_do_not_prove_completion(archive):
    with sqlite3.connect(archive) as db:
        db.execute("DELETE FROM knowledge_evidence WHERE source_id='completed'")
        refs = [ref("raw_document", "scene"), ref("interaction_event", "submitted"),
                ref("interaction_event", "started")]
        set_refs(db, refs)
    result = verified(archive)
    assert result.experiment_facts[0].status == "running"
    assert result.experiment_facts[0].level == "integrity_verified"


def test_authoritative_new_reflection_same_database(archive):
    reflection = add_reflection(archive)
    result = verified(archive, authority=archive)
    fact, = result.authoritative_reflections
    assert reflection["status"] == fact.status == "verified" and fact.authority_verified
    assert fact.knowledge_id == reflection["knowledge_id"]


def test_authoritative_revision_count_is_replayed_not_trusted(archive):
    reflection = add_reflection(archive)
    with sqlite3.connect(archive) as db:
        row = db.execute("SELECT payload FROM knowledge_revisions WHERE knowledge_id=? AND version=1",
                         (reflection["knowledge_id"],)).fetchone()
        payload = json.loads(row[0])
        payload["observations"]["improved"] = 2
        db.execute("UPDATE knowledge_revisions SET payload=? WHERE knowledge_id=? AND version=1",
                   (encoded(payload), reflection["knowledge_id"]))
    with pytest.raises(EvidenceValidationError, match="observation count"):
        verified(archive, authority=archive)


def test_authoritative_pair_key_row_tampering_is_rejected(archive):
    reflection = add_reflection(archive)
    with sqlite3.connect(archive) as db:
        db.execute("UPDATE reflections SET evidence_pair_key='evidence_pair_fake' WHERE reflection_id=?",
                   (reflection["reflection_id"],))
    with pytest.raises(EvidenceValidationError, match="evidence pair key"):
        verified(archive, authority=archive)


def test_legacy_authoritative_reflection_remains_readable(archive):
    from rade_tasks.knowledge import _identifier

    current = add_reflection(archive)
    old = dict(current)
    old.pop("evidence_pair_key")
    base = {key: value for key, value in old.items()
            if key not in {"reflection_id", "knowledge_id", "knowledge_version", "duplicate_of"}}
    old["reflection_id"] = _identifier("reflection", base)
    with sqlite3.connect(archive) as db:
        db.execute("DROP INDEX reflection_evidence_pair")
        db.execute("ALTER TABLE reflections DROP COLUMN evidence_pair_key")
        db.execute("CREATE UNIQUE INDEX reflection_evidence ON reflections "
                   "(knowledge_id,scene_digest,direction) WHERE version IS NOT NULL")
        db.execute("UPDATE reflections SET reflection_id=?,payload=? WHERE reflection_id=?",
                   (old["reflection_id"], encoded(old), current["reflection_id"]))
        db.execute("UPDATE memories SET source_reflection_id=? WHERE memory_id='m'",
                   (old["reflection_id"],))
        modify_document(db, "reflection-doc", content=encoded(old),
                        metadata={"source": "reflections.payload", "reflection_id": old["reflection_id"],
                                  "status": "verified"})
    before = verified(archive, authority=archive)
    fact, = before.authoritative_reflections
    assert fact.authority_verified and fact.reflection_id == old["reflection_id"]
    from rade_tasks.knowledge import KnowledgeService
    assert KnowledgeService(archive).explain(old["reflection_id"])["reflection_id"] == old["reflection_id"]
    after = verified(archive, authority=archive)
    assert before.fingerprint == after.fingerprint
    assert before.authoritative_reflections[0].fingerprint == after.authoritative_reflections[0].fingerprint


def test_new_reflection_without_pair_constraint_is_rejected(archive):
    add_reflection(archive)
    with sqlite3.connect(archive) as db:
        db.execute("DROP INDEX reflection_evidence_pair")
        db.execute("ALTER TABLE reflections DROP COLUMN evidence_pair_key")
    with pytest.raises(EvidenceValidationError, match="lacks evidence pair constraint"):
        verified(archive, authority=archive)


def test_authoritative_reflection_separate_database(archive, tmp_path):
    external = tmp_path / "authority ! #.sqlite3"
    add_reflection(archive, authority_path=external)
    result = verified(archive, authority=external)
    assert result.authoritative_reflections[0].authority_verified


@pytest.mark.parametrize("mutation", ["no_path", "missing_file", "missing_table", "missing_row"])
def test_missing_authority_is_explicitly_limited(archive, tmp_path, mutation):
    add_reflection(archive)
    path = archive
    if mutation == "no_path": path = None
    elif mutation == "missing_file": path = tmp_path / "missing.sqlite3"
    elif mutation == "missing_table":
        with sqlite3.connect(archive) as db: db.execute("DROP TABLE reflections")
    else:
        with sqlite3.connect(archive) as db: db.execute("DELETE FROM reflections")
    result = verified(archive, authority=path)
    assert not result.authoritative_reflections
    assert any(issue.code == "authority_not_available" for issue in result.issues)
    if mutation == "missing_file": assert not path.exists()


@pytest.mark.parametrize("mutation", ["payload", "knowledge_id", "version", "direction", "source_session",
                                      "source_task", "source_digest", "metadata_source"])
def test_reflection_forgery_or_row_mismatch_fails(archive, mutation):
    add_reflection(archive)
    with sqlite3.connect(archive) as db:
        if mutation in {"payload", "knowledge_id", "version", "direction"}:
            if mutation == "payload":
                data = json.loads(db.execute("SELECT payload FROM reflections").fetchone()[0])
                data["proposal"]["hypothesis"] = "tampered"
                db.execute("UPDATE reflections SET payload=?", (encoded(data),))
            elif mutation == "knowledge_id": db.execute("UPDATE reflections SET knowledge_id='wrong'")
            elif mutation == "version": db.execute("UPDATE reflections SET version=99")
            else: db.execute("UPDATE reflections SET direction='forged'")
        else:
            if mutation == "metadata_source":
                data = json.loads(db.execute("SELECT metadata_json FROM raw_documents WHERE document_id='reflection-doc'").fetchone()[0])
                data["source"] = "forged"
                modify_document(db, "reflection-doc", metadata=data)
            else:
                data = json.loads(db.execute("SELECT content FROM raw_documents WHERE document_id='reflection-doc'").fetchone()[0])
                key = mutation.removeprefix("source_")
                data["source"][{"session": "session_id", "task": "task_id", "digest": "scene_digest"}[key]] = "wrong"
                modify_document(db, "reflection-doc", content=encoded(data))
    with pytest.raises(EvidenceValidationError):
        verified(archive, authority=archive)


def test_rejected_reflection_is_authentic_but_not_authority_verified(archive):
    scene = SceneState(SCENE)
    def missing(_): raise ValueError("experiment missing")
    result = KnowledgeService(archive).propose(
        ReflectionProposal("hypothesis", "conclusion", "baseline", "candidate", "improved"),
        ReflectionSource("session-a", "run-a", "scene.json", SCENE_DIGEST, "scene.json"), scene, missing)
    with sqlite3.connect(archive) as db:
        put_doc(db, "reflection-doc", "reflection", encoded(result),
                metadata={"source": "reflections.payload", "reflection_id": result["reflection_id"],
                          "status": "rejected"})
        db.execute("UPDATE memories SET source_reflection_id=?", (result["reflection_id"],))
        refs = json.loads(db.execute("SELECT evidence_json FROM memory_versions").fetchone()[0])["evidence"]
        refs.append(ref("raw_document", "reflection-doc"))
        set_refs(db, refs)
    validated = verified(archive, authority=archive)
    assert validated.authoritative_reflections[0].record_matched
    assert not validated.authoritative_reflections[0].authority_verified
    assert any(issue.code == "reflection_rejected" for issue in validated.issues)


def test_validator_is_read_only_and_fingerprint_repeats(archive):
    before = tables(archive)
    first = verified(archive)
    second = verified(archive)
    assert first.fingerprint == second.fingerprint and tables(archive) == before
    assert before["graph_entities"] == tables(archive)["graph_entities"]
    assert not tables(archive)["graph_relations"]


@pytest.mark.parametrize("mutation", ["version", "event", "authority"])
def test_fingerprint_changes_with_evidence_snapshot(archive, mutation):
    if mutation == "authority": add_reflection(archive)
    first = verified(archive, authority=archive if mutation == "authority" else None).fingerprint
    with sqlite3.connect(archive) as db:
        if mutation == "version":
            data = json.loads(db.execute("SELECT content_json FROM memory_versions").fetchone()[0])
            data["title"] = "changed"
            db.execute("UPDATE memory_versions SET content_json=?", (encoded(data),))
        elif mutation == "event":
            data = json.loads(db.execute("SELECT payload_json FROM interaction_events WHERE event_id='submitted'").fetchone()[0])
            data["details"]["config_id"] = "changed"
            db.execute("UPDATE interaction_events SET payload_json=? WHERE event_id='submitted'", (encoded(data),))
        else:
            data = json.loads(db.execute("SELECT payload FROM reflections").fetchone()[0])
            data["status"] = "rejected"
            db.execute("UPDATE reflections SET payload=?", (encoded(data),))
    if mutation == "authority":
        with pytest.raises(EvidenceValidationError): verified(archive, authority=archive)
    else:
        assert verified(archive).fingerprint != first


def test_verified_duplicate_reflection_has_no_new_knowledge_version(archive):
    first = add_reflection(archive)
    duplicate = add_reflection(archive, task_id="run-b", session_id="session-b")
    assert duplicate["duplicate_of"] == first["reflection_id"]
    with sqlite3.connect(archive) as db:
        db.execute("INSERT INTO memories VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                   ("m-b", "strategy_lesson", "run-b", duplicate["reflection_id"], "title", "summary",
                    None, None, None, None, None, "{}", "{}", 0.5, "candidate", "llm_extended", NOW, NOW))
        refs = [ref("raw_document", "other-scene"), ref("raw_document", "reflection-doc-b")]
        db.execute("INSERT INTO memory_versions VALUES (?,?,?,?,?,?)",
                   ("m-b", 1, encoded({"evidence": refs}), "initial", encoded({"evidence": refs}), NOW))
        for index, item in enumerate(refs):
            db.execute("INSERT INTO knowledge_evidence VALUES (?,'memory','m-b',?,?,?,?)",
                       (f"b-{index}", item["source_type"], item["source_id"], item["description"], NOW))
        row = db.execute("SELECT version,direction FROM reflections WHERE reflection_id=?",
                         (duplicate["reflection_id"],)).fetchone()
        assert row == (None, None)
    result = validate_graph_evidence(load_graph_input(archive, "m-b"), reflections_database=archive)
    assert result.authoritative_reflections[0].authority_verified
    assert result.authoritative_reflections[0].knowledge_version == first["knowledge_version"]


@pytest.mark.parametrize("mutation", ["delete_prior", "wrong_prior_knowledge", "wrong_prior_version",
                                      "wrong_prior_direction"])
def test_duplicate_reflection_requires_real_matching_original(archive, mutation):
    first = add_reflection(archive)
    duplicate = add_reflection(archive, task_id="run-b", session_id="session-b")
    with sqlite3.connect(archive) as db:
        db.execute("INSERT INTO memories VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                   ("m-b", "strategy_lesson", "run-b", duplicate["reflection_id"], "title", "summary",
                    None, None, None, None, None, "{}", "{}", 0.5, "candidate", "llm_extended", NOW, NOW))
        refs = [ref("raw_document", "other-scene"), ref("raw_document", "reflection-doc-b")]
        db.execute("INSERT INTO memory_versions VALUES (?,?,?,?,?,?)",
                   ("m-b", 1, encoded({"evidence": refs}), "initial", encoded({"evidence": refs}), NOW))
        for index, item in enumerate(refs):
            db.execute("INSERT INTO knowledge_evidence VALUES (?,'memory','m-b',?,?,?,?)",
                       (f"b-{index}", item["source_type"], item["source_id"], item["description"], NOW))
        if mutation == "delete_prior": db.execute("DELETE FROM reflections WHERE reflection_id=?", (first["reflection_id"],))
        elif mutation == "wrong_prior_knowledge": db.execute("UPDATE reflections SET knowledge_id='wrong' WHERE reflection_id=?", (first["reflection_id"],))
        elif mutation == "wrong_prior_version": db.execute("UPDATE reflections SET version=99 WHERE reflection_id=?", (first["reflection_id"],))
        else: db.execute("UPDATE reflections SET direction='wrong' WHERE reflection_id=?", (first["reflection_id"],))
    with pytest.raises(EvidenceValidationError):
        validate_graph_evidence(load_graph_input(archive, "m-b"), reflections_database=archive)


@pytest.mark.parametrize("mutation", ["job_id", "strategy", "config", "seed", "result_ref",
                                      "allocation_digest", "reflection_score", "revision_scope",
                                      "revision_profile"])
def test_authoritative_experiment_and_revision_crosschecks(archive, mutation):
    add_reflection(archive)
    with sqlite3.connect(archive) as db:
        if mutation in {"job_id", "strategy", "config", "seed"}:
            payload = json.loads(db.execute("SELECT payload_json FROM interaction_events WHERE event_id='submitted'").fetchone()[0])
            if mutation == "job_id": payload["job_id"] = "other"
            else: payload["details"][{"strategy": "strategy_id", "config": "config_id", "seed": "seed"}[mutation]] = "wrong"
            db.execute("UPDATE interaction_events SET payload_json=? WHERE event_id='submitted'", (encoded(payload),))
        elif mutation in {"result_ref", "allocation_digest"}:
            payload = json.loads(db.execute("SELECT payload_json FROM interaction_events WHERE event_id='completed'").fetchone()[0])
            key = mutation
            payload["result_summary"][key] = "wrong" if key == "result_ref" else "0" * 64
            db.execute("UPDATE interaction_events SET payload_json=? WHERE event_id='completed'", (encoded(payload),))
        elif mutation == "reflection_score":
            payload = json.loads(db.execute("SELECT payload FROM reflections").fetchone()[0])
            payload["evidence"][1]["expected_value"] = 9.0
            db.execute("UPDATE reflections SET payload=?", (encoded(payload),))
            modify_document(db, "reflection-doc", content=encoded(payload))
        elif mutation == "revision_scope":
            db.execute("UPDATE knowledge_revisions SET scope='{}'")
        else:
            payload = json.loads(db.execute("SELECT payload FROM knowledge_revisions").fetchone()[0])
            payload["reference"]["strategy_id"] = "wrong"
            db.execute("UPDATE knowledge_revisions SET payload=?", (encoded(payload),))
    if mutation == "job_id":
        with pytest.raises(EvidenceValidationError, match="submission identity"):
            verified(archive, authority=archive)
    else:
        with pytest.raises(EvidenceValidationError):
            verified(archive, authority=archive)


def test_contradictory_duplicate_completion_is_rejected(archive):
    with sqlite3.connect(archive) as db:
        payload = json.loads(db.execute("SELECT payload_json FROM interaction_events WHERE event_id='completed'").fetchone()[0])
        put_event(db, "completed-again", 5, "job_completed", payload)
        refs = json.loads(db.execute("SELECT evidence_json FROM memory_versions").fetchone()[0])["evidence"]
        refs.append(ref("interaction_event", "completed-again"))
        set_refs(db, refs)
    with pytest.raises(EvidenceValidationError, match="contradictory"):
        verified(archive)


def test_unowned_session_event_cannot_be_adopted_by_memory(archive):
    with sqlite3.connect(archive) as db:
        put_event(db, "unowned", 5, "job_submitted", {"kind": "experiment", "job_id": "x",
                                                     "details": {"task_id": "run-a"}}, run=None)
        refs = json.loads(db.execute("SELECT evidence_json FROM memory_versions").fetchone()[0])["evidence"]
        refs.append(ref("interaction_event", "unowned"))
        set_refs(db, refs)
    with pytest.raises(EvidenceValidationError, match="another task"):
        verified(archive)


def test_validator_never_opens_source_path(archive, monkeypatch):
    with sqlite3.connect(archive) as db:
        db.execute("UPDATE raw_documents SET source_path='forbidden-source.json' WHERE document_id='scene'")
    original = Path.open
    def forbid(path, *args, **kwargs):
        if path.name == "forbidden-source.json":
            raise AssertionError("source_path was opened")
        return original(path, *args, **kwargs)
    monkeypatch.setattr(Path, "open", forbid)
    assert verified(archive).scene is not None


def test_allocation_cannot_claim_another_experiment(archive):
    add_allocation(archive)
    with sqlite3.connect(archive) as db:
        modify_document(db, "allocation", metadata={"source": "ExperimentRunner allocation",
                                                     "experiment_id": "other",
                                                     "allocation_digest": sha256(b'{"allocation":[0,null]}').hexdigest()})
    with pytest.raises(EvidenceValidationError, match="allocation experiment identity"):
        verified(archive)


@pytest.mark.parametrize("event_id", ["submitted", "started", "completed"])
def test_job_event_status_must_match_event_type(archive, event_id):
    with sqlite3.connect(archive) as db:
        payload = json.loads(db.execute("SELECT payload_json FROM interaction_events WHERE event_id=?", (event_id,)).fetchone()[0])
        payload["status"] = "forged"
        db.execute("UPDATE interaction_events SET payload_json=? WHERE event_id=?", (encoded(payload), event_id))
    with pytest.raises(EvidenceValidationError, match="status mismatch"):
        verified(archive)


@pytest.mark.parametrize("mutation", ["payload", "event_id", "experiment_id", "event_type"])
def test_archived_experiment_document_must_match_real_journal(archive, mutation):
    with sqlite3.connect(archive) as db:
        payload = json.loads(db.execute("SELECT payload_json FROM interaction_events WHERE event_id='submitted'").fetchone()[0])
        metadata = {"source": "Session Journal", "event_id": "submitted",
                    "event_type": "job_submitted", "experiment_id": "candidate"}
        if mutation == "payload": payload["details"]["strategy_id"] = "forged"
        elif mutation == "event_id": metadata["event_id"] = "missing"
        elif mutation == "experiment_id": metadata["experiment_id"] = "other"
        else: metadata["event_type"] = "job_completed"
        put_doc(db, "journal-doc", "experiment", encoded(payload), metadata=metadata)
        refs = json.loads(db.execute("SELECT evidence_json FROM memory_versions").fetchone()[0])["evidence"]
        refs.append(ref("raw_document", "journal-doc"))
        set_refs(db, refs)
    with pytest.raises(EvidenceValidationError, match="differs from journal"):
        verified(archive)


def test_matching_archived_experiment_document_is_integrity_verified(archive):
    with sqlite3.connect(archive) as db:
        payload = json.loads(db.execute("SELECT payload_json FROM interaction_events WHERE event_id='submitted'").fetchone()[0])
        put_doc(db, "journal-doc", "experiment", encoded(payload), metadata={
            "source": "Session Journal", "event_id": "submitted",
            "event_type": "job_submitted", "experiment_id": "candidate"})
        refs = json.loads(db.execute("SELECT evidence_json FROM memory_versions").fetchone()[0])["evidence"]
        refs.append(ref("raw_document", "journal-doc"))
        set_refs(db, refs)
    assert any(item.record.document_id == "journal-doc" for item in verified(archive).validated_documents)


@pytest.mark.parametrize("missing", ["strategy_id", "config_id", "version", "seed"])
def test_incomplete_submission_profile_cannot_prove_completed_strategy(archive, missing):
    with sqlite3.connect(archive) as db:
        payload = json.loads(db.execute("SELECT payload_json FROM interaction_events WHERE event_id='submitted'").fetchone()[0])
        payload["details"].pop(missing)
        db.execute("UPDATE interaction_events SET payload_json=? WHERE event_id='submitted'", (encoded(payload),))
    result = verified(archive)
    assert result.experiment_facts[0].level == "integrity_verified"
    assert any(issue.code == "profile_unverified" for issue in result.issues)
