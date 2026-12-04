"""The graph loader reads complete, unverified records from a real SQLite v1 DB."""

import json
import sqlite3
from dataclasses import asdict
from pathlib import Path

import pytest

from rade_memory import GraphInputBundle, GraphLoadError, load_graph_input
from rade_memory.migrations import initialize_database


def encode(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def change_evidence(db, value):
    db.execute("UPDATE memory_versions SET evidence_json=? WHERE memory_id='m' AND version=2",
               (value,))


@pytest.fixture
def database(tmp_path):
    path = tmp_path / "memory 数据库 ! #.sqlite3"
    initialize_database(path)
    with sqlite3.connect(path) as db:
        db.execute("INSERT INTO scene_runs (scene_run_id,session_id,scene_digest,scene_filename,mode,status,"
                   "baseline_experiment_id,selected_experiment_id,baseline_expected_value,final_expected_value,"
                   "started_at,finished_at,error_json) VALUES "
                   "('run-a','session','digest-a','场景.json','rethink','completed','baseline','candidate',1.0,2.0,"
                   "'start','end',NULL),('run-b','session','digest-b',NULL,'norethink','failed',NULL,NULL,NULL,NULL,"
                   "NULL,NULL,'{\"error\":true}')")
        documents = [
            ("a-scene", "run-a", "scene", "\ufeff{\r\n\"P\":[]\r\n}", "wrong-hash", "missing-source.json"),
            ("a-error", "run-a", "error", "plain text is not JSON", "bad-hash", None),
            ("a-model", "run-a", "model_output", "also plain text", "bad-hash", None),
            ("b-scene", "run-b", "scene", "{}", "bad-hash", None),
        ]
        for key, run, kind, content, digest, source in documents:
            db.execute("INSERT INTO raw_documents VALUES (?,?,?,?,?,?,?,?,?)",
                       (key, run, "scene-digest", kind, content, digest, source,
                        '{ "raw" : true }', "created"))
        events = [
            ("a-2", "run-a", 2, "other", '{ "b" : 2 }'),
            ("a-1", "run-a", 1, "job_submitted", '{"job_id":"x"}'),
            ("b-1", "run-b", 3, "job_completed", '{}'),
            ("session-only", None, 4, "message_appended", '{}'),
        ]
        for key, run, sequence, kind, payload in events:
            db.execute("INSERT INTO interaction_events VALUES (?,?,?,?,?,?,?,?,?)",
                       (key, run, "session", sequence, kind, "turn", "tool", payload, "time"))
        db.execute("INSERT INTO memories VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                   ("m", "strategy_lesson", "run-a", None, "title", "summary", None, None, None,
                    None, None, '{ "density": 1 }', "{}", 0.5, "candidate", "llm_extended", "c", "u"))
        old = '{"evidence":[{"source_type":"raw_document","source_id":"a-error"}]}'
        current = '{ "evidence" : [ { "source_type" : "raw_document", "source_id":"a-scene", "description":"x" },' \
                  ' {"source_type":"interaction_event","source_id":"a-1","description":"y"} ] }'
        db.execute("INSERT INTO memory_versions VALUES (?,?,?,?,?,?)",
                   ("m", 1, '{"old":true}', "old", old, "newer-time"))
        db.execute("INSERT INTO memory_versions VALUES (?,?,?,?,?,?)",
                   ("m", 2, '{ "current" : true }', "new", current, "older-time"))
        for key, source_type, source_id in (("link-old", "raw_document", "a-error"),
                                            ("link-current", "raw_document", "a-scene"),
                                            ("link-event", "interaction_event", "a-1")):
            db.execute("INSERT INTO knowledge_evidence VALUES (?,'memory','m',?,?,?,?)",
                       (key, source_type, source_id, None, "created"))
        db.execute("INSERT INTO graph_entities VALUES ('g','Scenario','x',NULL,NULL,'{}','created')")
    return path


def snapshot(path):
    with sqlite3.connect(path) as db:
        # The FTS5 virtual/shadow tables are a rebuildable search index; some
        # have no rowid and are outside the authority-row snapshot.
        tables = [row[0] for row in db.execute(
            "SELECT name FROM sqlite_master WHERE type='table' "
            "AND name NOT LIKE 'memory_fts%' ORDER BY name")]
        return {table: db.execute(f'SELECT * FROM "{table}" ORDER BY rowid').fetchall() for table in tables}


def test_loads_real_schema_and_complete_records(database):
    bundle = load_graph_input(database, "m")
    assert isinstance(bundle, GraphInputBundle)
    assert bundle.memory.memory_id == "m" and bundle.memory.status == "candidate"
    assert bundle.memory.scenario_features_json == '{ "density": 1 }'
    assert asdict(bundle.scene_run)["baseline_experiment_id"] == "baseline"
    assert bundle.scene_run.final_expected_value == 2.0
    assert [item.document_id for item in bundle.run_documents] == ["a-error", "a-model", "a-scene"]
    assert [item.event_id for item in bundle.run_events] == ["a-1", "a-2"]
    assert bundle.run_documents[-1].content == "\ufeff{\r\n\"P\":[]\r\n}"
    assert bundle.run_documents[-1].content_hash == "wrong-hash"
    assert bundle.run_events[0].payload_json == '{"job_id":"x"}'
    assert bundle.run_documents[-1].source_path == "missing-source.json"


@pytest.mark.parametrize("choice,expected", [(None, 2), (1, 1), (2, 2)])
def test_version_selection_uses_version_number(database, choice, expected):
    bundle = load_graph_input(database, "m", version=choice)
    assert bundle.memory_version.version == expected
    assert bundle.memory_version.created_at == ("newer-time" if expected == 1 else "older-time")
    assert [ref.source_id for ref in bundle.evidence_references] == (["a-error"] if expected == 1
                                                               else ["a-scene", "a-1"])


def test_current_references_and_historical_links_are_separate(database):
    bundle = load_graph_input(database, "m")
    assert [ref.source_id for ref in bundle.evidence_references] == ["a-scene", "a-1"]
    assert [link.source_id for link in bundle.evidence_links] == ["a-scene", "a-1", "a-error"]
    assert bundle.evidence_references[0].raw_json == \
           '{ "source_type" : "raw_document", "source_id":"a-scene", "description":"x" }'
    assert bundle.evidence_resolutions[0].raw_document.document_id == "a-scene"
    assert bundle.evidence_resolutions[1].interaction_event.event_id == "a-1"


@pytest.mark.parametrize("source_type,source_id,expected_run", [
    ("raw_document", "b-scene", "run-b"),
    ("interaction_event", "b-1", "run-b"),
])
def test_cross_run_references_keep_actual_ownership(database, source_type, source_id, expected_run):
    with sqlite3.connect(database) as db:
        change_evidence(db, encode({"evidence": [{"source_type": source_type, "source_id": source_id}]}))
    result = load_graph_input(database, "m").evidence_resolutions[0]
    record = result.raw_document or result.interaction_event
    assert record.scene_run_id == expected_run
    assert all(item.scene_run_id == "run-a" for item in load_graph_input(database, "m").run_documents)


@pytest.mark.parametrize("reference", [
    {"source_type": "raw_document", "source_id": "missing"},
    {"source_type": "interaction_event", "source_id": "missing"},
    {"source_type": "alien", "source_id": "a-scene", "extra": 5},
    {"source_type": "raw_document"},
    {"source_id": "a-scene"},
    {"source_type": 5, "source_id": "a-scene"},
    None,
])
def test_missing_unknown_or_incomplete_reference_is_not_dropped(database, reference):
    with sqlite3.connect(database) as db:
        change_evidence(db, encode({"evidence": [reference, reference]}))
    bundle = load_graph_input(database, "m")
    assert len(bundle.evidence_references) == len(bundle.evidence_resolutions) == 2
    assert bundle.evidence_references[0] == bundle.evidence_references[1]
    assert bundle.evidence_references[0].raw_json == encode(reference)
    assert bundle.evidence_resolutions[0].raw_document is None
    assert bundle.evidence_resolutions[0].interaction_event is None


@pytest.mark.parametrize("value", [None, "{}", "[]", '{"evidence":{}}',
                                   '{"evidence":[{"source_type":"alien"}]}'])
def test_null_or_structurally_invalid_evidence_remains_original(database, value):
    with sqlite3.connect(database) as db:
        change_evidence(db, value)
    bundle = load_graph_input(database, "m")
    assert bundle.memory_version.evidence_json == value
    assert len(bundle.evidence_references) == (1 if value and '"alien"' in value else 0)


@pytest.mark.parametrize("status", ["candidate", "needs_review", "validated", "conflicted", "rejected"])
def test_loader_does_not_filter_memory_status(database, status):
    with sqlite3.connect(database) as db:
        db.execute("UPDATE memories SET status=?", (status,))
    assert load_graph_input(database, "m").memory.status == status


@pytest.mark.parametrize("missing", [None, "missing-run"])
def test_absent_or_unresolved_scene_run_is_preserved(database, missing):
    with sqlite3.connect(database) as db:
        db.execute("PRAGMA foreign_keys=OFF")
        db.execute("UPDATE memories SET source_scene_run_id=?", (missing,))
    result = load_graph_input(database, "m")
    assert result.memory.source_scene_run_id == missing
    assert result.scene_run is None and not result.run_documents and not result.run_events
    assert result.evidence_resolutions[0].raw_document is not None


@pytest.mark.parametrize("version", [0, -1, True, "1"])
def test_invalid_version_parameter_rejected(database, version):
    with pytest.raises(GraphLoadError, match="version"):
        load_graph_input(database, "m", version=version)


def test_missing_memory_and_version_are_explicit(database):
    with pytest.raises(GraphLoadError, match="memory not found"):
        load_graph_input(database, "absent")
    with pytest.raises(GraphLoadError, match="memory version not found"):
        load_graph_input(database, "m", version=99)


def test_missing_database_is_not_created(tmp_path):
    path = tmp_path / "not-created.sqlite3"
    with pytest.raises(GraphLoadError, match="database not found"):
        load_graph_input(path, "m")
    assert not path.exists()


@pytest.mark.parametrize("kind", ["empty", "wrong", "no_row"])
def test_uninitialized_or_wrong_schema_never_migrates(tmp_path, kind):
    path = tmp_path / "uninitialized.sqlite3"
    with sqlite3.connect(path) as db:
        if kind != "empty":
            db.execute("CREATE TABLE schema_version (id INTEGER PRIMARY KEY, version INTEGER)")
            if kind == "wrong":
                db.execute("INSERT INTO schema_version VALUES (1,99)")
    before = snapshot(path)
    with pytest.raises(GraphLoadError, match="schema"):
        load_graph_input(path, "m")
    assert snapshot(path) == before


def test_read_does_not_modify_any_table_or_create_tables(database):
    before = snapshot(database)
    load_graph_input(database, "m")
    assert snapshot(database) == before


def test_loader_does_not_open_source_path(database, monkeypatch):
    original = Path.open
    def forbidden(self, *args, **kwargs):
        if self.name == "missing-source.json":
            raise AssertionError("loader touched source_path")
        return original(self, *args, **kwargs)
    monkeypatch.setattr(Path, "open", forbidden)
    assert load_graph_input(database, "m").run_documents[-1].source_path == "missing-source.json"


def test_json_fields_are_not_rewritten_or_validated_semantically(database):
    bundle = load_graph_input(database, "m")
    assert bundle.memory_version.content_json == '{ "current" : true }'
    assert bundle.run_documents[0].content == "plain text is not JSON"
    assert bundle.run_documents[0].metadata_json == '{ "raw" : true }'


def test_query_uses_sqlite_read_only_connection(database, monkeypatch):
    real_connect = sqlite3.connect
    observations = []
    def observe(*args, **kwargs):
        connection = real_connect(*args, **kwargs)
        if kwargs.get("uri"):
            observations.append(args[0])
            connection.set_trace_callback(observations.append)
        return connection
    monkeypatch.setattr(sqlite3, "connect", observe)
    load_graph_input(database, "m")
    assert any("mode=ro" in statement for statement in observations)
    assert any("PRAGMA query_only = ON" in statement for statement in observations)
    assert any(statement == "BEGIN" for statement in observations)
    assert not any(statement.upper().startswith(("INSERT", "UPDATE", "DELETE", "CREATE"))
                   for statement in observations)


def test_all_reads_share_one_snapshot_even_if_writer_commits(database, monkeypatch):
    with sqlite3.connect(database) as db:
        assert db.execute("PRAGMA journal_mode=WAL").fetchone()[0] == "wal"
    real_connect = sqlite3.connect
    changed = []
    def connect(*args, **kwargs):
        connection = real_connect(*args, **kwargs)
        if kwargs.get("uri"):
            def trace(statement):
                if statement.startswith("SELECT * FROM raw_documents WHERE scene_run_id") and not changed:
                    with real_connect(database) as writer:
                        writer.execute("UPDATE raw_documents SET content='new scene' WHERE document_id='a-scene'")
                        writer.execute("UPDATE memories SET title='new title' WHERE memory_id='m'")
                        writer.commit()
                    changed.append(True)
            connection.set_trace_callback(trace)
        return connection
    monkeypatch.setattr(sqlite3, "connect", connect)
    bundle = load_graph_input(database, "m")
    assert changed
    assert bundle.memory.title == "title"
    assert bundle.run_documents[-1].content.startswith("\ufeff{\r\n")
    assert bundle.evidence_resolutions[0].raw_document.content == bundle.run_documents[-1].content
    with real_connect(database) as db:
        assert db.execute("SELECT title FROM memories WHERE memory_id='m'").fetchone()[0] == "new title"


@pytest.mark.parametrize("column", ["content_json", "evidence_json"])
def test_syntactically_invalid_required_json_raises_load_error(database, column):
    with sqlite3.connect(database) as db:
        db.execute("PRAGMA ignore_check_constraints=ON")
        db.execute(f"UPDATE memory_versions SET {column}='{{' WHERE memory_id='m' AND version=2")
    with pytest.raises(GraphLoadError, match=column):
        load_graph_input(database, "m")
