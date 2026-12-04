"""Verified local observations enrich Memory without asserting transfer."""

import json
import sqlite3

from rade_memory import GraphService, ReflectionDerivedSummarizer, load_graph_input, validate_graph_evidence
from rade_memory.graph_evidence import _fingerprint
from rade_memory.migrations import current_schema_version
from rade_memory.reflection_derived import _identity
from test_7a1_reflection_derived import complete_archive
from test_graph_evidence import archive
from test_graph_service import PipelineFakeProvider


def test_verified_profiles_scene_and_scores(complete_archive):
    database, reflection = complete_archive
    memory_id, = ReflectionDerivedSummarizer().summarize(database, reflection["reflection_id"]).memory_ids
    evidence = validate_graph_evidence(load_graph_input(database, memory_id), reflections_database=database)
    assert all(item.level == "result_recomputed" for item in evidence.experiment_facts)
    with sqlite3.connect(database) as db:
        content = json.loads(db.execute("SELECT content_json FROM memory_versions WHERE memory_id=?",
                                        (memory_id,)).fetchone()[0])
    assert content["algorithm_version"] == 2
    assert content["candidate_strategy_profile"] == {"strategy_id": "strategy-a", "config_id": "config-a",
                                                     "version": "1", "seed": 7}
    assert content["reference_strategy_profile"]["strategy_id"] == "strategy-b"
    assert content["scenario_features"]["workers"] == 2
    assert content["scenario_features"]["tasks"] == 2
    assert content["applicable_conditions"]["transferability"] == "untested"
    assert content["candidate_expected_value"] == 10.0
    assert content["reference_expected_value"] == 5.0
    assert content["cause"] is None and content["confidence"] is None
    assert content["status"] == "candidate"


def test_legacy_version_retained_and_old_fingerprint_stable(complete_archive):
    database, reflection = complete_archive
    service = ReflectionDerivedSummarizer()
    memory_id, = service.summarize(database, reflection["reflection_id"]).memory_ids
    # Recreate the 7A.1 identity and content from a trusted current v2 observation.
    old_id = _identity(reflection["reflection_id"], reflection["knowledge_version"], 1)
    with sqlite3.connect(database) as db:
        row = db.execute("SELECT * FROM memories WHERE memory_id=?", (memory_id,)).fetchone()
        columns = [item[1] for item in db.execute("PRAGMA table_info(memories)")]
        values = dict(zip(columns, row))
        content = json.loads(db.execute("SELECT content_json FROM memory_versions WHERE memory_id=?",
                                        (memory_id,)).fetchone()[0])
        content["algorithm_version"] = 1
        content["strategy"] = "strategy-a"
        content["scenario_features"] = {}
        content["applicable_conditions"] = {}
        content["experience_rule"] = "Only the cited experiments in this scene were compared."
        for extra in ("reference_experiment_id", "candidate_experiment_id", "reference_strategy_profile",
                      "candidate_strategy_profile", "reference_expected_value", "candidate_expected_value",
                      "observed_effect", "source_scene_digest", "knowledge_id", "knowledge_version"):
            content.pop(extra, None)
        db.execute("DELETE FROM memory_versions WHERE memory_id=?", (memory_id,))
        db.execute("DELETE FROM knowledge_evidence WHERE subject_type='memory' AND subject_id=?", (memory_id,))
        db.execute("DELETE FROM memories WHERE memory_id=?", (memory_id,))
        values.update(memory_id=old_id, strategy="strategy-a",
                      experience_rule="Only the cited experiments in this scene were compared.",
                      scenario_features_json="{}", applicable_conditions_json="{}")
        db.execute("INSERT INTO memories VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", tuple(values.values()))
        db.execute("INSERT INTO memory_versions VALUES (?,?,?,?,?,?)",
                   (old_id, 1, json.dumps(content, ensure_ascii=False), "Initial verified reflection summary",
                    json.dumps({"evidence": content["evidence"]}), values["created_at"]))
        for index, item in enumerate(content["evidence"]):
            db.execute("INSERT INTO knowledge_evidence VALUES (?,'memory',?,?,?,?,?)",
                       (f"v1-link-{index}", old_id, item["source_type"], item["source_id"],
                        item["description"], values["created_at"]))
    old_fingerprint = validate_graph_evidence(load_graph_input(database, old_id, version=1),
                                              reflections_database=database).fingerprint
    graph = GraphService(database)
    assert graph.build_memory_graph(old_id, PipelineFakeProvider()).status == "completed"
    prior_relations = graph.query_graph(memory_id=old_id, memory_version=1)
    assert prior_relations
    result = service.summarize(database, reflection["reflection_id"])
    assert result.memory_ids == (old_id,)
    again = service.summarize(database, reflection["reflection_id"])
    assert again == result
    assert validate_graph_evidence(load_graph_input(database, old_id, version=1),
                                   reflections_database=database).fingerprint == old_fingerprint
    assert graph.query_graph(memory_id=old_id, memory_version=1) == prior_relations
    with sqlite3.connect(database) as db:
        assert [row[0] for row in db.execute("SELECT version FROM memory_versions WHERE memory_id=? ORDER BY version",
                                             (old_id,))] == [1, 2]
        assert db.execute("SELECT COUNT(*) FROM memory_version_snapshots WHERE memory_id=?",
                          (old_id,)).fetchone()[0] == 1


def test_database_schema_is_current(complete_archive):
    assert current_schema_version(complete_archive[0]) == 4
