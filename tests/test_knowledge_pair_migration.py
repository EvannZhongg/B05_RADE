"""Legacy Reflection migration keeps historical identity and fails atomically."""

import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pytest

from rade_tasks.knowledge import KnowledgeService, _identifier
from test_knowledge import comparison


OLD_SCHEMA = """
CREATE TABLE reflections (
 reflection_id TEXT PRIMARY KEY, knowledge_id TEXT, version INTEGER,
 scene_digest TEXT NOT NULL, direction TEXT, payload TEXT NOT NULL
);
CREATE UNIQUE INDEX reflection_evidence ON reflections
 (knowledge_id,scene_digest,direction) WHERE version IS NOT NULL;
CREATE UNIQUE INDEX reflection_version ON reflections
 (knowledge_id,version) WHERE version IS NOT NULL;
CREATE TABLE knowledge_revisions (
 knowledge_id TEXT NOT NULL, version INTEGER NOT NULL, scope TEXT NOT NULL,
 status TEXT NOT NULL, payload TEXT NOT NULL, PRIMARY KEY (knowledge_id,version)
);
CREATE INDEX knowledge_scope ON knowledge_revisions(scope,status);
"""


def _legacy_database(path):
    seed = path.with_name("seed.sqlite3")
    proposal, source, scene, records = comparison((10, 10), "legacy")
    first = KnowledgeService(seed).propose(proposal, source, scene, records.__getitem__)
    KnowledgeService(seed).propose(replace(proposal, conclusion="old duplicate wording"),
                                   source, scene, records.__getitem__)
    with sqlite3.connect(seed) as source_db, sqlite3.connect(path) as target:
        target.executescript(OLD_SCHEMA)
        rows = source_db.execute("SELECT reflection_id,knowledge_id,version,scene_digest,direction,payload "
                                 "FROM reflections").fetchall()
        identities = {}
        transformed = []
        for row in rows:
            payload = json.loads(row[5])
            payload.pop("evidence_pair_key")
            base = {key: value for key, value in payload.items()
                    if key not in {"reflection_id", "knowledge_id", "knowledge_version", "duplicate_of"}}
            old_id = _identifier("reflection", base)
            identities[row[0]] = old_id
            payload["reflection_id"] = old_id
            transformed.append((row, payload, old_id))
        for row, payload, old_id in transformed:
            if "duplicate_of" in payload:
                payload["duplicate_of"] = identities[payload["duplicate_of"]]
            target.execute("INSERT INTO reflections VALUES (?,?,?,?,?,?)",
                           (old_id, *row[1:5], json.dumps(payload, sort_keys=True, ensure_ascii=False)))
        for row in source_db.execute("SELECT * FROM knowledge_revisions"):
            target.execute("INSERT INTO knowledge_revisions VALUES (?,?,?,?,?)", row)
    return path, identities[first["reflection_id"]], first["knowledge_id"], scene


def test_old_database_migrates_without_changing_reflection_or_revision(tmp_path):
    path, old_id, knowledge_id, scene = _legacy_database(tmp_path / "legacy.sqlite3")
    with sqlite3.connect(path) as db:
        before = db.execute("SELECT * FROM knowledge_revisions").fetchall()
    service = KnowledgeService(path)
    assert service.explain(old_id)["reflection_id"] == old_id
    assert service.explain(knowledge_id)["observations"] == {"improved": 1}
    assert service.query(scene)[0]["version"] == 1
    with sqlite3.connect(path) as db:
        duplicate = json.loads(db.execute(
            "SELECT payload FROM reflections WHERE version IS NULL"
        ).fetchone()[0])
    assert duplicate["duplicate_of"] == old_id
    assert service.explain(duplicate["reflection_id"])["duplicate_of"] == old_id
    with sqlite3.connect(path) as db:
        assert before == db.execute("SELECT * FROM knowledge_revisions").fetchall()
        row = db.execute("SELECT evidence_pair_key FROM reflections WHERE reflection_id=?", (old_id,)).fetchone()
        assert row[0].startswith("evidence_pair_")
        indexes = {item[1] for item in db.execute("PRAGMA index_list(reflections)")}
        assert "reflection_evidence" not in indexes
        assert "reflection_evidence_pair" in indexes
    # Repeated migration is idempotent.
    assert service.explain(old_id)["reflection_id"] == old_id


def test_failed_migration_rolls_back_schema_and_index(tmp_path):
    path, old_id, _, _ = _legacy_database(tmp_path / "legacy.sqlite3")
    with sqlite3.connect(path) as db:
        db.execute("UPDATE reflections SET payload='{}' WHERE reflection_id=?", (old_id,))
    with pytest.raises((KeyError, ValueError, TypeError)):
        KnowledgeService(path).explain(old_id)
    with sqlite3.connect(path) as db:
        columns = {row[1] for row in db.execute("PRAGMA table_info(reflections)")}
        indexes = {item[1] for item in db.execute("PRAGMA index_list(reflections)")}
    assert "evidence_pair_key" not in columns
    assert "reflection_evidence" in indexes
    assert "reflection_evidence_pair" not in indexes


def test_concurrent_migration_is_serialized(tmp_path):
    path, old_id, _, _ = _legacy_database(tmp_path / "legacy.sqlite3")
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda _: KnowledgeService(path).explain(old_id), range(4)))
    assert all(item["reflection_id"] == old_id for item in results)
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT count(*) FROM knowledge_revisions").fetchone()[0] == 1


def test_new_database_has_pair_constraint(tmp_path):
    path = tmp_path / "new.sqlite3"
    proposal, source, scene, records = comparison((10, 10), "new")
    result = KnowledgeService(path).propose(proposal, source, scene, records.__getitem__)
    with sqlite3.connect(path) as db:
        key = db.execute("SELECT evidence_pair_key FROM reflections WHERE reflection_id=?",
                         (result["reflection_id"],)).fetchone()[0]
        assert key == result["evidence_pair_key"]
        assert "reflection_evidence_pair" in {item[1] for item in db.execute("PRAGMA index_list(reflections)")}
