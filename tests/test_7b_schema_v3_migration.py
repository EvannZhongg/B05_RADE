"""Transactional v1→v2→v3 migration and optional FTS index."""

import sqlite3
from importlib.resources import files

import pytest

from rade_memory.migrations import _V2, _statements, current_schema_version, initialize_database


def _v1(path):
    script = files("rade_memory").joinpath("schema.sql").read_text(encoding="utf-8")
    with sqlite3.connect(path) as db:
        db.executescript(script)
        db.execute("INSERT INTO schema_version VALUES (1,1)")


def test_upgrade_existing_v1_and_repeat(tmp_path):
    database = tmp_path / "knowledge.sqlite3"
    _v1(database)
    initialize_database(database)
    initialize_database(database)
    assert current_schema_version(database) == 4
    with sqlite3.connect(database) as db:
        assert db.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        assert db.execute("PRAGMA foreign_key_check").fetchall() == []
        assert db.execute("SELECT fts5_available FROM memory_search_state").fetchone()[0] in {0, 1}


def test_failed_upgrade_rolls_back(tmp_path):
    database = tmp_path / "knowledge.sqlite3"
    _v1(database)
    with sqlite3.connect(database) as db:
        db.execute("CREATE TRIGGER fail_schema BEFORE UPDATE ON schema_version "
                   "BEGIN SELECT RAISE(ABORT,'injected migration fault'); END")
    with pytest.raises(sqlite3.DatabaseError, match="injected"):
        initialize_database(database)
    with sqlite3.connect(database) as db:
        assert db.execute("SELECT version FROM schema_version").fetchone()[0] == 1
        assert db.execute("SELECT name FROM sqlite_master WHERE name='memory_evolution_links'").fetchone() is None


def test_upgrade_existing_v2(tmp_path):
    database = tmp_path / "knowledge.sqlite3"
    _v1(database)
    with sqlite3.connect(database) as db:
        for statement in _statements(_V2):
            db.execute(statement)
        db.execute("UPDATE schema_version SET version=2")
    initialize_database(database)
    assert current_schema_version(database) == 4
    with sqlite3.connect(database) as db:
        assert db.execute("PRAGMA foreign_key_check").fetchall() == []


def test_upgrade_existing_v3_to_v4_and_repeat(tmp_path):
    database = tmp_path / "knowledge.sqlite3"
    initialize_database(database)
    with sqlite3.connect(database) as db:
        db.execute("DROP INDEX memory_generation_jobs_status")
        db.execute("DROP TABLE memory_generation_jobs")
        db.execute("UPDATE schema_version SET version=3 WHERE id=1")
    initialize_database(database)
    initialize_database(database)
    assert current_schema_version(database) == 4
    with sqlite3.connect(database) as db:
        assert db.execute("SELECT name FROM sqlite_master WHERE name='memory_generation_jobs'").fetchone()
        assert db.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        assert db.execute("PRAGMA foreign_key_check").fetchall() == []
