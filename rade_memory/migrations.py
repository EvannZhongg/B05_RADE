"""Explicit, atomic initialization of the domain-memory schema."""

import sqlite3
from importlib.resources import files
from pathlib import Path

from .database import connect_database, sqlite_file_uri
from .read_budget import connect_readonly


SCHEMA_VERSION = 4


_V4 = """
CREATE TABLE memory_generation_jobs (
    reflection_id TEXT PRIMARY KEY,
    scene_run_id TEXT NOT NULL REFERENCES scene_runs(scene_run_id),
    knowledge_id TEXT NOT NULL,
    knowledge_version INTEGER NOT NULL CHECK(knowledge_version > 0),
    algorithm_version INTEGER NOT NULL CHECK(algorithm_version > 0),
    status TEXT NOT NULL CHECK(status IN
        ('pending','running','completed','retryable_failed','blocked_governance','permanently_failed')),
    attempts INTEGER NOT NULL DEFAULT 0 CHECK(attempts >= 0 AND attempts <= 3),
    last_error_code TEXT,
    updated_at TEXT NOT NULL,
    UNIQUE(reflection_id, knowledge_id, knowledge_version, algorithm_version)
);
CREATE INDEX memory_generation_jobs_status ON memory_generation_jobs(status, updated_at);
"""


_V2 = """
CREATE TABLE memory_version_snapshots (
    memory_id TEXT NOT NULL,
    version INTEGER NOT NULL CHECK(version > 0),
    memory_row_json TEXT NOT NULL CHECK(json_valid(memory_row_json)),
    PRIMARY KEY(memory_id, version),
    FOREIGN KEY(memory_id, version) REFERENCES memory_versions(memory_id, version)
);
CREATE TABLE memory_evolution_links (
    source_memory_id TEXT NOT NULL,
    source_version INTEGER NOT NULL CHECK(source_version > 0),
    target_memory_id TEXT NOT NULL,
    target_version INTEGER NOT NULL CHECK(target_version > 0),
    relation_type TEXT NOT NULL CHECK(relation_type IN
        ('duplicate_of','merged_into','complements','conflicts_with','supersedes')),
    evidence_fingerprint TEXT NOT NULL CHECK(length(evidence_fingerprint)=64),
    details_json TEXT NOT NULL CHECK(json_valid(details_json)),
    created_at TEXT NOT NULL,
    CHECK(source_memory_id <> target_memory_id OR source_version <> target_version),
    PRIMARY KEY(source_memory_id,source_version,target_memory_id,target_version,relation_type),
    FOREIGN KEY(source_memory_id,source_version) REFERENCES memory_versions(memory_id,version),
    FOREIGN KEY(target_memory_id,target_version) REFERENCES memory_versions(memory_id,version)
);
CREATE INDEX memory_evolution_target ON memory_evolution_links(target_memory_id,target_version);
"""

_V3 = """
CREATE TABLE memory_search_state (
    id INTEGER PRIMARY KEY CHECK(id=1),
    index_version INTEGER NOT NULL CHECK(index_version=1),
    fts5_available INTEGER NOT NULL CHECK(fts5_available IN (0,1))
);
"""

_FTS = """
CREATE VIRTUAL TABLE memory_fts USING fts5(
    title,summary,problem,cause,strategy,outcome,experience_rule,
    scenario_features_json,applicable_conditions_json,
    content='memories',content_rowid='rowid'
);
CREATE TRIGGER memory_fts_insert AFTER INSERT ON memories BEGIN
    INSERT INTO memory_fts(rowid,title,summary,problem,cause,strategy,outcome,experience_rule,
                           scenario_features_json,applicable_conditions_json)
    VALUES(new.rowid,new.title,new.summary,new.problem,new.cause,new.strategy,new.outcome,
           new.experience_rule,new.scenario_features_json,new.applicable_conditions_json);
END;
CREATE TRIGGER memory_fts_delete AFTER DELETE ON memories BEGIN
    INSERT INTO memory_fts(memory_fts,rowid,title,summary,problem,cause,strategy,outcome,experience_rule,
                           scenario_features_json,applicable_conditions_json)
    VALUES('delete',old.rowid,old.title,old.summary,old.problem,old.cause,old.strategy,old.outcome,
           old.experience_rule,old.scenario_features_json,old.applicable_conditions_json);
END;
CREATE TRIGGER memory_fts_update AFTER UPDATE ON memories BEGIN
    INSERT INTO memory_fts(memory_fts,rowid,title,summary,problem,cause,strategy,outcome,experience_rule,
                           scenario_features_json,applicable_conditions_json)
    VALUES('delete',old.rowid,old.title,old.summary,old.problem,old.cause,old.strategy,old.outcome,
           old.experience_rule,old.scenario_features_json,old.applicable_conditions_json);
    INSERT INTO memory_fts(rowid,title,summary,problem,cause,strategy,outcome,experience_rule,
                           scenario_features_json,applicable_conditions_json)
    VALUES(new.rowid,new.title,new.summary,new.problem,new.cause,new.strategy,new.outcome,
           new.experience_rule,new.scenario_features_json,new.applicable_conditions_json);
END;
INSERT INTO memory_fts(memory_fts) VALUES('rebuild');
"""


def _read_schema() -> str:
    return files("rade_memory").joinpath("schema.sql").read_text(encoding="utf-8")


def _statements(script: str):
    statement = ""
    for line in script.splitlines(keepends=True):
        statement += line
        if sqlite3.complete_statement(statement):
            yield statement
            statement = ""
    if statement.strip():
        raise ValueError("Incomplete memory schema SQL")


def initialize_database(path: Path) -> None:
    """Add memory tables to a new or existing knowledge.sqlite3 file.

    Existing reflection tables remain under KnowledgeService's lazy setup.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = connect_database(path)
    try:
        connection.execute("BEGIN IMMEDIATE")
        exists = connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'schema_version'"
        ).fetchone()
        if exists:
            row = connection.execute("SELECT version FROM schema_version WHERE id = 1").fetchone()
            if row is None or row["version"] not in {1, 2, 3, 4}:
                raise ValueError("Unsupported domain-memory schema version")
            version = row["version"]
        else:
            for statement in _statements(_read_schema()):
                connection.execute(statement)
            connection.execute("INSERT INTO schema_version (id, version) VALUES (1, 1)")
            version = 1
        if version == 1:
            for statement in _statements(_V2):
                connection.execute(statement)
            connection.execute("UPDATE schema_version SET version=2 WHERE id=1")
            version = 2
        if version == 2:
            for statement in _statements(_V3):
                connection.execute(statement)
            # FTS is an optional, rebuildable index. Absence never changes authority data.
            try:
                connection.execute("CREATE VIRTUAL TABLE temp.__fts_probe USING fts5(content)")
                connection.execute("DROP TABLE temp.__fts_probe")
            except sqlite3.OperationalError:
                fts5 = False
            else:
                fts5 = True
            if fts5:
                for statement in _statements(_FTS):
                    connection.execute(statement)
            connection.execute("INSERT INTO memory_search_state VALUES (1,1,?)", (int(fts5),))
            connection.execute("UPDATE schema_version SET version=3 WHERE id=1")
            version = 3
        if version == 3:
            for statement in _statements(_V4):
                connection.execute(statement)
            connection.execute("UPDATE schema_version SET version=4 WHERE id=1")
        connection.commit()
    except BaseException:
        connection.rollback()
        raise
    finally:
        connection.close()


def current_schema_version(path: Path) -> int | None:
    """Read the initialized version without creating a missing database."""
    if not path.is_file():
        return None
    connection = connect_readonly(sqlite_file_uri(path, mode="ro"), timeout=5.0)
    try:
        row = connection.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name = 'schema_version'"
        ).fetchone()
        if row is None:
            return None
        result = connection.execute("SELECT version FROM schema_version WHERE id = 1").fetchone()
        return result[0] if result else None
    finally:
        connection.close()
