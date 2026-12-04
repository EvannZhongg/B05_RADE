"""The existing SQLite v1 schema accepts both summary methods."""

import sqlite3

from rade_memory import ReflectionDerivedSummarizer
from rade_memory.migrations import SCHEMA_VERSION, current_schema_version
from test_7a1_reflection_derived import complete_archive
from test_graph_evidence import archive


def test_v1_schema_and_existing_llm_memory(complete_archive):
    database, reflection = complete_archive
    assert current_schema_version(database) == SCHEMA_VERSION == 4
    result = ReflectionDerivedSummarizer().summarize(database, reflection["reflection_id"])
    with sqlite3.connect(database) as db:
        methods = {row[0] for row in db.execute("SELECT summary_method FROM memories")}
        assert methods == {"llm_extended", "reflection_derived"}
        assert db.execute("SELECT version FROM schema_version WHERE id=1").fetchone()[0] == 4
        assert db.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        assert result.memory_ids[0] != "m"
