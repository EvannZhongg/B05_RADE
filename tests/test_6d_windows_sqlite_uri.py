"""Windows extended paths must remain valid SQLite file URIs."""

import os
import sqlite3
from pathlib import Path

import pytest

from rade_memory.database import sqlite_file_uri
from rade_memory.migrations import current_schema_version, initialize_database


@pytest.mark.skipif(os.name != "nt", reason="Windows extended-path syntax")
def test_extended_path_reads_existing_sqlite_database(tmp_path):
    database = tmp_path / "knowledge.sqlite3"
    initialize_database(database)
    extended = Path("\\\\?\\" + str(database.resolve()))

    uri = sqlite_file_uri(extended, mode="ro")
    assert uri.startswith("file:///")
    assert "file://%3F/" not in uri
    with sqlite3.connect(uri, uri=True) as connection:
        assert connection.execute("PRAGMA quick_check").fetchone()[0] == "ok"
    assert current_schema_version(extended) == 4


def test_sqlite_file_uri_rejects_unsupported_mode(tmp_path):
    with pytest.raises(ValueError, match="mode"):
        sqlite_file_uri(tmp_path / "knowledge.sqlite3", mode="rwc")
