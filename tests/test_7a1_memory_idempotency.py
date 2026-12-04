"""Persistence, concurrency and journal-mode checks for derived memories."""

import sqlite3
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import pytest

from rade_memory import ReflectionDerivedSummarizer
from test_7a1_reflection_derived import complete_archive
from test_graph_evidence import archive


def _run(database, reflection_id):
    return ReflectionDerivedSummarizer().summarize(database, reflection_id).memory_ids


@pytest.mark.parametrize("journal", ["wal", "delete"])
def test_threads_and_journal_modes(complete_archive, journal):
    database, reflection = complete_archive
    with sqlite3.connect(database) as db:
        db.execute(f"PRAGMA journal_mode={journal}")
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: _run(database, reflection["reflection_id"]), range(2)))
    assert results[0] == results[1]
    with sqlite3.connect(database) as db:
        assert db.execute("SELECT COUNT(*) FROM memories WHERE summary_method='reflection_derived'").fetchone()[0] == 1


def test_two_processes_and_restart(complete_archive):
    database, reflection = complete_archive
    script = ("import sys; from pathlib import Path; "
              "from rade_memory import ReflectionDerivedSummarizer; "
              "print(ReflectionDerivedSummarizer().summarize(Path(sys.argv[1]), sys.argv[2]).memory_ids[0])")
    processes = [subprocess.Popen([sys.executable, "-c", script, str(database), reflection["reflection_id"]],
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) for _ in range(2)]
    outputs = [process.communicate(timeout=20) for process in processes]
    assert all(process.returncode == 0 for process in processes), outputs
    assert outputs[0][0] == outputs[1][0]
    assert _run(database, reflection["reflection_id"])[0] == outputs[0][0].strip()
    with sqlite3.connect(database) as db:
        assert db.execute("SELECT COUNT(*) FROM memories WHERE summary_method='reflection_derived'").fetchone()[0] == 1


def test_waits_for_short_sqlite_writer_lock(complete_archive):
    database, reflection = complete_archive
    holder = sqlite3.connect(database, isolation_level=None)
    holder.execute("BEGIN IMMEDIATE")
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(_run, database, reflection["reflection_id"])
            assert not future.done()
            holder.rollback()
            assert len(future.result(timeout=10)) == 1
    finally:
        holder.close()
