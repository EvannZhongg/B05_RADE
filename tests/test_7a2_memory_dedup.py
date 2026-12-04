"""Two processes cannot append the same aggregate version twice."""

import sqlite3
import subprocess
import sys

from test_7a2_evidence_merge import two_memories
from test_7a1_reflection_derived import complete_archive
from test_graph_evidence import archive


def test_process_race_is_idempotent(two_memories):
    database, first_id, second_id = two_memories
    script = ("import sys; from pathlib import Path; "
              "from rade_memory import MemoryEvolutionService; "
              "r=MemoryEvolutionService(Path(sys.argv[1])).evolve_memory(sys.argv[2]); "
              "print(r.canonical_memory_id, r.memory_version)")
    jobs = [subprocess.Popen([sys.executable, "-c", script, str(database), memory_id],
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            for memory_id in (first_id, second_id)]
    outputs = [job.communicate(timeout=30) for job in jobs]
    assert all(job.returncode == 0 for job in jobs), outputs
    assert outputs[0][0] == outputs[1][0]
    with sqlite3.connect(database) as db:
        assert db.execute("SELECT COUNT(*) FROM memory_evolution_links").fetchone()[0] == 2
        assert db.execute("SELECT COUNT(*) FROM memory_versions WHERE memory_id IN (?,?)",
                          (first_id, second_id)).fetchone()[0] == 3
