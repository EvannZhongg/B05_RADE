"""Candidate retrieval excludes review and conflicted knowledge."""

import sqlite3

from rade_memory import MemoryRetriever
from rade_tasks.scene import SceneState
from test_7a2_evidence_merge import two_memories
from test_7a1_reflection_derived import complete_archive
from test_graph_evidence import SCENE, archive


def test_needs_review_is_excluded(two_memories):
    database, first_id, second_id = two_memories
    with sqlite3.connect(database) as db:
        db.execute("UPDATE memories SET status='needs_review' WHERE memory_id=?", (first_id,))
    result = MemoryRetriever(database).query(SceneState(SCENE))
    assert first_id not in {item["memory_id"] for item in result["experiences"]}
    assert second_id in {item["memory_id"] for item in result["experiences"]}
