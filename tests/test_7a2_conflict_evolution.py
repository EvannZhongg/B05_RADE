"""A true opposing Knowledge Revision blocks positive evidence aggregation."""

import sqlite3
from hashlib import sha256

from rade_memory import MemoryEvolutionService, MemoryRetriever
from rade_tasks.evaluation import evaluate
from rade_tasks.experiments import ExperimentRecord
from rade_tasks.knowledge import KnowledgeService, ReflectionProposal, ReflectionSource
from rade_tasks.scene import SceneState
from test_7a2_evidence_merge import two_memories
from test_7a1_reflection_derived import complete_archive
from test_graph_evidence import SCENE, SCENE_DIGEST, encoded, archive


def test_opposing_revision_blocks_merge_and_retrieval(two_memories):
    database, first_id, second_id = two_memories
    scene = SceneState(SCENE)
    profiles = {"baseline-c": ("strategy-b", "config-baseline", [0, None]),
                "candidate-c": ("strategy-a", "config-a", [None, 1])}
    def lookup(experiment_id):
        strategy, config, allocation = profiles[experiment_id]
        return ExperimentRecord(experiment_id, strategy, config, "1", 7, 30,
                                SCENE_DIGEST, "run-c", "completed", 1.0, 1.0, True,
                                evaluate(scene.snapshot, allocation), None, f"{experiment_id}.json",
                                sha256(encoded({"allocation": allocation}).encode()).hexdigest()), allocation
    conflict = KnowledgeService(database).propose(
        ReflectionProposal("opposite", "opposite", "baseline-c", "candidate-c", "regressed"),
        ReflectionSource("session-c", "run-c", "scene.json", SCENE_DIGEST, "scene.json"),
        scene, lookup)
    assert conflict["status"] == "verified"
    with sqlite3.connect(database) as db:
        latest = db.execute("SELECT status FROM knowledge_revisions WHERE knowledge_id=? "
                            "ORDER BY version DESC LIMIT 1", (conflict["knowledge_id"],)).fetchone()[0]
        assert latest == "conflicted"
        before = db.execute("SELECT COUNT(*) FROM memory_versions").fetchone()[0]
    result = MemoryEvolutionService(database).evolve_memory(first_id)
    assert result.status == "conflict"
    assert MemoryRetriever(database).query(scene)["experiences"] == []
    with sqlite3.connect(database) as db:
        assert db.execute("SELECT COUNT(*) FROM memory_versions").fetchone()[0] == before
        assert db.execute("SELECT COUNT(*) FROM memory_evolution_links").fetchone()[0] == 0
