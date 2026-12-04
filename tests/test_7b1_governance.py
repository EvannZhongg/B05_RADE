"""Real SQLite governance history gates retrieval and evidence aggregation."""

import sqlite3

import pytest

from rade_memory import (
    GovernanceWriteService, GraphService, KnowledgeGovernanceService,
    MemoryEvolutionService, MemoryRetriever,
)
from rade_memory.knowledge_conflict_models import KnowledgeClaimSource
from rade_memory.knowledge_governance_write_models import GovernanceWriteError
from rade_tasks.scene import SceneState
from test_7a2_evidence_merge import two_memories
from test_7a1_reflection_derived import complete_archive
from test_graph_evidence import archive
from test_graph_evidence import SCENE
from test_knowledge_conflict import TwoExperimentProvider, _add_claim
from test_knowledge_governance_write import TestApprovalVerifier, _approval


def _flag_review(database, memory_id, version=1):
    graph = GraphService(database)
    assert graph.build_memory_graph(memory_id, TwoExperimentProvider()).status == "completed"
    governance = KnowledgeGovernanceService(database)
    service = GovernanceWriteService._from_trusted_application(
        database, TestApprovalVerifier(), governance)
    review = governance.review_conflict((KnowledgeClaimSource(memory_id, version),))
    assert review.verdict == "insufficient_evidence", review.reason_codes
    plan = service.prepare_action(review, "request_review", "test approval")
    service.commit_action(plan, _approval(plan))
    return service


def test_flagged_version_blocks_retrieval_and_all_evolution_paths(two_memories):
    database, first_id, second_id = two_memories
    _flag_review(database, first_id)
    result = MemoryRetriever(database).query(SceneState(SCENE))
    assert first_id not in {item["memory_id"] for item in result["experiences"]}
    assert second_id in {item["memory_id"] for item in result["experiences"]}
    service = MemoryEvolutionService(database)
    with pytest.raises(ValueError):
        service.analyze_memory(first_id)
    with pytest.raises(ValueError):
        service.find_related_memories(first_id)
    with pytest.raises(ValueError):
        service.evolve_memory(second_id)
    with sqlite3.connect(database) as db:
        assert db.execute("SELECT COUNT(*) FROM memory_evolution_links").fetchone()[0] == 0


def test_flagged_aggregate_source_version_blocks_current_target(two_memories):
    database, first_id, second_id = two_memories
    result = MemoryEvolutionService(database).evolve_memory(second_id)
    assert result.status == "merged"
    sources = [item for item in (first_id, second_id) if item != result.canonical_memory_id]
    assert len(sources) == 1
    _flag_review(database, sources[0])
    retrieved = MemoryRetriever(database).query(SceneState(SCENE))
    assert result.canonical_memory_id not in {item["memory_id"] for item in retrieved["experiences"]}
    with pytest.raises(ValueError):
        MemoryEvolutionService(database).evolve_memory(result.canonical_memory_id)


def test_corrupt_or_missing_governance_ledger_fails_closed(two_memories):
    database, first_id, _ = two_memories
    _flag_review(database, first_id)
    with sqlite3.connect(database) as db:
        db.execute("DROP TRIGGER governance_events_immutable_update")
        db.execute("UPDATE knowledge_governance_state_events SET event_hash='0000000000000000000000000000000000000000000000000000000000000000'")
    result = MemoryRetriever(database).query(SceneState(SCENE))
    assert result["experiences"] == []
    with pytest.raises((GovernanceWriteError, sqlite3.Error)):
        MemoryEvolutionService(database).evolve_memory(first_id)


def test_conflict_flagged_blocks_retrieval_and_evolution(two_memories):
    database, first_id, second_id = two_memories
    GraphService(database).build_memory_graph(first_id, TwoExperimentProvider())
    other, _ = _add_claim(database, "opposing", "improved",
                          alternative_config="config-baseline")
    governance = KnowledgeGovernanceService(database)
    review = governance.review_conflict((KnowledgeClaimSource(first_id, 1), other))
    assert review.verdict == "conflict_detected", review.reason_codes
    service = GovernanceWriteService._from_trusted_application(
        database, TestApprovalVerifier(), governance)
    plan = service.prepare_action(review, "flag_conflict", "test opposing evidence")
    service.commit_action(plan, _approval(plan))
    result = MemoryRetriever(database).query(SceneState(SCENE))
    assert first_id not in {item["memory_id"] for item in result["experiences"]}
    with pytest.raises(ValueError):
        MemoryEvolutionService(database).evolve_memory(second_id)


def test_new_unlinked_version_does_not_inherit_old_governance_flag(two_memories):
    database, first_id, _ = two_memories
    _flag_review(database, first_id)
    with sqlite3.connect(database) as db:
        row = db.execute("SELECT content_json,evidence_json FROM memory_versions "
                         "WHERE memory_id=? AND version=1", (first_id,)).fetchone()
        db.execute("INSERT INTO memory_versions VALUES (?,?,?,?,?,?)",
                   (first_id, 2, row[0], "independent reviewed version", row[1],
                    "2026-12-02T00:00:00+00:00"))
    result = MemoryRetriever(database).query(SceneState(SCENE))
    selected = [item for item in result["experiences"] if item["memory_id"] == first_id]
    assert len(selected) == 1 and selected[0]["memory_version"] == 2


def test_missing_ledger_excludes_memory(two_memories):
    database, first_id, _ = two_memories
    with sqlite3.connect(database) as db:
        db.execute("DROP TRIGGER governance_meta_immutable_update")
        db.execute("DROP TRIGGER governance_meta_immutable_delete")
        db.execute("DROP TABLE knowledge_governance_meta")
    result = MemoryRetriever(database).query(SceneState(SCENE))
    assert result["experiences"] == []
    with pytest.raises((GovernanceWriteError, sqlite3.Error)):
        MemoryEvolutionService(database).analyze_memory(first_id)
