"""5D.3 governed graph reads use real SQLite and the existing trusted graph chain."""

import sqlite3
from dataclasses import FrozenInstanceError

import pytest

from rade_memory import GraphService, KnowledgeVerifier
from rade_memory.graph_service import GraphServiceError
from rade_memory.knowledge_governance_write_models import GovernanceWriteError
from test_knowledge_governance_write import (
    _approval, _authority_tables, _legacy_v1_database, _prepare, _services,
)


def _fixture(tmp_path, *, effects=("improved", "regressed"), journal="delete"):
    path, sources, _, _, service, review, _ = _services(tmp_path, effects, journal=journal)
    graph = GraphService(path)
    original = graph.query_graph(include_hypotheses=True, limit=100)
    assert original
    return path, sources, service, review, graph, original


def _mark(service, review, *, decision="flag_conflict"):
    plan = _prepare(service, review, decision)
    result = service.commit_action(plan, _approval(plan))
    return plan, result


@pytest.mark.parametrize("decision,effects,state,disposition,excluded_field", [
    ("flag_conflict", ("improved", "regressed"), "conflict_flagged", "conflict_flagged", "excluded_conflict_flagged"),
    ("request_review", ("improved", "unchanged"), "needs_review", "review_required", "excluded_needs_review"),
])
def test_d3_default_excludes_flagged_and_diagnostic_marks(
        tmp_path, decision, effects, state, disposition, excluded_field):
    path, sources, service, review, graph, original = _fixture(tmp_path, effects=effects)
    before = _authority_tables(path)
    plan, result = _mark(service, review, decision=decision)
    ordinary = graph.query_graph(include_hypotheses=True, limit=100)
    assert ordinary == original
    safe = graph.query_governed_graph(include_hypotheses=True, limit=100)
    assert safe.relations == () and safe.total_verified == len(original)
    assert getattr(safe, excluded_field) == len(original)
    assert safe.governance_snapshot_verified
    diagnostic = graph.query_governed_graph(include_hypotheses=True,
                                             include_flagged=True, limit=100)
    assert len(diagnostic.relations) == len(original)
    assert all(item.governance_state == state and item.governance_disposition == disposition
               and item.governance_action_id == plan.action_id
               and item.governance_event_seq in result.event_sequences
               and item.relation in original for item in diagnostic.relations)
    assert before == _authority_tables(path)
    with pytest.raises(FrozenInstanceError):
        diagnostic.relations[0].governance_state = None


def test_d3_unflagged_is_not_verified_and_original_query_unchanged(tmp_path):
    path, _, _, _, graph, original = _fixture(tmp_path)
    result = graph.query_governed_graph(include_hypotheses=True, limit=100)
    assert len(result.relations) == len(original)
    assert result.unflagged_count == result.total_verified == len(original)
    assert all(item.governance_state is None and item.governance_disposition == "not_flagged"
               and item.governance_action_id is None and item.governance_event_seq is None
               for item in result.relations)
    assert tuple(item.relation for item in result.relations) == original


def test_d3_governance_filter_precedes_limit_and_keeps_order(tmp_path):
    path, sources, service, review, graph, original = _fixture(tmp_path)
    first = original[0]
    # Mark only one target through a legitimate review. Other targets remain
    # visible when a subsequent version/source is added by the fixture.
    _mark(service, review)
    result = graph.query_governed_graph(include_hypotheses=True, limit=1)
    assert not result.relations and result.excluded_conflict_flagged == len(original)
    diagnostic = graph.query_governed_graph(include_hypotheses=True, limit=1,
                                             include_flagged=True)
    assert diagnostic.relations[0].relation == first
    assert graph.query_graph(include_hypotheses=True, limit=1) == (first,)


@pytest.mark.parametrize("damage,expected", [
    ("action", "governance_history_corrupt"),
    ("event", "governance_history_corrupt"),
    ("meta", "governance_schema_unavailable"),
    ("instance", "database_instance_mismatch"),
])
def test_d3_governed_query_fails_closed_on_ledger_damage(tmp_path, damage, expected):
    path, _, service, review, graph, original = _fixture(tmp_path)
    _mark(service, review)
    with sqlite3.connect(path) as db:
        if damage == "action":
            db.execute("DROP TRIGGER governance_actions_immutable_update")
            db.execute("UPDATE knowledge_governance_actions SET reason='changed'")
        elif damage == "event":
            db.execute("DROP TRIGGER governance_events_immutable_update")
            db.execute("UPDATE knowledge_governance_state_events SET event_seq=event_seq+20")
        elif damage == "instance":
            db.execute("DROP TRIGGER governance_meta_immutable_update")
            db.execute("UPDATE knowledge_governance_meta SET database_instance_id=?", ("f" * 32,))
        else:
            db.execute("DROP TRIGGER governance_meta_immutable_delete")
            db.execute("DELETE FROM knowledge_governance_meta")
    with pytest.raises(GovernanceWriteError, match=expected):
        graph.query_governed_graph(include_hypotheses=True)
    assert graph.query_graph(include_hypotheses=True, limit=100) == original


def test_d3_missing_governance_schema_is_not_unflagged(tmp_path):
    from test_knowledge_conflict import _dataset
    from rade_memory import KnowledgeClaimSource

    path, sources, _ = _dataset(tmp_path)
    graph = GraphService(path)
    assert graph.query_graph(include_hypotheses=True)
    with pytest.raises(GovernanceWriteError, match="governance_schema_unavailable"):
        graph.query_governed_graph(include_hypotheses=True)


def test_d3_legacy_state_is_rejected(tmp_path):
    path, action_id, memory_id, _ = _legacy_v1_database(tmp_path)
    from rade_memory import GovernanceWriteService
    GovernanceWriteService(path).initialize()
    graph = GraphService(path)
    assert graph.query_graph(memory_id=memory_id, memory_version=1, include_hypotheses=True)
    with pytest.raises(GovernanceWriteError, match="legacy_event_sequence_unbound"):
        graph.query_governed_graph(memory_id=memory_id, memory_version=1,
                                   include_hypotheses=True)


@pytest.mark.parametrize("decision,effects,reason", [
    ("flag_conflict", ("improved", "regressed"), "governance_conflict_flagged"),
    ("request_review", ("improved", "unchanged"), "governance_needs_review"),
])
def test_d3_governed_verifier_blocks_flagged_without_certifying_refs(
        tmp_path, decision, effects, reason):
    path, sources, service, review, graph, original = _fixture(tmp_path, effects=effects)
    _mark(service, review, decision=decision)
    target = original[0]
    verifier = KnowledgeVerifier(path)
    legacy = verifier.verify_relation(memory_id=target.memory_id,
                                      relation_id=target.relation_id)
    assert legacy.verdict != "unverifiable" or reason not in legacy.reason_codes
    governed = verifier.verify_governed_relation(memory_id=target.memory_id,
                                                  relation_id=target.relation_id)
    assert governed.verdict == "unverifiable" and reason in governed.reason_codes
    assert governed.evidence_refs == () and not governed.claim_semantics_verified
    assert governed.governance_state in {"conflict_flagged", "needs_review"}
    assert governed.governance_integrity_verified
    assert graph.query_graph(include_hypotheses=True, limit=100) == original


def test_d3_governed_verifier_preserves_normal_verdict(tmp_path):
    path, _, _, _, _, original = _fixture(tmp_path)
    target = original[0]
    verifier = KnowledgeVerifier(path)
    legacy = verifier.verify_relation(memory_id=target.memory_id,
                                      relation_id=target.relation_id)
    governed = verifier.verify_governed_relation(memory_id=target.memory_id,
                                                  relation_id=target.relation_id)
    assert governed.verdict == legacy.verdict
    assert governed.governance_state is None and governed.governance_integrity_verified


@pytest.mark.parametrize("damage,reason", [
    ("meta", "governance_schema_unavailable"),
    ("action", "governance_history_corrupt"),
])
def test_d3_governed_verifier_rejects_unavailable_governance(tmp_path, damage, reason):
    path, _, service, review, _, original = _fixture(tmp_path)
    _mark(service, review)
    with sqlite3.connect(path) as db:
        if damage == "meta":
            db.execute("DROP TRIGGER governance_meta_immutable_delete")
            db.execute("DELETE FROM knowledge_governance_meta")
        else:
            db.execute("DROP TRIGGER governance_actions_immutable_update")
            db.execute("UPDATE knowledge_governance_actions SET reason='changed'")
    target = original[0]
    result = KnowledgeVerifier(path).verify_governed_relation(
        memory_id=target.memory_id, relation_id=target.relation_id)
    assert result.verdict == "unverifiable" and reason in result.reason_codes
    assert result.evidence_refs == () and not result.claim_semantics_verified


def test_d3_snapshot_change_rejected(tmp_path, monkeypatch):
    path, _, _, _, graph, _ = _fixture(tmp_path, journal="wal")
    original = graph._query_graph_in_snapshot
    def concurrent_commit(db, **kwargs):
        result = original(db, **kwargs)
        with sqlite3.connect(path) as writer:
            writer.execute("UPDATE memories SET title=title||' changed' WHERE memory_id=(SELECT MIN(memory_id) FROM memories)")
        return result
    monkeypatch.setattr(graph, "_query_graph_in_snapshot", concurrent_commit)
    with pytest.raises(GraphServiceError, match="graph_snapshot_changed"):
        graph.query_governed_graph(include_hypotheses=True)


@pytest.mark.parametrize("journal", ["wal", "delete"])
def test_d3_same_snapshot_on_both_sqlite_journal_modes(tmp_path, journal):
    path, _, service, review, graph, original = _fixture(tmp_path, journal=journal)
    before = _authority_tables(path)
    _mark(service, review)
    result = graph.query_governed_graph(include_hypotheses=True, include_flagged=True)
    assert result.governance_snapshot_verified
    assert result.total_verified == len(original)
    assert result.excluded_conflict_flagged == 0
    assert before == _authority_tables(path)
    with sqlite3.connect(path) as db:
        assert db.execute("PRAGMA journal_mode").fetchone()[0] == journal


@pytest.mark.parametrize("selector", [
    {"relation_type": "PRODUCED"},
    {"relation_type": "EVALUATED_IN"},
    {"entity_type": "Experiment"},
    {"status": "observed"},
    {"memory_version": 1, "memory_id": "m-1"},
])
def test_d3_query_filters_match_legacy_trusted_result(tmp_path, selector):
    _, _, _, _, graph, _ = _fixture(tmp_path)
    ordinary = graph.query_graph(include_hypotheses=True, limit=100, **selector)
    governed = graph.query_governed_graph(include_hypotheses=True, limit=100, **selector)
    assert tuple(item.relation for item in governed.relations) == ordinary
    assert governed.total_verified == len(ordinary)


@pytest.mark.parametrize("bad,kwargs", [
    ("limit", {"limit": 0}),
    ("limit", {"limit": 101}),
    ("include_flagged", {"include_flagged": 1}),
])
def test_d3_invalid_governed_query_arguments_fail(tmp_path, bad, kwargs):
    _, _, _, _, graph, _ = _fixture(tmp_path)
    with pytest.raises(GraphServiceError, match=bad):
        graph.query_governed_graph(**kwargs)


def test_d3_verifier_missing_schema_returns_explicit_unverifiable(tmp_path):
    from test_knowledge_conflict import _dataset

    path, _, _ = _dataset(tmp_path)
    view = GraphService(path).query_graph(include_hypotheses=True)[0]
    result = KnowledgeVerifier(path).verify_governed_relation(
        memory_id=view.memory_id, relation_id=view.relation_id)
    assert result.verdict == "unverifiable"
    assert result.reason_codes == ("governance_schema_unavailable",)
    assert result.evidence_refs == () and not result.governance_integrity_verified


def test_d3_verifier_legacy_state_refuses(tmp_path):
    from rade_memory import GovernanceWriteService

    path, _, memory_id, _ = _legacy_v1_database(tmp_path)
    GovernanceWriteService(path).initialize()
    view = GraphService(path).query_graph(memory_id=memory_id, memory_version=1,
                                          include_hypotheses=True)[0]
    result = KnowledgeVerifier(path).verify_governed_relation(
        memory_id=memory_id, memory_version=1, relation_id=view.relation_id)
    assert result.verdict == "unverifiable"
    assert result.reason_codes == ("legacy_event_sequence_unbound",)
    assert result.evidence_refs == ()


def test_d3_unrelated_corrupt_action_blocks_query(tmp_path):
    from test_knowledge_governance_write import _d22_insert_coherent_action

    path, _, service, review, graph, _ = _fixture(tmp_path)
    plan, _ = _mark(service, review)
    unrelated = _d22_insert_coherent_action(
        path, plan, decision="record_consistency",
        expected=("conflict_flagged",) * len(plan.targets))
    with sqlite3.connect(path) as db:
        db.execute("DROP TRIGGER governance_actions_immutable_update")
        db.execute("UPDATE knowledge_governance_actions SET reason='tampered' WHERE action_id=?",
                   (unrelated,))
    with pytest.raises(GovernanceWriteError, match="governance_history_corrupt"):
        graph.query_governed_graph(include_hypotheses=True)


def test_d3_filter_before_limit_with_mixed_targets(tmp_path):
    from test_knowledge_conflict import _add_claim

    path, sources, service, review, graph, _ = _fixture(tmp_path)
    _mark(service, review)
    third, _ = _add_claim(path, 3, "improved")
    full = graph.query_graph(include_hypotheses=True, limit=100)
    expected = tuple(item for item in full if item.memory_id == third.memory_id)
    assert expected
    result = graph.query_governed_graph(include_hypotheses=True, limit=1)
    assert len(result.relations) == 1
    assert result.relations[0].relation == expected[0]
    assert result.excluded_conflict_flagged == len(full) - len(expected)


def test_d3_version_scoping_does_not_inherit_old_flag(tmp_path):
    from test_knowledge_conflict import _add_claim

    path, sources, service, review, graph, _ = _fixture(tmp_path)
    _mark(service, review)
    # A new Memory has no governance event even though the original pair is flagged.
    third, _ = _add_claim(path, 3, "improved")
    result = graph.query_governed_graph(memory_id=third.memory_id,
                                         memory_version=third.memory_version,
                                         include_hypotheses=True)
    assert result.relations and all(item.governance_disposition == "not_flagged"
                                    for item in result.relations)
