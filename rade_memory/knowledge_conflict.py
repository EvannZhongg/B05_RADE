"""Read-only comparison of independently verified, recomputed experiment claims.

GraphService and KnowledgeVerifier authorize persisted graph associations. The
claim itself is reconstructed from 4B's authoritative reflection and raw
experiment evidence; neither an LLM sentence nor a 5B audit file is evidence.
"""

from __future__ import annotations

import hashlib
import json
import math
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Iterable

from .graph_evidence import validate_graph_evidence
from .database import sqlite_file_uri
from .graph_extractor import _anchors
from .graph_loader import load_graph_input
from .graph_service import GraphService, GraphServiceError
from .graph_writer import _identifier
from .knowledge_conflict_models import (
    KnowledgeClaimSource, KnowledgeConflictAssessment, StrategyProfile,
    TrustedStructuredClaim,
)
from .knowledge_verification import KnowledgeVerifier


class _CannotAssess(Exception):
    def __init__(self, verdict: str, code: str) -> None:
        self.verdict = verdict
        self.code = code


_BASIS = ("same_knowledge_id", "same_scene_digest", "same_sorted_strategy_profiles",
          "same_expected_value_metric", "independent_experiments", "recomputed_results")


def _canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _id(kind: str, value: object) -> str:
    return kind + "_" + hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


def _connect(path: Path) -> sqlite3.Connection:
    db = sqlite3.connect(sqlite_file_uri(path, mode="ro"), uri=True, timeout=3.0)
    try:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA query_only=ON")
        db.execute("PRAGMA busy_timeout=3000")
        return db
    except BaseException:
        db.close()
        raise


def _profile(value: object) -> StrategyProfile:
    if not isinstance(value, dict) or set(value) != {"strategy_id", "config_id", "version", "seed"}:
        raise _CannotAssess("unverifiable", "strategy_profile_invalid")
    try:
        return StrategyProfile(**value)
    except (TypeError, ValueError) as error:
        raise _CannotAssess("unverifiable", "strategy_profile_invalid") from error


def _effect(alternative: float, reference: float) -> str:
    if math.isclose(alternative, reference, rel_tol=1e-12, abs_tol=1e-12):
        return "unchanged"
    return "improved" if alternative > reference else "regressed"


def _source_state(db: sqlite3.Connection, source: KnowledgeClaimSource) -> tuple:
    memory = db.execute("SELECT * FROM memories WHERE memory_id=?", (source.memory_id,)).fetchone()
    version = db.execute("SELECT * FROM memory_versions WHERE memory_id=? AND version=?",
                         (source.memory_id, source.memory_version)).fetchone()
    if memory is None or version is None:
        raise _CannotAssess("unverifiable", "memory_version_unavailable")
    return tuple(memory), tuple(version)


class KnowledgeConflictDetector:
    """Assess explicitly versioned sources without writing knowledge state."""

    def __init__(self, database: Path, reflections_database: Path | None = None) -> None:
        self.database = Path(database)
        self.reflections_database = Path(reflections_database) if reflections_database is not None else self.database

    def _trusted_association(self, evidence, views: tuple, source: KnowledgeClaimSource, fact) -> None:
        anchors = _anchors(evidence)
        experiment = next((item for item in anchors if item.entity_type == "Experiment" and item.anchor
                           and item.anchor.get("experiment_id") == fact.experiment_id), None)
        outcome = next((item for item in anchors if item.entity_type == "Outcome" and item.anchor
                        and item.anchor.get("experiment_id") == fact.experiment_id), None)
        strategy = next((item for item in anchors if item.entity_type == "Strategy" and item.anchor
                         and item.anchor.get("strategy_id") == fact.strategy_id), None)
        if any(item is None for item in (experiment, outcome, strategy)):
            raise _CannotAssess("unverifiable", "entity_anchor_unverifiable")

        def entity_id(item) -> str:
            return _identifier("entity", source.memory_id, source.memory_version,
                               item.entity_type, item.local_id)

        for kind, first, second in (("EVALUATED_IN", strategy, experiment),
                                    ("PRODUCED", experiment, outcome)):
            matches = [view for view in views if view.relation_type == kind
                       and view.source_entity_id == entity_id(first)
                       and view.target_entity_id == entity_id(second)]
            if len(matches) != 1:
                raise _CannotAssess("unverifiable", "association_not_in_verified_query_window")
            decision = KnowledgeVerifier(self.database).verify_relation(
                memory_id=source.memory_id, relation_id=matches[0].relation_id,
                memory_version=source.memory_version)
            if decision.verdict == "unverifiable":
                raise _CannotAssess("unverifiable", "graph_association_unverifiable")
            if decision.verdict != "evidence_consistent":
                raise _CannotAssess("insufficient_evidence", "graph_association_unconfirmed")
            if kind == "PRODUCED" and decision.result_verification_level != "result_recomputed":
                raise _CannotAssess("insufficient_evidence", "result_not_recomputed")
            if decision.source_fingerprint != evidence.fingerprint:
                raise _CannotAssess("unverifiable", "source_fingerprint_changed")

    def _project(self, source: KnowledgeClaimSource) -> TrustedStructuredClaim:
        bundle = load_graph_input(self.database, source.memory_id, version=source.memory_version)
        evidence = validate_graph_evidence(bundle, reflections_database=self.reflections_database)
        authorities = [item for item in evidence.authoritative_reflections
                       if item.reflection_id == bundle.memory.source_reflection_id]
        if len(authorities) != 1 or not authorities[0].authority_verified:
            raise _CannotAssess("unverifiable", "authoritative_reflection_unavailable")
        authority = authorities[0]
        if authority.status != "verified" or not authority.record_matched or not authority.knowledge_id:
            raise _CannotAssess("unverifiable", "authoritative_reflection_unverified")
        if authority.payload.get("duplicate_of") is not None:
            raise _CannotAssess("insufficient_evidence", "duplicate_reflection_not_independent")
        run = bundle.scene_run
        if run is None or evidence.scene is None or run.scene_digest is None:
            raise _CannotAssess("unverifiable", "scene_source_unavailable")
        observations = authority.payload.get("evidence")
        if not isinstance(observations, list) or len(observations) != 2:
            raise _CannotAssess("unverifiable", "reflection_comparison_invalid")
        by_id = {fact.experiment_id: fact for fact in evidence.experiment_facts}
        items = []
        for observation in observations:
            if not isinstance(observation, dict):
                raise _CannotAssess("unverifiable", "reflection_comparison_invalid")
            experiment_id = observation.get("experiment_id")
            fact = by_id.get(experiment_id)
            if fact is None or fact.submission_event_id is None or fact.completion_event_id is None:
                raise _CannotAssess("insufficient_evidence", "experiment_evidence_incomplete")
            if fact.status != "completed" or fact.level != "result_recomputed":
                raise _CannotAssess("insufficient_evidence", "result_not_recomputed")
            profile = _profile(observation.get("profile"))
            if (profile.strategy_id != fact.strategy_id or fact.expected_value is None
                    or not math.isclose(fact.expected_value, observation.get("expected_value", float("nan")),
                                        rel_tol=1e-12, abs_tol=1e-12)):
                raise _CannotAssess("unverifiable", "experiment_comparison_mismatch")
            items.append((profile, fact))
        if len({item[1].experiment_id for item in items}) != 2:
            raise _CannotAssess("unverifiable", "experiment_identity_unverifiable")
        items.sort(key=lambda item: _canonical(item[0].__dict__))
        if items[0][0] == items[1][0]:
            raise _CannotAssess("unverifiable", "strategy_profile_invalid")
        try:
            views = GraphService(self.database).query_graph(
                memory_id=source.memory_id, memory_version=source.memory_version,
                include_hypotheses=True, limit=100)
        except GraphServiceError as error:
            raise _CannotAssess("unverifiable", str(error)) from error
        for _, fact in items:
            self._trusted_association(evidence, tuple(views), source, fact)
        first, second = items
        refs = {("raw_document", authority.document_id)}
        if evidence.scene_document_id is not None:
            refs.add(("raw_document", evidence.scene_document_id))
        for _, fact in items:
            refs.update({("interaction_event", fact.submission_event_id),
                         ("interaction_event", fact.completion_event_id),
                         ("raw_document", fact.allocation_document_id)})
        return TrustedStructuredClaim(
            _id("claim", (source.memory_id, source.memory_version, authority.reflection_id,
                          evidence.fingerprint)), authority.knowledge_id, run.scene_digest,
            first[0], second[0], float(first[1].expected_value), float(second[1].expected_value),
            _effect(second[1].expected_value, first[1].expected_value),
            (first[1].experiment_id, second[1].experiment_id), authority.reflection_id,
            source.memory_id, source.memory_version, evidence.fingerprint,
            "result_recomputed", tuple(sorted(refs)),
        )

    def assess_conflicts(self, sources: Iterable[KnowledgeClaimSource]) -> KnowledgeConflictAssessment:
        supplied = tuple(sources)
        if not supplied or any(not isinstance(item, KnowledgeClaimSource) for item in supplied):
            raise ValueError("sources must contain versioned KnowledgeClaimSource values")
        if len(set(supplied)) != len(supplied):
            raise ValueError("duplicate claim sources")

        def finish(verdict: str, code: str, claims=(), basis=()) -> KnowledgeConflictAssessment:
            claims = tuple(claims)
            identities = [(item.memory_id, item.memory_version, item.reflection_id,
                           item.source_fingerprint) for item in claims]
            pair = ((claims[0].reference_profile, claims[0].alternative_profile)
                    if claims else None)
            return KnowledgeConflictAssessment(
                _id("assessment", (tuple((s.memory_id, s.memory_version) for s in supplied),
                                   verdict, code, identities)), claims[0].knowledge_id if claims else None,
                claims[0].scene_digest if claims else None, pair, verdict, (code,), claims,
                tuple(item.source_fingerprint for item in claims), tuple(basis))

        if not self.database.is_file() or not self.reflections_database.is_file():
            return finish("unverifiable", "database_unavailable")
        if self.database.resolve() != self.reflections_database.resolve():
            return finish("unverifiable", "external_authority_snapshot_unavailable")
        try:
            with closing(_connect(self.database)) as observer:
                before = observer.execute("PRAGMA data_version").fetchone()[0]
                states = {source: _source_state(observer, source) for source in supplied}
                claims = []
                failures = []
                for source in supplied:
                    try:
                        claims.append(self._project(source))
                    except _CannotAssess as error:
                        if observer.execute("PRAGMA data_version").fetchone()[0] != before:
                            raise _CannotAssess("unverifiable", "concurrent_database_change") from None
                        failures.append(error)
                    if observer.execute("PRAGMA data_version").fetchone()[0] != before:
                        raise _CannotAssess("unverifiable", "concurrent_database_change")
                for source in supplied:
                    if _source_state(observer, source) != states[source]:
                        raise _CannotAssess("unverifiable", "memory_version_changed")
                if observer.execute("PRAGMA data_version").fetchone()[0] != before:
                    raise _CannotAssess("unverifiable", "concurrent_database_change")
                for verdict in ("unverifiable", "insufficient_evidence"):
                    first = next((error for error in failures if error.verdict == verdict), None)
                    if first is not None:
                        return finish(first.verdict, first.code)
                if len(claims) < 2:
                    return finish("insufficient_evidence", "independent_claims_required", claims)
                if len({claim.scene_digest for claim in claims}) != 1:
                    return finish("not_comparable", "different_scene_digest", claims)
                if len({(claim.reference_profile, claim.alternative_profile)
                        for claim in claims}) != 1:
                    return finish("not_comparable", "different_strategy_profile", claims)
                if len({claim.knowledge_id for claim in claims}) != 1:
                    return finish("not_comparable", "different_knowledge_id", claims)
                if len({c.reflection_id for c in claims}) != len(claims) or any(
                        set(left.experiment_ids) & set(right.experiment_ids)
                        for index, left in enumerate(claims) for right in claims[index + 1:]):
                    return finish("insufficient_evidence", "experiments_not_independent", claims)
                effects = {claim.observed_effect for claim in claims}
                if {"improved", "regressed"}.issubset(effects):
                    result = finish("conflict_detected", "opposite_recomputed_effects", claims, _BASIS)
                elif len(effects) == 1:
                    result = finish("consistent", "same_recomputed_effect", claims, _BASIS)
                else:
                    result = finish("mixed_evidence", "mixed_recomputed_effects", claims, _BASIS)
                if observer.execute("PRAGMA data_version").fetchone()[0] != before:
                    raise _CannotAssess("unverifiable", "concurrent_database_change")
                return result
        except _CannotAssess as error:
            return finish(error.verdict, error.code)
        except sqlite3.Error:
            return finish("unverifiable", "sqlite_snapshot_unavailable")
        except Exception:
            return finish("unverifiable", "source_evidence_unverifiable")
