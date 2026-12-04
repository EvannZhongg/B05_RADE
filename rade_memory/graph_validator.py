"""Pure, conservative validation of 4C candidates against a 4B evidence snapshot."""

from __future__ import annotations

import json
import math
import re

from .graph_candidate_models import (CandidateEvidenceRef, GraphEntityCandidate,
                                     GraphExtractionResult, GraphRelationCandidate)
from .graph_evidence import ExperimentFact, ValidatedEvidenceBundle
from .graph_extractor import _allowed_refs, _anchors
from .graph_validation_models import GraphValidationResult, RejectedRelation, ValidatedRelation


class GraphValidationError(ValueError):
    """The extraction and evidence snapshots cannot be validated together."""


_ENDPOINTS = {
    "HAS_PROBLEM": ("Scenario", "Problem"),
    "MAY_BE_CAUSED_BY": ("Problem", "Cause"),
    "ADDRESSES": ("Strategy", "Problem"),
    "EVALUATED_IN": ("Strategy", "Experiment"),
    "PRODUCED": ("Experiment", "Outcome"),
    "SUPPORTS": ("Outcome", "Experience"),
    "APPLIES_TO": ("Experience", "Scenario"),
    "DERIVED_FROM": ("Experience", "Outcome"),
    "OBSERVED_IN": ("Problem", "Scenario"),
}


def _reference_error(refs: object, direct: set[CandidateEvidenceRef], *, required: bool) -> str | None:
    if not isinstance(refs, tuple) or (required and not refs):
        return "missing_direct_evidence"
    seen: set[CandidateEvidenceRef] = set()
    for ref in refs:
        if (not isinstance(ref, CandidateEvidenceRef)
                or ref.source_type not in {"raw_document", "interaction_event"}
                or not isinstance(ref.source_id, str) or not ref.source_id):
            return "invalid_evidence_reference"
        if ref in seen:
            return "duplicate_evidence_reference"
        seen.add(ref)
        if ref not in direct:
            return "evidence_not_current_direct"
    return None


def _snapshot_entities(evidence: ValidatedEvidenceBundle,
                       extraction: GraphExtractionResult,
                       direct: set[CandidateEvidenceRef]) -> tuple[GraphEntityCandidate, ...]:
    try:
        expected = {item.local_id: item for item in _anchors(evidence)}
    except (TypeError, ValueError) as error:
        raise GraphValidationError("cannot verify deterministic anchors") from error
    if not isinstance(extraction.entities, tuple):
        raise GraphValidationError("entities must be a tuple")
    entities = []
    seen = set()
    for item in extraction.entities:
        if not isinstance(item, GraphEntityCandidate):
            raise GraphValidationError("invalid entity candidate")
        if (not isinstance(item.local_id, str)
                or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,63}", item.local_id)
                or item.local_id in seen):
            raise GraphValidationError("duplicate or invalid entity local_id")
        seen.add(item.local_id)
        if (not isinstance(item.name, str) or not item.name.strip()
                or (item.description is not None and not isinstance(item.description, str))):
            raise GraphValidationError("invalid entity fields")
        if error := _reference_error(item.evidence_refs, direct, required=item.entity_type in {"Problem", "Cause"}):
            raise GraphValidationError(f"entity {item.local_id}: {error}")
        if item.origin == "deterministic":
            if item.local_id not in expected or item != expected[item.local_id]:
                raise GraphValidationError(f"forged deterministic anchor: {item.local_id}")
        elif item.origin == "llm":
            if (item.entity_type not in {"Problem", "Cause"} or item.anchor is not None
                    or item.properties):
                raise GraphValidationError(f"invalid LLM entity: {item.local_id}")
        else:
            raise GraphValidationError(f"invalid entity origin: {item.local_id}")
        # Do not retain caller-owned containers, including an injected mutable
        # evidence_refs list on an otherwise frozen dataclass.
        entities.append(GraphEntityCandidate(item.local_id, item.entity_type, item.name,
                                             item.description, item.properties,
                                             tuple(item.evidence_refs), item.origin, item.anchor))
    if not set(expected).issubset(seen):
        raise GraphValidationError("deterministic anchors are missing")
    return tuple(entities)


def _experiment(entity: GraphEntityCandidate, facts: dict[str, ExperimentFact]) -> ExperimentFact | None:
    anchor = entity.anchor
    experiment_id = anchor.get("experiment_id") if anchor is not None else None
    return facts.get(experiment_id) if isinstance(experiment_id, str) else None


def _has_problem_basis(evidence: ValidatedEvidenceBundle,
                       refs: tuple[CandidateEvidenceRef, ...], name: str) -> bool:
    phrase = name.strip().casefold()
    ids = {(ref.source_type, ref.source_id) for ref in refs}
    for doc in evidence.validated_documents:
        if (("raw_document", doc.record.document_id) in ids and doc.direct_reference
                and doc.record.document_type in {"error", "reflection"}
                and phrase in doc.record.content.casefold()):
            return True
    for event in evidence.validated_events:
        if ("interaction_event", event.record.event_id) in ids:
            error = event.payload.get("error")
            if (event.record.event_type in {"job_failed", "application_scene_task"}
                    and isinstance(error, str) and phrase in error.casefold()):
                return True
    return False


def _matching_reflection(evidence: ValidatedEvidenceBundle,
                         refs: tuple[CandidateEvidenceRef, ...],
                         fact: ExperimentFact) -> tuple[str, bool]:
    """Return provenance eligibility, never natural-language rule semantics."""
    cited = {ref.source_id for ref in refs if ref.source_type == "raw_document"}
    documents = [doc for doc in evidence.validated_documents
                 if doc.direct_reference and doc.record.document_type == "reflection"
                 and doc.record.document_id in cited]
    source_id = evidence.source.memory.source_reflection_id
    if not documents:
        return "source_link_missing", False
    for doc in documents:
        try:
            payload = json.loads(doc.record.content)
        except (TypeError, ValueError):
            return "reflection_invalid", False
        if not isinstance(payload, dict) or payload.get("reflection_id") != source_id:
            if isinstance(payload, dict) and payload.get("status") == "rejected":
                return "reflection_rejected", False
            return "reflection_identity_mismatch", False
        if payload.get("status") == "rejected":
            return "reflection_rejected", False
        source = payload.get("source")
        run = evidence.source.scene_run
        if (not isinstance(source, dict) or run is None
                or source.get("task_id") != run.scene_run_id
                or source.get("session_id") != run.session_id
                or source.get("scene_digest") != run.scene_digest):
            return "reflection_scene_mismatch", False
        proposal = payload.get("proposal")
        observations = payload.get("evidence")
        if not isinstance(proposal, dict) or not isinstance(observations, list):
            return "reflection_identity_mismatch", False
        candidate_id = proposal.get("experiment_id")
        reference_id = proposal.get("reference_experiment_id")
        if (candidate_id != fact.experiment_id or not isinstance(reference_id, str)
                or candidate_id == reference_id):
            return "reflection_identity_mismatch", False
        by_id = {item.get("experiment_id"): item for item in observations if isinstance(item, dict)}
        if set(by_id) != {candidate_id, reference_id}:
            return "reflection_identity_mismatch", False
        candidate = by_id[candidate_id]
        if (fact.expected_value is not None
                and (not isinstance(candidate.get("expected_value"), (int, float))
                     or isinstance(candidate.get("expected_value"), bool)
                     or not math.isclose(candidate["expected_value"], fact.expected_value,
                                         rel_tol=1e-12, abs_tol=1e-12))):
            return "reflection_result_mismatch", False
        authority = next((item for item in evidence.authoritative_reflections
                          if item.document_id == doc.record.document_id
                          and item.reflection_id == source_id), None)
        if authority is None or not authority.authority_verified or authority.status != "verified":
            return "authority_not_verified", True
        return "authority_verified_semantics_unproven", True
    return "source_link_missing", False


def _decide(relation: GraphRelationCandidate, source: GraphEntityCandidate,
            target: GraphEntityCandidate, evidence: ValidatedEvidenceBundle,
            facts: dict[str, ExperimentFact]) -> tuple[str | None, str]:
    refs = relation.evidence_refs
    refset = set(refs)
    kind = relation.relation_type
    problem = source if source.entity_type == "Problem" else target if target.entity_type == "Problem" else None
    if problem is not None:
        if not refset.intersection(problem.evidence_refs) or not _has_problem_basis(evidence, refs, problem.name):
            return None, "problem_evidence_missing"
    if kind == "MAY_BE_CAUSED_BY":
        if not refset.intersection(target.evidence_refs):
            return None, "cause_evidence_missing"
        return "hypothesis", "causality_unverified"
    if kind == "HAS_PROBLEM" or kind == "OBSERVED_IN":
        return "hypothesis", "problem_semantics_unverified"
    if kind == "ADDRESSES":
        strategy_id = source.anchor["strategy_id"]
        if not any(fact.strategy_id == strategy_id and fact.submission_event_id is not None
                   and CandidateEvidenceRef("interaction_event", fact.submission_event_id) in refset
                   for fact in facts.values()):
            return None, "strategy_submission_evidence_missing"
        return "hypothesis", "problem_resolution_unverified"
    if kind == "EVALUATED_IN":
        fact = _experiment(target, facts)
        if fact is None or fact.strategy_id != source.anchor["strategy_id"]:
            return None, "strategy_experiment_mismatch"
        if fact.submission_event_id is None or CandidateEvidenceRef("interaction_event", fact.submission_event_id) not in refset:
            return None, "submission_evidence_missing"
        return "observed", "submission_strategy_matched"
    if kind == "PRODUCED":
        original = _experiment(source, facts)
        result = _experiment(target, facts)
        if original is None or original != result:
            return None, "experiment_outcome_mismatch"
        if (original.status != "completed" or original.level not in {"reported_completed", "result_recomputed"}
                or original.expected_value is None or original.completion_event_id is None):
            return None, "completed_result_missing"
        if CandidateEvidenceRef("interaction_event", original.completion_event_id) not in refset:
            return None, "completion_evidence_missing"
        return "observed", original.level
    if kind == "SUPPORTS":
        fact = _experiment(source, facts)
        if fact is None or fact.status != "completed" or fact.expected_value is None:
            return None, "outcome_result_missing"
        if (fact.completion_event_id is None
                or CandidateEvidenceRef("interaction_event", fact.completion_event_id) not in refset):
            return None, "completion_evidence_missing"
        reason, linked = _matching_reflection(evidence, refs, fact)
        if reason in {"reflection_rejected", "reflection_scene_mismatch", "reflection_identity_mismatch",
                      "reflection_result_mismatch", "reflection_invalid"}:
            return None, reason
        # A verified comparison cannot prove the full, free-text experience rule.
        return "hypothesis", reason if linked else "experience_semantics_unverified"
    if kind == "APPLIES_TO":
        if evidence.source.scene_run is None or target.anchor["scene_run_id"] != evidence.source.scene_run.scene_run_id:
            return None, "scenario_identity_mismatch"
        return "hypothesis", "cross_scene_applicability_unverified"
    if kind == "DERIVED_FROM":
        fact = _experiment(target, facts)
        if fact is None or fact.status != "completed" or fact.expected_value is None:
            return None, "outcome_result_missing"
        reason, linked = _matching_reflection(evidence, refs, fact)
        if not linked:
            return None, reason
        if reason == "authority_verified_semantics_unproven":
            return "observed", "authoritative_provenance_matched"
        return "hypothesis", "authority_not_verified"
    raise GraphValidationError("unknown relation type")


def _relation_evidence_error(relation: GraphRelationCandidate,
                             source: GraphEntityCandidate,
                             target: GraphEntityCandidate,
                             evidence: ValidatedEvidenceBundle,
                             facts: dict[str, ExperimentFact]) -> str | None:
    """Check every cited source against this relation's particular endpoints.

    _decide establishes the minimum proof and status. This check prevents an
    unrelated but otherwise valid direct source from riding along with it.
    """
    kind = relation.relation_type
    allowed: set[CandidateEvidenceRef] = set()
    scene_ref = (CandidateEvidenceRef("raw_document", evidence.scene_document_id)
                 if evidence.scene is not None and evidence.scene_document_id is not None else None)

    if kind in {"HAS_PROBLEM", "OBSERVED_IN", "MAY_BE_CAUSED_BY", "ADDRESSES"}:
        problem = source if source.entity_type == "Problem" else target
        allowed.update(ref for ref in problem.evidence_refs
                       if _has_problem_basis(evidence, (ref,), problem.name))
        if kind == "MAY_BE_CAUSED_BY":
            allowed.update(target.evidence_refs)
        elif kind == "ADDRESSES":
            allowed.update(CandidateEvidenceRef("interaction_event", fact.submission_event_id)
                           for fact in facts.values()
                           if fact.strategy_id == source.anchor["strategy_id"]
                           and fact.submission_event_id is not None)
        elif scene_ref is not None:
            allowed.add(scene_ref)

    elif kind == "APPLIES_TO":
        if scene_ref is not None:
            allowed.add(scene_ref)
        for document in evidence.validated_documents:
            if document.direct_reference and document.record.document_type == "reflection":
                if any(authority.document_id == document.record.document_id
                       and authority.reflection_id == evidence.source.memory.source_reflection_id
                       for authority in evidence.authoritative_reflections):
                    allowed.add(CandidateEvidenceRef("raw_document", document.record.document_id))

    elif kind == "EVALUATED_IN":
        fact = _experiment(target, facts)
        if fact is not None:
            # An event from the same job can describe its participation, but
            # another job's event cannot, even when both are direct evidence.
            allowed.update(CandidateEvidenceRef("interaction_event", event.record.event_id)
                           for event in evidence.validated_events
                           if event.record.event_type in {"job_submitted", "job_started", "job_completed",
                                                          "job_failed", "job_cancelled"}
                           and event.payload.get("kind") == "experiment"
                           and event.payload.get("job_id") == fact.experiment_id)

    elif kind in {"PRODUCED", "SUPPORTS", "DERIVED_FROM"}:
        entity = source if kind in {"PRODUCED", "SUPPORTS"} else target
        fact = _experiment(entity, facts)
        if fact is not None:
            if fact.completion_event_id is not None:
                allowed.add(CandidateEvidenceRef("interaction_event", fact.completion_event_id))
            if fact.allocation_document_id is not None:
                allowed.add(CandidateEvidenceRef("raw_document", fact.allocation_document_id))
            if kind in {"SUPPORTS", "DERIVED_FROM"}:
                for ref in relation.evidence_refs:
                    if ref.source_type == "raw_document":
                        reason, linked = _matching_reflection(evidence, (ref,), fact)
                        if linked and reason in {"authority_not_verified",
                                                 "authority_verified_semantics_unproven"}:
                            allowed.add(ref)

    return ("irrelevant_relation_evidence"
            if any(ref not in allowed for ref in relation.evidence_refs) else None)


class GraphValidator:
    """Validate an in-memory snapshot without models, files, or database access."""

    def validate(self, evidence: ValidatedEvidenceBundle,
                 extraction: GraphExtractionResult) -> GraphValidationResult:
        if not isinstance(evidence, ValidatedEvidenceBundle) or not isinstance(extraction, GraphExtractionResult):
            raise GraphValidationError("validated evidence and extraction are required")
        memory, version = evidence.source.memory, evidence.source.memory_version
        if (extraction.memory_id != memory.memory_id
                or extraction.memory_version != version.version
                or version.memory_id != memory.memory_id
                or extraction.evidence_fingerprint != evidence.fingerprint):
            raise GraphValidationError("memory identity, version, or evidence fingerprint differs")
        direct = _allowed_refs(evidence)
        entities = _snapshot_entities(evidence, extraction, direct)
        by_id = {item.local_id: item for item in entities}
        facts = {item.experiment_id: item for item in evidence.experiment_facts}
        if not isinstance(extraction.relations, tuple):
            raise GraphValidationError("relations must be a tuple")
        accepted, rejected = [], []
        seen = set()
        for relation in extraction.relations:
            if not isinstance(relation, GraphRelationCandidate):
                raise GraphValidationError("invalid relation candidate")
            if (not isinstance(relation.source_local_id, str)
                    or not isinstance(relation.target_local_id, str)
                    or not isinstance(relation.relation_type, str)
                    or not isinstance(relation.rationale, str)
                    or not relation.rationale.strip()):
                rejected.append(RejectedRelation(
                    relation.source_local_id if isinstance(relation.source_local_id, str) else "",
                    relation.target_local_id if isinstance(relation.target_local_id, str) else "",
                    relation.relation_type if isinstance(relation.relation_type, str) else "",
                    "invalid_relation_fields"))
                continue
            key = (relation.source_local_id, relation.target_local_id, relation.relation_type)
            if key in seen:
                reason = "duplicate_relation"
            else:
                seen.add(key)
                source, target = by_id.get(relation.source_local_id), by_id.get(relation.target_local_id)
                if source is None or target is None:
                    reason = "undefined_endpoint"
                elif relation.relation_type not in _ENDPOINTS or (source.entity_type, target.entity_type) != _ENDPOINTS[relation.relation_type]:
                    reason = "invalid_relation_direction"
                elif error := _reference_error(relation.evidence_refs, direct, required=True):
                    reason = error
                else:
                    status, code = _decide(relation, source, target, evidence, facts)
                    if status is not None:
                        if error := _relation_evidence_error(relation, source, target, evidence, facts):
                            reason = error
                        else:
                            accepted.append(ValidatedRelation(*key, status, tuple(relation.evidence_refs), (code,)))
                            continue
                    else:
                        reason = code
            rejected.append(RejectedRelation(*key, reason))
        return GraphValidationResult(memory.memory_id, version.version, evidence.fingerprint,
                                     entities, tuple(accepted), tuple(rejected))
