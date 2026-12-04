"""Immutable, non-persistent outcomes of deterministic graph validation."""

from dataclasses import dataclass

from .graph_candidate_models import CandidateEvidenceRef, GraphEntityCandidate


@dataclass(frozen=True)
class ValidatedRelation:
    source_local_id: str
    target_local_id: str
    relation_type: str
    status: str
    evidence_refs: tuple[CandidateEvidenceRef, ...]
    reason_codes: tuple[str, ...]


@dataclass(frozen=True)
class RejectedRelation:
    source_local_id: str
    target_local_id: str
    relation_type: str
    reason_code: str


@dataclass(frozen=True)
class GraphValidationResult:
    memory_id: str
    memory_version: int
    evidence_fingerprint: str
    entities: tuple[GraphEntityCandidate, ...]
    accepted_relations: tuple[ValidatedRelation, ...]
    rejected_relations: tuple[RejectedRelation, ...]
