"""Immutable records for a graph input snapshot of the domain-memory database."""

from dataclasses import dataclass


@dataclass(frozen=True)
class MemoryRecord:
    memory_id: str
    memory_type: str
    source_scene_run_id: str | None
    source_reflection_id: str | None
    title: str
    summary: str | None
    problem: str | None
    cause: str | None
    strategy: str | None
    outcome: str | None
    experience_rule: str | None
    scenario_features_json: str
    applicable_conditions_json: str
    confidence: float | None
    status: str
    summary_method: str
    created_at: str
    updated_at: str


@dataclass(frozen=True)
class MemoryVersionRecord:
    memory_id: str
    version: int
    content_json: str
    change_reason: str | None
    evidence_json: str | None
    created_at: str


@dataclass(frozen=True)
class SceneRunRecord:
    scene_run_id: str
    session_id: str
    scene_digest: str | None
    scene_filename: str | None
    mode: str | None
    status: str | None
    baseline_experiment_id: str | None
    selected_experiment_id: str | None
    baseline_expected_value: float | None
    final_expected_value: float | None
    started_at: str | None
    finished_at: str | None
    error_json: str | None


@dataclass(frozen=True)
class RawDocumentRecord:
    document_id: str
    scene_run_id: str | None
    scene_digest: str | None
    document_type: str
    content: str
    content_hash: str
    source_path: str | None
    metadata_json: str
    created_at: str


@dataclass(frozen=True)
class InteractionEventRecord:
    event_id: str
    scene_run_id: str | None
    session_id: str
    sequence_no: int
    event_type: str
    turn_id: str | None
    tool_call_id: str | None
    payload_json: str
    timestamp_utc: str | None


@dataclass(frozen=True)
class EvidenceReference:
    raw_json: str
    source_type: str | None
    source_id: str | None
    description: str | None


@dataclass(frozen=True)
class KnowledgeEvidenceRecord:
    evidence_id: str
    subject_type: str
    subject_id: str
    source_type: str
    source_id: str
    description: str | None
    created_at: str


@dataclass(frozen=True)
class EvidenceResolution:
    reference: EvidenceReference
    raw_document: RawDocumentRecord | None
    interaction_event: InteractionEventRecord | None


@dataclass(frozen=True)
class GraphInputBundle:
    memory: MemoryRecord
    memory_version: MemoryVersionRecord
    scene_run: SceneRunRecord | None
    run_documents: tuple[RawDocumentRecord, ...]
    run_events: tuple[InteractionEventRecord, ...]
    evidence_references: tuple[EvidenceReference, ...]
    evidence_resolutions: tuple[EvidenceResolution, ...]
    evidence_links: tuple[KnowledgeEvidenceRecord, ...]
