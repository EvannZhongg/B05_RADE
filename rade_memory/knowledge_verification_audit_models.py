"""Immutable, non-authoritative history of a 5A.1 verification call."""

from dataclasses import dataclass


AUDIT_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class KnowledgeVerificationAuditRecord:
    record_id: str
    schema_version: int
    created_at_utc: str
    memory_id: str
    memory_version: int | None
    relation_id: str
    verdict: str
    reason_codes: tuple[str, ...]
    original_status: str | None
    verification_scope: str
    result_verification_level: str
    claim_semantics_verified: bool
    evidence_refs: tuple[tuple[str, str], ...]
    source_fingerprint: str | None
    record_sha256: str
