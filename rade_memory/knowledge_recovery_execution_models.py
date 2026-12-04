"""Version-bound, immutable plans and approvals for successor knowledge."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol
import re


class RecoveryExecutionError(RuntimeError):
    def __init__(self, code: str):
        self.code = code
        super().__init__(code)


@dataclass(frozen=True)
class GovernanceRecoveryExecutionPlan:
    recovery_id: str
    plan_digest: str
    database_instance_id: str
    adjudication_id: str
    adjudication_digest: str
    case_id: str
    case_digest: str
    source_governance_action_id: str
    original_memory_id: str
    original_memory_version: int
    successor_memory_id: str
    successor_memory_version: int
    successor_scene_run_id: str
    verified_evidence_digest: str
    reason: str
    prepared_at: str
    expected_relation_types: tuple[str, ...] = ("EVALUATED_IN", "PRODUCED")

    def __post_init__(self) -> None:
        if (not re.fullmatch(r"recovery_[0-9a-f]{64}", self.recovery_id)
                or not re.fullmatch(r"[0-9a-f]{64}", self.plan_digest)
                or self.recovery_id != "recovery_" + self.plan_digest
                or not re.fullmatch(r"[0-9a-f]{32}", self.database_instance_id)
                or self.original_memory_id == self.successor_memory_id
                or type(self.original_memory_version) is not int
                or type(self.successor_memory_version) is not int
                or self.original_memory_version < 1 or self.successor_memory_version < 1
                or self.expected_relation_types != ("EVALUATED_IN", "PRODUCED")
                or not self.reason.strip()):
            raise ValueError("invalid recovery execution plan")


@dataclass(frozen=True)
class RecoveryApprovalCredential:
    issuer: str
    approval_id: str
    actor_id: str
    plan_digest: str
    database_instance_id: str
    original_memory_id: str
    original_memory_version: int
    successor_memory_id: str
    successor_memory_version: int
    scopes: tuple[str, ...]
    issued_at: int
    expires_at: int
    nonce: str
    key_id: str
    signature: str


@dataclass(frozen=True)
class VerifiedRecoveryApproval:
    issuer: str
    approval_id: str
    actor_id: str
    plan_digest: str
    database_instance_id: str
    original_memory_id: str
    original_memory_version: int
    successor_memory_id: str
    successor_memory_version: int
    scopes: tuple[str, ...]
    issued_at: int
    expires_at: int
    nonce: str
    key_id: str


class RecoveryApprovalVerifier(Protocol):
    def verify(self, credential: RecoveryApprovalCredential) -> VerifiedRecoveryApproval: ...


@dataclass(frozen=True)
class RecoveryExecutionRecord:
    recovery_id: str
    plan: GovernanceRecoveryExecutionPlan
    approval_id: str
    actor_id: str
    issuer: str
    created_at: str
    status: str
    status_seq: int
    status_reason: str | None = None
