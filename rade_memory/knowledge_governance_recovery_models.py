"""Read-only proposal for a future, separately authorized memory version."""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class GovernanceRecoveryPlan:
    recovery_plan_id: str
    recovery_plan_digest: str
    case_id: str
    database_instance_id: str
    original_memory_id: str
    original_memory_version: int
    source_governance_action_id: str
    proposed_content: str
    proposed_evidence_refs: tuple[tuple[str, str], ...]
    source_fingerprints: tuple[str, ...]
    proposed_change_reason: str
    expected_next_version: int
    recovery_rationale: str
    created_at: str
    write_permitted: bool = False

    def __post_init__(self) -> None:
        if (not re.fullmatch(r"recovery_[0-9a-f]{64}", self.recovery_plan_id)
                or not re.fullmatch(r"[0-9a-f]{64}", self.recovery_plan_digest)
                or self.recovery_plan_id != "recovery_" + self.recovery_plan_digest
                or not re.fullmatch(r"case_[0-9a-f]{64}", self.case_id)
                or not re.fullmatch(r"[0-9a-f]{32}", self.database_instance_id)
                or not self.original_memory_id
                or type(self.original_memory_version) is not int
                or self.original_memory_version < 1
                or self.expected_next_version <= self.original_memory_version
                or not self.source_governance_action_id.startswith("governance_action_")
                or not isinstance(self.proposed_content, str) or not self.proposed_content
                or not self.proposed_change_reason.strip()
                or not self.recovery_rationale.strip()
                or not self.created_at or self.write_permitted is not False):
            raise ValueError("invalid recovery proposal")
        if (not isinstance(self.proposed_evidence_refs, tuple)
                or not self.proposed_evidence_refs
                or any(type(item) is not tuple or len(item) != 2
                       or item[0] not in {"raw_document", "interaction_event"}
                       or not isinstance(item[1], str) or not item[1]
                       for item in self.proposed_evidence_refs)
                or not isinstance(self.source_fingerprints, tuple)
                or not self.source_fingerprints):
            raise ValueError("invalid recovery evidence")
