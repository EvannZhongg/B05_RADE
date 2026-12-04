"""Separate, explicitly initialized adjudication ledger in the authority SQLite file."""

ADJUDICATION_SCHEMA_VERSION = 1

STRUCTURES = frozenset({
    "knowledge_governance_adjudication_meta",
    "knowledge_governance_adjudications",
    "knowledge_governance_adjudication_events",
    "adjudications_immutable_update", "adjudications_immutable_delete",
    "adjudication_events_immutable_update", "adjudication_events_immutable_delete",
    "adjudication_meta_immutable_update", "adjudication_meta_immutable_delete",
})

SCHEMA = (
    """CREATE TABLE knowledge_governance_adjudication_meta (
        id INTEGER PRIMARY KEY CHECK(id=1),
        schema_version INTEGER NOT NULL CHECK(schema_version=1),
        database_instance_id TEXT NOT NULL CHECK(length(database_instance_id)=32)
    )""",
    """CREATE TABLE knowledge_governance_adjudications (
        adjudication_id TEXT PRIMARY KEY,
        adjudication_digest TEXT NOT NULL UNIQUE,
        database_instance_id TEXT NOT NULL,
        case_id TEXT NOT NULL,
        case_digest TEXT NOT NULL UNIQUE,
        source_governance_action_id TEXT NOT NULL,
        source_governance_event_sequences_json TEXT NOT NULL CHECK(json_valid(source_governance_event_sequences_json)),
        original_review_id TEXT NOT NULL,
        original_assessment_id TEXT NOT NULL,
        current_review_id TEXT NOT NULL,
        current_assessment_id TEXT NOT NULL,
        policy_version TEXT NOT NULL,
        target_memory_versions_json TEXT NOT NULL CHECK(json_valid(target_memory_versions_json)),
        decision TEXT NOT NULL CHECK(decision IN
          ('confirm_conflict','dismiss_conflict','insufficient_evidence','scope_separation','propose_superseding_version')),
        rationale TEXT NOT NULL,
        source_fingerprints_json TEXT NOT NULL CHECK(json_valid(source_fingerprints_json)),
        trusted_claim_ids_json TEXT NOT NULL CHECK(json_valid(trusted_claim_ids_json)),
        evidence_refs_json TEXT NOT NULL CHECK(json_valid(evidence_refs_json)),
        recovery_plan_json TEXT NOT NULL CHECK(json_valid(recovery_plan_json)),
        plan_json TEXT NOT NULL CHECK(json_valid(plan_json)),
        approval_id TEXT NOT NULL UNIQUE,
        actor_id TEXT NOT NULL,
        issuer TEXT NOT NULL,
        committed_at TEXT NOT NULL,
        event_hash TEXT NOT NULL,
        record_hash TEXT NOT NULL,
        integrity_version INTEGER NOT NULL CHECK(integrity_version=1)
    )""",
    """CREATE TABLE knowledge_governance_adjudication_events (
        event_seq INTEGER PRIMARY KEY AUTOINCREMENT,
        event_id TEXT NOT NULL UNIQUE,
        adjudication_id TEXT NOT NULL UNIQUE REFERENCES knowledge_governance_adjudications(adjudication_id),
        case_id TEXT NOT NULL,
        decision TEXT NOT NULL,
        database_instance_id TEXT NOT NULL,
        created_at TEXT NOT NULL,
        event_hash TEXT NOT NULL,
        integrity_version INTEGER NOT NULL CHECK(integrity_version=1)
    )""",
    "CREATE TRIGGER adjudications_immutable_update BEFORE UPDATE ON knowledge_governance_adjudications BEGIN SELECT RAISE(ABORT,'immutable adjudication'); END",
    "CREATE TRIGGER adjudications_immutable_delete BEFORE DELETE ON knowledge_governance_adjudications BEGIN SELECT RAISE(ABORT,'immutable adjudication'); END",
    "CREATE TRIGGER adjudication_events_immutable_update BEFORE UPDATE ON knowledge_governance_adjudication_events BEGIN SELECT RAISE(ABORT,'immutable adjudication event'); END",
    "CREATE TRIGGER adjudication_events_immutable_delete BEFORE DELETE ON knowledge_governance_adjudication_events BEGIN SELECT RAISE(ABORT,'immutable adjudication event'); END",
    "CREATE TRIGGER adjudication_meta_immutable_update BEFORE UPDATE ON knowledge_governance_adjudication_meta BEGIN SELECT RAISE(ABORT,'immutable adjudication identity'); END",
    "CREATE TRIGGER adjudication_meta_immutable_delete BEFORE DELETE ON knowledge_governance_adjudication_meta BEGIN SELECT RAISE(ABORT,'immutable adjudication identity'); END",
)
