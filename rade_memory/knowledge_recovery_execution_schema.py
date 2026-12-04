"""Explicit recovery ledger schema; existing domain and governance schemas stay unchanged."""

RECOVERY_SCHEMA_VERSION = 1

SCHEMA = (
    """CREATE TABLE knowledge_recovery_meta (
        id INTEGER PRIMARY KEY CHECK(id=1), schema_version INTEGER NOT NULL CHECK(schema_version=1),
        database_instance_id TEXT NOT NULL CHECK(length(database_instance_id)=32)
    )""",
    """CREATE TABLE knowledge_recovery_successions (
        recovery_id TEXT PRIMARY KEY, original_memory_id TEXT NOT NULL,
        original_memory_version INTEGER NOT NULL, successor_memory_id TEXT NOT NULL,
        successor_memory_version INTEGER NOT NULL, adjudication_id TEXT NOT NULL,
        plan_digest TEXT NOT NULL UNIQUE, verified_evidence_digest TEXT NOT NULL,
        approval_id TEXT NOT NULL UNIQUE, actor_id TEXT NOT NULL, issuer TEXT NOT NULL,
        plan_json TEXT NOT NULL CHECK(json_valid(plan_json)), record_hash TEXT NOT NULL,
        created_at TEXT NOT NULL,
        UNIQUE(original_memory_id,original_memory_version,successor_memory_id,successor_memory_version),
        FOREIGN KEY(original_memory_id,original_memory_version) REFERENCES memory_versions(memory_id,version),
        FOREIGN KEY(successor_memory_id,successor_memory_version) REFERENCES memory_versions(memory_id,version)
    )""",
    """CREATE TABLE knowledge_recovery_events (
        event_seq INTEGER PRIMARY KEY AUTOINCREMENT, recovery_id TEXT NOT NULL
        REFERENCES knowledge_recovery_successions(recovery_id),
        state TEXT NOT NULL CHECK(state IN ('pending_graph','failed','completed')),
        reason TEXT, created_at TEXT NOT NULL, event_hash TEXT NOT NULL
    )""",
    "CREATE TRIGGER recovery_meta_no_update BEFORE UPDATE ON knowledge_recovery_meta BEGIN SELECT RAISE(ABORT,'immutable recovery identity'); END",
    "CREATE TRIGGER recovery_meta_no_delete BEFORE DELETE ON knowledge_recovery_meta BEGIN SELECT RAISE(ABORT,'immutable recovery identity'); END",
    "CREATE TRIGGER recovery_successions_no_update BEFORE UPDATE ON knowledge_recovery_successions BEGIN SELECT RAISE(ABORT,'immutable recovery succession'); END",
    "CREATE TRIGGER recovery_successions_no_delete BEFORE DELETE ON knowledge_recovery_successions BEGIN SELECT RAISE(ABORT,'immutable recovery succession'); END",
    "CREATE TRIGGER recovery_events_no_update BEFORE UPDATE ON knowledge_recovery_events BEGIN SELECT RAISE(ABORT,'immutable recovery event'); END",
    "CREATE TRIGGER recovery_events_no_delete BEFORE DELETE ON knowledge_recovery_events BEGIN SELECT RAISE(ABORT,'immutable recovery event'); END",
)
