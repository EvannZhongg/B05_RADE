# Long-term memory runtime controls (7D)

The optional `long_term_memory.json` file lives in the Runtime configuration
directory. If absent, existing 7C.1.1a behavior is preserved. The file is the
only source for these switches; there are no environment or CLI overrides.

```json
{
  "enabled": true,
  "archive_enabled": true,
  "quick_summary_enabled": true,
  "failure_experience_enabled": true,
  "deep_summary_enabled": false,
  "graph_enabled": true,
  "evolution_enabled": true,
  "query_enabled": true,
  "database_path": "knowledge.sqlite3",
  "generation_limit": 20,
  "recovery_limit": 500,
  "generation_time_budget_seconds": 10,
  "recovery_time_budget_seconds": 30
}
```

The master switch gates new domain-memory work. It does not disable Session
Journal or the existing reflection/KnowledgeService checks. `archive_enabled`
gates domain evidence archival and consequently automatic quick and failure
summary work. `quick_summary_enabled` gates reflection-derived Memory generation.
`failure_experience_enabled` gates candidate failure fact creation. The graph
switch also requires the existing `graph_pipeline.json` opt-in; it cannot
enable graph processing alone. `deep_summary_enabled` permits only the explicit
`RuntimeHost.summarize_scene(scene_run_id)` call, which uses an injected Provider
and may make a model call. No automatic deep-summary call was added. Evolution
can be disabled while keeping a verified, candidate quick summary. Query
controls the new `knowledge_query` tool; the original KnowledgeService and
`knowledge_explain` remain available. `generation_limit` and `recovery_limit`
bound each processing cohort. The time budgets are checked between database
batches and jobs; one already running transaction can exceed a time budget.

`database_path` is resolved relative to the configuration directory unless
absolute. KnowledgeService, graph and memory lifecycle use that same path.
The file must be valid JSON with only the listed fields and valid types.
Restart RuntimeHost after changing this file; the switches are loaded when the
host is constructed.

Before writing the contest output, Runtime persists a completion intent in the
Session Journal. Recovery treats a task as completed only when its output file
still matches the intent's SHA-256. The normal terminal Journal event is still
the primary record. A second running checkpoint records the source scene digest
and Workspace path after input preparation. If the process dies before output,
recovery can archive the source as an interrupted run without claiming success.
The Journal, output file, and SQLite archive do not form one
atomic transaction. If the intent cannot be written, the result can still be
delivered, but a crash before the terminal event may leave an unrecoverable
memory gap. Missing or damaged files are never silently marked complete.

Failure facts only record the observed terminal status and error class. They
remain `candidate`; cause and remedy are unverified and no graph relation is
created. The explicit failure query rechecks the archived source hash, record
identity and governance state. A changed database or rejected candidate can
make an earlier candidate unavailable. This mechanism never promotes knowledge.
For completed scenes, archived `tool_failed` and `job_failed` events can also
produce separate candidate facts with the exact event ID and payload digest.
At most the first 100 such events per scene are processed in one archival call.
