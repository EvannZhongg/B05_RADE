"""Explicit, evidence-bound LLM summaries for one archived RADE scene run."""

import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Callable
from uuid import uuid4
from hashlib import sha256

from jsonschema import Draft202012Validator

from .summary_schema import SUMMARY_SCHEMA
from ..experiments import measured_outcome

from .collector import TERMINAL
from .database import encode_json as _json, transaction, utc_now as _now
from .migrations import SCHEMA_VERSION, current_schema_version


METHOD = "llm_extended"
OUTPUT_VALIDATOR = Draft202012Validator(SUMMARY_SCHEMA)
EVENT_TYPES = {"job_completed", "job_failed", "job_cancelled", "job_interrupted"}


class SummaryError(ValueError):
    """The archived evidence, model response, or context budget is unsuitable."""


@dataclass(frozen=True)
class Evidence:
    source_type: str
    source_id: str
    evidence_type: str
    content: object


@dataclass(frozen=True)
class SceneEvidence:
    scene_run: dict[str, object]
    items: tuple[Evidence, ...]
    existing_memories: tuple[dict, ...] = ()


@dataclass(frozen=True)
class SummaryResult:
    status: str
    scene_run_id: str
    memory_ids: tuple[str, ...] = ()
    error: str | None = None


def load_scene_evidence(database: Path, scene_run_id: str) -> SceneEvidence:
    """Read only this run's archived evidence without creating a database."""
    if current_schema_version(database) != SCHEMA_VERSION:
        raise SummaryError("domain-memory database must be initialized")
    db = sqlite3.connect(f"{database.resolve().as_uri()}?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    try:
        row = db.execute("SELECT * FROM scene_runs WHERE scene_run_id = ?", (scene_run_id,)).fetchone()
        if row is None:
            raise SummaryError(f"unknown scene_run_id: {scene_run_id}")
        run = dict(row)
        items = []
        for document in db.execute("SELECT * FROM raw_documents WHERE scene_run_id = ? "
                                   "AND document_type IN ('scene', 'reflection', 'error', 'final_result') "
                                   "ORDER BY CASE document_type WHEN 'scene' THEN 0 WHEN 'reflection' THEN 1 ELSE 2 END, created_at, document_id",
                                   (scene_run_id,)):
            items.append(Evidence("raw_document", document["document_id"], document["document_type"],
                                  document["content"]))
        submissions = {}
        for event in db.execute("SELECT * FROM interaction_events WHERE scene_run_id = ? ORDER BY sequence_no",
                                (scene_run_id,)):
            kind = event["event_type"]
            payload = json.loads(event["payload_json"])
            if kind == "job_submitted" and payload.get("kind") == "experiment":
                submissions[payload.get("job_id")] = payload.get("details", {})
            if kind not in EVENT_TYPES or payload.get("kind") != "experiment":
                continue
            items.append(Evidence("interaction_event", event["event_id"], kind,
                                  {**payload, "configuration": submissions.get(payload.get("job_id"), {})}))
        # Always consider the selected result and baseline before other experiments.
        important = {run["selected_experiment_id"], run["baseline_experiment_id"]}
        items.sort(key=lambda item: (0 if item.evidence_type == "scene" else
                                    1 if isinstance(item.content, dict) and item.content.get("job_id") in important else
                                    2 if item.evidence_type == "reflection" else 3))
        existing = db.execute(
            """SELECT m.memory_id, m.memory_type, m.experience_rule, m.summary FROM memories m
               JOIN scene_runs r ON r.scene_run_id = m.source_scene_run_id
               WHERE r.scene_scope_json = ? AND m.source_scene_run_id <> ?
                 AND m.status IN ('candidate', 'needs_review')
               ORDER BY m.updated_at DESC LIMIT 5""", (run["scene_scope_json"], scene_run_id),
        ).fetchall()
        return SceneEvidence(run, tuple(items), tuple(dict(row) for row in existing))
    finally:
        db.close()


def validate_output(content: str, available: set[tuple[str, str]]) -> list[dict[str, object]]:
    try:
        output = json.loads(content)
        _json(output)
    except (ValueError, TypeError) as error:
        raise SummaryError("model response must be plain JSON") from error
    errors = list(OUTPUT_VALIDATOR.iter_errors(output))
    if errors:
        raise SummaryError(f"model response does not match summary schema: {errors[0].message}")
    for memory in output["memories"]:
        for field in ("title", "summary", "experience_rule"):
            if not memory[field].strip():
                raise SummaryError(f"{field} must be nonempty text")
        evidence = memory["evidence"]
        seen: set[tuple[str, str]] = set()
        for reference in evidence:
            key = (reference["source_type"], reference["source_id"])
            if key not in available:
                raise SummaryError("evidence ID does not belong to this scene run")
            if key in seen:
                raise SummaryError("duplicate evidence reference")
            seen.add(key)
    return output["memories"]


def _memory_ids(db: sqlite3.Connection, scene_run_id: str, method: str) -> tuple[str, ...]:
    rows = db.execute("SELECT memory_id FROM summary_memories WHERE scene_run_id = ? AND summary_method = ? ORDER BY memory_id",
                      (scene_run_id, method))
    return tuple(row[0] for row in rows)


def _set_status(db: sqlite3.Connection, scene_run_id: str, status: str, error: str | None, method: str) -> None:
    db.execute("UPDATE summary_runs SET status = ?, error_message = ?, updated_at = ? "
               "WHERE scene_run_id = ? AND summary_method = ?", (status, error, _now(), scene_run_id, method))


def _link_reflections(db: sqlite3.Connection, run_id: str, references: list[dict[str, object]]) -> list[dict[str, object]]:
    """Resolve all reflection dependencies from cited experiments on the server."""
    references = [dict(ref) for ref in references]
    cited = {(ref["source_type"], ref["source_id"]) for ref in references}
    experiments = set()
    for ref in references:
        if ref["source_type"] == "interaction_event":
            row = db.execute("SELECT payload_json FROM interaction_events WHERE event_id = ? AND scene_run_id = ?",
                             (ref["source_id"], run_id)).fetchone()
            if row:
                job_id = json.loads(row[0]).get("job_id")
                if isinstance(job_id, str):
                    experiments.add(job_id)
        else:
            row = db.execute("SELECT metadata_json FROM raw_documents WHERE document_id = ? AND scene_run_id = ?",
                             (ref["source_id"], run_id)).fetchone()
            if row:
                experiment_id = json.loads(row[0]).get("experiment_id")
                if isinstance(experiment_id, str):
                    experiments.add(experiment_id)
    for row in db.execute("SELECT document_id, content FROM raw_documents WHERE scene_run_id = ? AND document_type = 'reflection'", (run_id,)):
        reflection = json.loads(row["content"])
        proposal = reflection.get("proposal", {})
        key = ("raw_document", row["document_id"])
        if key not in cited and experiments.intersection({proposal.get("experiment_id"), proposal.get("reference_experiment_id")}):
            references.append({"source_type": key[0], "source_id": key[1], "description": "Reflection on cited experiment"})
    return references


def _write_memories(db: sqlite3.Connection, run_id: str, memories: list[dict[str, object]], method: str,
                    scene_evidence: SceneEvidence) -> tuple[str, ...]:
    ids = []
    for memory in memories:
        memory = {**memory, "evidence": _link_reflections(db, run_id, memory["evidence"])}
        # Attribution is copied from server measurements, never generated by a model.
        cited = {(ref["source_type"], ref["source_id"]) for ref in memory["evidence"]}
        outcomes = {}
        for item in scene_evidence.items:
            if (item.source_type, item.source_id) not in cited:
                continue
            if item.evidence_type in EVENT_TYPES and item.content.get("configuration"):
                content = item.content
                result = content.get("result_summary") or {}
                outcome = measured_outcome(content["job_id"], content["configuration"], {
                    **result, "status": result.get("status", item.evidence_type.removeprefix("job_")),
                })
                outcomes[outcome["experiment_id"]] = outcome
            elif item.evidence_type == "reflection":
                for record in json.loads(item.content).get("evidence", []):
                    if record.get("outcome"):
                        outcomes.setdefault(record["experiment_id"], record["outcome"])
        memory["measured_outcomes"] = list(outcomes.values())
        for ref in memory["evidence"]:
            table, column = ("raw_documents", "document_id") if ref["source_type"] == "raw_document" else ("interaction_events", "event_id")
            found = db.execute(f"SELECT 1 FROM {table} WHERE {column} = ? AND scene_run_id = ?",
                               (ref["source_id"], run_id)).fetchone()
            if found is None:
                raise SummaryError("evidence disappeared or changed scene ownership")
        scope = db.execute("SELECT scene_scope_json FROM scene_runs WHERE scene_run_id = ?", (run_id,)).fetchone()[0]
        rule = " ".join(memory["experience_rule"].casefold().split())
        conditions = sorted({" ".join(text.casefold().split()) for text in memory["applicable_conditions"]["conditions"]})
        memory_id = "memory_" + sha256(_json([scope, memory["memory_type"], rule, conditions]).encode()).hexdigest()
        if memory.get("revision_of"):
            memory_id = memory["revision_of"]
            target = db.execute(
                """SELECT m.memory_type, r.scene_scope_json FROM memories m
                   JOIN scene_runs r ON r.scene_run_id = m.source_scene_run_id WHERE m.memory_id = ?""", (memory_id,),
            ).fetchone()
            if target is None or target["memory_type"] != memory["memory_type"] or target["scene_scope_json"] != scope:
                raise SummaryError("revision_of must reference the same memory type and observed scene scope")
        else:
            # An explicit revision may have changed the rule since its original identity was created.
            for candidate in db.execute(
                """SELECT m.memory_id, m.experience_rule, m.applicable_conditions_json FROM memories m JOIN scene_runs r
                   ON r.scene_run_id = m.source_scene_run_id WHERE r.scene_scope_json IS ? AND m.memory_type = ?""",
                (scope, memory["memory_type"]),
            ):
                prior_conditions = sorted({" ".join(text.casefold().split()) for text in json.loads(candidate["applicable_conditions_json"])["conditions"]})
                if " ".join(candidate["experience_rule"].casefold().split()) == rule and prior_conditions == conditions:
                    memory_id = candidate["memory_id"]
                    break
        previous = db.execute("SELECT version, content_json FROM memory_versions WHERE memory_id = ? ORDER BY version DESC LIMIT 1",
                              (memory_id,)).fetchone()
        version = previous["version"] + 1 if previous else 1
        if previous:
            prior = json.loads(previous["content_json"])
            references = {(ref["source_type"], ref["source_id"]): ref for ref in prior["evidence"]}
            references.update({(ref["source_type"], ref["source_id"]): ref for ref in memory["evidence"]})
            memory["evidence"] = list(references.values())
            for outcome in prior["measured_outcomes"]:
                outcomes.setdefault(outcome["experiment_id"], outcome)
            memory["measured_outcomes"] = list(outcomes.values())
        now = _now()
        memory["source_scene_run_id"] = run_id
        ids.append(memory_id)
        db.execute("""INSERT INTO memories (
            memory_id, memory_type, source_scene_run_id, title, summary,
            problem, cause, strategy, outcome, experience_rule, scenario_features_json,
            applicable_conditions_json, confidence, status, summary_method, created_at, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(memory_id) DO UPDATE SET
            source_scene_run_id=excluded.source_scene_run_id, title=excluded.title, summary=excluded.summary,
            problem=excluded.problem, cause=excluded.cause, strategy=excluded.strategy, outcome=excluded.outcome,
            experience_rule=excluded.experience_rule, scenario_features_json=excluded.scenario_features_json,
            applicable_conditions_json=excluded.applicable_conditions_json, confidence=excluded.confidence,
            status=excluded.status, summary_method=excluded.summary_method, updated_at=excluded.updated_at""",
                   (memory_id, memory["memory_type"], run_id,
                    memory["title"], memory["summary"], memory["problem"], memory["cause"],
                    memory["strategy"], memory["outcome"], memory["experience_rule"],
                    _json(memory["scenario_features"]), _json(memory["applicable_conditions"]),
                    memory["confidence"], memory["status"], method, now, now))
        db.execute("""INSERT INTO memory_versions
            (memory_id, version, content_json, change_reason, evidence_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?)""",
                   (memory_id, version, _json(memory), "Evidence update" if previous else "Initial summary",
                    _json({"evidence": memory["evidence"]}), now))
        db.execute("INSERT OR IGNORE INTO summary_memories VALUES (?, ?, ?)", (run_id, method, memory_id))
        for ref in memory["evidence"]:
            if db.execute("SELECT 1 FROM knowledge_evidence WHERE subject_type = 'memory' AND subject_id = ? AND source_type = ? AND source_id = ?",
                          (memory_id, ref["source_type"], ref["source_id"])).fetchone():
                continue
            db.execute("""INSERT INTO knowledge_evidence
                (evidence_id, subject_type, subject_id, source_type, source_id, description, created_at)
                VALUES (?, 'memory', ?, ?, ?, ?, ?)""",
                       (uuid4().hex, memory_id, ref["source_type"], ref["source_id"], ref["description"], now))
    return tuple(ids)


def summarize_scene_run(database: Path, scene_run_id: str,
                        generate: Callable[[SceneEvidence], list[dict[str, object]]], *, method: str = METHOD) -> SummaryResult:
    """Serialize summary attempts and persist candidates with their source evidence."""
    evidence = load_scene_evidence(database, scene_run_id)
    with transaction(database) as db:
        prior = db.execute("SELECT status FROM summary_runs WHERE scene_run_id = ? AND summary_method = ?",
                           (scene_run_id, method)).fetchone()
        if prior is not None and prior["status"] == "completed":
            return SummaryResult("completed", scene_run_id, _memory_ids(db, scene_run_id, method))
        if prior is not None and prior["status"] == "processing":
            return SummaryResult("processing", scene_run_id)
        if prior is None:
            now = _now()
            db.execute("INSERT INTO summary_runs VALUES (?, ?, 'pending', NULL, ?, ?)",
                       (scene_run_id, method, now, now))
        reason = ("scene run is still running" if evidence.scene_run["status"] not in TERMINAL else
                  "no usable archived evidence" if not evidence.items else None)
        if reason is not None:
            _set_status(db, scene_run_id, "skipped", reason, method)
            return SummaryResult("skipped", scene_run_id, error=reason)
        _set_status(db, scene_run_id, "processing", None, method)
    try:
        memories = generate(evidence)
        with transaction(database) as db:
            row = db.execute("SELECT status FROM summary_runs WHERE scene_run_id = ? AND summary_method = ?",
                             (scene_run_id, method)).fetchone()
            if row is None or row["status"] != "processing":
                raise SummaryError("summary run state changed during model call")
            ids = _write_memories(db, scene_run_id, memories, method, evidence)
            _set_status(db, scene_run_id, "completed", None, method)
        return SummaryResult("completed", scene_run_id, ids)
    except BaseException as error:
        reason = str(error) or type(error).__name__
        with transaction(database) as db:
            _set_status(db, scene_run_id, "failed", reason, method)
        if not isinstance(error, Exception):
            raise
        return SummaryResult("failed", scene_run_id, error=reason)


def summarize_measured_run(database: Path, scene_run_id: str) -> SummaryResult:
    """Retain one measured outcome before any optional model extraction."""
    def generate(evidence: SceneEvidence) -> list[dict]:
        from ..scene import SceneState
        from ..knowledge import scene_scope

        scene = next((item for item in evidence.items if item.evidence_type == "scene"), None)
        experiments = [item for item in evidence.items if item.evidence_type in EVENT_TYPES
                       and isinstance(item.content, dict) and item.content.get("configuration")]
        if scene is None or not experiments:
            return []
        selected = evidence.scene_run["selected_experiment_id"]
        observed = next((item for item in experiments if item.content.get("job_id") == selected), experiments[-1])
        content = observed.content
        configuration = content["configuration"]
        result = content.get("result_summary") or {}
        status = result.get("status", observed.evidence_type.removeprefix("job_"))
        score = (result.get("metrics") or {}).get("expected_value")
        state = SceneState(scene.content)
        shape = [len(state.snapshot.P), len(state.snapshot.v)]
        outcome = measured_outcome(content["job_id"], configuration, {**result, "status": status})
        strategy = outcome["recipe"]
        arm = outcome["selected_arm"]
        ablation = outcome["ablation"]
        arm_summary = (f" Arm values {ablation['arm_expected_values']}; comparable={ablation['comparable']}; "
                       f"mechanism delta {ablation['mechanism_delta']}; versus continuation {ablation['versus_continuation_delta']}."
                       if ablation is not None else "")
        return [{
            "memory_type": "evaluation_lesson" if score is not None else "failure_lesson",
            "title": f"Measured {arm} result in experiment {strategy['strategy_id']}",
            "summary": f"Selected arm {arm}; expected value {score}; status {status}." + arm_summary +
                       f" Baseline {evidence.scene_run['baseline_expected_value']}; job elapsed {content.get('elapsed_seconds')} seconds.",
            "problem": "Select a strategy using measured scene outcomes", "cause": None,
            "strategy": _json(strategy),
            "outcome": _json({**outcome, "diagnostic": result.get("diagnostic"),
                              "analysis": result.get("analysis", {})}),
            "experience_rule": f"For shape {shape}, experiment {strategy['strategy_id']}@{strategy['version']} "
                               f"profile {strategy['config_id']} retained the {arm} result.",
            "scenario_features": scene_scope(state),
            "applicable_conditions": {"conditions": [f"Observed shape {shape}"]},
            "confidence": 0.5, "status": "candidate" if score is not None else "needs_review",
            "evidence": [{"source_type": observed.source_type, "source_id": observed.source_id,
                          "description": "Independently evaluated experiment"}],
        }]

    return summarize_scene_run(database, scene_run_id, generate, method="deterministic")
