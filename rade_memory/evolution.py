"""Versioned aggregation of independently verified local Memory observations."""

import hashlib
import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path

from .database import sqlite_file_uri, transaction
from .graph_evidence import validate_graph_evidence
from .graph_loader import _load
from .knowledge_governance_query import read_verified_governance
from .knowledge_governance_write_models import GovernanceWriteError
from .migrations import SCHEMA_VERSION, current_schema_version
from .reflection_derived import _enrich, _require_evidence
from .summarizer import _json, _now


class MemoryEvolutionError(ValueError):
    """A source is missing, unverified, or structurally incompatible."""


class MemoryEvolutionGovernanceError(MemoryEvolutionError):
    """A verified governance state forbids using a source version."""

    def __init__(self, code: str) -> None:
        self.code = code
        super().__init__(f"memory version is governed and unavailable: {code}")


@dataclass(frozen=True)
class EvolutionResult:
    status: str
    canonical_memory_id: str | None
    memory_version: int | None
    source_memory_ids: tuple[str, ...] = ()


def _trusted(db: sqlite3.Connection, database: Path, memory_id: str, governance,
             version: int | None = None):
    bundle = _load(db, memory_id, version)
    state = governance.for_target(memory_id, bundle.memory_version.version).state
    if state is not None:
        raise MemoryEvolutionGovernanceError(state)
    if bundle.memory.summary_method != "reflection_derived" or bundle.memory.status != "candidate":
        raise MemoryEvolutionError("only candidate reflection-derived memories can evolve")
    evidence = validate_graph_evidence(bundle, reflections_database=database)
    content = json.loads(bundle.memory_version.content_json)
    if not isinstance(content, dict) or content.get("algorithm_version") != 2:
        raise MemoryEvolutionError("memory content is not the verified v2 algorithm output")
    reflection_id = bundle.memory.source_reflection_id
    knowledge_id, revision = content.get("knowledge_id"), content.get("knowledge_version")
    if not isinstance(reflection_id, str) or not isinstance(knowledge_id, str) or type(revision) is not int:
        raise MemoryEvolutionError("memory identity is incomplete")
    _require_evidence(evidence, reflection_id, knowledge_id, revision)
    expected = _enrich(evidence, reflection_id, knowledge_id, revision, content)
    local_keys = (
        "source_reflection_id", "source_scene_run_id", "source_experiment_ids",
        "source_knowledge_revision_ids", "reference_experiment_id", "candidate_experiment_id",
        "reference_strategy_profile", "candidate_strategy_profile", "reference_expected_value",
        "candidate_expected_value", "observed_effect", "source_scene_digest",
        "knowledge_id", "knowledge_version", "scenario_features", "applicable_conditions",
        "strategy", "outcome", "experience_rule", "evidence", "status", "confidence",
    )
    if (any(content.get(key) != expected.get(key) for key in local_keys)
            or bundle.memory.source_scene_run_id != content["source_scene_run_id"]
            or bundle.memory.strategy != content["strategy"]
            or bundle.memory.outcome != content["outcome"]
            or bundle.memory.experience_rule != content["experience_rule"]
            or json.loads(bundle.memory.scenario_features_json) != content["scenario_features"]
            or json.loads(bundle.memory.applicable_conditions_json) != content["applicable_conditions"]
            or bundle.memory.summary != content.get("summary")):
        raise MemoryEvolutionError("memory claim differs from independently verified sources")
    revision_status = db.execute(
        "SELECT status FROM knowledge_revisions WHERE knowledge_id=? ORDER BY version DESC LIMIT 1",
        (knowledge_id,),
    ).fetchone()
    if revision_status is None:
        raise MemoryEvolutionError("knowledge revision is missing")
    return bundle, evidence, content, revision_status[0]


def _verify_merge(db: sqlite3.Connection, database: Path, bundle, content: dict,
                  governance) -> bool:
    """Verify every exact source version and link before using an aggregate."""
    source_ids = content.get("merged_source_memory_ids")
    observations = content.get("merged_observations")
    if (not isinstance(source_ids, list) or not 2 <= len(source_ids) <= 20
            or not all(isinstance(item, str) and item for item in source_ids)
            or len(set(source_ids)) != len(source_ids)
            or not isinstance(observations, list) or len(observations) != len(source_ids)):
        return False
    links = db.execute(
        "SELECT source_memory_id,source_version,relation_type,evidence_fingerprint,details_json "
        "FROM memory_evolution_links WHERE target_memory_id=? AND target_version=?",
        (bundle.memory.memory_id, bundle.memory_version.version),
    ).fetchall()
    if len(links) != len(source_ids) or {row["source_memory_id"] for row in links} != set(source_ids):
        return False
    digest = hashlib.sha256(_json(observations).encode("utf-8")).hexdigest()
    expected = {}
    for row in links:
        memory_id = row["source_memory_id"]
        if (row["relation_type"] != ("supersedes" if memory_id == bundle.memory.memory_id else "merged_into")
                or row["evidence_fingerprint"] != digest):
            return False
        source_bundle, source_evidence, source, status = _trusted(
            db, database, memory_id, governance, row["source_version"])
        if (status != "verified" or source["knowledge_id"] != content["knowledge_id"]
                or source["observed_effect"] != content["observed_effect"]):
            return False
        expected[memory_id] = (source, source_evidence.fingerprint, row)
    seen = set()
    first_digest = observations[0].get("scene_digest") if isinstance(observations[0], dict) else None
    for item in observations:
        if not isinstance(item, dict) or item.get("memory_id") not in expected or item["memory_id"] in seen:
            return False
        seen.add(item["memory_id"])
        source, fingerprint, row = expected[item["memory_id"]]
        independence = ("same_scene_repetition" if source["source_scene_digest"] == first_digest
                        else "cross_scene_observation")
        try:
            details = json.loads(row["details_json"])
        except (TypeError, ValueError):
            return False
        if (details != {"knowledge_id": content["knowledge_id"], "independence": independence}
                or item.get("reflection_id") != source["source_reflection_id"]
                or item.get("scene_run_id") != source["source_scene_run_id"]
                or item.get("scene_digest") != source["source_scene_digest"]
                or item.get("experiment_ids") != source["source_experiment_ids"]
                or item.get("reference_expected_value") != source["reference_expected_value"]
                or item.get("candidate_expected_value") != source["candidate_expected_value"]
                or item.get("observed_effect") != source["observed_effect"]
                or item.get("scenario_features") != source["scenario_features"]
                or item.get("applicable_conditions") != source["applicable_conditions"]
                or item.get("source_fingerprint") != fingerprint
                or item.get("independence") != independence):
            return False
    return content.get("summary") == (
        f"{len(observations)} separately verified local comparisons are linked; transfer remains untested."
    )


class MemoryEvolutionService:
    def __init__(self, database: Path) -> None:
        self.database = Path(database)

    def _require_schema(self) -> None:
        if current_schema_version(self.database) != SCHEMA_VERSION:
            raise MemoryEvolutionError("domain-memory schema is unavailable")

    def analyze_memory(self, memory_id: str) -> dict:
        self._require_schema()
        db = sqlite3.connect(sqlite_file_uri(self.database, mode="ro"), uri=True, timeout=2.0)
        db.row_factory = sqlite3.Row
        try:
            db.execute("BEGIN")
            governance = read_verified_governance(db)
            bundle, evidence, content, status = _trusted(db, self.database, memory_id, governance)
            if content.get("merged_source_memory_ids") and not _verify_merge(
                    db, self.database, bundle, content, governance):
                raise MemoryEvolutionError("merged memory source governance is unavailable")
            return {"memory_id": memory_id, "knowledge_id": content["knowledge_id"],
                    "observed_effect": content["observed_effect"],
                    "knowledge_status": status, "source_fingerprint": evidence.fingerprint,
                    "related": self._related(db, content, memory_id, 20, governance)}
        finally:
            db.close()

    def _related(self, db: sqlite3.Connection, content: dict, memory_id: str,
                 limit: int, governance) -> list[dict]:
        rows = db.execute(
            "SELECT memory_id FROM memories WHERE summary_method='reflection_derived' "
            "AND memory_id<>? ORDER BY created_at,memory_id LIMIT 101", (memory_id,),
        ).fetchall()
        if len(rows) > 100:
            raise MemoryEvolutionError("related memory candidate budget exceeded")
        related = []
        for row in rows:
            try:
                bundle, _, other, status = _trusted(db, self.database, row[0], governance)
                if other.get("merged_source_memory_ids") and not _verify_merge(
                        db, self.database, bundle, other, governance):
                    continue
            except (ValueError, sqlite3.Error, GovernanceWriteError):
                continue
            if other["knowledge_id"] == content["knowledge_id"]:
                relation = ("conflicts_with" if other["observed_effect"] != content["observed_effect"]
                            else "duplicate_of" if other["source_reflection_id"] == content["source_reflection_id"]
                            else "merged_into")
            elif ({other["reference_strategy_profile"]["strategy_id"],
                   other["candidate_strategy_profile"]["strategy_id"]}
                  & {content["reference_strategy_profile"]["strategy_id"],
                     content["candidate_strategy_profile"]["strategy_id"]}):
                relation = "complements"
            else:
                continue
            related.append({"memory_id": row[0], "relation_type": relation,
                            "knowledge_status": status})
            if len(related) >= limit:
                break
        return related

    def find_related_memories(self, memory_id: str, *, limit: int = 20) -> list[dict]:
        if type(limit) is not int or not 1 <= limit <= 20:
            raise ValueError("limit must be between 1 and 20")
        self._require_schema()
        db = sqlite3.connect(sqlite_file_uri(self.database, mode="ro"), uri=True, timeout=2.0)
        db.row_factory = sqlite3.Row
        try:
            db.execute("BEGIN")
            governance = read_verified_governance(db)
            bundle, _, content, _ = _trusted(db, self.database, memory_id, governance)
            if content.get("merged_source_memory_ids") and not _verify_merge(
                    db, self.database, bundle, content, governance):
                raise MemoryEvolutionError("merged memory source governance is unavailable")
            return self._related(db, content, memory_id, limit, governance)
        finally:
            db.close()

    def evolve_memory(self, memory_id: str) -> EvolutionResult:
        self._require_schema()
        with transaction(self.database) as db:
            governance = read_verified_governance(db)
            _, _, requested, latest_status = _trusted(db, self.database, memory_id, governance)
            knowledge_id = requested["knowledge_id"]
            rows = db.execute(
                "SELECT m.memory_id,m.created_at FROM memories AS m "
                "JOIN memory_versions AS v ON v.memory_id=m.memory_id "
                "WHERE m.summary_method='reflection_derived' "
                "AND v.version=(SELECT MAX(version) FROM memory_versions WHERE memory_id=m.memory_id) "
                "AND json_extract(v.content_json,'$.knowledge_id')=? "
                "ORDER BY m.created_at,m.memory_id LIMIT 101", (knowledge_id,),
            ).fetchall()
            if len(rows) > 100:
                raise MemoryEvolutionError("knowledge group budget exceeded")
            trusted = []
            for row in rows:
                try:
                    bundle, evidence, content, status = _trusted(db, self.database, row["memory_id"], governance)
                except (ValueError, sqlite3.Error, GovernanceWriteError) as error:
                    if isinstance(error, MemoryEvolutionGovernanceError):
                        raise
                    raise MemoryEvolutionError("knowledge group contains an unverifiable memory") from error
                trusted.append((row, bundle, evidence, content, status))
            if latest_status != "verified" or any(item[4] != "verified" for item in trusted):
                return EvolutionResult("conflict", None, None, tuple(row[0] for row in rows))
            matching = [item for item in trusted if item[3]["observed_effect"] == requested["observed_effect"]]
            for _, bundle, _, content, _ in matching:
                if content.get("merged_source_memory_ids"):
                    if not _verify_merge(db, self.database, bundle, content, governance):
                        raise MemoryEvolutionError("merged memory source governance is unavailable")
            if len(matching) > 20:
                raise MemoryEvolutionError("independent observation budget exceeded")
            if len(matching) < 2:
                return EvolutionResult("single_source", memory_id,
                                       _load(db, memory_id, None).memory_version.version, (memory_id,))
            identities = [(item[3]["source_reflection_id"],
                           tuple(sorted(item[3]["source_experiment_ids"]))) for item in matching]
            if len(set(identities)) != len(identities):
                raise MemoryEvolutionError("knowledge group repeats the same execution evidence")
            matching.sort(key=lambda item: (item[0]["created_at"], item[0]["memory_id"]))
            canonical = matching[0]
            canonical_id = canonical[0]["memory_id"]
            source_ids = tuple(sorted(item[0]["memory_id"] for item in matching))
            previous = canonical[3]
            if tuple(previous.get("merged_source_memory_ids", ())) == source_ids:
                return EvolutionResult("unchanged", canonical_id, canonical[1].memory_version.version,
                                       source_ids)
            observations = []
            first_digest = canonical[3]["source_scene_digest"]
            for _, bundle, evidence, content, _ in matching:
                observations.append({
                    "memory_id": bundle.memory.memory_id,
                    "reflection_id": content["source_reflection_id"],
                    "scene_run_id": content["source_scene_run_id"],
                    "scene_digest": content["source_scene_digest"],
                    "experiment_ids": content["source_experiment_ids"],
                    "reference_expected_value": content["reference_expected_value"],
                    "candidate_expected_value": content["candidate_expected_value"],
                    "observed_effect": content["observed_effect"],
                    "scenario_features": content["scenario_features"],
                    "applicable_conditions": content["applicable_conditions"],
                    "independence": ("same_scene_repetition" if content["source_scene_digest"] == first_digest
                                     else "cross_scene_observation"),
                    "source_fingerprint": evidence.fingerprint,
                })
            new_version = canonical[1].memory_version.version + 1
            updated = dict(previous)
            updated["merged_source_memory_ids"] = source_ids
            updated["merged_observations"] = observations
            updated["summary"] = (f"{len(observations)} separately verified local comparisons "
                                  "are linked; transfer remains untested.")
            current_row = db.execute("SELECT * FROM memories WHERE memory_id=?", (canonical_id,)).fetchone()
            db.execute("INSERT OR IGNORE INTO memory_version_snapshots VALUES (?,?,?)",
                       (canonical_id, new_version - 1, _json(dict(current_row))))
            db.execute("UPDATE memories SET summary=?,updated_at=? WHERE memory_id=?",
                       (updated["summary"], _now(), canonical_id))
            db.execute("INSERT INTO memory_versions VALUES (?,?,?,?,?,?)",
                       (canonical_id, new_version, _json(updated), "Independent evidence aggregation",
                        canonical[1].memory_version.evidence_json, _now()))
            fingerprint = hashlib.sha256(_json(observations).encode("utf-8")).hexdigest()
            independence_by_id = {item["memory_id"]: item["independence"] for item in observations}
            for item in matching:
                source_id = item[0]["memory_id"]
                source_version = item[1].memory_version.version
                relation = "supersedes" if source_id == canonical_id else "merged_into"
                db.execute("INSERT INTO memory_evolution_links VALUES (?,?,?,?,?,?,?,?)",
                           (source_id, source_version, canonical_id, new_version, relation,
                            fingerprint, _json({"knowledge_id": knowledge_id,
                                                "independence": independence_by_id[source_id]}),
                            _now()))
            validate_graph_evidence(_load(db, canonical_id, new_version), reflections_database=self.database)
            return EvolutionResult("merged", canonical_id, new_version, source_ids)
