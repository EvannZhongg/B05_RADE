"""Recoverable, bounded scheduling for evidence-derived Memory.

The queue is a work ledger, never an authority source. The existing
ReflectionDerivedSummarizer performs every evidence and identity check.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from time import monotonic

from .database import transaction
from .evolution import MemoryEvolutionError, MemoryEvolutionGovernanceError, MemoryEvolutionService
from .knowledge_governance_query import read_verified_governance
from .knowledge_governance_write_models import GovernanceWriteError
from .migrations import SCHEMA_VERSION, current_schema_version
from .reflection_derived import ALGORITHM_VERSION, GovernanceSummaryError, ReflectionDerivedSummarizer
from .summarizer import SummaryError


MAX_ATTEMPTS = 3
LEASE_SECONDS = 120


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _governance_code(error: BaseException) -> str | None:
    """Use only trusted exception types and explicit causes, never message text."""
    seen = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        if isinstance(error, (GovernanceWriteError, GovernanceSummaryError,
                              MemoryEvolutionGovernanceError)):
            return error.code
        error = error.__cause__
    return None


@dataclass(frozen=True)
class GenerationOutcome:
    reflection_id: str
    status: str
    memory_ids: tuple[str, ...] = ()
    error_code: str | None = None


@dataclass(frozen=True)
class GenerationRecovery:
    scanned: int
    processed: int
    completed: int
    failed: int
    remaining: int
    budget_reached: bool
    blocked_reason: str | None = None


class MemoryGenerationService:
    """Discover archived verified reflections and process each at most three times."""

    def __init__(self, database: Path, *, evolve: bool = True) -> None:
        self.database = Path(database)
        self.evolve = evolve

    def _require_schema(self) -> None:
        if current_schema_version(self.database) != SCHEMA_VERSION:
            raise RuntimeError("domain-memory schema is unavailable")

    def discover(self, scene_run_id: str | None = None, *, deadline: float | None = None) -> int:
        """Idempotently materialize jobs after archival or on Runtime restart."""
        self._require_schema()
        inserted = 0
        last_document_id = None
        while True:
            if deadline is not None and monotonic() >= deadline:
                break
            with transaction(self.database) as db:
                read_verified_governance(db)
                rows = db.execute(
                    "SELECT d.document_id,d.scene_run_id,d.content FROM raw_documents AS d "
                    "JOIN scene_runs AS s ON s.scene_run_id=d.scene_run_id "
                    "WHERE d.document_type='reflection' AND s.status='completed' "
                    "AND (? IS NULL OR d.scene_run_id=?) "
                    "AND (? IS NULL OR d.document_id>?) "
                    "ORDER BY d.document_id LIMIT 500",
                    (scene_run_id, scene_run_id, last_document_id, last_document_id),
                ).fetchall()
                if not rows:
                    break
                last_document_id = rows[-1]["document_id"]
                for row in rows:
                    inserted += self._discover_row(db, row)
        return inserted

    def _discover_row(self, db: sqlite3.Connection, row: sqlite3.Row) -> int:
        try:
            item = json.loads(row["content"])
        except (TypeError, ValueError):
            return 0
        if not isinstance(item, dict) or item.get("status") != "verified":
            return 0
        reflection_id = item.get("reflection_id")
        knowledge_id = item.get("knowledge_id")
        version = item.get("knowledge_version")
        if (not isinstance(reflection_id, str) or not reflection_id
                or not isinstance(knowledge_id, str) or not knowledge_id
                or type(version) is not int or version < 1):
            return 0
        revision = db.execute(
            "SELECT status FROM knowledge_revisions WHERE knowledge_id=? AND version=?",
            (knowledge_id, version),
        ).fetchone()
        if revision is None or revision[0] != "verified":
            return 0
        before = db.total_changes
        existing = db.execute(
            "SELECT scene_run_id,knowledge_id,knowledge_version,algorithm_version "
            "FROM memory_generation_jobs WHERE reflection_id=?", (reflection_id,)
        ).fetchone()
        if existing is not None and tuple(existing) != (
            row["scene_run_id"], knowledge_id, version, ALGORITHM_VERSION
        ):
            raise RuntimeError("memory generation job identity conflict")
        db.execute(
            "INSERT OR IGNORE INTO memory_generation_jobs "
            "(reflection_id,scene_run_id,knowledge_id,knowledge_version,algorithm_version,"
            "status,attempts,last_error_code,updated_at) "
            "VALUES (?,?,?,?,?,'pending',0,NULL,?)",
            (reflection_id, row["scene_run_id"], knowledge_id, version,
             ALGORITHM_VERSION, _now()),
        )
        return db.total_changes - before

    def _claim(self, reflection_id: str) -> bool:
        stale = (datetime.now(timezone.utc) - timedelta(seconds=LEASE_SECONDS)).isoformat()
        with transaction(self.database) as db:
            read_verified_governance(db)
            row = db.execute(
                "SELECT status,attempts,updated_at FROM memory_generation_jobs WHERE reflection_id=?",
                (reflection_id,),
            ).fetchone()
            if row is None or row["attempts"] >= MAX_ATTEMPTS:
                return False
            if row["status"] not in {"pending", "retryable_failed"} and not (
                row["status"] == "running" and row["updated_at"] < stale
            ):
                return False
            db.execute(
                "UPDATE memory_generation_jobs SET status='running',attempts=attempts+1,"
                "last_error_code=NULL,updated_at=? WHERE reflection_id=?",
                (_now(), reflection_id),
            )
            return True

    def process(self, scene_run_id: str | None = None, *, limit: int = 20,
                time_budget_seconds: float | None = None) -> tuple[GenerationOutcome, ...]:
        if type(limit) is not int or not 1 <= limit <= 100:
            raise ValueError("limit must be between 1 and 100")
        if time_budget_seconds is not None and (isinstance(time_budget_seconds, bool)
                or not isinstance(time_budget_seconds, (int, float))
                or not 0 < time_budget_seconds <= 120):
            raise ValueError("time budget must be between 0 and 120 seconds")
        deadline = monotonic() + time_budget_seconds if time_budget_seconds is not None else None
        try:
            self.discover(scene_run_id, deadline=deadline)
        except GovernanceWriteError as error:
            return self._block_available(scene_run_id, limit, error.code)
        stale = (datetime.now(timezone.utc) - timedelta(seconds=LEASE_SECONDS)).isoformat()
        with transaction(self.database) as db:
            db.execute(
                "UPDATE memory_generation_jobs SET status='permanently_failed',"
                "last_error_code='lease_expired_after_max_attempts',updated_at=? "
                "WHERE status='running' AND updated_at<? AND attempts>=?",
                (_now(), stale, MAX_ATTEMPTS),
            )
            rows = db.execute(
                "SELECT reflection_id FROM memory_generation_jobs WHERE "
                "(? IS NULL OR scene_run_id=?) AND attempts<? AND "
                "(status IN ('pending','retryable_failed') OR (status='running' AND updated_at<?)) "
                "ORDER BY updated_at,reflection_id LIMIT ?",
                (scene_run_id, scene_run_id, MAX_ATTEMPTS, stale, limit),
            ).fetchall()
        return self._process_ids(tuple(row["reflection_id"] for row in rows), deadline=deadline)

    def recover_pending(self, *, limit: int = 500,
                        time_budget_seconds: float | None = None) -> GenerationRecovery:
        """Process one fixed startup cohort, so a retryable job runs at most once."""
        if type(limit) is not int or not 1 <= limit <= 500:
            raise ValueError("recovery limit must be between 1 and 500")
        if time_budget_seconds is not None and (isinstance(time_budget_seconds, bool)
                or not isinstance(time_budget_seconds, (int, float))
                or not 0 < time_budget_seconds <= 120):
            raise ValueError("time budget must be between 0 and 120 seconds")
        deadline = monotonic() + time_budget_seconds if time_budget_seconds is not None else None
        discovery_error = None
        try:
            self.discover(deadline=deadline)
        except GovernanceWriteError as error:
            discovery_error = error.code
        stale = (datetime.now(timezone.utc) - timedelta(seconds=LEASE_SECONDS)).isoformat()
        with transaction(self.database) as db:
            db.execute(
                "UPDATE memory_generation_jobs SET status='permanently_failed',"
                "last_error_code='lease_expired_after_max_attempts',updated_at=? "
                "WHERE status='running' AND updated_at<? AND attempts>=?",
                (_now(), stale, MAX_ATTEMPTS),
            )
            rows = db.execute(
                "SELECT reflection_id FROM memory_generation_jobs WHERE attempts<? AND "
                "(status IN ('pending','retryable_failed') OR (status='running' AND updated_at<?)) "
                "ORDER BY updated_at,reflection_id LIMIT ?",
                (MAX_ATTEMPTS, stale, limit + 1),
            ).fetchall()
        cohort = tuple(row["reflection_id"] for row in rows[:limit])
        outcomes = (self._block_governance(cohort, discovery_error) if discovery_error is not None
                    else self._process_ids(cohort, deadline=deadline))
        with transaction(self.database) as db:
            remaining = db.execute(
                "SELECT COUNT(*) FROM memory_generation_jobs WHERE "
                "status IN ('pending','retryable_failed','running')",
            ).fetchone()[0]
        blocked_reason = discovery_error or next(
            (item.error_code for item in outcomes if item.status == "blocked_governance"), None)
        return GenerationRecovery(len(cohort), len(outcomes),
                                  sum(item.status == "completed" for item in outcomes),
                                  sum(item.status != "completed" for item in outcomes),
                                  remaining, len(rows) > limit or (deadline is not None and monotonic() >= deadline),
                                  blocked_reason)

    def _block_available(self, scene_run_id: str | None, limit: int,
                         code: str) -> tuple[GenerationOutcome, ...]:
        stale = (datetime.now(timezone.utc) - timedelta(seconds=LEASE_SECONDS)).isoformat()
        with transaction(self.database) as db:
            rows = db.execute(
                "SELECT reflection_id FROM memory_generation_jobs WHERE "
                "(? IS NULL OR scene_run_id=?) AND attempts<? AND "
                "(status IN ('pending','retryable_failed') OR (status='running' AND updated_at<?)) "
                "ORDER BY updated_at,reflection_id LIMIT ?",
                (scene_run_id, scene_run_id, MAX_ATTEMPTS, stale, limit),
            ).fetchall()
        return self._block_governance(tuple(row["reflection_id"] for row in rows), code)

    def _block_governance(self, reflection_ids: tuple[str, ...],
                          code: str) -> tuple[GenerationOutcome, ...]:
        outcomes = []
        stale = (datetime.now(timezone.utc) - timedelta(seconds=LEASE_SECONDS)).isoformat()
        with transaction(self.database) as db:
            for reflection_id in reflection_ids:
                changed = db.execute(
                    "UPDATE memory_generation_jobs SET status='blocked_governance',"
                    "last_error_code=?,updated_at=? WHERE reflection_id=? AND attempts<? AND "
                    "(status IN ('pending','retryable_failed') OR (status='running' AND updated_at<?))",
                    (code, _now(), reflection_id, MAX_ATTEMPTS, stale),
                ).rowcount
                if changed:
                    outcomes.append(GenerationOutcome(reflection_id, "blocked_governance", error_code=code))
        return tuple(outcomes)

    def _process_ids(self, reflection_ids: tuple[str, ...], *,
                     deadline: float | None = None) -> tuple[GenerationOutcome, ...]:
        outcomes = []
        for reflection_id in reflection_ids:
            if deadline is not None and monotonic() >= deadline:
                break
            try:
                claimed = self._claim(reflection_id)
            except GovernanceWriteError as error:
                outcomes.extend(self._block_governance((reflection_id,), error.code))
                continue
            if not claimed:
                continue
            try:
                result = ReflectionDerivedSummarizer().summarize(
                    self.database, reflection_id)
                # Evolution may be blocked by another governed source. The new
                # candidate remains valid and can be evolved on a later run.
                evolution_error = None
                evolution_governance_code = None
                for memory_id in result.memory_ids if self.evolve else ():
                    try:
                        MemoryEvolutionService(self.database).evolve_memory(memory_id)
                    except (MemoryEvolutionError, GovernanceWriteError, sqlite3.Error, ValueError) as error:
                        governance_code = _governance_code(error)
                        if governance_code is not None:
                            evolution_governance_code = governance_code
                        elif evolution_governance_code is None:
                            evolution_error = "evolution_" + type(error).__name__
            except Exception as error:
                governance_code = _governance_code(error)
                code = governance_code or type(error).__name__
                transient_sqlite = (isinstance(error, sqlite3.OperationalError)
                                    and any(token in str(error).lower() for token in ("locked", "busy")))
                retryable = isinstance(error, SummaryError) or transient_sqlite
                with transaction(self.database) as db:
                    row = db.execute("SELECT attempts FROM memory_generation_jobs WHERE reflection_id=?",
                                     (reflection_id,)).fetchone()
                    status = ("blocked_governance" if governance_code is not None else
                              "permanently_failed" if row[0] >= MAX_ATTEMPTS or not retryable
                              else "retryable_failed")
                    db.execute("UPDATE memory_generation_jobs SET status=?,last_error_code=?,updated_at=? "
                               "WHERE reflection_id=?", (status, code, _now(), reflection_id))
                outcomes.append(GenerationOutcome(reflection_id, status, error_code=code))
            else:
                with transaction(self.database) as db:
                    attempts = db.execute(
                        "SELECT attempts FROM memory_generation_jobs WHERE reflection_id=?",
                        (reflection_id,),
                    ).fetchone()[0]
                    status = ("blocked_governance" if evolution_governance_code is not None else
                              "permanently_failed" if evolution_error and attempts >= MAX_ATTEMPTS else
                              "retryable_failed" if evolution_error else "completed")
                    error_code = evolution_governance_code or evolution_error
                    db.execute("UPDATE memory_generation_jobs SET status=?,"
                               "last_error_code=?,updated_at=? WHERE reflection_id=?",
                               (status, error_code, _now(), reflection_id))
                outcomes.append(GenerationOutcome(reflection_id, status, tuple(result.memory_ids),
                                                  error_code))
        return tuple(outcomes)
