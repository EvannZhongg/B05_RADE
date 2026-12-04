"""Post-terminal archival and deterministic Memory recovery for Runtime."""

from __future__ import annotations

import json
import sqlite3
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import closing
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from time import monotonic

from agent_core import Session, Workspace
from agent_core.session_store import JsonlSessionStore, SessionInUseError
from rade_memory import GovernanceWriteService, GraphService
from rade_memory.memory_generation import GenerationRecovery, MemoryGenerationService
from rade_memory.failure_experience import FailureExperienceService
from rade_tasks.scene import SceneState

from .scene_input import SceneInput
from .memory_config import MemoryPipelineConfig


@dataclass(frozen=True)
class RecoveryCounts:
    scope: str
    discovered: int
    processed: int
    archived: int
    skipped: int
    failed: int
    remaining: int


class MemoryLifecycle:
    def __init__(self, database: Path, config: MemoryPipelineConfig | None = None) -> None:
        self.database = Path(database)
        self.config = config or MemoryPipelineConfig()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="RADE-memory-generation")
        self._pending: list[Future] = []
        self.recovery_reports: list[RecoveryCounts] = []
        self.generation_recovery: GenerationRecovery | None = None

    def drain(self) -> tuple[str, ...]:
        """Wait for this Host's earlier generation work before a later scene queries it."""
        warnings = []
        pending, self._pending = self._pending, []
        for future in pending:
            try:
                future.result()
            except Exception as error:
                warnings.append("memory_generation:" + type(error).__name__)
        return tuple(warnings)

    def close(self) -> None:
        self.drain()
        self._executor.shutdown(wait=True)

    @staticmethod
    def _scene(task: dict[str, object], files: Workspace) -> SceneInput | None:
        source_path = task.get("source_path")
        filename = task.get("filename")
        digest = task.get("scene_digest")
        if not all(isinstance(value, str) and value for value in (source_path, filename, digest)):
            return None
        if not source_path.startswith("scenes/") or not source_path.endswith("/" + filename):
            return None
        path = files.resolve_path(source_path)
        data = path.read_bytes()
        if sha256(data).hexdigest() != digest:
            raise ValueError("archived scene input digest differs from the terminal journal")
        state = SceneState(data.decode("utf-8"))
        text = json.dumps({"filename": filename, "source_path": source_path, **state.summary()},
                          ensure_ascii=False, indent=2)
        return SceneInput(text, state, digest, filename, source_path)

    def archive(self, session: Session, task: dict[str, object], files: Workspace,
                scene: SceneInput | None = None, output_directory: Path | None = None,
                *, schedule_generation: bool = True) -> None:
        """Keep archive errors separate from the already committed contest result."""
        if not self.config.enabled or not self.config.archive_enabled:
            return
        service = GraphService(self.database)
        service.initialize()
        GovernanceWriteService(self.database).initialize()
        if scene is None:
            scene = self._scene(task, files)
        if task.get("status") == "completed" and scene is None:
            raise ValueError("completed scene cannot be archived without its original input")
        if task.get("status") == "completed" and output_directory is None:
            output = task.get("output_path")
            if not isinstance(output, str):
                raise ValueError("completed scene output is unavailable")
            output_directory = Path(output).parent.parent
        service.archive_scene_task(session, task, events=tuple(session.journal), files=files,
                                   scene=scene, output_directory=output_directory)
        if (self.config.failure_experience_enabled
                and task.get("status") in {"failed", "timed_out", "cancelled", "interrupted"}):
            FailureExperienceService(self.database).record(str(task["task_id"]))
        if (self.config.quick_summary_enabled and task.get("status") == "completed"
                and task.get("mode") == "rethink"):
            generator = MemoryGenerationService(self.database, evolve=self.config.evolution_enabled)
            generator.discover(str(task["task_id"]),
                               deadline=monotonic() + self.config.generation_time_budget_seconds)
            if schedule_generation:
                self._pending.append(self._executor.submit(
                    generator.process, str(task["task_id"]), limit=self.config.generation_limit,
                    time_budget_seconds=self.config.generation_time_budget_seconds))
        if self.config.failure_experience_enabled and task.get("status") == "completed":
            FailureExperienceService(self.database).record_events(str(task["task_id"]))

    def recover(self, session: Session, files: Workspace) -> tuple[str, ...]:
        """Replay terminal journal entries; the collector and queue are idempotent."""
        if not self.config.enabled or not self.config.archive_enabled:
            return ()
        terminal = {}
        for event in session.journal:
            if event.event_type != "application_scene_task":
                continue
            item = event.payload
            if item.get("status") in {"completed", "failed", "timed_out", "cancelled", "interrupted"}:
                terminal[item["task_id"]] = dict(item)
        errors = []
        archived = self._archived_statuses()
        processed = archived_count = skipped = 0
        for task in terminal.values():
            if archived.get(task["task_id"]) == task["status"]:
                if self.config.failure_experience_enabled and task["status"] in {
                    "failed", "timed_out", "cancelled", "interrupted"
                }:
                    try:
                        FailureExperienceService(self.database).record(str(task["task_id"]))
                    except Exception as error:
                        errors.append(f"{task['task_id']}:failure_experience:{type(error).__name__}")
                if self.config.failure_experience_enabled and task["status"] == "completed":
                    try:
                        FailureExperienceService(self.database).record_events(str(task["task_id"]))
                    except Exception as error:
                        errors.append(f"{task['task_id']}:failure_events:{type(error).__name__}")
                skipped += 1
                continue
            processed += 1
            try:
                self.archive(session, task, files, schedule_generation=False)
                archived_count += 1
            except Exception as error:
                errors.append(f"{task['task_id']}:{type(error).__name__}")
        errors.extend(self.drain())
        self.recovery_reports.append(RecoveryCounts(
            session.session_id, len(terminal), processed, archived_count,
            skipped, len(errors), len(errors)))
        return tuple(errors)

    def _archived_statuses(self) -> dict[str, str]:
        if not self.database.is_file():
            return {}
        try:
            with closing(sqlite3.connect(f"{self.database.resolve().as_uri()}?mode=ro", uri=True,
                                         timeout=0.1)) as db:
                return dict(db.execute("SELECT scene_run_id,status FROM scene_runs"))
        except sqlite3.OperationalError:
            # A fresh database has no scene_runs table yet. Archival creates it.
            return {}

    def recover_generation(self) -> tuple[str, ...]:
        """Spend one bounded queue budget after all Journal replay has finished."""
        if (not self.config.enabled or not self.config.archive_enabled
                or not self.config.quick_summary_enabled):
            return ()
        if not self.database.is_file():
            return ()
        try:
            result = MemoryGenerationService(self.database, evolve=self.config.evolution_enabled).recover_pending(
                limit=self.config.recovery_limit,
                time_budget_seconds=self.config.recovery_time_budget_seconds)
        except Exception as error:
            return (f"memory_generation:{type(error).__name__}",)
        self.generation_recovery = result
        warnings = []
        if result.blocked_reason is not None:
            warnings.append(f"memory_generation_governance:{result.blocked_reason}")
        if result.remaining:
            warnings.append(f"memory_generation_remaining:{result.remaining}")
        if result.failed:
            warnings.append(f"memory_generation_failed:{result.failed}")
        return tuple(warnings)

    def recover_other_sessions(self, store: JsonlSessionStore, current_session_id: str) -> tuple[str, ...]:
        """Replay completed work left in inactive Journals before a new Session starts using Memory."""
        if not self.config.enabled or not self.config.archive_enabled:
            return ()
        errors = []
        archived = self._archived_statuses()
        discovered = processed = archived_count = skipped = deferred = 0
        for summary in store.list_sessions():
            session_id = summary["session_id"]
            if session_id == current_session_id:
                continue
            try:
                # Own the Journal writer while deciding whether a running task
                # was abandoned. A live process is skipped without blocking it.
                with store.open_journal(session_id) as sink:
                    session = store.load(session_id, recover=False)
                    session.attach_journal_sink(sink)
                    files_path = store.session_directory(session_id) / "files"
                    if not files_path.is_dir() or files_path.resolve() != files_path:
                        raise ValueError("old run files directory is unavailable")
                    files = Workspace(files_path)
                    from .scene_task_runner import latest_scene_task

                    latest = latest_scene_task(session)
                    recovered = latest_scene_task(session, recover=True) if latest is not None else None
                    if latest is not None and latest.get("status") == "running" and recovered is not None:
                        session.record_application_event("scene_task", recovered)
                    terminal = {}
                    for event in session.journal:
                        if event.event_type != "application_scene_task":
                            continue
                        item = event.payload
                        if item.get("status") in {"completed", "failed", "timed_out", "cancelled", "interrupted"}:
                            terminal[item["task_id"]] = dict(item)
                    for task in terminal.values():
                        discovered += 1
                        task_id = task["task_id"]
                        if archived.get(task_id) == task["status"]:
                            if self.config.failure_experience_enabled and task["status"] in {
                                "failed", "timed_out", "cancelled", "interrupted"
                            }:
                                try:
                                    FailureExperienceService(self.database).record(str(task_id))
                                except Exception as error:
                                    errors.append(f"{task_id}:failure_experience:{type(error).__name__}")
                            if self.config.failure_experience_enabled and task["status"] == "completed":
                                try:
                                    FailureExperienceService(self.database).record_events(str(task_id))
                                except Exception as error:
                                    errors.append(f"{task_id}:failure_events:{type(error).__name__}")
                            skipped += 1
                            continue
                        processed += 1
                        try:
                            self.archive(session, task, files, schedule_generation=False)
                            archived[task_id] = task["status"]
                            archived_count += 1
                        except Exception as error:
                            errors.append(f"{task_id}:{type(error).__name__}")
            except SessionInUseError:
                deferred += 1
                continue
            except Exception as error:
                errors.append(f"session_recovery:{type(error).__name__}")
        errors.extend(self.drain())
        failures = len(errors)
        if deferred:
            errors.append(f"session_recovery_deferred:{deferred}")
        self.recovery_reports.append(RecoveryCounts(
            "other_sessions", discovered, processed, archived_count,
            skipped, failures, failures + deferred))
        return tuple(errors)
