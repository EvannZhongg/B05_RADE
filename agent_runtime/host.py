"""Application runtime used by the Bridge."""

from dataclasses import replace
from pathlib import Path

from agent_core import (
    AgentEvent, ContextWindowEvent, UnitCompletedEvent,
)
from rade_tasks.knowledge import KnowledgeService

from .callbacks import RuntimeCallbacks
from .config import load_model_options
from .graph_integration import GraphIntegration
from .memory_lifecycle import MemoryLifecycle
from .memory_config import load_memory_pipeline_config
from .plane_manager import ExecutionPlaneManager
from .scene_input import DEFAULT_SCENE_MODE
from .scene_task_runner import SceneTaskOutcome, SceneTaskRunner, latest_scene_task
from .session_controller import SessionRuntimeController
from .services import RuntimeServices


class RuntimeHost:
    def __init__(
        self,
        config_directory: Path,
        *,
        callbacks: RuntimeCallbacks | None = None,
        services: RuntimeServices | None = None,
    ) -> None:
        self.config_directory = config_directory.resolve()
        self.callbacks = callbacks or RuntimeCallbacks()
        runtime_callbacks = replace(self.callbacks, on_event=self.publish_event)
        services = services or RuntimeServices(self.config_directory)
        self.settings = services.settings
        self.memory_config = load_memory_pipeline_config(self.config_directory)
        database = self.memory_config.database_path
        assert database is not None
        self.planes = ExecutionPlaneManager(
            self.config_directory, services.environment,
            runtime_callbacks,
        )
        self.sessions = SessionRuntimeController(
            self.config_directory, services.environment, runtime_callbacks,
        )
        self.graph = GraphIntegration(self.config_directory, database)
        self.memory_lifecycle = MemoryLifecycle(database, self.memory_config)
        self.recovery_warnings: tuple[str, ...] = ()
        self.scene_tasks = SceneTaskRunner(
            runtime_callbacks, KnowledgeService(database),
            self.settings.agent_path,
            post_completed=self._after_completed,
            post_terminal=self._after_failure,
            graph=self.graph if self.memory_config.enabled and self.memory_config.graph_enabled else None,
            knowledge_query_enabled=self.memory_config.enabled and self.memory_config.query_enabled,
        )

    def _after_completed(self, session, task, files, scene, output_directory, provider) -> None:
        try:
            if (self.memory_config.enabled and self.memory_config.archive_enabled
                    and self.memory_config.graph_enabled):
                self.graph.after_completed(session, task, files, scene, output_directory, provider)
        finally:
            if task.get("mode") == "rethink":
                self.memory_lifecycle.archive(session, task, files, scene, output_directory)

    def _after_failure(self, session, task, files, scene) -> None:
        self.memory_lifecycle.archive(session, task, files, scene)

    def build_scene_graph(self, scene_run_id: str, provider):
        """Run optional graph work under this caller, after the contest task is idle."""
        self._require_idle()
        if not self.memory_config.enabled or not self.memory_config.graph_enabled:
            raise RuntimeError("long-term-memory graph is disabled")
        return self.graph.build_scene_graph(scene_run_id, provider)

    def summarize_scene(self, scene_run_id: str):
        """Explicit opt-in LLM summary of an already archived scene."""
        self._require_idle()
        if (not self.memory_config.enabled or not self.memory_config.archive_enabled
                or not self.memory_config.deep_summary_enabled):
            raise RuntimeError("long-term-memory deep summary is disabled")
        if self.sessions.session is None:
            raise RuntimeError("session is not initialized")
        from rade_memory.summarizer import MemorySummarizer
        plane = self.planes.ensure(self.sessions)
        return MemorySummarizer(plane.provider).summarize(
            self.memory_lifecycle.database, scene_run_id)

    def query_graph(self, **filters):
        """Read governance-filtered graph relations in the legacy tuple shape."""
        if not self.memory_config.enabled or not self.memory_config.graph_enabled:
            raise RuntimeError("long-term-memory graph is disabled")
        return self.graph.query_graph(**filters)

    def query_governed_graph(self, **filters):
        """Return the full verified governance query result for Runtime consumers."""
        if not self.memory_config.enabled or not self.memory_config.graph_enabled:
            raise RuntimeError("long-term-memory graph is disabled")
        return self.graph.query_governed_graph(**filters)

    def _require_idle(self) -> None:
        if self.scene_tasks.turn_id is not None:
            raise RuntimeError("cannot change runtime during a scene task")

    def open_session(self, session_id: str | None = None,
                     provider: str | None = None) -> bool:
        self._require_idle()
        with self.sessions.open_session(session_id, provider) as resumed:
            self.planes.close()
        session = self.sessions.session
        if resumed and session is not None:
            task = latest_scene_task(session)
            if task is not None and task["status"] == "running":
                recovered = latest_scene_task(session, recover=True)
                assert recovered is not None
                session.record_application_event("scene_task", recovered)
        if resumed and session is not None and self.sessions.files is not None:
            self.recovery_warnings += self.memory_lifecycle.recover(session, self.sessions.files)
        if session is not None:
            self.recovery_warnings += self.memory_lifecycle.recover_other_sessions(
                self.sessions.store, session.session_id)
            self.recovery_warnings += self.memory_lifecycle.recover_generation()
        return resumed

    def drain_recovery_warnings(self) -> tuple[str, ...]:
        """Return and consume warnings from Session and Memory recovery."""
        warnings, self.recovery_warnings = self.recovery_warnings, ()
        return warnings

    def change_provider(self, provider: str) -> tuple[bool, str]:
        self._require_idle()
        if self.sessions.session is None:
            raise RuntimeError("session is not initialized")
        _, models = load_model_options(self.config_directory / "provider_config.json")
        if provider not in models:
            raise ValueError(f"provider '{provider}' is not configured")
        changed = provider != self.sessions.provider_name
        if changed:
            self.planes.close()
            self.sessions.change_provider(provider)
        return changed, models[provider]

    def refresh_runtime(self) -> tuple[str, str]:
        self._require_idle()
        try:
            plane = self.planes.ensure(self.sessions, force=True)
        except Exception:
            self.callbacks.on_phase("failed", ())
            raise
        self.callbacks.on_phase("idle", plane.runtime_warnings)
        plane.runtime_warnings = ()
        return plane.provider_name, plane.provider.model_name

    def publish_event(self, event: AgentEvent, turn_id: str) -> None:
        plane = self.planes.current
        if isinstance(event, UnitCompletedEvent):
            return
        if isinstance(event, ContextWindowEvent) and plane is not None:
            plane.context_window = event.window
        client_turn_id = self.scene_tasks.turn_id if turn_id == self.scene_tasks.task_id else None
        self.callbacks.on_event(event, client_turn_id or turn_id)

    def run_scene_task(
        self, turn_id: str, filename: object, input_directory: Path, output_directory: Path,
        *, mode: object = DEFAULT_SCENE_MODE,
    ) -> SceneTaskOutcome:
        session, files = self.sessions.session, self.sessions.files
        assert session is not None and files is not None
        self.recovery_warnings += self.memory_lifecycle.drain()
        return self.scene_tasks.run(
            turn_id, filename, input_directory, output_directory, session, files,
            lambda control: self.planes.ensure(self.sessions, cancellation=control),
            mode=mode,
        )

    def close(self) -> None:
        self.graph.close()
        self.scene_tasks.shutdown()
        try:
            self.planes.close()
        finally:
            try:
                self.memory_lifecycle.close()
            finally:
                self.sessions.close()
