"""Opt-in, post-terminal adapter between Runtime and the independent graph service."""

from __future__ import annotations

import json
import sqlite3
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from threading import Event
from time import monotonic, sleep
from typing import TYPE_CHECKING

from agent_core.llm import LLMProvider
from agent_core.session import Session
from agent_core.turn_control import AgentCancelled
from agent_core.workspace import Workspace
from .scene_input import SceneInput

if TYPE_CHECKING:
    from rade_memory import GraphPipelineResult, GraphService


@dataclass(frozen=True)
class GraphPipelineConfig:
    enabled: bool = False
    auto_archive: bool = False
    auto_build: bool = False


def load_graph_pipeline_config(directory: Path) -> GraphPipelineConfig:
    path = directory / "graph_pipeline.json"
    if not path.is_file():
        return GraphPipelineConfig()
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or set(data) - {"enabled", "auto_archive", "auto_build"}:
        raise ValueError("graph_pipeline.json has unknown configuration fields")
    values = {key: data.get(key, False) for key in ("enabled", "auto_archive", "auto_build")}
    if any(type(value) is not bool for value in values.values()):
        raise ValueError("graph_pipeline.json flags must be booleans")
    if values["auto_build"] and not values["auto_archive"]:
        raise ValueError("auto_build requires auto_archive")
    return GraphPipelineConfig(**values)


class GraphIntegration:
    """Uses a synchronous owned call; no background Session or Provider is retained."""

    def __init__(self, config_directory: Path, database: Path | None = None) -> None:
        self.config_directory = Path(config_directory)
        self.database = Path(database) if database is not None else self.config_directory / "knowledge.sqlite3"
        self.last_result: GraphPipelineResult | None = None
        self._closed = Event()

    def close(self) -> None:
        self._closed.set()

    def _check_active(self) -> None:
        if self._closed.is_set():
            raise AgentCancelled()

    def service(self) -> GraphService:
        if not load_graph_pipeline_config(self.config_directory).enabled:
            raise RuntimeError("graph pipeline is disabled")
        from rade_memory import GraphService

        return GraphService(self.database)

    def after_completed(self, session: Session, task: dict[str, object], files: Workspace,
                        scene: SceneInput, output_directory: Path,
                        provider: LLMProvider | None = None) -> None:
        if task.get("status") != "completed":
            return
        # A later task must never inherit an earlier task's successful result.
        self.last_result = None
        config = load_graph_pipeline_config(self.config_directory)
        if not config.enabled or not config.auto_archive:
            return
        self._check_active()
        service = self.service()
        service.initialize()
        # The governed read API requires the existing governance ledger schema.
        # Initialize it during the explicitly enabled write phase, never during a read.
        from rade_memory import GovernanceWriteService
        GovernanceWriteService(self.database).initialize()
        service.archive_scene_task(session, task, events=tuple(session.journal), files=files,
                                   scene=scene, output_directory=output_directory)
        if config.auto_build and task.get("mode") == "rethink":
            if provider is None:
                raise RuntimeError("graph provider is unavailable")
            self.last_result = service.build_scene_graph(str(task["task_id"]), provider,
                                                        check_cancelled=self._check_active)

    def build_scene_graph(self, scene_run_id: str, provider: LLMProvider) -> GraphPipelineResult:
        self.last_result = None
        config = load_graph_pipeline_config(self.config_directory)
        if not config.enabled:
            raise RuntimeError("graph pipeline is disabled")
        self._check_active()
        service = self.service()
        from rade_memory import GovernanceWriteService
        GovernanceWriteService(self.database).initialize()
        result = service.build_scene_graph(scene_run_id, provider,
                                          check_cancelled=self._check_active)
        self.last_result = result
        return result

    def query_graph(self, **filters):
        """Return governance-filtered graph relations in the legacy tuple shape.

        A relation with no governance flag is not thereby a proven semantic claim;
        callers must still observe its original status and status note.
        """
        if filters.pop("include_flagged", False) is not False:
            raise ValueError("Runtime graph queries cannot include flagged relations")
        result = self.service().query_governed_graph(**filters, include_flagged=False)
        return tuple(item.relation for item in result.relations)

    def query_governed_graph(self, **filters):
        """Read the verified governance snapshot without Runtime diagnostic access."""
        if filters.pop("include_flagged", False) is not False:
            raise ValueError("Runtime graph queries cannot include flagged relations")
        from rade_memory import GraphServiceError
        from rade_memory.read_budget import read_deadline, remaining

        # Retry the entire read, never just one SQL statement from a stale
        # snapshot. The caller's existing deadline takes precedence.
        budget = nullcontext() if remaining() is not None else read_deadline(monotonic() + 5)
        with budget:
            while True:
                try:
                    return self.service().query_governed_graph(**filters, include_flagged=False)
                except (sqlite3.OperationalError, GraphServiceError) as error:
                    transient = (str(error) == "graph_snapshot_changed" if isinstance(error, GraphServiceError)
                                 else "locked" in str(error).lower() or "busy" in str(error).lower())
                    if not transient:
                        raise
                    left = remaining()
                    if left is None or left <= 0.02:
                        raise
                    sleep(min(0.02, left / 2))

    def query_related_knowledge(self, scene: SceneInput, *, limit: int = 5) -> dict:
        """Rank candidates using verified source scenes, then return governed observations."""
        from .graph_knowledge import related_graph_knowledge

        self._check_active()
        return related_graph_knowledge(
            self, self.database, scene.state, scene.digest, limit=limit)
