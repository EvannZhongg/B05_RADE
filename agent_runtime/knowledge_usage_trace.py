"""Conservative, structured evidence of knowledge use in one scene task.

The trace is a journal observation, never a new source of graph authority.
It records explicit relation IDs supplied through the experiment tool; free
text containing an ID cannot establish influence or an experiment link.
"""

from __future__ import annotations

from datetime import datetime, timezone
from math import isclose, isfinite
from threading import Lock
from typing import TYPE_CHECKING

from rade_tasks.experiments import ExperimentRecord
from rade_tasks.evaluation import evaluate
from rade_tasks.results import SceneResult
from rade_tasks.scene import SceneSnapshot

if TYPE_CHECKING:
    from agent_core.session import Session


class KnowledgeUsageTrace:
    def __init__(self, session: Session, scene_run_id: str, turn_id: str,
                 scene_digest: str | None = None) -> None:
        self.session = session
        self.scene_run_id = scene_run_id
        self.turn_id = turn_id
        self.scene_digest = scene_digest
        self._sources: dict[str, dict] = {}
        self._presented: set[str] = set()
        self._invalid_relations: set[str] = set()
        self._experiments: dict[str, str] = {}
        self._completed: set[str] = set()
        self._result_states: dict[str, tuple[str, bool | None]] = {}
        self._selected: str | None = None
        self._selected_value: float | None = None
        self._memory_sources: dict[tuple[str, int], dict] = {}
        self._memory_experiments: dict[str, tuple[str, int]] = {}
        self._memory_completed: set[str] = set()
        self._memory_result_states: dict[str, tuple[str, bool | None]] = {}
        self._memory_finalized = False
        self._level = 0
        self._lock = Lock()

    def _emit(self, name: str, *, source: dict | None = None,
              experiment_id: str | None = None, strategy_id: str | None = None,
              verification_status: str = "not_applicable",
              final_selection_id: str | None = None,
              evaluation_value: float | None = None) -> None:
        payload = {
            "scene_run_id": self.scene_run_id, "turn_id": self.turn_id,
            "source_memory_id": source.get("memory_id") if source else None,
            "source_memory_version": source.get("memory_version") if source else None,
            "source_scene_run_id": source.get("source_scene_run_id") if source else None,
            "relation_id": source.get("relation_id") if source else None,
            "evidence_refs": source.get("evidence_refs") if source else None,
            "current_experiment_id": experiment_id,
            "strategy_id": strategy_id,
            "final_selection_id": final_selection_id,
            "evaluation_value": evaluation_value,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "verification_status": verification_status,
        }
        self.session.record_application_event(name, payload)

    @staticmethod
    def _valid_source(item: object) -> bool:
        if not isinstance(item, dict):
            return False
        return (all(type(item.get(key)) is str and item[key] for key in (
            "memory_id", "source_scene_run_id", "relation_id", "source_strategy_id"))
            and type(item.get("memory_version")) is int and item["memory_version"] > 0
            and item.get("relation_status") == "observed"
            and item.get("governance_disposition") == "not_flagged"
            and isinstance(item.get("evidence_refs"), list) and bool(item["evidence_refs"])
            and all(isinstance(ref, list) and len(ref) == 2
                    and ref[0] in {"raw_document", "interaction_event"}
                    and type(ref[1]) is str and bool(ref[1])
                    for ref in item["evidence_refs"]))

    def retrieved(self, result: dict, *, presented: bool) -> None:
        """Accept only the already governed and verified graph query output."""
        entries = result.get("knowledge") if isinstance(result, dict) else None
        if not isinstance(entries, list):
            return
        with self._lock:
            for item in entries:
                if not self._valid_source(item):
                    continue
                relation_id = item["relation_id"]
                if relation_id in self._invalid_relations:
                    continue
                if relation_id in self._sources and self._sources[relation_id] != item:
                    self._invalid_relations.add(relation_id)
                    self._presented.discard(relation_id)
                    continue
                if relation_id in self._sources and (not presented or relation_id in self._presented):
                    continue
                self._sources[relation_id] = item
                self._emit("graph_knowledge_retrieved", source=item,
                           verification_status="governed_query_returned")
                if presented:
                    self._presented.add(relation_id)
                    self._level = max(self._level, 1)
                    self._emit("graph_knowledge_presented", source=item,
                               verification_status="governed_query_returned")

    def present_memories(self, experiences: object) -> None:
        """Record candidates actually included in a tool result or Agent prompt."""
        if not isinstance(experiences, list):
            return
        with self._lock:
            for item in experiences:
                if not isinstance(item, dict):
                    continue
                memory_id, version = item.get("memory_id"), item.get("memory_version")
                profile = item.get("candidate_strategy_profile")
                if (not isinstance(memory_id, str) or not memory_id or type(version) is not int
                        or version < 1 or not isinstance(profile, dict)
                        or not all(isinstance(profile.get(key), str) and profile[key]
                                   for key in ("strategy_id", "config_id"))
                        or item.get("status") not in {"candidate", "validated"}
                        or item.get("transferability_verified") is not False
                        or not isinstance(item.get("evidence_refs"), list)
                        or not item["evidence_refs"]):
                    continue
                key = (memory_id, version)
                if key in self._memory_sources:
                    continue
                source = dict(item)
                source["relation_id"] = None
                self._memory_sources[key] = source
                self._emit("memory_knowledge_retrieved", source=source,
                           verification_status="governed_memory_query_returned")
                self._emit("memory_knowledge_presented", source=source,
                           verification_status="candidate_for_local_testing")

    def validate_memory(self, memory_id: str, version: int, strategy_id: str,
                        config_id: str) -> None:
        with self._lock:
            source = self._memory_sources.get((memory_id, version))
            profile = source.get("candidate_strategy_profile") if source else None
            if (not isinstance(profile, dict) or profile.get("strategy_id") != strategy_id
                    or profile.get("config_id") != config_id):
                raise ValueError("source Memory is not a presented matching strategy profile")

    def link_memory(self, memory_id: str, version: int, strategy_id: str,
                    config_id: str, record: ExperimentRecord) -> None:
        self.validate_memory(memory_id, version, strategy_id, config_id)
        if (record.task_id != self.scene_run_id or record.strategy_id != strategy_id
                or self.scene_digest is None or record.scene_digest != self.scene_digest):
            raise ValueError("experiment does not match the current scene")
        key = (memory_id, version)
        with self._lock:
            previous = self._memory_experiments.get(record.experiment_id)
            if previous is not None and previous != key:
                raise ValueError("experiment ID has conflicting Memory sources")
            if previous is not None:
                return
            self._memory_experiments[record.experiment_id] = key
            self._emit("memory_knowledge_referenced", source=self._memory_sources[key],
                       experiment_id=record.experiment_id, strategy_id=strategy_id,
                       verification_status="explicit_structured_memory_reference")
            self._emit("memory_knowledge_used", source=self._memory_sources[key],
                       experiment_id=record.experiment_id, strategy_id=strategy_id,
                       verification_status="experiment_submitted_from_presented_memory")

    def finalize_memories(self) -> None:
        """Mark presented candidates without a structured experiment link as ignored."""
        with self._lock:
            if self._memory_finalized:
                return
            used = set(self._memory_experiments.values())
            for key, source in self._memory_sources.items():
                if key not in used:
                    self._emit("memory_knowledge_ignored", source=source,
                               verification_status="no_structured_experiment_reference")
            self._memory_finalized = True

    def link_experiment(self, relation_id: str, strategy_id: str,
                        record: ExperimentRecord) -> None:
        with self._lock:
            if (relation_id not in self._presented or relation_id in self._invalid_relations
                    or self._sources[relation_id]["source_strategy_id"] != strategy_id
                    or record.strategy_id != strategy_id or record.task_id != self.scene_run_id
                    or self.scene_digest is None or record.scene_digest != self.scene_digest):
                raise ValueError("experiment does not match the presented source and current scene")
            experiment_id = record.experiment_id
            previous = self._experiments.get(experiment_id)
            if previous is not None:
                if previous != relation_id:
                    raise ValueError("experiment ID has conflicting source relations")
                return
            source = self._sources[relation_id]
            self._experiments[experiment_id] = relation_id
            self._level = max(self._level, 2)
            self._emit("graph_knowledge_referenced", source=source,
                       experiment_id=experiment_id, strategy_id=strategy_id,
                       verification_status="explicit_structured_reference")
            self._emit("knowledge_strategy_proposed", source=source,
                       experiment_id=experiment_id, strategy_id=strategy_id,
                       verification_status="experiment_submitted")

    def validate_relation(self, relation_id: str, strategy_id: str) -> None:
        with self._lock:
            source = self._sources.get(relation_id)
            if (source is None or relation_id not in self._presented
                    or relation_id in self._invalid_relations
                    or source["source_strategy_id"] != strategy_id):
                raise ValueError("source_relation_id is not a presented matching strategy")

    def experiment_result(self, experiment_id: str, result: dict) -> None:
        with self._lock:
            memory_key = self._memory_experiments.get(experiment_id)
            if memory_key is not None:
                source = self._memory_sources[memory_key]
                profile = source["candidate_strategy_profile"]
                if (result.get("experiment_id") == experiment_id
                        and result.get("strategy_id") == profile["strategy_id"]):
                    state = (result.get("status"), result.get("valid"))
                    if self._memory_result_states.get(experiment_id) == state:
                        memory_key = None
                    else:
                        self._memory_result_states[experiment_id] = state
                if memory_key is not None and result.get("experiment_id") == experiment_id \
                        and result.get("strategy_id") == profile["strategy_id"]:
                    valid = result.get("status") == "completed" and result.get("valid") is True
                    if valid:
                        self._memory_completed.add(experiment_id)
                    else:
                        self._memory_completed.discard(experiment_id)
                    self._emit("memory_knowledge_experiment_result", source=source,
                               experiment_id=experiment_id, strategy_id=profile["strategy_id"],
                               verification_status="completed_valid" if valid else "not_completed_valid")
            relation_id = self._experiments.get(experiment_id)
            if relation_id is None:
                return
            status = result.get("status")
            valid = result.get("valid")
            if (result.get("experiment_id") != experiment_id
                    or result.get("strategy_id") != self._sources[relation_id]["source_strategy_id"]):
                return
            current_state = (status, valid)
            if self._result_states.get(experiment_id) == current_state:
                return
            self._result_states[experiment_id] = current_state
            if status == "completed" and valid is True:
                self._completed.add(experiment_id)
                status = "completed_valid"
                self._emit("knowledge_experiment_executed", source=self._sources[relation_id],
                           experiment_id=experiment_id,
                           strategy_id=self._sources[relation_id]["source_strategy_id"],
                           verification_status=status)
            else:
                self._completed.discard(experiment_id)
                status = "not_completed_valid"
            self._emit("knowledge_experiment_result", source=self._sources[relation_id],
                       experiment_id=experiment_id, verification_status=status)

    def selected(self, result: SceneResult, record: ExperimentRecord,
                 scene: SceneSnapshot) -> None:
        if not isfinite(result.expected_value):
            raise ValueError("selected experiment value must be finite")
        try:
            actual = float(evaluate(scene, result.allocation)["expected_value"])
        except (ValueError, OverflowError):
            return
        if not isclose(actual, result.expected_value, rel_tol=1e-10, abs_tol=1e-10):
            return
        with self._lock:
            experiment_id = result.experiment_id
            memory_key = self._memory_experiments.get(experiment_id)
            if memory_key is not None and experiment_id in self._memory_completed:
                source = self._memory_sources[memory_key]
                profile = source["candidate_strategy_profile"]
                metrics = record.metrics
                if (record.experiment_id == experiment_id and record.task_id == self.scene_run_id
                        and self.scene_digest is not None and record.scene_digest == self.scene_digest
                        and record.status == "completed" and record.valid is True
                        and record.strategy_id == profile["strategy_id"]
                        and isinstance(metrics, dict)
                        and type(metrics.get("expected_value")) in {int, float}
                        and isclose(float(metrics["expected_value"]), result.expected_value,
                                    rel_tol=1e-10, abs_tol=1e-10)):
                    self._emit("memory_knowledge_selected", source=source,
                               experiment_id=experiment_id, strategy_id=profile["strategy_id"],
                               final_selection_id=experiment_id, evaluation_value=result.expected_value,
                               verification_status="selected_recomputed")
            relation_id = self._experiments.get(experiment_id)
            metrics = record.metrics
            if (relation_id is None or relation_id in self._invalid_relations
                    or experiment_id not in self._completed
                    or record.experiment_id != experiment_id
                    or record.task_id != self.scene_run_id or self.scene_digest is None
                    or record.scene_digest != self.scene_digest
                    or record.status != "completed" or record.valid is not True
                    or record.strategy_id != self._sources[relation_id]["source_strategy_id"]
                    or not isinstance(metrics, dict)
                    or type(metrics.get("expected_value")) not in {int, float}
                    or not isclose(float(metrics["expected_value"]), result.expected_value,
                                   rel_tol=1e-10, abs_tol=1e-10)):
                return
            if self._selected == experiment_id:
                return
            self._selected = experiment_id
            self._selected_value = result.expected_value
            self._level = 3
            self._emit("knowledge_strategy_selected", source=self._sources[relation_id],
                       experiment_id=experiment_id,
                       strategy_id=self._sources[relation_id]["source_strategy_id"],
                       verification_status="selected_recomputed",
                       final_selection_id=experiment_id,
                       evaluation_value=result.expected_value)

    def summary(self) -> dict[str, object]:
        with self._lock:
            return {
                "knowledge_usage_level": self._level,
                "verified_memory_count": len({(s["memory_id"], s["memory_version"])
                                              for s in self._sources.values()}),
                "linked_experiment_count": len(self._experiments),
                "selected_knowledge_experiment_id": self._selected,
                "selected_knowledge_evaluation_value": self._selected_value,
                "knowledge_influence_unproven": True,
                "presented_memory_count": len(self._memory_sources),
                "memory_linked_experiment_count": len(self._memory_experiments),
            }
