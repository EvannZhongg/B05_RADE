"""Isolated A/B/C contest runs from one frozen historical SQLite snapshot.

The caller supplies a source database. Each group receives a fresh SQLite
backup, so a prior group's scene result cannot enter the next group's input.
Deterministic provider injection is for evaluating this harness, not model
effectiveness evidence.
"""

from __future__ import annotations

import json
import math
import random
import sqlite3
import statistics
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from typing import Callable

from agent_runtime.config import initialize_config_directory
from agent_runtime.host import RuntimeHost
from agent_core.llm import LLMProvider
from rade_tasks.evaluation import evaluate
from rade_memory.database import sqlite_file_uri
from rade_tasks.scene import SceneState
from release.contest_entrypoint import _configure_model


def _backup(source: Path, destination: Path) -> None:
    with sqlite3.connect(sqlite_file_uri(source, mode="ro"), uri=True) as read:
        with sqlite3.connect(destination) as write:
            read.backup(write)


def run_comparison(seed_database: Path, scene_file: Path, output_root: Path,
                   *, provider_factory: Callable[[], LLMProvider] | None = None,
                   group_order: tuple[str, str, str] | None = None) -> dict:
    """Return measured runs; A/B require configured or injected model provider."""
    seed_database, scene_file, output_root = map(Path, (seed_database, scene_file, output_root))
    if not seed_database.is_file() or not scene_file.is_file():
        raise ValueError("seed database and scene file must exist")
    if output_root.exists():
        raise ValueError("output_root must be a new directory")
    scene = SceneState(scene_file.read_text(encoding="utf-8"))
    groups = {
        "A_rethink_without_graph": ("rethink", False),
        "B_rethink_with_graph": ("rethink", True),
        "C_norethink": ("norethink", False),
    }
    order = group_order or tuple(groups)
    if len(order) != 3 or set(order) != set(groups):
        raise ValueError("group_order must include each A/B/C group exactly once")
    output_root.mkdir(parents=True)
    snapshot = output_root / "historical_snapshot.sqlite3"
    _backup(seed_database, snapshot)
    results = {}
    for label in order:
        mode, graph_enabled = groups[label]
        group = output_root / label
        group.mkdir()
        config = group / "state"
        if provider_factory is None and mode == "rethink":
            _configure_model(config, "rethink")
        else:
            initialize_config_directory(config)
        if provider_factory is not None:
            # No credential is needed: the real Runtime is assembled, then
            # its provider is replaced by the caller's deterministic fixture.
            (config / "provider_config.json").write_text(json.dumps({
                "main_agent": {"provider": "benchmark"},
                "providers": {"benchmark": {"model": "openai/benchmark",
                                            "max_context_tokens": 32768}},
            }), encoding="utf-8")
        _backup(snapshot, config / "knowledge.sqlite3")
        if graph_enabled:
            (config / "graph_pipeline.json").write_text(json.dumps({
                "enabled": True, "auto_archive": False, "auto_build": False,
            }), encoding="utf-8")
        inputs = group / "input"
        inputs.mkdir()
        (inputs / scene_file.name).write_bytes(scene_file.read_bytes())
        host = RuntimeHost(config)
        try:
            host.open_session()
            plane = host.planes.ensure(host.sessions) if mode == "rethink" else None
            if plane is not None and provider_factory is not None:
                provider = provider_factory()
                plane.provider = provider
                plane.agent._provider = provider
                plane.agent._context._provider = provider
            outcome = host.run_scene_task(label, scene_file.name, inputs,
                                          group / "output", mode=mode)
            task = outcome.task
            payload = {"allocation": None}
            allocation_valid = False
            if task["status"] == "completed":
                payload = json.loads(Path(task["output_path"]).read_text(encoding="utf-8"))
                if set(payload) == {"allocation"}:
                    score = float(evaluate(scene.snapshot, payload["allocation"])["expected_value"])
                    allocation_valid = math.isclose(score, task["expected_value"],
                                                    rel_tol=1e-10, abs_tol=1e-10)
            session = host.sessions.session
            turn = task["task_id"]
            summary = next((event.payload for event in reversed(session.journal)
                            if event.event_type == "application_knowledge_usage_summary"
                            and event.payload.get("scene_run_id") == turn), {})
            knowledge_events = [event.event_type for event in session.journal
                                if event.payload.get("scene_run_id") == turn]
            tools = [tool for tool in session.tool_executions.values() if tool.turn_id == turn]
            jobs = [job for job in session.jobs.values()
                    if job.turn_id == turn and job.kind == "experiment"]
            usage = asdict(outcome.usage) if outcome.usage is not None else None
            p1 = task.get("baseline_expected_value")
            p2 = task.get("expected_value") if mode == "rethink" else None
            results[label] = {
                "scene_id": scene_file.name, "mode": mode,
                "input_sha256": sha256(scene_file.read_bytes()).hexdigest(),
                "historical_snapshot_sha256": sha256(snapshot.read_bytes()).hexdigest(),
                "provider_name": "injected_test_provider" if provider_factory is not None and mode == "rethink"
                                 else "configured_runtime" if mode == "rethink" else None,
                "model_name": (getattr(plane.provider, "model_name", None)
                               if plane is not None else None),
                "status": task["status"], "error_code": task.get("error"),
                "P1": p1, "P2": p2,
                "P2_minus_P1": p2 - p1 if isinstance(p2, (int, float)) and isinstance(p1, (int, float)) else None,
                "P2_over_P1": p2 / p1 if isinstance(p2, (int, float)) and isinstance(p1, (int, float)) and p1 else None,
                "experiment_count": len(jobs),
                "graph_query_count": sum(tool.name == "graph_knowledge_query" for tool in tools),
                "graph_query_latency": task.get("graph_knowledge_lookup_seconds"),
                "verified_memory_count": summary.get("verified_memory_count", 0),
                "knowledge_usage_level": summary.get("knowledge_usage_level") if graph_enabled else None,
                "knowledge_retrieved_count": knowledge_events.count("application_graph_knowledge_retrieved"),
                "knowledge_presented_count": knowledge_events.count("application_graph_knowledge_presented"),
                "knowledge_referenced_count": knowledge_events.count("application_graph_knowledge_referenced"),
                "knowledge_experiment_count": knowledge_events.count("application_knowledge_experiment_executed"),
                "knowledge_selected_count": knowledge_events.count("application_knowledge_strategy_selected"),
                "reflection_duration": task.get("elapsed_seconds") if mode == "rethink" else None,
                "total_duration": task.get("elapsed_seconds"),
                "token_input": usage.get("input_tokens") if usage else None,
                "token_output": usage.get("output_tokens") if usage else None,
                "model_error_count": None,
                "model_call_count": (len(plane.provider.calls) if plane is not None
                                     and isinstance(getattr(plane.provider, "calls", None), list) else None),
                "final_allocation_valid": allocation_valid,
                "selected_experiment_id": task.get("experiment_id"),
            }
        finally:
            host.close()
    output = {"status": "completed" if all(item["status"] == "completed" and item["final_allocation_valid"]
                                                 for item in results.values()) else "failed",
              "provider_kind": "deterministic_test"
              if provider_factory is not None else "configured_model",
              "historical_snapshot": str(snapshot), "groups": results,
              "group_order": list(order),
              "causal_knowledge_benefit_proven": False}
    (output_root / "benchmark.json").write_text(json.dumps(output, ensure_ascii=False, indent=2),
                                                   encoding="utf-8")
    lines = ["# Knowledge A/B/C comparison", "",
             "This is a measured code-path comparison; it does not establish causal model benefit.", "",
             "| Group | Status | P1 | P2 | Experiments | Knowledge level | Valid output |",
             "|---|---|---:|---:|---:|---:|---|"]
    for label, item in results.items():
        lines.append(f"| {label} | {item['status']} | {item['P1']} | {item['P2']} | "
                     f"{item['experiment_count']} | {item['knowledge_usage_level']} | "
                     f"{item['final_allocation_valid']} |")
    (output_root / "benchmark.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output


def run_matrix(seed_database: Path, scene_files: tuple[Path, ...], output_root: Path,
               *, repeats: int = 3, random_seed: int = 6,
               provider_factory: Callable[[], LLMProvider] | None = None) -> dict:
    """Run paired A/B/C comparisons; bootstrap across scenes, not repeats."""
    if not scene_files or len({Path(p).name for p in scene_files}) != len(scene_files):
        raise ValueError("scene_files must be nonempty and have distinct names")
    if type(repeats) is not int or not 1 <= repeats <= 10:
        raise ValueError("repeats must be between 1 and 10")
    output_root = Path(output_root)
    if output_root.exists():
        raise ValueError("output_root must be a new directory")
    output_root.mkdir(parents=True)
    generator = random.Random(random_seed)
    records = []
    raw = output_root / "raw_results.jsonl"
    for scene_file in scene_files:
        scene_file = Path(scene_file)
        for repetition in range(repeats):
            pair = ["A_rethink_without_graph", "B_rethink_with_graph"]
            generator.shuffle(pair)
            order = tuple(pair + ["C_norethink"])
            try:
                comparison = run_comparison(seed_database, scene_file,
                                            output_root / scene_file.stem / str(repetition),
                                            provider_factory=provider_factory,
                                            group_order=order)
                row = {"scene_id": scene_file.name, "repeat": repetition,
                       "group_order": list(order), "status": comparison["status"],
                       "groups": comparison["groups"]}
            except (OSError, RuntimeError, ValueError, sqlite3.Error) as error:
                row = {"scene_id": scene_file.name, "repeat": repetition,
                       "group_order": list(order), "status": "failed",
                       "error_code": type(error).__name__}
            records.append(row)
            with raw.open("a", encoding="utf-8") as file:
                file.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")

    complete = [row for row in records if row["status"] == "completed"]
    pair_deltas: dict[str, list[float]] = {}
    effects = {key: 0 for key in ("retrieved", "presented", "referenced",
                                  "experimented", "selected", "improved", "unchanged", "declined")}
    for row in complete:
        groups = row["groups"]
        a = groups["A_rethink_without_graph"]
        b = groups["B_rethink_with_graph"]
        if type(a["P2"]) in {int, float} and type(b["P2"]) in {int, float}:
            pair_deltas.setdefault(row["scene_id"], []).append(b["P2"] - a["P2"])
        for key, field in (("retrieved", "knowledge_retrieved_count"),
                           ("presented", "knowledge_presented_count"),
                           ("referenced", "knowledge_referenced_count"),
                           ("experimented", "knowledge_experiment_count"),
                           ("selected", "knowledge_selected_count")):
            effects[key] += bool(b[field])
        change = b["P2_minus_P1"]
        if type(change) in {int, float}:
            effects["improved" if change > 1e-10 else "declined" if change < -1e-10
                    else "unchanged"] += 1
    scene_deltas = {scene: statistics.fmean(values)
                    for scene, values in pair_deltas.items()}
    values = list(scene_deltas.values())
    bootstrap = []
    if values:
        for _ in range(2000):
            bootstrap.append(statistics.fmean(generator.choice(values) for _ in values))
        bootstrap.sort()
    paired = {
        "scene_count": len(values), "repeat_count": len(complete),
        "scene_mean_differences": scene_deltas,
        "mean": statistics.fmean(values) if values else None,
        "median": statistics.median(values) if values else None,
        "sample_std": statistics.stdev(values) if len(values) > 1 else None,
        "min": min(values) if values else None, "max": max(values) if values else None,
        "wins": sum(value > 1e-10 for value in values),
        "ties": sum(abs(value) <= 1e-10 for value in values),
        "losses": sum(value < -1e-10 for value in values),
        "exploratory_bootstrap_95": [bootstrap[50], bootstrap[1949]] if bootstrap else None,
    }
    output = {
        "status": "PASS" if len(complete) == len(records) else "FAIL",
        "provider_kind": "deterministic_test" if provider_factory is not None else "configured_model",
        "random_seed": random_seed, "requested_scenes": len(scene_files),
        "requested_repeats": repeats, "completed_comparisons": len(complete),
        "failed_comparisons": len(records) - len(complete), "paired_B_minus_A_P2": paired,
        "knowledge_effect_counts": effects,
        "effect_count_denominator": len(complete),
        "causal_knowledge_benefit_proven": False,
        "statistical_significance_claimed": False,
        "notes": ["Bootstrap resamples scenes; three repeats of one scene are not independent scenes.",
                  "A/B order is seeded and recorded; deterministic providers test code paths, not model gains.",
                  "P2-P1 improvement is separate from attribution to historical knowledge."],
    }
    (output_root / "knowledge_ab_statistics.json").write_text(
        json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    lines = ["# Knowledge A/B/C effectiveness", "",
             f"Provider: {output['provider_kind']}; completed paired comparisons: {len(complete)}/{len(records)}.",
             f"B minus A P2 mean across {len(values)} scenes: {paired['mean']}.",
             f"Scene wins/ties/losses: {paired['wins']}/{paired['ties']}/{paired['losses']}.",
             f"Exploratory scene bootstrap 95% interval: {paired['exploratory_bootstrap_95']}.",
             "", "Knowledge events in B runs:"]
    lines.extend(f"- {key}: {value}/{len(complete)}" for key, value in effects.items())
    lines.extend(["", "No causal knowledge benefit or statistical significance is claimed."])
    (output_root / "knowledge_effectiveness_report.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8")
    return output
