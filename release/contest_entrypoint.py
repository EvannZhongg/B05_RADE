"""Unattended contest adapter for the existing RADE RuntimeHost."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from time import monotonic
from typing import Callable

from agent_runtime.config import initialize_config_directory
from agent_runtime.host import RuntimeHost
from rade_tasks.evaluation import evaluate
from rade_tasks.scene import SceneState


SCENE_NAME = re.compile(r"scene[12]_[1-5]\.json\Z")
MODES = ("norethink", "rethink")


@dataclass(frozen=True)
class ContestRun:
    filename: str
    mode: str
    status: str
    input_seconds: float
    solve_seconds: float | None
    postprocess_seconds: float | None
    total_seconds: float
    expected_value: float | None
    output_path: str | None
    token_usage: dict | None
    error_code: str | None


def _scene_files(directory: Path) -> tuple[tuple[Path, SceneState, float], ...]:
    if not directory.is_dir():
        raise ValueError("input directory does not exist")
    scenes = []
    entries = sorted(directory.iterdir(), key=lambda item: item.name)
    if not entries:
        raise ValueError("input directory is empty")
    for item in entries:
        if item.suffix.lower() != ".json":
            continue
        if not SCENE_NAME.fullmatch(item.name) or item.is_symlink() or not item.is_file():
            raise ValueError("invalid scene filename or input link")
        start = monotonic()
        scene = SceneState(item.read_text(encoding="utf-8"))
        scenes.append((item, scene, monotonic() - start))
    if not scenes:
        raise ValueError("no valid scene JSON files")
    return tuple(scenes)


def _configure_model(directory: Path, mode: str) -> None:
    initialize_config_directory(directory)
    if mode == "norethink":
        return
    model = os.environ.get("RADE_MODEL")
    base_url = os.environ.get("RADE_BASE_URL")
    key = os.environ.get("RADE_API_KEY")
    if not all((model, base_url, key)):
        raise ValueError("rethink requires RADE_MODEL, RADE_BASE_URL and RADE_API_KEY")
    try:
        context_limit = int(os.environ.get("RADE_MAX_CONTEXT_TOKENS", "32768"))
    except ValueError as error:
        raise ValueError("RADE_MAX_CONTEXT_TOKENS must be a positive integer") from error
    if context_limit < 1:
        raise ValueError("RADE_MAX_CONTEXT_TOKENS must be a positive integer")
    # The key is resolved by the existing Runtime at use time. It is never
    # serialized in the config directory or included in release artifacts.
    config = {"main_agent": {"provider": "contest"}, "providers": {
        "contest": {"model": model, "url": base_url, "key": "${RADE_API_KEY}",
                    "api": "chat_completions", "max_context_tokens": context_limit}}}
    (directory / "provider_config.json").write_text(
        json.dumps(config, ensure_ascii=False), encoding="utf-8")


def _verify_output(path: Path, scene: SceneState, expected: object) -> float:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or set(payload) != {"allocation"}:
        raise ValueError("result must contain only allocation")
    metrics = evaluate(scene.snapshot, payload["allocation"])
    actual = float(metrics["expected_value"])
    if (isinstance(expected, bool) or not isinstance(expected, (int, float))
            or not math.isclose(actual, float(expected), rel_tol=1e-10, abs_tol=1e-10)):
        raise ValueError("result expected_value does not match recomputation")
    return actual


def run_batch(input_dir: Path, output_dir: Path, config_dir: Path, *,
              mode: str = "both", provider_hook: Callable[[RuntimeHost], None] | None = None
              ) -> tuple[ContestRun, ...]:
    """Execute each scene through the one official RuntimeHost lifecycle."""
    if mode not in (*MODES, "both"):
        raise ValueError("invalid mode")
    input_dir, output_dir, config_dir = (
        Path(input_dir).resolve(), Path(output_dir).resolve(), Path(config_dir).resolve())
    if output_dir == input_dir or output_dir.is_relative_to(input_dir):
        raise ValueError("output directory must not be inside input directory")
    for candidate_mode in MODES:
        mode_directory = output_dir / candidate_mode
        if mode_directory.is_symlink() or not mode_directory.resolve().is_relative_to(output_dir):
            raise ValueError("output mode directory escapes output root")
    scenes = _scene_files(input_dir)
    selected = MODES if mode == "both" else (mode,)
    _configure_model(config_dir, "rethink" if "rethink" in selected else "norethink")
    results = []
    host = RuntimeHost(config_dir)
    try:
        host.open_session()
        if provider_hook is not None:
            provider_hook(host)
        for path, scene, input_seconds in scenes:
            for current_mode in selected:
                target = output_dir / current_mode / path.name
                if target.exists() or target.is_symlink():
                    results.append(ContestRun(path.name, current_mode, "failed", input_seconds,
                                              None, None, 0.0, None, None, None,
                                              "output_already_exists"))
                    continue
                started = monotonic()
                try:
                    outcome = host.run_scene_task(
                        f"contest-{current_mode}-{path.stem}", path.name,
                        input_dir, output_dir, mode=current_mode)
                    total = monotonic() - started
                    task = outcome.task
                    solve = task.get("elapsed_seconds")
                    solve = float(solve) if isinstance(solve, (int, float)) else None
                    postprocess = max(0.0, total - solve) if solve is not None else None
                    if task.get("status") != "completed":
                        raise RuntimeError("scene_task_" + str(task.get("status", "failed")))
                    if Path(str(task.get("output_path", ""))).resolve() != target:
                        raise ValueError("Runtime output path differs from contest target")
                    value = _verify_output(target, scene, task.get("expected_value"))
                    usage = asdict(outcome.usage) if outcome.usage is not None else None
                    results.append(ContestRun(path.name, current_mode, "completed", input_seconds,
                                              solve, postprocess, total, value,
                                              str(target), usage, None))
                except Exception as error:
                    results.append(ContestRun(path.name, current_mode, "failed", input_seconds,
                                              None, None, monotonic() - started,
                                              None, None, None, type(error).__name__))
    finally:
        host.close()
    return tuple(results)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run RADE contest scenes in both modes")
    parser.add_argument("--input-dir", type=Path, default=Path("/input"))
    parser.add_argument("--output-dir", type=Path, default=Path("/output"))
    parser.add_argument("--config-dir", type=Path, default=Path("/state"))
    parser.add_argument("--mode", choices=(*MODES, "both"), default="both")
    args = parser.parse_args(argv)
    try:
        records = run_batch(args.input_dir, args.output_dir, args.config_dir, mode=args.mode)
    except Exception as error:
        print(json.dumps({"status": "failed", "error_code": type(error).__name__}), file=sys.stderr)
        return 2
    for record in records:
        print(json.dumps(asdict(record), ensure_ascii=False, allow_nan=False), flush=True)
    return 0 if records and all(item.status == "completed" for item in records) else 1


if __name__ == "__main__":
    raise SystemExit(main())
