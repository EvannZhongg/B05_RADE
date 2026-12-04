"""Repeatable contest runner; uses the unchanged official Runtime adapter."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from release.contest_entrypoint import SCENE_NAME, run_batch


def run_benchmark(input_dir: Path, run_dir: Path, *, mode: str = "norethink",
                  scenes: tuple[str, ...] = ()) -> dict:
    input_dir, run_dir = Path(input_dir).resolve(), Path(run_dir).resolve()
    if mode not in {"norethink", "rethink", "both"}:
        raise ValueError("invalid mode")
    if run_dir.exists():
        raise ValueError("run directory already exists")
    available = tuple(sorted(path.name for path in input_dir.glob("*.json")))
    selected = scenes or available
    if (not selected or len(set(selected)) != len(selected)
            or any(not SCENE_NAME.fullmatch(name) or name not in available for name in selected)):
        raise ValueError("scene selection is invalid")
    run_dir.mkdir(parents=True)
    copied = run_dir / "input"
    copied.mkdir()
    for name in selected:
        source = input_dir / name
        if source.is_symlink() or not source.is_file():
            raise ValueError("scene input must be a regular file")
        (copied / name).write_bytes(source.read_bytes())
    records = run_batch(copied, run_dir / "output", run_dir / "state", mode=mode)
    result = {"status": "PASS" if records and all(r.status == "completed" for r in records)
              else "FAIL", "mode": mode, "scene_count": len(selected),
              "record_count": len(records), "records": [asdict(record) for record in records]}
    (run_dir / "benchmark.json").write_text(json.dumps(result, ensure_ascii=False,
                                                       indent=2, allow_nan=False), encoding="utf-8")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Run isolated RADE contest scenes")
    parser.add_argument("--input-dir", required=True, type=Path)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--mode", choices=("norethink", "rethink", "both"), default="norethink")
    parser.add_argument("--scene", action="append", default=[])
    options = parser.parse_args()
    try:
        result = run_benchmark(options.input_dir, options.run_dir,
                               mode=options.mode, scenes=tuple(options.scene))
    except Exception as error:
        print(json.dumps({"status": "FAIL", "error_code": type(error).__name__}))
        return 2
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
