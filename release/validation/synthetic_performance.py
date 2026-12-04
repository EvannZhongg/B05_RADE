"""Reproducible baseline measurements on bundled, non-official self-test scenes."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

from release.contest_entrypoint import run_batch


def main() -> int:
    all_results = []
    examples = Path(__file__).resolve().parents[2] / "docs" / "反思式决策赛题信息" / "赛题自测场景"
    with tempfile.TemporaryDirectory(prefix="rade-r1-perf-") as temporary:
        root = Path(temporary)
        for label, workers, tasks, source_name in (
            (1, 50, 20, "scene1_2_50_20.json"),
            (2, 500, 200, "scene2_2_500_200.json"),
        ):
            for repeat in (1, 2):
                directory = root / f"size-{label}-run-{repeat}"
                input_dir = directory / "input"
                input_dir.mkdir(parents=True)
                filename = f"scene{label}_2.json"
                source = examples / source_name
                content = source.read_text(encoding="utf-8")
                original = json.loads(content)
                assert len(original["P"]) == workers and len(original["v"]) == tasks
                (input_dir / filename).write_text(content, encoding="utf-8")
                result, = run_batch(input_dir, directory / "output", directory / "state",
                                    mode="norethink")
                entry = {"scale_tasks_by_workers": f"{tasks}x{workers}",
                         "matrix_rows_by_columns": f"{workers}x{tasks}",
                         "source": source_name, "repeat": repeat,
                         "status": result.status, "input_seconds": result.input_seconds,
                         "solve_seconds": result.solve_seconds,
                         "total_seconds": result.total_seconds,
                         "expected_value": result.expected_value,
                         "token_usage": result.token_usage,
                         "peak_rss_bytes": None,
                         "note": "bundled self-test scene; no official score or model calls"}
                all_results.append(entry)
                print(json.dumps(entry, allow_nan=False), flush=True)
    return 0 if all(item["status"] == "completed" for item in all_results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
