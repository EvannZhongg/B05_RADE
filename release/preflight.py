"""Local release readiness checks with explicit PASS/FAIL/BLOCKED states."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from rade_memory import GraphService
from rade_memory.migrations import initialize_database
from rade_tasks.scene import SceneState
from release.contest_entrypoint import SCENE_NAME
from release.model_preflight import inspect_model_configuration


def inspect_release(root: Path, input_dir: Path) -> dict[str, object]:
    root, input_dir = Path(root), Path(input_dir)
    checks: dict[str, dict[str, object]] = {}
    checks["python"] = {"status": "PASS" if sys.version_info >= (3, 11) else "FAIL",
                        "version": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"}
    checks["tui_bundle"] = {"status": "PASS" if (root / "interfaces/tui/dist/app.js").is_file()
                            else "FAIL"}
    checks["gui_assets"] = {"status": "PASS" if (root / "interfaces/gui/static/index.html").is_file()
                            else "FAIL"}
    names = [f"scene{scale}_{index}.json" for scale in (1, 2) for index in range(1, 6)]
    try:
        if any(not SCENE_NAME.fullmatch(name) or not (input_dir / name).is_file()
               or (input_dir / name).is_symlink() for name in names):
            raise ValueError
        for name in names:
            SceneState((input_dir / name).read_text(encoding="utf-8"))
        checks["ten_scenes"] = {"status": "PASS", "count": 10}
    except (OSError, ValueError, TypeError):
        checks["ten_scenes"] = {"status": "FAIL"}
    try:
        with tempfile.TemporaryDirectory(prefix="rade-preflight-") as temporary:
            database = Path(temporary) / "knowledge.sqlite3"
            initialize_database(database)
            GraphService(database).query_graph(limit=1)
            output = Path(temporary) / "output"
            output.mkdir()
            (output / "probe.txt").write_text("ready", encoding="utf-8")
        checks["sqlite_and_graph_read"] = {"status": "PASS"}
        checks["output_write"] = {"status": "PASS"}
    except (OSError, RuntimeError, ValueError):
        checks["sqlite_and_graph_read"] = {"status": "FAIL"}
        checks["output_write"] = {"status": "FAIL"}
    try:
        docker = subprocess.run(["docker", "info", "--format", "{{.ServerVersion}}"],
                                capture_output=True, text=True, timeout=5, check=False)
        checks["docker_engine"] = {"status": "PASS" if docker.returncode == 0 else "BLOCKED"}
    except (OSError, subprocess.TimeoutExpired):
        checks["docker_engine"] = {"status": "BLOCKED"}
    checks["model"] = inspect_model_configuration()
    checks["contest_entrypoint"] = {"status": "PASS" if (root / "release/contest_entrypoint.py").is_file()
                                    else "FAIL"}
    return {"checks": checks,
            "status": "FAIL" if any(v["status"] == "FAIL" for v in checks.values())
            else "BLOCKED" if any(v["status"] == "BLOCKED" for v in checks.values())
            else "PASS"}


def main() -> int:
    parser = argparse.ArgumentParser(description="RADE release preflight without secret output")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--input-dir", type=Path, required=True)
    result = inspect_release(**vars(parser.parse_args()))
    print(json.dumps(result, ensure_ascii=False))
    return 0 if result["status"] == "PASS" else 1 if result["status"] == "FAIL" else 2


if __name__ == "__main__":
    raise SystemExit(main())
