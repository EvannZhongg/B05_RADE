"""Release adapter tests use the real Runtime and SQLite with a fake model."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from rade_tasks.evaluation import evaluate
from rade_tasks.scene import SceneState
from release.contest_entrypoint import _scene_files, run_batch
from test_graph_runtime_integration import attach_fake_provider


SCENE = '{"P":[[0.5,0],[0.5,1]],"v":[10,3]}'


def _input(tmp_path):
    directory = tmp_path / "input"
    directory.mkdir()
    (directory / "scene1_1.json").write_text(SCENE, encoding="utf-8")
    return directory


def test_norethink_uses_runtime_without_model_or_graph(tmp_path):
    input_dir = _input(tmp_path)
    records = run_batch(input_dir, tmp_path / "output", tmp_path / "state", mode="norethink")
    assert len(records) == 1 and records[0].status == "completed"
    assert records[0].mode == "norethink" and records[0].token_usage is None
    path = Path(records[0].output_path)
    assert path == tmp_path / "output" / "norethink" / "scene1_1.json"
    assert json.loads(path.read_text(encoding="utf-8")) == {"allocation": [0, 1]}
    assert records[0].expected_value == 8.0
    assert not (tmp_path / "state" / "knowledge.sqlite3").exists()


def test_both_modes_run_independently_through_runtime(tmp_path, monkeypatch):
    input_dir = _input(tmp_path)
    monkeypatch.setenv("RADE_MODEL", "offline-model")
    monkeypatch.setenv("RADE_BASE_URL", "http://localhost.invalid/v1")
    monkeypatch.setenv("RADE_API_KEY", "fake-provider-only")
    fake = []
    def inject(host):
        fake.append(attach_fake_provider(host))
    records = run_batch(input_dir, tmp_path / "output", tmp_path / "state",
                        mode="both", provider_hook=inject)
    assert [item.mode for item in records] == ["norethink", "rethink"]
    assert all(item.status == "completed" for item in records)
    assert len(fake[0].calls) >= 1
    assert "fake-provider-only" not in (tmp_path / "state" / "provider_config.json").read_text()
    for record in records:
        output = Path(record.output_path)
        assert output.name == "scene1_1.json"
        allocation = json.loads(output.read_text(encoding="utf-8"))["allocation"]
        assert evaluate(SceneState(SCENE).snapshot, allocation)["expected_value"] == record.expected_value
    assert Path(records[0].output_path) != Path(records[1].output_path)


def test_existing_output_cannot_be_mistaken_for_current_success(tmp_path):
    input_dir = _input(tmp_path)
    output = tmp_path / "output" / "norethink" / "scene1_1.json"
    output.parent.mkdir(parents=True)
    output.write_text('{"allocation":[]}', encoding="utf-8")
    records = run_batch(input_dir, tmp_path / "output", tmp_path / "state", mode="norethink")
    assert records[0].status == "failed"
    assert records[0].error_code == "output_already_exists"
    assert output.read_text(encoding="utf-8") == '{"allocation":[]}'


@pytest.mark.parametrize("name,content", [
    ("scene1_6.json", SCENE), ("scene3_1.json", SCENE),
    ("scene1_1.json", '{"P":[],"v":[]}'),
])
def test_invalid_input_is_rejected(tmp_path, name, content):
    directory = tmp_path / "input"
    directory.mkdir()
    (directory / name).write_text(content, encoding="utf-8")
    with pytest.raises(ValueError):
        _scene_files(directory)


def test_input_symlink_is_rejected(tmp_path):
    directory = tmp_path / "input"
    directory.mkdir()
    outside = tmp_path / "outside.json"
    outside.write_text(SCENE, encoding="utf-8")
    try:
        (directory / "scene1_1.json").symlink_to(outside)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks are unavailable in this test environment")
    with pytest.raises(ValueError):
        _scene_files(directory)


def test_rethink_requires_runtime_model_configuration(tmp_path, monkeypatch):
    input_dir = _input(tmp_path)
    for name in ("RADE_MODEL", "RADE_BASE_URL", "RADE_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(ValueError, match="requires"):
        run_batch(input_dir, tmp_path / "output", tmp_path / "state", mode="rethink")
    assert not (tmp_path / "output" / "rethink" / "scene1_1.json").exists()


def test_output_mode_symlink_cannot_escape_root(tmp_path):
    input_dir = _input(tmp_path)
    output = tmp_path / "output"
    output.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    try:
        (output / "norethink").symlink_to(outside, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks are unavailable in this test environment")
    with pytest.raises(ValueError, match="escapes"):
        run_batch(input_dir, output, tmp_path / "state", mode="norethink")


def test_unattended_cli_runs_and_returns_success(tmp_path):
    input_dir = _input(tmp_path)
    root = Path(__file__).resolve().parents[1]
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(root)
    command = [sys.executable, str(root / "release" / "contest_entrypoint.py"),
               "--input-dir", str(input_dir), "--output-dir", str(tmp_path / "output"),
               "--config-dir", str(tmp_path / "state"), "--mode", "norethink"]
    result = subprocess.run(command, cwd=tmp_path, env=environment,
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    record = json.loads(result.stdout.strip())
    assert record["status"] == "completed" and record["expected_value"] == 8.0
