"""Model preflight and isolated contest runner on the original evaluator."""

import json

import pytest

from release.contest_benchmark import run_benchmark
from release.model_preflight import inspect_model_configuration
from release.preflight import inspect_release


def test_model_preflight_is_redacted_and_distinguishes_missing_invalid_and_ready():
    secret = "secret-marker-must-not-appear"
    missing = inspect_model_configuration({})
    assert missing["code"] == "REAL_MODEL_CONFIG_MISSING"
    assert secret not in json.dumps(missing)
    invalid = inspect_model_configuration({"RADE_MODEL": "sample", "RADE_BASE_URL": "file:///x",
                                           "RADE_API_KEY": secret})
    assert invalid["status"] == "FAIL"
    valid = inspect_model_configuration({"RADE_MODEL": "openai/gpt-4o-mini",
                                         "RADE_BASE_URL": "https://example.invalid/v1",
                                         "RADE_API_KEY": secret,
                                         "RADE_MAX_CONTEXT_TOKENS": "8192"})
    assert valid["status"] == "PASS" and valid["provider_constructed"]
    assert valid["network_request_executed"] is False
    assert secret not in json.dumps(valid)


def test_contest_benchmark_single_scene_and_rejects_reused_output(tmp_path):
    inputs = tmp_path / "input"
    inputs.mkdir()
    source = __import__("pathlib").Path(__file__).resolve().parents[1] / "input/scene1_1.json"
    (inputs / source.name).write_bytes(source.read_bytes())
    result = run_benchmark(inputs, tmp_path / "run", scenes=(source.name,))
    assert result["status"] == "PASS" and result["scene_count"] == 1
    assert result["records"][0]["expected_value"] > 0
    payload = json.loads((tmp_path / "run/output/norethink" / source.name).read_text())
    assert set(payload) == {"allocation"}
    with pytest.raises(ValueError, match="already exists"):
        run_benchmark(inputs, tmp_path / "run", scenes=(source.name,))


def test_release_preflight_reports_missing_model_without_secret(tmp_path):
    root = __import__("pathlib").Path(__file__).resolve().parents[1]
    result = inspect_release(root, root / "input")
    assert result["checks"]["ten_scenes"]["status"] == "PASS"
    assert result["checks"]["sqlite_and_graph_read"]["status"] == "PASS"
    assert result["checks"]["model"]["code"] == "REAL_MODEL_CONFIG_MISSING"
    assert "RADE_API_KEY" in result["checks"]["model"]["missing"]
