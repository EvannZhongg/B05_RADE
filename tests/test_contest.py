"""Exercise the batch host with a real Bridge and a local model HTTP peer."""

import json
import os
import subprocess
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

import pytest

from agent_runtime.config import initialize_config_directory


@pytest.fixture
def contest(tmp_path, request):
    requests = []
    gateway_failure = getattr(request, "param", None) == "gateway_failure"

    class ModelPeer(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            request["outputs_present"] = sorted(
                str(path.relative_to(tmp_path / "output")).replace("\\", "/")
                for path in (tmp_path / "output").rglob("*.json")
            )
            requests.append(request)
            if gateway_failure:
                self.send_response(503)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            chunks = [
                {"id": "chat", "object": "chat.completion.chunk", "created": 1,
                 "model": "contest-test-model", "choices": [
                     {"index": 0, "delta": {"content": "Baseline verified"}, "finish_reason": None}]},
                {"id": "chat", "object": "chat.completion.chunk", "created": 1,
                 "model": "contest-test-model", "choices": [
                     {"index": 0, "delta": {}, "finish_reason": "stop"}],
                 "usage": {"prompt_tokens": 100, "completion_tokens": 2, "total_tokens": 102}},
            ]
            payload = ("".join("data: " + json.dumps(chunk) + "\n\n" for chunk in chunks)
                       + "data: [DONE]\n\n").encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    server = ThreadingHTTPServer(("127.0.0.1", 0), ModelPeer)
    request.addfinalizer(server.server_close)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    request.addfinalizer(lambda: thread.join(timeout=2))
    request.addfinalizer(server.shutdown)
    config_directory = tmp_path / ".RADE"
    initialize_config_directory(config_directory)
    (config_directory / "provider_config.json").write_text(json.dumps({
        "main_agent": {"provider": "contest"},
        "providers": {"contest": {"api_key": "${CONTEST_TEST_KEY}",
                                  "base_url": f"http://127.0.0.1:{server.server_port}/v1",
                                  "model": "contest-test-model", "api": "chat_completions",
                                  "max_context_tokens": 32768}},
    }), encoding="utf-8")
    path = config_directory / "agent_config.json"
    config = json.loads(path.read_text(encoding="utf-8"))
    config.update(memory={"enabled": False}, provider={"request_timeout_seconds": 5, "max_retries": 0})
    config["scene_task"]["budget_seconds"] = 30
    path.write_text(json.dumps(config), encoding="utf-8")
    inputs = tmp_path / "input"
    inputs.mkdir()

    def run(*args):
        return subprocess.run(
            [sys.executable, "-m", "interfaces.contest", "--config-directory", str(config_directory), *args],
            cwd=tmp_path, env={**os.environ, "NO_PROXY": "127.0.0.1,localhost", "CONTEST_TEST_KEY": "test-key",
                               "DATA_ROOT": str(inputs), "OUTPUT_DIR": str(tmp_path / "output")},
            capture_output=True, text=True, encoding="utf-8", timeout=90,
        )

    return tmp_path, inputs, requests, run


def test_default_batch_exports_both_modes_and_preserves_names(contest):
    root, inputs, requests, run = contest
    for name in ("scene1_0_2_2.json", "scene2_4_2_2.json"):
        (inputs / name).write_text('{"P":[[0.8,0.7],[1,0]],"v":[10,10]}', encoding="utf-8")
    (inputs / "scene1_5_2_2.json").write_text("{}", encoding="utf-8")
    result = run("--task", "all", "--test")
    assert result.returncode == 0, result.stderr
    tasks = [json.loads(line) for line in result.stdout.splitlines()]
    assert [(task["filename"], task["mode"]) for task in tasks] == [
        (name, mode) for name in ("scene1_0_2_2.json", "scene2_4_2_2.json") for mode in ("norethink", "rethink")]
    assert requests == []
    assert all(task["reflection"]["stop_reason"] == "certified_gap_below_threshold"
               for task in tasks if task["mode"] == "rethink")
    assert len({task["task_id"] for task in tasks}) == 4
    for task in tasks:
        assert task["status"] == "completed"
        assert task["expected_value"] == 17
        path = root / "output" / task["mode"] / task["filename"]
        assert json.loads(path.read_text(encoding="utf-8")) == {"results": [2, 1]}


def test_batch_reports_failures_and_continues_with_remaining_scenes(contest):
    root, inputs, requests, run = contest
    (inputs / "scene1_0_2_2.json").write_text('{"P":[[0.8]],"v":[10,10]}', encoding="utf-8")
    (inputs / "scene1_1_1_1.json").write_text('{"P":[[0.8]],"v":[10]}', encoding="utf-8")
    result = run("--mode", "norethink")
    assert result.returncode == 1, result.stderr
    tasks = [json.loads(line) for line in result.stdout.splitlines()]
    assert [task["status"] for task in tasks] == ["failed", "completed"]
    assert not (root / "output/norethink/scene1_0_2_2.json").exists()
    assert (root / "output/norethink/scene1_1_1_1.json").exists()
    assert requests == []


def test_empty_input_is_an_error(contest):
    _, _, requests, run = contest
    result = run()
    assert result.returncode == 1
    assert "No scene<S>_<I>_<N>_<M>.json inputs" in result.stderr
    assert requests == []


def test_out_dir_overrides_environment_and_all_workers_are_assigned(contest):
    root, inputs, requests, run = contest
    (inputs / "scene1_0_3_2.json").write_text('{"P":[[0,0],[0,0],[0,0]],"v":[10,10]}', encoding="utf-8")
    output = root / "custom results"
    result = run("--task", "all", "--test", "--mode", "norethink", "--out-dir", str(output))
    assert result.returncode == 0, result.stderr
    path = output / "norethink/scene1_0_3_2.json"
    numbers = json.loads(path.read_text(encoding="utf-8"))["results"]
    assert len(numbers) == 3 and all(type(number) is int and 1 <= number <= 2 for number in numbers)
    assert not (root / "output").exists()
    assert requests == []


@pytest.mark.parametrize("missing_variable", ["LLM_MODEL", "LLM_BASE_URL", "LLM_API_KEY"])
def test_missing_model_environment_still_exports_both_modes(contest, monkeypatch, missing_variable):
    root, inputs, requests, run = contest
    for variable, value in {"LLM_MODEL": "contest-test-model", "LLM_BASE_URL": "http://127.0.0.1:1/v1",
                            "LLM_API_KEY": "test-key"}.items():
        monkeypatch.setenv(variable, value)
    monkeypatch.delenv(missing_variable, raising=False)
    (root / ".RADE/provider_config.json").write_text(json.dumps({
        "main_agent": {"provider": "contest"},
        "providers": {"contest": {"model": "${LLM_MODEL}", "base_url": "${LLM_BASE_URL}",
                                  "api_key": "${LLM_API_KEY}", "api": "chat_completions"}},
    }), encoding="utf-8")
    (inputs / "scene2_4_1_1.json").write_text('{"P":[[0.8]],"v":[10]}', encoding="utf-8")
    result = run("--task", "all", "--test")
    assert result.returncode == 0, result.stderr
    tasks = [json.loads(line) for line in result.stdout.splitlines()]
    assert [(task["mode"], task["status"]) for task in tasks] == [
        ("norethink", "completed"), ("rethink", "completed")]
    assert tasks[1]["reflection"]["status"] == "failed"
    assert missing_variable in tasks[1]["reflection"]["error"]["message"]
    for task in tasks:
        assert task["expected_value"] == task["baseline_expected_value"] == 8
        assert json.loads((root / "output" / task["mode"] / "scene2_4_1_1.json").read_text()) == {"results": [1]}
    assert requests == []


@pytest.mark.parametrize("contest", ["gateway_failure"], indirect=True)
def test_gateway_failure_still_exports_both_modes(contest):
    root, inputs, requests, run = contest
    (inputs / "scene1_4_3_2.json").write_text('{"P":[[0.5,0.5],[0.5,0.5],[0.5,0.5]],"v":[10,10]}', encoding="utf-8")
    result = run()
    assert result.returncode == 0, result.stderr
    tasks = [json.loads(line) for line in result.stdout.splitlines()]
    assert all(task["status"] == "completed" for task in tasks)
    assert tasks[1]["reflection"]["status"] == "failed"
    assert len(requests) == 1
    for task in tasks:
        result = json.loads((root / "output" / task["mode"] / "scene1_4_3_2.json").read_text())
        assert len(result["results"]) == 3 and set(result["results"]) == {1, 2}
        assert task["expected_value"] == 12.5
