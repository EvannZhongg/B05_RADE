"""Plugin hooks assembled by the shared Runtime and exposed through Bridge."""

import json
from pathlib import Path
import shutil
import sys
import tempfile
from unittest.mock import patch

from agent_core import LLMResponse, ToolCall
from agent_runtime.plane_manager import ExecutionPlaneManager
from agent_runtime.plugins import PluginManager
from tests.agent_fixtures import MockProvider
from tests.bridge_fixtures import BridgeTestCase, emitted, open_session_message
from tests.plugin_fixtures import validator


def calls(*items):
    return LLMResponse(content=None, tool_calls=items)


class HookInteropTest(BridgeTestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.plugin = self.root / "plugins" / "repo-review-kit"
        shutil.copytree(Path(__file__).with_name("RADE-plugin-testkit"), self.plugin)
        self.hook_path = self.plugin / "hooks/hooks.json"
        self.hook_config = json.loads(self.hook_path.read_text(encoding="utf-8"))
        for entries in self.hook_config["hooks"].values():
            entries[0]["command"] = sys.executable
        self.hook_path.write_text(json.dumps(self.hook_config), encoding="utf-8")
        self.main = MockProvider([])
        self.enterContext(patch.object(
            ExecutionPlaneManager, "_provider_for", side_effect=lambda *_: self.main,
        ))

    def open(self):
        bridge, stdout = self.make_bridge([], self.root)
        bridge.open_session(open_session_message(self.root, agent_config={
            "max_same_tool_calls": 5, "output_reserve_tokens": 100,
            "workspace_instruction_files": [], "memory": {"enabled": False},
            "main_agent": {"tools": {"subagent": True, "shell": True, "read_file": True, "write_file": True}},
        }, provider_config={
            "main_agent": {"provider": "main"},
            "providers": {"main": {"model": "main", "max_context_tokens": 1000}},
        }))
        return bridge, stdout

    def install_rule(self, bridge, filename, name="rule"):
        destination = bridge.host.sessions.files.path / ".RADE" / f"hookify.{name}.json"
        destination.parent.mkdir(exist_ok=True)
        shutil.copyfile(self.plugin / "examples" / filename, destination)

    def test_native_fixture_validates_and_routes_four_hooks(self):
        errors, registered = validator.validate_plugin(self.plugin)
        self.assertEqual(errors, [])
        self.assertIn("repo-review-kit:check-completion", registered)
        manager = PluginManager.discover(self.root / "plugins")
        self.assertEqual(len(manager.load_hooks()[0]), 4)
        bridge, _ = self.open()
        self.assertIn("hooks", bridge.host.settings.snapshot()["plugins"][0]["components"])

    def test_bridge_skill_child_and_hooks_share_execution_semantics(self):
        self.main = MockProvider([
            calls(ToolCall("skill", "read_skill", {"name": "repo-review-kit:writing-rules"})),
            calls(ToolCall("delegate", "subagent", {"role": "repo-review-kit:conversation-analyzer", "task": "Read sample.txt; supplied excerpt: avoid debug output."})),
            calls(ToolCall("read", "read_file", {"path": "sample.txt"})),
            "Suggested rule",
            "Done",
        ])
        bridge, stdout = self.open()
        (bridge.host.sessions.files.path / "sample.txt").write_text("source")
        bridge.run_scene_task({"turn_id": "review", "scene_input": "scene1_0_2_2.json"})
        messages = emitted(stdout)
        self.assertTrue(any(message["type"] == "scene_task_completed" for message in messages), messages)
        hook_events = [message for message in messages if message["type"] == "hook_completed"]
        parent_id = bridge.host.sessions.session.session_id
        child_ids = {message["session_id"] for message in hook_events} - {parent_id}
        self.assertEqual(len(child_ids), 1)
        self.assertEqual(len(self.main.requests), 5)
        self.assertNotIn("_hook_command", bridge.host.planes.current.catalog.names)
        self.assertTrue(all(tool.name != "_hook_command" for request in self.main.requests for tool in request.tools))
        journals = list((self.root / "runs").rglob("subagents/*/*.jsonl"))
        self.assertEqual(len(journals), 1)
        child_events = [json.loads(line) for line in journals[0].read_text(encoding="utf-8").splitlines()]
        self.assertTrue(any(event["payload"].get("input", {}).get("source") == "delegation" for event in child_events))
        self.assertEqual(len(list((self.root / "runs").rglob("*.jsonl"))), 2)

    def test_rule_edits_apply_next_turn_and_refresh_removes_disabled_hooks(self):
        self.main = MockProvider([
            calls(ToolCall("a", "write_file", {"path": "project/.env", "content": "one"})), "one",
            calls(ToolCall("b", "write_file", {"path": "project/.env", "content": "two", "overwrite": True})), "two",
            "three",
        ])
        bridge, stdout = self.open()
        bridge.run_scene_task({"turn_id": "one", "scene_input": "scene1_0_2_2.json"})
        plane = bridge.host.planes.current
        self.assertEqual((bridge.host.sessions.files.path / "project/.env").read_text(), "one")
        self.install_rule(bridge, "block-sensitive-file.json")
        bridge.run_scene_task({"turn_id": "two", "scene_input": "scene1_0_2_2.json"})
        self.assertIs(bridge.host.planes.current, plane)
        self.assertEqual((bridge.host.sessions.files.path / "project/.env").read_text(), "one")
        self.assertTrue(any(message["type"] == "tool_result" and message["error"] and message["error"]["type"] == "HookDenied" for message in emitted(stdout)))
        manifest = json.loads((self.plugin / "plugin.json").read_text(encoding="utf-8"))
        manifest["enabled"] = False
        (self.plugin / "plugin.json").write_text(json.dumps(manifest), encoding="utf-8")
        bridge.host.refresh_runtime()
        self.assertEqual(bridge.host.planes.current.hooks.definitions, ())
        self.assertNotIn("repo-review-kit:writing-rules", [s.identifier for s in bridge.host.planes.current.skills])

    def test_stop_requires_actual_successful_test_and_resets_between_turns(self):
        self.main = MockProvider([
            "I mention pytest but have not run it.",
            calls(ToolCall("test", "shell", {"command": "python -m unittest"})),
            "Tests passed",
            "Next turn", "Still no tests",
        ])
        bridge, stdout = self.open()
        self.install_rule(bridge, "require-tests.json")
        (bridge.host.sessions.files.path / "test_sample.py").write_text("import unittest\nclass Sample(unittest.TestCase):\n    def test_ok(self): self.assertTrue(True)\n")
        bridge.run_scene_task({"turn_id": "test", "scene_input": "scene1_0_2_2.json"})
        self.assertTrue(any(message["type"] == "scene_task_completed" for message in emitted(stdout)), emitted(stdout))
        bridge.run_scene_task({"turn_id": "next", "scene_input": "scene1_0_2_2.json"})
        failures = [message for message in emitted(stdout) if message["type"] == "scene_task_failed"]
        self.assertEqual(failures[-1]["error"]["type"], "HookRejectedError")

    def test_run_rebinding_loads_definitions_without_turn_state(self):
        self.main = MockProvider(["first", "second"])
        bridge, _ = self.open()
        bridge.run_scene_task({"turn_id": "first", "scene_input": "scene1_0_2_2.json"})
        plane = bridge.host.planes.current
        first = bridge.host.sessions.session
        bridge.host.open_session(session_id="other")
        result = bridge.host.run_scene_task("second", "scene1_0_2_2.json", self.root / "input", self.root / "output")
        self.assertEqual(result.task["status"], "completed")
        self.assertIsNot(bridge.host.planes.current, plane)
        second = bridge.host.sessions.session
        self.assertEqual(len([event for event in first.journal if event.event_type == "hook_finished"]), 2)
        self.assertEqual(len([event for event in second.journal if event.event_type == "hook_finished"]), 2)
