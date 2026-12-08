import json
import sqlite3
import sys
import tempfile
import threading
import time
import unittest
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx
from openai import OpenAI

from tests.bridge_fixtures import BridgeTestCase, emitted, open_session_message

from agent_core import (
    AgentRunResult,
    CacheUsage,
    TokenUsage,
    AssistantMessageDeltaEvent,
    AssistantMessageEvent,
    ModelCompletedEvent,
    CompressionCompletedEvent,
    ContextWindow,
    ContextWindowEvent,
    JsonlSessionStore,
    JobStatusEvent,
    Message,
    LLMResponse,
    PlanManager,
    PlanSnapshot,
    PlanStep,
    ReasoningDeltaEvent,
    Session,
    SessionInUseError,
    ToolBatchStartedEvent,
    ToolCall,
    ToolCallEvent,
    ToolError,
    ToolResult,
    ToolResultEvent,
    UserSteerAppliedEvent,
    TurnControl,
    Workspace,
)
from agent_core.usage import usage_to_dict
from agent_core.session_paths import session_directory
from agent_core.projection import project_context_units
from agent_core.tools.config import ROLE_TOOL_NAMES, TOOL_NAMES
from agent_runtime.host import RuntimeHost
from rade_tasks.memory.summaries import SummaryResult
from agent_runtime.execution_plane import ExecutionPlane
from interfaces.bridge.protocol import (
    attachment_replaced_message,
    decode,
    event_to_message,
    format_timestamp,
    inactive_runtime_state,
    session_ready_message,
    runtime_state_message,
    runtime_failure_to_dict,
)

TOOL_CALL = ToolCall(id="call-1", name="shell", arguments={"command": "ls"})
SECOND_TOOL_CALL = ToolCall(id="call-2", name="shell", arguments={"command": "pwd"})
EVENT_TIME = datetime(2026, 9, 9, 8, 0, tzinfo=timezone.utc)


class ExecutionPlaneTest(unittest.TestCase):
    def test_uses_identity_equality_and_hashing(self) -> None:
        self.assertIs(ExecutionPlane.__eq__, object.__eq__)
        self.assertIs(ExecutionPlane.__hash__, object.__hash__)


class ProtocolTest(unittest.TestCase):
    def test_initial_runtime_state_contract_and_independent_arrays(self) -> None:
        expected = {
            "type": "runtime_state", "phase": "inactive", "turn_id": None,
            "provider": None,
            "context_window": None,
            "cache_usage": None, "jobs": [], "runtime_warnings": [], "plan": None,
        }
        first = inactive_runtime_state()
        self.assertEqual(first, expected)
        first["jobs"].append({"job_id": "other-session"})
        first["runtime_warnings"].append("other-session warning")
        self.assertEqual(inactive_runtime_state(), expected)
        self.assertEqual(runtime_state_message(phase="starting"), {**expected, "phase": "starting"})

    def test_initial_runtime_state_preserves_attachment_context(self) -> None:
        totals = {"input_tokens": 100, "cache_read_tokens": 60}
        state = inactive_runtime_state(
            provider="second", cache_usage=totals, event_sequence=0,
        )
        self.assertEqual(state, {
            **inactive_runtime_state(), "provider": "second",
            "cache_usage": totals, "event_sequence": 0,
        })

    def test_encodes_only_compression_cache_totals(self):
        for totals in (CacheUsage(2000, 800), None):
            with self.subTest(totals=totals):
                self.assertEqual(event_to_message(CompressionCompletedEvent(totals), "t"), {
                    "type": "compression_completed", "turn_id": "t",
                    "cache_usage": {"input_tokens": 2000, "cache_read_tokens": 800} if totals else None,
                })

    def test_invalid_tool_arguments_and_error_are_transmitted_with_the_call(self):
        raw = '{"command" "bad"}'
        call = ToolCall.from_raw_arguments("bad-call", "shell", raw)
        for event, key in (
            (ToolBatchStartedEvent(1, (call,)), "tool_calls"),
            (ToolCallEvent(call, 1, 1), "tool_call"),
        ):
            with self.subTest(key=key):
                message = event_to_message(event, "t")
                payload = message[key][0] if key == "tool_calls" else message[key]
                self.assertEqual(payload["arguments"], raw)
                self.assertEqual(payload["argument_error"]["type"], "invalid_tool_arguments")
                self.assertEqual(payload["id"], call.id)

    def test_runtime_failure_to_dict_includes_details(self) -> None:
        from agent_core import RuntimeErrorInfo

        self.assertEqual(
            runtime_failure_to_dict(
                RuntimeErrorInfo(
                    "ProviderProtocolError",
                    "invalid tool arguments",
                    {"phase": "tool_call_assembly"},
                )
            ),
            {
                "type": "ProviderProtocolError",
                "message": "invalid tool arguments",
                "details": {"phase": "tool_call_assembly"},
            },
        )

    def test_encodes_assistant_delta(self) -> None:
        self.assertEqual(
            event_to_message(
                AssistantMessageDeltaEvent(text="hi", model_call_index=1),
                "t1",
            ),
            {
                "type": "assistant_delta",
                "turn_id": "t1",
                "text": "hi",
                "model_call_index": 1,
            },
        )

    def test_encodes_reasoning_delta(self) -> None:
        self.assertEqual(
            event_to_message(
                ReasoningDeltaEvent(text="thinking", model_call_index=1),
                "t1",
            ),
            {
                "type": "reasoning_delta",
                "turn_id": "t1",
                "text": "thinking",
                "model_call_index": 1,
            },
        )

    def test_encodes_model_completed_usage_including_unreported_usage(self) -> None:
        for usage, expected in (
            (TokenUsage(1000, 20, 1020, 800, None), {
                "input_tokens": 1000, "output_tokens": 20, "total_tokens": 1020,
                "cache_read_tokens": 800, "cache_write_tokens": None,
            }),
            (None, None),
        ):
            with self.subTest(usage=usage):
                self.assertEqual(event_to_message(ModelCompletedEvent(2, usage, CacheUsage(2000, 1500)), "t1"), {
                    "type": "model_completed", "turn_id": "t1", "model_call_index": 2,
                    "usage": expected,
                    "cache_usage": {"input_tokens": 2000, "cache_read_tokens": 1500},
                })

    def test_encodes_context_window(self) -> None:
        self.assertEqual(
            event_to_message(
                ContextWindowEvent(
                    ContextWindow(
                        input_tokens=120,
                        system_prompt_tokens=40,
                        max_input_tokens=900,
                        max_context_tokens=1000,
                        output_reserve_tokens=100,
                        compression_threshold=720,
                        compression_count=2,
                        compression_summary="Current summary",
                    )
                ),
                "t1",
            ),
            {
                "type": "context_window",
                "turn_id": "t1",
                "input_tokens": 120,
                "system_prompt_tokens": 40,
                "max_input_tokens": 900,
                "max_context_tokens": 1000,
                "output_reserve_tokens": 100,
                "compression_threshold": 720,
                "compression_count": 2,
                "compression_summary": "Current summary",
            },
        )

    def test_encodes_assistant_message_with_utc_timestamp(self) -> None:
        message = event_to_message(
            AssistantMessageEvent(
                content="done",
                timestamp_utc=EVENT_TIME,
                model_call_index=2,
            ),
            "t1",
        )
        self.assertEqual(message["type"], "assistant_message")
        self.assertEqual(message["content"], "done")
        self.assertTrue(str(message["timestamp_utc"]).endswith("Z"))

    def test_encodes_tool_call_events(self) -> None:
        self.assertEqual(
            event_to_message(
                ToolBatchStartedEvent(
                    model_call_index=1,
                    tool_calls=(TOOL_CALL,),
                ),
                "t1",
            )["tool_calls"],
            [{"id": "call-1", "name": "shell", "arguments": {"command": "ls"}}],
        )
        self.assertEqual(
            event_to_message(
                ToolCallEvent(
                    tool_call=TOOL_CALL,
                    tool_index=1,
                    tool_count=2,
                ),
                "t1",
            )["tool_count"],
            2,
        )

    def test_tool_result_reports_status_without_output(self) -> None:
        message = event_to_message(
            ToolResultEvent(
                tool_result=ToolResult(
                    tool_call_id="call-1",
                    name="shell",
                    output={"stdout": "x" * 5000},
                ),
                tool_index=1,
                tool_count=1,
            ),
            "t1",
        )
        self.assertTrue(message["ok"])
        self.assertIsNone(message["error"])
        # Output can be large and is offloaded to session artifacts.
        self.assertNotIn("output", message)

    def test_encodes_applied_user_steering(self) -> None:
        message = event_to_message(
            UserSteerAppliedEvent(
                steer_id="s1",
                text="check tests first",
                timestamp_utc=EVENT_TIME,
            ),
            "t1",
        )
        self.assertEqual(message["type"], "user_steer_applied")
        self.assertEqual(message["steer_id"], "s1")
        self.assertEqual(message["text"], "check tests first")

    def test_encodes_background_job_status(self) -> None:
        self.assertEqual(
            event_to_message(
                JobStatusEvent("job-1", "shell", "running", {"command": "npm test"}), "t1"
            ),
            {
                "type": "job_status",
                "turn_id": "t1",
                "job_id": "job-1",
                "kind": "shell",
                "status": "running",
                "details": {"command": "npm test"},
            },
        )

    def test_tool_result_reports_error(self) -> None:
        message = event_to_message(
            ToolResultEvent(
                tool_result=ToolResult(
                    tool_call_id="call-1",
                    name="shell",
                    error=ToolError(type="PermissionError", message="denied"),
                ),
                tool_index=1,
                tool_count=1,
            ),
            "t1",
        )
        self.assertFalse(message["ok"])
        self.assertEqual(
            message["error"],
            {"type": "PermissionError", "message": "denied"},
        )

    def test_tool_result_preserves_partial_patch_failure_details(self) -> None:
        details = {
            "completed": [{"path": "a.txt", "operation": "updated"}],
            "failed": {"path": "b.txt", "operation": "updated"},
            "pending": [],
        }
        message = event_to_message(ToolResultEvent(
            tool_result=ToolResult("patch", "apply_patch", error=ToolError(
                "PatchApplyError", "locked", details,
            )),
            tool_index=1, tool_count=1,
        ), "t1")
        self.assertFalse(message["ok"])
        self.assertEqual(message["error"]["details"], details)

    def test_usage_to_dict(self) -> None:
        self.assertIsNone(usage_to_dict(None))
        self.assertEqual(
            usage_to_dict(
                TokenUsage(1, 2, 3, 0, None)
            ),
            {"input_tokens": 1, "output_tokens": 2, "total_tokens": 3,
             "cache_read_tokens": 0, "cache_write_tokens": None},
        )

    def test_session_ready_message_describes_the_control_plane(self) -> None:
        self.assertEqual(
            session_ready_message(
                session_id="s1",
                provider="test",
                model="test/model",
                resumed=False,
                message_count=0,
            ),
            {
                "type": "session_ready",
                "protocol_version": 11,
                "session_id": "s1",
                "provider": "test",
                "model": "test/model",
                "resumed": False,
                "message_count": 0,
            },
        )

    def test_runtime_state_message_restores_gui_attachment_state(self) -> None:
        self.assertEqual(
            runtime_state_message(
                cache_usage=None,
                phase="running",
                turn_id="t1",
                provider="second",
                context_window={"input_tokens": 120},
                event_sequence=12,
                jobs=[{"job_id": "j1", "kind": "shell", "status": "running"}],
                plan=PlanSnapshot(
                    "plan-1",
                    "Ship plan support",
                    2,
                    (PlanStep("verify", "Verify", "in_progress"),),
                ),
            ),
            {
                "type": "runtime_state",
                "phase": "running",
                "turn_id": "t1",
                "provider": "second",
                "context_window": {"input_tokens": 120},
                "cache_usage": None,
                "event_sequence": 12,
                "jobs": [{"job_id": "j1", "kind": "shell", "status": "running"}],
                "runtime_warnings": [],
                "plan": {
                    "plan_id": "plan-1",
                    "goal": "Ship plan support",
                    "revision": 2,
                    "steps": [
                        {
                            "id": "verify",
                            "title": "Verify",
                            "status": "in_progress",
                        }
                    ],
                },
            },
        )

    def test_attachment_replaced_message_preserves_runtime_state(self) -> None:
        self.assertEqual(
            attachment_replaced_message(phase="running"),
            {"type": "attachment_replaced", "phase": "running"},
        )

    def test_format_timestamp_normalizes_to_utc(self) -> None:
        self.assertEqual(
            format_timestamp(EVENT_TIME),
            "2026-09-09T08:00:00.000000Z",
        )

    def test_decode_rejects_non_object_and_untyped_messages(self) -> None:
        with self.assertRaises(ValueError):
            decode("[1, 2]")
        with self.assertRaises(ValueError):
            decode('{"text": "hello"}')


class IsolatedBridgeTest(BridgeTestCase):
    def test_unopened_snapshot_preserves_failure_phase_and_warnings(self) -> None:
        bridge, stdout = self.make_bridge([])
        bridge._emit_runtime_state("failed", runtime_warnings=("Unavailable",))
        state = emitted(stdout)[-1]
        self.assertEqual(state["phase"], "failed")
        self.assertEqual(state["runtime_warnings"], ["Unavailable"])

    def test_bridges_own_distinct_configuration(self) -> None:
        first, _ = self.make_bridge([])
        second, _ = self.make_bridge([])
        self.assertNotEqual(first.host.config_directory, second.host.config_directory)
        for bridge in (first, second):
            self.assertTrue(bridge.host.config_directory.is_dir())


class DirectExecutionTest(BridgeTestCase):
    def test_file_writers_execute_in_a_new_session(self) -> None:
        from tests.file_write_fixtures import write_call

        for name in ("apply_patch", "edit_file", "write_file"):
            with self.subTest(tool=name):
                root = Path(self.enterContext(tempfile.TemporaryDirectory()))
                bridge, _ = self.make_bridge([], root)
                bridge.open_session(open_session_message(root, agent_config={
                    "max_same_tool_calls": 5,
                    "output_reserve_tokens": 100,
                    "main_agent": {"tools": {name: True}},
                }))
                plane = bridge.host.planes.ensure(bridge.host.sessions)

                target = bridge.host.sessions.files.path / "file.txt"
                target.write_bytes(b"old\n")
                result = plane.agent._tools.execute(write_call(name))

                self.assertIsNone(result.error)
                self.assertEqual(target.read_bytes(), b"new\n")

    def test_shell_uses_run_files_as_cwd_and_can_write_outside_it(self) -> None:
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        bridge, _ = self.make_bridge([], root)
        bridge.open_session(open_session_message(root, agent_config={
            "max_same_tool_calls": 5,
            "output_reserve_tokens": 100,
            "main_agent": {"tools": {"shell": True}},
        }))
        plane = bridge.host.planes.ensure(bridge.host.sessions)
        command = (
            "Set-Content -NoNewline -LiteralPath ../outside.txt -Value host"
            if sys.platform == "win32"
            else "printf host > ../outside.txt"
        )

        result = plane.agent._tools.execute(ToolCall("host", "shell", {"command": command}))

        self.assertIsNone(result.error)
        self.assertEqual(result.output["exit_code"], 0, result.output)
        self.assertEqual((bridge.host.sessions.files.path.parent / "outside.txt").read_text(encoding="utf-8"), "host")


class BridgeConfigurationTest(BridgeTestCase):
    def test_bridge_changes_session_configuration_without_initializing_runtime(self) -> None:
        directory = self.enterContext(tempfile.TemporaryDirectory())
        root = Path(directory)


        bridge, stdout = self.make_bridge([], root)
        bridge.open_session(open_session_message(root, session_id="s"))

        bridge._set_provider({"type": "provider_set", "provider": "second"})
        self.assertIsNone(bridge.host.planes.current)
        self.assertEqual(
            JsonlSessionStore(root / "runs").provider_for("s"),
            "second",
        )
        self.assertEqual(
            [message["type"] for message in emitted(stdout)[-2:]],
            ["provider_changed", "runtime_state"],
        )

    def test_provider_change_closes_the_execution_plane_once(self) -> None:
        directory = self.enterContext(tempfile.TemporaryDirectory())
        root = Path(directory)
        bridge, _ = self.make_bridge([], root)
        bridge.open_session(open_session_message(root, session_id="s"))
        plane = bridge.host.planes.ensure(bridge.host.sessions)

        with (
            patch.object(
                plane.jobs,
                "close",
                wraps=plane.jobs.close,
            ) as close_jobs,
            patch.object(
                plane.mcp,
                "close",
                wraps=plane.mcp.close,
            ) as close_mcp,
        ):
            bridge._set_provider(
                {"type": "provider_set", "provider": "second"}
            )

        self.assertIsNone(bridge.host.planes.current)
        close_jobs.assert_called_once_with()
        close_mcp.assert_called_once_with()

class BridgeInteractionTest(BridgeTestCase):
    def test_runtime_state_contains_only_the_jobs_that_are_running(self) -> None:
        directory = self.enterContext(tempfile.TemporaryDirectory())
        bridge, stdout = self.make_bridge([], Path(directory))
        bridge.open_session(
            open_session_message(Path(directory), session_id="s")
        )
        bridge._emit_agent_event(JobStatusEvent("j1", "shell", "running", {"command": "npm test"}), "t1")
        bridge._emit_agent_event(JobStatusEvent("j2", "subagent", "running", {"role": "researcher", "task": "inspect"}), "t1")
        bridge._emit_runtime_state("running")
        self.assertEqual(emitted(stdout)[-1]["jobs"][1]["details"],
                         {"role": "researcher", "task": "inspect"})
        bridge._emit_agent_event(JobStatusEvent("j2", "subagent", "completed", {"role": "researcher", "task": "inspect"}), "t1")
        bridge._emit_runtime_state("running")

        self.assertEqual(
            emitted(stdout)[-1]["jobs"],
            [{"job_id": "j1", "kind": "shell", "status": "running", "details": {"command": "npm test"}}],
        )


    def test_routes_cancel_for_a_turn_queued_before_run_turn(self) -> None:
        bridge, stdout = self.make_bridge(
            [
                '{"type": "scene_task_start", "turn_id": "t1", "scene_input": "scene1_0_2_2.json"}',
                '{"type": "cancel", "turn_id": "t1"}',
            ]
        )

        message = bridge.read_message()
        assert message is not None
        bridge._reader.join(2)
        self.assertFalse(bridge._reader.is_alive())

        self.assertIn("t1", bridge.host.scene_tasks._pending_cancels)
        self.assertIn(
            ("scene_task_received", "t1"),
            [
                (event["type"], event.get("turn_id"))
                for event in emitted(stdout)
            ],
        )


class BridgeCancellationTest(BridgeTestCase):
    def test_input_cancels_a_worker_turn(self) -> None:
        for command in ('{"type":"cancel","turn_id":"t1"}',
                        '{"type":"shutdown"}', None):
            with self.subTest(command=command):
                bridge, _ = self.make_bridge([command] if command is not None else [])
                results = []
                errors = []
                agent_entered = threading.Event()

                class WaitingAgent:
                    def run(self, *args, **kwargs):
                        agent_entered.set()
                        bridge._start_reader()
                        bridge._reader.join(2)
                        kwargs["turn_control"].raise_if_cancelled()
                        raise AssertionError("turn should have been cancelled")

                def run():
                    try:
                        root = bridge.host.config_directory
                        bridge.open_session(open_session_message(root))
                        plane = bridge.host.planes.ensure(bridge.host.sessions)
                        plane.agent = WaitingAgent()
                        results.append(bridge.host.run_scene_task(
                            "t1", "scene1_0_2_2.json", root / "input", root / "output",
                        ))
                    except BaseException as error:
                        errors.append(error)

                thread = threading.Thread(target=run, daemon=True)
                thread.start()
                try:
                    # Check cancellation latency after scene/bootstrap work has finished.
                    self.assertTrue(agent_entered.wait(10))
                    thread.join(3)
                    self.assertFalse(thread.is_alive())
                    self.assertEqual(errors, [])
                    self.assertEqual([result.task["status"] for result in results], ["cancelled"])
                finally:
                    bridge.close()
                    thread.join(3)


    def test_cancel_is_scoped_to_its_turn_and_bridge(self) -> None:
        first, _ = self.make_bridge([])
        second, _ = self.make_bridge([])
        try:
            for bridge in (first, second):
                bridge.host.scene_tasks.turn_id = "t1"
                bridge.host.scene_tasks.control = TurnControl()
            with patch.object(first, "_start_reader"), patch.object(second, "_start_reader"):
                first.host.scene_tasks.enqueue("queued")
                first.submit({"type": "cancel", "turn_id": "queued"})
                first.submit({"type": "cancel", "turn_id": "stale"})
                self.assertFalse(first.host.scene_tasks.control.cancelled)
                first.submit({"type": "cancel", "turn_id": "t1"})
                self.assertTrue(first.host.scene_tasks.control.cancelled)
                self.assertFalse(second.host.scene_tasks.control.cancelled)
        finally:
            first.close()
            second.close()


class BridgeServeTest(BridgeTestCase):
    def test_lists_runs_without_changing_the_open_session(self) -> None:
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        store = JsonlSessionStore(root / "runs")
        for session_id in ("first", "second"):
            session = Session(session_id)
            session.add_item("user", session_id)
            store.append_events(session_id, session.journal)
        opening = open_session_message(root, session_id="first")
        bridge, output = self.make_bridge([
            json.dumps(opening),
            json.dumps({"type": "list_sessions"}),
            json.dumps({"type": "shutdown"}),
        ], root)
        bridge.serve()
        messages = emitted(output)
        self.assertEqual(messages[-1]["sessions"], store.list_sessions())
        self.assertEqual(bridge.host.sessions.session.session_id, "first")

    def test_rejects_turn_before_open_session(self) -> None:
        bridge, _ = self.make_bridge(
            ['{"type": "scene_task_start", "turn_id": "t1", "scene_input": "scene1_0_2_2.json"}']
        )
        with self.assertRaises(SystemExit):
            bridge.serve()

    def test_reports_malformed_input_as_fatal(self) -> None:
        bridge, stdout = self.make_bridge(["not json"])
        with self.assertRaises(SystemExit):
            bridge.serve()
        self.assertEqual(emitted(stdout)[0]["type"], "fatal")

    def test_answers_the_saved_runs_and_the_stored_conversation(
        self,
    ) -> None:
        directory = self.enterContext(tempfile.TemporaryDirectory())
        root = Path(directory)
        store = JsonlSessionStore(root / "runs")
        session = Session("saved")
        session.begin_turn("t")
        session.add_item("user", "hello there")
        session.add_item("assistant", "hi")
        session.finish_turn("completed")

        store.append_events(
            session.session_id, session.journal
        )

        bridge, stdout = self.make_bridge(
            [
                json.dumps(open_session_message(root, session_id="saved")),
                '{"type": "load_session"}',
                '{"type": "list_sessions"}',
                '{"type": "shutdown"}',
            ],
            root,
        )
        bridge.serve()

        messages = emitted(stdout)
        loaded = next(
            message
            for message in messages
            if message["type"] == "session_items"
        )
        self.assertEqual(
            [item["content"] for item in loaded["items"]],
            ["hello there", "hi"],
        )
        listed = next(
            message
            for message in messages
            if message["type"] == "sessions_listed"
        )
        self.assertEqual(
            listed["sessions"],
            [{
                "session_id": "saved", "input_preview": "hello there",
                "started_at": session.journal[0].timestamp_utc.isoformat().replace("+00:00", "Z"),
            }],
        )

    def test_answers_settings_requests_without_starting_runtime(self) -> None:
        directory = self.enterContext(tempfile.TemporaryDirectory())
        root = Path(directory)
        bridge, stdout = self.make_bridge(
            [
                json.dumps(open_session_message(root, session_id="empty")),
                '{"type": "settings_get", "request_id": "settings-1"}',
                '{"type": "shutdown"}',
            ],
            root,
        )

        bridge.serve()

        snapshot = next(message for message in emitted(stdout) if message["type"] == "settings_snapshot")
        self.assertEqual(snapshot["request_id"], "settings-1")
        self.assertEqual(snapshot["settings"]["default_provider"], "first")
        self.assertIsNone(bridge.host.planes.current)


class ScriptedAgent:
    """Stands in for the agent loop: it edits the session, then stops."""

    def __init__(
        self,
        session: Session,
        tail: tuple[Message, ...] = (),
        error: BaseException | None = None,
    ) -> None:
        self._session = session
        self._tail = tail
        self._error = error

    def run(
        self,
        user_input: str,
        on_event: object = None,
        turn_id: str | None = None,
        turn_control: TurnControl | None = None,
        input_source: str = "user",
        *, tools=None, runtime_context=None,
    ) -> None:
        self._session.begin_turn(turn_id)
        self._session.add_item("user", user_input)
        for item in self._tail:
            self._session.add_item(
                item.role, item.content, item.timestamp_utc, item.tool_calls,
                item.tool_call_id, item.reasoning, origin=item.origin,
            )
        if self._error is not None:
            if isinstance(self._error, Exception):
                self._session.finish_turn("failed", turn_id)
            raise self._error


class FailingAgent:
    """Stands in for a provider that fails before the agent loop runs."""

    def __init__(self, session: Session) -> None:
        self._session = session

    def run(
        self,
        user_input: str,
        on_event: object = None,
        turn_id: str | None = None,
        turn_control: TurnControl | None = None,
        input_source: str = "user",
        *, tools=None, runtime_context=None,
    ) -> None:
        # A provider can fail only after the Runtime has durably opened a turn.
        self._session.begin_turn(turn_id)
        self._session.finish_turn("failed", turn_id)
        raise ValueError("provider refused the request")


class SuccessfulAgent:
    def __init__(self, session: Session) -> None:
        self._session = session

    def run(
        self,
        user_input: str,
        on_event: object = None,
        turn_id: str | None = None,
        turn_control: TurnControl | None = None,
        input_source: str = "user",
        *, tools=None, runtime_context=None,
    ) -> object:
        self._session.begin_turn(turn_id)
        self._session.add_item("user", user_input)
        self._session.add_item("assistant", "done")
        self._session.finish_turn("completed", turn_id)
        return AgentRunResult("done")


class InterruptedTurnTest(BridgeTestCase):
    """A turn keeps the transcript it produced before it ended early."""

    def setUp(self) -> None:
        # These tests exercise model and transport behavior beyond optimality.
        self.enterContext(patch("agent_runtime.scene_task_runner.upper_bound", return_value={"value": 100.0}))
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.bridge, self.stdout = self.make_bridge([], self.root)
        self.bridge.open_session(open_session_message(self.root))
        self.session_id = next(
            message["session_id"]
            for message in emitted(self.stdout)
            if message["type"] == "session_ready"
        )
        self.store = JsonlSessionStore(self.root / "runs")
        session = self.bridge.host.sessions.session
        assert session is not None
        self.session = session

    def start_turn(self, agent: object) -> None:
        plane = self.bridge.host.planes.ensure(self.bridge.host.sessions)
        plane.agent = agent
        self.bridge.run_scene_task({"turn_id": "t1", "scene_input": "scene1_0_2_2.json"})

    def stored_items(self) -> list[Message]:
        return self.store.load(self.session_id).items

    def test_checkpoints_bind_transcript_to_the_bridge_event_cursor(self) -> None:
        plane = self.bridge.host.planes.ensure(self.bridge.host.sessions)
        plane.agent = SuccessfulAgent(self.session)
        for turn_id in ("t1", "t2"):
            self.bridge.run_scene_task({"turn_id": turn_id, "scene_input": "scene1_0_2_2.json"})
        messages = emitted(self.stdout)
        self.assertEqual(
            [message["event_sequence"] for message in messages],
            list(range(1, len(messages) + 1)),
        )
        first, second = [message for message in messages if message["type"] == "scene_task_completed"]
        for message in (first, second):
            self.assertEqual(message["transcript"]["event_sequence"], message["event_sequence"])
            self.assertEqual(message["runtime"]["phase"], "idle")
            self.assertIsNone(message["runtime"]["turn_id"])
        self.assertEqual([json.loads(item["content"])["filename"] if item["role"] == "user" else item["content"]
                          for item in second["transcript"]["items"]],
                         ["scene1_0_2_2.json", "done", "scene1_0_2_2.json", "done"])
        self.bridge.emit("fatal", error={"type": "TestError", "message": "failed", "details": {}})
        fatal = emitted(self.stdout)[-1]
        self.assertEqual(fatal["resume_after"], second["event_sequence"])
        self.assertNotIn("transcript", fatal)
        self.assertEqual(fatal["runtime"]["phase"], "failed")

    def test_turn_completed_preserves_cache_usage_from_the_model_call(self) -> None:
        self.session.begin_turn("previous")
        self.session.model_completed(1, usage=TokenUsage(100, 10, 110, 50, None),
                                     has_tool_calls=False)
        self.session.finish_turn("completed")
        plane = self.bridge.host.planes.ensure(self.bridge.host.sessions)
        emit = self.bridge.emit

        def check_model_completion(type, **fields):
            if type == "model_completed":
                self.assertEqual(self.session.turns[self.bridge.host.scene_tasks.task_id].status, "running")
                self.assertFalse(any(message["type"] == "scene_task_completed" for message in emitted(self.stdout)))
                self.assertEqual(self.session.journal[-1].event_type, "model_completed")
            emit(type, **fields)

        with (
            patch.object(self.bridge, "emit", side_effect=check_model_completion),
            patch.object(plane.provider, "count_input_tokens", return_value=1),
            patch.object(plane.provider, "stream_cancellable", return_value=LLMResponse(
                content="done", usage=TokenUsage(1000, 20, 1020, 800, None),
            )),
        ):
            self.bridge.run_scene_task({"turn_id": "t1", "scene_input": "scene1_0_2_2.json"})

        message = emitted(self.stdout)[-1]
        self.assertEqual(message["type"], "scene_task_completed")
        self.assertEqual(message["usage"], {
            "input_tokens": 1000, "output_tokens": 20, "total_tokens": 1020,
            "cache_read_tokens": 800, "cache_write_tokens": None,
        })
        stored = self.store.load(self.session_id)
        call = [event for event in stored.journal if event.event_type == "model_completed"][-1]
        self.assertEqual(call.payload["usage"], message["usage"])
        completed = [item for item in emitted(self.stdout) if item["type"] == "model_completed"]
        self.assertEqual(len(completed), 1)
        self.assertEqual(completed[0]["turn_id"], "t1")
        self.assertEqual(completed[0]["model_call_index"], 1)
        self.assertEqual(completed[0]["usage"], message["usage"])
        totals = {"input_tokens": 1100, "cache_read_tokens": 850}
        self.assertEqual(completed[0]["cache_usage"], totals)
        self.assertEqual(completed[0]["runtime"]["cache_usage"], totals)
        self.assertLess(completed[0]["event_sequence"], message["event_sequence"])
        self.bridge.open_session({"session_id": self.session_id})
        self.assertEqual(emitted(self.stdout)[-1]["cache_usage"], totals)

    def test_running_checkpoint_contains_new_user_input_and_prior_turns(self) -> None:
        plane = self.bridge.host.planes.ensure(self.bridge.host.sessions)
        plane.agent = SuccessfulAgent(self.session)
        self.bridge.run_scene_task({"turn_id": "t1", "scene_input": "scene1_0_2_2.json"})
        previous_cursor = emitted(self.stdout)[-1]["event_sequence"]
        session = self.session

        class StreamingAgent:
            def run(self, text, *, turn_id, on_event, **kwargs):
                session.begin_turn(turn_id)
                session.add_item("user", text)
                on_event(ContextWindowEvent(plane.context_window))
                on_event(AssistantMessageDeltaEvent("partial", 1))
                session.add_item("assistant", "done")
                session.finish_turn("completed", turn_id)
                return AgentRunResult("done")

        plane.agent = StreamingAgent()
        self.bridge.run_scene_task({"turn_id": "t2", "scene_input": "scene1_0_2_2.json"})
        messages = emitted(self.stdout)
        context = next(message for message in messages if message["type"] == "context_window")
        self.assertGreater(context["transcript"]["event_sequence"], previous_cursor)
        self.assertEqual(context["runtime"]["phase"], "running")
        self.assertEqual([json.loads(item["content"])["filename"] if item["role"] == "user" else item["content"]
                          for item in context["transcript"]["items"]],
                         ["scene1_0_2_2.json", "done", "scene1_0_2_2.json"])
        delta = next(message for message in messages if message["type"] == "assistant_delta")
        self.assertNotIn("transcript", delta)
        self.assertGreater(delta["event_sequence"], context["event_sequence"])

    def test_scene_features_are_passed_as_user_text(self) -> None:
        plane = self.bridge.host.planes.ensure(self.bridge.host.sessions)
        text = '\ufeff{"P":[[0.6,0],[0.2,0.8],[0,0]],"v":[10,25]}'
        input_directory = self.root / "input"
        input_directory.mkdir(exist_ok=True)
        (input_directory / "scene1_0_3_2.json").write_bytes(text.encode("utf-8"))
        (input_directory / "scene1_1_2_2.json").write_text('{"P":[[0.1]],"v":[10,25]}', encoding="utf-8")
        with (
            patch.object(plane.provider, "count_input_tokens", return_value=1),
            patch.object(
                plane.provider, "stream_cancellable", return_value=LLMResponse(content="Loaded")
            ) as stream,
        ):
            self.bridge.run_scene_task({
                "turn_id": "json",
                "scene_input": "scene1_0_3_2.json",
            })
            self.bridge.run_scene_task({"turn_id": "outside", "scene_input": "../input/scene1_0_3_2.json"})
            self.bridge.run_scene_task({
                "turn_id": "invalid",
                "scene_input": "scene1_1_2_2.json",
            })

        self.assertEqual(stream.call_count, 1)
        request = stream.call_args_list[0].args[0]
        user_message, = (message for message in request.messages if message.role == "user")
        self.assertIsInstance(user_message.content, str)
        features = json.loads(user_message.content)
        self.assertEqual(set(features), {"filename", "source_path", "T", "W", "P", "V", "mode", "baseline", "initial_fast", "search", "strategies", "objective"})
        self.assertEqual(features["filename"], "scene1_0_3_2.json")
        self.assertEqual(features["T"]["count"], 2)
        self.assertEqual(features["W"]["count"], 3)
        self.assertEqual(features["P"]["positive_fraction"], 0.5)
        self.assertAlmostEqual(features["P"]["positive_probability_mean"], 1.6 / 3, places=6)
        self.assertEqual(features["V"]["total_value"], 35)
        self.assertEqual(features["V"]["top_10_percent_value_share"], 0.714286)
        source = self.bridge.host.sessions.files.path / features["source_path"]
        self.assertEqual(source.read_bytes(), text.encode("utf-8"))
        certificate = self.bridge.host.sessions.files.path / features["search"]["upper_bound"]["certificate_ref"]
        self.assertEqual(set(source.parent.iterdir()), {source, certificate})
        self.assertEqual(json.loads(certificate.read_text())["value"], 100.0)
        messages = emitted(self.stdout)
        self.assertTrue(any(event["type"] == "scene_task_failed" and event["turn_id"] == "outside" for event in messages))
        completed = next(event for event in messages if event["type"] == "scene_task_completed")
        item = next(item for item in completed["transcript"]["items"] if item["role"] == "user")
        self.assertEqual(item["content"], user_message.content)
        self.assertEqual(messages[-1]["type"], "scene_task_failed")
        self.assertEqual(messages[-1]["turn_id"], "invalid")
        self.assertIn("must be an array of length 2", messages[-1]["error"]["message"])
        summary, = self.store.list_sessions()
        self.assertIn("scene1_0_3_2.json", summary["input_preview"])
        self.assertEqual(
            summary["started_at"],
            self.session.journal[0].timestamp_utc.isoformat().replace("+00:00", "Z"),
        )

    def test_scene_tool_queries_only_the_current_scene_snapshot(self) -> None:
        plane = self.bridge.host.planes.ensure(self.bridge.host.sessions)
        input_directory = self.root / "input"
        input_directory.mkdir(exist_ok=True)
        first = input_directory / "scene1_0_2_2.json"
        first.write_text('{"P":[[0.6,0],[0.2,0.8]],"v":[10,25]}', encoding="utf-8")
        (input_directory / "scene1_1_1_2.json").write_text(
            '{"P":[[0,1]],"v":[30,40]}', encoding="utf-8",
        )
        replies = iter((
            LLMResponse(content=None, tool_calls=(
                ToolCall("task", "query_scene", {"statistic": "task", "index": 0}),
                ToolCall("histogram", "query_scene", {"statistic": "task_candidate_histogram"}),
            )),
            LLMResponse(content="First scene queried"),
            LLMResponse(content=None, tool_calls=(
                ToolCall("worker", "query_scene", {"statistic": "worker", "index": 0}),
            )),
            LLMResponse(content="Second scene queried"),
        ))
        requests = []

        def respond(request, *_):
            if not request.tools:
                return LLMResponse('{"memories":[]}')
            requests.append(request)
            if len(requests) == 1:
                first.unlink()
            return next(replies)

        with (
            patch.object(plane.provider, "count_input_tokens", return_value=1),
            patch.object(plane.provider, "stream_cancellable", side_effect=respond),
        ):
            self.bridge.run_scene_task({"turn_id": "one", "scene_input": "scene1_0_2_2.json"})
            self.bridge.run_scene_task({"turn_id": "two", "scene_input": "scene1_1_1_2.json"})

        self.assertEqual(len(requests), 4)
        for request in requests:
            self.assertIn("query_scene", {tool.name for tool in request.tools})
        results = {
            item.tool_call_id: json.loads(item.content)["output"]
            for item in self.stored_items() if item.role == "tool"
        }
        self.assertEqual(results, {
            "task": {
                "statistic": "task",
                "value": {"value": 10, "candidate_count": 2, "best_probability": 0.6},
            },
            "histogram": {"statistic": "task_candidate_histogram", "value": {"1": 1, "2": 1}},
            "worker": {
                "statistic": "worker",
                "value": {"candidate_count": 1, "best_probability": 1},
            },
        })

    def test_compression_cache_usage_is_persisted_pushed_and_restored(self) -> None:
        plane = self.bridge.host.planes.ensure(self.bridge.host.sessions)
        for index in range(8):
            self.session.add_item("user", f"request {index}")
            self.session.add_item("assistant", f"answer {index}")
        emit = self.bridge.emit

        def check_completion(type, **fields):
            if type == "compression_completed":
                self.assertEqual(self.session.turns[self.bridge.host.scene_tasks.task_id].status, "running")
                stored = self.store.load(self.session_id, recover=False)
                self.assertEqual(stored.journal[-1].event_type, "compression_completed")
                self.assertEqual(stored.journal[-1].payload["attempt"], len([
                    message for message in emitted(self.stdout) if message["type"] == "compression_completed"
                ]) + 1)
                self.assertEqual(stored.journal[-1].payload["model"], "openai/first")
                self.assertFalse(any(message["type"] == "model_completed" for message in emitted(self.stdout)))
            emit(type, **fields)

        with (
            patch.object(self.bridge, "emit", side_effect=check_completion),
            patch.object(plane.provider, "count_input_tokens", side_effect=lambda _request:
                         800 if self.session.archived_summary is None else 1),
            patch.object(plane.provider, "stream_cancellable", side_effect=[
                LLMResponse(content="invalid checkpoint", usage=TokenUsage(800, 20, 820, 600, None)),
                LLMResponse(content="- [durable] Prior work.", usage=TokenUsage(800, 30, 830, 700, None)),
                LLMResponse(content="done", usage=TokenUsage(100, 10, 110, 50, None)),
            ]),
        ):
            self.bridge.run_scene_task({"turn_id": "t1", "scene_input": "scene1_0_2_2.json"})

        attempts = [message for message in emitted(self.stdout) if message["type"] == "compression_completed"]
        self.assertEqual(len(attempts), 2)
        for message, totals in zip(attempts, (
            {"input_tokens": 800, "cache_read_tokens": 600},
            {"input_tokens": 1600, "cache_read_tokens": 1300},
        )):
            self.assertEqual(message["cache_usage"], totals)
            self.assertEqual(message["runtime"]["cache_usage"], totals)
            self.assertNotIn("model_call_index", message)
        stored = self.store.load(self.session_id)
        calls = [event.payload for event in stored.journal if event.event_type == "compression_completed"]
        self.assertEqual([(call["attempt"], call["status"]) for call in calls],
                         [(1, "invalid_response"), (2, "completed")])
        self.assertEqual(stored.cache_usage, CacheUsage(1700, 1350))
        completed = emitted(self.stdout)[-1]
        self.assertEqual(completed["type"], "scene_task_completed")
        self.assertEqual(completed["usage"]["input_tokens"], 100)
        self.bridge.open_session({"session_id": self.session_id})
        self.assertEqual(emitted(self.stdout)[-1]["cache_usage"],
                         {"input_tokens": 1700, "cache_read_tokens": 1350})

    def test_stores_a_cancelled_turn(self) -> None:
        plane = self.bridge.host.planes.ensure(self.bridge.host.sessions)
        summarize = self.enterContext(patch.object(plane.scene_memory, "summarize"))
        plane.agent = ScriptedAgent(
            self.session,
            tail=(Message(role="assistant", content="half an answer"),),
            error=KeyboardInterrupt(),
        )
        self.bridge.run_scene_task({"turn_id": "t1", "scene_input": "scene1_0_2_2.json"})

        messages = emitted(self.stdout)
        self.assertEqual(messages[-2]["type"], "runtime_state")
        self.assertEqual(messages[-2]["phase"], "idle")
        self.assertEqual(messages[-1]["type"], "scene_task_cancelled")
        summarize.assert_not_called()
        self.assertEqual(
            [json.loads(message.content)["filename"] if message.role == "user" else message.content
             for message in self.stored_items()],
            ["scene1_0_2_2.json", "half an answer"],
        )

    def test_summarizes_scene_evidence_only_after_successful_export(self) -> None:
        plane = self.bridge.host.planes.ensure(self.bridge.host.sessions)
        plane.agent = SuccessfulAgent(self.session)
        with (
            patch.object(plane.provider, "count_input_tokens", return_value=1),
            patch.object(plane.provider, "stream_cancellable", return_value=LLMResponse('{"memories":[]}')),
        ):
            self.bridge.run_scene_task({"turn_id": "t1", "scene_input": "scene1_0_2_2.json"})
        with closing(sqlite3.connect(self.root / "knowledge.sqlite3")) as db:
            self.assertEqual(db.execute("SELECT status FROM summary_runs").fetchone()[0], "completed")
            self.assertEqual(db.execute("SELECT status FROM scene_runs").fetchone()[0], "completed")
            self.assertEqual(db.execute("SELECT COUNT(*) FROM raw_documents WHERE document_type = 'final_result'").fetchone()[0], 1)
        messages = emitted(self.stdout)
        self.assertEqual(messages[-2]["type"], "runtime_state")
        self.assertEqual(messages[-2]["phase"], "idle")
        self.assertEqual(messages[-1]["type"], "scene_task_completed")

    def test_export_failure_does_not_report_an_existing_output_as_complete(self) -> None:
        plane = self.bridge.host.planes.ensure(self.bridge.host.sessions)
        plane.agent = SuccessfulAgent(self.session)
        output = self.root / "output" / "rethink" / "scene1_0_2_2.json"
        output.parent.mkdir(parents=True)
        output.write_text('{"results": [1, 1]}', encoding="utf-8")

        with patch("agent_runtime.scene_task_runner.atomic_write_bytes", side_effect=OSError("disk full")):
            self.bridge.run_scene_task({"turn_id": "t1", "scene_input": "scene1_0_2_2.json"})

        terminal = emitted(self.stdout)[-1]
        self.assertEqual(terminal["type"], "scene_task_failed")
        self.assertEqual(terminal["error"]["message"], "disk full")
        self.assertEqual(json.loads(output.read_text(encoding="utf-8")), {"results": [1, 1]})
        self.assertNotIn("output_path", terminal["task"])
        self.assertEqual(self.store.load(self.session_id).journal[-1].payload, terminal["task"])

    def test_scene_task_budget_exhaustion_is_persisted(self) -> None:
        config_path = self.root / "agent_config.json"
        config = json.loads(config_path.read_text(encoding="utf-8"))
        config["scene_task"] = {"budget_seconds": 5}
        config_path.write_text(json.dumps(config), encoding="utf-8")
        plane = self.bridge.host.planes.ensure(self.bridge.host.sessions)
        requested, release = threading.Event(), threading.Event()
        clock_start = time.monotonic()

        def clock():
            return clock_start + (5 if requested.is_set() else 0)

        def handle(_request):
            requested.set()
            release.wait(5)
            return httpx.Response(500)

        def client(**kwargs):
            kwargs.pop("http_client").close()
            # A retried 500 would stretch the wall-clock guard without adding coverage.
            kwargs["max_retries"] = 0
            return OpenAI(**kwargs, http_client=httpx.Client(transport=httpx.MockTransport(handle)))

        try:
            with (
                patch("agent_runtime.scene_task_runner.monotonic", side_effect=clock),
                patch("agent_core.providers.openai_provider.OpenAI", side_effect=client),
                patch.object(plane.provider, "_api_key", "test-key"),
                patch.object(plane.provider, "count_input_tokens", return_value=1),
                patch.object(plane.scene_memory, "summarize", return_value=SummaryResult("completed", "t1")),
            ):
                started = time.monotonic()
                self.bridge.run_scene_task({"turn_id": "t1", "scene_input": "scene1_0_2_2.json"})
                # The mock call blocks for 5 s and the baseline solver is a separate process,
                # so this guard only rejects waiting for the provider timeout.
                self.assertLess(time.monotonic() - started, 15)
        finally:
            release.set()

        self.assertTrue(requested.is_set())
        terminal = emitted(self.stdout)[-1]
        self.assertEqual(terminal["type"], "scene_task_timed_out")
        self.assertEqual(terminal["error"]["message"], "Scene task exceeded 5 seconds")
        output = self.root / "output" / "rethink" / "scene1_0_2_2.json"
        self.assertEqual(json.loads(output.read_text(encoding="utf-8")), {"results": [1, 2]})
        self.assertEqual(terminal["task"]["output_path"], str(output))
        self.assertEqual(terminal["task"]["expected_value"], 8)
        self.assertEqual(terminal["task"]["baseline_expected_value"], 8)
        self.assertEqual(self.store.load(self.session_id).journal[-1].payload, terminal["task"])
        with closing(sqlite3.connect(self.root / "knowledge.sqlite3")) as db:
            self.assertEqual(db.execute("SELECT status, final_expected_value FROM scene_runs").fetchone(),
                             ("timed_out", 8))
            self.assertEqual(db.execute("SELECT COUNT(*) FROM raw_documents WHERE document_type = 'final_result'").fetchone()[0], 1)
            self.assertEqual(db.execute("SELECT status FROM summary_runs WHERE summary_method = 'deterministic'").fetchone()[0], "completed")
            self.assertEqual(db.execute("SELECT COUNT(*) FROM memories").fetchone()[0], 1)

    def test_baseline_config_is_reloaded_for_both_scene_modes(self) -> None:
        message = {"turn_id": "initial", "scene_input": "scene1_0_2_2.json", "mode": "norethink"}
        self.bridge.run_scene_task(message)
        self.assertEqual(emitted(self.stdout)[-1]["task"]["baseline_expected_value"], 8)

        config_path = self.root / "agent_config.json"
        config = json.loads(config_path.read_text(encoding="utf-8"))
        config["scene_task"] = {
            "baseline_strategy_id": "marginal_greedy", "baseline_config_id": "reverse",
        }
        config_path.write_text(json.dumps(config), encoding="utf-8")
        self.bridge.run_scene_task({**message, "turn_id": "baseline"})

        plane = self.bridge.host.planes.ensure(self.bridge.host.sessions)
        with (
            patch.object(plane.provider, "count_input_tokens", return_value=1),
            patch.object(plane.provider, "stream_cancellable", return_value=LLMResponse(content="Done")),
        ):
            self.bridge.run_scene_task({**message, "turn_id": "reflection", "mode": "rethink"})

        completed = [event for event in emitted(self.stdout) if event["type"] == "scene_task_completed"]
        self.assertEqual([event["turn_id"] for event in completed], ["initial", "baseline", "reflection"])
        for event in completed[1:]:
            self.assertEqual(event["task"]["baseline_expected_value"], 7.5)
            output = Path(event["task"]["output_path"])
            self.assertEqual(json.loads(output.read_text(encoding="utf-8")), {"results": [1, 2]} if event["task"]["mode"] == "rethink" else {"results": [1, 1]})

    def test_delivery_archives_measured_facts_without_a_model_request(self) -> None:
        config_path = self.root / "agent_config.json"
        config = json.loads(config_path.read_text(encoding="utf-8"))
        config["scene_task"] = {"budget_seconds": 5}
        config_path.write_text(json.dumps(config), encoding="utf-8")
        plane = self.bridge.host.planes.ensure(self.bridge.host.sessions)
        output = self.root / "output" / "rethink" / "scene1_0_2_2.json"
        start = time.monotonic()
        elapsed = 0

        def respond(request, _text, _reasoning, check_cancelled):
            nonlocal elapsed
            if request.tools:
                self.assertNotIn("remember", [tool.name for tool in request.tools])
                return LLMResponse(content="Done")
            self.assertTrue(output.exists())
            elapsed = 30
            check_cancelled()
            return LLMResponse('{"memories":[]}')

        with (
            patch("agent_runtime.scene_task_runner.monotonic", side_effect=lambda: start + elapsed),
            patch.object(plane.provider, "count_input_tokens", return_value=1),
            patch.object(plane.provider, "stream_cancellable", side_effect=respond),
        ):
            self.bridge.run_scene_task({"turn_id": "t1", "scene_input": "scene1_0_2_2.json"})

        terminal = emitted(self.stdout)[-1]
        self.assertEqual(terminal["type"], "scene_task_completed")
        self.assertEqual(terminal["runtime"]["runtime_warnings"], [])
        self.assertEqual(terminal["task"]["experience"]["status"], "completed")
        self.assertAlmostEqual(terminal["task"]["elapsed_seconds"], 0)
        self.assertEqual(terminal["task"]["solving_elapsed_seconds"], 0)
        self.assertFalse(any(event.event_type == "memory_completed" for event in self.session.journal))
        with closing(sqlite3.connect(self.root / "knowledge.sqlite3")) as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM memories").fetchone()[0], 1)
            self.assertEqual(dict(db.execute("SELECT summary_method, status FROM summary_runs")),
                             {"deterministic": "completed"})

    def test_failed_reflection_delivers_and_archives_evidence(self) -> None:
        plane = self.bridge.host.planes.ensure(self.bridge.host.sessions)
        summarize = self.enterContext(patch.object(plane.scene_memory, "summarize", return_value=SummaryResult("completed", "t1")))
        plane.agent = FailingAgent(self.session)

        self.bridge.run_scene_task({"turn_id": "t1", "scene_input": "scene1_0_2_2.json"})

        summarize.assert_not_called()
        with closing(sqlite3.connect(self.root / "knowledge.sqlite3")) as db:
            self.assertEqual(db.execute("SELECT status FROM scene_runs").fetchone()[0], "completed")
            self.assertEqual(db.execute("SELECT COUNT(*) FROM raw_documents WHERE document_type = 'error'").fetchone()[0], 1)

    def test_memory_warning_is_published_with_turn_completion(self) -> None:
        plane = self.bridge.host.planes.ensure(self.bridge.host.sessions)
        plane.agent = SuccessfulAgent(self.session)
        start = len(emitted(self.stdout))

        with patch("agent_runtime.scene_task_runner.summarize_measured_run", side_effect=OSError("write failed")):
            self.bridge.run_scene_task({"turn_id": "memory-warning", "scene_input": "scene1_0_2_2.json"})

        messages = emitted(self.stdout)[start:]
        phases = [message for message in messages if message["type"] == "runtime_state"]
        self.assertEqual([message["phase"] for message in phases], ["running", "running", "running", "idle"])
        warnings = ["Scene experience archival failed: write failed"]
        self.assertEqual(phases[-1]["runtime_warnings"], warnings)
        self.assertIsNone(phases[-1]["turn_id"])
        self.assertEqual(messages[-1]["type"], "scene_task_completed")
        self.assertEqual(messages[-1]["runtime"]["runtime_warnings"], warnings)

    def test_stores_a_failed_turn(self) -> None:
        self.start_turn(
            ScriptedAgent(
                self.session,
                error=ValueError("provider refused the request"),
            )
        )

        messages = emitted(self.stdout)
        self.assertEqual(messages[-2]["type"], "runtime_state")
        self.assertEqual(messages[-2]["phase"], "idle")
        failure = messages[-1]
        self.assertEqual(failure["type"], "scene_task_completed")
        self.assertEqual(failure["task"]["reflection"]["error"]["type"], "ValueError")
        self.assertEqual(
            [json.loads(message.content)["filename"] if message.role == "user" else message.content
             for message in self.stored_items()],
            ["scene1_0_2_2.json"],
        )

    def test_journal_records_a_turn_that_produced_nothing(self) -> None:
        self.start_turn(FailingAgent(self.session))

        messages = emitted(self.stdout)
        self.assertEqual(messages[-2]["type"], "runtime_state")
        self.assertEqual(messages[-2]["phase"], "idle")
        failure = messages[-1]
        self.assertEqual(failure["type"], "scene_task_completed")
        self.assertEqual(failure["task"]["reflection"]["error"]["type"], "ValueError")
        # The failed turn is a fact even though it produced no messages.
        self.assertEqual(self.stored_items(), [])
        self.assertTrue(self.store.has_journal(self.session_id))

    def test_projection_excludes_a_tool_call_whose_result_never_arrived(self) -> None:
        self.start_turn(
            ScriptedAgent(
                self.session,
                tail=(
                    Message(
                        role="assistant",
                        content=None,
                        tool_calls=(TOOL_CALL,),
                    ),
                ),
                error=KeyboardInterrupt(),
            )
        )

        self.assertEqual(
            [message.role for message in self.stored_items()],
            ["user", "assistant"],
        )
        # The next turn must not send the unanswered call to the provider.
        units = project_context_units(self.session.items)
        self.assertEqual([message.role for unit in units for message in unit.messages], ["user"])

    def test_keeps_a_tool_step_that_received_its_result(self) -> None:
        self.start_turn(
            ScriptedAgent(
                self.session,
                tail=(
                    Message(
                        role="assistant",
                        content=None,
                        tool_calls=(TOOL_CALL,),
                    ),
                    Message(
                        role="tool",
                        content='{"ok": true}',
                        tool_call_id=TOOL_CALL.id,
                    ),
                ),
                error=KeyboardInterrupt(),
            )
        )

        self.assertEqual(
            [message.role for message in self.stored_items()],
            ["user", "assistant", "tool"],
        )

    def test_projection_excludes_an_incomplete_tool_batch(self) -> None:
        self.start_turn(
            ScriptedAgent(
                self.session,
                tail=(
                    Message(
                        role="assistant",
                        content=None,
                        tool_calls=(TOOL_CALL, SECOND_TOOL_CALL),
                    ),
                    Message(
                        role="tool",
                        content='{"ok": true}',
                        tool_call_id=TOOL_CALL.id,
                    ),
                ),
                error=KeyboardInterrupt(),
            )
        )

        # Execution history keeps both facts; provider projection omits the
        # incomplete batch without rewriting the journal.
        self.assertEqual([message.role for message in self.stored_items()], ["user", "assistant", "tool"])
        units = project_context_units(self.session.items)
        self.assertEqual([message.role for unit in units for message in unit.messages], ["user"])

    def test_projection_restores_a_completed_tool_batch_once(self) -> None:
        self.start_turn(
            ScriptedAgent(
                self.session,
                tail=(
                    Message(
                        role="assistant",
                        content=None,
                        tool_calls=(TOOL_CALL, SECOND_TOOL_CALL),
                    ),
                    Message(
                        role="tool",
                        content='{"ok": true}',
                        tool_call_id=TOOL_CALL.id,
                    ),
                    Message(
                        role="tool",
                        content='{"ok": true}',
                        tool_call_id=SECOND_TOOL_CALL.id,
                    ),
                    Message(role="assistant", content="half an answer"),
                ),
                error=KeyboardInterrupt(),
            )
        )

        self.assertEqual(
            [(message.role, message.tool_call_id) for message in self.stored_items()],
            [
                ("user", None),
                ("assistant", None),
                ("tool", TOOL_CALL.id),
                ("tool", SECOND_TOOL_CALL.id),
                ("assistant", None),
            ],
        )

    def test_reports_a_storage_failure_without_ending_the_bridge(self) -> None:
        storage = patch(
            "agent_core.session_store._write_journal_events",
            side_effect=ValueError("session already exists in workspace: 'x'"),
        )
        storage.start()
        self.addCleanup(storage.stop)

        self.start_turn(ScriptedAgent(self.session, error=KeyboardInterrupt()))

        messages = emitted(self.stdout)
        self.assertEqual(messages[-2]["type"], "runtime_state")
        self.assertEqual(messages[-2]["phase"], "idle")
        failure = messages[-1]
        self.assertEqual(failure["type"], "scene_task_failed")

        # The bridge keeps serving turns once storage recovers.
        storage.stop()
        self.start_turn(
            ScriptedAgent(self.session, error=KeyboardInterrupt()),
        )
        messages = emitted(self.stdout)
        self.assertEqual(messages[-2]["type"], "runtime_state")
        self.assertEqual(messages[-2]["phase"], "idle")
        self.assertEqual(messages[-1]["type"], "scene_task_cancelled")
        self.assertEqual(
            [json.loads(message.content)["filename"] if message.role == "user" else message.content
             for message in self.stored_items()],
            ["scene1_0_2_2.json"],
        )


class BridgeSessionOpenTest(BridgeTestCase):
    """The bridge selects the provider the interface asked for."""

    @unittest.skipUnless(sys.platform == "win32", "Windows journal ownership")
    def test_occupied_switch_keeps_original_writer_and_runtime_usable(self) -> None:
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        opening = open_session_message(root, session_id="gui-session")
        gui, _ = self.make_bridge([], root)
        gui.open_session(opening)
        gui.host.sessions.session.add_item("user", "GUI history")
        tui, output = self.make_bridge([], root)
        tui.open_session({**opening, "session_id": "tui-session"})
        original = tui.host.sessions.session
        original.add_item("user", "TUI history")
        tui.host.sessions.plan.update("original plan", (PlanStep("1", "first step", "pending"),))
        plane = tui.host.planes.ensure(tui.host.sessions)
        plane.agent = SuccessfulAgent(original)
        tui._emit_runtime_state("idle")
        plan = tui.host.sessions.plan
        with patch.object(plane.jobs, "close", wraps=plane.jobs.close) as close_jobs:
            with patch.object(tui, "read_message", side_effect=[
                opening, {"type": "load_session"},
                {"type": "scene_task_start", "turn_id": "continued", "scene_input": "scene1_0_2_2.json"}, None,
            ]):
                tui.serve()
            close_jobs.assert_not_called()
        failed = next(message for message in emitted(output) if message["type"] == "session_open_failed")
        self.assertEqual(failed["runtime"]["phase"], "idle")
        self.assertEqual(failed["runtime"]["plan"]["goal"], "original plan")
        self.assertIs(tui.host.sessions.session, original)
        self.assertIs(tui.host.sessions.plan, plan)
        self.assertIs(tui.host.planes.current, plane)
        self.assertEqual(emitted(output)[-1]["type"], "scene_task_completed")
        items = tui.host.sessions.store.load("tui-session").items
        self.assertEqual([items[0].content, json.loads(items[1].content)["filename"], items[2].content],
                         ["TUI history", "scene1_0_2_2.json", "done"])
        self.assertEqual([item.content for item in gui.host.sessions.store.load("gui-session").items], ["GUI history"])
        for session_id in ("gui-session", "tui-session"):
            with self.assertRaises(SessionInUseError):
                with JsonlSessionStore(root / "runs").open_journal(session_id):
                    pass

    def test_failed_target_preparation_preserves_the_current_binding(self) -> None:
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        bridge, _ = self.make_bridge([], root)
        opening = open_session_message(root, session_id="original")
        bridge.open_session(opening)
        original = bridge.host.sessions.session
        original.add_item("user", "original history")
        plan = bridge.host.sessions.plan
        for change in ({"session_id": "../escape"}, {"provider": "unknown"}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                bridge.open_session({**opening, "session_id": "target", **change})
            self.assertIs(bridge.host.sessions.session, original)
            self.assertIs(bridge.host.sessions.plan, plan)
        with JsonlSessionStore(root / "runs").open_journal("target"):
            pass
        with patch.object(JsonlSessionStore, "load", side_effect=ValueError("invalid target journal")):
            with self.assertRaisesRegex(ValueError, "invalid target journal"):
                bridge.open_session({**opening, "session_id": "target"})
        self.assertIs(bridge.host.sessions.session, original)
        with JsonlSessionStore(root / "runs").open_journal("target"):
            pass
        original.add_item("user", "still writable")
        self.assertEqual([item.content for item in bridge.host.sessions.store.load("original").items],
                         ["original history", "still writable"])
        bridge.open_session(opening)
        self.assertEqual(bridge.host.sessions.session.session_id, "original")
        bridge.host.sessions.session.add_item("user", "reselected current session")
        self.assertEqual(len(bridge.host.sessions.store.load("original").items), 3)

    def test_switching_runs_rebinds_files_journal_and_provider(self) -> None:
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        bridge, _ = self.make_bridge([], root)
        opening = open_session_message(root, session_id="first")
        bridge.open_session(opening)
        first_session = bridge.host.sessions.session
        first_session.add_item("user", "first conversation")
        bridge.host.sessions.plan.update("first plan", (PlanStep("1", "first step", "pending"),))
        first = bridge.host.planes.ensure(bridge.host.sessions)
        first_files = root.resolve() / "runs" / "first" / "files"
        self.assertEqual(first.files.path, first_files)
        (first_files / "candidate.json").write_text("{}", encoding="utf-8")

        with patch.object(first.mcp, "close", wraps=first.mcp.close) as close:
            bridge.open_session({**opening, "session_id": "second", "provider": "second"})
        close.assert_called_once()
        second = bridge.host.planes.ensure(bridge.host.sessions)
        self.assertEqual(second.files.path, root.resolve() / "runs" / "second" / "files")
        self.assertFalse((second.files.path / "candidate.json").exists())
        self.assertEqual(second.provider_name, "second")
        self.assertEqual(second.agent._execution_context.session.items, [])
        self.assertIsNone(second.agent._execution_context.plan.snapshot)

        bridge.open_session(opening)
        restored = bridge.host.planes.ensure(bridge.host.sessions)
        self.assertEqual(restored.agent._execution_context.session.items[0].content, "first conversation")
        self.assertEqual(restored.agent._execution_context.plan.snapshot.goal, "first plan")
        self.assertEqual(restored.files.path, first_files)
        self.assertTrue((restored.files.path / "candidate.json").is_file())
        self.assertEqual(restored.provider_name, "first")
        self.assertTrue((first_files.parent / "first.jsonl").is_file())
        self.assertTrue((first_files.parent / "session.json").is_file())

    def test_repeated_open_session_commands_use_the_same_bridge(self) -> None:
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        opening = open_session_message(root, session_id="first")
        bridge, output = self.make_bridge([
            json.dumps(opening),
            json.dumps({**opening, "session_id": "second"}),
            json.dumps({"type": "load_session"}),
            json.dumps({"type": "shutdown"}),
        ], root)
        bridge.serve()
        ready = [m for m in emitted(output) if m["type"] == "session_ready"]
        self.assertEqual([m["session_id"] for m in ready], ["first", "second"])
        self.assertEqual(bridge.host.sessions.session.session_id, "second")

    @unittest.skipUnless(sys.platform == "win32", "Windows journal ownership")
    def test_occupied_session_can_be_reselected_without_exiting_bridge(self) -> None:
        directory = self.enterContext(tempfile.TemporaryDirectory())
        root = Path(directory)
        owner, _ = self.make_bridge([], root)
        opening = open_session_message(root, session_id="occupied")
        owner.open_session(opening)
        owner.host.sessions.session.add_item("user", "owner history")

        # Requests after the failure stay on the same stdio connection.
        contender, output = self.make_bridge([
            json.dumps(opening),
            json.dumps({"type": "list_sessions"}),
            json.dumps({**opening, "session_id": "available"}),
            json.dumps({"type": "load_session"}),
            json.dumps({"type": "shutdown"}),
        ], root)
        contender.serve()
        messages = emitted(output)
        self.assertEqual([item["type"] for item in messages], [
            "session_open_failed", "sessions_listed", "session_ready",
            "runtime_state", "session_items",
        ])
        self.assertEqual(messages[0]["session_id"], "occupied")
        self.assertEqual(messages[0]["error"]["type"], "SessionInUseError")
        self.assertNotIn("runtime", messages[0])
        self.assertEqual(messages[1]["sessions"][0]["session_id"], "occupied")
        self.assertEqual(messages[2]["session_id"], "available")
        owner.host.sessions.session.add_item("assistant", "owner continues")
        self.assertEqual(len(owner.host.sessions.store.load("occupied").items), 2)

    @unittest.skipUnless(sys.platform == "win32", "Windows journal ownership")
    def test_failed_open_leaves_no_session_and_can_retry_after_owner_closes(self) -> None:
        directory = self.enterContext(tempfile.TemporaryDirectory())
        root = Path(directory)
        owner, _ = self.make_bridge([], root)
        opening = open_session_message(root, session_id="occupied")
        owner.open_session(opening)
        owner.host.sessions.session.add_item("user", "preserved")
        contender, _ = self.make_bridge([], root)
        with self.assertRaises(SessionInUseError):
            contender.open_session(opening)
        self.assertIsNone(contender.host.sessions.session)
        self.assertIsNone(contender.host.sessions.plan)
        owner.close()
        contender.open_session(opening)
        self.assertEqual(contender.host.sessions.session.items[0].content, "preserved")

    @unittest.skipUnless(sys.platform == "win32", "Windows journal ownership")
    def test_journal_protection_follows_run_lifecycle(self) -> None:
        directory = self.enterContext(tempfile.TemporaryDirectory())
        root = Path(directory)
        bridge, _ = self.make_bridge([], root)
        bridge.open_session(open_session_message(root))
        controller = bridge.host.sessions
        first = controller.session
        first.add_item("user", "keep this audit record")
        original = next((root / "runs").rglob(f"{first.session_id}.jsonl"))
        with self.assertRaises(PermissionError):
            original.unlink()

        bridge.host.open_session()
        with original.open("a+b"):
            pass  # Switching sessions releases the former writer.
        second = controller.session
        current = next((root / "runs").rglob(f"{second.session_id}.jsonl"))
        with self.assertRaises(PermissionError):
            current.unlink()
        bridge.close()
        current.unlink()
        self.assertEqual(len(controller.store.load(first.session_id).items), 1)

    def started_model(self, **extra: object) -> str:
        directory = self.enterContext(tempfile.TemporaryDirectory())
        root = Path(directory)
        bridge, stdout = self.make_bridge([], root)
        bridge.open_session(open_session_message(root, **extra))
        return str(emitted(stdout)[0]["model"])

    def test_selects_the_configured_or_requested_provider(self) -> None:
        for label, extra, expected in (
            ("default", {}, "openai/first"),
            ("requested", {"provider": "second"}, "openai/second"),
            ("explicit default", {"provider": None}, "openai/first"),
        ):
            with self.subTest(label=label):
                self.assertEqual(self.started_model(**extra), expected)

    def test_restores_the_session_provider_selection(self) -> None:
        directory = self.enterContext(tempfile.TemporaryDirectory())
        root = Path(directory)
        store = JsonlSessionStore(root / "runs")
        store.set_provider("saved", "second")
        bridge, stdout = self.make_bridge([], root)

        bridge.open_session(open_session_message(root, session_id="saved"))

        self.assertEqual(emitted(stdout)[0]["provider"], "second")
        self.assertEqual(emitted(stdout)[0]["model"], "openai/second")

    def test_opening_a_session_does_not_initialize_the_agent_runtime(self) -> None:
        directory = self.enterContext(tempfile.TemporaryDirectory())
        root = Path(directory)
        bridge, stdout = self.make_bridge([], root)

        bridge.open_session(open_session_message(root))

        self.assertIsNone(bridge.host.planes.current)
        self.assertEqual(
            [message["type"] for message in emitted(stdout)],
            ["session_ready", "runtime_state"],
        )
        self.assertEqual(emitted(stdout)[-1]["phase"], "inactive")

    def test_compression_and_scene_summary_use_selected_model(self) -> None:
        directory = self.enterContext(tempfile.TemporaryDirectory())
        root = Path(directory)
        bridge, _ = self.make_bridge([], root)
        bridge.open_session(open_session_message(
            root,
            provider_config={
                "main_agent": {"provider": "first"},
                "providers": {
                    "first": {"model": "openai/first", "max_context_tokens": 200},
                    "second": {"model": "openai/second", "max_context_tokens": 1200},
                },
            },
        ))
        bridge.host.change_provider("second")
        plane = bridge.host.planes.ensure(bridge.host.sessions)
        self.assertIs(plane.agent._provider, plane.provider)
        self.assertIs(plane.agent._context._provider, plane.provider)
        self.assertEqual(plane.agent._context.limits.compression_threshold, 825)
        self.assertIs(plane.scene_memory.provider, plane.provider)

        session = bridge.host.sessions.session
        for index in range(8):
            session.add_item("user", f"request {index}")
            session.add_item("assistant", f"answer {index}")
        with patch.object(
            plane.provider, "stream_cancellable",
            return_value=LLMResponse(
                content="- [durable] Prior work.", usage=TokenUsage(50, 8, 58, 30, 10),
            ),
        ):
            plane.agent._context.archive(plane.agent._context.build_request(plane.agent._tools.definitions))
        stored = bridge.host.sessions.store.load(session.session_id)
        calls = [event for event in stored.journal
                 if event.event_type in {"compression_completed", "memory_completed"}]
        records = [event.payload for event in calls]
        self.assertEqual([(event.event_type, r["scope"], r["model"], r["status"])
                          for event, r in zip(calls, records)], [
            ("compression_completed", None, "openai/second", "completed"),
        ])
        self.assertEqual(records[0]["usage"], {
            "input_tokens": 50, "output_tokens": 8, "total_tokens": 58,
            "cache_read_tokens": 30, "cache_write_tokens": 10,
        })
        self.assertEqual(session.cache_usage, CacheUsage(50, 30))
        self.assertEqual(stored.cache_usage, CacheUsage(50, 30))
        compression = [event for event in stored.journal if event.event_type == "compression_completed"]
        self.assertEqual(len(compression), 1)
        self.assertEqual(compression[0].payload["usage"], records[0]["usage"])

    def test_scene_summary_output_limit_is_independent_and_reloaded(self) -> None:
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        bridge, _ = self.make_bridge([], root)
        bridge.open_session(open_session_message(root))
        config_path = root / "agent_config.json"
        config = json.loads(config_path.read_text(encoding="utf-8"))
        config["max_generation_tokens"] = 123
        config_path.write_text(json.dumps(config), encoding="utf-8")
        plane = bridge.host.planes.ensure(bridge.host.sessions)
        self.assertEqual(plane.scene_memory.max_generation_tokens, min(8192, plane.provider.max_context_tokens // 4))
        self.assertEqual(plane.scene_memory.output_reserve_tokens, plane.agent_config.output_reserve_tokens)
        for limit in (512, 4096, None):
            config["memory"] = {"max_generation_tokens": limit}
            config_path.write_text(json.dumps(config), encoding="utf-8")
            plane = bridge.host.planes.ensure(bridge.host.sessions)
            self.assertEqual(plane.scene_memory.max_generation_tokens, min(limit or 8192, plane.provider.max_context_tokens // 4))

    def test_only_verified_qwen_summary_route_disables_thinking_without_changing_the_agent(self) -> None:
        for base_url, direct_extraction in (("https://dashscope.aliyuncs.com/compatible-mode/v1", True),
                                            ("https://relay.example/v1", False)):
            with self.subTest(base_url=base_url):
                root = Path(self.enterContext(tempfile.TemporaryDirectory()))
                bridge, _ = self.make_bridge([], root)
                bridge.open_session(open_session_message(root, provider_config={
                    "main_agent": {"provider": "qwen"}, "providers": {"qwen": {
                        "model": "qwen3.8-27b", "base_url": base_url, "api": "chat_completions",
                        "api_key": "test-key", "max_context_tokens": 131072,
                        "reasoning_parameters": {"extra_body": {"enable_thinking": True, "vendor_option": "kept"}},
                    }},
                }))
                plane = bridge.host.planes.ensure(bridge.host.sessions)
                self.assertTrue(plane.provider._reasoning_parameters["extra_body"]["enable_thinking"])
                self.assertEqual(plane.scene_memory.provider.model_name, plane.provider.model_name)
                self.assertEqual(plane.scene_memory.provider._reasoning_parameters["extra_body"],
                                 {"enable_thinking": not direct_extraction, "vendor_option": "kept"})
                self.assertEqual(plane.scene_memory.provider is plane.provider, not direct_extraction)

    def test_subagent_compression_is_logged_in_own_session(self) -> None:
        directory = self.enterContext(tempfile.TemporaryDirectory())
        root = Path(directory)
        bridge, _ = self.make_bridge([], root)
        bridge.open_session(open_session_message(
            root,
            agent_config={
                "max_same_tool_calls": 5,
                "output_reserve_tokens": 100,
                "context": {"compression": {"keep_recent_units": 1}},
                "main_agent": {"tools": {"subagent": True}},
                "subagent_roles": {
                    "researcher": {
                        "description": "Reads files.",
                        "tools": {"list_directory": True},
                    },
                },
            },
            provider_config={
                "main_agent": {"provider": "first"},
                "providers": {
                    "first": {"model": "openai/first", "max_context_tokens": 1000},
                    "second": {"model": "openai/second", "max_context_tokens": 1000},
                },
            },
        ))
        bridge.host.change_provider("second")
        plane = bridge.host.planes.ensure(bridge.host.sessions)
        context = plane.agent._tools._context
        subagents = context.subagents
        assert subagents is not None
        provider = subagents.roles.get("researcher").provider
        self.assertIs(provider, plane.provider)
        responses = [
            LLMResponse(content=None, tool_calls=(
                ToolCall("child-call", "list_directory", {"path": "."}),
            )),
            LLMResponse(content="- [durable] Inspected the directory.",
                        usage=TokenUsage(500, 10, 510, 450, None)),
            LLMResponse(content="Finished inspection.",
                        usage=TokenUsage(100, 10, 110, 50, None)),
        ]
        with (
            patch.object(
                provider, "count_input_tokens",
                side_effect=lambda request: (
                    800 if any(message.role == "tool" for message in request.messages)
                    else 1
                ),
            ),
            patch.object(provider, "stream_cancellable", side_effect=responses),
        ):
            answer = subagents.run("researcher", "inspect", context)

        self.assertEqual(answer, "Finished inspection.")
        parent_session = bridge.host.sessions.session
        parent_directory = session_directory(
            root / "runs", parent_session.session_id,
        )
        child_path, = (parent_directory / "subagents").glob("*/*.jsonl")
        child_store = JsonlSessionStore(parent_directory / "subagents")
        child = child_store.load(child_path.stem)
        calls = [event for event in child.journal
                 if event.event_type in {"compression_completed", "memory_completed"}]
        records = [event.payload for event in calls]
        self.assertEqual(len(records), 1)
        self.assertEqual(
            (calls[0].event_type, records[0]["model"], records[0]["status"]),
            ("compression_completed", "openai/second", "completed"),
        )
        self.assertFalse(any(event.event_type in {"compression_completed", "memory_completed"}
                             for event in parent_session.journal))
        self.assertEqual(child.cache_usage, CacheUsage(600, 500))
        self.assertIsNone(parent_session.cache_usage)

    def test_applies_provider_request_policy_to_shared_provider(self) -> None:
        directory = self.enterContext(tempfile.TemporaryDirectory())
        root = Path(directory)
        bridge, _ = self.make_bridge([], root)
        bridge.open_session(
            open_session_message(
                root,
                agent_config={
                    "max_same_tool_calls": 5,
                    "output_reserve_tokens": 100,
                    "provider": {
                        "request_timeout_seconds": 45,
                        "max_retries": 4,
                    },
                    "scratch_workspace_root": str(root / "scratch"),
                    "main_agent": {"tools": {"subagent": True}},
                    "subagent_roles": {
                        "researcher": {
                            "description": "Reads.",
                            "tools": {},
                        }
                    },
                },
                provider_config={
                    "main_agent": {
                        "provider": "first",
                    },
                    "providers": {
                        "first": {
                            "model": "openai/first",
                            "max_context_tokens": 1000,
                        },
                        "second": {
                            "model": "openai/second",
                            "max_context_tokens": 1000,
                        },
                    },
                },
            )
        )

        plane = bridge.host.planes.ensure(bridge.host.sessions)
        main_provider = plane.agent._provider
        subagents = plane.agent._tools._context.subagents
        assert subagents is not None
        role_provider = subagents.roles.get("researcher").provider

        self.assertEqual(main_provider._request_timeout_seconds, 45)
        self.assertEqual(main_provider._max_retries, 4)
        self.assertIs(role_provider, main_provider)

    def test_opening_a_session_does_not_require_the_provider_key(self) -> None:
        directory = self.enterContext(tempfile.TemporaryDirectory())
        root = Path(directory)
        message = open_session_message(
            root,
            provider_config={
                "main_agent": {"provider": "first"},
                "providers": {
                    "first": {
                        "model": "openai/first",
                        "api_key": "${MISSING_RADE_TEST_KEY}",
                    }
                },
            },
        )
        bridge, stdout = self.make_bridge([], root)

        bridge.open_session(message)

        self.assertEqual(emitted(stdout)[0]["type"], "session_ready")
        with self.assertRaisesRegex(
            ValueError,
            "MISSING_RADE_TEST_KEY",
        ):
            bridge.host.planes.ensure(bridge.host.sessions)

    def test_restores_the_session_plan_in_runtime_state(self) -> None:
        directory = self.enterContext(tempfile.TemporaryDirectory())
        root = Path(directory)
        store = JsonlSessionStore(root / "runs")
        session = Session("saved")

        session.attach_journal_sink(
            lambda events: store.append_events(
                session.session_id, events
            )
        )
        PlanManager(session).update(
            "Ship plans",
            (PlanStep("verify", "Verify recovery", "in_progress"),),
        )
        bridge, stdout = self.make_bridge([], root)

        bridge.open_session(open_session_message(root, session_id="saved"))

        state = emitted(stdout)[-1]
        self.assertEqual(state["type"], "runtime_state")
        self.assertEqual(state["plan"]["goal"], "Ship plans")
        self.assertEqual(state["plan"]["revision"], 1)

    def test_rejects_an_unconfigured_provider(self) -> None:
        with self.assertRaisesRegex(ValueError, "not configured"):
            self.started_model(provider="unknown")

    def test_skill_and_plan_access_follow_config_across_reassembly(self) -> None:
        from tests.skill_fixtures import write_skill

        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        write_skill(root / "skills", "demo", name="switch-test-skill")
        bridge, _ = self.make_bridge([], root)
        for settings in ({}, {"read_skill": False, "update_plan": False},
                         {"read_skill": True, "update_plan": True},
                         {"read_skill": False, "update_plan": False}):
            with self.subTest(settings=settings):
                bridge.open_session(open_session_message(root, agent_config={
                    "max_same_tool_calls": 5,
                    "output_reserve_tokens": 100,
                    "main_agent": {"tools": settings},
                }, session_id=bridge.host.sessions.session.session_id
                   if bridge.host.sessions.session else None))
                plane = bridge.host.planes.ensure(bridge.host.sessions)
                tools = plane.agent._tools
                names = {item.name for item in tools.definitions}
                for name in ("read_skill", "update_plan"):
                    enabled = settings.get(name, False)
                    self.assertEqual(name in names, enabled)
                    if not enabled:
                        result = tools.execute(ToolCall("disabled", name, {}))
                        self.assertEqual(result.error.type, "tool_not_found")
                self.assertEqual(
                    "switch-test-skill" in plane.agent._context._system_prompt,
                    settings.get("read_skill", False),
                )

    def test_registers_discovered_skills_and_their_read_tool(self) -> None:
        directory = self.enterContext(tempfile.TemporaryDirectory())
        root = Path(directory)
        skill_directory = root / "skills" / "demo"
        skill_directory.mkdir(parents=True)
        (skill_directory / "SKILL.md").write_text(
            "---\n"
            "name: demo-skill\n"
            "description: Does demo work.\n"
            "---\n\n"
            "# Detailed instructions\n",
            encoding="utf-8",
        )
        bridge, _ = self.make_bridge([], root)

        bridge.open_session(open_session_message(root, agent_config={
            "max_same_tool_calls": 5,
            "output_reserve_tokens": 100,
            "main_agent": {"tools": {"read_skill": True}},
        }))
        plane = bridge.host.planes.ensure(bridge.host.sessions)

        names = [item.name for item in plane.agent._tools.definitions]
        prompt = plane.agent._context._system_prompt

        self.assertIn("read_skill", names)
        self.assertIn("demo-skill: Does demo work.", prompt)
        self.assertNotIn("# Detailed instructions", prompt)

    def test_registers_only_skills_from_the_config_directory(self) -> None:
        directory = self.enterContext(tempfile.TemporaryDirectory())
        root = Path(directory)
        config = root / ".RADE"
        workspace = root / "workspace"
        config.mkdir()
        workspace.mkdir()
        for skill_root, name in (
            (config / "skills", "rade-skill"),
            (config / "shared-skills", "custom-skill"),
            (workspace / "skills", "workspace-skill"),
            (workspace / ".agents" / "skills", "agents-skill"),
            (workspace / ".RADE" / "skills", "workspace-rade-skill"),
        ):
            skill = skill_root / name
            skill.mkdir(parents=True)
            (skill / "SKILL.md").write_text(
                "---\n"
                f"name: {name}\n"
                f"description: {name} description.\n"
                "---\n",
                encoding="utf-8",
            )
        message = open_session_message(
            config,
            agent_config={
                "max_same_tool_calls": 5,
                "output_reserve_tokens": 100,
                "scratch_workspace_root": str(config / "scratch"),
                "skills": {
                    "global_paths": ["shared-skills"],
                    "workspace_paths": [
                        ".project-skills",
                        str(workspace / ".project-skills"),
                    ],
                },
                "main_agent": {"tools": {}},
            },
        )
        message["workspace"] = str(workspace)
        bridge, _ = self.make_bridge([], config)

        bridge.open_session(message)
        plane = bridge.host.planes.ensure(bridge.host.sessions)
        skills = plane.agent._execution_context.skills

        assert skills is not None
        self.assertEqual(skills.names, ("rade-skill",))
        self.assertEqual(plane.runtime_warnings, ())

    def test_registers_plugin_skills_with_the_plugin_namespace(self) -> None:
        directory = self.enterContext(tempfile.TemporaryDirectory())
        root = Path(directory)
        plugin = root / "plugins" / "example"
        skill = plugin / "skills" / "demo"
        skill.mkdir(parents=True)
        (plugin / "plugin.json").write_text(
            json.dumps(
                {
                    "name": "example",
                    "components": {"skills": ["skills"]},
                }
            ),
            encoding="utf-8",
        )
        (skill / "SKILL.md").write_text(
            "---\n"
            "name: demo-skill\n"
            "description: Plugin demo work.\n"
            "---\n",
            encoding="utf-8",
        )
        bridge, _ = self.make_bridge([], root)

        bridge.open_session(open_session_message(root, agent_config={
            "max_same_tool_calls": 5,
            "output_reserve_tokens": 100,
            "main_agent": {"tools": {"read_skill": True}},
        }))
        plane = bridge.host.planes.ensure(bridge.host.sessions)

        skills = plane.agent._execution_context.skills
        assert skills is not None
        definition = next(
            item
            for item in plane.agent._tools.definitions
            if item.name == "read_skill"
        )

        self.assertEqual(skills.names, ("example:demo-skill",))
        self.assertEqual(
            definition.parameters["properties"]["name"]["enum"],
            ["example:demo-skill"],
        )

    def test_registers_and_calls_plugin_mcp_tools_in_the_execution_plane(
        self,
    ) -> None:
        directory = self.enterContext(tempfile.TemporaryDirectory())
        root = Path(directory)
        plugin = root / "plugins" / "example"
        plugin.mkdir(parents=True)
        (plugin / "plugin.json").write_text(
            json.dumps(
                {
                    "name": "example",
                    "components": {"mcp": [".mcp.json"]},
                }
            ),
            encoding="utf-8",
        )
        (plugin / ".mcp.json").write_text(
            json.dumps(
                {
                    "fake": {
                        "type": "stdio",
                        "command": sys.executable,
                        "args": [
                            str(
                                Path(__file__).with_name(
                                    "fake_mcp_server.py"
                                )
                            )
                        ],
                        "tools": {
                            "enabled": ["echo"],
                        },
                    }
                }
            ),
            encoding="utf-8",
        )
        bridge, stdout = self.make_bridge([], root)
        bridge.open_session(
            open_session_message(
                root,
                agent_config={
                    "max_same_tool_calls": 5,
                    "output_reserve_tokens": 100,
                    "main_agent": {
                        "tools": {
                            name: False for name in TOOL_NAMES
                        }
                    },
                    "mcp": {"enabled": True, "servers": {}},
                },
            )
        )

        try:
            plane = bridge.host.planes.ensure(bridge.host.sessions)
            names = {
                item.name for item in plane.agent._tools.definitions
            }
            result = plane.agent._tools.execute(
                ToolCall(
                    "plugin-mcp",
                    "mcp__example_fake__echo",
                    {"text": "hello"},
                )
            )
            statuses = [
                message
                for message in emitted(stdout)
                if message["type"] == "mcp_server_status"
            ]
        finally:
            bridge.host.planes.close()

        self.assertIn("mcp__example_fake__echo", names)
        self.assertIsNone(result.error)
        self.assertEqual(
            result.output["structured_content"],
            {"echo": "hello"},
        )
        self.assertTrue(
            any(
                status["server"] == "example:fake"
                and status["status"] == "ready"
                for status in statuses
            )
        )

    def test_global_mcp_switch_prevents_loading_plugin_mcp(self) -> None:
        directory = self.enterContext(tempfile.TemporaryDirectory())
        root = Path(directory)
        plugin = root / "plugins" / "example"
        plugin.mkdir(parents=True)
        (plugin / "plugin.json").write_text(
            json.dumps(
                {
                    "name": "example",
                    "components": {"mcp": ["missing.json"]},
                }
            ),
            encoding="utf-8",
        )
        bridge, stdout = self.make_bridge([], root)
        bridge.open_session(open_session_message(root))

        try:
            plane = bridge.host.planes.ensure(bridge.host.sessions)
        finally:
            bridge.host.planes.close()

        self.assertEqual(plane.mcp.tool_names, ())
        self.assertEqual(plane.runtime_warnings, ())
        self.assertFalse(
            any(
                message["type"] == "mcp_server_status"
                for message in emitted(stdout)
            )
        )

    def test_missing_plugin_mcp_warns_without_failing_runtime(self) -> None:
        directory = self.enterContext(tempfile.TemporaryDirectory())
        root = Path(directory)
        plugin = root / "plugins" / "example"
        plugin.mkdir(parents=True)
        (plugin / "plugin.json").write_text(
            json.dumps(
                {
                    "name": "example",
                    "components": {"mcp": ["missing.json"]},
                }
            ),
            encoding="utf-8",
        )
        bridge, _ = self.make_bridge([], root)
        bridge.open_session(
            open_session_message(
                root,
                agent_config={
                    "max_same_tool_calls": 5,
                    "output_reserve_tokens": 100,
                    "main_agent": {
                        "tools": {
                            name: False for name in TOOL_NAMES
                        }
                    },
                    "mcp": {"enabled": True, "servers": {}},
                },
            )
        )

        try:
            plane = bridge.host.planes.ensure(bridge.host.sessions)
        finally:
            bridge.host.planes.close()

        self.assertEqual(plane.mcp.tool_names, ())
        self.assertEqual(len(plane.runtime_warnings), 1)
        self.assertIn("Skipping MCP component", plane.runtime_warnings[0])

    def test_uses_prompt_templates_from_the_config_directory(self) -> None:
        directory = self.enterContext(tempfile.TemporaryDirectory())
        root = Path(directory)
        message = open_session_message(root)
        (root / "prompts" / "Soul.md").write_text(
            "Custom runtime prompt",
            encoding="utf-8",
        )
        bridge, _ = self.make_bridge([], root)

        bridge.open_session(message)
        plane = bridge.host.planes.ensure(bridge.host.sessions)

        request = plane.agent._context.build_request()
        prompt = request.system_prompt

        self.assertTrue(prompt.startswith("Custom runtime prompt"))
        self.assertNotIn(str(plane.files.path), prompt)
        self.assertEqual(request.messages, ())

    def test_injects_runtime_instructions_without_persisting_them(self) -> None:
        directory = self.enterContext(tempfile.TemporaryDirectory())
        root = Path(directory)
        (root / "AGENTS.md").write_text("global rule", encoding="utf-8")
        bridge, _ = self.make_bridge([], root)
        bridge.open_session(open_session_message(root))
        plane = bridge.host.planes.ensure(bridge.host.sessions)

        prompt = plane.agent._context._system_prompt
        session = bridge.host.sessions.session
        assert session is not None

        self.assertIn("global rule", prompt)
        self.assertEqual(session.items, [])
        self.assertFalse(
            any(
                "global rule" in json.dumps(event, ensure_ascii=False)
                for event in session.journal
            )
        )

    def test_reuses_runtime_until_instructions_change_between_turns(self) -> None:
        directory = self.enterContext(tempfile.TemporaryDirectory())
        root = Path(directory)
        instructions_path = root / "AGENTS.md"
        instructions_path.write_text("first rule", encoding="utf-8")
        bridge, _ = self.make_bridge([], root)
        bridge.open_session(open_session_message(root))
        first_plane = bridge.host.planes.ensure(bridge.host.sessions)

        self.assertIs(bridge.host.planes.ensure(bridge.host.sessions), first_plane)

        instructions_path.write_text("second rule", encoding="utf-8")
        second_plane = bridge.host.planes.ensure(bridge.host.sessions)

        self.assertIsNot(second_plane, first_plane)
        self.assertIn(
            "second rule", second_plane.agent._context._system_prompt
        )
        self.assertNotIn(
            "first rule", second_plane.agent._context._system_prompt
        )


    def test_rebuilds_the_execution_plane_when_agent_config_changes(self) -> None:
        directory = self.enterContext(tempfile.TemporaryDirectory())
        root = Path(directory)
        bridge, _ = self.make_bridge([], root)
        bridge.open_session(open_session_message(root))
        first_plane = bridge.host.planes.ensure(bridge.host.sessions)
        config = json.loads(
            (root / "agent_config.json").read_text(encoding="utf-8")
        )
        config["max_same_tool_calls"] = 6
        (root / "agent_config.json").write_text(
            json.dumps(config),
            encoding="utf-8",
        )

        with (
            patch.object(
                first_plane.jobs,
                "close",
                wraps=first_plane.jobs.close,
            ) as close_jobs,
            patch.object(
                first_plane.mcp,
                "close",
                wraps=first_plane.mcp.close,
            ) as close_mcp,
        ):
            second_plane = bridge.host.planes.ensure(bridge.host.sessions)

        self.assertIsNot(second_plane, first_plane)
        self.assertEqual(second_plane.agent_config.max_same_tool_calls, 6)
        close_jobs.assert_called_once_with()
        close_mcp.assert_called_once_with()

    def test_rebuilds_the_execution_plane_when_provider_config_changes(self) -> None:
        directory = self.enterContext(tempfile.TemporaryDirectory())
        root = Path(directory)
        bridge, _ = self.make_bridge([], root)
        bridge.open_session(open_session_message(root))
        first_plane = bridge.host.planes.ensure(bridge.host.sessions)
        config = json.loads(
            (root / "provider_config.json").read_text(encoding="utf-8")
        )
        config["providers"]["first"]["model"] = "openai/updated"
        (root / "provider_config.json").write_text(
            json.dumps(config),
            encoding="utf-8",
        )

        second_plane = bridge.host.planes.ensure(bridge.host.sessions)

        self.assertIsNot(second_plane, first_plane)
        self.assertNotEqual(
            second_plane.configuration_fingerprint,
            first_plane.configuration_fingerprint,
        )
        self.assertEqual(
            second_plane.agent._provider._model,
            "openai/updated",
        )

    def test_rebuilds_the_execution_plane_when_dotenv_changes(self) -> None:
        directory = self.enterContext(tempfile.TemporaryDirectory())
        root = Path(directory)
        config = {
            "main_agent": {"provider": "first"},
            "providers": {
                "first": {
                    "model": "openai/first",
                    "api_key": "${FIRST_KEY}",
                    "max_context_tokens": 1000,
                }
            },
        }
        bridge, _ = self.make_bridge([], root)
        open_session_message(root, provider_config=config)
        (root / ".env").write_text("FIRST_KEY=first\n", encoding="utf-8")
        bridge.open_session({"type": "open_session", "session_id": None})
        first_plane = bridge.host.planes.ensure(bridge.host.sessions)

        (root / ".env").write_text("FIRST_KEY=second\n", encoding="utf-8")
        second_plane = bridge.host.planes.ensure(bridge.host.sessions)

        self.assertIsNot(second_plane, first_plane)
        self.assertEqual(second_plane.agent._provider._api_key, "second")

    def test_failed_assembly_does_not_publish_a_partial_execution_plane(
        self,
    ) -> None:
        directory = self.enterContext(tempfile.TemporaryDirectory())
        root = Path(directory)
        bridge, _ = self.make_bridge([], root)
        bridge.open_session(open_session_message(root))

        with (
            patch(
                "agent_runtime.plane_manager.Agent",
                side_effect=RuntimeError("assembly failed"),
            ),
            patch(
                "agent_runtime.plane_manager.JobManager.close",
                autospec=True,
            ) as close_jobs,
            patch(
                "agent_core.mcp.manager.McpClientManager.close",
                autospec=True,
            ) as close_mcp,
        ):
            with self.assertRaisesRegex(RuntimeError, "assembly failed"):
                bridge.host.planes.ensure(bridge.host.sessions)

        self.assertIsNone(bridge.host.planes.current)
        close_jobs.assert_called_once()
        close_mcp.assert_called_once()

    def test_context_window_event_updates_the_execution_plane_snapshot(self) -> None:
        directory = self.enterContext(tempfile.TemporaryDirectory())
        root = Path(directory)
        bridge, stdout = self.make_bridge([], root)
        bridge.open_session(open_session_message(root))
        plane = bridge.host.planes.ensure(bridge.host.sessions)

        bridge.host.publish_event(
            ContextWindowEvent(
                ContextWindow(
                    input_tokens=240,
                    system_prompt_tokens=60,
                    max_input_tokens=900,
                    max_context_tokens=1000,
                    output_reserve_tokens=100,
                    compression_threshold=720,
                    compression_count=3,
                    compression_summary="Archived context",
                )
            ),
            "t1",
        )
        bridge._emit_runtime_state("running")

        self.assertEqual(plane.context_window.input_tokens, 240)
        self.assertEqual(
            emitted(stdout)[-1]["context_window"],
            {
                "input_tokens": 240,
                "system_prompt_tokens": 60,
                "max_input_tokens": 900,
                "max_context_tokens": 1000,
                "output_reserve_tokens": 100,
                "compression_threshold": 720,
                "compression_count": 3,
                "compression_summary": "Archived context",
            },
        )

    def test_invalid_skill_does_not_prevent_bridge_startup(self) -> None:
        directory = self.enterContext(tempfile.TemporaryDirectory())
        root = Path(directory)
        invalid = root / "skills" / "invalid"
        invalid.mkdir(parents=True)
        (invalid / "SKILL.md").write_text(
            "# Missing front matter\n", encoding="utf-8"
        )
        valid = root / "skills" / "valid"
        valid.mkdir()
        (valid / "SKILL.md").write_text(
            "---\nname: valid-skill\n"
            "description: Still available.\n---\n",
            encoding="utf-8",
        )
        bridge, stdout = self.make_bridge([], root)

        bridge.open_session(open_session_message(root, agent_config={
            "max_same_tool_calls": 5,
            "output_reserve_tokens": 100,
            "main_agent": {"tools": {"read_skill": True}},
        }))
        plane = bridge.host.planes.ensure(bridge.host.sessions)

        runtime_state = emitted(stdout)[-1]
        names = [item.name for item in plane.agent._tools.definitions]

        self.assertEqual(runtime_state["type"], "runtime_state")
        self.assertEqual(runtime_state["phase"], "starting")
        self.assertEqual(len(plane.runtime_warnings), 1)
        self.assertIn("Skipping skill at", plane.runtime_warnings[0])
        self.assertIn("read_skill", names)


class RuntimeRefreshTest(BridgeTestCase):
    def setUp(self) -> None:
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.bridge, self.stdout = self.make_bridge([], self.root)
        self.bridge.open_session(open_session_message(self.root))

    def test_refresh_rebuilds_unchanged_resources_and_preserves_session_state(self) -> None:
        host = self.bridge.host
        session = host.sessions.session
        session.add_item("user", "Keep this conversation")
        plan = host.sessions.plan
        plan.update("Ship", (PlanStep("one", "Inspect", "pending"),))
        first = host.planes.ensure(host.sessions)
        journal = tuple(session.journal)
        with patch.object(first.mcp, "close", wraps=first.mcp.close) as close:
            self.bridge._refresh_runtime()
        second = host.planes.current

        self.assertIsNot(first, second)
        close.assert_called_once_with()
        self.assertIs(host.sessions.session, session)
        self.assertIs(host.sessions.plan, plan)
        self.assertEqual(tuple(session.journal), journal)
        self.assertIs(second.agent._session, session)
        result = emitted(self.stdout)[-1]
        self.assertEqual(result["type"], "runtime_refreshed")
        self.assertEqual(result["runtime"]["phase"], "idle")
        self.assertIsNone(result["runtime"]["turn_id"])

    def test_refresh_loads_new_skills_and_prompt_without_a_turn(self) -> None:
        host = self.bridge.host
        first = host.planes.ensure(host.sessions)
        skill = self.root / "skills" / "demo"
        skill.mkdir(parents=True)
        (skill / "SKILL.md").write_text(
            "---\nname: demo\ndescription: New skill.\n---\nInstructions", encoding="utf-8",
        )
        (self.root / "prompts" / "Soul.md").write_text("Updated prompt", encoding="utf-8")
        plugin = self.root / "plugins" / "example"
        plugin.mkdir(parents=True)
        (plugin / "plugin.json").write_text(json.dumps({
            "name": "example", "components": {"agents": ["reviewer.md"]},
        }), encoding="utf-8")
        (plugin / "reviewer.md").write_text(
            "---\nname: reviewer\ndescription: Review sources.\n---\nInspect the changes.",
            encoding="utf-8",
        )
        self.assertIs(host.planes.ensure(host.sessions), first)

        self.bridge._refresh_runtime()

        self.assertEqual(host.planes.current.skills.names, ("demo",))
        self.assertIn("Updated prompt", host.planes.current.agent._context._system_prompt)
        self.assertEqual([role.name for role in host.planes.current.plugin_agents], ["example:reviewer"])
        self.assertEqual(host.sessions.session.items, [])
        self.assertEqual(host.sessions.session.turns, {})

    def test_refresh_reconnects_and_rediscovers_mcp_with_unchanged_configuration(self) -> None:
        config_path = self.root / "agent_config.json"
        config = json.loads(config_path.read_text(encoding="utf-8"))
        config["mcp"] = {"enabled": True, "servers": {"fake": {
            "transport": "stdio", "command": sys.executable,
            "args": [str(Path(__file__).with_name("fake_mcp_server.py"))],
        }}}
        config_path.write_text(json.dumps(config), encoding="utf-8")
        host = self.bridge.host
        first = host.planes.ensure(host.sessions)

        self.bridge._refresh_runtime()

        second = host.planes.current
        self.assertIsNot(second.mcp, first.mcp)
        self.assertEqual(second.mcp.config, first.mcp.config)
        statuses = [item["status"] for item in emitted(self.stdout) if item["type"] == "mcp_server_status"]
        self.assertEqual(statuses.count("ready"), 2)
        self.assertIn("closed", statuses)
        result = second.agent._tools.execute(ToolCall("echo", "mcp__fake__echo", {"text": "reconnected"}))
        self.assertIsNone(result.error)
        self.assertEqual(result.output["structured_content"], {"echo": "reconnected"})

    def test_failed_refresh_reports_error_and_can_be_retried(self) -> None:
        host = self.bridge.host
        host.planes.ensure(host.sessions)
        with patch("agent_runtime.plane_manager.Agent", side_effect=RuntimeError("bad assembly")):
            self.bridge._refresh_runtime()
        failure = emitted(self.stdout)[-1]
        self.assertEqual(failure["type"], "runtime_refresh_failed")
        self.assertEqual(failure["error"]["message"], "bad assembly")
        self.assertEqual(failure["runtime"]["phase"], "failed")
        self.assertIsNone(host.planes.current)

        self.bridge._refresh_runtime()

        self.assertEqual(emitted(self.stdout)[-1]["type"], "runtime_refreshed")
        self.assertIsNotNone(host.planes.current)

    def test_runtime_rejects_refresh_during_a_turn(self) -> None:
        host = self.bridge.host
        plane = host.planes.ensure(host.sessions)
        host.scene_tasks.turn_id = "busy"
        try:
            with self.assertRaisesRegex(RuntimeError, "during a scene task"):
                host.refresh_runtime()
            self.assertIs(host.planes.current, plane)
        finally:
            host.scene_tasks.turn_id = None

    def test_refresh_command_is_dispatched_without_a_scene_task_start(self) -> None:
        with patch.object(self.bridge, "read_message", side_effect=[
            {"type": "open_session", "session_id": None},
            decode('{"type":"runtime_refresh"}'), None,
        ]):
            self.bridge.serve()
        self.assertEqual(emitted(self.stdout)[-1]["type"], "runtime_refreshed")
        self.assertEqual(self.bridge.host.sessions.session.items, [])


class SubagentRoleStartTest(BridgeTestCase):
    """Only enabled roles reach the model's subagent schema."""

    def offered_roles(self, roles: dict) -> list[str]:
        directory = self.enterContext(tempfile.TemporaryDirectory())
        bridge, _ = self.make_bridge([], Path(directory))
        bridge.open_session(
            open_session_message(
                Path(directory),
                agent_config={
                    "max_same_tool_calls": 5,
                    "output_reserve_tokens": 100,
                    "main_agent": {"tools": {"subagent": True}},
                    "subagent_roles": roles,
                },
            )
        )
        plane = bridge.host.planes.ensure(bridge.host.sessions)
        subagents = plane.agent._tools._context.subagents
        if subagents is None:
            return []
        return [role.name for role in subagents.roles]

    def test_offers_every_enabled_role(self) -> None:
        self.assertEqual(
            self.offered_roles(
                {
                    "researcher": {"description": "Reads.", "tools": {}},
                    "coder": {
                        "enabled": True,
                        "description": "Writes.",
                        "tools": {},
                    },
                }
            ),
            ["researcher", "coder"],
        )

    def test_omits_a_disabled_role(self) -> None:
        self.assertEqual(
            self.offered_roles(
                {
                    "researcher": {"description": "Reads.", "tools": {}},
                    "coder": {
                        "enabled": False,
                        "description": "Writes.",
                        "tools": {},
                    },
                }
            ),
            ["researcher"],
        )

    def test_disabling_every_role_removes_the_subagent_tool(self) -> None:
        """With no role left there is nothing to delegate to."""
        directory = self.enterContext(tempfile.TemporaryDirectory())
        bridge, _ = self.make_bridge([], Path(directory))
        bridge.open_session(
            open_session_message(
                Path(directory),
                agent_config={
                    "max_same_tool_calls": 5,
                    "output_reserve_tokens": 100,
                    "main_agent": {"tools": {"subagent": True}},
                    "subagent_roles": {
                        "researcher": {
                            "enabled": False,
                            "description": "Reads.",
                            "tools": {},
                        }
                    },
                },
            )
        )
        plane = bridge.host.planes.ensure(bridge.host.sessions)

        self.assertEqual(
            [definition.name for definition in plane.agent._tools.definitions],
            [],
        )

    def test_runtime_tools_are_registered_only_for_the_main_agent(self) -> None:
        directory = self.enterContext(tempfile.TemporaryDirectory())
        bridge, _ = self.make_bridge([], Path(directory))
        bridge.open_session(
            open_session_message(
                Path(directory),
                agent_config={
                    "max_same_tool_calls": 5,
                    "output_reserve_tokens": 100,
                    "main_agent": {"tools": {"subagent": True, "job_control": True, "update_plan": True}},
                    "subagent_roles": {
                        "researcher": {
                            "description": "Reads.",
                            "tools": {"read_file": True},
                        }
                    },
                },
            )
        )
        plane = bridge.host.planes.ensure(bridge.host.sessions)

        main_names = {
            definition.name for definition in plane.agent._tools.definitions
        }
        subagent = plane.agent._tools._context.subagents
        assert subagent is not None
        role = subagent.roles.get("researcher")
        role_context = plane.agent._tools._context
        role_names = {
            definition.name
            for definition in subagent._catalog.select(
                role.tools, role_context
            ).definitions
        }

        self.assertIn("update_plan", main_names)
        self.assertIn("job_control", main_names)
        self.assertNotIn("update_plan", role_names)
        self.assertNotIn("job_control", role_names)
        self.assertNotIn("remember", role_names)


class PluginAgentStartTest(BridgeTestCase):
    def test_assembles_plugin_agent_with_selected_main_provider(self) -> None:
        directory = self.enterContext(tempfile.TemporaryDirectory())
        root = Path(directory)
        plugin = root / "plugins" / "review-kit"
        agents = plugin / "agents"
        agents.mkdir(parents=True)
        (plugin / "plugin.json").write_text(
            json.dumps(
                {
                    "name": "review-kit",
                    "components": {"agents": ["agents/reviewer.md"]},
                }
            ),
            encoding="utf-8",
        )
        (agents / "reviewer.md").write_text(
            "---\nname: reviewer\ndescription: Review changes.\n---\n\n"
            "System instructions for reviewer.\n",
            encoding="utf-8",
        )
        bridge, _ = self.make_bridge([], root)
        bridge.open_session(
            open_session_message(
                root,
                agent_config={
                    "max_same_tool_calls": 5,
                    "output_reserve_tokens": 100,
                    "main_agent": {"tools": {"subagent": True}},
                },
                provider_config={
                    "main_agent": {"provider": "first"},
                    "providers": {
                        "first": {
                            "model": "openai/first",
                            "max_context_tokens": 1000,
                        },
                        "second": {
                            "model": "openai/second",
                            "max_context_tokens": 1000,
                        },
                    },
                },
            )
        )

        bridge.host.change_provider("second")
        plane = bridge.host.planes.ensure(bridge.host.sessions)
        runtime = plane.agent._tools._context.subagents
        assert runtime is not None
        reviewer = runtime.roles.get("review-kit:reviewer")

        self.assertEqual(reviewer.description, "Review changes.")
        self.assertEqual(reviewer.instructions, "System instructions for reviewer.")
        self.assertEqual(reviewer.tools, ROLE_TOOL_NAMES)
        self.assertIs(reviewer.provider, plane.provider)
        self.assertEqual(plane.provider.model_name, "openai/second")


if __name__ == "__main__":
    unittest.main()
