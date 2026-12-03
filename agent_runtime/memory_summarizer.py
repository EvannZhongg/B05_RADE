"""Bind scene-memory extraction to the shared model and cancellation mechanisms."""

import json
import re
from dataclasses import replace
from importlib.resources import files
from pathlib import Path
from typing import Callable

from agent_core.auxiliary import AuxiliaryCallTracker
from agent_core.llm import AuxiliaryModelCall, LLMProvider, LLMRequest, with_generation_limit
from agent_core.session import Message
from rade_tasks.memory.database import encode_json as _json
from rade_tasks.memory.evidence import summary_content
from rade_tasks.memory.summaries import SceneEvidence, SummaryError, SummaryResult, summarize_scene_run, validate_output
from rade_tasks.memory.summary_schema import SUMMARY_SCHEMA


SECRET_KEYS = {"api_key", "apikey", "authorization", "access_token", "refresh_token",
               "password", "secret", "token"}
DROP_KEYS = {"provider_data", "reasoning", "source_path", "output_path", "task_metrics"}
SECRET_PATTERN = re.compile(r"(?i)(bearer\s+)[^\s\"']+|(sk-[A-Za-z0-9_-]{8,})|"
                            r"((?:api[_-]?key|password|secret|token)[\"']?\s*[:=]\s*[\"']?)[^\s,\"']+")
PATH_PATTERN = re.compile(r"(?i)(?:[A-Z]:\\[^\s\"']+|(?<![:/])/(?:[^\s/\"']+/)+[^\s\"']+)")


def _safe(value: object) -> object:
    if isinstance(value, dict):
        return {key: "[REDACTED]" if key.lower() in SECRET_KEYS else _safe(item)
                for key, item in value.items() if key.lower() not in DROP_KEYS}
    if isinstance(value, (list, tuple)):
        return [_safe(item) for item in value]
    if isinstance(value, str):
        value = SECRET_PATTERN.sub(lambda m: (m.group(1) or m.group(3) or "") + "[REDACTED]", value)
        return PATH_PATTERN.sub("[LOCAL_PATH]", value)
    return value


def _model_run(run: dict[str, object]) -> dict[str, object]:
    return _safe({key: value for key, value in run.items() if key != "error_json"} |
                 ({"error": json.loads(run["error_json"])} if run.get("error_json") else {}))


class MemorySummarizer:
    def __init__(self, provider: LLMProvider, *, prompt: str | None = None,
                 max_generation_tokens: int | None = None,
                 max_input_tokens: int = 16384,
                 output_reserve_tokens: int = 8192,
                 on_call: Callable[[AuxiliaryModelCall], None] | None = None) -> None:
        if type(max_input_tokens) is not int or max_input_tokens < 1:
            raise ValueError("max_input_tokens must be a positive integer")
        if type(output_reserve_tokens) is not int or output_reserve_tokens < 1:
            raise ValueError("output_reserve_tokens must be a positive integer")
        if max_generation_tokens is not None and (
            type(max_generation_tokens) is not int or max_generation_tokens < 1
        ):
            raise ValueError("max_generation_tokens must be a positive integer or null")
        self.provider = provider
        self.prompt = prompt if prompt is not None else files("rade_tasks.memory").joinpath("summarizer_prompt.md").read_text(encoding="utf-8")
        self.max_generation_tokens = max_generation_tokens
        self.max_input_tokens = max_input_tokens
        self.output_reserve_tokens = output_reserve_tokens
        self.on_call = on_call

    def summarize(self, database: Path, scene_run_id: str, *,
                  check_cancelled: Callable[[], None] | None = None) -> SummaryResult:
        cancelled = check_cancelled or (lambda: None)
        return summarize_scene_run(database, scene_run_id, lambda evidence: self._generate(evidence, cancelled))

    def _generate(self, evidence: SceneEvidence, cancelled: Callable[[], None]) -> list[dict[str, object]]:
        with AuxiliaryCallTracker(self.on_call, task="memory", scope=str(evidence.scene_run["scene_run_id"])) as call:
            cancelled()
            selected = []
            prompt = self.prompt + "\nReturn one JSON object, for example {\"memories\": []}.\nJSON Schema:\n" + _json(SUMMARY_SCHEMA)
            base_request = with_generation_limit(
                LLMRequest(prompt, (), json_output=True,
                           response_schema=SUMMARY_SCHEMA if self.provider.supports_response_schema else None),
                self.provider, self.max_generation_tokens,
            )
            limit = base_request.max_generation_tokens
            if limit is not None and limit < 1:
                raise SummaryError("provider output token limit is invalid")
            # Reserving context for generation does not impose a response length cap.
            reserve = max(self.output_reserve_tokens, limit or 0)
            input_budget = min(self.max_input_tokens, self.provider.max_context_tokens - reserve - 1)

            def request_for(items):
                return replace(base_request, messages=(Message("user", _json({
                    "scene_run": _model_run(evidence.scene_run), "evidence": items,
                    "existing_memories": _safe(evidence.existing_memories),
                })),))

            request = request_for(selected)
            if self.provider.count_input_tokens(request) > input_budget:
                raise SummaryError("context_budget_exceeded: summary instructions exceed available input budget")
            for item in evidence.items:
                cancelled()
                candidate = {"source_type": item.source_type, "source_id": item.source_id,
                             "evidence_type": item.evidence_type, "content": _safe(summary_content(item.evidence_type, item.content))}
                proposed = request_for([*selected, candidate])
                if self.provider.count_input_tokens(proposed) <= input_budget:
                    selected.append(candidate)
                    request = proposed
            if not selected:
                raise SummaryError("context_budget_exceeded: no domain evidence fits the summary input budget")
            response = call.response = self.provider.stream_cancellable(request, lambda _text: None, None, cancelled)
            if response.tool_calls:
                raise SummaryError("model tool calls are not allowed")
            if not response.content:
                raise SummaryError("model returned empty content")
            memories = validate_output(response.content,
                                        {(item["source_type"], item["source_id"]) for item in selected})
            for memory in memories:
                if memory.get("revision_of") and memory["revision_of"] not in {item["memory_id"] for item in evidence.existing_memories}:
                    raise SummaryError("revision_of must reference a supplied existing memory")
        cancelled()
        return memories
