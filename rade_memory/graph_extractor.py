"""Extract read-only graph candidates from a previously validated evidence bundle."""

import json
import math
import re
from dataclasses import asdict
from importlib.resources import files
from typing import Callable

from agent_core.auxiliary import AuxiliaryCallTracker
from agent_core.llm import AuxiliaryModelCall, LLMProvider, LLMRequest
from agent_core.session import Message

from .graph_candidate_models import (CandidateEvidenceRef, ENTITY_TYPES, RELATION_TYPES,
                                     GraphEntityCandidate, GraphExtractionResult, GraphRelationCandidate)
from .graph_evidence import ValidatedEvidenceBundle


class GraphExtractionError(ValueError):
    """Candidate extraction failed without modifying the graph database."""


_SECRET_KEYS = ("api_key", "authorization", "access_token", "refresh_token", "password",
                "secret", "token", "provider_data", "reasoning", "source_path", "output_path")
_BEARER = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/-]+")
_KEY = re.compile(r"\b(?:sk-[A-Za-z0-9_-]{12,}|sk-proj-[A-Za-z0-9_-]+)\b")
_INLINE_SECRET = re.compile(
    r"(?i)\b(?:api[_-]?key|authorization|access[_-]?token|refresh[_-]?token|password|secret|token)"
    r"\s*[\\\"']*\s*[:=]\s*(?:(?:Basic|Bearer)\s+)?[\\\"']*[^\s,;\"'<>}\\]+"
)
_PATH = re.compile(r"(?i)(?:file:(?:/{2,3}|\\{2,3})|(?<![A-Za-z0-9])[A-Za-z]:[\\/]|\\\\[A-Za-z0-9_.-]+\\|(?<![A-Za-z0-9/])/(?!/))[^\s\"'<>]+")
_UNICODE_ESCAPE = re.compile(r"\\u([0-9a-fA-F]{4})")
_SENSITIVE_ASSIGNMENT = re.compile(r"(?i)\b(?:api[_-]?key|authorization|access[_-]?token|refresh[_-]?token|password|secret|token)\s*[\\\"']*\s*[:=]")
_MAX_TEXT = 3000
_MAX_INPUT_TEXT = 100_000
_MAX_ERROR_EXCERPT = 800
_MAX_JSON_FRAGMENTS = 32
_MAX_JSON_DEPTH = 6
_MAX_ANCHORS = 512


def _redact_path(match: re.Match[str]) -> str:
    if match.group().startswith("/") and match.string[:match.start()].lower().endswith(("http:", "https:")):
        return match.group()
    token = match.group()
    path = token.rstrip(".,;:!?)]}")
    return "[REDACTED_PATH]" + token[len(path):]


def _contains_local_path(value: str) -> bool:
    return any(_redact_path(match) != match.group() for match in _PATH.finditer(value))


def _unescape_for_safety(value: str) -> str:
    # At most two textual JSON escaping layers are useful to the model.
    for _ in range(2):
        decoded = _UNICODE_ESCAPE.sub(lambda match: chr(int(match.group(1), 16)), value)
        decoded = decoded.replace('\\\\"', '"').replace('\\"', '"').replace("\\'", "'")
        if decoded == value:
            break
        value = decoded
    return value


def _safe_json_value(value: object, depth: int) -> object:
    if depth > _MAX_JSON_DEPTH:
        raise GraphExtractionError("unsafe_model_context")
    if isinstance(value, dict):
        return {str(key): ("[REDACTED]" if any(word in str(key).lower() for word in _SECRET_KEYS)
                            else _safe_json_value(item, depth + 1)) for key, item in value.items()}
    if isinstance(value, list):
        return [_safe_json_value(item, depth + 1) for item in value]
    if isinstance(value, str):
        return _safe_text(value, depth + 1)
    return value


def _safe_embedded_json(value: str, depth: int) -> str:
    decoder = json.JSONDecoder()
    result = []
    start = cursor = fragments = attempts = 0
    while cursor < len(value):
        if value[cursor] not in "{[":
            cursor += 1
            continue
        attempts += 1
        if attempts > _MAX_JSON_FRAGMENTS * 4:
            raise GraphExtractionError("unsafe_model_context")
        try:
            parsed, consumed = decoder.raw_decode(value[cursor:])
        except (ValueError, RecursionError):
            cursor += 1
            continue
        fragments += 1
        if fragments > _MAX_JSON_FRAGMENTS:
            raise GraphExtractionError("unsafe_model_context")
        result.append(value[start:cursor])
        try:
            result.append(json.dumps(_safe_json_value(parsed, depth + 1), ensure_ascii=False,
                                     separators=(",", ":"), allow_nan=False))
        except (ValueError, TypeError, RecursionError) as error:
            raise GraphExtractionError("unsafe_model_context") from error
        cursor += consumed
        start = cursor
    result.append(value[start:])
    return "".join(result)


def _safe_text(value: str, depth: int = 0) -> str:
    if len(value) > _MAX_INPUT_TEXT:
        raise GraphExtractionError("unsafe_model_context")
    if depth > _MAX_JSON_DEPTH:
        raise GraphExtractionError("unsafe_model_context")
    value = _unescape_for_safety(value)
    value = _safe_embedded_json(value, depth)
    value = _BEARER.sub("[REDACTED]", value)
    value = _KEY.sub("[REDACTED]", value)
    value = _INLINE_SECRET.sub("[REDACTED]", value)
    value = _PATH.sub(_redact_path, value)
    if len(value) > _MAX_TEXT:
        value = value[:_MAX_TEXT] + " [TRUNCATED]"
    return value


def _safe(value: object) -> object:
    if isinstance(value, dict):
        return {str(key): ("[REDACTED]" if any(word in str(key).lower() for word in _SECRET_KEYS)
                            else _safe(item)) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_safe(item) for item in value]
    if isinstance(value, str):
        return _safe_text(value)
    if value is None or isinstance(value, (int, float, bool)):
        return value
    return _safe_text(str(value))


def _error_excerpt(content: str) -> str:
    """Keep a short error explanation; never forward an entire archived log."""
    if len(content) > _MAX_INPUT_TEXT:
        raise GraphExtractionError("unsafe_model_context")
    try:
        parsed = json.loads(content)
    except (ValueError, TypeError):
        excerpt = content
    else:
        if isinstance(parsed, dict):
            excerpt = " ".join(str(parsed[key]) for key in ("message", "error", "description", "explanation", "text")
                               if key in parsed and isinstance(parsed[key], str))
        else:
            excerpt = str(parsed) if isinstance(parsed, str) else ""
    return _safe_text(excerpt[:_MAX_ERROR_EXCERPT] + (" [TRUNCATED]" if len(excerpt) > _MAX_ERROR_EXCERPT else ""))


def _strict_json(text: str) -> object:
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise GraphExtractionError(f"duplicate JSON key: {key}")
            result[key] = value
        return result
    try:
        return json.loads(text, object_pairs_hook=pairs,
                          parse_constant=lambda value: (_ for _ in ()).throw(GraphExtractionError(f"invalid JSON number: {value}")))
    except (ValueError, TypeError) as error:
        raise GraphExtractionError(f"invalid model JSON: {error}") from error


def _refs(evidence: ValidatedEvidenceBundle) -> tuple[CandidateEvidenceRef, ...]:
    return tuple(CandidateEvidenceRef(ref.source_type, ref.source_id)
                 for ref in evidence.source.evidence_references)


def _allowed_refs(evidence: ValidatedEvidenceBundle) -> set[CandidateEvidenceRef]:
    current = set(_refs(evidence))
    documents = {CandidateEvidenceRef("raw_document", item.record.document_id)
                 for item in evidence.validated_documents
                 if item.direct_reference and item.record.document_type != "model_output"}
    events = {CandidateEvidenceRef("interaction_event", item.record.event_id)
              for item in evidence.validated_events}
    return current & (documents | events)


def _assert_safe_identities(evidence: ValidatedEvidenceBundle, allowed: set[CandidateEvidenceRef]) -> None:
    # Identity values must stay exact for later evidence citations. Reject an
    # unsafe identity rather than silently redacting it into a different ID.
    identities = [evidence.source.memory.memory_id]
    identities.extend(ref.source_id for ref in allowed)
    identities.extend(item.record.document_id for item in evidence.validated_documents
                      if item.record.document_type != "model_output")
    identities.extend(item.record.event_id for item in evidence.validated_events)
    identities.extend(fact.experiment_id for fact in evidence.experiment_facts)
    identities.extend(fact.strategy_id for fact in evidence.experiment_facts if fact.strategy_id)
    identities.extend(item.reflection_id for item in evidence.authoritative_reflections)
    if evidence.source.scene_run is not None:
        identities.append(evidence.source.scene_run.scene_run_id)
    if any(_safe_text(identity) != identity for identity in identities):
        raise GraphExtractionError("unsafe_model_context")


def _anchors(evidence: ValidatedEvidenceBundle) -> tuple[GraphEntityCandidate, ...]:
    source = evidence.source
    direct = _allowed_refs(evidence)
    anchors = []
    version_content = _strict_json(source.memory_version.content_json)
    if not isinstance(version_content, dict):
        raise GraphExtractionError("invalid memory version content")
    if evidence.scene is not None and source.scene_run is not None:
        ref = CandidateEvidenceRef("raw_document", evidence.scene_document_id) if evidence.scene_document_id else None
        anchors.append(GraphEntityCandidate("a_scenario", "Scenario", source.scene_run.scene_filename or source.scene_run.scene_run_id,
                                            "Verified original scene", evidence_refs=(ref,) if ref in direct else (),
                                            anchor={"scene_run_id": source.scene_run.scene_run_id,
                                                    "scene_document_id": evidence.scene_document_id,
                                                    "level": "integrity_verified"}))
    title = version_content.get("title")
    if not isinstance(title, str) or not title.strip():
        raise GraphExtractionError("memory version title is missing")
    anchors.append(GraphEntityCandidate("a_experience", "Experience", title.strip(),
                                        "Memory rule candidate; not independently validated",
                                        evidence_refs=tuple(sorted(direct, key=lambda ref: (ref.source_type, ref.source_id))),
                                        anchor={"memory_id": source.memory.memory_id,
                                                "memory_version": source.memory_version.version,
                                                "level": "candidate"}))
    if len(evidence.experiment_facts) > _MAX_ANCHORS:
        raise GraphExtractionError("too many experiment anchors")
    strategy_ids = sorted({fact.strategy_id for fact in evidence.experiment_facts if fact.strategy_id})
    for index, strategy_id in enumerate(strategy_ids, 1):
        refs = tuple(sorted({CandidateEvidenceRef("interaction_event", fact.submission_event_id)
                             for fact in evidence.experiment_facts if fact.strategy_id == strategy_id
                             and fact.submission_event_id is not None} & direct,
                            key=lambda ref: (ref.source_type, ref.source_id)))
        anchors.append(GraphEntityCandidate(f"a_strategy_{index}", "Strategy", strategy_id,
                                            "Observed strategy identity from experiment submission",
                                            evidence_refs=refs,
                                            anchor={"strategy_id": strategy_id, "level": "integrity_verified"}))
    for index, fact in enumerate(sorted(evidence.experiment_facts, key=lambda item: item.experiment_id), 1):
        refs = tuple(ref for ref in (CandidateEvidenceRef("interaction_event", fact.submission_event_id)
                                    if fact.submission_event_id else None,
                                    CandidateEvidenceRef("interaction_event", fact.completion_event_id)
                                    if fact.completion_event_id else None) if ref in direct)
        anchors.append(GraphEntityCandidate(f"a_experiment_{index}", "Experiment", fact.experiment_id,
                                            f"Experiment status: {fact.status}; verification: {fact.level}",
                                            evidence_refs=refs,
                                            anchor={"experiment_id": fact.experiment_id, "strategy_id": fact.strategy_id,
                                                    "status": fact.status, "level": fact.level}))
        if fact.status == "completed" and fact.level in {"reported_completed", "result_recomputed"}:
            score = fact.expected_value if fact.expected_value is not None and math.isfinite(fact.expected_value) else None
            outcome_refs = tuple(ref for ref in (CandidateEvidenceRef("interaction_event", fact.completion_event_id)
                                                  if fact.completion_event_id else None,
                                                  CandidateEvidenceRef("raw_document", fact.allocation_document_id)
                                                  if fact.allocation_document_id else None) if ref in direct)
            anchors.append(GraphEntityCandidate(f"a_outcome_{index}", "Outcome", f"Outcome of {fact.experiment_id}",
                                                f"Recorded result; verification: {fact.level}",
                                                properties={"expected_value": score} if score is not None else {},
                                                evidence_refs=outcome_refs,
                                                anchor={"experiment_id": fact.experiment_id,
                                                        "allocation_document_id": fact.allocation_document_id,
                                                        "level": fact.level}))
    return tuple(anchors)


def _context(evidence: ValidatedEvidenceBundle, anchors: tuple[GraphEntityCandidate, ...]) -> dict:
    direct = _allowed_refs(evidence)
    # The memory row can represent a newer revision than the selected version.
    version_content = _strict_json(evidence.source.memory_version.content_json)
    if not isinstance(version_content, dict):
        raise GraphExtractionError("invalid memory version content")
    documents = []
    for item in evidence.validated_documents:
        record = item.record
        role = "direct" if item.direct_reference and CandidateEvidenceRef("raw_document", record.document_id) in direct else "context"
        if record.document_type == "model_output":
            continue
        document = {"source_type": "raw_document", "source_id": record.document_id,
                    "role": role, "document_type": record.document_type, "level": item.level}
        if record.document_type == "error":
            excerpt = _error_excerpt(record.content)
            if excerpt:
                document["content"] = excerpt
            else:
                document["content_omitted"] = True
        else:
            document["content_omitted"] = True
        documents.append(document)
    events = [{"source_type": "interaction_event", "source_id": item.record.event_id,
               "role": "direct" if CandidateEvidenceRef("interaction_event", item.record.event_id) in direct else "context",
               "event_type": item.record.event_type, "level": item.level, "payload_omitted": True}
              for item in evidence.validated_events]
    reflections = [{"reflection_id": item.reflection_id,
                    "status": item.status, "record_matched": item.record_matched,
                    "authority_verified": item.authority_verified,
                    "knowledge_id": item.knowledge_id if item.authority_verified else None}
                   for item in evidence.authoritative_reflections]
    fact_fields = ("experiment_id", "status", "level", "strategy_id", "expected_value",
                   "submission_event_id", "completion_event_id", "allocation_document_id")
    facts = [{key: getattr(item, key) for key in fact_fields} for item in evidence.experiment_facts]
    context = {"memory": {"memory_id": evidence.source.memory.memory_id,
                       "version": evidence.source.memory_version.version,
                       **{key: _safe(version_content.get(key)) for key in
                          ("title", "summary", "problem", "cause", "strategy", "outcome", "experience_rule")}},
            "direct_evidence_allowlist": [asdict(ref) for ref in sorted(direct, key=lambda ref: (ref.source_type, ref.source_id))],
            "documents": documents, "events": events, "experiment_facts": facts,
            "authoritative_reflections": reflections,
            "issues": [{"code": item.code, "source_id": item.source_id} for item in evidence.issues],
            "anchors": [asdict(item) for item in anchors],
            "entity_types": sorted(ENTITY_TYPES), "relation_types": sorted(RELATION_TYPES)}
    return _safe(context)


def _assert_safe_request(request: LLMRequest) -> None:
    """Check the exact request before even exposing it to token counting."""
    if (request.tools or len(request.messages) != 1 or request.messages[0].role != "user"
            or request.messages[0].reasoning is not None or request.messages[0].provider_data
            or request.messages[0].tool_calls):
        raise GraphExtractionError("unsafe_model_context")
    try:
        data = json.loads(request.messages[0].content)
    except (ValueError, TypeError) as error:
        raise GraphExtractionError("unsafe_model_context") from error
    required = {"memory", "direct_evidence_allowlist", "documents", "events", "experiment_facts",
                "authoritative_reflections", "issues", "anchors", "entity_types", "relation_types"}
    if not isinstance(data, dict) or set(data) != required:
        raise GraphExtractionError("unsafe_model_context")
    memory_fields = {"memory_id", "version", "title", "summary", "problem", "cause",
                     "strategy", "outcome", "experience_rule"}
    fact_fields = {"experiment_id", "status", "level", "strategy_id", "expected_value",
                   "submission_event_id", "completion_event_id", "allocation_document_id"}
    reflection_fields = {"reflection_id", "status", "record_matched", "authority_verified", "knowledge_id"}
    if not isinstance(data["memory"], dict) or set(data["memory"]) != memory_fields:
        raise GraphExtractionError("unsafe_model_context")
    for field, fields in (("experiment_facts", fact_fields), ("authoritative_reflections", reflection_fields),
                          ("issues", {"code", "source_id"}),
                          ("direct_evidence_allowlist", {"source_type", "source_id"})):
        if (not isinstance(data[field], list)
                or any(not isinstance(item, dict) or set(item) != fields for item in data[field])):
            raise GraphExtractionError("unsafe_model_context")
    document_fields = {"source_type", "source_id", "role", "document_type", "level"}
    event_fields = {"source_type", "source_id", "role", "event_type", "level", "payload_omitted"}
    if (not isinstance(data["documents"], list) or not isinstance(data["events"], list)
            or not isinstance(data["anchors"], list)):
        raise GraphExtractionError("unsafe_model_context")
    if any(not isinstance(item, dict) or not document_fields.issubset(item)
           or set(item) - document_fields - {"content", "content_omitted"}
           or ("content" in item) == ("content_omitted" in item)
           for item in data["documents"]):
        raise GraphExtractionError("unsafe_model_context")
    if any(not isinstance(item, dict) or set(item) != event_fields for item in data["events"]):
        raise GraphExtractionError("unsafe_model_context")

    def inspect(value: object) -> None:
        if isinstance(value, dict):
            for key, item in value.items():
                inspect(key)
                inspect(item)
        elif isinstance(value, list):
            for item in value:
                inspect(item)
        elif isinstance(value, str):
            decoded = _unescape_for_safety(value)
            if (_KEY.search(decoded) or _BEARER.search(decoded) or _contains_local_path(decoded)
                    or _SENSITIVE_ASSIGNMENT.search(decoded)):
                raise GraphExtractionError("unsafe_model_context")

    inspect(request.system_prompt)
    inspect(data)


def _parse_refs(value: object, allowed: set[CandidateEvidenceRef]) -> tuple[CandidateEvidenceRef, ...]:
    if not isinstance(value, list) or not value:
        raise GraphExtractionError("model candidates need direct evidence refs")
    refs = []
    for item in value:
        if not isinstance(item, dict) or set(item) != {"source_type", "source_id"}:
            raise GraphExtractionError("invalid evidence ref fields")
        if (not isinstance(item["source_type"], str) or item["source_type"] not in {"raw_document", "interaction_event"}
                or not isinstance(item["source_id"], str)):
            raise GraphExtractionError("invalid evidence ref identity")
        ref = CandidateEvidenceRef(item["source_type"], item["source_id"])
        if ref not in allowed:
            raise GraphExtractionError(f"non-current or unknown direct evidence: {ref.source_type}:{ref.source_id}")
        refs.append(ref)
    if len(set(refs)) != len(refs):
        raise GraphExtractionError("duplicate evidence ref")
    return tuple(refs)


def _parse_output(text: str, anchors: tuple[GraphEntityCandidate, ...],
                  allowed: set[CandidateEvidenceRef]) -> tuple[tuple[GraphEntityCandidate, ...], tuple[GraphRelationCandidate, ...]]:
    value = _strict_json(text)
    if not isinstance(value, dict) or set(value) != {"entities", "relations"}:
        raise GraphExtractionError("model output must contain only entities and relations")
    if not isinstance(value["entities"], list) or not isinstance(value["relations"], list):
        raise GraphExtractionError("entities and relations must be arrays")
    if len(value["entities"]) > 12 or len(value["relations"]) > 24:
        raise GraphExtractionError("model candidate count exceeds limit")
    entities = list(anchors)
    ids = {item.local_id for item in entities}
    for item in value["entities"]:
        if not isinstance(item, dict) or set(item) != {"local_id", "entity_type", "name", "description", "evidence_refs"}:
            raise GraphExtractionError("invalid model entity fields")
        local_id, kind, name, description = (item[key] for key in ("local_id", "entity_type", "name", "description"))
        if (not isinstance(local_id, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,63}", local_id)
                or local_id in ids or not isinstance(kind, str) or kind not in {"Problem", "Cause"}
                or not isinstance(name, str) or not name.strip()
                or (description is not None and not isinstance(description, str))):
            raise GraphExtractionError("invalid or duplicate model entity")
        ids.add(local_id)
        entities.append(GraphEntityCandidate(local_id, kind, name.strip(), description,
                                             evidence_refs=_parse_refs(item["evidence_refs"], allowed), origin="llm"))
    relations = []
    for item in value["relations"]:
        if not isinstance(item, dict) or set(item) != {"source_local_id", "target_local_id", "relation_type", "rationale", "evidence_refs"}:
            raise GraphExtractionError("invalid model relation fields")
        source, target, kind, rationale = (item[key] for key in ("source_local_id", "target_local_id", "relation_type", "rationale"))
        if (not isinstance(source, str) or source not in ids or not isinstance(target, str) or target not in ids
                or not isinstance(kind, str) or kind not in RELATION_TYPES
                or not isinstance(rationale, str) or not rationale.strip()):
            raise GraphExtractionError("invalid model relation")
        relations.append(GraphRelationCandidate(source, target, kind, rationale.strip(),
                                                _parse_refs(item["evidence_refs"], allowed)))
    return tuple(entities), tuple(relations)


class GraphExtractor:
    def __init__(self, provider: LLMProvider, *, prompt: str | None = None,
                 max_generation_tokens: int = 2048,
                 on_call: Callable[[AuxiliaryModelCall], None] | None = None) -> None:
        if type(max_generation_tokens) is not int or not 1 <= max_generation_tokens <= 2048:
            raise ValueError("max_generation_tokens must be between 1 and 2048")
        self.provider = provider
        self.prompt = prompt if prompt is not None else files("rade_memory").joinpath("graph_prompt.md").read_text(encoding="utf-8")
        self.max_generation_tokens = max_generation_tokens
        self.on_call = on_call

    def extract(self, evidence: ValidatedEvidenceBundle, *,
                check_cancelled: Callable[[], None] | None = None) -> GraphExtractionResult:
        if not isinstance(evidence, ValidatedEvidenceBundle) or not isinstance(evidence.fingerprint, str) or not evidence.fingerprint:
            raise GraphExtractionError("a validated evidence bundle is required")
        cancelled = check_cancelled or (lambda: None)
        cancelled()
        allowed = _allowed_refs(evidence)
        _assert_safe_identities(evidence, allowed)
        anchors = _anchors(evidence)
        context = _context(evidence, anchors)
        try:
            content = json.dumps(context, ensure_ascii=False, sort_keys=True, allow_nan=False)
        except (ValueError, TypeError) as error:
            raise GraphExtractionError(f"invalid verified context: {error}") from error
        provider_limit = self.provider.max_output_tokens
        limit = min(self.max_generation_tokens, provider_limit) if provider_limit is not None else self.max_generation_tokens
        if type(limit) is not int or limit < 1:
            raise GraphExtractionError("provider output token limit is invalid")
        request = LLMRequest(self.prompt, (Message("user", content),), tools=(), max_generation_tokens=limit)
        _assert_safe_request(request)
        input_tokens = self.provider.count_input_tokens(request)
        if type(input_tokens) is not int or input_tokens < 0 or input_tokens + limit > self.provider.max_context_tokens:
            raise GraphExtractionError("context_budget_exceeded")
        cancelled()
        with AuxiliaryCallTracker(self.on_call, task="memory",
                                  scope=f"graph_extract:{evidence.source.memory.memory_id}") as call:
            response = call.response = self.provider.stream_cancellable(request, lambda _text: None, None, cancelled)
            cancelled()
            if response.tool_calls:
                raise GraphExtractionError("model tool calls are not allowed")
            if not isinstance(response.content, str) or not response.content:
                raise GraphExtractionError("model returned empty content")
            entities, relations = _parse_output(response.content, anchors, allowed)
            cancelled()
        return GraphExtractionResult(evidence.source.memory.memory_id, evidence.source.memory_version.version,
                                     evidence.fingerprint, entities, relations, input_tokens,
                                     response.usage.output_tokens if response.usage else None)
