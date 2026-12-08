"""Author algorithm sources without exposing general workspace mutation."""

from pathlib import Path

from agent_core.path_utils import path_for_comparison
from agent_core.tools import JSONValue, Tool, ToolDefinition, ToolExecutionContext
from agent_core.tools.files import replace_unique_text, write_workspace_text

from .scene_tool import SceneToolContext


def _source_path(context: ToolExecutionContext, path: object) -> Path:
    if not isinstance(path, str) or not path:
        raise ValueError("path must be a non-empty relative algorithm source path")
    source = context.workspace.resolve_path(path)
    relative = path_for_comparison(source).relative_to(path_for_comparison(context.workspace.path))
    if len(relative.parts) < 2 or relative.parts[0] != "algorithms" or source.suffix != ".py":
        raise ValueError("Algorithm sources must be .py files under algorithms/ in this run's files directory")
    return source


class AlgorithmWriteTool(Tool):
    name = "algorithm_write"

    def available(self, context: ToolExecutionContext) -> bool:
        return isinstance(context, SceneToolContext) and context.scene is not None and context.experiments is not None

    def definition(self, context: ToolExecutionContext) -> ToolDefinition:
        return ToolDefinition(
            name=self.name,
            description=(
                "Write a standalone Python allocation algorithm under algorithms/ in this run's files directory. "
                "Define solve(scene, parameters, *, seed, incumbent, deadline, mechanism_enabled), returning one "
                "zero-based task index per original row of scene.P; scene.v holds task values. Do not modify the "
                "inputs; return an independent list scoring at least as well as incumbent, and on an expired "
                "deadline return incumbent.copy(). NumPy and SciPy are available. "
                "Writes atomically and creates missing directories; replacing a source requires "
                "overwrite=true. Use algorithm_edit for targeted changes. "
                "Submit source_path with experiment_run to snapshot, register and evaluate this code."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Run-relative source path, e.g. algorithms/solver.py."},
                    "content": {"type": "string"}, "overwrite": {"type": "boolean"},
                },
                "required": ["path", "content"], "additionalProperties": False,
            },
        )

    def execute(self, arguments: dict[str, JSONValue], context: ToolExecutionContext) -> JSONValue:
        if arguments.keys() - {"path", "content", "overwrite"}:
            raise ValueError("algorithm_write accepts only path, content and overwrite")
        source = _source_path(context, arguments.get("path"))
        content, overwrite = arguments.get("content"), arguments.get("overwrite", False)
        if not isinstance(content, str) or not isinstance(overwrite, bool):
            raise ValueError("content must be a string and overwrite must be a boolean")
        existed, _, bytes_written = write_workspace_text(
            source, context.workspace.path, content, overwrite=overwrite
        )
        return {"source_path": source.relative_to(context.workspace.path).as_posix(),
                "created": not existed, "bytes_written": bytes_written}


class AlgorithmEditTool(Tool):
    name = "algorithm_edit"

    def available(self, context: ToolExecutionContext) -> bool:
        return isinstance(context, SceneToolContext) and context.scene is not None and context.experiments is not None

    def definition(self, context: ToolExecutionContext) -> ToolDefinition:
        return ToolDefinition(
            name=self.name,
            description=(
                "Edit a Python allocation algorithm under algorithms/ by replacing one unique exact text occurrence. "
                "Resubmit its source_path with experiment_run to evaluate a new SHA-256 snapshot. "
                "Existing experiments retain their original sources."
            ),
            parameters={
                "type": "object",
                "properties": {"path": {"type": "string"}, "old_text": {"type": "string"},
                               "new_text": {"type": "string"}},
                "required": ["path", "old_text", "new_text"], "additionalProperties": False,
            },
        )

    def execute(self, arguments: dict[str, JSONValue], context: ToolExecutionContext) -> JSONValue:
        if arguments.keys() != {"path", "old_text", "new_text"}:
            raise ValueError("algorithm_edit requires only path, old_text and new_text")
        source = _source_path(context, arguments["path"])
        old_text, new_text = arguments["old_text"], arguments["new_text"]
        if not isinstance(old_text, str) or not old_text or not isinstance(new_text, str):
            raise ValueError("old_text must be a non-empty string and new_text must be a string")
        replace_unique_text(source, old_text, new_text)
        return {"source_path": source.relative_to(context.workspace.path).as_posix(), "replacements": 1}
