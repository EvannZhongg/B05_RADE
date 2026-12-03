from dataclasses import replace
from pathlib import Path

import pytest

from agent_core import Session, Workspace
from agent_core.tools import ToolCall, ToolSet
from agent_runtime.algorithm_tools import AlgorithmEditTool, AlgorithmWriteTool
from agent_runtime.scene_input import prepare_scene_input
from agent_runtime.scene_tool import SceneToolContext


@pytest.fixture
def context(tmp_path):
    files = tmp_path / "files"
    files.mkdir()
    workspace = Workspace(files)
    (tmp_path / "scene1_0_1_1.json").write_text('{"P":[[1]],"v":[10]}', encoding="utf-8")
    return SceneToolContext(workspace=workspace, session=Session("run"),
                            scene=prepare_scene_input(tmp_path, "scene1_0_1_1.json", workspace),
                            experiments=object())


def test_algorithm_sources_write_edit_and_explicit_overwrite(context):
    tools = ToolSet((AlgorithmWriteTool(), AlgorithmEditTool()), context)
    code = "def solve(scene, parameters, *, seed):\n    return [0]  # 初始算法\n"
    written = tools.execute(ToolCall("write", "algorithm_write", {
        "path": "algorithms/nested/solver.py", "content": code,
    }))
    assert written.error is None
    path = written.output["source_path"]
    assert written.output["created"] is True
    assert written.output["bytes_written"] == len(code.encode("utf-8"))
    duplicate = tools.execute(ToolCall("duplicate", "algorithm_write", {"path": path, "content": "other"}))
    assert duplicate.error is not None
    assert context.workspace.resolve_path(path).read_text(encoding="utf-8") == code
    edited = tools.execute(ToolCall("edit", "algorithm_edit", {
        "path": path, "old_text": "return [0]", "new_text": "return [None]",
    }))
    assert edited.error is None
    assert "return [None]" in context.workspace.resolve_path(path).read_text(encoding="utf-8")
    overwritten = tools.execute(ToolCall("overwrite", "algorithm_write", {
        "path": path, "content": code, "overwrite": True,
    }))
    assert overwritten.error is None and overwritten.output["created"] is False


@pytest.mark.parametrize("path", [
    "solver.py", "scenes/input.py", "experiments/allocation.py", "strategies/snapshot/solver.py",
    "algorithms/solver.json", "algorithms/../scenes/input.py", "../solver.py",
    str(Path(__file__).resolve()), "algorithms",
])
def test_algorithm_tools_cannot_modify_non_algorithm_files(context, path):
    before = {file: file.read_bytes() for file in context.workspace.path.rglob("*") if file.is_file()}
    tools = ToolSet((AlgorithmWriteTool(), AlgorithmEditTool()), context)
    for name, fields in (("algorithm_write", {"content": "code"}),
                         ("algorithm_edit", {"old_text": "old", "new_text": "new"})):
        result = tools.execute(ToolCall(name, name, {"path": path, **fields}))
        assert result.error is not None
    assert {file: file.read_bytes() for file in context.workspace.path.rglob("*") if file.is_file()} == before


@pytest.mark.parametrize("old", ["missing", "return", ""])
def test_ambiguous_or_missing_edits_leave_source_unchanged(context, old):
    tools = ToolSet((AlgorithmWriteTool(), AlgorithmEditTool()), context)
    path = "algorithms/solver.py"
    code = "def solve(scene, parameters, *, seed):\n    return [0] if seed else [0]  # return\n"
    tools.execute(ToolCall("write", "algorithm_write", {"path": path, "content": code}))
    result = tools.execute(ToolCall("edit", "algorithm_edit", {"path": path, "old_text": old, "new_text": "new"}))
    assert result.error is not None
    assert context.workspace.resolve_path(path).read_text(encoding="utf-8") == code


def test_algorithm_tools_require_an_active_scene(context):
    assert not AlgorithmWriteTool().available(replace(context, scene=None))
    assert not AlgorithmEditTool().available(replace(context, experiments=None))
