import json

import pytest

from agent_core import Workspace
from agent_runtime.scene_input import list_scene_inputs, prepare_scene_input


def test_official_filenames_and_dimensions(tmp_path):
    filenames = ("scene1_0_2_3.json", "scene2_4_2_3.json")
    for filename in (*filenames, "scene1_1.json", "scene1_5_2_3.json", "scene3_0_2_3.json",
                     "scene1_0_0_3.json", "scene1_0_02_3.json"):
        (tmp_path / filename).write_text('{"P":[[0,0,0],[0,0,0]],"v":[1,2,3]}', encoding="utf-8")
    assert list_scene_inputs(tmp_path) == list(filenames)
    files_path = tmp_path / "files"
    files_path.mkdir()
    scene = prepare_scene_input(tmp_path, filenames[0], Workspace(files_path))
    assert scene.filename == filenames[0]
    assert json.loads(scene.text)["W"]["count"] == 2


def test_filename_dimensions_must_match_the_original_matrix(tmp_path):
    filename = "scene1_0_50_20.json"
    (tmp_path / filename).write_text('{"P":[[0]],"v":[10]}', encoding="utf-8")
    files_path = tmp_path / "files"
    files_path.mkdir()
    with pytest.raises(ValueError, match="do not match filename dimensions"):
        prepare_scene_input(tmp_path, filename, Workspace(files_path))
