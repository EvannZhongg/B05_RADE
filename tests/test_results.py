"""The official submission uses one-based task numbers for every worker."""

import json

import pytest

from rade_tasks.results import select_result
from rade_tasks.scene import SceneSnapshot


def test_official_result_converts_task_indices_without_changing_the_allocation():
    scene = SceneSnapshot(((0.8, 0.7), (1, 0)), (10, 10))
    allocation = [1, 0]
    result = select_result(scene, [("baseline", [0, 0]), ("best", allocation)])
    assert result.experiment_id == "best"
    assert result.expected_value == 17
    assert json.loads(result.to_json()) == {"results": [2, 1]}
    assert allocation == [1, 0]


@pytest.mark.parametrize("allocation", [[None, 0], [0], [0, 1, 0], [-1, 0], [2, 0], [True, 0]])
def test_incomplete_or_invalid_allocations_cannot_be_exported(allocation):
    scene = SceneSnapshot(((0, 0), (0, 0)), (10, 10))
    with pytest.raises(ValueError, match="no valid allocation"):
        select_result(scene, [("bad", allocation)])


def test_zero_probability_workers_still_have_official_task_numbers():
    scene = SceneSnapshot(((0, 0), (0, 0), (0, 0)), (10, 10))
    result = select_result(scene, [("complete", [0, 1, 0])])
    assert result.expected_value == 0
    assert result.to_dict() == {"results": [1, 2, 1]}
