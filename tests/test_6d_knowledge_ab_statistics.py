"""Scene-level paired analysis avoids counting repeated runs as independent scenes."""

import json

import pytest

from experiments.knowledge_ab_benchmark import run_comparison, run_matrix
from rade_memory.migrations import initialize_database
from test_graph_service import PipelineFakeProvider


def test_matrix_records_randomized_pairs_and_scene_level_statistics(tmp_path):
    database = tmp_path / "historical.sqlite3"
    initialize_database(database)
    scenes = []
    for name, probability in (("scene1_1.json", 0.5), ("scene1_2.json", 0.7)):
        path = tmp_path / name
        path.write_text(json.dumps({"P": [[probability]], "v": [10]}), encoding="utf-8")
        scenes.append(path)
    result = run_matrix(database, tuple(scenes), tmp_path / "matrix", repeats=2,
                        random_seed=9, provider_factory=PipelineFakeProvider)
    assert result["status"] == "PASS"
    assert result["completed_comparisons"] == 4
    assert result["paired_B_minus_A_P2"]["scene_count"] == 2
    assert result["paired_B_minus_A_P2"]["repeat_count"] == 4
    assert result["paired_B_minus_A_P2"]["ties"] == 2
    assert result["statistical_significance_claimed"] is False
    rows = [json.loads(line) for line in (tmp_path / "matrix/raw_results.jsonl").read_text().splitlines()]
    assert len(rows) == 4
    assert all(len({row["groups"][key]["historical_snapshot_sha256"]
                    for key in row["groups"]}) == 1 for row in rows)
    assert all(row["groups"]["B_rethink_with_graph"]["final_allocation_valid"] for row in rows)
    assert len({tuple(row["group_order"]) for row in rows}) == 2


def test_group_order_rejects_missing_or_duplicate_labels(tmp_path):
    database = tmp_path / "seed.sqlite3"
    initialize_database(database)
    scene = tmp_path / "scene1_1.json"
    scene.write_text('{"P":[[1]],"v":[1]}', encoding="utf-8")
    with pytest.raises(ValueError, match="group_order"):
        run_comparison(database, scene, tmp_path / "invalid", group_order=("A_rethink_without_graph",) * 3)
