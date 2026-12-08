"""Paired, frozen-budget holdout validation; does not call a model or alter input."""

import argparse
from hashlib import sha256
import json
import random
from pathlib import Path
import sys
from time import monotonic

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rade_tasks.algorithms.implementations.block_cycle import improve_blocks
from rade_tasks.algorithms.implementations.hungarian_local_search import solve as local
from rade_tasks.algorithms.implementations.multi_round_hungarian import solve as matching
from rade_tasks.bounds import upper_bound
from rade_tasks.evaluation import evaluate
from rade_tasks.scene import SceneState


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget", type=float, default=1.0)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    # Freeze code and split before inspecting holdout outcomes. These are held
    # out from this implementation's tuning, not unseen official contest data.
    sources = sorted((root / "rade_tasks").rglob("*.py"))
    digest = sha256(b"".join(str(p.relative_to(root)).encode() + p.read_bytes() for p in sources)).hexdigest()
    report = {"code_digest": digest, "budget_seconds_per_arm": args.budget, "seeds": args.seeds,
              "script_digest": sha256(Path(__file__).read_bytes()).hexdigest(),
              "split": {"development_indices": [0, 1], "holdout_indices": [2, 3, 4],
                        "synthetic_holdout_seeds": [20261208, 20261209, 20261210, 20261211]},
              "timing_scope": "in-process warm kernels; includes arm evaluation, excludes Python startup",
              "scenes": []}
    # Import/warm both kernels before timed comparisons.
    from scipy.optimize import linear_sum_assignment
    import numpy, scipy
    report["environment"] = {"python": sys.version, "numpy": numpy.__version__, "scipy": scipy.__version__}
    linear_sum_assignment([[1.0]], maximize=True)
    cases = []
    for path in sorted((root / "input").glob("scene*.json")):
        index = int(path.stem.split("_")[1])
        cases.append((path.name, path.read_text(encoding="utf-8"), "holdout" if index >= 2 else "development"))
    # Fresh matrices, independently generated rather than perturbing official
    # answers. No synthetic outcomes are used to select block sizes or budgets.
    for case, (n, m) in enumerate([(40, 30), (80, 30), (60, 20), (30, 50)]):
        rng = random.Random(20261208 + case)
        values = [rng.randrange(1, 101) for _ in range(m)]
        matrix = []
        for i in range(n):
            health = rng.choice([0, .15, 1]) if case == 1 else 1
            matrix.append([rng.choice([0, .1, .5, 1]) if case == 2 else
                           round(health * rng.uniform(.05, .95) * (1 if i % 3 == j % 3 else .15), 3)
                           if case != 3 or rng.random() < .15 else 0 for j in range(m)])
        cases.append((f"generated_{20261208 + case}_{n}_{m}.json",
                      json.dumps({"P": matrix, "v": values}), "synthetic_holdout"))
    for name, text, split in cases:
        scene = SceneState(text).snapshot
        row = {"filename": name, "split": split,
               "scene_digest": sha256(text.encode()).hexdigest(), "matching": {}, "paired": []}
        for kernel in ("python", "scipy"):
            start = monotonic()
            allocation = matching(scene, {"kernel": kernel}, seed=0)
            row["matching"][kernel] = {"elapsed_seconds": monotonic() - start,
                                       "expected_value": evaluate(scene, allocation)["expected_value"]}
        row["bound"] = upper_bound(scene)
        # One shared initial incumbent per scene; no arm can buy a stronger seed.
        incumbent = local(scene, {"budget_seconds": 2, "restarts": 4}, seed=0)
        row["incumbent"] = {"expected_value": evaluate(scene, incumbent)["expected_value"],
                            "allocation_digest": sha256(json.dumps(incumbent).encode()).hexdigest()}
        for seed in args.seeds:
            arms = {}
            order = ["enabled", "disabled", "continuation"]
            order = order[seed % 3:] + order[:seed % 3]
            for arm in order:
                start = monotonic()
                deadline = start + args.budget
                # The same old search runs in both mechanisms. Split its time
                # explicitly: enabled spends half on old search and half on blocks.
                old_deadline = start + args.budget / 2 if arm == "enabled" else deadline
                allocation = local(scene, {"budget_seconds": args.budget, "restarts": 32},
                                   seed=seed, incumbent=incumbent, deadline=old_deadline)
                if arm == "enabled":
                    allocation = improve_blocks(scene, allocation, seed=seed, deadline=deadline,
                                                rounds=100000, block_size=32)
                value = evaluate(scene, allocation)["expected_value"]
                assert value + 1e-9 >= row["incumbent"]["expected_value"]
                assert value <= row["bound"]["value"] + 1e-8
                arms[arm] = {"expected_value": value, "elapsed_seconds": monotonic() - start}
            row["paired"].append({"seed": seed, "order": order, "arms": arms,
                                  "mechanism_delta": arms["enabled"]["expected_value"] - arms["disabled"]["expected_value"],
                                  "versus_continuation_delta": arms["enabled"]["expected_value"] - arms["continuation"]["expected_value"]})
        report["scenes"].append(row)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(name, row["split"], [round(p["mechanism_delta"], 6) for p in row["paired"]], flush=True)


if __name__ == "__main__":
    main()
