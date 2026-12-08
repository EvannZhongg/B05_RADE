"""Exact one-worker-per-task block matching, including cycles longer than two."""

import random
from time import monotonic

from scipy.optimize import linear_sum_assignment

from ...evaluation import evaluate
from ...scene import SceneSnapshot


def improve_blocks(scene: SceneSnapshot, allocation: list[int], *, seed: int,
                   deadline: float, rounds: int = 128, block_size: int = 32) -> list[int]:
    best = allocation.copy()
    score = float(evaluate(scene, best)["expected_value"])
    rng = random.Random(seed)
    for _ in range(rounds):
        if monotonic() >= deadline:
            break
        members = {}
        for i, task in enumerate(best):
            members.setdefault(task, []).append(i)
        tasks = rng.sample(sorted(members), min(block_size, len(members)))
        workers = [rng.choice(members[task]) for task in tasks]
        removed = set(workers)
        residual = {task: 1.0 for task in tasks}
        for i, task in enumerate(best):
            if i not in removed and task in residual:
                residual[task] *= 1 - scene.P[i][task]
        # Each destination receives exactly one selected worker. Thus these
        # weights represent its exact gain over the fixed residual allocation.
        weights = [[scene.v[j] * residual[j] * scene.P[i][j] for j in tasks] for i in workers]
        rows, columns = linear_sum_assignment(weights, maximize=True)
        candidate = best.copy()
        for row, column in zip(rows, columns):
            candidate[workers[int(row)]] = tasks[int(column)]
        value = float(evaluate(scene, candidate)["expected_value"])
        if value > score + 1e-12 * max(1.0, abs(score)):
            best, score = candidate, value
    return best
