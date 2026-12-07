"""Apply a one-to-one matcher to successive rounds of marginal gains."""

from collections.abc import Callable

from ...scene import SceneSnapshot
from .marginal_greedy import solve as greedy


def allocate_rounds(
    scene: SceneSnapshot,
    matcher: Callable[[list[list[float]]], list[tuple[int, int]]],
) -> list[int]:
    """Return a new complete allocation without modifying the scene."""
    allocation = [0] * len(scene.P)
    available = list(range(len(scene.P)))
    failure = [1.0] * len(scene.v)
    while available:
        weights = [
            [max(0.0, value) * failure[task] * probability
             for task, (value, probability) in enumerate(zip(scene.v, scene.P[worker]))]
            for worker in available
        ]
        selected = set()
        for row, task in matcher(weights):
            if weights[row][task] <= 0:
                continue
            worker = available[row]
            allocation[worker] = task
            failure[task] *= 1 - scene.P[worker][task]
            selected.add(worker)
        if not selected:
            # The remaining workers must still be assigned when no positive gain remains.
            tail = SceneSnapshot(
                tuple(scene.P[worker] for worker in available),
                tuple(value * q for value, q in zip(scene.v, failure)),
            )
            for worker, task in zip(available, greedy(tail, {}, seed=0)):
                allocation[worker] = task
            break
        available = [worker for worker in available if worker not in selected]
    return allocation
