"""Allocate each worker where it adds the most expected value."""

from ...scene import SceneSnapshot


def solve(
    scene: SceneSnapshot, parameters: dict[str, object], *, seed: int,
) -> list[int]:
    """Return a new complete allocation without modifying scene or parameters."""
    allocation = [0] * len(scene.P)
    # Each task's remaining value is its value weighted by joint failure probability.
    remaining_values = list(scene.v)

    indices = range(len(scene.P))
    workers = reversed(indices) if parameters.get("reverse_workers") else indices
    for worker in workers:
        row = scene.P[worker]
        best_task = 0
        best_gain = -float("inf")
        for task, probability in enumerate(row):
            gain = probability * remaining_values[task]
            if gain > best_gain:
                best_task, best_gain = task, gain

        allocation[worker] = best_task
        remaining_values[best_task] *= 1 - row[best_task]

    return allocation
