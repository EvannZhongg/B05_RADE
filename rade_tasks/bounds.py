"""Recomputable upper bounds for the nonlinear allocation objective."""

from math import exp, fsum, log, log1p, nextafter, inf, sqrt
from time import monotonic

from .scene import SceneSnapshot


def upper_bound(scene: SceneSnapshot, *, deadline: float | None = None) -> dict:
    # Relax worker exclusivity: each task receives all workers. This also covers
    # p=1 and negative values (dropping negative contributions is an upper bound).
    positive = [max(0.0, v) for v in scene.v]
    failure = [1.0] * len(positive)
    for row in scene.P:
        for j, p in enumerate(row):
            failure[j] *= 1 - p
    independent = fsum(v * (1 - q) for v, q in zip(positive, failure))
    # The union bound additionally enforces one task per worker.
    linear = fsum(max(v * p for v, p in zip(positive, row)) for row in scene.P)
    value = min(independent, linear)
    certificate = {"kind": "independent_and_union", "value": value}
    if all(p < 1 for row in scene.P for p in row):
        # Keep native numerical imports out of the Bridge's channel threads.
        # The dual is convex in y; bounded projected subgradients and their
        # average only choose certificates, never assert solver convergence.
        a = [[-log1p(-p) for p in row] for row in scene.P]
        average_load = fsum(map(fsum, a)) / len(positive) ** 2
        y = [exp(-min(30.0, average_load))] * len(positive)
        mean_y = [0.0] * len(y)
        best_y, best_dual = y.copy(), inf

        def dual(point):
            loads = [0.0] * len(point)
            scaled = [v * q for v, q in zip(positive, point)]
            maxima = []
            for row in a:
                weights = [s * p for s, p in zip(scaled, row)]
                chosen = max(range(len(point)), key=weights.__getitem__)
                maxima.append(weights[chosen])
                loads[chosen] += row[chosen]
            logs = [log(q) for q in point]
            objective = fsum(v * (1 - q + q * l) for v, q, l in zip(positive, point, logs)) + fsum(maxima)
            return objective, [v * (l + load) for v, l, load in zip(positive, logs, loads)]

        for step in range(64):
            if step and deadline is not None and monotonic() >= deadline:
                break
            objective, gradient = dual(y)
            if objective < best_dual:
                best_y, best_dual = y.copy(), objective
            mean_y = [(old * step + q) / (step + 1) for old, q in zip(mean_y, y)]
            scale = max(map(abs, gradient))
            if scale == 0:
                break
            rate = .5 / (scale * sqrt(step + 1))
            y = [min(1.0, max(1e-12, q - rate * g)) for q, g in zip(y, gradient)]
        if dual(mean_y)[0] < best_dual:
            best_y = mean_y
        y = best_y
        z = [-log(q) for q in y]
        # Recompute from the original scene using scalar arithmetic.
        tangent = fsum(vj * (1 - q - q * x) for vj, q, x in zip(positive, y, z))
        tangent += fsum(max(vj * q * -log1p(-p) for vj, q, p in zip(positive, y, row))
                        for row in scene.P)
        if tangent < value:
            value = tangent
            certificate = {"kind": "exponential_tangent", "z": z, "value": tangent}
    # Account for floating point summation; never use an unpadded certificate to stop.
    certificate["value"] = nextafter(value + 1e-10 * max(1.0, abs(value)), inf)
    return certificate
