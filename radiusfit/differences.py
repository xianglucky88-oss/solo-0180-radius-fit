"""Bound-aware numerical probes using central or one-sided differences."""
from math import isfinite, nextafter
from .observations import observe


def probe(value, direction, distance, limit):
    shifted = value + direction * distance
    shifted = min(shifted, limit) if direction > 0 else max(shifted, limit)
    if shifted == value:
        shifted = nextafter(value, limit)
    return shifted if isfinite(shifted) else value


def column(model, point, observation, index, relative_step, budget):
    value = point[index]
    distance = max(abs(value), model.scales[index], 1e-300) * relative_step
    upper = probe(value, 1, distance, model.bounds.upper[index])
    lower = probe(value, -1, distance, model.bounds.lower[index])
    baseline = observation.residuals

    def sample(shifted):
        if shifted == value:
            return baseline
        location = point[:index] + (shifted,) + point[index + 1:]
        return observe(observation.block, location, budget).residuals

    if upper == lower:
        return (0.0,) * len(baseline)
    before, after = sample(lower), sample(upper)
    below, above = value - lower, upper - value
    if below and above:
        left, right = above / (below + above), below / (below + above)
        return tuple(left * ((c - a) / below) + right * ((b - c) / above)
                     for a, c, b in zip(before, baseline, after))
    return tuple((b - a) / (upper - lower) for a, b in zip(before, after))


def rows(model, point, observation, relative_step, budget):
    columns = [column(model, point, observation, j, relative_step, budget)
               for j in range(model.dimension)]
    return tuple(zip(*columns))
