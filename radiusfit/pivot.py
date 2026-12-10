"""Pivoted modified Gram-Schmidt rank estimate for weighted Jacobian columns."""
from .vectors import dot, move, norm


def reveal(columns, relative_tolerance):
    remaining = dict(enumerate(columns))
    ordering, radii = [], []
    first = max(map(norm, remaining.values()), default=0.0)
    while remaining:
        selected = max(remaining, key=lambda index: norm(remaining[index]))
        vector = remaining.pop(selected)
        length = norm(vector)
        if length <= first * relative_tolerance:
            return tuple(ordering), tuple(radii), (selected, *remaining)
        ordering.append(selected)
        radii.append(length)
        axis = tuple(x / length for x in vector)
        for index, candidate in remaining.items():
            residual = move(candidate, axis, -dot(candidate, axis))
            remaining[index] = move(residual, axis, -dot(residual, axis))
    return tuple(ordering), tuple(radii), ()
