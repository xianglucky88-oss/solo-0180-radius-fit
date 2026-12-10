"""Steepest-descent fallback for a clipped quadratic trial."""
from .vectors import dot, norm


def step(gradient, operator, radius):
    length = norm(gradient)
    if length == 0:
        return tuple(gradient)
    unit = tuple(-g / length for g in gradient)
    curvature = dot(unit, operator(unit))
    distance = min(radius, length / curvature) if curvature > 0 else radius
    return tuple(distance * d for d in unit)
