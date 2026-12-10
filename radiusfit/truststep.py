"""Intersection of a trial direction with a Euclidean trust sphere."""
from math import sqrt
from .vectors import dot, norm


def sphere_intersection(point, direction, radius):
    length = norm(direction)
    if not length:
        return 0.0
    unit = tuple(d / length for d in direction)
    cosine = dot(tuple(x / radius for x in point), unit)
    slack = max(0.0, 1.0 - (norm(point) / radius) ** 2)
    radical = sqrt(cosine * cosine + slack)
    distance = slack / (radical + cosine) if cosine > 0 else radical - cosine
    return (distance * radius) / length
