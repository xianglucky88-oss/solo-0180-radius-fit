"""Small vector operations with stable accumulation."""
from math import fsum, hypot


def dot(left, right):
    return fsum(x * y for x, y in zip(left, right, strict=True))


def norm(values):
    return hypot(*values)


def move(point, direction, multiple):
    return tuple(x + multiple * d for x, d in zip(point, direction, strict=True))
