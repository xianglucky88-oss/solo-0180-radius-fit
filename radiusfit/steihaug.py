"""Truncated conjugate gradients for a projected normal operator."""
from .truststep import sphere_intersection
from .vectors import dot, move, norm


def step(gradient, product, radius, tolerance):
    point = (0.0,) * len(gradient)
    residual = tuple(-g for g in gradient)
    direction = residual
    squared = dot(residual, residual)
    for _ in gradient:
        if squared <= tolerance * tolerance:
            break
        applied = product(direction)
        curvature = dot(direction, applied)
        boundary = sphere_intersection(point, direction, radius)
        if curvature <= 0 or squared >= boundary * curvature:
            return move(point, direction, boundary)
        alpha = squared / curvature
        point = move(point, direction, alpha)
        residual = move(residual, applied, -alpha)
        updated = dot(residual, residual)
        direction = move(residual, direction, updated / squared)
        squared = updated
    length = norm(point)
    return tuple(x * (radius / length) for x in point) if length > radius else point
