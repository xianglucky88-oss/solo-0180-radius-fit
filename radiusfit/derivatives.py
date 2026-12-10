"""Analytic Jacobian handling and normalization."""
from math import isfinite
from .observations import InvalidResidual


def analytic(model, point, block, budget):
    data = tuple(tuple(r) for r in budget.call(block.jacobian, point))
    if len(data) != block.size or any(len(r) != model.dimension for r in data):
        raise ValueError(f'{block.name} returned the wrong Jacobian shape')
    return tuple(tuple(value / block.sigma for value in row) for row in data)


def scaled_rows(model, rows):
    scaled = tuple(tuple(value * scale if a != b else 0.0
                         for value, scale, a, b in zip(row, model.scales, model.bounds.lower, model.bounds.upper))
                   for row in rows)
    if not all(isfinite(value) for row in scaled for value in row):
        raise InvalidResidual('nonfinite normalized derivative')
    return scaled
