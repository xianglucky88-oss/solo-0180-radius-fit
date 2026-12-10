"""Change of coordinates between physical and solver units."""
from math import isfinite


def validated(values, dimension):
    values = (1.0,) * dimension if values is None else tuple(values)
    if len(values) != dimension or any(s <= 0 or not isfinite(s) for s in values):
        raise ValueError('parameter scales must match the model and be finite and positive')
    return values


def to_physical(step, scales):
    return tuple(d * scale for d, scale in zip(step, scales, strict=True))


def to_scaled(step, scales):
    return tuple(d / scale for d, scale in zip(step, scales, strict=True))
