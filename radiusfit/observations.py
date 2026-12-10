"""Collection of normalized residual observations."""
from dataclasses import dataclass
from math import isfinite


class InvalidResidual(ValueError):
    pass


@dataclass(frozen=True)
class Observation:
    block: object
    residuals: tuple[float, ...]


def observe(block, point, budget):
    values = tuple(value / block.sigma for value in budget.call(block.residual, point))
    if len(values) != block.size:
        raise ValueError(f'{block.name} returned the wrong residual count')
    if not all(map(isfinite, values)):
        raise InvalidResidual(f'{block.name} returned a nonfinite residual')
    return Observation(block, values)
