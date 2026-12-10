"""Assembly of the local weighted least-squares model."""
from dataclasses import dataclass
from . import differences, objective
from .curvature import Curvature
from .derivatives import analytic, scaled_rows


@dataclass(frozen=True)
class Linearization:
    cost: float
    residuals: tuple
    curvature: Curvature
    gradient: tuple


def linearize(model, point, observations, settings, budget):
    rows = []
    residuals = []
    for item in observations:
        block = item.block
        if block.jacobian is None:
            values = differences.rows(model, point, item, settings.relative_step, budget)
        else:
            values = analytic(model, point, block, budget)
        rows.extend(scaled_rows(model, values))
        residuals.extend(item.residuals)
    cost, weights = objective.weights(observations)
    operator = Curvature(tuple(rows), weights)
    return Linearization(cost, tuple(residuals), operator, operator.gradient(residuals))
