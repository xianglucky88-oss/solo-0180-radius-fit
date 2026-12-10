"""Per-group robust weight and score diagnostics at a feasible point."""
from dataclasses import dataclass
from math import fsum
from .budget import Budget
from .objective import weights


@dataclass(frozen=True)
class Influence:
    block: str
    cost: float
    mean_weight: float
    maximum_score: float


def summary(model, point, callbacks=2000):
    point = model.point(point)
    reports = []
    for item in model.observe(point, Budget(callbacks)):
        cost, coefficients = weights((item,))
        score = max(abs(r * w) for r, w in zip(item.residuals, coefficients))
        reports.append(Influence(item.block.name, cost, fsum(coefficients) / len(coefficients), score))
    return tuple(reports)
