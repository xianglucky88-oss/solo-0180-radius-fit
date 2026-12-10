"""Numerical rank and coordinate selection for locally identifiable columns."""
from dataclasses import dataclass
from math import sqrt
from .budget import Budget
from .linearize import linearize
from .pivot import reveal
from .settings import Settings


@dataclass(frozen=True)
class RankReport:
    independent: tuple
    dependent: tuple
    fixed: tuple
    pivots: tuple


def rank_report(model, point, relative_tolerance=1e-8, settings=Settings()):
    if not 0 < relative_tolerance < 1:
        raise ValueError('rank tolerance must lie between zero and one')
    point = model.point(point)
    budget = Budget(settings.callbacks)
    linear = linearize(model, point, model.observe(point, budget), settings, budget)
    fixed, free, columns = [], [], []
    for j, column in enumerate(zip(*linear.curvature.rows)):
        if model.bounds.lower[j] == model.bounds.upper[j]:
            fixed.append(j)
        else:
            free.append(j)
            columns.append(tuple(x * sqrt(w) for x, w in zip(column, linear.curvature.weights)))
    chosen, pivots, remainder = reveal(columns, relative_tolerance)
    return RankReport(tuple(free[i] for i in chosen), tuple(free[i] for i in remainder), tuple(fixed), pivots)
