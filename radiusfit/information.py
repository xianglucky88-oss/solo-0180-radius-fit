"""Recompute local information on declared free coordinates using solver weights."""
from dataclasses import dataclass
from math import sqrt
from .budget import Budget
from .linearize import linearize
from .projected import active
from .settings import Settings


@dataclass(frozen=True, slots=True)
class Information:
    point: tuple
    coordinates: tuple[int, ...]
    scales: tuple[float, ...]
    rows: tuple[tuple[float, ...], ...]
    callbacks: int

    def contrast(self, physical_gradient):
        gradient = tuple(physical_gradient)
        if len(gradient) != len(self.point):
            raise ValueError('contrast gradient must match calibration dimension')
        return tuple(gradient[i] * scale for i, scale in zip(self.coordinates, self.scales))


def local_information(model, point, settings=Settings(), *, ignore_active=False):
    point = model.point(point)
    budget = Budget(settings.callbacks)
    linear = linearize(model, point, model.observe(point, budget), settings, budget)
    labels = active(model.bounds, point, linear.gradient)
    indices = tuple(i for i, (lo, hi) in enumerate(zip(model.bounds.lower, model.bounds.upper))
                    if lo != hi and (ignore_active or labels[i] == 'free'))
    scales = tuple(model.scales[i] for i in indices)
    rows = tuple(tuple(row[i] * sqrt(weight) for i in indices)
                 for row, weight in zip(linear.curvature.rows, linear.curvature.weights))
    return Information(point, indices, scales, rows, budget.used)
