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

    def selected_scales(self):
        """Return one parameter scale per retained free coordinate.

        ``scales`` is normally recorded per retained coordinate.  Accepting a
        full calibration-length tuple as well keeps equivalent descriptions of
        the same query interchangeable.
        """
        if len(self.scales) == len(self.coordinates):
            return tuple(self.scales)
        if len(self.scales) == len(self.point):
            return tuple(self.scales[index] for index in self.coordinates)
        raise ValueError('information scales must match coordinates or calibration dimension')

    def contrast(self, physical_gradient):
        """Express a physical gradient in the solver coordinates this query kept.

        ``physical_gradient`` may be given over the whole calibration vector or
        already over just :attr:`coordinates`.  Coordinates excluded by the
        information query (fixed or locked at a bound) are simply not used, so
        both descriptions of the same physical target select the same columns.
        """
        gradient = tuple(physical_gradient)
        scales = self.selected_scales()
        if len(gradient) == len(self.point):
            return tuple(gradient[i] * scale for i, scale in zip(self.coordinates, scales))
        if len(gradient) == len(self.coordinates):
            return tuple(value * scale for value, scale in zip(gradient, scales))
        raise ValueError('contrast gradient must match calibration or free-coordinate dimension')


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
