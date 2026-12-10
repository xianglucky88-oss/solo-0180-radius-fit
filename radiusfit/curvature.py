"""Weighted Gauss-Newton normal operator in solver coordinates."""
from dataclasses import dataclass
from math import fsum
from .vectors import dot


@dataclass(frozen=True)
class Curvature:
    rows: tuple
    weights: tuple

    def transpose(self, components):
        return tuple(fsum(x * value for x, value in zip(column, components))
                     for column in zip(*self.rows))

    def weighted(self, components):
        return tuple(w * x for w, x in zip(self.weights, components, strict=True))

    def gradient(self, residuals):
        return self.transpose(self.weighted(residuals))

    def product(self, step):
        return self.transpose(self.weighted(tuple(dot(row, step) for row in self.rows)))

    def predicted_reduction(self, gradient, step):
        return -dot(gradient, step) - 0.5 * dot(step, self.product(step))
