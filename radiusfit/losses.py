"""Robust losses returning cost and influence divided by residual."""
from dataclasses import dataclass
from math import hypot, isfinite


@dataclass(frozen=True)
class Quadratic:
    def evaluate(self, residual):
        return 0.5 * residual * residual, 1.0


def check_cutoff(cutoff):
    if not isfinite(cutoff) or cutoff <= 0:
        raise ValueError('cutoff must be finite and positive')


@dataclass(frozen=True)
class Huber:
    cutoff: float = 1.0

    def __post_init__(self):
        check_cutoff(self.cutoff)

    def evaluate(self, residual):
        distance = abs(residual)
        if distance <= self.cutoff:
            return Quadratic().evaluate(residual)
        return self.cutoff * (distance - 0.5 * self.cutoff), self.cutoff / distance


@dataclass(frozen=True)
class SoftL1:
    cutoff: float = 1.0

    def __post_init__(self):
        check_cutoff(self.cutoff)

    def evaluate(self, residual):
        length = hypot(residual, self.cutoff)
        weight = self.cutoff / length
        return abs(residual) * (self.cutoff * (abs(residual) / length) / (1 + weight)), weight
