"""Validated work limits and tolerances."""
from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class Settings:
    initial_radius: float = 1.0
    minimum_radius: float = 1e-12
    maximum_radius: float = 128.0
    gradient_tolerance: float = 1e-8
    step_tolerance: float = 1e-12
    cost_tolerance: float = 1e-14
    relative_step: float = 1e-5
    acceptance: float = 0.1
    iterations: int = 100
    callbacks: int = 2000

    def __post_init__(self):
        values = (self.initial_radius, self.minimum_radius, self.maximum_radius, self.gradient_tolerance,
                  self.step_tolerance, self.cost_tolerance, self.relative_step, self.acceptance)
        if any(not isfinite(v) or v <= 0 for v in values):
            raise ValueError('solver tolerances and radii must be finite and positive')
        if not self.minimum_radius <= self.initial_radius <= self.maximum_radius:
            raise ValueError('initial radius must be inside configured limits')
        if not self.acceptance < 0.25 or not self.relative_step < 1:
            raise ValueError('acceptance must be below 0.25 and relative step below 1')
        if any(type(n) is not int or n < 1 for n in (self.iterations, self.callbacks)):
            raise ValueError('work limits must be positive integers')
