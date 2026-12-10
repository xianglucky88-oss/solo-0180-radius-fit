"""Calibration model and point validation."""
from dataclasses import dataclass
from math import isfinite
from .bounds import Bounds
from .observations import observe
from .scales import validated


@dataclass(frozen=True)
class Model:
    blocks: tuple
    bounds: Bounds
    scales: tuple | None = None

    def __post_init__(self):
        object.__setattr__(self, 'blocks', tuple(self.blocks))
        object.__setattr__(self, 'scales', validated(self.scales, self.dimension))
        names = {block.name for block in self.blocks}
        if not names or len(names) != len(self.blocks):
            raise ValueError('model requires uniquely named residual blocks')

    @property
    def dimension(self):
        return len(self.bounds.lower)

    def point(self, values):
        values = tuple(values)
        if len(values) != self.dimension or not all(map(isfinite, values)):
            raise ValueError('initial point must be finite and match the model dimension')
        if self.bounds.clip(values) != values:
            raise ValueError('initial point is outside the feasible box')
        return values

    def observe(self, point, budget):
        return tuple(observe(block, point, budget) for block in self.blocks)
