"""Residual group declarations and scalar error scales."""
from dataclasses import dataclass, field
from math import isfinite
from typing import Callable
from .losses import Quadratic


@dataclass(frozen=True)
class Block:
    name: str
    size: int
    residual: Callable
    jacobian: Callable | None = None
    sigma: float = 1.0
    loss: object = field(default_factory=Quadratic)

    def __post_init__(self):
        if not self.name or type(self.size) is not int or self.size < 1:
            raise ValueError('block requires a name and a positive row count')
        if not isfinite(self.sigma) or self.sigma <= 0:
            raise ValueError('block scale must be finite and positive')
