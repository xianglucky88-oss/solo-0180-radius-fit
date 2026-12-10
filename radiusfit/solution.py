"""Fit result with the last accepted point and observed termination details."""
from dataclasses import dataclass
from .stopping import Status


@dataclass(frozen=True)
class Solution:
    point: tuple
    cost: float | None
    status: Status
    callbacks: int
    trace: tuple
    active: tuple | None
    projected_gradient_norm: float | None
