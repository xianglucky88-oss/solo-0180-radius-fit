"""Immutable evidence for each completed trial."""
from dataclasses import dataclass


@dataclass(frozen=True)
class StepRecord:
    index: int
    point: tuple
    proposal: tuple
    previous_cost: float
    trial_cost: float | None
    predicted: float
    actual: float | None
    ratio: float | None
    radius: float
    next_radius: float
    clipped: bool
    accepted: bool
    reason: str
    callbacks: int
