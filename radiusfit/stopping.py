"""Termination criteria and explicit report status values."""
from enum import Enum


class Status(str, Enum):
    STATIONARY = 'stationary'
    SMALL_REDUCTION = 'small_reduction'
    STALLED = 'stalled'
    BUDGET = 'budget'
    ITERATION_LIMIT = 'iteration_limit'
    INVALID_LINEARIZATION = 'invalid_linearization'


def after_trial(previous_cost, trial, decision, radius, settings):
    if decision.accepted:
        if trial.size <= settings.step_tolerance or decision.actual <= settings.cost_tolerance * max(1.0, previous_cost):
            return Status.SMALL_REDUCTION
    elif radius <= settings.minimum_radius:
        return Status.STALLED
    return None
