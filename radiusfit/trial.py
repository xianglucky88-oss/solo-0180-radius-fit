"""Map a proposal to the feasible box and score its actual displacement."""
from dataclasses import dataclass
from .scales import to_physical, to_scaled
from .vectors import move, norm


@dataclass(frozen=True)
class Trial:
    point: tuple
    size: float
    predicted: float
    clipped: bool


def trial(model, point, proposal, linear):
    raw = move(point, to_physical(proposal, model.scales), 1.0)
    feasible = model.bounds.clip(raw)
    actual = to_scaled(tuple(y - x for x, y in zip(point, feasible)), model.scales)
    return Trial(feasible, norm(actual), linear.curvature.predicted_reduction(linear.gradient, actual), raw != feasible)
