"""Trust-region decision made from separately measured costs."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Decision:
    accepted: bool
    ratio: float | None
    actual: float | None
    reason: str


def assess(old_cost, new_cost, predicted, threshold):
    if predicted <= 0:
        return Decision(False, None, None, 'nonpositive prediction')
    if new_cost is None:
        return Decision(False, None, None, 'invalid trial residual')
    actual = old_cost - new_cost
    ratio = actual / predicted
    accepted = actual > 0 and ratio >= threshold
    return Decision(accepted, ratio, actual, 'accepted' if accepted else 'low agreement')
