"""Compare feasible solutions using a shared held-out residual model."""
from dataclasses import dataclass
from .budget import Budget
from .objective import weights


@dataclass(frozen=True)
class Score:
    label: str
    cost: float
    block_costs: tuple


def score(model, candidates, callbacks=2000):
    budget = Budget(callbacks)
    results = []
    for label, point in candidates:
        observations = model.observe(model.point(point), budget)
        cost, _ = weights(observations)
        grouped = tuple((item.block.name, weights((item,))[0]) for item in observations)
        results.append(Score(label, cost, grouped))
    return tuple(sorted(results, key=lambda item: item.cost))
