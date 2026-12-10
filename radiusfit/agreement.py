"""Compare supplied Jacobians to independent feasible numerical probes."""
from dataclasses import dataclass
from .budget import Budget
from .derivatives import analytic, scaled_rows
from .differences import rows


@dataclass(frozen=True)
class Agreement:
    block: str
    max_absolute_error: float
    worst_coordinate: tuple[int, int]


def compare(model, point, relative_step=1e-5, callbacks=2000):
    point = model.point(point)
    budget = Budget(callbacks)
    reports = []
    for item in model.observe(point, budget):
        if item.block.jacobian is None:
            continue
        given = scaled_rows(model, analytic(model, point, item.block, budget))
        checked = scaled_rows(model, rows(model, point, item, relative_step, budget))
        distance, row, col = max((abs(a - b), i, j)
                                 for i, (left, right) in enumerate(zip(given, checked))
                                 for j, (a, b) in enumerate(zip(left, right)))
        reports.append(Agreement(item.block.name, distance, (row, col)))
    return tuple(reports)
