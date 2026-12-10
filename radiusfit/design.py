"""Cost-aware sequential selection of grouped follow-up measurements."""
from dataclasses import dataclass
from math import fsum, isfinite
from .triangular import SquareRootInformation


@dataclass(frozen=True, slots=True)
class Measurement:
    name: str
    derivatives: tuple[tuple[float, ...], ...]
    cost: int = 1
    sigma: float = 1.0

    def __post_init__(self):
        rows = tuple(tuple(row) for row in self.derivatives)
        if not self.name or not rows or type(self.cost) is not int or self.cost < 1:
            raise ValueError('measurement needs a name, rows and a positive integral cost')
        if not isfinite(self.sigma) or self.sigma <= 0:
            raise ValueError('measurement noise scale must be positive and finite')
        object.__setattr__(self, 'derivatives', rows)


@dataclass(frozen=True, slots=True)
class DesignStep:
    measurement: str
    cost: int
    gain: float
    log_determinant: float
    variances: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class Design:
    initial_log_determinant: float
    initial_variances: tuple[float, ...]
    steps: tuple[DesignStep, ...]
    remaining: int
    excluded: tuple[str, ...]


def select_measurements(information, candidates, budget, *, ridge=1e-6, contrasts=(), criterion='determinant'):
    if type(budget) is not int or budget < 0:
        raise ValueError('measurement budget must be a nonnegative integer')
    if criterion not in ('determinant', 'contrast'):
        raise ValueError('unsupported design criterion')
    contrasts = tuple(information.contrast(row) for row in contrasts)
    if criterion == 'contrast' and not contrasts:
        raise ValueError('contrast design requires at least one contrast')
    factor = SquareRootInformation(len(information.coordinates), ridge)
    for row in information.rows:
        factor.add(row)
    initial_logdet = factor.log_determinant()
    initial_variances = tuple(factor.variance(row) for row in contrasts)
    remaining = {}
    for candidate in candidates:
        if candidate.name in remaining:
            raise ValueError('measurement names must be unique')
        rows = tuple(information.contrast(tuple(v / candidate.sigma for v in row))
                     for row in candidate.derivatives)
        if not all(isfinite(v) for row in rows for v in row):
            raise ValueError('invalid measurement derivative')
        remaining[candidate.name] = candidate.cost, rows
    steps = []
    logdet, variances = initial_logdet, initial_variances
    while remaining and budget:
        best = None
        for name, (cost, rows) in sorted(remaining.items()):
            if cost > budget:
                continue
            updated = factor.copy()
            for row in rows:
                updated.add(row)
            next_logdet = updated.log_determinant()
            next_variances = tuple(updated.variance(row) for row in contrasts)
            gain = (next_logdet - logdet if criterion == 'determinant'
                    else fsum(a - b for a, b in zip(variances, next_variances)))
            if gain > 0 and (best is None or gain / cost > best[0]):
                best = gain / cost, updated, DesignStep(name, cost, gain, next_logdet, next_variances)
        if best is None:
            break
        _, factor, step = best
        del remaining[step.measurement]
        budget -= step.cost
        logdet, variances = step.log_determinant, step.variances
        steps.append(step)
    return Design(initial_logdet, initial_variances, tuple(steps), budget, tuple(sorted(remaining)))
