"""Hold out whole experiments and compare their errors in observation units."""
from dataclasses import dataclass
from math import fsum
from .budget import Budget
from .objective import weights
from .settings import Settings


@dataclass(frozen=True, slots=True)
class Holdout:
    experiments: tuple[str, ...]
    training_fit: object
    heldout_costs: tuple[tuple[str, float], ...]
    reference_costs: tuple[tuple[str, float], ...]
    validation_callbacks: int

    @property
    def excess_cost(self):
        return fsum(a - b for (_, a), (_, b) in zip(self.heldout_costs, self.reference_costs, strict=True))


def leave_experiments_out(calibration, full_fit, folds, settings=Settings(), *, validation_limit=2000):
    if type(validation_limit) is not int or validation_limit < 1:
        raise ValueError('validation callback limit must be positive')
    by_name = {experiment.name: experiment for experiment in calibration.experiments}
    full_point = calibration.model.point(full_fit.shared.point)
    budget = Budget(validation_limit)
    results, seen = [], set()
    for fold in folds:
        names = tuple(sorted(set(fold)))
        if not names or names in seen or not set(names) <= by_name.keys():
            raise ValueError('folds must be distinct nonempty sets of known experiments')
        seen.add(names)
        train = calibration.without(names).fit(full_point, settings)
        heldout_costs, reference_costs = [], []
        start = budget.used
        for name in names:
            experiment = by_name[name]
            for point, output in ((train.shared.point, heldout_costs), (full_point, reference_costs)):
                observations = experiment.model.observe(experiment.local_point(point), budget)
                cost, _ = weights(observations)
                output.append((name, cost))
        results.append(Holdout(names, train, tuple(heldout_costs), tuple(reference_costs), budget.used - start))
    return tuple(results)
