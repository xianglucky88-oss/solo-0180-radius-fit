"""Bounded robust trust-region iteration."""
from . import cauchy, projected, steihaug
from .acceptance import assess
from .budget import Budget, BudgetExhausted
from .controller import updated_radius
from .linearize import linearize
from .objective import weights
from .observations import InvalidResidual
from .settings import Settings
from .solution import Solution
from .stopping import Status, after_trial
from .trace import StepRecord
from .trial import trial
from .vectors import norm


def solve(model, initial, settings=Settings()):
    point = model.point(initial)
    budget = Budget(settings.callbacks)
    history = []
    cost = labels = gradient_norm = linear = None
    radius = settings.initial_radius
    status = Status.ITERATION_LIMIT
    try:
        observations = model.observe(point, budget)
        cost, _ = weights(observations)
        for index in range(settings.iterations):
            if linear is None:
                linear = linearize(model, point, observations, settings, budget)
            labels = projected.active(model.bounds, point, linear.gradient)
            gradient = projected.restrict(linear.gradient, labels)
            gradient_norm = norm(gradient)
            if gradient_norm <= settings.gradient_tolerance:
                status = Status.STATIONARY
                break

            def product(direction):
                return projected.restrict(linear.curvature.product(direction), labels)

            proposal = steihaug.step(gradient, product, radius, settings.gradient_tolerance * 0.1)
            candidate = trial(model, point, proposal, linear)
            if candidate.clipped or candidate.predicted <= 0:
                alternative = trial(model, point, cauchy.step(gradient, product, radius), linear)
                if alternative.predicted > candidate.predicted:
                    candidate = alternative
            new_cost = None
            if candidate.predicted > 0:
                try:
                    trial_observations = model.observe(candidate.point, budget)
                    new_cost, _ = weights(trial_observations)
                except InvalidResidual:
                    pass
            decision = assess(cost, new_cost, candidate.predicted, settings.acceptance)
            next_radius = updated_radius(radius, candidate, decision, settings)
            history.append(StepRecord(index, point, candidate.point, cost, new_cost, candidate.predicted,
                                      decision.actual, decision.ratio, radius, next_radius, candidate.clipped,
                                      decision.accepted, decision.reason, budget.used))
            stop = after_trial(cost, candidate, decision, next_radius, settings)
            radius = next_radius
            if decision.accepted:
                point, cost, observations = candidate.point, new_cost, trial_observations
                linear = labels = gradient_norm = None
            if stop is not None:
                status = stop
                break
    except BudgetExhausted:
        status = Status.BUDGET
    except InvalidResidual:
        status = Status.INVALID_LINEARIZATION
    return Solution(point, cost, status, budget.used, tuple(history), labels, gradient_norm)
