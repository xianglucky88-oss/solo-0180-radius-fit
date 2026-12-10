"""Cost and iteratively reweighted residual coefficients."""
from math import fsum, isfinite
from .observations import InvalidResidual


def weights(observations):
    costs, coefficients = [], []
    for observation in observations:
        for residual in observation.residuals:
            cost, coefficient = observation.block.loss.evaluate(residual)
            if not isfinite(cost) or not isfinite(coefficient) or coefficient < 0:
                raise InvalidResidual('loss generated nonfinite cost or invalid weight')
            costs.append(cost)
            coefficients.append(coefficient)
    return fsum(costs), tuple(coefficients)
