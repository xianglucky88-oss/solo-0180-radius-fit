"""Incremental square-root information factor in shared solver coordinates."""
from math import fsum, hypot, isfinite, log


class SquareRootInformation:
    def __init__(self, dimension, ridge):
        if not isfinite(ridge) or ridge <= 0:
            raise ValueError('information ridge must be finite and positive')
        self.upper = [[ridge ** 0.5 if i == j else 0.0 for j in range(dimension)]
                      for i in range(dimension)]

    def copy(self):
        factor = object.__new__(type(self))
        factor.upper = [row.copy() for row in self.upper]
        return factor

    def add(self, row):
        values = list(row)
        if len(values) != len(self.upper) or not all(map(isfinite, values)):
            raise ValueError('invalid information row')
        for i, axis in enumerate(self.upper):
            norm = hypot(axis[i], values[i])
            if not isfinite(norm):
                raise ArithmeticError('information factor exceeds floating point range')
            cosine, sine = axis[i] / norm, values[i] / norm
            axis[i] = norm
            for j in range(i + 1, len(values)):
                axis[j], values[j] = cosine * axis[j] + sine * values[j], -sine * axis[j] + cosine * values[j]

    def whiten(self, contrast):
        contrast = tuple(contrast)
        if len(contrast) != len(self.upper) or not all(map(isfinite, contrast)):
            raise ValueError('invalid design contrast')
        result = []
        for i, value in enumerate(contrast):
            residual = fsum((value, *(-axis[i] * element for axis, element in zip(self.upper, result))))
            result.append(residual / self.upper[i][i])
        return tuple(result)

    def variance(self, contrast):
        return fsum(value * value for value in self.whiten(contrast))

    def log_determinant(self):
        return 2 * fsum(log(row[i]) for i, row in enumerate(self.upper))
