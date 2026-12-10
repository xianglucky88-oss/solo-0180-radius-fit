"""Closed parameter intervals, including fixed coordinates."""
from dataclasses import dataclass
from math import inf, isnan


@dataclass(frozen=True)
class Bounds:
    lower: tuple[float, ...]
    upper: tuple[float, ...]

    def __post_init__(self):
        object.__setattr__(self, 'lower', tuple(self.lower))
        object.__setattr__(self, 'upper', tuple(self.upper))
        if not self.lower or len(self.lower) != len(self.upper):
            raise ValueError('bound dimensions must match and be positive')
        for a, b in zip(self.lower, self.upper):
            if isnan(a) or isnan(b) or a > b or a == inf or b == -inf:
                raise ValueError('invalid interval')

    def clip(self, point):
        return tuple(min(max(x, a), b) for x, a, b in zip(point, self.lower, self.upper, strict=True))

    def with_fixed(self, coordinate, value):
        if not self.lower[coordinate] <= value <= self.upper[coordinate]:
            raise ValueError('fixed value lies outside the original interval')
        lower, upper = list(self.lower), list(self.upper)
        lower[coordinate] = upper[coordinate] = value
        return Bounds(lower, upper)
