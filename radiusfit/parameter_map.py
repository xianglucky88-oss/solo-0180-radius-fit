"""Bind a local parameter vector to shared calibration coordinates."""
from dataclasses import dataclass
from math import fsum, isfinite, nextafter, inf


@dataclass(frozen=True, slots=True)
class ParameterMap:
    matrix: tuple[tuple[float, ...], ...]
    offset: tuple[float, ...]

    def __post_init__(self):
        matrix = tuple(tuple(row) for row in self.matrix)
        offset = tuple(self.offset)
        if not matrix or not matrix[0] or len(offset) != len(matrix):
            raise ValueError('parameter map requires a nonempty rectangular matrix and one offset per row')
        if any(len(row) != len(matrix[0]) or not all(map(isfinite, row)) for row in matrix):
            raise ValueError('parameter map matrix must be rectangular and finite')
        if not all(map(isfinite, offset)):
            raise ValueError('parameter map offsets must be finite')
        object.__setattr__(self, 'matrix', matrix)
        object.__setattr__(self, 'offset', offset)

    @property
    def shared_dimension(self):
        return len(self.matrix[0])

    def local(self, point):
        point = tuple(point)
        if len(point) != self.shared_dimension or not all(map(isfinite, point)):
            raise ValueError('shared point must match the parameter map and be finite')
        local = tuple(fsum((shift, *(a * x for a, x in zip(row, point))))
                      for row, shift in zip(self.matrix, self.offset))
        if not all(map(isfinite, local)):
            raise ValueError('mapped parameters exceed floating point range')
        return local

    def pullback(self, local_row):
        local_row = tuple(local_row)
        if len(local_row) != len(self.matrix):
            raise ValueError('local derivative must match the mapped dimension')
        return tuple(fsum(a * g for a, g in zip(column, local_row))
                     for column in zip(*self.matrix))

    def validate_box(self, shared, local):
        if len(shared.lower) != self.shared_dimension or len(local.lower) != len(self.matrix):
            raise ValueError('parameter map dimensions must match shared and local bounds')
        for row, shift, lower, upper in zip(self.matrix, self.offset, local.lower, local.upper):
            terms = [(min(a * lo, a * hi), max(a * lo, a * hi))
                     for a, lo, hi in zip(row, shared.lower, shared.upper) if a]
            minimum = fsum((shift, *(lo for lo, _ in terms)))
            maximum = fsum((shift, *(hi for _, hi in terms)))
            if minimum < nextafter(lower, -inf) or maximum > nextafter(upper, inf):
                raise ValueError('shared parameter box maps outside an experiment bound')
