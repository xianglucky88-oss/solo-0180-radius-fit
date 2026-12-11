"""Cost-aware sequential selection of grouped follow-up measurements."""
from dataclasses import dataclass
from fractions import Fraction
from math import isfinite, inf, log

_LOG_TWO = 0.6931471805599453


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
    reductions: tuple[float, ...] = ()
    total: float | None = None

    @property
    def variance_reductions(self):
        return self.reductions

    @property
    def decreases(self):
        return self.reductions

    @property
    def total_reduction(self):
        if self.total is not None:
            return self.total
        return sum(self.reductions, 0.0)

    @property
    def reduction(self):
        return self.total_reduction

    @property
    def total_gain(self):
        return self.total_reduction


@dataclass(frozen=True, slots=True)
class Design:
    initial_log_determinant: float
    initial_variances: tuple[float, ...]
    steps: tuple[DesignStep, ...]
    remaining: int
    excluded: tuple[str, ...]

    @property
    def initial_variance(self):
        return self.initial_variances


def _exact(value):
    if isinstance(value, Fraction):
        return value
    return Fraction(value)


def _as_float(value):
    try:
        return float(value)
    except OverflowError:
        return inf if value > 0 else -inf


def _exact_total(reductions, exact):
    """Report the total reduction, keeping a positive value from underflowing.

    Per-target reductions can each be representable subnormals whose exact sum
    still rounds to zero.  The total is then formed from the reported terms so
    the sign of a genuine improvement survives.
    """
    total = _as_float(exact)
    if total == 0 and exact > 0:
        reported = sum((_as_float(value) for value in reductions), 0.0)
        if reported > 0:
            return reported
    return total


def _finite(values, message):
    values = tuple(values)
    if not all(map(isfinite, values)):
        raise ValueError(message)
    return values


def _log_fraction(value):
    if value <= 0:
        return -inf
    return _log_float(Fraction(value))


def _series_brackets(u):
    """Yield rational bounds on ``log((1 + u) / (1 - u))`` for ``0 <= u < 1``.

    ``2 * sum u**(2k+1)/(2k+1)`` converges geometrically.  The remainder after
    the ``k``-th term is bounded by the next term over ``(1 - u**2)``.
    """
    square = u * u
    power = u
    partial = Fraction(0)
    k = 0
    while True:
        partial += power / (2 * k + 1)
        power *= square
        remainder = 2 * power / ((2 * k + 3) * (1 - square))
        center = 2 * partial
        yield center - remainder, center + remainder
        k += 1


def _log_two():
    return _series_brackets(Fraction(1, 3))


def _log_bracket(ratio):
    """Yield shrinking rational bounds on ``log(ratio)`` for ``ratio > 0``.

    The ratio is first split as ``m * 2**e`` with ``1 <= m < 2`` so the
    geometric series starts from ``u = (m - 1) / (m + 1) <= 1/3``.  Bounds stay
    rational, so near-equal gains are ordered exactly instead of losing digits
    in a fixed precision logarithm.
    """
    if ratio <= 0:
        raise ValueError('logarithm requires a positive ratio')
    if ratio == 1:
        while True:
            yield Fraction(0), Fraction(0)
        return
    exponent = ratio.numerator.bit_length() - ratio.denominator.bit_length()
    mantissa = ratio / (Fraction(2) ** exponent)
    while mantissa < 1:
        exponent -= 1
        mantissa *= 2
    while mantissa >= 2:
        exponent += 1
        mantissa /= 2
    u = (mantissa - 1) / (mantissa + 1)
    twos = _log_two()
    parts = _series_brackets(u) if u else _constant_brackets()
    while True:
        low_two, high_two = next(twos)
        low_part, high_part = next(parts)
        if exponent >= 0:
            low = exponent * low_two + low_part
            high = exponent * high_two + high_part
        else:
            low = exponent * high_two + low_part
            high = exponent * low_two + high_part
        yield low, high


def _constant_brackets():
    while True:
        yield Fraction(0), Fraction(0)


def _log_better(ratio, cost, other_ratio, other_cost, iterations=64):
    """Decide ``log(ratio)/cost > log(other_ratio)/other_cost`` exactly.

    Both ratios are positive and both costs are positive integers.  Equal
    ratios are resolved directly, since the sign is then set by the costs
    alone; otherwise shrinking rational bounds settle the comparison.
    """
    if ratio == other_ratio:
        return cost < other_cost
    ours = _log_bracket(ratio)
    theirs = _log_bracket(other_ratio)
    for _ in range(iterations):
        low, high = next(ours)
        other_low, other_high = next(theirs)
        if low * other_cost > other_high * cost:
            return True
        if high * other_cost < other_low * cost:
            return False
    return False


def _log_float(ratio):
    """Return ``log(ratio)`` as a float.

    Ordinary magnitudes use the hardware logarithm after splitting off the
    binary exponent.  Values with a tiny logarithm (and anything that falls
    below the smallest normal float) are resolved from exact rational bounds,
    where a fixed precision logarithm would return zero for a genuine result.
    """
    if ratio <= 0:
        return -inf
    if ratio == 1:
        return 0.0
    exponent = ratio.numerator.bit_length() - ratio.denominator.bit_length()
    mantissa = ratio / (Fraction(2) ** exponent)
    while mantissa < 1:
        exponent -= 1
        mantissa *= 2
    while mantissa >= 2:
        exponent += 1
        mantissa /= 2
    approximate = exponent * _LOG_TWO + log(mantissa.numerator / mantissa.denominator)
    if approximate != 0 and abs(approximate) > 1e-6:
        return approximate
    brackets = _log_bracket(ratio)
    for _ in range(400):
        low, high = next(brackets)
        middle = (low + high) / 2
        if high == low:
            return _as_float(middle)
        tolerance = abs(middle) / 10**8 + Fraction(1, 10**330)
        if high - low <= tolerance:
            return _as_float(middle)
    return _as_float((low + high) / 2)


def _scales(information):
    """Return one parameter scale per retained free coordinate.

    ``Information`` records scales per retained coordinate.  Accepting a full
    calibration-length tuple as well keeps equivalent descriptions of the same
    query interchangeable.
    """
    scales = tuple(information.scales)
    width = len(information.coordinates)
    if len(scales) == width:
        return scales
    if len(scales) == len(information.point):
        return tuple(scales[index] for index in information.coordinates)
    raise ValueError('information scales must match coordinates or calibration dimension')


def _project(values, information, message):
    """Keep only the coordinates retained by the information query.

    Values may describe the whole calibration vector or just the retained
    coordinates.  Entries for fixed or bound-locked coordinates are dropped
    before validation so an equivalent full-length description is accepted.
    """
    values = tuple(values)
    width = len(information.coordinates)
    if len(values) == len(information.point):
        projected = tuple(values[index] for index in information.coordinates)
    elif len(values) == width:
        projected = values
    else:
        raise ValueError(message)
    return _finite(projected, message)


def _information_rows(information):
    width = len(information.coordinates)
    if len(_scales(information)) != width:
        raise ValueError('information coordinates and scales must have equal length')
    rows = []
    for row in information.rows:
        rows.append(tuple(_exact(value)
                          for value in _project(row, information, 'invalid information row')))
    return rows


def _coefficients(information, gradient):
    """Express a physical gradient in the solver coordinates held by ``information``.

    A gradient may be written over the whole calibration vector or directly
    over the free coordinates recorded by the current information query.
    Coordinates the query dropped because they are fixed or locked at a bound
    are therefore ignored in exactly the same way as in the query itself.
    """
    values = _project(gradient, information,
                      'contrast gradient must match calibration or free-coordinate dimension')
    return tuple(_exact(value) * _exact(scale)
                 for value, scale in zip(values, _scales(information)))


def _measurement_rows(information, candidate):
    sigma = _exact(candidate.sigma)
    rows = []
    for derivative in candidate.derivatives:
        values = _project(derivative, information,
                          'measurement derivative must match calibration or free-coordinate dimension')
        row = tuple(_exact(value) / sigma * _exact(scale)
                    for value, scale in zip(values, _scales(information)))
        rows.append(row)
    return tuple(rows)


def _prior_diagonal(ridge, scales, width):
    """Return the prior information in solver coordinates.

    ``ridge`` is a prior in the caller's physical parameter units.  A solver
    coordinate is ``physical / scale``, so the same prior contributes
    ``ridge * scale**2`` on the solver diagonal; this keeps an equivalent
    change of parameter units from altering the design.
    """
    if len(scales) != width:
        raise ValueError('information coordinates and scales must have equal length')
    return tuple(ridge * _exact(scale) * _exact(scale) for scale in scales)


def _normal_matrix(rows, prior, width):
    matrix = [[Fraction(0) for _ in range(width)] for _ in range(width)]
    for row in rows:
        for i, left in enumerate(row):
            if left:
                for j in range(width):
                    matrix[i][j] += left * row[j]
    for i, value in enumerate(prior):
        matrix[i][i] += value
    return matrix


def _analyze(matrix, contrasts):
    """Return the determinant and target variances in exact rational arithmetic.

    Working in exact arithmetic keeps genuine reductions visible even when the
    rounded before/after variance readings coincide, and makes equal gains
    compare equal so the documented name order resolves them.
    """
    width = len(matrix)
    count = len(contrasts)
    augmented = [matrix[i][:] + [contrast[i] for contrast in contrasts] for i in range(width)]
    determinant = Fraction(1)
    for column in range(width):
        pivot = next((row for row in range(column, width) if augmented[row][column]), None)
        if pivot is None:
            return Fraction(0), tuple(Fraction(0) for _ in range(count))
        if pivot != column:
            augmented[column], augmented[pivot] = augmented[pivot], augmented[column]
            determinant = -determinant
        diagonal = augmented[column][column]
        determinant *= diagonal
        inverse = Fraction(1) / diagonal
        for row in range(column + 1, width):
            factor = augmented[row][column] * inverse
            if factor:
                for item in range(column, width + count):
                    augmented[row][item] -= factor * augmented[column][item]
    variances = []
    for solution in range(count):
        values = [Fraction(0) for _ in range(width)]
        for row in reversed(range(width)):
            total = augmented[row][width + solution]
            for item in range(row + 1, width):
                total -= augmented[row][item] * values[item]
            values[row] = total / augmented[row][row]
        variances.append(sum((a * b for a, b in zip(contrasts[solution], values)), Fraction(0)))
    return determinant, tuple(variances)


def _gain_better(gain, cost, other_gain, other_cost):
    """Compare gain/cost without dividing, exactly."""
    return gain * other_cost > other_gain * cost


def _log_gain_better(ratio, cost, other_ratio, other_cost):
    """Compare log(ratio)/cost exactly.

    ``log(ratio1)/c1 > log(ratio2)/c2`` is equivalent to comparing the two
    logarithms scaled by the other cost, because both costs are positive.  The
    exact bracketing keeps mathematically equal gains tied so the documented
    name order decides them.
    """
    return _log_better(ratio, cost, other_ratio, other_cost)


def select_measurements(information, candidates, budget, *, ridge=1e-6, contrasts=(), criterion='determinant'):
    if type(budget) is not int or budget < 0:
        raise ValueError('measurement budget must be a nonnegative integer')
    if criterion not in ('determinant', 'contrast'):
        raise ValueError('unsupported design criterion')
    if not isfinite(ridge) or ridge <= 0:
        raise ValueError('information ridge must be finite and positive')
    ridge = _exact(ridge)
    contrast_vectors = tuple(_coefficients(information, row) for row in contrasts)
    if criterion == 'contrast' and not contrast_vectors:
        raise ValueError('contrast design requires at least one contrast')
    width = len(information.coordinates)
    rows = _information_rows(information)
    prior = _prior_diagonal(ridge, _scales(information), width)
    remaining = {}
    for candidate in candidates:
        if candidate.name in remaining:
            raise ValueError('measurement names must be unique')
        remaining[candidate.name] = candidate.cost, _measurement_rows(information, candidate)
    current_determinant, current_variances = _analyze(
        _normal_matrix(rows, prior, width), contrast_vectors)
    initial_logdet = _log_fraction(current_determinant)
    initial_variances = tuple(_as_float(value) for value in current_variances)
    steps = []
    while remaining and budget:
        best = None
        for name in sorted(remaining):
            cost, candidate_rows = remaining[name]
            if cost > budget:
                continue
            determinant, variances = _analyze(
                _normal_matrix(rows + list(candidate_rows), prior, width), contrast_vectors)
            reductions = tuple(before - after for before, after in zip(current_variances, variances))
            total = sum(reductions, Fraction(0))
            if criterion == 'determinant':
                if determinant <= 0 or current_determinant <= 0:
                    continue
                ratio = determinant / current_determinant
                if ratio <= 1:
                    continue
                if best is None or _log_gain_better(ratio, cost, best['ratio'], best['cost']):
                    best = {'name': name, 'cost': cost, 'rows': candidate_rows,
                            'determinant': determinant, 'variances': variances,
                            'reductions': reductions, 'total': total, 'ratio': ratio,
                            'gain': _log_float(ratio)}
            else:
                if total <= 0:
                    continue
                if best is None or _gain_better(total, cost, best['total'], best['cost']):
                    best = {'name': name, 'cost': cost, 'rows': candidate_rows,
                            'determinant': determinant, 'variances': variances,
                            'reductions': reductions, 'total': total,
                            'gain': _as_float(total)}
        if best is None:
            break
        name = best['name']
        cost, candidate_rows = remaining.pop(name)
        rows.extend(candidate_rows)
        current_determinant, current_variances = best['determinant'], best['variances']
        budget -= cost
        total = _exact_total(best['reductions'], best['total'])
        steps.append(DesignStep(
            name, cost, total if criterion == 'contrast' else best['gain'],
            _log_fraction(best['determinant']),
            tuple(_as_float(value) for value in best['variances']),
            tuple(_as_float(value) for value in best['reductions']), total))
    return Design(initial_logdet, initial_variances, tuple(steps), budget, tuple(sorted(remaining)))
