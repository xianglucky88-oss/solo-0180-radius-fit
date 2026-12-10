"""Refit nuisance parameters against explicitly fixed coordinate values."""
from dataclasses import replace
from .settings import Settings
from .solve import solve


def scan(model, seed, coordinate, values, settings=Settings()):
    seed = model.point(seed)
    if not 0 <= coordinate < model.dimension:
        raise ValueError('invalid profile coordinate')
    results = []
    for value in values:
        bounds = model.bounds.with_fixed(coordinate, value)
        result = solve(replace(model, bounds=bounds), bounds.clip(seed), settings)
        results.append((value, result))
    return tuple(results)
