"""Radius updates driven by model agreement and observed boundary use."""


def updated_radius(radius, trial, decision, settings):
    if decision.ratio is None or decision.ratio < 0.25:
        return max(settings.minimum_radius, radius * 0.25)
    if decision.ratio > 0.75 and trial.size >= 0.8 * radius:
        return min(settings.maximum_radius, radius * 2)
    return radius
