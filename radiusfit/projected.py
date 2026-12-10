"""Identify fixed and outward-pointing gradient coordinates."""


def active(bounds, point, gradient):
    labels = []
    for x, g, lo, hi in zip(point, gradient, bounds.lower, bounds.upper, strict=True):
        if lo == hi:
            label = 'fixed'
        elif x == lo and g >= 0:
            label = 'lower'
        elif x == hi and g <= 0:
            label = 'upper'
        else:
            label = 'free'
        labels.append(label)
    return tuple(labels)


def restrict(values, labels):
    return tuple(x if label == 'free' else 0.0 for x, label in zip(values, labels, strict=True))
