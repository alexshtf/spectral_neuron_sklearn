"""Mean losses and feasible slopes for their first-order models."""

import numpy as np
from scipy.special import expit

LOSSES = ("squared_error", "absolute_error", "log_loss")


def loss_model(z, y, loss):
    """Return the value, slope interval and smooth curvature if available."""
    r, n = z - y, len(y)
    if loss == "absolute_error":
        return abs(r).mean(), (-1 / n, 1 / n), None
    if loss == "squared_error":
        a = 2 * r / n
        return (r**2).mean(), (a, a), np.full_like(z, 2.0)
    if loss == "log_loss":
        p = expit(z)
        a = (p - y) / n
        return np.logaddexp(0.0, (1 - 2 * y) * z).mean(), (a, a), p * expit(-z)
    raise ValueError(f"loss must be one of {LOSSES}, got {loss!r}")


def linearize(r, interval, curvature, radius):
    """Pick a feasible mean slope and a positive semidefinite metric weight."""
    if curvature is not None:
        return interval[0], curvature
    scale = np.maximum(abs(r), radius)
    return r / scale / len(r), 1 / scale
