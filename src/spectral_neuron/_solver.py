"""Damped spectral Gauss–Newton with a rank-one curvature correction."""

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import OptimizeResult
from scipy.special import expit

from ._loss import loss_and_gradient
from ._penalty import _packing
from .model import _symmetric_layout, _symmetric_matrices

_EPS = np.sqrt(np.finfo(float).eps)


def _loss_model(z, y, loss, derivative, radius):
    """Mean slopes, per-example curvature, and mean supporting-line error."""
    if loss == "squared_error":
        return derivative, np.full_like(z, 2.0), 0.0
    if loss == "absolute_error":
        r = z - y
        scale = np.maximum(abs(r), radius)
        a = r / scale
        return a / len(y), 1 / scale, np.mean(abs(r) - a * r)
    return derivative, expit(z) * expit(-z), 0.0


def _products(A):
    """Distinct entries of the row-wise outer products, without isometric scaling."""
    i, j, _ = _packing(A.shape[1])
    return A[:, i] * A[:, j]


def _quadratic(X, k, values, vectors, derivative, weights, XX):
    """Contract input and spectral second moments, then expand the two symmetries."""
    n, dim = values.shape
    i, j, f = _packing(dim)
    v = vectors[:, :, k]
    P = v[:, i] * v[:, j] * f
    g = (X.T @ (derivative[:, None] * P)).ravel()
    # The neighboring eigenvalue on the descent side limits the change in the gap.
    h = np.clip(k - np.sign(derivative).astype(int), 0, dim - 1)
    u = vectors[np.arange(n), :, h]
    gap = np.maximum(abs(values[:, k] - values[np.arange(n), h]), _EPS)
    c = np.sqrt(abs(derivative) * (h != k) / (4 * gap))[:, None] * f
    L = P * np.sqrt(weights / n)[:, None]
    A = c * (u[:, i] * v[:, j] + v[:, i] * u[:, j])
    C = c * (u[:, i] * u[:, j] - v[:, i] * v[:, j])
    # Expand feature pairs and packed matrix pairs only after summing over samples.
    rows = _symmetric_layout(X.shape[1])[0]
    cols = _symmetric_layout(len(i))[0]
    width = len(i) * (len(i) + 1) // 2
    M = np.zeros((XX.shape[1], width))
    # Keep each temporary table near 2 MiB even for high matrix dimensions.
    block = max(1, 2**18 // width)
    for start in range(0, n, block):
        t = slice(start, start + block)
        W = _products(L[t]) + _products(A[t]) + _products(C[t])
        M += XX[t].T @ W
    B = M[:, cols][rows].transpose(0, 2, 1, 3)
    return g, B.reshape(g.size, g.size)


def _step(x, g, B, mu, pen, u, goal):
    """One factorization, then projected ascent on the penalty dual."""
    rho = (mu + pen.alpha) / np.sqrt(max(1, pen.norm_squared))
    H = B.copy()
    H.flat[:: len(x) + 1] += mu
    # This extra damping also makes rho a safe dual step.
    if pen.alpha:
        j = np.arange(pen.shape[1])
        H.reshape(pen.shape + pen.shape)[:, j, :, j] += rho * (pen.D.T @ pen.D)
    factor = cho_factor(H, check_finite=False)
    value, diff = pen(x), pen.apply(x)
    for _ in range(12):
        b = g + pen.adjoint(u)
        s = cho_solve(factor, -b, check_finite=False)
        # Weak duality bounds the best possible model decrease from above.
        bound = value - np.sum(u * diff) - 0.5 * (b @ s)
        u, normal = pen.project(u + rho * pen.apply(x + s))
        candidate = pen.recover(normal / rho, x + s)
        d = candidate - x
        gain = value - pen(candidate) - (g + 0.5 * (H @ d)) @ d
        if bound <= goal or gain >= 0.5 * bound:
            break
    return candidate, gain, max(gain, bound, 0.0), u


def minimize(X, y, k, loss, pen, x, max_iter, tol):
    """Fit from one start. X includes the bias and excludes anchored columns."""

    def evaluate(t):
        values, vectors = np.linalg.eigh(_symmetric_matrices(X @ t.reshape(pen.shape), pen.dim))
        f, derivative = loss_and_gradient(values[:, k], y, loss)
        return f + pen(t), f, values, vectors, derivative

    value, f, values, vectors, derivative = evaluate(x)
    history = [(0, f, value)]
    u = np.zeros_like(pen.apply(x))
    XX = _products(X) if max_iter else None
    prev = np.zeros_like(x)
    floor = max(_EPS**2, tol)
    radius, mu = 0.25, 0.0
    fresh, success = True, False
    trials = 0
    bound = gap = None
    while trials < max_iter:
        if fresh:
            a, w, error = _loss_model(values[:, k], y, loss, derivative, radius)
            g, B = _quadratic(X, k, values, vectors, a, w, XX)
            # Ease curvature along the last step while its estimated slope stays negative.
            if prev @ (g + pen.adjoint(u)) < 0:
                v = B @ prev
                B -= (2 / 3) * np.outer(v, v) / max(_EPS**2, prev @ v)
            mu = mu or w.mean() / (5 * pen.shape[1])
        mu = max(mu, 1e-10, 10 * np.finfo(float).eps * B.trace())
        goal = tol * max(1.0, value)
        trial, gain, bound, u = _step(x, g, B, mu, pen, u, goal)
        gap = bound - gain
        if not np.isfinite(bound + gain) or mu > 1e16:
            break
        # Tighten any inexact loss slopes before they hide a useful step.
        if error > max(goal, 0.5 * bound) and radius > floor:
            radius, fresh = max(floor, radius / 4), True
            continue
        if bound <= goal:
            success = error <= goal
            break
        fresh = False
        if gain < 0.5 * bound:
            mu *= 4
            continue
        result = evaluate(trial)
        trials += 1
        ratio = (value - result[0]) / gain
        if ratio >= 0.05 and result[0] < value:
            radius = max(floor, 2 * (value - result[0]))
            value, f, values, vectors, derivative = result
            prev, x, fresh = trial - x, trial, True
            history.append((trials, f, value))
            bound = gap = None
        if ratio > 0.75:
            mu *= 0.3
        elif ratio < 0.25:
            mu *= 4
    return OptimizeResult(
        x=x,
        fun=float(value),
        history=history,
        nit=trials,
        success=bool(success),
        model_decrease_bound=bound,
        model_gap=gap,
    )
