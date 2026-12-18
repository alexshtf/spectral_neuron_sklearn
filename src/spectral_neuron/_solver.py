"""Damped spectral Gauss–Newton with rank-one relaxation."""

from types import SimpleNamespace

import numpy as np
from scipy.linalg.lapack import dpotrf, dpotrs
from scipy.optimize import OptimizeResult

from ._loss import linearize, loss_model
from ._moreau import _moreau
from .model import _layout, _pack_spectrum, _symmetric_matrices

_RETENTION = 1 / 3  # Fraction of curvature kept along the last step and damping multiplier.
_MAX_DUAL_STEPS = 12  # Projection budget per factorization.
_DAMPING_DIVISOR = 5  # Start at a fifth of the mean curvature per packed entry.
_MACHINE_EPS = np.finfo(float).eps
_EPS = np.sqrt(_MACHINE_EPS)  # Pair gap floor and required fraction of predicted gain.
_BATCH_BYTES = 512 * 1024  # Target bytes for one table of spectral products.


def _features(X, q):
    """Cache input pairs and the map from triangular products to the full Gram."""
    def products(rows):
        tri = _layout(rows.shape[1])
        return (rows.T.take(tri.i, axis=0) * rows.T.take(tri.j, axis=0)).T

    # One index for each unordered feature pair and packed-entry pair.
    n, p = X.shape
    XX = products(X)
    left, right = _layout(p), _layout(q)
    m = len(right.i)
    index = left.index[:, None, :, None] * m + right.index[None, :, None, :]
    index = index.reshape(p * q, p * q)
    batch = max(1, _BATCH_BYTES // (m * XX.itemsize))

    def gram(prediction, rotation, separation):
        """Accumulate each sample's three outer products in triangular storage."""
        sums = np.zeros((XX.shape[1], m))
        for start in range(0, n, batch):
            s = slice(start, start + batch)
            terms = products(prediction[s]) + products(rotation[s]) + products(separation[s])
            sums += XX[s].T @ terms
        return sums.take(index)

    return gram


def _quadratic(k, spectrum, slopes, weights, gram, width):
    """Return the exact prediction derivatives and a positive semidefinite metric."""
    values, vectors, (active, mix) = spectrum
    n, dim = values.shape
    tri = _layout(dim)

    # A separated eigenvalue uses one projector. A cluster uses the mixture.
    v = vectors[:, :, k]
    vi, vj = v[:, tri.i], v[:, tri.j]
    vv = vi * vj
    J = vv * tri.scale
    if active.size:
        J[active] = _pack_spectrum(vectors[active], mix)

    # The slope chooses the neighbor. A missing neighbor has zero weight.
    rows = np.arange(n)
    h = np.clip(k - np.sign(slopes).astype(int), 0, dim - 1)
    u = vectors[rows, :, h]
    ui, uj = u[:, tri.i], u[:, tri.j]
    gap = np.maximum(abs(values[:, k] - values[rows, h]), max(width, _EPS))

    # Add the two pair-envelope squares to the Gauss–Newton square.
    pair = np.sqrt(abs(slopes) * (h != k) / (4 * gap))[:, None] * tri.scale
    rotation = pair * (ui * vj + vi * uj)
    separation = pair * (ui * uj - vv)
    return J, gram(J * np.sqrt(weights / n)[:, None], rotation, separation)


def _step(x, g, B, mu, pen, u, goal, cost):
    """Solve at fixed loss slopes, returning a trial and bounds on improvement."""
    # Add the same feature shift to each packed coordinate and factor once.
    p, q = pen.shape
    rho = (mu + pen.alpha) / np.sqrt(max(1, pen.norm_squared))
    H = B.copy()
    i = np.arange(q)
    H.reshape(p, q, p, q)[:, i, :, i] += mu * np.eye(p) + rho * pen.gram
    factor, info = dpotrf(H, lower=True, clean=False)
    if info:
        return None  # Roundoff in the Gram matrix may require more damping.

    edges = pen.apply(x)
    for _ in range(_MAX_DUAL_STEPS):
        # A feasible dual point bounds the best possible improvement.
        c = g + pen.adjoint(u)
        step, _ = dpotrs(factor, -c, lower=True, overwrite_b=True)
        upper = cost - np.vdot(u, edges) - (c @ step) / 2

        # Recover exact zeros from the projection normal, then check the gain.
        raw = x + step
        u, normal = pen.project(u + rho * pen.apply(raw))
        trial = pen.recover(normal / rho, raw)
        delta = trial - x
        trial_cost = pen(trial)
        gain = cost - trial_cost - (g + (H @ delta) / 2) @ delta
        # Stop at tolerance or when the gap is no larger than the gain.
        if upper <= max(goal, 2 * gain):
            break
    return trial, trial_cost, step, gain, max(upper, gain, 0.0), u


def minimize(X, y, k, loss, pen, x, max_iter, tol, smoothing=0.0):
    """Fit one start. Only exact trial scores consume the evaluation budget."""
    def evaluate(point, cost):
        packed = X @ point.reshape(pen.shape)
        values, vectors = np.linalg.eigh(_symmetric_matrices(packed, pen.dim))
        z, mix, margin = _moreau(values, k, smoothing)
        f, interval, curvature = loss_model(z, y, loss)
        return SimpleNamespace(
            x=point, cost=cost, loss=f, total=f + cost, spectrum=(values, vectors, mix),
            margin=margin, r=z - y, interval=interval, curvature=curvature,
        )

    def residual(step):
        return center.r + (J * (X @ step.reshape(pen.shape))).sum(axis=1)

    def slack(offset):
        """Error of the chosen supporting line at this residual."""
        lo, hi = center.interval
        return (np.where(offset > 0, hi, lo) - slopes) @ offset

    # The starting objective bounds the loss slopes at all later centers.
    center = evaluate(x, pen(x))
    history = [(0, center.loss, center.total)]
    gram = _features(X, pen.shape[1]) if max_iter else None
    size = np.sum(X**2) / len(y)
    slope_limit = max(1.0, 2 * np.sqrt(len(y) * center.total))
    dual = np.zeros_like(pen.apply(x))
    previous = np.zeros_like(x)
    radius = max(_MACHINE_EPS, center.total)
    B = mu = bound = None
    trials = 0

    while trials < max_iter:
        # A new center or tighter clipping radius needs a fresh metric.
        if B is None:
            slopes, weights = linearize(center.r, center.interval, center.curvature, radius)
            J, B = _quadratic(k, center.spectrum, slopes, weights, gram, smoothing)
            g = (X.T @ (slopes[:, None] * J)).ravel()

            # Relax a downhill step only if its curvature exceeds roundoff.
            floor = _MACHINE_EPS * max(1.0, B.trace())
            if previous @ (g + pen.adjoint(dual)) < 0:
                v = B @ previous
                energy = previous @ v
                if energy > floor * (previous @ previous):
                    B -= (1 - _RETENTION) * np.outer(v, v) / energy

            # Smooth loss curvature is at most two. The second term bounds
            # the spectral remainder, with a numerical fallback at a sharp tie.
            goal = tol * max(1.0, center.total)
            cap = max(floor, size * (2 + slope_limit / (center.margin or _EPS)))
            if mu is None:
                mu = weights.mean() / (_DAMPING_DIVISOR * pen.shape[1])
            mu = min(cap, max(floor, mu))
        else:
            mu = min(cap, mu / _RETENTION)

        # Retry a failed factorization without spending a trial evaluation.
        proposal = _step(center.x, g, B, mu, pen, dual, goal, center.cost)
        if proposal is None:
            bound = None
            if mu == cap:
                break
            continue

        # The loss support error is part of the certificate for every solve.
        trial, cost, step, gain, upper, dual = proposal
        error = slack(center.r)
        bound = upper + error
        radius = max(_MACHINE_EPS, upper)
        if not np.isfinite(bound + gain):
            bound = None
            break
        if bound <= goal:
            break
        if mu < cap:
            if error > max(goal, radius):
                B = None
                continue
            if upper > 2 * gain:
                continue

        # Score the original regularized objective before committing the step.
        candidate = evaluate(trial, cost)
        trials += 1
        drop = center.total - candidate.total
        if drop > 0 and drop >= _EPS * bound:
            previous, center = trial - center.x, candidate
            history.append((trials, center.loss, center.total))
            mu *= _RETENTION if drop >= gain else 1 / _RETENTION
            B = bound = None
        elif mu == cap and trials < max_iter:
            # Freeze the metric and refine both duals with the same raw step.
            rate = (_RETENTION * weights + mu / size) / len(y)
            slopes = np.clip(slopes + rate * residual(step), *center.interval)
            g = (X.T @ (slopes[:, None] * J)).ravel()

    gap = None if bound is None else upper - gain + slack(residual(trial - center.x))
    return OptimizeResult(
        x=center.x, fun=float(center.total), history=history, nit=trials,
        success=bool(bound is not None and bound <= goal),
        model_decrease_bound=bound, model_gap=gap,
    )
