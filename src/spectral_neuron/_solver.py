"""Variable-metric descent for a spectral neuron with optional Moreau smoothing."""

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import OptimizeResult
from scipy.special import expit

from ._loss import loss_and_gradient
from ._moreau import _moreau
from ._penalty import _packing
from .model import _symmetric_layout, _symmetric_matrices

_RETENTION = 1 / 3  # Curvature retained along the last step, also the damping factor.
_MAX_DUAL_STEPS = 12  # Projection budget per Cholesky factorization.
_DAMPING_DIVISOR = 5  # Start at a fifth of mean curvature per packed entry.
_MACHINE_EPS = np.finfo(float).eps
_EPS = np.sqrt(_MACHINE_EPS)  # Floor for pair gaps and the fraction of predicted gain.
_BATCH_BYTES = 512 * 1024  # Target size of one table of spectral products.


def _loss_model(z, y, loss, derivative, radius):
    """Initial mean slopes, curvature weights and feasible mean slopes."""
    if loss == "squared_error":
        return derivative, np.full_like(z, 2.0), (derivative, derivative)
    if loss == "log_loss":
        return derivative, expit(z) * expit(-z), (derivative, derivative)

    # Start inside the dual box of the exact absolute loss.
    residual = z - y
    scale = np.maximum(abs(residual), radius)
    return residual / scale / len(y), 1 / scale, (-1 / len(y), 1 / len(y))


def _products(rows):
    """Lower triangle of each row's outer product."""
    i, j, _ = _packing(rows.shape[1])
    return (np.take(rows.T, i, axis=0) * np.take(rows.T, j, axis=0)).T


def _features(X, q):
    """Cache input pairs and the map from two triangular indices to the full Gram."""
    p = X.shape[1]
    features, _ = _symmetric_layout(p)
    entries, _ = _symmetric_layout(q)
    pairs = q * (q + 1) // 2
    # Index the compressed sum in (feature, entry, feature, entry) order.
    index = features[:, None, :, None] * pairs + entries[None, :, None, :]
    return _products(X), index.reshape(p * q, p * q)


def _gram(features, prediction, rotation, separation):
    """Sum (x xᵀ) ⊗ (r rᵀ) over samples and the three spectral rows r."""
    XX, index = features
    n, q = prediction.shape
    sums = np.zeros((XX.shape[1], q * (q + 1) // 2))
    batch = max(1, _BATCH_BYTES // sums[0].nbytes)
    for start in range(0, n, batch):
        s = slice(start, start + batch)
        products = _products(prediction[s]) + _products(rotation[s]) + _products(separation[s])
        sums += XX[s].T @ products
    return np.take(sums, index)


def _quadratic(k, spectrum, slopes, weights, features, width):
    """Packed prediction derivatives and a positive semidefinite proposal metric."""
    # A separated eigenvalue uses its own projector. Near a collision the
    # exact gradient is the difference of two capped-simplex projections.
    values, vectors, (active, mix) = spectrum
    n, dim = values.shape
    i, j, scale = _packing(dim)
    v = vectors[:, :, k]
    vi, vj = v[:, i], v[:, j]
    vv = vi * vj
    projector = vv * scale
    if active.size:
        V = vectors[active]
        P = (V * mix[:, None, :]) @ V.swapaxes(1, 2)
        projector[active] = P[:, i, j] * scale
    prediction = projector * np.sqrt(weights / n)[:, None]

    # The signed loss slope selects the lower or upper Ky Fan boundary.
    # Clipping a missing neighbor to k gives that pair zero weight.
    row = np.arange(n)
    h = np.clip(k - np.sign(slopes).astype(int), 0, dim - 1)
    u = vectors[row, :, h]
    ui, uj = u[:, i], u[:, j]
    gap = np.maximum(abs(values[:, k] - values[row, h]), max(width, _EPS))

    # The envelope at twice the floored gap has two squared terms on this plane.
    # These condition the step. The decrease test uses the full spectrum.
    pair = np.sqrt(abs(slopes) * (h != k) / (4 * gap))[:, None] * scale
    rotation = pair * (ui * vj + vi * uj)
    separation = pair * (ui * uj - vv)
    return projector, _gram(features, prediction, rotation, separation)


def _step(x, g, B, mu, pen, u, goal, penalty):
    """Propose a point and bound the model decrease at fixed loss slopes."""
    # The rho DᵀD term makes rho a safe step for the penalty dual.
    # Add the same p-by-p shift to each packed entry.
    p, q = pen.shape
    rho = (mu + pen.alpha) / np.sqrt(max(1, pen.norm_squared))
    H = B.copy()
    entry = np.arange(q)
    H.reshape(p, q, p, q)[:, entry, :, entry] += mu * np.eye(p) + rho * pen.gram
    factor = cho_factor(H, check_finite=False)

    # Any feasible u gives a lower bound on the model, hence an upper
    # bound on improvement. Keep the matching raw step for the loss dual.
    edges = pen.apply(x)
    for _ in range(_MAX_DUAL_STEPS):
        slope = g + pen.adjoint(u)
        step = cho_solve(factor, -slope, check_finite=False)
        raw = x + step
        upper = penalty - np.vdot(u, edges) - (slope @ step) / 2

        # Projection preserves exact zeros. Check the gain at the recovered
        # point before spending another solve on the same factorization.
        u, normal = pen.project(u + rho * pen.apply(raw))
        trial = pen.recover(normal / rho, raw)
        delta = trial - x

        # With individual features D trial = normal / rho, whose support
        # value is already known. Group recovery can change the differences.
        cost = pen(trial) if pen.groups else np.vdot(u, normal) / rho
        gain = penalty - cost - (g + (H @ delta) / 2) @ delta
        if upper <= goal or upper <= 2 * gain:
            break
    return trial, step, gain, max(upper, gain, 0.0), u


def minimize(X, y, k, loss, pen, x, max_iter, tol, smoothing=0.0):
    """Fit one start. Only exact trial scores consume the evaluation budget."""

    def evaluate(point):
        matrices = _symmetric_matrices(X @ point.reshape(pen.shape), pen.dim)
        values, vectors = np.linalg.eigh(matrices)
        z, mix, margin = _moreau(values, k, smoothing)
        f, derivative = loss_and_gradient(z, y, loss)
        penalty = pen(point)
        return f + penalty, f, ((values, vectors, mix), z, derivative, margin, penalty)

    def linear_residual(step):
        return z - y + (J * (X @ step.reshape(pen.shape))).sum(axis=1)

    # Score even a zero-budget start. Bound loss slopes on the sublevel set.
    objective, data_loss, inputs = evaluate(x)
    history = [(0, data_loss, objective)]
    features = _features(X, pen.shape[1]) if max_iter else None
    size = np.sum(X**2) / len(y)
    slope_limit = max(1.0, 2 * np.sqrt(len(y) * objective))
    dual = np.zeros_like(pen.apply(x))
    previous = np.zeros_like(x)
    radius = max(_MACHINE_EPS, objective)
    B = damping = bound = gap = None
    success = False
    trials = 0

    while trials < max_iter:
        if B is None:
            spectrum, z, derivative, margin, penalty = inputs
            slopes, weights, interval = _loss_model(z, y, loss, derivative, radius)
            J, B = _quadratic(k, spectrum, slopes, weights, features, smoothing)
            g = (X.T @ (slopes[:, None] * J)).ravel()

            # Relax only a downhill direction with energy above roundoff.
            floor = _MACHINE_EPS * max(1.0, B.trace())
            if previous @ (g + pen.adjoint(dual)) < 0:
                v = B @ previous
                energy = previous @ v
                if energy > floor * (previous @ previous):
                    B -= (1 - _RETENTION) * np.outer(v, v) / energy

            # At the cap, the model majorizes the true objective. An exact
            # tie at zero smoothing has only a numerical fallback.
            cap = max(floor, size * (2 + slope_limit / (margin or _EPS)))
            if damping is None:
                damping = weights.mean() / (_DAMPING_DIVISOR * pen.shape[1])
            damping = min(cap, max(damping, floor))

        # Include the loss supporting-line error in the decrease certificate.
        goal = tol * max(1.0, objective)
        trial, step, gain, upper, dual = _step(x, g, B, damping, pen, dual, goal, penalty)
        error = (derivative - slopes) @ (z - y)
        bound = upper + error
        radius = max(_MACHINE_EPS, upper)
        if not np.isfinite(bound + gain):
            break
        # Refine a loose supporting line before scoring. Each such rebuild
        # reduces its radius by at least four. The cap freezes the metric.
        if damping < cap and error > max(goal, radius):
            B = None
            continue
        if bound <= goal:
            success = True
            break

        # Score a sufficiently accurate proposal, or always score at the cap.
        if upper <= 2 * gain or damping >= cap:
            score, data_loss, next_inputs = evaluate(trial)
            trials += 1
            drop = objective - score
            if drop > 0 and drop >= _EPS * bound:
                previous = trial - x
                x, objective, inputs = trial, score, next_inputs
                history.append((trials, data_loss, objective))
                B = bound = None
                damping *= _RETENTION if drop >= gain else 1 / _RETENTION
                continue

        # Rejections reuse the metric. At the cap also project the loss dual
        # using the same raw step as the last penalty projection.
        if damping >= cap and trials < max_iter:
            rate = (_RETENTION * weights + damping / size) / len(y)
            slopes = np.clip(slopes + rate * linear_residual(step), *interval)
            g = (X.T @ (slopes[:, None] * J)).ravel()
        damping = min(cap, damping / _RETENTION)

    # Primal-dual gap for the full model, including its loss support function.
    if bound is not None:
        r = linear_residual(trial - x)
        lo, hi = interval
        gap = upper - gain + np.maximum((lo - slopes) * r, (hi - slopes) * r).sum()

    return OptimizeResult(
        x=x, fun=float(objective), history=history, nit=trials, success=success,
        model_decrease_bound=bound, model_gap=gap,
    )
