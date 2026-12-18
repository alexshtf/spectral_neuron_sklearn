"""Spectral Gauss–Newton with rank-one relaxation and monotone steps."""

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import OptimizeResult
from scipy.special import expit

from ._loss import loss_and_gradient
from ._penalty import _packing
from .model import _symmetric_layout, _symmetric_matrices

_RETENTION = 1 / 3  # Keep this fraction of curvature or damping on a productive step.
_MAX_DUAL_STEPS = 12  # Limit the work spent on any one factorization.
_DAMPING_DIVISOR = 5  # Start at a fifth of mean curvature per packed entry.

_MACHINE_EPS = np.finfo(float).eps
_EPS = np.sqrt(_MACHINE_EPS)  # Eigenvalue gap floor at a tie.
_BATCH_BYTES = 2 * 1024**2  # Target size of one table of spectral products.


def _loss_model(z, y, loss, derivative, radius):
    """Return mean-loss slopes, per-sample curvature and mean slope error."""
    if loss == "squared_error":
        return derivative, np.full_like(z, 2.0), 0.0
    if loss == "log_loss":
        return derivative, expit(z) * expit(-z), 0.0

    # The absolute-loss supporting line misses by at most radius / 4.
    residual = z - y
    scale = np.maximum(abs(residual), radius)
    slope = residual / scale
    return slope / len(y), 1 / scale, np.mean(abs(residual) - slope * residual)


def _products(rows):
    """Lower triangle of each row's outer product."""
    i, j, _ = _packing(rows.shape[1])
    return rows[:, i] * rows[:, j]


def _gram(XX, p, prediction, rotation, separation):
    """Sum (x xᵀ) ⊗ (r rᵀ) over samples and the three spectral rows r."""
    # Accumulate only distinct pairs of features and distinct pairs of entries.
    n, q = prediction.shape
    pairs = q * (q + 1) // 2
    sums = np.zeros((XX.shape[1], pairs))
    batch = max(1, _BATCH_BYTES // (pairs * sums.itemsize))
    for start in range(0, n, batch):
        s = slice(start, start + batch)
        products = _products(prediction[s]) + _products(rotation[s]) + _products(separation[s])
        sums += XX[s].T @ products

    # Expand the two triangles and order each axis by (feature, entry).
    features, _ = _symmetric_layout(p)
    entries, _ = _symmetric_layout(q)
    by_entry = sums[:, entries]
    blocks = by_entry[features]
    return blocks.swapaxes(1, 2).reshape(p * q, p * q)


def _quadratic(X, k, values, vectors, derivative, weights, XX):
    """Gradient and curvature of the local spectral loss model."""
    # For a simple eigenvalue the derivative is the packed projector vvᵀ.
    n, dim = values.shape
    i, j, scale = _packing(dim)
    v = vectors[:, :, k]
    projector = v[:, i] * v[:, j] * scale
    gradient = (X.T @ (derivative[:, None] * projector)).ravel()
    prediction = projector * np.sqrt(weights / n)[:, None]

    # Look below k for positive slopes and above k for negative slopes.
    # Clipping to k disables a pair that would lie outside the spectrum.
    sample = np.arange(n)
    h = np.clip(k - np.sign(derivative).astype(int), 0, dim - 1)
    u = vectors[sample, :, h]
    gap = np.maximum(abs(values[:, k] - values[sample, h]), _EPS)

    # Each squared pair term has weight |slope| / (8 gap) in the model.
    # Its curvature is twice that, and zero when there is no neighbor.
    pair = np.sqrt(abs(derivative) * (h != k) / (4 * gap))[:, None] * scale
    rotation = pair * (u[:, i] * v[:, j] + v[:, i] * u[:, j])
    separation = pair * (u[:, i] * u[:, j] - v[:, i] * v[:, j])
    return gradient, _gram(XX, X.shape[1], prediction, rotation, separation)


def _step(x, g, B, mu, pen, u, goal):
    """Bound the model decrease from both sides by projected dual ascent."""
    # Add the same feature damping for each packed entry. The rho DᵀD term
    # makes rho a safe dual step. All projections share one factorization.
    p, q = pen.shape
    rho = (mu + pen.alpha) / np.sqrt(max(1, pen.norm_squared))
    shift = mu * np.eye(p) + rho * pen.gram
    H = np.kron(shift, np.eye(q))
    H += B
    factor = cho_factor(H, check_finite=False)

    # A feasible dual point bounds the best model decrease from above.
    penalty, differences = pen(x), pen.apply(x)
    for _ in range(_MAX_DUAL_STEPS):
        slope = g + pen.adjoint(u)
        step = cho_solve(factor, -slope, check_finite=False)
        bound = penalty - np.sum(u * differences) - (slope @ step) / 2

        # Recover a primal step with exact zeros for inactive groups.
        raw = x + step
        u, normal = pen.project(u + rho * pen.apply(raw))
        trial = pen.recover(normal / rho, raw)
        delta = trial - x
        gain = penalty - pen(trial) - (g + (H @ delta) / 2) @ delta
        if bound <= goal or bound - gain <= gain:
            break
    return trial, gain, max(gain, bound, 0.0), u


def minimize(X, y, k, loss, pen, x, max_iter, tol):
    """Fit one start. Only evaluations of exact trial scores consume the budget."""

    def evaluate(point):
        matrices = _symmetric_matrices(X @ point.reshape(pen.shape), pen.dim)
        values, vectors = np.linalg.eigh(matrices)
        f, derivative = loss_and_gradient(values[:, k], y, loss)
        return f + pen(point), f, (values, vectors, derivative)

    # Score the initial point even when the budget is zero.
    objective, data_loss, inputs = evaluate(x)
    history = [(0, data_loss, objective)]

    # Reuse the feature products and the dual estimate across trials.
    XX = _products(X) if max_iter else None
    dual = np.zeros_like(pen.apply(x))
    previous = np.zeros_like(x)
    radius = max(_MACHINE_EPS, objective)
    damping = None
    curvature = None
    bound = gap = None
    trials = 0
    success = False

    while trials < max_iter:
        # A rejected step reuses the quadratic at the current point.
        if curvature is None:
            values, vectors, derivative = inputs
            slopes, weights, error = _loss_model(values[:, k], y, loss, derivative, radius)
            gradient, curvature = _quadratic(X, k, values, vectors, slopes, weights, XX)

            # Relax a downhill direction only if its curvature is distinguishable
            # from roundoff. In the null space, the computed energy can have either sign.
            roundoff = _MACHINE_EPS * max(1.0, curvature.trace())
            if previous @ (gradient + pen.adjoint(dual)) < 0:
                v = curvature @ previous
                energy = previous @ v
                if energy > roundoff * (previous @ previous):
                    curvature -= (1 - _RETENTION) * np.outer(v, v) / energy

            # Start in units of loss curvature and stay above roundoff.
            if damping is None:
                damping = weights.mean() / (_DAMPING_DIVISOR * pen.shape[1])
            damping = max(damping, roundoff)

        # Bound the remaining improvement in the damped model.
        goal = tol * max(1.0, objective)
        trial, gain, bound, dual = _step(x, gradient, curvature, damping, pen, dual, goal)
        gap = bound - gain
        if not np.isfinite(bound + gain) or damping > 1 / _MACHINE_EPS:
            break

        # Use the bound as the next radius. Rebuild at this point if the
        # supporting-line error would hide an improvement of that size.
        radius = max(_MACHINE_EPS, bound)
        if error > max(goal, radius):
            curvature = None
            continue
        if bound <= goal:
            success = error <= goal
            break

        # Score the trial only if the gap is no larger than the predicted gain.
        met_prediction = False
        if gap <= gain:
            score, data_loss, next_inputs = evaluate(trial)
            trials += 1
            met_prediction = objective - score >= gain
            if score < objective:
                previous = trial - x
                x, objective, inputs = trial, score, next_inputs
                history.append((trials, data_loss, objective))
                curvature = None
                bound = gap = None

        # Reduce damping for a full predicted gain. Reverse the update for
        # an inaccurate solve, a rejection or a smaller improvement.
        damping *= _RETENTION if met_prediction else 1 / _RETENTION

    return OptimizeResult(
        x=x,
        fun=float(objective),
        history=history,
        nit=trials,
        success=bool(success),
        model_decrease_bound=bound,
        model_gap=gap,
    )
