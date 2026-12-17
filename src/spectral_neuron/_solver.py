"""Damped spectral Gauss–Newton with a rank-one curvature correction."""

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import OptimizeResult
from scipy.special import expit

from ._loss import loss_and_gradient
from ._penalty import _packing
from .model import _symmetric_layout, _symmetric_matrices

_MACHINE_EPS = np.finfo(float).eps
_EPS = np.sqrt(_MACHINE_EPS)  # Minimum eigenvalue gap at a tie.
_PRODUCT_BATCH_BYTES = 2 * 1024**2  # 2 MiB per temporary product table.

# The pair terms have coefficient |slope| / (8 * gap) in the loss model.
# In (1/2) d.T @ B @ d the denominator for B is half as large.
_PAIR_CURVATURE_DIVISOR = 4
_RANK_ONE_RELAXATION = 2 / 3  # Retain at least one third of the curvature.

# Stop the dual solve once the step captures enough of the possible decrease.
_MAX_DUAL_STEPS = 12
_MIN_GAIN_FRACTION = 0.5

# The absolute-loss radius follows accepted progress and shrinks on retries.
_INITIAL_RADIUS = 0.25
_RADIUS_PER_UNIT_DECREASE = 2.0
_RADIUS_SHRINK = 0.25

# Scale initial damping to the mean loss curvature per packed entry.
_INITIAL_DAMPING_DIVISOR = 5
_MIN_DAMPING = 1e-10
_TRACE_DAMPING_FLOOR = 10 * _MACHINE_EPS
_MAX_DAMPING = 1e16

# Compare the actual objective decrease with the model's prediction.
_ACCEPT_RATIO = 0.05
_POOR_RATIO = 0.25
_GOOD_RATIO = 0.75
_DAMPING_INCREASE = 4.0
_DAMPING_DECREASE = 0.3


def _loss_model(z, y, loss, derivative, radius):
    """Mean slopes, per-example curvature, and mean supporting-line error."""
    # Squared error has constant second derivative.
    if loss == "squared_error":
        return derivative, np.full_like(z, 2.0), 0.0

    # Near a kink, use a finite curvature and track the error in the slope model.
    if loss == "absolute_error":
        residual = z - y
        scale = np.maximum(abs(residual), radius)
        slope = residual / scale
        error = np.mean(abs(residual) - slope * residual)
        return slope / len(y), 1 / scale, error

    # Evaluate the logistic curvature without cancellation at large logits.
    return derivative, expit(z) * expit(-z), 0.0


def _products(A):
    """Distinct entries of the row-wise outer products, without isometric scaling."""
    i, j, _ = _packing(A.shape[1])
    return A[:, i] * A[:, j]


def _quadratic(X, k, values, vectors, derivative, weights, XX):
    """Build the loss gradient and curvature in (feature, packed entry) order.

    Each sample contributes three outer products to the curvature, one for
    each row kron(x, r) formed from the features x and a packed spectral row r.
    Use cached products XX = _products(X) to avoid forming the full Jacobian.
    """
    # For a simple eigenvalue, the derivative with respect to the matrix is
    # outer(v, v). Pack its lower triangle, scaling off-diagonals by sqrt(2).
    n, dim = values.shape
    i, j, pack_scale = _packing(dim)
    v = vectors[:, :, k]
    projector = v[:, i] * v[:, j] * pack_scale

    # Apply the chain rule through the affine matrix. Only the loss slopes
    # already include the 1/n factor from averaging over samples.
    gradient = (X.T @ (derivative[:, None] * projector)).ravel()
    loss_rows = projector * np.sqrt(weights / n)[:, None]

    # Look below k for positive slopes and above k for negative slopes.
    # A missing neighbor or zero slope selects k and disables both pair terms.
    samples = np.arange(n)
    neighbor = np.clip(k - np.sign(derivative).astype(int), 0, dim - 1)
    u = vectors[samples, :, neighbor]
    gap = np.maximum(abs(values[:, k] - values[samples, neighbor]), _EPS)

    # For a perturbation E, the two rows measure eigenvector coupling
    # (2 u.T E v) and relative eigenvalue motion (u.T E u - v.T E v).
    pair_weight = abs(derivative) * (neighbor != k) / (_PAIR_CURVATURE_DIVISOR * gap)
    pair_scale = np.sqrt(pair_weight)[:, None] * pack_scale
    rotation_rows = pair_scale * (u[:, i] * v[:, j] + v[:, i] * u[:, j])
    gap_rows = pair_scale * (u[:, i] * u[:, j] - v[:, i] * v[:, j])

    # Store one sum per distinct feature pair and distinct packed-entry pair.
    # Batch the samples to bound the temporary table of entry products.
    n_entries = projector.shape[1]
    n_pairs = n_entries * (n_entries + 1) // 2
    pair_sums = np.zeros((XX.shape[1], n_pairs))
    batch_size = max(1, _PRODUCT_BATCH_BYTES // (n_pairs * pair_sums.itemsize))

    # Each curvature entry is a sum of products x[a] * x[b] * r[i] * r[j].
    for start in range(0, n, batch_size):
        batch = slice(start, start + batch_size)
        entry_products = (
            _products(loss_rows[batch])
            + _products(rotation_rows[batch])
            + _products(gap_rows[batch])
        )
        pair_sums += XX[batch].T @ entry_products

    # Restore both triangles, then reorder (a, b, i, j) to (a, i, b, j)
    # so each axis of the final matrix follows the gradient's parameter order.
    feature_pairs = _symmetric_layout(X.shape[1])[0]
    entry_pairs = _symmetric_layout(n_entries)[0]
    curvature = pair_sums[:, entry_pairs]
    curvature = curvature[feature_pairs].swapaxes(1, 2)
    return gradient, curvature.reshape(gradient.size, gradient.size)


def _step(x, g, B, mu, pen, u, goal):
    """Solve the damped quadratic approximately by projected dual ascent."""
    # Add mu I for stability and rho D.T D so rho is a safe dual step size.
    # D mixes features independently for each packed matrix entry.
    rho = (mu + pen.alpha) / np.sqrt(max(1, pen.norm_squared))
    H = B.copy()
    H.flat[:: len(x) + 1] += mu
    if pen.alpha:
        blocks = H.reshape(pen.shape + pen.shape)
        entries = np.arange(pen.shape[1])
        blocks[:, entries, :, entries] += rho * (pen.D.T @ pen.D)

    # All dual updates share one factorization and the same base point.
    factor = cho_factor(H, check_finite=False)
    penalty, differences = pen(x), pen.apply(x)
    for _ in range(_MAX_DUAL_STEPS):
        # The minimizer at fixed dual u gives an upper bound on model decrease.
        slope = g + pen.adjoint(u)
        step = cho_solve(factor, -slope, check_finite=False)
        bound = penalty - np.sum(u * differences) - (slope @ step) / 2

        # Project onto the dual norm balls and recover a primal candidate.
        u, normal = pen.project(u + rho * pen.apply(x + step))
        candidate = pen.recover(normal / rho, x + step)

        # Compare the candidate's predicted decrease with the dual bound.
        delta = candidate - x
        gain = penalty - pen(candidate) - (g + (H @ delta) / 2) @ delta
        if bound <= goal or gain >= _MIN_GAIN_FRACTION * bound:
            break

    return candidate, gain, max(gain, bound, 0.0), u


def minimize(X, y, k, loss, pen, x, max_iter, tol):
    """Fit from one start. X includes the bias and excludes anchored columns.

    Only evaluations of trial points consume the budget. The history contains
    the starting point and accepted trials, each with its loss and objective.
    """

    def evaluate(point):
        """Score the exact objective and keep the inputs for the next model."""
        matrices = _symmetric_matrices(X @ point.reshape(pen.shape), pen.dim)
        values, vectors = np.linalg.eigh(matrices)
        data_loss, derivative = loss_and_gradient(values[:, k], y, loss)
        return data_loss + pen(point), data_loss, (values, vectors, derivative)

    # Score the start even when the trial budget is zero.
    objective, data_loss, model_inputs = evaluate(x)
    history = [(0, data_loss, objective)]
    trials = 0
    converged = False
    bound = gap = None

    # Reuse the feature products, dual estimate and last accepted step across trials.
    feature_products = _products(X) if max_iter else None
    dual = np.zeros_like(pen.apply(x))
    last_step = np.zeros_like(x)

    # Only a new point or a tighter loss radius requires rebuilding the quadratic.
    radius = _INITIAL_RADIUS
    min_radius = max(_MACHINE_EPS, tol)
    damping = None
    curvature = None

    while trials < max_iter:
        # Reuse the current eigendecomposition, even when tightening the loss radius.
        if curvature is None:
            values, vectors, derivative = model_inputs
            slopes, weights, error = _loss_model(values[:, k], y, loss, derivative, radius)
            gradient, curvature = _quadratic(
                X, k, values, vectors, slopes, weights, feature_products
            )

            # Relax curvature along the last step only while it still points downhill.
            if last_step @ (gradient + pen.adjoint(dual)) < 0:
                projected = curvature @ last_step
                scale = max(_MACHINE_EPS, last_step @ projected)
                curvature -= _RANK_ONE_RELAXATION * np.outer(projected, projected) / scale

        # Initialize damping once and keep it above the roundoff scale.
        if damping is None:
            damping = weights.mean() / (_INITIAL_DAMPING_DIVISOR * pen.shape[1])
        damping = max(damping, _MIN_DAMPING, _TRACE_DAMPING_FLOOR * curvature.trace())

        # Compare the predicted decrease with the best possible model decrease.
        # The tolerance is absolute below a unit objective and relative above it.
        goal = tol * max(1.0, objective)
        trial, predicted, bound, dual = _step(x, gradient, curvature, damping, pen, dual, goal)
        gap = bound - predicted
        if not np.isfinite(bound + predicted) or damping > _MAX_DAMPING:
            break

        # Tighten the absolute-loss slopes if their error could mask a useful step.
        required_gain = _MIN_GAIN_FRACTION * bound
        if error > max(goal, required_gain) and radius > min_radius:
            radius = max(min_radius, radius * _RADIUS_SHRINK)
            curvature = None
            continue

        # Convergence requires both the decrease bound and slope error to be small.
        if bound <= goal:
            converged = error <= goal
            break

        # Retry an inaccurate inner solve with more damping before scoring a trial.
        if predicted < required_gain:
            damping *= _DAMPING_INCREASE
            continue

        # Only scoring a trial against the exact objective consumes the budget.
        trial_objective, trial_loss, trial_inputs = evaluate(trial)
        trials += 1
        actual = objective - trial_objective
        ratio = actual / predicted

        # Accept sufficient progress. A rejection leaves the current model intact.
        if actual > 0 and ratio >= _ACCEPT_RATIO:
            last_step = trial - x
            x, objective, model_inputs = trial, trial_objective, trial_inputs
            history.append((trials, trial_loss, objective))
            radius = max(min_radius, _RADIUS_PER_UNIT_DECREASE * actual)
            curvature = None
            bound = gap = None

        # Reduce damping on good agreement and increase it on poor agreement.
        if ratio > _GOOD_RATIO:
            damping *= _DAMPING_DECREASE
        elif ratio < _POOR_RATIO:
            damping *= _DAMPING_INCREASE

    # The bound and gap are available only for a model built at the returned point.
    return OptimizeResult(
        x=x,
        fun=float(objective),
        history=history,
        nit=trials,
        success=bool(converged),
        model_decrease_bound=bound,
        model_gap=gap,
    )
