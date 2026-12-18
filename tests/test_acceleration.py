"""Regression checks for packed curvature, rank-one relaxation and absolute-loss schedule."""

import numpy as np
import pytest

from spectral_neuron import SpectralGaussNewtonFitter
from spectral_neuron import _solver as solver
from spectral_neuron._loss import linearize, loss_model
from spectral_neuron._penalty import SpectralPenalty


def explicit(X, k, values, vectors, slopes, weights):
    """Reference using full matrices and explicitly expanded feature Jacobians."""
    n, d = values.shape
    i, j = np.tril_indices(d)
    fac = np.where(i == j, 1.0, np.sqrt(2.0))

    def pack(M):
        return fac * M[i, j]

    m = X.shape[1] * len(i)
    g = np.zeros(m)
    rows = []
    for r in range(n):
        v = vectors[r, :, k]
        P = np.outer(v, v)
        J = np.kron(X[r], pack(P))
        g += slopes[r] * J
        rows.append(np.sqrt(weights[r] / n) * J)
        h = k - int(np.sign(slopes[r]))
        if 0 <= h < d and h != k:
            u = vectors[r, :, h]
            gap = max(abs(values[r, k] - values[r, h]), np.sqrt(np.finfo(float).eps))
            c = np.sqrt(abs(slopes[r]) / (4 * gap))
            rows.append(c * np.kron(X[r], pack(np.outer(u, u) - P)))
            rows.append(c * np.kron(X[r], pack(np.outer(u, v) + np.outer(v, u))))
    R = np.asarray(rows)
    return g, R.T @ R


@pytest.mark.parametrize("d,k", [(1, 0), (2, 1), (4, 0), (4, 1), (4, 3), (11, 5)])
@pytest.mark.parametrize("ties", [False, True])
def test_packed_curvature_matches_explicit_jacobians(d, k, ties):
    rng = np.random.default_rng(7)
    # For d=11 the table spans multiple accumulation blocks.
    n = 151
    X = rng.normal(size=(n, 8))[:, ::2]
    X[:, 0] = 1
    M = rng.standard_normal((n, d, d))
    values, vectors = np.linalg.eigh(M + M.transpose(0, 2, 1))
    if ties:
        values[::4] = 0.0
    slopes = rng.standard_normal(n) / n
    slopes[::5] = 0.0
    weights = rng.exponential(size=n)
    args = X, k, values, vectors, slopes, weights
    spec = values, vectors, (np.array([], dtype=int), None)
    features = solver._features(X, d * (d + 1) // 2)
    J, B = solver._quadratic(k, spec, slopes, weights, features, 0.0)
    g = (X.T @ (slopes[:, None] * J)).ravel()
    ref_g, ref_B = explicit(*args)
    np.testing.assert_allclose(g, ref_g, rtol=1e-11, atol=1e-14)
    np.testing.assert_allclose(B, ref_B, rtol=1e-11, atol=1e-14 * np.linalg.norm(ref_B))
    np.testing.assert_array_equal(B, B.T)


@pytest.mark.parametrize("alpha", [0, 0.025])
def test_directional_correction_in_solver(monkeypatch, alpha):
    rng = np.random.default_rng(30)
    X = np.c_[np.ones(145), rng.normal(size=(145, 3))]
    y = np.sin(X[:, 1]) + X[:, 2] * X[:, 3]
    pen = SpectralPenalty(3, 3, alpha)
    start = rng.normal(size=np.prod(pen.shape))
    make_model, step = solver._quadratic, solver._step
    prior_point, original, corrected = None, None, []

    def capture(*args):
        nonlocal original
        J, B = make_model(*args)
        original = B.copy()
        return J, B

    def inspect(x, g, B, mu, pen, u, goal, penalty):
        nonlocal prior_point, original
        if original is not None:
            h = x - prior_point if prior_point is not None else np.zeros_like(x)
            v = original @ h
            if h @ (g + pen.adjoint(u)) < 0 and h @ v > np.finfo(float).eps:
                corrected.append(True)
                np.testing.assert_allclose(B @ h, v / 3, atol=1e-11)
                assert np.linalg.eigvalsh(B - original / 3).min() >= -1e-11
                assert np.linalg.eigvalsh(original - B).min() >= -1e-11
                assert np.linalg.matrix_rank(original - B, tol=1e-11) <= 1
            else:
                np.testing.assert_allclose(B, original, atol=1e-11)
            prior_point, original = x.copy(), None
        return step(x, g, B, mu, pen, u, goal, penalty)

    monkeypatch.setattr(solver, "_quadratic", capture)
    monkeypatch.setattr(solver, "_step", inspect)
    result = solver.minimize(X, y, 1, "squared_error", pen, start, 35, 1e-8)
    assert corrected and result.nit <= 35
    assert np.all(np.diff([f for _, _, f in result.history]) < 0)


@pytest.mark.parametrize("delta", [solver._EPS, 1e-4, 0.25])
def test_absolute_supporting_line_error(delta):
    r = delta * np.array([-3.0, -1.0, -0.5, 0.0, 0.5, 1.0, 3.0])
    _, interval, curvature = loss_model(r, np.zeros_like(r), "absolute_error")
    a, w = linearize(r, interval, curvature, delta)
    assert interval == (-1 / len(r), 1 / len(r))
    error = (np.sign(r) / len(r) - a) @ r
    slope = a * len(r)
    assert np.max(abs(slope)) <= 1.0
    assert np.all((w > 0) & (w <= 1 / delta))
    np.testing.assert_allclose(np.mean(abs(r) - slope * r), error)
    assert 0 <= error <= delta / 4
    for t in (-1e5, -delta, 0, delta, 1e5):
        assert np.mean(abs(r + t)) >= np.mean(abs(r)) + t * a.sum() - error - 1e-14


@pytest.mark.filterwarnings("ignore::sklearn.exceptions.ConvergenceWarning")
@pytest.mark.parametrize("grouped", [False, True])
@pytest.mark.parametrize("weight", [0, 3, 9, 14, 20, 25, 27])
def test_scalar_absolute_loss_at_interpolation(grouped, weight):
    # In these ranges the exact fit minimizes the penalized absolute error.
    if grouped:
        levels = np.repeat(np.arange(3), 16)
        X = np.column_stack((np.eye(3)[levels], np.eye(2)[np.arange(48) % 2]))
        y = 100 + 20 * (levels - 1)
        groups = [[2, 3, 1], [5, 4]]
        alpha = np.linspace(0.01, 0.30, 28)[weight]
    else:
        z = np.repeat([[-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]], 4, axis=0)
        X = [12, -30] + z * [7, 2]
        y = 100 + 20 * z[:, 0]
        groups = None
        alpha = np.linspace(0.01, 0.92, 28)[weight]
    fit = SpectralGaussNewtonFitter(dim=1, loss="absolute_error", alpha=alpha, onehot_groups=groups)
    model = fit.fit(X, y)
    np.testing.assert_allclose(model(X), y, atol=2e-6, rtol=0)
    np.testing.assert_array_equal(model.coefficients[-1], 0.0)
    assert fit.n_iter_ == 0 and fit.affine_iterations_ <= 250


@pytest.mark.parametrize("y", [[0, 1, 1, 2, 3], [1, 1, 2], [0, 0, 0, 0, 1]])
def test_strict_absolute_stop_at_a_nonunique_active_residual(y):
    # Repeated medians require a fractional subgradient at a zero residual.
    # The radius must shrink enough for the supporting-line error to meet tolerance.
    y = np.asarray(y, dtype=float)
    X = np.column_stack((np.ones_like(y), np.zeros_like(y)))
    pen = SpectralPenalty(1, 1)
    start = np.array([0.3, 0.0])
    fit = solver.minimize(X, y, 0, "absolute_error", pen, start, 250, 1e-15)
    assert fit.success and fit.model_decrease_bound <= 1e-15
    np.testing.assert_allclose(fit.x, [np.median(y), 0.0], atol=5e-14, rtol=0)


def test_no_quadratic_cache_for_a_score_only_run(monkeypatch):
    def fail_if_called(*args):
        pytest.fail("A score-only run should not assemble feature products")

    monkeypatch.setattr(solver, "_features", fail_if_called)
    pen = SpectralPenalty(5, 3)
    x = np.zeros(np.prod(pen.shape))
    fit = solver.minimize(np.ones((7, 6)), np.ones(7), 1, "squared_error", pen, x, 0, 1e-6)
    assert fit.fun == 1.0 and fit.nit == 0


@pytest.mark.parametrize("bias", [0.001, 1.0])
def test_retries_reuse_model_and_only_exact_scores_count(monkeypatch, bias):
    # An inaccurate solve and an uphill trial precede a small or large improvement.
    attempts = iter([
        (1.0, 0.4, 1.0),
        (-1.0, 0.5, 1.0),
        (bias, 0.5, 1.0),
        (bias, 0.0, 0.0),
    ])
    models, damping = [], []

    def propose(x, g, B, mu, pen, dual, goal, penalty):
        models.append(B)
        damping.append(mu)
        intercept, gain, bound = next(attempts)
        trial = np.array([intercept, 0.0])
        return trial, pen(trial), trial - x, gain, bound, dual

    monkeypatch.setattr(solver, "_step", propose)
    X = np.array([[1.0, 0.0]])
    pen = SpectralPenalty(1, 1)
    fit = solver.minimize(X, np.ones(1), 0, "squared_error", pen, np.zeros(2), 3, 1e-6)

    assert models[0] is models[1] is models[2]
    assert models[3] is not models[2]
    assert damping[0] < damping[1] < damping[2]
    # The affine prediction has zero spectral remainder and cap two.
    assert damping[2] == 2.0
    assert damping[3] == pytest.approx(damping[2] / 3 if bias == 1.0 else 2.0)
    assert fit.success and fit.nit == 2
    assert [i for i, _, _ in fit.history] == [0, 2]
    assert fit.fun == pytest.approx((1.0 - bias) ** 2)


def test_absolute_slope_error_prevents_stopping_at_a_false_median():
    # At the origin the smoothed slopes (-1, 1/2, 1/2) cancel, but the
    # exact objective decreases toward the median. Include the slope error.
    X = np.column_stack((np.ones(3), np.zeros(3)))
    y = np.array([2.0, -0.5, -0.5])
    fit = solver.minimize(X, y, 0, "absolute_error", SpectralPenalty(1, 1), np.zeros(2), 100, 1e-10)
    assert fit.success
    np.testing.assert_allclose(fit.x, [np.median(y), 0.0], atol=1e-9, rtol=0)


def test_slope_error_at_machine_precision_cannot_claim_exact_convergence():
    # The same cancellation at the radius floor leaves a nonzero slope error.
    X = np.column_stack((np.ones(3), np.zeros(3)))
    y = np.finfo(float).eps * np.array([2.0, -0.5, -0.5])
    fit = solver.minimize(X, y, 0, "absolute_error", SpectralPenalty(1, 1), np.zeros(2), 1, 0.0)
    # The bound now includes the support error even at machine precision.
    np.testing.assert_allclose(fit.model_decrease_bound, np.finfo(float).eps / 6, atol=0)
    assert not fit.success and fit.nit == 1


@pytest.mark.filterwarnings("ignore::sklearn.exceptions.ConvergenceWarning")
def test_near_null_step_preserves_positive_definiteness():
    # This underdetermined fit interpolates to roundoff. A step nearly in the
    # kernel of the weighted design must preserve positive definiteness.
    X = np.array([
        [0, 0, -2, -2, 0, 0, 0, 0, -1],
        [1, 1, 0, -1, -1, 1, 0, 1, 0],
        [0, 1, 0, -2, 1, 2, -1, -1, -2],
        [0, -1, -1, 0, -1, 0, 1, 0, 2],
    ])
    y = np.array([0, 1 + np.sin(1), 1, -1])
    fit = SpectralGaussNewtonFitter(
        loss="absolute_error", alpha=1e-7, tol=0.0, n_init=1, max_iter=21, random_state=4
    )
    model = fit.fit(X, y)
    np.testing.assert_allclose(model(X), y, atol=1e-6, rtol=0)


def test_absolute_fit_can_leave_an_exactly_zero_residual():
    # A radius fixed at tolerance gives the one exact residual so much weight
    # that the model can report convergence at zero. The unique median is one.
    y = np.array([0.0] + [-5 / 3] * 3 + [1.0] * 5)
    X = np.column_stack((np.ones_like(y), np.zeros_like(y)))
    fit = solver.minimize(X, y, 0, "absolute_error", SpectralPenalty(1, 1), np.zeros(2), 100, 1e-12)
    assert fit.success
    np.testing.assert_allclose(fit.x, [1.0, 0.0], atol=1e-8, rtol=0)


def test_projection_preserves_a_small_budget_on_a_large_matrix():
    # The input is a large multiple of a rank-one projector. Its projection
    # onto the unit nuclear-norm ball is the projector itself.
    pen = SpectralPenalty(1, 2, alpha=1.0)
    projector = np.array([[9.0, 12.0 * np.sqrt(2.0), 16.0]]) / 25
    projected, _ = pen.project(1e10 * projector)
    np.testing.assert_allclose(projected, projector, atol=1e-13, rtol=0)


def test_factorization_retry_reuses_the_metric_and_does_not_count_a_trial(monkeypatch):
    X = np.c_[np.ones(5), np.arange(-2., 3.)]
    pen = SpectralPenalty(1, 1)
    factor = solver.dpotrf
    attempts = []

    def lose_definiteness_once(H, **kwargs):
        attempts.append(H.copy())
        if len(attempts) == 1:
            return H, 1  # The first leading minor is numerically nonpositive.
        return factor(H, **kwargs)

    monkeypatch.setattr(solver, "dpotrf", lose_definiteness_once)
    fit = solver.minimize(X, X[:, 1], 0, "squared_error", pen, np.zeros(2), 1, 1e-8)
    assert len(attempts) == 2 and fit.nit == 1 and len(fit.history) == 2
    gram = 2 * X.T @ X / len(X)
    np.testing.assert_allclose(attempts[1] - gram, (attempts[0] - gram) / solver._RETENTION)


@pytest.mark.filterwarnings("ignore::sklearn.exceptions.ConvergenceWarning")
def test_rank_deficient_gram_with_large_absolute_loss_weights():
    # Accumulating nearly identical rows can put the smallest eigenvalue
    # a few ulps below zero, even after the ordinary damping floor.
    X = np.zeros((122, 9))
    fitter = SpectralGaussNewtonFitter(
        dim=5, eig_idx=0, loss="absolute_error", alpha=10.0, smoothing=0.1,
        n_init=1, max_iter=21, tol=0.0, random_state=121,
    )
    model = fitter.fit(X, np.zeros(len(X)))
    assert fitter.objective_ == 0.0
    np.testing.assert_allclose(model(X), np.zeros(len(X)), atol=1e-15)


def test_failed_factorization_at_cap_reports_a_numerical_stop(monkeypatch):
    # Even if a corrupt Gram matrix cannot be factored at the cap, no
    # stale certificate or unscored proposal should be reported.
    attempts = []

    def fail(H, **kwargs):
        attempts.append(H[0, 0])
        return H, 1

    monkeypatch.setattr(solver, "dpotrf", fail)
    X = np.array([[1.0, 0.0]])
    fit = solver.minimize(X, np.ones(1), 0, "squared_error", SpectralPenalty(1, 1),
                          np.zeros(2), 5, 1e-6)
    assert np.all(np.diff(attempts) > 0)
    assert attempts[-1] == 4.0  # Curvature two plus its safe damping.
    assert not fit.success and fit.nit == 0 and fit.fun == 1.0
    assert fit.model_decrease_bound is None and fit.model_gap is None
