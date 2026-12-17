"""Regression checks for packed curvature, rank-one relaxation and absolute-loss schedule."""

import numpy as np
import pytest

from spectral_neuron import SpectralGaussNewtonFitter
from spectral_neuron import _solver as solver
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
    g, B = solver._quadratic(*args, solver._products(X))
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
        g, B = make_model(*args)
        original = B.copy()
        return g, B

    def inspect(x, g, B, mu, pen, u, goal):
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
        return step(x, g, B, mu, pen, u, goal)

    monkeypatch.setattr(solver, "_quadratic", capture)
    monkeypatch.setattr(solver, "_step", inspect)
    result = solver.minimize(X, y, 1, "squared_error", pen, start, 35, 1e-8)
    assert corrected and result.nit <= 35
    assert np.all(np.diff([f for _, _, f in result.history]) < 0)


@pytest.mark.parametrize("delta", [solver._EPS, 1e-4, 0.25])
def test_absolute_supporting_line_error(delta):
    r = delta * np.array([-3.0, -1.0, -0.5, 0.0, 0.5, 1.0, 3.0])
    a, w, error = solver._loss_model(r, np.zeros_like(r), "absolute_error", None, delta)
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

    monkeypatch.setattr(solver, "_products", fail_if_called)
    pen = SpectralPenalty(5, 3)
    x = np.zeros(np.prod(pen.shape))
    fit = solver.minimize(np.ones((7, 6)), np.ones(7), 1, "squared_error", pen, x, 0, 1e-6)
    assert fit.fun == 1.0 and fit.nit == 0
