"""Independent checks for the spectral model and the projected penalty step."""

import warnings

import numpy as np
import pytest
from sklearn.exceptions import ConvergenceWarning

from spectral_neuron import SpectralNeuron
from spectral_neuron._penalty import SpectralPenalty
from spectral_neuron._solver import _features, _quadratic, _step, minimize
from spectral_neuron.model import _symmetric_matrices


def pack(matrices):
    i, j = np.tril_indices(matrices.shape[-1])
    return matrices[..., i, j] * np.where(i == j, 1.0, np.sqrt(2.0))


@pytest.mark.parametrize("dim,k", [(1, 0), (2, 0), (2, 1), (4, 1), (5, 4)])
def test_pair_curvature_directly_in_the_eigenbasis(dim, k):
    rng = np.random.default_rng(61)
    n, p = 17, 6
    X = rng.normal(size=(n, p))
    A = rng.normal(size=(p, dim, dim))
    S = rng.normal(size=A.shape)
    A, S = A + A.transpose(0, 2, 1), S + S.transpose(0, 2, 1)
    values, vectors = np.linalg.eigh(np.einsum("ij,jab->iab", X, A))
    slope = rng.normal(size=n)
    slope[::4] = 0
    weight = rng.uniform(size=n)
    spec = values, vectors, (np.array([], dtype=int), None)
    features = _features(X, dim * (dim + 1) // 2)
    J, B = _quadratic(k, spec, slope / n, weight, features, 0.0)
    g = (X.T @ (slope[:, None] * J / n)).ravel()
    linear = quadratic = 0.0
    for x, y, V, a, w in zip(X, values, vectors, slope, weight):
        M = V.T @ (x @ S.reshape(p, -1)).reshape(dim, dim) @ V
        linear += a * M[k, k]
        quadratic += 0.5 * w * M[k, k] ** 2
        h = k - int(np.sign(a))
        if a and 0 <= h < dim:
            b = abs(y[k] - y[h])
            quadratic += abs(a) * ((M[k, k] - M[h, h]) ** 2 + 4 * M[h, k] ** 2) / (8 * b)
    s = pack(S).ravel()
    assert s @ g == pytest.approx(linear / n, abs=1e-11)
    assert s @ B @ s / 2 == pytest.approx(quadratic / n, abs=1e-11)
    assert np.linalg.eigvalsh(B).min() > -1e-10


def maximizing_dual(penalty, optimum):
    """Use just the extremal eigenvector of the largest edge in each block."""
    dual = np.zeros_like(penalty.apply(optimum))
    if penalty.alpha:
        scores, vectors = np.linalg.eigh(_symmetric_matrices(penalty.apply(optimum), penalty.dim))
        for sl in penalty.blocks:
            local, k = np.unravel_index(np.argmax(abs(scores[sl])), scores[sl].shape)
            j = sl.start + local
            v = vectors[j, :, k]
            dual[j] = penalty.alpha * np.sign(scores[j, k]) * pack(np.outer(v, v))
    return dual


@pytest.mark.parametrize("alpha", [0.0, 0.08])
@pytest.mark.parametrize("dim", [1, 2, 4])
@pytest.mark.parametrize("groups", [None, [[4, 2, 1], [3, 5]]])
def test_dual_bound_brackets_known_optimum(alpha, dim, groups):
    # Construct a model whose unique optimum is known by first-order optimality.
    pen = SpectralPenalty(6, dim, alpha, groups)
    n = int(np.prod(pen.shape))
    rng = np.random.default_rng(119)
    x, optimum = rng.normal(size=(2, n))
    J = rng.normal(size=(2 * n, n)) / np.sqrt(n)
    B = J.T @ J
    mu = 0.3
    rho = (mu + alpha) / np.sqrt(max(1, pen.norm_squared))
    D = np.kron(pen._operator, np.eye(pen.shape[1]))
    H = B + mu * np.eye(n) + rho * D.T @ D
    dual = maximizing_dual(pen, optimum)
    assert np.sum(dual * pen.apply(optimum)) == pytest.approx(pen(optimum))
    g = -H @ (optimum - x) - pen.adjoint(dual)

    def decrease(t):
        d = t - x
        return pen(x) - pen(t) - g @ d - d @ H @ d / 2

    t, cost, _, gain, bound, u = _step(x, g, B, mu, pen, np.zeros_like(dual), 1e-12, pen(x))
    assert cost == pen(t)
    np.testing.assert_allclose(u, pen.project(u)[0], atol=2e-13)
    assert gain == pytest.approx(decrease(t))
    assert 0 < gain <= decrease(optimum) + 1e-9
    assert decrease(optimum) <= bound + 1e-9
    # At the optimal dual, the raw solve, projection and recovery all agree.
    t, cost, _, gain, bound, _ = _step(x, g, B, mu, pen, dual, 1e-12, pen(x))
    assert cost == pen(t)
    np.testing.assert_allclose(t, optimum, atol=1e-10)
    assert bound == pytest.approx(gain, abs=1e-10)


@pytest.mark.parametrize("loss", ["squared_error", "absolute_error", "log_loss"])
@pytest.mark.parametrize("dim,k", [(1, 0), (3, 0), (4, 2), (5, 4)])
@pytest.mark.parametrize("alpha", [0.0, 0.035])
def test_rescore_original_units_and_anchor(loss, dim, k, alpha):
    rng = np.random.default_rng(91)
    X = rng.normal(size=(77, 6)) * [1.0, 8.0, 0.2, 19.0, 0.7, 1.0] + 45.0
    X[:, 1:4] = np.eye(3)[rng.integers(3, size=len(X))]
    y = 42 + 9 * (np.sin(X[:, 0]) + X[:, 1] - 2 * X[:, 2]) + rng.normal(size=len(X))
    if loss == "log_loss":
        y = (y > y.mean()).astype(float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        est = SpectralNeuron(
            dim=dim,
            eig_idx=k,
            loss=loss,
            onehot_groups=[[3, 4, 2]],
            alpha=alpha,
            max_iter=19,
            n_init=3,
            random_state=8,
        ).fit(X, y)
    raw = est.transform(X)[:, 0]
    sy = 1 if loss == "log_loss" else y.std()
    if loss == "log_loss":
        error = np.logaddexp(0, (1 - 2 * y) * raw).mean()
    elif loss == "absolute_error":
        error = np.mean(abs(y - raw)) / sy
    else:
        error = np.mean(((y - raw) / sy) ** 2)
    A = est.model_.matrices
    np.testing.assert_array_equal(A[3], 0)
    regularizer = max(np.linalg.norm(A[i] - A[j], 2) for i in (2, 3, 4) for j in (2, 3, 4))
    regularizer += sum(np.linalg.norm(A[i], 2) * X[:, i - 1].std() for i in (1, 5, 6))
    assert est.objective_ == pytest.approx(error + alpha * regularizer / sy, abs=1e-10)
    assert np.all(np.diff([est.initial_objective_, *est.objective_curve_]) < 0)
    assert est.n_iter_ <= 19
    assert est.n_evaluations_ == est.n_iter_ + (3 if dim > 1 else 0)


@pytest.mark.parametrize("loss", ["squared_error", "absolute_error", "log_loss"])
def test_repeated_spectra_and_zero_residuals_have_finite_steps(loss):
    x = np.linspace(-1, 1, 55)
    X = np.column_stack((np.ones_like(x), x, x * x))
    y = (x > 0).astype(float) if loss == "log_loss" else x
    pen = SpectralPenalty(2, 3, 0.01)
    result = minimize(X, y, 1, loss, pen, np.zeros(np.prod(pen.shape)), 9, 0.0)
    assert np.isfinite(result.x).all()
    assert result.fun <= result.history[0][-1]
    assert result.nit <= 9


@pytest.mark.parametrize("loss", ["squared_error", "absolute_error", "log_loss"])
def test_local_slopes_support_each_exact_loss_up_to_reported_error(loss):
    from spectral_neuron._loss import linearize, loss_model

    rng = np.random.default_rng(2026)
    z = rng.normal(size=74)
    y = np.arange(len(z)) % 2 if loss == "log_loss" else z + rng.normal(scale=0.08, size=z.shape)
    z[1::5] = y[1::5]
    f, interval, curvature = loss_model(z, y, loss)
    lo, hi = interval
    radius = 0.13
    a, w = linearize(z - y, interval, curvature, radius)
    assert np.all((lo <= a) & (a <= hi))
    slack = np.maximum((lo - a) * (z - y), (hi - a) * (z - y)).sum()
    assert np.all(w >= 0)
    assert 0 <= slack <= radius / 4 + 1e-15
    if loss == "absolute_error":
        assert np.all(abs(a) <= 1 / len(z))
        assert f - a @ (z - y) == pytest.approx(slack, abs=1e-14)
    else:
        assert slack == 0
    for t in [y, z, *rng.normal(size=(10, len(y)))]:
        assert loss_model(t, y, loss)[0] >= f + a @ (t - z) - slack - 1e-13
