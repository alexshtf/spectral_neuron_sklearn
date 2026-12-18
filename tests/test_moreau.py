"""Independent checks of the smoothed predictor, model bound and estimator."""

import pickle

import numpy as np
import pytest
from sklearn.base import clone

from spectral_neuron import SpectralModel, SpectralNeuron
from spectral_neuron._loss import linearize, loss_model
from spectral_neuron._moreau import _moreau
from spectral_neuron._penalty import SpectralPenalty
from spectral_neuron._solver import _features, _quadratic, minimize
from spectral_neuron.model import _symmetric_matrices


def reference(values, k, width):
    """Independently solve each trace equation by bisection on the full spectrum."""
    n, d = values.shape
    if not width:
        return values[:, k], np.eye(d)[np.full(n, k)]

    def ky_fan(rank):
        lo, hi = values.min(1) - width, values.max(1)
        for _ in range(70):
            mid = (lo + hi) / 2
            p = np.clip((values - mid[:, None]) / width, 0, 1)
            too_many = p.sum(1) > rank
            lo, hi = np.where(too_many, mid, lo), np.where(too_many, hi, mid)
        return (p * values).sum(1) + width / 2 * (rank - (p**2).sum(1)), p

    f0, p0 = ky_fan(d - k - 1)
    f1, p1 = ky_fan(d - k)
    return f1 - f0, p1 - p0


@pytest.mark.parametrize("dim", [1, 2, 3, 4, 9, 16])
@pytest.mark.parametrize("width", [0.0, 0.01, 0.4, 5.0])
def test_all_ranks_match_two_independent_envelopes(dim, width):
    rng = np.random.default_rng(27)
    values = np.sort(rng.normal(size=(64, dim)), axis=1)
    values[0] = 0
    values[1] = 0.4 * np.arange(dim)
    values[2] = np.linspace(-40, 40, dim)
    values[3:15] = values[3:15].round(0)
    for k in range(dim):
        z, (rows, mix), _ = _moreau(values, k, width)
        weights = np.eye(dim)[np.full(len(z), k)]
        if rows.size:
            weights[rows] = mix
        expected, gradient = reference(values, k, width)
        np.testing.assert_allclose(z, expected, atol=3e-11, rtol=1e-12)
        np.testing.assert_allclose(weights, gradient, atol=4e-12)
        assert weights.min() >= -1e-14
        np.testing.assert_allclose(weights.sum(1), 1.0, atol=3e-14)
        if width:
            np.testing.assert_allclose(weights[0], 1 / dim, atol=3e-15)
            assert z[0] == pytest.approx(width * (2 * k + 1 - dim) / (2 * dim))


@pytest.mark.parametrize("k", [0, 1, 3])
def test_exact_directional_derivative_at_multiplicities(k):
    rng = np.random.default_rng(118)
    n, d = 45, 4
    Q = np.linalg.qr(rng.normal(size=(n, d, d)))[0]
    values = np.sort(rng.normal(size=(n, d)).round(0), axis=1)
    values[:3] = 0
    A = (Q * values[:, None, :]) @ Q.swapaxes(1, 2)
    T = rng.normal(size=A.shape)
    S = T + T.swapaxes(1, 2)
    width = 1.4
    _, blend, _ = _moreau(values, k, width)
    J, B = _quadratic(
        k, (values, Q, blend), np.ones(n) / n, np.ones(n), _features(np.ones((n, 1)), 10), width
    )
    i, j = np.tril_indices(d)
    packed = S[:, i, j] * np.where(i == j, 1, np.sqrt(2))

    def f(step):
        return reference(np.linalg.eigvalsh(A + step * S), k, width)[0]

    h = 3e-6
    np.testing.assert_allclose((f(h) - f(-h)) / (2 * h), (J * packed).sum(1), atol=2e-8)
    assert np.linalg.eigvalsh(B - J.T @ J / n).min() >= -1e-12


@pytest.mark.parametrize("loss", ["squared_error", "absolute_error", "log_loss"])
@pytest.mark.parametrize("width", [0.0, 0.5, 4.0])
def test_global_remainder_and_damping_bound(loss, width):
    rng = np.random.default_rng(1980)
    n, p, d, k = 24, 5, 4, 1
    X = np.c_[np.ones(n), rng.normal(size=(n, p - 1))]
    X[0, 1:] = 0
    pen = SpectralPenalty(p, d, 0.07, [[2, 4, 1]])
    # One anchor is omitted, leaving p free columns including the bias.
    C = rng.normal(size=pen.shape)
    if width:
        C[0] = 0
    values, V = np.linalg.eigh(_symmetric_matrices(X @ C, d))
    z, blend, margin = _moreau(values, k, width)
    assert margin == max(width, np.diff(values[:, k - 1:k + 2], axis=1).min())
    y = rng.uniform(size=n)
    y = y.round() if loss == "log_loss" else y
    if loss == "absolute_error":
        y[::2] = z[::2]
    f, interval, curvature = loss_model(z, y, loss)
    a, w = linearize(z - y, interval, curvature, 1.0)
    J, _ = _quadratic(k, (values, V, blend), a, w, _features(X, C.shape[1]), width)
    cap = np.sum(X**2) / n * (2 + max(1.0, 2 * np.sqrt(n * (f + pen(C)))) / margin)
    for scale in np.geomspace(1e-5, 10, 35):
        T = scale * rng.normal(size=pen.shape)
        S = _symmetric_matrices(X @ T, d)
        change = (J * (X @ T)).sum(axis=1)
        trial = _moreau(np.linalg.eigvalsh(_symmetric_matrices(X @ (C + T), d)), k, width)[0]
        centered = S - np.trace(S, axis1=1, axis2=2)[:, None, None] * np.eye(d) / d
        radius = (centered**2).sum((1, 2)) / (2 * margin)
        assert np.all(abs(trial - z - change) <= radius + 2e-13)
        model = a @ change
        if loss == "absolute_error":
            model = np.mean(abs(z - y + change) - abs(z - y))
        upper = model + pen(C + T) - pen(C) + cap / 2 * np.sum(T**2)
        true = loss_model(trial, y, loss)[0] + pen(C + T) - f - pen(C)
        assert true <= upper + 5e-13


@pytest.mark.parametrize("k", [0, 1, 2, 3])
def test_affine_intercept_cancels_rank_shift(k):
    X = np.linspace(-4.0, 9.0, 51)[:, None]
    y = 14.0 - 2.5 * X[:, 0]
    settings = {"max_iter": 0, "tol": 1e-15, "random_state": 8}
    model = SpectralNeuron(dim=4, eig_idx=k, smoothing=0.85, **settings).fit(X, y)
    scalar = SpectralNeuron(dim=1, **settings).fit(X, y)
    np.testing.assert_allclose(model.predict(X), scalar.predict(X), atol=1e-12, rtol=0)
    assert model.used_affine_
    assert model.model_.smoothing == pytest.approx(0.85 * y.std())
    np.testing.assert_allclose(model.predict(X), y, rtol=0.0, atol=2e-6)
    assert model.objective_ == pytest.approx(
        np.mean(((model.predict(X) - y) / y.std()) ** 2), abs=1e-14
    )


@pytest.mark.filterwarnings("ignore::sklearn.exceptions.ConvergenceWarning")
@pytest.mark.parametrize("loss", ["squared_error", "absolute_error", "log_loss"])
@pytest.mark.parametrize("groups", [None, [[4, 2, 3]]])
@pytest.mark.parametrize("alpha", [0.0, 0.015])
def test_smoothed_fit_rescores_in_original_units(loss, groups, alpha):
    rng = np.random.default_rng(935)
    X = rng.normal(size=(90, 5)) * [4, 1, 1, 1, 0.5] + 3
    X[:, 1:4] = np.eye(3)[rng.integers(3, size=len(X))]
    y = 20 * (np.sin(X[:, 0]) + 0.5 * X[:, 1] + X[:, 3]) + 15
    if loss == "log_loss":
        y = (y > np.median(y)).astype(float)
    learner = SpectralNeuron(
        dim=4,
        eig_idx=1,
        smoothing=0.7,
        loss=loss,
        alpha=alpha,
        onehot_groups=groups,
        max_iter=30,
        random_state=854,
        n_init=2,
    )
    est = clone(learner).fit(X, y)
    model = pickle.loads(pickle.dumps(est.model_))
    mats = model.matrices
    path = mats[0] + np.einsum("ni,ijk->njk", X, mats[1:])
    sy = 1.0 if loss == "log_loss" else y.std()
    z, _ = reference(np.linalg.eigvalsh(path), 1, 0.7 * sy)
    np.testing.assert_allclose(model(X), z, atol=2e-11)
    np.testing.assert_allclose(est.transform(X)[:, 0], z, atol=2e-11)
    assert np.isscalar(model(X[0])) and model(X[:0]).shape == (0,)
    assert model(X.reshape(2, 45, -1)).shape == (2, 45)
    assert not model.coefficients.flags.writeable
    assert np.all(np.diff([est.initial_objective_, *est.objective_curve_]) < 0)
    norms = np.linalg.norm(mats[1:], 2, axis=(1, 2))
    weighted = norms * X.std(0)
    if groups:
        np.testing.assert_array_equal(mats[4], 0)
        diameter = max(np.linalg.norm(mats[i] - mats[j], 2) for i in groups[0] for j in groups[0])
        penalty = weighted[0] + weighted[-1] + diameter
    else:
        penalty = weighted.sum()
    score = loss_model(z / sy, y / sy, loss)[0] + alpha * penalty / sy
    assert est.objective_ == pytest.approx(score, rel=1e-10, abs=2e-12)


@pytest.mark.parametrize("width", [-1.0, np.inf, np.nan])
def test_invalid_width(width):
    with pytest.raises(ValueError):
        SpectralModel(np.ones((2, 3)), dim=2, eig_idx=0, smoothing=width)
    with pytest.raises(ValueError):
        SpectralNeuron(smoothing=width).fit([[1.0], [2.0]], [0.0, 1.0])


def test_repeated_spectra_do_not_depend_on_a_chosen_derivative():
    X = np.c_[np.ones(15), np.linspace(-1, 1, 15)]
    pen = SpectralPenalty(1, 3)
    result = minimize(X, X[:, 1], 1, "squared_error", pen, np.zeros(12), 40, 1e-9, 0.1)
    assert result.success and result.fun < 1e-9
    # The first-order model at a triple tie predicts through the trace.
    np.testing.assert_allclose(result.x.reshape(2, -1)[1], [1, 0, 1, 0, 0, 1], atol=2e-4)


@pytest.mark.parametrize("groups,alpha", [(None, 0.0), (None, 0.01), ([[1, 2, 3]], 0.01)])
def test_loss_dual_correction_at_cap_escapes_false_median(groups, alpha, monkeypatch):
    from spectral_neuron import _solver as solver

    # The initial slopes cancel at a nonoptimal point. With a small target
    # scale, damping starts at the analytic cap.
    pen = SpectralPenalty(3, 3, alpha, groups)
    X = np.zeros((3, pen.shape[0]))
    X[:, 0] = 1
    y = 1e-5 * np.array([2.0, -0.5, -0.5])
    x = np.zeros(np.prod(pen.shape))
    attempts = []
    propose = solver._step

    def observe(point, g, B, mu, *args):
        out = propose(point, g, B, mu, *args)
        attempts.append((mu, B, np.linalg.norm(g), out[4]))
        return out

    monkeypatch.setattr(solver, "_step", observe)
    fit = minimize(X, y, 1, "absolute_error", pen, x, 100, 1e-13, 0.5)
    assert attempts[0][0] == attempts[1][0] == 4.0
    assert attempts[0][1] is attempts[1][1]
    assert attempts[0][2] < 1e-9 < attempts[1][2]
    assert attempts[0][3] < 1e-13
    assert fit.success and fit.model_decrease_bound <= 1e-13
    assert fit.fun == pytest.approx(np.mean(abs(y - np.median(y))), abs=1e-13)
    np.testing.assert_array_equal(fit.x.reshape(pen.shape)[1:], 0)


@pytest.mark.parametrize("loss", ["squared_error", "absolute_error", "log_loss"])
@pytest.mark.parametrize("dim", [1, 2, 4, 7])
def test_uniform_error_bound_including_target_tolerance(loss, dim):
    rng = np.random.default_rng(430)
    n = 64
    y = rng.normal(size=n)
    if loss == "log_loss":
        y = (y > 0).astype(float)
    for tolerance in (1e-6, 0.1, 1.0):
        width = 2 * tolerance / (np.sqrt(1 + tolerance) + 1)
        samples = np.sort(width * rng.normal(size=(n, dim)), 1)
        samples[::6] = 0
        samples += y[:, None]
        for k in range(dim):
            z, (rows, weights), _ = _moreau(samples, k, width)
            sharp = samples[:, k]
            radius = np.zeros(n)
            if rows.size:
                radius[rows] = width / 2 * (1 - (weights**2).sum(axis=1))
            assert np.all(abs(z - sharp) <= radius + 3e-15)
            for penalty in (0.0, 0.2):
                a = loss_model(z, y, loss)[0] + penalty
                b = loss_model(sharp, y, loss)[0] + penalty
                assert abs(a - b) <= tolerance * max(1, min(a, b)) + 1e-14


@pytest.mark.parametrize("groups", [None, [[3, 4, 1]]])
@pytest.mark.parametrize("loss", ["squared_error", "absolute_error", "log_loss"])
def test_coupled_projection_decreases_joint_dual_objective(groups, loss):
    # Reconstruct an explicit Jacobian, penalty matrix and projected step
    # independently of the solver's factored representation.
    rng = np.random.default_rng(481)
    n, dim, k, width = 31, 3, 1, 0.4
    pen = SpectralPenalty(5, dim, 0.08, groups)
    p, q = pen.shape
    x = rng.normal(size=p * q)
    X = np.c_[np.ones(n), rng.normal(size=(n, p - 1))]
    values, vectors = np.linalg.eigh(_symmetric_matrices(X @ x.reshape(p, q), dim))
    z, blend, _ = _moreau(values, k, width)
    y = rng.normal(size=n)
    if loss == "log_loss":
        y = (y > 0).astype(float)
    _, interval, curvature = loss_model(z, y, loss)
    beta, w = linearize(z - y, interval, curvature, 1.2)
    packed, B = _quadratic(k, (values, vectors, blend), beta, w, _features(X, q), width)
    J = np.stack([np.kron(a, b) for a, b in zip(X, packed)])
    D = np.kron(pen._operator, np.eye(q))
    # Include the most adverse rank-one relaxation along a random direction.
    h = rng.normal(size=len(x))
    v = B @ h
    B -= 2 / 3 * np.outer(v, v) / (v @ h)
    size = np.sum(X**2) / n
    mu = 3.0 * size
    rho = (mu + pen.alpha) / np.sqrt(max(1, pen.norm_squared))
    rate = (w / 3 + mu / size) / n
    H = B + mu * np.eye(len(x)) + rho * D.T @ D
    slack = H - rho * D.T @ D - J.T @ (rate[:, None] * J)
    assert np.linalg.eigvalsh(slack).min() >= -1e-12

    def bound(a, u):
        slope = J.T @ a + D.T @ u.ravel()
        step = np.linalg.solve(H, -slope)
        error = np.mean(abs(z - y)) - a @ (z - y) if loss == "absolute_error" else 0.0
        gap = error + pen(x) - u.ravel() @ (D @ x)
        return gap - slope @ step / 2, step

    u = np.zeros_like(pen.apply(x))
    for _ in range(25):
        old, step = bound(beta, u)
        new_u = pen.project(u + rho * pen.apply(x + step))[0]
        new_a = np.clip(beta + rate * (z - y + J @ step), *interval)
        new, _ = bound(new_a, new_u)
        decrease = np.sum((new_u - u) ** 2) / rho + np.sum((new_a - beta) ** 2 / rate)
        assert -2e-13 <= new <= old - decrease / 2 + 2e-13
        beta, u = new_a, new_u


@pytest.mark.parametrize("k, sign", [(1, -1), (2, 1)])
def test_tiny_width_and_distant_spectral_outliers(k, sign):
    values = np.array([[-1e200, 0.0, 0.0, 1e200]])
    width = 1e-200
    with np.errstate(over="raise", divide="raise", invalid="raise"):
        z, (rows, weights), _ = _moreau(values, k, width)
    np.testing.assert_array_equal(rows, [0])
    np.testing.assert_array_equal(weights, [[0, 0.5, 0.5, 0]])
    np.testing.assert_allclose(z / width, [sign / 4])


def test_rejected_trials_recover_fractional_slopes_at_the_median():
    # Every nonzero prediction increases this loss. The two zero residuals
    # must each acquire a fractional slope to certify the current optimum.
    pen = SpectralPenalty(1, 3)
    X = np.c_[np.ones(3), np.zeros(3)]
    x = np.zeros(np.prod(pen.shape))
    fit = minimize(X, np.array([0., 0., 1.]), 1, "absolute_error", pen, x, 100, 1e-13, 0.5)
    assert fit.success and 0 < fit.nit < 100
    assert len(fit.history) == 1 and fit.model_decrease_bound <= 1e-13
    np.testing.assert_array_equal(fit.x, x)


@pytest.mark.parametrize("loss", ["squared_error", "absolute_error", "log_loss"])
@pytest.mark.parametrize("groups", [None, [[3, 2, 1]]])
@pytest.mark.parametrize("alpha", [0.0, 0.09])
def test_reported_gap_includes_the_recovered_step_and_loss_error(loss, groups, alpha, monkeypatch):
    from spectral_neuron import _solver as solver

    # Record the first raw solve and the recovered trial. Reconstruct the
    # loss change independently from the two high-accuracy trace equations.
    rng = np.random.default_rng(716)
    pen = SpectralPenalty(5, 3, alpha, groups)
    p, q = pen.shape
    X = np.c_[np.ones(23), rng.normal(size=(23, p - 1))]
    x = rng.normal(size=p * q)
    values, V = np.linalg.eigh(_symmetric_matrices(X @ x.reshape(p, q), 3))
    z, mix = reference(values, 1, 1.5)
    y = rng.normal(size=len(X))
    if loss == "log_loss":
        y = (y > 0).astype(float)
    if loss == "absolute_error":
        y[::3] = z[::3]
    captured = {}
    original = solver._step

    def record(point, g, B, mu, pen, u, goal, cost):
        result = original(point, g, B, mu, pen, u, goal, cost)
        assert not u.any()
        captured.update(B=B, mu=mu, g=g, trial=result[0], raw=result[2])
        return result

    monkeypatch.setattr(solver, "_step", record)
    fit = minimize(X, y, 1, loss, pen, x, 1, 1.0e6, 1.5)
    assert fit.success and fit.nit == 0
    mu = captured["mu"]
    rho = (mu + pen.alpha) / np.sqrt(max(1, pen.norm_squared))
    H = captured["B"] + np.kron(mu * np.eye(p) + rho * pen.gram, np.eye(q))
    trial, raw = captured["trial"], captured["raw"]
    delta = trial - x
    assert np.allclose(delta, raw) == (alpha == 0)
    W = _symmetric_matrices(X @ delta.reshape(p, q), 3)
    diagonal = np.diagonal(V.swapaxes(1, 2) @ W @ V, axis1=1, axis2=2)
    dz = (mix * diagonal).sum(axis=1)
    if loss == "absolute_error":
        a = (z - y) / np.maximum(abs(z - y), fit.fun)
        error = np.mean(abs(z - y) - a * (z - y))
        change = np.mean(abs(z - y + dz) - abs(z - y))
    else:
        error = 0.0
        a = 2 * (z - y) if loss == "squared_error" else 1 / (1 + np.exp(-z)) - y
        change = a @ dz / len(y)
    upper = error + pen(x) - captured["g"] @ raw / 2
    gain = pen(x) - pen(trial) - change - delta @ H @ delta / 2
    assert fit.model_decrease_bound == pytest.approx(upper, rel=1e-12, abs=1e-12)
    assert fit.model_gap == pytest.approx(upper - gain, rel=1e-12, abs=1e-12)

    # The same gap is the sum of support error and recovery distance.
    # The penalty dual entering this first solve is zero.
    residual = z - y + dz
    support = np.mean(abs(residual)) - a @ residual / len(y) if loss == "absolute_error" else 0
    offset = delta - raw
    gap = support + pen(trial) + offset @ H @ offset / 2
    assert fit.model_gap == pytest.approx(gap, rel=1e-12, abs=1e-12)
