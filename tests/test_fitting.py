import numpy as np
import pytest
from sklearn.preprocessing import StandardScaler

from spectral_neuron import SpectralGaussNewtonFitter, SpectralModel, fitting
from spectral_neuron._loss import linearize, loss_model
from spectral_neuron._solver import _features, _quadratic
from spectral_neuron._solver import minimize as solve
from spectral_neuron.model import _symmetric_matrices

pytestmark = pytest.mark.filterwarnings("ignore::sklearn.exceptions.ConvergenceWarning")


@pytest.mark.parametrize("loss", ["squared_error", "absolute_error", "log_loss"])
def test_solver_improves_nonlinear_fit_and_reports_loss_in_original_units(loss):
    t = np.linspace(-1, 1, 61)
    X = np.column_stack((12 + 7*t, -4 + 3*np.cos(3*t)))
    y = (np.sin(7*t) > 0).astype(float) if loss == "log_loss" else 100 + 20*np.sin(3*t)
    fitter = SpectralGaussNewtonFitter(dim=5, loss=loss, n_init=4, max_iter=100, random_state=7)
    model = fitter.fit(X, y)
    exact, _, _ = loss_model(model(X), y, loss)
    assert exact < fitter.initial_loss_ * .9
    assert fitter.loss_ == pytest.approx(exact)
    assert fitter.n_accepted_ == len(fitter.loss_curve_)
    assert fitter.objective_ <= fitter.initial_objective_
    assert np.all(np.diff([fitter.initial_loss_, *fitter.loss_curve_]) < 0)


def test_rank_deficient_design_with_more_features_than_rows_and_constant_column():
    t = np.array([-1.2, -.4, .3, 1.1])
    X = np.column_stack((20 + 3*t, 7*t, np.full(4, 5), t + 1, 2*t, 1 - t))
    fitter = SpectralGaussNewtonFitter(dim=1, n_init=2, random_state=7)
    model = fitter.fit(X, 200 + 12*t)
    np.testing.assert_allclose(model(X), 200 + 12*t, atol=1e-8)
    np.testing.assert_allclose(model.coefficients[3], 0, atol=1e-10)
    assert np.isfinite(model.coefficients).all()


def test_local_rng_is_reproducible_without_changing_global_numpy_state():
    X = np.linspace(-1, 1, 31)[:, None]
    options = {"dim": 3, "n_init": 3, "max_iter": 12, "random_state": 8}
    state = np.random.get_state()
    first = SpectralGaussNewtonFitter(**options).fit(X, np.sin(3*X[:, 0]))
    np.testing.assert_equal(state, np.random.get_state())
    second = SpectralGaussNewtonFitter(**options).fit(X, np.sin(3*X[:, 0]))
    np.testing.assert_array_equal(first.coefficients, second.coefficients)


def test_losses_are_means_and_logistic_loss_is_stable_for_extreme_logits():
    prediction = np.array([1.0, 4.0])
    target = np.array([2.0, 2.0])
    value, (gradient, _), _ = loss_model(prediction, target, "squared_error")
    assert value == pytest.approx(2.5)
    np.testing.assert_allclose(gradient, [-1.0, 2.0])
    value, interval, curvature = loss_model(prediction, target, "absolute_error")
    gradient, _ = linearize(prediction - target, interval, curvature, 0.1)
    assert value == pytest.approx(1.5)
    np.testing.assert_allclose(gradient, [-0.5, 0.5])

    with np.errstate(over="raise", invalid="raise"):
        value, (gradient, _), _ = loss_model(
            np.array([-1000.0, 0.0, 1000.0]), np.array([1.0, 0.0, 0.0]), "log_loss"
        )
    assert value == pytest.approx((2000 + np.log(2)) / 3)
    np.testing.assert_allclose(gradient, [-1 / 3, 1 / 6, 1 / 3])


@pytest.mark.parametrize("loss", ["squared_error", "absolute_error", "log_loss"])
@pytest.mark.parametrize("eig_idx", [0, 2])
def test_spectral_gradient_and_inverse_coordinate_maps(monkeypatch, eig_idx, loss):
    rng = np.random.default_rng(13)
    X = rng.normal(size=(13, 2)) * [2, 7] + [20, -50]
    y = np.arange(len(X)) % 2 if loss == "log_loss" else np.linspace(120, 300, len(X))
    C = rng.normal(scale=.2, size=(3, 6))
    C[0, [0, 2, 5]] += [-2, 0, 3]

    def controlled(design, target, k, loss, penalty, x0, max_iter, tol, smoothing=0.0):
        if penalty.dim == 1:
            result = solve(design, target, k, loss, penalty, x0, 0, tol, smoothing)
            result.fun = 1e10
            return result

        def fun(t):
            return solve(design, target, k, loss, penalty, t.ravel(), 0, tol, smoothing)

        values, vectors = np.linalg.eigh(_symmetric_matrices(design @ C, 3))
        _, interval, curvature = loss_model(values[:, k], target, loss)
        derivative, _ = linearize(values[:, k] - target, interval, curvature, np.finfo(float).eps)
        spec = values, vectors, (np.array([], dtype=int), None)
        J, _ = _quadratic(
            k, spec, derivative, np.ones(len(X)), _features(design, C.shape[1]), smoothing
        )
        gradient = (design.T @ (derivative[:, None] * J)).ravel()
        direction = rng.normal(size=C.shape)
        direction /= np.linalg.norm(direction)
        h = 1e-6
        numerical = (fun(C + h * direction).fun - fun(C - h * direction).fun) / (2 * h)
        np.testing.assert_allclose(gradient @ direction.ravel(), numerical, rtol=1e-5, atol=1e-7)
        return fun(C)

    monkeypatch.setattr(fitting, "minimize", controlled)
    model = SpectralGaussNewtonFitter(dim=3, eig_idx=eig_idx, loss=loss, n_init=1).fit(X, y)
    expected = SpectralModel(C, 3, eig_idx)(StandardScaler().fit_transform(X))
    if loss != "log_loss":
        expected = y.mean() + y.std()*expected
    np.testing.assert_allclose(model(X), expected, rtol=1e-12, atol=1e-10)


@pytest.mark.parametrize("loss", ["squared_error", "absolute_error", "log_loss"])
def test_regularized_scalar_fit_has_correct_scaling_and_exact_zero_feature(loss):
    z = np.repeat([[-1., -1.], [-1., 1.], [1., -1.], [1., 1.]], 4, axis=0)
    X = [12, -30] + z*[7, 2]
    if loss == "log_loss":
        y = (np.tile(np.arange(4), 4) < np.where(z[:, 0] > 0, 3, 1)).astype(float)
        alpha, slope = .1, np.log(.65/.35)
        expected = slope*z[:, 0]
    else:
        y = 100 + 20*z[:, 0]
        alpha = .4
        slope = 1 - alpha/2 if loss == "squared_error" else 1
        expected = 100 + 20*slope*z[:, 0]
    fitter = SpectralGaussNewtonFitter(dim=1, loss=loss, alpha=alpha, random_state=7)
    model = fitter.fit(X, y)
    np.testing.assert_allclose(model(X), expected, atol=2e-6)
    np.testing.assert_array_equal(model.coefficients[2], 0)
    assert fitter.loss_ == pytest.approx(loss_model(model(X), y, loss)[0])


def test_zero_iteration_budget_returns_the_best_initial_candidate_or_affine_guard():
    X = np.linspace(-1, 1, 31)[:, None]
    fitter = SpectralGaussNewtonFitter(n_init=3, max_iter=0, random_state=7)
    model = fitter.fit(X, np.sin(3*X[:, 0]))
    assert fitter.n_iter_ == fitter.n_accepted_ == 0
    assert fitter.loss_curve_ == fitter.objective_curve_ == []
    assert fitter.duality_gap_ is fitter.model_decrease_ is None
    assert not fitter.converged_
    assert fitter.objective_ <= min(fitter.initialization_objectives_) + 1e-12
    assert fitter.loss_ == pytest.approx(np.mean((model(X) - np.sin(3*X[:, 0]))**2))


def test_constant_target_survives_scaling_and_affine_guard():
    X = np.ones((5, 2))*[4, -20]
    fitter = SpectralGaussNewtonFitter(n_init=2, max_iter=3, random_state=7)
    model = fitter.fit(X, np.full(len(X), 12.))
    np.testing.assert_allclose(model(X), 12)
    assert fitter.loss_ == 0


@pytest.mark.parametrize("budget, expected", [(0, [0, 0, 0]), (2, [1, 1, 0]), (8, [3, 3, 2])])
def test_trial_budget_and_best_run_diagnostics(monkeypatch, budget, expected):
    calls = []

    def record(design, target, k, loss, penalty, x0, max_iter, tol, smoothing=0.0):
        result = solve(design, target, k, loss, penalty, x0, max_iter, tol, smoothing)
        calls.append((max_iter, result))
        return result

    monkeypatch.setattr(fitting, "minimize", record)
    X = np.linspace(-1, 1, 41)[:, None]
    fitter = SpectralGaussNewtonFitter(dim=3, n_init=3, max_iter=budget, random_state=7)
    fitter.fit(X, np.sin(3 * X[:, 0]))

    assert [limit for limit, _ in calls] == [100, *expected]
    baseline, *runs = [result for _, result in calls]
    best = min(runs, key=lambda run: run.fun)
    assert fitter.affine_iterations_ == baseline.nit
    assert fitter.n_iter_ == sum(run.nit for run in runs) <= budget
    assert fitter.n_evaluations_ == fitter.n_iter_ + len(runs)
    assert fitter.initialization_objectives_ == [run.history[0][2] for run in runs]
    assert fitter.initial_objective_ == best.history[0][2]
    assert fitter.objective_curve_ == [value for _, _, value in best.history[1:]]
    assert fitter.objective_ == min(baseline.fun, best.fun)
    assert fitter.used_affine_ == (baseline.fun <= best.fun)
