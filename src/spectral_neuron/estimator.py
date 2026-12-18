"""The scikit-learn spectral neuron estimator."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import expit
from sklearn.base import (
    BaseEstimator,
    ClassNamePrefixFeaturesOutMixin,
    TransformerMixin,
)
from sklearn.metrics import accuracy_score, r2_score
from sklearn.utils import ClassifierTags, RegressorTags
from sklearn.utils.metaestimators import available_if
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_is_fitted, validate_data

from .fitting import SpectralGaussNewtonFitter


@dataclass(kw_only=True, eq=False, repr=False)
class SpectralNeuron(ClassNamePrefixFeaturesOutMixin, TransformerMixin, BaseEstimator):
    """Learn a selected eigenvalue or its Moreau approximation.

    Parameters
    ----------
    dim : int, default=5
        Matrix size. A size of one gives a linear model.
    eig_idx : int or None, default=None
        Zero-based eigenvalue index in ascending order; None selects dim // 2.
    loss : {'squared_error', 'absolute_error', 'log_loss'}
        Exact mean data loss. Log loss accepts any two class labels.
    alpha : float, default=0
        Penalty on the sum of feature matrix operator norms in standardized
        input/target coordinates. The bias is unpenalized. Positive values
        can remove entire feature matrices exactly.
    onehot_groups : list of lists of int or None, default=None
        Disjoint groups of at least two feature indices in 1..n_features.
        Each group's maximum pairwise spectral distance replaces its individual
        matrix penalties. The first listed matrix is fixed to zero, including
        when alpha=0. Grouped inputs are centered without rescaling, so diameter
        uses the supplied input units. Input values are not checked for one-hot
        encoding.
    smoothing : float, default=0
        Width of the shifted Moreau envelopes in standardized target units
        (logits for classification). Zero uses the exact eigenvalue. A positive
        width changes both training and prediction, including at ties.
    n_init : int, default=3
        Number of independent Gaussian perturbations of the affine baseline.
        Each is refined, and the best competes against the affine baseline.
        For dimension one only the affine solve is needed.
    max_iter : int, default=150
        Nonlinear trial budget split across starts, including rejected trials.
        Zero scores each initial point and the affine baseline. The scalar
        baseline has 100 trials, plus this budget when dim is one.
    tol : float, default=1e-6
        Relative local model decrease tolerance. Zero disables a positive
        threshold. This also controls the affine initialization. A dimension-one
        final fit uses a tolerance of 1e-15. Small model
        decrease does not certify stationarity of the original objective.
    random_state : int or None, default=None
        Seed for the local initialization generator.

    Attributes
    ----------
    model_ : SpectralModel
        Fitted inference-only model in original input and target units.
    n_features_in_ : int
        Number of input features seen during fitting.
    initialization_objectives_ : list of float
        Candidate penalized objectives in standardized coordinates.
    initial_loss_, initial_objective_ : float
        Best nonlinear run's initial data loss in original units and its
        penalized objective in standardized coordinates.
    loss_curve_, objective_curve_ : list of float
        Best run's accepted steps, with original-unit data losses and standardized
        penalized objectives. Data loss need not decrease when alpha is positive.
    objective_ : float
        Returned model's standardized penalized training objective.
    used_affine_ : bool
        Whether the affine baseline was returned.
    n_iter_, n_accepted_, n_evaluations_ : int
        Total nonlinear trials, accepted steps on the best nonlinear run
        and nonlinear evaluations across all starts, including initial spectra.
    affine_iterations_ : int
        Trial evaluations during the single dimension-one calibration.
    converged_, message_ : bool, str
        Stopping test for the best nonlinear run, or the scalar solve at dim=1.
    model_decrease_, duality_gap_ : float or None
        Upper bound on model decrease and the primal-dual gap. An accepted step
        clears them until the next model is built.
    feature_strengths_ : ndarray of shape (n_features_in_,)
        Spectral norms of the feature matrices. Each bounds raw output changes
        per unit change in that input feature, in the original units.
        A group's reference always has zero strength; a removed group has zero
        strength at every member.
    loss_ : str
        Objective used by the most recent fit.
    classes_ : ndarray
        Ordered binary class labels; present only for log-loss fits.

    Notes
    -----
    SpectralGaussNewtonFitter standardizes ungrouped inputs and regression
    targets, then applies spectral Gauss–Newton with rank-one relaxation.
    The same decrease test applies to the exact and smoothed predictors.
    Each trial uses the exact loss and penalty on the full training set.
    A positive budget and unsuccessful stopping test trigger a ConvergenceWarning.
    """

    dim: int = 5
    eig_idx: int | None = None
    loss: str = "squared_error"
    alpha: float = 0.0
    n_init: int = 3
    max_iter: int = 150
    tol: float = 1e-6
    random_state: int | None = None
    onehot_groups: list[list[int]] | None = None
    smoothing: float = 0.0

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.target_tags.required = True
        if self.loss == "log_loss":
            tags.estimator_type = "classifier"
            tags.classifier_tags = ClassifierTags(multi_class=False)
        else:
            tags.estimator_type = "regressor"
            tags.regressor_tags = RegressorTags()
        return tags

    def fit(self, X: ArrayLike, y: ArrayLike) -> "SpectralNeuron":
        """Fit to dense tabular inputs and one target per sample."""
        X, y = validate_data(
            self, X, y, dtype=np.float64, y_numeric=self.loss != "log_loss"
        )
        if self.loss == "log_loss":
            check_classification_targets(y)
            classes, y = np.unique(y, return_inverse=True)
            if len(classes) != 2:
                raise ValueError(
                    "Only binary classification is supported. "
                    f"Got {len(classes)} class(es)."
                )
        fitter = SpectralGaussNewtonFitter(**self.get_params(deep=False))
        self.model_ = fitter.fit(X, y.astype(np.float64, copy=False))
        for name in (
            "initialization_objectives_", "initial_loss_", "initial_objective_",
            "loss_curve_", "objective_curve_", "objective_", "used_affine_",
            "affine_iterations_", "n_iter_", "n_accepted_", "n_evaluations_",
            "converged_", "message_", "model_decrease_", "duality_gap_",
        ):
            setattr(self, name, getattr(fitter, name))
        self._n_features_out = 1
        self.loss_ = self.loss
        if self.loss_ == "log_loss":
            self.classes_ = classes
        elif hasattr(self, "classes_"):
            del self.classes_
        return self

    @property
    def feature_strengths_(self) -> NDArray[np.float64]:
        """Return the spectral norm of each learned feature matrix."""
        check_is_fitted(self, "model_")
        eigenvalues = np.linalg.eigvalsh(self.model_.matrices[1:])
        return np.abs(eigenvalues).max(axis=-1)

    def _raw_prediction(self, X):
        check_is_fitted(self, "model_")
        X = validate_data(self, X, reset=False, dtype=np.float64)
        return self.model_._predict(X)

    def transform(self, X: ArrayLike) -> NDArray[np.float64]:
        """Return raw eigenvalue outputs as a single feature column."""
        return self._raw_prediction(X)[:, None]

    def predict(self, X: ArrayLike) -> np.ndarray:
        """Return scalar regression values or binary labels for log-loss fits."""
        raw = self._raw_prediction(X)
        if self.loss_ == "log_loss":
            return self.classes_[(raw >= 0).astype(np.int64)]
        return raw

    @available_if(lambda self: self.loss == "log_loss")
    def decision_function(self, X: ArrayLike) -> NDArray[np.float64]:
        """Return logits from a fitted log-loss component."""
        return self._raw_prediction(X)

    @available_if(lambda self: self.loss == "log_loss")
    def predict_proba(self, X: ArrayLike) -> NDArray[np.float64]:
        """Return probability columns in classes_ order."""
        p = expit(self.decision_function(X))
        return np.column_stack((1 - p, p))

    def score(self, X, y, sample_weight=None):
        """Return accuracy for log loss, or R² for the regression losses."""
        prediction = self.predict(X)
        metric = accuracy_score if self.loss_ == "log_loss" else r2_score
        return metric(y, prediction, sample_weight=sample_weight)
