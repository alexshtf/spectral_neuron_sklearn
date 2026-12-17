"""Spectral neurons with scikit-learn integration and spectral Gauss–Newton fitting."""

from .estimator import SpectralNeuron
from .fitting import SpectralGaussNewtonFitter
from .model import SpectralModel

__all__ = ["SpectralGaussNewtonFitter", "SpectralModel", "SpectralNeuron"]
