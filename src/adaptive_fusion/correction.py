"""Calibration correction applied after the models are combined."""

from abc import ABC, abstractmethod

import numpy as np

from adaptive_fusion.history import History


class Correction(ABC):
    """Interface of a correction c(p) that maps a combined probability to a corrected one."""

    @abstractmethod
    def start(self) -> None:
        """Reset the correction, so that the same object can be used in another run."""

    @abstractmethod
    def apply(self, p: np.ndarray) -> np.ndarray:
        """Return the corrected probabilities c(p)."""

    @abstractmethod
    def derivative(self, p: np.ndarray) -> np.ndarray:
        """Return the slope c'(p) at every p."""

    @abstractmethod
    def refit(self, history: History, weights: np.ndarray) -> None:
        """Fit the correction for the new weights, using only batches with revealed labels."""


class NoCorrection(Correction):
    """Leave probabilities unchanged: c(p) = p, so the slope is 1 everywhere."""

    def start(self) -> None:
        pass

    def apply(self, p: np.ndarray) -> np.ndarray:
        return p

    def derivative(self, p: np.ndarray) -> np.ndarray:
        return np.ones_like(p, dtype=float)

    def refit(self, history: History, weights: np.ndarray) -> None:
        pass
