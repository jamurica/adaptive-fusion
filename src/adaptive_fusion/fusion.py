"""Combining base-model probabilities with weights, and the interface of a weighting method."""

from abc import ABC, abstractmethod

import numpy as np

from adaptive_fusion.correction import Correction
from adaptive_fusion.history import History

WEIGHT_TOLERANCE = 1e-8


def check_weights(weights: np.ndarray, n_models: int) -> None:
    """Raise ValueError unless weights are finite, non-negative and sum to 1."""
    weights = np.asarray(weights, dtype=float)
    if weights.shape != (n_models,):
        raise ValueError(f"weights must have shape ({n_models},), got {weights.shape}")
    if not np.all(np.isfinite(weights)):
        raise ValueError(f"weights contain missing or infinite values: {weights}")
    if np.any(weights < 0):
        raise ValueError(f"weights must be non-negative, got {weights}")
    if abs(weights.sum() - 1) > WEIGHT_TOLERANCE:
        raise ValueError(f"weights must sum to 1, got {weights.sum()}")


def combine(P: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Return the weighted mean of the base models: q_i = sum over j of w_j * p_ij.

    Clipping only removes rounding errors such as 1.0000000000000002.
    """
    return np.clip(P @ weights, 0.0, 1.0)


def weights_from_logs(log_values: np.ndarray) -> np.ndarray:
    """Return weights proportional to exp(log_values).

    Subtracting the maximum does not affect the result and stops the exponential from overflowing.
    """
    values = np.exp(log_values - np.max(log_values))
    return values / values.sum()


class WeightingMethod(ABC):
    """Interface of a method that chooses the weights of the base models.

    A method may keep any state between updates, for example several weight vectors, their losses
    and earlier proposals. The evaluation loop only sees the weights it returns.
    """

    # False for a method that does not predict with a weighted mean of the models. Its weights have
    # no meaning then, so their movement is not reported.
    has_weights = True
    # False if a calculation inside the method stopped before it reached its solution.
    converged = True

    def combine(self, P: np.ndarray, weights: np.ndarray) -> np.ndarray:
        """Return the combined probability of every row, before the correction.

        The correction calls it too, to recalculate the revealed batches in its window.
        """
        return combine(P, weights)

    @abstractmethod
    def start(self, n_models: int) -> np.ndarray:
        """Reset the internal state and return the initial weights."""

    @abstractmethod
    def update(
        self, previous_weights: np.ndarray, history: History, correction: Correction
    ) -> np.ndarray:
        """Return the weights for the next batch.

        The correction is the one fitted at the previous step, so it knows past labels only. The
        loop refits this same object after the update. A method that needs the old correction later
        has to store its values, not the object.
        """


class EqualWeights(WeightingMethod):
    """Give every model the same weight 1 / M and never change it."""

    def start(self, n_models: int) -> np.ndarray:
        return np.full(n_models, 1 / n_models)

    def update(
        self, previous_weights: np.ndarray, history: History, correction: Correction
    ) -> np.ndarray:
        return previous_weights
