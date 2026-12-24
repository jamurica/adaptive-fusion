"""QP-Bayes for binary labels: a Kalman-type update and the closest weights on the simplex."""

import numpy as np

from adaptive_fusion.correction import Correction, revealed_data
from adaptive_fusion.fusion import WeightingMethod, combine
from adaptive_fusion.history import History
from adaptive_fusion.simplex import minimise_on_simplex

# How much one observation counts: 2 * 2.8. This value is fixed and not tuned.
OBSERVATION_WEIGHT = 5.6


def linear_model(
    P: np.ndarray, y: np.ndarray, weights: np.ndarray, correction: Correction
) -> tuple[np.ndarray, np.ndarray]:
    """Return A and b, for which A @ w - b are the errors of the weights w after the correction.

    The correction is replaced by its tangent at q0 = P @ weights, exactly as in tangent_errors:
    A_ij = c'(q0_i) * p_ij and b_i = y_i - c(q0_i) + c'(q0_i) * q0_i.
    """
    q0 = combine(P, weights)
    slope = correction.derivative(q0)
    return slope[:, None] * P, y - correction.apply(q0) + slope * q0


class QPBayes(WeightingMethod):
    """Keep a normal distribution of the best weights and update it with every batch.

    drift: r, how much the best weights may change between two batches, 0 if they never change,
    start_variance: s0, uncertainty of the equal weights at the start,
    see_correction: if False, the errors are p - y, as in the original method. The correction still
    works on the output.
    """

    def __init__(self, drift: float, start_variance: float, see_correction: bool = True):
        if not drift >= 0:
            raise ValueError(f"drift must not be negative, got {drift}")
        if not start_variance > 0:
            raise ValueError(f"start_variance must be positive, got {start_variance}")
        self.drift = drift
        self.start_variance = start_variance
        self.see_correction = see_correction

    def start(self, n_models: int) -> np.ndarray:
        self.mean = np.full(n_models, 1 / n_models)  # mu, may leave the simplex
        self.covariance = self.start_variance * np.eye(n_models)  # S
        return self.mean

    def update(
        self, previous_weights: np.ndarray, history: History, correction: Correction
    ) -> np.ndarray:
        P, y = revealed_data(history, 1)  # the loop reveals one batch before every update
        A, b = linear_model(P, y, previous_weights, correction) if self.see_correction else (P, y)
        # The inverse of a covariance matrix is called precision: large means certain.
        precision = np.linalg.inv(self.covariance + self.drift * np.eye(len(self.mean)))  # K
        new_precision = precision + OBSERVATION_WEIGHT * A.T @ A  # H
        right_side = precision @ self.mean + OBSERVATION_WEIGHT * A.T @ b
        self.covariance = np.linalg.inv(new_precision)
        self.mean = self.covariance @ right_side
        # (w - mu)'H(w - mu) = w'Hw - 2 * (H mu)'w + constant, and H mu is the right side.
        return minimise_on_simplex(new_precision, right_side)
