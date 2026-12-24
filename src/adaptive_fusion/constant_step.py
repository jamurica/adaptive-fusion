"""Constant step: move the weights a fixed part of the way towards the best recent weights."""

import numpy as np

from adaptive_fusion.correction import Correction, revealed_data
from adaptive_fusion.fusion import WeightingMethod, combine
from adaptive_fusion.history import History
from adaptive_fusion.simplex import minimise_on_simplex

# Below this mean variance of the errors all models say the same and no weights are better.
MIN_SPREAD = 1e-12


def tangent_errors(
    P: np.ndarray, y: np.ndarray, weights: np.ndarray, correction: Correction
) -> np.ndarray:
    """Return e_ij = c'(q0_i) * (p_ij - q0_i) + c(q0_i) - y_i, where q0 = P @ weights.

    The correction is replaced by its tangent at q0, so the error of any mix of models stays a
    weighted mean of the columns. Without a correction this is simply p_ij - y_i.
    """
    q0 = combine(P, weights)
    slope, corrected = correction.derivative(q0), correction.apply(q0)
    return slope[:, None] * (P - q0[:, None]) + (corrected - y)[:, None]


def step_weights(E: np.ndarray, previous_weights: np.ndarray, step: float) -> np.ndarray:
    """Return the weights that minimise w'Rw + lambda * ||w - w_prev||^2 on the simplex.

    R = E'E / N and lambda = m_bar * (1 / step - 1), where m_bar is the mean over observations of
    the variance of the errors over the models. For two models the weights move exactly the part
    step of the way to the best weights. For more models it is a typical length.
    """
    n_rows, n_models = E.shape
    if n_models == 1:
        return previous_weights
    spread = np.mean(np.var(E, axis=1, ddof=1))
    if spread < MIN_SPREAD:
        return previous_weights
    penalty = spread * (1 / step - 1)
    # w'Rw + penalty * ||w - w_prev||^2 = w'(R + penalty * I)w - 2 * penalty * w_prev'w + constant
    A = E.T @ E / n_rows + penalty * np.eye(n_models)
    return minimise_on_simplex(A, penalty * previous_weights)


class ConstantStep(WeightingMethod):
    """Update the weights with the same step after every batch of labels.

    window: number of the last revealed batches used to judge the models,
    step: length of the step, in (0, 1],
    see_correction: if False, the weights are chosen for the errors p - y, as if there was no
    correction. The correction still works on the output. This is an ablation.
    """

    def __init__(self, window: int, step: float, see_correction: bool = True):
        if window < 1:
            raise ValueError(f"window must be at least 1, got {window}")
        if not 0 < step <= 1:
            raise ValueError(f"step must lie in (0, 1], got {step}")
        self.window = window
        self.step = step
        self.see_correction = see_correction

    def start(self, n_models: int) -> np.ndarray:
        return np.full(n_models, 1 / n_models)

    def update(
        self, previous_weights: np.ndarray, history: History, correction: Correction
    ) -> np.ndarray:
        P, y = revealed_data(history, self.window)
        if self.see_correction:
            E = tangent_errors(P, y, previous_weights, correction)
        else:
            E = P - y[:, None]
        return step_weights(E, previous_weights, self.step)
