"""Weights that depend only on the recent Brier Score of every model."""

import numpy as np

from adaptive_fusion.correction import Correction, revealed_data
from adaptive_fusion.fusion import WeightingMethod, weights_from_logs
from adaptive_fusion.history import History

# A Brier Score of 0 has no logarithm. It needs a model that is certain and right in every row.
MIN_LOSS = 1e-12


def inverse_power_weights(losses: np.ndarray, power: float) -> np.ndarray:
    """Return weights proportional to losses^(-power).

    The powers are high, so the calculation uses logarithms: 0.2^(-160) alone is about 10^112.
    """
    return weights_from_logs(-power * np.log(np.maximum(losses, MIN_LOSS)))


class LossWeighting(WeightingMethod):
    """Give more weight to models with a smaller Brier Score on the last window revealed batches.

    Every model is judged on its own: neither the correction nor the dependence between the errors
    of the models is taken into account.
    """

    def __init__(self, window: int, power: float):
        if window < 1:
            raise ValueError(f"window must be at least 1, got {window}")
        if not power > 0:
            raise ValueError(f"power must be positive, got {power}")
        self.window = window
        self.power = power

    def start(self, n_models: int) -> np.ndarray:
        return np.full(n_models, 1 / n_models)

    def update(
        self, previous_weights: np.ndarray, history: History, correction: Correction
    ) -> np.ndarray:
        P, y = revealed_data(history, self.window)
        return inverse_power_weights(np.mean((P - y[:, None]) ** 2, axis=0), self.power)
