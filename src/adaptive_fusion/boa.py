"""Bernstein online aggregation (BOA), adapted to batches and with forgetting."""

import numpy as np

from adaptive_fusion.constant_step import tangent_errors
from adaptive_fusion.correction import Correction, revealed_data
from adaptive_fusion.fusion import WeightingMethod, weights_from_logs
from adaptive_fusion.history import History

START_RANGE = 1e-6
MIN_VARIATION = 1e-12  # only stops a division by zero


class BernsteinOnlineAggregation(WeightingMethod):
    """Give more weight to models with an advantage over the current mix.

    Every model has its own learning rate eta. It falls when the advantage of the model is large
    or unstable, so the method sets its own pace.

    forgetting: xi, the part of the past that is forgotten with every batch, in [0, 1),
    fixed_share: phi, the part of the weight that is always divided equally, in [0, 1].
    """

    def __init__(self, forgetting: float, fixed_share: float):
        if not 0 <= forgetting < 1:
            raise ValueError(f"forgetting must lie in [0, 1), got {forgetting}")
        if not 0 <= fixed_share <= 1:
            raise ValueError(f"fixed_share must lie in [0, 1], got {fixed_share}")
        self.forgetting = forgetting
        self.fixed_share = fixed_share

    def start(self, n_models: int) -> np.ndarray:
        self.regret = np.zeros(n_models)  # R, the advantage collected so far
        self.variation = np.zeros(n_models)  # V, the sum of squared advantages
        self.range = np.full(n_models, START_RANGE)  # Z, the largest advantage in size
        return np.full(n_models, 1 / n_models)

    def update(
        self, previous_weights: np.ndarray, history: History, correction: Correction
    ) -> np.ndarray:
        n_models = len(previous_weights)
        if n_models == 1:
            return previous_weights
        P, y = revealed_data(history, 1)  # the loop reveals one batch before every update
        E = tangent_errors(P, y, previous_weights, correction)
        mixed = (E @ previous_weights)[:, None]
        # The change of the squared error e_i^2 when the mix moves towards model j, with a minus.
        advantage = 2 * mixed * (mixed - E)

        kept = 1 - self.forgetting
        self.range = np.maximum(kept * self.range, np.abs(advantage).max(axis=0))
        self.variation = kept * self.variation + np.sum(advantage**2, axis=0)
        eta = np.minimum(
            0.5 / self.range, np.sqrt(np.log(n_models) / (self.variation + MIN_VARIATION))
        )
        self.regret = kept * self.regret + np.sum(advantage * (1 - eta * advantage), axis=0)
        weights = weights_from_logs(np.log(eta) + eta * self.regret)
        return (1 - self.fixed_share) * weights + self.fixed_share / n_models
