"""Dynamic model averaging (DMA), adapted to frozen base models: only the layer of weights."""

import numpy as np

from adaptive_fusion.correction import PROBABILITY_CLIP, Correction, revealed_data
from adaptive_fusion.fusion import WeightingMethod, weights_from_logs
from adaptive_fusion.history import History

# This much, divided by the number of models, is added to every weight, so that a model never
# loses its weight completely and can come back.
ADDED_WEIGHT = 0.001
# Two values of forgetting whose log evidence differs by less than this are equally good. Without
# it rounding errors would decide, for example when all weights are equal.
TIE_TOLERANCE = 1e-12


def batch_log_likelihoods(P: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Return for every model the sum of ln(p) over class 1 and of ln(1 - p) over class 0."""
    P = np.clip(P, PROBABILITY_CLIP, 1 - PROBABILITY_CLIP)
    return np.sum(np.where(y[:, None] == 1, np.log(P), np.log(1 - P)), axis=0)


def flatten(weights: np.ndarray, alpha: float) -> np.ndarray:
    """Return weights proportional to weights^alpha. Below 1 they move towards equal weights."""
    return weights_from_logs(alpha * np.log(weights))


def dma_update(
    weights: np.ndarray, log_likelihoods: np.ndarray, forgetting: float, switching: bool
) -> tuple[np.ndarray, float]:
    """Return the weights after one batch and the alpha that was used.

    The new weights are proportional to flatten(weights, alpha) * f, where f are the likelihoods.
    With switching alpha is forgetting or 1, whichever gave the batch the larger evidence, that is
    the larger sum over the models of flatten(weights, alpha) * f. For a tie it is 1.
    """

    def log_products(alpha: float) -> np.ndarray:
        return np.log(flatten(weights, alpha)) + log_likelihoods

    alpha = forgetting
    if switching:
        # logaddexp.reduce calculates ln(sum(exp(values))) without overflow.
        gain = np.logaddexp.reduce(log_products(forgetting)) - np.logaddexp.reduce(log_products(1))
        alpha = forgetting if gain > TIE_TOLERANCE else 1.0
    return weights_from_logs(log_products(alpha)), alpha


class DynamicModelAveraging(WeightingMethod):
    """Multiply the weights by the likelihoods of every batch and forget the past gradually.

    forgetting: a smaller value forgets faster, in (0, 1],
    switching: if True, every batch chooses between forgetting and no forgetting.

    The method does not see the correction. This is on purpose, as in the original.
    """

    def __init__(self, forgetting: float, switching: bool):
        if not 0 < forgetting <= 1:
            raise ValueError(f"forgetting must lie in (0, 1], got {forgetting}")
        self.forgetting = forgetting
        self.switching = switching

    def start(self, n_models: int) -> np.ndarray:
        self.state = np.full(n_models, 1 / n_models)  # pi, before it is flattened
        return self.state

    def update(
        self, previous_weights: np.ndarray, history: History, correction: Correction
    ) -> np.ndarray:
        P, y = revealed_data(history, 1)  # the loop reveals one batch before every update
        log_likelihoods = batch_log_likelihoods(P, y)
        updated, alpha = dma_update(self.state, log_likelihoods, self.forgetting, self.switching)
        self.state = (updated + ADDED_WEIGHT / len(updated)) / (1 + ADDED_WEIGHT)
        return flatten(self.state, alpha)
