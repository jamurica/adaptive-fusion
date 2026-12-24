"""Stacking: a second model learns once how to combine the probabilities of the base models."""

import numpy as np
from sklearn.linear_model import LogisticRegression

from adaptive_fusion.correction import PROBABILITY_CLIP, Correction, revealed_data
from adaptive_fusion.fusion import WeightingMethod, combine
from adaptive_fusion.history import History

INPUTS = ("probability", "logit")


class Stacking(WeightingMethod):
    """Equal weights until the labels of all tuning batches are known, then logistic regression.

    The regression is fitted once, on the first n_tuning_batches batches of the Stream, and never
    changes. Its coefficients may be negative and do not sum to 1, so they are not weights.

    inputs: "probability" or "logit", the form in which the regression sees the base models,
    C: a smaller value means stronger regularisation.
    """

    has_weights = False

    def __init__(self, n_tuning_batches: int, inputs: str, C: float):
        if n_tuning_batches < 1:
            raise ValueError(f"n_tuning_batches must be at least 1, got {n_tuning_batches}")
        if inputs not in INPUTS:
            raise ValueError(f"inputs must be one of {INPUTS}, got {inputs!r}")
        if not C > 0:
            raise ValueError(f"C must be positive, got {C}")
        self.n_tuning_batches = n_tuning_batches
        self.inputs = inputs
        self.C = C

    def start(self, n_models: int) -> np.ndarray:
        self.model = None  # there is no regression before the end of the tuning batches
        return np.full(n_models, 1 / n_models)

    def combine(self, P: np.ndarray, weights: np.ndarray) -> np.ndarray:
        if self.model is None:
            return combine(P, weights)
        return self.model.predict_proba(self._features(P))[:, 1]

    def update(
        self, previous_weights: np.ndarray, history: History, correction: Correction
    ) -> np.ndarray:
        # Labels arrive batch by batch, so this happens exactly once in a run.
        if history.newest_revealed == self.n_tuning_batches - 1:
            P, y = revealed_data(history, self.n_tuning_batches)
            # scikit-learn 1.10 replaced C with alpha = 1 / C. The results are the same.
            model = LogisticRegression(alpha=1 / self.C, tol=1e-8, max_iter=10_000)
            self.model = model.fit(self._features(P), y)
        return previous_weights

    def _features(self, P: np.ndarray) -> np.ndarray:
        if self.inputs == "probability":
            return P
        clipped = np.clip(P, PROBABILITY_CLIP, 1 - PROBABILITY_CLIP)
        return np.log(clipped / (1 - clipped))
