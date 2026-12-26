"""Simple methods that show whether changing the weights is worth it."""

import numpy as np

from adaptive_fusion.config import Config
from adaptive_fusion.correction import Correction, revealed_data
from adaptive_fusion.fusion import WeightingMethod
from adaptive_fusion.history import History
from adaptive_fusion.simplex import minimise_on_simplex
from adaptive_fusion.stream import Stream, iter_batches


class SingleModel(WeightingMethod):
    """Give the whole weight to one model and never change it."""

    def __init__(self, index: int):
        self.index = index

    def start(self, n_models: int) -> np.ndarray:
        if not 0 <= self.index < n_models:
            raise ValueError(f"there is no model {self.index}, the number of models is {n_models}")
        weights = np.zeros(n_models)
        weights[self.index] = 1.0
        return weights

    def update(
        self, previous_weights: np.ndarray, history: History, correction: Correction
    ) -> np.ndarray:
        return previous_weights


class FixedOptimisedWeights(WeightingMethod):
    """Equal weights until the labels of all tuning batches are known, then one optimisation.

    The weights minimise w'Rw on the first n_tuning_batches batches of the Stream, where R comes
    from the errors p - y. They never change later.
    """

    def __init__(self, n_tuning_batches: int):
        if n_tuning_batches < 1:
            raise ValueError(f"n_tuning_batches must be at least 1, got {n_tuning_batches}")
        self.n_tuning_batches = n_tuning_batches

    def start(self, n_models: int) -> np.ndarray:
        return np.full(n_models, 1 / n_models)

    def update(
        self, previous_weights: np.ndarray, history: History, correction: Correction
    ) -> np.ndarray:
        # Labels arrive batch by batch, so this happens exactly once in a run.
        if history.newest_revealed != self.n_tuning_batches - 1:
            return previous_weights
        P, y = revealed_data(history, self.n_tuning_batches)
        E = P - y[:, None]
        return minimise_on_simplex(E.T @ E / len(E))


class FrozenAfterWarmup(WeightingMethod):
    """Another method whose weights stop after the labels of the first n_batches batches.

    The correction is fitted by the evaluation loop, so it still learns after every batch. This
    shows how much of a gain comes from the later changes and how much from the better start.
    """

    def __init__(self, method: WeightingMethod, n_batches: int):
        if n_batches < 1:
            raise ValueError(f"n_batches must be at least 1, got {n_batches}")
        self.method = method
        self.n_batches = n_batches

    def combine(self, P: np.ndarray, weights: np.ndarray) -> np.ndarray:
        return self.method.combine(P, weights)

    def start(self, n_models: int) -> np.ndarray:
        return self.method.start(n_models)

    def update(
        self, previous_weights: np.ndarray, history: History, correction: Correction
    ) -> np.ndarray:
        if history.newest_revealed >= self.n_batches:
            return previous_weights
        return self.method.update(previous_weights, history, correction)


def past_class_share(stream: Stream, training_labels: np.ndarray, config: Config) -> np.ndarray:
    """Forecast every batch with the share of class 1 among all labels known at that moment.

    training_labels are the labels of the training period that are known at the start of the Stream.
    When the labels are late, its last batches are missing and are not added later. No models,
    weights or correction are used. The order is the same as in prequential.run: predict first, then
    learn the labels.
    """
    training_labels = np.asarray(training_labels)
    if training_labels.size == 0:
        raise ValueError("training_labels must not be empty")
    ones, count = training_labels.sum(), training_labels.size
    batches = list(iter_batches(stream, config.batch_size))
    forecasts = []
    for t, batch in enumerate(batches):
        forecasts.append(np.full(len(batch.y), ones / count))
        revealed = t - config.label_delay
        if revealed >= 0:
            ones += batches[revealed].y.sum()
            count += len(batches[revealed].y)
    return np.concatenate(forecasts)
