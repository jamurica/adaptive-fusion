"""Prequential evaluation: every batch is predicted before its labels can be used."""

from dataclasses import dataclass

import numpy as np

from adaptive_fusion.config import Config
from adaptive_fusion.correction import Correction
from adaptive_fusion.fusion import WeightingMethod, check_weights
from adaptive_fusion.history import History
from adaptive_fusion.stream import Stream, check_probabilities, frozen_copy, iter_batches


@dataclass(frozen=True, eq=False)
class RunResult:
    """Output of one run. Rows of fused and corrected match the rows of the stream."""

    fused: np.ndarray  # combined prediction before the correction, shape (n,)
    corrected: np.ndarray  # final prediction after the correction, shape (n,)
    weights: np.ndarray  # row t holds the weights used to predict batch t, shape (batches, M)


def run(
    stream: Stream, method: WeightingMethod, correction: Correction, config: Config
) -> RunResult:
    """Pass the stream through the method batch by batch, in time order."""
    batches = list(iter_batches(stream, config.batch_size))
    n_models = stream.P.shape[1]
    history = History()

    weights = _checked_weights(method.start(n_models), n_models)
    correction.start()

    for t, batch in enumerate(batches):
        # a. Predict batch t with the current weights and the current correction.
        fused = method.combine(batch.P, weights)
        corrected = _apply_correction(correction, fused)

        # b. Remember the batch, without its labels.
        history.add(batch.X, batch.P, weights, fused, corrected)

        # c. Reveal the labels that arrive now.
        revealed = t - config.label_delay
        if revealed < 0:
            continue
        history.reveal(revealed, batches[revealed].y)

        # d. Prepare the weights and the correction for batch t + 1.
        weights = _checked_weights(method.update(weights, history, correction), n_models)
        correction.refit(history, weights if method.has_weights else None)

    processed = [history.batch(t) for t in range(len(history))]
    return RunResult(
        fused=np.concatenate([batch.fused for batch in processed]),
        corrected=np.concatenate([batch.corrected for batch in processed]),
        weights=np.array([batch.weights for batch in processed]),
    )


def _checked_weights(weights: np.ndarray, n_models: int) -> np.ndarray:
    """Validate weights and copy them, so that the method cannot change them afterwards."""
    check_weights(weights, n_models)
    return frozen_copy(weights)


def _apply_correction(correction: Correction, fused: np.ndarray) -> np.ndarray:
    """Apply the correction and check that it still returns one probability per observation."""
    corrected = np.asarray(correction.apply(frozen_copy(fused)), dtype=float)
    if corrected.shape != fused.shape:
        raise ValueError(f"correction must return shape {fused.shape}, got {corrected.shape}")
    check_probabilities(corrected, "corrected prediction")
    return corrected
