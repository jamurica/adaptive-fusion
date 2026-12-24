"""What a method may see: processed batches, and labels only after they are revealed."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from adaptive_fusion.stream import frozen_copy


class UnrevealedLabelError(LookupError):
    """Raised when a method asks for labels that are not known yet."""


@dataclass(frozen=True, eq=False)
class ProcessedBatch:
    """One predicted batch. It has no labels on purpose: they are read with History.labels."""

    index: int
    X: np.ndarray
    P: np.ndarray
    weights: np.ndarray  # weights used for the prediction, shape (M,)
    fused: np.ndarray  # combined prediction before the correction
    corrected: np.ndarray  # combined prediction after the correction


class History:
    """Processed batches in time order. All stored arrays are read-only copies.

    combine(P, weights) is the way in which the method combines the base models now. The correction
    uses it to recalculate the batches in its window. The default is the weighted mean.
    """

    def __init__(self, combine: Callable[[np.ndarray, np.ndarray], np.ndarray] = np.matmul):
        self.combine = combine
        self._batches: list[ProcessedBatch] = []
        self._labels: list[np.ndarray] = []  # position i holds the labels of batch i

    def __len__(self) -> int:
        """Return the number of processed batches, with or without labels."""
        return len(self._batches)

    @property
    def newest_revealed(self) -> int | None:
        """Index of the newest batch with revealed labels, or None if there is none."""
        return len(self._labels) - 1 if self._labels else None

    def add(self, X, P, weights, fused, corrected) -> None:
        """Store a batch that has just been predicted. Called only by the evaluation loop."""
        arrays = [frozen_copy(values) for values in (X, P, weights, fused, corrected)]
        self._batches.append(ProcessedBatch(len(self._batches), *arrays))

    def reveal(self, index: int, y) -> None:
        """Store the labels of a batch. Called only by the evaluation loop.

        Labels must arrive in time order, once per batch, and only after the prediction.
        """
        if index != len(self._labels):
            raise ValueError(f"expected labels of batch {len(self._labels)}, got batch {index}")
        if index >= len(self._batches):
            raise ValueError(f"batch {index} has not been predicted yet")
        labels = frozen_copy(y, dtype=int)
        expected_shape = self._batches[index].fused.shape
        if labels.shape != expected_shape:
            raise ValueError(f"labels must have shape {expected_shape}, got {labels.shape}")
        self._labels.append(labels)

    def batch(self, index: int) -> ProcessedBatch:
        """Return a processed batch, without labels."""
        if not 0 <= index < len(self._batches):
            raise IndexError(f"batch {index} has not been processed")
        return self._batches[index]

    def labels(self, index: int) -> np.ndarray:
        """Return the labels of a batch, or raise UnrevealedLabelError if they are not known."""
        if not 0 <= index < len(self._labels):
            raise UnrevealedLabelError(f"labels of batch {index} have not been revealed")
        return self._labels[index]

    def last_revealed(self, k: int) -> list[ProcessedBatch]:
        """Return the last k batches with revealed labels, oldest first.

        Fewer batches are returned when fewer are available.
        """
        if k < 1:
            raise ValueError(f"k must be at least 1, got {k}")
        end = len(self._labels)
        return self._batches[max(0, end - k) : end]
