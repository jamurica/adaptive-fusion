"""Measures of prediction error and of weight stability."""

import numpy as np

from adaptive_fusion.stream import check_probabilities


def brier_score(p: np.ndarray, y: np.ndarray) -> float:
    """Return the mean of (p - y)^2. The range is 0 to 1 and lower is better.

    The original formula of Brier (1950) sums over both classes, so for two classes it is exactly
    twice this value and ranges from 0 to 2.
    """
    p = np.asarray(p, dtype=float)
    y = np.asarray(y)
    if p.ndim != 1 or p.size == 0 or p.shape != y.shape:
        raise ValueError(
            f"p and y must be non-empty vectors of equal length, got {p.shape} and {y.shape}"
        )
    check_probabilities(p, "p")
    if not np.all(np.isin(y, [0, 1])):
        raise ValueError("y must contain only labels 0 and 1")
    return float(np.mean((p - y) ** 2))


def weight_variation(weights: np.ndarray) -> float:
    """Return the sum over steps of the L2 norm of w_t - w_(t-1).

    Row t of weights holds the weights used at step t. The result is 0 for constant weights.
    """
    weights = np.asarray(weights, dtype=float)
    if weights.ndim != 2:
        raise ValueError(f"weights must have shape (steps, M), got {weights.shape}")
    return float(np.linalg.norm(np.diff(weights, axis=0), axis=1).sum())
