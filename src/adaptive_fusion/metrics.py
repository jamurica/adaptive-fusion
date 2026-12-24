"""Measures of prediction error and of weight stability."""

import numpy as np

from adaptive_fusion.stream import check_probabilities

LOG_LOSS_CLIP = 0.001


def _check_vectors(first: np.ndarray, second: np.ndarray, names: str) -> None:
    """Raise ValueError unless both arrays are non-empty vectors of equal length."""
    if first.ndim != 1 or first.size == 0 or first.shape != second.shape:
        raise ValueError(
            f"{names} must be non-empty vectors of equal length, "
            f"got {first.shape} and {second.shape}"
        )


def _checked_prediction(p, y) -> tuple[np.ndarray, np.ndarray]:
    """Return p and y as arrays, or raise ValueError if they are not probabilities and labels."""
    p = np.asarray(p, dtype=float)
    y = np.asarray(y)
    _check_vectors(p, y, "p and y")
    check_probabilities(p, "p")
    if not np.all(np.isin(y, [0, 1])):
        raise ValueError("y must contain only labels 0 and 1")
    return p, y


def brier_score(p: np.ndarray, y: np.ndarray) -> float:
    """Return the mean of (p - y)^2. The range is 0 to 1 and lower is better.

    The original formula of Brier (1950) sums over both classes, so for two classes it is exactly
    twice this value and ranges from 0 to 2.
    """
    p, y = _checked_prediction(p, y)
    return float(np.mean((p - y) ** 2))


def log_loss(p: np.ndarray, y: np.ndarray) -> float:
    """Return the mean of -ln(p) for class 1 and -ln(1 - p) for class 0. Lower is better.

    p is clipped to [0.001, 0.999] first. Without it one wrong prediction equal to 0 or 1 would
    make the whole mean infinite. The largest loss of a single row is therefore -ln(0.001) = 6.91.
    """
    p, y = _checked_prediction(p, y)
    p = np.clip(p, LOG_LOSS_CLIP, 1 - LOG_LOSS_CLIP)
    return float(-np.mean(np.where(y == 1, np.log(p), np.log(1 - p))))


def accuracy(p: np.ndarray, y: np.ndarray) -> float:
    """Return the share of correct labels when class 1 is predicted for p > 0.5.

    It ignores how certain the predictions are, so it is only for comparison with literature.
    """
    p, y = _checked_prediction(p, y)
    return float(np.mean((p > 0.5) == y))


def excess_error(p_hat: np.ndarray, p: np.ndarray) -> float:
    """Return the mean of (p_hat - p)^2, where p is the true probability of class 1.

    This is the part of the Brier Score that a better prediction could remove. The rest, the mean
    of p * (1 - p), comes from the randomness of labels. p is known only for artificial data.
    """
    p_hat = np.asarray(p_hat, dtype=float)
    p = np.asarray(p, dtype=float)
    _check_vectors(p_hat, p, "p_hat and p")
    check_probabilities(p_hat, "p_hat")
    check_probabilities(p, "p")
    return float(np.mean((p_hat - p) ** 2))


def weight_variation(weights: np.ndarray) -> float:
    """Return the sum over steps of the L2 norm of w_t - w_(t-1).

    Row t of weights holds the weights used at step t. The result is 0 for constant weights.
    """
    weights = np.asarray(weights, dtype=float)
    if weights.ndim != 2:
        raise ValueError(f"weights must have shape (steps, M), got {weights.shape}")
    return float(np.linalg.norm(np.diff(weights, axis=0), axis=1).sum())
