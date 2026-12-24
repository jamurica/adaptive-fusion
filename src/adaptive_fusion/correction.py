"""Calibration correction applied after the models are combined."""

from abc import ABC, abstractmethod

import numpy as np

from adaptive_fusion.history import History

# q is clipped before the logit, which is infinite for 0 and 1.
PROBABILITY_CLIP = 0.001
# Strength of the pull towards a = 1 and d = 0, that is towards no correction.
PULL = 0.5

MAX_ITERATIONS = 100
GRADIENT_TOLERANCE = 1e-8


class Correction(ABC):
    """Interface of a correction c(p) that maps a combined probability to a corrected one."""

    @abstractmethod
    def start(self) -> None:
        """Reset the correction, so that the same object can be used in another run."""

    @abstractmethod
    def apply(self, p: np.ndarray) -> np.ndarray:
        """Return the corrected probabilities c(p)."""

    @abstractmethod
    def derivative(self, p: np.ndarray) -> np.ndarray:
        """Return the slope c'(p) at every p."""

    @abstractmethod
    def refit(self, history: History, weights: np.ndarray | None) -> None:
        """Fit the correction for the new weights, using only batches with revealed labels.

        weights is None for a method without weights. Its earlier predictions are then used as they
        were made, because there is nothing to recalculate them with.
        """


class NoCorrection(Correction):
    """Leave probabilities unchanged: c(p) = p, so the slope is 1 everywhere."""

    def start(self) -> None:
        pass

    def apply(self, p: np.ndarray) -> np.ndarray:
        return p

    def derivative(self, p: np.ndarray) -> np.ndarray:
        return np.ones_like(p, dtype=float)

    def refit(self, history: History, weights: np.ndarray | None) -> None:
        pass


class PlattCorrection(Correction):
    """Platt scaling of the combined probability: c(q) = sigmoid(a * logit(q) + d).

    After every update of the weights a and d are fitted again on the last window revealed batches,
    or on those available if there are fewer. Before the first fit a = 1 and d = 0, so c(q) = q
    apart from clipping.
    """

    def __init__(self, window: int):
        if window < 1:
            raise ValueError(f"window must be at least 1, got {window}")
        self.window = window

    def start(self) -> None:
        self.a, self.d = 1.0, 0.0
        self.fitted: list[tuple[float, float]] = []  # a and d of every fit, in time order

    def apply(self, p: np.ndarray) -> np.ndarray:
        return _sigmoid(self.a * _logit(_clip(p)) + self.d)

    def derivative(self, p: np.ndarray) -> np.ndarray:
        """Return a * c * (1 - c) / (q * (1 - q)), where q is the clipped p."""
        q, corrected = _clip(p), self.apply(p)
        return self.a * corrected * (1 - corrected) / (q * (1 - q))

    def refit(self, history: History, weights: np.ndarray | None) -> None:
        P, y = revealed_data(history, self.window)
        if weights is None:
            q = np.concatenate([batch.fused for batch in history.last_revealed(self.window)])
        else:
            q = P @ weights
        self.a, self.d = fit_platt(q, y)
        self.fitted.append((self.a, self.d))


def revealed_data(history: History, window: int) -> tuple[np.ndarray, np.ndarray]:
    """Return P and the labels of the last window revealed batches, or of those available."""
    batches = history.last_revealed(window)
    P = np.concatenate([batch.P for batch in batches])
    y = np.concatenate([history.labels(batch.index) for batch in batches])
    return P, y


def fit_platt(q: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Return a and d that minimise the sum of Log Loss + 0.5 * ((a - 1)^2 + d^2).

    Labels are used without smoothing, because the pull already keeps a and d finite. The function
    is convex, so Newton's method finds its only minimum. A step that would increase the function
    is shortened. The start is always a = 1 and d = 0, so the result depends only on q and y.
    """
    x = _logit(_clip(q))
    X = np.column_stack([x, np.ones_like(x)])
    target = np.array([1.0, 0.0])

    def loss(parameters: np.ndarray) -> float:
        z = X @ parameters
        # -y * ln(c) - (1 - y) * ln(1 - c) = ln(1 + e^z) - y * z, without overflow for large z.
        log_loss = np.sum(np.logaddexp(0, z) - y * z)
        return float(log_loss + PULL * np.sum((parameters - target) ** 2))

    parameters, value = target, loss(target)
    for _ in range(MAX_ITERATIONS):
        c = _sigmoid(X @ parameters)
        gradient = X.T @ (c - y) + 2 * PULL * (parameters - target)
        if np.max(np.abs(gradient)) < GRADIENT_TOLERANCE:
            return float(parameters[0]), float(parameters[1])
        curvature = (X * (c * (1 - c))[:, None]).T @ X + 2 * PULL * np.eye(2)
        step = np.linalg.solve(curvature, gradient)
        # Close to the minimum the values differ only by rounding errors, hence the tolerance.
        while (new_value := loss(parameters - step)) > value + 1e-9:
            step = step / 2
        parameters, value = parameters - step, new_value
    raise RuntimeError(f"the correction was not fitted in {MAX_ITERATIONS} iterations")


def _clip(p: np.ndarray) -> np.ndarray:
    return np.clip(p, PROBABILITY_CLIP, 1 - PROBABILITY_CLIP)


def _logit(p: np.ndarray) -> np.ndarray:
    return np.log(p / (1 - p))


def _sigmoid(z: np.ndarray) -> np.ndarray:
    # The same as 1 / (1 + exp(-z)), but without overflow for large negative z.
    return np.exp(-np.logaddexp(0, -z))
