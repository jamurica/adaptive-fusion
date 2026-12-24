"""Exact minimum of a quadratic function over weights that are non-negative and sum to 1."""

from itertools import combinations

import numpy as np


def minimise_on_simplex(A: np.ndarray, b: np.ndarray | None = None) -> np.ndarray:
    """Return the weights that minimise w'Aw - 2b'w, where w >= 0 and sum(w) = 1.

    A must be symmetric and without negative eigenvalues, for example E'E / n. b is zero if omitted.

    The models with a positive weight in the solution form one of the non-empty subsets of models.
    For every subset the minimum with sum 1 and without the sign condition solves linear equations:
    2Aw + mu = 2b for each model and sum(w) = 1. The best solution without negative weights is
    exact. The number of subsets is 2^M - 1, so this is meant for a few models only.
    """
    A = np.asarray(A, dtype=float)
    n_models = len(A)
    b = np.zeros(n_models) if b is None else np.asarray(b, dtype=float)
    # A common scale of A and b does not affect the weights. Values of A near 1 make the equations
    # more accurate.
    scale = np.trace(A) or 1.0
    A, b = A / scale, b / scale

    best_weights, best_value = None, np.inf
    for size in range(1, n_models + 1):
        for subset in combinations(range(n_models), size):
            equations = np.ones((size + 1, size + 1))
            equations[:size, :size] = 2 * A[np.ix_(subset, subset)]
            equations[size, size] = 0
            right_side = np.append(2 * b[list(subset)], 1)
            # lstsq also works when two models are identical and the equations have many solutions.
            # A solution without negative weights is then found in a smaller subset.
            solution = np.linalg.lstsq(equations, right_side, rcond=None)[0][:size]
            if np.any(solution < 0):
                continue
            weights = np.zeros(n_models)
            weights[list(subset)] = solution / solution.sum()  # removes rounding errors
            value = float(weights @ A @ weights - 2 * b @ weights)
            if value < best_value:
                best_weights, best_value = weights, value
    return best_weights
