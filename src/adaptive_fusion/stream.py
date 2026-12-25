"""Time-ordered data for the evaluation loop."""

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np


def frozen_copy(values, dtype=float) -> np.ndarray:
    """Return a read-only copy.

    A copy is used instead of a view, because a NumPy view gives access to the whole original
    array through its .base attribute, and that would include future observations.
    """
    array = np.array(values, dtype=dtype)
    array.setflags(write=False)
    return array


def check_probabilities(p: np.ndarray, name: str) -> None:
    """Raise ValueError unless all values are finite and lie in [0, 1]."""
    if not np.all(np.isfinite(p)):
        raise ValueError(f"{name} contains missing or infinite values")
    if np.any((p < 0) | (p > 1)):
        raise ValueError(f"{name} contains probabilities outside [0, 1]")


@dataclass(frozen=True, eq=False)
class Stream:
    """Observations in time order: row 0 is the oldest one.

    P: base-model probabilities of class 1, shape (n, M),
    y: labels, 0 or 1, shape (n,),
    X: features, shape (n, K),
    batch_sizes: number of rows of every batch, only when the batches have different sizes.

    The arrays are stored as read-only copies.
    """

    P: np.ndarray
    y: np.ndarray
    X: np.ndarray
    batch_sizes: tuple[int, ...] | None = None

    def __post_init__(self):
        P = frozen_copy(self.P)
        X = frozen_copy(self.X)
        raw_y = np.asarray(self.y)

        if P.ndim != 2 or P.shape[0] == 0 or P.shape[1] == 0:
            raise ValueError(f"P must have shape (n, M) with n, M >= 1, got {P.shape}")
        n = P.shape[0]
        if raw_y.shape != (n,):
            raise ValueError(f"y must have shape ({n},), got {raw_y.shape}")
        if X.ndim != 2 or X.shape[0] != n:
            raise ValueError(f"X must have shape ({n}, K), got {X.shape}")

        check_probabilities(P, "P")
        if not np.all(np.isin(raw_y, [0, 1])):
            raise ValueError("y must contain only labels 0 and 1, without missing values")
        if not np.all(np.isfinite(X)):
            raise ValueError("X contains missing or infinite values")

        if self.batch_sizes is not None:
            sizes = tuple(int(size) for size in self.batch_sizes)
            if not sizes or min(sizes) < 1 or sum(sizes) != n:
                raise ValueError(f"batch_sizes must be positive and add up to {n}, got {sizes}")
            object.__setattr__(self, "batch_sizes", sizes)

        # A frozen dataclass blocks normal assignment, so the checked copies are set this way.
        object.__setattr__(self, "P", P)
        object.__setattr__(self, "y", frozen_copy(raw_y, dtype=int))
        object.__setattr__(self, "X", X)


def batch_slices(stream: Stream, batch_size: int) -> list[slice]:
    """Return the rows of every batch.

    Without batch_sizes in the Stream all batches have batch_size rows, and the last one is shorter
    if n is not a multiple of batch_size. With batch_sizes these are used instead.
    """
    if batch_size < 1:
        raise ValueError(f"batch_size must be at least 1, got {batch_size}")
    n = len(stream.y)
    if stream.batch_sizes is None:
        return [slice(start, min(start + batch_size, n)) for start in range(0, n, batch_size)]
    ends = np.cumsum(stream.batch_sizes).tolist()
    return [slice(start, end) for start, end in zip([0, *ends], ends, strict=False)]


def iter_batches(stream: Stream, batch_size: int) -> Iterator[Stream]:
    """Yield consecutive batches, divided as in batch_slices."""
    for rows in batch_slices(stream, batch_size):
        yield Stream(P=stream.P[rows], y=stream.y[rows], X=stream.X[rows])
