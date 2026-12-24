"""Artificial data with a known change and a known true probability of class 1."""

from dataclasses import dataclass

import numpy as np

from adaptive_fusion.config import SyntheticSettings
from adaptive_fusion.stream import frozen_copy

FEATURE_NAMES = ("x1", "x2", "x3", "x4", "x5")
# x5 has no influence on the label and must never be passed to the base models.
MODEL_FEATURE_NAMES = ("x1", "x2", "x3", "x4")

SCENARIOS = (
    "no_drift",
    "unused_feature",
    "data_drift",
    "concept_sudden",
    "concept_gradual",
    "both",
    "class_share",
    "concept_partial",
)


@dataclass(frozen=True, eq=False)
class SyntheticData:
    """Generated rows in time order. The arrays are stored as read-only copies.

    The true probability p is only for evaluation. It must never be passed to a Stream, because
    a method could then see it.
    """

    scenario: str
    X: np.ndarray  # all five features, shape (n, 5)
    y: np.ndarray  # labels, 0 or 1, shape (n,)
    p: np.ndarray  # true probability of class 1, shape (n,)
    change_row: int | None  # first changed row, None if nothing changes
    feature_names: tuple[str, ...] = FEATURE_NAMES
    model_feature_names: tuple[str, ...] = MODEL_FEATURE_NAMES

    def __post_init__(self):
        # A frozen dataclass blocks normal assignment, so the copies are set this way.
        object.__setattr__(self, "X", frozen_copy(self.X))
        object.__setattr__(self, "y", frozen_copy(self.y, dtype=int))
        object.__setattr__(self, "p", frozen_copy(self.p))

    @property
    def model_columns(self) -> tuple[int, ...]:
        """Column numbers in X of the features meant for the base models."""
        return tuple(self.feature_names.index(name) for name in self.model_feature_names)


def sigmoid(z: np.ndarray) -> np.ndarray:
    """Return 1 / (1 + exp(-z)), which turns any score into a probability."""
    return 1 / (1 + np.exp(-z))


def score(X: np.ndarray, product_weight: float = 1.0) -> np.ndarray:
    """Return x1 + x2 + product_weight * x3 * x4 for every row."""
    return X[:, 0] + X[:, 1] + product_weight * X[:, 2] * X[:, 3]


def old_probability(X: np.ndarray) -> np.ndarray:
    """Return the true probability of class 1 before any change."""
    return sigmoid(score(X))


def new_probability(X: np.ndarray, strength: float) -> np.ndarray:
    """Return the true probability of class 1 after a change of the relation with this strength."""
    return sigmoid(score(X, 1 - 2 * strength))


def class_share_probability(X: np.ndarray, class_share_after: float) -> np.ndarray:
    """Return the true probability of class 1 after P(Y=1) has moved from 0.5 to a new value.

    By Bayes' theorem the odds of class 1 are multiplied by the new odds of the class divided by
    the old ones. The old odds are 1, because the old share is exactly 0.5.
    """
    return sigmoid(score(X) + np.log(class_share_after / (1 - class_share_after)))


def transition(n_rows: int, settings: SyntheticSettings) -> np.ndarray:
    """Return m for every row: the share of the new relation in the gradual scenario.

    m is 0 up to the first changed row, then grows linearly and stays at 1.
    """
    first = settings.change_batch * settings.batch_size
    length = settings.gradual_batches * settings.batch_size
    return np.clip((np.arange(n_rows) - first) / length, 0.0, 1.0)


def generate(scenario: str, settings: SyntheticSettings, seed: int) -> SyntheticData:
    """Generate one scenario. For the same seed all scenarios are identical before the change."""
    if scenario not in SCENARIOS:
        raise ValueError(f"unknown scenario {scenario!r}, expected one of: {', '.join(SCENARIOS)}")

    # Separate streams: using more numbers in one of them does not affect the others.
    feature_rng, label_rng, rejection_rng = (
        np.random.default_rng(child) for child in np.random.SeedSequence(seed).spawn(3)
    )
    n_rows = settings.n_batches * settings.batch_size
    first = settings.change_batch * settings.batch_size
    X = feature_rng.standard_normal((n_rows, len(FEATURE_NAMES)))
    # y = 1 where uniform < p. The same uniform numbers are used in every scenario.
    uniform = label_rng.random(n_rows)

    if scenario == "class_share":
        labels_after = uniform[first:] < settings.class_share_after
        X[first:] = _sample_features_given_labels(labels_after, rejection_rng)
        p = old_probability(X)
        p[first:] = class_share_probability(X[first:], settings.class_share_after)
        y = np.concatenate([uniform[:first] < p[:first], labels_after])
        return SyntheticData(scenario, X, y, p, first)

    if scenario == "unused_feature":
        X[first:, FEATURE_NAMES.index("x5")] += settings.data_shift
    if scenario in ("data_drift", "both"):
        X[first:, FEATURE_NAMES.index("x1")] += settings.data_shift

    p = old_probability(X)
    if scenario in ("concept_sudden", "both"):
        p[first:] = new_probability(X[first:], settings.concept_strength)
    if scenario == "concept_partial":
        p[first:] = new_probability(X[first:], settings.partial_strength)
    if scenario == "concept_gradual":
        m = transition(n_rows, settings)
        p = (1 - m) * p + m * new_probability(X, settings.concept_strength)

    change_row = None if scenario == "no_drift" else first
    return SyntheticData(scenario, X, uniform < p, p, change_row)


def _sample_features_given_labels(labels: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Draw every row from the old P(X|Y) by rejection sampling.

    A row drawn from N(0, 1) is accepted with probability p_old(x) for class 1 and 1 - p_old(x)
    for class 0. Rejected rows are drawn again, so on average two attempts are needed.
    """
    X = np.empty((len(labels), len(FEATURE_NAMES)))
    waiting = np.arange(len(labels))
    while waiting.size:
        candidates = rng.standard_normal((waiting.size, len(FEATURE_NAMES)))
        p = old_probability(candidates)
        accepted = rng.random(waiting.size) < np.where(labels[waiting], p, 1 - p)
        X[waiting[accepted]] = candidates[accepted]
        waiting = waiting[~accepted]
    return X
