"""Test-only data, methods, corrections and a deliberately broken loop."""

from dataclasses import replace

import numpy as np

from adaptive_fusion.correction import Correction
from adaptive_fusion.fusion import WeightingMethod, combine
from adaptive_fusion.history import History
from adaptive_fusion.prequential import RunResult
from adaptive_fusion.stream import Stream, iter_batches
from adaptive_fusion.synthetic import generate, old_probability

BATCH_SIZE = 5

# Tolerance of statistical checks. A correct value lands further away than this about once in
# 16 000 checks, so with around 100 checks a false alarm is unlikely for any seed.
MAX_STANDARD_ERRORS = 4


def make_stream(n=38, n_models=3):
    """Return random data with 8 batches of 5 observations, the last one with 3.

    Batch sizes are odd, so reversing the labels of a batch always changes their mean.
    """
    rng = np.random.default_rng(0)
    return Stream(
        P=rng.uniform(0.05, 0.95, size=(n, n_models)),
        y=rng.integers(0, 2, size=n),
        X=rng.normal(size=(n, 2)),
    )


def reverse_labels_from(stream, t):
    """Return the same stream with all labels reversed from batch t onwards."""
    y = stream.y.copy()
    y[t * BATCH_SIZE :] = 1 - y[t * BATCH_SIZE :]
    return Stream(P=stream.P, y=y, X=stream.X)


def model_losses(batches, history):
    """Return the mean squared error of every base model on the given batches."""
    P = np.concatenate([batch.P for batch in batches])
    y = np.concatenate([history.labels(batch.index) for batch in batches])
    return np.mean((P - y[:, None]) ** 2, axis=0)


def inverse_loss_weights(history):
    """Give more weight to models with a smaller error on the last 2 revealed batches."""
    inverse = 1 / model_losses(history.last_revealed(2), history)
    return inverse / inverse.sum()


class InverseLossMethod(WeightingMethod):
    """Stateless method whose weights depend on revealed labels."""

    def start(self, n_models):
        return np.full(n_models, 1 / n_models)

    def update(self, previous_weights, history, correction):
        return inverse_loss_weights(history)


class LabelMeanCorrection(Correction):
    """Pull predictions half way towards the mean label of the last 3 revealed batches."""

    def start(self):
        self.mean = 0.5

    def apply(self, p):
        return 0.5 * p + 0.5 * self.mean

    def derivative(self, p):
        return np.full_like(p, 0.5)

    def refit(self, history, weights):
        batches = history.last_revealed(3)
        self.mean = np.concatenate([history.labels(b.index) for b in batches]).mean()


class ProposalMethod(WeightingMethod):
    """Stateful method: store a proposal now and judge it at the next update.

    It does not filter the batches used for judging. The log in self.judgements therefore shows
    whether the loop itself supplies labels that the proposal has not seen.
    """

    def __init__(self, evidence_batches=1):
        self.evidence_batches = evidence_batches

    def start(self, n_models):
        self.proposal = None
        self.newest_seen = None
        self.judgements = []  # pairs: newest batch seen by the proposal, batches that judged it
        return np.full(n_models, 1 / n_models)

    def update(self, previous_weights, history, correction):
        weights = previous_weights
        if self.proposal is not None:
            batches = history.last_revealed(self.evidence_batches)
            self.judgements.append((self.newest_seen, [batch.index for batch in batches]))
            old_loss = self._loss(previous_weights, batches, history, correction)
            if self._loss(self.proposal, batches, history, correction) < old_loss:
                weights = 0.5 * previous_weights + 0.5 * self.proposal
        self.proposal = inverse_loss_weights(history)
        self.newest_seen = history.newest_revealed
        return weights

    @staticmethod
    def _loss(weights, batches, history, correction):
        p = np.concatenate([correction.apply(combine(b.P, weights)) for b in batches])
        y = np.concatenate([history.labels(b.index) for b in batches])
        return np.mean((p - y) ** 2)


def broken_run(stream, method, correction, config):
    """Loop with a deliberate leak: labels are used before the reported prediction is made."""
    history = History()
    weights = method.start(stream.P.shape[1])
    correction.start()
    fused, corrected, used = [], [], []
    for t, batch in enumerate(iter_batches(stream, config.batch_size)):
        q = combine(batch.P, weights)
        history.add(batch.X, batch.P, weights, q, correction.apply(q))
        history.reveal(t, batch.y)
        weights = method.update(weights, history, correction)
        correction.refit(history, weights)
        # The error: batch t is predicted again, now with knowledge of its own labels.
        fused.append(combine(batch.P, weights))
        corrected.append(correction.apply(fused[-1]))
        used.append(weights)
    return RunResult(np.concatenate(fused), np.concatenate(corrected), np.array(used))


def assert_labels_match_probabilities(y, p, groups=10):
    """Check that labels agree with their probabilities in groups of rows sorted by p.

    For fixed p the labels are independent, so the standard error of the mean label in a group is
    sqrt(sum of p * (1 - p)) / size.
    """
    order = np.argsort(p)
    for rows in np.array_split(order, groups):
        error = abs(y[rows].mean() - p[rows].mean())
        standard_error = np.sqrt(np.sum(p[rows] * (1 - p[rows]))) / len(rows)
        assert error <= MAX_STANDARD_ERRORS * standard_error, "labels do not match p"


def wrong_class_share(settings, seed):
    """Class share data with a deliberate error: p_old is reported as the true probability."""
    data = generate("class_share", settings, seed)
    return replace(data, p=old_probability(data.X))
