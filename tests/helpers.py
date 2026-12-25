"""Test-only data, methods, corrections and a deliberately broken loop."""

import csv
from dataclasses import replace

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from adaptive_fusion.base_models import choose_settings, fit_models, validation_scores
from adaptive_fusion.config import ModelGrids, SplitSettings, SyntheticSettings
from adaptive_fusion.correction import Correction
from adaptive_fusion.elec2_data import (
    COLUMNS,
    DAY,
    REPEATED_BATCH,
    batch_date,
    previous_day_mean,
)
from adaptive_fusion.fusion import WeightingMethod, combine
from adaptive_fusion.history import History
from adaptive_fusion.prequential import RunResult
from adaptive_fusion.stream import Stream, batch_slices, iter_batches
from adaptive_fusion.synthetic import generate, old_probability

BATCH_SIZE = 5

# Tolerance of statistical checks. A correct value lands further away than this about once in
# 16 000 checks, so with around 100 checks a false alarm is unlikely for any seed.
MAX_STANDARD_ERRORS = 4

# Small data and small models for the tests of the base models: 40 batches of 10 rows, of which
# batches 0-15 are for training. The grids still leave a choice for every model.
SMALL_SPLIT = SplitSettings(
    training_share=0.4, tuning_share=0.2, test_share=0.4, validation_share=0.25
)
SMALL_DATA = SyntheticSettings(
    batch_size=10,
    n_batches=40,
    change_batch=30,
    gradual_batches=4,
    data_shift=1.5,
    concept_strength=0.5,
    partial_strength=0.3,
    class_share_after=0.2,
)
SMALL_GRIDS = ModelGrids(
    logistic_regression={"C": [0.01, 1]},
    random_forest={"n_estimators": [10], "min_samples_leaf": [5], "max_features": ["sqrt", "all"]},
    xgboost={"learning_rate": [0.3], "max_depth": [2], "n_estimators": [5, 10]},
    mlp={"neurons": [4], "alpha": [0.01, 1], "max_iter": [50]},
)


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


def reverse_labels_from(stream, t, batch_size=BATCH_SIZE):
    """Return the same stream with all labels reversed from batch t onwards."""
    y, first = stream.y.copy(), batch_slices(stream, batch_size)[t].start
    y[first:] = 1 - y[first:]
    return replace(stream, y=y)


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


def run_in_order(stream, method, correction, config, steps):
    """Loop without label delay that performs the given steps after every batch.

    The proper order is ("update", "refit"). Any other one is a deliberate error.
    """
    history = History()
    weights = method.start(stream.P.shape[1])
    correction.start()
    for batch in iter_batches(stream, config.batch_size):
        q = combine(batch.P, weights)
        history.add(batch.X, batch.P, weights, q, correction.apply(q))
        history.reveal(len(history) - 1, batch.y)
        for step in steps:
            if step == "update":
                weights = method.update(weights, history, correction)
            else:
                correction.refit(history, weights)
    batches = [history.batch(t) for t in range(len(history))]
    return RunResult(
        np.concatenate([batch.fused for batch in batches]),
        np.concatenate([batch.corrected for batch in batches]),
        np.array([batch.weights for batch in batches]),
    )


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


def train_and_predict(X, y, columns, periods, grids, seed, probe):
    """Choose settings, fit the models and return everything that must not know later rows."""
    scores = validation_scores(X, y, columns, periods, grids, seed)
    chosen = choose_settings([scores], grids)
    models = fit_models(X, y, columns, periods, chosen, seed)
    return scores, chosen, models.predict(probe)


def leaky_train_and_predict(X, y, columns, periods, grids, seed, probe):
    """The same with a deliberate leak: the scaler of logistic regression sees all rows."""
    scores, chosen, P = train_and_predict(X, y, columns, periods, grids, seed, probe)
    scaler = StandardScaler().fit(X[:, columns])  # the error: rows after training are used too
    model = LogisticRegression(alpha=1 / chosen["logistic_regression"]["C"])
    model.fit(scaler.transform(X[periods.training][:, columns]), y[periods.training])
    P[:, 0] = model.predict_proba(scaler.transform(probe[:, columns]))[:, 1]
    return scores, chosen, P


def make_elec2_table(n_batches, seed=0):
    """Return artificial data with the columns, the label rule and the calendar of Elec2.

    The prices move slowly, so the label can be partly predicted from the past.
    """
    rng = np.random.default_rng(seed)
    n = n_batches * DAY
    hours = np.arange(n) % DAY
    noise = np.zeros(n)
    for i, shock in enumerate(rng.normal(0, 0.004, size=n)):
        noise[i] = 0.9 * noise[i - 1] + shock
    price = 0.1 + 0.02 * np.sin(2 * np.pi * hours / DAY) + noise
    y = rng.integers(0, 2, size=n)
    y[DAY:] = price[DAY:] > previous_day_mean(price)
    dates = [batch_date(b) for b in range(n_batches)]
    days = [(d.weekday() + (b >= REPEATED_BATCH)) % 7 + 1 for b, d in enumerate(dates)]
    columns = (
        np.repeat([0.001 * (d - dates[0]).days for d in dates], DAY),
        np.repeat(days, DAY).astype(float),
        hours / (DAY - 1),
        price,
        0.4 + 0.1 * np.cos(2 * np.pi * hours / DAY) + rng.normal(0, 0.02, size=n),
        *rng.uniform(size=(3, n)),
        np.where(y == 1, "UP", "DOWN"),
    )
    return dict(zip(COLUMNS, columns, strict=True))


def write_elec2(table, path):
    """Save the table in the format of data/elec2.csv. A missing number becomes an empty field."""
    texts = [["" if v != v else str(v) for v in values.tolist()] for values in table.values()]
    with open(path, "w", newline="", encoding="utf-8") as file:
        csv.writer(file).writerows([list(table), *zip(*texts, strict=True)])
    return path
