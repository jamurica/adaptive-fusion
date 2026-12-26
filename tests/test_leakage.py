"""Tests that no prediction can depend on labels that were not known when it was made."""

from dataclasses import replace
from functools import partial

import numpy as np
import pytest
from helpers import (
    BATCH_SIZE,
    InverseLossMethod,
    LabelMeanCorrection,
    ProposalMethod,
    broken_run,
    make_stream,
    reverse_labels_from,
)

from adaptive_fusion.boa import BernsteinOnlineAggregation
from adaptive_fusion.config import Config
from adaptive_fusion.constant_step import ConstantStep
from adaptive_fusion.correction import NoCorrection, PlattCorrection
from adaptive_fusion.dma import DynamicModelAveraging
from adaptive_fusion.fusion import EqualWeights
from adaptive_fusion.loss_weighting import LossWeighting
from adaptive_fusion.prequential import RunResult, run
from adaptive_fusion.qp_bayes import QPBayes
from adaptive_fusion.real_check import recent_class_share
from adaptive_fusion.reference_methods import (
    FixedOptimisedWeights,
    FrozenAfterWarmup,
    past_class_share,
)
from adaptive_fusion.stacking import Stacking
from adaptive_fusion.stream import batch_slices

N_BATCHES = 8
LABEL_DEPENDENT_SETUPS = [
    (InverseLossMethod, NoCorrection),
    (EqualWeights, LabelMeanCorrection),
    (InverseLossMethod, LabelMeanCorrection),
    (partial(ConstantStep, window=2, step=0.2), partial(PlattCorrection, window=3)),
    (partial(ConstantStep, 2, 0.2, see_correction=False), partial(PlattCorrection, window=3)),
    # The weights react only once, but the correction reacts after every batch of labels.
    (partial(FixedOptimisedWeights, n_tuning_batches=4), partial(PlattCorrection, window=3)),
    (partial(FrozenAfterWarmup, ConstantStep(2, 0.2), 4), partial(PlattCorrection, window=3)),
    (partial(Stacking, 4, "probability", 1), partial(PlattCorrection, window=3)),
    (partial(Stacking, 4, "logit", 1), partial(PlattCorrection, window=3)),
    (partial(LossWeighting, window=2, power=5), partial(PlattCorrection, window=3)),
    (partial(DynamicModelAveraging, 0.9, switching=False), partial(PlattCorrection, window=3)),
    (partial(DynamicModelAveraging, 0.9, switching=True), partial(PlattCorrection, window=3)),
    (partial(QPBayes, 0.01, 0.1), partial(PlattCorrection, window=3)),
    (partial(QPBayes, 0.01, 0.1, see_correction=False), partial(PlattCorrection, window=3)),
    (partial(BernsteinOnlineAggregation, 0.1, 0.02), partial(PlattCorrection, window=3)),
]


def make_config(label_delay):
    return Config(seed=0, batch_size=BATCH_SIZE, label_delay=label_delay)


def first_changed_batch(before, after, batch_size=BATCH_SIZE, sizes=None):
    """Return the first batch whose prediction or weights differ, or None if nothing differs."""
    sizes = [batch_size] * len(before.weights) if sizes is None else sizes
    for t, (size, end) in enumerate(zip(sizes, np.cumsum(sizes), strict=True)):
        rows = slice(end - size, end)
        same = (
            np.array_equal(before.fused[rows], after.fused[rows])
            and np.array_equal(before.corrected[rows], after.corrected[rows])
            and np.array_equal(before.weights[t], after.weights[t])
        )
        if not same:
            return t
    return None


def check_no_leakage(run_function, method, correction, config, stream=None):
    """Reverse all labels from batch t onwards and find the first prediction that reacts.

    Labels of batch t arrive after batch t + label_delay has been predicted. The first reaction
    must therefore be visible exactly one batch later, or not at all if the stream has ended.
    An earlier reaction is a leak. A missing reaction would mean that the test checks nothing.
    """
    stream, size = stream or make_stream(), config.batch_size
    before = run_function(stream, method, correction, config)
    n_batches = len(before.weights)
    for t in range(n_batches):
        after = run_function(reverse_labels_from(stream, t, size), method, correction, config)
        first_allowed = t + config.label_delay + 1
        expected = first_allowed if first_allowed < n_batches else None
        changed = first_changed_batch(before, after, size, stream.batch_sizes)
        assert changed == expected, f"labels changed from batch {t}"


def check_fair_judging(method):
    """Every batch that judges a proposal must be newer than all labels the proposal has seen."""
    for newest_seen, judged in method.judgements:
        assert min(judged) > newest_seen, f"proposal knew batch {newest_seen}, judged on {judged}"


def test_reversed_labels_change_every_model_error_and_every_label_mean():
    # Without this property the leakage tests could pass by accident.
    stream = make_stream()
    for t in range(N_BATCHES):
        rows = slice(t * BATCH_SIZE, (t + 1) * BATCH_SIZE)
        P, y = stream.P[rows], stream.y[rows]
        error = np.mean((P - y[:, None]) ** 2, axis=0)
        reversed_error = np.mean((P - (1 - y)[:, None]) ** 2, axis=0)
        assert np.all(np.abs(error - reversed_error) > 1e-6)
        assert y.mean() != (1 - y).mean()


@pytest.mark.parametrize("label_delay", [0, 2])
@pytest.mark.parametrize(("method", "correction"), LABEL_DEPENDENT_SETUPS)
def test_predictions_do_not_depend_on_unrevealed_labels(method, correction, label_delay):
    check_no_leakage(run, method(), correction(), make_config(label_delay))


@pytest.mark.parametrize(("method", "correction"), LABEL_DEPENDENT_SETUPS)
def test_leakage_check_catches_a_loop_that_reveals_labels_too_early(method, correction):
    with pytest.raises(AssertionError, match="labels changed from batch 0"):
        check_no_leakage(broken_run, method(), correction(), make_config(0))


def test_leakage_check_catches_a_loop_that_ignores_the_delay():
    def run_without_delay(stream, method, correction, config):
        return run(stream, method, correction, replace(config, label_delay=0))

    with pytest.raises(AssertionError, match="labels changed from batch 0"):
        check_no_leakage(run_without_delay, InverseLossMethod(), NoCorrection(), make_config(2))


def run_past_class_share(stream, method, correction, config):
    """Adapt the forecast without models to the check, which compares whole runs."""
    p = past_class_share(stream, [0, 1, 1], config)
    n_batches = len(batch_slices(stream, config.batch_size))
    return RunResult(fused=p, corrected=p, weights=np.zeros((n_batches, 1)))


@pytest.mark.parametrize("label_delay", [0, 2])
def test_past_class_share_does_not_depend_on_unrevealed_labels(label_delay):
    check_no_leakage(run_past_class_share, None, None, make_config(label_delay))


def test_leakage_check_catches_a_class_share_that_ignores_the_delay():
    def without_delay(stream, method, correction, config):
        return run_past_class_share(stream, method, correction, replace(config, label_delay=0))

    with pytest.raises(AssertionError, match="labels changed from batch 0"):
        check_no_leakage(without_delay, None, None, make_config(2))


def run_recent_class_share(stream, method, correction, config):
    p = recent_class_share(stream, 0.3, config, window=3)
    n_batches = len(batch_slices(stream, config.batch_size))
    return RunResult(fused=p, corrected=p, weights=np.zeros((n_batches, 1)))


@pytest.mark.parametrize("label_delay", [0, 2])
def test_recent_class_share_does_not_depend_on_unrevealed_labels(label_delay):
    check_no_leakage(run_recent_class_share, None, None, make_config(label_delay))


def test_leakage_check_catches_a_recent_share_that_ignores_the_delay():
    def without_delay(stream, method, correction, config):
        return run_recent_class_share(stream, method, correction, replace(config, label_delay=0))

    with pytest.raises(AssertionError, match="labels changed from batch 0"):
        check_no_leakage(without_delay, None, None, make_config(2))


@pytest.mark.parametrize("label_delay", [0, 2])
def test_proposals_are_judged_only_on_labels_they_have_not_seen(label_delay):
    method = ProposalMethod()
    run(make_stream(), method, LabelMeanCorrection(), make_config(label_delay))

    # The first update only creates a proposal. Every later update judges the previous one.
    assert len(method.judgements) == N_BATCHES - label_delay - 1
    check_fair_judging(method)


@pytest.mark.parametrize("label_delay", [0, 2])
def test_fairness_check_catches_a_window_the_proposal_has_partly_seen(label_delay):
    # Two evidence batches include one that the newest proposal was already built from.
    method = ProposalMethod(evidence_batches=2)
    run(make_stream(), method, NoCorrection(), make_config(label_delay))
    with pytest.raises(AssertionError, match="proposal knew batch 0"):
        check_fair_judging(method)
