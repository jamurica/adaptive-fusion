"""Batches of different sizes: hand examples in which a mean of batch means would be wrong."""

import numpy as np
import pytest
from helpers import make_stream

from adaptive_fusion.config import Config
from adaptive_fusion.constant_step import ConstantStep
from adaptive_fusion.correction import NoCorrection, PlattCorrection
from adaptive_fusion.dma import DynamicModelAveraging
from adaptive_fusion.fusion import EqualWeights
from adaptive_fusion.prequential import run
from adaptive_fusion.real_check import recent_class_share
from adaptive_fusion.reference_methods import past_class_share
from adaptive_fusion.split import Periods
from adaptive_fusion.stream import Stream, batch_slices, iter_batches

CONFIG = Config(seed=0, batch_size=1)


def make(P, y, sizes):
    P = np.array(P, dtype=float)
    return Stream(P=P, y=y, X=np.zeros((len(P), 1)), batch_sizes=sizes)


# --- Stream and periods ---


def test_batches_have_the_given_sizes_and_keep_the_order():
    P = np.linspace(0, 1, 7)[:, None]
    stream = make(P, [0, 1, 0, 1, 1, 0, 1], (2, 4, 1))
    batches = list(iter_batches(stream, 50))
    assert [len(batch.y) for batch in batches] == [2, 4, 1]
    np.testing.assert_array_equal(np.concatenate([batch.P for batch in batches]), P)
    assert batch_slices(stream, 50) == [slice(0, 2), slice(2, 6), slice(6, 7)]


@pytest.mark.parametrize("sizes", [(2, 4), (7, 0), (8, -1), ()])
def test_wrong_sizes_are_rejected(sizes):
    with pytest.raises(ValueError, match="batch_sizes must be positive and add up to 7"):
        make(np.zeros((7, 1)), np.zeros(7), sizes)


def test_periods_follow_the_starts_of_the_batches():
    # Batches of 5, 7, 6, 9, 5 and 8 rows. Batch 0 has no history.
    starts = (0, 5, 12, 18, 27, 32)
    periods = Periods(40, 5, 2, 3, 5, first_training_batch=1, batch_starts=starts)
    assert periods.training == slice(5, 18)
    assert periods.fitting == slice(5, 12)
    assert periods.validation == slice(12, 18)
    assert periods.tuning == slice(18, 32)
    assert periods.test == slice(32, 40)
    assert periods.after_training == slice(18, 40)
    assert periods.stream_batch_sizes == (9, 5, 8)
    assert periods.stream_batch(5) == 2
    with pytest.raises(ValueError, match="holds batches 3-5 of the full data"):
        periods.stream_batch(6)


def test_the_last_batches_of_different_sizes_are_left_out_when_labels_are_late():
    starts = (0, 5, 12, 18, 27, 32)
    periods = Periods(40, 5, 1, 4, 6, label_delay=2, batch_starts=starts)
    assert periods.training == slice(0, 12)
    assert periods.validation == slice(5, 12)
    assert periods.after_training == slice(27, 40)
    assert periods.test == slice(40, 40)  # the data end with the tuning period


def test_equal_sizes_written_down_change_nothing():
    plain = make_stream()
    sizes = (5,) * 7 + (3,)
    same = Stream(P=plain.P, y=plain.y, X=plain.X, batch_sizes=sizes)
    config = Config(seed=0, batch_size=5)
    for method in (ConstantStep(2, 0.2), DynamicModelAveraging(0.9, True)):
        first, second = (run(s, method, PlattCorrection(3), config) for s in (plain, same))
        np.testing.assert_array_equal(first.corrected, second.corrected)
        np.testing.assert_array_equal(first.weights, second.weights)


@pytest.mark.parametrize("starts", [(1, 5), (0, 5, 5), (0, 10)])
def test_wrong_starts_are_rejected(starts):
    with pytest.raises(ValueError, match="batch_starts must begin with 0"):
        Periods(10, 5, 0, 1, 2, batch_starts=starts)


# --- Hand examples ---


def test_correction_counts_every_row_once():
    # Batches of 100 and 300 rows hold 100 and 220 labels 1, together 320 of 400. This is the
    # example from METHOD.md: d = 1.3651. The mean of the two shares would be 0.867 and not 0.8.
    y = np.repeat([1, 1, 0, 0], [100, 220, 80, 1])
    correction = PlattCorrection(2)
    run(make(np.full((401, 1), 0.5), y, (100, 300, 1)), EqualWeights(), correction, CONFIG)
    a, d = correction.fitted[1]
    assert a == pytest.approx(1)
    assert d == pytest.approx(1.3651, abs=1e-4)


def test_constant_step_counts_every_row_once():
    # All labels are 0, so the errors are the forecasts themselves.
    P = [[0.6, 0.2], [0.5, 0.7], [0.3, 0.1], [0.2, 0.6], [0.5, 0.5]]
    stream = make(P, [0] * 5, (1, 3, 1))
    weights = run(stream, ConstantStep(2, 0.2), NoCorrection(), CONFIG).weights
    # After the first batch: R11 = 0.36, R22 = 0.04, R12 = 0.12. If weights could be negative, the
    # best one would be (0.04 - 0.12) / (0.36 + 0.04 - 0.24) = -0.5.
    # The step goes to 0.5 + 0.2 * (-0.5 - 0.5) = 0.3.
    # After the second batch the four rows are the example from METHOD.md with the best weight 0.7,
    # and 0.3 + 0.2 * (0.7 - 0.3) = 0.38. A mean of the two batch matrices would give another one.
    np.testing.assert_allclose(weights, [[0.5, 0.5], [0.3, 0.7], [0.38, 0.62]], atol=1e-12)


def test_dma_multiplies_the_likelihoods_of_all_rows_of_a_batch():
    P = [[0.8, 0.6], [0.8, 0.6], [0.5, 0.25], [0.5, 0.5]]
    stream = make(P, [1, 1, 1, 0], (1, 2, 1))
    weights = run(stream, DynamicModelAveraging(1, False), NoCorrection(), CONFIG).weights
    # Batch of one row: 0.5 * 0.8 and 0.5 * 0.6, that is 4/7 and 3/7. Then 0.0005 is added.
    first = [(4 / 7 + 0.0005) / 1.001, (3 / 7 + 0.0005) / 1.001]
    np.testing.assert_allclose(weights[1], first, atol=1e-12)
    # Batch of two rows: the likelihoods are 0.8 * 0.5 = 0.4 and 0.6 * 0.25 = 0.15.
    products = [first[0] * 0.4, first[1] * 0.15]
    second = [(value / sum(products) + 0.0005) / 1.001 for value in products]
    np.testing.assert_allclose(weights[2], second, atol=1e-12)


@pytest.mark.parametrize(
    ("label_delay", "expected"),
    [
        # Ones in the batches: 1 of 2, 3 of 4, 0 of 1. The window holds two batches, so batch 2 is
        # predicted with 4 of 6 and batch 3 with 3 of 5. A mean of batch means would give 0.625.
        (0, [0.25, 1 / 2, 4 / 6, 3 / 5]),
        (1, [0.25, 0.25, 1 / 2, 4 / 6]),
        (3, [0.25] * 4),
    ],
)
def test_recent_class_share_matches_hand_calculation(label_delay, expected):
    stream = make(np.zeros((10, 1)), [1, 0, 1, 1, 1, 0, 0, 1, 0, 0], (2, 4, 1, 3))
    config = Config(seed=0, batch_size=1, label_delay=label_delay)
    found = recent_class_share(stream, 0.25, config, window=2)
    np.testing.assert_allclose(found, np.repeat(expected, [2, 4, 1, 3]))


def test_recent_class_share_needs_a_window():
    with pytest.raises(ValueError, match="window must be at least 1"):
        recent_class_share(make([[0.5]], [1], (1,)), 0.5, CONFIG, window=0)


def test_past_class_share_counts_every_row_once():
    stream = make(np.full((6, 1), 0.5), [1, 0, 0, 0, 1, 1], (1, 3, 2))
    # Training labels: one 1 out of two. Then 2 of 3, and after the batch of three rows 2 of 6.
    expected = [1 / 2, 2 / 3, 2 / 3, 2 / 3, 2 / 6, 2 / 6]
    np.testing.assert_allclose(past_class_share(stream, [0, 1], CONFIG), expected)
