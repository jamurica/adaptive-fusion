import numpy as np
import pytest

from adaptive_fusion.config import SplitSettings
from adaptive_fusion.split import Periods, split_periods

SHARES = SplitSettings(training_share=0.4, tuning_share=0.2, test_share=0.4, validation_share=0.25)


def test_default_settings_give_the_agreed_rows():
    periods = split_periods(10_000, 50, SHARES)

    assert periods.training == slice(0, 4000)
    assert periods.tuning == slice(4000, 6000)
    assert periods.test == slice(6000, 10_000)
    assert periods.after_training == slice(4000, 10_000)
    assert periods.fitting == slice(0, 3000)
    assert periods.validation == slice(3000, 4000)


@pytest.mark.parametrize("n_rows", [10_000, 9_999, 9_951, 9_950, 523])
def test_periods_cover_all_rows_once_and_start_at_batch_boundaries(n_rows):
    periods = split_periods(n_rows, 50, SHARES)
    rows = np.arange(n_rows)

    parts = [periods.training, periods.tuning, periods.test]
    np.testing.assert_array_equal(np.concatenate([rows[part] for part in parts]), rows)
    parts = [periods.fitting, periods.validation, periods.after_training]
    np.testing.assert_array_equal(np.concatenate([rows[part] for part in parts]), rows)
    for part in (periods.validation, periods.tuning, periods.test):
        assert part.start % 50 == 0


def test_validation_rows_come_after_fitting_rows():
    periods = split_periods(523, 50, SHARES)
    rows = np.arange(523)
    assert rows[periods.fitting].max() < rows[periods.validation].min()


def test_batch_numbers_are_translated_to_the_stream():
    periods = split_periods(10_000, 50, SHARES)
    assert periods.stream_batch(80) == 0
    assert periods.stream_batch(150) == 70
    assert periods.stream_batch(199) == 119


@pytest.mark.parametrize("batch", [0, 79, 200])
def test_batches_outside_the_stream_are_rejected(batch):
    with pytest.raises(ValueError, match="is not in the Stream, which holds batches 80-199"):
        split_periods(10_000, 50, SHARES).stream_batch(batch)


@pytest.mark.parametrize(
    ("n_rows", "message"),
    [
        (50, "period is empty: there are only 1 batches"),
        (100, "period is empty"),
        (0, "n_rows and batch_size must be at least 1"),
    ],
)
def test_too_little_data_is_rejected(n_rows, message):
    with pytest.raises(ValueError, match=message):
        split_periods(n_rows, 50, SHARES)


def test_training_may_start_after_the_first_batches():
    periods = Periods(1000, 10, 30, 40, 60, first_training_batch=2)
    assert periods.training == slice(20, 400)
    assert periods.fitting == slice(20, 300)
    assert periods.validation == slice(300, 400)
    assert periods.after_training == slice(400, 1000)


def test_batches_with_unrevealed_labels_are_left_out_of_learning():
    # When batch 80 is predicted, the labels are known only up to batch 77.
    periods = split_periods(10_000, 50, SHARES, label_delay=2)
    assert periods.training == slice(0, 78 * 50)
    assert periods.fitting == slice(0, 60 * 50)
    assert periods.validation == slice(60 * 50, 78 * 50)
    # The other periods start where they started without a delay.
    without = split_periods(10_000, 50, SHARES)
    for name in ("tuning", "test", "after_training"):
        assert getattr(periods, name) == getattr(without, name)


@pytest.mark.parametrize(
    ("label_delay", "message"),
    [
        (20, "no training batches are left for the validation: it starts at batch 60"),
        (-1, "label_delay must not be negative"),
    ],
)
def test_impossible_delay_is_rejected(label_delay, message):
    with pytest.raises(ValueError, match=message):
        split_periods(10_000, 50, SHARES, label_delay=label_delay)
