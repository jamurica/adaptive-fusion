import numpy as np
import pytest

from adaptive_fusion.history import History, UnrevealedLabelError


def make_history(processed, revealed):
    """Build a history of one-observation batches. Batch i has the feature value i."""
    history = History()
    for i in range(processed):
        history.add(X=[[i]], P=[[0.8, 0.4]], weights=[0.5, 0.5], fused=[0.6], corrected=[0.7])
    for i in range(revealed):
        history.reveal(i, [i % 2])
    return history


def test_batch_holds_everything_the_loop_stored():
    batch = make_history(processed=2, revealed=0).batch(1)

    assert batch.index == 1
    np.testing.assert_array_equal(batch.X, [[1]])
    np.testing.assert_array_equal(batch.P, [[0.8, 0.4]])
    np.testing.assert_array_equal(batch.weights, [0.5, 0.5])
    np.testing.assert_array_equal(batch.fused, [0.6])
    np.testing.assert_array_equal(batch.corrected, [0.7])


def test_unrevealed_labels_raise_an_error():
    history = make_history(processed=4, revealed=2)

    np.testing.assert_array_equal(history.labels(1), [1])
    for index in (2, 3, 4, -1):
        with pytest.raises(UnrevealedLabelError, match="have not been revealed"):
            history.labels(index)
    assert not hasattr(history.batch(2), "y")


@pytest.mark.parametrize(
    ("revealed", "k", "expected"),
    [
        (0, 3, []),
        (1, 3, [0]),
        (3, 3, [0, 1, 2]),
        (5, 3, [2, 3, 4]),
        (5, 1, [4]),
        (5, 99, [0, 1, 2, 3, 4]),
    ],
)
def test_last_revealed_batches(revealed, k, expected):
    # Two processed batches are still waiting for labels and must never be returned.
    history = make_history(processed=revealed + 2, revealed=revealed)

    assert [batch.index for batch in history.last_revealed(k)] == expected
    assert history.newest_revealed == (expected[-1] if expected else None)


def test_invalid_window_is_rejected():
    with pytest.raises(ValueError, match="k must be at least 1"):
        make_history(1, 1).last_revealed(0)


def test_unknown_batch_is_rejected():
    for index in (2, -1):
        with pytest.raises(IndexError, match="has not been processed"):
            make_history(processed=2, revealed=0).batch(index)


@pytest.mark.parametrize(
    ("index", "y", "message"),
    [
        (0, [0], "expected labels of batch 1, got batch 0"),
        (2, [0], "expected labels of batch 1, got batch 2"),
        (1, [0, 1], "labels must have shape"),
    ],
)
def test_labels_must_arrive_in_order_and_match_the_batch(index, y, message):
    with pytest.raises(ValueError, match=message):
        make_history(processed=3, revealed=1).reveal(index, y)


def test_labels_cannot_arrive_before_the_prediction():
    with pytest.raises(ValueError, match="has not been predicted yet"):
        make_history(processed=1, revealed=1).reveal(1, [0])


def test_stored_arrays_are_read_only_copies():
    history = History()
    P = np.array([[0.8, 0.4]])
    history.add(X=[[1.0]], P=P, weights=[0.5, 0.5], fused=[0.6], corrected=[0.6])
    history.reveal(0, [1])

    P[0, 0] = 0.0
    batch = history.batch(0)
    assert batch.P[0, 0] == 0.8
    arrays = (batch.X, batch.P, batch.weights, batch.fused, batch.corrected, history.labels(0))
    for array in arrays:
        assert array.base is None  # a copy, so the original data cannot be reached through it
        with pytest.raises(ValueError, match="read-only"):
            array[0] = 0
