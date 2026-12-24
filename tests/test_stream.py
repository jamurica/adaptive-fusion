import numpy as np
import pytest

from adaptive_fusion.stream import Stream, iter_batches

VALID = {"P": [[0.8, 0.4], [0.2, 0.6]], "y": [1, 0], "X": [[1.0], [2.0]]}


def test_batches_keep_order_and_the_last_one_is_shorter():
    stream = Stream(P=np.linspace(0, 1, 14).reshape(7, 2), y=[0, 1, 0, 1, 1, 0, 1], X=np.eye(7))
    batches = list(iter_batches(stream, 3))

    assert [len(batch.y) for batch in batches] == [3, 3, 1]
    for name in ("P", "y", "X"):
        joined = np.concatenate([getattr(batch, name) for batch in batches])
        np.testing.assert_array_equal(joined, getattr(stream, name))


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"P": [[0.8, 1.2], [0.2, 0.6]]}, r"P contains probabilities outside \[0, 1\]"),
        ({"P": [[0.8, -0.1], [0.2, 0.6]]}, r"P contains probabilities outside \[0, 1\]"),
        ({"P": [[0.8, np.nan], [0.2, 0.6]]}, "P contains missing"),
        ({"P": [0.8, 0.2]}, "P must have shape"),
        ({"P": np.empty((0, 2)), "y": [], "X": np.empty((0, 1))}, "P must have shape"),
        ({"y": [1, 2]}, "only labels 0 and 1"),
        ({"y": [1, np.nan]}, "only labels 0 and 1"),
        ({"y": [1, 0, 1]}, "y must have shape"),
        ({"y": [[1], [0]]}, "y must have shape"),
        ({"X": [[1.0], [np.nan]]}, "X contains missing"),
        ({"X": [[1.0]]}, "X must have shape"),
    ],
)
def test_invalid_data_is_rejected(change, message):
    with pytest.raises(ValueError, match=message):
        Stream(**{**VALID, **change})


def test_invalid_batch_size_is_rejected():
    with pytest.raises(ValueError, match="batch_size must be at least 1"):
        list(iter_batches(Stream(**VALID), 0))


def test_stream_is_read_only_and_independent_of_its_input():
    P = np.array(VALID["P"])
    stream = Stream(P=P, y=VALID["y"], X=VALID["X"])

    P[0, 0] = 0.0
    assert stream.P[0, 0] == 0.8
    for array in (stream.P, stream.y, stream.X):
        with pytest.raises(ValueError, match="read-only"):
            array[0] = 0
