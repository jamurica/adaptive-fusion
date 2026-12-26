import numpy as np
import pytest
from helpers import BATCH_SIZE, make_stream, reverse_labels_from

from adaptive_fusion.config import Config
from adaptive_fusion.constant_step import ConstantStep
from adaptive_fusion.correction import NoCorrection, PlattCorrection
from adaptive_fusion.fusion import combine
from adaptive_fusion.prequential import run
from adaptive_fusion.reference_methods import (
    FixedOptimisedWeights,
    FrozenAfterWarmup,
    SingleModel,
    past_class_share,
)
from adaptive_fusion.stream import Stream

TUNING = 4  # tuning batches in the small stream, which has 8 batches


def make_config(label_delay=0):
    return Config(seed=0, batch_size=BATCH_SIZE, label_delay=label_delay)


def fixed_weights(stream, label_delay=0):
    method = FixedOptimisedWeights(TUNING)
    return run(stream, method, PlattCorrection(3), make_config(label_delay)).weights


def test_single_model_returns_the_probabilities_of_this_model():
    stream = make_stream()
    result = run(stream, SingleModel(1), NoCorrection(), make_config())
    np.testing.assert_array_equal(result.fused, stream.P[:, 1])
    np.testing.assert_array_equal(result.weights, [[0, 1, 0]] * 8)


@pytest.mark.parametrize("index", [-1, 3])
def test_unknown_model_is_rejected(index):
    with pytest.raises(ValueError, match="there is no model"):
        SingleModel(index).start(3)


@pytest.mark.parametrize("label_delay", [0, 2])
def test_fixed_weights_change_once_after_all_tuning_labels(label_delay):
    weights = fixed_weights(make_stream(), label_delay)
    first = TUNING + label_delay
    np.testing.assert_allclose(weights[:first], 1 / 3)
    assert not np.allclose(weights[first], 1 / 3)
    np.testing.assert_array_equal(weights[first:], np.tile(weights[first], (8 - first, 1)))


def test_fixed_weights_are_the_best_ones_on_the_tuning_batches():
    stream = make_stream()
    rows = slice(0, TUNING * BATCH_SIZE)
    P, y = stream.P[rows], stream.y[rows]
    weights = fixed_weights(stream)[-1]
    error = np.mean((combine(P, weights) - y) ** 2)
    others = np.random.default_rng(0).dirichlet(np.ones(3), size=5000)
    assert error <= np.mean((P @ others.T - y[:, None]) ** 2, axis=0).min()


def test_fixed_weights_do_not_depend_on_later_labels():
    stream = make_stream()
    before = fixed_weights(stream)
    np.testing.assert_array_equal(before, fixed_weights(reverse_labels_from(stream, TUNING)))
    # Labels of the last tuning batch do matter, so the comparison above is not empty.
    assert not np.allclose(before, fixed_weights(reverse_labels_from(stream, TUNING - 1)))


def test_impossible_number_of_tuning_batches_is_rejected():
    with pytest.raises(ValueError, match="n_tuning_batches must be at least 1"):
        FixedOptimisedWeights(0)
    with pytest.raises(ValueError, match="n_batches must be at least 1"):
        FrozenAfterWarmup(ConstantStep(2, 0.5), 0)


@pytest.mark.parametrize("label_delay", [0, 2])
def test_frozen_weights_stop_after_the_warmup_and_the_correction_does_not(label_delay):
    stream, config = make_stream(), make_config(label_delay)
    usual = run(stream, ConstantStep(2, 0.5), PlattCorrection(3), config)
    correction = PlattCorrection(3)
    frozen = run(stream, FrozenAfterWarmup(ConstantStep(2, 0.5), TUNING), correction, config)
    # The labels of the last warm-up batch arrive just before this batch.
    first = TUNING + label_delay
    np.testing.assert_array_equal(frozen.weights[: first + 1], usual.weights[: first + 1])
    np.testing.assert_array_equal(frozen.weights[first:], [frozen.weights[first]] * (8 - first))
    assert not np.array_equal(frozen.weights[-1], usual.weights[-1])
    rows = slice(0, (first + 1) * BATCH_SIZE)
    np.testing.assert_array_equal(frozen.corrected[rows], usual.corrected[rows])
    # One fit of the correction after every batch of labels, and the last ones still differ.
    assert len(correction.fitted) == 8 - label_delay
    assert correction.fitted[-1] != correction.fitted[-2]


@pytest.mark.parametrize(
    ("label_delay", "expected"),
    [
        # Training: 1 of 4. After batch 0 it is 3 of 6, after batch 1 it is 3 of 8.
        (0, [0.25, 0.25, 0.5, 0.5, 0.375]),
        (1, [0.25, 0.25, 0.25, 0.25, 0.5]),
        (2, [0.25] * 5),
    ],
)
def test_past_class_share_matches_hand_calculation(label_delay, expected):
    stream = Stream(P=np.full((5, 1), 0.9), y=[1, 1, 0, 0, 1], X=np.zeros((5, 1)))
    config = Config(seed=0, batch_size=2, label_delay=label_delay)
    np.testing.assert_allclose(past_class_share(stream, [1, 0, 0, 0], config), expected)


def test_past_class_share_needs_training_labels():
    with pytest.raises(ValueError, match="training_labels must not be empty"):
        past_class_share(make_stream(), [], make_config())
