from functools import partial

import numpy as np
import pytest
from helpers import (
    BATCH_SIZE,
    InverseLossMethod,
    LabelMeanCorrection,
    ProposalMethod,
    make_stream,
    run_in_order,
)

from adaptive_fusion.boa import BernsteinOnlineAggregation
from adaptive_fusion.config import Config
from adaptive_fusion.constant_step import ConstantStep, step_weights
from adaptive_fusion.correction import NoCorrection, PlattCorrection, fit_platt
from adaptive_fusion.dma import DynamicModelAveraging
from adaptive_fusion.fusion import EqualWeights
from adaptive_fusion.history import UnrevealedLabelError
from adaptive_fusion.loss_weighting import LossWeighting
from adaptive_fusion.metrics import brier_score, weight_variation
from adaptive_fusion.prequential import run
from adaptive_fusion.qp_bayes import QPBayes
from adaptive_fusion.reference_methods import FixedOptimisedWeights
from adaptive_fusion.stacking import Stacking
from adaptive_fusion.stream import Stream


def make_config(label_delay=0):
    return Config(seed=0, batch_size=BATCH_SIZE, label_delay=label_delay)


class RecordingMethod(EqualWeights):
    """Equal weights that remember what was known at every update."""

    def start(self, n_models):
        self.calls = []  # pairs: newest processed batch, newest revealed batch
        return super().start(n_models)

    def update(self, previous_weights, history, correction):
        self.calls.append((len(history) - 1, history.newest_revealed))
        return previous_weights


class FixedOutputMethod(EqualWeights):
    """Method that returns the given weights at every update."""

    def __init__(self, output):
        self.output = output

    def update(self, previous_weights, history, correction):
        return self.output


class FixedOutputCorrection(NoCorrection):
    """Correction that returns the given values for every batch."""

    def __init__(self, output):
        self.output = output

    def apply(self, p):
        return self.output


def test_equal_weights_match_hand_calculation():
    stream = Stream(P=[[0.8, 0.4], [0.2, 0.6]], y=[1, 0], X=[[0.0], [0.0]])
    result = run(stream, EqualWeights(), NoCorrection(), Config(seed=0, batch_size=2))

    np.testing.assert_allclose(result.fused, [0.6, 0.4])
    np.testing.assert_allclose(result.corrected, [0.6, 0.4])
    np.testing.assert_array_equal(result.weights, [[0.5, 0.5]])
    assert brier_score(result.corrected, stream.y) == pytest.approx(0.16)


@pytest.mark.parametrize(
    ("label_delay", "expected"),
    [
        (0, [(t, t) for t in range(8)]),
        (2, [(2, 0), (3, 1), (4, 2), (5, 3), (6, 4), (7, 5)]),
        (99, []),
    ],
)
def test_update_is_called_only_after_labels_arrive(label_delay, expected):
    method = RecordingMethod()
    run(make_stream(), method, NoCorrection(), make_config(label_delay))
    assert method.calls == expected


def test_correction_is_refitted_after_the_update_with_the_new_weights():
    events = []

    class LoggedMethod(InverseLossMethod):
        def update(self, previous_weights, history, correction):
            weights = super().update(previous_weights, history, correction)
            events.append(("update", weights.tolist()))
            return weights

    class LoggedCorrection(NoCorrection):
        def refit(self, history, weights):
            events.append(("refit", weights.tolist()))

    result = run(make_stream(), LoggedMethod(), LoggedCorrection(), make_config())

    assert [name for name, _ in events] == ["update", "refit"] * 8
    for t in range(8):
        new_weights = events[2 * t][1]
        assert events[2 * t + 1][1] == new_weights
        if t + 1 < 8:
            assert result.weights[t + 1].tolist() == new_weights


def check_order_of_the_constant_step(run_function):
    """Recalculate the run from the formulas alone and compare it with the loop.

    The weights are chosen with the correction of the previous step, and only then the correction
    is fitted for the new weights.
    """
    stream, step = make_stream(), 0.5
    result = run_function(stream, ConstantStep(2, step), PlattCorrection(3), make_config())

    w, a, d = np.full(3, 1 / 3), 1.0, 0.0
    for t in range(8):
        rows = slice(t * BATCH_SIZE, (t + 1) * BATCH_SIZE)
        q = stream.P[rows] @ w
        c = 1 / (1 + (q / (1 - q)) ** -a * np.exp(-d))
        np.testing.assert_allclose(result.weights[t], w, atol=1e-9, err_msg=f"weights {t}")
        np.testing.assert_allclose(result.corrected[rows], c, atol=1e-9, err_msg=f"output {t}")

        known = slice(max(0, t - 1) * BATCH_SIZE, (t + 1) * BATCH_SIZE)  # the last 2 batches
        P, y = stream.P[known], stream.y[known]
        q0 = P @ w
        c0 = 1 / (1 + (q0 / (1 - q0)) ** -a * np.exp(-d))
        slope = a * c0 * (1 - c0) / (q0 * (1 - q0))
        w = step_weights(slope[:, None] * (P - q0[:, None]) + (c0 - y)[:, None], w, step)
        known = slice(max(0, t - 2) * BATCH_SIZE, (t + 1) * BATCH_SIZE)  # the last 3 batches
        a, d = fit_platt(stream.P[known] @ w, stream.y[known])


def test_weights_use_the_old_correction_and_the_new_one_is_fitted_afterwards():
    check_order_of_the_constant_step(run)
    check_order_of_the_constant_step(partial(run_in_order, steps=("update", "refit")))


@pytest.mark.parametrize("steps", [("refit", "update"), ("refit", "update", "refit")])
def test_order_check_catches_a_correction_fitted_before_the_update(steps):
    with pytest.raises(AssertionError, match="Not equal to tolerance"):
        check_order_of_the_constant_step(partial(run_in_order, steps=steps))


def test_result_has_one_row_per_observation_and_per_batch():
    stream = make_stream()
    result = run(stream, InverseLossMethod(), LabelMeanCorrection(), make_config())

    assert result.fused.shape == result.corrected.shape == stream.y.shape
    assert result.weights.shape == (8, 3)


def test_weight_variation_of_real_runs():
    stream = make_stream()
    equal = run(stream, EqualWeights(), NoCorrection(), make_config())
    adaptive = run(stream, InverseLossMethod(), NoCorrection(), make_config())

    assert weight_variation(equal.weights) == 0.0
    assert weight_variation(adaptive.weights) > 0.0


def test_method_cannot_read_unrevealed_labels_during_a_run():
    class CuriousMethod(EqualWeights):
        def update(self, previous_weights, history, correction):
            history.labels(history.newest_revealed + 1)

    with pytest.raises(UnrevealedLabelError):
        run(make_stream(), CuriousMethod(), NoCorrection(), make_config(label_delay=2))


def test_method_cannot_modify_stream_data():
    class VandalMethod(EqualWeights):
        def update(self, previous_weights, history, correction):
            batch = history.batch(0)
            for array in (batch.P, batch.X, history.labels(0), previous_weights):
                with pytest.raises(ValueError, match="read-only"):
                    array[0] = 0
                # Even a forced write reaches only the copy kept in the history.
                array.setflags(write=True)
                array[0] = 0
                array.setflags(write=False)
            return np.full(3, 1 / 3)

    stream, untouched = make_stream(), make_stream()
    run(stream, VandalMethod(), NoCorrection(), make_config())
    for name in ("P", "y", "X"):
        np.testing.assert_array_equal(getattr(stream, name), getattr(untouched, name))


@pytest.mark.parametrize("label_delay", [0, 2])
@pytest.mark.parametrize(
    ("method_class", "correction_class"),
    [
        (EqualWeights, LabelMeanCorrection),
        (InverseLossMethod, LabelMeanCorrection),
        (ProposalMethod, LabelMeanCorrection),
        (partial(ConstantStep, 2, 0.2), partial(PlattCorrection, 3)),
        (partial(FixedOptimisedWeights, 4), partial(PlattCorrection, 3)),
        (partial(Stacking, 4, "logit", 1), partial(PlattCorrection, 3)),
        (partial(LossWeighting, 2, 5), partial(PlattCorrection, 3)),
        (partial(DynamicModelAveraging, 0.9, True), partial(PlattCorrection, 3)),
        (partial(QPBayes, 0.01, 0.1), partial(PlattCorrection, 3)),
        (partial(BernsteinOnlineAggregation, 0.1, 0.02), partial(PlattCorrection, 3)),
    ],
)
def test_same_objects_give_identical_results_twice(method_class, correction_class, label_delay):
    method, correction = method_class(), correction_class()
    first = run(make_stream(), method, correction, make_config(label_delay))
    first_judgements = getattr(method, "judgements", None)
    second = run(make_stream(), method, correction, make_config(label_delay))

    np.testing.assert_array_equal(first.fused, second.fused)
    np.testing.assert_array_equal(first.corrected, second.corrected)
    np.testing.assert_array_equal(first.weights, second.weights)
    assert getattr(method, "judgements", None) == first_judgements


def test_stateful_method_really_changes_weights():
    # Otherwise the repeatability test above would say little about its state.
    result = run(make_stream(), ProposalMethod(), LabelMeanCorrection(), make_config())
    assert weight_variation(result.weights) > 0.0


def test_invalid_weights_from_a_method_stop_the_run():
    with pytest.raises(ValueError, match="weights must sum to 1"):
        run(make_stream(), FixedOutputMethod([0.5, 0.5, 0.5]), NoCorrection(), make_config())


@pytest.mark.parametrize(
    ("output", "message"),
    [
        (np.full(5, 1.5), "corrected prediction contains probabilities outside"),
        (np.full(5, np.nan), "corrected prediction contains missing"),
        (np.full(4, 0.5), "correction must return shape"),
    ],
)
def test_invalid_corrected_predictions_stop_the_run(output, message):
    with pytest.raises(ValueError, match=message):
        run(make_stream(), EqualWeights(), FixedOutputCorrection(output), make_config())
