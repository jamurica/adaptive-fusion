import numpy as np
import pytest

from adaptive_fusion.correction import NoCorrection
from adaptive_fusion.fusion import EqualWeights, check_weights, combine
from adaptive_fusion.history import History


def test_combine_matches_hand_calculation():
    P = np.array([[0.8, 0.4], [0.2, 0.6]])
    np.testing.assert_allclose(combine(P, np.array([0.75, 0.25])), [0.7, 0.3])


def test_combine_never_leaves_the_unit_interval():
    # The sum of these weights is slightly above 1, but within the tolerance.
    weights = np.array([0.5, 0.5 + 5e-9])
    check_weights(weights, 2)
    assert combine(np.array([[1.0, 1.0]]), weights)[0] == 1.0


@pytest.mark.parametrize("n_models", [1, 2, 3, 7])
def test_equal_weights_are_valid_and_constant(n_models):
    method = EqualWeights()
    weights = method.start(n_models)

    check_weights(weights, n_models)
    np.testing.assert_array_equal(weights, np.full(n_models, 1 / n_models))
    np.testing.assert_array_equal(method.update(weights, History(), NoCorrection()), weights)


@pytest.mark.parametrize(
    ("weights", "message"),
    [
        ([0.5, np.nan], "missing or infinite"),
        ([0.5, np.inf], "missing or infinite"),
        ([1.1, -0.1], "non-negative"),
        ([0.5, 0.4], "sum to 1"),
        ([0.5, 0.5 + 1e-7], "sum to 1"),
        ([1.0], "must have shape"),
        ([[0.5, 0.5]], "must have shape"),
    ],
)
def test_invalid_weights_are_rejected(weights, message):
    with pytest.raises(ValueError, match=message):
        check_weights(weights, 2)
