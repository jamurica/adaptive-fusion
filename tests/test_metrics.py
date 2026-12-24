import numpy as np
import pytest

from adaptive_fusion.metrics import accuracy, brier_score, excess_error, log_loss, weight_variation


def test_brier_score_matches_hand_calculation():
    # (0.6 - 1)^2 = 0.16 and (0.4 - 0)^2 = 0.16
    assert brier_score([0.6, 0.4], [1, 0]) == pytest.approx(0.16)


def test_accuracy_matches_hand_calculation():
    # Exactly 0.5 counts as a prediction of class 0.
    assert accuracy([0.6, 0.4, 0.5, 0.9], [1, 0, 1, 0]) == 0.5


def test_brier_score_range():
    assert brier_score([1.0, 0.0], [1, 0]) == 0.0
    assert brier_score([0.0, 1.0], [1, 0]) == 1.0


@pytest.mark.parametrize(
    ("p", "y", "message"),
    [
        ([0.5, 0.5], [1], "equal length"),
        ([[0.5], [0.5]], [1, 0], "equal length"),
        ([], [], "non-empty"),
        ([0.5, 1.5], [1, 0], "outside"),
        ([0.5, 0.5], [1, 3], "only labels 0 and 1"),
    ],
)
@pytest.mark.parametrize("metric", [accuracy, brier_score, log_loss])
def test_invalid_predictions_and_labels_are_rejected(metric, p, y, message):
    with pytest.raises(ValueError, match=message):
        metric(p, y)


def test_log_loss_matches_hand_calculation():
    # -ln(0.8) = 0.2231 and -ln(1 - 0.4) = 0.5108, so the mean is 0.3670
    assert log_loss([0.8, 0.4], [1, 0]) == pytest.approx(0.3670, abs=5e-5)


def test_log_loss_of_a_certain_and_wrong_prediction_is_limited():
    # The prediction is clipped to 0.001 or 0.999 and -ln(0.001) = 6.9078
    assert log_loss([0.0], [1]) == pytest.approx(6.9078, abs=5e-5)
    assert log_loss([1.0], [0]) == pytest.approx(6.9078, abs=5e-5)


def test_excess_error_matches_hand_calculation():
    # (0.6 - 0.8)^2 = 0.04 and (0.5 - 0.5)^2 = 0, so the mean is 0.02
    assert excess_error([0.6, 0.5], [0.8, 0.5]) == pytest.approx(0.02)
    assert excess_error([0.8, 0.5], [0.8, 0.5]) == 0.0


@pytest.mark.parametrize(
    ("p_hat", "p", "message"),
    [
        ([0.5, 0.5], [0.5], "p_hat and p must be non-empty vectors of equal length"),
        ([1.5], [0.5], "p_hat contains probabilities outside"),
        ([0.5], [np.nan], "p contains missing"),
    ],
)
def test_excess_error_rejects_invalid_input(p_hat, p, message):
    with pytest.raises(ValueError, match=message):
        excess_error(p_hat, p)


def test_weight_variation_matches_hand_calculation():
    # Changes: (0.3, -0.3), (0, 0) and (-0.8, 0.8). Norms: 0.3 * sqrt(2), 0 and 0.8 * sqrt(2).
    weights = [[0.5, 0.5], [0.8, 0.2], [0.8, 0.2], [0.0, 1.0]]
    assert weight_variation(weights) == pytest.approx(1.1 * np.sqrt(2))


def test_weight_variation_is_zero_without_changes():
    assert weight_variation([[0.5, 0.5]] * 4) == 0.0
    assert weight_variation([[0.5, 0.5]]) == 0.0


def test_weight_variation_rejects_a_single_vector():
    with pytest.raises(ValueError, match="must have shape"):
        weight_variation([0.5, 0.5])
