import numpy as np
import pytest

from adaptive_fusion.metrics import brier_score, weight_variation


def test_brier_score_matches_hand_calculation():
    # (0.6 - 1)^2 = 0.16 and (0.4 - 0)^2 = 0.16
    assert brier_score([0.6, 0.4], [1, 0]) == pytest.approx(0.16)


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
def test_brier_score_rejects_invalid_input(p, y, message):
    with pytest.raises(ValueError, match=message):
        brier_score(p, y)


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
