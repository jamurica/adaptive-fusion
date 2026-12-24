import numpy as np
import pytest

from adaptive_fusion.config import Config
from adaptive_fusion.correction import NoCorrection
from adaptive_fusion.loss_weighting import LossWeighting, inverse_power_weights
from adaptive_fusion.prequential import run
from adaptive_fusion.stream import Stream


def test_weights_match_hand_calculation():
    # (0.20 / 0.16)^10 = 9.3132, so the first weight is 9.3132 / 10.3132.
    weights = inverse_power_weights(np.array([0.16, 0.20]), 10)
    np.testing.assert_allclose(weights, [0.9030, 0.0970], atol=5e-5)


def test_high_powers_and_perfect_models_stay_finite():
    np.testing.assert_allclose(inverse_power_weights(np.array([0.16, 0.2, 0.2]), 5000), [1, 0, 0])
    np.testing.assert_allclose(inverse_power_weights(np.array([0.0, 0.2, 0.0]), 160), [0.5, 0, 0.5])


def test_method_uses_the_mean_loss_of_its_window():
    # Labels are 0, so the Brier Score of a row is p^2. Batches have 2 rows.
    squares = np.array([[0.9, 0.1], [0.9, 0.1], [0.1, 0.3], [0.2, 0.1], [0.2, 0.2], [0.14, 0.2]])
    stream = Stream(P=np.sqrt(np.vstack([squares, squares[:2]])), y=[0] * 8, X=np.zeros((8, 1)))
    result = run(stream, LossWeighting(2, 10), NoCorrection(), Config(seed=0, batch_size=2))
    # Batches 1 and 2 have the mean losses (0.16, 0.20). Batch 0 is too old to matter.
    np.testing.assert_allclose(result.weights[3], [0.9030, 0.0970], atol=5e-5)


@pytest.mark.parametrize(
    ("window", "power", "message"),
    [(0, 20, "window must be at least 1"), (4, 0, "power must be positive")],
)
def test_impossible_settings_are_rejected(window, power, message):
    with pytest.raises(ValueError, match=message):
        LossWeighting(window, power)
