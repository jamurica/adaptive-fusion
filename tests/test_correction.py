import numpy as np

from adaptive_fusion.correction import NoCorrection
from adaptive_fusion.history import History


def test_no_correction_keeps_probabilities_and_has_slope_one():
    p = np.array([0.0, 0.3, 1.0])
    correction = NoCorrection()
    correction.start()

    for _ in range(2):  # refitting must not change anything
        np.testing.assert_array_equal(correction.apply(p), p)
        np.testing.assert_array_equal(correction.derivative(p), [1.0, 1.0, 1.0])
        correction.refit(History(), np.array([1.0]))
