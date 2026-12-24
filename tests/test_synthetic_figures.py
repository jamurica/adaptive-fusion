from pathlib import Path

import numpy as np

from adaptive_fusion.synthetic import SCENARIOS, SyntheticData, old_probability
from adaptive_fusion.synthetic_figures import save_figures, summarise

DEFAULT_CONFIG = Path(__file__).parents[1] / "config" / "default.toml"


def test_summary_matches_hand_calculation():
    X = np.array([[1.0, 0, 0, 0, 2.0], [3.0, 0, 0, 0, 4.0], [5.0, 0, 0, 0, 6.0], [7.0, 0, 0, 0, 8]])
    # The relation is unchanged in the first batch and differs by 0.1 in the second one.
    p = old_probability(X) - np.array([0, 0, 0.1, 0.1])
    summary = summarise(SyntheticData("concept_sudden", X, [1, 0, 1, 1], p, 2), batch_size=2)

    np.testing.assert_allclose(summary.mean_x1, [2, 6])
    np.testing.assert_allclose(summary.mean_x5, [3, 7])
    np.testing.assert_allclose(summary.class_share, [0.5, 1])
    np.testing.assert_allclose(summary.relation_change, [0, 0.01], atol=1e-15)


def test_one_figure_is_saved_per_scenario(tmp_path):
    paths = save_figures(DEFAULT_CONFIG, tmp_path / "figures")

    assert [path.name for path in paths] == [f"{scenario}.png" for scenario in SCENARIOS]
    assert all(path.stat().st_size > 0 for path in paths)
