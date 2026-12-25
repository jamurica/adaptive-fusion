"""Calculate selected results again and compare them with numbers written in this file.

A change of any step, from the data to the errors, stops these tests, even if every step still
passes its own test. The numbers come from commit d45ab49. The audit of that commit calculated the
same methods again with separate code. Replace the numbers only when a change of the results is
intended, and say so in the commit.

The same kind of test for the whole Elec2 check is at the end of test_elec2_check.py.
"""

from pathlib import Path

import pytest

from adaptive_fusion.base_model_check import CONFIG_PATH, load_settings
from adaptive_fusion.base_models import build_stream, fit_models
from adaptive_fusion.comparison_check import build_all_methods
from adaptive_fusion.config import load_fusion_settings, load_method_grids
from adaptive_fusion.metrics import excess_error, weight_variation
from adaptive_fusion.prequential import run
from adaptive_fusion.synthetic import generate

CONFIG = Path(__file__).parents[1] / CONFIG_PATH

# Artificial data in full size.
SEED = 1000
# The settings chosen by base_model_check.
CHOSEN = {
    "logistic_regression": {"C": 1},
    "random_forest": {"n_estimators": 300, "min_samples_leaf": 5, "max_features": "sqrt"},
    "xgboost": {"learning_rate": 0.05, "max_depth": 4, "n_estimators": 300},
    "mlp": {"neurons": 32, "alpha": 1, "max_iter": 1000},
}
# Excess error in batches 120-199 and movement of the weights. Stacking has no weights.
SYNTHETIC = {
    "concept_partial": {
        "stały krok 10%, okno 2": (0.0023416064, 5.5443138961),
        "stacking: wejście logity, C 0,01": (0.0041921098, None),
        "ważenie według straty: okno 8, potęga 80": (0.0037457376, 13.0834703252),
        "DMA: zapominanie 0,9, przełączanie nie": (0.0038022068, 12.6307870458),
        "QP-Bayes: r 0,01, s0 0,1": (0.0023322306, 9.7733342576),
        "QP-Bayes, wagi nie widzą korekty: r 0,01, s0 0,1": (0.0023132220, 9.4087509871),
        "BOA: zapominanie 0,05, stały udział 0,02": (0.0024879090, 5.9577810963),
        "równe wagi": (0.0050712723, 0),
        "stałe zoptymalizowane wagi": (0.0046530203, 0),
    },
    "class_share": {
        "stały krok 10%, okno 2": (0.0057184425, 5.6037568968),
        "stacking: wejście logity, C 0,01": (0.0060083262, None),
        "ważenie według straty: okno 8, potęga 80": (0.0052310456, 4.5789182267),
        "DMA: zapominanie 0,9, przełączanie nie": (0.0050641668, 1.1936650358),
        "QP-Bayes: r 0,01, s0 0,1": (0.0055310918, 8.6984287689),
        "QP-Bayes, wagi nie widzą korekty: r 0,01, s0 0,1": (0.0053612896, 7.8346292808),
        "BOA: zapominanie 0,05, stały udział 0,02": (0.0052142840, 2.7801271044),
        "równe wagi": (0.0092413192, 0),
        "stałe zoptymalizowane wagi": (0.0050533609, 0),
    },
}


@pytest.fixture(scope="module")
def settings():
    return load_settings(CONFIG)


@pytest.fixture(scope="module")
def models(settings):
    data = generate("no_drift", settings.synthetic, SEED)
    return fit_models(data.X, data.y, data.model_columns, settings.periods, CHOSEN, SEED)


@pytest.mark.parametrize("scenario", SYNTHETIC)
def test_results_on_artificial_data_have_not_changed(settings, models, scenario):
    methods = build_all_methods(settings, load_fusion_settings(CONFIG), load_method_grids(CONFIG))
    by_name = {str(key.method): pair for key, pair in methods.items()}
    data = generate(scenario, settings.synthetic, SEED)
    stream = build_stream(models, data.X, data.y)
    # Batches 120-199 of the full data are batches 40-119 of the Stream.
    for name, (error, movement) in SYNTHETIC[scenario].items():
        method, correction = by_name[name]
        calculated = run(stream, method, correction, settings.config)
        scored = excess_error(calculated.corrected[40 * 50 :], data.p[120 * 50 :])
        assert scored == pytest.approx(error, rel=1e-6), name
        assert method.has_weights == (movement is not None)
        if movement is not None:
            moved = weight_variation(calculated.weights[40:120])
            assert moved == pytest.approx(movement, rel=1e-6, abs=1e-12), name
