from dataclasses import replace

import numpy as np
import pytest
from helpers import (
    SMALL_DATA,
    SMALL_GRIDS,
    SMALL_SPLIT,
    leaky_train_and_predict,
    train_and_predict,
)
from sklearn.linear_model import LogisticRegression

from adaptive_fusion import base_models
from adaptive_fusion.base_models import (
    MODEL_NAMES,
    build_stream,
    choose_settings,
    fit_models,
    grid_settings,
    make_model,
    model_random_state,
    validation_scores,
)
from adaptive_fusion.config import Config
from adaptive_fusion.correction import NoCorrection
from adaptive_fusion.fusion import EqualWeights
from adaptive_fusion.metrics import brier_score, log_loss
from adaptive_fusion.prequential import run
from adaptive_fusion.split import split_periods
from adaptive_fusion.stream import iter_batches
from adaptive_fusion.synthetic import SCENARIOS, generate

# The small MLP has only 50 iterations to keep the tests fast, so it is expected not to finish.
pytestmark = pytest.mark.filterwarnings("ignore::sklearn.exceptions.ConvergenceWarning")

SEED = 7
PERIODS = split_periods(400, 10, SMALL_SPLIT)
CHOSEN = {name: grid_settings(SMALL_GRIDS, name)[-1] for name in MODEL_NAMES}


@pytest.fixture(scope="module")
def data():
    return generate("no_drift", SMALL_DATA, SEED)


@pytest.fixture(scope="module")
def models(data):
    return fit_models(data.X, data.y, data.model_columns, PERIODS, CHOSEN, SEED)


# --- Leakage ---


def check_no_leakage(train_function, data, periods=PERIODS, first_changed=160):
    """Change all X and y from one row on: nothing that was learned may change.

    Without a delay of the labels this is the first row after the training period.
    """
    probe = np.random.default_rng(1).normal(size=(50, 5))
    X, y = data.X.copy(), data.y.copy()
    X[first_changed:] = 3 * X[first_changed:] + 10
    y[first_changed:] = 1 - y[first_changed:]

    arguments = (data.model_columns, periods, SMALL_GRIDS, SEED, probe)
    scores, chosen, P = train_function(data.X, data.y, *arguments)
    new_scores, new_chosen, new_P = train_function(X, y, *arguments)

    assert new_scores == scores, "validation scores depend on later rows"
    assert new_chosen == chosen, "chosen settings depend on later rows"
    assert np.array_equal(new_P, P), "probabilities depend on later rows"


def test_nothing_learned_depends_on_rows_after_training(data):
    check_no_leakage(train_and_predict, data)


def test_nothing_learned_depends_on_labels_that_are_not_revealed_yet(data):
    # With a delay of 2 batches the labels of batches 14 and 15 are unknown when batch 16, the first
    # one of the Stream, is predicted.
    periods = split_periods(400, 10, SMALL_SPLIT, label_delay=2)
    check_no_leakage(train_and_predict, data, periods, first_changed=140)
    # Batch 13 is known, so it does matter.
    with pytest.raises(AssertionError, match="depend on later rows"):
        check_no_leakage(train_and_predict, data, periods, first_changed=130)
    models = fit_models(data.X, data.y, data.model_columns, periods, CHOSEN, SEED)
    assert len(models.y_training) == 140
    assert len(build_stream(models, data.X, data.y).y) == 240


def test_leakage_check_catches_a_scaler_fitted_on_all_rows(data):
    with pytest.raises(AssertionError, match="probabilities depend on later rows"):
        check_no_leakage(leaky_train_and_predict, data)


def test_settings_are_compared_on_rows_later_than_those_used_for_fitting(monkeypatch):
    fitted, judged = [], []

    class Recorder:
        """A stand-in for a model. Column 0 of X holds the row number."""

        def fit(self, X, y):
            fitted.append(X[:, 0])
            return self

        def predict_proba(self, X):
            judged.append(X[:, 0])
            return np.full((len(X), 2), 0.5)

    monkeypatch.setattr(base_models, "make_model", lambda *arguments: Recorder())
    X, y = np.arange(400.0).reshape(-1, 1), np.arange(400) % 2
    validation_scores(X, y, [0], PERIODS, SMALL_GRIDS, SEED)

    assert (
        len(fitted) == len(judged) == sum(len(grid_settings(SMALL_GRIDS, n)) for n in MODEL_NAMES)
    )
    for fitting_rows, validation_rows in zip(fitted, judged, strict=True):
        np.testing.assert_array_equal(fitting_rows, np.arange(120))
        np.testing.assert_array_equal(validation_rows, np.arange(120, 160))


# --- Choice of settings ---


def test_validation_uses_the_given_measure(data):
    arguments = (data.X, data.y, data.model_columns, PERIODS, SMALL_GRIDS, SEED)
    default, other = validation_scores(*arguments), validation_scores(*arguments, log_loss)
    model = fit_on_first_part(data)
    p = model.predict_proba(data.X[PERIODS.validation][:, :4])[:, 1]
    y = data.y[PERIODS.validation]
    assert default["logistic_regression"][0] == pytest.approx(brier_score(p, y), abs=1e-12)
    assert other["logistic_regression"][0] == pytest.approx(log_loss(p, y), abs=1e-12)


def fit_on_first_part(data):
    settings = grid_settings(SMALL_GRIDS, "logistic_regression")[0]
    model = make_model("logistic_regression", settings, random_state=0)
    return model.fit(data.X[PERIODS.fitting][:, :4], data.y[PERIODS.fitting])


def test_the_lowest_mean_score_wins_and_the_first_one_in_a_tie():
    good_first = {name: [0.10, 0.20] for name in MODEL_NAMES}
    good_second = {name: [0.30, 0.10] for name in MODEL_NAMES}
    first, second = ({n: grid_settings(SMALL_GRIDS, n)[i] for n in MODEL_NAMES} for i in (0, 1))

    assert choose_settings([good_first], SMALL_GRIDS) == first
    # The means are 0.20 and 0.15.
    assert choose_settings([good_first, good_second], SMALL_GRIDS) == second
    assert choose_settings([{name: [0.2, 0.2] for name in MODEL_NAMES}], SMALL_GRIDS) == first


@pytest.mark.parametrize(
    ("name", "settings", "expected"),
    [
        # scikit-learn 1.10 takes alpha = 1 / C.
        ("logistic_regression", {"C": 0.1}, {"alpha": 10}),
        (
            "random_forest",
            {"n_estimators": 7, "min_samples_leaf": 3, "max_features": "sqrt"},
            {"n_estimators": 7, "min_samples_leaf": 3, "max_features": "sqrt"},
        ),
        (
            "random_forest",
            {"n_estimators": 7, "min_samples_leaf": 3, "max_features": "all"},
            {"n_estimators": 7, "min_samples_leaf": 3, "max_features": 1.0},
        ),
        (
            "xgboost",
            {"learning_rate": 0.2, "max_depth": 5, "n_estimators": 11},
            {"learning_rate": 0.2, "max_depth": 5, "n_estimators": 11},
        ),
        (
            "mlp",
            {"neurons": 9, "alpha": 0.3, "max_iter": 70},
            {"hidden_layer_sizes": (9,), "alpha": 0.3, "max_iter": 70},
        ),
    ],
)
def test_settings_from_the_grid_reach_the_model(name, settings, expected):
    model = make_model(name, settings, random_state=5)
    if name in ("logistic_regression", "mlp"):
        model = model[-1]  # the first step is the scaler
    parameters = model.get_params()
    assert {key: parameters[key] for key in expected} == expected
    assert parameters["random_state"] == 5


# --- Matrix P ---


def test_probabilities_have_the_right_shape_range_and_order(data, models):
    P = models.predict(data.X)

    assert P.shape == (400, 4)
    assert np.all((P >= 0) & (P <= 1))
    expected = ("LogisticRegression", "RandomForestClassifier", "XGBClassifier", "MLPClassifier")
    for column, class_name in enumerate(expected):
        model = models.models[column]
        last_step = model[-1] if class_name in ("LogisticRegression", "MLPClassifier") else model
        assert type(last_step).__name__ == class_name
        expected_column = model.predict_proba(data.X[:, :4])[:, 1]
        np.testing.assert_allclose(P[:, column], expected_column, rtol=0, atol=1e-12)


def test_column_0_is_logistic_regression_on_standardised_features(data, models):
    X, y = data.X[:160, :4], data.y[:160]
    mean, deviation = X.mean(axis=0), X.std(axis=0)
    separate = LogisticRegression(alpha=1 / CHOSEN["logistic_regression"]["C"])
    separate.fit((X - mean) / deviation, y)

    expected = separate.predict_proba((data.X[:, :4] - mean) / deviation)[:, 1]
    np.testing.assert_allclose(models.predict(data.X)[:, 0], expected, rtol=0, atol=1e-10)


def test_x5_does_not_change_the_probabilities(data, models):
    X = data.X.copy()
    X[:, 4] = 100 - 5 * X[:, 4]
    again = fit_models(X, data.y, data.model_columns, PERIODS, CHOSEN, SEED)

    np.testing.assert_array_equal(models.predict(X), models.predict(data.X))
    np.testing.assert_array_equal(again.predict(X), models.predict(data.X))
    # The features meant for the models do matter, so the check above is not empty.
    X[:, 3] += 1
    assert not np.array_equal(models.predict(X), models.predict(data.X))


def test_the_same_seed_gives_identical_probabilities(data, models):
    again = fit_models(data.X, data.y, data.model_columns, PERIODS, CHOSEN, SEED)
    np.testing.assert_array_equal(again.predict(data.X), models.predict(data.X))


def test_every_model_and_seed_has_its_own_random_state():
    states = {model_random_state(seed, name) for seed in (1, 2) for name in MODEL_NAMES}
    assert len(states) == 8
    assert all(0 <= state < 2**31 for state in states)


def test_training_labels_with_one_class_are_rejected(data):
    with pytest.raises(ValueError, match="must contain both 0 and 1"):
        fit_models(data.X, np.ones(400), data.model_columns, PERIODS, CHOSEN, SEED)


# --- Stream ---


def test_stream_starts_at_batch_80_and_batch_150_becomes_70():
    n_rows, batch_size = 1000, 5
    periods = split_periods(n_rows, batch_size, SMALL_SPLIT)
    rng = np.random.default_rng(0)
    # The last column holds the row number and is not shown to the models.
    X = np.column_stack([rng.normal(size=(n_rows, 2)), np.arange(n_rows)])
    y = rng.integers(0, 2, size=n_rows)
    stream = build_stream(fit_models(X, y, [0, 1], periods, CHOSEN, SEED), X, y)

    np.testing.assert_array_equal(stream.X, X[400:])
    np.testing.assert_array_equal(stream.y, y[400:])
    batches = list(iter_batches(stream, batch_size))
    assert batches[0].X[0, 2] == 80 * batch_size
    assert periods.stream_batch(150) == 70
    assert batches[periods.stream_batch(150)].X[0, 2] == 150 * batch_size


def test_stream_keeps_x5_and_the_probabilities_of_its_own_rows(data, models):
    stream = build_stream(models, data.X, data.y)
    assert stream.X.shape == (240, 5)
    np.testing.assert_array_equal(stream.X[:, 4], data.X[160:, 4])
    np.testing.assert_allclose(stream.P, models.predict(data.X)[160:], rtol=0, atol=1e-12)


def test_stream_rejects_data_that_do_not_match_the_training_rows(data, models):
    rows = PERIODS.after_training
    with pytest.raises(ValueError, match="must hold all 400 rows"):
        build_stream(models, data.X[rows], data.y[rows])
    with pytest.raises(ValueError, match="do not begin with the rows"):
        build_stream(models, np.roll(data.X, 10, axis=0), np.roll(data.y, 10))
    other = generate("no_drift", SMALL_DATA, SEED + 1)
    with pytest.raises(ValueError, match="do not begin with the rows"):
        build_stream(models, other.X, other.y)
    # A change inside the training period: these models must not be reused for such data.
    early = generate("data_drift", replace(SMALL_DATA, change_batch=5), SEED)
    with pytest.raises(ValueError, match="do not begin with the rows"):
        build_stream(models, early.X, early.y)


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_synthetic_data_go_through_the_whole_loop(models, scenario):
    # One set of models serves all scenarios, because their training periods are identical.
    changed = generate(scenario, SMALL_DATA, SEED)
    stream = build_stream(models, changed.X, changed.y)
    result = run(stream, EqualWeights(), NoCorrection(), Config(seed=SEED, batch_size=10))

    assert result.weights.shape == (24, 4)
    np.testing.assert_allclose(result.fused, stream.P.mean(axis=1), rtol=0, atol=1e-12)
    np.testing.assert_array_equal(result.corrected, result.fused)
