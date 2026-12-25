"""The four base models: choice of settings, fitting, probabilities and the Stream built from them.

The functions take the full data in time order together with the periods, and pick the rows they may
use on their own. Models learn only from the training period and never change afterwards.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import product

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from adaptive_fusion.config import ModelGrids
from adaptive_fusion.metrics import brier_score
from adaptive_fusion.split import Periods
from adaptive_fusion.stream import Stream, frozen_copy

# Order of the columns of P. The names match the fields of ModelGrids.
MODEL_NAMES = ("logistic_regression", "random_forest", "xgboost", "mlp")


@dataclass(frozen=True, eq=False)
class BaseModels:
    """Models fitted on the training period, together with the rows they learned from."""

    models: tuple  # fitted models in the order of MODEL_NAMES
    feature_columns: tuple[int, ...]  # the only columns of X that the models may see
    periods: Periods
    X_training: np.ndarray  # all features of the training rows
    y_training: np.ndarray

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return P: probabilities of class 1, one row per row of X and one column per model."""
        features = np.asarray(X, dtype=float)[:, self.feature_columns]
        return np.column_stack([_probability(model, features) for model in self.models])


def make_model(name: str, settings: dict, random_state: int):
    """Return a new model that has not been fitted yet.

    The scaler is a part of the model, so it always learns from the same rows as the model. One
    thread is used, because the order of adding numbers in many threads may change the last digits.
    """
    if name == "logistic_regression":
        # scikit-learn 1.10 replaced C with alpha = 1 / C. The results are the same.
        model = LogisticRegression(alpha=1 / settings["C"], random_state=random_state)
        return make_pipeline(StandardScaler(), model)
    if name == "random_forest":
        max_features = 1.0 if settings["max_features"] == "all" else settings["max_features"]
        return RandomForestClassifier(
            n_estimators=settings["n_estimators"],
            min_samples_leaf=settings["min_samples_leaf"],
            max_features=max_features,
            n_jobs=1,
            random_state=random_state,
        )
    if name == "xgboost":
        return XGBClassifier(**settings, n_jobs=1, random_state=random_state)
    if name == "mlp":
        # Shuffling changes only the order of the training rows between passes, so it is no leak.
        # Early stopping would set aside a random part of the rows, so it stays off.
        model = MLPClassifier(
            hidden_layer_sizes=(settings["neurons"],),
            alpha=settings["alpha"],
            max_iter=settings["max_iter"],
            shuffle=True,
            early_stopping=False,
            random_state=random_state,
        )
        return make_pipeline(StandardScaler(), model)
    raise ValueError(f"unknown model {name!r}, expected one of: {', '.join(MODEL_NAMES)}")


def model_random_state(seed: int, name: str) -> int:
    """Derive a fixed random_state from the seed, different for every model."""
    sequence = np.random.SeedSequence([seed, MODEL_NAMES.index(name)])
    # Half of the range, so that the number also fits into a signed 32-bit integer.
    return int(sequence.generate_state(1)[0] // 2)


def grid_settings(grids: ModelGrids, name: str) -> list[dict]:
    """Return all combinations of the values in the grid of one model."""
    grid = getattr(grids, name)
    return [dict(zip(grid, values, strict=True)) for values in product(*grid.values())]


def validation_scores(
    X: np.ndarray,
    y: np.ndarray,
    feature_columns: Sequence[int],
    periods: Periods,
    grids: ModelGrids,
    seed: int,
    measure: Callable[[np.ndarray, np.ndarray], float] = brier_score,
) -> dict[str, list[float]]:
    """Return the validation error of every setting, in the order of grid_settings.

    Every model is fitted on the first part of the training period and judged on its last part.
    measure(p, y) is the error, by default the Brier Score.
    """
    return {
        name: [
            setting_score(X, y, feature_columns, periods, name, settings, seed, measure)
            for settings in grid_settings(grids, name)
        ]
        for name in MODEL_NAMES
    }


def setting_score(
    X: np.ndarray,
    y: np.ndarray,
    feature_columns: Sequence[int],
    periods: Periods,
    name: str,
    settings: dict,
    seed: int,
    measure: Callable[[np.ndarray, np.ndarray], float],
) -> float:
    """Return the validation error of one setting of one model, as in validation_scores."""
    X, y = _checked_data(X, y, periods)
    X = X[:, tuple(feature_columns)]
    model = make_model(name, settings, model_random_state(seed, name))
    _fit(model, X[periods.fitting], y[periods.fitting])
    return measure(_probability(model, X[periods.validation]), y[periods.validation])


def choose_settings(scores: Sequence[dict[str, list[float]]], grids: ModelGrids) -> dict[str, dict]:
    """Return the setting of every model with the lowest mean validation score.

    scores holds one result of validation_scores per data set: one for real data, one per seed for
    artificial data. If two settings are equally good, the one that comes first in the grid wins.
    """
    chosen = {}
    for name in MODEL_NAMES:
        means = np.mean([result[name] for result in scores], axis=0)
        chosen[name] = grid_settings(grids, name)[int(np.argmin(means))]
    return chosen


def fit_models(
    X: np.ndarray,
    y: np.ndarray,
    feature_columns: Sequence[int],
    periods: Periods,
    chosen: dict[str, dict],
    seed: int,
) -> BaseModels:
    """Fit every model with its chosen setting on the whole training period.

    When the labels are late, its last batches are left out, see Periods.
    """
    X, y = _checked_data(X, y, periods)
    X_training, y_training = X[periods.training], y[periods.training]
    columns = tuple(feature_columns)
    models = []
    for name in MODEL_NAMES:
        model = make_model(name, chosen[name], model_random_state(seed, name))
        models.append(_fit(model, X_training[:, columns], y_training))
    return BaseModels(
        models=tuple(models),
        feature_columns=columns,
        periods=periods,
        X_training=frozen_copy(X_training),
        y_training=frozen_copy(y_training, dtype=int),
    )


def build_stream(models: BaseModels, X: np.ndarray, y: np.ndarray) -> Stream:
    """Return the Stream of the rows after the training period, with all features.

    X and y are the full data. The boundary comes from the models, not from the caller, and the
    data must begin with exactly the rows the models learned from. This stops training rows from
    entering the Stream, for example when the data are shifted or come from another seed.
    """
    periods = models.periods
    X, y = _checked_data(X, y, periods)
    same_X = np.array_equal(X[periods.training], models.X_training)
    if not same_X or not np.array_equal(y[periods.training], models.y_training):
        raise ValueError("the data do not begin with the rows on which the models were trained")
    rows = periods.after_training
    sizes = periods.stream_batch_sizes
    return Stream(P=models.predict(X[rows]), y=y[rows], X=X[rows], batch_sizes=sizes)


def _checked_data(X, y, periods: Periods) -> tuple[np.ndarray, np.ndarray]:
    X, y = np.asarray(X, dtype=float), np.asarray(y)
    if X.ndim != 2 or len(X) != periods.n_rows or y.shape != (periods.n_rows,):
        raise ValueError(
            f"X and y must hold all {periods.n_rows} rows of the full data, "
            f"got shapes {X.shape} and {y.shape}"
        )
    return X, y


def _fit(model, X: np.ndarray, y: np.ndarray):
    # With one class the models would return a single column instead of two.
    if not np.array_equal(np.unique(y), [0, 1]):
        raise ValueError(f"training labels must contain both 0 and 1, got {np.unique(y)}")
    return model.fit(X, y)


def _probability(model, X: np.ndarray) -> np.ndarray:
    """Return the probability of class 1, which is the second column of predict_proba."""
    return model.predict_proba(X)[:, 1].astype(float)
