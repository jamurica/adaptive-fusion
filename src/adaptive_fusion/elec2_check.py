"""Run the base models and all fusion methods on the tuning period of Elec2.

Everything is done separately for every version of the features, with its own settings.
The settings are chosen on the same batches on which the errors are reported, so the errors of the
tuned methods are slightly optimistic. Settings chosen on artificial data are shown next to them.

Run: python -m adaptive_fusion.elec2_check
It needs data/elec2.csv and the tables of comparison_check. The test period is only covered by the
integrity checks. After them it is not even read.
"""

import os
import sys
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from functools import cached_property, partial
from pathlib import Path
from typing import NamedTuple

import numpy as np

from adaptive_fusion.base_model_check import (
    CONFIG_PATH,
    SHORT_NAMES,
    _count_unfinished,
    edge_values,
)
from adaptive_fusion.base_models import (
    MODEL_NAMES,
    build_stream,
    choose_settings,
    fit_models,
    grid_settings,
    setting_score,
)
from adaptive_fusion.comparison_check import (
    BOA,
    DMA,
    QP_BAYES,
    QP_BAYES_UNSEEN,
    STACKING,
    STEP,
    TUNED,
    make_method,
    method_keys,
    setting_edges,
    unfinished_lines,
)
from adaptive_fusion.config import (
    Config,
    Elec2Settings,
    FusionSettings,
    MethodGrids,
    ModelGrids,
    SplitSettings,
    load_config,
    load_elec2_settings,
    load_fusion_settings,
    load_method_grids,
    load_model_grids,
    load_split_settings,
)
from adaptive_fusion.constant_step import ConstantStep
from adaptive_fusion.correction import Correction, NoCorrection, PlattCorrection
from adaptive_fusion.elec2_data import (
    DATA_PATH,
    DAY,
    Elec2Data,
    IntegrityError,
    check_integrity,
    elec2_periods,
    load_elec2,
    read_table,
)
from adaptive_fusion.elec2_features import (
    PreviousLabel,
    build_features,
    previous_label_forecasts,
)
from adaptive_fusion.elec2_figures import save_elec2_figures, save_up_share_figure
from adaptive_fusion.fusion import EqualWeights, WeightingMethod
from adaptive_fusion.fusion_check import (
    DELTA_SHARE,
    EQUAL,
    FIXED,
    SHARE,
    WITH,
    WITHOUT,
    Key,
    step_grid,
    write_tables,
)
from adaptive_fusion.metrics import accuracy, brier_score, log_loss, weight_variation
from adaptive_fusion.prequential import run
from adaptive_fusion.reference_methods import FixedOptimisedWeights, SingleModel, past_class_share
from adaptive_fusion.setting_choice import SYNTHETIC_DIR, Choice, choose, synthetic_choices
from adaptive_fusion.stream import Stream

OUTPUT_DIR = Path("results/elec2")

# Methods that also get a calmest setting: the gate will be compared with them.
CALM_METHODS = (STEP, DMA, QP_BAYES, QP_BAYES_UNSEEN, BOA)
# Delta is never smaller than this part of the error of equal weights.
ERROR_DELTA_SHARE = 0.003
SUSPICIOUS_ACCURACY = 0.93  # a model above this value probably sees the current price
LAGS = (1, DAY)

REPEATED, CONDITIONAL = "powtórzona poprzednia etykieta", "P(UP) przy znanej poprzedniej etykiecie"
ACCURATE, CALM = "najdokładniejsze", "najspokojniejsze"
ON_ELEC2, ON_SYNTHETIC, NOT_TUNED = "Elec2", "dane syntetyczne", "bez strojenia"
# Two different single models: one could be chosen before the scored batches, the other could not.
BEFOREHAND, HINDSIGHT = "wybrany z góry", "najlepszy po fakcie"


@dataclass(frozen=True)
class CheckSettings:
    """Everything the check reads from the config file."""

    config: Config  # batch_size is one day
    split: SplitSettings
    model_grids: ModelGrids
    fusion: FusionSettings
    method_grids: MethodGrids
    elec2: Elec2Settings

    @property
    def periods(self):
        return elec2_periods(
            self.elec2, self.split, self.config.label_delay, n_batches=self.elec2.test_batch
        )

    @property
    def n_warmup(self) -> int:
        """Number of tuning batches before the scored ones."""
        return self.elec2.first_scored_batch - self.elec2.tuning_batch

    @property
    def scored(self) -> slice:
        """Scored batches, numbered as in the Stream."""
        return slice(self.n_warmup, self.elec2.test_batch - self.elec2.tuning_batch)

    @property
    def scored_text(self) -> str:
        return f"{self.elec2.first_scored_batch}-{self.elec2.test_batch - 1}"

    @property
    def warmup_text(self) -> str:
        return f"{self.elec2.tuning_batch}-{self.elec2.first_scored_batch - 1}"


def load_check_settings(path: Path) -> CheckSettings:
    return CheckSettings(
        replace(load_config(path), batch_size=DAY),
        load_split_settings(path),
        load_model_grids(path),
        load_fusion_settings(path),
        load_method_grids(path),
        load_elec2_settings(path),
    )


# --- Base models ---


@dataclass(frozen=True, eq=False)
class BaseResult:
    """Frozen base models on the tuning period, and the forecasts that use no models."""

    scores: dict[str, list[float]]  # validation Log Loss of every setting
    chosen: dict[str, dict]
    unfinished: int  # trainings stopped by the limit of iterations
    stream: Stream  # the tuning period only
    previous: PreviousLabel
    class_share: np.ndarray


def run_base_models(
    data: Elec2Data, settings: CheckSettings, version: str, map_function=map
) -> BaseResult:
    """Choose the settings, fit the models on the training period and predict the tuning period.

    version is the name of one list of features.
    """
    periods, seed = settings.periods, settings.config.seed
    if len(data.y) != periods.n_rows:
        raise ValueError(
            f"the data must end with the tuning period, at row {periods.n_rows}, "
            f"got {len(data.y)} rows"
        )
    delay, elec2 = settings.config.label_delay, settings.elec2
    names = elec2.features[version]
    X = build_features(data.price, data.demand, data.y, names, delay, elec2.price_constant)
    columns = tuple(range(X.shape[1]))

    grids = settings.model_grids
    pairs = [(name, values) for name in MODEL_NAMES for values in grid_settings(grids, name)]
    score = partial(_score_pair, X=X, y=data.y, columns=columns, periods=periods, seed=seed)
    results = list(map_function(partial(_count_unfinished, score), pairs))
    scores = {name: [] for name in MODEL_NAMES}
    for (name, _), (value, _) in zip(pairs, results, strict=True):
        scores[name].append(value)
    chosen = choose_settings([scores], grids)

    def fit(_):
        return fit_models(X, data.y, columns, periods, chosen, seed)

    models, unfinished = _count_unfinished(fit, None)
    stream = build_stream(models, X, data.y)
    return BaseResult(
        scores=scores,
        chosen=chosen,
        unfinished=unfinished + sum(count for _, count in results),
        stream=stream,
        previous=previous_label_forecasts(data.y, periods),
        class_share=past_class_share(stream, models.y_training, settings.config),
    )


def _score_pair(pair: tuple[str, dict], X, y, columns, periods, seed) -> float:
    return setting_score(X, y, columns, periods, *pair, seed, log_loss)


# --- Fusion methods ---


@dataclass(frozen=True, eq=False)
class MethodRun:
    """One method on the tuning period."""

    forecast: np.ndarray  # corrected probability of every row
    weights: np.ndarray | None  # weights used in every batch, None if the method has none
    parameters: np.ndarray | None  # a and d used in every batch, None without a correction
    converged: bool = True  # False if a fit inside the method did not reach its solution


def build_methods(
    settings: CheckSettings,
) -> dict[Key, tuple[WeightingMethod, Correction]]:
    """Return all methods with all their settings.

    The methods that are fitted once learn on the warm-up batches, so they are scored only on later
    data. In comparison_check they learn on the whole tuning period.
    """
    fusion, n_warmup = settings.fusion, settings.n_warmup

    def correction() -> PlattCorrection:
        return PlattCorrection(fusion.correction_window)

    methods = {
        Key(WITH, name): (SingleModel(i), correction()) for i, name in enumerate(SHORT_NAMES)
    }
    methods[Key(WITH, EQUAL)] = EqualWeights(), correction()
    methods[Key(WITH, FIXED)] = FixedOptimisedWeights(n_warmup), correction()
    methods[Key(WITHOUT, EQUAL)] = EqualWeights(), NoCorrection()
    for step in step_grid(fusion):
        methods[Key(WITH, step)] = ConstantStep(*step), correction()
        methods[Key(WITHOUT, step)] = ConstantStep(*step), NoCorrection()
    for name in TUNED:
        if name != STEP:
            for key in method_keys(name, fusion, settings.method_grids):
                methods[key] = make_method(key.method, n_warmup), correction()
    return methods


def _run_method(pair: tuple[WeightingMethod, Correction], stream: Stream, config: Config):
    method, correction = pair
    result = run(stream, method, correction, config)
    parameters = None
    if isinstance(correction, PlattCorrection):
        parameters = used_parameters(correction.fitted, len(result.weights), config.label_delay)
    weights = result.weights if method.has_weights else None
    return MethodRun(result.corrected, weights, parameters, method.converged)


def used_parameters(
    fitted: list[tuple[float, float]], n_batches: int, label_delay: int
) -> np.ndarray:
    """Return a and d used to predict every batch. Before the first fit a = 1 and d = 0."""
    before = [(1.0, 0.0)] * (1 + label_delay)
    return np.array([*before, *fitted][:n_batches])


def block_bootstrap(
    differences: np.ndarray, block: int, samples: int, seed: int
) -> tuple[float, float]:
    """Return an approximate 95% interval for the mean of differences between batches.

    Whole blocks of neighbouring batches are drawn, because their errors are similar. Blocks may
    overlap. The same seed draws the same batches for every method.
    """
    n = len(differences)
    if n < block:
        raise ValueError(f"{n} batches are fewer than one block of {block}")
    starts = np.random.default_rng(seed).integers(0, n - block + 1, size=(samples, -(-n // block)))
    drawn = (starts[:, :, None] + np.arange(block)).reshape(samples, -1)[:, :n]
    low, high = np.quantile(differences[drawn].mean(axis=1), [0.025, 0.975])
    return float(low), float(high)


def margin(gain: float, equal_error: float) -> float:
    """Return delta for real data: the larger part of the gain and of the error of equal weights.

    gain is the error of equal weights minus the error of the best constant step. A very small or
    negative gain would otherwise give a margin close to zero.
    """
    return max(DELTA_SHARE * gain, ERROR_DELTA_SHARE * equal_error)


def change_helped(gain: tuple[float, float, float]) -> bool:
    """Say if the constant step beats fixed weights: the mean and the whole interval are below 0."""
    mean, _, high = gain
    return mean < 0 and high < 0


class Row(NamedTuple):
    """One row of the main table."""

    method: str
    choice: str  # the most accurate setting, the calmest one, or none
    source: str  # the data on which the setting was chosen
    key: Key


@dataclass(frozen=True, eq=False)
class Elec2Result:
    """Everything the tables and figures of one version of the features need."""

    version: str
    settings: CheckSettings
    base: BaseResult
    runs: dict[Key, MethodRun]
    synthetic: dict[str, tuple[Key, Key | None]]  # most accurate and calmest

    @property
    def rows(self) -> slice:
        """Scored rows of the Stream."""
        batches = self.settings.scored
        return slice(batches.start * DAY, batches.stop * DAY)

    def scores(self, p: np.ndarray) -> list[float]:
        """Return Brier Score, Log Loss and accuracy on the scored batches."""
        y = self.base.stream.y[self.rows]
        return [measure(p[self.rows], y) for measure in (brier_score, log_loss, accuracy)]

    def error(self, key: Key) -> float:
        return self.scores(self.runs[key].forecast)[0]

    def batch_errors(self, key: Key) -> np.ndarray:
        """Return the Brier Score of every batch of the tuning period."""
        errors = (self.runs[key].forecast - self.base.stream.y) ** 2
        return errors.reshape(-1, DAY).mean(axis=1)

    def movement(self, key: Key) -> float:
        weights = self.runs[key].weights
        return np.nan if weights is None else weight_variation(weights[self.settings.scored])

    def keys(self, name: str) -> list[Key]:
        return method_keys(name, self.settings.fusion, self.settings.method_grids)

    @cached_property
    def gain(self) -> float:
        """Error of equal weights minus the smallest error of the constant step."""
        return self.error(Key(WITH, EQUAL)) - min(self.error(key) for key in self.keys(STEP))

    @property
    def delta(self) -> float:
        """The provisional margin, calculated from full numbers."""
        return margin(self.gain, self.error(Key(WITH, EQUAL)))

    @cached_property
    def choices(self) -> dict[str, Choice]:
        """Return the settings chosen on Elec2, from full numbers and not from the tables."""
        choices = {}
        for name in TUNED:
            errors = [self.error(key) for key in self.keys(name)]
            # The calmest setting of stacking is not used, because it has no weights.
            movements = [0.0 if name == STACKING else self.movement(k) for k in self.keys(name)]
            choices[name] = choose(errors, movements, self.delta)
        return choices

    @property
    def step(self) -> Key:
        """The most accurate constant step: the reference of all differences."""
        return self.keys(STEP)[self.choices[STEP].accurate]

    @property
    def chosen_beforehand(self) -> str:
        """The single model with the smallest validation Log Loss, known in advance."""
        best = min(MODEL_NAMES, key=lambda name: min(self.base.scores[name]))
        return SHORT_NAMES[MODEL_NAMES.index(best)]

    @property
    def best_in_hindsight(self) -> str:
        """The single model with the smallest error, with correction, on the scored batches."""
        return min(SHORT_NAMES, key=lambda name: self.error(Key(WITH, name)))

    def single_role(self, name: str) -> str:
        """Say which of the two single models this is. It may be both or none of them."""
        roles = ((BEFOREHAND, self.chosen_beforehand), (HINDSIGHT, self.best_in_hindsight))
        return ", ".join(role for role, model in roles if model == name) or "-"

    @cached_property
    def main_rows(self) -> list[Row]:
        rows = []
        for name in TUNED:
            keys, choice = self.keys(name), self.choices[name]
            accurate, calm = self.synthetic[name]
            rows.append(Row(name, ACCURATE, ON_ELEC2, keys[choice.accurate]))
            if name in CALM_METHODS:
                rows.append(Row(name, CALM, ON_ELEC2, keys[choice.calm]))
            rows.append(Row(name, ACCURATE, ON_SYNTHETIC, accurate))
            if calm is not None:
                rows.append(Row(name, CALM, ON_SYNTHETIC, calm))
        for name in (EQUAL, FIXED, *SHORT_NAMES):
            rows.append(Row(name, self.single_role(name), NOT_TUNED, Key(WITH, name)))
        return rows

    def difference(self, key: Key, reference: Key | None = None) -> tuple[float, float, float]:
        """Return the mean difference between two errors and its approximate 95% interval.

        The reference is the most accurate constant step, unless another one is given.
        """
        batches, elec2 = self.settings.scored, self.settings.elec2
        values = (self.batch_errors(key) - self.batch_errors(reference or self.step))[batches]
        interval = block_bootstrap(
            values, elec2.bootstrap_block, elec2.bootstrap_samples, self.settings.config.seed
        )
        return float(values.mean()), *interval

    @property
    def gain_from_change(self) -> tuple[float, float, float]:
        """Compare the best constant step with fixed optimised weights. Minus: change helped."""
        return self.difference(self.step, Key(WITH, FIXED))

    @property
    def change_was_needed(self) -> bool:
        """Changing weights was needed if the whole interval of the difference is below zero."""
        return change_helped(self.gain_from_change)

    def edges(self, row: Row) -> list[str]:
        """Return the parameters of a tuned setting that lie at the edge of the grid."""
        if row.method not in TUNED:
            return []
        settings = self.settings
        return setting_edges(row.method, row.key.method, settings.fusion, settings.method_grids)

    @property
    def autocorrelations(self) -> dict[str, list[float]]:
        """Return the correlation of each model's forecasts with those LAGS rows earlier."""
        columns = zip(SHORT_NAMES, self.base.stream.P.T, strict=True)
        return {
            name: [float(np.corrcoef(p[lag:], p[:-lag])[0, 1]) for lag in LAGS]
            for name, p in columns
        }


def run_check(
    data: Elec2Data,
    settings: CheckSettings,
    synthetic: dict[str, tuple[str, str | None]],
    workers: int = 1,
    report: Callable[[str], None] = lambda text: None,
) -> dict[str, Elec2Result]:
    """Run everything for every version of the features. data must not contain the test period.

    synthetic holds the names of the settings chosen on artificial data. The number of processes
    does not affect the result.
    """

    def run_versions(map_function) -> dict[str, Elec2Result]:
        return {
            version: _run_version(data, settings, version, synthetic, map_function, report)
            for version in settings.elec2.features
        }

    if workers == 1:
        return run_versions(map)
    with ProcessPoolExecutor(workers) as pool:
        return run_versions(pool.map)


def _run_version(
    data, settings: CheckSettings, version: str, synthetic, map_function, report
) -> Elec2Result:
    base = run_base_models(data, settings, version, map_function)
    report(f"Cechy {version}: modele bazowe gotowe, teraz metody fuzji.")
    return run_fusion(base, settings, version, synthetic, map_function)


def run_fusion(
    base: BaseResult, settings: CheckSettings, version: str, synthetic, map_function=map
) -> Elec2Result:
    """Run all fusion methods on the forecasts of base models that are ready."""
    methods = build_methods(settings)
    function = partial(_run_method, stream=base.stream, config=settings.config)
    runs = dict(zip(methods, map_function(function, methods.values()), strict=True))
    by_name = {str(key.method): key for key in methods if key.correction == WITH}
    found = {
        name: (by_name[accurate], None if calm is None else by_name[calm])
        for name, (accurate, calm) in synthetic.items()
    }
    return Elec2Result(version, settings, base, runs, found)


# --- Output ---

SCORE_COLUMNS = ("Brier Score", "Log Loss", "trafność przy progu 0,5")


def _learning(name: str, settings: CheckSettings) -> str:
    if name in (FIXED, STACKING):
        return f"raz, na paczkach {settings.warmup_text}"
    return "nie uczy się" if name in (EQUAL, *SHORT_NAMES) else "po każdej paczce"


def _note(source: str, settings: CheckSettings) -> str:
    return {
        ON_ELEC2: f"wybrane i ocenione na tych samych paczkach {settings.scored_text}, "
        "więc błąd jest lekko zaniżony",
        ON_SYNTHETIC: "nie było dobierane na Elec2",
        NOT_TUNED: "nie ma strojonych ustawień",
    }[source]


def base_rows(result: Elec2Result) -> list[list]:
    """Return the errors of the models without the correction, and of the reference points."""
    base = result.base
    rows = [[name, *result.scores(p)] for name, p in zip(SHORT_NAMES, base.stream.P.T, strict=True)]
    # A repeated label is no probability, so only its accuracy makes sense.
    rows.append([REPEATED, "", "", result.scores(base.previous.repeated)[2]])
    rows.append([CONDITIONAL, *result.scores(base.previous.probability)])
    rows.append([SHARE, *result.scores(base.class_share)])
    return rows


def correction_rows(result: Elec2Result) -> list[list]:
    """Compare equal weights and the constant step, in one setting, with and without correction."""
    rows = []
    for method in (EQUAL, result.step.method):
        for correction in (WITHOUT, WITH):
            key = Key(correction, method)
            rows.append([str(method), correction, *result.scores(result.runs[key].forecast)])
            rows[-1].append(result.movement(key))
    return rows


def save_tables(result: Elec2Result, output_dir: Path) -> list[Path]:
    """Save the results as CSV files with Polish headers. The numbers are rounded only here."""
    settings, base = result.settings, result.base
    main_rows = []
    for row in result.main_rows:
        forecast = result.runs[row.key].forecast
        main_rows.append([row.method, row.choice, row.source, str(row.key.method)])
        main_rows[-1] += [*result.scores(forecast), result.movement(row.key)]
        main_rows[-1] += result.difference(row.key)
        main_rows[-1] += [", ".join(result.edges(row)), _learning(row.method, settings)]
        main_rows[-1].append(_note(row.source, settings))
    grid_rows = [
        [
            name,
            str(key.method),
            *result.scores(result.runs[key].forecast),
            result.movement(key),
            "" if result.runs[key].converged else "nie",
            "tak" if i == result.choices[name].accurate else "",
            "tak" if name in CALM_METHODS and i == result.choices[name].calm else "",
        ]
        for name in TUNED
        for i, key in enumerate(result.keys(name))
    ]
    model_rows = [
        [
            short,
            ", ".join(f"{k}={v}" for k, v in values.items()),
            score,
            "tak" if values == base.chosen[name] else "",
        ]
        for name, short in zip(MODEL_NAMES, SHORT_NAMES, strict=True)
        for values, score in zip(
            grid_settings(settings.model_grids, name), base.scores[name], strict=True
        )
    ]
    parameters = [result.runs[key].parameters for key in (Key(WITH, EQUAL), result.step)]
    parameter_rows = [
        [settings.elec2.tuning_batch + i, *map(float, values)]
        for i, values in enumerate(np.hstack(parameters))
    ]
    tables = {
        "base_models.csv": (["prognoza bez korekty", *SCORE_COLUMNS], base_rows(result)),
        "base_model_settings.csv": (
            ["model", "ustawienie", "Log Loss na walidacji", "wybrane"],
            model_rows,
        ),
        "main.csv": (
            [
                "metoda",
                "ustawienie wybrane jako",
                "wybrane na",
                "ustawienie",
                *SCORE_COLUMNS,
                "ruch wag",
                "różnica Brier Score względem stałego kroku",
                "przybliżony przedział 95%, od",
                "przybliżony przedział 95%, do",
                "na brzegu siatki",
                "kiedy się uczy",
                "uwaga",
            ],
            main_rows,
        ),
        "all_settings.csv": (
            ["metoda", "ustawienie", *SCORE_COLUMNS, "ruch wag", "zbieżne", ACCURATE, CALM],
            grid_rows,
        ),
        "correction.csv": (
            ["metoda", "korekta", *SCORE_COLUMNS, "ruch wag"],
            correction_rows(result),
        ),
        "change_needed.csv": (
            [
                "najlepszy stały krok",
                "Brier Score stałego kroku",
                "Brier Score stałych zoptymalizowanych wag",
                "różnica",
                "przybliżony przedział 95%, od",
                "przybliżony przedział 95%, do",
                "czy zmienianie wag było potrzebne",
                "delta",
            ],
            [
                [
                    str(result.step.method),
                    result.error(result.step),
                    result.error(Key(WITH, FIXED)),
                    *result.gain_from_change,
                    "tak" if result.change_was_needed else "nie",
                    f"{result.delta:.7f}",
                ]
            ],
        ),
        "correction_parameters.csv": (
            ["paczka", "a, równe wagi", "d, równe wagi", "a, stały krok", "d, stały krok"],
            parameter_rows,
        ),
        "autocorrelations.csv": (
            ["model", *(f"opóźnienie {lag}" for lag in LAGS)],
            [[name, *values] for name, values in result.autocorrelations.items()],
        ),
    }
    return write_tables(tables, output_dir)


def _number(value, digits: int = 4) -> str:
    if value == "" or np.isnan(value):
        return "-"
    return f"{value:.{digits}f}".replace(".", ",")


def summary(result: Elec2Result) -> str:
    """Return a short report in Polish."""
    settings, base = result.settings, result.base
    lines = [f"=== Cechy {result.version} ===", ""]
    lines.append("Wybrane ustawienia modeli bazowych (najmniejszy Log Loss na walidacji):")
    for name, short in zip(MODEL_NAMES, SHORT_NAMES, strict=True):
        text = ", ".join(f"{k}={v}" for k, v in base.chosen[name].items())
        edges = ", ".join(edge_values(name, base.chosen[name], settings.model_grids)) or "brak"
        lines.append(f"  {short:<4} {text}  (na brzegu siatki: {edges})")
    lines.append(f"Uczenia przerwane limitem iteracji: {base.unfinished}")

    lines += ["", f"Prognozy bez korekty, paczki {settings.scored_text}:"]
    lines.append(f"{'':<42}{'Brier':>9}{'Log Loss':>10}{'trafność':>10}")
    for name, *scores in base_rows(result):
        lines.append(f"{name:<42}" + "".join(f"{_number(s):>9} " for s in scores))
        if name in SHORT_NAMES and scores[2] > SUSPICIOUS_ACCURACY:
            lines.append(
                f"  UWAGA: {name} ma podejrzanie dużą trafność. Sprawdź, czy nie ma wycieku."
            )
    raw = min(base_rows(result)[: len(SHORT_NAMES)], key=lambda row: row[1])[0]
    lines.append(
        f"Pojedynczy model {BEFOREHAND} (Log Loss na walidacji): {result.chosen_beforehand}"
    )
    lines.append(
        f"Pojedynczy model {HINDSIGHT} (Brier Score w części ocenianej): "
        f"{result.best_in_hindsight} z korektą, {raw} bez korekty"
    )
    down, up = base.previous.up_after_down, base.previous.up_after_up
    lines.append(f"P(UP) po DOWN: {_number(down)}, po UP: {_number(up)} (z okresu uczenia)")

    lines += ["", f"Metody fuzji z korektą, paczki {settings.scored_text}."]
    lines.append(
        "Ustawienia z Elec2 wybrano i oceniono na tych samych paczkach, więc ich błędy są lekko "
        "zaniżone.\nUstawienia z danych syntetycznych nie były dobierane na Elec2."
    )
    lines.append(
        f"Stałe zoptymalizowane wagi i stacking uczą się raz, na paczkach {settings.warmup_text}."
    )
    lines.append("Różnica: Brier Score minus stały krok, x 1000, z przybliżonym przedziałem 95%.")
    head = f"{'Brier':>9}{'Log Loss':>10}{'ruch wag':>10}{'różnica':>9}{'od':>8}{'do':>8}"
    lines.append(f"{'ustawienie':<58}{'wybrane na':<18}{'jako':<18}{head}")
    for row in result.main_rows:
        brier, loss, _ = result.scores(result.runs[row.key].forecast)
        values = [_number(1000 * v, 2) for v in result.difference(row.key)]
        numbers = (
            f"{_number(brier):>9}{_number(loss):>10}{_number(result.movement(row.key), 2):>10}"
        )
        numbers += f"{values[0]:>9}{values[1]:>8}{values[2]:>8}"
        lines.append(f"{row.key.method!s:<58}{row.source:<18}{row.choice:<18}{numbers}")
    edges = {}
    for row in result.main_rows:
        if row.source == ON_ELEC2 and result.edges(row):
            edges[str(row.key.method)] = ", ".join(result.edges(row))
    lines.append("Ustawienia wybrane na Elec2, które leżą na brzegu siatki:")
    lines += [f"  {name}: {text}" for name, text in edges.items()] or ["  brak"]
    keys = result.keys(STACKING)
    lines += unfinished_lines({str(k.method): int(not result.runs[k].converged) for k in keys}, 1)
    from_gain = DELTA_SHARE * result.gain >= result.delta
    rule = "2% zysku stałego kroku" if from_gain else "0,3% błędu równych wag"
    lines.append(f"Zysk stałego kroku względem równych wag: {_number(result.gain, 6)}")
    lines.append(f"delta (tymczasowa, {rule}): {_number(result.delta, 7)}")

    mean, low, high = (_number(1000 * value, 2) for value in result.gain_from_change)
    lines += ["", "Czy zmienianie wag było potrzebne? "]
    lines[-1] += "TAK" if result.change_was_needed else "NIE"
    lines.append(
        f"  Najlepszy stały krok minus stałe zoptymalizowane wagi, x 1000: {mean} [{low}; {high}]"
    )

    lines += ["", "Korekta (jedno ustawienie stałego kroku):"]
    for method, correction, brier, loss, _, movement in correction_rows(result):
        numbers = f"Brier {_number(brier)}, Log Loss {_number(loss)}, ruch {_number(movement, 2)}"
        lines.append(f"  {method:<26} korekta: {correction:<4} {numbers}")
    for name, key in ((EQUAL, Key(WITH, EQUAL)), (str(result.step.method), result.step)):
        a, d = result.runs[key].parameters[settings.scored].T
        text = f"a od {a.min():.2f} do {a.max():.2f}, d od {d.min():.2f} do {d.max():.2f}"
        lines.append(f"  {name}: {text}".replace(".", ","))

    lines += ["", "Autokorelacja prognoz w okresie strojenia (opóźnienie 1 i 48 wierszy):"]
    for name, values in result.autocorrelations.items():
        lines.append(f"  {name:<4} " + "  ".join(_number(v, 3) for v in values))
    return "\n".join(lines)


def save_figures(result: Elec2Result, output_dir: Path) -> list[Path]:
    dma = result.keys(DMA)[result.choices[DMA].accurate]
    single = result.best_in_hindsight
    names = {str(key.method): key for key in (result.step, dma)}
    return save_elec2_figures(
        version=result.version,
        errors={
            EQUAL: result.batch_errors(Key(WITH, EQUAL)),
            f"pojedynczy model {HINDSIGHT} ({single})": result.batch_errors(Key(WITH, single)),
            **{name: result.batch_errors(key) for name, key in names.items()},
        },
        weights={name: result.runs[key].weights for name, key in names.items()},
        parameters={
            EQUAL: result.runs[Key(WITH, EQUAL)].parameters,
            str(result.step.method): result.runs[result.step].parameters,
        },
        settings=result.settings.elec2,
        output_dir=output_dir,
    )


def load_synthetic(directory: Path) -> tuple[dict[str, tuple[str, str | None]], list[list]]:
    """Return the names of the settings chosen on artificial data, and a table for the reader."""
    choices, delta = synthetic_choices(CALM_METHODS, STEP, EQUAL, DELTA_SHARE, directory)
    names, table = {}, []
    for method, choice in choices.items():
        names[method] = tuple(row and row["ustawienie"] for row in (choice.accurate, choice.calm))
        for label, row in ((ACCURATE, choice.accurate), (CALM, choice.calm)):
            if row is not None:
                numbers = [
                    value for name, value in row.items() if name not in ("metoda", "ustawienie")
                ]
                table.append([method, label, row["ustawienie"], f"{delta:.7f}", *numbers])
    columns = [name for name in choices[STEP].accurate if name not in ("metoda", "ustawienie")]
    header = ["metoda", "ustawienie wybrane jako", "ustawienie", "delta", *columns]
    return names, [header, *table]


def main(
    config_path: Path = CONFIG_PATH,
    data_path: Path = DATA_PATH,
    synthetic_dir: Path = SYNTHETIC_DIR,
    output_dir: Path = OUTPUT_DIR,
    workers: int | None = None,
) -> dict[str, Elec2Result]:
    """Check the file, run everything, save the tables and figures, and print a summary."""
    start = time.perf_counter()
    if not data_path.exists():
        sys.exit(f"Brakuje pliku {data_path}. Uruchom: python -m adaptive_fusion.elec2_data")
    try:
        check_integrity(read_table(data_path))
    except IntegrityError as error:
        sys.exit(f"Kontrola danych NIE przeszła: {error}")
    settings = load_check_settings(config_path)
    synthetic, synthetic_table = load_synthetic(synthetic_dir)
    data = load_elec2(data_path, settings.elec2)
    # Half of the processors, so that the computer stays usable.
    workers = workers or max(1, (os.cpu_count() or 2) // 2)
    results = run_check(data, settings, synthetic, workers, report=print)
    header, *rows = synthetic_table
    write_tables({"synthetic_settings.csv": (header, rows)}, output_dir)
    save_up_share_figure(data.y.reshape(-1, DAY).mean(axis=1), settings.elec2, output_dir)
    for version, result in results.items():
        save_tables(result, output_dir / version)
        save_figures(result, output_dir / version)
        print(f"\n{summary(result)}")
    print(f"\nTabele i wykresy: {output_dir}")
    seconds = f"{time.perf_counter() - start:.0f}"
    print(f"Czas: {seconds} s (procesy działające równolegle: {workers})")
    return results


if __name__ == "__main__":
    # Output redirected to a file may use an encoding without some Polish letters. Such a letter is
    # then replaced instead of stopping the program.
    sys.stdout.reconfigure(errors="replace")
    main()
