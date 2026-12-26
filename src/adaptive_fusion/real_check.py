"""Everything the checks of the real data sets have in common.

All tuned fusion methods and the reference methods are run on the tuning period, the settings are
chosen there, and the results go to tables, figures and a summary. elec2_check, nba_check and
bank_check add the data, the features and the reference forecasts of their data set.

Batches may have different sizes. Every row counts once in the errors, in their differences and in
delta. The movement of the weights is a plain sum over the batches.
"""

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property, partial
from pathlib import Path
from typing import NamedTuple

import numpy as np

from adaptive_fusion.base_model_check import SHORT_NAMES, _count_unfinished, edge_values
from adaptive_fusion.base_models import (
    MODEL_NAMES,
    BaseModels,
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
from adaptive_fusion.config import Config, FusionSettings, MethodGrids, ModelGrids
from adaptive_fusion.constant_step import ConstantStep
from adaptive_fusion.correction import Correction, NoCorrection, PlattCorrection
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
from adaptive_fusion.real_figures import save_real_figures
from adaptive_fusion.reference_methods import (
    FixedOptimisedWeights,
    FrozenAfterWarmup,
    SingleModel,
)
from adaptive_fusion.setting_choice import Choice, choose, synthetic_choices
from adaptive_fusion.split import Periods
from adaptive_fusion.stream import Stream, batch_slices

# Methods that also get a calmest setting: the gate will be compared with them.
CALM_METHODS = (STEP, DMA, QP_BAYES, QP_BAYES_UNSEEN, BOA)
# Delta is never smaller than this part of the error of equal weights.
ERROR_DELTA_SHARE = 0.003

ACCURATE, CALM = "najdokładniejsze", "najspokojniejsze"
ON_SYNTHETIC, NOT_TUNED = "dane syntetyczne", "bez strojenia"
# Two different single models: one could be chosen before the scored batches, the other could not.
BEFOREHAND, HINDSIGHT = "wybrany z góry", "najlepszy po fakcie"


@dataclass(frozen=True)
class RealCheckSettings(ABC):
    """Settings of the check of one data set. Batches are numbered as in its full data."""

    config: Config  # batch_size is the size of a batch, or the smallest one if they differ
    model_grids: ModelGrids
    fusion: FusionSettings
    method_grids: MethodGrids

    name = ""  # of the data set, as shown to the reader
    batch_label = "numer paczki (liczony od 0)"  # below the figures
    error_block = 7  # batches in one point of the error figure

    @property
    @abstractmethod
    def tuning_batch(self) -> int:
        """First batch after the training period."""

    @property
    @abstractmethod
    def first_scored_batch(self) -> int:
        """Earlier tuning batches are a warm-up of the fusion methods."""

    @property
    @abstractmethod
    def test_batch(self) -> int:
        """First batch after the tuning period."""

    @property
    @abstractmethod
    def bootstrap_block(self) -> int:
        """Number of neighbouring batches drawn together."""

    @property
    @abstractmethod
    def bootstrap_samples(self) -> int: ...

    @property
    def borders(self) -> dict[int, str]:
        """Batches marked in the figures with a line, each with a short text."""
        return {}

    @property
    def n_warmup(self) -> int:
        """Number of tuning batches before the scored ones."""
        return self.first_scored_batch - self.tuning_batch

    @property
    def scored(self) -> slice:
        """Scored batches, numbered as in the Stream."""
        return slice(self.n_warmup, self.test_batch - self.tuning_batch)

    @property
    def scored_text(self) -> str:
        return f"{self.first_scored_batch}-{self.test_batch - 1}"

    @property
    def warmup_text(self) -> str:
        return f"{self.tuning_batch}-{self.first_scored_batch - 1}"


# --- Base models ---


@dataclass(frozen=True, eq=False)
class BaseResult:
    """Frozen base models on the tuning period, and the past share of class 1."""

    scores: dict[str, list[float]]  # validation Log Loss of every setting
    chosen: dict[str, dict]
    unfinished: int  # trainings stopped by the limit of iterations
    stream: Stream  # the tuning period only
    class_share: np.ndarray


class FittedModels(NamedTuple):
    scores: dict[str, list[float]]
    chosen: dict[str, dict]
    unfinished: int
    models: BaseModels


def choose_and_fit(
    X: np.ndarray,
    y: np.ndarray,
    periods: Periods,
    settings: RealCheckSettings,
    map_function=map,
    X_choice: np.ndarray | None = None,
) -> FittedModels:
    """Choose the settings of the models by Log Loss, then fit them on the training period.

    X_choice replaces X when the settings are chosen. It is needed if the features learn something
    from the training rows, because then only the rows used for fitting may be known.
    """
    X_choice = X if X_choice is None else X_choice
    grids, seed = settings.model_grids, settings.config.seed
    choice_columns, columns = (tuple(range(values.shape[1])) for values in (X_choice, X))
    pairs = [(name, values) for name in MODEL_NAMES for values in grid_settings(grids, name)]
    score = partial(
        _score_pair, X=X_choice, y=y, columns=choice_columns, periods=periods, seed=seed
    )
    results = list(map_function(partial(_count_unfinished, score), pairs))
    scores = {name: [] for name in MODEL_NAMES}
    for (name, _), (value, _) in zip(pairs, results, strict=True):
        scores[name].append(value)
    chosen = choose_settings([scores], grids)

    def fit(_):
        return fit_models(X, y, columns, periods, chosen, seed)

    models, unfinished = _count_unfinished(fit, None)
    return FittedModels(scores, chosen, unfinished + sum(count for _, count in results), models)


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
    settings: RealCheckSettings,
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
    methods[Key(WITHOUT, FIXED)] = FixedOptimisedWeights(n_warmup), NoCorrection()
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


def recent_class_share(
    stream: Stream, training_share: float, config: Config, window: int
) -> np.ndarray:
    """Forecast every batch with the share of class 1 in the last batches with known labels.

    No model is used. window is the number of these batches, and every row in them counts once.
    Like the correction, the forecast learns only from the Stream. Before the first labels arrive it
    is training_share, the share of class 1 in the training period.
    """
    if window < 1:
        raise ValueError(f"window must be at least 1, got {window}")
    batches = batch_slices(stream, config.batch_size)
    forecast = np.empty(len(stream.y))
    for t, rows in enumerate(batches):
        # Before batch t is predicted, the labels of batches up to t - 1 - label_delay are known.
        end = max(0, t - config.label_delay)
        known = batches[max(0, end - window) : end]
        labels = stream.y[known[0].start : known[-1].stop] if known else None
        forecast[rows] = training_share if labels is None else labels.mean()
    return forecast


def used_parameters(
    fitted: list[tuple[float, float]], n_batches: int, label_delay: int
) -> np.ndarray:
    """Return a and d used to predict every batch. Before the first fit a = 1 and d = 0."""
    before = [(1.0, 0.0)] * (1 + label_delay)
    return np.array([*before, *fitted][:n_batches])


def draw_blocks(n: int, block: int, samples: int, seed: int) -> np.ndarray:
    """Draw n batches in whole blocks of neighbours, samples times. One row is one draw.

    Blocks may overlap. The same seed draws the same batches every time.
    """
    if n < block:
        raise ValueError(f"{n} batches are fewer than one block of {block}")
    starts = np.random.default_rng(seed).integers(0, n - block + 1, size=(samples, -(-n // block)))
    return (starts[:, :, None] + np.arange(block)).reshape(samples, -1)[:, :n]


def interval(values: np.ndarray) -> tuple[float, float]:
    """Return the middle 95% of the values from all draws."""
    low, high = np.quantile(values, [0.025, 0.975])
    return float(low), float(high)


def block_bootstrap(
    differences: np.ndarray, block: int, samples: int, seed: int, sizes: np.ndarray | None = None
) -> tuple[float, float]:
    """Return an approximate 95% interval for the mean of differences between batches.

    Whole blocks of neighbouring batches are drawn, because their errors are similar. The same seed
    draws the same batches for every method. sizes are the numbers of rows: in every draw the summed
    loss is divided by the summed number of rows. Without them all batches count the same.
    """
    drawn = draw_blocks(len(differences), block, samples, seed)
    if sizes is None:
        return interval(differences[drawn].mean(axis=1))
    return interval((differences * sizes)[drawn].sum(axis=1) / sizes[drawn].sum(axis=1))


def seed_bootstrap(
    values: np.ndarray, block: int, samples: int, seed: int, sizes: np.ndarray | None = None
) -> "Estimate":
    """Return the mean over the seeds of the base models and its approximate 95% interval.

    values has one row per seed and one column per batch. In every draw the same blocks of batches
    are used for all seeds, as in block_bootstrap, and then as many seeds as there are rows are
    drawn with replacement. With one row the interval is that of block_bootstrap.
    """
    n_seeds, n_batches = values.shape
    sizes = np.ones(n_batches) if sizes is None else sizes
    drawn = draw_blocks(n_batches, block, samples, seed)
    means = (values * sizes)[:, drawn].sum(axis=2) / sizes[drawn].sum(axis=1)
    # A separate stream of random numbers, so that the blocks stay the same as elsewhere.
    seeds = np.random.default_rng([seed, 1]).integers(0, n_seeds, size=(samples, n_seeds))
    draws = np.take_along_axis(means.T, seeds, axis=1).mean(axis=1)
    return Estimate(float(np.average(values, axis=1, weights=sizes).mean()), *interval(draws))


def margin(gain: float, equal_error: float) -> float:
    """Return delta for real data: the larger part of the gain and of the error of equal weights.

    gain is the error of equal weights minus the error of the best constant step. A very small or
    negative gain would otherwise give a margin close to zero.
    """
    return max(DELTA_SHARE * gain, ERROR_DELTA_SHARE * equal_error)


def clearly_better(difference: tuple[float, float, float]) -> bool:
    """Say if the first error is clearly smaller: the mean and the whole interval are below 0."""
    mean, _, high = difference
    return mean < 0 and high < 0


def change_helped(
    from_fixed: tuple[float, float, float], from_equal: tuple[float, float, float]
) -> bool:
    """Say if the constant step is clearly better than fixed optimised and than equal weights.

    Fixed weights learned on a short warm-up may be worse than equal ones. Beating only them would
    not show that changing the weights helps.
    """
    return clearly_better(from_fixed) and clearly_better(from_equal)


class Estimate(NamedTuple):
    """A number with its approximate 95% interval."""

    value: float
    low: float
    high: float

    @property
    def is_clear(self) -> bool:
        """The interval leaves out zero."""
        return self.low > 0 or self.high < 0


class Row(NamedTuple):
    """One row of the main table."""

    method: str
    choice: str  # the most accurate setting, the calmest one, or none
    source: str  # the data on which the setting was chosen
    key: Key


@dataclass(frozen=True, eq=False)
class RealResult:
    """Everything the tables and figures of one data set need."""

    settings: RealCheckSettings
    base: BaseResult
    runs: dict[Key, MethodRun]
    synthetic: dict[str, tuple[Key, Key | None]]  # most accurate and calmest

    @property
    def heading(self) -> str:
        """The first line of the summary."""
        return self.settings.name

    @property
    def figure_title(self) -> str:
        """The first words above every figure."""
        return self.settings.name

    @property
    def references(self) -> dict[str, np.ndarray]:
        """Forecasts without models that are probabilities."""
        return {}

    @property
    def guesses(self) -> dict[str, np.ndarray]:
        """Forecasts without models that only name the class."""
        return {}

    def reference_rows(self) -> list[list]:
        """Return forecasts without models: name, Brier Score, Log Loss, accuracy, or "" for none.

        They are shown between the base models and the past share of class 1.
        """
        return []

    def base_notes(self) -> list[str]:
        """Return lines of the summary that follow the table of the base models."""
        return []

    def extra_tables(self) -> dict[str, tuple[list, list]]:
        return {}

    def extra_lines(self) -> list[str]:
        """Return the last lines of the summary."""
        return []

    @cached_property
    def batches(self) -> list[slice]:
        """Rows of every batch of the Stream."""
        return batch_slices(self.base.stream, self.settings.config.batch_size)

    @cached_property
    def sizes(self) -> np.ndarray:
        """Number of rows of every batch of the Stream."""
        return np.array([rows.stop - rows.start for rows in self.batches])

    @property
    def rows(self) -> slice:
        """Scored rows of the Stream."""
        batches = self.batches[self.settings.scored]
        return slice(batches[0].start, batches[-1].stop)

    def scores(self, p: np.ndarray) -> list[float]:
        """Return Brier Score, Log Loss and accuracy on the scored batches."""
        y = self.base.stream.y[self.rows]
        return [measure(p[self.rows], y) for measure in (brier_score, log_loss, accuracy)]

    def error(self, key: Key) -> float:
        return self.scores(self.runs[key].forecast)[0]

    def batch_errors(self, key: Key) -> np.ndarray:
        """Return the Brier Score of every batch of the tuning period."""
        return self.forecast_errors(self.runs[key].forecast)

    def forecast_errors(self, p: np.ndarray) -> np.ndarray:
        """The same for any forecast of the whole tuning period."""
        errors = (p - self.base.stream.y) ** 2
        return np.array([errors[rows].mean() for rows in self.batches])

    @cached_property
    def recent_share(self) -> np.ndarray:
        """The forecast of recent_class_share. It remembers as many batches as the correction."""
        # The first forecast of class_share is the share of class 1 in the training period.
        start, window = float(self.base.class_share[0]), self.settings.fusion.correction_window
        return recent_class_share(self.base.stream, start, self.settings.config, window)

    @cached_property
    def frozen_step(self) -> MethodRun:
        """The most accurate constant step with its weights frozen after the warm-up.

        It only describes the result and has no influence on any choice.
        """
        settings = self.settings
        method = FrozenAfterWarmup(ConstantStep(*self.step.method), settings.n_warmup)
        correction = PlattCorrection(settings.fusion.correction_window)
        return _run_method((method, correction), self.base.stream, settings.config)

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
        """Return the settings chosen on these data, from full numbers and not from the tables."""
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
        rows, source = [], self.settings.name
        for name in TUNED:
            keys, choice = self.keys(name), self.choices[name]
            accurate, calm = self.synthetic[name]
            rows.append(Row(name, ACCURATE, source, keys[choice.accurate]))
            if name in CALM_METHODS:
                rows.append(Row(name, CALM, source, keys[choice.calm]))
            rows.append(Row(name, ACCURATE, ON_SYNTHETIC, accurate))
            if calm is not None:
                rows.append(Row(name, CALM, ON_SYNTHETIC, calm))
        for name in (EQUAL, FIXED, *SHORT_NAMES):
            rows.append(Row(name, self.single_role(name), NOT_TUNED, Key(WITH, name)))
        return rows

    def difference(
        self, key: Key, reference: Key | None = None, block: int | None = None
    ) -> tuple[float, float, float]:
        """Return the mean difference between two errors and its approximate 95% interval.

        The reference is the most accurate constant step, unless another one is given. block is the
        length of the drawn blocks, by default the one from the settings.
        """
        settings = self.settings
        values = self.batch_errors(key) - self.batch_errors(reference or self.step)
        values, sizes = values[settings.scored], self.sizes[settings.scored]
        block = block or settings.bootstrap_block
        samples, seed = settings.bootstrap_samples, settings.config.seed
        low, high = block_bootstrap(values, block, samples, seed, sizes)
        return float(np.average(values, weights=sizes)), low, high

    @cached_property
    def step_without(self) -> Key:
        """The most accurate constant step without the correction, from the same settings."""
        keys = [Key(WITHOUT, key.method) for key in self.keys(STEP)]
        return min(keys, key=self.error)

    def compare(self, first: np.ndarray, second: np.ndarray) -> Estimate:
        """Return the mean of first minus second over the scored rows."""
        settings = self.settings
        differences = np.array([(first - second)[rows].mean() for rows in self.batches])
        differences, sizes = differences[settings.scored], self.sizes[settings.scored]
        draw = settings.bootstrap_block, settings.bootstrap_samples, settings.config.seed
        low, high = block_bootstrap(differences, *draw, sizes)
        return Estimate(float(np.average(differences, weights=sizes)), low, high)

    @cached_property
    def against_references(self) -> list[tuple[str, str, str, Estimate]]:
        """Compare every base model without the correction with every reference point."""
        return self.compare_with_references(
            dict(zip(SHORT_NAMES, self.base.stream.P.T, strict=True))
        )

    def compare_with_references(
        self, forecasts: dict[str, np.ndarray]
    ) -> list[tuple[str, str, str, Estimate]]:
        """Return the name of the forecast, the reference point, the measure and the difference.

        For the Brier Score minus is better, for the accuracy plus is better.
        """
        y, rows = self.base.stream.y, []
        for model, p in forecasts.items():
            for name, q in self.references.items():
                rows.append((model, name, "Brier Score", self.compare((p - y) ** 2, (q - y) ** 2)))
            for name, q in self.guesses.items():
                hits = [((values > 0.5) == y).astype(float) for values in (p, q)]
                rows.append((model, name, "trafność", self.compare(*hits)))
        return rows

    @property
    def better_models(self) -> list[str]:
        """Models clearly better than all probabilities: the intervals lie below zero."""
        return clearly_better_models(self.against_references)

    def synthetic_excess(self, delta: float) -> dict[tuple[str, str], float]:
        """Say how much the settings from artificial data lose to the best ones here, in deltas."""
        excess = {}
        for name in TUNED:
            best = self.error(self.keys(name)[self.choices[name].accurate])
            for label, key in zip((ACCURATE, CALM), self.synthetic[name], strict=True):
                if key is not None:
                    excess[name, label] = (self.error(key) - best) / delta
        return excess

    @property
    def gain_from_change(self) -> tuple[float, float, float]:
        """Compare the best constant step with fixed optimised weights. Minus: change helped."""
        return self.difference(self.step, Key(WITH, FIXED))

    @property
    def gain_from_equal(self) -> tuple[float, float, float]:
        """Compare the best constant step with equal weights. Minus: the step is better."""
        return self.difference(self.step, Key(WITH, EQUAL))

    @property
    def change_was_needed(self) -> bool:
        """The best constant step is clearly better than both kinds of weights that do not move."""
        return change_helped(self.gain_from_change, self.gain_from_equal)

    @property
    def old_answer(self) -> bool:
        """The answer of the older rule, which compared only with fixed optimised weights."""
        return clearly_better(self.gain_from_change)

    def edges(self, row: Row) -> list[str]:
        """Return the parameters of a tuned setting that lie at the edge of the grid."""
        if row.method not in TUNED:
            return []
        settings = self.settings
        return setting_edges(row.method, row.key.method, settings.fusion, settings.method_grids)


def clearly_better_models(rows: list[tuple[str, str, str, Estimate]]) -> list[str]:
    """Return the names whose Brier Score is clearly smaller than that of every reference point."""
    clear = {model: True for model, *_ in rows}
    for model, _, measure, difference in rows:
        if measure == "Brier Score":
            clear[model] &= difference.high < 0
    return [model for model, value in clear.items() if value]


def run_methods(
    base: BaseResult, settings: RealCheckSettings, synthetic, map_function=map
) -> tuple[dict[Key, MethodRun], dict[str, tuple[Key, Key | None]]]:
    """Run all fusion methods on the forecasts of base models that are ready.

    synthetic holds the names of the settings chosen on artificial data. They are returned as keys.
    """
    methods = build_methods(settings)
    function = partial(_run_method, stream=base.stream, config=settings.config)
    runs = dict(zip(methods, map_function(function, methods.values()), strict=True))
    by_name = {str(key.method): key for key in methods if key.correction == WITH}
    found = {
        name: (by_name[accurate], None if calm is None else by_name[calm])
        for name, (accurate, calm) in synthetic.items()
    }
    return runs, found


# --- Output ---

SCORE_COLUMNS = ("Brier Score", "Log Loss", "trafność przy progu 0,5")
INTERVAL_ENDS = ("przybliżony przedział 95%, od", "przybliżony przedział 95%, do")


def _learning(name: str, settings: RealCheckSettings) -> str:
    if name in (FIXED, STACKING):
        return f"raz, na paczkach {settings.warmup_text}"
    return "nie uczy się" if name in (EQUAL, *SHORT_NAMES) else "po każdej paczce"


def _note(source: str, settings: RealCheckSettings) -> str:
    return {
        settings.name: f"wybrane i ocenione na tych samych paczkach {settings.scored_text}, "
        "więc błąd jest lekko zaniżony",
        ON_SYNTHETIC: f"nie było dobierane na {settings.name}",
        NOT_TUNED: "nie ma strojonych ustawień",
    }[source]


def base_rows(result: RealResult) -> list[list]:
    """Return the errors of the models without the correction, and of the reference points."""
    base = result.base
    rows = [[name, *result.scores(p)] for name, p in zip(SHORT_NAMES, base.stream.P.T, strict=True)]
    rows += result.reference_rows()
    rows.append([SHARE, *result.scores(base.class_share)])
    return rows


def correction_rows(result: RealResult) -> list[list]:
    """Compare equal weights and the constant step, in one setting, with and without correction."""
    rows = []
    for method in (EQUAL, result.step.method):
        for correction in (WITHOUT, WITH):
            key = Key(correction, method)
            rows.append([str(method), correction, *result.scores(result.runs[key].forecast)])
            rows[-1].append(result.movement(key))
    return rows


def block_tables(result: RealResult, blocks: Sequence[int]) -> dict[str, tuple[list, list]]:
    """Repeat the differences from the constant step for several lengths of the drawn blocks."""
    rows = [
        [block, row.method, row.choice, row.source, str(row.key.method)]
        + [*result.difference(row.key, block=block)]
        for block in blocks
        for row in result.main_rows
    ]
    fixed, equal = Key(WITH, FIXED), Key(WITH, EQUAL)
    needed = [
        [block, *result.difference(result.step, fixed, block)]
        + [*result.difference(result.step, equal, block)]
        for block in blocks
    ]
    return {
        "block_lengths.csv": (
            [
                "długość bloku",
                "metoda",
                "ustawienie wybrane jako",
                "wybrane na",
                "ustawienie",
                "różnica Brier Score względem stałego kroku",
                *INTERVAL_ENDS,
            ],
            rows,
        ),
        "change_needed_blocks.csv": (
            ["długość bloku", "stały krok minus stałe zoptymalizowane wagi", *INTERVAL_ENDS]
            + ["stały krok minus równe wagi", *(f"równe wagi: {end}" for end in INTERVAL_ENDS)],
            needed,
        ),
    }


def block_lines(result: RealResult, blocks: Sequence[int]) -> list[str]:
    lines = ["", "Najlepszy stały krok x 1000, inne długości bloków:"]
    for block in blocks:
        for name in (FIXED, EQUAL):
            values = Estimate(*result.difference(result.step, Key(WITH, name), block))
            lines.append(f"  bloki po {block}, minus {name}: {estimate_text(values, 2, 1000)}")
    return lines


def save_tables(result: RealResult, output_dir: Path) -> list[Path]:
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
        [settings.tuning_batch + i, *map(float, values)]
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
                "Brier Score równych wag",
                "stały krok minus równe wagi",
                "przedział dla równych wag, od",
                "przedział dla równych wag, do",
                "odpowiedź według starej zasady",
            ],
            [
                [
                    str(result.step.method),
                    result.error(result.step),
                    result.error(Key(WITH, FIXED)),
                    *result.gain_from_change,
                    "tak" if result.change_was_needed else "nie",
                    f"{result.delta:.7f}",
                    result.error(Key(WITH, EQUAL)),
                    *result.gain_from_equal,
                    "tak" if result.old_answer else "nie",
                ]
            ],
        ),
        "correction_parameters.csv": (
            ["paczka", "a, równe wagi", "d, równe wagi", "a, stały krok", "d, stały krok"],
            parameter_rows,
        ),
        **result.extra_tables(),
    }
    return write_tables(tables, output_dir)


def number_text(value, digits: int = 4) -> str:
    if value == "" or np.isnan(value):
        return "-"
    return f"{value:.{digits}f}".replace(".", ",")


def estimate_text(value: Estimate, digits: int = 3, factor: float = 1) -> str:
    mean, low, high = (number_text(factor * v, digits) for v in value)
    return f"{mean} [{low}; {high}]"


def summary(result: RealResult) -> str:
    """Return a short report in Polish."""
    settings, base = result.settings, result.base
    lines = [f"=== {result.heading} ===", ""]
    lines.append("Wybrane ustawienia modeli bazowych (najmniejszy Log Loss na walidacji):")
    for name, short in zip(MODEL_NAMES, SHORT_NAMES, strict=True):
        text = ", ".join(f"{k}={v}" for k, v in base.chosen[name].items())
        edges = ", ".join(edge_values(name, base.chosen[name], settings.model_grids)) or "brak"
        lines.append(f"  {short:<4} {text}  (na brzegu siatki: {edges})")
    lines.append(f"Uczenia przerwane limitem iteracji: {base.unfinished}")

    lines += ["", f"Prognozy bez korekty, paczki {settings.scored_text}:"]
    lines.append(f"{'':<42}{'Brier':>9}{'Log Loss':>10}{'trafność':>10}")
    for name, *scores in base_rows(result):
        lines.append(f"{name:<42}" + "".join(f"{number_text(s):>9} " for s in scores))
    raw = min(base_rows(result)[: len(SHORT_NAMES)], key=lambda row: row[1])[0]
    lines.append(
        f"Pojedynczy model {BEFOREHAND} (Log Loss na walidacji): {result.chosen_beforehand}"
    )
    lines.append(
        f"Pojedynczy model {HINDSIGHT} (Brier Score w części ocenianej): "
        f"{result.best_in_hindsight} z korektą, {raw} bez korekty"
    )
    lines += result.base_notes()

    lines += ["", f"Metody fuzji z korektą, paczki {settings.scored_text}."]
    lines.append(
        f"Ustawienia z {settings.name} wybrano i oceniono na tych samych paczkach, więc ich błędy "
        "są lekko zaniżone.\nUstawienia z danych syntetycznych nie były dobierane na "
        f"{settings.name}."
    )
    lines.append(
        f"Stałe zoptymalizowane wagi i stacking uczą się raz, na paczkach {settings.warmup_text}."
    )
    lines.append("Różnica: Brier Score minus stały krok, x 1000, z przybliżonym przedziałem 95%.")
    head = f"{'Brier':>9}{'Log Loss':>10}{'ruch wag':>10}{'różnica':>9}{'od':>8}{'do':>8}"
    lines.append(f"{'ustawienie':<58}{'wybrane na':<18}{'jako':<18}{head}")
    for row in result.main_rows:
        brier, loss, _ = result.scores(result.runs[row.key].forecast)
        values = [number_text(1000 * v, 2) for v in result.difference(row.key)]
        movement = number_text(result.movement(row.key), 2)
        numbers = f"{number_text(brier):>9}{number_text(loss):>10}{movement:>10}"
        numbers += f"{values[0]:>9}{values[1]:>8}{values[2]:>8}"
        lines.append(f"{row.key.method!s:<58}{row.source:<18}{row.choice:<18}{numbers}")
    edges = {}
    for row in result.main_rows:
        if row.source == settings.name and result.edges(row):
            edges[str(row.key.method)] = ", ".join(result.edges(row))
    lines.append(f"Ustawienia wybrane na {settings.name}, które leżą na brzegu siatki:")
    lines += [f"  {name}: {text}" for name, text in edges.items()] or ["  brak"]
    keys = result.keys(STACKING)
    lines += unfinished_lines({str(k.method): int(not result.runs[k].converged) for k in keys}, 1)
    from_gain = DELTA_SHARE * result.gain >= result.delta
    rule = "2% zysku stałego kroku" if from_gain else "0,3% błędu równych wag"
    lines.append(f"Zysk stałego kroku względem równych wag: {number_text(result.gain, 6)}")
    lines.append(f"delta (tymczasowa, {rule}): {number_text(result.delta, 7)}")

    lines += ["", "Czy zmienianie wag było potrzebne? "]
    lines[-1] += "TAK" if result.change_was_needed else "NIE WYKAZANO"
    old = "TAK" if result.old_answer else "NIE WYKAZANO"
    lines[-1] += f" (starsza zasada, bez porównania z równymi wagami: {old})"
    for name, gain in ((FIXED, result.gain_from_change), (EQUAL, result.gain_from_equal)):
        mean, low, high = (number_text(1000 * value, 2) for value in gain)
        lines.append(f"  Najlepszy stały krok minus {name}, x 1000: {mean} [{low}; {high}]")

    lines += ["", "Korekta (jedno ustawienie stałego kroku):"]
    for method, correction, brier, loss, _, movement in correction_rows(result):
        numbers = f"Brier {number_text(brier)}, Log Loss {number_text(loss)}"
        numbers += f", ruch {number_text(movement, 2)}"
        lines.append(f"  {method:<26} korekta: {correction:<4} {numbers}")
    for name, key in ((EQUAL, Key(WITH, EQUAL)), (str(result.step.method), result.step)):
        a, d = result.runs[key].parameters[settings.scored].T
        text = f"a od {a.min():.2f} do {a.max():.2f}, d od {d.min():.2f} do {d.max():.2f}"
        lines.append(f"  {name}: {text}".replace(".", ","))

    lines += result.extra_lines()
    return "\n".join(lines)


def save_figures(result: RealResult, output_dir: Path) -> list[Path]:
    dma = result.keys(DMA)[result.choices[DMA].accurate]
    single = result.best_in_hindsight
    names = {str(key.method): key for key in (result.step, dma)}
    return save_real_figures(
        title=result.figure_title,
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
        sizes=result.sizes,
        settings=result.settings,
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
