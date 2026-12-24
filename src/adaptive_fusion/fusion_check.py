"""Compare the constant step with simple reference points in all scenarios.

The setting of the constant step is chosen on the same runs, so its error is slightly optimistic.

Run: python -m adaptive_fusion.fusion_check
Only the development seeds are used.
"""

import csv
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
from itertools import product
from pathlib import Path
from typing import NamedTuple

import numpy as np

from adaptive_fusion.base_model_check import (
    CONFIG_PATH,
    SHORT_NAMES,
    Settings,
    load_settings,
    score_seed,
)
from adaptive_fusion.base_models import build_stream, choose_settings, fit_models
from adaptive_fusion.config import FusionSettings, load_fusion_settings
from adaptive_fusion.constant_step import ConstantStep
from adaptive_fusion.correction import Correction, NoCorrection, PlattCorrection
from adaptive_fusion.fusion import EqualWeights, WeightingMethod
from adaptive_fusion.fusion_figures import save_fusion_figures
from adaptive_fusion.metrics import weight_variation
from adaptive_fusion.prequential import run
from adaptive_fusion.reference_methods import FixedOptimisedWeights, SingleModel, past_class_share
from adaptive_fusion.synthetic import SCENARIOS, generate

OUTPUT_DIR = Path("results/fusion")

DELTA_SHARE = 0.02  # delta is this part of the gain of the constant step over equal weights

# How the correction is used. In the last variant it works on the output, but the weights are
# chosen as if it did not exist.
WITH, WITHOUT, UNSEEN = "tak", "nie", "tak, ale wagi jej nie widzą"

EQUAL, FIXED, SHARE = "równe wagi", "stałe zoptymalizowane wagi", "dotychczasowy udział klasy 1"


class StepSetting(NamedTuple):
    """One setting of the constant step."""

    window: int
    step: float

    def __str__(self) -> str:
        return f"stały krok {100 * self.step:g}%, okno {self.window}"


class Key(NamedTuple):
    """One compared method: how it uses the correction and its name or setting."""

    correction: str
    method: str | StepSetting


# The averages over scenarios that are reported next to the single scenarios.
AVERAGES = {
    "średnia z 8 scenariuszy": SCENARIOS,
    "średnia bez concept_partial": tuple(s for s in SCENARIOS if s != "concept_partial"),
    "średnia bez class_share": tuple(s for s in SCENARIOS if s != "class_share"),
}


def step_grid(fusion: FusionSettings) -> list[StepSetting]:
    pairs = product(fusion.constant_step_windows, fusion.constant_step_sizes)
    return [StepSetting(*pair) for pair in pairs]


def build_methods(
    settings: Settings, fusion: FusionSettings
) -> dict[Key, tuple[WeightingMethod, Correction]]:
    """Return every method that goes through the loop. The class share does not."""
    periods = settings.periods
    n_tuning = periods.test_batch - periods.tuning_batch

    def correction() -> PlattCorrection:
        return PlattCorrection(fusion.correction_window)

    methods = {
        Key(WITH, name): (SingleModel(i), correction()) for i, name in enumerate(SHORT_NAMES)
    }
    methods[Key(WITH, EQUAL)] = EqualWeights(), correction()
    methods[Key(WITH, FIXED)] = FixedOptimisedWeights(n_tuning), correction()
    methods[Key(WITHOUT, EQUAL)] = EqualWeights(), NoCorrection()
    for setting in step_grid(fusion):
        methods[Key(WITH, setting)] = ConstantStep(*setting), correction()
        methods[Key(WITHOUT, setting)] = ConstantStep(*setting), NoCorrection()
        methods[Key(UNSEEN, setting)] = ConstantStep(*setting, see_correction=False), correction()
    return methods


# --- Calculations for one seed ---


@dataclass(frozen=True, eq=False)
class MethodRun:
    """One method in one scenario and for one seed. Rows are batches of the Stream."""

    errors: np.ndarray  # mean excess error of every batch
    weights: np.ndarray | None = None  # weights used in every batch, None if there are none
    parameters: np.ndarray | None = None  # a and d of every fit of the correction
    converged: bool = True  # False if a fit inside the method did not reach its solution


def evaluate_seed(
    seed: int, settings: Settings, fusion: FusionSettings, chosen: dict[str, dict], build
) -> dict[str, dict[Key, MethodRun]]:
    """Fit the base models once and run every method in all scenarios.

    build returns the methods for the given settings, like build_methods.
    """
    data = generate("no_drift", settings.synthetic, seed)
    models = fit_models(data.X, data.y, data.model_columns, settings.periods, chosen, seed)
    return {
        scenario: _evaluate_scenario(
            generate(scenario, settings.synthetic, seed), models, settings, fusion, build
        )
        for scenario in SCENARIOS
    }


def _evaluate_scenario(data, models, settings: Settings, fusion: FusionSettings, build):
    stream = build_stream(models, data.X, data.y)
    p = data.p[settings.periods.after_training]  # the true p never enters the Stream

    def batch_errors(p_hat: np.ndarray) -> np.ndarray:
        # The same as excess_error in every batch. All batches of artificial data are full.
        return ((p_hat - p) ** 2).reshape(-1, settings.synthetic.batch_size).mean(axis=1)

    runs = {}
    for key, (method, correction) in build(settings, fusion).items():
        result = run(stream, method, correction, settings.config)
        fitted = np.array(correction.fitted) if isinstance(correction, PlattCorrection) else None
        weights = result.weights if method.has_weights else None
        errors = batch_errors(result.corrected)
        runs[key] = MethodRun(errors, weights, fitted, method.converged)
    share = past_class_share(stream, models.y_training, settings.config)
    runs[Key(WITHOUT, SHARE)] = MethodRun(batch_errors(share))
    return runs


# --- Choice of the setting ---


@dataclass(frozen=True)
class Choice:
    """The setting with the lowest criterion. Every scenario has the same weight."""

    setting: StepSetting
    criterion: float


def choose_setting(
    errors: np.ndarray, grid: list[StepSetting], divisor: np.ndarray | None = None
) -> Choice:
    """Choose from errors of shape (settings, scenarios), already averaged over the seeds.

    With a divisor the error of every scenario is divided by it first. The first of equally good
    settings wins.
    """
    criteria = (errors if divisor is None else errors / divisor).mean(axis=1)
    best = int(np.argmin(criteria))
    return Choice(grid[best], float(criteria[best]))


def grid_edges(setting: StepSetting, fusion: FusionSettings) -> list[str]:
    """Return the names of the parameters with the smallest or largest value tried."""
    edges = []
    for name, value, values in (
        ("okno", setting.window, fusion.constant_step_windows),
        ("krok", setting.step, fusion.constant_step_sizes),
    ):
        if len(values) > 1 and value in (min(values), max(values)):
            edges.append(name)
    return edges


# --- The whole check ---


@dataclass(frozen=True, eq=False)
class FusionResult:
    """Runs of all seeds. The first dimension of every returned array is the seed."""

    seeds: tuple[int, ...]
    runs: list[dict[str, dict[Key, MethodRun]]]  # one entry per seed
    scored: slice  # batches of the Stream in which the errors count
    after_change: slice
    fusion: FusionSettings

    def batch_errors(self, key: Key, scenario: str) -> np.ndarray:
        return np.array([run[scenario][key].errors for run in self.runs])

    def errors(self, key: Key, scenario: str, batches: slice | None = None) -> np.ndarray:
        """Return the mean error in the scored batches, or in the given ones, for every seed."""
        batches = self.scored if batches is None else batches
        return self.batch_errors(key, scenario)[:, batches].mean(axis=1)

    def weights(self, key: Key, scenario: str) -> np.ndarray:
        return np.array([run[scenario][key].weights for run in self.runs])

    def movement(self, key: Key, scenario: str) -> np.ndarray:
        """Return the sum of L2 changes of the weights between the scored batches."""
        return np.array([weight_variation(w[self.scored]) for w in self.weights(key, scenario)])

    def mean_error(self, key: Key, scenarios=SCENARIOS) -> float:
        return float(np.mean([self.errors(key, scenario).mean() for scenario in scenarios]))

    def choice(self, scenarios=SCENARIOS, relative: bool = False, variant: str = WITH) -> Choice:
        """Choose the setting, optionally with errors divided by the error of equal weights."""
        grid = step_grid(self.fusion)
        errors = [[self.errors(Key(variant, g), s).mean() for s in scenarios] for g in grid]
        equal = np.array([self.errors(Key(WITH, EQUAL), s).mean() for s in scenarios])
        return choose_setting(np.array(errors), grid, equal if relative else None)

    @property
    def choices(self) -> dict[str, Choice]:
        """The main choice comes first. The others show whether one scenario dominates it."""
        return {
            "wszystkie scenariusze": self.choice(),
            "bez class_share": self.choice(AVERAGES["średnia bez class_share"]),
            "błąd podzielony przez błąd równych wag": self.choice(relative=True),
        }

    @property
    def step(self) -> Key:
        """The constant step with the chosen setting."""
        return Key(WITH, self.choice().setting)

    @property
    def delta(self) -> float:
        gain = self.mean_error(Key(WITH, EQUAL)) - self.mean_error(self.step)
        return DELTA_SHARE * gain

    @property
    def reported(self) -> list[Key]:
        """The methods of the tables. The constant step has one setting in every variant."""
        names = (*SHORT_NAMES, EQUAL, FIXED, self.step.method)
        return [
            *(Key(WITH, name) for name in names),
            Key(WITHOUT, SHARE),
            Key(WITHOUT, EQUAL),
            Key(WITHOUT, self.step.method),
            Key(UNSEEN, self.step.method),
        ]

    def best_single(self, scenarios=SCENARIOS) -> Key:
        """Return the base model with the lowest mean error in the given scenarios."""
        keys = [Key(WITH, name) for name in SHORT_NAMES]
        return min(keys, key=lambda key: self.mean_error(key, scenarios))


def run_check(
    settings: Settings, fusion: FusionSettings, workers: int = 1, build=build_methods
) -> FusionResult:
    """Run every method for all development seeds, in several processes if workers > 1."""
    if workers == 1:
        return _run_check(settings, fusion, build, map)
    with ProcessPoolExecutor(workers) as pool:
        return _run_check(settings, fusion, build, pool.map)


def _run_check(settings: Settings, fusion: FusionSettings, build, map_function) -> FusionResult:
    periods, change = settings.periods, settings.synthetic.change_batch
    first, last = fusion.first_scored_batch, fusion.last_scored_batch
    reaction_end = change + fusion.batches_after_change - 1
    if first < periods.test_batch:
        raise ValueError(f"batch {first} belongs to the warm-up, which ends before the test period")
    if not first <= change <= reaction_end <= last:
        raise ValueError(f"batches {change}-{reaction_end} after the change are not all scored")

    def stream_slice(first_batch: int, last_batch: int) -> slice:
        return slice(periods.stream_batch(first_batch), periods.stream_batch(last_batch) + 1)

    scored, after_change = stream_slice(first, last), stream_slice(change, reaction_end)
    seeds = settings.seeds.development
    # The settings of the base models are chosen exactly as in base_model_check.
    scores = list(map_function(partial(score_seed, settings=settings), seeds))
    chosen = choose_settings(scores, settings.grids)
    evaluate = partial(evaluate_seed, settings=settings, fusion=fusion, chosen=chosen, build=build)
    runs = list(map_function(evaluate, seeds))
    return FusionResult(tuple(seeds), runs, scored, after_change, fusion)


# --- Output ---


def _comparisons(result: FusionResult) -> list[list]:
    """Compare the constant step with its opponents: scenario, opponent, errors, better seeds."""
    common = result.best_single()
    rows = []
    for scenario in (*SCENARIOS, *AVERAGES):
        scenarios = AVERAGES.get(scenario, (scenario,))

        def seed_errors(key: Key, scenarios=scenarios) -> np.ndarray:
            return np.mean([result.errors(key, s) for s in scenarios], axis=0)

        opponents = {
            EQUAL: seed_errors(Key(WITH, EQUAL)),
            FIXED: seed_errors(Key(WITH, FIXED)),
            f"najlepszy wspólny model ({common.method})": seed_errors(common),
            # This opponent knows the results, because it is chosen for every scenario separately.
            "najlepszy model scenariusza": np.mean(
                [result.errors(result.best_single((s,)), s) for s in scenarios], axis=0
            ),
            "stały krok bez korekty": seed_errors(Key(WITHOUT, result.step.method)),
            "stały krok, wagi nie widzą korekty": seed_errors(Key(UNSEEN, result.step.method)),
        }
        step = seed_errors(result.step)
        for name, errors in opponents.items():
            better = int(np.sum(step < errors))
            rows.append([scenario, name, step.mean(), errors.mean(), better])
    return rows


def _parameter_rows(result: FusionResult) -> list[list]:
    """Describe the fitted corrections of every reported method in every scenario."""
    rows = []
    for key in result.reported:
        if key.correction == WITHOUT:
            continue
        for scenario in SCENARIOS:
            fits = np.concatenate([run[scenario][key].parameters for run in result.runs])
            (a, d), n_negative = fits.T, int(np.sum(fits[:, 0] <= 0))
            ranges = [a.min(), a.max(), d.min(), d.max()]
            rows.append([key.correction, str(key.method), scenario, len(fits), n_negative, *ranges])
    return rows


def save_tables(result: FusionResult, output_dir: Path) -> list[Path]:
    """Save the results as CSV files with Polish headers."""
    scored = f"{result.fusion.first_scored_batch}-{result.fusion.last_scored_batch}"
    names = ["korekta", "metoda"]

    method_rows = []
    for key in result.reported:
        columns = []
        for scenario in SCENARIOS:
            errors = result.errors(key, scenario)
            after = result.errors(key, scenario, result.after_change)
            has_weights = key.method != SHARE
            movement = result.movement(key, scenario).mean() if has_weights else np.nan
            # ddof=1: the seeds are a sample of all possible seeds.
            spread = errors.std(ddof=1) if len(errors) > 1 else np.nan
            columns.append([errors.mean(), spread, after.mean(), movement])
        for scenario, values in zip(SCENARIOS, columns, strict=True):
            method_rows.append([key.correction, str(key.method), scenario, *values])
        for name, scenarios in AVERAGES.items():
            chosen = [columns[SCENARIOS.index(s)] for s in scenarios]
            values = np.mean(chosen, axis=0)
            spread = np.mean([result.errors(key, s) for s in scenarios], axis=0)
            values[1] = spread.std(ddof=1) if len(spread) > 1 else np.nan
            method_rows.append([key.correction, str(key.method), name, *values])

    grid_rows = []
    for variant, setting in product((WITH, WITHOUT, UNSEEN), step_grid(result.fusion)):
        key = Key(variant, setting)
        means = [result.mean_error(key, (s,)) for s in SCENARIOS]
        averages = [result.mean_error(key, scenarios) for scenarios in AVERAGES.values()]
        equal = [result.mean_error(Key(WITH, EQUAL), (s,)) for s in SCENARIOS]
        relative = np.mean(np.divide(means, equal))
        grid_rows.append([variant, *setting, *means, *averages, relative])

    choice_rows = [
        [
            name,
            *choice.setting,
            choice.criterion,
            ", ".join(grid_edges(choice.setting, result.fusion)),
        ]
        for name, choice in result.choices.items()
    ]
    tables = {
        "methods.csv": (
            [
                *names,
                "scenariusz",
                f"nadwyżka błędu w paczkach {scored}",
                "odchylenie standardowe między ziarnami",
                f"nadwyżka błędu w {result.fusion.batches_after_change} paczkach po zmianie",
                "ruch wag",
            ],
            method_rows,
        ),
        "grid.csv": (
            ["korekta", "okno", "krok", *SCENARIOS, *AVERAGES, "średni iloraz do równych wag"],
            grid_rows,
        ),
        "choices.csv": (["wybór", "okno", "krok", "kryterium", "na brzegu siatki"], choice_rows),
        "comparisons.csv": (
            [
                "scenariusz",
                "przeciwnik",
                "nadwyżka błędu stałego kroku",
                "nadwyżka błędu przeciwnika",
                "liczba ziaren, w których stały krok jest lepszy",
            ],
            _comparisons(result),
        ),
        "correction_parameters.csv": (
            [
                *names,
                "scenariusz",
                "liczba dopasowań",
                "liczba dopasowań z a <= 0",
                *("najmniejsze a", "największe a", "najmniejsze d", "największe d"),
            ],
            _parameter_rows(result),
        ),
    }
    return write_tables(tables, output_dir)


def write_tables(tables: dict[str, tuple[list, list]], output_dir: Path) -> list[Path]:
    """Save every table, given as a header and rows, under its file name."""
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, (header, rows) in tables.items():
        paths.append(output_dir / name)
        texts = [[f"{v:.6f}" if isinstance(v, float) else v for v in row] for row in rows]
        # The "sig" variant lets Excel recognise Polish letters.
        with open(paths[-1], "w", newline="", encoding="utf-8-sig") as file:
            csv.writer(file).writerows([header, *texts])
    return paths


def save_figures(result: FusionResult, settings: Settings, output_dir: Path) -> list[Path]:
    keys = (Key(WITH, EQUAL), Key(WITH, FIXED), result.step)
    errors = {
        scenario: np.column_stack([result.batch_errors(k, scenario).mean(axis=0) for k in keys])
        for scenario in SCENARIOS
    }
    weights = {s: result.weights(result.step, s).mean(axis=0) for s in SCENARIOS}
    return save_fusion_figures(
        errors,
        weights,
        str(result.step.method).replace(".", ","),
        settings.periods.tuning_batch,
        result.fusion.first_scored_batch,
        len(result.seeds),
        settings.synthetic,
        output_dir,
    )


def summary(result: FusionResult) -> str:
    """Return a short report in Polish. Errors are multiplied by 1000."""

    def number(value: float) -> str:
        return f"{1000 * value:.2f}".replace(".", ",")

    fusion = result.fusion
    lines = [f"Ziarna rozwojowe: {result.seeds[0]}-{result.seeds[-1]}", "", "Wybór ustawienia:"]
    for name, choice in result.choices.items():
        edges = ", ".join(grid_edges(choice.setting, fusion)) or "brak"
        lines.append(f"  {name:<40}{choice.setting}  (na brzegu siatki: {edges})")
    lines.append(f"delta x 1000 (tymczasowa): {1000 * result.delta:.4f}".replace(".", ","))

    header = "".join(f"{s.replace('concept_', 'c_'):>15}" for s in SCENARIOS)
    lines += ["", f"Nadwyżka błędu x 1000, paczki {fusion.first_scored_batch}-"]
    lines[-1] += f"{fusion.last_scored_batch}. c_ to skrót od concept_"
    lines.append(f"{'':<31}{header}{'średnia':>10}{'bez c_partial':>15}")
    group = None
    for key in result.reported:
        if key.correction != group:
            group = key.correction
            lines.append(f"Korekta: {group}")
        values = "".join(f"{number(result.mean_error(key, (s,))):>15}" for s in SCENARIOS)
        partial_mean = result.mean_error(key, AVERAGES["średnia bez concept_partial"])
        values += f"{number(result.mean_error(key)):>10}{number(partial_mean):>15}"
        lines.append(f"  {key.method!s:<29}{values}")

    lines += ["", "Średnio w ośmiu scenariuszach stały krok ma błąd x 1000:"]
    for scenario, name, step, other, better in _comparisons(result):
        if scenario == "średnia z 8 scenariuszy":
            count = f"lepszy w {better} z {len(result.seeds)} ziaren"
            lines.append(f"  {number(step)} wobec {number(other)}: {name}, {count}")

    rows = _parameter_rows(result)
    fits, negative = sum(row[3] for row in rows), sum(row[4] for row in rows)
    ranges = [min(row[5] for row in rows), max(row[6] for row in rows)]
    ranges += [min(row[7] for row in rows), max(row[8] for row in rows)]
    text = "a od {:.2f} do {:.2f}, d od {:.2f} do {:.2f}".format(*ranges).replace(".", ",")
    lines += ["", f"Korekta: a <= 0 w {negative} z {fits} dopasowań, {text}"]
    return "\n".join(lines)


def default_workers(settings: Settings) -> int:
    """Return half of the processors, so that the computer stays usable."""
    return min(len(settings.seeds.development), max(1, (os.cpu_count() or 2) // 2))


def main(
    config_path: Path = CONFIG_PATH, output_dir: Path = OUTPUT_DIR, workers: int | None = None
) -> FusionResult:
    """Run the check, save the tables and figures, and print a summary."""
    start = time.perf_counter()
    settings, fusion = load_settings(config_path), load_fusion_settings(config_path)
    workers = workers or default_workers(settings)
    result = run_check(settings, fusion, workers)
    save_tables(result, output_dir)
    save_figures(result, settings, output_dir)
    print(summary(result))
    print(f"\nTabele i wykresy: {output_dir}")
    seconds = f"{time.perf_counter() - start:.0f}"
    print(f"Czas: {seconds} s (procesy działające równolegle: {workers})")
    return result


if __name__ == "__main__":
    # Output redirected to a file may use an encoding without some Polish letters. Such a letter is
    # then replaced instead of stopping the program.
    sys.stdout.reconfigure(errors="replace")
    main()
