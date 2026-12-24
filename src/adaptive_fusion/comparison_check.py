"""Compare the constant step with methods from literature in all scenarios.

Every method has 24 settings and the best one is chosen on the same runs, so all errors of tuned
methods are slightly optimistic. The final comparison needs the test seeds.

Run: python -m adaptive_fusion.comparison_check
Only the development seeds are used.
"""

import sys
import time
from dataclasses import dataclass
from functools import cached_property, partial
from pathlib import Path
from typing import NamedTuple

import numpy as np

from adaptive_fusion.base_model_check import (
    CONFIG_PATH,
    REQUIRED_SEED_SHARE,
    Settings,
    load_settings,
)
from adaptive_fusion.base_models import grid_settings
from adaptive_fusion.boa import BernsteinOnlineAggregation
from adaptive_fusion.comparison_figures import save_movement_figure, save_weight_figure
from adaptive_fusion.config import (
    FusionSettings,
    MethodGrids,
    load_fusion_settings,
    load_method_grids,
)
from adaptive_fusion.correction import PlattCorrection
from adaptive_fusion.dma import DynamicModelAveraging
from adaptive_fusion.fusion import WeightingMethod
from adaptive_fusion.fusion_check import (
    EQUAL,
    FIXED,
    WITH,
    Choice,
    FusionResult,
    Key,
    StepSetting,
    build_methods,
    choose_setting,
    default_workers,
    grid_edges,
    run_check,
    step_grid,
    write_tables,
)
from adaptive_fusion.loss_weighting import LossWeighting
from adaptive_fusion.qp_bayes import QPBayes
from adaptive_fusion.stacking import Stacking
from adaptive_fusion.synthetic import SCENARIOS

OUTPUT_DIR = Path("results/comparison")

STEP, STACKING, LOSS, DMA = "stały krok", "stacking", "ważenie według straty", "DMA"
QP_BAYES, QP_BAYES_UNSEEN, BOA = "QP-Bayes", "QP-Bayes, wagi nie widzą korekty", "BOA"
# Name of the grid of every method. The two versions of QP-Bayes share one grid, but each of them
# gets its own best setting.
GRID_NAMES = {
    STACKING: "stacking",
    LOSS: "loss_weighting",
    DMA: "dma",
    QP_BAYES: "qp_bayes",
    QP_BAYES_UNSEEN: "qp_bayes",
    BOA: "boa",
}
TUNED = (STEP, *GRID_NAMES)
# Values at which a parameter stops working: nothing drifts and nothing is forgotten. They end the
# grid because there is nothing beyond them, so they are not reported as its edges.
NATURAL_LIMITS = {
    (DMA, "forgetting"): 1,
    (QP_BAYES, "drift"): 0,
    (QP_BAYES_UNSEEN, "drift"): 0,
    (BOA, "forgetting"): 0,
}

# Polish names for the reader of the tables.
PARAMETERS = {
    "inputs": "wejście",
    "window": "okno",
    "power": "potęga",
    "forgetting": "zapominanie",
    "switching": "przełączanie",
    "drift": "r",
    "start_variance": "s0",
    "fixed_share": "stały udział",
}
VALUES = {"probability": "prawdopodobieństwa", "logit": "logity", True: "tak", False: "nie"}

# Scenarios in which the relation between features and label changes, so the weights should react.
RELATION_SCENARIOS = ("concept_sudden", "concept_gradual", "both", "concept_partial")
WEIGHT_SCENARIO = "concept_sudden"
WEIGHT_METHODS = (STEP, DMA, QP_BAYES, BOA)

# A difference is called clear if its 95% confidence interval leaves out zero and the same side
# wins in REQUIRED_SEED_SHARE of the seeds. This is the 97.5% quantile of Student's t distribution
# with 9 degrees of freedom, so it is meant for ten seeds.
T_QUANTILE = 2.262


class MethodSetting(NamedTuple):
    """One setting of a comparison method: pairs of a parameter and its value."""

    method: str
    parameters: tuple[tuple[str, object], ...]

    def __str__(self) -> str:
        parts = [f"{PARAMETERS.get(n, n)} {_value_text(v)}" for n, v in self.parameters]
        return f"{self.method}: {', '.join(parts)}"


def _value_text(value) -> str:
    # The type is checked first, because 0 and 1 are equal to False and True.
    if isinstance(value, bool | str):
        return VALUES[value]
    return np.format_float_positional(value, trim="-").replace(".", ",")


def method_keys(name: str, fusion: FusionSettings, grids: MethodGrids) -> list[Key]:
    """Return the keys of all settings of one tuned method."""
    if name == STEP:
        return [Key(WITH, setting) for setting in step_grid(fusion)]
    settings = grid_settings(grids, GRID_NAMES[name])
    return [Key(WITH, MethodSetting(name, tuple(setting.items()))) for setting in settings]


def setting_edges(
    name: str, setting: MethodSetting | StepSetting, fusion: FusionSettings, grids: MethodGrids
) -> list[str]:
    """Return the numeric parameters with the smallest or largest value tried.

    With two values both of them lie at the edge, so this is said next to the parameter. Natural
    limits are not edges.
    """
    if name == STEP:
        return grid_edges(setting, fusion)
    grid, edges = getattr(grids, GRID_NAMES[name]), []
    for parameter, value in setting.parameters:
        values = grid[parameter]
        if isinstance(value, bool | str) or len(values) == 1:
            continue
        if value == NATURAL_LIMITS.get((name, parameter)):
            continue
        if value in (min(values), max(values)):
            note = " (siatka ma tylko dwie wartości)" if len(values) == 2 else ""
            edges.append(PARAMETERS.get(parameter, parameter) + note)
    return edges


def make_method(setting: MethodSetting, n_tuning_batches: int) -> WeightingMethod:
    """Return a new method with the given setting."""
    name, parameters = setting.method, dict(setting.parameters)
    if name == STACKING:
        return Stacking(n_tuning_batches, **parameters)
    if name == LOSS:
        return LossWeighting(**parameters)
    if name == DMA:
        return DynamicModelAveraging(**parameters)
    if name in (QP_BAYES, QP_BAYES_UNSEEN):
        return QPBayes(**parameters, see_correction=name == QP_BAYES)
    if name == BOA:
        return BernsteinOnlineAggregation(**parameters)
    raise ValueError(f"unknown method {name!r}")


def build_all_methods(settings: Settings, fusion: FusionSettings, grids: MethodGrids) -> dict:
    """Return the methods of fusion_check that use the correction, and the comparison methods."""
    periods = settings.periods
    n_tuning = periods.test_batch - periods.tuning_batch
    earlier = build_methods(settings, fusion)
    methods = {key: pair for key, pair in earlier.items() if key.correction == WITH}
    for name in GRID_NAMES:
        for key in method_keys(name, fusion, grids):
            correction = PlattCorrection(fusion.correction_window)
            methods[key] = make_method(key.method, n_tuning), correction
    return methods


@dataclass(frozen=True)
class Difference:
    """Error of a method minus the error of a reference method, compared seed by seed."""

    values: np.ndarray  # one difference per seed

    @property
    def mean(self) -> float:
        return float(self.values.mean())

    @property
    def standard_error(self) -> float:
        # ddof=1: the seeds are a sample of all possible seeds.
        return float(self.values.std(ddof=1) / np.sqrt(len(self.values)))

    @property
    def wins(self) -> int:
        """Return the number of seeds in which the method has a smaller error than the reference."""
        return int(np.sum(self.values < 0))

    @property
    def verdict(self) -> str:
        n_seeds, losses = len(self.values), int(np.sum(self.values > 0))
        outside = abs(self.mean) > T_QUANTILE * self.standard_error
        if outside and self.mean < 0 and self.wins >= REQUIRED_SEED_SHARE * n_seeds:
            return "wyraźnie mniejszy błąd"
        if outside and self.mean > 0 and losses >= REQUIRED_SEED_SHARE * n_seeds:
            return "wyraźnie większy błąd"
        return "brak wyraźnej różnicy"


@dataclass(frozen=True, eq=False)
class Comparison:
    """Runs of all methods together with the choice of their settings."""

    result: FusionResult
    grids: MethodGrids

    @cached_property
    def choices(self) -> dict[str, Choice]:
        """Return for every tuned method the setting with the smallest mean error."""
        choices = {}
        for name in TUNED:
            keys = method_keys(name, self.result.fusion, self.grids)
            errors = [[self.result.errors(key, s).mean() for s in SCENARIOS] for key in keys]
            choices[name] = choose_setting(np.array(errors), keys)
        return choices

    @cached_property
    def reported(self) -> dict[str, Key]:
        """Return the methods of the main table: the tuned ones first, then the simple ones."""
        single = self.result.best_single()
        return {
            **{name: choice.setting for name, choice in self.choices.items()},
            EQUAL: Key(WITH, EQUAL),
            FIXED: Key(WITH, FIXED),
            f"najlepszy pojedynczy model ({single.method})": single,
        }

    def edges(self, name: str) -> list[str]:
        """Return the parameters of the chosen setting that lie at the edge of the grid."""
        setting = self.choices[name].setting.method
        return setting_edges(name, setting, self.result.fusion, self.grids)

    def unfinished(self, key: Key) -> int:
        """Return the number of runs in which a fit inside the method did not converge."""
        return sum(not runs[s][key].converged for runs in self.result.runs for s in SCENARIOS)

    def error(self, key: Key, scenarios=SCENARIOS, batches: slice | None = None) -> float:
        return float(self._seed_errors(key, scenarios, batches).mean())

    def _seed_errors(self, key: Key, scenarios, batches: slice | None = None) -> np.ndarray:
        """Return the mean error over the scenarios for every seed."""
        return np.mean([self.result.errors(key, s, batches) for s in scenarios], axis=0)

    def movement(self, key: Key, scenarios=SCENARIOS) -> float:
        """Return the mean movement of the weights, or nan for a method without weights."""
        if self.result.runs[0][scenarios[0]][key].weights is None:
            return np.nan
        return float(np.mean([self.result.movement(key, s).mean() for s in scenarios]))

    def difference(
        self, name: str, scenarios=SCENARIOS, batches: slice | None = None, reference: str = STEP
    ) -> Difference:
        """Compare two methods of the main table. The reference is the constant step by default."""
        method, other = self.reported[name], self.reported[reference]
        errors = self._seed_errors(method, scenarios, batches)
        return Difference(errors - self._seed_errors(other, scenarios, batches))

    def main_row(self, key: Key) -> list[float]:
        """Return the numbers of the main table, in the order of MAIN_COLUMNS."""
        after = self.result.after_change
        return [
            self.error(key),
            *(self.error(key, (s,)) for s in SCENARIOS),
            self.error(key, RELATION_SCENARIOS, after),
            self.error(key, ("class_share",), after),
            self.movement(key),
            self.movement(key, ("no_drift",)),
        ]


MAIN_COLUMNS = (
    "średni błąd",
    *SCENARIOS,
    "błąd tuż po zmianie relacji",
    "błąd tuż po zmianie class_share",
    "ruch wag, średnio",
    "ruch wag, no_drift",
)
UNFINISHED = "niezbieżne dopasowania"


def run_comparison(
    settings: Settings, fusion: FusionSettings, grids: MethodGrids, workers: int = 1
) -> Comparison:
    """Run all methods for the development seeds. The base models are fitted once per seed."""
    build = partial(build_all_methods, grids=grids)
    return Comparison(run_check(settings, fusion, workers, build), grids)


# --- Output ---


def save_tables(comparison: Comparison, output_dir: Path) -> list[Path]:
    """Save the results as CSV files with Polish headers. The errors are not multiplied."""
    main_rows = [[name, *comparison.main_row(key)] for name, key in comparison.reported.items()]
    setting_rows = [
        [name, str(choice.setting.method), choice.criterion, ", ".join(comparison.edges(name))]
        for name, choice in comparison.choices.items()
    ]
    areas = {"wszystkie scenariusze": (SCENARIOS, None)}
    areas |= {scenario: ((scenario,), None) for scenario in SCENARIOS}
    areas["tuż po zmianie relacji"] = (RELATION_SCENARIOS, comparison.result.after_change)
    pairs = [(name, STEP) for name in comparison.reported if name != STEP]
    pairs.append((QP_BAYES, QP_BAYES_UNSEEN))
    difference_rows = []
    for name, reference in pairs:
        for area, (scenarios, batches) in areas.items():
            d = comparison.difference(name, scenarios, batches, reference)
            row = [d.mean, d.standard_error, d.wins, len(d.values), d.verdict]
            difference_rows.append([name, reference, area, *row])
    grid_rows = []
    for name in TUNED:
        for key in method_keys(name, comparison.result.fusion, comparison.grids):
            row = [*comparison.main_row(key), comparison.unfinished(key)]
            grid_rows.append([name, str(key.method), *row])
    tables = {
        "comparison.csv": (["metoda", *MAIN_COLUMNS], main_rows),
        "settings.csv": (
            ["metoda", "wybrane ustawienie", "średni błąd", "na brzegu siatki"],
            setting_rows,
        ),
        "differences.csv": (
            [
                "metoda",
                "porównana z",
                "scenariusz",
                "średnia różnica błędu",
                "błąd standardowy",
                "ziarna z mniejszym błędem",
                "liczba ziaren",
                "ocena",
            ],
            difference_rows,
        ),
        "grids.csv": (["metoda", "ustawienie", *MAIN_COLUMNS, UNFINISHED], grid_rows),
    }
    return write_tables(tables, output_dir)


def save_figures(comparison: Comparison, settings: Settings, output_dir: Path) -> list[Path]:
    points = {
        name: (comparison.error(key), comparison.movement(key))
        for name, key in comparison.reported.items()
    }
    weights = {
        str(comparison.choices[name].setting.method): comparison.result.weights(
            comparison.choices[name].setting, WEIGHT_SCENARIO
        )
        for name in WEIGHT_METHODS
    }
    return [
        save_movement_figure(points, STEP, len(comparison.result.seeds), output_dir),
        save_weight_figure(
            weights,
            WEIGHT_SCENARIO,
            comparison.result.seeds,
            settings.periods.tuning_batch,
            comparison.result.fusion.first_scored_batch,
            settings.synthetic,
            output_dir,
        ),
    ]


def unfinished_lines(counts: dict[str, int], n_runs: int) -> list[str]:
    """Say which regressions of stacking did not converge. counts holds the runs per setting."""
    total = len(counts) * n_runs
    lines = [f"Niezbieżne dopasowania stackingu: {sum(counts.values())} z {total}"]
    return lines + [f"  {name}: {n} z {n_runs}" for name, n in counts.items() if n]


def summary(comparison: Comparison) -> str:
    """Return a short report in Polish. Errors are multiplied by 1000."""

    def number(value: float, factor: float = 1000) -> str:
        return "brak" if np.isnan(value) else f"{factor * value:.2f}".replace(".", ",")

    result, fusion = comparison.result, comparison.result.fusion
    lines = [f"Ziarna rozwojowe: {result.seeds[0]}-{result.seeds[-1]}", "", "Wybrane ustawienia:"]
    for name in TUNED:
        edges = ", ".join(comparison.edges(name)) or "brak"
        lines.append(f"  {comparison.choices[name].setting.method}  (na brzegu siatki: {edges})")
    lines += unfinished_lines(
        {
            str(key.method): comparison.unfinished(key)
            for key in method_keys(STACKING, fusion, comparison.grids)
        },
        len(result.seeds) * len(SCENARIOS),
    )

    scored = f"{fusion.first_scored_batch}-{fusion.last_scored_batch}"
    lines += ["", f"Nadwyżka błędu x 1000, paczki {scored}. c_ to skrót od concept_"]
    short = [s.replace("concept_", "c_") for s in SCENARIOS]
    header = ["średnia", *short, "po: relacja", "po: c._share", "ruch", "ruch no_drift"]
    lines.append(f"{'':<36}" + "".join(f"{text:>15}" for text in header))
    for name, key in comparison.reported.items():
        *errors, movement, calm = comparison.main_row(key)
        values = [*map(number, errors), number(movement, 1), number(calm, 1)]
        lines.append(f"{name:<36}" + "".join(f"{value:>15}" for value in values))

    def difference_line(label: str, d: Difference) -> str:
        numbers = f"{number(d.mean):>7}, błąd standardowy {number(d.standard_error)}"
        return f"  {label:<34}{numbers}, lepsza w {d.wins} z {len(d.values)} ziaren: {d.verdict}"

    lines += ["", "Różnica błędu względem stałego kroku x 1000, w parach (minus: mniejszy błąd):"]
    for name in comparison.reported:
        if name != STEP:
            lines.append(difference_line(name, comparison.difference(name)))
    lines += ["", f"{QP_BAYES} względem wersji, której wagi nie widzą korekty, x 1000, w parach:"]
    versions = partial(comparison.difference, QP_BAYES, reference=QP_BAYES_UNSEEN)
    after_change = versions(RELATION_SCENARIOS, result.after_change)
    lines.append(difference_line("wszystkie scenariusze", versions()))
    lines.append(difference_line("tuż po zmianie relacji", after_change))
    return "\n".join(lines)


def main(
    config_path: Path = CONFIG_PATH, output_dir: Path = OUTPUT_DIR, workers: int | None = None
) -> Comparison:
    """Run the check, save the tables and figures, and print a summary."""
    start = time.perf_counter()
    settings, fusion = load_settings(config_path), load_fusion_settings(config_path)
    workers = workers or default_workers(settings)
    comparison = run_comparison(settings, fusion, load_method_grids(config_path), workers)
    save_tables(comparison, output_dir)
    save_figures(comparison, settings, output_dir)
    print(summary(comparison))
    print(f"\nTabele i wykresy: {output_dir}")
    seconds = f"{time.perf_counter() - start:.0f}"
    print(f"Czas: {seconds} s (procesy działające równolegle: {workers})")
    return comparison


if __name__ == "__main__":
    # Output redirected to a file may use an encoding without some Polish letters. Such a letter is
    # then replaced instead of stopping the program.
    sys.stdout.reconfigure(errors="replace")
    main()
