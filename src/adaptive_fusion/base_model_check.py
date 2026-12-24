"""Check whether the best base model changes when the relation between features and label changes.

Run: python -m adaptive_fusion.base_model_check
Only the development seeds are used.
"""

import csv
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np
from sklearn.exceptions import ConvergenceWarning

from adaptive_fusion.base_model_figures import save_error_figures
from adaptive_fusion.base_models import (
    MODEL_NAMES,
    build_stream,
    choose_settings,
    fit_models,
    grid_settings,
    validation_scores,
)
from adaptive_fusion.config import (
    Config,
    ModelGrids,
    SeedSets,
    SplitSettings,
    SyntheticSettings,
    load_config,
    load_model_grids,
    load_seed_sets,
    load_split_settings,
    load_synthetic_settings,
)
from adaptive_fusion.correction import NoCorrection
from adaptive_fusion.fusion import EqualWeights
from adaptive_fusion.metrics import excess_error
from adaptive_fusion.prequential import run
from adaptive_fusion.split import split_periods
from adaptive_fusion.synthetic import SCENARIOS, generate

CONFIG_PATH = Path("config/default.toml")
OUTPUT_DIR = Path("results/base_models")

SHORT_NAMES = ("LR", "RF", "XGB", "MLP")  # the order of MODEL_NAMES
COLUMNS = (*SHORT_NAMES, "równe wagi")
PERIOD_NAMES = ("przed zmianą", "po zmianie")

# The assumption concerns the scenarios in which the product x3 * x4 disappears.
RELATION_SCENARIOS = ("concept_sudden", "concept_gradual", "both")
REQUIRED_SEED_SHARE = 0.8  # 8 of 10 seeds


@dataclass(frozen=True)
class Settings:
    """Everything the check reads from the config file."""

    config: Config
    synthetic: SyntheticSettings
    split: SplitSettings
    seeds: SeedSets
    grids: ModelGrids

    @property
    def periods(self):
        n_rows = self.synthetic.n_batches * self.synthetic.batch_size
        return split_periods(n_rows, self.synthetic.batch_size, self.split)


def load_settings(path: Path) -> Settings:
    return Settings(
        load_config(path),
        load_synthetic_settings(path),
        load_split_settings(path),
        load_seed_sets(path),
        load_model_grids(path),
    )


def compared_batches(scenario: str, settings: Settings) -> tuple[range, range]:
    """Return the batches before and after the change, numbered as in the full data.

    In the gradual scenario the batches of the transition are left out.
    """
    first, synthetic = settings.periods.tuning_batch, settings.synthetic
    after = synthetic.change_batch
    if scenario == "concept_gradual":
        after += synthetic.gradual_batches
    windows = range(first, synthetic.change_batch), range(after, synthetic.n_batches)
    if not all(windows):
        raise ValueError(
            f"there are no batches to compare before or after the change: training ends before "
            f"batch {first}, the change is in batch {synthetic.change_batch}"
        )
    return windows


# --- Calculations for one seed ---


@dataclass(frozen=True, eq=False)
class SeedResult:
    """Errors of the four models and of equal weights in one scenario and for one seed."""

    batch_errors: np.ndarray  # excess error, shape (batches after training, 5)
    period_errors: np.ndarray  # excess error before and after the change, shape (2, 5)
    correlations: np.ndarray  # correlations of the errors p_hat - p, shape (2, 4, 4)


def score_seed(seed: int, settings: Settings) -> dict[str, list[float]]:
    """Return the validation scores of all model settings for one seed."""
    # The training period is the same in every scenario, so any of them can be used here.
    data = generate("no_drift", settings.synthetic, seed)
    return validation_scores(
        data.X, data.y, data.model_columns, settings.periods, settings.grids, seed
    )


def evaluate_seed(seed: int, settings: Settings, chosen: dict[str, dict]) -> dict[str, SeedResult]:
    """Fit the models once and measure their errors in all scenarios."""
    data = generate("no_drift", settings.synthetic, seed)
    models = fit_models(data.X, data.y, data.model_columns, settings.periods, chosen, seed)
    return {
        scenario: _evaluate_scenario(generate(scenario, settings.synthetic, seed), models, settings)
        for scenario in SCENARIOS
    }


def _evaluate_scenario(data, models, settings: Settings) -> SeedResult:
    periods, size = settings.periods, settings.synthetic.batch_size
    stream = build_stream(models, data.X, data.y)
    fused = run(stream, EqualWeights(), NoCorrection(), settings.config).corrected
    p_hat = np.column_stack([stream.P, fused])
    p = data.p[periods.after_training]  # the true p never enters the Stream

    def errors(rows: slice) -> list[float]:
        return [excess_error(column, p[rows]) for column in p_hat[rows].T]

    windows = []
    for batches in compared_batches(data.scenario, settings):
        first, last = periods.stream_batch(batches[0]), periods.stream_batch(batches[-1])
        windows.append(slice(first * size, (last + 1) * size))
    return SeedResult(
        batch_errors=np.array([errors(slice(i, i + size)) for i in range(0, len(p), size)]),
        period_errors=np.array([errors(rows) for rows in windows]),
        correlations=np.array(
            [np.corrcoef(stream.P[rows] - p[rows, None], rowvar=False) for rows in windows]
        ),
    )


def _count_unfinished(function, seed: int):
    """Call function(seed) and return its result with the number of unfinished trainings.

    Every warning is still shown.
    """
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = function(seed)
    for item in caught:
        warnings.showwarning(item.message, item.category, item.filename, item.lineno)
    return result, sum(issubclass(item.category, ConvergenceWarning) for item in caught)


# --- The assumption ---


@dataclass(frozen=True)
class BestModel:
    """The best single model before and after the change."""

    before: str  # lowest excess error averaged over the seeds
    after: str
    changed_seeds: int  # number of seeds in which the best model is a different one
    n_seeds: int

    @property
    def is_replaced(self) -> bool:
        """True if the best model changes on average and in enough single seeds."""
        # The tolerance removes rounding errors such as 0.8 * 5 = 4.000000000000001.
        enough = self.changed_seeds >= REQUIRED_SEED_SHARE * self.n_seeds - 1e-9
        return self.before != self.after and enough


def find_best(period_errors: np.ndarray) -> BestModel:
    """Compare the four models. period_errors has shape (seeds, 2, 5), as in SeedResult."""
    models = period_errors[:, :, : len(SHORT_NAMES)]
    before, after = np.argmin(models.mean(axis=0), axis=1)
    per_seed = np.argmin(models, axis=2)
    changed = int(np.sum(per_seed[:, 0] != per_seed[:, 1]))
    return BestModel(SHORT_NAMES[before], SHORT_NAMES[after], changed, len(models))


def assumption_holds(best: dict[str, BestModel]) -> bool:
    return all(best[scenario].is_replaced for scenario in RELATION_SCENARIOS)


# --- The whole check ---


@dataclass(frozen=True, eq=False)
class CheckResult:
    """Results of all seeds. The first dimension of the arrays is the seed."""

    seeds: tuple[int, ...]
    mean_scores: dict[str, np.ndarray]  # validation Brier Score of every setting
    chosen: dict[str, dict]
    unfinished: int  # trainings stopped by the limit of iterations
    batch_errors: dict[str, np.ndarray]  # shape (seeds, batches, 5)
    period_errors: dict[str, np.ndarray]  # shape (seeds, 2, 5)
    correlations: dict[str, np.ndarray]  # shape (seeds, 2, 4, 4)

    @property
    def best(self) -> dict[str, BestModel]:
        return {scenario: find_best(errors) for scenario, errors in self.period_errors.items()}


def run_check(settings: Settings, workers: int = 1) -> CheckResult:
    """Choose one setting per model for all development seeds, then measure errors in each seed.

    Seeds are independent, so they can be calculated in several processes at once. The number of
    processes does not affect the result.
    """
    if workers == 1:
        return _run_check(settings, map)
    with ProcessPoolExecutor(workers) as pool:
        return _run_check(settings, pool.map)


def _run_check(settings: Settings, map_function) -> CheckResult:
    seeds = settings.seeds.development

    def for_every_seed(function):
        pairs = list(map_function(partial(_count_unfinished, function), seeds))
        return [result for result, _ in pairs], sum(count for _, count in pairs)

    scores, unfinished_scoring = for_every_seed(partial(score_seed, settings=settings))
    chosen = choose_settings(scores, settings.grids)
    results, unfinished_fitting = for_every_seed(
        partial(evaluate_seed, settings=settings, chosen=chosen)
    )

    def collect(name: str) -> dict[str, np.ndarray]:
        return {s: np.array([getattr(result[s], name) for result in results]) for s in SCENARIOS}

    return CheckResult(
        seeds=tuple(seeds),
        mean_scores={n: np.mean([score[n] for score in scores], axis=0) for n in MODEL_NAMES},
        chosen=chosen,
        unfinished=unfinished_scoring + unfinished_fitting,
        batch_errors=collect("batch_errors"),
        period_errors=collect("period_errors"),
        correlations=collect("correlations"),
    )


def edge_values(name: str, chosen: dict, grids: ModelGrids) -> list[str]:
    """Return the names of the settings whose chosen value is the smallest or largest one tried."""
    edges = []
    for parameter, values in getattr(grids, name).items():
        is_number = not isinstance(values[0], str)
        if is_number and len(values) > 1 and chosen[parameter] in (min(values), max(values)):
            edges.append(parameter)
    return edges


# --- Output ---


def save_tables(result: CheckResult, settings: Settings, output_dir: Path) -> list[Path]:
    """Save the results as CSV files with Polish headers."""
    error_rows, correlation_rows, best_rows, setting_rows = [], [], [], []
    for scenario in SCENARIOS:
        best = result.best[scenario]
        changed = "tak" if best.before != best.after else "nie"
        best_rows.append([scenario, best.before, best.after, changed, best.changed_seeds])
        windows = compared_batches(scenario, settings)
        for i, (period, batches) in enumerate(zip(PERIOD_NAMES, windows, strict=True)):
            errors = result.period_errors[scenario][:, i]
            key = [scenario, period, f"{batches[0]}-{batches[-1]}"]
            for j, column in enumerate(COLUMNS):
                # ddof=1: the seeds are a sample of all possible seeds.
                spread = errors[:, j].std(ddof=1) if len(errors) > 1 else float("nan")
                error_rows.append([*key, column, f"{errors[:, j].mean():.6f}", f"{spread:.6f}"])
            matrix = result.correlations[scenario][:, i].mean(axis=0)
            for name, row in zip(SHORT_NAMES, matrix, strict=True):
                correlation_rows.append([*key, name, *(f"{value:.4f}" for value in row)])

    for name, short_name in zip(MODEL_NAMES, SHORT_NAMES, strict=True):
        for values, score in zip(
            grid_settings(settings.grids, name), result.mean_scores[name], strict=True
        ):
            text = ", ".join(f"{key}={value}" for key, value in values.items())
            is_chosen = "tak" if values == result.chosen[name] else "nie"
            setting_rows.append([short_name, text, f"{score:.6f}", is_chosen])

    key = ["scenariusz", "okres", "paczki"]
    spread = "odchylenie standardowe między ziarnami"
    replaced = "liczba ziaren, w których najlepszy model się zmienił"
    tables = {
        "excess_error.csv": ([*key, "model", "średnia nadwyżka błędu", spread], error_rows),
        "error_correlations.csv": ([*key, "model", *SHORT_NAMES], correlation_rows),
        "best_model.csv": (
            ["scenariusz", "najlepszy przed", "najlepszy po", "inny średnio", replaced],
            best_rows,
        ),
        "chosen_settings.csv": (
            ["model", "ustawienie", "średni Brier Score na walidacji", "wybrane"],
            setting_rows,
        ),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, (header, rows) in tables.items():
        paths.append(output_dir / name)
        # The "sig" variant lets Excel recognise Polish letters.
        with open(paths[-1], "w", newline="", encoding="utf-8-sig") as file:
            csv.writer(file).writerows([header, *rows])
    return paths


def summary(result: CheckResult, settings: Settings) -> str:
    """Return a short report in Polish."""
    n_seeds = len(result.seeds)
    lines = [f"Ziarna rozwojowe: {result.seeds[0]}-{result.seeds[-1]}", "", "Wybrane ustawienia:"]
    for name, short_name in zip(MODEL_NAMES, SHORT_NAMES, strict=True):
        text = ", ".join(f"{key}={value}" for key, value in result.chosen[name].items())
        edges = ", ".join(edge_values(name, result.chosen[name], settings.grids)) or "brak"
        lines.append(f"  {short_name:<4} {text}  (na brzegu siatki: {edges})")
    lines += [f"Uczenia przerwane limitem iteracji: {result.unfinished}", ""]

    header = "".join(f"{column:>12}" for column in COLUMNS)
    lines.append(f"Średnia nadwyżka błędu x 1000\n{'':<30}{header}")
    for scenario in SCENARIOS:
        for i, period in enumerate(PERIOD_NAMES):
            means = result.period_errors[scenario][:, i].mean(axis=0)
            values = "".join(f"{1000 * value:>12.2f}".replace(".", ",") for value in means)
            lines.append(f"{scenario:<16} {period:<13}{values}")

    lines += ["", "Najlepszy pojedynczy model:"]
    for scenario, best in result.best.items():
        lines.append(
            f"  {scenario:<16} przed: {best.before:<4} po: {best.after:<4} "
            f"inny w {best.changed_seeds} z {n_seeds} ziaren"
        )
    outcome = "POTWIERDZONE" if assumption_holds(result.best) else "NIEPOTWIERDZONE"
    lines += ["", f"Założenie o zamianie miejsc na ziarnach rozwojowych: {outcome}"]
    return "\n".join(lines)


def main(
    config_path: Path = CONFIG_PATH, output_dir: Path = OUTPUT_DIR, workers: int | None = None
) -> CheckResult:
    """Run the check, save the tables and figures, and print a summary."""
    start = time.perf_counter()
    settings = load_settings(config_path)
    if workers is None:
        # Half of the processors, so that the computer stays usable.
        workers = min(len(settings.seeds.development), max(1, (os.cpu_count() or 2) // 2))
    result = run_check(settings, workers)
    save_tables(result, settings, output_dir)
    save_error_figures(
        {scenario: errors.mean(axis=0) for scenario, errors in result.batch_errors.items()},
        settings.periods.tuning_batch,
        len(result.seeds),
        settings.synthetic,
        output_dir,
    )
    print(summary(result, settings))
    print(f"\nTabele i wykresy: {output_dir}")
    seconds = f"{time.perf_counter() - start:.0f}"
    print(f"Czas: {seconds} s (procesy działające równolegle: {workers})")
    return result


if __name__ == "__main__":
    # Output redirected to a file may use an encoding without some Polish letters. Such a letter is
    # then replaced instead of stopping the program.
    sys.stdout.reconfigure(errors="replace")
    main()
