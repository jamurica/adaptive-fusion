"""Repeat the Elec2 check with other random seeds of the base models.

Random forest and MLP depend on random numbers, so another seed gives slightly different forecasts.
This check shows how much of the results of elec2_check comes from one such draw.

There are two variants. In the first one only the random numbers of the base models change. In the
second one the validation also chooses the settings of the models again for every seed. In both, the
settings of the fusion methods, delta and the blocks drawn for the intervals stay as in elec2_check.
The first seed is the one used there. All seeds are reported and none of them is chosen.

Run: python -m adaptive_fusion.elec2_seed_check
It needs data/elec2.csv and the tables of comparison_check. The test period is not read at all.
nba_check uses the same code for the NBA data.
"""

import os
import sys
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from functools import cached_property
from pathlib import Path

import numpy as np

from adaptive_fusion.base_model_check import CONFIG_PATH, SHORT_NAMES
from adaptive_fusion.config import ModelGrids
from adaptive_fusion.elec2_check import (
    CheckSettings,
    load_check_settings,
    run_base_models,
    run_fusion,
)
from adaptive_fusion.elec2_data import DATA_PATH, Elec2Data, load_elec2
from adaptive_fusion.fusion_check import EQUAL, FIXED, WITH, Key, write_tables
from adaptive_fusion.real_check import (
    BaseResult,
    RealCheckSettings,
    RealResult,
    change_helped,
    clearly_better,
    load_synthetic,
)
from adaptive_fusion.setting_choice import SYNTHETIC_DIR

OUTPUT_DIR = Path("results/elec2_seeds")
# Names of the variants, which are also names of folders, and their Polish descriptions.
KEPT, CHOSEN_AGAIN = "kept_settings", "chosen_again"
VARIANTS = {
    KEPT: "ustawienia modeli jak dziś",
    CHOSEN_AGAIN: "ustawienia modeli wybrane od nowa dla każdego ziarna",
}


@dataclass(frozen=True, eq=False)
class SeedCheck:
    """Results of one version of the features and one variant.

    The first seed is the one used in the main check, elec2_check or nba_check.
    """

    version: str
    variant: str
    seeds: tuple[int, ...]
    results: list[RealResult]  # one per seed
    same_choice: list[bool]  # would the validation choose the same model settings again?

    @property
    def main(self) -> RealResult:
        """The result of the main check. The settings and delta are taken from it."""
        return self.results[0]

    @cached_property
    def delta(self) -> float:
        return self.main.delta

    def errors(self, key: Key) -> np.ndarray:
        """Return the Brier Score of one method for every seed."""
        return np.array([result.error(key) for result in self.results])

    def raw_errors(self, model: str) -> np.ndarray:
        """Return the Brier Score of one base model without the correction for every seed."""
        column = SHORT_NAMES.index(model)
        return np.array([r.scores(r.base.stream.P[:, column])[0] for r in self.results])

    def differences(self, key: Key) -> np.ndarray:
        """Return the error minus the error of the constant step, seed by seed."""
        return self.errors(key) - self.errors(self.main.step)

    @cached_property
    def gains(self) -> list[tuple[float, float, float]]:
        """Compare the constant step in its setting of today with fixed weights for every seed."""
        fixed = Key(WITH, FIXED)
        # difference() subtracts its second argument, so minus means that the step is better.
        return [result.difference(self.main.step, fixed) for result in self.results]

    @cached_property
    def gains_from_equal(self) -> list[tuple[float, float, float]]:
        """The same comparison with equal weights."""
        equal = Key(WITH, EQUAL)
        return [result.difference(self.main.step, equal) for result in self.results]

    @property
    def answers(self) -> list[bool]:
        """Was changing the weights needed? The constant step keeps its setting of today."""
        pairs = zip(self.gains, self.gains_from_equal, strict=True)
        return [change_helped(*pair) for pair in pairs]

    @property
    def old_answers(self) -> list[bool]:
        """The answers of the older rule, which compared only with fixed optimised weights."""
        return [clearly_better(gain) for gain in self.gains]

    @property
    def answers_of_new_choices(self) -> list[bool]:
        """The same, but the best constant step is chosen again for every seed."""
        return [result.change_was_needed for result in self.results]


def frozen_grids(chosen: dict[str, dict]) -> ModelGrids:
    """Return grids that hold only the chosen setting of every model."""
    return ModelGrids(**{n: {k: [v] for k, v in values.items()} for n, values in chosen.items()})


def run_seeds(
    data: Elec2Data,
    settings: CheckSettings,
    version: str,
    synthetic: dict[str, tuple[str, str | None]],
    map_function=map,
    report: Callable[[str], None] = lambda text: None,
) -> dict[str, SeedCheck]:
    """Run both variants for the main seed and the numbers right after it."""
    first = settings.config.seed

    def fit_base(seeded: CheckSettings) -> BaseResult:
        return run_base_models(data, seeded, version, map_function)

    def fuse(base: BaseResult) -> RealResult:
        return run_fusion(base, settings, version, synthetic, map_function)

    seeds = range(first, first + settings.elec2.model_seeds)
    return compare_seeds(settings, version, seeds, fit_base, fuse, report)


def compare_seeds(
    settings: RealCheckSettings,
    version: str,
    seeds: Sequence[int],
    fit_base: Callable[[RealCheckSettings], BaseResult],
    fuse: Callable[[BaseResult], RealResult],
    report: Callable[[str], None] = lambda text: None,
) -> dict[str, SeedCheck]:
    """Run both variants for the given seeds. The first one must be the seed of the main check.

    fit_base fits the base models with the seed and the grids from the settings it gets. fuse runs
    the fusion methods on them, always with the settings of the main check.
    """
    if seeds[0] != settings.config.seed:
        raise ValueError(f"the first seed must be {settings.config.seed}, got {seeds[0]}")
    results: dict[str, list[RealResult]] = {KEPT: [], CHOSEN_AGAIN: []}
    same_choice, chosen = [], None
    for seed in seeds:
        seeded = replace(settings, config=replace(settings.config, seed=seed))
        base = fit_base(seeded)
        # fuse uses the main seed, so the intervals draw the same blocks for every seed.
        again = fuse(base)
        chosen = chosen or base.chosen
        same_choice.append(base.chosen == chosen)
        kept = again
        if not same_choice[-1]:
            # The validation chose other settings, but in this variant only the seed may change.
            kept = fuse(fit_base(replace(seeded, model_grids=frozen_grids(chosen))))
        results[KEPT].append(kept)
        results[CHOSEN_AGAIN].append(again)
        report(f"{again.heading}: ziarno {seed} gotowe.")
    return {
        variant: SeedCheck(version, variant, tuple(seeds), results[variant], same_choice)
        for variant in VARIANTS
    }


# --- Output ---


def _yes(value: bool) -> str:
    return "tak" if value else "nie"


def _spread(values: np.ndarray) -> float:
    # ddof=1: the seeds are a sample of all possible seeds.
    return float(values.std(ddof=1))


def method_rows(check: SeedCheck) -> list[list]:
    """Return one row for every row of the main table of elec2_check."""
    rows = []
    for row in check.main.main_rows:
        errors, differences = check.errors(row.key), check.differences(row.key)
        rows.append([row.method, row.choice, row.source, str(row.key.method)])
        rows[-1] += [float(errors[0]), float(errors.mean()), _spread(errors)]
        rows[-1] += [_spread(errors) / check.delta, float(differences.mean())]
        rows[-1] += [_spread(differences), _spread(differences) / check.delta]
        is_step = row.key == check.main.step
        rows[-1] += ["" if is_step else int(np.sum(differences < 0)), len(check.seeds)]
    return rows


def seed_rows(check: SeedCheck) -> list[list]:
    """Return the answer to the question about changing the weights for every seed."""
    rows = []
    for i, (seed, result) in enumerate(zip(check.seeds, check.results, strict=True)):
        answer, new_answer = check.answers[i], check.answers_of_new_choices[i]
        rows.append([seed, result.error(check.main.step), result.error(Key(WITH, FIXED))])
        rows[-1] += [*check.gains[i], _yes(answer), _yes(answer == check.answers[0])]
        rows[-1] += [str(result.step.method), *result.gain_from_change, _yes(new_answer)]
        rows[-1] += [_yes(new_answer == check.answers[0]), _yes(check.same_choice[i])]
        rows[-1] += [*check.gains_from_equal[i], _yes(check.old_answers[i])]
        rows[-1] += [*result.gain_from_equal, _yes(result.old_answer)]
    return rows


def save_tables(check: SeedCheck, output_dir: Path) -> list[Path]:
    """Save the results as CSV files with Polish headers."""
    keys = list(dict.fromkeys(row.key for row in check.main.main_rows))
    interval = ["różnica", "przybliżony przedział 95%, od", "przybliżony przedział 95%, do"]
    question = "czy zmienianie wag było potrzebne"
    raw = {name: check.raw_errors(name) for name in SHORT_NAMES}
    tables = {
        "methods.csv": (
            [
                "metoda",
                "ustawienie wybrane jako",
                "wybrane na",
                "ustawienie",
                "Brier Score, obecne ziarno",
                "średni Brier Score",
                "odchylenie standardowe między ziarnami",
                "odchylenie podzielone przez deltę",
                "średnia różnica względem stałego kroku",
                "odchylenie różnicy",
                "odchylenie różnicy podzielone przez deltę",
                "ziarna z mniejszym błędem niż stały krok",
                "liczba ziaren",
            ],
            method_rows(check),
        ),
        "seeds.csv": (
            [
                "ziarno",
                "Brier Score stałego kroku",
                "Brier Score stałych zoptymalizowanych wag",
                *interval,
                question,
                "odpowiedź jak dla obecnego ziarna",
                "stały krok wybrany od nowa",
                *(f"wybrany od nowa: {name}" for name in interval),
                f"wybrany od nowa: {question}",
                "wybrany od nowa: odpowiedź jak dla obecnego ziarna",
                "walidacja wybiera te same ustawienia modeli",
                *(f"równe wagi: {name}" for name in interval),
                "odpowiedź według starej zasady",
                *(f"wybrany od nowa, równe wagi: {name}" for name in interval),
                "wybrany od nowa: odpowiedź według starej zasady",
            ],
            seed_rows(check),
        ),
        "base_models.csv": (
            [
                "model bez korekty",
                "Brier Score, obecne ziarno",
                "średni Brier Score",
                "odchylenie standardowe między ziarnami",
                "odchylenie podzielone przez deltę",
            ],
            [
                [name, float(e[0]), float(e.mean()), _spread(e), _spread(e) / check.delta]
                for name, e in raw.items()
            ],
        ),
        "errors.csv": (
            ["ustawienie", *(f"ziarno {seed}" for seed in check.seeds)],
            [[str(key.method), *map(float, check.errors(key))] for key in keys],
        ),
    }
    return write_tables(tables, output_dir)


def _number(value: float, digits: int) -> str:
    return f"{value:.{digits}f}".replace(".", ",")


def summary(check: SeedCheck) -> str:
    """Return a short report in Polish."""
    n = len(check.seeds)
    lines = [f"=== {check.main.heading}, ziarna modeli {check.seeds[0]}-{check.seeds[-1]} ==="]
    lines.append(f"Wariant: {VARIANTS[check.variant]}")
    lines.append(f"delta z głównego sprawdzenia: {_number(check.delta, 7)}")
    lines.append("Brier Score i różnice względem stałego kroku x 1000:")
    head = f"{'średnio':>9}{'odch.':>8}{'różnica':>9}{'odch.':>8}{'lepsza':>9}"
    lines.append(f"{'ustawienie':<58}{head}")
    keys = dict.fromkeys(row.key for row in check.main.main_rows)
    for key in keys:
        errors, differences = 1000 * check.errors(key), 1000 * check.differences(key)
        numbers = f"{_number(errors.mean(), 2):>9}{_number(_spread(errors), 2):>8}"
        if key != check.main.step:
            numbers += f"{_number(differences.mean(), 2):>9}{_number(_spread(differences), 2):>8}"
            numbers += f"{f'{np.sum(differences < 0)} z {n}':>9}"
        lines.append(f"{key.method!s:<58}{numbers}")
    today = check.answers[0]
    lines.append(f"Czy zmienianie wag było potrzebne? Obecne ziarno: {_yes(today).upper()}")
    old = [result.old_answer for result in check.results]
    for text, answers, old_answers in (
        ("dzisiejsze ustawienie stałego kroku", check.answers, check.old_answers),
        ("stały krok wybrany od nowa", check.answers_of_new_choices, old),
    ):
        lines.append(f"  ta sama odpowiedź, {text}: {answers.count(today)} z {n} ziaren")
        lines.append(
            f"    odpowiedzi „tak”: {answers.count(True)} z {n}, "
            f"według starszej zasady {old_answers.count(True)} z {n}"
        )
    lines.append(
        f"Walidacja wybiera te same ustawienia modeli: {sum(check.same_choice)} z {n} ziaren"
    )
    spread = _spread(check.errors(check.main.step)) / check.delta
    lines.append(f"Odchylenie błędu stałego kroku: {_number(spread, 1)} delty")
    return "\n".join(lines)


def main(
    config_path: Path = CONFIG_PATH,
    data_path: Path = DATA_PATH,
    synthetic_dir: Path = SYNTHETIC_DIR,
    output_dir: Path = OUTPUT_DIR,
    workers: int | None = None,
) -> dict[str, dict[str, SeedCheck]]:
    """Run both versions of the features, save the tables and print a summary."""
    start = time.perf_counter()
    if not data_path.exists():
        sys.exit(f"Brakuje pliku {data_path}. Uruchom: python -m adaptive_fusion.elec2_data")
    settings = load_check_settings(config_path)
    synthetic, _ = load_synthetic(synthetic_dir)
    data = load_elec2(data_path, settings.elec2)
    # Half of the processors, so that the computer stays usable.
    workers = workers or max(1, (os.cpu_count() or 2) // 2)
    checks = {}
    with ProcessPoolExecutor(workers) as pool:
        for version in settings.elec2.features:
            checks[version] = run_seeds(data, settings, version, synthetic, pool.map, report=print)
            for variant, check in checks[version].items():
                save_tables(check, output_dir / version / variant)
                print(f"\n{summary(check)}\n")
    print(f"Tabele: {output_dir}")
    seconds = f"{time.perf_counter() - start:.0f}"
    print(f"Czas: {seconds} s (procesy działające równolegle: {workers})")
    return checks


if __name__ == "__main__":
    # Output redirected to a file may use an encoding without some Polish letters. Such a letter is
    # then replaced instead of stopping the program.
    sys.stdout.reconfigure(errors="replace")
    main()
