"""Repeat the Elec2 check with other random seeds of the base models.

Random forest and MLP depend on random numbers, so another seed gives slightly different forecasts.
This check shows how much of the results of elec2_check comes from one such draw.

There are two variants. In the first one only the random numbers of the base models change. In the
second one the validation also chooses the settings of the models again for every seed. In both, the
settings of the fusion methods, delta and the blocks drawn for the intervals stay as in elec2_check.
The first seed is the one used there. All seeds are reported and none of them is chosen.

Run: python -m adaptive_fusion.elec2_seed_check
It needs data/elec2.csv and the tables of comparison_check. The test period is not read at all.
nba_check and bank_check use the same code for their data.
"""

import os
import sys
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from functools import cached_property
from pathlib import Path
from typing import NamedTuple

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
from adaptive_fusion.fusion_check import EQUAL, FIXED, WITH, WITHOUT, Key, write_tables
from adaptive_fusion.real_check import (
    BaseResult,
    Estimate,
    RealCheckSettings,
    RealResult,
    change_helped,
    clearly_better,
    estimate_text,
    load_synthetic,
    seed_bootstrap,
)
from adaptive_fusion.setting_choice import SYNTHETIC_DIR

OUTPUT_DIR = Path("results/elec2_seeds")
# Names of the variants, which are also names of folders, and their Polish descriptions.
KEPT, CHOSEN_AGAIN = "kept_settings", "chosen_again"
VARIANTS = {
    KEPT: "ustawienia modeli jak dziś",
    CHOSEN_AGAIN: "ustawienia modeli wybrane od nowa dla każdego ziarna",
}


ALL_SEEDS, MAIN_SEED = slice(None), slice(1)

YES, NEGLIGIBLE = "tak", "tak, ale zysk jest pomijalny"
NOT_SHOWN = "nie wykazano, że zmienianie wag było potrzebne"


def always(key: Key) -> Callable[[RealResult], Key]:
    """Choose the same method for every seed."""
    return lambda result: key


def best_step(result: RealResult) -> Key:
    return result.step


class Verdict(NamedTuple):
    """One answer for all seeds: was changing the weights needed?"""

    from_fixed: Estimate  # constant step minus fixed optimised weights
    from_equal: Estimate  # constant step minus equal weights
    delta: float

    @property
    def needed(self) -> bool:
        return change_helped(self.from_fixed, self.from_equal)

    @property
    def text(self) -> str:
        """A clear gain smaller than delta is negligible. The smaller of the two gains decides."""
        if not self.needed:
            return NOT_SHOWN
        smaller = min(-self.from_fixed.value, -self.from_equal.value)
        return NEGLIGIBLE if smaller < self.delta else YES


@dataclass(frozen=True, eq=False)
class SeedCheck:
    """Results of one version of the features and one variant.

    The first seed is the one used in the main check, elec2_check, nba_check or bank_check.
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

    def pooled(
        self,
        first: Callable[[RealResult], Key],
        second: Callable[[RealResult], Key] | None = None,
        block: int | None = None,
        by_batch: bool = False,
        seeds: slice = ALL_SEEDS,
    ) -> Estimate:
        """Return the mean over the seeds of the first error minus the second one, or of the first.

        first and second choose a method in the result of one seed, so the best constant step may
        differ between the seeds. With by_batch every batch counts the same, and not every row.
        """
        results = self.results[seeds]
        values = np.array([result.batch_errors(first(result)) for result in results])
        if second is not None:
            values = values - [result.batch_errors(second(result)) for result in results]
        return self.interval_of(values, block, by_batch)

    def interval_of(
        self, values: np.ndarray, block: int | None = None, by_batch: bool = False
    ) -> Estimate:
        """Return the mean of values with the common interval: one row per seed, all batches."""
        settings = self.main.settings
        return seed_bootstrap(
            values[:, settings.scored],
            block or settings.bootstrap_block,
            settings.bootstrap_samples,
            settings.config.seed,
            None if by_batch else self.main.sizes[settings.scored],
        )

    def verdict(
        self,
        step: Callable[[RealResult], Key] | None = None,
        block: int | None = None,
        by_batch: bool = False,
        seeds: slice = ALL_SEEDS,
    ) -> "Verdict":
        """Answer once for all seeds. The best constant step is chosen again for every seed."""
        step = step or best_step
        fixed, equal = (
            self.pooled(step, always(Key(WITH, name)), block, by_batch, seeds)
            for name in (FIXED, EQUAL)
        )
        return Verdict(fixed, equal, self.delta)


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
    variants: Sequence[str] = (KEPT, CHOSEN_AGAIN),
) -> dict[str, SeedCheck]:
    """Run the variants for the given seeds. The first one must be the seed of the main check.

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
        if not same_choice[-1] and KEPT in variants:
            # The validation chose other settings, but in this variant only the seed may change.
            kept = fuse(fit_base(replace(seeded, model_grids=frozen_grids(chosen))))
        results[KEPT].append(kept)
        results[CHOSEN_AGAIN].append(again)
        report(f"{again.heading}: ziarno {seed} gotowe.")
    return {
        variant: SeedCheck(version, variant, tuple(seeds), results[variant], same_choice)
        for variant in variants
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


MEAN_COLUMNS = [
    "metoda",
    "ustawienie wybrane jako",
    "wybrane na",
    "ustawienie",
    "Brier Score, główne ziarno",
    "średni Brier Score",
    "odchylenie standardowe między ziarnami",
    "ruch wag, główne ziarno",
    "średni ruch wag",
    "średnia różnica względem stałego kroku",
]
EXCESS_COLUMNS = [
    "metoda",
    "ustawienie z danych syntetycznych",
    "strata w deltach, główne ziarno",
    "średnia strata w deltach",
    "ziarna ze stratą do 1 delty",
    "liczba ziaren",
]


def mean_rows(check: SeedCheck) -> list[list]:
    """Average the errors and the movement of the weights over the seeds, not the forecasts."""
    rows = []
    for row in check.main.main_rows:
        errors = check.errors(row.key)
        movements = np.array([result.movement(row.key) for result in check.results])
        rows.append([row.method, row.choice, row.source, str(row.key.method)])
        rows[-1] += [float(errors[0]), float(errors.mean()), float(errors.std(ddof=1))]
        rows[-1] += [float(movements[0]), float(movements.mean())]
        rows[-1].append(float(check.differences(row.key).mean()))
    return rows


def excess_rows(check: SeedCheck) -> list[list]:
    every = [result.synthetic_excess(check.delta) for result in check.results]
    rows = []
    for name, label in every[0]:
        values = np.array([excess[name, label] for excess in every])
        rows.append([name, label, float(values[0]), float(values.mean())])
        rows[-1] += [int(np.sum(values <= 1)), len(values)]
    return rows


class Comparison(NamedTuple):
    """One error minus another one, for all seeds together and for every seed alone."""

    name: str
    all_seeds: Estimate
    main_seed: Estimate
    n_better: int  # seeds in which the first error is clearly smaller
    n_seeds: int


def compare_errors(
    check: SeedCheck,
    name: str,
    first: Callable[[RealResult], np.ndarray],
    second: Callable[[RealResult], np.ndarray],
) -> Comparison:
    """first and second return the errors of every tuning batch for the result of one seed."""
    values = np.array([first(result) - second(result) for result in check.results])
    alone = [check.interval_of(row[None]) for row in values]
    n_better = sum(clearly_better(estimate) for estimate in alone)
    return Comparison(name, check.interval_of(values), alone[0], n_better, len(alone))


def step_errors(result: RealResult) -> np.ndarray:
    return result.batch_errors(result.step)


def frozen_errors(result: RealResult) -> np.ndarray:
    return result.forecast_errors(result.frozen_step.forecast)


def recent_share_errors(result: RealResult) -> np.ndarray:
    return result.forecast_errors(result.recent_share)


def errors_of(key: Key) -> Callable[[RealResult], np.ndarray]:
    return lambda result: result.batch_errors(key)


def recent_share_comparisons(check: SeedCheck) -> list[Comparison]:
    """Compare methods with the correction with the recent share of class 1, which has no model."""
    methods = {name: errors_of(Key(WITH, name)) for name in (*SHORT_NAMES, EQUAL)}
    methods["najlepszy stały krok"] = step_errors
    return [
        compare_errors(check, name, errors, recent_share_errors) for name, errors in methods.items()
    ]


def frozen_comparisons(check: SeedCheck) -> list[Comparison]:
    """Divide the gain of the constant step into the later changes and the better start.

    Every seed keeps its own setting of the constant step, chosen when the weights could change.
    """
    fixed, equal = (errors_of(Key(WITH, name)) for name in (FIXED, EQUAL))
    return [
        compare_errors(check, "zwykły minus zatrzymany", step_errors, frozen_errors),
        compare_errors(check, f"zatrzymany minus {FIXED}", frozen_errors, fixed),
        compare_errors(check, f"zatrzymany minus {EQUAL}", frozen_errors, equal),
    ]


def comparison_table(comparisons: list[Comparison], name: str) -> tuple[list, list]:
    ends = ["przybliżony przedział 95%, od", "przybliżony przedział 95%, do"]
    header = [name, "różnica, wszystkie ziarna", *ends]
    header += ["różnica, główne ziarno", *(f"główne ziarno: {end}" for end in ends)]
    header += ["ziarna z wyraźnie mniejszym błędem", "liczba ziaren"]
    rows = [[c.name, *c.all_seeds, *c.main_seed, c.n_better, c.n_seeds] for c in comparisons]
    return header, rows


def level_rows(check: SeedCheck) -> list[list]:
    """Return the Brier Score of the forecasts that are not in the other tables."""
    rows = []
    for name, errors in (
        ("udział klasy 1 w ostatnich paczkach", recent_share_errors),
        ("najlepszy stały krok", step_errors),
        ("najlepszy stały krok zatrzymany po rozgrzewce", frozen_errors),
    ):
        values = np.array([errors(result) for result in check.results])
        rows.append([name, *check.interval_of(values), check.interval_of(values[:1]).value])
    return rows


def verdict_rows(check: SeedCheck, blocks: Sequence[int]) -> list[list]:
    """Return the common answer first, and then the same with one thing changed at a time."""
    first, today = blocks[0], always(check.main.step)
    again, kept = "wybrany od nowa dla każdego ziarna", f"zawsze {check.main.step.method}"
    main_seed = f"tylko ziarno {check.seeds[0]}"
    cases = [(again, "wszystkie", "obserwacje", first, {})]
    cases.append((kept, "wszystkie", "obserwacje", first, {"step": today}))
    cases.append((again, main_seed, "obserwacje", first, {"seeds": MAIN_SEED}))
    cases.append((again, "wszystkie", "paczki", first, {"by_batch": True}))
    cases += [(again, "wszystkie", "obserwacje", block, {}) for block in blocks[1:]]
    rows = []
    for step, seeds, weighting, block, options in cases:
        verdict = check.verdict(block=block, **options)
        rows.append([step, seeds, weighting, block, *verdict.from_fixed, *verdict.from_equal])
        rows[-1] += [f"{verdict.delta:.7f}", verdict.text]
        rows[-1].append(YES if clearly_better(verdict.from_fixed) else NOT_SHOWN)
    return rows


def batch_error_rows(check: SeedCheck) -> list[list]:
    """Return the errors behind the answer, so that another rule needs no new calculations."""
    settings, rows = check.main.settings, []
    for seed, result in zip(check.seeds, check.results, strict=True):
        keys = [result.step, check.main.step, result.step_without]
        keys += [Key(how, name) for name in (FIXED, EQUAL) for how in (WITH, WITHOUT)]
        errors = np.column_stack([result.batch_errors(key) for key in keys])
        for i in range(settings.scored.start, settings.scored.stop):
            # As texts, because write_tables would round the numbers.
            texts = [repr(float(value)) for value in errors[i]]
            rows.append([seed, settings.tuning_batch + i, int(result.sizes[i]), *texts])
    return rows


def save_verdict(check: SeedCheck, output_dir: Path, blocks: Sequence[int]) -> list[Path]:
    """Save the common answer of all seeds. The first length of the blocks is the main one."""
    ends = ["przybliżony przedział 95%, od", "przybliżony przedział 95%, do"]
    tables = {
        "verdict.csv": (
            ["stały krok", "ziarna", "tyle samo ważą", "długość bloku"]
            + ["stały krok minus stałe zoptymalizowane wagi", *ends]
            + ["stały krok minus równe wagi", *(f"równe wagi: {end}" for end in ends)]
            + ["delta", "czy zmienianie wag było potrzebne", "według starszej zasady"],
            verdict_rows(check, blocks),
        ),
        "batch_errors.csv": (
            ["ziarno", "paczka", "obserwacje", "stały krok wybrany dla ziarna"]
            + ["stały krok z głównego ziarna", "stały krok bez korekty wybrany dla ziarna"]
            + [f"{n}{how}" for n in (FIXED, EQUAL) for how in ("", " bez korekty")],
            batch_error_rows(check),
        ),
        "recent_share.csv": comparison_table(
            recent_share_comparisons(check), "metoda z korektą minus udział z ostatnich paczek"
        ),
        "frozen_step.csv": comparison_table(
            frozen_comparisons(check), "stały krok z wagami zatrzymanymi po rozgrzewce"
        ),
        "extra_errors.csv": (
            ["prognoza", "Brier Score, wszystkie ziarna", *ends, "Brier Score, główne ziarno"],
            level_rows(check),
        ),
    }
    return write_tables(tables, output_dir)


def verdict_summary(check: SeedCheck) -> str:
    """Return the common answer in Polish."""
    verdict, n = check.verdict(), len(check.seeds)
    seeds = "Werdykt dla jednego ziarna" if n == 1 else f"Jeden werdykt z {n} ziaren"
    lines = [f"{seeds}. Czy zmienianie wag było potrzebne? {verdict.text}"]
    for name, value in ((FIXED, verdict.from_fixed), (EQUAL, verdict.from_equal)):
        lines.append(f"  Stały krok minus {name}, x 1000: {estimate_text(value, 2, 1000)}")
    lines.append(f"  delta x 1000: {_number(1000 * verdict.delta, 2)}")
    for name, value, low, high, main in level_rows(check):
        lines.append(f"{name}: Brier {estimate_text(Estimate(value, low, high), 4)}")
        lines[-1] += f", główne ziarno {_number(main, 4)}"
    window = check.main.settings.fusion.correction_window
    for title, comparisons in (
        (f"Z korektą minus udział klasy 1 z ostatnich {window} paczek", recent_share_comparisons),
        ("Stały krok zatrzymany po rozgrzewce (tylko opis)", frozen_comparisons),
    ):
        lines.append(f"{title}, x 1000:")
        for c in comparisons(check):
            text = f"{estimate_text(c.all_seeds, 2, 1000)}, wyraźnie mniej w {c.n_better} z {n}"
            lines.append(f"  {c.name:<42}{text}")
    return "\n".join(lines)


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
            again = checks[version][CHOSEN_AGAIN]
            save_verdict(again, output_dir / version, [settings.bootstrap_block])
            print(f"{verdict_summary(again)}\n")
    print(f"Tabele: {output_dir}")
    seconds = f"{time.perf_counter() - start:.0f}"
    print(f"Czas: {seconds} s (procesy działające równolegle: {workers})")
    return checks


if __name__ == "__main__":
    # Output redirected to a file may use an encoding without some Polish letters. Such a letter is
    # then replaced instead of stopping the program.
    sys.stdout.reconfigure(errors="replace")
    main()
