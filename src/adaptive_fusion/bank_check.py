"""Compare all fusion methods on the tuning period of the Bank Marketing data.

The steps are the same as in nba_check: the settings of the base models are chosen on the last part
of the training period, the frozen models predict the tuning period, and all fusion methods are run
on these forecasts. The first third of the tuning batches is a warm-up. The test period is read only
by the integrity check.

The share of yes changes strongly in these data. An extra table therefore shows how much is gained
by the correction and how much by changing the weights.

Everything is repeated for several seeds of the base models, and the settings of the models are
chosen again for each of them. The main tables show the first seed.

Run: python -m adaptive_fusion.bank_check [--seeds 1]
It needs data/bank and the tables of comparison_check.
"""

import argparse
import csv
import os
import sys
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np

from adaptive_fusion import elec2_seed_check
from adaptive_fusion.bank_data import (
    DATA_PATH,
    DOI,
    BankData,
    IntegrityError,
    bank_periods,
    check_integrity,
    load_bank,
    read_table,
)
from adaptive_fusion.bank_features import build_features, learn_categories
from adaptive_fusion.bank_figures import save_correction_figure
from adaptive_fusion.base_model_check import CONFIG_PATH, SHORT_NAMES
from adaptive_fusion.base_models import MODEL_NAMES, build_stream
from adaptive_fusion.comparison_check import STEP
from adaptive_fusion.config import (
    BankSettings,
    Config,
    load_bank_settings,
    load_config,
    load_fusion_settings,
    load_method_grids,
    load_model_grids,
)
from adaptive_fusion.elec2_seed_check import (
    ALL_SEEDS,
    CHOSEN_AGAIN,
    EXCESS_COLUMNS,
    MAIN_SEED,
    MEAN_COLUMNS,
    SeedCheck,
    always,
    best_step,
    compare_seeds,
    excess_rows,
    mean_rows,
    save_verdict,
    verdict_summary,
)
from adaptive_fusion.fusion_check import EQUAL, FIXED, SHARE, WITH, WITHOUT, Key, write_tables
from adaptive_fusion.real_check import (
    ACCURATE,
    INTERVAL_ENDS,
    BaseResult,
    Estimate,
    RealCheckSettings,
    RealResult,
    block_bootstrap,
    block_lines,
    block_tables,
    choose_and_fit,
    clearly_better_models,
    estimate_text,
    load_synthetic,
    number_text,
    run_methods,
    save_figures,
    save_tables,
    summary,
)
from adaptive_fusion.reference_methods import past_class_share
from adaptive_fusion.setting_choice import SYNTHETIC_DIR
from adaptive_fusion.split import Periods

OUTPUT_DIR = Path("results/bank")

# An error smaller by more than this part of the best reference point probably means a leak.
SUSPICIOUS_GAIN = 0.25
N_LARGEST = 3  # largest scored batches whose share of the calls is reported

MONTH_NAMES = "sty lut mar kwi maj cze lip sie wrz paź lis gru".split()

ALWAYS_NO, TRAINING_SHARE = "zawsze „nie”", "udział „tak” w uczeniu"


@dataclass(frozen=True)
class BankCheckSettings(RealCheckSettings):
    """Everything the check reads from the config file, and the periods found in the data."""

    bank: BankSettings
    periods: Periods
    month_starts: dict[str, int]  # first batch that begins in every month

    name = "Bank Marketing"
    batch_label = "numer paczki (liczony od 0); linie pionowe: początki miesięcy 2009 roku"
    error_block = 5

    @property
    def tuning_batch(self) -> int:
        return self.periods.tuning_batch

    @property
    def first_scored_batch(self) -> int:
        """The first third of the tuning batches, rounded down, is the warm-up."""
        return self.tuning_batch + (self.test_batch - self.tuning_batch) // 3

    @property
    def test_batch(self) -> int:
        return self.periods.test_batch

    @property
    def bootstrap_block(self) -> int:
        return self.bank.bootstrap_block

    @property
    def bootstrap_samples(self) -> int:
        return self.bank.bootstrap_samples

    @property
    def blocks(self) -> list[int]:
        """All lengths of the drawn blocks, the main one first."""
        return [self.bank.bootstrap_block, *self.bank.bootstrap_other_blocks]

    @property
    def borders(self) -> dict[int, str]:
        """Short names of the months. The whole tuning period lies in one year."""
        return {batch: MONTH_NAMES[int(m[5:]) - 1] for m, batch in self.month_starts.items()}


def load_check_settings(path: Path, data: BankData) -> BankCheckSettings:
    config, bank = load_config(path), load_bank_settings(path)
    return BankCheckSettings(
        config=config,
        model_grids=load_model_grids(path),
        fusion=load_fusion_settings(path),
        method_grids=load_method_grids(path),
        **data_settings(data, bank, config),
    )


def data_settings(data: BankData, bank: BankSettings, config: Config) -> dict:
    """Return the settings that depend on the calls."""
    months = data.month[list(data.batch_starts)].tolist()
    return {
        "bank": bank,
        "periods": bank_periods(data, bank, config.label_delay, config.batch_size),
        "month_starts": {month: months.index(month) for month in dict.fromkeys(months)},
    }


# --- Base models ---


@dataclass(frozen=True, eq=False)
class PreparedData:
    """The features of one version. The duration and the month of the calls are not here."""

    version: str
    X_choice: np.ndarray  # categories only from the calls before the validation
    X: np.ndarray  # categories from the whole training period
    y: np.ndarray


def prepare(data: BankData, settings: BankCheckSettings, version: str) -> PreparedData:
    """Build the features. They do not depend on the seed."""
    names, periods = settings.bank.features[version], settings.periods
    X_choice, X = (
        build_features(data.columns, names, learn_categories(data.columns, names, rows))
        for rows in (periods.fitting, periods.training)
    )
    return PreparedData(version, X_choice, X, data.y)


@dataclass(frozen=True, eq=False)
class BankBaseResult(BaseResult):
    """The base models together with the share of yes in the training period."""

    training_share: float


def run_base_models(
    data: PreparedData, settings: BankCheckSettings, map_function=map
) -> BankBaseResult:
    """Choose the settings, fit the models on the training period and predict the tuning one."""
    periods, y = settings.periods, data.y
    fitted = choose_and_fit(data.X, y, periods, settings, map_function, data.X_choice)
    stream = build_stream(fitted.models, data.X, y)
    return BankBaseResult(
        scores=fitted.scores,
        chosen=fitted.chosen,
        unfinished=fitted.unfinished,
        stream=stream,
        class_share=past_class_share(stream, fitted.models.y_training, settings.config),
        training_share=float(y[periods.training].mean()),
    )


# --- Results ---


@dataclass(frozen=True, eq=False)
class BankResult(RealResult):
    """Everything the tables and figures of one version of the features need."""

    version: str

    @property
    def heading(self) -> str:
        return f"Bank Marketing, cechy {self.version}"

    @property
    def figure_title(self) -> str:
        return self.heading

    @property
    def references(self) -> dict[str, np.ndarray]:
        base = self.base
        return {
            TRAINING_SHARE: np.full(len(base.stream.y), base.training_share),
            SHARE: base.class_share,
        }

    @property
    def guesses(self) -> dict[str, np.ndarray]:
        return {ALWAYS_NO: np.zeros(len(self.base.stream.y))}

    @cached_property
    def corrected_against_references(self) -> list[tuple[str, str, str, Estimate]]:
        """The same as against_references, for the base models with the correction."""
        return self.compare_with_references(
            {name: self.runs[Key(WITH, name)].forecast for name in SHORT_NAMES}
        )

    def reference_rows(self) -> list[list]:
        always_no = self.scores(self.guesses[ALWAYS_NO])[2]
        return [
            [ALWAYS_NO, "", "", always_no],
            [TRAINING_SHARE, *self.scores(self.references[TRAINING_SHARE])],
        ]

    @property
    def suspicious_models(self) -> list[str]:
        """Models whose error is so small that a leak should be looked for."""
        best = min(self.scores(p)[0] for p in self.references.values())
        columns = zip(SHORT_NAMES, self.base.stream.P.T, strict=True)
        return [name for name, p in columns if self.scores(p)[0] < (1 - SUSPICIOUS_GAIN) * best]

    def base_notes(self) -> list[str]:
        lines = [
            f"UWAGA: {name} ma podejrzanie mały błąd. Sprawdź, czy nie ma wycieku."
            for name in self.suspicious_models
        ]
        for text, rows in (
            ("bez korekty", self.against_references),
            ("z korektą", self.corrected_against_references),
        ):
            better = ", ".join(clearly_better_models(rows)) or "żaden"
            lines.append(f"Modele {text} wyraźnie lepsze od obu stałych prognoz (Brier): {better}")
        return lines

    @cached_property
    def batch_mean_rows(self) -> list[list]:
        """Compare the main table with plain means, in which every batch counts the same."""
        settings, rows = self.settings, []
        draw = settings.bootstrap_block, settings.bootstrap_samples, settings.config.seed
        step = self.batch_errors(self.step)[settings.scored]
        for row in self.main_rows:
            errors = self.batch_errors(row.key)[settings.scored]
            weighted = Estimate(*self.difference(row.key))
            plain = Estimate(float((errors - step).mean()), *block_bootstrap(errors - step, *draw))
            rows.append([row.method, row.choice, row.source, str(row.key.method)])
            rows[-1] += [self.error(row.key), float(errors.mean()), *weighted, *plain]
            rows[-1].append("" if row.key == self.step else _agreement(weighted, plain))
        return rows

    def extra_tables(self) -> dict[str, tuple[list, list]]:
        names = ("model", "punkt odniesienia", "miara", "różnica", *INTERVAL_ENDS)
        rows = [
            [text, *row[:3], *row[3]]
            for text, found in (
                (WITHOUT, self.against_references),
                (WITH, self.corrected_against_references),
            )
            for row in found
        ]
        return {
            "references.csv": (["korekta", *names], rows),
            "batch_means.csv": (
                ["metoda", "ustawienie wybrane jako", "wybrane na", "ustawienie"]
                + ["Brier Score", "Brier Score, zwykła średnia po paczkach"]
                + ["różnica względem stałego kroku", *INTERVAL_ENDS]
                + ["różnica, zwykła średnia po paczkach"]
                + [f"zwykła średnia: {end}" for end in INTERVAL_ENDS]
                + ["zgodność obu średnich"],
                self.batch_mean_rows,
            ),
            **block_tables(self, self.settings.blocks),
        }

    def extra_lines(self) -> list[str]:
        lines = ["", "Zwykła średnia po paczkach zamiast ważonej liczbą rozmów, różnice x 1000:"]
        for row in self.batch_mean_rows:
            if row[-1] not in ("", AGREE):
                weighted, plain = (
                    estimate_text(Estimate(*row[i : i + 3]), 2, 1000) for i in (6, 9)
                )
                lines.append(f"  {row[3]} ({row[2]}): {weighted}, zwykła {plain}: {row[-1]}")
        if len(lines) == 2:
            lines.append("  wszystkie wiersze głównej tabeli zgodne")
        return lines + block_lines(self, self.settings.bank.bootstrap_other_blocks)


AGREE, OTHER_SIGN = "zgodne", "inny znak różnicy"
OTHER_CLARITY = "ten sam znak, ale tylko jedna różnica jest wyraźna"


def _agreement(first: Estimate, second: Estimate) -> str:
    if first.value * second.value < 0:
        return OTHER_SIGN
    return AGREE if first.is_clear == second.is_clear else OTHER_CLARITY


def run_seeds(
    data: PreparedData,
    settings: BankCheckSettings,
    synthetic: dict[str, tuple[str, str | None]],
    n_seeds: int,
    map_function=map,
    report: Callable[[str], None] = lambda text: None,
) -> SeedCheck:
    """Run the check for the main seed and the numbers right after it.

    The settings of the base models are chosen again for every seed.
    """

    def fit_base(seeded: BankCheckSettings) -> BankBaseResult:
        return run_base_models(data, seeded, map_function)

    def fuse(base: BankBaseResult) -> BankResult:
        runs, found = run_methods(base, settings, synthetic, map_function)
        return BankResult(settings, base, runs, found, data.version)

    first = settings.config.seed
    seeds = range(first, first + n_seeds)
    checks = compare_seeds(
        settings, data.version, seeds, fit_base, fuse, report, variants=[CHOSEN_AGAIN]
    )
    return checks[CHOSEN_AGAIN]


# --- Correction and weights ---

SEED_CHOICES = (("wszystkie", ALL_SEEDS), ("tylko główne", MAIN_SEED))


def best_step_without(result: RealResult) -> Key:
    return result.step_without


def correction_table(check: SeedCheck) -> list[list]:
    """Return the Brier Score with and without the correction, with common intervals.

    The constant step is chosen again for every seed, and separately without the correction.
    """
    methods = (
        (EQUAL, always(Key(WITHOUT, EQUAL)), always(Key(WITH, EQUAL))),
        (FIXED, always(Key(WITHOUT, FIXED)), always(Key(WITH, FIXED))),
        (f"najlepszy {STEP}", best_step_without, best_step),
    )
    rows = []
    for name, *choices in methods:
        for text, seeds in SEED_CHOICES:
            values = [check.pooled(choice, seeds=seeds) for choice in choices]
            rows.append([name, text, *values[0], *values[1]])
    return rows


def gain_rows(check: SeedCheck) -> list[list]:
    """Say what is gained by the correction and what by changing the weights. Plus is better."""
    comparisons = [("korekta przy równych wagach", Key(WITHOUT, EQUAL), always(Key(WITH, EQUAL)))]
    for correction, step in ((WITH, best_step), (WITHOUT, best_step_without)):
        text = "z korektą" if correction == WITH else "bez korekty"
        for name in (EQUAL, FIXED):
            comparisons.append(
                (f"zmienianie wag {text}, względem: {name}", Key(correction, name), step)
            )
    rows = []
    for name, reference, method in comparisons:
        for text, seeds in SEED_CHOICES:
            for by_batch in (False, True):
                gain = check.pooled(always(reference), method, by_batch=by_batch, seeds=seeds)
                rows.append([name, text, "paczki" if by_batch else "rozmowy", *gain])
                rows[-1].append("tak" if gain.low > 0 else "nie")
    return rows


CORRECTION, CHOICE, CHANGE = "korekta", "dobór wag", "zmienianie wag"


def order_rows(check: SeedCheck) -> list[list]:
    """Divide the whole gain into three parts, in both orders. Plus is better.

    The whole gain goes from equal weights without the correction to the best constant step with it.
    The parts of one order add up to it. Choosing the weights means fixed optimised weights in place
    of equal ones, and changing them means the constant step in place of fixed optimised weights.
    """
    equal, fixed = (
        {how: always(Key(how, name)) for how in (WITHOUT, WITH)} for name in (EQUAL, FIXED)
    )
    step = {WITHOUT: best_step_without, WITH: best_step}
    orders = {
        "najpierw korekta": (
            (CORRECTION, equal[WITHOUT], equal[WITH]),
            (CHOICE, equal[WITH], fixed[WITH]),
            (CHANGE, fixed[WITH], step[WITH]),
        ),
        "najpierw wagi": (
            (CHOICE, equal[WITHOUT], fixed[WITHOUT]),
            (CHANGE, fixed[WITHOUT], step[WITHOUT]),
            (CORRECTION, step[WITHOUT], step[WITH]),
        ),
    }
    rows = []
    for text, seeds in SEED_CHOICES:
        whole = check.pooled(equal[WITHOUT], step[WITH], seeds=seeds)
        for order, parts in orders.items():
            for name, before, after in parts:
                gain = check.pooled(before, after, seeds=seeds)
                rows.append([order, name, text, *gain, 100 * gain.value / whole.value])
            rows.append([order, "razem", text, *whole, 100.0])
    return rows


@dataclass(frozen=True)
class LargeBatches:
    """How much of the result comes from a few large batches."""

    largest: list[int]  # numbers of the largest scored batches
    share: float  # their part of all scored calls
    n_batches: int
    # Batches in which the constant step has a smaller error, by the reference: for the main seed,
    # and with the errors averaged over all seeds.
    wins: dict[str, tuple[int, int]]


def large_batches(check: SeedCheck) -> LargeBatches:
    settings = check.main.settings
    sizes = check.main.sizes[settings.scored]
    largest = np.argsort(-sizes, kind="stable")[:N_LARGEST]
    wins = {}
    for name in (EQUAL, FIXED):
        differences = np.array(
            [r.batch_errors(r.step) - r.batch_errors(Key(WITH, name)) for r in check.results]
        )[:, settings.scored]
        wins[name] = tuple(
            int(np.sum(values < 0)) for values in (differences[0], differences.mean(axis=0))
        )
    numbers = (settings.first_scored_batch + largest).tolist()
    return LargeBatches(numbers, float(sizes[largest].sum() / sizes.sum()), len(sizes), wins)


# --- Output ---


def answer_rows(check: SeedCheck) -> list[list]:
    """Answer the questions for every seed. Delta stays as in the main check."""
    rows = []
    for seed, result, same in zip(check.seeds, check.results, check.same_choice, strict=True):
        excess = result.synthetic_excess(check.delta)
        accurate = [value for (_, label), value in excess.items() if label == ACCURATE]
        rows.append([seed])
        for found in (result.against_references, result.corrected_against_references):
            rows[-1].append(", ".join(clearly_better_models(found)) or "żaden")
        rows[-1] += ["tak" if result.change_was_needed else "nie", str(result.step.method)]
        rows[-1] += [str(result.step_without.method)]
        rows[-1] += [f"{sum(value <= 1 for value in accurate)} z {len(accurate)}"]
        rows[-1] += ["tak" if same else "nie"]
        for name in MODEL_NAMES:
            rows[-1].append(", ".join(f"{k}={v}" for k, v in result.base.chosen[name].items()))
    return rows


def bank_tables(check: SeedCheck) -> dict[str, tuple[list, list]]:
    """Return the tables that only this check has."""
    large = large_batches(check)
    return {
        "correction_and_weights.csv": (
            ["metoda", "ziarna"]
            + [f"Brier Score {how}{x}" for how in ("bez korekty", "z korektą") for x in ENDS],
            correction_table(check),
        ),
        "correction_and_weights_gains.csv": (
            ["źródło zysku", "ziarna", "tyle samo ważą", "zysk", *INTERVAL_ENDS, "wyraźny"],
            gain_rows(check),
        ),
        "correction_orders.csv": (
            ["kolejność", "część zysku", "ziarna", "zysk", *INTERVAL_ENDS, "procent całego zysku"],
            order_rows(check),
        ),
        "large_batches.csv": (
            ["wielkość", "wartość"],
            [
                [f"{N_LARGEST} największe oceniane paczki", ", ".join(map(str, large.largest))],
                ["ich udział w ocenianych rozmowach", large.share],
                ["oceniane paczki", large.n_batches],
                *(
                    [f"paczki, w których stały krok wygrywa: {name}, {text}", wins[i]]
                    for name, wins in large.wins.items()
                    for i, text in enumerate(("główne ziarno", "błędy uśrednione po ziarnach"))
                ),
            ],
        ),
        "synthetic_excess.csv": (EXCESS_COLUMNS, excess_rows(check)),
        "answers.csv": (
            ["ziarno", "modele bez korekty lepsze od obu stałych prognoz"]
            + ["modele z korektą lepsze od obu stałych prognoz"]
            + ["czy zmienianie wag było potrzebne, samo to ziarno", "najlepszy stały krok"]
            + ["najlepszy stały krok bez korekty"]
            + ["metody, w których ustawienie z danych syntetycznych traci najwyżej 1 deltę"]
            + ["ustawienia modeli jak dla głównego ziarna"]
            + [f"ustawienie {name}" for name in SHORT_NAMES],
            answer_rows(check),
        ),
    }


ENDS = ("", ", od", ", do")


def bank_summary(check: SeedCheck) -> str:
    """Return the part of the report about the correction, the weights and the large batches."""
    n = len(check.seeds)
    names = {"wszystkie": f"ziarna {check.seeds[0]}-{check.seeds[-1]}"}
    names["tylko główne"] = f"tylko ziarno {check.seeds[0]}"
    if n == 1:
        del names["wszystkie"]  # it would repeat the main seed
    lines = [f"Korekta a wagi, {check.main.heading}. Brier Score z przedziałem 95%:"]
    for name, seeds, *values in correction_table(check):
        without, with_ = (estimate_text(Estimate(*values[i : i + 3]), 4) for i in (0, 3))
        if seeds in names:
            text = f"bez korekty {without}, z korektą {with_}"
            lines.append(f"  {name:<27}{names[seeds]:<17} {text}")
    lines.append("Zysk x 1000 (plus znaczy mniejszy błąd), średnia ważona rozmowami i po paczkach:")
    rows = gain_rows(check)
    for weighted, plain in zip(rows[::2], rows[1::2], strict=True):
        texts = [estimate_text(Estimate(*row[3:6]), 2, 1000) for row in (weighted, plain)]
        if weighted[1] in names:
            seeds = names[weighted[1]]
            lines.append(f"  {weighted[0]} ({seeds}): {texts[0]}, po paczkach {texts[1]}")
    for order, part, seeds, *gain, percent in order_rows(check):
        if seeds in names:
            text = f"{estimate_text(Estimate(*gain), 2, 1000)}, {number_text(percent, 0)}%"
            lines.append(f"  {order}: {part:<15}{names[seeds]:<17} {text}")
    large = large_batches(check)
    share = number_text(100 * large.share, 1)
    lines.append(
        f"{N_LARGEST} największe oceniane paczki ({', '.join(map(str, large.largest))}) mają "
        f"{share}% ocenianych rozmów."
    )
    for name, (main, mean) in large.wins.items():
        lines.append(
            f"Stały krok wygrywa z „{name}” w {main} z {large.n_batches} paczek (główne ziarno), "
            f"w {mean} po uśrednieniu {n} ziaren."
        )
    plain = check.verdict(by_batch=True)
    lines.append(f"Werdykt przy zwykłej średniej po paczkach: {plain.text}")
    return "\n".join(lines)


def save_forecasts(check: SeedCheck, data: BankData, output_dir: Path) -> None:
    """Save the forecasts of the base models for every seed, with all digits.

    The rows are numbered from 0, as in the file.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    tuning = check.main.settings.periods.after_training
    batches = data.batch[tuning].tolist()
    for seed, result in zip(check.seeds, check.results, strict=True):
        with open(output_dir / f"seed_{seed}.csv", "w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file, lineterminator="\n")
            writer.writerow(["wiersz", "paczka", *SHORT_NAMES])
            columns = range(tuning.start, len(data.y)), batches, result.base.stream.P.tolist()
            writer.writerows([row, batch, *p] for row, batch, p in zip(*columns, strict=True))


def save_bank_figure(result: BankResult, output_dir: Path) -> Path:
    def means(values: np.ndarray) -> np.ndarray:
        return np.array([values[rows].mean() for rows in result.batches])

    return save_correction_figure(
        result.figure_title,
        {
            "udział „tak”": means(result.base.stream.y),
            "prognoza równych wag z korektą": means(result.runs[Key(WITH, EQUAL)].forecast),
            "prognoza równych wag bez korekty": means(result.runs[Key(WITHOUT, EQUAL)].forecast),
        },
        result.runs[result.step].weights,
        str(result.step.method),
        result.settings,
        output_dir,
    )


def save_version(check: SeedCheck, data: BankData, output_dir: Path) -> None:
    """Save all tables and figures of one version of the features."""
    save_tables(check.main, output_dir)
    save_figures(check.main, output_dir)
    save_bank_figure(check.main, output_dir)
    save_forecasts(check, data, output_dir / "forecasts")
    write_tables(bank_tables(check), output_dir)
    save_verdict(check, output_dir / "seeds", check.main.settings.blocks)
    if len(check.seeds) > 1:
        elec2_seed_check.save_tables(check, output_dir / "seeds")
        write_tables({"means.csv": (MEAN_COLUMNS, mean_rows(check))}, output_dir / "seeds")


def main(
    config_path: Path = CONFIG_PATH,
    data_path: Path = DATA_PATH,
    synthetic_dir: Path = SYNTHETIC_DIR,
    output_dir: Path = OUTPUT_DIR,
    n_seeds: int | None = None,
    workers: int | None = None,
) -> dict[str, SeedCheck]:
    """Check the file, run everything, save the tables and figures, and print a summary."""
    start = time.perf_counter()
    if not data_path.exists():
        sys.exit(f"Brakuje pliku {data_path}. Pobierz go ze strony https://doi.org/{DOI}")
    bank = load_bank_settings(config_path)
    try:
        check_integrity(read_table(data_path), bank)
    except IntegrityError as error:
        sys.exit(f"Kontrola danych NIE przeszła: {error}")
    # Read again, this time without the test period.
    data = load_bank(data_path, bank, load_config(config_path).batch_size)
    settings = load_check_settings(config_path, data)
    synthetic, (header, *synthetic_rows) = load_synthetic(synthetic_dir)
    n_seeds = n_seeds or bank.model_seeds
    # Half of the processors, so that the computer stays usable.
    workers = workers or max(1, (os.cpu_count() or 2) // 2)
    write_tables({"synthetic_settings.csv": (header, synthetic_rows)}, output_dir)
    checks = {}
    with ProcessPoolExecutor(workers) as pool:
        for version in bank.features:
            prepared = prepare(data, settings, version)
            check = run_seeds(prepared, settings, synthetic, n_seeds, pool.map, report=print)
            checks[version] = check
            save_version(check, data, output_dir / version)
            print(f"\n{summary(check.main)}\n")
            if n_seeds > 1:
                print(f"{elec2_seed_check.summary(check)}\n")
            print(f"{verdict_summary(check)}\n\n{bank_summary(check)}\n")
            seconds = time.perf_counter() - start
            print(f"Czas od początku: {seconds:.0f} s", flush=True)
    print(f"\nTabele i wykresy: {output_dir}")
    seconds = f"{time.perf_counter() - start:.0f}"
    print(f"Czas: {seconds} s (procesy działające równolegle: {workers})")
    return checks


if __name__ == "__main__":
    # Output redirected to a file may use an encoding without some Polish letters. Such a letter is
    # then replaced instead of stopping the program.
    sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description="Porównanie metod na strojeniu Bank Marketing")
    parser.add_argument("--seeds", type=int, help="liczba ziaren modeli bazowych")
    main(n_seeds=parser.parse_args().seeds)
