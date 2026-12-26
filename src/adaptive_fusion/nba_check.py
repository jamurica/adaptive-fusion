"""Compare all fusion methods on the tuning seasons of the NBA data.

The steps are the same as in elec2_check: the settings of the base models are chosen on the last
training season, the frozen models predict the tuning seasons, and all fusion methods are run on
these forecasts. The first third of the tuning batches is a warm-up. The files of the test seasons
are not opened at all.

Everything is repeated for several seeds of the base models. The main tables show the first seed.
At the end the player rows are read, and the results are described together with the absences. They
are read after all forecasts are ready, so no model and no method can see them.

Run: python -m adaptive_fusion.nba_check [--seeds 1]
It needs data/nba and the tables of comparison_check.
"""

import argparse
import csv
import os
import sys
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from functools import cached_property
from pathlib import Path

import numpy as np

from adaptive_fusion import elec2_seed_check
from adaptive_fusion.base_model_check import CONFIG_PATH, SHORT_NAMES
from adaptive_fusion.base_models import build_stream
from adaptive_fusion.comparison_check import TUNED
from adaptive_fusion.config import (
    NbaSettings,
    load_config,
    load_fusion_settings,
    load_method_grids,
    load_model_grids,
    load_nba_settings,
)
from adaptive_fusion.elec2_seed_check import CHOSEN_AGAIN, KEPT, SeedCheck, compare_seeds
from adaptive_fusion.fusion_check import EQUAL, FIXED, SHARE, WITH, Key, write_tables
from adaptive_fusion.nba_absences import (
    AbsenceReport,
    Estimate,
    ScoredGames,
    absence_index,
    describe_absences,
    drift_verdict,
    order_changes,
)
from adaptive_fusion.nba_data import (
    DATA_DIR,
    Games,
    check_seasons,
    load_games,
    load_players,
    nba_periods,
)
from adaptive_fusion.nba_features import build_features
from adaptive_fusion.nba_figures import X_LABEL, save_absence_figure
from adaptive_fusion.real_check import (
    ACCURATE,
    CALM,
    BaseResult,
    RealCheckSettings,
    RealResult,
    block_bootstrap,
    choose_and_fit,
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

OUTPUT_DIR = Path("results/nba")

SUSPICIOUS_BRIER = 0.20  # a smaller error of a model probably means a leak

HOME, HOME_SHARE = "zawsze gospodarz", "udział wygranych gospodarzy w uczeniu"
BETTER_RECORD = "lepszy bilans w tym sezonie"


@dataclass(frozen=True)
class NbaCheckSettings(RealCheckSettings):
    """Everything the check reads from the config file, and the periods found in the data."""

    nba: NbaSettings
    periods: Periods
    season_starts: dict[str, int]  # first batch of every season

    name = "NBA"
    batch_label = X_LABEL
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
        return self.nba.bootstrap_block

    @property
    def bootstrap_samples(self) -> int:
        return self.nba.bootstrap_samples

    @property
    def borders(self) -> dict[int, str]:
        return {batch: name.replace("-", "/") for name, batch in self.season_starts.items()}


def load_check_settings(path: Path, games: Games) -> NbaCheckSettings:
    config, nba = load_config(path), load_nba_settings(path)
    return NbaCheckSettings(
        config=config,
        model_grids=load_model_grids(path),
        fusion=load_fusion_settings(path),
        method_grids=load_method_grids(path),
        **data_settings(games, nba, config),
    )


def data_settings(games: Games, nba: NbaSettings, config) -> dict:
    """Return the settings that depend on the games."""
    seasons = games.batch_seasons.tolist()
    return {
        "nba": nba,
        "periods": nba_periods(games, nba, config.label_delay, config.batch_size),
        "season_starts": {name: seasons.index(name) for name in dict.fromkeys(seasons)},
    }


# --- Base models ---


@dataclass(frozen=True, eq=False)
class NbaData:
    """Games with their features. It has no player rows and nothing about absences."""

    games: Games
    X: np.ndarray
    better_record: np.ndarray  # 1 if the home team has at least the same share of wins


def prepare(games: Games, settings: NbaCheckSettings) -> NbaData:
    """Calculate the features. They do not depend on the seed."""
    nba, delay = settings.nba, settings.config.label_delay
    record = build_features(games, replace(nba, features=["season_win_share"]), delay)
    better = (record[:, 0] >= record[:, 1]).astype(float)
    return NbaData(games, build_features(games, nba, delay), better)


@dataclass(frozen=True, eq=False)
class NbaBaseResult(BaseResult):
    """The base models together with the forecasts that need no model."""

    home_share: float  # share of home wins in the training period
    better_record: np.ndarray


def run_base_models(data: NbaData, settings: NbaCheckSettings, map_function=map) -> NbaBaseResult:
    """Choose the settings, fit the models on the training seasons and predict the tuning ones."""
    periods, y = settings.periods, data.games.y
    fitted = choose_and_fit(data.X, y, periods, settings, map_function)
    stream = build_stream(fitted.models, data.X, y)
    return NbaBaseResult(
        scores=fitted.scores,
        chosen=fitted.chosen,
        unfinished=fitted.unfinished,
        stream=stream,
        class_share=past_class_share(stream, fitted.models.y_training, settings.config),
        home_share=float(y[periods.training].mean()),
        better_record=data.better_record[periods.after_training],
    )


# --- Results ---


@dataclass(frozen=True, eq=False)
class NbaResult(RealResult):
    """Everything the tables and figures need. It does not know anything about absences."""

    @property
    def references(self) -> dict[str, np.ndarray]:
        """Forecasts without models that are probabilities."""
        base = self.base
        return {
            HOME_SHARE: np.full(len(base.stream.y), base.home_share),
            SHARE: base.class_share,
        }

    @property
    def guesses(self) -> dict[str, np.ndarray]:
        """Forecasts without models that only name the winner."""
        return {HOME: np.ones(len(self.base.stream.y)), BETTER_RECORD: self.base.better_record}

    def reference_rows(self) -> list[list]:
        rows = [[name, "", "", self.scores(p)[2]] for name, p in self.guesses.items()]
        return [*rows, [HOME_SHARE, *self.scores(self.references[HOME_SHARE])]]

    def compare(self, first: np.ndarray, second: np.ndarray) -> Estimate:
        """Return the mean of first minus second over the scored games. Both have one value each."""
        settings = self.settings
        differences = np.array([(first - second)[rows].mean() for rows in self.batches])
        differences, sizes = differences[settings.scored], self.sizes[settings.scored]
        draw = settings.bootstrap_block, settings.bootstrap_samples, settings.config.seed
        low, high = block_bootstrap(differences, *draw, sizes)
        return Estimate(float(np.average(differences, weights=sizes)), low, high)

    @cached_property
    def against_references(self) -> list[tuple[str, str, str, Estimate]]:
        """Compare every base model without the correction with every reference point.

        For the Brier Score minus is better, for the accuracy plus is better.
        """
        y, rows = self.base.stream.y, []
        for model, p in zip(SHORT_NAMES, self.base.stream.P.T, strict=True):
            for name, q in self.references.items():
                rows.append((model, name, "Brier Score", self.compare((p - y) ** 2, (q - y) ** 2)))
            for name, q in self.guesses.items():
                hits = [((values > 0.5) == y).astype(float) for values in (p, q)]
                rows.append((model, name, "trafność", self.compare(*hits)))
        return rows

    @property
    def better_models(self) -> list[str]:
        """Models clearly better than both probabilities: both intervals lie below zero."""
        clear = {model: True for model in SHORT_NAMES}
        for model, _, measure, difference in self.against_references:
            if measure == "Brier Score":
                clear[model] &= difference.high < 0
        return [model for model, value in clear.items() if value]

    def synthetic_excess(self, delta: float) -> dict[tuple[str, str], float]:
        """Say how much the settings from artificial data lose to the best ones here, in deltas."""
        excess = {}
        for name in TUNED:
            best = self.error(self.keys(name)[self.choices[name].accurate])
            for label, key in zip((ACCURATE, CALM), self.synthetic[name], strict=True):
                if key is not None:
                    excess[name, label] = (self.error(key) - best) / delta
        return excess

    def base_notes(self) -> list[str]:
        lines = [
            f"UWAGA: {name} ma podejrzanie mały błąd. Sprawdź, czy nie ma wycieku."
            for name, p in zip(SHORT_NAMES, self.base.stream.P.T, strict=True)
            if self.scores(p)[0] < SUSPICIOUS_BRIER
        ]
        better = ", ".join(self.better_models) or "żaden"
        return [*lines, f"Wyraźnie lepsze od obu stałych prognoz (Brier Score): {better}"]

    def extra_tables(self) -> dict[str, tuple[list, list]]:
        ends = ["przybliżony przedział 95%, od", "przybliżony przedział 95%, do"]
        nba = self.settings.nba
        blocks = [
            [block, row.method, row.choice, row.source, str(row.key.method)]
            + [*self.difference(row.key, block=block)]
            for block in (nba.bootstrap_block, *nba.bootstrap_other_blocks)
            for row in self.main_rows
        ]
        fixed, equal = Key(WITH, FIXED), Key(WITH, EQUAL)
        needed = [
            [block, *self.difference(self.step, fixed, block)]
            + [*self.difference(self.step, equal, block)]
            for block in (nba.bootstrap_block, *nba.bootstrap_other_blocks)
        ]
        return {
            "references.csv": (
                ["model bez korekty", "punkt odniesienia", "miara", "różnica", *ends],
                [[*row[:3], *row[3]] for row in self.against_references],
            ),
            "block_lengths.csv": (
                [
                    "długość bloku",
                    "metoda",
                    "ustawienie wybrane jako",
                    "wybrane na",
                    "ustawienie",
                    "różnica Brier Score względem stałego kroku",
                    *ends,
                ],
                blocks,
            ),
            "change_needed_blocks.csv": (
                ["długość bloku", "stały krok minus stałe zoptymalizowane wagi", *ends]
                + ["stały krok minus równe wagi", *(f"równe wagi: {end}" for end in ends)],
                needed,
            ),
        }

    def extra_lines(self) -> list[str]:
        nba = self.settings.nba
        lines = ["", "Najlepszy stały krok x 1000, inne długości bloków:"]
        for block in nba.bootstrap_other_blocks:
            for name in (FIXED, EQUAL):
                values = self.difference(self.step, Key(WITH, name), block)
                mean, low, high = (number_text(1000 * v, 2) for v in values)
                lines.append(f"  bloki po {block}, minus {name}: {mean} [{low}; {high}]")
        return lines


def run_seeds(
    data: NbaData,
    settings: NbaCheckSettings,
    synthetic: dict[str, tuple[str, str | None]],
    n_seeds: int,
    map_function=map,
    report: Callable[[str], None] = lambda text: None,
) -> dict[str, SeedCheck]:
    """Run the check for the main seed and the numbers right after it."""

    def fit_base(seeded: NbaCheckSettings) -> NbaBaseResult:
        return run_base_models(data, seeded, map_function)

    def fuse(base: NbaBaseResult) -> NbaResult:
        return NbaResult(settings, base, *run_methods(base, settings, synthetic, map_function))

    first = settings.config.seed
    return compare_seeds(settings, "", range(first, first + n_seeds), fit_base, fuse, report)


# --- Output ---


def answer_rows(check: SeedCheck, index: np.ndarray, absences: AbsenceReport) -> list[list]:
    """Answer the four questions for every seed. Delta stays as in the main check.

    Only the order of the base models depends on the seed. The two other signs of drift do not.
    """
    rows = []
    for seed, result, answer in zip(
        check.seeds, check.results, check.answers_of_new_choices, strict=True
    ):
        excess = result.synthetic_excess(check.delta)
        accurate = [value for (_, label), value in excess.items() if label == ACCURATE]
        order = order_changes(ScoredGames.create(index, result).model_differences())
        rows.append([seed, len(result.better_models), ", ".join(result.better_models)])
        rows[-1] += ["tak" if answer else "nie", str(result.step.method)]
        rows[-1] += [f"{sum(value <= 1 for value in accurate)} z {len(accurate)}"]
        rows[-1] += [", ".join(order), drift_verdict(absences.chance, bool(order))]
        rows[-1] += [*result.gain_from_equal, "tak" if result.old_answer else "nie"]
    return rows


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


def absence_tables(report: AbsenceReport) -> dict[str, tuple[list, list]]:
    ends = ["przybliżony przedział 95%, od", "przybliżony przedział 95%, do"]
    batches, chance = report.batches, report.chance
    sizes = np.bincount(batches.batch, minlength=len(batches.seasons))
    known = batches.seasons[batches.batch][np.isfinite(batches.values)]
    parts = (
        ("indeks a błąd równych wag, paczki", report.with_error),
        ("indeks a następny ruch wag stałego kroku, paczki", report.with_movement),
        ("różnica indeksów a etykieta minus prognoza, mecze", report.direction),
    )
    return {
        "absences_batches.csv": (
            ["paczka", "sezon", "mecze", "mecze ze znanym indeksem", "średni indeks"],
            [
                [report.first_batch + i, str(batches.seasons[i]), int(sizes[i])]
                + [int(batches.counts[i]), float(batches.means[i])]
                for i in range(len(sizes))
            ],
        ),
        "absences_seasons.csv": (
            ["sezon", "mecze ze znanym indeksem", "średni indeks"],
            [[n, int(np.sum(known == n)), v] for n, v in batches.season_means.items()],
        ),
        "absences_chance.csv": (
            ["wielkość", "dane", "średnio po tasowaniu", "p"],
            [
                ["wariancja średnich paczek wewnątrz sezonów x 1000", 1000 * chance.variance]
                + [1000 * chance.shuffled_variance, chance.variance_p],
                ["autokorelacja po odjęciu średniej sezonu", chance.correlation]
                + [chance.shuffled_correlation, chance.correlation_p],
                ["autokorelacja zwykła", chance.plain_correlation, "", ""],
            ],
        ),
        "absences_persistence.csv": (
            ["opóźnienie w meczach", "średnia autokorelacja indeksu zespołu"],
            [[lag, value] for lag, value in report.persistence.items()],
        ),
        "absences_errors.csv": (
            ["grupa", "mecze", "najmniejszy indeks", "największy indeks"]
            + ["Brier Score stałego kroku", *ends, "Brier Score równych wag", *ends]
            + [f"Brier Score {name}" for name in SHORT_NAMES],
            [[*row[:4], *row.step, *row.equal, *row.models] for row in report.error_groups],
        ),
        "absences_correlations.csv": (
            ["związek", "korelacja rang", *ends],
            [[name, *estimate] for name, estimate in parts],
        ),
        "absences_direction.csv": (
            ["grupa", "mecze", "średnia różnica indeksów", "etykieta minus prognoza", *ends],
            [[*row[:3], *row.surprise] for row in report.direction_groups],
        ),
        "absences_models.csv": (
            ["grupa", "pierwszy model", "drugi model", "różnica Brier Score", *ends],
            [[*row[:3], *row.difference] for row in report.models],
        ),
    }


def _estimate(value: Estimate, digits: int = 3, factor: float = 1) -> str:
    mean, low, high = (number_text(factor * v, digits) for v in value)
    return f"{mean} [{low}; {high}]"


def absence_summary(report: AbsenceReport) -> str:
    """Return a short report in Polish."""
    chance = report.chance
    lines = ["=== NBA: absencje (tylko opis, żaden model ich nie widzi) ===", ""]
    lines.append("Średni indeks w sezonach:")
    for name, value in report.batches.season_means.items():
        lines.append(f"  {name}: {number_text(value, 3)}")
    lines.append("Wewnątrz sezonów, dane i średnio po tasowaniu:")
    for text, value, shuffled, p, factor in (
        ("wariancja średnich paczek x 1000", chance.variance, chance.shuffled_variance)
        + (chance.variance_p, 1000),
        ("autokorelacja sąsiednich paczek", chance.correlation, chance.shuffled_correlation)
        + (chance.correlation_p, 1),
    ):
        numbers = f"{number_text(factor * value, 3)} i {number_text(factor * shuffled, 3)}"
        lines.append(f"  {text}: {numbers}, p = {number_text(p, 3)}")
    lines.append(f"  autokorelacja zwykła: {number_text(chance.plain_correlation, 3)}")
    values = ", ".join(f"{lag}: {number_text(v, 3)}" for lag, v in report.persistence.items())
    lines.append(f"Autokorelacja indeksu jednego zespołu, opóźnienie w meczach: {values}")
    lines.append("Brier Score w trzech grupach meczów (większy z dwóch indeksów):")
    for row in report.error_groups:
        texts = f"stały krok {_estimate(row.step, 4)}, równe wagi {_estimate(row.equal, 4)}"
        lines.append(f"  {row.group:<15}{row.games} meczów: {texts}")
        models = zip(SHORT_NAMES, row.models, strict=True)
        lines.append(f"{'':<17}" + ", ".join(f"{n} {number_text(v)}" for n, v in models))
    lines.append("Korelacje rang:")
    lines.append(f"  indeks paczki a błąd równych wag: {_estimate(report.with_error)}")
    lines.append(f"  indeks paczki a następny ruch wag: {_estimate(report.with_movement)}")
    lines.append(f"  różnica indeksów a etykieta - prognoza: {_estimate(report.direction)}")
    lines.append("Etykieta minus prognoza stałego kroku w trzech grupach meczów:")
    for row in report.direction_groups:
        lines.append(f"  {row.group:<28}{_estimate(row.surprise)}")
    order = ", ".join(report.changed_order) or "brak"
    lines.append(f"Pary modeli z wyraźnie inną kolejnością w dwóch grupach: {order}")
    lines.append(f"Wewnątrz sezonów: {report.verdict}")
    return "\n".join(lines)


def save_forecasts(check: SeedCheck, data: NbaData, output_dir: Path) -> None:
    """Save the forecasts of the base models for every seed, with all digits.

    The settings of the models are chosen again for every seed.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    games = data.games.select(check.main.settings.periods.after_training)
    for seed, result in zip(check.seeds, check.results, strict=True):
        with open(output_dir / f"seed_{seed}.csv", "w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file, lineterminator="\n")
            writer.writerow(["GAME_ID", "paczka", *SHORT_NAMES])
            columns = games.game_id.tolist(), games.batch.tolist(), result.base.stream.P.tolist()
            writer.writerows([game, batch, *p] for game, batch, p in zip(*columns, strict=True))


def main(
    config_path: Path = CONFIG_PATH,
    data_dir: Path = DATA_DIR,
    synthetic_dir: Path = SYNTHETIC_DIR,
    output_dir: Path = OUTPUT_DIR,
    n_seeds: int | None = None,
    workers: int | None = None,
) -> tuple[dict[str, SeedCheck], AbsenceReport]:
    """Check the files, run everything, save the tables and figures, and print a summary."""
    start = time.perf_counter()
    nba = load_nba_settings(config_path)
    lines, correct = check_seasons(data_dir, nba, nba.open_seasons)
    if not correct:
        sys.exit("Kontrola danych NIE przeszła:\n" + "\n".join(lines))
    games = load_games(data_dir, nba, load_config(config_path).batch_size)
    settings = load_check_settings(config_path, games)
    synthetic, (header, *synthetic_rows) = load_synthetic(synthetic_dir)
    data = prepare(games, settings)
    n_seeds = n_seeds or nba.model_seeds
    # Half of the processors, so that the computer stays usable.
    workers = workers or max(1, (os.cpu_count() or 2) // 2)
    with ProcessPoolExecutor(workers) as pool:
        checks = run_seeds(data, settings, synthetic, n_seeds, pool.map, report=print)
    again = checks[CHOSEN_AGAIN]
    result = again.main

    save_tables(result, output_dir)
    save_figures(result, output_dir)
    save_forecasts(again, data, output_dir / "forecasts")
    print(f"\n{summary(result)}\n")
    if n_seeds > 1:
        for variant in (KEPT, CHOSEN_AGAIN):
            elec2_seed_check.save_tables(checks[variant], output_dir / "seeds" / variant)
        header_of_means = [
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
        write_tables({"means.csv": (header_of_means, mean_rows(again))}, output_dir / "seeds")
        print(f"{elec2_seed_check.summary(again)}\n")

    # Only now, after all forecasts, are the player rows read.
    players = load_players(data_dir, nba)
    index = absence_index(games, players, nba.absence_games, nba.absence_min_games)
    first_batch = settings.periods.first_training_batch
    absences = describe_absences(games, index, result, first_batch, nba.absence_shuffles)
    answers = answer_rows(again, index, absences)
    tables = {
        **absence_tables(absences),
        "synthetic_settings.csv": (header, synthetic_rows),
        "synthetic_excess.csv": (
            ["metoda", "ustawienie z danych syntetycznych", "strata w deltach, główne ziarno"]
            + ["średnia strata w deltach", "ziarna ze stratą do 1 delty", "liczba ziaren"],
            excess_rows(again),
        ),
        "answers.csv": (
            ["ziarno", "liczba modeli lepszych od obu stałych prognoz", "te modele"]
            + ["czy zmienianie wag było potrzebne", "najlepszy stały krok"]
            + ["metody, w których ustawienie z danych syntetycznych traci najwyżej 1 deltę"]
            + ["pary modeli z inną kolejnością", "absencje wewnątrz sezonów"]
            + ["najlepszy stały krok minus równe wagi"]
            + ["przybliżony przedział 95%, od", "przybliżony przedział 95%, do"]
            + ["zmienianie wag potrzebne według starej zasady"],
            answers,
        ),
    }
    write_tables(tables, output_dir)
    save_absence_figure(absences.batches, first_batch, output_dir)
    print(absence_summary(absences))
    print("\nOdpowiedzi dla każdego ziarna (lepsze modele, zmienianie wag, ustawienia, absencje,")
    print("najlepszy stały krok minus równe wagi x 1000):")
    for seed, _, better, needed, _, good, _, verdict, *change, old in answers:
        values = _estimate(Estimate(*change), 2, 1000)
        print(
            f"  {seed}: {better or 'żaden'}; {needed} (dawniej {old}); {good}; {verdict}; {values}"
        )
    print(f"\nTabele i wykresy: {output_dir}")
    seconds = f"{time.perf_counter() - start:.0f}"
    print(f"Czas: {seconds} s (procesy działające równolegle: {workers})")
    return checks, absences


if __name__ == "__main__":
    # Output redirected to a file may use an encoding without some Polish letters. Such a letter is
    # then replaced instead of stopping the program.
    sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description="Porównanie metod na okresie strojenia NBA")
    parser.add_argument("--seeds", type=int, help="liczba ziaren modeli bazowych")
    main(n_seeds=parser.parse_args().seeds)
