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
from pathlib import Path

import numpy as np

from adaptive_fusion import elec2_seed_check
from adaptive_fusion.base_model_check import CONFIG_PATH, SHORT_NAMES
from adaptive_fusion.base_models import build_stream
from adaptive_fusion.config import (
    NbaSettings,
    load_config,
    load_fusion_settings,
    load_method_grids,
    load_model_grids,
    load_nba_settings,
)
from adaptive_fusion.elec2_seed_check import (
    CHOSEN_AGAIN,
    EXCESS_COLUMNS,
    KEPT,
    MEAN_COLUMNS,
    SeedCheck,
    compare_seeds,
    excess_rows,
    mean_rows,
    save_verdict,
    verdict_summary,
)
from adaptive_fusion.fusion_check import SHARE, write_tables
from adaptive_fusion.nba_absences import (
    AbsenceReport,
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
    INTERVAL_ENDS,
    BaseResult,
    Estimate,
    RealCheckSettings,
    RealResult,
    block_lines,
    block_tables,
    choose_and_fit,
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

    def base_notes(self) -> list[str]:
        lines = [
            f"UWAGA: {name} ma podejrzanie mały błąd. Sprawdź, czy nie ma wycieku."
            for name, p in zip(SHORT_NAMES, self.base.stream.P.T, strict=True)
            if self.scores(p)[0] < SUSPICIOUS_BRIER
        ]
        better = ", ".join(self.better_models) or "żaden"
        return [*lines, f"Wyraźnie lepsze od obu stałych prognoz (Brier Score): {better}"]

    def extra_tables(self) -> dict[str, tuple[list, list]]:
        nba = self.settings.nba
        return {
            "references.csv": (
                ["model bez korekty", "punkt odniesienia", "miara", "różnica", *INTERVAL_ENDS],
                [[*row[:3], *row[3]] for row in self.against_references],
            ),
            **block_tables(self, [nba.bootstrap_block, *nba.bootstrap_other_blocks]),
        }

    def extra_lines(self) -> list[str]:
        return block_lines(self, self.settings.nba.bootstrap_other_blocks)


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
        texts = f"stały krok {estimate_text(row.step, 4)}, równe wagi {estimate_text(row.equal, 4)}"
        lines.append(f"  {row.group:<15}{row.games} meczów: {texts}")
        models = zip(SHORT_NAMES, row.models, strict=True)
        lines.append(f"{'':<17}" + ", ".join(f"{n} {number_text(v)}" for n, v in models))
    lines.append("Korelacje rang:")
    lines.append(f"  indeks paczki a błąd równych wag: {estimate_text(report.with_error)}")
    lines.append(f"  indeks paczki a następny ruch wag: {estimate_text(report.with_movement)}")
    lines.append(f"  różnica indeksów a etykieta - prognoza: {estimate_text(report.direction)}")
    lines.append("Etykieta minus prognoza stałego kroku w trzech grupach meczów:")
    for row in report.direction_groups:
        lines.append(f"  {row.group:<28}{estimate_text(row.surprise)}")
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
        write_tables({"means.csv": (MEAN_COLUMNS, mean_rows(again))}, output_dir / "seeds")
        blocks = [nba.bootstrap_block, *nba.bootstrap_other_blocks]
        save_verdict(again, output_dir / "seeds", blocks)
        print(f"{elec2_seed_check.summary(again)}\n\n{verdict_summary(again)}\n")

    # Only now, after all forecasts, are the player rows read.
    players = load_players(data_dir, nba)
    index = absence_index(games, players, nba.absence_games, nba.absence_min_games)
    first_batch = settings.periods.first_training_batch
    absences = describe_absences(games, index, result, first_batch, nba.absence_shuffles)
    answers = answer_rows(again, index, absences)
    tables = {
        **absence_tables(absences),
        "synthetic_settings.csv": (header, synthetic_rows),
        "synthetic_excess.csv": (EXCESS_COLUMNS, excess_rows(again)),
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
        values = estimate_text(Estimate(*change), 2, 1000)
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
