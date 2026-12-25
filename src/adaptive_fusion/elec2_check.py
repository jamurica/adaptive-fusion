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
from pathlib import Path

import numpy as np

from adaptive_fusion.base_model_check import CONFIG_PATH, SHORT_NAMES
from adaptive_fusion.base_models import build_stream
from adaptive_fusion.config import (
    Elec2Settings,
    SplitSettings,
    load_config,
    load_elec2_settings,
    load_fusion_settings,
    load_method_grids,
    load_model_grids,
    load_split_settings,
)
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
from adaptive_fusion.elec2_figures import X_LABEL, save_up_share_figure
from adaptive_fusion.fusion_check import write_tables
from adaptive_fusion.real_check import (
    BaseResult,
    RealCheckSettings,
    RealResult,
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

OUTPUT_DIR = Path("results/elec2")

SUSPICIOUS_ACCURACY = 0.93  # a model above this value probably sees the current price
LAGS = (1, DAY)

REPEATED, CONDITIONAL = "powtórzona poprzednia etykieta", "P(UP) przy znanej poprzedniej etykiecie"


@dataclass(frozen=True)
class CheckSettings(RealCheckSettings):
    """Everything the check reads from the config file. The size of a batch is one day."""

    split: SplitSettings
    elec2: Elec2Settings

    name = "Elec2"
    batch_label = X_LABEL

    @property
    def periods(self):
        return elec2_periods(
            self.elec2, self.split, self.config.label_delay, n_batches=self.elec2.test_batch
        )

    @property
    def tuning_batch(self) -> int:
        return self.elec2.tuning_batch

    @property
    def first_scored_batch(self) -> int:
        return self.elec2.first_scored_batch

    @property
    def test_batch(self) -> int:
        return self.elec2.test_batch

    @property
    def bootstrap_block(self) -> int:
        return self.elec2.bootstrap_block

    @property
    def bootstrap_samples(self) -> int:
        return self.elec2.bootstrap_samples


def load_check_settings(path: Path) -> CheckSettings:
    return CheckSettings(
        config=replace(load_config(path), batch_size=DAY),
        split=load_split_settings(path),
        model_grids=load_model_grids(path),
        fusion=load_fusion_settings(path),
        method_grids=load_method_grids(path),
        elec2=load_elec2_settings(path),
    )


# --- Base models ---


@dataclass(frozen=True, eq=False)
class Elec2BaseResult(BaseResult):
    """The base models together with the forecasts from the previous label."""

    previous: PreviousLabel


def run_base_models(
    data: Elec2Data, settings: CheckSettings, version: str, map_function=map
) -> Elec2BaseResult:
    """Choose the settings, fit the models on the training period and predict the tuning period.

    version is the name of one list of features.
    """
    periods = settings.periods
    if len(data.y) != periods.n_rows:
        raise ValueError(
            f"the data must end with the tuning period, at row {periods.n_rows}, "
            f"got {len(data.y)} rows"
        )
    delay, elec2 = settings.config.label_delay, settings.elec2
    names = elec2.features[version]
    X = build_features(data.price, data.demand, data.y, names, delay, elec2.price_constant)
    fitted = choose_and_fit(X, data.y, periods, settings, map_function)
    stream = build_stream(fitted.models, X, data.y)
    return Elec2BaseResult(
        scores=fitted.scores,
        chosen=fitted.chosen,
        unfinished=fitted.unfinished,
        stream=stream,
        class_share=past_class_share(stream, fitted.models.y_training, settings.config),
        previous=previous_label_forecasts(data.y, periods),
    )


# --- Results ---


@dataclass(frozen=True, eq=False)
class Elec2Result(RealResult):
    """Everything the tables and figures of one version of the features need."""

    version: str

    @property
    def heading(self) -> str:
        return f"Cechy {self.version}"

    @property
    def figure_title(self) -> str:
        return f"Elec2, cechy {self.version}"

    def reference_rows(self) -> list[list]:
        previous = self.base.previous
        return [
            # A repeated label is no probability, so only its accuracy makes sense.
            [REPEATED, "", "", self.scores(previous.repeated)[2]],
            [CONDITIONAL, *self.scores(previous.probability)],
        ]

    def base_notes(self) -> list[str]:
        lines = []
        for name, p in zip(SHORT_NAMES, self.base.stream.P.T, strict=True):
            if self.scores(p)[2] > SUSPICIOUS_ACCURACY:
                lines.append(
                    f"UWAGA: {name} ma podejrzanie dużą trafność. Sprawdź, czy nie ma wycieku."
                )
        down, up = (
            number_text(share)
            for share in (self.base.previous.up_after_down, self.base.previous.up_after_up)
        )
        return [*lines, f"P(UP) po DOWN: {down}, po UP: {up} (z okresu uczenia)"]

    @property
    def autocorrelations(self) -> dict[str, list[float]]:
        """Return the correlation of each model's forecasts with those LAGS rows earlier."""
        columns = zip(SHORT_NAMES, self.base.stream.P.T, strict=True)
        return {
            name: [float(np.corrcoef(p[lag:], p[:-lag])[0, 1]) for lag in LAGS]
            for name, p in columns
        }

    def extra_tables(self) -> dict[str, tuple[list, list]]:
        header = ["model", *(f"opóźnienie {lag}" for lag in LAGS)]
        rows = [[name, *values] for name, values in self.autocorrelations.items()]
        return {"autocorrelations.csv": (header, rows)}

    def extra_lines(self) -> list[str]:
        lines = ["", "Autokorelacja prognoz w okresie strojenia (opóźnienie 1 i 48 wierszy):"]
        for name, values in self.autocorrelations.items():
            lines.append(f"  {name:<4} " + "  ".join(number_text(v, 3) for v in values))
        return lines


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
    base: Elec2BaseResult, settings: CheckSettings, version: str, synthetic, map_function=map
) -> Elec2Result:
    """Run all fusion methods on the forecasts of base models that are ready."""
    runs, found = run_methods(base, settings, synthetic, map_function)
    return Elec2Result(settings, base, runs, found, version)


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
