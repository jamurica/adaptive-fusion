import csv
from dataclasses import replace

import numpy as np
import pytest
from bank_helpers import BANK, MIN_CALLS, copy_table, make_bank_table, part_rows, write_bank
from helpers import SMALL_GRIDS
from test_comparison_check import GRIDS
from test_elec2_check import read_tables, synthetic_names
from test_fusion_check import FUSION
from test_leakage import check_no_leakage, run_past_class_share

from adaptive_fusion import bank_check, bank_data
from adaptive_fusion.bank_check import (
    ALWAYS_NO,
    TRAINING_SHARE,
    BankCheckSettings,
    correction_table,
    data_settings,
    gain_rows,
    large_batches,
    order_rows,
    prepare,
    run_base_models,
    run_seeds,
)
from adaptive_fusion.bank_data import load_bank
from adaptive_fusion.base_models import grid_settings, make_model
from adaptive_fusion.comparison_check import STEP
from adaptive_fusion.config import Config
from adaptive_fusion.constant_step import ConstantStep
from adaptive_fusion.correction import PlattCorrection
from adaptive_fusion.dma import DynamicModelAveraging
from adaptive_fusion.fusion import EqualWeights
from adaptive_fusion.fusion_check import EQUAL, FIXED, SHARE, WITH, WITHOUT, Key
from adaptive_fusion.metrics import brier_score, log_loss
from adaptive_fusion.prequential import run
from adaptive_fusion.real_check import Estimate, save_tables

# The small MLP has only 50 iterations to keep the tests fast, so it is expected not to finish.
pytestmark = pytest.mark.filterwarnings("ignore::sklearn.exceptions.ConvergenceWarning")

CONFIG = Config(seed=3, batch_size=MIN_CALLS)
VERSIONS = ("client", "economy")
TABLE = make_bank_table()


def make_settings(data, config=CONFIG):
    return BankCheckSettings(
        config=config,
        model_grids=SMALL_GRIDS,
        fusion=FUSION,
        method_grids=GRIDS,
        **data_settings(data, BANK, config),
    )


def load(table, folder):
    return load_bank(write_bank(table, folder / "bank.csv"), BANK, MIN_CALLS)


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    return load(TABLE, tmp_path_factory.mktemp("bank"))


@pytest.fixture(scope="module")
def settings(data):
    return make_settings(data)


@pytest.fixture(scope="module")
def checks(data, settings):
    return {
        version: run_seeds(prepare(data, settings, version), settings, synthetic_names(), 2)
        for version in VERSIONS
    }


@pytest.fixture(scope="module", params=VERSIONS)
def check(checks, request):
    return checks[request.param]


@pytest.fixture(scope="module")
def result(checks):
    return checks["client"].main


# --- Periods ---


def test_first_third_of_the_tuning_batches_is_the_warmup(settings, data):
    n_tuning = settings.test_batch - settings.tuning_batch
    assert settings.n_warmup == n_tuning // 3
    assert settings.test_batch == data.batch[-1] + 1
    first = data.batch_starts[settings.tuning_batch]
    assert (data.month[first - 1], data.month[first]) == ("2008-12", "2009-03")
    assert settings.borders[settings.tuning_batch] == "mar"
    sizes = np.bincount(data.batch)[settings.tuning_batch :]
    assert settings.periods.stream_batch_sizes == tuple(sizes)


# --- Columns that must not be used ---


def test_duration_and_month_change_nothing(data, settings, checks):
    # The dates are ready, so only the raw columns of the file could still bring the two in.
    changed = copy_table(TABLE)
    changed["duration"] = np.random.default_rng(1).permutation(changed["duration"])
    end = len(data.y)
    again = bank_data.to_data({n: v[:end] for n, v in changed.items()}, BANK, MIN_CALLS)
    again = replace(again, month=np.full(end, "unknown"))
    for version in VERSIONS:
        before, after = (prepare(d, settings, version) for d in (data, again))
        np.testing.assert_array_equal(before.X, after.X)
        np.testing.assert_array_equal(before.X_choice, after.X_choice)
    after = run_seeds(after, settings, synthetic_names(), 1).main
    for key, found in checks["economy"].main.runs.items():
        np.testing.assert_array_equal(found.forecast, after.runs[key].forecast)
        if found.weights is not None:
            np.testing.assert_array_equal(found.weights, after.runs[key].weights)


# --- Settings of the models ---


def test_validation_uses_categories_learned_before_it(data, settings, result):
    prepared, periods = prepare(data, settings, "client"), settings.periods
    # "success" and "failure" occur only after August 2008.
    assert prepared.X_choice.shape[1] == prepared.X.shape[1] - 2
    X, y = prepared.X_choice, data.y
    grid = grid_settings(SMALL_GRIDS, "logistic_regression")
    for values, score in zip(grid, result.base.scores["logistic_regression"], strict=True):
        model = make_model("logistic_regression", values, random_state=0)
        model.fit(X[periods.fitting], y[periods.fitting])
        p = model.predict_proba(X[periods.validation])[:, 1]
        assert score == pytest.approx(log_loss(p, y[periods.validation]), abs=1e-12)


def test_settings_are_chosen_again_for_every_seed(check):
    assert check.seeds == (3, 4)
    first, second = (result.base.stream.P for result in check.results)
    assert not np.array_equal(first[:, 1], second[:, 1])
    assert all(result.settings.config.seed == 3 for result in check.results)


# --- Leakage ---


@pytest.mark.parametrize("label_delay", [0, 2])
@pytest.mark.parametrize("method", [ConstantStep(1, 0.5), DynamicModelAveraging(0.9, True)])
def test_fusion_does_not_know_unrevealed_labels(result, method, label_delay):
    config = replace(CONFIG, label_delay=label_delay)
    check_no_leakage(run, method, PlattCorrection(3), config, result.base.stream)


def test_past_share_does_not_know_unrevealed_labels(result):
    # As in the NBA tests: one label of a batch with as many zeros as ones is changed first.
    y = result.base.stream.y.copy()
    for rows in result.batches:
        if 2 * y[rows].sum() == len(y[rows]):
            y[rows.start] = 1 - y[rows.start]
    stream = replace(result.base.stream, y=y)
    check_no_leakage(run_past_class_share, EqualWeights(), PlattCorrection(3), CONFIG, stream)


@pytest.mark.parametrize("label_delay", [0, 2])
def test_last_training_labels_change_the_models_only_if_they_are_known(data, label_delay):
    settings = make_settings(data, replace(CONFIG, label_delay=label_delay))
    rows = slice(data.batch_starts[settings.tuning_batch - 2], settings.periods.tuning.start)
    y = data.y.copy()
    y[rows] = 1 - y[rows]
    before, after = (
        run_base_models(prepare(d, settings, "client"), settings)
        for d in (data, replace(data, y=y))
    )
    same = np.array_equal(before.stream.P, after.stream.P)
    assert same == (label_delay == 2)
    assert (before.scores == after.scores) == (label_delay == 2)
    assert (before.training_share == after.training_share) == (label_delay == 2)


# --- Reference points ---


def test_reference_points_by_a_direct_calculation(result, data, settings):
    scored = data.batch >= settings.first_scored_batch
    y, share = data.y[scored], data.y[data.month < "2009"].mean()
    rows = {row[0]: row[1:] for row in result.reference_rows()}
    assert rows[ALWAYS_NO] == ["", "", pytest.approx(1 - y.mean())]
    assert rows[TRAINING_SHARE][0] == pytest.approx(np.mean((share - y) ** 2))
    found = {row[:3]: row[3] for row in result.corrected_against_references}
    past = brier_score(result.base.class_share[result.rows], y)
    expected = result.error(Key(WITH, "RF")) - past
    assert found["RF", SHARE, "Brier Score"].value == pytest.approx(expected)
    raw = {row[:3]: row[3] for row in result.against_references}
    expected = brier_score(result.base.stream.P[result.rows, 1], y) - past
    assert raw["RF", SHARE, "Brier Score"].value == pytest.approx(expected)


def test_a_very_small_error_is_reported(result):
    y = result.base.stream.y
    P = result.base.stream.P.copy()
    P[:, 2] = np.where(y == 1, 0.95, 0.05)
    stream = replace(result.base.stream, P=P)
    leaking = replace(result, base=replace(result.base, stream=stream))
    assert "XGB" in leaking.suspicious_models
    assert any("UWAGA: XGB" in line for line in leaking.base_notes())


# --- Correction and weights ---


def test_correction_column_agrees_with_the_main_table(check, tmp_path):
    result = check.main
    rows = {(row[0], row[1]): row for row in correction_table(check)}
    main = {
        (r["metoda"], r["wybrane na"], r["ustawienie wybrane jako"]): r
        for r in read_tables(save_tables(result, tmp_path))["main.csv"]
    }
    for name, shown in (
        (EQUAL, main[EQUAL, "bez strojenia", "-"]),
        (FIXED, main[FIXED, "bez strojenia", "-"]),
        (f"najlepszy {STEP}", main[STEP, "Bank Marketing", "najdokładniejsze"]),
    ):
        found = rows[name, "tylko główne"][5]
        assert found == pytest.approx(float(shown["Brier Score"]), abs=1e-6)
        seeds = [r.error(r.step if name.endswith(STEP) else Key(WITH, name)) for r in check.results]
        assert rows[name, "wszystkie"][5] == pytest.approx(np.mean(seeds))
    # Without the correction the best step is chosen on uncorrected forecasts.
    errors = [min(r.error(Key(WITHOUT, k.method)) for k in r.keys(STEP)) for r in check.results]
    assert rows[f"najlepszy {STEP}", "wszystkie"][2] == pytest.approx(np.mean(errors))


def test_gains_are_differences_of_the_table_and_agree_with_the_answer(check):
    table = {(row[0], row[1]): (row[2], row[5]) for row in correction_table(check)}
    gains = {tuple(row[:3]): Estimate(*row[3:6]) for row in gain_rows(check)}
    assert len(gains) == 5 * 2 * 2
    step = f"najlepszy {STEP}"
    for seeds in ("wszystkie", "tylko główne"):
        without, with_ = table[EQUAL, seeds]
        found = gains["korekta przy równych wagach", seeds, "rozmowy"]
        assert found.value == pytest.approx(without - with_)
        for column, text in enumerate(("bez korekty", "z korektą")):
            for name in (EQUAL, FIXED):
                found = gains[f"zmienianie wag {text}, względem: {name}", seeds, "rozmowy"]
                expected = table[name, seeds][column] - table[step, seeds][column]
                assert found.value == pytest.approx(expected)
    # The same intervals as in the common answer, only with the other sign.
    verdict = check.verdict()
    for name, value in ((FIXED, verdict.from_fixed), (EQUAL, verdict.from_equal)):
        found = gains[f"zmienianie wag z korektą, względem: {name}", "wszystkie", "rozmowy"]
        assert (-found.high, -found.low) == pytest.approx((value.low, value.high))


def test_both_orders_add_up_to_the_whole_gain(check):
    table = {(row[0], row[1]): (row[2], row[5]) for row in correction_table(check)}
    step = f"najlepszy {STEP}"
    rows = {tuple(row[:3]): row[3:] for row in order_rows(check)}
    assert len(rows) == 2 * 2 * 4
    for seeds in ("wszystkie", "tylko główne"):
        whole = table[EQUAL, seeds][0] - table[step, seeds][1]
        for order in ("najpierw korekta", "najpierw wagi"):
            parts = [rows[order, n, seeds] for n in ("korekta", "dobór wag", "zmienianie wag")]
            assert sum(part[0] for part in parts) == pytest.approx(whole)
            assert sum(part[3] for part in parts) == pytest.approx(100)
            assert rows[order, "razem", seeds][0] == pytest.approx(whole)
        # Correction, choice and change, each before or after the correction.
        expected = {
            ("najpierw korekta", "dobór wag"): table[EQUAL, seeds][1] - table[FIXED, seeds][1],
            ("najpierw wagi", "dobór wag"): table[EQUAL, seeds][0] - table[FIXED, seeds][0],
            ("najpierw wagi", "zmienianie wag"): table[FIXED, seeds][0] - table[step, seeds][0],
            ("najpierw wagi", "korekta"): table[step, seeds][0] - table[step, seeds][1],
        }
        for (order, part), value in expected.items():
            assert rows[order, part, seeds][0] == pytest.approx(value)


def test_large_batches_by_a_direct_calculation(check, data, settings):
    large, result = large_batches(check), check.main
    sizes = np.bincount(data.batch)[settings.first_scored_batch :]
    assert large.share == np.sort(sizes)[-3:].sum() / sizes.sum()
    assert sizes[np.array(large.largest) - settings.first_scored_batch].sum() == (
        np.sort(sizes)[-3:].sum()
    )
    wins = 0
    y = data.y[settings.periods.tuning]
    for rows in result.batches[settings.scored]:
        step, equal = (
            np.mean((result.runs[key].forecast[rows] - y[rows]) ** 2)
            for key in (result.step, Key(WITH, EQUAL))
        )
        wins += step < equal
    assert large.wins[EQUAL][0] == wins
    assert large.n_batches == len(sizes)


def test_plain_means_stand_next_to_the_main_table(result):
    rows = result.batch_mean_rows
    assert [row[:4] for row in rows] == [
        [r.method, r.choice, r.source, str(r.key.method)] for r in result.main_rows
    ]
    equal = next(row for row in rows if row[0] == EQUAL)
    errors = result.batch_errors(Key(WITH, EQUAL))[result.settings.scored]
    assert equal[4] == result.error(Key(WITH, EQUAL)) != pytest.approx(errors.mean())
    assert equal[5] == pytest.approx(errors.mean())


@pytest.mark.parametrize(
    ("first", "second", "text"),
    [
        (Estimate(1, 0.5, 2), Estimate(2, 1, 3), bank_check.AGREE),
        (Estimate(1, -1, 2), Estimate(2, 1, 3), bank_check.OTHER_CLARITY),
        (Estimate(1, 0.5, 2), Estimate(-1, -2, 3), bank_check.OTHER_SIGN),
    ],
)
def test_agreement_of_the_two_means(first, second, text):
    assert bank_check._agreement(first, second) == text


# --- The whole command ---


@pytest.fixture(scope="module")
def run_main(tmp_path_factory):
    """Return a function that runs the command on a table and gives all the files it writes."""

    def run_on(table, n_seeds=1):
        path = write_bank(table, tmp_path_factory.mktemp("data") / "bank.csv")
        output = tmp_path_factory.mktemp("output")
        header = [["metoda"], ["stały krok"]]
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(bank_data, "PART_ROWS", part_rows(TABLE))
            patch.setattr(bank_check, "load_bank_settings", lambda path: BANK)
            patch.setattr(bank_check, "load_config", lambda path: CONFIG)
            patch.setattr(bank_check, "load_check_settings", lambda path, d: make_settings(d))
            patch.setattr(bank_check, "load_synthetic", lambda path: (synthetic_names(), header))
            bank_check.main(None, path, None, output, n_seeds, workers=2)
        files = [path for path in output.rglob("*") if path.is_file()]
        return {path.relative_to(output).as_posix(): path.read_bytes() for path in files}

    return run_on


@pytest.fixture(scope="module")
def outputs(run_main):
    return run_main(TABLE, 2)


def test_the_test_period_changes_nothing_in_the_check(run_main, data, outputs):
    changed, rows = copy_table(TABLE), slice(len(data.y), None)
    changed["y"][rows] = np.where(changed["y"][rows] == "yes", "no", "yes")
    changed["age"][rows] = "99"
    changed["job"][rows] = "never seen"
    changed["euribor3m"][rows] = "0.1"
    assert run_main(changed, 2) == outputs


def test_files_of_the_check(outputs, checks):
    names = {name.split("/", 1)[1] for name in outputs if name.startswith("client/")}
    assert {name for name in names if name.endswith(".png")} == {
        "errors.png",
        "weights.png",
        "correction_parameters.png",
        "correction_and_weights.png",
    }
    assert {"references.csv", "seeds/verdict.csv", "seeds/seeds.csv", "seeds/means.csv"} <= names
    for version in VERSIONS:
        text = outputs[f"{version}/answers.csv"].decode("utf-8-sig")
        rows = list(csv.DictReader(text.splitlines()))
        assert [row["ziarno"] for row in rows] == ["3", "4"]
        assert rows[0]["najlepszy stały krok"] == str(checks[version].main.step.method)
    forecasts = list(csv.reader(outputs["client/forecasts/seed_4.csv"].decode().splitlines()))
    assert forecasts[0] == ["wiersz", "paczka", "LR", "RF", "XGB", "MLP"]
    P = np.array(forecasts[1:], dtype=float)[:, 2:]
    np.testing.assert_array_equal(P, checks["client"].results[1].base.stream.P)


def test_the_check_stops_if_the_data_have_a_fault(run_main, tmp_path):
    changed = copy_table(TABLE)
    changed["y"][3] = "maybe"
    with pytest.raises(SystemExit, match="NIE przeszła: the label is neither yes nor no"):
        run_main(changed)
    with pytest.raises(SystemExit, match="Brakuje pliku"):
        bank_check.main(data_path=tmp_path / "missing.csv")
