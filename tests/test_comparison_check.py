import csv
from dataclasses import replace

import numpy as np
import pytest
from test_fusion_check import FUSION, SETTINGS

from adaptive_fusion import base_model_check, fusion_check
from adaptive_fusion.comparison_check import (
    BOA,
    DMA,
    GRID_NAMES,
    LOSS,
    MAIN_COLUMNS,
    QP_BAYES,
    QP_BAYES_UNSEEN,
    RELATION_SCENARIOS,
    STACKING,
    STEP,
    TUNED,
    Comparison,
    Difference,
    MethodSetting,
    build_all_methods,
    make_method,
    method_keys,
    run_comparison,
    save_figures,
    save_tables,
    setting_edges,
    summary,
    unfinished_lines,
)
from adaptive_fusion.config import MethodGrids
from adaptive_fusion.correction import PlattCorrection
from adaptive_fusion.fusion_check import EQUAL, FIXED, SHARE, WITH, FusionResult, Key, MethodRun
from adaptive_fusion.prequential import run
from adaptive_fusion.stream import Stream
from adaptive_fusion.synthetic import SCENARIOS, generate

GRIDS = MethodGrids(
    stacking={"inputs": ["probability", "logit"], "C": [1]},
    loss_weighting={"window": [2], "power": [5, 20]},
    dma={"forgetting": [0.9], "switching": [False, True]},
    qp_bayes={"drift": [0.001, 0.01], "start_variance": [0.1]},
    boa={"forgetting": [0, 0.1], "fixed_share": [0.02]},
)


@pytest.fixture(scope="module")
def checked():
    """Run the whole comparison on small data and record the seeds it generates."""
    used_seeds = set()

    def recorded_generate(scenario, settings, seed):
        used_seeds.add(seed)
        return generate(scenario, settings, seed)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(base_model_check, "generate", recorded_generate)
        patch.setattr(fusion_check, "generate", recorded_generate)
        # The small MLP has only 50 iterations, so its warnings are expected.
        with pytest.warns(match="Maximum iterations"):
            comparison = run_comparison(SETTINGS, FUSION, GRIDS)
    return comparison, used_seeds


def read_table(path):
    with open(path, encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


# --- Settings and differences, on numbers written by hand ---


def test_names_of_settings_are_readable():
    setting = MethodSetting(DMA, (("forgetting", 0.9), ("switching", True)))
    assert str(setting) == "DMA: zapominanie 0,9, przełączanie tak"
    setting = MethodSetting(QP_BAYES, (("drift", 0.0001), ("start_variance", 0.1)))
    assert str(setting) == "QP-Bayes: r 0,0001, s0 0,1"
    # 0 and 1 are equal to False and True in Python, but they are numbers here.
    setting = MethodSetting(BOA, (("forgetting", 0), ("fixed_share", 0.02)))
    assert str(setting) == "BOA: zapominanie 0, stały udział 0,02"
    setting = MethodSetting(STACKING, (("inputs", "logit"), ("C", 1)))
    assert str(setting) == "stacking: wejście logity, C 1"


def test_only_one_version_of_qp_bayes_sees_the_correction():
    parameters = (("drift", 0.01), ("start_variance", 0.1))
    assert make_method(MethodSetting(QP_BAYES, parameters), 8).see_correction
    assert not make_method(MethodSetting(QP_BAYES_UNSEEN, parameters), 8).see_correction


@pytest.mark.parametrize(
    ("values", "wins", "verdict"),
    [
        ([-1.0] * 9 + [-1.1], 10, "wyraźnie mniejszy błąd"),
        ([1.0] * 9 + [1.1], 0, "wyraźnie większy błąd"),
        ([-1.0, 1.0] * 5, 5, "brak wyraźnej różnicy"),
        # The interval leaves out zero, but only 7 of 10 seeds are better.
        ([-1.0] * 7 + [0.1] * 3, 7, "brak wyraźnej różnicy"),
        # 9 of 10 seeds are better, but one large loss makes the mean uncertain.
        ([-1.0] * 9 + [8.0], 9, "brak wyraźnej różnicy"),
        # The mean is 7 / 3 = 2.33 standard errors from zero, just outside 2.262 of them.
        ([-1.0] * 9 + [2.0], 9, "wyraźnie mniejszy błąd"),
        # Here it is 6.8 / 3.2 = 2.13: enough for the normal distribution, but not for ten seeds.
        ([-1.0] * 9 + [2.2], 9, "brak wyraźnej różnicy"),
    ],
)
def test_clear_difference_needs_the_interval_and_the_seeds(values, wins, verdict):
    difference = Difference(np.array(values))
    assert (difference.wins, difference.verdict) == (wins, verdict)


def test_standard_error_matches_hand_calculation():
    # Deviations from the mean 2 are -1, 0 and 1, so the standard deviation is 1.
    difference = Difference(np.array([1.0, 2.0, 3.0]))
    assert difference.mean == 2
    assert difference.standard_error == pytest.approx(1 / np.sqrt(3))


def made_up_comparison(errors_of, grids=GRIDS):
    """Return a comparison of one seed, in which errors_of(key, scenario) is the error."""
    keys = [key for name in TUNED for key in method_keys(name, FUSION, grids)]
    keys += [Key(WITH, name) for name in (*fusion_check.SHORT_NAMES, EQUAL, FIXED)]
    weights = np.full((3, 4), 0.25)
    seed = {
        # The first batch is not scored, so its error must have no influence.
        s: {key: MethodRun(np.array([999.0] + [errors_of(key, s)] * 2), weights) for key in keys}
        for s in SCENARIOS
    }
    result = FusionResult((1,), [seed], slice(1, 3), slice(2, 3), FUSION)
    return Comparison(result, grids)


def test_every_method_gets_its_own_best_setting_with_equally_weighted_scenarios():
    best = Key(WITH, MethodSetting(QP_BAYES_UNSEEN, (("drift", 0.01), ("start_variance", 0.1))))

    def errors(key, scenario):
        if key == best:
            return 1.0 if scenario == "class_share" else 3.0  # the mean is 2.75
        return 3.0 if key.method not in fusion_check.SHORT_NAMES else 5.0

    comparison = made_up_comparison(errors)
    assert comparison.choices[QP_BAYES_UNSEEN].setting == best
    assert comparison.choices[QP_BAYES_UNSEEN].criterion == pytest.approx(2.75)
    # All settings of the other version are equally good, so the first one wins.
    assert comparison.choices[QP_BAYES].setting == method_keys(QP_BAYES, FUSION, GRIDS)[0]
    assert comparison.difference(QP_BAYES_UNSEEN).values == pytest.approx([-0.25])
    # Compared directly, the version with a view of the correction is worse by the same amount.
    versions = comparison.difference(QP_BAYES, reference=QP_BAYES_UNSEEN)
    assert versions.values == pytest.approx([0.25])


def test_differences_compare_the_same_seed_of_both_methods():
    step_errors, loss_errors = [1.0, 3.0, 2.0], [2.0, 2.0, 5.0]
    loss_settings = method_keys(LOSS, FUSION, GRIDS)

    def runs_of(seed):
        def errors(key, scenario):
            return loss_errors[seed] if key in loss_settings else step_errors[seed]

        return made_up_comparison(errors).result.runs[0]

    result = FusionResult(
        (1, 2, 3), [runs_of(seed) for seed in range(3)], slice(1, 3), slice(2, 3), FUSION
    )
    difference = Comparison(result, GRIDS).difference(LOSS)
    np.testing.assert_allclose(difference.values, [1, -1, 3])
    assert difference.wins == 1


def test_error_after_the_change_is_the_mean_of_the_four_scenarios_with_a_new_relation():
    errors = dict.fromkeys(SCENARIOS, 100.0)
    errors |= {"concept_sudden": 1.0, "concept_gradual": 2.0, "both": 3.0, "concept_partial": 6.0}
    comparison = made_up_comparison(lambda key, scenario: errors[scenario])
    row = dict(zip(MAIN_COLUMNS, comparison.main_row(Key(WITH, EQUAL)), strict=True))
    assert row["błąd tuż po zmianie relacji"] == pytest.approx(12 / 4)
    assert row["błąd tuż po zmianie class_share"] == 100


def test_every_method_gets_its_own_correction_with_the_same_window():
    corrections = [pair[1] for pair in build_all_methods(SETTINGS, FUSION, GRIDS).values()]
    assert all(isinstance(correction, PlattCorrection) for correction in corrections)
    assert {correction.window for correction in corrections} == {FUSION.correction_window}
    assert len({id(correction) for correction in corrections}) == len(corrections)


def test_edges_are_reported_only_for_numbers():
    comparison = made_up_comparison(lambda key, scenario: 1.0)
    # The first setting of every grid wins. Lists with one value have no edges.
    assert comparison.edges(STACKING) == []
    assert comparison.edges(DMA) == []
    assert comparison.edges(QP_BAYES) == ["r (siatka ma tylko dwie wartości)"]
    wider = replace(GRIDS, qp_bayes={"drift": [0.001, 0.01, 0.1], "start_variance": [0.1]})
    assert made_up_comparison(lambda key, scenario: 1.0, wider).edges(QP_BAYES) == ["r"]


@pytest.mark.parametrize(
    ("name", "limit", "edge"),
    [
        (DMA, ("forgetting", 1), ("forgetting", 0.5)),
        (QP_BAYES, ("drift", 0), ("drift", 0.1)),
        (QP_BAYES_UNSEEN, ("drift", 0), ("drift", 0.1)),
        (BOA, ("forgetting", 0), ("forgetting", 0.5)),
    ],
)
def test_natural_limits_are_not_edges(name, limit, edge):
    grids = replace(
        GRIDS,
        dma={"forgetting": [0.5, 0.9, 1], "switching": [False]},
        qp_bayes={"drift": [0, 0.01, 0.1], "start_variance": [0.1]},
        boa={"forgetting": [0, 0.1, 0.5], "fixed_share": [0.02]},
    )
    assert setting_edges(name, MethodSetting(name, (limit,)), FUSION, grids) == []
    assert len(setting_edges(name, MethodSetting(name, (edge,)), FUSION, grids)) == 1


def test_fits_that_did_not_converge_are_counted_and_named():
    comparison = made_up_comparison(lambda key, scenario: 1.0)
    first, second = method_keys(STACKING, FUSION, GRIDS)
    runs = comparison.result.runs[0]
    for scenario in ("both", "no_drift"):
        runs[scenario][second] = replace(runs[scenario][second], converged=False)
    counts = {str(key.method): comparison.unfinished(key) for key in (first, second)}
    assert list(counts.values()) == [0, 2]
    assert unfinished_lines(counts, 8) == [
        "Niezbieżne dopasowania stackingu: 2 z 16",
        "  stacking: wejście logity, C 1: 2 z 8",
    ]


# --- Leakage ---


def test_methods_fitted_once_do_not_see_the_scored_batches():
    """The Stream begins with 8 tuning batches of 10 rows, and the scored ones follow."""
    rng = np.random.default_rng(0)
    p = rng.uniform(0.1, 0.9, size=160)
    P = np.clip(p[:, None] + rng.normal(scale=[0.05, 0.1, 0.2, 0.3], size=(160, 4)), 0, 1)
    y = (rng.uniform(size=160) < p).astype(int)

    def fused(key, first_changed, last_changed):
        """Return the combined forecasts after the labels of the given batches are reversed."""
        labels, rows = y.copy(), slice(first_changed * 10, last_changed * 10)
        labels[rows] = 1 - labels[rows]
        method, correction = build_all_methods(SETTINGS, FUSION, GRIDS)[key]
        stream = Stream(P=P, y=labels, X=np.zeros((160, 1)))
        return run(stream, method, correction, SETTINGS.config).fused

    for key in (Key(WITH, FIXED), *method_keys(STACKING, FUSION, GRIDS)):
        before = fused(key, 0, 0)
        # Neither the labels of the first scored batch nor any later ones may matter.
        np.testing.assert_array_equal(fused(key, 8, 16), before, err_msg=str(key))
        # The labels of the first and of the last tuning batch do matter.
        for batch in (0, 7):
            assert not np.array_equal(fused(key, batch, batch + 1)[80:], before[80:]), key


def test_the_delay_of_the_labels_shortens_the_training_on_artificial_data():
    late = replace(SETTINGS, config=replace(SETTINGS.config, label_delay=2))
    assert SETTINGS.periods.training == slice(0, 160)
    assert late.periods.training == slice(0, 140)


# --- The whole comparison on small data ---


def test_only_development_seeds_are_used(checked):
    comparison, used_seeds = checked
    assert used_seeds == {1, 2}
    assert comparison.result.seeds == (1, 2)


def test_every_setting_is_run_and_only_stacking_has_no_weights(checked):
    comparison, _ = checked
    # Four models, equal and fixed weights, 2 settings of each of the 7 methods, class share.
    assert len(build_all_methods(SETTINGS, FUSION, GRIDS)) == 4 + 2 + 7 * 2
    for runs in comparison.result.runs:
        for scenario in SCENARIOS:
            assert len(runs[scenario]) == 4 + 2 + 7 * 2 + 1
            for key, method in runs[scenario].items():
                stacked = isinstance(key.method, MethodSetting) and key.method.method == STACKING
                assert (method.weights is None) == (stacked or key.method == SHARE)
                assert np.all(np.isfinite(method.errors))


def test_earlier_methods_have_the_same_errors_as_in_the_earlier_check(checked):
    comparison, _ = checked
    with pytest.warns(match="Maximum iterations"):
        earlier = fusion_check.run_check(SETTINGS, FUSION)
    keys = [key for key in comparison.result.runs[0]["both"] if key in earlier.runs[0]["both"]]
    assert len(keys) == 4 + 2 + 2 + 1
    for key in keys:
        for scenario in SCENARIOS:
            np.testing.assert_array_equal(
                comparison.result.batch_errors(key, scenario), earlier.batch_errors(key, scenario)
            )
    assert comparison.choices[STEP].setting == earlier.step


def test_all_methods_agree_before_the_change(checked):
    comparison, _ = checked
    for scenario in SCENARIOS:
        for key in comparison.reported.values():
            np.testing.assert_array_equal(
                comparison.result.batch_errors(key, scenario)[:, :14],
                comparison.result.batch_errors(key, "no_drift")[:, :14],
            )


def test_tables_agree_with_the_runs(checked, tmp_path):
    comparison, _ = checked
    tables = {path.name: read_table(path) for path in save_tables(comparison, tmp_path)}

    rows = {row["metoda"]: row for row in tables["comparison.csv"]}
    assert len(rows) == 7 + 3
    result, key = comparison.result, comparison.choices[LOSS].setting
    scored = {s: result.batch_errors(key, s)[:, 8:24].mean() for s in SCENARIOS}
    after = {s: result.batch_errors(key, s)[:, 14:19].mean() for s in SCENARIOS}
    row = {name: float(value) for name, value in rows[LOSS].items() if name != "metoda"}
    assert row["both"] == pytest.approx(scored["both"], abs=1e-6)
    assert row["średni błąd"] == pytest.approx(np.mean(list(scored.values())), abs=1e-6)
    relation = np.mean([after[s] for s in RELATION_SCENARIOS])
    assert row["błąd tuż po zmianie relacji"] == pytest.approx(relation, abs=1e-6)
    assert row["błąd tuż po zmianie class_share"] == pytest.approx(after["class_share"], abs=1e-6)
    movement = result.movement(key, "no_drift").mean()
    assert row["ruch wag, no_drift"] == pytest.approx(movement, abs=1e-6)
    assert rows[STACKING]["ruch wag, średnio"] == "nan"
    assert float(rows[EQUAL]["ruch wag, średnio"]) == 0

    assert [row["metoda"] for row in tables["settings.csv"]] == list(TUNED)
    assert len(tables["grids.csv"]) == 2 * len(TUNED)
    for name in GRID_NAMES:
        errors = [float(r["średni błąd"]) for r in tables["grids.csv"] if r["metoda"] == name]
        assert min(errors) == pytest.approx(float(rows[name]["średni błąd"]), abs=1e-6)

    differences = tables["differences.csv"]
    # Nine methods against the constant step, and the two versions of QP-Bayes against each other.
    assert len(differences) == (9 + 1) * (1 + len(SCENARIOS) + 1)

    def seed_errors(name, scenario, batches):
        errors = result.batch_errors(comparison.choices[name].setting, scenario)
        return errors[:, batches].mean(axis=1)

    def check_row(name, reference, area, values):
        row = next(
            r
            for r in differences
            if (r["metoda"], r["porównana z"], r["scenariusz"]) == (name, reference, area)
        )
        assert float(row["średnia różnica błędu"]) == pytest.approx(values.mean(), abs=1e-6)
        assert int(row["ziarna z mniejszym błędem"]) == np.sum(values < 0)

    scored, after = slice(8, 24), slice(14, 19)
    values = seed_errors(LOSS, "both", scored) - seed_errors(STEP, "both", scored)
    check_row(LOSS, STEP, "both", values)
    values = [
        seed_errors(QP_BAYES, s, after) - seed_errors(QP_BAYES_UNSEEN, s, after)
        for s in RELATION_SCENARIOS
    ]
    check_row(QP_BAYES, QP_BAYES_UNSEEN, "tuż po zmianie relacji", np.mean(values, axis=0))


def test_figures_and_summary_are_ready_to_read(checked, tmp_path):
    comparison, _ = checked
    paths = save_figures(comparison, SETTINGS, tmp_path)
    assert [path.name for path in paths] == ["error_and_movement.png", "weights_concept_sudden.png"]
    assert all(path.stat().st_size > 0 for path in paths)

    text = summary(comparison)
    for name in comparison.reported:
        assert name in text
    assert "Ziarna rozwojowe: 1-2" in text
