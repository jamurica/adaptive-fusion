"""Figures of the fusion check: error of three methods and the weights of the constant step."""

from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from adaptive_fusion.base_model_figures import LINES as MODEL_LINES
from adaptive_fusion.base_model_figures import MARKER_STEP
from adaptive_fusion.config import SyntheticSettings
from adaptive_fusion.synthetic_figures import (
    INK,
    MUTED,
    TITLES,
    mark_change,
    style_axis,
    with_margin,
)

# Label, colour, line style, width. Both the styles and the widths differ, so the lines can be told
# apart in a black-and-white print. Equal weights look the same as in the base model figures.
ERROR_LINES = (
    ("równe wagi", INK, (0, (6, 1.5)), 1.4),
    ("stałe zoptymalizowane wagi", "#8a5cd6", (0, (1, 1)), 2.0),
    ("stały krok", "#d6286f", "-", 2.0),
)
# Errors right after this change are several times larger than anywhere else, so on a common scale
# the lines of the other figures would be flat.
OWN_SCALE = "class_share"


def save_fusion_figures(
    errors: dict[str, np.ndarray],
    weights: dict[str, np.ndarray],
    step_name: str,
    first_batch: int,
    first_scored_batch: int,
    n_seeds: int,
    settings: SyntheticSettings,
    output_dir: Path,
) -> list[Path]:
    """Save one PNG file per scenario.

    errors holds one array per scenario: rows are batches, columns follow ERROR_LINES. weights holds
    the weights of the constant step: rows are batches, columns are the base models. Both are
    already averaged over the seeds. All figures share the same scales, apart from the errors in
    OWN_SCALE.
    """
    common_limit = max(values.max() for s, values in errors.items() if s != OWN_SCALE)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for scenario in errors:
        figure = Figure(figsize=(10, 8.5), layout="constrained")
        figure.suptitle(f"{TITLES[scenario]} ({scenario})", color=INK, fontsize=14)
        axis, axis_weights = figure.subplots(2, 1, height_ratios=(1.1, 1))
        batches = np.arange(first_batch, first_batch + len(errors[scenario]))

        limit = errors[scenario].max() if scenario == OWN_SCALE else common_limit
        limits = with_margin(0.0, limit)
        lines = zip(ERROR_LINES, errors[scenario].T, strict=True)
        for (label, color, style, width), values in lines:
            axis.plot(batches, values, color=color, linestyle=style, linewidth=width, label=label)
        title = f"a. Nadwyżka błędu w paczce, średnia z {n_seeds} ziaren (mniej znaczy lepiej)"
        _finish(axis, title, r"średnia z $(\hat{p} - p)^2$", limits)

        lines = zip(MODEL_LINES[:-1], weights[scenario].T, strict=True)
        for column, ((label, color, style, marker), values) in enumerate(lines):
            axis_weights.plot(
                batches,
                values,
                color=color,
                linestyle=style,
                linewidth=1.8,
                marker=marker,
                markersize=7,
                markeredgecolor="white",
                # Markers of different lines are placed at different batches.
                markevery=(2 * column, MARKER_STEP),
                label=label,
            )
        title = f"b. Wagi modeli, {step_name}, średnia z {n_seeds} ziaren"
        _finish(axis_weights, title, "waga", with_margin(0.0, 1.0))
        axis_weights.set_xlabel("numer paczki w pełnych danych (liczony od 0)", color=MUTED)

        for chart, legend_position in ((axis, -0.08), (axis_weights, -0.16)):
            chart.set_xlim(first_batch - 1, first_batch + len(batches))
            chart.axvspan(first_batch - 1, first_scored_batch - 0.5, color="#f3f3f3", zorder=0)
            mark_change(chart, scenario, settings)
            chart.legend(
                loc="upper center", bbox_to_anchor=(0.5, legend_position), ncols=5, frameon=False
            )
        axis.text(first_batch, limits[1], " rozgrzewka", color=MUTED, va="top")
        paths.append(output_dir / f"{scenario}.png")
        figure.savefig(paths[-1], dpi=150)
    return paths


def _finish(axis, title: str, label: str, limits) -> None:
    axis.set_title(title, loc="left", color=INK, fontsize=11)
    axis.set_ylabel(label, color=MUTED)
    axis.set_ylim(limits)
    style_axis(axis)
