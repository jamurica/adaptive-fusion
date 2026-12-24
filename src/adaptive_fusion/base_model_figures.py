"""Figures of the base model check: excess error in every batch after training."""

from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from adaptive_fusion.config import SyntheticSettings
from adaptive_fusion.synthetic_figures import (
    BLUE,
    INK,
    MUTED,
    ORANGE,
    TITLES,
    mark_change,
    style_axis,
    with_margin,
)

# One entry per line: label, colour, line style, marker. The styles and markers differ, so the
# lines can be told apart in a black-and-white print.
LINES = (
    ("regresja logistyczna", BLUE, "-", "o"),
    ("Random Forest", ORANGE, "--", "s"),
    ("XGBoost", "#00b894", "-.", "^"),
    ("MLP", "#f2a600", (0, (1, 1)), "D"),
    ("równe wagi", INK, (0, (6, 1.5)), None),
)
MARKER_STEP = 10


def save_error_figures(
    batch_errors: dict[str, np.ndarray],
    first_batch: int,
    n_seeds: int,
    settings: SyntheticSettings,
    output_dir: Path,
) -> list[Path]:
    """Save one PNG file per scenario.

    batch_errors holds one array per scenario: rows are batches, columns follow LINES, and the
    values are already averaged over the seeds. All figures share one vertical scale.
    """
    limits = with_margin(0.0, max(errors.max() for errors in batch_errors.values()))
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for scenario, errors in batch_errors.items():
        figure = _draw(scenario, errors, first_batch, n_seeds, settings, limits)
        paths.append(output_dir / f"{scenario}.png")
        figure.savefig(paths[-1], dpi=150)
    return paths


def _draw(scenario, errors, first_batch, n_seeds, settings, limits) -> Figure:
    figure = Figure(figsize=(10, 5.5), layout="constrained")
    figure.suptitle(f"{TITLES[scenario]} ({scenario})", color=INK, fontsize=14)
    axis = figure.subplots()
    batches = np.arange(first_batch, first_batch + len(errors))
    for column, (label, color, style, marker) in enumerate(LINES):
        axis.plot(
            batches,
            errors[:, column],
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
    axis.set_title(
        f"Nadwyżka błędu w paczce, średnia z {n_seeds} ziaren (mniej znaczy lepiej)",
        loc="left",
        color=INK,
        fontsize=11,
    )
    axis.set_xlabel("numer paczki w pełnych danych (liczony od 0)", color=MUTED)
    axis.set_ylabel(r"średnia z $(\hat{p} - p)^2$", color=MUTED)
    axis.set_xlim(first_batch - 1, first_batch + len(errors))
    axis.set_ylim(limits)
    style_axis(axis)
    mark_change(axis, scenario, settings)
    figure.legend(loc="outside lower center", ncols=3, frameon=False)
    return figure
