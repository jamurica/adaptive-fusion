"""Figures of the checks of the real data sets. They show only the tuning period.

settings is always RealCheckSettings from real_check.py. It is not imported here, because that
module uses this one.
"""

from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from adaptive_fusion.base_model_figures import LINES as MODEL_LINES
from adaptive_fusion.synthetic_figures import BLUE, INK, MUTED, style_axis, with_margin

MARKER_STEP = 20
SHADE = "#f3f3f3"

# Colour, line style, width, marker, in the order: equal weights, best single model, constant step,
# DMA. The styles and markers differ, so the lines can be told apart in a black-and-white print.
ERROR_STYLES = (
    (INK, (0, (6, 1.5)), 1.5, None),
    (BLUE, "-.", 1.8, "o"),
    ("#d6286f", "-", 2.0, "s"),
    ("#7a4fd0", (0, (1, 1)), 2.0, "^"),
)


def block_means(values: np.ndarray, size: int) -> np.ndarray:
    """Return the means of consecutive blocks. An incomplete last block is left out."""
    n_blocks = len(values) // size
    return values[: n_blocks * size].reshape(n_blocks, size).mean(axis=1)


def save_real_figures(
    title: str,
    errors: dict[str, np.ndarray],
    weights: dict[str, np.ndarray],
    parameters: dict[str, np.ndarray],
    sizes: np.ndarray,
    settings,
    output_dir: Path,
) -> list[Path]:
    """Save three PNG files. title is the beginning of the title of every figure.

    The arrays start at the first tuning batch. sizes holds the number of rows of every batch, and
    errors holds four methods in the order of ERROR_STYLES.
    """
    figures = {
        "errors.png": _draw_errors(errors, sizes, settings),
        "weights.png": _draw_weights(weights, settings),
        "correction_parameters.png": _draw_parameters(parameters, settings),
    }
    subjects = ("błąd metod", "wagi modeli", "parametry korekty")
    for figure, subject in zip(figures.values(), subjects, strict=True):
        text = f"{title}: {subject} w okresie strojenia"
        figure.suptitle(text, color=INK, fontsize=14)
    return save_figures(figures, output_dir)


def save_figures(figures: dict[str, Figure], output_dir: Path) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, figure in figures.items():
        paths.append(output_dir / name)
        figure.savefig(paths[-1], dpi=150)
    return paths


def _draw_errors(errors: dict[str, np.ndarray], sizes: np.ndarray, settings) -> Figure:
    figure = Figure(figsize=(11, 5.5), layout="constrained")
    axis, block = figure.subplots(), settings.error_block
    for (name, values), (color, style, width, marker) in zip(
        errors.items(), ERROR_STYLES, strict=True
    ):
        # Every row counts once, also when the batches have different sizes.
        means = block_means(values * sizes, block) / block_means(sizes, block)
        centres = settings.tuning_batch + np.arange(len(means)) * block + (block - 1) / 2
        axis.plot(
            centres,
            means,
            color=color,
            linestyle=style,
            linewidth=width,
            marker=marker,
            markersize=6,
            markeredgecolor="white",
            label=name,
        )
    axis.set_xlim(settings.tuning_batch - 1, settings.test_batch)
    axis.set_ylabel("Brier Score", color=MUTED)
    title = f"Średnia w blokach po {block} paczek, z korektą (mniej znaczy lepiej)"
    finish_axis(axis, title, settings)
    figure.legend(loc="outside lower center", ncols=2, frameon=False)
    return figure


def _draw_weights(weights: dict[str, np.ndarray], settings) -> Figure:
    figure = Figure(figsize=(11, 3.4 * len(weights) + 1), layout="constrained")
    axes = figure.subplots(len(weights), 1, sharex=True, squeeze=False)[:, 0]
    for axis, (name, values) in zip(axes, weights.items(), strict=True):
        batches = settings.tuning_batch + np.arange(len(values))
        lines = zip(MODEL_LINES[:-1], values.T, strict=True)
        for column, ((label, color, style, marker), line) in enumerate(lines):
            axis.plot(
                batches,
                line,
                color=color,
                linestyle=style,
                linewidth=1.8,
                marker=marker,
                markersize=6,
                markeredgecolor="white",
                # Markers of different lines are placed at different batches.
                markevery=(5 * column, MARKER_STEP),
                label=label,
            )
        axis.set_xlim(settings.tuning_batch - 1, settings.test_batch)
        axis.set_ylim(with_margin(0.0, 1.0))
        axis.set_ylabel("waga", color=MUTED)
        finish_axis(axis, name, settings)
    for axis in axes[:-1]:
        axis.set_xlabel("")
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncols=4, frameon=False)
    return figure


def _draw_parameters(parameters: dict[str, np.ndarray], settings) -> Figure:
    figure = Figure(figsize=(11, 7), layout="constrained")
    axes = figure.subplots(2, 1, sharex=True)
    panels = (
        ("a: pewność prognoz (1 oznacza brak zmiany)", "a", 1.0),
        ("d: przesunięcie prognoz (0 oznacza brak zmiany)", "d", 0.0),
    )
    # The same colours as in the error figure.
    styles = (ERROR_STYLES[0], ERROR_STYLES[2])
    for column, (axis, (title, label, neutral)) in enumerate(zip(axes, panels, strict=True)):
        for (name, values), (color, style, width, _) in zip(
            parameters.items(), styles, strict=True
        ):
            batches = settings.tuning_batch + np.arange(len(values))
            axis.plot(
                batches,
                values[:, column],
                color=color,
                linestyle=style,
                linewidth=width,
                label=name,
            )
        axis.axhline(neutral, color=MUTED, linewidth=1)
        axis.margins(y=0.12)  # room for the word above the lines
        axis.set_xlim(settings.tuning_batch - 1, settings.test_batch)
        axis.set_ylabel(label, color=MUTED)
        finish_axis(axis, title, settings)
    axes[0].set_xlabel("")
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncols=2, frameon=False)
    return figure


def finish_axis(axis, title: str, settings) -> None:
    axis.set_title(title, loc="left", color=INK, fontsize=11)
    axis.set_xlabel(settings.batch_label, color=MUTED)
    start, end = settings.tuning_batch - 1, settings.first_scored_batch - 0.5
    axis.axvspan(start, end, color=SHADE, zorder=0)
    axis.text(
        0.005, 0.98, "rozgrzewka", transform=axis.transAxes, color=MUTED, va="top", fontsize=9
    )
    for batch, text in settings.borders.items():
        if settings.tuning_batch < batch < settings.test_batch:
            axis.axvline(batch - 0.5, color=INK, linestyle=":", linewidth=1.2)
            where = axis.get_xaxis_transform()
            axis.text(batch, 0.02, text, transform=where, color=MUTED, va="bottom", fontsize=9)
    style_axis(axis)
