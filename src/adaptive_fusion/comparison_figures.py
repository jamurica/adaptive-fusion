"""Figures of the comparison: error against weight movement, and the weights over time."""

from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from adaptive_fusion.base_model_figures import LINES as MODEL_LINES
from adaptive_fusion.base_model_figures import MARKER_STEP
from adaptive_fusion.config import SyntheticSettings
from adaptive_fusion.synthetic_figures import (
    BLUE,
    INK,
    MUTED,
    TITLES,
    mark_change,
    style_axis,
    with_margin,
)

STEP_COLOR = "#d6286f"  # the same as in the figures of the constant step


def save_movement_figure(
    points: dict[str, tuple[float, float]], step_name: str, n_seeds: int, output_dir: Path
) -> Path:
    """Save one point per method: error on the vertical axis, weight movement on the horizontal.

    points holds the error and the movement of every method. A method without weights has nan as
    its movement and is drawn as a horizontal line. Methods that move their weights have similar
    errors, so the right panel shows them alone on a larger scale.
    """
    values = {name: (movement, 1000 * error) for name, (error, movement) in points.items()}
    moving = {name: point for name, point in values.items() if point[0] > 0}
    still = {name: point for name, point in values.items() if point[0] == 0}
    lines = {name: point[1] for name, point in values.items() if np.isnan(point[0])}
    right = max((movement for movement, _ in moving.values()), default=1.0)

    figure = Figure(figsize=(14, 6), layout="constrained")
    figure.suptitle(
        f"Błąd a ruch wag, średnia z ośmiu scenariuszy i {n_seeds} ziaren", color=INK, fontsize=14
    )
    everything, enlarged = figure.subplots(1, 2, width_ratios=(1, 1.2))

    _draw_points(everything, moving | still, step_name)
    for name, error in lines.items():
        everything.axhline(error, color=MUTED, linestyle="--", linewidth=1.5)
        everything.text(
            1.05 * right, error, f"{name} (nie ma wag)", color=INK, ha="right", va="bottom"
        )
    top = 1.1 * max([error for _, error in values.values()])
    everything.set_xlim(-0.05 * right, 1.1 * right)
    everything.set_ylim(0, top)
    _label_points(everything, still, smallest_gap=0.05 * top)
    if moving:
        lowest = min(error for _, error in moving.values())
        everything.text(
            np.mean([movement for movement, _ in moving.values()]),
            lowest - 0.05 * top,
            "metody, które zmieniają wagi\n(powiększone po prawej)",
            color=MUTED,
            ha="center",
            va="top",
        )
    everything.set_title("Wszystkie metody", loc="left", color=INK, fontsize=11)

    _draw_points(enlarged, moving, step_name)
    if moving:
        errors = [error for _, error in moving.values()]
        low, high = with_margin(min(errors), max(errors))
        enlarged.set_ylim(low, high)
        # Room for the labels to the right of the points.
        enlarged.set_xlim(0.9 * min(movement for movement, _ in moving.values()), 1.4 * right)
        _label_points(enlarged, moving, smallest_gap=0.05 * (high - low))
    title = "Tylko metody, które zmieniają wagi (oś błędu nie zaczyna się od zera)"
    enlarged.set_title(title, loc="left", color=INK, fontsize=11)

    for axis in (everything, enlarged):
        axis.set_xlabel(
            "ruch wag: suma zmian między ocenianymi paczkami (mniej znaczy spokojniej)", color=MUTED
        )
        style_axis(axis)
        axis.xaxis.set_major_formatter(_with_comma)
    everything.set_ylabel("nadwyżka błędu x 1000 (mniej znaczy lepiej)", color=MUTED)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "error_and_movement.png"
    figure.savefig(path, dpi=150)
    return path


def _with_comma(value: float, _position: int) -> str:
    return f"{value:g}".replace(".", ",")


def _draw_points(axis, points: dict[str, tuple[float, float]], step_name: str) -> None:
    for name, (movement, error) in points.items():
        is_step = name == step_name
        axis.plot(
            movement,
            error,
            marker="D" if is_step else "o" if movement > 0 else "s",
            markersize=10,
            color=STEP_COLOR if is_step else BLUE if movement > 0 else MUTED,
            markeredgecolor="white",
            linestyle="none",
        )


def _label_points(axis, points: dict[str, tuple[float, float]], smallest_gap: float) -> None:
    """Write the names to the right of the points; names of points in one place are moved apart."""
    left, right = axis.get_xlim()
    leader = {"arrowstyle": "-", "color": MUTED, "lw": 0.8, "relpos": (0, 0.5)}
    placed = []
    for name, (movement, error) in sorted(points.items(), key=lambda item: -item[1][1]):
        near = [height for x, height in placed if abs(x - movement) < 0.05 * (right - left)]
        height = min([error, *(h - smallest_gap for h in near)])
        placed.append((movement, height))
        axis.annotate(
            name,
            (movement, error),
            xytext=(movement + 0.03 * (right - left), height),
            color=INK,
            va="center",
            # A thin line leads from a moved name to its point.
            arrowprops=leader if height < error else None,
        )


def save_weight_figure(
    weights: dict[str, np.ndarray],
    scenario: str,
    seeds: tuple[int, ...],
    first_batch: int,
    first_scored_batch: int,
    settings: SyntheticSettings,
    output_dir: Path,
) -> Path:
    """Save the weights over time, one row per method.

    weights holds arrays of shape (seeds, batches, models). The left column shows the mean of all
    seeds and the right one the first seed alone, because a mean hides the shaking of the weights.
    """
    figure = Figure(figsize=(13, 3 * len(weights) + 1), layout="constrained")
    figure.suptitle(f"Wagi modeli: {TITLES[scenario].lower()} ({scenario})", color=INK, fontsize=14)
    axes = figure.subplots(len(weights), 2, sharex=True, sharey=True, squeeze=False)
    for row, (name, values) in zip(axes, weights.items(), strict=True):
        titles = (f"średnia z {len(seeds)} ziaren", f"jedno ziarno ({seeds[0]})")
        for axis, title, lines in zip(row, titles, (values.mean(axis=0), values[0]), strict=True):
            batches = np.arange(first_batch, first_batch + len(lines))
            models = zip(MODEL_LINES[:-1], lines.T, strict=True)
            for column, ((label, color, style, marker), line) in enumerate(models):
                axis.plot(
                    batches,
                    line,
                    color=color,
                    linestyle=style,
                    linewidth=1.6,
                    marker=marker,
                    markersize=6,
                    markeredgecolor="white",
                    # Markers of different lines are placed at different batches.
                    markevery=(2 * column, MARKER_STEP),
                    label=label,
                )
            axis.set_title(f"{name}\n{title}", loc="left", color=INK, fontsize=10)
            axis.set_xlim(first_batch - 1, batches[-1] + 1)
            axis.set_ylim(with_margin(0.0, 1.0))
            axis.axvspan(first_batch - 1, first_scored_batch - 0.5, color="#f3f3f3", zorder=0)
            style_axis(axis)
            mark_change(axis, scenario, settings)
        row[0].set_ylabel("waga", color=MUTED)
        row[0].text(first_batch, 1.05, " rozgrzewka", color=MUTED, va="top", fontsize=9)
    for axis in axes[-1]:
        axis.set_xlabel("numer paczki w pełnych danych (liczony od 0)", color=MUTED)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncols=5, frameon=False)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"weights_{scenario}.png"
    figure.savefig(path, dpi=150)
    return path
