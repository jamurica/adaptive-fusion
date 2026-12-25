"""The figure that belongs only to the NBA data: absences over time.

The other figures are in real_figures.py.
"""

from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from adaptive_fusion.nba_absences import BatchMeans
from adaptive_fusion.real_figures import save_figures
from adaptive_fusion.synthetic_figures import BLUE, INK, MUTED, style_axis

X_LABEL = "numer paczki (liczony od 0)"


def save_absence_figure(batches: BatchMeans, first_batch: int, output_dir: Path) -> Path:
    """Save the mean index of every batch. first_batch is the number of the first of them."""
    figure = Figure(figsize=(11, 5), layout="constrained")
    figure.suptitle(
        "NBA: brakujące minuty w kolejnych paczkach, sezony uczenia i strojenia",
        color=INK,
        fontsize=14,
    )
    axis = figure.subplots()
    means, seasons = batches.means, batches.seasons
    numbers = first_batch + np.arange(len(means))
    for name, level in batches.season_means.items():
        own = seasons == name
        # Every season is a separate line, because nothing is known between the seasons.
        axis.plot(
            numbers[own],
            means[own],
            color=BLUE,
            linewidth=1.8,
            marker="o",
            markersize=4,
            label="średnia paczki",
        )
        axis.hlines(
            level,
            numbers[own][0] - 0.5,
            numbers[own][-1] + 0.5,
            color=INK,
            linestyle=(0, (6, 1.5)),
            linewidth=1.2,
            label="średnia sezonu",
        )
        if numbers[own][0] > first_batch:
            axis.axvline(numbers[own][0] - 0.5, color=INK, linestyle=":", linewidth=1.2)
        where = axis.get_xaxis_transform()
        text = name.replace("-", "/")
        axis.text(
            numbers[own].mean(), 0.99, text, transform=where, color=INK, ha="center", va="top"
        )
    axis.set_ylim(0, 1.15 * float(np.nanmax(means)))
    axis.set_xlim(numbers[0] - 1, numbers[-1] + 1)
    axis.set_ylabel("średni indeks absencji", color=MUTED)
    axis.set_xlabel(X_LABEL, color=MUTED)
    style_axis(axis)
    handles, labels = axis.get_legend_handles_labels()
    figure.legend(handles[:2], labels[:2], loc="outside lower center", ncols=2, frameon=False)
    return save_figures({"absences.png": figure}, output_dir)[0]
