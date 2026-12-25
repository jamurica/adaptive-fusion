"""The figure that belongs only to Elec2: the share of UP. The other ones are in real_figures.py."""

from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from adaptive_fusion.config import Elec2Settings
from adaptive_fusion.real_figures import block_means, save_figures
from adaptive_fusion.synthetic_figures import BLUE, INK, MUTED, style_axis

BLOCK = 7  # batches in one point of the thick line
X_LABEL = "numer paczki, czyli dnia (liczony od 0)"


def save_up_share_figure(up_share: np.ndarray, settings: Elec2Settings, output_dir: Path) -> Path:
    """Save the share of UP in every batch from 0 on. It does not depend on the features."""
    return save_figures({"up_share.png": _draw_up_share(up_share, settings)}, output_dir)[0]


def _draw_up_share(up_share: np.ndarray, settings: Elec2Settings) -> Figure:
    figure = Figure(figsize=(11, 5), layout="constrained")
    figure.suptitle(
        "Elec2: dzienny udział etykiety UP, bez okresu testowego", color=INK, fontsize=14
    )
    axis = figure.subplots()
    batches = np.arange(len(up_share))
    axis.plot(batches, up_share, color=BLUE, linewidth=0.7, alpha=0.45, label="jeden dzień")
    centres = np.arange(len(up_share) // BLOCK) * BLOCK + (BLOCK - 1) / 2
    means = block_means(up_share, BLOCK)
    axis.plot(centres, means, color=INK, linewidth=2, label=f"średnia z {BLOCK} dni")
    axis.set_ylim(0, 1.12)
    axis.set_xlim(-1, len(up_share))
    axis.set_ylabel("udział UP", color=MUTED)
    first, scored, end = settings.tuning_batch, settings.first_scored_batch, len(up_share)
    for border in (first, scored):
        axis.axvline(border - 0.5, color=INK, linestyle=":", linewidth=1.5)
    for left, right, text in (
        (0, first, f"uczenie\n(0-{first - 1})"),
        (first, scored, f"rozgrzewka\n({first}-{scored - 1})"),
        (scored, end, f"część oceniana\n({scored}-{end - 1})"),
    ):
        axis.text((left + right) / 2, 1.1, text, color=INK, ha="center", va="top", fontsize=9)
    axis.set_xlabel(X_LABEL, color=MUTED)
    style_axis(axis)
    figure.legend(loc="outside lower center", ncols=2, frameon=False)
    return figure
