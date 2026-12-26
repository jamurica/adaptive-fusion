"""The figure that belongs only to the Bank Marketing data: the correction and the weights.

The other figures are in real_figures.py.
"""

from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from adaptive_fusion.real_figures import MODEL_LINES, finish_axis, save_figures
from adaptive_fusion.synthetic_figures import INK, MUTED

# Colour, line style and marker, in the order: share of yes, forecast with the correction, without.
# The colours are not those of the base models in the lower part.
SHARE_STYLES = ((INK, "-", "o"), ("#6a4ce2", "-", None), ("#008a17", (0, (4, 1.5)), None))


def save_correction_figure(
    title: str,
    shares: dict[str, np.ndarray],
    weights: np.ndarray,
    weights_title: str,
    settings,
    output_dir: Path,
) -> Path:
    """Save the share of yes with the mean forecasts, and the weights below them.

    shares holds three arrays in the order of SHARE_STYLES, one value per tuning batch.
    """
    figure = Figure(figsize=(11, 8), layout="constrained")
    figure.suptitle(f"{title}: korekta i wagi w okresie strojenia", color=INK, fontsize=14)
    top, bottom = figure.subplots(2, 1, sharex=True)
    batches = settings.tuning_batch + np.arange(len(weights))
    for (name, values), (color, style, marker) in zip(shares.items(), SHARE_STYLES, strict=True):
        top.plot(
            batches,
            values,
            color=color,
            linestyle=style,
            linewidth=1.2 if marker else 2.0,
            marker=marker,
            markersize=4,
            label=name,
        )
    top_value = max(float(values.max()) for values in shares.values())
    # Room for the names of the months below the lines.
    top.set_ylim(-0.1 * top_value, 1.12 * top_value)
    top.set_ylabel("średnia w paczce", color=MUTED)
    for column, (label, color, style, marker) in enumerate(MODEL_LINES[:-1]):
        bottom.plot(
            batches,
            weights[:, column],
            color=color,
            linestyle=style,
            linewidth=1.8,
            marker=marker,
            markersize=6,
            markeredgecolor="white",
            markevery=(2 * column, 8),
            label=label,
        )
    bottom.set_ylim(-0.13, 1.06)
    bottom.set_ylabel("waga", color=MUTED)
    finish_axis(top, "Udział odpowiedzi „tak” i średnia prognoza równych wag", settings)
    finish_axis(bottom, f"Wagi: {weights_title}, z korektą", settings)
    top.set_xlabel("")
    for axis in (top, bottom):
        axis.set_xlim(settings.tuning_batch - 1, settings.test_batch)
        axis.legend(loc="upper left", bbox_to_anchor=(0, -0.08), ncols=4, frameon=False)
    bottom.get_legend().set_bbox_to_anchor((0, -0.14))
    return save_figures({"correction_and_weights.png": figure}, output_dir)[0]
