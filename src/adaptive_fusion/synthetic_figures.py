"""Save one figure per synthetic scenario. Run: python -m adaptive_fusion.synthetic_figures"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from adaptive_fusion.config import SyntheticSettings, load_config, load_synthetic_settings
from adaptive_fusion.metrics import excess_error
from adaptive_fusion.synthetic import SCENARIOS, SyntheticData, generate, old_probability

CONFIG_PATH = Path("config/default.toml")
OUTPUT_DIR = Path("results/figures")

TITLES = {
    "no_drift": "Brak zmian",
    "unused_feature": "Zmiana cechy x5, która nie wpływa na etykietę",
    "data_drift": "Zmiana rozkładu cechy x1",
    "concept_sudden": "Nagła zmiana relacji między cechami a etykietą",
    "concept_gradual": "Stopniowa zmiana relacji między cechami a etykietą",
    "both": "Jednoczesna zmiana rozkładu x1 i relacji",
    "class_share": "Zmiana udziału klasy 1",
    "concept_partial": "Nagła, częściowa zmiana relacji między cechami a etykietą",
}

BLUE, ORANGE = "#257de0", "#f47230"
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"


@dataclass(frozen=True, eq=False)
class BatchSummary:
    """One value per batch for every line of a figure."""

    mean_x1: np.ndarray
    mean_x5: np.ndarray
    class_share: np.ndarray
    relation_change: np.ndarray  # mean of (p_old(x) - p)^2


def summarise(data: SyntheticData, batch_size: int) -> BatchSummary:
    """Calculate the plotted values of every batch."""
    starts = range(0, len(data.y), batch_size)
    batches = [slice(start, start + batch_size) for start in starts]
    x1, x5 = (data.X[:, data.feature_names.index(name)] for name in ("x1", "x5"))
    p_old = old_probability(data.X)
    return BatchSummary(
        mean_x1=np.array([x1[rows].mean() for rows in batches]),
        mean_x5=np.array([x5[rows].mean() for rows in batches]),
        class_share=np.array([data.y[rows].mean() for rows in batches]),
        relation_change=np.array([excess_error(p_old[rows], data.p[rows]) for rows in batches]),
    )


def save_figures(config_path: Path = CONFIG_PATH, output_dir: Path = OUTPUT_DIR) -> list[Path]:
    """Generate all scenarios with the seed from the config and save one PNG file for each."""
    settings = load_synthetic_settings(config_path)
    seed = load_config(config_path).seed
    summaries = {
        scenario: summarise(generate(scenario, settings, seed), settings.batch_size)
        for scenario in SCENARIOS
    }
    # All figures share the same scales. Otherwise ordinary noise could look like a change.
    means = [values for s in summaries.values() for values in (s.mean_x1, s.mean_x5)]
    limits = (
        with_margin(np.min(means), np.max(means)),
        (0.0, 1.0),
        with_margin(0.0, max(s.relation_change.max() for s in summaries.values())),
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for scenario, summary in summaries.items():
        paths.append(output_dir / f"{scenario}.png")
        _draw(scenario, summary, settings, limits).savefig(paths[-1], dpi=150)
    return paths


def with_margin(low: float, high: float) -> tuple[float, float]:
    # The fallback keeps the axis valid when all values are equal, e.g. for zero strength.
    margin = 0.06 * (high - low) or 0.01
    return low - margin, high + margin


def _draw(scenario: str, summary: BatchSummary, settings: SyntheticSettings, limits) -> Figure:
    # Figure is used directly instead of pyplot, so no window or graphical backend is needed.
    figure = Figure(figsize=(9, 8.5), layout="constrained")
    figure.suptitle(f"{TITLES[scenario]} ({scenario})", color=INK, fontsize=14)
    axes = figure.subplots(3, 1, sharex=True)

    batches = np.arange(settings.n_batches)
    # The line styles differ, so the lines can be told apart in a black-and-white print.
    axes[0].plot(batches, summary.mean_x1, color=BLUE, linestyle="-", label="cecha x1")
    axes[0].plot(batches, summary.mean_x5, color=ORANGE, linestyle="--", label="cecha x5")
    axes[1].plot(batches, summary.class_share, color=BLUE, label="udział klasy 1")
    axes[2].plot(batches, summary.relation_change, color=BLUE, label="różnica")

    texts = (
        ("a. Średnia cech x1 i x5 w paczce", "średnia"),
        ("b. Udział klasy 1 w paczce", "udział"),
        (
            r"c. Zmiana relacji P(Y|X): średnia z $(p_{stare}(x) - p)^2$, zero oznacza brak zmiany",
            "średni kwadrat różnicy",
        ),
    )
    for axis, (title, label), limit in zip(axes, texts, limits, strict=True):
        axis.set_title(title, loc="left", color=INK, fontsize=11)
        axis.set_ylabel(label, color=MUTED)
        axis.set_ylim(limit)
        axis.set_xlim(-1, settings.n_batches)
        style_axis(axis)
        mark_change(axis, scenario, settings)

    axes[2].set_xlabel("numer paczki (liczony od 0)", color=MUTED)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncols=3, frameon=False)
    return figure


def style_axis(axis) -> None:
    """Apply the look shared by all figures, with a decimal comma on the vertical axis."""
    axis.yaxis.set_major_formatter(lambda value, _: f"{value:g}".replace(".", ","))
    axis.grid(color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)
    axis.tick_params(colors=MUTED)
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["left", "bottom"]].set_color(MUTED)


def mark_change(axis, scenario: str, settings: SyntheticSettings) -> None:
    """Mark the change half a step before the first changed batch, so between two points."""
    if scenario == "no_drift":
        return
    start = settings.change_batch - 0.5
    if scenario == "concept_gradual":
        end = start + settings.gradual_batches
        last = settings.change_batch + settings.gradual_batches - 1
        label = f"okres przejściowy (paczki {settings.change_batch}-{last})"
        axis.axvspan(start, end, color="#d9d9d9", zorder=0, label=label)
    else:
        label = f"początek zmiany (paczka {settings.change_batch})"
        axis.axvline(start, color=INK, linestyle=":", linewidth=1.5, label=label)


if __name__ == "__main__":
    for path in save_figures():
        print(f"Zapisano: {path}")
