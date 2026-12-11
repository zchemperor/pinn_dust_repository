"""Plot regional spatial holdouts in publication formats."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from style_jcp import apply_style, save_figure_all_formats


ROOT = Path(__file__).resolve().parents[1]
SPLITS = ROOT / "Data" / "model_results" / "v5_pmip4_2d" / "p3_protocol"
FIGURES = ROOT / "Figures"
OUTER = ["outer_north_america", "outer_east_asia", "outer_tropical_atlantic_africa"]
TITLES = ["North America", "East Asia", "Tropical Atlantic-Africa"]


def main() -> None:
    apply_style()
    figure = plt.figure(figsize=(5.02, 2.50), constrained_layout=True)
    grid = figure.add_gridspec(2, 3, height_ratios=[1, 0.10])
    axes = [figure.add_subplot(grid[0, i]) for i in range(3)]
    for axis, name, title in zip(axes, OUTER, TITLES):
        train = pd.read_csv(SPLITS / name / "train_records.csv")
        test = pd.read_csv(SPLITS / name / "test_records.csv")
        p2_dev = train[train["p2_development_record"]]
        remaining = train[~train["p2_development_record"]]
        axis.scatter(remaining["lon"], remaining["lat"], s=15, color="#6c757d", label=f"other training (n={len(remaining)})")
        axis.scatter(test["lon"], test["lat"], s=24, color="#c65d3b", label=f"held-out records (n={len(test)})")
        axis.scatter(p2_dev["lon"], p2_dev["lat"], s=24, color="#e0a100", marker="s", label=f"development in training (n={len(p2_dev)})")
        axis.set(title=f"({chr(97 + OUTER.index(name))}) {title}", xlim=(-180, 180), ylim=(-90, 90), xlabel="Longitude (degrees)")
        axis.set_xticks(range(-180, 181, 90))
        axis.set_yticks(range(-90, 91, 30))
        axis.set_title(f"({chr(97 + OUTER.index(name))}) {title}", pad=13)
        axis.text(0.02, 1.01, f"{len(train)} = {len(remaining)}+{len(p2_dev)}; test {len(test)}",
                  transform=axis.transAxes, va="bottom", fontsize=7)
    axes[0].set_ylabel("Latitude (degrees)")

    # Use explicit labels instead of a Matplotlib legend: the latter loses its
    # text in the EPS-to-PDF conversion used by the manuscript toolchain.
    legend_axis = figure.add_subplot(grid[1, :])
    legend_axis.set_axis_off()
    legend_items = [
        ("#6c757d", "o", 15, "Other training records"),
        ("#c65d3b", "o", 24, "Held-out records"),
        ("#e0a100", "s", 24, "Development: 36 in training"),
    ]
    for x, (color, marker, size, label) in zip([0.01, 0.34, 0.61], legend_items):
        legend_axis.scatter([x], [0.5], s=size, color=color, marker=marker,
                            transform=legend_axis.transAxes, clip_on=False, zorder=4)
        legend_axis.text(x + 0.02, 0.5, label, transform=legend_axis.transAxes,
                         va="center", fontsize=7, color="black", zorder=4)
    save_figure_all_formats(FIGURES / "spatial_holdout_regions", fig=figure, dpi=300)
    plt.close(figure)


if __name__ == "__main__":
    main()
