"""Regenerate the two spatial-comparison RMSE figures with the matched zero-wind control.

This reads frozen per-seed metric tables only. It trains nothing and recomputes
no model output. It supersedes the RMSE panels previously emitted by
``analyze_v5_p3b.py`` and ``analyze_v5_p3c.py`` so that both figures show the
matched zero-wind Diffusion-PINN alongside the wind-regularized models.

Outputs (PDF + PNG + EPS via ``style_jcp.save_figure_all_formats``):
  Figures/outer_confirmation_rmse.{pdf,png,eps}
  Figures/strict_extrapolation_rmse.{pdf,png,eps}
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from style_jcp import apply_style, save_figure_all_formats

ROOT = Path(__file__).resolve().parents[1]
V5 = ROOT / "Data" / "model_results" / "v5_pmip4_2d"
AUDIT = V5 / "wind_vs_zerowind_audit" / "metrics_by_seed.csv"
FIGURES = ROOT / "Figures"

CONFIRM_SPLITS = ["outer_north_america", "outer_east_asia", "outer_tropical_atlantic_africa"]
CONFIRM_LABELS = ["North America", "East Asia", "Tropical Atlantic-Africa"]
STRESS_SPLITS = ["stress_leave_south", "stress_leave_tropics", "stress_leave_north_excluding_p2dev"]
STRESS_LABELS = ["Southern\nhigh latitudes", "Tropical\nbelt", "Northern\nhigh latitudes"]

COLORS = {
    "Wind-PINN": "#2a6f97",
    "Diffusion-PINN (zero wind)": "#3d9970",
    "Relative-D PINN": "#c65d3b",
    "No-PDE MLP": "#6c757d",
    "GP/RBF": "#e0a100",
}


def per_seed_table() -> pd.DataFrame:
    audit = pd.read_csv(AUDIT)
    rows = []
    for _, r in audit.iterrows():
        label = {"wind": "Wind-PINN", "zerowind": "Diffusion-PINN (zero wind)", "nopde": "No-PDE MLP"}[r["model"]]
        rows.append({"stage": r["stage"], "split": r["split"], "model": label, "seed": r["seed"], "rmse": r["rmse"]})
    for stage, path in (("p3b", V5 / "p3b_analysis" / "p3b_metrics_all_seeds.csv"),
                        ("p3c", V5 / "p3c_analysis" / "p3c_metrics_all_seeds.csv")):
        d = pd.read_csv(path)
        d = d[d.model == "M1r_pmip4_relativeD"]
        for _, r in d.iterrows():
            rows.append({"stage": stage, "split": r["split"], "model": "Relative-D PINN", "seed": int(r["seed"]), "rmse": r["rmse"]})
    return pd.DataFrame(rows)


def gp_values() -> dict[str, float]:
    summary = pd.read_csv(V5 / "p3b_analysis" / "p3b_metrics_summary.csv")
    summary = summary[summary.model == "B3_gp_rbf"]
    return dict(zip(summary.split, summary.rmse_mean))


def summarise(table: pd.DataFrame, stage: str) -> pd.DataFrame:
    sub = table[table.stage == stage]
    out = sub.groupby(["split", "model"]).rmse.agg(["mean", "std"]).reset_index()
    return out


def confirmation_figure(table: pd.DataFrame) -> None:
    summary = summarise(table, "p3b")
    gp = gp_values()
    order = ["Wind-PINN", "Diffusion-PINN (zero wind)", "Relative-D PINN", "No-PDE MLP"]
    figure, axes = plt.subplots(1, 3, figsize=(5.05, 2.42), sharey=True, constrained_layout=True)
    for axis, split, label in zip(axes, CONFIRM_SPLITS, CONFIRM_LABELS):
        subset = summary[summary.split == split].set_index("model")
        for index, model in enumerate(order):
            row = subset.loc[model]
            axis.bar(index, row["mean"], color=COLORS[model], width=0.68,
                     yerr=row["std"], capsize=2.5)
        axis.plot(len(order), gp[split], marker="D", markersize=4,
                  color=COLORS["GP/RBF"], linestyle="none")
        axis.set_title(f"({chr(97 + CONFIRM_SPLITS.index(split))}) {label}")
        axis.set_xticks(range(len(order) + 1),
                        ["Wind-PINN", "Diffusion-PINN", "Relative-D", "No-PDE MLP", "GP/RBF"],
                        fontsize=7, rotation=90, ha="center", va="top")
        axis.grid(axis="y", alpha=0.25, linewidth=0.5)
    axes[0].set_ylabel("Held-out RMSE (log deposition)")
    save_figure_all_formats(FIGURES / "outer_confirmation_rmse", figure)
    plt.close(figure)


def extrapolation_figure(table: pd.DataFrame) -> None:
    summary = summarise(table, "p3c")
    order = ["Wind-PINN", "Diffusion-PINN (zero wind)", "Relative-D PINN"]
    x = np.arange(len(STRESS_SPLITS))
    width = 0.26
    figure, axis = plt.subplots(figsize=(5.05, 2.45), constrained_layout=True)
    for index, model in enumerate(order):
        subset = summary[summary.model == model].set_index("split").loc[STRESS_SPLITS]
        axis.bar(x + (index - 1) * width, subset["mean"], width=width,
                 yerr=subset["std"], capsize=3, color=COLORS[model], label=model)
    axis.set(xticks=x, xticklabels=STRESS_LABELS, ylabel="Held-out RMSE (log deposition)")
    axis.grid(axis="y", alpha=0.25, linewidth=0.5)
    axis.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.18), fontsize=7)
    save_figure_all_formats(FIGURES / "strict_extrapolation_rmse", figure)
    plt.close(figure)


def main() -> None:
    apply_style()
    table = per_seed_table()
    confirmation_figure(table)
    extrapolation_figure(table)
    print("regenerated outer_confirmation_rmse and strict_extrapolation_rmse")
    print(summarise(table, "p3b").round(3).to_string(index=False))
    print(summarise(table, "p3c").round(3).to_string(index=False))


if __name__ == "__main__":
    main()
