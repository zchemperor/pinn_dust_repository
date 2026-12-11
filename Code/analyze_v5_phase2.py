"""Frozen analysis for the phase-2 control experiments (decision rules from the phase-2 plan).

Usage
  E:/python3.9.13/python.exe -B Code/analyze_v5_phase2.py            # formal: requires phase2_protocol.json and all runs
  E:/python3.9.13/python.exe -B Code/analyze_v5_phase2.py --dry-run  # pipeline test with existing predictions as stand-ins

Dry run: Shrink-MLP := No-PDE, fixed-D zero wind := original zero wind, spherical GP := PDE-MAP.
Its numbers are NOT results and are written to a separate, clearly labelled directory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_v5_revision_phase1 import (
    LABEL, SEEDS, SPLITS, cluster_index_draws, corr_rows, describe, prediction_path, rank_rows, rmse, static_paths,
)

ROOT = Path(__file__).resolve().parents[1]
V5 = ROOT / "Data/model_results/v5_pmip4_2d"
RUNS = V5 / "phase2_runs" / "formal"
PROTOCOL = V5 / "phase2_protocol" / "phase2_protocol.json"
N_BOOT = 20_000
RNG_SEED = 20261204
FOCUS = ["outer_north_america", "outer_east_asia", "outer_tropical_atlantic_africa", "stress_leave_north_excluding_p2dev"]
SENS_SEEDS = [42, 520, 2002]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def classify(lo: float, hi: float) -> str:
    return "A_lower_error" if hi < 0 else "A_higher_error" if lo > 0 else "unresolved"


def two_level(y, A, B, groups, rng):
    """A, B: (records, seeds) with seeds paired column-wise. Returns E and S point estimates and draws."""
    k = A.shape[1]
    point = {"E": rmse(A.mean(1) - y) - rmse(B.mean(1) - y),
             "S": float(np.mean(rmse(A - y[:, None], axis=0)) - np.mean(rmse(B - y[:, None], axis=0)))}
    sd = rng.integers(0, k, size=(N_BOOT, k))
    rd = cluster_index_draws(groups, rng, N_BOOT)
    dE, dS = np.empty(N_BOOT), np.empty(N_BOOT)
    for i in range(N_BOOT):
        As, Bs, ys = A[np.ix_(rd[i], sd[i])], B[np.ix_(rd[i], sd[i])], y[rd[i]]
        dE[i] = rmse(As.mean(1) - ys) - rmse(Bs.mean(1) - ys)
        dS[i] = np.mean(rmse(As - ys[:, None], axis=0)) - np.mean(rmse(Bs - ys[:, None], axis=0))
    return point, {"E": dE, "S": dS}


def spearman_difference(y, a, b, groups, rng):
    """Paired cluster bootstrap of Spearman(a, y) - Spearman(b, y)."""
    draws = cluster_index_draws(groups, rng, N_BOOT)
    out = np.empty(N_BOOT)
    by_len: dict[int, list[int]] = {}
    for i, ix in enumerate(draws):
        by_len.setdefault(len(ix), []).append(i)
    for _, idx in by_len.items():
        I = np.stack([draws[i] for i in idx])
        ry = rank_rows(y[I])
        out[idx] = corr_rows(rank_rows(a[I]), ry) - corr_rows(rank_rows(b[I]), ry)
    point = pd.Series(a).rank().corr(pd.Series(y).rank()) - pd.Series(b).rank().corr(pd.Series(y).rank())
    out = out[np.isfinite(out)]
    return float(point), float(np.quantile(out, 0.025)), float(np.quantile(out, 0.975))


def load_matrix(paths: list[Path], test: pd.DataFrame) -> np.ndarray:
    cols = []
    for p in paths:
        f = pd.read_csv(p)
        if "record_id" in f:
            f = f.set_index("record_id").sort_index()
            assert f.index.equals(test.index), p
        np.testing.assert_allclose(f.log_dep.to_numpy(float), test.log_dep.to_numpy(float), atol=1e-12)
        cols.append(f.prediction_log_dep.to_numpy(float))
    return np.column_stack(cols)


def phase2_paths(split: str, lam_star: float, dry: bool):
    if dry:
        return {
            "shrink": [prediction_path(split, "No-PDE MLP", s) for s in SEEDS],
            "shrink_sens": {},
            "fixed_d": [prediction_path(split, "Diffusion-PINN", s) for s in SEEDS],
            "gp_sphere": static_paths(split)["PDE-MAP"],
            "gp_sphere_sens": None,
            "gp_euclid": None,
        }
    lam_tag = f"{lam_star:g}"
    sens = {lam: [RUNS / f"{split}_shrink_lambda{lam:g}_seed{s}" / split / f"S1_shrink_mlp_lambda{lam:g}" / "test_predictions.csv" for s in SENS_SEEDS]
            for lam in (0.1, 1.0, 10.0) if lam != lam_star}
    return {
        "shrink": [RUNS / f"{split}_shrink_lambda{lam_tag}_seed{s}" / split / f"S1_shrink_mlp_lambda{lam_tag}" / "test_predictions.csv" for s in SEEDS],
        "shrink_sens": sens,
        "fixed_d": [RUNS / f"{split}_zerowind_fixedD_seed{s}" / split / "B2_diffusion_only_fixedD" / "test_predictions.csv" for s in SEEDS],
        "gp_sphere": RUNS / f"{split}_gp_sphere_nu1.5_seed42" / split / "GP_sphere_matern_nu1.5" / "test_predictions.csv",
        "gp_sphere_sens": RUNS / f"{split}_gp_sphere_nu0.5_seed42" / split / "GP_sphere_matern_nu0.5" / "test_predictions.csv",
        "gp_euclid": None if split.startswith("outer_") else RUNS / f"{split}_gp_euclid_rbf_seed42" / split / "B3_gp_rbf" / "test_predictions.csv",
    }


def decide_s(rows: pd.DataFrame) -> dict[str, object]:
    c = rows[(rows.contrast == "Wind - Shrink") & rows.split.isin(FOCUS)]
    per = c.pivot(index="split", columns="summary", values="classification")
    wind_better = int(((per.E == "A_lower_error") & (per.S == "A_lower_error")).sum())
    not_wind_better = int(((per.E != "A_lower_error") & (per.S != "A_lower_error")).sum())
    verdict = "S1" if not_wind_better >= 3 else "S2" if wind_better >= 3 else "S3"
    return {"verdict": verdict, "focus_tasks_wind_better_both": wind_better,
            "focus_tasks_wind_not_better_both": not_wind_better, "per_task": per.to_dict(orient="index")}


def decide_d(rows: pd.DataFrame) -> dict[str, object]:
    c = rows[rows.contrast == "Wind - ZeroWindFixedD"]
    per = c.pivot(index="split", columns="summary", values="classification")
    wind_better = int(((per.E == "A_lower_error") & (per.S == "A_lower_error")).sum())
    zero_better_any = int(((per.E == "A_higher_error") | (per.S == "A_higher_error")).sum())
    if wind_better >= 4 and zero_better_any == 0:
        verdict = "D2"
    elif wind_better <= 2 or (wind_better >= 1 and zero_better_any >= 1):
        verdict = "D1"
    else:
        verdict = "D3"
    return {"verdict": verdict, "tasks_wind_better_both": wind_better, "tasks_zero_better_either": zero_better_any,
            "per_task": per.to_dict(orient="index")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if args.dry_run:
        out_dir, lam_star, protocol_hash = V5 / "phase2_analysis_DRYRUN_not_results", 1.0, None
    else:
        protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
        for rel, digest in protocol["code_sha256"].items():
            assert sha256(ROOT / rel) == digest, f"{rel} changed after freezing"
        out_dir, lam_star, protocol_hash = V5 / "phase2_analysis", float(protocol["lambda_star"]), sha256(PROTOCOL)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"refusing to overwrite {out_dir}")
    rng = np.random.default_rng(RNG_SEED)
    contrast_rows, diag_rows, rho_rows, metric_rows = [], [], [], []

    for split in SPLITS:
        protocol_dir = V5 / "p3_protocol" / split
        test = pd.read_csv(protocol_dir / "test_records.csv").set_index("record_id").sort_index()
        norm = json.loads((protocol_dir / "manifest.json").read_text(encoding="utf-8"))["normalization"]
        mu, sigma = float(norm["mean"]), float(norm["std"])
        y = test.log_dep.to_numpy(float)
        coords = list(zip(test.lon.round(10), test.lat.round(10)))
        uniq = {c: i for i, c in enumerate(dict.fromkeys(coords))}
        gid = np.array([uniq[c] for c in coords])
        groups = [np.flatnonzero(gid == g) for g in range(len(uniq))]

        existing = {m: load_matrix([prediction_path(split, m, s) for s in SEEDS], test)
                    for m in ["Wind-PINN", "Diffusion-PINN", "No-PDE MLP"]}
        paths = phase2_paths(split, lam_star, args.dry_run)
        new = {"Shrink": load_matrix(paths["shrink"], test), "ZeroWindFixedD": load_matrix(paths["fixed_d"], test)}
        gp = {"GP-sphere (nu=1.5)": load_matrix([paths["gp_sphere"]], test)[:, 0]}
        if paths["gp_sphere_sens"] is not None:
            gp["GP-sphere (nu=0.5)"] = load_matrix([paths["gp_sphere_sens"]], test)[:, 0]
        if paths["gp_euclid"] is not None:
            gp["GP/RBF (Euclidean)"] = load_matrix([paths["gp_euclid"]], test)[:, 0]
        const = np.tile(np.full(len(y), mu)[:, None], (1, len(SEEDS)))

        for name, mat in {**new, "Wind-PINN": existing["Wind-PINN"]}.items():
            diag_rows.append({"split": split, "task": LABEL[split], "predictor": f"{name} (E)", **describe(y, mat.mean(1), mu, sigma)})
            per = rmse(mat - y[:, None], axis=0)
            metric_rows.append({"split": split, "model": name, "E_rmse": rmse(mat.mean(1) - y), "S_rmse_mean": per.mean(), "S_rmse_sd": per.std(ddof=1)})
        for name, p in gp.items():
            diag_rows.append({"split": split, "task": LABEL[split], "predictor": name, **describe(y, p, mu, sigma)})
            metric_rows.append({"split": split, "model": name, "E_rmse": rmse(p - y), "S_rmse_mean": np.nan, "S_rmse_sd": np.nan})

        contrasts = {
            "Wind - Shrink": (existing["Wind-PINN"], new["Shrink"]),
            "Shrink - No-PDE": (new["Shrink"], existing["No-PDE MLP"]),
            "Shrink - Train mean": (new["Shrink"], const),
            "Wind - ZeroWindFixedD": (existing["Wind-PINN"], new["ZeroWindFixedD"]),
            "ZeroWindFixedD - ZeroWind": (new["ZeroWindFixedD"], existing["Diffusion-PINN"]),
        }
        for lam, sens_paths in paths["shrink_sens"].items():
            idx = [SEEDS.index(s) for s in SENS_SEEDS]
            contrasts[f"Wind - Shrink(lambda={lam:g}, 3 seeds)"] = (existing["Wind-PINN"][:, idx], load_matrix(sens_paths, test))
        for name, (A, B) in contrasts.items():
            point, draws = two_level(y, A, B, groups, rng)
            for est in ("E", "S"):
                lo, hi = np.quantile(draws[est], [0.025, 0.975])
                contrast_rows.append({"split": split, "task": LABEL[split], "contrast": name, "summary": est,
                                      "delta_rmse": float(point[est]), "ci95_low": float(lo), "ci95_high": float(hi),
                                      "classification": classify(lo, hi)})
        d, lo, hi = spearman_difference(y, existing["Wind-PINN"].mean(1), new["Shrink"].mean(1), groups, rng)
        rho_rows.append({"split": split, "task": LABEL[split], "contrast": "Spearman(Wind E) - Spearman(Shrink E)",
                         "difference": d, "ci95_low": lo, "ci95_high": hi, "wind_higher_resolved": bool(lo > 0)})
        print(f"done {split}", flush=True)

    contrasts_df = pd.DataFrame(contrast_rows)
    rho_df = pd.DataFrame(rho_rows)
    decisions = {"S": decide_s(contrasts_df), "D": decide_d(contrasts_df),
                 "structure_supplement": {"focus_tasks_wind_rho_higher_resolved": int(rho_df[rho_df.split.isin(FOCUS)].wind_higher_resolved.sum())}}
    if decisions["S"]["verdict"] == "S1" and decisions["structure_supplement"]["focus_tasks_wind_rho_higher_resolved"] >= 3:
        decisions["S"]["wording"] = "wind penalty adds weak ranking information but no error reduction beyond shrinkage"
    out_dir.mkdir(parents=True, exist_ok=True)
    contrasts_df.to_csv(out_dir / "two_level_contrasts.csv", index=False)
    rho_df.to_csv(out_dir / "rank_correlation_difference.csv", index=False)
    pd.DataFrame(diag_rows).to_csv(out_dir / "level_structure_diagnostics.csv", index=False)
    pd.DataFrame(metric_rows).to_csv(out_dir / "metrics.csv", index=False)
    manifest = {"dry_run": args.dry_run, "lambda_star": lam_star, "protocol_sha256": protocol_hash,
                "bootstrap_draws": N_BOOT, "rng_seed": RNG_SEED, "focus_tasks": FOCUS, "decisions": decisions,
                "script_sha256": sha256(Path(__file__))}
    if args.dry_run:
        manifest["WARNING"] = "Dry run with stand-in predictions (No-PDE as Shrink, zero wind as fixed-D, PDE-MAP as GP). Not results."
    (out_dir / "decisions.json").write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    print(json.dumps({"out": str(out_dir), "S": decisions["S"]["verdict"], "D": decisions["D"]["verdict"], "dry_run": args.dry_run}, indent=2))


if __name__ == "__main__":
    main()
