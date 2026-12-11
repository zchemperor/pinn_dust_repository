"""Revision phase 1: shrinkage, two-level uncertainty and overlap diagnostics.

Uses frozen predictions only; no training, tuning or refitting. Writes a new
output directory and refuses to overwrite it. Manuscript files are hashed
before and after to confirm they are untouched.

Outputs (Data/model_results/v5_pmip4_2d/revision_phase1_20261203/):
  shrinkage_diagnostics.csv        P1b  spread, distance from training mean, correlation, MSE decomposition
  shrinkage_correlation_ci.csv     P1b  coordinate-cluster bootstrap intervals for Spearman/Pearson
  gain_decomposition.csv           P1b  Wind-PINN minus No-PDE MSE split into bias^2 and error variance
  two_level_bootstrap.csv          P3c  seed x coordinate-cluster intervals for core contrasts
  test_overlap_matrix.csv          P3d  shared held-out records between tasks
  unstable_run_sensitivity.csv     P10  S contrasts after dropping seeds with unstable runs
  broad_task_full_table.csv        P11  per-seed mean +- SD and ensemble metrics for all six tasks
  manifest.json                    hashes, definitions, protected-file check
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
V5 = ROOT / "Data/model_results/v5_pmip4_2d"
OUTPUT = V5 / "revision_phase1_20261203"
SEEDS = [42, 520, 2002, 2026, 3407]
N_BOOT = 20_000
RNG_SEED = 20261203
SPLITS = [
    "outer_north_america", "outer_east_asia", "outer_tropical_atlantic_africa",
    "stress_leave_south", "stress_leave_tropics", "stress_leave_north_excluding_p2dev",
]
LABEL = {
    "outer_north_america": "North America", "outer_east_asia": "East Asia",
    "outer_tropical_atlantic_africa": "Tropical Atlantic-Africa", "stress_leave_south": "Leave-south",
    "stress_leave_tropics": "Leave-tropics", "stress_leave_north_excluding_p2dev": "Leave-north",
}
NEURAL = {
    "Wind-PINN": ("b1_constd", "B1_pmip4_constd"),
    "Diffusion-PINN": ("b2_diffusion", "B2_diffusion_only_PINN"),
    "Relative-D": ("m1_relative", "M1r_pmip4_relativeD"),
    "No-PDE MLP": ("b2_nopde", "B2_nopde_mlp"),
}
CONTRASTS = [("Wind-PINN", "No-PDE MLP"), ("Wind-PINN", "Diffusion-PINN"), ("Wind-PINN", "Train-mean constant")]
MANUSCRIPT = ROOT / "Earth_Science_Informatics/Manuscript"
PROTECTED = [MANUSCRIPT / "main.tex", MANUSCRIPT / "cas-refs.bib", MANUSCRIPT / "manuscript.pdf"]
STABILITY = V5 / "operator_training_audit_20261115/run_stability.csv"
TAIL_THRESHOLD = 0.10


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prediction_path(split: str, model: str, seed: int) -> Path:
    stage = "p3b" if split.startswith("outer_") else "p3c"
    suffix, folder = NEURAL[model]
    base = V5 / ("b2_diffusion_only/p3_runs" if model == "Diffusion-PINN" else "p3_runs")
    return base / f"{stage}_{split}_{suffix}_seed{seed}" / split / folder / "test_predictions.csv"


def static_paths(split: str) -> dict[str, Path]:
    out = {"PDE-MAP": V5 / "pde_map" / f"{'p3' if split.startswith('outer_') else 'p3c'}_formal_{split}" / "test_predictions.csv"}
    gp = V5 / "p3_runs" / f"{'p3b' if split.startswith('outer_') else 'p3c'}_{split}_b3_gp_seed42" / split / "B3_gp_rbf/test_predictions.csv"
    if gp.exists():
        out["GP/RBF"] = gp
    return out


def rmse(e: np.ndarray, axis=None):
    return np.sqrt(np.mean(e**2, axis=axis))


def describe(y: np.ndarray, p: np.ndarray, mu: float, sigma: float) -> dict[str, float]:
    """Spread, shrinkage and Murphy decomposition MSE = bias^2 + (s_p - r s_o)^2 + (1 - r^2) s_o^2."""
    e = p - y
    s_o, s_p = y.std(ddof=0), p.std(ddof=0)
    constant = s_p < 1e-12
    r = np.nan if constant else np.corrcoef(p, y)[0, 1]
    rho = np.nan if constant else pd.Series(p).rank().corr(pd.Series(y).rank())
    mse = float(np.mean(e**2))
    bias2 = float(e.mean() ** 2)
    if not constant:
        amplitude = float((s_p - r * s_o) ** 2)
        unexplained = float((1 - r**2) * s_o**2)
    else:
        amplitude, unexplained = 0.0, float(s_o**2)
    return {
        "rmse": float(np.sqrt(mse)), "bias": float(e.mean()),
        "pred_sd": float(s_p), "obs_sd": float(s_o), "pred_to_obs_sd_ratio": float(s_p / s_o),
        "mean_abs_pred_minus_train_mean": float(np.mean(np.abs(p - mu))),
        "mean_abs_obs_minus_train_mean": float(np.mean(np.abs(y - mu))),
        "mean_abs_c_pred": float(np.mean(np.abs((p - mu) / sigma))),
        "pearson_r": float(r), "spearman_rho": float(rho),
        "mse": mse, "mse_bias2": bias2, "mse_amplitude": amplitude, "mse_unexplained": unexplained,
        "bias2_share": bias2 / mse,
        "decomposition_check": abs(mse - (bias2 + amplitude + unexplained)),
    }


def rank_rows(a: np.ndarray) -> np.ndarray:
    return a.argsort(axis=1).argsort(axis=1).astype(float)


def corr_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = a - a.mean(axis=1, keepdims=True)
    b = b - b.mean(axis=1, keepdims=True)
    return (a * b).sum(axis=1) / np.sqrt((a**2).sum(axis=1) * (b**2).sum(axis=1))


def cluster_index_draws(groups: list[np.ndarray], rng, n_draws: int) -> list[np.ndarray]:
    picks = rng.integers(0, len(groups), size=(n_draws, len(groups)))
    return [np.concatenate([groups[g] for g in row]) for row in picks]


def main() -> None:
    if OUTPUT.exists() and any(OUTPUT.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty {OUTPUT}")
    protected_before = {p.name: sha256(p) for p in PROTECTED}
    sources: dict[str, str] = {}
    rng = np.random.default_rng(RNG_SEED)

    def read(path: Path) -> pd.DataFrame:
        sources[str(path.relative_to(ROOT)).replace("\\", "/")] = sha256(path)
        return pd.read_csv(path)

    stability = read(STABILITY)
    unstable = stability[stability.loss_change_120k_to_150k_fraction.abs() > TAIL_THRESHOLD]
    unstable_keys = {(r.model, r.split, int(r.seed)) for r in unstable.itertuples() if r.family == "main"}

    diag_rows, ci_rows, gain_rows, boot_rows, sens_rows, table_rows = [], [], [], [], [], []
    test_ids: dict[str, set] = {}

    for split in SPLITS:
        protocol = V5 / "p3_protocol" / split
        train = read(protocol / "train_records.csv")
        test = read(protocol / "test_records.csv").set_index("record_id").sort_index()
        norm = json.loads((protocol / "manifest.json").read_text(encoding="utf-8"))["normalization"]
        mu, sigma = float(norm["mean"]), float(norm["std"])
        np.testing.assert_allclose(mu, train.log_dep.mean(), atol=1e-12, rtol=0)
        np.testing.assert_allclose(sigma, train.log_dep.std(ddof=1), atol=1e-12, rtol=0)
        y = test.log_dep.to_numpy(float)
        n = len(y)
        test_ids[split] = set(test.index)

        coords = list(zip(test.lon.round(10), test.lat.round(10)))
        uniq = {c: i for i, c in enumerate(dict.fromkeys(coords))}
        gid = np.array([uniq[c] for c in coords])
        groups = [np.flatnonzero(gid == g) for g in range(len(uniq))]

        def aligned(path: Path) -> np.ndarray:
            f = read(path).set_index("record_id").sort_index()
            assert f.index.equals(test.index), str(path)
            np.testing.assert_allclose(f.log_dep.to_numpy(float), y, atol=1e-12, rtol=0)
            p = f.prediction_log_dep.to_numpy(float)
            assert np.isfinite(p).all(), str(path)
            return p

        matrices = {m: np.column_stack([aligned(prediction_path(split, m, s)) for s in SEEDS]) for m in NEURAL}
        statics = {m: aligned(p) for m, p in static_paths(split).items()}
        constant = np.full(n, mu)

        # ---- P1b descriptive diagnostics -------------------------------------------------
        predictors = {f"{m} (E)": mat.mean(axis=1) for m, mat in matrices.items()}
        predictors.update(statics)
        predictors["Train-mean constant"] = constant
        for name, p in predictors.items():
            diag_rows.append({"split": split, "task": LABEL[split], "predictor": name, "summary": "E" if "(E)" in name else "deterministic",
                              "n": n, **describe(y, p, mu, sigma)})
        for m, mat in matrices.items():
            per = pd.DataFrame([describe(y, mat[:, j], mu, sigma) for j in range(mat.shape[1])])
            diag_rows.append({"split": split, "task": LABEL[split], "predictor": f"{m} (S)", "summary": "S mean of 5 seeds",
                              "n": n, **per.mean().to_dict()})

        # cluster-bootstrap CIs for correlations of non-constant predictors
        draws = cluster_index_draws(groups, rng, N_BOOT)
        for name, p in predictors.items():
            if name == "Train-mean constant":
                continue
            rho_d, r_d = np.empty(N_BOOT), np.empty(N_BOOT)
            for start in range(0, N_BOOT, 2000):
                chunk = draws[start:start + 2000]
                lengths = {len(ix) for ix in chunk}
                for L in lengths:
                    sel = [k for k, ix in enumerate(chunk) if len(ix) == L]
                    I = np.stack([chunk[k] for k in sel])
                    P, Y = p[I], y[I]
                    r_d[[start + k for k in sel]] = corr_rows(P, Y)
                    rho_d[[start + k for k in sel]] = corr_rows(rank_rows(P), rank_rows(Y))
            for metric, d in [("spearman_rho", rho_d), ("pearson_r", r_d)]:
                d = d[np.isfinite(d)]
                lo, hi = np.quantile(d, [0.025, 0.975])
                ci_rows.append({"split": split, "task": LABEL[split], "predictor": name, "metric": metric,
                                "ci95_low": float(lo), "ci95_high": float(hi), "n_valid_draws": len(d),
                                "resampling": "exact-coordinate clusters, record-equal"})

        # ---- P1b gain decomposition: Wind-PINN vs No-PDE (E) ---------------------------------
        for a, b in [("Wind-PINN", "No-PDE MLP"), ("Wind-PINN", "Diffusion-PINN")]:
            ea, eb = matrices[a].mean(axis=1) - y, matrices[b].mean(axis=1) - y
            gain_rows.append({"split": split, "task": LABEL[split], "A": a, "B": b,
                              "delta_mse": float(np.mean(ea**2) - np.mean(eb**2)),
                              "delta_bias2": float(ea.mean()**2 - eb.mean()**2),
                              "delta_error_variance": float(ea.var() - eb.var()),
                              "share_of_mse_reduction_from_bias2": float((ea.mean()**2 - eb.mean()**2) / (np.mean(ea**2) - np.mean(eb**2)))})

        # ---- P3c two-level bootstrap: seeds and coordinate clusters ---------------------------
        seed_draws = rng.integers(0, len(SEEDS), size=(N_BOOT, len(SEEDS)))
        rec_draws = cluster_index_draws(groups, rng, N_BOOT)
        for a, b in CONTRASTS:
            A = matrices[a]
            B = matrices[b] if b in matrices else np.tile(constant[:, None], (1, len(SEEDS)))
            point = {
                "E": rmse(A.mean(axis=1) - y) - rmse(B.mean(axis=1) - y),
                "S": float(np.mean(rmse(A - y[:, None], axis=0)) - np.mean(rmse(B - y[:, None], axis=0))),
            }
            dE, dS = np.empty(N_BOOT), np.empty(N_BOOT)
            for k in range(N_BOOT):
                s, ix = seed_draws[k], rec_draws[k]
                As, Bs, ys = A[np.ix_(ix, s)], B[np.ix_(ix, s)], y[ix]
                dE[k] = rmse(As.mean(axis=1) - ys) - rmse(Bs.mean(axis=1) - ys)
                dS[k] = np.mean(rmse(As - ys[:, None], axis=0)) - np.mean(rmse(Bs - ys[:, None], axis=0))
            for est, d in [("E", dE), ("S", dS)]:
                lo, hi = np.quantile(d, [0.025, 0.975])
                boot_rows.append({"split": split, "task": LABEL[split], "A": a, "B": b, "summary": est,
                                  "delta_rmse": float(point[est]), "ci95_low": float(lo), "ci95_high": float(hi),
                                  "classification": "A_lower_error" if hi < 0 else "A_higher_error" if lo > 0 else "unresolved",
                                  "resampling": "seeds with replacement (paired across models) x exact-coordinate clusters"})

        # ---- P10 S contrasts excluding seeds with unstable runs in either model ----------------
        for a, b in CONTRASTS[:2]:
            keep = [j for j, s in enumerate(SEEDS) if (a, split, s) not in unstable_keys and (b, split, s) not in unstable_keys]
            full = float(np.mean(rmse(matrices[a] - y[:, None], axis=0)) - np.mean(rmse(matrices[b] - y[:, None], axis=0)))
            kept = float(np.mean(rmse(matrices[a][:, keep] - y[:, None], axis=0)) - np.mean(rmse(matrices[b][:, keep] - y[:, None], axis=0)))
            sens_rows.append({"split": split, "task": LABEL[split], "A": a, "B": b, "n_seeds_kept": len(keep),
                              "dropped_seeds": ";".join(str(SEEDS[j]) for j in range(5) if j not in keep),
                              "S_delta_rmse_all_seeds": full, "S_delta_rmse_kept_seeds": kept,
                              "sign_unchanged": bool(np.sign(full) == np.sign(kept))})

        # ---- P11 full table ---------------------------------------------------------------
        for m, mat in matrices.items():
            per = rmse(mat - y[:, None], axis=0)
            mae = np.mean(np.abs(mat - y[:, None]), axis=0)
            table_rows.append({"split": split, "task": LABEL[split], "model": m,
                               "S_rmse_mean": float(per.mean()), "S_rmse_sd": float(per.std(ddof=1)),
                               "S_mae_mean": float(mae.mean()), "S_mae_sd": float(mae.std(ddof=1)),
                               "E_rmse": float(rmse(mat.mean(axis=1) - y)), "E_mae": float(np.mean(np.abs(mat.mean(axis=1) - y)))})
        for m, p in {**statics, "Train-mean constant": constant}.items():
            table_rows.append({"split": split, "task": LABEL[split], "model": m, "S_rmse_mean": np.nan, "S_rmse_sd": np.nan,
                               "S_mae_mean": np.nan, "S_mae_sd": np.nan,
                               "E_rmse": float(rmse(p - y)), "E_mae": float(np.mean(np.abs(p - y)))})
        print(f"done {split}: n={n}, clusters={len(groups)}", flush=True)

    # ---- P3d overlap matrix ------------------------------------------------------------------
    overlap = pd.DataFrame([[len(test_ids[a] & test_ids[b]) for b in SPLITS] for a in SPLITS],
                           index=[LABEL[s] for s in SPLITS], columns=[LABEL[s] for s in SPLITS])
    union = set().union(*test_ids.values())

    protected_after = {p.name: sha256(p) for p in PROTECTED}
    assert protected_before == protected_after, "Manuscript files changed during analysis"

    OUTPUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(diag_rows).to_csv(OUTPUT / "shrinkage_diagnostics.csv", index=False)
    pd.DataFrame(ci_rows).to_csv(OUTPUT / "shrinkage_correlation_ci.csv", index=False)
    pd.DataFrame(gain_rows).to_csv(OUTPUT / "gain_decomposition.csv", index=False)
    pd.DataFrame(boot_rows).to_csv(OUTPUT / "two_level_bootstrap.csv", index=False)
    overlap.to_csv(OUTPUT / "test_overlap_matrix.csv")
    pd.DataFrame(sens_rows).to_csv(OUTPUT / "unstable_run_sensitivity.csv", index=False)
    pd.DataFrame(table_rows).to_csv(OUTPUT / "broad_task_full_table.csv", index=False)
    manifest = {
        "date": "2026-12-03", "purpose": "Revision phase 1 diagnostics from frozen predictions; no training",
        "revision_plan": "Earth_Science_Informatics_Reader/08_Revision_and_Rereview/01_Revision_Plan/revision_plan_v1_2026-12-03.md (P1b, P3c, P3d, P10, P11)",
        "seeds": SEEDS, "bootstrap_draws": N_BOOT, "rng_seed": RNG_SEED,
        "target": "unstandardized log10 deposition; record-equal weights; duplicates retained",
        "decomposition": "MSE = bias^2 + (s_p - r s_o)^2 + (1 - r^2) s_o^2, population SDs",
        "two_level_bootstrap": "resample 5 seeds with replacement (same seed draw for both models) and exact-coordinate clusters; E averages resampled seed columns; S averages per-seed RMSE",
        "unstable_rule": f"|loss change from 120k to 150k| > {TAIL_THRESHOLD:.0%} (main family only)",
        "unstable_runs_main": sorted(f"{m}|{s}|{d}" for m, s, d in unstable_keys),
        "test_union_records": len(union), "test_rows_total": int(sum(len(v) for v in test_ids.values())),
        "limitations": "Conditional on frozen fits; five seeds give coarse seed resampling; coordinate clusters ignore dependence between distinct coordinates; no archive-type stratification because record identities are unresolved",
        "protected_sha256_before": protected_before, "protected_sha256_after": protected_after,
        "source_sha256": sources, "script_sha256": sha256(Path(__file__)),
    }
    (OUTPUT / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print("OUTPUT:", OUTPUT)


if __name__ == "__main__":
    main()
