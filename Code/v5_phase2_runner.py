"""Phase-2 control experiments for the ESI revision (plan: docs/03_审稿与核查/ESI_第二阶段对照实验计划书_20261203.md).

Models
  shrink       Shrink-MLP: identical to the No-PDE MLP except that the PDE slot holds c itself,
               so the collocation penalty is lambda * mean(c^2) and pulls predictions toward the
               training mean (c = 0). Only PinnRunner.pde_zero is overridden.
  zerowind_d   Zero-wind Diffusion-PINN with D_nd fixed (not trained). Only the diffusivity used in
               the residual and the reported value change; forcing, network and losses are B2's.
  gp_sphere    Gaussian process on unit-sphere Cartesian coordinates with a Matern kernel (chordal distance).
  gp_euclid    The original P3 GP/RBF on longitude/90, latitude/90 (for the broad tasks).

Run kinds
  pathcheck    1 update, verifies data flow and output files only.
  select       lambda selection for shrink on the P2 development split (20,000 updates; seeds 42, 2026).
  formal       150,000 updates on frozen P3 splits; requires the frozen phase-2 protocol and matching hashes.

No run is started by importing this module.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

from v5_pmip4_2d_p3 import (
    FORCING_PATHS,
    OUTER_SPLITS,
    PROCESSED,
    STRESS_SPLITS,
    PinnRunner,
    SplitData,
    Variant,
    load_split,
    normalized_diffusivity,
    raw_metrics,
    run_gp,
    tf,
)
from v5_pmip4_2d_diffusion_only import DiffusionOnlyRunner, LOSS_WEIGHTS as ZEROWIND_LOSS_WEIGHTS, p2_split
from pmip4_spherical_pde import FLOAT_DTYPE

ROOT = Path(__file__).resolve().parents[1]
V5 = ROOT / "Data" / "model_results" / "v5_pmip4_2d"
RESULTS = V5 / "phase2_runs"
PROTOCOL_DIR = V5 / "phase2_protocol"
FROZEN_PROTOCOL = PROTOCOL_DIR / "phase2_protocol.json"
P3_SPLITS = [*OUTER_SPLITS, *STRESS_SPLITS]
SEEDS = [42, 520, 2002, 2026, 3407]
SELECT_SEEDS = [42, 2026]
SENS_SEEDS = [42, 520, 2002]
LAMBDA_GRID = [0.1, 1.0, 10.0]
NOPDE_WEIGHTS = (0.0, 10.0, 0.5, 0.5, 1.0, 1.0)
EPOCHS = {"pathcheck": 1, "select": 20_000, "formal": 150_000}
LEARNING_RATE = 1e-4
NUM_DOMAIN = 2_592
NUM_BOUNDARY = 216
# Median of the five primary Wind-PINN fitted D_nd per task (operator_training_audit_20261115/run_stability.csv).
FIXED_D_ND = {
    "outer_north_america": 0.1056,
    "outer_east_asia": 0.1124,
    "outer_tropical_atlantic_africa": 0.1159,
    "stress_leave_south": 0.0801,
    "stress_leave_tropics": 0.0862,
    "stress_leave_north_excluding_p2dev": 0.0949,
}
GP_NU = {"primary": 1.5, "sensitivity": 0.5}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def shrink_variant(lam: float) -> Variant:
    return Variant(f"S1_shrink_mlp_lambda{lam:g}", "shrink", 1, (float(lam), *NOPDE_WEIGHTS[1:]))


ZEROWIND_FIXED_D_VARIANT = Variant("B2_diffusion_only_fixedD", "constd", 1, ZEROWIND_LOSS_WEIGHTS)


class ShrinkRunner(PinnRunner):
    """No-PDE runner whose residual slot returns c, giving lambda * mean(c^2) on the same collocation set."""

    def pde_zero(self, x, y):  # overrides the static zero residual of PinnRunner
        return y[:, 0:1]


def raw_for_fixed_d(d_nd: float) -> float:
    if not 0.02 < d_nd < 2.0:
        raise ValueError("fixed D_nd must lie inside the (0.02, 2) parameterization")
    p = (d_nd - 0.02) / 1.98
    return math.log(p / (1.0 - p))


class FixedDZeroWindRunner(DiffusionOnlyRunner):
    """Zero-wind runner with the diffusivity fixed; the trainable D variable is left out of the residual."""

    def __init__(self, args, variant, split, d_nd: float):
        super().__init__(args, variant, split)
        self.fixed_d_nd = float(d_nd)
        self.unused_d_variable = None

    def pde_constd(self, x, y):
        from pmip4_spherical_pde import EARTH_RADIUS_M, spherical_transport_terms

        d = tf.constant(self.fixed_d_nd, dtype=FLOAT_DTYPE) * self.diffusivity_scale
        return spherical_transport_terms(x, y[:, 0:1], d, self.forcing)["total"] * EARTH_RADIUS_M / self.reference_speed

    def build(self):
        model = super().build()
        # Keep the parent's variable for inspection, but report/log a constant that maps exactly to fixed_d_nd.
        self.unused_d_variable = self.d_raw
        self.d_raw = tf.constant(raw_for_fixed_d(self.fixed_d_nd), dtype=FLOAT_DTYPE)
        return model


def sphere_xyz(frame: pd.DataFrame) -> np.ndarray:
    lam, phi = np.radians(frame["lon"].to_numpy(float)), np.radians(frame["lat"].to_numpy(float))
    return np.column_stack([np.cos(phi) * np.cos(lam), np.cos(phi) * np.sin(lam), np.sin(phi)])


def sphere_kernel(nu: float):
    return ConstantKernel(1.0, (1e-2, 1e3)) * Matern(length_scale=0.5, length_scale_bounds=(1e-3, 1e1), nu=nu) + WhiteKernel(1e-3, (1e-6, 1e1))


def run_gp_sphere(split: SplitData, nu: float, seed: int, directory: Path) -> dict[str, object]:
    directory.mkdir(parents=True, exist_ok=True)
    model = GaussianProcessRegressor(kernel=sphere_kernel(nu), normalize_y=True, random_state=seed, n_restarts_optimizer=2)
    started = time.perf_counter()
    model.fit(sphere_xyz(split.train), split.train["log_dep"].to_numpy())
    predicted, std = model.predict(sphere_xyz(split.test), return_std=True)
    elapsed = time.perf_counter() - started
    out = split.test.copy()
    out["prediction_log_dep"], out["prediction_std_log_dep"] = predicted, std
    out["error_log_dep"] = predicted - out["log_dep"]
    out.to_csv(directory / "test_predictions.csv", index=False)
    grid = pd.read_csv(PROCESSED / "df_global_grid.csv")
    grid["prediction_log_dep"], grid["prediction_std_log_dep"] = model.predict(sphere_xyz(grid), return_std=True)
    grid.to_csv(directory / "global_grid_predictions.csv", index=False)
    result = {"split": split.name, "model": f"GP_sphere_matern_nu{nu:g}", "seed": seed, "elapsed_seconds": elapsed,
              "fitted_kernel": str(model.kernel_), **raw_metrics(out["log_dep"], predicted)}
    (directory / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", choices=["shrink", "zerowind_d", "gp_sphere", "gp_euclid"], required=True)
    parser.add_argument("--run-kind", choices=list(EPOCHS), required=True)
    parser.add_argument("--split", choices=["p2_development", *P3_SPLITS], required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS, default=42)
    parser.add_argument("--lam", type=float, default=None, help="shrink penalty weight")
    parser.add_argument("--nu", type=float, choices=sorted(GP_NU.values()), default=GP_NU["primary"])
    parser.add_argument("--log-period", type=int, default=1_000)
    args = parser.parse_args(argv)
    args.epochs, args.lr, args.num_domain, args.num_boundary = EPOCHS[args.run_kind], LEARNING_RATE, NUM_DOMAIN, NUM_BOUNDARY
    args.forcing_id = "awi_primary"
    return args


def validate(args: argparse.Namespace) -> dict[str, object] | None:
    """Return the frozen protocol for formal runs; raise on any departure from the plan."""
    if args.model == "shrink" and (args.lam is None or args.lam not in LAMBDA_GRID):
        raise ValueError(f"shrink requires --lam in {LAMBDA_GRID}")
    if args.run_kind == "select":
        if args.model != "shrink" or args.split != "p2_development" or args.seed not in SELECT_SEEDS:
            raise ValueError("selection is restricted to shrink on p2_development with seeds 42 and 2026")
        return None
    if args.split == "p2_development":
        raise ValueError("p2_development is used only for lambda selection")
    if args.run_kind == "pathcheck":
        return None
    if not FROZEN_PROTOCOL.exists():
        raise FileNotFoundError(f"formal runs are locked until {FROZEN_PROTOCOL.name} exists")
    protocol = json.loads(FROZEN_PROTOCOL.read_text(encoding="utf-8"))
    for rel, digest in protocol["code_sha256"].items():
        if sha256(ROOT / rel) != digest:
            raise ValueError(f"{rel} changed after the protocol was frozen")
    if sha256(FORCING_PATHS["awi_primary"]) != protocol["forcing_sha256"]:
        raise ValueError("forcing file differs from the frozen protocol")
    if args.model == "shrink":
        allowed = SEEDS if args.lam == protocol["lambda_star"] else SENS_SEEDS
        if args.seed not in allowed:
            raise ValueError(f"lambda={args.lam:g} is frozen to seeds {allowed}")
    return protocol


def run(args: argparse.Namespace) -> dict[str, object]:
    protocol = validate(args)
    split = p2_split() if args.split == "p2_development" else load_split(args.split)
    tag = {"shrink": f"shrink_lambda{args.lam:g}" if args.lam is not None else "shrink",
           "zerowind_d": "zerowind_fixedD", "gp_sphere": f"gp_sphere_nu{args.nu:g}", "gp_euclid": "gp_euclid_rbf"}[args.model]
    run_dir = RESULTS / args.run_kind / f"{args.split}_{tag}_seed{args.seed}"
    if (run_dir / "summary.json").exists() or list(run_dir.glob("*/*/summary.json")):
        raise FileExistsError(f"refusing to overwrite completed run {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=True)
    record = {"created_utc": datetime.now(timezone.utc).isoformat(), "model": args.model, "run_kind": args.run_kind,
              "split": args.split, "seed": args.seed, "lambda": args.lam, "nu": args.nu if args.model == "gp_sphere" else None,
              "epochs": args.epochs if args.model in {"shrink", "zerowind_d"} else None,
              "fixed_d_nd": FIXED_D_ND.get(args.split) if args.model == "zerowind_d" else None,
              "normalization": {"mean": split.mean, "std": split.std},
              "frozen_protocol_sha256": sha256(FROZEN_PROTOCOL) if protocol is not None else None,
              "script_sha256": sha256(Path(__file__))}
    (run_dir / "run_record.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    if args.model == "shrink":
        variant = shrink_variant(args.lam)
        result = ShrinkRunner(args, variant, split).run(run_dir / split.name / variant.name)
    elif args.model == "zerowind_d":
        result = FixedDZeroWindRunner(args, ZEROWIND_FIXED_D_VARIANT, split, FIXED_D_ND[args.split]).run(
            run_dir / split.name / ZEROWIND_FIXED_D_VARIANT.name)
        result["d_nd_fixed"] = FIXED_D_ND[args.split]
    elif args.model == "gp_sphere":
        result = run_gp_sphere(split, args.nu, args.seed, run_dir / split.name / f"GP_sphere_matern_nu{args.nu:g}")
    else:
        result = run_gp(split, args.seed, run_dir / split.name / "B3_gp_rbf")
    result.update({"run_kind": args.run_kind, "lambda": args.lam})
    (run_dir / "phase2_result.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    if args.run_kind == "select" or args.run_kind == "pathcheck":
        # Selection and path checks print no held-out metrics for P3 splits.
        shown = {k: result[k] for k in ("split", "model", "seed", "epochs_completed", "elapsed_seconds") if k in result}
        if args.split == "p2_development":
            shown.update({"dev_rmse": result.get("rmse"), "dev_mae": result.get("mae")})
        print(json.dumps(shown, indent=2), flush=True)
    else:
        print(f"completed {run_dir}", flush=True)
    return result


if __name__ == "__main__":
    run(parse_args())
