"""
train.py — GP Forecasting Training & Evaluation Script
=======================================================
Trains a Gaussian Process regressor on a synthetic time series, evaluates it
with bootstrap confidence intervals, and saves figures + metrics.

Usage example (see README for full details):
    python train.py --dataset co2 --kernel composite --n_restarts 10 \\
                    --test_ratio 0.2 --n_bootstrap 2000 --seed 42 \\
                    --output_dir results/

Author: Muhammad Hassaan
"""

import argparse
import json
import os
import time

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np

from gp_model import GaussianProcessRegressor
from data_utils import (
    make_co2_like,
    make_airline_like,
    StandardScaler1D,
    temporal_split,
    bootstrap_rmse_ci,
    negative_log_predictive_density,
    coverage_probability,
)


# ---------------------------------------------------------------------------
# Argument parser
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(
        description="GP Time Series Forecasting — M2 AI Paris-Saclay project",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--dataset",     type=str,   default="co2",
                   choices=["co2", "airline"],
                   help="Synthetic dataset to use.")
    p.add_argument("--kernel",      type=str,   default="composite",
                   choices=["rbf", "matern32", "composite"],
                   help="GP kernel.  'composite' = RBF + Periodic.")
    p.add_argument("--n_restarts",  type=int,   default=10,
                   help="Random restarts for hyperparameter optimisation.")
    p.add_argument("--test_ratio",  type=float, default=0.2,
                   help="Fraction of data held out as test set (temporal split).")
    p.add_argument("--n_bootstrap", type=int,   default=2000,
                   help="Bootstrap resamples for RMSE confidence interval.")
    p.add_argument("--seed",        type=int,   default=42,
                   help="Global random seed for reproducibility.")
    p.add_argument("--output_dir",  type=str,   default="results",
                   help="Directory for figures and metrics JSON.")
    p.add_argument("--n_points",    type=int,   default=200,
                   help="Number of data points to generate.")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Main training loop
# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)

    # ------------------------------------------------------------------ #
    # 1. Load dataset
    # ------------------------------------------------------------------ #
    print(f"[1/5] Generating dataset: '{args.dataset}' ({args.n_points} points)")
    if args.dataset == "co2":
        t, y = make_co2_like(n_points=args.n_points, seed=args.seed)
        dataset_label = "Synthetic CO₂-like Series (trend + seasonality)"
    else:
        t, y = make_airline_like(n_points=args.n_points, seed=args.seed)
        dataset_label = "Synthetic Airline-like Series (log-multiplicative)"

    # ------------------------------------------------------------------ #
    # 2. Split + normalise
    # ------------------------------------------------------------------ #
    print(f"[2/5] Temporal split (test_ratio={args.test_ratio})")
    t_train, y_train, t_test, y_test = temporal_split(t, y, test_ratio=args.test_ratio)

    # Normalise targets; fit scaler on training data only → no leakage
    scaler = StandardScaler1D()
    y_train_scaled = scaler.fit_transform(y_train)
    y_test_scaled  = (y_test - scaler.mean_) / scaler.std_

    # ------------------------------------------------------------------ #
    # 3. Train GP
    # ------------------------------------------------------------------ #
    print(f"[3/5] Training GP (kernel={args.kernel}, n_restarts={args.n_restarts})")
    t0 = time.perf_counter()
    gp = GaussianProcessRegressor(kernel=args.kernel, n_restarts=args.n_restarts)
    gp.fit(t_train, y_train_scaled)
    elapsed = time.perf_counter() - t0
    print(f"      Training complete in {elapsed:.2f}s")
    print(f"      Log marginal likelihood: {gp.log_marginal_likelihood_:.4f}")

    # ------------------------------------------------------------------ #
    # 4. Predict + invert normalisation
    # ------------------------------------------------------------------ #
    print("[4/5] Generating predictions")
    # Dense grid for smooth visualisation
    t_grid = np.linspace(t.min(), t.max() + (t.max() - t.min()) * 0.1, 500)
    mu_grid_s, std_grid_s = gp.predict(t_grid)
    mu_grid  = scaler.inverse_transform(mu_grid_s)
    std_grid = scaler.inverse_transform_std(std_grid_s)

    # Test-set predictions for metrics
    mu_test_s, std_test_s = gp.predict(t_test)
    mu_test  = scaler.inverse_transform(mu_test_s)
    std_test = scaler.inverse_transform_std(std_test_s)

    # ------------------------------------------------------------------ #
    # 5. Evaluate
    # ------------------------------------------------------------------ #
    print(f"[5/5] Evaluating on test set with bootstrap CI (n={args.n_bootstrap})")

    rmse, ci_lo, ci_hi = bootstrap_rmse_ci(
        y_test, mu_test, n_bootstrap=args.n_bootstrap, seed=args.seed
    )
    mae  = float(np.mean(np.abs(y_test - mu_test)))
    nlpd = negative_log_predictive_density(y_test, mu_test, std_test)
    cov  = coverage_probability(y_test, mu_test, std_test, z=1.96)

    metrics = {
        "dataset":    args.dataset,
        "kernel":     args.kernel,
        "n_train":    int(len(t_train)),
        "n_test":     int(len(t_test)),
        "rmse":       round(rmse, 6),
        "rmse_ci_95_lower": round(ci_lo, 6),
        "rmse_ci_95_upper": round(ci_hi, 6),
        "mae":        round(mae, 6),
        "nlpd":       round(nlpd, 6),
        "coverage_95pct": round(cov, 4),
        "log_marginal_likelihood": round(gp.log_marginal_likelihood_, 4),
        "training_time_s": round(elapsed, 3),
    }

    # Save JSON
    metrics_path = os.path.join(args.output_dir, "metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)

    print("\n" + "=" * 60)
    print("  RESULTS")
    print("=" * 60)
    for k, v in metrics.items():
        print(f"  {k:<35} {v}")
    print(f"\n  Metrics saved → {metrics_path}")

    # ------------------------------------------------------------------ #
    # Plotting
    # ------------------------------------------------------------------ #
    fig = plt.figure(figsize=(14, 9))
    gs  = gridspec.GridSpec(2, 2, figure=fig, hspace=0.45, wspace=0.35)

    # -- Panel A: Full forecast -------------------------------------------
    ax_main = fig.add_subplot(gs[0, :])
    ax_main.fill_between(t_grid,
                         mu_grid - 2 * std_grid,
                         mu_grid + 2 * std_grid,
                         alpha=0.20, color="#2563EB", label="95 % predictive interval")
    ax_main.fill_between(t_grid,
                         mu_grid - std_grid,
                         mu_grid + std_grid,
                         alpha=0.35, color="#2563EB", label="68 % predictive interval")
    ax_main.plot(t_grid, mu_grid, color="#1E40AF", lw=1.8, label="GP posterior mean")
    ax_main.scatter(t_train, y_train, s=12, color="#6B7280", alpha=0.6, label="Training data")
    ax_main.scatter(t_test,  y_test,  s=18, color="#EF4444", zorder=5, label="Test data")
    ax_main.axvline(t_train[-1], color="#374151", ls="--", lw=1, alpha=0.6)
    ax_main.set_title(f"Gaussian Process Forecast — {dataset_label}", fontsize=12, fontweight="bold")
    ax_main.set_xlabel("Time (years)")
    ax_main.set_ylabel("Observation")
    ax_main.legend(fontsize=8, loc="upper left")

    # -- Panel B: Test residuals ------------------------------------------
    ax_res = fig.add_subplot(gs[1, 0])
    residuals = y_test - mu_test
    ax_res.bar(range(len(residuals)), residuals, color="#2563EB", alpha=0.6)
    ax_res.axhline(0, color="black", lw=0.8)
    ax_res.set_title(f"Test Residuals\nRMSE={rmse:.3f} [{ci_lo:.3f}, {ci_hi:.3f}]", fontsize=10)
    ax_res.set_xlabel("Test index")
    ax_res.set_ylabel("Residual")

    # -- Panel C: Calibration (predictive std vs |residual|) --------------
    ax_cal = fig.add_subplot(gs[1, 1])
    ax_cal.scatter(std_test, np.abs(residuals), s=15, color="#7C3AED", alpha=0.7)
    max_val = max(std_test.max(), np.abs(residuals).max())
    ax_cal.plot([0, max_val], [0, max_val], "r--", lw=1, label="Perfect calibration")
    ax_cal.set_title(f"Calibration: σ vs |ε|\nCoverage={cov:.1%}  NLPD={nlpd:.3f}", fontsize=10)
    ax_cal.set_xlabel("Predictive std σ")
    ax_cal.set_ylabel("|Residual|")
    ax_cal.legend(fontsize=8)

    fig.suptitle(
        f"GP Forecasting | kernel={args.kernel} | seed={args.seed}",
        fontsize=13, fontweight="bold", y=1.01
    )

    fig_path = os.path.join(args.output_dir, "forecast.png")
    fig.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Figure saved    → {fig_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
