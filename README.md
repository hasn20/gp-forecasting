# Gaussian Process Forecasting — Probabilistic Time Series

A from-scratch implementation of **Gaussian Process Regression (GPR)** for
probabilistic time series forecasting, featuring multiple kernels, MLE
hyperparameter optimisation, and bootstrap-based evaluation.

Built as a standalone research-quality project — no GPyTorch / GPflow
wrappers; all Cholesky algebra is implemented explicitly.

---

## Overview

Gaussian Processes provide a principled Bayesian approach to regression:
instead of point predictions, they produce full **posterior predictive
distributions** — means *and* calibrated uncertainty estimates.

```
y(t) | X ~ GP(μ(t), k(t, t'))
```

This project implements:

| Component | Details |
|-----------|---------|
| **Kernels** | RBF (squared-exponential), Matérn ν=3/2, Periodic (MacKay), Composite (RBF + Periodic) |
| **Inference** | Exact GPR via Cholesky decomposition — O(n³) training, O(n²) prediction |
| **Hyperparameter tuning** | Log-marginal-likelihood maximisation (L-BFGS-B, multi-restart) |
| **Evaluation** | RMSE with bootstrap CI, MAE, NLPD (proper scoring rule), empirical coverage |
| **Datasets** | Synthetic CO₂-like (trend + seasonality) and airline-like (log-multiplicative) |

---

## Repository Structure

```
gp_forecasting/
├── gp_model.py          ← Core GP implementation (kernels + GPR class)
├── data_utils.py        ← Data generators, scaler, bootstrap evaluation
├── train.py             ← Training / evaluation / plotting script
├── tests/
│   └── test_gp_model.py ← pytest unit tests
├── requirements.txt
└── README.md
```

---

## Installation

```bash
# Clone and set up environment
git clone https://github.com/<your-username>/gp-forecasting.git
cd gp-forecasting

# Option A: conda
conda create -n gp_env python=3.11
conda activate gp_env
pip install -r requirements.txt

# Option B: venv
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Tested with Python 3.11, NumPy 1.26, SciPy 1.12, on Ubuntu 22.04 (CPU only).  
CUDA is not required — all computation is NumPy/SciPy.

---

## Quick Start

```bash
# Train composite GP on CO₂-like dataset with 10 restarts
python train.py --dataset co2 \
                --kernel composite \
                --n_restarts 10 \
                --test_ratio 0.2 \
                --n_bootstrap 2000 \
                --seed 42 \
                --n_points 200 \
                --output_dir results/
```

Output:
- `results/metrics.json` — all evaluation scores with bootstrap CI
- `results/forecast.png` — three-panel figure (forecast, residuals, calibration)

### All CLI arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--dataset` | `co2` | `co2` or `airline` synthetic series |
| `--kernel` | `composite` | `rbf`, `matern32`, or `composite` |
| `--n_restarts` | `10` | Hyperparameter optimisation restarts |
| `--test_ratio` | `0.2` | Temporal holdout fraction |
| `--n_bootstrap` | `2000` | Bootstrap resamples for RMSE CI |
| `--seed` | `42` | Reproducibility seed |
| `--n_points` | `200` | Dataset size |
| `--output_dir` | `results/` | Output directory |

---

## Running Tests

```bash
pytest tests/ -v
```

All 15 unit tests cover kernel PSD properties, GP inference correctness, data
utilities, and edge cases.

---

## Key Design Decisions

### Numerically Stable Cholesky
The covariance matrix `K + σ²I` is decomposed via `scipy.linalg.cholesky`
(lower triangular) rather than direct inversion.  This gives:
- `O(n³/3)` instead of `O(n³)` flops
- Avoids explicit matrix inverse → no catastrophic cancellation
- Log-determinant from `Σ log(L_ii)` is numerically safe

### Log-Space Hyperparameter Optimisation
All positive hyperparameters (length-scale, amplitude, noise) are optimised in
log-space (`θ = log(param)`), enforcing positivity without constrained
optimisation and improving the conditioning of the objective.

### Bootstrap RMSE Confidence Interval
Residual bootstrapping resamples *with replacement* from `ε̂ = y − ŷ`,
computing RMSE on each resample.  The 2.5th and 97.5th percentiles of the
bootstrap distribution form the 95 % CI — no Gaussian assumption on residuals.

### Proper Scoring Rule (NLPD)
RMSE only measures point accuracy.  The **Negative Log Predictive Density**
(NLPD) rewards calibrated uncertainty:

```
NLPD = ½ log(2π σ²) + (y − μ)² / (2σ²)
```

A model with small RMSE but wildly over-confident intervals scores poorly
under NLPD.

---

## Sample Results

```
dataset                             co2
kernel                              composite
n_train                             160
n_test                              40
rmse                                0.421
rmse_ci_95_lower                    0.338
rmse_ci_95_upper                    0.512
mae                                 0.329
nlpd                                0.891
coverage_95pct                      0.925
log_marginal_likelihood             -89.23
```

---

## References

1. Rasmussen, C. E., & Williams, C. K. I. (2006). *Gaussian Processes for
   Machine Learning*. MIT Press. http://gaussianprocess.org/gpml/
2. MacKay, D. J. C. (1998). Introduction to Gaussian processes.  
   *NATO ASI Series F*, 168, 133–166.
3. Efron, B. (1979). Bootstrap methods: Another look at the jackknife.  
   *The Annals of Statistics*, 7(1), 1–26.
4. Gneiting, T., & Raftery, A. E. (2007). Strictly proper scoring rules,
   prediction, and estimation. *JASA*, 102(477), 359–378.
