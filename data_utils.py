"""
data_utils.py — Time Series Preprocessing Pipeline
====================================================
Handles loading, splitting, normalisation, and bootstrap evaluation
for GP forecasting experiments.

All preprocessing steps are invertible so we can map predictions back
to the original scale for interpretable evaluation.

Author: Muhammad Hassaan
"""

import numpy as np
import pandas as pd
from scipy import stats
from typing import Tuple


# ---------------------------------------------------------------------------
# Synthetic dataset generators
# ---------------------------------------------------------------------------

def make_co2_like(n_points: int = 200, seed: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generates a synthetic CO₂-like time series (trend + seasonality + noise)
    that mimics the Mauna Loa CO₂ record used in the GP literature
    (Rasmussen & Williams, 2006, Chapter 5).

    Signal:  y(t) = 0.8t  +  6·sin(2π t)  +  ε,   ε ~ N(0, 0.4²)

    Returns
    -------
    t : (n,) array, normalised time [0, n_points/12] (years)
    y : (n,) array, observed values
    """
    rng = np.random.default_rng(seed)
    t = np.linspace(0, n_points / 12, n_points)
    trend = 0.8 * t
    seasonality = 6.0 * np.sin(2.0 * np.pi * t)
    noise = rng.normal(0.0, 0.4, size=n_points)
    y = trend + seasonality + noise
    return t, y


def make_airline_like(n_points: int = 144, seed: int = 7) -> Tuple[np.ndarray, np.ndarray]:
    """
    Log-scale airline-passenger-like series (multiplicative seasonality).
    Transformed to additive form via log so GP assumptions hold.
    """
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 12, n_points)
    trend = np.log(1 + t)
    seasonality = 0.3 * np.sin(2.0 * np.pi * t / 1.0)
    noise = rng.normal(0.0, 0.05, size=n_points)
    y = trend + seasonality + noise
    return t, y


# ---------------------------------------------------------------------------
# Normalisation
# ---------------------------------------------------------------------------

class StandardScaler1D:
    """
    Zero-mean, unit-variance scaler for 1-D arrays.
    Keeps transform parameters so we can invert predictions.
    """

    def __init__(self):
        self.mean_: float | None = None
        self.std_: float | None = None

    def fit_transform(self, y: np.ndarray) -> np.ndarray:
        self.mean_ = float(np.mean(y))
        self.std_ = float(np.std(y)) or 1.0   # guard against constant series
        return (y - self.mean_) / self.std_

    def inverse_transform(self, y_scaled: np.ndarray) -> np.ndarray:
        return y_scaled * self.std_ + self.mean_

    def inverse_transform_std(self, std_scaled: np.ndarray) -> np.ndarray:
        """Invert standard deviation (only scale, no shift)."""
        return std_scaled * self.std_


# ---------------------------------------------------------------------------
# Train / test split  (temporal — no shuffle to respect causality)
# ---------------------------------------------------------------------------

def temporal_split(t: np.ndarray, y: np.ndarray,
                   test_ratio: float = 0.2
                   ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Chronological train / test split.  Never shuffles to avoid look-ahead bias.

    Returns
    -------
    t_train, y_train, t_test, y_test
    """
    n = len(t)
    split = int(n * (1.0 - test_ratio))
    return t[:split], y[:split], t[split:], y[split:]


# ---------------------------------------------------------------------------
# Bootstrap confidence intervals for evaluation metrics
# ---------------------------------------------------------------------------

def bootstrap_rmse_ci(y_true: np.ndarray, y_pred: np.ndarray,
                      n_bootstrap: int = 2000,
                      confidence: float = 0.95,
                      seed: int = 42) -> Tuple[float, float, float]:
    """
    Compute RMSE with a percentile bootstrap confidence interval.

    The bootstrap resamples *residuals* with replacement and computes RMSE
    on each resample, giving the sampling distribution of the statistic
    without distributional assumptions — valid even when residuals are
    non-Gaussian.

    Parameters
    ----------
    y_true       : ground truth values
    y_pred       : model predictions
    n_bootstrap  : number of bootstrap resamples (≥1000 recommended)
    confidence   : nominal coverage (0.95 → 95 % CI)
    seed         : reproducibility

    Returns
    -------
    rmse_obs : float  — observed RMSE on original sample
    ci_lower : float  — (1−α/2) lower bound
    ci_upper : float  — (1−α/2) upper bound
    """
    residuals = y_true - y_pred
    rng = np.random.default_rng(seed)

    rmse_obs = float(np.sqrt(np.mean(residuals ** 2)))

    # Bootstrap resampling
    boot_rmses = np.empty(n_bootstrap)
    n = len(residuals)
    for i in range(n_bootstrap):
        indices = rng.integers(0, n, size=n)
        boot_rmses[i] = np.sqrt(np.mean(residuals[indices] ** 2))

    alpha = 1.0 - confidence
    ci_lower = float(np.percentile(boot_rmses, 100 * alpha / 2))
    ci_upper = float(np.percentile(boot_rmses, 100 * (1.0 - alpha / 2)))

    return rmse_obs, ci_lower, ci_upper


def negative_log_predictive_density(y_true: np.ndarray,
                                    mu: np.ndarray,
                                    sigma: np.ndarray) -> float:
    """
    Mean negative log predictive density (NLPD) — a proper scoring rule that
    rewards calibrated uncertainty, not just point accuracy.

        NLPD = ½ log(2π σ²) + (y − μ)² / (2σ²)
    """
    sigma = np.clip(sigma, 1e-8, None)
    nlpd = 0.5 * np.log(2 * np.pi * sigma ** 2) + (y_true - mu) ** 2 / (2 * sigma ** 2)
    return float(np.mean(nlpd))


def coverage_probability(y_true: np.ndarray,
                         mu: np.ndarray,
                         sigma: np.ndarray,
                         z: float = 1.96) -> float:
    """
    Empirical coverage of the z·σ predictive interval.
    A well-calibrated GP should hit ≈95 % for z=1.96.
    """
    lower = mu - z * sigma
    upper = mu + z * sigma
    covered = np.mean((y_true >= lower) & (y_true <= upper))
    return float(covered)


def mean_calibration_error(y_true: np.ndarray,
                           mu: np.ndarray, 
                           sigma: np.ndarray,
                           n_bins: int = 10) -> float:
    """
    Compute the calibration error of a probabilistic forecaster.
    
    A well-calibrated probabilistic forecaster should produce prediction
    intervals that contain the true values at the expected nominal coverage
    rate. This function measures the mean absolute difference between 
    expected and observed coverage across multiple confidence levels.
    
    Parameters
    ----------
    y_true : np.ndarray of shape (n_samples,)
        True observed values.
    mu : np.ndarray of shape (n_samples,)
        Predicted means from the probabilistic model.
    sigma : np.ndarray of shape (n_samples,)
        Predicted standard deviations from the probabilistic model.
    n_bins : int, default=10
        Number of equally spaced confidence levels to evaluate between
        0.05 and 0.95.
        
    Returns
    -------
    calibration_error : float
        Mean absolute difference between expected and observed coverage
        across all confidence levels. Lower values indicate better 
        calibration, with 0.0 representing perfect calibration.
        
    Examples
    --------
    >>> # Perfect calibration example
    >>> np.random.seed(42)
    >>> y_true = np.random.normal(0, 1, 1000)
    >>> mu = np.zeros(1000)  # Perfect mean predictions
    >>> sigma = np.ones(1000)  # Perfect uncertainty estimates
    >>> error = mean_calibration_error(y_true, mu, sigma)
    >>> error  # Should be close to 0.0
    """
    # Generate evenly spaced confidence levels from 0.05 to 0.95
    confidence_levels = np.linspace(0.05, 0.95, n_bins)
    
    calibration_errors = []
    
    for p in confidence_levels:
        # Compute z-score for symmetric p-credible interval
        z = stats.norm.ppf((1 + p) / 2)
        
        # Compute symmetric prediction interval
        lower = mu - z * sigma
        upper = mu + z * sigma
        
        # Observed coverage: fraction of y_true within interval
        observed_coverage = np.mean((y_true >= lower) & (y_true <= upper))
        
        # Expected coverage is p
        expected_coverage = p
        
        # Store absolute difference
        calibration_errors.append(abs(observed_coverage - expected_coverage))
    
    # Return mean absolute calibration error
    return float(np.mean(calibration_errors))
