"""
tests/test_gp_model.py — Unit Tests for GP Implementation
==========================================================
Covers kernel properties, GP inference correctness, and data utilities.
Run with:  pytest tests/ -v

Author: Muhammad Hassaan
"""

import numpy as np
import pytest
from gp_model import rbf_kernel, matern32_kernel, periodic_kernel, GaussianProcessRegressor
from data_utils import (
    StandardScaler1D,
    temporal_split,
    bootstrap_rmse_ci,
    coverage_probability,
    make_co2_like,
    mean_calibration_error,
)


# ---------------------------------------------------------------------------
# Kernel tests
# ---------------------------------------------------------------------------

class TestKernels:
    """Kernels must be symmetric and positive semi-definite."""

    def _is_psd(self, K: np.ndarray, tol: float = 1e-8) -> bool:
        eigvals = np.linalg.eigvalsh(K)
        return bool(np.all(eigvals >= -tol))

    def test_rbf_symmetry(self):
        X = np.random.default_rng(0).uniform(0, 5, (20, 1))
        K = rbf_kernel(X, X)
        np.testing.assert_allclose(K, K.T, atol=1e-12)

    def test_rbf_psd(self):
        X = np.linspace(0, 5, 30).reshape(-1, 1)
        K = rbf_kernel(X, X, length_scale=1.0, amplitude=2.0)
        assert self._is_psd(K), "RBF kernel must be positive semi-definite"

    def test_matern32_symmetry(self):
        X = np.random.default_rng(1).uniform(0, 5, (20, 1))
        K = matern32_kernel(X, X)
        np.testing.assert_allclose(K, K.T, atol=1e-12)

    def test_matern32_psd(self):
        X = np.linspace(0, 5, 30).reshape(-1, 1)
        K = matern32_kernel(X, X, length_scale=1.5, amplitude=1.0)
        assert self._is_psd(K), "Matérn 3/2 kernel must be positive semi-definite"

    def test_periodic_symmetry(self):
        X = np.linspace(0, 4, 20).reshape(-1, 1)
        K = periodic_kernel(X, X, period=1.0)
        np.testing.assert_allclose(K, K.T, atol=1e-12)

    def test_rbf_diagonal_equals_amplitude_squared(self):
        """Diagonal of k(X,X) should equal amplitude² for RBF."""
        X = np.linspace(0, 3, 10).reshape(-1, 1)
        amp = 3.7
        K = rbf_kernel(X, X, amplitude=amp)
        np.testing.assert_allclose(np.diag(K), amp ** 2, atol=1e-10)

    def test_rbf_decays_with_distance(self):
        """RBF correlation should decrease as distance increases."""
        x0 = np.array([[0.0]])
        x1 = np.array([[1.0]])
        x2 = np.array([[5.0]])
        k01 = rbf_kernel(x0, x1)[0, 0]
        k02 = rbf_kernel(x0, x2)[0, 0]
        assert k01 > k02, "RBF must decay with distance"


# ---------------------------------------------------------------------------
# GP inference tests
# ---------------------------------------------------------------------------

class TestGaussianProcessRegressor:

    def _simple_data(self, n=30, noise=0.1, seed=42):
        rng = np.random.default_rng(seed)
        t = np.linspace(0, 6, n)
        y = np.sin(t) + rng.normal(0, noise, n)
        return t, y

    def test_fit_returns_self(self):
        t, y = self._simple_data()
        gp = GaussianProcessRegressor(kernel="rbf", n_restarts=2)
        result = gp.fit(t, y)
        assert result is gp

    def test_predict_shape(self):
        t, y = self._simple_data()
        gp = GaussianProcessRegressor(kernel="rbf", n_restarts=2).fit(t, y)
        t_new = np.linspace(0, 7, 50)
        mu, sigma = gp.predict(t_new)
        assert mu.shape == (50,)
        assert sigma.shape == (50,)

    def test_posterior_std_nonnegative(self):
        t, y = self._simple_data()
        gp = GaussianProcessRegressor(kernel="rbf", n_restarts=2).fit(t, y)
        t_new = np.linspace(-1, 8, 100)
        _, sigma = gp.predict(t_new)
        assert np.all(sigma >= 0), "Posterior std must be non-negative"

    def test_fit_interpolates_noiseless(self):
        """With near-zero noise, GP posterior mean should match training targets."""
        rng = np.random.default_rng(0)
        t = np.linspace(0, 4, 15)
        y = np.sin(t)
        gp = GaussianProcessRegressor(kernel="rbf", n_restarts=3)
        gp.noise_var = 1e-8
        gp.fit(t, y)
        mu, _ = gp.predict(t)
        np.testing.assert_allclose(mu, y, atol=0.2)   # loose tolerance due to optimisation

    def test_matern32_kernel_runs(self):
        t, y = self._simple_data()
        gp = GaussianProcessRegressor(kernel="matern32", n_restarts=2).fit(t, y)
        mu, sigma = gp.predict(np.linspace(0, 7, 30))
        assert mu.shape == (30,)

    def test_composite_kernel_runs(self):
        t, y = self._simple_data(n=40)
        gp = GaussianProcessRegressor(kernel="composite", n_restarts=2).fit(t, y)
        mu, sigma = gp.predict(np.linspace(0, 7, 30))
        assert mu.shape == (30,)

    def test_log_marginal_likelihood_finite(self):
        t, y = self._simple_data()
        gp = GaussianProcessRegressor(kernel="rbf", n_restarts=3).fit(t, y)
        assert np.isfinite(gp.log_marginal_likelihood_)

    def test_unknown_kernel_raises(self):
        with pytest.raises(ValueError, match="Unknown kernel"):
            GaussianProcessRegressor(kernel="unknown_kernel")

    def test_sample_prior_shape(self):
        """Test that sample_prior returns the correct shape."""
        # Generate 30 points of sin(t) training data
        np.random.seed(42)
        X_train = np.linspace(0, 4*np.pi, 30).reshape(-1, 1)
        y_train = np.sin(X_train).ravel() + 0.1 * np.random.randn(30)
        
        # Fit GP
        gp = GaussianProcessRegressor(kernel="rbf", n_restarts=2)
        gp.fit(X_train, y_train)
        
        # Generate 50 test points
        X_test = np.linspace(0, 4*np.pi, 50).reshape(-1, 1)
        
        # Sample from prior
        samples = gp.sample_prior(X_test, n_samples=5, random_state=0)
        
        # Check shape
        assert samples.shape == (5, 50), f"Expected shape (5, 50), got {samples.shape}"
        
        # Ensure all values are finite
        assert np.all(np.isfinite(samples)), "Prior samples contain non-finite values"
        
        # Test with different n_samples
        samples_10 = gp.sample_prior(X_test, n_samples=10, random_state=1)
        assert samples_10.shape == (10, 50), f"Expected shape (10, 50), got {samples_10.shape}"
        
        # Test that different random states give different results
        samples_diff_seed = gp.sample_prior(X_test, n_samples=5, random_state=1)
        assert not np.allclose(samples, samples_diff_seed), "Different random states should give different samples"


# ---------------------------------------------------------------------------
# Data utility tests
# ---------------------------------------------------------------------------

class TestDataUtils:

    def test_scaler_zero_mean_unit_std(self):
        rng = np.random.default_rng(5)
        y = rng.normal(10, 5, 200)
        scaler = StandardScaler1D()
        y_scaled = scaler.fit_transform(y)
        np.testing.assert_allclose(np.mean(y_scaled), 0.0, atol=1e-10)
        np.testing.assert_allclose(np.std(y_scaled),  1.0, atol=1e-10)

    def test_scaler_inverse_roundtrip(self):
        rng = np.random.default_rng(6)
        y = rng.normal(3.0, 2.0, 100)
        scaler = StandardScaler1D()
        y_back = scaler.inverse_transform(scaler.fit_transform(y))
        np.testing.assert_allclose(y_back, y, atol=1e-12)

    def test_temporal_split_no_shuffle(self):
        t = np.arange(100, dtype=float)
        y = t.copy()
        t_tr, y_tr, t_te, y_te = temporal_split(t, y, test_ratio=0.2)
        assert len(t_tr) == 80
        assert len(t_te) == 20
        assert t_tr[-1] < t_te[0], "Train must precede test temporally"

    def test_bootstrap_ci_contains_obs_rmse(self):
        rng = np.random.default_rng(99)
        y_true = rng.normal(0, 1, 50)
        y_pred = y_true + rng.normal(0, 0.3, 50)
        rmse, lo, hi = bootstrap_rmse_ci(y_true, y_pred, n_bootstrap=500)
        assert lo <= rmse <= hi, "Observed RMSE should lie within bootstrap CI"

    def test_coverage_perfect_model(self):
        """When σ is large, coverage should be ≥ 95%."""
        n = 500
        mu = np.zeros(n)
        sigma = np.full(n, 10.0)   # very wide intervals
        y = np.random.default_rng(0).normal(0, 1, n)
        cov = coverage_probability(y, mu, sigma, z=1.96)
        assert cov >= 0.95, f"Coverage {cov:.2f} < 0.95 with wide sigma"

    def test_make_co2_like_shape(self):
        t, y = make_co2_like(n_points=100)
        assert t.shape == (100,)
        assert y.shape == (100,)
        assert np.all(np.diff(t) > 0), "Time array should be strictly increasing"

    def test_mean_calibration_error_perfect(self):
        """Test that perfect predictions have low calibration error."""
        np.random.seed(42)
        n_samples = 1000
        
        # Generate data where y_true ~ N(mu, sigma^2) 
        mu_true = 2.0
        sigma_true = 1.5
        y_true = np.random.normal(mu_true, sigma_true, n_samples)
        
        # Perfect predictions: constant mu and sigma matching true distribution
        mu = np.full(n_samples, mu_true)
        sigma = np.full(n_samples, sigma_true)
        
        # Compute calibration error
        cal_error = mean_calibration_error(y_true, mu, sigma, n_bins=10)
        
        # With perfect predictions, calibration error should be very low
        assert cal_error < 0.1, f"Calibration error {cal_error:.4f} should be < 0.1 for perfect predictions"
        
        # Test with imperfect but reasonable predictions
        # Add some small bias to means
        mu_biased = mu + 0.2 * np.random.normal(0, 0.1, n_samples) 
        cal_error_biased = mean_calibration_error(y_true, mu_biased, sigma, n_bins=10)
        
        # Should still be reasonable for small bias
        assert cal_error_biased < 0.2, f"Calibration error with small bias should be < 0.2"
        
        # Test that badly calibrated predictions have higher error
        sigma_bad = 0.5 * np.ones(n_samples)  # Too confident
        cal_error_bad = mean_calibration_error(y_true, mu, sigma_bad, n_bins=10)
        
        # Should be much worse than perfect calibration
        assert cal_error_bad > cal_error, "Badly calibrated predictions should have higher error"
