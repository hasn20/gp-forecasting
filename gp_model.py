"""
Gaussian Process Regression for Probabilistic Time Series Forecasting
=====================================================================
Implements GPR from scratch with multiple kernel functions (RBF, Matérn 3/2,
Periodic) and composite kernel support.  All linear algebra uses numerically
stable Cholesky decompositions; hyperparameters are tuned by maximising the
log marginal likelihood with L-BFGS-B.

Author: Muhammad Hassaan
"""

import numpy as np
from scipy.linalg import cholesky, solve_triangular, cho_solve
from scipy.optimize import minimize
from scipy.special import kv, gamma       # Bessel / gamma for Matérn kernels


# ---------------------------------------------------------------------------
# Kernel functions
# ---------------------------------------------------------------------------

def rbf_kernel(X1: np.ndarray, X2: np.ndarray,
               length_scale: float = 1.0, amplitude: float = 1.0) -> np.ndarray:
    """
    Radial Basis Function (squared-exponential) kernel.

        k(x, x') = amplitude² · exp(−0.5 · ||x − x'||² / length_scale²)

    Infinitely differentiable → produces very smooth sample paths.
    """
    # Compute squared Euclidean distances without forming the full difference
    # matrix explicitly — more numerically stable for large inputs.
    X1 = np.atleast_2d(X1)
    X2 = np.atleast_2d(X2)
    sqdist = (
        np.sum(X1 ** 2, axis=1, keepdims=True)
        + np.sum(X2 ** 2, axis=1)
        - 2.0 * X1 @ X2.T
    )
    # Numerical clipping prevents tiny negative values from floating-point error
    sqdist = np.clip(sqdist, 0.0, None)
    return amplitude ** 2 * np.exp(-0.5 * sqdist / length_scale ** 2)


def matern32_kernel(X1: np.ndarray, X2: np.ndarray,
                    length_scale: float = 1.0, amplitude: float = 1.0) -> np.ndarray:
    """
    Matérn ν=3/2 kernel — once mean-square differentiable.

        k(x, x') = amplitude² · (1 + √3·r/l) · exp(−√3·r/l)   where r = ||x−x'||

    More realistic for financial / meteorological series than RBF.
    """
    X1 = np.atleast_2d(X1)
    X2 = np.atleast_2d(X2)
    sqdist = (
        np.sum(X1 ** 2, axis=1, keepdims=True)
        + np.sum(X2 ** 2, axis=1)
        - 2.0 * X1 @ X2.T
    )
    sqdist = np.clip(sqdist, 0.0, None)
    r = np.sqrt(sqdist)
    factor = np.sqrt(3.0) * r / length_scale
    return amplitude ** 2 * (1.0 + factor) * np.exp(-factor)


def periodic_kernel(X1: np.ndarray, X2: np.ndarray,
                    length_scale: float = 1.0, amplitude: float = 1.0,
                    period: float = 1.0) -> np.ndarray:
    """
    Periodic (MacKay) kernel for cyclic patterns.

        k(x, x') = amplitude² · exp(−2 sin²(π|x−x'|/p) / l²)
    """
    X1 = np.atleast_2d(X1)
    X2 = np.atleast_2d(X2)
    diff = np.abs(X1 - X2.T)          # Works for 1-D inputs
    arg = np.pi * diff / period
    return amplitude ** 2 * np.exp(-2.0 * np.sin(arg) ** 2 / length_scale ** 2)


def composite_kernel(X1: np.ndarray, X2: np.ndarray,
                     params: dict) -> np.ndarray:
    """
    Additive composite: RBF (long-term trend) + Periodic (seasonality).
    params keys: rbf_ls, rbf_amp, per_ls, per_amp, period
    """
    K_rbf = rbf_kernel(X1, X2,
                       length_scale=params["rbf_ls"],
                       amplitude=params["rbf_amp"])
    K_per = periodic_kernel(X1, X2,
                            length_scale=params["per_ls"],
                            amplitude=params["per_amp"],
                            period=params["period"])
    return K_rbf + K_per


# ---------------------------------------------------------------------------
# Gaussian Process Regressor
# ---------------------------------------------------------------------------

class GaussianProcessRegressor:
    """
    Full GP regressor with Cholesky-based inference and MLE hyperparameter
    optimisation.

    Parameters
    ----------
    kernel : str
        One of {'rbf', 'matern32', 'composite'}.
    noise_var : float
        Initial observation noise variance σ_n² (optimised jointly).
    n_restarts : int
        Number of random restarts for log-marginal-likelihood optimisation.
    """

    KERNELS = {
        "rbf": rbf_kernel,
        "matern32": matern32_kernel,
    }

    def __init__(self, kernel: str = "rbf",
                 noise_var: float = 1e-3,
                 n_restarts: int = 5):
        if kernel not in ("rbf", "matern32", "composite"):
            raise ValueError(f"Unknown kernel '{kernel}'. "
                             f"Choose from {list(self.KERNELS) + ['composite']}.")
        self.kernel_name = kernel
        self.noise_var = noise_var
        self.n_restarts = n_restarts

        # These are set after fit()
        self.X_train: np.ndarray | None = None
        self.y_train: np.ndarray | None = None
        self.L_: np.ndarray | None = None          # Cholesky factor of K + σ²I
        self.alpha_: np.ndarray | None = None      # (K + σ²I)^{-1} y
        self.log_marginal_likelihood_: float = -np.inf

        # Best hyperparameters found
        self.theta_: np.ndarray | None = None

    # ------------------------------------------------------------------
    # Kernel dispatch
    # ------------------------------------------------------------------

    def _K(self, X1, X2, theta):
        """Build kernel matrix for given hyperparameter vector theta."""
        if self.kernel_name == "rbf":
            ls, amp = np.exp(theta[0]), np.exp(theta[1])
            return rbf_kernel(X1, X2, ls, amp)
        elif self.kernel_name == "matern32":
            ls, amp = np.exp(theta[0]), np.exp(theta[1])
            return matern32_kernel(X1, X2, ls, amp)
        elif self.kernel_name == "composite":
            params = {
                "rbf_ls":  np.exp(theta[0]),
                "rbf_amp": np.exp(theta[1]),
                "per_ls":  np.exp(theta[2]),
                "per_amp": np.exp(theta[3]),
                "period":  np.exp(theta[4]),
            }
            return composite_kernel(X1, X2, params)

    def _n_params(self):
        return 3 if self.kernel_name == "composite" else 2   # +1 for log_noise handled below

    # ------------------------------------------------------------------
    # Log marginal likelihood
    # ------------------------------------------------------------------

    def _log_marginal_likelihood(self, theta_full):
        """
        Compute −log p(y | X, θ) for minimisation.

        log p = −½ yᵀ(K+σ²I)⁻¹y − ½ log|K+σ²I| − n/2 log(2π)

        Uses Cholesky for O(n²) storage and O(n³/3) time.
        theta_full[-1] = log(noise_std)
        """
        theta = theta_full[:-1]
        log_noise_std = theta_full[-1]
        noise_var = np.exp(2.0 * log_noise_std)

        n = self.X_train.shape[0]
        K = self._K(self.X_train, self.X_train, theta)
        K_noise = K + (noise_var + 1e-6) * np.eye(n)   # jitter for stability

        try:
            L = cholesky(K_noise, lower=True)
        except np.linalg.LinAlgError:
            return 1e6   # not PD → large penalty

        alpha = solve_triangular(L, self.y_train, lower=True)

        # Three terms of the log marginal likelihood
        data_fit  = 0.5 * alpha @ alpha
        complexity = np.sum(np.log(np.diag(L)))   # ½ log|K| = Σ log L_ii
        const      = 0.5 * n * np.log(2.0 * np.pi)

        return data_fit + complexity + const       # minimise negative LML

    # ------------------------------------------------------------------
    # Fit
    # ------------------------------------------------------------------

    def fit(self, X: np.ndarray, y: np.ndarray):
        """
        Fit GP to training data (X, y) by optimising hyperparameters.
        Stores Cholesky factor and dual vector for O(n²) predictions.
        """
        self.X_train = np.atleast_2d(X).reshape(-1, 1) if X.ndim == 1 else X
        self.y_train = y.ravel()

        # Determine number of kernel hyperparameters
        n_kernel_params = 5 if self.kernel_name == "composite" else 2

        best_val = np.inf
        best_theta = None

        rng = np.random.default_rng(42)

        for _ in range(self.n_restarts):
            # Random starting point in log-space
            theta0 = rng.uniform(-2.0, 2.0, size=n_kernel_params + 1)

            result = minimize(
                self._log_marginal_likelihood,
                theta0,
                method="L-BFGS-B",
                options={"maxiter": 500, "ftol": 1e-9},
            )
            if result.fun < best_val:
                best_val = result.fun
                best_theta = result.x

        self.theta_ = best_theta
        self.log_marginal_likelihood_ = -best_val

        # Build final Cholesky with optimal parameters
        theta_k = best_theta[:-1]
        noise_var = np.exp(2.0 * best_theta[-1])
        n = self.X_train.shape[0]
        K = self._K(self.X_train, self.X_train, theta_k)
        K_noise = K + (noise_var + 1e-6) * np.eye(n)

        self.L_ = cholesky(K_noise, lower=True)
        # alpha = (K + σ²I)^{-1} y  via two triangular solves
        v = solve_triangular(self.L_, self.y_train, lower=True)
        self.alpha_ = solve_triangular(self.L_, v, lower=True, trans="T")
        self.noise_var_ = noise_var
        return self

    # ------------------------------------------------------------------
    # Predict
    # ------------------------------------------------------------------

    def predict(self, X_new: np.ndarray,
                return_std: bool = True):
        """
        Posterior predictive mean and standard deviation.

        Returns
        -------
        mu   : (n,) array of posterior means
        sigma: (n,) array of posterior std devs  (if return_std=True)
        """
        if self.X_train is None:
            raise RuntimeError("Call fit() before predict().")

        X_new = np.atleast_2d(X_new).reshape(-1, 1) if X_new.ndim == 1 else X_new
        theta_k = self.theta_[:-1]

        K_s  = self._K(self.X_train, X_new, theta_k)   # (n_train, n_new)
        K_ss = self._K(X_new, X_new, theta_k)           # (n_new, n_new)

        # Posterior mean: K_s^T α
        mu = K_s.T @ self.alpha_

        if not return_std:
            return mu

        # Posterior variance: diag(K_ss − K_s^T (K+σ²I)^{-1} K_s)
        v = solve_triangular(self.L_, K_s, lower=True)   # L^{-1} K_s
        var = np.diag(K_ss) - np.sum(v ** 2, axis=0)
        var = np.clip(var, 0.0, None)   # numerical safety

        return mu, np.sqrt(var)

    # ------------------------------------------------------------------
    # Prior sampling
    # ------------------------------------------------------------------

    def sample_prior(self, X_new: np.ndarray, 
                     n_samples: int = 5, 
                     random_state: int = 0) -> np.ndarray:
        """
        Draw sample functions from the GP prior before conditioning on data.
        
        Prior samples represent functions drawn from the GP's belief about 
        the underlying function before seeing any training data. These samples
        are drawn from a multivariate normal distribution with mean zero and
        covariance given by the kernel function K(X_new, X_new).
        
        Parameters
        ----------
        X_new : array-like of shape (n_points,) or (n_points, n_features)
            Input points where prior samples should be evaluated.
        n_samples : int, default=5
            Number of sample functions to draw from the prior.
        random_state : int, default=0
            Random seed for reproducible sampling.
            
        Returns
        -------
        samples : ndarray of shape (n_samples, n_points)
            Prior function samples evaluated at X_new.
            
        Raises
        ------
        RuntimeError
            If the GP has not been fitted (theta_ is None).
        """
        if self.theta_ is None:
            raise RuntimeError("Call fit() before sample_prior().")
            
        X_new = np.atleast_2d(X_new).reshape(-1, 1) if X_new.ndim == 1 else X_new
        theta_k = self.theta_[:-1]  # Exclude noise parameter
        
        # Compute prior covariance matrix K(X_new, X_new)
        K_prior = self._K(X_new, X_new, theta_k)
        
        # Add small jitter for numerical stability
        K_prior += 1e-6 * np.eye(K_prior.shape[0])
        
        # Draw samples from multivariate normal with mean zero
        rng = np.random.default_rng(random_state)
        mean = np.zeros(X_new.shape[0])
        
        try:
            samples = rng.multivariate_normal(mean, K_prior, size=n_samples)
        except np.linalg.LinAlgError:
            # If covariance is not positive definite, add more jitter
            K_prior += 1e-4 * np.eye(K_prior.shape[0])
            samples = rng.multivariate_normal(mean, K_prior, size=n_samples)
            
        return samples

    # ------------------------------------------------------------------
    # Dunder helpers
    # ------------------------------------------------------------------

    def __repr__(self):
        fitted = "fitted" if self.X_train is not None else "unfitted"
        return (f"GaussianProcessRegressor(kernel={self.kernel_name!r}, "
                f"n_restarts={self.n_restarts}, status={fitted})")
