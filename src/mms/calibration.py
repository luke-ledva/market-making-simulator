"""Estimate the fill-intensity curve lambda(delta) = A exp(-k delta) from
observed quotes and fills by maximum likelihood.

Each observation is one quote held for dt at depth delta; it fills with
probability p = A dt exp(-k delta) (the simulator's Bernoulli fill model).
The log-likelihood is maximised with scipy; standard errors come from the
observed Fisher information (inverse Hessian of the negative log-likelihood).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize


@dataclass
class FillFit:
    A: float
    k: float
    se_A: float
    se_k: float
    n_obs: int
    n_fills: int


def simulate_fill_data(n_obs: int, A: float, k: float, dt: float, depth_range=(0.2, 2.0), seed: int = 0):
    """Quotes at random depths (as an exploration policy would post) and fills."""
    rng = np.random.default_rng(seed)
    delta = rng.uniform(*depth_range, size=n_obs)
    filled = rng.random(n_obs) < np.minimum(1.0, A * dt * np.exp(-k * delta))
    return delta, filled


def fit_fill_intensity(delta: np.ndarray, filled: np.ndarray, dt: float) -> FillFit:
    delta = np.asarray(delta, float)
    y = np.asarray(filled, bool)

    def nll(theta):
        log_a, k = theta  # log(A dt), k
        logp = log_a - k * delta
        logp = np.minimum(logp, -1e-12)  # p < 1
        p = np.exp(logp)
        return -(np.sum(logp[y]) + np.sum(np.log1p(-p[~y])))

    # Starting values from a log-linear fit of binned fill rates.
    p0 = max(y.mean(), 1e-6)
    res = minimize(nll, x0=[np.log(p0) + delta.mean(), 1.0], method="BFGS")
    log_a, k = res.x
    # Numerical Hessian for standard errors.
    h = 1e-4
    H = np.zeros((2, 2))
    for i in range(2):
        for j in range(2):
            e_i, e_j = np.eye(2)[i] * h, np.eye(2)[j] * h
            H[i, j] = (nll(res.x + e_i + e_j) - nll(res.x + e_i - e_j)
                       - nll(res.x - e_i + e_j) + nll(res.x - e_i - e_j)) / (4 * h * h)
    cov = np.linalg.inv(H)
    A = np.exp(log_a) / dt
    se_A = A * np.sqrt(cov[0, 0])  # delta method on exp(log_a)
    return FillFit(A=float(A), k=float(k), se_A=float(se_A), se_k=float(np.sqrt(cov[1, 1])),
                   n_obs=len(delta), n_fills=int(y.sum()))
