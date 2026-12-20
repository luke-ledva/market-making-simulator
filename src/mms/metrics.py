"""Summary statistics for simulated P&L."""
from __future__ import annotations

from typing import Dict

import numpy as np
from scipy.special import logsumexp

from .simulate import SimResult


def certainty_equivalent(pnl: np.ndarray, gamma: float) -> float:
    """CE = -(1/gamma) ln E[exp(-gamma * PnL)] (computed stably)."""
    pnl = np.asarray(pnl, float)
    return float(-(logsumexp(-gamma * pnl) - np.log(len(pnl))) / gamma)


def ce_standard_error(pnl: np.ndarray, gamma: float, n_boot: int = 500, seed: int = 0) -> float:
    rng = np.random.default_rng(seed)
    n = len(pnl)
    return float(np.std([certainty_equivalent(pnl[rng.integers(n, size=n)], gamma) for _ in range(n_boot)], ddof=1))


def summarize(res: SimResult, gamma: float) -> Dict[str, float]:
    pnl = res.pnl
    return {
        "mean_pnl": float(pnl.mean()), "std_pnl": float(pnl.std(ddof=1)),
        "se_mean_pnl": float(pnl.std(ddof=1) / np.sqrt(len(pnl))),
        "certainty_equiv": certainty_equivalent(pnl, gamma),
        # mean - (gamma/2) var: exact for normal P&L, and far less noisy than the
        # empirical CE when gamma * std(P&L) >> 1 (where the sample average of
        # exp(-gamma P&L) is dominated by rare paths and biased in finite samples)
        "ce_mean_var": float(pnl.mean() - gamma * pnl.var(ddof=1) / 2),
        "mean_final_q": float(res.final_q.mean()), "std_final_q": float(res.final_q.std(ddof=1)),
        "mean_max_abs_q": float(res.max_abs_q.mean()), "mean_trades": float(res.n_trades.mean()),
        "avg_spread": float(np.nanmean(res.avg_spread)), "crossed_frac": float(res.crossed_frac.mean()), "p5_pnl": float(np.percentile(pnl, 5)),
    }
