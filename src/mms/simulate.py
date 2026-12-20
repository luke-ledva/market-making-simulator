"""Monte Carlo simulator, vectorised across paths.

One step of length dt, following Avellaneda & Stoikov (2008, sec. 3.3):
1. the strategy posts bid/ask from the current state (S_t, q_t, t);
2. the ask is lifted with probability min(1, lambda(delta_a) dt) and the bid
   hit with probability min(1, lambda(delta_b) dt), independently;
3. fills settle at the quoted prices;
4. the mid moves by +-sigma sqrt(dt) (binomial, as in the paper) or by a
   Gaussian increment, plus an optional adverse-selection jump of
   ``adverse`` against every fill (the price rises after the market maker
   sells and falls after it buys).
Terminal P&L is X_T + q_T S_T (inventory marked at the final mid).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .model import MarketParams


@dataclass
class SimResult:
    pnl: np.ndarray          # terminal P&L per path
    final_q: np.ndarray
    n_trades: np.ndarray
    avg_spread: np.ndarray   # time-average quoted spread per path (two-sided steps)
    max_abs_q: np.ndarray
    crossed_frac: np.ndarray  # share of steps where a quote sat on the wrong side of the mid
    paths: Optional[dict] = None  # one recorded path (for plots) when requested


def simulate(strategy, p: MarketParams, n_paths: int = 1000, seed: int = 0, q0: int = 0,
             mid: str = "binomial", adverse: float = 0.0, true_A: float = None, true_k: float = None,
             true_sigma: float = None, record: bool = False) -> SimResult:
    """Simulate ``n_paths`` trading days. ``true_*`` override the market's actual
    parameters while the strategy keeps whatever parameters it was built with
    (used for misspecification experiments)."""
    rng = np.random.default_rng(seed)
    A = p.A if true_A is None else true_A
    k = p.k if true_k is None else true_k
    sig = p.sigma if true_sigma is None else true_sigma
    n = n_paths
    S = np.full(n, p.s0, float)
    X = np.zeros(n)
    q = np.full(n, q0, int)
    trades = np.zeros(n, int)
    spread_sum = np.zeros(n)
    spread_cnt = np.zeros(n)
    max_q = np.abs(q).astype(int)
    crossed = np.zeros(n)
    rec = {k_: [] for k_ in ("t", "mid", "bid", "ask", "q")} if record else None
    sq = sig * np.sqrt(p.dt)

    for i in range(p.n_steps):
        t = i * p.dt
        bid, ask = strategy.quotes(S, q, t)
        bid = np.broadcast_to(bid, S.shape).astype(float)
        ask = np.broadcast_to(ask, S.shape).astype(float)
        if record:
            for key, val in zip(("t", "mid", "bid", "ask", "q"), (t, S[0], bid[0], ask[0], q[0])):
                rec[key].append(val)
        has_a, has_b = ~np.isnan(ask), ~np.isnan(bid)
        pa = np.where(has_a, np.minimum(1.0, A * np.exp(-k * (np.where(has_a, ask, 0) - S)) * p.dt), 0.0)
        pb = np.where(has_b, np.minimum(1.0, A * np.exp(-k * (S - np.where(has_b, bid, 0))) * p.dt), 0.0)
        crossed += (has_a & (ask < S)) | (has_b & (bid > S))
        two = has_a & has_b
        spread_sum += np.where(two, ask - bid, 0.0)
        spread_cnt += two
        fa = rng.random(n) < pa
        fb = rng.random(n) < pb
        X += np.where(fa, ask, 0.0) - np.where(fb, bid, 0.0)
        q += fb.astype(int) - fa.astype(int)
        trades += fa.astype(int) + fb.astype(int)
        np.maximum(max_q, np.abs(q), out=max_q)
        if mid == "binomial":
            dS = sq * np.where(rng.random(n) < 0.5, 1.0, -1.0)
        elif mid == "gaussian":
            dS = sq * rng.standard_normal(n)
        else:
            raise ValueError("mid must be 'binomial' or 'gaussian'")
        S = S + dS + adverse * (fa.astype(float) - fb.astype(float))

    with np.errstate(invalid="ignore", divide="ignore"):
        avg_spread = spread_sum / spread_cnt
    if record:
        rec = {k_: np.asarray(v) for k_, v in rec.items()}
    return SimResult(X + q * S, q, trades, avg_spread, max_q, crossed / p.n_steps, rec)
