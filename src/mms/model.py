"""Market model and quoting strategies.

Model (Avellaneda & Stoikov 2008):
* mid price  dS = sigma dW  (arithmetic Brownian motion);
* a quote at distance delta from the mid is filled at Poisson rate
  lambda(delta) = A * exp(-k * delta);
* the market maker maximises E[-exp(-gamma * (X_T + q_T S_T))]
  (CARA utility of terminal wealth, risk aversion gamma).

Every strategy maps the state (mid S, inventory q, time t) to a bid and an
ask price. A NaN quote means "do not quote this side".
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy.linalg import expm


@dataclass(frozen=True)
class MarketParams:
    s0: float = 100.0
    T: float = 1.0
    sigma: float = 2.0
    A: float = 140.0
    k: float = 1.5
    dt: float = 0.005

    @property
    def n_steps(self) -> int:
        return int(round(self.T / self.dt))

    def with_(self, **kw) -> "MarketParams":
        return replace(self, **kw)


def fill_intensity(delta, A: float, k: float):
    """Poisson arrival rate of market orders that hit a quote at depth delta."""
    return A * np.exp(-k * np.asarray(delta, float))


# ---------------------------------------------------------------------------
# Avellaneda-Stoikov approximation (paper eqs. 3.17-3.18)
# ---------------------------------------------------------------------------
def as_reservation_price(s, q, t, gamma: float, sigma: float, T: float):
    """r = s - q * gamma * sigma^2 * (T - t)."""
    return s - q * gamma * sigma ** 2 * (T - t)


def as_spread(t, gamma: float, sigma: float, k: float, T: float):
    """Total bid-ask spread: gamma sigma^2 (T-t) + (2/gamma) ln(1 + gamma/k)."""
    return gamma * sigma ** 2 * (T - t) + (2.0 / gamma) * np.log1p(gamma / k)


class AvellanedaStoikov:
    """Quotes centred on the reservation price with the paper's optimal spread.

    With ``time_varying_spread=False`` the spread is held at its terminal value
    (2/gamma) ln(1 + gamma/k); the paper's tables report this number as the
    "spread", so both readings are tested in the replication.
    """

    def __init__(self, gamma: float, p: MarketParams, time_varying_spread: bool = True):
        self.gamma, self.p, self.tv = gamma, p, time_varying_spread
        self.name = "Avellaneda-Stoikov" if time_varying_spread else "Avellaneda-Stoikov (constant spread)"

    def quotes(self, s, q, t):
        p = self.p
        r = as_reservation_price(s, q, t, self.gamma, p.sigma, p.T)
        spread = as_spread(t if self.tv else p.T, self.gamma, p.sigma, p.k, p.T)
        return r - spread / 2, r + spread / 2


class Symmetric:
    """Benchmark: a fixed total spread centred on the mid, ignoring inventory."""

    def __init__(self, spread: float):
        self.half = spread / 2
        self.name = f"Symmetric (spread {spread:.2f})"

    def quotes(self, s, q, t):
        return s - self.half, s + self.half


# ---------------------------------------------------------------------------
# Exact solution with inventory bounds (Gueant, Lehalle & Fernandez-Tapia 2013)
# ---------------------------------------------------------------------------
class GLFTExact:
    """Exact optimal quotes for the same CARA problem with |q| <= Q.

    With alpha = k gamma sigma^2 / 2 and eta = A (1 + gamma/k)^-(1 + k/gamma), let
    M be the tridiagonal matrix with M[q,q] = alpha q^2 and M[q,q+-1] = -eta.
    Then w(t) = expm(-M (T - t)) 1 and
        delta_bid(q) = (1/k) ln(w_q / w_{q+1}) + (1/gamma) ln(1 + gamma/k)
        delta_ask(q) = (1/k) ln(w_q / w_{q-1}) + (1/gamma) ln(1 + gamma/k).
    The market maker stops buying at q = Q and stops selling at q = -Q.
    The certainty equivalent of the optimal strategy is x + q s + (1/k) ln w_q(0).
    """

    def __init__(self, gamma: float, p: MarketParams, Q: int = 30):
        self.gamma, self.p, self.Q = gamma, p, Q
        self.name = f"GLFT exact (Q={Q})"
        qs = np.arange(-Q, Q + 1)
        self.alpha = p.k * gamma * p.sigma ** 2 / 2
        self.eta = p.A * (1 + gamma / p.k) ** (-(1 + p.k / gamma))
        M = np.diag(self.alpha * qs.astype(float) ** 2)
        M -= self.eta * (np.eye(len(qs), k=1) + np.eye(len(qs), k=-1))
        # Precompute w on the simulation grid (quotes are refreshed every dt).
        self.times = np.arange(p.n_steps + 1) * p.dt
        step = expm(-M * p.dt)
        w = np.empty((len(self.times), len(qs)))
        w[-1] = 1.0
        log_scale = 0.0  # accumulated rescaling, so the value function stays exact
        for i in range(len(self.times) - 2, -1, -1):
            w[i] = step @ w[i + 1]
            m = w[i].max()
            w[i] /= m  # rescale for stability; quotes use ratios only
            log_scale += np.log(m)
        self.logw = np.log(w)
        self.base = np.log1p(gamma / p.k) / gamma
        self._log_w0 = self.logw[0] + log_scale

    def certainty_equivalent(self, q0: int = 0) -> float:
        """Model value (continuous time) of the optimal strategy from q0, x=0, excluding q0*s."""
        return float(self._log_w0[q0 + self.Q] / self.p.k)

    def deltas(self, q, t):
        i = np.clip(np.rint(np.asarray(t) / self.p.dt).astype(int), 0, len(self.times) - 1)
        q = np.asarray(q).astype(int)
        j = q + self.Q
        lw = self.logw[i]
        lw_q = np.take(lw, np.clip(j, 0, 2 * self.Q))
        lw_up = np.take(lw, np.clip(j + 1, 0, 2 * self.Q))
        lw_dn = np.take(lw, np.clip(j - 1, 0, 2 * self.Q))
        d_bid = (lw_q - lw_up) / self.p.k + self.base
        d_ask = (lw_q - lw_dn) / self.p.k + self.base
        d_bid = np.where(q >= self.Q, np.nan, d_bid)
        d_ask = np.where(q <= -self.Q, np.nan, d_ask)
        return d_bid, d_ask

    def quotes(self, s, q, t):
        d_bid, d_ask = self.deltas(q, t)
        return s - d_bid, s + d_ask


def glft_asymptotic(q, gamma: float, p: MarketParams):
    """Closed-form long-horizon approximation of the GLFT quotes (no bounds)."""
    base = np.log1p(gamma / p.k) / gamma
    c = np.sqrt(p.sigma ** 2 * gamma / (2 * p.k * p.A) * (1 + gamma / p.k) ** (1 + p.k / gamma))
    q = np.asarray(q, float)
    return base + (2 * q + 1) / 2 * c, base - (2 * q - 1) / 2 * c


class GLFTAsymptotic:
    def __init__(self, gamma: float, p: MarketParams):
        self.gamma, self.p = gamma, p
        self.name = "GLFT closed-form approximation"

    def quotes(self, s, q, t):
        d_bid, d_ask = glft_asymptotic(q, self.gamma, self.p)
        return s - d_bid, s + d_ask


class Shifted:
    """Wrap a strategy and widen both quotes by ``extra`` (e.g. to price in
    the expected adverse price move after a fill)."""

    def __init__(self, inner, extra: float):
        self.inner, self.extra = inner, extra
        self.name = f"{inner.name} + {extra:g} wider"

    def quotes(self, s, q, t):
        b, a = self.inner.quotes(s, q, t)
        return b - self.extra, a + self.extra
