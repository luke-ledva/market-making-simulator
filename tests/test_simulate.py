import numpy as np
import pytest

from mms.metrics import certainty_equivalent, summarize
from mms.model import AvellanedaStoikov, GLFTExact, MarketParams, Symmetric
from mms.simulate import simulate

P = MarketParams()


def test_no_order_flow_means_no_trades():
    res = simulate(Symmetric(1.0), P, n_paths=50, true_A=0.0)
    assert res.n_trades.sum() == 0 and np.allclose(res.pnl, 0.0)


def test_fill_rate_matches_intensity():
    half = 0.8
    res = simulate(Symmetric(2 * half), P.with_(sigma=0.0), n_paths=2000, seed=1)
    p_fill = P.A * np.exp(-P.k * half) * P.dt
    expected = 2 * P.n_steps * p_fill
    assert res.n_trades.mean() == pytest.approx(expected, rel=0.01)


def test_zero_volatility_pnl_is_spread_capture():
    half = 0.6
    res = simulate(Symmetric(2 * half), P.with_(sigma=0.0), n_paths=4000, seed=2)
    expected = 2 * P.n_steps * P.A * np.exp(-P.k * half) * P.dt * half
    assert res.pnl.mean() == pytest.approx(expected, rel=0.01)


def test_inventory_accounting():
    res = simulate(AvellanedaStoikov(0.1, P), P, n_paths=200, seed=3)
    assert np.all(np.abs(res.final_q) <= res.n_trades)
    assert np.all((res.n_trades - res.final_q) % 2 == 0)  # q = buys - sells, trades = buys + sells


def test_reproducible_with_seed():
    a = simulate(AvellanedaStoikov(0.1, P), P, n_paths=100, seed=7).pnl
    b = simulate(AvellanedaStoikov(0.1, P), P, n_paths=100, seed=7).pnl
    assert np.array_equal(a, b)


def test_inventory_strategy_reduces_risk():
    sym = simulate(Symmetric(1.29), P, n_paths=1000, seed=4)
    inv = simulate(AvellanedaStoikov(0.1, P), P, n_paths=1000, seed=4)
    assert inv.pnl.std() < 0.6 * sym.pnl.std()
    assert inv.final_q.std() < 0.5 * sym.final_q.std()


def test_glft_respects_bounds():
    res = simulate(GLFTExact(0.1, P, Q=3), P, n_paths=300, seed=5)
    assert res.max_abs_q.max() <= 3


def test_adverse_selection_hurts():
    st = Symmetric(1.29)
    base = simulate(st, P, n_paths=2000, seed=6).pnl.mean()
    adv = simulate(st, P, n_paths=2000, seed=6, adverse=0.2).pnl.mean()
    assert adv < base - 10


def test_simulated_ce_matches_analytic_value_for_small_dt():
    p = P.with_(dt=0.001)
    st = GLFTExact(0.1, p, Q=25)
    res = simulate(st, p, n_paths=2000, seed=8, mid="gaussian")
    assert certainty_equivalent(res.pnl, 0.1) == pytest.approx(st.certainty_equivalent(), abs=1.0)


def test_certainty_equivalent():
    assert certainty_equivalent(np.full(10, 5.0), 0.3) == pytest.approx(5.0)
    x = np.random.default_rng(0).normal(10, 2, 400000)
    assert certainty_equivalent(x, 0.1) == pytest.approx(10 - 0.1 * 4 / 2, abs=0.02)


def test_summary_keys():
    s = summarize(simulate(Symmetric(1.0), P, n_paths=20), 0.1)
    assert {"mean_pnl", "std_pnl", "certainty_equiv", "std_final_q"} <= set(s)


def test_mean_variance_ce_close_to_theory_at_high_risk_aversion():
    p = P.with_(dt=0.001)
    st = GLFTExact(0.5, p, Q=25)
    s = summarize(simulate(st, p, n_paths=3000, seed=9, mid="gaussian"), 0.5)
    assert s["ce_mean_var"] == pytest.approx(st.certainty_equivalent(), abs=1.5)
