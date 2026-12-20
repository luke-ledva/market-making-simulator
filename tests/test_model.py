import numpy as np
import pytest

from mms.model import (AvellanedaStoikov, GLFTExact, MarketParams, Symmetric, as_reservation_price,
                       as_spread, glft_asymptotic)

P = MarketParams()


def test_as_formulas_match_paper():
    # r = s - q gamma sigma^2 (T - t); spread = gamma sigma^2 (T-t) + (2/gamma) ln(1+gamma/k)
    assert as_reservation_price(100, 2, 0.25, 0.1, 2.0, 1.0) == pytest.approx(100 - 2 * 0.1 * 4 * 0.75)
    assert as_spread(0.25, 0.1, 2.0, 1.5, 1.0) == pytest.approx(0.1 * 4 * 0.75 + 20 * np.log(1 + 0.1 / 1.5))


def test_paper_table_spreads():
    # Tables 1-3 of the paper report spreads 1.29, 1.33, 1.15 = (2/gamma) ln(1 + gamma/k)
    for g, s in [(0.1, 1.29), (0.01, 1.33), (0.5, 1.15)]:
        assert as_spread(P.T, g, P.sigma, P.k, P.T) == pytest.approx(s, abs=0.005)


def test_as_quotes_symmetric_at_zero_inventory_and_skew_with_inventory():
    st = AvellanedaStoikov(0.1, P)
    b, a = st.quotes(np.array([100.0]), np.array([0]), 0.0)
    assert 100 - b[0] == pytest.approx(a[0] - 100)
    b2, a2 = st.quotes(np.array([100.0]), np.array([3]), 0.0)
    assert b2[0] < b[0] and a2[0] < a[0]  # long inventory -> lower both quotes


def test_symmetric_ignores_inventory():
    st = Symmetric(1.2)
    assert st.quotes(100.0, 5, 0.3) == pytest.approx((99.4, 100.6))


def test_glft_terminal_quotes_and_symmetry():
    g = 0.1
    st = GLFTExact(g, P, Q=10)
    base = np.log1p(g / P.k) / g
    db, da = st.deltas(np.array([0, 3, -3]), P.T)  # at T, w = 1 -> base depth both sides
    assert np.allclose(db, base) and np.allclose(da, base)
    db, da = st.deltas(np.array([0]), 0.0)
    assert db[0] == pytest.approx(da[0])
    db, da = st.deltas(np.arange(-5, 6), 0.0)
    assert np.all(np.diff(db) > 0) and np.all(np.diff(da) < 0)  # more inventory -> bid further, ask closer


def test_glft_inventory_bounds_stop_quoting():
    st = GLFTExact(0.1, P, Q=4)
    b, a = st.quotes(np.array([100.0, 100.0]), np.array([4, -4]), 0.5)
    assert np.isnan(b[0]) and not np.isnan(a[0])
    assert np.isnan(a[1]) and not np.isnan(b[1])


def test_glft_exact_converges_to_closed_form_far_from_horizon():
    g = 0.1
    long = P.with_(T=50.0, dt=0.05)
    st = GLFTExact(g, long, Q=40)
    q = np.arange(-3, 4)
    db, da = st.deltas(q, 0.0)
    ab, aa = glft_asymptotic(q, g, long)
    assert np.allclose(db, ab, atol=0.01) and np.allclose(da, aa, atol=0.01)


def test_glft_value_increases_as_risk_aversion_falls():
    ces = [GLFTExact(g, P, Q=20).certainty_equivalent() for g in (0.5, 0.1, 0.01)]
    assert ces[0] < ces[1] < ces[2]
