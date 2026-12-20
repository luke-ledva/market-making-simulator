import pytest

from mms.calibration import fit_fill_intensity, simulate_fill_data


def test_mle_recovers_true_parameters():
    A, k, dt = 140.0, 1.5, 0.005
    d, f = simulate_fill_data(200_000, A, k, dt, seed=1)
    fit = fit_fill_intensity(d, f, dt)
    assert abs(fit.k - k) < 3 * fit.se_k
    assert abs(fit.A - A) < 3 * fit.se_A
    assert fit.se_k < 0.05


def test_standard_errors_shrink_with_data():
    A, k, dt = 140.0, 1.5, 0.005
    small = fit_fill_intensity(*simulate_fill_data(10_000, A, k, dt, seed=2), dt)
    big = fit_fill_intensity(*simulate_fill_data(160_000, A, k, dt, seed=2), dt)
    assert big.se_k == pytest.approx(small.se_k / 4, rel=0.25)  # ~1/sqrt(n)
