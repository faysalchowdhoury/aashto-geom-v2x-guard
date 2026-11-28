import numpy as np
import pytest

from theory.drift_bound import (J, compression_ratio, delta_y_max, lp_max_drift, min_length_to_departure,
                                optimal_attack, tau_crlb, tau_effective)


def test_J_matches_integral():
    th = np.linspace(0, 12, 200)
    num = [np.trapezoid(np.abs(np.sin(np.linspace(0, t, 4001))), np.linspace(0, t, 4001)) for t in th]
    assert np.allclose(J(th), num, atol=1e-5)


@pytest.mark.parametrize("R", [150.0, 300.0, 800.0, 1500.0])
@pytest.mark.parametrize("L", [100.0, 400.0, 1200.0])
def test_closed_form_equals_lp_and_bang_bang(R, L):
    v, tau = 20.0, 0.15
    cf = float(delta_y_max(R, 0.0, v, L, tau, eps_e=0.0))
    assert lp_max_drift(R, v, L, tau, n=600) == pytest.approx(cf, rel=1e-3)
    _, d, _ = optimal_attack(R, v, L, tau, dt=0.005)
    assert abs(d[-1]) == pytest.approx(cf, rel=2e-3)


def test_tangent_limit_and_compression():
    v, L, tau = 25.0, 300.0, 0.1
    assert float(delta_y_max(1e9, 0.0, v, L, tau, eps_e=0.0)) == pytest.approx(tau * L ** 2 / (2 * v ** 2), rel=1e-6)
    d = np.linspace(1e-3, 3 * np.pi, 50)
    rho = compression_ratio(d)
    assert np.all(rho <= 1 + 1e-12) and np.all(np.diff(rho) <= 1e-12)


def test_bound_monotone_in_radius():
    R = np.linspace(150, 1500, 30)
    dy = delta_y_max(R, 0.0, 20.0, 500.0, 0.1, eps_e=0.0)
    assert np.all(np.diff(dy) >= -1e-12)


def test_flat_road_tolerance_looser():
    assert tau_effective(0.1, 0.06, flat=True) > tau_effective(0.1, 0.06, eps_e=0.15)
    assert min_length_to_departure(300, 0.06, 20, 0.1, flat=True) < min_length_to_departure(300, 0.06, 20, 0.1)


def test_crlb_scaling():
    a, b = tau_crlb(0.5, 0.0, 10, 4), tau_crlb(0.5, 0.0, 10, 8)
    assert a / b == pytest.approx(2 ** 2.5, rel=1e-6)
