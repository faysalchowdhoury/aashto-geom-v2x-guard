r"""Kinematic-Alignment Rigidity: maximum stealthy lateral drift on a curved alignment.

Setting (Frenet frame of the mapped alignment, curvature kappa = 1/R, signed bank e toward the
curve centre). A GNSS/BSM spoofer displaces the reported position laterally by delta(t) (toward
the centre positive) and along-track by sigma(t). The verifier holds three kinematic "arms":

* speed arm      r_v = d/dt(s+sigma) (1 - kappa delta) - v_wheel
* yaw arm        r_w = omega_gnss - omega_gyro
* lateral arm    r_a = v * omega_gnss - (a_y^IMU + g e)         (AASHTO a_y = v^2/R - g e)

To first order in delta, kappa*delta and with the speed arm satisfied exactly (the attacker's
best response, achieved by sigma-dot = v kappa delta / (1 - kappa delta)), the reported heading
deviation is theta = delta-dot / v and

    r_w = theta-dot + v kappa^2 delta,     r_a = v r_w,

so the reported offset obeys the forced harmonic oscillator

    delta'' + Omega^2 delta = u(t),   Omega = v kappa = v / R,   u = r_a,   |u| <= tau.

Theorem (rigidity bound). Starting from an undisturbed state delta(0)=delta'(0)=0 and holding
|r_a(t)| <= tau on [0, T], T = L / v:

    |delta(T)| <= Delta_y_max = tau R^2 / v^2 * J(L / R),
    J(theta) = \int_0^theta |sin phi| d phi = 2 floor(theta/pi) + 1 - cos(theta mod pi),

with equality for the bang-bang input u*(t) = tau sgn sin(Omega (T - t)). Proof: variation of
constants gives delta(T) = \int_0^T sin(Omega(T-t))/Omega u(t) dt; apply |u| <= tau (Hoelder).
Any trajectory ending beyond the bound must therefore exceed tau somewhere on [0,T]
(contradiction), i.e. it breaks alignment rigidity and is flagged. As R -> infinity the bound
tends to tau L^2 / (2 v^2) (tangent), and the curvature compression ratio is
rho(Delta) = 2 J(Delta) / Delta^2 <= 1 with Delta = L / R the curve deflection angle.

Superelevation enters through the residual tolerance. A verifier that uses the mapped bank
carries only the as-built uncertainty eps_e * e; a flat-road verifier must absorb the full
g e bias to keep its false-alarm rate, so tau_flat = tau_0 + g e >= tau_aashto = tau_0 + g eps_e e.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linprog

G = 9.81


def J(theta: np.ndarray | float) -> np.ndarray:
    theta = np.asarray(theta, dtype=float)
    k = np.floor(theta / np.pi)
    return 2.0 * k + 1.0 - np.cos(theta - k * np.pi)


def tau_crlb(sigma_pos: float, sigma_acc: float, rate_hz: float, window_s: float, z: float = 1.96) -> float:
    """Tolerance on the lateral-acceleration residual from the Cramer-Rao bound of a quadratic
    least-squares fit to N = rate*window white-noise position fixes (var(a) = 720 sigma^2/(N W^4))
    combined with N averaged accelerometer samples."""
    n = rate_hz * window_s
    var = 720.0 * sigma_pos ** 2 / (n * window_s ** 4) + sigma_acc ** 2 / n
    return z * float(np.sqrt(var))


def tau_effective(tau0: float, e: np.ndarray | float, eps_e: float = 0.15, flat: bool = False) -> np.ndarray:
    e = np.abs(np.asarray(e, dtype=float))
    return tau0 + G * (e if flat else eps_e * e)


def delta_y_max(R, e, v, L, tau0: float, eps_e: float = 0.15, flat: bool = False) -> np.ndarray:
    """Closed-form maximum stealthy lateral drift (m)."""
    R, v, L = (np.asarray(a, dtype=float) for a in (R, v, L))
    tau = tau_effective(tau0, e, eps_e, flat)
    theta = L / R
    with np.errstate(over="ignore", invalid="ignore"):
        val = tau * R ** 2 / v ** 2 * J(theta)
    tangent = tau * L ** 2 / (2.0 * v ** 2)
    return np.where(theta < 1e-6, tangent, val)


def compression_ratio(deflection: np.ndarray | float) -> np.ndarray:
    d = np.asarray(deflection, dtype=float)
    return np.where(d < 1e-9, 1.0, 2.0 * J(d) / np.maximum(d, 1e-12) ** 2)


def min_length_to_departure(R, e, v, tau0, d_dep: float = 1.0, eps_e: float = 0.15, flat: bool = False):
    """Smallest curve length an optimal stealthy spoofer needs to push the reported position
    d_dep metres laterally (lane-departure trigger)."""
    Ls = np.linspace(1.0, 20000.0, 200001)
    dy = delta_y_max(R, e, v, Ls, tau0, eps_e, flat)
    idx = np.argmax(dy >= d_dep)
    return float(Ls[idx]) if dy[idx] >= d_dep else float("inf")


def optimal_attack(R: float, v: float, L: float, tau: float, dt: float = 0.01):
    """Bang-bang optimal stealthy drift u*(t) = tau sgn sin(Omega (T - t)); returns t, delta, u."""
    T = L / v
    om = v / R
    t = np.arange(0.0, T + dt / 2, dt)
    u = tau * np.sign(np.sin(om * (T - t)))
    u[u == 0] = tau
    # exact discretisation of delta'' + om^2 delta = u under zero-order hold
    c, s = np.cos(om * dt), np.sin(om * dt)
    x = np.zeros((len(t), 2))
    for k in range(len(t) - 1):
        d0, v0 = x[k]
        if om * dt < 1e-9:
            x[k + 1] = [d0 + v0 * dt + 0.5 * u[k] * dt ** 2, v0 + u[k] * dt]
        else:
            dp = u[k] / om ** 2
            x[k + 1] = [dp + (d0 - dp) * c + v0 / om * s, -(d0 - dp) * om * s + v0 * c]
    return t, x[:, 0], u


def lp_max_drift(R: float, v: float, L: float, tau: float, n: int = 400) -> float:
    """Independent numerical solver: maximise delta(T) over piecewise-constant inputs |u| <= tau
    as a linear programme over the exact discretised dynamics. Converges to the closed form."""
    T = L / v
    om = v / R
    dt = T / n
    # delta(T) = sum_k g_k u_k with g_k = int over interval k of sin(om (T - t)) / om dt
    tk = np.arange(n) * dt
    if om < 1e-9:
        g = ((T - tk) ** 2 - (T - tk - dt) ** 2) / 2.0
    else:
        g = (np.cos(om * (T - tk - dt)) - np.cos(om * (T - tk))) / om ** 2
    res = linprog(-g, bounds=[(-tau, tau)] * n, method="highs")
    return float(-res.fun)
