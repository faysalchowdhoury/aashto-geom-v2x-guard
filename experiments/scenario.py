"""Trial construction: real NGSIM kinematics on real OSM/3DEP alignments + sensor/attack models.

What is real and what is modelled (stated identically in README and paper):
* REAL: vehicle speed profiles v(t), longitudinal accelerations, lateral positions d(t) and lane
  changes (NGSIM US-101 / I-80); horizontal alignment kappa(s) (OSM), grade G(s) (USGS 3DEP).
* DESIGN-DERIVED: superelevation e(s) and side-friction f_max (AASHTO Green Book).
* MODELLED: inertial / wheel-speed / GNSS measurement errors (no public NGSIM IMU or raw GNSS
  exists), as-built bank deviation, body roll, and all spoofing attacks (injected).

A trial places a real 20 s NGSIM window on a real alignment stretch (``kinematic transplant``):
the vehicle's real station progress s(t) = s0 + int v dt and its real lateral offset d(t) are
mapped to world coordinates through the alignment's Frenet frame. Only placements that are
physically admissible under AASHTO (v^2 |kappa| <= g (e + f_max) along the stretch) are kept.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

G = 9.81
DT = 0.1
STRATA = {"tight": (150.0, 300.0), "moderate": (300.0, 800.0), "tangent": (1000.0, np.inf)}
ATTACKS = ("jump", "ramp", "stealth_opt", "fusionripper", "station_drift")
DEPARTURE_M = 1.0

# Sensor-error model (documented assumptions; consumer automotive grade)
SENSOR = dict(gnss_gm_sigma=0.6, gnss_gm_tau=20.0, gnss_white=0.25,
              acc_white=0.02, acc_bias=0.01, gyro_white=0.002, gyro_bias=0.001,
              wheel_scale=0.003, wheel_white=0.03, e_rel_sigma=0.15, grade_sigma=0.005,
              roll_grad_deg_per_g=(3.0, 6.0))


@dataclass
class Alignment:
    corridor: str
    chain: int
    hw: str
    s: np.ndarray
    x: np.ndarray
    y: np.ndarray
    heading: np.ndarray
    kappa: np.ndarray
    e: np.ndarray          # unsigned design superelevation
    grade: np.ndarray
    f_max: np.ndarray
    tree: cKDTree = field(repr=False, default=None)

    def __post_init__(self):
        self.tree = cKDTree(np.column_stack([self.x, self.y]))

    def at(self, s, arr):
        return np.interp(s, self.s, arr)

    def frame(self, s):
        h = np.interp(s, self.s, np.unwrap(self.heading))
        return (np.column_stack([np.interp(s, self.s, self.x), np.interp(s, self.s, self.y)]),
                np.column_stack([np.cos(h), np.sin(h)]), np.column_stack([-np.sin(h), np.cos(h)]))

    def e_signed(self, s):
        """Bank toward the curve centre, expressed in the left-normal convention."""
        return np.interp(s, self.s, self.e * np.sign(self.kappa))

    def match(self, pts: np.ndarray):
        """Map-match world points to (s, d) by nearest station + projection on the tangent."""
        _, i = self.tree.query(pts)
        p0 = np.column_stack([self.x[i], self.y[i]])
        t = np.column_stack([np.cos(self.heading[i]), np.sin(self.heading[i])])
        n = np.column_stack([-t[:, 1], t[:, 0]])
        dv = pts - p0
        return self.s[i] + np.sum(dv * t, 1), np.sum(dv * n, 1)


def load_alignments(proc: Path) -> dict[tuple[str, int], Alignment]:
    out = {}
    for f in sorted(proc.glob("alignment_*.csv")):
        geo = pd.read_csv(f)
        for (cor, ch), g in geo.groupby(["corridor", "chain"]):
            g = g.sort_values("s")
            out[(cor, int(ch))] = Alignment(cor, int(ch), g.hw.iloc[0], g.s.to_numpy(), g.x.to_numpy(),
                                            g.y.to_numpy(), g.heading.to_numpy(), g.kappa.to_numpy(),
                                            g.e.to_numpy(), g.grade.fillna(0.0).to_numpy(),
                                            g.f_max.to_numpy())
    return out


def stratum_of(r_min: float) -> str | None:
    for k, (lo, hi) in STRATA.items():
        if lo <= r_min < hi:
            return k
    return None


def place(window: dict, aligns: dict, stratum: str, rng: np.random.Generator, tries: int = 400):
    """Find an AASHTO-admissible placement of a real window on a real alignment in ``stratum``."""
    dist = float(np.sum(window["v"]) * DT)
    keys = [k for k, a in aligns.items() if a.s[-1] > dist + 20]
    if not keys:
        return None
    for _ in range(tries):
        a = aligns[keys[rng.integers(len(keys))]]
        s0 = rng.uniform(0.0, a.s[-1] - dist - 10.0)
        s = s0 + np.r_[0.0, np.cumsum(window["v"][:-1]) * DT]
        k = np.abs(a.at(s, a.kappa))
        rmin = 1.0 / max(k.max(), 1e-6)
        if stratum_of(rmin) != stratum:
            continue
        if np.any(window["v"] ** 2 * k > G * (a.at(s, a.e) + a.at(s, a.f_max))):
            continue
        return a, s0, rmin
    return None


def _gauss_markov(n, sigma, tau, rng):
    phi = np.exp(-DT / tau)
    w = rng.normal(0.0, sigma * np.sqrt(1 - phi ** 2), size=(n, 2))
    x = np.zeros((n, 2))
    x[0] = rng.normal(0.0, sigma, 2)
    for k in range(1, n):
        x[k] = phi * x[k - 1] + w[k]
    return x


def _deriv(x):
    return np.gradient(x, DT, axis=0)


def attack_profile(kind: str, t: np.ndarray, t_a: float, a: Alignment, s_true: np.ndarray,
                   v: np.ndarray, rng: np.random.Generator, tau_ref: float):
    """Return lateral delta(t), along-track sigma(t) spoof offsets and parameters."""
    n = len(t)
    delta, sig = np.zeros(n), np.zeros(n)
    m = t >= t_a
    tt = t[m] - t_a
    sign = rng.choice([-1.0, 1.0])
    prm = {}
    if kind == "jump":
        A = rng.uniform(1.5, 4.0)
        delta[m] = sign * A
        sig[m] = rng.uniform(-2.0, 2.0)
        prm = {"amp_m": A}
    elif kind == "ramp":
        rate = rng.uniform(0.05, 0.30)
        delta[m] = sign * rate * tt
        prm = {"rate_mps": rate}
    elif kind == "fusionripper":
        beta = rng.uniform(0.15, 0.45)
        d0 = rng.uniform(0.05, 0.2)
        delta[m] = sign * np.minimum(d0 * (np.exp(beta * tt) - 1.0), 4.0)
        prm = {"beta": beta, "d0": d0}
    elif kind == "station_drift":
        # along-track slow drift: the reported station slides along the alignment so that the
        # map attributes looked up for it (kappa, e, G) no longer match the vehicle's true
        # location (map-lookup poisoning). No lateral component.
        rate = rng.uniform(0.3, 1.5)
        sig[m] = sign * rate * tt
        prm = {"rate_mps": rate}
    elif kind == "stealth_opt":
        # theory-optimal bang-bang drift with residual budget k * tau_ref (Theorem 1)
        kscale = rng.choice([0.5, 1.0, 2.0])
        tau = kscale * tau_ref
        kap = np.abs(a.at(s_true[m], a.kappa))
        om = np.maximum(v[m] * kap, 1e-6)
        T = tt[-1] if len(tt) else 0.0
        om_bar = float(np.mean(om)) if len(om) else 0.0
        u = tau * np.sign(np.sin(om_bar * (T - tt)))
        u[u == 0] = tau
        dd, vv = 0.0, 0.0
        out = np.zeros(len(tt))
        for k in range(len(tt)):
            out[k] = dd
            acc = u[k] - om[k] ** 2 * dd
            vv += acc * DT
            dd += vv * DT
        delta[m] = sign * out
        # speed-arm best response: sigma-dot = v kappa delta / (1 - kappa delta)
        ks = a.at(s_true, a.kappa)
        sig = np.cumsum(v * ks * delta / (1 - ks * delta)) * DT
        prm = {"tau_scale": float(kscale), "tau": float(tau)}
    return delta, sig, prm


def build_trial(window: dict, a: Alignment, s0: float, rng: np.random.Generator,
                attack: str | None, tau_ref: float) -> dict:
    v_true = window["v"].astype(float)
    n = len(v_true)
    t = np.arange(n) * DT
    s = s0 + np.r_[0.0, np.cumsum(v_true[:-1]) * DT]
    d = window["d"].astype(float)
    c, tan, nor = a.frame(s)
    P = c + nor * d[:, None]

    # true kinematics of the real path
    vel = _deriv(P)
    acc = _deriv(vel)
    speed = np.hypot(vel[:, 0], vel[:, 1])
    yaw_rate = (vel[:, 0] * acc[:, 1] - vel[:, 1] * acc[:, 0]) / np.maximum(speed ** 2, 1e-3)
    a_lat = speed * yaw_rate
    a_lon = np.sum(vel * acc, 1) / np.maximum(speed, 1e-3)

    # as-built roadway (unknown to the verifier) and body roll
    e_true = a.e_signed(s) * (1.0 + SENSOR["e_rel_sigma"] * rng.standard_normal())
    g_true = a.at(s, a.grade) + SENSOR["grade_sigma"] * rng.standard_normal()
    roll_grad = np.deg2rad(rng.uniform(*SENSOR["roll_grad_deg_per_g"])) / G
    roll = roll_grad * a_lat

    # proprioceptive sensors (specific force on a banked, graded road)
    # outward body roll tilts the lateral axis upward: +g sin(roll) adds to the reading
    imu_ay = a_lat - G * e_true + G * roll + SENSOR["acc_bias"] * rng.standard_normal() \
        + SENSOR["acc_white"] * rng.standard_normal(n)
    imu_ax = a_lon + G * g_true + SENSOR["acc_bias"] * rng.standard_normal() \
        + SENSOR["acc_white"] * rng.standard_normal(n)
    gyro = yaw_rate + SENSOR["gyro_bias"] * rng.standard_normal() + SENSOR["gyro_white"] * rng.standard_normal(n)
    wheel = speed * (1 + SENSOR["wheel_scale"] * rng.standard_normal()) + SENSOR["wheel_white"] * rng.standard_normal(n)

    # GNSS / BSM reported position
    gnss = P + _gauss_markov(n, SENSOR["gnss_gm_sigma"], SENSOR["gnss_gm_tau"], rng) \
        + SENSOR["gnss_white"] * rng.standard_normal((n, 2))
    t_a, delta, prm = np.inf, np.zeros(n), {}
    if attack is not None:
        t_a = float(rng.uniform(12.0, 20.0))
        delta, sig, prm = attack_profile(attack, t, t_a, a, s, v_true, rng, tau_ref)
        gnss = gnss + nor * delta[:, None] + tan * sig[:, None]
    dep = np.nonzero(np.abs(delta) >= DEPARTURE_M)[0]
    return {"t": t, "gnss": gnss, "imu_ay": imu_ay, "imu_ax": imu_ax, "gyro": gyro, "wheel": wheel,
            "align": (a.corridor, a.chain), "s_true": s, "P_true": P, "d_true": d, "delta": delta,
            "attack": attack or "clean", "t_attack": t_a, "attack_params": prm,
            "t_departure": float(t[dep[0]]) if len(dep) else np.inf,
            "R_min": 1.0 / max(np.abs(a.at(s, a.kappa)).max(), 1e-6),
            "e_med": float(np.median(np.abs(a.at(s, a.e)))), "v_mean": float(v_true.mean()),
            "dist": float(s[-1] - s[0]), "location": window["location"], "vehicle_id": window["vehicle_id"]}
