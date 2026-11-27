"""Causal kinematic feature extraction shared by all detectors.

Every quantity at time t uses samples <= t only (streaming-safe).

Kinematic-alignment arms used by the verifier
--------------------------------------------
Let (s_g, d_g) be the GNSS/BSM position map-matched into the Frenet frame of the mapped alignment.
Proprioception + map predict three rigid "arms":
  yaw arm     theta' = omega_gyro - kappa(s) s',  d' = v sin(theta)
  lateral arm d'' = (a_y^IMU + g e(s_g)) - v^2 kappa(s_g) / (1 - kappa d)      (AASHTO coupling)
  speed arm   s' = v_wheel / (1 - kappa d)
The *compensated residuals* (reported minus predicted) remove genuine vehicle motion (including
real lane changes), leaving GNSS error, sensor/map mismatch and any spoofing. Over a
sliding window of H samples a least-squares quadratic is fitted to each residual (the CRLB-
efficient estimator used for tau_0 in Theorem 1); its curvature coefficient is the residual
acceleration (lateral arm), its slope the residual along-track speed (speed arm), and the fit RMS
exposes discontinuities. Integration constants are absorbed by the fit.
"""
from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

G = 9.81
DT = 0.1
W_SG = 21          # 2 s causal Savitzky-Golay window for reported kinematics
SCALES = (30, 60, 100)   # 3 s, 6 s, 10 s least-squares windows
H_REACH = 60       # reference window for tau_0 (6 s)
WARMUP = 100       # first 10 s are warm-up for every detector

RAW_KEYS = ["v_g", "w_g", "a_g", "al_g", "wheel", "gyro", "imu_ay", "imu_ax", "r_v", "r_w", "r_a_flat"]
CTX_KEYS = ["wheel", "gyro", "imu_ay", "imu_ax", "kappa", "e", "grade", "cent"]
# Arms fused by the verifier (fixed on development seed 7, never on reported seeds): yaw/lateral
# arm at 3/6/10 s, AASHTO lateral-acceleration arm (with superelevation), speed arm, and the
# station-anchored AASHTO bank and lane-curvature arms. Shorter-window duplicates (r_a, r_w,
# alon_*, rms_lat_*) are still computed for diagnostics but not fused (CRLB-dominated).
ARM_KEYS = ["alat_3", "alat_6", "alat_10", "aacc_6", "vlon_6", "r_e", "r_k"]


def _causal_poly_coeffs(w: int, order: int = 2) -> np.ndarray:
    tau = (np.arange(w) - (w - 1)) * DT
    V = np.vander(tau, order + 1, increasing=True)
    P = np.linalg.pinv(V)           # rows: c0, c1, c2 (value, slope, half-curvature at tau=0)
    return np.vstack([P[0], P[1], 2.0 * P[2]]), V


_C = _causal_poly_coeffs(W_SG)[0]
_LS = {h: _causal_poly_coeffs(h) for h in SCALES}


def causal_sg(x: np.ndarray) -> np.ndarray:
    """Returns (n, 3): smoothed value, 1st and 2nd derivative at the window end (causal)."""
    xp = np.r_[np.full(W_SG - 1, x[0]), x]
    return sliding_window_view(xp, W_SG) @ _C.T


def causal_ls(x: np.ndarray, h: int):
    """Sliding causal quadratic least squares over h samples: slope, acceleration, fit RMS."""
    C, V = _LS[h]
    xp = np.r_[np.full(h - 1, x[0]), x]
    win = sliding_window_view(xp, h)
    coef = win @ C.T
    fit = coef[:, :1] + coef[:, 1:2] * (V[:, 1][None]) + 0.5 * coef[:, 2:3] * (V[:, 2][None])
    rms = np.sqrt(np.mean((win - fit) ** 2, 1))
    return coef[:, 1], coef[:, 2], rms


def _cumtrapz(y):
    return np.r_[0.0, np.cumsum(0.5 * (y[1:] + y[:-1]) * DT)]


def trial_features(tr: dict, align, use_map_e: bool = True) -> dict[str, np.ndarray]:
    """use_map_e=False is the ablation that drops superelevation (e := 0) from the AASHTO arms."""
    gx, gy = tr["gnss"][:, 0], tr["gnss"][:, 1]
    X, Y = causal_sg(gx), causal_sg(gy)
    vx, vy, ax, ay = X[:, 1], Y[:, 1], X[:, 2], Y[:, 2]
    v_g = np.hypot(vx, vy)
    w_g = (vx * ay - vy * ax) / np.maximum(v_g ** 2, 0.25)
    a_g = v_g * w_g
    al_g = (vx * ax + vy * ay) / np.maximum(v_g, 0.5)
    psi_g = np.arctan2(vy, vx)

    wheel, gyro, imu_ay, imu_ax = tr["wheel"], tr["gyro"], tr["imu_ay"], tr["imu_ax"]
    s_g, d_g = align.match(tr["gnss"])
    kap = align.at(s_g, align.kappa)
    e_s = align.e_signed(s_g) * float(use_map_e)
    e_abs = align.at(s_g, align.e)
    grade = align.at(s_g, align.grade)
    fmax = align.at(s_g, align.f_max)
    D = causal_sg(d_g)

    f = {"v_g": v_g, "w_g": w_g, "a_g": a_g, "al_g": al_g, "wheel": wheel, "gyro": gyro,
         "imu_ay": imu_ay, "imu_ax": imu_ax, "kappa": kap, "e": e_s, "grade": grade,
         "cent": wheel ** 2 * kap}
    # instantaneous arms (2 s SG): speed, yaw, AASHTO lateral, longitudinal grade
    f["r_v"] = v_g - wheel
    f["r_w"] = w_g - gyro
    f["r_a"] = a_g - (imu_ay + G * e_s)                     # AASHTO: a_y = v^2/R - g e
    f["r_a_flat"] = a_g - imu_ay                             # flat-road assumption
    f["r_x"] = al_g - (imu_ax - G * grade)                   # longitudinal grade coupling

    # compensated Frenet residuals and multi-scale least-squares arms.
    # Yaw arm: heading relative to the alignment integrates gyro - kappa(s) s'; d' = v sin(theta).
    scale = 1.0 / np.maximum(1.0 - kap * D[:, 0], 0.5)
    theta = _cumtrapz(gyro - kap * wheel * scale)
    e_lat = d_g - _cumtrapz(wheel * np.sin(theta))
    # Lateral-acceleration arm with AASHTO superelevation: d'' = a_y + g e - v^2 kappa / (1 - kappa d)
    dd = (imu_ay + G * e_s) - wheel ** 2 * kap * scale
    e_acc = d_g - _cumtrapz(_cumtrapz(dd))
    # Speed arm: s' = v / (1 - kappa d)
    e_lon = s_g - _cumtrapz(wheel * scale)
    for h in SCALES:
        _, acc, rms = causal_ls(e_lat, h)
        f[f"alat_{h // 10}"] = acc
        f[f"rms_lat_{h // 10}"] = rms
        sl, acc, _ = causal_ls(e_lon, h)
        f[f"vlon_{h // 10}"] = sl
        f[f"alon_{h // 10}"] = acc
    f["aacc_6"] = causal_ls(e_acc, 60)[1]
    # station-anchored arms (depend on where the GNSS/BSM says the vehicle is on the alignment):
    # AASHTO bank arm a_y + g e(s) = v * omega, and lane-curvature arm omega = kappa(s) v / (1 - kappa d)
    box = np.ones(W_SG) / W_SG
    sm = lambda x: np.convolve(np.r_[np.full(W_SG - 1, x[0]), x], box, mode="valid")
    f["r_e"] = sm((imu_ay + G * e_s) - wheel * gyro)
    f["r_k"] = sm(gyro - kap * wheel * scale)
    f["e_lat"], f["e_lon"], f["e_acc"] = e_lat, e_lon, e_acc

    # AASHTO friction-envelope control barrier function h_f = g (e + f_max) - |a_y,reported|,
    # zeroing-CBF condition dh/dt + gamma h >= 0 evaluated on the reported trajectory
    h_f = G * (e_abs + fmax) - np.abs(a_g)
    gamma = 1.0
    cbf = np.r_[0.0, np.diff(h_f) / DT] + gamma * h_f
    f["cbf_fric"] = np.maximum(0.0, -cbf)
    # one-step reachable set (kinematic bicycle propagated with gyro yaw and wheel speed): the
    # reported position must lie within 0.5 a_max dt^2 of the dead-reckoned position
    a_max = G * (e_abs + fmax) + 0.8 * G
    P = np.column_stack([gx, gy])
    pred = P[:-1] + DT * np.column_stack([wheel[:-1] * np.cos(psi_g[:-1]), wheel[:-1] * np.sin(psi_g[:-1])])
    innov = np.r_[0.0, np.hypot(*(P[1:] - pred).T)]
    f["cbf_reach"] = np.maximum(0.0, innov - 0.5 * a_max * DT ** 2)
    f["s_g"], f["d_g"] = s_g, d_g
    return f
