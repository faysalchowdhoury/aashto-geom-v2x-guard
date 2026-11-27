"""Clean real NGSIM trajectories and cut them into fixed-length kinematic windows.

Steps (all on the real records, nothing generated):
* drop exact duplicate (vehicle_id, frame_id) rows (the Socrata copy contains duplicates);
* feet -> metres; State-Plane Global_X/Y -> UTM (zone 11N for US-101, 10N for I-80);
* Savitzky-Golay smoothing of Local_Y / Local_X (NGSIM video-tracking noise is well documented,
  Punzo et al. 2011) and finite-difference velocities/accelerations;
* windows of ``win_s`` seconds with ``stride_s`` stride, only vehicles with gap-free frames.

Each window stores the longitudinal speed profile v(t), longitudinal acceleration, and the
lateral position d(t) relative to the centre of the lane the vehicle occupies at window start
(lane changes are kept: they are real benign lateral manoeuvres).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import Transformer
from scipy.signal import savgol_filter

FT = 0.3048
DT = 0.1
LANE_W = 12 * FT  # NGSIM lanes are 12 ft wide
EPSG = {"us-101": 2229, "i-80": 2227}
UTM = {"us-101": 32611, "i-80": 32610}
SG_WIN, SG_ORD = 21, 3


def load(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    n0 = len(df)
    df = df.drop_duplicates(["vehicle_id", "frame_id"]).sort_values(["vehicle_id", "frame_id"])
    df.attrs["n_raw"], df.attrs["n_dedup"] = n0, len(df)
    loc = df.location.iloc[0]
    tr = Transformer.from_crs(EPSG[loc], UTM[loc], always_xy=True)
    # State plane in US survey feet; pyproj handles the unit via the CRS definition
    df["utm_x"], df["utm_y"] = tr.transform(df.global_x.to_numpy(), df.global_y.to_numpy())
    for c in ("local_x", "local_y", "v_vel", "v_acc", "v_length", "v_width"):
        df[c] = df[c] * FT
    return df


def vehicle_kinematics(g: pd.DataFrame) -> pd.DataFrame:
    g = g.copy()
    y = g.local_y.to_numpy()
    x = g.local_x.to_numpy()
    g["y_s"] = savgol_filter(y, SG_WIN, SG_ORD)
    g["x_s"] = savgol_filter(x, SG_WIN, SG_ORD)
    g["v_fd"] = savgol_filter(y, SG_WIN, SG_ORD, deriv=1, delta=DT)
    g["a_fd"] = savgol_filter(y, SG_WIN, SG_ORD, deriv=2, delta=DT)
    g["vx_fd"] = savgol_filter(x, SG_WIN, SG_ORD, deriv=1, delta=DT)
    g["v_raw_fd"] = np.gradient(y, DT)
    return g


def make_windows(df: pd.DataFrame, win_s: float = 20.0, stride_s: float = 10.0) -> list[dict]:
    loc = df.location.iloc[0]
    n, st = int(round(win_s / DT)), int(round(stride_s / DT))
    out = []
    for vid, g in df.groupby("vehicle_id"):
        if len(g) < max(n, SG_WIN + 2):
            continue
        f = g.frame_id.to_numpy()
        if np.any(np.diff(f) != 1):
            continue
        k = vehicle_kinematics(g)
        for i0 in range(0, len(k) - n + 1, st):
            w = k.iloc[i0:i0 + n]
            v = w.v_fd.to_numpy()
            if v.min() < 1.0:  # stop-and-go standstill: no lateral dynamics, skip
                continue
            lane0 = int(w.lane_id.iloc[0])
            d = w.x_s.to_numpy() - (lane0 - 0.5) * LANE_W
            out.append({"location": loc, "vehicle_id": int(vid), "frame0": int(w.frame_id.iloc[0]),
                        "lane0": lane0, "v_class": int(w.v_class.iloc[0]),
                        "v": v.astype(np.float32), "a_long": w.a_fd.to_numpy().astype(np.float32),
                        "d": d.astype(np.float32),
                        "utm_x": w.utm_x.to_numpy(), "utm_y": w.utm_y.to_numpy()})
    return out


def gate0_velocity_sanity(df: pd.DataFrame) -> dict:
    """Finite-difference sanity: smoothed FD speed vs. reported v_vel, raw-FD noise level,
    fraction of physically implausible accelerations (|a| > 0.8 g)."""
    ks = [vehicle_kinematics(g) for _, g in df.groupby("vehicle_id") if len(g) > SG_WIN + 2]
    k = pd.concat(ks)
    diff = (k.v_fd - k.v_vel).to_numpy()
    lat = k.vx_fd.to_numpy()
    return {
        "n_rows": int(len(k)),
        "speed_fd_vs_reported_median_abs_mps": float(np.median(np.abs(diff))),
        "speed_fd_vs_reported_p95_abs_mps": float(np.quantile(np.abs(diff), 0.95)),
        "speed_fd_vs_reported_corr": float(np.corrcoef(k.v_fd, k.v_vel)[0, 1]),
        "raw_fd_speed_std_minus_smoothed_mps": float(np.std(k.v_raw_fd - k.v_fd)),
        "frac_abs_long_acc_gt_0p8g_smoothed": float(np.mean(np.abs(k.a_fd) > 0.8 * 9.81)),
        "lateral_velocity_p99_abs_mps": float(np.quantile(np.abs(lat), 0.99)),
        "mean_speed_mps": float(k.v_fd.mean()),
    }
