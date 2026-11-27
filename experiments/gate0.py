"""Gate 0 feasibility checks (must pass before any experiment runs).

G0.1  Coordinate projection: State Plane (ft) -> UTM, compared with an independent two-step path
      (State Plane -> WGS84 -> UTM); NGSIM along-track scale (Local_Y vs projected global path);
      NGSIM vehicles map-matched onto the real OSM freeway centreline.
G0.2  Curvature R(s): spline curvature vs. independent three-point circumradius on raw OSM nodes,
      and sensitivity to the smoothing penalty (x0.5 / x2).
G0.3  Finite-difference sanity of longitudinal / lateral velocities on real NGSIM records.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import Transformer

from data_pipeline.alignment import CORRIDORS, build_chains, spline_curvature
from data_pipeline.ngsim_prep import EPSG, UTM, gate0_velocity_sanity, load
from experiments.scenario import load_alignments


def circumradius(p):
    a = np.hypot(*(p[1:-1] - p[:-2]).T)
    b = np.hypot(*(p[2:] - p[1:-1]).T)
    c = np.hypot(*(p[2:] - p[:-2]).T)
    cross = np.abs((p[1:-1, 0] - p[:-2, 0]) * (p[2:, 1] - p[:-2, 1]) - (p[1:-1, 1] - p[:-2, 1]) * (p[2:, 0] - p[:-2, 0]))
    return a * b * c / np.maximum(2 * cross, 1e-9), np.minimum(a, b)


def g01(df: pd.DataFrame, aligns) -> dict:
    loc = df.location.iloc[0]
    direct = df[["utm_x", "utm_y"]].to_numpy()
    t1 = Transformer.from_crs(EPSG[loc], 4326, always_xy=True)
    t2 = Transformer.from_crs(4326, UTM[loc], always_xy=True)
    lon, lat = t1.transform(df.global_x.to_numpy(), df.global_y.to_numpy())
    two = np.column_stack(t2.transform(lon, lat))
    rt_err = np.hypot(*(direct - two).T)
    # along-track scale: per-vehicle projected path length vs Local_Y travel
    ratios = []
    for _, g in df.groupby("vehicle_id"):
        if len(g) < 100:
            continue
        p = g[["utm_x", "utm_y"]].to_numpy()
        ly = g.local_y.to_numpy()
        if ly[-1] - ly[0] < 50:
            continue
        ratios.append(np.hypot(*(p[-1] - p[0])) / (ly[-1] - ly[0]))
    ratios = np.array(ratios)
    # map matching onto the OSM motorway chain that the vehicles follow
    pts = direct[::50]
    best = None
    for (cor, ch), a in aligns.items():
        if cor != loc or a.hw != "motorway":
            continue
        dist, _ = a.tree.query(pts)
        med = float(np.median(dist))
        if best is None or med < best[0]:
            best = (med, ch, a)
    _, ch, a = best
    s, d = a.match(pts)
    on = np.abs(d) < 40
    return {
        "projection_direct_vs_two_step_max_m": float(rt_err.max()),
        "alongtrack_scale_ratio_median": float(np.median(ratios)),
        "alongtrack_scale_ratio_iqr": [float(np.quantile(ratios, 0.25)), float(np.quantile(ratios, 0.75))],
        "osm_chain_matched": int(ch),
        "osm_lateral_offset_median_abs_m": float(np.median(np.abs(d[on]))),
        "osm_lateral_offset_p95_abs_m": float(np.quantile(np.abs(d[on]), 0.95)),
        "frac_points_within_40m_of_centreline": float(on.mean()),
        "ngsim_site_R_min_m": float(1 / np.abs(a.at(s[on], a.kappa)).max()),
        "ngsim_site_R_median_m": float(1 / np.median(np.abs(a.at(s[on], a.kappa)))),
    }


def g02(name: str, raw: Path) -> dict:
    cfg = CORRIDORS[name]
    to_utm = Transformer.from_crs(4326, cfg["utm"], always_xy=True)
    chains = build_chains(raw / f"osm_{name}.json", cfg["ref"])
    rel, sens = [], []
    for ch in chains:
        ll = np.asarray(ch["lonlat"])
        xy = np.column_stack(to_utm.transform(ll[:, 0], ll[:, 1]))
        if len(xy) < 5 or np.hypot(*np.diff(xy, axis=0).T).sum() < 150:
            continue
        s, x, y, _, k = spline_curvature(xy)
        _, _, _, _, k_lo = spline_curvature(xy, lam=1.0e3)
        _, _, _, _, k_hi = spline_curvature(xy, lam=4.0e3)
        Rc, seglen = circumradius(xy)
        # station of each interior raw node
        s_raw = np.r_[0.0, np.cumsum(np.hypot(*np.diff(xy, axis=0).T))][1:-1]
        Rs = 1 / np.maximum(np.abs(np.interp(s_raw, s, k)), 1e-6)
        m = (Rc > 150) & (Rc < 1500) & (Rs > 150) & (Rs < 1500) & (seglen > 10) & (s_raw > 30) & (s_raw < s[-1] - 30)
        rel.extend(list(np.abs(Rs[m] - Rc[m]) / Rc[m]))
        band = (np.abs(k) > 1 / 1500) & (np.abs(k) < 1 / 150)
        if band.any():
            sens.extend(list(np.abs(k_lo[band] - k_hi[band]) / np.abs(k[band])))
    rel, sens = np.array(rel), np.array(sens)
    return {"n_nodes_compared": int(len(rel)),
            "spline_vs_circumradius_median_rel_err": float(np.median(rel)),
            "spline_vs_circumradius_p75_rel_err": float(np.quantile(rel, 0.75)),
            "smoothing_sensitivity_median_rel": float(np.median(sens)),
            "smoothing_sensitivity_p90_rel": float(np.quantile(sens, 0.9))}


def main():
    raw, proc = Path("data/raw"), Path("data/processed")
    aligns = load_alignments(proc)
    rep = {}
    for f in sorted(raw.glob("ngsim_*.csv")):
        df = load(f)
        loc = df.location.iloc[0]
        rep[loc] = {"dedup": {"raw_rows": df.attrs["n_raw"], "unique_rows": df.attrs["n_dedup"]},
                    "G0.1_projection": g01(df, aligns),
                    "G0.3_finite_difference": gate0_velocity_sanity(df)}
        rep[loc]["G0.2_curvature"] = g02(loc, raw)
    checks = {}
    for loc, r in rep.items():
        p, c, fd = r["G0.1_projection"], r["G0.2_curvature"], r["G0.3_finite_difference"]
        checks[loc] = {
            "projection_consistent(<1cm)": p["projection_direct_vs_two_step_max_m"] < 0.01,
            "alongtrack_scale_within_3pct": abs(p["alongtrack_scale_ratio_median"] - 1) < 0.03,
            "on_osm_corridor(>95%)": p["frac_points_within_40m_of_centreline"] > 0.95,
            "curvature_median_rel_err<25%": c["spline_vs_circumradius_median_rel_err"] < 0.25,
            "fd_speed_median_abs<0.5mps": fd["speed_fd_vs_reported_median_abs_mps"] < 0.5,
            "fd_speed_corr>0.95": fd["speed_fd_vs_reported_corr"] > 0.95,
            "implausible_acc<1pct": fd["frac_abs_long_acc_gt_0p8g_smoothed"] < 0.01,
        }
    rep["checks"] = checks
    rep["PASS"] = all(all(v.values()) for v in checks.values())
    Path("artifacts").mkdir(exist_ok=True)
    Path("artifacts/gate0_report.json").write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
