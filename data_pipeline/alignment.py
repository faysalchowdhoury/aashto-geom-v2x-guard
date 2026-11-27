"""Real roadway alignment extraction for the NGSIM US-101 / I-80 corridors.

Pipeline
--------
1. OpenStreetMap (Overpass API): every ``highway=motorway`` way whose ``ref`` carries the corridor
   route, plus every ``highway=motorway_link`` (interchange ramps) inside the corridor bbox.
2. Ways are merged into directed chains by node connectivity, projected to UTM
   (zone 11N for US-101, zone 10N for I-80), resampled at 2 m and fitted with a penalised
   smoothing spline x(s), y(s). Signed curvature kappa(s) and radius R(s)=1/|kappa(s)|
   are taken from the spline derivatives.
3. USGS 3DEP elevations (seamless DEM, one ImageServer GeoTIFF export per corridor) are
   sampled bilinearly every 20 m along each chain; grade G(s) = dz/ds after robust smoothing.
4. Superelevation e(s) is NOT published in OSM/3DEP/HPMS for these segments. It is derived
   from the AASHTO Green Book distribution Method 1 (e proportional to 1/R) with e_max=0.08,
   flagged ``e_source = 'AASHTO_method1_design'`` everywhere it is used.
5. AASHTO stopping sight distance (SSD) and available horizontal sight distance for an
   assumed lateral clearance are computed station by station.
"""
from __future__ import annotations

import json
import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from pyproj import Transformer
from PIL import Image
from scipy.interpolate import RegularGridInterpolator, make_smoothing_spline
from scipy.ndimage import median_filter, uniform_filter1d

from data_pipeline.provenance import record, sha256_file

OVERPASS = "https://overpass-api.de/api/interpreter"
DEM_EXPORT = "https://elevation.nationalmap.gov/arcgis/rest/services/3DEPElevation/ImageServer/exportImage"
G = 9.81

CORRIDORS = {
    # bbox: (south, west, north, east); covers the NGSIM study area +/- several km of freeway
    "us-101": {"bbox": (34.115, -118.395, 34.160, -118.335), "ref": "101", "utm": 32611},
    "i-80": {"bbox": (37.815, -122.315, 37.870, -122.285), "ref": "80", "utm": 32610},
}

# AASHTO Green Book side-friction factors for high-speed design (f_max vs design speed, km/h)
F_MAX_TABLE = {30: 0.20, 40: 0.18, 50: 0.16, 60: 0.15, 70: 0.15, 80: 0.14, 90: 0.13,
               100: 0.12, 110: 0.11, 120: 0.09, 130: 0.08}
E_MAX = 0.08


def f_max(v_kmh: float | np.ndarray) -> np.ndarray:
    ks = np.array(sorted(F_MAX_TABLE))
    return np.interp(v_kmh, ks, [F_MAX_TABLE[k] for k in ks])


def design_speed_kmh(highway: str) -> float:
    return 105.0 if highway == "motorway" else 60.0


def r_min(v_kmh: float, e_max: float = E_MAX) -> float:
    """AASHTO minimum radius R_min = V^2 / (127 (e_max + f_max))."""
    return v_kmh ** 2 / (127.0 * (e_max + float(f_max(v_kmh))))


def superelevation_method1(R: np.ndarray, v_kmh: float, e_max: float = E_MAX) -> np.ndarray:
    """AASHTO distribution Method 1: e varies linearly with 1/R from 0 to e_max at R_min.
    Values below the 2 % normal-crown rate are set to 0 (crowned tangent section)."""
    e = e_max * r_min(v_kmh, e_max) / np.maximum(R, 1.0)
    e = np.minimum(e, e_max)
    return np.where(e < 0.02, 0.0, e)


def ssd_aashto(v_kmh: np.ndarray, grade: np.ndarray, t_pr: float = 2.5, a: float = 3.4) -> np.ndarray:
    """AASHTO stopping sight distance on grade (Green Book Eq. 3-5), metres. grade as fraction,
    downgrade negative."""
    return 0.278 * v_kmh * t_pr + v_kmh ** 2 / (254.0 * (a / G + grade))


def available_hsd(R: np.ndarray, hso: float = 6.0) -> np.ndarray:
    """Sight distance available on a horizontal curve with sight-line offset HSO (m),
    inverting HSO = R (1 - cos(28.65 S / R)). Tangent -> inf."""
    ratio = np.clip((R - hso) / R, -1.0, 1.0)
    return np.where(R > 5000, np.inf, R / 28.65 * np.degrees(np.arccos(ratio)))


# ----------------------------------------------------------------------------- OSM

def fetch_osm(name: str, raw_dir: Path) -> Path:
    s, w, n, e = CORRIDORS[name]["bbox"]
    q = (f'[out:json][timeout:180];(way["highway"~"^(motorway|motorway_link)$"]({s},{w},{n},{e}););'
         "out body geom;")
    out = raw_dir / f"osm_{name}.json"
    if not out.exists():
        for attempt in range(6):
            try:
                r = requests.post(OVERPASS, data={"data": q}, timeout=300,
                                  headers={"User-Agent": "aashto-geom-v2x-guard research pipeline"})
                r.raise_for_status()
                out.write_bytes(r.content)
                break
            except requests.RequestException:
                time.sleep(15 * (attempt + 1))
        else:
            raise RuntimeError("Overpass failed")
    record(f"osm_{name}", {
        "description": f"OpenStreetMap motorway + motorway_link ways, {name} corridor",
        "endpoint": OVERPASS, "overpass_ql": q,
        "bbox_south_west_north_east": [s, w, n, e],
        "license": "ODbL 1.0 (c) OpenStreetMap contributors",
        "file": out.as_posix(), "sha256": sha256_file(out)})
    return out


def build_chains(osm_json: Path, ref: str) -> list[dict]:
    els = json.loads(osm_json.read_text())["elements"]
    ways = []
    for el in els:
        tags = el.get("tags", {})
        hw = tags.get("highway")
        if hw == "motorway" and ref not in tags.get("ref", ""):
            continue
        ways.append({"id": el["id"], "nodes": el["nodes"], "hw": hw, "ref": tags.get("ref", ""),
                     "geom": [(p["lon"], p["lat"]) for p in el["geometry"]]})
    starts = defaultdict(list)
    for w in ways:
        starts[w["nodes"][0]].append(w)
    has_pred = {w2["id"] for w in ways for w2 in starts.get(w["nodes"][-1], []) if w2["hw"] == w["hw"]}
    used, chains = set(), []
    for w in ways:
        if w["id"] in used or w["id"] in has_pred:
            continue
        chain, cur = [w], w
        used.add(w["id"])
        while True:
            nxt = [c for c in starts.get(cur["nodes"][-1], []) if c["hw"] == cur["hw"] and c["id"] not in used]
            if not nxt:
                break
            cur = nxt[0]
            used.add(cur["id"])
            chain.append(cur)
        geom = list(chain[0]["geom"])
        for c in chain[1:]:
            geom.extend(c["geom"][1:])
        chains.append({"way_ids": [c["id"] for c in chain], "hw": chain[0]["hw"],
                       "ref": chain[0]["ref"], "lonlat": geom})
    # leftover cycles
    for w in ways:
        if w["id"] not in used:
            chains.append({"way_ids": [w["id"]], "hw": w["hw"], "ref": w["ref"], "lonlat": w["geom"]})
    return chains


def spline_curvature(xy: np.ndarray, ds: float = 2.0, lam: float | None = None):
    """Resample polyline at ds and fit smoothing splines x(s), y(s); return s, x, y, heading, kappa."""
    seg = np.hypot(*np.diff(xy, axis=0).T)
    keep = np.r_[True, seg > 0.05]
    xy = xy[keep]
    s_raw = np.r_[0.0, np.cumsum(np.hypot(*np.diff(xy, axis=0).T))]
    s = np.arange(0.0, s_raw[-1], ds)
    x = np.interp(s, s_raw, xy[:, 0])
    y = np.interp(s, s_raw, xy[:, 1])
    lam = lam if lam is not None else 2.0e3
    sx = make_smoothing_spline(s, x, lam=lam)
    sy = make_smoothing_spline(s, y, lam=lam)
    x1, y1 = sx.derivative(1)(s), sy.derivative(1)(s)
    x2, y2 = sx.derivative(2)(s), sy.derivative(2)(s)
    kappa = (x1 * y2 - y1 * x2) / np.power(x1 ** 2 + y1 ** 2, 1.5)
    return s, sx(s), sy(s), np.arctan2(y1, x1), kappa


# ----------------------------------------------------------------------------- 3DEP

def fetch_dem(name: str, raw_dir: Path, size=(2000, 1500)) -> tuple[np.ndarray, tuple]:
    """One GeoTIFF export of the USGS 3DEP seamless DEM (best available: 1 m lidar where present,
    else 1/3 arc-second) over the corridor bbox, EPSG:4326 grid, bilinear resampling."""
    s, w, n, e = CORRIDORS[name]["bbox"]
    out = raw_dir / f"3dep_{name}.tif"
    params = {"bbox": f"{w},{s},{e},{n}", "bboxSR": 4326, "imageSR": 4326,
              "size": f"{size[0]},{size[1]}", "format": "tiff", "pixelType": "F32",
              "interpolation": "RSP_BilinearInterpolation", "noData": -9999, "f": "image"}
    if not out.exists():
        for attempt in range(6):
            try:
                r = requests.get(DEM_EXPORT, params=params, timeout=600)
                r.raise_for_status()
                out.write_bytes(r.content)
                break
            except requests.RequestException:
                time.sleep(15 * (attempt + 1))
        else:
            raise RuntimeError("3DEP export failed")
    z = np.array(Image.open(out), dtype=float)
    z[z < -1000] = np.nan
    record(f"usgs_3dep_{name}", {
        "description": f"USGS 3DEP seamless DEM GeoTIFF export over the {name} corridor bbox",
        "endpoint": DEM_EXPORT, "params": params,
        "url": requests.Request("GET", DEM_EXPORT, params=params).prepare().url,
        "grid_shape_rows_cols": list(z.shape), "nodata_fraction": float(np.isnan(z).mean()),
        "file": out.as_posix(), "sha256": sha256_file(out)})
    return z, (s, w, n, e)


def sample_dem(z: np.ndarray, bbox: tuple, lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    s, w, n, e = bbox
    rows, cols = z.shape
    lat_c = n - (np.arange(rows) + 0.5) * (n - s) / rows
    lon_c = w + (np.arange(cols) + 0.5) * (e - w) / cols
    f = RegularGridInterpolator((lat_c[::-1], lon_c), z[::-1], bounds_error=False, fill_value=np.nan)
    return f(np.column_stack([lat, lon]))


# ----------------------------------------------------------------------------- driver

def process(name: str, raw_dir: Path, out_dir: Path, elev_step: float = 20.0,
            min_len: float = 120.0) -> pd.DataFrame:
    cfg = CORRIDORS[name]
    osm = fetch_osm(name, raw_dir)
    chains = build_chains(osm, cfg["ref"])
    to_utm = Transformer.from_crs(4326, cfg["utm"], always_xy=True)
    to_ll = Transformer.from_crs(cfg["utm"], 4326, always_xy=True)
    rows = []
    elev_pts, elev_idx = [], []
    for ci, ch in enumerate(chains):
        ll = np.asarray(ch["lonlat"])
        xy = np.column_stack(to_utm.transform(ll[:, 0], ll[:, 1]))
        if np.hypot(*np.diff(xy, axis=0).T).sum() < min_len or len(xy) < 3:
            continue
        s, x, y, hdg, kap = spline_curvature(xy)
        vd = design_speed_kmh(ch["hw"])
        df = pd.DataFrame({"corridor": name, "chain": ci, "hw": ch["hw"], "ref": ch["ref"],
                           "s": s, "x": x, "y": y, "heading": hdg, "kappa": kap,
                           "v_design_kmh": vd})
        rows.append(df)
        se = np.arange(0.0, s[-1] + 1e-9, elev_step)
        lon, lat = to_ll.transform(np.interp(se, s, x), np.interp(se, s, y))
        elev_pts.append(np.column_stack([lon, lat]))
        elev_idx.append((ci, se))
    geo = pd.concat(rows, ignore_index=True)
    dem, bb = fetch_dem(name, raw_dir)
    pts = np.vstack(elev_pts)
    z_all = sample_dem(dem, bb, pts[:, 0], pts[:, 1])
    k = 0
    geo["z"] = np.nan
    geo["grade"] = np.nan
    geo["grade_clipped"] = False
    for ci, se in elev_idx:
        z = z_all[k:k + len(se)]
        k += len(se)
        m = geo.chain == ci
        ok = ~np.isnan(z)
        if ok.sum() < 3:
            continue
        z = np.interp(se, se[ok], z[ok])
        # bare-earth DEM sees under-crossings/bridges as spikes: robust median then mean filter
        zf = uniform_filter1d(median_filter(z, size=5, mode="nearest"), size=5, mode="nearest")
        gr = np.gradient(zf, se)
        clipped = np.abs(gr) > 0.07
        gr = np.clip(gr, -0.07, 0.07)
        geo.loc[m, "z"] = np.interp(geo.loc[m, "s"], se, zf)
        geo.loc[m, "grade"] = np.interp(geo.loc[m, "s"], se, gr)
        geo.loc[m, "grade_clipped"] = np.interp(geo.loc[m, "s"], se, clipped.astype(float)) > 0.5
    geo["R"] = 1.0 / np.maximum(np.abs(geo.kappa), 1e-6)
    geo["e"] = np.nan
    for vd in geo.v_design_kmh.unique():
        m = geo.v_design_kmh == vd
        geo.loc[m, "e"] = superelevation_method1(geo.loc[m, "R"].to_numpy(), vd)
    geo["e_source"] = "AASHTO_method1_design"
    geo["f_max"] = f_max(geo.v_design_kmh)
    geo["ssd_required"] = ssd_aashto(geo.v_design_kmh, geo.grade.fillna(0.0))
    geo["hsd_available"] = available_hsd(geo.R.to_numpy())
    geo.to_csv(out_dir / f"alignment_{name}.csv", index=False)
    return geo


def curve_segments(geo: pd.DataFrame, r_tangent: float = 1500.0, min_len: float = 60.0) -> pd.DataFrame:
    """Segment chains into constant-sign horizontal curves (|kappa| > 1/r_tangent)."""
    segs = []
    for ci, g in geo.groupby("chain"):
        k = g.kappa.to_numpy()
        s = g.s.to_numpy()
        on = np.abs(k) > 1.0 / r_tangent
        sign = np.sign(k)
        i = 0
        while i < len(k):
            if not on[i]:
                i += 1
                continue
            j = i
            while j + 1 < len(k) and on[j + 1] and sign[j + 1] == sign[i]:
                j += 1
            L = s[j] - s[i]
            if L >= min_len:
                kk = np.abs(k[i:j + 1])
                segs.append({"corridor": g.corridor.iloc[0], "chain": ci, "hw": g.hw.iloc[0],
                             "s0": s[i], "s1": s[j], "L": L, "R_median": float(1 / np.median(kk)),
                             "R_min": float(1 / kk.max()), "deflection_rad": float(np.trapezoid(kk, s[i:j + 1])),
                             "e_median": float(np.median(g.e.to_numpy()[i:j + 1])),
                             "grade_median": float(np.nanmedian(g.grade.to_numpy()[i:j + 1]))})
            i = j + 1
    return pd.DataFrame(segs)


def main() -> None:
    raw, out = Path("data/raw"), Path("data/processed")
    out.mkdir(parents=True, exist_ok=True)
    allseg = []
    for name in CORRIDORS:
        geo = process(name, raw, out)
        seg = curve_segments(geo)
        allseg.append(seg)
        print(name, "chains", geo.chain.nunique(), "stations", len(geo), "curves", len(seg))
    pd.concat(allseg).to_csv(out / "curve_segments.csv", index=False)


if __name__ == "__main__":
    main()
