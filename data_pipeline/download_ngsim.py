"""Download real NGSIM US-101 and I-80 vehicle trajectories from the USDOT open data portal.

Source: USDOT ITS DataHub, "Next Generation Simulation (NGSIM) Vehicle Trajectories and
Supporting Data", Socrata dataset id 8ect-6jqj on data.transportation.gov.

We pull a contiguous time slice per location (default 4 min, starting 60 s after the first
record) through the Socrata SODA API, page by page, and store the raw CSV untouched. The exact
query URLs and SHA-256 hashes are recorded in artifacts/data_provenance.json.
"""
from __future__ import annotations

import argparse
import io
import time
from pathlib import Path

import pandas as pd
import requests

from data_pipeline.provenance import record, sha256_file

BASE = "https://data.transportation.gov/resource/8ect-6jqj.csv"
COLUMNS = ("vehicle_id,frame_id,total_frames,global_time,local_x,local_y,global_x,global_y,"
           "v_length,v_width,v_class,v_vel,v_acc,lane_id,location")
# first record times reported by the portal (ms since epoch); see README
T0 = {"us-101": 1118846979700, "i-80": 1113433135300}
PAGE = 50000
# Global_X/Global_Y are California State Plane (NAD83, US survey feet). Verified in Gate 0:
# US-101 (Hollywood Fwy, Los Angeles) -> zone 5; I-80 (Emeryville) -> zone 3.
CRS = {"us-101": "EPSG:2229 (NAD83 / California zone 5, US survey feet)",
       "i-80": "EPSG:2227 (NAD83 / California zone 3, US survey feet)"}
EPSG = {"us-101": 2229, "i-80": 2227}


def fetch(location: str, out_dir: Path, start_offset_s: float = 60.0, span_s: float = 240.0) -> Path:
    t_lo = int(T0[location] + start_offset_s * 1000)
    t_hi = int(t_lo + span_s * 1000)
    where = f"location='{location}' AND global_time >= {t_lo} AND global_time < {t_hi}"
    frames, offset, urls = [], 0, []
    while True:
        params = {"$select": COLUMNS, "$where": where, "$order": "vehicle_id,frame_id",
                  "$limit": PAGE, "$offset": offset}
        req = requests.Request("GET", BASE, params=params).prepare()
        urls.append(req.url)
        for attempt in range(5):
            try:
                r = requests.Session().send(req, timeout=300)
                r.raise_for_status()
                break
            except requests.RequestException:
                time.sleep(5 * (attempt + 1))
        else:
            raise RuntimeError(f"failed: {req.url}")
        df = pd.read_csv(io.StringIO(r.text))
        frames.append(df)
        print(f"[{location}] offset={offset} rows={len(df)}", flush=True)
        if len(df) < PAGE:
            break
        offset += PAGE
    out = out_dir / f"ngsim_{location}_{t_lo}_{t_hi}.csv"
    pd.concat(frames, ignore_index=True).to_csv(out, index=False)
    record(f"ngsim_{location}", {
        "description": f"NGSIM {location} real vehicle trajectories (raw slice, Socrata 8ect-6jqj)",
        "dataset_landing_page": "https://data.transportation.gov/Automobiles/Next-Generation-Simulation-NGSIM-Vehicle-Trajector/8ect-6jqj",
        "api_endpoint": BASE,
        "soql_where": where,
        "query_urls": urls,
        "global_time_ms": [t_lo, t_hi],
        "crs": CRS[location],
        "file": str(out.as_posix()),
        "sha256": sha256_file(out),
        "rows": int(sum(len(f) for f in frames)),
    })
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/raw")
    ap.add_argument("--span", type=float, default=240.0)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for loc in ("us-101", "i-80"):
        fetch(loc, out, span_s=a.span)


if __name__ == "__main__":
    main()
