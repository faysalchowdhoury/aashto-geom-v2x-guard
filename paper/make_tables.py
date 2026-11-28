"""Generate LaTeX macros and tables for the manuscript from the result artifacts.

Every number in paper/main.tex that comes from data is a macro defined here; nothing is typed in.
Inputs: artifacts/results_summary.json, artifacts/gate0_report.json, artifacts/data_provenance.json,
data/processed/curve_segments.csv, artifacts/trials_seed*.csv.
Outputs: paper/generated/{macros,tab_main,tab_attack,tab_ablation,tab_fpr,tab_counts,tab_data,tab_rubric}.tex
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.run_benchmark import SEEDS, TAU_REF

OUT = Path("paper/generated")
DET_MAIN = ["ekf", "flat", "ocsvm", "lstm", "ours"]
NAMES = {"ekf": "EKF innovation gate", "flat": "Flat-road kinematic", "ocsvm": "One-class SVM",
         "lstm": "LSTM autoencoder", "ours": "Conformal AASHTO (ours)",
         "ours_no_tcn": "w/o TCN (static quantiles)", "ours_no_cbf": "w/o AASHTO CBFs",
         "ours_no_e": "w/o superelevation $e(s)$"}
ATT = {"jump": "Abrupt jump", "ramp": "Constant-rate drift", "stealth_opt": "Optimal stealthy drift",
       "fusionripper": "FusionRipper-style", "station_drift": "Station drift"}
STRATA = {"tight": "Tight", "moderate": "Moderate", "tangent": "Tangent"}


def macro_name(*parts) -> str:
    s = "".join(p.title() for p in parts)
    s = re.sub(r"[^A-Za-z]", "", s.replace("0", "Zero").replace("1", "One").replace("2", "Two")
               .replace("3", "Three").replace("4", "Four").replace("5", "Five").replace("6", "Six")
               .replace("7", "Seven").replace("8", "Eight").replace("9", "Nine"))
    return s


def ms(d: dict | None, key: str, fmt="{:.3f}", pm=True) -> str:
    if not d or key not in d:
        return "--"
    m, s = d[key]["mean"], d[key]["std"]
    return (fmt.format(m) + (r"\,$\pm$\," + fmt.format(s) if pm else "")) if np.isfinite(m) else "--"


def bold_best(rows, col, higher=True):
    vals = []
    for r in rows:
        try:
            vals.append(float(r[col].split(r"\,")[0]))
        except (ValueError, AttributeError):
            vals.append(np.nan)
    v = np.array(vals)
    if np.all(np.isnan(v)):
        return
    best = np.nanmax(v) if higher else np.nanmin(v)
    for r, x in zip(rows, v):
        if np.isfinite(x) and abs(x - best) < 1e-12:
            r[col] = r"\textbf{" + r[col] + "}"


def write_table(path, header, rows, cols, align, caption=None):
    lines = [r"\begin{tabular}{" + align + "}", r"\toprule", " & ".join(header) + r" \\", r"\midrule"]
    for r in rows:
        if r == "mid":
            lines.append(r"\midrule")
        else:
            lines.append(" & ".join(r[c] for c in cols) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    path.write_text("\n".join(lines) + "\n")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    S = json.loads(Path("artifacts/results_summary.json").read_text())
    g0 = json.loads(Path("artifacts/gate0_report.json").read_text())
    prov = json.loads(Path("artifacts/data_provenance.json").read_text())
    seg = pd.read_csv("data/processed/curve_segments.csv")
    df = pd.concat([pd.read_csv(f) for f in (Path(f"artifacts/trials_seed{s}.csv") for s in SEEDS) if f.exists()])
    M = {}

    # --- headline macros
    for d in S["overall"]:
        o = S["overall"][d]
        for k in ("roc_auc", "ap", "tpr", "fpr", "ttd_median_s", "pre_departure_rate"):
            if k in o:
                M[macro_name(d, k)] = f"{o[k]['mean']:.3f}" if k != "ttd_median_s" else f"{o[k]['mean']:.2f}"
                M[macro_name(d, k, "sd")] = f"{o[k]['std']:.3f}" if k != "ttd_median_s" else f"{o[k]['std']:.2f}"
    for d in DET_MAIN + ["ours_no_tcn", "ours_no_cbf", "ours_no_e"]:
        for st in STRATA:
            o = S["by_stratum"].get(d, {}).get(st, {})
            for k in ("roc_auc", "ap", "tpr", "fpr"):
                if k in o:
                    M[macro_name(d, st, k)] = f"{o[k]['mean']:.3f}"
        for a in ATT:
            o = S["by_attack"].get(d, {}).get(a, {})
            for k in ("roc_auc", "tpr", "ttd_median_s"):
                if k in o:
                    M[macro_name(d, a, k)] = f"{o[k]['mean']:.3f}" if k != "ttd_median_s" else f"{o[k]['mean']:.2f}"
        for a, v in S["fpr_by_alpha"].get(d, {}).items():
            M[macro_name(d, "fpr", "alpha", a.replace(".", "p"))] = f"{v['mean']:.3f}"
    M["NSeeds"] = str(len(S["seeds"]))
    M["NTestPerSeed"] = str(S["n_test_trials_per_seed"])
    M["TauRef"] = f"{TAU_REF:.3f}"
    for st, n in S["counts"]["by_stratum"].items():
        M[macro_name("n", st)] = str(n)
    for a, n in S["counts"]["by_attack"].items():
        M[macro_name("n", a)] = str(n)
    for k, v in S.get("stealth_opt_undetected_drift_m", {}).items():
        M[macro_name("stealth", "drift", "med", k.replace(".", "p"))] = f"{v['median']:.2f}"
        M[macro_name("stealth", "det", k.replace(".", "p"))] = f"{100 * v['detected_frac']:.0f}"
    # data macros
    for loc, key in (("us-101", "UsOneZeroOne"), ("i-80", "IEightZero")):
        p = prov[f"ngsim_{loc}"]
        M[f"Rows{key}"] = f"{p['rows']:,}".replace(",", "{,}")
        gg = g0[loc]
        M[f"SiteRmin{key}"] = f"{gg['G0.1_projection']['ngsim_site_R_min_m']:.0f}"
        M[f"ScaleRatio{key}"] = f"{gg['G0.1_projection']['alongtrack_scale_ratio_median']:.4f}"
        M[f"FdCorr{key}"] = f"{gg['G0.3_finite_difference']['speed_fd_vs_reported_corr']:.4f}"
        M[f"FdMae{key}"] = f"{gg['G0.3_finite_difference']['speed_fd_vs_reported_median_abs_mps']:.3f}"
        M[f"CurvErr{key}"] = f"{100 * gg['G0.2_curvature']['spline_vs_circumradius_median_rel_err']:.1f}"
        M[f"OnCorr{key}"] = f"{100 * gg['G0.1_projection']['frac_points_within_40m_of_centreline']:.1f}"
    M["NCurves"] = str(len(seg))
    M["NCurvesInRange"] = str(int(((seg.R_median >= 150) & (seg.R_median <= 1500)).sum()))
    import pickle
    W = pickle.load(open("data/processed/windows.pkl", "rb"))
    M["NWindows"] = f"{len(W):,}".replace(",", "{,}")
    M["NVehicles"] = f"{len({(w['location'], w['vehicle_id']) for w in W}):,}".replace(",", "{,}")
    M["VMedian"] = f"{np.median([w['v'].mean() for w in W]):.1f}"
    defl = (seg.L / seg.R_median)
    M["DeflMedian"] = f"{defl.median():.2f}"
    M["DeflPNinety"] = f"{defl.quantile(0.9):.2f}"

    with open(OUT / "macros.tex", "w") as f:
        f.write("% auto-generated by paper/make_tables.py -- do not edit\n")
        for k, v in sorted(M.items()):
            f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")

    # --- Table: main results by stratum
    rows = []
    for d in DET_MAIN:
        r = {"det": NAMES[d]}
        o = S["overall"][d]
        for k in ("roc_auc", "ap", "tpr", "fpr"):
            r[k] = ms(o, k)
        r["ttd"] = ms(o, "ttd_median_s", "{:.2f}")
        for st in STRATA:
            r[st] = ms(S["by_stratum"][d][st], "ap", pm=False)
        rows.append(r)
    for c in ("roc_auc", "ap", "tpr", *STRATA):
        bold_best(rows, c)
    bold_best(rows, "ttd", higher=False)
    write_table(OUT / "tab_main.tex",
                ["Detector", "ROC-AUC $\\uparrow$", "AP $\\uparrow$", "TPR@$\\alpha$ $\\uparrow$", "FPR",
                 "TTD (s) $\\downarrow$", "AP tight", "AP mod.", "AP tang."],
                rows, ["det", "roc_auc", "ap", "tpr", "fpr", "ttd", *STRATA], "lcccccccc")

    # --- Table: detection rate by attack
    rows = []
    for d in DET_MAIN:
        r = {"det": NAMES[d]}
        for a in ATT:
            r[a] = ms(S["by_attack"][d].get(a), "tpr", "{:.2f}")
        rows.append(r)
    for a in ATT:
        bold_best(rows, a)
    write_table(OUT / "tab_attack.tex", ["Detector"] + [ATT[a] for a in ATT], rows, ["det", *ATT], "l" + "c" * len(ATT))

    # --- Table: ablation
    rows = []
    for d in ["ours", "ours_no_tcn", "ours_no_cbf", "ours_no_e"]:
        o = S["overall"][d]
        r = {"det": NAMES[d] if d != "ours" else "Full verifier", "auc": ms(o, "roc_auc"), "ap": ms(o, "ap"),
             "tpr": ms(o, "tpr"), "fpr": ms(o, "fpr"),
             "tight": ms(S["by_stratum"][d]["tight"], "ap", pm=False),
             "jump": ms(S["by_attack"][d].get("jump"), "tpr", "{:.2f}", pm=False),
             "sd": ms(S["by_attack"][d].get("station_drift"), "tpr", "{:.2f}", pm=False)}
        rows.append(r)
    write_table(OUT / "tab_ablation.tex", ["Variant", "ROC-AUC", "AP", "TPR@$\\alpha$", "FPR", "AP tight",
                                           "TPR jump", "TPR station"],
                rows, ["det", "auc", "ap", "tpr", "fpr", "tight", "jump", "sd"], "lccccccc")

    # --- Table: conformal false-alarm control
    rows = []
    for d in DET_MAIN:
        r = {"det": NAMES[d]}
        for a, v in S["fpr_by_alpha"][d].items():
            r[a] = f"{v['mean']:.3f}\\,$\\pm$\\,{v['std']:.3f}"
        rows.append(r)
    al = list(S["fpr_by_alpha"]["ours"].keys())
    write_table(OUT / "tab_fpr.tex", ["Detector"] + [f"$\\alpha={a}$" for a in al], rows, ["det", *al], "l" + "c" * len(al))

    # --- Table: raw counts at alpha (pooled over seeds), ours vs EKF
    rows = []
    flag = f"flag_a{S['alpha']}"
    for d in DET_MAIN:
        g = df[df.detector == d]
        tp = int(((g.label == 1) & (g[flag] == 1)).sum())
        fn = int(((g.label == 1) & (g[flag] == 0)).sum())
        fp = int(((g.label == 0) & (g[flag] == 1)).sum())
        tn = int(((g.label == 0) & (g[flag] == 0)).sum())
        rows.append({"det": NAMES[d], "tp": str(tp), "fn": str(fn), "fp": str(fp), "tn": str(tn)})
    write_table(OUT / "tab_counts.tex", ["Detector", "TP", "FN", "FP", "TN"], rows, ["det", "tp", "fn", "fp", "tn"], "lcccc")

    # --- Table: data card
    rows = [
        {"src": "NGSIM US-101 (USDOT ITS DataHub)", "use": "real speed, lateral position, lane changes",
         "size": M["RowsUsOneZeroOne"] + " rows, 4 min", "ver": "Socrata 8ect-6jqj"},
        {"src": "NGSIM I-80 (USDOT ITS DataHub)", "use": "real speed, lateral position, lane changes",
         "size": M["RowsIEightZero"] + " rows, 4 min", "ver": "Socrata 8ect-6jqj"},
        {"src": "OpenStreetMap (Overpass)", "use": "horizontal alignment $\\kappa(s)$, $R(s)$",
         "size": f"{len(seg)} curves", "ver": "ODbL, 2026-11-26"},
        {"src": "USGS 3DEP seamless DEM", "use": "vertical grade $G(s)$", "size": "2 corridor tiles", "ver": "ImageServer export"},
        {"src": "AASHTO Green Book (7th ed.)", "use": "$e(s)$ (Method 1), $f_{\\max}$, SSD", "size": "design tables",
         "ver": "derived, not measured"},
    ]
    write_table(OUT / "tab_data.tex", ["Source", "Primary use", "Size", "Version / note"], rows,
                ["src", "use", "size", "ver"], "p{2.3cm}p{2.6cm}p{1.4cm}p{1.6cm}")

    # --- Table: SCSPV rubric
    rub = json.loads(Path("figures/scspv_rubric.json").read_text())
    rows = []
    for i, ax in enumerate(rub["axes"]):
        r = {"ax": ax}
        for j, site in enumerate(rub["sites"]):
            r[str(j)] = str(rub["sites"][site]["scores"][i])
        rows.append(r)
    write_table(OUT / "tab_rubric.tex", ["SCSPV axis"] + [s.split(" (")[0] for s in rub["sites"]], rows,
                ["ax", "0", "1", "2"], "lccc")
    print(f"wrote {len(M)} macros and 7 tables to {OUT}")


if __name__ == "__main__":
    main()
