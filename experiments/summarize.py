"""Aggregate per-trial benchmark rows into artifacts/results_summary.json (mean +/- std over seeds)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from experiments.run_benchmark import ALPHA, ALPHAS, SEEDS, TAU_REF
from experiments.scenario import SENSOR

NAMES = {"ekf": "EKF innovation gate", "flat": "Flat-road kinematic", "ocsvm": "One-class SVM",
         "lstm": "LSTM autoencoder", "ours": "Conformal AASHTO (ours)",
         "ours_no_tcn": "Ours w/o TCN (static quantiles)", "ours_no_cbf": "Ours w/o CBF",
         "ours_no_e": "Ours w/o superelevation"}
FLAG = f"flag_a{ALPHA}"


def metrics(g: pd.DataFrame) -> dict:
    out = {}
    if g.label.nunique() == 2:
        out["roc_auc"] = roc_auc_score(g.label, g.score)
        out["ap"] = average_precision_score(g.label, g.score)
    att, cln = g[g.label == 1], g[g.label == 0]
    if len(att):
        out["tpr"] = att[FLAG].mean()
        det = att.ttd_s.replace(np.inf, np.nan).dropna()
        out["ttd_median_s"] = float(det.median()) if len(det) else np.nan
        dep = att[np.isfinite(att.t_departure)]
        out["pre_departure_rate"] = float((dep.pre_departure == True).mean()) if len(dep) else np.nan  # noqa: E712
    if len(cln):
        out["fpr"] = cln[FLAG].mean()
    return out


def agg(per_seed: list[dict]) -> dict:
    keys = sorted({k for d in per_seed for k in d})
    res = {}
    for k in keys:
        v = np.array([d.get(k, np.nan) for d in per_seed], float)
        v = v[~np.isnan(v)]
        if len(v):
            res[k] = {"mean": float(v.mean()), "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0, "n_seeds": int(len(v))}
    return res


def main():
    art = Path("artifacts")
    df = pd.concat([pd.read_csv(art / f"trials_seed{s}.csv") for s in SEEDS if (art / f"trials_seed{s}.csv").exists()])
    seeds = sorted(df.seed.unique())
    summary = {"seeds": [int(s) for s in seeds], "alpha": ALPHA, "tau_ref_mps2": TAU_REF,
               "sensor_model": SENSOR, "detectors": NAMES, "n_test_trials_per_seed":
               int(len(df[df.detector == "ours"]) / len(seeds)), "overall": {}, "by_stratum": {},
               "by_attack": {}, "by_stratum_attack": {}, "fpr_by_alpha": {}, "by_speed": {}, "counts": {}}
    ours = df[df.detector == "ours"]
    summary["counts"] = {
        "by_stratum": {k: int(v) for k, v in ours.groupby("stratum").size().div(len(seeds)).round().items()},
        "by_attack": {k: int(v) for k, v in ours.groupby("attack").size().div(len(seeds)).round().items()},
        "by_location": {k: int(v) for k, v in ours.groupby("location").size().div(len(seeds)).round().items()},
        "R_min_median_by_stratum": {k: float(v) for k, v in ours.groupby("stratum").R_min.median().items()},
        "speed_mean_by_stratum": {k: float(v) for k, v in ours.groupby("stratum").v_mean.mean().items()},
    }
    df["speed_bin"] = pd.cut(df.v_mean, [0, 8, 14, 40], labels=["<8 m/s", "8-14 m/s", ">14 m/s"])
    for det, g in df.groupby("detector"):
        summary["overall"][det] = agg([metrics(gs) for _, gs in g.groupby("seed")])
        summary["by_stratum"][det] = {st: agg([metrics(x) for _, x in gs.groupby("seed")]) for st, gs in g.groupby("stratum")}
        cl = g[g.label == 0]
        summary["by_attack"][det] = {a: agg([metrics(pd.concat([cl[cl.seed == s], x])) for s, x in ga.groupby("seed")])
                                     for a, ga in g[g.label == 1].groupby("attack")}
        summary["by_stratum_attack"][det] = {
            st: {a: agg([metrics(pd.concat([cl[(cl.seed == s) & (cl.stratum == st)], x])) for s, x in ga.groupby("seed")])
                 for a, ga in gs[gs.label == 1].groupby("attack")} for st, gs in g.groupby("stratum")}
        summary["fpr_by_alpha"][det] = {str(a): agg([{"fpr": x[x.label == 0][f"flag_a{a}"].mean()} for _, x in g.groupby("seed")])["fpr"] for a in ALPHAS}
        summary["by_speed"][det] = {str(b): agg([metrics(x) for _, x in gs.groupby("seed")]) for b, gs in g.groupby("speed_bin", observed=True)}
    st = ours[ours.attack == "stealth_opt"]
    if "undetected_drift_m" in st:
        summary["stealth_opt_undetected_drift_m"] = {
            str(k): {"median": float(v.undetected_drift_m.median()), "p90": float(v.undetected_drift_m.quantile(0.9)),
                     "detected_frac": float(v[FLAG].mean())} for k, v in st.groupby("p_tau_scale")}
    Path(art / "results_summary.json").write_text(json.dumps(summary, indent=2))
    # compact console table
    for det in NAMES:
        if det in summary["overall"]:
            o = summary["overall"][det]
            print(f"{NAMES[det]:34s} AUC {o['roc_auc']['mean']:.3f}  AP {o['ap']['mean']:.3f}  TPR {o['tpr']['mean']:.3f}  "
                  f"FPR {o['fpr']['mean']:.3f}  TTD {o.get('ttd_median_s', {}).get('mean', np.nan):.2f}s  "
                  f"preDep {o.get('pre_departure_rate', {}).get('mean', np.nan):.3f}")
    for det in ("ekf", "flat", "ocsvm", "lstm", "ours"):
        print(det, {a: round(v["tpr"]["mean"], 3) for a, v in summary["by_attack"][det].items()},
              {s: round(v["roc_auc"]["mean"], 3) for s, v in summary["by_stratum"][det].items()})


if __name__ == "__main__":
    main()
