"""Multi-seed benchmark: EKF gate, flat-road checker, OCSVM, LSTM-AE vs. Conformal AASHTO verifier.

For each seed in SEEDS:
  * vehicles (not windows) are split 30/30/40 into train / calibration / test, so no vehicle's
    windows appear in two splits;
  * each real window is placed on a real alignment stretch of a randomly drawn curve stratum;
  * train + calibration trials are clean; test trials are 50 % clean, 50 % attacked
    (jump, ramp drift, theory-optimal stealthy drift, FusionRipper-style exponential);
  * every detector is thresholded with the same split-conformal rule at level alpha.
Outputs: artifacts/trials_seed{seed}.csv (one row per test trial and detector), plus
artifacts/showcase.npz for Fig. 3.
"""
from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.scenario import ATTACKS, STRATA, build_trial, load_alignments, place
from models.baselines import EKFInnovationGate, FlatRoadChecker, LSTMAutoencoder, OCSVMDetector
from models.conformal_geom_verifier import ConformalAASHTOVerifier, conformal_threshold
from models.features import DT, H_REACH, trial_features
from theory.drift_bound import tau_crlb

SEEDS = [42, 101, 202, 303, 404]
ALPHAS = [0.01, 0.05, 0.10]
ALPHA = 0.05
# residual budget of the reachable-set arm from the CRLB (Theorem 1 tau_0); GNSS sigma includes
# the white and Gauss-Markov parts of the error model
TAU_REF = tau_crlb(sigma_pos=float(np.hypot(0.6, 0.25)), sigma_acc=0.02, rate_hz=1 / DT,
                   window_s=H_REACH * DT)


def split_windows(W, rng):
    keys = sorted({(w["location"], w["vehicle_id"]) for w in W})
    perm = rng.permutation(len(keys))
    n = len(keys)
    part = {}
    for i, j in enumerate(perm):
        part[keys[j]] = "train" if i < 0.3 * n else ("cal" if i < 0.6 * n else "test")
    out = {"train": [], "cal": [], "test": []}
    for w in W:
        out[part[(w["location"], w["vehicle_id"])]].append(w)
    # calibration: exactly one randomly chosen window per vehicle, so calibration scores and any
    # test trial (from an unseen vehicle) are exchangeable -> split-conformal guarantee applies
    by_v = {}
    for w in out["cal"]:
        by_v.setdefault((w["location"], w["vehicle_id"]), []).append(w)
    out["cal"] = [v[rng.integers(len(v))] for _, v in sorted(by_v.items())]
    return out


def make_trials(windows, n, aligns, rng, attacked_frac=0.0):
    trials, order = [], rng.permutation(len(windows))
    strata = list(STRATA)
    i = 0
    while len(trials) < n and i < len(order):
        w = windows[order[i]]
        i += 1
        stratum = strata[len(trials) % 3]
        pl = place(w, aligns, stratum, rng)
        if pl is None:
            continue
        a, s0, rmin = pl
        attack = None
        if rng.random() < attacked_frac:
            attack = ATTACKS[rng.integers(len(ATTACKS))]
        tr = build_trial(w, a, s0, rng, attack, TAU_REF)
        tr["stratum"] = stratum
        trials.append(tr)
    return trials


def detect_stats(step, thr, tr):
    """Alarm time and pre-departure flag for one trial given per-step scores."""
    t = tr["t"]
    if tr["attack"] == "clean":
        return np.nan, np.nan
    m = (t >= tr["t_attack"]) & (step > thr)
    if not m.any():
        return np.inf, False
    ta = t[np.argmax(m)]
    return ta - tr["t_attack"], bool(ta <= tr["t_departure"])


def run_seed(seed, W, aligns, out_dir: Path, n_train=10**6, n_cal=10**6, n_test=10**6, quick=False):
    rng = np.random.default_rng(seed)
    sp = split_windows(W, rng)
    if quick:
        n_train, n_cal, n_test = 150, 120, 240
    t0 = time.time()
    train = make_trials(sp["train"], n_train, aligns, rng)
    cal = make_trials(sp["cal"], n_cal, aligns, rng)
    test = make_trials(sp["test"], n_test, aligns, rng, attacked_frac=0.5)
    print(f"[seed {seed}] trials train={len(train)} cal={len(cal)} test={len(test)} ({time.time()-t0:.0f}s)", flush=True)

    feats = {}
    for k, trs in (("train", train), ("cal", cal), ("test", test)):
        feats[k] = [trial_features(tr, aligns[tr["align"]]) for tr in trs]
        feats[k + "_noe"] = [trial_features(tr, aligns[tr["align"]], use_map_e=False) for tr in trs]

    dets = {
        "ekf": (EKFInnovationGate(), ""),
        "flat": (FlatRoadChecker(), ""),
        "ocsvm": (OCSVMDetector(seed=seed), ""),
        "lstm": (LSTMAutoencoder(seed=seed), ""),
        "ours": (ConformalAASHTOVerifier(seed=seed), ""),
        "ours_no_tcn": (ConformalAASHTOVerifier(seed=seed, use_tcn=False), ""),
        "ours_no_cbf": (ConformalAASHTOVerifier(seed=seed, use_cbf=False), ""),
        "ours_no_e": (ConformalAASHTOVerifier(seed=seed), "_noe"),
    }
    rows, thr_log = [], {}
    showcase = None
    for name, (det, suf) in dets.items():
        t1 = time.time()
        if isinstance(det, ConformalAASHTOVerifier):
            det.fit(feats["train" + suf])
            sf = lambda F, tr: det.step_scores(F)
        else:
            det.fit(feats["train" + suf], train)
            sf = det.step_scores
        cal_scores = np.array([sf(F, tr).max() for F, tr in zip(feats["cal" + suf], cal)])
        thr = {a: conformal_threshold(cal_scores, a) for a in ALPHAS}
        thr_log[name] = thr
        for F, tr in zip(feats["test" + suf], test):
            step = sf(F, tr)
            ttd, pre = detect_stats(step, thr[ALPHA], tr)
            row = {"seed": seed, "detector": name, "attack": tr["attack"], "stratum": tr["stratum"],
                   "label": int(tr["attack"] != "clean"), "score": float(step.max()),
                   "ttd_s": ttd, "pre_departure": pre, "R_min": tr["R_min"], "e_med": tr["e_med"],
                   "v_mean": tr["v_mean"], "dist": tr["dist"], "location": tr["location"],
                   "t_attack": tr["t_attack"], "t_departure": tr["t_departure"],
                   "max_abs_delta": float(np.abs(tr["delta"]).max())}
            for a in ALPHAS:
                row[f"flag_a{a}"] = int(step.max() > thr[a])
            for k, v in tr["attack_params"].items():
                row[f"p_{k}"] = v
            if tr["attack"] == "stealth_opt" and name == "ours":
                # largest spoofed offset reached while still undetected
                t = tr["t"]
                alarm = (t >= tr["t_attack"]) & (step > thr[ALPHA])
                upto = np.argmax(alarm) if alarm.any() else len(t)
                row["undetected_drift_m"] = float(np.abs(tr["delta"][:upto]).max()) if upto > 0 else 0.0
            rows.append(row)
            if name == "ours" and tr["attack"] != "clean" and pre is True:
                # Fig. 3 trial: prefer a slow lateral attack on a tight curve that ours flags
                # before the spoofed track leaves the lane; first match in test order (no cherry-
                # picking by score)
                slow = tr["attack"] in ("stealth_opt", "fusionripper", "ramp")
                pri = (0 if tr["stratum"] == "tight" else 1) + (0 if slow and np.isfinite(tr["t_departure"]) else 2)
                if showcase is None or pri < showcase[0]:
                    showcase = (pri, tr, F, step, thr[ALPHA])
        print(f"[seed {seed}] {name:12s} thr@0.05={thr[ALPHA]:.3f} ({time.time()-t1:.0f}s)", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / f"trials_seed{seed}.csv", index=False)
    (out_dir / f"thresholds_seed{seed}.json").write_text(json.dumps(thr_log, indent=2))
    if showcase is not None and seed == SEEDS[0]:
        _, tr, F, step, thr = showcase
        # baseline step scores on the same trial for the figure
        extra = {}
        for name in ("ekf", "flat"):
            det = dets[name][0]
            i = next(j for j, x in enumerate(test) if x is tr)
            extra[f"score_{name}"] = det.step_scores(feats["test"][i], tr)
            extra[f"thr_{name}"] = thr_log[name][ALPHA]
        np.savez(out_dir / "showcase.npz", t=tr["t"], gnss=tr["gnss"], P_true=tr["P_true"], delta=tr["delta"],
                 s_true=tr["s_true"], imu_ay=tr["imu_ay"], a_g=F["a_g"], r_a=F["r_a"], e_lat=F["e_lat"], alat_10=F["alat_10"], d_g=F["d_g"],
                 score=step, thr=thr, t_attack=tr["t_attack"], t_departure=tr["t_departure"],
                 corridor=tr["align"][0], chain=tr["align"][1], R_min=tr["R_min"],
                 vehicle_id=tr["vehicle_id"], location=tr["location"], **extra)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--seeds", type=int, nargs="*", default=SEEDS)
    a = ap.parse_args()
    out = Path("artifacts")
    out.mkdir(exist_ok=True)
    W = pickle.load(open("data/processed/windows.pkl", "rb"))
    aligns = load_alignments(Path("data/processed"))
    for s in a.seeds:
        run_seed(s, W, aligns, out, quick=a.quick)


if __name__ == "__main__":
    main()
