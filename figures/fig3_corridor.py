"""Fig. 3: real NGSIM US-101 corridor plan view + one benchmark trial (seed 42).

Inputs: data/raw/ngsim_us-101_*.csv (real trajectories), data/processed/alignment_*.csv (real OSM
alignments), artifacts/showcase.npz (first test trial of seed 42 that our verifier flags before
lane departure, preferring a slow lateral attack on a tight curve; chosen by rule, not by score).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from data_pipeline.ngsim_prep import load
from figures.style import C, ieee, panel, plt, save

G = 9.81


def rotate(xy, origin, ang):
    c, s = np.cos(-ang), np.sin(-ang)
    d = xy - origin
    return np.column_stack([c * d[:, 0] - s * d[:, 1], s * d[:, 0] + c * d[:, 1]])


def main():
    sc = np.load("artifacts/showcase.npz", allow_pickle=True)
    ng = load(next(Path("data/raw").glob("ngsim_us-101_*.csv")))
    geo = pd.read_csv("data/processed/alignment_us-101.csv")
    with ieee():
        fig = plt.figure(figsize=(7.16, 4.3))
        gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.05], hspace=0.5, wspace=0.28)

        # (a) real NGSIM US-101 site: trajectories over OSM centrelines (rotated to the road axis)
        ax = fig.add_subplot(gs[0, 0])
        P = ng[["utm_x", "utm_y"]].to_numpy()
        o = P.mean(0)
        u, s_, vt = np.linalg.svd(P[::20] - o, full_matrices=False)
        ang = np.arctan2(vt[0, 1], vt[0, 0])
        lo, hi = rotate(P, o, ang).min(0) - [150, 40], rotate(P, o, ang).max(0) + [150, 40]
        for ch, g in geo[geo.hw == "motorway"].groupby("chain"):
            q = rotate(g[["x", "y"]].to_numpy(), o, ang)
            m = (q[:, 0] > lo[0]) & (q[:, 0] < hi[0]) & (q[:, 1] > lo[1]) & (q[:, 1] < hi[1])
            if m.sum() > 5:
                ax.plot(q[m, 0], q[m, 1], color=C["black"], lw=0.9, zorder=3)
        rng = np.random.default_rng(0)
        vids = rng.choice(ng.vehicle_id.unique(), 120, replace=False)
        for vid in vids:
            q = rotate(ng.loc[ng.vehicle_id == vid, ["utm_x", "utm_y"]].to_numpy(), o, ang)
            ax.plot(q[:, 0], q[:, 1], color=C["sky"], lw=0.25, alpha=0.6, zorder=2)
        ax.plot([], [], color=C["sky"], lw=0.8, label="NGSIM vehicle paths (120 of %d)" % ng.vehicle_id.nunique())
        ax.plot([], [], color=C["black"], lw=0.9, label="OSM US-101 centrelines")
        ax.set_xlim(lo[0], hi[0])
        ax.set_ylim(lo[1], hi[1])
        ax.set_xlabel("Along-road distance (m)")
        ax.set_ylabel("Cross-road (m)")
        ax.legend(loc="upper left", frameon=False, fontsize=5.6, borderaxespad=0.1)
        ax.set_title("Real US-101 study site (lateral axis exaggerated)", fontsize=6.5)
        panel(ax, "a", x=-0.13)

        # (b) showcase trial plan view on its real alignment
        ax = fig.add_subplot(gs[0, 1])
        t = sc["t"]
        Ptrue, gn = sc["P_true"], sc["gnss"]
        o2 = Ptrue[0]
        ang2 = np.arctan2(*(Ptrue[-1] - Ptrue[0])[::-1])
        a_tr, a_gn = rotate(Ptrue, o2, ang2), rotate(gn, o2, ang2)
        cor, ch = str(sc["corridor"]), int(sc["chain"])
        al = pd.read_csv(f"data/processed/alignment_{cor}.csv")
        al = al[al.chain == ch]
        q = rotate(al[["x", "y"]].to_numpy(), o2, ang2)
        m = (q[:, 0] > a_tr[:, 0].min() - 30) & (q[:, 0] < a_tr[:, 0].max() + 30)
        ax.plot(q[m, 0], q[m, 1], color="#BBBBBB", lw=6, solid_capstyle="butt", zorder=1, label="OSM alignment")
        ax.plot(a_tr[:, 0], a_tr[:, 1], color=C["black"], lw=0.9, zorder=3, label="genuine path (NGSIM kinematics)")
        ia = int(np.searchsorted(t, float(sc["t_attack"])))
        ax.plot(a_gn[:, 0], a_gn[:, 1], color=C["ekf"], lw=0.5, alpha=0.8, zorder=2, label="reported GNSS/BSM")
        ax.plot(a_gn[ia:, 0], a_gn[ia:, 1], color=C["ours"], lw=0.8, zorder=4, label="spoofed segment")
        thr = float(sc["thr"])
        alarm = np.nonzero((t >= float(sc["t_attack"])) & (sc["score"] > thr))[0]
        if len(alarm):
            k = alarm[0]
            ax.scatter(a_gn[k, 0], a_gn[k, 1], marker="*", s=45, c=C["ours"], ec="k", lw=0.4, zorder=5,
                       label="our alarm")
        ax.set_xlabel("Along-track (m)")
        ax.set_ylabel("Cross-track (m)")
        ax.legend(loc="best", frameon=False, fontsize=5.4, borderaxespad=0.1)
        ax.set_title(f"Benchmark trial on {cor.upper()} alignment, $R_{{\\min}}$={float(sc['R_min']):.0f} m", fontsize=6.5)
        panel(ax, "b", x=-0.13)

        # (c) spoofed offset and normalised detector scores
        ax = fig.add_subplot(gs[1, 0])
        ax.plot(t, np.abs(sc["delta"]), color=C["black"], lw=0.9, label=r"spoof offset $|\delta(t)|$")
        ax.axhline(1.0, color=C["grey"], ls=":", lw=0.7)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Spoof offset (m)")
        ax2 = ax.twinx()
        ax2.spines["right"].set_visible(True)
        for key, col, lab in (("score", C["ours"], "ours"), ("score_ekf", C["ekf"], "EKF gate"),
                              ("score_flat", C["flat"], "flat-road")):
            th = thr if key == "score" else float(sc[key.replace("score", "thr")])
            y = np.where(np.isfinite(sc[key]), sc[key] / th, np.nan)
            ax2.plot(t, y, color=col, lw=0.8, label=lab)
        ax2.axhline(1.0, color=C["ours"], ls="--", lw=0.6)
        ax2.set_ylabel("Score / conformal threshold")
        for x, lab in ((float(sc["t_attack"]), "attack"), (float(sc["t_departure"]), "1 m")):
            if np.isfinite(x):
                ax.axvline(x, color=C["grey"], lw=0.6)
                ax.text(x, 1.01, lab, transform=ax.get_xaxis_transform(), ha="center", fontsize=5.4, color=C["grey"])
        ax.axvspan(0, 10, color="#F2F2F2", zorder=0)
        ax.text(5, 0.5, "warm-up", transform=ax.get_xaxis_transform(), ha="center", fontsize=5.4, color=C["grey"])
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, loc="upper left", frameon=False, fontsize=5.4, borderaxespad=0.1)
        panel(ax, "c", x=-0.13)

        # (d) lateral acceleration: proprioceptive AASHTO prediction vs GNSS/BSM-implied
        ax = fig.add_subplot(gs[1, 1])
        pred = sc["a_g"] - sc["r_a"]  # = a_y^IMU + g e(s_g)
        ax.plot(t, sc["imu_ay"], color=C["grey"], lw=0.6, label=r"IMU $a_y$ (specific force)")
        ax.plot(t, pred, color=C["black"], lw=0.9, label=r"$a_y^{\mathrm{IMU}}+g\,e(s)$ (AASHTO)")
        ax.plot(t, sc["a_g"], color=C["ours"], lw=0.7, alpha=0.9, label=r"GNSS/BSM-implied $v\,\omega$")
        ax.axvline(float(sc["t_attack"]), color=C["grey"], lw=0.6)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel(r"Lateral acceleration (m/s$^2$)")
        ax.legend(loc="best", frameon=False, fontsize=5.4, borderaxespad=0.1)
        ax.set_xlim(t[0], t[-1])
        panel(ax, "d", x=-0.13)
        save(fig, "fig3_ngsim_corridor_trajectories")


if __name__ == "__main__":
    main()
