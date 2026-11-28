"""Fig. 2: maximum stealthy lateral drift (Theorem 1) vs curve radius and superelevation.

Inputs: data/processed/curve_segments.csv (real OSM/3DEP curves), data/processed/windows.pkl (real
NGSIM speeds), artifacts/trials_seed*.csv (benchmark, stealth_opt trials vs our verifier).
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.run_benchmark import SEEDS, TAU_REF
from figures.style import C, ieee, panel, plt, save
from theory.drift_bound import compression_ratio, delta_y_max, optimal_attack

L_REF = 300.0


def main():
    W = pickle.load(open("data/processed/windows.pkl", "rb"))
    v_med = float(np.median([w["v"].mean() for w in W]))
    seg = pd.read_csv("data/processed/curve_segments.csv")
    seg = seg[(seg.R_median >= 150) & (seg.R_median <= 1500)]
    with ieee():
        fig = plt.figure(figsize=(7.16, 2.55))
        gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 1.05, 0.8], wspace=0.45)

        # (a) 3-D surface: AASHTO-aware bound (surface) vs flat-road bound (wireframe)
        ax = fig.add_subplot(gs[0], projection="3d")
        R = np.linspace(150, 1500, 28)
        e = np.linspace(0.0, 0.08, 17)
        RR, EE = np.meshgrid(R, e)
        Z = delta_y_max(RR, EE, v_med, L_REF, TAU_REF)
        Zf = delta_y_max(RR, EE, v_med, L_REF, TAU_REF, flat=True)
        ax.plot_wireframe(RR, EE * 100, Zf, color=C["flat"], lw=0.35, rstride=2, cstride=2)
        ax.plot_surface(RR, EE * 100, Z, cmap="viridis", lw=0, alpha=0.9, antialiased=True)
        ax.set_xlabel("Radius $R$ (m)", labelpad=-4)
        ax.set_ylabel("Superelevation $e$ (%)", labelpad=-4)
        ax.set_zlabel(r"$\Delta y_{\max}$ (m)", labelpad=-5)
        ax.tick_params(pad=-2, labelsize=5.5)
        ax.view_init(elev=24, azim=-128)
        ax.set_box_aspect((1.25, 1, 0.8))
        for a in (ax.xaxis, ax.yaxis, ax.zaxis):
            a.pane.set_facecolor("#FFFFFF")
            a.pane.set_edgecolor("#DDDDDD")
        ax.text2D(-0.08, 1.13, "(a)", transform=ax.transAxes, fontsize=8, fontweight="bold")
        ax.set_title(f"$v$={v_med:.1f} m/s (NGSIM median), $L$={L_REF:.0f} m\n"
                     "surface: AASHTO-aware; wireframe: flat-road", fontsize=5.8, pad=-2)

        # (b) curvature compression on real OSM curves: rho(Delta) = 2 J(Delta) / Delta^2
        ax = fig.add_subplot(gs[1])
        dgrid = np.linspace(1e-3, 2.2 * np.pi, 400)
        ax.plot(dgrid, compression_ratio(dgrid), color=C["black"], lw=0.9, label=r"Theorem 1, $\rho(\Delta)$")
        defl = (seg.L / seg.R_median).to_numpy()
        sc = ax.scatter(defl, compression_ratio(defl), c=seg.R_median, cmap="viridis", s=9, lw=0.3,
                        ec="white", zorder=3, label="real OSM curves")
        # bang-bang attacker simulated on a subset of the same real curves attains the bound
        sub = seg.sample(n=min(10, len(seg)), random_state=0)
        att = []
        for _, r in sub.iterrows():
            tau = TAU_REF + 9.81 * 0.15 * r.e_median
            d_end = abs(optimal_attack(r.R_median, v_med, r.L, tau, dt=0.01)[1][-1])
            att.append(d_end / (tau * r.L ** 2 / (2 * v_med ** 2)))
        ax.scatter(sub.L / sub.R_median, att, s=26, marker="x", c=C["ours"], lw=0.8, zorder=4,
                   label="optimal attack (attained)")
        cb = fig.colorbar(sc, ax=ax, pad=0.02, fraction=0.06)
        cb.set_label("Radius $R$ (m)", fontsize=6)
        cb.ax.tick_params(labelsize=5.5)
        ax.set_xlabel(r"Deflection angle $\Delta=L/R$ (rad)")
        ax.set_ylabel(r"Drift relative to tangent, $\rho$")
        ax.set_ylim(0, 1.05)
        ax.set_xlim(0, 2.2 * np.pi)
        ax.legend(loc="lower left", frameon=False, fontsize=5.6, handletextpad=0.3, borderaxespad=0.2)
        panel(ax, "b", x=-0.22)

        # (c) benchmark: drift reached before our verifier fires
        ax = fig.add_subplot(gs[2])
        files = [Path(f"artifacts/trials_seed{s}.csv") for s in SEEDS]
        df = pd.concat([pd.read_csv(f) for f in files if f.exists()])
        st = df[(df.detector == "ours") & (df.attack == "stealth_opt")]
        ks = sorted(st.p_tau_scale.dropna().unique())
        data = [st[st.p_tau_scale == k].undetected_drift_m.to_numpy() for k in ks]
        bp = ax.boxplot(data, positions=range(len(ks)), widths=0.5, patch_artist=True, showfliers=False,
                        medianprops=dict(color=C["black"], lw=0.9), whiskerprops=dict(lw=0.6), capprops=dict(lw=0.6))
        for b in bp["boxes"]:
            b.set(facecolor="#FCE3D3", edgecolor=C["ours"], lw=0.7)
        rng = np.random.default_rng(0)
        for i, d in enumerate(data):
            ax.scatter(i + rng.uniform(-0.18, 0.18, len(d)), d, s=2.5, c=C["ours"], alpha=0.45, lw=0)
            det = st[st.p_tau_scale == ks[i]]["flag_a0.05"].mean()
            ax.text(i, 1.0, f"{100 * det:.0f}%", transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                    fontsize=5.8, color=C["ours"])
        ax.axhline(1.0, color=C["grey"], ls="--", lw=0.7)
        ax.text(len(ks) - 0.55, 1.15, "lane departure", ha="right", va="bottom", fontsize=5.4, color=C["grey"])
        ax.set_xticks(range(len(ks)), [f"{k:g}" for k in ks])
        ax.set_xlabel(r"Attack budget $\tau/\tau_0$")
        ax.set_ylabel("Undetected drift (m)")
        panel(ax, "c", x=-0.3)
        n_seeds = int(st.seed.nunique())
        ax.set_title(f"% detected at $\\alpha$=0.05 (n={len(st)}, {n_seeds} seed{'s' if n_seeds > 1 else ''})",
                     fontsize=5.8, pad=9)
        save(fig, "fig2_curvature_drift_bound")


if __name__ == "__main__":
    main()
