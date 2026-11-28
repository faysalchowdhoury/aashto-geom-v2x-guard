"""Fig. 5: Site-Class-Aware Security Priority Vector (SCSPV) synthesis.

(a) parallel coordinates of the author-assigned ordinal rubric (figures/scspv_rubric.json); this
    is a normative design-priority statement, not measured data, and is labelled as such.
(b) measured highway-corridor trade-off: detection rate vs empirical false-alarm rate as the
    conformal level alpha varies (artifacts/trials_seed*.csv), with the alpha guarantee line.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.run_benchmark import ALPHAS, SEEDS
from figures.style import C, LABEL, ieee, panel, plt, save

SITE_COL = {"Airports (Paper 1)": C["ekf"], "Nuclear plants (Paper 2)": C["flat"],
            "Highway corridors (Paper 3)": C["ours"]}
SITE_MK = {"Airports (Paper 1)": "s", "Nuclear plants (Paper 2)": "^", "Highway corridors (Paper 3)": "o"}


def main():
    rub = json.loads(Path("figures/scspv_rubric.json").read_text())
    df = pd.concat([pd.read_csv(f) for f in (Path(f"artifacts/trials_seed{s}.csv") for s in SEEDS) if f.exists()])
    with ieee():
        fig = plt.figure(figsize=(7.16, 2.7))
        gs = fig.add_gridspec(1, 2, width_ratios=[1.55, 1.0], wspace=0.28)
        ax = fig.add_subplot(gs[0])
        axes = rub["axes"]
        x = np.arange(len(axes))
        for xi in x:
            ax.axvline(xi, color="#DDDDDD", lw=0.7, zorder=0)
        for k, (site, v) in enumerate(rub["sites"].items()):
            y = np.array(v["scores"], float) + (k - 1) * 0.06  # tiny offset so ties stay visible
            ax.plot(x, y, color=SITE_COL[site], lw=1.3, marker=SITE_MK[site], ms=4, label=site, zorder=3)
        ax.set_xticks(x, [a.replace(" ", "\n", 1) if len(a) > 18 else a for a in axes], fontsize=5.6)
        ax.set_yticks([1, 2, 3, 4, 5], ["1 low", "2", "3", "4", "5 high"])
        ax.set_ylim(0.6, 5.5)
        ax.set_ylabel("Design priority (ordinal)")
        ax.spines["bottom"].set_visible(False)
        ax.tick_params(axis="x", length=0)
        ax.legend(loc="lower left", frameon=False, ncol=3, fontsize=5.6, bbox_to_anchor=(0.0, -0.36))
        ax.set_title("SCSPV rubric: author-assigned ordinal priorities (normative, not measured)", fontsize=6.6)
        panel(ax, "a", x=-0.09)

        # (b) measured highway trade-off
        ax = fig.add_subplot(gs[1])
        for d in ["ekf", "flat", "ocsvm", "lstm", "ours"]:
            g = df[df.detector == d]
            fpr, tpr = [], []
            for a in ALPHAS:
                col = f"flag_a{a}"
                per = g.groupby("seed").apply(lambda s: pd.Series({"f": s[s.label == 0][col].mean(),
                                                                   "t": s[s.label == 1][col].mean()}),
                                              include_groups=False)
                fpr.append(per.f.mean())
                tpr.append(per.t.mean())
            ax.plot(fpr, tpr, color=C[d], lw=1.4 if d == "ours" else 0.8, marker="o", ms=3, label=LABEL[d])
        ax.plot([0, 0.12], [0, 0.12], color=C["grey"], ls=":", lw=0.6)
        for a in ALPHAS:
            ax.axvline(a, color="#E5E5E5", lw=0.6, zorder=0)
            ax.text(a, 1.0, rf"$\alpha$={a:g}", transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=5.4)
        ax.set_xlabel("Empirical false-alarm rate (clean test trials)")
        ax.set_ylabel("Detection rate (attacked trials)")
        ax.set_xlim(0, 0.13)
        ax.set_ylim(0, 1)
        ax.legend(loc="center right", frameon=False, fontsize=5.3, borderaxespad=0.1)
        ax.set_title("Highway corridor (measured, 5 seeds)", fontsize=6.6, pad=10)
        panel(ax, "b", x=-0.2)
        save(fig, "fig5_scspv_trilogy_synthesis")


if __name__ == "__main__":
    main()
