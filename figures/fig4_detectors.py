"""Fig. 4: precision-recall per curve stratum + time-to-detect, all detectors, 5 seeds.

Inputs: artifacts/trials_seed*.csv, artifacts/results_summary.json.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

from experiments.run_benchmark import SEEDS
from figures.style import C, LABEL, ieee, panel, plt, save

DETS = ["ekf", "flat", "ocsvm", "lstm", "ours"]
STRATA = [("tight", r"Tight curves, $150\leq R<300$ m"), ("moderate", r"Moderate curves, $300\leq R<800$ m"),
          ("tangent", r"Tangent, $R>1000$ m")]


def main():
    df = pd.concat([pd.read_csv(f) for f in (Path(f"artifacts/trials_seed{s}.csv") for s in SEEDS) if f.exists()])
    summ = json.loads(Path("artifacts/results_summary.json").read_text())
    with ieee():
        fig, axs = plt.subplots(2, 2, figsize=(7.16, 4.4))
        fig.subplots_adjust(hspace=0.42, wspace=0.25)
        for ax, (st, title), letter in zip(axs.flat[:3], STRATA, "abc"):
            g = df[df.stratum == st]
            prev = g[g.detector == "ours"].label.mean()
            ax.axhline(prev, color=C["grey"], ls=":", lw=0.6)
            for d in DETS:
                gd = g[g.detector == d]
                # average the per-seed PR curves on a common recall grid
                rg = np.linspace(0, 1, 101)
                ps = []
                for _, x in gd.groupby("seed"):
                    p, r, _ = precision_recall_curve(x.label, x.score)
                    ps.append(np.interp(rg, r[::-1], p[::-1]))
                ps = np.array(ps)
                ap = summ["by_stratum"][d][st]["ap"]
                lw = 1.4 if d == "ours" else 0.8
                ax.plot(rg, ps.mean(0), color=C[d], lw=lw, zorder=4 if d == "ours" else 3,
                        label=f"{LABEL[d]} (AP {ap['mean']:.2f}$\\pm${ap['std']:.2f})")
                if len(ps) > 1:
                    ax.fill_between(rg, ps.min(0), ps.max(0), color=C[d], alpha=0.12, lw=0)
            ax.set_xlim(0, 1)
            ax.set_ylim(0.4, 1.01)
            ax.set_xlabel("Recall")
            ax.set_ylabel("Precision")
            ax.set_title(title, fontsize=6.8)
            ax.legend(loc="lower left", frameon=False, fontsize=5.2, borderaxespad=0.1, handlelength=1.2)
            panel(ax, letter, x=-0.15)
        # (d) time to detect, median per seed, by stratum
        ax = axs[1, 1]
        off = np.linspace(-0.28, 0.28, len(DETS))
        for j, d in enumerate(DETS):
            for i, (st, _) in enumerate(STRATA):
                g = df[(df.detector == d) & (df.stratum == st) & (df.label == 1)]
                meds = [np.nanmedian(x.ttd_s.replace(np.inf, np.nan)) for _, x in g.groupby("seed")]
                meds = np.array([m for m in meds if np.isfinite(m)])
                if not len(meds):
                    continue
                x0 = i + off[j]
                ax.plot([x0, x0], [meds.min(), meds.max()], color=C[d], lw=0.8)
                ax.scatter([x0], [meds.mean()], s=14, color=C[d], zorder=3, ec="white", lw=0.3,
                           label=LABEL[d] if i == 0 else None)
        ax.set_xticks(range(3), ["tight", "moderate", "tangent"])
        ax.set_ylabel("Median time to detect (s)")
        ax.set_xlabel("Curve stratum")
        ax.set_title(r"Detected attacks at $\alpha=0.05$ (dot: mean over seeds; bar: range)", fontsize=6.8)
        ax.legend(loc="upper right", frameon=False, fontsize=5.2, borderaxespad=0.1)
        panel(ax, "d", x=-0.15)
        save(fig, "fig4_detectors_roc_pr_grid")


if __name__ == "__main__":
    main()
