"""Shared figure style: scholar-viz IEEE preset, overridden to Times New Roman, white background,
400 DPI PNG + vector PDF."""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = Path("figures")
DPI = 400
# Okabe-Ito (colour-blind safe); ours always in vermilion
C = {"ours": "#D55E00", "ekf": "#0072B2", "flat": "#009E73", "ocsvm": "#CC79A7", "lstm": "#E69F00",
     "grey": "#7F7F7F", "sky": "#56B4E9", "yellow": "#F0E442", "black": "#000000"}
LABEL = {"ekf": "EKF innovation gate", "flat": "Flat-road kinematic", "ocsvm": "One-class SVM",
         "lstm": "LSTM autoencoder", "ours": "Conformal AASHTO (ours)"}


@contextmanager
def ieee():
    try:
        from scholar_viz import journal_styles as js
        cm = js.journal_context("ieee")
    except ImportError:  # plotting still works without scholar-viz
        from contextlib import nullcontext
        cm = nullcontext()
    with cm as style:
        plt.rcParams.update({
            "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "mathtext.fontset": "stix", "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7.5,
            "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.2,
            "figure.facecolor": "#FFFFFF", "axes.facecolor": "#FFFFFF", "savefig.facecolor": "#FFFFFF",
            "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
            "lines.linewidth": 1.0, "pdf.fonttype": 42, "ps.fonttype": 42})
        yield style


def save(fig, name: str):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / f"{name}.png", dpi=DPI, facecolor="#FFFFFF", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUT / f"{name}.pdf", facecolor="#FFFFFF", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def panel(ax, letter, x=-0.14, y=1.04):
    ax.text(x, y, f"({letter})", transform=ax.transAxes, fontsize=8, fontweight="bold", va="bottom")
