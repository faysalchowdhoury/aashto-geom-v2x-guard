"""Fig. 1: closed-loop kinematic-alignment rigidity and conformal attestation architecture.
Schematic only (no data values)."""
from __future__ import annotations

import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

from figures.style import C, ieee, plt, save


def box(ax, xy, w, h, title, body, fc, ec):
    x, y = xy
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.012,rounding_size=0.025",
                                fc=fc, ec=ec, lw=0.9, zorder=3))
    ax.text(x, y + h / 2 - 0.028, title, ha="center", va="top", fontsize=6.8, fontweight="bold", zorder=4)
    ax.text(x, y - 0.012, body, ha="center", va="center", fontsize=5.6, zorder=4, linespacing=1.25)


def arrow(ax, p, q, rad=0.0, color="#333333", lw=0.9, ls="-"):
    ax.add_patch(FancyArrowPatch(p, q, connectionstyle=f"arc3,rad={rad}", arrowstyle="-|>", mutation_scale=7,
                                 lw=lw, color=color, ls=ls, zorder=2, shrinkA=2, shrinkB=2))


def main():
    with ieee():
        fig, ax = plt.subplots(figsize=(7.16, 4.1))
        ax.set_xlim(0, 1.75)
        ax.set_ylim(0, 1.0)
        ax.set_aspect("equal")
        ax.axis("off")
        cx, cy, r = 0.98, 0.5, 0.36
        # ring of the closed loop
        ax.add_patch(Circle((cx, cy), r, fc="none", ec="#BBBBBB", lw=0.8, ls=(0, (3, 2)), zorder=1))
        # core: three rigid arms
        ax.add_patch(Circle((cx, cy), 0.125, fc="#FFF4EC", ec=C["ours"], lw=1.1, zorder=3))
        ax.text(cx, cy + 0.055, "Kinematic-alignment\nrigidity", ha="center", va="center", fontsize=6.4,
                fontweight="bold", zorder=4)
        # three rigid arms as labelled spokes on the rim
        for ang, lab, ha in ((90, "yaw arm", "center"), (210, "lateral arm", "right"), (330, "speed arm", "left")):
            a = np.deg2rad(ang)
            ax.plot([cx + 0.125 * np.cos(a), cx + 0.16 * np.cos(a)], [cy + 0.125 * np.sin(a), cy + 0.16 * np.sin(a)],
                    color=C["ours"], lw=1.6, zorder=4)
            ax.text(cx + 0.17 * np.cos(a), cy + 0.17 * np.sin(a) + (0.012 if ang == 90 else -0.012), lab,
                    ha=ha, va="center", fontsize=5.6, color=C["ours"], style="italic", zorder=4)
        ax.text(cx, cy - 0.022, r"$|\delta(T)|\leq\frac{\tau R^2}{v^2}J(L/R)$", ha="center", va="center",
                fontsize=6.2, zorder=4)
        ax.text(cx, cy - 0.07, "(Theorem 1)", ha="center", va="center", fontsize=5.4, style="italic", zorder=4)

        W, H = 0.30, 0.15
        nodes = {
            "map": (cx + r * np.cos(np.deg2rad(140)), cy + r * np.sin(np.deg2rad(140)) + 0.02),
            "arms": (cx + r * np.cos(np.deg2rad(40)), cy + r * np.sin(np.deg2rad(40)) + 0.02),
            "cbf": (cx + r * 1.12, cy - 0.02),
            "conf": (cx + r * np.cos(np.deg2rad(-45)), cy + r * np.sin(np.deg2rad(-45)) - 0.03),
            "dec": (cx + r * np.cos(np.deg2rad(-135)), cy + r * np.sin(np.deg2rad(-135)) - 0.03),
        }
        box(ax, nodes["map"], W, H, "Map matching (Frenet)", "GNSS/BSM $\\to(s_g,d_g)$\nlook-up $\\kappa(s_g),e(s_g),G(s_g)$",
            "#EAF4FB", C["ekf"])
        box(ax, nodes["arms"], W, H, "Arm residuals", "least-squares fits over 3/6/10 s\nbank arm $a_y+ge-v\\omega$, curvature arm",
            "#FFF4EC", C["ours"])
        box(ax, nodes["cbf"], 0.27, H, "AASHTO CBFs", "friction $h_f=g(e+f_{\\max})-|a_y|$\none-step reachable set",
            "#FFF4EC", C["ours"])
        box(ax, nodes["conf"], 0.33, H, "TCN quantiles + conformal",
            "bands from trusted context only\n$\\mathbb{P}(\\mathrm{false\\ flag})\\leq\\alpha$", "#FFF4EC", C["ours"])
        box(ax, nodes["dec"], W, H, "Attestation decision", "accept $\\to$ safe trajectory envelope\nflag $\\to$ degrade to IMU/camera",
            "#EEF7F1", C["flat"])
        # loop arrows (clockwise)
        arrow(ax, (nodes["map"][0] + W / 2, nodes["map"][1] + 0.02), (nodes["arms"][0] - W / 2, nodes["arms"][1] + 0.02), rad=-0.25)
        arrow(ax, (nodes["arms"][0] + 0.06, nodes["arms"][1] - H / 2), (nodes["cbf"][0], nodes["cbf"][1] + H / 2), rad=-0.2)
        arrow(ax, (nodes["cbf"][0], nodes["cbf"][1] - H / 2), (nodes["conf"][0] + 0.06, nodes["conf"][1] + H / 2), rad=-0.2)
        arrow(ax, (nodes["conf"][0] - W / 2, nodes["conf"][1]), (nodes["dec"][0] + W / 2, nodes["dec"][1]), rad=-0.25)
        arrow(ax, (nodes["dec"][0] - 0.05, nodes["dec"][1] + H / 2), (nodes["map"][0] - 0.05, nodes["map"][1] - H / 2),
              rad=-0.35, color=C["flat"], ls=(0, (3, 2)))
        ax.text(0.545, 0.40, "vehicle\ncontrol\nloop", ha="center", va="center", fontsize=5.6, color=C["flat"], style="italic")

        # external inputs (left column)
        ins = [(0.17, 0.85, "Roadway alignment", "OSM $\\kappa(s)$, 3DEP $G(s)$\nAASHTO $e(s)$, $f_{\\max}$, SSD", "#F2F2F2"),
               (0.17, 0.5, "Vehicle proprioception", "IMU $a_y,a_x$, gyro $\\omega$\nwheel speed $v$, lane camera", "#F2F2F2"),
               (0.17, 0.15, "GNSS / V2X BSM stream", "IEEE 1609.2-signed position\n(spoofable: drift, jump)", "#FBE9E7")]
        for x, y, t, b, fc in ins:
            box(ax, (x, y), 0.31, 0.16, t, b, fc, "#555555")
        arrow(ax, (0.325, 0.85), (nodes["map"][0] - W / 2, nodes["map"][1] + 0.03), rad=-0.1)
        arrow(ax, (0.325, 0.5), (cx - 0.127, cy), rad=0.0, color="#555555")
        ax.text(0.47, 0.515, r"$a_y,\omega,v$", ha="center", va="bottom", fontsize=5.6, color="#555555")
        arrow(ax, (0.325, 0.15), (nodes["map"][0] - 0.1, nodes["map"][1] - H / 2), rad=-0.35, color=C["ours"])
        ax.text(0.17, 0.035, "attacker", ha="center", fontsize=5.6, color=C["ours"], style="italic")
        save(fig, "fig1_aashto_cav_pipeline")


if __name__ == "__main__":
    main()
