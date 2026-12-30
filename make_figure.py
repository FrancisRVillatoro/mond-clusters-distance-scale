"""Draw the two panels of Fig. 1 of the Letter (fig1_left.pdf, fig1_right.pdf)."""

from dataclasses import replace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from clusters import (ARTICLE_INPUTS, PUBLISHED, R_RAMP, density_slope, evaluate_all,
                      gas_components, isothermal_mass, read_catalogue,
                      read_published_curves, read_published_points)

BLUE, ORANGE = "#257de0", "#f47230"          # published, recomputed
INK, GRAY, LIGHT = "#191919", "#666666", "#d9d9d9"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "mathtext.fontset": "custom", "mathtext.rm": "sans", "mathtext.it": "sans:italic",
    "mathtext.cal": "sans", "mathtext.bf": "sans:bold",
    "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    "axes.edgecolor": INK, "axes.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.minor.width": 0.4, "ytick.minor.width": 0.4, "pdf.fonttype": 42,
})
SIZE = (3.42, 2.75)                          # inches, one PNAS column wide
FRAME = dict(left=0.145, right=0.975, bottom=0.145, top=0.975)


def left_panel(catalogue):
    """Visible over MOND mass at R500, as published and with H0 = 70."""
    points = read_published_points()
    names = [n for n in catalogue if "log_M_mond" in points[n]]
    T = np.array([catalogue[n]["T_h"] for n in names])
    published = np.array([10**(points[n]["log_M_vis"] - points[n]["log_M_mond"]) for n in names])
    masses = evaluate_all(catalogue, replace(PUBLISHED, H0=70.0))
    new = np.array([masses[n]["visible"][-1] / masses[n]["mond"][-1] for n in names])

    fig, ax = plt.subplots(figsize=SIZE)
    fig.subplots_adjust(**FRAME)
    ax.vlines(T, new, published, color=LIGHT, lw=0.5, zorder=1)
    ax.axhline(1, color=INK, lw=0.8, zorder=2)
    ax.plot(T, published, "o", ms=4.2, mfc=BLUE, mec="white", mew=0.5, zorder=3,
            label=r"$H_0=50$ (published)")
    ax.plot(T, new, "s", ms=3.9, mfc=ORANGE, mec="white", mew=0.5, zorder=3,
            label=r"$H_0=70$ (recomputed)")
    ax.set(xscale="log", yscale="log", xlim=(0.6, 16), ylim=(0.045, 3.2),
           xlabel=r"Gas temperature $kT_\mathrm{h}$ (keV)",
           ylabel=r"Visible mass / MOND mass at $R_{500}$")
    ax.set_xticks([1, 2, 5, 10], ["1", "2", "5", "10"])
    ax.set_yticks([0.05, 0.1, 0.2, 0.5, 1, 2], ["0.05", "0.1", "0.2", "0.5", "1", "2"])
    ax.minorticks_off()
    ax.text(0.63, 2.55, "Visible mass above MOND mass", color=GRAY, fontsize=7, va="center")
    ax.legend(loc="lower right", frameon=False, handletextpad=0.2, borderaxespad=0.2,
              labelspacing=0.35, fontsize=7.5)
    fig.savefig("fig1_left.pdf")


def right_panel(catalogue):
    """Newtonian over isothermal mass in the cool-core clusters of Fig. 2."""
    curves = read_published_curves()
    fig, ax = plt.subplots(figsize=SIZE)
    fig.subplots_adjust(**FRAME)
    ax.axhline(0, color=INK, lw=0.8, zorder=1)
    ax.axvline(R_RAMP, color=LIGHT, lw=0.8, zorder=0)
    x = np.linspace(20, R_RAMP, 60)
    for name in ("2A0335", "A0133", "A0262", "A0085"):
        c = {**catalogue[name], **ARTICLE_INPUTS.get(name, {})}
        comps = gas_components(c, projection=False)
        r, mass = curves[name, "newtonian"]
        ratio = mass / (PUBLISHED.mass_factor * isothermal_mass(r, comps, c["T_h"]))
        keep = r < 30
        ax.plot(r[keep], ratio[keep], "o", ms=4.2, mfc=BLUE, mec="white", mew=0.5, zorder=3,
                label="Published curves" if name == "2A0335" else None)
        eq7 = x / R_RAMP * (1 - 1 / density_slope(x, comps))
        ax.plot(x, eq7, color=ORANGE, lw=1.5, zorder=2, solid_capstyle="round",
                label="Eq. 7, same temperature" if name == "2A0335" else None)
        ax.text(R_RAMP + 0.15, eq7[-1], name, fontsize=7.5, va="center", color=INK)
    ax.set(xlim=(20, 30), ylim=(-4.2, 1.6), xlabel=r"Radius $r$ (kpc)",
           ylabel="Newtonian mass / isothermal mass")
    ax.text(R_RAMP + 0.15, 1.42, "End of the temperature gradient", color=GRAY, fontsize=7,
            va="center")
    ax.text(29.9, -0.12, "Negative mass", color=GRAY, fontsize=7, ha="right", va="top")
    ax.legend(loc="lower right", frameon=False, handletextpad=0.5, borderaxespad=0.2,
              labelspacing=0.35, handlelength=1.3, fontsize=7.5)
    fig.savefig("fig1_right.pdf")


if __name__ == "__main__":
    data = read_catalogue()
    left_panel(data)
    right_panel(data)
