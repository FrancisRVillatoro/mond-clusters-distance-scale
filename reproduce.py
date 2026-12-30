"""Compute every number quoted in the Letter and compare it with the printed text.

Each line shows the computed value and, in brackets, the value in the text of the
Letter or of the article. The program ends with an error if any of them differs.

Usage:  python reproduce.py              all the numbers
        python reproduce.py --clusters   masses of each cluster, as published,
                                         reproduced and corrected
"""

import sys
from dataclasses import replace

import numpy as np

from clusters import (A0, ARTICLE_INPUTS, G, PUBLISHED, R_FACTOR, central_galaxy_mass, corrected,
                      density_slope, distance_catalog, distance_flat, evaluate, evaluate_all,
                      gas_components, gas_mass, gbar_rar, isothermal_mass,
                      mass_with_temperature_rise, read_catalog, read_published_curves,
                      read_published_points, stellar_fraction)

# Masses at R500 as plotted in Fig. 3 of the article. As there, the missing mass
# is the maximum of the cumulative difference between MOND and visible mass.
MASSES = {"MOND": ("log_M_mond", lambda m: m["mond"][-1]),
          "visible": ("log_M_vis", lambda m: m["visible"][-1]),
          "missing": ("log_M_dark", lambda m: m["missing"].max())}
different = []


def show(text, value, quoted=None, source="Letter"):
    print(f"  {text}: {value}" + (f"   [{source}: {quoted}]" if quoted is not None else ""))
    if quoted is not None and str(value) != str(quoted):
        different.append(text)


def article_gas(catalog, name, projection=False):
    """Gas components with which the article draws a cluster."""
    return gas_components({**catalog[name], **ARTICLE_INPUTS.get(name, {})}, projection)


def over_isothermal(catalog, curves, name, projection=False):
    """Plotted Newtonian mass over the mass of an isothermal gas."""
    r = curves[name]["radius_kpc"]
    comps = article_gas(catalog, name, projection)
    return curves[name]["newtonian"] / (
        PUBLISHED.mass_factor * isothermal_mass(r, comps, catalog[name]["T_h"]))


def first_core_radius(c):
    return c["double"][0][2] if "double" in c else c["r_c"]


def radius_500(c):
    """Radius of mean density 500 times critical for the catalog cosmology."""
    H2 = (50e-3)**2 * (1 + c["z"])**3
    return (2 * G * c["M500"] / (500 * H2))**(1 / 3)


def ratio(masses):
    """Median over the clusters of the missing mass over the visible mass at R500."""
    return np.median([m["missing"].max() / m["visible"][-1] for m in masses.values()])


def ratio_from_table(catalog, H0):
    """Median missing over visible mass at R500 from the tabulated masses alone.

    The catalog values of M500, R500 and gas mass are converted at fixed angular
    size and temperature. No gas model is needed.
    """
    out = []
    for c in catalog.values():
        s = 1 if H0 == 50 else distance_flat(c["z"], H0) / distance_catalog(c["z"])
        M500, R500 = c["M500"] * s, c["R500"] * s
        mond = R500**2 * A0 / G * gbar_rar(G * M500 / R500**2 / A0)
        visible = (c["M_gas"] * s**2.5 + stellar_fraction(M500) * M500
                   + central_galaxy_mass(M500))
        out.append(mond / visible - 1)
    return np.median(out)


def excess(masses, names):
    """Clusters whose visible mass exceeds the MOND mass at R500."""
    return sum(masses[n]["missing"][-1] < 0 for n in names)


def input_data(cat, points, curves):
    print("Sample")
    show("clusters in the catalog", len(cat), 106)
    show("clusters with visible and MOND masses in Fig. 3",
         sum("log_M_mond" in p for p in points.values()), 104)

    print("Consistency of the catalog")
    show("gas fraction minus M_gas / M500, largest difference",
         f"{max(abs(c['f_gas'] - c['M_gas'] / c['M500']) for c in cat.values()):.3f}")
    show("R500 for H0 = 50 and Omega_m = 1 from M500, largest difference (%)",
         f"{100 * max(abs(radius_500(c) / c['R500'] - 1) for c in cat.values()):.1f}")

    print("Profiles of the article (Fig. 2 and Figs. S1 to S17)")
    show("clusters", len(curves), 106)
    last = max(abs(curves[n]["radius_kpc"][-1] / cat[n]["R500"] - 1) for n in cat)
    show("last radius against catalog R500, largest difference (%)", f"{100 * last:.1f}")


def distance_scale(cat, points):
    plotted = [n for n in cat if "log_M_mond" in points[n]]
    print("Reproduction of the published masses at R500")
    published, worst = evaluate_all(cat, PUBLISHED), 0
    for label, (key, model) in MASSES.items():
        dev = [abs(model(published[n]) / 10**points[n][key] - 1) for n in cat if key in points[n]]
        worst = max(worst, *dev)
        show(f"{label} mass, deviation in {len(dev)} clusters (%)",
             f"largest {100 * max(dev):.1f}, median {100 * np.median(dev):.1f}")
    show("all the masses of all the clusters within 5%", worst < 0.05, True)
    for function, quoted in (("rar", "0.41"), ("standard", "0.53")):
        m = evaluate_all(cat, replace(PUBLISHED, interpolation=function)).values()
        show(f"mean missing over MOND mass, {function} interpolation",
             f"{np.mean([v['missing'].max() / v['mond'][-1] for v in m]):.2f}", quoted, "article")

    print("Published analysis (H0 = 50)")
    half = np.median([10**(p["log_M_dark"] - p["log_M_vis"]) for p in points.values()])
    show("median ratio of missing to visible mass, published points", f"{half:.1f}", "0.5")
    show("the same from the reproduction", f"{ratio(published):.1f}", "0.5")
    show("more visible than MOND mass, published points",
         sum(points[n]["log_M_vis"] > points[n]["log_M_mond"] for n in plotted), 36)
    show("the same from the reproduction", excess(published, plotted), 36)

    print("Same analysis with a flat universe, Omega_m = 0.3 and H0 = 70")
    new = evaluate_all(cat, replace(PUBLISHED, H0=70.0))
    show("median ratio of missing to visible mass", f"{ratio(new):.1f}", "1.4")
    show("more visible than MOND mass", excess(new, plotted), 1)
    declining = sum(m["missing"].argmax() < len(m["r"]) - 1 for m in new.values())
    show("clusters whose missing mass declines before R500", declining)
    show("over half of the sample", declining > len(cat) / 2, True)
    angle = evaluate_all(cat, replace(PUBLISHED, H0=70.0, fixed_angle=True))
    show("median ratio at the angular size of the catalog R500", f"{ratio(angle):.2f}")
    show("more visible than MOND mass there", excess(angle, plotted))


def visible_mass(cat, points, curves):
    print("Gas model and stellar mass")
    double = [n for n in cat if "double" in cat[n]]
    show("clusters with two gas components", len(double), 49)
    for projection in (False, True):
        dev = []
        for n in double:
            q = over_isothermal(cat, curves, n, projection)
            dev.append(100 * np.nanmax(abs(q[curves[n]["radius_kpc"] > R_FACTOR] - 1)))
        show(f"their Newtonian profiles, projection factors "
             f"{'included' if projection else 'omitted'}, largest deviation (%)",
             f"median {np.median(dev):.1f}, maximum {max(dev):.1f}")
    for label, change in (("gas mass", {}), ("total mass", dict(stars_of_total=True))):
        m = evaluate_all(cat, replace(PUBLISHED, **change))
        scatter = np.std([np.log10(m[n]["visible"][-1]) - points[n]["log_M_vis"] for n in cat])
        show(f"visible masses with the stellar fraction applied to the {label}, "
             f"scatter about the published ones (dex)", f"{scatter:.3f}")
    gas = {p: np.array([gas_mass(cat[n]["R500"], gas_components(cat[n], p))[0] for n in double])
           for p in (False, True)}
    tabulated = np.array([cat[n]["M_gas"] for n in double])
    show("gas mass without over with the projection factors, median",
         f"{np.median(gas[False] / gas[True]):.1f}", "1.5")
    show("gas mass with the factors over catalog gas mass, median",
         f"{np.median(gas[True] / tabulated):.2f}")
    show("clusters in which they agree within 5%", sum(abs(gas[True] / tabulated - 1) < 0.05))
    for label, change in (("projection factors included", dict(projection=True)),
                          ("stellar fraction times total mass", dict(stars_of_total=True))):
        show(f"median ratio of missing to visible mass with H0 = 50, {label}",
             f"{ratio(evaluate_all(cat, replace(PUBLISHED, **change))):.2f}")
    for H0, quoted in ((70.0, "1.1"), (67.4, "1.0"), (73.0, "1.3")):
        show(f"the same with both changes, nominal constants and H0 = {H0:g}",
             f"{ratio(evaluate_all(cat, corrected(H0))):.1f}", quoted)
    without = replace(corrected(70.0), central_galaxy=False)
    show("the same without the central galaxy (Eq. 11) and H0 = 70",
         f"{ratio(evaluate_all(cat, without)):.1f}")
    for H0 in (50, 70):
        show(f"ratio at R500 from the tabulated masses alone, H0 = {H0}",
             f"{ratio_from_table(cat, H0):.1f}")


def cool_core(cat, curves):
    cool = [n for n in cat if cat[n]["mdot"] > 0]
    print("Newtonian mass in the cool-core clusters (Mdot > 0)")
    show("clusters", len(cool), 50)
    radius, factor, dev = [], [], []
    for n in cool:
        r, q = curves[n]["radius_kpc"], over_isothermal(cat, curves, n)
        radius.extend(r[r < R_FACTOR])
        factor.extend(q[r < R_FACTOR])
        dev.append(np.nanmax(abs(q / np.minimum(r / R_FACTOR, 1) - 1)))
    slope, origin = np.polyfit(np.log(radius), np.log(factor), 1)
    show("inside, plotted / isothermal mass = (r / R)^p, p", f"{slope:.2f}")
    show("R (kpc)", f"{np.exp(-origin / slope):.0f}", "24")
    show("largest deviation from that factor at any radius (%)", f"{100 * max(dev):.1f}")

    print("Eq. 7 with the temperature described in the article")
    x = np.linspace(20, R_FACTOR, 41)
    ends = np.concatenate([np.arange(20.5, 60, 0.5), np.logspace(np.log10(60), 3.5, 60)])
    flat, highest, lowest = [], 0, np.inf
    for n in cool:
        comps = article_gas(cat, n)
        if density_slope(x, comps).max() < 1:
            flat.append(n)
            highest = max(highest, *(mass_with_temperature_rise(x[x < e], comps, e).max()
                                     for e in ends))
            r, q = curves[n]["radius_kpc"], over_isothermal(cat, curves, n)
            lowest = min(lowest, np.nanmin(q[r < R_FACTOR]))
    show("clusters with -d ln n / d ln r < 1 between 20 and 24 kpc", len(flat), 43)
    show("Eq. 7 / isothermal mass there, highest value for any end of the temperature rise",
         f"{highest:.3f}")
    show("below 80%", highest < 0.8, True)
    show("plotted / isothermal mass there, lowest value (%)", f"{np.floor(100 * lowest):.0f}", "87")

    print("Missing mass in the cool-core clusters")
    core, interval, steep, smooth, outside = [], [], [], [], []
    for n in cool:
        r, density = curves[n]["radius_kpc"], curves[n]["missing_density"]
        near = r < 32
        if np.isfinite(density[near]).all():        # plotted on both sides of 24 kpc
            m = evaluate(n, cat[n], replace(PUBLISHED, inner_factor=False))
            model = np.gradient(m["missing"], m["r"]) / m["r"]**2
            fall, without = (np.diff(np.log10(d[near])) / np.diff(np.log10(r[near]))
                             for d in (density, model))
            k = fall.argmin()
            core.append(first_core_radius(cat[n]))
            interval.append((r[k], r[k + 1]))
            steep.append(fall[k])
            smooth.append(without[k])
        missing = np.nan_to_num(curves[n]["missing"])
        outside.append(100 * (1 - np.interp(30, r, missing) / missing.max()))
    show("clusters with the density plotted on both sides of 24 kpc", len(core), 28)
    start, end = zip(*interval)
    show("radii between which the density falls most steeply (kpc)",
         f"{min(start):.1f} to {max(start):.1f} and {min(end):.1f} to {max(end):.1f}")
    show("d log rho / d log r there", f"{min(steep):.1f} to {max(steep):.1f}")
    show("the same without the factor r / 24 kpc", f"{min(smooth):.1f} to {max(smooth):.1f}")
    show("core radii (kpc)", f"{min(core):.0f} to {max(core):.0f}", "6 to 98")
    show("maximum missing mass outside 30 kpc, median (%)", f"{np.median(outside):.0f}", "98")


def cluster_table(cat, points):
    """Masses of each cluster in 10^13 Msun and deviations of the reproduction."""
    published, new = evaluate_all(cat, PUBLISHED), evaluate_all(cat, corrected(70.0))
    print(f"{'':10s}{'published (10^13 Msun)':>27s}{'reproduction (%)':>24s}"
          f"{'corrected, H0 = 70 (10^13 Msun)':>37s}")
    print(f"{'cluster':10s}" + "".join(f"{k:>9s}" for k in MASSES)
          + "".join(f"{k:>8s}" for k in MASSES) + f"{'R500/kpc':>10s}"
          + "".join(f"{k:>9s}" for k in MASSES))
    for n in cat:
        old = [10**points[n][key] if key in points[n] else np.nan for key, _ in MASSES.values()]
        dev = [100 * (model(published[n]) / m - 1) for m, (_, model) in zip(old, MASSES.values())]
        print(f"{n:10s}" + "".join(f"{m / 1e13:9.3f}" for m in old)
              + "".join(f"{d:+8.1f}" for d in dev) + f"{new[n]['R500']:10.0f}"
              + "".join(f"{model(new[n]) / 1e13:9.3f}" for _, model in MASSES.values()))


def main():
    cat, points, curves = read_catalog(), read_published_points(), read_published_curves()
    if sys.argv[1:] == ["--clusters"]:
        cluster_table(cat, points)
        return
    input_data(cat, points, curves)
    distance_scale(cat, points)
    visible_mass(cat, points, curves)
    cool_core(cat, curves)
    if different:
        sys.exit("Different values: " + "; ".join(different))
    print("All the numbers agree.")


if __name__ == "__main__":
    main()
