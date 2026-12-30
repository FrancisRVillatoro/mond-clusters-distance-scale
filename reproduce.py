"""Compute every number quoted in the Letter and compare it with the printed text.

Each line shows the computed value and, in brackets, the value in the text of the
Letter or of the article. The program ends with an error if any of them differs.
"""

import sys
from dataclasses import replace

import numpy as np

from clusters import (A0, ARTICLE_INPUTS, G, PUBLISHED, R_RAMP, central_galaxy_mass, corrected,
                      density_slope, distance_catalogue, distance_flat, evaluate, evaluate_all,
                      gas_components, gas_mass, gbar_rar, isothermal_mass, read_catalogue,
                      read_published_curves, read_published_points, stellar_fraction)

COOL_CORE = ["2A0335", "A0085", "A0133", "A0262"]     # those of Fig. 2 of the article
different = []


def show(text, value, quoted=None, source="Letter"):
    print(f"  {text}: {value}" + (f"   [{source}: {quoted}]" if quoted is not None else ""))
    if quoted is not None and str(value) != str(quoted):
        different.append(text)


def largest_deviation(model, published):
    return max(abs(m / p - 1) for m, p in zip(model, published))


def article_model(catalogue, name):
    """Gas components and temperature with which the article draws a cluster."""
    c = {**catalogue[name], **ARTICLE_INPUTS.get(name, {})}
    return gas_components(c, projection=False), c["T_h"]


def radius_500(c):
    """Radius of mean density 500 times critical for the catalogue cosmology."""
    H2 = (50e-3)**2 * (1 + c["z"])**3
    return (2 * G * c["M500"] / (500 * H2))**(1 / 3)


def ratio(masses):
    """Median over the clusters of the missing mass over the visible mass at R500.

    As in the article, the missing mass is the maximum of its cumulative profile.
    """
    return np.median([m["missing"].max() / m["visible"][-1] for m in masses.values()])


def ratio_from_table(catalogue, H0):
    """Median missing over visible mass at R500 from the tabulated masses alone.

    The catalogue values of M500, R500 and gas mass are converted at fixed angular
    size and temperature. No gas model is needed.
    """
    out = []
    for c in catalogue.values():
        s = 1 if H0 == 50 else distance_flat(c["z"], H0) / distance_catalogue(c["z"])
        M500, R500 = c["M500"] * s, c["R500"] * s
        mond = R500**2 * A0 / G * gbar_rar(G * M500 / R500**2 / A0)
        visible = (c["M_gas"] * s**2.5 + stellar_fraction(M500) * M500
                   + central_galaxy_mass(M500))
        out.append(mond / visible - 1)
    return np.median(out)


def excess(masses, names):
    """Clusters whose visible mass exceeds the MOND mass at R500."""
    return sum(masses[n]["missing"][-1] < 0 for n in names)


def main():
    cat, points, curves = read_catalogue(), read_published_points(), read_published_curves()
    names = list(cat)
    plotted = [n for n in names if "log_M_mond" in points[n]]
    double = [n for n in names if "double" in cat[n]]

    print("Sample")
    show("clusters in the catalogue", len(cat), 106)
    show("clusters with visible and MOND masses in Fig. 3", len(plotted), 104)

    print("Consistency of the catalogue")
    show("gas fraction minus M_gas / M500, largest difference",
         f"{max(abs(c['f_gas'] - c['M_gas'] / c['M500']) for c in cat.values()):.3f}")
    show("R500 for H0 = 50 and Omega_m = 1 from M500, largest difference (%)",
         f"{100 * max(abs(radius_500(c) / c['R500'] - 1) for c in cat.values()):.1f}")

    print("Input data of the article (catalogue values for H0 = 50)")
    six = [n for n, curve in curves if curve == "visible"]
    last = largest_deviation([curves[n, "visible"][0][-1] for n in six],
                             [cat[n]["R500"] for n in six])
    show("last radius of Fig. 2 against catalogue R500, largest difference (%)", f"{100 * last:.2f}")
    total = np.array([10**points[n]["log_M500"] / cat[n]["M500"] for n in names])
    show("total mass of Fig. 3 against catalogue M500, median difference (%)",
         f"{100 * np.median(abs(total - 1)):.0f}", "4")
    show("clusters in which it is within 5%", sum(abs(total - 1) < 0.05))
    converted = evaluate_all(cat, replace(PUBLISHED, H0=70.0))
    lower = np.median([converted[n]["newton"][-1] / 10**points[n]["log_M500"] for n in names])
    show("median total mass after conversion to H0 = 70 over plotted one", f"{lower:.2f}")

    print("Reproduction of the published masses at R500")
    published = evaluate_all(cat, PUBLISHED)
    worst = 0
    for label, key, model in (("MOND", "log_M_mond", lambda m: m["mond"][-1]),
                              ("visible", "log_M_vis", lambda m: m["visible"][-1]),
                              ("missing", "log_M_dark", lambda m: m["missing"].max())):
        sel = [n for n in names if key in points[n]]
        dev = largest_deviation([model(published[n]) for n in sel],
                                [10**points[n][key] for n in sel])
        worst = max(worst, dev)
        show(f"{label} mass, largest deviation in {len(sel)} clusters (%)", f"{100 * dev:.1f}")
    show("all masses within 5%", worst < 0.05, True)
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
    new = converted
    show("median ratio of missing to visible mass", f"{ratio(new):.1f}", "1.4")
    show("more visible than MOND mass", excess(new, plotted), 1)
    declining = sum(m["missing"].argmax() < len(m["r"]) - 1 for m in new.values())
    show("clusters whose missing mass declines before R500", declining)
    show("over half of the sample", declining > len(cat) / 2, True)

    print("Gas model and stellar mass")
    for label, change in (("core-radius factor omitted, stellar fraction times gas mass", {}),
                          ("core-radius factor included", dict(projection=True)),
                          ("stellar fraction times total mass", dict(stars_of_total=True))):
        m = evaluate_all(cat, replace(PUBLISHED, **change))
        scatter = np.std([np.log10(m[n]["visible"][-1]) - points[n]["log_M_vis"] for n in names])
        show(f"scatter of reproduced over published visible mass (dex), {label}", f"{scatter:.3f}")
    show("clusters with two gas components", len(double), 49)
    gas = {p: np.array([gas_mass(cat[n]["R500"], gas_components(cat[n], p))[0] for n in double])
           for p in (False, True)}
    tabulated = np.array([cat[n]["M_gas"] for n in double])
    show("gas mass without over with the core-radius factor, median",
         f"{np.median(gas[False] / gas[True]):.1f}", "1.5")
    show("gas mass with the factor over catalogue gas mass, median",
         f"{np.median(gas[True] / tabulated):.2f}")
    show("gas mass without the factor over catalogue gas mass, median",
         f"{np.median(gas[False] / tabulated):.2f}")
    for label, change in (("core-radius factor included", dict(projection=True)),
                          ("stellar fraction times total mass", dict(stars_of_total=True))):
        show(f"median ratio of missing to visible mass with H0 = 50, {label}",
             f"{ratio(evaluate_all(cat, replace(PUBLISHED, **change))):.2f}")
    for H0, quoted in ((70.0, "1.1"), (67.4, "1.0"), (73.0, "1.3")):
        show(f"the same with both changes, nominal constants and H0 = {H0:g}",
             f"{ratio(evaluate_all(cat, corrected(H0))):.1f}", quoted)

    for H0 in (50, 70):
        show(f"ratio at R500 from the tabulated masses alone, H0 = {H0}",
             f"{ratio_from_table(cat, H0):.1f}")

    print("Temperature gradient in the four cool-core clusters of Fig. 2")
    radius, factor, eq7 = [], [], []
    for n in COOL_CORE:
        comps, T = article_model(cat, n)
        r, mass = curves[n, "newtonian"]
        q = mass / isothermal_mass(r, comps, T)
        q = q / q[r > R_RAMP].mean()
        inside = r < R_RAMP
        radius.extend(r[inside])
        factor.extend(q[inside])
        eq7.extend((r / R_RAMP * (1 - 1 / density_slope(r, comps)))[inside])
        print(f"    {n:7s} outside 24 kpc, plotted / isothermal mass within "
              f"{100 * abs(q[~inside] - 1).max():.1f}% of 1")
    slope, origin = np.polyfit(np.log(radius), np.log(factor), 1)
    show("inside, plotted / isothermal mass = (r / R)^p, p", f"{slope:.2f}")
    show("R (kpc)", f"{np.exp(-origin / slope):.0f}", "24")
    show("Eq. 7 / isothermal mass at the same radii, range",
         f"{min(eq7):.1f} to {max(eq7):.1f}")
    show("negative in all of them", max(eq7) < 0, True)
    core = [cat[n]["double"][0][2] if "double" in cat[n] else cat[n]["r_c"] for n in COOL_CORE]
    show("core radii (kpc)", f"{min(core):.0f} to {max(core):.0f}", "33 to 58")

    print("Density of the missing mass in the same clusters")
    outside = []
    for n in COOL_CORE:
        r, density = curves[n, "missing_density"]
        near = r < 40
        fall = -np.diff(np.log10(density[near])) / np.diff(np.log10(r[near]))
        k = fall.argmax()
        m = evaluate(n, cat[n], replace(PUBLISHED, ramp=False))
        x = m["r"][m["r"] < 40]
        smooth = np.gradient(m["missing"], m["r"])[:len(x)] / x**2
        flat = -np.diff(np.log10(smooth)) / np.diff(np.log10(x))
        k0 = np.searchsorted(x, 0.99 * r[k])
        print(f"    {n:7s} steepest decline between {r[k]:.1f} and {r[k + 1]:.1f} kpc, "
              f"d log rho / d log r = {-fall[k]:.1f} ({-flat[k0]:.1f} without the gradient)")
        r, missing = curves[n, "missing"]
        outside.append(100 * (1 - np.interp(30, r, missing) / missing.max()))
    show("plotted missing mass outside 30 kpc (%)",
         f"{min(outside):.0f} to {max(outside):.0f}", "84 to 93")

    if different:
        sys.exit("Different values: " + "; ".join(different))
    print("All the numbers agree.")


if __name__ == "__main__":
    main()
