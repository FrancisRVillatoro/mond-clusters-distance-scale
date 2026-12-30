"""Read the values plotted in the article and its supporting information.

The figures of both PDF files are vector graphics, so the coordinates of the
curves and symbols are read directly from the drawing commands and converted
with the tick marks of each panel. The files are not distributed here. They can
be downloaded from https://doi.org/10.1073/pnas.2630246123

Usage:  python read_published_figures.py pnas.2630246123.pdf pnas.2630246123.sapp.pdf

Output: data/published_curves.csv   Fig. 2 and Figs. S1 to S17 (106 clusters)
        data/published_fig3.csv     Fig. 3
"""

import csv
import re
import sys

import numpy as np
import pdfplumber

from clusters import DATA, R_MIN, read_catalog

BLACK, RED, GREEN, BLUE = (0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)

# Mass profiles, Fig. 2 (page 5 of the article) and Figs. S1 to S17 (pages 3 to
# 19 of the supporting information). The profiles are drawn at 80 logarithmic
# steps from 20 kpc to the end of the axis. The first labelled ticks are
# log r = 1.5 and log M = 11, in steps of 0.5 and 1 except in one panel.
FIG2_CLUSTERS = ["2A0335", "A0085", "A0119", "A0133", "A0262", "A0399"]
STEPS = 80
PROFILE_TICKS = dict(x0=1.5, dx=0.5, y0=11, dy=1)
OTHER_TICKS = {"OPHIUCHU": dict(x0=1.5, dx=0.5, y0=12, dy=2)}
CURVES = {"newtonian": BLACK, "visible": RED, "missing": GREEN, "missing_density": BLUE}
DENSITY_OFFSET = 6                   # right-hand axis = left-hand axis - 6

# Fig. 3 (page 6 of the article): the three panels used here
FIG3_X = [(53.71, 146.61), (187.37, 280.26)]
FIG3_Y = [(35.57, 114.76), (155.55, 234.70)]
FIG3_PANELS = {(0, 0): dict(x0=13, dx=1, y0=13, dy=1),       # M500, MMOND
               (0, 1): dict(x0=13, dx=1, y0=12, dy=1),       # M500, Mdark
               (1, 1): dict(x0=12, dx=1, y0=12, dy=1)}       # Mvis, Mdark


def color(c):
    return tuple(round(float(v)) for v in c) if c is not None else None


def inside(points, frame, margin):
    x0, x1, y0, y1 = frame
    return all(x0 - margin <= x <= x1 + margin and y0 - margin <= y <= y1 + margin
               for x, y in points)


def segments(page):
    return [(*line["pts"][0], *line["pts"][-1], color(line["stroking_color"]))
            for line in page.lines]


def frames(segs):
    """Frames of the panels of a page, by rows."""
    sides = {}
    for x0, y0, x1, y1, c in segs:
        if c == BLACK and abs(y0 - y1) < 0.01 and abs(x0 - x1) > 100:
            sides.setdefault((round(min(x0, x1), 2), round(max(x0, x1), 2)), set()).add(y0)
    out = []
    for (x0, x1), ys in sides.items():
        ys = sorted(ys)
        out += [(x0, x1, top, bottom) for top, bottom in zip(ys[::2], ys[1::2])]
    return sorted(out, key=lambda f: (round(f[2]), f[0]))


def axes(segs, frame, ticks, tol):
    """Functions that convert page coordinates into axis values."""
    x0, x1, top, bottom = frame
    black = [s for s in segs if s[4] == BLACK]
    tx = [(s[0], abs(s[3] - s[1])) for s in black if abs(s[0] - s[2]) < 0.01
          and min(abs(s[1] - bottom), abs(s[3] - bottom)) < tol]
    ty = [(s[1], abs(s[2] - s[0])) for s in black if abs(s[1] - s[3]) < 0.01
          and min(abs(s[0] - x0), abs(s[2] - x0)) < tol]
    major = []
    for t in (tx, ty):
        t = [(p, size) for p, size in t if 0.5 < size < 8]
        longest = max(size for _, size in t)
        major.append(sorted({round(p, 3) for p, size in t if size > 0.8 * longest}))
    xs, ys = major[0], major[1][::-1]
    fx = np.polyfit(xs, ticks["x0"] + ticks["dx"] * np.arange(len(xs)), 1)
    fy = np.polyfit(ys, ticks["y0"] + ticks["dy"] * np.arange(len(ys)), 1)
    return lambda x: np.polyval(fx, x), lambda y: np.polyval(fy, y)


def profile(segs, log_end):
    """Values of a curve at the radii of the profile, by step number.

    A curve joins the values at consecutive radii. Dashed lines, tick marks and
    labels do not, except for a few isolated strokes that are left out because
    they are not connected to others.
    """
    step = (log_end - np.log10(R_MIN)) / STEPS
    links = {}
    for x0, y0, x1, y1 in segs:
        i, j = (x0 - np.log10(R_MIN)) / step, (x1 - np.log10(R_MIN)) / step
        if round(j) - round(i) == 1 and max(abs(i - round(i)), abs(j - round(j))) < 0.15:
            links.setdefault(round(i), []).append((y0, y1))
    chains = []
    for i in sorted(links):
        for y0, y1 in links[i]:
            for chain in chains:
                last = max(chain)
                if last == i and abs(chain[last] - y0) < 0.01:
                    chain[i + 1] = y1
                    break
            else:
                chains.append({i: y0, i + 1: y1})
    return [c for c in chains if len(c) > 3]


def read_profiles(page, clusters, figure):
    segs, rows = segments(page), []
    panels = frames(segs)
    assert len(panels) == len(clusters)
    for cluster, frame in zip(clusters, panels):
        panel = [s for s in segs if inside((s[:2], s[2:4]), frame, 0.02)]
        fx, fy = axes(panel, frame, OTHER_TICKS.get(cluster, PROFILE_TICKS), 0.02)
        end = fx(frame[1])
        values = {}
        for name, col in CURVES.items():
            s = [(fx(t[0]), fy(t[1]), fx(t[2]), fy(t[3])) for t in panel if t[4] == col]
            chains = profile(s, end)
            if col == BLACK:           # the other black lines are dashed
                chains = [max(chains, key=len)]
            shift = DENSITY_OFFSET if col == BLUE else 0
            values[name] = {i: 10**(y - shift) for c in chains for i, y in c.items()}
        for i in range(1, STEPS + 1):
            r = R_MIN * (10**end / R_MIN)**(i / STEPS)
            rows.append([cluster, figure, f"{r:.3f}"]
                        + [f"{values[n][i]:.4e}" if i in values[n] else "" for n in CURVES])
    return rows


def read_fig3(page):
    catalog = read_catalog()
    kind = {n: BLUE if c["mdot"] == 0 else (GREEN if c["mdot"] < 60 else RED)
            for n, c in catalog.items()}
    symbols = []
    for curve in page.curves:
        if curve["fill"]:
            p = [curve["pts"][0]]
            p += [q for q in curve["pts"] if np.hypot(q[0] - p[0][0], q[1] - p[0][1]) > 1e-3]
            symbols.append((*np.mean(p, axis=0), color(curve["non_stroking_color"])))
    segs, panel = segments(page), {}
    for (row, col), ticks in FIG3_PANELS.items():
        frame = (*FIG3_X[col], *FIG3_Y[row])
        fx, fy = axes([s for s in segs if inside((s[:2], s[2:4]), frame, 0.05)], frame, ticks, 0.05)
        panel[row, col] = [(fx(x), fy(y), c) for x, y, c in symbols
                           if inside([(x, y)], frame, 3)]
    # The symbols are drawn in the order of the catalog. Two clusters have no
    # symbol in the first panel.
    points, mond = {}, iter(panel[0, 0])
    current = next(mond)
    for (name, c), dark, vis in zip(catalog.items(), panel[0, 1], panel[1, 1], strict=True):
        assert dark[2] == vis[2] == kind[name]
        points[name] = dict(M500=dark[0], M_mond=None, M_vis=vis[0], M_dark=dark[1])
        if current and current[2] == kind[name] and abs(current[0] - dark[0]) < 0.004:
            points[name]["M_mond"] = current[1]
            current = next(mond, None)
    assert current is None
    return points


def main(article, supplement):
    with pdfplumber.open(article) as doc:
        rows = read_profiles(doc.pages[4], FIG2_CLUSTERS, "2")
        points = read_fig3(doc.pages[5])
    with pdfplumber.open(supplement) as doc:
        for page in doc.pages[2:]:
            caption = re.search(r"Fig\. (S\d+)\. (.*)", page.extract_text(x_tolerance=1.5))
            clusters = [n.strip().replace("NGc", "NGC") for n in caption[2].split(",")]
            rows += read_profiles(page, clusters, caption[1])
    with open(DATA / "published_curves.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["cluster", "figure", "radius_kpc", *CURVES])
        w.writerows(rows)
    with open(DATA / "published_fig3.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["cluster", "log_M500", "log_M_mond", "log_M_vis", "log_M_dark"])
        w.writerows([n] + ["" if v is None else f"{v:.4f}" for v in p.values()]
                    for n, p in points.items())


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(*sys.argv[1:])
