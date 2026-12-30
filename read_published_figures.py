"""Read the values plotted in Figs. 2 and 3 of the article from its PDF.

The figures of the journal PDF are vector graphics, so the coordinates of the
curves and symbols are read directly from the drawing commands and converted
with the tick marks of each panel. The PDF is not distributed here. It can be
downloaded from https://doi.org/10.1073/pnas.2630246123

Usage:  python read_published_figures.py pnas.2630246123.pdf

Output: data/published_fig2.csv and data/published_fig3.csv
"""

import csv
import sys

import numpy as np
import pdfplumber

from clusters import DATA, read_catalogue

BLACK, RED, GREEN, BLUE = (0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)

# Fig. 2 (page 5): panel frames in points and first labelled tick of each axis
FIG2_X = [(114.953, 260.933), (342.624, 488.604)]
FIG2_Y = [(81.914, 204.538), (286.287, 408.852), (490.601, 613.225)]
FIG2_CLUSTERS = ["2A0335", "A0085", "A0119", "A0133", "A0262", "A0399"]
FIG2_TICKS = dict(x0=1.5, dx=0.5, y0=11, dy=1)
DENSITY_OFFSET = 6                   # right-hand axis = left-hand axis - 6

# Fig. 3 (page 6): the three panels used here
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


def segments(page, frame, margin):
    out = []
    for line in page.lines:
        p, q = line["pts"][0], line["pts"][-1]
        if inside((p, q), frame, margin):
            out.append((*p, *q, color(line["stroking_color"])))
    return out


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


def follow(segs):
    """Vertices of the curve that starts at the left end of a set of segments.

    Axes, dashed lines and labels are not connected to it, so the longest chain
    of connected segments is the curve.
    """
    start = min(s[0] for s in segs)
    best = []
    for s in (s for s in segs if s[0] - start < 0.003):
        chain, rest = [s], [t for t in segs if t is not s]
        while True:
            x, y = chain[-1][2:4]
            nxt = [t for t in rest if abs(t[0] - x) < 0.0015 and abs(t[1] - y) < 0.004]
            if not nxt:
                break
            chain.append(nxt[0])
            rest.remove(nxt[0])
        if len(chain) > len(best):
            best = chain
    return [best[0][:2]] + [s[2:4] for s in best]


def read_fig2(page):
    rows = []
    for k, cluster in enumerate(FIG2_CLUSTERS):
        frame = (*FIG2_X[k % 2], *FIG2_Y[k // 2])
        segs = segments(page, frame, 0.02)
        fx, fy = axes(segs, frame, FIG2_TICKS, 0.02)
        for name, col in (("newtonian", BLACK), ("visible", RED), ("missing", GREEN),
                          ("missing_density", BLUE)):
            s = [(fx(t[0]), fy(t[1]), fx(t[2]), fy(t[3])) for t in segs if t[4] == col]
            if col == BLACK:           # leave out the frame and the tick marks
                s = [t for t in s if t[0] > 1.31 and 0.012 < t[2] - t[0] < 0.035]
            shift = DENSITY_OFFSET if col == BLUE else 0
            rows += [(cluster, name, 10**x, 10**(y - shift)) for x, y in follow(s)]
    return rows


def read_fig3(page):
    catalogue = read_catalogue()
    kind = {n: BLUE if c["mdot"] == 0 else (GREEN if c["mdot"] < 60 else RED)
            for n, c in catalogue.items()}
    symbols = []
    for curve in page.curves:
        if curve["fill"]:
            p = [curve["pts"][0]]
            p += [q for q in curve["pts"] if np.hypot(q[0] - p[0][0], q[1] - p[0][1]) > 1e-3]
            symbols.append((*np.mean(p, axis=0), color(curve["non_stroking_color"])))
    panel = {}
    for (row, col), ticks in FIG3_PANELS.items():
        frame = (*FIG3_X[col], *FIG3_Y[row])
        fx, fy = axes(segments(page, frame, 0.05), frame, ticks, 0.05)
        panel[row, col] = [(fx(x), fy(y), c) for x, y, c in symbols
                           if inside([(x, y)], frame, 3)]
    # The symbols are drawn in the order of the catalogue. Two clusters have no
    # symbol in the first panel.
    points, mond = {}, iter(panel[0, 0])
    current = next(mond)
    for (name, c), dark, vis in zip(catalogue.items(), panel[0, 1], panel[1, 1], strict=True):
        assert dark[2] == vis[2] == kind[name]
        points[name] = dict(M500=dark[0], M_mond=None, M_vis=vis[0], M_dark=dark[1])
        if current and current[2] == kind[name] and abs(current[0] - dark[0]) < 0.004:
            points[name]["M_mond"] = current[1]
            current = next(mond, None)
    assert current is None
    return points


def main(pdf):
    with pdfplumber.open(pdf) as doc:
        curves, points = read_fig2(doc.pages[4]), read_fig3(doc.pages[5])
    with open(DATA / "published_fig2.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["cluster", "curve", "radius_kpc", "value"])
        w.writerows((c, n, f"{r:.3f}", f"{v:.4e}") for c, n, r, v in curves)
    with open(DATA / "published_fig3.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["cluster", "log_M500", "log_M_mond", "log_M_vis", "log_M_dark"])
        w.writerows([n] + ["" if v is None else f"{v:.4f}" for v in p.values()]
                    for n, p in points.items())


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
