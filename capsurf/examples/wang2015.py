"""Wang et al. 2015 (arXiv 1509.01854, APL 107, 162601): the rule against the participations of their four transmon designs.   Minutes, 2 GB.

In: the dimensions printed in their Fig. 1, sapphire 430 um thick (supplement), permittivity taken as 10, film 80 nm, layers of 3 nm and permittivity 10.  Out: share in the pads
(everything wider than 1 um), compared with "perimeter" + "interior" of their Table S1.  Two-pad designs in a cavity, no ground plane.

Not printed, so assumed: the length of design C's two coplanar strips (one number for all seven), its frame line (6 um), the heights of design B's inner fingers and
its round corners (made square).

Rule: p = weight * X * ln(R / r0); X from the pads' edges moved alone; R = 0.6 / X capped by gap and width; r0 = 5 nm, rule.py's value for a film on sapphire.
Against Table S1, pads: A -0.7 %, B +9.4 % (geometry partly assumed), D -14.1 %.  Design C: one length for all seven, 300 um (79 to 82 fF), fitted, brings them
within 7.4 % over a factor of seven in loss.  On the bare substrate the rule reads 3 to 16 % low, on top of the metal 5 to 10 times low.
The direct integral below uses no rule.  Rule against it: within 6 % on all ten designs.  D's leads: rule 1.76 to 1.85e-4, direct 1.82e-4, published 1.27e-4: not explained.
"""
import json
from pathlib import Path

import numpy as np

from capsurf import FILM, Layer, participation, slope
from capsurf.plates import E0, _corner, cells, layer_share

ES, SAPPHIRE, C_LENGTH = 10.0, 430.0, 300.0
MS = Layer("MS", 3e-3, 10.0, FILM["MS"])
# Table S1, in 1e-4: pads (perimeter, interior), leads beyond 10 um, totals without the first 1 um from the junction (MS, SA, MA)
TABLE = {"A": ((0.51, 0.32), 0.01, (0.99, 1.18, 0.11)), "B": ((0.88, 0.37), 0.19, (1.64, 2.02, 0.19)), "C30": ((2.33, 0.82), 0.09, (3.41, 4.01, 0.37)),
         "C20": ((2.83, 0.95), 0.09, (4.05, 4.72, 0.44)), "C15": ((3.37, 1.05), 0.09, (4.59, 5.36, 0.50)), "C10": ((4.23, 1.19), 0.09, (5.69, 6.63, 0.64)),
         "C6": ((6.05, 1.35), 0.09, (7.67, 8.96, 0.89)), "C3": ((11.1, 1.17), 0.09, (12.4, 14.6, 1.6)), "C1.5": ((19.7, 1.42), 0.09, (21.4, 23.4, 3.2)),
         "D": ((0.58, 0.36), 1.27, (2.40, 2.82, 0.41))}


def design(name, length=None):
    """Upper right quarter: (pad rectangles, lead rectangles), in um.  The junction is at the origin, the lower half carries the opposite voltage."""
    if name == "A":
        return [(0, 12.5, 15, 51), (0, 125, 50, 550)], [(0, 0.5, 0.5, 15.5)]
    if name == "B":
        pads = [(0, 7.5, 25, 290), (0, 30, 230, 290)]                                          # stem and the 60 um square
        for k in range(4):                                                                     # U-shaped fingers, 15 wide, 35 apart, outermost 450 x 450
            out, low = 225 - 50 * k, 40 + 50 * k
            pads += [(0, out, low, low + 15), (out - 15, out, low, 490 + 14 * k)]
        return pads, [(0, 0.5, 0.5, 25.5)]
    if name == "D":
        return [(0, 15, 350, 1751), (0, 45, 1750, 1840)], [(0, 0.5, 0.5, 350.5)]
    w = float(name[1:])
    return [(0, 3, 28, 911), (0, 40, 910, 990), (0, 63, 57, 63), (57, 63, w / 2, 60), (57, 60 + length, w / 2, 1.5 * w)], [(0, 0.5, 0.5, 28.5)]


def solve(rects, first, ratio=2.2, largest=90.0, most=11500):
    """Capacitance between the halves (fF), cells, charge density at 1 V between them.  Odd in y, even in x; image charges of the sapphire's back face."""
    c, own = cells([rects], first, ratio, largest)
    if len(c) > most:
        raise MemoryError(len(c))
    x, y, area, M, K = (c[:, 0] + c[:, 1]) / 2, (c[:, 2] + c[:, 3]) / 2, (c[:, 1] - c[:, 0]) * (c[:, 3] - c[:, 2]), 0, (ES - 1) / (ES + 1)
    for sx, sy in ((1, 1), (-1, 1), (1, -1), (-1, -1)):
        a, b = (c[:, k][None] - sx * x[:, None] for k in (0, 1))
        d, e = (c[:, k][None] - sy * y[:, None] for k in (2, 3))
        far = (sx * x[:, None] - x) ** 2 + (sy * y[:, None] - y) ** 2
        back = sum(K * (1 + K) * K ** (2 * n - 2) / np.sqrt(far + (2 * n * SAPPHIRE) ** 2) for n in range(1, 25)) * area
        M = M + sy * (_corner(b, e) - _corner(a, e) - _corner(b, d) + _corner(a, d) + back)
    s = np.linalg.solve(M / (2 * np.pi * E0 * (1 + ES)), np.full(len(c), 0.5))
    return 2 * (s * area).sum(), c, own, s


def moved(name, b, length=None, what="pads"):
    pads, leads = design(name, length)
    out = lambda r: (r[0] if r[0] == 0 else r[0] - b, r[1] + b, r[2] - b, r[3] + b)                                          # noqa: E731
    return ([out(r) for r in pads] if what == "pads" else pads) + ([(r[0], r[1] + b, r[2] - b, r[3]) for r in leads] if what == "leads" else leads)


def growth(name, length=None, what="pads"):
    small = 1.0 if what == "leads" else float(name[1:]) if name[0] == "C" else 15.0
    b = small / 50
    return slope(*(solve(moved(name, s * b, length, what), small / 8)[0] for s in (-1, 1)), b)


def rule(name, length=None):
    X = growth(name, length)
    gap, width = {"A": (None, None), "B": (None, 15.0), "D": (None, 30.0)}.get(name, (float(name[1:]),) * 2 if name[0] == "C" else (None, None))
    return X, participation(X, MS, ES, gap, width)


def direct(name, length=None):
    """The same share from the charge density on a fine mesh, without the rule."""
    pads, leads = design(name, length)
    small = min(6.0, {"A": 25.0, "B": 15.0, "D": 30.0}.get(name) or float(name[1:]))
    C, c, own, s = solve(pads + leads, small / (40 if name == "B" else 80), 3.2 if name == "B" else 2.5 if name == "C1.5" else 2.2)
    x, y, m = (c[:, 0] + c[:, 1]) / 2, (c[:, 2] + c[:, 3]) / 2, np.zeros(len(c), bool)
    for a, b, d, e in pads:
        m |= (x > a) & (x < b) & (y > d) & (y < e)
    whole = [(-b if a == 0 else a, b, d, e) for a, b, d, e in pads]                             # the mirror line is no edge
    return layer_share(c[m], own[m], s[m], C / 8, [whole], MS, ES, small / (12 if name == "B" else 20))


def far_leads(first=0.03):
    """Design D's 1 um leads from 10 um on, as in the table's third column."""
    pads = design("D")[0]
    at = lambda b: solve(pads + [(0, 0.5, 0.5, 10.0), (0, 0.5 + b, 10.0, 350.5)], first, 2.0)[0]                             # noqa: E731
    return MS.weight(ES) * slope(at(-0.02), at(0.02), 0.02) * MS.constant()                     # R = width = 1 um


def main():
    out = {}
    for name, (pads, _, total) in TABLE.items():
        L = C_LENGTH if name[0] == "C" else None
        known, (X, p), d = sum(pads) * 1e-4, rule(name, L), direct(name, L)
        out[name] = dict(X=X, rule=p, direct=d, published=known, SA_over_MS=(participation(X, Layer("SA", 3e-3, 10.0, FILM["SA"]), ES) / p, total[1] / total[0]),
                         MA_over_MS=(participation(X, Layer("MA", 3e-3, 10.0, FILM["MA"]), ES) / p, total[2] / total[0]))
        print(f"{name:5s} X {100 * X:6.3f} % per um, rule {p:.3e}, direct {d:.3e}, published {known:.3e}: rule {100 * (p / d - 1):+.1f} % from direct, "
              f"{100 * (p / known - 1):+.1f} % from published", flush=True)
    out["D leads"] = dict(rule=far_leads(), published=1.27e-4)
    print(f"D, 1 um leads beyond 10 um: rule {out['D leads']['rule']:.3e}, published 1.27e-4")
    Path(__file__).with_suffix(".json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
