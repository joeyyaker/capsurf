"""Independent reference for the surface shares, top of the metal included: 2D boundary elements in two media.   python scripts/two_media_bem.py [quick]

Silicon (es = 11.45) fills y < 0, vacuum y > 0.  Two strips at +-V (odd mode), each from x = a to x = a + w, gap g = 2a, film thickness T, square corners.
The planar interface is handled exactly by the half-space Green's function (image charge of strength beta = (1 - es)/(1 + es)), so the only unknown is the
free charge on the metal; a charge on the bottom face lies on the interface and the same kernel covers it.  Panels are flat, charge constant per panel,
collocation at the midpoint, all panel integrals of ln r and its gradient exact.  Panels are graded geometrically towards every corner.

Shares, layers 3 nm thick, permittivity 10, the 3 nm nearest each corner left out (as capsurf/examples/film_thickness.py):
    MS (under the metal)   t / eps_l * integral of sigma^2 over the bottom face          (the normal displacement is continuous)
    MA (top and sides)     t / eps_l * integral of sigma^2 over top and both sides
    SA (bare silicon)      t * (eps_l E_t^2 + E_n^2 / eps_l) on the bare surface, field taken on the vacuum side
each divided by Q V0 (twice the half-system's energy, as the integrals are over the half-system too).
Rule: participation(X, Layer(...), es, gap, width) with X = d ln C / d b from two solves with every edge moved by +-d; c = process_constant(...).

EXPECTED before running (written 17 Dec 2026, before any of the solves below):

1. Validation, strips of zero thickness on the interface, against the exact conformal map, three panel sets, panel sizes halved each time:
   a. C within 0.1 % of (1 + es) K(k') / K(k), k = g / (g + 2 w), at the finest set, the error falling with each halving.
   b. sigma within 1 % of the exact density A / sqrt((x^2 - a^2)(b^2 - x^2)) (A from the exact C) at every panel midpoint further than 0.1 um from an edge.
   c. integral of sigma^2 over [a + r, b - r], r = 3 nm, within 1 % of the same integral of the exact density.
   PASS if all three hold for g = 10, 30, 90 um with w = 150 um.
2. Thick films, convergence: every share changes by less than 1 % between the two finest panel sets.
3. Cross-check with the finite elements of film_thickness.py (es 11.7, g 40, w 150, film 0.2 um; open box there, open space here):
   c within 0.15 of MS 5.31, MA 13.26, SA 5.50.
4. Geometry independence: for one film, MS and SA constants within +-0.25 of their mean over g in {10, 30, 90} and w in {60, 150, 400}
   (shares within about 2 %).  The same test decides the question for MA: one constant if MA passes it, otherwise not, and then the spread is reported.
   No outcome for MA is expected; film_thickness.py found 22 to 26 % against Acharya 2026 on top of the metal, which is what this run is for.

RESULT (17 Dec 2026, data/bem/two_media.json, 1.5 minutes on 4 cores):
1. PASS.  Finest of three sets: C within 0.0004 %, sigma within 0.04 %, sigma^2 integral within 0.01 %, for g = 10, 30, 90 um.
2. PASS after one fix.  The first run cut whole panels at 3 nm and MA moved 1.9 % between the two finest sets; cutting each panel at the exact point
   (``kept``) brings every share below 0.1 %.  No pass mark changed.
3. PASS.  MS 5.29, MA 13.38, SA 5.53 against 5.31, 13.26, 5.50.
4. PASS, MA included.  Mean c and largest departure over the nine drawings:
       film 0.1 um:  MS 5.45 +- 0.13   MA 12.49 +- 0.12   SA 5.69 +- 0.13
       film 0.2 um:  MS 5.32 +- 0.13   MA 13.40 +- 0.11   SA 5.56 +- 0.13
   The departures are the same number for all three surfaces in each drawing (largest for w = 60 with g = 30 or 90), so they come from the reach R in
   the rule, not from the top of the metal.  MA has one constant per film; it moves by 0.9 between 0.1 and 0.2 um films, MS and SA by 0.13.
   The rule with FILM (MS 5.3, MA 12.7, SA 5.6), against these shares: MS -3.0 to +0.7 %, SA -2.4 to +1.4 %, MA +0.5 to +1.8 % (0.1 um film) and
   -4.7 to -3.5 % (0.2 um film).  So the 22 to 26 % against Acharya 2026 on top of the metal does not come from the drawing; it is in their structure
   or their definition of the top layer, which this run cannot see.
"""
import json
import sys
from math import pi
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.special import ellipk

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from capsurf import FILM, Layer, participation, process_constant, slope   # noqa: E402

ES, TL, EL, SKIP = 11.45, 3e-3, 10.0, 3e-3


def graded(L, n, h0):
    """n panels on [0, L], h0 at both ends, geometric growth in between (provenance/bem/bem.py)"""
    m = n // 2
    r = 1.0
    for _ in range(300):
        f = h0 * (r ** m - 1) / (r - 1) if r != 1 else h0 * m
        r = r * (L / 2 / f) ** (1 / m) if f > 0 else 1.1
    h = h0 * r ** np.arange(m)
    h *= (L / 2) / h.sum()
    return np.concatenate([[0], np.cumsum(np.concatenate([h, h[::-1]]))])


def panels(a, w, T, n_long, n_short, h0):
    """[(A, B)] around one strip, with a label per panel: bottom, outer, top, inner (T = 0: bottom only)"""
    xs = a + graded(w, n_long, h0)
    P = [((xs[i], 0.0), (xs[i + 1], 0.0)) for i in range(n_long)]
    lab = ["bottom"] * n_long
    if T > 0:
        ys = graded(T, n_short, min(h0, T / 50))
        P += [((a + w, ys[i]), (a + w, ys[i + 1])) for i in range(n_short)]
        P += [((xs[i], T), (xs[i - 1], T)) for i in range(n_long, 0, -1)]
        P += [((a, ys[i]), (a, ys[i - 1])) for i in range(n_short, 0, -1)]
        lab += ["outer"] * n_short + ["top"] * n_long + ["inner"] * n_short
    return np.array(P), np.array(lab)


def _local(p, A, B):
    """points p (m, 2) against panels A, B (n, 2): length, tangent, along-coordinate s0 and signed normal distance hs, shapes (m, n)"""
    d = B - A
    L = np.hypot(d[:, 0], d[:, 1])
    t = d / L[:, None]
    rel = p[:, None, :] - A[None, :, :]
    s0 = rel[..., 0] * t[:, 0] + rel[..., 1] * t[:, 1]
    hs = rel[..., 0] * -t[:, 1] + rel[..., 1] * t[:, 0]
    return L, t, s0, hs


def logint(p, A, B):
    """integral over each panel of ln|p - r| ds, exact"""
    L, _, s0, hs = _local(p, A, B)
    h = np.abs(hs)

    def F(u):
        r2 = u * u + h * h
        out = 0.5 * u * np.log(np.where(r2 > 0, r2, 1.0)) - u
        return out + np.where(h > 0, h * np.arctan(u / np.where(h > 0, h, 1.0)), 0.0)
    return F(L[None, :] - s0) - F(-s0)


def gradlogint(p, A, B):
    """gradient in p of the same integral: ln(rA / rB) along the panel plus the signed angle it subtends across it"""
    L, t, s0, hs = _local(p, A, B)
    ra2, rb2 = s0 ** 2 + hs ** 2, (s0 - L) ** 2 + hs ** 2
    along = 0.5 * np.log(ra2 / rb2)
    across = np.arctan2(hs * L, hs ** 2 + s0 * (s0 - L))
    n = np.stack([-t[:, 1], t[:, 0]], 1)
    return along[..., None] * t[None] + across[..., None] * n[None]


def images(A, B, beta):
    """(A, B, weight): the panel, its dielectric image, and the odd mirror of both"""
    fy, fx = np.array([1.0, -1.0]), np.array([-1.0, 1.0])
    return [(A, B, 1.0), (A * fy, B * fy, beta), (A * fx, B * fx, -1.0), (A * fx * fy, B * fx * fy, -beta)]


def solve(a, w, T, es=ES, level=1):
    """charge per panel for V = +1 on the strip at x > 0 (and -1 on its mirror), units eps0 = 1"""
    n_long, n_short, h0 = 120 * 2 ** level, 30 * 2 ** level, 4e-5 / 2 ** level
    P, lab = panels(a, w, T, n_long, n_short, h0)
    A, B = P[:, 0], P[:, 1]
    M = (A + B) / 2
    beta = (1 - es) / (1 + es)
    G = sum(c * logint(M, a_, b_) for a_, b_, c in images(A, B, beta))
    sig = np.linalg.solve(-G / (2 * pi), np.ones(len(P)))
    L = np.hypot(*(B - A).T)
    return dict(P=P, lab=lab, sig=sig, L=L, Q=float(sig @ L), beta=beta)


def field(r, p):
    """E (m, 2) at points p in the vacuum or on the interface, from the solved charges"""
    A, B = r["P"][:, 0], r["P"][:, 1]
    g = sum(c * gradlogint(p, a_, b_) for a_, b_, c in images(A, B, r["beta"]))
    return (g * r["sig"][None, :, None]).sum(1) / (2 * pi)


def kept(r, corners, skip=SKIP):
    """length of each panel further than skip from every corner.  Each panel lies on a line through its face's end corners, so the distance to the
    nearest corner is linear along it and the cut falls at an exact point (cutting whole panels instead moved MA by 2 % between panel sets)."""
    P = r["P"]
    d = np.stack([np.min([np.hypot(*(P[:, k] - c).T) for c in corners], 0) for k in (0, 1)], 1)
    lo, hi = d.min(1), d.max(1)
    return np.clip((hi - np.maximum(lo, skip)) / np.maximum(hi - lo, 1e-300), 0, 1) * r["L"]


def gauss_graded(lo, hi, toward_lo, toward_hi, h0=1e-4, n=8):
    """Gauss points and weights on [lo, hi], intervals graded geometrically toward the ends asked for"""
    if toward_lo and toward_hi:
        mid = (lo + hi) / 2
        a1, w1 = gauss_graded(lo, mid, True, False, h0, n)
        a2, w2 = gauss_graded(mid, hi, False, True, h0, n)
        return np.concatenate([a1, a2]), np.concatenate([w1, w2])
    L = hi - lo
    edges = [0.0, h0]
    while edges[-1] < L:
        edges.append(min(L, edges[-1] * 1.25))
    e = np.array(edges)
    if toward_hi:
        e = L - e[::-1]
    e = lo + e
    x, wq = np.polynomial.legendre.leggauss(n)
    pts = ((e[1:] + e[:-1])[:, None] + (e[1:] - e[:-1])[:, None] * x) / 2
    wts = (e[1:] - e[:-1])[:, None] * wq / 2
    return pts.ravel(), wts.ravel()


def shares(a, w, T, es=ES, level=1, skip=SKIP):
    r = solve(a, w, T, es, level)
    b = a + w
    corners = [(a, 0.0), (b, 0.0), (a, T), (b, T)]
    keep = kept(r, corners, skip)
    s2 = r["sig"] ** 2 * keep
    MS = TL / EL * s2[r["lab"] == "bottom"].sum() / r["Q"]
    MA = TL / EL * s2[r["lab"] != "bottom"].sum() / r["Q"]
    x1, w1 = gauss_graded(0.0, a - skip, False, True)
    x2, w2 = gauss_graded(b + skip, b + 2e4 * max(b, 1.0), True, False)
    xs, ws = np.concatenate([x1, x2]), np.concatenate([w1, w2])
    E = field(r, np.stack([xs, np.full_like(xs, 1e-12)], 1))
    SA = TL * ((EL * E[:, 0] ** 2 + E[:, 1] ** 2 / EL) @ ws) / r["Q"]
    return dict(C=r["Q"], MS=MS, MA=MA, SA=SA, panels=len(r["L"]))


def rule_and_constants(g, w, T, es=ES, level=1):
    a = g / 2
    d = min(g, w) / 400 if min(g, w) < 40 else 0.1
    X = slope(solve(a + d, w - 2 * d, T, es, level)["Q"], solve(a - d, w + 2 * d, T, es, level)["Q"], d)
    s = shares(a, w, T, es, level)
    out = dict(gap=g, width=w, film=T, es=es, X=X, C=s["C"])
    for where in ("MS", "MA", "SA"):
        layer = Layer(where, TL, EL)
        out[where] = dict(direct=s[where], rule=participation(X, Layer(where, TL, EL, FILM[where]), es, gap=g, width=w),
                          c=process_constant(s[where], X, layer, es, gap=g, width=w))
    return out


def validate(g, w=150.0, es=ES):
    """zero-thickness strips against the conformal map"""
    a, b = g / 2, g / 2 + w
    k = g / (g + 2 * w)
    exact_C = (1 + es) * ellipk(1 - k ** 2) / ellipk(k ** 2)
    A = exact_C * b / ellipk(1 - (a / b) ** 2)                      # Q = A K(k1') / b with k1 = a / b, here Q = exact_C
    dens = lambda x: A / np.sqrt((x * x - a * a) * (b * b - x * x))                                        # noqa: E731
    exact_s2 = quad(lambda x: dens(x) ** 2, a + SKIP, b - SKIP, points=[a + 0.01, b - 0.01], limit=400)[0]
    rows = []
    for level in (0, 1, 2):
        r = solve(a, w, 0.0, es, level)
        x = r["P"].mean(1)[:, 0]
        far = (x - a > 0.1) & (b - x > 0.1)
        keep = kept(r, [(a, 0.0), (b, 0.0)])
        rows.append(dict(level=level, panels=len(x), C_err=r["Q"] / exact_C - 1, sigma_err=float(np.max(np.abs(r["sig"][far] / dens(x[far]) - 1))),
                         s2_err=float((r["sig"] ** 2 @ keep) / exact_s2 - 1)))
    return dict(gap=g, width=w, exact_C=exact_C, levels=rows)


if __name__ == "__main__":
    quick = "quick" in sys.argv
    file = ROOT / "data" / "bem" / "two_media.json"
    out = json.loads(file.read_text()) if file.exists() else {}
    if "validate" in sys.argv or not out.get("validation"):
        out["validation"] = [validate(g) for g in (10, 30, 90)]
        file.write_text(json.dumps(out, indent=1))
        for v in out["validation"]:
            print(f"gap {v['gap']}: " + " | ".join(f"{r['panels']} panels C {100 * r['C_err']:+.3f} % sigma {100 * r['sigma_err']:.2f} % s2 {100 * r['s2_err']:+.2f} %" for r in v["levels"]), flush=True)
    if "converge" in sys.argv or not out.get("convergence"):
        out["convergence"] = []
        for g, w, T in ((10, 60, 0.2), (90, 400, 0.1)):
            rows = [dict(level=lv, **shares(g / 2, w, T, level=lv)) for lv in (0, 1, 2)]
            out["convergence"].append(dict(gap=g, width=w, film=T, levels=rows))
            print(g, w, T, " | ".join(f"{r['panels']}: " + " ".join(f"{k} {float(r[k]):.6g}" for k in ('C', 'MS', 'MA', 'SA')) for r in rows), flush=True)
        file.write_text(json.dumps(out, indent=1))
    if "fe" in sys.argv or not out.get("fe_check"):
        out["fe_check"] = rule_and_constants(40, 150, 0.2, es=11.7, level=2)
        print("FE check", {w: round(out["fe_check"][w]["c"], 3) for w in ("MS", "MA", "SA")}, flush=True)
        file.write_text(json.dumps(out, indent=1))
    if not quick:
        out["cases"] = []
        for T in (0.1, 0.2):
            for g in (10, 30, 90):
                for w in (60, 150, 400):
                    row = rule_and_constants(g, w, T, level=2)
                    out["cases"].append(row)
                    print(f"film {T} gap {g:3d} width {w:3d}  " + "  ".join(f"{k}: direct {row[k]['direct'] * 1e4:.4f}e-4 rule {row[k]['rule'] / row[k]['direct'] - 1:+.3f} c {row[k]['c']:.2f}" for k in ("MS", "MA", "SA")), flush=True)
                    file.write_text(json.dumps(out, indent=1))
