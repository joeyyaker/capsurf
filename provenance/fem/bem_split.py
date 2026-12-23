"""The exact (boundary-element) field of the generic cells (CELLS.md), split by region: what share of the surface loss sits on the junction's leads?

    VECLIB_MAXIMUM_THREADS=4 nice -n 8 build/venv/bin/python -B bem_split.py [count|solve] [cell, default g1_100]

The second solver of the edge-rule paper (generic_exact.py: thin metal on a silicon half-space, piecewise-constant charge on a
graded grid) with its geometry taken from generic_cell_builder.cell_generic: the pocket, the pads, their leads as three
steps of the taper, and the coupling bars, readout and drive held at 0 V (clipped 10 um beyond the pocket) as in Palace's eigenmode cell.
Per region (pads, leads, bars, readout and drive, ground): the share beyond 0.3 um from every edge straight from the charge, and below 0.3 um
that region's own edge strength, read from its charge between 0.3 and 1.2 um. ``own_X``: the solver's own X on the one-neighbour cell.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
PKG = Path(__import__("os").environ.get("EDGERULE_PKG", "."))       # git archive origin/paper/edge-rule-results edgerule (b3b8b7c)
sys.path.insert(0, str(PKG))
import generic_exact as own                                 # noqa: E402
from generic_exact import ES, JUNCTION, LAYER               # noqa: E402
from edgerule.plates import _lines                           # noqa: E402
import generic_cell_builder as N                                   # noqa: E402

FRAME = 120.0                                               # ground kept around the pocket (the solver's own cell: 220)


def layout_generic(n: int, gap: float, leads: bool = True, b: float = 0.0, L: float = None) -> dict:
    """A generic cell (CELLS.md): pads, leads as three steps of the 10-to-4 um taper, everything else held at 0 V. ``b`` (um): every metal edge
    moved out by b, the pocket's edge in by b (as generic_cell_builder.grown), for the solver's own X. ``L`` (mm): another pad length (gap_family.py)."""
    lay = N.grown(N.cell_generic(n, gap * 1e-3, True, L), b * 1e-3) if b else N.cell_generic(n, gap * 1e-3, True, L)
    um = lambda r: tuple(1e3 * v for v in r)                 # noqa: E731
    g, G = N.GEN, gap / 2.0
    at, tip, base = 1e3 * g["lead_at"] - b, 1e3 * g["lead_tip"] + b, 1e3 * g["lead_base"] + b
    steps = [[], []]
    if leads:
        e = np.linspace(at, G, 4)
        for u, v in zip(e[:-1], e[1:]):
            half = tip + (base - tip) * ((u + v) / 2 - at) / (G - at)
            hi = v + 3 if v == G else v
            steps[0].append((-hi, -u, -half, half)); steps[1].append((u, hi, -half, half))
    pocket = um(lay["cuts"][0])
    near = lambda q: q[0] < pocket[1] and q[1] > pocket[0] and q[2] < pocket[3] and q[3] > pocket[2]           # noqa: E731
    clip = lambda q: (max(q[0], pocket[0] - 10), min(q[1], pocket[1] + 10), max(q[2], pocket[2] - 10), min(q[3], pocket[3] + 10))  # noqa: E731
    tied = {"bars": [clip(um(r)) for k, rs in lay["metal"].items() if k.startswith("bus") for r in rs if near(um(r))],
            "readout and drive": [clip(um(r)) for k in ("res", "line", "drive") for r in lay["metal"].get(k, []) if near(um(r))]}
    return dict(cuts=[pocket], pads=[[um(lay["metal"]["pad1"][0])], [um(lay["metal"]["pad2"][0])]], leads=steps, tied=tied, Cgap=gap)


def layout(key: str) -> dict:
    """A generic cell by name: "g<neighbours>_<gap>", "_noleads" for none (the earlier cells' layouts are in bem_split_earlier.py)."""
    n, gap = key[1:].split("_")[:2]
    return layout_generic(int(n), float(gap), not key.endswith("noleads"))


def grid(lay: dict, first: float, ratio: float, largest: float = 80.0):
    rects = lay["cuts"] + sum(lay["pads"], []) + sum(lay["leads"], []) + sum(lay["tied"].values(), [])
    r = np.array(rects)
    x0, x1, y0, y1 = r[:, 0].min(), r[:, 1].max(), r[:, 2].min(), r[:, 3].max()
    X = _lines(np.r_[x0 - FRAME, r[:, :2].ravel(), x1 + FRAME], first, ratio, largest)
    Y = _lines(np.r_[y0 - FRAME, r[:, 2:].ravel(), y1 + FRAME], first, ratio, largest)
    x, y = (X[1:] + X[:-1]) / 2, (Y[1:] + Y[:-1]) / 2
    own_ = np.full((len(x), len(y)), 2)
    region = np.full((len(x), len(y)), "ground", dtype=object)
    inside = lambda q: np.ix_((x > q[0]) & (x < q[1]), (y > q[2]) & (y < q[3]))           # noqa: E731
    for q in lay["cuts"]:
        own_[inside(q)] = -1; region[inside(q)] = "bare"
    for name, rs in lay["tied"].items():
        for q in rs:
            own_[inside(q)] = 2; region[inside(q)] = name
    for k in (0, 1):
        for q in lay["pads"][k]:
            own_[inside(q)] = k; region[inside(q)] = "pads"
        for q in lay["leads"][k]:
            own_[inside(q)] = k; region[inside(q)] = "leads"
    return X, Y, own_, region


def split(X, Y, own_, region, near=0.3, far=1.2, points=10, solver=None):
    """``solver``: generic_exact.solve (two floating pads) unless given, e.g. generic_exact.solve1 for a grounded island."""
    Cq, c, o, s = (solver or own.solve)(X, Y, own_)
    i, j = np.nonzero(own_ >= 0)
    reg = region[i, j]
    t = (np.arange(points) + 0.5) / points
    K = LAYER.t * ES ** 2 / LAYER.eps
    inner, outer = {}, {}
    for k in (0, 1, 2):
        m = o == k
        x = c[m, 0, None, None] + (c[m, 1] - c[m, 0])[:, None, None] * t[:, None] + 0 * t
        y = c[m, 2, None, None] + (c[m, 3] - c[m, 2])[:, None, None] * t + 0 * t[:, None]
        D = np.full(x.shape, 1e9)
        for flip, at, lo, hi in own.edge_pieces(X, Y, own_, k):
            u, v = (x, y) if flip else (y, x)
            D = np.minimum(D, np.hypot(np.clip(np.maximum(lo - u, u - hi), 0, None), v - at))
        D = np.maximum(D, 1e-6)
        f = np.where(D.min((1, 2))[:, None, None] > 15, 1.0, D ** -0.5)
        f = f / f.mean((1, 2))[:, None, None]
        w = (s[m] / (own.E0 * (1 + ES))) ** 2 * (c[m, 1] - c[m, 0]) * (c[m, 3] - c[m, 2]) * own.E0 * Cq
        for name in set(reg[m]):
            sel = reg[m] == name
            inner[name] = inner.get(name, 0.0) + K * float((w[sel, None, None] * f[sel] ** 2 * (D[sel] > near)).mean((1, 2)).sum())
            outer[name] = outer.get(name, 0.0) + K * float((w[sel, None, None] * f[sel] ** 2 * (D[sel] > far)).mean((1, 2)).sum())
    dil = Cq / (Cq + JUNCTION)
    out = {}
    for name in inner:
        strength = (inner[name] - outer[name]) / np.log(far / near)
        out[name] = dict(share=dil * (inner[name] + strength * (np.log(near) + LAYER.constant())), beyond_near=dil * inner[name], strength=dil * strength)
    total = sum(v["share"] for v in out.values())
    for v in out.values():
        v["fraction"] = v["share"] / total
    return dict(Cq=float(Cq), total=total, regions=out)


if __name__ == "__main__":
    if "own_X" in sys.argv:                                 # the solver's own X: metal moved by -0.5 / +0.5 um on its own coarser grid (first 0.5, ratio 2.6)
        from generic_exact import JUNCTION as J
        out = {}
        for key2 in ("g1_100",):                            # the one-neighbour cell only: the text needs it there (rows 2, 7)
            for lead in (True, False):
                n2, gap2 = key2[1:].split("_")
                C = [own.solve(*grid(layout_generic(int(n2), float(gap2), lead, b), 0.5, 2.6)[:3])[0] + J for b in (-0.5, 0.5)]
                out[key2 + ("" if lead else "_noleads")] = dict(C=C, X=float(np.log(C[1] / C[0]) / 1.0))
                print(key2, "leads" if lead else "no leads", f"C {C[0]:.3f} / {C[1]:.3f} fF, own X {100 * out[key2 + ('' if lead else '_noleads')]['X']:.3f} % per um", flush=True)
        (HERE / "bem_own_X.json").write_text(json.dumps(out, indent=1))
        raise SystemExit
    key = next((a for a in sys.argv[1:] if "_" in a), "g1_100")
    lay = layout(key)
    for first, ratio in ((0.1, 3.2), (0.2, 3.5), (0.3, 4.0)):
        X, Y, o, r = grid(lay, first, ratio)
        print(f"{key}: first {first} um, ratio {ratio}: {len(X) - 1} x {len(Y) - 1} lines, {int((o >= 0).sum())} charged cells, matrix {8 * (o >= 0).sum() ** 2 / 1e9:.1f} GB", flush=True)
    if "solve" in sys.argv:
        first, ratio = (float(sys.argv[-2]), float(sys.argv[-1])) if len(sys.argv) > 4 else (0.1, 3.2)
        res = split(*grid(lay, first, ratio))
        res.update(cell=key, first=first, ratio=ratio)
        print(json.dumps(res, indent=1), flush=True)
        f = HERE / "bem_split.json"
        old = json.loads(f.read_text()) if f.exists() else {}
        old[f"{key}_first{first}_ratio{ratio}"] = res
        f.write_text(json.dumps(old, indent=1))
