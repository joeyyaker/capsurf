"""A second chip close above: where the edge rule drifts, and the gap term that repairs it.   Needs ngsolve (pip install ngsolve).

Two strips, 40 um apart and 150 um wide, 0.2 um thick, on silicon; smooth grounded metal at height h.  Exact finite elements in two dimensions.
The process constants are read off WITHOUT the second chip and then kept.  Writes second_chip.json.

Second part: a cap on the length in the logarithm, on five strip pairs under covers at 5 to 200 um (25 cases), with the last 3 nm at each corner left out as in
the paper's Table I.  Writes second_chip_cap_cut3nm.json.  Largest error under the metal:
    no cap                49 %
    R <= 2 x distance     13.5 %
    R <= 1.3 x distance    7 %       used in rule.py
"""
import json
from pathlib import Path

import numpy as np

from capsurf import Layer, facing_participation, participation, process_constant, slope

ES, T, EPS, FILM, A, B = 11.7, 3e-3, 10.0, 0.2, 20.0, 170.0


def solve(a, b, h, order=4, levels=12, skip=0.0):
    """(capacitance up to a constant, shares under the strip, on its top and sides, on the facing metal).
    ``skip``: leave out this distance from the strip's four corners, as film_thickness.py does for Table I (3 nm)."""
    from netgen.occ import Glue, MoveTo, OCCGeometry
    from ngsolve import BND, H1, BilinearForm, BoundaryFromVolumeCF, CoefficientFunction, GridFunction, IfPos, Integrate, Mesh, SetNumThreads, dx, grad, specialcf, sqrt, x, y
    SetNumThreads(1)
    far, tiny = 12 * b, 1e-7
    top = h or far
    si, air = MoveTo(0, -far).Rectangle(far, far).Face(), MoveTo(0, 0).Rectangle(far, top).Face() - MoveTo(a, 0).Rectangle(b - a, FILM).Face()
    si.faces.name, air.faces.name = "si", "air"
    shape = Glue([si, air])
    for e in shape.edges:
        ex, ey = e.center.x, e.center.y
        on = a - tiny < ex < b + tiny
        e.name = ("middle" if abs(ex) < tiny else "facing" if h and abs(ey - top) < tiny else "under" if on and abs(ey) < tiny
                  else "over" if on and 0 < ey <= FILM + tiny else "open")
    for v in shape.vertices:
        if min(abs(v.p.x - a), abs(v.p.x - b)) < tiny and -tiny <= v.p.y <= FILM + tiny:
            v.hpref, v.maxh = 1, FILM / 3
    mesh = Mesh(OCCGeometry(shape, dim=2).GenerateMesh(maxh=far / 8, grading=0.25))
    mesh.RefineHP(levels, 0.2)
    V = H1(mesh, order=order, dirichlet="middle|under|over|facing")
    u, v = V.TnT()
    eps = CoefficientFunction([ES if m == "si" else 1.0 for m in mesh.GetMaterials()])
    S = BilinearForm(eps * grad(u) * grad(v) * dx).Assemble()
    g = GridFunction(V)
    g.Set(mesh.BoundaryCF({"under": 0.5, "over": 0.5}, 0), BND)
    g.vec.data -= S.mat.Inverse(V.FreeDofs(), "sparsecholesky") * (S.mat * g.vec).Evaluate()
    energy = Integrate(eps * grad(g) * grad(g), mesh)
    En2 = (BoundaryFromVolumeCF(grad(g)) * specialcf.normal(2)) ** 2
    if skip:
        for cx in (a, b):
            for cy in (0.0, FILM):
                En2 = En2 * IfPos(sqrt((x - cx) ** 2 + (y - cy) ** 2) - skip, 1, 0)
    share = lambda name, d: T * d * d / EPS * Integrate(En2, mesh, BND, definedon=mesh.Boundaries(name)) / energy             # noqa: E731
    return energy, share("under", ES), share("over", 1.0), share("facing", 1.0) if h else 0.0


def main():
    grown = lambda h, d: slope(solve(A + d, B - d, h)[0], solve(A - d, B + d, h)[0], d)                                     # noqa: E731
    X = grown(None, 0.4)
    _, under, over, _ = solve(A, B, None)
    MS = Layer("MS", T, EPS, process_constant(under, X, Layer("MS", T, EPS), ES))
    MA = Layer("MA", T, EPS, process_constant(over, X, Layer("MA", T, EPS), ES))
    out = []
    for h in (300.0, 100.0, 40.0, 20.0, 10.0, 5.0):
        _, under, over, facing = solve(A, B, h)
        X, G = grown(h, min(40, h) / 100), slope(solve(A, B, 1.01 * h)[0], solve(A, B, 0.99 * h)[0], 0.01 * h)
        f = facing_participation(G, T, EPS)
        row = dict(height_um=h, X=X, G=G, under=under, under_rule=participation(X, MS, ES), over=over, over_edge_only=participation(X, MA, ES),
                   over_rule=participation(X, MA, ES) + f, facing=facing, facing_rule=f)
        out.append(row)
        off = lambda a, b: f"{100 * (row[a] / row[b] - 1):+.1f} %"                                                           # noqa: E731
        print(f"second chip at {h:3.0f} um: under the metal {off('under_rule', 'under')}, on top {off('over_rule', 'over')} "
              f"(without the gap term {off('over_edge_only', 'over')}), facing chip {off('facing_rule', 'facing')}", flush=True)
    Path(__file__).with_suffix(".json").write_text(json.dumps(out, indent=1))


def cap(skip=3e-3):
    rows = []
    for a, b in ((20.0, 170.0), (5.0, 65.0), (60.0, 100.0), (15.0, 315.0), (100.0, 400.0)):
        grown = lambda h, d: slope(solve(a + d, b - d, h)[0], solve(a - d, b + d, h)[0], d)                                  # noqa: E731
        gap, width = 2 * a, b - a
        step = min(gap, width) / 100
        MS = Layer("MS", T, EPS, process_constant(solve(a, b, None, skip=skip)[1], grown(None, step), Layer("MS", T, EPS), ES, gap, width))
        for h in (200.0, 50.0, 20.0, 10.0, 5.0):
            X, p = grown(h, min(step, h / 50)), solve(a, b, h, skip=skip)[1]
            plain, capped, first = (participation(X, MS, ES, gap, width, c) / p - 1 for c in (None, h, h * 2 / 1.3))
            rows.append(dict(gap_um=gap, width_um=width, height_um=h, plain=plain, capped=capped, capped_at_2=first))
            print(f"gap {gap:3.0f}, width {width:3.0f}, second chip at {h:3.0f} um: {100 * plain:+.1f} %, capped at 2 x {100 * first:+.1f} %, at 1.3 x {100 * capped:+.1f} %", flush=True)
    Path(__file__).with_name("second_chip_cap_cut3nm.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
    cap()
