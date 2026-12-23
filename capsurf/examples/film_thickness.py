"""What sets the constant c of a process: film thickness, trench or layer?   Needs ngsolve, about 2 minutes.   Writes film_thickness.json.

Two strips 40 um apart and 150 um wide, real square corners, exact finite elements in two dimensions.  For each surface c is read off (the paper's Table I).

1.  Without a substrate c follows the film thickness T: averaged over the metal's faces, r0 = T / 290 (Martinis 2022: T / 300).  On silicon it does not.  There
    the field at the film's lower corner goes as r^-0.475, almost as sharp as a flat edge, so it runs on below the film thickness and is stopped by the layer
    itself.  A trench stops it earlier.
2.  These constants, from strips, against the 12 values Acharya 2026 published for coplanar lines (film taken as 0.1 um): under the metal and on the bare
    substrate 8 of 8 within 5 %; on top of the metal 22 to 26 % low.
"""
import json
from pathlib import Path

import numpy as np

from capsurf import Layer, participation, process_constant, slope
from capsurf.examples import published

t = 3e-3


def solve(a, b, T, es, trench=0.0, skip=0.0, sa=10.0, order=4, levels=14):
    """(capacitance up to a constant, {surface: share}).  ``skip``: leave out this distance from the corners, for layers of finite thickness."""
    from netgen.occ import Glue, MoveTo, OCCGeometry
    from ngsolve import (BND, H1, BilinearForm, BoundaryFromVolumeCF, CoefficientFunction, GridFunction, IfPos, Integrate, Mesh, SetNumThreads, dx, grad,
                         specialcf, sqrt, x, y)
    SetNumThreads(1)
    far, tiny = 12 * b, 1e-7
    si, air = MoveTo(0, -far).Rectangle(far, far).Face(), MoveTo(0, 0).Rectangle(far, far).Face() - MoveTo(a, 0).Rectangle(b - a, T).Face()
    if trench:
        dug = [MoveTo(0, -trench).Rectangle(a, trench).Face(), MoveTo(b, -trench).Rectangle(far - b, trench).Face()]
        for d in dug:
            si, air = si - d, air + d
    si.faces.name, air.faces.name = "si", "air"
    shape = Glue([si, air])
    for e in shape.edges:
        u, v = e.center.x, e.center.y
        on = a - tiny < u < b + tiny
        e.name = ("middle" if abs(u) < tiny else "far" if u > far - tiny or abs(v) > far - tiny else "MS" if on and abs(v) < tiny and a < u < b
                  else "MA" if on and 0 < v <= T + tiny else "SA" if v < tiny else "open")
    for p in shape.vertices:
        if min(abs(p.p.x - a), abs(p.p.x - b)) < tiny and -trench - tiny <= p.p.y <= T + tiny:
            p.hpref, p.maxh = 1, min(T, trench or T) / 3
    mesh = Mesh(OCCGeometry(shape, dim=2).GenerateMesh(maxh=far / 8, grading=0.25))
    mesh.RefineHP(levels, 0.2)
    V = H1(mesh, order=order, dirichlet="middle|MS|MA")
    u, v = V.TnT()
    eps = CoefficientFunction([es if m == "si" else 1.0 for m in mesh.GetMaterials()])
    S = BilinearForm(eps * grad(u) * grad(v) * dx).Assemble()
    g = GridFunction(V)
    g.Set(mesh.BoundaryCF({"MS": 0.5, "MA": 0.5}, 0), BND)
    g.vec.data -= S.mat.Inverse(V.FreeDofs(), "sparsecholesky") * (S.mat * g.vec).Evaluate()
    energy = Integrate(eps * grad(g) * grad(g), mesh)
    n = specialcf.normal(2)
    far_enough = 1.0
    if skip:
        for cx in (a, b):
            for cy in (0.0, T) + ((-trench,) if trench else ()):
                far_enough = far_enough * IfPos(sqrt((x - cx) ** 2 + (y - cy) ** 2) - skip, 1, 0)
    E = BoundaryFromVolumeCF(grad(g))
    total = lambda f, name: Integrate(far_enough * f, mesh, BND, definedon=mesh.Boundaries(name)) / energy                 # noqa: E731
    from ngsolve import VectorL2
    q = GridFunction(VectorL2(mesh, order=order, definedon=mesh.Materials("air")))                # on the bare substrate take the field in the air
    q.Set(grad(g), definedon=mesh.Materials("air"))
    F = BoundaryFromVolumeCF(q)
    return energy, dict(MS=t * es ** 2 / 10 * total((E * n) ** 2, "MS"), MA=t / 10 * total((E * n) ** 2, "MA"),
                        SA=t * (sa * total(F * F - (F * n) ** 2, "SA") + total((F * n) ** 2, "SA") / sa))


def constants(a, b, T, es, trench=0.0, skip=0.0, sa=10.0):
    d = (b - a) / 400 if b - a < 40 else 0.1
    X = slope(solve(a + d, b - d, T, es, trench)[0], solve(a - d, b + d, T, es, trench)[0], d)
    shares = solve(a, b, T, es, trench, skip, sa)[1]
    return {w: process_constant(p, X, Layer(w, t, sa if w == "SA" else 10.0), es, gap=2 * a, width=b - a) for w, p in shares.items()}


def lines(c, es=11.9):
    """Acharya's 12 values from these constants: {surface: [rule / published - 1 for 60, 30, 10, 3 um]}"""
    out = {}
    for i, w in enumerate(("MS", "SA", "MA")):
        layer = Layer(w, t, 4.0 if w == "SA" else 10.0, c[w])
        X = {g: slope(published.line(g / 2 - 1e-4, 1.5 * g + 1e-4), published.line(g / 2 + 1e-4, 1.5 * g - 1e-4), 1e-4) for g in published.ACHARYA}
        out[w] = [participation(X[g], layer, es, gap=g, width=g) / known[i] - 1 for g, known in published.ACHARYA.items()]
    return out


if __name__ == "__main__":
    rows = []
    for name, strips, T, es, trench, skip, sa in (
            ("no substrate, film 0.2", (20, 170), 0.2, 1.0, 0, 0, 10), ("silicon, film 0.1", (20, 170), 0.1, 11.7, 0, 3e-3, 10),
            ("silicon, film 0.2", (20, 170), 0.2, 11.7, 0, 3e-3, 10), ("silicon, film 0.2, 10 um strips", (10, 20), 0.2, 11.7, 0, 3e-3, 10),
            ("silicon, film 0.2, sharp to 0", (20, 170), 0.2, 11.7, 0, 0, 10), ("sapphire, film 0.2", (20, 170), 0.2, 10.5, 0, 3e-3, 10),
            ("silicon, film 0.1, trench 0.1", (20, 170), 0.1, 11.7, 0.1, 3e-3, 10), ("silicon, film 0.2, trench 0.1", (20, 170), 0.2, 11.7, 0.1, 3e-3, 10)):
        c = constants(*strips, T, es, trench, skip, sa)
        rows.append(dict(case=name, film_um=T, es=es, trench_um=trench, from_um=skip, c=c))
        print(f"{name:32s} " + "  ".join(f"{w}: c {v:5.2f}, r0 {1e3 * np.exp(-v):.3g} nm" for w, v in c.items()), flush=True)
    check = lines(constants(20, 170, 0.1, 11.9, 0.1, 0, 4.0))
    for w, off in check.items():
        print(f"Acharya {w}, 60 30 10 3 um: " + " ".join(f"{100 * v:+.1f} %" for v in off))
    Path(__file__).with_suffix(".json").write_text(json.dumps(dict(constants=rows, acharya=check), indent=1))
