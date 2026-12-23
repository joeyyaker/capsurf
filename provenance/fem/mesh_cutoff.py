"""Which cut-off distance does a finite-element mesh stand for at a flat metal edge?

    build/venv/bin/python mesh_cutoff.py

With zero-thickness metal, the surface energy found on a mesh grows with the log of the
element size h at the edge. So a mesh acts like an exact field counted only beyond some
distance c h. This measures c in 2D on the waveguide of ``real_edge.py``: quadratic
potential, whose gradient is the curl-free part of Palace's order-2 elements, against the
exact cut-off curve. Several h and several widths show whether c is a constant.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
from real_edge import T, flat_waveguide                       # noqa: E402

HERE = Path(__file__).resolve().parent


def on_mesh(w, h, si=11.9, eps_ms=10.0, eps_sa=4.0):
    """(p_MS, p_SA) from a mesh with elements of size h at the metal edges."""
    from netgen.occ import Glue, MoveTo, OCCGeometry
    from ngsolve import (BND, BilinearForm, BoundaryFromVolumeCF, CoefficientFunction, GridFunction, H1,
                         Integrate, Mesh, SetNumThreads, VectorL2, dx, grad, specialcf)
    SetNumThreads(1)
    R, a, b = 40 * w, w / 2, 1.5 * w
    blocks = []
    for x0, x1 in ((0.0, a), (a, b), (b, R)):
        for name, y0 in (("si", -R), ("vac", 0.0)):
            f = MoveTo(x0, y0).Rectangle(x1 - x0, R).Face()
            f.faces.name = name
            blocks.append(f)
    shape = Glue(blocks)
    for e in shape.edges:
        x, y = e.center.x, e.center.y
        e.name = "other" if abs(y) > 1e-9 else "gap" if a < x < b else "centre" if x < a else "ground"
    for v in shape.vertices:
        if abs(v.p.y) < 1e-9 and min(abs(v.p.x - a), abs(v.p.x - b)) < 1e-9:
            v.maxh = h
    mesh = Mesh(OCCGeometry(shape, dim=2).GenerateMesh(maxh=R / 8, grading=0.3))
    fes = H1(mesh, order=2, dirichlet="centre|ground")
    u, v = fes.TnT()
    eps = CoefficientFunction([si if m == "si" else 1.0 for m in mesh.GetMaterials()])
    A = BilinearForm(eps * grad(u) * grad(v) * dx).Assemble()
    g = GridFunction(fes)
    g.Set(1, definedon=mesh.Boundaries("centre"))
    r = -(A.mat * g.vec)
    g.vec.data += A.mat.Inverse(fes.FreeDofs(), inverse="sparsecholesky") * r
    U = Integrate(eps * grad(g) * grad(g), mesh)
    q = GridFunction(VectorL2(mesh, order=2, definedon=mesh.Materials("si")))
    q.Set(grad(g), definedon=mesh.Materials("si"))
    F, n = BoundaryFromVolumeCF(q), specialcf.normal(2)
    En = lambda s: Integrate((F * n) ** 2, mesh, BND, definedon=mesh.Boundaries(s))     # noqa: E731
    Ea = lambda s: Integrate(F * F, mesh, BND, definedon=mesh.Boundaries(s))            # noqa: E731
    ms = T * si ** 2 / eps_ms * En("centre|ground") / U
    sa = T * (eps_sa * (Ea("gap") - En("gap")) + si ** 2 / eps_sa * En("gap")) / U
    return ms, sa


def main() -> None:
    out = []
    cuts = np.geomspace(1e-4, 8.0, 30)
    for w in (30.0, 100.0):
        exact = np.array(flat_waveguide(w, cuts))
        for h in (16.0, 8.0, 4.0, 2.0, 1.0):
            if h > w / 3:
                continue
            vals = np.array([on_mesh(w, h * k) for k in (0.94, 1.0, 1.06)]).mean(axis=0)   # mesh draws
            c = [float(np.exp(np.interp(-vals[k], -exact[:, k], np.log(cuts)))) / h for k in (0, 1)]
            out.append(dict(width_um=w, h_um=h, p_MS=float(vals[0]), p_SA=float(vals[1]), c_MS=c[0], c_SA=c[1]))
            print(f"w {w:4.0f} um, h {h:4.0f} um: p_MS {vals[0]:.3e}  p_SA {vals[1]:.3e}   "
                  f"cut-off / h = {c[0]:.4f} (MS), {c[1]:.4f} (SA)")
    c = np.array([[r["c_MS"], r["c_SA"]] for r in out])
    print("mean", c.mean(axis=0).round(4), " smallest", c.min(axis=0).round(4), " largest", c.max(axis=0).round(4))
    (HERE / "mesh_cutoff.json").write_text(json.dumps(dict(rows=out, mean=c.mean(axis=0).tolist(),
                                                           low=c.min(axis=0).tolist(), high=c.max(axis=0).tolist()), indent=1))


if __name__ == "__main__":
    main()
