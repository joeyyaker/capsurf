"""What real metal edges do to surface loss: thick metal and recessed silicon, in 2D.

    build/venv/bin/python real_edge.py

A waveguide with centre width w and gaps w, metal of thickness tm, and silicon
etched by ``recess`` in the gaps. Compared with the published values of Acharya 2026
(``benchmarks.coplanar_waveguides_acharya`` in docs/surface_loss.json on main; 3 nm
layers, permittivity 10 on metal and 4 on silicon, silicon 11.9, recess 100 nm). The
notes do not give their metal thickness, so two are tried. The same waveguide
with flat metal then gives the equivalent cut-off distance for the 3D device.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
PUBLISHED = {60: (1.59e-4, 6.0e-5, 3.1e-6), 30: (2.88e-4, 1.12e-4, 6.0e-6),
             10: (7.29e-4, 2.99e-4, 1.714e-5), 3: (1.943e-3, 8.59e-4, 5.429e-5)}
T = 3e-3                                                # layer thickness, um


def waveguide(w, tm, recess, si=11.9, eps_ms=10.0, eps_sa=4.0, eps_ma=10.0, order=4, levels=14):
    """(p_MS, p_SA, p_MA) with the surface layers taken as thin, on the true outline."""
    from netgen.occ import Glue, MoveTo, OCCGeometry
    from ngsolve import (BND, BilinearForm, CoefficientFunction, GridFunction, H1, Integrate, Mesh,
                         SetNumThreads, dx, grad, specialcf)
    SetNumThreads(1)
    R, a, b = 40 * w, w / 2, 1.5 * w
    silicon = MoveTo(0, -R).Rectangle(R, R).Face()
    above = MoveTo(0, 0).Rectangle(R, R).Face()
    if recess:
        trench = MoveTo(a, -recess).Rectangle(b - a, recess).Face()
        silicon, above = silicon - trench, above + trench
    above -= MoveTo(0, 0).Rectangle(a, tm).Face()
    above -= MoveTo(b, 0).Rectangle(R - b, tm).Face()
    silicon.faces.name, above.faces.name = "si", "vac"
    shape = Glue([silicon, above])
    eps_len = 1e-7
    for e in shape.edges:
        x, y = e.center.x, e.center.y
        on_metal = x < a + eps_len or x > b - eps_len
        e.name = "far"
        if abs(x) < eps_len or x > R - eps_len or abs(y) > R - eps_len:
            continue
        side = "c" if x < a + eps_len else "g"
        if on_metal and abs(y) < eps_len:
            e.name = "ms_" + side
        elif on_metal and eps_len < y <= tm + eps_len:
            e.name = "ma_" + side
        elif y < eps_len:
            e.name = "sa"
    for v in shape.vertices:
        if min(abs(v.p.x - a), abs(v.p.x - b)) < eps_len and -recess - eps_len <= v.p.y <= tm + eps_len:
            v.hpref = 1
            v.maxh = min(tm, recess or tm) / 3
    mesh = Mesh(OCCGeometry(shape, dim=2).GenerateMesh(maxh=R / 8, grading=0.3))
    mesh.RefineHP(levels=levels, factor=0.25)
    fes = H1(mesh, order=order, dirichlet="ms_c|ma_c|ms_g|ma_g")
    u, v = fes.TnT()
    eps = CoefficientFunction([si if m == "si" else 1.0 for m in mesh.GetMaterials()])
    A = BilinearForm(eps * grad(u) * grad(v) * dx).Assemble()
    g = GridFunction(fes)
    g.Set(1, definedon=mesh.Boundaries("ms_c|ma_c"))
    r = -(A.mat * g.vec)
    g.vec.data += A.mat.Inverse(fes.FreeDofs(), inverse="sparsecholesky") * r
    U = Integrate(eps * grad(g) * grad(g), mesh)
    n = specialcf.normal(2)
    from ngsolve import BoundaryFromVolumeCF
    E = BoundaryFromVolumeCF(grad(g))                   # field on the side the name belongs to
    En2 = (E * n) ** 2
    E2 = E * E
    region = lambda name: mesh.Boundaries(name)         # noqa: E731

    def side_field(name, material):
        """Boundary integrals of En^2 and Et^2 with the field taken inside ``material``."""
        from ngsolve import L2, VectorL2
        V = VectorL2(mesh, order=order, definedon=mesh.Materials(material))
        q = GridFunction(V)
        q.Set(grad(g), definedon=mesh.Materials(material))
        F = BoundaryFromVolumeCF(q)
        a_, b_ = Integrate((F * n) ** 2, mesh, BND, definedon=region(name)), \
            Integrate(F * F, mesh, BND, definedon=region(name))
        return a_, b_ - a_

    ms_n, _ = side_field("ms_c|ms_g", "si")
    ma_n, _ = side_field("ma_c|ma_g", "vac")
    sa_n, sa_t = side_field("sa", "si")
    return (T * si ** 2 / eps_ms * ms_n / U, T * (eps_sa * sa_t + si ** 2 / eps_sa * sa_n) / U,
            T / eps_ma * ma_n / U)


def flat_waveguide(w, cuts_um, si=11.9, eps_ms=10.0, eps_sa=4.0, n=300):
    """(p_MS, p_SA) of the same waveguide with flat metal, counting only beyond each cut-off."""
    from netgen.occ import Glue, MoveTo, OCCGeometry
    from ngsolve import (BilinearForm, CoefficientFunction, GridFunction, H1, Integrate, Mesh,
                         SetNumThreads, dx, grad)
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
        e.name = "other" if abs(y) > 1e-9 or a < x < b else "centre" if x < a else "ground"
    for v in shape.vertices:
        if abs(v.p.y) < 1e-9 and min(abs(v.p.x - a), abs(v.p.x - b)) < 1e-9:
            v.hpref, v.maxh = 1, w / 20
    mesh = Mesh(OCCGeometry(shape, dim=2).GenerateMesh(maxh=R / 8, grading=0.3))
    mesh.RefineHP(levels=26, factor=0.35)
    fes = H1(mesh, order=4, dirichlet="centre|ground")
    u, v = fes.TnT()
    eps = CoefficientFunction([si if m == "si" else 1.0 for m in mesh.GetMaterials()])
    A = BilinearForm(eps * grad(u) * grad(v) * dx).Assemble()
    g = GridFunction(fes)
    g.Set(1, definedon=mesh.Boundaries("centre"))
    r = -(A.mat * g.vec)
    g.vec.data += A.mat.Inverse(fes.FreeDofs(), inverse="sparsecholesky") * r
    U = Integrate(eps * grad(g) * grad(g), mesh)
    nodes, weights = np.polynomial.legendre.leggauss(n)

    def strip(edge, direction, length, r0, gap):
        lo, hi = np.log(r0), np.log(length)
        rr = np.exp((hi - lo) / 2 * nodes + (hi + lo) / 2)
        F = np.array([grad(g)(mesh(float(edge + direction * q), -1e-7)) for q in rr])
        val = eps_sa * F[:, 0] ** 2 + (si * F[:, 1]) ** 2 / eps_sa if gap \
            else (si * F[:, 1]) ** 2 / eps_ms
        return T * (hi - lo) / 2 * np.sum(weights * val * rr) / U

    return [(strip(a, -1, a * (1 - 1e-9), c, False) + strip(b, 1, 0.9 * (R - b), c, False),
             strip(a, 1, w / 2, c, True) + strip(b, -1, w / 2, c, True)) for c in cuts_um]


def equivalent_cutoffs(w, real):
    """Cut-off (nm) at which flat metal gives the real edge's p_MS and p_SA."""
    cuts = np.geomspace(1e-3, 1.0, 13)
    flat = np.array(flat_waveguide(w, cuts))
    return [float(1e3 * np.exp(np.interp(-real[k], -flat[:, k], np.log(cuts)))) for k in (0, 1)]


def main() -> None:
    out = []
    for w, pub in PUBLISHED.items():
        for tm, recess in ((0.1, 0.1), (0.2, 0.1), (0.1, 0.0), (0.2, 0.0)):
            p = waveguide(w, tm, recess)
            out.append(dict(width_um=w, metal_nm=tm * 1e3, recess_nm=recess * 1e3, p=p, published=pub))
            print(f"w {w:3d} um, metal {tm * 1e3:3.0f} nm, recess {recess * 1e3:3.0f} nm:  "
                  + "  ".join(f"{n} {v:.3e} ({v / q:.2f})" for n, v, q in zip(("MS", "SA", "MA"), p, pub)))
    print("flat metal gives the same answer when it is counted only beyond:")
    for w in PUBLISHED:
        c = equivalent_cutoffs(w, waveguide(w, 0.1, 0.1))
        out.append(dict(width_um=w, equivalent_cutoff_nm=dict(MS=c[0], SA=c[1])))
        print(f"   w {w:3d} um: {c[0]:.1f} nm (MS), {c[1]:.1f} nm (SA)")
    (HERE / "real_edge.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
