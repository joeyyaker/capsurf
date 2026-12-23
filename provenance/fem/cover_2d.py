"""Edge rule under a grounded cover, on silicon: a 2D coplanar line with the exact answer (test 3, with the substrate the BEM check lacks).

    build/venv/bin/python cover_2d.py

Exact: the surface integral of (eps E_n)^2 / eps_L along both sides of the metal from r0 = 12.8 nm, on an hp-refined order-4 mesh, as in
cpw_check.py. Only the lower chip's metal is counted (the cover's own surface is not).
Rule, substrate side (MS): t e1^2 / (pi e_L (e1 + e0)) ln(R / r0) X with R = 0.6 / X, X = d ln C / d(growth) (every edge out, gaps narrower).
Rule, vacuum side (MA): the same edge term with e0^2, plus the cover term t / e_L |d ln C / dH|.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
EPS, TS, HALF, T, EL, R0 = 11.45, 500.0, 600.0, 3e-3, 10.0, 12.8e-3    # um


def solve(w: float, s: float, H: float, grow: float = 0.0, fields: bool = True) -> dict:
    from netgen.occ import Glue, MoveTo, OCCGeometry
    from ngsolve import BilinearForm, CoefficientFunction, GridFunction, H1, Integrate, Mesh, SetNumThreads, dx, grad
    SetNumThreads(2)
    a, b, R = w / 2 + grow, w / 2 + s - grow, HALF                   # half of the symmetric cross-section
    blocks = []
    for x0, x1 in ((0.0, a), (a, b), (b, R)):
        for name, y0, h in (("si", -TS, TS), ("vac", 0.0, H)):
            f = MoveTo(x0, y0).Rectangle(x1 - x0, h).Face()
            f.faces.name = name
            blocks.append(f)
    shape = Glue(blocks)
    for e in shape.edges:
        x, y = e.center.x, e.center.y
        wall = y < -TS + 1e-6 or y > H - 1e-6 or x > R - 1e-6
        e.name = "ground" if wall or (abs(y) < 1e-9 and x > b) else "centre" if abs(y) < 1e-9 and x < a else "other"
    for v in shape.vertices:
        if abs(v.p.y) < 1e-9 and min(abs(v.p.x - a), abs(v.p.x - b)) < 1e-9:
            v.hpref, v.maxh = 1, min(1.0, H / 4)
    mesh = Mesh(OCCGeometry(shape, dim=2).GenerateMesh(maxh=min(60, H), grading=0.3))
    mesh.RefineHP(levels=26, factor=0.35)
    fes = H1(mesh, order=4, dirichlet="centre|ground")
    u, v = fes.TnT()
    eps = CoefficientFunction([EPS if m == "si" else 1.0 for m in mesh.GetMaterials()])
    A = BilinearForm(eps * grad(u) * grad(v) * dx).Assemble()
    g = GridFunction(fes)
    g.Set(1, definedon=mesh.Boundaries("centre"))
    r = -(A.mat * g.vec)
    g.vec.data += A.mat.Inverse(fes.FreeDofs(), inverse="sparsecholesky") * r
    U = Integrate(eps * grad(g) * grad(g), mesh)                     # proportional to C per length; factors cancel in the shares
    out = dict(C=U)
    if not fields:
        return out
    nodes, weights = np.polynomial.legendre.leggauss(400)
    medium = CoefficientFunction([1.0 if m == "si" else 2.0 for m in mesh.GetMaterials()])
    for side, sign, e, want in (("MS", -1, EPS, 1.0), ("MA", 1, 1.0, 2.0)):
        total = 0.0
        for edge, d, length in ((a, -1, a), (b, 1, R - b)):          # under / over the trace, and the ground
            lo, hi = np.log(R0), np.log(length * (1 - 1e-9))
            q = np.exp((hi - lo) / 2 * nodes + (hi + lo) / 2)
            pts = [mesh(float(edge + d * x), sign * 1e-3 * x) for x in q]   # 1 mrad off the metal: a point 1e-7 off can land on the other side
            assert all(abs(medium(p) - want) < 0.1 for p in pts), side
            En = np.array([grad(g)(p)[1] for p in pts])
            total += (hi - lo) / 2 * np.sum(weights * (e * En) ** 2 / EL * q)
        out[side] = T * total / U
    return out


if __name__ == "__main__":
    rows = []
    d = 0.05
    for w, s in ((30.0, 18.0), (140.0, 90.0)):
        for H in (1000.0, 200.0, 50.0, 20.0, 5.0):
            ex = solve(w, s, H)
            X = (np.log(solve(w, s, H, d, False)["C"]) - np.log(solve(w, s, H, -d, False)["C"])) / (2 * d)
            dH = (np.log(solve(w, s, H + d, fields=False)["C"]) - np.log(solve(w, s, H - d, fields=False)["C"])) / (2 * d)
            edge = T / (np.pi * EL * (EPS + 1)) * np.log(0.6 / X / R0) * X
            ms, ma_edge, ma_cover = EPS ** 2 * edge, edge, T / EL * abs(dH)
            row = dict(w=w, s=s, H=H, X=X, dlnC_dH=dH, exact_MS=ex["MS"], exact_MA=ex["MA"], rule_MS=ms, rule_MA_edge=ma_edge,
                       rule_MA=ma_edge + ma_cover)
            rows.append(row)
            print(f"{w:3.0f}/{s:2.0f} cover {H:6.0f} um | MS exact {ex['MS'] * 1e4:.4f}e-4 rule {ms / ex['MS']:.3f} | MA exact {ex['MA'] * 1e4:.4f}e-4"
                  f" edge alone {ma_edge / ex['MA']:.3f}, with cover term {(ma_edge + ma_cover) / ex['MA']:.3f}", flush=True)
    (HERE / "cover_2d.json").write_text(json.dumps(rows, indent=1))
