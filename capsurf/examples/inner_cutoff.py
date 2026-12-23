"""The paper's inner cut-off r0 for the metal-substrate layer: 16.5 nm.   Needs ngsolve (pip install ngsolve).   Writes inner_cutoff.json.

Four coplanar lines of Acharya 2026 (arXiv 2606.10719): width = gap = 60, 30, 10 and 3 um, silicon 11.9, film 0.1 um (assumed), trench 0.1 um.
1. Real edge: the share of the 3 nm layer under the metal, by finite elements in two dimensions, integrated to the corner.
2. Flat sheet: the exact field of the same line in infinitely thin metal, E ~ 1 / sqrt(|x^2 - a^2| |x^2 - b^2|), counted from a distance r0 off each edge.
r0 is the distance at which the two shares are equal.
Then Table I's trench row (strips 40 um apart, 150 um wide, silicon 11.7): its cut-off with the last 3 nm at each corner left out, and without that cut.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import ellipk

from capsurf.examples.film_thickness import constants

T_LAYER, EPS_LAYER, ES, FILM, TRENCH = 3e-3, 10.0, 11.9, 0.1, 0.1


def flat(w, r0, es=ES):
    """Share under a flat line, centre |x| < a and ground |x| > b, beyond r0 from every edge."""
    a, b = w / 2, 1.5 * w
    f = lambda x: 1 / (abs(x * x - a * a) * abs(x * x - b * b))                                                            # noqa: E731
    # log(distance from the edge) as the variable: the integrand is then smooth down to r0
    centre = quad(lambda s: f(a - np.exp(s)) * np.exp(s), np.log(r0), np.log(a), epsabs=0, epsrel=1e-11, limit=200)[0]
    ground = quad(lambda s: f(b + np.exp(s)) * np.exp(s), np.log(r0), np.log(1e6 * b), epsabs=0, epsrel=1e-11, limit=400)[0]
    volt = ellipk(1 - (a / b) ** 2) / b
    energy = (es + 1) * 2 * ellipk((a / b) ** 2) / ellipk(1 - (a / b) ** 2) * volt ** 2                                    # integral of eps E^2 (eps0 = 1)
    return T_LAYER * es ** 2 / EPS_LAYER * 2 * (centre + ground) / energy


def real(w, order=6, levels=14, reach=300, es=ES, film=FILM, trench=TRENCH):
    """The same share with a real film and trench (right half of the line)."""
    from netgen.occ import Glue, MoveTo, OCCGeometry
    from ngsolve import BND, H1, BilinearForm, BoundaryFromVolumeCF, CoefficientFunction, GridFunction, Integrate, Mesh, SetNumThreads, dx, grad, specialcf
    SetNumThreads(1)
    a, b, far, tiny = w / 2, 1.5 * w, reach * w, 1e-7
    si = MoveTo(0, -far).Rectangle(far, far).Face() - MoveTo(a, -trench).Rectangle(b - a, trench).Face()
    air = MoveTo(0, 0).Rectangle(far, far).Face() + MoveTo(a, -trench).Rectangle(b - a, trench).Face()
    air = air - MoveTo(0, 0).Rectangle(a, film).Face() - MoveTo(b, 0).Rectangle(far - b, film).Face()
    si.faces.name, air.faces.name = "si", "air"
    shape = Glue([si, air])
    for e in shape.edges:
        u, v = e.center.x, e.center.y
        metal, centre = u < a + tiny or u > b - tiny, u < a + tiny
        if metal and abs(v) < tiny:
            e.name = "under_centre" if centre else "under_ground"
        elif 0 < v <= film + tiny and tiny < u < far - tiny:
            e.name = "over_centre" if centre else "over_ground"
        else:
            e.name = "open"
    for p in shape.vertices:
        if min(abs(p.p.x - a), abs(p.p.x - b)) < tiny and -trench - tiny <= p.p.y <= film + tiny:
            p.hpref, p.maxh = 1, min(film, trench) / 3
    mesh = Mesh(OCCGeometry(shape, dim=2).GenerateMesh(maxh=far / 8, grading=0.25))
    mesh.RefineHP(levels, 0.2)
    V = H1(mesh, order=order, dirichlet="under_centre|over_centre|under_ground|over_ground")
    u, v = V.TnT()
    eps = CoefficientFunction([es if m == "si" else 1.0 for m in mesh.GetMaterials()])
    S = BilinearForm(eps * grad(u) * grad(v) * dx).Assemble()
    g = GridFunction(V)
    g.Set(mesh.BoundaryCF({"under_centre": 1.0, "over_centre": 1.0}, 0), BND)
    g.vec.data -= S.mat.Inverse(V.FreeDofs(), "sparsecholesky") * (S.mat * g.vec).Evaluate()
    # the field in the substrate, taken from its own side of the interface
    from ngsolve import VectorL2
    q = GridFunction(VectorL2(mesh, order=order, definedon=mesh.Materials("si")))
    q.Set(grad(g), definedon=mesh.Materials("si"))
    En = BoundaryFromVolumeCF(q) * specialcf.normal(2)
    under = Integrate(En ** 2, mesh, BND, definedon=mesh.Boundaries("under_centre|under_ground"))
    return T_LAYER * es ** 2 / EPS_LAYER * under / Integrate(eps * grad(g) * grad(g), mesh)


def cutoff(w, **how):
    p = real(w, **how)
    return p, brentq(lambda r: flat(w, r) / p - 1, 1e-4, 0.2, xtol=1e-9)


if __name__ == "__main__":
    if "check" in sys.argv:                                  # finer elements, deeper refinement, a larger box: r0 of the 10 um line
        for how in (dict(order=4), dict(order=8), dict(levels=18), dict(reach=1000)):
            print(how, "r0 = %.3f nm" % (1e3 * cutoff(10.0, **how)[1]), flush=True)
        sys.exit()
    out = dict(lines=[])
    for w in (60.0, 30.0, 10.0, 3.0):
        p, r0 = cutoff(w)
        out["lines"].append(dict(width_um=w, p_MS=p, r0_nm=1e3 * r0))
        print(f"line {w:3.0f} um: share {p:.4e}, r0 = {1e3 * r0:.2f} nm", flush=True)
    for name, skip in (("cut at 3 nm", 3e-3), ("to the corner", 0.0)):
        r0 = 1e3 * float(np.exp(-constants(20, 170, 0.1, 11.7, 0.1, skip)["MS"]))
        out["trench row, " + name] = r0
        print(f"trench row of Table I, {name}: r0 = {r0:.2f} nm", flush=True)
    Path(__file__).with_suffix(".json").write_text(json.dumps(out, indent=1))
