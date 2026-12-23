"""Does my 3D surface-share recipe give the exact answer on a case that has one?

    build/venv/bin/python cpw_check.py

A straight line (30 um trace, 18 um gaps) over the cells' silicon and vacuum, shorted to ground at both ends. Its first mode
has no voltage at the ends, so every slice has the same field and the surface share is that of the cross-section, which 2D
solves exactly. 3D: the three meshes and the log-h correction used for every cell and chip (mesh_cutoff.json), flat metal
counted beyond r0 = 12.8 nm. 2D: hp-refined finite elements, the field integrated from r0 outwards by its own singular form.
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
W, S, LEN, HALF, TS, HV, EPS = 0.030, 0.018, 6.0, 0.60, 0.5, 1.0, 11.45
T, EL, R0 = 3e-3, 10.0, 12.8e-3                             # um


def exact_2d() -> float:
    from netgen.occ import Glue, MoveTo, OCCGeometry
    from ngsolve import BilinearForm, CoefficientFunction, GridFunction, H1, Integrate, Mesh, SetNumThreads, dx, grad
    SetNumThreads(2)
    a, b, R = W / 2 * 1e3, (W / 2 + S) * 1e3, HALF * 1e3             # um, half of the symmetric cross-section
    blocks = []
    for x0, x1 in ((0.0, a), (a, b), (b, R)):
        for name, y0, h in (("si", -TS * 1e3, TS * 1e3), ("vac", 0.0, HV * 1e3)):
            f = MoveTo(x0, y0).Rectangle(x1 - x0, h).Face()
            f.faces.name = name
            blocks.append(f)
    shape = Glue(blocks)
    for e in shape.edges:
        x, y = e.center.x, e.center.y
        wall = y < -TS * 1e3 + 1e-6 or y > HV * 1e3 - 1e-6 or x > R - 1e-6
        e.name = "ground" if wall or (abs(y) < 1e-9 and x > b) else "centre" if abs(y) < 1e-9 and x < a else "other"
    for v in shape.vertices:
        if abs(v.p.y) < 1e-9 and min(abs(v.p.x - a), abs(v.p.x - b)) < 1e-9:
            v.hpref, v.maxh = 1, 1.0
    mesh = Mesh(OCCGeometry(shape, dim=2).GenerateMesh(maxh=60, grading=0.3))
    mesh.RefineHP(levels=26, factor=0.35)
    fes = H1(mesh, order=4, dirichlet="centre|ground")
    u, v = fes.TnT()
    eps = CoefficientFunction([EPS if m == "si" else 1.0 for m in mesh.GetMaterials()])
    A = BilinearForm(eps * grad(u) * grad(v) * dx).Assemble()
    g = GridFunction(fes)
    g.Set(1, definedon=mesh.Boundaries("centre"))
    r = -(A.mat * g.vec)
    g.vec.data += A.mat.Inverse(fes.FreeDofs(), inverse="sparsecholesky") * r
    U = Integrate(eps * grad(g) * grad(g), mesh)                     # half the line; twice the energy, factors cancel
    nodes, weights = np.polynomial.legendre.leggauss(400)
    medium = CoefficientFunction([1.0 if m == "si" else 2.0 for m in mesh.GetMaterials()])
    total = 0.0
    for edge, d, length in ((a, -1, a), (b, 1, R - b)):              # under the trace, and under the ground
        lo, hi = np.log(R0), np.log(length * (1 - 1e-9))
        q = np.exp((hi - lo) / 2 * nodes + (hi + lo) / 2)
        pts = [mesh(float(edge + d * s), -1e-3 * s) for s in q]      # 1 mrad below the metal: a point 1e-7 below can land in the vacuum
        assert all(medium(p) < 1.5 for p in pts)
        En = np.array([grad(g)(p)[1] for p in pts])
        total += (hi - lo) / 2 * np.sum(weights * (EPS * En) ** 2 / EL * q)
    return T * total / U


def mesh3d(edge, reach, out):
    import gmsh
    gmsh.initialize()
    gmsh.option.setNumber("General.Verbosity", 2)
    gmsh.option.setNumber("General.NumThreads", 4)
    occ = gmsh.model.occ
    r = lambda x0, x1, y0, y1: (2, occ.addRectangle(x0, y0, 0, x1 - x0, y1 - y0))          # noqa: E731
    sub = occ.addBox(0, -HALF, -TS, LEN, 2 * HALF, TS)
    vac = occ.addBox(0, -HALF, 0, LEN, 2 * HALF, HV)
    ground, _ = occ.cut([r(0, LEN, -HALF, HALF)], [r(0, LEN, -W / 2 - S, W / 2 + S)])
    trace = r(0, LEN, -W / 2, W / 2)
    sheets = [("ground", t) for t in ground] + [("trace", trace)]
    _, m = occ.fragment([(3, sub), (3, vac)], [t for _, t in sheets])
    occ.synchronize()
    gmsh.model.addPhysicalGroup(3, [t for d, t in m[0] if d == 3], 1, "sub")
    gmsh.model.addPhysicalGroup(3, [t for d, t in m[1] if d == 3], 2, "vac")
    groups = {}
    for k, (n, _) in enumerate(sheets):
        groups.setdefault(n, set()).update(t for d, t in m[2 + k] if d == 2)
    gmsh.model.addPhysicalGroup(2, sorted(groups["ground"]), 33, "ground")
    gmsh.model.addPhysicalGroup(2, sorted(groups["trace"]), 31, "trace")
    outer = [abs(t) for _, t in gmsh.model.getBoundary(gmsh.model.getEntities(3), combined=True, oriented=False)]
    gmsh.model.addPhysicalGroup(2, sorted(set(outer)), 11, "outer")
    curves = set()
    for f in groups["ground"] | groups["trace"]:
        for _, c in gmsh.model.getBoundary([(2, f)], oriented=False):
            b = gmsh.model.getBoundingBox(1, abs(c))
            if abs(b[1] - b[4]) < 1e-5 and abs(abs(b[1]) - HALF) > 1e-3 and b[3] - b[0] > 1.0:      # the four long edges
                curves.add(abs(c))
    d = gmsh.model.mesh.field.add("Distance")
    gmsh.model.mesh.field.setNumbers(d, "CurvesList", sorted(curves))
    gmsh.model.mesh.field.setNumber(d, "Sampling", 3000)
    t = gmsh.model.mesh.field.add("Threshold")
    for k, v in (("InField", d), ("SizeMin", edge), ("SizeMax", 0.30), ("DistMin", 0), ("DistMax", reach)):
        gmsh.model.mesh.field.setNumber(t, k, v)
    low = gmsh.model.mesh.field.add("Min")                  # as in mesh.py; a Threshold alone was ignored here
    gmsh.model.mesh.field.setNumbers(low, "FieldsList", [t])
    gmsh.model.mesh.field.setAsBackgroundMesh(low)
    print("edges refined:", sorted(curves), flush=True)
    for k in ("Mesh.MeshSizeFromPoints", "Mesh.MeshSizeFromCurvature", "Mesh.MeshSizeExtendFromBoundary"):
        gmsh.option.setNumber(k, 0)
    gmsh.option.setNumber("Mesh.Algorithm3D", 10)
    gmsh.model.mesh.generate(3)
    gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)
    gmsh.option.setNumber("Mesh.Binary", 1)
    out.parent.mkdir(parents=True, exist_ok=True)
    gmsh.write(str(out))
    n = len(gmsh.model.mesh.getElementsByType(4)[0])
    gmsh.finalize()
    return n


def solve3d(edge, reach) -> tuple:
    import run as R
    from compare import table
    name = f"cpw_check_e{edge * 1e3:04.1f}_r{reach * 1e3:.0f}"
    run = HERE / "runs" / name
    if not (run / "stats.json").exists():
        run.mkdir(parents=True, exist_ok=True)
        mesh = HERE / "build" / "tagged" / f"{name}.msh"
        tets = mesh3d(edge, reach, mesh)
        cfg = dict(Problem=dict(Type="Eigenmode", Verbose=2, Output=str(run / "postpro")), Model=dict(Mesh=str(mesh), L0=1e-3),
                   Domains=dict(Materials=[dict(Attributes=[1], Permeability=1.0, Permittivity=EPS), dict(Attributes=[2], Permeability=1.0, Permittivity=1.0)]),
                   Boundaries=dict(PEC=dict(Attributes=[31, 33, 11]), Postprocessing=dict(Dielectric=[dict(Index=1, Attributes=[31, 33], Type="MS", Thickness=3e-6, Permittivity=EL, LossTan=1.0)])),
                   Solver=dict(Order=2, Eigenmode=dict(N=1, Tol=1e-8, Target=5.0), Linear=dict(Type="MUMPS", KSPType="GMRES", Tol=1e-9, MaxIts=300, MGMaxLevels=1)))
        shutil.rmtree(run / "postpro", ignore_errors=True)
        (run / "config.json").write_text(json.dumps(cfg, indent=1))
        st = R.solve(run / "config.json", run, run / "palace.log", 4, 22)
        st.update(name=name, tets=tets)
        (run / "stats.json").write_text(json.dumps(st))
        mesh.unlink()
    return table(run / "postpro" / "surface-Q.csv")[0]["p_surf[1]"], table(run / "postpro" / "eig.csv")[0]["Re{f} (GHz)"], json.loads((run / "stats.json").read_text())


if __name__ == "__main__":
    ex = exact_2d()
    print(f"exact, 2D, flat metal counted beyond {R0 * 1e3:.1f} nm: p_MS {ex * 1e4:.4f}e-4", flush=True)
    c = json.loads((HERE / "mesh_cutoff.json").read_text())["mean"][0]
    h, p = [], []
    for e, r in ((0.016, 0.80), (0.008, 0.50), (0.004, 0.35)):
        v, f, st = solve3d(e, r)
        h.append(e * 1e3), p.append(v)
        print(f"3D, {e * 1e3:.0f} um at the edges: p_MS {v * 1e4:.4f}e-4 at {f:.3f} GHz ({st['tets']} elements, {st['seconds']:.0f} s)", flush=True)
    B, A = np.polyfit(np.log(1 / (c * np.array(h))), p, 1)
    three = A + B * np.log(1 / R0)
    print(f"my recipe, extrapolated to {R0 * 1e3:.1f} nm: {three * 1e4:.4f}e-4, against exact {ex * 1e4:.4f}e-4: ratio {three / ex:.3f}")
    (HERE / "cpw_check.json").write_text(json.dumps(dict(exact=ex, h_um=h, p_mesh=p, recipe=three, ratio=three / ex, cutoff_per_h=c), indent=1))
