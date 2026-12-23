"""Palace solves for P1: capacitance matrices of every layout at -b, 0, +b, and eigenmode surface shares for a subset.

    nice -n 8 .venv-qcap/bin/python palace_runs.py static [names] --h 2.5 1.5 1    # all layouts in layouts.json if no names
    nice -n 8 .venv-qcap/bin/python palace_runs.py eigen NAME --h 6 3 1.5

Geometry from the GDS files written by select_layouts.py, so Palace and QCap see the same polygons. Zero-thickness metal on a
350 um silicon slab with 1 mm of vacuum above and below; the outer box and the ground plane are at 0 V. Second-order
elements; the element size at every metal edge is h (um), growing to HMAX at REACH from the edges (gmsh Threshold field,
as open_solver/neighbour_cell.py). Read-only use of a local Palace build.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
import common as CM                                         # noqa: E402

CORES = int(os.environ.get("P1_CORES", "3"))
HMAX, REACH = 250.0, 400.0
TAG = dict(sub=1, vac=2, outer=11, bare=13, junction=21, ground=50)


def _clean(poly, tol=1e-3):
    """Rings without repeated or nearly repeated points, for gmsh."""
    poly = poly.simplify(tol, preserve_topology=True)
    rings = [poly.exterior, *poly.interiors]
    out = []
    for r in rings:
        pts = np.array(r.coords)[:-1]
        keep = [pts[0]]
        for p in pts[1:]:
            if np.hypot(*(p - keep[-1])) > 5 * tol:
                keep.append(p)
        if np.hypot(*(keep[0] - keep[-1])) <= 5 * tol:
            keep.pop()
        out.append(np.array(keep))
    return out


def build_mesh(lay: dict, h: float, out: Path, junction=None, threads: int = CORES) -> dict:
    import gmsh
    gmsh.initialize()
    gmsh.option.setNumber("General.Verbosity", 2)
    gmsh.option.setNumber("General.NumThreads", threads)
    occ = gmsh.model.occ
    x0, y0, x1, y1 = lay["ground"].bounds

    def surface(poly):
        loops = []
        for ring in _clean(poly):
            p = [occ.addPoint(x, y, 0) for x, y in ring]
            loops.append(occ.addCurveLoop([occ.addLine(a, b) for a, b in zip(p, p[1:] + p[:1])]))
        return (2, occ.addPlaneSurface(loops))

    sub = occ.addBox(x0, y0, -CM.T_SUB, x1 - x0, y1 - y0, CM.T_SUB)
    top = occ.addBox(x0, y0, 0, x1 - x0, y1 - y0, CM.H_TOP)
    bot = occ.addBox(x0, y0, -CM.T_SUB - CM.H_BOT, x1 - x0, y1 - y0, CM.H_BOT)
    sheets = [("ground", surface(g)) for g in getattr(lay["ground"], "geoms", [lay["ground"]])]
    sheets += [(f"C{i + 1}", surface(c)) for i, c in enumerate(lay["conductors"])]
    if junction is not None:
        sheets.append(("junction", surface(junction)))
    _, mapping = occ.fragment([(3, sub), (3, top), (3, bot)], [s for _, s in sheets])
    occ.synchronize()
    gmsh.model.addPhysicalGroup(3, [t for d, t in mapping[0] if d == 3], TAG["sub"], "sub")
    gmsh.model.addPhysicalGroup(3, [t for k in (1, 2) for d, t in mapping[k] if d == 3], TAG["vac"], "vac")
    groups: dict = {}
    for k, (n, _) in enumerate(sheets):
        groups.setdefault(n, set()).update(t for d, t in mapping[3 + k] if d == 2)
    metal = set()
    names = ["ground"] + [f"C{i + 1}" for i in range(len(lay["conductors"]))]
    attrs = {}
    for k, n in enumerate(names):
        if groups[n] & metal:
            raise RuntimeError(f"{n} overlaps other metal")
        metal |= groups[n]
        attrs[n] = TAG["ground"] if n == "ground" else 30 + k
        gmsh.model.addPhysicalGroup(2, sorted(groups[n]), attrs[n], n)
    jun = groups.get("junction", set())
    if jun & metal:
        raise RuntimeError("the junction overlaps metal")
    if jun:
        gmsh.model.addPhysicalGroup(2, sorted(jun), TAG["junction"], "junction")
    plane = {t for _, t in gmsh.model.getBoundary([(3, t) for d, t in mapping[0] if d == 3], combined=False, oriented=False)
             if abs(occ.getCenterOfMass(2, abs(t))[2]) < 1e-9}
    plane = {abs(t) for t in plane}
    gmsh.model.addPhysicalGroup(2, sorted(plane - metal - jun), TAG["bare"], "bare")
    outer = [abs(t) for _, t in gmsh.model.getBoundary(gmsh.model.getEntities(3), combined=True, oriented=False)]
    gmsh.model.addPhysicalGroup(2, sorted(set(outer)), TAG["outer"], "outer")

    curves = set()
    for f in metal | jun:
        for _, c in gmsh.model.getBoundary([(2, f)], oriented=False):
            bb = gmsh.model.getBoundingBox(1, abs(c))
            wall = any(abs(bb[i] - v) < 1e-6 and abs(bb[i + 3] - v) < 1e-6 for i, v in ((0, x0), (0, x1), (1, y0), (1, y1)))
            if not wall:
                curves.add(abs(c))
    d = gmsh.model.mesh.field.add("Distance")
    gmsh.model.mesh.field.setNumbers(d, "CurvesList", sorted(curves))
    gmsh.model.mesh.field.setNumber(d, "Sampling", 200)
    t = gmsh.model.mesh.field.add("Threshold")
    for k, v in (("InField", d), ("SizeMin", h), ("SizeMax", HMAX), ("DistMin", 0), ("DistMax", REACH)):
        gmsh.model.mesh.field.setNumber(t, k, v)
    low = gmsh.model.mesh.field.add("Min")
    gmsh.model.mesh.field.setNumbers(low, "FieldsList", [t])
    gmsh.model.mesh.field.setAsBackgroundMesh(low)
    for k in ("Mesh.MeshSizeFromPoints", "Mesh.MeshSizeFromCurvature", "Mesh.MeshSizeExtendFromBoundary"):
        gmsh.option.setNumber(k, 0)
    gmsh.option.setNumber("Mesh.Algorithm", 6)
    gmsh.option.setNumber("Mesh.Algorithm3D", 10)
    t0 = time.time()
    gmsh.model.mesh.generate(3)
    out.parent.mkdir(parents=True, exist_ok=True)
    gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)
    gmsh.option.setNumber("Mesh.Binary", 1)
    gmsh.write(str(out))
    n = len(gmsh.model.mesh.getElementsByType(4)[0])
    gmsh.finalize()
    return dict(tets=n, mesh_seconds=round(time.time() - t0, 1), attrs=attrs)


def _rss_kb(root: int) -> int:
    rows = subprocess.run(["ps", "-axo", "pid=,ppid=,rss="], capture_output=True, text=True).stdout.split("\n")
    kids, rss = {}, {}
    for row in rows:
        p = row.split()
        if len(p) == 3:
            pid, ppid, kb = map(int, p)
            kids.setdefault(ppid, []).append(pid)
            rss[pid] = kb
    total, stack = 0, [root]
    while stack:
        pid = stack.pop()
        total += rss.get(pid, 0)
        stack.extend(kids.get(pid, []))
    return total


def solve(cfg: dict, run: Path, max_gb: float = 11.0) -> dict:
    """Palace on CORES processes; stopped if the process tree passes max_gb."""
    (run / "config.json").write_text(json.dumps(cfg, indent=1))
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
    peak, t0 = 0, time.time()
    with open(run / "palace.log", "w") as fh:
        proc = subprocess.Popen([str(CM.PALACE), "-np", str(CORES), str(run / "config.json")], cwd=run, stdout=fh,
                                stderr=subprocess.STDOUT, env=env)
        done = threading.Event()

        def watch():
            nonlocal peak
            while not done.wait(0.5):
                peak = max(peak, _rss_kb(proc.pid))
                if peak > max_gb * 1024 ** 2:
                    proc.terminate()
        th = threading.Thread(target=watch, daemon=True)
        th.start()
        code = proc.wait()
        done.set()
        th.join()
    return dict(exit_code=code, seconds=round(time.time() - t0, 1), peak_memory_gb=round(peak / 1024 ** 2, 2), cores=CORES)


def _materials():
    return [dict(Attributes=[TAG["sub"]], Permeability=1.0, Permittivity=CM.EPS_S),
            dict(Attributes=[TAG["vac"]], Permeability=1.0, Permittivity=1.0)]


def static_config(mesh: Path, out: Path, attrs: dict) -> dict:
    conductors = [k for k in attrs if k != "ground"]
    return dict(Problem=dict(Type="Electrostatic", Verbose=2, Output=str(out)),
                Model=dict(Mesh=str(mesh), L0=1e-6),
                Domains=dict(Materials=_materials()),
                Boundaries=dict(Ground=dict(Attributes=[attrs["ground"], TAG["outer"]]),
                                Terminal=[dict(Index=i, Attributes=[attrs[n]]) for i, n in enumerate(conductors, start=1)]),
                Solver=dict(Order=2, Electrostatic=dict(Save=0),
                            Linear=dict(Type="BoomerAMG", KSPType="CG", Tol=1e-10, MaxIts=400)))


def eigen_config(mesh: Path, out: Path, attrs: dict, Lj_nH: float, direction: str) -> dict:
    metal = list(attrs.values())
    layers = [("MS", metal), ("SA", [TAG["bare"]]), ("MA", metal)]
    return dict(Problem=dict(Type="Eigenmode", Verbose=2, Output=str(out)),
                Model=dict(Mesh=str(mesh), L0=1e-6),
                Domains=dict(Materials=_materials(), Postprocessing=dict(Energy=[dict(Index=1, Attributes=[TAG["sub"]]), dict(Index=2, Attributes=[TAG["vac"]])])),
                Boundaries=dict(PEC=dict(Attributes=[*metal, TAG["outer"]]),
                                LumpedPort=[dict(Index=1, Attributes=[TAG["junction"]], Direction=direction, L=Lj_nH * 1e-9)],
                                Postprocessing=dict(Dielectric=[dict(Index=i, Attributes=a, Type=t, Thickness=CM.T_LAYER,     # mesh units (um)
                                                                     Permittivity=CM.EPS_L, LossTan=1.0)
                                                                for i, (t, a) in enumerate(layers, start=1)])),
                Solver=dict(Order=2, Eigenmode=dict(N=1, Tol=1e-8, Target=2.0, Save=0),
                            # p-multigrid with MUMPS on the first-order level only: a third of the memory of a full factorisation
                            Linear=dict(Type="MUMPS", KSPType="GMRES", Tol=1e-9, MaxIts=500)))


def table(path: Path) -> list[dict]:
    import csv
    with open(path) as fh:
        rows = list(csv.reader(fh))
    head = [h.strip() for h in rows[0]]
    return [dict(zip(head, map(float, r))) for r in rows[1:] if r]


def layout(name: str, variant: str) -> dict:
    return CM.read_gds(CM.GDS / f"{name}_{variant}.gds")


def static(name: str, variant: str, h: float, fresh: bool = False) -> dict:
    """Maxwell matrix (fF) of the conductors, ground plane and box as reference."""
    run = CM.RUNS / f"static_{name}_{variant}_h{h:g}"
    res = run / "result.json"
    if res.exists() and not fresh:
        return json.loads(res.read_text())
    shutil.rmtree(run, ignore_errors=True)
    run.mkdir(parents=True)
    lay = layout(name, variant)
    mesh = run / "mesh.msh"
    info = build_mesh(lay, h, mesh)
    st = solve(static_config(mesh, run / "postpro", info["attrs"]), run)
    mesh.unlink()
    if st["exit_code"]:
        raise RuntimeError(f"{run.name}: " + "\n".join((run / "palace.log").read_text().splitlines()[-20:]))
    rows = table(run / "postpro" / "terminal-C.csv")
    C = np.array([[r[k] for k in list(r)[1:]] for r in rows]) * 1e15
    out = dict(name=name, variant=variant, h=h, C_fF=((C + C.T) / 2).tolist(), tets=info["tets"], mesh_seconds=info["mesh_seconds"], **st)
    res.write_text(json.dumps(out, indent=1))
    return out


def eigen(name: str, h: float, Lj_nH: float, fresh: bool = False) -> dict:
    meta = json.loads((CM.HERE / "layouts.json").read_text())[name]
    run = CM.RUNS / f"eigen_{name}_h{h:g}"
    res = run / "result.json"
    if res.exists() and not fresh:
        return json.loads(res.read_text())
    shutil.rmtree(run, ignore_errors=True)
    run.mkdir(parents=True)
    import shapely
    lay = layout(name, "0")
    jun = shapely.from_wkt(meta["junction"])
    mesh = run / "mesh.msh"
    info = build_mesh(lay, h, mesh, junction=jun)
    st = solve(eigen_config(mesh, run / "postpro", info["attrs"], Lj_nH, meta["junction_direction"]), run, max_gb=12.0)
    mesh.unlink()
    if st["exit_code"]:
        raise RuntimeError(f"{run.name}: " + "\n".join((run / "palace.log").read_text().splitlines()[-20:]))
    q = table(run / "postpro" / "surface-Q.csv")[0]
    f = table(run / "postpro" / "eig.csv")[0]
    epr = table(run / "postpro" / "port-EPR.csv")[0]
    out = dict(name=name, h=h, Lj_nH=Lj_nH, f_GHz=f["Re{f} (GHz)"], p_MS=q["p_surf[1]"], p_SA=q["p_surf[2]"], p_MA=q["p_surf[3]"],
               p_junction=list(epr.values())[1], tets=info["tets"], mesh_seconds=info["mesh_seconds"], **st)
    res.write_text(json.dumps(out, indent=1))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["static", "eigen", "mesh"])
    ap.add_argument("names", nargs="*")
    ap.add_argument("--h", type=float, nargs="+", default=[2.5])
    ap.add_argument("--variants", nargs="+", default=["m", "0", "p"])
    ap.add_argument("--fresh", action="store_true")
    a = ap.parse_args()
    meta = json.loads((CM.HERE / "layouts.json").read_text())
    names = a.names or list(meta)
    if a.kind == "mesh":                                    # size check only
        for n in names:
            for h in a.h:
                info = build_mesh(layout(n, "0"), h, CM.RUNS / "meshtest" / f"{n}_h{h:g}.msh")
                print(n, h, info["tets"], info["mesh_seconds"], flush=True)
        return
    for n in names:
        for h in a.h:
            if a.kind == "static":
                for v in a.variants:
                    try:
                        r = static(n, v, h, a.fresh)
                    except Exception as err:                # too much memory on the largest layouts at the finest h: go on
                        print(f"{n} {v} h{h:g}: FAILED {str(err).splitlines()[0][:200]}", flush=True)
                        break
                    print(f"{n} {v} h{h:g}: {r['tets']} tets, {r['seconds']} s, {r['peak_memory_gb']} GB", flush=True)
            else:                                           # junction inductance for 5 GHz with the static Cq of the base drawing
                st = json.loads((CM.RUNS / f"static_{n}_0_h1.5" / "result.json").read_text())
                Cq = CM.qubit_c(np.array(st["C_fF"]), meta[n]["pads"]) * 1e-15
                Lj = 1e9 / ((2 * np.pi * 5e9) ** 2 * Cq)
                try:
                    r = eigen(n, h, Lj, a.fresh)
                except Exception as err:                    # too much memory at the finest h: go on with the next layout
                    print(f"{n} eigen h{h:g}: FAILED {str(err).splitlines()[0][:200]}", flush=True)
                    break
                print(f"{n} eigen h{h:g}: f {r['f_GHz']:.3f} GHz, p_MS {r['p_MS']:.4e}, p_SA {r['p_SA']:.4e}, {r['tets']} tets, {r['seconds']} s, {r['peak_memory_gb']} GB", flush=True)


if __name__ == "__main__":
    main()
