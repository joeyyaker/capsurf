"""The generic transmon cells of the edge-rule paper (CELLS.md), drawn, meshed and solved in Palace: everything the paper's field runs need,
and nothing of any earlier design.

    import generic_cell_builder as N
    run = N.solve("static", 1, 100, N.GEN["pad_l"], 0.005, 0.80, cores=3, grow=0.0015, fix_tips=True, tag="example")
    names, C = N.matrix(run); print(N.qubit(names, C)["Cq"])

A cell is a dict: ``metal`` (rectangles x0, x1, y0, y1 in mm by conductor), ``cuts`` (rectangles cut from the ground plane), ``leads``
(a polygon by conductor: the junction's tapered leads) and ``junction`` (the junction's sheet). ``cell_generic`` draws one; ``grown`` and
``shifted`` move its edges; ``build`` meshes it (Gmsh: 0.5 mm of silicon under 1 mm of vacuum, metal of zero thickness at z = 0);
``config`` writes Palace's configuration; ``solve`` does all of it in a run folder under runs/ and returns the folder; ``matrix`` and
``qubit`` read the capacitance matrix and the qubit's capacitance. Palace is ``build/palace/bin/palace`` or the folder named by PALACE_WHEEL.
The edge-rule package is read from EDGERULE_PKG if set.
"""
import fcntl
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PALACE = Path(os.environ.get("PALACE", HERE / "build" / "palace" / "bin" / "palace"))
EDGERULE = Path(os.environ.get("EDGERULE_PKG", "."))
if EDGERULE.exists() and str(EDGERULE) not in sys.path:
    sys.path.insert(0, str(EDGERULE))
X0, X1, Y0, Y1 = -1.15, 1.25, -1.25, 1.25                  # the piece of chip, mm (a layout may ask for more with "extent")
BOX = (X0, X1, Y0, Y1)
T_SUB, H_VAC, EPS = 0.5, 1.0, 11.45                         # silicon thickness, vacuum height (mm), silicon's permittivity

# Generic cells, drawn from scratch for the edge-rule paper (CELLS.md). Round numbers, mm.
GEN = dict(pad_w=0.150, pad_l=0.400, margin=0.100, trace=0.020, slot=0.012, bar_w=0.020, bar_l=0.100, bar_gap=0.030,
           slots=(-0.140, 0.0, 0.140), coupler_w=0.080, coupler_h=0.020, coupler_gap=0.030, feed_gap=0.010, feed_l=0.060,
           recess=0.150, lead_at=0.003, lead_tip=0.002, lead_base=0.005)
PLACES_G = {0: [], 1: ["L2"], 2: ["L2", "R2"], 4: ["L1", "L3", "R1", "R3"], 6: ["L1", "L2", "L3", "R1", "R2", "R3"]}


def cell_generic(N: int, G: float, ground_lines: bool, L: float = None) -> dict:
    """A generic transmon cell (CELLS.md): two pads in a pocket of the ground plane, N coupling bars on the long sides, a readout coupler above
    pad 2 with a feedline bar, a drive tip below pad 1, tapered leads. Rectangles (x0, x1, y0, y1) by conductor, cuts in the ground plane, the
    leads as polygons by conductor, the junction sheet."""
    g, w, s = GEN, GEN["trace"], GEN["slot"]
    P, L = g["pad_w"], (L or g["pad_l"])                   # ``L``: another pad length (the gap family keeps Cq fixed)
    xl, xr = -G / 2 - P, G / 2 + P
    side = g["bar_gap"] + g["bar_w"] + g["margin"]
    pocket = (xl - side, xr + side, -L / 2 - g["margin"], L / 2 + g["margin"])
    metal = {"pad1": [(xl, -G / 2, -L / 2, L / 2)], "pad2": [(G / 2, xr, -L / 2, L / 2)]}
    cuts = [pocket]
    stub, end = 0.15, 0.05
    over = end + 0.02 if ground_lines else -0.02            # into the ground, or 20 um short of it
    for k, p in enumerate(PLACES_G[N]):
        d = -1 if p[0] == "L" else 1
        c = g["slots"][int(p[1]) - 1]
        e = xl if d < 0 else xr
        x0, x1 = sorted((e + d * g["bar_gap"], e + d * (g["bar_gap"] + g["bar_w"])))
        wall = pocket[0] if d < 0 else pocket[1]
        a, b = (wall - stub, x0) if d < 0 else (x1, wall + stub)
        metal[f"bus{k + 1}"] = [(x0, x1, c - g["bar_l"] / 2, c + g["bar_l"] / 2),
                                (a - (over if d < 0 else 0), b + (over if d > 0 else 0), c - w / 2, c + w / 2)]
        cuts.append((a - (end if d < 0 else 0), b + (end if d > 0 else 0), c - w / 2 - s, c + w / 2 + s))
    xc, top = G / 2 + P / 2, pocket[3] + 0.40               # readout coupler above pad 2, its line up through the pocket wall
    y0 = L / 2 + g["coupler_gap"]
    metal["res"] = [(xc - g["coupler_w"] / 2, xc + g["coupler_w"] / 2, y0, y0 + g["coupler_h"]), (xc - w / 2, xc + w / 2, y0 + g["coupler_h"], top + over)]
    cuts.append((xc - w / 2 - s, xc + w / 2 + s, pocket[3] - 0.001, top + end))
    bx, by = xc + w / 2 + g["feed_gap"], pocket[3] + 0.100   # feedline bar beside that line, then away to the right and up
    xe = xc + 0.300
    metal["line"] = [(bx, bx + w, by, by + g["feed_l"]), (bx, xe + w / 2, by + g["feed_l"] - w, by + g["feed_l"]), (xe - w / 2, xe + w / 2, by + g["feed_l"] - w, top + over)]
    cuts += [(bx - s, bx + w + s, by - s, by + g["feed_l"] + s), (bx - s, xe + w / 2 + s, by + g["feed_l"] - w - s, by + g["feed_l"] + s),
             (xe - w / 2 - s, xe + w / 2 + s, by + g["feed_l"] - w - s, top + end)]
    xd = -G / 2 - P / 2                                     # drive tip below pad 1, ``recess`` back in its own slot
    metal["drive"] = [(xd - w / 2, xd + w / 2, pocket[2] - g["recess"] - 0.15 - over, pocket[2] - g["recess"])]
    cuts.append((xd - w / 2 - s, xd + w / 2 + s, pocket[2] - g["recess"] - 0.15 - end, pocket[2] + 0.001))
    at, tip, base = g["lead_at"], g["lead_tip"], g["lead_base"]
    leads = {"pad1": [(-G / 2, -base), (-G / 2, base), (-at, tip), (-at, -tip)], "pad2": [(G / 2, -base), (G / 2, base), (at, tip), (at, -tip)]}
    return dict(metal=metal, cuts=cuts, leads=leads, junction=(-at, at, -tip, tip))


def grown(lay: dict, d: float, fix_tips: bool = False) -> dict:
    """The same cell with every metal edge moved outwards by d (mm); gaps get narrower by 2 d. ``fix_tips``: every edge but the leads' facing
    tip ends, so the junction gap keeps its width (the lead sides still move)."""
    big = lambda r: (r[0] - d, r[1] + d, r[2] - d, r[3] + d)                         # noqa: E731
    small = lambda r: (r[0] + d, r[1] - d, r[2] + d, r[3] - d)                       # noqa: E731
    j = lay["junction"]
    leads = {}
    for n, p in lay["leads"].items():
        side = -1 if n == "pad1" else 1                      # towards the junction is the other way
        leads[n] = [(x - side * d if k > 1 and not fix_tips else x, y + np.sign(y) * d) for k, (x, y) in enumerate(p)]
    return dict(metal={n: [big(r) for r in rs] for n, rs in lay["metal"].items()}, cuts=[small(c) for c in lay["cuts"]], leads=leads,
                junction=(j[0], j[1], j[2] - d, j[3] + d) if fix_tips else (j[0] + d, j[1] - d, j[2] - d, j[3] + d))


GROUPS = ("pads", "ground", "bars", "leads", "other")


def group_of(name: str) -> str:
    """Which edge group a conductor's edges belong to (``shifted``): the qubit's pads, the coupling bars (bus pads and their lines), or the rest."""
    return "pads" if name in ("pad1", "pad2") else "bars" if name.startswith("bus") else "other"


def shifted(lay: dict, d: float, groups=GROUPS, base: float = 0.005, fix_tips: bool = False) -> dict:
    """Like ``grown``, but only the edges of the named groups move outwards by d (mm): "pads" (the qubit's two pads), "ground" (every edge
    of the ground plane: the pocket's rim and the slots of the lines), "bars" (bus pads and their lines), "leads" (the junction's leads; the
    junction sheet follows their tips), "other" (readout pad, readout line, drive). With every group it is ``grown`` with one difference: the
    leads are drawn ``base`` mm into their pads along their own sides, which leaves the metal unchanged but keeps a lead joined to its pad
    when the pads shrink (``grown`` leaves a slot |d| wide between pad and lead for d < 0)."""
    big = lambda r: (r[0] - d, r[1] + d, r[2] - d, r[3] + d)                         # noqa: E731
    small = lambda r: (r[0] + d, r[1] - d, r[2] + d, r[3] - d)                       # noqa: E731
    move = "leads" in groups
    leads = {}
    for n, p in lay["leads"].items():
        side = -1 if n == "pad1" else 1                      # the lead lies on this side of the junction
        tip, foot = p[2], p[1]
        rise = (abs(foot[1]) - abs(tip[1])) / abs(foot[0] - tip[0])                  # its sides widen by this per mm towards the pad
        q = [(x + side * base, y + np.sign(y) * rise * base) if k < 2 else (x, y) for k, (x, y) in enumerate(p)]
        leads[n] = [(x - side * d if k > 1 and not fix_tips else x, y + np.sign(y) * d) for k, (x, y) in enumerate(q)] if move else q
    j = lay["junction"]
    out = dict(lay, metal={n: [big(r) for r in rs] if group_of(n) in groups else list(rs) for n, rs in lay["metal"].items()},
               cuts=[small(c) for c in lay["cuts"]] if "ground" in groups else list(lay["cuts"]), leads=leads,
               junction=((j[0], j[1], j[2] - d, j[3] + d) if fix_tips else (j[0] + d, j[1] - d, j[2] - d, j[3] + d)) if move else j)
    return out


TAG = dict(sub=1, vac=2, outer=11, bare=13, junction=21)
ORDER = ["pad1", "pad2", "res", "line", "drive"] + [f"bus{k}" for k in range(1, 7)]
METAL = {**{n: 31 + k for k, n in enumerate(ORDER)}, "ground": 50, "lead1": 51, "lead2": 52}     # lead1/2: the leads, if tagged on their own


def build(lay: dict, edge: float, reach: float, out: Path, junction: float = 0.004, hmax: float = 0.30, threads: int = 5, lead_edge: float = 0.0, box: tuple = (),
          lead_reach: float = 0.06, lead_tags: bool = False) -> dict:
    """``lead_reach``: how far (mm) the leads' own size field takes to grow back to ``hmax`` (0.06 so far: a jump, not a grading).
    ``lead_tags``: the leads get boundaries of their own, "lead1" and "lead2", instead of being part of "pad1" and "pad2"."""
    import gmsh
    gmsh.initialize()
    gmsh.option.setNumber("General.Verbosity", 2)
    gmsh.option.setNumber("General.NumThreads", threads)
    occ = gmsh.model.occ
    rect = lambda r: (2, occ.addRectangle(r[0], r[2], 0, r[1] - r[0], r[3] - r[2]))        # noqa: E731
    X0, X1, Y0, Y1 = lay.get("extent", (BOX[0], BOX[1], BOX[2], BOX[3]))              # noqa: N806  a layout may need more chip
    sub = occ.addBox(X0, Y0, -T_SUB, X1 - X0, Y1 - Y0, T_SUB)
    vac = occ.addBox(X0, Y0, 0, X1 - X0, Y1 - Y0, H_VAC)
    ground, _ = occ.cut([rect((X0, X1, Y0, Y1))], [rect(c) for c in lay["cuts"]])
    sheets = [("ground", g) for g in ground] + [(n, rect(r)) for n, rs in lay["metal"].items() for r in rs]
    own = {n: n.replace("pad", "lead") if lead_tags else n for n in lay["leads"]}
    for n, pts in lay["leads"].items():
        p = [occ.addPoint(a, b, 0) for a, b in pts]
        sheets.append((own[n], (2, occ.addPlaneSurface([occ.addCurveLoop([occ.addLine(a, b) for a, b in zip(p, p[1:] + p[:1])])]))))
    sheets.append(("junction", rect(lay["junction"])))
    _, mapping = occ.fragment([(3, sub), (3, vac)], [s for _, s in sheets])
    occ.synchronize()
    for k, n in enumerate(("sub", "vac")):
        gmsh.model.addPhysicalGroup(3, [t for d, t in mapping[k] if d == 3], TAG[n], n)
    groups: dict = {}
    for k, (n, _) in enumerate(sheets):
        groups.setdefault(n, set()).update(t for d, t in mapping[2 + k] if d == 2)
    seen: set = set()
    for n in [*lay["metal"], *(own.values() if lead_tags else ()), "ground"]:     # a tied line overlaps the ground: count the piece once
        groups[n] -= seen
        seen |= groups[n]
        gmsh.model.addPhysicalGroup(2, sorted(groups[n]), METAL[n], n)
    if groups["junction"] & seen:
        raise RuntimeError("the junction overlaps metal")
    gmsh.model.addPhysicalGroup(2, sorted(groups["junction"]), TAG["junction"], "junction")
    plane = {t for _, t in gmsh.model.getBoundary([(3, t) for d, t in mapping[0] if d == 3], combined=False, oriented=False)
             if abs(occ.getCenterOfMass(2, t)[2]) < 1e-9}
    gmsh.model.addPhysicalGroup(2, sorted(plane - seen - groups["junction"]), TAG["bare"], "bare")
    outer = [abs(t) for _, t in gmsh.model.getBoundary(gmsh.model.getEntities(3), combined=True, oriented=False)]
    gmsh.model.addPhysicalGroup(2, sorted(set(outer)), TAG["outer"], "outer")

    def curves(faces):
        found = set()
        for f in faces:
            for _, c in gmsh.model.getBoundary([(2, f)], oriented=False):
                b = gmsh.model.getBoundingBox(1, abs(c))
                wall = any(abs(b[i] - v) < 1e-6 and abs(b[i + 3] - v) < 1e-6 for i, v in ((0, X0), (0, X1), (1, Y0), (1, Y1)))
                if not wall:
                    found.add(abs(c))
        return sorted(found)
    fields = []
    near = []                                               # the leads' own edges: inside the gap between the pads
    if lead_edge:
        x = lay["junction"]
        g2 = max(abs(p[0]) for q in lay["leads"].values() for p in q)
        for f in seen:
            for _, c in gmsh.model.getBoundary([(2, f)], oriented=False):
                b = gmsh.model.getBoundingBox(1, abs(c))
                if -g2 - 1e-6 <= b[0] and b[3] <= g2 + 1e-6 and abs(b[1]) < 0.03 and abs(b[4]) < 0.03:
                    near.append(abs(c))
    for faces, size in ((seen | groups["junction"], edge), (groups["junction"], junction)):
        d = gmsh.model.mesh.field.add("Distance")
        gmsh.model.mesh.field.setNumbers(d, "CurvesList", curves(faces))
        gmsh.model.mesh.field.setNumber(d, "Sampling", 400)
        t = gmsh.model.mesh.field.add("Threshold")
        for k, v in (("InField", d), ("SizeMin", size), ("SizeMax", hmax), ("DistMin", 0), ("DistMax", reach)):
            gmsh.model.mesh.field.setNumber(t, k, v)
        fields.append(t)
    if near:
        d = gmsh.model.mesh.field.add("Distance")
        gmsh.model.mesh.field.setNumbers(d, "CurvesList", sorted(set(near)))
        gmsh.model.mesh.field.setNumber(d, "Sampling", 400)
        t = gmsh.model.mesh.field.add("Threshold")
        for k, v in (("InField", d), ("SizeMin", lead_edge), ("SizeMax", hmax), ("DistMin", 0), ("DistMax", lead_reach)):
            gmsh.model.mesh.field.setNumber(t, k, v)
        fields.append(t)
    if box:                                                 # (size, half x, half y, half z): no element larger than size around the qubit
        b = gmsh.model.mesh.field.add("Box")
        size, hx, hy, hz = box
        for k, v in (("VIn", size), ("VOut", hmax), ("XMin", -hx), ("XMax", hx), ("YMin", -hy), ("YMax", hy), ("ZMin", -hz), ("ZMax", hz), ("Thickness", 0.1)):
            gmsh.model.mesh.field.setNumber(b, k, v)
        fields.append(b)
    low = gmsh.model.mesh.field.add("Min")
    gmsh.model.mesh.field.setNumbers(low, "FieldsList", fields)
    gmsh.model.mesh.field.setAsBackgroundMesh(low)
    for k in ("Mesh.MeshSizeFromPoints", "Mesh.MeshSizeFromCurvature", "Mesh.MeshSizeExtendFromBoundary"):
        gmsh.option.setNumber(k, 0)
    gmsh.option.setNumber("Mesh.Algorithm", 6)
    gmsh.option.setNumber("Mesh.Algorithm3D", 10)
    gmsh.model.mesh.generate(3)
    out.parent.mkdir(parents=True, exist_ok=True)
    gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)
    gmsh.option.setNumber("Mesh.Binary", 1)
    gmsh.write(str(out))
    n = len(gmsh.model.mesh.getElementsByType(4)[0])
    gmsh.finalize()
    return dict(tets=n)


def config(kind: str, mesh: Path, out: Path, names, Lj: float, lead_tags: bool = False, surfaces=None) -> dict:
    """``lead_tags``: the mesh has the leads as "lead1" and "lead2" (``build``): they join their pad's terminal, or the metal.
    ``surfaces``: lists of conductor names (and "ground", "lead1", "lead2"), one MS surface integral each, instead of the usual five."""
    metal = [n for n in ORDER if n in names]
    own = {"pad1": ["lead1"], "pad2": ["lead2"]} if lead_tags else {}
    tags = lambda g: [METAL[m] for n in g for m in [n, *own.get(n, [])]]                                                       # noqa: E731
    usual = (["pad1", "pad2"], [n for n in metal if n.startswith("bus")], ["ground"], ["res", "line", "drive"], [*metal, "ground"])
    surface = lambda: [dict(Index=i, Attributes=[METAL[n] for n in g] if surfaces else tags(g), Type="MS", Thickness=3.0e-6, Permittivity=10.0,   # noqa: E731
                            LossTan=1.0) for i, g in enumerate(surfaces or usual, start=1) if g]
    cfg = dict(Problem=dict(Type="Eigenmode" if kind == "eigen" else "Electrostatic", Verbose=2, Output=str(out)),
               Model=dict(Mesh=str(mesh), L0=1.0e-3),
               Domains=dict(Materials=[dict(Attributes=[1], Permeability=1.0, Permittivity=EPS), dict(Attributes=[2], Permeability=1.0, Permittivity=1.0)],
                            Postprocessing=dict(Energy=[dict(Index=1, Attributes=[1]), dict(Index=2, Attributes=[2])])))
    if kind == "eigen":
        cfg["Boundaries"] = dict(PEC=dict(Attributes=[*tags(metal), METAL["ground"], TAG["outer"]]),
                                 LumpedPort=[dict(Index=1, Attributes=[TAG["junction"]], Direction="+X", L=Lj * 1e-9, C=2e-15)],
                                 Postprocessing=dict(Dielectric=surface()))
        cfg["Solver"] = dict(Order=2, Eigenmode=dict(N=1, Tol=1e-8, Target=3.0, Save=0),
                             Linear=dict(Type="MUMPS", KSPType="GMRES", Tol=1e-9, MaxIts=300, MGMaxLevels=1))
    else:
        cfg["Boundaries"] = dict(Ground=dict(Attributes=[METAL["ground"], TAG["outer"]]),
                                 Terminal=[dict(Index=i, Attributes=tags([n])) for i, n in enumerate(metal, start=1)])
        cfg["Solver"] = dict(Order=2, Electrostatic=dict(Save=0), Linear=dict(Type="BoomerAMG", KSPType="CG", Tol=1e-10, MaxIts=300))
    return cfg


def solve(kind: str, N, gap_um: float, L: float, edge=0.008, reach=0.35, cores=5, Lj=10.26, tag="", fresh=False, grow=0.0, leads=True, lead_edge=0.0,
          near=0.0, junction=0.004, lead_reach=0.06, max_gb=24.0, port_h=0.0, shift=None, lead_tags=False, surfaces=None, design="generic",
          save_fields=False, fix_tips=False, layout=None) -> Path:
    """Draw, mesh and solve one generic cell ("static": capacitance matrix; "eigen": the qubit mode with the junction as a lumped port);
    returns the run folder (an existing finished one is reused unless ``fresh``). ``N``: neighbours (0, 1, 2, 4, 6), ``gap_um``: the gap
    between the pads, ``L`` (mm): pad length, ``edge``, ``reach`` (mm): element size on every metal edge and how far it takes to grow to
    0.3 mm; ``grow`` (mm): every edge moved outwards (``grown``), or only those of the groups in ``shift`` (``shifted``); ``fix_tips``:
    the junction gap held; ``leads``: False for plain pads with the junction across the whole gap; ``layout``: a drawing of its own in the
    same form (shapes_generic.py). ``junction``, ``lead_reach``: sizes of the junction's and the leads' own fields (build); ``max_gb``:
    memory at which the solve is stopped; ``port_h``: height (mm) of the junction's port sheet; ``lead_tags``, ``surfaces``: see ``config``;
    ``save_fields``: ParaView fields and the mesh kept in the run folder. ``design`` is "generic" only (kept for the callers' keywords)."""
    if design != "generic":
        raise ValueError("generic cells only")
    name = f"gcell_{kind}_n{N}_g{gap_um:03.0f}_L{L * 1e3:.1f}_e{edge * 1e3:02.0f}_r{reach * 1e3:.0f}" + (f"_{tag}" if tag else "")
    run = HERE / "runs" / name
    if (run / "stats.json").exists() and not fresh and json.loads((run / "stats.json").read_text())["exit_code"] == 0:
        return run
    run.mkdir(parents=True, exist_ok=True)
    lay = layout if layout is not None else cell_generic(N, gap_um * 1e-3, kind == "eigen", L)
    if not leads:                                           # plain pads, the junction sheet across the whole gap
        lay = dict(lay, leads={}, junction=(-gap_um * 5e-4, gap_um * 5e-4, -GEN["lead_base"], GEN["lead_base"]))
    if port_h:
        lay = dict(lay, junction=(*lay["junction"][:2], -port_h / 2, port_h / 2))
    if grow:
        lay = grown(lay, grow, fix_tips) if shift is None else shifted(lay, grow, shift, fix_tips=fix_tips)
    mesh = HERE / "build" / "tagged" / f"{name}.msh"
    box = (near, gap_um * 5e-4 + 0.14 + 0.15, L / 2 + 0.15, 0.15) if near else ()
    info = build(lay, edge, reach, mesh, junction=junction, threads=cores, lead_edge=lead_edge, box=box, lead_reach=lead_reach, lead_tags=lead_tags)
    shutil.rmtree(run / "postpro", ignore_errors=True)
    cfg = config(kind, mesh, run / "postpro", lay["metal"], Lj, lead_tags, surfaces)
    if save_fields:                                         # ParaView fields of the mode, or of every terminal at 1 V; the mesh is kept in the run folder
        keep = run / "mesh.msh"
        cfg["Model"]["Mesh"] = str(keep)
        if kind == "eigen":
            cfg["Solver"]["Eigenmode"]["Save"] = 1
        else:
            cfg["Solver"]["Electrostatic"]["Save"] = len(cfg["Boundaries"]["Terminal"])
        cfg["Problem"]["OutputFormats"] = dict(Paraview=True, GridFunction=False)
        shutil.copy(mesh, keep)
        (run / "layout.json").write_text(json.dumps(lay, indent=1))
    (run / "config.json").write_text(json.dumps(cfg, indent=1))
    st = palace(run / "config.json", run, run / "palace.log", cores, max_gb)
    st.update(name=name, **info)
    (run / "stats.json").write_text(json.dumps(st, indent=1))
    mesh.unlink()
    if st["exit_code"]:
        raise RuntimeError("\n".join((run / "palace.log").read_text().splitlines()[-25:]))
    return run


def table(path: Path) -> list:
    """Rows of a Palace CSV file as dicts."""
    import csv
    with open(path) as fh:
        rows = list(csv.reader(fh))
    head = [h.strip() for h in rows[0]]
    return [dict(zip(head, map(float, r))) for r in rows[1:] if r]


def matrix(run: Path):
    """Conductor names (run/names.json, written by the caller in ORDER) and the symmetrised capacitance matrix (fF) of a static run."""
    rows = table(run / "postpro" / "terminal-C.csv")
    C = np.array([[r[k] for k in list(r)[1:]] for r in rows]) * 1e15
    names = json.loads((run / "names.json").read_text())
    return names, (C + C.T) / 2


def qubit(names, C) -> dict:
    """Seen across the junction, the pads floating and everything else held still."""
    a, b, x = C[0, 0], C[1, 1], C[0, 1]
    s = (b + x) / (a + b + 2 * x)                             # pad 1 at s, pad 2 at s - 1 volts
    v = np.array([s, s - 1])
    eff = {m: float(-(C[k, :2] @ v)) for k, m in enumerate(names) if k > 1}
    return dict(Cq=float((a * b - x * x) / (a + b + 2 * x)), swing=float(s), eff=eff)


def _tree_rss_kb(root: int) -> int:
    """Resident memory of a process and all its descendants, summed."""
    rows = subprocess.run(["ps", "-axo", "pid=,ppid=,rss="], capture_output=True,
                          text=True).stdout.split("\n")
    kids, rss = {}, {}
    for row in rows:
        parts = row.split()
        if len(parts) == 3:
            pid, ppid, kb = map(int, parts)
            kids.setdefault(ppid, []).append(pid)
            rss[pid] = kb
    total, stack = 0, [root]
    while stack:
        pid = stack.pop()
        total += rss.get(pid, 0)
        stack.extend(kids.get(pid, []))
    return total


def launcher(cores: int) -> list:
    """Our own build, or the prebuilt wheel when PALACE_WHEEL names its ``bin`` folder."""
    wheel = os.environ.get("PALACE_WHEEL")
    if wheel:
        return [f"{wheel}/palace-mpiexec", "-n", str(cores), f"{wheel}/palace"]
    return [str(PALACE), "-np", str(cores)]


def palace(cfg_path: Path, cwd: Path, log: Path, cores: int, max_gb: float = 20.0) -> dict:
    """Run Palace on one configuration, one solve at a time on this computer (a lock file in build/), stopped above ``max_gb``."""
    (HERE / "build").mkdir(exist_ok=True)
    with open(HERE / "build" / "solver.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
        peak = 0
        t0 = time.time()
        with open(log, "w") as fh:
            proc = subprocess.Popen([*launcher(cores), str(cfg_path)], cwd=cwd, stdout=fh, stderr=subprocess.STDOUT, env=env)
            done = threading.Event()

            def watch():
                nonlocal peak
                while not done.wait(0.5):
                    peak = max(peak, _tree_rss_kb(proc.pid))
                    if peak > max_gb * 1024 ** 2:            # leave room for whatever else is running
                        proc.terminate()

            t = threading.Thread(target=watch, daemon=True)
            t.start()
            code = proc.wait()
            done.set()
            t.join()
        return dict(exit_code=code, seconds=round(time.time() - t0, 1), peak_memory_gb=round(peak / 1024 ** 2, 2), cores=cores)
