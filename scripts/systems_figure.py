"""The figure of the solved cells (figures/systems.pdf): what the cells look like, a mesh, and the fields.   No number of the text comes from it.

    python systems_figure.py prepare [--fields open_solver/FIELDS.md] [--neighbour-cell open_solver/neighbour_cell.py]   # the development repository only
    python systems_figure.py [--partial]                                                                                  # draw, either repository

prepare reads the sources named in the field solver's FIELDS.md and writes small files to data/systems/ (beside main.tex in
the development repository; data/systems/ in capsurf, copied by paper_repo.py export), from which the figure is drawn:
  layouts.json            the six generic cells as drawn (neighbour_cell.cell_generic, eigenmode form: lines tied into the ground), um
  mesh_g1_100.npz         triangles of the metal plane (z = 0) of the eigenmode mesh of the one-neighbour cell with graded leads, in a window
  field_g1_100.npz        |E| of that eigenmode 0.25 um under the metal plane, in silicon, sampled on a 2 um grid (V/m; mode energy 1 J)
  bem_charge_g1_100.npz   the boundary-element surface charge of the same cell (fC/um^2, both faces, +1 fC on pad 1 and -1 fC on pad 2)
Panels: (a) the six cells from above; (b) the mesh at a pad corner and a lead; (c) |E| at the substrate surface; (d) the surface charge.
Missing files stop the drawing unless --partial (the panel then says what is missing).  Light: one core, a minute at most.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

SCRIPT = Path(__file__).resolve().parent
if (SCRIPT / "main.tex").exists():                          # the development repository: docs/papers/edge-rule/
    ROOT, HERE = SCRIPT.parents[2], SCRIPT
    DATA = HERE / "data" / "systems"
else:                                                       # capsurf: scripts/
    ROOT, HERE = SCRIPT.parent, SCRIPT.parent / "paper"
    DATA = ROOT / "data" / "systems"
CELLS = (("0_100", 0, 100), ("1_100", 1, 100), ("2_100", 2, 100), ("4_100", 4, 100), ("6_100", 6, 100), ("2_40", 2, 40))
MESH_WINDOW = (-60.0, 230.0, -20.0, 230.0)                  # um: the right lead, pad 2 and its outer corner, the gap between the pads
INSET_AT = (-46.0, 112.0, 92.0, 43.0)                       # um: where the lead's zoom sits, in the bare gap between the pads
LEAD_WINDOW = (-2.0, 22.0, -6.0, 6.0)                       # um: the lead's tip at the junction, for the inset
FIELD_WINDOW = (-400.0, 400.0, -350.0, 350.0)               # um: the pocket of the one-neighbour cell and its rim
DEPTH_UM, STEP_UM = 0.25, 2.0
# Okabe-Ito colours (safe for colour-blind readers, distinct in grey print)
COLOURS = dict(pads="#0072B2", bars="#E69F00", other="#009E73", leads="#D55E00", junction="#000000", ground="#BBBBBB", bare="#FFFFFF")
INK, SOFT = "#191919", "#666666"


def group(name: str) -> str:
    return "pads" if name.startswith("pad") else "bars" if name.startswith("bus") else "other"


# ---------------------------------------------------------------- prepare (the development repository, once the field runs exist)
def sources(fields_md: Path) -> dict:
    """Paths named in FIELDS.md: the eigenmode folder of the one-neighbour cell and the boundary-element charge file."""
    text = fields_md.read_text()
    base = fields_md.parent
    out = {}
    m = re.search(r"`(runs/gcell_eigen_n1_g100[^`]*fields[^`]*?)/?`", text)
    if m:
        out["eigen"] = base / m.group(1)
    m = re.search(r"`(fields/bem_charge_g1_100\.npz)`", text)
    if m:
        out["charge"] = base / m.group(1)
    return out


def prepare_layouts(nc_path: Path) -> None:
    sys.path.insert(0, str(nc_path.parent))
    sys.dont_write_bytecode = True
    import importlib
    N = importlib.import_module(nc_path.stem)
    um = lambda r: [round(1e3 * v, 6) for v in r]                                               # noqa: E731
    out = {}
    for key, n, gap in CELLS:
        lay = N.cell_generic(n, gap * 1e-3, True)
        out[key] = dict(metal={k: [um(r) for r in rs] for k, rs in lay["metal"].items()}, cuts=[um(c) for c in lay["cuts"]],
                        leads={k: [um(p) for p in pts] for k, pts in lay["leads"].items()}, junction=um(lay["junction"]))
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / "layouts.json").write_text(json.dumps(dict(source="neighbour_cell.cell_generic (open_solver/CELLS.md), eigenmode form, um", cells=out), indent=1))
    print("layouts.json")


def prepare_mesh(msh: Path) -> None:
    import meshio
    m = meshio.read(msh)
    P = 1e3 * m.points                                      # mm -> um
    tris = [(c.data, m.cell_data.get("gmsh:physical", [None] * len(m.cells))[k]) for k, c in enumerate(m.cells) if c.type == "triangle"]
    T = np.vstack([t for t, _ in tris])
    tag = np.concatenate([p if p is not None else np.zeros(len(t), int) for t, p in tris])
    flat = np.all(np.abs(P[T, 2]) < 1e-6, axis=1)
    c = P[T].mean(axis=1)
    x0, x1, y0, y1 = MESH_WINDOW
    keep = flat & (c[:, 0] > x0 - 20) & (c[:, 0] < x1 + 20) & (c[:, 1] > y0 - 20) & (c[:, 1] < y1 + 20)
    T, tag = T[keep], tag[keep]
    used, inv = np.unique(T, return_inverse=True)
    names = {int(v[0]): k for k, v in m.field_data.items()} if m.field_data else {}
    DATA.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(DATA / "mesh_g1_100.npz", xy=P[used, :2].astype(np.float32), tri=inv.reshape(-1, 3).astype(np.int32), tag=tag.astype(np.int16),
                        tag_names=np.array(json.dumps(names)), source=np.array(str(msh)))
    print(f"mesh_g1_100.npz: {len(T)} triangles from {msh}")


def prepare_field(folder: Path) -> None:
    import os
    os.environ.setdefault("VTK_SMP_MAX_THREADS", "1")       # one core: the Mac's cores belong to the solves
    import pyvista as pv
    pvd = sorted((folder / "postpro" / "paraview").rglob("*.pvd"))
    if not pvd:
        raise FileNotFoundError(f"no .pvd under {folder}/postpro/paraview")
    reader = pv.get_reader(str(pvd[0]))
    reader.set_active_time_point(0)                         # the first (here the only) mode: the qubit
    mesh = reader.read()
    mesh = mesh.combine() if isinstance(mesh, pv.MultiBlock) else mesh
    names = [n for n in mesh.point_data if n.startswith("E")] or [n for n in mesh.cell_data if n.startswith("E")]
    x0, x1, y0, y1 = FIELD_WINDOW
    xs, ys = np.arange(x0, x1 + STEP_UM / 2, STEP_UM), np.arange(y0, y1 + STEP_UM / 2, STEP_UM)
    grid = pv.ImageData(dimensions=(len(xs), len(ys), 1), spacing=(STEP_UM * 1e-3, STEP_UM * 1e-3, 1.0), origin=(x0 * 1e-3, y0 * 1e-3, -DEPTH_UM * 1e-3))
    s = grid.sample(mesh)
    E2 = sum(np.sum(np.asarray(s.point_data[n], float) ** 2, axis=1) for n in names if np.asarray(s.point_data[n]).ndim == 2)
    E = np.sqrt(E2).reshape(len(ys), len(xs))
    E[~np.asarray(s.point_data["vtkValidPointMask"], bool).reshape(E.shape)] = np.nan
    DATA.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(DATA / "field_g1_100.npz", x_um=xs.astype(np.float32), y_um=ys.astype(np.float32), E=E.astype(np.float32), arrays=np.array(names),
                        depth_um=DEPTH_UM, source=np.array(str(pvd[0])))
    print(f"field_g1_100.npz: |E| from {', '.join(names)} at {DEPTH_UM} um under the metal plane, {E.shape} points")


def prepare(args) -> None:
    md = Path(args.fields) if args.fields else ROOT / "open_solver" / "FIELDS.md"
    src = sources(md) if md.exists() else {}
    nc = Path(args.neighbour_cell) if args.neighbour_cell else ROOT / "open_solver" / "neighbour_cell.py"
    if "cell_generic" in (nc.read_text() if nc.exists() else ""):
        prepare_layouts(nc)
    else:
        print(f"layouts: {nc} has no cell_generic (give --neighbour-cell); kept {DATA / 'layouts.json'}")
    msh = Path(args.mesh) if args.mesh else (src["eigen"] / "mesh.msh" if "eigen" in src else None)
    if msh and msh.exists():
        prepare_mesh(msh)
    else:
        print(f"mesh: {msh} not found; kept {DATA / 'mesh_g1_100.npz'}")
    if "eigen" in src and src["eigen"].exists():
        prepare_field(src["eigen"])
    else:
        print(f"field: eigenmode folder {src.get('eigen')} not found (FIELDS.md {md})")
    if "charge" in src and src["charge"].exists():
        DATA.mkdir(parents=True, exist_ok=True)
        (DATA / "bem_charge_g1_100.npz").write_bytes(src["charge"].read_bytes())
        print("bem_charge_g1_100.npz")
    else:
        print(f"charge: {src.get('charge')} not found")


# ---------------------------------------------------------------- draw (either repository)
def draw_cell(ax, lay, extent):
    from matplotlib.patches import Polygon, Rectangle
    x0, x1, y0, y1 = extent
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, color=COLOURS["ground"], lw=0, zorder=0))
    for c in lay["cuts"]:
        ax.add_patch(Rectangle((c[0], c[2]), c[1] - c[0], c[3] - c[2], color=COLOURS["bare"], lw=0, zorder=1))
    for name, rs in lay["metal"].items():
        for r in rs:
            ax.add_patch(Rectangle((r[0], r[2]), r[1] - r[0], r[3] - r[2], color=COLOURS[group(name)], lw=0, zorder=2))
    for pts in lay["leads"].values():
        ax.add_patch(Polygon(pts, closed=True, color=COLOURS["leads"], lw=0, zorder=3))
    j = lay["junction"]
    ax.add_patch(Rectangle((j[0], j[2]), j[1] - j[0], j[3] - j[2], color=COLOURS["junction"], lw=0, zorder=4))
    ax.set(xlim=(x0, x1), ylim=(y0, y1), aspect="equal", xticks=[], yticks=[])
    for s in ax.spines.values():
        s.set_visible(False)


def outline(ax, lay, lw=0.4, color="white"):
    """Edges of the metal of a cell, over a field map."""
    from matplotlib.patches import Polygon, Rectangle
    for name, rs in lay["metal"].items():
        for r in rs:
            ax.add_patch(Rectangle((r[0], r[2]), r[1] - r[0], r[3] - r[2], fill=False, ec=color, lw=lw, zorder=5))
    for c in lay["cuts"]:
        ax.add_patch(Rectangle((c[0], c[2]), c[1] - c[0], c[3] - c[2], fill=False, ec=color, lw=lw, ls=(0, (2, 1)), zorder=5))
    for pts in lay["leads"].values():
        ax.add_patch(Polygon(pts, closed=True, fill=False, ec=color, lw=lw, zorder=5))


def missing(ax, what):
    ax.text(0.5, 0.5, f"waiting for\n{what}", transform=ax.transAxes, ha="center", va="center", color="#D55E00", fontsize=7)
    ax.set(xticks=[], yticks=[])


def draw(args) -> int:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    from matplotlib.colors import LogNorm
    plt.rcParams.update({"savefig.bbox": "tight", "savefig.pad_inches": 0.03, "font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True, "axes.unicode_minus": False, "font.size": 7, "axes.linewidth": 0.5,
                         "axes.edgecolor": SOFT, "xtick.color": SOFT, "ytick.color": SOFT, "xtick.labelcolor": INK, "ytick.labelcolor": INK,
                         "xtick.major.size": 2, "ytick.major.size": 2, "pdf.fonttype": 42})
    have = {k: DATA / f for k, f in (("layouts", "layouts.json"), ("mesh", "mesh_g1_100.npz"), ("field", "field_g1_100.npz"), ("charge", "bem_charge_g1_100.npz"))}
    lack = [str(p) for p in have.values() if not p.exists()]
    if lack and not args.partial:
        print("missing:\n  " + "\n  ".join(lack), file=sys.stderr)
        return 2
    lays = json.loads(have["layouts"].read_text())["cells"] if have["layouts"].exists() else {}
    fig = plt.figure(figsize=(7.0, 4.15))
    top = fig.add_gridspec(1, 6, left=0.01, right=0.99, top=0.95, bottom=0.60, wspace=0.06)
    bot = fig.add_gridspec(1, 3, left=0.065, right=0.925, top=0.50, bottom=0.08, wspace=0.5)
    # (a) the six cells
    below, above, side = 175.0, 185.0, 40.0                 # um around the pocket: the drive tip below, the feedline bar above
    for k, (key, n, gap) in enumerate(CELLS):
        ax = fig.add_subplot(top[0, k])
        if key not in lays:
            missing(ax, "layouts.json")
            continue
        p = lays[key]["cuts"][0]
        ext = (p[0] - side, p[1] + side, p[2] - below, p[3] + above)
        w = max(lays[c]["cuts"][0][1] - lays[c]["cuts"][0][0] for c in lays) + 2 * side     # same scale in every cell
        cx = (ext[0] + ext[1]) / 2
        draw_cell(ax, lays[key], (cx - w / 2, cx + w / 2, ext[2], ext[3]))
        ax.set_title(f"{n} neighbor{'s' if n != 1 else ''}, {gap} $\\mu$m", fontsize=7, pad=2)
        if k == 0:
            ax.plot([cx - w / 2 + 40, cx - w / 2 + 240], [ext[2] + 30] * 2, color=INK, lw=1.2, solid_capstyle="butt", zorder=6)
            ax.text(cx - w / 2 + 140, ext[2] + 45, "200 $\\mu$m", ha="center", va="bottom", fontsize=6.5, color=INK, zorder=6)
    fig.text(0.005, 0.965, "(a)", fontsize=8, va="bottom")
    labelled = []                                           # (b)-(d): labels on one baseline, set once the axes are placed
    # (b) the mesh
    ax = fig.add_subplot(bot[0, 0])
    if have["mesh"].exists():
        d = np.load(have["mesh"])
        xy, tri, tag = d["xy"], d["tri"], d["tag"]
        names = json.loads(str(d["tag_names"])) if "tag_names" in d else {}
        metal = np.array([names.get(str(t), "") not in ("bare", "") for t in tag])
        ax.add_collection(PolyCollection(xy[tri[metal]], facecolor="#cfe3f3", edgecolor="none", zorder=0))
        ax.triplot(xy[:, 0], xy[:, 1], tri, color=INK, lw=0.12, zorder=1)
        ax.set(xlim=MESH_WINDOW[:2], ylim=MESH_WINDOW[2:], aspect="equal", xlabel="$x$ ($\\mu$m)", ylabel="$y$ ($\\mu$m)")
        ins = ax.inset_axes(list(INSET_AT), transform=ax.transData)
        sel = np.all((xy[tri][:, :, 0] > LEAD_WINDOW[0] - 5) & (xy[tri][:, :, 0] < LEAD_WINDOW[1] + 5) & (np.abs(xy[tri][:, :, 1]) < LEAD_WINDOW[3] + 5), axis=1)
        ins.add_collection(PolyCollection(xy[tri[metal & sel]], facecolor="#cfe3f3", edgecolor="none"))
        ins.triplot(xy[:, 0], xy[:, 1], tri[sel], color=INK, lw=0.12)
        ins.set(xlim=LEAD_WINDOW[:2], ylim=LEAD_WINDOW[2:], aspect="equal", xticks=[], yticks=[])
        for s in ins.spines.values():
            s.set_edgecolor(COLOURS["leads"])
        ax.indicate_inset_zoom(ins, edgecolor=COLOURS["leads"], lw=0.6)
    else:
        missing(ax, "mesh_g1_100.npz")
    labelled.append(("(b)", ax))
    # (c) |E| under the metal plane
    ax = fig.add_subplot(bot[0, 1])
    if have["field"].exists():
        d = np.load(have["field"])
        E = np.ma.masked_invalid(d["E"])
        lo, hi = np.nanpercentile(d["E"], 1), np.nanpercentile(d["E"], 99.9)
        im = ax.pcolormesh(d["x_um"], d["y_um"], E, norm=LogNorm(lo, hi), cmap="cividis", shading="nearest", rasterized=True)
        if "1_100" in lays:
            outline(ax, lays["1_100"], lw=0.25)
        ax.set(xlim=FIELD_WINDOW[:2], ylim=FIELD_WINDOW[2:], aspect="equal", xlabel="$x$ ($\\mu$m)", ylabel="$y$ ($\\mu$m)", xticks=[-300, 0, 300])
        fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03).set_label("$|E|$ (arb. units)", fontsize=7, labelpad=1)
    else:
        missing(ax, "field_g1_100.npz (FIELDS.md)")
    labelled.append(("(c)", ax))
    # (d) boundary-element surface charge
    ax = fig.add_subplot(bot[0, 2])
    if have["charge"].exists():
        d = np.load(have["charge"])
        q = np.abs(d["density"])
        boxes = np.stack([np.c_[d["x0"], d["y0"]], np.c_[d["x1"], d["y0"]], np.c_[d["x1"], d["y1"]], np.c_[d["x0"], d["y1"]]], axis=1)
        pos = q > 0
        lo, hi = np.percentile(q[pos], 50), q[pos].max()                     # from the median: the interiors dark, the edges bright
        pc = PolyCollection(boxes[pos], array=q[pos], cmap="cividis", norm=LogNorm(lo, hi), edgecolor="none", rasterized=True)
        ax.add_collection(pc)
        ax.set(xlim=MESH_WINDOW[:2], ylim=MESH_WINDOW[2:], aspect="equal", xlabel="$x$ ($\\mu$m)", facecolor="white", xticks=[0, 100, 200])   # the window of (b)
        fig.colorbar(pc, ax=ax, fraction=0.05, pad=0.03).set_label("$|\\sigma|$ (fC/$\\mu$m$^2$)", fontsize=7, labelpad=1)
    else:
        missing(ax, "bem_charge_g1_100.npz (FIELDS.md)")
    labelled.append(("(d)", ax))
    for _, ax in labelled:
        ax.apply_aspect()
    top_ = max(ax.get_position().y1 for _, ax in labelled)
    for t, ax in labelled:
        fig.text(ax.get_position().x0, top_ + 0.012, t, fontsize=8, va="bottom")
    out = HERE / "figures" / "systems.pdf"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, metadata={"CreationDate": None}, dpi=400)
    print(out)
    return 0


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    a.add_argument("what", nargs="?", default="draw", choices=("draw", "prepare"))
    a.add_argument("--fields", help="FIELDS.md of the field solver (default open_solver/FIELDS.md)")
    a.add_argument("--neighbour-cell", help="neighbour_cell.py with cell_generic (default open_solver/neighbour_cell.py)")
    a.add_argument("--mesh", help="a .msh to use instead of the eigenmode run's mesh.msh")
    a.add_argument("--partial", action="store_true", help="draw with data missing")
    k = a.parse_args()
    sys.exit(prepare(k) or 0 if k.what == "prepare" else draw(k))
