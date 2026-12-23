"""P4 on the generic cells (CELLS.md) for the edge-rule paper: each edge group's part of X, and its share of the loss.

    P4G_CORES=3 nice -n 8 build/venv/bin/python -W ignore p4_generic.py SERIES [SERIES ...]

X = d ln C / d b is a sum over all edges, so moving one group of edges alone gives that group's part of X. Cell g6_100 unless said.
Series:
  S   static solves (5 um at the edges, reach 0.8 mm, junction field 4 um, no lead field), only one group of edges moved by -1.5 / +1.5 um
      (generic_cell_builder.shifted): "pads", "ground", "bars", "leads", "other" (readout pad, readout line, drive) and "all" of them
      together; three meshes of each (Gmsh does not give the same mesh twice).
  S2  one more mesh of each static pair.
  G   all edges moved with generic_cell_builder.grown, for comparison (leaves a 1.5 um slot between pad and lead at -1.5 um).
  L1, L1all  the one-neighbour cell g1_100: the leads alone, or all edges, four meshes.
  G1  g1_100: pads, bars, ground and other alone, two meshes.
  LF, LF1  the leads alone with their tips held (junction gap fixed), g6_100 or g1_100, two meshes.
  E   eigenmode solves, pads 16, 8, 4 um, leads four times finer with a graded lead field (lead_reach = reach, junction field at the lead
      size), the leads tagged on their own; MS surface integral over the metal of each group; four meshes each.
  E2  the same at 2 um (leads 0.5 um), three meshes: is each group on its straight line in ln h by then?
Writes p4_generic_results.json, one section per kind and cell, one entry per run.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.dont_write_bytecode = True
import generic_cell_builder as N                                  # noqa: E402
from generic_cell_builder import table                                   # noqa: E402

HERE = Path(__file__).resolve().parent
KEY = "g6_100"
SHAPE = dict(design="generic")
n, gap, L = 6, 100, N.GEN["pad_l"]
NAMES = [m for m in N.ORDER if m in N.cell_generic(6, 0.1, False)["metal"]]
REACH = {16: 0.80, 8: 0.50, 4: 0.35, 2: 0.35}                    # 2 um with the 4 um mesh's reach: P2 (e), no slivers
SETS = {"pads": ("pads",), "ground": ("ground",), "bars": ("bars",), "leads": ("leads",), "other": ("other",), "all": N.GROUPS}
BUSES = [f"bus{k}" for k in range(1, 7)]
SURFACES = {"pads": ["pad1", "pad2"], "leads": ["lead1", "lead2"], "ground": ["ground"], "bars": BUSES, "other": ["res", "line", "drive"],
            "all": ["pad1", "pad2", "lead1", "lead2", "res", "line", "drive", *BUSES, "ground"]}
CORES, MAX_GB = int(__import__('os').environ.get('P4G_CORES', 4)), 16.0


def save(section: str, key: str, value) -> None:
    path = HERE / "p4_generic_results.json"
    res = json.loads(path.read_text()) if path.exists() else {}
    res.setdefault(section, {})[key] = value
    path.write_text(json.dumps(res, indent=1))


def static(group: str, d: float, rep: int, old: bool = False, key: str = KEY, fix_tips: bool = False) -> dict:
    from generic_cell_builder import matrix, qubit
    nn = int(key[1:].split("_")[0])                         # "g6_100" or "g1_100"
    tag = f"p4g_{'grown' if old else group}{'_fixtips' if fix_tips else ''}_grow{d * 1e3:+.1f}" + (f"_rep{rep}" if rep else "")
    run = N.solve("static", nn, gap, L, 0.005, 0.80, cores=CORES, grow=d, leads=True, tag=tag, max_gb=MAX_GB,
                  shift=None if old else SETS[group], fix_tips=fix_tips, **SHAPE)
    (run / "names.json").write_text(json.dumps([m for m in N.ORDER if m in N.cell_generic(nn, 0.1, False)["metal"]]))
    st = json.loads((run / "stats.json").read_text())
    q = qubit(*matrix(run))
    return dict(cell=key, group="grown" if old else group, d_um=d * 1e3, rep=rep, run=run.name, Cq=q["Cq"], tets=st["tets"], seconds=st["seconds"],
                peak_gb=st["peak_memory_gb"])


def eigen(h: int, rep: int) -> dict:
    hl = h / 4
    run = N.solve("eigen", n, gap, L, h * 1e-3, REACH[h], cores=CORES, tag=f"p4g_l{hl:g}_g" + (f"_rep{rep}" if rep else ""), lead_edge=hl * 1e-3,
                  lead_reach=REACH[h], junction=hl * 1e-3, max_gb=MAX_GB, lead_tags=True, surfaces=list(SURFACES.values()), **SHAPE)
    q = table(run / "postpro" / "surface-Q.csv")[0]
    st = json.loads((run / "stats.json").read_text())
    f = table(run / "postpro" / "eig.csv")[0]["Re{f} (GHz)"]
    k = re.search(r"^ kappa\s+(\S+)\s+(\S+)", (run / "palace.log").read_text(), re.M)
    return dict(h_um=h, lead_um=hl, rep=rep, run=run.name, p={g: q[f"p_surf[{i}]"] for i, g in enumerate(SURFACES, start=1)}, f_GHz=f,
                tets=st["tets"], seconds=st["seconds"], peak_gb=st["peak_memory_gb"], **(dict(kappa_max=float(k.group(2))) if k else {}))


def main(names) -> None:
    for name in names:
        if name in ("S", "S2", "G"):
            reps = {"S": (0, 1, 2), "S2": (3,), "G": (0,)}[name]
            for rep in reps:
                for group in (("all",) if name == "G" else SETS):
                    for d in (-0.0015, 0.0015):
                        r = static(group, d, rep, old=name == "G")
                        save("static", r["run"], r)
                        print(f"{name} {r['group']:6s} {r['d_um']:+.1f} um rep {rep}: Cq {r['Cq']:.4f} fF  tets {r['tets']}  {r['seconds']:.0f} s {r['peak_gb']:.1f} GB", flush=True)
        elif name == "G1":                                 # the one-neighbour cell's other groups moved alone (pads, bars, ground, other), two meshes
            for rep in range(2):
                for group in ("pads", "bars", "ground", "other"):
                    for d in (-0.0015, 0.0015):
                        r = static(group, d, rep, key="g1_100")
                        save("static_g1_100", r["run"], r)
                        print(f"G1 {group:6s} {r['d_um']:+.1f} um rep {rep}: Cq {r['Cq']:.4f} fF", flush=True)
        elif name in ("LF", "LF1"):                         # the leads moved alone with their tips held (junction gap fixed): g6_100 or g1_100, two meshes
            key = "g6_100" if name == "LF" else "g1_100"
            for rep in range(2):
                for d in (-0.0015, 0.0015):
                    r = static("leads", d, rep, key=key, fix_tips=True)
                    r["group"] = "leads_fixtips"
                    save(f"static_fixtips_{key}", r["run"], r)
                    print(f"{name} leads, tips held {r['d_um']:+.1f} um rep {rep}: Cq {r['Cq']:.4f} fF", flush=True)
        elif name in ("L1", "L1all"):                       # the generic one-neighbour cell (the bias cell): leads alone, or all edges, four meshes
            for rep in range(4):
                for d in (-0.0015, 0.0015):
                    r = static("leads" if name == "L1" else "all", d, rep, key="g1_100")
                    save("static_g1_100", r["run"], r)
                    print(f"L1 leads {r['d_um']:+.1f} um rep {rep}: Cq {r['Cq']:.4f} fF  tets {r['tets']}  {r['seconds']:.0f} s {r['peak_gb']:.1f} GB", flush=True)
        elif name in ("E", "E2"):
            for rep in range(4 if name == "E" else 3):
                for h in ((16, 8, 4) if name == "E" else (2,)):
                    r = eigen(h, rep)
                    save("eigen", r["run"], r)
                    print(f"{name} {h:2d} um rep {rep}: " + "  ".join(f"{g} {v * 1e5:.3f}" for g, v in r["p"].items())
                          + f" (1e-5)  f {r['f_GHz']:.4f} GHz  tets {r['tets']}  kappa {r.get('kappa_max', 0):.0f}  {r['seconds']:.0f} s {r['peak_gb']:.1f} GB", flush=True)
        else:
            raise SystemExit(f"unknown series {name}")


if __name__ == "__main__":
    main(sys.argv[1:])
