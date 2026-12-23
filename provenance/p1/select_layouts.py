"""Pick 20 qubit layouts from SQuADDS_PlanarCapacitance (CC-BY-4.0) and write them with every metal edge moved by -b, 0, +b.

    .venv-qcap/bin/python -I select_layouts.py            # downloads the GDS files it needs (2 s apart), writes gds/ and layouts.json

Seven Xmons (grounded cross, one or two claws), seven TransmonPockets (two floating pads, one or two connection pads), and six
quantum-metal qubits the paper's model never saw in training (concentric, star, pocket with teeth, cross with flux line,
interdigitated, pocket6). Xmons and pockets are spread over their cross gap and pad gap.

One change to the drawings: a pocket's connection pad ends in a CPW stub 2 um from the ground (where Q3D had a port). A bias of
1.5 um would close that gap, so the last 8 um of the stub are cut off (end gap 10 um). Layouts with that change are marked
``modified``; their Q3D matrix no longer applies. Every other base drawing is the dataset's own.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import shapely
from shapely.geometry import box

sys.dont_write_bytecode = True
import common as CM                                         # noqa: E402

URL = "https://huggingface.co/datasets/SQuADDS/SQuADDS_PlanarCapacitance/resolve/main/"
QM = ["TransmonConcentric", "StarQubit", "TransmonPocketTeeth", "TransmonCrossFL", "TransmonInterdigitated", "TransmonPocket6"]
# qubit conductors (0-based, file order) and whether the qubit is grounded, for the quantum-metal classes, read off the drawings
QM_PADS = {"TransmonConcentric": [0, 1], "StarQubit": [3], "TransmonPocketTeeth": [0, 1], "TransmonCrossFL": [1],
           "TransmonInterdigitated": [1, 2], "TransmonPocket6": [0, 1]}
# TransmonConcentric was tried and dropped: on its 512-sided circles GMRES needed about 240 iterations per solve
EIGEN = {"xmon_1", "xmon_6", "pocket_1", "pocket_4", "pocket_6", "TransmonPocketTeeth", "TransmonPocket6"}


def designs() -> pd.DataFrame:
    ds = pd.concat([pd.read_parquet(CM.DATA / f"designs/designs-{s}.parquet") for s in ("train", "val", "test")])
    return ds[ds.labelled]


def spread(df: pd.DataFrame, key, n: int) -> pd.DataFrame:
    """n rows at evenly spaced quantiles of key."""
    df = df.assign(_k=df.params.map(lambda p: key(json.loads(p)))).sort_values("_k").reset_index(drop=True)
    idx = sorted({int(round(q * (len(df) - 1))) for q in np.linspace(0.03, 0.97, n)})
    return df.iloc[idx]


def pick() -> list[tuple[str, pd.Series, str]]:
    ds = designs()
    out = []
    x = ds[(ds.family == "xmon") & (ds.min_gap_um >= 7.5)]
    for k, (_, r) in enumerate(spread(x, lambda p: p["generator"]["params"]["cross_gap"], 7).iterrows()):
        out.append((f"xmon_{k + 1}", r, "xmon"))
    p = ds[(ds.family == "transmon_pocket") & (ds.paper_family == "TransmonPocket") & ds.n_conductors.isin([4, 5])]
    for k, (_, r) in enumerate(spread(p, lambda p: p["generator"]["params"]["pad_gap"], 7).iterrows()):
        out.append((f"pocket_{k + 1}", r, "pocket"))
    q = ds[ds.family == "quantum_metal_library"]
    for cls in QM:
        r = [row for _, row in q.iterrows() if json.loads(row.params)["generator"].get("class") == cls][0]
        out.append((cls, r, cls))
    return out


def fetch(path: str, dest) -> None:
    if dest.exists():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    code = subprocess.run(["curl", "-s", "-L", "-o", str(dest), "-w", "%{http_code}", URL + path], capture_output=True, text=True).stdout
    if code != "200":
        dest.unlink(missing_ok=True)
        sys.exit(f"{path}: HTTP {code}; stopping, not retrying")
    time.sleep(2)


def cut_stubs(lay: dict) -> bool:
    """Cut 8 um off any conductor end that sits within 4 um of the ground next to a Q3D port."""
    changed = False
    for i, c in enumerate(lay["conductors"]):
        if c.distance(lay["ground"]) >= 4.0:
            continue
        near = [p for p in lay["ports"] if p.distance(c) < 0.01]
        if not near:
            raise RuntimeError(f"C{i + 1} is {c.distance(lay['ground']):.2f} um from ground with no port beside it")
        new = c.difference(shapely.unary_union([p.buffer(8.0, join_style="mitre") for p in near]))
        lay["conductors"][i] = CM._largest(new)
        changed = True
    return changed


def junction(lay: dict, pads: list[int]):
    """The port sheet: a 10 um strip across the gap the junction bridges. Two pads: along the line between their centres.
    One island: from the end of its lower arm straight down to the ground (qiskit-metal TransmonCross puts it there)."""
    metal = shapely.unary_union([lay["ground"], *lay["conductors"]])
    a = lay["conductors"][pads[0]]
    if len(pads) == 2:
        b = lay["conductors"][pads[1]]
        ca, cb = np.array(a.centroid.coords[0]), np.array(b.centroid.coords[0])
        if np.allclose(ca, cb, atol=1.0):                           # concentric: straight down from the centre
            strip, vertical = box(ca[0] - 5, ca[1] - 5000, ca[0] + 5, ca[1]), True
        else:
            mid, d = (ca + cb) / 2, cb - ca
            vertical = abs(d[1]) >= abs(d[0])
            strip = (box(mid[0] - 5, min(ca[1], cb[1]), mid[0] + 5, max(ca[1], cb[1])) if vertical
                     else box(min(ca[0], cb[0]), mid[1] - 5, max(ca[0], cb[0]), mid[1] + 5))
        others = [a, b]
    else:
        x = a.centroid.x
        y0 = a.bounds[1]
        strip = box(x - 5, y0 - 400, x + 5, y0 + 1)
        vertical = True
        others = [a, lay["ground"]]
    pieces = strip.difference(metal)
    for g in getattr(pieces, "geoms", [pieces]):
        if all(g.distance(o) < 1e-6 for o in others):
            return g, ("+Y" if vertical else "+X")
    return None, None


def main() -> None:
    L = pd.read_parquet(CM.DATA / "layouts/layouts.parquet").set_index("layout_id")
    meta = {}
    for name, r, kind in pick():
        src = CM.GDS / "source" / f"{name}.gds"
        fetch(L.loc[r.layout_id].path, src)
        lay = CM.read_gds(src)
        modified = cut_stubs(lay)
        areas = [c.area for c in lay["conductors"]]
        if kind == "xmon":
            pads = [int(np.argmax(areas))]
        elif kind == "pocket":
            pads = sorted(int(i) for i in np.argsort(areas)[-2:])
        else:
            pads = QM_PADS[kind]
        gaps = {}
        for v, s in (("m", -1), ("0", 0), ("p", 1)):
            lv = CM.biased(lay, s * CM.B)
            CM.write_gds(lv, CM.GDS / f"{name}_{v}.gds")
            back = CM.read_gds(CM.GDS / f"{name}_{v}.gds")         # what QCap and Palace will read
            assert len(back["conductors"]) == len(lay["conductors"])
            gaps[v] = min(CM.min_gaps(back).values())
            if v == "0":
                area0 = back["ground"].area
            if v == "p":
                grow = (back["ground"].area - area0) / CM.B          # metal perimeter of the ground, roughly
        jun, direction = junction(lay, pads)
        prm = json.loads(r.params)
        gen = prm.get("generator", {}).get("params") or {}
        meta[name] = dict(design_id=r.design_id, split=r.split, family=r.paper_family, kind=kind, n_conductors=len(lay["conductors"]),
                          pads=pads, grounded=len(pads) == 1, modified=modified, chip_um=list(lay["ground"].bounds),
                          min_gap_um={k: round(v, 3) for k, v in gaps.items()}, areas_um2=[round(a, 1) for a in areas],
                          ground_edge_um=round(grow, 1), params={k: round(v, 3) for k, v in gen.items() if isinstance(v, (int, float))},
                          junction=None if jun is None else shapely.to_wkt(jun, rounding_precision=4), junction_direction=direction,
                          eigen=name in EIGEN, source_gds=L.loc[r.layout_id].path)
        print(f"{name:24s} {r.design_id:26s} {r.paper_family:30s} pads {pads} min gap -b/0/+b {gaps['m']:.2f}/{gaps['0']:.2f}/{gaps['p']:.2f} um"
              f"{'  (stub cut)' if modified else ''}  junction {'yes' if jun is not None else 'no'}", flush=True)
    CM.save("layouts.json", meta)


if __name__ == "__main__":
    main()
