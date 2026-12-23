"""P1: the edge rule fed by a learned capacitance model (QCap). Shared constants, geometry and helpers.

Lengths in um throughout. The rule (draft, Eq. 1):  p = K * X * ln(R / r0),  X = ln(C+ / C-) / (2 b),  R = 0.6 / X,
K = t eps_eff / (pi (1 + eps_s)),  eps_eff = eps_s^2 / eps_l under the metal (MS), eps_l on the bare substrate (SA).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
GDS = HERE / "gds"                       # source/ (as downloaded), <name>_m.gds, <name>_0.gds, <name>_p.gds
RUNS = HERE / "runs"                     # Palace run folders (not committed)
DATA = Path("hf_data")      # SQuADDS_PlanarCapacitance tables
PALACE = Path("palace")

# The draft's constants (main.tex Sec. II and IV.B; edgerule/rule.py)
T_LAYER, EPS_L, EPS_S = 3e-3, 10.0, 11.45      # um; 11.45 is also QCap's training substrate
R0_MS = 12.8e-3                                # um, the cells' cut-off (draft Sec. III.B: lines with a 0.1 um trench)
C_MS = math.log(1 / R0_MS)                     # 4.358
C_SA = 5.2                                     # edgerule/rule.py FILM_WITH_TRENCH["SA"]; Table II: 5.18 to 5.26
BETA_MESH = 0.107                              # seen-from distance per element size, second-order elements (open_solver/mesh_cutoff.json, 2D)
BETA_3D = 0.17                                 # the same for Palace on 3D Gmsh meshes, P2 (open_solver/P2.md, 18 December): 0.107 leaves 5-6 % too little
REACH_X = 0.6                                  # R = 0.6 / X
B = 1.5                                        # edge bias, um
K = {"MS": T_LAYER * EPS_S ** 2 / (math.pi * EPS_L * (1 + EPS_S)),
     "SA": T_LAYER * EPS_L / (math.pi * (1 + EPS_S))}
CONST = {"MS": C_MS, "SA": C_SA}

# Domain for Palace, chosen to resemble the QCap training stack: 350 um silicon slab, vacuum above and below (QCap's prior:
# "a dielectric slab of that thickness with vacuum below"; Q3D vacuum box 1000 um in z). Outer box at 0 V stands for infinity.
T_SUB, H_TOP, H_BOT = 350.0, 1000.0, 1000.0


def rule(X: float, where: str) -> float:
    """The edge rule with R = 0.6 / X (X in 1/um)."""
    return K[where] * X * (math.log(REACH_X / X) + CONST[where])


def refine(p_mesh: float, X: float, h: float, where: str = "MS", beta: float = BETA_MESH) -> float:
    """Draft Eq. (refine): the share a mesh with elements h at the edges misses, from X."""
    return p_mesh + K[where] * X * (math.log(beta * h) + CONST[where])


def slope(c_minus: float, c_plus: float, b: float = B) -> float:
    return math.log(c_plus / c_minus) / (2 * b)


def qubit_c(Cg: np.ndarray, pads: list[int]) -> float:
    """Capacitance the junction sees. Cg: Maxwell matrix of the floating conductors with the ground plane as reference
    (ground row and column removed). pads: one index (island to ground) or two (island to island). Every other conductor
    floats with zero net charge, as it does in an eigenmode solve where it is unconnected metal."""
    q = np.zeros(len(Cg))
    q[pads[0]] = 1.0
    if len(pads) > 1:
        q[pads[1]] = -1.0
    return float(1.0 / (q @ np.linalg.solve(Cg, q)))


def load(name: str):
    p = HERE / name
    return json.loads(p.read_text()) if p.exists() else {}


def save(name: str, obj) -> None:
    (HERE / name).write_text(json.dumps(obj, indent=1))


# ---------------------------------------------------------------------------------------------------- geometry

def read_gds(path: Path) -> dict:
    """Ground (1/0), conductors (1/10, file order = QCap's C1..Cn), ports (2/0) as shapely geometry in um."""
    import gdstk
    import shapely
    from shapely.geometry import Polygon
    lib = gdstk.read_gds(str(path), unit=1e-6)
    cell = lib.top_level()[0]
    polys = cell.get_polygons()
    mk = lambda p: shapely.make_valid(Polygon(p.points))                                   # noqa: E731  keyholes -> holes
    ground = shapely.unary_union([mk(p) for p in polys if (p.layer, p.datatype) == (1, 0)])
    conductors = [mk(p) for p in polys if (p.layer, p.datatype) == (1, 10)]
    ports = [Polygon(p.points) for p in polys if (p.layer, p.datatype) == (2, 0)]
    conductors = [_largest(c) for c in conductors]
    return dict(ground=_polys(ground), conductors=conductors, ports=ports)


def _polys(g):
    from shapely.geometry import MultiPolygon
    parts = [p for p in getattr(g, "geoms", [g]) if p.geom_type == "Polygon" and p.area > 1e-6]
    return MultiPolygon(parts) if len(parts) > 1 else parts[0]


def _largest(g):
    parts = [p for p in getattr(g, "geoms", [g]) if p.geom_type == "Polygon"]
    return max(parts, key=lambda p: p.area)


def chip_box(lay: dict):
    from shapely.geometry import box
    return box(*lay["ground"].bounds)


def biased(lay: dict, b: float) -> dict:
    """Every metal edge moved outward by b (inward for b < 0): conductors grown, the ground's openings shrunk.
    Sharp (mitred) corners, as a mask offset. The ground's outer rim, the chip boundary, stays where it is."""
    if b == 0:
        return dict(lay)
    box = chip_box(lay)
    holes = box.difference(lay["ground"])
    holes = holes.buffer(-b, join_style="mitre", mitre_limit=20.0)
    ground = _polys(box.difference(holes))
    conductors = [_largest(c.buffer(b, join_style="mitre", mitre_limit=20.0)) for c in lay["conductors"]]
    return dict(lay, ground=ground, conductors=conductors)


def min_gaps(lay: dict) -> dict:
    """Smallest distance of each conductor to ground and to every other conductor."""
    out = {}
    for i, c in enumerate(lay["conductors"]):
        out[f"C{i + 1}-G"] = float(c.distance(lay["ground"]))
        for j in range(i + 1, len(lay["conductors"])):
            out[f"C{i + 1}-C{j + 1}"] = float(c.distance(lay["conductors"][j]))
    return out


def write_gds(lay: dict, path: Path) -> None:
    """Ground on 1/0, conductors on 1/10 in order, as QCap reads them. Holes become keyhole polygons (gdstk boolean)."""
    import gdstk
    lib = gdstk.Library(unit=1e-6, precision=1e-9)
    cell = lib.new_cell("main")

    def add(poly, layer, dt):
        outer = gdstk.Polygon(list(poly.exterior.coords)[:-1])
        inner = [gdstk.Polygon(list(h.coords)[:-1]) for h in poly.interiors]
        shapes = gdstk.boolean(outer, inner, "not", layer=layer, datatype=dt) if inner else [gdstk.Polygon(outer.points, layer=layer, datatype=dt)]
        if len(shapes) != 1 and dt == 10:
            raise RuntimeError(f"conductor became {len(shapes)} GDS polygons")
        for s in shapes:
            cell.add(s)

    for g in getattr(lay["ground"], "geoms", [lay["ground"]]):
        add(g, 1, 0)
    for c in lay["conductors"]:
        add(c, 1, 10)
    path.parent.mkdir(parents=True, exist_ok=True)
    lib.write_gds(str(path))


def to_json(lay: dict) -> dict:
    import shapely
    return dict(ground=shapely.to_wkt(lay["ground"], rounding_precision=6),
                conductors=[shapely.to_wkt(c, rounding_precision=6) for c in lay["conductors"]])
