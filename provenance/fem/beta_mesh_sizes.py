"""Element size beside each edge in the meshes of beta_check.py (editor's request): are elements beside an open gap larger than h?

    build/venv/bin/python -B beta_mesh_sizes.py

The line meshes are built again exactly as beta_check.py built them (cpw_check.mesh3d; Gmsh does not give the same mesh twice, so these are new draws
of the same settings) and kept in build/beta_meshes/. On the metal plane z = 0, the triangles that touch the trace's edge y = W/2 are measured: their reach
away from the edge (largest |y - W/2| of their corners), on the metal side and on the gap side; median and mean over the middle 4 mm of the line.
The gap's faces at z = 0 are in no physical group, so Gmsh does not write them: both sides are measured on the tetrahedra that touch the edge instead,
each counted on the side its far corners lie (silicon and vacuum alike).
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
import cpw_check as CP                                       # noqa: E402

HERE = Path(__file__).resolve().parent
out = {}
for (w, s), meshes in (((30.0, 18.0), ((0.016, 0.80), (0.008, 0.50), (0.004, 0.35))), ((30.0, 90.0), ((0.016, 0.80), (0.008, 0.50), (0.004, 0.35)))):
    for e, r in meshes:
        import gmsh
        CP.W, CP.S = w * 1e-3, s * 1e-3
        f = HERE / "build" / "beta_meshes" / f"w{w:g}_s{s:g}_e{e * 1e3:g}.msh"
        if not f.exists():
            CP.mesh3d(e, r, f)
        gmsh.initialize(); gmsh.option.setNumber("General.Verbosity", 1); gmsh.open(str(f))
        tags, xyz, _ = gmsh.model.mesh.getNodes()
        P = dict(zip(tags, xyz.reshape(-1, 3)))
        edge = CP.W / 2
        reach = {"metal": [], "gap": []}
        for dim, ent in gmsh.model.getEntities(3):
            for etype, _, nodes in zip(*gmsh.model.mesh.getElements(dim, ent)):
                if etype != 4:
                    continue
                q = np.array([P[t] for t in nodes]).reshape(-1, 4, 3)
                on = (np.abs(q[:, :, 1] - edge) < 1e-7) & (np.abs(q[:, :, 2]) < 1e-7)      # corners on the edge line (y = W/2, z = 0)
                keep = (on.sum(1) >= 2) & (q[:, :, 0].mean(1) > 1.0) & (q[:, :, 0].mean(1) < 5.0)
                for t in q[keep]:
                    dy = t[:, 1] - edge
                    far = dy[np.abs(dy) > 1e-7]
                    if far.size and (np.all(far < 0) or np.all(far > 0)):
                        reach["metal" if far[0] < 0 else "gap"].append(np.max(np.abs(far)) * 1e3)
        gmsh.finalize()
        row = {k: dict(median=float(np.median(v)), mean=float(np.mean(v)), n=len(v)) for k, v in reach.items() if v}
        out[f"{w:g}/{s:g} h {e * 1e3:g}"] = row
        print(f"{w:g}/{s:g} um, h {e * 1e3:g} um: beside the edge, metal side median {row['metal']['median']:.2f} um, gap side median {row['gap']['median']:.2f} um "
              f"(over h: {row['metal']['median'] / (e * 1e3):.2f}, {row['gap']['median'] / (e * 1e3):.2f})", flush=True)
        (HERE / "beta_mesh_sizes.json").write_text(json.dumps(out, indent=1))
