"""Why does beta = 0.107 suit the straight line but about 0.17 the 3D cells?  Test: is beta a property of how wide the features are?

    build/venv/bin/python -B beta_check.py

Straight lines in the 3D set-up of cpw_check.py (same mesher, same Palace eigenmode, 16 / 8 / 4 um at the edges), trace and gap widths varied:
30/18 (the line of the paper, control), 140/90 (pad-like), 30/90 and 140/18 (which of the two matters). Exact: the 2D field (cover_2d.solve, no
cover), and its exact slope X. Out: beta_eff per mesh, the cut-off for which the corrected share p_h + K X ln(beta h / r0) equals the exact value.
"""
import json
import math
import shutil
import sys
from pathlib import Path

sys.dont_write_bytecode = True
import cover_2d as C2                                        # noqa: E402
import cpw_check as CP                                       # noqa: E402

HERE = Path(__file__).resolve().parent
LINES = ((30.0, 18.0), (140.0, 90.0), (30.0, 90.0), (140.0, 18.0))
MESHES = ((0.016, 0.80), (0.008, 0.50), (0.004, 0.35))
K = 3e-3 * 11.45 ** 2 / (math.pi * 10 * 12.45)


def solve3d(w, s, edge, reach):
    import run as R
    from compare import table
    CP.W, CP.S = w * 1e-3, s * 1e-3
    name = f"beta_check_w{w:g}_s{s:g}_e{edge * 1e3:04.1f}_r{reach * 1e3:.0f}"
    run = HERE / "runs" / name
    if not (run / "stats.json").exists():
        run.mkdir(parents=True, exist_ok=True)
        mesh = HERE / "build" / "tagged" / f"{name}.msh"
        tets = CP.mesh3d(edge, reach, mesh)
        cfg = json.loads((HERE / "runs" / "cpw_check_e04.0_r350" / "config.json").read_text())
        cfg["Problem"]["Output"], cfg["Model"]["Mesh"] = str(run / "postpro"), str(mesh)
        shutil.rmtree(run / "postpro", ignore_errors=True)
        (run / "config.json").write_text(json.dumps(cfg, indent=1))
        st = R.solve(run / "config.json", run, run / "palace.log", 4, 22)
        st.update(name=name, tets=tets)
        (run / "stats.json").write_text(json.dumps(st))
        mesh.unlink()
    return table(run / "postpro" / "surface-Q.csv")[0]["p_surf[1]"], json.loads((run / "stats.json").read_text())


if __name__ == "__main__" and "gentle" in sys.argv:          # the mechanism: the same lines with the size field growing three times more slowly
    out = json.loads((HERE / "beta_check.json").read_text())
    for (w, s), meshes in (((30.0, 90.0), ((0.016, 2.40), (0.008, 1.50))), ((30.0, 18.0), ((0.008, 1.50),))):
        ex, X = out[f"{w:g}/{s:g}"]["exact"], out[f"{w:g}/{s:g}"]["X"]
        for e, r in meshes:
            p, st = solve3d(w, s, e, r)
            h = e * 1e3
            beta = C2.R0 / h * math.exp((ex - p) / (K * X))
            out[f"{w:g}/{s:g}"].setdefault("gentle", []).append(dict(h=h, reach=r, raw=p, beta_eff=beta, tets=st["tets"]))
            print(f"{w:4.0f}/{s:3.0f} um, {h:4.0f} um mesh, reach {r} mm: raw {p * 1e4:.4f}e-4; beta_eff {beta:.3f} ({st['tets']} elements)", flush=True)
            (HERE / "beta_check.json").write_text(json.dumps(out, indent=1))
elif __name__ == "__main__":
    out = {}
    for w, s in LINES:
        ex = C2.solve(w, s, 1000.0)["MS"]
        d = 0.05
        X = (math.log(C2.solve(w, s, 1000.0, d, False)["C"]) - math.log(C2.solve(w, s, 1000.0, -d, False)["C"])) / (2 * d)
        rows = []
        for e, r in MESHES:
            p, st = solve3d(w, s, e, r)
            h = e * 1e3
            beta = C2.R0 / h * math.exp((ex - p) / (K * X))
            rows.append(dict(h=h, raw=p, beta_eff=beta, corrected_0107=(p + K * X * math.log(0.107 * h / C2.R0)) / ex, corrected_017=(p + K * X * math.log(0.17 * h / C2.R0)) / ex, tets=st["tets"]))
            print(f"{w:4.0f}/{s:3.0f} um, {h:4.0f} um mesh: raw {p * 1e4:.4f}e-4 against exact {ex * 1e4:.4f}e-4; beta_eff {beta:.3f}; corrected with 0.107 {rows[-1]['corrected_0107']:.3f}, "
                  f"with 0.17 {rows[-1]['corrected_017']:.3f} ({st['tets']} elements)", flush=True)
        out[f"{w:g}/{s:g}"] = dict(exact=ex, X=X, meshes=rows)
        (HERE / "beta_check.json").write_text(json.dumps(out, indent=1))
