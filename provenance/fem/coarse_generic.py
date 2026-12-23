"""X against the element size on two generic cells (CELLS.md): X from static solves with 5, 10, 20, 40 um at the edges, metal moved by -1.5 / +1.5 um.

    build/venv/bin/python -B coarse_generic.py

The 5 um pairs are the figure's own (generic_runs.py, X_rep0); the others are new. The generic lines run in 12 um slots, the bars 30 um from the pads.
"""
import json
import math
import sys
from pathlib import Path

sys.dont_write_bytecode = True
import generic_cell_builder as N                                  # noqa: E402
from generic_cell_builder import matrix, qubit                   # noqa: E402

HERE = Path(__file__).resolve().parent
out = {}
for n in (1, 6):
    names = [m for m in N.ORDER if m in N.cell_generic(n, 0.1, False)["metal"]]
    for e in (0.005, 0.010, 0.020, 0.040):
        C, sec, tets = [], 0.0, []
        for d in (-0.0015, 0.0015):
            tag = f"X_rep0_grow{d * 1e3:+.1f}" if e == 0.005 else f"coarse_grow{d * 1e3:+.1f}"
            run = N.solve("static", n, 100, N.GEN["pad_l"], e, 0.80, cores=3, grow=d, leads=True, design="generic", max_gb=12.0, tag=tag)
            (run / "names.json").write_text(json.dumps(names))
            C.append(qubit(*matrix(run))["Cq"] + 2.0)
            st = json.loads((run / "stats.json").read_text())
            sec += st["seconds"]; tets.append(st["tets"])
        X = math.log(C[1] / C[0]) / 3.0
        out.setdefault(f"g{n}_100", {})[f"{e * 1e3:.0f}"] = dict(X=X, Cq=C, seconds=sec, tets=tets)
        print(f"g{n}_100 {e * 1e3:3.0f} um: X {100 * X:.3f} % per um, {sec:.0f} s for the pair, {tets[0]} elements", flush=True)
        (HERE / "coarse_generic.json").write_text(json.dumps(out, indent=1))
