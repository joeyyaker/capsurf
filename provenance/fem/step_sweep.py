"""X against the step b on the one-neighbour generic cell g1_100, leads on, the junction gap held (a reader's question, for the appendix "choosing b and the mesh").

Central X = ln(C(+b) / C(-b)) / 2b at b = 0.25 (two meshes), 0.5, 0.75 (the half step), 1.0, 1.5 (the paper's X), 1.75 um; the 4 um lead tips vanish at -2 um, so
at b = 2 and 3 um only the one-sided X = ln(C(+b) / C(0)) / b, with C(0) on two meshes (and the one-sided X at the smaller b from their +b solves).
Static solves as X everywhere: 5 um edges, reach 0.8 mm, Cq across the junction plus 2 fF.

    OMP_NUM_THREADS=5 build/venv/bin/python -B step_sweep.py solve <b_um> ... | zero | table
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
import generic_cell_builder as N                             # noqa: E402

NAMES = ["pad1", "pad2", "res", "line", "drive", "bus1"]


def cq(d_um: float, rep: int) -> float:
    tag = f"Xfixtips_rep{rep}_grow{d_um:+.1f}" if abs(abs(d_um) - 1.5) < 1e-9 else f"Xfixtips_rep{rep}_grow{d_um:+.2f}"
    run = N.solve("static", 1, 100, N.GEN["pad_l"], 0.005, 0.80, cores=5, grow=d_um * 1e-3, leads=True, max_gb=12.0, fix_tips=True, tag=tag)
    (run / "names.json").write_text(json.dumps(NAMES))
    return N.qubit(*N.matrix(run))["Cq"] + 2.0


if __name__ == "__main__":
    what = sys.argv[1]
    if what == "solve":
        for b in map(float, sys.argv[2:]):
            for rep in range(2 if b == 0.25 else 1):
                C = [cq(-b, rep) if b < 2 else None, cq(b, rep)]
                print(f"b {b} um, mesh {rep}: Cq {C}", flush=True)
    elif what == "zero":
        for rep in range(2):
            print(f"C(0), mesh {rep}: {cq(0.0, rep):.4f} fF", flush=True)
    else:
        C0 = [cq(0.0, r) for r in range(2)]
        c0 = float(np.mean(C0))
        out = dict(how=__doc__.split("\n\n")[1], C0=C0, central={}, one_sided={})
        for b in (0.25, 0.5, 0.75, 1.0, 1.5, 1.75):
            reps = range(2) if b in (0.25, 0.75, 1.5) else range(1)
            pairs = [dict(Cq=[cq(-b, r), cq(b, r)]) for r in reps]
            for p in pairs:
                p["X"] = math.log(p["Cq"][1] / p["Cq"][0]) / (2 * b)
            out["central"][str(b)] = dict(pairs=pairs, X=float(np.mean([p["X"] for p in pairs])))
        for b in (0.25, 0.5, 0.75, 1.0, 1.5, 1.75, 2.0, 3.0):
            reps = range(2) if b in (0.25, 0.75, 1.5) else range(1)
            Xs = [math.log(cq(b, r) / c0) / b for r in reps]
            out["one_sided"][str(b)] = dict(X=float(np.mean(Xs)), each=Xs)
        (HERE / "step_sweep.json").write_text(json.dumps(out, indent=1))
        for b, v in out["central"].items():
            each = ", ".join(f"{100 * p['X']:.3f}" for p in v["pairs"])
            print(f"b {b:5s} um: central X {100 * v['X']:.3f} % per um ({each})")
        for b, v in out["one_sided"].items():
            print(f"b {b:5s} um: one-sided X {100 * v['X']:.3f} % per um")
