"""Field data for the paper's picture of solved cells (FIELDS.md). Not used for any number.

    build/venv/bin/python -B fields_generic.py palace     # eigenmode fields of g1_100 and g6_100 (graded leads, 4 um), statics of g1_100 at 0 and +1.5 um
    build/venv/bin/python -B fields_generic.py charge     # boundary-element surface charge of g1_100 with leads
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent

if "palace" in sys.argv:
    import generic_cell_builder as N
    for n in (1, 6):
        run = N.solve("eigen", n, 100, N.GEN["pad_l"], 0.004, 0.35, cores=3, lead_edge=0.001, lead_reach=0.35, junction=0.001, max_gb=14.0,
                      design="generic", save_fields=True, tag="graded_fields")
        print("eigen fields:", run, flush=True)
    for d in (0.0, 0.0015):
        run = N.solve("static", 1, 100, N.GEN["pad_l"], 0.005, 0.80, cores=3, grow=d, leads=True, design="generic", max_gb=14.0, save_fields=True,
                      tag=f"fields_grow{d * 1e3:+.1f}")
        (run / "names.json").write_text(json.dumps([m for m in N.ORDER if m in N.cell_generic(1, 0.1, False)["metal"]]))
        print("static fields:", run, flush=True)

if "charge" in sys.argv:
    import bem_split as B
    X, Y, own, region = B.grid(B.layout("g1_100"), 0.1, 3.2)
    Cq, c, o, s = B.own.solve(X, Y, own)
    i, j = np.nonzero(own >= 0)
    np.savez_compressed(HERE / "fields" / "bem_charge_g1_100.npz", x0=c[:, 0], x1=c[:, 1], y0=c[:, 2], y1=c[:, 3], owner=o, region=region[i, j].astype(str),
                        density=s, Cq_fF=Cq)
    print(f"charge: {len(s)} cells, Cq {Cq:.2f} fF", flush=True)
