"""QCap, QCap-Fast and QCap's own physics prior on every layout at -b, 0, +b.

    SQUADDS_CAPML_THREADS=3 nice -n 8 .venv-qcap/bin/python -I run_qcap.py

SQuADDS 0.5.5 (github.com/LFL-Lab/SQuADDS, commit 1c56882), models SQuADDS/QCap at the revision its manifest pins, run on this
Mac. The extrapolated prior ("optimized_physics_prior", two coarse thin-film method-of-moments solves) is the input that
QCap's networks correct; it is recorded to see which part carries X. Writes qcap.json: matrices in fF, ground first, and
wall-clock seconds per layout after one warm-up call.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as CM                                         # noqa: E402

THREADS = 3


def main() -> None:
    from squadds.ml.capacitance import CapacitancePredictor, load_model, optimized_physics_prior
    meta = CM.load("layouts.json")
    out = CM.load("qcap.json")
    models = {"QCap": CapacitancePredictor(load_model("QCap"), threads=THREADS),
              "QCap-Fast": CapacitancePredictor(load_model("QCap-Fast"), threads=THREADS)}
    warm = CM.GDS / "source" / "xmon_1.gds"                # compiles the kernels once, outside the timing
    for p in models.values():
        p.predict(str(warm))
    optimized_physics_prior(str(warm), threads=THREADS)
    for name in meta:
        for v in ("m", "0", "p"):
            key = f"{name}_{v}"
            if key in out:
                continue
            gds = str(CM.GDS / f"{key}.gds")
            rec = {}
            for label, pred in models.items():
                t = time.time()
                r = pred.predict(gds)
                rec[label] = dict(names=list(r.names), C_fF=r.matrix_fF.tolist(), seconds=round(time.time() - t, 3),
                                  timing=r.timing_s, cached=bool(r.cached), warnings=list(r.warnings), checks_passed=bool(r.checks.get("passed")))
            t = time.time()
            pr = optimized_physics_prior(gds, threads=THREADS)
            rec["prior"] = dict(names=list(pr.names), C_fF=pr.C_fF.tolist(), seconds=round(time.time() - t, 3))
            out[key] = rec
            CM.save("qcap.json", out)
            print(key, {k: v["seconds"] for k, v in rec.items()}, flush=True)


if __name__ == "__main__":
    main()
