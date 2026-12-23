"""Wall-clock time per layout of one model, in a fresh process so that nothing is cached from another model.

    SQUADDS_CAPML_THREADS=3 nice -n 8 .venv-qcap/bin/python -I time_qcap.py QCap-Fast      # or QCap, prior

One warm-up call on a drawing that is not in the set (it compiles the kernels), then every layout at -b, 0, +b once.
Adds {"model": seconds per layout} to timing.json.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as CM                                         # noqa: E402


def main(model: str) -> None:
    from squadds.ml.capacitance import CapacitancePredictor, load_model, optimized_physics_prior
    if model == "prior":
        run = lambda g: optimized_physics_prior(g, threads=3)                       # noqa: E731
    else:
        p = CapacitancePredictor(load_model(model), threads=3)
        run = lambda g: p.predict(g)                                                 # noqa: E731
    run(str(CM.GDS / "source" / "pocket_1.gds"))            # the uncut drawing: a different layout from every one timed
    out = CM.load("timing.json")
    out[model] = {}
    for name in CM.load("layouts.json"):
        for v in ("m", "0", "p"):
            t = time.time()
            run(str(CM.GDS / f"{name}_{v}.gds"))
            out[model][f"{name}_{v}"] = round(time.time() - t, 3)
        print(model, name, [out[model][f"{name}_{v}"] for v in "m0p"], flush=True)
    CM.save("timing.json", out)


if __name__ == "__main__":
    main(sys.argv[1])
