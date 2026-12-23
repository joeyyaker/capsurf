"""How the constants c depend on the corner convention (the last `skip` around each corner is left out) and on the dielectric constant of the substrate.
    VECLIB_MAXIMUM_THREADS=6 nice -n 8 python -u docs/ideas/edge_rule/added/skip_A.py        (about 2 minutes)
Layer 3 nm, eps 10 throughout; only the radius that is left out changes.  Writes skip_A.json.
"""
import json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[3]))
import run_A, bem2
out = []
for T in (0.1, 0.2):
    for sk_nm in (0.75, 1.5, 3.0, 6.0, 12.0):
        r = run_A.case(30, 150, T, 2, skip=sk_nm * 1e-3)
        out.append(dict(T=T, skip_nm=sk_nm, **{k: r[k] for k in ("X", "direct", "c_default", "c_capped")}))
        c = r["c_default"]
        print(f"T {T} skip {sk_nm:5.2f} nm: c MS {c['MS']:.3f} MA {c['MA']:.3f} SA {c['SA']:.3f}", flush=True)
(HERE / "skip_A.json").write_text(json.dumps(out, indent=1))
