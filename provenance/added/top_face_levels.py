"""More mesh halvings for the moved-wall identity on the top face (validate_A.py test 4): gap 30, width 150, T = 0.2 um, levels 3 (as a check), 4, 5, 6.
    OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 nice -n 8 python -u docs/ideas/edge_rule/added/top_face_levels.py
Same numbers as validate_A.py: d = T * 5e-3, ratio = d ln C / dT over the direct integral on the top.  The dense solve is done in place (same LU with
partial pivoting, no second copy of the matrix).  Level 6 needs about 17 GB, so it waits for the Palace queue to end; it is skipped if level 5 says it
would take over 2 hours.  Writes top_face_levels.json.
"""
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import scipy.linalg

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bem2


def inplace_solve(G, b):
    lu = scipy.linalg.lu_factor(G.T, overwrite_a=True, check_finite=False)          # G.T is a Fortran-ordered view of G
    return scipy.linalg.lu_solve(lu, b, trans=1, check_finite=False)


np.linalg.solve = inplace_solve

es, a, w, T = 11.45, 15.0, 150.0, 0.2
out, last = [], 0.0
for lev in (3, 4, 5, 6):
    if lev == 6:
        if 4.5 * last > 2 * 3600:
            print(f"level 6 skipped: level 5 took {last:.0f} s, so level 6 would take over 2 hours", flush=True)
            break
        while subprocess.run(["pgrep", "-f", "leads_14_queu[e]"], capture_output=True).returncode == 0:
            time.sleep(60)
    t0 = time.time()
    s = bem2.solve(a, w, T, es, lev, block=200)
    top = s["lab"] == "top"
    direct = float((s["free"][top] ** 2 * s["L"][top]).sum() / s["C"])
    d = T * 5e-3
    Cp = bem2.solve(a, w, T + d, es, lev, s["tpl"], s["xfar"], block=200)["C"]
    Cm = bem2.solve(a, w, T - d, es, lev, s["tpl"], s["xfar"], block=200)["C"]
    moved = float((Cp - Cm) / (2 * d) / s["C"])
    last = time.time() - t0
    out.append(dict(level=lev, n=int(s["n"]), C=float(s["C"]), direct=direct, moved_wall=moved, ratio=moved / direct, seconds=round(last, 1)))
    print(f"level {lev} n={s['n']}: C {s['C']:.7f} dlnC/dT {moved:.6f} direct {direct:.6f} ratio {moved / direct:.4f} [{last:.0f} s]", flush=True)
    (HERE / "top_face_levels.json").write_text(json.dumps(out, indent=1))
    del s
print("TOPFACE DONE", flush=True)
