"""Calculation A: direct surface-loss shares of thick film on silicon from two-media boundary elements, against the rule.
    VECLIB_MAXIMUM_THREADS=6 nice -n 8 python -u docs/ideas/edge_rule/added/run_A.py [level ...]      (level 2: about 3 minutes, level 3: about 20)
Writes results_A_level<L>.json.  Gaps 10, 30, 90 um (distance between the two strips), widths 60, 150, 400 um, film 0.1 and 0.2 um, eps_s 11.45,
layers 3 nm with eps 10, the last 3 nm at every corner left out.  Predictions: PREDICTIONS.md part A.
"""
import json, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[3]))
import bem2
from edgerule import Layer, participation, process_constant, FILM
from edgerule.rule import reach

ES, T_LAYER, EPS_L = 11.45, 3e-3, 10.0
GAPS, WIDTHS, FILMS = (10, 30, 90), (60, 150, 400), (0.1, 0.2)


def case(gap, width, T, level, d=0.02, skip=3e-3):
    s0, X = bem2.lnC_slope(gap / 2, width, T, ES, level, d=d, skip=skip)
    sh = bem2.shares(s0, T_LAYER, EPS_L, skip)
    row = dict(gap=gap, width=width, T=T, level=level, n=int(s0["n"]), C=s0["C"], X=float(X), direct={k: float(v) for k, v in sh.items()})
    row["R_default"], row["R_capped"] = float(reach(X)), float(reach(X, gap, width))
    for tag, kw in (("default", {}), ("capped", dict(gap=gap, width=width))):
        row["rule_" + tag] = {k: float(participation(X, Layer(k, T_LAYER, EPS_L, FILM[k]), ES, **kw)) for k in ("MS", "MA", "SA")}
        row["c_" + tag] = {k: float(process_constant(sh[k], X, Layer(k, T_LAYER, EPS_L), ES, **kw)) for k in ("MS", "MA", "SA")}
    row["c_default"]["SA_tangential"] = float(process_constant(sh["SA_t"], X, Layer("SA", T_LAYER, EPS_L), ES))
    return row


if __name__ == "__main__":
    levels = [int(a) for a in sys.argv[1:]] or [2]
    for level in levels:
        f = HERE / f"results_A_level{level}.json"
        rows = json.loads(f.read_text()) if f.exists() else []
        done = {(r["gap"], r["width"], r["T"]) for r in rows}
        for T in FILMS:
            for g in GAPS:
                for w in WIDTHS:
                    if (g, w, T) in done:
                        continue
                    t0 = time.time()
                    r = case(g, w, T, level)
                    rows.append(r)
                    c = r["c_default"]
                    print(f"L{level} gap {g:3d} width {w:3d} T {T}: n={r['n']} X={r['X']:.5f}  shares MS {r['direct']['MS']:.4e} MA {r['direct']['MA']:.3e} SA {r['direct']['SA']:.4e}   c: MS {c['MS']:.3f} MA {c['MA']:.3f} SA {c['SA']:.3f}  [{time.time() - t0:.0f}s]", flush=True)
                    f.write_text(json.dumps(rows, indent=1))
