"""A design family at fixed capacitance (editor's request): generic one-neighbour cells with gaps 20 to 200 um, the pad length set so that Cq (with the
2 fF junction) stays at the 1_100 cell's 58.47 fF; leads, junction gap held. Per gap: X, Cq pair, the rule's p_MS, and 5 GHz x X/2 x 0.1 um.

    build/venv/bin/python -B gap_family.py <gap> [<gap> ...]      # solves, writes gap_family_<gap>.json
    build/venv/bin/python -B gap_family.py table                    # gap_family.json
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
TARGET = 58.32                                              # fF: 1_100 with leads and the gap held, sqrt(C- C+) of its two pairs (generic_fixed_tips_g1.json), junction included


def pair(gap, L, rep, tag):
    import generic_cell_builder as N
    from generic_cell_builder import matrix, qubit
    C = []
    for d in (-0.0015, 0.0015):
        run = N.solve("static", 1, gap, L, 0.005, 0.80, cores=3, grow=d, leads=True, design="generic", max_gb=12.0, fix_tips=True, tag=f"{tag}_rep{rep}_grow{d * 1e3:+.1f}")
        (run / "names.json").write_text(json.dumps([m for m in N.ORDER if m in N.cell_generic(1, gap * 1e-3, False, L)["metal"]]))
        C.append(qubit(*matrix(run))["Cq"] + 2.0)
    return dict(Cq=C, X=math.log(C[1] / C[0]) / 3.0, mid=math.sqrt(C[0] * C[1]))


def solve(gap):
    L = 0.400 * (1 + 0.25 * math.log(gap / 100.0))           # first guess: a wider gap needs longer pads
    steps = []
    for it in range(2):                                      # two adjustments, Cq taken as linear in L through the origin offset of the pocket
        r = pair(gap, L, 0, f"fam_L{L * 1e3:.1f}")
        steps.append(dict(L=L, **r))
        print(f"gap {gap} um, L {L * 1e3:.1f} um: Cq {r['mid']:.2f} fF (target {TARGET})", flush=True)
        if abs(r["mid"] / TARGET - 1) < 0.004:
            break
        if len(steps) == 1:
            L = L * (1 + 1.6 * (TARGET / r["mid"] - 1))
        else:
            a, b = steps[-2], steps[-1]
            L = b["L"] + (TARGET - b["mid"]) * (b["L"] - a["L"]) / (b["mid"] - a["mid"])
    if abs(steps[-1]["mid"] / TARGET - 1) < 0.004:          # close enough: the last step is the first mesh pair
        L = steps[-1]["L"]
        final = [{k: v for k, v in steps[-1].items() if k != "L"}, pair(gap, L, 1, f"fam_L{L * 1e3:.1f}")]
    else:
        final = [pair(gap, L, k, f"fam_L{L * 1e3:.1f}") for k in range(2)]
    out = dict(gap_um=gap, L_um=L * 1e3, steps=steps, pairs=final, X=float(np.mean([p["X"] for p in final])), Cq_mid=float(np.mean([p["mid"] for p in final])))
    (HERE / f"gap_family_{gap}.json").write_text(json.dumps(out, indent=1))
    print(f"gap {gap} um: L {L * 1e3:.1f} um, Cq {out['Cq_mid']:.2f} fF, X {100 * out['X']:.3f} % per um", flush=True)


def exact(gap):
    """The boundary-element total for the family member at this gap (first 0.1 um, ratio 3.2), as bem_split does for the generic cells."""
    import bem_split as B
    L = json.loads((HERE / f"gap_family_{gap}.json").read_text())["L_um"] * 1e-3
    res = B.split(*B.grid(B.layout_generic(1, float(gap), True, 0.0, L), 0.1, 3.2))
    res.update(gap_um=gap, L_um=L * 1e3, first=0.1, ratio=3.2)
    (HERE / f"gap_family_{gap}_bem.json").write_text(json.dumps(res, indent=1))
    print(f"gap {gap} um: exact total {res['total']:.4e}", flush=True)


def table():
    sys.path.insert(0, __import__("os").environ.get("EDGERULE_PKG", "."))
    from edgerule import participation
    from generic_exact import ES, LAYER
    f = json.loads((HERE / "generic_fixed_tips_g1.json").read_text())                   # the 1_100 cell itself: L = 400 um
    members = {100: dict(gap_um=100, L_um=400.0, pairs=[dict(Cq=v["Cq"], X=v["X"], mid=math.sqrt(v["Cq"][0] * v["Cq"][1])) for v in f.values()])}
    members[100].update(X=float(np.mean([p["X"] for p in members[100]["pairs"]])), Cq_mid=float(np.mean([p["mid"] for p in members[100]["pairs"]])))
    for g in (20, 40, 60, 150, 200):
        p = HERE / f"gap_family_{g}.json"
        if p.exists():
            members[g] = json.loads(p.read_text())
    out = dict(target_Cq_fF=TARGET, how=("one-neighbour generic cell (CELLS.md), pads 150 um wide, pad length set so Cq (2 fF junction included) stays at the 1_100 "
                                         "cell's; Palace statics at 5 um edges, +-1.5 um with the junction gap held, two mesh pairs; frequency shift for 0.1 um of "
                                         "over-etch at 5 GHz: 5 GHz x X / 2 x 0.1 um (f ~ Cq^-1/2)"), members={})
    for g in sorted(members):
        m = members[g]
        rule = participation(m["X"], LAYER, ES)
        o = dict(gap_um=g, L_um=m["L_um"], Cq_pairs=[p["Cq"] for p in m["pairs"]], X_pairs=[p["X"] for p in m["pairs"]], X=m["X"], Cq_mid=m["Cq_mid"],
                 p_MS_rule=rule, MHz_per_0p1um_overetch=5000.0 * m["X"] / 2 * 0.1)
        e = HERE / f"gap_family_{g}_bem.json"
        if g == 100:
            e = None
            bem = json.loads((HERE / "bem_split.json").read_text()).get("g1_100_first0.1_ratio3.2")
            if bem:
                o.update(exact=bem["total"], rule_over_exact=rule / bem["total"] - 1)
        elif e.exists():
            bem = json.loads(e.read_text())
            o.update(exact=bem["total"], rule_over_exact=rule / bem["total"] - 1)
        out["members"][str(g)] = o
        print(f"gap {g:3d} um: L {m['L_um']:6.1f} um, Cq {m['Cq_mid']:.2f} fF, X {100 * m['X']:.3f} % per um, p_MS {rule:.3e}, "
              f"{o['MHz_per_0p1um_overetch']:.2f} MHz per 0.1 um" + (f", rule over exact {100 * o['rule_over_exact']:+.1f} %" if "exact" in o else ""))
    (HERE / "gap_family.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    if "table" in sys.argv:
        table()
    elif "bem" in sys.argv:
        for g in sys.argv[2:]:
            exact(int(g))
    else:
        for g in sys.argv[1:]:
            solve(int(g))
