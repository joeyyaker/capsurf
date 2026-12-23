"""PREDICTIONS 19: the edge rule with each edge group's own outer length R_k (fixed before computing), on the generic cells g1_100 and g6_100 with leads.

    build/venv/bin/python -B per_group_R.py

X_k: metal of one group moved by -1.5 / +1.5 um (p4_generic.py: g6_100 series S, S2; g1_100 series L1, L1all, G1), junction 2 fF in C.
p = sum_k K X_k ln(R_k / r0); against the exact field's total and its region split (bem_split.json), and against the single-R rule K X ln(0.6 / (X r0)).
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
K, R0, J = 3e-3 * 11.45 ** 2 / (math.pi * 10 * 12.45), 12.8e-3, 2.0
R = {"g6_100": dict(pads=50.0, leads=4.9, bars=14.0, other=14.0, ground=70.0),            # um, PREDICTIONS 19
     "g1_100": dict(pads=72.0, leads=4.9, bars=14.0, other=14.0, ground=70.0)}
REGION = dict(pads="pads", leads="leads", bars="bars", other="readout and drive", ground="ground")


def slopes(entries: dict) -> dict:
    """{group: [X per pair]}: X = ln((C+ + J) / (C- + J)) / 3 um."""
    pairs = {}
    for e in entries.values():
        pairs.setdefault((e["group"], e["rep"]), {})[e["d_um"]] = e["Cq"]
    out = {}
    for (g, rep), c in pairs.items():
        if -1.5 in c and 1.5 in c:
            out.setdefault(g, []).append(math.log((c[1.5] + J) / (c[-1.5] + J)) / 3.0)
    return out


res = json.loads((HERE / "p4_generic_results.json").read_text())
bem = json.loads((HERE / "bem_split.json").read_text())
out = {}
for cell, section in (("g6_100", "static"), ("g1_100", "static_g1_100")):
    X = {g: (float(np.mean(v)), float(np.std(v, ddof=1) / len(v) ** 0.5) if len(v) > 1 else None, len(v)) for g, v in slopes(res[section]).items()}
    ex = bem[f"{cell}_first0.1_ratio3.2"]
    groups = [g for g in R[cell] if g in X]
    p = {g: K * X[g][0] * math.log(R[cell][g] / R0) for g in groups}
    total = sum(p.values())
    Xall = X["all"][0]
    single = K * Xall * math.log(0.6 / Xall / R0)
    sum_X = sum(X[g][0] for g in groups)
    out[cell] = dict(R_um=R[cell], X_k={g: X[g] for g in X}, sum_of_groups_over_all=sum_X / Xall,
                     per_group=dict(total=total, over_exact=total / ex["total"] - 1, shares={g: p[g] / total for g in groups}),
                     single_R=dict(R_um=0.6 / Xall, total=single, over_exact=single / ex["total"] - 1),
                     exact=dict(total=ex["total"], shares={g: ex["regions"][REGION[g]]["fraction"] for g in groups}),
                     X_share={g: X[g][0] / sum_X for g in groups},
                     R_exact_um={g: R0 * math.exp(ex["regions"][REGION[g]]["share"] / (K * X[g][0])) for g in groups})
    o = out[cell]
    print(f"{cell}: per-group R {o['per_group']['total'] * 1e4:.4f}e-4 ({100 * o['per_group']['over_exact']:+.1f} % against exact {o['exact']['total'] * 1e4:.4f}); "
          f"single R = {0.6 / Xall:.1f} um {o['single_R']['total'] * 1e4:.4f} ({100 * o['single_R']['over_exact']:+.1f} %); groups' X sum / all {o['sum_of_groups_over_all']:.4f}")
    for g in groups:
        print(f"   {g:7s} X_k {1e3 * X[g][0]:6.3f}e-3 (n {X[g][2]}), part of X {100 * o['X_share'][g]:5.1f} %, R_k {R[cell][g]:5.1f} um (exact field's own {o['R_exact_um'][g]:6.1f} um): "
              f"share per-group {100 * o['per_group']['shares'][g]:5.1f} %, exact {100 * o['exact']['shares'][g]:5.1f} %")
(HERE / "per_group_R.json").write_text(json.dumps(out, indent=1))
