"""Wang et al. 2015 (arXiv 1509.01854v2, APL 107, 162601): their measured lifetimes against the rule's participations and against their own.   One second.

In: Table S1 of their supplement (read in the arXiv v2 PDF, 18 December 2026): per design the metal-substrate participation of the leads 1 to 10 um and beyond
10 um from the junction, the pads' perimeter and interior, the total without the first 1 um ("total*"), and the measured T1 of each device (17 devices, all near
6 GHz). From wang2015.json: the rule's share in the pads, and for design D in its 1 um leads.

Model: 1/T1 = a p + Gamma0, weighted by the T1 uncertainties, two parameters, the same for every set of participations. Their own fit (main text) uses total*.
"Rule": the rule for the pads (and D's leads beyond 10 um), their table for the leads 1 to 10 um from the junction, which the rule does not cover.
"Direct": our own direct integral of the pads' charge instead of the rule.

This checks the relative participations across designs and sizes, over a factor of about 20; the slope absorbs the overall scale, so it says nothing about r0.

Out: wang2015_t1.json.  Run: python -m capsurf.examples.wang2015_t1
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
# Table S1, in 1e-4: leads 1-10 um, leads > 10 um, pads perimeter, pads interior, p_MS total*; T1 in us with one standard deviation
TABLE = {"A": (0.16, 0.01, 0.51, 0.32, 0.99, [(75, 6), (66, 7), (95, 8)]), "B": (0.20, 0.19, 0.88, 0.37, 1.64, [(34, 4), (45, 5), (43, 3)]),
         "C30": (0.17, 0.09, 2.33, 0.82, 3.41, [(31, 3)]), "C20": (0.18, 0.09, 2.83, 0.95, 4.05, [(25, 2.5), (26, 2.5)]),
         "C15": (0.17, 0.09, 3.37, 1.05, 4.59, [(25, 2), (16, 2), (18, 2)]), "C10": (0.17, 0.09, 4.23, 1.19, 5.69, [(19, 1.5)]),
         "C6": (0.17, 0.09, 6.05, 1.35, 7.67, [(11, 1)]), "C3": (0.17, 0.09, 11.1, 1.17, 12.4, [(7.5, 0.6)]), "C1.5": (0.17, 0.09, 19.7, 1.42, 21.4, [(5, 1)]),
         "D": (0.19, 1.27, 0.58, 0.36, 2.40, [(39, 4)])}
OMEGA = 2 * np.pi * 6e9


def main():
    own = json.loads((HERE / "wang2015.json").read_text())
    sets, rate, sd = {"published": [], "rule": [], "direct": []}, [], []
    for name, (mid, far, per, inner, total, t1) in TABLE.items():
        far_rule = own["D leads"]["rule"] * 1e4 if name == "D" else far
        for t, s in t1:
            sets["published"].append(total)
            sets["rule"].append(mid + far_rule + own[name]["rule"] * 1e4)
            sets["direct"].append(mid + far_rule + own[name]["direct"] * 1e4)
            rate.append(1 / t), sd.append(s / t ** 2)
    rate, sd, out = np.array(rate), np.array(sd), {"devices": len(rate)}
    for key, p in sets.items():
        A = np.column_stack([p, np.ones(len(p))])
        c = np.linalg.lstsq(A / sd[:, None], rate / sd, rcond=None)[0]
        r = rate - A @ c
        out[key] = dict(slope_per_ms_per_1e4=1e3 * c[0], gamma0_per_ms=1e3 * c[1], chi2_per_dof=float(np.sum((r / sd) ** 2) / (len(p) - 2)),
                        rms_relative_residual=float(np.sqrt(np.mean((r / rate) ** 2))), weighted_tan=float(c[0] * 1e6 / OMEGA * 1e4))
    out["rule_over_published"] = {n: (TABLE[n][0] + (own["D leads"]["rule"] * 1e4 if n == "D" else TABLE[n][1]) + own[n]["rule"] * 1e4) / TABLE[n][4] for n in TABLE}
    (HERE / "wang2015_t1.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
