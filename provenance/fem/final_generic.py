"""Fold every remaining generic-cell result into generic_results.json (keys "p4_table", "leads_alone_g1", "coarse_X", "own_solver", "half_step",
"per_group_R", "lead_gain"), after generic_runs.py has written its part.   build/venv/bin/python -B final_generic.py
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, __import__("os").environ.get("EDGERULE_PKG", "."))
from edgerule import participation                          # noqa: E402
from generic_exact import ES, LAYER                         # noqa: E402
from per_group_R import K, R0, REGION, slopes                # noqa: E402

res = json.loads((HERE / "generic_results.json").read_text())
p4 = json.loads((HERE / "p4_generic_results.json").read_text())
bem = json.loads((HERE / "bem_split.json").read_text())
pg = json.loads((HERE / "per_group_R.json").read_text())

# P4 table, six-neighbour cell: part of X, exact share, Palace's share corrected (beta 0.17; leads meshed h/4), per group
ex = bem["g6_100_first0.1_ratio3.2"]
X = {g: float(np.mean(v)) for g, v in slopes(p4["static"]).items()}
groups = ["pads", "leads", "bars", "other", "ground"]
sumX = sum(X[g] for g in groups)
eig = list(p4["eigen"].values())
table = {}
for h in sorted({e["h_um"] for e in eig}):
    runs = [e for e in eig if e["h_um"] == h]
    for g in groups + ["all"]:
        raw = float(np.mean([e["p"][g] for e in runs]))
        corr = {}
        for beta in (0.107, 0.17):
            if g == "all":
                corr[str(beta)] = sum(np.mean([e["p"][k] for e in runs]) + K * X[k] * math.log(beta * (h / 4 if k == "leads" else h) / R0) for k in groups)
            else:
                corr[str(beta)] = raw + K * X[g] * math.log(beta * (h / 4 if g == "leads" else h) / R0)
        table.setdefault(g, {})[str(h)] = dict(raw=raw, n=len(runs), corrected=corr)
fin = str(min({e["h_um"] for e in eig}))
tot = table["all"][fin]["corrected"]["0.17"]
p4_table = {g: dict(part_of_X=X[g] / sumX, exact_share=ex["regions"][REGION[g]]["fraction"], palace_share=table[g][fin]["corrected"]["0.17"] / tot,
                    palace_over_exact=table[g][fin]["corrected"]["0.17"] / ex["regions"][REGION[g]]["share"], R_exact_um=pg["g6_100"]["R_exact_um"][g]) for g in groups}
# sum check in the change of Cq (+1.5 minus -1.5), groups against all
dC = {}
for e in p4["static"].values():
    dC.setdefault(e["group"], {}).setdefault(e["rep"], {})[e["d_um"]] = e["Cq"]
d = {g: [v[1.5] - v[-1.5] for v in reps.values() if 1.5 in v and -1.5 in v] for g, reps in dC.items()}
pairs = [sum(d[g][r] for g in groups) - d["all"][r] for r in range(min(len(d[g]) for g in groups + ["all"]))]
sum_check = dict(groups_minus_all_fF=float(np.mean(pairs)), sem_fF=float(np.std(pairs, ddof=1) / len(pairs) ** 0.5) if len(pairs) > 1 else None,
                 relative=float(np.mean(pairs) / np.mean(d["all"])))
Xall = X["all"]
p4_out = dict(groups=p4_table, sum_check=sum_check, finest_mesh_um=float(fin), R_single_um=0.6 / Xall, X_all=Xall, X_sum_groups=sumX,
              exact_total=ex["total"], rule_single_R=K * Xall * math.log(0.6 / Xall / R0), exact_below_rule=ex["total"] / (K * Xall * math.log(0.6 / Xall / R0)) - 1,
              pads_points_moved=100 * (p4_table["pads"]["exact_share"] - p4_table["pads"]["part_of_X"]),
              largest_palace_exact_difference_outside_leads=max(abs(p4_table[g]["palace_share"] - p4_table[g]["exact_share"]) for g in groups if g != "leads"),
              palace_raw_by_mesh={g: {h: v["raw"] for h, v in table[g].items()} for g in groups + ["all"]})
# Palace's lead gain per e-fold between the two finest meshes, against the exact field's lead strength and against K X_leads
hs = sorted({e["h_um"] for e in eig})
if len(hs) >= 2:
    a, b = hs[0], hs[1]
    gain = (table["leads"][str(a)]["raw"] - table["leads"][str(b)]["raw"]) / math.log(b / a)
    lead_gain = dict(between_um=[a, b], palace_gain_per_efold=gain, exact_strength=ex["regions"]["leads"]["strength"],
                     over_exact=gain / ex["regions"]["leads"]["strength"], over_K_X_leads=gain / (K * X["leads"]),
                     exact_strength_over_K_X_leads=ex["regions"]["leads"]["strength"] / (K * X["leads"]))
else:
    lead_gain = None
# leads moved alone on the one-neighbour (bias) cell
X1 = {g: float(np.mean(v)) for g, v in slopes(p4["static_g1_100"]).items()}
leads_g1 = dict(X_leads=X1.get("leads"), X_all=X1.get("all"), leads_over_all=X1["leads"] / X1["all"], exact_share=bem["g1_100_first0.1_ratio3.2"]["regions"]["leads"]["fraction"])
# coarse meshes
co = json.loads((HERE / "coarse_generic.json").read_text())
coarse = {c: {h: dict(X=v["X"], over_5um=v["X"] / co[c]["5"]["X"], seconds_pair=v["seconds"], elements=v["tets"][0]) for h, v in by.items()} for c, by in co.items()}
# the second solver's own X and the rule on it, one-neighbour cell
own = json.loads((HERE / "bem_own_X.json").read_text())
own_out = {k: dict(X=v["X"], rule=participation(v["X"], LAYER, ES), exact=bem[f"{k}_first0.1_ratio3.2"]["total"],
                   rule_over_exact=participation(v["X"], LAYER, ES) / bem[f"{k}_first0.1_ratio3.2"]["total"] - 1,
                   palace_X=res["per_cell"]["1_100"]["X"]["leads" if k == "g1_100" else "noleads"]) for k, v in own.items()}
# half step
hsf = HERE / "generic_half_step.json"
half = None
if hsf.exists():
    hv = json.loads(hsf.read_text())
    Xh = float(np.mean([v["X"] for v in hv.values()]))
    half = dict(X_075=Xh, X_15=res["bias"]["X_per_um"], ratio=Xh / res["bias"]["X_per_um"])
res.update(p4_table=p4_out, lead_gain=lead_gain, leads_alone_g1=leads_g1, coarse_X=coarse, own_solver=own_out, half_step=half,
           per_group_R=dict(pg, line=("Giving each edge group its own outer length from its width and facing gap does not remove the excess with leads: "
                                      f"{100 * pg['g6_100']['per_group']['over_exact']:+.1f} % (six neighbours) and {100 * pg['g1_100']['per_group']['over_exact']:+.1f} % (one neighbour) "
                                      f"against the exact field, against {100 * pg['g6_100']['single_R']['over_exact']:+.1f} and {100 * pg['g1_100']['single_R']['over_exact']:+.1f} % with one R; "
                                      "the pads come out near their exact outer length, but the leads' share of the loss corresponds to an outer length of about 0.8 um.")))
(HERE / "generic_results.json").write_text(json.dumps(res, indent=1))
print(json.dumps({k: res[k] for k in ("lead_gain", "leads_alone_g1", "own_solver", "half_step")}, indent=1, default=float)[:3000])
print("p4 table:", {g: {k: round(v, 3) for k, v in t.items()} for g, t in p4_out["groups"].items()})
print("sum check", sum_check, "exact below rule", round(p4_out["exact_below_rule"], 4), "pads points", round(p4_out["pads_points_moved"], 1))
print("coarse", {c: {h: round(v["over_5um"], 3) for h, v in by.items()} for c, by in coarse.items()})
