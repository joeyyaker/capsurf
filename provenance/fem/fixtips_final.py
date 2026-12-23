import json, math, sys
sys.path.insert(0, "open_solver")
sys.path.insert(0, __import__("os").environ.get("EDGERULE_PKG", "."))
sys.dont_write_bytecode = True
from pathlib import Path
import numpy as np
from edgerule import participation
from generic_exact import ES, LAYER
H = Path(__file__).resolve().parent
K, R0, J = 3e-3 * 11.45 ** 2 / (math.pi * 10 * 12.45), 12.8e-3, 2.0
res = json.loads((H / "generic_results.json").read_text()); bem = json.loads((H / "bem_split.json").read_text())
p4 = json.loads((H / "p4_generic_results.json").read_text())
ft = res.setdefault("fixed_tip_gap", {})
for key, f in (("0_100", "g0"), ("1_100", "g1"), ("2_100", "g2"), ("4_100", "g4"), ("6_100", "g6"), ("2_40", "g2_40")):
    p = H / f"generic_fixed_tips_{f}.json"
    if not p.exists():
        continue
    d = json.loads(p.read_text())
    Xf = float(np.mean([v["X"] for v in d.values()]))
    ex = bem[f"g{key}_first0.1_ratio3.2"]["total"]
    rule = participation(Xf, LAYER, ES)
    e = ft.setdefault(f"g{key}", {})
    e.update(pairs=[dict(Cq=v["Cq"], X=v["X"]) for v in d.values()], X_fixed_tips=Xf, X_all_edges=res["per_cell"][key]["X"]["leads"], change=Xf / res["per_cell"][key]["X"]["leads"] - 1,
             rule=rule, exact=ex, rule_over_exact=rule / ex - 1)
    e.setdefault("single_R", {})["over_exact"] = rule / ex - 1
order = ["g0_100", "g1_100", "g2_100", "g4_100", "g6_100", "g2_40"]
ft["summary"] = dict(order=order, X=[ft[k]["X_fixed_tips"] if k in ft else None for k in order], rule_over_exact_pct=[round(100 * ft[k]["rule_over_exact"], 1) if k in ft else None for k in order],
                     X_change_pct=[round(100 * ft[k]["change"], 1) if k in ft else None for k in order])
for key, sec in (("g6_100", "static_fixtips_g6_100"), ("g1_100", "static_fixtips_g1_100")):
    if sec not in p4:
        continue
    pairs = {}
    for r in p4[sec].values():
        pairs.setdefault(r["rep"], {})[r["d_um"]] = r["Cq"]
    XL = [math.log((c[1.5] + J) / (c[-1.5] + J)) / 3.0 for c in pairs.values() if 1.5 in c and -1.5 in c]
    XLm = float(np.mean(XL))
    ft[key].update(X_leads_alone_fixed=XLm, X_leads_alone_pairs=XL, leads_part_of_fixed_X=XLm / ft[key]["X_fixed_tips"],
                   exact_lead_share=bem[f"{key}_first0.1_ratio3.2"]["regions"]["leads"]["fraction"])
hp = H / "generic_fixed_tips_g1_100_half.json"
if hp.exists():
    d = json.loads(hp.read_text())
    Xh = float(np.mean([v["X"] for v in d.values()]))
    ft["half_step_g1_100"] = dict(X_075=Xh, pairs=[v["X"] for v in d.values()], X_15=ft["g1_100"]["X_fixed_tips"], ratio=Xh / ft["g1_100"]["X_fixed_tips"])
ft["csv_bias_cell"] = ["generic_1_100_fixtips_grow-1.5um.csv", "generic_1_100_fixtips_grow+1.5um.csv"]
(H / "generic_results.json").write_text(json.dumps(res, indent=1))
print(json.dumps(ft["summary"], indent=1))
for k in ("g6_100", "g1_100"):
    if "X_leads_alone_fixed" in ft[k]:
        print(k, "leads alone, tips held:", round(1e3 * ft[k]["X_leads_alone_fixed"], 3), "e-3, part of fixed X", round(100 * ft[k]["leads_part_of_fixed_X"], 1), "%; exact share", round(100 * ft[k]["exact_lead_share"], 1))
print("half step:", ft.get("half_step_g1_100"))
