"""Every cell-based number of the edge-rule paper, on the generic cells (CELLS.md).

    build/venv/bin/python -B generic_runs.py solve <worker 0|1>     # Palace: statics for X, eigenmodes with and without leads
    build/venv/bin/python -B generic_runs.py                        # tables (generic_results.json)

Per cell: X = d ln Cq / d b from metal moved by -1.5 / +1.5 um (5 um edges, reach 0.8 mm, junction 2 fF in C), with and without leads, two meshes per pair.
Eigenmode MS share on 16 / 8 / 4 um meshes (reach 0.8 / 0.5 / 0.35 mm), 4 meshes each: without leads nothing finer than the pads (P2), with leads P2's
graded lead field (leads h/4, lead_reach = reach, junction field h/4). Two workers of 3 cores split the cells.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
CELLS = ((0, 100), (1, 100), (2, 100), (4, 100), (6, 100), (2, 40))
MESHES = ((0.016, 0.80), (0.008, 0.50), (0.004, 0.35))
REPS, XREPS, CORES = 4, 2, 3
K = 3e-3 * 11.45 ** 2 / (math.pi * 10 * 12.45)
R0 = 12.8e-3


def names(n):
    import generic_cell_builder as N
    return [m for m in N.ORDER if m in N.cell_generic(n, 0.1, False)["metal"]]


def static_X(n, gap, leads, rep, b=0.0015):
    import generic_cell_builder as N
    from generic_cell_builder import matrix, qubit
    C = []
    for d in (-b, b):
        run = N.solve("static", n, gap, N.GEN["pad_l"], 0.005, 0.80, cores=CORES, grow=d, leads=leads, design="generic", max_gb=12.0,
                      tag=f"X{'' if leads else '_noleads'}_rep{rep}_grow{d * 1e3:+.{2 if b != 0.0015 else 1}f}")
        (run / "names.json").write_text(json.dumps(names(n)))
        C.append(qubit(*matrix(run))["Cq"] + 2.0)               # the junction's 2 fF
    return dict(Cq=C, X=math.log(C[1] / C[0]) / (2e3 * b))


def eigen(n, gap, e, r, leads, rep):
    import generic_cell_builder as N
    from generic_cell_builder import table
    kw = dict(lead_edge=e / 4, lead_reach=r, junction=e / 4) if leads else dict(junction=e)
    run = N.solve("eigen", n, gap, N.GEN["pad_l"], e, r, cores=CORES, leads=leads, design="generic", max_gb=12.0,
                  tag=f"{'graded' if leads else 'noleads'}_rep{rep}", **kw)
    return dict(raw=table(run / "postpro" / "surface-Q.csv")[0]["p_surf[5]"], f=table(run / "postpro" / "eig.csv")[0]["Re{f} (GHz)"], run=run.name)


def solve(worker):
    f = HERE / f"generic_runs_{worker}.json"
    out = json.loads(f.read_text()) if f.exists() else {}
    mine = CELLS[worker::2]
    save = lambda: f.write_text(json.dumps(out, indent=1))                            # noqa: E731
    for n, gap in mine:
        for leads in (True, False):
            for k in range(XREPS):
                key = f"{n}_{gap}"
                out.setdefault(key, {}).setdefault("X_leads" if leads else "X_noleads", {})[str(k)] = static_X(n, gap, leads, k)
                save()
                print(f"cell {key} X {'leads' if leads else 'no leads'} mesh {k}: {out[key]['X_leads' if leads else 'X_noleads'][str(k)]['X'] * 100:.3f} % per um", flush=True)
    for e, r in MESHES:
        for k in range(REPS):
            for n, gap in mine:
                for leads in (True, False):
                    key = f"{n}_{gap}"
                    v = eigen(n, gap, e, r, leads, k)
                    out[key].setdefault("leads" if leads else "noleads", {}).setdefault(f"{e * 1e3:.1f}", {})[str(k)] = v
                    save()
                    print(f"cell {key} {'leads' if leads else 'no leads'} {e * 1e3:.0f} um mesh {k}: raw {v['raw'] * 1e5:.3f}e-5, {v['f']:.3f} GHz", flush=True)


if __name__ == "__main__" and "solve" in sys.argv:
    solve(int(sys.argv[-1]))

if __name__ == "__main__" and "fixed_tips" in sys.argv:         # every edge moved but the leads' facing tips: the junction gap stays 6 um (PREDICTIONS 20)
    import generic_cell_builder as N
    from generic_cell_builder import matrix, qubit
    i = sys.argv.index("fixed_tips")
    cell, gap = int(sys.argv[i + 1]), int(sys.argv[i + 2]) if len(sys.argv) > i + 2 else 100
    b = float(sys.argv[i + 3]) if len(sys.argv) > i + 3 else 0.0015
    out = {}
    for rep in range(2):
        C = []
        for d in (-b, b):
            run = N.solve("static", cell, gap, N.GEN["pad_l"], 0.005, 0.80, cores=CORES, grow=d, leads=True, design="generic", max_gb=12.0, fix_tips=True,
                          tag=f"Xfixtips_rep{rep}_grow{d * 1e3:+.{1 if b == 0.0015 else 2}f}")
            (run / "names.json").write_text(json.dumps(names(cell)))
            C.append(qubit(*matrix(run))["Cq"] + 2.0)
        out[str(rep)] = dict(Cq=C, X=math.log(C[1] / C[0]) / (2e3 * b))
        print(f"g{cell}_{gap} fixed tips, +-{b * 1e3:g} um, mesh {rep}: X {100 * out[str(rep)]['X']:.3f} % per um", flush=True)
    name = f"g{cell}" if (gap == 100 and b == 0.0015) else f"g{cell}_{gap}" + ("" if b == 0.0015 else "_half")
    (HERE / f"generic_fixed_tips_{name}.json").write_text(json.dumps(out, indent=1))

if __name__ == "__main__" and "half_step" in sys.argv:          # the bias cell at +-0.75 um: is the 1.5 um step a derivative? (editor's request)
    out = {str(k): static_X(1, 100, True, k, b=0.00075) for k in range(2)}
    (HERE / "generic_half_step.json").write_text(json.dumps(out, indent=1))
    for k, v in out.items():
        print(f"g1_100 +-0.75 um, mesh {k}: X {100 * v['X']:.3f} % per um, Cq {v['Cq'][0]:.3f} / {v['Cq'][1]:.3f} fF", flush=True)


def tables() -> dict:
    sys.path.insert(0, __import__("os").environ.get("EDGERULE_PKG", "."))     # edgerule, paper branch b3b8b7c (participation, the layer)
    from edgerule import participation
    from generic_exact import ES, LAYER
    runs = {}
    for w in (0, 1):
        f = HERE / f"generic_runs_{w}.json"
        if f.exists():
            runs.update(json.loads(f.read_text()))
    bem = json.loads((HERE / "bem_split.json").read_text()) if (HERE / "bem_split.json").exists() else {}
    H = np.array([16.0, 8.0, 4.0])
    out = {}
    for n, gap in CELLS:
        key = f"{n}_{gap}"
        d = runs.get(key)
        if not d or "X_leads" not in d or "X_noleads" not in d:
            continue
        r = dict(Cq_leads=[float(np.mean([v["Cq"][j] for v in d["X_leads"].values()])) for j in (0, 1)])
        X = {k: float(np.mean([v["X"] for v in d[f"X_{k}"].values()])) for k in ("leads", "noleads")}
        r["X"] = X
        for kind in ("leads", "noleads"):
            m = d.get(kind, {})
            if not all(f"{h:.1f}" in m for h in H):
                continue
            raw = np.array([np.mean([v["raw"] for v in m[f"{h:.1f}"].values()]) for h in H])
            sd = [float(np.std([v["raw"] for v in m[f"{h:.1f}"].values()], ddof=1)) if len(m[f"{h:.1f}"]) > 1 else None for h in H]
            nm = [len(m[f"{h:.1f}"]) for h in H]
            Xk = X[kind]
            part = (X["leads"] - X["noleads"]) / X["leads"] if kind == "leads" else 0.0
            rule = participation(Xk, LAYER, ES)
            refs = {}
            for beta in (0.107, 0.17):
                x = np.log(beta * H)
                b, a = np.polyfit(x, raw, 1)
                free = a + b * np.log(R0) + b * part * np.log(4)
                fixed = raw[2] + K * Xk * np.log(beta * 4.0 / R0) - (K * (X["leads"] - X["noleads"]) * np.log(4) if kind == "leads" else 0.0)
                err = 0.03 * raw.mean() * np.hypot(1 / 3 ** 0.5, (np.log(R0) - x.mean()) / (x.std() * 3 ** 0.5))
                refs[str(beta)] = dict(free=float(free), free_error=float(err), fixed=float(fixed), slope_ratio=float(-b / (K * Xk)),
                                       rule_over_free=float(rule / free - 1), rule_over_fixed=float(rule / fixed - 1))
            exact = bem.get(f"g{key}{'' if kind == 'leads' else '_noleads'}_first0.1_ratio3.2")
            r[kind] = dict(raw=raw.tolist(), raw_sd=sd, meshes=nm, rule=float(rule), refs=refs,
                           exact=(exact["total"] if exact else None), rule_over_exact=(float(rule / exact["total"] - 1) if exact else None),
                           exact_regions=({g: v["fraction"] for g, v in exact["regions"].items()} if exact else None))
        out[key] = r
    # summary in the form of the paper's numbers.json "cells" (percent, cells in figure order), at beta 0.17 and 0.107
    order = [f"{n}_{g}" for n, g in CELLS if f"{n}_{g}" in out]
    summary = dict(order=order)
    for beta in ("0.17", "0.107"):
        for kind, label in (("noleads", "no leads"), ("leads", "leads")):
            if not all(kind in out[k] for k in order):
                continue
            v = [out[k][kind] for k in order]
            sfx = "" if beta == "0.17" else " (beta 0.107)"
            summary[f"{label}, free_slope{sfx}"] = [round(100 * x["refs"][beta]["rule_over_free"], 1) for x in v]
            summary[f"{label}, fixed_slope{sfx}"] = [round(100 * x["refs"][beta]["rule_over_fixed"], 1) for x in v]
            summary[f"{label}, free_error over free_slope{sfx}"] = [round(100 * x["refs"][beta]["free_error"] / x["refs"][beta]["free"], 1) for x in v]
            r = [x["refs"][beta]["slope_ratio"] for x in v]
            summary[f"{label}, slope ratio{sfx}"] = [float(np.mean(r)), float(np.std(r, ddof=1))]
            summary[f"{label}, borrowed{sfx}"] = [round(1 - x["raw"][2] / x["refs"][beta]["fixed"], 3) for x in v]
            if beta == "0.17":
                summary[f"{label}, boundary elements"] = [round(100 * x["rule_over_exact"], 1) if x["rule_over_exact"] is not None else None for x in v]
                summary[f"{label}, Palace fixed over boundary elements (beta 0.17)"] = [round(x["refs"]["0.17"]["fixed"] / x["exact"], 3) if x["exact"] else None for x in v]
                summary[f"{label}, Palace fixed over boundary elements (beta 0.107)"] = [round(x["refs"]["0.107"]["fixed"] / x["exact"], 3) if x["exact"] else None for x in v]
                sc = [sdv / m for x in v for sdv, m in zip(x["raw_sd"], x["raw"]) if sdv]
                summary[f"{label}, scatter between meshes"] = [float(np.mean(sc)), float(np.max(sc))]
                base = out[order[0]][kind]
                for what in ("rule", "free", "fixed"):
                    val = (lambda x: x["rule"]) if what == "rule" else (lambda x, w=what: x["refs"]["0.17"][w])
                    summary[f"{label}, {what if what == 'rule' else what + '_slope'}, against no neighbour"] = [round(val(out[k][kind]) / val(base), 3) for k in order[1:5]]
    seconds = {"static_pair": [], "eigen": {"16": [], "8": [], "4": []}}
    for d in sorted((HERE / "runs").glob("gcell_*")):
        if not (d / "stats.json").exists():
            continue
        st = json.loads((d / "stats.json").read_text())
        if "_X_rep" in d.name:
            seconds["static_pair"].append(st["seconds"])
        elif d.name.startswith("gcell_eigen") and ("_graded_rep" in d.name or "_noleads_rep" in d.name):
            seconds["eigen"][str(int(__import__("re").search(r"_e(\d\d)_r", d.name).group(1)))].append(st["seconds"])
    seconds = {"static_pair": float(2 * np.median(seconds["static_pair"])), "eigen": {h: float(np.median(v)) for h, v in seconds["eigen"].items() if v}}
    b1 = runs.get("1_100", {}).get("X_leads", {})
    bias = dict(cell="1_100", Cq_fF_with_junction=[float(np.mean([v["Cq"][j] for v in b1.values()])) for j in (0, 1)], X_per_um=float(np.mean([v["X"] for v in b1.values()])),
                C_plus_over_C_minus_minus_1=float(np.mean([v["Cq"][1] / v["Cq"][0] - 1 for v in b1.values()])), csv=["generic_1_100_grow-1.5um.csv", "generic_1_100_grow+1.5um.csv"]) if b1 else None
    res = dict(per_cell=out, cells=summary, seconds=seconds, bias=bias,
               bem_largest_cells=max((v.get("cells", 0) for k, v in bem.items() if k.startswith("g")), default=None))
    (HERE / "generic_results.json").write_text(json.dumps(res, indent=1))
    return out


if __name__ == "__main__" and "solve" not in sys.argv:
    res = tables()
    for kind in ("noleads", "leads"):
        print(f"\n{kind}: rule (1e-4) | rule over reference: free slope, fixed slope at beta 0.107 | at 0.17 | exact field")
        for key, r in res.items():
            if kind not in r:
                continue
            v = r[kind]
            a, b = v["refs"]["0.107"], v["refs"]["0.17"]
            ex = f"{100 * v['rule_over_exact']:+.1f} %" if v["rule_over_exact"] is not None else "-"
            print(f"  {key:7s} X {100 * r['X'][kind]:.3f} %/um  rule {v['rule'] * 1e4:.4f} | {100 * a['rule_over_free']:+.1f} / {100 * a['rule_over_fixed']:+.1f} % | "
                  f"{100 * b['rule_over_free']:+.1f} / {100 * b['rule_over_fixed']:+.1f} % | exact {ex}   (meshes {v['meshes']}, slope {a['slope_ratio']:.2f})")
