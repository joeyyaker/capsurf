"""Tables for P5.md from results.json; adds a "summary" block to it.     python docs/ideas/edge_rule/p5/analyze.py"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
res = json.loads((HERE / "results.json").read_text())
rows, mesh, skip = res["cases"], res.get("mesh", []), res.get("skip", [])
PROFILES = res["setup"]["profiles"]
TABLE = [tuple(g) for g in res["setup"]["table_geometries"]]
key = lambda p: (p["T"], p["alpha"], p["rc"])
name = lambda p: f"{p['T']:.1f} | {p['alpha']:g} | {1e3 * p['rc']:g}"


def of(p, rr=rows):
    return [r for r in rr if key(r) == key(p)]


def ref_of(r):
    return [x for x in rows if (x["gap"], x["width"], x["T"], x["alpha"], x["rc"]) == (r["gap"], r["width"], r["T"], 90.0, 0.0)][0]


summ = {}
print("| T (um) | wall (deg) | top radius (nm) | c_MS | c_SA | c_MA | c_MA range, 9 geometries | c_MA - c_MS (range) | MA on walls | of it, lowest 20 nm | MA at top corners | MA on top | MA / MA(vertical, sharp) |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for p in PROFILES:
    rr = of(p)
    if len(rr) < 9:
        continue
    c = {k: np.array([r["c_capped"][k] for r in rr]) for k in ("MS", "SA", "MA", "MA_top", "MA_corner", "MA_wall", "MA_foot")}
    cd = {k: np.array([r["c_default"][k] for r in rr]) for k in ("MS", "SA", "MA")}
    dMA = c["MA"] - c["MS"]
    fr = {k: np.array([r["direct"][k] / r["direct"]["MA"] for r in rr]) for k in ("MA_top", "MA_corner", "MA_wall", "MA_foot")}
    tab = [r for r in rr if (r["gap"], r["width"]) in TABLE]
    frt = {k: [r["direct"][k] / r["direct"]["MA"] for r in tab] for k in fr}
    ratio = np.array([r["direct"]["MA"] / ref_of(r)["direct"]["MA"] for r in rr])
    ratio_MS = np.array([r["direct"]["MS"] / ref_of(r)["direct"]["MS"] for r in rr])
    ratio_SA = np.array([r["direct"]["SA"] / ref_of(r)["direct"]["SA"] for r in rr])
    s = dict(c_capped_mean={k: float(v.mean()) for k, v in c.items()}, c_capped_min={k: float(v.min()) for k, v in c.items()},
             c_capped_max={k: float(v.max()) for k, v in c.items()}, c_default_mean={k: float(v.mean()) for k, v in cd.items()},
             c_default_range={k: float(v.max() - v.min()) for k, v in cd.items()},
             dMA_MS=[float(dMA.mean()), float(dMA.min()), float(dMA.max())],
             MA_fraction_mean_9={k: float(v.mean()) for k, v in fr.items()}, MA_fraction_range_9={k: [float(v.min()), float(v.max())] for k, v in fr.items()},
             MA_fraction_table_geoms={k: [float(x) for x in v] for k, v in frt.items()},
             MA_over_vertical_sharp=[float(ratio.mean()), float(ratio.min()), float(ratio.max())],
             MS_over_vertical_sharp=[float(ratio_MS.min()), float(ratio_MS.max())], SA_over_vertical_sharp=[float(ratio_SA.min()), float(ratio_SA.max())])
    summ[name(p)] = s
    wall_tab = "/".join(f"{x:.2f}" for x in frt["MA_wall"])
    print(f"| {p['T']:.1f} | {p['alpha']:g} | {1e3 * p['rc']:g} | {c['MS'].mean():.2f} | {c['SA'].mean():.2f} | {c['MA'].mean():.2f} | {c['MA'].min():.2f} to {c['MA'].max():.2f} | "
          f"{dMA.mean():.3f} ({dMA.min():.3f} to {dMA.max():.3f}) | {fr['MA_wall'].mean():.2f} ({wall_tab}) | {fr['MA_foot'].mean():.2f} | {fr['MA_corner'].mean():.2f} | {fr['MA_top'].mean():.2f} | "
          f"{ratio.mean():.3f} ({ratio.min():.3f} to {ratio.max():.3f}) |")

print("\nthe rule with ONE constant per profile (mean c over the 9 geometries, capped R): worst error against the direct share; and with part A's vertical sharp constant")
for p in PROFILES:
    rr = of(p)
    s = summ.get(name(p))
    if not s:
        continue
    err, errA = {}, {}
    vs = summ[name(dict(T=p["T"], alpha=90.0, rc=0.0))]["c_capped_mean"]
    for q in ("MS", "SA", "MA"):
        e = [(np.log(r["R_capped"]) + s["c_capped_mean"][q]) / (np.log(r["R_capped"]) + r["c_capped"][q]) - 1 for r in rr]
        eA = [(np.log(r["R_capped"]) + vs[q]) / (np.log(r["R_capped"]) + r["c_capped"][q]) - 1 for r in rr]
        err[q], errA[q] = (float(min(e)), float(max(e))), (float(min(eA)), float(max(eA)))
    s["rule_error_one_c"], s["rule_error_vertical_sharp_c"] = err, errA
    print(f"  {name(p)}: own c " + "  ".join(f"{q} {100 * v[0]:+.2f}..{100 * v[1]:+.2f} %" for q, v in err.items())
          + " | vertical-sharp c " + "  ".join(f"{q} {100 * v[0]:+.1f}..{100 * v[1]:+.1f} %" for q, v in errA.items()))
    print(f"     MS / MS(vertical sharp) {s['MS_over_vertical_sharp'][0]:.4f}..{s['MS_over_vertical_sharp'][1]:.4f}   SA / SA(vertical sharp) {s['SA_over_vertical_sharp'][0]:.4f}..{s['SA_over_vertical_sharp'][1]:.4f}")

print("\nper-part constants (capped R; c_MA = c_top + c_corner + c_wall, the logarithm sits on the top face), mean and range over 9 geometries")
for p in PROFILES:
    s = summ.get(name(p))
    if s:
        print(f"  {name(p)}: " + "  ".join(f"{k} {s['c_capped_mean'][k]:.2f} [{s['c_capped_min'][k]:.2f}, {s['c_capped_max'][k]:.2f}]" for k in ("MA_top", "MA_corner", "MA_wall", "MA_foot")))

print("\nthe three table geometries (gap, width): direct shares, 1e-6 for MA, 1e-4 for MS and SA; c capped")
print("| T | wall | radius | gap | width | X (1/um) | MS | SA | MA | MA top / corners / walls | c_MS | c_SA | c_MA |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for p in PROFILES:
    for g in TABLE:
        r = [x for x in of(p) if (x["gap"], x["width"]) == g]
        if not r:
            continue
        r = r[0]; d, c = r["direct"], r["c_capped"]
        print(f"| {p['T']:.1f} | {p['alpha']:g} | {1e3 * p['rc']:g} | {g[0]} | {g[1]} | {r['X']:.5f} | {1e4 * d['MS']:.4f} | {1e4 * d['SA']:.4f} | {1e6 * d['MA']:.4f} | "
              f"{d['MA_top'] / d['MA']:.2f} / {d['MA_corner'] / d['MA']:.2f} / {d['MA_wall'] / d['MA']:.2f} | {c['MS']:.3f} | {c['SA']:.3f} | {c['MA']:.3f} |")

# mesh
if mesh:
    print("\nmesh check, gap 30, width 150: relative change of the share between levels, and change of c_MA")
    print("| T | wall | radius | n (L1..L4) | MS 2->3 | MS 3->4 | SA 2->3 | SA 3->4 | MA 2->3 | MA 3->4 | X 3->4 | c_MA L1, L2, L3, L4 |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    conv = {}
    for p in PROFILES:
        lv = {m["level"]: m for m in of(p, mesh)}
        lv[3] = [r for r in of(p) if (r["gap"], r["width"]) == (30, 150)][0]
        if not all(k in lv for k in (1, 2, 3, 4)):
            continue
        ch = lambda q, a, b: lv[b]["direct"][q] / lv[a]["direct"][q] - 1
        conv[name(p)] = {f"{q}_{a}to{b}": ch(q, a, b) for q in ("MS", "SA", "MA", "MA_wall", "MA_corner") for a, b in ((2, 3), (3, 4))}
        conv[name(p)]["X_3to4"] = lv[4]["X"] / lv[3]["X"] - 1
        conv[name(p)]["c_MA_levels"] = [lv[k]["c_capped"]["MA"] for k in (1, 2, 3, 4)]
        ns = ", ".join(str(lv[k]["n"]) for k in (1, 2, 3, 4))
        cl = ", ".join(f"{v:.4f}" for v in conv[name(p)]["c_MA_levels"])
        print(f"| {p['T']:.1f} | {p['alpha']:g} | {1e3 * p['rc']:g} | {ns} | {ch('MS', 2, 3):+.1e} | {ch('MS', 3, 4):+.1e} | "
              f"{ch('SA', 2, 3):+.1e} | {ch('SA', 3, 4):+.1e} | {ch('MA', 2, 3):+.1e} | {ch('MA', 3, 4):+.1e} | {conv[name(p)]['X_3to4']:+.1e} | {cl} |")
    summ["mesh"] = conv
    allmax = {q: max(abs(v[f"{q}_3to4"]) for v in conv.values()) for q in ("MS", "SA", "MA", "MA_wall", "MA_corner")}
    summ["mesh_max_3to4"] = allmax
    print("largest change level 3 -> 4 over all profiles:", {k: f"{v:.1e}" for k, v in allmax.items()})

# corner cut
if skip:
    print("\ncorner cut (gap 30, width 150): c at a cut of 1.5, 3, 6 nm; change of c per factor 2 of the cut; share change per factor 2")
    sens = {}
    for p in PROFILES:
        s = {m["skip_nm"]: m for m in of(p, skip)}
        s[3.0] = [r for r in of(p) if (r["gap"], r["width"]) == (30, 150)][0]
        if not all(k in s for k in (1.5, 3.0, 6.0)):
            continue
        out = {}
        for q in ("MS", "SA", "MA"):
            cs = [s[k]["c_capped"][q] for k in (1.5, 3.0, 6.0)]
            per2 = (cs[0] - cs[2]) / 2
            share_per2 = (s[1.5]["direct"][q] / s[6.0]["direct"][q]) ** 0.5 - 1
            out[q] = dict(c=cs, dc_per_factor2=per2, share_change_per_factor2=share_per2)
        r3 = s[3.0]
        out["MA_cut_triple_only_vs_all"] = r3["direct_cut_triple_only"]["MA"] / r3["direct"]["MA"] - 1
        sens[name(p)] = out
        print(f"  {name(p)}: " + "  ".join(f"{q} c {out[q]['c'][0]:.2f}/{out[q]['c'][1]:.2f}/{out[q]['c'][2]:.2f} (dc {out[q]['dc_per_factor2']:.2f}, share {100 * out[q]['share_change_per_factor2']:.1f} %)" for q in ("MS", "SA", "MA"))
              + f"  | MA with the cut at the triple points only: {100 * out['MA_cut_triple_only_vs_all']:+.2f} %")
    summ["skip"] = sens

print("\ncheck against part A:", res.get("check_A"))
print("exponents:", {k: round(v["field_exponent"], 4) for k, v in res.get("exponents", {}).items()})
res["summary"] = summ
(HERE / "results.json").write_text(json.dumps(res, indent=1, default=float))
