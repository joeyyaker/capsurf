"""Tables for RESULTS.md from results_A_level3.json (production), level 2 (convergence) and skip_A.json.   python docs/ideas/edge_rule/added/analyze_A.py"""
import json
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
L3 = json.loads((HERE / "results_A_level3.json").read_text()); L2 = json.loads((HERE / "results_A_level2.json").read_text())
key = lambda r: (r["gap"], r["width"], r["T"])
d2 = {key(r): r for r in L2}
out = {}
print("convergence level 2 -> 3 (max relative change over 18 cases):")
conv = {}
for q in ("MS", "MA", "SA"):
    conv[q] = max(abs(r["direct"][q] / d2[key(r)]["direct"][q] - 1) for r in L3)
conv["X"] = max(abs(r["X"] / d2[key(r)]["X"] - 1) for r in L3)
conv["c_MS"] = max(abs(r["c_default"]["MS"] - d2[key(r)]["c_default"]["MS"]) for r in L3)
conv["c_MA"] = max(abs(r["c_default"]["MA"] - d2[key(r)]["c_default"]["MA"]) for r in L3)
conv["c_SA"] = max(abs(r["c_default"]["SA"] - d2[key(r)]["c_default"]["SA"]) for r in L3)
print({k: f"{v:.2e}" for k, v in conv.items()}); out["convergence_level2_to_3"] = conv

for tag in ("default", "capped"):
    print(f"\n=== R = {'0.6/X (project default)' if tag == 'default' else 'min(0.6/X, g w / sqrt(g^2 + w^2))'} ===")
    for T in (0.1, 0.2):
        rows = [r for r in L3 if r["T"] == T]
        print(f"T = {T} um   gap width |  X %/um | direct MS MA SA (1e-4) | c: MS  MA  SA | MA-MS  SA-MS | rule(FILM)/direct: MS MA SA")
        for r in rows:
            c, dr, ru = r["c_" + tag], r["direct"], r["rule_" + tag]
            print(f"   {r['gap']:3d} {r['width']:4d} | {100*r['X']:.3f} | {1e4*dr['MS']:.3f} {1e4*dr['MA']:.4f} {1e4*dr['SA']:.3f} | {c['MS']:.3f} {c['MA']:.3f} {c['SA']:.3f} | {c['MA']-c['MS']:.3f} {c['SA']-c['MS']:.3f} | {ru['MS']/dr['MS']:.3f} {ru['MA']/dr['MA']:.3f} {ru['SA']/dr['SA']:.3f}")
        cs = {q: np.array([r["c_" + tag][q] for r in rows]) for q in ("MS", "MA", "SA")}
        s = {q: (cs[q].mean(), cs[q].min(), cs[q].max(), cs[q].std()) for q in cs}
        dMA, dSA = cs["MA"] - cs["MS"], cs["SA"] - cs["MS"]
        print("   mean (min..max, sd): " + "  ".join(f"{q} {s[q][0]:.3f} ({s[q][1]:.3f}..{s[q][2]:.3f}, {s[q][3]:.3f})" for q in s) + f" | MA-MS {dMA.mean():.3f} ({dMA.min():.3f}..{dMA.max():.3f}) SA-MS {dSA.mean():.3f} ({dSA.min():.3f}..{dSA.max():.3f})")
        # the rule with the mean constant of this T and tag: worst error
        from math import log, pi
        err = {}
        for q in ("MS", "MA", "SA"):
            e = []
            for r in rows:
                # p_rule/p_direct - 1 with the mean c: p = W X (lnR + c);  p_direct = W X (lnR + c_fit)
                R = r["R_" + tag]
                e.append((np.log(R) + s[q][0]) / (np.log(R) + r["c_" + tag][q]) - 1)
            err[q] = (min(e), max(e))
        print("   rule with this mean constant, error range: " + "  ".join(f"{q} {100*v[0]:+.1f}..{100*v[1]:+.1f}%" for q, v in err.items()))
        out[f"T{T}_{tag}"] = dict(c_mean={q: s[q][0] for q in s}, c_min={q: s[q][1] for q in s}, c_max={q: s[q][2] for q in s}, dMA_mean=float(dMA.mean()), dMA_range=[float(dMA.min()), float(dMA.max())], dSA_mean=float(dSA.mean()), dSA_range=[float(dSA.min()), float(dSA.max())], rule_error_with_mean_c=err)

print("\nrule with the repository's FILM constants (MS 5.3, MA 12.7, SA 5.6), R = 0.6/X: rule / direct, over all 18 cases")
for q in ("MS", "MA", "SA"):
    v = np.array([r["rule_default"][q] / r["direct"][q] for r in L3])
    print(f"  {q}: {v.min():.3f} .. {v.max():.3f}  (mean {v.mean():.3f});  T=0.1: {min(x for x,r in zip(v,L3) if r['T']==0.1):.3f}..{max(x for x,r in zip(v,L3) if r['T']==0.1):.3f}  T=0.2: {min(x for x,r in zip(v,L3) if r['T']==0.2):.3f}..{max(x for x,r in zip(v,L3) if r['T']==0.2):.3f}")
    out[f"FILM_ratio_{q}"] = [float(v.min()), float(v.max()), float(v.mean())]
f = HERE / "skip_A.json"
if f.exists():
    print("\ncorner convention: c for gap 30, width 150 (R = 0.6/X)")
    for r in json.loads(f.read_text()):
        c = r["c_default"]; print(f"  T {r['T']} skip {r['skip_nm']:5.2f} nm: MS {c['MS']:.3f} MA {c['MA']:.3f} SA {c['SA']:.3f}")
    out["skip"] = json.loads(f.read_text())
# MA split
print("\nMA: share of the top face and the side walls (level 3, T=0.1 / 0.2, mean over geometries)")
for T in (0.1, 0.2):
    rows = [r for r in L3 if r["T"] == T]
    top = np.mean([r["direct"]["MA_top"] / r["direct"]["MA"] for r in rows]); print(f"  T {T}: top {top:.3f}, sides {1-top:.3f}")
(HERE / "results_A.json").write_text(json.dumps(out, indent=1, default=float))
