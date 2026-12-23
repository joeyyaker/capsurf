"""P3: the edge rule against participations other groups published.  One process constant per surface is read off one structure of a paper; the
paper's other structures are then predicted from capacitances alone.  Recipe and expectations: P3.md (committed before this script was first run).

    VECLIB_MAXIMUM_THREADS=3 nice -n 8 .venv/bin/python docs/ideas/edge_rule/p3/p3.py        # about 1 minute (boundary elements), writes results.json; log: run.log

Sources (full text read 18 December 2026):
  Wenner et al. 2011, arXiv:1107.4698v1, Supplement Table S1 (p. S2): CPW, eps_s = 10, layers 3 nm / eps 10, metal 0.1 um, "surface model" [s]
  Martinis 2022, arXiv:2104.01544v1, Eqs. (46), (58), (59), Table I (p. 9) and Table II (p. 10): coplanar capacitor, analytic with corner constants
  SesQ 2026, arXiv:2603.28524v3, Eq. (32) (p. 7): coplanar capacitor of zero thickness (Murray's closed form), the three (a, b) of their Figs. 7-8
  Lahtinen & Mottonen 2020, arXiv:2002.12801v3, Fig. 6(a) (p. 10): CPW with a 25 nm trench, read off the figure (digitise_lahtinen.py)
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.special import ellipk

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[3]))
import cpw_bem                                                         # noqa: E402
from edgerule import Layer, participation, process_constant, slope     # noqa: E402

E0_PF_PER_M = 8.8541878128


def K(k):
    return ellipk(k * k)


def Kp(k):
    return ellipk(1 - k * k)


def X_cpw(w, g, d=1e-4):
    """d ln C / db of a zero-thickness CPW (centre width w, gaps g), every edge moved out by b."""
    C = lambda a, b: K(a / b) / Kp(a / b)                                   # noqa: E731
    a, b = w / 2, w / 2 + g
    return slope(C(a - d, b + d), C(a + d, b - d), d)


def X_cps(a, b, d=1e-4):
    """the same for two coplanar strips from a to b on either side (gap 2a)"""
    C = lambda a, b: Kp(a / b) / K(a / b)                                   # noqa: E731
    return slope(C(a + d, b - d), C(a - d, b + d), d)


# ----------------------------------------------------------------------------------------------------------------------------- published values
# Wenner 2011, Table S1, surface model [s]; ppm.  (w, h, g, d) in um; capacitance in pF/m; MA given as edge + corner square (not used: out of scope)
WENNER = {
    "c2": dict(w=5, h=0.1, g=2, d=0.01, C=162, MS=2322, SA=2624, MA=(56, 196)),
    "c7": dict(w=5, h=0.025, g=2, d=0.01, C=161, MS=2376, SA=2735, MA=(55, 209)),
    "c8": dict(w=2, h=0.1, g=20, d=0.01, C=68, MS=1394, SA=1594, MA=(33, 111)),
    "c9": dict(w=5, h=0.1, g=20, d=0.01, C=85, MS=847, SA=928, MA=(18, 60)),
    "c4": dict(w=5, h=0.1, g=2, d=0.0, C=163, MS=3065, SA=2011, MA=(52, 662)),
    "c10": dict(w=5, h=0.1, g=20, d=0.0, C=85, MS=1091, SA=764, MA=(17, 207)),
}
WENNER_AREA = {"c1": dict(like="c2", MS=2200, SA=2541), "c3": dict(like="c4", MS=2234, SA=2286)}
WENNER_PROCESS = {"etch 10 nm": ("c2", ["c2", "c7", "c8", "c9"]), "no etch": ("c4", ["c4", "c10"])}

# Lahtinen & Mottonen 2020, Fig. 6(a): read off the 600 dpi rendering by digitise_lahtinen.py (line through the markers, read error about 1 %)
LAHTINEN = {5: dict(MS=3.112e-3, SA=2.984e-3), 10: dict(MS=1.775e-3, SA=1.680e-3), 15: dict(MS=1.289e-3, SA=1.234e-3), 20: dict(MS=1.056e-3, SA=1.017e-3)}


def martinis(a, b, tm, es, eps_ms, eps_sa, tl, cm=5.0, cs=1.6):
    """Martinis 2022 Eqs. (46), (58), (59): coplanar capacitor, pad half width a, ground from b, metal thickness tm, layer thickness tl."""
    k = a / b
    lg = np.log((b - a) / (b + a))
    Sa = lambda c: ((np.log(4 * a / tm) + c + lg) + k * (np.log(4 * b / tm) + c + lg)) / (2 * (1 - k * k))    # noqa: E731
    den = (es + 1) * K(k) * Kp(k)
    return dict(MS=es ** 2 / eps_ms * tl / a * Sa(cm) / den, SA=eps_sa * tl / a * Sa(cs) / den)


def murray_cpc(a, b, delta, es, ec):
    """SesQ Eq. (32) (= Murray 2018 Eq. 22): P_SM of a coplanar capacitor of zero thickness"""
    k = a / b
    return delta / a * es ** 2 / (ec * (es + 1)) / (2 * (1 - k) * Kp(k) * K(k)) * (np.log(4 * a * (1 - k) / (delta * (1 + k))) - k * np.log(k) / (1 + k) + 1)


# ------------------------------------------------------------------------------------------------------------------------------- the rule
def benchmark(name, structs, base, layers, es):
    """structs: {id: dict(X, gap, width, MS, SA)}; layers: {surface: (t, eps)}.  Calibrate on ``base``, predict the rest; also every other base."""
    out = dict(name=name, base=base, es=es, layers=layers, rows={}, worst_over_bases={})
    for surf, (t, eps) in layers.items():
        if not all(surf in s for s in structs.values()):
            continue
        for capped in (False, True):
            tag = surf + ("_capped" if capped else "")
            kw = lambda s: dict(gap=s["gap"], width=s["width"]) if capped else {}                       # noqa: E731
            errs = {}
            for b in structs:
                c = process_constant(structs[b][surf], structs[b]["X"], Layer(surf, t, eps), es, **kw(structs[b]))
                for i, s in structs.items():
                    p = participation(s["X"], Layer(surf, t, eps, c), es, **kw(s))
                    if b == base:
                        row = out["rows"].setdefault(i, dict(X=s["X"], gap=s["gap"], width=s["width"]))
                        row[tag] = dict(published=s[surf], predicted=float(p), error=float(p / s[surf] - 1), c=float(c), r0_nm=float(1e3 * np.exp(-c)))
                    if i != b:
                        errs[(b, i)] = p / s[surf] - 1
            worst = max(errs.items(), key=lambda kv: abs(kv[1])) if errs else None
            out["worst_over_bases"][tag] = dict(base=worst[0][0], structure=worst[0][1], error=float(worst[1])) if worst else None
    return out


def wenner_bem(levels=(2, 3)):
    """Wenner's cross-sections in Wenner's layer model, solved here (cpw_bem.py): direct MS, SA, MA and the thick-film X."""
    res = {}
    for cid, s in WENNER.items():
        res[cid] = {}
        for lev in levels:
            t0 = time.time()
            if lev == levels[0]:
                s0, Xt = cpw_bem.lnC_slope(s["w"], s["g"], s["h"], 10.0, s["d"], lev, step=0.02)
            else:
                s0, Xt = cpw_bem.solve(s["w"], s["g"], s["h"], 10.0, s["d"], lev), None
            sh = cpw_bem.shares(s0, 3e-3, 10.0, 3e-3)
            res[cid][f"level{lev}"] = dict(n=int(s0["n"]), C_pF_per_m=float(s0["C"] * E0_PF_PER_M), X_thick=Xt, **{k: float(v) for k, v in sh.items()})
            print(f"  BEM {cid} level {lev}: n={s0['n']} C={s0['C'] * E0_PF_PER_M:.1f} pF/m  MS {1e6 * sh['MS']:.0f}  SA {1e6 * sh['SA']:.0f}  MA {1e6 * sh['MA']:.0f} ppm"
                  + (f"  X_thick {100 * Xt:.4f} %/um" if Xt else "") + f"   [{time.time() - t0:.0f} s]", flush=True)
    return res


def table(bm, surfs=("MS", "SA")):
    lines = []
    for i, r in bm["rows"].items():
        for s in surfs:
            if s in r:
                q = r[s]
                lines.append(f"  {bm['name']:28s} {str(i):6s} {s}  published {q['published']:.4e}  predicted {q['predicted']:.4e}  {100 * q['error']:+6.1f} %"
                             + ("   (calibration)" if i == bm["base"] else ""))
    return "\n".join(lines)


def main():
    out = {}
    # ---------------- Wenner 2011
    print("Wenner 2011, Table S1 (eps_s = 10, 3 nm, eps 10)")
    for cid, s in WENNER.items():
        k = (s["w"] / 2) / (s["w"] / 2 + s["g"])
        s["C_conformal"] = 2 * 11 * K(k) / Kp(k) * E0_PF_PER_M
        s["X"] = X_cpw(s["w"], s["g"])
        print(f"  {cid}: capacitance published {s['C']} pF/m, conformal map (zero thickness) {s['C_conformal']:.1f};  X = {100 * s['X']:.4f} %/um")
    W = {}
    for proc, (base, ids) in WENNER_PROCESS.items():
        st = {i: dict(X=WENNER[i]["X"], gap=WENNER[i]["g"], width=WENNER[i]["w"], MS=1e-6 * WENNER[i]["MS"], SA=1e-6 * WENNER[i]["SA"]) for i in ids}
        W[proc] = benchmark(f"Wenner 2011, {proc}", st, base, {"MS": (3e-3, 10.0), "SA": (3e-3, 10.0)}, 10.0)
        print(table(W[proc]))
    # carry the etched process constant to the unetched lines: r0 belongs to the process, so this should miss
    st = {i: dict(X=WENNER[i]["X"], gap=WENNER[i]["g"], width=WENNER[i]["w"], MS=1e-6 * WENNER[i]["MS"], SA=1e-6 * WENNER[i]["SA"]) for i in WENNER}
    W["etch constant on unetched lines"] = benchmark("Wenner 2011, all, c2 constant", st, "c2", {"MS": (3e-3, 10.0), "SA": (3e-3, 10.0)}, 10.0)
    out["wenner"] = dict(published=WENNER, area_model=WENNER_AREA, rule=W)

    print("Wenner's cross-sections solved here in Wenner's layer model (boundary elements, 3 nm corner left out)")
    bem = wenner_bem()
    out["wenner"]["bem"] = bem
    # the rule against our own direct solve (same cross-sections, no published number involved), and our own constant applied to Wenner
    own = {}
    for proc, (base, ids) in WENNER_PROCESS.items():
        st = {i: dict(X=WENNER[i]["X"], gap=WENNER[i]["g"], width=WENNER[i]["w"], MS=bem[i]["level3"]["MS"], SA=bem[i]["level3"]["SA"]) for i in ids}
        own[proc] = benchmark(f"own BEM, {proc}", st, base, {"MS": (3e-3, 10.0), "SA": (3e-3, 10.0)}, 10.0)
        print(table(own[proc]))
        for i in ids:
            for s in ("MS", "SA"):
                c = own[proc]["rows"][base][s]["c"]
                p = participation(WENNER[i]["X"], Layer(s, 3e-3, 10.0, c), 10.0)
                own[proc]["rows"][i][s]["rule_own_constant_vs_wenner"] = float(p / (1e-6 * WENNER[i][s]) - 1)
                own[proc]["rows"][i][s]["bem_vs_wenner"] = float(bem[i]["level3"][s] / (1e-6 * WENNER[i][s]) - 1)
                print(f"    {i} {s}: own BEM / Wenner - 1 = {100 * own[proc]['rows'][i][s]['bem_vs_wenner']:+.1f} %;  rule with the constant of our own {base} / Wenner - 1 = "
                      f"{100 * own[proc]['rows'][i][s]['rule_own_constant_vs_wenner']:+.1f} %")
    out["wenner"]["rule_vs_own_bem"] = own

    # ---------------- Martinis 2022
    print("Martinis 2022")
    t2 = martinis(50, 100, 0.1, 11.7, 9.8, 3.8, 2e-3)
    t1 = martinis(2.5, 4.5, 0.1, 10.0, 10.0, 10.0, 3e-3)
    print(f"  formula check, Table II (50, 100): MS {t2['MS']:.3e} (printed 1.42e-4)  SA {t2['SA']:.3e} (printed 2.74e-5)")
    print(f"  formula check, Table I (2.5, 4.5): loss MS {2e3 * t1['MS']:.2f}e-6 (printed 5.93)  SA {2e3 * t1['SA']:.2f}e-6 (printed 3.57)")
    # published numbers as printed; the two use different layer stacks, so the prefactor of the rule changes, the metal (0.1 um) and so r0 do not
    M = {}
    for surf, (pub2, pub1) in {"MS": (1.42e-4, 5.93e-6 / 2e-3), "SA": (2.74e-5, 3.57e-6 / 2e-3)}.items():
        tl2, e2 = (2e-3, 9.8 if surf == "MS" else 3.8)
        X2, X1 = X_cpw(100, 50), X_cpw(5, 2)                   # coplanar capacitor (pad 2a = 100, gap 50) and Wenner's CPW: both CPW cross-sections
        c = process_constant(pub2, X2, Layer(surf, tl2, e2), 11.7)
        p1 = participation(X1, Layer(surf, 3e-3, 10.0, c), 10.0)
        M[surf] = dict(calibration=dict(structure="Table II coplanar (50, 100) um", published=pub2, X=X2, c=float(c)),
                       prediction=dict(structure="Table I (2.5, 4.5) um, eps 10, 3 nm", published=float(pub1), predicted=float(p1), error=float(p1 / pub1 - 1), X=X1))
        print(f"  {surf}: calibrated on Table II, Table I predicted {p1:.4e} against printed {pub1:.4e}: {100 * (p1 / pub1 - 1):+.1f} %")
    # the formula at more geometries (not printed numbers): Wenner's CPWs with Table I's stack, and a sweep of b/a and of a
    sweep = []
    for a, b in ((1, 21), (2.5, 22.5), (2.5, 3.0), (2.5, 4.5), (2.5, 12.5), (10, 15), (25, 30), (50, 100), (100, 400), (5, 155)):
        f = martinis(a, b, 0.1, 10.0, 10.0, 10.0, 3e-3)
        X = X_cpw(2 * a, b - a)
        row = dict(a=a, b=b, X=X)
        for surf in ("MS", "SA"):
            c = M[surf]["calibration"]["c"]
            p = participation(X, Layer(surf, 3e-3, 10.0, c), 10.0)
            pc = participation(X, Layer(surf, 3e-3, 10.0, c), 10.0, gap=b - a, width=2 * a)
            row[surf] = dict(formula=float(f[surf]), rule=float(p), error=float(p / f[surf] - 1), error_capped=float(pc / f[surf] - 1))
        sweep.append(row)
        print(f"  formula at (a, b) = ({a}, {b}): MS rule/formula - 1 = {100 * row['MS']['error']:+.1f} %, SA {100 * row['SA']['error']:+.1f} %"
              f"   (capped R: {100 * row['MS']['error_capped']:+.1f}, {100 * row['SA']['error_capped']:+.1f})")
    out["martinis"] = dict(tables=M, formula_check=dict(table2=t2, table1_loss_1e6={k: 2e3 * v for k, v in t1.items()}), sweep=sweep)

    # ---------------- SesQ coplanar capacitors
    print("SesQ 2026, coplanar capacitors (Eq. 32)")
    st = {f"({a},{b})": dict(X=X_cps(a, b), gap=2 * a, width=b - a, MS=float(murray_cpc(a, b, 3e-3, 11.9, 11.9))) for a, b in ((10, 15), (5, 15), (5, 30))}
    S = benchmark("SesQ CPC", st, "(10,15)", {"MS": (3e-3, 11.9)}, 11.9)
    print(table(S, ("MS",)))
    # and without any calibration: an infinitely thin sheet has r0 = t / (2 e)
    for i, s in st.items():
        p = participation(s["X"], Layer("MS", 3e-3, 11.9), 11.9)
        S["rows"][i]["MS"]["uncalibrated_thin_sheet_error"] = float(p / s["MS"] - 1)
    out["sesq"] = S

    # ---------------- Lahtinen & Mottonen 2020
    print("Lahtinen & Mottonen 2020, Fig. 6(a) (read off the figure)")
    st = {w: dict(X=X_cpw(w, 0.6 * w), gap=0.6 * w, width=w, **LAHTINEN[w]) for w in LAHTINEN}
    L = benchmark("Lahtinen 2020", st, 10, {"MS": (5e-3, 10.0), "SA": (5e-3, 10.0)}, 11.6)
    print(table(L))
    # a fixed shape with a fixed edge cut-off must give p * w = A ln w + B (all lengths scale; film, trench and layer are << w and g), whatever the rule.
    # The slope of p * w against ln w between neighbouring published points should therefore be constant.
    ws = sorted(LAHTINEN)
    L["consistency"] = {s: [dict(between=[w1, w2], slope_um=float((w2 * LAHTINEN[w2][s] - w1 * LAHTINEN[w1][s]) / np.log(w2 / w1)))
                            for w1, w2 in zip(ws, ws[1:])] for s in ("MS", "SA")}
    for s, v in list(L["consistency"].items()):
        L["consistency"][s + "_rule_slope_um"] = float(Layer(s, 5e-3, 10.0).weight(11.6) * X_cpw(10, 6) * 10)
        print(f"  {s}: d(p w)/d ln w between neighbouring published points: " + ", ".join(f"{r['between']} {1e3 * r['slope_um']:.2f}e-3 um" for r in v)
              + f";  the rule's (and any thin edge's) slope: {1e3 * L['consistency'][s + '_rule_slope_um']:.2f}e-3 um")
    out["lahtinen"] = L

    # ---------------- the same cross-section and stack, several published methods (Wenner's c4, c10, c8 with Wenner's Table I stack)
    print("Same cross-section, same stack (eps_s 10, 3 nm, eps 10, metal 0.1 um), different methods; ppm")
    same = {}
    for cid, (a, b) in (("c4", (2.5, 4.5)), ("c10", (2.5, 22.5))):                     # the unetched ones: Martinis has no trench
        f = martinis(a, b, 0.1, 10.0, 10.0, 10.0, 3e-3)
        same[cid] = {s: dict(wenner_surface=WENNER[cid][s], wenner_area=WENNER_AREA["c3"][s] if cid == "c4" else None, martinis_formula=1e6 * float(f[s]),
                             own_bem_no_etch=1e6 * bem[cid]["level3"][s] if WENNER[cid]["d"] == 0 else None) for s in ("MS", "SA")}
        print(f"  {cid}: " + "   ".join(f"{s}: " + ", ".join(f"{k} {v:.0f}" for k, v in same[cid][s].items() if v is not None) for s in ("MS", "SA")))
    out["same_cross_section"] = same

    (HERE / "results.json").write_text(json.dumps(out, indent=1, default=float))
    print("wrote results.json")


if __name__ == "__main__":
    main()
