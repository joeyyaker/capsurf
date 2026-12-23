"""P5: top of the metal (MA) for real edge profiles.  Side wall vertical or 75 degrees, top corners sharp or rounded to 20 nm, film 0.1 or 0.2 um.
    VECLIB_MAXIMUM_THREADS=2 nice -n 8 python -u docs/ideas/edge_rule/p5/sweep.py      (about 25 minutes, 4 GB)
Writes results.json next to this file (resumes: finished cases are kept).

Same strips, layers and convention as part A (../added/run_A.py): gaps 10, 30, 90 um x widths 60, 150, 400 um, silicon 11.45, layers 3 nm of eps 10, the last
3 nm at every sharp corner left out.  Production at mesh level 3 (part A's).  Parts:
  cases      8 profiles x 9 geometries, level 3: X, direct MS, SA, MA split into top / top corners / side walls (and the walls' lowest 20 nm), c per interface
  check_A    the vertical, sharp profiles against part A's results_A_level3.json (same mesh template: must agree to round-off)
  mesh       gap 30, width 150, all 8 profiles at levels 1, 2, 3, 4
  skip       gap 30, width 150, all 8 profiles, corner cut 1.5 and 6 nm (re-meshed, node exactly at the cut), and the cut only at the triple points
  exponents  field exponent at the triple point and at a sharp top corner, from the two-media corner equation
"""
import json, sys, time
from itertools import product
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[3]))
import profile_bem as pb                                                             # noqa: E402
from edgerule import Layer, process_constant                                        # noqa: E402
from edgerule.rule import reach                                                      # noqa: E402

ES, T_LAYER, EPS_L, SKIP = 11.45, 3e-3, 10.0, 3e-3
GAPS, WIDTHS = (10, 30, 90), (60, 150, 400)
TABLE_GEOMS = ((10, 400), (30, 150), (90, 60))                                       # the three in P5.md's table: gap/width 1/40, 1/5, 3/2
PROFILES = [dict(alpha=al, rc=rc, T=T) for T, al, rc in product((0.1, 0.2), (90.0, 75.0), (0.0, 0.02))]
LEVEL = 3
OUT = HERE / "results.json"


def tag(p):
    return f"T{p['T']}_a{p['alpha']:g}_r{1e3 * p['rc']:g}nm"


def weight(where):
    return Layer(where, T_LAYER, EPS_L).weight(ES)


def case(gap, width, prof, level=LEVEL, skip=SKIP):
    s0, X = pb.lnC_slope(gap / 2, width, prof["T"], prof["alpha"], prof["rc"], ES, level, skip=skip)
    sh = pb.shares(s0, T_LAYER, EPS_L, skip)
    sh_tr = pb.shares(s0, T_LAYER, EPS_L, skip, cut="triple")
    row = dict(gap=gap, width=width, **prof, level=level, skip_nm=skip * 1e3, n=int(s0["n"]), C=s0["C"], X=X, direct=sh,
               direct_cut_triple_only={k: sh_tr[k] for k in ("MS", "MA", "MA_top", "MA_corner", "MA_wall", "SA")})
    row["R_default"], row["R_capped"] = float(reach(X)), float(reach(X, gap, width))
    for t, kw in (("default", {}), ("capped", dict(gap=gap, width=width))):
        R = float(reach(X, **kw))
        c = {k: float(process_constant(sh[k], X, Layer(k, T_LAYER, EPS_L), ES, **kw)) for k in ("MS", "MA", "SA")}
        # MA split into constants: c_MA = c_top + c_corner + c_wall, with the logarithm on the top face (the walls and corners are local)
        W = weight("MA") * X
        c.update(MA_top=sh["MA_top"] / W - np.log(R), MA_corner=sh["MA_corner"] / W, MA_wall=sh["MA_wall"] / W, MA_foot=sh["MA_foot"] / W)
        row["c_" + t] = c
    return row


def corner_exponent(theta_air, es=ES):
    """potential ~ r^nu at a metal corner whose vacuum wedge has angle theta_air and whose other side is the silicon half-plane:
    es tan(nu theta_air) + tan(nu pi) = 0, smallest root.  Field ~ r^(nu - 1), charge^2 ~ r^(2 nu - 2)."""
    f = lambda nu: es * np.sin(nu * theta_air) * np.cos(nu * np.pi) + np.sin(nu * np.pi) * np.cos(nu * theta_air)
    return brentq(f, 0.3, 0.999)


def load():
    return json.loads(OUT.read_text()) if OUT.exists() else {}


def save(res):
    OUT.write_text(json.dumps(res, indent=1, default=float))


def run():
    res = load()
    res.setdefault("setup", dict(es=ES, layer_t_um=T_LAYER, layer_eps=EPS_L, skip_um=SKIP, level=LEVEL, profiles=PROFILES, gaps=GAPS, widths=WIDTHS,
                                 table_geometries=TABLE_GEOMS, rc_ref_um=0.02, foot_um=0.02,
                                 note="gap = distance between the strips at the substrate, width = footprint; X: all edges translated; R capped = min(0.6/X, g w/sqrt(g^2+w^2))"))
    res.setdefault("exponents", {})
    for name, th in (("triple_vertical", np.pi / 2), ("triple_75deg", np.radians(105))):
        nu = corner_exponent(th)
        res["exponents"][name] = dict(nu=nu, field_exponent=nu - 1, charge2_exponent=2 * nu - 2)
    res["exponents"]["top_sharp_vertical"] = dict(nu=2 / 3, field_exponent=-1 / 3, charge2_exponent=-2 / 3)
    res["exponents"]["top_sharp_75deg"] = dict(nu=180 / 255, field_exponent=180 / 255 - 1, charge2_exponent=2 * 180 / 255 - 2)
    save(res)

    rows = res.setdefault("cases", [])
    done = {(r["gap"], r["width"], tag(r)) for r in rows}
    for prof in PROFILES:
        for g in GAPS:
            for w in WIDTHS:
                if (g, w, tag(prof)) in done:
                    continue
                t0 = time.time()
                r = case(g, w, prof)
                rows.append(r); save(res)
                d, c = r["direct"], r["c_capped"]
                print(f"{tag(prof):22s} gap {g:3d} width {w:3d}: X {r['X']:.5f} MS {d['MS']:.4e} SA {d['SA']:.4e} MA {d['MA']:.4e} "
                      f"(top {d['MA_top']/d['MA']:.3f} corner {d['MA_corner']/d['MA']:.3f} wall {d['MA_wall']/d['MA']:.3f})  c MS {c['MS']:.3f} MA {c['MA']:.3f} SA {c['SA']:.3f} [{time.time() - t0:.0f}s]", flush=True)

    # part A check: vertical, sharp, level 3
    A3 = json.loads((HERE.parent / "added" / "results_A_level3.json").read_text())
    worst = 0.0
    for r in rows:
        if r["alpha"] == 90 and r["rc"] == 0:
            a = [x for x in A3 if (x["gap"], x["width"], x["T"]) == (r["gap"], r["width"], r["T"])][0]
            for k in ("MS", "MA", "SA"):
                worst = max(worst, abs(r["direct"][k] / a["direct"][k] - 1))
            worst = max(worst, abs(r["X"] / a["X"] - 1))
    res["check_A"] = dict(max_relative_difference=worst, cases=sum(1 for r in rows if r["alpha"] == 90 and r["rc"] == 0))
    print("check against part A level 3, max relative difference:", worst, flush=True)
    save(res)

    # mesh
    mesh = res.setdefault("mesh", [])
    mdone = {(m["level"], tag(m)) for m in mesh}
    for prof in PROFILES:
        for lev in (1, 2, 4):
            if (lev, tag(prof)) in mdone:
                continue
            t0 = time.time()
            r = case(30, 150, prof, lev)
            mesh.append({k: r[k] for k in ("gap", "width", "T", "alpha", "rc", "level", "n", "X", "direct", "c_capped")}); save(res)
            print(f"mesh {tag(prof)} level {lev}: n {r['n']} MA {r['direct']['MA']:.5e} c_MA {r['c_capped']['MA']:.4f} [{time.time() - t0:.0f}s]", flush=True)

    # corner cut
    sk = res.setdefault("skip", [])
    sdone = {(s["skip_nm"], tag(s)) for s in sk}
    for prof in PROFILES:
        for s_nm in (1.5, 6.0):
            if (s_nm, tag(prof)) in sdone:
                continue
            r = case(30, 150, prof, LEVEL, s_nm * 1e-3)
            sk.append({k: r[k] for k in ("gap", "width", "T", "alpha", "rc", "level", "skip_nm", "X", "direct", "c_capped")}); save(res)
            print(f"skip {s_nm} nm {tag(prof)}: c MS {r['c_capped']['MS']:.3f} MA {r['c_capped']['MA']:.3f} SA {r['c_capped']['SA']:.3f}", flush=True)
    save(res)


if __name__ == "__main__":
    run()
