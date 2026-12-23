"""Checks of bem2.py before any result is used.   VECLIB_MAXIMUM_THREADS=6 nice -n 8 python docs/ideas/edge_rule/added/validate_A.py   (about 2 minutes)

1. interface relation: polarisation charge of a line charge above a half-space, against the image result (unit test of the sign and factor)
2. coplanar strips (T = 1 nm) against the conformal map: Q = (1 + eps_s) K(k')/K(k), k = a/(a + w); and the charge density against the exact edge law
3. homogeneous medium (eps_s = 1), thick film: all-face moved-wall identity and the share, against ../thick_metal/results.txt (bem.py, an older code)
4. exact moved-wall form on the TOP face with silicon: t/eps_l dlnC/dT against the direct integral over the top
5. convergence: panel sizes halved three times (level 0 to 3)
6. the draft's own FEM constants (edgerule/examples/film_thickness.json) for the same strips
Writes validate_A.json.
"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.special import ellipk

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[3]))
import bem2
from edgerule import Layer, participation, process_constant

K = lambda k: ellipk(k * k)
Kp = lambda k: ellipk(1 - k * k)
ONLY = set(sys.argv[1:])
run = lambda k: not ONLY or k in ONLY                                        # noqa: E731
out = json.loads((HERE / "validate_A.json").read_text()) if (HERE / "validate_A.json").exists() else {}

# 1 ------------------------------------------------------------------------------------------------------------
if run("1"):
    es = 11.45; cd = 2 * (es - 1) / (es + 1); h = 3.0
    res = []
    for npts in (60, 120, 240):
        g = np.geomspace(0.02, 3000, npts); x = np.concatenate([-g[::-1], [0.0], g])
        A = np.stack([x[:-1], np.zeros(len(x) - 1)], 1); B = np.stack([x[1:], np.zeros(len(x) - 1)], 1); M = (A + B) / 2
        kk = bem2.kernels(M, A, B, ("Ey",)); Eext = -(1 / (2 * np.pi)) * h / (M[:, 0] ** 2 + h ** 2)
        sig = np.linalg.solve(np.eye(len(M)) - cd * kk["Ey"], cd * Eext)
        ex = -(es - 1) / (es + 1) * h / (np.pi * (M[:, 0] ** 2 + h ** 2)); L = np.hypot(*(B - A).T)
        res.append(dict(panels=len(M), max_rel_err=float(np.max(np.abs(sig - ex)) / np.abs(ex).max()), total=float((sig * L).sum()), exact_total=float(-(es - 1) / (es + 1))))
    out["line_charge"] = res
    print("1 line charge above a half-space:", res[-1])

# 2 ------------------------------------------------------------------------------------------------------------
if run("2"):
    es = 11.45; T = 1e-3
    res = []
    for a, w in ((5, 60), (15, 150), (45, 400)):
        exact = (1 + es) * Kp(a / (a + w)) / K(a / (a + w))
        row = dict(a=a, w=w, exact=float(exact), levels=[])
        for lev in (0, 1, 2):
            s = bem2.solve(a, w, T, es, lev, skip=T / 10)
            # charge density on the top face 0.3 to 3 um from the edge against the exact edge law q(x) = b / (K(k) sqrt((x^2 - a^2)(b^2 - x^2))) per face
            b = a + w; k = a / b
            top = s["lab"] == "top"; xm = s["M"][top, 0]; q = s["sig"][top]
            ok = (xm - a > 0.3) & (xm - a < 3.0) | (b - xm > 0.3) & (b - xm < 3.0) | (np.abs(xm - (a + b) / 2) < 5)
            qe = b / (K(k) * np.sqrt((xm ** 2 - a ** 2) * (b ** 2 - xm ** 2)))
            row["levels"].append(dict(level=lev, n=int(s["n"]), Q=s["C"], rel=float(s["C"] / exact - 1), density_rel_max=float(np.max(np.abs(q[ok] / qe[ok] - 1)))))
        out_row = row; res.append(out_row)
        print(f"2 strips a={a} w={w}: " + "  ".join(f"L{r['level']} n={r['n']} Q rel {r['rel']:+.1e}, density within {r['density_rel_max']:.1e}" for r in row["levels"]))
    out["cps"] = res

# 3 ------------------------------------------------------------------------------------------------------------
if run("3"):
    sys.path.insert(0, str(HERE.parent / "thick_metal"))
    import bem as bem_old
    T0 = 0.2; res = []
    for g, w in ((10, 60), (30, 150), (90, 150), (30, 400)):
        r_old = bem_old.solve(g / 2, w, T0, None); exact_old = r_old["s2"] / r_old["C"]
        d = 2e-3
        up, dn = bem_old.solve(g / 2 - d, w + 2 * d, T0 + 2 * d, None), bem_old.solve(g / 2 + d, w - 2 * d, T0 - 2 * d, None)
        grow_old = (up["C"] - dn["C"]) / (2 * d) / r_old["C"]
        s = bem2.solve(g / 2, w, T0, 1.0, 2)
        sh = bem2.shares(s, t=1.0, eps_l=1.0, skip=0.0)               # skip 0: every panel
        tot = sh["MS"] + sh["MA"]
        sp, sm = bem2.solve(g / 2 - d, w + 2 * d, T0 + 2 * d, 1.0, 2, s["tpl"], s["xfar"]), bem2.solve(g / 2 + d, w - 2 * d, T0 - 2 * d, 1.0, 2, s["tpl"], s["xfar"])
        grow = (sp["C"] - sm["C"]) / (2 * d) / s["C"]
        res.append(dict(gap=g, width=w, exact_old=exact_old, exact_new=tot, grown_old=grow_old, grown_new=float(grow), ratio_exact=tot / exact_old, ratio_grown_over_exact=float(grow / tot)))
        print(f"3 homogeneous gap {g} width {w}: share new {tot:.5f} old {exact_old:.5f} ({tot / exact_old:.4f}); all faces moved {grow:.5f} ({grow / tot:.4f}); old code {grow_old:.5f}")
    out["homogeneous"] = res

# 4 ------------------------------------------------------------------------------------------------------------
if run("4"):
    # The identity holds for the continuum.  The finite difference of C in T is a tiny effect (T is 0.1 % of the width) on a C that has a discretisation error
    # of a similar size, so it converges slowly with the mesh: shown by level at T = 0.2 and by T (a thicker film makes the effect larger than the error).
    es = 11.45; res = []
    cases = [(30, 150, 0.2, lev) for lev in (0, 1, 2, 3)] + [(30, 150, 1.6, 2), (30, 150, 6.4, 2), (10, 60, 6.4, 2), (90, 400, 6.4, 2)]
    for (g, w, T0, lev) in cases:
        s = bem2.solve(g / 2, w, T0, es, lev)
        top = s["lab"] == "top"
        direct = (s["free"][top] ** 2 * s["L"][top]).sum() / s["C"]                    # (1/eps_a) * integral sigma^2 / C, eps_a = 1, V = 1, layer t / eps_l left out
        d = T0 * 5e-3
        sp, sm = bem2.solve(g / 2, w, T0 + d, es, lev, s["tpl"], s["xfar"]), bem2.solve(g / 2, w, T0 - d, es, lev, s["tpl"], s["xfar"])
        moved = (sp["C"] - sm["C"]) / (2 * d) / s["C"]
        res.append(dict(gap=g, width=w, T=T0, level=lev, d=d, direct=float(direct), moved_wall=float(moved), ratio=float(moved / direct)))
        print(f"4 top face moved: gap {g} width {w} T {T0} level {lev}: dlnC/dT {moved:.5f} against direct {direct:.5f}: ratio {moved / direct:.4f}", flush=True)
    if res:
        out["top_face_identity"] = res

# 5 ------------------------------------------------------------------------------------------------------------
if run("5"):
    res = []
    for (g, w, T0) in ((30, 150, 0.2), (10, 60, 0.1)):
        rows = []
        for lev in (0, 1, 2, 3):
            s0, X = bem2.lnC_slope(g / 2, w, T0, es, lev, d=0.02)
            sh = bem2.shares(s0)
            rows.append(dict(level=lev, n=int(s0["n"]), C=s0["C"], X=float(X), **{k: float(v) for k, v in sh.items()}))
            print(f"5 gap {g} width {w} T {T0} level {lev} n={s0['n']}: C {s0['C']:.6f} X {X:.6f} MS {sh['MS']:.5e} MA {sh['MA']:.5e} SA {sh['SA']:.5e}", flush=True)
        res.append(dict(gap=g, width=w, T=T0, levels=rows))
    out["convergence"] = res

    # 5b step in the finite difference
    res = []
    for d in (0.005, 0.02, 0.08):
        s0, X = bem2.lnC_slope(15, 150, 0.2, es, 2, d=d)
        res.append(dict(d=d, X=float(X)))
        print(f"5b X with edge step {d} um: {X:.7f}")
    out["step"] = res

# 6 ------------------------------------------------------------------------------------------------------------
if run("6"):
    fem = {row["case"]: row for row in json.loads((HERE.parents[3] / "edgerule/examples/film_thickness.json").read_text())["constants"]}
    res = []
    for name, T0 in (("silicon, film 0.1", 0.1), ("silicon, film 0.2", 0.2)):
        s0, X = bem2.lnC_slope(20, 150, T0, 11.7, 3, d=0.1)
        sh = bem2.shares(s0)
        c = {k: process_constant(sh[k], X, Layer(k, 3e-3, 10.0), 11.7, gap=40, width=150) for k in ("MS", "MA", "SA")}
        res.append(dict(case=name, X=float(X), c_bem=c, c_fem=fem[name]["c"], diff={k: c[k] - fem[name]["c"][k] for k in c}))
        print(f"6 {name}: c (BEM) " + " ".join(f"{k} {v:.3f}" for k, v in c.items()) + " | c (FEM, draft) " + " ".join(f"{k} {v:.3f}" for k, v in fem[name]["c"].items()))
    out["against_fem"] = res
(HERE / "validate_A.json").write_text(json.dumps(out, indent=1, default=float))
