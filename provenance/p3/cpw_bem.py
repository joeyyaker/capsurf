"""Coplanar waveguide (CPW) version of bem2.py: two-media 2D boundary elements for a thick centre strip between two ground planes, on a dielectric half-space.

Used in P3 only to re-solve published CPW cross-sections in the published layer model, so that a miss of the edge rule can be told apart from a difference of
solvers.  Kernels and mesh grading are bem2.py's (copied unchanged next to this file).

Geometry (um), half of it (x >= 0) with an EVEN mirror in x = 0:
  centre strip   x in [0, a],  y in [0, T],  a = w / 2,  potential V0 + 1
  ground plane   x in [c, e],  y in [0, T],  c = a + g,  e = c + Lg (finite, far away), potential V0
  substrate      y < 0, permittivity eps_s; optional trench of depth d in the gap (vertical walls under the metal edges, as Wenner 2011 Fig. S2)
V0 is solved for so that the net free charge is zero (no logarithmic term at infinity).  C = free charge of the whole centre strip for 1 V between strip and ground.

Shares (first order in the layer thickness t, field of the structure without layers: the "surface model" of Wenner 2011 and of film_thickness.py), with the
last ``skip`` around every corner left out (Wenner's 3 nm x 3 nm corner square):
  MS = t / eps_l * int over the metal bottoms of sigma_f^2 / (C V^2)           [W = C V^2 / 2 per length, so p = (t / (2 eps_l)) int sigma_f^2 / W]
  MA = t / eps_l * int over top and sides of sigma_f^2 / C
  SA = t * int over bare substrate (gap floor and trench walls) of (eps_l E_t^2 + D_n^2 / eps_l) / C
"""
import numpy as np

from bem2 import half_nodes, kernels

METAL_SUB = ("c_bottom", "g_bottom")
METAL_AIR = ("c_side", "c_top", "g_side", "g_top", "g_end")
DIEL = ("gap", "wall_c", "wall_g")


def faces(a, g, T, Lg, d=0.0):
    """[(label, p, q, corner at p, corner at q, outward normal of the substrate for dielectric faces)]"""
    c, e = a + g, a + g + Lg
    out = [("c_bottom", (0, 0), (a, 0), False, True, None), ("c_side", (a, 0), (a, T), True, True, None), ("c_top", (a, T), (0, T), True, False, None),
           ("g_side", (c, 0), (c, T), True, True, None), ("g_top", (c, T), (e, T), True, True, None), ("g_end", (e, T), (e, 0), True, True, None),
           ("g_bottom", (e, 0), (c, 0), True, True, None)]
    if d > 0:
        out += [("wall_c", (a, 0), (a, -d), True, True, (1.0, 0.0)), ("gap", (a, -d), (c, -d), True, True, (0.0, 1.0)),
                ("wall_g", (c, -d), (c, 0), True, True, (-1.0, 0.0))]
    else:
        out += [("gap", (a, 0), (c, 0), True, True, (0.0, 1.0))]
    return out


def template(a, g, T, Lg, d=0.0, level=2, skip=3e-3, r0=0.15, m0=8, ncap=12):
    """{label: (node fractions, near-corner distance of each panel)} for the nominal geometry; reused for the moved ones so that the topology is fixed."""
    eps = r0 / 2 ** level
    r, m = 1 + eps, m0 * 2 ** level
    h0 = skip * eps / (r ** m - 1)
    Lc = min(2 * a, g)
    hmax, Dnear = Lc / (ncap * 2 ** level), 1.5 * Lc
    tpl = {}
    for lab, p, q, cp, cq, _ in faces(a, g, T, Lg, d):
        L = float(np.hypot(q[0] - p[0], q[1] - p[1]))
        if cp and cq:
            s = half_nodes(L / 2, h0, r, hmax, Dnear)
            s = np.concatenate([s, L - s[::-1][1:]])
            near = np.minimum(s[:-1], L - s[1:])
        elif cp:
            s = half_nodes(L, h0, r, hmax, Dnear)
            near = s[:-1].copy()
        else:
            s = L - half_nodes(L, h0, r, hmax, Dnear)[::-1]
            near = L - s[1:]
        tpl[lab] = (s / L, near)
    return tpl


def build(tpl, a, g, T, Lg, d=0.0):
    A, B, lab, nrm, near = [], [], [], [], []
    for f, p, q, _, _, n in faces(a, g, T, Lg, d):
        p, q = np.array(p, float), np.array(q, float)
        fr = tpl[f][0]
        pts = p[None, :] + fr[:, None] * (q - p)[None, :]
        A.append(pts[:-1]); B.append(pts[1:]); lab += [f] * (len(fr) - 1)
        nrm.append(np.tile(n if n is not None else (0.0, 0.0), (len(fr) - 1, 1))); near.append(tpl[f][1])
    return np.vstack(A), np.vstack(B), np.array(lab), np.vstack(nrm), np.concatenate(near)


def even(pts, A, B, which):
    k1, k2 = kernels(pts, A, B, which), kernels(pts * np.array([-1.0, 1.0]), A, B, which)
    out = {}
    if "pot" in which: out["pot"] = k1["pot"] + k2["pot"]
    if "Ey" in which: out["Ey"] = k1["Ey"] + k2["Ey"]
    if "Ex" in which: out["Ex"] = k1["Ex"] - k2["Ex"]
    return out


def solve(w, g, T, es=10.0, d=0.0, level=2, Lg=None, tpl=None, block=600, **kw):
    a = w / 2
    Lg = Lg if Lg is not None else 25.0 * (w + 2 * g)
    if tpl is None:
        tpl = template(a, g, T, Lg, d, level, **kw)
    A, B, lab, nrm, near = build(tpl, a, g, T, Lg, d)
    n = len(lab)
    M, L = (A + B) / 2, np.hypot(*(B - A).T)
    metal = ~np.isin(lab, DIEL)
    centre = np.char.startswith(lab, "c_")
    onsub = np.isin(lab, METAL_SUB)
    cd = 2 * (es - 1) / (es + 1)
    G = np.zeros((n + 1, n + 1))
    for i0 in range(0, n, block):
        i1 = min(n, i0 + block)
        rows = np.arange(i0, i1)
        kk = even(M[i0:i1], A, B, ("pot", "Ex", "Ey"))
        En = kk["Ex"] * nrm[i0:i1, 0:1] + kk["Ey"] * nrm[i0:i1, 1:2]
        blk = np.where(metal[rows][:, None], kk["pot"], -cd * En)
        dd = ~metal[rows]
        blk[np.where(dd)[0], rows[dd]] += 1.0
        G[i0:i1, :n] = blk
        G[i0:i1, n] = np.where(metal[rows], -1.0, 0.0)            # unknown common offset V0 on both conductors
    fac = np.where(onsub, es, 1.0)
    G[n, :n] = np.where(metal, fac * L, 0.0)                     # net free charge zero
    rhs = np.zeros(n + 1)
    rhs[:n] = np.where(centre, 1.0, 0.0)
    x = np.linalg.solve(G, rhs)
    sig, V0 = x[:n], x[n]
    free = fac * sig
    C = 2 * float((free * L)[centre].sum())
    return dict(A=A, B=B, M=M, L=L, lab=lab, nrm=nrm, near=near, sig=sig, free=free, C=C, V0=V0, tpl=tpl, n=n, w=w, g=g, T=T, d=d, es=es, Lg=Lg)


def shares(sol, t=3e-3, eps_l=10.0, skip=3e-3):
    lab, L, free, C, near = sol["lab"], sol["L"], sol["free"], sol["C"], sol["near"]
    use = near >= skip * (1 - 1e-6)
    out = {}
    m = np.isin(lab, METAL_SUB) & use
    out["MS"] = 2 * t / eps_l * (free[m] ** 2 * L[m]).sum() / C           # factor 2: both halves
    m = np.isin(lab, METAL_AIR) & use
    out["MA"] = 2 * t / eps_l * (free[m] ** 2 * L[m]).sum() / C
    dd = np.isin(lab, DIEL)
    kk = even(sol["M"][dd], sol["A"], sol["B"], ("Ex", "Ey"))
    Ex, Ey = kk["Ex"] @ sol["sig"], kk["Ey"] @ sol["sig"]
    n = sol["nrm"][dd]
    En = Ex * n[:, 0] + Ey * n[:, 1] + sol["sig"][dd] / 2                # just outside, in vacuum
    Et = -Ex * n[:, 1] + Ey * n[:, 0]
    u, Ld = use[dd], L[dd]
    out["SA_t"] = 2 * t * eps_l * (Et[u] ** 2 * Ld[u]).sum() / C
    out["SA_n"] = 2 * t / eps_l * (En[u] ** 2 * Ld[u]).sum() / C
    out["SA"] = out["SA_t"] + out["SA_n"]
    return out


def lnC_slope(w, g, T, es=10.0, d=0.0, level=2, step=0.02, **kw):
    """X = d ln C / db with every metal edge moved out by b (centre wider by 2b, gap narrower by 2b; the far end of the ground fixed).  Same mesh topology."""
    s0 = solve(w, g, T, es, d, level, **kw)
    sp = solve(w + 2 * step, g - 2 * step, T, es, d, level, Lg=s0["Lg"] + step, tpl=s0["tpl"])
    sm = solve(w - 2 * step, g + 2 * step, T, es, d, level, Lg=s0["Lg"] - step, tpl=s0["tpl"])
    return s0, float(np.log(sp["C"] / sm["C"]) / (2 * step))
