"""P5: the two-media 2D boundary elements of ../added/bem2.py with a real edge profile: sloped side walls and rounded top corners.

Geometry (um), odd-mode strip pair on a silicon half-space (y < 0), vacuum above, mirror strip in x = 0 at -V, as in bem2.  The footprint of the strip
is x in [a, a + w] at y = 0 (so the gap 2a and the width w are measured at the substrate).  The side walls rise at the base angle ``alpha`` (degrees,
90 = vertical; 75 means the strip is a trapezoid, its top narrower by 2 T cot(alpha)).  The two top corners are rounded with radius ``rc`` (0 = sharp),
the arc tangent to the side wall and to the top.  The two bottom corners are metal-silicon-vacuum triple points and stay sharp.

Faces, in order: bottom (MS), outer wall, outer arc, top, inner arc, inner wall (all MA), gap and far (bare silicon, SA).
Moving the edges by b translates each side (wall, arc and the end of the top) by b; the mesh is a template of fractions of each face, so the three solves
for X = d ln C / db have the same topology.  With alpha = 90 and rc = 0 the template and so every number is that of bem2 (checked in sweep.py).

Corner convention: the last ``skip`` (3 nm) at every SHARP corner is left out of the shares, as in part A: at the triple points always, at the top
corners only when they are sharp.  A rounded corner has a finite field and is integrated in full.  ``near_triple`` allows the variant in which the
cut is made only at the triple points.
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "added"))
import bem2                                                                          # noqa: E402  (kernels, odd, half_nodes)

FACES = ("bottom", "outer", "arc_out", "top", "arc_in", "inner", "gap", "far")
METAL = ("bottom", "outer", "arc_out", "top", "arc_in", "inner")
WALLS, ARCS = ("outer", "inner"), ("arc_out", "arc_in")


def corners(a, w, T, alpha, rc):
    """key points of the profile: bottom corners, top corners, tangent points of the arcs, arc centres and angles"""
    al = np.radians(alpha)
    run = T / np.tan(al)                                                             # horizontal run of a wall
    wall = T / np.sin(al)                                                            # length of a sharp wall
    dt = rc * np.tan(al / 2)                                                         # corner to tangent point
    u_out = np.array([-np.cos(al), np.sin(al)])                                      # up the outer wall
    u_in = np.array([np.cos(al), np.sin(al)])                                        # up the inner wall
    B_out, B_in = np.array([a + w, 0.0]), np.array([a, 0.0])
    P_out, P_in = B_out + wall * u_out, B_in + wall * u_in                           # sharp top corners
    k = dict(B_out=B_out, B_in=B_in, P_out=P_out, P_in=P_in, run=run, wall=wall, dt=dt, al=al)
    k["Q_out_wall"], k["Q_out_top"] = P_out - dt * u_out, P_out + np.array([-dt, 0.0])
    k["Q_in_wall"], k["Q_in_top"] = P_in - dt * u_in, P_in + np.array([dt, 0.0])
    k["C_out"], k["C_in"] = np.array([P_out[0] - dt, T - rc]), np.array([P_in[0] + dt, T - rc])
    return k


def face_lengths(a, w, T, alpha, rc, xfar):
    k = corners(a, w, T, alpha, rc)
    top = k["Q_out_top"][0] - k["Q_in_top"][0]
    if top <= 0:
        raise ValueError("strip narrower than its two side walls")
    arc = rc * k["al"]
    return dict(bottom=w, outer=k["wall"] - k["dt"], arc_out=arc, top=top, arc_in=arc, inner=k["wall"] - k["dt"], gap=a, far=xfar - (a + w))


def two_sided(L, h_lo, h_hi, r, hmax, Dnear):
    """nodes on [0, L] graded from both ends, first panel h_lo at 0 and h_hi at L (bem2's mirrored half_nodes when both are equal)"""
    lo = bem2.half_nodes(L / 2, h_lo, r, hmax, Dnear)
    hi = bem2.half_nodes(L / 2, h_hi, r, hmax, Dnear)
    return np.concatenate([lo, L - hi[::-1][1:]])


def template(a, w, T, alpha=90.0, rc=0.0, level=0, skip=3e-3, r0=0.15, m0=8, ncap=12, lfar=8.0, arc_frac=0.1):
    """{face: (fractions, distance to the nearest sharp corner, distance to the nearest triple point)} and xfar.
    Sharp corners: bem2's law (m panels fill exactly [0, skip]).  Arcs: uniform panels of rc * arc_frac / 2^level; the faces next to an arc start
    with that size and grow at the same ratio."""
    eps = r0 / 2 ** level
    r, m = 1 + eps, m0 * 2 ** level
    h0 = skip * eps / (r ** m - 1)
    Lc = min(2 * a, w)
    hmax, Dnear = Lc / (ncap * 2 ** level), 1.5 * Lc
    xfar = a + w + lfar * (2 * a + w)
    L = face_lengths(a, w, T, alpha, rc, xfar)
    sharp_top = rc == 0
    h_arc = rc * arc_frac / 2 ** level if rc > 0 else None
    h_top = h0 if sharp_top else h_arc
    inf = np.inf
    tpl = {}
    for s in FACES:
        if s in ARCS:
            if rc == 0:
                continue
            n = max(4, int(np.ceil(L[s] / h_arc)))
            d = np.linspace(0, L[s], n + 1)
            tpl[s] = (d / L[s], np.full(n, inf), np.full(n, inf))
            continue
        if s in ("gap", "far"):                                                     # graded from the triple point only
            d = bem2.half_nodes(L[s], h0, r, hmax, Dnear)
            near = d[:-1].copy()
            tpl[s] = (d / L[s], near, near.copy())
            continue
        if s == "bottom":
            d = two_sided(L[s], h0, h0, r, hmax, Dnear)
            near = np.minimum(d[:-1], L[s] - d[1:])
            tpl[s] = (d / L[s], near, near.copy())
            continue
        if s == "top":
            d = two_sided(L[s], h_top, h_top, r, hmax, Dnear)
            near = np.minimum(d[:-1], L[s] - d[1:]) if sharp_top else np.full(len(d) - 1, inf)
            tpl[s] = (d / L[s], near, np.full(len(d) - 1, inf))
            continue
        # walls.  "outer" runs from its triple point up; "inner" from the top down to its triple point.  Both are built from the triple point.
        d = two_sided(L[s], h0, h_top, r, hmax, Dnear)                              # 0 = triple point
        from_triple = d[:-1]
        from_top = L[s] - d[1:]
        near = np.minimum(from_triple, from_top) if sharp_top else from_triple.copy()
        if s == "inner":                                                             # reverse: the inner wall runs downward
            d = L[s] - d[::-1]
            near, from_triple = near[::-1], from_triple[::-1]
        tpl[s] = (d / L[s], near, from_triple.copy())
    return tpl, xfar


def build(tpl, a, w, T, alpha, rc, xfar):
    """panel arrays: A, B (n, 2), face label, and for MA parts the distance (along the face) from the triple point and from the top corner"""
    k = corners(a, w, T, alpha, rc)
    top_l, top_r = (k["Q_in_top"], k["Q_out_top"])
    ends = dict(bottom=(k["B_in"], k["B_out"]), outer=(k["B_out"], k["Q_out_wall"]), top=(top_r, top_l), inner=(k["Q_in_wall"], k["B_in"]),
                gap=(k["B_in"], np.array([0.0, 0.0])), far=(k["B_out"], np.array([xfar, 0.0])))
    A, B, lab = [], [], []
    for s in FACES:
        if s not in tpl:
            continue
        f = tpl[s][0]
        if s in ARCS:
            al = k["al"]
            if s == "arc_out":                                                       # from the wall tangent point to the top tangent point, counter-clockwise
                c, ph = k["C_out"], (np.pi / 2 - al) + al * f
            else:                                                                    # from the top tangent point down to the inner wall
                c, ph = k["C_in"], np.pi / 2 + al * f
            pts = c[None, :] + rc * np.stack([np.cos(ph), np.sin(ph)], 1)
        else:
            p, q = ends[s]
            pts = p[None, :] + f[:, None] * (q - p)[None, :]
        A.append(pts[:-1]); B.append(pts[1:]); lab += [s] * (len(f) - 1)
    return np.vstack(A), np.vstack(B), np.array(lab)


def solve(a, w, T, alpha=90.0, rc=0.0, es=11.45, level=0, tpl=None, xfar=None, block=500, **kw):
    """charges for V = 1 (bem2.solve with this profile)"""
    if tpl is None:
        tpl, xfar = template(a, w, T, alpha, rc, level, **kw)
    A, B, lab = build(tpl, a, w, T, alpha, rc, xfar)
    n = len(lab)
    M = (A + B) / 2
    L = np.hypot(*(B - A).T)
    ismetal = np.isin(lab, METAL)
    cd = 2 * (es - 1) / (es + 1)
    G = np.empty((n, n))
    for i0 in range(0, n, block):
        i1 = min(n, i0 + block)
        rows = np.arange(i0, i1)
        kk = bem2.odd(M[i0:i1], A, B, ("pot", "Ey"))
        blk = np.where(ismetal[rows][:, None], kk["pot"], -cd * kk["Ey"])
        d = ~ismetal[rows]
        blk[np.where(d)[0], rows[d]] += 1.0
        G[i0:i1] = blk
    rhs = np.where(ismetal, 1.0, 0.0)
    sig = np.linalg.solve(G, rhs)
    del G
    free = np.where(lab == "bottom", es * sig, sig)
    C = float((free * L)[ismetal].sum())
    near = np.concatenate([tpl[s][1] for s in FACES if s in tpl])
    near_triple = np.concatenate([tpl[s][2] for s in FACES if s in tpl])
    return dict(a=a, w=w, T=T, alpha=alpha, rc=rc, es=es, A=A, B=B, M=M, L=L, lab=lab, sig=sig, free=free, C=C, tpl=tpl, xfar=xfar, n=n,
                near=near, near_triple=near_triple)


def shares(sol, t=3e-3, eps_l=10.0, skip=3e-3, rc_ref=0.02, foot=0.02, cut="all"):
    """MS, MA, SA direct shares (bem2.shares) and the parts of MA.
    cut = "all": leave out ``skip`` at every sharp corner (part A); "triple": only at the two triple points.
    MA parts: top (flat top beyond the corner zone), corner (the arcs, or for a sharp profile the stretch an arc of radius ``rc_ref`` would replace:
    rc_ref tan(alpha / 2) of the top and of the wall next to each top corner), wall (the rest of both side walls) and, inside wall, foot (its lowest
    ``foot`` um)."""
    lab, L, free, C = sol["lab"], sol["L"], sol["free"], sol["C"]
    near = sol["near"] if cut == "all" else sol["near_triple"]
    use = near >= skip * (1 - 1e-6)
    k = corners(sol["a"], sol["w"], sol["T"], sol["alpha"], sol["rc"])
    corner_zone = rc_ref * np.tan(k["al"] / 2)
    M = sol["M"]
    out = {}
    q = free ** 2 * L * t / eps_l / C
    out["MS"] = q[(lab == "bottom") & use].sum()
    # distance of each MA panel midpoint from the nearest top corner P (sharp) along its face, and from its triple point along the wall
    is_top, is_wall, is_arc = lab == "top", np.isin(lab, WALLS), np.isin(lab, ARCS)
    dP = np.full(len(lab), np.inf)
    dP[is_top] = np.minimum(np.abs(M[is_top, 0] - k["P_out"][0]), np.abs(M[is_top, 0] - k["P_in"][0]))
    wall_from_B = np.zeros(len(lab))
    for s, Bk, Pk in (("outer", "B_out", "P_out"), ("inner", "B_in", "P_in")):
        m = lab == s
        wall_from_B[m] = np.hypot(*(M[m] - k[Bk]).T)
        dP[m] = k["wall"] - wall_from_B[m]
    if sol["rc"] > 0:
        corner = is_arc
        top_flat, wall_flat = is_top, is_wall
    else:
        corner = (is_top | is_wall) & (dP < corner_zone)
        top_flat, wall_flat = is_top & ~corner, is_wall & ~corner
    out["MA_top"] = q[top_flat & use].sum()
    out["MA_corner"] = q[corner & use].sum()
    out["MA_wall"] = q[wall_flat & use].sum()
    out["MA_foot"] = q[wall_flat & use & (wall_from_B < foot)].sum()
    out["MA"] = out["MA_top"] + out["MA_corner"] + out["MA_wall"]
    d, Ex, Ey, Dn = surface_fields(sol)
    u = use[d]
    Ld = L[d]
    out["SA_t"] = t * eps_l * (Ex[u] ** 2 * Ld[u]).sum() / C
    out["SA_n"] = t / eps_l * (Dn[u] ** 2 * Ld[u]).sum() / C
    out["SA"] = out["SA_t"] + out["SA_n"]
    return {kk: float(v) for kk, v in out.items()}


def surface_fields(sol):
    d = np.isin(sol["lab"], ("gap", "far"))
    kk = bem2.odd(sol["M"][d], sol["A"], sol["B"], ("Ex", "Ey"))
    Ex, Ey = kk["Ex"] @ sol["sig"], kk["Ey"] @ sol["sig"]
    return d, Ex, Ey, Ey + sol["sig"][d] / 2


def lnC_slope(a, w, T, alpha=90.0, rc=0.0, es=11.45, level=0, d=0.02, **kw):
    """X = d ln C / db, every edge moved out by b (the whole side translated), same mesh topology for the three solves"""
    tpl, xfar = template(a, w, T, alpha, rc, level, **kw)
    s0 = solve(a, w, T, alpha, rc, es, level, tpl, xfar)
    Cp = solve(a - d, w + 2 * d, T, alpha, rc, es, level, tpl, xfar)["C"]
    Cm = solve(a + d, w - 2 * d, T, alpha, rc, es, level, tpl, xfar)["C"]
    return s0, float(np.log(Cp / Cm) / (2 * d))
