"""Two-media 2D boundary elements for thick strips on a dielectric half-space (extends ../thick_metal/bem.py).

Geometry (um): odd-mode strip pair.  Strip x in [a, a+w], y in [0, T], its mirror in x = 0 at -V.  Silicon (eps_s) for y < 0, vacuum for y > 0.
So the gap between the two strips is 2a.  The bare silicon surface y = 0 (gap and outside) carries POLARISATION charge.

Formulation (everything in vacuum Green's functions, eps_0 = 1, total = free + bound charge sigma_t):
  conductor panels (all four faces of the strip):  potential = V = 1
  dielectric panels (y = 0, x in (0, a) and x > a + w):  sigma_t = 2 (eps_s - 1) / (eps_s + 1) * E_y(principal value)   [continuity of D_normal]
Free charge on the strip: sigma_f = eps_s sigma_t on the face that touches silicon (bottom), sigma_f = sigma_t on faces in vacuum.
C is the charge of one strip for V = 1 (the capacitance of the pair is C / 2; irrelevant for d ln C / db).

Shares (first order in the layer thickness t, unperturbed field, = film_thickness.py's definitions), with the last `skip` around each corner left out:
  MS = (t / eps_l) * integral over the bottom of sigma_f^2 / C          (layer between metal and silicon)
  MA = (t / eps_l) * integral over top and both sides of sigma_f^2 / C  (layer on the metal in vacuum)
  SA = t * integral over the bare silicon surface of (eps_l E_t^2 + D_n^2 / eps_l) / C
Panels are graded toward every corner by a geometric law, with a node exactly `skip` from each corner.  Level L halves every panel size L times
(first panel, growth ratio and cap together).  The mesh is a template of fractions of each face, so that the geometry moved by +-d has the same topology
and X = d ln C / db is a smooth difference.
"""
import numpy as np

PI2 = 2 * np.pi
SEGS = ("bottom", "outer", "top", "inner", "gap", "far")
METAL = ("bottom", "outer", "top", "inner")


# ----------------------------------------------------------------------------------------------------------------- mesh
def half_nodes(Lh, h0, r, hmax, Dnear):
    """increasing nodes from the corner (d = 0) up to Lh; sizes grow by r, capped at hmax while d < Dnear"""
    d, h = [0.0], h0
    while d[-1] < Lh * (1 - 1e-12):
        d.append(d[-1] + h)
        h *= r
        if d[-1] < Dnear:
            h = min(h, hmax)
    if d[-1] > Lh:
        d[-1] = Lh
    if len(d) > 2 and d[-1] - d[-2] < 0.4 * (d[-2] - d[-3]):         # last panel too short: merge it into its neighbour
        d.pop(-2)
    return np.array(d)


def template(a, w, T, level=0, skip=3e-3, r0=0.15, m0=8, ncap=12, lfar=8.0):
    """{seg: (fractions of the face, panel near-corner distance (um) at the nominal geometry)}, plus the far end x of the outside surface"""
    eps = r0 / 2 ** level
    r, m = 1 + eps, m0 * 2 ** level
    h0 = skip * eps / (r ** m - 1)                       # m panels fill exactly [0, skip]
    Lc = min(2 * a, w)
    hmax, Dnear = Lc / (ncap * 2 ** level), 1.5 * Lc
    L = dict(bottom=w, outer=T, top=w, inner=T, gap=a, far=lfar * (2 * a + w))
    tpl = {}
    for s in SEGS:
        if s in ("gap", "far"):
            d = half_nodes(L[s], h0, r, hmax, Dnear)
            near = d[:-1].copy()
        else:
            d = half_nodes(L[s] / 2, h0, r, hmax, Dnear)
            d = np.concatenate([d, L[s] - d[::-1][1:]])
            near = np.minimum(d[:-1], L[s] - d[1:])
        tpl[s] = (d / L[s], near)
    return tpl


def build(tpl, a, w, T, xfar):
    """panel arrays for geometry (a, w, T): A, B (n, 2), segment label per panel"""
    corners = dict(bottom=((a, 0), (a + w, 0)), outer=((a + w, 0), (a + w, T)), top=((a + w, T), (a, T)), inner=((a, T), (a, 0)),
                   gap=((a, 0), (0, 0)), far=((a + w, 0), (xfar, 0)))
    A, B, lab = [], [], []
    for s in SEGS:
        p, q = np.array(corners[s][0], float), np.array(corners[s][1], float)
        f = tpl[s][0]
        pts = p[None, :] + f[:, None] * (q - p)[None, :]
        A.append(pts[:-1]); B.append(pts[1:]); lab += [s] * (len(f) - 1)
    return np.vstack(A), np.vstack(B), np.array(lab)


# --------------------------------------------------------------------------------------------------------------- kernels
def kernels(pts, A, B, which=("pot", "Ex", "Ey")):
    """potential and field of a unit-density straight panel at the points pts (m, 2); principal value on the panel itself.  Arrays (m, n)."""
    d = B - A
    L = np.hypot(d[:, 0], d[:, 1]); tx, ty = d[:, 0] / L, d[:, 1] / L; nx, ny = -ty, tx
    rx, ry = pts[:, 0:1] - A[None, :, 0], pts[:, 1:2] - A[None, :, 1]
    s0 = rx * tx[None, :] + ry * ty[None, :]
    h = rx * nx[None, :] + ry * ny[None, :]
    ah = np.abs(h)
    out = {}
    with np.errstate(divide="ignore", invalid="ignore"):
        if "pot" in which:
            def F(u):
                r2 = u * u + h * h
                lg = np.where(r2 > 0, np.log(np.where(r2 > 0, r2, 1.0)), 0.0)
                return 0.5 * u * lg - u + ah * np.arctan2(u, ah)
            out["pot"] = -(F(L[None, :] - s0) - F(-s0)) / PI2
        if "Ex" in which or "Ey" in which:
            Tt = 0.5 * np.log((s0 * s0 + h * h) / ((s0 - L[None, :]) ** 2 + h * h))
            N = np.sign(h) * (np.arctan2(L[None, :] - s0, ah) + np.arctan2(s0, ah))
            if "Ex" in which:
                out["Ex"] = (Tt * tx[None, :] + N * nx[None, :]) / PI2
            if "Ey" in which:
                out["Ey"] = (Tt * ty[None, :] + N * ny[None, :]) / PI2
    return out


def odd(pts, A, B, which):
    """kernels with the odd mirror image in x = 0 (source of the opposite sign)"""
    k1, k2 = kernels(pts, A, B, which), kernels(pts * np.array([-1.0, 1.0]), A, B, which)
    out = {}
    if "pot" in which: out["pot"] = k1["pot"] - k2["pot"]
    if "Ey" in which: out["Ey"] = k1["Ey"] - k2["Ey"]
    if "Ex" in which: out["Ex"] = k1["Ex"] + k2["Ex"]
    return out


# ------------------------------------------------------------------------------------------------------------------ solve
def solve(a, w, T, es=11.45, level=0, tpl=None, xfar=None, block=500, **kw):
    """charges for V = 1.  Returns a dict with panels, sigma_t, C and everything the shares need"""
    if tpl is None:
        tpl = template(a, w, T, level, **kw)
        xfar = a + w + (8.0 if "lfar" not in kw else kw["lfar"]) * (2 * a + w)
    A, B, lab = build(tpl, a, w, T, xfar)
    n = len(lab)
    M = (A + B) / 2
    L = np.hypot(*(B - A).T)
    ismetal = np.isin(lab, METAL)
    cd = 2 * (es - 1) / (es + 1)
    G = np.empty((n, n))
    for i0 in range(0, n, block):
        i1 = min(n, i0 + block)
        rows = np.arange(i0, i1)
        kk = odd(M[i0:i1], A, B, ("pot", "Ey"))
        blk = np.where(ismetal[rows][:, None], kk["pot"], -cd * kk["Ey"])
        d = ~ismetal[rows]
        blk[np.where(d)[0], rows[d]] += 1.0
        G[i0:i1] = blk
    rhs = np.where(ismetal, 1.0, 0.0)
    sig = np.linalg.solve(G, rhs)
    free = np.where(lab == "bottom", es * sig, sig)
    C = float((free * L)[ismetal].sum())
    return dict(a=a, w=w, T=T, es=es, A=A, B=B, M=M, L=L, lab=lab, sig=sig, free=free, C=C, tpl=tpl, xfar=xfar, n=n, near=np.concatenate([tpl[s][1] for s in SEGS]))


def fields_on_surface(sol):
    """E_x (tangential), E_y (principal value) and D_n at the midpoints of the dielectric panels (bare silicon surface)"""
    d = np.isin(sol["lab"], ("gap", "far"))
    kk = odd(sol["M"][d], sol["A"], sol["B"], ("Ex", "Ey"))
    Ex, Ey = kk["Ex"] @ sol["sig"], kk["Ey"] @ sol["sig"]
    Dn = Ey + sol["sig"][d] / 2
    return d, Ex, Ey, Dn


def shares(sol, t=3e-3, eps_l=10.0, skip=3e-3, parts=False):
    """MS, MA, SA direct shares.  A panel counts if its distance from the nearest corner is at least ``skip`` (equal to the mesh's skip: nodes align)"""
    lab, L, free, C = sol["lab"], sol["L"], sol["free"], sol["C"]
    use = sol["near"] >= skip * (1 - 1e-6)
    if skip < 3e-3 * 0.9999 and False:
        pass
    out = {}
    out["MS"] = t / eps_l * (free[(lab == "bottom") & use] ** 2 * L[(lab == "bottom") & use]).sum() / C
    top, side = (lab == "top") & use, np.isin(lab, ("outer", "inner")) & use
    out["MA_top"] = t / eps_l * (free[top] ** 2 * L[top]).sum() / C
    out["MA_side"] = t / eps_l * (free[side] ** 2 * L[side]).sum() / C
    out["MA"] = out["MA_top"] + out["MA_side"]
    d, Ex, Ey, Dn = fields_on_surface(sol)
    u = use[d]
    Ld = L[d]
    out["SA_t"] = t * eps_l * (Ex[u] ** 2 * Ld[u]).sum() / C
    out["SA_n"] = t / eps_l * (Dn[u] ** 2 * Ld[u]).sum() / C
    out["SA"] = out["SA_t"] + out["SA_n"]
    return out


def lnC_slope(a, w, T, es=11.45, level=0, d=0.02, tpl=None, xfar=None, **kw):
    """X = d ln C / db for all edges moved out by b: the strip grows from [a, a + w] to [a - b, a + w + b].  Same mesh topology for the three solves."""
    s0 = solve(a, w, T, es, level, tpl, xfar, **kw)
    sp = solve(a - d, w + 2 * d, T, es, level, s0["tpl"], s0["xfar"])
    sm = solve(a + d, w - 2 * d, T, es, level, s0["tpl"], s0["xfar"])
    return s0, np.log(sp["C"] / sm["C"]) / (2 * d)
