"""2D boundary elements: thick strip x in [a, a+w], y in [0, T], its mirror image at -V (odd mode), a grounded cover at y = T + H (optional).
Homogeneous medium. Returns C (per length, eps = 1 units: charge for V = 1) and the integral of sigma^2 over the strip's surface."""
import numpy as np

def graded(L, n, h0):
    """n panels on [0, L], finest h0 at both ends, geometric growth"""
    m = n // 2; r = 1.0
    for _ in range(200):                       # solve h0 (r^m - 1)/(r - 1) = L/2 for r
        f = h0 * (r**m - 1) / (r - 1 + 1e-300) if r != 1 else h0 * m
        r = r * (L / 2 / f) ** (1 / m) if f > 0 else 1.1
    h = h0 * r ** np.arange(m); h *= (L / 2) / h.sum()
    e = np.concatenate([[0], np.cumsum(np.concatenate([h, h[::-1]]))]); return e

def panels(a, w, T, n_long=240, n_short=40, h0=2e-5):
    xs = a + graded(w, n_long, h0); ys = graded(T, n_short, min(h0, T / 50))
    P = []
    for i in range(len(xs) - 1): P.append(((xs[i], 0.0), (xs[i + 1], 0.0)))          # bottom
    for i in range(len(ys) - 1): P.append(((a + w, ys[i]), (a + w, ys[i + 1])))      # outer side
    for i in range(len(xs) - 1, 0, -1): P.append(((xs[i], T), (xs[i - 1], T)))       # top
    for i in range(len(ys) - 1, 0, -1): P.append(((a, ys[i]), (a, ys[i - 1])))       # inner side
    P = np.array(P); return P

def logint(p, A, B):
    """integral over the segment A-B of ln|p - r| ds, exact"""
    d = B - A; L = np.hypot(*d); t = d / L; rel = p - A
    s0 = rel @ t; h = abs(rel[0] * t[1] - rel[1] * t[0])
    def F(s):
        u = s - s0; r2 = u * u + h * h
        val = 0.5 * u * np.log(r2) - u if r2 > 0 else 0.0
        return val + (h * np.arctan(u / h) if h > 1e-300 else 0.0)
    return F(L) - F(0.0)

def solve(a, w, T, H=None, **kw):
    P = panels(a, w, T, **kw); M = (P[:, 0] + P[:, 1]) / 2; Ls = np.hypot(*(P[:, 1] - P[:, 0]).T); n = len(P)
    imgs = [(np.array([-1, 1]), 0.0, -1.0)]                          # odd mode: mirror in x = 0 with -V
    if H is not None:
        yc = T + H
        imgs += [(np.array([1, -1]), 2 * yc, -1.0), (np.array([-1, -1]), 2 * yc, +1.0)]
    G = np.zeros((n, n))
    for j in range(n):
        A, B = P[j]
        for i in range(n):
            g = logint(M[i], A, B)
            for s, sh, sign in imgs:
                g += sign * logint(M[i], A * s + [0, sh], B * s + [0, sh])
            G[i, j] = -g / (2 * np.pi)
    sig = np.linalg.solve(G, np.ones(n))
    side = np.repeat(["bottom", "outer", "top", "inner"], [kw.get("n_long", 240), kw.get("n_short", 40), kw.get("n_long", 240), kw.get("n_short", 40)])
    return dict(C=(sig * Ls).sum(), s2=(sig**2 * Ls).sum(), s2_side={k: (sig[side == k] ** 2 * Ls[side == k]).sum() for k in ("bottom", "outer", "top", "inner")})
