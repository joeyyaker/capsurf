"""Capacitance of flat metal on a thick substrate: constant charge on rectangular cells, rotated rectangles allowed, one graded mesh per rectangle.

Same physics and kernel as edgerule/plates.py (metal in the plane between vacuum and a half-space of permittivity es: potential of a uniform rectangle is
sigma / (2 pi e0 (1 + es)) * integral dA / r), but cells need not lie on one tensor grid, so that 2.5 um leads and 530 um pads can have different cells.
A conductor is a list of rectangles; rectangles of one conductor must not overlap (they may touch).

rect = (cx, cy, theta, u0, u1, v0, v1): a rectangle with local axes u (angle theta from x) and v, local bounds [u0, u1] x [v0, v1]; ``axis(x0, x1, y0, y1)`` makes an upright one.
"""
import numpy as np

E0 = 8.8541878e-3                                                                    # fF / um


def axis(x0, x1, y0, y1):
    return ((x0 + x1) / 2, (y0 + y1) / 2, 0.0, -(x1 - x0) / 2, (x1 - x0) / 2, -(y1 - y0) / 2, (y1 - y0) / 2)


def _corner(u, v):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.nan_to_num(u * np.arcsinh(v / np.abs(u))) + np.nan_to_num(v * np.arcsinh(u / np.abs(v)))


def lines(lo, hi, first, ratio, largest, sides=(True, True)):
    """nodes on [lo, hi] graded from the sides that are free edges (first cell ``first``, growth ``ratio``, capped at ``largest``); other sides start at ``largest``"""
    L = hi - lo
    def half(f):
        s, h = [0.0], f
        while s[-1] + h < L / 2:
            s.append(s[-1] + h); h = min(h * ratio, largest)
        return np.array(s)
    a = half(first if sides[0] else largest)
    b = half(first if sides[1] else largest)
    if len(a) > 1 and L - a[-1] - b[-1] < 0.4 * (a[-1] - a[-2]):                  # a sliver in the middle: drop one node
        a = a[:-1]
    return np.concatenate([lo + a, (hi - b)[::-1]])


def cells_of(rect, own, grp, first, ratio, largest, free=(True, True, True, True)):
    """cells of one rectangle. free = (u0 side, u1 side, v0 side, v1 side) are real edges to refine toward"""
    cx, cy, th, u0, u1, v0, v1 = rect
    U = lines(u0, u1, first, ratio, largest, free[:2]); V = lines(v0, v1, first, ratio, largest, free[2:])
    iu, iv = np.meshgrid(np.arange(len(U) - 1), np.arange(len(V) - 1), indexing="ij")
    iu, iv = iu.ravel(), iv.ravel()
    return np.stack([np.full(iu.shape, cx), np.full(iu.shape, cy), np.full(iu.shape, th), U[iu], U[iu + 1], V[iv], V[iv + 1],
                     np.full(iu.shape, own), np.full(iu.shape, grp)], 1)


def solve(cells, n_cond, es=11.45, block=400):
    """Maxwell capacitance matrix (fF), charge density at 1 V on each conductor in turn (fF/um^2), centres of the cells"""
    cx, cy, th, u0, u1, v0, v1, own, grp = cells.T
    c, s = np.cos(th), np.sin(th)
    X = cx + c * (u0 + u1) / 2 - s * (v0 + v1) / 2                                    # centre of the cell in the plane
    Y = cy + s * (u0 + u1) / 2 + c * (v0 + v1) / 2
    n = len(cells)
    area = (u1 - u0) * (v1 - v0)
    M = np.empty((n, n))
    for i0 in range(0, n, block):
        i1 = min(n, i0 + block)
        dx, dy = X[i0:i1, None] - cx[None], Y[i0:i1, None] - cy[None]               # target relative to the rectangle origin
        pu, pv = dx * c[None] + dy * s[None], -dx * s[None] + dy * c[None]          # target in the local frame of the source cell's rectangle
        a, b, d, e = u0[None] - pu, u1[None] - pu, v0[None] - pv, v1[None] - pv
        M[i0:i1] = (_corner(b, e) - _corner(a, e) - _corner(b, d) + _corner(a, d)) / (2 * np.pi * E0 * (1 + es))
    rhs = np.stack([(own == k) * 1.0 for k in range(n_cond)], 1)
    S = np.linalg.solve(M, rhs)
    C = np.array([(S * area[:, None])[own == k].sum(0) for k in range(n_cond)])
    return (C + C.T) / 2, S, X, Y
