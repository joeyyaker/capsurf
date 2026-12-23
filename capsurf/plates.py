"""A small capacitance solver for flat rectangles on a thick substrate, so that the rule can be tried with nothing else installed.

Infinitely thin metal, no second chip, no lid.  Constant charge on cells that shrink towards every edge.  Lengths in um, capacitance in fF.
metal = [[(x0, x1, y0, y1), ...], ...]: one list of rectangles per conductor; rectangles of one conductor may touch or overlap.
"""
from __future__ import annotations

import numpy as np

E0 = 8.8541878e-3                                                     # fF / um


def _corner(u, v):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.nan_to_num(u * np.arcsinh(v / np.abs(u))) + np.nan_to_num(v * np.arcsinh(u / np.abs(v)))


def _lines(marks, first, ratio, largest):
    marks = np.unique(np.round(marks, 9))
    out = [marks[:1]]
    for a, b in zip(marks[:-1], marks[1:]):
        half, s, h = (b - a) / 2, [0.0], min(first, (b - a) / 3)
        while s[-1] + h < half:
            s.append(s[-1] + h)
            h = min(h * ratio, largest)
        if len(s) > 1 and half - s[-1] < 0.6 * (s[-1] - s[-2]):
            s.pop()
        s = np.array(s + [half])
        out.append(np.concatenate([a + s[1:], (b - s)[::-1][1:]]))
    return np.concatenate(out)


def cells(metal, first, ratio, largest):
    r = np.array([x for rects in metal for x in rects], float)
    X, Y = _lines(r[:, :2].ravel(), first, ratio, largest), _lines(r[:, 2:].ravel(), first, ratio, largest)
    x, y = (X[1:] + X[:-1]) / 2, (Y[1:] + Y[:-1]) / 2
    own = -np.ones((len(x), len(y)), int)
    for k, rects in enumerate(metal):
        for a, b, c, d in rects:
            own[np.ix_((x > a) & (x < b), (y > c) & (y < d))] = k
    i, j = np.nonzero(own >= 0)
    return np.c_[X[i], X[i + 1], Y[j], Y[j + 1]], own[i, j]


def solve(metal, es=11.7, first=0.5, ratio=1.7, largest=60.0, most=9000):
    """(Maxwell capacitance matrix in fF, cells, owner of each cell, charge density at 1 V on each conductor in turn)."""
    c, own = cells(metal, first, ratio, largest)
    if len(c) > most:
        raise MemoryError(f"{len(c)} cells: raise first or ratio, or allow more with most=")
    x, y, area = (c[:, 0] + c[:, 1]) / 2, (c[:, 2] + c[:, 3]) / 2, (c[:, 1] - c[:, 0]) * (c[:, 3] - c[:, 2])
    a, b = (c[:, k][None] - x[:, None] for k in (0, 1))
    d, e = (c[:, k][None] - y[:, None] for k in (2, 3))
    M = (_corner(b, e) - _corner(a, e) - _corner(b, d) + _corner(a, d)) / (2 * np.pi * E0 * (1 + es))
    S = np.linalg.solve(M, np.stack([(own == k) * 1.0 for k in range(len(metal))], 1))
    C = np.array([(S * area[:, None])[own == k].sum(0) for k in range(len(metal))])
    return (C + C.T) / 2, c, own, S


def grow(metal, b):
    """Every edge of the metal moved outwards by b.  For a ground plane with a hole this makes the hole smaller, as it should."""
    return [[(x0 - b, x1 + b, y0 - b, y1 + b) for x0, x1, y0, y1 in rects] for rects in metal]


def _edge_distance(x, y, own, metal):
    """Distance to the nearest true edge of the same conductor.  Seams between touching rectangles do not count."""
    dist = np.full(x.shape, 1e9)
    for k, rects in enumerate(metal):
        me = own == k
        for i, (a, b, c, d) in enumerate(rects):
            for lo, hi, at, upright in ((c, d, a, 1), (c, d, b, 1), (a, b, c, 0), (a, b, d, 0)):
                left = [(lo, hi)]
                for j, (a2, b2, c2, d2) in enumerate(rects):
                    across, along = ((a2, b2), (c2, d2)) if upright else ((c2, d2), (a2, b2))
                    if j != i and across[0] - 1e-6 <= at <= across[1] + 1e-6:
                        left = [p for l, h in left for p in ((l, min(h, along[0])), (max(l, along[1]), h)) if p[1] - p[0] > 1e-6]
                u, v = (y[me], x[me]) if upright else (x[me], y[me])
                for l, h in left:
                    dist[me] = np.minimum(dist[me], np.hypot(np.clip(np.maximum(l - u, u - h), 0, None), v - at))
    return dist


def direct_participation(metal, layer, es=11.7, pads=(0, 1), first=0.03, ratio=1.9, largest=60.0, points=12, near=0.3, **kw):
    """The metal-substrate share the hard way: charge density squared over the metal, from a mesh fine enough to see the edge.

    Counted from ``near`` um off every edge on this mesh; the last part follows the known edge law, whose strength is read off between ``near`` and
    four times that.  Both must be small against every gap and width.
    Nothing here uses the rule, so the two can be compared.  Conductors other than the pads are at 0 V.
    """
    C, c, own, S = solve(metal, es, first, ratio, largest, **kw)
    C2 = C[np.ix_(pads, pads)]
    V = np.linalg.solve(C2, [1.0, -1.0])
    Cq, s = 1 / (V[0] - V[1]), S[:, list(pads)] @ V                     # one unit of charge on each pad
    return layer_share(c, own, s, 1 / (2 * Cq), metal, layer, es, near, points)


def layer_share(c, own, s, energy, metal, layer, es, near, points=12):
    """Metal-substrate share from the charge density s on the cells c, and the energy that belongs to it (fF and volts, or any one set of units)."""
    t = (np.arange(points) + 0.5) / points
    x = c[:, 0, None, None] + (c[:, 1] - c[:, 0])[:, None, None] * t[None, :, None] + 0 * t[None, None, :]
    y = c[:, 2, None, None] + (c[:, 3] - c[:, 2])[:, None, None] * t[None, None, :] + 0 * t[None, :, None]
    o = np.broadcast_to(own[:, None, None], x.shape)
    D = np.maximum(_edge_distance(x, y, o, metal), 1e-6)
    f = np.where(D.min((1, 2))[:, None, None] > 15, 1.0, D ** -0.5)     # inside a cell the charge follows the edge law
    f = f / f.mean((1, 2))[:, None, None]
    w = (s / (E0 * (1 + es))) ** 2 * (c[:, 1] - c[:, 0]) * (c[:, 3] - c[:, 2]) * E0 / 2 / energy
    inner, outer = ((w[:, None, None] * f ** 2 * (D > r)).mean((1, 2)).sum() for r in (near, 4 * near))
    integral = inner + (inner - outer) / np.log(4) * (np.log(near) + layer.constant())
    return layer.t * es ** 2 / layer.eps * integral
