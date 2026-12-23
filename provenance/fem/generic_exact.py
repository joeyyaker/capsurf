"""The exact field of the generic cells, and the constants the rule uses for them: the edge-rule paper's second solver, standing alone.

Thin metal on a silicon half-space, a piecewise-constant charge on a graded grid of rectangles (edgerule.plates' kernel and grid lines): each cell
of the grid is owned by pad 0, pad 1 (floating), 2 (held at 0 V: the ground plane and everything tied to it) or -1 (bare). ``solve`` gives the
capacitance across the junction of two floating pads, ``solve1`` the capacitance of one island against everything else (a grounded qubit), both
with the charge density for one unit of charge; ``edge_pieces`` reads a conductor's true edges off the grid. bem_split.py builds the grids and
splits the surface share by region; shapes_generic.py and gap_family.py use it too.

``LAYER``: the metal-substrate layer (3 nm, permittivity 10, edge length r0 = 12.8 nm for the real, recessed film), ``ES``: silicon's permittivity,
``JUNCTION``: the junction's own capacitance in fF, added to Cq as Palace counts its energy in the total.
"""
import os
import sys
from pathlib import Path

import numpy as np
import scipy.linalg

_PKG = Path(os.environ.get("EDGERULE_PKG", "."))     # the edge-rule package, if not installed
if _PKG.exists() and str(_PKG) not in sys.path:
    sys.path.insert(0, str(_PKG))
from edgerule import Layer                                   # noqa: E402
from edgerule.plates import E0, _corner, _lines              # noqa: F401  (_lines: the grid's lines, for bem_split)

JUNCTION = 2.0                                                            # fF in the junction itself
LAYER, ES = Layer("MS", 3e-3, 10.0, -np.log(12.8e-3)), 11.45


def solve(X, Y, own):
    """Capacitance between the floating pads (fF), and cells, owners, charge density for one unit of charge on each pad."""
    i, j = np.nonzero(own >= 0)
    c, o = np.c_[X[i], X[i + 1], Y[j], Y[j + 1]], own[i, j]
    x, y, area = (c[:, 0] + c[:, 1]) / 2, (c[:, 2] + c[:, 3]) / 2, (c[:, 1] - c[:, 0]) * (c[:, 3] - c[:, 2])
    M = np.empty((len(c), len(c)), order="F")
    for k in range(0, len(c), 400):
        s = slice(k, k + 400)
        a, b, d, e = c[:, 0] - x[s, None], c[:, 1] - x[s, None], c[:, 2] - y[s, None], c[:, 3] - y[s, None]
        M[s] = (_corner(b, e) - _corner(a, e) - _corner(b, d) + _corner(a, d)) / (2 * np.pi * E0 * (1 + ES))
    S = scipy.linalg.solve(M, np.stack([(o == 0) * 1.0, (o == 1) * 1.0], 1), overwrite_a=True, check_finite=False)
    C = np.array([[(S[:, q] * area)[o == p].sum() for q in (0, 1)] for p in (0, 1)])
    V = np.linalg.solve(C, [1.0, -1.0])
    return 1 / (V[0] - V[1]), c, o, S @ V


def solve1(X, Y, o_):
    """As the solver's ``solve`` for one island against the ground (a grounded qubit): its capacitance with everything else at 0 V (fF),
    cells, owners, charge density for one unit of charge on the island."""
    i, j = np.nonzero(o_ >= 0)
    c, o = np.c_[X[i], X[i + 1], Y[j], Y[j + 1]], o_[i, j]
    x, y, area = (c[:, 0] + c[:, 1]) / 2, (c[:, 2] + c[:, 3]) / 2, (c[:, 1] - c[:, 0]) * (c[:, 3] - c[:, 2])
    M = np.empty((len(c), len(c)), order="F")
    for k in range(0, len(c), 400):
        s = slice(k, k + 400)
        a, b, d, e = c[:, 0] - x[s, None], c[:, 1] - x[s, None], c[:, 2] - y[s, None], c[:, 3] - y[s, None]
        M[s] = (_corner(b, e) - _corner(a, e) - _corner(b, d) + _corner(a, d)) / (2 * np.pi * E0 * (1 + ES))
    S = scipy.linalg.solve(M, (o == 0) * 1.0, overwrite_a=True, check_finite=False)
    C = float((S * area)[o == 0].sum())
    return C, c, o, S / C


def edge_pieces(X, Y, own, k):
    """The true edges of conductor k, read off the grid.  The outer frame is none."""
    me, out = own == k, []
    for flip in (False, True):
        m, at, along = (me.T, Y, X) if flip else (me, X, Y)
        for a, j in zip(*np.nonzero(m[1:] != m[:-1])):
            if out and out[-1][0] == flip and out[-1][1] == at[a + 1] and out[-1][3] == along[j]:
                out[-1][3] = along[j + 1]
            else:
                out.append([flip, at[a + 1], along[j], along[j + 1]])
    return out
