"""Surface loss of flat superconducting metal from how its capacitance changes when the drawing changes.

Near a metal edge the field is kappa / (2 sqrt(r)).  The same kappa^2, added up along all edges, sets two things:

    what moving the edges out by b does to the capacitance :  dC/db = pi (e0 + es) / 4  * sum of kappa^2     (at 1 volt)
    what a thin lossy layer beside the edges holds         :  t eps_eff / 8 * ln(R / r0) * sum of kappa^2

Divide one by the other and the field is gone:

    p = (t / pi) * eps_eff / (e0 + es) * X * [ ln(0.6 / X) + c ],      X = d ln C / d b

X comes from two capacitance runs.  c = ln(1 / r0) belongs to the fabrication process (film thickness, trench, layer), not to the
drawing.  Everything but the 0.6 is derived.  0.6 / X stands for R, the distance at which the edge field ends.  Against exact lines and strips it costs at
most 3 % while gap and width are within a factor of ten of each other, and up to 15 % at a factor of a hundred, always too high there.  Give ``gap`` and
``width`` in that case: the smaller of the two lengths is used.  Lengths in um, permittivities relative to vacuum, throughout.
"""
from __future__ import annotations

from dataclasses import dataclass
import warnings
from math import e, exp, log, pi

import numpy as np

BETA = 0.6
# c for films of 0.1 to 0.2 um with square edges on silicon or sapphire, 3 nm layers: capsurf/examples/film_thickness.py in the repository.  "MA" is uncertain by about 30 % of the share.
FILM = dict(MS=5.3, MA=12.7, SA=5.6)
FILM_WITH_TRENCH = dict(MS=4.0, MA=10.7, SA=5.2)                      # substrate etched 0.1 um deep beside the metal


@dataclass(frozen=True)
class Layer:
    """A lossy layer: where it lies ("MS" under the metal, "MA" on top of it, "SA" on the bare substrate), thickness in um, permittivity."""
    where: str
    t: float = 3e-3
    eps: float = 10.0
    c: float | None = None            # process constant ln(1 / r0), r0 in um; None: infinitely thin metal, r0 = t / (2 e)

    def weight(self, es: float) -> float:
        """t * eps_eff / (pi (e0 + es)).  Normal field: the displacement is continuous.  Along the bare surface: the field is."""
        eff = {"MS": es ** 2 / self.eps, "MA": 1 / self.eps, "SA": self.eps}[self.where]
        return self.t * eff / (pi * (1 + es))

    def constant(self) -> float:
        return log(2 * e / self.t) if self.c is None else self.c


def slope(less: float, more: float, b: float) -> float:
    """d ln(value) / db from two runs whose edges were moved in by b and out by b (um)."""
    return log(more / less) / (2 * b)


def qubit_capacitance(C, pads=(0, 1), tied=None) -> float:
    """Capacitance a junction between two pads sees, from a Maxwell capacitance matrix (ground left out, off-diagonals negative).

    ``tied``: conductors held at 0 volt, all others but the pads float without net charge.  Default: everything else is tied,
    right for lines and couplers that are much larger than their pad.  For a grounded qubit give one pad.
    """
    C = np.asarray(C, float)
    others = [k for k in range(len(C)) if k not in pads]
    keep = [k for k in range(len(C)) if k not in (others if tied is None else tied)]
    q = np.zeros(len(keep))
    for k, s in zip(pads, (1.0, -1.0)):
        q[keep.index(k)] = s
    return float(1 / (q @ np.linalg.solve(C[np.ix_(keep, keep)], q)))


def slope_from_frequency(f_less: float, f_more: float, b: float, junction_share: float = 1.0) -> float:
    """The same slope from two eigenmode runs of a transmon, f ~ C^(-1/2).  Good while the junction holds nearly all inductive energy:
    the geometric inductance changes too, and that part, of size 1 - junction_share, is not corrected.  Raises below 0.95."""
    if junction_share < 0.95:
        raise ValueError("the mode is not set by its junction: use the capacitance, not the frequency")
    return -2 * log(f_more / f_less) / (2 * b)


def reach(X: float, gap: float | None = None, width: float | None = None, cover: float | None = None) -> float:
    """R in um.  With the main gap and width of the metal it is capped at gap * width / sqrt(gap^2 + width^2), exact to 7 % for long strips and lines.
    Under a second chip at distance ``cover`` it is capped at 1.3 times that: chosen, not derived; 25 finite-element cases, share 4 % low to 7 % high (examples/second_chip.py)."""
    if X <= 0:
        raise ValueError("more metal must mean more capacitance: check which run is which")
    if not 1e-5 < X < 10:
        warnings.warn(f"X = {X:.3g} per um means the edge field ends at {BETA / X:.3g} um, outside any chip: "
                      "are b and the lengths in um?", stacklevel=2)
    lengths = [v for v in (gap, width) if v]
    return min([BETA / X] + ([sum(v ** -2 for v in lengths) ** -0.5] if lengths else []) + ([1.3 * cover] if cover else []))


def participation(X: float, layer: Layer, es: float = 11.7, gap: float | None = None, width: float | None = None, cover: float | None = None) -> float:
    """Share of the electric energy in the layer.  X in 1/um.  Optional, in um: gap and width of the main pads, distance to a second chip above."""
    return layer.weight(es) * X * (log(reach(X, gap, width, cover)) + layer.constant())


def refine(p_on_mesh: float, X: float, layer: Layer, seen_from: float, es: float = 11.7) -> float:
    """The share a fine mesh would give, from a coarse one.  A surface integral on a mesh sees the edge field only from some distance on, ``seen_from`` um,
    and grows without end as the mesh is refined.  What it misses is the edge law down to the cut-off, whose strength is known from X.
    ``seen_from`` is a fixed fraction of the element size at the edge: 0.107 for Palace's second-order elements (provenance/fem/mesh_cutoff.py in the repository); calibrate others once.
    Do not rescale by the mesh's total energy: where that is too high, the surface energy is too, and the share stays.
    """
    return p_on_mesh + layer.weight(es) * X * (log(seen_from) + layer.constant())


def facing_participation(G: float, t: float = 3e-3, eps: float = 10.0) -> float:
    """Layer on a metal face across a gap to another chip: G = -d ln C / d(gap), in 1/um.  Exact for the smooth facing chip.
    Add it to the "MA" share of the chip that carries the qubit as well, whose top sees the same field."""
    return t / eps * G


def process_constant(p: float, X: float, layer: Layer, es: float = 11.7, gap: float | None = None, width: float | None = None) -> float:
    """c of a process from one structure whose share p is known, by a fine solve or a paper.  It then holds for every drawing."""
    return p / (layer.weight(es) * X) - log(reach(X, gap, width))


def least_participation(radius: float, layer: Layer, es: float = 11.7) -> float:
    """No flat qubit whose island(s) fit into a circle of this radius (um) has less, to the accuracy of the rule.
    Loose.  For two pads a dedicated bound is 3 to 4 times tighter; this bound is its special case where every edge moves in proportion to its distance.

    Enlarge the drawing by a factor and C grows by that factor.  So the edges' shares of dC/db, each times its distance from the centre
    along its normal, add up to C.  No distance exceeds the radius, hence X >= 1 / radius.  A ground plane around it only raises X.
    """
    return participation(1 / radius, layer, es)


def lifetime_us(f_GHz: float, shares_and_tangents) -> float:
    """T1 from pairs (participation, loss tangent)."""
    return 1e-3 / (2 * pi * f_GHz * sum(p * tan for p, tan in shares_and_tangents))


def detuning_MHz(f_GHz: float, X: float, over_etch_um: float) -> float:
    """What the same slope costs in frequency: edges etched back by this much raise a transmon by f X b / 2."""
    return 1e3 * f_GHz * X * over_etch_um / 2


def r0_um(c: float) -> float:
    return exp(-c)
