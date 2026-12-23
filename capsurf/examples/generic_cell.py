"""A qubit cell drawn for the paper: two pads of 150 x 400 um, 100 um apart, one coupling bar, a readout coupler and a drive line.   python -m capsurf.examples.generic_cell

In: its two capacitance matrices from Palace (terminal-C.csv as written), every metal edge moved by -1.5 and +1.5 um, ground plane included, except the
facing ends of the junction leads (the junction's 6 um gap keeps its width); the pads
are the first two conductors, every other one is held at 0 V.  The junction's own 2 fF is added to C, as Palace counts its energy in the total.
r0 = 16.5 nm is the cut-off of a 0.1 um film on a 0.1 um trench, against an exact flat-metal reference.  The paper (Sec. III B, Fig. 6) compares the rule on six such cells with
finite elements and with boundary elements; scripts/independent_reference.py reads them from data/.
"""
from pathlib import Path

import numpy as np

from capsurf import Layer, detuning_MHz, participation, qubit_capacitance, slope
from capsurf.__main__ import read

DATA = Path(__file__).parent / "data"
JUNCTION = 2.0                                                            # fF
LAYER, ES = Layer("MS", 3e-3, 10.0, -np.log(16.5e-3)), 11.45


def files(name="1_100"):
    return [DATA / f"generic_{name}_fixtips_grow{s}1.5um.csv" for s in "-+"]


def cell(name="1_100"):
    """C without the junction (fF) for edges moved in and out, X with the junction, and the rule's share under the metal."""
    C = [qubit_capacitance(read(f)) * 1e15 for f in files(name)]
    X = slope(C[0] + JUNCTION, C[1] + JUNCTION, 1.5)
    return C, X, participation(X, LAYER, ES)


if __name__ == "__main__":
    C, X, p = cell()
    print(f"one neighbour, pads 100 um apart: {C[0]:.2f} -> {C[1]:.2f} fF, {100 * X:.3f} % per um, p_MS {p:.3e}; 100 nm over-etch {detuning_MHz(5, X, .1):+.1f} MHz")
