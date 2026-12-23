"""One length corrects a coarse mesh.   A coarse mesh gives every capacitance too high, as if all metal were grown by one length that belongs to the mesh recipe, not to the conductor.

    length = mesh_length(coarse, fine, slope)                 once, on one simple cell: its qubit capacitance from the coarse and from a converged mesh
    better = correct(minus, plus, step, length)               every other design: two coarse solves, all metal -step and +step

Good while elements are narrower than the gaps.  Only for meshes with ONE element size along all edges: on an adaptive mesh (HFSS, Q3D) it over-corrects couplings
across narrow gaps by 5 to 8 %.  Not part of the paper's checks and not covered by its tests: check it on one design of your own
before relying on it.
"""
import numpy as np


def slope(minus, plus, step):
    """Growth of ln C per um of metal growth, from two solves with all metal -step and +step (um)."""
    return np.log(np.abs(plus) / np.abs(minus)) / (2 * step)


def mesh_length(coarse, fine, slope):
    """The length (um) by which this mesh seems to grow the metal."""
    return np.log(np.abs(coarse) / np.abs(fine)) / slope


def correct(minus, plus, step, length):
    """Capacitances of the drawn metal, freed of the mesh error.  Arrays of any shape; signs are kept."""
    return np.sign(plus) * np.sqrt(np.abs(minus) * np.abs(plus)) * np.exp(-slope(minus, plus, step) * length)
