"""python -m capsurf LESS.csv MORE.csv --b 1.5 [--pads 1 2] [--es 11.7] [--f 5.0]

LESS.csv and MORE.csv: the Maxwell capacitance matrix of the same drawing with every metal edge moved in and out by b (um).  Plain numbers, or
Palace's terminal-C.csv.  Ground is not a row.  Conductors other than the pads are taken at 0 volt; --float lists those that float.
"""
import argparse
import sys

import numpy as np

from . import Layer, detuning_MHz, lifetime_us, participation, qubit_capacitance, slope


def read(path):
    with open(path) as fh:
        text = fh.read()
    rows = [[w for w in line.replace(",", " ").split()] for line in text.splitlines()]
    number = lambda w: w.lstrip("+-").replace(".", "", 1).replace("e", "", 1).replace("-", "").replace("+", "").isdigit()   # noqa: E731
    M = np.array([[float(w) for w in r] for r in rows if r and all(map(number, r))])
    return M[:, 1:] if M.shape[1] == M.shape[0] + 1 else M           # Palace writes the row number first


def main(argv=None):
    a = argparse.ArgumentParser(prog="capsurf", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("less"), a.add_argument("more")
    a.add_argument("--b", type=float, required=True, help="how far every edge was moved, um")
    a.add_argument("--pads", type=int, nargs="+", default=[1, 2], help="rows of the qubit's island(s), from 1")
    a.add_argument("--float", type=int, nargs="*", default=[], dest="loose", help="rows of other conductors that float")
    a.add_argument("--junction", type=float, default=0.0, help="the junction's own capacitance, in the units of the matrix; its energy then counts in the total")
    a.add_argument("--es", type=float, default=11.7, help="substrate permittivity")
    a.add_argument("--t", type=float, default=3e-3, help="layer thickness, um")
    a.add_argument("--eps", type=float, default=10.0, help="layer permittivity")
    a.add_argument("--r0", type=float, help="cut-off of the process in um; default: infinitely thin metal")
    a.add_argument("--gap", type=float, help="main gap between the pads, um; needed only if very unlike the width")
    a.add_argument("--width", type=float, help="width of the pads, um")
    a.add_argument("--cover", type=float, help="distance to a second chip above, um")
    a.add_argument("--f", type=float, default=5.0, help="qubit frequency, GHz")
    a.add_argument("--tan", type=float, help="loss tangent of the layer for these t and eps; gives a lifetime")
    k = a.parse_args(argv)
    pads, loose = [p - 1 for p in k.pads], [p - 1 for p in k.loose]
    C = [read(x) for x in (k.less, k.more)]
    tied = [j for j in range(len(C[0])) if j not in pads + loose]
    q = [qubit_capacitance(c, pads, tied) + k.junction for c in C]
    X = slope(*q, k.b)
    p = participation(X, Layer("MS", k.t, k.eps, None if k.r0 is None else -np.log(k.r0)), k.es, k.gap, k.width, k.cover)
    print(f"growth of the capacitance  {100 * X:.3f} % per um")
    print(f"metal-substrate share      {p:.3e}   ({k.t * 1e3:g} nm, permittivity {k.eps:g})")
    if k.tan:
        print(f"lifetime from it alone     {lifetime_us(k.f, [(p, k.tan)]):.0f} us at {k.f:g} GHz and loss tangent {k.tan:g}")
    print(f"100 nm over-etch           {detuning_MHz(k.f, X, 0.1):+.1f} MHz")
    return X, p


def cli():
    """The installed command.  Returns nothing: a console script passes what it returns to sys.exit, which would report failure.
    A missing file, or the two files swapped, gives one line instead of a traceback."""
    try:
        main()
    except (OSError, ValueError) as err:
        sys.exit(f"capsurf: error: {err}")


if __name__ == "__main__":
    cli()
