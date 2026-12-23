"""The rule against numbers other people published.   python -m capsurf.examples.published

In: the capacitance formula of a coplanar line or of two pads, nothing else.  Out: participation.  Compared with
  Murray 2018 (arXiv 1712.05079), eqs. 21-22: two long pads, closed form
  SesQ 2026 (arXiv 2603.28524), Table I: coplanar line over a ground at depth h, a = 5, b = 30 um, 3 nm layer
  Acharya 2026 (arXiv 2606.10719): four lines with width = gap, a real film and a 100 nm trench.  ONE process constant per surface is read off
  the 60 um line; the other three lines are then predicted.
"""
import numpy as np
from scipy.special import ellipk

from capsurf import Layer, participation, process_constant, slope


def K(k):
    return ellipk(k * k)


def Kp(k):
    return ellipk(1 - k * k)


def line(a, b):
    """Capacitance of a coplanar line, centre half width a, ground from b on, up to a constant."""
    return K(a / b) / Kp(a / b)


def buried_ground(h, es):
    def C(a, b):
        k = np.tanh(np.pi * a / 2 / h) / np.tanh(np.pi * b / 2 / h)
        return line(a, b) + es * K(k) / Kp(k)
    return C


def two_pads(a, b):
    return Kp(a / b) / K(a / b)


def murray():
    a, b, es, eps, out = 10.0, 70.0, 11.45, 5.0, []
    k, d = a / b, 1e-3
    X = slope(two_pads(a + d, b - d), two_pads(a - d, b + d), d)
    for t in (1e-3, 3e-3, 1e-2):
        bracket = np.log(4 * (1 - k) / (1 + k)) - k * np.log(k) / (1 + k) + 1 - np.log(t / a)
        for where, eff in (("SA", eps), ("MS", es ** 2 / eps)):
            out.append((f"Murray {where} {t * 1e3:g} nm", participation(X, Layer(where, t, eps), es),
                        eff / (es + 1) / (2 * (1 - k) * Kp(k) * K(k)) * t / a * bracket))
    return out


def sesq():
    es, d, out = 11.9, 1e-3, []
    for h, known in ((25, 7.15503e-4), (35, 6.71921e-4), (45, 6.55110e-4), (100, 6.40298e-4)):
        C = buried_ground(h, es)
        X = slope(C(5 - d, 30 + d), C(5 + d, 30 - d), d)
        out.append((f"SesQ MS, ground {h} um below", participation(X, Layer("MS", 3e-3, es), es), known))
    return out


ACHARYA = {60: (1.59e-4, 6.0e-5, 3.1e-6), 30: (2.88e-4, 1.12e-4, 6.0e-6), 10: (7.29e-4, 2.99e-4, 1.714e-5), 3: (1.943e-3, 8.59e-4, 5.429e-5)}


def acharya():
    es, out = 11.9, []
    X = {w: slope(line(w / 2 - 1e-4, 1.5 * w + 1e-4), line(w / 2 + 1e-4, 1.5 * w - 1e-4), 1e-4) for w in ACHARYA}
    for i, (where, eps) in enumerate((("MS", 10.0), ("SA", 4.0), ("MA", 10.0))):
        c = process_constant(ACHARYA[60][i], X[60], Layer(where, 3e-3, eps), es)
        out += [(f"Acharya {where}, {w} um line", participation(X[w], Layer(where, 3e-3, eps, c), es), ACHARYA[w][i]) for w in (30, 10, 3)]
    return out


if __name__ == "__main__":
    for name, mine, known in murray() + sesq() + acharya():
        print(f"{name:30s} rule {mine:.3e}   published {known:.3e}   {100 * (mine / known - 1):+5.1f} %")
