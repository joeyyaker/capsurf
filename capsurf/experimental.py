"""Not yet validated: derived, but checked on fewer cases than the rest of the package.  Names here may change.

    from capsurf.experimental import flux_noise
"""
from math import log, pi

from .rule import BETA


def flux_noise(dLdb_pH_per_um: float, L_pH: float, spins_per_um2: float = 5e5, r0: float = 0.05) -> float:
    """Total flux noise (rms, in micro flux quanta) of a loop from independent surface spins on both faces of the metal.

    The magnetic twin: <flux^2> = sigma m^2 / 3 * mu0 / pi * |dL/db| * [ln(0.6 / X) + ln(1 / r0)], m = Bohr magneton.
    Derived and checked against the exact field of two long strips only.  Not checked on a real loop.
    """
    mu0, mB, phi0 = 4e-7 * pi, 9.274e-24, 2.0678e-15
    X = abs(dLdb_pH_per_um) / L_pH
    square = spins_per_um2 * 1e12 * mB ** 2 / 3 * mu0 / pi * abs(dLdb_pH_per_um) * 1e-6 * log(BETA / (X * r0))
    return 1e6 * square ** 0.5 / phi0
