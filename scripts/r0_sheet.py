"""The cut-off r0 of a thin layer under the edge of a sheet without thickness (Sec. II C, inner length).   python r0_sheet.py

A sheet on x < 0, y = 0, edge at the origin; near it |E|^2 = kappa^2 / 4r and E_y^2 = |E|^2 sin^2(theta/2).  The energy in a layer -t < y < 0 under the
metal, integrated with this unperturbed field out to L >> t, is written (t kappa^2 / 4) ln(L / r0).  Closed forms: r0 = t / 2e with the full field,
r0 = t / (sqrt(2) e) with the normal component alone (the one the surface charge sees).  Prints both from a numerical integral.
"""
import numpy as np
from scipy.integrate import dblquad

L, t = 1.0, 1e-3
full = dblquad(lambda x, y: 1 / (4 * np.hypot(x, y)), -t, 0, lambda y: -L, lambda y: 0, epsabs=1e-12, epsrel=1e-10)[0]
normal = dblquad(lambda x, y: np.sin(np.arctan2(y, x) / 2) ** 2 / (4 * np.hypot(x, y)), -t, 0, lambda y: -L, lambda y: 0, epsabs=1e-12, epsrel=1e-10)[0]
for name, v, closed in (("full field", full, t / (2 * np.e)), ("normal component", normal, t / (np.sqrt(2) * np.e))):
    r0 = L * np.exp(-v / (t / 4))
    print(f"{name:17s} r0 / t = {r0 / t:.5f}   closed form {closed / t:.5f}   ratio {r0 / closed:.6f}")
