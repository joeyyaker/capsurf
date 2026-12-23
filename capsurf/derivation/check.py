"""Symbolic checks of the steps in Sec. II of the paper.   python capsurf/derivation/check.py"""
import math

import sympy as sp

x, d, r, th, k, e0, es, el, t, r0, R, T = sp.symbols("x delta r theta kappa epsilon_0 epsilon_s epsilon_l t r_0 R T", positive=True)

# Step 2: the field near a thin edge
psi = k * sp.sqrt(r) * sp.cos(th / 2)
lap = sp.simplify(sp.diff(r * sp.diff(psi, r), r) / r + sp.diff(psi, th, 2) / r**2)
print("2. Laplacian of kappa sqrt(r) cos(theta/2):", lap, "| on the metal (theta = pi):", psi.subs(th, sp.pi),
      "| normal field on the gap plane (theta = 0):", sp.diff(psi, th).subs(th, 0))
print("   |E| =", sp.simplify(sp.sqrt(sp.diff(psi, r) ** 2 + (sp.diff(psi, th) / r) ** 2)))

# Step 3: layer energy under the metal, per length of edge
U = sp.integrate(sp.Rational(1, 2) * el * (es * k / (2 * sp.sqrt(x)) / el) ** 2 * t, (x, r0, R))
print("3. layer under the metal:", sp.simplify(U))

# Step 4: work of moving the edge by delta (half the charge before times the potential after)
W = sp.integrate(sp.Rational(1, 2) * (e0 + es) * k / (2 * sp.sqrt(x)) * k * sp.sqrt(d - x), (x, 0, d))
print("4. work per length of edge:", sp.simplify(W), " -> dC/db per length =", sp.simplify(2 * W / d))

# Step 5: the field drops out
p_over_tX = sp.simplify(2 * U / (t * 2 * W / d))                    # p = U / (C/2), X = (dC/db) / C
print("5. p_MS / (t X) =", p_over_tX)
assert sp.simplify(p_over_tX - es**2 / (sp.pi * el * (e0 + es)) * sp.log(R / r0)) == 0

# Step 7: a square corner of a thick film
n = sp.pi / (3 * sp.pi / 2)
print("7. square corner: potential ~ r^%s, field ~ r^%s, field squared integrable: %s" % (n, n - 1, sp.integrate(r ** (2 * (n - 1)), (r, 0, 1)).is_finite))

# Step 8: why the one guessed number hardly matters (the paper's generic cells with leads: mean X = 2.11 %/um, r0 = 16.5 nm)
X, r0_ = 0.0211, 0.0165
L = math.log(0.6 / X / r0_)
print("8. the generic cells: R = 0.6/X = %.1f um, ln(R/r0) = %.2f; R wrong by 30%% moves p by %.1f%%, by a factor 2 by %.1f%%" % (0.6 / X, L, 100 * math.log(1.3) / L, 100 * math.log(2) / L))
