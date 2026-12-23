"""Surface loss from two capacitance runs (capsurf/)."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import quad

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from capsurf import (Layer, facing_participation, least_participation, participation, process_constant,     # noqa: E402
                      qubit_capacitance, reach, refine, slope, slope_from_frequency)
from capsurf.experimental import flux_noise                                                                           # noqa: E402
from capsurf.__main__ import main, read                                                                                # noqa: E402
from capsurf.examples import published                                                                                 # noqa: E402
from capsurf.plates import direct_participation, grow, solve                                                           # noqa: E402

E0 = 8.8541878e-12


def field_squared(a, b, cut, strips=True):
    """Integral of E^2 over the metal of a coplanar line (1 V) or of two strips (1 V between them), exact, in 1/um."""
    k = a / b
    A = b / published.Kp(k)
    f = lambda x: A * A / abs((x * x - a * a) * (x * x - b * b))                                                        # noqa: E731
    g = lambda u, at, way: f(at + way * np.exp(u)) * np.exp(u)                                                          # noqa: E731
    inner = quad(g, np.log(cut), np.log(a), args=(a, -1), limit=400)[0]
    outer = quad(g, np.log(cut), np.log(1e4 * b), args=(b, 1), limit=400)[0]
    return 2 * (inner + outer)


@pytest.mark.parametrize("w,g", [(2, 10), (10, 2), (10, 6), (22, 11), (5, 25), (100, 10), (10, 100), (50, 50), (400, 60)])
def test_one_edge_strength_sets_both_sides(w, g):
    """The identity itself, no logarithm's length in it: what one decade of distance adds to the loss, against dC/db."""
    a, b, d = w / 2, w / 2 + g, 1e-4 * g
    decade = (field_squared(a, b, 1e-6) - field_squared(a, b, 1e-5)) / np.log(10)
    C = 2 * published.line(a, b)                                          # in units of e0 + es
    X = slope(published.line(a - d, b + d), published.line(a + d, b - d), d)
    assert decade == pytest.approx(C * X / np.pi, rel=1e-3)


def test_published_numbers():
    for name, mine, known in published.murray():
        assert mine == pytest.approx(known, rel=0.015), name
    for name, mine, known in published.sesq():
        assert mine == pytest.approx(known, rel=0.06), name
    for name, mine, known in published.acharya():
        assert mine == pytest.approx(known, rel=0.02), name


PAIRS = {"wide, close": (500, 250, 20, 0.3, 0.04), "wide, apart": (500, 250, 70, 0.3, 0.04), "narrow": (400, 100, 40, 0.3, 0.04),
         "end on": (120, 400, 60, 0.3, 0.04), "very close": (200, 500, 5, 0.05, 0.07)}              # gap : width 1 : 100, known to be worse


@pytest.mark.parametrize("name", PAIRS)
def test_pads_against_the_direct_integral(name):
    L, W, g, near, worst = PAIRS[name]
    metal = [[(-L / 2, L / 2, g / 2, g / 2 + W)], [(-L / 2, L / 2, -g / 2 - W, -g / 2)]]
    b = min(0.5, g / 50)
    X = slope(*(qubit_capacitance(solve(grow(metal, s * b), first=min(0.5, g / 50))[0]) for s in (-1, 1)), b)
    layer = Layer("MS", c=-np.log(0.05))
    p = participation(X, layer, gap=g if name == "very close" else None)                          # 1 : 100 needs the gap, see rule.py
    assert p == pytest.approx(direct_participation(metal, layer, near=near, first=near / 10), rel=worst)
    assert X > 1 / np.hypot(L / 2, g / 2 + W) and p > least_participation(np.hypot(L / 2, g / 2 + W), layer)


def test_length_in_the_logarithm():
    """0.6 / X alone within 3 % for gap : width from 1 : 10 to 10 : 1; with gap and width within 4 % from 1 : 100 to 100 : 1.  Cut-off 13 nm."""
    for ratio in (0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100):
        w = 100 / max(1, ratio) ** 0.5
        a, b = w / 2, w / 2 + ratio * w
        d, C = 1e-4 * min(w, ratio * w), 2 * published.line(a, b)
        X = slope(published.line(a - d, b + d), published.line(a + d, b - d), d)
        step = C * X / np.pi                                                                       # exact, by the test above
        exact = field_squared(a, b, 1e-5 * min(a, b - a)) + step * np.log(1e-5 * min(a, b - a) / 0.013)
        if 0.1 <= ratio <= 10:
            assert step * np.log(reach(X) / 0.013) == pytest.approx(exact, rel=0.03)
        assert step * np.log(reach(X, ratio * w, w) / 0.013) == pytest.approx(exact, rel=0.04)


def test_enlarging_the_drawing_enlarges_the_capacitance():
    """The sum rule behind the limit: for one disc-like island the edge distance is the radius, so X R is close to 1."""
    n = 24
    y = np.linspace(-1, 1, n + 1)
    island = [[(-100 * np.sqrt(1 - m * m), 100 * np.sqrt(1 - m * m), 100 * u, 100 * v) for u, v, m in zip(y[:-1], y[1:], (y[:-1] + y[1:]) / 2)]]
    one = lambda s: solve([[tuple(s * q for q in r) for r in island[0]]], first=2.0, ratio=3)[0][0, 0]                 # noqa: E731
    assert one(1.1) / one(1.0) == pytest.approx(1.1, rel=3e-3)
    assert slope(one(0.99), one(1.01), 1.0) * 100 == pytest.approx(1.0, rel=0.02)




def test_second_chip():
    for row in json.loads((ROOT / "capsurf/examples/second_chip.json").read_text()):
        assert row["facing_rule"] == pytest.approx(row["facing"], rel=2e-3)
        assert row["over_rule"] == pytest.approx(row["over"], rel=0.10)
        if row["height_um"] >= 20:                                        # half the gap between the strips
            assert row["under_rule"] == pytest.approx(row["under"], rel=0.04)


def test_disk():
    """One thin round plate: its charge is known exactly.  The strength of the logarithm follows from C = 8 eps a alone, no constant involved.
    Grebenkov and Maurette (arXiv 2510.25288) quote the same term for a thin reactive layer and call other shapes an open problem."""
    a, layer = 100.0, Layer("MS", c=-np.log(0.01))
    outside = lambda r0: np.log(a ** 2 / (2 * a * r0 - r0 ** 2)) / 2                     # integral of r dr / (a^2 - r^2) up to a - r0    # noqa: E731
    # E = 2 V / (pi sqrt(a^2 - r^2)) at the plate (its charge on both faces gives C = 8 eps a), so C = 4 (1 + es) a on a substrate
    share = lambda r0: layer.weight(11.7) * np.pi * 12.7 * 2 * np.pi * outside(r0) * 4 / np.pi ** 2 / (4 * 12.7 * a)                       # noqa: E731
    assert (share(1e-4) - share(1e-3)) / np.log(10) == pytest.approx(layer.weight(11.7) / a, rel=1e-4)
    assert participation(1 / a, layer) == pytest.approx(share(0.01), rel=0.03)


def test_one_coarse_mesh_is_enough():
    """A 30 / 18 um line in Palace, 3D, on three meshes (open_solver/cpw_check.json), against its exact 2D value.
    Both sides use the cut-off of the stored reference, 12.8 nm; the cut-off cancels in this check, so it is not the paper's 16.5 nm."""
    layer, exact = Layer("MS", c=-np.log(12.8e-3)), 3.5038e-4
    X = slope(published.line(15 - 1e-3, 33 + 1e-3), published.line(15 + 1e-3, 33 - 1e-3), 1e-3)
    for h, p in ((16, 0.96693e-4), (8, 1.25206e-4), (4, 1.65183e-4)):
        assert p < 0.5 * exact and refine(p, X, layer, 0.107 * h, 11.45) == pytest.approx(exact, rel=0.025)
    assert participation(X, layer, 11.45) == pytest.approx(exact, rel=0.015)                                   # the rule alone, no field at all




def test_wang_2015():
    d = json.loads((ROOT / "capsurf/examples/wang2015.json").read_text())
    ten = {k: v for k, v in d.items() if "direct" in v}
    assert len(ten) == 10 and all(abs(v["rule"] / v["direct"] - 1) < 0.06 for v in ten.values())
    off = {k: v["rule"] / v["published"] - 1 for k, v in ten.items()}
    assert abs(off["A"]) < 0.01 and 0.09 < off["B"] < 0.10 and -0.15 < off["D"] < -0.14 and all(abs(v) < 0.075 for k, v in off.items() if k[0] == "C")
    assert d["D leads"]["rule"] / d["D leads"]["published"] > 1.3                                           # on record: not explained
    assert all(v["MA_over_MS"][0] < 0.2 * v["MA_over_MS"][1] for v in ten.values())                          # on record: the top of the metal fails


def test_film_constants():
    d = json.loads((ROOT / "capsurf/examples/film_thickness.json").read_text())
    c = {r["case"]: r["c"] for r in d["constants"]}
    assert (c["no substrate, film 0.2"]["MS"] + c["no substrate, film 0.2"]["MA"]) / 2 == pytest.approx(np.log(300 / 0.2), abs=0.05)
    for w in ("MS", "SA"):
        assert np.ptp([c[k][w] for k in ("silicon, film 0.1", "silicon, film 0.2", "silicon, film 0.2, 10 um strips")]) < 0.15
        assert max(map(abs, d["acharya"][w])) < 0.05
    assert min(d["acharya"]["MA"]) < -0.25                                  # a failure on record: the top of the metal


def test_cap_under_a_second_chip():
    rows = json.loads((ROOT / "capsurf/examples/second_chip_cap_cut3nm.json").read_text())
    worst = lambda key: max(abs(r[key]) for r in rows)                                                                  # noqa: E731
    assert len(rows) == 25 and worst("capped") < 0.075 < 0.13 < worst("capped_at_2") < 0.14 < 0.45 < worst("plain")      # the paper: 7, 13.5 and 49 %
    assert reach(0.01, cover=5) == 6.5 and reach(0.01, cover=500) == reach(0.01)




def test_floating_and_tied_conductors():
    C = np.array([[10, -2, -3], [-2, 9, -1], [-3, -1, 20.0]])
    assert qubit_capacitance(C) == pytest.approx((10 * 9 - 4) / (10 + 9 - 4))
    loose = C[:2, :2] - np.outer(C[:2, 2], C[2, :2]) / 20
    assert qubit_capacitance(C, tied=[]) == pytest.approx(np.linalg.det(loose) / loose.sum())
    assert qubit_capacitance(C, pads=(0,)) == pytest.approx(10)


def test_flux_noise_against_the_exact_current_of_two_strips():
    """Two long strips carry +I and -I.  Their current crowds at the edges exactly as charge does."""
    a, b, r0, length, mu0 = 4.0, 6.0, 0.02, 100.0, 4e-7 * np.pi
    L = lambda a, b: mu0 * published.K(a / b) / published.Kp(a / b) * length * 1e-6 * 1e12                              # pH   # noqa: E731
    f = lambda x: 1 / np.sqrt(abs((x * x - a * a) * (b * b - x * x)))                                                  # noqa: E731
    mid = (a + b) / 2
    total = quad(lambda s: f(a + s * s) * 2 * s, 1e-9, np.sqrt(mid - a))[0] + quad(lambda s: f(b - s * s) * 2 * s, 1e-9, np.sqrt(b - mid))[0]
    square = quad(lambda x: (f(x) / total) ** 2, a + r0, b - r0, points=[a + .1, b - .1], limit=400)[0]               # 1/um, one strip
    density, mB = 5e5, 9.274e-24
    exact = density * 1e12 * mB ** 2 / 3 * (mu0 / 2) ** 2 * 2 * 2 * square * 1e6 * length * 1e-6                        # both faces, both strips
    d = 1e-3
    rule = flux_noise((L(a - d, b + d) - L(a + d, b - d)) / (2 * d), L(a, b), density, r0)
    assert rule == pytest.approx(1e6 * exact ** 0.5 / 2.0678e-15, rel=0.05)


def test_refuses_nonsense():
    with pytest.raises(ValueError):
        participation(slope(101, 100, 1.0), Layer("MS"))
    with pytest.raises(ValueError):
        slope_from_frequency(5.0, 4.9, 1.0, junction_share=0.8)
    assert slope_from_frequency(5.0, 5.0 * (100 / 102) ** 0.5, 1.0) == pytest.approx(slope(100, 102, 1.0))
    c = process_constant(1e-4, 0.01, Layer("MS"))
    assert participation(0.01, Layer("MS", c=c)) == pytest.approx(1e-4)
    assert facing_participation(0.1) == pytest.approx(3e-5)



def test_reach_warns_when_lengths_are_not_in_um():
    with pytest.warns(UserWarning, match="in um"):
        reach(2e4)                                                    # b given in metres
    with pytest.warns(UserWarning, match="in um"):
        reach(3e-6)                                                   # lengths given in nm


def test_inner_cutoff():
    """The paper: r0 = 16.5 nm on four lines; Table I's trench row 17.6 nm with the 3 nm cut and 15.7 nm without."""
    from capsurf.examples.inner_cutoff import flat
    out = json.loads((ROOT / "capsurf/examples/inner_cutoff.json").read_text())
    r0 = [row["r0_nm"] for row in out["lines"]]
    assert abs(sum(r0) / 4 - 16.5) < 0.05 and max(abs(v - 16.5) for v in r0) < 0.15
    for row in out["lines"]:
        assert abs(flat(row["width_um"], 1e-3 * row["r0_nm"]) / row["p_MS"] - 1) < 1e-6
    assert round(out["trench row, cut at 3 nm"], 1) in (17.5, 17.6) and round(out["trench row, to the corner"], 1) == 15.7


def test_beta_on_straight_lines():
    """The paper: beta 0.11 to 0.13 beside 18 um gaps, about 0.10 to 0.18 beside 90 um gaps."""
    data = json.loads((ROOT / "data/fem/beta_check.json").read_text())
    beta = lambda *names: [m["beta_eff"] for n in names for m in data[n]["meshes"]]                                       # noqa: E731
    assert 0.105 < min(beta("30/18", "140/18")) and max(beta("30/18", "140/18")) < 0.135
    assert 0.10 < min(beta("30/90", "140/90")) and max(beta("30/90", "140/90")) < 0.18
