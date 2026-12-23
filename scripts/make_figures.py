"""Figures and every number quoted in main.tex, from committed files and closed forms.

    python make_figures.py [--cells generic|old] [--results DIR] [--out DIR] [--partial]

Writes figures/*.pdf and numbers.json.  One core, about a minute (the four pad pairs of Fig. 4 are the slow part and are kept in numbers.json).  No field solve.
The qubit cells (Figs. 2, 6, 7 and 8 and the numbers of Secs. III B and IV) are the generic cells of cellsets.py, read from the results files listed there
(the development repository open_solver/, or data/ in capsurf; --results names another folder).  ``--cells old`` redraws the earlier cells into old_cells/
(the development repository only, a record).  A missing results file stops the script unless ``--partial``; its numbers are then left out of numbers.json.
The same file runs in the development repository (docs/papers/edge-rule/) and in capsurf (scripts/).
"""
import argparse
import json
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cellsets as cs                                                                                             # noqa: E402
from cellsets import HERE, ROOT                                                                                   # noqa: E402

sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
from capsurf import Layer, participation, process_constant, qubit_capacitance, refine, slope                                     # noqa: E402,F401
from capsurf.examples import published                                                                           # noqa: E402
from capsurf.plates import direct_participation, grow, solve                                                     # noqa: E402
from test_capsurf import field_squared                                                                           # noqa: E402

ARGS = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ARGS.add_argument("--cells", choices=("generic", "old"), default="generic")
ARGS.add_argument("--results", help="folder searched first for the results files")
ARGS.add_argument("--out", type=Path, help="where figures/ and numbers.json go (default: beside main.tex; old_cells/ for --cells old)")
ARGS.add_argument("--partial", action="store_true", help="run with results files missing; their numbers are left out")
args = ARGS.parse_args()
OUT = args.out or (HERE if args.cells == "generic" else HERE / "old_cells")
(OUT / "figures").mkdir(parents=True, exist_ok=True)

INK, SOFT, BLUE, ORANGE, AQUA, GREY = "#191919", "#666666", "#257de0", "#f47230", "#00b894", "#e3e3e3"
plt.rcParams.update({"savefig.bbox": "tight", "savefig.pad_inches": 0.03, "font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True, "axes.unicode_minus": False, "font.size": 8, "axes.linewidth": 0.6, "axes.edgecolor": SOFT, "axes.labelcolor": INK,
                     "text.color": INK, "xtick.color": SOFT, "ytick.color": SOFT, "xtick.labelcolor": INK, "ytick.labelcolor": INK, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                     "xtick.major.size": 2.5, "ytick.major.size": 2.5, "legend.frameon": False, "legend.fontsize": 7, "pdf.fonttype": 42, "savefig.dpi": 300})
ONE, TWO = 3.375, 7.0                                                       # column widths, inch
FILE = OUT / "numbers.json"
old = next((json.loads(f.read_text()) for f in (FILE, HERE / "numbers.json") if f.exists()), {})      # keeps the slow pad pairs of Fig. 4
out = {}


def load(*names):
    """The first of these files that exists (the development repository and capsurf keep them in different places)."""
    for name in names:
        if (ROOT / name).exists():
            return json.loads((ROOT / name).read_text())
    raise FileNotFoundError(names[0])


def bare(ax):
    ax.spines[["top", "right"]].set_visible(False)


# ---------------------------------------------------------------- why it works
def line_curve(w, g, r):
    """p / (K X) of a coplanar line counted from r outwards, and X.  Exact field and exact capacitance; K = t eps_eff / (pi (e0 + es)) drops out."""
    a, b, d = w / 2, w / 2 + g, 1e-4 * min(w, g)
    C, X = 2 * published.line(a, b), slope(published.line(a - d, b + d), published.line(a + d, b - d), d)
    return np.array([np.pi * field_squared(a, b, q) / (C * X) for q in r]), X


# Fig. 1 (where the rule fits) is drawn in TikZ: paper/figures/fit.tex in the paper repository.

# ---------------------------------------------------------------- Fig. 3(b): the check on lines.  Panel (a) is TikZ: paper/figures/why_edge.tex
fig, b = plt.subplots(figsize=(ONE, 2.25))
shapes = ((100, 10, "1:10", ORANGE, "o"), (100, 30, "3:10", AQUA, "s"), (30, 30, "1:1", BLUE, "D"), (30, 90, "3:1", INK, "^"), (10, 100, "10:1", SOFT, "v"))
u = np.geomspace(1e-6, 0.12, 13)
for w, g, label, c, m in shapes:
    X = line_curve(w, g, [1e-3])[1]
    keep = u / X < 0.45 * min(w, g)
    y = line_curve(w, g, u[keep] / X)[0]
    b.plot(u[keep], y, m, color=c, ms=3.6, mec="white", mew=0.4, label=label)
b.plot(u, np.log(0.6 / u), color=INK, lw=0.8, zorder=0)
b.set(xscale="log", xlabel="$X r$, where counting starts", ylabel="$p(r)\\,/\\,(KX)$")
b.legend(title="gap : width", title_fontsize=6.5, fontsize=6.5, loc="upper right", handletextpad=0.2, labelspacing=0.2)
b.text(1.5e-6, 2.6, "line: $\\ln(0.6/Xr)$,\nslope from $\\partial C/\\partial b$ alone", fontsize=7, color=INK, va="center")
bare(b)
fig.tight_layout()
fig.savefig(OUT / "figures/why_lines.pdf", metadata={"CreationDate": None})

decades, reachX = [], {}
for ratio in (0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100):
    w = 100 / max(1, ratio) ** 0.5
    q = 1e-4 * min(w / 2, ratio * w)
    y, X = line_curve(w, ratio * w, [q / 10, q])
    decades.append(abs((y[0] - y[1]) / np.log(10) - 1))
    g_, Rgw = ratio * w, ratio * w * w / np.hypot(ratio * w, w)                                               # R = g w / (g^2 + w^2)^(1/2)
    reachX[str(ratio)] = dict(RX=X * q * np.exp(y[1]), error_at_r0=float(np.log(0.6 / X / cs.R0) / (y[1] + np.log(q / cs.R0)) - 1),
                              error_gw_at_r0=float(np.log(Rgw / cs.R0) / (y[1] + np.log(q / cs.R0)) - 1))
out["line_slope_worst"], out["line_reach"] = float(max(decades)), reachX
out["line_R_gw_worst"] = float(max(abs(v["error_gw_at_r0"]) for v in reachX.values()))


# ---------------------------------------------------------------- Fig. 4, its numbers: every comparison, rule against reference (drawn after the cells, which it includes)
def pads():
    """Four pad pairs in 3D: [rule, direct integral] of the same charge solver, MS with r0 = cs.R0.  About a minute; kept in numbers.json."""
    if "pad_pairs_p" in old and old.get("pad_pairs_r0_um") == cs.R0:   # the cache holds values for one cut-off only
        return old["pad_pairs_p"]
    rows = []
    for L, W, g in ((500, 250, 20), (500, 250, 70), (400, 100, 40), (120, 400, 60)):
        metal, layer = [[(-L / 2, L / 2, g / 2, g / 2 + W)], [(-L / 2, L / 2, -g / 2 - W, -g / 2)]], Layer("MS", c=-np.log(cs.R0))
        X = slope(*(qubit_capacitance(solve(grow(metal, s * 0.4), first=0.4)[0]) for s in (-1, 1)), 0.4)
        rows.append([float(participation(X, layer)), float(direct_participation(metal, layer))])
    return rows


def lines():
    """Acharya et al., arXiv 2606.10719v1, Supplementary Table 2 (gap = width): one constant per surface read off the 60 um line, the five other widths predicted.
    {surface: {width: [rule, published]}}"""
    table = {120: (0.88e-4, 0.33e-4, 1.62e-6), 60: (1.59e-4, 0.60e-4, 3.10e-6), 30: (2.88e-4, 1.12e-4, 6.00e-6), 10: (7.29e-4, 2.99e-4, 17.14e-6), 3: (19.43e-4, 8.59e-4, 54.29e-6),
             1: (45.09e-4, 22.03e-4, 158.25e-6)}
    X = {w: slope(published.line(w / 2 - 1e-4 * w, 1.5 * w + 1e-4 * w), published.line(w / 2 + 1e-4 * w, 1.5 * w - 1e-4 * w), 1e-4 * w) for w in table}
    rows = {}
    for i, (where, eps) in enumerate((("MS", 10.0), ("SA", 4.0), ("MA", 10.0))):
        c = process_constant(table[60][i], X[60], Layer(where, 3e-3, eps), 11.9)
        rows[where] = {w: [float(participation(X[w], Layer(where, 3e-3, eps, c), 11.9)), table[w][i]] for w in table if w != 60}
    return rows


def p3():
    """The 18 predictions of P3 (docs/ideas/edge_rule/p3/P3.md): r0 read off each paper's base structure, the others predicted.  [rule, published]"""
    d = load("docs/ideas/edge_rule/p3/results.json", "provenance/p3/results.json")
    pick = lambda r: [r["predicted"], r["published"]]                                                         # noqa: E731
    rows = [pick(d["wenner"]["rule"][etch]["rows"][c][w]) for etch, cs_ in (("etch 10 nm", ("c7", "c8", "c9")), ("no etch", ("c10",))) for c in cs_ for w in ("MS", "SA")]
    rows += [pick(d["martinis"]["tables"][w]["prediction"]) for w in ("MS", "SA")]
    for key in ("sesq", "lahtinen"):
        rows += [pick(r[w]) for name, r in d[key]["rows"].items() if name != str(d[key]["base"]) for w in d[key]["layers"]]
    assert len(rows) == 18, len(rows)
    return rows


ratio = lambda pairs: [m / k - 1 for m, k in pairs]                                                          # noqa: E731
out["pad_pairs_p"], out["lines_p"], out["p3"] = pads(), lines(), p3()
out["pad_pairs_r0_um"] = cs.R0
out["pad_pairs"] = ratio(out["pad_pairs_p"])
out["lines"] = {w: {k: v[0] / v[1] - 1 for k, v in d.items()} for w, d in out["lines_p"].items()}
p3_off = np.abs(ratio(out["p3"]))
out["p3_summary"] = dict(n=len(p3_off), within_5=int(np.sum(p3_off < 0.05)), within_7=int(np.sum(p3_off < 0.07)), worst=float(max(ratio(out["p3"]), key=abs)))
thick = next((ROOT / f).read_text() for f in ("docs/ideas/edge_rule/thick_metal/results.txt", "data/bem/thick_metal_results.txt") if (ROOT / f).exists())
faces, edges = np.array([(float(m[1]), float(m[2])) for m in re.finditer(r"every face grown (\d\.\d+) +edges \+ cover term (\d\.\d+)", thick)]).T - 1
exact_share = np.array([float(m[1]) for m in re.finditer(r"^ *\d+ +\d+ +\S+ +\| ([\d.]+) \|", thick, re.M)])    # per um of layer, uniform medium
assert len(faces) == len(edges) == len(exact_share) == 20
wang = {k: v for k, v in load("capsurf/examples/wang2015.json").items() if "direct" in v}
film = load("capsurf/examples/film_thickness.json")["acharya"]                                                  # rule / published - 1 on Acharya's 60, 30, 10, 3 um lines
film_p = {w: [[k[i] * (1 + e), k[i]] for e, k in zip(film[w], published.ACHARYA.values())] for i, w in enumerate(("MS", "SA", "MA"))}
off = lambda rows: [m / k - 1 for _, m, k in rows]                                                             # noqa: E731
groups = [("Two long pads, closed form", off(published.murray())),
          ("Line over a buried ground, published", off(published.sesq())),
          ("Lines 1 to 120 $\\mu$m, one constant per surface", [v for d in out["lines"].values() for v in d.values()]),
          ("Published structures of four groups, one constant per paper", ratio(out["p3"])),
          ("Four pad pairs in 3D, own integral", out["pad_pairs"]),
          ("Ten published transmon shapes, direct integral", [v["rule"] / v["direct"] - 1 for v in wang.values()]),
          ("The same ten, published values", [v["rule"] / v["published"] - 1 for v in wang.values()]),
          ("Strips under a cover at 5 to 200 $\\mu$m, $R\\leq1.3H$", [r["capped"] for r in load("capsurf/examples/second_chip_cap_cut3nm.json")]),
          ("Thick metal, every face moved", faces),
          ("Thick metal, edges moved, with cover term", edges),
          ("Lines, constants from strips: below metal, substrate", film["MS"] + film["SA"]),
          ("The same, on top of the metal", film["MA"])]
out["groups"] = {n: [round(100 * float(min(v)), 2), round(100 * float(max(v)), 2), len(v)] for n, v in groups}
T3 = 3e-3                                                                                                       # thick metal: shares per um of layer, drawn for a 3 nm layer
# (class marker, filled?, colour, [rule, reference] pairs): the classes of the parity plot
PARITY = [("closed form or exact field", "o", True, BLUE, [[m, k] for _, m, k in published.murray()]),
          ("closed form or exact field", "o", True, BLUE, [[T3 * x * (1 + e), T3 * x] for x, e in zip(exact_share, edges)]),
          ("closed form or exact field", "o", True, AQUA, [[T3 * x * (1 + e), T3 * x] for x, e in zip(exact_share, faces)]),
          ("published calculation", "s", True, BLUE, [[m, k] for _, m, k in published.sesq()] + [v for w in ("MS", "SA") for v in out["lines_p"][w].values()] + out["p3"]
           + [[v["rule"], v["published"]] for v in wang.values()] + film_p["MS"] + film_p["SA"]),
          ("published calculation", "s", False, BLUE, list(out["lines_p"]["MA"].values())),
          ("published calculation", "s", False, ORANGE, film_p["MA"]),
          ("own integral of the charge", "D", True, BLUE, out["pad_pairs_p"] + [[v["rule"], v["direct"]] for v in wang.values()])]


# ---------------------------------------------------------------- Sec. IV B: one coarse mesh, and how coarse
cpw, layer = load("open_solver/cpw_check.json", "data/fem/cpw_check.json"), Layer("MS", c=-np.log(cs.R0))
seen = load("open_solver/mesh_cutoff.json", "data/fem/mesh_cutoff.json")             # the line's beta, 0.107 (cs.BETA_LINE), measured in 2D
X = slope(published.line(15 - 1e-3, 33 + 1e-3), published.line(15 + 1e-3, 33 - 1e-3), 1e-3)
h, raw = np.array(cpw["h_um"]), np.array(cpw["p_mesh"])
exact = cpw["exact"] - layer.weight(11.45) * X * np.log(cs.R0 / cs.R0_STORED)   # stored beyond 12.8 nm; carried to r0 by the edge law
fixed = np.array([refine(p, X, layer, seen["mean"][0] * q, 11.45) for p, q in zip(raw, h)])
free = np.polyval(np.polyfit(np.log(seen["mean"][0] * h), raw, 1), np.log(cs.R0))
out["coarse_line"] = dict(raw=list(raw / exact), corrected=list(fixed / exact), free_slope=float(free / exact), rule_alone=float(participation(X, layer, 11.45) / exact), X=float(X),
                          seen_low_high=[seen["low"][0], seen["high"][0]], seen_effect=[float(layer.weight(11.45) * X * np.log(v[0] / seen["mean"][0]) / exact) for v in (seen["low"], seen["high"])])
# ---------------------------------------------------------------- the cells' results
if args.cells == "old":
    import cellset_old as OLD
    CS, RES = None, None
else:
    CS, RES = cs.GENERIC, cs.Results(args.results)
    runs, bem = RES.runs(), RES.bem()
    own_X = RES.json("bem_own_X.json", "the boundary-element solver's own X (the rule on its own capacitances, III B)")
    p4 = RES.json("p4_generic_results.json", "edge groups (Table II), Palace by group, the bias cell's leads (series L1)")
    coarse_data = RES.json("coarse_generic.json", "X on coarse meshes (Fig. 7b, Sec. IV A)")
    extra = json.loads(RES.path("generic_results.json").read_text()) if RES.path("generic_results.json") else None
    bias_M = None if cs.FIXED_TIPS and runs.get(CS["bias"], {}).get("X_leads_fixed") else RES.bias_matrices(CS["bias"])
    if not runs:
        sys.exit("generic_runs_*.json not found: nothing to draw")
    if RES.missing:
        print("results files missing:\n  " + "\n  ".join(RES.missing), file=sys.stderr)
        if not args.partial:
            sys.exit("stopped: give the files, or run with --partial (their numbers are then left out)")
REF = OUT / "independent_reference.json" if (OUT / "independent_reference.json").exists() else HERE / "independent_reference.json"
ref = json.loads(REF.read_text())
if ref.get("settings", {}).get("cells", "old") != args.cells:
    sys.exit(f"{REF} is for the {ref.get('settings', {}).get('cells', 'old')} cells: run independent_reference.py --cells {args.cells} first")

# the coarse line's numbers (coarse_line above) are quoted in the text; no figure

# ---------------------------------------------------------------- Appendix: choosing b and the mesh (step_sweep.json; coarse_generic.json)
fig, (s_, b) = plt.subplots(2, 1, figsize=(ONE, 3.1))
try:
    step = load("open_solver/step_sweep.json", "data/fem/step_sweep.json")
except FileNotFoundError:
    step = None
    s_.text(0.5, 0.5, "step_sweep.json missing", transform=s_.transAxes, ha="center", color="red")
if step:
    cb = sorted(step["central"], key=float)
    ob = sorted(step["one_sided"], key=float)
    x15 = step["central"]["1.5"]["X"]
    s_.axhline(1, color=SOFT, lw=0.7, zorder=0)
    s_.plot([float(v) for v in cb], [step["central"][v]["X"] / x15 for v in cb], "D", color=BLUE, ms=5, mec="white", mew=0.5, label="central")
    each = [(float(v), p["X"] / x15) for v in cb for p in step["central"][v]["pairs"] if len(step["central"][v]["pairs"]) > 1]
    s_.plot(*zip(*each), "D", color=BLUE, mfc="white", ms=3.2, mew=0.6, label="each mesh")
    s_.plot([float(v) for v in ob], [step["one_sided"][v]["X"] / x15 for v in ob], "o", color=ORANGE, ms=4.6, mec="white", mew=0.5, label="one-sided")
    s_.set(xlabel="step $b$ ($\\mu$m)", ylabel="$X$ / $X$ at $b=1.5$ $\\mu$m", ylim=(0.86, 1.1), xlim=(0, 3.2))
    s_.legend(loc="lower center", borderpad=0, handletextpad=0.2, labelspacing=0.25, ncol=3, columnspacing=0.8, fontsize=6.5)
    out["step_sweep"] = dict(central={v: step["central"][v]["X"] for v in cb}, one_sided={v: step["one_sided"][v]["X"] for v in ob},
                             central_spread_pct=100 * (max(step["central"][v]["X"] for v in cb) / min(step["central"][v]["X"] for v in cb) - 1),
                             central_vs_1p5_pct={v: 100 * (step["central"][v]["X"] / x15 - 1) for v in cb},
                             one_sided_vs_1p5_pct={v: 100 * (step["one_sided"][v]["X"] / x15 - 1) for v in ob})
s_.set_title("(a)", loc="left", fontsize=8)
bare(s_)
out["coarse_X"] = {}
if args.cells == "old":
    curves = OLD.coarse_curves()
elif coarse_data:
    curves = [(key, narrow, label, np.array([coarse_data[key][f"{v:g}"]["X"] for v in sorted(float(e) for e in coarse_data[key])]))
              for key, narrow, label in CS["coarse"]]
    out["coarse"] = cs.coarse(coarse_data, CS)
else:
    curves = []
    b.text(0.5, 0.5, "coarse_generic.json missing", transform=b.transAxes, ha="center", color="red")
q = np.array([5, 10, 20, 40])
for (key, narrow, label, y), c, m in zip(curves, (BLUE, ORANGE), ("D", "o")):
    out["coarse_X"][key] = list(y / y[0])
    b.plot(q / narrow, y / y[0], m + "-", color=c, lw=1.4, ms=5, mec="white", mew=0.5, label=label)
b.axhline(1, color=SOFT, lw=0.7, zorder=0)
b.axvline(1, color=SOFT, lw=0.7, ls=(0, (2, 2)), zorder=0)
top = max([1.38] + [float(np.max(y / y[0])) + 0.05 for *_, y in curves]) if args.cells == "generic" else 1.38
right = max([1.65] + [1.1 * 40 / n for _, n, *_ in curves]) if args.cells == "generic" else 1.65
b.set(xlabel="element size / $30\\,\\mu$m gap", ylabel="$X$ / $X$ at 5 $\\mu$m", ylim=(0.9, top), xlim=(0, right))
b.legend(loc="upper left", borderpad=0)
b.set_title("(b)", loc="left", fontsize=8)
bare(b)
fig.tight_layout(h_pad=1.0)
fig.savefig(OUT / "figures/choose.pdf", metadata={"CreationDate": None})

# ---------------------------------------------------------------- the worked example, panel (b): C of the layout with one neighbor against the offset b (step_sweep.json)
if step:
    c0 = float(np.mean(step["C0"]))
    fig, a = plt.subplots(figsize=(2.6, 2.05))
    pts = [(0.0, c) for c in step["C0"]]
    for bkey, v in step["central"].items():
        for pr in v["pairs"]:
            pts += [(-float(bkey), pr["Cq"][0]), (float(bkey), pr["Cq"][1])]
    P = np.array(pts)
    x15 = step["central"]["1.5"]["X"]
    bl = np.linspace(-2.0, 2.0, 2)
    a.plot(bl, 100 * x15 * bl, color=SOFT, lw=0.8, zorder=0)
    a.plot(P[:, 0], 100 * np.log(P[:, 1] / c0), "o", color=BLUE, ms=3.2, mec="white", mew=0.4)
    for bb_, m_ in ((-1.5, ORANGE), (1.5, BLUE)):
        sel = np.isclose(P[:, 0], bb_)
        a.plot(P[sel, 0], 100 * np.log(P[sel, 1] / c0), "o", color=m_, ms=4.6, mec="white", mew=0.5)
    a.text(-1.95, 2.8, f"slope $X={100 * x15:.2f}$%/$\\mu$m", fontsize=8, color=INK, va="center")
    a.set(xlabel="edge offset $b$ ($\\mu$m)", ylabel="$\\ln(C/C_0)$ (%)", xlim=(-2.1, 2.1), xticks=[-2, -1, 0, 1, 2])
    bare(a)
    fig.tight_layout(pad=0.2)
    fig.savefig(OUT / "figures/steps_c.pdf", metadata={"CreationDate": None})
    out["worked"] = dict(C0_fF=c0, X_at_1p5=x15)

# ---------------------------------------------------------------- the worked example, panel (c): where the capacitance gain sits (fields_grow_difference.py, FIELDS.md)
gd = next((p for p in (ROOT / "open_solver/fields/grow_difference_g1_100.npz", ROOT / "data/systems/grow_difference_g1_100.npz") if p.exists()), None)
if gd:
    from matplotlib.colors import SymLogNorm
    G = np.load(gd)
    fig, a = plt.subplots(figsize=(3.2, 2.6))
    pc = a.pcolormesh(G["x"], G["y"], G["du_fixtips"], cmap="RdBu_r", norm=SymLogNorm(linthresh=10, vmin=-1300, vmax=1300, base=10), shading="nearest", rasterized=True)
    for (x0, x1, y0, y1) in G["drawn_rects"]:
        a.plot([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], color=INK, lw=0.5)
    for poly in G["drawn_leads"]:
        P = np.vstack([poly, poly[:1]])
        a.plot(P[:, 0], P[:, 1], color=INK, lw=0.5)
    a.set(xlim=tuple(G["window_um"][:2]), ylim=tuple(G["window_um"][2:]), aspect="equal", xlabel="$x$ ($\\mu$m)", ylabel="$y$ ($\\mu$m)", xticks=[0, 100, 200], yticks=[0, 100, 200])
    cb = fig.colorbar(pc, ax=a, fraction=0.05, pad=0.03, ticks=[-1000, -10, 0, 10, 1000])
    cb.set_label("energy gain (J m$^{-3}$)", fontsize=7, labelpad=1)
    cb.ax.tick_params(labelsize=7)
    fig.tight_layout(pad=0.2)
    fig.savefig(OUT / "figures/steps_gain.pdf", metadata={"CreationDate": None}, dpi=300)
    X_, Y_ = np.meshgrid(G["x"], G["y"])
    du = np.nan_to_num(np.asarray(G["du_fixtips"], float))          # float64: the sum must not depend on the numpy version
    near = ((np.abs(X_ - 50) < 6) & (Y_ < 200)) | ((np.abs(Y_ - 200) < 6) & (X_ > 50)) | (np.abs(X_ - 200) < 6) | ((np.abs(Y_) < 12) & (X_ < 50)) | (np.abs(X_ + 50) < 6)
    out["worked"]["gain_near_edges_pct"] = float(100 * du[(du > 0) & near].sum() / du[du > 0].sum())

# ---------------------------------------------------------------- Fig. 6: six cells with everything around the qubit
if args.cells == "old":
    fig = OLD.fig_cells(plt, ref, out, (INK, ORANGE, BLUE, AQUA), TWO, bare)
else:
    cells = CS["cells"]
    fig, axes = plt.subplots(2, 1, figsize=(ONE, 3.3), sharex=True, sharey=True)
    out["cells"], seen_y = {}, []
    x = np.array([p for *_, p in cells])
    rank = [[c for c, *_ in cells].index(k) for k in (CS["zero"], *CS["ranking"])]
    for ax, kind, title in zip(axes, ("no leads", "leads"), ("(a) without junction leads", "(b) with junction leads")):
        R = [ref["palace"][f"{c}, {kind}"] for c, *_ in cells]
        g = lambda k: 1e4 * np.array([r[k] for r in R])                                                        # noqa: E731
        # the free extrapolation stays in numbers.json (cells[..., "free_slope"]) but is not drawn: the figure shows the rule, the reference and one mesh corrected
        ax.plot(x - 0.12, g("rule"), "D", color=BLUE, ms=5, mec="white", mew=0.5, label="edge rule")      # the corrected finite elements stay in numbers.json
        B = [ref.get("boundary_elements", {}).get(f"{c}, {kind}") for c, *_ in cells]
        bx, by = [p + 0.12 for p, e in zip(x, B) if e], [1e4 * e["own_edge"] for e in B if e]
        if by:
            ax.plot(bx, by, "^", color=AQUA, ms=6, mec="white", mew=0.5, label="boundary elements")
        seen_y += [*g("rule"), *by]
        ax.set(xticks=x, xticklabels=[t for _, t, _ in cells], xlim=(-0.5, x.max() + 0.5))
        for label, at in CS["axis"] if ax is axes[-1] else ():
            ax.text(at, -0.2, label, transform=ax.get_xaxis_transform(), ha="center", va="top")
        ax.set_title(title, loc="left", fontsize=8)
        bare(ax)
        for k in ("free_slope", "fixed_slope"):
            v = g("rule") / g(k) - 1
            out["cells"][f"{kind}, {k}"] = [round(100 * float(q), 1) for q in v]
        ratios = [r["slope_ratio"] for r in R]
        out["cells"][f"{kind}, slope ratio"] = [float(np.mean(ratios)), float(np.std(ratios, ddof=1)), float(np.std(ratios, ddof=1) / len(ratios) ** 0.5)]
        out["cells"][f"{kind}, slope ratios"] = [round(float(r), 4) for r in ratios]
        out["cells"][f"{kind}, borrowed"] = [round(r["borrowed"], 3) for r in R]
        out["cells"][f"{kind}, free error"] = [round(100 * r["free_error"] / r["free_slope"], 2) for r in R]
        s = ref.get("second_solver", {}).get(kind)
        out["cells"][f"{kind}, boundary elements"] = round(100 * (s["rule"] / s["own_edge"] - 1), 1) if s and "rule" in s else None
        if s:
            out["cells"][f"{kind}, boundary elements, Palace X"] = round(100 * (R[[c for c, *_ in cells].index(CS["bias"])]["rule"] / s["own_edge"] - 1), 1)
        for k in ("rule", "free_slope", "fixed_slope"):
            out["cells"][f"{kind}, {k}, against no neighbour"] = [round(float(q), 3) for q in (g(k)[rank] / g(k)[rank[0]])[1:]]
        out["cells"][f"{kind}, ranking, largest difference"] = round(100 * max(abs(a / b - 1) for k in ("free_slope", "fixed_slope") for a, b in
                                                                         zip(out["cells"][f"{kind}, rule, against no neighbour"], out["cells"][f"{kind}, {k}, against no neighbour"])), 2)
    out["cells"]["scatter"] = round(100 * ref["settings"]["scatter"], 2)
    lo, hi = min(seen_y), max(seen_y)
    axes[0].set_ylim(np.floor(10 * lo) / 10 - 0.05, hi + 0.3 * (hi - lo))
    for ax in axes:
        ax.set_ylabel("$p_\\mathrm{MS}$ ($10^{-4}$)")
    axes[0].legend(loc="upper left", handletextpad=0.3, labelspacing=0.3, borderpad=0)

    # numbers of III B and IV that come from the cells, not from the figure
    out["cells_X"] = {c: {"leads": cs.mean_X(runs, c, True), "no leads": cs.mean_X(runs, c, False)} for c, *_ in cells}
    Xm = float(np.mean([v["leads"] for v in out["cells_X"].values()]))
    out["cells_X_leads_mean"], out["R_factor_two_pct"] = Xm, float(100 * np.log(2) / np.log(0.6 / (Xm * cs.R0)))
    out["etch_MHz"] = [float(v) for v in cs.etch(runs, [c for c, *_ in cells])]
    out["bem"] = {}
    for key, e in ref.get("boundary_elements", {}).items():
        P = ref["palace"][key]
        c107, c17 = P["corrected"][f"{cs.BETA_LINE:g}"], P["corrected"][f"{cs.BETA_CELLS:g}"]
        out["bem"][key] = dict(total=e["own_edge"], rule_over=P["rule"] / e["own_edge"], free_over=P["free_slope"] / e["own_edge"],
                               corrected_0107_over=c107 / e["own_edge"], corrected_017_over=c17 / e["own_edge"], beta_change_pct=100 * (c17 / c107 - 1),
                               **({"rule_own_X_over": e["rule"] / e["own_edge"]} if "rule" in e else {}), **({"cells": e["cells"]} if "cells" in e else {}))
    counts = [e.get("cells") for e in ref.get("boundary_elements", {}).values()]
    out["bem_cells_max"] = max(counts) if counts and all(counts) else None
    out["cells_narrowest_gap_um"] = min(n for _, n, _ in CS["coarse"])
    out["edge_groups"] = cs.edge_groups(p4, bem, runs, CS, RES.fixed_tips())
    out["cost"] = cs.cost(p4, extra)
fig.tight_layout(h_pad=0.6, rect=(0, 0.05, 1, 1))
fig.savefig(OUT / "figures/cells.pdf", metadata={"CreationDate": None})

# ---------------------------------------------------------------- Fig. 4 (checks): rule against reference, log-log, and the difference
shapes = load("open_solver/shapes_generic.json", "data/fem/shapes_generic.json")
family = load("open_solver/gap_family.json", "data/fem/gap_family.json")
# The boundary-element references of the shapes and the gap family are recounted at cs.R0 from their stored regions (cs.at_r0), and the rule from each X.
for k in ("cross", "comb"):
    rec = cs.at_r0(load(f"open_solver/shapes_generic_{k}_bem.json", f"data/bem/shapes_generic_{k}_bem.json"))
    rec = rec if "regions" in rec else next(v for v in rec.values() if isinstance(v, dict) and "regions" in v)
    v = shapes[k]
    v["rule"] = participation(v["X"], cs.LAYER, cs.ES)
    v["exact"], v["exact_regions"] = rec["total"], {r: w["fraction"] for r, w in rec["regions"].items()}
    v["rule_over_exact"] = v["rule"] / v["exact"] - 1
split = cs.at_r0(load("open_solver/bem_split.json", "data/bem/bem_split.json"))
for g, m in family["members"].items():
    m["p_MS_rule"] = participation(m["X"], cs.LAYER, cs.ES)
    if "exact" in m:
        e = split["g1_100_first0.1_ratio3.2"] if g == "100" else cs.at_r0(load(f"open_solver/gap_family_{g}_bem.json", f"data/bem/gap_family_{g}_bem.json"))
        m["exact"] = e["total"] if "total" in e else next(v["total"] for v in e.values() if isinstance(v, dict) and "total" in v)
        m["rule_over_exact"] = m["p_MS_rule"] / m["exact"] - 1
out["shapes"] = {k: dict(X=v["X"], rule=v["rule"], exact=v["exact"], rule_over_exact_pct=100 * v["rule_over_exact"]) for k, v in shapes.items() if isinstance(v, dict) and "rule" in v}
out["gap_family"] = {g: dict(X=v["X"], Cq=v["Cq_mid"], p_MS=v["p_MS_rule"], MHz=v["MHz_per_0p1um_overetch"], **({"rule_over_exact_pct": 100 * v["rule_over_exact"]} if "exact" in v else {}))
                     for g, v in family["members"].items()}
if args.cells == "generic":
    PARITY.append(("qubit layouts, boundary elements", "^", True, BLUE,
                   [[ref["palace"][k]["rule"], e["own_edge"]] for k, e in ref.get("boundary_elements", {}).items() if k in ref["palace"]]
                   + [[v["rule"], v["exact"]] for v in out["shapes"].values()]
                   + [[v["p_MS_rule"], v["exact"]] for g, v in family["members"].items() if "exact" in v and g != "100"]))   # 100 um is the cell 1_100
fig, (a, b) = plt.subplots(1, 2, figsize=(TWO, 2.95), width_ratios=(1, 1.35))
span = np.array([1e-6, 3e-2])
a.fill_between(span, span / 1.1, span * 1.1, color="#ececec", lw=0)
a.plot(span, span, color=SOFT, lw=0.6)
b.axhspan(-10, 10, color="#ececec", lw=0)
b.axhline(0, color=SOFT, lw=0.6)
allp = []
for name, m, filled, c, pairs in PARITY:
    P = np.array(pairs, float)
    allp += list(P.ravel())
    style = dict(color=c, ms=4.0 if m != "^" else 4.8, mew=0.7, ls="none", alpha=0.95, mec="white" if filled else c, mfc=c if filled else "white")
    if filled:
        style["mew"] = 0.4
    a.plot(P[:, 1], P[:, 0], m, **style)
    b.plot(P[:, 1], 100 * (P[:, 0] / P[:, 1] - 1), m, **style)
lo, hi = 10 ** np.floor(np.log10(min(allp))), 10 ** np.ceil(np.log10(max(allp)))
a.set(xscale="log", yscale="log", xlim=(lo, hi), ylim=(lo, hi), xlabel="reference participation", ylabel="edge rule")
a.set_aspect("equal")
b.set(xscale="log", xlim=(lo, hi), ylim=(-28, 16), xlabel="reference participation", ylabel="edge rule minus reference (%)")
from matplotlib.lines import Line2D                                                                             # noqa: E402
seen, handles = set(), []
for name, m, *_ in PARITY:
    if name not in seen:
        seen.add(name)
        handles.append(Line2D([], [], marker=m, ls="none", color=INK, mec="white", mew=0.4, ms=4.4, label=name))
handles += [Line2D([], [], marker="s", ls="none", color=BLUE, mfc="white", mew=0.7, ms=4.0, label="top of the metal"),
            Line2D([], [], marker="s", ls="none", color=ORANGE, mfc="white", mew=0.7, ms=4.0, label="top, constants from strips"),
            Line2D([], [], marker="o", ls="none", color=AQUA, mec="white", mew=0.4, ms=4.4, label="thick metal, all faces moved")]
fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=7, handletextpad=0.2, columnspacing=1.2, labelspacing=0.3, borderpad=0.0, bbox_to_anchor=(0.5, 0.0))
b.text(1.3 * lo, 11, "gray: within 10%", fontsize=6.5, color=SOFT, va="bottom")
for ax, t in ((a, "(a)"), (b, "(b)")):
    bare(ax)
    ax.set_title(t, loc="left", fontsize=8)
out["parity"] = {"points": int(sum(len(p) for *_, p in PARITY)), "decades": float(np.log10(max(allp) / min(allp))),
                 "within_10": int(sum(np.sum(np.abs(np.array(p)[:, 0] / np.array(p)[:, 1] - 1) < 0.1) for *_, p in PARITY))}
fig.tight_layout(w_pad=1.2, rect=(0, 0.13, 1, 1))
fig.savefig(OUT / "figures/checks.pdf", metadata={"CreationDate": None})

# ---------------------------------------------------------------- Fig. 8 (trend): the gap between the pads at a fixed capacitance (gap_family.json)
G = sorted(family["members"], key=float)
gap = np.array([float(g) for g in G])
fig, (a, b) = plt.subplots(2, 1, figsize=(ONE, 2.35), sharex=True)
a.plot(gap, [1e4 * family["members"][g]["p_MS_rule"] for g in G], "D-", color=BLUE, lw=1.2, ms=4.6, mec="white", mew=0.5, label="edge rule")
E = [g for g in G if "exact" in family["members"][g]]
a.plot([float(g) for g in E], [1e4 * family["members"][g]["exact"] for g in E], "^", color=AQUA, ms=6, mec="white", mew=0.5, label="boundary elements")
a.set(ylabel="$p_\\mathrm{MS}$ ($10^{-4}$)")
a.legend(loc="upper right", borderpad=0, handletextpad=0.3)
b.plot(gap, [family["members"][g]["MHz_per_0p1um_overetch"] for g in G], "D-", color=BLUE, lw=1.2, ms=4.6, mec="white", mew=0.5)
b.set(xlabel="gap between the pads ($\\mu$m)", ylabel="MHz per 0.1 $\\mu$m", xscale="log", xticks=gap, xticklabels=[f"{v:g}" for v in gap])
b.minorticks_off()
for ax, t in ((a, "(a)"), (b, "(b)")):
    bare(ax)
    ax.set_title(t, loc="left", fontsize=8)
fig.tight_layout(h_pad=0.4)
fig.savefig(OUT / "figures/trend.pdf", metadata={"CreationDate": None})


# ---------------------------------------------------------------- Sec. IV D: a drawn bias, simulated (bias.pdf is not in the paper)
NG = np.linspace(0.0, 0.5, 11)                                            # offset charge, in units of 2e


def transmon_ng(EC_, EJ_, ng, n=25):
    k = np.arange(-n, n + 1)
    e = np.linalg.eigvalsh(np.diag(4 * EC_ * (k - ng) ** 2.0) - EJ_ / 2 * (np.eye(2 * n + 1, k=1) + np.eye(2 * n + 1, k=-1)))
    return e[1] - e[0], (e[2] - e[1]) - (e[1] - e[0])


def transmon_avg(EC_, EJ_):
    """(f01, anharmonicity) averaged over the offset charge: a measured line wanders with it (charge dispersion, Koch et al. 2007)."""
    v = np.array([transmon_ng(EC_, EJ_, g) for g in NG])
    return float(v[:, 0].mean()), float(v[:, 1].mean())


if args.cells == "old":
    transmon = cs.transmon
    C, X = OLD.bias_cell()
else:
    transmon = transmon_avg
    C = [cs.qubit_capacitance(m) * 1e15 for m in bias_M] if bias_M is not None else [v - cs.JUNCTION for v in cs.mean_C(runs, CS["bias"])]
    X = slope(C[0] + cs.JUNCTION, C[1] + cs.JUNCTION, 1.5)
C0 = (C[0] * C[1]) ** 0.5 + cs.JUNCTION
EC = lambda cap: 19370.2 / cap                                              # MHz, e^2 / (2 h C), C in fF                 # noqa: E731
if args.cells == "old":
    EJ = brentq(lambda v: transmon(EC(C0), v)[0] - 5000.0, 5e3, 4e4)
    disp = 0.0
else:
    # E_J / E_C = 50: at 33 (5 GHz for this cell) the anharmonicity wanders by about 9 MHz with the offset charge (REFEREE.md, math reader E2)
    EJ = 50.0 * EC(C0)
    disp = float(np.ptp([transmon_ng(EC(C0), EJ, g)[1] for g in NG]))
    EJ5 = brentq(lambda v: transmon_ng(EC(C0), v, 0.0)[0] - 5000.0, 5e3, 4e4)
    disp5 = float(np.ptp([transmon_ng(EC(C0), EJ5, g)[1] for g in NG]))
at = lambda b, s=0.0, dj=0.0: transmon(EC(C0 * np.exp(X * b) + dj), EJ * (1 + s))                                        # noqa: E731
(f0, a0), (f1, a1), (f2, a2) = at(0), at(-0.5), at(0.5)
fs, as_ = at(0, 0.02)
read, df, da = 0.3, abs(fs - f0), np.sqrt(abs(as_ - a0) ** 2 + 0.3 ** 2 + (disp / 2) ** 2)
out["bias"] = dict(C0_fF=C0, X_per_um=X, EC_MHz=EC(C0), EJ_over_EC=EJ / EC(C0), f_MHz=f0, alpha_MHz=a0, df_per_um=f2 - f1, dalpha_per_um=a2 - a1, f_scatter=float(df), alpha_scatter=float(da),
                   dlnf_over_X=float((f2 - f1) / f0 / X), dlnalpha_over_X=float((a2 - a1) / a0 / X),
                   two_qubits=[float(2 ** 0.5 * s / abs(2 * d)) for s, d in ((df, f2 - f1), (da, a2 - a1))])
if args.cells != "old":
    out["bias"].update(alpha_charge_dispersion_MHz=disp, alpha_charge_dispersion_at_5GHz_MHz=disp5, EJ_over_EC_at_5GHz=EJ5 / EC(C0))
# The same two qubits with E_J and E_C of each read jointly from f01 and alpha (both read to 0.3 MHz, alpha also wandering by half its charge dispersion):
# the scatter of E_J drops out, and what is left is the reading, the offset charge and the junction's own capacitance (3 % of its 2 fF). REFEREE.md, I14.
fa = lambda lj, lc: np.array(transmon(np.exp(lc), np.exp(lj)))                                                               # noqa: E731
lj0, lc0, hh = np.log(EJ), np.log(EC(C0)), 1e-4
Ji = np.linalg.inv(np.column_stack([(fa(lj0 + hh, lc0) - fa(lj0 - hh, lc0)) / (2 * hh), (fa(lj0, lc0 + hh) - fa(lj0, lc0 - hh)) / (2 * hh)]))
s_read, s_junction = float(np.sqrt((Ji @ np.diag([read ** 2, read ** 2 + (disp / 2) ** 2]) @ Ji.T)[1, 1])), 0.03 * cs.JUNCTION / C0      # in ln E_C, i.e. ln C
out["bias"].update(two_qubits_joint=float(2 ** 0.5 * np.hypot(s_read, s_junction) / (2 * X)), two_qubits_joint_reading_only=float(2 ** 0.5 * s_read / (2 * X)),
                   alpha_junction_capacitance_MHz=float(abs(transmon(EC(C0 + 0.03 * cs.JUNCTION), EJ)[1] - a0)))
if args.cells == "generic":
    out["bias"].update(cell=CS["bias"], C_fF=[c + cs.JUNCTION for c in C], C_change_pct=100 * ((C[1] + cs.JUNCTION) / (C[0] + cs.JUNCTION) - 1), alpha_junction_MHz=float(abs(as_ - a0)),
                       source="csv" if bias_M is not None else ("fixed_tips" if cs.FIXED_TIPS and runs.get(CS["bias"], {}).get("X_leads_fixed") else "generic_runs"))
    share = 1 - cs.JUNCTION / float(np.sqrt((C[0] + cs.JUNCTION) * (C[1] + cs.JUNCTION)))          # C_geom / C: the junction does not grow with the drawing
    Xf = share / CS["floor_R0_um"]
    out["floor"] = dict(R0_um=CS["floor_R0_um"], X_R0=X * CS["floor_R0_um"], C_geom_over_C=share, X_over_floor=X / Xf,
                        p_over_floor=float(X * np.log(0.6 / (X * cs.R0)) / (Xf * np.log(0.6 / (Xf * cs.R0)))))
rng = np.random.default_rng(4)
fig, (a, b) = plt.subplots(1, 2, figsize=(ONE, 1.75))
for bias, c, m in ((0.0, ORANGE, "o"), (2.0, BLUE, "D")):
    q = np.array([at(bias, rng.normal(0, 0.02), rng.normal(0, 0.06)) for _ in range(12)])
    jitter = bias + np.linspace(-0.28, 0.28, 12)
    a.plot(jitter, q[:, 0] / 1e3, m, color=c, ms=3.6, mec="white", mew=0.4)
    b.plot(jitter, -(q[:, 1] + rng.normal(0, np.hypot(read, disp / 2), 12)), m, color=c, ms=3.6, mec="white", mew=0.4)
for ax, y in ((a, "frequency (GHz)"), (b, "$-\\alpha$ (MHz)")):
    ax.set(xticks=[0, 2], xlim=(-0.7, 2.7), ylabel=y, xlabel="edge offset $b$ ($\\mu$m)")
    bare(ax)
a.set_title("(a) simulated", loc="left", fontsize=8), b.set_title("(b) simulated", loc="left", fontsize=8)
fig.tight_layout(w_pad=0.8)
fig.savefig(OUT / "figures/bias.pdf", metadata={"CreationDate": None})

FILE.write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
if cs.MISSING_FIXED:
    print("X with every edge moved (no fixed-tip runs) for: " + ", ".join(sorted(cs.MISSING_FIXED)), file=sys.stderr)
if RES is not None and RES.missing:
    print("left out, results files missing:\n  " + "\n  ".join(RES.missing), file=sys.stderr)
