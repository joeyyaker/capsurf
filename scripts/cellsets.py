"""The qubit cells of the paper and the results files they are read from.   Used by make_figures.py and independent_reference.py.

The same file serves both repositories: the development repository (docs/papers/edge-rule/, results in open_solver/) and capsurf (scripts/,
results in data/fem and data/bem, the bias cell's matrices in capsurf/examples/data).  ``GENERIC`` is the default: six cells drawn for the paper
(the development repository open_solver/CELLS.md).  The earlier cells are kept only in the development repository, as a record (cellset_old.py, ``--cells old``).

Results files (all optional except generic_runs_*.json; a missing one leaves its numbers out and is reported):
  generic_runs_0.json, generic_runs_1.json  per cell "<n>_<gap>": X_leads / X_noleads {rep: {Cq: [C-, C+] in fF with the junction's 2 fF, X}},
                                            leads / noleads {"16.0" | "8.0" | "4.0": {rep: {raw, f, run}}}            (generic_runs.py solve)
  bem_split.json                            "g<n>_<gap>[_noleads]_first<f>_ratio<r>": {Cq, total, regions{name: {share, fraction}}, [cells]}  (bem_split.py)
  bem_own_X.json                            "g<n>_<gap>[_noleads]": {C: [C-, C+] in fF with the junction, X}                (bem_split.py own_X)
  p4_generic_results.json                   static {run: {cell, group, d_um, rep, Cq, seconds}}, static_g1_100 (the same, L1 / L1all),
                                            eigen {run: {h_um, rep, p{group}, seconds}}                                      (p4_generic.py)
  coarse_generic.json                       "g<n>_100": {"5" | "10" | "20" | "40": {X, Cq, seconds}}                         (coarse_generic.py)
  generic_<n>_<gap>_grow-1.5um.csv, ...+1.5um.csv   the bias cell's capacitance matrices as Palace writes them (terminal-C.csv; pads first)
  generic_results.json                      optional: {"seconds": {"static_pair": s, "eigen": {"16": s, "8": s, "4": s}}, "fill": {...},
                                            "fixed_tip_gap": {"g<n>_<gap>": {X_fixed_tips, X_leads_alone_fixed, pairs, ...}}}
  generic_fixed_tips_g<n>[_<gap>].json      X with the junction gap held (every edge moved but the leads' facing tips; PREDICTIONS 20):
                                            {rep: {Cq: [C-, C+] in fF with the junction, X}}; the gap defaults to 100 um
With FIXED_TIPS (the default) every X of a cell with leads is the one with the junction gap held, where it was solved; cells without it fall back
to every edge moved and are listed in MISSING_FIXED.
"""
from __future__ import annotations

import glob
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

SCRIPT = Path(__file__).resolve().parent
if (SCRIPT / "main.tex").exists():                          # the development repository: docs/papers/edge-rule/
    ROOT, HERE = SCRIPT.parents[2], SCRIPT
else:                                                       # capsurf: scripts/
    ROOT, HERE = SCRIPT.parent, SCRIPT.parent / "paper"
sys.path[:0] = [str(ROOT)]
from capsurf import Layer, detuning_MHz, participation, qubit_capacitance, slope   # noqa: E402

R0, ES, JUNCTION = 16.5e-3, 11.45, 2.0                      # um (MS cut-off, 12.8 nm until Dec 2026), silicon, fF
R0_STORED, NEAR = 12.8e-3, 0.3                              # um: the cut-off at which the stored boundary-element shares were counted; inside NEAR they follow the edge law
LAYER = Layer("MS", 3e-3, 10.0, -np.log(R0))
K = LAYER.weight(ES)                                        # t eps_eff / (pi (e0 + es)) = 1.0056e-3 um
BETA_CELLS, BETA_LINE = 0.17, 0.107                         # mesh cut-off over element size: 3D beside open gaps (the cells), 2D (the line of Sec. IV B)
GROUPS = ("pads", "bars", "leads", "other", "ground")       # rows of Table II; "other" is readout and drive
BEM_NAME = {"pads": "pads", "bars": "bars", "leads": "leads", "other": "readout and drive", "ground": "ground"}
WORDS = "no one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split()

def at_r0(d, r0: float | None = None):
    """Recount every boundary-element record in d at the cut-off r0 (default R0), exactly and with no solve.

    Each region keeps the share counted directly beyond NEAR ("beyond_near") and the edge strength read between 0.3 and 1.2 um
    ("strength"); below NEAR the share follows the edge law, share = beyond_near + strength * ln(NEAR / r0).  Totals and fractions
    follow.  Changes d in place and returns it; calling it twice gives the same result.
    """
    r0 = R0 if r0 is None else r0
    if isinstance(d, dict):
        regs = d.get("regions")
        if isinstance(regs, dict) and regs and all(isinstance(v, dict) and "strength" in v for v in regs.values()):
            for v in regs.values():
                v["share"] = v["beyond_near"] + v["strength"] * math.log(NEAR / r0)
            tot = sum(v["share"] for v in regs.values())
            for v in regs.values():
                v["fraction"] = v["share"] / tot
            for key in ("total", "p_MS"):
                if key in d:
                    d[key] = tot
        for v in d.values():
            at_r0(v, r0)
    return d


GENERIC = dict(
    name="generic",
    cells=(("0_100", "0", 0.0), ("1_100", "1", 1.0), ("2_100", "2", 2.0), ("4_100", "4", 3.0), ("6_100", "6", 4.0), ("2_40", "2", 5.4)),
    axis=(("neighbors; pads 100 $\\mu$m apart", 2.0), ("40 $\\mu$m", 5.4)),
    zero="0_100", ranking=("1_100", "2_100", "4_100", "6_100"),        # against the cell with no neighbour, pads 100 um apart
    bias="1_100",                                           # the cell of Figs. 2, 7 and 8, the measurement of Sec. IV D, the boundary-element comparison and the floor ("one neighbor")
    table="6_100",                                          # Table II
    coarse=(("g1_100", 30, "one neighbor"), ("g6_100", 30, "six neighbors")),   # narrowest gap at the qubit's own metal: bars and readout coupler 30 um off
    floor_R0_um=200 * 2 ** 0.5,                             # half-diagonal of the pads (2 x 150 um + 100 um gap) x 400 um
)


def cell_word(key: str) -> str:
    n = int(key.split("_")[0])
    return f"{WORDS[n]} neighbor" + ("s" if n > 1 else "")


class Results:
    """Finds and reads the results files.  ``where``: a folder searched first (the development repository open_solver/, or a copy of it)."""

    def __init__(self, where=None):
        self.dirs = [Path(w) for w in ([where] if where else [])] + [ROOT / "open_solver", ROOT / "data" / "fem", ROOT / "data" / "bem",
                                                                     ROOT / "capsurf" / "examples" / "data"]
        self.missing = []

    def path(self, name: str):
        for d in self.dirs:
            if (d / name).exists():
                return d / name
        return None

    def json(self, name: str, need: str = ""):
        p = self.path(name)
        if p is None:
            self.missing.append(f"{name}{': ' + need if need else ''}")
            return None
        return json.loads(p.read_text())

    def runs(self) -> dict:
        files = sorted({Path(f) for d in self.dirs for f in glob.glob(str(d / "generic_runs_*.json"))}, key=lambda p: p.name)
        seen, out = set(), {}
        for f in files:                                     # the first folder wins for each file name
            if f.name in seen:
                continue
            seen.add(f.name)
            for cell, v in json.loads(f.read_text()).items():
                for part, d in v.items():
                    out.setdefault(cell, {}).setdefault(part, {}).update(d)
        if not out:
            self.missing.append("generic_runs_*.json: X and eigenmode shares of every cell")
        for f in sorted({Path(f) for d in self.dirs for f in glob.glob(str(d / "generic_fixed_tips_g*.json"))}, key=lambda p: p.name):
            m = re.fullmatch(r"generic_fixed_tips_g(\d+)(?:_(\d+))?\.json", f.name)
            if m and f"{m[1]}_{m[2] or 100}" in out:
                out[f"{m[1]}_{m[2] or 100}"].setdefault("X_leads_fixed", {}).update(json.loads(f.read_text()))
        return out

    def fixed_tips(self) -> dict:
        """generic_results.json "fixed_tip_gap", keyed "<n>_<gap>"."""
        p = self.path("generic_results.json")
        d = json.loads(p.read_text()).get("fixed_tip_gap", {}) if p else {}
        return {k[1:]: v for k, v in d.items() if isinstance(v, dict) and "X_fixed_tips" in v}      # cells only, not "summary" or the half step

    def bem(self) -> dict:
        """{"<n>_<gap>, leads" | "..., no leads": entry} with the finest grid of each cell."""
        d = at_r0(self.json("bem_split.json", "boundary-element totals and regions") or {})
        out = {}
        for k, v in d.items():
            m = re.fullmatch(r"g(\d+_\d+)(_noleads)?_first([\d.]+)_ratio([\d.]+)", k)
            if m:
                key = f"{m[1]}, {'no leads' if m[2] else 'leads'}"
                if key not in out or float(m[3]) < out[key]["first"]:
                    out[key] = dict(v, first=float(m[3]))
        return out

    def bias_matrices(self, cell: str):
        """The bias cell's two capacitance matrices (F), or None."""
        names = [f"generic_{cell}_grow{s}1.5um.csv" for s in "-+"]
        paths = [self.path(n) for n in names]
        if all(paths):
            from capsurf.__main__ import read
            return [read(p) for p in paths]
        self.missing.append(f"{names[0]}, {names[1]}: the bias cell's capacitance matrices (Sec. IV D; fallback: generic_runs Cq)")
        return None


FIXED_TIPS = True               # bias every edge but the junction gap (PREDICTIONS 20): a 1.5 um step would halve the 6 um gap between the lead tips
MISSING_FIXED: set = set()


def _reps(runs: dict, cell: str, leads: bool) -> dict:
    if leads and FIXED_TIPS:
        if runs[cell].get("X_leads_fixed"):
            return runs[cell]["X_leads_fixed"]
        MISSING_FIXED.add(cell)
    return runs[cell]["X_leads" if leads else "X_noleads"]


def mean_X(runs: dict, cell: str, leads: bool) -> float:
    reps = _reps(runs, cell, leads)
    return float(np.mean([r["X"] for r in reps.values()]))


def mean_C(runs: dict, cell: str, leads: bool = True):
    """[C-, C+] in fF, the junction included, mean over the mesh pairs."""
    reps = _reps(runs, cell, leads)
    return [float(np.mean([r["Cq"][j] for r in reps.values()])) for j in (0, 1)]


def points(runs: dict, cell: str, leads: bool):
    """(h in um, raw share) of every eigenmode mesh."""
    return [(float(h), r["raw"]) for h, reps in runs[cell]["leads" if leads else "noleads"].items() for r in reps.values()]


def scatter(runs: dict, cells) -> float:
    """Relative scatter of the raw share between meshes of one setting (cell, leads or not, element size), pooled (rms)."""
    v = []
    for c in cells:
        for part in ("leads", "noleads"):
            for reps in runs[c].get(part, {}).values():
                y = np.array([r["raw"] for r in reps.values()])
                if len(y) > 1:
                    v.append((y.std(ddof=1) / y.mean()) ** 2)
    return float(np.mean(v) ** 0.5)


def palace(runs: dict, cells, beta: float = BETA_CELLS, spread: float | None = None) -> dict:
    """Per cell and kind: the rule; the reference with the rule's slope below the finest mesh (fixed_slope); with a free straight line through all
    meshes in ln(beta h) (free_slope, free_error for a scatter ``spread`` per mesh); the fitted slope over K X; the borrowed part; the corrected share
    of the finest mesh at beta 0.107 and 0.17.  X includes the junction's 2 fF, as Palace's total energy does, so no junction factor is needed."""
    spread = scatter(runs, cells) if spread is None else spread
    out = {}
    for c in cells:
        Xw, Xo = mean_X(runs, c, True), mean_X(runs, c, False)
        for leads, kind in ((True, "leads"), (False, "no leads")):
            X = Xw if leads else Xo
            part = (Xw - Xo) / Xw if leads else 0.0          # the leads' edges are four times finer: their share of the slope starts ln 4 further in
            pts = np.array(points(runs, c, leads))
            h, y = pts[:, 0], pts[:, 1]
            x = np.log(beta * h)
            b, a = np.polyfit(x, y, 1)
            free = a + b * np.log(R0) + b * part * np.log(4)
            lever = np.log(R0) - x.mean()
            err = spread * y.mean() * np.hypot(1, lever / x.std()) / len(y) ** 0.5
            hf = h.min()
            raw_f = float(y[h == hf].mean())
            corr = lambda bt: raw_f + K * X * np.log(bt * hf / R0) - K * X * part * np.log(4)       # noqa: E731
            fixed = corr(beta)
            out[f"{c}, {kind}"] = dict(rule=participation(X, LAYER, ES), fixed_slope=float(fixed), free_slope=float(free), free_error=float(err),
                                       slope_ratio=float(-b / (K * X)), borrowed=float(1 - raw_f / fixed), X=X, finest_um=float(hf), meshes=int(len(y)),
                                       corrected={f"{bt:g}": float(corr(bt)) for bt in (BETA_LINE, BETA_CELLS)})
    return out


def second_solver(bem: dict, own: dict | None, cells) -> dict:
    """Boundary-element values per cell and kind: total (edge strength from its own charge), C, regions; the rule on its own X where it was solved."""
    out = {}
    for c in cells:
        for leads, kind in ((True, "leads"), (False, "no leads")):
            e = bem.get(f"{c}, {kind}")
            if not e:
                continue
            r = dict(C_fF=e["Cq"], own_edge=e["total"], regions={k: v["fraction"] for k, v in e["regions"].items()}, grid=[e["first"], e.get("ratio")])
            if "cells" in e:
                r["cells"] = int(e["cells"])
            o = (own or {}).get(f"g{c}" + ("" if leads else "_noleads"))
            if o:
                r.update(X=o["X"], C_own_fF=o["C"], rule=participation(o["X"], LAYER, ES))
            out[f"{c}, {kind}"] = r
    return out


def transmon(EC, EJ, n=25):
    """(f01, anharmonicity) in the units of EC, EJ; charge basis, ng = 0."""
    k = np.arange(-n, n + 1)
    H = np.diag(4 * EC * k ** 2.0) - EJ / 2 * (np.eye(2 * n + 1, k=1) + np.eye(2 * n + 1, k=-1))
    e = np.linalg.eigvalsh(H)
    return e[1] - e[0], (e[2] - e[1]) - (e[1] - e[0])


def bias_capacitances(res: Results, runs: dict, cell: str):
    """C of the bias cell without the junction, edges moved by -1.5 and +1.5 um (fF), and where it came from."""
    M = None if FIXED_TIPS and runs.get(cell, {}).get("X_leads_fixed") else res.bias_matrices(cell)
    if M is not None:
        return [qubit_capacitance(m) * 1e15 for m in M], "csv"
    return [v - JUNCTION for v in mean_C(runs, cell)], "generic_runs"


def edge_groups(p4: dict, bem: dict, runs: dict, cs: dict, fixed: dict | None = None) -> dict:
    """Table II and the numbers around it, for the cell cs["table"] (and the bias cell's leads, if series L1 ran).  ``fixed``: Results.fixed_tips();
    with FIXED_TIPS the leads' X_k and the X of all edges are those with the junction gap held."""
    cell, out, held = cs["table"], {}, dict(fixed or {})
    ft = held.get(cell) if FIXED_TIPS else None
    B = 1.5

    def slopes(static):
        reps = {}
        for r in static.values():
            reps.setdefault(r["group"], {}).setdefault(r["rep"], {})[r["d_um"]] = r["Cq"]
        X = {g: [math.log((v[B] + JUNCTION) / (v[-B] + JUNCTION)) / (2 * B) for v in rr.values() if B in v and -B in v] for g, rr in reps.items()}
        dC = {g: {k: v[B] - v[-B] for k, v in rr.items() if B in v and -B in v} for g, rr in reps.items()}
        return X, dC

    exact = bem.get(f"{cell}, leads")
    if p4 and p4.get("static"):
        X, dC = slopes(p4["static"])
        if all(g in X for g in (*GROUPS, "all")):
            Xm = {g: float(np.mean(v)) for g, v in X.items()}
            if ft:
                Xm["leads"], Xm["all"] = ft.get("X_leads_alone_fixed", ft.get("X_leads_fixed")), ft["X_fixed_tips"]
            out["X_k"] = {g: Xm[g] for g in (*GROUPS, "all")}
            out["part_of_X"] = {g: 100 * Xm[g] / Xm["all"] for g in GROUPS}
            se = lambda v: float(np.std(v, ddof=1) / len(v) ** 0.5) if len(v) > 1 else float("nan")      # noqa: E731
            mean_dC = {g: float(np.mean(list(dC[g].values()))) for g in (*GROUPS, "all")}
            res = mean_dC["all"] - sum(mean_dC[g] for g in GROUPS)
            err = math.sqrt(sum(se(list(dC[g].values())) ** 2 for g in (*GROUPS, "all")))
            out["sum_check_pct"] = [100 * res / mean_dC["all"], 100 * err / mean_dC["all"]]
            if ft:                                       # the leads' dC with the gap held is not stored: the check in X, without its error
                out["sum_check_pct"] = [100 * (sum(Xm[g] for g in GROUPS) / Xm["all"] - 1), None]
            if exact:
                out["R_k_um"] = {g: R0 * math.exp(exact["regions"][BEM_NAME[g]]["share"] / (K * Xm[g])) for g in GROUPS if BEM_NAME[g] in exact["regions"]}
    if exact:
        out["exact"] = {g: 100 * exact["regions"][BEM_NAME[g]]["fraction"] for g in GROUPS if BEM_NAME[g] in exact["regions"]}
        Xc = mean_X(runs, cell, True) if cell in runs else None
        if Xc:
            out["R_um"] = 0.6 / Xc
            out["exact_total_below_rule_pct"] = 100 * (1 - exact["total"] / participation(Xc, LAYER, ES))
    eig = list((p4 or {}).get("eigen", {}).values())
    if eig and "X_k" in out:
        hf = min(e["h_um"] for e in eig)
        raw = {g: float(np.mean([e["p"][g] for e in eig if e["h_um"] == hf])) for g in GROUPS}
        hk = lambda g: hf / 4 if g == "leads" else hf                                   # noqa: E731
        fixed = {g: raw[g] + K * out["X_k"][g] * math.log(BETA_CELLS * hk(g) / R0) for g in GROUPS}
        tot = sum(fixed.values())
        out["palace"] = {g: 100 * fixed[g] / tot for g in GROUPS}
        out["palace_h_um"] = hf
    if "exact" in out and "part_of_X" in out:
        out["pads_points_moved"] = out["exact"]["pads"] - out["part_of_X"]["pads"]
    if "exact" in out and "palace" in out:
        out["palace_exact_max_points_outside_leads"] = max(abs(out["palace"][g] - out["exact"][g]) for g in GROUPS if g != "leads")
        out["leads_palace_below_exact_pct"] = 100 * (1 - out["palace"]["leads"] / out["exact"]["leads"])
    one = bem.get(f"{cs['bias']}, leads")
    if one and "leads" in one["regions"]:
        out["bias_cell_leads_exact_pct"] = 100 * one["regions"]["leads"]["fraction"]
    s1 = (p4 or {}).get(f"static_g{cs['bias']}")
    f1 = held.get(cs["bias"]) if FIXED_TIPS else None
    if f1:
        lead = f1.get("X_leads_alone_fixed", f1.get("X_leads_fixed"))
        out["bias_cell_leads_part_of_X_pct"] = 100 * lead / f1["X_fixed_tips"]
    elif s1:
        X1, _ = slopes(s1)
        if "leads" in X1 and X1["leads"]:
            all_ = float(np.mean(X1["all"])) if X1.get("all") else mean_X(runs, cs["bias"], True)
            out["bias_cell_leads_part_of_X_pct"] = 100 * float(np.mean(X1["leads"])) / all_
    return out


def cost(p4: dict, extra: dict | None) -> dict:
    """Run time of the pair of capacitance solves (5 um) against one eigenmode solve at 16 um and the three meshes 16, 8, 4 um."""
    s = (extra or {}).get("seconds")
    if s:
        pair, eig, src = s["static_pair"], {float(k): v for k, v in s["eigen"].items()}, "generic_results.json"
    elif p4 and p4.get("static") and p4.get("eigen"):
        pairs = {}
        for r in p4["static"].values():
            if r["group"] == "all":
                pairs.setdefault(r["rep"], []).append(r["seconds"])
        pair = float(np.mean([sum(v) for v in pairs.values() if len(v) == 2]))
        eig = {float(h): float(np.mean([e["seconds"] for e in p4["eigen"].values() if e["h_um"] == h])) for h in (16, 8, 4)}
        src = "p4_generic_results.json (cell 6_100, leads tagged)"
    else:
        return {}
    return dict(static_pair_s=pair, eigen_s={f"{h:g}": v for h, v in eig.items()}, pair_over_eigen16=pair / eig[16.0],
                pair_over_three=pair / sum(eig[h] for h in (16.0, 8.0, 4.0)), source=src)


def coarse(data: dict, cs: dict) -> dict:
    """X on coarse meshes against 5 um; how far it stays when the elements are smaller than the narrowest gap, and how high it is beyond."""
    out, within, beyond = {"X": {}}, [], []
    for key, narrow, _ in cs["coarse"]:
        d = data[key]
        q = sorted(float(v) for v in d)
        y = np.array([d[f"{v:g}"]["X"] for v in q])
        out["X"][key] = list(y / y[0])
        for e, r in zip(q, y / y[0]):
            (within if e < narrow else beyond).append((e / narrow, r))
    out["within_pct"] = 100 * max(abs(r - 1) for _, r in within)
    f, r = max(beyond)
    out["coarsest_over_gap"], out["coarsest_too_high_pct"] = f, 100 * (r - 1)
    out["narrowest_gap_um"] = min(n for _, n, _ in cs["coarse"])
    return out


def etch(runs: dict, cells) -> list:
    """Frequency shift for 0.1 um of over-etch at 5 GHz, MHz, every cell with leads."""
    return [abs(detuning_MHz(5.0, mean_X(runs, c, True), 0.1)) for c in cells]


__all__ = ["FIXED_TIPS", "MISSING_FIXED", "BETA_CELLS", "BETA_LINE", "ES", "GENERIC", "HERE", "JUNCTION", "K", "LAYER", "R0", "ROOT", "Results", "bias_capacitances", "cell_word", "coarse",
           "cost", "edge_groups", "etch", "mean_X", "palace", "points", "scatter", "second_solver", "slope", "transmon"]
