"""Two non-rectangular qubits for the edge-rule paper (cold readers' request), drawn from scratch in round numbers (as CELLS.md):

  cross   a grounded cross-shaped island: two bars 300 x 24 um crossing at their centres, 24 um ground gap, a coupling claw
          (20 um metal, 12 um gaps) round the far arm with its line, the junction from the near arm's end to the ground.
  comb    two interdigitated islands: 6 + 6 fingers 20 um wide, 20 um apart and 80 um long on spines 30 um wide, a 100 um pocket,
          a readout coupler (80 x 20 um, 30 um above) with its line; the junction between the two outermost fingers.

Both with the generic leads (10 to 4 um taper, 6 um junction gap held when the metal grows). Per shape: X from Palace static pairs (5 um edges,
+-1.5 um, 2 fF junction), the boundary-element total (bem_split's solver, first 0.1 / ratio 3.2) and the rule over it -> shapes_generic.json.

    build/venv/bin/python -B shapes_generic.py palace [cross|comb]     # two mesh pairs
    VECLIB_MAXIMUM_THREADS=4 build/venv/bin/python -B shapes_generic.py bem [cross|comb] [count]
    build/venv/bin/python -B shapes_generic.py table
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
import generic_cell_builder as N                                   # noqa: E402

G = N.GEN
AT, TIP, BASE = 1e3 * G["lead_at"], 1e3 * G["lead_tip"], 1e3 * G["lead_base"]       # um


def lead(x_pad: float) -> list:
    """A generic tapered lead from the conductor edge at x_pad (um, < 0 left, > 0 right) to the junction at the origin."""
    s = np.sign(x_pad)
    return [(x_pad, -BASE), (x_pad, BASE), (s * AT, TIP), (s * AT, -TIP)]


def line_out(x0, x1, y0, y1, direction, wall, w=20.0, slot=12.0):
    """A line 20 um wide leaving through the pocket wall (x or y = wall) for 400 um, ending 70 um short of its slot (as the generic cells' static lines)."""
    if direction == "-x":
        return (wall - 400 + 20, x1, y0, y1), (wall - 450, wall + 1, y0 - slot, y1 + slot)
    return (x0, x1, y0, wall + 400 - 20), (x0 - slot, x1 + slot, wall - 1, wall + 450)


def cross() -> dict:
    a, w, gap = 300.0, 24.0, 24.0
    cx = -12.0 - a / 2                                       # the near arm ends 12 um left of the junction: half the ground gap
    island = [(cx - a / 2, -12.0, -w / 2, w / 2), (cx - w / 2, cx + w / 2, -a / 2, a / 2)]
    cuts = [(cx - a / 2 - gap, 12.0, -w / 2 - gap, w / 2 + gap), (cx - w / 2 - gap, cx + w / 2 + gap, -a / 2 - gap, a / 2 + gap)]
    e, c, t = cx - a / 2, 12.0, 20.0                         # claw: 12 um from the arm, 20 um metal, fingers 60 um along it
    claw = [(e - c - t, e - c, -w / 2 - c - t, w / 2 + c + t), (e - c, e + 48, w / 2 + c, w / 2 + c + t), (e - c, e + 48, -w / 2 - c - t, -w / 2 - c)]
    pocket = (e - 2 * c - t, e + 48 + c, -w / 2 - 2 * c - t, w / 2 + 2 * c + t)
    ln, sl = line_out(None, e - c - t, -10.0, 10.0, "-x", pocket[0])
    return dict(metal={"pad1": island, "res": claw + [ln]}, cuts=cuts + [pocket, sl], leads={"pad1": lead(-12.0), "ground": lead(12.0)},
                junction=(-AT, AT, -TIP, TIP), bem_cuts=cuts + [pocket], grounded=True)


def comb() -> dict:
    n, w, s, fl, sp, tip_gap, margin = 6, 20.0, 20.0, 80.0, 30.0, 20.0, 100.0
    x0 = -10.0 - (2 * n - 1) * w - (2 * n - 2) * s           # finger 2n-2 (pad 1's last) ends 10 um left of the junction
    fx = [(x0 + k * (w + s), x0 + k * (w + s) + w) for k in range(2 * n)]
    lo, hi = -(fl - tip_gap) / 2 - tip_gap, (fl - tip_gap) / 2 + tip_gap        # spines' inner edges: -50 and 50
    pad1 = [(fx[0][0], fx[-2][1], lo - sp, lo)] + [(a, b, lo, lo + fl) for k, (a, b) in enumerate(fx) if k % 2 == 0]
    pad2 = [(fx[1][0], fx[-1][1], hi, hi + sp)] + [(a, b, hi - fl, hi) for k, (a, b) in enumerate(fx) if k % 2 == 1]
    pocket = (fx[0][0] - margin, fx[-1][1] + margin, lo - sp - margin, hi + sp + margin)
    xc = (fx[0][0] + fx[-1][1]) / 2
    y0 = hi + sp + 30.0
    ln, sl = line_out(xc - 10, xc + 10, y0 + 20, None, "+y", pocket[3])
    return dict(metal={"pad1": pad1, "pad2": pad2, "res": [(xc - 40, xc + 40, y0, y0 + 20), ln]}, cuts=[pocket, sl],
                leads={"pad1": lead(-10.0), "pad2": lead(10.0)}, junction=(-AT, AT, -TIP, TIP), bem_cuts=[pocket], grounded=False)


SHAPES = dict(cross=cross, comb=comb)


def mm(lay: dict) -> dict:
    f = lambda r: tuple(1e-3 * v for v in r)                 # noqa: E731
    return dict(metal={k: [f(r) for r in rs] for k, rs in lay["metal"].items()}, cuts=[f(c) for c in lay["cuts"]],
                leads={k: [(1e-3 * x, 1e-3 * y) for x, y in p] for k, p in lay["leads"].items()}, junction=f(lay["junction"]))


def cq(names, C, grounded: bool) -> float:
    from generic_cell_builder import qubit
    return float(C[0, 0]) if grounded else qubit(names, C)["Cq"]


def palace(name: str) -> dict:
    from generic_cell_builder import matrix
    lay = SHAPES[name]()
    out = []
    for rep in range(2):
        C = []
        for d in (-0.0015, 0.0015):
            run = N.solve("static", 0, 0, 0.0, 0.005, 0.80, cores=3, grow=d, leads=True, design="generic", max_gb=12.0, fix_tips=True, layout=mm(lay),
                          tag=f"shape_{name}_rep{rep}_grow{d * 1e3:+.1f}")
            (run / "names.json").write_text(json.dumps([m for m in N.ORDER if m in lay["metal"]]))
            C.append(cq(*matrix(run), lay["grounded"]) + 2.0)
        out.append(dict(Cq=C, X=math.log(C[1] / C[0]) / 3.0))
        print(f"{name}: mesh {rep}: Cq {C[0]:.3f} / {C[1]:.3f} fF, X {100 * out[-1]['X']:.3f} % per um", flush=True)
    return dict(pairs=out, X=float(np.mean([p["X"] for p in out])), Cq_mid=float(np.mean([math.sqrt(p["Cq"][0] * p["Cq"][1]) for p in out])))


def steps(p):
    """A lead as three steps of its taper (as bem_split.layout_generic), reaching 3 um into its conductor."""
    xp = abs(p[0][0])
    e = np.linspace(AT, xp, 4)
    s = np.sign(p[0][0])
    out = []
    for u, v in zip(e[:-1], e[1:]):
        half = TIP + (BASE - TIP) * ((u + v) / 2 - AT) / (xp - AT)
        top = v + 3 if v == xp else v
        out.append((-top, -u, -half, half) if s < 0 else (u, top, -half, half))
    return out


def bem_layout(lay: dict) -> dict:
    """The solver's own cell: the qubit's cuts only (lines beyond them are ground), the coupler clipped 10 um into the ground, held at 0 V."""
    r = np.array(lay["bem_cuts"])
    box = (r[:, 0].min() - 10, r[:, 1].max() + 10, r[:, 2].min() - 10, r[:, 3].max() + 10)
    clip = lambda q: (max(q[0], box[0]), min(q[1], box[1]), max(q[2], box[2]), min(q[3], box[3]))       # noqa: E731
    tied = [clip(q) for q in lay["metal"]["res"]]
    tied = [q for q in tied if q[1] > q[0] and q[3] > q[2]]
    return dict(cuts=lay["bem_cuts"], pads=[lay["metal"]["pad1"], lay["metal"].get("pad2", [])], tied={"readout and drive": tied},
                leads=[steps(lay["leads"]["pad1"]), steps(lay["leads"]["pad2" if "pad2" in lay["leads"] else "ground"])],
                lead_owner=[0, 2 if lay["grounded"] else 1], grounded=lay["grounded"])


def grid(b: dict, first: float, ratio: float):
    import bem_split as B
    rects = b["cuts"] + sum(b["pads"], []) + sum(b["leads"], []) + sum(b["tied"].values(), [])
    r = np.array(rects)
    x0, x1, y0, y1 = r[:, 0].min(), r[:, 1].max(), r[:, 2].min(), r[:, 3].max()
    X = B._lines(np.r_[x0 - B.FRAME, r[:, :2].ravel(), x1 + B.FRAME], first, ratio, 80.0)
    Y = B._lines(np.r_[y0 - B.FRAME, r[:, 2:].ravel(), y1 + B.FRAME], first, ratio, 80.0)
    x, y = (X[1:] + X[:-1]) / 2, (Y[1:] + Y[:-1]) / 2
    own_ = np.full((len(x), len(y)), 2)
    region = np.full((len(x), len(y)), "ground", dtype=object)
    inside = lambda q: np.ix_((x > q[0]) & (x < q[1]), (y > q[2]) & (y < q[3]))           # noqa: E731
    for q in b["cuts"]:
        own_[inside(q)] = -1; region[inside(q)] = "bare"
    for name, rs in b["tied"].items():
        for q in rs:
            own_[inside(q)] = 2; region[inside(q)] = name
    for k in (0, 1):
        for q in b["pads"][k]:
            own_[inside(q)] = k; region[inside(q)] = "pads"
        for q in b["leads"][k]:
            own_[inside(q)] = b["lead_owner"][k]; region[inside(q)] = "leads"
    return X, Y, own_, region


def bem(name: str, count: bool = False) -> dict:
    import bem_split as B
    b = bem_layout(SHAPES[name]())
    X, Y, o, r = grid(b, 0.1, 3.2)
    print(f"{name}: {len(X) - 1} x {len(Y) - 1} lines, {int((o >= 0).sum())} charged cells, matrix {8 * (o >= 0).sum() ** 2 / 1e9:.1f} GB", flush=True)
    if count:
        return {}
    import generic_exact as E
    res = B.split(X, Y, o, r, solver=E.solve1 if b["grounded"] else E.solve)      # the grounded cross: its island against everything else
    res.update(first=0.1, ratio=3.2)
    return res


def table() -> dict:
    from edgerule import participation
    from generic_exact import ES, LAYER
    out = {}
    for name in SHAPES:
        p, e = HERE / f"shapes_generic_{name}_palace.json", HERE / f"shapes_generic_{name}_bem.json"
        if not p.exists():
            continue
        d = json.loads(p.read_text())
        rule = participation(d["X"], LAYER, ES)
        o = dict(drawing=SHAPES[name].__doc__ or "", X=d["X"], pairs=d["pairs"], Cq_mid=d["Cq_mid"], rule=rule)
        if e.exists():
            x = json.loads(e.read_text())
            o.update(exact=x["total"], rule_over_exact=rule / x["total"] - 1, bem_Cq=x["Cq"], exact_regions={k: v["fraction"] for k, v in x["regions"].items()})
        out[name] = o
        print(name, {k: (round(v, 5) if isinstance(v, float) else v) for k, v in o.items() if k not in ("pairs", "exact_regions", "drawing")})
    out["how"] = ("Palace statics at 5 um edges (reach 0.8 mm), metal grown by +-1.5 um with the junction gap held, two mesh pairs, Cq with a 2 fF junction "
                  "(the cross: the island's own capacitance, everything else at 0 V; the comb: across the junction, both islands floating); exact field "
                  "from the boundary-element solver (first cell 0.1 um, ratio 3.2), the coupler held at 0 V and its line beyond the cuts left out.")
    (HERE / "shapes_generic.json").write_text(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    what = sys.argv[1]
    names = [a for a in sys.argv[2:] if a in SHAPES] or list(SHAPES)
    if what == "palace":
        for nm in names:
            (HERE / f"shapes_generic_{nm}_palace.json").write_text(json.dumps(palace(nm), indent=1))
    elif what == "bem":
        for nm in names:
            res = bem(nm, "count" in sys.argv)
            if res:
                (HERE / f"shapes_generic_{nm}_bem.json").write_text(json.dumps(res, indent=1))
                print(nm, "exact total", res["total"], {k: round(v["fraction"], 3) for k, v in res["regions"].items()}, flush=True)
    else:
        table()
