"""The rule against references that do not borrow its slope.

    python independent_reference.py [--cells generic|old] [--beta 0.17] [--results DIR] [--out DIR] [--scatter S]

Why: a reference that carries each mesh down to r0 with the slope X that the rule itself uses (the fixed slope) is about half the rule's own term,
which flatters the comparison.  So the reference of Fig. 6 is also made without it.

1. Palace (generic_runs_*.json, four meshes per element size): a straight line through all meshes in ln(beta h), slope and intercept both free.
   beta is the mesh cut-off over the element size: 0.17 for the cells (3D, beside open gaps; the default), 0.107 for the straight line of Sec. IV B
   (2D, open_solver/mesh_cutoff.json; cellsets.BETA_LINE).  The error bar is that of the line for the scatter between meshes of one setting,
   pooled over all settings (or --scatter).  No solve.
2. The boundary-element solver (bem_split.json; bem_own_X.json for its own X): the edge strength is read from its own charge between 0.3 and
   1.2 um instead of from X.  Solved by bem_split.py; nothing is solved here.

``--cells old`` redoes the earlier cells into old_cells/ (the development repository only; ``solve`` reruns their second solver, minutes, 2 threads).
Writes independent_reference.json.  The same file runs in the development repository (docs/papers/edge-rule/) and capsurf (scripts/).
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cellsets as cs                                                                                            # noqa: E402

ARGS = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ARGS.add_argument("--cells", choices=("generic", "old"), default="generic")
ARGS.add_argument("--beta", type=float, help=f"mesh cut-off over element size (default {cs.BETA_CELLS} for the generic cells; the old cells used {cs.BETA_LINE})")
ARGS.add_argument("--results", help="folder searched first for the results files")
ARGS.add_argument("--out", type=Path, help="folder of independent_reference.json (default: beside main.tex; old_cells/ for --cells old)")
ARGS.add_argument("--scatter", type=float, help="relative scatter of one mesh (default: pooled from the runs)")
ARGS.add_argument("--partial", action="store_true", help="leave out cells whose runs are not complete yet")
ARGS.add_argument("solve", nargs="?", help="old cells only: rerun the second solver")


def complete(v: dict) -> bool:
    return all(v.get(k) for k in ("X_leads", "X_noleads")) and all(len(v.get(k, {})) >= 2 for k in ("leads", "noleads"))


def main(args) -> dict:
    out_dir = args.out or (cs.HERE if args.cells == "generic" else cs.HERE / "old_cells")
    out_dir.mkdir(parents=True, exist_ok=True)
    file = out_dir / "independent_reference.json"
    if args.cells == "old":
        import cellset_old as OLD
        out = json.loads(file.read_text()) if file.exists() else {}
        out["palace"] = OLD.palace(args.beta)
        file.write_text(json.dumps(out, indent=1))
        if args.solve == "solve":
            out["second_solver"] = {}
            for leads in (False, True):
                out["second_solver"]["leads" if leads else "no leads"] = OLD.second_solver(leads)
                file.write_text(json.dumps(out, indent=1))
        return out
    res = cs.Results(args.results)
    runs = res.runs()
    if not runs:
        sys.exit("generic_runs_*.json not found")
    names = [c for c, *_ in cs.GENERIC["cells"] if c in runs and complete(runs[c])]
    missing = [c for c, *_ in cs.GENERIC["cells"] if c not in names]
    if missing and not args.partial:
        sys.exit(f"generic_runs_*.json: cells not complete yet {missing} (X with and without leads, eigenmodes on at least two element sizes); --partial leaves them out")
    beta = cs.BETA_CELLS if args.beta is None else args.beta
    spread = cs.scatter(runs, names) if args.scatter is None else args.scatter
    bem = res.bem()
    own = res.json("bem_own_X.json", "the solver's own X") if res.path("bem_own_X.json") else None
    out = dict(settings=dict(cells="generic", beta=beta, scatter=spread, r0_um=cs.R0, K_um=cs.K, junction_fF=cs.JUNCTION, missing_cells=missing,
                             bias_cell=cs.GENERIC["bias"]),
               palace=cs.palace(runs, names, beta, spread))
    out["boundary_elements"] = cs.second_solver(bem, own, names)
    b = cs.GENERIC["bias"]
    out["second_solver"] = {k: out["boundary_elements"][f"{b}, {k}"] for k in ("leads", "no leads") if f"{b}, {k}" in out["boundary_elements"]}
    file.write_text(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    args = ARGS.parse_args()
    out = main(args)
    for k, v in out["palace"].items():
        print(f"{k:22s} rule {v['rule'] * 1e4:.3f}e-4 | its slope borrowed {v['fixed_slope'] * 1e4:.3f} ({100 * (v['rule'] / v['fixed_slope'] - 1):+.1f} %, {100 * v['borrowed']:.0f} % of it borrowed)"
              f" | free slope {v['free_slope'] * 1e4:.3f} +- {v['free_error'] * 1e4:.3f} ({100 * (v['rule'] / v['free_slope'] - 1):+.1f} %), free slope / rule's {v['slope_ratio']:.2f}")
    for k, v in out.get("boundary_elements", {}).items():
        print(f"{k:22s} boundary elements {v['own_edge'] * 1e4:.3f}e-4" + (f", rule on its own X {100 * (v['rule'] / v['own_edge'] - 1):+.1f} %" if "rule" in v else ""))
    if out.get("settings", {}).get("missing_cells"):
        print("cells missing from generic_runs:", out["settings"]["missing_cells"], file=sys.stderr)
