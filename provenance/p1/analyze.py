"""Collect P1: X from QCap, QCap-Fast, QCap's prior and Palace; the rule's shares; Palace's direct shares on the subset.

    .venv-qcap/bin/python -I analyze.py          # reads layouts.json, qcap.json, runs/*/result.json; writes results.json

X = ln(Cq+ / Cq-) / 2b with Cq the capacitance the junction sees, couplers floating (common.qubit_c). Errors of a model are
read against Palace on the same polygons. Direct shares (subset): eigenmode on meshes with elements h at the edges, then
(a) the draft's correction of the finest mesh, p_h + K X ln(beta h / r0) with Palace's X, and (b) a free straight-line
extrapolation in ln h over all meshes, which shares nothing with the rule but beta.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as CM                                         # noqa: E402

H_LIST = (2.5, 1.5, 1.0)                                    # element sizes at the edges of the static meshes, um
MODELS = ("QCap", "QCap-Fast", "prior")


def palace_c(name, v, h):
    p = CM.RUNS / f"static_{name}_{v}_h{h:g}" / "result.json"
    return json.loads(p.read_text()) if p.exists() else None


def q3d_c(meta) -> dict:
    """Q3D's Maxwell matrices (fF, ground first) of the unmodified base drawings that have a public label."""
    lb = pd.concat([pd.read_parquet(CM.DATA / f"labels/labels-{s}.parquet") for s in ("train", "val")])
    out = {}
    for n, m in meta.items():
        x = lb[lb.design_id == m["design_id"]]
        if m["modified"] or x.empty:
            continue
        k = int(max(x.a_idx.astype(int).max(), x.b_idx.astype(int).max())) + 1
        C = np.zeros((k, k))
        for _, r in x.iterrows():
            a, b = int(r.a_idx), int(r.b_idx)
            C[a, b] = C[b, a] = float(r.C_fF)
        names = {int(r.a_idx): r.net_a for _, r in x.iterrows()}
        out[n] = dict(C=C, names=[names[i] for i in range(k)])
    return out


def cq_model(rec, pads):
    C = np.array(rec["C_fF"])[1:, 1:]                      # ground plane is the reference
    return CM.qubit_c(C, pads)


def free_fit(hs, ps, where, beta=CM.BETA_MESH):
    """p_h = A + B ln(1 / (beta h)); share at r0 = A + B c."""
    x = np.log(1 / (beta * np.array(hs)))
    B, A = np.polyfit(x, ps, 1)
    return float(A + B * CM.CONST[where]), float(B)


def main() -> None:
    meta = CM.load("layouts.json")
    qcap = CM.load("qcap.json")
    q3d = q3d_c(meta)
    rows, out = [], {}
    for n, m in meta.items():
        pads = m["pads"]
        rec = dict(family=m["family"], kind=m["kind"], design_id=m["design_id"], modified=m["modified"], pads=pads,
                   grounded=m["grounded"], n_conductors=m["n_conductors"], min_gap_um=m["min_gap_um"])
        runs = {h: {v: palace_c(n, v, h) for v in ("m", "0", "p")} for h in H_LIST}
        done = [h for h in H_LIST if all(r is not None for r in runs[h].values())]
        if 1.5 not in done:
            continue
        Cq = {f"Palace_h{h:g}": [CM.qubit_c(np.array(runs[h][v]["C_fF"]), pads) for v in ("m", "0", "p")] for h in done}
        # The reference: a mesh errs as if the metal were grown by a length in proportion to h, so C is linear in h; from 1.5 and 1 um.
        if 1.0 in done:
            Cq["Palace"] = [3 * a - 2 * b for a, b in zip(Cq["Palace_h1"], Cq["Palace_h1.5"])]
        else:
            Cq["Palace"] = list(Cq["Palace_h1.5"])
        rec["palace_reference"] = "extrapolated from h = 1.5 and 1 um" if 1.0 in done else "h = 1.5 um"
        pal = runs[1.5]
        for mod in MODELS:
            if all(f"{n}_{v}" in qcap for v in ("m", "0", "p")):
                Cq[mod] = [cq_model(qcap[f"{n}_{v}"][mod], pads) for v in ("m", "0", "p")]
        if n in q3d:
            Cq["Q3D_base"] = CM.qubit_c(q3d[n]["C"][1:, 1:], pads)
        X = {k: CM.slope(c[0], c[2]) for k, c in Cq.items() if isinstance(c, list)}
        rec.update(Cq_fF=Cq, X_per_um=X)
        rec["X_error"] = {k: X[k] / X["Palace"] - 1 for k in X if k != "Palace"}
        rec["C_log_error"] = {k: [math.log(Cq[k][i] / Cq["Palace"][i]) for i in range(3)] for k in MODELS if k in Cq}
        rec["rule"] = {k: {w: CM.rule(X[k], w) for w in ("MS", "SA")} for k in X}
        rec["seconds"] = dict(Palace_static=[pal[v]["seconds"] for v in ("m", "0", "p")], Palace_tets=[pal[v]["tets"] for v in ("m", "0", "p")],
                              **{k: [qcap[f"{n}_{v}"][k]["seconds"] for v in ("m", "0", "p")] for k in MODELS if f"{n}_0" in qcap})
        # direct shares
        eig = sorted((json.loads(p.read_text()) for p in CM.RUNS.glob(f"eigen_{n}_h*/result.json")), key=lambda r: -r["h"])
        if eig:
            hs = [r["h"] for r in eig]
            d = dict(h_um=hs, f_GHz=[r["f_GHz"] for r in eig], Lj_nH=eig[0]["Lj_nH"], seconds=[r["seconds"] for r in eig],
                     tets=[r["tets"] for r in eig], peak_memory_gb=[r["peak_memory_gb"] for r in eig])
            for w in ("MS", "SA"):
                ps = [r[f"p_{w}"] for r in eig]
                d[f"p_{w}_mesh"] = ps
                d[f"p_{w}_corrected"] = [CM.refine(p, X["Palace"], h, w) for p, h in zip(ps, hs)]
                d[f"p_{w}_corrected_3d"] = [CM.refine(p, X["Palace"], h, w, CM.BETA_3D) for p, h in zip(ps, hs)]
                if len(hs) >= 2:
                    d[f"p_{w}_free"], slope_fit = free_fit(hs, ps, w)
                    d[f"p_{w}_free_3d"], _ = free_fit(hs, ps, w, CM.BETA_3D)
                    d[f"{w}_slope_ratio"] = slope_fit / (CM.K[w] * X["Palace"])
            d["p_MA_mesh"] = [r["p_MA"] for r in eig]
            ref = d["p_MS_corrected"][-1]
            d["rule_over_direct_MS"] = {k: rec["rule"][k]["MS"] / ref for k in rec["rule"]}
            d["rule_over_direct_MS_3d"] = {k: rec["rule"][k]["MS"] / d["p_MS_corrected_3d"][-1] for k in rec["rule"]}
            if "p_MS_free" in d:
                d["rule_over_free_MS"] = {k: rec["rule"][k]["MS"] / d["p_MS_free"] for k in rec["rule"]}
                d["rule_over_free_MS_3d"] = {k: rec["rule"][k]["MS"] / d["p_MS_free_3d"] for k in rec["rule"]}
                d["rule_over_free_SA_3d"] = {k: rec["rule"][k]["SA"] / d["p_SA_free_3d"] for k in rec["rule"]}
            rec["direct"] = d
        out[n] = rec
        rows.append(dict(name=n, Cq0=Cq["Palace"][1], X_pal=100 * X["Palace"], **{f"dX_{k}": 100 * rec["X_error"].get(k, np.nan) for k in MODELS + tuple(f"Palace_h{h:g}" for h in H_LIST)},
                         **{f"e{s}_{k}": 100 * rec["C_log_error"][k][i] for k in ("QCap",) for i, s in enumerate("m0p")},
                         **({"q3d_vs_pal": 100 * (Cq["Q3D_base"] / Cq["Palace"][1] - 1), "qcap_vs_q3d": 100 * (Cq["QCap"][1] / Cq["Q3D_base"] - 1)} if "Q3D_base" in Cq else {})))
    df = pd.DataFrame(rows).set_index("name")
    pd.set_option("display.width", 250)
    print(df.round(3).to_string())
    summary = {}
    for k in MODELS + tuple(f"Palace_h{h:g}" for h in H_LIST):
        col = df.get(f"dX_{k}")
        if col is None or col.isna().all():
            continue
        e = col.dropna() / 100
        summary[f"X_error_{k}"] = dict(n=int(len(e)), median_abs=float(e.abs().median()), mean=float(e.mean()), sd=float(e.std()),
                                       max_abs=float(e.abs().max()), rms=float(np.sqrt((e ** 2).mean())))
    trained = [n for n in df.index if out[n]["kind"] in ("xmon", "pocket")]
    for k in MODELS:
        for label, idx in (("trained_families", trained), ("quantum_metal", [n for n in df.index if n not in trained])):
            e = df.loc[idx, f"dX_{k}"] / 100
            summary[f"X_error_{k}"][label] = dict(n=len(e), rms=float(np.sqrt((e ** 2).mean())), max_abs=float(e.abs().max()))
    for k in MODELS:
        for w in ("MS", "SA"):
            e = np.array([out[n]["rule"][k][w] / out[n]["rule"]["Palace"][w] - 1 for n in df.index])
            summary[f"rule_{w}_error_{k}"] = dict(rms=float(np.sqrt((e ** 2).mean())), median_abs=float(np.median(np.abs(e))), max_abs=float(np.abs(e).max()))
    msh = [r["mesh_seconds"] for n in df.index for v in ("m", "p") for r in [palace_c(n, v, 1.5)]]
    summary["seconds_palace_pair_h1.5_median"] = float(np.median([sum(palace_c(n, v, 1.5)["seconds"] + palace_c(n, v, 1.5)["mesh_seconds"] for v in ("m", "p")) for n in df.index]))
    em, ep = df["em_QCap"] / 100, df["ep_QCap"] / 100
    summary["QCap_C_errors"] = dict(rms_minus=float(np.sqrt((em ** 2).mean())), rms_plus=float(np.sqrt((ep ** 2).mean())),
                                    correlation=float(np.corrcoef(em, ep)[0, 1]),
                                    rms_difference=float(np.sqrt(((ep - em) ** 2).mean())),
                                    if_independent=float(np.sqrt((em ** 2).mean() + (ep ** 2).mean())),
                                    signal_ln_ratio_median=float(np.median([math.log(out[n]["Cq_fF"]["Palace"][2] / out[n]["Cq_fF"]["Palace"][0]) for n in out])))
    sec = [s for n in out for s in out[n]["seconds"].get("QCap", [])]
    summary["seconds_per_layout"] = dict(QCap_median=float(np.median(sec)), QCap_max=float(np.max(sec)),
                                         Palace_static_median=float(np.median([s for n in out for s in out[n]["seconds"]["Palace_static"]])))
    timing = CM.load("timing.json")                         # time_qcap.py: one model per fresh process
    summary["seconds_per_drawing_fresh_process"] = {m: dict(median=float(np.median(list(t.values()))), max=float(max(t.values())))
                                                    for m, t in timing.items()}
    dsub = {n: r["direct"] for n, r in out.items() if "direct" in r}
    if dsub:
        summary["direct"] = {k: dict(rule_over_corrected=[dsub[n]["rule_over_direct_MS"].get(k) for n in dsub],
                                     rule_over_corrected_3d=[dsub[n]["rule_over_direct_MS_3d"].get(k) for n in dsub],
                                     rule_over_free_MS=[dsub[n].get("rule_over_free_MS", {}).get(k) for n in dsub],
                                     rule_over_free_MS_3d=[dsub[n].get("rule_over_free_MS_3d", {}).get(k) for n in dsub],
                                     rule_over_free_SA_3d=[dsub[n].get("rule_over_free_SA_3d", {}).get(k) for n in dsub]) for k in ("Palace", "QCap", "QCap-Fast", "prior")}
        summary["direct"]["layouts"] = list(dsub)
    print(json.dumps(summary, indent=1))
    CM.save("results.json", dict(constants=dict(t_um=CM.T_LAYER, eps_layer=CM.EPS_L, eps_s=CM.EPS_S, r0_MS_um=CM.R0_MS, c_MS=CM.C_MS,
                                                 c_SA=CM.C_SA, beta=CM.BETA_MESH, beta_3d_P2=CM.BETA_3D, b_um=CM.B, R="0.6/X", K=CM.K, h_static_um=H_LIST,
                                                 domain=dict(substrate_um=CM.T_SUB, vacuum_above_um=CM.H_TOP, vacuum_below_um=CM.H_BOT)),
                                 summary=summary, layouts=out))



def markdown() -> str:
    """The two tables of P1.md, from results.json."""
    R = CM.load("results.json")["layouts"]
    pct = lambda v: f"{100 * v:+.1f}"                                                      # noqa: E731
    lines = ["| Layout | Family | Cq, fF | X Palace, %/um | Palace mesh error in X (h = 1 um) | QCap | QCap-Fast | QCap's prior | QCap C error at -b / 0 / +b, % | p_MS rule, Palace X / QCap X, 1e-4 |",
             "|---|---|---:|---:|---:|---:|---:|---:|---|---|"]
    for n, r in R.items():
        e = r["X_error"]
        ce = " / ".join(f"{100 * v:+.2f}" for v in r["C_log_error"]["QCap"])
        lines.append(f"| {n}{' *' if r['modified'] else ''} | {r['family']} | {r['Cq_fF']['Palace'][1]:.1f} | {100 * r['X_per_um']['Palace']:.2f} | "
                     f"{pct(e.get('Palace_h1', float('nan')))} | {pct(e['QCap'])} | {pct(e['QCap-Fast'])} | {pct(e['prior'])} | {ce} | "
                     f"{1e4 * r['rule']['Palace']['MS']:.3f} / {1e4 * r['rule']['QCap']['MS']:.3f} |")
    lines += ["", "| Layout | h, um | slope / K X | p_MS on finest mesh | corrected, beta 0.107 / 0.17 | free fit, beta 0.107 / 0.17 | rule, Palace X | rule, QCap X | rule (QCap) / corrected 0.107 / 0.17 / free 0.17 | p_SA free 0.17 / rule (QCap) |",
              "|---|---|---:|---:|---|---|---:|---:|---|---|"]
    for n, r in R.items():
        d = r.get("direct")
        if not d:
            continue
        q = r["rule"]["QCap"]["MS"]
        d = {"p_MS_free": float("nan"), "p_MS_free_3d": float("nan"), "p_SA_free_3d": float("nan"), **d}
        lines.append(f"| {n} | {', '.join(f'{h:g}' for h in d['h_um'])} | {d.get('MS_slope_ratio', float('nan')):.2f} | {1e4 * d['p_MS_mesh'][-1]:.3f} | "
                     f"{1e4 * d['p_MS_corrected'][-1]:.3f} / {1e4 * d['p_MS_corrected_3d'][-1]:.3f} | {1e4 * d['p_MS_free']:.3f} / {1e4 * d['p_MS_free_3d']:.3f} | "
                     f"{1e4 * r['rule']['Palace']['MS']:.3f} | {1e4 * q:.3f} | {q / d['p_MS_corrected'][-1]:.3f} / {q / d['p_MS_corrected_3d'][-1]:.3f} / {q / d['p_MS_free_3d']:.3f} | "
                     f"{1e4 * d['p_SA_free_3d']:.3f} / {1e4 * r['rule']['QCap']['SA']:.3f} |")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
    print(markdown())
