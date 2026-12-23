"""Palace results next to the HFSS ones in ``results/summary.json``.

    build/venv/bin/python compare.py runs/eigen_e16_j04_p2 [more runs ...]

Writes ``compare.json`` into each run folder and prints one table per run.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from twochip.epr_analysis import epr_spectrum_signed   # noqa: E402

SUMMARY = json.loads((HERE.parent / "results" / "summary.json").read_text())
ELEMENTS = ("jj_A", "jj_B", "bond")            # Palace lumped ports 1, 2, 3
LABELS = ("QA", "QB", "bus")


def table(path: Path) -> list[dict]:
    with open(path) as fh:
        rows = list(csv.reader(fh))
    head = [h.strip() for h in rows[0]]
    return [dict(zip(head, map(float, r))) for r in rows[1:] if r]


def three_modes(p: np.ndarray) -> list:
    """Rows of qubit A, qubit B and the bus in a table of junction and bond shares [mode, element].

    A solve may return more modes than asked for. The bus is the one with the most energy in the bond."""
    qa, qb = int(np.argmax(p[:, 0])), int(np.argmax(p[:, 1]))
    return [qa, qb, max((m for m in range(len(p)) if m not in (qa, qb)), key=lambda m: p[m, 2])]


def read_eigen(run: Path) -> dict:
    post = run / "postpro" if (run / "postpro").is_dir() else run   # or one AMR pass
    eig, epr = table(post / "eig.csv"), table(post / "port-EPR.csv")
    volt, dom = table(post / "port-V.csv"), table(post / "domain-E.csv")
    n = len(eig)
    f = np.array([r["Re{f} (GHz)"] for r in eig]) * 1e9
    Q = np.array([r["Q"] for r in eig])
    p_signed = np.array([[epr[m][f"p[{j}]"] for j in (1, 2, 3)] for m in range(n)])
    V = np.array([[volt[m][f"Re{{V[{j}]}} (V)"] + 1j * volt[m][f"Im{{V[{j}]}} (V)"]
                   for j in (1, 2, 3)] for m in range(n)])
    p = np.abs(p_signed)
    # Sign of each element's voltage relative to the element that dominates the
    # mode. Taken from the complex voltages: the sign Palace puts on p[j] is that
    # of Re(I), which is near zero for the almost-real field of a low-loss mode.
    ref = V[np.arange(n), np.argmax(p, axis=1)]
    signs = np.sign(np.real(V * np.conj(ref)[:, None])).astype(int)
    U = np.array([r["E_elec (J)"] + r["E_cap (J)"] for r in dom])
    order = three_modes(p)                       # anything else is reported, not dropped in silence
    if n > 3:
        print(f"note: {run.name} has extra modes at", [round(float(f[m]) / 1e9, 3) for m in range(n) if m not in order], "GHz",
              file=sys.stderr)
    p_diel = np.array([[dom[m][f"p_elec[{i}]"] for i in (1, 2, 3, 4)] for m in range(n)])
    return dict(
        f=f[order], Q=Q[order], p=p[order], signs=signs[order],
        palace_port_signs=np.sign(p_signed)[order].astype(int),
        magnetic_share=(np.array([r["E_mag (J)"] for r in dom]) / U)[order],
        inductive_share=(np.array([r["E_ind (J)"] for r in dom]) / U)[order],
        p_substrate=(p_diel[:, 0] + p_diel[:, 1])[order])


def hamiltonian(f, p, signs) -> dict:
    """Dressed frequencies and shifts, through the project's own signed EPR step."""
    lj = SUMMARY["em"]["Lj"]
    sp = epr_spectrum_signed(f, np.asarray(p)[:, :2], np.asarray(signs)[:, :2],
                             [lj["A"], lj["B"]])
    chi = sp["chi"]
    return dict(f_dressed=sp["f_dressed"], alpha=[chi[0, 0], chi[1, 1]],
                zz=chi[0, 1], chi_qb=[chi[0, 2], chi[1, 2]])


def rows(run: Path):
    em = SUMMARY["em"]
    pal = read_eigen(run)
    out = []

    def add(name, unit, hfss, palace, mode="rel"):
        for lab, h, q in zip(LABELS if len(hfss) == 3 else ("QA", "QB"), hfss, palace):
            diff = (q / h - 1) * 100 if mode == "rel" else q - h
            out.append(dict(quantity=name, label=lab, unit=unit, hfss=float(h),
                            palace=float(q), diff=float(diff), diff_kind=mode))

    add("linear frequency", "GHz", np.array(em["f_linear"]) / 1e9, pal["f"] / 1e9)
    add("loaded Q", "1e3", np.array(em["Q_loaded"]) / 1e3, pal["Q"] / 1e3)
    add("participation (own element)", "", np.diag(np.array(em["p"])), np.diag(pal["p"]), "abs")
    add("substrate electric share", "", em["p_substrate"], pal["p_substrate"], "abs")
    add("magnetic energy share", "", em["field_magnetic_share"], pal["magnetic_share"], "abs")

    signs_h = np.array(em["signs"])                               # [mode, (A, B)]
    hf = hamiltonian(np.array(em["f_linear"]), em["p"], signs_h)
    pl = hamiltonian(pal["f"], pal["p"], pal["signs"])
    add("dressed frequency", "GHz", np.array(hf["f_dressed"]) / 1e9,
        np.array(pl["f_dressed"]) / 1e9)
    add("anharmonicity", "MHz", np.array(hf["alpha"]) / 1e6, np.array(pl["alpha"]) / 1e6)
    add("qubit-bus shift", "kHz", np.array(hf["chi_qb"]) / 1e3, np.array(pl["chi_qb"]) / 1e3)
    out.append(dict(quantity="static ZZ", label="QA-QB", unit="kHz", hfss=hf["zz"] / 1e3,
                    palace=pl["zz"] / 1e3, diff=(pl["zz"] / hf["zz"] - 1) * 100,
                    diff_kind="rel"))
    same = (signs_h[:, 0] * signs_h[:, 1]) == (pal["signs"][:, 0] * pal["signs"][:, 1])
    meta = dict(
        relative_sign_matches_hfss={k: bool(v) for k, v in zip(LABELS, same)},
        sign_from_voltage_AB=(pal["signs"][:, 0] * pal["signs"][:, 1]).tolist(),
        sign_from_port_EPR_AB=(pal["palace_port_signs"][:, 0]
                               * pal["palace_port_signs"][:, 1]).tolist(),
        hfss_sign_AB=(signs_h[:, 0] * signs_h[:, 1]).tolist(),
        inductive_share=pal["inductive_share"].tolist(), p_matrix=pal["p"].tolist())
    return out, meta


def main() -> None:
    for arg in sys.argv[1:]:
        run = Path(arg)
        out, meta = rows(run)
        stats = json.loads((run / "stats.json").read_text())
        (run / "compare.json").write_text(json.dumps(dict(rows=out, **meta), indent=1))
        tets = (stats.get("mesh") or {}).get("tets")
        print(f"\n== {run.name}: {tets} tets, order {stats['order']}, "
              f"{stats['seconds']} s, peak {stats['peak_memory_gb']} GB")
        for r in out:
            d = f"{r['diff']:+.2f} %" if r["diff_kind"] == "rel" else f"{r['diff']:+.4f}"
            print(f"  {r['quantity']:28s} {r['label']:5s} HFSS {r['hfss']:12.5g}  "
                  f"Palace {r['palace']:12.5g} {r['unit']:4s} {d}")
        print("  relative junction signs match HFSS:", meta["relative_sign_matches_hfss"],
              "| Palace p[] signs give", meta["sign_from_port_EPR_AB"],
              "vs voltages", meta["sign_from_voltage_AB"])


if __name__ == "__main__":
    main()
