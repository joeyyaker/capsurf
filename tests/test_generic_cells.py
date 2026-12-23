"""The generic qubit cell of the paper: its matrices, the command line, and the reference values of Fig. 6 (data/, paper/independent_reference.json)."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from capsurf.__main__ import main, read                                                                                # noqa: E402
from capsurf.examples import generic_cell                                                                              # noqa: E402


def runs():
    out = {}
    for f in sorted((ROOT / "data/fem").glob("generic_runs_*.json")):
        for cell, v in json.loads(f.read_text()).items():
            for part, d in v.items():
                out.setdefault(cell, {}).setdefault(part, {}).update(d)
    return out


def test_bias_cell_and_the_command_line(capsys):
    C, X, p = generic_cell.cell()
    held = json.loads((ROOT / "data/fem/generic_fixed_tips_g1.json").read_text())   # the junction gap held, as in the CSVs (PREDICTIONS 20)
    other = np.mean([r["X"] for r in held.values()])
    assert X == pytest.approx(other, rel=0.02)                                    # its own pair of meshes against the mean of the figure's pairs
    less, more = (str(f) for f in generic_cell.files())
    assert main([less, more, "--b", "1.5", "--es", "11.45", "--r0", "0.0165", "--junction", "2e-15"]) == pytest.approx((X, p), rel=1e-9)
    assert "over-etch" in capsys.readouterr().out
    assert read(less).shape == (6, 6)


def test_independent_reference_reproduces(tmp_path):
    subprocess.run([sys.executable, str(ROOT / "scripts/independent_reference.py"), "--out", str(tmp_path)], check=True, capture_output=True, timeout=300)
    before = json.loads((ROOT / "paper/independent_reference.json").read_text())
    after = json.loads((tmp_path / "independent_reference.json").read_text())
    assert after.keys() == before.keys()
    for key, v in before["palace"].items():
        for k in ("rule", "fixed_slope", "free_slope", "slope_ratio"):
            assert after["palace"][key][k] == pytest.approx(v[k], rel=1e-9), (key, k)


def test_rule_on_the_six_cells():
    """Ranking: more neighbours, more loss, in the rule and in both references."""
    ref = json.loads((ROOT / "paper/independent_reference.json").read_text())["palace"]
    for k in ("rule", "free_slope", "fixed_slope"):
        p = [ref[f"{n}_100, leads"][k] for n in (0, 1, 2, 4, 6)]
        assert all(a < b for a, b in zip(p, p[1:])), k


def test_installed_command_reports_success(monkeypatch, capsys):
    """pyproject.toml's console script runs sys.exit(cli()): anything but None would be a failure code."""
    from capsurf.__main__ import cli
    monkeypatch.setattr(sys, "argv", ["capsurf", *(str(f) for f in generic_cell.files()), "--b", "1.5"])
    assert cli() is None
    assert "over-etch" in capsys.readouterr().out


def test_command_explains_a_wrong_input(monkeypatch):
    """Swapped files and a missing file end with one line, not a traceback."""
    from capsurf.__main__ import cli
    less, more = (str(f) for f in generic_cell.files())
    for files, words in (((more, less), "check which run is which"), (("nope.csv", more), "nope.csv")):
        monkeypatch.setattr(sys, "argv", ["capsurf", *files, "--b", "1.5"])
        with pytest.raises(SystemExit) as stop:
            cli()
        assert str(stop.value).startswith("capsurf: error:") and words in str(stop.value)
