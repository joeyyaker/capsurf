"""make_figures.py runs from the committed data and reproduces numbers.json (the numbers quoted in the paper)."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("matplotlib")
ROOT = Path(__file__).resolve().parents[1]


def test_numbers_reproduce(tmp_path):
    before = json.loads((ROOT / "paper/numbers.json").read_text())
    subprocess.run([sys.executable, str(ROOT / "scripts/make_figures.py")], check=True, capture_output=True, timeout=600)
    after = json.loads((ROOT / "paper/numbers.json").read_text())
    assert after.keys() == before.keys()
    for key in before:
        assert _close(after[key], before[key]), key


def _close(a, b, rel=1e-8):
    """equal, numbers to 1e-8: other numpy and scipy versions move the last digits (2e-10 seen on Python 3.13, numpy 2.5)"""
    if isinstance(b, dict):
        return isinstance(a, dict) and a.keys() == b.keys() and all(_close(a[k], b[k], rel) for k in b)
    if isinstance(b, list):
        return isinstance(a, list) and len(a) == len(b) and all(_close(x, y, rel) for x, y in zip(a, b))
    if isinstance(b, float) or isinstance(a, float):
        return abs(a - b) <= rel * max(abs(a), abs(b)) + 1e-300
    return a == b
