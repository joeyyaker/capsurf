"""The tutorial notebooks still run, from the files in this repository."""
import importlib.util
import json
import os
from pathlib import Path

import pytest

matplotlib = pytest.importorskip("matplotlib")
ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "tutorial" / "edge-rule-tutorial.ipynb"
SHORT = sorted((ROOT / "tutorial").glob("[0-9]-*.ipynb"))


def test_tutorial_runs(monkeypatch):
    matplotlib.use("Agg")
    monkeypatch.chdir(NOTEBOOK.parent)
    space = {"__name__": "tutorial"}
    for cell in json.loads(NOTEBOOK.read_text())["cells"]:
        if cell["cell_type"] == "code":
            exec(compile("".join(cell["source"]), NOTEBOOK.name, "exec"), space)
    matplotlib.pyplot.close("all")


def test_short_notebooks_are_there():
    assert len(SHORT) == 3


@pytest.mark.parametrize("path", SHORT, ids=lambda p: p.stem)
def test_short_notebook_runs(path, monkeypatch):
    nbformat = pytest.importorskip("nbformat")
    nbclient = pytest.importorskip("nbclient")
    if "qcap" in path.stem and not all(importlib.util.find_spec(m) for m in ("squadds", "torch")):
        pytest.skip("SQuADDS with PyTorch is not installed (tutorial/requirements-qcap.txt)")
    monkeypatch.setenv("PYTHONPATH", str(ROOT))                                 # the kernel imports this repository's capsurf
    book = nbformat.read(path, as_version=4)
    nbclient.NotebookClient(book, timeout=600, kernel_name="python3", resources={"metadata": {"path": str(path.parent)}}).execute()
