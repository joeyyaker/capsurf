# CapSurf tutorial

Surface participation of superconducting qubits from two capacitance calculations: a short, runnable introduction to the method of J. Yaker and N. Dirnegger, *Surface participation of superconducting circuits from two capacitance calculations* (2026, [arXiv:2612.38566](https://arxiv.org/abs/2612.38566)) and the `capsurf` package.

## The method

1. Offset every metal edge of the layout by −b and by +b (b of about a micrometre), ground plane included, with the junction gap kept.
2. Solve the two capacitances C₋ and C₊ with any solver that makes the same error on both layouts.
3. X = ln(C₊/C₋)/2b.
4. The participation of a thin surface layer is p = K X ln(R/r₀). Here K is set by the layer's thickness and permittivity, R ≈ 0.6/X, and r₀ is one length per fabrication process.

The same X gives the frequency shift from over-etching: δf/f = ½Xδ.

## Notebooks

| Notebook | What it shows | Needs |
|---|---|---|
| [1-quick-start](1-quick-start.ipynb) | The paper's worked example: X, the participation, the etch shift and a lifetime. Then the command line on a solver's two matrices | the repository's `requirements.txt` |
| [2-a-design-decision](2-a-design-decision.ipynb) | Offset and solve a two-pad qubit with the package's small solver, check against a direct field calculation, and choose the pad gap at fixed capacitance | `requirements.txt` |
| [3-qcap](3-qcap.ipynb) | The fast route: a layout built in shapely, offset, and two QCap predictions in about a second | also `requirements-qcap.txt`, Python 3.10 to 3.13 |
| [edge-rule-tutorial](edge-rule-tutorial.ipynb) | The long walk-through: where each step comes from, and the checks behind it | `requirements.txt` |

## Install and run

From the top of the repository:

```bash
python -m venv .venv && . .venv/bin/activate      # Python 3.10 or later
pip install -r requirements.txt                    # numpy, scipy, matplotlib, JupyterLab
pip install .                                      # capsurf itself
pip install -r tutorial/requirements-qcap.txt      # only for notebook 3: PyTorch, Python 3.10 to 3.13
jupyter lab tutorial
```

`pytest tests/test_tutorial.py` runs every notebook from start to end. Notebook 3 is skipped when SQuADDS is not installed.

## Where the rule applies

- **Layers:** the layer under the metal (metal–substrate) and the layer on the bare substrate (substrate–air). The layer on top of the metal needs a constant measured on the same process.
- **Leads:** junction leads narrower than about 1 µm are outside the rule.
- **Shapes:** where gap and width differ by more than a factor of ten, give them to `participation(..., gap=, width=)` so that R comes from the dimensions.

The paper's data, figures and tests are described in the [main README](../README.md).
