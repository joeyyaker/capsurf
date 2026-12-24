# Surface participation from two capacitance calculations

Code, data and figures for the paper *Surface participation of superconducting circuits from two capacitance calculations* (J. Yaker and N. Dirnegger, 2026), [arXiv:2612.38566](https://arxiv.org/abs/2612.38566).

**The rule in one line.** Solve a layout's capacitance once with every metal edge moved in by b and once moved out by b. With X = ln(C₊/C₋)/2b, the share of electric energy in a thin lossy surface layer is

p = (t/π) · ε_eff/(ε₀+ε_s) · X · [ln(0.6/X) + c],

where c belongs to the fabrication process. No mesh has to resolve the nanometre layer or the film edge.

**Install the package alone:** `pip install capsurf` (Python 3.10 or later; numpy and scipy). Then `capsurf less.csv more.csv --b 1.5`. Start with the notebooks in [`tutorial/`](tutorial/README.md).

## What is here

| Folder | What it holds |
|---|---|
| `capsurf/` | The rule as a small Python package (`python -m capsurf less.csv more.csv --b 1.5`), its examples and their data |
| `paper/` | `main.tex`, `refs.bib`, the figures, `numbers.json` (every number quoted in the text), `build.sh` |
| `scripts/` | `make_figures.py` (all figures and numbers, about a minute on one core), `independent_reference.py` |
| `data/fem/` | Summaries of finite-element runs (Palace) that two figures use; how they were made is in `provenance/` |
| `data/bem/` | Boundary-element results for thick metal |
| `tutorial/` | Three short notebooks (quick start, a design decision, the QCap route) and a longer walk-through; see its `README.md` |
| `tests/` | Unit tests of the rule, a test that every tutorial notebook runs, and a test that the figures script reproduces `numbers.json` |
| `provenance/` | The scripts that produced `data/`. Reference only: they need the Palace and NGSolve setup of the original project |
| `arxiv/` | `make_arxiv.sh`, which assembles the source package for arXiv (it uploads nothing) |

## Run it

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
pytest tests                          # rule, tutorial, figures
python scripts/make_figures.py        # writes paper/figures/*.pdf and paper/numbers.json
sh paper/build.sh                     # also needs a LaTeX install with REVTeX 4.2
```

`sh paper/build.sh` compiles a clean copy in `build/paper/`.

## Figure by figure

| Figure | File | Made by | Reads |
|---|---|---|---|
| 1, where the rule fits | `paper/figures/fit.tex` | drawn in TikZ | nothing |
| 2, the method on one layout | `steps_offset.tex`, `steps_chain.tex` (a, d); `steps_c.pdf`, `steps_gain.pdf` (b, c) | TikZ; `scripts/make_figures.py` | `data/fem/step_sweep.json`, `data/systems/grow_difference_g1_100.npz` |
| 3, why the rule works | `why_edge.tex` (a); `why_lines.pdf` (b) | TikZ; `scripts/make_figures.py` | closed forms |
| 4, the rule against 135 references | `checks.pdf` | `scripts/make_figures.py` | `capsurf/examples/{wang2015,film_thickness,second_chip_cap_cut3nm}.json`, `data/bem/thick_metal_results.txt`, `provenance/p3/results.json`, `data/fem/{shapes_generic,gap_family}.json`, `paper/independent_reference.json` |
| 5, the solved qubit layouts | `systems.pdf` | `scripts/systems_figure.py` | `data/systems/` |
| 6, six qubit layouts against boundary elements | `cells.pdf` | `scripts/make_figures.py` | `data/fem/generic_runs_*.json`, `generic_fixed_tips_*.json`, `data/bem/bem_split.json`, `paper/independent_reference.json` |
| 7, choosing the step and the mesh | `choose.pdf` | same | `data/fem/{step_sweep,coarse_generic}.json` |
| 8, the pad gap at fixed capacitance | `trend.pdf` | same | `data/fem/gap_family.json` |

## Citation and license

Please cite the paper, [arXiv:2612.38566](https://arxiv.org/abs/2612.38566) (see `CITATION.cff`). The code and data of version 1.0.0 are archived at https://doi.org/10.5281/zenodo.25557635.

- **Code:** MIT License, see `LICENSE`.
- **Paper** (the text and figures in `paper/`, and the PDF built from them): © 2026 the authors, all rights reserved. The MIT License does not cover it; it is here so that the numbers and figures can be checked and rebuilt. Release archives (the zip files on GitHub and Zenodo) leave out its text; clone the repository to build the PDF.
