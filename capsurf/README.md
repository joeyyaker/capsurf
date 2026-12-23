# CapSurf: surface loss from two capacitance runs

The derivation and every test are in the paper ([`paper/main.tex`](https://github.com/joeyyaker/capsurf/blob/main/paper/main.tex)); a worked walk-through is the [tutorial](https://github.com/joeyyaker/capsurf/tree/main/tutorial). This page is how to use it and where it fails.

**In:** the capacitance matrix of a drawing, once with every metal edge moved in by a little and once moved out.
**Equation:** p = (t/π) · ε_eff/(ε₀+ε_s) · X · [ln(0.6/X) + c], with X = ∂ln C/∂b.
**Out:** the share of the energy in the lossy surface layers, hence the lifetime they allow.
**Before this, people had to** resolve nanometre layers on a chip of millimetres, join a coarse 3D solve to a fine 2D one, or use a special solver.


Simulation only: every test is against other calculations. The rule is the dielectric counterpart of conductor-loss rules from microwave engineering (Wheeler 1942; Pucel, Massé and Hartwig 1968; the edge stopping distance of Lewin and of Holloway and Kuester), applied to the thin lossy layers of superconducting circuits, whose edge field and logarithm are in Wenner et al. 2011, Wang et al. 2015 and Martinis 2022. Sec. II of the paper derives it; [`derivation/check.py`](https://github.com/joeyyaker/capsurf/blob/main/capsurf/derivation/check.py) checks the derivation symbolically.

## Install

```bash
pip install capsurf
```

Needs Python 3.10 or later, numpy and scipy. Version 1.0.0 is archived at https://doi.org/10.5281/zenodo.25557635.

## Use it

**Units:** lengths in µm, so X is in 1/µm. Capacitance in any unit, the same in both runs. Permittivities relative to vacuum, frequencies in GHz.

```bash
python -m capsurf less.csv more.csv --b 1.0 --pads 1 2 --es 11.7 --r0 0.0165
```

1. Move every metal edge in by b, solve the capacitance. Move every edge out by b, solve again. In a drawing program this is one "offset" command on the metal layer, ground plane included.
2. b should be small against every gap and width, and large enough to stand clear of mesh noise. 2 to 5% of the smallest gap that matters worked here.
3. The mesh must resolve the gaps. In Palace, with second-order elements, elements no larger than the narrowest gap are enough when the edges move by 1.5 µm: X then stays within 1% of its value on a 5 µm mesh, and is 15% off with elements 1.3 times the gap
   (Palace, two of the generic cells, `data/fem/coarse_generic.json`). The small solver in `plates.py`, with constant cells, needs a tenth of a gap. Neither has to resolve the layer or the film.
4. `--r0` belongs to your process. About 5 nm for a film with square edges and no trench, 17 nm with a 0.1 µm trench, for 3 nm layers (`FILM`, `FILM_WITH_TRENCH`). Better: read it
   off one structure whose share is known (`process_constant`). On our silicon that gave 16.5 nm, against an exact flat-metal reference (an under-resolved finite-element reference had given 12.8 nm). Left out, the metal is taken as infinitely thin.

| Symbol | Meaning |
|---|---|
| X | relative growth of the qubit's capacitance per µm by which all edges move out |
| t, ε_l | thickness and permittivity of the lossy layer (3 nm and 10 by convention) |
| ε_eff | ε_s²/ε_l under the metal, ε₀²/ε_l on top of it, ε_l on the bare substrate |
| c | ln(1/r₀): film thickness, trench and layer, in one number per surface. The same for every drawing |
| 0.6/X | the distance at which the edge field ends. The only number here that is not derived |

Also in the package: the loss on the faces of a second chip close above (`facing_participation`, from how C changes with the distance between the chips), what the same X costs in frequency when a
wafer is etched too long (`detuning_MHz`), the least any shape in a given circle can have (`least_participation`), and, not yet validated, the magnetic twin for flux noise (`capsurf.experimental.flux_noise`, checked on two strips only).

## The second use: one coarse mesh is enough

A surface share taken from a field solve grows without end as the mesh is refined, so people solve three meshes and extrapolate. The slope of that line is exactly X times known constants. `refine` adds the missing part to a single mesh:

| 30/18 µm line in Palace, exact value 3.372e-4 | 16 µm mesh | 8 µm | 4 µm |
|---|---|---|---|
| Read off the mesh | 0.97e-4 | 1.25e-4 | 1.65e-4 |
| With `refine`, against exact | **1.000** | **0.978** | **0.990** |

A straight line fitted through all three meshes gives 0.962. The rule alone, with no field, gives 1.007.

## What it changes in a design

- **A loss figure from the tool you already use.** Capacitance programs give no participation. With one more run they do.
- **Loss and etch tolerance are the same number.** An edge that loses energy is an edge whose position matters. Wider gaps buy both at once. For the generic cells of the paper, per 100 nm of over-etch: 4.5-5.8 MHz (lead ends held), 5.3-6.5 MHz (ends moved).
- **The process separates from the drawing.** Measure c once, then compare drawings without it.
- **A floor.** X can never be below 1/R, with R the radius of the circle round the pads, so no flat drawing has less surface loss than the rule gives for X = 1/R (paper, Appendix B). It is a short proof and also covers a single island, but it is loose: the generic cell with one neighbour has about 4.6 times the floor.
- **It could be measured.** Two chips etched for different times differ in frequency by f·X·b/2. That would give the geometric part of surface loss in the refrigerator. Not tried.

## How it was checked

| Against | Cases | Rule minus reference |
|---|---|---|
| The identity itself, exact field of coplanar lines (no 0.6 in it) | 9 | below 0.1% |
| Murray 2018, two long pads, closed form | 6 | -0.9 to -1.1% |
| SesQ 2026, Table I, line over a buried ground | 4 | -1.5 to -5.2% |
| Acharya 2026, real film with a 100 nm trench: c from the 60 µm line, then 30, 10 and 3 µm | 9 | -1.5 to +1.6% |
| Wang 2015, ten transmons: own fine mesh on their drawings | 10 | -5.9 to +2.2% |
| The same ten against their Table S1: A, B, D, no length fitted (B partly assumed) | 3 | -0.7, +9.4, -14.1% |
| Seven of design C, one unprinted length fitted to all seven | 7 | -6.8 to +7.4%, over a factor of seven in loss |
| Pad pairs in 3D, own solver, fine mesh | 4 | -1.4 to +2.2% |
| Six generic cells without junction leads, boundary elements | 6 | -3.5 to -0.5% |
| Six generic cells with junction leads, boundary elements | 6 | -1.1 to +0.3% |
| Second chip 20 µm or more above strips with a 40 µm gap | 12 | -0.6 to +9.2% |
| Six generic cells without junction leads, Palace, free extrapolation | 6 | -1.9 to +4.6% |
| Six generic cells with junction leads, Palace, free extrapolation | 6 | +1.7 to +7.1% |

The lines of Acharya all have width equal to gap. They test size and process, not shape.

## Where it fails

1. **Narrow metal and one outer length.** On the six generic cells of the paper the rule lies -1.9 to +4.6% from finite elements with a free extrapolation without junction leads, and +1.7 to +7.1% with them. With one outer length the rule gives every part of a drawing its share of X as its share of the loss; narrow parts such as the leads end their edge field within a few micrometres and hold less of the loss than of X (paper, Table II).

   **For comparing drawings it is better than for absolute numbers.** One, two, four and six neighbours cost 1.06, 1.11, 1.17 and 1.25 times the cell with none by the rule, 1.01, 1.09, 1.16 and 1.22 by the free extrapolation.

2. **Very unequal gap and width.** With 5 µm between pads 500 µm wide the rule is 10% too high, and at 1:100 in two dimensions 15%. Give `--gap` and `--width`; then it is 5% too low.
3. **A second chip very close.** Give its distance (`--cover`): the length in the logarithm is then capped at 1.3 times the distance. In 25 finite-element cases down to 5 µm (`second_chip.py`),
   the part under the metal then lies between 4% low and 7% high, against up to 49% too high without a cap and 14% with a cap at twice the distance. The factor 1.3 is chosen, not derived.
   The part on the facing chip is exact at every distance.
4. **The last micrometre.** Where the metal is less than about 1 µm wide, the edge field no longer reaches from the cut-off to the width. The last micrometre at the junction must be added separately, as everybody does.
5. **The mesh, in the simple solver.** Cells of 5 µm in a 5 µm gap gave an X 21% too low, in a 20 µm gap 5% too low. Eight cells across a 1 µm lead gave it 40% too high.
6. **Frequency instead of capacitance** works only for a mode that its junction dominates. In a plain resonator the inductance falls as the capacitance rises and the frequency hardly moves. `slope_from_frequency` refuses below a junction share of 95%.
7. **The top of the metal.** Constants from one shape gave all eight published values of another shape under the metal and on the substrate within 5%, but the four on top of the metal 22 to 26% too low. Wang 2015 has six to nine times more there than the rule gives; papers differ tenfold on that surface. The default constant, infinitely thin metal,
   is 38% off on Martinis' bare substrate: give your film.
8. **Thick metal under a close cover.** Boundary elements on 0.2 µm metal ([`data/bem/thick_metal_results.txt`](https://github.com/joeyyaker/capsurf/blob/main/data/bem/thick_metal_results.txt), made by [`provenance/bem/`](https://github.com/joeyyaker/capsurf/tree/main/provenance/bem)) find this form, with one fixed cut-off, right within 14%. Growing *every face* of the metal instead of its
   edges is right within 1%, at the price of drawing the metal's thickness.
9. **Everything that is not an edge:** bulk loss, seams, vortices, radiation, the junction itself, and layers that differ from edge to edge.
10. **No measurement.** Every number here is a calculation against a calculation.

## Files

Installed: `rule.py` the formulas · `plates.py` a small capacitance solver, so that nothing else is needed to try it · `mesh.py` the coarse-mesh correction (not yet checked by the paper) · `experimental.py` · the command `capsurf` · the two capacitance matrices in `examples/data/` that the tutorial uses.

In the [repository](https://github.com/joeyyaker/capsurf/) only: `capsurf/examples/` (`published.py`, `generic_cell.py`, `wang2015.py`, `wang2015_t1.py`, their data, and three that need ngsolve: `second_chip.py`, `film_thickness.py` and `inner_cutoff.py`, which gives the paper's r0 = 16.5 nm), `capsurf/derivation/check.py`, and the tests in `tests/test_capsurf.py`.
