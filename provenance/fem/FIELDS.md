# Field data of solved generic cells, for the paper's picture (18 December 2026)

For the figure of solved cells. Written by `fields_generic.py`; no number in the paper comes from these files. Cells: CELLS.md.
The Palace run folders are under `open_solver/runs/` in the working copy (not committed: too large); the boundary-element file is committed.

| what | where | contents and units |
|---|---|---|
| eigenmode, one neighbour, graded leads, 4 um mesh | `runs/gcell_eigen_n1_g100_L400.0_e04_r350_graded_fields/` | `postpro/paraview/eigenmode/` (ParaView .pvd/.vtu): E (V/m) and B (T) of the qubit mode, normalised as Palace does (total energy 1 J) at its complex frequency; `mesh.msh` (Gmsh 2.2, mm), `layout.json` (rectangles in mm by conductor), `config.json`; frequency and surface participation in `postpro/eig.csv`, `postpro/surface-Q.csv` |
| eigenmode, six neighbours, graded leads, 4 um mesh | `runs/gcell_eigen_n6_g100_L400.0_e04_r350_graded_fields/` | as above |
| electrostatics, one neighbour with leads, as drawn | `runs/gcell_static_n1_g100_L400.0_e05_r800_fields_grow+0.0/` | `postpro/paraview/electrostatic/`: potential V (volts) and E (V/m) for each terminal at 1 V with the others and ground at 0 V, terminals in the order of `names.json` (pad1, pad2, res, line, drive, bus1); capacitance matrix `postpro/terminal-C.csv` (F); mesh, layout as above |
| electrostatics, same cell with every metal edge 1.5 um further out | `runs/gcell_static_n1_g100_L400.0_e05_r800_fields_grow+1.5/` | as above; subtracting the two shows where moving the edges changes the field (the meshes differ, so interpolate onto one grid first) |
| boundary-element surface charge, one neighbour with leads | `fields/bem_charge_g1_100.npz` (committed) | one entry per charged cell of the metal plane (z = 0): `x0 x1 y0 y1` (um, cell edges), `owner` (0 pad 1, 1 pad 2, 2 everything held at 0 V), `region` (pads, leads, bars, readout and drive, ground), `density` (fC/um^2: total charge per area, both faces of the sheet, for +1 fC on pad 1 and -1 fC on pad 2, pads floating, everything else at 0 V), `Cq_fF` |

Geometry: z = 0 is the metal plane, silicon below (eps 11.45, 0.5 mm), vacuum above (1 mm); the chip piece spans x -1.15 to 1.25 mm,
y -1.25 to 1.25 mm; the qubit's junction is at the origin, pads along y. The eigenmode cells tie every bus, the readout and the drive into the
ground (CELLS.md), the static cells leave them floating as terminals.
