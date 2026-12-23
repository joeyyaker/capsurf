# Generic qubit cells for the edge-rule paper (18 December 2026)

These cells were drawn from scratch for the paper, so that its numbers rest on no one's chip design. Every size is a round number, chosen here,
and none is taken from the two-chip design that the rest of this folder studies. Code: `generic_cell_builder.cell_generic`, solved with
`generic_cell_builder.solve`; its runs are named `gcell_...`.

| part | size |
|---|---|
| pads | 150 um wide, 400 um long, gap G = 100 or 40 um |
| pocket in the ground plane | 100 um of open margin beyond the outermost metal (the bar positions) on every side |
| lines | 20 um traces in 12 um slots |
| coupling bars | 20 um x 100 um, 30 um from the pad's long outer side, in three slots per side at y = -140, 0, +140 um |
| neighbours | 0, 1 (left middle), 2 (both middles), 4 (top and bottom slots of both sides), 6 (all slots) |
| readout | coupler 80 x 20 um, 30 um above pad 2's end, its line up through the pocket wall; a feedline bar 60 um long, 10 um beside that line |
| drive | tip 150 um back in its own slot, below pad 1 |
| junction leads | tapered from 10 um at the pad to 4 um at the tip (wide enough to stay a lead when all metal is moved in by 1.5 um); junction 6 x 4 um at the centre |
| substrate | silicon 0.5 mm, eps 11.45; vacuum 1 mm above; the chip piece as for the old cells |

In eigenmode solves every bus, the readout line and the drive are cut short and tied into the ground plane, as for the old cells; in static solves they
float. The paper's figure uses 0, 1, 2, 4 and 6 neighbours at G = 100 um and 2 neighbours at G = 40 um.
