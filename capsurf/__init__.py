"""Surface loss from two capacitance runs.  See README.md.

Units throughout: lengths in um (micrometres), so X is in 1/um; capacitance in any unit, the same for both runs; permittivities
relative to vacuum; frequencies in GHz.  Passing metres or nanometres gives a wrong answer, and reach() warns when X is
outside what any chip can give.

Not yet validated: capsurf.experimental (flux_noise).
"""
from .rule import (FILM, FILM_WITH_TRENCH, Layer, detuning_MHz, facing_participation, least_participation, lifetime_us, participation,   # noqa: F401
                   process_constant, qubit_capacitance, r0_um, reach, refine, slope, slope_from_frequency)
