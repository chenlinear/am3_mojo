"""The top of a solver window after a sharp pulse, with am3_mojo
(tests/reference/README.md, the solver bugs "Particles that cool into a window
from far above" and "Crank-Nicolson steps at large Courant numbers").

The electrons of the first step all cool to about the same energy within the
second step. In the next step, this pulse flows into the Chang & Cooper window,
whose top moved down to about 0.1 GeV. In the step after the pulse, the Courant
number of the top cell of the window is near 10.

A Crank-Nicolson step undershoots below zero in that cell, where little
follows. The solver's step keeps the densities non-negative. Like AM3, it sets
negative densities to zero after each solve, one solve per pair component. If
the solver clips a component, that component does not add up with the others to
all pairs.
"""

import numpy as np

from support.compare import significant
from support.setups import PAIR_COMPONENTS, pulse_source


def run(dt, steps):
    a = pulse_source(dt)
    E = np.array(a.get_egrid_lep())
    rows = []
    for step in range(1, steps + 1):
        a.evolve_step()
        tot = np.array(a.get_pairs())
        parts = [np.array(getattr(a, n)()) for n in PAIR_COMPONENTS]
        sig = significant(tot, 1e-12, E) & (tot > 0)
        mismatch = np.zeros(E.size)
        mismatch[sig] = np.abs(sum(parts)[sig] / tot[sig] - 1)
        clipped = set()
        for v in parts:
            occ = np.flatnonzero(v > 0)
            if occ.size:
                clipped |= {
                    i
                    for i in range(occ[0], occ[-1] + 1)
                    if v[i] == 0.0 and sig[i] and tot[i] > 1e-6 * tot.max()
                }
        rows.append((mismatch, int(sig.sum()), clipped))
    return rows


def test_nothing_clipped():
    """With steps of 1e4 s, no density goes negative. No component is zero
    inside its spectrum in any of 20 steps. The components add up to all pairs
    to rounding (in every step, on at least 50 bins).
    (With Crank-Nicolson steps at any Courant number, the top cell of the window
    undershot in step 4, the step after the pulse. A component was zero there,
    at about 0.1 GeV. The components added up to all pairs only to within 9e-2
    in that bin.)"""
    rows = run(1e4, 20)
    assert min(compared for _, compared, _ in rows) >= 50
    assert not any(clipped for _, _, clipped in rows)
    assert max(mismatch.max() for mismatch, _, _ in rows) < 1e-12
