"""These tests guard kernels at the ends of their ranges: photo-pion
production where no channel reaches its threshold, inverse Compton with a low
limit, Bethe-Heitler kernels built again for another limit, and magnetic pairs
beyond the tables of their rate. The cases that read or wrote outside the
arrays of a kernel run in a new process, so that a crash fails the test and
not the whole session.
"""

import json
import os
import sys

import numpy as np
import pytest

from support.harness import stdout_of
from support.output import quiet
from support.paths import TESTS, load_derivation
from support.scenarios import dump_state
from support.setups import (
    ADDED_LEPTONIC,
    CLOSED_BOX,
    new,
    power_law,
)
from support.units import MEC2_EV

HERE = os.path.dirname(os.path.abspath(__file__))
MODULE = os.path.splitext(os.path.basename(__file__))[0]


def in_a_child(function, *args):
    """The function must return lists and numbers, because the result comes
    back through JSON."""
    code = (
        "import json, sys\n"
        f"sys.path[:0] = [{TESTS!r}, {HERE!r}]\n"
        f"from {MODULE} import {function.__name__} as f\n"
        f"print('result:', json.dumps(f(*{args!r})))"
    )
    out = stdout_of([sys.executable, "-c", code])
    results = [x for x in out.splitlines() if x.startswith("result: ")]
    return json.loads(results[-1][len("result: ") :])


# ------------------------------------------------------- photo-pion production
def photo_pion_differences(grid, limit):
    def run(on):
        a = new(photopion=on, grid=grid, init=False)
        if limit is not None:
            a.set_optimize_photopion_target_photon_max(limit)
        quiet(a.init_kernels)
        a.set_mag_field(1.0)
        a.set_solver_time_step(1e3)
        E, Eg = a.get_egrid_had(), a.get_egrid_photons()
        a.set_current_densities_protons(
            np.where(E > 1e9, 1e-2 * (E / 1e9) ** -1.0, 0.0)
        )
        a.set_current_densities_photons(1e3 / Eg)
        for _ in range(3):
            a.evolve_step()
        return dump_state(a)

    on, off = run(True), run(False)
    return [
        k
        for k in on
        if k != "get_process_photopion"
        and not np.array_equal(on[k], off[k], equal_nan=True)
    ]


@pytest.mark.parametrize(
    "grid, limit",
    [
        # The protons of the grid do not reach the thresholds.
        ((1e-6, 1e2, 1.5e11), None),
        # No photon is a target.
        (None, 0.0),
    ],
)
def test_photo_pion_production_where_no_channel_acts_changes_nothing(
    grid, limit
):
    """Where no channel reaches its threshold, the kernels have no row. Then
    init_kernels() or the first step crashed the process. The run must equal
    one without photo-pion production."""
    assert in_a_child(photo_pion_differences, grid, limit) == []


# ------------------------------------------------------------ inverse Compton
def compton_photons(grid, emax, top):
    a = new(grid=grid, hadronic=False, init=False)
    if emax is not None:
        a.set_optimize_compton_target_emax(emax)
    quiet(a.init_kernels)
    a.set_mag_field(0.0)
    a.set_escape_timescale(1e6)
    a.set_solver_time_step(1.0)
    E, L = a.get_egrid_photons(), a.get_egrid_lep()
    a.set_current_densities_photons(
        np.where(E < top, 1e6 * (E / top) ** -0.5, 0.0)
    )
    a.set_current_densities_electrons(np.where(L > 1e7, (L / 1e7) ** -1.5, 0.0))
    a.evolve_step()
    return [E.tolist(), a.get_photons().tolist()]


def compton_photons_at_low_and_default_limits(grid, emax):
    top = 0.5 * emax
    return [
        compton_photons(grid, emax, top),
        compton_photons(grid, None, top),
    ]


def test_inverse_compton_with_low_limits_gives_the_photons_of_the_default_ones():
    """With a low target limit, whole blocks of rows of the kernels are empty.
    The fit of such a row then read and wrote the entries before the row, and
    the sums read beyond their arrays. All the targets lie below the limit, so
    the scattered photons must be those of the default limits. The kernels of
    the two limits split their rows in other ways, which leaves about 2e-7."""
    grid = (1e-6, 1e2, 1e12)
    emax = 1e-2
    (E, low), (_, default) = map(
        np.array,
        in_a_child(compton_photons_at_low_and_default_limits, grid, emax),
    )
    up = E > 1.2 * emax
    sel = up & (default > 1e-12 * default[up].max())
    assert sel.sum() > 100
    np.testing.assert_allclose(low[sel], default[sel], rtol=1e-6)


# ------------------------------------------------------- Bethe-Heitler pairs
def bethe_heitler_run(a, steps=3):
    a.set_solver_time_step(1e3)
    a.set_escape_timescale(1e6)
    Eg, E = a.get_egrid_photons(), a.get_egrid_had()
    a.set_injection_rate_photons(np.where(Eg < 5e5, 1e8 * Eg**-0.5, 0.0))
    a.set_injection_rate_protons(
        np.where((E >= 1e10) & (E <= 1e20), (E / 1e10) ** -1.0, 0.0)
    )
    for _ in range(steps):
        a.evolve_step()
    return dump_state(a)


def getters_that_differ(A, B):
    return [k for k in A if not np.array_equal(A[k], B[k], equal_nan=True)]


def test_bethe_heitler_kernels_for_a_lower_target_limit_equal_new_ones():
    """The kernels are built again when the target limit changes. They kept
    the photons of the last step above the new limit, as if they were still
    there."""
    a = new(photopion=False, pp=False)
    bethe_heitler_run(a)
    a.set_optimize_bethe_heitler_target_photon_max(1e2)
    a.clear_am3()
    reused = bethe_heitler_run(a)
    b = new(photopion=False, pp=False, init=False)
    b.set_optimize_bethe_heitler_target_photon_max(1e2)
    quiet(b.init_kernels)
    assert getters_that_differ(reused, bethe_heitler_run(b)) == []


# ----------------------------------- pairs from photons in the magnetic field
mag = load_derivation("magnetic_pairs")
MAG_B_CR = float(mag.CONST["B_CRIT"])
MAG_RATE = float(mag.RATE)
MAG_ALONE = CLOSED_BOX + tuple(
    name for name in ADDED_LEPTONIC if name != "magnetic_pair_production"
)


def magnetic_pair_rates(grid, bfield):
    """A photon above the top of the lepton grid has no rate, because the grid
    cannot hold its pairs."""
    a = new(off=MAG_ALONE, grid=grid, dt=1e-20, quantum_syn=True)
    a.set_mag_field(bfield)
    E = a.get_egrid_photons()
    a.set_current_densities_photons(power_law(1.0, 1e7, E[-1])(E))
    a.evolve_step()
    rate = 1 / a.get_t_photon_magnetic_pair()
    inside = E <= a.get_egrid_lep()[-1] * 1.0001
    return [E[inside].tolist(), rate[inside].tolist()]


def test_magnetic_pair_rate_beyond_its_tables():
    """The tables of the rate end at a chi of about 3e14. Beyond, the rate
    read before them. On the default grid, the rate of the highest photons
    was 0.35 of the true one at 1e14 G and 0.08 at 1e15 G, and the step
    raised at 1e16 G. On a grid to 1e23 eV, this began at 1e11 G. At large
    chi, the rate goes to the limit of Elkina et al. (2011, eq. 6b) as
    A chi^(-2/3), as test_magnetic_pair_rate_against_its_limits shows. (Above
    the critical field, the code cuts where a particle has less than its rest
    energy. This cut adds to A.) The rate inside the tables gives A, and the
    rate beyond them must keep it."""
    grid = None
    bfield = 1e15
    b = bfield / MAG_B_CR
    E, rate = map(np.array, in_a_child(magnetic_pair_rates, grid, bfield))
    chi = E / MEC2_EV * b
    high = chi > 1e12
    u, w = mag.nodes(0.0, 20.0, 400)
    sin = 1 / np.cosh(u)
    limit = np.array(
        [np.sum(w * sin**3 * mag.rate_limits(c * sin)[1]) for c in chi[high]]
    )
    d = rate[high] / (MAG_RATE * b * limit) - 1
    x = chi[high] ** (-2 / 3)
    inside, beyond = chi[high] < 1e14, chi[high] > 3e14
    assert inside.sum() > 20 and beyond.sum() > 20
    A = np.median(d[inside] / x[inside])
    # A x is at most 4.4e-10 here, so the bound must lie well below it.
    np.testing.assert_allclose(d[beyond], A * x[beyond], rtol=0, atol=3e-11)
