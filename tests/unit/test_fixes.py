"""Regression tests of the bugs that am3_mojo fixes: AM3's and its own.

tests/reference/README.md ("Bugs of AM3 v1.2.0 that am3_mojo fixes") names the
test of each fix that has one. The docstring of a test, or the comment of a
case, gives the size of the bug that it guards. If a change brings that bug
back, the test fails. Some of the bugs were am3_mojo's own, which the README
does not list. test_electrons_cooling_into_fast_escape guards no bug of the
code: it tests a property of the Chang & Cooper step.
"""

import mpmath as mp
import numpy as np
import pytest
from scipy import integrate, special

from support import harness
from support.compare import SUM_RTOL
from support.output import quiet
from support.paths import load_derivation
from support.scenarios import (
    dump_state,
    sphere_volume,
)
from support.setups import (
    ADDED_LEPTONIC,
    CLOSED_BOX,
    GAS_PHOTONS,
    GRID_TO_1E21_EV,
    LEPTONS_ALONE,
    PROTONS_TO_1E20_EV,
    bethe_heitler_share,
    cooling_jump,
    electrons_in_1_gauss,
    energy,
    evolve,
    flat,
    gamma_gamma_box,
    gamma_gamma_pairs,
    line,
    new,
    number,
    per_ln_e,
    power_law,
    window_after_its_source,
)
from support.codata import C_CGS, MP_C2_EV
from support.units import DLNE, MASS_EV, MASS_GEV, MEC2_EV, SIGMA_T_C


# ------------------------------------------------------------ the solver
def const_cool(t_cool_steps):
    a = new(photopion=False, bethe_heitler=False, pp=False)
    R = 1e15
    dt = 1e-2 * R / C_CGS
    a.set_mag_field(1e-3)
    a.set_escape_timescale(R / C_CGS)
    a.set_solver_time_step(dt)
    a.set_powerlaw_injection_parameters_protons(
        sphere_volume(R),
        1e44,
        1e1 * MP_C2_EV,
        1e1 * MP_C2_EV,
        1e8 * MP_C2_EV,
        2.0,
        2.0,
        1.0,
    )
    E = a.get_egrid_had()
    if t_cool_steps is not None:
        a.set_t_proton_extra_cooling(np.full(E.size, t_cool_steps * dt))
    evolve(a, 30)
    return E, a.get_protons()


@pytest.fixture(scope="module")
def uncooled_protons():
    return const_cool(None)


def electrons_box(dt, t_esc, B=0.0, t_cool=None, rk4=False):
    a = new(
        off=LEPTONS_ALONE + ADDED_LEPTONIC,
        electron_syn=t_cool is None,
        dt=dt,
        init=False,
    )
    a.set_solver_simpleqintegration(rk4)
    quiet(a.init_kernels)
    a.set_escape_timescale(t_esc)
    a.set_mag_field(B)
    E = a.get_egrid_lep()
    if t_cool is not None:
        a.set_t_pair_extra_cooling(np.full(E.size, t_cool))
    q = np.where((E >= 1e8) & (E <= 1e13), (E / 1e8) ** -1.0, 0.0)
    a.set_injection_rate_electrons(q)
    return a, E, q


def electrons_alone(**solver):
    a = new(
        off=LEPTONS_ALONE + ("electron_syn",) + ADDED_LEPTONIC,
        dt=1e3,
        init=False,
    )
    for name, value in solver.items():
        getattr(a, "set_solver_" + name)(value)
    quiet(a.init_kernels)
    return a


def source_integral(E, q, t_cool, t_esc, reach=np.inf):
    """As in the solver, q and ln t_cool are linear between grid points."""
    with np.errstate(all="ignore"):
        sub = 50
        x = np.log(E)
        xs = np.linspace(x[0], x[-1], (len(x) - 1) * sub + 1)
        lk = np.interp(xs, x, np.log(t_cool / t_esc))
        qs = np.interp(xs, x, q)
        h, d = np.diff(xs), np.diff(lk)
        D = (
            h
            * np.exp(lk[:-1])
            * np.where(
                np.abs(d) > 1e-12, np.expm1(d) / np.where(d == 0, 1, d), 1.0
            )
        )
        Ds = np.maximum(D, 1e-300)
        m0 = np.where(D > 1e-12, -np.expm1(-D) / Ds, 1.0 - D / 2)
        m1 = np.where(
            D > 1e-3, (1.0 - (1.0 + D) * np.exp(-D)) / Ds**2, 0.5 - D / 3
        )
        f = h * (qs[:-1] * m0 + (qs[1:] - qs[:-1]) * m1)
        n = np.zeros(len(x))
        reach = np.broadcast_to(np.minimum(reach, 1e9), x.shape)
        for i in range(len(x)):
            j0, j1 = (
                i * sub,
                min(
                    (len(x) - 1) * sub,
                    int(round((x[i] + reach[i] - x[0]) / h[0])),
                ),
            )
            K = np.concatenate([[0.0], np.cumsum(D[j0:j1])])
            n[i] = t_cool[i] * np.sum(f[j0:j1] * np.exp(-K[:-1]))
        return n


def cooling_reach(E, t_cool, dt):
    """As in the solver, ln t_cool is linear between grid points."""
    x = np.log(E)
    xs = np.linspace(x[0], x[-1], (len(x) - 1) * 50 + 1)
    lt = np.interp(xs, x, np.log(t_cool))
    d = np.diff(lt)
    phi = np.where(np.abs(d) > 1e-12, np.expm1(d) / np.where(d == 0, 1, d), 1)
    T = np.concatenate([[0.0], np.cumsum(np.diff(xs) * np.exp(lt[:-1]) * phi)])
    return np.interp(np.interp(x, xs, T) + dt, T, xs) - x


def test_source_integral_where_escape_dominates():
    """In regime 3, the steady state with synchrotron cooling and escape must be
    that of the continuous equation. AM3's quadrature of the source integral
    (simple_integral_q) gave densities too low by z/(e^z - 1), z = dx a/|A|.
    This factor is 0.08 at 1 GeV and 7e-4 right above regime 1, where escape is
    100 times faster than cooling. Where cooling dominates, the densities were
    too high. The test leaves out the top cell of the escape-dominated window
    below. The particles that cool into this cell escape near its upper edge. So
    the cell holds the right number of particles, not the density at its
    center."""
    t_esc = 1e4
    a, E, q = electrons_box(1e4 * t_esc, t_esc, B=1.0)
    evolve(a, 6)
    t_syn = a.get_t_pair_syn()
    exact = source_integral(E, q, t_syn, t_esc)
    sel = (E >= 3e8) & (E <= 5e12)
    sel[np.nonzero(t_syn > 100 * t_esc)[0].max()] = False
    np.testing.assert_allclose(a.get_electrons()[sel], exact[sel], rtol=1e-2)


@pytest.mark.parametrize(
    "solver, rates, reach, steps, checks, sel, rtol",
    [
        # AM3 solved the window and its padding without escape. This gave 1.60
        # to 1.63 times the steady state up to 7e9 eV.
        pytest.param(
            {"threshold_matrix": 1.0, "simpleqintegration": False},
            lambda E, k: (
                10.0 * 1e3 ** np.clip(np.log10(E) - 9.5, 0.0, 1.0),
                1e6 * 1e-5 ** np.clip(np.log10(E) - 9.5, 0.0, 1.0),
                np.exp(-0.5 * (np.log(E / 10**10.2) / 0.3) ** 2),
            ),
            False,
            10,
            1,
            lambda E, k, exact: (E > 1e8) & (E < 1e10),
            2e-3,
            id="test_cooling_only_window_below_escape_dominated_bins",
        ),
        # The top bin of the window got a = 1e-150 instead of its escape. This
        # gave 1.31 times the steady state.
        pytest.param(
            {},
            lambda E, k: (
                np.full(E.size, 10.0),
                np.where(k < 150, 1e6, 1e-2),
                np.where((k >= 150) & (k <= 170), 1.0, 0.0),
            ),
            False,
            10,
            1,
            lambda E, k, exact: (k >= 20) & (k < 150),
            5e-3,
            id="test_cooling_only_window_below_a_sharp_escape_step",
        ),
        # The number injected per unit energy falls as E^-2. With AM3's rate of
        # the Chang & Cooper steps, the window held 1.051 times the steady
        # state.
        pytest.param(
            {},
            lambda E, k: (
                np.full(E.size, 5e3),
                np.full(E.size, 1e30),
                np.where((E >= 1e7) & (E <= 1e13), 1e7 / E, 0.0),
            ),
            False,
            100,
            1,
            lambda E, k, exact: (E >= 1e8) & (E <= 1e11),
            2e-3,
            id="test_steady_state_of_a_chang_cooper_window",
        ),
    ],
)
def test_electrons_match_the_source_integral(
    solver, rates, reach, steps, checks, sel, rtol
):
    """The bins of `sel` hold the source integral to rtol. This is the steady
    state (source_integral). With `reach`, it is the integral up to where the
    electrons come from within the step (cooling_reach)."""
    a = electrons_alone(**solver)
    E = a.get_egrid_lep()
    k = np.arange(E.size)
    t_cool, t_esc, q = rates(E, k)
    a.set_t_pair_extra_cooling(t_cool)
    a.set_t_pair_escape(t_esc)
    a.set_injection_rate_electrons(q)
    exact = source_integral(
        E, q, t_cool, t_esc, cooling_reach(E, t_cool, 1e3) if reach else np.inf
    )
    sel = sel(E, k, exact)
    assert sel.sum() >= 10
    for check in range(1, checks + 1):
        n = evolve(a, steps).get_electrons()
        np.testing.assert_allclose(n[sel], exact[sel], rtol=rtol, err_msg=check)


def one_step(t_cool, t_esc, escape=None, q=None, rk4=False):
    a, E, q0 = electrons_box(3 * t_cool, t_esc, t_cool=t_cool, rk4=rk4)
    if escape:
        t_esc = escape(E)
        a.set_t_pair_escape(t_esc)
    if q:
        q0 = q(E)
        a.set_injection_rate_electrons(q0)
    a.evolve_step()
    return (
        E,
        a.get_electrons(),
        source_integral(E, q0, np.full(E.size, t_cool), t_esc, reach=3.0),
    )


@pytest.mark.parametrize(
    "t_cool, t_esc, escape, q, rk4, emin, emax",
    [
        # Where the sink is weak, AM3's RK4 option integrated beyond the 3
        # e-folds, up to the top of the window. This gave +4.4 %.
        pytest.param(
            1e3,
            1e3 / 0.05,
            None,
            None,
            True,
            2e8,
            5e12,
            id="test_source_integral_of_one_step",
        ),
    ],
)
def test_one_step_from_empty_holds_the_source_integral(
    t_cool, t_esc, escape, q, rk4, emin, emax
):
    """One step of dt = 3 t_cool starts from empty. From emin to emax, every bin
    holds the electrons injected at most 3 e-folds above it (source_integral)
    to 5e-3."""
    E, n, exact = one_step(t_cool, t_esc, escape, q, rk4)
    sel = (E >= emin) & (E <= emax)
    np.testing.assert_allclose(n[sel], exact[sel], rtol=5e-3)


def test_cooled_particles_in_regime_4(uncooled_protons):
    """In the steady state, the protons' energy content is L t,
    1/t = 1/t_cool + 1/t_esc. A bin x takes the particles n(y) A(y)/A(x) that
    cooling brings from y to x within the step. AM3 subtracted them instead.
    This gave 6 %, 23 % and 49 % too little energy for t_cool = 0.3, 0.5 and
    0.9 steps."""
    t_cool = 0.9
    E, n0 = uncooled_protons
    L_tesc = np.sum(n0 * E) / (1 - np.exp(-0.3))
    t = 1 / (1 / t_cool + 1 / 100.0) / 100.0
    n = const_cool(t_cool)[1]
    assert np.sum(n * E) / (L_tesc * t) == pytest.approx(1.0, rel=0.01)


def below_chang_cooper(q, t_below):
    a = new(off=CLOSED_BOX + ADDED_LEPTONIC, escape=True, dt=1e3)
    E = a.get_egrid_lep()
    a.set_t_pair_extra_cooling(np.where(E >= 1e10, 5000.0, t_below))
    a.set_t_pair_escape(np.full(E.size, 1e15))
    a.set_injection_rate_electrons(q(E))
    return E, q(E), evolve(a, 100).get_electrons()


def injection_band(E):
    return np.where((E >= 1e10) & (E <= 1e10 * np.exp(0.25)), 1.0, 0.0)


def test_cooling_only_window_below_a_chang_cooper_window():
    """From E_b = 1e10 eV up, the electrons are in a Chang & Cooper window
    (Courant number 2). Below E_b, in the steady state, the electrons times
    their cooling rate are the flux of the source, to 1e-6. This flux is the
    whole injection above a bin and half of the bin's own.

    (AM3's windows below read its Chang & Cooper densities as values at the bin
    centers. But in AM3's steady state, each is the flux through the cell's
    lower face, over the cooling rate. So the windows counted the injection
    between that face and the center twice. This gave 1.167 times the flux below
    a band of injection, and 1.04 times under a source that falls as 1/E from
    1e8 to 1e13 eV. Below the band, a window with escape took in 1.168 times the
    flux. An escape-dominated window let 1.146 times the particles of the source
    escape. The windows of all three regimes read the same densities.)"""
    q = injection_band
    E, s, n = below_chang_cooper(q, 50.0)
    flux = np.cumsum((s * DLNE)[::-1])[::-1] - 0.5 * s * DLNE
    sel = (E > 1e8) & (E < 1e10)
    np.testing.assert_allclose(n[sel] / 50.0, flux[sel], rtol=1e-6)


def test_electrons_cooling_into_fast_escape():
    """In the steady state, as many electrons escape as the source adds. They
    cool from bins with an escape time of one step into bins from which they
    escape 1000 times per step. There, the Chang & Cooper step takes rates that
    are slower by a common factor. (The analytic steps lose the electrons that
    cool into these bins, 43 % of all.)"""
    a = electrons_alone(threshold_esc_dom=1e-4)
    E = a.get_egrid_lep()
    t_esc = np.where(E > 1e10, 1e3, 1.0)
    a.set_t_pair_extra_cooling(np.full(E.size, 2e3))
    a.set_t_pair_escape(t_esc)
    q = flat(1.2e10, 2e10)(E)
    a.set_injection_rate_electrons(q)
    n = evolve(a, 30).get_electrons()
    assert np.sum(n / t_esc) == pytest.approx(np.sum(q), rel=1e-4)


# Every species takes the factor from one function of the solver, so one heavy
# species is enough.
SYN_SPECIES = [("pair", MASS_GEV["MASS_E"]), ("muon", MASS_GEV["MASS_MU"])]


def test_electrons_across_a_band_of_one_escape_dominated_bin():
    """Electrons escape in 2.9 s. They cool in 0.02 s per e-fold above the bin
    100, in 300 s in that bin, and in 0.03 s below it down to the bin 40. So
    the bin 100 is a band where escape dominates, between bins that cool fast.
    Electrons set in the bins 102 to 125 then number N0 e^(-t / 2.9 s) to
    1e-3, after one step of 8.7 s and after 10 steps of 0.87 s. So do
    electrons set in the band alone, after 30 steps of 0.29 s. At these steps,
    the bins right below the band take the steps along the characteristics.
    (The band kept the electrons that cross into it and those that it held,
    while the windows below took them too. One step gave 2.0 times the exact
    number, and the steps of 0.87 s gave 1.26 times. The electrons of the band
    came out 1.29 times their exact number. The steady states below such a
    band were up to 1.34 times too high. With an even escape, they now hold to
    2e-3.)"""
    a = electrons_alone()
    E = a.get_egrid_lep()
    k = np.arange(E.size)
    t_cool = np.where(k > 100, 0.02, np.where(k == 100, 300.0, 0.03))
    t_cool[k < 40] = 1e200
    a.set_t_pair_extra_cooling(t_cool)
    a.set_t_pair_escape(np.full(E.size, 2.9))
    for n0, steps in (
        ((k >= 102) & (k <= 125), 1),
        ((k >= 102) & (k <= 125), 10),
        (k == 100, 30),
    ):
        a.clear_particle_densities()
        a.set_solver_time_step(8.7 / steps)
        a.set_current_densities_electrons(np.where(n0, 1.0, 0.0))
        N0 = number(a.get_electrons())
        n = evolve(a, steps).get_electrons()
        assert number(n) == pytest.approx(N0 * np.exp(-3.0), rel=1e-3), steps


@pytest.fixture(scope="module")
def synchrotron_cooling_times():
    B = 1e5
    t = {}
    for q in (False, True):
        a = new(quantum_syn_cooling=q)
        a.set_mag_field(B)
        a.evolve_step()  # The solvers compute their cooling rates in a step.
        t[q] = {
            species: getattr(a, f"get_t_{species}_syn")()
            for species, _ in SYN_SPECIES
        }
    return B, t, a.get_egrid_lep(), a.get_egrid_had()


def critical_field():
    c = load_derivation("mojo_constants").read(("B_CRIT",))
    return float(c["B_CRIT"])


@pytest.mark.parametrize("species, mass", SYN_SPECIES)
def test_quantum_synchrotron_cooling(synchrotron_cooling_times, species, mass):
    """The quantum regime multiplies the synchrotron loss by the quantum factor
    of isotropic_quantum_power_factor, here at chi = 1e-6 to 1e4. It takes the
    quantum parameter
    chi = gamma B / B_cr(m) = (m_e / m)^2 gamma B / B_cr(m_e), because
    B_cr ∝ m^2. AM3's 1 / (1 + sqrt(2) chi^(2/3))^2 was 0.85 times the exact
    factor at chi = 0.1 and 0.68 times at chi = 3000. AM3 also used gamma B / m,
    m / m_e times chi, which overstates the suppression of heavy particles."""
    B, t, El, Eh = synchrotron_cooling_times
    gamma = (El if species == "pair" else Eh) / (mass * 1e9)
    chi = (MASS_GEV["MASS_E"] / mass) ** 2 * gamma * B / critical_field()
    sel = np.flatnonzero((chi > 1e-6) & (chi < 1e4))[::20]
    factor = t[False][species][sel] / t[True][species][sel]
    assert sel.size > 5 and factor.min() < 0.9
    exact = [isotropic_quantum_power_factor(c) for c in chi[sel]]
    np.testing.assert_allclose(factor, exact, rtol=1e-8)


def emitted_over_lost(electrons, bfield, dt):
    a = new(
        off=LEPTONS_ALONE + ("escape",) + ADDED_LEPTONIC,
        quantum_syn=True,
        quantum_syn_cooling=True,
        dt=dt,
    )
    a.set_mag_field(bfield)
    E, Eg = a.get_egrid_lep(), a.get_egrid_photons()
    n = electrons(E)
    a.set_current_densities_electrons(n)
    a.evolve_step()
    t = a.get_t_pair_syn()
    lost = dt * np.sum(np.where(n > 0, n * E / t, 0.0)) * DLNE
    return energy(a.get_photons(), Eg) / lost


@pytest.mark.parametrize("chi", [0.1, 100.0])
def test_electrons_lose_the_energy_that_they_emit(chi):
    """In the quantum regime too, the photons of the electrons of one energy
    carry the energy that the cooling takes, to 1e-2. With AM3's quantum
    suppression of the loss, they carried 1.17 times that energy at chi = 0.1
    and 1.46 times at chi = 3000."""
    bfield = chi * critical_field() * MEC2_EV / 1e15
    ratio = emitted_over_lost(line(1.0, 1e15), bfield, 1e-20)
    assert ratio == pytest.approx(1, abs=1e-2)


def quantum_power_factor(eta):
    """This factor is the spectrum of the AM3 paper (Brainerd & Petrosian
    1987, eq. 5) integrated over the photon energy. An integration by parts
    leaves no integral of K_5/3 inside. Both limits of Berestetskii, Lifshitz
    & Pitaevskii, §90, hold: 1 - (55 sqrt(3) / 16) eta (eq. 90.26) and
    0.5564 eta^(-4/3) (eq. 90.27)."""

    def f(r):
        x = 2.0 + 3.0 * eta * r
        return (
            2.0 * r * r * special.kv(5.0 / 3.0, r) / x**2
            + 36.0 * eta**2 * r**3 * special.kv(2.0 / 3.0, r) / x**4
        )

    edges = (0.0, 1e-3, 0.1, 1.0, 3.0, 10.0, 30.0, 100.0, 750.0)
    s = sum(
        integrate.quad(f, lo, hi, epsabs=0.0, epsrel=1e-10)[0]
        for lo, hi in zip(edges[:-1], edges[1:])
    )
    return 9.0 * np.sqrt(3.0) / (8.0 * np.pi) * s


def isotropic_quantum_power_factor(chi):
    x, w = np.polynomial.legendre.leggauss(32)
    a = 0.25 * np.pi * (x + 1.0)
    g = [quantum_power_factor(chi * np.sin(ai)) for ai in a]
    return 1.5 * 0.25 * np.pi * np.sum(w * np.sin(a) ** 3 * g)


def test_quantum_synchrotron_emission_against_the_quantum_power():
    """The e+- of one energy (chi = 1.4 to 4400) emit the quantum-synchrotron
    power P_cl G(chi) to 1e-2 (0.992-0.997). P_cl is the classical power and G
    the quantum factor of isotropic_quantum_power_factor. The rest is the code's
    average over the pitch angle: 3 Simpson steps on |mu| <= 0.99 (as AM3). AM3
    took point values at the bin centers, and the bin at the electron's energy,
    where the spectrum piles up, got none. The power was 2-12 % too low for
    eta_0 = 1.5 chi from 20 to 500 (0.878 at chi = 298). Above eta_0 = 500,
    AM3's last_bin_avg gave that bin the pile-up of a whole bin width, 1.7-2.1
    times its own. So the power was 8 % too high (1.079 at chi = 445), a jump
    of 23 %."""
    B, dt = 1e6, 1e-12
    a = new(
        off=LEPTONS_ALONE + ("escape", "electron_syn_cooling") + ADDED_LEPTONIC,
        quantum_syn=True,
        dt=dt,
    )
    a.set_mag_field(B)
    E, Eg = a.get_egrid_lep(), a.get_egrid_photons()
    c = load_derivation("mojo_constants").read(("MEC2_ERG",))
    erg_per_ev = float(c["MEC2_ERG"]) / MEC2_EV
    ratios = []
    for E0 in (3e13, 3e14, 3e15, 7e15, 1e16, 1e17):
        j = np.argmin(np.abs(np.log(E / E0)))
        n = np.where(np.arange(E.size) == j, 1.0, 0.0)
        a.clear_am3()
        a.set_current_densities_electrons(n)
        a.evolve_step()
        gamma = E[j] / MEC2_EV
        p_cl = 4.0 / 3.0 * SIGMA_T_C * gamma**2 * B**2 / (8.0 * np.pi)
        quantum = isotropic_quantum_power_factor(gamma * B / critical_field())
        emitted = energy(a.get_photons(), Eg) * erg_per_ev / dt
        ratios.append(emitted / (number(n) * p_cl * quantum))
    np.testing.assert_allclose(ratios, 1.0, atol=1e-2)


def synchrotron_over_exact(n_of_E, gamma):
    """The exact pitch-angle-averaged spectrum is R(x) of Crusius & Schlickeiser
    (1986), in the closed form of the AM3 paper."""

    def R(x):
        z = x / 2.0
        k43, k13 = special.kv(4.0 / 3.0, z), special.kv(1.0 / 3.0, z)
        return 2.0 * z * z * (k43 * k13 - 0.6 * z * (k43**2 - k13**2))

    b = 1.0 / critical_field()
    a = new(
        off=LEPTONS_ALONE + ("escape", "electron_syn_cooling") + ADDED_LEPTONIC,
        dt=1e-12,
    )
    a.set_mag_field(1.0)
    E, Eg = a.get_egrid_lep(), a.get_egrid_photons()
    n = n_of_E(E)
    a.set_current_densities_electrons(n)
    a.evolve_step()
    g = E[n > 0] / MEC2_EV
    eps = Eg / MEC2_EV
    exact = np.array([np.sum(n[n > 0] * R(e / (1.5 * g * g * b))) for e in eps])
    x = eps / (1.5 * gamma**2 * b)
    m = (x > 1e-4) & (exact > 0)
    return x[m], a.get_photons()[m] / exact[m]


def test_synchrotron_spectrum_at_the_switch_of_its_fit():
    """The classical synchrotron kernels take Finke, Dermer & Boettcher's (2008)
    fit of R(x) from x = 1e-2 to 10. Below, they take its x^(1/3) asymptote.
    The AM3 paper gives both. Against the exact R(x), the e+- of one bin emit
    up to 1.046 times its photons right below x = 1e-2. In the next bin, they
    emit 0.999 times them. This is a step of 4.7 % between neighboring bins.
    E^-2 e+- emit up to 1.026 times the exact photons in their low-energy
    tail. Between the critical energies of the lowest and highest e+-, they
    emit the exact photons within 1e-3. (AM3's e+- kernel took the fit down to
    x = 4e-3, where it is up to 5.9 % too high.)"""
    j = 200
    x, r = synchrotron_over_exact(
        lambda E: np.where(np.arange(E.size) == j, 1.0, 0.0),
        np.exp(j * DLNE),
    )
    r /= np.median(r[(x > 0.05) & (x < 0.5)])
    below, above = r[x < 1e-2][-1], r[x > 1e-2][0]
    assert below == pytest.approx(1.046, abs=2e-3)
    assert above == pytest.approx(0.999, abs=1e-3)
    assert r[(x > 5e-3) & (x < 1e-2)].max() == below
    x, r = synchrotron_over_exact(
        power_law(1.0, 1e3 * MEC2_EV, 1e6 * MEC2_EV), 1e3
    )
    middle = (x > 1.0) & (x < 1e6)
    r /= np.median(r[middle])
    assert r[x < 1.0].max() == pytest.approx(1.026, abs=2e-3)
    np.testing.assert_allclose(r[middle], 1.0, atol=1e-3)


def jones_F(eps, gamma):
    """The source of this inverse-Compton cooling function is Jones 1965
    (eqs. 13-15)."""

    def f1(z):  # eq. 14
        return (
            (z + 6 + 3 / z) * mp.log(1 + 2 * z)
            - (mp.mpf(22) / 3 * z**3 + 24 * z**2 + 18 * z + 4)
            / (1 + 2 * z) ** 2
            - 2
            + 2 * mp.polylog(2, -2 * z)
        )

    def f2(z):  # eq. 15
        return (
            (z + mp.mpf(31) / 6 + 5 / z + 3 / (2 * z**2)) * mp.log(1 + 2 * z)
            - (
                mp.mpf(22) / 3 * z**3
                + 28 * z**2
                + mp.mpf(103) / 3 * z
                + 17
                + 3 / z
            )
            / (1 + 2 * z) ** 2
            - 2
            + mp.polylog(2, -2 * z)
        )

    g = gamma + mp.sqrt(gamma**2 - 1)  # gamma (1 + beta), after eq. 13
    return gamma * (f1(eps * g) - f1(eps / g)) - eps * (
        f2(eps * g) - f2(eps / g)
    )  # eq. 13


@pytest.fixture(scope="module")
def photon_line():
    a = new(photopion=False, bethe_heitler=False, pp=False)
    Eg = a.get_egrid_photons()
    j = np.argmin(np.abs(Eg - 25.0))
    a.set_current_densities_photons(
        np.where(np.arange(Eg.size) == j, 1e10, 0.0)
    )
    a.evolve_step()

    def F(eps, gamma):
        with mp.workdps(90):
            return np.array(
                [float(jones_F(mp.mpf(eps), mp.mpf(g))) for g in gamma]
            )

    return a, Eg[j], F


@pytest.mark.parametrize(
    "species, grid, mass, band, covers, norm_below, rtol",
    [
        # AM3's dilogarithm was 3.0e-4 off at -2z = -20.
        # So f1 and f2 jumped at z = 10. The cooling time was 4.4e-5 off.
        pytest.param(
            "pair",
            "lep",
            MEC2_EV,
            (0.3, 1e3),
            lambda z: z.size >= 80,
            np.inf,
            1e-9,
            id="test_inverse_compton_cooling_functions_with_the_dilogarithm",
        ),
        # AM3 read photon bins past the end of the array in the top 49 bins.
        # The top 30 got cooling times of 1e-187 to 1e-18 s, and negative ones.
        pytest.param(
            "pion",
            "had",
            MASS_EV["MASS_PI"],
            (0.0, np.inf),
            lambda z: True,
            np.inf,
            3e-3,
            id="test_inverse_compton_cooling_of_hadrons_in_every_bin"
            "-pion-139570390.0",
        ),
    ],
)
def test_inverse_compton_cooling_time_follows_jones_functions(
    photon_line, species, grid, mass, band, covers, norm_below, rtol
):
    """Particles in photons of one energy eps (photon_line) have the
    inverse-Compton cooling time t ∝ gamma^3 / F(eps, gamma) of Jones 1965, in
    units of their rest energy. The hadron row takes every bin, also the top
    ones, whose kernels reach past the photon grid."""
    a, Eg, F = photon_line
    t = getattr(a, f"get_t_{species}_compton")()
    gamma = getattr(a, f"get_egrid_{grid}")() / mass
    eps = Eg / mass
    z = eps * (gamma + np.sqrt(np.maximum(gamma * gamma - 1, 0.0)))
    sel = (z > band[0]) & (z < band[1])
    assert covers(z[sel])
    r = t[sel] * F(eps, gamma[sel]) / gamma[sel] ** 3
    assert np.all(np.isfinite(r)) and np.all(r > 0)
    r = r / np.median(r[z[sel] < norm_below])
    np.testing.assert_allclose(r, 1.0, rtol=rtol)


def kn_average(L):
    """This closed form is the Klein-Nishina cross section averaged over the
    angles between a photon and e+- of Lorentz factor gamma >> 1. It is
    (2/L^2) int_0^L x sigma_KN(x) dx / sigma_T with L = 2 gamma eps."""
    with mp.workdps(50):
        L = mp.mpf(L)
        s = (
            -2 * L * (4 + 9 * L + L * L)
            + (4 + L) * (1 + 2 * L) ** 2 * mp.log(1 + 2 * L)
            + 4 * L * (1 + 2 * L) * mp.polylog(2, -2 * L)
        )
        return float(3 * s / (8 * L**3 * (1 + 2 * L)))


@pytest.mark.parametrize(
    "band, covers, norm, rtol",
    [
        # AM3 took 1 - 4L/3 below L = 1e-3, which is 2.1e-6 too small at
        # L = 1e-3. Above, its closed form canceled. It was 1.2e-7 off. With
        # AM3's dilogarithm, the rate was up to 1.8 % too large at L = 1.1 and
        # 0.9 % too small at L = 5.4. am3_mojo fits the rate at low L with an
        # error below 1e-9 (FAR_TOL of utils/diagonals.mojo), and its other sums
        # are in Float32.
        pytest.param(
            (1e-8, 1e3),
            lambda L: (L < 1e-7).any() and (L > 1e2).any(),
            lambda L, r: np.median(r),
            SUM_RTOL,
            id="test_inverse_compton_photon_loss_from_its_series",
        ),
    ],
)
def test_inverse_compton_photon_loss_follows_kn_average(
    band, covers, norm, rtol
):
    """Photons scatter off e+- of one Lorentz factor gamma >> 1 at the rate
    sigma_T c n kn_average(L), L = 2 gamma eps. So the photons'
    inverse-Compton timescale is proportional to 1 / kn_average(L) for L in
    band."""
    a = new(
        off=CLOSED_BOX + ADDED_LEPTONIC,
        electron_compton=True,
        electron_compton_cooling=False,
    )
    E, Eg = a.get_egrid_lep(), a.get_egrid_photons()
    n = line(1e10, 1e9)(E)
    a.set_current_densities_electrons(n)
    a.evolve_step()
    t = a.get_t_photon_compton()
    L = 2 * (E[n > 0][0] / MEC2_EV) * (Eg / MEC2_EV)
    sel = (L >= band[0]) & (L <= band[1])
    assert covers(L[sel])
    r = t[sel] * np.array([kn_average(x) for x in L[sel]])
    np.testing.assert_allclose(r / norm(L[sel], r), 1.0, rtol=rtol, atol=0.0)


def test_inverse_compton_photons_carry_the_energy_of_the_cooling():
    """An e+- of one energy scatters photons of one energy, at L = 2 gamma eps
    from 1e-3 to 3e7. The scattered photons carry the energy that the
    inverse-Compton cooling of the e+- (Jones' function) takes. Their number is
    that of the scatterings, sigma_T c kn_average(L) per e+- and photon. Both
    hold to 1e-3 (0.9994-0.9999 and 0.9996-1.0000 at these L).

    AM3 took point values in the top bins below the kinematic maximum
    (Blumenthal & Gould 1970, eq. 2.48). The photons then carried 0.945-1.065
    times the energy lost for L < 10. For 10 <= L < 1e3, AM3 averaged 100
    points per bin, booked at the bin centers. This gave up to 1.027 times the
    energy. For L >= 1e3, it added its two-bin approximation of the bins' upper
    halves to the point value of the bin below the electron's energy. So it
    counted the upper half of that bin twice. This gave 1.035-1.096 times the
    energy, and 1.035-1.085 photons per scattering."""
    a = new(
        off=CLOSED_BOX + ADDED_LEPTONIC,
        electron_compton=True,
        compton_photon_energy_loss=False,
        dt=1.0,
    )
    E, Eg = a.get_egrid_lep(), a.get_egrid_photons()
    eps = 1e-6
    ph = line(1.0, eps * MEC2_EV)(Eg)
    target = ph > 0
    energies, numbers = [], []
    for L in 10.0 ** np.arange(-3.0, 7.6, 0.5):
        j = np.argmin(np.abs(np.log(E / (L / (2.0 * eps) * MEC2_EV))))
        n = np.where(np.arange(E.size) == j, 1e6, 0.0)
        a.clear_am3()
        a.set_current_densities_electrons(n)
        a.set_current_densities_photons(ph)
        a.evolve_step()
        made = np.where(target, 0.0, a.get_photons())
        t = a.get_t_pair_compton()
        energies.append(energy(made, Eg) / energy(n / t[j], E))
        L_grid = 2.0 * E[j] * Eg[target][0] / MEC2_EV**2
        scatterings = number(n) * number(ph) * SIGMA_T_C * kn_average(L_grid)
        numbers.append(number(made) / scatterings)
    np.testing.assert_allclose(energies, 1.0, atol=1e-3)
    np.testing.assert_allclose(numbers, 1.0, atol=1e-3)


def test_muons_of_pion_decay():
    """Every pi+ decay makes one muon: a mu+_L with the energy fraction
    distribution (x - r) / ((1 - r)^2 x) on [r, 1], or a mu+_R with
    r (1 - x) / ((1 - r)^2 x), r = (m_mu/m_pi)^2 (AM3 paper and
    Lipari et al. 2007). AM3 took these at the grid points and dropped x = 1,
    where the first is largest. A decay made 0.876 muons (0.549 of them mu+_L
    for 0.592), with 0.668 of the pion's energy for (1 + r)/2 = 0.786. The muons
    are one per decay, with the right helicities, and their energy is right to
    the binning's 0.2 %."""
    a = new(
        off=(
            "escape",
            "expansion",
            "adiabatic_cooling",
            "pion_syn",
            "pion_compton",
            "muon_syn",
            "muon_compton",
            "muon_decay",
        ),
        dt=1.0,
    )  # dt is far longer than the decay times of these pions (2e-4 s).
    E = a.get_egrid_had()
    q = line(1.0, 1e12)(E)
    a.set_injection_rate_pion_plus(q)
    evolve(a, 10)
    decays = 10 * number(q) - number(a.get_pion_plus())
    left, right = a.get_mu_plus_left(), a.get_mu_plus_right()
    n = number(left + right)
    r = (MASS_GEV["MASS_MU"] / MASS_GEV["MASS_PI"]) ** 2
    assert abs(n / decays - 1) < 1e-4
    np.testing.assert_allclose(
        number(left) / n,
        1 - r * (np.log(1 / r) - 1 + r) / (1 - r) ** 2,
        rtol=1e-9,
    )
    np.testing.assert_allclose(
        energy(left + right, E) / (decays * E[q > 0][0]),
        (1 + r) / 2,
        rtol=5e-3,
    )


def test_pairs_of_muon_decay_by_helicity():
    """In V-A muon decay, the e+- have the spectrum of the decay's nu_mu-type
    neutrino. This spectrum depends on the muon's helicity h: 4/3 (1 - x^3) for
    h = +1 and 2 - 6x^2 + 4x^3 for h = -1 (for mu+, the reverse for mu-). The
    mean energy fractions are 0.4 and 0.3 (the nu_mu spectra of the AM3 paper
    and Lipari et al. 2007). AM3 gave the e+- of every muon 4/3 (1 - x^3)
    ("omitting chiralities"). So the e+- of the mu+_L and mu-_R took 0.40 of the
    muon energy instead of 0.30. Their decays made 10 % more energy than the
    muons had. Muons of each state give one e+- per decay, with the mean energy
    of the muon's helicity. This holds to the kernel's discretization, 0.7 % for
    h = +1."""
    states = [
        ("mu_plus_left", "get_positrons", 0.3),
        ("mu_plus_right", "get_positrons", 0.4),
        ("mu_minus_left", "get_electrons", 0.4),
        ("mu_minus_right", "get_electrons", 0.3),
    ]
    for state, getter, mean in states:
        # dt is far longer than the decay time of these muons (2e-2 s).
        a = new(
            off=(
                "photopion",
                "pp",
                "bethe_heitler",
                "escape",
                "expansion",
                "adiabatic_cooling",
                "muon_syn",
                "muon_compton",
                "electron_syn",
                "electron_compton",
                "annihilation",
                "ssa",
            )
            + ADDED_LEPTONIC,
            dt=1.0,
        )
        E, El = a.get_egrid_had(), a.get_egrid_lep()
        q = line(1.0, 1e12)(E)
        getattr(a, "set_injection_rate_" + state)(q)
        evolve(a, 10)
        decays = 10 * number(q) - number(a.get_muons())
        n = getattr(a, getter)()
        assert abs(number(n) / decays - 1) < 5e-3, state
        np.testing.assert_allclose(
            energy(n, El) / (decays * E[q > 0][0]),
            mean,
            rtol=1e-2,
            err_msg=state,
        )


# ------------------------------------------------------------ switches
DECAY_OUTPUTS = (
    "get_protons",
    "get_neutrons",
    "get_pions",
    "get_muons",
    "get_neutrinos",
    "get_pairs",
    "get_photons",
    "get_kaons",
    "get_charm_hadrons",
)


def assert_same_outputs(a, b):
    for g in DECAY_OUTPUTS:
        np.testing.assert_array_equal(getattr(a, g)(), getattr(b, g)(), g)


def test_estimated_max_energies_with_extra_cooling():
    """The maximum-energy estimates take the extra cooling of the e+- and the
    protons, which their cooling has too. With 1 s above 1e11 eV, the estimate
    is the first energy where acceleration takes longer. The e+- stand for
    both species here. Their energy is 9.1e12 eV. (Both estimates left the
    extra cooling out. That of the e+- was 5.0e13 eV.)"""
    a = electrons_in_1_gauss(("hadronic",), 1e4)
    E = a.get_egrid_lep()
    a.set_t_pair_extra_cooling(np.where(E > 1e11, 1.0, 1e30))
    evolve(a, 5)
    slower = a.get_t_pair_acceleration() > 1.0
    emax = a.get_estimated_electron_emax()
    assert emax == pytest.approx(E[np.argmax(slower & (E > 1e11))], rel=1e-12)


# ------------------------------------------------------------ optimizations
def test_grid_index_of_a_grid_point():
    """For the energy of every point of its grid, eV_to_*_grid_index gives
    the point's own index. For the energies 1e-6 of a bin below and above that
    point, it gives the point below and the point itself. A power-law
    injection whose minimum energy is that of a grid point starts there. (The
    integer part of ln(E / E_0) / dlnE gave the point below to 14 of the 340
    lepton points of the default grids with am3_mojo's PDG constants. It did
    the same to 13 photon, 11 hadron and 7 neutrino points. An injection
    from lepton point 43 started at 42.)"""
    a = new(init=False)
    for grid, getter in (
        ("lep", "lep"),
        ("photon", "photons"),
        ("had", "had"),
        ("neutrino", "neutrinos"),
    ):
        E = getattr(a, f"get_egrid_{getter}")()
        index = getattr(a, f"eV_to_{grid}_grid_index")
        own = list(range(E.size))
        assert [index(e) for e in E] == own, grid
        assert [index(e * (1 + 1e-7)) for e in E] == own, grid
        assert [index(e * (1 - 1e-7)) for e in E[1:]] == own[:-1], grid
    E = a.get_egrid_lep()
    for k in (43, 44, 81):
        a.set_powerlaw_injection_parameters_electrons(
            1e44, 1e42, E[k], E[k], 1e12, 2.0, 2.0, 1.0
        )
        assert np.flatnonzero(a.get_injection_rate_electrons())[0] == k


@pytest.fixture(scope="module")
def pair_kernels(tmp_path_factory):
    return harness.build("pair_kernels_mojo", tmp_path_factory.mktemp("pk"))


# ------------------------------------------------------------ the interface
# Every array setter takes its array through the same two checks.
def test_arrays_of_the_wrong_length_are_rejected():
    a = new(init=False)
    with pytest.raises(Exception, match="elements"):
        a.set_injection_rate_electrons(np.ones(7))
    # The array has as many values as the grid has, so only the dimension check
    # rejects it.
    with pytest.raises(Exception, match="Number of dimensions"):
        a.set_injection_rate_electrons(np.ones((1, a.get_egrid_lep().size)))


# A numpy view can skip values in memory, as a column of a table or a reversed
# array does. Every array setter converts its array in the same way, and takes
# the values of the view: bitwise those of a copy of it. (AM3's setters take the
# doubles that follow the first one in memory. From a column, these are values
# of the other columns too. From a reversed array, they are values past its
# end.)
def test_a_column_of_a_table_and_a_reversed_array_give_their_values():
    a = new(init=False)
    n = a.get_grid_size_photons()
    x = np.arange(1.0, n + 1.0)
    table = np.column_stack([3.0 * x, x, 2.0 * x])
    # Known values follow the reversed view in memory, so that a read past its
    # end gives wrong values rather than a crash.
    longer = np.concatenate([x, np.full(n, 7.0)])
    for view in (table[:, 1], longer[:n][::-1]):
        a.set_current_densities_photons(view)
        got = a.get_photons()
        a.set_current_densities_photons(view.copy())
        assert np.array_equal(got, a.get_photons())


def assert_same_state(a, state):
    for k, v in dump_state(a).items():
        np.testing.assert_array_equal(v, state[k], err_msg=k)


def grid_of(setter):
    for key, grid in (
        ("neutrino", "neutrinos"),
        ("photon", "photons"),
        ("electron", "lep"),
        ("positron", "lep"),
        ("pair", "lep"),
    ):
        if key in setter:
            return grid
    return "had"


def leptonic_source():
    a = new(off=("hadronic",))
    a.set_mag_field(1.0)
    a.set_escape_timescale(1e5)
    a.set_solver_time_step(1e3)
    a.set_powerlaw_injection_parameters_electrons(
        1e47, 1e46, 1e7, 1e7, 1e12, 2.0, 2.0, 1.0
    )
    return evolve(a, 3)


def test_timescales_that_are_not_positive_are_rejected():
    """Every timescale setter raises for a timescale of 0, -0.0 or below, or one
    whose rate 1/t overflows (1e-320 s). Every escape-fraction setter raises for
    a negative fraction. The setters leave the object as it was: every getter
    returns what it did, and one more step gives the run without the calls. (The
    setters took these values. With a photon escape time of 0 in bin 300, the
    next step raised in the photon solver after it advanced the e+-. With an
    escape timescale of -1e4 s, the electrons grew to 76 times those of 1e4 s in
    40 steps.)"""
    a, ref = leptonic_source(), leptonic_source()
    state = dump_state(a)
    bad = (0.0, -0.0, -1e4, 1e-320)
    for setter in ("set_escape_timescale", "set_expansion_timescale"):
        for t in bad:
            with pytest.raises(Exception, match="timescale >= 1e-200 s"):
                getattr(a, setter)(t)
    setters = [name for name in dir(a) if name.startswith("set_t_")]
    assert len(setters) == 16
    for setter in setters:
        for t in bad:
            v = np.ones(getattr(a, "get_grid_size_" + grid_of(setter))())
            v[300] = t
            with pytest.raises(Exception, match="timescale >= 1e-200 s"):
                getattr(a, setter)(v)
    fractions = [n for n in dir(a) if n.startswith("set_escape_fraction_")]
    assert len(fractions) == 9
    for setter in fractions:
        with pytest.raises(Exception, match=">= 0"):
            getattr(a, setter)(-0.5)
    assert_same_state(a, state)
    assert_same_outputs(evolve(a, 1), evolve(ref, 1))


def hadrons_alone(off):
    a = new(off=off + ("proton_syn", "proton_compton"), dt=1e3)
    a.set_mag_field(1e-3)
    a.set_escape_timescale(1e30)
    return a, a.get_egrid_had(), a.get_egrid_photons()


def test_photopion_photon_loss_timescale_on_the_photon_grid():
    """get_t_photon_photopion gives the photons' photo-pion loss rate on the
    photon grid, as they evolve with it. Where the rate is above 1e-3 of its
    peak, photons with this loss alone decay in a step at the rate 1/t
    (to 1e-6). (The getter returned the rate on the photon grid of the
    hadrons, 0.21 bin below. This rate was 4.8 % off in the median of these
    bins, and 22 % at 460 keV.)"""
    a, E, Eg = hadrons_alone(
        ("bethe_heitler", "pp", "photopion_emission", "annihilation")
        + ("neutron_decay",)
    )
    a.set_solver_time_step(1.0)
    a.set_current_densities_protons(
        np.where((E > 1e10) & (E < 1e17), 1e37 / E**2, 0.0)
    )
    n0 = np.where((Eg > 0.1) & (Eg < 1e8), 1e12 / Eg**1.5, 0.0)
    a.set_current_densities_photons(n0)
    a.evolve_step()
    rate = 1 / a.get_t_photon_photopion()
    m = rate > 1e-3 * rate.max()
    assert np.isfinite(rate).all() and m.sum() >= 30
    np.testing.assert_allclose(
        -np.log(a.get_photons()[m] / n0[m]), rate[m], rtol=1e-6
    )


# ------------------------------------------------------------ e+e- annihilation


# -------------------------------------------------- energy of the products
DECAY_ALONE = (
    "photopion",
    "pp",
    "bethe_heitler",
    "escape",
    "expansion",
    "adiabatic_cooling",
    "electron_syn",
    "electron_compton",
    "annihilation",
    "proton_syn",
    "proton_compton",
) + ADDED_LEPTONIC


def test_pi0_decay_photons_carry_the_energy_of_the_pions():
    """With pi0 decay the only process and its Dalitz decay off, there are
    2 photons per pi0, with cosh(dlnE / 2) = 1.00125 times the pions' energy.
    This is the energy of a spectrum flat in energy booked at the centers of
    its bins. (AM3 took the point values of the spectrum of a pi0 at
    (E_j + E_j+1) / 2. This gave 1.048 times the energy and 1.9967 photons per
    pi0: AM3 bug.)"""
    a = new(off=DECAY_ALONE, dt=1.0, muon_decay=False, pion_dalitz_decay=False)
    Eh, Eg = a.get_egrid_had(), a.get_egrid_photons()
    pions = power_law(1.0, 1e12, 1e16)(Eh)
    a.set_injection_rate_pi0(pions)
    a.evolve_step()
    photons = a.get_photons()
    assert number(photons) / number(pions) == pytest.approx(2.0, rel=1e-12)
    assert energy(photons, Eg) / energy(pions, Eh) == pytest.approx(
        np.cosh(DLNE / 2), rel=1e-4
    )


def test_number_split_keeps_number_and_energy(tmp_path):
    """number_split shares a product at the position x between the grid points
    around it, so that they hold its energy. The points also hold its number,
    as the shares add up to 1. (AM3's share of the upper point,
    f + f (1 - f) dlnE / 2 for the fraction f of x, is the weight of an
    interpolation. This share booked the photo-pion pions, kaons and charm
    hadrons up to 0.25 % too high in energy: AM3 bug.)"""
    x = np.array([-3.7, -0.5, 0.25, 0.5, 0.75, 2.9, 17.123])
    i, r = (
        harness.run("number_split_mojo", tmp_path, DLNE, *x.tolist())
        .reshape(-1, 2)
        .T
    )
    assert np.array_equal(i, np.floor(x))
    np.testing.assert_allclose(
        (1 - r) * np.exp(i * DLNE) + r * np.exp((i + 1) * DLNE),
        np.exp(x * DLNE),
        rtol=1e-14,
    )


# ------------------------------------------------------------ the interface
def test_expansion_dilutes_every_species_as_escape_does():
    """The expansion dilutes every species on its timescale, as an escape on
    that timescale does. This includes the kaons and the charm hadrons. (The
    manager adds the dilution species by species, in 8 places.)"""

    def run(expansion):
        a = new(
            grid=GRID_TO_1E21_EV,
            photopion=False,
            pp=True,
            kaons=True,
            charm=True,
            expansion=expansion,
            escape=not expansion,
            adiabatic_cooling=False,
            dt=1e2,
            init=False,
        )
        a.set_mag_field(0.0)
        quiet(a.init_kernels)
        a.set_expansion_timescale(1e3)
        for species, grid in (
            ("photon", "photons"),
            ("pair", "lep"),
            ("proton", "had"),
            ("neutron", "had"),
            ("pion", "had"),
            ("muon", "had"),
            ("neutrino", "neutrinos"),
        ):
            n = getattr(a, "get_egrid_" + grid)().size
            getattr(a, f"set_t_{species}_escape")(np.full(n, 1e3))
        a.set_pp_target_proton_density(1e10)
        a.set_powerlaw_injection_parameters_protons(*PROTONS_TO_1E20_EV)
        a.set_current_densities_neutrons(flat(1e12, 1e18)(a.get_egrid_had()))
        return dump_state(evolve(a, 2))

    expanding, escaping = run(True), run(False)
    assert expanding["get_kaons"].max() > 0
    assert expanding["get_charm_hadrons"].max() > 0
    for k, v in expanding.items():
        # The timescales and switches differ, so the comparison leaves them out.
        if not k.startswith(("get_t_", "get_process_")) and not any(
            s in k for s in ("escape", "expansion")
        ):
            np.testing.assert_array_equal(v, escaping[k], err_msg=k)


# ---------------------------------------------- the solver and the estimates
def test_particles_cooled_from_far_above_keep_their_number():
    """Electrons of one bin cool by synchrotron for one step of 250 to 2500 of
    their cooling times. They end near the energy where |A| dt = 1, which the
    top cell of the Chang & Cooper window holds, and keep their number. (The
    window ended at the last bin center with |A| dt < 1. For 11 of the 21 steps
    of this test, the electrons then ended in the lower half of the cell of the
    lowest regime-4 bin. The inflow of the window below counts what crosses its
    top edge, and regime 4 takes point values at its bin centers. So neither
    counted them, and none of them were left.)"""
    a = new(
        off=LEPTONS_ALONE
        + ("escape", "quantum_syn", "quantum_syn_cooling")
        + ADDED_LEPTONIC,
        dt=1e4,
    )
    a.set_mag_field(1.0)
    n0 = line(1.0, 1e13)(a.get_egrid_lep())
    assert np.count_nonzero(n0) == 1
    for dt in np.geomspace(1e4, 1e5, 21):
        a.clear_particle_densities()
        a.set_solver_time_step(dt)
        a.set_current_densities_electrons(n0)
        a.evolve_step()
        assert number(a.get_electrons()) / number(n0) == pytest.approx(
            1.0, abs=1e-12
        ), dt


def test_electrons_cooling_into_a_window_from_far_above_keep_their_number():
    """Electrons injected evenly in ln E cool by synchrotron. In the steady
    state with an escape, their number is q t_esc. The reason is that cooling
    keeps the number and no electron reaches the grid's bottom within t_esc.
    With cooling only, from no electrons at t = 0, their number is q t. In every
    run, |number / injected - 1| is below 1e-3 at every checkpoint (the largest
    is 8e-4). (AM3's windows take in no particles from beyond the 10 cells
    padded above them within a step. So where the cooling above is faster, the
    windows lose particles. With cooling only, they lose 3 % of the electrons in
    50 steps of 100 s and 25 % in 20 steps of 1e3 s. In 10 steps of 1e4 s, they
    lose 28 %.)"""
    off = (
        LEPTONS_ALONE + ("quantum_syn", "quantum_syn_cooling") + ADDED_LEPTONIC
    )
    t_esc = 1e4

    def deviations(dt, steps, escape, checkpoints=()):
        a = new(off=off, dt=dt, escape=escape, electron_syn=True)
        a.set_mag_field(30.0)
        a.set_escape_timescale(t_esc)
        q = per_ln_e(np.array(a.get_egrid_lep()))
        a.set_injection_rate_electrons(list(q))
        out = []
        for k in range(1, steps + 1):
            a.evolve_step()
            if k in checkpoints or k == steps:
                n = np.sum(np.array(a.get_electrons()))
                out.append(n / (np.sum(q) * (t_esc if escape else k * dt)) - 1)
        return out

    for f, steps in ((1e-2, 3000), (0.1, 400), (1.0, 100), (1e4, 8)):
        d = deviations(f * t_esc, steps, True)
        assert max(map(abs, d)) < 1e-3, f"escape, dt = {f} t_esc"
    for dt, steps in ((1e2, 50), (1e3, 20), (1e4, 10)):
        d = deviations(dt, steps, False, checkpoints=(1, 2, 5))
        assert max(map(abs, d)) < 1e-3, f"cooling only, dt = {dt} s"


def test_escape_only_steps_are_exact():
    """Photons only escape, at a rate a, in steps of a dt = 0.0999. After
    50 steps of free escape, they number n0 e^(-50 a dt). After 3 steps of a
    constant injection q from none, they number (q / a)(1 - e^(-3 a dt)).
    Both hold to 1e-12. So does free escape over one step of a dt = 30, which
    1 + expm1(-a dt) puts 1.7e-4 off. (Below a dt = 0.1, the step took
    e^(-a dt) and (1 - e^(-a dt)) / a to second order in a dt. This gave
    9.0e-3 too many photons after the 50 steps and 1.5e-3 too few after
    the 3, but none from 0.1 on.)"""
    a = new(off=LEPTONS_ALONE + ("electron_syn",) + ADDED_LEPTONIC, dt=1e3)
    a.set_escape_timescale(1e4)
    E = a.get_egrid_photons()
    k = int(np.argmin(np.abs(np.log(E))))
    t_esc = a.get_t_photon_escape()[k]
    a.set_solver_time_step(0.0999 * t_esc)
    a.set_current_densities_photons(line(1.0, 1.0)(E))
    evolve(a, 50)
    assert a.get_photons()[k] == pytest.approx(
        np.exp(-50 * 0.0999), rel=1e-12, abs=0
    )
    a.clear_particle_densities()
    a.set_injection_rate_photons(line(1.0, 1.0)(E))
    evolve(a, 3)
    assert a.get_photons()[k] == pytest.approx(
        -t_esc * np.expm1(-3 * 0.0999), rel=1e-12
    )
    a.clear_particle_densities()
    a.set_injection_rate_photons(np.zeros(E.size))
    a.set_solver_time_step(30.0 * t_esc)
    a.set_current_densities_photons(line(1.0, 1.0)(E))
    a.evolve_step()
    assert a.get_photons()[k] == pytest.approx(np.exp(-30.0), rel=1e-12, abs=0)


def test_gamma_gamma_pairs_against_the_absorbed_photons():
    """The e+- of the full gamma-gamma kernel keep the energy and the number
    of the absorbed photons (e+ and e- per photon), less the e+- below
    gamma = 1.16. The solver leaves those out (lepton bins 0 and 1). (AM3
    gave the pairs of the full kernel the energy of the absorbed photons above
    m_e c^2 only. This gave 0.939 instead of 0.988 for photons from 0.1 to
    10 MeV. Its pair spectrum came out up to 2.7 times the exact one near the
    threshold.)"""
    e_min = 1e5
    e_max = 1e7
    in_energy = 0.988
    in_number = 0.955
    a = new(
        off=CLOSED_BOX + ADDED_LEPTONIC, annihilation=True, dt=1.0, init=False
    )
    a.set_optimize_annihilation_pair_emission(False)
    quiet(a.init_kernels)
    El, Eg = a.get_egrid_lep(), a.get_egrid_photons()
    photons = power_law(1e9, e_min, e_max)(Eg)
    for _ in range(2):
        a.set_current_densities_photons(photons)
        before = a.get_pairs()
        a.evolve_step()
    pairs, lost = a.get_pairs() - before, photons - a.get_photons()
    assert energy(pairs, El) / energy(lost, Eg) == pytest.approx(
        in_energy, abs=1e-3
    )
    assert number(pairs) / number(lost) == pytest.approx(in_number, abs=1e-3)


def gamma_gamma_lines(e1_bin, products):
    a = gamma_gamma_box(off=ADDED_LEPTONIC)
    El, Eg = a.get_egrid_lep(), a.get_egrid_photons()
    ind = int(np.argmin(np.abs(Eg - MEC2_EV)))
    out = []
    for s in products:
        k2 = 2 * ind + int(round(np.log(s) / DLNE)) - e1_bin
        photons = np.zeros(Eg.size)
        photons[[e1_bin, k2]] = 1e10
        absorbed, pairs = gamma_gamma_pairs(a, photons)
        mean = 0.5 * (Eg[e1_bin] + Eg[k2])
        out.append(
            (
                number(pairs) / number(absorbed),
                number(pairs[El > mean]) / number(pairs),
                energy(pairs, El) / energy(absorbed, Eg),
            )
        )
    return np.array(out)


@pytest.mark.parametrize(
    "lines, per_photon, energy, above",
    [
        # The kernel took the pair spectrum at the lepton grid points.
        # It made up to 3.76 e+- per photon, only 0.13 of them above the mean.
        pytest.param(
            [(450, (20.0, 403.0, 8.1e3, 8.9e5))],
            1e-3,
            None,
            (0.48, 0.51),
            id="test_gamma_gamma_pairs_of_photons_far_above_their_threshold",
        ),
        # The pair spectrum took leading-order forms above h = 1000.
        # So it made 2.06 and 2.68 e+- per absorbed photon, or none.
        pytest.param(
            [(240, np.exp([0.1, 0.2])), (239, np.exp([0.1]))],
            2e-3,
            dict(atol=1e-6),
            None,
            id="test_gamma_gamma_pairs_of_photons_near_their_threshold",
        ),
    ],
)
def test_gamma_gamma_pairs_one_per_absorbed_photon(
    lines, per_photon, energy, above
):
    """With the full gamma-gamma kernel, two photon lines make one e+- per
    photon absorbed, to per_photon. Where a row says so, the pairs also carry
    the absorbed energy. Where a row says so, their share above the lines'
    mean energy lies in the open interval above."""
    r = np.vstack([gamma_gamma_lines(e1_bin, s) for e1_bin, s in lines])
    np.testing.assert_allclose(r[:, 0], 1.0, atol=per_photon)
    if energy is not None:
        np.testing.assert_allclose(r[:, 2], 1.0, **energy)
    if above is not None:
        assert np.all((r[:, 1] > above[0]) & (r[:, 1] < above[1]))


def test_gamma_gamma_pair_spectrum_against_the_photon_loss(pair_kernels):
    """The pair spectrum of the full gamma-gamma kernel integrates to phibar / 4
    (to 1e-3). This holds for photons of e1 e2 from 1.11 to 1e5 in units of
    (m_e c^2)^2 and e2 / e1 from 1 to 1e21. So its pairs are the photons that
    the photon loss takes, as eqs. 148-149 of Vurm & Poutanen (2009) require.
    (AM3 took leading-order forms of eq. 149 above h = 1000 and tables of A0 of
    step 0.01 below h = 20. Its lower limit X- had a wrong first-order term
    where one lepton is below gamma = 10 and the other above. The integral was
    2.64 times phibar / 4 at e1 e2 = 1.11 for e2 / e1 >= 1e4 and 0.90 for equal
    photons there. It was 1.04 for e1 e2 = 2.2 and e2 / e1 = 100.)"""
    norm = harness.output(pair_kernels)
    assert norm.size == 63
    np.testing.assert_allclose(norm, 0.25, rtol=1e-3)


# ------------------------------------------------ the solver: cooling jumps
def test_steady_flow_below_a_jump_of_the_cooling():
    """Below 1e10 eV, the electrons cool 20 times faster than above. There, the
    steady state is that of the continuous equation (source_integral) to 1e-3.
    The window is of regime 4. (In the cell where |A| jumps, the windows took
    the density at y linearly in ln E. This overstates the flux n |A| of the
    steady flow there. The 6 bins whose electrons come from that cell held up
    to 2.45 times the steady state, and so did the bins that they fed.)"""
    t_esc_mid = 1e8
    a, E, q, t_cool, t_esc = cooling_jump(50.0, t_esc_mid, off=ADDED_LEPTONIC)
    n = evolve(a, 400).get_electrons()
    exact = source_integral(E, q, t_cool, t_esc)
    sel = (E > 1.1e8) & (E <= 1e10)
    np.testing.assert_allclose(n[sel], exact[sel], rtol=1e-3)


# ---------------------------------------------- the Bethe-Heitler pair spectrum
def test_bethe_heitler_pairs_carry_the_loss_below_the_born_limit():
    """The protons are on photons of one energy, with 2 gamma_p eps from 2.2 to
    540. This is below the Born limit at omega = 600. The Bethe-Heitler pairs
    get the energy that the protons lose by Bethe-Heitler pair production
    (get_t_proton_bethe_heitler, a fit) to 3.5e-3. (AM3's 5 Simpson steps over
    omega and over E_ did not converge, and the pairs got 0.990 to 1.031 times
    the loss there. From 2 gamma_p eps ~ 600 on, they were off by -7 % to
    +17 % per e+- bin and +4.0 % in energy. They got 0.6998 instead of 0.6731
    of the loss at 778.)"""
    off = tuple(p for p in CLOSED_BOX if p != "hadronic")
    a = new(
        off=off + ("photopion", "pp", "proton_compton") + ADDED_LEPTONIC,
        dt=1e-3,
    )
    Eh, Eg = a.get_egrid_had(), a.get_egrid_photons()
    protons = line(1.0, 9.8e15)(Eh)
    x = 2.0 * Eg / MEC2_EV * Eh[protons > 0][0] / MP_C2_EV
    shares = [
        bethe_heitler_share(
            a, protons, np.where(np.arange(Eg.size) == k, 1e12, 0.0)
        )
        for k in np.flatnonzero((x > 2.2) & (x < 540.0))
    ]
    assert len(shares) == 55
    np.testing.assert_allclose(shares, 1.0, rtol=0.0, atol=3.5e-3)


# -------------------------------------------- pp kaons: the loss of the protons
def test_pp_kaons_get_the_energy_that_the_protons_lose_for_them():
    """With pp collisions alone, the kaons get the protons' extra loss (kaons on
    against off), to 1e-4. The protons are in one bin from 6 to 13.5 GeV, from
    1.3 to 100 GeV (the delta approximation) and from 110 to 130 GeV (the
    kernel). Where no kaon is kept, the protons lose nothing extra. (The kaons
    in hadron bins 0 and 1, which the solver empties, were charged too. Protons
    from 6.7 to 8.2 GeV lost 0.7-1.8 % more energy, with no kaon made. The kaons
    got 0.969 and 0.997 times the extra loss in the two bands.)"""
    off = tuple(p for p in CLOSED_BOX if p != "hadronic")
    off += ("pion_syn", "muon_syn", "proton_compton", "pion_compton")
    off += ("muon_compton", "pion_decay", "muon_decay", "bethe_heitler")
    off += ("photopion",) + ADDED_LEPTONIC
    off += ("neutron_decay", "kaon_syn", "kaon_compton", "kaon_decay", "charm")
    a, b = (
        new(off=off, dt=1.0, grid=GRID_TO_1E21_EV, pp=True, kaons=k)
        for k in (True, False)
    )
    E = a.get_egrid_had()
    kaons = ("get_kaon_plus", "get_kaon_minus", "get_kaon_0S", "get_kaon_0L")

    def lost_and_made(c, protons):
        c.set_pp_target_proton_density(1e10)
        c.set_current_densities_protons(protons)
        before = sum(getattr(c, g)() for g in kaons)
        c.evolve_step()
        made = sum(getattr(c, g)() for g in kaons) - before
        return energy(protons - c.get_protons(), E), energy(made, E)

    sources = [
        np.where(np.arange(E.size) == j, 1.0, 0.0) for j in range(18, 27)
    ]
    sources += [
        np.where((E >= lo) & (E <= hi), lo / E, 0.0)
        for lo, hi in ((1.3e9, 1e11), (1.1e11, 1.3e11))
    ]
    shares, none = [], 0
    for protons in sources:
        (lost, made), (lost_off, _) = (
            lost_and_made(c, protons) for c in (a, b)
        )
        if made == 0.0:
            # The rates of the higher bins change the rounding of the step.
            assert lost == pytest.approx(lost_off, rel=1e-9)
            none += 1
        else:
            shares.append(made / (lost - lost_off))
    assert none == 4
    np.testing.assert_allclose(shares, 1.0, rtol=1e-4)


# ---------------------------------------------- the solver: regime 2's step


def test_electrons_in_a_window_lose_the_energy_of_their_cooling():
    """In a closed box, electrons of 1 TeV cool with the same time t_cool at all
    energies. They are in a Chang & Cooper window, at a Courant number C of 7.
    Their energy falls as e^(-t / t_cool), and they keep their number (both to
    1e-12, in each of 3 steps). (An electron that moves to the next bin loses
    the part 1 - e^-dlnE of its energy, not dlnE. At AM3's rate of the moves,
    the energy fell as e^(-0.952 t / t_cool). After 3 steps, it was 10.7 % too
    high.)"""
    t_cool = 1429.0
    a = new(off=CLOSED_BOX + ADDED_LEPTONIC, dt=1e3)
    E = a.get_egrid_lep()
    a.set_t_pair_extra_cooling(np.full(E.size, t_cool))
    n0 = line(1.0, 1e12)(E)
    a.set_current_densities_electrons(n0)
    for step in range(1, 4):
        n = evolve(a, 1).get_electrons()
        left = np.exp(-step * 1e3 / t_cool)
        assert energy(n, E) / energy(n0, E) == pytest.approx(left, rel=1e-12)
        assert number(n) == pytest.approx(number(n0), rel=1e-12)


@pytest.mark.parametrize(
    "chi, dt, held",
    [(1e-3, 1.0, 1.001), (1e-3, 10.0, 0.996), (300.0, 0.1, 0.994)],
)
def test_electrons_and_their_photons_hold_the_injected_energy(chi, dt, held):
    """Electrons of 1 PeV come at an even rate into a closed box, where they
    only radiate synchrotron photons. A step takes dt synchrotron times of
    1 PeV. After 600 steps, the electrons and the photons hold `held` times the
    injected energy (to 2e-3).

    A Chang & Cooper window keeps the energy, as at chi = 1e-3 in steps of up to
    one synchrotron time. In longer steps, the electrons cool into the window
    from above. They cross its edge, but radiate from the center of its top bin,
    half a bin lower. So they lose up to 4.9 % of their energy at the edge. At
    chi = 300, electrons cool faster as they lose energy. So they can leave the
    window through its lower edge, and then radiate up to 5 % more than their
    energy there. (With AM3's rate of the Chang & Cooper steps, the first two
    cases held 1.048 and 1.051 times the injected energy.)"""
    a = new(
        off=LEPTONS_ALONE + ("escape",) + ADDED_LEPTONIC,
        electron_syn=True,
        quantum_syn=True,
        quantum_syn_cooling=True,
        dt=1e-30,
    )
    E, Eg = a.get_egrid_lep(), a.get_egrid_photons()
    q = line(1.0, 1e15)(E)
    a.set_mag_field(chi * critical_field() * MEC2_EV / E[q > 0][0])
    dt *= evolve(a, 1).get_t_pair_syn()[q > 0][0]
    a.set_solver_time_step(dt)
    a.set_injection_rate_electrons(q)
    evolve(a, 600)
    total = energy(a.get_electrons(), E) + energy(a.get_photons(), Eg)
    assert total / (600 * dt * energy(q, E)) == pytest.approx(held, abs=2e-3)


def test_electrons_decay_at_their_escape_rate_after_their_source_stops():
    """A Chang & Cooper window at the Courant number C = 7 has an escape of
    a dt = 50, 3 or 1. In each of 3 steps after the source stops, the electrons
    number e^(-a dt) of those of the step before (to 1e-3). (A theta step only
    implicit enough to keep the densities non-negative decays the electrons by
    about 1 / (1 + a dt) per step. It leaves 1.3e19 times e^-50 after one step
    at a dt = 50. At a dt = 3, it leaves 3.8, 15 and 57 times the exact number
    after 1 to 3 steps. At a dt = 1, it leaves 1.27, 1.62 and 2.06 times. AM3's
    Crank-Nicolson steps left none at a dt = 50, and 0.92, 0.86 and 0.81 times
    at a dt = 1. Under a source at a dt = 50, AM3's electrons were 1.92, 0.15,
    1.79, 0.27, ... times their steady state from step to step.)"""
    for t_esc in (20.0, 1e3 / 3.0, 1e3):
        a = window_after_its_source(t_esc, off=ADDED_LEPTONIC)
        n = a.get_electrons()
        for step in range(1, 4):
            n0 = number(n)
            n = evolve(a, 1).get_electrons()
            assert number(n) / n0 == pytest.approx(
                np.exp(-1e3 / t_esc), rel=1e-3, abs=0.0
            ), (t_esc, step)


# ------------------------------------------- the cold e+- and slow e+- Compton
# The review of 2026-12-15 found these bugs in the step of the cold e+- below
# the grid (gas annihilation) and of slow e+- Compton. In COLD_BOX, the
# processes of a test act alone in a closed box.
COLD_BOX = CLOSED_BOX + ADDED_LEPTONIC + GAS_PHOTONS


def cold_box(dt, t_esc=1e4, **switches):
    a = new(
        off=COLD_BOX,
        dt=dt,
        init=False,
        **(
            {"electron_syn": True, "escape": True, "gas_annihilation": True}
            | switches
        ),
    )
    a.set_pp_target_proton_density(0.0)
    a.set_target_electron_density(0.0)
    quiet(a.init_kernels)
    a.set_mag_field(1e3)
    a.set_escape_timescale(t_esc)
    return a


def in_bin(a, i, n):
    return np.where(np.arange(a.get_grid_size_lep()) == i, n / DLNE, 0.0)


def test_cold_pairs_escape_at_their_escape_rate():
    """The e- of lepton bin 10 cool into the cold e- in 30 steps of 100 s,
    while they escape (t_esc = 1e4 s). Then e^-0.3 of them are left (to 1e-4).
    After that, each step of 1e4 or 1e5 s keeps e^(-dt / t_esc) of them (to
    1e-12). (The cold e+- decayed by 1 / (1 + dt / t_esc) per step. This gave
    e / 2 = 1.36 times too many after a step of 1e4 s, and e^10 / 11 = 2002
    times after a step of 1e5 s.)"""
    a = cold_box(100.0)
    a.set_current_densities_electrons(in_bin(a, 10, 1.0))
    c0 = evolve(a, 30).get_cold_electron_density()
    assert c0 == pytest.approx(np.exp(-0.3), rel=1e-4)
    for dt in (1e4, 1e5):
        a.set_solver_time_step(dt)
        c1 = evolve(a, 1).get_cold_electron_density()
        assert c1 == pytest.approx(c0 * np.exp(-dt / 1e4), rel=1e-12), dt
        c0 = c1


def test_cold_pairs_keep_the_charge():
    """2e12 e- and 1e12 e+ per cm^3 and s enter lepton bin 10 without escape.
    They cool into the cold e+- and annihilate there and on the grid. Each
    annihilation takes one e+ and one e-. So at t = 1e5 s, the e- on the grid
    and below it outnumber the e+ by 1e12 t (to 1e-14). (The step counted the
    annihilations of the e+- on the grid with the cold ones three ways. The e-
    led by 0.77 of this.)"""
    dt = 1e3
    a = cold_box(dt, escape=False)
    a.set_injection_rate_electrons(in_bin(a, 10, 2e12))
    a.set_injection_rate_positrons(in_bin(a, 10, 1e12))
    steps = round(1e5 / dt)
    evolve(a, steps)
    lead = (number(a.get_electrons()) + a.get_cold_electron_density()) - (
        number(a.get_positrons()) + a.get_cold_positron_density()
    )
    assert lead == pytest.approx(1e12 * steps * dt, rel=1e-14)


def cold_store_box(dt, q_e, p_bin, t_cool):
    """The e- cool into the cold e- at q_e per cm^3 and s, and the cold e-
    escape in 1e3 s. So they are a store of 1e3 q_e per cm^3. The e+ do not
    escape. So they annihilate in flight with the store, or cool into the cold
    e+ and annihilate there at rest."""
    a = new(off=COLD_BOX, dt=dt, init=False, escape=True, gas_annihilation=True)
    a.set_pp_target_proton_density(0.0)
    a.set_target_electron_density(0.0)
    quiet(a.init_kernels)
    a.set_mag_field(0.0)
    nl = a.get_grid_size_lep()
    t_cooling = np.full(nl, t_cool)
    t_cooling[:4] = 1.0
    a.set_t_pair_extra_cooling(t_cooling)
    t_esc = np.full(nl, 1e300)
    t_esc[2] = 1e3
    a.set_t_pair_escape(t_esc)
    a.set_injection_rate_electrons(in_bin(a, 3, q_e))
    a.set_injection_rate_positrons(in_bin(a, p_bin, 1.0))
    return a


def test_cold_store_partners_keep_the_steady_state():
    """e+ at gamma = 1.65 that neither cool nor escape annihilate in flight
    with a store of 1e12 cold e- per cm^3, in about 150 s. The solver takes
    these annihilations in its step, so the steady state holds the same e+
    (to 1e-9) at steps of 10, 100 and 1e3 s. (The step took them after the
    solver as a factor e^-b per bin, with b = dt / 150 s. So the e+ came out
    b / (e^b - 1) times the steady state: 0.97 at 10 s, 0.70 at 100 s and
    0.0086 at 1e3 s.)"""
    n = []
    for dt in (10.0, 100.0, 1e3):
        a = cold_store_box(dt, 1e9, 5, 1e7)
        n.append(number(evolve(a, round(2e4 / dt)).get_positrons()))
    assert n[1:] == pytest.approx([n[0]] * 2, rel=1e-9)


def test_gas_compton_makes_no_cold_electrons():
    """Photons at 0.8 m_e c^2 (below the pair threshold) scatter for 25 steps
    of 1e3 s on a gas of 1e8 electrons per cm^3, with Coulomb losses and gas
    annihilation. No process makes an e-, so no cold e- appear. The recoils on
    the grid hold 0.062 times the gas (to 1 %). (The recoils that cooled below
    the grid joined the cold e- on top of the gas. They were 0.70 times the gas
    after 2.5e4 s, and 3.0 times after 1e5 s.)"""
    a = new(
        off=COLD_BOX,
        dt=1e3,
        init=False,
        gas_compton=True,
        gas_annihilation=True,
        coulomb_losses=True,
    )
    a.set_pp_target_proton_density(1e8)
    a.set_target_electron_density(1e8)
    quiet(a.init_kernels)
    Eg = a.get_egrid_photons()
    photons = line(5e9 / DLNE, 0.8 * MEC2_EV)(Eg)
    for _ in range(25):
        a.set_current_densities_photons(photons)
        a.evolve_step()
    assert a.get_cold_electron_density() == 0.0
    assert number(a.get_electrons()) / 1e8 == pytest.approx(0.0624, rel=0.01)


def slow_compton_steady(dt, t_esc):
    a = new(
        off=tuple(p for p in COLD_BOX if p != "escape"),
        dt=dt,
        electron_compton=True,
        slow_electron_compton=True,
    )
    a.set_escape_timescale(t_esc)
    El = a.get_egrid_lep() / MEC2_EV
    Eg = a.get_egrid_photons() / MEC2_EV
    a.set_injection_rate_electrons(line(1e-4 / DLNE, 9.0)(El))
    a.set_injection_rate_photons(line(1e8 / DLNE, 1.0)(Eg))
    return number(evolve(a, round(30 * t_esc / dt)).get_electrons())


def test_slow_compton_steady_state_does_not_depend_on_the_step():
    """The slow-Compton moves act inside the step of the e+-. So the steady
    state holds the same e- (to 1e-12) at steps of 10, 100 and 1e3 s with
    t_esc = 1e3 s. Up to 0.1 of a bin's e- move in a step of 10 or 100 s, and
    there the step guesses its moves. At 1e3 s, it solves for them. (The moves
    followed the solver's step. With t_esc = 1e4 s, the steady state held
    0.254 e- at steps of 1 s, 0.339 at 300 s and 0.778 at 3e3 s.)"""
    n = [slow_compton_steady(dt, 1e3) for dt in (10.0, 100.0, 1e3)]
    np.testing.assert_allclose(n, n[0], rtol=1e-12, atol=0.0)


def kick_box(dt):
    """The tests need a store of 1 cold e- per cm^3 under an empty grid. So
    Coulomb losses in a gas of 1e11 electrons per cm^3 first cool the e- of
    gamma = 1.5 into the store. Then the gas leaves."""
    a = new(
        off=COLD_BOX,
        dt=3e3,
        electron_compton=True,
        slow_electron_compton=True,
        gas_annihilation=True,
        coulomb_losses=True,
    )
    a.set_target_electron_density(1e11)
    El, Eg = a.get_egrid_lep() / MEC2_EV, a.get_egrid_photons() / MEC2_EV
    a.set_current_densities_electrons(line(1.0 / DLNE, 1.5)(El))
    evolve(a, 3)
    assert a.get_cold_electron_density() == pytest.approx(1.0, rel=1e-12)
    a.set_process_coulomb_losses(False)
    a.set_target_electron_density(0.0)
    a.set_current_densities_electrons(np.zeros(El.size))
    a.set_current_densities_photons(line(3e11 / DLNE, 4.0)(Eg))
    a.set_solver_time_step(dt)
    return a


def test_kicked_cold_electrons_keep_their_number():
    """The photons kick the cold e- onto the grid at 1.2e-3 per s, and slow
    e+- Compton moves them from bin to bin. In 4 steps of 30 s, the e- on the
    grid and the cold ones keep their number (to 1e-14). In such a step, 3 % of
    a bin moves, so the step guesses its moves."""
    dt = 30.0
    a = kick_box(dt)
    for step in range(4):
        a.evolve_step()
        total = number(a.get_electrons()) + a.get_cold_electron_density()
        assert total == pytest.approx(1.0, rel=1e-14), step


def test_kicked_cold_electrons_take_the_energy_of_the_photons():
    """In one step from a full store (r dt = 1.2e-4), the photons outside the
    line bin lose the energy that the e- on the grid gain (to 0.2 %). They
    give the loss, because the line bin changes by a few units of rounding
    only."""
    dt = 0.1
    tol = 2e-3
    a = kick_box(dt)
    El, Eg = a.get_egrid_lep(), a.get_egrid_photons()
    k = np.flatnonzero(a.get_photons())[0]
    a.evolve_step()
    out = a.get_photons() * (np.arange(Eg.size) != k)
    lost = number(out) * Eg[k] - energy(out, Eg)
    gained = energy(a.get_electrons(), El - MEC2_EV)
    assert lost / gained == pytest.approx(1.0, abs=tol)


def test_compton_loss_time_of_slow_electrons():
    """The e- are at gamma = 9.97 (lepton bin 23), in photons at 1.03 MeV,
    with slow e+- Compton. get_t_pair_compton gives the loss time of an exact
    quadrature of the Klein-Nishina kernel, 1.358e8 s (to 1 %). (It counted
    only the moves to the next bins, which carry 0.4 % of the loss. This gave
    3.6e10 s, 267 times too long.)"""
    a = new(
        off=tuple(p for p in COLD_BOX if p != "slow_electron_compton"),
        dt=100.0,
        electron_compton=True,
        slow_electron_compton=True,
    )
    a.set_mag_field(0.0)
    e = np.full(a.get_grid_size_lep(), 1e3)
    e[:2] = 0.0
    a.set_current_densities_electrons(e)
    Eg = a.get_egrid_photons()
    photons = np.where(
        np.arange(Eg.size) == np.argmin(abs(np.log(Eg / 1e6))), 1e8, 0.0
    )
    a.set_current_densities_photons(photons)
    a.evolve_step()
    assert a.get_t_pair_compton()[23] == pytest.approx(1.358e8, rel=0.01)


def test_photon_compton_loss_time_with_slow_electrons():
    """e- at gamma = 3 scatter photons at 1 eV for one step of 1 s.
    get_t_photon_compton gives the rate at which the step removes these
    photons (to 1e-8). (The getter gave no rate, 2.7e177 s.)"""
    a = new(
        off=tuple(p for p in COLD_BOX if p != "slow_electron_compton"),
        dt=1.0,
        electron_compton=True,
        slow_electron_compton=True,
    )
    a.set_mag_field(0.0)
    El, Eg = a.get_egrid_lep() / MEC2_EV, a.get_egrid_photons()
    a.set_current_densities_electrons(line(1e8 / DLNE, 3.0)(El))
    photons = line(1e10 / DLNE, 1.0)(Eg)
    k = np.flatnonzero(photons)[0]
    a.set_current_densities_photons(photons)
    a.evolve_step()
    left = a.get_photons()[k] / photons[k]
    assert a.get_t_photon_compton()[k] == pytest.approx(
        -1 / np.log(left), rel=1e-8
    )
