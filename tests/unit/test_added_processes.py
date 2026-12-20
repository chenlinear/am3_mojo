"""This file checks the added processes (README "The added processes",
tools/am3_mojo_api.json) without the C++ code. The pages of
tests/literature_checks/ derive the kernels and tables that the tests compare
with the code. tests/literature_checks/README.md names the tables that these
tests do not compare with the code. The tests read the decay modes of the
code as text (support/code_decays.py). They compare these modes with the pages
and with PDG 2026 as charm/pdg_charm.py transcribes it. They compare the
masses and mean lives of utils/constants.mojo with the pages and with the PDG
values that its comments cite. No page holds the photon spectra of Kafexhiu
et al. (2014), so one test compares AM3's pp photons of the four hadronic
models with them.
"""

import functools
import re

import mpmath as mp
import numpy as np
import pytest
import sympy as sp

from support import harness
from support.code_decays import (
    code_charm_modes,
    code_kaon_decays,
    code_number,
    code_short_lived,
    code_tau_modes,
)
from support.compare import SUM_RTOL
from support.measured import charm_pp
from support.measured import gamma_gamma_hadrons as measured_hadrons
from support.measured import strange_20gev
from support.output import quiet
from support.paths import load_derivation
from support.scenarios import dump_state
from support.setups import (
    ADDED_LEPTONIC,
    CLOSED_BOX,
    DECAY_ALONE,
    GAS_PHOTONS,
    GRID_TO_1E21_EV,
    LEPTONS_ALONE,
    PAIR_COMPONENTS,
    PARTS,
    PHOTON_COMPONENTS,
    energy,
    evolve,
    flat,
    hadronic_source,
    line,
    new,
    number,
    power_law,
    pp_source,
    triplet_box,
)
from support.units import DLNE, MASS_EV, MASS_GEV, MEC2_EV, TAU_S


# ------------------------------------ Compton scattering by slow e+-
# tests/literature_checks/slow_compton/README.md derives the kernel of Sarkar,
# Chluba & Lee (2019) and its shares on the grid.
COMPTON_ALONE = CLOSED_BOX + ADDED_LEPTONIC + GAS_PHOTONS


def compton_box(g0, w0, n_e=1e8, n_g=1e12, dt=1.0, **switches):
    a = new(off=COMPTON_ALONE, dt=dt, **({"electron_compton": True} | switches))
    El = a.get_egrid_lep() / MEC2_EV
    Eg = a.get_egrid_photons() / MEC2_EV
    a.set_current_densities_electrons(line(n_e / DLNE, g0)(El))
    a.set_current_densities_photons(line(n_g / DLNE, w0)(Eg))
    return a, El, Eg


@pytest.mark.parametrize(
    "g0, am3",
    [(1.22, 0.6433), (5.0, 0.9686)],
)
def test_slow_compton_keeps_the_photon_number(g0, am3):
    """For each photon that the e+- below gamma = 10 scatter out of its bin,
    the exact kernel makes one photon (to 1e-8). With the switch off, AM3's
    kernel makes fewer, because it holds for gamma >> 1: 0.64 at gamma = 1.22
    and 0.97 at gamma = 5."""
    for slow, share, rtol in ((True, 1.0, 1e-8), (False, am3, 1e-4)):
        a, _, _ = compton_box(g0, 1e-6, slow_electron_compton=slow)
        n0 = a.get_photons()
        a.evolve_step()
        made = number(a.get_photons_except_injected())
        net = number(a.get_photons()) - number(n0)
        assert made / (made - net) == pytest.approx(share, rel=rtol), slow


def test_slow_compton_energy_balance():
    """The photons gain the energy that the e+- lose. The photons of a step
    come from the e+- after it, as AM3's do, so the balance holds to first
    order in the time step. Here the photons gain a fifth of their energy in
    1e4 s, and 9.1e-6 of it less per second of a step than the e+- lose."""
    dt = 1e2
    steps = 100
    a, El, Eg = compton_box(3.0, 1e-4, dt=dt, slow_electron_compton=True)
    e0, g0 = a.get_electrons(), a.get_photons()
    evolve(a, steps)
    lost = -energy(a.get_electrons() - e0, El - 1.0)
    gained = energy(a.get_photons() - g0, Eg)
    assert gained == pytest.approx(0.216 * energy(g0, Eg), rel=0.02)
    assert (gained - lost) / gained == pytest.approx(-9.13e-6 * dt, rel=0.01)


def test_cold_e_scatter_at_rest():
    """With gas annihilation on, the e- that the slow kernel cools below the
    grid join the cold e-. These scatter photons as electrons at rest, and
    hard photons kick some of them back onto the grid, into the e+- of the
    target gas. The e- on the grid and the cold ones keep their number (to
    1e-14), because the moves of the slow kernel act inside the step of the
    solver. The photons keep theirs (to 1e-7). Without the slow kernel, no
    cold e- scatter, and AM3's kernel loses 1 % of the photons. Before the
    moves acted inside the step, their source came from the densities of the
    step start. It made 2.1e-3 of the e- too many in the 40 steps."""
    for slow in (True, False):
        a, El, Eg = compton_box(
            1.22,
            1e-4,
            n_g=1e13,
            dt=1e3,
            slow_electron_compton=slow,
            gas_annihilation=True,
        )
        hard = line(1e9 / DLNE, 2.0)(Eg)
        a.set_current_densities_photons(a.get_photons() + hard)
        n0, g0 = number(a.get_electrons()), number(a.get_photons())
        evolve(a, 40)
        cold = a.get_cold_electron_density()
        assert cold > 0.5 * n0
        made = (number(a.get_electrons()) + cold) / n0 - 1.0
        kicked = number(a.get_pairs_target_gas())
        photons = number(a.get_photons()) / g0 - 1.0
        assert abs(made) < 1e-14
        if slow:
            assert kicked == pytest.approx(1.07e7, rel=0.01)
            assert abs(photons) < 1e-7
        else:
            assert kicked == 0.0
            assert photons == pytest.approx(-9.6e-3, rel=0.01)


# ------------------------------------ e+e- annihilation
def pair_box(ele, pos, steps=1, **switches):
    a = new(off=CLOSED_BOX + ("triplet_pair_production",), dt=1.0, **switches)
    E = a.get_egrid_lep()
    a.set_current_densities_electrons(ele(E))
    a.set_current_densities_positrons(pos(E))
    n0 = (a.get_electrons(), a.get_positrons())
    return evolve(a, steps), n0


def slow(n):
    """Lepton bin 2 (gamma = e^0.2 = 1.221) is the lowest bin that AM3's solver
    evolves. The solver zeroes bins 0 and 1 every step."""
    return lambda E: np.where(np.arange(len(E)) == 2, n, 0.0)


def test_conservation():
    """Each annihilation turns one electron and one positron into two photons
    with their energy. The time stepping of the solver limits the agreement
    to 4e-4."""
    ele = power_law(1e11, 1e6, 1e9)
    pos = power_law(1e11, 1e6, 1e12)
    a, (e0, p0) = pair_box(ele, pos, steps=3)
    El, Eg = a.get_egrid_lep(), a.get_egrid_photons()
    de = number(e0) - number(a.get_electrons())
    dp = number(p0) - number(a.get_positrons())
    g = a.get_photons_pair_annihilation()
    assert de > 0
    assert dp == pytest.approx(de, rel=1e-3)
    assert number(g) == pytest.approx(de + dp, rel=1e-3)
    lost = (
        energy(e0, El)
        - energy(a.get_electrons(), El)
        + energy(p0, El)
        - energy(a.get_positrons(), El)
    )
    assert energy(g, Eg) == pytest.approx(lost, rel=1e-3)
    np.testing.assert_array_equal(g, a.get_photons())


def svensson_spectrum(k, gp, gm):
    """This function follows eq. 55 of Svensson (1982):
    v dsigma/dk / (sigma_T c) for both photons. H follows his eqs. 56-58, and
    the limits follow his eqs. 17 and 32."""

    def H(sign, gcm, gs2):
        g = gm if sign > 0 else gp
        c = (g - k) ** 2 - 1  # eqs. 52-54
        d = g * (gp + gm) + sign * k * (gp - gm)
        gs = mp.sqrt(gs2)
        if c == 0:  # eq. 58
            return (mp.mpf(2) / 3 * gcm**3 + 2 * gcm + 1 / gcm) / gs + (
                mp.mpf(2) / 3 * gcm**3 - d * gcm
            ) / (2 * gs**3)
        u = mp.sqrt(c * gcm**2 + gs2)
        if c > 0:  # eq. 57
            i = mp.log(gcm * mp.sqrt(c) + u) / mp.sqrt(c)
        else:
            i = mp.asin(gcm / gs * mp.sqrt(-c)) / mp.sqrt(-c)
        return (  # eq. 56
            (2 + (1 - gs2) / c) * i
            + (1 / gcm - gcm / c + gcm / (2 * gs2) * (2 * c - d)) / u
            + gcm / c * u
        )

    bp, bm = mp.sqrt(gp * gp - 1), mp.sqrt(gm * gm - 1)
    gr_max = gp * gm + bp * bm
    gr_min = (gp * gp + gm * gm - 1) / gr_max
    lo, hi = mp.sqrt((1 + gr_min) / 2), mp.sqrt((1 + gr_max) / 2)
    gs2 = k * (gp + gm - k)  # eq. 31
    if gs2 <= 0 or min(hi, mp.sqrt(gs2)) <= lo:  # (eq. 32)
        return mp.mpf(0)
    top = min(hi, mp.sqrt(gs2))

    def brace(gcm):
        return (
            mp.sqrt((gp + gm) ** 2 - 4 * gcm**2)
            + H(1, gcm, gs2)
            + H(-1, gcm, gs2)
        )

    return mp.mpf(3) / 8 / (bp * gp * bm * gm) * (brace(top) - brace(lo))


@pytest.mark.parametrize(
    "pts, rtol",
    [
        # Where c_+- of Svensson's eq. 56 vanishes (k = gamma_-+ +- 1), its
        # terms in 1/c_+- cancel. As printed, eqs. 56-57 were up to 2.5e-6 off
        # at |c| = 1e-6, and eq. 58 up to 0.3 |c|.
        pytest.param(
            [
                (k0 + s * d, gp, gm)
                for gp, gm in (
                    (3.0, 50.0),
                    (2.0, 7.0),
                    (1.5, 1200.0),
                    (40.0, 1e4),
                    (1.1, 1.3),
                )
                for k0 in (gm - 1, gm + 1, gp - 1, gp + 1)
                for s in (1, -1)
                for d in (1e-15, 1e-12, 1e-9, 1e-6, 1e-4, 1e-2, 3e-2)
                if k0 + s * d > 0
            ],
            2e-15,
            id="test_annihilation_spectrum_where_its_terms_cancel",
        ),
        # These pairs have gamma_- = 5e14 (the grid top), and the points include
        # the peak of the hard photon. The square roots of eq. 55, subtracted as
        # they are, were up to 6e-2 off. The value of gamma_*^2 from the rounded
        # gamma_+ + gamma_- was up to 80 % off.
        pytest.param(
            [
                (float(k), gp, gm)
                for gm in (5e14,)
                for gp in (1.1, 2.0)
                for k in (
                    *np.geomspace(0.3, 1.1 * gm, 60),
                    *(gm + np.linspace(-4, 4, 33)),
                )
            ],
            1e-12,
            id="test_annihilation_spectrum_at_the_grid_top",
        ),
    ],
)
def test_annihilation_spectrum_against_svensson(tmp_path, pts, rtol):
    """The spectrum of the code must agree to rtol with eqs. 55-58 of Svensson
    (1982) at 40 digits (svensson_spectrum)."""
    with mp.workdps(40):
        want = np.array(
            [float(svensson_spectrum(*map(mp.mpf, p))) for p in pts]
        )
    got = harness.run(
        "annihilation_mojo", tmp_path, *[v for p in pts for v in p]
    )
    assert (want > 0).sum() > 150
    np.testing.assert_allclose(got, want, rtol=rtol, atol=0.0)


# ------------------------------------ triplet pair production
# The threshold and high-energy expansions of the cross section come from
# tests/literature_checks/triplet/README.md.
sigma_threshold, _, sigma_asym, _, (_, K_ASYM) = load_derivation(
    "triplet"
).numeric_expansions()


@pytest.fixture(scope="module")
def triplet(tmp_path_factory):
    return harness.Triplet(tmp_path_factory.mktemp("harness"))


def test_triplet_cross_section_tables(triplet):
    """The tabulated QED cross section (tools/triplet) must agree with the
    exact threshold and high-energy expansions of Lee et al. (2021) where
    these are valid."""
    k, s = triplet.k, triplet.sig
    hi = k >= K_ASYM
    np.testing.assert_allclose(s[hi], sigma_asym(k[hi]), rtol=5e-4)
    lo = k <= 4.2
    np.testing.assert_allclose(s[lo], sigma_threshold(k[lo]), rtol=3e-3)


def test_triplet_kernels(triplet):
    """Each interaction deposits one positron and one electron of lower
    energy. The lepton loses the energy of the pair. The products come from sums
    in Float32, so both hold to SUM_RTOL. No weight is negative. Above the last
    table node (2P = 1e10), the mean energies of the products continue into the
    extrapolation without a jump.

    On photons above 0.25 m_e c^2, some products fall below the lepton grid into
    its lowest bin, and gain energy. The energy test leaves these photons
    out."""
    rows = triplet.rows()
    P, R, L, (pos, low) = rows["P"], rows["R"], rows["L"], rows["W"]
    x = [np.exp(-np.arange(len(w)) * rows["dl"]) for w in pos]
    # With equal_nan=False and np.min, a NaN row fails.
    np.testing.assert_allclose(
        [w.sum() for w in pos], R, rtol=SUM_RTOL, equal_nan=False
    )
    np.testing.assert_allclose(
        [w.sum() for w in low], R, rtol=SUM_RTOL, equal_nan=False
    )
    # The lowest bin has gamma = 1.
    soft = P * [xo[-1] for xo in x] < 0.25
    assert soft.sum() > 300
    np.testing.assert_allclose(
        np.array([(a + b) @ xo for a, b, xo in zip(pos, low, x)])[soft],
        L[soft],
        rtol=SUM_RTOL,
        equal_nan=False,
    )
    assert np.min(np.concatenate(pos + low)) >= 0.0
    # The ratio P <x> / ln^2(4P) varies slowly with P (0.35 ... 0.38 above the
    # last table node).
    mean = np.array(
        [(a + b) @ xo / R[q] for q, (a, b, xo) in enumerate(zip(pos, low, x))]
    )
    f = mean * P / np.log(4 * P) ** 2
    j = np.flatnonzero(2 * P > triplet.k[-1])[0]
    assert np.max(np.abs(np.diff(np.log(f[j - 10 : j + 10])))) < 2e-3


def test_triplet_products():
    """The process makes as many electrons as positrons, and the pair
    component holds both. The electrons lose the energy of the pair as a
    continuous loss, so all e+- together keep their energy, to 1e-5 of the
    energy of the pairs. (With AM3's rate of the Chang & Cooper steps, the
    electrons lose 0.952 of that energy.) The electrons of the test have
    gamma = 3e7. The positrons and the pair component come from different sums,
    so they agree to SUM_RTOL."""
    a, (e0, _) = triplet_box(line(1e8, 3e7 * MEC2_EV), dt=1e-3)
    El = a.get_egrid_lep()
    npos = number(a.get_positrons())
    assert npos > 0
    assert number(a.get_electrons()) - number(e0) == pytest.approx(
        npos, rel=SUM_RTOL
    )
    assert number(a.get_pairs_triplet()) == pytest.approx(
        2 * npos, rel=SUM_RTOL
    )
    pairs = energy(a.get_pairs_triplet(), El)
    lep = energy(a.get_electrons(), El) + energy(a.get_positrons(), El)
    assert lep - energy(e0, El) == pytest.approx(0.0, abs=1e-5 * pairs)


# ------------------------------------ pairs from photons in the magnetic field
# tests/literature_checks/magnetic_pairs/README.md derives the rate and the
# spectrum. Its module gives them, with the limits of Elkina et al. (2011).
mag = load_derivation("magnetic_pairs")
MAG_B_CR = float(mag.CONST["B_CRIT"])
MAG_RATE = float(mag.RATE)
MAG_ALONE = CLOSED_BOX + tuple(
    name for name in ADDED_LEPTONIC if name != "magnetic_pair_production"
)


def magnetic_box(photons, bfield, dt, **switches):
    """The quantum regime of the synchrotron emission is on, because the
    process needs it. The emission itself is off."""
    a = new(off=MAG_ALONE, dt=dt, **{"quantum_syn": True, **switches})
    a.set_mag_field(bfield)
    a.set_current_densities_photons(photons(a.get_egrid_photons()))
    return a


def test_magnetic_pair_rate_against_its_limits():
    """For isotropic photons, the rate goes to the two limits of Elkina et al.
    (2011, eqs. 6a and 6b), averaged over the directions. Its distance from
    them falls as a first correction does: in proportion to chi at small chi,
    and to chi^(-2/3) at large chi."""
    b = 1e10 / MAG_B_CR
    a = magnetic_box(power_law(1.0, 1e7, 1e20), 1e10, 1e-20)
    a.evolve_step()
    chi = a.get_egrid_photons() / MEC2_EV * b
    rate = 1 / a.get_t_photon_magnetic_pair() / (MAG_RATE * b)
    u, w = mag.nodes(0.0, 20.0, 400)
    sin = 1 / np.cosh(u)
    # The rate at the angle theta is sin(theta) times the function of
    # chi sin(theta) that rate_limits gives.
    mean = lambda f: np.sum(w * sin**2 * sin * f)
    low = (chi > 0.03) & (chi < 0.05)
    high = (chi > 1e4) & (chi < 1e8)
    d_low, d_high = (
        np.array(
            [
                r / mean(mag.rate_limits(c * sin)[k]) - 1
                for c, r in zip(chi[sel], rate[sel])
            ]
        )
        for sel, k in ((low, 0), (high, 1))
    )
    assert d_low.size >= 5 and d_high.size > 80
    np.testing.assert_allclose(d_low / chi[low], -0.167, atol=0.002)
    np.testing.assert_allclose(d_high * chi[high] ** (2 / 3), -2.09, atol=0.01)


def test_magnetic_pair_spectrum():
    """The positrons of a line of photons have the page's spectrum, averaged
    over the directions. The two bins that share each positron smooth the
    spectrum, which the tolerances allow for."""
    chi = 3.0
    shares = (0.09, 0.7)
    rtol = 1e-2
    n0, dt = 1e10, 1e-17
    E = new(off=MAG_ALONE, init=False).get_egrid_photons()
    j = int(np.argmin(np.abs(np.log(E / 1e15))))
    b = chi * MEC2_EV / E[j]
    a = magnetic_box(line(n0, E[j]), b * MAG_B_CR, dt)
    a.evolve_step()
    s = a.get_egrid_lep() / E[j]
    sel = (s > shares[0]) & (s < shares[1])
    assert sel.sum() > 15
    # v = ln((1 - s)/s), so |dv| = d ln(s)/(1 - s)
    v = np.abs(np.log((1 - s[sel]) / s[sel]))
    rate = mag.spectrum_in_v(chi, v) / (1 - s[sel]) * MAG_RATE * b
    np.testing.assert_allclose(
        a.get_positrons()[sel], rate * n0 * DLNE * dt, rtol=rtol
    )


def test_magnetic_pairs_carry_the_photon_energy():
    """Each photon that is lost makes one electron and one positron, which
    together have its energy. They are the component get_pairs_annihilation.
    The photons leave at the rate of get_t_photon_magnetic_pair. The step
    takes about 1 of the shortest mean life."""
    dt = 1e-5
    a = magnetic_box(power_law(1.0, 1e16, 1e20), 10.0, dt)
    E, El = a.get_egrid_photons(), a.get_egrid_lep()
    start = a.get_photons()
    a.evolve_step()
    lives = dt / a.get_t_photon_magnetic_pair()
    lost = -start * np.expm1(-lives)
    el, po = a.get_electrons(), a.get_positrons()
    assert number(lost) > 0 and 0.5 < lives.max() / (1e5 * dt) < 2
    np.testing.assert_array_equal(el, po)
    assert number(po) == pytest.approx(number(lost), rel=1e-12, abs=0.0)
    assert energy(el + po, El) == pytest.approx(energy(lost, E), rel=1e-12)
    np.testing.assert_allclose(a.get_pairs_annihilation(), el + po, rtol=1e-14)
    np.testing.assert_allclose(
        a.get_photons(), start * np.exp(-lives), rtol=1e-11, atol=1e-100
    )


@pytest.mark.parametrize("steps", [0.3, 1e3])
def test_magnetic_pair_cascade_keeps_the_energy(steps):
    """Photons of 1 PeV come at an even rate into a closed box. Their pairs
    radiate photons that make pairs again. After the first steps fill the
    cascade, its photons and e+- gain the injected energy to 2 %. This holds in
    steps of 0.3 and 1000 synchrotron times t_syn of e+- of 1 PeV.

    (With AM3's quantum suppression of the synchrotron loss, they gained 1.3 to
    2.7 times the injected energy in the long steps. With AM3's rate of the
    Chang & Cooper steps, they gained 1.05 to 1.16 times that energy in the
    short ones.)"""
    chi = 30.0
    t_syn = 1.4e-10
    dt = steps * t_syn
    a = new(
        off=MAG_ALONE,
        electron_syn=True,
        quantum_syn=True,
        quantum_syn_cooling=True,
        dt=dt,
    )
    a.set_mag_field(chi * MAG_B_CR * MEC2_EV / 1e15)
    E, El = a.get_egrid_photons(), a.get_egrid_lep()
    q = line(1.0, 1e15)(E)
    a.set_injection_rate_photons(q)

    def held():
        e = a.get_electrons() + a.get_positrons()
        return energy(a.get_photons(), E) + energy(e, El)

    evolve(a, 20)
    start = held()
    evolve(a, 50)
    gained = (held() - start) / (50 * dt * energy(q, E))
    assert 0.98 < gained < 1.02


def test_magnetic_pairs_after_a_clear():
    """The pairs of a step take the source of the photons in the last step.
    After clear_particle_densities, no step is the last. So the run is that of
    a fresh object."""
    photons = power_law(1.0, 1e16, 1e20)
    fresh = magnetic_box(photons, 10.0, 1e3)
    a = magnetic_box(photons, 10.0, 1e3)
    a.set_injection_rate_photons(photons(a.get_egrid_photons()))
    evolve(a, 2)
    a.clear_particle_densities()
    a.set_injection_rate_photons(np.zeros(a.get_egrid_photons().size))
    a.set_current_densities_photons(photons(a.get_egrid_photons()))
    for run in (fresh, a):
        evolve(run, 2)
    assert number(a.get_positrons()) > 0
    np.testing.assert_array_equal(a.get_positrons(), fresh.get_positrons())
    np.testing.assert_array_equal(a.get_photons(), fresh.get_photons())


# ------------------------------------ double pair production
# tests/literature_checks/double_pairs/README.md derives the rate and the
# spectrum. Its module gives the rate as a closed form [microbarn].
dpp = load_derivation("double_pairs")
DPP_ALONE = CLOSED_BOX + tuple(
    name for name in ADDED_LEPTONIC if name != "double_pair_production"
)
C_MICROBARN = float(
    load_derivation("mojo_constants").read(("C_LIGHT",))["C_LIGHT"] * 1e-30
)


def double_pair_box(photons, dt=1e-3, **switches):
    a = new(off=DPP_ALONE, dt=dt, **switches)
    a.set_current_densities_photons(photons(a.get_egrid_photons() / MEC2_EV))
    start = a.get_photons()
    a.evolve_step()
    return a, start, start * dt / a.get_t_photon_double_pair()


@pytest.mark.parametrize("soft", [1e-3, 10.0])
def test_double_pair_loss_time(soft):
    """On photons of one energy, the loss time is that of the page's cross
    section, averaged over the directions. Near the threshold, the rates are
    sums in Float32 (SUM_RTOL). Far from it, the code fits them to 1e-9
    (utils/diagonals.mojo, FAR_TOL). Below the threshold, where the product of
    the two energies is 4, no photon is lost. The rate goes to 6.45 microbarn
    times the density times c."""
    a, start, _ = double_pair_box(line(1e10, soft))
    e = a.get_egrid_photons() / MEC2_EV
    (j,) = np.flatnonzero(start)
    density = start[j] * DLNE
    rate = 1 / a.get_t_photon_double_pair()
    want = [float(dpp.mean_rate(x * e[j])) for x in e]
    np.testing.assert_allclose(
        rate, np.array(want) * C_MICROBARN * density, rtol=SUM_RTOL, atol=1e-100
    )
    assert e[rate > 1e-100].min() * e[j] == pytest.approx(4.0, rel=DLNE)
    assert rate[-1] == pytest.approx(
        6.45 * C_MICROBARN * density, rel=1e-8, abs=0.0
    )


def test_double_pairs_carry_the_photon_energy():
    """Each lost photon above 2 m_e c^2 makes one electron and one positron,
    which together have its energy. Here, hard photons collide with soft ones
    below 2 m_e c^2, which make no pair, and with each other. The e+- are the
    component get_pairs_annihilation. The code leaves out the e+- in the lepton
    bins 0 and 1, 1e-7 of all."""
    soft, hard = power_law(1e10, 1e-3, 1.0), power_law(1e3, 1e6, 1e9)
    a, start, lost = double_pair_box(lambda e: soft(e) + hard(e))
    E, El = a.get_egrid_photons(), a.get_egrid_lep()
    pays = E > 2 * MEC2_EV
    el, po = a.get_electrons(), a.get_positrons()
    assert number(lost[~pays]) > 0.99 * number(lost[pays]) > 0
    np.testing.assert_array_equal(el, po)
    assert number(po) == pytest.approx(number(lost[pays]), rel=2e-7, abs=0.0)
    assert energy(el + po, El) == pytest.approx(
        energy(lost[pays], E[pays]), rel=1e-12
    )
    np.testing.assert_allclose(a.get_pairs_annihilation(), el + po, rtol=1e-14)


def test_double_pair_spectrum():
    """The positrons of a line of hard photons have the page's distribution,
    phi(r)/2 in their share r of the energy of the photon, so r phi(r)/2 per
    ln(r). The tolerance is 6e-3, because the two bins that share each positron
    smooth the spectrum by up to 5.1e-3 below r = 0.7."""
    e1 = 1e10
    a, start, lost = double_pair_box(
        lambda e: line(1e10, 1e-3)(e) + line(1e4, e1)(e), dt=1.0
    )
    j = np.flatnonzero(start)[-1]
    r = a.get_egrid_lep() / a.get_egrid_photons()[j]
    sel = (r > 1e-6) & (r < 0.7)
    assert sel.sum() > 130
    phi = sp.lambdify(dpp.r, dpp.page_phi())
    np.testing.assert_allclose(
        a.get_positrons()[sel],
        lost[j] * DLNE * r[sel] * phi(r[sel]) / 2,
        rtol=6e-3,
    )


# ------------------------------------ photon-photon muon and pion pairs
# (mu+ mu-, pi+ pi- and pi0 pi0)
MU = MASS_GEV["MASS_MU"] / MASS_GEV["MASS_E"]
# The references below take the page's formulas
# (tests/literature_checks/gamma_gamma/README.md) from its derivation module,
# in forms that stay accurate where v rounds to 1.
gamma_gamma = load_derivation("gamma_gamma")


def _gg_page_forms():
    g = gamma_gamma
    pre, A = g.readme_A()
    total = g.readme_Aint()
    (lg,) = total.atoms(sp.log)
    assert sp.cancel(lg.args[0] - (1 + g.v) / (1 - g.v)) == 0
    L, q = sp.symbols("L q", positive=True)
    s2sigma = sp.lambdify((g.mu, g.xi, g.v, L), pre * total.subs(lg, L))
    a_eta = sp.expand(sp.simplify(A.subs(g.uu, sp.sqrt(1 - 1 / q)) / q))
    pre_f = sp.lambdify((g.mu, g.xi), pre)
    return s2sigma, pre_f, sp.lambdify((q, g.xi), a_eta)


GG_S2SIGMA, GG_PRE, GG_A_ETA = _gg_page_forms()
_SSC = load_derivation("mojo_constants").read(("N_SSC", "T_SSC", "RATE_SSC"))
N_SSC, T_SSC, RATE_SSC = (
    float(_SSC[k]) for k in ("N_SSC", "T_SSC", "RATE_SSC")
)


def _gg_channel(exe, d, channel):
    lines = harness.output(exe, channel, "kernel", text=True)
    ip, n, nh, m0 = map(int, lines[0].split())
    rows = np.array([l.split() for l in lines[1:]], dtype=float)
    t = np.zeros(2 * n - 1)
    t[rows[:, 0].astype(int)] = rows[:, 1]
    lengths = rows[:, 2].astype(int)
    tables = harness.output(exe, channel, "tables").reshape(-1, 3)[:, 2]
    H = dict(
        zip(range(m0, 2 * n - 1), np.split(tables, np.cumsum(lengths)[:-1]))
    )
    shift = harness.output(exe, channel, "shift").reshape(-1, 2)
    return dict(
        exe=exe,
        dir=d,
        channel=channel,
        ip=ip,
        n=n,
        nh=nh,
        m0=m0,
        t=t,
        H=H,
        cut=lengths.max(),
        ad=shift[:, 0].astype(int),
        wd=shift[:, 1],
    )


@pytest.fixture(scope="module")
def gg(tmp_path_factory):
    d = tmp_path_factory.mktemp("gg")
    return _gg_channel(harness.build("gamma_gamma_mojo", d), d, "mu")


@pytest.fixture(scope="module")
def ggpi(gg):
    return _gg_channel(gg["exe"], gg["dir"], "pi")


@pytest.fixture(scope="module")
def ggp0(gg):
    return _gg_channel(gg["exe"], gg["dir"], "pi0")


def bw_psi(U, mu=MU):
    """The Breit-Wheeler cross section is that of Landau & Lifshitz (the
    problem to Sec. 88). The integral runs in tau = sqrt(ln(s/(4 mu^2))),
    because the integrand is smooth at threshold in this variable."""
    from scipy.integrate import quad

    def f(tau):
        xi = np.exp(-tau * tau)
        v = np.sqrt(-np.expm1(-tau * tau))
        return 2 * tau * GG_S2SIGMA(mu, xi, v, 2 * np.log1p(v) + tau * tau)

    T = np.sqrt(np.log(U / (4 * mu**2)))
    return quad(f, 0, T, epsabs=0, epsrel=1e-13, limit=200)[0]


def bw_share(m, k, gg, mu=MU, dist=None, taus=()):
    """The distribution in u = v cos(theta) is eq. 88.13 of Landau & Lifshitz
    times v^2. The page gives it as s^2 dsigma/du = (3 mu^2/xi) A(u). The
    integral runs in u = tanh(eta), because A du (GG_A_ETA) is smooth in eta
    up to the ends of the support."""
    from scipy.integrate import quad

    if dist is None:

        def dist(q, tau):
            xi = np.exp(-tau * tau)
            return GG_PRE(mu, xi) * GG_A_ETA(q, xi)

    x = np.exp(-DLNE * np.array([k - 1, k, k + 1], dtype=float))
    x[0] = min(x[0], 1.0)

    def eta(y):
        return np.inf if y >= 1 else 0.5 * (np.log(y) - np.log1p(-y))

    def hat(e):
        """Where y is above x_k and above 1/2, the function takes x_{k-1} - y as
        (1 - y) - (1 - x_{k-1}), with 1 - y from e. The reason is that y
        rounds to 1 at high e."""
        y, yc = 1 / (1 + np.exp(-2 * e)), 1 / (1 + np.exp(2 * e))
        if y >= x[1]:
            if k == 0:
                return 1.0
            if y < 0.5:
                return (x[0] - y) / (x[0] - x[1])
            return (yc + np.expm1(-(k - 1) * DLNE)) / (x[0] - x[1])
        return (y - x[2]) / (x[1] - x[2])

    def inner(tau):
        v = np.sqrt(-np.expm1(-tau * tau))
        # The ends of the support are eta = +-atanh(v) = +-(log1p(v) + tau^2/2).
        # This form is finite also where v rounds to 1.
        top = np.log1p(v) + 0.5 * tau * tau
        lo, hi = max(-top, eta(x[2])), min(top, eta(x[0]))
        if lo >= hi:
            return 0.0
        g = lambda e: dist(np.cosh(e) ** 2, tau) * hat(e)
        e1 = eta(x[1])
        pts = [e1] if lo < e1 < hi else None
        val = quad(g, lo, hi, points=pts, epsabs=0, epsrel=1e-12, limit=200)[0]
        return 2 * tau * val

    E = np.exp((m - 2 * gg["ip"]) * DLNE)
    T = np.sqrt(np.log(E / mu**2))
    # The integrand has kinks where an end of the support crosses x_{k-1}, x_k
    # or x_{k+1}.
    kinks = [
        np.sqrt(-np.log(4 * y * (1 - y))) for y in x if 0 < 4 * y * (1 - y) < 1
    ]
    pts = [p for p in kinks + list(taus) if 0 < p < T] or None
    val = quad(inner, 0, T, points=pts, epsabs=0, epsrel=1e-12, limit=400)[0]
    return val / (8 * E * E)


# The model of gamma gamma -> pi+ pi- is the page's (Pion pairs), in the
# code's units.
GG_PI = gamma_gamma.pion_forms()
MU_PI = GG_PI["mu"]
# The integrals over tau break around the peak of the f2 (mass M, width Gamma).
GG_PI_TAUS = np.sqrt(
    np.log(
        GG_PI["M"]
        * (GG_PI["M"] + GG_PI["Gamma"] * np.tan(np.linspace(-1.4, 1.4, 15)))
        / (2 * MU_PI * GG_PI["m_e"]) ** 2
    )
)


def gg_pi_at(tau):
    xi = np.exp(-tau * tau)
    v = np.sqrt(-np.expm1(-tau * tau))
    s = 4 * MU_PI**2 * np.exp(tau * tau)
    return xi, v, s, s * GG_PI["m_e"] ** 2


def gg_pi_s2sigma(tau):
    xi, v, s, S = gg_pi_at(tau)
    L = 2 * np.log1p(v) + tau * tau
    born = GG_PI["F"](S) * GG_PI["pre"](MU_PI, xi) * GG_PI["Aint"](v, L)
    return born + s * s * GG_PI["sigma_f2"](S) / GG_PI["sigma_T"]


def gg_pi_dist(q, tau):
    xi, v, s, S = gg_pi_at(tau)
    born = GG_PI["F"](S) * GG_PI["pre"](MU_PI, xi) * GG_PI["A_eta"](q, xi)
    f2 = s * s * GG_PI["sigma_f2"](S) / GG_PI["sigma_T"]
    return born + f2 * GG_PI["f2_eta"](q, xi, v)


# The model of gamma gamma -> pi0 pi0 is the page's (Neutral pion pairs), in
# the code's units: the f2 alone, with the mass of the pi0.
GG_P0 = gamma_gamma.neutral_pion_forms()
MU_P0 = GG_P0["mu"]
GG_P0_TAUS = np.sqrt(
    np.log(
        GG_P0["M"]
        * (GG_P0["M"] + GG_P0["Gamma"] * np.tan(np.linspace(-1.4, 1.4, 15)))
        / (2 * MU_P0 * GG_P0["m_e"]) ** 2
    )
)


def gg_p0_s2sigma(tau):
    s = 4 * MU_P0**2 * np.exp(tau * tau)
    return s * s * GG_P0["sigma"](s * GG_P0["m_e"] ** 2) / GG_P0["sigma_T"]


def gg_p0_dist(q, tau):
    xi = np.exp(-tau * tau)
    v = np.sqrt(-np.expm1(-tau * tau))
    return gg_p0_s2sigma(tau) * GG_P0["f2_eta"](q, xi, v)


def test_gamma_gamma_kernel_against_breit_wheeler(gg):
    """The photon loss kernel is t[m] = Psi(U_m)/(8 E_m^2), with E_m = e_i e_j
    and U_m = 4 E_m. At every m above threshold, it equals the Breit-Wheeler
    cross section for the muon mass, integrated over s (bw_psi). Below the
    threshold E_m = mu^2, the kernel is zero."""
    t, m0, ip = gg["t"], gg["m0"], gg["ip"]
    assert not t[:m0].any()
    assert (
        np.exp((m0 - 2 * ip) * DLNE) > MU**2 > np.exp((m0 - 1 - 2 * ip) * DLNE)
    )
    m = np.arange(m0, len(t))
    E = np.exp((m - 2 * ip) * DLNE)
    ref = np.array([bw_psi(4 * e) for e in E]) / (8 * E * E)
    np.testing.assert_allclose(t[m0:], ref, rtol=2e-12)


def test_gamma_gamma_pion_kernel_against_the_model(ggpi):
    """The pion kernel t[m] = Psi(U_m)/(8 E_m^2) equals the integral over s of
    the page's model (gg_pi_s2sigma), at every m above threshold. Below the
    threshold E_m = mu^2, the kernel is zero."""
    from scipy.integrate import quad

    t, m0, ip = ggpi["t"], ggpi["m0"], ggpi["ip"]
    assert not t[:m0].any()
    assert (
        np.exp((m0 - 2 * ip) * DLNE)
        > MU_PI**2
        > np.exp((m0 - 1 - 2 * ip) * DLNE)
    )
    m = np.arange(m0, len(t))
    E = np.exp((m - 2 * ip) * DLNE)
    f = lambda tau: 2 * tau * gg_pi_s2sigma(tau)
    lo, psi = 0.0, []
    for hi in np.sqrt(np.log(E / MU_PI**2)):
        pts = [p for p in GG_PI_TAUS if lo < p < hi] or None
        psi.append(
            quad(f, lo, hi, points=pts, epsabs=0, epsrel=1e-13, limit=200)[0]
        )
        lo = hi
    np.testing.assert_allclose(t[m0:], np.cumsum(psi) / (8 * E * E), rtol=1e-12)


def test_gamma_gamma_neutral_pion_kernel_against_the_model(ggp0):
    """The kernel of gamma gamma -> pi0 pi0, t[m] = Psi(U_m)/(8 E_m^2), equals
    the integral over s of the page's sigma_00 (gg_p0_s2sigma), at every m
    above threshold. The threshold is that of the pi0, below that of the
    charged pions. Below it, the kernel is zero."""
    from scipy.integrate import quad

    t, m0, ip = ggp0["t"], ggp0["m0"], ggp0["ip"]
    assert not t[:m0].any()
    assert (
        np.exp((m0 - 2 * ip) * DLNE)
        > MU_P0**2
        > np.exp((m0 - 1 - 2 * ip) * DLNE)
    )
    assert MU_P0 < MU_PI
    m = np.arange(m0, len(t))
    E = np.exp((m - 2 * ip) * DLNE)
    f = lambda tau: 2 * tau * gg_p0_s2sigma(tau)
    lo, psi = 0.0, []
    for hi in np.sqrt(np.log(E / MU_P0**2)):
        pts = [p for p in GG_P0_TAUS if lo < p < hi] or None
        psi.append(
            quad(f, lo, hi, points=pts, epsabs=0, epsrel=1e-13, limit=200)[0]
        )
        lo = hi
    np.testing.assert_allclose(t[m0:], np.cumsum(psi) / (8 * E * E), rtol=1e-12)


@pytest.mark.parametrize(
    "dm, k",
    [(3, 3), (400, 1)],
)
def test_gamma_gamma_shares_against_landau_lifshitz(gg, dm, k):
    """The shares of the tables follow from Landau & Lifshitz's eq. 88.13
    (bw_share). One case is near the threshold (dm = m - m0 = 3), where
    the products lie between x = 0.23 and 0.77. The other is at high s
    (dm = 400, E_m = 2.4e17 mu^2), where they lie near the ends of the
    support."""
    m = gg["m0"] + dm
    h = gg["H"][m]
    ref = bw_share(m, k, gg)
    got = h[k] if k < len(h) else 0.0
    assert ref > 0
    np.testing.assert_allclose(got, ref, rtol=2e-13)


@pytest.mark.parametrize(
    "dm, k",
    [(30, 10), (400, 1)],
)
def test_gamma_gamma_pion_shares_against_the_model(ggpi, dm, k):
    """The shares of the pion tables follow from the page's model (gg_pi_dist).
    One case is at the peak of the f2 (dm = 30, W = 1.30 GeV). The other is at
    high s (dm = 400), where F(s) suppresses the pions. The code takes the
    shares from dm = 50 on from fitted functions."""
    m = ggpi["m0"] + dm
    h = ggpi["H"][m]
    ref = bw_share(m, k, ggpi, mu=MU_PI, dist=gg_pi_dist, taus=GG_PI_TAUS)
    got = h[k] if k < len(h) else 0.0
    assert ref > 0
    rtol = 1e-11 if dm >= 50 else 2e-13
    np.testing.assert_allclose(got, ref, rtol=rtol)


@pytest.mark.parametrize(
    "dm, k",
    [(31, 10), (400, 1)],
)
def test_gamma_gamma_neutral_pion_shares_against_the_model(ggp0, dm, k):
    """The shares of the tables of the pi0 follow from the page's
    distribution of one pi0 of a pair (gg_p0_dist). One case is at
    the peak of the f2 (dm = 31), the other at high s (dm = 400). The code takes
    the shares from dm = 51 on from fitted functions."""
    m = ggp0["m0"] + dm
    h = ggp0["H"][m]
    ref = bw_share(m, k, ggp0, mu=MU_P0, dist=gg_p0_dist, taus=GG_P0_TAUS)
    got = h[k] if k < len(h) else 0.0
    assert ref > 0
    rtol = 1e-11 if dm >= 51 else 2e-13
    np.testing.assert_allclose(got, ref, rtol=rtol)


def gg_photons(gg):
    e = np.exp((np.arange(gg["n"]) - gg["ip"]) * DLNE)
    return np.where(e < 1e3, 1e-8 * e**-0.7, 0.0) + np.where(
        (e > 1e3) & (e < 1e13), 1e-14 * e**-1.1, 0.0
    )


def gg_direct_sum(gg, ph):
    D, ip, nh, m0 = DLNE, gg["ip"], gg["nh"], gg["m0"]
    e = np.exp((np.arange(gg["n"]) - ip) * D)
    q = np.zeros(nh + 2)
    made = 0.0
    for i in np.flatnonzero(ph):
        for j in range(max(0, m0 - i), i + 1):
            if ph[j] == 0:
                continue
            d = i - j
            c = ph[i] * ph[j] * (0.5 if d == 0 else 1.0) * D
            h = gg["H"][i + j]
            k = np.arange(len(h))
            made += 2 * c * (h * np.exp(-k * D)).sum() * (e[i] + e[j]) * D
            p = (i - ip) + gg["ad"][d] - k
            for pp, wt in ((p, 1 - gg["wd"][d]), (p + 1, gg["wd"][d])):
                ok = (pp >= -1) & (pp <= nh)
                np.add.at(q, pp[ok] + 1, c * wt * h[ok])
    return q[1 : nh + 1] * RATE_SSC, made


@pytest.mark.parametrize("channel", ["mu", "pi", "pi0"])
def test_gamma_gamma_sources_and_energy(gg, ggpi, ggp0, channel, tmp_path):
    """For a field of soft and hard photons, the photon loss rate is the Hankel
    sum of the kernel, with its middle part in Float32 (SUM_RTOL). The source of
    each charge on the hadron grid is the direct sum over the photon pairs
    (gg_direct_sum). For the pi0, this is the source of one pi0 of each pair.
    The absorbed energy is the energy of the products, on the grid and below it.
    The sources do not depend on the number of threads."""
    import os

    c = {"mu": gg, "pi": ggpi, "pi0": ggp0}[channel]
    ph = gg_photons(c)
    path = tmp_path / "photons.txt"
    np.savetxt(path, ph)
    out = harness.output(c["exe"], channel, "source", path)
    n = c["n"]
    alpha, q = out[:n], out[n:]
    t = c["t"]
    ref = np.array([(t[i : i + n] * ph).sum() for i in range(n)]) * DLNE
    np.testing.assert_allclose(alpha, ref, rtol=SUM_RTOL, atol=0)
    q_ref, made = gg_direct_sum(c, ph)
    np.testing.assert_allclose(q, q_ref, rtol=1e-12, atol=0)
    e = np.exp((np.arange(n) - c["ip"]) * DLNE)
    absorbed = (alpha * ph * e).sum() * DLNE
    np.testing.assert_allclose(made, absorbed, rtol=SUM_RTOL)
    env = dict(os.environ, AM3_MOJO_THREADS="1")
    one = harness.stdout_of([c["exe"], channel, "source", str(path)], env=env)
    assert np.array_equal(np.array(one.split(), dtype=float), out)


def test_gamma_gamma_step(gg, tmp_path):
    """In one step without muon decay, cooling and escape, each muon species
    gets q dt / 2 (unpolarized), with q the harness's source of each charge.
    (The solver evolves the hadron bins 2 to nbins - 2. It zeroes the others
    every step.) The totals hold them, as does the component, and nothing
    else makes muons. The photon loss timescale is T_SSC/alpha. If the
    process is off, there are neither muons nor photon loss."""
    ph = gg_photons(gg)
    path = tmp_path / "photons.txt"
    np.savetxt(path, ph)
    out = harness.output(gg["exe"], "mu", "source", path)
    alpha, q = out[: gg["n"]], out[gg["n"] :]
    dt = 1e-3

    def run(on):
        a = new(
            off=("muon_decay", "muon_syn", "muon_compton", "escape"),
            dt=dt,
            muon_pair_production=on,
            pion_pair_production=False,
            neutral_pion_pair_production=False,
            gamma_gamma_hadrons=False,
        )
        a.set_current_densities_photons(ph * N_SSC)
        a.evolve_step()
        return a

    a = run(True)
    species = (
        "mu_plus_left",
        "mu_plus_right",
        "mu_minus_left",
        "mu_minus_right",
    )
    ev = slice(2, -1)
    assert q[ev].max() > 0
    for s in species:
        mu = getattr(a, f"get_{s}")()
        np.testing.assert_allclose(mu[ev], 0.5 * q[ev] * dt, rtol=1e-12, atol=0)
        assert not mu[:2].any() and mu[-1] == 0
        np.testing.assert_array_equal(getattr(a, f"get_{s}_gamma_gamma")(), mu)
    np.testing.assert_allclose(
        a.get_muons_gamma_gamma(), a.get_muons(), rtol=1e-15, atol=0
    )
    on = alpha > 0
    np.testing.assert_allclose(
        a.get_t_photon_muon_pair()[on], T_SSC / alpha[on], rtol=1e-14
    )
    off = run(False)
    assert not off.get_muons().any()
    assert np.all(off.get_t_photon_muon_pair() > 1e100)


def test_gamma_gamma_pion_step(ggpi, tmp_path):
    """In one step without pion decay, cooling and escape, each pion charge gets
    q dt, with q the harness's source of each charge. This holds in the bins
    that the solver evolves (2 to nbins - 2). The totals hold them, as do the
    components, and nothing else makes pions or muons. The photon loss
    timescale is T_SSC/alpha. If the process is off, there are neither pions
    nor photon loss."""
    ph = gg_photons(ggpi)
    path = tmp_path / "photons.txt"
    np.savetxt(path, ph)
    out = harness.output(ggpi["exe"], "pi", "source", path)
    alpha, q = out[: ggpi["n"]], out[ggpi["n"] :]
    dt = 1e-3

    def run(on):
        a = new(
            off=("pion_decay", "pion_syn", "pion_compton", "escape"),
            dt=dt,
            muon_pair_production=False,
            pion_pair_production=on,
            neutral_pion_pair_production=False,
            gamma_gamma_hadrons=False,
        )
        a.set_current_densities_photons(ph * N_SSC)
        a.evolve_step()
        return a

    a = run(True)
    ev = slice(2, -1)
    assert q[ev].max() > 0
    for s in ("plus", "minus"):
        pi = getattr(a, f"get_pion_{s}")()
        np.testing.assert_allclose(pi[ev], q[ev] * dt, rtol=1e-12, atol=0)
        assert not pi[:2].any() and pi[-1] == 0
        np.testing.assert_array_equal(
            getattr(a, f"get_pion_{s}_gamma_gamma")(), pi
        )
    np.testing.assert_array_equal(
        a.get_pions_gamma_gamma(), a.get_pion_plus() + a.get_pion_minus()
    )
    assert not a.get_muons().any() and not a.get_muons_gamma_gamma().any()
    on = alpha > 0
    np.testing.assert_allclose(
        a.get_t_photon_pion_pair()[on], T_SSC / alpha[on], rtol=1e-14
    )
    assert np.all(a.get_t_photon_muon_pair() > 1e100)
    off = run(False)
    assert not off.get_pion_plus().any() and not off.get_pion_minus().any()
    assert not off.get_pions_gamma_gamma().any()
    assert np.all(off.get_t_photon_pion_pair() > 1e100)


def decay_photons(a):
    """The timescale is the photon density over the injection of the photons
    of the pi0 decays [1/cm^3/s]. It is zero in the bins without photons."""
    n, t = a.get_photons(), a.get_t_photon_emission_from_pi0()
    return np.divide(n, t, out=np.zeros_like(n), where=t > 0)


def test_gamma_gamma_neutral_pion_step(ggp0, tmp_path):
    """A collision makes two pi0, so their source is twice the harness's
    source q of the channel. The pi0 decay at once. So a step with
    gamma gamma -> pi0 pi0 gives the photons and the e+- of a step without it
    that injects the pi0 at the rate 2 q. The two steps have the same
    injection of the photons of the pi0 decays and the same e+- of the Dalitz
    decays, to rounding. Per pi0, there are 2 - B photons, with B the
    branching fraction of the Dalitz decay. The photons are the component
    get_photons_pi0_decay_gamma_gamma, the only part of get_photons_pi0_decay
    here. The e+- are in the component of the photon-photon origin,
    get_pairs_annihilation. So the components still add up to the totals
    (setups.PHOTON_COMPONENTS, setups.PAIR_COMPONENTS). No pions or muons
    appear. The photon loss timescale is T_SSC/alpha. If the process is off,
    there are neither products nor photon loss."""
    ph = gg_photons(ggp0)
    path = tmp_path / "photons.txt"
    np.savetxt(path, ph)
    out = harness.output(ggp0["exe"], "pi0", "source", path)
    alpha, q = out[: ggp0["n"]], out[ggp0["n"] :]
    dt = 1e-3

    def run(on, inject=None):
        a = new(
            off=PI0_ALONE,
            dt=dt,
            muon_pair_production=False,
            pion_pair_production=False,
            neutral_pion_pair_production=on,
            gamma_gamma_hadrons=False,
        )
        a.set_current_densities_photons(ph * N_SSC)
        if inject is not None:
            a.set_injection_rate_pi0(inject)
        a.evolve_step()
        return a

    a, b, off = run(True), run(False, 2 * q), run(False)
    assert q.max() > 0
    made = decay_photons(a)
    np.testing.assert_allclose(made, decay_photons(b), rtol=1e-13, atol=0)
    np.testing.assert_allclose(
        number(made) / number(2 * q), 2 - DALITZ_B, rtol=SUM_RTOL
    )
    # The photons are dense, so the process absorbs some of its own photons
    # within the step. Where this loss is slow (dt/t < 1e-8), the component
    # after one step from none is the injection times dt. Elsewhere it is
    # less.
    part = a.get_photons_pi0_decay_gamma_gamma()
    filled = made > 1e-12 * made.max()
    slow = dt / a.get_t_photon_neutral_pion_pair() < 1e-8
    assert (filled & slow).sum() > 100 and (filled & ~slow).sum() > 100
    np.testing.assert_allclose(
        part[filled & slow], made[filled & slow] * dt, rtol=1e-7
    )
    fast = filled & ~slow
    assert np.all((0 < part[fast]) & (part[fast] < made[fast] * dt))
    np.testing.assert_array_equal(a.get_photons_pi0_decay(), part)
    for origin in ("photopion", "proton_proton"):
        assert not getattr(a, f"get_photons_pi0_decay_{origin}")().any()
    for x in (b, off):
        assert not x.get_photons_pi0_decay_gamma_gamma().any()
    for pairs in ("get_electrons", "get_positrons"):
        np.testing.assert_allclose(
            getattr(a, pairs)(), getattr(b, pairs)(), rtol=1e-14, atol=0
        )
    assert number(a.get_positrons()) > 0
    np.testing.assert_allclose(
        a.get_pairs_annihilation(), a.get_pairs(), rtol=1e-14, atol=0
    )
    assert not b.get_pairs_annihilation().any()
    for total, parts in (
        (a.get_pairs(), PAIR_COMPONENTS),
        (a.get_photons_except_injected(), PHOTON_COMPONENTS),
    ):
        sig = total > 1e-12 * total.max()
        np.testing.assert_allclose(
            sum(np.asarray(getattr(a, n)()) for n in parts)[sig],
            total[sig],
            rtol=1e-13,
        )
    for species in ("get_pion_plus", "get_pion_minus", "get_muons"):
        assert not getattr(a, species)().any()
    on = alpha > 0
    np.testing.assert_allclose(
        a.get_t_photon_neutral_pion_pair()[on], T_SSC / alpha[on], rtol=1e-14
    )
    for other in ("get_t_photon_muon_pair", "get_t_photon_pion_pair"):
        assert np.all(getattr(a, other)() > 1e100)
    assert decay_photons(off).max() < 1e-100 < made.max()
    assert not off.get_positrons().any()
    assert np.all(off.get_t_photon_neutral_pion_pair() > 1e100)


# ------------------------------------ hadrons from two photons
# The page (tests/literature_checks/gamma_gamma_hadrons/README.md) gives the
# cross section and the spectrum of the pions.
ggh = load_derivation("gamma_gamma_hadrons")


def test_hadron_cross_section(gg):
    """The cross section is that of the page. From 5 GeV on, it describes the
    measured ones that the PDG lists: chi^2 is below the number of points, and
    the mean of data/code is 1 within its error."""
    W, sigma, error = measured_hadrons.points()
    nb = ggh.C["SIGMA_T"] * 1e33
    code = harness.output(gg["exe"], "hadrons", "sigma", *W) * nb
    np.testing.assert_allclose(code, ggh.hadron_sigma(W), rtol=1e-12)
    high = W >= 5
    ratio, e = (sigma / code)[high], (error / code)[high]
    assert (((ratio - 1) / e) ** 2).sum() < high.sum()
    mean = np.average(ratio, weights=e**-2)
    assert abs(mean - 1) < (e**-2).sum() ** -0.5


def test_hadron_pion_spectrum(gg):
    """The pions of a photon have the spectrum of the page. A pion between two
    points of the grid goes to both, with shares that are linear in its energy.
    The three charges have all the energy of the photon."""
    W = 4.0
    D = harness.output(gg["exe"], "hadrons", "pions", W)
    z = np.exp(-DLNE * np.arange(len(D)))
    np.testing.assert_allclose(3 * (D * z).sum(), 1, rtol=1e-12)
    x, w = np.polynomial.legendre.leggauss(8)
    y, w = 0.5 * DLNE * (x + 1), 0.5 * DLNE * w
    up = np.expm1(y) / np.expm1(DLNE)
    points = z[1:, None] * np.exp(y)
    f = ggh.z_spectrum(W, points.ravel()).reshape(points.shape)
    page = np.append(0.0, f @ (w * (1 - up)))
    page[:-1] += f @ (w * up)
    np.testing.assert_allclose(D, page, atol=2e-3 * page.max(), rtol=0)
    np.testing.assert_allclose(D.sum(), ggh.pions_per_collision(W), rtol=1e-3)


def hadron_photons(gg):
    """The pions of the hard photons (1e7 to 1e9 GeV) are all above 1 GeV."""
    e = np.exp((np.arange(gg["n"]) - gg["ip"]) * DLNE)
    hard = (e > 2e10) & (e < 2e12)
    return np.where(e < 1, 1e-8 * e**-0.7, 0) + np.where(hard, 1e-14 / e, 0)


def hadron_source(gg, path, **env):
    import os

    np.savetxt(path, hadron_photons(gg))
    args = [gg["exe"], "hadrons", "source", str(path)]
    out = harness.stdout_of(args, env=dict(os.environ, **env))
    out = np.array(out.split(), dtype=float)
    return out[: gg["n"]], out[gg["n"] :]


def test_hadron_loss_and_energy(gg, tmp_path):
    """The loss rate of the photons is the integral of the page's cross section
    over s and over the soft photons. The three charges have the energy of the
    photons that are lost. The source does not depend on the number of
    threads."""
    ph = hadron_photons(gg)
    alpha, q = hadron_source(gg, tmp_path / "photons.txt")
    e = np.exp((np.arange(gg["n"]) - gg["ip"]) * DLNE)
    E = np.exp(np.arange(gg["nh"]) * DLNE)
    lost = (alpha * ph * e).sum() * ggh.C["MASS_E"]
    np.testing.assert_allclose(3 * (q * E).sum() / RATE_SSC, lost, rtol=1e-8)
    one = hadron_source(gg, tmp_path / "photons.txt", AM3_MOJO_THREADS="1")
    np.testing.assert_array_equal(one[1], q)

    u = ggh.C["MASS_E"] ** 2
    x, w = np.polynomial.legendre.leggauss(60)
    sigma_T = ggh.C["SIGMA_T"] * 1e33
    for i in np.flatnonzero(ph)[-20::6]:
        total = 0.0
        for j in np.flatnonzero(ph):
            lo, hi = np.log(1.5**2 / u), np.log(4 * e[i] * e[j])
            if hi > lo:
                s = np.exp(0.5 * (hi - lo) * x + 0.5 * (hi + lo))
                psi = s**2 * ggh.hadron_sigma(np.sqrt(s * u)) / sigma_T
                psi = 0.5 * (hi - lo) * (w * psi).sum()
                total += ph[j] * DLNE * psi / (8 * (e[i] * e[j]) ** 2)
        np.testing.assert_allclose(alpha[i], total, rtol=1e-8)


def test_hadron_step(gg, tmp_path):
    """In one step without the decay, the cooling and the escape of the pions,
    the pi+ and the pi- each get q dt, with q the harness's source of each
    charge. The pi0 decay at once. Their photons are those of a step without
    the process that injects the pi0 at the rate q. The pions are in
    the components of the photon-photon origin. The loss time of the photons is
    T_SSC/alpha. If the process is off, there are neither pions nor photon
    loss. Switched on after an init_kernels without it, it stays inactive."""
    ph = hadron_photons(gg)
    alpha, q = hadron_source(gg, tmp_path / "photons.txt")
    dt = 1e-3

    def run(on, off=(), inject=None):
        a = new(
            off=PI0_ALONE + off,
            dt=dt,
            muon_pair_production=False,
            pion_pair_production=False,
            neutral_pion_pair_production=False,
            gamma_gamma_hadrons=on,
        )
        a.set_current_densities_photons(ph * N_SSC)
        if inject is not None:
            a.set_injection_rate_pi0(inject)
        a.evolve_step()
        return a

    stable = run(True, ("pion_decay", "pion_syn", "pion_compton"))
    ev = slice(2, -1)
    assert q[ev].max() > 0
    for s in ("plus", "minus"):
        pi = getattr(stable, f"get_pion_{s}")()
        np.testing.assert_allclose(pi[ev], q[ev] * dt, rtol=1e-12, atol=0)
        np.testing.assert_array_equal(
            getattr(stable, f"get_pion_{s}_gamma_gamma")(), pi
        )

    a, b = run(True), run(False, inject=q)
    made = decay_photons(a)
    np.testing.assert_allclose(made, decay_photons(b), rtol=1e-13, atol=0)
    per_pion = number(made) / number(q)
    np.testing.assert_allclose(per_pion, 2 - DALITZ_B, rtol=1e-10)
    np.testing.assert_array_equal(
        a.get_photons_pi0_decay(), a.get_photons_pi0_decay_gamma_gamma()
    )
    on = alpha > 0
    np.testing.assert_allclose(
        a.get_t_photon_gamma_gamma_hadrons()[on], T_SSC / alpha[on], rtol=1e-14
    )
    for other in ("muon_pair", "pion_pair", "neutral_pion_pair"):
        assert np.all(getattr(a, f"get_t_photon_{other}")() > 1e100)

    off = run(False)
    for late in (False, True):
        if late:
            off.set_process_gamma_gamma_hadrons(True)
            off.evolve_step()
        assert not off.get_pion_plus().any()
        assert not off.get_photons_pi0_decay().any()
        assert np.all(off.get_t_photon_gamma_gamma_hadrons() > 1e100)


# ------------------------------------ the target gas
# The target gas is ionized hydrogen
# (tests/literature_checks/target_gas/README.md). The page's formulas come from
# its derivation module, with the code's constants.
target_gas = load_derivation("target_gas")
GAS = 1e10
TG_C, TG_SIGMA_T, TG_ALPHA = (
    float(target_gas.CONST[k]) for k in ("C_LIGHT", "SIGMA_T", "ALPHA")
)
ALPHA_R0_2 = 3 * TG_ALPHA * TG_SIGMA_T / (8 * np.pi)
# The page gives both forms: d sigma / d ln eps, and its loss at n_e = n_p
# (eq. 3.53 for hydrogen).
brems_xsec = sp.lambdify(
    (target_gas.g, target_gas.eps),
    target_gas.readme_xsec().subs({target_gas.al: 1, target_gas.r0: 1}),
    "mpmath",
)
brems_loss_353 = sp.lambdify(
    (target_gas.g, target_gas.n_p),
    target_gas.readme_loss().subs(
        {
            target_gas.n_e: target_gas.n_p,
            target_gas.al: TG_ALPHA,
            target_gas.r0: np.sqrt(ALPHA_R0_2 / TG_ALPHA),
            target_gas.c: TG_C,
        }
    ),
    "numpy",
)


def gas_box(n_gas=GAS, dt=1.0, n_e=None, off=GAS_PHOTONS, **switches):
    a = new(off=CLOSED_BOX + ADDED_LEPTONIC + off, dt=dt, **switches)
    a.set_pp_target_proton_density(n_gas)
    a.set_target_electron_density(n_gas if n_e is None else n_e)
    return a


def brems_cut_rate(gamma, n_gas):
    g = mp.mpf(gamma)
    u = mp.quad(lambda x: brems_xsec(g, x * g), [0, 1 / g, 0.5, 1 - 1 / g])
    return float(2 * n_gas * TG_C * ALPHA_R0_2 * u)


def test_bremsstrahlung_spectrum():
    """A line of e- at gamma = 992 radiates the photons of the page's
    d sigma / d ln eps (Blumenthal & Gould's eq. 3.1). It radiates them into
    each photon bin below the cut gamma_f = 1. The target is
    n_p + n_e = 2 n_p charges per unit volume. In a step of 0.01 s, the line
    stays in place to 1e-6. The photon bins 0 and 1, which AM3's solver keeps
    empty, stay empty. No photon lands above the bin of the cut. The
    bremsstrahlung photons are the only photons."""
    dt, n0 = 1e-2, 1e8
    a = gas_box(dt=dt, coulomb_losses=False)
    E, Eg = a.get_egrid_lep(), a.get_egrid_photons()
    i0 = int(np.argmin(np.abs(E / MEC2_EV - 1e3)))
    a.set_current_densities_electrons(
        np.where(np.arange(E.size) == i0, n0, 0.0)
    )
    a.evolve_step()
    ph = a.get_photons_bremsstrahlung()
    gamma, eps = E[i0] / MEC2_EV, Eg / MEC2_EV
    below = np.flatnonzero(eps * np.exp(DLNE / 2) < gamma - 1)
    rate = 2 * TG_C * GAS * ALPHA_R0_2 * n0 * DLNE * dt
    expect = np.array([float(brems_xsec(gamma, x)) for x in eps[below]])
    np.testing.assert_allclose(ph[below[2:]], rate * expect[2:], rtol=2e-6)
    assert not ph[:2].any()
    assert ph[below[-1] + 1] > 0 and not ph[below[-1] + 2 :].any()
    np.testing.assert_array_equal(ph, a.get_photons())


def test_bremsstrahlung_loss():
    """The loss time of get_t_pair_bremsstrahlung is that of the page's
    d sigma / d ln eps integrated up to the cut gamma_f = 1. This holds to
    0.2 % from gamma = 2 to 1e12, because of the quadrature on the grid.
    Above gamma = 1e4, it is Blumenthal & Gould's eq. 3.53 for ionized
    hydrogen, to 5e-4. Below, the loss exceeds eq. 3.53 by 2.8 % at
    gamma = 10 (2.9 % on the grid). The reason is that eq. 3.53 takes the
    photons up to u = 1, where eq. 3.1 is negative beyond the cut. The loss
    scales with the density."""
    times = {}
    for n_gas in (GAS, 1e3 * GAS):
        a = gas_box(n_gas, coulomb_losses=False)
        E = a.get_egrid_lep()
        a.set_current_densities_electrons(np.where(E > 1e6, 1e8 * 1e6 / E, 0.0))
        a.evolve_step()
        times[n_gas] = a.get_t_pair_bremsstrahlung()
    t = times[GAS]
    gamma = E / MEC2_EV
    # Bin 0 (gamma = 1) has no loss.
    np.testing.assert_allclose(times[1e3 * GAS][1:] * 1e3, t[1:], rtol=1e-12)
    sel = np.flatnonzero((gamma >= 2) & (gamma <= 1e12))[::7]
    exact = np.array([brems_cut_rate(gamma[i], GAS) for i in sel])
    np.testing.assert_allclose(1 / t[sel], exact, rtol=2e-3)
    high = gamma > 1e4
    np.testing.assert_allclose(
        1 / t[high], brems_loss_353(gamma[high], GAS), rtol=5e-4
    )
    i10 = np.argmin(np.abs(gamma - 10))
    assert 1.02 < 1 / (brems_loss_353(gamma[i10], GAS) * t[i10]) < 1.04


def test_bremsstrahlung_photons_carry_the_lost_energy():
    """In a closed box, the bremsstrahlung photons carry the energy that the
    e+- lose (to 1e-4). The e+- keep their number. (With AM3's rate of the
    Chang & Cooper steps, the e+- lose 0.952 of the energy of the photons.)"""
    a = gas_box(coulomb_losses=False)
    E, Eg = a.get_egrid_lep(), a.get_egrid_photons()
    a.set_current_densities_electrons(power_law(1e10, 5e7, 5e11)(E))
    e0 = a.get_electrons()
    a.evolve_step()
    lost = energy(e0, E) - energy(a.get_electrons(), E)
    photons = energy(a.get_photons_bremsstrahlung(), Eg)
    assert lost > 0
    assert lost == pytest.approx(photons, rel=1e-4)
    assert number(a.get_electrons()) == pytest.approx(number(e0), rel=1e-12)


# With these processes off, only the Coulomb losses of the protons act in a box
# of protons.
PROTONS_ALONE = (
    CLOSED_BOX
    + ("proton_compton", "bethe_heitler", "photopion", "pp")
    + ADDED_LEPTONIC
    + ("bremsstrahlung", "kaons")
)


def coulomb_box(n_gas, n_p=0.0):
    a = new(off=PROTONS_ALONE, dt=1.0, hadronic=True)
    a.set_target_electron_density(n_gas)
    a.set_pp_target_proton_density(n_p)
    Eh = a.get_egrid_had()
    p0 = np.where((Eh > 1.5e9) & (Eh < 1.7e9), 1e5, 0.0)
    a.set_current_densities_protons(p0)
    a.evolve_step()
    return a, p0


def page_coulomb_rates(a, n_gas):
    m_e, m_p = MASS_GEV["MASS_E"], MASS_GEV["MASS_P"]
    return (
        np.array(
            [
                target_gas.coulomb_rate(m_e, x / 1e9, n_gas)
                for x in a.get_egrid_lep()
            ]
        ),
        np.array(
            [
                target_gas.coulomb_rate(m_p, x / 1e9, n_gas)
                for x in a.get_egrid_had()
            ]
        ),
    )


def test_coulomb_loss_times():
    """The Coulomb loss times of the protons and the e+- are those of the page's
    -dE/dt = (3/2) sigma_T m_e c^3 n_e ln Lambda / beta, with its ln Lambda
    (to 1e-9). The lepton bin 0 (gamma = 1) has no loss."""
    a, _ = coulomb_box(GAS)
    rate_e, rate_p = page_coulomb_rates(a, GAS)
    assert rate_e[0] == 0 and np.all(rate_e[1:] > 0) and np.all(rate_p > 0)
    np.testing.assert_allclose(
        1 / a.get_t_pair_coulomb()[1:], rate_e[1:], rtol=1e-9
    )
    np.testing.assert_allclose(1 / a.get_t_proton_coulomb(), rate_p, rtol=1e-9)


kn_dsdx = sp.lambdify(
    (target_gas.eps, target_gas.x),
    target_gas.readme_kn()[0].subs(target_gas.sT, 1),
    "mpmath",
)
kn_total = sp.lambdify(
    target_gas.eps, target_gas.readme_kntot().subs(target_gas.sT, 1), "mpmath"
)
BH_SERIES = [
    sp.lambdify(target_gas.k, f, "mpmath") for f in target_gas.readme_maximon()
]
bh_spectrum = target_gas.bh_spectrum()


def bh_series(k):
    return float(BH_SERIES[0](k) if k <= 4 else BH_SERIES[1](k))


def kn_mean_loss(eps):
    e = mp.mpf(eps)
    return float(
        mp.quad(
            lambda x: (1 - x) * kn_dsdx(e, x),
            mp.linspace(1 / (1 + 2 * e), 1, 5),
        )
    )


def photon_box(n_p, n_e, dt=1.0, **switches):
    return gas_box(
        n_p,
        dt,
        n_e,
        off=(),
        bremsstrahlung=False,
        coulomb_losses=False,
        **switches,
    )


def photon_line(a, eps0, n0=1e10):
    Eg = a.get_egrid_photons()
    j = int(np.argmin(np.abs(Eg / MEC2_EV - eps0)))
    n = np.where(np.arange(Eg.size) == j, n0, 0.0)
    a.set_current_densities_photons(n)
    return j, n


def test_gas_compton_time():
    """The time of get_t_photon_gas_compton is 1/(n_e sigma_KN c), with the
    page's total Klein-Nishina cross section, in every photon bin (to 1e-12).
    It scales with the electron density, whatever the proton density is.
    Without electrons, no photon scatters."""
    a = photon_box(0.0, GAS)
    a.evolve_step()
    eps = a.get_egrid_photons() / MEC2_EV
    t = a.get_t_photon_gas_compton()
    with mp.workdps(60):
        sigma = np.array([float(kn_total(mp.mpf(float(e)))) for e in eps])
    np.testing.assert_allclose(
        1 / t, GAS * TG_SIGMA_T * TG_C * sigma, rtol=1e-12
    )
    b = photon_box(3 * GAS, 1e3 * GAS)
    b.evolve_step()
    np.testing.assert_allclose(
        b.get_t_photon_gas_compton() * 1e3, t, rtol=1e-12
    )
    c = photon_box(GAS, 0.0)
    c.evolve_step()
    assert np.all(c.get_t_photon_gas_compton() > 1e100)


def test_gas_compton_keeps_number_and_energy():
    """In one step of scattering on the electrons of the gas, the photons of a
    line keep their number (to 1e-12). They lose the energy of the page's
    cross section, n_e c times the integral of (1 - x) d sigma/dx (to 1e-5).
    The photons outside the line's bin are the component
    get_photons_gas_compton. The recoil electrons take the lost energy as
    kinetic energy. At eps = 1e4, nearly all of them are above the lepton
    bin 2, and they carry the energy to 1e-4. No positron appears."""
    eps0 = 1e4
    n_e, n0 = 1e8, 1e10
    a = photon_box(0.0, n_e, gas_pair_production=False)
    Eg, El = a.get_egrid_photons(), a.get_egrid_lep()
    j, start = photon_line(a, eps0, n0)
    a.evolve_step()
    ph, el = a.get_photons(), a.get_electrons()
    eps = Eg[j] / MEC2_EV
    assert number(ph) == pytest.approx(number(start), rel=1e-12)
    lost = energy(start, Eg) - energy(ph, Eg)
    rate = n_e * TG_SIGMA_T * TG_C
    assert lost == pytest.approx(
        rate * kn_mean_loss(eps) * energy(start, Eg), rel=1e-5
    )
    moved = np.where(np.arange(Eg.size) == j, 0.0, ph)
    np.testing.assert_allclose(a.get_photons_gas_compton(), moved, rtol=1e-9)
    assert not a.get_positrons().any()
    kinetic = energy(el, El) - number(el) * MEC2_EV
    scattered = rate * float(kn_total(mp.mpf(eps))) * number(start)
    np.testing.assert_allclose(a.get_pairs_target_gas(), el, rtol=1e-12)
    if eps0 >= 30:
        assert kinetic == pytest.approx(lost, rel=1e-4)
        assert number(el) == pytest.approx(scattered, rel=3e-3)
    else:
        assert kinetic / lost == pytest.approx(0.95, abs=0.01)
        assert number(el) / scattered == pytest.approx(0.74, abs=0.01)


def test_gas_compton_spectrum():
    """The scattered photons of a line at eps = 30 have the page's spectrum
    x d sigma/dx, from 1.2 times the lowest energy 1/(1 + 2 eps) to
    x = 0.85. The tolerance is 3e-3, because the two bins that share each
    photon smooth the spectrum by up to 2e-3."""
    n_e, n0 = 1e8, 1e10
    a = photon_box(0.0, n_e, gas_pair_production=False)
    Eg = a.get_egrid_photons()
    j, _ = photon_line(a, 30.0, n0)
    a.evolve_step()
    eps, x = Eg[j] / MEC2_EV, Eg / Eg[j]
    sel = np.flatnonzero((x > 1.2 / (1 + 2 * eps)) & (x < 0.85))
    assert sel.size > 30
    expect = np.array(
        [float(v * kn_dsdx(mp.mpf(eps), mp.mpf(float(v)))) for v in x[sel]]
    )
    rate = n_e * TG_SIGMA_T * TG_C * n0 * DLNE
    np.testing.assert_allclose(
        a.get_photons_gas_compton()[sel], rate * expect, rtol=3e-3
    )


def test_gas_pair_production_time():
    """On the protons, the time of get_t_photon_gas_pair_production is
    1/(n_p sigma_p c), with the page's series for the total Bethe-Heitler
    cross section. The tolerance is 2e-4, and the series themselves are
    correct to 1.1e-4. Below k = 2, no photon makes a pair. The electrons of
    the gas add n_e sigma_e c, whatever the proton density is. Here sigma_e
    is the cross section of triplet pair production on an electron at rest.
    The expansions of the triplet page give it near the threshold k = 4 and
    above k = 1e3."""
    p_only = photon_box(GAS, 0.0)
    p_only.evolve_step()
    eps = p_only.get_egrid_photons() / MEC2_EV
    t_p = p_only.get_t_photon_gas_pair_production()
    above = eps > 2
    series = np.array([bh_series(mp.mpf(float(e))) for e in eps[above]])
    unit = ALPHA_R0_2 * TG_C
    np.testing.assert_allclose(1 / t_p[above], GAS * unit * series, rtol=2e-4)
    assert np.all(t_p[~above] > 1e100)
    e_only = photon_box(0.0, 3 * GAS)
    e_only.evolve_step()
    sigma_e = 1 / e_only.get_t_photon_gas_pair_production() / (3 * GAS * unit)
    assert np.all(sigma_e[eps <= 4] < 1e-100)
    near = (eps > 4) & (eps <= 4.2)
    np.testing.assert_allclose(
        sigma_e[near], sigma_threshold(eps[near]), rtol=3e-3
    )
    far = eps >= K_ASYM
    np.testing.assert_allclose(sigma_e[far], sigma_asym(eps[far]), rtol=5e-4)
    both = photon_box(GAS, 3 * GAS)
    both.evolve_step()
    np.testing.assert_allclose(
        1 / both.get_t_photon_gas_pair_production()[above],
        1 / t_p[above] + 3 * GAS * unit * sigma_e[above],
        rtol=1e-12,
    )


def test_gas_pairs_carry_the_photon_energy():
    """Each photon that a line loses to pair production on the protons of the
    gas makes one positron and one electron, with the same spectrum. The
    pair carries the energy of the photon. This holds up to the e+- below the
    lepton bin 2, which the code leaves out: 8e-4 of the e+- and 6e-5 of the
    energy at k = 30. The e+- are the component get_pairs_target_gas."""
    eps0 = 30.0
    n_tol = 1e-3
    e_tol = 1e-4
    a = photon_box(1e8, 0.0, gas_compton=False)
    Eg, El = a.get_egrid_photons(), a.get_egrid_lep()
    _, start = photon_line(a, eps0)
    a.evolve_step()
    ph, el, po = a.get_photons(), a.get_electrons(), a.get_positrons()
    lost = number(start) - number(ph)
    assert lost > 0
    np.testing.assert_allclose(el, po, rtol=1e-12)
    assert number(po) == pytest.approx(lost, rel=n_tol)
    assert energy(el + po, El) == pytest.approx(
        energy(start, Eg) - energy(ph, Eg), rel=e_tol
    )
    np.testing.assert_allclose(a.get_pairs_target_gas(), el + po, rtol=1e-12)


def test_gas_pair_spectrum():
    """The positrons of a line of photons at k = 1e4 have the page's
    Bethe-Heitler spectrum E_+ d sigma/dE_+, from gamma = 3 to k/3. The
    tolerance is 5e-3, because the two bins that share each positron smooth
    the spectrum by up to 4e-3."""
    n_p, n0 = 1e8, 1e10
    a = photon_box(n_p, 0.0, gas_compton=False)
    Eg, El = a.get_egrid_photons(), a.get_egrid_lep()
    j, _ = photon_line(a, 1e4, n0)
    a.evolve_step()
    k = Eg[j] / MEC2_EV
    gamma = El / MEC2_EV
    sel = np.flatnonzero((gamma > 3) & (gamma < k / 3))
    expect = np.array(
        [
            float(g * bh_spectrum(mp.mpf(k), mp.mpf(float(g))))
            for g in gamma[sel]
        ]
    )
    rate = n_p * ALPHA_R0_2 * TG_C * n0 * DLNE
    np.testing.assert_allclose(a.get_positrons()[sel], rate * expect, rtol=5e-3)


# ------------------------------------ annihilation with the electrons of the gas
# tests/literature_checks/gas_annihilation/README.md derives the rates and the
# photons.
gas_ann = load_derivation("gas_annihilation")
GA_X_PHO = 280  # the photon bin of the 511 keV line
GA_SIGMA_T, GA_C = (float(gas_ann.CONST[k]) for k in ("SIGMA_T", "C_LIGHT"))
# The page gives the Dirac cross section, eq. 19 (both up to a factor) and
# dN/dx.
ga_sigma = sp.lambdify(
    gas_ann.g,
    gas_ann.readme_sigma().subs(
        gas_ann.rE, sp.sqrt(3 * GA_SIGMA_T / (8 * sp.pi))
    ),
    "mpmath",
)
ga_eq19 = sp.lambdify(
    (gas_ann.eps, gas_ann.g, gas_ann.p_),
    gas_ann.readme_q()[0].subs({gas_ann.rE: 1, gas_ann.c: 1, gas_ann.ne: 1}),
    "mpmath",
)
GA_ORE = [mp.mpf(c.p) / c.q for c in gas_ann.bracket_series(40)]


def annihilation_box(n_e=GAS, dt=1.0, T=None, grid=None, **switches):
    a = new(
        off=CLOSED_BOX + ADDED_LEPTONIC + GAS_PHOTONS,
        dt=dt,
        grid=grid,
        init=False,
        bremsstrahlung=False,
        **({"gas_annihilation": True, "coulomb_losses": False} | switches),
    )
    a.set_pp_target_proton_density(n_e)
    a.set_target_electron_density(n_e)
    if T is not None:
        a.set_target_gas_temperature(T)
    quiet(a.init_kernels)
    return a


def lepton_bin(a, i, n):
    return np.where(np.arange(a.get_egrid_lep().size) == i, n / DLNE, 0.0)


def ga_share(row, grid, n, e):
    """The shares keep the number and the energy of the photons, as the
    code's grid_share does."""
    k = e / n
    lo = int(mp.floor(mp.log(k) / DLNE + GA_X_PHO))
    w = (k - grid[lo]) / (grid[lo + 1] - grid[lo])
    row[lo] += float((1 - w) * n)
    row[lo + 1] += float(w * n)


def ga_edge(m):
    return mp.exp((m - GA_X_PHO + mp.mpf(1) / 2) * DLNE)


def ga_bin(k):
    return int(mp.floor(mp.log(k) / DLNE + GA_X_PHO + mp.mpf(1) / 2))


def flight_photons(g, grid):
    """The spectrum is eq. 19 of the page, scaled to two photons for each
    annihilation."""
    g = mp.mpf(g)
    p = mp.sqrt(g * g - 1)
    k_lo, k_hi = (g + 1 - p) / 2, (g + 1 + p) / 2
    row = np.zeros(len(grid))
    m = ga_bin(k_lo)
    while ga_edge(m) <= k_lo:
        m += 1
    while k_lo < k_hi:
        top = min(ga_edge(m), k_hi)
        n = mp.quad(lambda e: ga_eq19(e, g, p), [k_lo, top])
        e = mp.quad(lambda e: e * ga_eq19(e, g, p), [k_lo, top])
        ga_share(row, grid, n, e)
        k_lo = top
        m += 1
    return row * 2 / row.sum()


def ortho_photons(grid):
    """The spectrum is dN/dx of the page. The top bin ends at x = 1, where
    the spectrum has its kink."""
    row = np.zeros(len(grid))
    m = top = ga_bin(1)
    while m >= 0:
        a, b = ga_edge(m - 1), min(ga_edge(m), 1)
        cuts = [1 - mp.mpf(10) ** -j for j in range(2, 13)] if m == top else []
        pts = [a, *(c for c in cuts if c > a), b]
        n = mp.quad(lambda x: gas_ann.ore_value(x, GA_ORE), pts)
        e = mp.quad(lambda x: x * gas_ann.ore_value(x, GA_ORE), pts)
        ga_share(row, grid, n, e)
        if b < 1e-12:
            break
        m -= 1
    return row


@pytest.mark.parametrize("i", [10, 70])
def test_gas_annihilation_in_flight(i):
    """A line of e+ at gamma = e^(0.1 i) annihilates with the electrons of the
    gas at the rate of the page, n_e c beta sigma with Dirac's sigma (to
    1e-14). Each annihilation makes two photons with the energy gamma + 1,
    with the spectrum of eq. 19 of the page on the photon bins (to 1e-12).
    A step takes the photons from the densities at its start, and its sink
    of the e+ is exponential."""
    n0, dt = 1e5, 1.0
    a = annihilation_box(dt=dt)
    El, Eg = a.get_egrid_lep(), a.get_egrid_photons()
    g = El[i] / MEC2_EV
    a.set_current_densities_positrons(lepton_bin(a, i, n0))
    a.evolve_step()
    with mp.workdps(30):
        nu = float(GAS * GA_C * mp.sqrt(1 - 1 / mp.mpf(g) ** 2) * ga_sigma(g))
        want = flight_photons(g, [mp.mpf(v) for v in Eg / MEC2_EV])
    n_ann = n0 * nu * dt
    ph = a.get_photons_gas_annihilation()
    assert number(ph) == pytest.approx(2 * n_ann, rel=1e-14)
    assert energy(ph, Eg) == pytest.approx((g + 1) * n_ann * MEC2_EV, rel=1e-14)
    np.testing.assert_allclose(ph * DLNE / n_ann, want, rtol=1e-12, atol=0.0)
    np.testing.assert_array_equal(ph, a.get_photons())
    assert number(a.get_positrons()) == pytest.approx(
        n0 * np.exp(-nu * dt), rel=1e-14
    )
    assert a.get_cold_positron_density() == 0.0


def test_gas_annihilation_at_rest():
    """The Coulomb loss cools a line of e- and e+ at gamma = 1.22 below the
    grid in the first step. In the second step, the cold e+ (x) annihilate
    with the electrons of the gas (n_e) and with the cold e- (y), at the rate
    coefficient k = alpha_Ps + <sigma v>_da of the page at 1e5 K. The step is
    the page's exponential step (to 1e-14): with t = k n_e dt and
    g = (1 - e^-t) / t, x1 = x0 e^-t - g k dt x1 y1 and y1 = y0 - k dt x1 y1.
    So the charge of the cold e+- falls by the annihilations with the gas, t
    times the mean of x over the step (to 1e-10). Each annihilation makes
    2 - 3 f / 2 photons in the 511 keV line and 9 f / 4 photons of
    ortho-positronium. The latter have the spectrum of Ore & Powell on the
    photon bins (to 1e-9). The photons of one annihilation have the energy
    2 m_e c^2."""
    T, dt = 1e5, 1e4
    a = annihilation_box(dt=dt, T=T, coulomb_losses=True)
    Eg = a.get_egrid_photons()
    a.set_current_densities_electrons(lepton_bin(a, 2, 3e5))
    a.set_current_densities_positrons(lepton_bin(a, 2, 1e5))
    a.evolve_step()
    assert number(a.get_electrons()) + number(a.get_positrons()) < 1e-80
    x0, y0 = a.get_cold_positron_density(), a.get_cold_electron_density()
    ph0 = a.get_photons_gas_annihilation()
    a.evolve_step()
    x1, y1 = a.get_cold_positron_density(), a.get_cold_electron_density()
    with mp.workdps(30):
        k = float(sum(gas_ann.rates(T)))
        ortho = ortho_photons([mp.mpf(v) for v in Eg / MEC2_EV])
    f = a.get_positronium_fraction()
    kappa = k * dt
    t = kappa * GAS
    g = -np.expm1(-t) / t
    mutual = kappa * x1 * y1
    assert y1 == pytest.approx(y0 / (1 + kappa * x1), rel=1e-14)
    assert x1 + g * mutual == pytest.approx(x0 * np.exp(-t), rel=1e-14)
    gas = t * (x0 * g - mutual * (1 - g) / t)
    assert (x0 - y0) - (x1 - y1) == pytest.approx(gas, rel=1e-10)
    n_rest = gas + mutual
    ph = a.get_photons_gas_annihilation() - ph0
    assert number(ph) == pytest.approx((2 + 0.75 * f) * n_rest, rel=1e-10)
    assert energy(ph, Eg) == pytest.approx(2 * MEC2_EV * n_rest, rel=1e-10)
    line = np.where(np.arange(Eg.size) == GA_X_PHO, 2 - 1.5 * f, 0.0)
    np.testing.assert_allclose(
        ph * DLNE / n_rest, line + 0.75 * f * ortho, rtol=1e-9, atol=1e-15
    )


@pytest.mark.parametrize("T", [1e4, 1e7])
def test_positronium_fraction(T):
    """The share of the cold e+ that form positronium is the page's f =
    alpha_Ps / (alpha_Ps + <sigma v>_da), with the fit of Hui & Gnedin at 2T
    and the Sommerfeld mean J(a) (to 2e-10: the code's quadrature of J
    misses by 1.6e-10 at 1e8 K, where a is small)."""
    a = annihilation_box(T=T)
    with mp.workdps(30):
        a_ps, a_da = gas_ann.rates(T)
    assert a.get_target_gas_temperature() == T
    assert a.get_positronium_fraction() == pytest.approx(
        float(a_ps / (a_ps + a_da)), rel=2e-10, abs=0
    )


# ------------------------------------ pp collisions of protons below about 11 GeV
# tests/literature_checks/pp_low_energy/README.md derives the number of the
# pions, their spectra and their decays at once. A step of 1e-12 s is short
# against the lives of the pions on the grid (above 2e-8 s). So the pions of
# the step are those on the grid and those that decayed at once. Without the
# other hadrons and the neutrons, each pi+ below the grid makes one nu_e, each
# pi- one anti-nu_e and each pi0 two photons.
pp_low = load_derivation("pp_low_energy")
# The page gives sigma_pi, the charge ratios and the fits of Blattnig et al.
PL_PHOTONS, PL_LOW = pp_low.photons(), pp_low.low()
PL_CONST = load_derivation("mojo_constants").read(("C_LIGHT", "MILLIBARN"))
PL_DT = 1e-12
PL_N_H = 1e10
PL_OFF = (
    tuple(p for p in LEPTONS_ALONE if p != "hadronic")
    + ("electron_syn", "escape", "proton_syn", "photopion", "bethe_heitler")
    + ADDED_LEPTONIC
    + ("bremsstrahlung", "coulomb_losses")
    + GAS_PHOTONS
    + ("pion_dalitz_decay",)
    + ("pp_neutrons", "kaons", "eta", "hyperons", "charm", "bottom")
)
# Up to bin 8 (T_p = 1.29 GeV), all pions lie below the hadron grid. The bins
# reach the Delta (R_+ = 5) below and above the pi- threshold (0.60 GeV), the
# ratios between 1 and 2 GeV, and those of Blattnig et al. (bins 15 and 22).
PL_BINS = (3, 7, 15)
# The shares of the energy of a pi+ come from the page's "The chain", with
# r = (m_mu / m_pi)^2.
PL_R = (MASS_GEV["MASS_MU"] / MASS_GEV["MASS_PI"]) ** 2
PL_SHARES = dict(
    e=3 / 20 + PL_R / 5, nu_e=1 / 5 + PL_R / 10, nu_mu=(1 - PL_R) / 2
)


@functools.cache
def pp_low_box(j, **switches):
    a = new(
        off=PL_OFF,
        dt=PL_DT,
        init=False,
        **({"pp": True, "pp_emission_pi0_into_cascade": True} | switches),
    )
    quiet(a.init_kernels)
    a.set_pp_target_proton_density(PL_N_H)
    bins = np.arange(a.get_egrid_had().size)
    a.set_current_densities_protons(np.where(bins == j, 1 / DLNE, 0.0))
    a.evolve_step()
    return a


def pl_kinetic(a, j):
    return a.get_egrid_had()[j] / 1e9 - MASS_GEV["MASS_P"]


def pl_pions(a, j):
    T = pl_kinetic(a, j)
    beta = np.sqrt(1 - (MASS_GEV["MASS_P"] / (T + MASS_GEV["MASS_P"])) ** 2)
    unit = float(PL_CONST["MILLIBARN"] * PL_CONST["C_LIGHT"])
    rate = float(PL_PHOTONS.sigma_pi(T, 0)) * unit * beta * PL_N_H * PL_DT
    return tuple(rate * float(PL_LOW.charge_ratio(c, T)) for c in range(3))


def pl_counts(a):
    return (
        number(a.get_pion_plus()) + number(a.get_electron_neutrinos()),
        number(a.get_photons()) / 2,
        number(a.get_pion_minus()) + number(a.get_electron_anti_neutrinos()),
    )


def isobar_mean_energy(T, m_pi):
    """The mean energy [GeV] follows the isobar model (the page's eqs. B1
    and B2). The box of a Delta of the Lorentz factor gamma_+- has the
    mean m_pi gamma_+- gamma'_pi, and the forward and the backward Delta have
    the mean gamma_c gamma*_Delta. The page's m_Delta^0 = 1232 MeV and
    Gamma = 117 MeV / 2 give the distribution of the mass, flat in a."""
    m_p, m_pi, T = (mp.mpf(v) for v in (MASS_GEV["MASS_P"], m_pi, T))
    m0, width = mp.mpf("1.232"), mp.mpf("0.117") / 2
    s = 2 * m_p * (T + 2 * m_p)
    rs = mp.sqrt(s)

    def lorentz(a):
        md = m0 + width * mp.tan(a)
        g_star = (s + md**2 - m_p**2) / (2 * rs * md)
        g_prime = (md**2 + m_pi**2 - m_p**2) / (2 * md * m_pi)
        return g_star * g_prime

    a_lo = mp.atan((m_p + m_pi - m0) / width)
    a_hi = mp.atan((rs - m_p - m0) / width)
    mean = mp.quad(lorentz, [a_lo, a_hi]) / (a_hi - a_lo)
    return m_pi * rs / (2 * m_p) * mean


@pytest.mark.parametrize("j", PL_BINS)
def test_pp_low_energy_pion_numbers(j):
    """A step makes sigma_pi R beta c n_H dt pions of each charge per proton
    (PPLowEnergy.build). This is the pi0 cross section of Kafexhiu et al.
    times the charge ratio R (1 for the pi0), with the speed beta c of the
    proton. Below T_p = 1 GeV, the isospin of the Delta(1232) gives R_+ = 5,
    and below the pi+ pi- threshold, no pi-. The counts hold to 1e-12 where
    all pions lie below the grid. From bin 9 on, the pions on the grid that
    decay in the step make muons but no nu_e yet, up to 5e-7 of the pions."""
    a = pp_low_box(j)
    want = pl_pions(a, j)
    got = pl_counts(a)
    on_grid = number(a.get_pion_plus()) > 0.0
    assert on_grid == (j > 8)
    np.testing.assert_allclose(got, want, rtol=1e-6 if on_grid else 1e-12)
    np.testing.assert_array_equal(
        a.get_pion_plus(), a.get_pion_plus_proton_proton()
    )
    if j == 3:
        assert got[0] / got[1] == pytest.approx(5.0, rel=1e-13)
        assert got[2] == 0.0


def test_pp_low_energy_decay_shares():
    """At T_p = 0.41 GeV (bin 3), the protons make pi+ and pi0 alone. A pi+
    decays into mu+ nu_mu, and the mu+ into e+ nu_e anti-nu_mu. On average,
    the e+ and the anti-nu_mu take 3/20 + r/5 of the energy of the pion, the
    nu_e 1/5 + r/10, and the nu_mu (1 - r)/2, with r = (m_mu / m_pi)^2. The
    neutrinos keep the ratios of these shares to 1e-12. The e+ below the
    lepton grid (gamma = 1) leave, 3e-8 of their energy."""
    a = pp_low_box(3)
    E = a.get_egrid_neutrinos()
    nu_e = energy(a.get_electron_neutrinos(), E)
    assert energy(a.get_muon_anti_neutrinos(), E) / nu_e == pytest.approx(
        PL_SHARES["e"] / PL_SHARES["nu_e"], rel=1e-12
    )
    assert energy(a.get_muon_neutrinos(), E) / nu_e == pytest.approx(
        PL_SHARES["nu_mu"] / PL_SHARES["nu_e"], rel=1e-12
    )
    pairs = energy(a.get_pairs_proton_proton(), a.get_egrid_lep())
    assert pairs / nu_e == pytest.approx(
        PL_SHARES["e"] / PL_SHARES["nu_e"], rel=1e-7
    )
    assert pairs < PL_SHARES["e"] / PL_SHARES["nu_e"] * nu_e
    for n in (a.get_muon_neutrinos(), a.get_muon_anti_neutrinos()):
        assert number(n) == pytest.approx(
            number(a.get_electron_neutrinos()), rel=1e-12, abs=0
        )


def test_pp_low_energy_isobar_mean_energy():
    """Below T_p = 3 GeV, the pions have the spectrum of the isobar model
    (PPLowEnergy._isobar). Their mean energy is that of the page's eqs. B1 and
    B2 to 1e-10: the photons give that of the pi0, and the nu_e that of the
    pi+, 1/5 + r/10 of it. The points of the pions and the rows of their
    decays keep the number and the energy of the particles."""
    j = 5
    a = pp_low_box(j)
    T = pl_kinetic(a, j)
    n_pip, n_pi0, _ = pl_counts(a)
    pi0 = energy(a.get_photons(), a.get_egrid_photons()) / n_pi0 / 1e9
    nu_e = energy(a.get_electron_neutrinos(), a.get_egrid_neutrinos())
    pip = nu_e / PL_SHARES["nu_e"] / n_pip / 1e9
    for got, m_pi in ((pi0, MASS_GEV["MASS_PI0"]), (pip, MASS_GEV["MASS_PI"])):
        want = float(isobar_mean_energy(T, m_pi))
        assert got == pytest.approx(want, rel=1e-10), (got, want)


def test_pp_low_energy_fits_mean_energy():
    """Above T_p = 7 GeV, the pions have the fits of Blattnig et al.
    (BL_PI0, BL_PIP and BL_PIM of proton_proton/low_energy.mojo). The mean
    energy of each charge is that of the page's fit, to 1e-6 for the pi+-.
    The photons of a pi0 on the grid carry up to cosh(dlnE / 2) = 1.00125
    times its energy."""
    j = 22
    a = pp_low_box(j)
    T = pl_kinetic(a, j)
    E, Enu = a.get_egrid_had(), a.get_egrid_neutrinos()
    counts = pl_counts(a)
    share = PL_SHARES["nu_e"]
    energies = (
        energy(a.get_pion_plus(), E)
        + energy(a.get_electron_neutrinos(), Enu) / share,
        energy(a.get_photons(), a.get_egrid_photons()),
        energy(a.get_pion_minus(), E)
        + energy(a.get_electron_anti_neutrinos(), Enu) / share,
    )
    for ch, name in enumerate(("MASS_PI", "MASS_PI0", "MASS_PI")):
        m = MASS_GEV[name]
        top = float(PL_LOW.pion_max_energy(T, m))
        t = np.geomspace(1e-3, top - m, 2001)  # from 1 MeV, as the page does
        f = [float(PL_LOW.blattnig_spectrum(ch, T, x)) for x in t]
        want = np.trapezoid(f * t * (m + t), np.log(t)) / np.trapezoid(
            f * t, np.log(t)
        )
        got = energies[ch] / counts[ch] / 1e9
        rtol = 1.3e-3 if ch == 1 else 1e-6
        assert got == pytest.approx(want, rel=rtol), ch


# ------------------------------------ the Dalitz decay of the pi0
# The decay pi0 -> e+ e- gamma follows
# tests/literature_checks/pion_dalitz/README.md. The page's rate, its slope of
# the form factor and its branching fraction come from the derivation module.
pion_dalitz = load_derivation("pion_dalitz")
DALITZ_B = float(pion_dalitz.PDG_DALITZ[0]) / 100
DALITZ_R = float(pion_dalitz.CONST["MASS_E"] / pion_dalitz.CONST["MASS_PI0"])
dalitz_rate = sp.lambdify(
    pion_dalitz.x,
    pion_dalitz.readme_rate().subs(
        {
            pion_dalitz.al: pion_dalitz.CONST["ALPHA"],
            pion_dalitz.r: pion_dalitz.CONST["MASS_E"]
            / pion_dalitz.CONST["MASS_PI0"],
            pion_dalitz.a_ff: sp.Rational(pion_dalitz.readme_slope()[0]),
        }
    ),
    "mpmath",
)
DALITZ_X = [4 * DALITZ_R**2, 1e-4, 1e-3, 1e-2, 0.1, 0.3, 0.6, 1]
PI0_ALONE = (
    (
        "photopion",
        "pp",
        "bethe_heitler",
        "muon_decay",
    )
    + CLOSED_BOX[1:]
    + ADDED_LEPTONIC
)


# Without these processes, the pp collisions make only AM3's pions and
# photons, and the gas does nothing else.
PP_PIONS_ONLY = (
    ("bremsstrahlung", "coulomb_losses")
    + GAS_PHOTONS
    + ("pp_neutrons", "kaons", "eta", "hyperons", "charm")
)


def dalitz_norm():
    return mp.quad(lambda v: mp.re(dalitz_rate(v)), DALITZ_X)


def table_bin_edges(q):
    return np.exp(-(q + 0.5) * DLNE), min(np.exp(-(q - 0.5) * DLNE), 1.0)


def overlap(lo, hi, a, b):
    return max(min(hi, b) - max(lo, a), 0) / (b - a)


@pytest.fixture(scope="module")
def dalitz_tables(tmp_path_factory):
    out = harness.run(
        "pion_dalitz_mojo", tmp_path_factory.mktemp("harness"), DLNE
    )
    K = int(out[0])
    return out[1 : 1 + K], out[1 + K : 1 + 2 * K], out[1 + 2 * K : 1 + 3 * K]


def test_dalitz_tables_keep_number_and_energy(dalitz_tables):
    """Each table of the Dalitz decay sums to 1 (to 1e-12). The photons take
    the page's mean share (1 - <x>)/2 = 0.4835 of the energy of the pion (to
    1.5e-3). The photon, the e+ and the e- together hold the energy of the
    pion to 7e-4, which is the figure of the page. The reason for the
    difference is that a bin counts its particles at its center. The e+
    takes half of the energy of a pair without mass. It takes at least
    (1 - sqrt(1 - 4 r^2)) / 2 of the energy of the pion, with
    r = m_e / m_pi0. Below this, its table is exactly 0. (Before, the code
    left the rounding of a sum there. Another math library can make it
    negative.)"""
    Fg, Fe, Fz = dalitz_tables
    xq = np.exp(-DLNE * np.arange(Fg.size))
    for table in dalitz_tables:
        assert table.sum() == pytest.approx(1.0, rel=1e-12)
        assert np.all(table >= 0)
    lowest = (1 - np.sqrt(1 - 4 * DALITZ_R**2)) / 2
    last = round(-np.log(lowest) / DLNE)
    assert Fe[last] > 0 and not Fe[last + 1 :].any()
    mean_x = float(
        pion_dalitz.numbers(sp.Rational(pion_dalitz.readme_slope()[0]))[1]
    )
    assert (xq * Fg).sum() == pytest.approx((1 - mean_x) / 2, rel=1.5e-3)
    total = (xq * Fg).sum() + 2 * (xq * Fe).sum()
    assert 1.0 < total < 1.0 + 7e-4
    assert (xq * Fz).sum() == pytest.approx(0.5, rel=1.5e-3)


def test_dalitz_photon_table_against_the_rate(dalitz_tables):
    """The photons of bin q are the page's rate times the share of the even
    distribution from 0 to 1 - x that lies in the bin, integrated over the
    mass of the pair (to 1e-4)."""
    q = 5
    lo, hi = table_bin_edges(q)
    pts = sorted(
        {v for v in DALITZ_X + [1 - hi, 1 - lo] if DALITZ_X[0] <= v < 1}
    )
    share = mp.quad(
        lambda v: mp.re(dalitz_rate(v)) * overlap(lo, hi, 0, 1 - v), pts
    )
    assert dalitz_tables[0][q] == pytest.approx(
        float(share / dalitz_norm()), rel=1e-4
    )


def test_dalitz_positron_table_against_the_rate(dalitz_tables):
    """The e+ of bin q are the page's rate and angular distribution, with the
    even distribution of the page's energies between (E* - p*)/m_pi0 and
    (E* + p*)/m_pi0, integrated over the mass of the pair and the angle. The
    tolerance is 1e-3, because the reference is a midpoint rule of 3000 by
    3000 points."""
    q = 7
    lo, hi = table_bin_edges(q)
    r2 = DALITZ_R**2
    n = 3000
    span = -np.log(4 * r2)
    v = 4 * r2 * np.exp((np.arange(n) + 0.5) * span / n)
    c = -1 + (np.arange(n) + 0.5) * 2 / n
    rate = (
        np.array([float(mp.re(dalitz_rate(mp.mpf(float(s))))) for s in v]) * v
    )
    e = (4 * r2 / v)[:, None]
    beta = np.sqrt(1 - e)
    es = ((1 + v[:, None]) + (1 - v[:, None]) * beta * c) / 4
    ps = np.sqrt(np.maximum(es * es - r2, 0))
    inside = np.clip(np.minimum(hi, es + ps) - np.maximum(lo, es - ps), 0, None)
    angle = (1 + c * c + e * (1 - c * c)) / (2 * (1 + e) + 2 * (1 - e) / 3)
    share = (rate[:, None] * angle * inside / (2 * ps)).sum() * 2 / n
    assert dalitz_tables[1][q] == pytest.approx(share / rate.sum(), rel=1e-3)


def test_dalitz_decay_in_a_box():
    """With pi0 decay as the only process, a pi0 makes 2 - B photons and B pairs
    (to SUM_RTOL), with B the branching fraction of PDG 2026. The e+ and the e-
    have the same spectrum. The photons and the pairs together carry the
    energy of the pions, times cosh(dlnE / 2) for the photons of the decay
    into two photons (to 1e-4). With set_process_pion_dalitz_decay(False),
    a pi0 makes two photons and no pair."""

    def run(dalitz):
        a = new(off=PI0_ALONE, dt=1.0, pion_dalitz_decay=dalitz)
        Eh = a.get_egrid_had()
        pions = power_law(1.0, 1e12, 1e16)(Eh)
        a.set_injection_rate_pi0(pions)
        a.evolve_step()
        return a, pions

    a, pions = run(True)
    Eh, Eg, El = a.get_egrid_had(), a.get_egrid_photons(), a.get_egrid_lep()
    photons, el, po = a.get_photons(), a.get_electrons(), a.get_positrons()
    assert number(photons) / number(pions) == pytest.approx(
        2 - DALITZ_B, rel=SUM_RTOL
    )
    assert number(po) / number(pions) == pytest.approx(DALITZ_B, rel=SUM_RTOL)
    np.testing.assert_allclose(el, po, rtol=1e-12)
    carried = energy(photons, Eg) + energy(el + po, El)
    assert carried / energy(pions, Eh) == pytest.approx(
        np.cosh(DLNE / 2), rel=1e-4
    )
    off, _ = run(False)
    assert number(off.get_photons()) / number(pions) == pytest.approx(
        2.0, rel=1e-12
    )
    assert not off.get_electrons().any() and not off.get_positrons().any()


def test_dalitz_pairs_of_the_pp_photons(dalitz_tables):
    """The photons of the pp collisions come without their pi0. With the
    Dalitz decay, they stay as they are, and the code adds B / (2 - B) pairs
    per photon (the page). The e+ of a pair takes the share z of the energy
    of a photon, with the table of z (to SUM_RTOL, bin by bin). So the pairs
    carry B / (2 - B) of the energy of the photons. The tolerance is 2e-3,
    because the table holds the energy to 1.2e-3. The photons below the
    lepton grid make no pairs.

    In the scenario, the muons do not decay, so the pairs are the only e+-."""

    def run(dalitz):
        a = new(
            off=PI0_ALONE[1:] + PP_PIONS_ONLY,
            pp=True,
            dt=1.0,
            pion_dalitz_decay=dalitz,
        )
        a.set_pp_target_proton_density(1e6)
        a.set_current_densities_protons(line(1.0, 1e15)(a.get_egrid_had()))
        a.evolve_step()
        return a

    with_, without = run(True), run(False)
    Eg, El = with_.get_egrid_photons(), with_.get_egrid_lep()
    photons = without.get_photons()
    np.testing.assert_allclose(with_.get_photons(), photons, rtol=1e-12)
    assert not without.get_electrons().any()
    el, po = with_.get_electrons(), with_.get_positrons()
    np.testing.assert_allclose(el, po, rtol=1e-12)
    per_photon = DALITZ_B / (2 - DALITZ_B)
    shift = int(np.argmin(np.abs(Eg - El[0])))
    np.testing.assert_allclose(Eg[shift:], El, rtol=1e-12)
    Fz = dalitz_tables[2]
    above = photons[shift:]
    expect = per_photon * np.array(
        [Fz[: above.size - i] @ above[i:] for i in range(above.size)]
    )
    np.testing.assert_allclose(po[2:], expect[2:], rtol=SUM_RTOL, atol=1e-30)
    assert energy(el + po, El) == pytest.approx(
        per_photon * energy(photons, Eg), rel=2e-3
    )


# ------------------------------------ pi0-decay photons of pp collisions
# Kafexhiu et al. (2014, arXiv:1406.7369v2) fit the pi0-decay photons of pp
# collisions for four models, here in the order of set_pp_model_neutral_pions
# (0 to 3). The rows hold a_1 - a_5 of the pi0 multiplicity (their eq. 7 and
# Table IV), b_1 - b_3 of the peak value (eq. 12, Table VII) and lambda,
# alpha, beta, gamma of the shape (eq. 11, Table V). The rows of Geant 4 are
# those from 5 GeV (Tables IV and VII) and above 100 GeV (Table V).
KAF_MODELS = ("SIBYLL", "QGSJET", "Geant4", "Pythia8")
KAF_A = dict(
    SIBYLL=(5.436, 0.254, 0.072, 0.075, 0.166),
    QGSJET=(0.908, 0.0009, 6.089, 0.176, 0.448),
    Geant4=(0.728, 0.596, 0.491, 0.2503, 0.117),
    Pythia8=(0.652, 0.0016, 0.488, 0.1928, 0.483),
)
KAF_B = dict(
    SIBYLL=(10.77, 0.412, 0.01264),
    QGSJET=(13.16, 0.4419, 0.01439),
    Geant4=(9.13, 0.35, 9.7e-3),
    Pythia8=(9.06, 0.3795, 0.01105),
)
KAF_SHAPE = dict(
    SIBYLL=(3.55, 0.5, 3.6, 1.0),
    QGSJET=(3.55, 0.5, 4.5, 1.0),
    Geant4=(3.0, 0.5, 4.9, 1.0),
    Pythia8=(3.5, 0.5, 4.0, 1.0),
)
# Table V gives this shape of Geant 4 for 20 GeV < T_p <= 100 GeV.
KAF_GEANT4_TO_100_GEV = (3.0, 0.5, 4.2, 1.0)
# A model has fits of its own above this proton kinetic energy T_p [GeV]. Below
# it, it takes those of Geant 4.
KAF_FROM = dict(SIBYLL=100.0, QGSJET=100.0, Geant4=0.0, Pythia8=50.0)
KAF_CONST = load_derivation("mojo_constants").read(("C_LIGHT", "MILLIBARN"))


def kafexhiu_photons(model, Tp, Eg):
    """The fits are those of Kafexhiu et al. for Tp >= 5 GeV. Their eq. 1
    gives sigma_inel, their eq. 7 the pi0 per collision, and their eqs. 8 to
    12 the spectrum dsigma/dE_gamma [mb/GeV]."""
    mp, mpi = MASS_GEV["MASS_P"], MASS_GEV["MASS_PI0"]
    fits = model if Tp > KAF_FROM[model] else "Geant4"
    t_th = 2 * mpi + mpi**2 / (2 * mp)
    ln = np.log(Tp / t_th)
    inel = (30.7 - 0.96 * ln + 0.18 * ln**2) * (1 - (t_th / Tp) ** 1.9) ** 3
    a1, a2, a3, a4, a5 = KAF_A[fits]
    xi = (Tp - 3) / mp
    pions = (
        a1 * xi**a4 * (1 + np.exp(-a2 * xi**a5)) * (1 - np.exp(-a3 * xi**0.25))
    )
    b1, b2, b3 = KAF_B[fits]
    theta = Tp / mp
    a_max = b1 * theta**-b2 * np.exp(b3 * np.log(theta) ** 2) * inel * pions
    a_max /= mp
    s = 2 * mp * (Tp + 2 * mp)
    gamma_cm = (Tp + 2 * mp) / np.sqrt(s)
    e_cm = (s - 4 * mp**2 + mpi**2) / (2 * np.sqrt(s))
    p_cm = np.sqrt(e_cm**2 - mpi**2)
    gamma_pi = gamma_cm * (e_cm + p_cm * np.sqrt(1 - gamma_cm**-2)) / mpi
    e_max = mpi / 2 * gamma_pi * (1 + np.sqrt(1 - gamma_pi**-2))
    y, y_max = Eg + mpi**2 / (4 * Eg), e_max + mpi**2 / (4 * e_max)
    x = (y - mpi) / (y_max - mpi)
    if fits != "Geant4" or Tp > 100:
        lam, alpha, beta, gamma = KAF_SHAPE[fits]
    elif Tp > 20:
        lam, alpha, beta, gamma = KAF_GEANT4_TO_100_GEV
    else:
        # Table V and mu of their eq. 15 give Geant 4 for 4 GeV < T_p <= 20
        # GeV.
        q = (Tp - 1) / mp
        mu = 1.25 * q**1.25 * np.exp(-1.25 * q)
        lam, alpha, beta, gamma = 3.0, 1.0, 1.5 * mu + 4.95, mu + 1.5
    inside = (x >= 0) & (x < 1)
    x = np.where(inside, x, 0.0)
    shape = (1 - x**alpha) ** beta / (1 + x * y_max / (lam * mpi)) ** gamma
    return np.where(inside, a_max * shape, 0.0)


# The proton energies [eV] reach each set of fits. Below 50 GeV, all models
# take the shape of Geant 4 with mu (4 to 20 GeV) and its shape of 20 to 100
# GeV. From 50 to 100 GeV, Pythia 8 alone has fits of its own. Above 100 GeV,
# each model has its fits.
KAF_PROTONS = (11e9, 40e9, 75e9, 148e9, 1e12, 1e14, 1e15)


@pytest.mark.parametrize("model", KAF_MODELS)
def test_pp_photon_models_follow_kafexhiu_2014(model):
    """The pi0-decay photons of pp collisions that do not send their pi0 into
    the cascade (proton_proton/photons.mojo) are the spectrum of Kafexhiu et
    al. (2014). This holds for each model of set_pp_model_neutral_pions:
    SIBYLL, QGSJET, Geant 4 and Pythia 8. A model takes its own fits above
    the energy from which they apply (Tables IV, V and VII), and those of
    Geant 4 below. Protons from 10 GeV to 1 PeV make these photons to 1e-7
    in number and to 2e-5 in energy. The code computes the spectrum at
    photon energies of the hadron grid and maps it to the photon grid
    (GridMap of model/arrays.mojo). The map keeps the number of the photons.
    On the default grid, it raises their energy by 8e-6."""
    rate = float(KAF_CONST["MILLIBARN"] * KAF_CONST["C_LIGHT"])
    for e_proton in KAF_PROTONS:
        a = new(
            off=PI0_ALONE + GAS_PHOTONS,
            pp=True,
            dt=1.0,
            init=False,
            pp_emission_pi0_into_cascade=False,
            pion_dalitz_decay=False,
            eta=False,
            hyperons=False,
            kaons=False,
            charm=False,
            bottom=False,
        )
        a.set_pp_model_neutral_pions(KAF_MODELS.index(model))
        quiet(a.init_kernels)
        a.set_pp_target_proton_density(1e6)
        Eh = a.get_egrid_had()
        protons = line(1.0, e_proton)(Eh)
        (j,) = np.flatnonzero(protons)
        a.set_current_densities_protons(protons)
        a.evolve_step()
        photons = a.get_photons_pi0_decay_proton_proton()
        Eg = Eh[j] * np.exp(np.arange(-400, 1) * DLNE) / 1e9
        Tp = Eh[j] / 1e9 - MASS_GEV["MASS_P"]
        want = kafexhiu_photons(model, Tp, Eg) * Eg * rate * 1e6 * DLNE
        assert want[0] == want[-1] == 0 and want.max() > 0, e_proton
        assert number(photons) == pytest.approx(
            number(want), rel=1e-7, abs=0.0
        ), e_proton
        assert energy(photons, a.get_egrid_photons()) == pytest.approx(
            energy(want, 1e9 * Eg), rel=2e-5, abs=0.0
        ), e_proton


# ------------------------------------ neutrons: pp collisions
# The page (tests/literature_checks/pp_neutrons/README.md) gives the spectrum of
# the neutrons and the rates.
ppn = load_derivation("pp_neutrons")


@pytest.fixture(scope="module")
def pp_neutrons_exe(tmp_path_factory):
    return harness.build("pp_neutrons_mojo", tmp_path_factory.mktemp("harness"))


def test_pp_neutrons_against_na49(pp_neutrons_exe):
    """The neutrons into which the beam proton turns are those that NA49
    measured at 158 GeV/c (Anticic et al. 2009, Table 11), less those of the
    baryon pairs, with those of the hyperon decays. The line of the code is
    within the error of each point."""
    x_F, measured, error = ppn.proton_neutrons()
    code = harness.output(pp_neutrons_exe, "density", *x_F)
    np.testing.assert_allclose(code, ppn.density(x_F), rtol=1e-14)
    assert np.abs((code - measured) / error).max() < 1


def test_pp_neutron_kernel(pp_neutrons_exe):
    """Above the threshold of pp -> p n pi+, a collision makes 0.36 neutrons at
    each energy of the proton. The kernel keeps their number and their energy
    on the grid. Their share of the energy falls from 0.29 near the threshold
    to 0.155."""
    E, made, share = harness.output(pp_neutrons_exe, "kernel").reshape(-1, 3).T
    M = ppn.C
    s = 2 * M["MASS_P"] * (M["MASS_P"] + E)
    above = s > (M["MASS_P"] + M["MASS_N"] + M["MASS_PI"]) ** 2
    assert not made[~above].any() and 0 < np.sum(~above) < 5
    np.testing.assert_allclose(made[above], ppn.neutron_number(), rtol=1e-12)
    expected = [ppn.energy_share(v) for v in E[above]]
    np.testing.assert_allclose(share[above], expected, rtol=1e-10)


# The protons do not scatter the photons, which neutrons cannot do.
PP_ALONE = (
    PI0_ALONE
    + ("proton_compton",)
    + ("bremsstrahlung", "coulomb_losses")
    + GAS_PHOTONS
    + ("pion_decay", "neutron_decay", "kaon_decay", "charm_decay")
)
PP_PRODUCTS = (
    "get_pion_plus",
    "get_pion_minus",
    "get_photons",
    "get_kaon_plus",
    "get_kaon_minus",
    "get_D_zero",
    "get_Lambda_c_plus",
)
NUCLEONS = power_law(1.0, 1e12, 1e16)


def pp_box(protons=None, neutrons=None, dt=1e2, steps=1, off=(), **switches):
    a = new(off=PP_ALONE + off, pp=True, dt=dt, **switches)
    a.set_pp_target_proton_density(1e10)
    E = a.get_egrid_had()
    if protons:
        a.set_current_densities_protons(protons(E))
    if neutrons:
        a.set_current_densities_neutrons(neutrons(E))
    return evolve(a, steps)


def test_pp_neutrons_keep_the_baryons_and_the_energy():
    """A collision that turns a proton into a neutron changes no number of
    nucleons (to 1e-6). The nucleons lose the energy that the rate of
    get_t_proton_proton_proton gives to the products, whether or not they
    change into each other. This holds to 1e-3 in a step of 1e-3 of the loss
    time. Here, protons make all neutrons, so get_neutrons_proton_proton gives
    them all."""
    for switch in (True, False):
        a = pp_box(protons=NUCLEONS, pp_neutrons=switch)
        E = a.get_egrid_had()
        before, after = NUCLEONS(E), a.get_protons() + a.get_neutrons()
        assert number(after) == pytest.approx(number(before), rel=1e-6)
        assert a.get_neutrons().any() == switch
        np.testing.assert_array_equal(
            a.get_neutrons_proton_proton(), a.get_neutrons()
        )
        lost = energy(before, E) - energy(after, E)
        rate = energy(before / a.get_t_proton_proton_proton(), E)
        assert lost == pytest.approx(1e2 * rate, rel=1e-3), switch


def test_neutrons_collide_with_the_gas_as_the_protons():
    """By charge symmetry, a neutron becomes a proton as often as a proton
    becomes a neutron, with the same energy. So a source of neutrons evolves
    as one of protons, with the names exchanged, and its collisions make the
    same products. get_neutrons_proton_proton leaves out the neutrons that
    collide and stay neutrons. In AM3, neutrons do not collide."""
    p = pp_box(protons=NUCLEONS, steps=3)
    n = pp_box(neutrons=NUCLEONS, steps=3)
    np.testing.assert_array_equal(n.get_neutrons(), p.get_protons())
    np.testing.assert_array_equal(n.get_protons(), p.get_neutrons())
    np.testing.assert_array_equal(
        n.get_t_neutron_proton_proton(), p.get_t_proton_proton_proton()
    )
    for product in PP_PRODUCTS:
        made = getattr(p, product)()
        assert made.any(), product
        np.testing.assert_array_equal(getattr(n, product)(), made, product)
    back = number(n.get_neutrons_proton_proton())
    assert 0 < back < 1e-2 * number(n.get_neutrons())
    am3 = pp_box(neutrons=NUCLEONS, steps=3, pp_neutrons=False)
    np.testing.assert_array_equal(
        am3.get_neutrons(), NUCLEONS(am3.get_egrid_had())
    )
    assert not any(getattr(am3, product)().any() for product in PP_PRODUCTS)


# ------------------------------------ neutron decay
M_N_EV, TAU_N = MASS_EV["MASS_N"], TAU_S["TAU_N"]


@pytest.fixture(scope="module")
def neutron_decay_kernels(tmp_path_factory):
    return harness.neutron_decay_kernels(tmp_path_factory.mktemp("harness"))


def test_neutron_decay_kernels(neutron_decay_kernels):
    """Each decay makes one electron, one antineutrino and one proton. They
    carry the neutron's energy less what falls below the grids. These are the
    electrons below 0.511 MeV (the start of the lepton grid) and the
    antineutrinos below 306 eV. No weight is negative. For ultra-relativistic
    neutrons, the antineutrinos take 5.11e-4 of the energy
    (Lipari et al. 2007: 5.1e-4)."""
    K = neutron_decay_kernels
    Eh, El, En = K["Eh"], K["El"], K["En"]
    assert (
        K["Ke"].min() >= 0.0 and K["Knu"].min() >= 0.0 and K["ps0"].min() > 0.0
    )
    np.testing.assert_allclose(K["ps0"] + K["ps1"], 1.0, rtol=1e-14)
    r = np.concatenate([[np.exp(-DLNE)], Eh[:-1] / Eh[1:]])
    xp = K["ps0"] + K["ps1"] * r
    ne, nnu = K["Ke"].sum(0), K["Knu"].sum(0)
    assert np.all(ne <= 1 + 1e-14) and ne.min() > 1 - 2e-8
    assert np.all(nnu <= 1 + 1e-14) and nnu.min() > 1 - 2e-7
    e = (
        (K["Ke"] * El[:, None]).sum(0) / Eh
        + (K["Knu"] * En[:, None]).sum(0) / Eh
        + xp
    )
    np.testing.assert_allclose(e, 1.0, rtol=0, atol=1e-11)
    assert (K["Knu"][:, -1] * En).sum() / Eh[-1] == pytest.approx(
        5.1e-4, rel=0.01
    )


def neutron_box(n_of_E, **switches):
    a = new(
        off=(
            "escape",
            "electron_syn",
            "electron_compton",
            "annihilation",
            "ssa",
            "proton_syn",
            "proton_compton",
            "bethe_heitler",
            "photopion",
            "pp",
            "expansion",
            "adiabatic_cooling",
            "pair_annihilation",
            "triplet_pair_production",
            "kaons",
        ),
        dt=1.0,
        **switches,
    )
    n0 = n_of_E(a.get_egrid_had())
    a.set_current_densities_neutrons(n0)
    a.evolve_step()
    return a, n0


def test_neutron_decay_box():
    """Neutrons in a closed box decay at the rate 1/(gamma tau_n): one step
    removes n (1 - exp(-dt/(gamma tau_n))). As in AM3's decays, the products
    come from the evolved neutrons: one proton, electron and antineutrino per
    decay, with the neutron's energy, and no positron. The sums of the electrons
    are in Float32 (SUM_RTOL). The components equal them."""
    a, n0 = neutron_box(
        lambda E: np.where((E >= 1e11) & (E <= 1e14), 1e11 / E, 0.0)
    )
    E, Enu = a.get_egrid_had(), a.get_egrid_neutrinos()
    El = a.get_egrid_lep()
    t = a.get_t_neutron_decay()
    np.testing.assert_allclose(t, E / M_N_EV * TAU_N, rtol=1e-13)
    n = a.get_neutrons()
    np.testing.assert_allclose(n, n0 * np.exp(-1.0 / t), rtol=1e-12)
    decays = number(n / t)
    p, e, nu = (
        a.get_protons(),
        a.get_electrons(),
        a.get_electron_anti_neutrinos(),
    )
    assert number(p) == pytest.approx(decays, rel=1e-13, abs=0.0)
    assert number(e) == pytest.approx(decays, rel=SUM_RTOL, abs=0.0)
    # At most 1.5e-7 of the antineutrinos fall below the neutrino grid.
    assert number(nu) == pytest.approx(decays, rel=1e-6)
    # The electrons have less than 1e-3 of the energy.
    assert energy(p, E) + energy(e, El) + energy(nu, Enu) == pytest.approx(
        energy(n / t, E), rel=1e-3 * SUM_RTOL
    )
    assert not a.get_positrons().any()
    np.testing.assert_array_equal(a.get_electrons_neutron_decay(), e)
    np.testing.assert_array_equal(
        a.get_electron_anti_neutrinos_neutron_decay(), nu
    )


# ------------------------------------ kaons: photo-hadronic production
# The values below come from the kaon page
# (tests/literature_checks/kaons/README.md), as kaons/kaon_production.py reads
# it.
kaon_production = load_derivation("kaon_production")
KP, KM, KS, KL = range(4)
MPI_STEPS = kaon_production.readme_mpi_steps()
K0S = kaon_production.numeric_neutral()


@pytest.fixture(scope="module")
def kaon_channel_lines(tmp_path_factory):
    return harness.run(
        "pg_kaons_mojo", tmp_path_factory.mktemp("harness"), text=True
    )


@pytest.fixture(scope="module")
def kaon_channels(kaon_channel_lines):
    return np.array(
        [ln.split() for ln in kaon_channel_lines if not ln.startswith("pi")],
        dtype=float,
    )


def test_multi_pion_kaon_rows_follow_the_page(kaon_channels):
    """Each row of the kaon page's table of the multi-pion types (Kaons in
    multi-pion production) is a step of pg_kaon_channels with two channels.
    They are the low-energy part and the leading part, which has the larger
    chi. Both have the cross section of the type. Together they make the
    kaons of the row per interaction of a proton. The leading part holds the
    share h+ of the K+ and K0 and the share h- of the K- and anti-K0. Each
    part gives all its kaons one chi, the one of the table to its printed
    digits. From a neutron, a channel makes the isospin mirror: its K+ and K-
    are the K0 and anti-K0 of the proton, and its K0 and anti-K0 the proton's
    K+ and K-. A K0 or anti-K0 is half K0_S, half K0_L."""
    multi = kaon_channels[kaon_channels[:, -1] >= 0]
    table = kaon_production.L.table(kaon_production.MPI_TABLE)
    assert len(multi) == 2 * len(table) == 2 * len(MPI_STEPS)

    def close(a, b):
        return a == pytest.approx(b, rel=1e-12, abs=0.0)

    for (t, lo, hi), cells in zip(MPI_STEPS, table):
        name = cells[0]
        step = multi[
            (multi[:, -1] == t) & (multi[:, 0] == lo) & (multi[:, 1] == hi)
        ]
        low, lead = step[np.argsort(step[:, 2])]
        assert np.all(step[:, 18] == float(cells[1])), name
        kp, k0, km, k0b = (float(v) for v in cells[2].split(", "))
        h_kaons, h_antikaons = (float(v) for v in cells[4].split(", "))
        mp, mn = step[:, 10:14].sum(axis=0), step[:, 14:18].sum(axis=0)
        assert close(mp[KP], kp) and close(mn[KP], k0), name
        assert close(mp[KM], km) and close(mn[KM], k0b), name
        assert close(lead[10 + KP], h_kaons * kp), name
        assert close(lead[14 + KP], h_kaons * k0), name
        assert close(lead[10 + KM], h_antikaons * km), name
        assert close(lead[14 + KM], h_antikaons * k0b), name
        for part, printed in zip((low, lead), cells[5].split(", ")):
            assert np.all(part[2:10] == part[2]), name
            assert rounds_to(part[2], printed), name
            p, n = part[10:14], part[14:18]
            assert p[KS] == p[KL], name
            assert n[KS] == n[KL], name
            assert close(p[KS] + p[KL], n[KP] + n[KM]), name
            assert close(n[KS] + n[KL], p[KP] + p[KM]), name
        assert rounds_to(step[0, 18] * (mp[KP] + mn[KP]), cells[3]), name


def test_m4_kaon_rows_follow_the_data_at_20_gev(
    kaon_channel_lines, kaon_channels
):
    """The two steps of the multi-pion type M4 follow from the strange
    particles measured at 20 GeV (Abe et al. 1984 and 1985), as
    tests/support/measured/strange_20gev.py derives them. Each step stands for
    the photon energy at its middle in ln eps_r.

    The kaons per interaction lie on a line in ln eps_r. The line starts at
    the upper step of M3, with its two-body kaons, and ends at 20 GeV. The
    code has them to four decimals.

    The chi of the low part is a factor times that of the low-energy pions of
    M4. The code has the factor to two digits. It gives the K0_S of the step
    the mean chi of the measured distribution."""
    M3, M4 = 2, 3
    # The low and the leading pions of M1 to M7 take turns.
    pion_chi = [
        float(ln.split()[2]) for ln in kaon_channel_lines if ln.startswith("pi")
    ][2 * M4]

    def step(t, lo, hi):
        c = kaon_channels
        parts = c[(c[:, -1] == t) & (c[:, 0] == lo) & (c[:, 1] == hi)]
        low, lead = parts[np.argsort(parts[:, 2])]
        # The K+ and K- from a neutron are as many as the K0 and anti-K0 from
        # a proton.
        p, n = (low + lead)[10:14], (low + lead)[14:18]
        return low, lead, np.array([p[KP], n[KP], p[KM], n[KM]])

    lo, hi = [s[1:] for s in MPI_STEPS if s[0] == M3][-1]
    low, _, made = step(M3, lo, hi)
    two_body = [
        (
            c[0],
            c[1],
            c[18] * np.array([c[10 + KP], c[10 + KS] + c[10 + KL], 0, 0]),
        )
        for c in kaon_channels[kaon_channels[:, -1] < 0]
    ]
    start = low[18] * made + strange_20gev.ln_mean(two_body, lo, hi)
    e_start = np.sqrt(lo * hi)
    steps = [s[1:] for s in MPI_STEPS if s[0] == M4]
    assert len(steps) == 2
    for lo, hi in steps:
        low, lead, made = step(M4, lo, hi)
        e = np.sqrt(lo * hi)
        want = strange_20gev.trend(e, e_start, start) / low[18]
        np.testing.assert_allclose(
            made, np.round(want, 4), rtol=1e-12, atol=0.0, err_msg=f"{lo} GeV"
        )
        share = lead[10 + KS] / (low[10 + KS] + lead[10 + KS])
        mean, _ = strange_20gev.mean_chi(e)
        factor = (mean - share * lead[2]) / ((1.0 - share) * pion_chi)
        assert low[2] / pion_chi == pytest.approx(
            float(f"{factor:.2g}"), rel=1e-12, abs=0.0
        ), (lo, factor)


# ------------------------------------ kaons: pp collisions
MP = MASS_GEV["MASS_P"]


@pytest.fixture(scope="module")
def pp_kaons_exe(tmp_path_factory):
    return harness.build("pp_kaons_mojo", tmp_path_factory.mktemp("harness"))


def test_pp_kaons_multiplicity_fit(pp_kaons_exe):
    """Below E_t = 100 GeV, the code's kaons per collision follow the kaon
    page's fit to NA49's Table 11 (which kaons/kaon_production.py compares
    with NA49, pp.fit). They are zero up to each threshold and rise above
    it."""
    fit, f = kaon_production.readme_fit(), kaon_production.f_numeric()
    E = np.geomspace(2.0, 100.0, 80)
    got = harness.output(
        pp_kaons_exe, "fit", *[repr(float(e)) for e in E]
    ).reshape(-1, 3)
    s = 2 * MP**2 + 2 * MP * E
    for col, kind in enumerate(("K+", "K-", "K0S")):
        A, a, b, C, d, rth = fit[kind]
        above = s > rth**2
        np.testing.assert_allclose(
            got[above, col],
            f(A, a, b, C, d, s[above], rth**2),
            rtol=1e-12,
            err_msg=kind,
        )
        assert not got[~above, col].any(), kind
        assert np.all(np.diff(got[above, col]) > 0), kind


def test_pp_kaons_join_to_koers(pp_kaons_exe):
    """The test checks the factor on Koers et al.'s spectra (the page's c_K,
    "The kaon spectra"). The module kaons/kaon_production.py compares the
    spectra with Koers, Pe'er & Wijers 2006. The code's c_t is the page's:
    the fit over their kaons per collision at E_t (1.30, 0.97, 0.985). The
    code fades the factor with the page's formula. Its kernels make the fit's
    kaons per collision below E_t, c_K times Koers et al.'s from E_t to
    E_1 = 1 TeV, and Koers et al.'s from E_1 on."""
    fit, f = kaon_production.readme_fit(), kaon_production.f_numeric()
    c_k, e_t, e_1 = kaon_production.readme_fade()
    s_of = lambda E: 2 * MP**2 + 2 * MP * E
    kinds = ("K+", "K-", "K0S")
    c_t = harness.output(pp_kaons_exe, "ct")
    page = [
        float(f(*fit[k][:5], s_of(e_t), fit[k][5] ** 2))
        / kaon_production.kpw_multiplicity(k, e_t)
        for k in kinds
    ]
    np.testing.assert_allclose(c_t, page, rtol=1e-4)
    E = np.geomspace(e_t, 0.999 * e_1, 25)
    for c in c_t:
        np.testing.assert_allclose(
            harness.output(
                pp_kaons_exe,
                "fade",
                repr(float(c)),
                *[repr(float(e)) for e in E],
            ),
            c_k(c, E),
            rtol=1e-12,
        )
        assert np.all(
            harness.output(
                pp_kaons_exe, "fade", repr(float(c)), repr(e_1), repr(1e5)
            )
            == 1.0
        )
    rows = harness.output(pp_kaons_exe, "kernel").reshape(
        -1, 1 + 2 * len(kinds)
    )
    Ej = rows[:, 0]
    for col, (kind, c) in enumerate(zip(kinds, c_t)):
        n, bare = rows[:, 1 + 2 * col], rows[:, 2 + 2 * col]
        low = (Ej < e_t) & (n > 0)
        assert low.sum() > 10, kind
        A, a, b, C, d, rth = fit[kind]
        np.testing.assert_allclose(
            n[low],
            f(A, a, b, C, d, s_of(Ej[low]), rth**2),
            rtol=1e-12,
            err_msg=kind,
        )
        mid, top = (Ej >= e_t) & (Ej < e_1), Ej >= e_1
        np.testing.assert_allclose(
            n[mid] / bare[mid], c_k(c, Ej[mid]), rtol=1e-12, err_msg=kind
        )
        np.testing.assert_allclose(n[top], bare[top], rtol=1e-12, err_msg=kind)


# ------------------------------------ kaons: evolution
# The code's masses [GeV] and mean lives [s] are PDG 2026 for the kaons and
# AM3's for the charged pion.
M_K, TAU_K, M_PI = MASS_GEV["MASS_K"], TAU_S["TAU_K"], MASS_GEV["MASS_PI"]
M_K0, TAU_KS, TAU_KL = MASS_GEV["MASS_K0"], TAU_S["TAU_KS"], TAU_S["TAU_KL"]


def hadronic(kaons=True, off=(), pp_density=0.0, charm=False):
    """In 100 G, kaons matter in a photo-hadronic source. The charm hadrons
    are off by default, because their decays make kaons."""
    return hadronic_source(
        100.0,
        30,
        pp_density,
        off=off,
        pion_syn=True,
        muon_syn=True,
        kaons=kaons,
        charm=charm,
    )


@pytest.fixture(scope="module")
def kaon_runs():
    return {"on": hadronic(True)}


# ------------------------------------ eta mesons: photo-hadronic production
# The values below come from the eta page
# (tests/literature_checks/eta/README.md), as eta/eta_production.py reads it.
eta_production = load_derivation("eta_production")
rounds_to = load_derivation("verify").rounds_to
# The eta page's section is "Production in photo-hadronic interactions".
# The nucleons of this bin have 7.2e19 eV, so all their products land on the
# grids.
PG_ETA_J = 250
PG_ETA_COLS = {"pi+": 5, "pi-": 7, "pi0": 9, "gamma": 11}


@pytest.fixture(scope="module")
def pg_eta_exe(tmp_path_factory):
    return harness.build("pg_eta_mojo", tmp_path_factory.mktemp("harness"))


@pytest.fixture(scope="module")
def pg_eta_rows(pg_eta_exe):
    return harness.output(pg_eta_exe, "source", PG_ETA_J).reshape(-1, 13)


def page_pg_steps():
    H = eta_production
    steps = [tuple(map(float, r)) for r in H.readme_pg_steps()]
    for lo, hi, sigma, *parts in H.pg_types().values():
        steps += [(lo, hi, sigma * m, sigma * m, c, c) for m, c in parts]
    return steps


def test_pg_eta_source_and_products(pg_eta_rows):
    """Per nucleon of energy E on photons of the bin's energy eps, the code
    makes c sum_c sigma_c M_c f_c(y) eta per unit time. Here
    f_c = (min(4y^2, emax^2) - emin^2) / 4y^2 is the response of a step of
    constant cross section (the kaon page's section "Channels of constant
    cross section"). M_c is the number of eta per interaction. In the
    multi-pion types, the eta are 0.078 of the pi0 in number and 0.16 in energy
    (NA27, eta.pg_ratios). The energy of the eta is the mean chi E, weighted by
    sigma_c M_c f_c (eta.pg_chi, eta.pg_types, eta.pg_source). Below the first
    step (2y < 0.708 GeV), there are none. Per eta, their decays make the
    pi+-, pi0 and photons of the page's table (eta.products), with their
    energies: every product lands on its grid. The sums are in Float32
    (SUM_RTOL)."""
    H = eta_production
    k = load_derivation("mojo_constants").read(("C_LIGHT", "MICROBARN"))
    rate = DLNE**2 * float(k["C_LIGHT"]) * float(k["MICROBARN"])
    steps = np.array(page_pg_steps())
    lo, hi = steps[:, 0], steps[:, 1]
    P = H.products_per_eta()
    for nucleon in (0, 1):
        R = pg_eta_rows[pg_eta_rows[:, 0] == nucleon]
        y2 = R[:, 2][:, None]
        f = np.where(y2 >= lo, (np.minimum(y2**2, hi**2) - lo**2) / y2**2, 0)
        sig, chi = steps[:, 2 + nucleon], steps[:, 4 + nucleon]
        n, e = R[:, 3], R[:, 4]
        np.testing.assert_allclose(n, rate * f @ sig, rtol=SUM_RTOL, atol=0)
        np.testing.assert_allclose(e, rate * f @ (sig * chi), rtol=SUM_RTOL)
        assert not n[R[:, 2] < lo[0]].any()
        made = n > 0
        assert made.sum() > 400 and R[made, 2].min() < 0.72
        for q, col in PG_ETA_COLS.items():
            np.testing.assert_allclose(
                R[made, col] / n[made], P[q][0], rtol=SUM_RTOL
            )
            np.testing.assert_allclose(
                R[made, col + 1] / e[made], P[q][1], rtol=SUM_RTOL
            )


# ------------------------------------ eta mesons: pp collisions
# The eta page's section is "Production in pp collisions". The eta and hyperon
# tests of pp collisions share the harness pp_hyperons_mojo (for the default
# grids) and the reader of the pp harnesses.
HYP_PRODUCTS = ("pi+", "pi-", "pi0", "gamma")
E_T_HYP = 100.0


@pytest.fixture(scope="module")
def pp_hyperons_exe(tmp_path_factory):
    return harness.build("pp_hyperons_mojo", tmp_path_factory.mktemp("harness"))


def hyp_out(exe, mode, *values):
    return harness.output(exe, mode, *[repr(float(v)) for v in values])


@pytest.fixture(scope="module")
def hyp_grid(pp_hyperons_exe):
    head, had, pho = harness.output(pp_hyperons_exe, "grid", text=True)
    nh, nph, ind, dlnE = head.split()
    return (
        int(nh),
        int(nph),
        int(ind),
        float(dlnE),
        np.array(had.split(), float),
        np.array(pho.split(), float),
    )


@pytest.fixture(scope="module")
def pp_eta_exe(tmp_path_factory):
    return harness.build("pp_eta_mojo", tmp_path_factory.mktemp("harness"))


def test_pp_eta_spectrum_against_the_page(pp_eta_exe):
    """The code's F_eta is the eta page's: c_eta times eq. 13 of
    Kelner et al. (2006), with the c_eta of its table. The module
    eta/eta_production.py fits c_eta to NA27 (eta.fit) and compares the
    spectrum with other data (eta.validation). This holds from 1e2 to
    1e9 GeV, from x = m_eta / (2 E_p) to 1.2. F_eta is zero for
    x E_p <= m_eta, for x >= 1 and below x = 2.9e-9, where 0.55 + 0.028 ln x
    is negative. The limit of 5e-13 is for the point next to the threshold
    (x E_p = 1.00035 m_eta), because 1 - m_eta / (x E_p) cancels there. Its
    moments are the page's (trapezoids in ln x), and they round to the page's
    table of eta per collision."""
    H = eta_production
    F, c = H.F_numeric(), H.page_c()
    for E in (1e2, 1e3, 1e5, 1e7, 1e9):
        x = np.geomspace(0.5 * H.META / E, 1.2, 400)
        got, want = hyp_out(pp_eta_exe, "F", E, *x), F(x, E, c)
        made = want != 0
        assert made.sum() > 300 and not got[~made].any(), E
        np.testing.assert_allclose(got[made], want[made], rtol=5e-13)
    x = np.array([2.9e-9, 3.0e-9])
    assert list(hyp_out(pp_eta_exe, "F", 1e9, *x) > 0) == [False, True]
    (row,) = H.L.table(H.VALID_HEAD)
    E = [10.0 ** int(e) for e in H.re.findall(r"10\^(\d+)", H.VALID_HEAD)]
    got = hyp_out(pp_eta_exe, "moments", *E).reshape(-1, 2)
    want = np.array([H.moments(F, e, c) for e in E])
    np.testing.assert_allclose(got, want, rtol=1e-12)
    assert all(rounds_to(n, t) for n, t in zip(got[:, 0], row[1:])), got


def test_pp_eta_decay_products(pp_eta_exe, hyp_grid):
    """The code's products per eta on the grid, T_eta->q(x_k), hold the
    numbers and energies of the PDG 2026 modes of the eta (charm/pdg_charm.py,
    as eta.products takes them). Their numbers and energies round to the
    page's table. The pions and photons keep 0.9954 of the energy of the eta.
    The e+ e- pairs are not among the products."""
    H = eta_production
    dlnE = hyp_grid[3]
    D = harness.output(pp_eta_exe, "D").reshape(-1, len(HYP_PRODUCTS))
    x = np.exp(-np.arange(D.shape[0]) * dlnE)
    exact = H.products_per_eta()
    page = {H.NAMES[r[0]]: r[1:] for r in H.L.table(H.PROD_HEAD)}
    for q, name in enumerate(HYP_PRODUCTS):
        n, e = dlnE * D[:, q].sum(), dlnE * np.sum(D[:, q] * x)
        assert n == pytest.approx(exact[name][0], rel=1e-12), name
        assert e == pytest.approx(exact[name][1], rel=1e-5), name
        assert rounds_to(n, page[name][0]) and rounds_to(e, page[name][1])
    kept = dlnE * np.sum(D * x[:, None])
    (text,) = H.find(
        r"The pions and photons carry (\d\.\d+) of the energy",
        r"The pions and photons carry",
    )
    assert rounds_to(kept, text), kept


def eta_yields(exe, grid):
    """This follows the page's Y_lj (the hyperon page's "On the grid", with
    F_eta for F_Y)."""
    H = eta_production
    nh, _, _, dlnE, Eh, _ = grid
    F, c = H.F_numeric(), H.page_c()
    nt, et = hyp_out(exe, "moments", E_T_HYP)
    K_eta = et * E_T_HYP / nt / (E_T_HYP - H.MP)
    n_tilde = H.n_tilde_numeric()
    a_eta, b_eta = H.readme_exponents()
    Y = np.zeros((nh, nh))
    for j, E in enumerate(Eh):
        if E >= E_T_HYP:
            Y[j, :j] = dlnE * F(Eh[:j] / E, E, c) * Eh[:j] / E
            continue
        n = float(n_tilde(E, a_eta, b_eta, nt))
        E_eta = max(
            K_eta * (E - H.MP), np.sqrt((E + H.MP) / (2 * H.MP)) * H.META
        )
        l = int(np.floor(np.log(E_eta) / dlnE))
        if n > 0 and 0 <= l < nh - 1:
            w = (E_eta - Eh[l]) / (Eh[l + 1] - Eh[l])
            Y[j, l], Y[j, l + 1] = (1 - w) * n, w * n
    return Y


def test_pp_eta_kernels(pp_eta_exe, hyp_grid):
    """The code's kernels are those of the page (eta.kappa and the hyperon
    page's hyp.grid): K^q_ij = c sigma_inel sum_l Y_lj T_eta->q(E_i / E_l),
    the photons on their own grid. Their eta per collision and the fraction
    of E_j that they carry are those of Y_lj. The kernels give
    sigma_inel kappa_eta = (dlnE / c) sum_q sum_i K^q_ij E_i / E_j, over the
    bins that the solver keeps. These are the pi+- from hadron bin 2 on, and
    the pi0 and the photons from bin 0 on.

    Where the solver keeps all products (1e4 to 3e11 GeV), kappa_eta is
    0.9954 of the fraction of E_j in the eta (the page's table). Below this
    range, pions fall below bin 2 or below the grid. Above it, photons fall
    above the top of their grid (2.6e11 GeV). The code neither makes nor
    loses these products. Across E_t, kappa_eta changes by less than 4 %. The
    sums of a step are in Float32 (SUM_RTOL)."""
    H = eta_production
    exe = pp_eta_exe
    nh, nph, ind, dlnE, Eh, Eph = hyp_grid
    Y = eta_yields(exe, hyp_grid)
    rows = harness.output(exe, "kernel").reshape(-1, 5)
    Ej, csig, n_E, e_E, sig_kappa = rows.T
    assert np.array_equal(Ej, Eh)
    np.testing.assert_allclose(n_E, Y.sum(1), rtol=1e-12, atol=0)
    np.testing.assert_allclose(e_E, Y @ Eh / Eh, rtol=1e-12, atol=0)
    c = float(load_derivation("mojo_constants").read(("C_LIGHT",))["C_LIGHT"])
    D = harness.output(exe, "D").reshape(-1, len(HYP_PRODUCTS))
    K = D.shape[0] - 1
    js = [int(np.argmin(np.abs(Eh - E))) for E in (3, 20, 99, 120, 1e3, 1e9)]
    columns = harness.output(exe, "column", *js).reshape(-1)
    at = 0
    for j in js:
        kept = 0.0
        for q in range(len(HYP_PRODUCTS)):
            rows_q, off = (nph, ind) if q == 3 else (nh, 0)
            got = columns[at : at + rows_q]
            at += rows_q
            k = np.arange(nh)[None, :] + off - np.arange(rows_q)[:, None]
            Dk = np.where((k >= 0) & (k <= K), D[np.clip(k, 0, K), q], 0.0)
            want = csig[j] * Dk @ Y[j]
            np.testing.assert_allclose(
                got, want, rtol=SUM_RTOL, atol=1e-12 * want.max(), err_msg=j
            )
            E_i = Eph if q == 3 else Eh
            low = 2 if q < 2 else 0
            kept += dlnE / c * np.sum(want[low:] * E_i[low:]) / Eh[j]
        assert sig_kappa[j] == pytest.approx(kept, rel=SUM_RTOL, abs=0.0), Eh[j]
    P = H.products_per_eta()
    share_kept = sum(e for k, (_, e) in P.items() if k in H.KEPT)
    made = e_E > 0
    assert not made[H.s_of(Eh) <= H.s_threshold()].any()
    kappa = np.zeros(nh)
    kappa[made] = sig_kappa[made] / (csig[made] / c)
    share = kappa[made] / e_E[made]
    assert np.all(share <= share_kept * (1 + SUM_RTOL))
    mid = (Eh[made] >= 1e4) & (Eh[made] <= 3e11)
    np.testing.assert_allclose(share[mid], share_kept, rtol=3e-4)
    up = np.flatnonzero(Eh >= E_T_HYP)[0]
    assert abs(kappa[up] / kappa[up - 1] - 1) < 0.04, kappa[up - 1 : up + 1]


def test_pp_eta_in_a_source():
    """In the pp-dominated source (setups.pp_source), the eta's pi+ and pi-
    join the pp pions, as many of each. By default, the pp pi0-decay photons
    do not take the eta's pi0 and photons: they change by less than 1e-3,
    through the protons only. With the pp pi0 in the cascade, they take them,
    and their energy grows by 10-14 %. The protons lose the energy of the
    products in both modes. Their pp loss time is 4-5.5 % shorter from
    100 GeV on, and it changes smoothly across 100 GeV. Up to 5.3 GeV, the eta
    change nothing: below the threshold (2.19 GeV), the collisions make none,
    and above it they lie below the hadron grid (1 GeV). The pions of protons
    below 11 GeV (set_process_pp_low_energy) are off, so that the pp pions
    are AM3's, as many pi+ as pi-."""
    without = dict(
        pp_low_energy=False, kaons=False, hyperons=False, charm=False
    )
    off = pp_source(eta=False, **without)
    Eph = off.get_egrid_photons()
    t_off, pip_off, pim_off, gam_off = (
        off.get_t_proton_proton_proton(),
        off.get_pion_plus_proton_proton(),
        off.get_pion_minus_proton_proton(),
        off.get_photons_pi0_decay_proton_proton(),
    )
    on = pp_source(**without)
    E = on.get_egrid_had()
    t_on, pip, pim, gam = (
        on.get_t_proton_proton_proton(),
        on.get_pion_plus_proton_proton(),
        on.get_pion_minus_proton_proton(),
        on.get_photons_pi0_decay_proton_proton(),
    )
    np.testing.assert_array_equal(pip_off, pim_off)
    np.testing.assert_allclose(pip, pim, rtol=1e-12, atol=0)
    assert energy(pip, E) > 1.001 * energy(pip_off, E)
    assert energy(gam, Eph) == pytest.approx(energy(gam_off, Eph), rel=1e-3)
    r = t_off / t_on
    fin = np.isfinite(r) & (t_on < 1e199)
    assert np.all(r[fin & (E < 5.3e9)] == 1.0)
    assert np.all(r[fin & (E > 5.4e9)] > 1.0)
    high = fin & (E >= 1e11)
    assert high.sum() > 50
    assert np.all((r[high] > 1.04) & (r[high] < 1.055)), r[high]
    up = np.flatnonzero(high)[0]
    assert abs(r[up] - r[up - 1]) < 0.1 * (r[up - 1] - 1), r[up - 1 : up + 1]
    cascade = dict(pp_emission_pi0_into_cascade=True, **without)
    gam_off = pp_source(
        eta=False, **cascade
    ).get_photons_pi0_decay_proton_proton()
    gam = pp_source(**cascade).get_photons_pi0_decay_proton_proton()
    grow = energy(gam, Eph) / energy(gam_off, Eph) - 1
    assert 0.10 < grow < 0.14, grow


# ------------------------------------ hyperons: photo-hadronic production


# ------------------------------------ hyperons: pp collisions
# The values below come from the hyperon page
# (tests/literature_checks/hyperons/README.md), as
# hyperons/hyperon_production.py reads it.
hyperon_production = load_derivation("hyperon_production")
# The order is that of the harness's shares.
HYPERONS = ("Lambda", "Sigma+", "Sigma0", "Sigma-", "Xi0", "Xi-")


def test_pp_hyperons_spectrum_against_the_page(pp_hyperons_exe):
    """The code's F_Y is the hyperon page's (to rounding), with the parameters
    of its table. The module hyperons/hyperon_production.py fits them to the
    data (hyp.fit) and compares the spectrum with other data
    (hyp.validation). This holds from 1e2 to 1e9 GeV, from x = m_Lambda / E_p
    to 1. F_Y is zero below and at x >= 1. Its moments are the page's
    (trapezoids in ln x), and they round to the page's table of
    Lambda + Sigma0 per collision."""
    H = hyperon_production
    F, p = H.F_numeric(), H.page_params()
    for E in (1e2, 1e3, 1e5, 1e7, 1e9):
        x = np.geomspace(0.5 * H.ML / E, 1.2, 400)
        got, want = hyp_out(pp_hyperons_exe, "F", E, *x), F(x, E, p)
        made = want != 0
        assert made.sum() > 300 and not got[~made].any(), E
        np.testing.assert_allclose(got[made], want[made], rtol=1e-13)
    (row,) = H.L.table(H.VALID_HEAD)
    E = [10.0 ** int(e) for e in H.re.findall(r"10\^(\d+)", H.VALID_HEAD)]
    got = hyp_out(pp_hyperons_exe, "moments", *E).reshape(-1, 2)
    want = np.array([H.moments(F, e, p) for e in E])
    np.testing.assert_allclose(got, want, rtol=1e-12)
    assert all(rounds_to(n, t) for n, t in zip(got[:, 0], row[1:])), got


def test_pp_hyperons_decay_products(pp_hyperons_exe, hyp_grid):
    """The code's products per Lambda + Sigma0 on the grid are
    D_q(x_k) = sum_y f_y T_y->q(x_k), with the code's shares f_y. They hold
    the numbers and energies of the PDG 2026 modes of the six hyperons
    (charm/pdg_charm.py, as hyp.products takes them). Their numbers and
    energies round to the page's table. The pions and photons keep 0.304 of
    the energy of the Lambda + Sigma0. The nucleons and the e+ e- pairs are
    not among the products."""
    H = hyperon_production
    dlnE = hyp_grid[3]
    D = harness.output(pp_hyperons_exe, "D").reshape(-1, len(HYP_PRODUCTS))
    x = np.exp(-np.arange(D.shape[0]) * dlnE)
    shares = dict(zip(HYPERONS, hyp_out(pp_hyperons_exe, "shares")))
    exact = H.per_lambda_sigma0({y: float(v) for y, v in shares.items()})
    page = {H.NAMES[r[0]]: r[1:] for r in H.L.table(H.PROD_HEAD)}
    for q, name in enumerate(HYP_PRODUCTS):
        n, e = dlnE * D[:, q].sum(), dlnE * np.sum(D[:, q] * x)
        assert n == pytest.approx(float(exact[name][0]), rel=1e-12), name
        assert e == pytest.approx(float(exact[name][1]), rel=1e-5), name
        assert rounds_to(n, page[name][0]) and rounds_to(e, page[name][1])
    kept = dlnE * np.sum(D * x[:, None])
    (text,) = H.re.search(
        r"The pions and photons carry (\d+\.\d+) of it",
        H.L.line(r"The energies add up to "),
    ).groups()
    assert rounds_to(kept, text), kept


def hyperon_yields(exe, grid):
    """This follows the page's Y_lj ("On the grid")."""
    H = hyperon_production
    nh, _, _, dlnE, Eh, _ = grid
    F, p = H.F_numeric(), H.page_params()
    nt, et = hyp_out(exe, "moments", E_T_HYP)
    K_Y = et * E_T_HYP / nt / (E_T_HYP - H.MP)
    n_tilde = H.n_tilde_numeric()
    a_y, b_y = H.readme_exponents()
    Y = np.zeros((nh, nh))
    for j, E in enumerate(Eh):
        if E >= E_T_HYP:
            Y[j, :j] = dlnE * F(Eh[:j] / E, E, p) * Eh[:j] / E
            continue
        n = float(n_tilde(E, a_y, b_y, nt))
        E_Y = max(K_Y * (E - H.MP), np.sqrt((E + H.MP) / (2 * H.MP)) * H.ML)
        l = int(np.floor(np.log(E_Y) / dlnE))
        if n > 0 and 0 <= l < nh - 1:
            w = (E_Y - Eh[l]) / (Eh[l + 1] - Eh[l])
            Y[j, l], Y[j, l + 1] = (1 - w) * n, w * n
    return Y


def test_pp_hyperons_kernels(pp_hyperons_exe, hyp_grid):
    """The code's kernels are those of the page (hyp.grid, hyp.kappa):
    K^q_ij = c sigma_inel sum_l Y_lj D_q(E_i / E_l), the photons on their own
    grid. Their Lambda + Sigma0 per collision and the fraction of E_j that
    they carry are those of Y_lj. The kernels give
    sigma_inel kappa_Y = (dlnE / c) sum_q sum_i K^q_ij E_i / E_j, over the
    bins that the solver keeps. These are the pi+- from hadron bin 2 on, and
    the pi0 and the photons from bin 0 on.

    Where the solver keeps all products (1e4 to 1e12 GeV), kappa_Y is 0.304
    of the fraction of E_j in the Lambda + Sigma0 (the page's table). Below
    this range, pions fall below bin 2. Above it, photons of the Sigma0 fall
    above the top of their grid (2.6e11 GeV). The code neither makes nor
    loses these products. Across E_t, kappa_Y changes by less than 4 %.
    (Above E_t, the hyperons near their threshold make pions below bin 2.
    Below E_t, all of them have the mean energy.) The sums of a step are in
    Float32 (SUM_RTOL)."""
    exe = pp_hyperons_exe
    nh, nph, ind, dlnE, Eh, Eph = hyp_grid
    Y = hyperon_yields(exe, hyp_grid)
    rows = harness.output(exe, "kernel").reshape(-1, 5)
    Ej, csig, n_Y, e_Y, sig_kappa = rows.T
    assert np.array_equal(Ej, Eh)
    np.testing.assert_allclose(n_Y, Y.sum(1), rtol=1e-12, atol=0)
    np.testing.assert_allclose(e_Y, Y @ Eh / Eh, rtol=1e-12, atol=0)
    c = float(load_derivation("mojo_constants").read(("C_LIGHT",))["C_LIGHT"])
    D = harness.output(exe, "D").reshape(-1, len(HYP_PRODUCTS))
    K = D.shape[0] - 1
    js = [int(np.argmin(np.abs(Eh - E))) for E in (5, 20, 99, 120, 1e3, 1e9)]
    columns = harness.output(exe, "column", *js).reshape(-1)
    at = 0
    for j in js:
        kept = 0.0
        for q in range(len(HYP_PRODUCTS)):
            rows_q, off = (nph, ind) if q == 3 else (nh, 0)
            got = columns[at : at + rows_q]
            at += rows_q
            k = np.arange(nh)[None, :] + off - np.arange(rows_q)[:, None]
            Dk = np.where((k >= 0) & (k <= K), D[np.clip(k, 0, K), q], 0.0)
            want = csig[j] * Dk @ Y[j]
            np.testing.assert_allclose(
                got, want, rtol=SUM_RTOL, atol=1e-12 * want.max(), err_msg=j
            )
            E_i = Eph if q == 3 else Eh
            low = 2 if q < 2 else 0
            kept += dlnE / c * np.sum(want[low:] * E_i[low:]) / Eh[j]
        assert sig_kappa[j] == pytest.approx(kept, rel=SUM_RTOL, abs=0.0), Eh[j]
    made = e_Y > 0
    kappa = np.zeros(nh)
    kappa[made] = sig_kappa[made] / (csig[made] / c)
    share = kappa[made] / e_Y[made]
    assert np.all(share <= 0.3043 * (1 + 1e-3))
    mid = (Eh[made] >= 1e4) & (Eh[made] <= 1e12)
    np.testing.assert_allclose(share[mid], 0.3043, rtol=1e-3)
    up = np.flatnonzero(Eh >= E_T_HYP)[0]
    assert abs(kappa[up] / kappa[up - 1] - 1) < 0.04, kappa[up - 1 : up + 1]


def test_pp_hyperons_in_a_source():
    """In the pp-dominated source (setups.pp_source), the hyperons' pions join
    the pp pions. Their pi0 and photons join the pp pi0-decay photons, and
    their neutrinos join the pp neutrinos. When the pp pi0 stay out of the
    cascade (the default, as here), their pi0 still join the pp pi0-decay
    photons. So the photon components (setups.PHOTON_COMPONENTS) add up to
    the photons (to SUM_RTOL). The decays make more pi- than pi+ (the pp
    collisions of AM3 make as many of each). The protons lose the energy of
    these products. Their pp loss time is 1.5-3 % shorter from 100 GeV on, and
    it changes smoothly across 100 GeV. Below the threshold (2.52 GeV), the
    hyperons change nothing. The pions of protons below 11 GeV
    (set_process_pp_low_energy) are off, so that the pp pions are AM3's."""
    off = pp_source(
        pp_low_energy=False, kaons=False, hyperons=False, charm=False
    )
    t_off, pions_off = (
        off.get_t_proton_proton_proton(),
        (
            off.get_pion_plus_proton_proton(),
            off.get_pion_minus_proton_proton(),
        ),
    )
    on = pp_source(pp_low_energy=False, kaons=False, charm=False)
    t_on = on.get_t_proton_proton_proton()
    pip, pim = (
        on.get_pion_plus_proton_proton(),
        on.get_pion_minus_proton_proton(),
    )
    np.testing.assert_array_equal(pions_off[0], pions_off[1])
    assert np.sum(pim - pions_off[1]) > np.sum(pip - pions_off[0]) > 0
    np.testing.assert_allclose(
        sum(np.asarray(getattr(on, g)()) for g in PHOTON_COMPONENTS),
        on.get_photons_except_injected(),
        rtol=SUM_RTOL,
        atol=0,
    )
    E = on.get_egrid_had()
    for g, grid in (
        ("get_photons_pi0_decay_proton_proton", on.get_egrid_photons()),
        ("get_muon_neutrinos_proton_proton", on.get_egrid_neutrinos()),
    ):
        assert energy(getattr(on, g)(), grid) > energy(getattr(off, g)(), grid)
    r = t_off / t_on
    fin = np.isfinite(r) & (t_on < 1e199)
    assert np.all(r[fin & (E < 2.5e9)] == 1.0)
    assert np.all(r[fin] >= 1.0)
    high = fin & (E >= 1e11)
    assert high.sum() > 50
    assert np.all((r[high] > 1.015) & (r[high] < 1.03)), r[high]
    up = np.flatnonzero(fin & (E >= 1e11))[0]
    assert abs(r[up] - r[up - 1]) < 0.1 * (r[up - 1] - 1), r[up - 1 : up + 1]


# ------------------------------------ charm hadrons: photo-hadronic production
# The values below come from the charm page
# (tests/literature_checks/charm/README.md), as charm/charm_production.py reads
# it. The module charm_production.py derives its step table ("Production in
# photo-hadronic interactions") from the measured data (cp.*).
charm_production = load_derivation("charm_production")
CHARM_STEPS = charm_production.readme_charm_steps()
FRAC = charm_production.readme_fractions()
PP_FRAC = {
    h: float(f) for h, f in charm_production.readme_pp_fractions().items()
}
# The order is that of the harness's columns.
STEP_SPECIES = ["D+", "D-", "D0", "anti-D0", "Ds+", "Ds-", "Lc+", "anti-Lc-"]
KIND = {s: STEP_SPECIES[i - i % 2] for i, s in enumerate(STEP_SPECIES)}
DM, AD0, LC = (STEP_SPECIES.index(s) for s in ("D-", "anti-D0", "Lc+"))
# Hümmer et al. (2010, Table 6) give the cross section of the multi-pion
# types M3-M7 [mubarn].
TYPE_SIGMA = 120.0


@pytest.fixture(scope="module")
def charm_steps(tmp_path_factory):
    out = []
    for ln in harness.run(
        "pg_charm_mojo", tmp_path_factory.mktemp("harness"), text=True
    ):
        w = ln.split()
        if w[0] == "step":
            out.append((*map(float, w[1:4]), int(w[4]), []))
        else:
            v = np.array(w[1:], dtype=float)
            out[-1][4].append(dict(chi=v[0:8], mp=v[8:16], mn=v[16:24]))
    return out


def classify(parts):
    roles = {}
    for p in parts:
        nz = [
            STEP_SPECIES[s]
            for s in range(8)
            if p["mp"][s] > 0 or p["mn"][s] > 0
        ]
        if nz == ["Lc+"]:
            roles["assoc_Lc"] = p
        elif set(nz) <= {"D-", "anti-D0"}:
            roles["assoc_D"] = p
        elif "nucleon" not in roles and "photon" in roles:
            roles["nucleon"] = p
        else:
            roles.setdefault("photon", p)
    return roles


def test_charm_steps_against_the_readme(charm_steps):
    """The code's steps are those of the charm page's table. Each step lies
    inside its multi-pion type, with the type's cross section, and makes R
    charm pairs per interaction. Of these pairs, a share h_a comes with an
    associated Lambda_c+ (R h_a per interaction, at most 4e-4). A share h_N
    is on the nucleon side, and the rest is on the photon side. The photon
    and nucleon sides fragment with the page's fractions, particles and
    antiparticles alike, at its energy fractions. The associated anti-D has
    its own energy fraction, and the Lambda_c+ has the type's nucleon
    fraction."""
    assert len(charm_steps) == len(CHARM_STEPS)
    worst = 0.0
    for (emin, emax, sigma, t, parts), row in zip(charm_steps, CHARM_STEPS):
        where = f"{row['eps_min']}-{row['eps_max']} GeV"
        assert (emin, emax, t) == (row["eps_min"], row["eps_max"], row["t"]), (
            where
        )
        assert sigma == TYPE_SIGMA, where
        R, ha, hN = row["R"], row["h_a"], row["h_N"]
        pairs = sum(p["mp"].sum() for p in parts) / 2
        assert pairs == pytest.approx(R, rel=1e-12, abs=0.0), where
        roles = classify(parts)
        if "assoc_Lc" in roles:
            worst = max(worst, roles["assoc_Lc"]["mp"].sum())
        for side, share in {"photon": 1 - ha - hN, "nucleon": hN}.items():
            if share == 0:
                assert side not in roles, (where, side)
                continue
            p = roles[side]
            for s, name in enumerate(STEP_SPECIES):
                for m in (p["mp"], p["mn"]):
                    assert m[s] == pytest.approx(
                        R * share * FRAC[KIND[name]], rel=1e-12, abs=0.0
                    ), (where, side, name)
        if "photon" in roles:
            chi = roles["photon"]["chi"]
            want = {
                "D+": row["chi_D"],
                "D0": row["chi_D"],
                "Ds+": row["chi_Ds"],
                "Lc+": row["chi_Lc"],
            }
            for s, name in enumerate(STEP_SPECIES):
                assert chi[s] == pytest.approx(
                    want[KIND[name]], rel=1e-12, abs=0.0
                ), (where, name)
        if hN > 0:
            assert np.allclose(
                roles["nucleon"]["chi"], row["chi_N"], rtol=1e-12, atol=0.0
            ), where
        if ha > 0:
            lc, ad = roles["assoc_Lc"], roles["assoc_D"]
            assert lc["mp"][LC] == pytest.approx(R * ha, rel=1e-12, abs=0.0), (
                where
            )
            assert ad["mp"].sum() == pytest.approx(
                R * ha, rel=1e-12, abs=0.0
            ), where
            d0 = FRAC["D0"] / (FRAC["D0"] + FRAC["D+"])
            assert ad["mp"][AD0] == pytest.approx(
                R * ha * d0, rel=1e-12, abs=0.0
            ), where
            for s in (AD0, DM):
                assert ad["chi"][s] == pytest.approx(
                    row["chi_aD"], rel=1e-12, abs=0.0
                ), where
            # The nucleon fraction of the types M4-M7 is 0.51-0.56.
            assert 0.5 < lc["chi"][LC] < 0.6, where
    assert 0 < worst < 4e-4, worst


def test_photo_hadronic_products_keep_the_charge_and_the_energy(tmp_path):
    """The kaons, the eta and the charm hadrons of photo-hadronic interactions,
    with the pions that they replace, carry no net charge. Per nucleon that
    interacts, the products carry the charge that they carry without them. An
    interaction makes up to 12 charged pions, so their sums in Float32 give the
    charge to 4e-6. This holds at every photon energy of every two-body step and
    multi-pion type, for protons and neutrons. Their nucleons are as without
    them, where a nucleon that a two-body kaon step turns into the other type
    counts as lost and made.

    The products of the multi-pion types also keep the energy. Only the
    two-body steps add some, which the nucleons do not lose. They end at 5 GeV,
    so above it their rate, and this energy, falls as 1/eps_r^2.

    The code once scaled all pions of a type by one energy share, and a
    two-body K+ came without the pi- of the decay of its hyperon. This gave
    up to +0.03 charges per proton interaction and +0.07 per neutron
    interaction."""
    exe = harness.build("pg_budget_mojo", tmp_path)
    # The nucleons have 7.2e19 eV, so all their products land on the grid.
    on = harness.output(exe, 250, 1, 1, 1).reshape(-1, 7)
    off = harness.output(exe, 250, 0, 0, 0).reshape(-1, 7)
    assert np.array_equal(on[:, [0, 1, 2, 6]], off[:, [0, 1, 2, 6]])
    # The photon energies go from below the first two-body step to beyond M7.
    assert on[:, 2].min() < 0.91 and on[:, 2].max() > 5e6
    for nucleon in (0, 1):
        mine = on[:, 0] == nucleon
        assert mine.sum() > 300
        for col in (3, 4):
            np.testing.assert_allclose(
                on[mine, col], off[mine, col], rtol=0.0, atol=12 * SUM_RTOL
            )
        above = mine & (on[:, 2] > 5.0)
        added = on[above, 5] - off[above, 5]
        assert above.sum() > 200 and added[0] > 1e-3
        falls = 1 / (on[above, 6] * on[above, 2] ** 2)
        np.testing.assert_allclose(
            added, added[0] * falls / falls[0], rtol=0.0, atol=SUM_RTOL
        )


# ------------------------------------ charm hadrons: pp collisions
# The charm page's section is "Production in pp collisions". The module
# charm_production.py derives its parameters, table and extensions (cpp.*).
PP = charm_production.readme_pp_charm()
CHARM_PAIRS = ["D+", "D0", "Ds+", "Lc+"]
MUB = 1e-30
SUB = 4  # (the code's CPP_SUB)


@pytest.fixture(scope="module")
def pp_charm_exe(tmp_path_factory):
    return harness.build("pp_charm_mojo", tmp_path_factory.mktemp("harness"))


@pytest.fixture(scope="module", params=["average", "pp"])
def pp_charm_kernel(request, pp_charm_exe):
    choice, fractions = {
        "average": ((), FRAC),
        "pp": (("pp",), PP_FRAC),
    }[request.param]
    kernel = harness.output(pp_charm_exe, "kernel", *choice)
    return kernel.reshape(-1, 2 + 2 * len(CHARM_PAIRS)), fractions


def pp_charm_sigma(exe, *E, mode="sigma"):
    return harness.output(exe, mode, *[repr(float(e)) for e in E])


def pp_charm_shape(exe, E):
    g = harness.output(exe, "shape", repr(DLNE / SUB), repr(float(E)))
    return np.exp(-np.arange(g.size) * DLNE / SUB), g


def test_pp_charm_spectrum_against_nlo(pp_charm_exe):
    """The spectrum x dsigma/dx of a charm quark is within 15 % everywhere (6 %
    rms) of the NLO spectra that the fit used. This holds at 1e3, 1e6 and
    1e9 GeV, 0.01 <= x <= 0.5. The spectra are Bhattacharya et al. 2015,
    Fig. 2, at the level of their 2016 replot (R_BERSS = 0.697, in
    tests/support/measured/charm_pp.py)."""
    for E in (1e3, 1e6, 1e9):
        x, g = pp_charm_shape(pp_charm_exe, E)
        pts = np.array(charm_pp.BERSS15_FIG2[E])
        sel = (pts[:, 0] >= 0.01) & (pts[:, 0] <= 0.5)
        xd, ydata = pts[sel, 0], 0.697 * pts[sel, 1] * 1e-6 * pts[sel, 0]
        model = (
            np.exp(
                np.interp(
                    -np.log(xd),
                    -np.log(x[1:]),
                    np.log(np.maximum(g[1:], 1e-300)),
                )
            )
            * pp_charm_sigma(pp_charm_exe, E)[0]
            / MUB
        )
        r = np.log(model / ydata)
        assert (
            np.max(np.abs(np.expm1(r))) < 0.15 and np.sqrt(np.mean(r**2)) < 0.06
        ), (E, np.max(np.abs(r)))


def test_pp_charm_kernel_numbers_and_energy(pp_charm_kernel, pp_charm_exe):
    """Each pair's kernel makes f_h sigma_cc hadrons (and as many
    antiparticles). This holds exactly below E_t = 1 TeV (one energy per
    proton energy). Above E_t, it holds within 1.5 % (the code leaves out the
    hadrons below their own mass). Above E_top = 1e11 GeV, their number per
    inelastic collision stays at its value there. Their mean energy fraction
    changes by less than 10 % across E_t (one grid step lowers it by about
    3.5 %). The protons lose what the hadrons take."""
    kernel, fractions = pp_charm_kernel
    E = kernel[:, 0]
    sig = pp_charm_sigma(pp_charm_exe, *E)
    inel = pp_charm_sigma(pp_charm_exe, *E, mode="inel")
    made = sig > 0
    top = E > PP["E_top"]
    per_inel = (
        pp_charm_sigma(pp_charm_exe, PP["E_top"])[0]
        / pp_charm_sigma(pp_charm_exe, PP["E_top"], mode="inel")[0]
    )
    for k, h in enumerate(CHARM_PAIRS):
        n, xm = kernel[:, 2 + 2 * k], kernel[:, 3 + 2 * k]
        below, above = made & (E < PP["E_t"]), (E >= PP["E_t"]) & ~top
        np.testing.assert_allclose(
            n[below], fractions[h] * sig[below], rtol=1e-12, err_msg=h
        )
        ratio = n[above] / (fractions[h] * sig[above])
        assert np.all((ratio > 0.985) & (ratio <= 1 + 1e-9)), (h, ratio.min())
        ratio = n[top] / (fractions[h] * per_inel * inel[top])
        assert top.sum() > 20 and np.all(
            (ratio > 0.999) & (ratio <= 1 + 1e-9)
        ), (h, ratio.min())
        j = np.flatnonzero(above)[0]
        assert abs(xm[j] / xm[j - 1] - 1) < 0.1, (h, xm[j - 1], xm[j])
    kappa = sum(
        2 * kernel[:, 2 + 2 * k] * kernel[:, 3 + 2 * k] for k in range(4)
    )
    np.testing.assert_allclose(kernel[:, 1], kappa, rtol=1e-12, atol=0)


# ------------------------------------ charm hadrons: evolution
# The code's masses [GeV] and mean lives [s] are PDG 2026.
CHARM = {
    "D_plus": ("MASS_D", "TAU_D"),
    "D_zero": ("MASS_D0", "TAU_D0"),
    "Ds": ("MASS_DS", "TAU_DS"),
    "Lambda_c": ("MASS_LC", "TAU_LC"),
}


@pytest.fixture(scope="module")
def charm_runs():
    """In 1e5 G, pions and kaons cool before they decay above about 1e6 and
    4e7 GeV, but charm hadrons do not below 1e11 GeV."""
    return {
        "on": hadronic_source(1e5, 30, pion_syn=True, muon_syn=True, charm=True)
    }


@pytest.mark.parametrize(
    "fixture, decays, species, mass, escapes",
    [
        pytest.param(
            "kaon_runs",
            {
                "kaon": (M_K, TAU_K),
                "kaon_0S": (M_K0, TAU_KS),
                "kaon_0L": (M_K0, TAU_KL),
            },
            "kaon",
            M_K,
            (),
            id="test_kaon_timescales",
        ),
        # The charm hadrons cool with the D mass. Like the kaons, the charged
        # ones escape as charged pions, and D0 and anti-D0 escape as neutrons.
        pytest.param(
            "charm_runs",
            {n: (MASS_GEV[m], TAU_S[t]) for n, (m, t) in CHARM.items()},
            "charm",
            MASS_GEV["MASS_D"],
            (
                ("get_t_charm_escape", "get_t_kaon_escape"),
                ("get_t_charm_neutral_escape", "get_t_kaon_neutral_escape"),
            ),
            id="test_charm_timescales",
        ),
    ],
)
def test_decay_and_cooling_timescales(
    request, fixture, decays, species, mass, escapes
):
    """Each kaon and charm hadron decays in gamma tau. Their synchrotron
    timescale is the charged pions' times (m / m_pi)^4 at equal energy."""
    a = request.getfixturevalue(fixture)["on"]
    E = a.get_egrid_had() / 1e9
    for name, (m, tau) in decays.items():
        np.testing.assert_allclose(
            getattr(a, f"get_t_{name}_decay")(), E / m * tau, rtol=1e-12
        )
    ratio = getattr(a, f"get_t_{species}_syn")() / a.get_t_pion_syn()
    np.testing.assert_allclose(ratio, (mass / M_PI) ** 4, rtol=1e-12)
    for t, same in escapes:
        np.testing.assert_array_equal(getattr(a, t)(), getattr(a, same)())


# ------------------------------------ decays of the kaons and the charm hadrons
KAON_KMAX, KMAX = 200, 400
KAONS = ["K+", "K-", "KS", "KL"]
DECAY_SPECIES = [
    "D+",
    "D-",
    "D0",
    "anti-D0",
    "Ds+",
    "Ds-",
    "Lambda_c+",
    "anti-Lambda_c-",
]
PRODUCTS = [
    "pi+",
    "pi-",
    "pi0",
    "mu+L",
    "mu+R",
    "mu-L",
    "mu-R",
    "K+",
    "K-",
    "K0S",
    "K0L",
    "p",
    "n",
    "e-",
    "e+",
    "nu_e",
    "anti-nu_e",
    "nu_mu",
    "anti-nu_mu",
    "nu_tau",
    "anti-nu_tau",
    "gamma",
]
CHARGE = {
    "pi+": 1,
    "pi-": -1,
    "mu+L": 1,
    "mu+R": 1,
    "mu-L": -1,
    "mu-R": -1,
    "K+": 1,
    "K-": -1,
    "p": 1,
    "e-": -1,
    "e+": 1,
}
LEPTON = {
    "e": {"e-": 1, "nu_e": 1, "e+": -1, "anti-nu_e": -1},
    "mu": {
        "mu-L": 1,
        "mu-R": 1,
        "nu_mu": 1,
        "mu+L": -1,
        "mu+R": -1,
        "anti-nu_mu": -1,
    },
    "tau": {"nu_tau": 1, "anti-nu_tau": -1},
}
# The antinucleons of the antiparticles count as nucleons.
CHARM_PARTICLES = {"D+": 1, "D0": 0, "Ds+": 1, "Lambda_c+": 1}


# The decay tables hold their products at the energy fractions
# x_k = exp(-k dlnE).
XK = np.exp(-np.arange(KMAX + 1) * DLNE)


@pytest.fixture(scope="module")
def decay_tables_exe(tmp_path_factory):
    return harness.build(
        "decay_tables_mojo", tmp_path_factory.mktemp("harness")
    )


@pytest.fixture(scope="module")
def kaon_decay_tables(decay_tables_exe):
    return (
        harness.output(decay_tables_exe, "kaon", repr(DLNE), KAON_KMAX).reshape(
            4, 13, KAON_KMAX + 1
        )
        * DLNE
    )


@pytest.fixture(scope="module")
def charm_decay_tables(decay_tables_exe):
    """DECAY_SPECIES and PRODUCTS must have the order of charm_decay_tables of
    decay/charm.mojo (CP_PIP ... CP_GAM)."""
    return (
        harness.output(decay_tables_exe, "charm", repr(DLNE), KMAX).reshape(
            8, 22, KMAX + 1
        )
        * DLNE
    )


def per_decay(T, s, p):
    return np.sum(T[DECAY_SPECIES.index(s), PRODUCTS.index(p)])


@pytest.mark.parametrize("parent", ["K+", "Lambda_c+"])
def test_decays_energy_and_positivity(
    kaon_decay_tables, charm_decay_tables, parent
):
    """Per decay, the products carry the parent's energy (to 1e-11 for the
    kaons, 1e-8 for the charm hadrons), and no entry is negative."""
    if parent in KAONS:
        T, tol = kaon_decay_tables[KAONS.index(parent)], 1e-11
    else:
        T, tol = charm_decay_tables[DECAY_SPECIES.index(parent)], 1e-8
    assert np.sum(T * XK[: T.shape[-1]]) == pytest.approx(1.0, abs=tol)
    assert np.all(T >= 0.0)


# Ds+ has the tau modes, and Lambda_c+ is the baryon.
@pytest.mark.parametrize("species", ["Ds+", "Lambda_c+"])
def test_charm_decays_conserve_charge_baryons_and_leptons(
    charm_decay_tables, species
):
    charge = sum(
        q * per_decay(charm_decay_tables, species, p) for p, q in CHARGE.items()
    )
    assert charge == pytest.approx(CHARM_PARTICLES[species], abs=1e-9)
    baryons = per_decay(charm_decay_tables, species, "p") + per_decay(
        charm_decay_tables, species, "n"
    )
    assert baryons == pytest.approx(
        1.0 if species == "Lambda_c+" else 0.0, abs=1e-9
    )
    for flavour, lep in LEPTON.items():
        lepton_number = sum(
            l * per_decay(charm_decay_tables, species, p)
            for p, l in lep.items()
        )
        assert lepton_number == pytest.approx(0.0, abs=1e-9), flavour


# The rates come from PDG 2026 as charm/pdg_charm.py transcribes it, and from
# the kaon and charm pages. The literature checks compare pdg_charm.py and the
# pages with the PDF listings.
pdg_charm = load_derivation("pdg_charm")
charm_decays = load_derivation("charm_decays")
kaon_decays = load_derivation("kaon_decays")
CHARM_PARENTS = ["D+", "D0", "Ds+", "Lambda_c+"]
# The names are those of support/code_decays.py. The code does not tell K0
# from anti-K0.
TEX_PARTICLES = {
    r"\bar{\mathrm K}^{\ast 0}": "Kstar0bar",
    r"\mathrm K^{\ast -}": "Kstar-",
    r"\mathrm K^{\ast 0}": "Kstar0",
    r"\bar{\mathrm K}^0": "K0",
    r"\mathrm K^0": "K0",
    r"\mathrm K^-": "K-",
    r"\mathrm K^+": "K+",
    r"\pi^+": "pi+",
    r"\pi^-": "pi-",
    r"\pi^0": "pi0",
    r"\eta'": "etap",
    r"\eta": "eta",
    r"\rho^0": "rho0",
    r"\rho^-": "rho-",
    r"\omega": "omega",
    r"\phi": "phi",
    r"f_0(980)": "f0_980",
    r"\Lambda": "Lambda",
    r"\mathrm n": "n",
    r"\mathrm p": "p",
    r"\mathrm e^+": "e+",
    r"\mu^+": "mu+",
    r"\nu_\mathrm e": "nu_e",
    r"\nu_\mu": "nu_mu",
    r"\bar\nu_\tau": "nu_tau_bar",
}


def tex_final_state(tex):
    """The brackets of a non-resonant complement do not count."""
    tokens = sorted(TEX_PARTICLES, key=len, reverse=True)
    out, rest = [], tex.strip("$")
    while rest:
        token = next((t for t in tokens if rest.startswith(t)), None)
        if token is None:
            assert rest[0] in "()", tex
            rest = rest[1:]
        else:
            out.append(TEX_PARTICLES[token])
            rest = rest[len(token) :]
    return charm_decays.key(out)


def exact(br):
    """pdg_charm.py writes its branching ratios as PDG prints them, so the
    repr of a float is its exact decimal."""
    return br if isinstance(br, sp.Basic) else charm_decays.rat(br)


def final_states(modes):
    """A total and a remainder can share a final state."""
    out = {}
    for md in modes:
        out.setdefault(charm_decays.key(md["fs"]), []).append(exact(md["br"]))
    return {fs: sorted(brs) for fs, brs in out.items()}


def tau_page_rows():
    return [
        (tex_final_state(mode), sp.Rational(br), angular)
        for mode, br, _, angular in charm_decays.L.table(charm_decays.TAU_HEAD)
    ]


# D+ and Ds+ have tau modes, and Ds+ has the largest.
@pytest.mark.parametrize("species", CHARM_PARENTS)
def test_charm_semileptonic_and_tau_rates(charm_decay_tables, species):
    """The e+ per decay, less the e- and the e+ of the tau decays, is PDG's
    inclusive e+ rate (INCLUSIVE_E of charm/pdg_charm.py). The e- stand for
    the e+e- pairs of Dalitz decays. There is one nu_tau and one anti-nu_tau
    per decay D(s)+ -> tau+ nu, at PDG's branching ratio of that mode
    (pdg_charm.py). The tau+ gives an e+ in the share of tau+ -> e+ nu nu
    among the tau modes of the charm page."""
    tau_nu = sum(
        float(md["br"])
        for md in pdg_charm.DECAYS[species]["leptonic"]
        if "tau+" in md["fs"]
    )
    tau = {fs: float(br) for fs, br, _ in tau_page_rows()}
    tau_to_e = tau[("e+", "nu_e", "nu_tau_bar")] / sum(tau.values())
    e_sl = (
        per_decay(charm_decay_tables, species, "e+")
        - per_decay(charm_decay_tables, species, "e-")
        - tau_nu * tau_to_e
    )
    incl = float(pdg_charm.INCLUSIVE_E[species]["br"])
    assert e_sl == pytest.approx(incl, rel=1e-9, abs=0.0)
    assert per_decay(charm_decay_tables, species, "nu_tau") == pytest.approx(
        tau_nu, abs=1e-12
    )
    assert per_decay(
        charm_decay_tables, species, "anti-nu_tau"
    ) == pytest.approx(tau_nu, abs=1e-12)


def test_charm_decay_modes_are_those_of_pdg_2026():
    """charm_decay_modes of decay/charm.mojo holds the modes that the rules of
    the charm page (Decay modes) take from PDG 2026, with their branching
    ratios before the scaling. These are every hadronic and leptonic mode of
    charm/pdg_charm.py, the semileptonic modes as charm_decays.sl_modes lists
    them, and PDG's inclusive e+ rate. (The semileptonic modes are PDG's,
    with Meinel's Lambda_c+ -> n l+ nu, and with the D_s+ mu+ modes that PDG
    lacks equal to the e+ modes.) The charged lepton of a leptonic mode is
    left-handed, P = -1. The page says so of the tau+ (The tau lepton): the
    spin-0 parent and the left-handed neutrino fix its helicity, and so they
    fix that of the mu+. The modes give the counts, sums, scale and
    renormalization factors of the page's table of the modes. The test reads
    the code as text (support/code_decays.py), so a branching ratio must be
    the one of PDG to the last digit."""
    code = code_charm_modes()
    assert sorted(code) == sorted(CHARM_PARENTS)
    polarization = int(
        re.search(
            r"longitudinal polarization \$\\mathcal P = (-?\d+)\$",
            charm_decays.L.line("is left-handed, with the longitudinal"),
        ).group(1)
    )
    summary = charm_decays.readme_summary()

    def page(row, s):
        return summary[row][CHARM_PARENTS.index(s)]

    for s in CHARM_PARENTS:
        modes, pdg = code[s], pdg_charm.DECAYS[s]
        assert final_states(modes["had"]) == final_states(pdg["hadronic"]), s
        assert final_states(modes["lep"]) == final_states(pdg["leptonic"]), s
        assert all(md["P0"] == polarization for md in modes["lep"]), s
        sl = {
            (md["lepton"], charm_decays.key(md["hadrons"])): md["br"]
            for md in modes["sl"]
        }
        assert len(sl) == len(modes["sl"]), s
        assert sl == {
            (md["lepton"], charm_decays.key(md["hadrons"])): md["br"]
            for md in charm_decays.sl_modes(s)
        }, s
        assert modes["incl"] == exact(pdg_charm.INCLUSIVE_E[s]["br"]), s
        e = [md["br"] for md in modes["sl"] if md["lepton"] == "e"]
        mu = [md["br"] for md in modes["sl"] if md["lepton"] == "mu"]
        scale = modes["incl"] / sum(e)
        lep = sum((md["br"] for md in modes["lep"]), sp.Integer(0))
        had = sum(md["br"] for md in modes["had"])
        rows = {
            r"Sum of their $\mathrm e^+$ branching ratios": sum(e),
            r"PDG's inclusive $\mathrm e^+$ rate": modes["incl"],
            "Scale factor of the semileptonic modes": scale,
            "Semileptonic branching ratio, scaled": scale * (sum(e) + sum(mu)),
            "Leptonic branching ratio": lep,
            "Sum of their branching ratios": had,
            "Renormalization factor of the hadronic modes": (
                1 - scale * (sum(e) + sum(mu)) - lep
            )
            / had,
        }
        for row, value in rows.items():
            assert charm_decays.printed(page(row, s), value), (s, row)
        assert page(r"Semileptonic modes, $\mathrm e^+$ and $\mu^+$", s) == (
            f"{len(e)} and {len(mu)}"
        )
        assert page("Hadronic modes", s) == str(len(modes["had"]))


SL_ELEMENT = {
    "pp": (r"\$\\alpha = ([\d.]+)\$", ("alpha",)),
    "pv": (r"\$r_V = ([\d.]+)\$, \$r_2 = ([\d.]+)\$", ("rV", "r2")),
    "ps": ("phase space", ()),
    "bl3": (r"lattice, .+", ()),
}


def test_charm_semileptonic_modes_follow_the_page():
    """Each row of the charm page's table of the semileptonic modes is a pair
    of modes of charm_decay_modes. They are the e+ and the mu+ mode with the
    hadrons of the row, at the branching ratios B_e and B_mu of the row. A
    dash means no mode. The last column gives the kind of the mode and the
    numbers of its matrix element. These are alpha for a pseudoscalar or
    scalar meson (_sl_pp), r_V and r_2 for a vector meson (_sl_pv), phase
    space for a complement (_sl_ps) and lattice form factors for a baryon
    (x_bl3). The code has no other semileptonic mode."""
    code = code_charm_modes()
    parent, rows = None, 0
    for cells in charm_decays.L.table(charm_decays.SL_HEAD):
        parent = charm_decays.PARENTS[cells[0]] if cells[0] else parent
        mode = cells[1].strip("$")
        assert mode.endswith(r"\ell^+\nu"), mode
        hadrons = tex_final_state(mode[: -len(r"\ell^+\nu")])
        for lepton, cell in (("e", cells[2]), ("mu", cells[3])):
            mine = [
                md
                for md in code[parent]["sl"]
                if md["lepton"] == lepton
                and charm_decays.key(md["hadrons"]) == hadrons
            ]
            if cell == "—":
                assert not mine, (parent, mode, lepton)
                continue
            (md,) = mine
            assert md["br"] == sp.Rational(cell), (parent, mode, lepton)
            pattern, names = SL_ELEMENT[md["kind"]]
            found = re.fullmatch(pattern, cells[5])
            assert found, (parent, mode, cells[5])
            assert [md[n] for n in names] == [
                sp.Rational(v) for v in found.groups()
            ], (parent, mode)
            rows += 1
    assert rows == sum(len(code[s]["sl"]) for s in CHARM_PARENTS)


TAU_ANGULAR = {
    "Michel spectra": ("michel", None),
    "$a = -1$": ("two", -1),
    r"as $\rho^+\bar\nu_\tau$, $a = a_\rho$": ("two", "a_rho"),
    r"as $a_1^+\bar\nu_\tau$, $a = a_{a_1}$": ("two", "a_a1"),
    "phase space": ("ps", None),
}


def test_tau_decay_modes_follow_the_page():
    """tau_decay_modes of decay/short_lived.mojo holds the tau+ modes of the
    charm page's table (The tau lepton) at its branching ratios, before the
    renormalization. The table gives the pions of the rho+ and a1+ modes:
    the code makes them with the modes of the rho+ and the a1+ in
    short_lived_modes. The last column gives the kind of each mode and its
    asymmetry a."""
    short_lived, code = code_short_lived(), {}
    for md in code_tau_modes():
        meson = [p for p in md["fs"] if p in ("rho+", "a1(1260)+")]
        if not meson:
            code[md["fs"]] = (md["br"], md)
            continue
        decays = short_lived[meson[0]]
        total = sum(d["br"] for d in decays)
        for d in decays:
            fs = charm_decays.key([*d["fs"], "nu_tau_bar"])
            code[fs] = (md["br"] * d["br"] / total, md)
    rows = tau_page_rows()
    assert sorted(code) == sorted(fs for fs, _, _ in rows)
    for fs, br, angular in rows:
        got, md = code[fs]
        assert got == br, fs
        kind, a0 = TAU_ANGULAR[angular]
        assert md["kind"] == kind, fs
        if isinstance(a0, int):
            assert code_number(md["a0"]) == a0, fs
        else:
            assert md["a0"] == a0, fs


# PDG lists the rho-, K*- and anti-K*0. Their antiparticles decay into the
# conjugate final states.
CONJUGATE = {"pi+": "pi-", "pi-": "pi+", "K+": "K-", "K-": "K+"}
FROM_CONJUGATE = {"rho+": "rho-", "Kstar+": "Kstar-", "Kstar0": "Kstar0bar"}
HYPERON_HEAD = "| Hyperon | Modes (PDG 2026) | Step |"
HYPERON_ROWS = {
    r"$\Lambda$": "Lambda",
    r"$\Sigma^+$": "Sigma+",
    r"$\Sigma^-$": "Sigma-",
}


def shares(modes):
    total = sum(exact(md["br"]) for md in modes)
    return {
        charm_decays.key(md["fs"]): float(exact(md["br"]) / total)
        for md in modes
    }


def test_short_lived_decay_modes_follow_pdg_2026():
    """short_lived_modes of decay/short_lived.mojo gives each short-lived
    product its modes of 0.5 % and above of PDG 2026, renormalized
    (SHORT_LIVED of charm/pdg_charm.py). The next three rules are those of
    the charm page (Short-lived products). The rho+, K*+ and K*0 decay as the
    conjugates of PDG's rho-, K*- and anti-K*0. The f0(980) decays into
    pi+ pi- and pi0 pi0 in the isospin shares 2/3 and 1/3. The a1+ decays as
    the two three-pion modes of the page's table of the tau. The modes of the
    Lambda and the Sigma+- are those of the kaon page's table, in percent."""
    code = code_short_lived()
    want = {x: shares(v["modes"]) for x, v in pdg_charm.SHORT_LIVED.items()}
    for x, y in FROM_CONJUGATE.items():
        want[x] = {
            charm_decays.key([CONJUGATE.get(p, p) for p in fs]): v
            for fs, v in want[y].items()
        }
    want["f0_980"] = {("pi+", "pi-"): 2 / 3, ("pi0", "pi0"): 1 / 3}
    three_pions = [
        dict(fs=[p for p in fs if p != "nu_tau_bar"], br=br)
        for fs, br, angular in tau_page_rows()
        if angular.startswith(r"as $a_1^+")
    ]
    want["a1(1260)+"] = shares(three_pions)
    assert sorted(code) == sorted(want)
    for x, modes in code.items():
        got = shares(modes)
        assert sorted(got) == sorted(want[x]), x
        for fs, v in got.items():
            assert v == pytest.approx(want[x][fs], rel=1e-12, abs=0.0), (x, fs)
    for cells in kaon_decays.L.table(HYPERON_HEAD):
        page = {
            tex_final_state(mode): sp.Rational(percent) / 100
            for mode, percent in re.findall(r"(\$[^$]+\$) ([\d.]+)%", cells[1])
        }
        mine = code[HYPERON_ROWS[cells[0]]]
        assert {charm_decays.key(md["fs"]): md["br"] for md in mine} == page


KAON_BRANCHING = {
    ("K+", 2): "BR_K_MUNU",
    ("K+", 10): "BR_K_PIPI0",
    ("K+", 12): "BR_K_3PI",
    ("K+", 3): "BR_K_E3",
    ("K+", 4): "BR_K_MU3",
    ("K+", 11): "BR_K_PIPI0PI0",
    ("K0S", 2): "BR_KS_PIPI",
    ("K0S", 1): "BR_KS_PI0PI0",
    ("K0S", 9): "BR_KS_E3",
    ("K0S", 10): "BR_KS_MU3",
    ("K0L", 1): "BR_KL_E3",
    ("K0L", 2): "BR_KL_MU3",
    ("K0L", 6): "BR_KL_3PI0",
    ("K0L", 7): "BR_KL_PIPIPI0",
    ("K0L", 8): "BR_KL_PIPI",
    ("K0L", 9): "BR_KL_PI0PI0",
}
KL3_MODES = {"K±": ("_M_KE3", "_M_KMU3"), "K0": ("_M_K0E3", "_M_K0MU3")}
KL3_SLOPES = {"lambda'_+": "l1", "lambda''_+": "l2", "lambda_0": "l0"}
K3PI_MODES = {
    r"\mathrm K^+ \to \pi^+\pi^+\pi^-": "_M_K3PI",
    r"\mathrm K^+ \to \pi^+\pi^0\pi^0": "_M_KPIPI0PI0",
    r"\mathrm K^0_\mathrm L \to \pi^+\pi^-\pi^0": "_M_KLPIPIPI0",
}


def test_kaon_decays_take_the_numbers_of_the_page():
    """decay/kaons.mojo holds the numbers of the kaon page (Decays), which
    kaons/kaon_decays.py compares with the PDF listings of PDG 2026. The
    numbers are the branching ratios of its table, the charge asymmetries
    A_L of the K0_L semileptonic decays, the slopes of the K_l3 form factors,
    and the Dalitz-plot coefficients g, h, k of K -> 3 pi. They are also the
    h of K0_L -> 3 pi0, with the expansion symmetric in the three pi0, and
    the polarization P = -1 of the mu+ of K+ -> mu+ nu, the only two-body
    mode with one. The test reads the code as text
    (support/code_decays.py)."""
    constants, modes = code_kaon_decays()
    page, kaon = {}, None
    for cells in kaon_decays.L.table(kaon_decays.TABLE):
        kaon = kaon_decays.KAONS[cells[0]] if cells[0] else kaon
        gamma = int(re.search(r"\\Gamma_\{?(\d+)\}?", cells[3]).group(1))
        page[KAON_BRANCHING[(kaon, gamma)]] = kaon_decays.number(cells[2])
    assert {n: v for n, v in constants.items() if n.startswith("BR_")} == page
    a_e, a_mu = re.search(
        r"Its averages are \$A_L = ([^$]+)\$ \(\$\\mathrm e\$, p\. \d+\) and "
        r"\$([^$]+)\$ \(\$\\mu\$",
        kaon_decays.L.line("Its averages are"),
    ).groups()
    assert constants["AL_E"] == kaon_decays.number(a_e)
    assert constants["AL_MU"] == kaon_decays.number(a_mu)
    for kaon, (slopes, _) in kaon_decays.readme_slopes().items():
        for name in KL3_MODES[kaon]:
            for slope, value in slopes.items():
                assert modes[name][KL3_SLOPES[slope]] == sp.Rational(value)
    for decay, ghk in kaon_decays.readme_coefficients()[1].items():
        md = modes[K3PI_MODES[decay]]
        assert [md["g"], md["h"], md["k"]] == [sp.Rational(v) for v in ghk]
        assert not md["sym3"], decay
    h = re.search(
        r"with \$h = ([\d.]+)\$ \(\$\\mathrm K\^0_\\mathrm L\$ listing",
        kaon_decays.L.line(r"\to 3\pi^0$ has $"),
    ).group(1)
    md = modes["_M_KL3PI0"]
    assert md["sym3"] and [md["g"], md["h"], md["k"]] == [0, sp.Rational(h), 0]
    assert modes["_M_KMUNU"]["P0"] == kaon_decays.readme_P() == -1
    assert all(md["P0"] == 0 for n, md in modes.items() if n != "_M_KMUNU")


def test_kaon_and_charm_masses_and_mean_lives_follow_the_pages():
    """The masses and mean lives of utils/constants.mojo are those of the kaon
    page (Evolution) and of the table of the charm page (Evolution)."""
    found = re.search(
        r"The charged kaons have \$m_\{\\mathrm K\^\\pm\}\$ = ([\d.]+) MeV "
        r"and \$\\tau = ([^$]+)\$ s\. The neutral kaons have "
        r"\$m_\{\\mathrm K\^0\}\$ = ([\d.]+) MeV, \$\\tau_\\mathrm S = "
        r"([^$]+)\$ s and \$\\tau_\\mathrm L = ([^$]+)\$ s\.",
        kaon_decays.L.line("The charged kaons have"),
    ).groups()
    page = dict(zip(("MASS_K", "TAU_K", "MASS_K0", "TAU_KS", "TAU_KL"), found))
    for hadron, row in charm_production.evolution_rows().items():
        name = {"D+": "D", "D0": "D0", "Ds+": "DS", "Lc+": "LC"}[hadron]
        page["MASS_" + name], page["TAU_" + name] = row[1], row[2].strip("$")
    code = load_derivation("mojo_constants").read(tuple(page))
    for name, text in page.items():
        want = (
            sp.Rational(text) / 1000
            if name.startswith("MASS_")
            else kaon_decays.number(text)
        )
        assert code[name] == want, name


@pytest.fixture(scope="module")
def decay_budgets(tmp_path_factory):
    return harness.decay_budgets(tmp_path_factory.mktemp("harness"))


PARENT_CHARGE = dict(
    zip(KAONS + DECAY_SPECIES, (1, -1, 0, 0, 1, -1, 0, 0, 1, -1, 1, -1))
)


# One kaon and one charm hadron are enough, because the step treats every
# charm hadron in one loop. The anti-Lambda_c- also has the antinucleons.
@pytest.mark.parametrize("parent", ["K+", "anti-Lambda_c-"])
def test_decays_in_a_step_conserve_energy_and_numbers(decay_budgets, parent):
    """In a step, the decays of kaons and charm hadrons of either origin, and
    of those that the user sets, hand their products the energy that the
    parents lose, to 1e-3. The measured ratio is 1.00014 to 1.00038, because
    the photons of a pi0 carry cosh(dlnE/2) = 1.00125 times its energy.

    Per decay, the products keep charge, baryon number and the three lepton
    numbers to 1e-5. The measured error is 7.3e-7, because the products come
    from the parents left after the step. The antinucleons of the
    anti-Lambda_c-, which the code books as nucleons, count with their own
    charge and baryon number. The components of the parents' origin hold all
    products, those of the other origin none. The particles that the user sets
    have no origin, so no component holds their products.

    No other test catches a wrong factor where the step hands the decays to
    the e+-, the photons or the pi0. The decay tests check the tables, and
    only the neutrinos have a budget test. A factor 2 on the kaons' e+-
    (Pass_Coeff_Lep) gives 1.051 charges per K+ decay and 1.014 of its
    energy. It passes every other unit test."""
    nucleon = -1 if parent == "anti-Lambda_c-" else 1
    baryons = nucleon if "Lambda" in parent else 0
    conserved = {
        "charge": ({**CHARGE, "p": nucleon}, PARENT_CHARGE[parent]),
        "baryons": ({"p": nucleon, "n": nucleon}, baryons),
        **{f: (lep, 0) for f, lep in LEPTON.items()},
    }
    for origin in range(3):
        budget = decay_budgets[(KAONS + DECAY_SPECIES).index(parent), origin]
        (N, E), made = budget["lost"], budget["made"]
        assert N > 0
        assert sum(e for _, e in made.values()) / E == pytest.approx(
            1.0, abs=1e-3
        ), ("energy", origin)
        for name, (numbers, value) in conserved.items():
            per_decay = sum(q * made[p][0] for p, q in numbers.items()) / N
            assert per_decay == pytest.approx(value, abs=1e-5), (name, origin)
        for name, (total, *of) in budget["parts"].items():
            for o, part in enumerate(of):
                want = total if o == origin else 0.0
                assert part == pytest.approx(want, rel=1e-12, abs=0.0), (
                    name,
                    origin,
                    o,
                )


# ------------------------------------ set and injected particles
# The setters of a species end in its name here. Each hadron has its name in
# the decay tables, its mass [GeV] and its mean life [s].
SET_HADRONS = {
    name: (parent, MASS_GEV[mass], TAU_S[tau])
    for name, parent, mass, tau in (
        ("kaon_plus", "K+", "MASS_K", "TAU_K"),
        ("kaon_minus", "K-", "MASS_K", "TAU_K"),
        ("kaon_0S", "KS", "MASS_K0", "TAU_KS"),
        ("kaon_0L", "KL", "MASS_K0", "TAU_KL"),
        ("D_plus", "D+", "MASS_D", "TAU_D"),
        ("D_minus", "D-", "MASS_D", "TAU_D"),
        ("D_zero", "D0", "MASS_D0", "TAU_D0"),
        ("anti_D_zero", "anti-D0", "MASS_D0", "TAU_D0"),
        ("Ds_plus", "Ds+", "MASS_DS", "TAU_DS"),
        ("Ds_minus", "Ds-", "MASS_DS", "TAU_DS"),
        ("Lambda_c_plus", "Lambda_c+", "MASS_LC", "TAU_LC"),
        ("anti_Lambda_c_minus", "anti-Lambda_c-", "MASS_LC", "TAU_LC"),
    )
}
SET_NEUTRINOS = ("tau_neutrinos", "tau_anti_neutrinos")
SET_SPECIES = (*SET_HADRONS, *SET_NEUTRINOS)
# These hadrons decay at once, so they have an injection rate but no density.
# Each has its name on the pages of the eta, the hyperons and the bottom
# hadrons, and True if it is the antiparticle of this hadron.
AT_ONCE = {
    "eta": ("eta", False),
    "Lambda": ("Lambda", False),
    "anti_Lambda": ("Lambda", True),
    "Sigma_plus": ("Sigma+", False),
    "anti_Sigma_minus": ("Sigma+", True),
    "Sigma_zero": ("Sigma0", False),
    "anti_Sigma_zero": ("Sigma0", True),
    "Sigma_minus": ("Sigma-", False),
    "anti_Sigma_plus": ("Sigma-", True),
    "Xi_zero": ("Xi0", False),
    "anti_Xi_zero": ("Xi0", True),
    "Xi_minus": ("Xi-", False),
    "anti_Xi_plus": ("Xi-", True),
    "B_plus": ("B+", False),
    "B_minus": ("B+", True),
    "B_zero": ("B0", False),
    "anti_B_zero": ("B0", True),
    "Bs_zero": ("B0_s", False),
    "anti_Bs_zero": ("B0_s", True),
    "anti_Lambda_b_zero": ("anti-Lambda_b0", False),
    "Lambda_b_zero": ("anti-Lambda_b0", True),
}
# No getter gives the pi0.
PRODUCT_GETTERS = {
    "pi+": "get_pion_plus",
    "pi-": "get_pion_minus",
    "mu+L": "get_mu_plus_left",
    "mu+R": "get_mu_plus_right",
    "mu-L": "get_mu_minus_left",
    "mu-R": "get_mu_minus_right",
    "K+": "get_kaon_plus",
    "K-": "get_kaon_minus",
    "K0S": "get_kaon_0S",
    "K0L": "get_kaon_0L",
    "p": "get_protons",
    "n": "get_neutrons",
    "e-": "get_electrons",
    "e+": "get_positrons",
    "nu_e": "get_electron_neutrinos",
    "anti-nu_e": "get_electron_anti_neutrinos",
    "nu_mu": "get_muon_neutrinos",
    "anti-nu_mu": "get_muon_anti_neutrinos",
    "nu_tau": "get_tau_neutrinos",
    "anti-nu_tau": "get_tau_anti_neutrinos",
    "gamma": "get_photons",
}
CHARM_GETTERS = {
    parent: "get_" + name
    for name, (parent, _, _) in SET_HADRONS.items()
    if parent not in KAONS
}
# The kaon tables have these products, in the order of PRODUCTS.
KAON_PRODUCTS = PRODUCTS[:7] + PRODUCTS[13:19]


def inject(a, name, rates):
    getattr(a, "set_injection_rate_" + name)(rates)


def set_density(a, name, densities):
    getattr(a, "set_current_densities_" + name)(densities)


def density_of(a, name):
    return getattr(a, "get_" + name)()


def decay_box(dt, **switches):
    a = new(off=DECAY_ALONE, dt=dt, **switches)
    a.set_mag_field(0.0)
    return a


def test_setters_of_the_added_particles():
    """The setters work as those of AM3's species. The getter gives the array
    back bitwise. An array of the wrong length, or with a value that is
    negative or not finite, raises and changes nothing.
    clear_particle_densities keeps the injection, and clear_am3 does not."""
    a = new(init=False)
    pairs = [
        (f"set_injection_rate_{name}", f"get_injection_rate_{name}")
        for name in (*SET_SPECIES, *AT_ONCE)
    ] + [
        (f"set_current_densities_{name}", f"get_{name}") for name in SET_SPECIES
    ]
    for setter, getter in pairs:
        get, put = getattr(a, getter), getattr(a, setter)
        assert not get().any(), getter
        x = np.arange(1.0, get().size + 1.0)
        put(x)
        np.testing.assert_array_equal(get(), x, getter)
        for wrong in (
            x[1:],
            np.where(x == 9.0, -x, x),
            np.where(x == 9.0, np.inf, x),
            np.where(x == 9.0, np.nan, x),
        ):
            with pytest.raises(Exception, match="element"):
                put(wrong)
            np.testing.assert_array_equal(get(), x, getter)
    a.clear_particle_densities()
    for _, getter in pairs:
        assert getattr(a, getter)().any() == ("_rate_" in getter), getter
    a.clear_am3()
    for _, getter in pairs:
        assert not getattr(a, getter)().any(), getter


def test_injected_hadrons_decay_by_their_tables(
    kaon_decay_tables, charm_decay_tables
):
    """Hadrons of 1e15 eV enter a box in which no other species decays. The
    steps are much longer than the lifetimes. So each injected hadron gives
    the products of its decay table, to 1e-5 of their number. The nucleons of
    the charm decays come one step late (SimulationManager.Calc_C), so after
    two steps the box holds those of the first. The box has no interactions
    that make kaons or charm hadrons. The totals are the same with and without
    the components (parse_sed)."""
    dt = 1e3
    a = decay_box(dt, pion_decay=False, muon_decay=False, neutron_decay=False)
    q = line(1.0, 1e15)(a.get_egrid_had())
    for name, (parent, _, _) in SET_HADRONS.items():
        if parent in KAONS:
            rows = kaon_decay_tables[KAONS.index(parent)]
            made = dict(zip(KAON_PRODUCTS, rows.sum(axis=1)))
        else:
            rows = charm_decay_tables[DECAY_SPECIES.index(parent)]
            made = dict(zip(PRODUCTS, rows.sum(axis=1)))
        a.set_process_kaon_decay(parent in KAONS)
        for parse_sed in (True, False):
            a.clear_am3()
            a.set_process_parse_sed(parse_sed)
            inject(a, name, q)
            evolve(a, 2)
            for product, getter in PRODUCT_GETTERS.items():
                if getter == "get_" + name:
                    continue  # (the parents that are left)
                steps = 1 if product in ("p", "n") else 2
                n = number(getattr(a, getter)()) / (steps * dt * number(q))
                assert n == pytest.approx(
                    made.get(product, 0.0), rel=1e-5, abs=1e-9
                ), (name, product, parse_sed)


def test_set_hadrons_decay_in_their_lifetime():
    """Without a source, the hadrons that the user sets decay as
    exp(-t / (gamma tau)), to 1e-10."""
    a = decay_box(1.0)
    E = a.get_egrid_had()
    n0 = flat(1e14, 1e16)(E)
    for name, (_, mass, tau) in SET_HADRONS.items():
        lifetimes = E / (1e9 * mass) * tau
        dt = 0.3 * 1e15 / (1e9 * mass) * tau
        a.clear_am3()
        a.set_solver_time_step(dt)
        set_density(a, name, n0)
        evolve(a, 2)
        np.testing.assert_allclose(
            density_of(a, name),
            n0 * np.exp(-2 * dt / lifetimes),
            rtol=1e-10,
            err_msg=name,
        )


def test_set_particles_evolve_as_those_of_the_interactions():
    """A source makes kaons, charm hadrons and tau neutrinos, and then stops.
    In one of two runs, the setters take these particles away and set the same
    densities again. So these particles have no origin any more. They cool,
    escape and decay as those of the other run (to 1e-9). All particles and
    photons that they make are the same too (to 1e-6, because most sums of a
    step are in Float32)."""
    runs = []
    for without_origin in (False, True):
        a = hadronic_source(
            1e5,
            10,
            1e10,
            electrons=False,
            pion_syn=True,
            muon_syn=True,
            kaons=True,
            charm=True,
        )
        a.set_process_kaons(False)
        a.set_process_charm(False)
        if without_origin:
            for name in SET_SPECIES:
                n = density_of(a, name)
                assert n.any(), name
                set_density(a, name, np.zeros(n.size))
                assert not density_of(a, name).any(), name
                set_density(a, name, n)
        a.set_escape_timescale(1.0)
        a.set_solver_time_step(0.1)
        runs.append(evolve(a, 3))
    for name in SET_SPECIES:
        x, y = (density_of(a, name) for a in runs)
        assert x.max() > 0.0, name
        np.testing.assert_allclose(
            y, x, rtol=1e-9, atol=1e-20 * x.max(), err_msg=name
        )
    for getter in (
        *PRODUCT_GETTERS.values(),
        "get_photons_kaons_syn",
        "get_photons_kaons_compton",
        "get_photons_charm_syn",
        "get_photons_charm_compton",
    ):
        x, y = (getattr(a, getter)() for a in runs)
        assert x.max() > 0.0, getter
        np.testing.assert_allclose(
            y, x, rtol=1e-6, atol=1e-12 * x.max(), err_msg=getter
        )


def test_set_hadrons_radiate_without_the_interactions():
    """The synchrotron kernels of the hadrons hold only the species that can
    be there (SimulationManager._build_syn_kernels). Without interactions that
    make kaons and charm hadrons, the step after a setter must add them. The
    photons are then bitwise those of a box with the interactions on, which
    has these kernels from the first step. The kaons come first, because the
    kernels with the charm hadrons always hold the kaons too."""
    runs = []
    for interactions in (True, False):
        a = new(
            off=CLOSED_BOX + ADDED_LEPTONIC,
            dt=10.0,
            hadronic=True,
            photopion=interactions,
            pp=interactions,
            kaon_decay=False,
            charm_decay=False,
        )
        a.set_mag_field(1e4)
        a.set_current_densities_photons(
            power_law(1e10, 1e-3, 1e3)(a.get_egrid_photons())
        )
        a.evolve_step()
        n0 = power_law(1.0, 1e12, 1e18)(a.get_egrid_had())
        made = {}
        for name, kind in (("kaon_plus", "kaons"), ("D_plus", "charm")):
            set_density(a, name, n0)
            evolve(a, 2)
            for process in ("syn", "compton"):
                getter = f"get_photons_{kind}_{process}"
                made[getter] = getattr(a, getter)()
        runs.append(made)
    for getter, x in runs[0].items():
        assert x.max() > 0.0, getter
        np.testing.assert_array_equal(runs[1][getter], x, getter)


def test_injected_hadrons_need_their_decay_tables():
    """init_kernels builds the decay tables only for the processes that are
    on. Without its table, a hadron would never decay. So evolve_step raises,
    and changes nothing. With the decay off, the step needs no table, and the
    injected hadrons stay."""
    a = decay_box(1.0, kaons=False, charm=False)
    q = line(1.0, 1e15)(a.get_egrid_had())
    for name, decay, message in (
        ("kaon_plus", "kaon_decay", "injected kaons cannot decay"),
        ("D_plus", "charm_decay", "injected charm hadrons cannot decay"),
    ):
        a.clear_am3()
        inject(a, name, q)
        state = dump_state(a)
        with pytest.raises(Exception, match=message):
            a.evolve_step()
        for getter, value in dump_state(a).items():
            np.testing.assert_array_equal(value, state[getter], getter)
        getattr(a, "set_process_" + decay)(False)
        evolve(a, 3)
        # The solver adds a cooling rate of 1e-150, for every species. So the
        # bin below the line gets about 1e-149 particles.
        np.testing.assert_allclose(
            density_of(a, name), 3.0 * q, rtol=1e-12, atol=1e-100, err_msg=name
        )


def test_a_density_set_to_its_own_value_changes_nothing():
    """The step evolves the particles of each origin apart, but the setters
    take their sum. A sum that is the current one keeps the shares, so the
    next step gives bitwise the run without the calls."""
    a, b = (
        hadronic_source(
            100.0,
            5,
            1e10,
            pion_syn=True,
            muon_syn=True,
            kaons=True,
            charm=True,
        )
        for _ in range(2)
    )
    for name in SET_SPECIES:
        n = density_of(a, name)
        assert n.any(), name
        set_density(a, name, n)
    state = dump_state(evolve(b, 1))
    for getter, value in dump_state(evolve(a, 1)).items():
        np.testing.assert_array_equal(value, state[getter], getter)


@pytest.mark.parametrize("kind, dt", [("kaon", 1.0), ("charm", 1e-4)])
def test_a_set_density_keeps_the_origin_of_the_hadrons(kind, dt):
    """The user sets the hadrons of a pp source to f times their density. Above
    f = 1, those of the collisions stay, and the others have no origin. Below
    f = 1, those of the collisions fall by this factor. So in the next step,
    the nu_mu of their decays have f times the energy of f = 1 in the total,
    and min(f, 1) times in the component of the pp collisions. Decay products
    come from the parents left after a step. So the step is shorter than the
    lifetimes of the hadrons with the highest energies. The charm hadrons that
    come from bottom hadrons are a part of those of the collisions, and fall
    with them."""
    getters = (
        f"get_muon_neutrinos_{kind}_decay_proton_proton",
        "get_muon_neutrinos",
    )
    made = {}
    for f in (0.0, 0.5, 1.0, 2.0):
        a = hadronic_source(
            10.0,
            3,
            1e10,
            electrons=False,
            photopion=False,
            pp=True,
            kaons=kind == "kaon",
            charm=kind == "charm",
        )
        bottom_part = a.get_charm_hadrons_bottom_decay_proton_proton()
        assert bottom_part.any() == (kind == "charm")
        for name, (parent, _, _) in SET_HADRONS.items():
            if (parent in KAONS) == (kind == "kaon"):
                set_density(a, name, f * density_of(a, name))
        np.testing.assert_allclose(
            a.get_charm_hadrons_bottom_decay_proton_proton(),
            min(f, 1.0) * bottom_part,
            rtol=1e-14,
        )
        # Only the hadrons of this kind decay in the step, and the collisions
        # make no new ones.
        a.set_process_kaons(False)
        a.set_process_charm(False)
        a.set_process_pion_decay(False)
        a.set_process_muon_decay(False)
        a.set_process_kaon_decay(kind == "kaon")
        # The new nu_mu are few next to those of the source. The total has a
        # setter, and the component does not.
        E = a.get_egrid_neutrinos()
        a.set_current_densities_muon_neutrinos(np.zeros(E.size))
        a.set_solver_time_step(dt)
        a.evolve_step()
        made[f] = np.array([energy(getattr(a, g)(), E) for g in getters])
    assert np.all(made[1.0] > made[0.0])
    for f in (0.5, 2.0):
        ratio = (made[f] - made[0.0]) / (made[1.0] - made[0.0])
        np.testing.assert_allclose(ratio, (min(f, 1.0), f), rtol=1e-6)


def test_a_set_density_keeps_the_origin_of_the_tau_neutrinos():
    """The rule of the hadrons holds for the tau neutrinos too. Their
    components show it at once, and so do those from bottom hadrons."""
    a = hadronic_source(
        10.0, 3, 1e10, electrons=False, photopion=False, pp=True, charm=True
    )
    for name in SET_NEUTRINOS:
        n = density_of(a, name)
        made = density_of(a, name + "_proton_proton")
        part = density_of(a, name + "_bottom_decay_proton_proton")
        assert n.any() and np.array_equal(n, made) and part.any(), name
        for f in (2.0, 0.5):
            set_density(a, name, f * n)
            np.testing.assert_array_equal(density_of(a, name), f * n, name)
            for origin, held in (
                ("_proton_proton", made),
                ("_bottom_decay_proton_proton", part),
            ):
                np.testing.assert_array_equal(
                    density_of(a, name + origin), min(f, 1.0) * held, name
                )


def test_injected_tau_neutrinos():
    """The injected tau neutrinos escape like the others. The total and the
    oscillated flavors hold them, and no component does. They need no
    process."""
    dt, t_esc = 1e2, 1e3
    a = decay_box(dt, escape=True, kaons=False, charm=False)
    a.set_escape_timescale(t_esc)
    q = power_law(1.0, 1e12, 1e16)(a.get_egrid_neutrinos())
    inject(a, "tau_neutrinos", q)
    inject(a, "tau_anti_neutrinos", 2.0 * q)
    evolve(a, 3)
    n = -q * t_esc * np.expm1(-3 * dt / t_esc)
    P = np.array(a.get_neutrino_oscillation_probabilities()).reshape(3, 3)
    for got, want in (
        (a.get_tau_neutrinos(), n),
        (a.get_tau_anti_neutrinos(), 2.0 * n),
        (a.get_neutrinos(), 3.0 * n),
        (a.get_electron_neutrinos(oscillated=True), P[2, 0] * n),
    ):
        np.testing.assert_allclose(got, want, rtol=1e-12)
    for origin in ("photopion", "proton_proton"):
        assert not density_of(a, "tau_neutrinos_" + origin).any()
        assert not density_of(a, "neutrinos_" + origin).any()


# ------------------------------------ bottom hadrons
# The page is tests/literature_checks/bottom/README.md, and the module
# bottom.py checks its numbers.
bottom = load_derivation("bottom")
BOTTOM_SIGMA = {E: float(v) for E, v in bottom.page_sigma().items()}
BOTTOM_SPECIES = ["B+", "B0", "B0_s", "anti-Lambda_b0"]
BOTTOM_CHARGE = {"B+": 1, "B0": 0, "B0_s": 0, "anti-Lambda_b0": 0}
BOTTOM_RATES = {n: float(v) for n, v in bottom.DEC.items()}
CHARM_CHARGE = dict(zip(DECAY_SPECIES, (1, -1, 0, 0, 1, -1, 1, -1)))
MASS_B_GEV = float(bottom.CONST["MASS_B"])
BOTTOM_E_T, BOTTOM_E_TOP = 1e4, 1e11
BOTTOM_KMAX = 300


def bottom_line(pin, pattern):
    return [float(v) for v in bottom.number(pattern, pin)]


@pytest.fixture(scope="module")
def bottom_exe(tmp_path_factory):
    return harness.build("bottom_mojo", tmp_path_factory.mktemp("harness"))


def bottom_sigma(exe, *E):
    return harness.output(exe, "sigma", *[repr(float(e)) for e in E])


@pytest.fixture(scope="module")
def bottom_tables(bottom_exe):
    read = lambda mode, n: harness.output(
        bottom_exe, mode, DLNE, BOTTOM_KMAX
    ).reshape(len(BOTTOM_SPECIES), n, 4)[:, :, 2:]
    n = len(PRODUCTS)
    return {
        "direct": read("tables", n + len(DECAY_SPECIES)),
        "all": read("yields", n),
    }


def test_bottom_cross_section(bottom_exe):
    """The code's cross section is the page's table at 1e4 ... 1e10 GeV, with
    a log-log interpolation between its energies. Up to 1e11 GeV, the slope
    of the last decade continues. Below 1e4 GeV, the threshold form has no
    pairs below sqrt(s_th) = m_p + m_Lambda_b + m_B+. It passes through
    16.5 nb at sqrt(s) = 39.2 GeV (Frixione et al. 1998). It keeps the value
    and the slope at 1e4 GeV (the slopes on the two sides agree to 1e-4)."""
    E = np.array(list(BOTTOM_SIGMA), float)
    tab = np.array(list(BOTTOM_SIGMA.values()))
    np.testing.assert_allclose(bottom_sigma(bottom_exe, *E), tab * MUB, 1e-13)
    mid = bottom_sigma(bottom_exe, 3e6, 1e11)
    assert mid[0] == pytest.approx(
        MUB * tab[2] * (tab[3] / tab[2]) ** np.log10(3.0), rel=1e-12, abs=0.0
    )
    assert mid[1] == pytest.approx(
        MUB * tab[6] ** 2 / tab[5], rel=1e-12, abs=0.0
    )
    mp_ = MASS_GEV["MASS_P"]
    lab = lambda root_s: (root_s**2 - 2 * mp_**2) / (2 * mp_)
    e_th = lab(mp_ + float(bottom.CONST["MASS_LB"]) + MASS_B_GEV)
    (eth_page,) = bottom_line(
        "Two conditions fix the exponents",
        r"at \$E_p\$ = ([\d.]+) GeV\. Two conditions",
    )
    assert e_th == pytest.approx(eth_page, abs=0.05)
    root_s, nb = float(bottom.FMNR98[3]), float(bottom.FMNR98[0])
    low = bottom_sigma(bottom_exe, e_th * (1 - 1e-9), e_th * 1.001, lab(root_s))
    assert low[0] == 0.0 and 0.0 < low[1] < 1e-60
    assert low[2] == pytest.approx(nb * 1e-33, rel=1e-12, abs=0.0)
    eps = 1e-4
    a, b, c = bottom_sigma(
        bottom_exe, 1e4 * np.exp(-eps), 1e4, 1e4 * np.exp(eps)
    )
    assert np.log(b / a) == pytest.approx(np.log(c / b), rel=1e-4)
    assert np.log(c / b) / eps == pytest.approx(
        np.log10(tab[1] / tab[0]), rel=1e-9
    )


def test_bottom_kernel_numbers_and_energy(bottom_exe, pp_charm_exe):
    """The kernel makes sigma_bb hadrons of the anti-quarks per proton, from
    the first grid energy above the threshold on (to 1e-11). Above 1e11 GeV,
    their number per inelastic collision stays at its value there, the
    page's. Below E_t = 10 TeV, all hadrons of a proton have one energy. It
    is the floor gamma_cm m_B up to 4 TeV, and K_B T_p from 6 TeV on, with the
    page's K_B. Across E_t, their mean energy fraction changes by less than
    5 % (measured: 3.4 %, of which the grid step makes a part). The protons
    lose the energy of the hadrons and of their antiparticles."""
    kernel = harness.output(bottom_exe, "kernel").reshape(-1, 4)
    E, kappa, n, xm = kernel.T
    sig = bottom_sigma(bottom_exe, *E)
    inel = pp_charm_sigma(pp_charm_exe, *E, mode="inel")
    made, top = sig > 0, E > BOTTOM_E_TOP
    assert made.any() and not n[~made].any() and not kappa[~made].any()
    np.testing.assert_allclose(n[made & ~top], sig[made & ~top], rtol=1e-11)
    per_inel = (
        bottom_sigma(bottom_exe, BOTTOM_E_TOP)[0]
        / pp_charm_sigma(pp_charm_exe, BOTTOM_E_TOP, mode="inel")[0]
    )
    (quoted,) = bottom_line(
        "pairs per inelastic", r"is ([\d.]+) pairs per inelastic collision"
    )
    assert per_inel == pytest.approx(quoted, abs=5e-5)
    assert top.sum() > 20
    np.testing.assert_allclose(n[top], per_inel * inel[top], rtol=1e-12)
    np.testing.assert_allclose(kappa[made], 2 * (n * xm)[made], rtol=1e-12)
    mp_ = MASS_GEV["MASS_P"]
    floor = made & (E < 4e3)
    np.testing.assert_allclose(
        (xm * E)[floor],
        np.sqrt((E[floor] + mp_) / (2 * mp_)) * MASS_B_GEV,
        rtol=1e-12,
    )
    flat = (E > 6e3) & (E < BOTTOM_E_T)
    k_b = (xm * E)[flat] / (E[flat] - mp_)
    (k_page,) = bottom_line(
        "The factor $K_{B}$ = ", r"The factor \$K_\{B\}\$ = ([\d.]+) is"
    )
    assert flat.sum() > 3 and np.ptp(k_b) < 1e-12
    assert k_b[0] == pytest.approx(k_page, abs=5e-4)
    j = np.flatnonzero(E >= BOTTOM_E_T)[0]
    assert abs(xm[j] / xm[j - 1] - 1) < 0.05, (xm[j - 1], xm[j])


def test_bottom_decay_tables(bottom_tables):
    """Per decay of each species, the products carry the energy of the
    hadron (to 1e-9), alone and with the products of the charm hadrons.
    They have its charge. The numbers of charm hadrons are those of the
    model. The model has the spectator in all modes but those with baryons
    and without a charm hadron. It also has a Ds+ of the W+ and an
    anti-Lambda_c- of the modes with baryons. The B+ and the B0 together make
    PDG 2026's D+-, D0, Ds+- and Lambda_c+- per decay. The tau+ modes make
    B_tau nu_tau and as many anti-nu_tau, of the tau+ decays."""
    direct, full = bottom_tables["direct"], bottom_tables["all"]
    n_prod = len(PRODUCTS)
    r = BOTTOM_RATES
    for h, name in enumerate(BOTTOM_SPECIES):
        assert np.all(direct[h] >= 0) and np.all(full[h] >= 0), name
        assert direct[h, :, 1].sum() == pytest.approx(1.0, abs=1e-9), name
        assert full[h, :, 1].sum() == pytest.approx(1.0, abs=1e-9), name
        charge = sum(
            CHARGE.get(p, 0) * direct[h, k, 0] for k, p in enumerate(PRODUCTS)
        ) + sum(
            CHARM_CHARGE[c] * direct[h, n_prod + k, 0]
            for k, c in enumerate(DECAY_SPECIES)
        )
        assert charge == pytest.approx(BOTTOM_CHARGE[name], abs=1e-9), name
        nu_tau = direct[h, PRODUCTS.index("nu_tau"), 0]
        anti = direct[h, PRODUCTS.index("anti-nu_tau"), 0]
        assert nu_tau == pytest.approx(r["B_BR_TAUNU"], rel=1e-9), name
        assert anti == pytest.approx(r["B_BR_TAUNU"], rel=1e-6), name
    charm = lambda h, c: direct[
        BOTTOM_SPECIES.index(h), n_prod + DECAY_SPECIES.index(c), 0
    ]
    meson = 1 - r["B_N_LC"] - r["B_BR_NO_CHARM"]
    share = r["B0_SHARE_D0"]
    expect = {
        ("B+", "anti-D0"): meson,
        ("B0", "D-"): meson * (1 - share),
        ("B0", "anti-D0"): meson * share,
        ("B0_s", "Ds-"): meson,
        ("anti-Lambda_b0", "anti-Lambda_c-"): 1 - r["B_BR_NO_CHARM"],
    }
    for h in BOTTOM_SPECIES:
        expect[h, "Ds+"] = r["B_N_DS"]
        if h != "anti-Lambda_b0":
            expect[h, "anti-Lambda_c-"] = r["B_N_LC"]
        for c in DECAY_SPECIES:
            assert charm(h, c) == pytest.approx(
                expect.get((h, c), 0.0), rel=1e-9, abs=1e-12
            ), (h, c)
    both = lambda c: (charm("B+", c) + charm("B0", c)) / 2
    assert both("D-") == pytest.approx(r["B_N_DPM"], rel=1e-9)
    assert both("anti-D0") == pytest.approx(r["B_N_D0"], rel=1e-9)


def test_bottom_in_a_source():
    """In the pp-dominated source (setups.pp_source), the bottom hadrons add
    charm hadrons (measured: 2.0 % in energy) and neutrinos (0.024 %). They
    add most to the tau neutrinos (33 %, from the tau+ modes and the Ds of
    the decays). The protons lose a little more energy (1.9e-6). With the
    switch off, or without the charm hadrons that the decays need, the
    bottom hadrons change nothing."""
    on = pp_source()
    E, En = on.get_egrid_had(), on.get_egrid_neutrinos()
    got = lambda a: {
        "charm": energy(a.get_charm_hadrons(), E),
        "nu": energy(a.get_neutrinos(), En),
        "nu_tau": energy(a.get_tau_neutrinos(), En),
        "anti-nu_tau": energy(a.get_tau_anti_neutrinos(), En),
        "protons": energy(a.get_protons(), E),
    }
    with_b = got(on)
    assert on.get_process_bottom()
    off = pp_source(bottom=False)
    without = got(off)
    assert not off.get_process_bottom()
    for name in ("charm", "nu", "nu_tau", "anti-nu_tau"):
        assert with_b[name] > without[name], name
    assert 1.0 < with_b["nu"] / without["nu"] < 1.01
    assert with_b["nu_tau"] / without["nu_tau"] > 1.2
    assert 0 < 1 - with_b["protons"] / without["protons"] < 1e-4
    no_charm = pp_source(charm=False).get_neutrinos()
    neither = pp_source(charm=False, bottom=False).get_neutrinos()
    np.testing.assert_array_equal(no_charm, neither)


def test_bottom_parts_are_what_the_bottom_hadrons_add():
    """The getters of the bottom hadrons' products give the difference between
    runs with and without these hadrons, in each bin. The rounding of the sums
    of the component limits this (SUM_RTOL). In the run with them, the protons
    lose a little more energy, so they make fewer other charm hadrons. The
    steps are too short for this to show: it falls as the step (measured for
    the charm hadrons: 9e-3 of the part at dt = 1e2, 5e-5 at 1 and 6e-10 at
    1e-2)."""
    on, off = (
        hadronic_source(
            10.0,
            0,
            1e10,
            electrons=False,
            photopion=False,
            pp=True,
            bottom=bottom_on,
        )
        for bottom_on in (True, False)
    )
    for a in (on, off):
        a.set_solver_time_step(1e-2)
        protons = power_law(1.0, 1e12, 1e18)(a.get_egrid_had())
        a.set_current_densities_protons(protons)
        evolve(a, 3)
    for part, whole in PARTS["bottom"].items():
        made, total = getattr(on, part)(), getattr(on, whole)()
        assert made.any() and not getattr(off, part)().any(), part
        added = total - getattr(off, whole)()
        assert np.all(np.abs(added - made) <= SUM_RTOL * total), part


# ------------------------------------ injected hadrons that decay at once
# The share of these hadrons that turns into the antiparticle before the decay.
BOTTOM_MIXING = {"B0": "MIX_B0", "B0_s": "MIX_BS"}
# A particle and its antiparticle differ in these names.
CONJUGATES = {
    a: b
    for pair in (
        ("pi+", "pi-"),
        ("mu+L", "mu-R"),
        ("mu+R", "mu-L"),
        ("K+", "K-"),
        ("e-", "e+"),
        ("nu_e", "anti-nu_e"),
        ("nu_mu", "anti-nu_mu"),
        ("nu_tau", "anti-nu_tau"),
        ("D+", "D-"),
        ("D0", "anti-D0"),
        ("Ds+", "Ds-"),
        ("Lambda_c+", "anti-Lambda_c-"),
    )
    for a, b in (pair, pair[::-1])
}


def conjugate(made):
    return {CONJUGATES.get(p, p): v for p, v in made.items()}


@pytest.fixture(scope="module")
def at_once_products(bottom_tables):
    """The number and the energy of each product per decay, in units of the
    energy of the parent. Those of the eta and the hyperons follow from the
    modes of PDG 2026 (eta.products, hyp.products). Those of the bottom hadrons
    are the tables of the code, which test_bottom_decay_tables checks."""
    H = hyperon_production
    made = {y: H.products(y, H.estar_function()) for y in HYPERONS}
    made["eta"] = dict(eta_production.products_per_eta())
    for d in made.values():
        n, e = d.pop("ee", (0.0, 0.0))
        d["e-"] = d["e+"] = (n, e / 2)
    names = PRODUCTS + DECAY_SPECIES
    for h, parent in enumerate(BOTTOM_SPECIES):
        made[parent] = dict(zip(names, bottom_tables["direct"][h]))
    out = {}
    for name, (parent, anti) in AT_ONCE.items():
        d = {p: np.array(v, float) for p, v in made[parent].items()}
        c = conjugate(d)
        if anti:
            d, c = c, d
        if parent in BOTTOM_MIXING:
            x = float(bottom.CONST[BOTTOM_MIXING[parent]])
            d = {p: (1 - x) * d[p] + x * c[p] for p in d}
        out[name] = d
    return out


def at_once_box(dt=1e3, **switches):
    """The box has no interactions, and the hadrons and muons that the decays
    make do not decay."""
    stable = dict.fromkeys(
        ("muon_decay", "neutron_decay", "kaon_decay", "charm_decay"), False
    )
    return decay_box(dt, **({"pion_dalitz_decay": False} | stable | switches))


def test_injected_hadrons_that_decay_at_once(at_once_products):
    """Hadrons of 1e15 eV enter the box. In the same step, each gives the
    numbers of its products (to 1e-9) and their energies (to 1e-4, or to 5e-6
    of the energy of the parent, because the pages take the e+ e- pairs of
    Sigma0 -> Lambda e+ e- as massless). With the decay of the pi0 on, each
    pi0 adds two photons
    (test_pi0_decay_photons_carry_the_energy_of_the_pions). The switches of
    the eta and the hyperons of the interactions are off. The totals are the
    same with and without the components (parse_sed), and no component of an
    origin holds these products."""
    dt, E0 = 1e3, 1e15
    boxes = [
        (pions, at_once_box(dt, pion_decay=pions, eta=False, hyperons=False))
        for pions in (False, True)
    ]
    getters = PRODUCT_GETTERS | CHARM_GETTERS
    grids = {
        "gamma": "photons",
        **dict.fromkeys(("e-", "e+"), "lep"),
        **{p: "neutrinos" for p in getters if "nu_" in p},
    }
    for name, made in at_once_products.items():
        for pions, a in boxes:
            q = line(1.0, E0)(a.get_egrid_had())
            norm = dt * np.array([number(q), energy(q, a.get_egrid_had())])
            for parse_sed in (True, False):
                a.clear_am3()
                a.set_process_parse_sed(parse_sed)
                inject(a, name, q)
                a.evolve_step()
                for product, getter in getters.items():
                    n, e = made.get(product, (0.0, 0.0))
                    if pions:
                        if product != "gamma":
                            continue
                        n0, e0 = made.get("pi0", (0.0, 0.0))
                        n, e = n + 2 * n0, e + np.cosh(DLNE / 2) * e0
                    grid = grids.get(product, "had")
                    E = getattr(a, "get_egrid_" + grid)()
                    x = getattr(a, getter)()
                    what = (name, product, pions, parse_sed)
                    got = np.array([number(x), energy(x, E)]) / norm
                    assert got[0] == pytest.approx(n, rel=1e-9, abs=1e-12), what
                    assert got[1] == pytest.approx(e, rel=1e-4, abs=5e-6), what
                for getter, x in dump_state(a).items():
                    if re.search(
                        r"^get_(?!t_).*_(photopion|proton_proton)$", getter
                    ):
                        assert not np.any(x), (name, getter)


def test_products_of_hadrons_at_once_act_as_injected_particles():
    """One run injects all hadrons that decay at once. The other injects their
    decay products. The products of a step come from a box in which they do
    not decay. (No getter gives the pi0, so this run injects their photons and
    e+-.) With all decays, cooling and escape on, the two runs agree in every
    output (to 1e-6, because most sums of a step are in Float32). The only
    exceptions are the outputs for the particles of an injection or of the
    pi0, such as the pairs of its Dalitz decay."""
    dt = 1e2

    def rates(a):
        return power_law(1.0, 1e13, 1e16)(a.get_egrid_had())

    products = {}
    for pions in (False, True):
        a = at_once_box(dt, pion_decay=pions, pion_dalitz_decay=True)
        for s, name in enumerate(AT_ONCE):
            inject(a, name, (s + 1.0) * rates(a))
        a.evolve_step()
        for product, getter in (PRODUCT_GETTERS | CHARM_GETTERS).items():
            if pions == (product in ("gamma", "e-", "e+")):
                name = getter.removeprefix("get_")
                products[name] = getattr(a, getter)() / dt
    runs = []
    for by_hand in (False, True):
        a = new(off=ADDED_LEPTONIC, dt=dt, photopion=False, pp=False)
        a.set_mag_field(1.0)
        a.set_escape_timescale(1e4)
        if by_hand:
            for name, q in products.items():
                inject(a, name, q)
        else:
            for s, name in enumerate(AT_ONCE):
                inject(a, name, (s + 1.0) * rates(a))
        runs.append(dump_state(evolve(a, 4)))
    compared = 0
    for getter, x in runs[0].items():
        if re.search("inject|from_pi0|dalitz", getter) or not np.any(x):
            continue
        compared += 1
        np.testing.assert_allclose(
            runs[1][getter],
            x,
            rtol=1e-6,
            atol=1e-12 * np.max(np.abs(x)),
            err_msg=getter,
        )
    assert compared > 200


def test_hadrons_at_once_follow_their_rates_and_the_grid(at_once_products):
    """A step computes the decay products only after a change of a rate
    (InjectedDecays). So a new rate, the rate 0 and a new grid must each take
    effect in the next step. On a larger grid, the decay tables must reach
    down to lower energy fractions. The photons of eta of the highest energy
    show this: far below it, their number per unit energy is flat, so the
    number per bin grows as E (to 1e-5). The two lowest bins of the photon
    grid stay empty."""
    a = at_once_box(1.0, pion_decay=False)
    per_decay = at_once_products["Xi_minus"]["pi-"][0]
    for grid in (GRID_TO_1E21_EV, (1e-8, 1e2, 1e22)):
        a.update_energy_grid(*grid)
        quiet(a.init_kernels)
        E, Eg = a.get_egrid_had(), a.get_egrid_photons()
        q = line(1.0, 1e15)(E)
        made = []
        for rate in (1.0, 1.0, 3.0, 0.0):
            before = number(a.get_pion_minus())
            inject(a, "Xi_minus", rate * q)
            a.evolve_step()
            made.append(number(a.get_pion_minus()) - before)
        np.testing.assert_allclose(
            made, per_decay * number(q) * np.array([1, 1, 3, 0]), 1e-9
        )
        a.clear_am3()
        inject(a, "eta", line(1.0, E[-1])(E))
        a.evolve_step()
        low = a.get_photons()[Eg < 1e-4 * E[-1]][2:]
        np.testing.assert_allclose(low[1:] / low[:-1], np.exp(DLNE), 1e-5)


def test_injected_hadrons_at_once_need_no_process():
    """Without the processes of the kaons and charm hadrons, init_kernels
    builds no table of their decays. The eta and the hyperons need none. The
    charm hadrons and kaons of the bottom hadrons do, so evolve_step raises
    and changes nothing."""
    off = dict.fromkeys(("eta", "hyperons", "bottom", "kaons", "charm"), False)
    a = decay_box(1.0, pion_decay=False, **off)
    q = line(1.0, 1e15)(a.get_egrid_had())
    for name, (parent, _) in AT_ONCE.items():
        a.clear_am3()
        inject(a, name, q)
        if parent not in BOTTOM_SPECIES:
            a.evolve_step()
            assert number(a.get_pion_plus() + a.get_pion_minus()) > 0.0, name
            continue
        state = dump_state(a)
        with pytest.raises(Exception, match="injected charm hadrons cannot"):
            a.evolve_step()
        for getter, value in dump_state(a).items():
            np.testing.assert_array_equal(value, state[getter], getter)


# ------------------------------------ neutrinos by parent
NU_FLAVOURS = [
    "electron_neutrinos",
    "electron_anti_neutrinos",
    "muon_neutrinos",
    "muon_anti_neutrinos",
]
ORIGINS = ["photopion", "proton_proton"]
GG = "gamma_gamma"


def parents(f, o):
    """The interactions' pions make only nu_mu and anti-nu_mu."""
    if o == GG:
        return ["pion", "muon"] if f.startswith("muon") else ["muon"]
    made = ["pion"] if f.startswith("muon") else []
    return (
        made
        + ["muon", "kaon", "eta"]
        + (["hyperon"] if o == "proton_proton" else [])
        + ["charm"]
    )


def nu_sources(a, f):
    parts = sum(
        getattr(a, f"get_{f}_{p}_decay_{o}")()
        for o in ORIGINS + [GG]
        for p in parents(f, o)
    )
    if f == "electron_anti_neutrinos":
        parts = parts + a.get_electron_anti_neutrinos_neutron_decay()
    return parts


def test_neutrino_totals_are_the_sums_of_their_sources():
    """A solver evolves each flavor's total on its own. At every step, the total
    is the sum of the flavor's source getters, to 1e-14 of each bin and of
    the peak. This holds with all processes on. It also holds after the test
    switches off neutron decay, kaons, charm hadrons, photo-pion production
    and pp collisions in turn. Their neutrinos then go on escaping with the
    totals (measured: at most 2.5e-15)."""
    a = hadronic_source(
        100.0, 0, 1e10, pion_syn=True, muon_syn=True, kaons=True, charm=True
    )
    switched_off = {
        8: "neutron_decay",
        12: "kaons",
        16: "charm",
        20: "photopion",
        24: "pp",
    }
    for step in range(32):
        if step in switched_off:
            getattr(a, "set_process_" + switched_off[step])(False)
        evolve(a, 1)
        for f in NU_FLAVOURS:
            total = getattr(a, f"get_{f}")()
            assert total.max() > 0
            np.testing.assert_allclose(
                nu_sources(a, f),
                total,
                rtol=1e-14,
                atol=1e-14 * total.max(),
                err_msg=f"{f}, step {step}",
            )


def test_neutrinos_grow_by_the_decays_of_their_parents(
    kaon_decay_tables, charm_decay_tables
):
    """With neutrinos that do not escape, each flavor grows in a step by the
    decays of its parents in that step.

    The growth follows to 3e-4 (measured: 1.8e-5 for the nu_e, 1.4e-4 for the
    nu_mu), not closer, because of AM3's kernels of pion and muon decay. On the
    grid, these make 1.00076 nu_mu per pi+ decay and 0.9967 to 1.00003 neutrinos
    per muon decay. The pions of protons below 11 GeV
    (set_process_pp_low_energy) are off, because they decay below the grid,
    with no parent on it."""
    a = hadronic_source(
        100.0,
        0,
        1e10,
        pion_syn=True,
        muon_syn=True,
        pp_low_energy=False,
        kaons=True,
        charm=True,
    )
    a.set_t_neutrino_escape(np.full(a.get_grid_size_neutrinos(), 1e100))
    E = a.get_egrid_had() / 1e9
    t_pi, t_mu = a.get_t_pion_decay(), a.get_t_muon_decay()
    t_K = a.get_t_kaon_decay()
    t_D, t_D0 = a.get_t_D_plus_decay(), a.get_t_D_zero_decay()
    t_Ds, t_Lc = a.get_t_Ds_decay(), a.get_t_Lambda_c_decay()
    mu_plus = [("get_mu_plus_left", t_mu), ("get_mu_plus_right", t_mu)]
    mu_minus = [("get_mu_minus_left", t_mu), ("get_mu_minus_right", t_mu)]
    direct = {
        "electron_neutrinos": mu_plus,
        "electron_anti_neutrinos": mu_minus
        + [("get_neutrons", a.get_t_neutron_decay())],
        "muon_neutrinos": [("get_pion_plus", t_pi)] + mu_minus,
        "muon_anti_neutrinos": [("get_pion_minus", t_pi)] + mu_plus,
    }
    kaons = {
        "K+": ("get_kaon_plus", t_K),
        "K-": ("get_kaon_minus", t_K),
        "KS": ("get_kaon_0S", E / M_K0 * TAU_KS),
        "KL": ("get_kaon_0L", E / M_K0 * TAU_KL),
    }
    charm = {
        "D+": ("get_D_plus", t_D),
        "D-": ("get_D_minus", t_D),
        "D0": ("get_D_zero", t_D0),
        "anti-D0": ("get_anti_D_zero", t_D0),
        "Ds+": ("get_Ds_plus", t_Ds),
        "Ds-": ("get_Ds_minus", t_Ds),
        "Lambda_c+": ("get_Lambda_c_plus", t_Lc),
        "anti-Lambda_c-": ("get_anti_Lambda_c_minus", t_Lc),
    }
    # In the kaon table, the neutrino flavors start at PR_NUE of
    # model/decay_particles.mojo.
    kaon_nu = {f: 9 + k for k, f in enumerate(NU_FLAVOURS)}
    charm_nu = dict(
        zip(NU_FLAVOURS, ("nu_e", "anti-nu_e", "nu_mu", "anti-nu_mu"))
    )

    def decays(getter, t):
        return np.sum(getattr(a, getter)() / t)

    def charm_decays(product):
        return sum(
            decays(*charm[s]) * per_decay(charm_decay_tables, s, product)
            for s in charm
        )

    def made(f):
        return (
            sum(decays(*d) for d in direct[f])
            + sum(
                decays(*kaons[s])
                * np.sum(kaon_decay_tables[KAONS.index(s), kaon_nu[f]])
                for s in kaons
            )
            + charm_decays(charm_nu[f])
        )

    dt = a.get_solver_time_step()
    before = {f: getattr(a, f"get_{f}")() for f in NU_FLAVOURS}
    for _ in range(3):
        evolve(a, 1)
        for f in NU_FLAVOURS:
            n = getattr(a, f"get_{f}")()
            assert np.sum(n - before[f]) == pytest.approx(
                dt * made(f), rel=3e-4
            ), f
            before[f] = n


# ------------------------------------ neutrino oscillation
# The page is tests/literature_checks/neutrino_oscillation/README.md, and the
# module neutrino_oscillation.py derives its two tables.
neutrino_oscillation = load_derivation("neutrino_oscillation")
OSCILLATED = ["electron", "muon", "tau"]


def page_probabilities(inverted):
    head = "Inverted" if inverted else "Normal"
    rows = neutrino_oscillation.table_rows(rf"| {head} ordering | to $\nu_e$ |")
    return np.array(rows, float)


def test_oscillation_probabilities():
    """The P_ab of get_neutrino_oscillation_probabilities are the page's
    table (to its three decimals), for the normal ordering by default and for
    the inverted one after set_neutrino_mass_ordering_inverted. Each table is
    symmetric, and its rows and columns add up to one (to 1e-15)."""
    a = new(init=False)
    assert not a.get_neutrino_mass_ordering_inverted()
    tables = []
    for inverted in (False, True):
        a.set_neutrino_mass_ordering_inverted(inverted)
        assert a.get_neutrino_mass_ordering_inverted() == inverted
        P = np.array(a.get_neutrino_oscillation_probabilities()).reshape(3, 3)
        np.testing.assert_allclose(P, page_probabilities(inverted), atol=5e-4)
        np.testing.assert_allclose(P, P.T, rtol=1e-15)
        np.testing.assert_allclose(P.sum(axis=0), 1.0, rtol=1e-15)
        np.testing.assert_allclose(P.sum(axis=1), 1.0, rtol=1e-15)
        assert np.all(P > 0)
        tables.append(P)
    # Only sin^2(theta_23) differs, so the nu_e row keeps P_ee.
    assert tables[0][0, 0] == tables[1][0, 0]
    assert np.abs(tables[0] - tables[1]).max() > 3e-3


NU_GETTER = re.compile(
    r"get_(?:(electron|muon|tau)_(anti_)?)?neutrinos(_\w+)?$"
)


def test_every_neutrino_getter_takes_oscillated():
    """Every getter of a neutrino spectrum takes the keyword `oscillated`,
    and no other argument. Some getters give one flavor, and the others give
    all flavors. The total and each origin and parent have a getter for all
    three flavors, of the neutrinos and of the antineutrinos. Neutron decay
    has those of the antineutrinos only. The source has photo-hadronic
    interactions, pp collisions and photon-photon collisions, with kaons, eta
    mesons, hyperons, charm and bottom hadrons: each component holds neutrinos.

    Without the keyword, a getter gives zeros for a flavor that the source
    does not make. These are the nu_tau without charm or bottom decays, the nu_e
    of the pion decays, and the anti-nu_mu and anti-nu_tau of neutron decay. The
    nu_tau of the origins `_photopion` and `_proton_proton` are those of their
    charm decays. oscillated=False is the default.

    With oscillated=True, a getter of one flavor gives sum_a P_ab n_a of the
    three flavors a that the getters of the same name give (to 1e-14).

    For a getter of all flavors, the keyword changes nothing. The six
    oscillated flavors of its name add up to it."""
    a = hadronic(True, pp_density=1e10, charm=True)
    P = np.array(a.get_neutrino_oscillation_probabilities()).reshape(3, 3)
    names = [n for n in dir(a) if NU_GETTER.match(n)]
    parts = {n: NU_GETTER.match(n).groups(default="") for n in names}
    one = [n for n in names if parts[n][0]]
    # The test must not pass without getters of both kinds.
    assert one and len(one) < len(names)
    suffixes = sorted({parts[n][2] for n in one})
    assert set(one) == {
        f"get_{f}_{anti}neutrinos{s}"
        for s in suffixes
        for anti in ("", "anti_")
        for f in OSCILLATED
        if anti or s != "_neutron_decay"
    }
    zero = np.zeros(len(a.get_egrid_neutrinos()))
    get = lambda f, anti, s, **kw: (
        getattr(a, f"get_{f}_{anti}neutrinos{s}")(**kw)
        if f"get_{f}_{anti}neutrinos{s}" in names
        else zero
    )
    filled = set()
    for name in names:
        getter = getattr(a, name)
        default = getter()
        np.testing.assert_array_equal(getter(oscillated=False), default)
        for wrong in ({"oscillated": 1}, {"oscillated": None}, {"mixed": True}):
            with pytest.raises(Exception, match=name):
                getter(**wrong)
        with pytest.raises(Exception, match="positional"):
            getter(True)
        f, anti, s = parts[name]
        if not f:
            np.testing.assert_array_equal(getter(oscillated=True), default)
            np.testing.assert_allclose(
                sum(
                    get(g, k, s, oscillated=True)
                    for g in OSCILLATED
                    for k in ("", "anti_")
                ),
                default,
                rtol=1e-12,
                atol=1e-14 * default.max(),
                err_msg=name,
            )
            continue
        made = (
            (f != "tau" or s in ("", "_photopion", "_proton_proton"))
            and (f != "electron" or "_pion_decay" not in s)
            and (f == "electron" or s != "_neutron_decay")
        ) or bool(re.search("_(charm|bottom)_decay", s))
        assert (default.max() > 0) == made, name
        if made:
            filled.add(s)
        if f == "tau" and s in ("_photopion", "_proton_proton"):
            np.testing.assert_array_equal(
                default, get("tau", anti, "_charm_decay" + s)
            )
        raw = [get(g, anti, s) for g in OSCILLATED]
        want = sum(P[k, OSCILLATED.index(f)] * raw[k] for k in range(3))
        assert want.max() > 0, name
        np.testing.assert_allclose(
            getter(oscillated=True),
            want,
            rtol=1e-14,
            atol=1e-14 * want.max(),
            err_msg=name,
        )
    assert filled == set(suffixes)


# ------------------------------------ the parts of the components
def magnetic_alone():
    return magnetic_box(
        power_law(1e10, 1e16, 1e20),
        10.0,
        1e3,
        electron_syn=True,
        electron_compton=True,
        quantum_syn_cooling=True,
    )


def double_alone():
    soft, hard = power_law(1e10, 1e-3, 1.0), power_law(1e3, 1e6, 1e9)
    a = new(off=DPP_ALONE, dt=1e3, electron_syn=True, electron_compton=True)
    a.set_mag_field(1.0)
    e = a.get_egrid_photons() / MEC2_EV
    a.set_current_densities_photons(soft(e) + hard(e))
    return a


def gg_hadrons_alone():
    a = new(
        off=DECAY_ALONE
        + (
            "muon_pair_production",
            "pion_pair_production",
            "neutral_pion_pair_production",
        ),
        dt=1e3,
    )
    a.set_mag_field(1.0)
    n = power_law(1e10, 1e3, 1e17)(a.get_egrid_photons())
    a.set_current_densities_photons(n)
    return a


def pp_low_alone():
    """AM3's model makes the pi0 of the protons above 9.6 GeV."""
    off = ("photopion", "bethe_heitler", "eta", "hyperons", "kaons", "charm")
    a = new(off=off, dt=1e3, pp=True, pp_emission_pi0_into_cascade=True)
    a.set_mag_field(1.0)
    a.set_pp_target_proton_density(1e10)
    E = a.get_egrid_had()
    a.set_injection_rate_protons(np.where(E < 9.5e9, 1.0, 0.0))
    return a


@pytest.mark.parametrize(
    "process, source",
    [
        ("magnetic_pair_production", magnetic_alone),
        ("double_pair_production", double_alone),
        ("gamma_gamma_hadrons", gg_hadrons_alone),
        ("pp_low_energy", pp_low_alone),
    ],
)
def test_a_part_alone_is_its_component(process, source):
    """With the other sources of a component off, the part of a process is the
    whole component, also after some steps of cooling, escape, radiation and
    decay. The two agree to 1e-14, because a component of the neutrinos adds up
    two arrays, and its part is one. With the process off, the part is zero."""
    a = evolve(source(), 5)
    for part, whole in PARTS[process].items():
        n = getattr(a, whole)()
        assert n.any(), whole
        np.testing.assert_allclose(getattr(a, part)(), n, 1e-14, err_msg=part)
    off = source()
    getattr(off, "set_process_" + process)(False)
    evolve(off, 5)
    for part in PARTS[process]:
        assert not getattr(off, part)().any(), part


def test_dalitz_pairs_of_injected_pions():
    """No component holds the e+- of the pi0 that the user injects. The getter
    of the Dalitz pairs gives them, here all e+- of the box."""
    a = new(off=PI0_ALONE, dt=1e3, electron_syn=True, electron_compton=True)
    a.set_mag_field(1.0)
    a.set_injection_rate_pi0(power_law(1.0, 1e12, 1e16)(a.get_egrid_had()))
    evolve(a, 5)
    pairs = a.get_pairs_pion_dalitz()
    assert pairs.any()
    np.testing.assert_array_equal(pairs, a.get_pairs())
    for origin in ("photopion", "proton_proton"):
        assert not getattr(a, f"get_pairs_{origin}")().any()


def test_parts_in_a_source_with_all_processes():
    """Each part holds particles, and never more than its component. The pairs
    of the pi0 Dalitz decays are in the components of the origins of their pi0.
    The components still add up to the totals, because no sum takes a part.
    Steps with parse_sed off do not evolve the parts. Once it is on again, they
    start from zero, as the components do. So after one step, the neutrons of
    the pp collisions are those of this step. That is the growth of all
    neutrons (here from pp collisions to 1e-5) and the few that leave."""
    a = hadronic_source(
        100.0,
        6,
        1e10,
        pp=True,
        quantum_syn=True,
        quantum_syn_cooling=True,
        pp_emission_pi0_into_cascade=True,
    )
    origins = ("photopion", "proton_proton", "annihilation")
    photons = ("photo_pion", "proton_proton", "annihilation")
    rows = [(p, (w,)) for d in PARTS.values() for p, w in d.items()]
    rows.append(
        ("get_pairs_pion_dalitz", tuple(f"get_pairs_{o}" for o in origins))
    )
    rows += [
        (
            f"get_photons_pion_dalitz_pairs_{k}",
            tuple(f"get_photons_{o}_pairs_{k}" for o in photons),
        )
        for k in ("syn", "compton", "syn_compton")
    ]
    get = lambda names: sum(np.asarray(getattr(a, n)()) for n in names)
    for restart in (False, True):
        if restart:
            a.set_process_parse_sed(False)
            evolve(a, 1)
            before = number(a.get_neutrons())
            a.set_process_parse_sed(True)
            evolve(a, 1)
        for part, wholes in rows:
            n, whole = get((part,)), get(wholes)
            assert np.all(n >= 0) and n.any(), part
            assert np.all(n <= whole * (1 + 1e-12)), part
        if not restart:
            pairs = PAIR_COMPONENTS + ("get_electrons_neutron_decay",)
            for total, names, rtol in (
                ("get_pairs", pairs, 1e-11),
                ("get_photons_except_injected", PHOTON_COMPONENTS, SUM_RTOL),
            ):
                n = get((total,))
                sig = n > 1e-12 * n.max()
                np.testing.assert_allclose(
                    get(names)[sig], n[sig], rtol=rtol, err_msg=total
                )
    grown = number(a.get_neutrons()) - before
    assert grown < number(a.get_neutrons_proton_proton()) < 1.1 * grown
