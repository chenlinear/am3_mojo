"""Set-ups shared by the tests of tests/unit/."""

import functools

import numpy as np

from support.output import quiet
from support.paths import new_am3
from support.units import DLNE, MEC2_EV

# These processes are off so that the leptons' own synchrotron cooling and
# escape act alone (with the switches of a test).
LEPTONS_ALONE = (
    "hadronic",
    "electron_compton",
    "annihilation",
    "ssa",
    "proton_syn",
    "expansion",
    "adiabatic_cooling",
)
# Without radiation and escape as well, one process acts in a closed box.
CLOSED_BOX = LEPTONS_ALONE + ("electron_syn", "escape")
# The added processes of the e+- and photons. Gas annihilation is among them,
# because it also acts without gas, on the cold e+- below the grid.
ADDED_LEPTONIC = (
    "slow_electron_compton",
    "pair_annihilation",
    "triplet_pair_production",
    "magnetic_pair_production",
    "double_pair_production",
    "gas_annihilation",
)
# With these off, the decays act alone on the hadrons.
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
GAS_PHOTONS = ("gas_compton", "gas_pair_production")
# The grid reaches 1e21 eV for the kaons of the highest proton energies.
GRID_TO_1E21_EV = (1e-6, 1e2, 1e21)
PROTONS_TO_1E20_EV = (1e48, 1e46, 1e10, 1e10, 1e20, 2.0, 2.0, 1.0)
GAMMA_GAMMA_DT = 1e-3


def new(impl="mojo", off=(), dt=None, grid=None, init=True, **switches):
    a = new_am3(impl)
    a.set_verbosity_level(False)
    for name in off:
        getattr(a, "set_process_" + name)(False)
    for name, on in switches.items():
        getattr(a, "set_process_" + name)(on)
    if grid is not None:
        a.update_energy_grid(*grid)
    if dt is not None:
        a.set_solver_time_step(dt)
    if init:
        quiet(a.init_kernels)
    return a


def evolve(a, n):
    for _ in range(n):
        a.evolve_step()
    return a


def number(n):
    return np.sum(n) * DLNE


def energy(n, E):
    return np.sum(n * E) * DLNE


def line(n, E0):
    return lambda E: np.where(np.abs(np.log(E / E0)) < 0.05, n, 0.0)


def power_law(n0, emin, emax, s=2.0):
    return lambda E: np.where(
        (E >= emin) & (E <= emax), n0 * (E / emin) ** (1 - s), 0.0
    )


def per_ln_e(E):
    return np.where((E >= 1e9) & (E <= 1e12), 1e9 / E, 0.0)


def flat(emin, emax):
    return lambda E: np.where((E >= emin) & (E <= emax), 1.0, 0.0)


def triplet_box(ele, pho=None, dt=1.0):
    a = new(off=CLOSED_BOX + ("pair_annihilation",), dt=dt)
    E, Eg = a.get_egrid_lep(), a.get_egrid_photons()
    a.set_current_densities_electrons(ele(E))
    a.set_current_densities_photons(
        pho(Eg) if pho else line(1e14, 0.03 * MEC2_EV)(Eg)
    )
    n0 = (a.get_electrons(), a.get_photons())
    a.evolve_step()
    return a, n0


def pulse_source(dt):
    """Over the first steps, the cooling grows hundreds of times, because of
    inverse Compton scattering on the first synchrotron photons."""
    a = new(off=("hadronic",))
    a.set_mag_field(1.0)
    a.set_escape_timescale(1e6)
    a.set_solver_time_step(dt)
    a.set_powerlaw_injection_parameters_electrons(
        1e48, 1e46, 1e9, 1e9, 1e14, 2.0, 2.0, 1.0
    )
    return a


# ------------------------------------------------------------ the estimates
def electrons_in_1_gauss(off, dt):
    a = new(off=off, dt=dt, init=False)
    a.set_estimate_max_energies(True)
    quiet(a.init_kernels)
    a.set_mag_field(1.0)
    a.set_escape_timescale(1e6)
    a.set_powerlaw_injection_parameters_electrons(
        1e48, 1e46, 1e9, 1e9, 1e16, 2.0, 2.0, 1.0
    )
    return a


# ------------------------------------------------------------ the solver
def cooling_jump(t_mid, t_esc_mid=1e8, n0=None, off=()):
    """Electrons cool in 1e3 s per e-fold above 1e10 eV and in t_mid from 1e8
    to 1e10 eV. So |A| jumps 1e3 / t_mid times between two bins. The matrix
    threshold of 0.5 keeps the bins above the jump out of a Chang & Cooper
    window, whose cells the windows below do not read. They take its outflow
    instead."""
    a = new(off=LEPTONS_ALONE + ("electron_syn",) + off, dt=100.0, init=False)
    a.set_solver_threshold_matrix(0.5)
    quiet(a.init_kernels)
    E = a.get_egrid_lep()
    t_cool = np.where(E > 1e10, 1e3, np.where(E > 1e8, t_mid, 1e7))
    t_esc = np.where(E > 1e10, 1e8, t_esc_mid)
    a.set_t_pair_extra_cooling(t_cool)
    a.set_t_pair_escape(t_esc)
    q = flat(1.2e10, 1e11)(E)
    if n0 is None:
        a.set_injection_rate_electrons(q)
    else:
        a.set_current_densities_electrons(n0(E))
    return a, E, q, t_cool, t_esc


def window_after_its_source(t_esc, off):
    """The electrons are in a Chang & Cooper window at a Courant number of 7
    (steps of 1e3 s)."""
    a = new(off=LEPTONS_ALONE + ("electron_syn",) + off, dt=1e3)
    E = a.get_egrid_lep()
    a.set_t_pair_extra_cooling(np.full(E.size, 1429.0))
    a.set_t_pair_escape(np.full(E.size, t_esc))
    a.set_injection_rate_electrons(np.exp(-0.5 * np.log(E / 1e10) ** 2))
    evolve(a, 30)
    a.set_injection_rate_electrons(np.zeros(E.size))
    return a


# ------------------------------------------------------------ gamma-gamma
def gamma_gamma_box(off):
    a = new(
        off=CLOSED_BOX + off, dt=GAMMA_GAMMA_DT, init=False, annihilation=True
    )
    a.set_optimize_annihilation_pair_emission(False)
    quiet(a.init_kernels)
    return a


def gamma_gamma_pairs(a, photons):
    """The pairs of a step come from the photons that the loss rates of the
    step before absorb. So the pairs are those of the second step."""
    a.clear_am3()
    a.set_current_densities_photons(photons)
    a.evolve_step()
    absorbed = a.get_photons() * GAMMA_GAMMA_DT / a.get_t_photon_annihilation()
    before = a.get_pairs()
    a.evolve_step()
    return absorbed, a.get_pairs() - before


# ------------------------------------------------------------ Bethe-Heitler
def bethe_heitler_share(a, protons, photons):
    a.clear_am3()
    a.set_current_densities_protons(protons)
    a.set_current_densities_photons(photons)
    a.evolve_step()
    Eh, El = a.get_egrid_had(), a.get_egrid_lep()
    lost = energy(protons / a.get_t_proton_bethe_heitler(), Eh) * 1e-3
    return energy(a.get_pairs_bethe_heitler(), El) / lost


def hadronic_source(bfield, steps, pp_density=0.0, electrons=True, **kw):
    a = new(grid=GRID_TO_1E21_EV, **kw)
    a.set_mag_field(bfield)
    a.set_escape_timescale(1e5)
    # This time step is stable for fast-cooling pions.
    a.set_solver_time_step(1e2)
    a.set_pp_target_proton_density(pp_density)
    a.set_target_electron_density(pp_density)
    a.set_powerlaw_injection_parameters_protons(*PROTONS_TO_1E20_EV)
    if electrons:
        a.set_powerlaw_injection_parameters_electrons(
            1e47, 1e46, 1e7, 1e7, 1e12, 2.0, 2.0, 1.0
        )
    return evolve(a, steps)


@functools.lru_cache(maxsize=1)
def pp_source(**switches):
    return hadronic_source(
        10.0, 20, 1e10, electrons=False, photopion=False, pp=True, **switches
    )


# The pair components add up to all pairs.
PAIR_COMPONENTS = (
    "get_pairs_injected",
    "get_pairs_bethe_heitler",
    "get_pairs_annihilation",
    "get_pairs_photopion",
    "get_pairs_proton_proton",
    "get_pairs_triplet",
    "get_pairs_target_gas",
)

# The photon components add up to all photons except the injected ones
# (get_photons_except_injected).
PHOTON_COMPONENTS = (
    "get_photons_injected_electrons_syn",
    "get_photons_injected_electrons_compton",
    "get_photons_bethe_heitler_pairs_syn",
    "get_photons_bethe_heitler_pairs_compton",
    "get_photons_annihilation_pairs_syn",
    "get_photons_annihilation_pairs_compton",
    "get_photons_photo_pion_pairs_syn",
    "get_photons_photo_pion_pairs_compton",
    "get_photons_proton_proton_pairs_syn",
    "get_photons_proton_proton_pairs_compton",
    "get_photons_pi0_decay_photopion",
    "get_photons_pi0_decay_proton_proton",
    "get_photons_protons_syn",
    "get_photons_protons_compton",
    "get_photons_pions_syn",
    "get_photons_pions_compton",
    "get_photons_muons_syn",
    "get_photons_muons_compton",
    "get_photons_slow_electron_compton",
    "get_photons_pair_annihilation",
    "get_photons_triplet_pairs_syn",
    "get_photons_triplet_pairs_compton",
    "get_photons_pi0_decay_gamma_gamma",
    "get_photons_bremsstrahlung",
    "get_photons_gas_annihilation",
    "get_photons_gas_compton",
    "get_photons_target_gas_pairs_syn",
    "get_photons_target_gas_pairs_compton",
    "get_photons_neutron_decay_electrons_syn",
    "get_photons_neutron_decay_electrons_compton",
    "get_photons_kaons_syn",
    "get_photons_kaons_compton",
    "get_photons_charm_syn",
    "get_photons_charm_compton",
)

# A part holds what one process adds to a component (model/particles.mojo). No
# sum over the components takes it. Each process has the getters of its parts
# and of their components.
NEUTRINOS = ("neutrinos",) + tuple(
    f"{flavor}_{kind}"
    for flavor in ("electron", "muon", "tau")
    for kind in ("neutrinos", "anti_neutrinos")
)


def _pair_parts(name):
    return {f"get_pairs_{name}": "get_pairs_annihilation"} | {
        f"get_photons_{name}_pairs_{k}": f"get_photons_annihilation_pairs_{k}"
        for k in ("syn", "compton", "syn_compton")
    }


def _pion_parts(origin, name):
    products = ("pions", "pion_plus", "pion_minus", "photons_pi0_decay")
    return {
        f"get_{p}_{origin}_{name}": f"get_{p}_{origin}"
        for p in products + NEUTRINOS[:5]
    }


PARTS = {
    "magnetic_pair_production": _pair_parts("magnetic"),
    "double_pair_production": _pair_parts("double"),
    "gamma_gamma_hadrons": _pion_parts("gamma_gamma", "hadrons"),
    "pp_low_energy": _pion_parts("proton_proton", "low_energy"),
    "pp_neutrons": {"get_neutrons_proton_proton": "get_neutrons"},
    "bottom": {
        "get_charm_hadrons_bottom_decay_proton_proton": "get_charm_hadrons"
    }
    | {
        f"get_{nu}_bottom_decay_proton_proton": f"get_{nu}_charm_decay_proton_proton"
        for nu in NEUTRINOS
    },
}
