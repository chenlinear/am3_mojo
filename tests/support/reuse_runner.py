"""Run a sequence of parameter settings with one am3 implementation.

usage: python tests/support/reuse_runner.py --impl IMPL --setup SETUP
       --mode MODE --out FILE.npz

  mode "reused": one AM3 object and one call of init_kernels(). Then, for each
                 set of settings: clear_am3() (not before the first), set the
                 parameters, evolve, dump all getters.
  mode "fresh":  a new AM3 object and init_kernels() for each set of settings.
  The next modes are wrong on purpose, for contrast in
  tests/plots/plot_reuse.py:
  mode "no_clear":        like "reused", but without any call of clear_am3().
  mode "no_escape_reset": like "reused", but without a new call of
                          set_escape_timescale() after clear_am3().
"""

import argparse, os, sys, time

import numpy as np

sys.path.insert(1, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from support.codata import C_CGS, ME_C2_EV, MP_C2_EV
from support.paths import new_am3
from support.runs import save_npz
from support.scenarios import (
    dump_state,
    exotic_switches,
    leptohadronic_switches,
    set_target_gas,
    sphere_volume,
    ssc_external_switches,
)

N_STEPS = 100
R = 3e14
V = sphere_volume(R)
T_LC = R / C_CGS
CONFIGS = [
    dict(
        B=300.0,
        t_esc=1.0,
        t_exp=3.0,
        n_pp=1e8,
        dt=3e-3,
        e=(3e41, 1e2, 1e3, 1e5, 1.8, 2.8),
        p=(1e46, 1e1, 1e1, 1e9, 2.0, 2.0),
    ),
    dict(
        B=30.0,
        t_esc=3.0,
        t_exp=10.0,
        n_pp=1e9,
        dt=1e-2,
        e=(1e42, 3e1, 3e1, 1e6, 2.2, 2.2),
        p=(3e45, 3e0, 3e0, 1e8, 2.3, 2.3),
    ),
    dict(
        B=1000.0,
        t_esc=0.5,
        t_exp=2.0,
        n_pp=0.0,
        dt=5e-3,
        e=(1e41, 1e3, 1e4, 1e7, 1.5, 3.0),
        p=(1e44, 1e2, 1e2, 1e10, 1.8, 1.8),
    ),
]
CONFIGS.append(dict(CONFIGS[0]))


def ssc_external_runs(a, c):
    """Only the runs with t_esc >= 1 set the arrays, so clear_am3 must reset
    them for the other runs."""
    a.set_electron_accel_factor(1e4 * c["t_esc"])
    if c["t_esc"] >= 1.0:
        eg = a.get_egrid_photons()
        kT = 7.0 + 3.0 * c["t_esc"]
        a.set_injection_rate_photons(
            eg**3 / np.expm1(np.minimum(eg / kT, 700.0)) * 1e-38
        )
        a.set_t_pair_extra_cooling(
            np.full(a.get_grid_size_lep(), 1e9 * c["t_exp"])
        )
        a.set_t_photon_escape(
            np.full(a.get_grid_size_photons(), 2.0 * c["t_esc"] * T_LC)
        )


def exotic_runs(a, c):
    """Every run sets the escape fractions, because clear_am3 keeps them (as
    AM3's does). Only the runs with t_esc >= 1 set the arrays, so clear_am3 must
    reset them for the other runs."""
    a.set_escape_fraction_neutral_particles(0.5 / c["t_esc"])
    a.set_escape_fraction_charged_particles(0.1 * c["t_esc"])
    if c["t_esc"] >= 1.0:
        nh, ng, nn = (
            a.get_grid_size_had(),
            a.get_grid_size_photons(),
            a.get_grid_size_neutrinos(),
        )
        lne = np.log(a.get_egrid_had() / (3e11 * c["t_esc"]))
        bump = np.exp(-0.5 * lne**2)
        a.set_injection_rate_pion_plus(1e-8 * bump)
        a.set_injection_rate_mu_minus_left(2e-8 * bump)
        a.set_injection_rate_electron_neutrinos(np.full(nn, 1e-12))
        a.set_injection_rate_kaon_plus(1e-8 * bump)
        a.set_injection_rate_D_plus(1e-8 * bump)
        a.set_injection_rate_Lambda(1e-8 * bump)
        a.set_injection_rate_B_plus(1e-8 * bump)
        a.set_injection_rate_tau_neutrinos(np.full(nn, 1e-12))
        a.set_current_densities_kaon_0L(1e-3 * bump)
        a.set_current_densities_protons(1e-3 * bump)
        a.set_current_densities_photons(np.full(ng, 1e-2))
        a.set_t_proton_extra_cooling(np.full(nh, 3e5 * c["t_exp"]))
        a.set_t_muon_escape(np.full(nh, 1e4 * c["t_esc"]))
        a.set_t_photon_extra_cooling(np.full(ng, 1e7 * c["t_exp"]))


# tests/unit/test_reuse.py runs these set-ups. The switches of blazar_simple are
# among those of the leptohadronic set-up. The exotic set-up builds the full
# gamma-gamma pair kernel, the one without the eight-bin approximation.
UNIT_SETUPS = {
    "leptohadronic": leptohadronic_switches,
    "ssc_external": ssc_external_switches,
    "exotic": exotic_switches,
}
# The figures of tests/plots/plot_reuse.py show leptohadronic_all. Its runs 1 and
# 4 are the scenario itself (tests/support/scenarios.py), because they have the
# scenario's parameters and its number of steps.
ALL_SETUPS = {"leptohadronic_all": leptohadronic_switches, **UNIT_SETUPS}
STEPS = {"leptohadronic_all": 300}
PER_RUN = {"ssc_external": ssc_external_runs, "exotic": exotic_runs}
HALFWAY = {"exotic": lambda a, c: a.set_mag_field(0.1 * c["B"])}


def apply_config(a, c, set_escape=True):
    a.set_mag_field(c["B"])
    if set_escape:
        a.set_escape_timescale(c["t_esc"] * T_LC)
    a.set_expansion_timescale(c["t_exp"] * T_LC)
    set_target_gas(a, c["n_pp"])
    # (in the order of leptohadronic_params, for the same bits)
    a.set_solver_time_step(c["dt"] * R / C_CGS)
    L, emin, eb, emax, i1, i2 = c["e"]
    a.set_powerlaw_injection_parameters_electrons(
        V, L, emin * ME_C2_EV, eb * ME_C2_EV, emax * ME_C2_EV, i1, i2, 1.0
    )
    L, emin, eb, emax, i1, i2 = c["p"]
    a.set_powerlaw_injection_parameters_protons(
        V, L, emin * MP_C2_EV, eb * MP_C2_EV, emax * MP_C2_EV, i1, i2, 1.0
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--impl", required=True)
    ap.add_argument("--setup", required=True, choices=list(ALL_SETUPS))
    ap.add_argument(
        "--mode",
        required=True,
        choices=["reused", "fresh", "no_clear", "no_escape_reset"],
    )
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    n_steps = STEPS.get(args.setup, N_STEPS)
    mode, res, t_init, t_run, a = args.mode, {}, 0.0, 0.0, None
    for k, c in enumerate(CONFIGS):
        if mode == "fresh" or a is None:
            a = new_am3(args.impl)
            ALL_SETUPS[args.setup](a)
            t0 = time.perf_counter()
            a.init_kernels()
            t_init += time.perf_counter() - t0
        elif mode != "no_clear":
            a.clear_am3()
        apply_config(a, c, set_escape=(mode != "no_escape_reset" or k == 0))
        if args.setup in PER_RUN:
            PER_RUN[args.setup](a, c)
        t0 = time.perf_counter()
        for s in range(n_steps):
            if s == n_steps // 2 and args.setup in HALFWAY:
                HALFWAY[args.setup](a, c)
            a.evolve_step()
        t_run += time.perf_counter() - t0
        for name, v in dump_state(a).items():
            res[f"{k}/{name}"] = v
    save_npz(
        args.out, **res, __init_s=np.array(t_init), __evolve_s=np.array(t_run)
    )


if __name__ == "__main__":
    main()
