"""The program prints what one step of decays hands from kaons or charm hadrons
to their products (tests/unit/test_added_processes.py).

Each run starts from a bump of one species and one population. The populations
are the hadrons of the photo-hadronic interactions (0), those of pp collisions
(1) and those that the user sets (2). Only the third has a setter, so the
harness writes the other two into their arrays. Decay products come from the
parents left after a step (kept as in AM3). So the step lasts THIN of the
species' decay time at the bump's peak E_PEAK.

A line holds each product of harness.BUDGET_PRODUCTS, then each array of
harness.BUDGET_PARTS."""

from am3_mojo.api.am3class import AM3
from am3_mojo.model.particles import (
    N_CHARM,
    N_KAON,
    P_charm_in,
    P_charm_pg,
    P_charm_pp,
    P_kaon_plus_in,
    P_kaon_plus_pg,
    P_kaon_plus_pp,
    charm_lifetime,
    charm_mass,
    kaon_lifetime,
    kaon_mass,
)
from am3_mojo.simulation.coeff_ids import C_qntr_C, C_qpro_C
from am3_mojo.utils.buffers import Vec
from am3_mojo.utils.libm import c_exp, c_log

comptime E_PEAK = 1e15
comptime THIN = 1e-6
comptime SET = 2


def put(mut line: String, n: Vec, E: Vec, f: Float64):
    var N = 0.0
    var En = 0.0
    for i in range(len(n)):
        N += n[i]
        En += n[i] * E[i]
    line += String(" ", N * f, " ", En * f)


def part(mut line: String, total: Vec, pg: Vec, pp: Vec, dlnE: Float64):
    var sums: List[Float64] = [0.0, 0.0, 0.0]
    for i in range(len(total)):
        sums[0] += total[i]
        sums[1] += pg[i]
        sums[2] += pp[i]
    for k in range(3):
        line += String(" ", sums[k] * dlnE)


def main() raises:
    var a = AM3()
    a.set_process_bethe_heitler(False)
    a.set_process_annihilation(False)
    a.set_process_pair_annihilation(False)
    a.set_process_triplet_pair_production(False)
    a.set_process_escape(False)
    a.init_kernels()
    a.set_pp_target_proton_density(0.0)
    a.set_mag_field(0.0)
    var dl = a.sim.dat.dlnE
    var Eh = a.get_egrid_had()
    var El = a.get_egrid_lep()
    var En = a.get_egrid_neutrinos()
    var Eg = a.get_egrid_photons()
    print("budgets")
    var kaon_arrays: List[Int] = [
        P_kaon_plus_pg,
        P_kaon_plus_pp,
        P_kaon_plus_in,
    ]
    var charm_arrays: List[Int] = [P_charm_pg, P_charm_pp, P_charm_in]
    for o in range(SET + 1):
        for kind in range(2):
            for s in range(N_KAON if kind == 0 else N_CHARM):
                a.clear_particle_densities()
                var m: Float64
                var tau: Float64
                var id: Int
                if kind == 0:
                    m, tau = kaon_mass(s), kaon_lifetime(s)
                    id = kaon_arrays[o] + s
                else:
                    m, tau = charm_mass(s), charm_lifetime(s)
                    id = charm_arrays[o] + s
                var dt = THIN * E_PEAK / (1e9 * m) * tau
                a.set_solver_time_step(dt)
                var parents = Vec(length=len(Eh), fill=0.0)
                for i in range(len(Eh)):
                    var x = c_log(Eh[i] / E_PEAK) / (5.0 * dl)
                    parents[i] = 1e-3 * c_exp(-0.5 * x * x)
                if o < SET:
                    a.sim.dat.n[id] = parents.copy()
                elif kind == 0:
                    a._set_kaons(s, parents)
                else:
                    a._set_charm(s, parents)
                a.evolve_step()
                for i in range(len(Eh)):
                    parents[i] -= a.sim.dat.n[id][i]
                var line = String(o, " ", kind, " ", s)
                put(line, parents, Eh, dl)
                put(line, a.get_pion_plus(), Eh, dl)
                put(line, a.get_pion_minus(), Eh, dl)
                put(line, a.get_mu_plus_left(), Eh, dl)
                put(line, a.get_mu_plus_right(), Eh, dl)
                put(line, a.get_mu_minus_left(), Eh, dl)
                put(line, a.get_mu_minus_right(), Eh, dl)
                var kaons: List[Vec] = [
                    a.get_kaon_plus(),
                    a.get_kaon_minus(),
                    a.get_kaon_0S(),
                    a.get_kaon_0L(),
                ]
                if kind == 0:  # The parents left are kaons too.
                    for i in range(len(Eh)):
                        kaons[s][i] -= a.sim.dat.n[id][i]
                for k in range(N_KAON):
                    put(line, kaons[k], Eh, dl)
                put(line, a.sim.c[C_qpro_C], Eh, dl * dt)
                put(line, a.sim.c[C_qntr_C], Eh, dl * dt)
                put(line, a.get_electrons(), El, dl)
                put(line, a.get_positrons(), El, dl)
                put(line, a.get_electron_neutrinos(), En, dl)
                put(line, a.get_electron_anti_neutrinos(), En, dl)
                put(line, a.get_muon_neutrinos(), En, dl)
                put(line, a.get_muon_anti_neutrinos(), En, dl)
                put(line, a.get_tau_neutrinos(), En, dl)
                put(line, a.get_tau_anti_neutrinos(), En, dl)
                put(line, a.get_photons(), Eg, dl)
                part(
                    line,
                    a.get_pion_plus(),
                    a.get_pion_plus_photopion(),
                    a.get_pion_plus_proton_proton(),
                    dl,
                )
                part(
                    line,
                    a.get_pion_minus(),
                    a.get_pion_minus_photopion(),
                    a.get_pion_minus_proton_proton(),
                    dl,
                )
                part(
                    line,
                    a.get_mu_plus_left(),
                    a.get_mu_plus_left_photopion(),
                    a.get_mu_plus_left_proton_proton(),
                    dl,
                )
                part(
                    line,
                    a.get_mu_plus_right(),
                    a.get_mu_plus_right_photopion(),
                    a.get_mu_plus_right_proton_proton(),
                    dl,
                )
                part(
                    line,
                    a.get_mu_minus_left(),
                    a.get_mu_minus_left_photopion(),
                    a.get_mu_minus_left_proton_proton(),
                    dl,
                )
                part(
                    line,
                    a.get_mu_minus_right(),
                    a.get_mu_minus_right_photopion(),
                    a.get_mu_minus_right_proton_proton(),
                    dl,
                )
                part(
                    line,
                    a.get_pairs(),
                    a.get_pairs_photopion(),
                    a.get_pairs_proton_proton(),
                    dl,
                )
                part(
                    line,
                    a.get_electron_neutrinos(),
                    a.get_electron_neutrinos_photopion(),
                    a.get_electron_neutrinos_proton_proton(),
                    dl,
                )
                part(
                    line,
                    a.get_electron_anti_neutrinos(),
                    a.get_electron_anti_neutrinos_photopion(),
                    a.get_electron_anti_neutrinos_proton_proton(),
                    dl,
                )
                part(
                    line,
                    a.get_muon_neutrinos(),
                    a.get_muon_neutrinos_photopion(),
                    a.get_muon_neutrinos_proton_proton(),
                    dl,
                )
                part(
                    line,
                    a.get_muon_anti_neutrinos(),
                    a.get_muon_anti_neutrinos_photopion(),
                    a.get_muon_anti_neutrinos_proton_proton(),
                    dl,
                )
                part(
                    line,
                    a.get_tau_neutrinos(),
                    a.get_tau_neutrinos_charm_decay_photopion(),
                    a.get_tau_neutrinos_charm_decay_proton_proton(),
                    dl,
                )
                part(
                    line,
                    a.get_tau_anti_neutrinos(),
                    a.get_tau_anti_neutrinos_charm_decay_photopion(),
                    a.get_tau_anti_neutrinos_charm_decay_proton_proton(),
                    dl,
                )
                part(
                    line,
                    a.get_photons(),
                    a.get_photons_pi0_decay_photopion(),
                    a.get_photons_pi0_decay_proton_proton(),
                    dl,
                )
                print(line)
