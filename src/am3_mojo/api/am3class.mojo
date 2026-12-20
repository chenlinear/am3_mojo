from std.math import copysign
from std.memory import bitcast
from am3_mojo.api.convert import (
    assign_divided,
    check_finite,
    check_fraction,
    check_on_grid,
    check_positive,
    check_powerlaw,
    check_timescale,
    constant_timescales,
    emission_timescales,
    scaled,
    set_rates_from_timescales,
    summed,
    timescales,
)
from am3_mojo.physics.propagation.neutrino_oscillation import (
    N_FLAVORS,
    oscillation_probabilities,
)
from am3_mojo.model.decay_particles import (
    X_LAM,
    X_SIG0,
    X_SIGM,
    X_SIGP,
    X_XI0,
    X_XIM,
    in_hyperon,
)
from am3_mojo.model.particles import *
from am3_mojo.physics.source_region.expansion import Expansion
from am3_mojo.simulation.coeff_ids import *
from am3_mojo.simulation.evolve import CoolJob, run_cooling
from am3_mojo.simulation.manager import SimulationManager
from am3_mojo.simulation.solver_ids import *
from am3_mojo.utils.buffers import Vec, pd, vp, zeros
from am3_mojo.utils.constants import MEC2_EV, N_SSC, RATE_SSC, T_SSC
from am3_mojo.utils.count import COUNTING, N_OPS, counted_of
from am3_mojo.utils.libm import fbool
from am3_mojo.utils.text import format_number


comptime NU_TOTAL = 0
comptime NU_PG = 1
comptime NU_PP = 2
comptime NU_GG = 3
comptime NU_PION_PG = 4
comptime NU_PION_PP = 5
comptime NU_PION_GG = 6
comptime NU_MUON_PG = 7
comptime NU_MUON_PP = 8
comptime NU_MUON_GG = 9
comptime NU_NEUTRON = 10
comptime NU_KAON_PG = 11
comptime NU_KAON_PP = 12
comptime NU_ETA_PG = 13
comptime NU_ETA_PP = 14
comptime NU_HYPERON_PP = 15
comptime NU_CHARM_PG = 16
comptime NU_CHARM_PP = 17
comptime NU_HADRONS_GG = 18
comptime NU_LOW_PP = 19
comptime NU_BOTTOM_PP = 20


@fieldwise_init
struct CoolingKey(Copyable, Movable):
    """The key holds what the on-demand cooling rates of a solver depend on, so
    that a getter that runs again reuses them (AM3._current_cooling). The step
    number stands for the rest: every step and every clear raise it, and a
    new grid or init_kernels ends with a clear. The key compares the field
    and the photons bit by bit, so that the reused rates are, to the bit,
    those of a new computation."""

    var gen: Int
    var b: UInt64
    var switches: Int
    var photons: List[UInt64]

    def __init__(out self):
        self.gen = -1
        self.b = 0
        self.switches = 0
        self.photons = List[UInt64]()

    def __eq__(self, other: CoolingKey) -> Bool:
        return (
            self.gen == other.gen
            and self.b == other.b
            and self.switches == other.switches
            and self.photons == other.photons
        )


struct AM3(Defaultable, Movable, Writable):
    var sim: SimulationManager
    var cooling_keys: List[CoolingKey]
    var inverted_mass_ordering: Bool

    def __init__(out self):
        self.sim = SimulationManager()
        self.cooling_keys = List[CoolingKey]()
        self.inverted_mass_ordering = False

    def _hadron_cooling(mut self, k: Int, ic: Bool) raises -> Vec:
        """A step with the hadronic part leaves out the rates of a species
        without particles and without a source
        (SimulationManager.evolve_group). So the getter computes them on
        demand, as that step does (_current_cooling)."""
        var gen = self.sim.S[k].rates_gen
        if gen != self.sim.gen and self.sim.proton_loss_gen == self.sim.gen:
            _ = self._current_cooling(k)
            gen = self.sim.gen
        var c = self.sim.cooling_solver(k)
        if ic:
            return self._hadron_timescales(self.sim.S[c].Aic, -1.0, gen)
        return self._hadron_timescales(self.sim.S[c].Asy, -1.0, gen)

    def _hadron_timescales(self, rates: Vec, sign: Float64, gen: Int) -> Vec:
        """After a step without the hadronic part (or a clear), the timescales
        are none (1e200 s). The array then keeps the rates of the last step
        with that part. When the hadronic processes are on again, the
        maximum-energy estimate reads them. (AM3 reports these old rates.)"""
        return timescales(rates, 1.0, sign if gen == self.sim.gen else 0.0)

    def _last_step_factor(self, k: Int) -> Float64:
        """After clear_particle_densities, no step is the last until the next
        one. The getters of the e+- and the photons then report what a fresh
        object reports: no rate and no source. The arrays keep the rates,
        which the e+- maximum-energy estimate reads. (AM3 reports those of
        the old run.)"""
        return 1.0 if self.sim.S[k].rates_gen == self.sim.gen else 0.0

    def write_repr_to(self, mut writer: Some[Writer]):
        writer.write("<am3_mojo.AM3>")

    def write_to(self, mut writer: Some[Writer]):
        writer.write("<am3_mojo.AM3>")

    # --------------------------------------------------------------------------
    # general functions
    # --------------------------------------------------------------------------
    def clear_am3(mut self):
        self.sim.clear_am3()

    def clear_particle_densities(mut self):
        self.sim.clear_particle_densities()

    def evolve_step(mut self) raises:
        self.sim.evolve_step()

    def get_verbosity_level(mut self) -> Bool:
        return self.sim.verbose

    def init_kernels(mut self) raises:
        self.sim.init_kernels()

    def print_process_switches(mut self):
        self.sim.print_process_switches()

    def set_had_optimizer_on(mut self) raises:
        print("turned on had_optimzer switches")
        self.set_optimize_bethe_heitler_outgoing_pairs_grid(True)
        self.set_optimize_bethe_heitler_incoming_protons_min(1e12)
        self.set_optimize_bethe_heitler_target_photon_max(1e6)
        self.set_process_bethe_heitler_cooling(False)
        self.set_optimize_photopion_target_photon_grid(True)
        self.set_optimize_photopion_target_photon_max(1e6)
        self.set_process_photopion_photon_loss(False)

    def set_lep_optimizer_on(mut self) raises:
        print("turned on lep_optimzer switches")
        self.set_process_compton_photon_energy_loss(False)
        self.set_optimize_compton_emission_emin(1e-3)
        self.set_optimize_compton_emission_grid(True)
        self.set_optimize_compton_target_emax(1e6)
        self.set_optimize_compton_target_grid(True)
        self.set_optimize_annihilation_pair_emission(True)

    def set_verbosity_level(mut self, v: Bool):
        self.sim.update_verbosity(v)

    # --------------------------------------------------------------------------
    # optimization parameters (stored as grid indices). The getters return eV,
    # as the setters take them (AM3 returned the grid's units, m_e c^2 or GeV).
    # --------------------------------------------------------------------------
    def _had_energy_eV(self, i: Int) -> Float64:
        """The Bethe-Heitler proton minimum takes point nbins_had (the grid
        continued) for no protons."""
        return self.sim.dat.grid_energy(i) * 1e9

    def _photon_index(
        mut self, name: StaticString, value: Float64
    ) raises -> Int:
        """Without check_finite, the clamp takes a NaN to the top of the grid.
        (AM3 rounds the index up to an even one, for its option of every
        second grid point. The user cannot switch this option on. A limit
        then lay a bin higher on the photon grids whose offset is odd. The
        limit moved up a bin at every update_energy_grid that changed the
        parity of the offset: AM3 bug)"""
        check_finite(name, value)
        var E_max_eV = (
            self.sim.dat.egrid_pho[self.sim.dat.nbins_pho - 1] * MEC2_EV
        )
        var Egamma_min_eV = self.sim.dat.egrid_pho[0] * MEC2_EV
        var v = max(min(value, E_max_eV), Egamma_min_eV)
        return self.sim.dat.eV_to_photon_grid_index(v)

    def get_optimize_bethe_heitler_incoming_protons_min(mut self) -> Float64:
        return self._had_energy_eV(
            self.sim.optimize_bethe_heitler_incoming_protons_min
        )

    def get_optimize_bethe_heitler_target_photon_max(mut self) -> Float64:
        return (
            self.sim.dat.egrid_pho[
                self.sim.optimize_bethe_heitler_target_photon_max
            ]
            * MEC2_EV
        )

    def get_optimize_compton_emission_emin(mut self) -> Float64:
        return (
            self.sim.dat.egrid_pho[self.sim.optimize_compton_emission_emin]
            * MEC2_EV
        )

    def get_optimize_compton_target_emax(mut self) -> Float64:
        return (
            self.sim.dat.egrid_pho[self.sim.optimize_compton_target_emax]
            * MEC2_EV
        )

    def get_optimize_photopion_target_photon_max(mut self) -> Float64:
        return (
            self.sim.dat.egrid_pho[
                self.sim.optimize_photopion_target_photon_max
            ]
            * MEC2_EV
        )

    def get_pp_transition_energy_to_delta_approx(mut self) -> Float64:
        return self.sim.pp_transition_energy_to_delta_approx * 1e9

    def set_optimize_bethe_heitler_incoming_protons_min(
        mut self, new_value: Float64
    ) raises:
        check_finite(
            "set_optimize_bethe_heitler_incoming_protons_min", new_value
        )
        var n = self.sim.dat.nbins_had
        var E_max_eV = self.sim.dat.egrid_had[n - 1] * 1e9
        var E_min_eV = 1e9
        var v = max(min(new_value, E_max_eV), E_min_eV)
        var index = self.sim.dat.eV_to_had_grid_index(v)
        # The point n, one past the top bin, means no protons. (AM3 clamps a
        # minimum whose grid point is n or above to the top bin. If the index of
        # that bin is even, the bin then makes pairs.)
        var point = self.sim.dat.eV_to_had_grid_index(max(new_value, E_min_eV))
        self.sim.optimize_bethe_heitler_incoming_protons_min = (
            n if point >= n else index
        )
        self.sim.asked_bethe_heitler_incoming_protons_min = new_value

    def set_optimize_bethe_heitler_outgoing_pairs_grid(
        mut self, new_value: Bool
    ):
        pass  # (AM3 stores it in a C++ bool, and no kernel reads it)

    def set_optimize_bethe_heitler_target_photon_max(
        mut self, new_value: Float64
    ) raises:
        self.sim.optimize_bethe_heitler_target_photon_max = self._photon_index(
            "set_optimize_bethe_heitler_target_photon_max", new_value
        )
        self.sim.asked_bethe_heitler_target_photon_max = new_value

    def set_optimize_compton_emission_emin(mut self, new_value: Float64) raises:
        self.sim.optimize_compton_emission_emin = self._photon_index(
            "set_optimize_compton_emission_emin", new_value
        )
        self.sim.asked_compton_emission_emin = new_value

    def set_optimize_compton_emission_grid(mut self, new_value: Bool):
        pass  # (AM3 stores it in a C++ bool, and no kernel reads it)

    def set_optimize_compton_target_emax(mut self, new_value: Float64) raises:
        self.sim.optimize_compton_target_emax = self._photon_index(
            "set_optimize_compton_target_emax", new_value
        )
        self.sim.asked_compton_target_emax = new_value

    def set_optimize_compton_target_grid(mut self, new_value: Bool):
        pass  # (AM3 stores it in a C++ bool, and no kernel reads it)

    def set_optimize_photopion_target_photon_grid(mut self, new_value: Bool):
        pass  # (AM3 stores it in a C++ bool, and no kernel reads it)

    def set_optimize_photopion_target_photon_max(
        mut self, new_value: Float64
    ) raises:
        self.sim.optimize_photopion_target_photon_max = self._photon_index(
            "set_optimize_photopion_target_photon_max", new_value
        )
        self.sim.asked_photopion_target_photon_max = new_value

    def set_pp_transition_energy_to_delta_approx(
        mut self, new_value: Float64
    ) raises:
        check_finite("set_pp_transition_energy_to_delta_approx", new_value)
        self.sim.pp_transition_energy_to_delta_approx = 1e-9 * new_value

    # --------------------------------------------------------------------------
    # physical parameters needing extra work
    # --------------------------------------------------------------------------
    def get_powerlaw_injection_parameters_electrons(
        mut self,
    ) -> Array[Float64, 8]:
        var rp = self.sim.rp.copy()
        var _r: Array[Float64, 8] = [
            rp.powerlaw_injection_electrons_volume,
            rp.powerlaw_injection_electrons_luminosity,
            rp.powerlaw_injection_electrons_emin,
            rp.powerlaw_injection_electrons_ebreak,
            rp.powerlaw_injection_electrons_emax,
            rp.powerlaw_injection_electrons_index,
            rp.powerlaw_injection_electrons_index_above_break,
            rp.powerlaw_injection_electrons_cutoff_steepness,
        ]
        return _r^

    def get_powerlaw_injection_parameters_protons(
        mut self,
    ) -> Array[Float64, 8]:
        var rp = self.sim.rp.copy()
        var _r: Array[Float64, 8] = [
            rp.powerlaw_injection_protons_volume,
            rp.powerlaw_injection_protons_luminosity,
            rp.powerlaw_injection_protons_emin,
            rp.powerlaw_injection_protons_ebreak,
            rp.powerlaw_injection_protons_emax,
            rp.powerlaw_injection_protons_index,
            rp.powerlaw_injection_protons_index_above_break,
            rp.powerlaw_injection_protons_cutoff_steepness,
        ]
        return _r^

    def set_mag_field(mut self, b: Float64) raises:
        check_finite("set_mag_field", b)
        # The check also rejects -0.0, because the synchrotron kernels take its
        # sign.
        if copysign(1.0, b) < 0.0:
            raise Error(
                String(
                    "set_mag_field(): expected a field >= 0, got ",
                    format_number(b, exact=True),
                )
            )
        self.sim.Update_Mag_Field(b)

    def set_powerlaw_injection_parameters_electrons(
        mut self,
        volume: Float64,
        luminosity: Float64,
        emin: Float64,
        ebreak: Float64,
        emax: Float64,
        index: Float64,
        index_above_break: Float64,
        cutoff_steepness: Float64,
    ) raises:
        check_powerlaw(
            "set_powerlaw_injection_parameters_electrons",
            volume,
            luminosity,
            emin,
            ebreak,
            emax,
            index,
            index_above_break,
            cutoff_steepness,
        )
        self.sim.rp.powerlaw_injection_electrons_volume = volume
        self.sim.rp.powerlaw_injection_electrons_luminosity = luminosity
        self.sim.rp.powerlaw_injection_electrons_emin = emin
        self.sim.rp.powerlaw_injection_electrons_ebreak = ebreak
        self.sim.rp.powerlaw_injection_electrons_emax = emax
        self.sim.rp.powerlaw_injection_electrons_index = index
        self.sim.rp.powerlaw_injection_electrons_index_above_break = (
            index_above_break
        )
        self.sim.rp.powerlaw_injection_electrons_cutoff_steepness = (
            cutoff_steepness
        )
        self.sim.oInj.Calc_IN_Electron_powerlaw(self.sim.rp, self.sim.dat)

    def set_powerlaw_injection_parameters_protons(
        mut self,
        volume: Float64,
        luminosity: Float64,
        emin: Float64,
        ebreak: Float64,
        emax: Float64,
        index: Float64,
        index_above_break: Float64,
        cutoff_steepness: Float64,
    ) raises:
        check_powerlaw(
            "set_powerlaw_injection_parameters_protons",
            volume,
            luminosity,
            emin,
            ebreak,
            emax,
            index,
            index_above_break,
            cutoff_steepness,
        )
        self.sim.rp.powerlaw_injection_protons_volume = volume
        self.sim.rp.powerlaw_injection_protons_luminosity = luminosity
        self.sim.rp.powerlaw_injection_protons_emin = emin
        self.sim.rp.powerlaw_injection_protons_ebreak = ebreak
        self.sim.rp.powerlaw_injection_protons_emax = emax
        self.sim.rp.powerlaw_injection_protons_index = index
        self.sim.rp.powerlaw_injection_protons_index_above_break = (
            index_above_break
        )
        self.sim.rp.powerlaw_injection_protons_cutoff_steepness = (
            cutoff_steepness
        )
        self.sim.oInj.Calc_IN_Proton_powerlaw(self.sim.rp, self.sim.dat)

    def set_solver_time_step(mut self, t: Float64) raises:
        check_finite("set_solver_time_step", t)
        if t < 0.0:
            raise Error(
                String(
                    "set_solver_time_step(): expected a time >= 0, got ",
                    format_number(t, exact=True),
                )
            )
        # Every solver's step must be a normal double. The hadron solvers count
        # time in seconds, so below the smallest normal double their step is
        # subnormal. It then keeps fewer bits than a double, down to one at
        # 5e-324 s, and so do its products with the rates. A step of 0 changes
        # nothing.
        var t_min: Float64 = 2.2250738585072014e-308
        if t > 0.0 and t < t_min:
            raise Error(
                String(
                    "set_solver_time_step(): expected 0 or a time >= ",
                    format_number(t_min, exact=True),
                    " s, got ",
                    format_number(t, exact=True),
                )
            )
        # The e+- and photon solvers take the step in their time unit, T_SSC.
        # Above this bound, the step is infinite there, and a step sets every
        # e+- and photon density to zero without a message.
        var t_max = Float64.max_finite * T_SSC
        if t > t_max:
            raise Error(
                String(
                    "set_solver_time_step(): expected a time <= ",
                    format_number(t_max, exact=True),
                    " s, got ",
                    format_number(t, exact=True),
                )
            )
        # -0.0 passes the checks above, so the setter stores it as 0. As a step,
        # it gave the Chang & Cooper step a Courant number of -0.0, and that
        # step removed almost all protons, e+- and neutrinos.
        self.sim.rp.dt = 0.0 if t == 0.0 else t

    def update_energy_grid(
        mut self, Egamma_min_eV: Float64, Enu_min_eV: Float64, E_max_eV: Float64
    ) raises:
        # The grids start at the electron rest energy (leptons) and 1 GeV
        # (hadrons). The photon and neutrino grids must reach below them, and
        # the hadron grid must span at least a decade. Near 1e-300 eV, the
        # number of bins overflows (a crash). Above about 4e82 eV, the pair
        # annihilation rates overflow. From 6.9e159 eV on, gamma^2 of the top
        # lepton bins overflows (the kernels' sizes wrap: a crash in
        # init_kernels).
        if not (
            Egamma_min_eV >= 1e-100
            and Egamma_min_eV < MEC2_EV
            and Enu_min_eV >= 1e-100
            and Enu_min_eV < 1e9
            and E_max_eV >= 1e10
            and E_max_eV < 1e80
        ):
            raise Error(
                String(
                    "update_energy_grid: need 1e-100 eV <= Egamma_min < ",
                    format_number(MEC2_EV, exact=True),
                    " eV (the electron rest energy), 1e-100 eV <= Enu_min <",
                    " 1 GeV and 10 GeV <= E_max < 1e80 eV; got ",
                    format_number(Egamma_min_eV, exact=True),
                    ", ",
                    format_number(Enu_min_eV, exact=True),
                    ", ",
                    format_number(E_max_eV, exact=True),
                )
            )
        # The optimization limits of the new grid come from the energies that
        # the user asked for. A grid that does not hold these energies leaves
        # them as they are. (AM3 takes the limits from those of the old grid,
        # clamped to the new one. A limit that a grid cut then stays cut on a
        # larger grid. A Bethe-Heitler minimum above the grid, which means no
        # protons, makes pairs from the top of the old grid on: AM3 bug)
        var opt_E_ic_ph_in_max = self.sim.asked_compton_target_emax
        var opt_E_ic_ph_out_min = self.sim.asked_compton_emission_emin
        var opt_E_bh_pr_in_min = (
            self.sim.asked_bethe_heitler_incoming_protons_min
        )
        var opt_E_bh_ph_in_max = self.sim.asked_bethe_heitler_target_photon_max
        var opt_E_pg_ph_in_max = self.sim.asked_photopion_target_photon_max
        var shape = self.sim.dat.grid_shape()
        self.sim.dat.update_energy_grid_parameters(
            Egamma_min_eV, Enu_min_eV, E_max_eV
        )
        self.sim.dat.update_energy_grids()
        # Energies that give the same grids keep their kernels, which take
        # nearly all of a set-up.
        if self.sim.dat.grid_shape() != shape:
            self.sim.grid_gen += 1
        self.sim.clear_am3()
        self.sim.kernels_ready = False
        self.set_optimize_compton_target_emax(opt_E_ic_ph_in_max)
        self.set_optimize_compton_emission_emin(opt_E_ic_ph_out_min)
        self.set_optimize_bethe_heitler_incoming_protons_min(opt_E_bh_pr_in_min)
        self.set_optimize_bethe_heitler_target_photon_max(opt_E_bh_ph_in_max)
        self.set_optimize_photopion_target_photon_max(opt_E_pg_ph_in_max)

    # --------------------------------------------------------------------------
    # estimates of the maximum energies, then the photon emission timescales
    # (bool products as in the C++ code)
    # --------------------------------------------------------------------------
    def _gas_rates_back(mut self, mut kept: List[Vec]):
        swap(self.sim.oGas.abrems, kept[0])
        swap(self.sim.oGas.acoul_lep, kept[1])
        swap(self.sim.oGas.acoul_pro, kept[2])
        self.sim.oGas.n_p = kept[3][0]
        self.sim.oGas.n_e = kept[3][1]
        swap(self.sim.oGas.ascat, kept[4])
        swap(self.sim.oGas.acomp, kept[5])
        swap(self.sim.oGas.apair, kept[6])

    def _gas_rates_now(mut self) -> List[Vec]:
        """The estimates take the target-gas loss rates at the current
        densities and switches, as in a step. The gas getters report the
        rates of the last step until the next step. So this function returns
        them (_gas_rates_back)."""
        var kept = List[Vec]()
        kept.append(self.sim.oGas.abrems.copy())
        kept.append(self.sim.oGas.acoul_lep.copy())
        kept.append(self.sim.oGas.acoul_pro.copy())
        var dens = Vec()
        dens.append(self.sim.oGas.n_p)
        dens.append(self.sim.oGas.n_e)
        kept.append(dens^)
        kept.append(self.sim.oGas.ascat.copy())
        kept.append(self.sim.oGas.acomp.copy())
        kept.append(self.sim.oGas.apair.copy())
        self.sim._target_gas_rates()
        return kept^

    def estimate_max_electron_energy(mut self):
        var kept = self._gas_rates_now()
        self.sim.estimate_maximum_lepton_energy()
        self._gas_rates_back(kept)

    def estimate_max_proton_energy(mut self):
        var kept = self._gas_rates_now()
        self.sim.estimate_maximum_proton_energy()
        self._gas_rates_back(kept)

    def get_t_photon_emission_from_ic(mut self) -> Vec:
        var s = (
            self.sim.process_electron_compton
            and self.sim.process_electron_compton_emission
        )
        var p = (
            self.sim.process_proton_compton
            and self.sim.process_proton_compton_emission
        )
        var pi_ = (
            self.sim.process_pion_compton
            and self.sim.process_pion_compton_emission
        )
        var mu = (
            self.sim.process_muon_compton
            and self.sim.process_muon_compton_emission
        )
        var ka = (
            self.sim.process_kaon_compton
            and self.sim.process_kaon_compton_emission
        )
        var ch = (
            self.sim.process_charm_compton
            and self.sim.process_charm_compton_emission
        )
        var f = self._last_step_factor(SA_g)
        var res = zeros(self.sim.dat.nbins_pho)
        for i in range(self.sim.dat.nbins_pho):
            res[i] = (
                T_SSC
                * (self.sim.dat.n[P_photons][i])
                / (
                    f
                    * (
                        fbool(s) * self.sim.c[C_qgma_ic][i]
                        + fbool(s) * self.sim.c[C_qgma_slow_compton][i]
                        + fbool(p) * self.sim.c[C_qgma_pic][i]
                        + fbool(pi_) * self.sim.c[C_qgma_piic][i]
                        + fbool(mu) * self.sim.c[C_qgma_muic][i]
                        + fbool(ka) * self.sim.c[C_qgma_kic][i]
                        + fbool(ch) * self.sim.c[C_qgma_cic][i]
                    )
                    + 1e-200
                )
            )
        return res^

    def get_t_photon_emission_from_pi0(mut self) -> Vec:
        var f = self._last_step_factor(SA_g)
        var res = zeros(self.sim.dat.nbins_pho)
        for i in range(self.sim.dat.nbins_pho):
            res[i] = (
                T_SSC
                * (self.sim.dat.n[P_photons][i])
                / (
                    # The getter takes the total of the evolution. The total
                    # also holds the photons that the eta, hyperon and charm
                    # decays make without a pi0, also with pion decay off
                    # (_decay_photons). (AM3 summed the components, which miss
                    # the injected pi0. Without parse_sed, the sum holds only
                    # the direct pp photons, which AM3's photons then lack. It
                    # is zero without pp collisions or with their pi0 in the
                    # cascade: AM3 bug)
                    f * self.sim.c[C_qgma_pi0][i]
                    + 1e-200
                )
            )
        return res^

    def get_t_photon_emission_from_syn(mut self) -> Vec:
        var s = (
            self.sim.process_electron_syn
            and self.sim.process_electron_syn_emission
        )
        var p = (
            self.sim.process_proton_syn and self.sim.process_proton_syn_emission
        )
        var pi_ = (
            self.sim.process_pion_syn and self.sim.process_pion_syn_emission
        )
        var mu = (
            self.sim.process_muon_syn and self.sim.process_muon_syn_emission
        )
        var ka = (
            self.sim.process_kaon_syn and self.sim.process_kaon_syn_emission
        )
        var ch = (
            self.sim.process_charm_syn and self.sim.process_charm_syn_emission
        )
        var f = self._last_step_factor(SA_g)
        var res = zeros(self.sim.dat.nbins_pho)
        for i in range(self.sim.dat.nbins_pho):
            res[i] = (
                T_SSC
                * (self.sim.dat.n[P_photons][i])
                / (
                    f
                    * (
                        fbool(s) * self.sim.c[C_qgma_sy][i]
                        + fbool(p) * self.sim.c[C_qgma_psy][i]
                        + fbool(pi_) * self.sim.c[C_qgma_pisy][i]
                        + fbool(mu) * self.sim.c[C_qgma_musy][i]
                        + fbool(ka) * self.sim.c[C_qgma_ksy][i]
                        + fbool(ch) * self.sim.c[C_qgma_csy][i]
                    )
                    + 1e-200
                )
            )
        return res^

    # --------------------------------------------------------------------------
    # profiling
    # --------------------------------------------------------------------------
    def get_profile_timing(mut self) -> Bool:
        return self.sim.profile_timing

    def get_profiled_time_labels(mut self) -> List[String]:
        var labels = List[String]()
        for s in [
            "photons -> had. grid",
            "calc. coeff. proton/neutron",
            "pass coeff. proton",
            "evolve proton",
            "pass coeff. neutron",
            "evolve neutron",
            "calc. coeff. pion",
            "pass coeff. pion",
            "evolve pion",
            "calc. coeff. muon",
            "pass coeff. muon",
            "evolve muon",
            "calc. coeff. neutrino",
            "pass coeff. neutrino",
            "evolve neutrino",
            "calc. coeff. pairs",
            "pass coeff. pairs",
            "evolve pairs",
            "calc. coeff. photon",
            "pass coeff. photon",
            "evolve photon",
            "photon coeff: injection",
            "photon coeff: pair syn. em.",
            "photon coeff: pair syn. abs.",
            "photon coeff: pair compton em.",
            "photon coeff: pair compton abs.",
            "photon coeff: pair annihil.",
            "photon coeff: photo-pion loss",
            "photon coeff: proton syn. em.",
            "photon coeff: proton compton em.",
            "photon coeff: pion syn. em.",
            "photon coeff: pion compton em.",
            "photon coeff: muon syn. em.",
            "photon coeff: muon compton em.",
            "photon coeff: pi0 decay",
            "photon coeff: escape",
            # The labels below belong to the slots T_SLOW_COMPTON to T_CHARM_IC
            # of manager.mojo. These slots are stages, and parts of AM3's
            # stages.
            "Compton scattering of slow e+-",
            "e+e- annihilation",
            "triplet pair production",
            "magnetic pair production",
            "photon-photon double pairs",
            "photon-photon muon pairs and hadrons",
            "bremsstrahlung and Coulomb losses",
            "photon coeff: bremsstrahlung em.",
            "positron annihilation in the gas",
            "target gas: photon scattering and pairs",
            "pp of protons below 11 GeV",
            "neutron decay",
            "calc. coeff. kaon",
            "evolve kaon",
            "photon coeff: kaon syn. em.",
            "photon coeff: kaon compton em.",
            "calc. coeff. charm",
            "evolve charm",
            "photon coeff: charm syn. em.",
            "photon coeff: charm compton em.",
        ]:
            labels.append(String(s))
        return labels^

    def get_profiled_times(mut self) -> Vec:
        comptime if COUNTING:
            if not self.sim.profile_timing:
                var totals = zeros(len(self.sim.timing))
                for kind in range(N_OPS):
                    totals[kind] = Float64(counted_of(kind))
                return totals^
        return self.sim.timing.copy()

    def set_profile_timing(mut self, new_value: Bool):
        self.sim.profile_timing = new_value

    # --------------------------------------------------------------------------
    # plain getters and setters of the AM3 interface
    # --------------------------------------------------------------------------
    def _add_into(self, mut parts: Vec, id: Int):
        ref v = self.sim.dat.n[id]
        for i in range(len(parts)):
            parts[i] += v[i]

    @staticmethod
    def _check_accel_factor(name: StaticString, eta: Float64) raises:
        """Below the smallest normal double, the electron factor times an
        electron's energy in GeV can underflow to 0 (from about 4.8e-321 down).
        Without a field, the acceleration rate is then 0/0 = NaN, as for a
        factor of 0. The estimated maximum energy then falls to the bottom of
        the grid."""
        check_positive(name, eta)
        var eta_min: Float64 = 2.2250738585072014e-308
        if eta < eta_min:
            raise Error(
                String(
                    name,
                    "(): expected a factor >= ",
                    format_number(eta_min, exact=True),
                    ", got ",
                    format_number(eta, exact=True),
                )
            )

    def _decay_timescales(self, k: Int, on: Bool) -> Vec:
        """The decay times are none (1e200 s) where the decay does not act. That
        is also while the hadronic processes are off, because the steps then
        evolve no hadron or muon. (AM3 reports the decay time whatever the
        switches.)"""
        var acts = on and self.sim.process_hadronic
        return timescales(self.sim.S[k].alpha_decay, 1.0, 1.0 if acts else 0.0)

    def _merged_pairs_follow(mut self):
        """The pairs are the sum of the e- and e+ after every step, after their
        setters and after the switch-on of the merge. With the positrons
        merged, they are what the next step evolves. Without the merge,
        get_pairs() reads them. (AM3 kept the pairs of the last step until
        the next step: the merged step evolved them, and get_pairs() returned
        them.)"""
        for i in range(self.sim.dat.nbins_lep):
            self.sim.dat.n[P_pairs][i] = (
                self.sim.dat.n[P_electrons][i] + self.sim.dat.n[P_positrons][i]
            )

    def _nu(self, c: Int, a: Int, anti: Bool) -> Vec:
        """After steps with parse_sed off, the origins NU_PG and NU_PP leave out
        the nu_tau, for the reason that _with_tau_neutrinos gives."""
        var k = 1 if anti else 0
        var f = 2 * a + k
        var ids = List[Int]()
        if c == NU_TOTAL:
            if a < 2:
                ids.append(P_neutrino_el + f)
            else:
                ids.append(P_neutrino_tau_Cpg + k)
                ids.append(P_neutrino_tau_Cpp + k)
                ids.append(P_neutrino_tau_in + k)
        elif c == NU_PG or c == NU_PP:
            var pp = c == NU_PP
            if a == 2:
                if not self.sim.components_stale:
                    ids.append(
                        (P_neutrino_tau_Cpp if pp else P_neutrino_tau_Cpg) + k
                    )
            else:
                if a == 1:
                    ids.append(
                        (
                            P_neutrino_mu_pidec_pp if pp else P_neutrino_mu_pidec_pg
                        )
                        + k
                    )
                ids.append((P_neutrino_el_pp if pp else P_neutrino_el_pg) + f)
                ids.append((P_neutrino_el_Kpp if pp else P_neutrino_el_Kpg) + f)
                ids.append((P_neutrino_el_Epp if pp else P_neutrino_el_Epg) + f)
                if pp:
                    ids.append(P_neutrino_el_Ypp + f)
                ids.append((P_neutrino_el_Cpp if pp else P_neutrino_el_Cpg) + f)
        elif c == NU_GG:
            if a < 2:
                ids.append(P_neutrino_el_gg + f)
            if a == 1:
                ids.append(P_neutrino_mu_pidec_gg + k)
        elif c == NU_PION_PG or c == NU_PION_PP or c == NU_PION_GG:
            if a == 1:
                ids.append(
                    (
                        P_neutrino_mu_pidec_pg if c
                        == NU_PION_PG else (
                            P_neutrino_mu_pidec_pp if c
                            == NU_PION_PP else P_neutrino_mu_pidec_gg
                        )
                    )
                    + k
                )
        elif c == NU_NEUTRON:
            if a == 0 and anti:
                ids.append(P_neutrino_el_anti_ndec)
        elif c == NU_CHARM_PG or c == NU_CHARM_PP:
            if a < 2:
                ids.append(
                    (
                        P_neutrino_el_Cpg if c
                        == NU_CHARM_PG else P_neutrino_el_Cpp
                    )
                    + f
                )
            else:
                ids.append(
                    (
                        P_neutrino_tau_Cpg if c
                        == NU_CHARM_PG else P_neutrino_tau_Cpp
                    )
                    + k
                )
        elif c == NU_BOTTOM_PP:
            ids.append(
                P_neutrino_el_Bpp + f if a < 2 else P_neutrino_tau_Bpp + k
            )
        elif a < 2:
            var block = P_neutrino_el_Ypp
            if c == NU_MUON_PG:
                block = P_neutrino_el_pg
            elif c == NU_MUON_PP:
                block = P_neutrino_el_pp
            elif c == NU_MUON_GG:
                block = P_neutrino_el_gg
            elif c == NU_KAON_PG:
                block = P_neutrino_el_Kpg
            elif c == NU_KAON_PP:
                block = P_neutrino_el_Kpp
            elif c == NU_ETA_PG:
                block = P_neutrino_el_Epg
            elif c == NU_ETA_PP:
                block = P_neutrino_el_Epp
            elif c == NU_HADRONS_GG:
                block = P_neutrino_el_Hgg
            elif c == NU_LOW_PP:
                block = P_neutrino_el_Lpp
            ids.append(block + f)
        var res = zeros(len(self.sim.dat.n[P_neutrino_el]))
        for id in ids:
            self._add_into(res, id)
        return res^

    def _nu_flavor(self, c: Int, b: Int, anti: Bool, oscillated: Bool) -> Vec:
        """The antineutrinos mix among themselves, with the same probabilities
        as the neutrinos (physics/propagation/neutrino_oscillation.mojo)."""
        if not oscillated:
            return self._nu(c, b, anti)
        var p = oscillation_probabilities(self.inverted_mass_ordering)
        var res = scaled(self._nu(c, 0, anti), p[b])
        for a in range(1, N_FLAVORS):
            var made = self._nu(c, a, anti)
            for i in range(len(res)):
                res[i] += p[a * N_FLAVORS + b] * made[i]
        return res^

    def _pair_emission(mut self, qe: Int, qp: Int) -> Vec:
        """With the positrons merged into the electrons, the timescales are all
        pairs over qe + qp. (AM3 then divided the electrons, which the steps
        do not evolve.)"""
        var f = self._last_step_factor(self.sim.pair_solver())
        if self.sim.process_merge_positrons_into_electrons:
            return emission_timescales(
                self.sim.dat.n[P_pairs],
                summed(f, self.sim.c[qe], self.sim.c[qp]),
                T_SSC,
            )
        return emission_timescales(
            self.sim.dat.n[P_electrons], scaled(self.sim.c[qe], f), T_SSC
        )

    def _with_chains(
        self, made: Int, kaon: Int, *at_once: Int, charm: Int
    ) -> Vec:
        var res = summed(1.0, self.sim.dat.n[made], self.sim.dat.n[kaon])
        for k in range(len(at_once)):
            self._add_into(res, at_once[k])
        self._add_into(res, charm)
        return res^

    def _with_tau_neutrinos(self, var flavours: Vec, tau: Int) -> Vec:
        """The steps evolve the nu_tau and anti-nu_tau of a component's charm
        decays (arrays tau and tau + 1) whatever the value of parse_sed,
        because get_tau_neutrinos sums them. Steps with parse_sed off evolve
        none of the component's other neutrinos. After such steps, the
        component leaves the nu_tau out: like every other component, it holds
        nothing from these steps."""
        if self.sim.components_stale:
            return flavours^
        return summed(
            1.0, flavours, self.sim.dat.n[tau], self.sim.dat.n[tau + 1]
        )

    def eV_to_had_grid_index(mut self, E_eV: Float64) raises -> Int:
        ref dat = self.sim.dat
        check_positive("eV_to_had_grid_index", E_eV)
        check_on_grid(
            "eV_to_had_grid_index", E_eV, dat.egrid_had[0] * 1e9, dat.dlnE
        )
        return dat.eV_to_had_grid_index(E_eV)

    def eV_to_lep_grid_index(mut self, E_eV: Float64) raises -> Int:
        ref dat = self.sim.dat
        check_positive("eV_to_lep_grid_index", E_eV)
        check_on_grid(
            "eV_to_lep_grid_index", E_eV, dat.egrid_lep[0] * MEC2_EV, dat.dlnE
        )
        return dat.eV_to_lep_grid_index(E_eV)

    def eV_to_neutrino_grid_index(mut self, E_eV: Float64) raises -> Int:
        ref dat = self.sim.dat
        check_positive("eV_to_neutrino_grid_index", E_eV)
        check_on_grid(
            "eV_to_neutrino_grid_index",
            E_eV,
            dat.egrid_nu[0] * 1e9,
            dat.dlnE,
        )
        return dat.eV_to_neutrino_grid_index(E_eV)

    def eV_to_photon_grid_index(mut self, E_eV: Float64) raises -> Int:
        ref dat = self.sim.dat
        check_positive("eV_to_photon_grid_index", E_eV)
        check_on_grid(
            "eV_to_photon_grid_index",
            E_eV,
            dat.egrid_pho[0] * MEC2_EV,
            dat.dlnE,
        )
        return dat.eV_to_photon_grid_index(E_eV)

    def get_egrid_had(mut self) -> Vec:
        return scaled(self.sim.dat.egrid_had, 1e9)

    def get_egrid_lep(mut self) -> Vec:
        return scaled(self.sim.dat.egrid_lep, MEC2_EV)

    def get_egrid_neutrinos(mut self) -> Vec:
        return scaled(self.sim.dat.egrid_nu, 1e9)

    def get_egrid_photons(mut self) -> Vec:
        return scaled(self.sim.dat.egrid_pho, MEC2_EV)

    def get_electron_accel_factor(mut self) -> Float64:
        return self.sim.rp.electron_accel_factor_for_emax_estimate

    def get_electron_anti_neutrinos(mut self, oscillated: Bool = False) -> Vec:
        return self._nu_flavor(NU_TOTAL, 0, True, oscillated)

    def get_electron_anti_neutrinos_photopion(
        mut self, oscillated: Bool = False
    ) -> Vec:
        return self._nu_flavor(NU_PG, 0, True, oscillated)

    def get_electron_anti_neutrinos_proton_proton(
        mut self, oscillated: Bool = False
    ) -> Vec:
        return self._nu_flavor(NU_PP, 0, True, oscillated)

    def get_electron_neutrinos(mut self, oscillated: Bool = False) -> Vec:
        return self._nu_flavor(NU_TOTAL, 0, False, oscillated)

    def get_electron_neutrinos_photopion(
        mut self, oscillated: Bool = False
    ) -> Vec:
        return self._nu_flavor(NU_PG, 0, False, oscillated)

    def get_electron_neutrinos_proton_proton(
        mut self, oscillated: Bool = False
    ) -> Vec:
        return self._nu_flavor(NU_PP, 0, False, oscillated)

    def get_electrons(mut self) -> Vec:
        return scaled(self.sim.dat.n[P_electrons], N_SSC)

    def get_escape_fraction_muons(mut self) -> Float64:
        return self.sim.rp.escape_fraction_muons

    def get_escape_fraction_neutrinos(mut self) -> Float64:
        return self.sim.rp.escape_fraction_neutrinos

    def get_escape_fraction_neutrons(mut self) -> Float64:
        return self.sim.rp.escape_fraction_neutrons

    def get_escape_fraction_pairs(mut self) -> Float64:
        return self.sim.rp.escape_fraction_pairs

    def get_escape_fraction_photons(mut self) -> Float64:
        return self.sim.rp.escape_fraction_photons

    def get_escape_fraction_pions(mut self) -> Float64:
        return self.sim.rp.escape_fraction_pions

    def get_escape_fraction_protons(mut self) -> Float64:
        return self.sim.rp.escape_fraction_protons

    def get_escape_timescale(mut self) -> Float64:
        return self.sim.rp.escape_timescale

    def get_estimate_max_energies(mut self) -> Bool:
        return self.sim.estimate_max_energies

    def get_estimated_electron_emax(mut self) -> Float64:
        return self.sim.rp.estimated_electron_emax

    def get_estimated_proton_emax(mut self) -> Float64:
        return self.sim.rp.estimated_proton_emax

    def get_expansion_timescale(mut self) -> Float64:
        return self.sim.rp.expansion_timescale

    def get_grid_size_had(mut self) -> Int:
        return self.sim.dat.nbins_had

    def get_grid_size_lep(mut self) -> Int:
        return self.sim.dat.nbins_lep

    def get_grid_size_neutrinos(mut self) -> Int:
        return self.sim.dat.nbins_nu

    def get_grid_size_photons(mut self) -> Int:
        return self.sim.dat.nbins_pho

    def get_injection_rate_electron_anti_neutrinos(mut self) -> Vec:
        return self.sim.oInj.inj_antinue.copy()

    def get_injection_rate_electron_neutrinos(mut self) -> Vec:
        return self.sim.oInj.inj_nue.copy()

    def get_injection_rate_electrons(mut self) -> Vec:
        return scaled(self.sim.oInj.inj_electron, RATE_SSC)

    def get_injection_rate_mu_minus_left(mut self) -> Vec:
        return self.sim.oInj.inj_muminusleft.copy()

    def get_injection_rate_mu_minus_right(mut self) -> Vec:
        return self.sim.oInj.inj_muminusright.copy()

    def get_injection_rate_mu_plus_left(mut self) -> Vec:
        return self.sim.oInj.inj_muplusleft.copy()

    def get_injection_rate_mu_plus_right(mut self) -> Vec:
        return self.sim.oInj.inj_muplusright.copy()

    def get_injection_rate_muon_anti_neutrinos(mut self) -> Vec:
        return self.sim.oInj.inj_antinumu.copy()

    def get_injection_rate_muon_neutrinos(mut self) -> Vec:
        return self.sim.oInj.inj_numu.copy()

    def get_injection_rate_neutrons(mut self) -> Vec:
        return self.sim.oInj.inj_neutron.copy()

    def get_injection_rate_photons(mut self) -> Vec:
        return scaled(self.sim.oInj.inj_photon, RATE_SSC)

    def get_injection_rate_pi0(mut self) -> Vec:
        return self.sim.oInj.inj_pi0.copy()

    def get_injection_rate_pion_minus(mut self) -> Vec:
        return self.sim.oInj.inj_piminus.copy()

    def get_injection_rate_pion_plus(mut self) -> Vec:
        return self.sim.oInj.inj_piplus.copy()

    def get_injection_rate_positrons(mut self) -> Vec:
        return scaled(self.sim.oInj.inj_positron, RATE_SSC)

    def get_injection_rate_protons(mut self) -> Vec:
        return self.sim.oInj.inj_proton.copy()

    def get_log_energy_spacing(mut self) -> Float64:
        return self.sim.dat.dlnE

    def get_mag_field(mut self) -> Float64:
        return self.sim.rp.mag_field

    def get_mu_minus_left(mut self) -> Vec:
        return self.sim.dat.n[P_muon_minus_left].copy()

    def get_mu_minus_left_photopion(mut self) -> Vec:
        return self._with_chains(
            P_muon_minus_left_pg,
            P_muon_plus_left_Kpg + 2,
            P_muon_plus_left_Epg + 2,
            charm=P_muon_plus_left_Cpg + 2,
        )

    def get_mu_minus_left_proton_proton(mut self) -> Vec:
        return self._with_chains(
            P_muon_minus_left_pp,
            P_muon_plus_left_Kpp + 2,
            P_muon_plus_left_Epp + 2,
            P_muon_plus_left_Ypp + 2,
            charm=P_muon_plus_left_Cpp + 2,
        )

    def get_mu_minus_right(mut self) -> Vec:
        return self.sim.dat.n[P_muon_minus_right].copy()

    def get_mu_minus_right_photopion(mut self) -> Vec:
        return self._with_chains(
            P_muon_minus_right_pg,
            P_muon_plus_left_Kpg + 3,
            P_muon_plus_left_Epg + 3,
            charm=P_muon_plus_left_Cpg + 3,
        )

    def get_mu_minus_right_proton_proton(mut self) -> Vec:
        return self._with_chains(
            P_muon_minus_right_pp,
            P_muon_plus_left_Kpp + 3,
            P_muon_plus_left_Epp + 3,
            P_muon_plus_left_Ypp + 3,
            charm=P_muon_plus_left_Cpp + 3,
        )

    def get_mu_plus_left(mut self) -> Vec:
        return self.sim.dat.n[P_muon_plus_left].copy()

    def get_mu_plus_left_photopion(mut self) -> Vec:
        return self._with_chains(
            P_muon_plus_left_pg,
            P_muon_plus_left_Kpg,
            P_muon_plus_left_Epg,
            charm=P_muon_plus_left_Cpg,
        )

    def get_mu_plus_left_proton_proton(mut self) -> Vec:
        return self._with_chains(
            P_muon_plus_left_pp,
            P_muon_plus_left_Kpp,
            P_muon_plus_left_Epp,
            P_muon_plus_left_Ypp,
            charm=P_muon_plus_left_Cpp,
        )

    def get_mu_plus_right(mut self) -> Vec:
        return self.sim.dat.n[P_muon_plus_right].copy()

    def get_mu_plus_right_photopion(mut self) -> Vec:
        return self._with_chains(
            P_muon_plus_right_pg,
            P_muon_plus_left_Kpg + 1,
            P_muon_plus_left_Epg + 1,
            charm=P_muon_plus_left_Cpg + 1,
        )

    def get_mu_plus_right_proton_proton(mut self) -> Vec:
        return self._with_chains(
            P_muon_plus_right_pp,
            P_muon_plus_left_Kpp + 1,
            P_muon_plus_left_Epp + 1,
            P_muon_plus_left_Ypp + 1,
            charm=P_muon_plus_left_Cpp + 1,
        )

    def get_muon_anti_neutrinos(mut self, oscillated: Bool = False) -> Vec:
        return self._nu_flavor(NU_TOTAL, 1, True, oscillated)

    def get_muon_anti_neutrinos_photopion(
        mut self, oscillated: Bool = False
    ) -> Vec:
        return self._nu_flavor(NU_PG, 1, True, oscillated)

    def get_muon_anti_neutrinos_proton_proton(
        mut self, oscillated: Bool = False
    ) -> Vec:
        return self._nu_flavor(NU_PP, 1, True, oscillated)

    def get_muon_neutrinos(mut self, oscillated: Bool = False) -> Vec:
        return self._nu_flavor(NU_TOTAL, 1, False, oscillated)

    def get_muon_neutrinos_photopion(mut self, oscillated: Bool = False) -> Vec:
        return self._nu_flavor(NU_PG, 1, False, oscillated)

    def get_muon_neutrinos_proton_proton(
        mut self, oscillated: Bool = False
    ) -> Vec:
        return self._nu_flavor(NU_PP, 1, False, oscillated)

    def get_muons(mut self) -> Vec:
        return summed(
            1.0,
            self.sim.dat.n[P_muon_minus_left],
            self.sim.dat.n[P_muon_minus_right],
            self.sim.dat.n[P_muon_plus_left],
            self.sim.dat.n[P_muon_plus_right],
        )

    def get_muons_photopion(mut self) -> Vec:
        return summed(
            1.0,
            self._with_chains(
                P_muon_minus_left_pg,
                P_muon_plus_left_Kpg + 2,
                P_muon_plus_left_Epg + 2,
                charm=P_muon_plus_left_Cpg + 2,
            ),
            self._with_chains(
                P_muon_minus_right_pg,
                P_muon_plus_left_Kpg + 3,
                P_muon_plus_left_Epg + 3,
                charm=P_muon_plus_left_Cpg + 3,
            ),
            self._with_chains(
                P_muon_plus_left_pg,
                P_muon_plus_left_Kpg,
                P_muon_plus_left_Epg,
                charm=P_muon_plus_left_Cpg,
            ),
            self._with_chains(
                P_muon_plus_right_pg,
                P_muon_plus_left_Kpg + 1,
                P_muon_plus_left_Epg + 1,
                charm=P_muon_plus_left_Cpg + 1,
            ),
        )

    def get_muons_proton_proton(mut self) -> Vec:
        return summed(
            1.0,
            self._with_chains(
                P_muon_minus_left_pp,
                P_muon_plus_left_Kpp + 2,
                P_muon_plus_left_Epp + 2,
                P_muon_plus_left_Ypp + 2,
                charm=P_muon_plus_left_Cpp + 2,
            ),
            self._with_chains(
                P_muon_minus_right_pp,
                P_muon_plus_left_Kpp + 3,
                P_muon_plus_left_Epp + 3,
                P_muon_plus_left_Ypp + 3,
                charm=P_muon_plus_left_Cpp + 3,
            ),
            self._with_chains(
                P_muon_plus_left_pp,
                P_muon_plus_left_Kpp,
                P_muon_plus_left_Epp,
                P_muon_plus_left_Ypp,
                charm=P_muon_plus_left_Cpp,
            ),
            self._with_chains(
                P_muon_plus_right_pp,
                P_muon_plus_left_Kpp + 1,
                P_muon_plus_left_Epp + 1,
                P_muon_plus_left_Ypp + 1,
                charm=P_muon_plus_left_Cpp + 1,
            ),
        )

    def get_neutrinos(mut self) -> Vec:
        return summed(
            1.0,
            summed(
                1.0,
                self.sim.dat.n[P_neutrino_el],
                self.sim.dat.n[P_neutrino_el_anti],
                self.sim.dat.n[P_neutrino_mu],
                self.sim.dat.n[P_neutrino_mu_anti],
            ),
            self.get_tau_neutrinos(),
            self.get_tau_anti_neutrinos(),
        )

    def get_neutrinos_photopion(mut self) -> Vec:
        return self._with_tau_neutrinos(
            summed(
                1.0,
                self.get_electron_neutrinos_photopion(),
                self.get_electron_anti_neutrinos_photopion(),
                self.get_muon_neutrinos_photopion(),
                self.get_muon_anti_neutrinos_photopion(),
            ),
            P_neutrino_tau_Cpg,
        )

    def get_neutrinos_proton_proton(mut self) -> Vec:
        return self._with_tau_neutrinos(
            summed(
                1.0,
                self.get_electron_neutrinos_proton_proton(),
                self.get_electron_anti_neutrinos_proton_proton(),
                self.get_muon_neutrinos_proton_proton(),
                self.get_muon_anti_neutrinos_proton_proton(),
            ),
            P_neutrino_tau_Cpp,
        )

    def get_neutrons(mut self) -> Vec:
        return self.sim.dat.n[P_neutrons].copy()

    def get_optimize_annihilation_pair_emission(mut self) -> Bool:
        return self.sim.optimize_annihilation_pair_emission

    def get_optimize_bethe_heitler_outgoing_pairs_grid(mut self) -> Bool:
        return True

    def get_optimize_compton_emission_grid(mut self) -> Bool:
        return True

    def get_optimize_compton_target_grid(mut self) -> Bool:
        return True

    def get_optimize_photopion_target_photon_grid(mut self) -> Bool:
        return True

    def get_pairs(mut self) -> Vec:
        return scaled(self.sim.dat.n[P_pairs], N_SSC)

    def get_pairs_annihilation(mut self) -> Vec:
        return scaled(self.sim.dat.n[P_pairs_pair], N_SSC)

    def get_pairs_bethe_heitler(mut self) -> Vec:
        return scaled(self.sim.dat.n[P_pairs_bh], N_SSC)

    def get_pairs_injected(mut self) -> Vec:
        return scaled(self.sim.dat.n[P_pairs_in], N_SSC)

    def get_pairs_photopion(mut self) -> Vec:
        return scaled(self.sim.dat.n[P_pairs_pg], N_SSC)

    def get_pairs_proton_proton(mut self) -> Vec:
        return scaled(self.sim.dat.n[P_pairs_pp], N_SSC)

    def get_photons(mut self) -> Vec:
        return scaled(self.sim.dat.n[P_photons], N_SSC)

    def get_photons_annihilation_pairs_compton(mut self) -> Vec:
        return scaled(self.sim.dat.n[P_photons_pairic], N_SSC)

    def get_photons_annihilation_pairs_syn(mut self) -> Vec:
        return scaled(self.sim.dat.n[P_photons_pairsy], N_SSC)

    def get_photons_annihilation_pairs_syn_compton(mut self) -> Vec:
        return summed(
            N_SSC,
            self.sim.dat.n[P_photons_pairsy],
            self.sim.dat.n[P_photons_pairic],
        )

    def get_photons_bethe_heitler_pairs_compton(mut self) -> Vec:
        return scaled(self.sim.dat.n[P_photons_bhic], N_SSC)

    def get_photons_bethe_heitler_pairs_syn(mut self) -> Vec:
        return scaled(self.sim.dat.n[P_photons_bhsy], N_SSC)

    def get_photons_bethe_heitler_pairs_syn_compton(mut self) -> Vec:
        return summed(
            N_SSC,
            self.sim.dat.n[P_photons_bhsy],
            self.sim.dat.n[P_photons_bhic],
        )

    def get_photons_except_injected(mut self) -> Vec:
        return scaled(self.sim.dat.n[P_photons_except_injected], N_SSC)

    def get_photons_injected_electrons_compton(mut self) -> Vec:
        return scaled(self.sim.dat.n[P_photons_inic], N_SSC)

    def get_photons_injected_electrons_syn(mut self) -> Vec:
        return scaled(self.sim.dat.n[P_photons_insy], N_SSC)

    def get_photons_injected_electrons_syn_compton(mut self) -> Vec:
        return summed(
            N_SSC,
            self.sim.dat.n[P_photons_insy],
            self.sim.dat.n[P_photons_inic],
        )

    def get_photons_muons_compton(mut self) -> Vec:
        return scaled(self.sim.dat.n[P_photons_muic], N_SSC)

    def get_photons_muons_syn(mut self) -> Vec:
        return scaled(self.sim.dat.n[P_photons_musy], N_SSC)

    def get_photons_muons_syn_compton(mut self) -> Vec:
        return summed(
            N_SSC,
            self.sim.dat.n[P_photons_musy],
            self.sim.dat.n[P_photons_muic],
        )

    def get_photons_photo_pion_pairs_compton(mut self) -> Vec:
        return scaled(self.sim.dat.n[P_photons_pgic], N_SSC)

    def get_photons_photo_pion_pairs_syn(mut self) -> Vec:
        return scaled(self.sim.dat.n[P_photons_pgsy], N_SSC)

    def get_photons_photo_pion_pairs_syn_compton(mut self) -> Vec:
        return summed(
            N_SSC,
            self.sim.dat.n[P_photons_pgsy],
            self.sim.dat.n[P_photons_pgic],
        )

    def get_photons_pi0_decay(mut self) -> Vec:
        return summed(
            N_SSC,
            self.sim.dat.n[P_photons_pi0_pg],
            self.sim.dat.n[P_photons_pi0_pp],
            self.sim.dat.n[P_photons_pi0_gg],
        )

    def get_photons_pi0_decay_photopion(mut self) -> Vec:
        return scaled(self.sim.dat.n[P_photons_pi0_pg], N_SSC)

    def get_photons_pi0_decay_proton_proton(mut self) -> Vec:
        return scaled(self.sim.dat.n[P_photons_pi0_pp], N_SSC)

    def get_photons_pions_compton(mut self) -> Vec:
        return scaled(self.sim.dat.n[P_photons_piic], N_SSC)

    def get_photons_pions_syn(mut self) -> Vec:
        return scaled(self.sim.dat.n[P_photons_pisy], N_SSC)

    def get_photons_pions_syn_compton(mut self) -> Vec:
        return summed(
            N_SSC,
            self.sim.dat.n[P_photons_pisy],
            self.sim.dat.n[P_photons_piic],
        )

    def get_photons_proton_proton_pairs_compton(mut self) -> Vec:
        return scaled(self.sim.dat.n[P_photons_ppic], N_SSC)

    def get_photons_proton_proton_pairs_syn(mut self) -> Vec:
        return scaled(self.sim.dat.n[P_photons_ppsy], N_SSC)

    def get_photons_proton_proton_pairs_syn_compton(mut self) -> Vec:
        return summed(
            N_SSC,
            self.sim.dat.n[P_photons_ppsy],
            self.sim.dat.n[P_photons_ppic],
        )

    def get_photons_protons_compton(mut self) -> Vec:
        return scaled(self.sim.dat.n[P_photons_pic], N_SSC)

    def get_photons_protons_syn(mut self) -> Vec:
        return scaled(self.sim.dat.n[P_photons_psy], N_SSC)

    def get_photons_protons_syn_compton(mut self) -> Vec:
        return summed(
            N_SSC,
            self.sim.dat.n[P_photons_psy],
            self.sim.dat.n[P_photons_pic],
        )

    def get_pion_minus(mut self) -> Vec:
        return self.sim.dat.n[P_pion_minus].copy()

    def get_pion_minus_photopion(mut self) -> Vec:
        return self._with_chains(
            P_pion_minus_pg,
            P_pion_minus_Kpg,
            P_pion_plus_Epg + 1,
            charm=P_pion_plus_Cpg + 1,
        )

    def get_pion_minus_proton_proton(mut self) -> Vec:
        return self._with_chains(
            P_pion_minus_pp,
            P_pion_minus_Kpp,
            P_pion_plus_Epp + 1,
            P_pion_plus_Ypp + 1,
            charm=P_pion_plus_Cpp + 1,
        )

    def get_pion_plus(mut self) -> Vec:
        return self.sim.dat.n[P_pion_plus].copy()

    def get_pion_plus_photopion(mut self) -> Vec:
        return self._with_chains(
            P_pion_plus_pg,
            P_pion_plus_Kpg,
            P_pion_plus_Epg,
            charm=P_pion_plus_Cpg,
        )

    def get_pion_plus_proton_proton(mut self) -> Vec:
        return self._with_chains(
            P_pion_plus_pp,
            P_pion_plus_Kpp,
            P_pion_plus_Epp,
            P_pion_plus_Ypp,
            charm=P_pion_plus_Cpp,
        )

    def get_pions(mut self) -> Vec:
        return summed(
            1.0, self.sim.dat.n[P_pion_plus], self.sim.dat.n[P_pion_minus]
        )

    def get_pions_photopion(mut self) -> Vec:
        return summed(
            1.0,
            self._with_chains(
                P_pion_plus_pg,
                P_pion_plus_Kpg,
                P_pion_plus_Epg,
                charm=P_pion_plus_Cpg,
            ),
            self._with_chains(
                P_pion_minus_pg,
                P_pion_minus_Kpg,
                P_pion_plus_Epg + 1,
                charm=P_pion_plus_Cpg + 1,
            ),
        )

    def get_pions_proton_proton(mut self) -> Vec:
        return summed(
            1.0,
            self._with_chains(
                P_pion_plus_pp,
                P_pion_plus_Kpp,
                P_pion_plus_Epp,
                P_pion_plus_Ypp,
                charm=P_pion_plus_Cpp,
            ),
            self._with_chains(
                P_pion_minus_pp,
                P_pion_minus_Kpp,
                P_pion_plus_Epp + 1,
                P_pion_plus_Ypp + 1,
                charm=P_pion_plus_Cpp + 1,
            ),
        )

    def get_positrons(mut self) -> Vec:
        return scaled(self.sim.dat.n[P_positrons], N_SSC)

    def get_pp_model_charged_pions(mut self) -> Int:
        return self.sim.pp_model_charged_pions

    def get_pp_model_neutral_pions(mut self) -> Int:
        return self.sim.pp_model_neutral_pions

    def get_pp_target_proton_density(mut self) -> Float64:
        return self.sim.rp.pp_target_proton_density

    def get_process_adiabatic_cooling(mut self) -> Bool:
        return self.sim.process_adiabatic_cooling

    def get_process_annihilation(mut self) -> Bool:
        return self.sim.process_annihilation

    def get_process_annihilation_cooling(mut self) -> Bool:
        return self.sim.process_annihilation_cooling

    def get_process_annihilation_pair_emission(mut self) -> Bool:
        return self.sim.process_annihilation_emission

    def get_process_bethe_heitler(mut self) -> Bool:
        return self.sim.process_bethe_heitler

    def get_process_bethe_heitler_cooling(mut self) -> Bool:
        return self.sim.process_bethe_heitler_cooling

    def get_process_bethe_heitler_emission(mut self) -> Bool:
        return self.sim.process_bethe_heitler_emission

    def get_process_compton_photon_energy_loss(mut self) -> Bool:
        return self.sim.process_compton_photon_energy_loss

    def get_process_electron_compton(mut self) -> Bool:
        return self.sim.process_electron_compton

    def get_process_electron_compton_cooling(mut self) -> Bool:
        return self.sim.process_electron_compton_cooling

    def get_process_electron_compton_emission(mut self) -> Bool:
        return self.sim.process_electron_compton_emission

    def get_process_electron_syn(mut self) -> Bool:
        return self.sim.process_electron_syn

    def get_process_electron_syn_cooling(mut self) -> Bool:
        return self.sim.process_electron_syn_cooling

    def get_process_electron_syn_emission(mut self) -> Bool:
        return self.sim.process_electron_syn_emission

    def get_process_escape(mut self) -> Bool:
        return self.sim.process_escape

    def get_process_expansion(mut self) -> Bool:
        return self.sim.process_expansion

    def get_process_hadronic(mut self) -> Bool:
        return self.sim.process_hadronic

    def get_process_merge_positrons_into_electrons(mut self) -> Bool:
        return self.sim.process_merge_positrons_into_electrons

    def get_process_muon_compton(mut self) -> Bool:
        return self.sim.process_muon_compton

    def get_process_muon_compton_cooling(mut self) -> Bool:
        return self.sim.process_muon_compton_cooling

    def get_process_muon_compton_emission(mut self) -> Bool:
        return self.sim.process_muon_compton_emission

    def get_process_muon_decay(mut self) -> Bool:
        return self.sim.process_muon_decay

    def get_process_muon_syn(mut self) -> Bool:
        return self.sim.process_muon_syn

    def get_process_muon_syn_cooling(mut self) -> Bool:
        return self.sim.process_muon_syn_cooling

    def get_process_muon_syn_emission(mut self) -> Bool:
        return self.sim.process_muon_syn_emission

    def get_process_parse_sed(mut self) -> Bool:
        return self.sim.process_parse_sed

    def get_process_photopion(mut self) -> Bool:
        return self.sim.process_photopion

    def get_process_photopion_cooling(mut self) -> Bool:
        return self.sim.process_photopion_cooling

    def get_process_photopion_emission(mut self) -> Bool:
        return self.sim.process_photopion_emission

    def get_process_photopion_photon_loss(mut self) -> Bool:
        return self.sim.process_photopion_photon_loss

    def get_process_pion_compton(mut self) -> Bool:
        return self.sim.process_pion_compton

    def get_process_pion_compton_cooling(mut self) -> Bool:
        return self.sim.process_pion_compton_cooling

    def get_process_pion_compton_emission(mut self) -> Bool:
        return self.sim.process_pion_compton_emission

    def get_process_pion_decay(mut self) -> Bool:
        return self.sim.process_pion_decay

    def get_process_pion_syn(mut self) -> Bool:
        return self.sim.process_pion_syn

    def get_process_pion_syn_cooling(mut self) -> Bool:
        return self.sim.process_pion_syn_cooling

    def get_process_pion_syn_emission(mut self) -> Bool:
        return self.sim.process_pion_syn_emission

    def get_process_pp(mut self) -> Bool:
        return self.sim.process_pp

    def get_process_pp_cooling(mut self) -> Bool:
        return self.sim.process_pp_cooling

    def get_process_pp_emission(mut self) -> Bool:
        return self.sim.process_pp_emission

    def get_process_pp_emission_pi0_into_cascade(mut self) -> Bool:
        return self.sim.process_pp_emission_pi0_into_cascade

    def get_process_proton_compton(mut self) -> Bool:
        return self.sim.process_proton_compton

    def get_process_proton_compton_cooling(mut self) -> Bool:
        return self.sim.process_proton_compton_cooling

    def get_process_proton_compton_emission(mut self) -> Bool:
        return self.sim.process_proton_compton_emission

    def get_process_proton_syn(mut self) -> Bool:
        return self.sim.process_proton_syn

    def get_process_proton_syn_cooling(mut self) -> Bool:
        return self.sim.process_proton_syn_cooling

    def get_process_proton_syn_emission(mut self) -> Bool:
        return self.sim.process_proton_syn_emission

    def get_process_quantum_syn(mut self) -> Bool:
        return self.sim.process_quantum_syn

    def get_process_quantum_syn_cooling(mut self) -> Bool:
        return self.sim.process_quantum_syn_cooling

    def get_process_ssa(mut self) -> Bool:
        return self.sim.process_ssa

    def get_proton_accel_factor(mut self) -> Float64:
        return self.sim.rp.proton_accel_factor_for_emax_estimate

    def get_protons(mut self) -> Vec:
        return self.sim.dat.n[P_protons].copy()

    def get_solver_simpleqintegration(mut self) -> Bool:
        return self.sim.solver_simpleqintegration

    def get_solver_threshold_cool_dom(mut self) -> Float64:
        return self.sim.solver_threshold_cool_dom

    def get_solver_threshold_esc_dom(mut self) -> Float64:
        return self.sim.solver_threshold_esc_dom

    def get_solver_threshold_matrix(mut self) -> Float64:
        return self.sim.solver_threshold_matrix

    def get_solver_time_step(mut self) -> Float64:
        return self.sim.rp.dt

    def get_t_muon_compton(mut self) raises -> Vec:
        return self._hadron_cooling(SA_MmL, True)

    def get_t_muon_decay(mut self) -> Vec:
        return self._decay_timescales(SA_MmL, self.sim.process_muon_decay)

    def get_t_muon_escape(mut self) -> Vec:
        return timescales(self.sim.oEscape.afescMu, 1.0, 1.0)

    def get_t_muon_extra_cooling(mut self) -> Vec:
        return timescales(self.sim.oExtraCool.AExtraCoolMu, 1.0, -1.0)

    def get_t_muon_syn(mut self) raises -> Vec:
        return self._hadron_cooling(SA_MmL, False)

    def get_t_neutrino_escape(mut self) -> Vec:
        return timescales(self.sim.oEscape.afescNU, 1.0, 1.0)

    def get_t_neutrino_extra_cooling(mut self) -> Vec:
        return timescales(self.sim.oExtraCool.AExtraCoolNU, 1.0, -1.0)

    def get_t_neutron_escape(mut self) -> Vec:
        return timescales(self.sim.oEscape.afescNTR, 1.0, 1.0)

    def get_t_neutron_extra_cooling(mut self) -> Vec:
        return timescales(self.sim.oExtraCool.AExtraCoolNTR, 1.0, -1.0)

    def get_t_pair_acceleration(mut self) -> Vec:
        var res = zeros(self.sim.dat.nbins_lep)
        for i in range(self.sim.dat.nbins_lep):
            res[i] = T_SSC / (
                self.sim.oAcc.AAClepBohm(self.sim.rp, self.sim.dat, i) + 1e-200
            )
        return res^

    def get_t_pair_adiabatic(mut self) -> Vec:
        # The timescale is none (2.7e177 s) while the adiabatic cooling is off,
        # because the steps then cool no e+- by it. (AM3 reports 3 t_exp
        # whatever the switch.)
        var acts = self.sim.process_adiabatic_cooling
        return constant_timescales(
            self.sim.dat.nbins_lep,
            T_SSC,
            -Expansion.AAdiLep(self.sim.rp) if acts else 0.0,
        )

    def get_t_pair_compton(mut self) -> Vec:
        """In the bins of slow Compton, the solver takes the moves of the e+- to
        the next bins as cooling. It takes the other moves as a sink and a
        source. The getter reports the mean change of ln gamma by all moves
        (SlowCompton.A_mean), and no cooling where the photons heat."""
        var k = self.sim.pair_solver()
        var f = self._last_step_factor(k)
        var A = self.sim.S[k].Aic.copy()
        var hi = min(
            self.sim.S[k].slow_hi, len(A), len(self.sim.oSlowCompton.A_mean)
        )
        for i in range(self.sim.S[k].slow_lo, hi):
            A[i] = min(self.sim.oSlowCompton.A_mean[i], 0.0)
        return timescales(A, T_SSC, -f)

    def get_t_pair_emission_from_annihilation(mut self) -> Vec:
        return self._pair_emission(C_qepair, C_qppair)

    def get_t_pair_emission_from_bethe_heitler(mut self) -> Vec:
        return self._pair_emission(C_qebh, C_qpbh)

    def get_t_pair_emission_from_injection(mut self) -> Vec:
        return self._pair_emission(C_qein, C_qpin)

    def get_t_pair_emission_from_photopion(mut self) -> Vec:
        return self._pair_emission(C_qepg, C_qppg)

    def get_t_pair_emission_from_proton_proton(mut self) -> Vec:
        return self._pair_emission(C_qepp, C_qppp)

    def get_t_pair_escape(mut self) -> Vec:
        return timescales(self.sim.oEscape.afescE, T_SSC, 1.0)

    def get_t_pair_extra_cooling(mut self) -> Vec:
        return timescales(self.sim.oExtraCool.AExtraCoolE, T_SSC, -1.0)

    def get_t_pair_syn(mut self) -> Vec:
        var k = self.sim.pair_solver()
        var f = self._last_step_factor(k)
        return timescales(self.sim.S[k].Asy, T_SSC, -f)

    def get_t_photon_annihilation(mut self) -> Vec:
        return timescales(self.sim.oPair.afpairG, T_SSC, 1.0)

    def get_t_photon_compton(mut self) -> Vec:
        """The step adds the photon sink of slow Compton to the inverse Compton
        of AM3 (SimulationManager.add_slow_photon_loss), so the getter adds it
        too."""
        var f = self._last_step_factor(SA_g)
        var rate = self.sim.oComp.aficG.copy()
        self.sim.add_slow_photon_loss(rate)
        return timescales(rate, T_SSC, f)

    def get_t_photon_escape(mut self) -> Vec:
        return timescales(self.sim.oEscape.afescG, T_SSC, 1.0)

    def get_t_photon_extra_cooling(mut self) -> Vec:
        return timescales(self.sim.oExtraCool.AExtraCoolG, T_SSC, -1.0)

    def get_t_photon_photopion(mut self) -> Vec:
        # The getter converts the rate from the hadron-anchored grid to the
        # photon grid, as the evolution takes it (Pass_Coeff_Phot). (AM3 returns
        # the rate on the hadron-anchored grid, 0.21 bin below the energies of
        # the photon grid.)
        var ng = self.sim.dat.nbins_pho
        var rate = zeros(ng)
        self.sim.dat.had2lep.fill(
            pd(rate), pd(self.sim.oProtonGamma.pions.afPG_Rad), ng
        )
        return self._hadron_timescales(rate, 1.0, self.sim.photon_pg_loss_gen)

    def get_t_photon_ssa(mut self) -> Vec:
        var f = self._last_step_factor(SA_g)
        return timescales(self.sim.oSyn.afsyG, T_SSC, f)

    def get_t_pion_compton(mut self) raises -> Vec:
        return self._hadron_cooling(SA_Pip, True)

    def get_t_pion_decay(mut self) -> Vec:
        return self._decay_timescales(SA_Pip, self.sim.process_pion_decay)

    def get_t_pion_escape(mut self) -> Vec:
        return timescales(self.sim.oEscape.afescPipm, 1.0, 1.0)

    def get_t_pion_extra_cooling(mut self) -> Vec:
        return timescales(self.sim.oExtraCool.AExtraCoolPipm, 1.0, -1.0)

    def get_t_pion_syn(mut self) raises -> Vec:
        return self._hadron_cooling(SA_Pip, False)

    def get_t_proton_acceleration(mut self) -> Vec:
        var res = zeros(self.sim.dat.nbins_had)
        for i in range(self.sim.dat.nbins_had):
            res[i] = 1.0 / (
                self.sim.oAcc.AAChadBohm(self.sim.rp, self.sim.dat, i) + 1e-200
            )
        return res^

    def get_t_proton_adiabatic(mut self) -> Vec:
        # The timescale is none (1e200 s) while the adiabatic cooling or the
        # hadronic processes are off, because the steps then cool no proton by
        # it. (AM3 reports 3 t_exp whatever the switches.)
        var acts = (
            self.sim.process_adiabatic_cooling and self.sim.process_hadronic
        )
        return constant_timescales(
            self.sim.dat.nbins_had,
            1.0,
            -Expansion.AAdiHad(self.sim.rp) if acts else 0.0,
        )

    def get_t_proton_bethe_heitler(mut self) -> Vec:
        return self._hadron_timescales(
            self.sim.oBH.ABHHadP, -1.0, self.sim.proton_loss_gen
        )

    def get_t_proton_compton(mut self) -> Vec:
        return self._hadron_timescales(
            self.sim.S[SA_proton].Aic, -1.0, self.sim.S[SA_proton].rates_gen
        )

    def get_t_proton_escape(mut self) -> Vec:
        return timescales(self.sim.oEscape.afescPRO, 1.0, 1.0)

    def get_t_proton_extra_cooling(mut self) -> Vec:
        return timescales(self.sim.oExtraCool.AExtraCoolPRO, 1.0, -1.0)

    def get_t_proton_photopion(mut self) -> Vec:
        return self._hadron_timescales(
            self.sim.oProtonGamma.pions.afPG_PRO, 1.0, self.sim.proton_loss_gen
        )

    def get_t_proton_proton_proton(mut self) -> Vec:
        return self._hadron_timescales(
            self.sim.oProtonProton.APP_PRO, -1.0, self.sim.proton_loss_gen
        )

    def get_t_proton_syn(mut self) -> Vec:
        return self._hadron_timescales(
            self.sim.S[SA_proton].Asy, -1.0, self.sim.S[SA_proton].rates_gen
        )

    def set_current_densities_electron_anti_neutrinos(
        mut self, InputArray: Vec
    ) raises:
        assign_divided(self.sim.dat.n[P_neutrino_el_anti], InputArray, 1.0)

    def set_current_densities_electron_neutrinos(
        mut self, InputArray: Vec
    ) raises:
        assign_divided(self.sim.dat.n[P_neutrino_el], InputArray, 1.0)

    def set_current_densities_electrons(mut self, InputArray: Vec) raises:
        assign_divided(self.sim.dat.n[P_electrons], InputArray, N_SSC)
        # The recoils (P_recoil_ele) are a part of the e-. If they stay as they
        # were, more recoils than the set e- take their cooling below the grid
        # off the cold feed (Calc_Lep). Set e- then vanish. If the setter zeroes
        # them, the recoils of a get/set round trip go into the cold store. So
        # each bin keeps at most the set e- as recoils.
        var m = min(
            len(self.sim.dat.n[P_recoil_ele]), len(self.sim.dat.n[P_electrons])
        )
        for i in range(m):
            self.sim.dat.n[P_recoil_ele][i] = min(
                self.sim.dat.n[P_recoil_ele][i],
                max(self.sim.dat.n[P_electrons][i], 0.0),
            )
        self._merged_pairs_follow()

    def set_current_densities_mu_minus_left(mut self, InputArray: Vec) raises:
        assign_divided(self.sim.dat.n[P_muon_minus_left], InputArray, 1.0)

    def set_current_densities_mu_minus_right(mut self, InputArray: Vec) raises:
        assign_divided(self.sim.dat.n[P_muon_minus_right], InputArray, 1.0)

    def set_current_densities_mu_plus_left(mut self, InputArray: Vec) raises:
        assign_divided(self.sim.dat.n[P_muon_plus_left], InputArray, 1.0)

    def set_current_densities_mu_plus_right(mut self, InputArray: Vec) raises:
        assign_divided(self.sim.dat.n[P_muon_plus_right], InputArray, 1.0)

    def set_current_densities_muon_anti_neutrinos(
        mut self, InputArray: Vec
    ) raises:
        assign_divided(self.sim.dat.n[P_neutrino_mu_anti], InputArray, 1.0)

    def set_current_densities_muon_neutrinos(mut self, InputArray: Vec) raises:
        assign_divided(self.sim.dat.n[P_neutrino_mu], InputArray, 1.0)

    def set_current_densities_neutrons(mut self, InputArray: Vec) raises:
        assign_divided(self.sim.dat.n[P_neutrons], InputArray, 1.0)

    def set_current_densities_photons(mut self, InputArray: Vec) raises:
        assign_divided(self.sim.dat.n[P_photons], InputArray, N_SSC)

    def set_current_densities_pion_minus(mut self, InputArray: Vec) raises:
        assign_divided(self.sim.dat.n[P_pion_minus], InputArray, 1.0)

    def set_current_densities_pion_plus(mut self, InputArray: Vec) raises:
        assign_divided(self.sim.dat.n[P_pion_plus], InputArray, 1.0)

    def set_current_densities_positrons(mut self, InputArray: Vec) raises:
        assign_divided(self.sim.dat.n[P_positrons], InputArray, N_SSC)
        self._merged_pairs_follow()

    def set_current_densities_protons(mut self, InputArray: Vec) raises:
        assign_divided(self.sim.dat.n[P_protons], InputArray, 1.0)

    def set_electron_accel_factor(mut self, eta: Float64) raises:
        Self._check_accel_factor("set_electron_accel_factor", eta)
        self.sim.rp.electron_accel_factor_for_emax_estimate = eta

    def set_escape_fraction_charged_particles(mut self, frac: Float64) raises:
        check_fraction("set_escape_fraction_charged_particles", frac)
        self.sim.rp.escape_fraction_pairs = frac
        self.sim.rp.escape_fraction_protons = frac
        self.sim.rp.escape_fraction_pions = frac
        self.sim.rp.escape_fraction_muons = frac
        self.sim.oEscape.Calc_Escape_Proton(self.sim.rp, self.sim.dat)
        self.sim.oEscape.Calc_Escape_Pipm(self.sim.rp, self.sim.dat)
        self.sim.oEscape.Calc_Escape_Mu(self.sim.rp, self.sim.dat)
        self.sim.oEscape.Calc_Escape_Lep(self.sim.rp, self.sim.dat)

    def set_escape_fraction_muons(mut self, frac: Float64) raises:
        check_fraction("set_escape_fraction_muons", frac)
        self.sim.rp.escape_fraction_muons = frac
        self.sim.oEscape.Calc_Escape_Mu(self.sim.rp, self.sim.dat)

    def set_escape_fraction_neutral_particles(mut self, frac: Float64) raises:
        check_fraction("set_escape_fraction_neutral_particles", frac)
        self.sim.rp.escape_fraction_photons = frac
        self.sim.rp.escape_fraction_neutrons = frac
        self.sim.rp.escape_fraction_neutrinos = frac
        self.sim.oEscape.Calc_Escape_Neutron(self.sim.rp, self.sim.dat)
        self.sim.oEscape.Calc_Escape_Nu(self.sim.rp, self.sim.dat)
        self.sim.oEscape.Calc_Escape_Phot(self.sim.rp, self.sim.dat)

    def set_escape_fraction_neutrinos(mut self, frac: Float64) raises:
        check_fraction("set_escape_fraction_neutrinos", frac)
        self.sim.rp.escape_fraction_neutrinos = frac
        self.sim.oEscape.Calc_Escape_Nu(self.sim.rp, self.sim.dat)

    def set_escape_fraction_neutrons(mut self, frac: Float64) raises:
        check_fraction("set_escape_fraction_neutrons", frac)
        self.sim.rp.escape_fraction_neutrons = frac
        self.sim.oEscape.Calc_Escape_Neutron(self.sim.rp, self.sim.dat)

    def set_escape_fraction_pairs(mut self, frac: Float64) raises:
        check_fraction("set_escape_fraction_pairs", frac)
        self.sim.rp.escape_fraction_pairs = frac
        self.sim.oEscape.Calc_Escape_Lep(self.sim.rp, self.sim.dat)

    def set_escape_fraction_photons(mut self, frac: Float64) raises:
        check_fraction("set_escape_fraction_photons", frac)
        self.sim.rp.escape_fraction_photons = frac
        self.sim.oEscape.Calc_Escape_Phot(self.sim.rp, self.sim.dat)

    def set_escape_fraction_pions(mut self, frac: Float64) raises:
        check_fraction("set_escape_fraction_pions", frac)
        self.sim.rp.escape_fraction_pions = frac
        self.sim.oEscape.Calc_Escape_Pipm(self.sim.rp, self.sim.dat)

    def set_escape_fraction_protons(mut self, frac: Float64) raises:
        check_fraction("set_escape_fraction_protons", frac)
        self.sim.rp.escape_fraction_protons = frac
        self.sim.oEscape.Calc_Escape_Proton(self.sim.rp, self.sim.dat)

    def set_escape_timescale(mut self, t: Float64) raises:
        check_timescale("set_escape_timescale", t)
        self.sim.rp.escape_timescale = t
        self.sim.oEscape.Calc_Escape_Proton(self.sim.rp, self.sim.dat)
        self.sim.oEscape.Calc_Escape_Neutron(self.sim.rp, self.sim.dat)
        self.sim.oEscape.Calc_Escape_Pipm(self.sim.rp, self.sim.dat)
        self.sim.oEscape.Calc_Escape_Mu(self.sim.rp, self.sim.dat)
        self.sim.oEscape.Calc_Escape_Nu(self.sim.rp, self.sim.dat)
        self.sim.oEscape.Calc_Escape_Lep(self.sim.rp, self.sim.dat)
        self.sim.oEscape.Calc_Escape_Phot(self.sim.rp, self.sim.dat)

    def set_estimate_max_energies(mut self, new_value: Bool):
        self.sim.estimate_max_energies = new_value

    def set_expansion_timescale(mut self, t: Float64) raises:
        check_timescale("set_expansion_timescale", t)
        self.sim.rp.expansion_timescale = t

    def set_injection_rate_electron_anti_neutrinos(
        mut self, InputArray: Vec
    ) raises:
        assign_divided(self.sim.oInj.inj_antinue, InputArray, 1.0)

    def set_injection_rate_electron_neutrinos(mut self, InputArray: Vec) raises:
        assign_divided(self.sim.oInj.inj_nue, InputArray, 1.0)

    def set_injection_rate_electrons(mut self, InputArray: Vec) raises:
        assign_divided(self.sim.oInj.inj_electron, InputArray, RATE_SSC)
        self.sim.oInj.electron_law = False

    def set_injection_rate_mu_minus_left(mut self, InputArray: Vec) raises:
        assign_divided(self.sim.oInj.inj_muminusleft, InputArray, 1.0)

    def set_injection_rate_mu_minus_right(mut self, InputArray: Vec) raises:
        assign_divided(self.sim.oInj.inj_muminusright, InputArray, 1.0)

    def set_injection_rate_mu_plus_left(mut self, InputArray: Vec) raises:
        assign_divided(self.sim.oInj.inj_muplusleft, InputArray, 1.0)

    def set_injection_rate_mu_plus_right(mut self, InputArray: Vec) raises:
        assign_divided(self.sim.oInj.inj_muplusright, InputArray, 1.0)

    def set_injection_rate_muon_anti_neutrinos(
        mut self, InputArray: Vec
    ) raises:
        assign_divided(self.sim.oInj.inj_antinumu, InputArray, 1.0)

    def set_injection_rate_muon_neutrinos(mut self, InputArray: Vec) raises:
        assign_divided(self.sim.oInj.inj_numu, InputArray, 1.0)

    def set_injection_rate_neutrons(mut self, InputArray: Vec) raises:
        assign_divided(self.sim.oInj.inj_neutron, InputArray, 1.0)

    def set_injection_rate_photons(mut self, InputArray: Vec) raises:
        assign_divided(self.sim.oInj.inj_photon, InputArray, RATE_SSC)

    def set_injection_rate_pi0(mut self, InputArray: Vec) raises:
        assign_divided(self.sim.oInj.inj_pi0, InputArray, 1.0)

    def set_injection_rate_pion_minus(mut self, InputArray: Vec) raises:
        assign_divided(self.sim.oInj.inj_piminus, InputArray, 1.0)

    def set_injection_rate_pion_plus(mut self, InputArray: Vec) raises:
        assign_divided(self.sim.oInj.inj_piplus, InputArray, 1.0)

    def set_injection_rate_positrons(mut self, InputArray: Vec) raises:
        assign_divided(self.sim.oInj.inj_positron, InputArray, RATE_SSC)

    def set_injection_rate_protons(mut self, InputArray: Vec) raises:
        assign_divided(self.sim.oInj.inj_proton, InputArray, 1.0)
        self.sim.oInj.proton_law = False

    def set_optimize_annihilation_pair_emission(mut self, new_value: Bool):
        self.sim.optimize_annihilation_pair_emission = new_value

    def set_pp_model_charged_pions(mut self, new_value: Int) raises:
        # (AM3 takes any number. At init_kernels, it prints that it uses model 0
        # for a number that it does not know, while the getter reports that
        # number.)
        if new_value < 0 or new_value > 1:
            raise Error(
                String(
                    "set_pp_model_charged_pions(): expected 0 (SIBYLL)",
                    " or 1 (QGSJET), got ",
                    new_value,
                )
            )
        self.sim.pp_model_charged_pions = new_value

    def set_pp_model_neutral_pions(mut self, new_value: Int) raises:
        if new_value < 0 or new_value > 3:
            raise Error(
                String(
                    "set_pp_model_neutral_pions(): expected 0 (SIBYLL),",
                    " 1 (QGSJET), 2 (Geant4) or 3 (Pythia8), got ",
                    new_value,
                )
            )
        self.sim.pp_model_neutral_pions = new_value

    def set_pp_target_proton_density(mut self, rho: Float64) raises:
        check_finite("set_pp_target_proton_density", rho)
        # With a negative density, the protons gain energy in pp collisions,
        # which makes negative pions.
        if rho < 0.0:
            raise Error(
                String(
                    "set_pp_target_proton_density(): expected a density >= 0,",
                    " got ",
                    format_number(rho, exact=True),
                )
            )
        self.sim.rp.pp_target_proton_density = rho

    def set_process_adiabatic_cooling(mut self, new_value: Bool):
        self.sim.process_adiabatic_cooling = new_value

    def set_process_annihilation(mut self, new_value: Bool):
        self.sim.process_annihilation = new_value

    def set_process_annihilation_cooling(mut self, new_value: Bool):
        self.sim.process_annihilation_cooling = new_value

    def set_process_annihilation_pair_emission(mut self, new_value: Bool):
        self.sim.process_annihilation_emission = new_value

    def set_process_bethe_heitler(mut self, new_value: Bool):
        self.sim.process_bethe_heitler = new_value

    def set_process_bethe_heitler_cooling(mut self, new_value: Bool):
        self.sim.process_bethe_heitler_cooling = new_value

    def set_process_bethe_heitler_emission(mut self, new_value: Bool):
        self.sim.process_bethe_heitler_emission = new_value

    def set_process_compton_photon_energy_loss(mut self, new_value: Bool):
        self.sim.process_compton_photon_energy_loss = new_value

    def set_process_electron_compton(mut self, new_value: Bool):
        self.sim.process_electron_compton = new_value

    def set_process_electron_compton_cooling(mut self, new_value: Bool):
        self.sim.process_electron_compton_cooling = new_value

    def set_process_electron_compton_emission(mut self, new_value: Bool):
        self.sim.process_electron_compton_emission = new_value

    def set_process_electron_syn(mut self, new_value: Bool):
        self.sim.process_electron_syn = new_value

    def set_process_electron_syn_cooling(mut self, new_value: Bool):
        self.sim.process_electron_syn_cooling = new_value

    def set_process_electron_syn_emission(mut self, new_value: Bool):
        self.sim.process_electron_syn_emission = new_value

    def set_process_escape(mut self, new_value: Bool):
        self.sim.process_escape = new_value

    def set_process_expansion(mut self, new_value: Bool):
        self.sim.process_expansion = new_value

    def set_process_hadronic(mut self, new_value: Bool):
        self.sim.process_hadronic = new_value

    def set_process_merge_positrons_into_electrons(mut self, new_value: Bool):
        var on = (
            new_value and not self.sim.process_merge_positrons_into_electrons
        )
        self.sim.process_merge_positrons_into_electrons = new_value
        if on:
            self._merged_pairs_follow()

    def set_process_muon_compton(mut self, new_value: Bool):
        self.sim.process_muon_compton = new_value

    def set_process_muon_compton_cooling(mut self, new_value: Bool):
        self.sim.process_muon_compton_cooling = new_value

    def set_process_muon_compton_emission(mut self, new_value: Bool):
        self.sim.process_muon_compton_emission = new_value

    def set_process_muon_decay(mut self, new_value: Bool):
        self.sim.process_muon_decay = new_value

    def set_process_muon_syn(mut self, new_value: Bool):
        self.sim.process_muon_syn = new_value

    def set_process_muon_syn_cooling(mut self, new_value: Bool):
        self.sim.process_muon_syn_cooling = new_value

    def set_process_muon_syn_emission(mut self, new_value: Bool):
        self.sim.process_muon_syn_emission = new_value

    def set_process_parse_sed(mut self, new_value: Bool):
        # Steps without parse_sed leave the components as they were. If the
        # user switches parse_sed on after such steps, the components count the
        # particles again from zero, from the next step on. (AM3 went on from
        # the values that they kept, which no longer add up to the totals.)
        if new_value and self.sim.components_stale:
            self.sim.zero_components()
        self.sim.process_parse_sed = new_value

    def set_process_photopion(mut self, new_value: Bool):
        self.sim.process_photopion = new_value

    def set_process_photopion_cooling(mut self, new_value: Bool):
        self.sim.process_photopion_cooling = new_value

    def set_process_photopion_emission(mut self, new_value: Bool):
        self.sim.process_photopion_emission = new_value

    def set_process_photopion_photon_loss(mut self, new_value: Bool):
        self.sim.process_photopion_photon_loss = new_value

    def set_process_pion_compton(mut self, new_value: Bool):
        self.sim.process_pion_compton = new_value

    def set_process_pion_compton_cooling(mut self, new_value: Bool):
        self.sim.process_pion_compton_cooling = new_value

    def set_process_pion_compton_emission(mut self, new_value: Bool):
        self.sim.process_pion_compton_emission = new_value

    def set_process_pion_decay(mut self, new_value: Bool):
        self.sim.process_pion_decay = new_value

    def set_process_pion_syn(mut self, new_value: Bool):
        self.sim.process_pion_syn = new_value

    def set_process_pion_syn_cooling(mut self, new_value: Bool):
        self.sim.process_pion_syn_cooling = new_value

    def set_process_pion_syn_emission(mut self, new_value: Bool):
        self.sim.process_pion_syn_emission = new_value

    def set_process_pp(mut self, new_value: Bool):
        self.sim.process_pp = new_value

    def set_process_pp_cooling(mut self, new_value: Bool):
        self.sim.process_pp_cooling = new_value

    def set_process_pp_emission(mut self, new_value: Bool):
        self.sim.process_pp_emission = new_value

    def set_process_pp_emission_pi0_into_cascade(mut self, new_value: Bool):
        self.sim.process_pp_emission_pi0_into_cascade = new_value

    def set_process_proton_compton(mut self, new_value: Bool):
        self.sim.process_proton_compton = new_value

    def set_process_proton_compton_cooling(mut self, new_value: Bool):
        self.sim.process_proton_compton_cooling = new_value

    def set_process_proton_compton_emission(mut self, new_value: Bool):
        self.sim.process_proton_compton_emission = new_value

    def set_process_proton_syn(mut self, new_value: Bool):
        self.sim.process_proton_syn = new_value

    def set_process_proton_syn_cooling(mut self, new_value: Bool):
        self.sim.process_proton_syn_cooling = new_value

    def set_process_proton_syn_emission(mut self, new_value: Bool):
        self.sim.process_proton_syn_emission = new_value

    def set_process_quantum_syn(mut self, new_value: Bool):
        self.sim.process_quantum_syn = new_value

    def set_process_quantum_syn_cooling(mut self, new_value: Bool):
        self.sim.process_quantum_syn_cooling = new_value

    def set_process_ssa(mut self, new_value: Bool):
        self.sim.process_ssa = new_value

    def set_proton_accel_factor(mut self, eta: Float64) raises:
        Self._check_accel_factor("set_proton_accel_factor", eta)
        self.sim.rp.proton_accel_factor_for_emax_estimate = eta

    def set_solver_simpleqintegration(mut self, new_value: Bool):
        self.sim.solver_simpleqintegration = new_value

    def set_solver_threshold_cool_dom(mut self, new_value: Float64) raises:
        check_finite("set_solver_threshold_cool_dom", new_value)
        self.sim.solver_threshold_cool_dom = new_value

    def set_solver_threshold_esc_dom(mut self, new_value: Float64) raises:
        check_finite("set_solver_threshold_esc_dom", new_value)
        # A bin takes the exact step of escape and injection where its
        # cooling is below this fraction of its escape (AM3's strict test).
        # At 0 or below, no bin does. The weakly cooling bins where escape
        # dominates then take the Chang & Cooper step, which is not exact
        # for them.
        if not (new_value > 0.0):
            raise Error(
                String(
                    "set_solver_threshold_esc_dom(): expected a threshold > 0,",
                    " got ",
                    format_number(new_value, exact=True),
                )
            )
        self.sim.solver_threshold_esc_dom = new_value

    def set_solver_threshold_matrix(mut self, new_value: Float64) raises:
        check_finite("set_solver_threshold_matrix", new_value)
        self.sim.solver_threshold_matrix = new_value

    def set_t_muon_escape(mut self, InputArray: Vec) raises:
        set_rates_from_timescales(self.sim.oEscape.afescMu, InputArray, 1.0)

    def set_t_muon_extra_cooling(mut self, InputArray: Vec) raises:
        set_rates_from_timescales(
            self.sim.oExtraCool.AExtraCoolMu, InputArray, -1.0
        )

    def set_t_neutrino_escape(mut self, InputArray: Vec) raises:
        set_rates_from_timescales(self.sim.oEscape.afescNU, InputArray, 1.0)

    def set_t_neutrino_extra_cooling(mut self, InputArray: Vec) raises:
        set_rates_from_timescales(
            self.sim.oExtraCool.AExtraCoolNU, InputArray, -1.0
        )

    def set_t_neutron_escape(mut self, InputArray: Vec) raises:
        set_rates_from_timescales(self.sim.oEscape.afescNTR, InputArray, 1.0)

    def set_t_neutron_extra_cooling(mut self, InputArray: Vec) raises:
        set_rates_from_timescales(
            self.sim.oExtraCool.AExtraCoolNTR, InputArray, -1.0
        )

    def set_t_pair_escape(mut self, InputArray: Vec) raises:
        set_rates_from_timescales(self.sim.oEscape.afescE, InputArray, T_SSC)

    def set_t_pair_extra_cooling(mut self, InputArray: Vec) raises:
        set_rates_from_timescales(
            self.sim.oExtraCool.AExtraCoolE, InputArray, -T_SSC
        )

    def set_t_photon_escape(mut self, InputArray: Vec) raises:
        set_rates_from_timescales(self.sim.oEscape.afescG, InputArray, T_SSC)

    def set_t_photon_extra_cooling(mut self, InputArray: Vec) raises:
        set_rates_from_timescales(
            self.sim.oExtraCool.AExtraCoolG, InputArray, -T_SSC
        )

    def set_t_pion_escape(mut self, InputArray: Vec) raises:
        set_rates_from_timescales(self.sim.oEscape.afescPipm, InputArray, 1.0)

    def set_t_pion_extra_cooling(mut self, InputArray: Vec) raises:
        set_rates_from_timescales(
            self.sim.oExtraCool.AExtraCoolPipm, InputArray, -1.0
        )

    def set_t_proton_escape(mut self, InputArray: Vec) raises:
        set_rates_from_timescales(self.sim.oEscape.afescPRO, InputArray, 1.0)

    def set_t_proton_extra_cooling(mut self, InputArray: Vec) raises:
        set_rates_from_timescales(
            self.sim.oExtraCool.AExtraCoolPRO, InputArray, -1.0
        )

    # --------------------------------------------------------------------------
    # added processes (tools/am3_mojo_api.json), and AM3's photo-hadronic and
    # pp neutrinos by parent: the pion and the muon decays. In the names,
    # `_gamma_gamma` is the photon-photon origin (gamma gamma -> mu+ mu- and
    # pi+ pi-), and `_eta_decay_` and `_hyperon_decay_` are the at-once chains:
    # the decays of the eta of each origin and of the hyperons of pp
    # collisions, with those of their pions and muons.
    # --------------------------------------------------------------------------
    def _charm_cooling_solver(mut self) raises -> Int:
        for k in [charm_solver(CDP), charm_solver(CDP, True)]:
            if self.sim.S[k].rates_gen == self.sim.gen:
                return self.sim.cooling_solver(k)
        return self._current_cooling(charm_solver(CDP))

    def _current_cooling(mut self, k: Int) raises -> Int:
        """The function is for a species whose rates the last step did not
        compute, so its solver keeps older rates. The step did not evolve the
        species or left it out as empty (SimulationManager.evolve_group). If
        the last step had the hadronic part, which maps the photons onto the
        hadron grid, the target photons are those of that step. Otherwise
        they are the current photons, because after other steps that map can
        be any number of steps old (empty on a fresh object). The map here is
        a local copy, so that the next step does not see it. The two getters
        of a species and dump_state ask for the same rates more than once. So
        the function keeps the rates until a key of theirs changes
        (CoolingKey)."""
        self.sim.sync_cooling_switches()
        var of_step = self.sim.proton_loss_gen == self.sim.gen
        var key = CoolingKey(
            self.sim.gen,
            bitcast[DType.uint64](self.sim.rp.mag_field),
            Int(self.sim.S[k].process_sy)
            + 2 * Int(self.sim.S[k].process_ic)
            + 4 * Int(self.sim.S[k].process_quantum_syn_cooling),
            List[UInt64](),
        )
        ref source = self.sim.dat.n[
            P_photons_on_had_grid if of_step else P_photons
        ]
        key.photons.reserve(len(source))
        for i in range(len(source)):
            key.photons.append(bitcast[DType.uint64](source[i]))
        if len(self.cooling_keys) < len(self.sim.S):
            self.cooling_keys.resize(len(self.sim.S), CoolingKey())
        if key == self.cooling_keys[k]:
            return k
        self.sim.ensure_ic_kernel(k)
        var photons = self.sim.dat.n[P_photons_on_had_grid].copy()
        if not of_step:
            self.sim.photons_to_had_grid(pd(photons))
        var jobs: List[CoolJob] = [
            CoolJob(
                Pointer(to=self.sim.S[k]).unsafe_origin_cast[
                    MutUntrackedOrigin
                ](),
                vp(photons),
                self.sim.rp.mag_field,
            )
        ]
        run_cooling(jobs, self.sim.nthreads)
        _ = photons^  # (the jobs read it through a pointer)
        self.cooling_keys[k] = key^
        return k

    def _inject_at_once(mut self, s: Int, InputArray: Vec) raises:
        assign_divided(self.sim.oInj.inj_at_once[s], InputArray, 1.0)
        self.sim.oInj.at_once_changed = True
        self.sim.oInj.in_used = True

    def _inject_charm(mut self, s: Int, InputArray: Vec) raises:
        assign_divided(self.sim.oInj.inj_charm[s], InputArray, 1.0)
        self.sim.oInj.in_used = True

    def _inject_kaons(mut self, s: Int, InputArray: Vec) raises:
        assign_divided(self.sim.oInj.inj_kaons[s], InputArray, 1.0)
        self.sim.oInj.in_used = True

    def _inject_tau_neutrinos(mut self, k: Int, InputArray: Vec) raises:
        assign_divided(self.sim.oInj.inj_nutau[k], InputArray, 1.0)
        self.sim.oInj.in_used = True

    def _kaon_cooling_solver(mut self) raises -> Int:
        """The photo-hadronic, pp and charm-decay kaons all have the same
        settings. So the K+ solver of the first population that the last step
        evolved holds the current cooling rates."""
        for k in [
            kaon_solver(KP),
            kaon_solver(KP, True),
            SA_K_Cpg + KP,
            SA_K_Cpp + KP,
        ]:
            if self.sim.S[k].rates_gen == self.sim.gen:
                return self.sim.cooling_solver(k)
        return self._current_cooling(kaon_solver(KP))

    def _set_charm(mut self, s: Int, InputArray: Vec) raises:
        var old = self.sim.dat.n[P_charm + s].copy()
        assign_divided(self.sim.dat.n[P_charm + s], InputArray, 1.0)
        self.sim.share_out(
            [P_charm_pg + s, P_charm_pp + s],
            P_charm_in + s,
            old,
            InputArray,
            [P_charm_Bpp + s],
        )
        self.sim.oInj.in_used = True

    def _set_kaons(mut self, s: Int, InputArray: Vec) raises:
        var old = self.sim.dat.n[P_kaon_plus + s].copy()
        assign_divided(self.sim.dat.n[P_kaon_plus + s], InputArray, 1.0)
        self.sim.share_out(
            [
                P_kaon_plus_pg + s,
                P_kaon_plus_pp + s,
                P_kaon_plus_Cpg + s,
                P_kaon_plus_Cpp + s,
            ],
            P_kaon_plus_in + s,
            old,
            InputArray,
            [P_kaon_plus_Bpp + s],
        )
        self.sim.oInj.in_used = True

    def _set_tau_neutrinos(mut self, k: Int, InputArray: Vec) raises:
        # No array holds the total of the nu_tau (_nu). So the check of
        # assign_divided needs a copy.
        var old = self._nu(NU_TOTAL, 2, k == 1)
        var new = old.copy()
        assign_divided(new, InputArray, 1.0)
        self.sim.share_out(
            [P_neutrino_tau_Cpg + k, P_neutrino_tau_Cpp + k],
            P_neutrino_tau_in + k,
            old,
            new,
            [P_neutrino_tau_Bpp + k],
        )
        self.sim.oInj.in_used = True

    def get_anti_D_zero(mut self) -> Vec:
        return self.sim.dat.n[P_charm + CD0B].copy()

    def get_anti_Lambda_c_minus(mut self) -> Vec:
        return self.sim.dat.n[P_charm + CLCB].copy()

    def get_charm_hadrons(mut self) -> Vec:
        var res = self.sim.dat.n[P_charm].copy()
        for s in range(1, N_CHARM):
            for i in range(len(res)):
                res[i] += self.sim.dat.n[P_charm + s][i]
        return res^

    def get_charm_hadrons_bottom_decay_proton_proton(mut self) -> Vec:
        var res = self.sim.dat.n[P_charm_Bpp].copy()
        for s in range(1, N_CHARM):
            self._add_into(res, P_charm_Bpp + s)
        return res^

    def get_cold_electron_density(mut self) -> Float64:
        return self.sim.cold_ele * N_SSC

    def get_cold_positron_density(mut self) -> Float64:
        return self.sim.cold_pos * N_SSC

    def get_D_minus(mut self) -> Vec:
        return self.sim.dat.n[P_charm + CDM].copy()

    def get_D_plus(mut self) -> Vec:
        return self.sim.dat.n[P_charm + CDP].copy()

    def get_D_zero(mut self) -> Vec:
        return self.sim.dat.n[P_charm + CD0].copy()

    def get_Ds_minus(mut self) -> Vec:
        return self.sim.dat.n[P_charm + CDSM].copy()

    def get_Ds_plus(mut self) -> Vec:
        return self.sim.dat.n[P_charm + CDSP].copy()

    def get_electron_anti_neutrinos_bottom_decay_proton_proton(
        mut self, oscillated: Bool = False
    ) -> Vec:
        return self._nu_flavor(NU_BOTTOM_PP, 0, True, oscillated)

    def get_electron_anti_neutrinos_charm_decay_photopion(
        mut self, oscillated: Bool = False
    ) -> Vec:
        return self._nu_flavor(NU_CHARM_PG, 0, True, oscillated)

    def get_electron_anti_neutrinos_charm_decay_proton_proton(
        mut self, oscillated: Bool = False
    ) -> Vec:
        return self._nu_flavor(NU_CHARM_PP, 0, True, oscillated)

    def get_electron_anti_neutrinos_eta_decay_photopion(
        mut self, oscillated: Bool = False
    ) -> Vec:
        return self._nu_flavor(NU_ETA_PG, 0, True, oscillated)

    def get_electron_anti_neutrinos_eta_decay_proton_proton(
        mut self, oscillated: Bool = False
    ) -> Vec:
        return self._nu_flavor(NU_ETA_PP, 0, True, oscillated)

    def get_electron_anti_neutrinos_gamma_gamma(
        mut self, oscillated: Bool = False
    ) -> Vec:
        return self._nu_flavor(NU_GG, 0, True, oscillated)

    def get_electron_anti_neutrinos_gamma_gamma_hadrons(
        mut self, oscillated: Bool = False
    ) -> Vec:
        return self._nu_flavor(NU_HADRONS_GG, 0, True, oscillated)

    def get_electron_anti_neutrinos_hyperon_decay_proton_proton(
        mut self, oscillated: Bool = False
    ) -> Vec:
        return self._nu_flavor(NU_HYPERON_PP, 0, True, oscillated)

    def get_electron_anti_neutrinos_kaon_decay_photopion(
        mut self, oscillated: Bool = False
    ) -> Vec:
        return self._nu_flavor(NU_KAON_PG, 0, True, oscillated)

    def get_electron_anti_neutrinos_kaon_decay_proton_proton(
        mut self, oscillated: Bool = False
    ) -> Vec:
        return self._nu_flavor(NU_KAON_PP, 0, True, oscillated)

    def get_electron_anti_neutrinos_muon_decay_gamma_gamma(
        mut self, oscillated: Bool = False
    ) -> Vec:
        return self._nu_flavor(NU_MUON_GG, 0, True, oscillated)

    def get_electron_anti_neutrinos_muon_decay_photopion(
        mut self, oscillated: Bool = False
    ) -> Vec:
        return self._nu_flavor(NU_MUON_PG, 0, True, oscillated)

    def get_electron_anti_neutrinos_muon_decay_proton_proton(
        mut self, oscillated: Bool = False
    ) -> Vec:
        return self._nu_flavor(NU_MUON_PP, 0, True, oscillated)

    def get_electron_anti_neutrinos_neutron_decay(
        mut self, oscillated: Bool = False
    ) -> Vec:
        return self._nu_flavor(NU_NEUTRON, 0, True, oscillated)

    def get_electron_anti_neutrinos_pion_decay_gamma_gamma(
        mut self, oscillated: Bool = False
    ) -> Vec:
        return self._nu_flavor(NU_PION_GG, 0, True, oscillated)

    def get_electron_anti_neutrinos_pion_decay_photopion(
        mut self, oscillated: Bool = False
    ) -> Vec:
        return self._nu_flavor(NU_PION_PG, 0, True, oscillated)

    def get_electron_anti_neutrinos_pion_decay_proton_proton(
        mut self, oscillated: Bool = False
    ) -> Vec:
        return self._nu_flavor(NU_PION_PP, 0, True, oscillated)

    def get_electron_anti_neutrinos_proton_proton_low_energy(
        mut self, oscillated: Bool = False
    ) -> Vec:
        return self._nu_flavor(NU_LOW_PP, 0, True, oscillated)

    def get_electron_neutrinos_bottom_decay_proton_proton(
        mut self, oscillated: Bool = False
    ) -> Vec:
        return self._nu_flavor(NU_BOTTOM_PP, 0, False, oscillated)

    def get_electron_neutrinos_charm_decay_photopion(
        mut self, oscillated: Bool = False
    ) -> Vec:
        return self._nu_flavor(NU_CHARM_PG, 0, False, oscillated)

    def get_electron_neutrinos_charm_decay_proton_proton(
        mut self, oscillated: Bool = False
    ) -> Vec:
        return self._nu_flavor(NU_CHARM_PP, 0, False, oscillated)

    def get_electron_neutrinos_eta_decay_photopion(
        mut self, oscillated: Bool = False
    ) -> Vec:
        return self._nu_flavor(NU_ETA_PG, 0, False, oscillated)

    def get_electron_neutrinos_eta_decay_proton_proton(
        mut self, oscillated: Bool = False
    ) -> Vec:
        return self._nu_flavor(NU_ETA_PP, 0, False, oscillated)

    def get_electron_neutrinos_gamma_gamma(
        mut self, oscillated: Bool = False
    ) -> Vec:
        return self._nu_flavor(NU_GG, 0, False, oscillated)

    def get_electron_neutrinos_gamma_gamma_hadrons(
        mut self, oscillated: Bool = False
    ) -> Vec:
        return self._nu_flavor(NU_HADRONS_GG, 0, False, oscillated)

    def get_electron_neutrinos_hyperon_decay_proton_proton(
        mut self, oscillated: Bool = False
    ) -> Vec:
        return self._nu_flavor(NU_HYPERON_PP, 0, False, oscillated)

    def get_electron_neutrinos_kaon_decay_photopion(
        mut self, oscillated: Bool = False
    ) -> Vec:
        return self._nu_flavor(NU_KAON_PG, 0, False, oscillated)

    def get_electron_neutrinos_kaon_decay_proton_proton(
        mut self, oscillated: Bool = False
    ) -> Vec:
        return self._nu_flavor(NU_KAON_PP, 0, False, oscillated)

    def get_electron_neutrinos_muon_decay_gamma_gamma(
        mut self, oscillated: Bool = False
    ) -> Vec:
        return self._nu_flavor(NU_MUON_GG, 0, False, oscillated)

    def get_electron_neutrinos_muon_decay_photopion(
        mut self, oscillated: Bool = False
    ) -> Vec:
        return self._nu_flavor(NU_MUON_PG, 0, False, oscillated)

    def get_electron_neutrinos_muon_decay_proton_proton(
        mut self, oscillated: Bool = False
    ) -> Vec:
        return self._nu_flavor(NU_MUON_PP, 0, False, oscillated)

    def get_electron_neutrinos_pion_decay_gamma_gamma(
        mut self, oscillated: Bool = False
    ) -> Vec:
        return self._nu_flavor(NU_PION_GG, 0, False, oscillated)

    def get_electron_neutrinos_pion_decay_photopion(
        mut self, oscillated: Bool = False
    ) -> Vec:
        return self._nu_flavor(NU_PION_PG, 0, False, oscillated)

    def get_electron_neutrinos_pion_decay_proton_proton(
        mut self, oscillated: Bool = False
    ) -> Vec:
        return self._nu_flavor(NU_PION_PP, 0, False, oscillated)

    def get_electron_neutrinos_proton_proton_low_energy(
        mut self, oscillated: Bool = False
    ) -> Vec:
        return self._nu_flavor(NU_LOW_PP, 0, False, oscillated)

    def get_electrons_neutron_decay(mut self) -> Vec:
        return scaled(self.sim.dat.n[P_pairs_ndec], N_SSC)

    def get_injection_rate_anti_B_zero(mut self) -> Vec:
        return self.sim.oInj.inj_at_once[in_bottom(BB0) + 1].copy()

    def get_injection_rate_anti_Bs_zero(mut self) -> Vec:
        return self.sim.oInj.inj_at_once[in_bottom(BBS) + 1].copy()

    def get_injection_rate_anti_D_zero(mut self) -> Vec:
        return self.sim.oInj.inj_charm[CD0B].copy()

    def get_injection_rate_anti_Lambda(mut self) -> Vec:
        return self.sim.oInj.inj_at_once[in_hyperon(X_LAM) + 1].copy()

    def get_injection_rate_anti_Lambda_b_zero(mut self) -> Vec:
        return self.sim.oInj.inj_at_once[in_bottom(BLB)].copy()

    def get_injection_rate_anti_Lambda_c_minus(mut self) -> Vec:
        return self.sim.oInj.inj_charm[CLCB].copy()

    def get_injection_rate_anti_Sigma_minus(mut self) -> Vec:
        return self.sim.oInj.inj_at_once[in_hyperon(X_SIGP) + 1].copy()

    def get_injection_rate_anti_Sigma_plus(mut self) -> Vec:
        return self.sim.oInj.inj_at_once[in_hyperon(X_SIGM) + 1].copy()

    def get_injection_rate_anti_Sigma_zero(mut self) -> Vec:
        return self.sim.oInj.inj_at_once[in_hyperon(X_SIG0) + 1].copy()

    def get_injection_rate_anti_Xi_plus(mut self) -> Vec:
        return self.sim.oInj.inj_at_once[in_hyperon(X_XIM) + 1].copy()

    def get_injection_rate_anti_Xi_zero(mut self) -> Vec:
        return self.sim.oInj.inj_at_once[in_hyperon(X_XI0) + 1].copy()

    def get_injection_rate_B_minus(mut self) -> Vec:
        return self.sim.oInj.inj_at_once[in_bottom(BBP) + 1].copy()

    def get_injection_rate_B_plus(mut self) -> Vec:
        return self.sim.oInj.inj_at_once[in_bottom(BBP)].copy()

    def get_injection_rate_B_zero(mut self) -> Vec:
        return self.sim.oInj.inj_at_once[in_bottom(BB0)].copy()

    def get_injection_rate_Bs_zero(mut self) -> Vec:
        return self.sim.oInj.inj_at_once[in_bottom(BBS)].copy()

    def get_injection_rate_D_minus(mut self) -> Vec:
        return self.sim.oInj.inj_charm[CDM].copy()

    def get_injection_rate_D_plus(mut self) -> Vec:
        return self.sim.oInj.inj_charm[CDP].copy()

    def get_injection_rate_D_zero(mut self) -> Vec:
        return self.sim.oInj.inj_charm[CD0].copy()

    def get_injection_rate_Ds_minus(mut self) -> Vec:
        return self.sim.oInj.inj_charm[CDSM].copy()

    def get_injection_rate_Ds_plus(mut self) -> Vec:
        return self.sim.oInj.inj_charm[CDSP].copy()

    def get_injection_rate_eta(mut self) -> Vec:
        return self.sim.oInj.inj_at_once[IN_ETA].copy()

    def get_injection_rate_kaon_0L(mut self) -> Vec:
        return self.sim.oInj.inj_kaons[KL].copy()

    def get_injection_rate_kaon_0S(mut self) -> Vec:
        return self.sim.oInj.inj_kaons[KS].copy()

    def get_injection_rate_kaon_minus(mut self) -> Vec:
        return self.sim.oInj.inj_kaons[KM].copy()

    def get_injection_rate_kaon_plus(mut self) -> Vec:
        return self.sim.oInj.inj_kaons[KP].copy()

    def get_injection_rate_Lambda(mut self) -> Vec:
        return self.sim.oInj.inj_at_once[in_hyperon(X_LAM)].copy()

    def get_injection_rate_Lambda_b_zero(mut self) -> Vec:
        return self.sim.oInj.inj_at_once[in_bottom(BLB) + 1].copy()

    def get_injection_rate_Lambda_c_plus(mut self) -> Vec:
        return self.sim.oInj.inj_charm[CLC].copy()

    def get_injection_rate_Sigma_minus(mut self) -> Vec:
        return self.sim.oInj.inj_at_once[in_hyperon(X_SIGM)].copy()

    def get_injection_rate_Sigma_plus(mut self) -> Vec:
        return self.sim.oInj.inj_at_once[in_hyperon(X_SIGP)].copy()

    def get_injection_rate_Sigma_zero(mut self) -> Vec:
        return self.sim.oInj.inj_at_once[in_hyperon(X_SIG0)].copy()

    def get_injection_rate_tau_anti_neutrinos(mut self) -> Vec:
        return self.sim.oInj.inj_nutau[1].copy()

    def get_injection_rate_tau_neutrinos(mut self) -> Vec:
        return self.sim.oInj.inj_nutau[0].copy()

    def get_injection_rate_Xi_minus(mut self) -> Vec:
        return self.sim.oInj.inj_at_once[in_hyperon(X_XIM)].copy()

    def get_injection_rate_Xi_zero(mut self) -> Vec:
        return self.sim.oInj.inj_at_once[in_hyperon(X_XI0)].copy()

    def get_kaon_0L(mut self) -> Vec:
        return self.sim.dat.n[P_kaon_0L].copy()

    def get_kaon_0S(mut self) -> Vec:
        return self.sim.dat.n[P_kaon_0S].copy()

    def get_kaon_minus(mut self) -> Vec:
        return self.sim.dat.n[P_kaon_minus].copy()

    def get_kaon_plus(mut self) -> Vec:
        return self.sim.dat.n[P_kaon_plus].copy()

    def get_kaons(mut self) -> Vec:
        return summed(
            1.0, self.sim.dat.n[P_kaon_plus], self.sim.dat.n[P_kaon_minus]
        )

    def get_Lambda_c_plus(mut self) -> Vec:
        return self.sim.dat.n[P_charm + CLC].copy()

    def get_mu_minus_left_gamma_gamma(mut self) -> Vec:
        return self.sim.dat.n[P_muon_plus_left_gg + 2].copy()

    def get_mu_minus_right_gamma_gamma(mut self) -> Vec:
        return self.sim.dat.n[P_muon_plus_left_gg + 3].copy()

    def get_mu_plus_left_gamma_gamma(mut self) -> Vec:
        return self.sim.dat.n[P_muon_plus_left_gg].copy()

    def get_mu_plus_right_gamma_gamma(mut self) -> Vec:
        return self.sim.dat.n[P_muon_plus_left_gg + 1].copy()

    def get_muon_anti_neutrinos_bottom_decay_proton_proton(
        mut self, oscillated: Bool = False
    ) -> Vec:
        return self._nu_flavor(NU_BOTTOM_PP, 1, True, oscillated)

    def get_muon_anti_neutrinos_charm_decay_photopion(
        mut self, oscillated: Bool = False
    ) -> Vec:
        return self._nu_flavor(NU_CHARM_PG, 1, True, oscillated)

    def get_muon_anti_neutrinos_charm_decay_proton_proton(
        mut self, oscillated: Bool = False
    ) -> Vec:
        return self._nu_flavor(NU_CHARM_PP, 1, True, oscillated)

    def get_muon_anti_neutrinos_eta_decay_photopion(
        mut self, oscillated: Bool = False
    ) -> Vec:
        return self._nu_flavor(NU_ETA_PG, 1, True, oscillated)

    def get_muon_anti_neutrinos_eta_decay_proton_proton(
        mut self, oscillated: Bool = False
    ) -> Vec:
        return self._nu_flavor(NU_ETA_PP, 1, True, oscillated)

    def get_muon_anti_neutrinos_gamma_gamma(
        mut self, oscillated: Bool = False
    ) -> Vec:
        return self._nu_flavor(NU_GG, 1, True, oscillated)

    def get_muon_anti_neutrinos_gamma_gamma_hadrons(
        mut self, oscillated: Bool = False
    ) -> Vec:
        return self._nu_flavor(NU_HADRONS_GG, 1, True, oscillated)

    def get_muon_anti_neutrinos_hyperon_decay_proton_proton(
        mut self, oscillated: Bool = False
    ) -> Vec:
        return self._nu_flavor(NU_HYPERON_PP, 1, True, oscillated)

    def get_muon_anti_neutrinos_kaon_decay_photopion(
        mut self, oscillated: Bool = False
    ) -> Vec:
        return self._nu_flavor(NU_KAON_PG, 1, True, oscillated)

    def get_muon_anti_neutrinos_kaon_decay_proton_proton(
        mut self, oscillated: Bool = False
    ) -> Vec:
        return self._nu_flavor(NU_KAON_PP, 1, True, oscillated)

    def get_muon_anti_neutrinos_muon_decay_gamma_gamma(
        mut self, oscillated: Bool = False
    ) -> Vec:
        return self._nu_flavor(NU_MUON_GG, 1, True, oscillated)

    def get_muon_anti_neutrinos_muon_decay_photopion(
        mut self, oscillated: Bool = False
    ) -> Vec:
        return self._nu_flavor(NU_MUON_PG, 1, True, oscillated)

    def get_muon_anti_neutrinos_muon_decay_proton_proton(
        mut self, oscillated: Bool = False
    ) -> Vec:
        return self._nu_flavor(NU_MUON_PP, 1, True, oscillated)

    def get_muon_anti_neutrinos_neutron_decay(
        mut self, oscillated: Bool = False
    ) -> Vec:
        return self._nu_flavor(NU_NEUTRON, 1, True, oscillated)

    def get_muon_anti_neutrinos_pion_decay_gamma_gamma(
        mut self, oscillated: Bool = False
    ) -> Vec:
        return self._nu_flavor(NU_PION_GG, 1, True, oscillated)

    def get_muon_anti_neutrinos_pion_decay_photopion(
        mut self, oscillated: Bool = False
    ) -> Vec:
        return self._nu_flavor(NU_PION_PG, 1, True, oscillated)

    def get_muon_anti_neutrinos_pion_decay_proton_proton(
        mut self, oscillated: Bool = False
    ) -> Vec:
        return self._nu_flavor(NU_PION_PP, 1, True, oscillated)

    def get_muon_anti_neutrinos_proton_proton_low_energy(
        mut self, oscillated: Bool = False
    ) -> Vec:
        return self._nu_flavor(NU_LOW_PP, 1, True, oscillated)

    def get_muon_neutrinos_bottom_decay_proton_proton(
        mut self, oscillated: Bool = False
    ) -> Vec:
        return self._nu_flavor(NU_BOTTOM_PP, 1, False, oscillated)

    def get_muon_neutrinos_charm_decay_photopion(
        mut self, oscillated: Bool = False
    ) -> Vec:
        return self._nu_flavor(NU_CHARM_PG, 1, False, oscillated)

    def get_muon_neutrinos_charm_decay_proton_proton(
        mut self, oscillated: Bool = False
    ) -> Vec:
        return self._nu_flavor(NU_CHARM_PP, 1, False, oscillated)

    def get_muon_neutrinos_eta_decay_photopion(
        mut self, oscillated: Bool = False
    ) -> Vec:
        return self._nu_flavor(NU_ETA_PG, 1, False, oscillated)

    def get_muon_neutrinos_eta_decay_proton_proton(
        mut self, oscillated: Bool = False
    ) -> Vec:
        return self._nu_flavor(NU_ETA_PP, 1, False, oscillated)

    def get_muon_neutrinos_gamma_gamma(
        mut self, oscillated: Bool = False
    ) -> Vec:
        return self._nu_flavor(NU_GG, 1, False, oscillated)

    def get_muon_neutrinos_gamma_gamma_hadrons(
        mut self, oscillated: Bool = False
    ) -> Vec:
        return self._nu_flavor(NU_HADRONS_GG, 1, False, oscillated)

    def get_muon_neutrinos_hyperon_decay_proton_proton(
        mut self, oscillated: Bool = False
    ) -> Vec:
        return self._nu_flavor(NU_HYPERON_PP, 1, False, oscillated)

    def get_muon_neutrinos_kaon_decay_photopion(
        mut self, oscillated: Bool = False
    ) -> Vec:
        return self._nu_flavor(NU_KAON_PG, 1, False, oscillated)

    def get_muon_neutrinos_kaon_decay_proton_proton(
        mut self, oscillated: Bool = False
    ) -> Vec:
        return self._nu_flavor(NU_KAON_PP, 1, False, oscillated)

    def get_muon_neutrinos_muon_decay_gamma_gamma(
        mut self, oscillated: Bool = False
    ) -> Vec:
        return self._nu_flavor(NU_MUON_GG, 1, False, oscillated)

    def get_muon_neutrinos_muon_decay_photopion(
        mut self, oscillated: Bool = False
    ) -> Vec:
        return self._nu_flavor(NU_MUON_PG, 1, False, oscillated)

    def get_muon_neutrinos_muon_decay_proton_proton(
        mut self, oscillated: Bool = False
    ) -> Vec:
        return self._nu_flavor(NU_MUON_PP, 1, False, oscillated)

    def get_muon_neutrinos_pion_decay_gamma_gamma(
        mut self, oscillated: Bool = False
    ) -> Vec:
        return self._nu_flavor(NU_PION_GG, 1, False, oscillated)

    def get_muon_neutrinos_pion_decay_photopion(
        mut self, oscillated: Bool = False
    ) -> Vec:
        return self._nu_flavor(NU_PION_PG, 1, False, oscillated)

    def get_muon_neutrinos_pion_decay_proton_proton(
        mut self, oscillated: Bool = False
    ) -> Vec:
        return self._nu_flavor(NU_PION_PP, 1, False, oscillated)

    def get_muon_neutrinos_proton_proton_low_energy(
        mut self, oscillated: Bool = False
    ) -> Vec:
        return self._nu_flavor(NU_LOW_PP, 1, False, oscillated)

    def get_muons_gamma_gamma(mut self) -> Vec:
        return summed(
            1.0,
            self.sim.dat.n[P_muon_plus_left_gg + 2],
            self.sim.dat.n[P_muon_plus_left_gg + 3],
            self.sim.dat.n[P_muon_plus_left_gg],
            self.sim.dat.n[P_muon_plus_left_gg + 1],
        )

    def get_neutrino_mass_ordering_inverted(mut self) -> Bool:
        return self.inverted_mass_ordering

    def get_neutrino_oscillation_probabilities(mut self) -> Vec:
        var p = oscillation_probabilities(self.inverted_mass_ordering)
        var res = zeros(N_FLAVORS * N_FLAVORS)
        for k in range(N_FLAVORS * N_FLAVORS):
            res[k] = p[k]
        return res^

    def get_neutrinos_bottom_decay_proton_proton(mut self) -> Vec:
        var res = self.sim.dat.n[P_neutrino_el_Bpp].copy()
        for k in range(1, 4):
            self._add_into(res, P_neutrino_el_Bpp + k)
        for k in range(2):
            self._add_into(res, P_neutrino_tau_Bpp + k)
        return res^

    def get_neutrinos_charm_decay_photopion(mut self) -> Vec:
        return self._with_tau_neutrinos(
            summed(
                1.0,
                self.sim.dat.n[P_neutrino_el_Cpg],
                self.sim.dat.n[P_neutrino_el_Cpg + 1],
                self.sim.dat.n[P_neutrino_el_Cpg + 2],
                self.sim.dat.n[P_neutrino_el_Cpg + 3],
            ),
            P_neutrino_tau_Cpg,
        )

    def get_neutrinos_charm_decay_proton_proton(mut self) -> Vec:
        return self._with_tau_neutrinos(
            summed(
                1.0,
                self.sim.dat.n[P_neutrino_el_Cpp],
                self.sim.dat.n[P_neutrino_el_Cpp + 1],
                self.sim.dat.n[P_neutrino_el_Cpp + 2],
                self.sim.dat.n[P_neutrino_el_Cpp + 3],
            ),
            P_neutrino_tau_Cpp,
        )

    def get_neutrinos_eta_decay_photopion(mut self) -> Vec:
        return summed(
            1.0,
            self.sim.dat.n[P_neutrino_el_Epg],
            self.sim.dat.n[P_neutrino_el_Epg + 1],
            self.sim.dat.n[P_neutrino_el_Epg + 2],
            self.sim.dat.n[P_neutrino_el_Epg + 3],
        )

    def get_neutrinos_eta_decay_proton_proton(mut self) -> Vec:
        return summed(
            1.0,
            self.sim.dat.n[P_neutrino_el_Epp],
            self.sim.dat.n[P_neutrino_el_Epp + 1],
            self.sim.dat.n[P_neutrino_el_Epp + 2],
            self.sim.dat.n[P_neutrino_el_Epp + 3],
        )

    def get_neutrinos_gamma_gamma(mut self) -> Vec:
        return summed(
            1.0,
            self.get_electron_neutrinos_gamma_gamma(),
            self.get_electron_anti_neutrinos_gamma_gamma(),
            self.get_muon_neutrinos_gamma_gamma(),
            self.get_muon_anti_neutrinos_gamma_gamma(),
        )

    def get_neutrinos_gamma_gamma_hadrons(mut self) -> Vec:
        return summed(
            1.0,
            self.sim.dat.n[P_neutrino_el_Hgg],
            self.sim.dat.n[P_neutrino_el_Hgg + 1],
            self.sim.dat.n[P_neutrino_el_Hgg + 2],
            self.sim.dat.n[P_neutrino_el_Hgg + 3],
        )

    def get_neutrinos_hyperon_decay_proton_proton(mut self) -> Vec:
        return summed(
            1.0,
            self.sim.dat.n[P_neutrino_el_Ypp],
            self.sim.dat.n[P_neutrino_el_Ypp + 1],
            self.sim.dat.n[P_neutrino_el_Ypp + 2],
            self.sim.dat.n[P_neutrino_el_Ypp + 3],
        )

    def get_neutrinos_kaon_decay_photopion(mut self) -> Vec:
        return summed(
            1.0,
            self.sim.dat.n[P_neutrino_el_Kpg],
            self.sim.dat.n[P_neutrino_el_Kpg + 1],
            self.sim.dat.n[P_neutrino_el_Kpg + 2],
            self.sim.dat.n[P_neutrino_el_Kpg + 3],
        )

    def get_neutrinos_kaon_decay_proton_proton(mut self) -> Vec:
        return summed(
            1.0,
            self.sim.dat.n[P_neutrino_el_Kpp],
            self.sim.dat.n[P_neutrino_el_Kpp + 1],
            self.sim.dat.n[P_neutrino_el_Kpp + 2],
            self.sim.dat.n[P_neutrino_el_Kpp + 3],
        )

    def get_neutrinos_muon_decay_gamma_gamma(mut self) -> Vec:
        return summed(
            1.0,
            self.sim.dat.n[P_neutrino_el_gg],
            self.sim.dat.n[P_neutrino_el_gg + 1],
            self.sim.dat.n[P_neutrino_el_gg + 2],
            self.sim.dat.n[P_neutrino_el_gg + 3],
        )

    def get_neutrinos_muon_decay_photopion(mut self) -> Vec:
        return summed(
            1.0,
            self.sim.dat.n[P_neutrino_el_pg],
            self.sim.dat.n[P_neutrino_el_anti_pg],
            self.sim.dat.n[P_neutrino_mu_pg],
            self.sim.dat.n[P_neutrino_mu_anti_pg],
        )

    def get_neutrinos_muon_decay_proton_proton(mut self) -> Vec:
        return summed(
            1.0,
            self.sim.dat.n[P_neutrino_el_pp],
            self.sim.dat.n[P_neutrino_el_anti_pp],
            self.sim.dat.n[P_neutrino_mu_pp],
            self.sim.dat.n[P_neutrino_mu_anti_pp],
        )

    def get_neutrinos_pion_decay_gamma_gamma(mut self) -> Vec:
        return summed(
            1.0,
            self.sim.dat.n[P_neutrino_mu_pidec_gg],
            self.sim.dat.n[P_neutrino_mu_pidec_gg + 1],
        )

    def get_neutrinos_pion_decay_photopion(mut self) -> Vec:
        return summed(
            1.0,
            self.sim.dat.n[P_neutrino_mu_pidec_pg],
            self.sim.dat.n[P_neutrino_mu_pidec_pg + 1],
        )

    def get_neutrinos_pion_decay_proton_proton(mut self) -> Vec:
        return summed(
            1.0,
            self.sim.dat.n[P_neutrino_mu_pidec_pp],
            self.sim.dat.n[P_neutrino_mu_pidec_pp + 1],
        )

    def get_neutrinos_proton_proton_low_energy(mut self) -> Vec:
        return summed(
            1.0,
            self.sim.dat.n[P_neutrino_el_Lpp],
            self.sim.dat.n[P_neutrino_el_Lpp + 1],
            self.sim.dat.n[P_neutrino_el_Lpp + 2],
            self.sim.dat.n[P_neutrino_el_Lpp + 3],
        )

    def get_neutrons_proton_proton(mut self) -> Vec:
        return self.sim.dat.n[P_neutrons_pp].copy()

    def get_pairs_double(mut self) -> Vec:
        return scaled(self.sim.dat.n[P_pairs_dbl], N_SSC)

    def get_pairs_magnetic(mut self) -> Vec:
        return scaled(self.sim.dat.n[P_pairs_mag], N_SSC)

    def get_pairs_pion_dalitz(mut self) -> Vec:
        return scaled(self.sim.dat.n[P_pairs_dal], N_SSC)

    def get_pairs_target_gas(mut self) -> Vec:
        return scaled(self.sim.dat.n[P_pairs_gas], N_SSC)

    def get_pairs_triplet(mut self) -> Vec:
        return scaled(self.sim.dat.n[P_pairs_tpp], N_SSC)

    def get_photons_bremsstrahlung(mut self) -> Vec:
        return scaled(self.sim.dat.n[P_photons_brems], N_SSC)

    def get_photons_charm_compton(mut self) -> Vec:
        return scaled(self.sim.dat.n[P_photons_cic], N_SSC)

    def get_photons_charm_syn(mut self) -> Vec:
        return scaled(self.sim.dat.n[P_photons_csy], N_SSC)

    def get_photons_double_pairs_compton(mut self) -> Vec:
        return scaled(self.sim.dat.n[P_photons_dblic], N_SSC)

    def get_photons_double_pairs_syn(mut self) -> Vec:
        return scaled(self.sim.dat.n[P_photons_dblsy], N_SSC)

    def get_photons_double_pairs_syn_compton(mut self) -> Vec:
        return summed(
            N_SSC,
            self.sim.dat.n[P_photons_dblsy],
            self.sim.dat.n[P_photons_dblic],
        )

    def get_photons_gas_annihilation(mut self) -> Vec:
        return scaled(self.sim.dat.n[P_photons_gas_ann], N_SSC)

    def get_photons_gas_compton(mut self) -> Vec:
        return scaled(self.sim.dat.n[P_photons_gas_compton], N_SSC)

    def get_photons_kaons_compton(mut self) -> Vec:
        return scaled(self.sim.dat.n[P_photons_kic], N_SSC)

    def get_photons_kaons_syn(mut self) -> Vec:
        return scaled(self.sim.dat.n[P_photons_ksy], N_SSC)

    def get_photons_magnetic_pairs_compton(mut self) -> Vec:
        return scaled(self.sim.dat.n[P_photons_magic], N_SSC)

    def get_photons_magnetic_pairs_syn(mut self) -> Vec:
        return scaled(self.sim.dat.n[P_photons_magsy], N_SSC)

    def get_photons_magnetic_pairs_syn_compton(mut self) -> Vec:
        return summed(
            N_SSC,
            self.sim.dat.n[P_photons_magsy],
            self.sim.dat.n[P_photons_magic],
        )

    def get_photons_neutron_decay_electrons_compton(mut self) -> Vec:
        return scaled(self.sim.dat.n[P_photons_ndecic], N_SSC)

    def get_photons_neutron_decay_electrons_syn(mut self) -> Vec:
        return scaled(self.sim.dat.n[P_photons_ndecsy], N_SSC)

    def get_photons_neutron_decay_electrons_syn_compton(mut self) -> Vec:
        return summed(
            N_SSC,
            self.sim.dat.n[P_photons_ndecsy],
            self.sim.dat.n[P_photons_ndecic],
        )

    def get_photons_pair_annihilation(mut self) -> Vec:
        return scaled(self.sim.dat.n[P_photons_pair_ann], N_SSC)

    def get_photons_pi0_decay_gamma_gamma(mut self) -> Vec:
        return scaled(self.sim.dat.n[P_photons_pi0_gg], N_SSC)

    def get_photons_pi0_decay_gamma_gamma_hadrons(mut self) -> Vec:
        return scaled(self.sim.dat.n[P_photons_pi0_Hgg], N_SSC)

    def get_photons_pi0_decay_proton_proton_low_energy(mut self) -> Vec:
        return scaled(self.sim.dat.n[P_photons_pi0_Lpp], N_SSC)

    def get_photons_pion_dalitz_pairs_compton(mut self) -> Vec:
        return scaled(self.sim.dat.n[P_photons_dalic], N_SSC)

    def get_photons_pion_dalitz_pairs_syn(mut self) -> Vec:
        return scaled(self.sim.dat.n[P_photons_dalsy], N_SSC)

    def get_photons_pion_dalitz_pairs_syn_compton(mut self) -> Vec:
        return summed(
            N_SSC,
            self.sim.dat.n[P_photons_dalsy],
            self.sim.dat.n[P_photons_dalic],
        )

    def get_photons_slow_electron_compton(mut self) -> Vec:
        return scaled(self.sim.dat.n[P_photons_slow_compton], N_SSC)

    def get_photons_target_gas_pairs_compton(mut self) -> Vec:
        return scaled(self.sim.dat.n[P_photons_gasic], N_SSC)

    def get_photons_target_gas_pairs_syn(mut self) -> Vec:
        return scaled(self.sim.dat.n[P_photons_gassy], N_SSC)

    def get_photons_target_gas_pairs_syn_compton(mut self) -> Vec:
        return summed(
            N_SSC,
            self.sim.dat.n[P_photons_gassy],
            self.sim.dat.n[P_photons_gasic],
        )

    def get_photons_triplet_pairs_compton(mut self) -> Vec:
        return scaled(self.sim.dat.n[P_photons_tppic], N_SSC)

    def get_photons_triplet_pairs_syn(mut self) -> Vec:
        return scaled(self.sim.dat.n[P_photons_tppsy], N_SSC)

    def get_photons_triplet_pairs_syn_compton(mut self) -> Vec:
        return summed(
            N_SSC,
            self.sim.dat.n[P_photons_tppsy],
            self.sim.dat.n[P_photons_tppic],
        )

    def get_pion_minus_gamma_gamma(mut self) -> Vec:
        return self.sim.dat.n[P_pion_minus_gg].copy()

    def get_pion_minus_gamma_gamma_hadrons(mut self) -> Vec:
        return self.sim.dat.n[P_pion_plus_Hgg + 1].copy()

    def get_pion_minus_proton_proton_low_energy(mut self) -> Vec:
        return self.sim.dat.n[P_pion_plus_Lpp + 1].copy()

    def get_pion_plus_gamma_gamma(mut self) -> Vec:
        return self.sim.dat.n[P_pion_plus_gg].copy()

    def get_pion_plus_gamma_gamma_hadrons(mut self) -> Vec:
        return self.sim.dat.n[P_pion_plus_Hgg].copy()

    def get_pion_plus_proton_proton_low_energy(mut self) -> Vec:
        return self.sim.dat.n[P_pion_plus_Lpp].copy()

    def get_pions_gamma_gamma(mut self) -> Vec:
        return summed(
            1.0,
            self.sim.dat.n[P_pion_plus_gg],
            self.sim.dat.n[P_pion_minus_gg],
        )

    def get_pions_gamma_gamma_hadrons(mut self) -> Vec:
        return summed(
            1.0,
            self.sim.dat.n[P_pion_plus_Hgg],
            self.sim.dat.n[P_pion_plus_Hgg + 1],
        )

    def get_pions_proton_proton_low_energy(mut self) -> Vec:
        return summed(
            1.0,
            self.sim.dat.n[P_pion_plus_Lpp],
            self.sim.dat.n[P_pion_plus_Lpp + 1],
        )

    def get_positronium_fraction(mut self) -> Float64:
        return self.sim.oGasAnn.f_ps

    def get_process_bottom(mut self) -> Bool:
        return self.sim.process_bottom

    def get_process_bremsstrahlung(mut self) -> Bool:
        return self.sim.process_bremsstrahlung

    def get_process_bremsstrahlung_cooling(mut self) -> Bool:
        return self.sim.process_bremsstrahlung_cooling

    def get_process_bremsstrahlung_emission(mut self) -> Bool:
        return self.sim.process_bremsstrahlung_emission

    def get_process_charm(mut self) -> Bool:
        return self.sim.process_charm

    def get_process_charm_compton(mut self) -> Bool:
        return self.sim.process_charm_compton

    def get_process_charm_compton_cooling(mut self) -> Bool:
        return self.sim.process_charm_compton_cooling

    def get_process_charm_compton_emission(mut self) -> Bool:
        return self.sim.process_charm_compton_emission

    def get_process_charm_decay(mut self) -> Bool:
        return self.sim.process_charm_decay

    def get_process_charm_pp_fractions(mut self) -> Bool:
        return self.sim.process_charm_pp_fractions

    def get_process_charm_syn(mut self) -> Bool:
        return self.sim.process_charm_syn

    def get_process_charm_syn_cooling(mut self) -> Bool:
        return self.sim.process_charm_syn_cooling

    def get_process_charm_syn_emission(mut self) -> Bool:
        return self.sim.process_charm_syn_emission

    def get_process_coulomb_losses(mut self) -> Bool:
        return self.sim.process_coulomb_losses

    def get_process_double_pair_production(mut self) -> Bool:
        return self.sim.process_double_pair_production

    def get_process_eta(mut self) -> Bool:
        return self.sim.process_eta

    def get_process_gamma_gamma_hadrons(mut self) -> Bool:
        return self.sim.process_gamma_gamma_hadrons

    def get_process_gas_annihilation(mut self) -> Bool:
        return self.sim.process_gas_annihilation

    def get_process_gas_annihilation_emission(mut self) -> Bool:
        return self.sim.process_gas_annihilation_emission

    def get_process_gas_compton(mut self) -> Bool:
        return self.sim.process_gas_compton

    def get_process_gas_compton_emission(mut self) -> Bool:
        return self.sim.process_gas_compton_emission

    def get_process_gas_pair_production(mut self) -> Bool:
        return self.sim.process_gas_pair_production

    def get_process_gas_pair_production_emission(mut self) -> Bool:
        return self.sim.process_gas_pair_production_emission

    def get_process_hyperons(mut self) -> Bool:
        return self.sim.process_hyperons

    def get_process_kaon_compton(mut self) -> Bool:
        return self.sim.process_kaon_compton

    def get_process_kaon_compton_cooling(mut self) -> Bool:
        return self.sim.process_kaon_compton_cooling

    def get_process_kaon_compton_emission(mut self) -> Bool:
        return self.sim.process_kaon_compton_emission

    def get_process_kaon_decay(mut self) -> Bool:
        return self.sim.process_kaon_decay

    def get_process_kaon_syn(mut self) -> Bool:
        return self.sim.process_kaon_syn

    def get_process_kaon_syn_cooling(mut self) -> Bool:
        return self.sim.process_kaon_syn_cooling

    def get_process_kaon_syn_emission(mut self) -> Bool:
        return self.sim.process_kaon_syn_emission

    def get_process_kaons(mut self) -> Bool:
        return self.sim.process_kaons

    def get_process_magnetic_pair_production(mut self) -> Bool:
        return self.sim.process_magnetic_pair_production

    def get_process_muon_pair_production(mut self) -> Bool:
        return self.sim.process_muon_pair_production

    def get_process_neutral_pion_pair_production(mut self) -> Bool:
        return self.sim.process_neutral_pion_pair_production

    def get_process_neutron_decay(mut self) -> Bool:
        return self.sim.process_neutron_decay

    def get_process_pair_annihilation(mut self) -> Bool:
        return self.sim.process_pair_annihilation

    def get_process_pair_annihilation_cooling(mut self) -> Bool:
        return self.sim.process_pair_annihilation_cooling

    def get_process_pair_annihilation_emission(mut self) -> Bool:
        return self.sim.process_pair_annihilation_emission

    def get_process_pion_dalitz_decay(mut self) -> Bool:
        return self.sim.process_pion_dalitz_decay

    def get_process_pion_pair_production(mut self) -> Bool:
        return self.sim.process_pion_pair_production

    def get_process_pp_low_energy(mut self) -> Bool:
        return self.sim.process_pp_low_energy

    def get_process_pp_neutrons(mut self) -> Bool:
        return self.sim.process_pp_neutrons

    def get_process_slow_electron_compton(mut self) -> Bool:
        return self.sim.process_slow_electron_compton

    def get_process_triplet_pair_production(mut self) -> Bool:
        return self.sim.process_triplet_pair_production

    def get_process_triplet_pair_production_cooling(mut self) -> Bool:
        return self.sim.process_triplet_pair_production_cooling

    def get_process_triplet_pair_production_emission(mut self) -> Bool:
        return self.sim.process_triplet_pair_production_emission

    def get_t_charm_compton(mut self) raises -> Vec:
        return timescales(
            self.sim.S[self._charm_cooling_solver()].Aic, 1.0, -1.0
        )

    def get_t_charm_escape(mut self) -> Vec:
        return timescales(self.sim.oEscape.afescPipm, 1.0, 1.0)

    def get_t_charm_extra_cooling(mut self) -> Vec:
        return timescales(self.sim.oExtraCool.AExtraCoolC, 1.0, -1.0)

    def get_t_charm_neutral_escape(mut self) -> Vec:
        return timescales(self.sim.oEscape.afescNTR, 1.0, 1.0)

    def get_t_charm_syn(mut self) raises -> Vec:
        return timescales(
            self.sim.S[self._charm_cooling_solver()].Asy, 1.0, -1.0
        )

    def get_t_D_plus_decay(mut self) -> Vec:
        return self._decay_timescales(
            charm_solver(CDP), self.sim.charm_decay_sink()
        )

    def get_t_D_zero_decay(mut self) -> Vec:
        return self._decay_timescales(
            charm_solver(CD0), self.sim.charm_decay_sink()
        )

    def get_t_Ds_decay(mut self) -> Vec:
        return self._decay_timescales(
            charm_solver(CDSP), self.sim.charm_decay_sink()
        )

    def get_t_electron_annihilation(mut self) -> Vec:
        var f = self._last_step_factor(self.sim.pair_solver())
        return timescales(self.sim.oPairAnn.Gamma_ele, T_SSC, f)

    def get_t_kaon_0L_decay(mut self) -> Vec:
        return self._decay_timescales(
            kaon_solver(KL), self.sim.kaon_decay_sink()
        )

    def get_t_kaon_0S_decay(mut self) -> Vec:
        return self._decay_timescales(
            kaon_solver(KS), self.sim.kaon_decay_sink()
        )

    def get_t_kaon_compton(mut self) raises -> Vec:
        return timescales(
            self.sim.S[self._kaon_cooling_solver()].Aic, 1.0, -1.0
        )

    def get_t_kaon_decay(mut self) -> Vec:
        return self._decay_timescales(
            kaon_solver(KP), self.sim.kaon_decay_sink()
        )

    def get_t_kaon_escape(mut self) -> Vec:
        return timescales(self.sim.oEscape.afescPipm, 1.0, 1.0)

    def get_t_kaon_extra_cooling(mut self) -> Vec:
        return timescales(self.sim.oExtraCool.AExtraCoolK, 1.0, -1.0)

    def get_t_kaon_neutral_escape(mut self) -> Vec:
        return timescales(self.sim.oEscape.afescNTR, 1.0, 1.0)

    def get_t_kaon_syn(mut self) raises -> Vec:
        return timescales(
            self.sim.S[self._kaon_cooling_solver()].Asy, 1.0, -1.0
        )

    def get_t_Lambda_c_decay(mut self) -> Vec:
        return self._decay_timescales(
            charm_solver(CLC), self.sim.charm_decay_sink()
        )

    def get_t_neutron_decay(mut self) -> Vec:
        return self._decay_timescales(SA_neutron, self.sim.neutron_decay_sink())

    def get_t_neutron_proton_proton(mut self) -> Vec:
        return self._hadron_timescales(
            self.sim.oProtonProton.APP_PRO,
            -1.0 if self.sim.pp_neutrons_made() else 0.0,
            self.sim.proton_loss_gen,
        )

    def get_t_pair_bremsstrahlung(mut self) -> Vec:
        var f = self._last_step_factor(self.sim.pair_solver())
        return timescales(self.sim.oGas.abrems, T_SSC, f)

    def get_t_pair_coulomb(mut self) -> Vec:
        var f = self._last_step_factor(self.sim.pair_solver())
        return timescales(self.sim.oGas.acoul_lep, T_SSC, f)

    def get_t_pair_triplet(mut self) -> Vec:
        var f = self._last_step_factor(self.sim.pair_solver())
        return timescales(self.sim.oTPP.eloss, T_SSC, f)

    def get_t_photon_double_pair(mut self) -> Vec:
        var f = self._last_step_factor(SA_g)
        return timescales(self.sim.oDoublePairs.alpha, T_SSC, f)

    def get_t_photon_gamma_gamma_hadrons(mut self) -> Vec:
        var f = 1.0 if self.sim.gg_loss_gen == self.sim.gen else 0.0
        return timescales(self.sim.oGG.hadrons.alpha, T_SSC, f)

    def get_t_photon_gas_compton(mut self) -> Vec:
        var f = self._last_step_factor(SA_g)
        return timescales(self.sim.oGas.ascat, T_SSC, f)

    def get_t_photon_gas_pair_production(mut self) -> Vec:
        var f = self._last_step_factor(SA_g)
        return timescales(self.sim.oGas.apair, T_SSC, f)

    def get_t_photon_magnetic_pair(mut self) -> Vec:
        var f = self._last_step_factor(SA_g)
        return timescales(self.sim.oMagneticPairs.alpha, T_SSC, f)

    def get_t_photon_muon_pair(mut self) -> Vec:
        var f = 1.0 if self.sim.gg_loss_gen == self.sim.gen else 0.0
        return timescales(self.sim.oGG.muons.alpha, T_SSC, f)

    def get_t_photon_neutral_pion_pair(mut self) -> Vec:
        var f = 1.0 if self.sim.gg_loss_gen == self.sim.gen else 0.0
        return timescales(self.sim.oGG.neutral_pions.alpha, T_SSC, f)

    def get_t_photon_pion_pair(mut self) -> Vec:
        var f = 1.0 if self.sim.gg_loss_gen == self.sim.gen else 0.0
        return timescales(self.sim.oGG.pions.alpha, T_SSC, f)

    def get_t_photon_triplet(mut self) -> Vec:
        var f = self._last_step_factor(SA_g)
        return timescales(self.sim.oTPP.alpha_g, T_SSC, f)

    def get_t_positron_annihilation(mut self) -> Vec:
        var f = self._last_step_factor(self.sim.pair_solver())
        return timescales(self.sim.oPairAnn.Gamma_pos, T_SSC, f)

    def get_t_proton_coulomb(mut self) -> Vec:
        return self._hadron_timescales(
            self.sim.oGas.acoul_pro, 1.0, self.sim.proton_loss_gen
        )

    def get_t_proton_pp_neutrons(mut self) -> Vec:
        return self._hadron_timescales(
            self.sim.oProtonProton.neutrons.rate, 1.0, self.sim.proton_loss_gen
        )

    def get_target_electron_density(mut self) -> Float64:
        return self.sim.rp.target_electron_density

    def get_target_gas_temperature(mut self) -> Float64:
        return self.sim.rp.target_gas_temperature

    def get_tau_anti_neutrinos(mut self, oscillated: Bool = False) -> Vec:
        return self._nu_flavor(NU_TOTAL, 2, True, oscillated)

    def get_tau_anti_neutrinos_bottom_decay_proton_proton(
        mut self, oscillated: Bool = False
    ) -> Vec:
        return self._nu_flavor(NU_BOTTOM_PP, 2, True, oscillated)

    def get_tau_anti_neutrinos_charm_decay_photopion(
        mut self, oscillated: Bool = False
    ) -> Vec:
        return self._nu_flavor(NU_CHARM_PG, 2, True, oscillated)

    def get_tau_anti_neutrinos_charm_decay_proton_proton(
        mut self, oscillated: Bool = False
    ) -> Vec:
        return self._nu_flavor(NU_CHARM_PP, 2, True, oscillated)

    def get_tau_anti_neutrinos_eta_decay_photopion(
        mut self, oscillated: Bool = False
    ) -> Vec:
        return self._nu_flavor(NU_ETA_PG, 2, True, oscillated)

    def get_tau_anti_neutrinos_eta_decay_proton_proton(
        mut self, oscillated: Bool = False
    ) -> Vec:
        return self._nu_flavor(NU_ETA_PP, 2, True, oscillated)

    def get_tau_anti_neutrinos_gamma_gamma(
        mut self, oscillated: Bool = False
    ) -> Vec:
        return self._nu_flavor(NU_GG, 2, True, oscillated)

    def get_tau_anti_neutrinos_gamma_gamma_hadrons(
        mut self, oscillated: Bool = False
    ) -> Vec:
        return self._nu_flavor(NU_HADRONS_GG, 2, True, oscillated)

    def get_tau_anti_neutrinos_hyperon_decay_proton_proton(
        mut self, oscillated: Bool = False
    ) -> Vec:
        return self._nu_flavor(NU_HYPERON_PP, 2, True, oscillated)

    def get_tau_anti_neutrinos_kaon_decay_photopion(
        mut self, oscillated: Bool = False
    ) -> Vec:
        return self._nu_flavor(NU_KAON_PG, 2, True, oscillated)

    def get_tau_anti_neutrinos_kaon_decay_proton_proton(
        mut self, oscillated: Bool = False
    ) -> Vec:
        return self._nu_flavor(NU_KAON_PP, 2, True, oscillated)

    def get_tau_anti_neutrinos_muon_decay_gamma_gamma(
        mut self, oscillated: Bool = False
    ) -> Vec:
        return self._nu_flavor(NU_MUON_GG, 2, True, oscillated)

    def get_tau_anti_neutrinos_muon_decay_photopion(
        mut self, oscillated: Bool = False
    ) -> Vec:
        return self._nu_flavor(NU_MUON_PG, 2, True, oscillated)

    def get_tau_anti_neutrinos_muon_decay_proton_proton(
        mut self, oscillated: Bool = False
    ) -> Vec:
        return self._nu_flavor(NU_MUON_PP, 2, True, oscillated)

    def get_tau_anti_neutrinos_neutron_decay(
        mut self, oscillated: Bool = False
    ) -> Vec:
        return self._nu_flavor(NU_NEUTRON, 2, True, oscillated)

    def get_tau_anti_neutrinos_photopion(
        mut self, oscillated: Bool = False
    ) -> Vec:
        return self._nu_flavor(NU_PG, 2, True, oscillated)

    def get_tau_anti_neutrinos_pion_decay_gamma_gamma(
        mut self, oscillated: Bool = False
    ) -> Vec:
        return self._nu_flavor(NU_PION_GG, 2, True, oscillated)

    def get_tau_anti_neutrinos_pion_decay_photopion(
        mut self, oscillated: Bool = False
    ) -> Vec:
        return self._nu_flavor(NU_PION_PG, 2, True, oscillated)

    def get_tau_anti_neutrinos_pion_decay_proton_proton(
        mut self, oscillated: Bool = False
    ) -> Vec:
        return self._nu_flavor(NU_PION_PP, 2, True, oscillated)

    def get_tau_anti_neutrinos_proton_proton(
        mut self, oscillated: Bool = False
    ) -> Vec:
        return self._nu_flavor(NU_PP, 2, True, oscillated)

    def get_tau_anti_neutrinos_proton_proton_low_energy(
        mut self, oscillated: Bool = False
    ) -> Vec:
        return self._nu_flavor(NU_LOW_PP, 2, True, oscillated)

    def get_tau_neutrinos(mut self, oscillated: Bool = False) -> Vec:
        return self._nu_flavor(NU_TOTAL, 2, False, oscillated)

    def get_tau_neutrinos_bottom_decay_proton_proton(
        mut self, oscillated: Bool = False
    ) -> Vec:
        return self._nu_flavor(NU_BOTTOM_PP, 2, False, oscillated)

    def get_tau_neutrinos_charm_decay_photopion(
        mut self, oscillated: Bool = False
    ) -> Vec:
        return self._nu_flavor(NU_CHARM_PG, 2, False, oscillated)

    def get_tau_neutrinos_charm_decay_proton_proton(
        mut self, oscillated: Bool = False
    ) -> Vec:
        return self._nu_flavor(NU_CHARM_PP, 2, False, oscillated)

    def get_tau_neutrinos_eta_decay_photopion(
        mut self, oscillated: Bool = False
    ) -> Vec:
        return self._nu_flavor(NU_ETA_PG, 2, False, oscillated)

    def get_tau_neutrinos_eta_decay_proton_proton(
        mut self, oscillated: Bool = False
    ) -> Vec:
        return self._nu_flavor(NU_ETA_PP, 2, False, oscillated)

    def get_tau_neutrinos_gamma_gamma(
        mut self, oscillated: Bool = False
    ) -> Vec:
        return self._nu_flavor(NU_GG, 2, False, oscillated)

    def get_tau_neutrinos_gamma_gamma_hadrons(
        mut self, oscillated: Bool = False
    ) -> Vec:
        return self._nu_flavor(NU_HADRONS_GG, 2, False, oscillated)

    def get_tau_neutrinos_hyperon_decay_proton_proton(
        mut self, oscillated: Bool = False
    ) -> Vec:
        return self._nu_flavor(NU_HYPERON_PP, 2, False, oscillated)

    def get_tau_neutrinos_kaon_decay_photopion(
        mut self, oscillated: Bool = False
    ) -> Vec:
        return self._nu_flavor(NU_KAON_PG, 2, False, oscillated)

    def get_tau_neutrinos_kaon_decay_proton_proton(
        mut self, oscillated: Bool = False
    ) -> Vec:
        return self._nu_flavor(NU_KAON_PP, 2, False, oscillated)

    def get_tau_neutrinos_muon_decay_gamma_gamma(
        mut self, oscillated: Bool = False
    ) -> Vec:
        return self._nu_flavor(NU_MUON_GG, 2, False, oscillated)

    def get_tau_neutrinos_muon_decay_photopion(
        mut self, oscillated: Bool = False
    ) -> Vec:
        return self._nu_flavor(NU_MUON_PG, 2, False, oscillated)

    def get_tau_neutrinos_muon_decay_proton_proton(
        mut self, oscillated: Bool = False
    ) -> Vec:
        return self._nu_flavor(NU_MUON_PP, 2, False, oscillated)

    def get_tau_neutrinos_photopion(mut self, oscillated: Bool = False) -> Vec:
        return self._nu_flavor(NU_PG, 2, False, oscillated)

    def get_tau_neutrinos_pion_decay_gamma_gamma(
        mut self, oscillated: Bool = False
    ) -> Vec:
        return self._nu_flavor(NU_PION_GG, 2, False, oscillated)

    def get_tau_neutrinos_pion_decay_photopion(
        mut self, oscillated: Bool = False
    ) -> Vec:
        return self._nu_flavor(NU_PION_PG, 2, False, oscillated)

    def get_tau_neutrinos_pion_decay_proton_proton(
        mut self, oscillated: Bool = False
    ) -> Vec:
        return self._nu_flavor(NU_PION_PP, 2, False, oscillated)

    def get_tau_neutrinos_proton_proton(
        mut self, oscillated: Bool = False
    ) -> Vec:
        return self._nu_flavor(NU_PP, 2, False, oscillated)

    def get_tau_neutrinos_proton_proton_low_energy(
        mut self, oscillated: Bool = False
    ) -> Vec:
        return self._nu_flavor(NU_LOW_PP, 2, False, oscillated)

    def set_current_densities_anti_D_zero(mut self, InputArray: Vec) raises:
        self._set_charm(CD0B, InputArray)

    def set_current_densities_anti_Lambda_c_minus(
        mut self, InputArray: Vec
    ) raises:
        self._set_charm(CLCB, InputArray)

    def set_current_densities_D_minus(mut self, InputArray: Vec) raises:
        self._set_charm(CDM, InputArray)

    def set_current_densities_D_plus(mut self, InputArray: Vec) raises:
        self._set_charm(CDP, InputArray)

    def set_current_densities_D_zero(mut self, InputArray: Vec) raises:
        self._set_charm(CD0, InputArray)

    def set_current_densities_Ds_minus(mut self, InputArray: Vec) raises:
        self._set_charm(CDSM, InputArray)

    def set_current_densities_Ds_plus(mut self, InputArray: Vec) raises:
        self._set_charm(CDSP, InputArray)

    def set_current_densities_kaon_0L(mut self, InputArray: Vec) raises:
        self._set_kaons(KL, InputArray)

    def set_current_densities_kaon_0S(mut self, InputArray: Vec) raises:
        self._set_kaons(KS, InputArray)

    def set_current_densities_kaon_minus(mut self, InputArray: Vec) raises:
        self._set_kaons(KM, InputArray)

    def set_current_densities_kaon_plus(mut self, InputArray: Vec) raises:
        self._set_kaons(KP, InputArray)

    def set_current_densities_Lambda_c_plus(mut self, InputArray: Vec) raises:
        self._set_charm(CLC, InputArray)

    def set_current_densities_tau_anti_neutrinos(
        mut self, InputArray: Vec
    ) raises:
        self._set_tau_neutrinos(1, InputArray)

    def set_current_densities_tau_neutrinos(mut self, InputArray: Vec) raises:
        self._set_tau_neutrinos(0, InputArray)

    def set_injection_rate_anti_B_zero(mut self, InputArray: Vec) raises:
        self._inject_at_once(in_bottom(BB0) + 1, InputArray)

    def set_injection_rate_anti_Bs_zero(mut self, InputArray: Vec) raises:
        self._inject_at_once(in_bottom(BBS) + 1, InputArray)

    def set_injection_rate_anti_D_zero(mut self, InputArray: Vec) raises:
        self._inject_charm(CD0B, InputArray)

    def set_injection_rate_anti_Lambda(mut self, InputArray: Vec) raises:
        self._inject_at_once(in_hyperon(X_LAM) + 1, InputArray)

    def set_injection_rate_anti_Lambda_b_zero(mut self, InputArray: Vec) raises:
        self._inject_at_once(in_bottom(BLB), InputArray)

    def set_injection_rate_anti_Lambda_c_minus(
        mut self, InputArray: Vec
    ) raises:
        self._inject_charm(CLCB, InputArray)

    def set_injection_rate_anti_Sigma_minus(mut self, InputArray: Vec) raises:
        self._inject_at_once(in_hyperon(X_SIGP) + 1, InputArray)

    def set_injection_rate_anti_Sigma_plus(mut self, InputArray: Vec) raises:
        self._inject_at_once(in_hyperon(X_SIGM) + 1, InputArray)

    def set_injection_rate_anti_Sigma_zero(mut self, InputArray: Vec) raises:
        self._inject_at_once(in_hyperon(X_SIG0) + 1, InputArray)

    def set_injection_rate_anti_Xi_plus(mut self, InputArray: Vec) raises:
        self._inject_at_once(in_hyperon(X_XIM) + 1, InputArray)

    def set_injection_rate_anti_Xi_zero(mut self, InputArray: Vec) raises:
        self._inject_at_once(in_hyperon(X_XI0) + 1, InputArray)

    def set_injection_rate_B_minus(mut self, InputArray: Vec) raises:
        self._inject_at_once(in_bottom(BBP) + 1, InputArray)

    def set_injection_rate_B_plus(mut self, InputArray: Vec) raises:
        self._inject_at_once(in_bottom(BBP), InputArray)

    def set_injection_rate_B_zero(mut self, InputArray: Vec) raises:
        self._inject_at_once(in_bottom(BB0), InputArray)

    def set_injection_rate_Bs_zero(mut self, InputArray: Vec) raises:
        self._inject_at_once(in_bottom(BBS), InputArray)

    def set_injection_rate_D_minus(mut self, InputArray: Vec) raises:
        self._inject_charm(CDM, InputArray)

    def set_injection_rate_D_plus(mut self, InputArray: Vec) raises:
        self._inject_charm(CDP, InputArray)

    def set_injection_rate_D_zero(mut self, InputArray: Vec) raises:
        self._inject_charm(CD0, InputArray)

    def set_injection_rate_Ds_minus(mut self, InputArray: Vec) raises:
        self._inject_charm(CDSM, InputArray)

    def set_injection_rate_Ds_plus(mut self, InputArray: Vec) raises:
        self._inject_charm(CDSP, InputArray)

    def set_injection_rate_eta(mut self, InputArray: Vec) raises:
        self._inject_at_once(IN_ETA, InputArray)

    def set_injection_rate_kaon_0L(mut self, InputArray: Vec) raises:
        self._inject_kaons(KL, InputArray)

    def set_injection_rate_kaon_0S(mut self, InputArray: Vec) raises:
        self._inject_kaons(KS, InputArray)

    def set_injection_rate_kaon_minus(mut self, InputArray: Vec) raises:
        self._inject_kaons(KM, InputArray)

    def set_injection_rate_kaon_plus(mut self, InputArray: Vec) raises:
        self._inject_kaons(KP, InputArray)

    def set_injection_rate_Lambda(mut self, InputArray: Vec) raises:
        self._inject_at_once(in_hyperon(X_LAM), InputArray)

    def set_injection_rate_Lambda_b_zero(mut self, InputArray: Vec) raises:
        self._inject_at_once(in_bottom(BLB) + 1, InputArray)

    def set_injection_rate_Lambda_c_plus(mut self, InputArray: Vec) raises:
        self._inject_charm(CLC, InputArray)

    def set_injection_rate_Sigma_minus(mut self, InputArray: Vec) raises:
        self._inject_at_once(in_hyperon(X_SIGM), InputArray)

    def set_injection_rate_Sigma_plus(mut self, InputArray: Vec) raises:
        self._inject_at_once(in_hyperon(X_SIGP), InputArray)

    def set_injection_rate_Sigma_zero(mut self, InputArray: Vec) raises:
        self._inject_at_once(in_hyperon(X_SIG0), InputArray)

    def set_injection_rate_tau_anti_neutrinos(mut self, InputArray: Vec) raises:
        self._inject_tau_neutrinos(1, InputArray)

    def set_injection_rate_tau_neutrinos(mut self, InputArray: Vec) raises:
        self._inject_tau_neutrinos(0, InputArray)

    def set_injection_rate_Xi_minus(mut self, InputArray: Vec) raises:
        self._inject_at_once(in_hyperon(X_XIM), InputArray)

    def set_injection_rate_Xi_zero(mut self, InputArray: Vec) raises:
        self._inject_at_once(in_hyperon(X_XI0), InputArray)

    def set_neutrino_mass_ordering_inverted(mut self, new_value: Bool):
        self.inverted_mass_ordering = new_value

    def set_process_bottom(mut self, new_value: Bool):
        self.sim.process_bottom = new_value

    def set_process_bremsstrahlung(mut self, new_value: Bool):
        self.sim.process_bremsstrahlung = new_value

    def set_process_bremsstrahlung_cooling(mut self, new_value: Bool):
        self.sim.process_bremsstrahlung_cooling = new_value

    def set_process_bremsstrahlung_emission(mut self, new_value: Bool):
        self.sim.process_bremsstrahlung_emission = new_value

    def set_process_charm(mut self, new_value: Bool):
        self.sim.process_charm = new_value

    def set_process_charm_compton(mut self, new_value: Bool):
        self.sim.process_charm_compton = new_value

    def set_process_charm_compton_cooling(mut self, new_value: Bool):
        self.sim.process_charm_compton_cooling = new_value

    def set_process_charm_compton_emission(mut self, new_value: Bool):
        self.sim.process_charm_compton_emission = new_value

    def set_process_charm_decay(mut self, new_value: Bool):
        self.sim.process_charm_decay = new_value

    def set_process_charm_pp_fractions(mut self, new_value: Bool):
        self.sim.process_charm_pp_fractions = new_value

    def set_process_charm_syn(mut self, new_value: Bool):
        self.sim.process_charm_syn = new_value

    def set_process_charm_syn_cooling(mut self, new_value: Bool):
        self.sim.process_charm_syn_cooling = new_value

    def set_process_charm_syn_emission(mut self, new_value: Bool):
        self.sim.process_charm_syn_emission = new_value

    def set_process_coulomb_losses(mut self, new_value: Bool):
        self.sim.process_coulomb_losses = new_value

    def set_process_double_pair_production(mut self, new_value: Bool):
        self.sim.process_double_pair_production = new_value

    def set_process_eta(mut self, new_value: Bool):
        self.sim.process_eta = new_value

    def set_process_gamma_gamma_hadrons(mut self, new_value: Bool):
        self.sim.process_gamma_gamma_hadrons = new_value

    def set_process_gas_annihilation(mut self, new_value: Bool):
        self.sim.process_gas_annihilation = new_value

    def set_process_gas_annihilation_emission(mut self, new_value: Bool):
        self.sim.process_gas_annihilation_emission = new_value

    def set_process_gas_compton(mut self, new_value: Bool):
        self.sim.process_gas_compton = new_value

    def set_process_gas_compton_emission(mut self, new_value: Bool):
        self.sim.process_gas_compton_emission = new_value

    def set_process_gas_pair_production(mut self, new_value: Bool):
        self.sim.process_gas_pair_production = new_value

    def set_process_gas_pair_production_emission(mut self, new_value: Bool):
        self.sim.process_gas_pair_production_emission = new_value

    def set_process_hyperons(mut self, new_value: Bool):
        self.sim.process_hyperons = new_value

    def set_process_kaon_compton(mut self, new_value: Bool):
        self.sim.process_kaon_compton = new_value

    def set_process_kaon_compton_cooling(mut self, new_value: Bool):
        self.sim.process_kaon_compton_cooling = new_value

    def set_process_kaon_compton_emission(mut self, new_value: Bool):
        self.sim.process_kaon_compton_emission = new_value

    def set_process_kaon_decay(mut self, new_value: Bool):
        self.sim.process_kaon_decay = new_value

    def set_process_kaon_syn(mut self, new_value: Bool):
        self.sim.process_kaon_syn = new_value

    def set_process_kaon_syn_cooling(mut self, new_value: Bool):
        self.sim.process_kaon_syn_cooling = new_value

    def set_process_kaon_syn_emission(mut self, new_value: Bool):
        self.sim.process_kaon_syn_emission = new_value

    def set_process_kaons(mut self, new_value: Bool):
        self.sim.process_kaons = new_value

    def set_process_magnetic_pair_production(mut self, new_value: Bool):
        self.sim.process_magnetic_pair_production = new_value

    def set_process_muon_pair_production(mut self, new_value: Bool):
        self.sim.process_muon_pair_production = new_value

    def set_process_neutral_pion_pair_production(mut self, new_value: Bool):
        self.sim.process_neutral_pion_pair_production = new_value

    def set_process_neutron_decay(mut self, new_value: Bool):
        self.sim.process_neutron_decay = new_value

    def set_process_pair_annihilation(mut self, new_value: Bool):
        self.sim.process_pair_annihilation = new_value

    def set_process_pair_annihilation_cooling(mut self, new_value: Bool):
        self.sim.process_pair_annihilation_cooling = new_value

    def set_process_pair_annihilation_emission(mut self, new_value: Bool):
        self.sim.process_pair_annihilation_emission = new_value

    def set_process_pion_dalitz_decay(mut self, new_value: Bool):
        self.sim.process_pion_dalitz_decay = new_value

    def set_process_pion_pair_production(mut self, new_value: Bool):
        self.sim.process_pion_pair_production = new_value

    def set_process_pp_low_energy(mut self, new_value: Bool):
        self.sim.process_pp_low_energy = new_value

    def set_process_pp_neutrons(mut self, new_value: Bool):
        self.sim.process_pp_neutrons = new_value

    def set_process_slow_electron_compton(mut self, new_value: Bool):
        self.sim.process_slow_electron_compton = new_value

    def set_process_triplet_pair_production(mut self, new_value: Bool):
        self.sim.process_triplet_pair_production = new_value

    def set_process_triplet_pair_production_cooling(mut self, new_value: Bool):
        self.sim.process_triplet_pair_production_cooling = new_value

    def set_process_triplet_pair_production_emission(mut self, new_value: Bool):
        self.sim.process_triplet_pair_production_emission = new_value

    def set_t_charm_extra_cooling(mut self, InputArray: Vec) raises:
        set_rates_from_timescales(
            self.sim.oExtraCool.AExtraCoolC, InputArray, -1.0
        )

    def set_t_kaon_extra_cooling(mut self, InputArray: Vec) raises:
        set_rates_from_timescales(
            self.sim.oExtraCool.AExtraCoolK, InputArray, -1.0
        )

    def set_target_electron_density(mut self, rho: Float64) raises:
        check_finite("set_target_electron_density", rho)
        # A negative density lowers n_p + n_e, the density of the
        # bremsstrahlung, and switches the Coulomb losses off without a message.
        if rho < 0.0:
            raise Error(
                String(
                    "set_target_electron_density(): expected a density >= 0,",
                    " got ",
                    format_number(rho, exact=True),
                )
            )
        self.sim.rp.target_electron_density = rho

    def set_target_gas_temperature(mut self, T: Float64) raises:
        check_finite("set_target_gas_temperature", T)
        # No gas in an astrophysical source is colder than 1 K. The fit of the
        # positronium rate holds from 1.5 K, and its formula overflows near
        # 1e-200 K. Without the check, such a value makes the
        # positronium fraction NaN. The next step then raises, and the NaN
        # stays in the cold e+- until clear_particle_densities().
        if not (T >= 1.0):
            raise Error(
                String(
                    "set_target_gas_temperature(): expected a temperature >=",
                    " 1 K, got ",
                    format_number(T, exact=True),
                )
            )
        self.sim.rp.target_gas_temperature = T
        self.sim.oGasAnn.set_temperature(T)
