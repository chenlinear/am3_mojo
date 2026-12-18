"""The settings of the solver of a component, and the cooling rates of its
species. step.mojo takes the step of the densities.

Differences from the C++ code that do not change results:
  * The solvers of a species share its cooling rates (cool_from).
  * physics/electron_gamma/ic_cooling.mojo takes the IC cooling rates from
    running sums over the photons, where AM3 multiplies the photons by a dense
    kernel.
"""

from am3_mojo.physics.electron_gamma.ic_cooling import ICCooling
from am3_mojo.physics.magnetic_field.syn_cooling import QuantumLoss
from am3_mojo.utils.buffers import Vec, fill_zero, pd, zeros
from am3_mojo.utils.constants import (
    B_CRIT,
    C_LIGHT,
    GEV_PER_ERG,
    MASS_E,
    PI,
    SIGMA_T,
)
from am3_mojo.utils.libm import c_exp


struct SolverAlgorithm(Copyable, Movable):
    var particle_name: String
    var N_BINS: Int
    var PHOT_GRID_ORIGIN: Int
    var DELTA_X: Float64
    var X_UNIT_GEV: Float64
    var L_UNIT_CM: Float64
    var T_UNIT_S: Float64
    var MASS_R: Float64
    var delta_t: Float64
    var process_sy: Bool
    var process_quantum_syn_cooling: Bool
    var process_ic: Bool
    var process_decay: Bool
    var threshold_cool_dom: Float64
    var threshold_esc_dom: Float64
    var threshold_matrix: Float64
    var simpleqintegration: Bool
    var verbose: Bool

    var alpha_decay: Vec
    var gam: Vec
    var Asy: Vec
    var Aic: Vec
    # In the bins slow_lo <= i < slow_hi, the rates slow_ic of the slow e+-
    # (SlowCompton) replace those of the Jones kernel, which holds only for
    # gamma >> 1.
    var slow_lo: Int
    var slow_hi: Int
    var slow_ic: Vec
    # In the same bins, the slow e+- also leave their bin by the moves of two
    # bins or more and by the net move up. The step takes these moves as a sink
    # (slow_move), and their gains enter the sources. The test of regime 1
    # leaves them out (StepPlan.set_rates).
    var slow_move: Vec
    var cooling_on: Bool
    # If rates_zero is true, Asy and Aic hold only zeros, so a step without
    # cooling does not zero them again. Most solvers never cool: those of the
    # neutrinos and photons.
    var rates_zero: Bool
    var cool_from: Int
    var rates_gen: Int
    # The maximum-energy estimates use the synchrotron rates of the field now
    # (syn_rates), so the solver keeps the field of Asy [G].
    var rates_b: Float64
    # With the synchrotron and quantum-synchrotron switches of Asy, syn_rates
    # computes the rates of another field. So the estimates lag a cooling switch
    # by one step whatever the field. The switches synced since (by a kaon or
    # charm cooling getter) change no estimate.
    var rates_sy: Bool
    var rates_qsc: Bool
    var ic: ICCooling
    var N_PHOT: Int
    var quantum_loss: QuantumLoss
    var qsc_factor: Vec
    var qsc_b: Float64

    def __init__(
        out self,
        p_name: String,
        NB: Int,
        PGO: Int,
        DX: Float64,
        XUG: Float64,
        LUC: Float64,
        TUS: Float64,
        HLS: Float64,
        MR: Float64,
        verbose: Bool,
    ):
        """The constructor does not take the time step, the cooling and decay
        switches, the regime thresholds and the source integral. These functions
        set them before every use: updateDeltaT, the _sync_* functions of
        SimulationManager.evolve_step and AM3._current_cooling. AM3 takes all
        but the time step here, and nowhere else."""
        self.particle_name = p_name
        self.N_BINS = NB
        self.PHOT_GRID_ORIGIN = PGO
        self.DELTA_X = DX
        self.X_UNIT_GEV = XUG
        self.L_UNIT_CM = LUC
        self.T_UNIT_S = TUS
        self.MASS_R = MR
        self.delta_t = 0.0
        self.process_sy = False
        self.process_quantum_syn_cooling = False
        self.process_ic = False
        self.process_decay = False
        # These are the defaults of AM3, for a solver that runs alone
        # (tests/harness/).
        self.threshold_cool_dom = 1e-2
        self.threshold_esc_dom = 1e-2
        self.threshold_matrix = 10.0
        self.simpleqintegration = False
        self.verbose = verbose
        self.alpha_decay = zeros(NB)
        self.gam = zeros(NB)
        self.Asy = zeros(NB)
        self.Aic = zeros(NB)
        self.slow_lo = 0
        self.slow_hi = 0
        self.slow_ic = Vec()
        self.slow_move = Vec()
        self.rates_zero = True
        self.cooling_on = False
        self.cool_from = -1
        self.rates_gen = -1
        self.rates_b = -1.0
        self.rates_sy = False
        self.rates_qsc = False
        self.N_PHOT = NB - PGO
        self.ic = ICCooling()
        self.quantum_loss = QuantumLoss()
        self.qsc_factor = Vec()
        self.qsc_b = -1.0  # No field is negative.
        var mass = MR * MASS_E
        for i in range(NB):
            var gamma = c_exp(DX * Float64(i)) * XUG / mass
            self.gam[i] = gamma
            self.alpha_decay[i] = TUS / HLS / gamma

    def updateDeltaT(mut self, dt_sec: Float64):
        self.delta_t = dt_sec / self.T_UNIT_S

    def same_ic_kernel(self, other: SolverAlgorithm) -> Bool:
        return (
            self.N_BINS == other.N_BINS
            and self.PHOT_GRID_ORIGIN == other.PHOT_GRID_ORIGIN
            and self.N_PHOT == other.N_PHOT
            and self.DELTA_X == other.DELTA_X
            and self.X_UNIT_GEV == other.X_UNIT_GEV
            and self.L_UNIT_CM == other.L_UNIT_CM
            and self.T_UNIT_S == other.T_UNIT_S
            and self.MASS_R == other.MASS_R
        )

    def same_cooling(self, other: SolverAlgorithm) -> Bool:
        return (
            self.same_ic_kernel(other)
            and self.slow_lo == other.slow_lo
            and self.slow_hi == other.slow_hi
            and self.process_sy == other.process_sy
            and self.process_ic == other.process_ic
            and self.process_quantum_syn_cooling
            == other.process_quantum_syn_cooling
        )

    # --------------------------------------------------------------------------
    # cooling rates (synchrotron + inverse Compton)
    # --------------------------------------------------------------------------
    def start_cooling(mut self, b_gauss: Float64, n_phot: Vec) -> Bool:
        """compute_syn_ic needs `cooling_on`, the quantum suppression and the IC
        cooling kernel (SimulationManager.ensure_ic_kernel) before it computes
        Asy and Aic (run_cooling). The rates depend only on the field, the
        target photons and the species, so solvers of one species share them
        (`follow_cooling`)."""
        self.cool_from = -1
        self.rates_b = b_gauss
        self.rates_sy = self.process_sy
        self.rates_qsc = self.process_quantum_syn_cooling
        var photons = False
        if self.process_ic:
            var npp = pd(n_phot)
            var total = 0.0
            for i in range(len(n_phot)):
                total += npp[unsafe_offset=i]
                if total > 1e-100:
                    photons = True
                    break
        self.cooling_on = (self.process_sy and b_gauss > 1.0e-12) or photons
        if self.cooling_on and self.process_quantum_syn_cooling:
            self._quantum_factor(b_gauss)
        if not self.cooling_on:
            # Without cooling in this step, the rates are zero, because the
            # timescale getters and the maximum-energy estimates read them. AM3
            # kept the rates of the last step with cooling (an AM3 bug).
            if not self.rates_zero:
                fill_zero(self.Asy)
                fill_zero(self.Aic)
                self.rates_zero = True
        else:
            self.rates_zero = False
        return self.cooling_on

    def _quantum_factor(mut self, b_gauss: Float64):
        """The quantum parameter is chi = gamma B / B_cr(m), with B_cr ∝ m^2.
        AM3 divides by m only. This overstates chi by m / m_e for the hadrons
        and muons (an AM3 bug)."""
        if b_gauss == self.qsc_b:
            return  # The factor depends on the field alone.
        if len(self.qsc_factor) != self.N_BINS:
            self.qsc_factor = zeros(self.N_BINS)
        var b = b_gauss / B_CRIT / self.MASS_R / self.MASS_R
        for i in range(self.N_BINS):
            self.qsc_factor[i] = self.quantum_loss(self.gam[i] * b)
        self.qsc_b = b_gauss

    def follow_cooling(mut self, lead: Int):
        """AM3 recomputes the cooling rates in each of its 6 pion and 12 muon
        solver calls. Here one solver of a species holds them, and the others
        name it. Their own arrays keep older rates, so syn_rates must not take
        those."""
        self.cool_from = lead
        self.rates_b = -1.0
        self.rates_sy = self.process_sy
        self.rates_qsc = self.process_quantum_syn_cooling

    def swap_cooling(mut self, mut other: SolverAlgorithm):
        """Both solvers must have the same cooling (same_cooling)."""
        swap(self.Asy, other.Asy)
        swap(self.Aic, other.Aic)
        swap(self.cooling_on, other.cooling_on)
        swap(self.rates_zero, other.rates_zero)
        swap(self.rates_b, other.rates_b)
        swap(self.rates_sy, other.rates_sy)
        swap(self.rates_qsc, other.rates_qsc)
        swap(self.cool_from, other.cool_from)

    def same_settings(self, other: SolverAlgorithm) -> Bool:
        """The steps of both solvers are the same where their escape and cooling
        rates are. The decay rates of two species on one grid differ by one
        factor."""
        return (
            self.N_BINS == other.N_BINS
            and self.DELTA_X == other.DELTA_X
            and self.T_UNIT_S == other.T_UNIT_S
            and self.L_UNIT_CM == other.L_UNIT_CM
            and self.delta_t == other.delta_t
            and self.threshold_cool_dom == other.threshold_cool_dom
            and self.threshold_esc_dom == other.threshold_esc_dom
            and self.threshold_matrix == other.threshold_matrix
            and self.simpleqintegration == other.simpleqintegration
            and self.process_decay == other.process_decay
            and (
                not self.process_decay
                or self.alpha_decay[0] == other.alpha_decay[0]
            )
        )

    def compute_syn_ic(mut self, b_gauss: Float64, n_phot: Vec):
        if self.verbose:
            print("add syn and ic")
        var k_synch = self._k_synch(b_gauss)
        var Asy = pd(self.Asy)
        for i in range(self.N_BINS):
            Asy[unsafe_offset=i] = self._syn_rate(
                k_synch, i, self.process_sy, self.process_quantum_syn_cooling
            )
        if self.process_ic:
            debug_assert(
                len(n_phot) >= self.N_PHOT,
                "compute_syn_ic: fewer photon bins than N_PHOT",
            )
            self.ic.rates(pd(n_phot), -self.DELTA_X, pd(self.Aic))
            var hi = min(self.slow_hi, self.N_BINS, len(self.slow_ic))
            for i in range(self.slow_lo, hi):
                self.Aic[i] = self.slow_ic[i]
        else:
            fill_zero(self.Aic)

    def _k_synch(self, b_gauss: Float64) -> Float64:
        var L = self.L_UNIT_CM
        var c_light = C_LIGHT * self.T_UNIT_S / L
        var sigma_t = SIGMA_T / L / L
        var ub_Edimless = (
            b_gauss * b_gauss / (8.0 * PI * MASS_E / GEV_PER_ERG) * L * L * L
        )
        return (
            (4.0 / 3.0)
            * c_light
            * sigma_t
            / self.MASS_R
            / self.MASS_R
            / self.MASS_R
            * ub_Edimless
        )

    @inline(.always)
    def _syn_rate(
        self, k_synch: Float64, i: Int, sy: Bool, qsc: Bool
    ) -> Float64:
        """The step (compute_syn_ic) and the estimates in another field
        (syn_rates) use this one form. So the estimates balance the acceleration
        against the loss that cools the particles."""
        # Where synchrotron is off, the code takes no product. Above about
        # 6e151 G, k_synch is infinite, and 0 * inf gave NaN rates, an AM3 bug.
        if not sy:
            return 0.0
        var r = -k_synch * self.gam[i]
        if qsc:
            r *= self.qsc_factor[i]
        return r

    def syn_rates(mut self, b_gauss: Float64) -> Vec:
        """The maximum-energy estimates balance the acceleration in the field
        now against the cooling. The solver computed the cooling rates in the
        field of the last step. A field that did not change takes these rates
        themselves (bitwise). AM3 took them in any field (an AM3 bug). In the
        first step after set_mag_field, the estimates were off by about
        B_new / B_old. At B = 0, the electron estimate was the bottom of the
        grid, where it ended the injection. Another field takes the switches of
        these rates, not those synced since. With the switches synced since, a
        cooling switched on in the step loses its lag after a field change of
        one ulp. A kaon or charm cooling getter then also changes the estimate
        after a set_mag_field."""
        if b_gauss == self.rates_b:
            return self.Asy.copy()
        var asy = zeros(self.N_BINS)
        if self.rates_sy and self.rates_qsc:
            self._quantum_factor(b_gauss)
        var k_synch = self._k_synch(b_gauss)
        for i in range(self.N_BINS):
            asy[i] = self._syn_rate(k_synch, i, self.rates_sy, self.rates_qsc)
        return asy^

    def compute_ic_ker(mut self, nthreads: Int):
        if self.verbose:
            print("calc ic kernel")
        var mass = self.MASS_R * MASS_E
        var w = zeros(self.N_PHOT)
        for j in range(self.N_PHOT):
            w[j] = (
                c_exp(Float64(self.PHOT_GRID_ORIGIN + j) * self.DELTA_X)
                * self.X_UNIT_GEV
                / mass
            )
        var c_light = C_LIGHT * self.T_UNIT_S / self.L_UNIT_CM
        var sigma_t = SIGMA_T / self.L_UNIT_CM / self.L_UNIT_CM
        self.ic = ICCooling(
            self.gam,
            w,
            self.DELTA_X,
            3.0 / 16.0 * c_light * sigma_t / self.MASS_R / self.MASS_R,
            nthreads,
        )
