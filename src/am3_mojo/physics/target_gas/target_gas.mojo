"""The kernels and the rates of the processes of the target gas.

The target gas is fully ionized hydrogen. Its electron density n_e
(set_target_electron_density) is a separate input, so the code does not take
n_e = n_p. tests/literature_checks/target_gas/README.md gives the derivations.
"""

from am3_mojo.model.arrays import AM3Arrays
from am3_mojo.physics.target_gas.bremsstrahlung import brems_kernel
from am3_mojo.physics.target_gas.compton import compton_kernels
from am3_mojo.physics.target_gas.coulomb import coulomb_loss
from am3_mojo.physics.target_gas.pair_production import pair_kernel
from am3_mojo.utils.buffers import Vec, pd, resize_zero, zeros
from am3_mojo.utils.constants import (
    ALPHA_RE2,
    C_LIGHT,
    MASS_E,
    MASS_P,
    SIGMA_T,
    T_SSC,
)
from am3_mojo.utils.linalg import MatD, gemv_d


struct TargetGas(Movable):
    """In each step, SimulationManager.evolve_step sets the loss rates
    (_target_gas_rates, with set_density). Calc_Coeff_Phot takes the
    bremsstrahlung photons (Calc_Brems_Phot). _gas_part takes the scattered
    photons, the recoil electrons and the pairs from the photons at the start
    of the step (Calc_Compton, Calc_Pairs). Pass_Coeff_PRO, Pass_Coeff_Lep
    and Pass_Coeff_Phot then add these terms to the kinetic equations of the
    protons, the e+- and the photons.

    The loss rate of the protons (acoul_pro) is per second. The loss rates of
    the e+- (abrems, acoul_lep), the rates of the photons (ascat, acomp,
    apair) and the sources (q_*) are per T_SSC, AM3's code time
    sqrt(sigma_T) / c."""

    var K: MatD
    var aloss1: Vec
    var built: Bool
    var Kc: MatD
    var Kr: MatD
    var csig: Vec
    var cleave: Vec
    var a_rest: Vec
    var built_compton: Bool
    var Kp: MatD
    var psig: Vec
    var tsig: Vec
    var built_pair: Bool
    var n_p: Float64
    var n_e: Float64
    var abrems: Vec
    var acoul_pro: Vec
    var acoul_lep: Vec
    var ascat: Vec
    var acomp: Vec
    var apair: Vec
    var q_gamma: Vec
    var q_scat: Vec
    var q_recoil: Vec
    var q_pair: Vec
    var q_rest_scat: Vec
    var q_rest_recoil: Vec

    def __init__(out self, dat: AM3Arrays):
        self.K = MatD()
        self.aloss1 = Vec()
        self.built = False
        self.Kc = MatD()
        self.Kr = MatD()
        self.csig = Vec()
        self.cleave = Vec()
        self.a_rest = Vec()
        self.built_compton = False
        self.Kp = MatD()
        self.psig = Vec()
        self.tsig = Vec()
        self.built_pair = False
        self.n_p = 0.0
        self.n_e = 0.0
        self.abrems = Vec()
        self.acoul_pro = Vec()
        self.acoul_lep = Vec()
        self.ascat = Vec()
        self.acomp = Vec()
        self.apair = Vec()
        self.q_gamma = Vec()
        self.q_scat = Vec()
        self.q_recoil = Vec()
        self.q_pair = Vec()
        self.q_rest_scat = Vec()
        self.q_rest_recoil = Vec()
        self.clear_internal_arrays(dat)

    def clear_internal_arrays(mut self, dat: AM3Arrays):
        resize_zero(self.abrems, dat.nbins_lep)
        resize_zero(self.acoul_pro, dat.nbins_had)
        resize_zero(self.acoul_lep, dat.nbins_lep)
        resize_zero(self.ascat, dat.nbins_pho)
        resize_zero(self.acomp, dat.nbins_pho)
        resize_zero(self.apair, dat.nbins_pho)
        resize_zero(self.q_gamma, dat.nbins_pho)
        resize_zero(self.q_scat, dat.nbins_pho)
        resize_zero(self.q_recoil, dat.nbins_lep)
        resize_zero(self.q_pair, dat.nbins_lep)
        resize_zero(self.q_rest_scat, dat.nbins_pho)
        resize_zero(self.q_rest_recoil, dat.nbins_lep)
        self.n_p = 0.0
        self.n_e = 0.0

    # --------------------------------------------------------------------------
    # kernels
    # --------------------------------------------------------------------------
    def free_kernels(mut self):
        self.K = MatD()
        self.aloss1 = Vec()
        self.built = False

    def free_compton_kernels(mut self):
        self.Kc = MatD()
        self.Kr = MatD()
        self.csig = Vec()
        self.cleave = Vec()
        self.a_rest = Vec()
        self.built_compton = False

    def free_pair_kernels(mut self):
        self.Kp = MatD()
        self.psig = Vec()
        self.tsig = Vec()
        self.built_pair = False

    def ready(self, dat: AM3Arrays) -> Bool:
        return (
            self.built
            and self.K.cols == dat.nbins_lep
            and self.K.rows == dat.nbins_pho
        )

    def compton_ready(self, dat: AM3Arrays) -> Bool:
        return (
            self.built_compton
            and self.Kc.cols == dat.nbins_pho
            and self.Kr.rows == dat.nbins_lep
        )

    def pair_ready(self, dat: AM3Arrays) -> Bool:
        return (
            self.built_pair
            and self.Kp.cols == dat.nbins_pho
            and self.Kp.rows == dat.nbins_lep
        )

    def initialize_kernels(mut self, dat: AM3Arrays):
        brems_kernel(dat, self.K, self.aloss1)
        self.built = True

    def initialize_compton_kernels(mut self, dat: AM3Arrays, nthreads: Int = 1):
        compton_kernels(dat, self.Kc, self.Kr, self.csig, self.cleave, nthreads)
        var f = SIGMA_T * C_LIGHT * T_SSC
        self.a_rest = zeros(len(self.cleave))
        for j in range(len(self.cleave)):
            self.a_rest[j] = f * self.cleave[j]
        self.built_compton = True

    def initialize_pair_kernels(
        mut self, dat: AM3Arrays, tsig: Vec, nthreads: Int = 1
    ):
        """The manager takes tsig, the total cross section of the pairs on a
        gas electron, from the triplet tables
        (TripletPairProduction.sigma_on_photon_grid)."""
        pair_kernel(dat, self.Kp, self.psig, nthreads)
        self.tsig = tsig.copy()
        self.built_pair = True

    # --------------------------------------------------------------------------
    # rates
    # --------------------------------------------------------------------------
    def brems_density(self) -> Float64:
        """For the bremsstrahlung of the e+-, an electron of the gas counts as
        a proton does."""
        return self.n_p + self.n_e

    def pair_density(self, j: Int) -> Float64:
        if self.psig[j] <= 0.0:
            return 0.0
        return self.n_p + self.n_e * self.tsig[j] / self.psig[j]

    def set_density(mut self, dat: AM3Arrays, n_p: Float64, n_e: Float64):
        self.n_p = n_p
        self.n_e = n_e
        var nl = dat.nbins_lep
        var ng = dat.nbins_pho
        resize_zero(self.abrems, nl)
        resize_zero(self.acoul_pro, dat.nbins_had)
        resize_zero(self.acoul_lep, nl)
        resize_zero(self.ascat, ng)
        resize_zero(self.acomp, ng)
        resize_zero(self.apair, ng)
        var n_b = self.brems_density()
        if n_b > 0.0 and self.ready(dat):
            for i in range(nl):
                self.abrems[i] = n_b * self.aloss1[i]
        if n_b > 0.0 and self.pair_ready(dat):
            var f = ALPHA_RE2 * SIGMA_T * C_LIGHT * T_SSC
            for j in range(ng):
                self.apair[j] = f * (n_p * self.psig[j] + n_e * self.tsig[j])
        if n_e <= 0.0:
            return
        if self.compton_ready(dat):
            var f = n_e * SIGMA_T * C_LIGHT * T_SSC
            for j in range(ng):
                self.ascat[j] = f * self.csig[j]
                self.acomp[j] = f * self.cleave[j]
        for i in range(dat.nbins_had):
            self.acoul_pro[i] = coulomb_loss(MASS_P, dat.egrid_had[i], n_e)
        for i in range(nl):
            self.acoul_lep[i] = (
                coulomb_loss(MASS_E, dat.egrid_lep[i] * MASS_E, n_e) * T_SSC
            )

    # --------------------------------------------------------------------------
    # sources
    # --------------------------------------------------------------------------
    def Calc_Brems_Phot(mut self, dat: AM3Arrays, a: Vec, b: Vec):
        resize_zero(self.q_gamma, dat.nbins_pho)
        var n_b = self.brems_density()
        if n_b <= 0.0 or not self.ready(dat):
            return
        var nl = dat.nbins_lep
        var w = zeros(nl)
        for i in range(nl):
            var x = a[i]
            if len(b) == nl:
                x += b[i]
            w[i] = x * dat.dlnE
        gemv_d(self.K, pd(w), n_b, pd(self.q_gamma))
        _ = w^

    def Calc_Compton(mut self, dat: AM3Arrays, pho: Vec):
        resize_zero(self.q_scat, dat.nbins_pho)
        resize_zero(self.q_recoil, dat.nbins_lep)
        if self.n_e <= 0.0 or not self.compton_ready(dat):
            return
        gemv_d(self.Kc, pd(pho), self.n_e, pd(self.q_scat))
        gemv_d(self.Kr, pd(pho), self.n_e, pd(self.q_recoil))

    def Calc_Compton_at_rest(mut self, dat: AM3Arrays, pho: Vec):
        """The cold e+- below the lepton grid scatter the photons as the gas
        electrons do. So the products of one electron at rest per cm^3 give
        theirs."""
        resize_zero(self.q_rest_scat, dat.nbins_pho)
        resize_zero(self.q_rest_recoil, dat.nbins_lep)
        if not self.compton_ready(dat):
            return
        gemv_d(self.Kc, pd(pho), 1.0, pd(self.q_rest_scat))
        gemv_d(self.Kr, pd(pho), 1.0, pd(self.q_rest_recoil))

    def Calc_Pairs(mut self, dat: AM3Arrays, pho: Vec):
        resize_zero(self.q_pair, dat.nbins_lep)
        if self.brems_density() <= 0.0 or not self.pair_ready(dat):
            return
        var ng = dat.nbins_pho
        var w = zeros(ng)
        for j in range(ng):
            w[j] = self.pair_density(j) * pho[j]
        gemv_d(self.Kp, pd(w), 1.0, pd(self.q_pair))
        _ = w^
