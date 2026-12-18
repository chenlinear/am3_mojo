"""The hyperons of pp collisions follow
tests/literature_checks/hyperons/README.md. The hyperons decay at once, so the
code makes their pions and photons."""

from std.math import sqrt
from am3_mojo.model.arrays import AM3Arrays
from am3_mojo.model.at_once_decay import AtOnceDecay
from am3_mojo.model.decay_particles import (
    X_LAM,
    X_SIG0,
    X_SIGM,
    X_SIGP,
    X_XI0,
    X_XIM,
)
from am3_mojo.model.runparams import RunParams
from am3_mojo.physics.proton_proton.common import (
    _at_once_moments,
    _fill_at_once_source,
    _threshold_fit,
)
from am3_mojo.physics.proton_proton.pions import pp_pion_F
from am3_mojo.utils.buffers import Vec, pd, resize_zero, zeros
from am3_mojo.utils.constants import MASS_K, MASS_LAMBDA, MASS_P
from am3_mojo.utils.libm import c_pow
from am3_mojo.utils.linalg import MatD, gemv_d


# ------------------------------------------------------------------------------
# hyperon production in pp collisions
# ------------------------------------------------------------------------------
# tests/literature_checks/hyperons/README.md derives the hyperons. HYP_C to
# HYP_RC are a least-squares fit to Lambda data at 158 and 405 GeV/c. HYP_FIT_A
# and HYP_FIT_B are one to the multiplicities below 100 GeV/c. The checks
# hyp.fit and hyp.lowfit of hyperon_production.py in that folder repeat both
# fits, and the docstrings of fit_points and lowfit_results list the points.
comptime HYP_E_MIN = 100.0
comptime HYP_C = 0.267
comptime HYP_A = 1.635
comptime HYP_N = 1.359
comptime HYP_RC = 0.04096
comptime HYP_FIT_A = 3.076
comptime HYP_FIT_B = 0.01710


def pp_hyperon_species() -> List[Int]:
    """The PDG order puts each hyperon after those that it decays into
    (short_lived_tables of decay/short_lived.mojo)."""
    return [X_LAM, X_SIGP, X_SIG0, X_SIGM, X_XI0, X_XIM]


def pp_hyperon_share(y: Int) -> Float64:
    """The shares are hyperons y per Lambda + Sigma0 (the Lambda of the
    measurements), at sqrt(s) = 17.2 GeV. Anticic et al. (2010, Sec. 9.3) take
    Sigma0 / Lambda = 0.4. Their Sigma+ and Sigma- are over the measured Lambda
    of 0.12 per collision, which holds the Lambda of the Sigma0 decays. So the
    Sigma0 are 0.4 of the Lambda + Sigma0, and the Lambda are 0.6. The Xi- are
    those of Aduszkiewicz et al. (2020), and Xi0 = Xi- (isospin)."""
    if y == X_LAM:
        return 0.6
    if y == X_SIGP:
        return 0.054 / 0.12
    if y == X_SIG0:
        return 0.4
    if y == X_SIGM:
        return 0.016 / 0.12
    return 0.0033 / 0.12


def pp_hyperon_F(x: Float64, Ep: Float64) -> Float64:
    """The form applies for E_p >= HYP_E_MIN. The central part is in proportion
    to the pions of eq. 12 of Kelner et al., with the threshold factor of the
    Lambda."""
    if x >= 1.0 or x * Ep <= MASS_LAMBDA:
        return 0.0
    var lead = HYP_C * c_pow(x, HYP_A - 1.0) * c_pow(1.0 - x, HYP_N)
    var central = (
        HYP_RC * pp_pion_F(x, Ep, 0) * sqrt(1.0 - MASS_LAMBDA / (x * Ep))
    )
    return lead + central


def pp_hyperon_moments(Ep: Float64) -> Tuple[Float64, Float64]:
    return _at_once_moments[pp_hyperon_F](Ep, MASS_LAMBDA)


@inline(.always)
def pp_hyperon_sqrt_s_th() -> Float64:
    return MASS_P + MASS_LAMBDA + MASS_K


def pp_hyperon_mult_fit(Ep: Float64, n_t: Float64) -> Float64:
    """Below HYP_E_MIN, the Lambda + Sigma0 per inelastic collision follow the
    am3_mojo fit to the compilation of Gazdzicki & Roehrich (1996, Table 1)."""
    return _threshold_fit(
        Ep, n_t, pp_hyperon_sqrt_s_th(), HYP_E_MIN, HYP_FIT_A, HYP_FIT_B
    )


struct PPHyperons(Copyable, Movable):
    """The code stores no kernel K^q_ij for each product q
    (tests/literature_checks/hyperons/README.md, "On the grid"), because the
    sum over the hyperon bins l needs only one matrix, KER_PP2Y, for all
    products."""

    var built: Bool
    var active: Bool
    var loss: Bool
    var KER_PP2Y: MatD
    var decay: AtOnceDecay
    var sig_kappa_Y: Vec
    var n_Y: Vec
    var e_Y: Vec
    var qY: Vec
    var qpip_Y: Vec
    var qpim_Y: Vec
    var qpi0_Y: Vec
    var qgam_Y: Vec

    def __init__(out self):
        self.built = False
        self.active = False
        self.loss = False
        self.KER_PP2Y = MatD()
        self.decay = AtOnceDecay()
        self.sig_kappa_Y = Vec()
        self.n_Y = Vec()
        self.e_Y = Vec()
        self.qY = Vec()
        self.qpip_Y = Vec()
        self.qpim_Y = Vec()
        self.qpi0_Y = Vec()
        self.qgam_Y = Vec()

    def clear_products(mut self, dat: AM3Arrays):
        resize_zero(self.qY, dat.nbins_had)
        resize_zero(self.qpip_Y, dat.nbins_had)
        resize_zero(self.qpim_Y, dat.nbins_had)
        resize_zero(self.qpi0_Y, dat.nbins_had)
        resize_zero(self.qgam_Y, dat.nbins_pho_hadgrid)

    def free_kernels(mut self, nh: Int):
        self.sig_kappa_Y = zeros(nh)
        self.n_Y = zeros(nh)
        self.e_Y = zeros(nh)
        self.KER_PP2Y = MatD()
        self.decay = AtOnceDecay()
        self.built = False
        self.active = False
        self.loss = False

    def build_kernels(
        mut self, dat: AM3Arrays, sigma_inel_pipm: Vec, tables: List[List[Vec]]
    ):
        var sp = pp_hyperon_species()
        var f = List[Float64]()
        for y in sp:
            f.append(pp_hyperon_share(y))
        self.decay = AtOnceDecay(dat, tables, sp, f)
        _fill_at_once_source[pp_hyperon_F, pp_hyperon_mult_fit](
            dat,
            sigma_inel_pipm,
            self.decay,
            HYP_E_MIN,
            MASS_LAMBDA,
            self.KER_PP2Y,
            self.sig_kappa_Y,
            self.n_Y,
            self.e_Y,
        )
        self.built = True

    def sources(mut self, rp: RunParams, dat: AM3Arrays, beam: Vec):
        self.clear_products(dat)
        if not self.active or self.KER_PP2Y.rows != dat.nbins_had:
            return
        var dlnE = dat.dlnE
        gemv_d(
            self.KER_PP2Y,
            pd(beam),
            dlnE * rp.pp_target_proton_density,
            pd(self.qY),
        )
        self.decay.apply(
            pd(self.qY),
            dlnE,
            pd(self.qpip_Y),
            pd(self.qpim_Y),
            pd(self.qpi0_Y),
            pd(self.qgam_Y),
        )
