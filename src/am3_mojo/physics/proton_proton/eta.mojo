"""The eta mesons of pp collisions follow tests/literature_checks/eta/README.md.
The eta decay at once, so the code makes their pions and photons."""

from std.math import sqrt
from am3_mojo.model.arrays import AM3Arrays
from am3_mojo.model.at_once_decay import AtOnceDecay
from am3_mojo.model.decay_particles import X_ETA
from am3_mojo.model.runparams import RunParams
from am3_mojo.physics.proton_proton.common import (
    _at_once_moments,
    _fill_at_once_source,
    _threshold_fit,
)
from am3_mojo.physics.proton_proton.pions import pp_pion_F
from am3_mojo.utils.buffers import Vec, pd, resize_zero, zeros
from am3_mojo.utils.constants import MASS_ETA, MASS_P, MASS_PI0
from am3_mojo.utils.libm import c_log
from am3_mojo.utils.linalg import MatD, gemv_d


# ------------------------------------------------------------------------------
# eta production in pp collisions
# ------------------------------------------------------------------------------
# tests/literature_checks/eta/README.md derives the eta mesons. Their spectrum
# is F_eta of Kelner et al. (2006, eq. 13) times ETA_C, a fit to the eta of
# NA27 at 400 GeV/c.
comptime ETA_E_MIN = 100.0
comptime ETA_C = 0.3234
comptime ETA_FIT_A = 1.214
comptime ETA_FIT_B = 0.7499


def pp_eta_F(x: Float64, Ep: Float64) -> Float64:
    """The form is ETA_C times F_eta of Kelner et al. (2006, eq. 13), with
    their F_pi of eq. 12 (SIBYLL) and its threshold factor of the pi0 mass. It
    applies for E_p >= ETA_E_MIN.
    0.55 + 0.028 ln x <= 0 for x <= 2.9e-9."""
    if x >= 1.0 or x * Ep <= MASS_ETA:
        return 0.0
    var a = 0.55 + 0.028 * c_log(x)
    if a <= 0.0:
        return 0.0
    var r = 1.0 / (x * Ep)
    return (
        ETA_C
        * a
        * (1.0 - MASS_ETA * r)
        * pp_pion_F(x, Ep, 0)
        * sqrt(1.0 - MASS_PI0 * r)
    )


def pp_eta_moments(Ep: Float64) -> Tuple[Float64, Float64]:
    return _at_once_moments[pp_eta_F](Ep, MASS_ETA)


@inline(.always)
def pp_eta_sqrt_s_th() -> Float64:
    return 2.0 * MASS_P + MASS_ETA


def pp_eta_mult_fit(Ep: Float64, n_t: Float64) -> Float64:
    """Below ETA_E_MIN, the eta per inelastic collision follow an am3_mojo fit.
    The fit is to the cross sections of p p -> p p eta of Bergdolt et al.
    (1993) and DISTO (Balestra et al. 2004)."""
    return _threshold_fit(
        Ep, n_t, pp_eta_sqrt_s_th(), ETA_E_MIN, ETA_FIT_A, ETA_FIT_B
    )


struct PPEta(Copyable, Movable):
    var built: Bool
    var active: Bool
    var loss: Bool
    var KER_PP2E: MatD
    var decay: AtOnceDecay
    var sig_kappa_E: Vec
    var n_E: Vec
    var e_E: Vec
    var qE: Vec
    var qpip_E: Vec
    var qpim_E: Vec
    var qpi0_E: Vec
    var qgam_E: Vec

    def __init__(out self):
        self.built = False
        self.active = False
        self.loss = False
        self.KER_PP2E = MatD()
        self.decay = AtOnceDecay()
        self.sig_kappa_E = Vec()
        self.n_E = Vec()
        self.e_E = Vec()
        self.qE = Vec()
        self.qpip_E = Vec()
        self.qpim_E = Vec()
        self.qpi0_E = Vec()
        self.qgam_E = Vec()

    def clear_products(mut self, dat: AM3Arrays):
        resize_zero(self.qE, dat.nbins_had)
        resize_zero(self.qpip_E, dat.nbins_had)
        resize_zero(self.qpim_E, dat.nbins_had)
        resize_zero(self.qpi0_E, dat.nbins_had)
        resize_zero(self.qgam_E, dat.nbins_pho_hadgrid)

    def free_kernels(mut self, nh: Int):
        self.sig_kappa_E = zeros(nh)
        self.n_E = zeros(nh)
        self.e_E = zeros(nh)
        self.KER_PP2E = MatD()
        self.decay = AtOnceDecay()
        self.built = False
        self.active = False
        self.loss = False

    def build_kernels(
        mut self, dat: AM3Arrays, sigma_inel_pipm: Vec, tables: List[List[Vec]]
    ):
        """The protons lose the energy of sig_kappa_E whether or not the pi0
        and the photons join the cascade
        (tests/literature_checks/eta/README.md)."""
        var sp: List[Int] = [X_ETA]
        var f: List[Float64] = [1.0]
        self.decay = AtOnceDecay(dat, tables, sp, f)
        _fill_at_once_source[pp_eta_F, pp_eta_mult_fit](
            dat,
            sigma_inel_pipm,
            self.decay,
            ETA_E_MIN,
            MASS_ETA,
            self.KER_PP2E,
            self.sig_kappa_E,
            self.n_E,
            self.e_E,
        )
        self.built = True

    def sources(mut self, rp: RunParams, dat: AM3Arrays, beam: Vec):
        self.clear_products(dat)
        if not self.active or self.KER_PP2E.rows != dat.nbins_had:
            return
        var dlnE = dat.dlnE
        gemv_d(
            self.KER_PP2E,
            pd(beam),
            dlnE * rp.pp_target_proton_density,
            pd(self.qE),
        )
        self.decay.apply(
            pd(self.qE),
            dlnE,
            pd(self.qpip_E),
            pd(self.qpim_E),
            pd(self.qpi0_E),
            pd(self.qgam_E),
        )
