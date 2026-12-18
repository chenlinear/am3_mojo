"""The photons of the pi0 decays of pp collisions follow AM3 (ProtonProton.cc),
with the parametrization of Kafexhiu et al. (2014). If the pi0 do not go into
the cascade (set_process_pp_emission_pi0_into_cascade off), these photons
stand for the pi0."""

from std.builtin.globals import global_constant
from std.math import sqrt
from am3_mojo.model.arrays import AM3Arrays
from am3_mojo.model.runparams import RunParams
from am3_mojo.utils.buffers import Vec, copy_into, pd, resize_zero
from am3_mojo.utils.constants import C_LIGHT, MASS_P, MASS_PI0, MILLIBARN, PI
from am3_mojo.utils.libm import c_exp, c_log, c_pow
from am3_mojo.utils.linalg import MatD, gemv_d


# The fits are those of Kafexhiu et al. (2014). A model uses its own fits above
# the proton kinetic energy T_p [GeV] of _KAF_T_SWITCH (Geant4 has none), and
# those of Geant4 below. One energy serves the multiplicity, the peak value and
# the shape, as in their Tables IV, V and VII. AM3 switched the shape of SIBYLL
# and QGSJET at 50 GeV, and their peak value at 100 GeV. This is an AM3 bug.
comptime _KAF_T_SWITCH: Array[Float64, 4] = [100.0, 100.0, Float64.max, 50.0]
comptime _KAF_GEANT4 = 2
comptime _KAF_GEANT4_LOW = 4
# The table holds a_1 - a_5 of the pi0 multiplicity (eq. 7, Table IV).
comptime _KAF_A: Array[Float64, 20] = [
    5.436,  # SIBYLL
    0.254,
    0.072,
    0.075,
    0.166,
    0.908,  # QGSJET
    0.0009,
    6.089,
    0.176,
    0.448,
    0.728,  # Geant4, from 5 GeV
    0.596,
    0.491,
    0.2503,
    0.117,
    0.652,  # Pythia 8
    0.0016,
    0.488,
    0.1928,
    0.483,
]
# The table holds b_1 - b_3 of the peak value (eq. 12, Table VII).
comptime _KAF_B: Array[Float64, 15] = [
    10.77,  # SIBYLL
    0.412,
    0.01264,
    13.16,  # QGSJET
    0.4419,
    0.01439,
    9.13,  # Geant4, from 5 GeV
    0.35,
    9.7e-3,
    9.06,  # Pythia 8
    0.3795,
    0.01105,
    9.53,  # Geant4, 1 - 5 GeV
    0.52,
    0.054,
]
# The table holds lambda and beta of the shape (eq. 11 with alpha = 1/2 and
# gamma = 1, Table V).
comptime _KAF_S: Array[Float64, 10] = [
    3.55,  # SIBYLL
    3.6,
    3.55,  # QGSJET
    4.5,
    3.0,  # Geant4, above 100 GeV
    4.9,
    3.5,  # Pythia 8
    4.0,
    3.0,  # Geant4, 20 - 100 GeV
    4.2,
]


@inline(.always)
def _kaf_switch(model: Int) -> Float64:
    return global_constant[_KAF_T_SWITCH]()[model]


def _kaf_multiplicity(Tp: Float64, fit: Int) -> Float64:
    ref a = global_constant[_KAF_A]()
    var k = 5 * fit
    var xi_p = (Tp - 3.0) / MASS_P
    return (
        a[k]
        * c_pow(xi_p, a[k + 3])
        * (1.0 + c_exp(-a[k + 1] * c_pow(xi_p, a[k + 4])))
        * (1.0 - c_exp(-a[k + 2] * c_pow(xi_p, 0.25)))
    )


def _kaf_peak(Tp: Float64, fit: Int, sigma_pi: Float64) -> Float64:
    ref b = global_constant[_KAF_B]()
    var k = 3 * fit
    var theta_p = Tp / MASS_P
    var Ltheta_p = c_log(theta_p)
    return (
        b[k]
        * c_pow(theta_p, -b[k + 1])
        * c_exp(b[k + 2] * (Ltheta_p * Ltheta_p))
        * sigma_pi
        / MASS_P
    )


def _kaf_shape(X: Float64, Y0: Float64, fit: Int) -> Float64:
    ref s = global_constant[_KAF_S]()
    var C = s[2 * fit] * MASS_PI0 / Y0
    return c_pow(1.0 - sqrt(X), s[2 * fit + 1]) / (1.0 + X / C)


struct PPPhotons(Copyable, Movable):
    var Tp_th: Float64
    var KER_FP2Pi02GG: MatD
    var epsilon_gamma_p2pi02GG: Vec
    var w_beam: Vec

    def __init__(out self):
        self.Tp_th = 2.0 * MASS_PI0 + (MASS_PI0 * MASS_PI0) / (2.0 * MASS_P)
        self.KER_FP2Pi02GG = MatD()
        self.epsilon_gamma_p2pi02GG = Vec()
        self.w_beam = Vec()

    def clear_products(mut self, dat: AM3Arrays):
        resize_zero(self.epsilon_gamma_p2pi02GG, dat.nbins_pho)

    def free_kernels(mut self):
        self.KER_FP2Pi02GG = MatD()

    def build_kernels(mut self, dat: AM3Arrays, pp_model_neutral_pions: Int):
        var nh = dat.nbins_had
        self.KER_FP2Pi02GG = MatD(dat.nbins_pho, nh)
        # Amax and the Y0 of F depend on T_p alone, so the loop computes them
        # once per proton bin.
        for j in range(nh):
            var Tp = dat.egrid_had[j] - MASS_P
            var amax = MILLIBARN * self.Amax(Tp, pp_model_neutral_pions)
            var Y0 = self._Y0(Tp)
            for i in range(dat.nbins_pho):
                var Eg = dat.egrid_had_photons[i]
                var ds = amax * self.F(Tp, Eg, Y0, pp_model_neutral_pions)
                self.KER_FP2Pi02GG.set(i, j, dat.dlnE * Eg * ds * C_LIGHT)

    def sources(mut self, rp: RunParams, dat: AM3Arrays, beam: Vec):
        copy_into(self.w_beam, beam)
        for j in range(3):
            self.w_beam[j] = 0.0
        resize_zero(self.epsilon_gamma_p2pi02GG, dat.nbins_pho)
        # As in Calc_PP_PionSrc, there are no kernels when pp comes after an
        # init without it.
        if self.KER_FP2Pi02GG.rows == 0:
            return
        gemv_d(
            self.KER_FP2Pi02GG,
            pd(self.w_beam),
            rp.pp_target_proton_density,
            pd(self.epsilon_gamma_p2pi02GG),
        )

    # ---------------- Kafexhiu et al. 2014 pi0 -> gamma parametrization -------
    # dsigma/dE_gamma = Amax(T_p) F(T_p, E_gamma) [mb/GeV] is their eq. 8.

    def Amax(self, Tp: Float64, model: Int) -> Float64:
        if not (Tp > self.Tp_th):
            return 0.0
        if Tp > _kaf_switch(model):
            return _kaf_peak(Tp, model, self.sigma_pi(Tp, model))
        var sigma = self.sigma_pi(Tp, _KAF_GEANT4)
        if Tp < 1.0:
            return 5.9 * sigma / self.E_pi_max_LAB(Tp)
        var fit = _KAF_GEANT4_LOW if Tp < 5.0 else _KAF_GEANT4
        return _kaf_peak(Tp, fit, sigma)

    def F(
        self, Tp: Float64, Egamma: Float64, Y0: Float64, model: Int
    ) -> Float64:
        var X = PPPhotons._X(Egamma, Y0)
        if not (X >= 0.0 and X < 1.0):
            return 0.0
        if Tp > _kaf_switch(model):
            return _kaf_shape(X, Y0, model)
        var theta = Tp / MASS_P
        var kappa = 3.29 - 0.2 * c_pow(theta, -1.5)
        var q = (Tp - 1.0) / MASS_P
        var C = 3.0 * MASS_PI0 / Y0
        if Tp > self.Tp_th and Tp < 1.0:
            return c_pow(1.0 - X, kappa)
        elif Tp >= 1.0 and Tp <= 4.0:
            var mu = 1.25 * c_pow(q, 1.25) * c_exp(-1.25 * q)
            var beta_ = mu + 2.45
            var gamma = mu + 1.45
            return c_pow(1.0 - X, beta_) / c_pow(1.0 + X / C, gamma)
        elif Tp > 4.0 and Tp <= 20.0:
            var mu = 1.25 * c_pow(q, 1.25) * c_exp(-1.25 * q)
            var beta_ = 1.5 * mu + 4.95
            var gamma = mu + 1.5
            return c_pow(1.0 - X, beta_) / c_pow(1.0 + X / C, gamma)
        elif Tp > 20.0 and Tp <= 100.0:
            return _kaf_shape(X, Y0, _KAF_GEANT4_LOW)
        elif Tp > 100.0:
            return _kaf_shape(X, Y0, _KAF_GEANT4)
        return 0.0

    def _Y0(self, Tp: Float64) -> Float64:
        """pow(m, 2.0) == m^2 for MASS_PI0 (here and in _X)."""
        var mpi2 = MASS_PI0 * MASS_PI0
        var Egm = self.Egamma_max(Tp)
        return Egm + mpi2 / (4.0 * Egm)

    @staticmethod
    def _X(Egamma: Float64, Y0: Float64) -> Float64:
        var mpi2 = MASS_PI0 * MASS_PI0
        var Y = Egamma + mpi2 / (4.0 * Egamma)
        return (Y - MASS_PI0) / (Y0 - MASS_PI0)

    def sigma_pi(self, Tp: Float64, model: Int) -> Float64:
        return (
            self.sigma_1_pi(Tp)
            + self.sigma_2_pi(Tp)
            + self.sigma_inel(Tp) * self.multip_pi0(Tp, model)
        )

    def sigma_1_pi(self, Tp: Float64) -> Float64:
        var M_RES = 1.1883
        var Gamma_RES = 0.2264
        var sigma_0 = 7.66e-3
        var XS_1_pi = 0.0
        if Tp > self.Tp_th and Tp <= 2.0:
            var s = 2.0 * MASS_P * (Tp + 2.0 * MASS_P)
            var X = sqrt(s) - MASS_P
            var t = s - MASS_PI0 * MASS_PI0 - 4.0 * MASS_P * MASS_P
            var eta = sqrt(
                t * t - 16.0 * MASS_PI0 * MASS_PI0 * MASS_P * MASS_P
            ) / (2.0 * MASS_PI0 * sqrt(s))
            var g_RES = sqrt(
                M_RES * M_RES * (M_RES * M_RES + Gamma_RES * Gamma_RES)
            )
            var K_RES = (
                sqrt(8.0)
                * M_RES
                * Gamma_RES
                * g_RES
                / (PI * sqrt(M_RES * M_RES + g_RES))
            )
            var u = X * X - M_RES * M_RES
            var w = M_RES * Gamma_RES
            var f_BW = MASS_P * K_RES / (u * u + w * w)
            XS_1_pi = (
                sigma_0
                * c_pow(eta, 1.95)
                * (1.0 + eta + c_pow(eta, 5.0))
                * c_pow(f_BW, 1.86)
            )
        return XS_1_pi

    def sigma_2_pi(self, Tp: Float64) -> Float64:
        var XS_2_pi = 0.0
        if Tp >= 0.56 and Tp <= 2.0:
            XS_2_pi = 5.7 / (1.0 + c_exp(-9.3 * (Tp - 1.4)))
        return XS_2_pi

    def sigma_inel(self, Tp: Float64) -> Float64:
        var LX = c_log(Tp / self.Tp_th)
        var Threshold = max(0.0, (1.0 - c_pow(self.Tp_th / Tp, 1.9)))
        return (30.7 - 0.96 * LX + 0.18 * (LX * LX)) * c_pow(Threshold, 3.0)

    def multip_pi0(self, Tp: Float64, model: Int) -> Float64:
        if Tp > _kaf_switch(model):
            return _kaf_multiplicity(Tp, model)
        var m = 0.0
        if Tp > 2.0 and Tp < 5.0:
            var Qp = (Tp - self.Tp_th) / MASS_P
            m = -6.0e-3 + 0.237 * Qp - 0.023 * (Qp * Qp)
        if Tp >= 5.0:
            m = _kaf_multiplicity(Tp, _KAF_GEANT4)
        return m

    def Egamma_max(self, Tp: Float64) -> Float64:
        var gamma_pi_LAB = self.E_pi_max_LAB(Tp) / MASS_PI0
        var Beta_pi_LAB = sqrt(1.0 - c_pow(gamma_pi_LAB, -2.0))
        return (MASS_PI0 / 2.0) * gamma_pi_LAB * (1.0 + Beta_pi_LAB)

    def E_pi_max_LAB(self, Tp: Float64) -> Float64:
        var s = 2.0 * MASS_P * (Tp + 2.0 * MASS_P)
        var gamma_CM = (Tp + 2.0 * MASS_P) / sqrt(s)
        var E_pi_CM = (s - 4.0 * MASS_P * MASS_P + MASS_PI0 * MASS_PI0) / (
            2.0 * sqrt(s)
        )
        var P_pi_CM = sqrt(E_pi_CM * E_pi_CM - MASS_PI0 * MASS_PI0)
        var Beta_CM = sqrt(1.0 - c_pow(gamma_CM, -2.0))
        return gamma_CM * (E_pi_CM + P_pi_CM * Beta_CM)
