"""The charged and neutral pions of pp collisions follow AM3 (ProtonProton.cc).
Above the transition energy E_trans, their spectra are those of Kelner,
Aharonian & Bugayov (2006)."""

from std.math import sqrt
from am3_mojo.model.arrays import AM3Arrays
from am3_mojo.model.runparams import RunParams
from am3_mojo.physics.proton_proton.common import sigma_inel_Kafexhiu
from am3_mojo.utils.buffers import (
    Vec,
    WD,
    fill_zero,
    nonzero_range,
    pd,
    resize_zero,
    zeros,
)
from am3_mojo.utils.constants import C_LIGHT, MASS_P, MASS_PI, MASS_PI0
from am3_mojo.utils.count import OPS_KERNEL, count_ops
from am3_mojo.utils.libm import c_exp, c_log, c_pow
from am3_mojo.utils.linalg import MatD


def getIndexBelow(arr: Vec, n: Int, target: Float64) -> Int:
    """The function returns the last index with arr <= target, within
    [0, n - 1]. AM3 returned the first with arr >= target, the point above.
    This is an AM3 bug."""
    if target <= arr[0]:
        return 0
    if target >= arr[n - 1]:
        return n - 1
    var count = 1
    while arr[count] <= target:
        count += 1
    return count - 1


def InterpolateOnNewGrid(
    oldgrid: Vec, arr: Vec, n: Int, new_position: Float64
) -> Float64:
    var idx_below = getIndexBelow(oldgrid, n, new_position)
    if idx_below == n - 1:
        idx_below = n - 2
    return arr[idx_below] + (
        (arr[idx_below + 1] - arr[idx_below])
        / (oldgrid[idx_below + 1] - oldgrid[idx_below])
    ) * (new_position - oldgrid[idx_below])


def pp_pion_F(x: Float64, Ep: Float64, model: Int) -> Float64:
    """The form is F_pi(x, E_p) of Kelner, Aharonian & Bugayov (2006), without
    the threshold factor (1 - m_pi / (x E_p))^(1/2). Model 0 is eq. 12
    (SIBYLL), and model 1 is eq. 6 (QGSJET)."""
    if model == 0:
        var L = c_log(0.001 * Ep)
        var a = 3.67 + 0.83 * L + 0.075 * L * L
        var B = a + 0.25
        var r = 2.6 / sqrt(a)
        var alpha = 0.98 / sqrt(a)
        var xtoalphaminusone = c_pow(x, alpha - 1.0)
        var xtoalpha = c_pow(x, alpha)
        var to_exponate = (1.0 - xtoalpha) / (
            1.0 + r * xtoalpha * (1.0 - xtoalpha)
        )
        return (
            4.0
            * alpha
            * B
            * xtoalphaminusone
            * c_pow(to_exponate, 4.0)
            * (
                1.0 / (1.0 - xtoalpha)
                + r
                * (1.0 - 2.0 * xtoalpha)
                / (1.0 + r * xtoalpha * (1.0 - xtoalpha))
            )
        )
    var L = c_log(0.001 * Ep)
    var B = 5.58 + 0.78 * L + 0.1 * L * L
    var r = 3.1 / c_pow(B, 1.5)
    var alpha = 0.89 / sqrt(B) / (1.0 - c_exp(-0.33 * B))
    var xtoalphaminusone = c_pow(x, alpha - 1.0)
    var xtoalpha = c_pow(x, alpha)
    var to_exponate = (1.0 - xtoalpha) / c_pow(1.0 + r * xtoalpha, 3.0)
    return (
        4.0
        * alpha
        * B
        * xtoalphaminusone
        * c_pow(to_exponate, 4.0)
        * (1.0 / (1.0 - xtoalpha) + 3.0 * r / (1.0 + r * xtoalpha))
    )


# A negative transition energy of the delta approximation stands for this
# energy [GeV], as in AM3.
comptime PP_E_TRANS_NEGATIVE = 100.0


struct PPPions(Copyable, Movable):
    var E_trans: Float64
    var K_pi: Float64
    var egrid_shifted: Vec
    var sigma_inel_pipm_shifted: Vec
    var sigma_inel_pi0_shifted: Vec
    var kappa_prot_pipm: Vec
    var kappa_prot_pi0: Vec
    var KER_PP2Pipm: MatD
    var KER_PP2Pi0: MatD
    var qpi0: Vec
    var qpip: Vec
    var qpim: Vec

    def __init__(out self):
        self.E_trans = 100.0
        self.K_pi = 0.112478
        self.egrid_shifted = Vec()
        self.sigma_inel_pipm_shifted = Vec()
        self.sigma_inel_pi0_shifted = Vec()
        self.kappa_prot_pipm = Vec()
        self.kappa_prot_pi0 = Vec()
        self.KER_PP2Pipm = MatD()
        self.KER_PP2Pi0 = MatD()
        self.qpi0 = Vec()
        self.qpip = Vec()
        self.qpim = Vec()

    def clear_products(mut self, dat: AM3Arrays):
        resize_zero(self.qpi0, dat.nbins_had)
        resize_zero(self.qpip, dat.nbins_had)
        resize_zero(self.qpim, dat.nbins_had)

    def free_kernels(mut self, dat: AM3Arrays):
        var nh = dat.nbins_had
        self.sigma_inel_pipm_shifted = zeros(nh)
        self.sigma_inel_pi0_shifted = zeros(nh)
        self.kappa_prot_pipm = zeros(nh)
        self.kappa_prot_pi0 = zeros(nh)
        self.KER_PP2Pipm = MatD()
        self.KER_PP2Pi0 = MatD()
        # egrid_shifted is on the current grid, as the constructor sets it. If
        # the user switches pp on after an init_kernels without pp, pp then
        # gives no pions (zero cross sections), as in AM3, and not 0/0.
        self.egrid_shifted = zeros(nh)
        for i in range(nh):
            self.egrid_shifted[i] = dat.egrid_had[i] / self.K_pi + MASS_P

    def build_kernels(
        mut self,
        dat: AM3Arrays,
        EtransGeV: Float64,
        pp_model_charged_pions: Int,
        sigma_inel_pipm: Vec,
        sigma_inel_pi0: Vec,
    ):
        if EtransGeV < 0.0:
            self.E_trans = PP_E_TRANS_NEGATIVE
        else:
            self.E_trans = EtransGeV
        var nh = dat.nbins_had
        self.KER_PP2Pipm = MatD(nh, nh)
        self.KER_PP2Pi0 = MatD(nh, nh)
        # A transition energy within 1e-9 of a grid point's energy is that
        # point's energy, as in AM3Arrays._grid_index. The setter's value,
        # times 1e-9, comes out an ulp above the point for a third of the
        # points. This put the point below the transition, which is an AM3 bug.
        var e_at = self.E_trans * (1.0 - 1e-9)
        for j in range(nh):
            var Ej = dat.egrid_had[j]
            if Ej > self.E_trans / 5.0:
                var kap = Ej >= e_at
                var Ekin = Ej - MASS_P
                for i in range(nh):
                    var Ei = dat.egrid_had[i]
                    if Ei < Ej:
                        var F_over_cutoff = pp_pion_F(
                            Ei / Ej, Ej, pp_model_charged_pions
                        )
                        var f0 = 0.0
                        var f1 = 0.0
                        if Ei > MASS_PI0:
                            var cutoff = sqrt(1.0 - MASS_PI0 / Ei)
                            f0 = F_over_cutoff * cutoff
                            self.KER_PP2Pi0.set(
                                i,
                                j,
                                F_over_cutoff
                                * cutoff
                                * Ei
                                / Ej
                                * C_LIGHT
                                * sigma_inel_pi0[j],
                            )
                        if Ei > MASS_PI:
                            var cutoff = sqrt(1.0 - MASS_PI / Ei)
                            f1 = F_over_cutoff * cutoff
                            self.KER_PP2Pipm.set(
                                i,
                                j,
                                F_over_cutoff
                                * cutoff
                                * Ei
                                / Ej
                                * C_LIGHT
                                * sigma_inel_pipm[j],
                            )
                        if kap and i >= 1:
                            self.kappa_prot_pi0[j] += (
                                dat.dlnE * f0 * Ei * Ei / Ej / Ekin
                            )
                            self.kappa_prot_pipm[j] += (
                                dat.dlnE * f1 * Ei * Ei / Ej / Ekin
                            )
        # If E_trans lies at or above the top of the grid, the min keeps the
        # index on the grid.
        var idx_etrans = min(
            getIndexBelow(dat.egrid_had, nh, self.E_trans * (1.0 + 1e-9)) + 1,
            nh - 1,
        )
        self.K_pi = self.kappa_prot_pi0[idx_etrans]
        for j in range(nh):
            if dat.egrid_had[j] < e_at:
                self.kappa_prot_pipm[j] = self.K_pi
                self.kappa_prot_pi0[j] = self.K_pi
        for i in range(nh):
            self.egrid_shifted[i] = dat.egrid_had[i] / self.K_pi + MASS_P
            self.sigma_inel_pipm_shifted[i] = sigma_inel_Kafexhiu(
                self.egrid_shifted[i], MASS_PI
            )
            self.sigma_inel_pi0_shifted[i] = sigma_inel_Kafexhiu(
                self.egrid_shifted[i], MASS_PI0
            )

    def sources(
        mut self,
        rp: RunParams,
        dat: AM3Arrays,
        beam: Vec,
        pi0_into_cascade: Bool,
    ):
        var nh = dat.nbins_had
        # The min keeps i_trans within the grid. E_trans and K_pi come from the
        # last initialize_kernels. If it ran on a larger grid, AM3 read and
        # wrote past the end of the arrays. Below the first bin, at
        # E_trans K_pi <= 1 GeV, that is E_trans below about 12 GeV, the delta
        # approximation has no bins. AM3 started the pions of the kernel at a
        # negative bin, before the arrays, and at K_pi = 0 at Int(-inf).
        var e_pi = self.E_trans * self.K_pi
        var i_trans = min(Int(c_log(e_pi) / dat.dlnE), nh) if e_pi > 1.0 else 0
        fill_zero(self.qpip)
        fill_zero(self.qpim)
        fill_zero(self.qpi0)
        var dens = rp.pp_target_proton_density
        for i in range(i_trans):
            var es = self.egrid_shifted[i]
            var N_P_shifted = (
                InterpolateOnNewGrid(dat.egrid_had, beam, nh, es) / es
            )
            var t = (
                N_P_shifted
                * self.sigma_inel_pipm_shifted[i]
                * dens
                * C_LIGHT
                * dat.egrid_had[i]
                / self.K_pi
            )
            self.qpip[i] += t
            self.qpim[i] += t
            if pi0_into_cascade:
                self.qpi0[i] += (
                    N_P_shifted
                    * self.sigma_inel_pi0_shifted[i]
                    * dens
                    * C_LIGHT
                    * dat.egrid_had[i]
                    / self.K_pi
                )
        if (
            self.KER_PP2Pipm.rows == 0
        ):  # There are no kernels when pp comes after an init without it.
            return
        var Kpm = self.KER_PP2Pipm.ptr()
        var K0 = self.KER_PP2Pi0.ptr()
        var n_j = pd(beam)
        var nr = self.KER_PP2Pipm.rows
        var qp = pd(self.qpip)
        var qm = pd(self.qpim)
        var q0 = pd(self.qpi0)
        # The sums run over the nucleons j > i, because the kernels are zero for
        # E_j <= E_i. They run between the lowest and the highest bin that hold
        # nucleons, because the terms of the other bins are exact zeros.
        var plo: Int
        var phi: Int
        plo, phi = nonzero_range(n_j, nh)
        comptime W = WD
        var i = i_trans
        while i + W <= nh:
            var sp = qp.unsafe_offset(i).unsafe_load[width=W]()
            var sm = qm.unsafe_offset(i).unsafe_load[width=W]()
            var s0 = q0.unsafe_offset(i).unsafe_load[width=W]()
            count_ops(
                OPS_KERNEL,
                max(0, phi - max(i + 1, plo))
                * W
                * (2 if pi0_into_cascade else 1),
            )
            for j in range(max(i + 1, plo), phi):
                var base = SIMD[DType.float64, W](
                    dat.dlnE * n_j[unsafe_offset=j] * dens
                )
                var kpm = Kpm.unsafe_offset(j * nr + i).unsafe_load[width=W]()
                var t = base * kpm
                sp += t
                sm += t
                if pi0_into_cascade:
                    s0 = base.fma(
                        K0.unsafe_offset(j * nr + i).unsafe_load[width=W](), s0
                    )
            qp.unsafe_offset(i).unsafe_store(sp)
            qm.unsafe_offset(i).unsafe_store(sm)
            q0.unsafe_offset(i).unsafe_store(s0)
            i += W
        for i2 in range(i, nh):
            var sp = self.qpip[i2]
            var sm = self.qpim[i2]
            var s0 = self.qpi0[i2]
            for j in range(max(i2 + 1, plo), phi):
                var base = dat.dlnE * n_j[unsafe_offset=j] * dens
                var kpm = Kpm[unsafe_offset=j * nr + i2]
                sp += base * kpm
                sm += base * kpm
                if pi0_into_cascade:
                    s0 += base * K0[unsafe_offset=j * nr + i2]
            self.qpip[i2] = sp
            self.qpim[i2] = sm
            self.qpi0[i2] = s0
