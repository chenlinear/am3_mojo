"""Double pair production, gamma gamma -> e+ e- e+ e-. The derivations are in
tests/literature_checks/double_pairs/README.md.

In the center-of-momentum frame, each photon turns into one pair, which flies on
in the direction of its photon. So the code replaces each photon that is lost by
one pair of the photon's energy. If both photons have more than 2 m_e, these are
the two pairs of the collision. A photon with less makes no pair here. In fact,
the other photon also pays for its pair, but with only a few times 4 m_e^2 / s
of its energy. Demidov & Kalashev (2009) leave this pair out too."""

from std.math import fma
from am3_mojo.model.arrays import AM3Arrays
from am3_mojo.model.lepton_deposit import deposit_lepton
from am3_mojo.utils.buffers import Vec, pd, resize_zero, zeros
from am3_mojo.utils.constants import MICROBARN, SIGMA_T
from am3_mojo.utils.count import OPS_BLOCK, count_ops
from am3_mojo.utils.diagonals import DiagonalKernel
from am3_mojo.utils.libm import c_exp, c_log
from am3_mojo.utils.linalg import MatD, gemv_d
from am3_mojo.utils.specfun import gauss_legendre

# The limit at high energies [sigma_T] and the threshold of s [m_e^2 c^4]
# (Heiter et al. 2018, after Brown et al. 1973).
comptime DPP_SIGMA: Float64 = 6.45 * MICROBARN / SIGMA_T
comptime DPP_THRESHOLD: Float64 = 16.0


def double_pair_sigma(s: Float64) -> Float64:
    if s <= DPP_THRESHOLD:
        return 0.0
    var x = 1.0 - DPP_THRESHOLD / s
    var x3 = x * x * x
    return DPP_SIGMA * x3 * x3


def double_pair_spectrum(r: Float64) -> Float64:
    """The spectrum is half of the fit of Demidov & Kalashev (2009, eq. 4),
    whose integral over r is 2."""
    var u = 2.0 * r - 1.0
    return 0.5 * (5.0 / 3.0 + u * u)


struct DoublePairs(Movable):
    var n: Int
    # The rate of each pair of photon bins depends on the sum of the bins.
    var loss: DiagonalKernel[2]
    var low: MatD
    var last: Array[Vec, 2]
    var cells: Array[Vec, 3]
    var per: Vec
    var alpha: Vec
    # The source of the electrons is also the source of the positrons.
    var q: Vec

    def __init__(out self):
        self.n = 0
        self.loss = DiagonalKernel[2]()
        self.low = MatD()
        self.last = [Vec(), Vec()]
        self.cells = [Vec(), Vec(), Vec()]
        self.per = Vec()
        self.alpha = Vec()
        self.q = Vec()

    def ready(self, dat: AM3Arrays) -> Bool:
        return self.n > 0 and self.n == dat.nbins_pho

    def clear_internal_arrays(mut self, dat: AM3Arrays):
        resize_zero(self.alpha, dat.nbins_pho)
        resize_zero(self.q, dat.nbins_lep)

    def free_kernels(mut self):
        self = DoublePairs()

    def initialize_kernels(mut self, dat: AM3Arrays):
        self.n = dat.nbins_pho
        self.clear_internal_arrays(dat)
        self._build_loss(dat)
        self._build_pairs(dat)

    def _build_loss(mut self, dat: AM3Arrays):
        var n = dat.nbins_pho
        var dl = dat.dlnE
        var gx = Vec()
        var gw = Vec()
        gauss_legendre(8, gx, gw)
        var t = zeros(2 * n - 1)
        var ln_th = c_log(DPP_THRESHOLD)
        var psi = 0.0
        for m in range(2 * n - 1):
            # The photons of the row m have e1 e2 = e^x, so s <= 4 e^x.
            var x = Float64(m - 2 * dat.ind_min_energy_pho) * dl
            var hi = c_log(4.0) + x
            if hi <= ln_th:
                continue
            var lo = max(hi - dl, ln_th)
            for g in range(8):
                var s = c_exp(0.5 * (lo + hi) + 0.5 * (hi - lo) * gx[g])
                psi += 0.5 * (hi - lo) * gw[g] * s * s * double_pair_sigma(s)
            t[m] = psi / (8.0 * c_exp(2.0 * x))
        # Far above the threshold, the rate is a sum of the powers 0 to -3 of s,
        # the second with a logarithm, and of higher ones.
        self.loss = DiagonalKernel[2](
            n, n, t^, dl, rates=SIMD[DType.float64, 4](0, 1, 2, 3)
        )

    def _build_pairs(mut self, dat: AM3Arrays):
        """The spectrum is for r = E / e, with the energy e of the photon. Near
        the threshold, the code takes r = (E - 1) / (e - 2) instead, so that
        both particles have at least their rest energy. Between two grid
        energies, the shares times the spectrum are cubic in E, so two nodes are
        exact.

        The spectrum ends at E = e - 1. A row l whose cells lie below this has
        the entry sum_p cells[p][l] / (e - 2)^(p + 1), because the spectrum is
        quadratic in r. So three running sums over the photons give these rows.
        In the columns from len(low) on, they are all rows but the last two."""
        var nl = dat.nbins_lep
        var gx = Vec()
        var gw = Vec()
        gauss_legendre(2, gx, gw)
        var K = MatD(nl, nl)
        var M = MatD(nl, 3)
        for j in range(nl):
            var e = dat.egrid_pho[j + dat.ind_min_energy_pho]
            var lo = 1.0
            for l in range(nl):
                var hi = min(dat.egrid_lep[l], e - 1.0)
                if hi <= lo:
                    continue
                for g in range(2):
                    var E = 0.5 * (lo + hi) + 0.5 * (hi - lo) * gx[g]
                    var w = 0.5 * (hi - lo) * gw[g] / (e - 2.0)
                    var r = (E - 1.0) / (e - 2.0)
                    deposit_lepton(dat, K, j, E, w * double_pair_spectrum(r))
                lo = hi
        for l in range(1, nl):
            var h = 0.5 * (dat.egrid_lep[l] - dat.egrid_lep[l - 1])
            for g in range(2):
                var E = dat.egrid_lep[l - 1] + h * (1.0 + gx[g])
                var w = h * gw[g]
                for p in range(3):
                    deposit_lepton(dat, M, p, E, w)
                    w *= E - 1.0
        var ends = double_pair_spectrum(0.0) + double_pair_spectrum(1.0)
        var square = 2.0 * ends - 4.0 * double_pair_spectrum(0.5)
        var c: Array[Float64, 3] = [
            double_pair_spectrum(0.0),
            ends - 2.0 * double_pair_spectrum(0.0) - square,
            square,
        ]
        for p in range(3):
            self.cells[p] = zeros(nl)
            for l in range(nl):
                self.cells[p][l] = c[p] * M.get(l, p)
        var n = 1
        while n < nl and dat.egrid_lep[n - 1] > dat.egrid_lep[n] - 1.0:
            n += 1
        self.low = MatD(n, n)
        for j in range(n):
            for l in range(n):
                self.low.set(l, j, K.get(l, j))
        self.low.analyze()
        self.per = zeros(nl)
        self.last = [zeros(nl), zeros(nl)]
        for j in range(n, nl):
            self.per[j] = 1.0 / (
                dat.egrid_pho[j + dat.ind_min_energy_pho] - 2.0
            )
            for k in range(2):
                self.last[k][j] = K.get(j - k, j)

    def Calc_Double_Pairs(mut self, dat: AM3Arrays, photons: Vec):
        """The pairs take exactly the photons that the loss rates remove."""
        self.loss.apply(pd(photons), dat.dlnE, pd(self.alpha))
        var nl = dat.nbins_lep
        var lost = zeros(nl)
        for j in range(nl):
            var i = j + dat.ind_min_energy_pho
            lost[j] = self.alpha[i] * photons[i]
        var n = self.low.rows
        var q = pd(self.q)
        for l in range(n, nl):
            q[unsafe_offset=l] = 0.0
        gemv_d(self.low, pd(lost), 1.0, q)
        count_ops(OPS_BLOCK, 11 * (nl - n) + 3 * n)
        var c0 = pd(self.cells[0])
        var c1 = pd(self.cells[1])
        var c2 = pd(self.cells[2])
        var d0 = pd(self.last[0])
        var d1 = pd(self.last[1])
        var s0 = 0.0
        var s1 = 0.0
        var s2 = 0.0
        for j in range(nl - 1, 1, -1):
            # The row j - 2 takes the photons from j on.
            var l = j - 2
            if j >= n:
                var v = lost[j]
                q[unsafe_offset=j] = fma(
                    v, d0[unsafe_offset=j], q[unsafe_offset=j]
                )
                q[unsafe_offset=j - 1] = fma(
                    v, d1[unsafe_offset=j], q[unsafe_offset=j - 1]
                )
                v *= self.per[j]
                s0 += v
                v *= self.per[j]
                s1 += v
                s2 = fma(v, self.per[j], s2)
            var y = fma(
                s0, c0[unsafe_offset=l], s1 * c1[unsafe_offset=l]
            ) + fma(s2, c2[unsafe_offset=l], q[unsafe_offset=l])
            q[unsafe_offset=l] = y
