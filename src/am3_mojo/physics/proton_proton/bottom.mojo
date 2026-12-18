"""The bottom hadrons of pp collisions follow
tests/literature_checks/bottom/README.md. They decay at once
(physics/decay/bottom.mojo), so this file makes one source: the hadrons of the
anti-b quarks, of all species together.

Limits:
  * Only pp collisions make bottom hadrons. The code leaves out those of
    photo-hadronic interactions.
"""

from std.math import sqrt
from am3_mojo.model.arrays import AM3Arrays
from am3_mojo.model.runparams import RunParams
from am3_mojo.physics.proton_proton.charm import (
    CPP_LN_ZMIN,
    CPP_MT,
    CPP_SUB,
    pp_quark_shape,
)
from am3_mojo.physics.proton_proton.common import (
    _add_split,
    _split_bins,
    sigma_inel_Kafexhiu,
)
from am3_mojo.utils.buffers import FPtr, Vec, VecI, pd, resize_zero, zeros
from am3_mojo.utils.constants import (
    C_LIGHT,
    MASS_B,
    MASS_LB,
    MASS_P,
    MASS_PI,
    MICROBARN,
)
from am3_mojo.utils.libm import c_exp, c_log, c_log10, c_pow
from am3_mojo.utils.linalg import MatD, gemv_d
from am3_mojo.utils.parallel import parallel_run


# ------------------------------------------------------------------------------
# bottom-hadron production in pp collisions
# ------------------------------------------------------------------------------
comptime BPP_E_FIT = 1.0e4
comptime BPP_E_TOP = 1.0e11
# The ratio is m_b / m_c of Bhattacharya et al. (2016): 4.5 GeV and 1.27 GeV.
comptime BPP_MASS_RATIO = 4.5 / 1.27
# This value is a fit to the ratio of the neutrinos of the bottom hadrons to
# those of the charm hadrons (Bhattacharya et al. 2016, Fig. 17, left).
# The page compares it with ratios of the code. These ratios hold for the
# nu_mu and anti-nu_mu that the bottom hadrons make themselves, without those
# of their charm hadrons. The paper also takes only these decays (its Table 6).
# The proton spectrum falls as E_p^-2.7 for the ratio at 1e3 GeV and as
# E_p^-3 for those at 1e6 and 1e8 GeV. The cosmic rays have such spectra
# below and above their knee, the energy where their spectrum steepens.
# The energies of the ratios are those of the neutrinos. The paper's ratio
# also holds the losses of the hadrons in the atmosphere.
comptime BPP_DN = 2.5
# The fragmentation function z^alpha (1 - z)^beta is that of Kniehl et al.
# (2008, arXiv:0705.4392, eq. 2 and Table I), as
# Bhattacharya et al. (2016, eq. A.3 and Table 5) use it.
comptime BPP_ALPHA = 16.87
comptime BPP_BETA = 2.63
# The NLO cross section [microbarn] at sqrt(s) = 39.2 GeV for m_b = 4.5 GeV
# comes from Frixione et al. (1998, Table 2, MRSA').
comptime BPP_SQRT_S_REF = 39.2
comptime BPP_SIGMA_REF = 16.5e-3


def pp_bottom_sigma_bb(Ep: Float64) -> Float64:
    """The table holds the NLO curve of Bhattacharya et al. (2016, Fig. 3
    left, free proton target, central scales) at 1e4, 1e5, ..., 1e10 GeV. The
    figure cuts the curve at 1 microbarn, so the value at 1e4 GeV extends its
    first line. Below 1e4 GeV, a threshold form keeps the slope there and
    passes through the NLO value of Frixione et al. (1998, Table 2) at
    sqrt(s) = 39.2 GeV. The function covers proton energies up to
    BPP_E_TOP."""
    var tab: Array[Float64, 7] = [
        0.768,
        8.81,
        49.3,
        190.0,
        599.0,
        1651.0,
        4087.0,
    ]
    var l = c_log10(Ep)
    if l >= 4.0:
        var k = min(Int(l - 4.0), 5)
        var a = c_log10(tab[k])
        var b = c_log10(tab[k + 1])
        return c_pow(10.0, a + (b - a) * (l - 4.0 - Float64(k))) * MICROBARN
    var mp = MASS_P
    var s = 2.0 * mp * mp + 2.0 * mp * Ep
    var m_th = mp + MASS_LB + MASS_B
    var s_th = m_th * m_th
    if s <= s_th:
        return 0.0
    var s4 = 2.0 * mp * mp + 2.0 * mp * 1.0e4
    var s1 = BPP_SQRT_S_REF * BPP_SQRT_S_REF
    var slope = c_log10(tab[1] / tab[0]) * s4 / (2.0 * mp * 1.0e4)
    var u4 = s_th / s4
    var A1 = u4 / (1.0 - u4)
    var L1 = c_log(s1 / s4)
    var L2 = c_log((1.0 - s_th / s1) / (1.0 - u4))
    var a = (c_log(BPP_SIGMA_REF / tab[0]) - slope * L1) / (L2 - A1 * L1)
    var q = slope - a * A1
    return (
        tab[0]
        * MICROBARN
        * c_pow(s / s4, q)
        * c_pow((1.0 - s_th / s) / (1.0 - u4), a)
    )


def pp_bottom_shape(Ep: Float64, d: Float64) -> List[Float64]:
    return pp_quark_shape(Ep, d, CPP_MT * BPP_MASS_RATIO, BPP_DN)


def pp_bottom_fragmentation(d: Float64, nz: Int) -> List[Float64]:
    var zD = List[Float64](length=nz, fill=0.0)
    var sum = 0.0
    for k in range(1, nz):
        var z = c_exp(-Float64(k) * d)
        zD[k] = c_pow(z, 1.0 + BPP_ALPHA) * c_pow(1.0 - z, BPP_BETA)
        sum += zD[k]
    for k in range(nz):
        zD[k] /= d * sum
    return zD^


struct PPBottomInitJob(Movable):
    var P: Pointer[PPBottom, MutUntrackedOrigin]
    var sig: FPtr
    var E: FPtr
    var nh: Int
    var dlnE: Float64
    var d: Float64
    var nz: Int
    var zD: List[Float64]
    var per_inel: Float64

    def __init__(
        out self,
        P: Pointer[PPBottom, MutUntrackedOrigin],
        sig: FPtr,
        E: FPtr,
        nh: Int,
        dlnE: Float64,
        d: Float64,
        nz: Int,
        var zD: List[Float64],
        per_inel: Float64,
    ):
        self.P = P
        self.sig = sig
        self.E = E
        self.nh = nh
        self.dlnE = dlnE
        self.d = d
        self.nz = nz
        self.zD = zD^
        self.per_inel = per_inel


def pp_bottom_init_work(
    job: Pointer[PPBottomInitJob, MutUntrackedOrigin], t: Int, nt: Int
):
    """A column writes only its own entries and sig_kappa_B[j]. So the kernel
    is bitwise the same on any thread count."""
    ref J = job[]
    ref P = J.P[]
    var nh = J.nh
    var nz = J.nz
    var d = J.d
    var j = t
    while j < nh:
        var Ej = J.E[unsafe_offset=j]
        if Ej >= BPP_E_FIT:
            var sig = (
                pp_bottom_sigma_bb(Ej) if Ej
                <= BPP_E_TOP else J.per_inel * J.sig[unsafe_offset=j]
            )
            var g = pp_bottom_shape(Ej, d)
            var ng = len(g)
            for k in range(1, j + 1):
                var i = j - k
                var c = k * CPP_SUB
                var lo = max(0, c - (ng - 1))
                var hi = min(nz - 1, c)
                if lo > hi:
                    continue
                var Ei = J.E[unsafe_offset=i]
                if Ei < MASS_B:
                    continue
                var s = 0.0
                for l in range(lo, hi + 1):
                    s += J.zD[l] * g[c - l]
                var xs = sig * d * s
                P.KER_PP2B.ptr()[unsafe_offset=j * nh + i] = xs * C_LIGHT
                # The factor 2 counts a hadron and its antiparticle.
                P.sig_kappa_B[j] += 2.0 * J.dlnE * xs * Ei / Ej
        j += nt


struct PPBottom(Copyable, Movable):
    var built: Bool
    var active: Bool
    var loss: Bool
    var qB: Vec
    var KER_PP2B: MatD
    var bd_l: VecI
    var bd_w: Vec
    var bd_n: Vec
    var sig_kappa_B: Vec

    def __init__(out self):
        self.built = False
        self.active = False
        self.loss = False
        self.qB = Vec()
        self.KER_PP2B = MatD()
        self.bd_l = VecI()
        self.bd_w = Vec()
        self.bd_n = Vec()
        self.sig_kappa_B = Vec()

    def build_kernels(
        mut self,
        dat: AM3Arrays,
        sigma_inel_pipm: Vec,
        nthreads: Int,
    ):
        var nh = dat.nbins_had
        var d = dat.dlnE / Float64(CPP_SUB)
        # The 1e-9 is there for the same reason as for the charm hadrons.
        var nz = Int(CPP_LN_ZMIN / d + 1e-9) + 1
        self.KER_PP2B = MatD(nh, nh)
        self.bd_l = VecI(length=nh, fill=-1)
        self.bd_w = zeros(nh)
        self.bd_n = zeros(nh)
        var per_inel = pp_bottom_sigma_bb(BPP_E_TOP) / sigma_inel_Kafexhiu(
            BPP_E_TOP, MASS_PI
        )
        var job = PPBottomInitJob(
            Pointer(to=self).unsafe_origin_cast[MutUntrackedOrigin](),
            pd(sigma_inel_pipm),
            pd(dat.egrid_had),
            nh,
            dat.dlnE,
            d,
            nz,
            pp_bottom_fragmentation(d, nz),
            per_inel,
        )
        parallel_run[pp_bottom_init_work](job, nthreads)
        var mp = MASS_P
        var gT = pp_bottom_shape(BPP_E_FIT, d)
        var xq = 0.0
        for m in range(len(gT)):
            xq += d * c_exp(-Float64(m) * d) * gT[m]
        var zm = 0.0
        for l in range(nz):
            zm += d * c_exp(-Float64(l) * d) * job.zD[l]
        var K_B = xq * zm * BPP_E_FIT / (BPP_E_FIT - mp)
        for j in range(nh):
            var Ej = dat.egrid_had[j]
            if Ej >= BPP_E_FIT:
                continue
            var sig = pp_bottom_sigma_bb(Ej)
            if sig <= 0.0:
                continue
            var g_cm = sqrt((Ej + mp) / (2.0 * mp))
            var Eh = max(K_B * (Ej - mp), g_cm * MASS_B)
            var l: Int
            var w: Float64
            l, w = _split_bins(Eh, dat)
            if l < 0:
                continue
            self.sig_kappa_B[j] += 2.0 * sig * Eh / Ej
            self.bd_l[j] = l
            self.bd_w[j] = w
            self.bd_n[j] = sig * C_LIGHT
        self.built = True

    def clear_products(mut self, dat: AM3Arrays):
        resize_zero(self.qB, dat.nbins_had)

    def free_kernels(mut self, nh: Int):
        self.sig_kappa_B = zeros(nh)
        self.KER_PP2B = MatD()
        self.bd_l = VecI()
        self.bd_w = Vec()
        self.bd_n = Vec()
        self.built = False
        self.active = False
        self.loss = False

    def sources(mut self, rp: RunParams, dat: AM3Arrays, beam: Vec):
        var nh = dat.nbins_had
        resize_zero(self.qB, nh)
        if not self.active or self.KER_PP2B.rows != nh:
            return
        var dens = rp.pp_target_proton_density
        gemv_d(self.KER_PP2B, pd(beam), dat.dlnE * dens, pd(self.qB))
        _add_split(
            pd(self.qB), self.bd_l, self.bd_w, self.bd_n, dens, pd(beam), nh
        )
