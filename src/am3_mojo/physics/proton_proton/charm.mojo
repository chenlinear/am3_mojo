"""The charm hadrons of pp collisions follow
tests/literature_checks/charm/README.md."""

from std.math import ceil, floor, sqrt
from am3_mojo.model.arrays import AM3Arrays
from am3_mojo.model.particles import N_CHARM, charm_mass
from am3_mojo.model.runparams import RunParams
from am3_mojo.physics.proton_proton.common import (
    _add_split,
    _split_bins,
    sigma_inel_Kafexhiu,
)
from am3_mojo.utils.buffers import (
    FPtr,
    Vec,
    VecI,
    pd,
    resize_zero,
    set_scaled,
    zeros,
)
from am3_mojo.utils.constants import (
    C_LIGHT,
    FRAG_D,
    FRAG_D0,
    FRAG_DS,
    FRAG_LC,
    FRAG_PP_D,
    FRAG_PP_D0,
    FRAG_PP_DS,
    FRAG_PP_LC,
    MASS_D0,
    MASS_LC,
    MASS_P,
    MASS_PI,
    MICROBARN,
)
from am3_mojo.utils.libm import c_exp, c_log, c_log10, c_pow
from am3_mojo.utils.linalg import MatD, gemv_d
from am3_mojo.utils.parallel import parallel_run


# ------------------------------------------------------------------------------
# charm-hadron production in pp collisions
# ------------------------------------------------------------------------------
# The charm quarks have a closed form, which is a fit to the published NLO
# spectra (tests/literature_checks/charm/charm_production.py and README.md,
# "Production in pp collisions").
comptime CPP_E_FIT = 1.0e3
comptime CPP_E_TOP = 1.0e11
comptime CPP_MT = 1.66
comptime CPP_B0 = -1.2836
comptime CPP_B1 = 0.0353
comptime CPP_B2 = -0.0170
comptime CPP_N0 = 2.957
comptime CPP_N1 = 0.127
comptime CPP_L_MAX = 5.0
comptime CPP_SUB = 4
comptime CPP_LN_ZMIN = 4.6


@inline(.always)
def pp_charm_fraction(h: Int, measured_in_pp: Bool) -> Float64:
    if h == 0:
        return FRAG_PP_D if measured_in_pp else FRAG_D
    if h == 1:
        return FRAG_PP_D0 if measured_in_pp else FRAG_D0
    if h == 2:
        return FRAG_PP_DS if measured_in_pp else FRAG_DS
    return FRAG_PP_LC if measured_in_pp else FRAG_LC


@inline(.always)
def pp_charm_peterson_eps(h: Int) -> Float64:
    """The eps_h are those of the fragmentation functions of Kniehl & Kramer
    (2006, Table I, LO, c -> hadron)."""
    if h == 0:
        return 0.104
    if h == 1:
        return 0.101
    return 0.0322 if h == 2 else 0.00418


def pp_charm_sigma_cc(Ep: Float64) -> Float64:
    """The table holds the NLO values of Bhattacharya et al. (2016, Table 1,
    pp, scales m_T) at 1e2, 1e3, ..., 1e10 GeV. The function covers proton
    energies up to CPP_E_TOP."""
    var tab: Array[Float64, 9] = [
        1.51,
        38.4,
        252.0,
        858.0,
        2250.0,
        5360.0,
        12100.0,
        26700.0,
        56600.0,
    ]
    var l = c_log10(Ep)
    if l >= 2.0:
        var k = min(Int(floor(l - 2.0)), 7)
        var a = c_log10(tab[k])
        var b = c_log10(tab[k + 1])
        return c_pow(10.0, a + (b - a) * (l - 2.0 - Float64(k))) * MICROBARN
    var mp = MASS_P
    var s = 2.0 * mp * mp + 2.0 * mp * Ep
    var m_th = mp + MASS_LC + MASS_D0
    var s_th = m_th * m_th
    if s <= s_th:
        return 0.0
    var s2 = 2.0 * mp * mp + 2.0 * mp * 100.0
    var a = (
        c_log10(tab[1] / tab[0]) * (s2 - s_th) * s2 / (s_th * 2.0 * mp * 100.0)
    )
    return tab[0] * MICROBARN * c_pow((1.0 - s_th / s) / (1.0 - s_th / s2), a)


def pp_charm_shape(Ep: Float64, d: Float64) -> List[Float64]:
    return pp_quark_shape(Ep, d, CPP_MT, 0.0)


def pp_quark_shape(
    Ep: Float64, d: Float64, mT: Float64, dn: Float64
) -> List[Float64]:
    var mp = MASS_P
    var l = min(c_log10(Ep) - 6.0, CPP_L_MAX)
    var xc = mT / sqrt(2.0 * mp * mp + 2.0 * mp * Ep)
    var xc2 = xc * xc
    var x0 = c_pow(10.0, CPP_B0 + CPP_B1 * l + CPP_B2 * l * l)
    var n = CPP_N0 + CPP_N1 * l + dn
    var nm = Int(ceil(-c_log(xc2) / d))
    var g = List[Float64](length=nm, fill=0.0)
    var sum = 0.0
    for m in range(1, nm):
        var x = c_exp(-Float64(m) * d)
        if x <= xc2:
            break
        var u = xc2 / x
        g[m] = (
            c_pow(1.0 - x, n)
            / (1.0 + x / x0)
            * c_pow(1.0 - u, n)
            / (1.0 + u / x0)
        )
        sum += g[m]
    for m in range(nm):
        g[m] /= d * sum
    return g^


def pp_charm_fragmentation(
    h: Int, f_h: Float64, d: Float64, nz: Int
) -> List[Float64]:
    var eps = pp_charm_peterson_eps(h)
    var zD = List[Float64](length=nz, fill=0.0)
    var sum = 0.0
    for k in range(1, nz):
        var z = c_exp(-Float64(k) * d)
        var u = (1.0 - z) * (1.0 - z)
        var den = u + eps * z
        zD[k] = z * z * u / (den * den)
        sum += zD[k]
    for k in range(nz):
        zD[k] *= f_h / (d * sum)
    return zD^


struct PPCharmInitJob(Movable):
    var P: Pointer[PPCharm, MutUntrackedOrigin]
    var sig: FPtr
    var E: FPtr
    var nh: Int
    var dlnE: Float64
    var d: Float64
    var nz: Int
    var zD: Vec
    var per_inel: Float64

    def __init__(
        out self,
        P: Pointer[PPCharm, MutUntrackedOrigin],
        sig: FPtr,
        E: FPtr,
        nh: Int,
        dlnE: Float64,
        d: Float64,
        nz: Int,
        var zD: Vec,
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


def pp_charm_init_work(
    job: Pointer[PPCharmInitJob, MutUntrackedOrigin], t: Int, nt: Int
):
    """A column writes only its own entries and sig_kappa_C[j]. So the kernels
    are bitwise the same on any thread count."""
    ref J = job[]
    ref P = J.P[]
    var nh = J.nh
    var nz = J.nz
    var d = J.d
    var j = t
    while j < nh:
        var Ej = J.E[unsafe_offset=j]
        if Ej >= CPP_E_FIT:
            var sig = (
                pp_charm_sigma_cc(Ej) if Ej
                <= CPP_E_TOP else J.per_inel * J.sig[unsafe_offset=j]
            )
            var g = pp_charm_shape(Ej, d)
            var ng = len(g)
            for k in range(1, j + 1):
                var i = j - k
                var c = k * CPP_SUB
                var lo = max(0, c - (ng - 1))
                var hi = min(nz - 1, c)
                if lo > hi:
                    continue
                var Ei = J.E[unsafe_offset=i]
                for h in range(4):
                    if Ei < charm_mass(2 * h):
                        continue
                    var s = 0.0
                    for l in range(lo, hi + 1):
                        s += J.zD[h * nz + l] * g[c - l]
                    var xs = sig * d * s
                    P.KER_PP2C[h].ptr()[unsafe_offset=j * nh + i] = xs * C_LIGHT
                    # The factor 2 counts a hadron and its antiparticle.
                    P.sig_kappa_C[j] += 2.0 * J.dlnE * xs * Ei / Ej
        j += nt


struct PPCharm(Copyable, Movable):
    var built: Bool
    var active: Bool
    var loss: Bool
    var pp_fractions: Bool
    var qC: List[Vec]
    var KER_PP2C: List[MatD]
    var cd_l: List[VecI]
    var cd_w: List[Vec]
    var cd_n: List[Vec]
    var sig_kappa_C: Vec

    def __init__(out self):
        self.built = False
        self.active = False
        self.loss = False
        self.pp_fractions = False
        self.qC = List[Vec]()
        for _ in range(N_CHARM):
            self.qC.append(Vec())
        self.KER_PP2C = List[MatD]()
        self.cd_l = List[VecI]()
        self.cd_w = List[Vec]()
        self.cd_n = List[Vec]()
        for _ in range(4):
            self.KER_PP2C.append(MatD())
            self.cd_l.append(VecI())
            self.cd_w.append(Vec())
            self.cd_n.append(Vec())
        self.sig_kappa_C = Vec()

    def clear_products(mut self, dat: AM3Arrays):
        for s in range(N_CHARM):
            resize_zero(self.qC[s], dat.nbins_had)

    def free_kernels(mut self, nh: Int):
        self.sig_kappa_C = zeros(nh)
        for h in range(4):
            self.KER_PP2C[h] = MatD()
            self.cd_l[h] = VecI()
            self.cd_w[h] = Vec()
            self.cd_n[h] = Vec()
        self.built = False
        self.active = False
        self.loss = False

    def build_kernels(
        mut self,
        dat: AM3Arrays,
        sigma_inel_pipm: Vec,
        pp_fractions: Bool,
        nthreads: Int,
    ):
        """Below CPP_E_FIT, the delta-functional approximation puts the hadrons
        h of a collision at max(K_h T_p, gamma_cm m_h). At CPP_E_FIT, the floor
        gamma_cm m_h takes over for D+ and D0, whose mean energy rises there
        by 4.1 % and 3.4 %."""
        self.pp_fractions = pp_fractions
        var nh = dat.nbins_had
        var d = dat.dlnE / Float64(CPP_SUB)
        # 4.6 / 0.025 is 183.99999999999997. Without the 1e-9, the
        # fragmentation ends one point above z = 0.01.
        var nz = Int(CPP_LN_ZMIN / d + 1e-9) + 1
        var zD = zeros(4 * nz)
        for h in range(4):
            var f_h = pp_charm_fraction(h, pp_fractions)
            var zh = pp_charm_fragmentation(h, f_h, d, nz)
            for l in range(nz):
                zD[h * nz + l] = zh[l]
            self.KER_PP2C[h] = MatD(nh, nh)
            self.cd_l[h] = VecI(length=nh, fill=-1)
            self.cd_w[h] = zeros(nh)
            self.cd_n[h] = zeros(nh)
        var per_inel = pp_charm_sigma_cc(CPP_E_TOP) / sigma_inel_Kafexhiu(
            CPP_E_TOP, MASS_PI
        )
        var job = PPCharmInitJob(
            Pointer(to=self).unsafe_origin_cast[MutUntrackedOrigin](),
            pd(sigma_inel_pipm),
            pd(dat.egrid_had),
            nh,
            dat.dlnE,
            d,
            nz,
            zD^,
            per_inel,
        )
        parallel_run[pp_charm_init_work](job, nthreads)
        var mp = MASS_P
        var gT = pp_charm_shape(CPP_E_FIT, d)
        var xq = 0.0
        for m in range(len(gT)):
            xq += d * c_exp(-Float64(m) * d) * gT[m]
        for h in range(4):
            var f_h = pp_charm_fraction(h, pp_fractions)
            var zm = 0.0
            for l in range(nz):
                zm += d * c_exp(-Float64(l) * d) * job.zD[h * nz + l]
            zm /= f_h
            var K_h = xq * zm * CPP_E_FIT / (CPP_E_FIT - mp)
            for j in range(nh):
                var Ej = dat.egrid_had[j]
                if Ej >= CPP_E_FIT:
                    continue
                var sig = pp_charm_sigma_cc(Ej)
                if sig <= 0.0:
                    continue
                var g_cm = sqrt((Ej + mp) / (2.0 * mp))
                var Eh = max(K_h * (Ej - mp), g_cm * charm_mass(2 * h))
                var l: Int
                var w: Float64
                l, w = _split_bins(Eh, dat)
                if l < 0:
                    continue
                var nhad = f_h * sig
                self.sig_kappa_C[j] += 2.0 * nhad * Eh / Ej
                self.cd_l[h][j] = l
                self.cd_w[h][j] = w
                self.cd_n[h][j] = nhad * C_LIGHT
        self.built = True

    def source(mut self, rp: RunParams, dat: AM3Arrays, beam: Vec, h: Int):
        """A hadron and its antiparticle have the same source."""
        var nh = dat.nbins_had
        var s = 2 * h
        resize_zero(self.qC[s], nh)
        resize_zero(self.qC[s + 1], nh)
        if not self.active or self.KER_PP2C[0].rows != nh:
            return
        var dens = rp.pp_target_proton_density
        gemv_d(self.KER_PP2C[h], pd(beam), dat.dlnE * dens, pd(self.qC[s]))
        _add_split(
            pd(self.qC[s]),
            self.cd_l[h],
            self.cd_w[h],
            self.cd_n[h],
            dens,
            pd(beam),
            nh,
        )
        set_scaled(pd(self.qC[s + 1]), pd(self.qC[s]), nh)
