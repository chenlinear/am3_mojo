"""The kaons of pp collisions follow tests/literature_checks/kaons/README.md."""

from std.builtin.globals import global_constant
from std.math import sqrt
from am3_mojo.model.arrays import AM3Arrays
from am3_mojo.model.particles import (
    KL,
    KM,
    KP,
    KS,
    N_KAON,
    kaon_mass,
)
from am3_mojo.model.runparams import RunParams
from am3_mojo.physics.proton_proton.common import _add_split, _split_bins
from am3_mojo.physics.proton_proton.pions import pp_pion_F
from am3_mojo.utils.buffers import FPtr, Vec, VecI, pd, resize_zero, zeros
from am3_mojo.utils.constants import (
    C_LIGHT,
    LN10,
    MASS_K,
    MASS_K0,
    MASS_P,
    MASS_PI0,
)
from am3_mojo.utils.libm import c_exp, c_log, c_pow
from am3_mojo.utils.linalg import MatD, gemv_d
from am3_mojo.utils.parallel import parallel_run


# ------------------------------------------------------------------------------
# kaon production in pp collisions
# ------------------------------------------------------------------------------
# The kaon spectrum has three ranges of E_p
# (tests/literature_checks/kaons/README.md, "Production in pp collisions"):
#   * For KPW_E_MIN <= E_p <= KPW_E_MAX, the code uses eqs. 16-18 with
#     Table 3 of Koers, Pe'er & Wijers (2006, arXiv:hep-ph/0611219). Table 3
#     is for PYTHIA 6.324, fitted for 1e3 - 1e6 GeV and checked against kaon
#     data down to sqrt(s) = 14 GeV (E_p ~ 100 GeV).
#   * For E_p > KPW_E_MAX, the code uses an am3_mojo extension, which is not
#     from a publication. It is the kaon/pion ratio of the fit at
#     E_p = KPW_E_MAX, kept at fixed x, times AM3's pions (Kelner et al.
#     2006). The ratio is nearly independent of E_p in the fit range.
#   * For E_p < KPW_E_MIN, the code uses an am3_mojo extension. It is a
#     delta-functional approximation like that of Kelner et al. for pions
#     (2006, eq. 77), with kaon multiplicities fitted to the NA49 compilation
#     (Anticic et al. 2010, Table 11).
comptime KPW_E_MIN = 100.0
comptime KPW_FIT_E_MIN = 1.0e3  # GeV: the fit range of Koers et al. begins here
comptime KPW_E_MAX = 1.0e6
comptime KPW_X_MIN = 1.0e-4

# The table is Table 3 of Koers et al. (2006): p00 p01 p10 p11 p20 p21 p30 p40
# p50 p60 p70 p80 for K+, K-, K0, anti-K0 and pi0.
comptime _KPW_K = 0
comptime _KPW_KBAR = 1
comptime _KPW_K0 = 2
comptime _KPW_K0BAR = 3
comptime _KPW_PI0 = 4
comptime _KPW: Array[Float64, 60] = [
    -1.23,
    0.0657,
    -0.147,
    0.0161,
    -0.00411,
    0.493,
    -0.989,
    -0.345,
    0.777,
    -0.235,
    42.7,
    12.0,
    -1.46,
    0.101,
    -0.109,
    0.00865,
    -0.0577,
    0.491,
    -1.22,
    -0.164,
    1.04,
    -0.279,
    18.6,
    4.23,
    -1.29,
    0.0690,
    -0.142,
    0.0154,
    -0.00717,
    0.493,
    -1.03,
    -0.294,
    0.839,
    -0.272,
    33.8,
    10.1,
    -1.50,
    0.101,
    -0.118,
    0.0101,
    -0.0567,
    0.491,
    -1.25,
    -0.169,
    1.05,
    -0.272,
    21.2,
    4.07,
    -0.456,
    0.0950,
    -0.142,
    0.0135,
    -0.457,
    0.494,
    -1.49,
    -0.981,
    1.01,
    0.723,
    22.1,
    8.53,
]


@inline(.always)
def _kpw(sp: Int, k: Int) -> Float64:
    return global_constant[_KPW]()[sp * 12 + k]


@inline(.always)
def _log10(x: Float64) -> Float64:
    return c_log(x) / LN10


@inline(.always)
def _pow10(x: Float64) -> Float64:
    return c_exp(LN10 * x)


@inline(.always)
def _tanh_pos(x: Float64) -> Float64:
    var t = c_exp(-2.0 * x)
    return (1.0 - t) / (1.0 + t)


@inline(.always)
def kpw_mass(sp: Int) -> Float64:
    if sp == _KPW_PI0:
        return MASS_PI0
    return MASS_K if sp <= _KPW_KBAR else MASS_K0


def kpw_n(sp: Int, eps: Float64, Ep: Float64) -> Float64:
    """The spectrum is that of Koers et al. (2006, eqs. 16-18), where
    log = log10."""
    var m = kpw_mass(sp)
    if eps <= m or eps >= Ep:
        return 0.0
    var lE = _log10(Ep)
    var le = _log10(eps)
    var p0 = _kpw(sp, 0) + _kpw(sp, 1) * lE
    var p1 = _kpw(sp, 2) + _kpw(sp, 3) * lE
    var p2 = _kpw(sp, 4) + _kpw(sp, 5) * lE
    var p4 = _kpw(sp, 7) - p2
    var p6 = _kpw(sp, 9) + p2
    var n0 = 1.21 * _pow10(p0 + p1 * p2 * p2)
    var alpha = _pow10(p1 * (le - 2.0 * p2) * le)
    var e3 = _pow10(p2 + p4)
    var e5 = _pow10(p2 + p6)
    var beta = _pow10(-c_pow(eps / e3, _kpw(sp, 6))) * _pow10(
        -c_pow(eps / e5, _kpw(sp, 8))
    )
    var g1 = _tanh_pos(_kpw(sp, 10) * _log10(eps / m))
    var g2 = _tanh_pos(_kpw(sp, 11) * _log10(Ep / eps))
    return n0 / eps * alpha * beta * g1 * g2


def kpw_rho_s() -> Array[Float64, 4]:
    """rho of _kpw_F at the kaon energy KPW_X_MIN KPW_E_MAX depends on neither x
    nor E_p, so a kernel build computes it once."""
    var es = KPW_X_MIN * KPW_E_MAX
    var r: Array[Float64, 4] = [0.0, 0.0, 0.0, 0.0]
    for sp in range(4):
        r[sp] = kpw_n(sp, es, KPW_E_MAX) / kpw_n(_KPW_PI0, es, KPW_E_MAX)
    return r^


def _kpw_F(
    sp: Int, x: Float64, Ep: Float64, model: Int, rho_s: Float64
) -> Float64:
    """Below KPW_X_MIN, the kaon/pion ratio follows the K/pi0 ratio
    rho(eps) = n_K / n_pi0 of Koers et al. at KPW_E_MAX (eps is the kaon
    energy). The ratio rho holds the kaon mass threshold."""
    if x <= 0.0 or x >= 1.0:
        return 0.0
    if Ep <= KPW_E_MAX:
        return Ep * kpw_n(sp, x * Ep, Ep)
    var xs = max(x, KPW_X_MIN)
    var phi_star = pp_pion_F(xs, KPW_E_MAX, model)
    if phi_star <= 0.0:
        return 0.0
    var ratio = KPW_E_MAX * kpw_n(sp, xs * KPW_E_MAX, KPW_E_MAX) / phi_star
    if x < KPW_X_MIN:
        var e2 = min(x * Ep, KPW_X_MIN * KPW_E_MAX)
        var n_pi = kpw_n(_KPW_PI0, e2, KPW_E_MAX)
        if n_pi <= 0.0:
            return 0.0
        var rho = kpw_n(sp, e2, KPW_E_MAX) / n_pi
        ratio *= rho / rho_s
    return ratio * pp_pion_F(x, Ep, model)


def pp_kaon_F(
    s: Int, x: Float64, Ep: Float64, model: Int, rho_s: Array[Float64, 4]
) -> Float64:
    """pp_kaon_F applies for E_p >= KPW_E_MIN, with rho_s of kpw_rho_s(). A K0
    or anti-K0 is half K0_S and half K0_L."""
    if s == KP:
        return _kpw_F(_KPW_K, x, Ep, model, rho_s[_KPW_K])
    if s == KM:
        return _kpw_F(_KPW_KBAR, x, Ep, model, rho_s[_KPW_KBAR])
    return 0.5 * (
        _kpw_F(_KPW_K0, x, Ep, model, rho_s[_KPW_K0])
        + _kpw_F(_KPW_K0BAR, x, Ep, model, rho_s[_KPW_K0BAR])
    )


def pp_kaon_moments(s: Int, Ep: Float64, model: Int) -> Tuple[Float64, Float64]:
    comptime N = 4000
    var rho_s = kpw_rho_s()
    var lx0 = c_log(MASS_K / Ep)
    var h = -lx0 / Float64(N)
    var n = 0.0
    var e = 0.0
    for k in range(N + 1):
        var x = c_exp(lx0 + Float64(k) * h)
        var w = h * (0.5 if (k == 0 or k == N) else 1.0)
        var f = pp_kaon_F(s, x, Ep, model, rho_s) * x
        n += w * f
        e += w * f * x
    return (n, e)


def pp_kaon_fade(c_t: Float64, Ep: Float64) -> Float64:
    """With this factor, the kaons per collision are continuous at KPW_E_MIN,
    and they are those of Koers et al. in their own fit range
    (tests/literature_checks/kaons/README.md, "The kaon spectra")."""
    if Ep >= KPW_FIT_E_MIN:
        return 1.0
    var w = c_log(Ep / KPW_E_MIN) / c_log(KPW_FIT_E_MIN / KPW_E_MIN)
    return c_t + (1.0 - c_t) * w


@inline(.always)
def pp_kaon_sqrt_s_th(s: Int) -> Float64:
    """The thresholds [GeV] are those of p p -> p Lambda K+ (K+),
    p p -> p p K+ K- (K-) and p p -> p Sigma+ K0 (the neutral kaons)."""
    if s == KP:
        return 2.548
    return 2.864 if s == KM else 2.625


def pp_kaon_mult_fit(s: Int, Ep: Float64) -> Float64:
    """This am3_mojo fit is to the kaon multiplicities per inelastic pp
    collision of the NA49 compilation (Anticic et al. 2010, Table 11). The
    second term grows like the phase space of p p -> p Lambda K+ from the
    threshold. It follows the two points of the table at sqrt(s) = 2.9 GeV and
    fades with energy
    (tests/literature_checks/kaons/README.md, "The kaon spectra"). For the
    neutral kaons, the fit is to <K0_S> = (K0 + anti-K0) / 2."""
    var A: Float64
    var a: Float64
    var b: Float64
    var C = 0.0
    var d = 0.0
    if s == KP:
        A = 0.1132
        a = 4.099
        b = 0.2244
        C = 0.3354
        d = 5.29
    elif s == KM:
        A = 0.0476
        a = 6.175
        b = 0.3324
    else:
        A = 0.02128
        a = 2.115
        b = 0.5398
    var mp = MASS_P
    var ss = 2.0 * mp * mp + 2.0 * mp * Ep
    var th = pp_kaon_sqrt_s_th(s)
    var st = th * th
    if ss <= st:
        return 0.0
    var x = 1.0 - st / ss
    var n = A * c_pow(x, a) * c_pow(ss / st, b)
    if C > 0.0:
        n += C * x * x * c_pow(st / ss, d)
    return n


struct PPKaonInitJob(Movable):
    var P: Pointer[PPKaons, MutUntrackedOrigin]
    var sig: FPtr
    var E: FPtr
    var nh: Int
    var dlnE: Float64
    var model: Int
    var c_t: Array[Float64, KL]
    var rho_s: Array[Float64, 4]

    def __init__(
        out self,
        P: Pointer[PPKaons, MutUntrackedOrigin],
        sig: FPtr,
        E: FPtr,
        nh: Int,
        dlnE: Float64,
        model: Int,
    ):
        self.P = P
        self.sig = sig
        self.E = E
        self.nh = nh
        self.dlnE = dlnE
        self.model = model
        self.c_t = [1.0, 1.0, 1.0]
        self.rho_s = kpw_rho_s()


def pp_kaon_init_work(
    job: Pointer[PPKaonInitJob, MutUntrackedOrigin], t: Int, nt: Int
):
    """A column writes only its own entries and kappa_K[j], with the species in
    the order of a serial build. So the result is bitwise the same on any
    thread count. The work adds the K0_S terms to kappa_K a second time for
    the K0_L, in the order of a K0_L loop of their own. kappa_K takes the
    kaons from hadron bin 2 on, which the solver keeps
    (PPKaons.build_kernels)."""
    ref J = job[]
    ref P = J.P[]
    var nh = J.nh
    var E = J.E
    var dlnE = J.dlnE
    var model = J.model
    var rho_s = J.rho_s.copy()
    var terms = zeros(nh)
    var j = t
    while j < nh:
        var Ej = E[unsafe_offset=j]
        if Ej >= KPW_E_MIN:
            var sig = J.sig[unsafe_offset=j]
            var kappa = 0.0
            for s in range(KL):
                var K = P.KER_PP2K[s].ptr().unsafe_offset(j * nh)
                var c = pp_kaon_fade(J.c_t[s], Ej)
                for i in range(j):
                    var Ei = E[unsafe_offset=i]
                    var F = c * pp_kaon_F(s, Ei / Ej, Ej, model, rho_s)
                    K[unsafe_offset=i] = F * Ei / Ej * C_LIGHT * sig
                    # The terms are the fraction of E_p in the kaons of the
                    # kernel, because AM3 applies the pp loss as dE/dt = A E.
                    terms[i] = dlnE * F * Ei * Ei / Ej / Ej
                for i in range(2, j):
                    kappa += terms[i]
                if s == KS:
                    for i in range(2, j):
                        kappa += terms[i]
            P.kappa_K[j] += kappa
        j += nt


struct PPKaons(Copyable, Movable):
    var built: Bool
    var active: Bool
    var loss: Bool
    var qK: List[Vec]
    var KER_PP2K: List[MatD]
    var kd_l: List[VecI]
    var kd_w: List[Vec]
    var kd_n: List[Vec]
    # AM3's kappa_prot_* are fractions of T_p (as in its C++ code). kappa_K is a
    # fraction of E_p, so that the protons lose exactly the energy of the kaon
    # source.
    var kappa_K: Vec

    def __init__(out self):
        self.built = False
        self.active = False
        self.loss = False
        self.qK = List[Vec]()
        self.KER_PP2K = List[MatD]()
        self.kd_l = List[VecI]()
        self.kd_w = List[Vec]()
        self.kd_n = List[Vec]()
        for _ in range(N_KAON):
            self.qK.append(Vec())
        # Only the K+, K- and K0_S have kernels, because the K0_L take the
        # source of the K0_S (build_kernels).
        for _ in range(KL):
            self.KER_PP2K.append(MatD())
            self.kd_l.append(VecI())
            self.kd_w.append(Vec())
            self.kd_n.append(Vec())
        self.kappa_K = Vec()

    def clear_products(mut self, dat: AM3Arrays):
        for s in range(N_KAON):
            resize_zero(self.qK[s], dat.nbins_had)

    def free_kernels(mut self, nh: Int):
        self.kappa_K = zeros(nh)
        for s in range(KL):
            self.KER_PP2K[s] = MatD()
            self.kd_l[s] = VecI()
            self.kd_w[s] = Vec()
            self.kd_n[s] = Vec()
        self.built = False
        self.active = False
        self.loss = False

    def build_kernels(
        mut self,
        dat: AM3Arrays,
        model: Int,
        sigma_inel_pipm: Vec,
        nthreads: Int,
    ):
        """The factor (E_i/E_j) comes from AM3's densities, which are per ln E.
        The solver empties hadron bins 0 and 1 (below 1.16 GeV) after every
        step. So kappa_K sums the kaons from bin 2 on, and the protons lose the
        energy of the kaons that the solver keeps. As a result, protons below
        about 9 GeV lose no energy to kaons. pp_kaon_F gives the K0_L the
        spectra of the K0_S. So the function builds only the K0_S kernels, and
        kappa_K counts them twice."""
        var nh = dat.nbins_had
        # The kaons follow Koers et al. from 100 GeV on, whatever the transition
        # energy of the pions. The multiplicity fit below covers only
        # sqrt(s) <= 63 GeV.
        var Et = KPW_E_MIN
        var mp = MASS_P
        var job = PPKaonInitJob(
            Pointer(to=self).unsafe_origin_cast[MutUntrackedOrigin](),
            pd(sigma_inel_pipm),
            pd(dat.egrid_had),
            nh,
            dat.dlnE,
            model,
        )
        var moments = List[Tuple[Float64, Float64]]()
        for s in range(KL):
            self.KER_PP2K[s] = MatD(nh, nh)
            self.kd_l[s] = VecI(length=nh, fill=-1)
            self.kd_w[s] = zeros(nh)
            self.kd_n[s] = zeros(nh)
            moments.append(pp_kaon_moments(s, Et, model))
            var nt = moments[s][0]
            job.c_t[s] = pp_kaon_mult_fit(s, Et) / nt if nt > 0.0 else 1.0
        parallel_run[pp_kaon_init_work](job, nthreads)
        for s in range(KL):
            var nt = moments[s][0]
            var et = moments[s][1]
            if nt <= 0.0:
                continue
            var K_s = et * Et / nt / (Et - mp)
            for j in range(nh):
                var Ej = dat.egrid_had[j]
                if Ej >= Et:
                    continue
                var nj = pp_kaon_mult_fit(s, Ej)
                if nj <= 0.0:
                    continue
                var Tj = Ej - mp
                var g_cm = sqrt((Ej + mp) / (2.0 * mp))
                var mK = kaon_mass(s)
                var EK = max(K_s * Tj, g_cm * mK)
                var l: Int
                var w: Float64
                l, w = _split_bins(EK, dat)
                if l < 0:
                    continue
                var kept = EK if l >= 2 else (
                    w * dat.egrid_had[2] if l == 1 else 0.0
                )
                self.kappa_K[j] += nj * kept / Ej
                if s == KS:
                    self.kappa_K[j] += nj * kept / Ej
                self.kd_l[s][j] = l
                self.kd_w[s][j] = w
                self.kd_n[s][j] = nj * C_LIGHT * sigma_inel_pipm[j]
        self.built = True

    def sources(mut self, rp: RunParams, dat: AM3Arrays, beam: Vec):
        var nh = dat.nbins_had
        var dens = rp.pp_target_proton_density
        for s in range(KL):
            resize_zero(self.qK[s], nh)
            if not self.active or self.KER_PP2K[s].rows != nh:
                continue
            gemv_d(
                self.KER_PP2K[s],
                pd(beam),
                dat.dlnE * dens,
                pd(self.qK[s]),
            )
            _add_split(
                pd(self.qK[s]),
                self.kd_l[s],
                self.kd_w[s],
                self.kd_n[s],
                dens,
                pd(beam),
                nh,
            )
        resize_zero(self.qK[KL], nh)
        # The copy goes through pointers, because copy_into cannot take two
        # elements of qK.
        var ks = pd(self.qK[KS])
        var kl = pd(self.qK[KL])
        for i in range(nh):
            kl[unsafe_offset=i] = ks[unsafe_offset=i]
