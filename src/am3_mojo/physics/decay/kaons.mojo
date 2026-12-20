"""The decays of the kaons K+-, K0_S and K0_L
(tests/literature_checks/kaons/README.md, "Decays").

The modes are every non-radiative mode with a branching ratio above 0.1 %
(PDG 2026). The smaller K0_S semileptonic and K0_L -> pi0 pi0 modes come in
addition (BR_*, kaon_decay_terms)."""

from std.math import floor
from am3_mojo.model.arrays import AM3Arrays
from am3_mojo.model.decay_particles import (
    N_KPROD,
    PR_EM,
    PR_EP,
    PR_MUML,
    PR_MUMR,
    PR_MUPL,
    PR_MUPR,
    PR_NUE,
    PR_NUEB,
    PR_NUM,
    PR_NUMB,
    PR_PI0,
    PR_PIM,
    PR_PIP,
    kaon_product_conjugate,
    kaon_product_grid,
)
from am3_mojo.model.particles import (
    KL,
    KM,
    KP,
    KS,
    N_CHARM_ORIGINS,
    N_KAON,
    kaon_lifetime,
    kaon_mass,
)
from am3_mojo.physics.decay.common import (
    GLRules,
    N_DALITZ,
    N_REST,
    _bin_node,
    _bins_to_table,
    _dalitz_line,
    _emax,
    l3_density,
)
from am3_mojo.physics.decay.products import DecayProducts, decay_rates
from am3_mojo.utils.buffers import FPtr, Vec, pd, zeros
from am3_mojo.utils.constants import (
    MASS_E,
    MASS_K,
    MASS_K0,
    MASS_MU,
    MASS_PI,
    MASS_PI0,
)
from am3_mojo.utils.libm import c_exp, c_log

comptime _TWO_BODY = 0
comptime _K3PI = 1
comptime _KL3 = 2


struct KDecayMode(Copyable, Movable):
    """K -> 3 pi has the Dalitz-plot expansion of PDG. There, products 0 and 1
    must be the even pions and product 2 the odd pion. K_l3 has the V-A matrix
    element, and its products must be in the order pi, l+, nu."""

    var kind: Int
    var M: Float64
    var m0: Float64
    var m1: Float64
    var m2: Float64
    var P0: Float64
    var g: Float64
    var h: Float64
    var k: Float64
    var sym3: Bool
    var l1: Float64
    var l2: Float64
    var l0: Float64
    var norm: Float64

    def __init__(
        out self,
        kind: Int,
        M: Float64,
        m0: Float64,
        m1: Float64,
        m2: Float64,
        P0: Float64 = 0.0,
        g: Float64 = 0.0,
        h: Float64 = 0.0,
        k: Float64 = 0.0,
        sym3: Bool = False,
        l1: Float64 = 0.0,
        l2: Float64 = 0.0,
        l0: Float64 = 0.0,
    ):
        self.kind = kind
        self.M = M
        self.m0 = m0
        self.m1 = m1
        self.m2 = m2
        self.P0 = P0
        self.g = g
        self.h = h
        self.k = k
        self.sym3 = sym3
        self.l1 = l1
        self.l2 = l2
        self.l0 = l0
        self.norm = 1.0

    @inline(.always)
    def mass(self, i: Int) -> Float64:
        if i == 0:
            return self.m0
        return self.m1 if i == 1 else self.m2

    def _k3pi(self, E0: Float64, E1: Float64, E2: Float64) -> Float64:
        var M2 = self.M * self.M
        var mp2 = MASS_PI * MASS_PI
        var s0 = (
            M2 + self.m0 * self.m0 + self.m1 * self.m1 + self.m2 * self.m2
        ) / 3.0
        var s1 = M2 + self.m0 * self.m0 - 2.0 * self.M * E0
        var s2 = M2 + self.m1 * self.m1 - 2.0 * self.M * E1
        var s3 = M2 + self.m2 * self.m2 - 2.0 * self.M * E2
        var u = (s3 - s0) / mp2
        var v = (s2 - s1) / mp2
        if self.sym3:
            return 1.0 + self.h * (u * u + v * v / 3.0)
        return 1.0 + self.g * u + self.h * u * u + self.k * v * v

    def _kl3(self, Epi: Float64, El: Float64, pol: Bool) -> Float64:
        var M = self.M
        var mpi = self.m0
        var t = M * M + mpi * mpi - 2.0 * M * Epi
        var mp2 = MASS_PI * MASS_PI
        var Fp = 1.0 + self.l1 * t / mp2 + 0.5 * self.l2 * (t / mp2) * (t / mp2)
        var Fm = (
            (self.l0 - self.l1) / mp2 - 0.5 * self.l2 * t / (mp2 * mp2)
        ) * (M * M - mpi * mpi)
        return l3_density(M, mpi, self.m1, Epi, El, Fp, Fm, pol)

    def density(
        self, E0: Float64, E1: Float64, E2: Float64, pol: Bool
    ) -> Float64:
        if self.kind == _KL3:
            return self._kl3(E0, E1, pol)
        return self._k3pi(E0, E1, E2)

    def emax(self, i: Int) -> Float64:
        var j = 1 if i == 0 else 0
        var k = 1 if i == 2 else 2
        return _emax(self.M, self.mass(i), self.mass(j) + self.mass(k))

    def energy_density(
        self, i: Int, E: Float64, pol: Bool, gl: GLRules
    ) -> Float64:
        var j = 1 if i == 0 else 0
        var k = 1 if i == 2 else 2
        var M = self.M
        var lo: Float64
        var hi: Float64
        lo, hi = _dalitz_line(M, self.mass(i), self.mass(j), self.mass(k), E)
        var s = 0.0
        var Es: Array[Float64, 3] = [0.0, 0.0, 0.0]
        for n in range(N_DALITZ):
            var Ej = 0.5 * (hi - lo) * gl.xi[n] + 0.5 * (hi + lo)
            Es[i] = E
            Es[j] = Ej
            Es[k] = M - E - Ej
            s += (
                self.density(Es[0], Es[1], Es[2], pol)
                * 0.5
                * (hi - lo)
                * gl.wi[n]
            )
        return s / self.norm

    def normalise(mut self, gl: GLRules):
        if self.kind == _TWO_BODY:
            return
        self.norm = 1.0
        var Emax = self.emax(0)
        var s = 0.0
        for n in range(N_REST):
            var E: Float64
            var w: Float64
            E, w = gl.rest_node(n, self.m0, Emax)
            s += self.energy_density(0, E, False, gl) * w
        self.norm = s


# The branching ratios are from PDG 2026 (F. Takahashi et al., Int. J. Mod.
# Phys. A 41, 2630011). They are the OUR FIT values of the BRANCHING RATIOS of
# its Particle Listings (pdg.lbl.gov/2026/listings). Each comment gives the
# listing, its printed page and PDG's name Gamma_i/Gamma of the mode.
comptime BR_K_MUNU = 0.6356  # K+- listing, p. 12, Gamma_2
comptime BR_K_PIPI0 = 0.2067  # K+- listing, p. 16, Gamma_10
comptime BR_K_3PI = 0.05583  # K+- listing, p. 17, Gamma_12
comptime BR_K_E3 = 0.0507  # K+- listing, p. 12, Gamma_3
comptime BR_K_MU3 = 0.03352  # K+- listing, p. 13, Gamma_4
comptime BR_K_PIPI0PI0 = 0.01760  # K+- listing, p. 17, Gamma_11
comptime BR_KS_PIPI = 0.6920  # K0_S listing, p. 4, Gamma_2
comptime BR_KS_PI0PI0 = 0.3069  # K0_S listing, p. 4, Gamma_1
comptime BR_KS_E3 = 7.14e-4  # both charge states: K0_S listing, p. 7, Gamma_9
comptime BR_KS_MU3 = 4.56e-4  # K0_S listing, p. 7, Gamma_10
comptime BR_KL_E3 = 0.4055  # K0_L listing, p. 6, Gamma_1
comptime BR_KL_MU3 = 0.2704  # K0_L listing, p. 6, Gamma_2
comptime BR_KL_3PI0 = 0.1952  # K0_L listing, p. 8, Gamma_6
comptime BR_KL_PIPIPI0 = 0.1254  # K0_L listing, p. 9, Gamma_7
comptime BR_KL_PIPI = 1.967e-3  # K0_L listing, p. 9, Gamma_8
comptime BR_KL_PI0PI0 = 8.64e-4  # K0_L listing, p. 11, Gamma_9
# The K_L charge asymmetries [G(pi- l+ nu) - G(pi+ l- nu-bar)] / sum are from
# PDG 2026, K0_L listing: A_L(e) = 0.334 +- 0.007 % (p. 35) and
# A_L(mu) = 0.304 +- 0.025 % (p. 34), OUR AVERAGE.
comptime AL_E = 0.00334
comptime AL_MU = 0.00304

# These indices must match the order of the list of kaon_decay_modes.
comptime _M_KMUNU = 0
comptime _M_KPIPI0 = 1
comptime _M_K0PIPI = 2
comptime _M_K0PI0PI0 = 3
comptime _M_KE3 = 4
comptime _M_KMU3 = 5
comptime _M_K0E3 = 6
comptime _M_K0MU3 = 7
comptime _M_K3PI = 8
comptime _M_KPIPI0PI0 = 9
comptime _M_KLPIPIPI0 = 10
comptime _M_KL3PI0 = 11


def kaon_decay_modes(gl: GLRules) -> List[KDecayMode]:
    """The K_l3 form factors and the K -> 3 pi Dalitz slopes are from PDG 2026.
    The form factors are PDG's fits that assume mu-e universality. The K0 fit
    has a quadratic f+ and a linear f0. The K+- fit has a linear f+ and f0,
    because PDG has no K+- quadratic fit with universality."""
    var mK = MASS_K
    var mK0 = MASS_K0
    var mpi = MASS_PI
    var mpi0 = MASS_PI0
    var md: List[KDecayMode] = [
        KDecayMode(_TWO_BODY, mK, MASS_MU, 0.0, 0.0, P0=-1.0),
        KDecayMode(_TWO_BODY, mK, mpi, mpi0, 0.0),
        KDecayMode(_TWO_BODY, mK0, mpi, mpi, 0.0),
        KDecayMode(_TWO_BODY, mK0, mpi0, mpi0, 0.0),
        # K+- l3: PDG 2026, K+- listing, OUR FIT assuming mu-e universality,
        # linear f+: lambda_+ = (2.959 +- 0.025) x 10^-2 (p. 38) and
        # lambda_0 = (1.76 +- 0.25) x 10^-2 (p. 39)
        KDecayMode(_KL3, mK, mpi0, MASS_E, 0.0, l1=0.02959, l2=0.0, l0=0.0176),
        KDecayMode(_KL3, mK, mpi0, MASS_MU, 0.0, l1=0.02959, l2=0.0, l0=0.0176),
        # K0 l3: PDG 2026, K0_L listing, OUR FIT assuming mu-e universality,
        # quadratic f+: lambda'_+ = (2.40 +- 0.12) x 10^-2 (p. 25),
        # lambda''_+ = (0.20 +- 0.05) x 10^-2 (p. 26),
        # lambda_0 = (1.16 +- 0.09) x 10^-2 (p. 27)
        KDecayMode(
            _KL3, mK0, mpi, MASS_E, 0.0, l1=0.0240, l2=0.0020, l0=0.0116
        ),
        KDecayMode(
            _KL3, mK0, mpi, MASS_MU, 0.0, l1=0.0240, l2=0.0020, l0=0.0116
        ),
        # Dalitz-plot coefficients, PDG 2026. K+- -> pi+- pi+ pi-, K+- listing
        # (BATLEY 07B): g = -0.21134 +- 0.00017 and
        # h = (1.848 +- 0.040) x 10^-2 (p. 33), k = (-4.63 +- 0.14) x 10^-3
        # (p. 34)
        KDecayMode(_K3PI, mK, mpi, mpi, mpi, g=-0.21134, h=0.01848, k=-0.00463),
        # K+- -> pi+- pi0 pi0, K+- listing, OUR AVERAGE: g = 0.626 +- 0.007
        # (p. 34), h = 0.052 +- 0.008 and k = 0.0054 +- 0.0035 (p. 35)
        KDecayMode(_K3PI, mK, mpi0, mpi0, mpi, g=0.626, h=0.052, k=0.0054),
        # K0_L -> pi+ pi- pi0, K0_L listing, OUR AVERAGE: g = 0.678 +- 0.008
        # (p. 21), h = 0.076 +- 0.006 and k = 0.0099 +- 0.0015 (p. 22)
        KDecayMode(_K3PI, mK0, mpi, mpi, mpi0, g=0.678, h=0.076, k=0.0099),
        # K0_L -> 3 pi0, K0_L listing, p. 22 (ABOUZAID 08A):
        # h = (0.59 +- 0.20 +- 1.16) x 10^-3
        KDecayMode(_K3PI, mK0, mpi0, mpi0, mpi0, h=0.00059, sym3=True),
    ]
    for i in range(len(md)):
        md[i].normalise(gl)
    return md^


@fieldwise_init
struct KTerm(Copyable, Movable):
    """A mu- term takes the energy distribution of the mu+ with the opposite
    helicity (CP)."""

    var br: Float64
    var p: Int
    var mode: Int
    var i: Int
    var hel: Int


def _semileptonic_terms(
    mut T: List[KTerm],
    b_e3: Float64,
    b_mu3: Float64,
    a_e: Float64,
    a_mu: Float64,
):
    var fp = 0.5 * (1.0 + a_e) * b_e3
    var fm = 0.5 * (1.0 - a_e) * b_e3
    T.append(KTerm(fp, PR_PIM, _M_K0E3, 0, 0))
    T.append(KTerm(fp, PR_EP, _M_K0E3, 1, 0))
    T.append(KTerm(fp, PR_NUE, _M_K0E3, 2, 0))
    T.append(KTerm(fm, PR_PIP, _M_K0E3, 0, 0))
    T.append(KTerm(fm, PR_EM, _M_K0E3, 1, 0))
    T.append(KTerm(fm, PR_NUEB, _M_K0E3, 2, 0))
    fp = 0.5 * (1.0 + a_mu) * b_mu3
    fm = 0.5 * (1.0 - a_mu) * b_mu3
    T.append(KTerm(fp, PR_PIM, _M_K0MU3, 0, 0))
    T.append(KTerm(fp, PR_MUPL, _M_K0MU3, 1, -1))
    T.append(KTerm(fp, PR_MUPR, _M_K0MU3, 1, 1))
    T.append(KTerm(fp, PR_NUM, _M_K0MU3, 2, 0))
    T.append(KTerm(fm, PR_PIP, _M_K0MU3, 0, 0))
    T.append(KTerm(fm, PR_MUMR, _M_K0MU3, 1, -1))
    T.append(KTerm(fm, PR_MUML, _M_K0MU3, 1, 1))
    T.append(KTerm(fm, PR_NUMB, _M_K0MU3, 2, 0))


def kaon_decay_terms(s: Int) -> List[KTerm]:
    var T = List[KTerm]()
    var total: Float64
    if s == KS:
        T.append(KTerm(BR_KS_PIPI, PR_PIP, _M_K0PIPI, 0, 0))
        T.append(KTerm(BR_KS_PIPI, PR_PIM, _M_K0PIPI, 0, 0))
        T.append(KTerm(2.0 * BR_KS_PI0PI0, PR_PI0, _M_K0PI0PI0, 0, 0))
        _semileptonic_terms(T, BR_KS_E3, BR_KS_MU3, 0.0, 0.0)
        total = BR_KS_PIPI + BR_KS_PI0PI0 + BR_KS_E3 + BR_KS_MU3
    elif s == KL:
        _semileptonic_terms(T, BR_KL_E3, BR_KL_MU3, AL_E, AL_MU)
        T.append(KTerm(3.0 * BR_KL_3PI0, PR_PI0, _M_KL3PI0, 0, 0))
        T.append(KTerm(BR_KL_PIPIPI0, PR_PIP, _M_KLPIPIPI0, 0, 0))
        T.append(KTerm(BR_KL_PIPIPI0, PR_PIM, _M_KLPIPIPI0, 1, 0))
        T.append(KTerm(BR_KL_PIPIPI0, PR_PI0, _M_KLPIPIPI0, 2, 0))
        T.append(KTerm(BR_KL_PIPI, PR_PIP, _M_K0PIPI, 0, 0))
        T.append(KTerm(BR_KL_PIPI, PR_PIM, _M_K0PIPI, 0, 0))
        T.append(KTerm(2.0 * BR_KL_PI0PI0, PR_PI0, _M_K0PI0PI0, 0, 0))
        total = (
            BR_KL_E3
            + BR_KL_MU3
            + BR_KL_3PI0
            + BR_KL_PIPIPI0
            + BR_KL_PIPI
            + BR_KL_PI0PI0
        )
    else:
        T.append(KTerm(BR_K_MUNU, PR_MUPL, _M_KMUNU, 0, -1))
        T.append(KTerm(BR_K_MUNU, PR_MUPR, _M_KMUNU, 0, 1))
        T.append(KTerm(BR_K_MUNU, PR_NUM, _M_KMUNU, 1, 0))
        T.append(KTerm(BR_K_PIPI0, PR_PIP, _M_KPIPI0, 0, 0))
        T.append(KTerm(BR_K_PIPI0, PR_PI0, _M_KPIPI0, 1, 0))
        T.append(KTerm(2.0 * BR_K_3PI, PR_PIP, _M_K3PI, 0, 0))
        T.append(KTerm(BR_K_3PI, PR_PIM, _M_K3PI, 2, 0))
        T.append(KTerm(2.0 * BR_K_PIPI0PI0, PR_PI0, _M_KPIPI0PI0, 0, 0))
        T.append(KTerm(BR_K_PIPI0PI0, PR_PIP, _M_KPIPI0PI0, 2, 0))
        T.append(KTerm(BR_K_E3, PR_PI0, _M_KE3, 0, 0))
        T.append(KTerm(BR_K_E3, PR_EP, _M_KE3, 1, 0))
        T.append(KTerm(BR_K_E3, PR_NUE, _M_KE3, 2, 0))
        T.append(KTerm(BR_K_MU3, PR_PI0, _M_KMU3, 0, 0))
        T.append(KTerm(BR_K_MU3, PR_MUPL, _M_KMU3, 1, -1))
        T.append(KTerm(BR_K_MU3, PR_MUPR, _M_KMU3, 1, 1))
        T.append(KTerm(BR_K_MU3, PR_NUM, _M_KMU3, 2, 0))
        total = (
            BR_K_MUNU
            + BR_K_PIPI0
            + BR_K_3PI
            + BR_K_E3
            + BR_K_MU3
            + BR_K_PIPI0PI0
        )
        if s == KM:
            for t in range(len(T)):
                T[t].p = kaon_product_conjugate(T[t].p)
    for t in range(len(T)):
        T[t].br /= total
    return T^


def kaon_decay_tables(dlnE: Float64, K: Int) -> List[Vec]:
    """The kernels are exact."""
    var gl = GLRules()
    var modes = kaon_decay_modes(gl)
    var xc = zeros(K + 1)
    for k in range(K + 1):
        xc[k] = c_exp(-Float64(k) * dlnE)
    var tabs = List[Vec]()
    for _ in range(N_KAON * N_KPROD):
        tabs.append(Vec())
    for s in range(N_KAON):
        var N = zeros(N_KPROD * K)
        var En = zeros(N_KPROD * K)
        var terms = kaon_decay_terms(s)
        for t in terms:
            ref md = modes[t.mode]
            var m = md.mass(t.i)
            var Np = pd(N).unsafe_offset(t.p * K)
            var Ep = pd(En).unsafe_offset(t.p * K)
            if md.kind == _TWO_BODY:
                var mo = md.mass(1 - t.i)
                var E = _emax(md.M, m, mo)
                var P = md.P0 if t.i == 0 else 0.0
                if t.hel == 0:
                    _bin_node(md.M, m, E, t.br, 0.0, xc, dlnE, Np, Ep)
                else:
                    var h = 0.5 * Float64(t.hel) * P * t.br
                    _bin_node(md.M, m, E, 0.5 * t.br, h, xc, dlnE, Np, Ep)
                continue
            var Emax = md.emax(t.i)
            for n in range(N_REST):
                var E: Float64
                var w: Float64
                E, w = gl.rest_node(n, m, Emax)
                w *= t.br
                var g = md.energy_density(t.i, E, False, gl)
                if t.hel == 0:
                    _bin_node(md.M, m, E, g * w, 0.0, xc, dlnE, Np, Ep)
                else:
                    var G = md.energy_density(t.i, E, True, gl)
                    var h = 0.5 * Float64(t.hel) * G * w
                    _bin_node(md.M, m, E, 0.5 * g * w, h, xc, dlnE, Np, Ep)
        for p in range(N_KPROD):
            tabs[s * N_KPROD + p] = _bins_to_table(N, En, p * K, xc, dlnE)
    return tabs^


struct KaonDecay(Copyable, Movable):
    var verbose: Bool
    var sums: DecayProducts
    var nthreads: Int
    var built_nh: Int

    def __init__(out self, verbose: Bool):
        self.verbose = verbose
        # The kaons of the charm decays have the origins of the charm hadrons.
        self.sums = DecayProducts(N_KPROD, [KM, KP, KS, KL], N_CHARM_ORIGINS)
        self.nthreads = 1
        self.built_nh = -1

    def free_kernels(mut self):
        self.sums.free()
        self.built_nh = -1

    def ready(self, dat: AM3Arrays) -> Bool:
        return self.built_nh == dat.nbins_had

    @staticmethod
    def _rows(dat: AM3Arrays, p: Int) -> Int:
        var g = kaon_product_grid(p)
        if g == 0:
            return dat.nbins_had
        return dat.nbins_lep_hadgrid if g == 1 else dat.nbins_nu

    @staticmethod
    def _energy(dat: AM3Arrays, p: Int, i: Int) -> Float64:
        var g = kaon_product_grid(p)
        if g == 0:
            return dat.egrid_had[i]
        return dat.egrid_had_leptons[i] if g == 1 else dat.egrid_nu[i]

    def initialize_kernels(mut self, dat: AM3Arrays):
        var nh = dat.nbins_had
        # The grids are logarithmic with step dlnE, so E_i / E_j = x_k with
        # integer k.
        var K = 0
        for p in range(N_KPROD):
            var x = KaonDecay._energy(dat, p, 0) / dat.egrid_had[nh - 1]
            K = max(K, Int(floor(-c_log(x) / dat.dlnE + 0.5)))
        var T = kaon_decay_tables(dat.dlnE, K)
        self.sums.build[
            KaonDecay._rows, KaonDecay._energy, kaon_product_conjugate
        ](dat, T, decay_rates[kaon_mass, kaon_lifetime](dat, N_KAON))
        self.built_nh = nh

    def Calc_KtoX(
        mut self,
        dat: AM3Arrays,
        base: List[Int],
        on: List[Bool],
        res: List[FPtr],
    ):
        """The arguments are those of CharmDecay.Calc_CtoX."""
        if self.verbose:
            print("computing kaon decay terms")
        if not self.ready(dat):
            return
        for o in range(self.sums.n_origins):
            var n = List[FPtr](capacity=N_KAON)
            if o < len(on) and on[o]:
                for s in range(N_KAON):
                    n.append(pd(dat.n[base[o] + s]))
            self.sums.set_parents(o, n)
        self.sums.calculate(res, self.nthreads)
