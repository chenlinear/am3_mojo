"""The annihilation of positrons and electrons into two photons.

The module follows the exact treatment of Svensson (1982, ApJ 258, 321), in
his notation. The positrons and electrons are isotropic. The derivations are
in tests/literature_checks/annihilation/README.md.
  * The angle-averaged rate per pair, vsigma(gamma_+, gamma_-), comes from
    eqs. 13 and 18.
  * The emissivity v dsigma/dk (k, gamma_+, gamma_-) of a pair, which counts
    both photons, comes from eqs. 55-58, or from eq. 41 if one particle is
    at rest.
AM3's gamma gamma pair production builds on the treatment of Vurm & Poutanen
(2009). They use the same rate and an equivalent form of the spectrum. The
treatment is valid for all Lorentz factors while the relative velocity is
>> alpha c (no Coulomb focusing or positronium formation).

Pairs with both Lorentz factors above GAMMA_EXACT (rate <~1e-3 of that of cold
pairs) use Svensson's eq. 59. PairAnnihilation says how a step sums the other
pairs. Each sum adds its pairs in a fixed order, so the results do not depend on
the thread count.

Limits:
  * AM3's solver keeps lepton bins 0 and 1 empty (gamma < e^0.15 = 1.16).
    Pairs that cool to rest leave the system there, as in AM3, and the code
    does not produce the 511 keV line.
  * The sinks and the photon source of a step come from the densities at its
    start. So a step makes about Gamma dt / 2 more photons than two per lost
    pair. Keep the time step below about 0.05 of the shortest annihilation
    time 1 / Gamma.
  * Where AM3's solver uses its regime 4 (cooling only) and annihilation is
    below 1 % of the cooling, the solver neglects the sink. But the photon
    source still counts those leptons.
  * Svensson's formulas are the Born approximation (no Coulomb corrections).
    The code neglects three-photon annihilation. For slow pairs, it is
    4 (pi^2 - 9) alpha / (3 pi) ~ 1/371 of the two-photon rate
    (Berestetskii, Lifshitz & Pitaevskii, sec. 89).
"""

from std.builtin.globals import global_constant
from std.math import floor, sqrt
from am3_mojo.model.arrays import AM3Arrays
from am3_mojo.utils.buffers import (
    WD,
    FPtr,
    Vec,
    VecF,
    VecI,
    fill_zero,
    pd,
    pf,
    pi_,
    resize_zero,
    zeros,
    zerosf,
    zerosi,
)
from am3_mojo.utils.constants import PI, PI_RE2
from am3_mojo.utils.count import OPS_BLOCK, OPS_KERNEL, count_ops
from am3_mojo.utils.float32 import largest, power_of_2
from am3_mojo.utils.libm import c_asin, c_cos, c_exp, c_log, c_log1p, c_sin
from am3_mojo.utils.linalg import MatD, gemv_block_rows, gemv_rows
from am3_mojo.utils.parallel import (
    parallel_run,
    parallel_tasks,
)
from am3_mojo.utils.specfun import gauss_legendre, grid_share
from am3_mojo.utils.vmath import v_log

comptime GAMMA_EXACT: Float64 = 100.0
comptime NQ = 16
comptime NQ_SMOOTH = 4
comptime GEMV_ROWS = 64
# The photon bins count from that of m_e c^2. The lowest photon of the exact
# pairs is in bin -60.
comptime TW = 8
comptime X_LOW = -64
comptime X_HARD = 88
comptime N_NEAR = (X_HARD - X_LOW) // TW
comptime NEAR_TOP = 136
comptime NF = 7
comptime FAR: Array[Int, NF] = [0, 1, 4, 8, 14, 23, 47]
comptime FAR_GAP = 16
comptime FAR_TOL: Float64 = 1e-8
# The terms of the far partners that replace one partner add up to at most this
# many times its value, so that their rounding stays small.
comptime FAR_SIZE: Float64 = 4.0
comptime DENS_TOP = 90
comptime NEAR_TERMS = 128
# The distances e = x - j that the tiles need are in blocks of TW, which end at
# E_LAST. The last far partner alone needs the first block.
comptime N_TERMS = 8
comptime HARD: Array[Int, N_TERMS] = [0, 8, 16, 24, 32, 56, 96, 152]
comptime HARD_TOL: Float64 = 1e-9
comptime N_EBLOCK = 8
comptime E_LAST: Array[Int, N_EBLOCK] = [-64, -40, -32, -24, -16, -8, 0, 8]
comptime E_ZERO = 47 + TW
comptime HARD_ROWS = N_TERMS * N_EBLOCK * TW
# The columns have one more line than the rows, because columns 4 KiB apart
# compete for the same places of the cache.
comptime HARD_LDA = HARD_ROWS + TW
comptime X_TOP = 312
# The values are the Taylor coefficients of F(x) = (G(x) - 1 / sqrt(1 + x)) / x,
# with G(x) = asinh(sqrt(x)) / sqrt(x) (the arcsine for x < 0). They are
# correctly rounded from their exact fractions. Below |x| = 0.1, they hold F to
# rounding (_H_series).
comptime _H_F: Array[Float64, 16] = [
    0.3333333333333333,
    -0.3,
    0.26785714285714285,
    -0.24305555555555555,
    0.2237215909090909,
    -0.20823317307692307,
    0.1955078125,
    -0.18482881433823528,
    0.17570897152549342,
    -0.1678067161923363,
    0.1608755692191746,
    -0.15473304748535155,
    0.14924097944189002,
    -0.1442926711049573,
    0.13980430460745288,
    -0.13570902699773962,
]


# ------------------------------------------------------------------------------
# Svensson 1982: gamma_+-, beta_+- of the positron and the electron, gamma_cm,
# beta_cm in their cm frame, gamma_r, beta_r in the electron's rest frame
# ------------------------------------------------------------------------------
@inline(.always)
def beta_gamma(g: Float64) -> Float64:
    """The product (g - 1)(g + 1) gives gamma^2 - 1 without cancellation."""
    return sqrt(max((g - 1.0) * (g + 1.0), 0.0))


@inline(.always)
def L_cm(gr: Float64) -> Float64:
    """This is L(beta_cm) of eq. 18 in the form ln[gamma_r (1 + beta_r)]."""
    return c_log(gr + beta_gamma(gr))


def gcm_limits(gp: Float64, gm: Float64) -> Tuple[Float64, Float64]:
    """These are the limits of eq. 17, from eq. 1a at gamma_r^min and
    gamma_r^max (see ann_rate)."""
    var grmax = gp * gm + beta_gamma(gp) * beta_gamma(gm)
    var grmin = (gp * gp + gm * gm - 1.0) / grmax
    return (sqrt(0.5 * (1.0 + grmin)), sqrt(0.5 * (1.0 + grmax)))


def _eq18_bracket(gr: Float64) -> Float64:
    """This is the bracket of eq. 18 at one limit, written in gamma_r
    (eq. 1a)."""
    var gcm2 = 0.5 * (gr + 1.0)
    var bcm = sqrt(max(gr - 1.0, 0.0) / (gr + 1.0))
    var L = L_cm(gr)
    return bcm * bcm * bcm * gcm2 * L - 2.0 * gcm2 + 0.75 * L * L


def _eq13_integrand(gr: Float64) -> Float64:
    """The cross section is eq. 6 with its logarithm corrected."""
    var gr_m1 = max(gr - 1.0, 0.0)
    var bg_r = sqrt(gr_m1 * (gr + 1.0))
    var L_over_bg = (
        c_log1p(gr_m1 + bg_r) / bg_r if gr_m1 > 1e-12 else 1.0 - gr_m1 / 3.0
    )
    return (
        PI_RE2
        / (1.0 + gr)
        * ((gr * gr + 4.0 * gr + 1.0) * L_over_bg - (gr + 3.0))
    )


def ann_rate(gp: Float64, gm: Float64, gl_mu: Vec, gl_w: Vec) -> Float64:
    """The code takes
      gamma_r^min = (gamma_+^2 + gamma_-^2 - 1) / gamma_r^max,
    which has no cancellation in 1 - beta_+ beta_-. The rate is eq. 18. Where
    beta_+ gamma_+ beta_- gamma_- < 1e-2 gamma_r^max, the two brackets of
    eq. 18 nearly cancel, so the rate is then eq. 13."""
    var bgp = beta_gamma(gp)
    var bgm = beta_gamma(gm)
    var grmax = gp * gm + bgp * bgm
    var grmin = max(1.0, (gp * gp + gm * gm - 1.0) / grmax)
    if bgp * bgm > 1e-2 * grmax:
        return (
            PI_RE2
            * (_eq18_bracket(grmax) - _eq18_bracket(grmin))
            / (bgp * gp * bgm * gm)
        )
    var total = 0.0
    for q in range(len(gl_mu)):
        var mu = gl_mu[q]
        var gr = 0.5 * (grmax * (1.0 - mu) + grmin * (1.0 + mu))
        total += gl_w[q] * _eq13_integrand(gr)
    return 0.5 * total / (gp * gm)


@inline(.never)
def _H_series(
    c: Float64, d: Float64, gcm: Float64, gstar2: Float64, gstar: Float64
) -> Float64:
    """This is H of eq. 56 in x = c gcm^2 / gstar^2 (the annihilation page, "The
    spectrum in the code"). For c > 0, it leaves out a term without gcm. With
    gcm <= gstar, |x| <= |c| < 0.1 at both limits of eq. 55. The function is out
    of line, because inline this branch made the kernel build 7 % slower."""
    var r = gcm / gstar
    var x = c * r * r
    # G = x F + 1 / sqrt(1 + x) does not cancel for |x| < 0.1, so the series of
    # F serves both.
    var f = 0.0
    var m = 15
    while m >= 0:
        f = f * x + global_constant[_H_F]()[m]
        m -= 1
    var u = gstar * sqrt(1.0 + x)
    return (2.0 * c + 1.0 - gstar2) * r * r * r * f + (
        2.0 * gcm
        + gcm * gcm * gcm
        + 1.0 / gcm
        + gcm / (2.0 * gstar2) * (2.0 * c - d)
    ) / u


comptime _V4 = SIMD[DType.float64, 4]


@always_inline
def _H4(k: Float64, gp: Float64, gm: Float64, gcm: _V4, gstar2: Float64) -> _V4:
    """This is H_+ at gcm[0] and gcm[2], and H_- at gcm[1] and gcm[3], of
    eqs. 56-58, with c, d, u of eqs. 52-54. For 0 < c < 0.1, it leaves out a
    term without gcm, which cancels in eq. 55."""
    var sign = _V4(1.0, -1.0, 1.0, -1.0)
    var g_mp = _V4(gm, gp, gm, gp)
    var c = (g_mp - k) * (g_mp - k) - 1.0
    var d = g_mp * (gp + gm) + sign * k * (gp - gm)
    var gstar = sqrt(gstar2)
    # The terms in 1/c of eq. 56 cancel for |c| < 0.1, which takes the series.
    # As printed, eqs. 56-57 put the spectrum up to 2.5e-6 off at |c| = 1e-6,
    # and eq. 58 up to 0.3 |c|.
    var series = abs(c).lt(0.1)
    # On the range of the integral, c >= -1 and gcm <= gstar. The clamps catch
    # rounding errors.
    var u = sqrt(max(c * gcm * gcm + gstar2, 0.0))
    var sqrt_c = sqrt(abs(c))
    # The four logarithms of eq. 57 take one call of v_log, which takes a tenth
    # off the set-up of this process. The lanes of the other cases take the
    # logarithm of 1, which they do not use.
    var pos = c.gt(0.0) & ~series
    var I = v_log[4](pos.select(gcm * sqrt_c + u, 1.0)) / sqrt_c
    var neg = c.lt(0.0) & ~series
    if neg.reduce_or():
        for i in range(4):
            if neg[i]:
                I[i] = c_asin(min(gcm[i] * sqrt_c[i] / gstar, 1.0)) / sqrt_c[i]
    # The second term tends to zero where u vanishes
    # (gamma_cm = gamma_cm* and k = gamma_-+).
    var second = u.gt(0.0).select(
        (1.0 / gcm - gcm / c + gcm / (2.0 * gstar2) * (2.0 * c - d)) / u,
        0.0,
    )
    var h = (2.0 + (1.0 - gstar2) / c) * I + second + gcm / c * u
    if series.reduce_or():
        for i in range(4):
            if series[i]:
                h[i] = _H_series(c[i], d[i], gcm[i], gstar2, gstar)
    return h


@inline(.always)
def _emissivity(
    k: Float64,
    gp: Float64,
    gm: Float64,
    gcm_min: Float64,
    gcm_max: Float64,
    pref: Float64,
) -> Float64:
    """This is eq. 55 between the limits of eq. 32."""
    # This is eq. 31. The energy of the other photon, gamma_+ + gamma_- - k, is
    # small near the hard photon. The code first subtracts k from the larger
    # Lorentz factor, so the energy does not round to ulp(gamma_+ + gamma_-).
    var gstar2 = k * ((max(gp, gm) - k) + min(gp, gm))
    if gstar2 <= 0.0:
        return 0.0
    var gcm_U = min(gcm_max, sqrt(gstar2))
    if gcm_U <= gcm_min:
        return 0.0
    return pref * _eq55_brace(k, gp, gm, gstar2, gcm_min, gcm_U)


@inline(.always)
def _eq55_brace(
    k: Float64,
    gp: Float64,
    gm: Float64,
    gstar2: Float64,
    gcm_L: Float64,
    gcm_U: Float64,
) -> Float64:
    # Where gamma_cm << gamma_+ + gamma_-, the two square roots agree to many
    # digits, so their difference comes from that of their squares. Subtracted
    # as they are, they put the photons of the kernel up to 7e-5 off the energy
    # of the pair at gamma_- = 3e14.
    var s = gp + gm
    var root_L = sqrt(max((s - 2.0 * gcm_L) * (s + 2.0 * gcm_L), 0.0))
    var root_U = sqrt(max((s - 2.0 * gcm_U) * (s + 2.0 * gcm_U), 0.0))
    var h = _H4(k, gp, gm, _V4(gcm_L, gcm_L, gcm_U, gcm_U), gstar2)
    var h_L = h[0] + h[1]
    var h_U = h[2] + h[3]
    return 4.0 * (gcm_L - gcm_U) * (gcm_L + gcm_U) / (root_U + root_L) + (
        h_U - h_L
    )


def ann_at_rest_segment(
    k_lo: Float64, k_hi: Float64, gr: Float64, d_lo: Float64, d_hi: Float64
) -> Tuple[Float64, Float64]:
    """The photon number and energy are those of eq. 41 (one particle at
    rest)."""
    var pref = PI_RE2 / (beta_gamma(gr) * gr)
    var gr1 = 1.0 + gr
    var gr3 = 3.0 + gr
    # For a segment that is short against d_lo,
    # ln[(1 + gr - k_hi) / (1 + gr - k_lo)] comes from log1p. At large gr, d_lo
    # and d_hi round alike, so their ratio loses all digits. Near the top, the
    # logarithm comes from the exact distances (k_hi = k_U is rounded, but
    # 1 + gr - k_U = k_L is not).
    var short = k_hi - k_lo < 0.5 * d_lo
    var ln_d = c_log1p(-(k_hi - k_lo) / d_lo) if short else c_log(d_hi / d_lo)
    var d_ln = c_log(k_hi / k_lo) - ln_d
    var d_inv = (k_hi - k_lo) / (d_lo * d_hi)
    var dP = pref * (
        (k_lo - k_hi) / (k_lo * k_hi)
        + (gr3 - 2.0 / gr1) * d_ln
        - d_inv
        - 2.0 * (k_hi - k_lo)
    )
    var dE = pref * (
        -gr3 * gr1 * ln_d - d_ln - gr1 * d_inv - (k_hi - k_lo) * (k_hi + k_lo)
    )
    return (dP, dE)


def ann_k_limits(
    gp: Float64, gm: Float64
) -> Tuple[Float64, Float64, Float64, Float64]:
    """These are the photon energies of eqs. 33. The code uses
    gamma (1 - beta) = 1 / [gamma (1 + beta)], which has no cancellation in
    1 - beta."""
    var up_p = gp + beta_gamma(gp)
    var up_m = gm + beta_gamma(gm)
    var down_p = 1.0 / up_p
    var down_m = 1.0 / up_m
    return (
        0.5 * (down_p + down_m),
        0.5 * (down_p + up_m),
        0.5 * (up_p + down_m),
        0.5 * (up_p + up_m),
    )


# ------------------------------------------------------------------------------
# kernels on the grids
# ------------------------------------------------------------------------------
struct _Spectra(Movable):
    """The kernel K_ij(x) counts the photons that a pair of the lepton bins
    i <= j puts into photon bin x. Here x counts the bins from that of m_e c^2,
    so K does not depend on the bounds of the grids. The set-up needs K only for
    some partners j, some of them above the top of the lepton grid."""

    var ni: Int
    var top: Int
    var partner: VecI
    var index: VecI
    var x0: VecI
    var n: VecI
    var off: VecI
    var val: Vec
    var gam: Vec
    var kl: Vec
    var edge: Vec
    var dlnE: Float64

    def __init__(out self, ni: Int, top: Int, dlnE: Float64):
        self.ni = ni
        self.top = top
        self.dlnE = dlnE
        self.partner = VecI()
        self.index = zerosi(top)
        for j in range(top):
            self.index[j] = -1
        self.x0 = VecI()
        self.n = VecI()
        self.off = VecI()
        self.val = Vec()
        self.gam = zeros(top)
        for j in range(top):
            self.gam[j] = c_exp(Float64(j) * dlnE)
        var nx = top - X_LOW
        self.kl = zeros(nx)
        for m in range(nx):
            self.kl[m] = c_exp(Float64(m + X_LOW) * dlnE)
        self.edge = zeros(nx + 1)
        for m in range(nx + 1):
            self.edge[m] = c_exp((Float64(m + X_LOW) - 0.5) * dlnE)

    def add_partner(mut self, j: Int):
        if self.index[j] < 0:
            self.index[j] = len(self.partner)
            self.partner.append(j)

    def lay_out(mut self):
        var m = self.ni * len(self.partner)
        self.x0 = zerosi(m)
        self.n = zerosi(m)
        self.off = zerosi(m)
        var total = 0
        for p in range(m):
            var i = p % self.ni
            var j = self.partner[p // self.ni]
            if i > j:
                continue
            var kL: Float64
            var kU: Float64
            kL, _, _, kU = ann_k_limits(self.gam[i], self.gam[j])
            self.x0[p] = Int(floor(c_log(kL) / self.dlnE))
            self.n[p] = Int(floor(c_log(kU) / self.dlnE)) + 2 - self.x0[p]
            self.off[p] = total
            total += self.n[p]
        self.val = zeros(total)

    @inline(.always)
    def get(self, i: Int, j: Int, x: Int) -> Float64:
        var p = self.index[j] * self.ni + i
        var m = x - self.x0[p]
        if m < 0 or m >= self.n[p]:
            return 0.0
        return self.val[self.off[p] + m]


struct _SpectraJob(Movable):
    var A: Pointer[PairAnnihilation, MutUntrackedOrigin]
    var S: Pointer[_Spectra, MutUntrackedOrigin]

    def __init__(
        out self,
        A: Pointer[PairAnnihilation, MutUntrackedOrigin],
        S: Pointer[_Spectra, MutUntrackedOrigin],
    ):
        self.A = A
        self.S = S


def _spectra_work(
    job: Pointer[_SpectraJob, MutUntrackedOrigin], t: Int, nt: Int
):
    # The threads share S, and each writes only the spectra of its pairs. So
    # fill_pair takes S read-only and writes through pointers. With S mutable,
    # each thread stores all fields of S back after each pair.
    ref S = job[].S[]
    var nodes = Vec()
    var p = t
    while p < len(S.n):
        if S.n[p] > 0:
            job[].A[].fill_pair(S, p, nodes)
        p += nt


def _near_limits_work(job: Pointer[_SpectraJob, MutUntrackedOrigin], t: Int):
    job[].A[]._near_limits(job[].S[], t)


def _near_values_work(job: Pointer[_SpectraJob, MutUntrackedOrigin], t: Int):
    job[].A[]._near_values(job[].S[], t)


def ann_step_work(step: Pointer[PairAnnihilation, MutUntrackedOrigin], k: Int):
    if k < step[].step_tasks():
        step[].step_task(k)
    else:
        step[].finish_step()


def _solve(mut a: Vec, n: Int, mut b: Vec, m: Int):
    for c in range(n):
        var piv = c
        for r in range(c + 1, n):
            if abs(a[r * n + c]) > abs(a[piv * n + c]):
                piv = r
        for k in range(n):
            var v = a[c * n + k]
            a[c * n + k] = a[piv * n + k]
            a[piv * n + k] = v
        for k in range(m):
            var v = b[c * m + k]
            b[c * m + k] = b[piv * m + k]
            b[piv * m + k] = v
        for r in range(n):
            if r == c:
                continue
            var f = a[r * n + c] / a[c * n + c]
            for k in range(c, n):
                a[r * n + k] -= f * a[c * n + k]
            for k in range(m):
                b[r * m + k] -= f * b[c * m + k]
    for c in range(n):
        for k in range(m):
            b[c * m + k] /= a[c * n + c]


@inline(.always)
def _all8(v: Float64) -> SIMD[DType.float64, TW]:
    return SIMD[DType.float64, TW](v)


@inline(.always)
def _load8(p: FPtr, k: Int) -> SIMD[DType.float64, TW]:
    return p.unsafe_offset(k).unsafe_load[width=TW]()


@inline(.always)
def _add_parts(
    mut part: Array[SIMD[DType.float32, TW], WD],
    mut sum: SIMD[DType.float64, TW],
):
    comptime for k in range(WD // 2):
        part[k] += part[k + WD // 2]
    sum += ((part[0] + part[1]) + (part[2] + part[3])).cast[DType.float64]()
    comptime for k in range(WD):
        part[k] = 0.0


struct PairAnnihilation(Movable):
    """The photon source of a step is q(x) = sum_ij w_i w_j K_ij(x), over the
    pairs with gamma_i <= GAMMA_EXACT. The code does not sum it as it stands.
    Where j is far above the photon and the slow particle, K depends smoothly
    on the partner j. There, gamma_j K_ij(x) is a polynomial in 1 / gamma_j at
    fixed x. So all the partners from a bin J on count as NF partners at
    J + FAR[q]. The weights of these keep the first NF moments of the partners
    (_far_weights).

    For the photons above X_HARD (hard against gamma_i), gamma_j K_ij also
    depends smoothly on j at a fixed distance e = x - j. It is a sum of N_TERMS
    functions with coefficients h_i(e). So the sum over i comes first, once per
    e and not once per pair of x and j (_hard_tiles).

    The set-up compares the far partners with the partners that it tabulates,
    to FAR_TOL."""

    var verbose: Bool
    var nthreads: Int
    var nl: Int
    var ng: Int
    var x_pho: Int
    var i_exact: Int
    var R_slow: MatD
    var R_fast: MatD
    var near_j0: VecI
    var near_j1: VecI
    var near_off: VecI
    var near_val: VecF
    var far_coef: Vec
    var rho: Vec
    var hard_coef: Vec
    var hard_terms: VecI
    var basis: Vec
    var gam: Vec
    var fast_a: Vec
    var fast_b: Vec
    var ngb: Int
    var gl_mu: Vec
    var gl_w: Vec
    var cl: Vec
    var cw: Vec
    var sl: Vec
    var sw: Vec
    var Gamma_ele: Vec
    var Gamma_pos: Vec
    var q_gamma: Vec
    var wp: Vec
    var wm: Vec
    var dens: VecF
    var dens_f: Float64
    var far_p: Vec
    var far_m: Vec
    var hard_p: Vec
    var hard_m: Vec
    var coef_p: Vec
    var coef_m: Vec
    var slow_ele: Vec
    var slow_pos: Vec
    var fast_ele: Vec
    var fast_pos: Vec
    var tout: Vec
    var built: Bool
    var dlnE: Float64

    def __init__(out self, dat: AM3Arrays, verbose: Bool):
        self.verbose = verbose
        self.nthreads = 1
        self.nl = 0
        self.ng = 0
        self.x_pho = 0
        self.i_exact = 0
        self.R_slow = MatD()
        self.R_fast = MatD()
        self.near_j0 = VecI()
        self.near_j1 = VecI()
        self.near_off = VecI()
        self.near_val = VecF()
        self.far_coef = Vec()
        self.rho = Vec()
        self.hard_coef = Vec()
        self.hard_terms = VecI()
        self.basis = Vec()
        self.gam = Vec()
        self.fast_a = Vec()
        self.fast_b = Vec()
        self.ngb = 0
        self.gl_mu = Vec()
        self.gl_w = Vec()
        gauss_legendre(8, self.gl_mu, self.gl_w)
        var xq = Vec()
        var wq = Vec()
        gauss_legendre(NQ, xq, wq)
        self.cl = zeros(NQ)
        self.cw = zeros(NQ)
        for q in range(NQ):
            # The map t = (1 - cos(pi s)) / 2 clusters the nodes at the ends of
            # a segment. The spectrum has kinks at its limits, where it vanishes
            # linearly, and at its peaks.
            var s = 0.5 * (xq[q] + 1.0)
            self.cl[q] = 0.5 * (1.0 - c_cos(PI * s))
            self.cw[q] = 0.25 * PI * c_sin(PI * s) * wq[q]
        gauss_legendre(NQ_SMOOTH, xq, wq)
        self.sl = zeros(NQ_SMOOTH)
        self.sw = zeros(NQ_SMOOTH)
        for q in range(NQ_SMOOTH):
            self.sl[q] = 0.5 * (xq[q] + 1.0)
            self.sw[q] = 0.5 * wq[q]
        self.Gamma_ele = Vec()
        self.Gamma_pos = Vec()
        self.q_gamma = Vec()
        self.wp = Vec()
        self.wm = Vec()
        self.dens = VecF()
        self.dens_f = 1.0
        self.far_p = Vec()
        self.far_m = Vec()
        self.hard_p = Vec()
        self.hard_m = Vec()
        self.coef_p = Vec()
        self.coef_m = Vec()
        self.slow_ele = Vec()
        self.slow_pos = Vec()
        self.fast_ele = Vec()
        self.fast_pos = Vec()
        self.tout = Vec()
        self.built = False
        self.dlnE = 0.0
        self.clear_internal_arrays(dat)

    def clear_internal_arrays(mut self, dat: AM3Arrays):
        resize_zero(self.Gamma_ele, dat.nbins_lep)
        resize_zero(self.Gamma_pos, dat.nbins_lep)
        resize_zero(self.q_gamma, dat.nbins_pho)

    def free_kernels(mut self):
        """This function is for the case that annihilation is off at
        init_kernels."""
        self.R_slow = MatD()
        self.R_fast = MatD()
        self.near_j0 = VecI()
        self.near_j1 = VecI()
        self.near_off = VecI()
        self.near_val = VecF()
        self.far_coef = Vec()
        self.hard_coef = Vec()
        self.hard_terms = VecI()
        self.basis = Vec()
        self.dens = VecF()
        self.far_p = Vec()
        self.far_m = Vec()
        self.hard_p = Vec()
        self.hard_m = Vec()
        self.coef_p = Vec()
        self.coef_m = Vec()
        self.tout = Vec()
        self.built = False

    def ready(self, dat: AM3Arrays) -> Bool:
        return (
            self.built
            and self.nl == dat.nbins_lep
            and self.ng == dat.nbins_pho
            and self.x_pho == dat.ind_min_energy_pho
        )

    def initialize_kernels(mut self, dat: AM3Arrays):
        var nl = dat.nbins_lep
        var dlnE = dat.dlnE
        self.nl = nl
        self.ng = dat.nbins_pho
        self.x_pho = dat.ind_min_energy_pho
        self.i_exact = Int(floor(c_log(GAMMA_EXACT) / dlnE))
        var ni = self.i_exact + 1
        self.gam = zeros(nl + X_TOP)
        for j in range(nl + X_TOP):
            self.gam[j] = c_exp(Float64(j) * dlnE)
        self._build_rates()
        self._build_far_coef(dlnE)

        var S = _Spectra(ni, X_TOP, dlnE)
        for j in range(NEAR_TOP):
            S.add_partner(j)
        for a in range(NEAR_TOP // TW):
            for q in range(NF):
                S.add_partner(a * TW + global_constant[FAR]()[q])
        for b in range(N_EBLOCK):
            for q in range(N_TERMS):
                S.add_partner(
                    X_HARD
                    - global_constant[E_LAST]()[b]
                    + global_constant[HARD]()[q]
                )
        S.lay_out()
        var job = _SpectraJob(
            Pointer(to=self).unsafe_origin_cast[MutUntrackedOrigin](),
            Pointer(to=S).unsafe_origin_cast[MutUntrackedOrigin](),
        )
        parallel_run[_spectra_work](job, self.nthreads)
        self._build_hard(S, dlnE)
        self.near_j0 = zerosi(N_NEAR * ni)
        self.near_j1 = zerosi(N_NEAR * ni)
        parallel_tasks[_near_limits_work](job, N_NEAR, self.nthreads)
        self.near_off = zerosi(N_NEAR + 1)
        # The tasks wrote the limits through an untracked pointer, which the
        # compiler does not see. So the code reads them through one, too.
        var p0 = pi_(self.near_j0)
        var p1 = pi_(self.near_j1)
        for t in range(N_NEAR):
            var rows = 0
            for i in range(ni):
                var j0 = p0[unsafe_offset=t * ni + i]
                var j1 = p1[unsafe_offset=t * ni + i]
                if j1 > j0:
                    rows += j1 - j0 + NF
            self.near_off[t + 1] = self.near_off[t] + rows * TW
        self.near_val = zerosf(self.near_off[N_NEAR])
        parallel_tasks[_near_values_work](job, N_NEAR, self.nthreads)
        _ = S^

        self.ngb = (nl + GEMV_ROWS - 1) // GEMV_ROWS
        self.dens = zerosf(ni * NEAR_TOP)
        resize_zero(self.far_p, (max(nl, NEAR_TOP) // TW + 1) * WD)
        resize_zero(self.far_m, (max(nl, NEAR_TOP) // TW + 1) * WD)
        resize_zero(self.hard_p, HARD_ROWS)
        resize_zero(self.hard_m, HARD_ROWS)
        resize_zero(self.coef_p, N_TERMS * nl)
        resize_zero(self.coef_m, N_TERMS * nl)
        resize_zero(self.slow_ele, nl)
        resize_zero(self.slow_pos, nl)
        resize_zero(self.fast_ele, nl)
        resize_zero(self.fast_pos, nl)
        resize_zero(self.tout, (N_NEAR + len(self.hard_terms)) * TW)
        self.built = True

    def _build_rates(mut self):
        """The photon of a fast particle j lies within 1e-4 of gamma_j (eq. 59).
        Its distance from gamma_j needs the rates only to about 1e-4, so it
        comes from R_ij gamma_i = a_j + b_j i (fast_a, fast_b)."""
        var nl = self.nl
        var ni = self.i_exact + 1
        self.R_slow = MatD(nl, ni)
        self.R_fast = MatD(nl, max(nl - ni, 0))
        for j in range(nl):
            for i in range(min(ni, j + 1)):
                var r = ann_rate(
                    self.gam[i], self.gam[j], self.gl_mu, self.gl_w
                )
                self.R_slow.set(j, i, r)
                if j < ni:
                    self.R_slow.set(i, j, r)
                else:
                    self.R_fast.set(i, j - ni, r)
            for i in range(ni, j + 1):
                var r = ann_rate(
                    self.gam[i], self.gam[j], self.gl_mu, self.gl_w
                )
                self.R_fast.set(i, j - ni, r)
                self.R_fast.set(j, i - ni, r)
        for i in range(nl, ni):
            for j in range(nl):
                self.R_slow.set(j, i, 0.0)
        self.R_slow.analyze()
        self.R_fast.analyze()
        self.fast_a = zeros(nl)
        self.fast_b = zeros(nl)
        var i2 = min(ni + 20, nl - 1)
        for j in range(ni, nl):
            var v1 = self.R_fast.get(j, 0) * self.gam[ni]
            var v2 = self.R_fast.get(j, i2 - ni) * self.gam[i2]
            if i2 > ni:
                self.fast_b[j] = (v2 - v1) / Float64(i2 - ni)
            self.fast_a[j] = v1 - self.fast_b[j] * Float64(ni)

    def _build_far_coef(mut self, dlnE: Float64):
        self.rho = zeros(WD)
        for p in range(WD):
            self.rho[p] = c_exp(-dlnE * Float64(p))
        self.far_coef = zeros(NF * WD)
        for q in range(NF):
            var zq = c_exp(-dlnE * Float64(global_constant[FAR]()[q]))
            var c = zeros(NF)
            c[0] = 1.0
            var deg = 0
            for r in range(NF):
                if r == q:
                    continue
                var zr = c_exp(-dlnE * Float64(global_constant[FAR]()[r]))
                deg += 1
                for p in range(deg, -1, -1):
                    var lower = c[p - 1] if p > 0 else 0.0
                    c[p] = (lower - zr * c[p]) / (zq - zr)
            for p in range(NF):
                self.far_coef[p * WD + q] = c[p]

    def _far_fits(self, S: _Spectra, i: Int, x0: Int, J: Int) -> Bool:
        for j in range(J, NEAR_TOP):
            var zp = 1.0
            var lag = SIMD[DType.float64, WD](0.0)
            for p in range(NF):
                lag += (
                    zp
                    * pd(self.far_coef)
                    .unsafe_offset(p * WD)
                    .unsafe_load[width=WD]()
                )
                zp *= S.gam[J] / S.gam[j]
            for x in range(x0, x0 + TW):
                var fit = 0.0
                var size = 0.0
                for q in range(NF):
                    var jq = J + global_constant[FAR]()[q]
                    var term = lag[q] * S.get(i, jq, x) * S.gam[jq]
                    fit += term
                    size += abs(term)
                var v = S.get(i, j, x) * S.gam[j]
                if abs(fit - v) > FAR_TOL * v or size > FAR_SIZE * v:
                    return False
        return True

    def _near_limits(mut self, S: _Spectra, t: Int):
        """In a row i, the photon range of the pair (i, j) widens with j (k_L
        falls and k_U rises). So the partners that reach a tile run from a first
        one on. The sums take WD partners together, so near_j0 is a multiple of
        WD."""
        var ni = self.i_exact + 1
        var x0 = X_LOW + t * TW
        for i in range(ni):
            var j0 = i
            while j0 < NEAR_TOP:
                var any = False
                for x in range(x0, x0 + TW):
                    any = any or S.get(i, j0, x) > 0.0
                if any:
                    break
                j0 += 1
            if j0 == NEAR_TOP:
                continue
            var J = (max(x0 + TW - 1, i) + FAR_GAP + TW) // TW * TW
            while J < NEAR_TOP - TW and not self._far_fits(S, i, x0, J):
                J += TW
            self.near_j0[t * ni + i] = j0 // WD * WD
            self.near_j1[t * ni + i] = J

    def _near_values(mut self, S: _Spectra, t: Int):
        """The far partners of a row carry gamma_j, which their weights leave
        out."""
        var ni = self.i_exact + 1
        var x0 = X_LOW + t * TW
        var dst = pf(self.near_val).unsafe_offset(self.near_off[t])
        for i in range(ni):
            var J = self.near_j1[t * ni + i]
            if J == 0:
                continue
            for j in range(self.near_j0[t * ni + i], J):
                for m in range(TW):
                    dst[unsafe_offset=m] = Float32(S.get(i, j, x0 + m))
                dst = dst.unsafe_offset(TW)
            for q in range(NF):
                var j = J + global_constant[FAR]()[q]
                for m in range(TW):
                    dst[unsafe_offset=m] = Float32(
                        S.get(i, j, x0 + m) * S.gam[j]
                    )
                dst = dst.unsafe_offset(TW)

    @staticmethod
    def _basis(j: Int, dlnE: Float64) -> SIMD[DType.float64, N_TERMS]:
        """The N_TERMS functions span the terms gamma_j^-p and
        gamma_j^-p ln gamma_j with p = 0, ..., 3. The sum of these terms is
        gamma_j K_ij at a fixed ratio k / gamma_j."""
        var u = dlnE * Float64(j - X_HARD)
        var z = c_exp(-u)
        var z2 = z * z
        var z3 = z2 * z
        return SIMD[DType.float64, N_TERMS](
            1.0, u, z, z * u, z2, z2 * u, z3, z3 * u
        )

    def _build_hard(mut self, S: _Spectra, dlnE: Float64):
        var nl = self.nl
        var ni = self.i_exact + 1
        self.hard_coef = zeros(HARD_LDA * ni)
        for b in range(N_EBLOCK):
            var e_last = global_constant[E_LAST]()[b]
            var J = X_HARD - e_last
            var a = zeros(N_TERMS * N_TERMS)
            var rhs = zeros(N_TERMS * ni * TW)
            for k in range(N_TERMS):
                var j = J + global_constant[HARD]()[k]
                var f = PairAnnihilation._basis(j, dlnE)
                for n in range(N_TERMS):
                    a[k * N_TERMS + n] = f[n]
                for i in range(ni):
                    for m in range(TW):
                        rhs[(k * ni + i) * TW + m] = (
                            S.get(i, j, j + e_last - TW + 1 + m) * S.gam[j]
                        )
            _solve(a, N_TERMS, rhs, ni * TW)
            for n in range(N_TERMS):
                for i in range(ni):
                    for m in range(TW):
                        self.hard_coef[
                            i * HARD_LDA + (n * N_EBLOCK + b) * TW + m
                        ] = rhs[(n * ni + i) * TW + m]
        var top = nl + NEAR_TOP
        self.basis = zeros(N_TERMS * top)
        for j in range(X_HARD - 1, top):
            var f = PairAnnihilation._basis(j, dlnE)
            for n in range(N_TERMS):
                self.basis[n * top + j] = f[n]
        # The terms of high order fall with gamma_j, so most tiles leave some of
        # them out.
        var n_hard = max((self.ng - self.x_pho - X_HARD + TW - 1) // TW, 0)
        self.hard_terms = zerosi(n_hard)
        for t in range(n_hard):
            var need = 2
            for b in range(N_EBLOCK):
                for m in range(TW):
                    var e = global_constant[E_LAST]()[b] - TW + 1 + m
                    var f = PairAnnihilation._basis(X_HARD + t * TW - e, dlnE)
                    for i in range(ni):
                        var c = pd(self.hard_coef).unsafe_offset(
                            i * HARD_LDA + b * TW + m
                        )
                        var rest = 0.0
                        var total = 0.0
                        for n in range(N_TERMS):
                            total += c[unsafe_offset=n * N_EBLOCK * TW] * f[n]
                        for n in range(N_TERMS - 2, need - 1, -2):
                            rest += (
                                c[unsafe_offset=n * N_EBLOCK * TW] * f[n]
                                + c[unsafe_offset=(n + 1) * N_EBLOCK * TW]
                                * f[n + 1]
                            )
                            if abs(rest) > HARD_TOL * total:
                                need = n + 2
                                break
            self.hard_terms[t] = need

    @staticmethod
    def _deposit(S: _Spectra, p: Int, n_ph: Float64, e_ph: Float64):
        """The photons go to the two grid points around their mean energy k_bar.
        The fractions 1 - w and w, with (1 - w) k_l + w k_l+1 = k_bar, keep
        their number and energy."""
        if n_ph <= 0.0:
            return
        var l: Int
        var w: Float64
        l, w = grid_share(
            e_ph / n_ph,
            pd(S.kl),
            Float64(X_LOW) * S.dlnE,
            S.dlnE,
            S.top - X_LOW,
        )
        var m = l + X_LOW - S.x0[p]
        if m >= 0 and m < S.n[p]:
            pd(S.val)[unsafe_offset=S.off[p] + m] += (1.0 - w) * n_ph
        if m + 1 >= 0 and m + 1 < S.n[p]:
            pd(S.val)[unsafe_offset=S.off[p] + m + 1] += w * n_ph

    def fill_pair(self, S: _Spectra, p: Int, mut nodes: Vec):
        """The sinks take R_ij. So the code normalizes the spectrum to the
        photon number 2 R_ij of the rate. The quadrature holds the number to
        1e-9."""
        var gp = S.gam[p % S.ni]
        var gm = S.gam[S.partner[p // S.ni]]
        var r = ann_rate(gp, gm, self.gl_mu, self.gl_w)
        if gm == 1.0:
            # Both particles are at rest, so the photons are the 511 keV line.
            PairAnnihilation._deposit(S, p, 2.0 * r, 2.0 * r)
        elif gp == 1.0:
            self._at_rest(S, p, gm)
        else:
            self._quadrature(S, p, gp, gm, nodes)
        var total = 0.0
        for m in range(S.n[p]):
            total += S.val[S.off[p] + m]
        for m in range(S.n[p]):
            pd(S.val)[unsafe_offset=S.off[p] + m] *= 2.0 * r / total

    def _at_rest(self, S: _Spectra, p: Int, gr: Float64):
        """One particle is at rest (gamma_r = gr), so eq. 41 gives the photons
        in closed form between the bin edges. Here 1 + gamma_r - k_U = k_L holds
        exactly."""
        var kL: Float64
        var kU: Float64
        kL, _, _, kU = ann_k_limits(1.0, gr)
        var k_lo = kL
        var d_lo = 1.0 + gr - kL
        var m = S.x0[p] - X_LOW
        while k_lo < kU:
            while S.edge[m] <= k_lo:
                m += 1
            var top = S.edge[m] >= kU
            var k_hi = kU if top else S.edge[m]
            var d_hi = kL if top else 1.0 + gr - k_hi
            var n_bin: Float64
            var e_bin: Float64
            n_bin, e_bin = ann_at_rest_segment(k_lo, k_hi, gr, d_lo, d_hi)
            PairAnnihilation._deposit(S, p, n_bin, e_bin)
            k_lo = k_hi
            d_lo = d_hi

    def _quadrature(
        self,
        S: _Spectra,
        p: Int,
        gp: Float64,
        gm: Float64,
        mut nodes: Vec,
    ):
        var kL: Float64
        var km: Float64
        var kp: Float64
        var kU: Float64
        kL, km, kp, kU = ann_k_limits(gp, gm)
        # The features at the peaks and the limits are ~1 wide in k. So the
        # segments also end at the distances 1, 10, 100, ... from each of them.
        var kT = 0.5 * (gp + gm)
        nodes.clear()
        nodes.append(kL)
        nodes.append(kU)
        for kf in [kL, km, kp, kT, kU]:
            if kf >= kL and kf <= kU:
                if kf > kL and kf < kU:
                    nodes.append(kf)
                var step = 1.0
                while step < kf:
                    for k in [kf - step, kf + step]:
                        if k > kL and k < kU:
                            nodes.append(k)
                    step *= 10.0
        var m = S.x0[p] - X_LOW
        while S.edge[m] <= kL:
            m += 1
        var m_hi = m
        while S.edge[m_hi] < kU:
            nodes.append(S.edge[m_hi])
            m_hi += 1
        sort(nodes)
        var gcm_min: Float64
        var gcm_max: Float64
        gcm_min, gcm_max = gcm_limits(gp, gm)
        var pref = PI_RE2 / (beta_gamma(gp) * gp * beta_gamma(gm) * gm)
        var g_big = max(gp, gm)
        var g_small = min(gp, gm)
        # A photon bin gives its photons to the grid once. If each segment gives
        # them on its own, the shares depend on where the nodes above cut a bin.
        var n_bin = 0.0
        var e_bin = 0.0
        for seg in range(len(nodes) - 1):
            var k_lo = nodes[seg]
            var k_hi = nodes[seg + 1]
            if k_hi <= k_lo:
                continue
            # Segments at least twice their length away from the limits and
            # peaks are smooth. The limits and peaks are the kinks of the
            # spectrum, which vanishes linearly at the limits.
            var dist = 1.0e300
            for kf in [kL, km, kp, kT, kU]:
                if kf >= kL and kf <= kU:
                    dist = min(dist, max(k_lo - kf, kf - k_hi, 0.0))
            var smooth = dist >= 2.0 * (k_hi - k_lo)
            var nq = NQ_SMOOTH if smooth else NQ
            # The spectrum is symmetric in k and in the energy of the other
            # photon, y = gamma_+ + gamma_- - k. Above kT, the nodes are in y,
            # which is small near the hard photon. In k, the nodes round to
            # ulp(k), but the peak is only beta_+ gamma_+ wide. The energy of
            # the photons then misses that of the pair by up to 2e-4 at
            # gamma_- = 3e14. The kinks at k_U and at the peak k_- of the hard
            # photon are at y = k_L and k_+. From the rounded k_U and k_-, the
            # segment ends miss them (by 6e-6 and 2e-6 in the energy).
            var mirror = k_lo >= kT
            var x_lo = k_lo
            var x_hi = k_hi
            if mirror:
                x_lo = kL if k_hi >= kU else (
                    kp if k_hi == km else (g_big - k_hi) + g_small
                )
                x_hi = kp if k_lo == km else (g_big - k_lo) + g_small
            var n_seg = 0.0
            var e_seg = 0.0
            for q in range(nq):
                var t = self.sl[q] if smooth else self.cl[q]
                var wt = self.sw[q] if smooth else self.cw[q]
                var x = x_lo + (x_hi - x_lo) * t
                var emis = _emissivity(x, gp, gm, gcm_min, gcm_max, pref)
                var dn = emis * (x_hi - x_lo) * wt
                n_seg += dn
                e_seg += dn * x
            n_bin += n_seg
            e_bin += (
                g_big * n_seg - e_seg
            ) + g_small * n_seg if mirror else e_seg
            if k_hi >= kU or k_hi >= S.edge[m]:
                PairAnnihilation._deposit(S, p, n_bin, e_bin)
                n_bin = 0.0
                e_bin = 0.0
                m += 1

    def _far_weights(mut self):
        """The partners from J on have the moments
        M_p = sum_j (w_j / gamma_j) (gamma_J / gamma_j)^p. All terms are
        positive, so the sums from the top down lose no digits."""
        comptime W = WD
        var rho = pd(self.rho).unsafe_load[width=W]()
        var coef = pd(self.far_coef)
        var mp = SIMD[DType.float64, W](0.0)
        var mm = SIMD[DType.float64, W](0.0)
        count_ops(OPS_BLOCK, self.nl * 2 * W)
        for j in range(self.nl - 1, -1, -1):
            var u = 1.0 / self.gam[j]
            mp = mp.fma(rho, SIMD[DType.float64, W](self.wp[j] * u))
            mm = mm.fma(rho, SIMD[DType.float64, W](self.wm[j] * u))
            if j % TW != 0:
                continue
            count_ops(OPS_BLOCK, 2 * NF * W)
            var fp = SIMD[DType.float64, W](0.0)
            var fm = SIMD[DType.float64, W](0.0)
            for p in range(NF):
                var c = coef.unsafe_offset(p * W).unsafe_load[width=W]()
                fp = c.fma(SIMD[DType.float64, W](mp[p]), fp)
                fm = c.fma(SIMD[DType.float64, W](mm[p]), fm)
            pd(self.far_p).unsafe_offset(j // TW * W).unsafe_store(fp)
            pd(self.far_m).unsafe_offset(j // TW * W).unsafe_store(fm)

    def _near_densities(mut self):
        """The factor dens_f fits the densities of the pairs and the weights of
        the far partners."""
        comptime W = WD
        var ni = self.i_exact + 1
        var wp = pd(self.wp)
        var wm = pd(self.wm)
        comptime NFAR = NEAR_TOP // TW * W
        self.dens_f = power_of_2(
            largest(wp, ni)
            * max(largest(wm, NEAR_TOP), largest(pd(self.far_m), NFAR))
            + largest(wm, ni)
            * max(largest(wp, NEAR_TOP), largest(pd(self.far_p), NFAR)),
            DENS_TOP,
        )
        for i in range(ni):
            var fp = self.dens_f * wp[unsafe_offset=i]
            var fm = self.dens_f * wm[unsafe_offset=i]
            var d = pf(self.dens).unsafe_offset(i * NEAR_TOP)
            for j in range(i // W * W, NEAR_TOP, W):
                d.unsafe_offset(j).unsafe_store(
                    (
                        fp * wm.unsafe_offset(j).unsafe_load[width=W]()
                        + fm * wp.unsafe_offset(j).unsafe_load[width=W]()
                    ).cast[DType.float32]()
                )
            d[unsafe_offset=i] = Float32(fp * wm[unsafe_offset=i])

    def _near_tile(self, t: Int):
        comptime W = WD
        comptime V = SIMD[DType.float32, TW]
        var ni = self.i_exact + 1
        var v = pf(self.near_val).unsafe_offset(self.near_off[t])
        count_ops(OPS_KERNEL, (self.near_off[t + 1] - self.near_off[t]) // 2)
        var sum = SIMD[DType.float64, TW](0.0)
        # With W sums, the multiply-adds do not wait for each other.
        var part = Array[V, W](fill=0.0)
        var terms = 0
        for i in range(ni):
            var j0 = self.near_j0[t * ni + i]
            var J = self.near_j1[t * ni + i]
            if J == 0:
                continue
            var far = self.dens_f * (
                self.wp[i]
                * pd(self.far_m)
                .unsafe_offset(J // TW * W)
                .unsafe_load[width=W]()
                + self.wm[i]
                * pd(self.far_p)
                .unsafe_offset(J // TW * W)
                .unsafe_load[width=W]()
            )
            var d = pf(self.dens).unsafe_offset(i * NEAR_TOP)
            for j in range(j0, J, W):
                comptime for k in range(W):
                    part[k] = (
                        v.unsafe_offset(k * TW)
                        .unsafe_load[width=TW]()
                        .fma(V(d[unsafe_offset=j + k]), part[k])
                    )
                v = v.unsafe_offset(W * TW)
            comptime for q in range(NF):
                part[q] = (
                    v.unsafe_offset(q * TW)
                    .unsafe_load[width=TW]()
                    .fma(V(Float32(far[q])), part[q])
                )
            v = v.unsafe_offset(NF * TW)
            terms += J - j0 + NF
            if terms >= NEAR_TERMS:
                _add_parts(part, sum)
                terms = 0
        _add_parts(part, sum)
        pd(self.tout).unsafe_offset(t * TW).unsafe_store(sum / self.dens_f)

    def _hard_tiles(self):
        """The near partners read across the blocks of distances, which follow
        each other in e (E_LAST)."""
        comptime W = WD
        var n_hard = len(self.hard_terms)
        if n_hard == 0:
            return
        var nl = self.nl
        var ni = self.i_exact + 1
        var hp = pd(self.hard_p)
        var hm = pd(self.hard_m)
        for k in range(0, HARD_ROWS, W):
            hp.unsafe_offset(k).unsafe_store(SIMD[DType.float64, W](0.0))
            hm.unsafe_offset(k).unsafe_store(SIMD[DType.float64, W](0.0))
        gemv_block_rows[DType.float64, W](
            pd(self.hard_coef),
            HARD_LDA,
            0,
            ni,
            pd(self.wp),
            1.0,
            hp,
            0,
            HARD_ROWS,
        )
        gemv_block_rows[DType.float64, W](
            pd(self.hard_coef),
            HARD_LDA,
            0,
            ni,
            pd(self.wm),
            1.0,
            hm,
            0,
            HARD_ROWS,
        )
        var top = nl + NEAR_TOP
        var basis = pd(self.basis)
        var cp = pd(self.coef_p)
        var cm = pd(self.coef_m)
        for j in range(X_HARD - 1, nl):
            var up = self.wp[j] / self.gam[j]
            var um = self.wm[j] / self.gam[j]
            for n in range(self.hard_terms[max(j - X_HARD - TW, 0) // TW]):
                var f = basis[unsafe_offset=n * top + j]
                cp[unsafe_offset=n * nl + j] = f * up
                cm[unsafe_offset=n * nl + j] = f * um
        for t in range(n_hard):
            var x0 = X_HARD + t * TW
            var J = x0 + TW + FAR_GAP
            var jhi = min(J, nl)
            var a0 = SIMD[DType.float64, TW](0.0)
            var a1 = SIMD[DType.float64, TW](0.0)
            var a2 = SIMD[DType.float64, TW](0.0)
            var a3 = SIMD[DType.float64, TW](0.0)
            for n in range(0, self.hard_terms[t], 2):
                var p0 = hp.unsafe_offset(n * N_EBLOCK * TW)
                var m0 = hm.unsafe_offset(n * N_EBLOCK * TW)
                var p1 = p0.unsafe_offset(N_EBLOCK * TW)
                var m1 = m0.unsafe_offset(N_EBLOCK * TW)
                count_ops(OPS_KERNEL, 4 * TW * max(jhi - x0 + 1, 0))
                for j in range(x0 - 1, jhi):
                    var e = x0 - j + E_ZERO
                    a0 = _load8(p0, e).fma(
                        _all8(cm[unsafe_offset=n * nl + j]), a0
                    )
                    a1 = _load8(m0, e).fma(
                        _all8(cp[unsafe_offset=n * nl + j]), a1
                    )
                    a2 = _load8(p1, e).fma(
                        _all8(cm[unsafe_offset=(n + 1) * nl + j]), a2
                    )
                    a3 = _load8(m1, e).fma(
                        _all8(cp[unsafe_offset=(n + 1) * nl + j]), a3
                    )
                if J >= nl:
                    continue
                count_ops(OPS_KERNEL, 4 * TW * NF)
                var fp = pd(self.far_p).unsafe_offset(J // TW * W)
                var fm = pd(self.far_m).unsafe_offset(J // TW * W)
                for q in range(NF):
                    var j = J + global_constant[FAR]()[q]
                    var e = x0 - j + E_ZERO if q < NF - 1 else 0
                    var b0 = basis[unsafe_offset=n * top + j]
                    var b1 = basis[unsafe_offset=(n + 1) * top + j]
                    var u = fp[unsafe_offset=q]
                    var v = fm[unsafe_offset=q]
                    a0 = _load8(p0, e).fma(_all8(b0 * v), a0)
                    a1 = _load8(m0, e).fma(_all8(b0 * u), a1)
                    a2 = _load8(p1, e).fma(_all8(b1 * v), a2)
                    a3 = _load8(m1, e).fma(_all8(b1 * u), a3)
            pd(self.tout).unsafe_offset((N_NEAR + t) * TW).unsafe_store(
                (a0 + a1) + (a2 + a3)
            )

    def _sink_rows(self, b: Int):
        var pos = b >= self.ngb
        var r0 = (b - self.ngb if pos else b) * GEMV_ROWS
        var r1 = min(r0 + GEMV_ROWS, self.nl)
        var w = pd(self.wm if pos else self.wp)
        var slow = pd(self.slow_pos if pos else self.slow_ele)
        var fast = pd(self.fast_pos if pos else self.fast_ele)
        gemv_rows(self.R_slow, w, 1.0, slow, r0, r1)
        gemv_rows(
            self.R_fast,
            w.unsafe_offset(self.i_exact + 1),
            1.0,
            fast,
            r0,
            r1,
        )

    def _add_sinks(mut self):
        for j in range(self.nl):
            self.Gamma_ele[j] = self.slow_ele[j] + self.fast_ele[j]
            self.Gamma_pos[j] = self.slow_pos[j] + self.fast_pos[j]

    def step_tasks(self) -> Int:
        return 1 + 2 * self.ngb + N_NEAR

    def start_step(mut self, dat: AM3Arrays, ele: Vec, pos: Vec) -> List[Int]:
        if self.verbose:
            print("computing e+e- annihilation")
        var nl = dat.nbins_lep
        var dlnE = dat.dlnE
        resize_zero(self.wp, max(nl, NEAR_TOP))
        resize_zero(self.wm, max(nl, NEAR_TOP))
        var any_p = False
        var any_m = False
        for i in range(nl):
            self.wp[i] = pos[i] * dlnE
            self.wm[i] = ele[i] * dlnE
            any_p = any_p or self.wp[i] != 0.0
            any_m = any_m or self.wm[i] != 0.0
        fill_zero(self.q_gamma)
        if not self.ready(dat):
            fill_zero(self.Gamma_ele)
            fill_zero(self.Gamma_pos)
            return []
        if not any_p or not any_m:
            # Each charge annihilates on the other one, also where it has no
            # particles yet at the start of the step. The step can inject
            # particles there.
            for b in range(2 * self.ngb):
                self._sink_rows(b)
            self._add_sinks()
            return []
        self._far_weights()
        self._near_densities()
        self.dlnE = dlnE
        return [self.step_tasks(), self.step_tasks() + 1]

    def step_task(self, task: Int):
        """The costliest tasks come first, so that no thread starts a long task
        last."""
        if task == 0:
            self._hard_tiles()
        elif task <= 2 * self.ngb:
            self._sink_rows(task - 1)
        else:
            self._near_tile(task - 1 - 2 * self.ngb)

    def finish_step(mut self):
        self._add_sinks()
        var top = len(self.tout)
        for l in range(self.ng):
            var m = l - self.x_pho - X_LOW
            if m >= 0 and m < top:
                self.q_gamma[l] = self.tout[m]
        self._add_fast_pairs()
        for l in range(self.ng):
            self.q_gamma[l] /= self.dlnE

    def _add_fast_pairs(mut self):
        """Each fast particle j gives one photon per annihilation with a fast
        partner i, at k = gamma_j + h_i - h_j (eq. 59), with
        h = gamma (1 - beta) / 2. All its photons go to the grid at their mean
        energy."""
        var i0 = self.i_exact + 1
        var p0 = 0.0
        var p1 = 0.0
        var m0 = 0.0
        var m1 = 0.0
        for i in range(i0, self.nl):
            var g = self.gam[i]
            var f = 0.5 / ((g + beta_gamma(g)) * g)
            p0 += f * self.wp[i]
            p1 += f * self.wp[i] * Float64(i)
            m0 += f * self.wm[i]
            m1 += f * self.wm[i] * Float64(i)
        for j in range(i0, min(self.nl, self.ng - self.x_pho)):
            var g = self.gam[j]
            var h = 0.5 / (g + beta_gamma(g))
            var a = self.fast_a[j]
            var b = self.fast_b[j]
            var n_ph = (
                self.wm[j] * self.fast_ele[j] + self.wp[j] * self.fast_pos[j]
            )
            var de = self.wm[j] * (a * p0 + b * p1 - h * self.fast_ele[j])
            de += self.wp[j] * (a * m0 + b * m1 - h * self.fast_pos[j])
            var l = self.x_pho + j
            var up = 1 if de > 0.0 else -1
            var w = de / (self.gam[j + up] - g)
            self.q_gamma[l] += n_ph - w
            if l + up < self.ng:
                self.q_gamma[l + up] += w
