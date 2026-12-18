"""Compton scattering of photons by slow e+- (gamma below GAMMA_SLOW = 10).

AM3's inverse-Compton kernel (Jones 1968) holds for gamma >> 1. At
gamma = 1.22, it makes 0.64 photons for each photon that it scatters. Below
GAMMA_SLOW, SlowCompton takes the exact kernel of Sarkar, Chluba & Lee (2019,
SCL19, eqs. 11-13) for isotropic photons and e+-. Below g0 w0 = DOPPLER_LIMIT,
where the terms of that form cancel, it takes their Doppler kernel (eq. 18),
which leaves out recoil. The derivations are in
tests/literature_checks/slow_compton/README.md.
  * A scattering takes a photon of the energy w0 (in m_e c^2) and an e+- of
    the Lorentz factor g0 to the photon energy w and the Lorentz factor
    g0 + w0 - w. The kernel P(w0 -> w; g0) is the rate per unit w, in units of
    sigma_T c times the densities, for isotropic photons and e+-. Its
    integral is the mean cross section Sigma_0 of SCL19 (eq. 23).
  * The photons of a bin come in at its grid energy, and so do the e+-. The
    scattered photon and the recoiling e+- go to the two grid points around
    their energies, with the shares that keep their number and energy. So the
    photons lose exactly the energy that the e+- take. The quadrature cells
    end at the grid points of both, where the shares have kinks, and at the
    branches of the kernel.
  * The sums of a step read the shares as Float32 (KERNEL_EXP). The sink of a
    photon bin is the sum of its stored shares, so a step keeps the number of
    the photons exactly, and their energy to about 1e-7.
  * Above FAR_W0, a photon scatters in the Klein-Nishina regime, and its
    photon and its e+- spread over all bins down to about m_e c^2 / 2. Far
    below the photon, the shares are smooth in its energy. So there a fit
    replaces them, and running sums over the photons give its products
    (_FarFit). These shares are 0.7 of all, and 0.8 of the sums of a step.
  * The shares that stay in their bin change nothing, so the kernels leave
    them out. The photon sink counts only the photons that leave their bin.
  * The moves of an e+- to the next bin below and above add up to a net rate
    that keeps the mean energy change. The solver takes a net move down as
    its inverse-Compton cooling of these bins (SolverAlgorithm.slow_ic),
    which it treats implicitly. A net move up, and the moves by two bins or
    more, enter the solver's step too. Their rates are a sink of each bin
    (SolverAlgorithm.slow_move). The e+- that they take out of the bins over
    the step are a source of their target bins (move_shares,
    SimulationManager._evolve_moving). So the steady state does not depend
    on the time step, and a step brings into the bins the e+- that it takes
    out.

Limits:
  * The kernel holds for isotropic photons and e+-.
  * The code leaves out induced scattering, the factors 1 + n of SCL19's eq. 2
    with the photon occupation number n. It also leaves out double Compton
    scattering, in which the e+- emits a second photon.
  * The net move of an e+- to the next bins keeps its mean change of energy. It
    leaves out the spread of the energies (diffusion) between neighboring
    bins.
  * The e+- of bins 0 and 1 (gamma < 1.16) are the cold ones
    (model/cold_pairs.mojo), which scatter at rest with the kernel of the gas.
"""

from std.builtin.globals import global_constant
from std.math import ceil, fma, ldexp, sqrt
from am3_mojo.model.arrays import AM3Arrays
from am3_mojo.utils.buffers import (
    F32Ptr,
    FPtr,
    Vec,
    VecF,
    VecI,
    fill_zero,
    nonzero_range,
    pd,
    pf,
    vp,
    resize_zero,
    zeros,
    zerosf,
    zerosi,
)
from am3_mojo.model.lepton_deposit import FIRST_LEPTON_BIN
from am3_mojo.utils.count import OPS_BLOCK, OPS_KERNEL, OPS_PAIR, count_ops
from am3_mojo.utils.libm import c_asin, c_exp, c_expm1, c_log
from am3_mojo.utils.parallel import parallel_run
from am3_mojo.utils.specfun import gauss_legendre
from am3_mojo.utils.vmath import v_log

comptime GAMMA_SLOW: Float64 = 10.0
# The photons of a step come in N_PARTS parts of the photon bins, which the
# step runs as tasks of their own. Each part writes its own bins, so the results
# do not depend on the threads.
comptime N_PARTS = 8
# The tables of a step hold the entries of the kernels times 2^KERNEL_EXP, as
# Float32. The factor keeps the smallest entries (6e-46 on the default grids)
# normal numbers. The quadratures give the entries to about 2.4e-6 of the
# largest of their row (tests/literature_checks/slow_compton/README.md). So
# their rounding to Float32 (6e-8) loses nothing that they hold, and the memory
# of a step's sums halves.
comptime KERNEL_EXP = 64
# A quadrature cell has N_NODES nodes and is at most CELL wide in ln w. Rows
# of w0 from 1e-8 to 1e4 and g0 from 1.22 to 9.97, computed in this way with
# at least 30 digits, give the sum of their cross sections, Sigma_0, to 2e-7.
# For five of them, rows of cells 10 times smaller and 7 parts at the edges
# (EDGE_LEVELS) are the reference. The entries of the photons and of the e+-
# differ from it by at most 2.4e-6 of the largest entry of their row, and the
# sinks by at most 2.6e-7 of their value.
comptime N_NODES = 4
comptime CELL = 0.1
# A cell up to CELL_RATIO = e^CELL (1 - 1e-12) takes one piece without a
# logarithm. A wider one takes ceil(ln(b / a) / CELL - CELL_SLACK) pieces, so
# that the rounding of a cell CELL wide does not split it.
comptime CELL_RATIO = 1.1051709180745426
comptime CELL_SLACK = 1e-9
comptime CUTS_GUESS = 64
# A photon of the energy w0 above FAR_W0 (in m_e c^2, 15 MeV) scatters in the
# Klein-Nishina regime. Its photon and its e+- spread over all bins from about
# m_e c^2 / 2 up to w0. For a bin k that photons move into, the shares of the
# photon bins l >= b(k) = max(far_from, k + FAR_GAP) are smooth functions of
# w0. So a fit (_FarFit) replaces them by sums of the powers x^(n + 1),
# n < FAR_TERMS, of x = w0(b(k)) / w0(l), with coefficients of their own. An
# e+- of the bin m counts as the photon bin m + ind_min_energy_pho of its
# energy, so both kinds share the powers. A step takes FAR_TERMS running sums
# of these powers over the photons, for all bins k at once. A fit can miss a
# share by more than FAR_TOL of the largest share of its row. The shares of
# its bin k then stay in the tables. (The quadratures give the shares to
# 2.4e-6 of the largest one.) On the default grids, all fits hold to 1.7e-7.
# They take the photon number and energy of the shares that they replace,
# which the sinks then count. Here far_from is the first photon bin at or
# above FAR_W0, and the fit is by least squares. The next figures are for the
# four scenarios of the benchmark, in the bins above 1e-6 of the peak. The
# fits change the photon rates of this scattering (AM3.get_t_photon_compton)
# by at most 3e-9 of a bin, and the other outputs by at most 4e-11.
comptime FAR_W0: Float64 = 30.0
comptime FAR_GAP = 10
comptime FAR_TERMS = 8
comptime FAR_TOL: Float64 = 1e-6
comptime FarV = SIMD[DType.float64, FAR_TERMS]
comptime EDGE_LEVELS = 4
comptime EDGE_RATIO = 0.1
# Below |x| = SERIES_X, S(x) and F(x) / x take their series (12 terms, to
# 3e-18).
comptime SERIES_X: Float64 = 0.05
# Below g0 w0 = DOPPLER_LIMIT, the kernel is SCL19's Doppler kernel (eq. 18).
# The general kernel sums terms of order 1 / w0 that cancel, and loses
# 2.5e-16 / w0 to 1e-15 / w0 of its peak. The Doppler kernel leaves out recoil.
# At the top end of its support, it misses 5.7 g0 w0 of the peak at g0 = 1.22
# and 4.1 g0 w0 at g0 = 9.97. At this limit, both stay within 2.5e-7 of the
# peak.
comptime DOPPLER_LIMIT: Float64 = 4e-8
comptime S_SERIES: Array[Float64, 12] = [
    1.0,
    -1.0 / 6.0,
    3.0 / 40.0,
    -5.0 / 112.0,
    35.0 / 1152.0,
    -63.0 / 2816.0,
    231.0 / 13312.0,
    -143.0 / 10240.0,
    6435.0 / 557056.0,
    -12155.0 / 1245184.0,
    46189.0 / 5505024.0,
    -88179.0 / 12058624.0,
]
comptime F_SERIES: Array[Float64, 12] = [
    -2.0 / 3.0,
    1.0 / 5.0,
    -3.0 / 28.0,
    5.0 / 72.0,
    -35.0 / 704.0,
    63.0 / 1664.0,
    -77.0 / 2560.0,
    429.0 / 17408.0,
    -6435.0 / 311296.0,
    12155.0 / 688128.0,
    -46189.0 / 3014656.0,
    88179.0 / 6553600.0,
]


comptime F64v[W: Int] = SIMD[DType.float64, W]
comptime Nodes = F64v[N_NODES]


@always_inline
def _series[W: Int](c: Array[Float64, 12], x: F64v[W]) -> F64v[W]:
    var s = F64v[W](c[11])
    for k in range(10, -1, -1):
        s = s * x + c[k]
    return s


@always_inline
def scl_SF[W: Int](x: F64v[W]) -> Tuple[F64v[W], F64v[W]]:
    """S(x) = asinh(sqrt x) / sqrt x (asin(sqrt -x) / sqrt -x for x < 0) and
    F(x) / x = (S(x) - sqrt(1 + x)) / x (SCL19, eqs. 11e and 11f)."""
    var small = abs(x).lt(SERIES_X)
    var s_lo = F64v[W](0.0)
    var f_lo = F64v[W](0.0)
    if small.reduce_or():
        s_lo = _series[W](global_constant[S_SERIES](), x)
        f_lo = _series[W](global_constant[F_SERIES](), x)
        if small.reduce_and():
            return (s_lo, f_lo)
    var r = sqrt(abs(x))
    # x >= -1. Rounding can take it a little below, where 1 + x is 0.
    var q = sqrt(max(1.0 + x, 0.0))
    # asinh r = ln(r + sqrt(1 + r^2)). Here r > 0.22, so the sum loses no
    # digits.
    var s = v_log[W](r + q) / r
    var neg = x.lt(0.0) & ~small
    if neg.reduce_or():
        for i in range(W):
            if neg[i]:
                s[i] = c_asin(min(r[i], 1.0)) / r[i]
    return (small.select(s_lo, s), small.select(f_lo, (s - q) / x))


struct Support(Copyable, Movable):
    var lo: Float64
    var hi: Float64
    var wc: Float64
    var b1: Float64
    var b2: Float64

    def __init__(out self, w0: Float64, g0: Float64, p0: Float64):
        self.lo = (g0 - p0) * w0 / (g0 + p0 + 2.0 * w0)
        self.wc = (g0 + p0) * w0 / (g0 - p0 + 2.0 * w0)
        self.hi = g0 + w0 - 1.0 if w0 > 0.5 * (1.0 + p0 - g0) else self.wc
        self.b1 = min(self.wc, w0)
        self.b2 = max(self.wc, w0)


@always_inline
def _G[
    W: Int
](
    a0: F64v[W],
    a: F64v[W],
    k: F64v[W],
    w0: Float64,
    w: F64v[W],
    lp: Float64,
    lm: F64v[W],
) -> F64v[W]:
    var k2 = k * k
    var ia = 1.0 / a
    var ia0 = 1.0 / a0
    var sp: F64v[W]
    var fp: F64v[W]
    var sm: F64v[W]
    var fm: F64v[W]
    sp, fp = scl_SF[W](k2 * lp * ia * ia)
    sm, fm = scl_SF[W](k2 * lm * ia0 * ia0)
    var ww = 1.0 + w * w0
    var d = (a - a0) / (w * w0)
    var t1 = 2.0 + d * d * ww
    var t2 = 2.0 * (sp * ia - sm * ia0)
    var t3 = ww * k2 * (fp * ia * ia * ia - fm * ia0 * ia0 * ia0)
    return k * (t1 + t2 + t3)


struct Kernel(Copyable, Movable):
    """P(w0 -> w; g0) of SCL19 (eqs. 12 and 13, with G of eq. 11a) for one w0
    and g0, per unit w and in units of sigma_T c times the densities. Below
    g0 w0 = DOPPLER_LIMIT, it is SCL19's Doppler kernel P_D (eq. 18) on the
    support 1 / t_m < w / w0 < t_m. The struct computes the parts that do not
    depend on w once."""

    var w0: Float64
    var g0: Float64
    var p0: Float64
    var gp0: Float64
    var lp: Float64
    var pre: Float64
    # kappa_1 = k1 (w - w_min) / (p0 + w0 + w + p), because the form
    # (p0 - p + w0 + w) / 2 of SCL19 cancels when w0 >> 1.
    var k1: Float64
    var sup: Support
    var doppler: Bool
    var ln_tm: Float64
    var dA: Float64
    var dB: Float64
    var dC: Float64
    var dD: Float64

    def __init__(out self, w0: Float64, g0: Float64):
        self.w0 = w0
        self.g0 = g0
        self.p0 = sqrt((g0 - 1.0) * (g0 + 1.0))
        self.gp0 = g0 + self.p0
        self.lp = self.p0 * self.p0 + 2.0 * g0 * w0 + w0 * w0
        self.pre = 3.0 / (8.0 * g0 * self.p0 * w0 * w0)
        self.k1 = g0 + self.p0 + 2.0 * w0
        self.sup = Support(w0, g0, self.p0)
        self.doppler = g0 * w0 < DOPPLER_LIMIT
        self.ln_tm = 0.0
        self.dA = 0.0
        self.dB = 0.0
        self.dC = 0.0
        self.dD = 0.0
        if self.doppler:
            var p2 = self.p0 * self.p0
            var p5 = p2 * p2 * self.p0
            # t_m = (g0 + p0) / (g0 - p0) = (g0 + p0)^2.
            var tm = self.gp0 * self.gp0
            self.pre = 3.0 / (8.0 * w0)
            self.ln_tm = 2.0 * c_log(self.gp0)
            self.dA = (3.0 + 2.0 * p2) / (2.0 * p5 * self.p0)
            self.dB = (3.0 + 3.0 * p2 + p2 * p2) / (g0 * p5)
            self.dC = 1.0 / (4.0 * p5 * self.p0)
            self.dD = 10.0 + 8.0 * p2 + 4.0 * p2 * p2
            self.sup.lo = w0 / tm
            self.sup.hi = w0 * tm
            self.sup.wc = self.sup.hi
            self.sup.b1 = w0
            self.sup.b2 = w0

    @always_inline
    def at[W: Int](self, w: F64v[W], wmid: Float64) -> F64v[W]:
        """The point wmid of a piece of a quadrature cell picks the zone, which
        the pieces do not cross."""
        var inside = w.ge(self.sup.lo) & w.le(self.sup.hi) & w.gt(0.0)
        if self.doppler:
            var t = w / self.w0
            var body = (1.0 + t) * (
                self.dA * (abs(v_log[W](t)) - self.ln_tm) + self.dB
            ) - self.dC * abs(1.0 - t) * (1.0 + t * (self.dD + t)) / t
            return inside.select(self.pre * body, 0.0)
        var w0 = self.w0
        var p0 = self.p0
        var d = w0 - w
        var p2 = p0 * p0 + 2.0 * self.g0 * d + d * d
        var ok = inside & p2.gt(0.0)
        var p = sqrt(ok.select(p2, 1.0))
        var lm = p0 * p0 - 2.0 * self.g0 * w + w * w
        var val: F64v[W]
        var head_on = wmid < self.sup.b2 and self.sup.wc > w0
        if wmid < self.sup.b1 or head_on:
            # wb and wb0 have the product w w0 and the ratio
            # (g + p) / (g0 + p0).
            var r = sqrt((self.g0 + d + p) / self.gp0)
            var s = sqrt(w * w0)
            if wmid < self.sup.b1:
                var k = self.k1 * (w - self.sup.lo) / (p0 + w0 + w + p)
                val = _G[W](s / r, s * r, k, w0, w, self.lp, lm)
            else:
                var k = 0.5 * (p - p0 + w + w0)
                val = _G[W](s * r, s / r, k, w0, w, self.lp, lm)
        elif wmid < self.sup.b2:
            val = _G[W](w, F64v[W](w0), F64v[W](p0), w0, w, self.lp, lm)
        else:
            val = _G[W](F64v[W](w0), w, p, w0, w, self.lp, lm)
        return ok.select(self.pre * val, 0.0)


@always_inline
def _moments(
    K: Kernel,
    lo: Float64,
    hi: Float64,
    e: Float64,
    x: Nodes,
    wt: Nodes,
    wmid: Float64,
) -> Tuple[Float64, Float64]:
    """The kernel can change its slope within 1e-3 of a piece from an edge e
    (near w_c). So the distances from e go in EDGE_LEVELS parts, each
    EDGE_RATIO of the one before. Each part takes the nodes in
    v = sqrt(|w - e|), in which a kernel that goes like the square root of
    |w - e| is smooth."""
    var below = e <= lo
    var near = (lo - e) if below else (e - hi)
    var outer = (hi - e) if below else (e - lo)
    var u = 0.5 * (x + 1.0)
    var num = 0.0
    var en = 0.0
    for level in range(EDGE_LEVELS):
        var inner = near
        if level < EDGE_LEVELS - 1:
            inner = max(near, outer * EDGE_RATIO)
        var v0 = sqrt(inner)
        var v1 = sqrt(outer)
        var v = v0 + (v1 - v0) * u
        var w = (e + v * v) if below else (e - v * v)
        var f = wt * (v1 - v0) * v * K.at[N_NODES](w, wmid)
        num += f.reduce_add()
        en += (f * w).reduce_add()
        if inner <= near:
            break
        outer = inner
    return (num, en)


@always_inline
def _piece(
    K: Kernel,
    lo: Float64,
    hi: Float64,
    el: Float64,
    er: Float64,
    x: Nodes,
    wt: Nodes,
) -> Tuple[Float64, Float64]:
    """The edges el and er are the ends of the support and the branches of the
    kernel, where it can go like the square root of the distance (an e+- left
    at rest). Within the width of the piece from one of them, the nodes follow
    the square root (_moments)."""
    var h = hi - lo
    var wmid = lo + 0.5 * h
    var near_l = lo - el < h
    var near_r = er - hi < h
    if near_l and near_r:
        var a = _moments(K, lo, wmid, el, x, wt, wmid)
        var b = _moments(K, wmid, hi, er, x, wt, wmid)
        return (a[0] + b[0], a[1] + b[1])
    if near_l:
        return _moments(K, lo, hi, el, x, wt, wmid)
    if near_r:
        return _moments(K, lo, hi, er, x, wt, wmid)
    var w = lo + h * 0.5 * (x + 1.0)
    var f = 0.5 * h * wt * K.at[N_NODES](w, wmid)
    return (f.reduce_add(), (f * w).reduce_add())


@always_inline
def _shares(
    pts: Vec, x0: Float64, dx: Float64, mut k: Int
) -> Tuple[Float64, Float64]:
    """Each share takes its own split difference, x0 - pts[k] + dx or
    pts[k + 1] - x0 - dx. The e+- change their energy by as little as 1e-12,
    which the sum x0 + dx rounds away. And 1 minus a share close to 1 loses
    most of the other share. The rounded sum can lie on the other side of a
    point than x0 + dx, so the split difference decides k. The search starts
    at the k of the call before. The pieces of a row come in the order of
    their energies, so the search moves k by a step or two."""
    var n = len(pts)
    var x = x0 + dx
    if x < pts[0]:
        k = -1
        return (0.0, 0.0)
    if x >= pts[n - 1]:
        k = n - 1
        return (1.0, 0.0)
    k = min(max(k, 0), n - 2)
    while pts[k + 1] <= x:
        k += 1
    while pts[k] > x:
        k -= 1
    if k > 0 and (x0 - pts[k]) + dx < 0.0:
        k -= 1
    elif k + 2 < n and (pts[k + 1] - x0) - dx < 0.0:
        k += 1
    var span = pts[k + 1] - pts[k]
    return (((pts[k + 1] - x0) - dx) / span, ((x0 - pts[k]) + dx) / span)


def _first_above(pts: Vec, x: Float64) -> Int:
    var lo = 0
    var hi = len(pts)
    while lo < hi:
        var m = (lo + hi) // 2
        if pts[m] > x:
            hi = m
        else:
            lo = m + 1
    return lo


def _cuts(
    sup: Support, top: Float64, pho_pts: Vec, lep_pts: Vec
) -> List[Float64]:
    """Three lists each come in order: the ends of the support with the
    branches of the kernel, the photon grid points, and the energies
    w = top - gamma_m at which the e+- reach a grid point. So the function
    merges them."""
    var ends = List[Float64]()
    ends.append(sup.lo)
    if sup.b1 > sup.lo and sup.b1 < sup.hi:
        ends.append(sup.b1)
    if sup.b2 > sup.lo and sup.b2 < sup.hi:
        ends.append(sup.b2)
    ends.append(sup.hi)
    var k = _first_above(pho_pts, sup.lo)
    # The e+- energies top - w descend as w ascends, so the cuts go from the
    # highest grid point below top - lo down.
    var nl = len(lep_pts)
    var m = nl - 1
    while m >= 0 and not (top - lep_pts[m] > sup.lo):
        m -= 1
    var cuts = List[Float64](capacity=len(ends) + 2 * CUTS_GUESS)
    var e = 0
    while True:
        var best = ends[e] if e < len(ends) else Float64.max
        var src = 0 if e < len(ends) else -1
        if k < len(pho_pts) and pho_pts[k] < sup.hi and pho_pts[k] < best:
            best = pho_pts[k]
            src = 1
        if m >= 0 and top - lep_pts[m] < sup.hi and top - lep_pts[m] < best:
            best = top - lep_pts[m]
            src = 2
        if src < 0:
            break
        cuts.append(best)
        if src == 0:
            e += 1
        elif src == 1:
            k += 1
        else:
            m -= 1
    return cuts^


struct _Row(Copyable, Movable):
    var pho_lo: Int
    var pho: Vec
    var lep_lo: Int
    var lep: Vec
    var leave: Float64
    # The tolerance of the fits (_FarFit) needs the largest share of the
    # photons and of the e+-.
    var pmax: Float64
    var lmax: Float64

    def __init__(out self):
        self.pho_lo = 0
        self.pho = Vec()
        self.lep_lo = 0
        self.lep = Vec()
        self.leave = 0.0
        self.pmax = 0.0
        self.lmax = 0.0


def _abs_max(v: Vec) -> Float64:
    var x = 0.0
    for i in range(len(v)):
        x = max(x, abs(v[i]))
    return x


def _trimmed(row: Vec, skip: Int, mut lo: Int) -> Vec:
    var a = 0
    var b = len(row)
    while a < b and (row[a] == 0.0 or a == skip):
        a += 1
    while b > a and (row[b - 1] == 0.0 or b - 1 == skip):
        b -= 1
    lo = a
    var out = zeros(b - a)
    for i in range(b - a):
        out[i] = row[a + i] if a + i != skip else 0.0
    return out^


def slow_row(
    g0: Float64,
    w0: Float64,
    j: Int,
    l: Int,
    pho_pts: Vec,
    lep_pts: Vec,
    xq: Vec,
    xw: Vec,
) -> _Row:
    var r = _Row()
    var K = Kernel(w0, g0)
    ref sup = K.sup
    if not (sup.hi > sup.lo):
        return r^
    var x = Nodes()
    var wt = Nodes()
    for q in range(N_NODES):
        x[q] = xq[q]
        wt[q] = xw[q]
    var top = g0 + w0
    var cuts = _cuts(sup, top, pho_pts, lep_pts)
    var npts = len(pho_pts)
    var nl = len(lep_pts)
    var pho = zeros(npts)
    var lep = zeros(nl)
    var leave = 0.0
    var k = 0
    var m = nl - 1
    var edges: List[Float64] = [sup.lo, sup.b1, sup.b2, sup.hi]
    for i in range(1, 3):
        edges[i] = min(max(edges[i], sup.lo), sup.hi)
    var ie = 0
    for c in range(len(cuts) - 1):
        var a = cuts[c]
        var b = cuts[c + 1]
        if not (b > a):
            continue
        var n = 1
        if b > a * CELL_RATIO:
            n = max(1, Int(ceil(c_log(b / a) / CELL - CELL_SLACK)))
        var h = (b - a) / Float64(n)
        # The cuts hold the edges, so they lie at the ends of the cells.
        while edges[ie + 1] <= a:
            ie += 1
        for s in range(n):
            var moments = _piece(
                K,
                a + Float64(s) * h,
                b if s == n - 1 else a + Float64(s + 1) * h,
                edges[ie],
                edges[ie + 1],
                x,
                wt,
            )
            var num = moments[0]
            if not (num > 0.0):
                continue
            var wm = moments[1] / num
            var f0: Float64
            var f1: Float64
            f0, f1 = _shares(pho_pts, wm, 0.0, k)
            if k < 0:
                leave += num
            elif k == npts - 1:
                if k != l:
                    pho[k] += num
                    leave += num
            else:
                if k != l:
                    pho[k] += f0 * num
                    leave += f0 * num
                if k + 1 != l:
                    pho[k + 1] += f1 * num
                    leave += f1 * num
            # The e+- end at g0 + (w0 - wm). Those at or above the top grid
            # point go to the top bin, which the solver keeps empty. So they
            # leave the grid, as the gamma-gamma pairs above it do.
            var e0: Float64
            var e1: Float64
            e0, e1 = _shares(lep_pts, g0, w0 - wm, m)
            if m < 0:
                continue
            if m == nl - 1:
                lep[m] += num
            else:
                lep[m] += e0 * num
                lep[m + 1] += e1 * num
    r.pho = _trimmed(pho, l, r.pho_lo)
    r.lep = _trimmed(lep, j, r.lep_lo)
    r.leave = leave
    return r^


struct _BuildJob(Movable):
    var rows: Pointer[List[_Row], MutUntrackedOrigin]
    var pho_pts: Vec
    var lep_pts: Vec
    var j_lo: Int
    var nj: Int
    var npho: Int

    def __init__(
        out self,
        rows: Pointer[List[_Row], MutUntrackedOrigin],
        pho_pts: Vec,
        lep_pts: Vec,
        j_lo: Int,
        nj: Int,
    ):
        self.rows = rows
        self.pho_pts = pho_pts.copy()
        self.lep_pts = lep_pts.copy()
        self.j_lo = j_lo
        self.nj = nj
        self.npho = len(pho_pts)


def _build_work(job: Pointer[_BuildJob, MutUntrackedOrigin], t: Int, nt: Int):
    # Each thread writes only the rows of its own photon bins, through the
    # untracked pointer.
    ref J = job[]
    var xq = Vec()
    var xw = Vec()
    gauss_legendre(N_NODES, xq, xw)
    var l = t
    while l < J.npho:
        for jj in range(J.nj):
            var j = J.j_lo + jj
            var R = slow_row(
                J.lep_pts[j], J.pho_pts[l], j, l, J.pho_pts, J.lep_pts, xq, xw
            )
            R.pmax = _abs_max(R.pho)
            R.lmax = _abs_max(R.lep)
            J.rows[][jj * J.npho + l] = R^
        l += nt


struct _MoveJob(Movable):
    var sc: Pointer[SlowCompton, MutUntrackedOrigin]
    var pho: FPtr
    var egrid: FPtr
    var nl: Int
    var dl: Float64

    def __init__(
        out self,
        sc: Pointer[SlowCompton, MutUntrackedOrigin],
        pho: FPtr,
        egrid: FPtr,
        nl: Int,
        dl: Float64,
    ):
        self.sc = sc
        self.pho = pho
        self.egrid = egrid
        self.nl = nl
        self.dl = dl


def _move_work(job: Pointer[_MoveJob, MutUntrackedOrigin], t: Int, nt: Int):
    # Each thread writes only the rows of its own e+- bins, through the
    # untracked pointer.
    ref J = job[]
    ref S = J.sc[]
    var jj = t
    while jj < S.j_s - S.j_lo:
        S._moves_of(jj, J.pho, J.egrid, J.nl, J.dl)
        jj += nt


@inline(.never)
def _rounded_product(a: Float64, b: Float64) -> Float64:
    """A caller adds the product a b after its rounding. Otherwise the
    compiler fuses the product into the sum of a loop of its own, which rounds
    once."""
    return a * b


def _dot(v: FPtr, k: F32Ptr, n: Int) -> Float64:
    """A segment has about 140 entries, so the loop keeps 8 sums of 2 in
    flight. A multiply-add waits 4 cycles for the one before it in its sum."""
    count_ops(OPS_PAIR, n)
    comptime V = SIMD[DType.float64, 8]
    var s0 = V(0.0)
    var s1 = V(0.0)
    var i = 0
    while i + 16 <= n:
        s0 = (
            k.unsafe_offset(i)
            .unsafe_load[width=8]()
            .cast[DType.float64]()
            .fma(v.unsafe_offset(i).unsafe_load[width=8](), s0)
        )
        s1 = (
            k.unsafe_offset(i + 8)
            .unsafe_load[width=8]()
            .cast[DType.float64]()
            .fma(v.unsafe_offset(i + 8).unsafe_load[width=8](), s1)
        )
        i += 16
    var s2 = SIMD[DType.float64, 4](0.0)
    while i + 4 <= n:
        s2 = (
            k.unsafe_offset(i)
            .unsafe_load[width=4]()
            .cast[DType.float64]()
            .fma(v.unsafe_offset(i).unsafe_load[width=4](), s2)
        )
        i += 4
    var s = (s0 + s1).reduce_add() + s2.reduce_add()
    while i < n:
        s = fma(k[unsafe_offset=i].cast[DType.float64](), v[unsafe_offset=i], s)
        i += 1
    return s


def _dot(v: FPtr, k: FPtr, n: Int) -> Float64:
    count_ops(OPS_PAIR, n)
    comptime V = SIMD[DType.float64, 8]
    var s0 = V(0.0)
    var s1 = V(0.0)
    var i = 0
    while i + 16 <= n:
        s0 = (
            k.unsafe_offset(i)
            .unsafe_load[width=8]()
            .fma(v.unsafe_offset(i).unsafe_load[width=8](), s0)
        )
        s1 = (
            k.unsafe_offset(i + 8)
            .unsafe_load[width=8]()
            .fma(v.unsafe_offset(i + 8).unsafe_load[width=8](), s1)
        )
        i += 16
    var s = (s0 + s1).reduce_add()
    while i < n:
        s = fma(k[unsafe_offset=i], v[unsafe_offset=i], s)
        i += 1
    return s


def far_powers(n: Int, dl: Float64) -> Vec:
    var xp = zeros(n * FAR_TERMS)
    for i in range(n):
        var x = c_exp(-dl * Float64(i))
        var p = x
        for q in range(FAR_TERMS):
            xp[i * FAR_TERMS + q] = p
            p *= x
    return xp^


comptime FIT_LANES = 8
comptime FitV = SIMD[DType.float64, FIT_LANES]


struct _FarFit(Movable):
    """The least-squares fit is a Householder QR of the m x FAR_TERMS matrix
    of the powers (far_powers). The powers of an x far below 1 are steep, so
    the matrix has a condition number of up to 3e7 (m = 10), which the QR
    keeps out of the coefficients."""

    var m: Int
    var a: Vec
    var vv: FarV
    var rd: FarV

    def __init__(out self, m: Int, xp: Vec):
        self.m = m
        self.a = zeros(m * FAR_TERMS)
        self.vv = FarV(0.0)
        self.rd = FarV(0.0)
        for q in range(FAR_TERMS):
            for i in range(m):
                self.a[q * m + i] = xp[i * FAR_TERMS + q]
        var pa = pd(self.a)
        for q in range(FAR_TERMS):
            var c = pa.unsafe_offset(q * m + q)
            var n = m - q
            var norm = sqrt(_dot(c, c, n))
            var alpha = -norm if c[] > 0.0 else norm
            c[] -= alpha
            var vv = _dot(c, c, n)
            self.vv[q] = vv
            self.rd[q] = alpha
            for p in range(q + 1, FAR_TERMS):
                var o = pa.unsafe_offset(p * m + q)
                var f = -2.0 * _dot(c, o, n) / vv
                for i in range(n):
                    o[unsafe_offset=i] = fma(
                        f, c[unsafe_offset=i], o[unsafe_offset=i]
                    )

    def solve(self, mut y: Vec, mut c: Vec):
        var m = self.m
        var py = pd(y)
        var pa = pd(self.a)
        for q in range(FAR_TERMS):
            var col = q * m
            # Four sums are in flight, because a multiply-add waits for the
            # one before it in its sum.
            var s0 = FitV(0.0)
            var s1 = FitV(0.0)
            var s2 = FitV(0.0)
            var s3 = FitV(0.0)
            var i = q
            while i + 4 <= m:
                var a = pa.unsafe_offset(col + i)
                var y4 = py.unsafe_offset(i * FIT_LANES)
                s0 = FitV(a[unsafe_offset=0]).fma(
                    y4.unsafe_load[width=FIT_LANES](), s0
                )
                s1 = FitV(a[unsafe_offset=1]).fma(
                    y4.unsafe_offset(FIT_LANES).unsafe_load[width=FIT_LANES](),
                    s1,
                )
                s2 = FitV(a[unsafe_offset=2]).fma(
                    y4.unsafe_offset(2 * FIT_LANES).unsafe_load[
                        width=FIT_LANES
                    ](),
                    s2,
                )
                s3 = FitV(a[unsafe_offset=3]).fma(
                    y4.unsafe_offset(3 * FIT_LANES).unsafe_load[
                        width=FIT_LANES
                    ](),
                    s3,
                )
                i += 4
            while i < m:
                s0 = FitV(pa[unsafe_offset=col + i]).fma(
                    py.unsafe_offset(i * FIT_LANES).unsafe_load[
                        width=FIT_LANES
                    ](),
                    s0,
                )
                i += 1
            var s = (s0 + s1) + (s2 + s3)
            var f = s * (-2.0 / self.vv[q])
            for i in range(q, m):
                var p = py.unsafe_offset(i * FIT_LANES)
                p.unsafe_store(
                    f.fma(
                        FitV(self.a[col + i]),
                        p.unsafe_load[width=FIT_LANES](),
                    )
                )
        var pc = pd(c)
        for q in range(FAR_TERMS - 1, -1, -1):
            var t = py.unsafe_offset(q * FIT_LANES).unsafe_load[
                width=FIT_LANES
            ]()
            for p in range(q + 1, FAR_TERMS):
                t = FitV(-self.a[p * m + q]).fma(
                    pc.unsafe_offset(p * FIT_LANES).unsafe_load[
                        width=FIT_LANES
                    ](),
                    t,
                )
            pc.unsafe_offset(q * FIT_LANES).unsafe_store(t / self.rd[q])


@always_inline
def _far_lanes(c: Vec, xp: FPtr, i: Int) -> FitV:
    var out = FitV(0.0)
    var pc = pd(c)
    for q in range(FAR_TERMS):
        out = FitV(xp[unsafe_offset=i * FAR_TERMS + q]).fma(
            pc.unsafe_offset(q * FIT_LANES).unsafe_load[width=FIT_LANES](),
            out,
        )
    return out


struct _FitJob(Movable):
    var sc: Pointer[SlowCompton, MutUntrackedOrigin]
    var rows: Pointer[List[_Row], MutUntrackedOrigin]
    var first: _FarFit
    var nk0: Int
    var nm0: Int
    var nb: Int

    def __init__(
        out self,
        sc: Pointer[SlowCompton, MutUntrackedOrigin],
        rows: Pointer[List[_Row], MutUntrackedOrigin],
        var first: _FarFit,
        nk0: Int,
        nm0: Int,
        nb: Int,
    ):
        self.sc = sc
        self.rows = rows
        self.first = first^
        self.nk0 = nk0
        self.nm0 = nm0
        self.nb = nb


def _fit_work(job: Pointer[_FitJob, MutUntrackedOrigin], t: Int, nt: Int):
    # The far parts that start at far_from share one QR. Each later start b
    # has the photon bin b - FAR_GAP and the e+- bin b - FAR_GAP - i0, which
    # share its QR. Each thread writes only the coefficients and marks of its
    # own bins, through the untracked pointer.
    ref J = job[]
    ref S = J.sc[]
    var n0 = J.nk0 + J.nm0
    var i = t
    while i < n0 + J.nb:
        if i < J.nk0:
            S._fit_bin(J, J.first, S.fq_lo + i, True)
        elif i < n0:
            S._fit_bin(J, J.first, S.fe_lo + i - J.nk0, False)
        else:
            var b = S.far_from + 1 + i - n0
            var k = b - FAR_GAP
            var m = k - S.i0
            var has_k = k >= S.fq_lo and k < S.fq_hi
            var has_m = m >= S.fe_lo and m < S.fe_hi
            if has_k or has_m:
                var fit = _FarFit(S.npho - b, S.xp)
                if has_k:
                    S._fit_bin(J, fit, k, True)
                if has_m:
                    S._fit_bin(J, fit, m, False)
        i += nt


def _offsets(mut lo: VecI, hi: VecI) -> VecI:
    var off = zerosi(len(lo) + 1)
    var o = 0
    for s in range(len(lo)):
        off[s] = o
        if hi[s] > lo[s]:
            o += hi[s] - lo[s]
        else:
            lo[s] = 0
    off[len(lo)] = o
    return off^


struct SlowCompton(Movable):
    """The struct holds the kernels of the e+- bins j_lo <= j < j_s and every
    photon bin l. The row of (j, l) holds the moves of a photon of the bin l
    and an e+- of the bin j, per unit time and densities (code units), as
    slow_row computes them. The sums of a step read the rows in segments: for
    each bin that the photons or the e+- move to, the bins l from which they
    come. So each sum is a product of two vectors. The entries are Float32
    times 2^KERNEL_EXP, and the sums run in Float64.
      * ph: the photons that move into the bin k from the bins l, for the e+-
        bin j, in the segment s = k (j_s - j_lo) + j - j_lo, from the bin
        ph_lo[s] on. leave: the photons that leave the bin l, the sum of the
        stored row and of the photons that leave the grid, by the row
        r = (j - j_lo) npho + l.
      * down, up: the e+- that move to the next bin below and above, by row,
        in Float64.
      * mv: the e+- of the bin j that move by two bins or more, to the bin
        m = mv_m0[j - j_lo] + i, in the segment mv_seg[j - j_lo] + i, from the
        photon bin mv_l0 of the segment on.
      * fq, fe: the coefficients of the far parts (_FarFit), times
        2^KERNEL_EXP, in Float64: of the photons that move into the bin k, at
        ((k - fq_lo) nj + j - j_lo) FAR_TERMS, and of the e+- that move into
        the bin m, at ((j - j_lo) (fe_hi - fe_lo) + m - fe_lo) FAR_TERMS, with
        nj = j_s - j_lo. fq_on and fe_on mark the fits that hold, and fq_k the
        photon bins with any. The far part of the bin k (and of the e+- bin m,
        with k = m + i0) takes the photon bins from _far_start(k) on, where
        its segment of ph (or mv) ends."""

    var nthreads: Int
    var built: Bool
    var j_lo: Int
    var j_s: Int
    var npho: Int
    var nl: Int
    var ph_lo: VecI
    var ph_off: VecI
    var ph: VecF
    var leave: Vec
    var down: Vec
    var up: Vec
    var mv_m0: VecI
    var mv_seg: VecI
    var mv_l0: VecI
    var mv_off: VecI
    var mv: VecF
    var part_lo: VecI
    var q_gamma: Vec
    var a_gamma: Vec
    var A_cool: Vec
    var A_mean: Vec
    var moves: List[Vec]
    var any_moves: Bool
    var sink: Vec
    # With the first and the last nonzero bin of each row of moves, the shares
    # of the moves skip the zeros. The rows keep only their positive rates, the
    # ones that move e+-, and the sum is theirs, so that the sink and the
    # shares of a bin agree.
    var move_lo: VecI
    var move_hi: VecI
    var move_sum: Vec
    var move_pos: List[Bool]
    # The e+- step takes the shares of each row's moves as a source
    # (SimulationManager._evolve_moving). The rows' tasks set them, so that
    # the step does not wait for them.
    var shares: List[Vec]
    var share_lo: VecI
    var share_hi: VecI
    var share_below: Vec
    var far_from: Int
    var i0: Int
    var fq_lo: Int
    var fq_hi: Int
    var fe_lo: Int
    var fe_hi: Int
    var xp: Vec
    var fq: Vec
    var fe: Vec
    var fq_on: List[Bool]
    var fq_k: List[Bool]
    var fe_on: List[Bool]
    var fs: Vec
    var fs_e: Vec

    def __init__(out self):
        self.nthreads = 1
        self.built = False
        self.j_lo = 2
        self.j_s = 2
        self.npho = 0
        self.nl = 0
        self.ph_lo = VecI()
        self.ph_off = VecI()
        self.ph = VecF()
        self.leave = Vec()
        self.down = Vec()
        self.up = Vec()
        self.mv_m0 = VecI()
        self.mv_seg = VecI()
        self.mv_l0 = VecI()
        self.mv_off = VecI()
        self.mv = VecF()
        self.part_lo = zerosi(N_PARTS + 1)
        self.q_gamma = Vec()
        self.a_gamma = Vec()
        self.A_cool = Vec()
        self.A_mean = Vec()
        self.moves = List[Vec]()
        self.any_moves = False
        self.sink = Vec()
        self.move_lo = VecI()
        self.move_hi = VecI()
        self.move_sum = Vec()
        self.move_pos = List[Bool]()
        self.shares = List[Vec]()
        self.share_lo = VecI()
        self.share_hi = VecI()
        self.share_below = Vec()
        self.far_from = 0
        self.i0 = 0
        self.fq_lo = 0
        self.fq_hi = 0
        self.fe_lo = 0
        self.fe_hi = 0
        self.xp = Vec()
        self.fq = Vec()
        self.fe = Vec()
        self.fq_on = List[Bool]()
        self.fq_k = List[Bool]()
        self.fe_on = List[Bool]()
        self.fs = Vec()
        self.fs_e = Vec()

    def free_kernels(mut self):
        self.built = False
        self.ph_lo = VecI()
        self.ph_off = VecI()
        self.ph = VecF()
        self.leave = Vec()
        self.down = Vec()
        self.up = Vec()
        self.mv_m0 = VecI()
        self.mv_seg = VecI()
        self.mv_l0 = VecI()
        self.mv_off = VecI()
        self.mv = VecF()
        self.fq_lo = 0
        self.fq_hi = 0
        self.fe_lo = 0
        self.fe_hi = 0
        self.xp = Vec()
        self.fq = Vec()
        self.fe = Vec()
        self.fq_on = List[Bool]()
        self.fq_k = List[Bool]()
        self.fe_on = List[Bool]()
        self.fs = Vec()
        self.fs_e = Vec()

    def clear_internal_arrays(mut self, dat: AM3Arrays):
        resize_zero(self.q_gamma, dat.nbins_pho)
        resize_zero(self.a_gamma, dat.nbins_pho)
        resize_zero(self.A_cool, dat.nbins_lep)
        resize_zero(self.A_mean, dat.nbins_lep)
        resize_zero(self.sink, dat.nbins_lep)
        self.moves = List[Vec]()
        self.any_moves = False
        self._size_moves(0)

    def ready(self, dat: AM3Arrays) -> Bool:
        return (
            self.built
            and self.npho == dat.nbins_pho
            and self.nl == dat.nbins_lep
        )

    @staticmethod
    def first_fast_bin(dat: AM3Arrays) -> Int:
        return min(
            Int(ceil(c_log(GAMMA_SLOW) / dat.dlnE - 1e-9)), dat.nbins_lep
        )

    def initialize_kernels(mut self, dat: AM3Arrays, j_lo: Int):
        self.npho = dat.nbins_pho
        self.nl = dat.nbins_lep
        self.j_lo = j_lo
        self.j_s = max(SlowCompton.first_fast_bin(dat), j_lo)
        var nj = self.j_s - self.j_lo
        var rows = List[_Row](length=nj * self.npho, fill=_Row())
        var job = _BuildJob(
            Pointer(to=rows).unsafe_origin_cast[MutUntrackedOrigin](),
            dat.egrid_pho,
            dat.egrid_lep,
            self.j_lo,
            nj,
        )
        parallel_run[_build_work](job, self.nthreads)
        _ = job^
        self._fit_far(rows, nj, dat)
        self._store_photons(rows, nj)
        self._store_moves(rows, nj)
        self.built = True

    @always_inline
    def _far_start(self, k: Int) -> Int:
        return max(self.far_from, k + FAR_GAP)

    def _fit_far(mut self, rows: List[_Row], nj: Int, dat: AM3Arrays):
        var np_ = self.npho
        self.i0 = dat.ind_min_energy_pho
        self.far_from = np_
        for l in range(np_):
            if dat.egrid_pho[l] >= FAR_W0:
                self.far_from = l
                break
        if np_ - self.far_from < FAR_TERMS + 2:
            # With too few bins for a fit, there are no far parts.
            self.far_from = np_
        var nb = np_ - self.far_from
        self.xp = far_powers(nb, dat.dlnE)
        # A row holds no zeros at its ends, so its ends give the bins that the
        # far parts move into.
        self.fq_lo = np_
        self.fq_hi = 0
        self.fe_lo = self.nl
        self.fe_hi = 0
        for jj in range(nj):
            for l in range(self.far_from, np_):
                ref R = rows[jj * np_ + l]
                var top = l - FAR_GAP + 1
                if len(R.pho) > 0 and R.pho_lo < top:
                    self.fq_lo = min(self.fq_lo, R.pho_lo)
                    self.fq_hi = max(
                        self.fq_hi, min(R.pho_lo + len(R.pho), top)
                    )
                top -= self.i0
                if len(R.lep) > 0 and R.lep_lo < top:
                    self.fe_lo = min(self.fe_lo, R.lep_lo)
                    self.fe_hi = max(
                        self.fe_hi, min(R.lep_lo + len(R.lep), top)
                    )
        self.fq_hi = max(self.fq_hi, self.fq_lo)
        self.fe_hi = max(self.fe_hi, self.fe_lo)
        var nk = self.fq_hi - self.fq_lo
        var nm = self.fe_hi - self.fe_lo
        self.fq = zeros(nk * nj * FAR_TERMS)
        self.fq_on = List[Bool](length=nk * nj, fill=False)
        self.fq_k = List[Bool](length=nk, fill=False)
        self.fe = zeros(nj * nm * FAR_TERMS)
        self.fe_on = List[Bool](length=nj * nm, fill=False)
        self.fs = zeros(N_PARTS * nb * FAR_TERMS)
        self.fs_e = zeros(nb * FAR_TERMS)
        if nk + nm == 0:
            return
        var top = self.far_from - FAR_GAP + 1
        var job = _FitJob(
            Pointer(to=self).unsafe_origin_cast[MutUntrackedOrigin](),
            Pointer(to=rows)
            .unsafe_mut_cast[True]()
            .unsafe_origin_cast[MutUntrackedOrigin](),
            _FarFit(nb, self.xp),
            max(0, min(self.fq_hi, top) - self.fq_lo),
            max(0, min(self.fe_hi, top - self.i0) - self.fe_lo),
            max(0, nb - FAR_TERMS - 2),
        )
        parallel_run[_fit_work](job, self.nthreads)
        _ = job^
        for kk in range(nk):
            for jj in range(nj):
                if self.fq_on[kk * nj + jj]:
                    self.fq_k[kk] = True

    def _fit_bin(mut self, J: _FitJob, fit: _FarFit, k: Int, photons: Bool):
        var np_ = self.npho
        var nj = self.j_s - self.j_lo
        var m = fit.m
        var b = np_ - m
        var y = zeros(m * FIT_LANES)
        var y0 = zeros(m * FIT_LANES)
        var tol = zeros(m * FIT_LANES)
        var c = zeros(FAR_TERMS * FIT_LANES)
        var xp = pd(self.xp)
        var scale = ldexp(Float64(1.0), Int32(KERNEL_EXP))
        ref rows = J.rows[]
        var jj0 = 0
        while jj0 < nj:
            for lane in range(FIT_LANES):
                var jj = jj0 + lane
                if jj >= nj:
                    break
                var near = not photons and abs(k - self.j_lo - jj) < 2
                for i in range(m):
                    ref R = rows[jj * np_ + b + i]
                    var v = 0.0
                    var t: Float64
                    if photons:
                        t = R.pmax
                        var e = k - R.pho_lo
                        if e >= 0 and e < len(R.pho):
                            v = R.pho[e]
                    else:
                        t = R.lmax
                        var e = k - R.lep_lo
                        if not near and e >= 0 and e < len(R.lep):
                            v = R.lep[e]
                    y[i * FIT_LANES + lane] = v
                    y0[i * FIT_LANES + lane] = v
                    tol[i * FIT_LANES + lane] = FAR_TOL * t
            fit.solve(y, c)
            var ok = SIMD[DType.bool, FIT_LANES](fill=True)
            var some = SIMD[DType.bool, FIT_LANES](fill=False)
            for i in range(m):
                var v = (
                    pd(y0)
                    .unsafe_offset(i * FIT_LANES)
                    .unsafe_load[width=FIT_LANES]()
                )
                var t = (
                    pd(tol)
                    .unsafe_offset(i * FIT_LANES)
                    .unsafe_load[width=FIT_LANES]()
                )
                ok = ok & abs(_far_lanes(c, xp, i) - v).le(t)
                some = some | v.ne(0.0)
            for lane in range(FIT_LANES):
                var jj = jj0 + lane
                if jj >= nj or not (ok[lane] and some[lane]):
                    continue
                var s: Int
                if photons:
                    s = (k - self.fq_lo) * nj + jj
                    self.fq_on[s] = True
                else:
                    s = jj * (self.fe_hi - self.fe_lo) + k - self.fe_lo
                    self.fe_on[s] = True
                for q in range(FAR_TERMS):
                    var x = c[q * FIT_LANES + lane] * scale
                    if photons:
                        self.fq[s * FAR_TERMS + q] = x
                    else:
                        self.fe[s * FAR_TERMS + q] = x
            jj0 += FIT_LANES

    def _far_sinks(self, nj: Int) -> Vec:
        """The fits of the bins k up to far_from - FAR_GAP start at far_from,
        so the sum of their coefficients gives the sum of their fits. Each
        later bin k starts at k + FAR_GAP, so the sum of their fits at l is
        the running sum g(l) = x_1^(q + 1) g(l - 1) + c(l - FAR_GAP)."""
        var nb = self.npho - self.far_from
        var out = zeros(nj * nb)
        if self.fq_hi == self.fq_lo:
            return out^
        var unit = ldexp(Float64(1.0), Int32(-KERNEL_EXP))
        var xp = pd(self.xp)
        var fq = pd(self.fq)
        var r = xp.unsafe_offset(FAR_TERMS).unsafe_load[width=FAR_TERMS]()
        var k_first = self.far_from - FAR_GAP
        for jj in range(nj):
            var ca = FarV(0.0)
            for k in range(self.fq_lo, min(self.fq_hi, k_first + 1)):
                var s = (k - self.fq_lo) * nj + jj
                ca += fq.unsafe_offset(s * FAR_TERMS).unsafe_load[
                    width=FAR_TERMS
                ]()
            var g = FarV(0.0)
            for l in range(self.far_from, self.npho):
                g = r * g
                var k = l - FAR_GAP
                if k > k_first and k >= self.fq_lo and k < self.fq_hi:
                    var s = (k - self.fq_lo) * nj + jj
                    g += fq.unsafe_offset(s * FAR_TERMS).unsafe_load[
                        width=FAR_TERMS
                    ]()
                var i = l - self.far_from
                out[jj * nb + i] = (
                    (
                        ca
                        * xp.unsafe_offset(i * FAR_TERMS).unsafe_load[
                            width=FAR_TERMS
                        ]()
                    ).reduce_add()
                    + g.reduce_add()
                ) * unit
        return out^

    def _store_photons(mut self, rows: List[_Row], nj: Int):
        var np_ = self.npho
        var nr = nj * np_
        var fit_from = VecI(length=np_ * nj, fill=np_)
        for k in range(self.fq_lo, self.fq_hi):
            for jj in range(nj):
                if self.fq_on[(k - self.fq_lo) * nj + jj]:
                    fit_from[k * nj + jj] = self._far_start(k)
        var lo = VecI(length=np_ * nj, fill=np_)
        var hi = zerosi(np_ * nj)
        for r in range(nr):
            var jj = r // np_
            var l = r % np_
            ref R = rows[r]
            for i in range(len(R.pho)):
                var s = (R.pho_lo + i) * nj + jj
                if R.pho[i] != 0.0 and l < fit_from[s]:
                    lo[s] = min(lo[s], l)
                    hi[s] = max(hi[s], l + 1)
        self.ph_off = _offsets(lo, hi)
        self.ph_lo = lo^
        self.ph = zerosf(self.ph_off[np_ * nj])
        self.leave = zeros(nr)
        var far = self._far_sinks(nj)
        var nb = np_ - self.far_from
        var up = ldexp(Float64(1.0), Int32(KERNEL_EXP))
        for r in range(nr):
            var jj = r // np_
            var l = r % np_
            ref R = rows[r]
            # The sink takes the entries as stored and the fits, so that each
            # row keeps the number of the photons.
            var change = 0.0
            for i in range(len(R.pho)):
                var s = (R.pho_lo + i) * nj + jj
                if R.pho[i] == 0.0:
                    continue
                if l < fit_from[s]:
                    var x = (R.pho[i] * up).cast[DType.float32]()
                    self.ph[self.ph_off[s] + l - self.ph_lo[s]] = x
                    change += x.cast[DType.float64]() / up - R.pho[i]
                else:
                    change -= R.pho[i]
            if l >= self.far_from:
                change += far[jj * nb + l - self.far_from]
            self.leave[r] = R.leave + change
        # Each part of the photons takes about the same work. The unit of work
        # is an entry of the tables or a coefficient of the fits.
        var work = zerosi(np_ + 1)
        for k in range(np_):
            var w = self.ph_off[(k + 1) * nj] - self.ph_off[k * nj]
            var kk = k - self.fq_lo
            if kk >= 0 and k < self.fq_hi and self.fq_k[kk]:
                w += nj * FAR_TERMS
            work[k + 1] = work[k] + w
        var total = work[np_]
        self.part_lo = zerosi(N_PARTS + 1)
        var p = 1
        for k in range(np_):
            if p < N_PARTS and work[k + 1] * N_PARTS >= p * total:
                self.part_lo[p] = k + 1
                p += 1
        for q in range(p, N_PARTS + 1):
            self.part_lo[q] = np_

    def _store_moves(mut self, rows: List[_Row], nj: Int):
        var np_ = self.npho
        var nl = self.nl
        var nr = nj * np_
        self.down = zeros(nr)
        self.up = zeros(nr)
        var fit_from = VecI(length=nj * nl, fill=np_)
        var nm = self.fe_hi - self.fe_lo
        for jj in range(nj):
            for m in range(self.fe_lo, self.fe_hi):
                if self.fe_on[jj * nm + m - self.fe_lo]:
                    fit_from[jj * nl + m] = self._far_start(m + self.i0)
        var mlo = VecI(length=nj, fill=nl)
        var mhi = zerosi(nj)
        for r in range(nr):
            var jj = r // np_
            var l = r % np_
            var j = self.j_lo + jj
            ref R = rows[r]
            for i in range(len(R.lep)):
                var m = R.lep_lo + i
                if (
                    R.lep[i] != 0.0
                    and abs(m - j) >= 2
                    and l < fit_from[jj * nl + m]
                ):
                    mlo[jj] = min(mlo[jj], m)
                    mhi[jj] = max(mhi[jj], m + 1)
        self.mv_seg = _offsets(mlo, mhi)
        self.mv_m0 = mlo^
        var lo = VecI(length=self.mv_seg[nj], fill=np_)
        var hi = zerosi(self.mv_seg[nj])
        for r in range(nr):
            var jj = r // np_
            var l = r % np_
            var j = self.j_lo + jj
            ref R = rows[r]
            for i in range(len(R.lep)):
                var m = R.lep_lo + i
                if (
                    R.lep[i] != 0.0
                    and abs(m - j) >= 2
                    and l < fit_from[jj * nl + m]
                ):
                    var g = self.mv_seg[jj] + m - self.mv_m0[jj]
                    lo[g] = min(lo[g], l)
                    hi[g] = max(hi[g], l + 1)
        self.mv_off = _offsets(lo, hi)
        self.mv_l0 = lo^
        self.mv = zerosf(self.mv_off[self.mv_seg[nj]])
        var f = ldexp(Float64(1.0), Int32(KERNEL_EXP))
        for r in range(nr):
            var jj = r // np_
            var l = r % np_
            var j = self.j_lo + jj
            ref R = rows[r]
            for i in range(len(R.lep)):
                var m = R.lep_lo + i
                if m == j - 1:
                    self.down[r] = R.lep[i]
                elif m == j + 1:
                    self.up[r] = R.lep[i]
                elif (
                    R.lep[i] != 0.0
                    and abs(m - j) >= 2
                    and l < fit_from[jj * nl + m]
                ):
                    var g = self.mv_seg[jj] + m - self.mv_m0[jj]
                    self.mv[self.mv_off[g] + l - self.mv_l0[g]] = (
                        R.lep[i] * f
                    ).cast[DType.float32]()

    def kernel_bytes(self) -> Int:
        return 4 * (len(self.ph) + len(self.mv)) + 8 * (
            len(self.leave)
            + len(self.down)
            + len(self.up)
            + len(self.fq)
            + len(self.fe)
        )

    def photons_begin(mut self, dat: AM3Arrays):
        resize_zero(self.q_gamma, dat.nbins_pho)
        resize_zero(self.a_gamma, dat.nbins_pho)

    def photons_part(mut self, dat: AM3Arrays, pairs: Vec, pho: Vec, p: Int):
        """A part writes only its own bins, so the parts can run at once, after
        photons_begin."""
        if not self.ready(dat):
            return
        var dl = dat.dlnE
        var nj = self.j_s - self.j_lo
        var ne = zeros(nj)
        for jj in range(nj):
            var x = pairs[self.j_lo + jj] * dl
            if x > 0.0:
                ne[jj] = x
        var down = ldexp(Float64(1.0), Int32(-KERNEL_EXP))
        var v = pd(pho)
        var ph = pf(self.ph)
        var k_lo = self.part_lo[p]
        var k_hi = self.part_lo[p + 1]
        # Each part takes its own running sums of the far parts, so that it
        # needs no other part.
        var nb = self.npho - self.far_from
        var fs = pd(self.fs).unsafe_offset(p * nb * FAR_TERMS)
        var f_lo = max(k_lo, self.fq_lo)
        var f_hi = min(k_hi, self.fq_hi)
        if f_lo < f_hi:
            self._far_sums(v, fs, self._far_start(f_lo))
        var fq = pd(self.fq)
        for k in range(k_lo, k_hi):
            # The photons of the rows (j, l) cancel the factor dl of pho in
            # q_gamma, a density per unit ln E.
            var q = 0.0
            var a = 0.0
            for jj in range(nj):
                if ne[jj] == 0.0:
                    continue
                var s = k * nj + jj
                var o = self.ph_off[s]
                var n = self.ph_off[s + 1] - o
                if n > 0:
                    q = fma(
                        ne[jj],
                        _dot(
                            v.unsafe_offset(self.ph_lo[s]),
                            ph.unsafe_offset(o),
                            n,
                        ),
                        q,
                    )
                a = fma(ne[jj], self.leave[jj * self.npho + k], a)
            if k >= f_lo and k < f_hi and self.fq_k[k - self.fq_lo]:
                count_ops(OPS_KERNEL, nj * FAR_TERMS)
                var c = fq.unsafe_offset((k - self.fq_lo) * nj * FAR_TERMS)
                var w = FarV(0.0)
                for jj in range(nj):
                    if ne[jj] != 0.0:
                        w = FarV(ne[jj]).fma(
                            c.unsafe_offset(jj * FAR_TERMS).unsafe_load[
                                width=FAR_TERMS
                            ](),
                            w,
                        )
                var b = self._far_start(k) - self.far_from
                q += (
                    w
                    * fs.unsafe_offset(b * FAR_TERMS).unsafe_load[
                        width=FAR_TERMS
                    ]()
                ).reduce_add()
            self.q_gamma[k] = q * down
            self.a_gamma[k] = a

    def _far_sums(self, v: FPtr, s: FPtr, b_lo: Int):
        """Each running sum takes the one of the next bin,
        s(b) = x_1^(q + 1) s(b + 1) + v_b, so all bins take FAR_TERMS
        multiply-adds each."""
        count_ops(OPS_BLOCK, (self.npho - b_lo) * FAR_TERMS)
        var r = (
            pd(self.xp).unsafe_offset(FAR_TERMS).unsafe_load[width=FAR_TERMS]()
        )
        var acc = FarV(0.0)
        for b in range(self.npho - 1, b_lo - 1, -1):
            acc = r.fma(acc, FarV(v[unsafe_offset=b]))
            s.unsafe_offset((b - self.far_from) * FAR_TERMS).unsafe_store(acc)

    def leptons(mut self, dat: AM3Arrays, pho: Vec):
        resize_zero(self.A_cool, dat.nbins_lep)
        resize_zero(self.A_mean, dat.nbins_lep)
        resize_zero(self.sink, dat.nbins_lep)
        var nj = self.j_s - self.j_lo
        if len(self.moves) != nj:
            self.moves = List[Vec]()
            self.shares = List[Vec]()
            for _ in range(nj):
                self.moves.append(zeros(dat.nbins_lep))
                self.shares.append(zeros(dat.nbins_lep))
        self._size_moves(nj)
        self.any_moves = False
        if not self.ready(dat):
            for jj in range(nj):
                fill_zero(self.moves[jj])
            return
        if self.fe_hi > self.fe_lo:
            self._far_sums(pd(pho), pd(self.fs_e), self.far_from)
        var job = _MoveJob(
            Pointer(to=self).unsafe_origin_cast[MutUntrackedOrigin](),
            pd(pho),
            pd(dat.egrid_lep),
            dat.nbins_lep,
            dat.dlnE,
        )
        parallel_run[_move_work](job, max(1, min(self.nthreads, nj)))
        _ = job^
        for jj in range(nj):
            if self.move_pos[jj]:
                self.any_moves = True
                self.sink[self.j_lo + jj] = self.move_sum[jj]

    def move_shares(self, jj: Int, mut s: Vec, first: Int) -> Float64:
        """The shares add up to 1, as move_sum, the sink of the bin, is the sum
        of its moves."""
        var total = self.move_sum[jj]
        var below = 0.0
        if not (total > 0.0):
            return below
        var per = 1.0 / total
        var row = pd(self.moves[jj])
        var lo = self.move_lo[jj]
        var hi = min(self.move_hi[jj], len(s))
        # 1 / total overflows where total < 5.6e-309, as for faint hard
        # photons or the Wien tail of a black body. The shares then divide.
        # Only these rows divide, so the others keep their last digits.
        if per > Float64.max_finite:
            for m in range(lo, min(first, hi)):
                below += row[unsafe_offset=m] / total
            var e = pd(s)
            for m in range(max(lo, first), hi):
                e[unsafe_offset=m] = row[unsafe_offset=m] / total
            return below
        for m in range(lo, min(first, hi)):
            below += _rounded_product(row[unsafe_offset=m], per)
        var d = pd(s)
        for m in range(max(lo, first), hi):
            d[unsafe_offset=m] = row[unsafe_offset=m] * per
        return below

    def _share_row(mut self, jj: Int, nl: Int):
        var s = vp(self.shares[jj])
        fill_zero(s[])
        self.share_below[jj] = self.move_shares(jj, s[], FIRST_LEPTON_BIN)
        self.share_lo[jj], self.share_hi[jj] = nonzero_range(pd(s[]), nl)

    def _size_moves(mut self, nj: Int):
        self.move_lo = zerosi(nj)
        self.move_hi = zerosi(nj)
        self.move_sum = zeros(nj)
        self.move_pos = List[Bool](length=nj, fill=False)
        self.share_lo = zerosi(nj)
        self.share_hi = zerosi(nj)
        self.share_below = zeros(nj)

    def _moves_of(
        mut self, jj: Int, pho: FPtr, egrid: FPtr, nl: Int, dl: Float64
    ):
        var j = self.j_lo + jj
        ref row = self.moves[jj]
        fill_zero(row)
        var base = jj * self.npho
        var dn = _dot(pho, pd(self.down).unsafe_offset(base), self.npho) * dl
        var up = _dot(pho, pd(self.up).unsafe_offset(base), self.npho) * dl
        var f = ldexp(dl, Int32(-KERNEL_EXP))
        var mv = pf(self.mv)
        var g0 = self.mv_seg[jj]
        for g in range(g0, self.mv_seg[jj + 1]):
            var o = self.mv_off[g]
            var n = self.mv_off[g + 1] - o
            if n > 0:
                row[self.mv_m0[jj] + g - g0] = (
                    _dot(
                        pho.unsafe_offset(self.mv_l0[g]), mv.unsafe_offset(o), n
                    )
                    * f
                )
        var nm = self.fe_hi - self.fe_lo
        var fe = pd(self.fe).unsafe_offset(jj * nm * FAR_TERMS)
        var fs = pd(self.fs_e)
        for mm in range(nm):
            if self.fe_on[jj * nm + mm]:
                count_ops(OPS_KERNEL, FAR_TERMS)
                var m = self.fe_lo + mm
                var b = self._far_start(m + self.i0) - self.far_from
                var x = (
                    fe.unsafe_offset(mm * FAR_TERMS).unsafe_load[
                        width=FAR_TERMS
                    ]()
                    * fs.unsafe_offset(b * FAR_TERMS).unsafe_load[
                        width=FAR_TERMS
                    ]()
                ).reduce_add()
                row[m] = fma(x, f, row[m])
        # The net move keeps the mean energy change of the moves to the
        # next bins.
        var drop = -c_expm1(-dl)
        var g = egrid[unsafe_offset=j]
        var e_dn = g - egrid[unsafe_offset=j - 1]
        var e_up = egrid[unsafe_offset=j + 1] - g if j + 1 < nl else e_dn
        var net = up * e_up - dn * e_dn
        # The sum takes the far moves before the net move up joins them. The
        # getters take the mean energy change of all moves (A_mean), though
        # the solver takes the far moves as a sink and a source.
        var far = 0.0
        for i in range(nl):
            if i != j and row[i] > 0.0:
                far += row[i] * (egrid[unsafe_offset=i] - g)
        self.A_mean[j] = (net + far) / g
        if net < 0.0:
            self.A_cool[j] = net / e_dn * drop
        elif net > 0.0 and j + 1 < nl:
            row[j + 1] += net / e_up
        row[j] = 0.0
        # The zeros outside lo..hi add nothing to the sum of the row, so the
        # sum is that over the whole row, to the bit.
        var lo = 0
        while lo < nl and row[lo] == 0.0:
            lo += 1
        var hi = nl
        while hi > lo and row[hi - 1] == 0.0:
            hi -= 1
        var total = 0.0
        var pos = False
        for i in range(lo, hi):
            if row[i] > 0.0:
                total += row[i]
                pos = True
            else:
                row[i] = 0.0
        self.move_lo[jj] = lo
        self.move_hi[jj] = hi
        self.move_sum[jj] = total
        self.move_pos[jj] = pos
        self._share_row(jj, nl)
