"""One time step of the components of a species.

Each particle escapes, cools and comes from a source at rates that do not change
within the step. So the new densities are linear in the old ones and in the
source, with coefficients that depend on the rates alone. The components of a
species have the same rates. StepPlan computes their coefficients once, and the
step of a component is then a few multiply-adds per bin (StepPlan.step). AM3
solves each component on its own.

The bins fall into windows by what matters in them (_find_regimes):
  1  escape alone
  2  a Courant number below the matrix threshold: the donor-cell equations of
     Chang & Cooper, solved exactly
  3  escape and cooling, along the characteristics
  4  cooling alone, along the characteristics

interp.mojo replaces the GSL splines of the RK4 source integral of AM3.
"""

from std.atomic import Atomic, Ordering
from std.math import ceil, fma, sqrt
from std.utils.numerics import isfinite, isnan, nextafter
from am3_mojo.solver.solver import SolverAlgorithm
from am3_mojo.utils.buffers import (
    FPtr,
    Vec,
    VecI,
    WD,
    fill,
    pd,
    pi_,
    zeros,
    zerosi,
)
from am3_mojo.utils.count import OPS_BLOCK, OPS_KERNEL, OPS_PAIR, count_ops
from am3_mojo.utils.interp import LinearSpline
from am3_mojo.utils.libm import c_exp, c_expm1, c_log, c_log1p, c_pow
from am3_mojo.utils.text import format_number
from am3_mojo.utils.vmath import v_exp, v_exp_phi1, v_log, v_log1p, v_phi1
from am3_mojo.utils.parallel import spin_pause

# _LANE_ARITHMETIC: the step of a component must not depend on the lanes beside
# it or on whether it has any. So the lane values take the same operations for
# every W. The compiler fuses a * b + c into one FMA where it sees the product
# and the sum together. Whether it does so differs between Float64 and the
# vector code. So each sum or difference of lane values that takes a product is
# an explicit fma. Without the rule, the step of a pion came out 1 ulp apart
# alone and in a batch in a few bins.
comptime F64x[W: Int] = SIMD[DType.float64, W]
comptime F64W = SIMD[DType.float64, WD]
comptime F64Q = SIMD[DType.float64, 4]

# These are the nodes and weights of the 4-point Gauss-Legendre rule on [0, 1].
comptime _GL4_T = F64Q(
    0.06943184420297371,
    0.33000947820757187,
    0.66999052179242813,
    0.93056815579702629,
)
comptime _GL4_W = F64Q(
    0.17392742256872693,
    0.32607257743127307,
    0.32607257743127307,
    0.17392742256872693,
)

# The plan adds this to the escape and cooling rates. So a bin with neither
# takes the same regimes whether its rates are 0 or tiny. The setters of
# am3_mojo store 0 for the timescale that the getters return for no rate, but
# the setters of AM3 store 2.7e-223 (code units). Compared at 0, such a bin
# takes regime 2 or 1. A window of regime 4 below it then takes the source
# integral of regime 4 or of regime 3 (4.7 % apart in its top bin). The
# decisions change at rates of about 1e-150, timescales of 1e127 s and more.
# (AM3 compared the rates as they were. A bin with neither took regime 3 where
# both rates were +0.0, the default of AM3, and regime 2 at -0.0. It took
# regime 1 where its escape was that of a timescale of 1e200 s: AM3 bug.)
comptime _NO_RATE = 1e-150
# Nothing cools above the grid, so 1 / |A| takes this value there.
comptime _NO_COOLING = 1e200
# Beyond this escape exponent, all but e^-60 of the particles escape before they
# come down to the window.
comptime _S_MAX = 60.0
# The sums of regime 2 leave out this Poisson weight, relative to that of the
# densities and the source. It is below their last digit.
comptime _TAIL = 1e-18
# The particles of a bin leave it x times per step, by cooling and escape:
# x = C dx / (1 - e^-dx) + a dt, with the Courant number C = |A| dt / dx. The
# sums of regime 2 need about x terms, so this is the largest x that they take.
# A bin above it takes the step along the characteristics at any matrix
# threshold (_find_regimes). The exception is a bin whose escape is more than
# _ESCAPES times faster than its cooling, which needs a lowered
# threshold_esc_dom. The particles that cool into such a bin escape within a
# small part of its width. The steps along the characteristics hold densities at
# the bin centers, which miss these particles. So the bin stays in regime 2, and
# _plan_matrix slows it down.
comptime _X_MOST = 500.0
comptime _ESCAPES = 100.0
# The vectors have this many values behind their last bin, so that the blocks of
# WD bins need no tests.
comptime PAD = 3 * WD
# A batch has up to this many components. A NEON register holds 2 lanes, and 4
# give the sums of a step 2 chains each.
comptime W_LANES = 4
comptime _T_B = 0
comptime _T_T = 1
comptime _T_RL = 2
comptime _T_DL = 3
comptime _T_IV = 4
comptime _T_IW = 5
comptime _T_U = 6
comptime _T_SHARE = 7
comptime _T_K = 8
comptime _T_TO_M = 9
comptime _T_LOSS = 10
comptime _T_LNM = 11
comptime _T_E = 12
comptime _T_X = 13
comptime _TMP = 14

comptime _NOTHING = 1e-100
comptime STEP_IDLE = 0
comptime STEP_ON = 1
comptime STEP_GAP = 2
comptime STEP_BAD_SOURCE = 3
comptime STEP_BAD_RATES = 4


@inline(.always)
def _ld[W: Int](p: FPtr, k: Int) -> F64x[W]:
    return p.unsafe_offset(k * W).unsafe_load[width=W]()


@inline(.always)
def _st[W: Int](p: FPtr, k: Int, v: F64x[W]):
    p.unsafe_offset(k * W).unsafe_store(v)


@inline(.always)
def _lv(p: FPtr, i: Int) -> F64W:
    return p.unsafe_offset(i).unsafe_load[width=WD]()


@inline(.always)
def _sv(p: FPtr, i: Int, v: F64W):
    p.unsafe_offset(i).unsafe_store(v)


@inline(.always)
def _transpose4(
    r0: F64Q, r1: F64Q, r2: F64Q, r3: F64Q
) -> Tuple[F64Q, F64Q, F64Q, F64Q]:
    var a0 = r0.shuffle[0, 4, 2, 6](r1)
    var a1 = r0.shuffle[1, 5, 3, 7](r1)
    var a2 = r2.shuffle[0, 4, 2, 6](r3)
    var a3 = r2.shuffle[1, 5, 3, 7](r3)
    return (
        a0.shuffle[0, 1, 4, 5](a2),
        a1.shuffle[0, 1, 4, 5](a3),
        a0.shuffle[2, 3, 6, 7](a2),
        a1.shuffle[2, 3, 6, 7](a3),
    )


@inline(.always)
def _to_lanes[W: Int](src: Array[FPtr, W], dst: FPtr, lo: Int, hi: Int):
    """A block of 4 bins of 4 lanes goes through the registers as a 4 x 4
    transpose. This takes 8 loads and stores of 4 values in place of 32 of one
    value."""
    var g = lo
    comptime if W == 4:
        while g + 4 <= hi:
            var c = _transpose4(
                src[0].unsafe_offset(g).unsafe_load[width=4](),
                src[1].unsafe_offset(g).unsafe_load[width=4](),
                src[2].unsafe_offset(g).unsafe_load[width=4](),
                src[3].unsafe_offset(g).unsafe_load[width=4](),
            )
            dst.unsafe_offset(4 * g).unsafe_store(c[0])
            dst.unsafe_offset(4 * g + 4).unsafe_store(c[1])
            dst.unsafe_offset(4 * g + 8).unsafe_store(c[2])
            dst.unsafe_offset(4 * g + 12).unsafe_store(c[3])
            g += 4
    elif W == 2:
        while g + 4 <= hi:
            var a = src[0].unsafe_offset(g).unsafe_load[width=4]()
            var b = src[1].unsafe_offset(g).unsafe_load[width=4]()
            dst.unsafe_offset(2 * g).unsafe_store(a.interleave(b))
            g += 4
    elif W == 1:
        while g + WD <= hi:
            _sv(dst, g, _lv(src[0], g))
            g += WD
    while g < hi:
        comptime for l in range(W):
            dst[unsafe_offset=g * W + l] = src[l][unsafe_offset=g]
        g += 1


@inline(.always)
def _from_lanes[W: Int](src: FPtr, dst: FPtr, stride: Int, lo: Int, hi: Int):
    var g = lo
    comptime if W == 4:
        while g + 4 <= hi:
            var c = _transpose4(
                src.unsafe_offset(4 * g).unsafe_load[width=4](),
                src.unsafe_offset(4 * g + 4).unsafe_load[width=4](),
                src.unsafe_offset(4 * g + 8).unsafe_load[width=4](),
                src.unsafe_offset(4 * g + 12).unsafe_load[width=4](),
            )
            dst.unsafe_offset(g).unsafe_store(c[0])
            dst.unsafe_offset(stride + g).unsafe_store(c[1])
            dst.unsafe_offset(2 * stride + g).unsafe_store(c[2])
            dst.unsafe_offset(3 * stride + g).unsafe_store(c[3])
            g += 4
    elif W == 2:
        while g + 4 <= hi:
            var v = src.unsafe_offset(2 * g).unsafe_load[width=8]()
            var a: F64Q
            var b: F64Q
            a, b = v.deinterleave()
            dst.unsafe_offset(g).unsafe_store(a)
            dst.unsafe_offset(stride + g).unsafe_store(b)
            g += 4
    while g < hi:
        comptime for l in range(W):
            dst[unsafe_offset=l * stride + g] = src[unsafe_offset=g * W + l]
        g += 1


@inline(.never)
def _next_up(x: Float64) -> Float64:
    """In a call of its own, this function is a branch that the loop rarely
    takes. Inlined, the compiler computed it in every pass of the sum of the
    cooling times (_plan_cooling), on the chain of the sum. The sum then took
    3.4 times as long in the plans of the e+-."""
    return nextafter(x, x + 1.0)


@inline(.always)
def _phi1(u: Float64) -> Float64:
    return 1.0 + 0.5 * u if abs(u) <= 1e-8 else c_expm1(u) / u


@inline(.always)
def _theta(x: Float64) -> Float64:
    """A source over the step leaves a cell what two parts of it leave. The
    parts are theta of it added at the start and 1 - theta of it added at the
    end."""
    if x < 0.1:
        # The difference loses digits there, so the code uses its Bernoulli
        # series.
        var x2 = x * x
        return 0.5 + x * (
            1.0 / 12.0
            - x2 * (1.0 / 720.0 - x2 * (1.0 / 30240.0 - x2 / 1209600.0))
        )
    return 1.0 - (1.0 / x - 1.0 / c_expm1(x))


@inline(.always)
def _late(x: Float64) -> Float64:
    """The function forms 1 - _theta(x) directly. The difference 1 - theta loses
    the digits of 1/x as x grows, and it rounds to 0 above about x = 1.8e16.
    Below 0.1, theta is near 1/2, and 1 - theta is exact."""
    if x < 0.1:
        return 1.0 - _theta(x)
    return 1.0 / x - 1.0 / c_expm1(x)


def _late_time(a: Float64, c: Float64, dt: Float64, drop: Float64) -> Float64:
    """A Chang & Cooper window takes the particles that cross into it within
    the last rc of a step at the end of the step. Added there, they keep their
    energy to within their bin. With this rc, an even inflow leaves the top
    cell 1 - theta_top of it, as a source over the step does:
    (1 - e^(-a rc)) / (a dt) = 1 - theta_top. Formed as 1 - a dt
    (1 - theta_top), 1 - e^(-a rc) loses its digits and rounds below 0 where
    C is below about 1e-16 a dt. This makes the window NaN."""
    var al = a * dt
    var C = c * dt / drop
    var x = C + al
    var late = _late(x)
    var share = al * late
    if share < 1e-12:
        return late * dt
    if share < 0.5:
        return min(-c_log1p(-share) / a, 2.0 * dt)
    # This form of 1 - share, C / x + a dt / (e^x - 1), has no cancellation.
    return min(-c_log(C / x + al / c_expm1(x)) / a, 2.0 * dt)


def _poisson_weights(Lp: Float64, ab: Float64, w: FPtr, u: FPtr) -> Int:
    """The tails of the weights w_j and u_j are sums of positive terms, because
    1 - P(N <= j) keeps 1e-16 of noise."""
    var jmax = _max_terms(Lp)
    w[unsafe_offset=0] = c_exp(-Lp)
    for j in range(1, jmax + 1):
        w[unsafe_offset=j] = w[unsafe_offset=j - 1] * Lp / Float64(j)
    var j_w = jmax
    var tail = 0.0
    var j = jmax
    while j > 0:
        tail += w[unsafe_offset=j]
        if tail < _TAIL:
            j_w = j - 1
        j -= 1
    var beta = ab + Lp
    var imax = max(jmax, _max_terms(beta))
    var p = c_exp(-beta)
    for i in range(1, imax + 1):
        p *= beta / Float64(i)
    var s = 0.0
    var i = imax
    while i > 0:
        s += p
        if i - 1 <= jmax:
            u[unsafe_offset=i - 1] = s
        # i / beta overflows where beta < 1e-305.
        p = p * Float64(i) / beta
        i -= 1
    u[unsafe_offset=0] = -c_expm1(-beta) / beta
    var ratio = 1.0
    var j_u = jmax
    var found = False
    for k in range(1, jmax + 1):
        ratio *= Lp / beta
        var uk = ratio * u[unsafe_offset=k] / beta
        u[unsafe_offset=k] = uk
        if not found and Float64(k) > Lp and uk < _TAIL * u[unsafe_offset=0]:
            j_u = k
            found = True
    var K = max(j_w, j_u)
    var e = c_exp(-ab)
    for k in range(K + 1):
        w[unsafe_offset=k] *= e
    return K


@inline(.always)
def _max_terms(mean: Float64) -> Int:
    return Int(mean + 12.0 * sqrt(mean) + 40.0)


@inline(.always)
def _escape_step(a: Float64, t: Float64) -> Tuple[Float64, Float64]:
    """The step is exact for a constant rate a and a constant source. The code
    uses expm1 for the digits of a small a t, and t where a t is too small for
    them. It makes one libm call: expm1 below a t = ln 2, and exp above. Above
    ln 2, 1 + expm1 keeps too few digits of e^(-a t): it is 3.8e-6 off at
    a t = 25, and 0 from a t = 37 on."""
    var at = a * t
    var e: Float64
    var em: Float64
    if at < 0.6931471805599453:
        em = c_expm1(-at)
        e = 1.0 + em
    else:
        e = c_exp(-at)
        em = e - 1.0
    return (e, t if at < 1e-300 else -em / a)


@inline(.always)
def _expmom0(D: Float64) -> Float64:
    return 1.0 if D < 1e-300 else -c_expm1(-D) / D


@inline(.always)
def _expmom(D: Float64, k: Int) -> Float64:
    if D < 0.5:
        var s = 0.0
        var f = 1.0
        for n in range(14):
            s += f / Float64(n + k)
            f *= -D / Float64(n + 1)
        return s
    var e = c_exp(-D)
    if e == 0.0:
        # These are the limits for large D. The formulas below give them too
        # until D * D overflows (D > 1.34e154), where inf * 0 is NaN.
        return 1.0 / (D * D) if k == 2 else 2.0 / (D * D * D)
    if k == 2:
        return (1.0 - (1.0 + D) * e) / (D * D)
    return (2.0 - (D * D + 2.0 * D + 2.0) * e) / (D * D * D)


comptime _Pair = SIMD[DType.float64, 2]


@inline(.always)
def _source_piece(
    K: Float64,
    h: Float64,
    l0: Float64,
    l1: Float64,
    q0: _Pair,
    q1: _Pair,
    mut D: Float64,
) -> _Pair:
    """With k = alpha / |A|, the quadratic for g = q / k through the ends and
    the middle is exact for constant k and linear q."""
    var dd = l1 - l0
    var ra = 1.0
    var rb = 1.0
    var rm = 1.0
    var vm = 0.5
    if abs(dd) >= 1e-12:
        var w = c_expm1(0.5 * dd)
        ra = w * (w + 2.0) / dd
        rb = ra / ((1.0 + w) * (1.0 + w))
        rm = ra / (1.0 + w)
        vm = w / (dd * ra)
    D = h * c_exp(l0) * ra
    var g0 = q0 * ra
    var g10 = q1 * rb - g0
    var gm0 = 0.5 * (q0 + q1) * rm - g0
    var c = (gm0 - g10 * vm) / (vm * (vm - 1.0))
    var m1 = _expmom(D, 2)
    var s = c * (_expmom(D, 3) - m1) + g10 * m1 + g0 * _expmom0(D)
    return s * (c_exp(-K) * h)


def _source_cell(
    h: Float64, lka: Float64, lkb: Float64, mut D: Float64
) -> _Pair:
    """The integral takes ln(a / |A|) and the source q as linear over the part
    h of a cell. It is exact where the escape or the cooling dominates.

    AM3 summed q(x') exp(-int_x^(x' + dx) alpha / |A|) dx over the grid points
    below y, with exp(+...), and dropped the injection where the sink is
    negligible (AM3 bugs). Where the sink dominates, its densities were too low
    by z / (e^z - 1), z = dx alpha / |A|. Where cooling dominates, they were off
    by about dx / 2 times the logarithmic slope of q: too high for a falling
    source and too low for a rising one, also at short time steps. AM3 dropped
    the injection where alpha / |A| < e^-300. The solver adds 1e-150 to alpha,
    so this happened without escape or decay: for e+- and photons that cool
    within about 1.4 ms, and for hadrons with any cooling."""
    var d = lkb - lka
    var dc = h * c_exp(lka) * _phi1(d)
    var mm = ceil(max(abs(d) / 0.25, dc / 2.0))
    var m = 1 if not (mm >= 1.0) else (400 if mm > 400.0 else Int(mm))
    var K = 0.0
    var integral = _Pair(0.0)
    for p in range(m):
        if K >= 745.0:
            break
        var f0 = Float64(p) / Float64(m)
        var f1 = Float64(p + 1) / Float64(m)
        var Dp = 0.0
        integral += _source_piece(
            K,
            h / Float64(m),
            lka + d * f0,
            lka + d * f1,
            _Pair(1.0 - f0, f0),
            _Pair(1.0 - f1, f1),
            Dp,
        )
        K += Dp
    D = K
    return integral


struct StepWindow(Copyable, Movable):
    var kind: Int
    var lo: Int
    var hi: Int
    var end: Int
    var above: Int
    var face: Int
    var source: Int
    var escape: Bool
    var in_at: Int
    var in_len: Int
    var in_end: Int
    var edge_at: Int
    var terms: Int
    var w_at: Int
    var ab: Float64
    var Lp: Float64
    var early: Float64
    var e_top: Float64
    var g_top: Float64
    var ke: Int
    var cell_at: Int
    var group_at: Int
    var groups: Int
    var first_face: Int
    var face_at: Int

    def __init__(
        out self,
        kind: Int,
        lo: Int,
        hi: Int,
        end: Int,
        above: Int,
        face: Int,
        source: Int,
    ):
        self.kind = kind
        self.lo = lo
        self.hi = hi
        self.end = end
        self.above = above
        self.face = face
        self.source = source
        self.escape = False
        self.in_at = -1
        self.in_len = 0
        self.in_end = -1
        self.edge_at = -1
        self.terms = 0
        self.w_at = 0
        self.ab = 0.0
        self.Lp = 0.0
        self.early = 0.0
        self.e_top = 0.0
        self.g_top = 0.0
        self.ke = 0
        self.cell_at = 0
        self.group_at = 0
        self.groups = 0
        self.first_face = 0
        self.face_at = -1

    def takes_inflow(self, top: Int, dt: Float64) -> Bool:
        """A step of zero length has no inflow. The inflow from the window above
        goes to a Chang & Cooper window also from an escape-dominated one. The
        particles of that window cool out of it, although it neglects their
        cooling."""
        return (
            dt > 0.0
            and self.hi < top
            and (
                (self.kind == 1 and self.above >= 2)
                or (self.kind == 2 and self.above >= 1)
            )
        )

    def bins(self) -> Int:
        return self.end - self.lo + 1


struct StepScratch(Movable):
    var nb: Int
    var iv: Vec
    var m: Vec
    var rL: Vec
    var dL: Vec
    var tb: Vec
    var dM: Vec
    var dK: Vec
    var sq: Vec
    var rows: Vec
    var pts: Vec
    var mom: Vec
    var lanes: Vec
    # The lanes without a job take this empty component. Its step leaves it
    # empty.
    var none: Vec

    def __init__(out self):
        self.nb = 0
        self.iv = Vec()
        self.m = Vec()
        self.rL = Vec()
        self.dL = Vec()
        self.tb = Vec()
        self.dM = Vec()
        self.dK = Vec()
        self.sq = Vec()
        self.rows = Vec()
        self.pts = Vec()
        self.mom = Vec()
        self.lanes = Vec()
        self.none = Vec()

    def fit(mut self, NB: Int):
        if self.nb >= NB:
            return
        var n = NB + PAD
        self.nb = NB
        self.iv = zeros(n)
        self.m = zeros(n)
        self.rL = zeros(n)
        self.dL = zeros(n)
        self.tb = zeros(n)
        self.dM = zeros(n)
        self.dK = zeros(n)
        self.sq = zeros(n)
        self.rows = zeros(_TMP * n)
        self.lanes = zeros(6 * W_LANES * n)
        self.none = zeros(n)

    def row(self, k: Int) -> FPtr:
        return pd(self.rows).unsafe_offset(k * (self.nb + PAD))

    def lane_rows(self, k: Int) -> FPtr:
        return pd(self.lanes).unsafe_offset(k * W_LANES * (self.nb + PAD))

    def size_points(mut self, n: Int):
        if 5 * (n + 4) > len(self.pts):
            self.pts = zeros(5 * (n + 260))

    def points(self, row: Int) -> FPtr:
        return pd(self.pts).unsafe_offset(row * (len(self.pts) // 5))

    def moments(mut self, beta: Float64, n: Int, nf: Int, K: Int):
        if 2 * (K + 2) > len(self.mom):
            self.mom = zeros(2 * (K + 2) + 200)
        var mom = pd(self.mom)
        for i in range(nf * (K + 2)):
            mom[unsafe_offset=i] = 0.0
        var s = self.points(0)
        var pr = self.points(4)
        var y_max = 0.0
        for p in range(n):
            y_max = max(y_max, beta * s[unsafe_offset=p])
        var w0 = self.points(1 if nf == 1 else 2)
        var w1 = self.points(3)
        for p in range(0, n, 4):
            pr.unsafe_offset(p).unsafe_store(
                v_exp[4](-beta * s.unsafe_offset(p).unsafe_load[width=4]())
            )
        var imax = max(K + 1, _max_terms(y_max))
        count_ops(OPS_PAIR, (imax + 1) * n * (1 + nf))
        for i in range(imax + 1):
            var f = beta / Float64(max(i, 1))
            var m0 = F64Q(0.0)
            var m1 = F64Q(0.0)
            var most = F64Q(0.0)
            for p in range(0, n, 4):
                var q = pr.unsafe_offset(p).unsafe_load[width=4]()
                if i > 0:
                    q *= f * s.unsafe_offset(p).unsafe_load[width=4]()
                    pr.unsafe_offset(p).unsafe_store(q)
                most = max(most, q)
                m0 = fma(w0.unsafe_offset(p).unsafe_load[width=4](), q, m0)
                if nf == 2:
                    m1 = fma(w1.unsafe_offset(p).unsafe_load[width=4](), q, m1)
            var at = min(i, K + 1)
            mom[unsafe_offset=at] += m0.reduce_add()
            if nf == 2:
                mom[unsafe_offset=K + 2 + at] += m1.reduce_add()
            # Past 2 y, each term is less than half the term before.
            if (
                i > K
                and Float64(i) > 2.0 * y_max
                and most.reduce_max() < 0.1 * _TAIL
            ):
                break


struct StepPlan(Movable):
    """The coefficients of a bin depend on the rates and the settings alone.
    They do not depend on the particles, on the other components or on `top`,
    the highest bin that the plan covers. So a component takes the same step
    whatever it shares the plan with."""

    var nb: Int
    var dt: Float64
    var dx: Float64
    var drop: Float64
    var t_unit: Float64
    var l_unit: Float64
    var per_volume: Float64
    var nothing: Float64
    var thr_cool: Float64
    var thr_esc: Float64
    var thr_matrix: Float64
    var rk4: Bool
    var sum_rates: Float64
    var finite: Bool
    var ok: Bool
    var ready: Bool
    var used: Int

    var top: Int
    var windows: List[StepWindow]
    var a: Vec
    var c: Vec
    # The escape that decides regime 1 is `a` without the moves of the slow e+-
    # (SolverAlgorithm.slow_move). A move takes an e+- to another bin, so a bin
    # whose moves outrun its cooling still cools. Regime 1 leaves the cooling
    # out.
    var e: Vec
    var reg: Vec
    var gn: Int
    var mixed: Int
    var al: Vec
    var be: Vec
    var s0: Vec
    var s1: Vec
    var cs: Vec
    var cp: Vec
    var mi: VecI
    var d: Vec
    var up: Vec
    var rk_at: VecI
    var pool: Vec
    var pool_used: Int
    var group: VecI
    var group_used: Int
    var help: Optional[HelpPtr]
    var help_k: Int

    def __init__(out self):
        self.nb = 0
        self.dt = 0.0
        self.dx = 0.0
        self.drop = 0.0
        self.t_unit = 0.0
        self.l_unit = 0.0
        self.per_volume = 0.0
        self.nothing = 0.0
        self.thr_cool = 0.0
        self.thr_esc = 0.0
        self.thr_matrix = 0.0
        self.rk4 = False
        self.sum_rates = 0.0
        self.finite = False
        self.ok = False
        self.ready = False
        self.used = 0
        self.top = -1
        self.windows = List[StepWindow]()
        self.a = Vec()
        self.c = Vec()
        self.e = Vec()
        self.reg = Vec()
        self.gn = 0
        self.mixed = 0
        self.al = Vec()
        self.be = Vec()
        self.s0 = Vec()
        self.s1 = Vec()
        self.cs = Vec()
        self.cp = Vec()
        self.mi = VecI()
        self.d = Vec()
        self.up = Vec()
        self.rk_at = VecI()
        self.pool = Vec()
        self.pool_used = 0
        self.group = VecI()
        self.group_used = 0
        self.help = None
        self.help_k = -1

    def _allocate(mut self, NB: Int):
        var n = NB + PAD
        self.nb = NB
        self.a = zeros(n)
        self.c = zeros(n)
        self.e = zeros(n)
        self.reg = zeros(n)
        self.al = zeros(n)
        self.be = zeros(n)
        self.s0 = zeros(n)
        self.s1 = zeros(n)
        self.cs = zeros(n)
        self.cp = zeros(n)
        self.mi = zerosi(n)
        self.d = zeros(n)
        self.up = zeros(n)
        self.rk_at = zerosi(n)
        self.group = zerosi(3 * n)
        self.pool = zeros(8 * n)

    def _take(mut self, n: Int) -> Int:
        """The pool can move, so the pointers into it must be new after a
        call."""
        var at = self.pool_used
        self.pool_used += n
        if self.pool_used > len(self.pool):
            self.join_count()
            self.pool.resize(2 * self.pool_used, 0.0)
        var p = pd(self.pool)
        for i in range(at, self.pool_used):
            p[unsafe_offset=i] = 0.0
        return at

    # --------------------------------------------------------------------------
    # the rates
    # --------------------------------------------------------------------------
    def set_rates(
        mut self,
        S: SolverAlgorithm,
        cool: SolverAlgorithm,
        ain: FPtr,
        Ain: FPtr,
    ):
        """Bin 0 loses its rates, as in AM3. The top bin keeps them, although
        the step leaves it out, because they decide where the particles of the
        highest evolved bin come from. AM3 zeroed them too, so its
        semi-analytic regimes evolved that bin without cooling. The emptied top
        bins hid this AM3 bug."""
        var NB = S.N_BINS
        if self.nb != NB:
            self._allocate(NB)
        self.dt = S.delta_t
        self.dx = S.DELTA_X
        self.drop = -c_expm1(-self.dx)
        self.t_unit = S.T_UNIT_S
        if self.l_unit != S.L_UNIT_CM:
            self.l_unit = S.L_UNIT_CM
            self.per_volume = c_pow(self.l_unit, -3.0)
            self.nothing = _NOTHING * c_pow(self.l_unit, 3.0)
        self.thr_cool = S.threshold_cool_dom
        self.thr_esc = S.threshold_esc_dom
        self.thr_matrix = S.threshold_matrix
        self.rk4 = S.simpleqintegration
        self.ready = False
        var a = pd(self.a)
        var c = pd(self.c)
        var e = pd(self.e)
        var dec = pd(S.alpha_decay)
        var sy = pd(cool.Asy)
        var ic = pd(cool.Aic)

        @inline(.always)
        def rates[W: Int](i: Int) {imm} -> SIMD[DType.float64, W]:
            var ai = ain.unsafe_offset(i).unsafe_load[width=W]()
            var ci = Ain.unsafe_offset(i).unsafe_load[width=W]()
            if S.process_decay:
                ai += dec.unsafe_offset(i).unsafe_load[width=W]()
            if cool.cooling_on:
                ci += (
                    sy.unsafe_offset(i).unsafe_load[width=W]()
                    + ic.unsafe_offset(i).unsafe_load[width=W]()
                )
            a.unsafe_offset(i).unsafe_store(ai + _NO_RATE)
            e.unsafe_offset(i).unsafe_store(ai + _NO_RATE)
            c.unsafe_offset(i).unsafe_store(-ci + _NO_RATE)
            return ai + abs(ci)

        var sums = F64W(0.0)
        var i = WD
        while i + WD <= NB:
            sums += rates[WD](i)
            i += WD
        var total = sums.reduce_add()
        while i < NB:
            total += rates[1](i)[0]
            i += 1
        for k in range(1, WD):
            total += rates[1](k)[0]
        # The moves of the slow e+- are a sink of the step, but not an escape
        # for the test of regime 1. The cooling lead holds them, as it holds
        # their cooling.
        var hi = min(cool.slow_hi, NB, len(cool.slow_move))
        for j in range(max(cool.slow_lo, 1), hi):
            var m = cool.slow_move[j]
            if m > 0.0:
                a[unsafe_offset=j] += m
                total += m
        a[unsafe_offset=0] = _NO_RATE
        c[unsafe_offset=0] = _NO_RATE
        e[unsafe_offset=0] = _NO_RATE
        self.sum_rates = total / self.t_unit
        # Rates that are not finite stop the step, for example those of a field
        # whose square overflows. The setters reject timescales whose rates are
        # not finite. Without the stop, an infinite escape rate empties its bin
        # with no message, and an infinite cooling rate makes NaN densities.
        self.finite = isfinite(self.sum_rates)

    def same_rates(self, other: StepPlan) -> Bool:
        """The values behind the last bin are 0 in every plan, so the blocks of
        the comparison can run past it."""
        if not (
            self.nb == other.nb
            and self.dt == other.dt
            and self.dx == other.dx
            and self.t_unit == other.t_unit
            and self.l_unit == other.l_unit
            and self.thr_cool == other.thr_cool
            and self.thr_esc == other.thr_esc
            and self.thr_matrix == other.thr_matrix
            and self.rk4 == other.rk4
        ):
            return False
        var a = pd(self.a).unsafe_bitcast[UInt64]()
        var c = pd(self.c).unsafe_bitcast[UInt64]()
        var e = pd(self.e).unsafe_bitcast[UInt64]()
        var oa = pd(other.a).unsafe_bitcast[UInt64]()
        var oc = pd(other.c).unsafe_bitcast[UInt64]()
        var oe = pd(other.e).unsafe_bitcast[UInt64]()
        comptime W = 2 * WD
        comptime assert W <= PAD
        for i in range(0, self.nb, W):
            var da = (
                a.unsafe_offset(i).unsafe_load[width=W]()
                ^ oa.unsafe_offset(i).unsafe_load[width=W]()
            )
            var dc = (
                c.unsafe_offset(i).unsafe_load[width=W]()
                ^ oc.unsafe_offset(i).unsafe_load[width=W]()
            )
            var de = (
                e.unsafe_offset(i).unsafe_load[width=W]()
                ^ oe.unsafe_offset(i).unsafe_load[width=W]()
            )
            if (da | dc | de).reduce_or() != 0:
                return False
        return True

    # --------------------------------------------------------------------------
    # the windows
    # --------------------------------------------------------------------------
    def _find_regimes(mut self, mut scratch: StepScratch):
        """The Courant test is at the lower edge of the cell, with ln |A| linear
        between the bin centers. With the default threshold, the top cell of a
        Chang & Cooper window then holds the energy where |A| dt = 1. Particles
        from far above pile up there where |A| ~ E (synchrotron, Thomson inverse
        Compton). So they all cross the top edge of the window, where the inflow
        counts them. AM3 tested at the bin center. In about half the step sizes,
        the pile-up lay in the lower half of the cell of the lowest regime-4
        bin, which neither window counts. The step then lost all the particles
        in one bin far above (an AM3 bug).

        The edge test is there to give a Chang & Cooper window its top cell. So
        it takes the cell only where the bin below takes the Chang & Cooper step
        too. That bin then passes the test at its center. Above a bin that
        barely cools, at a cooling cliff, the |A| of the edge is near zero. With
        the edge test alone, the cell is a window of its own at any Courant
        number. It passes its particles to escape-dominated bins below it as if
        evenly over the step, with too little escape. This gives 1.04 and 1.21
        times the survivors at a dt = 0.1 and 0.4. There the center test holds,
        and a cooling-only cell is exact. The edge test also needs |A| to rise
        less than 3-fold from the bin below. It does so where |A| goes as a
        power of E up to E^10, and near the bottom of the grid. Inverse Compton
        rises up to 2.7-fold at 0.6 MeV, and a 2-fold bound loses its pile-up
        (see Kept as in AM3). At a steeper rise above a Chang & Cooper bin, a
        fast top cell takes the particles that cross into it early. It passes
        them to the slow bin below as if evenly over the step, with too little
        escape. At a cliff, this gives 1.17, 1.54 and 6.1 times the survivors at
        a dt = 1, 2 and 5. With the slow bin as the top cell, it gives 0.88,
        0.84 and 1.38. At an 8-fold rise, it gives 1.09 and 1.36 at a dt = 1 and
        2, against 0.97 and 1.03. At a 4-fold rise, it gives 1.04 and 1.22,
        against 0.99 and 1.06. Where the bin below cools faster, a test with the
        |A| of the edge takes a cell that passes the center test out of the
        window. The cell is then the top bin of a cooling-only window, which
        drops the particles that pile up in it. A slow band of one bin above
        fast cooling then lost 90 % of them in one step at a Courant number of
        0.1, and all of them at 0.5.

        The code tests the bin below as its own regime test takes it: with the
        smaller |A| of its edge and its center. A bin above faster cooling can
        take the Chang & Cooper step at its center. With the |A| of the edge
        alone, the test took such a bin as not taking the step, and the step
        lost the pile-up above it.

        Right above a rise of |A| by 3 or more within one bin, the window below
        ends at the slow bin, and the step can lose the pile-up
        (tests/reference/README.md, Kept as in AM3). Take |A| ~ E above the
        rise, and a Courant number between 10 and 10.5 at the center of the
        next cell. The particles from far above then pile up in the lower half
        of that cell, which neither window counts. Take electrons from 1e13 to
        1e14 eV in a closed box, with an extra cooling of 1e3 s times
        1e10 eV / E from 1e10 eV up and none below. They lose 97.5 to 100 % of
        their number in one step of 1000 to 1049 s. Two changes keep the number
        of these electrons, but each makes other cases worse. With the edge
        test in this band, the first cell above the rise joins the Chang &
        Cooper window. It still loses the pile-up above escape-only bins at a
        Courant number of 10.49. Electrons right above such a rise then keep up
        to 2.2 times their exact number where the escape takes 5 e-folds per
        step. A count of the inflow down to the center of that cell keeps a
        steady source 4.9 % too high in every step."""
        var a = pd(self.a)
        var c = pd(self.c)
        var e = pd(self.e)
        var sq = pd(scratch.sq)
        var reg = pd(self.reg)
        var dt = self.dt
        var cc = F64W(dt / self.drop)
        # A threshold below 0.5 acts as 0.5. Below it, the steps along the
        # characteristics took bins with Courant numbers below 0.5. Where their
        # particles cooled by less than 1e-4 in ln E, these bins took the step
        # of escape alone and never cooled. A bin right below a Chang & Cooper
        # window kept its particles while the bins below took them too.
        var limit = max(self.thr_matrix, 0.5) * self.dx

        @inline(.always)
        def fits(ai: F64W, ci: F64W) {imm} -> SIMD[DType.bool, WD]:
            return fma(ci, cc, ai * dt).le(_X_MOST) | (_ESCAPES * ci).lt(ai)

        for i in range(0, self.nb, WD):
            _sv(sq, i, sqrt(_lv(c, i)))
        count_ops(OPS_BLOCK, 18 * self.nb)
        for i in range(2, self.nb, WD):
            var ai = _lv(a, i)
            var ci = _lv(c, i)
            var ab = _lv(a, i - 1)
            var cb = _lv(c, i - 1)
            var root = _lv(sq, i - 1)
            var edge = root * _lv(sq, i)
            var below = (
                cb.ge(self.thr_esc * _lv(e, i - 1))
                & (dt * min(_lv(sq, i - 2) * root, cb)).lt(limit)
                & fits(ab, cb)
                & ci.lt(3.0 * cb)
            )
            var courant = dt * (edge.lt(ci) & below).select(edge, ci)
            var kind = ai.lt(self.thr_cool * ci).select(F64W(4.0), F64W(3.0))
            kind = (courant.lt(limit) & fits(ai, ci)).select(F64W(2.0), kind)
            kind = ci.lt(self.thr_esc * _lv(e, i)).select(F64W(1.0), kind)
            _sv(reg, i, kind)

    def _only_escape(self) -> Bool:
        """For the photons and the neutrinos, cooling is negligible in every
        evolved bin."""
        var e = pd(self.e)
        var c = pd(self.c)
        for i in range(2, self.nb - 1, WD):
            var k = max(min(i, self.nb - 1 - WD), 2)
            if not _lv(c, k).lt(self.thr_esc * _lv(e, k)).reduce_and():
                return False
        return True

    def _escape_above(self, hi: Int) -> Bool:
        """If bins where escape is not negligible lie above a cooling-only
        window, the step takes its escape too (as in regime 3). Then the
        particles that cool in from there arrive attenuated. AM3 left the escape
        out, which gave 1.6 times the steady state below escape-dominated bins
        (an AM3 bug). The escape of the window counts too, because ln(a/|A|) is
        linear between the bins. Without the escape of the window, the cell up
        to the first bin above loses most of the escape of that bin. The rates
        of the bins above decide it, whether they hold particles or not, so that
        the step stays linear in the sources. The top bin of the grid takes no
        step and has no regime, so its rates decide. A window right below
        a Chang & Cooper window takes its particles at the face between the
        two, and neglects its escape."""
        var reg = pd(self.reg)
        var g = hi + 1
        while g < self.nb - 1 and reg[unsafe_offset=g] == 4.0:
            g += 1
        if g < self.nb - 1:
            return reg[unsafe_offset=g] != 2.0
        return not (
            pd(self.a)[unsafe_offset=g]
            < self.thr_cool * pd(self.c)[unsafe_offset=g]
        )

    @inline(.always)
    def _kind(self, i: Int, on: Vec) -> Int:
        if len(on) > 0 and on[i] == 0.0:
            return 0
        return Int(self.reg[i])

    def make(
        mut self, top: Int, mut scratch: StepScratch, on: Vec = Vec()
    ) raises:
        """A window ends where the regime changes, however short it is. AM3 held
        every window to at least 6 bins, which gave these AM3 bugs. The regime-0
        window, the empty bins at the top, dropped the particles of the top 6
        bins. A short escape-only (1) or cooling-only (4) window solved up to 5
        bins below it without their cooling or their escape. A window of regime
        3 lost the particles that cool out of it into bins below that hardly
        cool. The cooling times of these bins swamped those of the window in its
        summed cooling time, so the window did not cool. A Chang & Cooper window
        (2) solved semi-analytic bins below it with its matrix, at Courant
        numbers above 10."""
        var NB = self.nb
        scratch.fit(NB)
        self.top = top
        self.ready = False
        self.ok = False
        self.mixed = NB
        self.windows.clear()
        self.pool_used = 0
        self.group_used = 0
        var one_window = len(on) == 0 and self._only_escape()
        if one_window:
            fill(self.reg, 1.0)
        else:
            self._find_regimes(scratch)
        var i = NB - 2
        var above = 0
        var face = -1
        var source = -1
        var g0 = NB
        while i >= 2:
            var kind = self._kind(i, on)
            var lo = 2 if one_window else i
            while lo > 2 and self._kind(lo - 1, on) == kind:
                lo -= 1
            if kind != 0 and lo <= top:
                var w = StepWindow(
                    kind, lo, i, min(i, top), above, face, source
                )
                if kind >= 3:
                    w.escape = kind == 3 or self._escape_above(i)
                    g0 = min(g0, lo)
                elif w.takes_inflow(top, self.dt):
                    g0 = min(g0, i + 1)
                if kind != 1:
                    self.mixed = min(self.mixed, lo)
                self.windows.append(w^)
            if kind == 2:
                face = lo
                source = len(self.windows) - 1 if lo <= top else -1
            above = kind
            i = lo - 1
        # The particles of the top bin reach a window that opens below it. The
        # cells above the highest particles hold nothing. The nodes of the RK4
        # integral depend on how far a bin reaches.
        self.gn = NB if self.rk4 or top >= NB - 2 else top + 1
        if g0 < self.gn:
            self._make_cells(g0, scratch)
        for k in range(len(self.windows)):
            if self.windows[k].kind == 2:
                self._plan_matrix(k, scratch)
        for k in range(len(self.windows)):
            if self.windows[k].kind == 1:
                self._plan_escape(k, scratch)
            elif self.windows[k].kind >= 3:
                self._plan_cooling(k, scratch)
        self.join_count()
        self._keep_the_rest(scratch)
        self.ok = True
        self.ready = len(on) == 0

    def _make_cells(mut self, g0: Int, mut scratch: StepScratch):
        """ln(1/|A|) and ln(a/|A|) are linear in ln E between the bin centers.
        So the cooling time across the cell j is
        tb = dlnE (1/|A_(j+1)| - 1/|A_j|) / dL, with dL the difference of the
        two logarithms, and the escape exponent dK has the same form. AM3 summed
        10 RK4 steps per cell, which overestimate the cooling time where it is
        steep: by 1.2 % where ln(1/|A|) rises by 25."""
        var NB = self.nb
        var gn = self.gn
        var a = pd(self.a)
        var c = pd(self.c)
        var iv = pd(scratch.iv)
        var m = pd(scratch.m)
        var dx = self.dx
        for i in range(0, NB, WD):
            var v = 1.0 / _lv(c, i)
            _sv(iv, i, v)
            # a/|A| stays finite and above 0, so that its logarithm does too. It
            # underflowed where 1/|A| < 2.5e-174 s and a is the floor _NO_RATE.
            _sv(m, i, (_lv(a, i) * v).clamp(1e-300, 1e300))
        iv[unsafe_offset=NB] = _NO_COOLING
        m[unsafe_offset=NB] = 1.0
        var rL = pd(scratch.rL)
        var dL = pd(scratch.dL)
        var tb = pd(scratch.tb)
        var dM = pd(scratch.dM)
        var dK = pd(scratch.dK)
        count_ops(OPS_BLOCK, 16 * (gn - g0))
        var j = g0
        while j < gn:
            # No block reads beyond the node above the grid.
            j = min(j, NB - WD)
            var v = _lv(iv, j)
            var r = _lv(iv, j + 1) / v
            var l = v_log[WD](r)
            _sv(rL, j, r - 1.0)
            _sv(dL, j, l)
            _sv(tb, j, r.eq(1.0).select(dx * v, dx * v * (r - 1.0) / l))
            var k = _lv(m, j)
            r = _lv(m, j + 1) / k
            l = v_log[WD](r)
            _sv(dM, j, l)
            _sv(dK, j, r.eq(1.0).select(dx * k, dx * k * (r - 1.0) / l))
            j += WD

    # --------------------------------------------------------------------------
    # the inflow through the top of a window
    # --------------------------------------------------------------------------
    def _plan_inflow(mut self, k: Int, rc: Float64, mut scratch: StepScratch):
        """The count of the particles that cross into the window k within the
        step is exact along the characteristics for A, a and q constant in the
        step. The count goes on above the bins right above the window, which can
        cool far more slowly than those further up. In a steady state, the top
        cell passes the flux on to 2e-4.

        The count ends at the lower face of a Chang & Cooper window above,
        because the particles that this window lets out come in through that
        face (_edge_points).

        The pieces of the integral end where r = rc. Here r is the time that the
        particles of a point have left in the step when they cross. So the
        particles that cross within the last rc of the step have points of their
        own, and a Chang & Cooper window adds these particles at its end. With
        points placed by position alone, a point counts all its particles as
        late or as early. Across a jump of |A|, few or many points then fall in
        the last rc. The top cell of the steady state, which holds rc / dt of
        the inflow times its Courant number, then comes out with 0.60 to 1.38
        times its density."""
        var w = self.windows[k].copy()
        var b0 = w.hi + 1
        var last = min(self.top + 1, self.nb - 1)
        w.in_len = last - b0 + 1
        w.in_at = self._take(4 * w.in_len)
        w.in_end = w.hi
        var rows = pd(self.pool).unsafe_offset(w.in_at)
        var a = pd(self.a)[unsafe_offset=w.hi]
        var job = _CountJob(
            self.dt, a, rc, self.dx, rows, w.in_len, b0, last, w.face, scratch
        )
        if (
            w.source < 0
            and self.help
            and self.help_k < 0
            and last - b0 >= _HELP_CELLS
        ):
            # Another thread can take the count, while this one plans the
            # other windows. This holds without a Chang & Cooper window above,
            # whose outflow the plan adds (_edge_points). The plan then reads
            # only the rows of the count and its end, and only in join_count
            # and after it.
            var h = self.help.value()
            h[].job = job^
            self.help_k = k
            self.windows[k] = w^
            Atomic[Int].store[ordering=Ordering.release](
                _state_of(h), HELP_POSTED
            )
            return
        _count_cells(job)
        w.in_end = job.in_end
        var left = self.dt - job.tau
        if job.reached and w.source >= 0 and left > 0.0 and job.S <= _S_MAX:
            self._edge_points(w, left, job.S, rc, a, scratch)
        self.windows[k] = w^

    def join_count(mut self):
        """If make raises, it leaves the count that it posted to the caller."""
        if self.help_k < 0:
            return
        var h = self.help.value()
        var state = _state_of(h)
        var posted = HELP_POSTED
        if Atomic[Int].compare_exchange(state, posted, HELP_RUNNING):
            _count_cells(h[].job.value())
        else:
            while (
                Atomic[Int].load[ordering=Ordering.acquire](state) != HELP_DONE
            ):
                spin_pause()
        self.windows[self.help_k].in_end = h[].job.value().in_end
        # The job points into the scratch of this thread and the pool of this
        # plan. It goes, so that no later count can read them by mistake.
        h[].job = None
        Atomic[Int].store[ordering=Ordering.release](state, HELP_IDLE)
        self.help_k = -1

    def _edge_points(
        mut self,
        mut w: StepWindow,
        T: Float64,
        S: Float64,
        rc: Float64,
        a: Float64,
        mut scratch: StepScratch,
    ):
        """Each piece of the 4-point Gauss-Legendre rule covers at most
        1 / (ab + Lp) of the step, because the densities of the Chang & Cooper
        window above change no faster. Longer pieces miss the particles that are
        in that window at the start of the step and leave it early. The
        particles that cross in the last rc count by e^(-a r). So each piece
        there covers at most 1 / (a dt) of the step, up to r = 60 / a."""
        var dt = self.dt
        var att = c_exp(-S)
        var cut = T - rc
        ref source = self.windows[w.source]
        var sc_b = max(1.0, source.ab + source.Lp)
        var sc_a = max(sc_b, a * dt)
        var nf = 1 if w.kind == 1 else 2
        var np0 = 0
        if cut > 0.0:
            np0 = min(max(Int(ceil(min(cut, T) / dt * sc_b)), 1), 256)
        var t1 = max(max(cut, 0.0), T - _S_MAX / a)
        var np1 = min(max(Int(ceil((T - t1) / dt * sc_a)), 1), 256)
        var n = 4 * (np0 + np1)
        scratch.size_points(n)
        var s = scratch.points(0)
        var early = scratch.points(2)
        var late = scratch.points(1) if nf == 1 else scratch.points(3)
        for p in range(np0 + np1):
            var t0: Float64
            var ds: Float64
            if p < np0:
                ds = min(cut, T) / Float64(np0)
                t0 = ds * Float64(p)
            else:
                ds = (T - t1) / Float64(np1)
                t0 = t1 + ds * Float64(p - np0)
            var t = t0 + ds * _GL4_T
            var om = ds * att * _GL4_W
            s.unsafe_offset(4 * p).unsafe_store(t / dt)
            var zero = F64Q(0.0)
            if p < np0:
                if nf == 2:
                    early.unsafe_offset(4 * p).unsafe_store(om)
                late.unsafe_offset(4 * p).unsafe_store(zero)
            else:
                if nf == 2:
                    early.unsafe_offset(4 * p).unsafe_store(zero)
                late.unsafe_offset(4 * p).unsafe_store(
                    om * v_exp[4](-a * (T - t))
                )
        w.edge_at = self._take(2 * nf * self.windows[w.source].bins())
        self._edge_rows(w.source, n, nf, w.edge_at, scratch)

    def _edge_rows(
        mut self, e: Int, n: Int, nf: Int, at: Int, mut scratch: StepScratch
    ):
        """The rows hold the flux through the lower face of the Chang & Cooper
        window e at the times s dt. The flux is a sum over n points with
        weights, for nf sets of weights.

        The density of the lowest cell at the time s is
        sum_j (P^j)(w_j(s) v + u_j(s) Q), with the weights of _poisson_weights
        for the step s dt. So the sum over the points needs only the moments
        c_i = sum_p om_p Pois(i; beta s_p) (StepScratch.moments), and the powers
        of P act on the lowest cell alone. Every term is positive."""
        var w = self.windows[e].copy()
        var len_ = w.bins()
        var s = scratch.points(0)
        var pool = pd(self.pool)
        var G = pd(self.c)[unsafe_offset=w.lo] * (self.dx / self.drop)
        G *= pd(self.s0)[unsafe_offset=w.lo]
        var beta = w.ab + w.Lp
        var sums = w.Lp > 1e-100
        if sums:
            scratch.moments(beta, n, nf, w.terms)
        for f in range(nf):
            var om = scratch.points(1 if nf == 1 else 2 + f)
            var y = pool.unsafe_offset(at + 2 * f * len_)
            var z = y.unsafe_offset(len_)
            if not sums:
                var sy = 0.0
                var sz = 0.0
                for p in range(n):
                    var e1: Float64
                    var g1: Float64
                    e1, g1 = _escape_step(w.ab, s[unsafe_offset=p])
                    sy += om[unsafe_offset=p] * e1
                    sz += om[unsafe_offset=p] * g1
                y[unsafe_offset=0] = G * sy
                z[unsafe_offset=0] = G * sz
                continue
            _adjoint_sums(
                w.terms,
                len_,
                G,
                beta,
                w.Lp / beta,
                pd(scratch.mom).unsafe_offset(f * (w.terms + 2)),
                pd(self.d).unsafe_offset(w.lo),
                pd(self.up).unsafe_offset(w.lo),
                y,
                z,
            )

    # --------------------------------------------------------------------------
    # regime 1: escape and injection alone
    # --------------------------------------------------------------------------
    def _plan_escape(mut self, k: Int, mut scratch: StepScratch):
        """AM3 took the Taylor forms of the step to second order below
        a dt = 0.1 (an AM3 bug). A transient was then off by up to (a dt)^2 / 6,
        1.7e-3 right below 0.1. Free decay was off by k (a dt)^3 / 6 after k
        steps, 9e-3 after 50 steps.

        The inflow within the step from a window of regime 2, 3 or 4 above stays
        in the top cell, because regime 1 neglects cooling. AM3 dropped it (an
        AM3 bug). Each particle escapes over the time left after it crosses. As
        a source over the step, the particles from far above, which cross late,
        escape as if they came at its start."""
        var lo = self.windows[k].lo
        var n = self.windows[k].end - lo + 1
        var a = pd(self.a)
        var al = pd(self.al)
        var s0 = pd(self.s0)
        var dt = self.dt
        for i in range(0, n, WD):
            var at = _lv(a, lo + i) * dt
            var e: F64W
            var p: F64W
            e, p = v_exp_phi1[WD](-at)
            e = at.lt(200.0).select(e, F64W(0.0))
            p *= dt
            if i + WD <= n:
                _sv(al, lo + i, e)
                _sv(s0, lo + i, p)
                continue
            for l in range(n - i):
                al[unsafe_offset=lo + i + l] = e[l]
                s0[unsafe_offset=lo + i + l] = p[l]
        if self.windows[k].takes_inflow(self.top, dt):
            self._plan_inflow(k, self._kept_inflow(k, scratch), scratch)

    def _above_cooling(self, k: Int) -> Bool:
        """A window of regime 3 or 4 right below an escape-only window takes the
        particles that cool out of that window within the step, along its
        characteristics."""
        return (
            self.windows[k].kind == 1
            and k + 1 < len(self.windows)
            and self.windows[k + 1].kind >= 3
            and self.windows[k + 1].hi == self.windows[k].lo - 1
        )

    def _kept_inflow(self, k: Int, scratch: StepScratch) -> Float64:
        """The escape-only window k keeps the particles that cross into it with
        less than this time left in the step. A window of regime 3 or 4 right
        below takes those that reach its top within the step. So this window
        keeps only those with less time left than the cooling time from its top
        face to its lower face. This time takes the cells as the window below
        takes them. It kept them all. So below a band of one escape-dominated
        bin with fast cooling on both sides, one step gave twice the exact
        number of particles. Above a Chang & Cooper window, it still keeps them
        all (see _keep_the_rest)."""
        var dt = self.dt
        var lo = self.windows[k].lo
        var hi = self.windows[k].hi
        if lo < 3 or not self._above_cooling(k):
            return 2.0 * dt
        var iv = pd(scratch.iv)
        var dL = pd(scratch.dL)
        var tb = pd(scratch.tb)
        var dx = self.dx
        # The count of this window takes the half cell above its top face with
        # the rates of the bin above. Below a Chang & Cooper window, the window
        # below takes the rates of the top bin up to the face.
        var T: Float64
        if self.windows[k].face == hi + 1:
            T = 0.5 * dx * iv[unsafe_offset=hi]
        else:
            T = tb[unsafe_offset=hi] - 0.5 * dx * iv[unsafe_offset=hi + 1]
        for j in range(lo, hi):
            T += tb[unsafe_offset=j]
        T += tb[unsafe_offset=lo - 1] - 0.5 * dx * iv[
            unsafe_offset=lo - 1
        ] * _phi1(0.5 * dL[unsafe_offset=lo - 1])
        return min(2.0 * dt, max(T, 0.0))

    # --------------------------------------------------------------------------
    # regime 2: Chang & Cooper's donor-cell equations, solved exactly
    # --------------------------------------------------------------------------
    def _plan_matrix(mut self, k: Int, mut scratch: StepScratch):
        """The step solves the equations of the window exactly for rates and
        sources constant over the step. Uniformization (Jensen 1953) writes the
        solution as a sum without a negative term. So the densities stay
        non-negative, and the step is linear in n0 and q. A population without a
        source then decays as e^(-a dt) where the escape a is even, whatever the
        Courant number C. The sums leave the escape that all cells of the window
        share to a factor, so that the cooling sets their length. The cells
        below a window do not change its step.

        Where a cell has an x above _X_MOST, the step scales both of its rates,
        and its density at the end of the step, by s0 = _X_MOST / x. So the cell
        passes on the same share of its inflow, and its steady state stays the
        same. The particles stay in it longer, for 1 / _X_MOST of the step. At
        the end of the step, up to 1 / _X_MOST of its inflow is thus missing.
        In an exact step, more than 90 % of these particles escape.

        AM3 took Crank-Nicolson steps. Above C + a dt = 2 they rang, and the
        zeroing of the negative densities created particles (an AM3 bug). Chang
        & Cooper prove non-negative densities only for fully implicit steps
        (their eqs. 19-21). A theta step implicit enough to keep the densities
        non-negative decays such a population by about 1 / (1 + a dt) per
        step. After a source stops, it leaves 2.56e-3 of the particles after
        one step at C = 7 and a dt = 50, 1e19 times e^-50. It leaves 1.27, 1.62
        and 2.06 times the exact number after 1 to 3 steps at a dt = 1.

        The flux into a cell comes from the cell above, at the rate of that
        cell. AM3 took the rate from two steps of the iteration
        delta A_k + (1 - delta) A_(k+1) of the weights of Chang & Cooper, with
        a diffusion of 1e-100. Where the upper cell does not cool, the two steps
        end on 0.34 times the rate of the lower cell. So a cell without cooling
        or escape above a cooling one drained: 0.71, 0.50 and 0.35 of its
        particles after 3 steps at a Courant number of 1 below it (an AM3 bug).

        That rate is |A| / drop, because a particle loses the part drop of its
        energy on the way to the next cell. So the particles lose energy at the
        rate |A| at which they radiate it. At the rate of AM3, |A| / dx, they
        lose 0.952 of it, and each generation of a cascade gains up to 5 % (an
        AM3 bug). The faster flux leaves 0.952 of the exact density where all
        particles come from far above, as in a steady state below a source. A
        step that is linear and keeps the densities non-negative cannot have
        both. For a move by k bins, this density needs a loss of k dx, but the
        move takes only 1 - e^(-k dx) of the energy.

        In the steady state, a cell i without a source balances
        (|A_i| + drop a_i) n_i = |A_(i+1)| n_(i+1). Below a source edge, the
        density then falls by 1 / (1 + drop z) per cell, with z = dx a / |A|,
        and not by e^-z (tests/reference/README.md, Kept as in AM3).

        The window has no flux through its top. Its top cell takes the inflow
        from the window above, by the times at which the particles cross
        (_plan_inflow). It adds those that cross in the last rc of the step at
        the end, and the others at the start. As a source over the step, the
        particles from far above, which cross late, cool and escape as if they
        came at its start. One bin far above then keeps 0.67-0.72 of its energy
        after the step, and 0.66 of its survivors at a dt = 1. In 10 G, 11-55 %
        then leave through the emptied bottom bins. Particles that cross in
        mid-step take the whole step, because a source of steady states allows
        no other share. The cells below take the particles added at the start as
        a source over the step of 1 / theta_top of them. As many of them leave
        the top cell, at the times at which those of an even inflow leave it.
        AM3 padded the window with 10 cells of old densities and no inflow at
        their top. This dropped the particles that cool in from further up (an
        AM3 bug)."""
        var w = self.windows[k].copy()
        var lo = w.lo
        var hi = w.hi
        var a = pd(self.a)
        var c = pd(self.c)
        var d = pd(self.d)
        var up = pd(self.up)
        var s0 = pd(self.s0)
        var dt = self.dt
        var cc = dt / self.drop
        var ab = a[unsafe_offset=lo] * dt
        var x_top = 0.0
        for g in range(lo, hi + 1):
            var al = a[unsafe_offset=g] * dt
            x_top = fma(c[unsafe_offset=g], cc, al)
            s0[unsafe_offset=g] = min(1.0, _X_MOST / x_top)
            d[unsafe_offset=g] = min(x_top, _X_MOST)
            ab = min(ab, al * s0[unsafe_offset=g])
        w.early = 1.0 / (_theta(d[unsafe_offset=hi]) * self.dx)
        var Lp = 0.0
        for g in range(lo, hi + 1):
            Lp = max(Lp, d[unsafe_offset=g] - ab)
        var per = 1.0 / Lp if Lp > 0.0 else 0.0
        # 1 / Lp overflows where Lp < 5.6e-309, at steps of 1e-307 s and below.
        # The code then divides, which it does only there, so that other steps
        # keep their last digits.
        var tiny = per > Float64.max_finite
        for g in range(lo, hi + 1):
            if tiny:
                d[unsafe_offset=g] = 1.0 - (d[unsafe_offset=g] - ab) / Lp
                up[unsafe_offset=g] = (
                    c[unsafe_offset=g + 1] * cc * s0[unsafe_offset=g + 1] / Lp
                )
            else:
                d[unsafe_offset=g] = 1.0 - (d[unsafe_offset=g] - ab) * per
                up[unsafe_offset=g] = (
                    c[unsafe_offset=g + 1] * cc * per * s0[unsafe_offset=g + 1]
                )
        up[unsafe_offset=hi] = 0.0
        w.ab = ab
        w.Lp = Lp
        var half = _max_terms(Lp) + 2
        w.w_at = self._take(2 * half)
        var ww = pd(self.pool).unsafe_offset(w.w_at)
        if Lp > 0.0:
            w.terms = _poisson_weights(Lp, ab, ww, ww.unsafe_offset(half))
        else:
            w.terms = 0
            var e: Float64
            var g: Float64
            e, g = _escape_step(ab, 1.0)
            ww[unsafe_offset=0] = e
            ww[unsafe_offset=half] = g
        w.e_top, w.g_top = _escape_step(x_top, 1.0)
        w.g_top *= dt
        self.windows[k] = w^
        if self.windows[k].takes_inflow(self.top, dt):
            # One rc serves the cut of the count and the split of the step, so
            # that they place the late part alike.
            self._plan_inflow(
                k,
                _late_time(
                    a[unsafe_offset=hi], c[unsafe_offset=hi], dt, self.drop
                ),
                scratch,
            )

    # --------------------------------------------------------------------------
    # regimes 3 and 4: along the characteristics
    # --------------------------------------------------------------------------
    def _plan_cooling(mut self, k: Int, mut scratch: StepScratch) raises:
        """The particles of the bin i at the end of the step were at the energy
        y at its start, or came from a source between E_i and y. The cooling
        time from y to E_i is dt. y lies in the cell m, at the part t of its
        cooling time and the part u of its width.

        The density is linear in the cooling time across a cell. This form is
        exact for the steady flow, whose density goes as 1/|A| where no source
        adds to it, and for an even density. It keeps the density between those
        at the grid points. Where |A| is the same at both grid points, it is the
        line in ln E. AM3 took the line in ln E. Where |A| changes across the
        cell, the flux n |A| of the steady flow at the point then came out
        wrong. It was 2.45 times too high where |A| jumps 20-fold, and the bins
        below kept it (an AM3 bug). 1/|A| is linear in the cooling time too,
        because ln(1/|A|) is linear in ln E. So t serves both, without a
        logarithm or an exponential.

        AM3 inverted the cooling time by a line in x. Where 1/|A| rises steeply
        within the cell, that put y next to E_i. The bin then kept its particles
        and injection with no cooling. Its padding above the window always had
        10 cells, so it dropped the particles from further up. It took A = 0
        below the grid, so the sum of the cooling times swamped dt, and the
        window did not cool. These are AM3 bugs.

        Where a Chang & Cooper window lies above, the particles that reach its
        lower face within the step come out of it through this face. The cell
        below the face has the rates and densities of its bin up to the face.
        The electrons that cool out of such a window keep their number to 1e-9.
        AM3 read the densities of that window as they were at the start of the
        step. The Chang & Cooper step lets out fewer particles, so the
        population gained particles in the window below (an AM3 bug)."""
        var w = self.windows[k].copy()
        var lo = w.lo
        var end = w.end
        var esc = w.escape
        var dx = self.dx
        var dt = self.dt
        var face = w.face >= 0 and w.face <= self.gn
        var ke = w.face if face else self.gn
        w.ke = ke
        var iv = pd(scratch.iv)
        var m = pd(scratch.m)
        var rL = pd(scratch.rL)
        var dL = pd(scratch.dL)
        var tb = pd(scratch.tb)
        var dM = pd(scratch.dM)
        var dK = pd(scratch.dK)
        var mi = pi_(self.mi)
        var b = scratch.row(_T_B)
        var t = scratch.row(_T_T)
        b[unsafe_offset=lo] = 0.0
        var prev = 0.0
        for j in range(lo, ke):
            var db = tb[unsafe_offset=j]
            if face and j == ke - 1:
                db = dx * iv[unsafe_offset=j]
            # The cells must keep their order where the time in a cell is below
            # the last digit of the sum.
            var next = prev + max(db, prev * 1.0e-15)
            if next == prev:
                next = _next_up(prev)
            b[unsafe_offset=j + 1] = next
            prev = next
        if not b[unsafe_offset=ke] > 0.0:
            raise Error("the cooling times of the cells do not increase")
        var b_face = b[unsafe_offset=ke - 1] + 0.5 * (
            b[unsafe_offset=ke] - b[unsafe_offset=ke - 1]
        )
        var j = lo
        var i = lo
        while i <= end:
            var bt = b[unsafe_offset=i] + dt
            if face and b_face - b[unsafe_offset=i] < dt:
                break
            j = max(j, i)
            while j < ke and b[unsafe_offset=j + 1] <= bt:
                j += 1
            mi[unsafe_offset=i] = j
            t[unsafe_offset=i] = 0.0
            if j < ke:
                t[unsafe_offset=i] = (bt - b[unsafe_offset=j]) / (
                    b[unsafe_offset=j + 1] - b[unsafe_offset=j]
                )
            i += 1
        w.first_face = i
        while i <= end:
            mi[unsafe_offset=i] = ke - 1
            t[unsafe_offset=i] = 0.5
            i += 1

        var g_rL = scratch.row(_T_RL)
        var g_dL = scratch.row(_T_DL)
        var g_iv = scratch.row(_T_IV)
        var g_iw = scratch.row(_T_IW)
        for i in range(lo, end + 1):
            var c = mi[unsafe_offset=i]
            var even = c >= ke or (face and c == ke - 1)
            var v = iv[unsafe_offset=c]
            g_rL[unsafe_offset=i] = 0.0 if even else rL[unsafe_offset=c]
            g_dL[unsafe_offset=i] = 0.0 if even else dL[unsafe_offset=c]
            g_iv[unsafe_offset=i] = v
            g_iw[unsafe_offset=i] = v if even else iv[unsafe_offset=c + 1]
        var u = scratch.row(_T_U)
        var share = scratch.row(_T_SHARE)
        count_ops(OPS_BLOCK, 8 * (end - lo + 1))
        for i in range(lo, end + 1, WD):
            var ti = _lv(t, i)
            var d = _lv(g_dL, i)
            var ui = (abs(d).gt(1.0e-8)).select(
                v_log1p[WD](ti * _lv(g_rL, i)) / d, ti
            )
            _sv(u, i, min(max(ui, F64W(0.0)), F64W(1.0)))
            var v = fma(1.0 - ti, _lv(g_iv, i), ti * _lv(g_iw, i))
            _sv(share, i, _lv(iv, i) / v)

        # AM3 took 5 RK4 steps from x to y for the escape exponent. Below a jump
        # of the escape, the densities then had steps of -12 % to +3 % (an AM3
        # bug).
        var K = scratch.row(_T_K)
        var to_m = scratch.row(_T_TO_M)
        var loss = scratch.row(_T_LOSS)
        var lnm = scratch.row(_T_LNM)
        if esc:
            for j in range(lo, ke + WD, WD):
                _sv(lnm, j, v_log[WD](max(_lv(m, j), F64W(1e-300))))
            if ke == self.nb:
                lnm[unsafe_offset=ke] = 0.0
            K[unsafe_offset=lo] = 0.0
            for j in range(lo, ke):
                var dk = dK[unsafe_offset=j]
                if face and j == ke - 1:
                    dk = dx * m[unsafe_offset=j]
                K[unsafe_offset=j + 1] = K[unsafe_offset=j] + dk
            if face:
                lnm[unsafe_offset=ke] = lnm[unsafe_offset=ke - 1]
            for i in range(lo, end + 1):
                var c = mi[unsafe_offset=i]
                var even = c >= ke or (face and c == ke - 1)
                g_rL[unsafe_offset=i] = K[unsafe_offset=c] - K[unsafe_offset=i]
                g_dL[unsafe_offset=i] = 0.0 if even else dM[unsafe_offset=c]
                g_iv[unsafe_offset=i] = dx * m[unsafe_offset=c]
            count_ops(OPS_BLOCK, 8 * (end - lo + 1))
            for i in range(lo, end + 1, WD):
                var ui = _lv(u, i)
                var kd = _lv(g_rL, i)
                var S = kd + _lv(g_iv, i) * ui * v_phi1[WD](_lv(g_dL, i) * ui)
                _sv(to_m, i, v_exp[WD](-kd))
                _sv(
                    loss,
                    i,
                    S.gt(100.0).select(F64W(0.0), v_exp[WD](-S)),
                )

        var nc = ke - lo + 1
        w.cell_at = self._take(4 * nc)
        var pa = pd(self.pool).unsafe_offset(w.cell_at - lo)
        var pb = pa.unsafe_offset(nc)
        var down = pb.unsafe_offset(nc)
        var up = down.unsafe_offset(nc)
        var last = mi[unsafe_offset=end]
        if esc and not self.rk4:
            for j in range(lo, last):
                var D = 0.0
                var p = _source_cell(
                    dx, lnm[unsafe_offset=j], lnm[unsafe_offset=j + 1], D
                )
                pa[unsafe_offset=j] = p[0]
                pb[unsafe_offset=j] = p[1]
            for j in range(0, last - lo, WD):
                var e = v_exp[WD](-_lv(dK, lo + j))
                for l in range(min(WD, last - lo - j)):
                    down[unsafe_offset=lo + j + l] = e[l]
        else:
            for j in range(lo, last):
                pa[unsafe_offset=j] = 0.5 * dx
                pb[unsafe_offset=j] = 0.5 * dx
                down[unsafe_offset=j] = 1.0
                up[unsafe_offset=j] = 1.0

        var al = pd(self.al)
        var be = pd(self.be)
        var s0 = pd(self.s0)
        var s1 = pd(self.s1)
        var cs = pd(self.cs)
        var cp = pd(self.cp)
        for i in range(lo, end + 1):
            var c = mi[unsafe_offset=i]
            var ivi = iv[unsafe_offset=i]
            var ui = u[unsafe_offset=i]
            cs[unsafe_offset=i] = ivi
            cp[unsafe_offset=i] = ivi
            s0[unsafe_offset=i] = 0.0
            s1[unsafe_offset=i] = 0.0
            # AM3 took the step of escape alone in the bins whose particles
            # cool by less than 1e-4 in ln E within the step. It took their
            # injection to first order below a dt = 1e-4 (an AM3 bug). Here
            # these bins have Courant numbers of 0.5 or more (_find_regimes).
            # So their particles cool by more than 8e-4 in ln E, even where
            # 1/|A| rises 1e308-fold across the cell.
            if c >= ke:
                # The bin takes all that lies above it. With the RK4 integral,
                # its row (_rk4_rows) takes the source with the escape. Without
                # the row, the bin took the source without the escape: e+- 10.9
                # times too many at steps from 6.8e173 s on.
                al[unsafe_offset=i] = 0.0
                be[unsafe_offset=i] = 0.0
                if esc and self.rk4:
                    cs[unsafe_offset=i] = 0.0
                    cp[unsafe_offset=i] = 0.0
                continue
            # AM3 had the opposite sign of the cooling term, A(y)/A(x) n(y).
            var n_y = share[unsafe_offset=i]
            if esc:
                n_y *= loss[unsafe_offset=i]
            var ti = t[unsafe_offset=i]
            al[unsafe_offset=i] = n_y * (1.0 - ti)
            be[unsafe_offset=i] = n_y * ti
            if esc and self.rk4:
                cs[unsafe_offset=i] = 0.0
                cp[unsafe_offset=i] = 0.0
            else:
                var p = _Pair(0.5 * dx * ui)
                var f = ivi
                if esc:
                    var D = 0.0
                    var l0 = lnm[unsafe_offset=c]
                    p = _source_cell(
                        dx * ui,
                        l0,
                        l0 + (lnm[unsafe_offset=c + 1] - l0) * ui,
                        D,
                    )
                    f *= to_m[unsafe_offset=i]
                    # The source at y is between those of the grid points.
                    p = _Pair(p[0] + p[1] * (1.0 - ui), p[1] * ui)
                s0[unsafe_offset=i] = f * p[0]
                s1[unsafe_offset=i] = f * p[1]
            if face and c == ke - 1:
                al[unsafe_offset=i] += be[unsafe_offset=i]
                be[unsafe_offset=i] = 0.0
                s0[unsafe_offset=i] += s1[unsafe_offset=i]
                s1[unsafe_offset=i] = 0.0

        self._group_sources(w, K, scratch)
        if w.first_face <= end:
            for i in range(w.first_face, end + 1):
                al[unsafe_offset=i] = 0.0
                be[unsafe_offset=i] = 0.0
            if w.source >= 0:
                self._face_rows(w, b_face, scratch)
        if esc and self.rk4:
            self._rk4_rows(w, scratch)
        self.windows[k] = w^

    def _keep_the_rest(self, mut scratch: StepScratch):
        """An escape-only window keeps its particles where they are. Right
        below it, a window of regime 3 or 4 reads those of them that cool down
        to it within the step, along its characteristics. Windows further down
        count some of them in their inflow. So the escape-only window keeps only
        the rest. With an even escape, the number then holds, however much the
        windows below read. Both windows kept these particles. So the particles
        of a band of one escape-dominated bin with fast cooling on both sides
        came out up to 1.3 times their exact number. A source in such a band
        still counts twice, in part.

        Right above a Chang & Cooper window, an escape-only window still keeps
        all its particles, as the patched C++ does. The count of that window
        holds the particles that cross early with their escape up to the
        crossing only. So it holds more of them than the escape-only window
        keeps. An escape-only window that subtracts this count loses too many
        particles."""
        var bands = False
        for k in range(len(self.windows)):
            if self._above_cooling(k):
                bands = True
        if not bands:
            return
        var mi = pi_(self.mi)
        var al = pd(self.al)
        var be = pd(self.be)
        var pool = pd(self.pool)
        var per = 1.0 / self.dx
        var read = scratch.row(_T_E)
        for j in range(self.nb + 1):
            read[unsafe_offset=j] = 0.0
        for k in range(len(self.windows)):
            ref w = self.windows[k]
            if w.kind >= 3:
                for i in range(w.lo, w.end + 1):
                    var c = mi[unsafe_offset=i]
                    if c < w.ke:
                        read[unsafe_offset=c] += al[unsafe_offset=i]
                        read[unsafe_offset=c + 1] += be[unsafe_offset=i]
            elif w.in_at >= 0:
                # The count holds numbers. A window of regime 1 takes only the
                # particles that cross late (_kept_inflow).
                var rows = pool.unsafe_offset(w.in_at)
                var L = w.in_len
                for g in range(w.in_end - w.hi):
                    var r = rows[unsafe_offset=2 * L + g]
                    if w.kind == 2:
                        r += rows[unsafe_offset=g]
                    read[unsafe_offset=w.hi + 1 + g] += r * per
        for k in range(len(self.windows)):
            if not self._above_cooling(k):
                continue
            ref w = self.windows[k]
            for j in range(w.lo, w.end + 1):
                al[unsafe_offset=j] = max(
                    al[unsafe_offset=j] - read[unsafe_offset=j], 0.0
                )

    def _group_sources(
        mut self, mut w: StepWindow, K: FPtr, mut scratch: StepScratch
    ):
        """The bin i takes the sources of the cells from i up to its point y.
        The difference of two running sums loses the digits of this sum where
        the escape or a steep source makes the larger sum dominate. So the bins
        form groups. Each group has a grid point g that all its bins see: it
        lies between each of them and its y. A running sum from g down and one
        from g up then give every sum of the group with positive terms alone.

        The groups start from the lowest bin, so that they do not depend on the
        highest bin of the plan.

        AM3 summed the injection of the cooling-only windows from the bottom and
        restarted twice where q dx / sum < 1e-15. The bins below each restart
        kept almost no significant digits of their injection. Those above a
        third such point (no restart left) kept none (an AM3 bug)."""
        var mi = pi_(self.mi)
        var cp = pd(self.cp)
        var nc = w.ke - w.lo + 1
        var up = pd(self.pool).unsafe_offset(w.cell_at - w.lo + 3 * nc)
        var group = pi_(self.group)
        var e = scratch.row(_T_E)
        w.group_at = self.group_used
        w.groups = 0
        var i = w.lo
        while i <= w.end:
            var g = mi[unsafe_offset=i]
            var hi = min(g, w.end)
            var at = w.group_at + 3 * w.groups
            group[unsafe_offset=at] = g
            group[unsafe_offset=at + 1] = i
            group[unsafe_offset=at + 2] = hi
            w.groups += 1
            if w.escape and not self.rk4:
                var n = mi[unsafe_offset=hi] - g
                for j in range(n):
                    e[unsafe_offset=j] = (
                        K[unsafe_offset=g] - K[unsafe_offset=g + j]
                    )
                for j in range(0, n, WD):
                    _sv(e, j, v_exp[WD](_lv(e, j)))
                for j in range(n):
                    up[unsafe_offset=g + j] = e[unsafe_offset=j]
                n = hi - i + 1
                for j in range(n):
                    e[unsafe_offset=j] = (
                        K[unsafe_offset=i + j] - K[unsafe_offset=g]
                    )
                for j in range(0, n, WD):
                    _sv(e, j, v_exp[WD](_lv(e, j)))
                for j in range(n):
                    cp[unsafe_offset=i + j] *= e[unsafe_offset=j]
            i = hi + 1
        self.group_used += 3 * w.groups

    def _face_rows(
        mut self,
        mut w: StepWindow,
        b_face: Float64,
        mut scratch: StepScratch,
    ):
        var b = scratch.row(_T_B)
        var loss = scratch.row(_T_LOSS)
        var iv = pd(scratch.iv)
        var n = self.windows[w.source].bins()
        w.face_at = self._take(2 * n * (w.end - w.first_face + 1))
        scratch.size_points(4)
        var s = scratch.points(0)
        var om = scratch.points(1)
        for p in range(4):
            s[unsafe_offset=p] = 0.0
            om[unsafe_offset=p] = 0.0
        for i in range(w.first_face, w.end + 1):
            var left = self.dt - (b_face - b[unsafe_offset=i])
            s[unsafe_offset=0] = left / self.dt
            om[unsafe_offset=0] = iv[unsafe_offset=i] * (
                loss[unsafe_offset=i] if w.escape else 1.0
            )
            self._edge_rows(
                w.source,
                4,
                1,
                w.face_at + 2 * n * (i - w.first_face),
                scratch,
            )

    # --------------------------------------------------------------------------
    # AM3's RK4 source integral (set_solver_simpleqintegration)
    # --------------------------------------------------------------------------
    def _rk4_rows(mut self, w: StepWindow, mut scratch: StepScratch) raises:
        """The source integral of a bin is linear in the source at the grid
        points from the bin up to the end of the cell of y."""
        var lo = w.lo
        var n = w.ke - lo + 1
        var x = scratch.row(_T_X)
        for g in range(lo, w.ke + 1):
            x[unsafe_offset=g] = self.dx * Float64(g)
        var lna = LinearSpline(
            x.unsafe_offset(lo), scratch.row(_T_LNM).unsafe_offset(lo), n
        )
        var mi = pi_(self.mi)
        var rk_at = pi_(self.rk_at)
        var u = scratch.row(_T_U)
        var iv = pd(scratch.iv)
        var face = w.face >= 0 and w.face <= self.gn
        for i in range(lo, w.end + 1):
            var c = mi[unsafe_offset=i]
            var y = x[unsafe_offset=c] + self.dx * u[unsafe_offset=i]
            if c >= w.ke:
                c = w.ke - 1
                y = x[unsafe_offset=w.ke]
            var at = self._take(c - i + 2)
            rk_at[unsafe_offset=i] = at
            var row = pd(self.pool).unsafe_offset(at - i)
            var lower = x[unsafe_offset=i]
            lna.hint(i - lo)
            self._rk4_weights(
                lower,
                y,
                i,
                c,
                x,
                lna,
                row,
                scratch.row(_T_K),
                scratch.row(_T_LNM),
            )
            for g in range(i, c + 2):
                row[unsafe_offset=g] *= iv[unsafe_offset=i]
            if face and c == w.ke - 1:
                row[unsafe_offset=c] += row[unsafe_offset=c + 1]
                row[unsafe_offset=c + 1] = 0.0
        if lna.error:
            raise Error("interpolation error (gsl_spline_eval out of range)")

    @inline(.always)
    def _rk4_exponent(
        self,
        lower: Float64,
        upper: Float64,
        i: Int,
        c: Int,
        x: FPtr,
        K: FPtr,
        lnm: FPtr,
    ) -> Float64:
        """The escape exponent from lower to upper is exact for the log-linear
        a/|A| of the solver, as in _plan_cooling. AM3 took 10 RK4 steps from
        lower to upper. Below a step of the rates, the bins then got 0.40 to
        1.70 times their exact density. In another case, every third bin got
        8.5e-5 of it (an AM3 bug). In 1 G with one escape time, the electrons
        were up to 1.3 % too few."""
        return self._way_down(lower, i, c, x, K, lnm) - self._way_down(
            upper, i, c, x, K, lnm
        )

    @inline(.always)
    def _way_down(
        self, y: Float64, i: Int, c: Int, x: FPtr, K: FPtr, lnm: FPtr
    ) -> Float64:
        var j = min(max(Int(y / self.dx), i), c)
        while j > i and x[unsafe_offset=j] > y:
            j -= 1
        while j < c and x[unsafe_offset=j + 1] <= y:
            j += 1
        var h = y - x[unsafe_offset=j]
        var d = (lnm[unsafe_offset=j + 1] - lnm[unsafe_offset=j]) / self.dx
        return (
            K[unsafe_offset=j]
            - K[unsafe_offset=i]
            + h * c_exp(lnm[unsafe_offset=j]) * _phi1(d * h)
        )

    def _rk4_weights(
        self,
        lower: Float64,
        upper: Float64,
        i: Int,
        c: Int,
        x: FPtr,
        mut spl_lna: LinearSpline,
        row: FPtr,
        K: FPtr,
        lnm: FPtr,
    ) raises:
        """The function follows rk4_gslspl_q of AM3. AM3 narrowed its range
        until the escape exponent over the first tenth was at most 2, and
        integrated the injection only up to there. Below a sharp lower edge,
        the injection can lie wholly beyond this cut (an AM3 bug). The code
        integrates on in pieces. For an injection with an edge at 5 GeV, the
        result then agrees with the default integral to 1e-3."""
        if lower < spl_lna.xmin or upper > spl_lna.xmax:
            raise Error(
                "in function rk4_gslspl_q, integration range out of bound\n"
            )
        if lower >= upper:
            raise Error(
                "in function rk4_gslspl_q, integration bound lower >= upper"
                " occurred \n"
            )
        # The integral leaves out the sink where (upper - lower) a/|A| < 1e-3
        # for the largest a/|A| of the range. The largest value is at an end or
        # at a node of the spline between them. AM3 took a/|A| at lower. This
        # left out the sink where escape rises between lower and upper, for
        # example below escape-dominated bins (an AM3 bug).
        var lna_max = max(spl_lna.eval(lower), spl_lna.eval(upper))
        for j in range(spl_lna.size):
            var xj = spl_lna.xa[unsafe_offset=j]
            if xj >= upper:
                break
            if xj > lower:
                lna_max = max(lna_max, spl_lna.ya[unsafe_offset=j])
        var I_alpha_ivA = (upper - lower) * c_exp(lna_max)
        if I_alpha_ivA < 1.0e-3:
            var N_min = 10
            var N_eff = Int((upper - lower) / 0.1)
            var N_pts = N_min if N_min > N_eff else N_eff
            var diff_x = (upper - lower) / Float64(N_pts)
            var x_prime = lower
            # No step ends past upper, because the summed steps can round past
            # it, and past the spline.
            for _ in range(N_pts):
                _add_point(row, i, c, x, x_prime, diff_x / 6.0)
                _add_point(
                    row,
                    i,
                    c,
                    x,
                    x_prime + 0.5 * diff_x,
                    diff_x * (2.0 / 3.0),
                )
                _add_point(
                    row,
                    i,
                    c,
                    x,
                    min(x_prime + 1.0 * diff_x, upper),
                    diff_x / 6.0,
                )
                x_prime += diff_x
            return
        comptime N_OUTER_INIT = 10
        var diff_x = (upper - lower) / Float64(N_OUTER_INIT)
        # The test is relative to |lower|. The test diff_x / lower < 1e-10 of
        # AM3 holds for any range that starts below x = 0, as in the cells below
        # the grid.
        if diff_x < 1.0e-10 * abs(lower):
            print("lower bound = ", format_number(lower, exact=True))
            print("upper bound = ", format_number(upper, exact=True))
            raise Error(
                "in function rk4_gslspl_q, integration range too narrow \n"
            )
        # The integral goes on in pieces up to upper, or up to where the escape
        # exponent S reaches _S_MAX. Each piece ends where AM3 cuts the range,
        # so that its steps follow e^-S. The rates alone set the pieces, so that
        # the step stays linear in the source. AM3 integrated the first piece
        # only. This assumes that q e^-S is largest at lower. Below a sharp
        # lower edge of the source, the source then lay beyond the piece, and
        # these bins lost their particles (an AM3 bug). A piece of a cell or
        # more ends at a grid point, and its steps end at the grid points, where
        # the spline of the source bends. Steps across them put the particles
        # below a sharp edge up to 2 % off.
        var start = lower
        var S0 = 0.0
        while start < upper and S0 <= _S_MAX:
            var upper_eff = upper
            var range_ = upper - start
            diff_x = range_ / Float64(N_OUTER_INIT)
            var stat_reduced_range = False
            while (
                self._rk4_exponent(start, start + diff_x, i, c, x, K, lnm)
                < -2.0
            ):
                upper_eff -= 0.5 * range_
                range_ = upper_eff - start
                diff_x = range_ / Float64(N_OUTER_INIT)
                stat_reduced_range = True
            # Above a/|A| of about 1e15, S rises by 2 within the rounding of x.
            # The halving then ends at a range that x cannot resolve. RK4 then
            # sees no escape over the piece and adds q times a few ulps of x in
            # place of q |A|/a. There the code adds the rest of the integral in
            # closed form, with r = a/|A| at start.
            if start + diff_x == start:
                var r = c_exp(spl_lna.eval(start))
                _add_point(
                    row,
                    i,
                    c,
                    x,
                    start,
                    c_exp(-S0) * (1.0 - c_exp(-r * (upper - start))) / r,
                )
                break
            # The injection comes from below y = upper only. AM3 extended the
            # range to 0.99 x_max, the top of the window. AM3 did not update
            # diff_x here, so the loop never ended once it started. Both are
            # AM3 bugs.
            if stat_reduced_range:
                while (
                    self._rk4_exponent(start, start + diff_x, i, c, x, K, lnm)
                    > -0.8
                    and upper_eff < upper
                ):
                    upper_eff = min(upper_eff + 0.5 * range_, upper)
                    range_ = upper_eff - start
                    diff_x = range_ / Float64(N_OUTER_INIT)
            var N_min = 10
            var N_eff = Int((upper_eff - start) / 0.1)
            var N_pts = N_min if N_min > N_eff else N_eff
            if upper_eff < upper:
                var cells = Int((upper_eff - start) / self.dx + 1e-9)
                if cells >= 1:
                    upper_eff = min(start + Float64(cells) * self.dx, upper)
                    N_pts = cells * (1 if cells >= 10 else (9 + cells) // cells)
            diff_x = (upper_eff - start) / Float64(N_pts)
            var x_prime = start
            # No step ends past upper_eff, as above.
            for _ in range(N_pts):
                var x_mid = x_prime + 0.5 * diff_x
                var x_end = min(x_prime + 1.0 * diff_x, upper_eff)
                var k1 = (
                    self._rk4_exponent(start, x_prime, i, c, x, K, lnm) - S0
                )
                var k2 = self._rk4_exponent(start, x_mid, i, c, x, K, lnm) - S0
                var k4 = self._rk4_exponent(start, x_end, i, c, x, K, lnm) - S0
                var k1_loss = 0.0 if k1 < -300.0 else c_exp(k1)
                var k2_loss = 0.0 if k2 < -300.0 else c_exp(k2)
                var k4_loss = 0.0 if k4 < -300.0 else c_exp(k4)
                _add_point(row, i, c, x, x_prime, diff_x * k1_loss / 6.0)
                _add_point(row, i, c, x, x_mid, diff_x * k2_loss * (2.0 / 3.0))
                _add_point(row, i, c, x, x_end, diff_x * k4_loss / 6.0)
                x_prime += diff_x
            if upper_eff < upper:
                S0 -= self._rk4_exponent(start, upper_eff, i, c, x, K, lnm)
            start = upper_eff

    # --------------------------------------------------------------------------
    # the step of up to W components
    # --------------------------------------------------------------------------
    def step[
        W: Int
    ](
        self,
        ns: Array[FPtr, W],
        qs: Array[FPtr, W],
        tops: Array[Int, W],
        mut scratch: StepScratch,
        mut failed: Array[Bool, W],
    ):
        """The code sets negative densities to zero, as in AM3. It does not zero
        NaN ones (AM3 zeroed them too), because they mean that the solution
        failed."""
        var NB = self.nb
        if not self.ok:
            for l in range(W):
                for g in range(NB):
                    ns[l][unsafe_offset=g] = 0.0
            return
        var n = scratch.lane_rows(0)
        var q = scratch.lane_rows(1)
        var out_ = scratch.lane_rows(2)
        var rows = out_
        if self.mixed < NB:
            # The windows read no bin above gn + 1.
            var gn = self.gn + 2
            var lasts = Array[Int, W](fill=0)
            var common = NB
            comptime for l in range(W):
                lasts[l] = NB - 1 if tops[l] >= NB - 2 else tops[l]
                common = min(common, lasts[l] + 1)
            var mid = max(common, self.mixed)
            _to_lanes[W](ns, n, self.mixed, mid)
            _to_lanes[W](qs, q, self.mixed, mid)
            comptime for l in range(W):
                var last = lasts[l]
                var nl = ns[l]
                var ql = qs[l]
                for g in range(mid, last + 1):
                    n[unsafe_offset=g * W + l] = nl[unsafe_offset=g]
                    q[unsafe_offset=g * W + l] = ql[unsafe_offset=g]
                for g in range(max(last + 1, self.mixed), gn):
                    n[unsafe_offset=g * W + l] = 0.0
                    q[unsafe_offset=g * W + l] = 0.0
            var Q = scratch.lane_rows(3)
            var x = scratch.lane_rows(4)
            var y = scratch.lane_rows(5)
            for k in range(len(self.windows)):
                ref w = self.windows[k]
                if w.kind == 2:
                    self._matrix_window[W](w, n, q, Q, out_, x, y)
                elif w.kind >= 3:
                    self._cooling_window[W](w, n, q, Q, out_, x, y)
                elif w.in_at >= 0:
                    var before = F64x[W](0.0)
                    _st[W](
                        out_,
                        w.hi,
                        self._inflow[W, False](w, n, q, Q, before),
                    )
            comptime if W > 1:
                var top = -1
                comptime for l in range(W):
                    top = max(top, tops[l])
                rows = n
                _from_lanes[W](
                    out_, rows, NB + PAD, self.mixed, min(top + 1, NB)
                )
        comptime for l in range(W):
            failed[l] = self._store(
                ns[l],
                qs[l],
                tops[l],
                rows.unsafe_offset(l * (NB + PAD) if W > 1 else 0),
                out_.unsafe_offset(l),
                W,
            )

    def _store(
        self, n: FPtr, q: FPtr, top: Int, row: FPtr, out_: FPtr, stride: Int
    ) -> Bool:
        var al = pd(self.al)
        var s0 = pd(self.s0)
        var bad = False
        var above = self.nb
        for k in range(len(self.windows)):
            ref w = self.windows[k]
            var end = min(w.end, top)
            if end < w.lo:
                continue
            for g in range(end + 1, above):
                n[unsafe_offset=g] = 0.0
            above = w.lo
            if w.kind != 1:
                var nan = SIMD[DType.bool, WD](fill=False)
                var g = w.lo
                while g + WD <= end + 1:
                    var o = _lv(row, g)
                    nan |= isnan(o)
                    _sv(n, g, o.gt(0.0).select(o, F64W(0.0)))
                    g += WD
                bad = bad or nan.reduce_or()
                while g <= end:
                    var o = row[unsafe_offset=g]
                    bad = bad or isnan(o)
                    n[unsafe_offset=g] = o if o > 0.0 else 0.0
                    g += 1
                continue
            count_ops(OPS_PAIR, 2 * (end - w.lo + 1))
            var inflow = w.in_at >= 0 and end == w.hi
            var last = 0.0
            if inflow:
                last = fma(
                    out_[unsafe_offset=end * stride],
                    1.0 / self.dx,
                    fma(
                        n[unsafe_offset=end],
                        al[unsafe_offset=end],
                        q[unsafe_offset=end] * s0[unsafe_offset=end],
                    ),
                )
            # The sum is NaN if one of its terms is. The maximum of NaN and 0
            # is 0.
            var sum = F64W(0.0)
            var g = w.lo
            while g + WD <= end + 1:
                var o = fma(_lv(n, g), _lv(al, g), _lv(q, g) * _lv(s0, g))
                sum += o
                _sv(n, g, max(o, F64W(0.0)))
                g += WD
            bad = bad or isnan(sum.reduce_add())
            while g <= end:
                var o = fma(
                    n[unsafe_offset=g],
                    al[unsafe_offset=g],
                    q[unsafe_offset=g] * s0[unsafe_offset=g],
                )
                bad = bad or isnan(o)
                n[unsafe_offset=g] = o if o > 0.0 else 0.0
                g += 1
            if inflow:
                bad = bad or isnan(last)
                n[unsafe_offset=end] = last if last > 0.0 else 0.0
        for g in range(above):
            n[unsafe_offset=g] = 0.0
        return bad

    def state(self, q: FPtr, n: FPtr, mut top: Int) -> Int:
        """The top bin is not evolved, but its particles and source reach a
        window that opens below it. So they count for `top`."""
        var NB = self.nb
        var sums_q = F64W(0.0)
        var sums_n = F64W(0.0)
        var least_of = F64W(0.0)
        var i = 0
        while i + WD <= NB:
            var qi = _lv(q, i)
            var ni = _lv(n, i)
            sums_q += qi
            sums_n += ni
            least_of = min(least_of, min(qi, ni))
            i += WD
        var sum_q = sums_q.reduce_add()
        var sum_n = sums_n.reduce_add()
        var low = least_of.reduce_min()
        while i < NB:
            sum_q += q[unsafe_offset=i]
            sum_n += n[unsafe_offset=i]
            low = min(low, min(q[unsafe_offset=i], n[unsafe_offset=i]))
            i += 1
        top = -1
        sum_q *= self.per_volume / self.t_unit
        sum_n *= self.per_volume
        # Without this stop, a component whose source is not finite stays
        # unchanged with no message (as in AM3).
        if not isfinite(sum_q):
            return STEP_BAD_SOURCE
        if not self.finite:
            return STEP_BAD_RATES
        if not (
            sum_q > _NOTHING
            or (
                sum_q < _NOTHING
                and sum_n > _NOTHING
                and self.sum_rates > _NOTHING
            )
        ):
            return STEP_IDLE
        var nq = fma(q[unsafe_offset=NB - 1], self.dt, n[unsafe_offset=NB - 1])
        i = NB - 2
        # Many components hold nothing in their top bins. A source or particles
        # in the top bin open a window right below it, whatever the bins below
        # hold. So the skip stops there. Without the stop, the step dropped them
        # where the 8 bins below held exactly nothing.
        while i >= WD and not nq > self.nothing:
            var empty = _lv(q, i - WD + 1).eq(0.0) & _lv(n, i - WD + 1).eq(0.0)
            if not empty.reduce_and():
                break
            i -= WD
        while i > 0:
            nq += fma(q[unsafe_offset=i], self.dt, n[unsafe_offset=i])
            if nq > self.nothing:
                break
            i -= 1
        top = i if i > 0 else -1
        if low < 0.0 or not isfinite(sum_n):
            # A negative source can leave nothing in a bin and the bins above
            # it, although particles lie there.
            var gap = False
            for g in range(top + 1, NB):
                gap = gap or q[unsafe_offset=g] != 0.0
                gap = gap or n[unsafe_offset=g] != 0.0
            while i > 1:
                i -= 1
                nq += fma(q[unsafe_offset=i], self.dt, n[unsafe_offset=i])
                gap = gap or not nq > self.nothing
            if gap:
                top = NB - 2
                return STEP_GAP
        return STEP_ON

    def report(self, name: String, state: Int, q: FPtr, n: FPtr):
        if state != STEP_ON and state != STEP_GAP:
            print(
                "In SolverAlgorithm ",
                name,
                (
                    " : the particles, the source and the rates do not fulfill"
                    " the condition for evolving. Leaving "
                ),
                name,
                " unchanged.",
                sep="",
            )
            return
        print("solving next step for ", name)
        for i in range(self.nb - 2, 1, -1):
            print(
                "regime at i=",
                i,
                " : ",
                Int(self.reg[i]),
                ", A[i]=",
                -self.c[i],
                " , a[i]=",
                self.a[i],
                ", dt=",
                self.dt,
                ", q[i]=",
                q[unsafe_offset=i],
                " , n0[i]=",
                n[unsafe_offset=i],
                sep="",
            )
        for k in range(len(self.windows)):
            ref w = self.windows[k]
            print(
                "i=",
                w.lo - 1,
                ": solving ",
                w.end - w.lo + 1,
                " indices using regime ",
                w.kind,
                sep="",
            )

    def mask(self, q: FPtr, n: FPtr) -> Vec:
        var NB = self.nb
        var on = zeros(NB)
        var nq = fma(q[unsafe_offset=NB - 1], self.dt, n[unsafe_offset=NB - 1])
        for i in range(NB - 2, 0, -1):
            nq += fma(q[unsafe_offset=i], self.dt, n[unsafe_offset=i])
            on[i] = 1.0 if nq > self.nothing else 0.0
        return on^

    @inline(.always)
    def _edge_sum[
        W: Int
    ](self, source: Int, at: Int, n: FPtr, Q: FPtr) -> F64x[W]:
        ref e = self.windows[source]
        var y = pd(self.pool).unsafe_offset(at)
        var z = y.unsafe_offset(e.bins())
        var s = F64x[W](0.0)
        var t = F64x[W](0.0)
        count_ops(OPS_PAIR, 2 * e.bins() * W)
        for p in range(e.bins()):
            s = fma(_ld[W](n, e.lo + p), F64x[W](y[unsafe_offset=p]), s)
            t = fma(_ld[W](Q, e.lo + p), F64x[W](z[unsafe_offset=p]), t)
        return s + t

    @inline(.always)
    def _inflow[
        W: Int, early: Bool
    ](
        self,
        w: StepWindow,
        n: FPtr,
        q: FPtr,
        Q: FPtr,
        mut before: F64x[W],
    ) -> F64x[W]:
        var L = w.in_len
        var r = pd(self.pool).unsafe_offset(w.in_at)
        var b0 = w.hi + 1
        var en = F64x[W](0.0)
        var eq = F64x[W](0.0)
        var ln = F64x[W](0.0)
        var lq = F64x[W](0.0)
        count_ops(OPS_KERNEL, (4 if early else 2) * (w.in_end - w.hi) * W)
        for g in range(w.in_end - w.hi):
            var nv = _ld[W](n, b0 + g)
            var qv = _ld[W](q, b0 + g)
            comptime if early:
                en = fma(nv, F64x[W](r[unsafe_offset=g]), en)
                eq = fma(qv, F64x[W](r[unsafe_offset=L + g]), eq)
            ln = fma(nv, F64x[W](r[unsafe_offset=2 * L + g]), ln)
            lq = fma(qv, F64x[W](r[unsafe_offset=3 * L + g]), lq)
        before = en + eq
        var after = ln + lq
        if w.edge_at >= 0:
            var at = w.edge_at
            comptime if early:
                before += self._edge_sum[W](w.source, at, n, Q)
                at += 2 * self.windows[w.source].bins()
            after += self._edge_sum[W](w.source, at, n, Q)
        return after

    def _matrix_window[
        W: Int
    ](
        self,
        w: StepWindow,
        n: FPtr,
        q: FPtr,
        Q: FPtr,
        out_: FPtr,
        x: FPtr,
        y: FPtr,
    ):
        """_edge_sum reads the sources Q of the window, with the inflow in its
        top cell, after the step of this window."""
        var lo = w.lo
        var hi = w.hi
        var end = w.end
        var dt = self.dt
        var per = 1.0 / self.dx
        var before = F64x[W](0.0)
        var after = F64x[W](0.0)
        if w.in_at >= 0:
            after = self._inflow[W, True](w, n, q, Q, before)
        count_ops(OPS_PAIR, (end - lo + 1) * W)
        for g in range(lo, end + 1):
            _st[W](Q, g, _ld[W](q, g) * dt)
        if end == hi:
            _st[W](Q, hi, fma(_ld[W](q, hi), F64x[W](dt), before * w.early))
        var R = w.bins()
        var ww = pd(self.pool).unsafe_offset(w.w_at)
        count_ops(OPS_BLOCK, 4 * R * (w.terms + 1) * W)
        var uu = ww.unsafe_offset(_max_terms(w.Lp) + 2)
        var d = pd(self.d).unsafe_offset(lo)
        var up = pd(self.up).unsafe_offset(lo)
        var s0 = pd(self.s0).unsafe_offset(lo)
        var n0 = n.unsafe_offset(lo * W)
        var Q0 = Q.unsafe_offset(lo * W)
        comptime if W == 1:
            _uniform_sums_alone(R, w.terms, ww, uu, d, up, n0, Q0, x, y)
        else:
            _uniform_sums[W](R, w.terms, ww, uu, d, up, n0, Q0, x)
        for p in range(R):
            _st[W](out_, lo + p, _ld[W](x, p) * s0[unsafe_offset=p])
        if end == hi:
            # The top cell uses its closed form, without the cancellation of the
            # source of 1 / theta_top less its end.
            _st[W](
                out_,
                hi,
                fma(
                    fma(before, F64x[W](per), _ld[W](n, hi)),
                    F64x[W](w.e_top),
                    fma(after, F64x[W](per), _ld[W](q, hi) * w.g_top),
                ),
            )

    def _cooling_window[
        W: Int
    ](
        self,
        w: StepWindow,
        n: FPtr,
        q: FPtr,
        Q: FPtr,
        out_: FPtr,
        P: FPtr,
        R: FPtr,
    ):
        var nc = w.ke - w.lo + 1
        var pa = pd(self.pool).unsafe_offset(w.cell_at - w.lo)
        var pb = pa.unsafe_offset(nc)
        var down = pb.unsafe_offset(nc)
        var up = down.unsafe_offset(nc)
        var al = pd(self.al)
        var be = pd(self.be)
        var s0 = pd(self.s0)
        var s1 = pd(self.s1)
        var cs = pd(self.cs)
        var cp = pd(self.cp)
        var mi = pi_(self.mi)
        var group = pi_(self.group).unsafe_offset(w.group_at)
        var last = mi[unsafe_offset=w.end]
        count_ops(OPS_PAIR, (4 * (last - w.lo) + 6 * (w.end - w.lo + 1)) * W)
        for k in range(w.lo, last):
            _st[W](
                P,
                k,
                fma(
                    _ld[W](q, k),
                    F64x[W](pa[unsafe_offset=k]),
                    _ld[W](q, k + 1) * pb[unsafe_offset=k],
                ),
            )
        for j in range(w.groups):
            var g = group[unsafe_offset=3 * j]
            var lo = group[unsafe_offset=3 * j + 1]
            var hi = group[unsafe_offset=3 * j + 2]
            var s = F64x[W](0.0)
            _st[W](R, g, s)
            for k in range(g, mi[unsafe_offset=hi]):
                s = fma(_ld[W](P, k), F64x[W](up[unsafe_offset=k]), s)
                _st[W](R, k + 1, s)
            s = F64x[W](0.0)
            for k in range(g - 1, hi, -1):
                s = fma(s, F64x[W](down[unsafe_offset=k]), _ld[W](P, k))
            for i in range(hi, lo - 1, -1):
                if i < g:
                    s = fma(s, F64x[W](down[unsafe_offset=i]), _ld[W](P, i))
                var m = mi[unsafe_offset=i]
                var o = fma(
                    s,
                    F64x[W](cs[unsafe_offset=i]),
                    _ld[W](R, m) * cp[unsafe_offset=i],
                )
                o = fma(_ld[W](q, m), F64x[W](s0[unsafe_offset=i]), o)
                o = fma(_ld[W](q, m + 1), F64x[W](s1[unsafe_offset=i]), o)
                o = fma(_ld[W](n, m), F64x[W](al[unsafe_offset=i]), o)
                o = fma(_ld[W](n, m + 1), F64x[W](be[unsafe_offset=i]), o)
                _st[W](out_, i, o)
        if self.rk4 and w.escape:
            var rk_at = pi_(self.rk_at)
            for i in range(w.lo, w.end + 1):
                var row = pd(self.pool).unsafe_offset(
                    rk_at[unsafe_offset=i] - i
                )
                var o = _ld[W](out_, i)
                var c = min(mi[unsafe_offset=i], w.ke - 1)
                for g in range(i, min(c, self.top) + 2):
                    o = fma(_ld[W](q, g), F64x[W](row[unsafe_offset=g]), o)
                _st[W](out_, i, o)
        if w.face_at >= 0:
            var step = 2 * self.windows[w.source].bins()
            for i in range(w.first_face, w.end + 1):
                var at = w.face_at + step * (i - w.first_face)
                var o = self._edge_sum[W](w.source, at, n, Q)
                _st[W](out_, i, o + _ld[W](out_, i))


@inline(.always)
def _add_point(row: FPtr, i: Int, c: Int, x: FPtr, y: Float64, weight: Float64):
    """The source is linear between the grid points."""
    var j = i
    while j < c and x[unsafe_offset=j + 1] <= y:
        j += 1
    var f = (y - x[unsafe_offset=j]) / (
        x[unsafe_offset=j + 1] - x[unsafe_offset=j]
    )
    row[unsafe_offset=j] += weight * (1.0 - f)
    row[unsafe_offset=j + 1] += weight * f


@inline(.never)
def _uniform_sums[
    W: Int
](
    R: Int,
    K: Int,
    w: FPtr,
    u: FPtr,
    d: FPtr,
    up: FPtr,
    v: FPtr,
    Q: FPtr,
    x: FPtr,
):
    """x = sum_j P^j (w_j v + u_j Q), with (P x)_p = d_p x_p + up_p x_(p+1).
    Horner's rule needs no powers of P. A sweep over the cells takes two terms,
    so that it loads and stores half as often.

    The sums of a Chang & Cooper window take 131 ps per bin, term and lane:
    four multiply-adds at the peak rate of results/benchmark/speed_limit.md."""
    var wK = F64x[W](w[unsafe_offset=K])
    var uK = u[unsafe_offset=K]
    for p in range(R):
        _st[W](x, p, fma(_ld[W](v, p), wK, _ld[W](Q, p) * uK))
    _st[W](x, R, F64x[W](0.0))
    _st[W](x, R + 1, F64x[W](0.0))
    var j = K - 1
    while j >= 1:
        var w1 = F64x[W](w[unsafe_offset=j])
        var u1 = F64x[W](u[unsafe_offset=j])
        var w2 = F64x[W](w[unsafe_offset=j - 1])
        var u2 = F64x[W](u[unsafe_offset=j - 1])
        var xq = _ld[W](x, 1)
        var vp = _ld[W](v, 0)
        var qp = _ld[W](Q, 0)
        var dp = F64x[W](d[unsafe_offset=0])
        var fp = F64x[W](up[unsafe_offset=0])
        var yp = fma(qp, u1, fma(vp, w1, fma(_ld[W](x, 0), dp, xq * fp)))
        for p in range(R - 1):
            var vq = _ld[W](v, p + 1)
            var qq = _ld[W](Q, p + 1)
            var dq = F64x[W](d[unsafe_offset=p + 1])
            var fq = F64x[W](up[unsafe_offset=p + 1])
            var xr = _ld[W](x, p + 2)
            var yq = fma(qq, u1, fma(vq, w1, fma(xq, dq, xr * fq)))
            _st[W](x, p, fma(qp, u2, fma(vp, w2, fma(yp, dp, yq * fp))))
            xq = xr
            vp = vq
            qp = qq
            dp = dq
            fp = fq
            yp = yq
        _st[W](
            x,
            R - 1,
            fma(qp, u2, fma(vp, w2, fma(yp, dp, F64x[W](0.0) * fp))),
        )
        j -= 2
    if j == 0:
        var w1 = F64x[W](w[unsafe_offset=0])
        var u1 = F64x[W](u[unsafe_offset=0])
        for p in range(R):
            _st[W](
                x,
                p,
                fma(
                    _ld[W](Q, p),
                    u1,
                    fma(
                        _ld[W](v, p),
                        w1,
                        fma(
                            _ld[W](x, p),
                            F64x[W](d[unsafe_offset=p]),
                            _ld[W](x, p + 1) * up[unsafe_offset=p],
                        ),
                    ),
                ),
            )


@inline(.never)
def _uniform_sums_alone(
    R: Int,
    K: Int,
    w: FPtr,
    u: FPtr,
    d: FPtr,
    up: FPtr,
    v: FPtr,
    Q: FPtr,
    x: FPtr,
    b: FPtr,
):
    var blocks = (R + 3) // 4
    for k in range(blocks):
        for l in range(4):
            var p = 4 * k + l
            var on = p < R
            var o = 16 * k + l
            b[unsafe_offset=o] = v[unsafe_offset=p] if on else 0.0
            b[unsafe_offset=o + 4] = Q[unsafe_offset=p] if on else 0.0
            b[unsafe_offset=o + 8] = d[unsafe_offset=p] if on else 0.0
            b[unsafe_offset=o + 12] = up[unsafe_offset=p] if on else 0.0

    @inline(.always)
    def at(p: FPtr, k: Int) -> F64Q:
        return p.unsafe_offset(k).unsafe_load[width=4]()

    for k in range(blocks):
        x.unsafe_offset(4 * k).unsafe_store(
            fma(
                at(b, 16 * k),
                F64Q(w[unsafe_offset=K]),
                at(b, 16 * k + 4) * u[unsafe_offset=K],
            )
        )
    for p in range(4 * blocks, 4 * blocks + 8):
        x[unsafe_offset=p] = 0.0
    var j = K - 1
    while j >= 1:
        var w1 = F64Q(w[unsafe_offset=j])
        var u1 = F64Q(u[unsafe_offset=j])
        var w2 = F64Q(w[unsafe_offset=j - 1])
        var u2 = F64Q(u[unsafe_offset=j - 1])
        var vp = at(b, 0)
        var qp = at(b, 4)
        var dp = at(b, 8)
        var fp = at(b, 12)
        var yp = fma(qp, u1, fma(vp, w1, fma(at(x, 0), dp, at(x, 1) * fp)))
        for k in range(1, blocks + 1):
            var vq = F64Q(0.0)
            var qq = F64Q(0.0)
            var dq = F64Q(0.0)
            var fq = F64Q(0.0)
            var yq = F64Q(0.0)
            if k < blocks:
                vq = at(b, 16 * k)
                qq = at(b, 16 * k + 4)
                dq = at(b, 16 * k + 8)
                fq = at(b, 16 * k + 12)
                yq = fma(
                    qq,
                    u1,
                    fma(vq, w1, fma(at(x, 4 * k), dq, at(x, 4 * k + 1) * fq)),
                )
            var yr = yp.shuffle[1, 2, 3, 4](yq)
            x.unsafe_offset(4 * k - 4).unsafe_store(
                fma(qp, u2, fma(vp, w2, fma(yp, dp, yr * fp)))
            )
            vp = vq
            qp = qq
            dp = dq
            fp = fq
            yp = yq
        j -= 2
    if j == 0:
        for k in range(blocks):
            x.unsafe_offset(4 * k).unsafe_store(
                fma(
                    at(b, 16 * k + 4),
                    F64Q(u[unsafe_offset=0]),
                    fma(
                        at(b, 16 * k),
                        F64Q(w[unsafe_offset=0]),
                        fma(
                            at(x, 4 * k),
                            at(b, 16 * k + 8),
                            at(x, 4 * k + 1) * at(b, 16 * k + 12),
                        ),
                    ),
                )
            )


comptime HELP_IDLE = 0
comptime HELP_POSTED = 1
comptime HELP_RUNNING = 2
comptime HELP_DONE = 3
# A count of fewer cells stays on the thread that makes the plan, so that the
# hand-over to another thread does not cost more than the count.
comptime _HELP_CELLS = 16


struct _CountJob(Copyable, Movable):
    """The rows of a count lie in the pool of the plan, and its cells in the
    scratch of the thread that makes the plan."""

    var dt: Float64
    var a: Float64
    var rc: Float64
    var dx: Float64
    var rows: FPtr
    var in_len: Int
    var b0: Int
    var last: Int
    var face: Int
    var iv: FPtr
    var m: FPtr
    var dL: FPtr
    var tb: FPtr
    var dM: FPtr
    var dK: FPtr
    var in_end: Int
    var reached: Bool
    var tau: Float64
    var S: Float64

    def __init__(
        out self,
        dt: Float64,
        a: Float64,
        rc: Float64,
        dx: Float64,
        rows: FPtr,
        in_len: Int,
        b0: Int,
        last: Int,
        face: Int,
        scratch: StepScratch,
    ):
        self.dt = dt
        self.a = a
        self.rc = rc
        self.dx = dx
        self.rows = rows
        self.in_len = in_len
        self.b0 = b0
        self.last = last
        self.face = face
        self.iv = pd(scratch.iv)
        self.m = pd(scratch.m)
        self.dL = pd(scratch.dL)
        self.tb = pd(scratch.tb)
        self.dM = pd(scratch.dM)
        self.dK = pd(scratch.dK)
        self.in_end = b0 - 1
        self.reached = False
        self.tau = 0.0
        self.S = 0.0


struct CountHelp(Movable):
    """A count of StepPlan.make that a thread of run_evolution can take while it
    waits for the plan. Meanwhile the thread that makes the plan plans the
    other windows. On several threads, one thread makes a plan while the others
    wait for it, so the count leaves the time that they wait.

    The count is that of the particles that cool into a Chang & Cooper window
    from above (_Count). The plans spend a fifth of their time in it. On 4
    threads, the help takes 3.4 % off a step of leptohadronic_all without the
    added processes. The results stay bitwise the same."""

    var state: Int
    var job: Optional[_CountJob]

    def __init__(out self):
        self.state = HELP_IDLE
        self.job = None


comptime HelpPtr = Pointer[CountHelp, MutUntrackedOrigin]


@inline(.always)
def _state_of(h: HelpPtr) -> Pointer[Int, MutUntrackedOrigin]:
    return Pointer(to=h[].state).unsafe_origin_cast[MutUntrackedOrigin]()


def help_count(h: HelpPtr) -> Bool:
    var state = _state_of(h)
    if Atomic[Int].load[ordering=Ordering.acquire](state) != HELP_POSTED:
        return False
    var posted = HELP_POSTED
    if not Atomic[Int].compare_exchange(state, posted, HELP_RUNNING):
        return False
    _count_cells(h[].job.value())
    Atomic[Int].store[ordering=Ordering.release](state, HELP_DONE)
    return True


@inline(.never)
def _count_cells(mut job: _CountJob):
    var dx = job.dx
    var b0 = job.b0
    var iv = job.iv
    var m = job.m
    var dL = job.dL
    var tb = job.tb
    var dM = job.dM
    var dK = job.dK
    var C = _Count(job.dt, job.a, job.rc, job.rows, job.in_len)
    var reached = job.face == b0
    var in_end = b0 - 1
    if not reached:
        # The half cell from the face of the window up to the first center
        # has the rates and the densities of that center.
        in_end = b0
        var j = b0
        var v = 0.5 * dx * iv[unsafe_offset=j]
        var s = 0.5 * dx * m[unsafe_offset=j]
        var on = C.cell(0.5 * dx, v, s, 0.0, 0.0, v, s, 0, 0)
        while on and j < job.last:
            if j + 1 == job.face:
                v = 0.5 * dx * iv[unsafe_offset=j]
                s = 0.5 * dx * m[unsafe_offset=j]
                reached = C.cell(0.5 * dx, v, s, 0.0, 0.0, v, s, j - b0, j - b0)
                break
            on = C.cell(
                dx,
                dx * iv[unsafe_offset=j],
                dx * m[unsafe_offset=j],
                dL[unsafe_offset=j],
                dM[unsafe_offset=j],
                tb[unsafe_offset=j],
                dK[unsafe_offset=j],
                j - b0,
                j - b0 + 1,
            )
            j += 1
            in_end = j
    job.in_end = in_end
    job.reached = reached
    job.tau = C.tau
    job.S = C.S


struct _Count:
    var dt: Float64
    var a: Float64
    var rc: Float64
    var q_rc: Float64
    var tau: Float64
    var S: Float64
    var rows: FPtr
    var stride: Int

    def __init__(
        out self, dt: Float64, a: Float64, rc: Float64, rows: FPtr, stride: Int
    ):
        self.dt = dt
        self.a = a
        self.rc = rc
        self.q_rc = _escape_step(a, rc)[1]
        self.tau = 0.0
        self.S = 0.0
        self.rows = rows
        self.stride = stride

    def cell(
        mut self,
        h: Float64,
        hL: Float64,
        hM: Float64,
        dL: Float64,
        dM: Float64,
        dtau: Float64,
        dS_all: Float64,
        j0: Int,
        j1: Int,
    ) -> Bool:
        """The cooling time of a cell from its lower end to the part u is
        hL u phi1(dL u), and its escape exponent has the same form."""
        var dt = self.dt
        var tau = self.tau
        var S = self.S
        var send = h
        var dS = dS_all
        var last = False
        if tau + dtau >= dt:
            var r = (dt - tau) / hL
            send = h * (r if abs(dL * r) < 1e-12 else c_log1p(dL * r) / dL)
            dS = hM * _phi1(dM * send / h) * send / h
            last = True
        if S + dS > _S_MAX:
            var rS = (_S_MAX - S) / hM
            send = min(
                send,
                h * (rS if abs(dM * rS) < 1e-12 else c_log1p(dM * rS) / dM),
            )
            dS = _S_MAX - S
            last = True
        var scut = send
        var t_cut = dt - self.rc
        # Where dL * rr <= -1, the rc point lies beyond the asymptote of the
        # cooling time of the cell, so beyond the cell, and log1p gives NaN.
        if tau < t_cut and tau + dtau > t_cut:
            var rr = (t_cut - tau) / hL
            if dL * rr > -1.0:
                scut = min(
                    send,
                    h * (rr if abs(dL * rr) < 1e-12 else c_log1p(dL * rr) / dL),
                )
        var dS0 = dS if scut == send else hM * _phi1(dM * scut / h) * scut / h
        self._piece(0.0, scut, dS0, h, hL, hM, dL, dM, dtau, j0, j1)
        if send > scut:
            self._piece(scut, send, dS - dS0, h, hL, hM, dL, dM, dtau, j0, j1)
        if last:
            return False
        self.tau = tau + dtau
        self.S = S + dS_all
        return self.S <= _S_MAX

    @inline(.always)
    def _piece(
        self,
        s_lo: Float64,
        s_hi: Float64,
        dS: Float64,
        h: Float64,
        hL: Float64,
        hM: Float64,
        dL: Float64,
        dM: Float64,
        dtau: Float64,
        j0: Int,
        j1: Int,
    ):
        """The density n is linear in the cooling time, as the windows read a
        cell (StepPlan._plan_cooling). With the line in ln E of AM3, a window
        below a cell where |A| jumps 1000-fold took in 1.35 times the steady
        flow (an AM3 bug)."""
        if not s_hi > s_lo:
            return
        var np = 1 if not dS > 1.0 else Int(ceil(dS))
        var ds = (s_hi - s_lo) / Float64(np)
        var n0 = F64Q(0.0)
        var n1 = F64Q(0.0)
        var q0 = F64Q(0.0)
        var q1 = F64Q(0.0)
        var ln0 = F64Q(0.0)
        var ln1 = F64Q(0.0)
        var lq0 = F64Q(0.0)
        var lq1 = F64Q(0.0)
        count_ops(OPS_BLOCK, 24 * 4 * np)
        for p in range(np):
            var u = (s_lo + ds * Float64(p) + ds * _GL4_T) / h
            var eL = u * v_phi1[4](dL * u)
            var eM = u * v_phi1[4](dM * u)
            var r = max(self.dt - self.tau - hL * eL, F64Q(0.0))
            var e = ds * _GL4_W * v_exp[4](-self.S - hM * eM)
            var wn = eL * (hL / dtau)
            var late = r.lt(self.rc)
            if late.reduce_and():
                var E: F64Q
                var G: F64Q
                E, G = v_exp_phi1[4](-self.a * r)
                E *= e
                G *= e * r
                ln0 += E * (1.0 - wn)
                ln1 += E * wn
                lq0 += G * (1.0 - u)
                lq1 += G * u
            elif not late.reduce_or():
                var g = e * self.q_rc
                n0 += e * (1.0 - wn)
                n1 += e * wn
                q0 += e * (r - self.rc) * (1.0 - u)
                q1 += e * (r - self.rc) * u
                lq0 += g * (1.0 - u)
                lq1 += g * u
            else:
                var E: F64Q
                var G: F64Q
                E, G = v_exp_phi1[4](-self.a * r)
                var zero = F64Q(0.0)
                var bn = late.select(zero, e)
                var bq = late.select(zero, e * (r - self.rc))
                var an = late.select(e * E, zero)
                var aq = e * late.select(G * r, F64Q(self.q_rc))
                n0 += bn * (1.0 - wn)
                n1 += bn * wn
                q0 += bq * (1.0 - u)
                q1 += bq * u
                ln0 += an * (1.0 - wn)
                ln1 += an * wn
                lq0 += aq * (1.0 - u)
                lq1 += aq * u
        var R = self.rows
        var L = self.stride
        R[unsafe_offset=j0] += n0.reduce_add()
        R[unsafe_offset=j1] += n1.reduce_add()
        R[unsafe_offset=L + j0] += q0.reduce_add()
        R[unsafe_offset=L + j1] += q1.reduce_add()
        R[unsafe_offset=2 * L + j0] += ln0.reduce_add()
        R[unsafe_offset=2 * L + j1] += ln1.reduce_add()
        R[unsafe_offset=3 * L + j0] += lq0.reduce_add()
        R[unsafe_offset=3 * L + j1] += lq1.reduce_add()


def _adjoint_sums(
    K: Int,
    R: Int,
    G: Float64,
    beta: Float64,
    ratio: Float64,
    mom: FPtr,
    d: FPtr,
    up: FPtr,
    y: FPtr,
    z: FPtr,
):
    var rest = mom[unsafe_offset=K + 1]
    count_ops(OPS_PAIR, 4 * K * R)
    for j in range(K, -1, -1):
        var cj = mom[unsafe_offset=j]
        if j < K:
            var top = min(K - j, R - 1)
            # From the top down, because a cell takes the old value of the cell
            # below it.
            var p = top
            while p >= WD:
                var i = p - WD + 1
                var dp = ratio * _lv(d, i)
                var u = ratio * _lv(up, i - 1)
                _sv(y, i, fma(_lv(y, i), dp, _lv(y, i - 1) * u))
                _sv(z, i, fma(_lv(z, i), dp, _lv(z, i - 1) * u))
                p -= WD
            while p >= 1:
                var dp = ratio * d[unsafe_offset=p]
                var u = ratio * up[unsafe_offset=p - 1]
                y[unsafe_offset=p] = fma(
                    y[unsafe_offset=p], dp, y[unsafe_offset=p - 1] * u
                )
                z[unsafe_offset=p] = fma(
                    z[unsafe_offset=p], dp, z[unsafe_offset=p - 1] * u
                )
                p -= 1
            y[unsafe_offset=0] *= ratio * d[unsafe_offset=0]
            z[unsafe_offset=0] *= ratio * d[unsafe_offset=0]
        y[unsafe_offset=0] += G * cj
        z[unsafe_offset=0] += G * rest / beta
        rest += cj
