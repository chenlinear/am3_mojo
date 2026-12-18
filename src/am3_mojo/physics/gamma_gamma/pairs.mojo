"""The pairs of photons i >= j (m = i + j, d = i - j), which the channels of
gamma_gamma.mojo share.

Points. The energy of both photons lies between the points b = (i - ip) + ad[d]
and b + 1 of the hadron grid. Here ip is the photon bin of m_e c^2. The point
above takes the share wd[d] of a pair, which keeps the number and the energy.
From d = dcut on, ad[d] is constant, so b = i - c0, and
wd[d] = w_inf + c_w e^{-d dlnE}. G_m[b] is the sum of n_i n_j times the share
over the pairs of one m at the point b.

Near rows. The resonance f2(1270) lies in the rows m < m1. So near_rows computes
the G_m of these rows.

Far rows. For m >= m1, the tables of all channels are sums of a few functions
f(m) = s^e mu^a, with mu = m - m1 and s = e^{mu dlnE}, times 1/s^2. So the far
rows reach the products only through the moments
V_f[b] = sum_{m >= m1} f(m) / s^2 G_m[b], which far_moments computes:

- The pairs with d < dcut lie on a few lines m - 2 b = const. So the code adds
  them up on these lines first.
- For one photon i, the partners j of the pairs with d >= dcut fill the window
  from m1 - i to i - dcut. From i to i + 1, the window gets one bin at each end,
  and m grows by one for the old partners. So the sum of n_j f(m) / s^2 over the
  window follows from the one of i in one step. All its terms are positive.

The term e^{-d dlnE} of wd multiplies the function (e, a) by a factor of i and
turns it into (e + 1, a)."""

from std.math import floor, fma
from am3_mojo.model.arrays import AM3Arrays
from am3_mojo.physics.gamma_gamma.pions import F2_MASS
from am3_mojo.utils.buffers import (
    FPtr,
    Vec,
    VecI,
    WD,
    nonzero_range,
    pd,
    zeros,
    zerosi,
)
from am3_mojo.utils.constants import MASS_E, MASS_MU
from am3_mojo.utils.count import OPS_BLOCK, OPS_KERNEL, OPS_PAIR, count_ops
from am3_mojo.utils.libm import c_exp, c_expm1, c_log, c_log1p
from am3_mojo.utils.linalg import COLUMN_PAD

# The far rows start this many bins of m above the peak of the f2(1270).
comptime GG_FAR = 20
# The far functions fill two vectors (far_function).
comptime GG_LANES = 2 * WD
comptime GG_PASS = 4
# The soft products (gamma_gamma.mojo) start at the point x = e^-6.
comptime GG_SOFT = 60
# The photons lie between zeros, because the vectors read beyond their ends.
comptime PAD = 5 * WD

comptime F8 = SIMD[DType.float64, WD]


@inline(.always)
def far_function(a: Int, e: Int) -> Int:
    """The function (e + 1, a) is at the place before that of (e, a)."""
    if a == 0:
        return 2 - e
    if a == 1:
        return 11 - e
    return 15 - e


@inline(.always)
def far_powers(f: Int) -> Tuple[Int, Int]:
    if f < 9:
        return (0, 2 - f)
    if f < 14:
        return (1, 11 - f)
    return (2, 15 - f)


def far_value(f: Int, mu: Int, dlnE: Float64) -> Float64:
    var p = far_powers(f)
    var v = c_exp(Float64((p[1] - 2) * mu) * dlnE)
    for _ in range(p[0]):
        v *= Float64(mu)
    return v


def first_row(mass: Float64, dat: AM3Arrays) -> Int:
    """The first m whose photons can make two particles of this mass."""
    var mf = 2.0 * c_log(mass / MASS_E) / dat.dlnE
    return 2 * dat.ind_min_energy_pho + Int(floor(mf)) + 1


struct GGPairs(Movable):
    var n: Int
    var ip: Int
    var ad: VecI
    var wd: Vec
    var dcut: Int
    var c0: Int
    var w_inf: Float64
    var c_w: Float64
    var np: Int
    var m0: Int
    var m1: Int
    var wd2: Vec
    var far: Vec
    var line: VecI
    var c_min: Int
    var n_lines: Int
    var x: Vec
    var rx: Vec
    var lo: Int
    var hi: Int
    # The rows of the arrays below are stride values apart. The zeros after the
    # np values of a row are enough for the sums of shifted rows.
    var stride: Int
    var rows: Vec
    var lines: Vec
    var moments: Vec
    var similar: Vec
    var window: Vec

    def __init__(out self):
        self.n = 0
        self.ip = 0
        self.ad = VecI()
        self.wd = Vec()
        self.dcut = 0
        self.c0 = 0
        self.w_inf = 0.0
        self.c_w = 0.0
        self.np = 0
        self.m0 = 0
        self.m1 = 0
        self.wd2 = Vec()
        self.far = Vec()
        self.line = VecI()
        self.c_min = 0
        self.n_lines = 0
        self.x = Vec()
        self.rx = Vec()
        self.lo = 0
        self.hi = 0
        self.stride = 0
        self.rows = Vec()
        self.lines = Vec()
        self.moments = Vec()
        self.similar = Vec()
        self.window = Vec()

    def set_grid(mut self, dat: AM3Arrays):
        var n = dat.nbins_pho
        var dl = dat.dlnE
        var ip = dat.ind_min_energy_pho
        self.n = n
        self.ip = ip
        self.ad = zerosi(n)
        self.wd = zeros(n)
        var g = c_log(MASS_E) / dl
        for d in range(n):
            var phi = g + c_log1p(c_exp(-Float64(d) * dl)) / dl
            var a = Int(floor(phi))
            self.ad[d] = a
            self.wd[d] = c_expm1((phi - Float64(a)) * dl) / c_expm1(dl)
        var a_inf = Int(floor(g))
        var r_inf = (g - Float64(a_inf)) * dl
        self.c0 = ip - a_inf
        self.w_inf = c_expm1(r_inf) / c_expm1(dl)
        self.c_w = c_exp(r_inf) / c_expm1(dl)
        # d = 0 takes half of its weight, so it stays with the pairs before
        # dcut.
        self.dcut = n
        while self.dcut > 1 and self.ad[self.dcut - 1] == a_inf:
            self.dcut -= 1
        var half = self._half()
        self.wd2 = zeros(2 * half)
        for d in range(n):
            self.wd2[(d & 1) * half + (d >> 1)] = self.wd[d]
        self.np = max(0, n + self.ad[0] - ip + 1)
        self.m0 = first_row(MASS_MU, dat)
        self.m1 = first_row(0.5 * F2_MASS, dat) + GG_FAR
        self.line = zerosi(self.dcut)
        var c_max = Int.min
        self.c_min = Int.max
        for d in range(self.dcut):
            self.line[d] = 2 * (ip - self.ad[d]) - d
            c_max = max(c_max, self.line[d])
            # The point above b lies two lines lower.
            self.c_min = min(self.c_min, self.line[d] - 2)
        for d in range(self.dcut):
            self.line[d] -= self.c_min
        self.n_lines = c_max - self.c_min + 1
        var top = max(2 * n - 1 - self.m1, 0) + self.n_lines + 2 * PAD
        self.far = zeros(top * GG_LANES)
        for mu in range(top):
            for f in range(GG_LANES):
                self.far[mu * GG_LANES + f] = far_value(f, mu, dl)
        self.x = zeros(n + 2 * PAD)
        self.rx = zeros(n + 2 * PAD)
        self.stride = WD + self.np + GG_SOFT + COLUMN_PAD
        self.rows = zeros((self.m1 - self.m0) * self.stride)
        self.lines = zeros(self.n_lines * self.stride)
        self.moments = zeros(GG_LANES * self.stride)
        self.similar = zeros(self.np * GG_LANES)
        self.window = zeros(self.np * GG_LANES)

    @inline(.always)
    def _half(self) -> Int:
        return (self.n + 1) // 2 + WD

    @inline(.always)
    def photons(self) -> FPtr:
        return pd(self.x).unsafe_offset(PAD)

    @inline(.always)
    def near_row(self, m: Int) -> FPtr:
        return pd(self.rows).unsafe_offset((self.m1 - 1 - m) * self.stride + WD)

    def start(mut self, pho: FPtr) -> Bool:
        """The function returns False if no pair reaches the hadron grid."""
        var n = self.n
        self.lo, self.hi = nonzero_range(pho, n)
        var x = pd(self.x).unsafe_offset(PAD)
        var rx = pd(self.rx).unsafe_offset(PAD)
        for i in range(n):
            x[unsafe_offset=i] = pho[unsafe_offset=i]
            rx[unsafe_offset=i] = pho[unsafe_offset=n - 1 - i]
        return self.np > 0 and self.hi > self.lo

    def near_rows(self):
        """Nothing but the pads follows the last photon, so the vectors can go
        past the last pair of a row."""
        var x = self.photons()
        var rx = pd(self.rx).unsafe_offset(PAD)
        var one = F8(1.0)
        for m in range(self.m0, self.m1):
            var G = self.near_row(m)
            for b in range(-1, self.np):
                G[unsafe_offset=b] = 0.0
            var i0 = (m + 1) >> 1
            var i1 = min(self.hi - 1, m - self.lo)
            var i2 = min(i1 + 1, (m + self.dcut + 1) >> 1)
            for i in range(i0, i2):
                var d = 2 * i - m
                var b = i - self.ip + self.ad[d]
                if b < -1:
                    continue
                var u = x[unsafe_offset=i] * x[unsafe_offset=m - i]
                if d == 0:
                    u *= 0.5
                var w = self.wd[d]
                G[unsafe_offset=b] += u * (1.0 - w)
                G[unsafe_offset=b + 1] += u * w
            var par = m & 1
            var w2 = pd(self.wd2).unsafe_offset(
                par * self._half() - ((m + par) >> 1)
            )
            var y = rx.unsafe_offset(self.n - 1 - m)
            var g = G.unsafe_offset(-self.c0)
            var i = max(max(i0, i2), self.c0 - 1)
            count_ops(OPS_PAIR, 2 * max(i1 + 1 - i, 0))
            var last = 0.0
            while i <= i1:
                var u = (
                    x.unsafe_offset(i).unsafe_load[width=WD]()
                    * y.unsafe_offset(i).unsafe_load[width=WD]()
                )
                var w = w2.unsafe_offset(i).unsafe_load[width=WD]()
                var above = u * w
                var t = F8(last).shuffle[7, 8, 9, 10, 11, 12, 13, 14](above)
                last = above[WD - 1]
                var p = g.unsafe_offset(i)
                p.unsafe_store(fma(u, one - w, t) + p.unsafe_load[width=WD]())
                i += WD
            if last != 0.0:
                g[unsafe_offset=i] += last

    def _add_lines(self):
        var lines = pd(self.lines)
        for c in range(self.n_lines):
            var row = lines.unsafe_offset(c * self.stride)
            for b in range(self.np):
                row[unsafe_offset=b] = 0.0
        var x = self.photons()
        for d in range(self.dcut):
            var part = 0.5 if d == 0 else 1.0
            var w = part * self.wd[d]
            var v = part * (1.0 - self.wd[d])
            var b0 = self.ad[d] - self.ip
            var at = lines.unsafe_offset(self.line[d] * self.stride + b0)
            var above = at.unsafe_offset(1 - 2 * self.stride)
            var i = max((self.m1 + d + 1) >> 1, self.lo + d)
            count_ops(OPS_KERNEL, 3 * max(self.hi - i, 0))
            while i < self.hi:
                var u = (
                    x.unsafe_offset(i).unsafe_load[width=WD]()
                    * x.unsafe_offset(i - d).unsafe_load[width=WD]()
                )
                var p = at.unsafe_offset(i)
                p.unsafe_store(fma(u, F8(v), p.unsafe_load[width=WD]()))
                p = above.unsafe_offset(i)
                p.unsafe_store(fma(u, F8(w), p.unsafe_load[width=WD]()))
                i += WD

    def far_moments(self):
        self._add_lines()
        var x = self.photons()
        var far = pd(self.far)
        var lines = pd(self.lines)
        var similar = pd(self.similar)
        var window = pd(self.window)
        var moments = pd(self.moments)
        # From one photon to the next, mu grows by one, so s^(e - 2) falls by
        # r^(2 - e).
        var step = far.unsafe_offset(GG_LANES)
        var r0 = F8(0.0)
        var r1 = F8(0.0)
        for f in range(WD):
            r0[f] = step[unsafe_offset=f]
            r1[f] = step[unsafe_offset=WD + f]
        var a0 = F8(1.0)
        var a1 = F8(1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        var from0 = F8(0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0)
        var from1 = F8(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 2.0)
        var w0 = F8(0.0)
        var w1 = F8(0.0)
        var up0 = F8(0.0)
        var up1 = F8(0.0)
        count_ops(OPS_KERNEL, self.np * self.n_lines * GG_LANES)
        for b in range(self.np):
            var mu = self.c_min + 2 * b - self.m1
            var e0 = F8(0.0)
            var e1 = F8(0.0)
            var o0 = F8(0.0)
            var o1 = F8(0.0)
            var c = max(0, -mu)
            while c < self.n_lines:
                var g = F8(lines[unsafe_offset=c * self.stride + b])
                var t = far.unsafe_offset((mu + c) * GG_LANES)
                e0 = fma(g, t.unsafe_load[width=WD](), e0)
                e1 = fma(g, t.unsafe_offset(WD).unsafe_load[width=WD](), e1)
                if c + 1 < self.n_lines:
                    g = F8(lines[unsafe_offset=(c + 1) * self.stride + b])
                    t = t.unsafe_offset(GG_LANES)
                    o0 = fma(g, t.unsafe_load[width=WD](), o0)
                    o1 = fma(g, t.unsafe_offset(WD).unsafe_load[width=WD](), o1)
                c += 2
            var v0 = e0 + o0
            var v1 = e1 + o1
            var at = similar.unsafe_offset(b * GG_LANES)
            at.unsafe_store(v0)
            at.unsafe_offset(WD).unsafe_store(v1)
            v0 += up0
            v1 += up1
            up0 = F8(0.0)
            up1 = F8(0.0)
            var i = b + self.c0
            var j = i - self.dcut
            var first = self.m1 - i
            if i < self.hi and first <= j:
                count_ops(OPS_BLOCK, 4 * GG_LANES)
                w1 = r1 * (
                    w1
                    + from0 * w0.shuffle[0, 0, 1, 2, 3, 4, 1, 2]()
                    + from1 * w1.shuffle[0, 0, 0, 0, 0, 0, 2, 3]()
                )
                w0 = r0 * w0
                if first >= 0:
                    var n1 = F8(x[unsafe_offset=first])
                    w0 = fma(n1, a0, w0)
                    w1 = fma(n1, a1, w1)
                if j > first:
                    var n2 = F8(x[unsafe_offset=j])
                    var t = far.unsafe_offset((i + j - self.m1) * GG_LANES)
                    w0 = fma(n2, t.unsafe_load[width=WD](), w0)
                    w1 = fma(
                        n2, t.unsafe_offset(WD).unsafe_load[width=WD](), w1
                    )
                at = window.unsafe_offset(b * GG_LANES)
                at.unsafe_store(w0)
                at.unsafe_offset(WD).unsafe_store(w1)
                var u0 = w0 * x[unsafe_offset=i]
                var u1 = w1 * x[unsafe_offset=i]
                var k = self.c_w * self.decay(i)
                var s1 = u0.shuffle[7, 8, 9, 10, 11, 12, 13, 14](u1) * k
                var s0 = u0.shuffle[0, 0, 1, 2, 3, 4, 5, 6]() * k
                v0 = fma(u0, F8(1.0 - self.w_inf), v0) - s0
                v1 = fma(u1, F8(1.0 - self.w_inf), v1) - s1
                up0 = fma(u0, F8(self.w_inf), s0)
                up1 = fma(u1, F8(self.w_inf), s1)
            for f in range(WD):
                moments[unsafe_offset=f * self.stride + b] = v0[f]
                moments[unsafe_offset=(WD + f) * self.stride + b] = v1[f]

    def top_row(self) -> Int:
        """The lowest l - (m1 - GG_SOFT) of the pairs that the sums `tops` of
        GGChannel._soft_products hold."""
        var i = GG_SOFT + self.c0
        return min(self.c_min + 2 * GG_SOFT, 2 * i - self.dcut - 1) - self.m1

    @inline(.always)
    def decay(self, i: Int) -> Float64:
        return self.far[(2 * i - self.m1) * GG_LANES + far_function(0, 1)]
