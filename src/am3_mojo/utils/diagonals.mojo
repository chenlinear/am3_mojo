"""On AM3's logarithmic grids, a kernel of the product of two energies depends
on the sum of their bins, and a kernel of the ratio on the difference. Away from
its threshold, such a kernel is usually a short sum of powers of the energy
times powers of the logarithm of the energy. One pass over the input then gives
this part of all rows. From one row to the next, only the distances to the
input bins grow, all by one bin. A product entry by entry takes one multiply-add
for each pair of bins instead.

The other entries (Band) add up in Float32, because a register holds twice as
many of them as in Float64. The inputs span more decades than a Float32 covers,
so each piece of them has its own factor (Pieces in float32.mojo). The rows
agree with those of Float64 sums to 3e-7."""

from std.math import fma
from am3_mojo.utils.buffers import (
    F32Ptr,
    FPtr,
    Vec,
    VecF,
    nonzero_range,
    pd,
    pf,
    zeros,
    zerosf,
)
from am3_mojo.utils.count import OPS_BLOCK, OPS_KERNEL, count_ops
from am3_mojo.utils.float32 import Pieces, largest, power_of_2, to_f32
from am3_mojo.utils.libm import c_exp
from am3_mojo.utils.linalg import least_squares

# The functions of a smooth end reproduce each of its entries to this fraction.
comptime FAR_TOL = 1.0e-9
comptime FAR_BINS = 2
comptime _H_TOP = 20
comptime _Z_TOP = 90


def first_of_diagonal[k: Int = 1](m: Int, cols: Int) -> Tuple[Int, Int]:
    var d = m - k * (cols - 1)
    var j = 0 if d >= 0 else (k - 1 - d) // k
    return (d + k * j, j)


struct Band(Copyable, Movable):
    var lo: Int
    var hi: Int
    var f: Float64
    var h: VecF

    def __init__(out self):
        self.lo = 0
        self.hi = 0
        self.f = 1.0
        self.h = VecF()

    def __init__(out self, t: Vec, lo: Int, hi: Int):
        var of = pd(t).unsafe_offset(lo)
        var n = max(hi - lo, 0)
        self.lo = lo
        self.hi = hi
        self.f = power_of_2(largest(of, n), _H_TOP)
        self.h = zerosf(n)
        to_f32(self.f, of, n, pf(self.h))

    def length(self) -> Int:
        return max(self.hi - self.lo, 0)


struct BandInput(Movable):
    # The rows of a block are the values of eight registers, and the two sums
    # of each row fill the pipelines of a core.
    comptime BLOCK = 32
    # The rounding errors of Float32 sums of this many terms stay below 3e-7.
    comptime GROUP = 32

    var of_sum: Bool
    var x0: Int
    var x1: Int
    var z: Pieces

    def __init__(out self, x: FPtr, n: Int, of_sum: Bool, longest: Int):
        comptime assert Self.BLOCK <= Pieces.ZEROS
        self.of_sum = of_sum
        self.x0, self.x1 = nonzero_range(x, n)
        self.z = Pieces()
        self.z.fill(
            x.unsafe_offset(self.x0),
            self.x1 - self.x0,
            longest + Self.BLOCK - 1,
            _Z_TOP,
            of_sum,
        )

    def factor(self) -> Float64:
        return self.z.smallest_factor()

    def product[
        T: DType
    ](
        self,
        b: Band,
        shift: Int,
        rows: Int,
        alpha: Float64,
        res: Pointer[Scalar[T], MutUntrackedOrigin],
    ):
        comptime B = Self.BLOCK
        var lo = b.lo - shift
        var hi = b.hi - shift
        var h = pf(b.h).unsafe_offset(-lo)
        var a = alpha / b.f
        var i = 0
        while i + B <= rows:
            self._rows[B](h, lo, hi, rows, i, a, res)
            i += B
        if rows >= B:
            if i < rows:
                self._rows[B](h, lo, hi, rows, rows - B, a, res)
            return
        while i < rows:
            self._rows[1](h, lo, hi, rows, i, a, res)
            i += 1

    @inline(.always)
    def _rows[
        W: Int, T: DType
    ](
        self,
        h: F32Ptr,
        lo: Int,
        hi: Int,
        rows: Int,
        i: Int,
        alpha: Float64,
        res: Pointer[Scalar[T], MutUntrackedOrigin],
    ):
        var s0 = i + self.x0
        var s1 = i + W - 1 + self.x1
        if not self.of_sum:
            s0 = rows - 1 - (i + W - 1) + self.x0
            s1 = rows - 1 - i + self.x1
        s0 = max(s0, lo)
        s1 = min(s1, hi)
        var y = res.unsafe_offset(i)
        if s1 <= s0:
            y.unsafe_store(SIMD[T, W](0.0))
            return
        count_ops(OPS_KERNEL, (s1 - s0) * W // 2)
        var k = self.x1 + i - s1
        if not self.of_sum:
            k = i - (rows - 1) - self.x0 + s0
        var z: F32Ptr
        var f: Float64
        z, f = self.z.at(k)
        if self.of_sum:
            z = z.unsafe_offset(s1 - 1)
            _band_sums[W, -1](h, z, s0, s1, alpha / f, y)
        else:
            z = z.unsafe_offset(-s0)
            _band_sums[W, 1](h, z, s0, s1, alpha / f, y)


@inline(.always)
def _band_sums[
    W: Int, STEP: Int, T: DType
](
    h: F32Ptr,
    z: F32Ptr,
    s0: Int,
    s1: Int,
    alpha: Float64,
    y: Pointer[Scalar[T], MutUntrackedOrigin],
):
    comptime Row = SIMD[DType.float32, W]
    comptime GROUP = BandInput.GROUP
    var all = SIMD[DType.float64, W](0.0)
    var s = s0
    while s < s1:
        var a = Row(0.0)
        var b = Row(0.0)
        var end = min(s + GROUP, s1)
        while s + 2 <= end:
            a = Row(h[unsafe_offset=s]).fma(
                z.unsafe_offset(STEP * s).unsafe_load[width=W](), a
            )
            b = Row(h[unsafe_offset=s + 1]).fma(
                z.unsafe_offset(STEP * (s + 1)).unsafe_load[width=W](), b
            )
            s += 2
        if s < end:
            a = Row(h[unsafe_offset=s]).fma(
                z.unsafe_offset(STEP * s).unsafe_load[width=W](), a
            )
            s += 1
        all += (a + b).cast[DType.float64]()
    y.unsafe_store((alpha * all).cast[T]())


struct SmoothEnd[N: Int, P: Int](Copyable, Movable):
    """Binomials C(u, p) stand for the powers of the logarithm, because a step
    in u only adds C(u, p - 1) to C(u, p). So all running sums add terms of one
    sign."""

    var on: Bool
    var start: Int
    var r: SIMD[DType.float64, Self.N]
    var c: Array[SIMD[DType.float64, Self.N], Self.P]

    def __init__(out self):
        self.on = False
        self.start = 0
        self.r = 0.0
        self.c = Array[SIMD[DType.float64, Self.N], Self.P](fill=0.0)

    def __init__(
        out self,
        t: Vec,
        lo: Int,
        hi: Int,
        upper: Bool,
        rates: SIMD[DType.float64, Self.N],
        dlnE: Float64,
    ):
        """If the functions fit an end, they also fit every shorter one."""
        self = Self()
        for a in range(Self.N):
            self.r[a] = c_exp(-rates[a] * dlnE)
        var shortest = FAR_BINS * Self.N * Self.P
        var longest = hi - lo
        if longest < shortest:
            return
        var d = 1 if upper else -1
        var end = hi - 1 if upper else lo
        if not self._fit(t, end, shortest, d):
            return
        while longest > shortest:
            var n = (shortest + longest + 1) // 2
            if self._fit(t, end, n, d):
                shortest = n
            else:
                longest = n - 1
        self.on = self._fit(t, end, shortest, d)

    def _fit(mut self, t: Vec, end: Int, n: Int, d: Int) -> Bool:
        comptime F = Self.N * Self.P
        self.start = end - d * (n - 1)
        var A = zeros((F + 1) * n)
        var f = zeros(F * n)
        for a in range(Self.N):
            var power = 1.0
            for u in range(n):
                var binomial = power
                for p in range(Self.P):
                    f[(p * Self.N + a) * n + u] = binomial
                    binomial *= Float64(u - p) / Float64(p + 1)
                power *= self.r[a]
        for u in range(n):
            var v = t[self.start + d * u]
            if v == 0.0:
                return False
            for k in range(F):
                A[k * n + u] = f[k * n + u] / v
            A[F * n + u] = 1.0
        var c = least_squares(A, n, F)
        for p in range(Self.P):
            for a in range(Self.N):
                self.c[p][a] = c[p * Self.N + a]
        for u in range(n):
            var s = 0.0
            for k in range(F):
                s += c[k] * f[k * n + u]
            var v = t[self.start + d * u]
            if not abs(s - v) <= FAR_TOL * abs(v):
                return False
        return True

    def add_rows(
        self,
        x: FPtr,
        j0: Int,
        nx: Int,
        dj: Int,
        i0: Int,
        di: Int,
        rows: Int,
        alpha: Float64,
        res: FPtr,
    ):
        var n = rows - i0 if di > 0 else i0 + 1
        if n <= 0:
            return
        count_ops(OPS_BLOCK, n * Self.N * (3 * Self.P - 1))
        var r = self.r
        var s = Array[SIMD[DType.float64, Self.N], Self.P](fill=0.0)
        for k in range(n):
            comptime for q in range(1, Self.P):
                comptime p = Self.P - q
                s[p] = r.fma(s[p], r * s[p - 1])
            var v = x[unsafe_offset=j0 + k * dj] if k < nx else 0.0
            s[0] = r.fma(s[0], SIMD[DType.float64, Self.N](v))
            var i = i0 + k * di
            if i < 0 or i >= rows:
                continue
            var y = self.c[0] * s[0]
            comptime for p in range(1, Self.P):
                y = self.c[p].fma(s[p], y)
            res[unsafe_offset=i] = fma(
                alpha, y.reduce_add(), res[unsafe_offset=i]
            )


struct DiagonalKernel[P: Int](Copyable, Movable):
    var rows: Int
    var cols: Int
    var of_sum: Bool
    var band: Band
    var upper: SmoothEnd[4, Self.P]
    var lower: SmoothEnd[8, 1]

    def __init__(out self):
        self.rows = 0
        self.cols = 0
        self.of_sum = True
        self.band = Band()
        self.upper = SmoothEnd[4, Self.P]()
        self.lower = SmoothEnd[8, 1]()

    def __init__(
        out self,
        rows: Int,
        cols: Int,
        var t: Vec,
        dlnE: Float64,
        rates: SIMD[DType.float64, 4] = SIMD[DType.float64, 4](1, 2, 3, 4),
        of_sum: Bool = True,
        smooth_below: Bool = False,
    ):
        debug_assert(len(t) == rows + cols - 1, "a value for each diagonal")
        self = Self()
        if not of_sum:
            t.reverse()
        self.rows = rows
        self.cols = cols
        self.of_sum = of_sum
        var lo: Int
        var hi: Int
        lo, hi = nonzero_range(pd(t), len(t))
        if hi == len(t):
            self.upper = SmoothEnd[4, Self.P](t, lo, hi, True, rates, dlnE)
            if self.upper.on:
                hi = self.upper.start
        if smooth_below and lo == 0:
            self.lower = SmoothEnd[8, 1](
                t,
                lo,
                hi,
                False,
                SIMD[DType.float64, 8](0, 1, 2, 3, 4, 5, 6, 7),
                dlnE,
            )
            if self.lower.on:
                lo = self.lower.start + 1
        self.band = Band(t, lo, hi)

    def apply(self, x: FPtr, alpha: Float64, res: FPtr):
        var z = BandInput(x, self.cols, self.of_sum, self.band.length())
        z.product(self.band, 0, self.rows, alpha, res)
        var x0 = z.x0
        var x1 = z.x1
        if x1 <= x0:
            return
        var n = x1 - x0
        if self.upper.on:
            var i = self.upper.start - (x1 - 1)
            if not self.of_sum:
                i = self.rows - 1 - i
            self.upper.add_rows(
                x,
                x1 - 1,
                n,
                -1,
                i,
                1 if self.of_sum else -1,
                self.rows,
                alpha,
                res,
            )
        if self.lower.on:
            var i = self.lower.start - x0
            if not self.of_sum:
                i = self.rows - 1 - i
            self.lower.add_rows(
                x, x0, n, 1, i, -1 if self.of_sum else 1, self.rows, alpha, res
            )
