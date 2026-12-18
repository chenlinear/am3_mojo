from std.math import fma, isfinite, sqrt
from am3_mojo.utils.buffers import (
    F32Ptr,
    FPtr,
    Vec,
    VecF,
    VecI,
    WD,
    nonzero_range,
    pd,
    pf,
    pi_,
    zeros,
    zerosf,
    zerosi,
)
from am3_mojo.utils.count import OPS_KERNEL, count_ops
from am3_mojo.utils.float32 import largest, power_of_2, to_f32


# The inputs of the Float32 sums have a largest value of about 2^_TOP, so that
# the range of Float32 covers 190 powers of two below it.
comptime CHUNK = 16
comptime GROUP = 64
comptime _TOP = 64


struct PackedRows(Copyable, Movable):
    """A dense matrix as Float32 takes half the memory. The products read the
    matrices of a step from memory, not from the cache, so they take about half
    the time.

    A Float32 covers fewer decades than the kernels, so a row has a factor near
    its largest entry. The factors are powers of two, so that the rounding of an
    entry does not depend on the others of its row. `ok` is False if an entry is
    still too small for all digits of a Float32.

    A chunk of CHUNK rows holds only its columns from the first nonzero one to
    the last, column after column, so that the product reads it in sequence."""

    var ok: Bool
    var scale: Vec
    var jlo: VecI
    var jhi: VecI
    var off: VecI
    var data: VecF

    def __init__(out self):
        self.ok = False
        self.scale = Vec()
        self.jlo = VecI()
        self.jhi = VecI()
        self.off = VecI()
        self.data = VecF()

    def __init__(out self, rows: Int, cols: Int, p: FPtr):
        comptime SMALLEST = 1.1754943508222875e-38
        comptime EXPONENT = UInt64(0x7FF0_0000_0000_0000)
        self = PackedRows()
        var nc = (rows + CHUNK - 1) // CHUNK
        var top = zeros(nc * CHUNK)
        var low = Vec(length=rows, fill=Float64.max)
        for j in range(cols):
            for i in range(rows):
                var v = abs(p[unsafe_offset=j * rows + i])
                top[i] = max(top[i], v)
                if v > 0.0:
                    low[i] = min(low[i], v)
        for i in range(rows):
            if not (isfinite(top[i]) and low[i] >= SMALLEST * top[i]):
                return
            var power = Float64(
                from_bits=top[i].to_bits[DType.uint64]() & EXPONENT
            )
            if top[i] > 0.0 and power == 0.0:
                return
            top[i] = power
        self.ok = True
        self.jlo = zerosi(nc)
        self.jhi = zerosi(nc)
        self.off = zerosi(nc)
        var total = 0
        for c in range(nc):
            var lo = cols
            var hi = 0
            for j in range(cols):
                for i in range(c * CHUNK, min(c * CHUNK + CHUNK, rows)):
                    if p[unsafe_offset=j * rows + i] != 0.0:
                        lo = min(lo, j)
                        hi = j + 1
            self.jlo[c] = min(lo, hi)
            self.jhi[c] = hi
            self.off[c] = total
            total += (hi - min(lo, hi)) * CHUNK
        self.data = zerosf(total)
        for c in range(nc):
            for j in range(self.jlo[c], self.jhi[c]):
                var k = self.off[c] + (j - self.jlo[c]) * CHUNK
                for i in range(c * CHUNK, min(c * CHUNK + CHUNK, rows)):
                    if top[i] > 0.0:
                        self.data[k + i - c * CHUNK] = Float32(
                            p[unsafe_offset=j * rows + i] / top[i]
                        )
        self.scale = top^

    def gemv(
        self, x: FPtr, cols: Int, alpha: Float64, res: FPtr, r0: Int, r1: Int
    ):
        """A row does not depend on the rows beside it.

        The products of each GROUP columns add up in Float32 with their own
        power of two for x, and then go to Float64 sums. So a sum has few terms,
        and the rows agree with those of a Float64 sum to about 2e-7."""
        # Outside the nonzero range of x, the columns add exact zeros. The
        # hadron densities fill only a part of their grid.
        var x0: Int
        var x1: Int
        x0, x1 = nonzero_range(x, cols)
        var xs = VecF(unsafe_uninit_length=cols)
        var unscale = Vec(unsafe_uninit_length=cols // GROUP + 1)
        for g in range(x0 // GROUP, (x1 + GROUP - 1) // GROUP):
            var j0 = max(g * GROUP, x0)
            var j1 = min(g * GROUP + GROUP, x1)
            var f = power_of_2(largest(x.unsafe_offset(j0), j1 - j0), _TOP)
            unscale[g] = 1.0 / f
            to_f32(f, x.unsafe_offset(j0), j1 - j0, pf(xs).unsafe_offset(j0))
        for c in range(r0 // CHUNK, (r1 + CHUNK - 1) // CHUNK):
            var first = self.jlo[c]
            var j = max(first, x0)
            var j1 = min(self.jhi[c], x1)
            var q = pf(self.data).unsafe_offset(self.off[c] - first * CHUNK)
            count_ops(OPS_KERNEL, max(0, j1 - j) * CHUNK // 2)
            var sum = SIMD[DType.float64, CHUNK](0.0)
            while j < j1:
                var g = j // GROUP
                var end = min(j1, (g + 1) * GROUP)
                sum = _group_sums(q, pf(xs), j, end).fma(
                    SIMD[DType.float64, CHUNK](unscale[g]), sum
                )
                j = end
            var y = (
                sum
                * alpha
                * pd(self.scale)
                .unsafe_offset(c * CHUNK)
                .unsafe_load[width=CHUNK]()
            )
            var r = c * CHUNK
            if r >= r0 and r + CHUNK <= r1:
                res.unsafe_offset(r).unsafe_store(y)
            else:
                for l in range(max(r0 - r, 0), min(CHUNK, r1 - r)):
                    res[unsafe_offset=r + l] = y[l]


@inline(.always)
def _group_sums(
    q: F32Ptr, x: F32Ptr, j0: Int, j1: Int
) -> SIMD[DType.float64, CHUNK]:
    """Four columns go to sums of their own, so that the chains of the
    multiply-adds overlap."""
    comptime R = SIMD[DType.float32, CHUNK]
    var s = Array[R, 4](fill=0.0)
    var j = j0
    while j + 4 <= j1:
        comptime for k in range(4):
            s[k] = (
                q.unsafe_offset((j + k) * CHUNK)
                .unsafe_load[width=CHUNK]()
                .fma(R(x[unsafe_offset=j + k]), s[k])
            )
        j += 4
    while j < j1:
        s[0] = (
            q.unsafe_offset(j * CHUNK)
            .unsafe_load[width=CHUNK]()
            .fma(R(x[unsafe_offset=j]), s[0])
        )
        j += 1
    return ((s[0] + s[1]) + (s[2] + s[3])).cast[DType.float64]()


struct MatD(Copyable, Movable):
    """A kernel that depends on the ratio or on the product of two energies
    alone is a DiagonalKernel instead (diagonals.mojo).

    The products add up in Float32 (PackedRows). If the entries do not fit a
    Float32, they add up in Float64. Then gemv skips the rows that `analyze()`
    finds empty in a column block, because they add only exact zeros."""

    var rows: Int
    var cols: Int
    var data: Vec
    var sp_lo: VecI
    var sp_hi: VecI
    var sp_valid: Bool
    var packed: PackedRows

    def __init__(out self):
        self.rows = 0
        self.cols = 0
        self.data = Vec()
        self.sp_lo = VecI()
        self.sp_hi = VecI()
        self.sp_valid = False
        self.packed = PackedRows()

    def __init__(out self, rows: Int, cols: Int):
        self.rows = rows
        self.cols = cols
        self.data = zeros(rows * cols)
        self.sp_lo = VecI()
        self.sp_hi = VecI()
        self.sp_valid = False
        self.packed = PackedRows()

    def analyze(mut self):
        var block = gemv_block_cols[8](self.rows, self.cols)
        var nb = (self.cols + block - 1) // block if self.cols > 0 else 0
        self.sp_lo = zerosi(nb)
        self.sp_hi = zerosi(nb)
        var p = pd(self.data)
        for b in range(nb):
            var lo = self.rows
            var hi = 0
            for j in range(b * block, min(b * block + block, self.cols)):
                for i in range(self.rows):
                    if p[unsafe_offset=j * self.rows + i] != 0.0:
                        lo = min(lo, i)
                        hi = max(hi, i + 1)
            if hi <= lo:
                lo = 0
                hi = 0
            self.sp_lo[b] = lo
            self.sp_hi[b] = hi
        self.packed = PackedRows(self.rows, self.cols, p)
        self.sp_valid = True

    @inline(.always)
    def ptr(ref self) -> FPtr:
        return pd(self.data)

    @inline(.always)
    def get(self, i: Int, j: Int) -> Float64:
        return self.data[j * self.rows + i]

    @inline(.always)
    def set(mut self, i: Int, j: Int, v: Float64):
        self.data[j * self.rows + i] = v
        self.sp_valid = False


struct MatI(Copyable, Movable):
    var rows: Int
    var data: VecI

    def __init__(out self):
        self.rows = 0
        self.data = VecI()

    def __init__(out self, rows: Int, cols: Int):
        self.rows = rows
        self.data = zerosi(rows * cols)

    @inline(.always)
    def get(self, i: Int, j: Int) -> Int:
        return self.data[j * self.rows + i]

    @inline(.always)
    def set(mut self, i: Int, j: Int, v: Int):
        self.data[j * self.rows + i] = v


@inline(.always)
def axpy(n: Int, w: Float64, src: FPtr, dst: FPtr):
    """The compiler keeps the plain loop scalar, one element per pass. Each
    element takes one fused multiply-add in the SIMD loop and in the rest, so
    the result does not depend on n."""
    comptime W = WD
    var wv = SIMD[DType.float64, W](w)
    var m = 0
    while m + W <= n:
        var d = dst.unsafe_offset(m)
        d.unsafe_store(
            src.unsafe_offset(m)
            .unsafe_load[width=W]()
            .fma(wv, d.unsafe_load[width=W]())
        )
        m += W
    while m < n:
        dst[unsafe_offset=m] = fma(
            src[unsafe_offset=m], w, dst[unsafe_offset=m]
        )
        m += 1


@inline(.always)
def scale(n: Int, f: Float64, p: FPtr):
    comptime W = WD
    var fv = SIMD[DType.float64, W](f)
    var m = 0
    while m + W <= n:
        var d = p.unsafe_offset(m)
        d.unsafe_store(d.unsafe_load[width=W]() * fv)
        m += W
    while m < n:
        p[unsafe_offset=m] *= f
        m += 1


def dot_f32(a: F32Ptr, b: FPtr, n: Int) -> Float64:
    count_ops(OPS_KERNEL, n)
    var sum = SIMD[DType.float64, WD](0.0)
    var i = 0
    while i + WD <= n:
        sum = (
            a.unsafe_offset(i)
            .unsafe_load[width=WD]()
            .cast[DType.float64]()
            .fma(b.unsafe_offset(i).unsafe_load[width=WD](), sum)
        )
        i += WD
    var s = sum.reduce_add()
    while i < n:
        s = fma(Float64(a[unsafe_offset=i]), b[unsafe_offset=i], s)
        i += 1
    return s


def gemv_block_cols[elt_size: Int](rows: Int, cols: Int) -> Int:
    """If a block of 16 does not stay in cache, a block has 4 columns."""
    if cols < 128:
        return cols
    return 16 if rows * elt_size < 32000 else 4


def gemv_block_rows[
    dtype: DType, W: Int
](
    A: Pointer[Scalar[dtype], MutUntrackedOrigin],
    lda: Int,
    j2: Int,
    jend: Int,
    x: Pointer[Scalar[dtype], MutUntrackedOrigin],
    alpha: Scalar[dtype],
    res: Pointer[Scalar[dtype], MutUntrackedOrigin],
    r0: Int,
    r1: Int,
):
    var i = r0
    var valpha = SIMD[dtype, W](alpha)
    count_ops(OPS_KERNEL, (r1 - r0) * (jend - j2))
    # The sum of a row is a chain of additions, one per column. Four vectors of
    # rows go through the columns together, so that their chains overlap. A
    # row adds the same products in the same order as in the loops below.
    while i + 4 * W <= r1:
        var c0 = SIMD[dtype, W](0)
        var c1 = SIMD[dtype, W](0)
        var c2 = SIMD[dtype, W](0)
        var c3 = SIMD[dtype, W](0)
        for j in range(j2, jend):
            var col = A.unsafe_offset(j * lda + i)
            var xv = SIMD[dtype, W](x[unsafe_offset=j])
            c0 = col.unsafe_load[width=W]().fma(xv, c0)
            c1 = col.unsafe_offset(W).unsafe_load[width=W]().fma(xv, c1)
            c2 = col.unsafe_offset(2 * W).unsafe_load[width=W]().fma(xv, c2)
            c3 = col.unsafe_offset(3 * W).unsafe_load[width=W]().fma(xv, c3)
        var rp = res.unsafe_offset(i)
        rp.unsafe_store(c0.fma(valpha, rp.unsafe_load[width=W]()))
        rp.unsafe_offset(W).unsafe_store(
            c1.fma(valpha, rp.unsafe_offset(W).unsafe_load[width=W]())
        )
        rp.unsafe_offset(2 * W).unsafe_store(
            c2.fma(valpha, rp.unsafe_offset(2 * W).unsafe_load[width=W]())
        )
        rp.unsafe_offset(3 * W).unsafe_store(
            c3.fma(valpha, rp.unsafe_offset(3 * W).unsafe_load[width=W]())
        )
        i += 4 * W
    while i + W <= r1:
        var c = SIMD[dtype, W](0)
        for j in range(j2, jend):
            var a = A.unsafe_offset(j * lda + i).unsafe_load[width=W]()
            c = a.fma(SIMD[dtype, W](x[unsafe_offset=j]), c)
        var rp = res.unsafe_offset(i)
        rp.unsafe_store(c.fma(valpha, rp.unsafe_load[width=W]()))
        i += W
    comptime W4 = 4 if W > 4 else W
    while i + W4 <= r1:
        var c = SIMD[dtype, W4](0)
        for j in range(j2, jend):
            var a = A.unsafe_offset(j * lda + i).unsafe_load[width=W4]()
            c = a.fma(SIMD[dtype, W4](x[unsafe_offset=j]), c)
        var rp = res.unsafe_offset(i)
        rp.unsafe_store(
            c.fma(SIMD[dtype, W4](alpha), rp.unsafe_load[width=W4]())
        )
        i += W4
    while i < r1:
        var c = Scalar[dtype](0)
        for j in range(j2, jend):
            c = fma(A[unsafe_offset=j * lda + i], x[unsafe_offset=j], c)
        res[unsafe_offset=i] = fma(c, alpha, res[unsafe_offset=i])
        i += 1


def gemv_d(mut A: MatD, x: FPtr, alpha: Float64, res: FPtr):
    if not A.sp_valid:
        A.analyze()
    gemv(A, x, alpha, res)


def gemv(A: MatD, x: FPtr, alpha: Float64, res: FPtr):
    """The function is `gemv_d` for an analyzed A, which several threads can use
    at once."""
    gemv_rows(A, x, alpha, res, 0, A.rows)


def gemv_rows(A: MatD, x: FPtr, alpha: Float64, res: FPtr, r0: Int, r1: Int):
    """The function gives the rows [r0, r1) of `gemv_d` bitwise, for an analyzed
    A. Every row adds the same products in the same order, in whichever block of
    rows it falls. The columns that a block reaches beyond the band of a row add
    exact zeros."""
    if r1 <= r0:
        return
    if A.packed.ok:
        A.packed.gemv(x, A.cols, alpha, res, r0, r1)
        return
    for i in range(r0, r1):
        res[unsafe_offset=i] = 0
    var block = gemv_block_cols[8](A.rows, A.cols)
    var Ap = pd(A.data)
    # Outside the nonzero range of x, the columns add exact zeros to the sum of
    # every row. The hadron densities fill only a part of their grid.
    var x0: Int
    var x1: Int
    x0, x1 = nonzero_range(x, A.cols)
    for b in range(len(A.sp_lo)):
        var lo = max(A.sp_lo[b], r0)
        var hi = min(A.sp_hi[b], r1)
        var j2 = max(b * block, x0)
        var jend = min(b * block + block, A.cols, x1)
        if hi <= lo or jend <= j2:
            continue
        gemv_block_rows[DType.float64, WD](
            Ap, A.rows, j2, jend, x, alpha, res, lo, hi
        )


def least_squares(mut A: Vec, n: Int, nf: Int, targets: Int = 1) -> Vec:
    """The function orthogonalizes the columns by the modified Gram-Schmidt
    method, because the normal equations lose half of the digits."""
    var nc = nf + targets
    var R = zeros(nf * nc)
    for f in range(nf):
        var a = pd(A).unsafe_offset(f * n)
        var s = 0.0
        for x in range(n):
            s += a[unsafe_offset=x] * a[unsafe_offset=x]
        s = sqrt(s)
        R[f * nc + f] = s
        scale(n, 1.0 / s, a)
        for g in range(f + 1, nc):
            var b = pd(A).unsafe_offset(g * n)
            var r = 0.0
            for x in range(n):
                r += a[unsafe_offset=x] * b[unsafe_offset=x]
            R[f * nc + g] = r
            axpy(n, -r, a, b)
    var c = zeros(nf * targets)
    for t in range(targets):
        for f in range(nf - 1, -1, -1):
            var v = R[f * nc + nf + t]
            for g in range(f + 1, nf):
                v -= R[f * nc + g] * c[t * nf + g]
            c[t * nf + f] = v / R[f * nc + f]
    return c^


# ------------------------------------------------------------------------------
# sums of shifted columns
# ------------------------------------------------------------------------------
# A sum of columns reads up to this many values past the last row of a column.
comptime COLUMN_PAD = 4 * WD


struct Columns(Copyable, Movable):
    var at: VecI
    var w: Vec

    def __init__(out self):
        self.at = VecI()
        self.w = Vec()

    def add(mut self, at: Int, w: Float64):
        self.at.append(at)
        self.w.append(w)

    @inline(.never)
    def add_to(
        self, p: FPtr, row0: Int, rows: Int, res: FPtr, columns: Int = Int.max
    ):
        """A block of 4 WD rows keeps all pipes of a core busy, because a
        multiply-add takes four cycles."""
        comptime B = 4 * WD
        var n = min(columns, len(self.w))
        if n <= 0 or rows <= row0:
            return
        count_ops(OPS_KERNEL, n * (rows - row0))
        var i = row0
        while i + B <= rows:
            self._block[4](p, n, i, res.unsafe_offset(i))
            i += B
        if i == rows:
            return
        var last = Array[Float64, B](fill=0.0)
        var q = Pointer(to=last[0]).unsafe_origin_cast[MutUntrackedOrigin]()
        if rows - i <= 2 * WD:
            self._block[2](p, n, i, q)
        else:
            self._block[4](p, n, i, q)
        for k in range(rows - i):
            res[unsafe_offset=i + k] += q[unsafe_offset=k]
        _ = last

    @inline(.always)
    def _block[B: Int](self, p: FPtr, n: Int, i: Int, res: FPtr):
        comptime V = SIMD[DType.float64, WD]
        var at = pi_(self.at)
        var w = pd(self.w)
        var a = Array[V, B](fill=V(0.0))
        for k in range(n):
            var wk = V(w[unsafe_offset=k])
            var x = p.unsafe_offset(at[unsafe_offset=k] + i)
            comptime for j in range(B):
                a[j] = fma(
                    x.unsafe_offset(j * WD).unsafe_load[width=WD](), wk, a[j]
                )
        comptime for j in range(B):
            var r = res.unsafe_offset(j * WD)
            r.unsafe_store(r.unsafe_load[width=WD]() + a[j])


def lu_columns_dominant(mut M: Vec, n: Int):
    """A matrix whose diagonal outweighs the rest of its column keeps that
    property in the elimination, so it needs no pivots and stays stable."""
    for p in range(n):
        var pivot = M[p * n + p]
        for i in range(p + 1, n):
            var f = M[i * n + p] / pivot
            M[i * n + p] = f
            if f != 0.0:
                for j in range(p + 1, n):
                    M[i * n + j] -= f * M[p * n + j]


def lu_solve(M: Vec, n: Int, mut z: Vec):
    for i in range(n):
        var s = z[i]
        for j in range(i):
            s -= M[i * n + j] * z[j]
        z[i] = s
    for i in range(n - 1, -1, -1):
        var s = z[i]
        for j in range(i + 1, n):
            s -= M[i * n + j] * z[j]
        z[i] = s / M[i * n + i]
