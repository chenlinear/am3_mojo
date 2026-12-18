"""The module takes the sums y[i] = sum_k t[k] x[i + k] with fewer
multiply-adds.

With i = 2 a + r and k = 2 b + s, the even and the odd rows are

    y[2 a]     = sum_b (t0[b] + t1[b]) x1[a + b]
                 + sum_b t0[b] (x0[a + b] - x1[a + b]),
    y[2 a + 1] = sum_b (t0[b] + t1[b]) x1[a + b]
                 + sum_b t1[b] (x0[a + b + 1] - x1[a + b]).

Here t0 and x0 hold the even entries, and t1 and x1 the odd ones. So three sums
take the place of four, each of half the length and for half the rows. Three
levels of this leave SPLIT_PARTS parts with 27/64 of the multiply-adds, and some
additions before and after them.

The differences are those of neighbors on a grid, which have about the same
size. So the part 0, which takes none, is nearly as large as y, and the others
are small against it. The others are in Float32, of which a register holds twice
as many. Where the inputs are smooth, this changes y by up to about 1e-7.

In a row, the differences cancel terms that belong to the other rows of its
block of SPLIT rows, and the rounding of these terms stays. So the small rows of
a block lose digits where y changes by a large factor in it, or where single
inputs stand out (loses_digits). There, a caller takes the plain sums of the
block (PlainRows). Most of these blocks are at the ends of a spectrum, where the
sums have few terms. A spectrum of energies falls more slowly than one of
numbers, so the callers sum up energies."""

from am3_mojo.utils.buffers import (
    F32Ptr,
    FPtr,
    Vec,
    VecF,
    VecI,
    WD,
    pd,
    pf,
    pi_,
    zeros,
    zerosf,
)
from am3_mojo.utils.count import OPS_BLOCK, count_ops
from am3_mojo.utils.float32 import power_of_2

comptime SPLIT = 8
comptime SPLIT_PARTS = 27
comptime NARROW = SPLIT_PARTS - 1
comptime PAIRS = NARROW // 2
comptime _BOTH = 0
comptime _EVEN = 1
comptime _ODD = 2
comptime _F64W = SIMD[DType.float64, WD]
comptime _F32W = SIMD[DType.float32, WD]
# A Float32 register holds ROWS rows, which the splits and joins take at once.
comptime ROWS = 4
comptime _Four = SIMD[DType.float32, ROWS]
# The split takes _SPLIT_ADDS additions for an entry of all parts, and
# join_rows takes _JOIN_ADDS additions for a row of all parts. A pair of Float32
# values counts as one operation.
comptime _SPLIT_ADDS = 50
comptime _JOIN_ADDS = 36
# A block reads up to BLOCK - 1 entries of the inputs on each side of those
# that are not zero.
comptime BLOCK = 2 * WD
# A block of rows is steep where its first and its last row differ by more than
# this factor (loses_digits).
comptime STEEP = 10.0
# The plain sums stop where the other terms are below this part of the rows.
comptime PLAIN_TOL = 1.0e-7
# The rows are zero where the inputs above them are this part of all inputs. The
# parts in Float32 cover 1e-65 of the largest input.
comptime NEGLIGIBLE = 1.0e-60
# SplitInputs.split reads up to this many values from the last one that its last
# entry needs.
comptime SPLIT_PAD = (ROWS + 1) * SPLIT
# The largest input becomes about 2^_TOP, so that the sums use the range of
# Float32.
comptime _TOP = 90


def split_factor(top: Float64) -> Float64:
    return power_of_2(top, _TOP)


def split_table(t: Vec) -> Vec:
    """The length of t must be a multiple of SPLIT."""
    var a = t.copy()
    var parts = 1
    var n = len(t)
    while parts < SPLIT_PARTS:
        var h = n // 2
        var b = zeros(3 * parts * h)
        for p in range(parts):
            for k in range(h):
                var t0 = a[p * n + 2 * k]
                var t1 = a[p * n + 2 * k + 1]
                b[(3 * p + _BOTH) * h + k] = t0 + t1
                b[(3 * p + _EVEN) * h + k] = t0
                b[(3 * p + _ODD) * h + k] = t1
        a = b^
        parts *= 3
        n = h
    return a^


struct SplitInputs(Copyable, Movable):
    var n: Int
    var stride: Int
    var wide: Vec
    var narrow: VecF

    def __init__(out self, n: Int, entries: Int):
        """The stride is a whole number of cache lines of 128 B."""
        self.n = n
        self.stride = (entries + 2 * BLOCK + 31) // 32 * 32
        self.wide = zeros(n * self.stride)
        self.narrow = zerosf(NARROW * n * self.stride)

    def clear(self, v: Int):
        var wide = pd(self.wide).unsafe_offset(v * self.stride)
        for a in range(self.stride):
            wide[unsafe_offset=a] = 0.0
        for q in range(NARROW):
            var narrow = pf(self.narrow).unsafe_offset(
                (q * self.n + v) * self.stride
            )
            for a in range(self.stride):
                narrow[unsafe_offset=a] = 0.0

    def split(self, v: Int, x: FPtr, f: Float64, first: Int, end: Int):
        """The function reads and writes whole registers, so it takes up to
        ROWS - 1 entries after the entry end - 1."""
        count_ops(OPS_BLOCK, _SPLIT_ADDS * (end - first))
        var wide = pd(self.wide).unsafe_offset(v * self.stride + BLOCK)
        var narrow = pf(self.narrow).unsafe_offset(v * self.stride + BLOCK)
        for a in range(first, end, ROWS):
            var y = Array[SIMD[DType.float64, ROWS], 2 * SPLIT](
                uninitialized=True
            )
            comptime for j in range(0, 2 * SPLIT, 2):
                var pairs = SIMD[DType.float64, 2 * ROWS]()
                comptime for l in range(ROWS):
                    pairs = pairs.insert[offset=2 * l](
                        x.unsafe_offset(SPLIT * (a + l) + j).unsafe_load[
                            width=2
                        ]()
                    )
                pairs *= f
                var both = pairs.deinterleave()
                y[j] = rebind[SIMD[DType.float64, ROWS]](both[0])
                y[j + 1] = rebind[SIMD[DType.float64, ROWS]](both[1])
            _split[0](
                y,
                wide.unsafe_offset(a),
                narrow.unsafe_offset(a),
                self.n * self.stride,
            )


@inline(.always)
def _split[
    T: DType, N: Int, //, part: Int
](x: Array[SIMD[T, ROWS], N], wide: FPtr, narrow: F32Ptr, next: Int):
    """The first difference of a part is in Float64, because it can be much
    smaller than its two entries."""
    comptime if N <= 2:
        comptime if part == 0:
            wide.unsafe_store(rebind[SIMD[DType.float64, ROWS]](x[0]))
        else:
            narrow.unsafe_offset((part - 1) * next).unsafe_store(
                x[0].cast[DType.float32]()
            )
    else:
        comptime H = N // 2
        var y = Array[SIMD[T, ROWS], H](uninitialized=True)
        comptime for j in range(H - 1 + N % 2):
            y[j] = x[2 * j + 1]
        _split[3 * part + _BOTH](y, wide, narrow, next)
        var d = Array[SIMD[DType.float32, ROWS], H](uninitialized=True)
        comptime for j in range(H - 1 + N % 2):
            d[j] = (x[2 * j] - x[2 * j + 1]).cast[DType.float32]()
        _split[3 * part + _EVEN](d, wide, narrow, next)
        comptime for j in range(H - 1 + N % 2):
            d[j] = (x[2 * j + 2] - x[2 * j + 1]).cast[DType.float32]()
        _split[3 * part + _ODD](d, wide, narrow, next)


@fieldwise_init
struct SplitRun(Copyable, ImplicitlyCopyable, Movable):
    var first_row: Int
    var blocks: Int
    var c0: Int
    var c1: Int

    def stride(self) -> Int:
        return BLOCK * self.blocks


struct SplitRows(Copyable, Movable):
    var wide: Vec
    var narrow: VecF

    def __init__(out self, rows: Int):
        self.wide = Vec(unsafe_uninit_length=rows)
        self.narrow = VecF(unsafe_uninit_length=NARROW * rows)


struct SplitBand(Copyable, Movable):
    """A band holds two sums over the same inputs, so that they share the loads,
    or the halves of one sum."""

    var shift: Array[Int, 2]
    var b0: Int
    var b1: Int
    var start: VecI
    var at: VecI
    var wide: Vec
    var narrow: VecF

    def __init__(out self, tables: List[Vec], inputs: List[Int], stride: Int):
        var n = len(inputs)
        self.shift = [0, 0]
        self.b0 = 0
        self.b1 = 0
        for t in tables:
            self.b1 = max(self.b1, len(t) // SPLIT_PARTS)
        var second = n
        if len(tables) == n:
            second = 0
            self.b0 = (self.b1 + 1) // 2
            self.b1 = 2 * self.b0
            self.shift[1] = self.b0
        self.start = [0]
        self.at = VecI()
        # Mojo 1.3.0 breaks a field that the next loops find unset (see
        # tests/unit/test_structure.py).
        self.wide = Vec()
        self.narrow = VecF()
        var of = VecI()
        for b in range(self.b0, self.b1):
            for t in range(n):
                var used = False
                for u in range(2):
                    var m = len(tables[u * second + t]) // SPLIT_PARTS
                    used = used or b - self.shift[u] < m
                if used:
                    self.at.append(inputs[t] * stride + b)
                    of.append(t)
            self.start.append(len(self.at))
        var entries = len(self.at)
        self.wide = zeros(2 * entries)
        self.narrow = zerosf(4 * PAIRS * entries)
        for b in range(self.b0, self.b1):
            for e in range(
                self.start[b - self.b0], self.start[b - self.b0 + 1]
            ):
                for u in range(2):
                    ref t = tables[u * second + of[e]]
                    var m = len(t) // SPLIT_PARTS
                    var k = b - self.shift[u]
                    if k >= m:
                        continue
                    self.wide[2 * e + u] = t[k]
                    for q in range(1, SPLIT_PARTS):
                        var p = (q - 1) // 2
                        var r = (q - 1) % 2
                        self.narrow[
                            4 * (p * entries + e) + 2 * r + u
                        ] = Float32(t[q * m + k])

    def run(self, lo: Int, hi: Int, first_row: Int, end_row: Int) -> SplitRun:
        # The entry c of the parts holds x[SPLIT c] to x[SPLIT c + 2 SPLIT - 2].
        var c0 = (lo - SPLIT + 1) // SPLIT
        var c1 = (hi - 1) // SPLIT + 1
        var row = max(first_row, c0 - (self.b1 - 1))
        var end = min(end_row, c1 - self.b0)
        return SplitRun(row, max((end - row + BLOCK - 1) // BLOCK, 0), c0, c1)

    def sum_part(
        self, p: Int, run: SplitRun, x: SplitInputs, rows: SplitRows, at: Int
    ):
        if p == 0:
            self._wide_rows(
                run,
                pd(x.wide).unsafe_offset(BLOCK),
                pd(rows.wide).unsafe_offset(at),
            )
            return
        var next = x.n * x.stride
        self._narrow_rows(
            p - 1,
            run,
            pf(x.narrow).unsafe_offset(2 * (p - 1) * next + BLOCK),
            next,
            pf(rows.narrow).unsafe_offset(
                NARROW * at + 2 * (p - 1) * run.stride()
            ),
        )

    @inline(.always)
    def _entries(self, run: SplitRun, a: Int) -> Tuple[Int, Int]:
        var start = pi_(self.start)
        var b0 = max(self.b0, run.c0 - a - (BLOCK - 1))
        var b1 = max(min(self.b1, run.c1 - a), b0)
        return (
            start[unsafe_offset=b0 - self.b0],
            start[unsafe_offset=b1 - self.b0],
        )

    def _wide_rows(self, run: SplitRun, inputs: FPtr, rows: FPtr):
        var at = pi_(self.at)
        for k in range(run.blocks):
            var a = run.first_row + k * BLOCK
            var e0: Int
            var e1: Int
            e0, e1 = self._entries(run, a)
            count_ops(OPS_BLOCK, 2 * BLOCK * (e1 - e0))
            var sum = Array[_F64W, 4](fill=0.0)
            var x = inputs.unsafe_offset(a)
            for e in range(e0, e1):
                var t = (
                    pd(self.wide).unsafe_offset(2 * e).unsafe_load[width=2]()
                )
                var y = x.unsafe_offset(at[unsafe_offset=e])
                comptime for s in range(2):
                    var v = y.unsafe_offset(s * WD).unsafe_load[width=WD]()
                    comptime for u in range(2):
                        sum[2 * s + u] = v.fma(_F64W(t[u]), sum[2 * s + u])
            var z = rows.unsafe_offset(k * BLOCK)
            comptime for s in range(2):
                comptime for u in range(2):
                    z.unsafe_offset(s * WD + u * run.stride()).unsafe_store(
                        sum[2 * s + u]
                    )

    def _narrow_rows(
        self, p: Int, run: SplitRun, inputs: F32Ptr, next: Int, rows: F32Ptr
    ):
        """The two parts of a pair, whose inputs are `next` values apart, fill
        16 registers with sums. So the chains of the multiply-adds overlap."""
        var at = pi_(self.at)
        var factors = pf(self.narrow).unsafe_offset(4 * p * len(self.at))
        for k in range(run.blocks):
            var a = run.first_row + k * BLOCK
            var e0: Int
            var e1: Int
            e0, e1 = self._entries(run, a)
            count_ops(OPS_BLOCK, 2 * BLOCK * (e1 - e0))
            var sum = Array[_F32W, 8](fill=0.0)
            var x = inputs.unsafe_offset(a)
            for e in range(e0, e1):
                var t = factors.unsafe_offset(4 * e).unsafe_load[width=4]()
                var y = x.unsafe_offset(at[unsafe_offset=e])
                comptime for r in range(2):
                    comptime for s in range(2):
                        var v = y.unsafe_offset(r * next + s * WD).unsafe_load[
                            width=WD
                        ]()
                        comptime for u in range(2):
                            comptime j = 4 * r + 2 * s + u
                            sum[j] = v.fma(_F32W(t[2 * r + u]), sum[j])
            var z = rows.unsafe_offset(k * BLOCK)
            comptime for r in range(2):
                comptime for s in range(2):
                    comptime for u in range(2):
                        z.unsafe_offset(
                            s * WD + (u * NARROW + r) * run.stride()
                        ).unsafe_store(sum[4 * r + 2 * s + u])


def join_rows(
    rows: SplitRows,
    at: Int,
    run: SplitRun,
    u: Int,
    skip: Int,
    n: Int,
    f: Float64,
    y: FPtr,
    cancel: FPtr,
):
    """The function reads and writes whole registers, so it takes up to
    ROWS - 1 rows of the parts after the row skip + n - 1."""
    count_ops(OPS_BLOCK, _JOIN_ADDS * n)
    var stride = run.stride()
    var wide = pd(rows.wide).unsafe_offset(at + u * stride + skip)
    var narrow = pf(rows.narrow).unsafe_offset(
        NARROW * (at + u * stride) + skip
    )
    for a in range(0, n, ROWS):
        var r = _join[0, SPLIT](narrow.unsafe_offset(a), stride)
        var w = wide.unsafe_offset(a).unsafe_load[width=ROWS]()
        var size = _alternating_parts(narrow.unsafe_offset(a), stride)
        var to_cancel = cancel.unsafe_offset(a)
        to_cancel.unsafe_store(
            size.cast[DType.float64]().fma(
                SIMD[DType.float64, ROWS](f),
                to_cancel.unsafe_load[width=ROWS](),
            )
        )
        comptime for j in range(0, SPLIT, 4):
            var lo = r[j].interleave(r[j + 1])
            var hi = r[j + 2].interleave(r[j + 3])
            comptime for l in range(ROWS):
                var v = lo.slice[2, offset=2 * l]().join(
                    hi.slice[2, offset=2 * l]()
                )
                var to = y.unsafe_offset(SPLIT * (a + l) + j)
                to.unsafe_store(
                    (v.cast[DType.float64]() + w[l]).fma(
                        SIMD[DType.float64, 4](f), to.unsafe_load[width=4]()
                    )
                )


@inline(.always)
def _join[part: Int, N: Int](z: F32Ptr, stride: Int) -> Array[_Four, N]:
    var y = Array[_Four, N](uninitialized=True)
    comptime if N == 1:
        comptime if part == 0:
            y[0] = 0.0
        else:
            y[0] = z.unsafe_offset((part - 1) * stride).unsafe_load[
                width=ROWS
            ]()
    else:
        var both = _join[3 * part + _BOTH, N // 2](z, stride)
        var even = _join[3 * part + _EVEN, N // 2](z, stride)
        var odd = _join[3 * part + _ODD, N // 2](z, stride)
        comptime for j in range(N // 2):
            y[2 * j] = both[j] + even[j]
            y[2 * j + 1] = both[j] + odd[j]
    return y^


@inline(.always)
def _alternating_parts(z: F32Ptr, stride: Int) -> _Four:
    """Together, the parts without t0 + t1 hold each term of the rows of a block
    once, with signs that alternate from input to input. So the sum of their
    magnitudes is small where the inputs are smooth. Where one input makes the
    rows, it is as large as all of them together."""
    var sum = _Four(0.0)
    comptime for p in range(SPLIT_PARTS):
        comptime if (
            p % 3 != _BOTH and p // 3 % 3 != _BOTH and p // 9 != _BOTH
        ):
            sum += abs(
                z.unsafe_offset((p - 1) * stride).unsafe_load[width=ROWS]()
            )
    return sum


def loses_digits(y: FPtr, cancel: Float64) -> Bool:
    var a = abs(y[unsafe_offset=0])
    var b = abs(y[unsafe_offset=SPLIT - 1])
    var least = min(a, b)
    return STEEP * least < max(a, b) or least < cancel


def top_blocks(above: Vec) -> Tuple[Int, Int]:
    var end = len(above)
    while end > 0 and above[end - 1] <= NEGLIGIBLE * above[0]:
        end -= 1
    var first = end
    while first > 0 and (
        first == end or STEEP * above[first] < above[first - 1]
    ):
        first -= 1
    return (max(first - 1, 0), end)


struct PlainRows(Movable):
    """The steps fill several sums, so that the chains of the multiply-adds
    overlap."""

    comptime SUMS = 4
    var sum: Array[SIMD[DType.float64, SPLIT], Self.SUMS]

    @inline(.always)
    def __init__(out self):
        self.sum = Array[SIMD[DType.float64, SPLIT], Self.SUMS](fill=0.0)

    @inline(.always)
    def add(mut self, t: FPtr, x: FPtr):
        count_ops(OPS_BLOCK, SPLIT * SPLIT)
        comptime for k in range(SPLIT):
            self.sum[k % Self.SUMS] = (
                x.unsafe_offset(k)
                .unsafe_load[width=SPLIT]()
                .fma(
                    SIMD[DType.float64, SPLIT](t[unsafe_offset=k]),
                    self.sum[k % Self.SUMS],
                )
            )

    @inline(.always)
    def complete(self, rest: Float64, tol: Float64 = PLAIN_TOL) -> Bool:
        var first = 0.0
        var last = 0.0
        comptime for s in range(Self.SUMS):
            first += self.sum[s][0]
            last += self.sum[s][SPLIT - 1]
        return rest <= tol * min(abs(first), abs(last))

    @inline(.always)
    def store(self, y: FPtr):
        var all = self.sum[0]
        comptime for s in range(1, Self.SUMS):
            all += self.sum[s]
        y.unsafe_store(all)
