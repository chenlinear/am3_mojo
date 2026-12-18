"""The module takes sums of products of tables and inputs with fewer
multiply-adds:

    y[n] = sum_d h[d] x[n - d].

Such a sum is a product of two polynomials. Karatsuba's scheme takes its even
and its odd rows from three sums of half the length:

    y[2n]     = sum_d e[d] x0[n - d] + sum_d g[d] (x0 + x1)[n - 1 - d],
    y[2n + 1] = sum_d f[d] x1[n - d] + sum_d g[d] (x0 + x1)[n - d],

with x0 and x1 the even and the odd entries of x, and the tables
e[d] = h[2d] - h[2d - 1], f[d] = h[2d] - h[2d + 1] and g[d] = h[2d + 1]. Three
levels of this leave SPLIT_PARTS parts with 27/64 of the multiply-adds.

split_sums.mojo has the same scheme for one table and one input. Here, the
registers hold several parts (LaneSums) or several tables (TableSums) side by
side. Most of the values are Float32, of which a register holds twice as many.
The differences e and f are small against h, so the sums of most parts are small
against y and need fewer digits.

In a row of y, the differences cancel terms of the rows next to it
(largest_cancelled), and the rounding of these terms stays. It is up to about
1e-7 of the largest of these rows. So where y is steep, a caller must compare a
row with them. If the row is too small, the caller takes it from a plain sum,
which has no differences."""

from am3_mojo.utils.buffers import (
    F32Ptr,
    FPtr,
    Vec,
    VecF,
    VecI,
    pd,
    pf,
    pi_,
    zeros,
    zerosf,
    zerosi,
)
from am3_mojo.utils.count import OPS_BLOCK, OPS_KERNEL, count_ops
from am3_mojo.utils.split_sums import SPLIT, SPLIT_PARTS

comptime TPtr[T: DType] = Pointer[Scalar[T], MutUntrackedOrigin]
comptime Eight = SIMD[DType.float64, SPLIT]
comptime Four32 = SIMD[DType.float32, 4]
comptime LANES = 8
comptime Lanes = SIMD[DType.float32, LANES]
comptime EVEN = 0
comptime ODD = 1
comptime BOTH = 2
# The tables and the inputs have TILE rows of zeros around them, which a tile
# of LaneSums reads at their ends.
comptime TILE = 8
# A tile takes STEPS rows of the other side at once, so a value that it loads
# goes into up to STEPS sums.
comptime STEPS = 4
# The part that is g on all levels is as large as y, so it takes Float64 values.
comptime SETS = 2
comptime WIDE = 3
comptime REST = SETS * WIDE
# With BLOCKS blocks of terms, the parts of the inputs of a block and its tables
# fit into the fastest cache of a core.
comptime BLOCKS = 8
# AHEAD steps of a plain sum run side by side, because each multiply-add waits
# for the one before.
comptime AHEAD = 8


def padded(n: Int) -> Int:
    """The splits need SPLIT - 1 zeros behind the n entries of a table, and a
    whole number of rows."""
    return (n + 2 * SPLIT - 2) // SPLIT * SPLIT


def split_table(h: Vec) -> List[Vec]:
    var parts: List[Vec] = [h.copy()]
    while len(parts) < SPLIT_PARTS:
        var next = List[Vec]()
        for p in range(3):
            for t in parts:
                var r = zeros(len(t) // 2)
                for k in range(len(r)):
                    if p == EVEN:
                        r[k] = t[2 * k] - (t[2 * k - 1] if k > 0 else 0.0)
                    elif p == ODD:
                        r[k] = t[2 * k] - t[2 * k + 1]
                    else:
                        r[k] = t[2 * k + 1]
                next.append(r^)
        parts = next^
    return parts^


def _part(p0: Int, p1: Int, p2: Int) -> Int:
    return p0 + 3 * p1 + 9 * p2


def _part_of(g: Int, lane: Int) -> Int:
    """The lanes have the order of LaneInput.put."""
    var lo = lane % 2
    var hi = lane // 2 % 2
    if g == 0:
        return _part(lo, hi, lane // 4)
    if g == 1:
        return _part(BOTH, lo, hi) if lane < 4 else _part(lo, BOTH, hi)
    if lane < 4:
        return _part(lo, hi, BOTH)
    return _part(BOTH, lo, BOTH) if lane < 6 else _part(lo, BOTH, BOTH)


@inline(.always)
def largest_cancelled[T: DType](y: TPtr[T]) -> SIMD[T, SPLIT]:
    """The rows whose terms cancel in the row y[r] are y[lo[r]] to y[hi[r]],
    with lo = -7, -5, -5, -1, -3, -1, -1, 7 and hi = 6, 6, 6, 6, 8, 10, 12, 14.
    On each level, an even row takes terms of the row before it, and an odd row
    those of the row after it. The sum with x0 + x1 counts for the next level by
    the row before an even row, so the lower levels of an even row reach to both
    sides."""
    var below = y.unsafe_offset(-7).unsafe_load[width=4]()
    var at_3 = y.unsafe_offset(-3).unsafe_load[width=2]()
    var near = y.unsafe_offset(-1).unsafe_load[width=SPLIT]()
    var b5 = max(below[2], below[3])
    var b3 = max(at_3[0], at_3[1])
    var mid = near.reduce_max()
    var above = y.unsafe_offset(7).unsafe_load[width=SPLIT]()
    var a8 = max(above[0], above[1])
    var a10 = max(a8, max(above[2], above[3]))
    var a12 = max(a10, max(above[4], above[5]))
    var low = max(b5, b3)
    return SIMD[T, SPLIT](
        max(mid, max(low, max(below[0], below[1]))),
        max(mid, low),
        max(mid, low),
        mid,
        max(mid, max(b3, a8)),
        max(mid, a10),
        max(mid, a12),
        max(a12, max(above[6], above[7])),
    )


@inline(.always)
def plain_block(h: F32Ptr, d0: Int, d1: Int, x: F32Ptr) -> Lanes:
    """The function takes AHEAD entries of h at once, so it reads up to
    AHEAD - 1 entries of h after the entry d1 - 1."""
    var a = Array[Lanes, AHEAD](fill=0.0)
    for d in range(d0, d1, AHEAD):
        comptime for q in range(0, AHEAD, 4):
            var four = h.unsafe_offset(d + q).unsafe_load[width=4]()
            comptime for k in range(4):
                var one = four.shuffle[k, k, k, k]()
                a[q + k] = (
                    x.unsafe_offset(-d - q - k)
                    .unsafe_load[width=LANES]()
                    .fma(one.join(one), a[q + k])
                )
    # A pair of Float32 values counts as one operation.
    count_ops(OPS_KERNEL, max(d1 - d0, 0) * LANES // 2)
    comptime for k in range(1, AHEAD):
        a[0] += a[k]
    return a[0]


struct PlainSums(Movable):
    var n: Int
    var h: VecF

    def __init__(out self):
        self.n = 0
        self.h = VecF()

    def __init__(out self, h: Vec):
        self.n = len(h)
        self.h = zerosf(self.n + AHEAD)
        for d in range(self.n):
            self.h[d] = Float32(h[d])

    def apply(self, x: F32Ptr, n: Int, f: Float64, y: FPtr):
        """The n entries of x must lie between LANES + AHEAD zeros on each
        side, because plain_block reads them."""
        for i in range(0, n, LANES):
            var a = (
                f
                * plain_block(
                    pf(self.h), 0, min(self.n, i + LANES), x.unsafe_offset(i)
                ).cast[DType.float64]()
            )
            for k in range(min(LANES, n - i)):
                y[unsafe_offset=i + k] = a[k]


struct LaneInput(Copyable, Movable):
    var x: F32Ptr
    var first: F32Ptr
    var second: F32Ptr
    var rest: F32Ptr
    var all: FPtr

    def __init__(
        out self,
        x: F32Ptr,
        first: F32Ptr,
        second: F32Ptr,
        rest: F32Ptr,
        all: FPtr,
    ):
        self.x = x
        self.first = first
        self.second = second
        self.rest = rest
        self.all = all

    @inline(.always)
    def put(self, row: Int, x: Lanes):
        var lo = x.slice[4]()
        var hi = x.slice[4, offset=4]()
        var b0 = lo.shuffle[0, 2, 4, 6](hi) + lo.shuffle[1, 3, 5, 7](hi)
        var b1 = lo.shuffle[0, 1, 4, 5](hi) + lo.shuffle[2, 3, 6, 7](hi)
        var b2 = lo + hi
        var two = b2.shuffle[0, 2, 0, 1]() + b2.shuffle[1, 3, 2, 3]()
        var rest = b0.shuffle[0, 2, 4, 6](b0) + b0.shuffle[1, 3, 5, 7](b0)
        self.x.unsafe_offset(row * LANES).unsafe_store(x)
        self.first.unsafe_offset(row * LANES).unsafe_store(b0.join(b1))
        self.second.unsafe_offset(row * LANES).unsafe_store(b2.join(two))
        self.rest.unsafe_offset(row * 2 * SETS).unsafe_store(rest.slice[2]())
        self.all[unsafe_offset=row * SETS] = Float64(rest[0] + rest[1])


struct LaneInputs(Movable):
    """Only the sums of a block of terms read the parts of its inputs. The next
    block takes the memory over, so that it stays in the cache."""

    var at: Int
    var rows: Int
    var narrow: VecF
    var wide: Vec

    def __init__(out self, at: Int, rows: Int):
        self.at = at
        self.rows = rows
        self.narrow = VecF(
            unsafe_uninit_length=rows * (2 * SETS * LANES + 2 * SETS)
        )
        self.wide = Vec(unsafe_uninit_length=rows * SETS)

    @inline(.always)
    def sums_of(self, s: Int, k: Int) -> F32Ptr:
        return pf(self.narrow).unsafe_offset(
            ((2 * s + k) * self.rows - self.at) * LANES
        )

    @inline(.always)
    def rest(self) -> F32Ptr:
        return pf(self.narrow).unsafe_offset(
            2 * SETS * self.rows * LANES - self.at * 2 * SETS
        )

    @inline(.always)
    def all(self) -> FPtr:
        return pd(self.wide).unsafe_offset(-self.at * SETS)


struct LaneSums(Movable):
    """All parts of a sum have the same shape, so they are the lanes. The terms
    go in BLOCKS blocks, which can run in parallel. A block has sums of its own,
    which `join` adds up, so that y does not depend on the threads."""

    var h_rows: VecI
    var h_at: VecI
    var x_at: VecI
    var first: VecI
    var x_rows: VecI
    var block: VecI
    var y_rows: Int
    var raw: List[VecF]
    var h: List[VecF]
    var h4: VecF
    var h2: Vec
    var x: List[VecF]
    var y: List[VecF]
    var y4: VecF
    var y2: Vec

    def __init__(out self):
        self.h_rows = VecI()
        self.h_at = VecI()
        self.x_at = VecI()
        self.first = VecI()
        self.x_rows = VecI()
        self.block = zerosi(BLOCKS + 1)
        self.y_rows = 0
        self.raw = List[VecF]()
        self.x = List[VecF]()
        for _ in range(SETS):
            self.raw.append(VecF())
            self.x.append(VecF())
        self.h = List[VecF]()
        self.y = List[VecF]()
        for _ in range(REST):
            self.h.append(VecF())
            self.y.append(VecF())
        self.h4 = VecF()
        self.h2 = Vec()
        self.y4 = VecF()
        self.y2 = Vec()

    def terms(self) -> Int:
        return len(self.h_rows)

    def build(
        mut self, h: List[List[Vec]], var first: VecI, room: VecI, rows: Int
    ):
        var nt = len(h)
        self.h_rows = zerosi(nt)
        self.h_at = zerosi(nt)
        self.x_at = zerosi(nt)
        self.x_rows = zerosi(nt)
        self.first = first^
        var end = TILE
        var x_end = TILE
        var work = zeros(nt + 1)
        for t in range(nt):
            self.h_rows[t] = len(h[t][0]) // SPLIT
            self.h_at[t] = end
            self.x_at[t] = x_end
            end += self.h_rows[t] + TILE
            x_end += room[t] + TILE
            # The sums take the rows of the shorter side one by one, and a row
            # of the input costs about as much as 4 products.
            work[t + 1] = work[t] + Float64(
                room[t] * (min(self.h_rows[t], room[t]) + 4)
            )
        for t in range(nt):
            self.block[Int(work[t] / work[nt] * BLOCKS) + 1] = t + 1
        for k in range(BLOCKS):
            self.block[k + 1] = max(self.block[k + 1], self.block[k])
        self.y_rows = rows + TILE
        for s in range(SETS):
            self.x[s] = zerosf(x_end * LANES)
        for g in range(REST):
            self.h[g] = zerosf(end * LANES)
            self.y[g] = zerosf(BLOCKS * self.y_rows * LANES)
        self.h4 = zerosf(end * 2 * SETS)
        self.h2 = zeros(end * SETS)
        self.y4 = zerosf(BLOCKS * self.y_rows * 2 * SETS)
        self.y2 = zeros(BLOCKS * self.y_rows * SETS)
        for s in range(SETS):
            self.raw[s] = zerosf(end * SPLIT)
            for t in range(nt):
                self._set_table(t, s, h[t][s])

    def _set_table(mut self, t: Int, s: Int, h: Vec):
        var at = self.h_at[t]
        for d in range(len(h)):
            self.raw[s][at * SPLIT + d] = Float32(h[d])
        var parts = split_table(h)
        for d in range(self.h_rows[t]):
            var e = at + d
            for g in range(WIDE):
                for lane in range(LANES):
                    self.h[s * WIDE + g][e * LANES + lane] = Float32(
                        parts[_part_of(g, lane)][d]
                    )
            for b in range(2):
                self.h4[e * 2 * SETS + 2 * s + b] = Float32(
                    parts[_part(BOTH, BOTH, b)][d]
                )
            self.h2[e * SETS + s] = parts[_part(BOTH, BOTH, BOTH)][d]

    def inputs(mut self, k: Int) -> LaneInputs:
        """The caller must set x_rows of the terms of the block k first."""
        var at = self.x_at[self.block[k]]
        var first = at - TILE
        for t in range(self.block[k], self.block[k + 1]):
            self.x_at[t] = at
            at += self.x_rows[t] + TILE
        var x = LaneInputs(first, at - first)
        var zero = first
        for t in range(self.block[k], self.block[k + 1] + 1):
            for s in range(SETS):
                clear_rows(pf(self.x[s]), zero)
                clear_rows(x.sums_of(s, 0), zero)
                clear_rows(x.sums_of(s, 1), zero)
            var rest = x.rest()
            var all = x.all()
            for e in range(zero * 2 * SETS, (zero + TILE) * 2 * SETS):
                rest[unsafe_offset=e] = 0.0
            for e in range(zero * SETS, (zero + TILE) * SETS):
                all[unsafe_offset=e] = 0.0
            if t < self.block[k + 1]:
                zero = self.x_at[t] + self.x_rows[t]
        return x^

    @inline(.always)
    def input(self, x: LaneInputs, t: Int, s: Int) -> LaneInput:
        var at = self.x_at[t]
        return LaneInput(
            pf(self.x[s]).unsafe_offset(at * LANES),
            x.sums_of(s, 0).unsafe_offset(at * LANES),
            x.sums_of(s, 1).unsafe_offset(at * LANES),
            x.rest().unsafe_offset(at * 2 * SETS + 2 * s),
            x.all().unsafe_offset(at * SETS + s),
        )

    def sums(self, x: LaneInputs, k: Int, rows: Int, sets: Int):
        var at = k * self.y_rows
        for s in range(sets):
            for g in range(WIDE):
                self._rows[False](
                    pf(self.h[s * WIDE + g]),
                    pf(self.x[s]) if g == 0 else x.sums_of(s, g - 1),
                    pf(self.y[s * WIDE + g]).unsafe_offset(at * LANES),
                    x,
                    k,
                    rows,
                )
        self._rows[True](
            pf(self.h4),
            x.rest(),
            pf(self.y4).unsafe_offset(at * 2 * SETS),
            x,
            k,
            rows,
        )

    @inline(.always)
    def _rows[
        rest: Bool
    ](
        self,
        h: F32Ptr,
        x: F32Ptr,
        y: F32Ptr,
        wide: LaneInputs,
        block: Int,
        rows: Int,
    ):
        comptime W = 2 * SETS if rest else LANES
        var h2 = pd(self.h2)
        var x2 = wide.all()
        var y2 = pd(self.y2).unsafe_offset(block * self.y_rows * SETS)
        var h_rows = pi_(self.h_rows)
        var h_at = pi_(self.h_at)
        var x_at = pi_(self.x_at)
        var x_rows = pi_(self.x_rows)
        var first = pi_(self.first)
        for n in range(0, rows, TILE):
            var a = Array[SIMD[DType.float32, W], TILE](fill=0.0)
            var b = Array[SIMD[DType.float64, SETS], TILE](fill=0.0)
            for t in range(self.block[block], self.block[block + 1]):
                var m = h_rows[unsafe_offset=t]
                var f = first[unsafe_offset=t]
                var hi = f + x_rows[unsafe_offset=t]
                var by_h = m <= hi - f
                var k: Int
                var end: Int
                if by_h:
                    k = max(0, n - hi + 1)
                    end = min(m, n + TILE - f)
                else:
                    k = max(f, n - m + 1)
                    end = min(hi, n + TILE)
                if end <= k:
                    continue
                count_ops(
                    OPS_BLOCK,
                    (end - k) * TILE * (2 * SETS if rest else LANES // 2),
                )
                var at_h = h_at[unsafe_offset=t]
                var at_x = x_at[unsafe_offset=t] - f
                var p_at = at_h if by_h else at_x
                var q_at = at_x if by_h else at_h
                var p = h if by_h else x
                var q = x if by_h else h
                var p2 = h2 if by_h else x2
                var q2 = x2 if by_h else h2
                comptime for step in range(STEPS):
                    comptime N = STEPS - step
                    while k + N <= end:
                        _tile[DType.float32, W, N](
                            p.unsafe_offset((p_at + k) * W),
                            q.unsafe_offset((q_at + n - k - N + 1) * W),
                            a,
                        )
                        comptime if rest:
                            _tile[DType.float64, SETS, N](
                                p2.unsafe_offset((p_at + k) * SETS),
                                q2.unsafe_offset((q_at + n - k - N + 1) * SETS),
                                b,
                            )
                        k += N
            comptime for i in range(TILE):
                y.unsafe_offset((n + i) * W).unsafe_store(a[i])
                comptime if rest:
                    y2.unsafe_offset((n + i) * SETS).unsafe_store(b[i])

    def join(self, s: Int, n0: Int, n1: Int, y: FPtr):
        """The call needs the rows n0 - 1 to n1 - 1 of the sums of all
        blocks."""
        count_ops(OPS_BLOCK, (40 + 27 * BLOCKS // 2) * (n1 - n0))
        var carry = Eight(0.0)
        for n in range(max(n0 - 1, 0), n1):
            var u = self._eight(s * WIDE, n)
            var v = self._eight(s * WIDE + 1, n)
            var w = self._eight(s * WIDE + 2, n)
            var h = SIMD[DType.float32, 2](0.0)
            var all = 0.0
            for k in range(BLOCKS):
                var at = k * self.y_rows + n
                h += (
                    pf(self.y4)
                    .unsafe_offset(at * 2 * SETS + 2 * s)
                    .unsafe_load[width=2]()
                )
                all += pd(self.y2)[unsafe_offset=at * SETS + s]
            var h0 = Float64(h[0])
            var g = all
            all += Float64(h[1])
            var z = Eight(0.0)
            # A part with BOTH on the level b goes into the rows 2^b and
            # 2^(b + 1) behind those of its other levels.
            if n >= n0:
                y.unsafe_offset(SPLIT * (n - n0)).unsafe_store(
                    carry
                    + u
                    + v.shuffle[8, 0, 0, 1, 1, 2, 2, 3](z)
                    + v.shuffle[8, 8, 4, 5, 4, 5, 6, 7](z)
                    + w.shuffle[8, 8, 8, 8, 0, 1, 2, 3](z)
                    + w.shuffle[8, 8, 8, 8, 8, 4, 4, 5](z)
                    + w.shuffle[8, 8, 8, 8, 8, 8, 6, 7](z)
                    + Eight(0.0, 0.0, 0.0, h0, h0, h0, h0, all)
                )
            carry = (
                v.shuffle[3, 8, 8, 8, 8, 8, 8, 8](z)
                + v.shuffle[6, 7, 8, 8, 8, 8, 8, 8](z)
                + w.shuffle[0, 1, 2, 3, 8, 8, 8, 8](z)
                + w.shuffle[5, 4, 4, 5, 5, 8, 8, 8](z)
                + w.shuffle[6, 7, 6, 7, 6, 7, 8, 8](z)
                + Eight(all, all, all, g, g, g, g, 0.0)
            )

    @inline(.always)
    def _eight(self, g: Int, n: Int) -> Eight:
        var y = pf(self.y[g]).unsafe_offset(n * LANES)
        var a = y.unsafe_load[width=LANES]()
        for k in range(1, BLOCKS):
            a += y.unsafe_offset(k * self.y_rows * LANES).unsafe_load[
                width=LANES
            ]()
        return a.cast[DType.float64]()

    def plain(self, n: Int, s: Int) -> Eight:
        var y = Lanes(0.0)
        for t in range(len(self.h_rows)):
            var i = SPLIT * (n - self.first[t])
            y += plain_block(
                pf(self.raw[s]).unsafe_offset(self.h_at[t] * SPLIT),
                max(0, i - SPLIT * self.x_rows[t] + 1),
                min(SPLIT * self.h_rows[t], i + SPLIT),
                pf(self.x[s]).unsafe_offset(self.x_at[t] * LANES + i),
            )
        return y.cast[DType.float64]()


@inline(.always)
def clear_rows(p: F32Ptr, at: Int):
    p.unsafe_offset(at * LANES).unsafe_store(
        SIMD[DType.float32, TILE * LANES](0.0)
    )


@inline(.always)
def _tile[
    T: DType, W: Int, ROWS: Int
](p: TPtr[T], q: TPtr[T], mut a: Array[SIMD[T, W], TILE]):
    var w = Array[SIMD[T, W], ROWS](uninitialized=True)
    comptime for k in range(ROWS):
        w[k] = p.unsafe_offset(k * W).unsafe_load[width=W]()
    comptime for j in range(TILE + ROWS - 1):
        var v = q.unsafe_offset(j * W).unsafe_load[width=W]()
        comptime for k in range(ROWS):
            comptime i = j - (ROWS - 1) + k
            comptime if i >= 0 and i < TILE:
                a[i] = w[k].fma(v, a[i])


@inline(.always)
def table_rows[
    R: Int, N: Int
](h: F32Ptr, m: Int, x: F32Ptr, hi: Int, n: Int, y: F32Ptr):
    """The function reads up to N - 1 entries of x outside the entries 0 to
    hi - 1."""
    var a = Array[Four32, R * N](fill=0.0)
    var d0 = max(0, n - hi + 1)
    var d1 = min(m, n + N)
    count_ops(OPS_BLOCK, max(d1 - d0, 0) * N * R * 2)
    for d in range(d0, d1):
        var v = x.unsafe_offset(n - d).unsafe_load[width=N]()
        var w = Array[Four32, R](uninitialized=True)
        comptime for r in range(R):
            w[r] = h.unsafe_offset((d * R + r) * 4).unsafe_load[width=4]()
        comptime for i in range(N):
            comptime for r in range(R):
                a[i * R + r] = w[r].fma(Four32(v[i]), a[i * R + r])
    comptime for e in range(R * N):
        y.unsafe_offset(e * 4).unsafe_store(a[e])


struct TableSums[R: Int](Movable):
    comptime L = 4 * Self.R
    # The sums take N rows of the parts at once, which fill the registers for
    # R = 6. The array z of these rows has one row more for each part, in front
    # of them, because `join` also takes the row before.
    comptime N = 4
    comptime Z = SPLIT_PARTS * (Self.N + 1) * Self.L

    var m: Int
    var rows: Int
    var raw: VecF
    var h: VecF
    var x: VecF

    def __init__(out self):
        self.m = 0
        self.rows = 0
        self.raw = VecF()
        self.h = VecF()
        self.x = VecF()

    def build(mut self, h: List[Vec], rows: Int):
        var n = len(h[0])
        self.m = n // SPLIT
        self.rows = rows
        self.raw = zerosf(n * Self.L)
        self.h = zerosf(SPLIT_PARTS * self.m * Self.L)
        for l in range(Self.L):
            for d in range(n):
                self.raw[d * Self.L + l] = Float32(h[l][d])
            var parts = split_table(h[l])
            for p in range(SPLIT_PARTS):
                for d in range(self.m):
                    self.h[(p * self.m + d) * Self.L + l] = Float32(parts[p][d])
        self.x = zerosf(SPLIT_PARTS * self._stride())

    def _stride(self) -> Int:
        """The rows of a part lie between zeros that the sums read."""
        return self.rows + 2 * SPLIT

    def put(self, x: F32Ptr):
        var stride = self._stride()
        count_ops(OPS_BLOCK, (SPLIT_PARTS - SPLIT) * self.rows // 2)
        for a in range(self.rows):
            var v = Array[Float32, SPLIT_PARTS](uninitialized=True)
            comptime for p in range(SPLIT):
                comptime to = _part(p % 2, p // 2 % 2, p // 4)
                v[to] = x[unsafe_offset=SPLIT * a + p]
            comptime for q in range(4):
                comptime at = _part(0, q % 2, q // 2)
                v[at + BOTH] = v[at + EVEN] + v[at + ODD]
            comptime for q in range(6):
                comptime at = _part(q % 3, 0, q // 3)
                v[at + 3 * BOTH] = v[at + 3 * EVEN] + v[at + 3 * ODD]
            comptime for q in range(9):
                v[q + 9 * BOTH] = v[q + 9 * EVEN] + v[q + 9 * ODD]
            var to = pf(self.x).unsafe_offset(SPLIT + a)
            comptime for p in range(SPLIT_PARTS):
                to[unsafe_offset=p * stride] = v[p]

    @inline(.always)
    def _part_rows[N: Int](self, p: Int, n: Int, y: F32Ptr):
        table_rows[Self.R, N](
            pf(self.h).unsafe_offset(p * self.m * Self.L),
            self.m,
            pf(self.x).unsafe_offset(p * self._stride() + SPLIT),
            self.rows,
            n,
            y,
        )

    def start(self, n: Int, z: F32Ptr):
        comptime at = Self.N * Self.L
        for p in range(SPLIT_PARTS):
            self._part_rows[1](
                p, n - 1, z.unsafe_offset(p * (Self.N + 1) * Self.L + at)
            )

    def sums(self, n: Int, z: F32Ptr):
        """The call before took the N rows before the row n. The first call
        needs `start` with the row n before it."""
        for p in range(SPLIT_PARTS):
            var y = z.unsafe_offset(p * (Self.N + 1) * Self.L)
            comptime for r in range(Self.R):
                y.unsafe_offset(4 * r).unsafe_store(
                    y.unsafe_offset(Self.N * Self.L + 4 * r).unsafe_load[
                        width=4
                    ]()
                )
            self._part_rows[Self.N](p, n, y.unsafe_offset(Self.L))

    def join(self, z: F32Ptr, i: Int, y: F32Ptr):
        count_ops(OPS_BLOCK, 50 * Self.R * 2)
        comptime part = (Self.N + 1) * Self.L
        comptime before = -Self.L
        var y0 = z.unsafe_offset((i + 1) * Self.L)
        comptime for r in range(Self.R):
            var y2 = Array[Four32, 9 * 3](uninitialized=True)
            comptime for c in range(9):
                var at = y0.unsafe_offset(4 * r + c * part)
                var even = at.unsafe_load[width=4]()
                var odd = at.unsafe_offset(9 * part)
                var both = at.unsafe_offset(18 * part)
                var b1 = both.unsafe_offset(before).unsafe_load[width=4]()
                y2[3 * c] = (
                    odd.unsafe_offset(before).unsafe_load[width=4]() + b1
                )
                y2[3 * c + 1] = even + b1
                y2[3 * c + 2] = (
                    odd.unsafe_load[width=4]() + both.unsafe_load[width=4]()
                )
            var y1 = Array[Four32, 3 * 5](uninitialized=True)
            comptime for c in range(3):
                comptime o = 3 * (c + 3 * ODD)
                comptime b = 3 * (c + 3 * BOTH)
                y1[5 * c] = y2[o] + y2[b]
                comptime for e in range(2):
                    y1[5 * c + 2 * e + 1] = y2[3 * c + e + 1] + y2[b + e]
                    y1[5 * c + 2 * e + 2] = y2[o + e + 1] + y2[b + e + 1]
            comptime for e in range(4):
                y.unsafe_offset((2 * e * Self.R + r) * 4).unsafe_store(
                    y1[e + 1] + y1[5 * BOTH + e]
                )
                y.unsafe_offset(((2 * e + 1) * Self.R + r) * 4).unsafe_store(
                    y1[5 * ODD + e + 1] + y1[5 * BOTH + e + 1]
                )

    def plain(self, x: F32Ptr, n: Int, y: F32Ptr):
        """The entries of x that `put` took must lie between N zeros on each
        side."""
        comptime for i in range(0, SPLIT, Self.N):
            table_rows[Self.R, Self.N](
                pf(self.raw),
                SPLIT * self.m,
                x,
                SPLIT * self.rows,
                SPLIT * n + i,
                y.unsafe_offset(i * Self.L),
            )
