"""The products of the kaon, charm and bottom decays in a step. The file holds
no process of its own, so it has no switch.

The decay tables hold the products of a parent by their energy fraction
x_k = exp(-k dlnE). So the source of a product is

    out[p][i] = sum_s sum_k dlnE T[s, p][k] w[s][i + k - k00],

with w[s] the decays of the parent species s in each bin, and k00 the table
index of the two lowest bins. Three things save most of these products:
  * An antiparticle decays as its particle, with every product conjugate:
    T[s-, p-] = T[s, p] and T[s-, p] = T[s, p-]. So the sum of out[p] and
    out[p-] takes only T[s, p] + T[s, p-] and w[s] + w[s-]. Their difference
    takes only the differences of the two. This halves the products. Where a
    source makes as many antiparticles as particles, the difference is zero.
  * Far below the energy of its parent, a massless product has a smooth
    spectrum. There, T[k] is a short series in x_k, and one running sum over
    the parents for each power serves every product (DecaySeries).
  * The code splits the sums over the other entries (split_sums.mojo), which
    takes 27/64 of their multiply-adds.

A block of rows takes plain sums where the split ones lose digits. This is at
the top of a spectrum, where a spectrum is steep or comes from single bins, and
where one product of a pair is rare.

The sums and the differences of an origin have their own parents and their own
rows (DecaySide). So they are the first tasks that threads share. Smaller tasks
must split the parents more than once."""

from std.math import floor
from am3_mojo.model.arrays import AM3Arrays
from am3_mojo.utils.buffers import (
    FPtr,
    Vec,
    WD,
    nonzero_range,
    pd,
    zeros,
)
from am3_mojo.utils.count import OPS_BLOCK, OPS_KERNEL, count_ops
from am3_mojo.utils.libm import c_exp, c_log
from am3_mojo.utils.parallel import parallel_phases
from am3_mojo.utils.split_sums import (
    PAIRS,
    PLAIN_TOL,
    PlainRows,
    SPLIT,
    SPLIT_PAD,
    SplitBand,
    SplitInputs,
    SplitRows,
    SplitRun,
    join_rows,
    loses_digits,
    split_factor,
    split_table,
    top_blocks,
)

comptime F64W = SIMD[DType.float64, WD]
comptime N_SERIES = 3
# The entries of the neutrino tables scatter by 1e-5 to 1e-4 of their value
# around a smooth spectrum. The cause is the 128 nodes of their quadrature
# (network.mojo). The scatter falls toward low fractions. The series follows
# the mean of the entries. So it changes a source much less than this.
comptime SERIES_TOL = 1.0e-5
# The sums of a pair of products cancel to rounding where only one of the two
# has a source. The sums below this part of the larger one count as zero.
comptime PAIR_TOL = 1.0e-13
# The error of a split sum is up to about 1e-7 of the largest row of its block.
# A product that is RARE times smaller than that row gets RARE times this
# error. So its block takes plain sums.
comptime RARE = 7.0
# Where a product can be rare, the plain sums keep all terms that matter in
# Float64.
comptime ALL_TERMS = 1.0e-16
# The vectors have this many zeros on each side, so that a block of rows reads
# them without tests.
comptime PAD = max(4 * WD, SPLIT_PAD)
comptime SUMS = 0
comptime DIFS = 1
comptime ALIKE = 1.25
# The rows of a band start and end in whole SIMD blocks of the parts. So the
# rows of a unit need this many values next to them.
comptime SUM_PAD = SPLIT * WD
# This many vectors send their running sums through the recurrence together,
# because each of its steps waits for the step before.
comptime RUNS = 4
comptime MAX_PARENTS = 4


struct DecaySeries(Copyable, Movable):
    """Below the lowest fraction of the table, the series keeps the products
    that the table drops."""

    var ok: Bool
    var kt: Int
    var g: Array[Float64, N_SERIES]

    def __init__(out self):
        self.ok = False
        self.kt = 0
        self.g = Array[Float64, N_SERIES](fill=0.0)

    def __init__(out self, T: Vec, dlnE: Float64):
        """The last entry of a table takes the products of one bin, not two, so
        the series leaves it out. A table without products has the series 0. The
        tables of the massive products end at their lowest fraction and have no
        series."""
        self = DecaySeries()
        var n = len(T) - 1
        if nonzero_range(pd(T), n + 1)[1] == 0:
            self.ok = True
            return
        if n < 1 or not T[n - 1] > 0.0:
            return
        var x = zeros(n)
        for k in range(n):
            x[k] = c_exp(-Float64(k) * dlnE)
        var c = T[n - 1] / x[n - 1]
        var y = zeros(n)
        for k in range(n):
            y[k] = T[k] / (c * x[k]) - 1.0
        for kt in range(nonzero_range(pd(T), n)[0], n - 2 * N_SERIES, 2):
            var zz = 0.0
            var zzz = 0.0
            var zzzz = 0.0
            var yz = 0.0
            var yzz = 0.0
            for k in range(kt, n):
                var z = x[k] / x[kt]
                zz += z * z
                zzz += z * z * z
                zzzz += z * z * z * z
                yz += y[k] * z
                yzz += y[k] * z * z
            var det = zz * zzzz - zzz * zzz
            var a = (yz * zzzz - yzz * zzz) / det
            var b = (yzz * zz - yz * zzz) / det
            var fits = True
            for k in range(kt, n):
                var z = x[k] / x[kt]
                var d = y[k] - z * (a + b * z)
                if not abs(d) <= SERIES_TOL * (1.0 + y[k]):
                    fits = False
                    break
            if fits:
                var g = c * x[kt]
                self.ok = True
                self.kt = kt
                self.g = [g, g * a, g * b]
                return


struct DecayTable(Copyable, Movable):
    var vec: Int
    var T: Vec
    var kt: Int
    var g: Array[Float64, N_SERIES]

    def __init__(
        out self, vec: Int, var T: Vec, kt: Int, g: Array[Float64, N_SERIES]
    ):
        self.vec = vec
        self.T = T^
        self.kt = kt
        self.g = g.copy()

    def entries(self) -> Int:
        var end = self.kt
        if self.kt < 0:
            end = nonzero_range(pd(self.T), len(self.T))[1]
        return (end + SPLIT - 1) // SPLIT

    def values(self, dlnE: Float64) -> Vec:
        var t = zeros(SPLIT * self.entries())
        for k in range(len(t)):
            if self.kt >= 0 and k >= self.kt:
                var x = c_exp(-Float64(k - self.kt) * dlnE)
                t[k] = x * (self.g[0] + x * (self.g[1] + x * self.g[2]))
            elif k < len(self.T):
                t[k] = self.T[k]
            t[k] *= c_exp(-Float64(k) * dlnE) * dlnE
        return t^

    def start_series(mut self, dlnE: Float64):
        if self.kt < 0:
            return
        var kt = SPLIT * self.entries()
        for m in range(N_SERIES):
            var d = Float64((m + 1) * (kt - self.kt) + kt) * dlnE
            self.g[m] *= c_exp(-d) * dlnE
        self.kt = kt


struct DecayUnit(Copyable, Movable):
    """Two units with the same tables are one unit with two products in p and
    q."""

    var p: List[Int]
    var q: List[Int]
    var rows: Int
    var k00: Int
    var tables: Array[List[DecayTable], 2]
    var plain: Array[Vec, 2]
    var n_plain: Array[Int, 2]
    var largest: Array[Float64, 2]
    var number: Int
    var at: Int
    # The parents of the series of the rows below `low` are all above bin 0. So
    # their running sums fall as powers (_add_series). A block of rows starts
    # at `low`.
    var low: Array[Int, 2]

    def __init__(out self, p: Int, q: Int, rows: Int, k00: Int):
        self.p = [p]
        self.q = [q]
        self.rows = rows
        self.k00 = k00
        self.tables = [List[DecayTable](), List[DecayTable]()]
        self.plain = [Vec(), Vec()]
        self.n_plain = [0, 0]
        self.largest = [0.0, 0.0]
        self.number = 0
        self.at = 0
        self.low = [0, 0]

    def add(mut self, s: Int, b: Int, A: Vec, B: Vec, dlnE: Float64):
        var fa = DecaySeries(A, dlnE)
        if self.p[0] == self.q[0]:
            self.tables[SUMS].append(
                DecayTable(s, A.copy(), fa.kt if fa.ok else -1, fa.g)
            )
            return
        var fb = DecaySeries(B, dlnE)
        var kt = max(fa.kt, fb.kt) if fa.ok and fb.ok else -1
        var P = zeros(len(A))
        var M = zeros(len(A))
        var gp = Array[Float64, N_SERIES](fill=0.0)
        var gm = Array[Float64, N_SERIES](fill=0.0)
        for k in range(len(A)):
            P[k] = 0.5 * (A[k] + B[k])
            M[k] = 0.5 * (A[k] - B[k])
        if kt >= 0:
            for m in range(N_SERIES):
                var a = fa.g[m] * c_exp(-Float64((m + 1) * (kt - fa.kt)) * dlnE)
                var c = fb.g[m] * c_exp(-Float64((m + 1) * (kt - fb.kt)) * dlnE)
                gp[m] = 0.5 * (a + c)
                gm[m] = 0.5 * (a - c)
        self.tables[SUMS].append(DecayTable(s, P^, kt, gp))
        if nonzero_range(pd(M), len(M))[1] > 0:
            self.tables[DIFS].append(DecayTable(b, M^, kt, gm))

    def first_row(self) -> Int:
        return -((self.k00 + SPLIT - 1) // SPLIT)

    def end_row(self) -> Int:
        return (self.rows - 1 - self.k00) // SPLIT + 1

    def bin(self, a: Int) -> Int:
        return SPLIT * a + self.k00

    def entries(self, kind: Int) -> Int:
        var n = 0
        for t in self.tables[kind]:
            n += t.entries()
        return n

    def set_plain(mut self, dlnE: Float64):
        """This call must come before start_series."""
        for kind in range(2):
            var n = 0
            for t in self.tables[kind]:
                n = max(n, SPLIT * t.entries())
            self.plain[kind] = Vec()
            self.n_plain[kind] = n
            for t in self.tables[kind]:
                self.plain[kind].extend(t.values(dlnE))
                while len(self.plain[kind]) % n != 0:
                    self.plain[kind].append(0.0)
            self.largest[kind] = 0.0
            for v in self.plain[kind]:
                self.largest[kind] = max(self.largest[kind], abs(v))

    def start_series(mut self, dlnE: Float64):
        for kind in range(2):
            var low = self.rows
            for t in range(len(self.tables[kind])):
                self.tables[kind][t].start_series(dlnE)
                if self.tables[kind][t].kt >= 0:
                    low = min(low, self.k00 - self.tables[kind][t].kt)
            var first = self.bin(self.first_row())
            self.low[kind] = first
            if low < self.rows:
                self.low[kind] += max(low - first, 0) // SPLIT * SPLIT

    def same_parents(self, other: Self, kind: Int) -> Bool:
        ref a = self.tables[kind]
        ref b = other.tables[kind]
        if len(a) != len(b):
            return False
        for t in range(len(a)):
            if a[t].vec != b[t].vec:
                return False
        return True

    def same_tables(self, other: Self) -> Bool:
        if self.rows != other.rows or self.k00 != other.k00:
            return False
        for kind in range(2):
            if not self.same_parents(other, kind):
                return False
            for t in range(len(self.tables[kind])):
                if self.tables[kind][t].T != other.tables[kind][t].T:
                    return False
        return True

    def like(self, other: Self) -> Bool:
        var a = Float64(self.entries(SUMS))
        var b = Float64(other.entries(SUMS))
        return (
            self.rows == other.rows
            and self.k00 == other.k00
            and self.same_parents(other, SUMS)
            and max(a, b) <= ALIKE * min(a, b)
        )


struct DecayBand(Copyable, Movable):
    var kind: Int
    var unit: Array[Int, 2]
    var vecs: List[Int]
    var sums: SplitBand
    var first_row: Int
    var end_row: Int

    def __init__(
        out self,
        units: List[DecayUnit],
        kind: Int,
        u0: Int,
        u1: Int,
        stride: Int,
        dlnE: Float64,
    ):
        self.kind = kind
        self.unit = [u0, u1]
        self.vecs = [t.vec for t in units[u0].tables[kind]]
        # Mojo 1.3.0 breaks a field that these loops find unset (see
        # tests/unit/test_structure.py).
        self.sums = SplitBand(List[Vec](), List[Int](), 0)
        var tables = List[Vec]()
        for u in range(1 + Int(u0 != u1)):
            for t in units[self.unit[u]].tables[kind]:
                tables.append(split_table(t.values(dlnE)))
        self.sums = SplitBand(tables, self.vecs, stride)
        self.first_row = Int.max
        self.end_row = Int.min
        for u in range(2):
            ref U = units[self.unit[u]]
            var shift = self.sums.shift[u]
            self.first_row = min(self.first_row, U.first_row() - shift)
            self.end_row = max(self.end_row, U.end_row() - shift)


@fieldwise_init
struct BandRun(Copyable, ImplicitlyCopyable, Movable):
    var band: Int
    var rows: SplitRun
    var at: Int


struct DecayGroup(Copyable, Movable):
    var units: List[DecayUnit]
    var bands: List[DecayBand]

    def __init__(
        out self, var units: List[DecayUnit], stride: Int, dlnE: Float64
    ):
        self.units = units^
        self.bands = List[DecayBand]()
        for kind in range(2):
            var both = len(self.units) == 2
            for u in self.units:
                both = both and len(u.tables[kind]) > 0
            if both:
                self.bands.append(
                    DecayBand(self.units, kind, 0, 1, stride, dlnE)
                )
                continue
            for u in range(len(self.units)):
                if len(self.units[u].tables[kind]) > 0:
                    self.bands.append(
                        DecayBand(self.units, kind, u, u, stride, dlnE)
                    )
        for u in range(len(self.units)):
            self.units[u].set_plain(dlnE)
            self.units[u].start_series(dlnE)


def decay_rates[
    mass: def(Int) thin -> Float64, lifetime: def(Int) thin -> Float64
](dat: AM3Arrays, n: Int) -> List[Vec]:
    var rates = List[Vec]()
    for s in range(n):
        var r = zeros(dat.nbins_had)
        for i in range(dat.nbins_had):
            r[i] = mass(s) / lifetime(s) / dat.egrid_had[i]
        rates.append(r^)
    return rates^


struct DecaySide(Copyable, Movable):
    """A parent that is its own conjugate can feed the sums and the differences
    of the products of an origin. So each side splits its own parents."""

    var o: Int
    var kind: Int
    var vecs: List[Int]
    var factor: Float64
    var parts: SplitInputs
    var above: Vec
    var split_end: Int
    var plain_end: Int
    var run: Vec
    var bands: List[BandRun]
    var rows: SplitRows
    var sums: Vec
    var live: List[Bool]
    var cancel: Vec

    def __init__(out self, o: Int, kind: Int, parents: Int, entries: Int):
        self.o = o
        self.kind = kind
        self.vecs = List[Int]()
        self.factor = 1.0
        self.parts = SplitInputs(parents, entries)
        self.above = zeros(entries)
        self.split_end = 0
        self.plain_end = 0
        self.run = Vec()
        self.bands = List[BandRun]()
        self.rows = SplitRows(0)
        self.sums = Vec()
        self.live = List[Bool]()
        self.cancel = Vec()


def _work(p: Pointer[DecayProducts, MutUntrackedOrigin], k: Int):
    var sides = len(p[].on)
    if k < sides:
        p[]._calculate_side(p[].on[k])
    else:
        p[]._add_products(k - sides)


struct DecayProducts(Copyable, Movable):
    var n_prod: Int
    var mate: List[Int]
    var n_origins: Int
    var nh: Int
    var groups: List[DecayGroup]
    var rate: List[Vec]
    var w: List[Vec]
    var lo: List[Int]
    var hi: List[Int]
    var run_first: Int
    var run_stride: Int
    var run_zeros: Int
    var below: List[Int]
    var rho: Array[Float64, N_SERIES]
    var powers: Vec
    var n_powers: Int
    var per_energy: Vec
    var most_k00: Int
    var sides: List[DecaySide]
    var on: List[Int]
    var sums: List[Int]
    var res: List[FPtr]

    def __init__(out self, n_prod: Int, var mate: List[Int], n_origins: Int):
        """One call sums the products of up to n_origins origins of the
        parents, each with its own densities."""
        self.n_prod = n_prod
        self.mate = mate^
        self.n_origins = n_origins
        self.nh = 0
        self.groups = List[DecayGroup]()
        var ns = len(self.mate)
        self.rate = List[Vec](length=ns, fill=Vec())
        self.w = List[Vec](length=n_origins * ns, fill=Vec())
        self.lo = List[Int](length=n_origins * ns, fill=0)
        self.hi = List[Int](length=n_origins * ns, fill=0)
        self.run_first = 0
        self.run_stride = 0
        self.run_zeros = 0
        self.below = List[Int](length=ns, fill=-1)
        self.rho = Array[Float64, N_SERIES](fill=0.0)
        self.powers = Vec()
        self.n_powers = 0
        self.per_energy = Vec()
        self.most_k00 = 0
        self.sides = List[DecaySide]()
        self.on = List[Int]()
        self.sums = List[Int]()
        self.res = List[FPtr]()

    def free(mut self):
        self.groups = List[DecayGroup]()
        self.sides = List[DecaySide]()
        self.nh = 0

    def build[
        rows: def(AM3Arrays, Int) thin -> Int,
        energy: def(AM3Arrays, Int, Int) thin -> Float64,
        conjugate: def(Int) thin -> Int,
    ](mut self, dat: AM3Arrays, T: List[Vec], var rate: List[Vec]):
        """The tables of an antiparticle must be those of its particle with the
        products conjugate, because the code does not read them."""
        self.free()
        self.nh = dat.nbins_had
        self.rate = rate^
        for s in range(len(self.rate)):
            for i in range(self.nh):
                self.rate[s][i] *= c_exp(Float64(i) * dat.dlnE)
        var ns = len(self.mate)
        var entries = self.nh // SPLIT + 1
        var stride = SplitInputs(1, entries).stride
        for k in range(self.n_origins * ns):
            self.w[k] = zeros(self.nh + 2 * PAD)
        var units = List[DecayUnit]()
        for p in range(self.n_prod):
            var q = conjugate(p)
            if q < p:
                continue
            var k00 = Int(
                floor(
                    -c_log(energy(dat, p, 0) / dat.egrid_had[0]) / dat.dlnE
                    + 0.5
                )
            )
            var u = DecayUnit(p, q, rows(dat, p), k00)
            for s in range(ns):
                if self.mate[s] < s:
                    continue
                ref A = T[s * self.n_prod + p]
                ref B = T[s * self.n_prod + q]
                if (
                    nonzero_range(pd(A), len(A))[1] == 0
                    and nonzero_range(pd(B), len(B))[1] == 0
                ):
                    continue
                u.add(s, self.mate[s], A, B, dat.dlnE)
            var n = len(units)
            if n > 0 and units[n - 1].same_tables(u):
                units[n - 1].p.append(p)
                units[n - 1].q.append(q)
            else:
                units.append(u^)
        var at = 0
        while at < len(units):
            var members: List[DecayUnit] = [units[at].copy()]
            if at + 1 < len(units) and units[at].like(units[at + 1]):
                members.append(units[at + 1].copy())
            at += len(members)
            self.groups.append(DecayGroup(members^, stride, dat.dlnE))
        self._set_runs(dat.dlnE)
        self.most_k00 = 0
        var most_rows = 0
        for u in units:
            self.most_k00 = max(self.most_k00, u.k00)
            most_rows = max(most_rows, u.rows)
        self.per_energy = Vec()
        for j in range(-self.most_k00, most_rows):
            self.per_energy.append(c_exp(-Float64(j) * dat.dlnE))
        var number = 0
        var end = 0
        for g in range(len(self.groups)):
            for u in range(len(self.groups[g].units)):
                ref U = self.groups[g].units[u]
                U.number = number
                U.at = end + SUM_PAD
                number += 1
                end += U.rows + 2 * SUM_PAD
        for o in range(self.n_origins):
            for kind in range(2):
                var side = DecaySide(o, kind, ns, entries)
                var most = 0
                for g in self.groups:
                    var n = 0
                    for b in g.bands:
                        if b.kind != kind:
                            continue
                        n += b.end_row - b.first_row + 4 * WD
                        for v in b.vecs:
                            if v not in side.vecs:
                                side.vecs.append(v)
                    most = max(most, n)
                side.run = zeros(ns * N_SERIES * self.run_stride)
                side.rows = SplitRows(2 * most)
                side.sums = zeros(end)
                side.live = List[Bool](length=number, fill=False)
                side.cancel = zeros(end // SPLIT + 1)
                self.sides.append(side^)

    def _set_runs(mut self, dlnE: Float64):
        for v in range(len(self.mate)):
            self.below[v] = -1
        self.run_first = 0
        self.n_powers = 0
        var spread = 0
        for g in self.groups:
            for u in g.units:
                for kind in range(2):
                    var lo = Int.max
                    var hi = 0
                    for t in u.tables[kind]:
                        if t.kt < 0:
                            continue
                        lo = min(lo, t.kt)
                        hi = max(hi, t.kt)
                        var n = max(u.k00 - t.kt - u.low[kind], 0)
                        self.below[t.vec] = max(self.below[t.vec], n)
                        self.run_first = max(self.run_first, n + n % 2)
                        self.n_powers = max(
                            self.n_powers, u.low[kind] + SPLIT, n
                        )
                    spread = max(spread, hi - lo)
        # The series of a product reads the running sums of all its parents up
        # to the row that the last one reaches.
        self.run_zeros = spread + 2 * WD
        self.run_stride = self.run_first + self.nh + self.run_zeros
        var n = self.n_powers
        self.powers = zeros(N_SERIES * (n + 1))
        for m in range(N_SERIES):
            self.rho[m] = c_exp(-Float64(m + 2) * dlnE)
            for k in range(n + 1):
                self.powers[m * (n + 1) + k] = c_exp(
                    -Float64((m + 2) * (n - k)) * dlnE
                )

    def set_parents(mut self, o: Int, n: List[FPtr]):
        var ns = len(self.mate)
        if len(n) == 0:
            for s in range(ns):
                self.lo[o * ns + s] = 0
                self.hi[o * ns + s] = 0
            return
        for s in range(ns):
            var b = self.mate[s]
            if b < s:
                continue
            var r = pd(self.rate[s])
            var a = n[s]
            var x = pd(self.w[o * ns + s]).unsafe_offset(PAD)
            if b == s:
                for i in range(self.nh):
                    x[unsafe_offset=i] = a[unsafe_offset=i] * r[unsafe_offset=i]
            else:
                var c = n[b]
                var y = pd(self.w[o * ns + b]).unsafe_offset(PAD)
                for i in range(self.nh):
                    var u = a[unsafe_offset=i] * r[unsafe_offset=i]
                    var v = c[unsafe_offset=i] * r[unsafe_offset=i]
                    x[unsafe_offset=i] = u + v
                    y[unsafe_offset=i] = u - v
        for s in range(ns):
            var k = o * ns + s
            self.lo[k], self.hi[k] = nonzero_range(
                pd(self.w[k]).unsafe_offset(PAD), self.nh
            )

    def calculate(mut self, res: List[FPtr], nthreads: Int = 1):
        self.on.clear()
        self.sums.clear()
        for k in range(len(self.sides)):
            for v in self.sides[k].vecs:
                if self._live(self.sides[k], v):
                    self.on.append(k)
                    # The differences are zero where the sums are.
                    if self.sides[k].kind == SUMS:
                        self.sums.append(k)
                    break
        self.res = res.copy()
        var sides = len(self.on)
        parallel_phases[_work](
            self, [sides, sides + len(self.sums) * len(self.groups)], nthreads
        )

    def _add_products(mut self, task: Int):
        """No other task writes the arrays of the products of a group and an
        origin."""
        var k = self.sums[task // len(self.groups)]
        ref S = self._side(k)
        ref D = self._side(k + DIFS - SUMS)
        var to = S.o * self.n_prod
        var pairs = k + DIFS - SUMS in self.on
        for U in self.groups[task % len(self.groups)].units:
            if not S.live[U.number]:
                continue
            var pair = pairs and D.live[U.number]
            if pair:
                self._renew_rare_rows(S, D, U)
            for j in range(len(U.p)):
                _add_pair(
                    pd(S.sums).unsafe_offset(U.at),
                    pd(D.sums).unsafe_offset(U.at),
                    pair,
                    pd(self.per_energy).unsafe_offset(self.most_k00 - U.k00),
                    U.rows,
                    self.res[to + U.p[j]],
                    self.res[to + U.q[j]],
                )

    def _live(self, side: DecaySide, v: Int) -> Bool:
        var k = side.o * len(self.mate) + v
        return self.hi[k] > self.lo[k]

    def _side(mut self, k: Int) -> ref[MutUntrackedOrigin] DecaySide:
        """Every side has its own lists, so the tasks share no array that one of
        them writes."""
        return Pointer(to=self.sides[k]).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()[]

    def _calculate_side(mut self, k: Int):
        ref side = self._side(k)
        self._split_parents(side)
        self._running_sums(side)
        for g in self.groups:
            self._find_rows(side, g)
            self._add_bands(side, g)
            for u in range(len(g.units)):
                self._join_unit(side, g, u)

    def _split_parents(self, mut side: DecaySide):
        """A band with a parent that is zero reads the parts of this parent
        too."""
        var first = side.o * len(self.mate)
        var all = 0.0
        for a in range(len(side.above) - 1, -1, -1):
            for v in side.vecs:
                all += abs(
                    pd(self.w[first + v])
                    .unsafe_offset(PAD + SPLIT * a)
                    .unsafe_load[width=SPLIT]()
                ).reduce_add()
            side.above[a] = all
        side.factor = split_factor(all)
        side.split_end, side.plain_end = top_blocks(side.above)
        for v in side.vecs:
            if not self._live(side, v):
                side.parts.clear(v)
                continue
            var x = pd(self.w[first + v]).unsafe_offset(PAD)
            # The entry -1 holds the first bins too.
            side.parts.split(v, x, side.factor, -1, self.nh // SPLIT + 1)

    def _find_rows(self, mut side: DecaySide, group: DecayGroup):
        side.bands.clear()
        var at = 0
        for k in range(len(group.bands)):
            ref b = group.bands[k]
            if b.kind != side.kind:
                continue
            var lo = Int.max
            var hi = 0
            for v in b.vecs:
                if self._live(side, v):
                    lo = min(lo, self.lo[side.o * len(self.mate) + v])
                    hi = max(hi, self.hi[side.o * len(self.mate) + v])
            if hi == 0:
                continue
            var rows = b.sums.run(
                lo, hi, b.first_row, min(b.end_row, side.split_end)
            )
            if rows.blocks > 0:
                side.bands.append(BandRun(k, rows, at))
                at += 2 * rows.stride()

    def _add_bands(self, side: DecaySide, group: DecayGroup):
        """All bands of a part follow each other, so that the parents of this
        part stay in the cache."""
        for p in range(PAIRS + 1):
            for run in side.bands:
                group.bands[run.band].sums.sum_part(
                    p, run.rows, side.parts, side.rows, run.at
                )

    def _running_sums(self, side: DecaySide):
        comptime V = SIMD[DType.float64, 4]
        var ns = len(self.mate)
        var vecs = List[Int](capacity=ns)
        for v in side.vecs:
            if self._live(side, v) and self.below[v] >= 0:
                vecs.append(v)
        var rho = V(self.rho[0], self.rho[1], self.rho[2], 0.0)
        var stride = self.run_stride
        for first in range(0, len(vecs), RUNS):
            var x = Array[FPtr, RUNS](uninitialized=True)
            var y = Array[FPtr, RUNS](uninitialized=True)
            var sum = Array[V, RUNS](fill=V(0.0))
            var top = 0
            var below = 0
            comptime for c in range(RUNS):
                var v = vecs[min(first + c, len(vecs) - 1)]
                x[c] = pd(self.w[side.o * ns + v]).unsafe_offset(PAD)
                y[c] = pd(side.run).unsafe_offset(
                    N_SERIES * v * stride + self.run_first
                )
                top = max(top, self.hi[side.o * ns + v])
                below = max(below, self.below[v])
            top += top % 2
            count_ops(OPS_BLOCK, RUNS * N_SERIES * (top + below))
            for a in range(top, min(top, self.nh - 1) + self.run_zeros, 2):
                comptime for c in range(RUNS):
                    comptime for m in range(N_SERIES):
                        y[c].unsafe_offset(m * stride + a).unsafe_store(
                            SIMD[DType.float64, 2](0.0)
                        )
            for a in range(top - 2, -below - 2, -2):
                comptime for c in range(RUNS):
                    if a >= 0:
                        sum[c] = sum[c].fma(rho, V(x[c][unsafe_offset=a + 1]))
                    else:
                        sum[c] = sum[c] * rho
                    var after = sum[c]
                    if a >= 0:
                        sum[c] = after.fma(rho, V(x[c][unsafe_offset=a]))
                    else:
                        sum[c] = after * rho
                    comptime for m in range(N_SERIES):
                        y[c].unsafe_offset(m * stride + a).unsafe_store(
                            SIMD[DType.float64, 2](sum[c][m], after[m])
                        )

    def _join_unit(self, mut side: DecaySide, group: DecayGroup, u: Int):
        ref U = group.units[u]
        side.live[U.number] = False
        for t in U.tables[side.kind]:
            if self._live(side, t.vec):
                side.live[U.number] = True
        if not side.live[U.number]:
            return
        var y = pd(side.sums).unsafe_offset(U.at)
        for i in range(-SUM_PAD, U.rows + SUM_PAD):
            y[unsafe_offset=i] = 0.0
        var first_row = U.first_row()
        var end_row = U.end_row()
        var cancel = pd(side.cancel).unsafe_offset((U.at + U.k00) // SPLIT)
        for a in range(first_row, end_row):
            cancel[unsafe_offset=a] = 0.0
        for run in side.bands:
            ref b = group.bands[run.band]
            for k in range(2):
                if b.unit[k] != u:
                    continue
                var a = run.rows.first_row + b.sums.shift[k]
                var skip = max(first_row - a, 0) // WD * WD
                var end = min(end_row, side.split_end)
                join_rows(
                    side.rows,
                    run.at,
                    run.rows,
                    k,
                    skip,
                    min(run.rows.stride(), end - a) - skip,
                    1.0 / side.factor,
                    y.unsafe_offset(SPLIT * (a + skip) + U.k00),
                    cancel.unsafe_offset(a + skip),
                )
        self._complete_rows(side, U, first_row, end_row, PLAIN_TOL, False)

    def _renew_rare_rows(
        self, mut S: DecaySide, mut D: DecaySide, U: DecayUnit
    ):
        """The rare product of a pair is s - |d|, with s the sum and d the
        difference of the pair. The error of a split row is a part of the
        largest row of its block and of the terms that cancel there. The error
        of a plain row is PLAIN_TOL of this row. At the top, the rows of a pair
        hold all their terms."""
        var s = pd(S.sums).unsafe_offset(U.at)
        var d = pd(D.sums).unsafe_offset(U.at)
        var top = max(S.split_end, D.split_end)
        for a in range(U.first_row(), min(U.end_row(), top)):
            var i = U.bin(a)
            var x = s.unsafe_offset(i).unsafe_load[width=SPLIT]()
            var q = x - abs(d.unsafe_offset(i).unsafe_load[width=SPLIT]())
            var k = (U.at + i) // SPLIT
            var cancel = S.cancel[k] + D.cancel[k]
            var rare: Bool
            if cancel == 0.0:
                # These are plain sums, so a row does not count for the others.
                rare = (RARE * q).lt(x).reduce_or()
            else:
                var least = q.reduce_min()
                rare = RARE * least < x.reduce_max() or least < cancel
            # The rare product has no source if s and |d| are equal.
            if not rare or q.eq(0.0).reduce_and():
                continue
            self._complete_rows(S, U, a, a + 1, ALL_TERMS, True)
            self._complete_rows(D, U, a, a + 1, ALL_TERMS, True)

    def _complete_rows(
        self,
        mut side: DecaySide,
        U: DecayUnit,
        first: Int,
        end: Int,
        tol: Float64,
        every: Bool,
    ):
        comptime for parents in range(1, MAX_PARENTS + 1):
            if len(U.tables[side.kind]) == parents:
                self._plain_rows[parents](side, U, first, end, tol, every)
        self._add_series(side, U, first, end)

    @inline(.never)
    def _plain_rows[
        parents: Int
    ](
        self,
        mut side: DecaySide,
        U: DecayUnit,
        first: Int,
        end: Int,
        tol: Float64,
        every: Bool,
    ):
        """The joined rows can reach beyond split_end, so the function sets all
        rows from there on. One product of a pair is often rare at the top."""
        var n = U.n_plain[side.kind]
        var x = Array[FPtr, parents](uninitialized=True)
        var t = Array[FPtr, parents](uninitialized=True)
        var lo = Int.max
        var hi = 0
        comptime for j in range(parents):
            var vec = U.tables[side.kind][j].vec
            var v = side.o * len(self.mate) + vec
            x[j] = pd(self.w[v]).unsafe_offset(PAD)
            t[j] = pd(U.plain[side.kind]).unsafe_offset(j * n)
            if self._live(side, vec):
                lo = min(lo, self.lo[v])
                hi = max(hi, self.hi[v])
        var above = pd(side.above)
        var last = len(side.above) - 1
        var largest = U.largest[side.kind]
        var top_tol = ALL_TERMS if len(U.tables[DIFS]) > 0 else PLAIN_TOL
        for a in range(first, end):
            var at = U.at + U.bin(a)
            var z = pd(side.sums).unsafe_offset(at)
            if a >= side.plain_end:
                z.unsafe_store(F64W(0.0))
                continue
            if a < side.split_end and not every:
                # What counts for a difference is the rare product of the pair
                # (_renew_rare_rows).
                if side.kind == DIFS or not loses_digits(
                    z, side.cancel[at // SPLIT]
                ):
                    continue
            side.cancel[at // SPLIT] = 0.0
            var least = tol if a < side.split_end else top_tol
            var k0 = max(lo - SPLIT * (a + 1) + 1, 0) // SPLIT
            var k1 = (min(hi - SPLIT * a, n) + SPLIT - 1) // SPLIT
            var rows = PlainRows()
            for k in range(k0, k1):
                comptime for j in range(parents):
                    rows.add(
                        t[j].unsafe_offset(SPLIT * k),
                        x[j].unsafe_offset(SPLIT * (a + k)),
                    )
                var rest = above[unsafe_offset=min(max(a + k + 1, 0), last)]
                if rows.complete(largest * rest, least):
                    break
            rows.store(z)

    def _add_series(self, side: DecaySide, U: DecayUnit, a0: Int, a1: Int):
        var y = pd(side.sums).unsafe_offset(U.at)
        var low = U.low[side.kind]
        var end = low
        var n = 0
        var run = Array[FPtr, MAX_PARENTS](fill=y)
        var g = Array[Float64, MAX_PARENTS * N_SERIES](fill=0.0)
        var at0 = Array[Float64, N_SERIES](fill=0.0)
        for t in U.tables[side.kind]:
            if t.kt < 0 or not self._live(side, t.vec):
                continue
            var first = t.kt - U.k00
            var sums = pd(side.run).unsafe_offset(
                N_SERIES * t.vec * self.run_stride + self.run_first
            )
            for m in range(N_SERIES):
                g[n * N_SERIES + m] = t.g[m]
                if U.bin(a0) < low:
                    at0[m] += (
                        t.g[m]
                        * sums[unsafe_offset=m * self.run_stride]
                        * self.powers[
                            m * (self.n_powers + 1)
                            + self.n_powers
                            + first
                            + low
                        ]
                    )
            run[n] = sums.unsafe_offset(first)
            var hi = self.hi[side.o * len(self.mate) + t.vec]
            end = max(end, min(hi - first, U.rows))
            n += 1
        if n == 0:
            return
        var start = max(low, U.bin(a0))
        end = min(end, U.bin(a1))
        var by_powers = range(U.bin(a0), min(low, U.bin(a1)), WD)
        count_ops(
            OPS_KERNEL,
            N_SERIES * (WD * len(by_powers) + n * max(end - start, 0)),
        )
        var powers = pd(self.powers).unsafe_offset(self.n_powers - low)
        for i in by_powers:
            var v = y.unsafe_offset(i).unsafe_load[width=WD]()
            comptime for m in range(N_SERIES):
                v = (
                    powers.unsafe_offset(m * (self.n_powers + 1) + i)
                    .unsafe_load[width=WD]()
                    .fma(F64W(at0[m]), v)
                )
            y.unsafe_offset(i).unsafe_store(v)
        comptime for terms in range(1, MAX_PARENTS + 1):
            if n != terms:
                continue
            for i in range(start, end, WD):
                var v = y.unsafe_offset(i).unsafe_load[width=WD]()
                comptime for t in range(terms):
                    comptime for m in range(N_SERIES):
                        v = (
                            run[t]
                            .unsafe_offset(m * self.run_stride + i)
                            .unsafe_load[width=WD]()
                            .fma(F64W(g[t * N_SERIES + m]), v)
                        )
                y.unsafe_offset(i).unsafe_store(v)


def _add_pair(s: FPtr, d: FPtr, pair: Bool, f: FPtr, n: Int, p: FPtr, q: FPtr):
    """The split sums can have small errors of either sign where a spectrum
    ends."""
    var zero = F64W(0.0)
    var two = p != q
    for i in range(0, n, WD):
        var a = max(s.unsafe_offset(i).unsafe_load[width=WD](), zero)
        var b = a
        if pair:
            var c = d.unsafe_offset(i).unsafe_load[width=WD]()
            var least = PAIR_TOL * a
            b = (a - c).gt(least).select(a - c, zero)
            a = (a + c).gt(least).select(a + c, zero)
        if i + WD <= n:
            var g = f.unsafe_offset(i).unsafe_load[width=WD]()
            var x = p.unsafe_offset(i)
            x.unsafe_store(a.fma(g, x.unsafe_load[width=WD]()))
            if two:
                var y = q.unsafe_offset(i)
                y.unsafe_store(b.fma(g, y.unsafe_load[width=WD]()))
        else:
            for l in range(n - i):
                p[unsafe_offset=i + l] += f[unsafe_offset=i + l] * a[l]
                if two:
                    q[unsafe_offset=i + l] += f[unsafe_offset=i + l] * b[l]
