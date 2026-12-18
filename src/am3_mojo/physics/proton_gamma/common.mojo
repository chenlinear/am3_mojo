"""All products of photo-hadronic interactions share this machinery, as in AM3's
PhotoPion.cc. A channel or step has a response function f(y) of
y = E_N eps / m_p (Hümmer et al. 2010).

On the grids, f depends only on the sum of the bins of the nucleon and of the
photon. So each response is a convolution with the target photons
(PGResponses). A product takes a fixed fraction chi of the energy of its
nucleon. So its source is a sum over the channels of response times nucleons,
moved down by ln(chi) (PGSources).

These sums are in Float32. They have at most about 40 terms, nearly all of one
sign, so the sources agree with those of Float64 sums to about 3e-7."""

from std.math import fma
from std.memory import bitcast
from am3_mojo.model.arrays import AM3Arrays
from am3_mojo.model.particles import (
    P_neutrons,
    P_photons_on_had_grid,
    P_protons,
)
from am3_mojo.utils.buffers import (
    F32Ptr,
    FPtr,
    Vec,
    VecF,
    VecI,
    WD,
    fill_zero,
    nonzero_top,
    pd,
    pf,
    pi_,
    zeros,
    zerosf,
)
from am3_mojo.utils.constants import C_LIGHT, MASS_P, MICROBARN
from am3_mojo.utils.count import OPS_KERNEL, OPS_PAIR, count_ops
from am3_mojo.utils.diagonals import Band, BandInput
from am3_mojo.utils.float32 import largest, power_of_2
from am3_mojo.utils.libm import c_log
from am3_mojo.utils.specfun import number_split

# A response is A / y^2 above the photon energies of its channel: the cross
# section of the channel ends there, so the integral over it is constant
# (Hümmer et al. 2010, Eqs. 22 and 27). A resonance is such a tail above its
# threshold. On the grids, y^2 is a factor of the nucleon bin times a factor of
# the photon bin. So the tail of every channel takes one sum of the target
# photons, from the top down (_tail_sums), in place of a product with them.
# A tail shorter than this stays in the band.
comptime PG_TAIL_MIN = 4
# H y^2 of a tail is constant to the rounding of its factors.
comptime PG_TAIL_TOL = 4.0e-15
# Two channels share a response whose values are in one ratio to this relative
# error, the rounding of the first values above a threshold.
comptime PG_SAME_TOL = 1.0e-12

# These rows of a sum go through the registers together. They are the values of
# eight registers, and the two sums of each row fill the pipelines of a core.
comptime BLOCK = 32
comptime ROWS = 16

# These are the exponents of the largest values in Float32, of the responses and
# of a source. With the photons of a BandInput, a rate stays below 2^120.
comptime _H_TOP = 10
comptime _Q_TOP = 100
comptime _EXPONENT = UInt32(0x7F800000)
comptime _ONE = UInt32(0x3F800000)

comptime PG_PIONS = 1
comptime PG_KAONS = 2
comptime PG_ETA = 4
comptime PG_CHARM = 8

comptime OF_PROTONS = 0
comptime OF_NEUTRONS = 1
comptime OF_BOTH = 2


@inline(.always)
def _step_response(
    sigma: Float64, emin: Float64, emax: Float64, y: Float64
) -> Float64:
    """This is the response function of Hümmer et al. (2010, Eq. 27) for a cross
    section that is constant between the photon energies emin and emax."""
    var e2 = 4.0 * y * y
    if e2 < emin * emin:
        return 0.0
    var top = min(e2, emax * emax)
    return sigma * (top - emin * emin) / e2


trait StepResponse:
    def f(self, y: Float64) -> Float64:
        ...


# ------------------------------------------------------------------------------
# sums of columns
# ------------------------------------------------------------------------------
struct PGSum(Copyable, Movable):
    """Row 0 has its own weights w0. A product below the energy of row 0 is off
    the grid with both of its shares, so row 0 takes no upper share."""

    var col: VecI
    var shift: VecI
    var w: Vec
    var w0: Vec
    var at: VecI
    var v: VecF

    def __init__(out self):
        self.col = VecI()
        self.shift = VecI()
        self.w = Vec()
        self.w0 = Vec()
        self.at = VecI()
        self.v = VecF()

    def add(mut self, col: Int, w: Float64):
        self.add(col, 0, w, w)

    def add(mut self, col: Int, shift: Int, w: Float64, w0: Float64):
        if w == 0.0:
            return
        for k in range(len(self.w)):
            if self.col[k] == col and self.shift[k] == shift:
                self.w[k] += w
                self.w0[k] += w0
                return
        self.col.append(col)
        self.shift.append(shift)
        self.w.append(w)
        self.w0.append(w0)

    def add(mut self, o: PGSum, f: Float64):
        """The sum o must have no shifts."""
        for k in range(len(o.w)):
            self.add(o.col[k], f * o.w[k])

    def same_as(self, o: PGSum) -> Bool:
        return (
            self.col == o.col
            and self.shift == o.shift
            and self.w == o.w
            and self.w0 == o.w0
        )

    def place(mut self, stride: Int):
        self.at = VecI()
        self.v = VecF()
        for k in range(len(self.w)):
            self.at.append(self.col[k] * stride + self.shift[k])
            self.v.append(Float32(self.w[k]))

    @inline(.never)
    def add_to(
        self, p: F32Ptr, row0: Int, rows: Int, alpha: Float64, res: FPtr
    ):
        """The table p must go on for BLOCK values past the last one of the
        sum."""
        comptime Row = SIMD[DType.float32, BLOCK]
        var n = len(self.w)
        if n == 0 or rows <= row0:
            return
        count_ops(OPS_KERNEL, n * (rows - row0) // 2)
        var at = pi_(self.at)
        var w = pf(self.v)
        var first = res[unsafe_offset=0]
        var l = row0
        while l < rows:
            var a = Row(0.0)
            var b = Row(0.0)
            var x = p.unsafe_offset(l)
            var k = 0
            while k + 2 <= n:
                a = Row(w[unsafe_offset=k]).fma(
                    x.unsafe_offset(at[unsafe_offset=k]).unsafe_load[
                        width=BLOCK
                    ](),
                    a,
                )
                b = Row(w[unsafe_offset=k + 1]).fma(
                    x.unsafe_offset(at[unsafe_offset=k + 1]).unsafe_load[
                        width=BLOCK
                    ](),
                    b,
                )
                k += 2
            if k < n:
                a = Row(w[unsafe_offset=k]).fma(
                    x.unsafe_offset(at[unsafe_offset=k]).unsafe_load[
                        width=BLOCK
                    ](),
                    a,
                )
            var s = alpha * (a + b).cast[DType.float64]()
            var q = res.unsafe_offset(l)
            if l + BLOCK <= rows:
                q.unsafe_store(q.unsafe_load[width=BLOCK]() + s)
            else:
                for i in range(rows - l):
                    q[unsafe_offset=i] += s[i]
            l += BLOCK
        if row0 == 0:
            var s = 0.0
            for k in range(n):
                s = fma(self.w0[k], Float64(p[unsafe_offset=self.at[k]]), s)
            res[unsafe_offset=0] = fma(alpha, s, first)


# ------------------------------------------------------------------------------
# responses
# ------------------------------------------------------------------------------
@inline(.always)
def _nucleon_factor(dat: AM3Arrays, i: Int) -> Float64:
    var r = MASS_P / dat.egrid_had[i]
    return r * r


@inline(.always)
def _photon_factor(dat: AM3Arrays, j: Int) -> Float64:
    var e = dat.egrid_had_photons[j]
    return 1.0 / (e * e)


def _tail_sums(v: FPtr, b: FPtr, nv: Int, mut tr: Vec):
    if len(tr) != nv + 1:
        tr = zeros(nv + 1)
    var p = pd(tr)
    var s = 0.0
    p[unsafe_offset=0] = 0.0
    count_ops(OPS_PAIR, nv)
    for k in range(1, nv + 1):
        s = fma(v[unsafe_offset=nv - k], b[unsafe_offset=nv - k], s)
        p[unsafe_offset=k] = s


@inline(.always)
def _add_tail(
    res: F32Ptr, g: FPtr, tr: FPtr, amp: Float64, s: Int, nv: Int, rows: Int
):
    """The sums of the photons of a tail span too many decades for Float32."""
    var i0 = min(rows, max(0, 1 - s))
    var i1 = min(rows, max(i0, nv - s))
    count_ops(OPS_PAIR, rows - i0)

    @inline(.always)
    def add[W: Int](i: Int, t: SIMD[DType.float64, W]) {imm}:
        var r = res.unsafe_offset(i)
        var v = g.unsafe_offset(i).unsafe_load[width=W]() * t
        r.unsafe_store(r.unsafe_load[width=W]() + v.cast[DType.float32]())

    var i = i0
    while i + WD <= i1:
        add[WD](i, amp * tr.unsafe_offset(i + s).unsafe_load[width=WD]())
        i += WD
    while i < i1:
        add[1](i, amp * tr[unsafe_offset=i + s])
        i += 1
    var full = amp * tr[unsafe_offset=nv]
    while i + WD <= rows:
        add[WD](i, SIMD[DType.float64, WD](full))
        i += WD
    while i < rows:
        add[1](i, full)
        i += 1


struct PGResponses(Copyable, Movable):
    """Many channels have the same response function up to a factor, for example
    the resonances whose thresholds fall into the same bin. They share a
    row."""

    var nh: Int
    var nc: Int
    var n: Int
    var stride: Int
    var H: Vec
    var bands: List[Band]
    var lo: VecI
    var hi: VecI
    var amp: Vec
    var users: VecI
    var g: Vec
    var b: Vec
    var tail: Vec
    var top: Float64
    var longest: Int
    var f: Float64
    var rates: VecF
    var most: VecF

    def __init__(out self):
        self.nh = 0
        self.nc = 0
        self.n = 0
        self.stride = 0
        self.H = Vec()
        self.bands = List[Band]()
        self.lo = VecI()
        self.hi = VecI()
        self.amp = Vec()
        self.users = VecI()
        self.g = Vec()
        self.b = Vec()
        self.tail = Vec()
        self.top = 0.0
        self.longest = 0
        self.f = 1.0
        self.rates = VecF()
        self.most = VecF()

    def __init__(out self, dat: AM3Arrays, nc: Int):
        self = PGResponses()
        self.nh = dat.nbins_had
        self.nc = nc
        self.stride = (self.nh + BLOCK - 1) // BLOCK * BLOCK
        for i in range(self.nh):
            self.g.append(_nucleon_factor(dat, i))
        for j in range(nc):
            self.b.append(_photon_factor(dat, j))
        # Where no channel reaches a threshold on the grid, add() keeps no row.
        # The sources still read the rates and their largest values.
        self.rates = zerosf(BLOCK)
        self.most = zerosf(self.stride)

    def table[T: StepResponse](self, dat: AM3Arrays, ch: T) -> Vec:
        var h = zeros(self.nh + self.nc - 1)
        var co = C_LIGHT * dat.dlnE * MICROBARN
        for m in range(len(h)):
            var i = min(m, self.nh - 1)
            var y = (dat.egrid_had[i] / MASS_P) * dat.egrid_had_photons[m - i]
            h[m] = co * ch.f(y)
        return h^

    def _tail_start(self, h: Vec, lo: Int, hi: Int) -> Tuple[Int, Float64]:
        var n = len(h)

        def scaled(m: Int) {imm} -> Float64:
            var i = min(m, self.nh - 1)
            return h[m] / (self.g[i] * self.b[m - i])

        if hi < n or hi <= lo:
            return (hi, 0.0)
        var amp = scaled(n - 1)
        var m = n - 1
        while m > lo and abs(scaled(m - 1) - amp) <= PG_TAIL_TOL * abs(amp):
            m -= 1
        if n - m < PG_TAIL_MIN:
            return (hi, 0.0)
        return (m, amp)

    def _ratio(self, r: Int, h: Vec, lo: Int, hi: Int, amp: Float64) -> Float64:
        if self.lo[r] != lo or self.hi[r] != hi:
            return 0.0
        var p = pd(self.H).unsafe_offset(r * len(h))
        if (self.amp[r] == 0.0) != (amp == 0.0):
            return 0.0
        var f = amp / self.amp[r] if amp != 0.0 else (
            h[hi - 1] / p[unsafe_offset=hi - 1]
        )
        for m in range(lo, hi):
            if abs(h[m] - f * p[unsafe_offset=m]) > PG_SAME_TOL * abs(h[m]):
                return 0.0
        return f

    def add(mut self, h: Vec, user: Int) -> PGSum:
        var res = PGSum()
        # Without target photons, no channel interacts.
        if self.nc == 0:
            return res^
        var lo = 0
        while lo < len(h) and h[lo] == 0.0:
            lo += 1
        if lo == len(h):
            return res^
        var hi = len(h)
        while h[hi - 1] == 0.0:
            hi -= 1
        self.top = max(self.top, largest(pd(h), len(h)))
        var amp: Float64
        hi, amp = self._tail_start(h, lo, hi)
        for r in range(self.n):
            var f = self._ratio(r, h, lo, hi, amp)
            if f != 0.0:
                self.users[r] |= user
                res.add(r, f)
                return res^
        self.H.extend(h.copy())
        self.bands.append(Band(h, lo, hi))
        self.longest = max(self.longest, hi - lo)
        self.lo.append(lo)
        self.hi.append(hi)
        self.amp.append(amp)
        self.users.append(user)
        res.add(self.n, 1.0)
        self.n += 1
        self.rates = zerosf(self.n * self.stride + BLOCK)
        self.most = zerosf(self.stride)
        return res^

    def convolve(mut self, dat: AM3Arrays, users: Int):
        """The rows that none of the users needs keep their old rates. A sum
        must not take these rows."""
        var v = pd(dat.n[P_photons_on_had_grid])
        var z = BandInput(v, self.nc, True, self.longest)
        var nv = z.x1 - z.x0
        fill_zero(self.most)
        if nv == 0:
            fill_zero(self.rates)
            return
        self.f = power_of_2(self.top, _H_TOP) * z.factor()
        _tail_sums(
            v.unsafe_offset(z.x0),
            pd(self.b).unsafe_offset(z.x0),
            nv,
            self.tail,
        )
        for r in range(self.n):
            if self.users[r] & users == 0:
                continue
            var hi = self.hi[r]
            var res = pf(self.rates).unsafe_offset(r * self.stride)
            z.product(self.bands[r], 0, self.nh, self.f, res)
            if self.amp[r] != 0.0:
                _add_tail(
                    res,
                    pd(self.g),
                    pd(self.tail),
                    self.f * self.amp[r],
                    z.x1 - hi,
                    nv,
                    self.nh,
                )
            var most = pf(self.most)
            for i in range(0, self.stride, ROWS):
                var m = most.unsafe_offset(i)
                m.unsafe_store(
                    max(
                        m.unsafe_load[width=ROWS](),
                        res.unsafe_offset(i).unsafe_load[width=ROWS](),
                    )
                )

    def first_row(self, sum: PGSum) -> Int:
        var i = self.nh
        for r in sum.col:
            i = min(i, max(0, self.lo[r] - (self.nc - 1)))
        return i

    def rate(self, sum: PGSum, mut res: Vec):
        """The caller must place the sum on the rows (PGSum.place)."""
        fill_zero(res)
        sum.add_to(
            pf(self.rates), self.first_row(sum), self.nh, 1.0 / self.f, pd(res)
        )


# ------------------------------------------------------------------------------
# sources
# ------------------------------------------------------------------------------
struct PGColumn(Copyable, Movable):
    var responses: PGSum
    var of: Int
    var i0: Int
    var first: Int

    def __init__(out self, responses: PGSum, of: Int, i0: Int):
        self.responses = responses.copy()
        self.of = of
        self.i0 = i0
        self.first = 0


struct PGLump(Copyable, Movable):
    var col: Int
    var i1: Int
    var l: Int
    var lo: Float64
    var hi: Float64

    def __init__(out self, col: Int, i1: Int, l: Int, lo: Float64, hi: Float64):
        self.col = col
        self.i1 = i1
        self.l = l
        self.lo = lo
        self.hi = hi


struct PGSources(Copyable, Movable):
    """A source is a sum over columns, one for the nucleons of each response.
    The protons and the neutrons make some products alike. These products take
    one column, that of both nucleons, in place of two."""

    var nq: Int
    var nh: Int
    var dlnE: Float64
    var sums: List[PGSum]
    var lumps: List[List[PGLump]]
    var common: VecI
    var columns: List[PGColumn]
    var placed: Bool
    var stride: Int
    var row0: VecI
    var weight: Float64
    # The rates rise by many decades over the nucleon bins. So the rates of each
    # bin get the factor `even`, which moves the largest one to about 1, and the
    # nucleons get its inverse.
    var dens: VecF
    var even: VecF
    var values: VecF
    var parts: Vec
    var top: Int

    def __init__(out self):
        self.nq = 0
        self.nh = 0
        self.dlnE = 0.0
        self.sums = List[PGSum]()
        self.lumps = List[List[PGLump]]()
        self.common = VecI()
        self.columns = List[PGColumn]()
        self.placed = False
        self.stride = 0
        self.row0 = VecI()
        self.weight = 0.0
        self.dens = VecF()
        self.even = VecF()
        self.values = VecF()
        self.parts = Vec()
        self.top = 0

    def __init__(out self, nq: Int, dat: AM3Arrays):
        self = PGSources()
        self.nq = nq
        self.nh = dat.nbins_had
        self.dlnE = dat.dlnE
        for _ in range(nq):
            self.sums.append(PGSum())
            self.lumps.append(List[PGLump]())
            self.common.append(-1)

    def _column(mut self, responses: PGSum, of: Int, i0: Int) -> Int:
        for c in range(len(self.columns)):
            ref k = self.columns[c]
            if k.of == of and k.i0 == i0 and k.responses.same_as(responses):
                return c
        self.columns.append(PGColumn(responses, of, i0))
        return len(self.columns) - 1

    def _add(
        mut self,
        q: Int,
        responses: PGSum,
        of: Int,
        chi: Float64,
        m: Float64,
        i0: Int,
        x0: Float64,
    ):
        if m == 0.0 or len(responses.w) == 0:
            return
        # The factor of a single response goes into the weight, so that the
        # channels of a response share its column.
        var f = m
        var r = responses.copy()
        if len(responses.w) == 1:
            f *= responses.w[0]
            r = PGSum()
            r.add(responses.col[0], 1.0)
        var i: Int
        var hi: Float64
        i, hi = number_split(c_log(chi) / self.dlnE, self.dlnE)
        debug_assert(i < 0 or (i == 0 and hi == 0.0), "PGSources: chi above 1")
        var c = self._column(r, of, i0)
        self.sums[q].add(c, -i, (1.0 - hi) * f, (1.0 - hi) * f)
        self.sums[q].add(c, -i - 1, hi * f, 0.0)
        self.placed = False
        if i0 == 0:
            return
        i, hi = number_split(x0, self.dlnE)
        if i >= 0 and i + 1 < self.nh:
            c = self._column(r, of, 0)
            self.lumps[q].append(PGLump(c, i0, i, (1.0 - hi) * f, hi * f))

    def add(
        mut self,
        q: Int,
        responses: PGSum,
        chi: Float64,
        m_p: Float64,
        m_n: Float64,
        i0: Int = 0,
        x0: Float64 = 0.0,
    ):
        var both = min(m_p, m_n)
        self._add(q, responses, OF_BOTH, chi, both, i0, x0)
        self._add(q, responses, OF_PROTONS, chi, m_p - both, i0, x0)
        self._add(q, responses, OF_NEUTRONS, chi, m_n - both, i0, x0)

    def add_pair(
        mut self,
        qa: Int,
        qb: Int,
        responses: PGSum,
        chi: Float64,
        a_p: Float64,
        a_n: Float64,
        b_p: Float64,
        b_n: Float64,
        i0: Int = 0,
        x0: Float64 = 0.0,
    ):
        """What both nucleons make alike of the products qa and qb, for example
        of pi+ and pi-, goes into one sum for the two."""
        var c = min(min(a_p, a_n), min(b_p, b_n))
        if c > 0.0 and self.common[qa] < 0:
            self.common[qa] = len(self.sums)
            self.common[qb] = len(self.sums)
            self.sums.append(PGSum())
            self.lumps.append(List[PGLump]())
        if c > 0.0:
            self.add(self.common[qa], responses, chi, c, c, i0, x0)
        self.add(qa, responses, chi, a_p - c, a_n - c, i0, x0)
        self.add(qb, responses, chi, b_p - c, b_n - c, i0, x0)

    def _place(mut self, resp: PGResponses):
        var reach = 0
        for q in range(len(self.sums)):
            for s in self.sums[q].shift:
                reach = max(reach, s)
        # A sum reads its columns up to the largest shift past its last block.
        self.stride = resp.stride + (reach + BLOCK - 1) // BLOCK * BLOCK
        self.row0 = VecI()
        for c in range(len(self.columns)):
            ref k = self.columns[c]
            k.responses.place(resp.stride)
            k.first = max(k.i0, resp.first_row(k.responses)) // ROWS * ROWS
        self.weight = 0.0
        for q in range(len(self.sums)):
            ref s = self.sums[q]
            s.place(self.stride)
            var row0 = self.nh
            var weight = 0.0
            for k in range(len(s.w)):
                ref c = self.columns[s.col[k]]
                row0 = min(row0, max(0, c.first - s.shift[k]))
                var r = 0.0
                for w in c.responses.w:
                    r += abs(w)
                weight += max(abs(s.w[k]), abs(s.w0[k])) * r
            self.row0.append(row0)
            self.weight = max(self.weight, weight)
        self.dens = zerosf(3 * resp.stride)
        self.even = zerosf(resp.stride)
        self.values = zerosf(len(self.columns) * self.stride + BLOCK)
        self.parts = zeros((len(self.sums) - self.nq) * self.nh)
        self.top = 0
        self.placed = True

    def _nucleons(mut self, dat: AM3Arrays, resp: PGResponses) -> Float64:
        var pro = pd(dat.n[P_protons])
        var ntr = pd(dat.n[P_neutrons])
        var most = pf(resp.most)
        var column = 0.0
        for i in range(self.nh):
            var n = pro[unsafe_offset=i] + ntr[unsafe_offset=i]
            column = max(column, n * Float64(most[unsafe_offset=i]))
        var f = power_of_2(column * max(self.weight, 1.0), _Q_TOP)
        var d = pf(self.dens)
        for block in range(0, self.nh, ROWS):
            var bits = bitcast[DType.uint32, ROWS](
                most.unsafe_offset(block).unsafe_load[width=ROWS]()
            )
            bits &= _EXPONENT
            var size = bitcast[DType.float32, ROWS](bits)
            pf(self.even).unsafe_offset(block).unsafe_store(
                bitcast[DType.float32, ROWS](2 * _ONE - bits)
            )
            for i in range(block, min(block + ROWS, self.nh)):
                var g = f * Float64(size[i - block])
                var a = g * pro[unsafe_offset=i]
                var b = g * ntr[unsafe_offset=i]
                d[unsafe_offset=OF_PROTONS * resp.stride + i] = Float32(a)
                d[unsafe_offset=OF_NEUTRONS * resp.stride + i] = Float32(b)
                d[unsafe_offset=OF_BOTH * resp.stride + i] = Float32(a + b)
        return f

    def _fill_columns(mut self, resp: PGResponses, top: Int):
        comptime Row = SIMD[DType.float32, ROWS]
        var rates = pf(resp.rates)
        var even = pf(self.even)
        for c in range(len(self.columns)):
            ref k = self.columns[c]
            var v = pf(self.values).unsafe_offset(c * self.stride)
            var dens = pf(self.dens).unsafe_offset(k.of * resp.stride)
            var at = pi_(k.responses.at)
            var w = pf(k.responses.v)
            var n = len(k.responses.w)
            count_ops(OPS_KERNEL, max(0, top - k.first) * n // 2)
            for i in range(k.first, top, ROWS):
                var x = rates.unsafe_offset(i)
                # The weight of a single response is 1 (_add).
                var a = x.unsafe_offset(at[unsafe_offset=0]).unsafe_load[
                    width=ROWS
                ]()
                if n > 1:
                    a *= w[unsafe_offset=0]
                for t in range(1, n):
                    a = Row(w[unsafe_offset=t]).fma(
                        x.unsafe_offset(at[unsafe_offset=t]).unsafe_load[
                            width=ROWS
                        ](),
                        a,
                    )
                a *= even.unsafe_offset(i).unsafe_load[width=ROWS]()
                v.unsafe_offset(i).unsafe_store(
                    a * dens.unsafe_offset(i).unsafe_load[width=ROWS]()
                )
            for i in range(k.first, min(k.i0, top)):
                v[unsafe_offset=i] = 0.0
            for i in range(max(k.first, top), self.top):
                v[unsafe_offset=i] = 0.0
        self.top = top

    def _source(self, q: Int, top: Int, alpha: Float64, res: FPtr):
        var values = pf(self.values)
        self.sums[q].add_to(values, self.row0[q], top, alpha, res)
        for k in range(len(self.lumps[q])):
            ref u = self.lumps[q][k]
            var v = values.unsafe_offset(u.col * self.stride)
            var s = 0.0
            for i in range(min(u.i1, top)):
                s += Float64(v[unsafe_offset=i])
            s *= alpha
            res[unsafe_offset=u.l] += u.lo * s
            res[unsafe_offset=u.l + 1] += u.hi * s

    def calculate(mut self, dat: AM3Arrays, resp: PGResponses, *res: FPtr):
        if not self.placed:
            self._place(resp)
        var nh = self.nh
        var top = max(
            nonzero_top(dat.n[P_protons]), nonzero_top(dat.n[P_neutrons])
        )
        var alpha = 1.0 / (self._nucleons(dat, resp) * resp.f)
        # The columns end with a whole vector.
        self._fill_columns(resp, (top + ROWS - 1) // ROWS * ROWS)
        fill_zero(self.parts)
        for q in range(self.nq, len(self.sums)):
            self._source(
                q, top, alpha, pd(self.parts).unsafe_offset((q - self.nq) * nh)
            )
        for q in range(self.nq):
            var p = res[q]
            if self.common[q] < 0:
                for l in range(nh):
                    p[unsafe_offset=l] = 0.0
            else:
                var c = pd(self.parts).unsafe_offset(
                    (self.common[q] - self.nq) * nh
                )
                for l in range(nh):
                    p[unsafe_offset=l] = c[unsafe_offset=l]
            self._source(q, top, alpha, p)
