from std.math import cos, fma, isfinite, sqrt
from am3_mojo.model.arrays import AM3Arrays
from am3_mojo.model.particles import (
    N_LEP_IN,
    P_charm,
    P_kaon_minus,
    P_kaon_plus,
    P_muon_minus_left,
    P_muon_minus_right,
    P_muon_plus_left,
    P_muon_plus_right,
    P_pairs,
    P_pion_minus,
    P_pion_plus,
    P_protons,
    charged_charm_species,
    charm_mass,
)
from am3_mojo.model.runparams import RunParams
from am3_mojo.utils.buffers import (
    F32Ptr,
    FPtr,
    Vec,
    VecF,
    VecI,
    WD,
    add_scaled,
    clear,
    fill_zero,
    nonzero_range,
    pd,
    pf,
    pi_,
    resize_zero,
    sum_into,
    zeros,
    zerosf,
)
from am3_mojo.utils.constants import (
    ALPHA,
    B_CRIT,
    C_LIGHT,
    GEV_PER_ERG,
    H_PLANCK,
    L_SSC,
    MASS_E,
    MASS_K,
    MASS_MU,
    MASS_P,
    MASS_PI,
    MEC2_ERG,
    N_SSC,
    PI,
    SIGMA_T,
    T_SSC,
)
from am3_mojo.utils.count import (
    OPS_BLOCK,
    OPS_KERNEL,
    OPS_PAIR,
    count_ops,
)
from am3_mojo.utils.diagonals import first_of_diagonal
from am3_mojo.utils.float32 import (
    Pieces,
    largest,
    power_of_2,
    times_pow2,
    to_f32,
)
from am3_mojo.utils.libm import c_exp, c_log, c_log10, c_pow
from am3_mojo.utils.linalg import axpy, least_squares
from am3_mojo.utils.parallel import parallel_run
from am3_mojo.utils.specfun import SynFunctions, gauss_legendre, split_panels

# A product of SynKernel takes up to this many rows at once. They can start this
# many diagonals outside the entries.
comptime MAX_ROWS = 32
comptime _MARGIN = MAX_ROWS + 2
# The products are sums in Float32. Their inputs have the largest values
# 2^_X_TOP (particles) and 2^_T_TOP (kernel).
comptime _X_TOP = 90
comptime _T_TOP = 20
# With 3 bins below the electron's energy, the integrated photons hold the
# emitted energy to 5.2e-4 of its integral.
comptime NTOP = 3
comptime QSYN_ANGLES = 6


comptime POWER_LAW_END = 1e-2
comptime EMISSION_END = 100.0


# The quantum kernel depends on x, the photon's energy over the critical energy,
# and on y, the photon's energy over the electron's. Up to these values of both,
# an entry is a sum of N_FAR products of a power of x and a power of y. The
# powers are those of the series of K_5/3 and K_2/3 at small arguments. The sum
# holds each entry to 5e-10.
comptime FAR_X = 0.03
comptime FAR_Y = 0.01
comptime N_FAR = 12
# An entry of `far` is a sum of products of a function of the photon bin,
# norm c (e / 1.5 b)^a e^p, and one of the electron bin, g^-(2a + p), with
# 2a + p up to 26/3. On the widest grids, the first overflowed (in 1 G, for
# photons from 2.4e63 eV on). The second was 0 for the electrons of their
# entries, so the photons were not finite. So from the electron bin SCALE_ROW
# on (1.2e23 eV), the functions and the sums of bin j carry the factor
# 2^(n t(j)), with n = 3 (2a + p) (_far_scale) and
# t(j) = floor(j dl / (3 ln 2)). This keeps the functions of j between 2^-26
# and 1. The functions of a block of photon bins carry 2^(-n t) for the first
# electron of their entries. The factors are powers of 2, so they keep the
# rounding. Below SCALE_ROW, the functions of the electrons stay above e^-347,
# and (e / 1.5 b)^a e^p below e^332, in every field. They need no factors
# there, so the usual grids give the same bits as without them.
comptime SCALE_ROW = 400
comptime LN2 = 0.6931471805599453
comptime MIN_NORMAL = 2.2250738585072014e-308


def _far_thirds(f: Int) -> Tuple[Int, Int]:
    var thirds: Array[Int, N_FAR] = [1, 1, 1, 1, 3, 5, 7, 7, 7, 11, 11, 13]
    var of_y: Array[Int, N_FAR] = [0, 1, 2, 3, 0, 2, 0, 1, 2, 0, 1, 0]
    return (thirds[f], of_y[f])


def _far_powers(f: Int) -> Tuple[Float64, Float64]:
    var thirds: Int
    var p: Int
    thirds, p = _far_thirds(f)
    return (Float64(thirds) / 3.0, Float64(p))


def _far_scale(f: Int) -> Int:
    var thirds: Int
    var p: Int
    thirds, p = _far_thirds(f)
    return 2 * thirds + 3 * p


def _rescaled[
    q: Int
](s: SIMD[DType.float64, 4], d: Int) -> SIMD[DType.float64, 4]:
    var r = s
    comptime for k in range(4):
        comptime n = _far_scale(4 * q + k)
        r[k] = times_pow2(s[k], n * d)
    return r


def _syn_power_law(norm: Float64, xbar: Float64) -> Float64:
    var g13 = 2.678938534707747633  # Gamma(1/3)
    return (
        norm
        * (c_pow(2.0, 1.0 / 3.0) * g13 * g13 / 5.0)
        * c_pow(xbar, 1.0 / 3.0)
        * c_pow(2.0, -2.0 / 3.0)
    )


def _syn_fdb_approx(norm: Float64, xbar: Float64) -> Float64:
    """The approximation is that of Finke, Dermer & Boettcher (2008). Its fits
    are correct for 1e-2 < 2 xbar < 10 (FDB 2008, the AM3 paper), and the
    asymptotes are correct outside. AM3's e+- kernel took the fit down to
    4e-3, where it is up to 5.9 % too high. This is an AM3 bug."""
    if 2.0 * xbar < POWER_LAW_END:
        return _syn_power_law(norm, xbar)
    elif 2.0 * xbar >= POWER_LAW_END and 2.0 * xbar < 1.0:
        var y = c_log10(2.0 * xbar)
        var A0 = -0.35775237
        var A1 = -0.83695385 * y
        var A2 = -1.1449608 * (y * y)
        var A3 = -0.68137283 * c_pow(y, 3.0)
        var A4 = -0.22754737 * c_pow(y, 4.0)
        var A5 = -0.031967334 * c_pow(y, 5.0)
        return norm * c_pow(10.0, A0 + A1 + A2 + A3 + A4 + A5) / 2.0
    elif 2.0 * xbar >= 1.0 and 2.0 * xbar < 10.0:
        var y = c_log10(2.0 * xbar)
        var A0 = -0.35842494
        var A1 = -0.79652041 * y
        var A2 = -1.6113032 * (y * y)
        var A3 = 0.26055213 * c_pow(y, 3.0)
        var A4 = -1.6979017 * c_pow(y, 4.0)
        var A5 = 0.032955035 * c_pow(y, 5.0)
        return norm * c_pow(10.0, A0 + A1 + A2 + A3 + A4 + A5) / 2.0
    elif 2.0 * xbar >= 10.0 and 2.0 * xbar < EMISSION_END:
        return (
            norm
            * PI
            / 4.0
            * c_exp(-2.0 * xbar)
            * (1.0 - 99.0 / 162.0 / 2.0 / xbar)
        )
    else:
        return 0.0


struct SynFar(Copyable, Movable):
    """Up to FAR_X and FAR_Y, each function of _far_powers is a power of the
    photon's energy times a power of the electron's. So one running sum over the
    electrons for each function gives the photons of all these entries."""

    comptime F4 = SIMD[DType.float64, 4]

    var rows: Int
    var start: VecI
    var u: Vec
    var v: Vec
    var scale: VecI

    def __init__(out self):
        self.rows = 0
        self.start = VecI()
        self.u = Vec()
        self.v = Vec()
        self.scale = VecI()

    def __init__(
        out self, dat: AM3Arrays, b_ratio: Float64, norm: Float64, c: Vec
    ):
        var nl = dat.nbins_lep
        var nb = (dat.nbins_pho + 3) // 4
        self.rows = dat.nbins_pho
        self.start = VecI(length=nb, fill=nl)
        self.u = zeros(4 * N_FAR * nb)
        self.v = zeros(N_FAR * nl)
        self.scale = VecI(length=nl, fill=0)
        for j in range(SCALE_ROW, nl):
            self.scale[j] = Int(Float64(j) * dat.dlnE / (3.0 * LN2))
        if b_ratio <= 0.0:
            return
        for b in range(nb):
            var top = dat.egrid_pho[min(4 * b + 3, self.rows - 1)]
            for j in range(nl - 1, -1, -1):
                var g = dat.egrid_lep[j]
                if top > FAR_X * 1.5 * b_ratio * g * g or top > FAR_Y * g:
                    break
                self.start[b] = j
        for f in range(N_FAR):
            var a: Float64
            var p: Float64
            a, p = _far_powers(f)
            var n = _far_scale(f)
            for j in range(nl):
                var g = dat.egrid_lep[j]
                var t = self.scale[j]
                var v = c_pow(g, -2.0 * a - p)
                # Where the function is a normal number, the factor is exact,
                # so the entries keep the bits that they had without it.
                if t > 0 and v >= MIN_NORMAL:
                    v = times_pow2(v, n * t)
                elif t > 0:
                    v = c_pow(times_pow2(g, -3 * t), -2.0 * a - p)
                self.v[N_FAR * j + f] = v
            for i in range(self.rows):
                if self.start[i // 4] == nl:
                    break
                var e = dat.egrid_pho[i]
                var t = self.scale[self.start[i // 4]]
                var u = (
                    norm * c[f] * c_pow(e / (1.5 * b_ratio), a) * c_pow(e, p)
                )
                # The factor is exact on a normal number, as for the electrons.
                if t > 0 and isfinite(u) and abs(u) >= MIN_NORMAL:
                    u = times_pow2(u, -n * t)
                elif t > 0:
                    var es = times_pow2(e, -3 * t)
                    u = (
                        norm
                        * c[f]
                        * c_pow(times_pow2(es, -3 * t) / (1.5 * b_ratio), a)
                        * c_pow(es, p)
                    )
                self.u[4 * (N_FAR * (i // 4) + f) + i % 4] = u

    def holds(self, i: Int, j: Int) -> Bool:
        return self.rows > 0 and j >= self.start[i // 4]

    def add[
        n: Int
    ](
        self,
        ins: Array[FPtr, N_LEP_IN],
        j0: Int,
        j1: Int,
        alpha: Float64,
        outs: Array[FPtr, N_LEP_IN],
    ):
        comptime P = N_FAR // 4
        # From two inputs on, the sums share each entry.
        comptime kind = OPS_BLOCK if n > 1 else OPS_KERNEL
        var s = Array[Self.F4, n * P](fill=Self.F4(0.0))
        var u = pd(self.u)
        var v = pd(self.v)
        var scale = pi_(self.scale)
        var j = j1
        var tc = scale[unsafe_offset=j1 - 1] if j1 > j0 else 0
        for b in range(len(self.start) - 1, -1, -1):
            var first = max(self.start[b], j0)
            count_ops(kind, max(j - first, 0) * n * N_FAR)
            while j > first:
                j -= 1
                var t = scale[unsafe_offset=j]
                if t != tc:
                    comptime for k in range(n * P):
                        s[k] = _rescaled[k % P](s[k], t - tc)
                    tc = t
                var a = v.unsafe_offset(N_FAR * j)
                comptime for m in range(n):
                    var x = Self.F4(ins[m][unsafe_offset=j])
                    comptime for p in range(P):
                        s[m * P + p] = x.fma(
                            a.unsafe_offset(4 * p).unsafe_load[width=4](),
                            s[m * P + p],
                        )
            if j == j1:
                continue
            # The sums take the factors of the first column of the block,
            # which those of the block cancel. They differ where the inputs
            # start above that column.
            var t = scale[unsafe_offset=self.start[b]]
            if t != tc:
                comptime for k in range(n * P):
                    s[k] = _rescaled[k % P](s[k], t - tc)
                tc = t
            count_ops(kind, 4 * n * N_FAR)
            var y = Array[Self.F4, n](fill=Self.F4(0.0))
            comptime for f in range(N_FAR):
                var a = u.unsafe_offset(4 * (N_FAR * b + f)).unsafe_load[
                    width=4
                ]()
                comptime for m in range(n):
                    y[m] = a.fma(Self.F4(s[m * P + f // 4][f % 4]), y[m])
            var i = 4 * b
            if i + 4 > self.rows:
                for k in range(self.rows - i):
                    comptime for m in range(n):
                        outs[m][unsafe_offset=i + k] += alpha * y[m][k]
                continue
            comptime for m in range(n):
                var q = outs[m].unsafe_offset(i)
                q.unsafe_store(y[m].fma(alpha, q.unsafe_load[width=4]()))


struct SynKernel(Copyable, Movable):
    """The classical entries depend on the energy of photon bin i over the
    square of the energy of particle bin j. On the logarithmic grids, this is a
    function of i - 2j. Where the entries are a power law, entry (i, j) is
    low[i] w[j], so one running sum over the particles gives all these photons.
    `t` holds the others, about 90 values.

    The quantum entries also depend on the particle's energy itself. So `t`
    holds all those that are not in `far`."""

    var rows: Int
    var cols: Int
    var t: VecF
    var t_f: Vec
    var first: VecI
    var step: Int
    var b4lo: VecI
    var b4hi: VecI
    var reach: Int
    var low: Vec
    var w: Vec
    var low_from: Int
    var far: SynFar

    def __init__(out self):
        self.rows = 0
        self.cols = 0
        self.t = VecF()
        self.t_f = Vec()
        self.first = VecI()
        self.step = 0
        self.b4lo = VecI()
        self.b4hi = VecI()
        self.reach = 0
        self.low = Vec()
        self.w = Vec()
        self.low_from = 0
        self.far = SynFar()

    def __init__(out self, cols: Int, norm: Float64, xbar: Vec, dlnE: Float64):
        var top = 2 * (cols - 1)
        self = Self()
        self.rows = len(xbar) - top
        self.cols = cols
        var m1 = 0
        while m1 < len(xbar) and 2.0 * xbar[m1] < POWER_LAW_END:
            m1 += 1
        var m2 = m1
        while m2 < len(xbar) and 2.0 * xbar[m2] < EMISSION_END:
            m2 += 1
        var t = zeros(m2 - m1 + 2 * _MARGIN)
        for m in range(m1, m2):
            t[_MARGIN + m - m1] = _syn_fdb_approx(norm, xbar[m])
        var blocks = (self.rows + MAX_ROWS - 1) // MAX_ROWS
        self.t = zerosf(len(t))
        self.t_f = Vec(length=blocks, fill=self._store(t, 0, len(t)))
        self.first = VecI(length=blocks, fill=top - m1 + _MARGIN)
        self.step = -2
        for b in range((self.rows + 3) // 4):
            var lo = max((4 * b + top - m2) // 2 + 1, 0)
            var hi = min((4 * b + 3 + top - m1) // 2 + 1, cols)
            self.b4lo.append(lo if hi > lo else cols)
            self.b4hi.append(hi if hi > lo else 0)
        self._set_reach()
        self.low_from = top - m1 + 2
        for i in range(self.rows):
            self.low.append(_syn_power_law(norm, xbar[i + top]))
        for j in range(cols):
            self.w.append(c_exp(-2.0 / 3.0 * Float64(j) * dlnE))

    def __init__(out self, cols: Int, entries: Vec, var far: SynFar):
        self = Self()
        self.rows = len(entries) // cols
        self.cols = cols
        var nb = (self.rows + 3) // 4
        self.b4lo = VecI(length=nb, fill=cols)
        self.b4hi = VecI(length=nb, fill=0)
        for j in range(cols):
            for i in range(self.rows):
                if entries[j * self.rows + i] != 0.0:
                    self.b4lo[i // 4] = min(self.b4lo[i // 4], j)
                    self.b4hi[i // 4] = max(self.b4hi[i // 4], j + 1)
        # A product takes at most MAX_ROWS rows at once. So the rows lie in
        # blocks of this size, which leaves out most of the zeros.
        self.step = MAX_ROWS
        self._set_reach()
        var t = Vec()
        var starts: VecI = [0]
        for i0 in range(0, self.rows, MAX_ROWS):
            var i1 = min(i0 + MAX_ROWS, self.rows)
            var lo: Int
            var hi: Int
            lo, hi = self._columns(i0, i1 - i0, 0, cols)
            self.first.append(len(t) - i0 - MAX_ROWS * lo)
            for j in range(lo, hi):
                for i in range(i0, i0 + MAX_ROWS):
                    var inside = i < i1 and j < cols
                    t.append(entries[j * self.rows + i] if inside else 0.0)
            starts.append(len(t))
        self.t = zerosf(len(t))
        for b in range(len(starts) - 1):
            self.t_f.append(self._store(t, starts[b], starts[b + 1]))
        self.far = far^

    def _store(self, t: Vec, start: Int, end: Int) -> Float64:
        var of = pd(t).unsafe_offset(start)
        var f = power_of_2(largest(of, end - start), _T_TOP)
        to_f32(f, of, end - start, pf(self.t).unsafe_offset(start))
        return f

    def _set_reach(mut self):
        for i in range(0, self.rows, MAX_ROWS):
            var lo: Int
            var hi: Int
            lo, hi = self._columns(
                i, min(MAX_ROWS, self.rows - i), 0, self.cols
            )
            self.reach = max(self.reach, hi - lo)

    @inline(.always)
    def _columns(self, i: Int, W: Int, j0: Int, j1: Int) -> Tuple[Int, Int]:
        var lo = j1
        var hi = j0
        for b in range(i // 4, (i + W - 1) // 4 + 1):
            lo = min(lo, self.b4lo[b])
            hi = max(hi, self.b4hi[b])
        lo = max(lo, j0)
        hi = min(hi, j1)
        if lo >= hi:
            return (0, 0)
        return (lo & ~1, (hi + 1) & ~1)

    def apply[
        n: Int
    ](
        self,
        ins: Array[FPtr, N_LEP_IN],
        j0: Int,
        j1: Int,
        alpha: Float64,
        outs: Array[FPtr, N_LEP_IN],
    ):
        """Every sum takes the columns from the top down, whatever the number of
        inputs. So the sums of an input do not depend on the other inputs."""
        # A product takes as many sums at once as the registers hold, and at
        # least 12, because the multiply-adds of one sum wait for each other.
        # Each row has two sums.
        comptime top = 32 if n == 1 else 16 if n == 2 else 8 if n <= 4 else 4
        comptime assert top <= MAX_ROWS
        comptime Q = min(n, 2) if n <= 2 else 4
        comptime L = (n + Q - 1) // Q
        comptime STEP = Pieces.STEP
        var start = j0 & ~1
        var width = STEP + self.reach
        var pieces = (max(j1 - start, 1) + STEP - 1) // STEP
        var x = zerosf(L * Q * width * pieces)
        var scale = Vec(capacity=n * pieces)
        for p in range(pieces):
            var first = start + p * STEP
            var lo = max(first, j0)
            var count = max(min(first + width, j1) - lo, 0)
            comptime for m in range(n):
                var of = ins[m].unsafe_offset(lo)
                var f = power_of_2(largest(of, count), _X_TOP)
                var to = pf(x).unsafe_offset(
                    L * Q * (p * width + lo - first) + m
                )
                comptime if n == 1:
                    to_f32(f, of, count, to)
                else:
                    for j in range(count):
                        to[unsafe_offset=L * Q * j] = Float32(
                            f * of[unsafe_offset=j]
                        )
                scale.append(alpha / f)
        var i = 0
        comptime for k in range(6):
            comptime W = 32 >> k
            comptime if W <= top:
                while i + W <= self.rows:
                    var lo: Int
                    var hi: Int
                    lo, hi = self._columns(i, W, j0, j1)
                    var p = max(lo - start, 0) // STEP
                    self._entries[n, W, Q, L](
                        pf(x).unsafe_offset(
                            L * Q * (p * (width - STEP) - start)
                        ),
                        i,
                        lo,
                        hi,
                        pd(scale).unsafe_offset(n * p),
                        outs,
                    )
                    i += W
        _ = x^
        _ = scale^
        if len(self.low) > 0:
            self._power_law[n](ins, j0, j1, alpha, outs)
        if self.far.rows > 0:
            self.far.add[n](ins, j0, j1, alpha, outs)

    @inline(.always)
    def _entries[
        n: Int, W: Int, Q: Int, L: Int
    ](
        self,
        x: F32Ptr,
        i: Int,
        lo: Int,
        hi: Int,
        scale: FPtr,
        outs: Array[FPtr, N_LEP_IN],
    ):
        comptime V = min(W, WD)
        comptime P = W // V
        comptime F = SIMD[DType.float32, V]
        # From two inputs on, the sums share each entry.
        count_ops(
            OPS_BLOCK if n > 1 else OPS_KERNEL, max(0, hi - lo) * W * n // 2
        )
        var y = Array[F, 2 * n * P](fill=0.0)
        var block = i // MAX_ROWS
        var a = pf(self.t).unsafe_offset(self.first[block] + i)
        # The many small terms come first, so that few terms are rounded to the
        # precision of the whole sum.
        for j in range(hi - 2, lo - 2, -2):
            comptime for c in range(2):
                var v = Array[SIMD[DType.float32, Q], L](fill=0.0)
                comptime for l in range(L):
                    v[l] = x.unsafe_offset(Q * (L * (j + c) + l)).unsafe_load[
                        width=Q
                    ]()
                comptime for p in range(P):
                    var z = a.unsafe_offset(
                        self.step * (j + c) + p * V
                    ).unsafe_load[width=V]()
                    comptime for m in range(n):
                        comptime s = 2 * (m * P + p) + c
                        y[s] = z.fma(F(v[m // Q][m % Q]), y[s])
        comptime for m in range(n):
            var f = scale[unsafe_offset=m] / self.t_f[block]
            comptime for p in range(P):
                comptime s = 2 * (m * P + p)
                outs[m].unsafe_offset(i + p * V).unsafe_store(
                    f * (y[s] + y[s + 1]).cast[DType.float64]()
                )

    def _power_law[
        n: Int
    ](
        self,
        ins: Array[FPtr, N_LEP_IN],
        j0: Int,
        j1: Int,
        alpha: Float64,
        outs: Array[FPtr, N_LEP_IN],
    ):
        var low = pd(self.low)
        var s = Array[Float64, n](fill=0.0)
        count_ops(OPS_KERNEL, max(0, j1 - j0) * 3 * n)
        for j in range(j1 - 1, j0 - 1, -1):
            var w = alpha * self.w[j]
            var i = 2 * j - self.low_from
            comptime for m in range(n):
                s[m] = fma(w, ins[m][unsafe_offset=j], s[m])
            if j == j0 or i + 1 < 0:
                continue
            for k in range(max(i, 0), min(i + 2, self.rows)):
                comptime for m in range(n):
                    outs[m][unsafe_offset=k] += low[unsafe_offset=k] * s[m]
        var below = min(2 * j0 - self.low_from + 2, self.rows)
        count_ops(OPS_PAIR, max(0, below) * n)
        comptime for m in range(n):
            axpy(max(below, 0), s[m], low, outs[m])


struct SynInitJob(Movable):
    var syn: Pointer[Syn, MutUntrackedOrigin]
    var dat: Pointer[AM3Arrays, MutUntrackedOrigin]
    var far: Pointer[SynFar, MutUntrackedOrigin]
    var entries: FPtr

    def __init__(
        out self,
        syn: Pointer[Syn, MutUntrackedOrigin],
        dat: Pointer[AM3Arrays, MutUntrackedOrigin],
        far: Pointer[SynFar, MutUntrackedOrigin],
        entries: FPtr,
    ):
        self.syn = syn
        self.dat = dat
        self.far = far
        self.entries = entries


def qsyn_init_work(
    job: Pointer[SynInitJob, MutUntrackedOrigin], t: Int, nt: Int
):
    """The work goes by electron bin, because the top photon bins of a column
    share the integrals over the bins between them."""
    ref J = job[]
    ref dat = J.dat[]
    var j = t
    while j < dat.nbins_lep:
        J.syn[].qsyn_column(
            dat, j, J.far[], J.entries.unsafe_offset(j * dat.nbins_pho)
        )
        j += nt


struct Syn(Copyable, Movable):
    var nthreads: Int
    var verbose: Bool
    var afsyG: Vec
    var KER_PsyU: SynKernel
    var b_gauss: Float64
    var coeff_abs: Float64
    var w_epx: Vec
    var gl_x: Vec
    var gl_w: Vec
    var sf: SynFunctions
    var far_c: Vec

    def __init__(out self, rp: RunParams, dat: AM3Arrays, verbose: Bool):
        self.verbose = verbose
        self.nthreads = 1
        self.afsyG = Vec()
        self.sf = SynFunctions()
        self.far_c = Vec()
        self.KER_PsyU = SynKernel()
        self.w_epx = Vec()
        self.gl_x = Vec()
        self.gl_w = Vec()
        gauss_legendre(8, self.gl_x, self.gl_w)
        self.b_gauss = rp.mag_field
        var lambC = H_PLANCK * C_LIGHT / MASS_E / L_SSC
        self.coeff_abs = c_pow(lambC, 3.0) / 8.0 / PI
        self.clear_internal_arrays(dat)

    def clear_internal_arrays(mut self, dat: AM3Arrays):
        resize_zero(self.afsyG, dat.nbins_pho)

    def initialize_kernels(mut self, dat: AM3Arrays, qsyn: Bool):
        if qsyn and not self.sf.built():
            self.sf.build()
            self.far_c = self._far_coefficients()
        if self.verbose:
            if qsyn:
                print("computing qsyn e+/- kernel")
            else:
                print("computing classical e+/- kernel")
        if not qsyn:
            self.KER_PsyU = self._classical_kernel(dat)
            return
        var far = SynFar(
            dat, self.b_gauss / B_CRIT, self.qsyn_norm() * T_SSC, self.far_c
        )
        var entries = zeros(dat.nbins_pho * dat.nbins_lep)
        var job = SynInitJob(
            Pointer(to=self).unsafe_origin_cast[MutUntrackedOrigin](),
            Pointer(to=dat)
            .unsafe_mut_cast[True]()
            .unsafe_origin_cast[MutUntrackedOrigin](),
            Pointer(to=far).unsafe_origin_cast[MutUntrackedOrigin](),
            pd(entries),
        )
        parallel_run[qsyn_init_work](job, self.nthreads)
        self.KER_PsyU = SynKernel(dat.nbins_lep, entries, far^)

    def _far_coefficients(self) -> Vec:
        comptime NX = 30
        comptime NY = 16
        comptime n = NX * NY
        var A = zeros(n * (N_FAR + 1))
        for k in range(n):
            var tx = 0.5 + 0.5 * cos(PI * (Float64(k // NY) + 0.5) / NX)
            var ty = 0.5 + 0.5 * cos(PI * (Float64(k % NY) + 0.5) / NY)
            var x = FAR_X * tx * tx * tx
            var y = FAR_Y * ty * ty
            # The electron energy 1 and the field y / (1.5 x) give x and y.
            var entry = self.I_Qsyn_avg(y / (1.5 * x), 1.0, y, QSYN_ANGLES)
            for f in range(N_FAR):
                var a: Float64
                var p: Float64
                a, p = _far_powers(f)
                A[f * n + k] = c_pow(x, a) * c_pow(y, p) / entry
            A[N_FAR * n + k] = 1.0
        return least_squares(A, n, N_FAR)

    def _classical_kernel(self, dat: AM3Arrays) -> SynKernel:
        var b_dimless = self.b_gauss / B_CRIT
        var b_ub_nat = (
            self.b_gauss * self.b_gauss / (8.0 * PI) / (MEC2_ERG * N_SSC)
        )
        var norm = (3.0 * sqrt(3.0) / PI / b_dimless) * b_ub_nat
        var nl = dat.nbins_lep
        var xbar = zeros(dat.nbins_pho + 2 * (nl - 1))
        for m in range(len(xbar)):
            var i: Int
            var j: Int
            i, j = first_of_diagonal[2](m, nl)
            var g = dat.egrid_lep[j]
            xbar[m] = dat.egrid_pho[i] / (3.0 * g * g * b_dimless)
        return SynKernel(nl, norm, xbar, dat.dlnE)

    def I_Qsyn_avg(
        self,
        b_ratio: Float64,
        gamma_e: Float64,
        epsilon: Float64,
        N_INTG: Int,
    ) -> Float64:
        # AM3 averages over mu in [-0.99, 0.99] in N_INTG steps. The integrands
        # are even in mu, so the code takes the averages over [0, 0.99] in half
        # the steps (the same nodes).
        debug_assert(N_INTG % 2 == 0, "I_Qsyn_avg: N_INTG must be even")
        var n = N_INTG // 2
        var h = 0.99 / Float64(n)
        var mu = 0.0
        var s53 = 0.0
        var s23 = 0.0
        var a1: Float64
        var b1: Float64
        a1, b1 = self._qsyn_node(mu, b_ratio, gamma_e, epsilon)
        for _ in range(n):
            var a2: Float64
            var b2: Float64
            var a4: Float64
            var b4: Float64
            a2, b2 = self._qsyn_node(mu + 0.5 * h, b_ratio, gamma_e, epsilon)
            a4, b4 = self._qsyn_node(mu + h, b_ratio, gamma_e, epsilon)
            s53 += (a1 + 4.0 * a2 + a4) / 6.0
            s23 += (b1 + 4.0 * b2 + b4) / 6.0
            mu += h
            a1 = a4
            b1 = b4
        return s53 * h + s23 * h

    def _qsyn_node(
        self, mu: Float64, b_ratio: Float64, gamma_e: Float64, epsilon: Float64
    ) -> Tuple[Float64, Float64]:
        """The function gives both integrands at once, because they take the
        same z."""
        var ksi0 = 1.5 * b_ratio * gamma_e
        var epsilon_c = 1.5 * b_ratio * gamma_e * gamma_e
        var x0 = epsilon / epsilon_c
        var s = sqrt(1.0 - mu * mu)
        var x = x0 / s
        var ksi = ksi0 * s
        var z = x / (1.0 - x * ksi)
        # The values are also 0 above z = 1e3. The return here prevents a NaN
        # for a field so weak that x0 or z overflows. There, z or z * 0 is
        # NaN.
        if not (z > 0.0 and z <= 1e3):
            return (0.0, 0.0)
        var f53: Float64
        var k23: Float64
        f53, k23 = self.sf.values(z)
        return (x0 * f53, x0 * (x * ksi * ksi * z * k23))

    def _I_Qsyn_avg_v(
        self, b_ratio: Float64, gamma_e: Float64, v: Float64, n: Int
    ) -> Float64:
        var h = 0.99 / Float64(n)
        var mu = 0.0
        var s = 0.0
        var f1 = self._qsyn_node_v(mu, b_ratio, gamma_e, v)
        for _ in range(n):
            var f2 = self._qsyn_node_v(mu + 0.5 * h, b_ratio, gamma_e, v)
            var f4 = self._qsyn_node_v(mu + h, b_ratio, gamma_e, v)
            s += (f1 + 4.0 * f2 + f4) / 6.0
            mu += h
            f1 = f4
        return s * h

    def _qsyn_node_v(
        self, mu: Float64, b_ratio: Float64, gamma_e: Float64, v: Float64
    ) -> Float64:
        """In the variable v, 1 - y and z = e^v / (eta s) need no subtraction
        near y = 1, where the spectrum piles up. Here
        y = eps / gamma_e = 1 / (1 + e^-v)."""
        var eta = 1.5 * b_ratio * gamma_e * sqrt(1.0 - mu * mu)
        var z = c_exp(v) / eta
        var y = 1.0 / (1.0 + c_exp(-v))
        var f53: Float64
        var k23: Float64
        f53, k23 = self.sf.values(z)
        var y1 = f53 / (1.0 + c_exp(v))
        var y2 = y * y * k23
        return y / (1.5 * b_ratio * gamma_e) * (y1 + y2)

    def Q_Qsyn_avg(
        self, gamma_e: Float64, epsilon: Float64, N_INTG: Int
    ) -> Float64:
        var b_dimless = self.b_gauss / B_CRIT
        if b_dimless <= 0.0:
            # No field gives no emission. AM3 computed inf * 0 = NaN.
            return 0.0
        return self.qsyn_norm() * self.I_Qsyn_avg(
            b_dimless, gamma_e, epsilon, N_INTG
        )

    def qsyn_norm(self) -> Float64:
        var nu_0 = MASS_E / H_PLANCK
        return sqrt(3.0) * nu_0 * ALPHA * (self.b_gauss / B_CRIT)

    def qsyn_column(self, dat: AM3Arrays, j: Int, far: SynFar, res: FPtr):
        var n_mu = QSYN_ANGLES
        var g = dat.egrid_lep[j]
        var kt = j + dat.ind_min_energy_pho
        var kb = kt - NTOP
        var top = Array[Float64, NTOP + 2](fill=0.0)
        if self.b_gauss > 0.0:
            top = self.qsyn_top_bins(dat, g, kb, kt, n_mu)
        var norm = self.qsyn_norm()
        for i in range(dat.nbins_pho):
            if far.holds(i, j):
                continue
            var val = 0.0
            if i < kb:
                val = self.Q_Qsyn_avg(g, dat.egrid_pho[i], n_mu) * T_SSC
            if i >= kb - 1 and i <= kt:
                val += norm * top[i - kb + 1] * T_SSC
            res[unsafe_offset=i] = val

    def qsyn_top_bins(
        self,
        dat: AM3Arrays,
        g: Float64,
        kb: Int,
        kt: Int,
        n_mu: Int,
    ) -> Array[Float64, NTOP + 2]:
        """The point values at the photon bin centers miss the pile-up of the
        spectrum below the electron's energy, which ends within a bin. This is
        an AM3 bug. The bin at the electron's energy got nothing below
        eta_0 = 500, so the emission was up to 12 % below the quantum power.
        Above, AM3's last_bin_avg gave that bin the pile-up of a whole bin
        width. The emission was then up to 8 % above the quantum power, a jump
        of 23 %. So the code integrates the photons from the upper edge of bin
        kb - 1 up to the electron's energy. It splits them between the grid
        points around each, so that they keep their number and energy."""
        var h = dat.dlnE
        var b_ratio = self.b_gauss / B_CRIT
        var top = Array[Float64, NTOP + 2](fill=0.0)
        var v_max = c_log(40.0 * 1.5 * b_ratio * g)
        for k in range(max(kb, 1), kt + 1):
            var ya = dat.egrid_pho[k - 1] / g
            var yb = dat.egrid_pho[k] / g
            var lo = ya * c_exp(0.5 * h) if k == kb else ya
            var va = c_log(lo / (1.0 - lo))
            var vb = v_max if k == kt else min(c_log(yb / (1.0 - yb)), v_max)
            if vb <= va:
                continue

            def qs(v: Float64, w: Float64) {imm} -> Tuple[Float64, Float64]:
                var y = 1.0 / (1.0 + c_exp(-v))
                var f = w * self._I_Qsyn_avg_v(b_ratio, g, v, n_mu // 2)
                return (y, f)

            var r: Float64
            var up: Float64
            var dn: Float64
            r, up, dn = split_panels(
                qs, va, vb, 0.25, ya, yb, self.gl_x, self.gl_w
            )
            top[k - kb + 1] += r * up / ((yb - ya) * h)
            top[k - kb] += r * dn / ((yb - ya) * h)
        return top^

    def Calc_SY_Phot_Sink(mut self, dat: AM3Arrays):
        if self.verbose:
            print("computing pair syn self-abs")
        var nl = dat.nbins_lep
        var npho = dat.nbins_pho
        resize_zero(self.w_epx, nl)
        var EPX = pd(self.w_epx)
        var pairs = pd(dat.n[P_pairs])
        var eg = pd(dat.egrid_lep)
        for j in range(1, nl - 1):
            EPX[unsafe_offset=j] = (
                (
                    6.0 * pairs[unsafe_offset=j]
                    - (pairs[unsafe_offset=j + 1] - pairs[unsafe_offset=j - 1])
                    / dat.dlnE
                )
                / eg[unsafe_offset=j]
                / 2.0
            )
        EPX[unsafe_offset=0] = 0.0
        EPX[unsafe_offset=nl - 1] = 0.0
        var out_ = pd(self.afsyG)
        var ep = pd(dat.egrid_pho)
        self.KER_PsyU.apply[1](
            Array[FPtr, N_LEP_IN](fill=EPX),
            1,
            nl - 1,
            self.coeff_abs * dat.dlnE,
            Array[FPtr, N_LEP_IN](fill=out_),
        )
        for i in range(npho):
            var e = ep[unsafe_offset=i]
            out_[unsafe_offset=i] = max(out_[unsafe_offset=i] / e / e, 0.0)

    def Calc_SY_Phot_Emit(
        self,
        dat: AM3Arrays,
        outs: Array[FPtr, N_LEP_IN],
        ins: Array[FPtr, N_LEP_IN],
        only_first: Bool,
    ):
        # Twelve inputs fill 28 of the 32 vector registers of an ARM core. More
        # need a second product.
        comptime assert N_LEP_IN <= 12, "the register blocks have 12 inputs"
        if self.verbose:
            print("computing pair syn emission")
        var nl = dat.nbins_lep
        # Inputs that are zero everywhere, and electron bins where every input
        # is zero, only add exact zeros.
        var nz_ins = ins.copy()
        var nz_outs = outs.copy()
        var n = 0
        var j0 = nl - 1
        var j1 = 1
        for m in range(N_LEP_IN):
            var lo = 0
            var hi = 0
            if m == 0 or not only_first:
                lo, hi = nonzero_range(ins[m], nl - 1, 1)
            if hi > lo:
                j0 = min(j0, lo)
                j1 = max(j1, hi)
                nz_ins[n] = ins[m]
                nz_outs[n] = outs[m]
                n += 1
            else:
                clear(outs[m], dat.nbins_pho)
        comptime for k in range(1, N_LEP_IN + 1):
            if n == k:
                self.KER_PsyU.apply[k](nz_ins, j0, j1, dat.dlnE, nz_outs)


struct SynP(Copyable, Movable):
    var verbose: Bool
    var b_gauss: Float64
    var epsilonsyP: Vec
    var epsilonsyPi: Vec
    var epsilonsyMu: Vec
    var epsilonsyK: Vec
    var KER_PsyP: SynKernel
    var KER_PsyPi: SynKernel
    var KER_PsyMu: SynKernel
    var KER_PsyK: SynKernel
    var KER_PsyC: List[SynKernel]
    var epsilonsyC: Vec

    def __init__(out self, rp: RunParams, dat: AM3Arrays, verbose: Bool):
        self.verbose = verbose
        self.epsilonsyP = Vec()
        self.epsilonsyPi = Vec()
        self.epsilonsyMu = Vec()
        self.epsilonsyK = Vec()
        self.KER_PsyP = SynKernel()
        self.KER_PsyPi = SynKernel()
        self.KER_PsyMu = SynKernel()
        self.KER_PsyK = SynKernel()
        self.KER_PsyC = [SynKernel(), SynKernel(), SynKernel()]
        self.epsilonsyC = Vec()
        self.b_gauss = rp.mag_field
        self.clear_internal_arrays(dat)

    def clear_internal_arrays(mut self, dat: AM3Arrays):
        resize_zero(self.epsilonsyP, dat.nbins_pho)
        resize_zero(self.epsilonsyPi, dat.nbins_pho)
        resize_zero(self.epsilonsyMu, dat.nbins_pho)
        resize_zero(self.epsilonsyK, dat.nbins_pho)
        resize_zero(self.epsilonsyC, dat.nbins_pho)

    def initialize_kernels(mut self, dat: AM3Arrays, rad_K: Bool, rad_C: Bool):
        if self.verbose:
            print("computing proton syn. rad. kernel")
        self.KER_PsyP = self._kernel(dat, MASS_P)
        if self.verbose:
            print("computing pion syn. rad. kernel")
        self.KER_PsyPi = self._kernel(dat, MASS_PI)
        if self.verbose:
            print("computing muon syn. rad. kernel")
        self.KER_PsyMu = self._kernel(dat, MASS_MU)
        self.KER_PsyK = SynKernel()
        for k in range(3):
            self.KER_PsyC[k] = SynKernel()
        if rad_K:
            if self.verbose:
                print("computing kaon syn. rad. kernel")
            self.KER_PsyK = self._kernel(dat, MASS_K)
        if rad_C:
            if self.verbose:
                print("computing charm-hadron syn. rad. kernels")
            for k in range(3):
                var kernel = self._kernel(
                    dat, charm_mass(charged_charm_species(k))
                )
                self.KER_PsyC[k] = kernel^

    def _kernel(self, dat: AM3Arrays, mass: Float64) -> SynKernel:
        var norm = (
            (3.0 * sqrt(3.0) / PI)
            * SIGMA_T
            * C_LIGHT
            * self.b_gauss
            * B_CRIT
            / (8.0 * PI)
            * GEV_PER_ERG
            / mass
        )
        var b_dimless = self.b_gauss / B_CRIT
        var nh = dat.nbins_had
        var xbar = zeros(dat.nbins_pho + 2 * (nh - 1))
        for m in range(len(xbar)):
            var i: Int
            var j: Int
            i, j = first_of_diagonal[2](m, nh)
            var pe = dat.egrid_had[j]
            xbar[m] = (
                dat.egrid_had_photons[i]
                * mass
                / (3.0 * pe * pe * b_dimless * MASS_E / mass * MASS_E / mass)
            )
        return SynKernel(nh, norm, xbar, dat.dlnE)

    @staticmethod
    def _emit(kernel: SynKernel, dat: AM3Arrays, n: Vec, mut q: Vec):
        var j0: Int
        var j1: Int
        j0, j1 = nonzero_range(pd(n), dat.nbins_had)
        kernel.apply[1](
            Array[FPtr, N_LEP_IN](fill=pd(n)),
            j0,
            j1,
            dat.dlnE,
            Array[FPtr, N_LEP_IN](fill=pd(q)),
        )

    def Calc_SY_PRO(mut self, dat: AM3Arrays):
        if self.verbose:
            print("computing proton syn emission")
        Self._emit(self.KER_PsyP, dat, dat.n[P_protons], self.epsilonsyP)

    def Calc_SY_Pi(mut self, dat: AM3Arrays):
        if self.verbose:
            print("computing pion syn emission")
        var w = zeros(dat.nbins_had)
        sum_into(w, pd(dat.n[P_pion_plus]), pd(dat.n[P_pion_minus]))
        Self._emit(self.KER_PsyPi, dat, w, self.epsilonsyPi)

    def Calc_SY_Mu(mut self, dat: AM3Arrays):
        if self.verbose:
            print("computing muon syn emission")
        var w = zeros(dat.nbins_had)
        sum_into(
            w,
            pd(dat.n[P_muon_plus_left]),
            pd(dat.n[P_muon_plus_right]),
            pd(dat.n[P_muon_minus_left]),
            pd(dat.n[P_muon_minus_right]),
        )
        Self._emit(self.KER_PsyMu, dat, w, self.epsilonsyMu)

    def Calc_SY_K(mut self, dat: AM3Arrays):
        if self.verbose:
            print("computing kaon syn emission")
        if self.KER_PsyK.rows == 0:
            fill_zero(self.epsilonsyK)
            return
        var w = zeros(dat.nbins_had)
        sum_into(w, pd(dat.n[P_kaon_plus]), pd(dat.n[P_kaon_minus]))
        Self._emit(self.KER_PsyK, dat, w, self.epsilonsyK)

    def Calc_SY_C(mut self, dat: AM3Arrays):
        if self.verbose:
            print("computing charm-hadron syn emission")
        fill_zero(self.epsilonsyC)
        if self.KER_PsyC[0].rows == 0:
            return
        var w = zeros(dat.nbins_had)
        var q = zeros(dat.nbins_pho)
        for k in range(3):
            var s = P_charm + charged_charm_species(k)
            sum_into(w, pd(dat.n[s]), pd(dat.n[s + 1]))
            Self._emit(self.KER_PsyC[k], dat, w, q)
            add_scaled(pd(self.epsilonsyC), pd(q), dat.nbins_pho)
