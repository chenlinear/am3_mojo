"""The pair production gamma gamma -> e+ e- follows AM3's PairProduction.cc.
AM3's switches call this process "annihilation": set_process_annihilation,
set_process_annihilation_cooling (the photon loss) and
set_process_annihilation_pair_emission (the pairs)."""

from std.builtin.globals import global_constant
from std.math import fma, sqrt
from am3_mojo.model.arrays import AM3Arrays
from am3_mojo.model.particles import P_photons
from am3_mojo.model.runparams import RunParams
from am3_mojo.utils.buffers import (
    F32Ptr,
    FPtr,
    IPtr,
    Vec,
    VecF,
    VecI,
    WD,
    fill_zero,
    pd,
    pf,
    pi_,
    resize_zero,
    zeros,
    zerosi,
)
from am3_mojo.utils.constants import PI
from am3_mojo.utils.count import OPS_BLOCK, OPS_KERNEL, count_ops
from am3_mojo.utils.diagonals import DiagonalKernel
from am3_mojo.utils.float32 import Pieces, largest, power_of_2, to_f32
from am3_mojo.utils.libm import (
    c_asin,
    c_asinh,
    c_cos,
    c_cosh,
    c_exp,
    c_log,
    c_log1p,
    c_pow,
    c_sinh,
)
from am3_mojo.utils.linalg import MatI, dot_f32
from am3_mojo.utils.parallel import parallel_run
from am3_mojo.utils.specfun import beta, gauss_legendre, signf, split_panels

comptime NTOP = 3
# These are the Taylor coefficients of (A0(h) - A(h)) / h, correctly rounded
# from their exact fractions. To h^29, the series is correct to rounding below
# |h| = 0.3, where the difference cancels.
comptime _A0_A_SERIES: Array[Float64, 30] = [
    -0.6666666666666666,
    0.2,
    -0.10714285714285714,
    0.06944444444444445,
    -0.04971590909090909,
    0.03786057692307692,
    -0.030078125,
    0.024643841911764705,
    -0.02067164370888158,
    0.017663864862351192,
    -0.015321482782778532,
    0.013455047607421874,
    -0.011939278355351201,
    0.010688346007774616,
    -0.009641676179824336,
    0.008755421096628363,
    -0.007997139090938228,
    0.007342365381584779,
    -0.006772338439567158,
    0.006272454665144678,
    -0.005831194773003687,
    0.005439363166563756,
    -0.005089539519971406,
    0.004775677056228715,
    -0.004492804027979874,
    0.004236798968272342,
    -0.004004219444489559,
    0.0037921701366754597,
    -0.003598200175084009,
    0.003420222495423268,
]
comptime NLINE = 3

# As a function of the energy e of the harder photon, the full kernel is
# smooth from FAR_GAP bins above the lepton's energy on. The windows of
# pair_windows end there. In this range, kernel / e is a polynomial in 1 / e.
# So the values at N_FAR bins (far_bins) give the others (Pair.far).
comptime FAR_GAP = 12
comptime N_FAR = 9
# Beyond this many bins, 1 / e is so small that the last of the far_bins does
# not have to go further up.
comptime FAR_SPAN = 100
# A line of the kernel along the harder photon is explicit where the far_bins
# do not fit it. They do not fit where their values miss the test values
# between them by more than this part.
comptime FAR_TOL = 1.0e-7
comptime LINE_STEP = 8

# Let the harder photon be at least MID_COL bins above the lepton. Then, as a
# function of the energy of the softer photon, the full kernel is smooth in a
# middle range. This range goes from well above the threshold to well below
# the lepton's energy. There, N_MID functions take the place of the bins
# (mid_functions). At each end, MID_EDGE bins stay. The lowest of them is
# LOW_GAP bins below 1 / gamma. Further down, the pairs of a lepton gamma start
# above the near columns (PairRow).
comptime MID_COL = 2
comptime MID_EDGE = 24
comptime MID_LEAST = 40
comptime LOW_GAP = 10
comptime N_MID = 16
comptime MidV = SIMD[DType.float64, N_MID // 2]
comptime MID_POWERS = MidV(0.0, 1.0, 2.0, 3.0, 4.0, 6.0, -1.0, -2.0)
# Where both photons are in the smooth range, the kernel is a polynomial with
# HARD_P powers of one ratio of energies and N_FAR powers of another
# (Pair.hard_kernel).
comptime HARD_P = 8
comptime HardV = SIMD[DType.float64, HARD_P]

comptime STRIP = 8
comptime STRIPS = 4
comptime PAIR_BLOCK = STRIPS * STRIP
comptime RUN_BLOCK = 16
comptime RUN_REACH = 256
comptime PAIR_ROWS = 8
comptime _G_TOP = 50
comptime _X_TOP = 50


@inline(.always)
def pair_windows(
    j: Int, k: Int, it: Int, ind: Int
) -> Tuple[Int, Int, Int, Int, Bool]:
    """The integrals of Pair.top_bins and Pair.line_bins also reach the bins
    lo - 1 and hi + 1."""
    var ms = min(j, k) - ind
    var mh = max(j, k) - ind
    if ms <= 0:
        return (it - NTOP, it, 0, -1, False)
    if mh - ms <= 2 * NLINE + 1:
        return (ms - NLINE, mh + NLINE, 0, -1, False)
    return (ms - NLINE, ms + NLINE, mh - NLINE, mh + NLINE, True)


def pair_rows(dat: AM3Arrays) -> Int:
    """The full kernel also has the rows above the lepton grid that the pairs
    reach. So the scaling to the absorbed energy counts their leptons
    (scale_pairs). The top photon bin is lepton row n - 1 - ind. Its pairs
    reach up to twice its energy, ln 2 / dlnE rows above it. The windows of
    line_bins reach NLINE + 1 rows above it."""
    return (
        dat.nbins_pho
        - dat.ind_min_energy_pho
        + max(NLINE + 1, Int(c_log(2.0) / dat.dlnE) + 1)
    )


struct PairTable(Movable):
    var it: VecI
    var off: VecI
    var v: Vec

    def __init__(out self, dat: AM3Arrays):
        var n = dat.nbins_pho
        var ind = dat.ind_min_energy_pho
        self.it = VecI(length=n * n, fill=-1)
        self.off = VecI(length=n * n, fill=-1)
        # Mojo 1.3.0 breaks a field that these loops find unset (see
        # tests/unit/test_structure.py).
        self.v = Vec()
        var total = 0
        for j in range(n):
            # Where e_j e_k <= 1 in units of (m_e c^2)^2, there are no pairs.
            for k in range(max(j, 2 * ind + 1 - j), n):
                var lo0, hi0, lo1, hi1, two = pair_windows(j, k, NTOP, ind)
                self.off[j * n + k] = total
                self.off[k * n + j] = total
                total += hi0 - lo0 + 3
                if two:
                    total += hi1 - lo1 + 3
        self.v = zeros(total)


struct PairInitJob(Movable):
    var P: Pointer[Pair, MutUntrackedOrigin]
    var dat: Pointer[AM3Arrays, MutUntrackedOrigin]
    var top_it: IPtr
    var top_off: IPtr
    var top_v: FPtr
    var values: List[VecF]

    def __init__(
        out self,
        P: Pointer[Pair, MutUntrackedOrigin],
        dat: Pointer[AM3Arrays, MutUntrackedOrigin],
        mut tab: PairTable,
    ):
        self.P = P
        self.dat = dat
        self.top_it = pi_(tab.it)
        self.top_off = pi_(tab.off)
        self.top_v = pd(tab.v)
        self.values = List[VecF]()


def far_bins(n: Int, dlnE: Float64) -> VecI:
    """The far bins are the bins next to the Chebyshev points of 1 / e."""
    var out = VecI()
    if n <= N_FAR:
        for q in range(n):
            out.append(q)
        return out^
    var span = min(n, FAR_SPAN)
    var lo = c_exp(-Float64(span - 1) * dlnE)
    var taken = List[Bool](length=span, fill=False)
    for q in range(N_FAR):
        var z = c_cos(PI * Float64(q) / Float64(N_FAR - 1))
        var u = 0.5 * (1.0 + lo) + 0.5 * (1.0 - lo) * z
        var o = min(max(Int(0.5 - c_log(u) / dlnE), 0), span - 1)
        while taken[o]:
            o = o + 1 if o + 1 < span else 0
        taken[o] = True
    for o in range(span):
        if taken[o]:
            out.append(o)
    return out^


def polynomials(u: Vec, stride: Int) -> Vec:
    var c = zeros(stride * stride)
    for a in range(len(u)):
        var p = zeros(stride)
        p[0] = 1.0
        var degree = 0
        for b in range(len(u)):
            if b == a:
                continue
            var f = 1.0 / (u[a] - u[b])
            degree += 1
            for m in reversed(range(degree + 1)):
                var low = p[m - 1] if m > 0 else 0.0
                p[m] = f * (low - u[b] * p[m])
        for m in range(len(u)):
            c[m * stride + a] = p[m]
    return c^


def far_polynomials(bins: VecI, dlnE: Float64) -> Vec:
    var u = Vec()
    for q in bins:
        u.append(c_exp(-Float64(q) * dlnE))
    var c = polynomials(u, N_FAR)
    for m in range(len(u)):
        for a in range(len(u)):
            c[m * N_FAR + a] *= u[a]
    return c^


def mid_range(i: Int, ind: Int) -> Tuple[Int, Int]:
    return (
        max(ind - i - LOW_GAP, 0) + MID_EDGE,
        ind + i + FAR_GAP - 1 - MID_EDGE,
    )


def mid_functions(
    j: Int, a: Int, b: Int, h: Float64, mut f: Array[Float64, N_MID]
) -> Float64:
    """For a photon far below the lepton's energy, the kernel of Aharonian et
    al. (1983) holds 1, 1 / e, 1 / e^2 and ln(e) / e, times e. The powers of
    r = e_j / e_b are the corrections to it."""
    var above = h * Float64(j - a)
    var below = h * Float64(b - j)
    for m in range(N_MID // 2):
        var p = MID_POWERS[m]
        f[m] = c_exp(-p * below if p > 0.0 else p * above)
        f[N_MID // 2 + m] = f[m] * (below if p > 0.0 else above)
    return c_exp(-below)


struct MidFit(Movable):
    """Each of the N_MID bins of the fit is the bin where the next function
    differs most from those before it, so that no coefficient grows large."""

    var bins: VecI
    var lu: Vec

    def __init__(out self, a: Int, b: Int, h: Float64):
        # Most of the functions vary only near the ends of the range.
        comptime ENDS = 32
        comptime INSIDE = 16
        self.bins = VecI()
        for j in range(a, b + 1):
            var q = j - a
            var left = b - a + 1 - 2 * ENDS
            if left > INSIDE and q >= ENDS and q < ENDS + left:
                var c = q - ENDS
                if c * INSIDE // left == (c + 1) * INSIDE // left:
                    continue
            self.bins.append(j)
        var n = len(self.bins)
        self.lu = zeros(n * N_MID)
        var f = Array[Float64, N_MID](fill=0.0)
        for r in range(n):
            _ = mid_functions(self.bins[r], a, b, h, f)
            for c in range(N_MID):
                self.lu[r * N_MID + c] = f[c]
        for c in range(N_MID):
            var most = c
            for r in range(c + 1, n):
                if abs(self.lu[r * N_MID + c]) > abs(self.lu[most * N_MID + c]):
                    most = r
            self.bins.swap_elements(c, most)
            for m in range(N_MID):
                self.lu.swap_elements(c * N_MID + m, most * N_MID + m)
            for r in range(c + 1, n):
                self.lu[r * N_MID + c] /= self.lu[c * N_MID + c]
                var w = self.lu[r * N_MID + c]
                for m in range(c + 1, N_MID):
                    self.lu[r * N_MID + m] -= w * self.lu[c * N_MID + m]

    def solve(self, mut v: Array[Float64, N_MID]):
        for r in range(N_MID):
            for c in range(r):
                v[r] -= self.lu[r * N_MID + c] * v[c]
        for r in reversed(range(N_MID)):
            for c in range(r + 1, N_MID):
                v[r] -= self.lu[r * N_MID + c] * v[c]
            v[r] /= self.lu[r * N_MID + r]


struct PairRow(Copyable, Movable):
    """The sum of a lepton row over the photon pairs (j, k >= j) has three
    parts. The pairs with j < hard are in blocks, and a few lines j are apart.
    The pairs with j >= hard have a kernel of their own (Pair.hard_kernel). Here
    `hard` is the first bin of the smooth range. A line is not in the blocks if
    it lies below the lowest strip, or if the far_bins from `hard` on do not fit
    it. The far_bins do not fit where the pairs start above `hard` or the
    integrals of a window vary too fast."""

    var k0: Int
    var hard: Int
    var at: VecI
    var first: VecI
    var last: VecI
    var own: Int
    var run_at: Array[Int, 3]
    var run_blocks: Array[Int, 3]
    var line_j: VecI
    var line_k: VecI
    var line_end: VecI
    var line_far: VecI

    def __init__(out self):
        self.k0 = 0
        self.hard = 0
        self.at = VecI()
        self.first = VecI()
        self.last = VecI()
        self.own = 0
        self.run_at = [0, 0, 0]
        self.run_blocks = [0, 0, 0]
        self.line_j = VecI()
        self.line_k = VecI()
        self.line_end = VecI()
        self.line_far = VecI()


def _pair_entry(
    job: Pointer[PairInitJob, MutUntrackedOrigin],
    i: Int,
    gm: Float64,
    j: Int,
    k: Int,
) -> Float64:
    """The kernel is symmetric in the photons, so it holds each photon pair
    once, as (j, k >= j), with the weight 2 for k > j."""
    ref P = job[].P[]
    ref dat = job[].dat[]
    var n = dat.nbins_pho
    if j < P.KER_outerPP[i] or k < max(P.KER_innerPP.get(i, j), j):
        return 0.0
    var it = job[].top_it[unsafe_offset=j * n + k]
    var v = 0.0
    if it < 0:
        v = P.RggD1(gm, dat.egrid_pho[j], dat.egrid_pho[k])
    else:
        var lo0, hi0, lo1, hi1, two = pair_windows(
            j, k, it, dat.ind_min_energy_pho
        )
        if (i < lo0 or i > hi0) and (not two or i < lo1 or i > hi1):
            v = P.RggD1(gm, dat.egrid_pho[j], dat.egrid_pho[k])
        var tv = job[].top_v.unsafe_offset(
            job[].top_off[unsafe_offset=j * n + k]
        )
        if i >= lo0 - 1 and i <= hi0 + 1:
            v += tv[unsafe_offset=i - lo0 + 1]
        if two and i >= lo1 - 1 and i <= hi1 + 1:
            v += tv[unsafe_offset=hi0 - lo0 + 3 + i - lo1 + 1]
    return 2.0 * v if k > j else v


def _fits_far_bins(
    job: Pointer[PairInitJob, MutUntrackedOrigin],
    i: Int,
    gm: Float64,
    j: Int,
    hard: Int,
    v: Vec,
) -> Bool:
    ref P = job[].P[]
    ref dat = job[].dat[]
    var left = dat.nbins_pho - hard
    if left <= N_FAR:
        return True
    if v[0] == 0.0:
        return False
    var s = min(left, FAR_SPAN)
    ref bins = P.far_bins[s]
    for b in range(N_FAR):
        var q = (bins[b] + bins[b + 1]) // 2 if b + 1 < N_FAR else left - 1
        if q == bins[b]:
            continue
        var u = c_exp(-Float64(q) * dat.dlnE)
        var sum = 0.0
        for a in range(N_FAR):
            var p = 0.0
            for m in reversed(range(N_FAR)):
                p = p * u + P.far_c[s][m * N_FAR + a]
            sum += p * v[a]
        var exact = _pair_entry(job, i, gm, j, hard + q)
        if not abs(sum / u - exact) <= FAR_TOL * abs(exact):
            return False
    return True


def pair_init_work(
    job: Pointer[PairInitJob, MutUntrackedOrigin], t: Int, nt: Int
):
    ref P = job[].P[]
    for i in range(t, len(P.KER_rows), nt):
        _build_row(job, i)
        P.hard_kernel(job[].dat[], i)


def _build_row(job: Pointer[PairInitJob, MutUntrackedOrigin], i: Int):
    ref P = job[].P[]
    ref dat = job[].dat[]
    var n = dat.nbins_pho
    var ind = dat.ind_min_energy_pho
    var gm = dat.grid_energy(i)
    var R = PairRow()
    var hard = min(i + ind + FAR_GAP, n)
    R.hard = hard
    ref bins = P.far_bins[min(n - hard, FAR_SPAN)]
    var nf = len(bins)
    var has_middle = P.mid_first <= i < P.mid_end
    var ma, mb = mid_range(i, ind)
    if not has_middle:
        ma = hard
        mb = hard - 1
    var lowest = ma - MID_EDGE if has_middle else 0
    var near = Vec()
    var start = zerosi(hard)
    var from_k = VecI(length=hard, fill=hard)
    var to_k = VecI(length=hard, fill=hard)
    var far = zeros(hard * N_FAR)
    var lines = Vec()
    var j_first = hard
    R.k0 = hard
    for j in range(P.KER_outerPP[i], hard):
        var inside = ma <= j <= mb
        var stop = i + ind + MID_COL if inside else hard
        var k = max(P.KER_innerPP.get(i, j), j)
        var v = 0.0
        while k < stop:
            v = _pair_entry(job, i, gm, j, k)
            if v != 0.0:
                break
            k += 1
        start[j] = len(near)
        from_k[j] = min(k, stop)
        to_k[j] = stop
        while k < stop:
            near.append(v)
            k += 1
            if k < stop:
                v = _pair_entry(job, i, gm, j, k)
        if not inside:
            var f = zeros(N_FAR)
            var some = from_k[j] < hard
            for a in range(nf):
                f[a] = _pair_entry(job, i, gm, j, hard + bins[a])
                some = some or f[a] != 0.0
            if not some:
                continue
            if j >= lowest and _fits_far_bins(job, i, gm, j, hard, f):
                for a in range(nf):
                    far[j * N_FAR + a] = f[a]
            else:
                _add_line(job, i, gm, j, R, lines)
                if from_k[j] >= hard:
                    continue
        j_first = min(j_first, j)
        if from_k[j] < stop:
            R.k0 = min(R.k0, from_k[j])
    var cols = hard - R.k0
    R.own = i + ind - R.k0
    var strips = VecI()
    var counts = VecI()
    var seg = Vec()
    if has_middle:
        debug_assert(j_first >= lowest, "the pairs start too low")
        # The bins of the lowest strips and the mid_functions have the same
        # columns, up to one.
        _cut(lowest, ma - STRIP, strips, counts)
        strips.append(P.mid_at(dat, i))
        strips.append(P.mid_at(dat, i) + STRIP)
        counts.append(0)
        counts.append(0)
        _cut(ma - STRIP, ma, strips, counts)
        _cut(mb + 1, hard, strips, counts)
    else:
        _cut(j_first, hard, strips, counts)
    while len(strips) % STRIPS != 0:
        strips.append(0)
        counts.append(0)
    var mid = Vec()
    var mid_c0 = i + ind + MID_COL - R.k0
    if has_middle:
        var fit = MidFit(ma, mb, dat.dlnE)
        for c in range(mid_c0, cols + nf):
            var k = R.k0 + c if c < cols else hard + bins[c - cols]
            var v = Array[Float64, N_MID](fill=0.0)
            for q in range(N_MID):
                var j = fit.bins[q]
                v[q] = _pair_entry(job, i, gm, j, k) * c_exp(
                    Float64(mb - j) * dat.dlnE
                )
            fit.solve(v)
            for q in range(N_MID):
                mid.append(v[q])
    for b in range(0, len(strips), STRIPS):
        var c0 = cols + nf
        var c1 = 0
        for h in range(b, b + STRIPS):
            if strips[h] >= n:
                c0 = min(c0, mid_c0)
                c1 = cols + nf
            for j in range(strips[h], strips[h] + counts[h]):
                c0 = min(c0, from_k[j] - R.k0)
                c1 = cols + nf
        if c0 >= c1:
            continue
        for h in range(b, b + STRIPS):
            R.at.append(strips[h])
        R.first.append(c0)
        R.last.append(c1)
        for c in range(c0, c1):
            var k = R.k0 + c
            for h in range(b, b + STRIPS):
                for q in range(STRIP):
                    var v = 0.0
                    var j = strips[h] + q
                    if strips[h] >= n:
                        if c >= mid_c0:
                            v = mid[(c - mid_c0) * N_MID + j - P.mid_at(dat, i)]
                    elif q < counts[h]:
                        if c >= cols:
                            v = far[j * N_FAR + c - cols]
                        elif k >= from_k[j]:
                            v = near[start[j] + k - from_k[j]]
                    seg.append(v)
    if has_middle:
        # Below these columns, the two photons have less energy than a lepton of
        # the row.
        for j in range(ma, mb + 1):
            var low = 0 if j <= ind else (1 if j <= mb - RUN_BLOCK else 4)
            debug_assert(from_k[j] >= i + ind - low, "the runs lack a column")
        comptime for run in range(3):
            comptime LOW = _RUN_LOW[run]
            comptime COLS = _RUN_COLS[run]
            var j0 = max(ma, ind + 1) if run > 0 else ma
            var j1 = mb + 1 if run > 0 else min(ind + 1, mb + 1)
            if run == 2:
                j0 = max(ma, mb - RUN_BLOCK + 1)
            R.run_at[run] = j0
            R.run_blocks[run] = max(j1 - j0 + RUN_BLOCK - 1, 0) // RUN_BLOCK
            for b in range(R.run_blocks[run]):
                for k in range(i + ind - LOW, i + ind - LOW + COLS):
                    for j in range(
                        j0 + b * RUN_BLOCK, j0 + (b + 1) * RUN_BLOCK
                    ):
                        var v = 0.0
                        if j < j1 and k >= from_k[j]:
                            v = near[start[j] + k - from_k[j]]
                        seg.append(v)
    for v in lines:
        seg.append(v)
    var mx = 0.0
    for v in seg:
        mx = max(mx, abs(v))
    var scale = mx if mx > 0.0 else 1.0
    var segf = VecF(capacity=len(seg))
    for v in seg:
        segf.append(Float32(v / scale))
    job[].values[i] = segf^
    P.KER_scale[i] = scale * Pair.weight(dat, i)
    P.KER_rows[i] = R^


def _cut(first: Int, stop: Int, mut strips: VecI, mut counts: VecI):
    for j in range(first, stop, STRIP):
        strips.append(j)
        counts.append(min(STRIP, stop - j))


def _add_line(
    job: Pointer[PairInitJob, MutUntrackedOrigin],
    i: Int,
    gm: Float64,
    j: Int,
    mut R: PairRow,
    mut lines: Vec,
):
    ref P = job[].P[]
    var n = job[].dat[].nbins_pho
    var lo = R.hard
    while lo < n and _pair_entry(job, i, gm, j, lo) == 0.0:
        lo += 1
    if lo == n:
        return
    var far = n
    var f = zeros(N_FAR)
    for k in range(lo + LINE_STEP, n - N_FAR - LINE_STEP, LINE_STEP):
        ref bins = P.far_bins[min(n - k, FAR_SPAN)]
        for a in range(N_FAR):
            f[a] = _pair_entry(job, i, gm, j, k + bins[a])
        if _fits_far_bins(job, i, gm, j, k, f):
            far = k
            break
    for k in range(lo, far):
        lines.append(_pair_entry(job, i, gm, j, k))
    if far < n:
        for a in range(N_FAR):
            lines.append(f[a])
    R.line_j.append(j)
    R.line_k.append(lo)
    R.line_end.append(far)
    R.line_far.append(far)


def pair_top_work(
    job: Pointer[PairInitJob, MutUntrackedOrigin], t: Int, nt: Int
):
    """pair_top_work takes the pairs (j, k >= j) only. RggD1 is symmetric in
    the photons, so (k, j) takes the same integrals."""
    ref P = job[].P[]
    ref dat = job[].dat[]
    var tit = job[].top_it
    var n = dat.nbins_pho
    var ind = dat.ind_min_energy_pho
    var j = t
    while j < n:
        for k in range(j, n):
            var off = job[].top_off[unsafe_offset=j * n + k]
            if off < 0:
                continue
            var tv = job[].top_v.unsafe_offset(off)
            var it: Int
            if j <= ind:
                var top = Array[Float64, NTOP + 2](fill=0.0)
                it = P.top_bins(dat, dat.egrid_pho[j], dat.egrid_pho[k], top)
                for q in range(NTOP + 2):
                    tv[unsafe_offset=q] = top[q]
            else:
                P.line_bins(dat, j, k, tv)
                it = k - ind
            tit[unsafe_offset=j * n + k] = it
            tit[unsafe_offset=k * n + j] = it
        j += nt


def pair_lep_work(step: Pointer[Pair, MutUntrackedOrigin], k: Int):
    """The sums over k take every photon pair, as the photon loss does. (AM3
    stopped them at e1 e2 = e^13.7 = 8.9e5, in units of (m_e c^2)^2. The pairs
    of collisions above went to those below through the scaling to the
    absorbed energy, or vanished with none below. AM3 bug.)"""
    ref P = step[]
    if k == 0:
        P.hard_sums()
        return
    if k == P.lep_tasks():
        P.add_hard_pairs()
        P.scale_pairs()
        return
    var first = 1 + (k - 1) * PAIR_ROWS
    for i in range(first, min(first + PAIR_ROWS, len(P.KER_rows))):
        _pair_lep_row(step, i)


comptime _RUN_LOW: Array[Int, 3] = [0, 1, 4]
comptime _RUN_COLS: Array[Int, 3] = [2, 3, 3]


@inline(.always)
def _pair_block(
    ker: F32Ptr,
    g: F32Ptr,
    n: Int,
    x: FPtr,
    at: IPtr,
    mut sum: SIMD[DType.float64, 2 * STRIP],
):
    comptime V = SIMD[DType.float32, PAIR_BLOCK]
    var y0 = V(0.0)
    var y1 = V(0.0)
    var c = 0
    while c + 2 <= n:
        var p = ker.unsafe_offset(c * PAIR_BLOCK)
        y0 = p.unsafe_load[width=PAIR_BLOCK]().fma(V(g[unsafe_offset=c]), y0)
        y1 = (
            p.unsafe_offset(PAIR_BLOCK)
            .unsafe_load[width=PAIR_BLOCK]()
            .fma(V(g[unsafe_offset=c + 1]), y1)
        )
        c += 2
    if c < n:
        y0 = (
            ker.unsafe_offset(c * PAIR_BLOCK)
            .unsafe_load[width=PAIR_BLOCK]()
            .fma(V(g[unsafe_offset=c]), y0)
        )
    y0 += y1
    comptime for h in range(STRIPS // 2):
        var a = x.unsafe_offset(at[unsafe_offset=2 * h])
        var b = x.unsafe_offset(at[unsafe_offset=2 * h + 1])
        sum = (
            y0.slice[2 * STRIP, offset=2 * STRIP * h]()
            .cast[DType.float64]()
            .fma(
                a.unsafe_load[width=STRIP]().join(b.unsafe_load[width=STRIP]()),
                sum,
            )
        )


@inline(.always)
def _pair_run[
    cols: Int
](ker: F32Ptr, g: F32Ptr, x: Pieces, first: Int, blocks: Int) -> Float64:
    comptime W = RUN_BLOCK
    comptime V = SIMD[DType.float32, W]
    comptime PER_PIECE = RUN_REACH // W
    var all = 0.0
    var p = ker
    for b in range(0, blocks, PER_PIECE):
        var xp: F32Ptr
        var f: Float64
        xp, f = x.at(first + b * W)
        var sum = V(0.0)
        for _ in range(min(blocks - b, PER_PIECE)):
            var y = p.unsafe_load[width=W]() * V(g[unsafe_offset=0])
            comptime for c in range(1, cols):
                y = (
                    p.unsafe_offset(c * W)
                    .unsafe_load[width=W]()
                    .fma(V(g[unsafe_offset=c]), y)
                )
            sum = y.fma(xp.unsafe_load[width=W](), sum)
            p = p.unsafe_offset(cols * W)
            xp = xp.unsafe_offset(W)
        all += Float64(sum.reduce_add()) / f
    count_ops(OPS_KERNEL, blocks * (cols + 1) * W // 2)
    return all


def _pair_lep_row(step: Pointer[Pair, MutUntrackedOrigin], i: Int):
    ref P = step[]
    ref dat = P.dat[]
    ref R = P.KER_rows[i]
    var png = pd(P.PP_NG)
    var n = dat.nbins_pho
    var nl = dat.nbins_lep
    var ker = pf(P.KER_RggD1).unsafe_offset(P.KER_at[i])
    var near = png.unsafe_offset(R.k0)
    var cols = R.hard - R.k0
    var far = pd(P.far).unsafe_offset(R.hard * N_FAR)
    var nf = min(n - R.hard, N_FAR)
    # A row has fewer than 64 columns.
    var g = Array[Float32, 64](fill=0.0)
    var gp = g.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
    var f = power_of_2(max(largest(near, cols), largest(far, nf)), _G_TOP)
    to_f32(f, near, cols, gp)
    to_f32(f, far, nf, gp.unsafe_offset(cols))
    var sum = SIMD[DType.float64, 2 * STRIP](0.0)
    for b in range(len(R.first)):
        var c0 = R.first[b]
        var nc = R.last[b] - c0
        count_ops(OPS_KERNEL, (nc + 2) * PAIR_BLOCK // 2)
        _pair_block(
            ker,
            gp.unsafe_offset(c0),
            nc,
            png,
            pi_(R.at).unsafe_offset(STRIPS * b),
            sum,
        )
        ker = ker.unsafe_offset(nc * PAIR_BLOCK)
    var x = sum.reduce_add()
    comptime for run in range(3):
        comptime LOW = _RUN_LOW[run]
        comptime COLS = _RUN_COLS[run]
        var blocks = R.run_blocks[run]
        if blocks > 0:
            x += _pair_run[COLS](
                ker,
                gp.unsafe_offset(R.own - LOW),
                P.soft,
                R.run_at[run],
                blocks,
            )
            ker = ker.unsafe_offset(COLS * blocks * RUN_BLOCK)
    x /= f
    _ = g^
    for l in range(len(R.line_j)):
        var k0 = R.line_k[l]
        var nk = R.line_end[l] - k0
        var y = dot_f32(ker, png.unsafe_offset(k0), nk)
        ker = ker.unsafe_offset(nk)
        if R.line_far[l] < n:
            y += dot_f32(
                ker, pd(P.far).unsafe_offset(R.line_far[l] * N_FAR), N_FAR
            )
            ker = ker.unsafe_offset(N_FAR)
        x += png[unsafe_offset=R.line_j[l]] * y
    x *= P.KER_scale[i]
    if i < nl - 1:
        P.epspairL[i] = x
    else:
        P.epspairL_top[i - (nl - 1)] = x


struct Pair(Copyable, Movable):
    var nthreads: Int
    var verbose: Bool
    var afpairG: Vec
    var epspairL: Vec
    # These are the rows of the full kernel from the top lepton bin up. They
    # take their share of the absorbed energy in the scaling. Their leptons then
    # leave the grid: they enter no source. (AM3's kernel had no rows above the
    # grid and left the top row out of the sums. But it scaled the others to
    # all the absorbed energy. So the scaling gave the energy of these leptons
    # to the leptons on the grid. Where the photon grid ends one bin above the
    # lepton grid, the leading leptons of the top photon bins fell into the top
    # bin. Their energy went to the soft leptons: 4.0 e+- per absorbed photon
    # for photons at 2.7e14 eV on photons at 34 keV, on the grid of
    # update_energy_grid(1e-2, 1e3, 3e14). AM3 bug.)
    var epspairL_top: Vec
    var PP_NG: Vec
    var KER_phibarD: DiagonalKernel[3]
    # The full kernel holds its values for each lepton row (PairRow). AM3
    # allocates one dense matrix per photon bin, nbins_pho^3 doubles (~1.9 GB).
    # It uses only the first nbins_lep = 340 matrices. AM3 allocates them also
    # when it never uses the kernel, because braces are missing after
    # `if(!feedback_8bin)` in PairProduction.cc.
    # The rows are in Float32, each divided by its largest value, so that a row
    # keeps the relative precision of Float32 whatever its magnitude.
    # The sums of a step agree with those over the entries of all photon pairs:
    # to 1.3e-7 for power laws, and to 2.1e-7 for two photon lines.
    var KER_RggD1: VecF
    var KER_at: VecI
    var KER_scale: Vec
    var KER_rows: List[PairRow]
    var KER_hard: Vec
    var KER_outerPP: VecI
    var KER_innerPP: MatI
    var far_bins: List[VecI]
    var far_c: List[Vec]
    var mid_first: Int
    var mid_end: Int
    var mid_start: Vec
    var far: Vec
    var soft: Pieces
    var hard: Vec
    var full_built: Bool
    var dat: Pointer[AM3Arrays, MutUntrackedOrigin]
    var REG: Float64
    var gl_x: Vec
    var gl_w: Vec

    def __init__(out self, rp: RunParams, dat: AM3Arrays, verbose: Bool):
        self.verbose = verbose
        self.nthreads = 1
        self.afpairG = Vec()
        self.epspairL = Vec()
        self.epspairL_top = Vec()
        self.PP_NG = Vec()
        self.KER_phibarD = DiagonalKernel[3]()
        self.KER_RggD1 = VecF()
        self.KER_at = VecI()
        self.KER_scale = Vec()
        self.KER_rows = List[PairRow]()
        self.KER_outerPP = VecI()
        self.KER_innerPP = MatI()
        self.far_bins = List[VecI]()
        self.far_c = List[Vec]()
        self.KER_hard = Vec()
        self.mid_first = 0
        self.mid_end = 0
        self.mid_start = Vec()
        self.far = Vec()
        self.soft = Pieces()
        self.hard = Vec()
        self.full_built = False
        self.dat = (
            Pointer(to=dat)
            .unsafe_mut_cast[True]()
            .unsafe_origin_cast[MutUntrackedOrigin]()
        )
        self.REG = rp.REG
        self.gl_x = Vec()
        self.gl_w = Vec()
        gauss_legendre(8, self.gl_x, self.gl_w)
        self.clear_internal_arrays(dat)

    def clear_internal_arrays(mut self, dat: AM3Arrays):
        resize_zero(self.epspairL, dat.nbins_lep)
        resize_zero(self.afpairG, dat.nbins_pho)

    def reinitialize_empty_kernels(mut self):
        # Until initialize_kernels, there is no photon loss kernel. So with the
        # process off at init_kernels, the code takes no photons and makes no
        # pairs, as with AM3's zero kernel.
        self.KER_phibarD = DiagonalKernel[3]()
        # Only the full kernel reads its index arrays, 6.9 MB on the default
        # grids, so build_full_kernel allocates them with it. (AM3 allocated
        # its index matrix at every init_kernels, also for the eight-bin
        # approximation.)
        self.KER_RggD1 = VecF()
        self.KER_at = VecI()
        self.KER_scale = Vec()
        self.KER_rows = List[PairRow]()
        self.KER_hard = Vec()
        self.KER_outerPP = VecI()
        self.KER_innerPP = MatI()
        self.epspairL_top = Vec()
        self.full_built = False

    def initialize_kernels(
        mut self, rp: RunParams, dat: AM3Arrays, feedback_8bin: Bool
    ):
        """The function builds both kernels, whatever the cooling (photon loss)
        and emission switches, because the pairs take their number from the
        photon loss rates. Also, a switch turned on after init_kernels finds its
        kernel. (AM3 built each kernel only with its switch on. So with the
        photon loss off, AM3 made no pairs.)"""
        self.REG = rp.REG
        # e_i e_j = e^((i + j - 2 ind) dlnE) depends on i + j alone. Up to
        # i + j = 2 ind, e_i e_j <= 1 and phibar is 0. (There the rounded
        # product of an entry can exceed 1, which gives a photon bin without
        # pairs a tiny rate.)
        var n = dat.nbins_pho
        var t = zeros(2 * n - 1)
        for m in range(2 * dat.ind_min_energy_pho + 1, 2 * n - 1):
            var j = max(0, m - (n - 1))
            var ei = dat.egrid_pho[m - j]
            var ej = dat.egrid_pho[j]
            t[m] = 0.375 * self.phibar(ei, ej) / ei / ei / ej / ej
        self.KER_phibarD = DiagonalKernel[3](n, n, t^, dat.dlnE)
        if not feedback_8bin:
            self.build_full_kernel(dat)

    def build_full_kernel(mut self, dat: AM3Arrays):
        """start_lep builds the full kernel at the first step after the
        user switches the eight-bin approximation off, if init_kernels built
        the photon loss kernel. (AM3 then read a kernel that it did not
        allocate.)"""
        var n = dat.nbins_pho
        var rows = pair_rows(dat)
        self.KER_scale = zeros(rows)
        self.KER_rows = List[PairRow](length=rows, fill=PairRow())
        self.KER_hard = zeros(rows * N_FAR * HARD_P)
        self.hard = zeros(rows)
        self.KER_outerPP = zerosi(rows)
        self.KER_innerPP = MatI(rows, n)
        self.epspairL_top = zeros(rows - (dat.nbins_lep - 1))
        for i in range(rows):
            var gm = dat.grid_energy(i)
            self.KER_outerPP[i] = self.outerPP(dat, gm)
            for j in range(n):
                self.KER_innerPP.set(
                    i, j, min(self.innerPP(dat, dat.egrid_pho[j], gm), n - 1)
                )
        self.far_bins = List[VecI]()
        self.far_c = List[Vec]()
        for left in range(FAR_SPAN + 1):
            self.far_bins.append(far_bins(left, dat.dlnE))
            self.far_c.append(far_polynomials(self.far_bins[left], dat.dlnE))
        self._find_middle(dat, rows)
        var tab = PairTable(dat)
        var job = PairInitJob(
            Pointer(to=self).unsafe_origin_cast[MutUntrackedOrigin](),
            Pointer(to=dat)
            .unsafe_mut_cast[True]()
            .unsafe_origin_cast[MutUntrackedOrigin](),
            tab,
        )
        self.top_table(dat, job)
        self.build_rows(job)
        _ = tab^  # The workers read tab through a pointer.
        self.full_built = True

    def build_rows(mut self, mut job: PairInitJob):
        """The rows lie one behind the other, so that the sums read the kernel
        in one stream."""
        var rows = len(self.KER_rows)
        job.values = List[VecF](length=rows, fill=VecF())
        parallel_run[pair_init_work](job, self.nthreads)
        self.KER_at = zerosi(rows)
        var size = 0
        for i in range(rows):
            self.KER_at[i] = size
            size += len(job.values[i])
        self.KER_RggD1 = VecF(capacity=size)
        for i in range(rows):
            self.KER_RggD1.extend(job.values[i].copy())

    def _find_middle(mut self, dat: AM3Arrays, rows: Int):
        """The middle range grows from row to row. The harder photon must be on
        the grid, at least MID_COL bins above the lepton."""
        var ind = dat.ind_min_energy_pho
        self.mid_end = min(rows, dat.nbins_pho - ind - MID_COL)
        self.mid_first = self.mid_end
        for i in reversed(range(self.mid_end)):
            var a, b = mid_range(i, ind)
            if b - a + 1 < MID_LEAST:
                break
            self.mid_first = i
        self.mid_start = Vec()
        if self.mid_first < self.mid_end:
            var a, b = mid_range(self.mid_first, ind)
            var f = Array[Float64, N_MID](fill=0.0)
            for j in range(a, b + 1):
                var r = mid_functions(j, a, b, dat.dlnE, f)
                for m in range(N_MID):
                    self.mid_start.append(r * f[m])
        resize_zero(
            self.PP_NG,
            dat.nbins_pho
            + PAIR_BLOCK
            + N_MID * (self.mid_end - self.mid_first),
        )

    def mid_at(self, dat: AM3Arrays, i: Int) -> Int:
        return dat.nbins_pho + PAIR_BLOCK + N_MID * (i - self.mid_first)

    @staticmethod
    def weight(dat: AM3Arrays, i: Int) -> Float64:
        return 0.75 * dat.dlnE * dat.dlnE * dat.grid_energy(i)

    def hard_kernel(mut self, dat: AM3Arrays, i: Int):
        """Let both photons be at least FAR_GAP bins above the lepton i, with
        the energies e1 <= e2. Let e0 be the energy that is FAR_GAP bins above
        the lepton, u = e0 / e1 and s = e1 / e2. Then the kernel times s is a
        polynomial in u and s. So its values at the Chebyshev points of u and s
        give the coefficients. The points do not have to be on the photon grid.
        The kernel has the weight 2 of the pairs with e1 < e2."""
        if i + dat.ind_min_energy_pho + FAR_GAP >= dat.nbins_pho:
            return
        var us = Vec()
        for a in range(HARD_P):
            us.append(0.5 + 0.5 * c_cos(PI * (Float64(a) + 0.5) / HARD_P))
        var ss = Vec()
        for b in range(N_FAR):
            ss.append(0.5 + 0.5 * c_cos(PI * (Float64(b) + 0.5) / N_FAR))
        var cu = polynomials(us, HARD_P)
        var cs = polynomials(ss, N_FAR)
        var gm = dat.grid_energy(i)
        var e0 = dat.grid_energy(i + FAR_GAP)
        var sums = zeros(N_FAR * HARD_P)
        for a in range(HARD_P):
            var e1 = e0 / us[a]
            for b in range(N_FAR):
                var v = (
                    2.0
                    * Pair.weight(dat, i)
                    * ss[b]
                    * self.RggD1(gm, e1, e1 / ss[b])
                )
                for q in range(N_FAR):
                    for p in range(HARD_P):
                        sums[q * HARD_P + p] += (
                            v * cu[p * HARD_P + a] * cs[q * N_FAR + b]
                        )
        for m in range(N_FAR * HARD_P):
            self.KER_hard[i * N_FAR * HARD_P + m] = sums[m]

    def lep_tasks(self) -> Int:
        return 1 + (len(self.KER_rows) - 1 + PAIR_ROWS - 1) // PAIR_ROWS

    def full_kernel_size(self) -> Int:
        return len(self.KER_RggD1) + len(self.KER_hard)

    def top_table(mut self, dat: AM3Arrays, mut job: PairInitJob):
        """After the integrals, the limits of the rows of the kernel reach the
        pairs whose integrals reach their lepton bin. These pairs can lie below
        AM3's inner limit."""
        var n = dat.nbins_pho
        var rows = len(self.KER_outerPP)
        var ind = dat.ind_min_energy_pho
        parallel_run[pair_top_work](job, self.nthreads)
        for j in range(n):
            for k in range(n):
                var it = job.top_it[unsafe_offset=j * n + k]
                if it < 0:
                    continue
                var lo0, hi0, lo1, hi1, two = pair_windows(j, k, it, ind)
                for w in range(2 if two else 1):
                    var lo = lo0 if w == 0 else lo1
                    var hi = hi0 if w == 0 else hi1
                    for i in range(max(lo - 1, 0), min(hi + 1, rows - 1) + 1):
                        if k < self.KER_innerPP.get(i, j):
                            self.KER_innerPP.set(i, j, k)
                        self.KER_outerPP[i] = min(self.KER_outerPP[i], j)

    def top_bins(
        self,
        dat: AM3Arrays,
        x: Float64,
        x1: Float64,
        mut top: Array[Float64, NTOP + 2],
    ) -> Int:
        """The point values at the lepton grid points miss the leading lepton's
        pile-up below the kinematic maximum, which ends within a bin: AM3 bug.
        (Scaled to the absorbed energy, the pairs of photons far above their
        threshold came out too many and too soft. Photons at 1.2e13 eV made
        1.83 e+- per absorbed photon at e1 e2 = 403 and 3.76 at 8.9e5, in units
        of (m_e c^2)^2, instead of 1.) So top_bins integrates the leptons of the
        bins right below the kinematic maximum. It splits them between the grid
        points around each, so that they keep their number and energy. The
        integral runs in v = ln(gm / gp). There the spectrum is flat up to the
        edges of its range, -v_max .. v_max, and gp needs no subtraction."""
        var v_max = self._v_max(x, x1)
        if v_max <= 0.0:
            return -1
        var T = x + x1
        var h = dat.dlnE
        var gm_max = T / (1.0 + c_exp(-v_max))
        # For a partner at m_e c^2, the maximum is the photon's energy, a
        # grid point. Within 1e-12 of a grid point, it counts as that point,
        # so that the last bits of gm_max do not place the window.
        var g_cut = gm_max * (1.0 - 1e-12)
        var it = max(Int(c_log(g_cut) / h), 0)
        while c_exp(Float64(it) * h) < g_cut:
            it += 1
        while it > 0 and c_exp(Float64(it - 1) * h) >= g_cut:
            it -= 1
        var ib = it - NTOP

        def gg(v: Float64, w: Float64) {imm} -> Tuple[Float64, Float64]:
            var gm = T / (1.0 + c_exp(-v))
            var gp = T / (1.0 + c_exp(v))
            # The code takes RggD1 at the smaller lepton, because the spectrum
            # is symmetric in the two. Near the maximum, the partner T - gm of
            # gm comes from numbers rounded to their ulp, 0.06 at 3e14, while it
            # is only 1-20.
            var g = gp if v > 0.0 else gm
            return (gm, w * self.RggD1(g, x, x1) * gm * gp / T)

        for m in range(max(ib, 1), it + 1):
            var ga = c_exp(Float64(m - 1) * h)
            var gb = c_exp(Float64(m) * h)
            var lo = ga * c_exp(0.5 * h) if m == ib else ga
            var va = max(c_log(lo / (T - lo)), -v_max)
            var vb = v_max if m == it else min(c_log(gb / (T - gb)), v_max)
            if vb <= va:
                continue
            # The integral runs in panels, because far above the threshold, the
            # top bin is ln(4 e1 e2) long in v.
            var r: Float64
            var up: Float64
            var dn: Float64
            r, up, dn = split_panels(
                gg, va, vb, 0.5, ga, gb, self.gl_x, self.gl_w
            )
            top[m - ib + 1] += r * up / ((gb - ga) * gb * h)
            top[m - ib] += r * dn / ((gb - ga) * ga * h)
        return it

    def line_bins(self, dat: AM3Arrays, j: Int, k: Int, vals: FPtr):
        """For two photons above m_e c^2 (j <= k), the leptons lie in lines at
        the photon energies. The point values sample the lines at their peaks:
        AM3 bug. (The lines sit on grid points, and their point values weight
        them as the photon energies instead of 1 : 1. Scaled to the absorbed
        energy, these pairs made 0.50 e+- per absorbed photon instead of 1. The
        lines are about m_e c^2 wide, and their peaks are hundreds to 1e9 times
        their integral, so the scaling took the other pairs down with them.
        Photons at 8.3e10 eV and 28 MeV made 0.0025 e+- per absorbed photon.
        With the integral, these pairs come out as one e+- per absorbed photon
        to 5e-3.) So line_bins integrates the leptons of the NLINE bins on each
        side of each line. It splits them between the grid points around each,
        so that they keep their number and energy. Each piece between grid
        points runs in t = asinh(gm - c) about its nearer line c, where the
        line is flat and its core about 1 wide."""
        var ind = dat.ind_min_energy_pho
        var h = dat.dlnE
        var x1 = dat.egrid_pho[j]
        var x = dat.egrid_pho[k]
        var T = x + x1
        var v_max = self._v_max(x, x1)
        var gm_max = T / (1.0 + c_exp(-v_max))
        var gm_min = T / (1.0 + c_exp(v_max))
        var ms = j - ind
        var mh = k - ind
        var lo0, hi0, lo1, hi1, two = pair_windows(j, k, 0, ind)
        var base = 0
        for w in range(2 if two else 1):
            var lo = lo0 if w == 0 else lo1
            var hi = hi0 if w == 0 else hi1
            for m in range(max(lo, 1), hi + 2):
                var ga = c_exp(Float64(m - 1) * h)
                var gb = c_exp(Float64(m) * h)
                var a = max(ga * c_exp(0.5 * h) if m == lo else ga, gm_min)
                var b = min(gb * c_exp(-0.5 * h) if m == hi + 1 else gb, gm_max)
                var both = (
                    ms != mh
                    and (m - 1 == ms or m - 1 == mh)
                    and (m == ms or m == mh)
                )
                for piece in range(2 if both else 1):
                    var pa = a
                    var pb = b
                    var c: Float64
                    if both:
                        var middle = 0.5 * (ga + gb)
                        if piece == 0:
                            pb = min(b, middle)
                            c = ga
                        else:
                            pa = max(a, middle)
                            c = gb
                    elif abs(Float64(m) - 0.5 - Float64(ms)) < abs(
                        Float64(m) - 0.5 - Float64(mh)
                    ):
                        c = x1
                    else:
                        c = x
                    if pb <= pa:
                        continue

                    def spec(
                        t: Float64, wt: Float64
                    ) {imm} -> Tuple[Float64, Float64]:
                        var gm = c + c_sinh(t)
                        # The code takes the line of the harder photon at the
                        # smaller lepton, as in top_bins.
                        var g = gm
                        if c == x and x > x1 and gm > 0.5 * T:
                            g = x1 - c_sinh(t)
                        return (gm, wt * self.RggD1(g, x, x1) * c_cosh(t))

                    # The integral runs in panels of at most 4, because next to
                    # a line, a piece is ln(0.2 c) long in t.
                    var r: Float64
                    var up: Float64
                    var dn: Float64
                    r, up, dn = split_panels(
                        spec,
                        c_asinh(pa - c),
                        c_asinh(pb - c),
                        0.25,
                        ga,
                        gb,
                        self.gl_x,
                        self.gl_w,
                    )
                    vals[unsafe_offset=base + m - lo + 1] += (
                        r * up / ((gb - ga) * gb * h)
                    )
                    vals[unsafe_offset=base + m - lo] += (
                        r * dn / ((gb - ga) * ga * h)
                    )
            base += hi - lo + 3

    def _v_max(self, x: Float64, x1: Float64) -> Float64:
        var T = x + x1
        if not self._inside(0.5 * T, x, x1):
            return 0.0
        var lo = 0.0
        var hi = c_log(T) + 1.0
        for _ in range(64):
            var mid = 0.5 * (lo + hi)
            if mid <= lo or mid >= hi:
                break
            # The code calls _inside at the smaller lepton, as in top_bins.
            if self._inside(T / (1.0 + c_exp(mid)), x, x1):
                lo = mid
            else:
                hi = mid
        return lo

    def Calc_Pair_Phot(mut self, dat: AM3Arrays):
        if self.verbose:
            print("computing pair annihilation photon losses")
        if self.KER_phibarD.rows == 0:
            fill_zero(self.afpairG)
            return
        self.KER_phibarD.apply(pd(dat.n[P_photons]), dat.dlnE, pd(self.afpairG))

    def phibar(self, a: Float64, b: Float64) -> Float64:
        var x = a * b
        if x <= 1.0:
            return 0.0
        elif x > 1.0 and x <= 1.1:
            return self.phibar1(x)
        elif x > 1.1 and x < 5.0:
            return self.phibar2(x, -1.0 + 2.0 * x * (1.0 + sqrt(1.0 - 1.0 / x)))
        else:
            return self.phibar3(x)

    def phibar1(self, s: Float64) -> Float64:
        var s1 = s - 1.0
        var s2 = s1 * sqrt(s1)
        return s2 * (4.0 / 3.0 + 1.2 * s1 - 253.0 / 70.0 * s1 * s1)

    def phibar2(self, s: Float64, w: Float64) -> Float64:
        var v = c_log(w)
        var u = 1.0 - 1.0 / s
        return (
            (2.0 - 4.0 * s) * sqrt(u)
            + v * (4.0 * c_log(1.0 + w) - 3.0 * v + s * (1.0 + u * u))
            - PI * PI / 3.0
            + self.phisum(w)
        )

    def phibar3(self, s: Float64) -> Float64:
        var w = c_log(4.0 * s)
        return (
            (2.0 * s + w) * (w - 2.0) + (w + 1.125) / s - (PI * PI / 3.0 - 3.0)
        )

    def phisum(self, w: Float64) -> Float64:
        var k = 0.0
        for i in range(1, 15):
            k += Float64(signf(i)) / (
                c_pow(w, Float64(i)) * Float64(i) * Float64(i)
            )
        return -4.0 * k

    def _far_photons(mut self, dat: AM3Arrays):
        """The sums over the photons from the bin k on come from those from
        k + 1 on, so that they only add positive terms."""
        var n = dat.nbins_pho
        if len(self.far) != (n + 1) * N_FAR:
            resize_zero(self.far, (n + 1) * N_FAR)
        var step = Array[Float64, N_FAR](fill=0.0)
        var S = Array[Float64, N_FAR](fill=0.0)
        for m in range(N_FAR):
            step[m] = c_exp(-Float64(m - 1) * dat.dlnE)
        var far = pd(self.far)
        # No row starts its smooth range lower.
        var lowest = dat.ind_min_energy_pho + FAR_GAP
        count_ops(OPS_KERNEL, max(n - lowest, 0) * N_FAR * (N_FAR + 1))
        for k in reversed(range(n)):
            var x = dat.n[P_photons][k] / dat.egrid_pho[k] / dat.egrid_pho[k]
            self.PP_NG[k] = x
            if k < lowest:
                continue
            var left = n - k
            for m in range(N_FAR):
                S[m] = fma(step[m], S[m], x)
            var f = far.unsafe_offset(k * N_FAR)
            if left <= N_FAR:
                for a in range(left):
                    f[unsafe_offset=a] = self.PP_NG[k + a]
            else:
                var c = pd(self.far_c[min(left, FAR_SPAN)])
                var v = Array[Float64, N_FAR](fill=0.0)
                for m in range(N_FAR):
                    comptime for a in range(N_FAR):
                        v[a] = fma(c[unsafe_offset=m * N_FAR + a], S[m], v[a])
                for a in range(N_FAR):
                    f[unsafe_offset=a] = v[a]

    def _middle_photons(mut self, dat: AM3Arrays):
        """From one row to the next, the middle range gets a bin more at its
        upper end. It also gets one at its lower end, until that end is the
        start of the grid. So the sums of a row are constants times those of the
        row before plus the new bins, and all terms are positive."""
        if self.mid_first >= self.mid_end:
            return
        var h = dat.dlnE
        var png = pd(self.PP_NG)
        var ind = dat.ind_min_energy_pho
        var out = png.unsafe_offset(self.mid_at(dat, self.mid_first))
        var a, b = mid_range(self.mid_first, ind)
        var P = MidV(0.0)
        var L = MidV(0.0)
        comptime W = N_MID // 2
        var start = pd(self.mid_start)
        for q in range(b - a + 1):
            var x = MidV(png[unsafe_offset=a + q])
            var f = start.unsafe_offset(q * N_MID)
            P = f.unsafe_load[width=W]().fma(x, P)
            L = f.unsafe_offset(W).unsafe_load[width=W]().fma(x, L)
        var up = MidV(0.0)
        var down = MidV(0.0)
        var at_a = MidV(0.0)
        var at_b = MidV(0.0)
        for m in range(W):
            var p = MID_POWERS[m]
            up[m] = c_exp(-(1.0 + max(p, 0.0)) * h)
            down[m] = c_exp(min(p, 0.0) * h)
            at_a[m] = c_exp(-(1.0 + max(p, 0.0)) * h * Float64(b - a))
            at_b[m] = c_exp(min(p, 0.0) * h * Float64(b - a))
        var of_r = MID_POWERS.gt(0.0)
        count_ops(
            OPS_BLOCK,
            N_MID * (b - a + 1) + 7 * W * (self.mid_end - self.mid_first),
        )
        for i in range(self.mid_first, self.mid_end):
            if i > self.mid_first:
                var moves = mid_range(i, ind)[0] < a
                b += 1
                at_a *= up
                at_b *= down
                var fall = up
                var shift = of_r.select(MidV(h), MidV(0.0))
                if moves:
                    a -= 1
                    at_a *= up
                    at_b *= down
                    fall *= down
                    shift = h
                var x = MidV(png[unsafe_offset=b])
                var long = MidV(h * Float64(b - a))
                L = fall * shift.fma(P, L)
                L = (of_r.select(MidV(0.0), long) * at_b).fma(x, L)
                P = at_b.fma(x, fall * P)
                if moves:
                    x = png[unsafe_offset=a]
                    L = (of_r.select(long, MidV(0.0)) * at_a).fma(x, L)
                    P = at_a.fma(x, P)
            out.unsafe_store(P)
            out.unsafe_offset(W).unsafe_store(L)
            out = out.unsafe_offset(N_MID)

    def hard_sums(mut self):
        """The next lepton row below has one more bin e1, and the sums over the
        bins above it fall by a constant for each power of u. So the sums run
        over e1 from the top of the grid down."""
        ref dat = self.dat[]
        var n = dat.nbins_pho
        var lowest = dat.ind_min_energy_pho + FAR_GAP
        var step = Array[Float64, N_FAR](fill=0.0)
        for q in range(N_FAR):
            step[q] = c_exp(-Float64(q - 1) * dat.dlnE)
        var fall = HardV(0.0)
        for p in range(HARD_P):
            fall[p] = c_exp(-Float64(p) * dat.dlnE)
        var S = Array[Float64, N_FAR](fill=0.0)
        var T = Array[HardV, N_FAR](fill=0.0)
        var png = pd(self.PP_NG)
        count_ops(OPS_KERNEL, max(n - lowest, 0) * N_FAR * (2 * HARD_P + 2))
        for j in reversed(range(lowest, n)):
            var i = j - lowest
            var x = png[unsafe_offset=j]
            var c = pd(self.KER_hard).unsafe_offset(i * N_FAR * HARD_P)
            var sum = HardV(0.0)
            comptime for q in range(N_FAR):
                # Two photons of the bin j have half the weight.
                var half = fma(step[q], S[q], 0.5 * x)
                S[q] = half + 0.5 * x
                T[q] = fall.fma(T[q], HardV(x * half))
                sum = (
                    c.unsafe_offset(q * HARD_P)
                    .unsafe_load[width=HARD_P]()
                    .fma(T[q], sum)
                )
            self.hard[i] = sum.reduce_add()

    def add_hard_pairs(mut self):
        ref dat = self.dat[]
        var lowest = dat.ind_min_energy_pho + FAR_GAP
        for i in range(1, dat.nbins_pho - lowest):
            self.epspairL[i] += self.hard[i]

    def start_lep(mut self, dat: AM3Arrays) -> List[Int]:
        if self.verbose:
            print(" Calculate pair feedback full")
        fill_zero(self.epspairL)
        # The pairs take their number from the photon loss rates. Without the
        # photon loss kernel (the process off at init_kernels), there are no
        # pairs. So the code does not build the full kernel either, which takes
        # most of the set-up.
        if self.KER_phibarD.rows == 0:
            return []
        if not self.full_built:
            if self.verbose:
                print("computing full e+/- pair production kernel")
            self.build_full_kernel(dat)
            if self.verbose:
                print("full pair kernel:", self.full_kernel_size(), "values")
        self.dat = (
            Pointer(to=dat)
            .unsafe_mut_cast[True]()
            .unsafe_origin_cast[MutUntrackedOrigin]()
        )
        self._far_photons(dat)
        self._middle_photons(dat)
        self.soft.fill(pd(self.PP_NG), dat.nbins_pho, RUN_REACH, _X_TOP)
        return [self.lep_tasks(), self.lep_tasks() + 1]

    def scale_pairs(mut self):
        """The sum takes the energy of all absorbed photons. (AM3 summed those
        above m_e c^2 only. So the pairs missed the energy of the softer
        partners, 6 % of it for photons of 0.1 to 10 MeV: AM3 bug.)"""
        ref dat = self.dat[]
        var r_alpha_phot = 0.0
        for i in range(dat.nbins_pho):
            r_alpha_phot += (
                dat.egrid_pho[i] * self.afpairG[i] * dat.n[P_photons][i]
            )
        var r_epspairl_raw = 0.0
        for i in range(dat.nbins_lep - 1):
            r_epspairl_raw += dat.egrid_lep[i] * self.epspairL[i]
        # Photons in the top bin that the solver keeps, on themselves, put
        # 7.1 % of the energy of their pairs above the lepton grid. This number
        # is for the grid of update_energy_grid(1e-2, 1e3, 3e14).
        for i in range(len(self.epspairL_top)):
            r_epspairl_raw += (
                dat.grid_energy(dat.nbins_lep - 1 + i) * self.epspairL_top[i]
            )
        if r_epspairl_raw > 1.0e-100:
            for i in range(dat.nbins_lep - 1):
                self.epspairL[i] *= 0.5 * r_alpha_phot / r_epspairl_raw
        self.epspairL[0] = 0.0

    def Calc_Pair_Lep_OPT(mut self, dat: AM3Arrays):
        if self.verbose:
            print(" Calculate pair feedback eight-bin")
        comptime W = 2 * WD
        var first = dat.ind_min_energy_pho + 14
        var mid = dat.ind_min_energy_pho + 7
        # Half of the pairs of photon bin j go to the 8 lepton bins from j - mid
        # on, in equal shares. The other half goes to the 8 bins j - mid - s for
        # the s below, and the first of these gets two shares.
        var below: Array[Int, 7] = [0, 1, 3, 4, 7, 10, 17]
        var n = dat.nbins_lep
        var share = zeros(max(dat.nbins_pho, n + mid + 17) + W)
        for j in range(first, dat.nbins_pho):
            share[j] = self.afpairG[j] * dat.n[P_photons][j] / 16.0
        var p = pd(share).unsafe_offset(mid)
        var q = pd(self.epspairL)
        count_ops(OPS_KERNEL, 15 * n)
        for i in range(0, n, W):
            var x = p.unsafe_offset(i)
            var sum = SIMD[DType.float64, W](0.0)
            comptime for w in range(8):
                sum += x.unsafe_offset(-w).unsafe_load[width=W]()
            comptime for s in range(7):
                sum += x.unsafe_offset(below[s]).unsafe_load[width=W]()
            if i + W <= n:
                q.unsafe_offset(i).unsafe_store(sum)
            else:
                for k in range(i, n):
                    q[unsafe_offset=k] = sum[k - i]
        _ = share^
        self.epspairL[0] = 0.0

    def innerPP(self, dat: AM3Arrays, x: Float64, gm: Float64) -> Int:
        if x <= 0.5:
            var f = self.Fpp_m(x, gm)
            # Here x is below xL(gm), the threshold of the pairs. The first bin
            # of KER_outerPP can lie there. (AM3 takes the logarithm of a
            # negative number and converts the NaN to an int: undefined, 0 on
            # arm64.)
            if f <= 0.0:
                return 0
            var arg = gm - x + 0.5 * (f + 1.0 / f)
            debug_assert(arg > 0.0, "innerPP: logarithm of arg <= 0")
            var q = Int(
                c_log(arg) / dat.dlnE + Float64(dat.ind_min_energy_pho) + 1.0
            )
            return min(max(q, 0), dat.nbins_pho)
        elif x > 0.5 and x < 1.0 and gm < self.gmB(x):
            var f = self.Fpp_m(x, gm)
            var q = Int(
                c_log(gm - x + 0.5 * (f + 1.0 / f)) / dat.dlnE
                + Float64(dat.ind_min_energy_pho)
                + 1.0
            )
            return min(max(q, 0), dat.nbins_pho)
        elif x > 1.0 and gm < self.gmB(x):
            # The code takes gm - x + (f + 1/f) / 2 as the same
            # xL(gm) + 1 / (2 f). AM3's difference cancels where x and gm are
            # large, to a value of the rounding, 0 or below (AM3 bug).
            var f = self.Fpp_p(x, gm)
            var q = Int(
                c_log(self.xL(gm) + 0.5 / f) / dat.dlnE
                + Float64(dat.ind_min_energy_pho)
                + 1.0
            )
            return min(max(q, 0), dat.nbins_pho)
        return 0

    def outerPP(self, dat: AM3Arrays, gm: Float64) -> Int:
        var q = Int(
            c_log(self.xL(gm)) / dat.dlnE + Float64(dat.ind_min_energy_pho)
        )
        return min(max(q, 0), dat.nbins_pho - 1)

    def xL(self, gm: Float64) -> Float64:
        # The code takes gm (1 - beta) as 1 / (gm (1 + beta)). AM3's difference
        # 1 - beta cancels at large gm. It is 74 % too large at gm = 8.9e7, and
        # 0 from 9.5e7 on, where log(xL) is -inf (AM3 bug).
        return 0.5 / gm / (1.0 + beta(gm, self.REG))

    def gmB(self, x: Float64) -> Float64:
        return x - (x - 1.0) / (2.0 * x - 1.0)

    def Fpp_m(self, x: Float64, gp: Float64) -> Float64:
        # The code takes gp (1 - beta) as in xL.
        return 2.0 * x - 1.0 / gp / (1.0 + beta(gp, self.REG))

    def Fpp_p(self, x: Float64, gp: Float64) -> Float64:
        return 2.0 * x - gp * (1.0 + beta(gp, self.REG))

    def _inside(self, gm: Float64, x: Float64, x1: Float64) -> Bool:
        """AM3 also took the leptons out where x or x1 exceeds an upper bound,
        x_hi. With x + x1 = gm + gp, x_hi holds wherever x_lo does. So this
        bound took out only what the rounding of x_hi put below x: AM3 bug.
        Where x1 < 1e-16 x, such holes made up to 28 % of the range of RggD1.
        The pairs then came out as 0.86 e+- per absorbed photon."""
        var gp = x + x1 - gm
        if gp <= 1.000 or gm <= 1.000:
            return False
        # The code takes gamma (1 - beta) of each lepton as
        # 1 / (gamma (1 + beta)), which does not cancel. (Above gamma = 10, AM3
        # took 1/(4 gamma) + 3/(32 gamma^3) for half of it, where the second
        # term is 1/(16 gamma^3). Its bound was 1.2e-3 too high at gamma = 10,
        # and AM3 lost the pairs right above it. Where the other lepton was
        # below 10, it took 1/(4 gamma), 2.5e-3 too low: AM3 bug.)
        var x_lo = 0.5 * (
            1.0 / (gp + sqrt((gp - 1.0) * (gp + 1.0)))
            + 1.0 / (gm + sqrt((gm - 1.0) * (gm + 1.0)))
        )
        return x >= x_lo and x1 >= x_lo

    def RggD1(self, gm: Float64, x: Float64, x1: Float64) -> Float64:
        """This is the e+- spectrum of eqs. 148-149 of Vurm & Poutanen (2009).
        It has the exact limits X- and X+ of their eq. 38_6b and A0 of their
        eq. 126. Its difference T(X^U) - T(X^L) cancels near the threshold,
        where the limits meet. It also cancels far above the threshold, where T
        holds large terms that do not depend on X. AM3 took leading-order forms
        of T above h = 1000 and near h = -1, and tables of A0 of step 0.01 below
        h = 20. Its X- had a wrong first-order term where one lepton is below
        gamma = 10 and the other above: AM3 bug. (Near the threshold, the
        spectrum came out negative in bands, and its integral came out up to
        2.7 times the photon loss. E^-2 photons from 1 keV to 1 GeV made
        0.84 e+- per absorbed photon.) Here X- = T / (2 X+), as X+ X- = T / 2,
        and _t_diff takes the differences without cancellation."""
        if not self._inside(gm, x, x1):
            return 0.0
        var T = x + x1
        var gp = T - gm
        var pm = sqrt((gm - 1.0) * (gm + 1.0))
        var pp = sqrt((gp - 1.0) * (gp + 1.0))
        var Xp = sqrt(0.5 * (gm * gp + 1.0 + pm * pp))
        var XU = min(sqrt(x * x1), Xp)
        var XL = 0.5 * T / Xp
        if XU <= XL:
            return 0.0
        # The code takes the difference of sqrt(T^2 - 4 X^2) as a quotient, with
        # the roots in forms that do not cancel: T^2 - 4 X+^2 = (pm - pp)^2,
        # T^2 - 4 x x1 = (x - x1)^2 and T^2 - 4 X-^2 = T^2 (1 - 1 / X+^2).
        var rU = max(abs(x - x1), abs(gm - gp) * T / (pm + pp))
        var rL = T * sqrt(0.5 * (gm * gp - 1.0 + pm * pp)) / Xp
        var s = 4.0 * (XU * XU - XL * XL) / (rL + rU)
        return -0.25 * (
            s
            + (
                self._t_diff(gm, x, x1, XU, XL)
                + self._t_diff(gm, x1, x, XU, XL)
            )
        )

    def _t_diff(
        self, gm: Float64, x: Float64, x1: Float64, XU: Float64, XL: Float64
    ) -> Float64:
        """This is T(XU) - T(XL) of eq. 149, with h = c X^2. Above h = 1, T
        holds terms of the size of sqrt(c) that do not depend on X and cancel in
        the difference, up to all digits. There the code takes the difference
        term by term, in S = sqrt(c + 1 / X^2) = A(h) / X, as quotients that
        do not cancel."""
        var y2 = x * x1
        var c = (gm - x - 1.0) * (gm - x + 1.0) / y2
        if c * XL * XL <= 1.0:
            return self.TD2(gm, x, x1, XU) - self.TD2(gm, x, x1, XL)
        var y = sqrt(y2)
        var b = (x * x + gm * (x1 - x)) / y2
        var rc = sqrt(c)
        var iU = 1.0 / (XU * XU)
        var iL = 1.0 / (XL * XL)
        var SU = sqrt(c + iU)
        var SL = sqrt(c + iL)
        var dS = (iU - iL) / (SU + SL)
        var dIS = -dS / (SU * SL)
        var dX2 = XU * XU - XL * XL
        var zU = rc * XU
        var zL = rc * XL
        var qU = sqrt(1.0 + zU * zU)
        var qL = sqrt(1.0 + zL * zL)
        var dAs = c_log1p(((zU - zL) + c * dX2 / (qU + qL)) / (zL + qL))
        var dX2S = dX2 * SU + XL * XL * dS
        var dX2IS = dX2 / SU + XL * XL * dIS
        return (
            ((y2 - 1.0) / (c * y2) - 2.0) * dAs / (y * rc)
            - (y2 - 1.0) / (c * y2 * y) * dX2S
            - dS / y
            + 0.5 * (1.0 + b) / y * dIS
            - dX2IS / (y2 * y)
        )

    def TD2(
        self, gm: Float64, x: Float64, x1: Float64, xcm: Float64
    ) -> Float64:
        """This is T of eq. 149."""
        var y2 = x * x1
        var y = sqrt(y2)
        var q = xcm / y
        var h = (gm - x - 1.0) * (gm - x + 1.0) * q * q
        var b = (x * x + gm * (x1 - x)) / y2
        var A = sqrt(max(1.0 + h, 0.0))
        var a0 = self.A0(h)
        var t = (
            q * q * q * (y2 - 1.0) * self.A_A0_h(h, a0, A)
            - A / (xcm * y)
            - 2.0 * q * a0
        )
        # A = 0 at gm = x and xcm = sqrt(x x1), where this term jumps between
        # its two sides. The code takes their mean, 0.
        if A > 0.0:
            t += 0.5 * q * (1.0 - 2.0 * q * q + b) / A
        return t

    def A0(self, h: Float64) -> Float64:
        """This is A0 of eq. 126."""
        if h > 0.0:
            var r = sqrt(h)
            return c_asinh(r) / r
        elif h < 0.0:
            var r = sqrt(-h)
            return c_asin(min(r, 1.0)) / r
        return 1.0

    def A_A0_h(self, h: Float64, a0: Float64, A: Float64) -> Float64:
        """Where the difference A0 - A cancels, the Taylor series gives
        (A0 - A) / h."""
        if abs(h) < 0.3:
            var s = 0.0
            var k = 29
            while k >= 0:
                s = s * h + global_constant[_A0_A_SERIES]()[k]
                k -= 1
            return s
        return (a0 - A) / h
