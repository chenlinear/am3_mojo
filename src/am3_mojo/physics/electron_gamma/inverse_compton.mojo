"""Comp follows AM3's InverseCompton.cc, the inverse Compton of the electrons
and positrons. HadIC follows AM3's HadronicInverseCompton.cc, that of the
protons, the charged pions and the muons."""

from std.builtin.globals import global_constant
from std.math import floor, sqrt
from std.memory import bitcast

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
    P_photons,
    P_photons_on_had_grid,
    P_pion_minus,
    P_pion_plus,
    P_protons,
    charged_charm_species,
    charm_mass,
)
from am3_mojo.utils.buffers import (
    F32Ptr,
    FPtr,
    Vec,
    VecF,
    VecI,
    add_scaled,
    fill_zero,
    nonzero_range,
    pd,
    pf,
    pi_,
    resize_zero,
    sum_into,
    zeros,
    zerosf,
    zerosi,
)
from am3_mojo.utils.constants import (
    C_LIGHT,
    MASS_E,
    MASS_K,
    MASS_MU,
    MASS_P,
    MASS_PI,
    SIGMA_T,
)
from am3_mojo.utils.count import OPS_BLOCK, OPS_KERNEL, OPS_PAIR, count_ops
from am3_mojo.utils.diagonals import DiagonalKernel
from am3_mojo.utils.float32 import (
    Pieces,
    largest,
    power_of_2,
    times_pow2,
    to_f32,
)
from am3_mojo.utils.libm import c_exp, c_expm1, c_log
from am3_mojo.utils.linalg import least_squares
from am3_mojo.utils.parallel import parallel_run, parallel_tasks
from am3_mojo.utils.specfun import gauss_legendre, polylog, split_panels

# The rows of a row block and the output bins of a block give 4 x 8 sums. They
# fill 16 NEON registers, so no addition waits for the one before it.
comptime KB = 8
comptime RB = 4
comptime Bins = SIMD[DType.float64, KB]
comptime Pair = SIMD[DType.float64, 2]
comptime HAD_ROWS = 16
comptime HAD_GROUP = 64
comptime HAD_TOP = 58
comptime LANE = SIMD[DType.int64, KB](0, 1, 2, 3, 4, 5, 6, 7)
comptime LANE32 = SIMD[DType.int32, KB](0, 1, 2, 3, 4, 5, 6, 7)
comptime Bins32 = SIMD[DType.float32, KB]
comptime U_TOP = 50
comptime N_IN_TOP = 50
comptime TAB_TOP = 0
# From this many rows d below the electron's energy on, K = eps1 / gamma is
# below 8e-4, and the terms that the running sums drop (K^3) are below 1e-9.
comptime N_HIGH = 72
comptime N_ROWB = N_HIGH // RB
# The last two rows hold the end of the photon spectrum at
# K = 1 - 1 / (1 + 2 L). They need N_TOP functions of L, not N_FAR, from bin
# TOP_GAP above their own on, for an error of 2e-11.
comptime N_FAR = 4
comptime N_TOP = 12
comptime TOP_GAP = 16
comptime FAR_TOL = 1e-11
comptime EX_TOL = 1e-10
comptime N_D = 10
comptime N_KT = 9
comptime N_EDGE = 3
comptime LOG_Q = -1.3862943611198906
# The rows d < d1 are sums of products of a function of k, one of j and one
# of i. The functions of j fall as g^-b = e^(-b j dl), with b up to 6
# (_row_power), and those of k grow with k. On the widest grids, the first
# fell below the range of Float64 and the second rose above it, so that the
# photons were not finite. So from the electron bin SCALE_ROW on (1.2e23 eV),
# the functions and the sums of bin j carry the factor 2^(b s(j)), with
# s(j) = floor(j dl / ln 2) (row_scale). The functions of k carry
# 2^(-b s(j)) for the first electron j of their bin. The factors are powers of
# 2, so they keep the rounding. Below SCALE_ROW, the functions of j stay above
# e^-240 and those of k below e^620 on every grid. They need no factors there,
# so the usual grids give the same bits as without them.
comptime SCALE_ROW = 400
comptime LN2 = 0.6931471805599453
comptime MIN_NORMAL = 2.2250738585072014e-308
# With 5 integrated bins below the kinematic maximum, the point values below
# them keep the energy of a scattering to 8e-4.
comptime NTOP = 5
# The values are the Taylor coefficients of kn(L), the cross section of the
# photon loss: kn(L) = (2 / L^2) int_0^L x sigma_KN(x) dx / sigma_T =
# 1 - 4L/3 + 13L^2/5 - ... They are correctly rounded from their exact fractions
# 2 c_k / (k + 2), with c_k the coefficients of sigma_KN(x) / sigma_T. Below
# L = 0.3, the series gives kn to rounding.
comptime KN_SERIES: Array[Float64, 72] = [
    1.0,
    -1.3333333333333333,
    2.6,
    -5.32,
    10.895238095238096,
    -22.20408163265306,
    45.04761904761905,
    -91.08148148148148,
    183.69939393939393,
    -369.8247933884297,
    743.5337995337995,
    -1493.3693998309384,
    2997.0888540031397,
    -6011.367619047619,
    12051.576470588236,
    -24151.9907727797,
    48387.37575966059,
    -96918.2433979686,
    194085.11037593984,
    -388603.7570810142,
    777967.9285457626,
    -1557276.8159477573,
    3116930.151884058,
    -6238091.547569231,
    12483748.836397108,
    -24981079.637136526,
    49986632.14199703,
    -100017514.25282827,
    200115298.155165,
    -400376650.216025,
    801019813.9120234,
    -1602527265.18749,
    3205949030.105496,
    -6413542840.791228,
    12830116948.374203,
    -25665832466.142067,
    51342026342.72081,
    -102703266134.4176,
    205442226280.66702,
    -410950880505.3558,
    822025593941.0894,
    -1644282404081.527,
    3288997188767.114,
    -6578804127727.582,
    13159126863638.273,
    -26321105565086.48,
    52647573595064.12,
    -105305243024562.39,
    210629515969794.66,
    -421294943049805.4,
    842657728155627.5,
    -1685443757224017.8,
    3371130401460213.5,
    -6742721066662018.0,
    1.3486315149150464e16,
    -2.697428773170333e16,
    5.395172491641926e16,
    -1.079094395510622e17,
    2.1583027996262826e17,
    -4.3168227779442464e17,
    8.634059588022181e17,
    -1.7268909085976433e18,
    3.4539326298247286e18,
    -6.908153400505044e18,
    1.38168576972067e19,
    -2.7634769353437802e19,
    5.527155641479652e19,
    -1.1054697797155719e20,
    2.2110136456583895e20,
    -4.422169382459945e20,
    8.844611440949115e20,
    -1.768974644682941e21,
]


struct ICKernel2D(Copyable, Movable):
    """On AM3's logarithmic grids, every cross-section branch is
    (1/gamma_j^2)(1/eps_i) * Phi(L, K) with L = 2 gamma eps and K = eps1/gamma.
    Phi(L, K) is then a function of s = i + j and d = k - j only (outgoing
    photon k, electron j, target photon i). Most of phi(d, s) has closed forms
    in which d and s separate. So running sums over the targets or over the
    electrons replace the sums over i and j.

    In the rows d < d1, the outgoing photon has less than 8e-4 of the energy of
    the electron. There, phi is Thomson's function F of t = d - s plus, from
    L = 1e-3 (s >= s_th) on, a first- and a second-order term in K. All three
    are sums of products of a function of k, one of j and one of i. So the sums
    over i and j are products of running sums (_ic_electron_sums). On the
    widest grids, these functions carry powers of 2 that cancel in the
    products, so that they stay within the range of Float64 (SCALE_ROW). The
    limits of i depend on j only next to the kinematic maximum (t <= tm).
    There, the sum of F over the targets is a function of k - 2j
    (_ic_edge_table).

    In the N_HIGH rows above, the table keeps the values next to the kinematic
    maximum (near). Beyond them, at lower t, a row is a sum of N_FAR functions
    of L, or of N_TOP in the last two rows. The running sums of the targets
    (_suffix_sums) times the coefficients `far` give this part.

    The rows are fits to the entries of AM3's kernel, or closed forms, and they
    agree with them to 2.4e-10 (sep_worst). The kernel stores the entries that
    deviate from the others of their (d, s) by more than EX_TOL as exceptions
    per k. On the default grids, 2,487 of the 49.5 million entries of the 520
    matrices of the emitted bins are exceptions. All are on the i == k diagonal,
    where round-off decides whether AM3 includes an entry. With
    set_verbosity_level(True), init_kernels() prints the number of table values
    and of exceptions, and sep_worst, in the row of the e+- kernels."""

    var built: Bool
    var npho: Int
    var nl: Int
    var ipho: Int
    var inmax: Int
    var outmin: Int
    var ns: Int
    var d0: Int
    var nd: Int
    var d1: Int
    var w: Vec
    var u: Vec
    var ihi: VecI
    var ex_start: VecI
    var ex_j: VecI
    var ex_i: VecI
    var ex_v: Vec
    var dl: Float64
    var s_th: Int
    var tm: Int
    var x0: Int
    var sep_worst: Float64
    var tlo: Int
    var fth: Vec
    var tab_f: Float64
    var rows: VecF
    var near: VecF
    var near_off: VecI
    var near_first: Int
    var near_reach: Int
    var t0: VecI
    var t1: VecI
    var far: Vec
    var jc: VecI
    var dc: VecI
    var corner: Vec
    var ct1: Int
    var a_lo: Int
    var a_hi: Int
    var a_base: Int
    var loc_off: VecI
    var cj: Vec
    var xi: Vec
    var kt: Vec
    var kv: Vec
    var ez: Vec

    def __init__(out self):
        self.built = False
        self.npho = 0
        self.nl = 0
        self.ipho = 0
        self.inmax = 0
        self.outmin = 0
        self.ns = 0
        self.d0 = 0
        self.nd = 0
        self.d1 = 0
        self.w = Vec()
        self.u = Vec()
        self.ihi = VecI()
        self.ex_start = VecI()
        self.ex_j = VecI()
        self.ex_i = VecI()
        self.ex_v = Vec()
        self.dl = 0.0
        self.s_th = 0
        self.tm = 0
        self.x0 = 0
        self.sep_worst = 0.0
        self.tlo = 0
        self.fth = Vec()
        self.tab_f = 1.0
        self.rows = VecF()
        self.near = VecF()
        self.near_off = VecI()
        self.near_first = 0
        self.near_reach = 0
        self.t0 = VecI()
        self.t1 = VecI()
        self.far = Vec()
        self.jc = VecI()
        self.dc = VecI()
        self.corner = Vec()
        self.ct1 = 0
        self.a_lo = 0
        self.a_hi = 0
        self.a_base = 0
        self.loc_off = VecI()
        self.cj = Vec()
        self.xi = Vec()
        self.kt = Vec()
        self.kv = Vec()
        self.ez = Vec()

    def n_blocks(self) -> Int:
        return (self.npho - self.outmin + KB - 1) // KB

    def target_blocks(self) -> Int:
        return max(0, (self.inmax - self.outmin + KB - 1) // KB)

    def row_scale(self, j: Int) -> Int:
        if j < SCALE_ROW:
            return 0
        return Int(Float64(j) * self.dl / LN2)


struct ICJob(Movable):
    var K: Pointer[ICKernel2D, MutUntrackedOrigin]
    var U: FPtr
    var U32: Pointer[Pieces, MutUntrackedOrigin]
    var N32: Pointer[Pieces, MutUntrackedOrigin]
    var S: FPtr
    var Sl: FPtr
    var H: FPtr
    var hs: Int
    var P: FPtr
    var N: FPtr
    var ldn: Int
    var D: FPtr
    var ldd: Int
    var QV: FPtr
    var ldq: Int
    var outs: Array[FPtr, N_LEP_IN]
    var ins: Array[FPtr, N_LEP_IN]
    var n: Int
    var f_out: Float64
    var egrid_pho: FPtr
    var elo: Int
    var ehi: Int
    var ulo: Int
    var uhi: Int
    var bu: Int

    def __init__(
        out self,
        K: Pointer[ICKernel2D, MutUntrackedOrigin],
        U: FPtr,
        U32: Pointer[Pieces, MutUntrackedOrigin],
        N32: Pointer[Pieces, MutUntrackedOrigin],
        S: FPtr,
        Sl: FPtr,
        H: FPtr,
        hs: Int,
        P: FPtr,
        N: FPtr,
        ldn: Int,
        D: FPtr,
        ldd: Int,
        QV: FPtr,
        ldq: Int,
        outs: Array[FPtr, N_LEP_IN],
        ins: Array[FPtr, N_LEP_IN],
        n: Int,
        f_out: Float64,
        egrid_pho: FPtr,
        elo: Int,
        ehi: Int,
        ulo: Int,
        uhi: Int,
        bu: Int,
    ):
        self.K = K
        self.U = U
        self.U32 = U32
        self.N32 = N32
        self.S = S
        self.Sl = Sl
        self.H = H
        self.hs = hs
        self.P = P
        self.N = N
        self.ldn = ldn
        self.D = D
        self.ldd = ldd
        self.QV = QV
        self.ldq = ldq
        self.outs = outs.copy()
        self.ins = ins.copy()
        self.n = n
        self.f_out = f_out
        self.egrid_pho = egrid_pho
        self.elo = elo
        self.ehi = ehi
        self.ulo = ulo
        self.uhi = uhi
        self.bu = bu


def _edge_f(f: Int) -> Int:
    return [0, 2, 3, 4][f]


def _row_power(f: Int) -> Int:
    return [0, 0, 2, 2, 4, 3, 4, 3, 6, 5][f]


def _rescaled[f: Int](v: Pair, d: Int) -> Pair:
    comptime b0 = _row_power(f)
    comptime b1 = _row_power(f + 1)
    return Pair(times_pow2(v[0], b0 * d), times_pow2(v[1], b1 * d))


def _scaled_exp(x: Float64, n: Int) -> Float64:
    var v = c_exp(x)
    if n == 0:
        return v
    if v >= MIN_NORMAL:
        return times_pow2(v, n)
    return c_exp(x + Float64(n) * LN2)


def _far_p(f: Int) -> Int:
    return [0, 1, 1, 2, 0, 1, 2, 2, 3, 3, 3, 4][f]


def _far_q(f: Int) -> Int:
    return [0, 0, 1, 0, 1, 2, 1, 2, 0, 1, 2, 0][f]


def _step_bin(q: Int) -> Int:
    return [0, 3, 9, 24][q]


def _far_index(p: Int, q: Int) -> Int:
    for f in range(N_TOP):
        if _far_p(f) == p and _far_q(f) == q:
            return f
    return -1


def _far_functions(ns: Int, dl: Float64) -> Vec:
    var G = zeros(N_TOP * 2 * ns)
    for f in range(N_TOP):
        var p = Float64(_far_p(f))
        var q = _far_q(f)
        for x in range(2 * ns):
            var m = Float64(x - ns) * dl
            var v = c_exp(-p * m)
            for _ in range(q):
                v *= m
            G[f * 2 * ns + x] = v
    return G^


def _far_value(G: Vec, ns: Int, c: Vec, x: Int) -> Float64:
    var v = 0.0
    for f in range(len(c)):
        v += c[f] * G[f * 2 * ns + ns + x]
    return v


def _fit_row(G: Vec, ns: Int, y: FPtr, lo: Int, hi: Int, nf: Int) -> Vec:
    var n = hi - lo
    var A = zeros((nf + 1) * n)
    for x in range(n):
        var v = y[unsafe_offset=lo + x]
        if v == 0.0:
            continue
        for f in range(nf):
            A[f * n + x] = G[f * 2 * ns + ns + x] / v
        A[nf * n + x] = 1.0
    return least_squares(A, n, nf)


def _next_bin_weights(G: Vec, ns: Int) -> Vec:
    """A shift of L0 only mixes the far functions of a row. So they give its
    value at one bin as a fixed sum of those at N_FAR higher bins."""
    var A = zeros((N_FAR + 1) * N_FAR)
    for f in range(N_FAR):
        for q in range(N_FAR):
            A[q * N_FAR + f] = G[f * 2 * ns + ns + _step_bin(q)]
        A[N_FAR * N_FAR + f] = G[f * 2 * ns + ns - 1]
    return least_squares(A, N_FAR, N_FAR)


def _suffix_sums[
    NF: Int
](U: FPtr, dl: Float64, top: Int, lo: Int, S: FPtr, ld: Int, za: Int):
    """Each sum adds terms of one sign."""
    for z in range(max(0, za - top + 1)):
        comptime for f in range(NF):
            S[unsafe_offset=f * ld + z] = 0.0
    var r = Array[Float64, 5](fill=1.0)
    for p in range(1, 5):
        r[p] = c_exp(-Float64(p) * dl)
    var s = Array[Float64, NF](fill=0.0)
    var a = min(top - 1, za)
    count_ops(OPS_BLOCK, max(0, a + 1 - lo) * NF)
    while a >= lo:
        var u = U[unsafe_offset=a]
        var o = Array[Float64, NF](fill=0.0)
        comptime for f in range(NF):
            comptime p = _far_p(f)
            comptime q = _far_q(f)
            comptime f0 = _far_index(p, 0)
            comptime f1 = _far_index(p, 1)
            comptime if q == 0:
                o[f] = s[f].fma(r[p], u)
            elif q == 1:
                o[f] = s[f].fma(r[p], r[p] * dl * s[f0])
            else:
                o[f] = s[f].fma(r[p], r[p] * dl * (2.0 * s[f1] + dl * s[f0]))
        comptime for f in range(NF):
            s[f] = o[f]
            S[unsafe_offset=f * ld + za - a] = o[f]
        a -= 1


def _q_f(q: Int) -> Int:
    """The sums v[1] of Q also hold the functions 4 and 5 of j, which fall as
    fast as 6 and 7."""
    return [4, 6, 8, 2][q]


def _ic_electron_sums(ref J: ICJob, m: Int):
    """The part Q[k] of output bin k takes the targets i below
    x = min(k, uhi, x0 - k), whose electrons start at s_th - i. So one pass
    over x serves the bins k = x and k = x0 - x."""
    ref K = J.K[]
    var src = J.ins[m]
    var N = J.N.unsafe_offset(m * J.ldn)
    for j in range(K.nl):
        N[unsafe_offset=j] = K.w[j] * src[unsafe_offset=j]
    J.N32.unsafe_offset(m)[].fill(N, K.nl, N_HIGH + KB - 1, N_IN_TOP)
    var D = J.D.unsafe_offset((m * J.ldd + KB) * N_D)
    for x in range(J.ehi * N_D, (K.nl + 2 * KB) * N_D):
        D[unsafe_offset=x] = 0.0
    var c = pd(K.cj)
    var acc = Array[Pair, N_D // 2](fill=Pair(0.0))
    count_ops(OPS_KERNEL, J.ehi * N_D)
    var j = J.ehi - 1
    var sa = K.row_scale(j)
    while j >= 0:
        var s = K.row_scale(j)
        if s != sa:
            comptime for f in range(N_D // 2):
                acc[f] = _rescaled[2 * f](acc[f], s - sa)
            sa = s
        var v = Pair(N[unsafe_offset=j])
        comptime for f in range(N_D // 2):
            acc[f] = (
                c.unsafe_offset(j * N_D + 2 * f)
                .unsafe_load[width=2]()
                .fma(v, acc[f])
            )
            D.unsafe_offset(j * N_D + 2 * f).unsafe_store(acc[f])
        j -= 1
    for j2 in range(-KB, 0):
        comptime for f in range(N_D // 2):
            D.unsafe_offset(j2 * N_D + 2 * f).unsafe_store(acc[f])

    var Q = J.QV.unsafe_offset(m * J.ldq)
    for k in range(J.ldq):
        Q[unsafe_offset=k] = 0.0
    var kv = pd(K.kv)
    var xi = pd(K.xi)
    # The functions of bin k carry the factors of its first electron,
    # row k - d1 + 1, so the sums v take these factors first.
    var v = Array[Pair, 4](fill=Pair(0.0))
    var sv = 0

    @inline(.always)
    def at_scale(s: Int) {imm} -> Array[Pair, 4]:
        var w = v.copy()
        if s != sv:
            comptime for q in range(4):
                w[q] = _rescaled[_q_f(q)](v[q], s - sv)
        return w^

    @inline(.always)
    def part(k: Int) {imm}:
        if k >= K.outmin and k < K.npho:
            var w = at_scale(K.row_scale(k - K.d1 + 1))
            var p = kv.unsafe_offset(k * KB)
            var s = w[0] * p.unsafe_load[width=2]()
            comptime for q in range(1, 4):
                s = w[q].fma(p.unsafe_offset(2 * q).unsafe_load[width=2](), s)
            Q[unsafe_offset=k] = s.reduce_add()

    var top = min(J.uhi, K.x0 // 2)
    count_ops(OPS_KERNEL, max(0, top - J.ulo) * (10 + 2 * KB))
    for x in range(J.ulo, top):
        # The rows of the targets below x lie above s_th - x, and that of x is
        # s_th - x.
        var s = K.row_scale(K.s_th - x)
        if s != sv:
            v = at_scale(s)
            sv = s
        part(x)
        part(K.x0 - x)
        var u = J.U[unsafe_offset=x]
        var u1 = u * xi[unsafe_offset=x]
        var ui = u * xi[unsafe_offset=K.inmax + x]
        var u2 = u * xi[unsafe_offset=2 * K.inmax + x]
        var p = D.unsafe_offset(min(max(K.s_th - x, 0), K.nl) * N_D)
        var p4 = p.unsafe_offset(4).unsafe_load[width=2]()
        v[0] = p4.fma(Pair(u1), v[0])
        v[1] = (
            p.unsafe_offset(6)
            .unsafe_load[width=2]()
            .fma(Pair(2.0 * u1), p4.fma(Pair(ui), v[1]))
        )
        v[2] = p.unsafe_offset(8).unsafe_load[width=2]().fma(Pair(u2), v[2])
        v[3] = p.unsafe_offset(2).unsafe_load[width=2]().fma(Pair(u), v[3])
    if top >= J.ulo:
        for k in range(top, K.x0 - top + 1):
            part(k)


def _ic_edge_table(ref J: ICJob, task: Int):
    """Each task takes a band of m, with about the same number of terms as the
    others."""
    ref K = J.K[]
    var mlo = max(0, J.ulo + K.tm - KB + 2)
    var mtop = J.uhi + K.tm
    if mtop <= mlo:
        return
    var cut = Array[Int, 2](fill=mlo)
    for e in range(2):
        var f = 1.0 - sqrt(1.0 - Float64(task + e) / N_EDGE)
        cut[e] += KB * Int(f * Float64(mtop - mlo + KB) / KB)
    if task == N_EDGE - 1:
        cut[1] = mtop + KB
    var F = pd(K.fth).unsafe_offset(-K.tlo)
    var c0 = J.ulo
    for b in range(J.bu + 1):
        var c1 = max(J.ulo, min(K.outmin + b * KB, J.uhi))
        var h = J.H.unsafe_offset(b * J.hs)
        var prev = J.H.unsafe_offset((b - 1) * J.hs)
        var m = cut[0]
        var end = min(cut[1], c1 + K.tm + KB)
        while m < end:
            var acc = Array[Bins, RB](fill=Bins(0.0))
            if b > 0 and m < c0 + K.tm:
                acc[0] = prev.unsafe_offset(m).unsafe_load[width=KB]()
            var i = max(c0, m - K.tm)
            count_ops(OPS_KERNEL, max(0, c1 - i) * KB)
            while i + RB <= c1:
                comptime for q in range(RB):
                    acc[q] = (
                        F.unsafe_offset(m - i - q)
                        .unsafe_load[width=KB]()
                        .fma(Bins(J.U[unsafe_offset=i + q]), acc[q])
                    )
                i += RB
            while i < c1:
                acc[0] = (
                    F.unsafe_offset(m - i)
                    .unsafe_load[width=KB]()
                    .fma(Bins(J.U[unsafe_offset=i]), acc[0])
                )
                i += 1
            h.unsafe_offset(m).unsafe_store(
                (acc[0] + acc[1]) + (acc[2] + acc[3])
            )
            m += KB
        c0 = c1


def _ic_target_sums(ref J: ICJob):
    ref K = J.K[]
    var na = K.a_hi - K.a_lo
    # The far part of a row adds the targets above the near part to its sum.
    J.U32[].fill(
        J.U.unsafe_offset(K.a_lo),
        na,
        K.near_reach,
        U_TOP,
        reverse=True,
        all_before=True,
    )
    _suffix_sums[N_TOP](J.U, K.dl, J.uhi, K.a_lo, J.S, na, K.a_hi - 1)
    var xi = pd(K.xi)
    var p = Array[Float64, N_FAR](fill=0.0)
    var i = J.ulo
    for b in range(J.bu + 1):
        var c = min(K.outmin + b * KB, J.uhi)
        while i < c:
            var u = J.U[unsafe_offset=i]
            p[0] += u
            p[1] += u * xi[unsafe_offset=i]
            p[2] += u * xi[unsafe_offset=K.inmax + i]
            p[3] += u * xi[unsafe_offset=2 * K.inmax + i]
            i += 1
        comptime for f in range(N_FAR):
            J.P[unsafe_offset=b * N_FAR + f] = p[f]


def ic_sums_work(job: Pointer[ICJob, MutUntrackedOrigin], task: Int):
    ref J = job[]
    if task == 0:
        _ic_target_sums(J)
    elif task <= N_EDGE:
        _ic_edge_table(J, task - 1)
    else:
        _ic_electron_sums(J, task - 1 - N_EDGE)


def _ic_edge_sums[
    n: Int
](
    ref J: ICJob,
    h: FPtr,
    k0: Int,
    jl: Int,
    ja: Int,
    jb: Int,
    first: Int,
    mut q: Array[Bins, N_LEP_IN],
):
    """The lanes start at the electron bins jl, jl + 1, ..., so the first bins j
    reach only some of them."""
    comptime U = max(1, RB // n)
    var acc = Array[Bins, n * U](fill=Bins(0.0))
    var N = J.N.unsafe_offset(first * J.ldn)
    # From two inputs on, the sums share each entry.
    count_ops(OPS_BLOCK if n > 1 else OPS_KERNEL, max(0, jb - ja) * KB * n)
    var j = ja
    while j < min(jb, jl + KB - 1):
        var v = LANE.le(SIMD[DType.int64, KB](j - jl)).select(
            h.unsafe_offset(k0 - 2 * j).unsafe_load[width=KB](), Bins(0.0)
        )
        comptime for m in range(n):
            acc[m * U] = v.fma(Bins(N[unsafe_offset=m * J.ldn + j]), acc[m * U])
        j += 1
    while j + U <= jb:
        comptime for u in range(U):
            var v = h.unsafe_offset(k0 - 2 * (j + u)).unsafe_load[width=KB]()
            comptime for m in range(n):
                acc[m * U + u] = v.fma(
                    Bins(N[unsafe_offset=m * J.ldn + j + u]), acc[m * U + u]
                )
        j += U
    while j < jb:
        var v = h.unsafe_offset(k0 - 2 * j).unsafe_load[width=KB]()
        comptime for m in range(n):
            acc[m * U] = v.fma(Bins(N[unsafe_offset=m * J.ldn + j]), acc[m * U])
        j += 1
    comptime for m in range(n):
        var s = acc[m * U]
        comptime for u in range(1, U):
            s += acc[m * U + u]
        q[first + m] += s


def _ic_low_rows(
    ref J: ICJob,
    k0: Int,
    b: Int,
    S: FPtr,
    ld: Int,
    za: Int,
    mut q: Array[Bins, N_LEP_IN],
):
    ref K = J.K[]
    var jl = k0 - K.d1 + 1
    if jl >= J.ehi:
        return
    var hb = min(b, J.bu)
    var c0 = min(k0, J.uhi)
    var T = pd(K.kt).unsafe_offset(k0)
    var ldt = len(K.kt) // N_KT

    @inline(.always)
    def kt(f: Int) {imm} -> Bins:
        return T.unsafe_offset(f * ldt).unsafe_load[width=KB]()

    var g = 4.0 * K.dl
    var cd = Array[Bins, N_D](fill=Bins(0.0))
    var cf = Array[Bins, N_FAR](fill=Bins(0.0))
    var j1 = 0
    if c0 > J.ulo:
        j1 = max(0, (k0 + KB - K.tm - J.ulo) // 2)
        var P = J.P.unsafe_offset(hb * N_FAR)
        var t0 = kt(0)
        var t2 = kt(2)
        # The bins whose first electron lies below j1 take the sums from j1
        # on, and so the factors of row j1. With those of their own row, a
        # function of k times the low targets can overflow.
        var s1 = K.row_scale(j1)
        if s1 > 0:
            comptime b0 = _row_power(_edge_f(1))
            comptime b2 = _row_power(_edge_f(3))
            for x in range(min(j1 - jl, KB)):
                var d = s1 - K.row_scale(jl + x)
                t0[x] = times_pow2(t0[x], -b0 * d)
                t2[x] = times_pow2(t2[x], -b2 * d)
        var p1 = t0 * P[unsafe_offset=1]
        cf[0] = Bins(0.75 * P[unsafe_offset=0])
        cf[1] = kt(1) * p1 - t0 * (0.5 * g * P[unsafe_offset=2])
        cf[2] = -g * p1
        cf[3] = -t2 * P[unsafe_offset=3]
        if j1 <= jl:
            comptime for f in range(N_FAR):
                comptime e = _edge_f(f)
                cd[e] = cf[f]
    if J.uhi > k0:
        var xi = pd(K.xi)
        var s = Array[Float64, N_FAR](fill=0.0)
        var p = Array[Bins, N_FAR](fill=Bins(0.0))
        for x in range(KB - 1):
            var i = k0 + x
            if i < J.uhi:
                var u = J.U[unsafe_offset=i]
                s[0] += u
                s[1] += u * xi[unsafe_offset=i]
                s[2] += u * xi[unsafe_offset=K.inmax + i]
                s[3] += u * xi[unsafe_offset=2 * K.inmax + i]
            comptime for f in range(N_FAR):
                p[f][x + 1] = s[f]
        var p1 = kt(0) * p[1]
        cd[0] += 0.75 * p[0]
        cd[2] += kt(1) * p1 - kt(0) * (0.5 * g) * p[2]
        cd[3] -= g * p1
        cd[4] -= kt(2) * p[3]
    var m0 = 2 * k0 - K.x0
    if m0 + 2 * KB - 2 > 0:
        var s = Array[Bins, N_FAR](fill=Bins(0.0))
        var at = za - K.x0 + k0
        if k0 >= J.uhi or m0 + KB - 1 > 0:
            comptime for f in range(N_FAR):
                s[f] = S.unsafe_offset(f * ld + at).unsafe_load[width=KB]()
        if J.uhi > k0:
            var e = pd(K.ez).unsafe_offset(2 * KB)
            for y in range(min(KB - 1, J.uhi - k0)):
                var mv = LANE + SIMD[DType.int64, KB](m0 + y)
                var on = LANE.gt(SIMD[DType.int64, KB](y)) & mv.ge(
                    SIMD[DType.int64, KB](0)
                )
                var z = e.unsafe_offset(m0 + y).unsafe_load[width=KB]()
                var u = on.select(Bins(J.U[unsafe_offset=k0 + y]), Bins(0.0))
                var uz = u * z
                s[0] += u
                s[1] += uz
                s[2] += uz * (mv.cast[DType.float64]() * K.dl)
                s[3] += uz * z
        var l2 = kt(4) * s[1] - 2.0 * s[2]
        cd[2] += kt(6) * s[0]
        cd[4] += kt(7) * (0.5 * s[1] + l2)
        cd[5] = kt(3) * l2
        cd[6] = -g * kt(7) * s[1]
        cd[7] = -g * kt(3) * s[1]
        cd[8] = -kt(8) * s[3]
        cd[9] = -kt(5) * s[3]
    if c0 > J.ulo:
        var h = J.H.unsafe_offset(hb * J.hs)
        var ja = max(max(jl, J.elo), (k0 - c0 - K.tm + 2) // 2)
        var jb = min(j1, J.ehi)
        if jb > ja:
            var m = 0
            while m < J.n:
                var r = J.n - m
                if r >= 4:
                    _ic_edge_sums[4](J, h, k0, jl, ja, jb, m, q)
                    m += 4
                elif r == 3:
                    _ic_edge_sums[3](J, h, k0, jl, ja, jb, m, q)
                    m += 3
                elif r == 2:
                    _ic_edge_sums[2](J, h, k0, jl, ja, jb, m, q)
                    m += 2
                else:
                    _ic_edge_sums[1](J, h, k0, jl, ja, jb, m, q)
                    m += 1
    var C = Array[Float64, N_D * KB](fill=0.0)
    comptime for f in range(N_D):
        comptime for x in range(KB):
            C[x * N_D + f] = cd[f][x]
    var pc = Pointer(to=C[0]).unsafe_origin_cast[MutUntrackedOrigin]()
    var at = max(jl, -KB)
    var split = c0 > J.ulo and j1 > jl
    count_ops(OPS_PAIR, J.n * KB * N_D)
    count_ops(OPS_KERNEL, J.n * KB * N_FAR if split else 0)
    for m in range(J.n):
        var D = J.D.unsafe_offset((m * J.ldd + KB) * N_D)
        var p = D.unsafe_offset(at * N_D)
        var a = J.QV.unsafe_offset(m * J.ldq + k0).unsafe_load[width=KB]()
        comptime for x in range(KB):
            var s = Pair(0.0)
            comptime for f in range(N_D // 2):
                s = (
                    p.unsafe_offset(x * N_D + 2 * f)
                    .unsafe_load[width=2]()
                    .fma(
                        pc.unsafe_offset(x * N_D + 2 * f).unsafe_load[
                            width=2
                        ](),
                        s,
                    )
                )
            a[x] += s.reduce_add()
        if split:
            comptime for f in range(N_FAR):
                comptime e = _edge_f(f)
                var v = Bins(D[unsafe_offset=min(j1, K.nl) * N_D + e])
                for x in range(j1 - jl, KB):
                    v[x] = p[unsafe_offset=x * N_D + e]
                a = v.fma(cf[f], a)
        q[m] += a
    _ = C^


def _ic_corner(ref J: ICJob, k0: Int, mut q: Array[Bins, N_LEP_IN]):
    """In the first electron bins of the rows d >= d1, below the limit jc of
    their block, the targets end at i = k - 1 or ihi[j] before the far part of
    a row starts."""
    ref K = J.K[]
    comptime LD = N_HIGH + 2 * KB
    var C = pd(K.corner)
    var jtop = K.jc[N_ROWB - 1]
    for j in range(max(J.elo, k0 - K.ipho), min(jtop, J.ehi)):
        var d = k0 - j
        var first = K.dc[j]
        if d + KB - 1 < first:
            break
        var p = C.unsafe_offset(2 * (jtop - 1 - j) * LD + d - K.d1 + KB)
        var i0 = k0 - 1
        var nt = K.ct1 + 2 * j
        var acc = Array[Bins, RB](fill=Bins(0.0))
        var t = 0
        if K.ihi[j] >= min(k0 + KB - 1, K.inmax):
            count_ops(OPS_PAIR, (nt + RB - 1) // RB * RB * KB)
            while t < nt:
                comptime for r in range(RB):
                    acc[r] = (
                        p.unsafe_offset((t + r) * LD)
                        .unsafe_load[width=KB]()
                        .fma(
                            J.U.unsafe_offset(i0 - t - r).unsafe_load[
                                width=KB
                            ](),
                            acc[r],
                        )
                    )
                t += RB
        else:
            count_ops(OPS_PAIR, nt * KB)
            var last = SIMD[DType.int64, KB](K.ihi[j])
            while t < nt:
                var on = (LANE + SIMD[DType.int64, KB](i0 - t)).lt(last)
                var u = J.U.unsafe_offset(i0 - t).unsafe_load[width=KB]()
                acc[0] = (
                    p.unsafe_offset(t * LD)
                    .unsafe_load[width=KB]()
                    .fma(on.select(u, Bins(0.0)), acc[0])
                )
                t += 1
        var s = (acc[0] + acc[1]) + (acc[2] + acc[3])
        s = LANE.ge(SIMD[DType.int64, KB](first - d)).select(s, Bins(0.0))
        for m in range(J.n):
            q[m] = s.fma(Bins(J.N[unsafe_offset=m * J.ldn + j]), q[m])


def _ic_high_rows(
    ref J: ICJob,
    k0: Int,
    S: FPtr,
    ld: Int,
    za: Int,
    mut q: Array[Bins, N_LEP_IN],
):
    """At the output bin k, the entry of the row d at t belongs to the target
    i = 2d - k - t. So the rows r of a block share the targets of equal
    y = t - 2r. The first and the last vectors of targets serve only some of the
    rows.

    The terms of the far functions cancel each other up to a factor of 70, so
    their sums are in Float64. All other sums are in Float32. Each of these has
    two parts, so that it has few terms."""
    ref K = J.K[]
    var targets: F32Ptr
    var f_u: Float64
    targets, f_u = J.U32[].at(K.a_hi - 1 + K.near_first + k0)
    var f_a = K.tab_f * f_u
    var electrons = Array[F32Ptr, N_LEP_IN](uninitialized=True)
    var f_n = Array[Float64, N_LEP_IN](uninitialized=True)
    for m in range(J.n):
        electrons[m], f_n[m] = J.N32.unsafe_offset(m)[].at(
            k0 - K.d1 - N_HIGH + 1
        )
    var ny = max(min(KB - 1, J.uhi - k0), 0)
    var own = Array[Float32, KB](fill=0.0)
    for y2 in range(ny):
        own[y2] = Float32(f_u * J.U[unsafe_offset=k0 + y2])
    var to = Array[Bins32, 2 * N_LEP_IN](fill=0.0)
    for rb in range(N_ROWB):
        var d = K.d1 + rb * RB
        var jc = K.jc[rb]
        if k0 + KB - 1 - d < max(jc, J.elo):
            break
        if k0 - d - RB + 1 >= J.ehi:
            continue
        var t0 = K.t0[rb]
        var t1 = K.t1[rb]
        var g = Array[Bins, RB](fill=0.0)
        var f = pd(K.far).unsafe_offset(rb * RB * N_TOP)
        var s = S.unsafe_offset(za - 2 * d + t0 - 1 + k0)
        count_ops(OPS_KERNEL, RB * N_FAR * KB)
        comptime for x in range(N_FAR):
            comptime for r in range(RB):
                g[r] = (
                    s.unsafe_offset(x * ld - 2 * r)
                    .unsafe_load[width=KB]()
                    .fma(Bins(f[unsafe_offset=r * N_TOP + x]), g[r])
                )
        if rb == N_ROWB - 1:
            count_ops(OPS_KERNEL, 2 * (N_TOP - N_FAR) * KB)
            comptime for x in range(N_FAR, N_TOP):
                comptime for r in range(RB - 2, RB):
                    g[r] = (
                        s.unsafe_offset(x * ld - 2 * r)
                        .unsafe_load[width=KB]()
                        .fma(Bins(f[unsafe_offset=r * N_TOP + x]), g[r])
                    )
        var a = Array[Bins32, 2 * RB](fill=0.0)
        comptime for r in range(RB):
            a[r] = (f_a * g[r]).cast[DType.float32]()
        var c = pf(K.near).unsafe_offset(K.near_off[rb])
        var u = targets.unsafe_offset(t0 - 2 * d - 2 * RB + 2 - K.near_first)
        count_ops(OPS_BLOCK, (t1 - t0 + 1) * RB * KB // 2)
        comptime for y in range(2 * RB - 2):
            var v = u.unsafe_offset(y).unsafe_load[width=KB]()
            var w = c.unsafe_offset(y * RB).unsafe_load[width=RB]()
            comptime for r in range(RB - 1 - y // 2, RB):
                comptime e = (y & 1) * RB + r
                a[e] = v.fma(Bins32(w[r]), a[e])
        var y = 2 * RB - 2
        var end = t1 - t0 + 1
        while y < end:
            var v = u.unsafe_offset(y).unsafe_load[width=KB]()
            var w = c.unsafe_offset(y * RB).unsafe_load[width=RB]()
            comptime for r in range(RB):
                a[r] = v.fma(Bins32(w[r]), a[r])
            y += 1
            if y == end:
                break
            v = u.unsafe_offset(y).unsafe_load[width=KB]()
            w = c.unsafe_offset(y * RB).unsafe_load[width=RB]()
            comptime for r in range(RB):
                a[RB + r] = v.fma(Bins32(w[r]), a[RB + r])
            y += 1
        comptime for x in range(2 * RB - 2):
            var v = u.unsafe_offset(y + x).unsafe_load[width=KB]()
            var w = c.unsafe_offset((y + x) * RB).unsafe_load[width=RB]()
            comptime for r in range((2 * RB - 3 - x) // 2 + 1):
                comptime e = (x & 1) * RB + r
                a[e] = v.fma(Bins32(w[r]), a[e])
        comptime for r in range(RB):
            a[r] += a[RB + r]
        if ny > 0:
            var w = K.ns + 3 * KB
            var tab = pf(K.rows).unsafe_offset(rb * RB * w + KB + 2 * k0 - d)
            count_ops(OPS_KERNEL, ny * RB * KB // 2)
            for y2 in range(ny):
                var v = LANE32.gt(SIMD[DType.int32, KB](y2)).select(
                    Bins32(own[y2]), Bins32(0.0)
                )
                comptime for r in range(RB):
                    a[r] = (
                        tab.unsafe_offset(r * w - r + y2)
                        .unsafe_load[width=KB]()
                        .fma(v, a[r])
                    )
        if k0 - d - RB + 1 < jc:
            comptime for r in range(RB):
                a[r] = LANE32.ge(SIMD[DType.int32, KB](jc - k0 + d + r)).select(
                    a[r], Bins32(0.0)
                )
        count_ops(OPS_KERNEL, RB * KB * J.n // 2)
        for m in range(J.n):
            var N = electrons[m].unsafe_offset(K.d1 + N_HIGH - 1 - d)
            var sum = a[0] * N.unsafe_load[width=KB]()
            comptime for r in range(1, RB):
                sum = N.unsafe_offset(-r).unsafe_load[width=KB]().fma(a[r], sum)
            to[(rb & 1) * N_LEP_IN + m] += sum
    for m in range(J.n):
        q[m] += (to[m] + to[N_LEP_IN + m]).cast[DType.float64]() / (
            f_a * f_n[m]
        )


@inline(.never)
def _ic_exceptions[
    n: Int
](ref J: ICJob, k: Int, l: Int, mut q: Array[Bins, N_LEP_IN]):
    ref K = J.K[]
    var s = Array[Float64, n](fill=0.0)
    var ej = pi_(K.ex_j)
    var ei = pi_(K.ex_i)
    var ev = pd(K.ex_v)
    count_ops(OPS_PAIR, (K.ex_start[k + 1] - K.ex_start[k]) * (n + 1))
    for x in range(K.ex_start[k], K.ex_start[k + 1]):
        var N = J.N.unsafe_offset(ej[unsafe_offset=x])
        var r = ev[unsafe_offset=x] * J.U[unsafe_offset=ei[unsafe_offset=x]]
        comptime for m in range(n):
            s[m] = N[unsafe_offset=m * J.ldn].fma(r, s[m])
    comptime for m in range(n):
        q[m][l] += s[m]


def ic_emission_work(job: Pointer[ICJob, MutUntrackedOrigin], b: Int):
    comptime assert N_LEP_IN <= 12, "the code below has a case for each input"
    ref J = job[]
    ref K = J.K[]
    var k0 = K.outmin + b * KB
    var q = Array[Bins, N_LEP_IN](fill=Bins(0.0))
    var S = J.S
    var ld = K.a_hi - K.a_lo
    var za = K.a_hi - 1
    if k0 < J.uhi:
        ld = K.loc_off[b + 1] - K.loc_off[b]
        za = k0 + 2 * KB - 1
        S = J.Sl.unsafe_offset(K.loc_off[b] * N_TOP)
        if k0 + KB - 1 - (K.ipho - RB + 1) >= K.jc[N_ROWB - 1]:
            _suffix_sums[N_TOP](J.U, K.dl, k0, za + 1 - ld, S, ld, za)
        elif ld > 0:
            _suffix_sums[N_FAR](J.U, K.dl, k0, za + 1 - ld, S, ld, za)
    _ic_low_rows(J, k0, b, S, ld, za, q)
    _ic_corner(J, k0, q)
    _ic_high_rows(J, k0, S, ld, za, q)
    for l in range(min(KB, K.npho - k0)):
        var k = k0 + l
        if K.ex_start[k + 1] > K.ex_start[k]:
            # The branches size the block of the inputs at compile time.
            comptime for n in range(1, N_LEP_IN + 1):
                if J.n == n:
                    _ic_exceptions[n](J, k, l, q)
        var pref = J.f_out * J.egrid_pho[unsafe_offset=k]
        for m in range(J.n):
            J.outs[m][unsafe_offset=k] = q[m][l] * pref


struct ICColumn(Copyable, Movable):
    """The code computes the energies and limits of a column as AM3's kernel
    does, so the entries keep that rounding."""

    var g: Float64
    var e: Float64
    var L: Float64
    var kappa_max: Float64
    var kappa_min: Float64
    var th: Bool
    var kt: Int
    var kb: Int
    var zeroed: Bool

    def __init__(out self, dat: AM3Arrays, i: Int, j: Int):
        self.g = dat.egrid_lep[j]
        self.e = dat.egrid_pho[i]
        self.L = 2.0 * self.e * self.g
        self.kappa_max = 2.0 * self.L / (1.0 + 2.0 * self.L)
        self.kappa_min = 0.5 * self.L / self.g / self.g
        self.th = self.L < 0.001
        self.zeroed = self.L > 2.0 * self.g * self.g - 0.5
        # kt, the bin above the kinematic maximum, is where AM3's loop down from
        # j + ipho stops. The ratios egrid_pho[k] / g rise with k, so a guess
        # from the logarithm and a few steps find it.
        self.kt = j + dat.ind_min_energy_pho
        if (
            self.kt > 0
            and dat.egrid_pho[self.kt - 1] / self.g >= self.kappa_max
        ):
            var m = self.kt - 1 + Int(floor(c_log(self.kappa_max) / dat.dlnE))
            m = min(max(m, -1), self.kt - 1)
            while m >= 0 and dat.egrid_pho[m] / self.g >= self.kappa_max:
                m -= 1
            while (
                m + 1 < self.kt
                and dat.egrid_pho[m + 1] / self.g < self.kappa_max
            ):
                m += 1
            self.kt = m + 1
        self.kb = self.kt - NTOP

    def point(self, C: Comp, dat: AM3Arrays, k: Int) -> Float64:
        var kappa = dat.egrid_pho[k] / self.g
        if self.kappa_min < kappa and kappa < self.kappa_max:
            if self.th:
                return C.s_diff_th(self.e, dat.egrid_pho[k], self.g)
            return C.s_diff_full(self.e, dat.egrid_pho[k], self.g)
        return 0.0

    def near_branch(self, dat: AM3Arrays, j: Int) -> Bool:
        """A column of the same s can take another branch, because its energies
        round differently (by a few ulps). This happens at the Thomson limit, or
        with the kinematic maximum at a photon grid point."""
        var tol = 1e-9
        if abs(self.L - 0.001) <= tol * 0.001:
            return True
        var r = tol * self.kappa_max
        if (
            self.kt > 0
            and abs(dat.egrid_pho[self.kt - 1] / self.g - self.kappa_max) <= r
        ):
            return True
        return (
            self.kt < j + dat.ind_min_energy_pho
            and abs(dat.egrid_pho[self.kt] / self.g - self.kappa_max) <= r
        )


struct ICInitJob(Movable):
    var C: Pointer[Comp, MutUntrackedOrigin]
    var dat: Pointer[AM3Arrays, MutUntrackedOrigin]
    var K: Pointer[ICKernel2D, MutUntrackedOrigin]
    var phi: FPtr
    var seen: Pointer[Bool, MutUntrackedOrigin]
    var j_lo: VecI
    var risky: List[Bool]
    var risky_s: VecI
    var ex_key: List[VecI]
    var ex_v: List[Vec]

    def __init__(
        out self,
        C: Pointer[Comp, MutUntrackedOrigin],
        dat: Pointer[AM3Arrays, MutUntrackedOrigin],
        K: Pointer[ICKernel2D, MutUntrackedOrigin],
        phi: FPtr,
        seen: Pointer[Bool, MutUntrackedOrigin],
        var j_lo: VecI,
        var risky: List[Bool],
        var risky_s: VecI,
        nt: Int,
    ):
        self.C = C
        self.dat = dat
        self.K = K
        self.phi = phi
        self.seen = seen
        self.j_lo = j_lo^
        self.risky = risky^
        self.risky_s = risky_s^
        self.ex_key = List[VecI](length=nt, fill=VecI())
        self.ex_v = List[Vec](length=nt, fill=Vec())

    def lowest_bin(self, d: Int, s: Int) -> Int:
        return max(self.j_lo[s], max(self.K[].outmin - d, (s - d + 3) // 2))

    def set_entry(self, k: Int, i: Int, j: Int, v: Float64):
        """A regular entry can be zero (above the kinematic maximum), so `seen`
        marks the (d, s) that have one."""
        ref K = self.K[]
        var d = k - j
        if (
            i > k - 2
            or i >= min(K.ihi[j], K.inmax)
            or d > K.ipho
            or k < K.outmin
            or k >= K.npho
        ):
            return
        var x = (d - K.d0) * K.ns + i + j
        self.seen[unsafe_offset=x] = True
        if v != 0.0 and self.phi[unsafe_offset=x] == 0.0:
            self.phi[unsafe_offset=x] = v / (K.w[j] * K.u[i])


@inline(.always)
def _ic_exception(
    mut keys: VecI, mut vals: Vec, key: Int, orig: Float64, pred: Float64
):
    var diff = orig - pred
    if abs(diff) > EX_TOL * max(abs(orig), abs(pred)):
        keys.append(key)
        vals.append(diff)


def ic_table_work(job: Pointer[ICInitJob, MutUntrackedOrigin], t: Int, nt: Int):
    ref J = job[]
    ref K = J.K[]
    ref dat = J.dat[]
    ref C = J.C[]
    var col = zeros(K.npho)
    var ks = VecI()
    var j = t
    while j < K.nl:
        for i in range(min(K.inmax, K.ihi[j])):
            var s = i + j
            if J.risky[s]:
                continue
            if j == J.j_lo[s]:
                C.column(dat, i, j, K.outmin, True, col, ks)
                for k in ks:
                    J.set_entry(k, i, j, col[k])
                continue
            for m in range(3):
                var k = K.outmin if m == 0 else i + 1 + m
                var d = k - j
                if (
                    k < K.outmin
                    or k >= K.npho
                    or d > K.ipho
                    or J.lowest_bin(d, s) != j
                ):
                    continue
                J.set_entry(k, i, j, C.entry(dat, i, j, K.outmin, k, col))
        j += nt


def ic_risky_work(job: Pointer[ICInitJob, MutUntrackedOrigin], r: Int):
    """Near a branch, the first column with a value sets each entry of s. The
    order is that of the electron bins, as in AM3's kernel."""
    ref J = job[]
    ref K = J.K[]
    var s = J.risky_s[r]
    if J.j_lo[s] < 0:
        return
    var col = zeros(K.npho)
    var ks = VecI()
    for j in range(J.j_lo[s], min(s, K.nl - 1) + 1):
        J.C[].column(J.dat[], s - j, j, K.outmin, True, col, ks)
        for k in ks:
            J.set_entry(k, s - j, j, col[k])


def ic_exceptions_work(
    job: Pointer[ICInitJob, MutUntrackedOrigin], t: Int, nt: Int
):
    ref J = job[]
    ref K = J.K[]
    ref dat = J.dat[]
    var col = zeros(K.npho)
    var ks = VecI()
    var j = t
    while j < K.nl:
        for i in range(K.inmax):
            var s = i + j
            if i >= K.ihi[j] and not J.risky[s]:
                continue
            J.C[].column(dat, i, j, K.outmin, J.risky[s], col, ks)
            for k in ks:
                var d = k - j
                if d > K.ipho:
                    continue
                var n = min(min(k, K.ihi[j]), K.inmax)
                var pred = 0.0
                if i < n:
                    pred = (
                        K.w[j]
                        * K.u[i]
                        * J.phi[unsafe_offset=(d - K.d0) * K.ns + s]
                    )
                _ic_exception(
                    J.ex_key[t],
                    J.ex_v[t],
                    (k * K.nl + j) * K.inmax + i,
                    col[k],
                    pred,
                )
        j += nt


struct Comp(Copyable, Movable):
    var verbose: Bool
    var aficG: Vec
    var K2: ICKernel2D
    var nthreads: Int
    var KER_IC_s_tot: DiagonalKernel[3]
    var gl_x: Vec
    var gl_w: Vec
    var w_U: Vec
    var w_low: Vec
    var w_lowp: Vec
    var w_U32: Pieces
    var w_N32: List[Pieces]
    var w_S: Vec
    var w_Sl: Vec
    var w_H: Vec
    var w_P: Vec
    var w_N: Vec
    var w_D: Vec
    var w_Q: Vec

    def __init__(out self, dat: AM3Arrays, verbose: Bool):
        self.verbose = verbose
        self.aficG = Vec()
        self.K2 = ICKernel2D()
        self.nthreads = 1
        self.KER_IC_s_tot = DiagonalKernel[3]()
        self.gl_x = Vec()
        self.gl_w = Vec()
        gauss_legendre(8, self.gl_x, self.gl_w)
        self.w_U = Vec()
        self.w_U32 = Pieces()
        self.w_low = Vec()
        self.w_lowp = Vec()
        self.w_N32 = List[Pieces](length=N_LEP_IN, fill=Pieces())
        self.w_S = Vec()
        self.w_Sl = Vec()
        self.w_H = Vec()
        self.w_P = Vec()
        self.w_N = Vec()
        self.w_D = Vec()
        self.w_Q = Vec()
        self.clear_internal_arrays(dat)

    def clear_internal_arrays(mut self, dat: AM3Arrays):
        resize_zero(self.aficG, dat.nbins_pho)

    def reinitialize_empty_kernels(mut self):
        self.K2 = ICKernel2D()
        self.KER_IC_s_tot = DiagonalKernel[3]()

    def column(
        self,
        dat: AM3Arrays,
        i: Int,
        j: Int,
        outmin: Int,
        full: Bool,
        mut col: Vec,
        mut ks: VecI,
    ):
        """Without `full`, ks lists only the photon bins whose entries can
        differ from the table by more than rounding. They are at the branches of
        the kernel:
          * i = k and k - 1 (round-off decides AM3's entries at i == k, and
            other bins give the entries of the table at k - 1)
          * the lowest regular entries (i = k - 2 and k - 3, and k = outmin)
          * the top bins
          * below L = 1e-3, the bins below the kinematic maximum, where the
            spectrum vanishes
        Elsewhere, the entries of one (d, s) agree to rounding."""
        ks.clear()
        var c = ICColumn(dat, i, j)
        var npho = dat.nbins_pho
        if full:
            for k in range(outmin, npho):
                col[k] = 0.0
                ks.append(k)
            if c.zeroed:
                return
            for k in range(outmin, npho if c.th else c.kb):
                col[k] = c.point(self, dat, k)
        elif c.zeroed:
            return
        else:
            # Bin kb - 1 is one of the bins that the top bins fill.
            var top = npho if c.th else c.kb - 1
            for m in range(8 if c.th else 5):
                var k = i + m if m < 4 else (outmin if m == 4 else c.kt + m - 8)
                if k < outmin or k >= top or k in ks:
                    continue
                col[k] = c.point(self, dat, k)
                ks.append(k)
        if c.th:
            return
        for k in range(max(c.kb, 0), c.kt + 1):
            col[k] = 0.0
        if not full and c.kb - 1 >= outmin:
            col[c.kb - 1] = c.point(self, dat, c.kb - 1)
        self.add_top_bins(dat, c.g, c.e, c.kb, c.kt, outmin, pd(col))
        if not full:
            for k in range(max(c.kb - 1, outmin), c.kt + 1):
                if k not in ks:
                    ks.append(k)

    def entry(
        self, dat: AM3Arrays, i: Int, j: Int, outmin: Int, k: Int, mut col: Vec
    ) -> Float64:
        var c = ICColumn(dat, i, j)
        if c.zeroed:
            return 0.0
        if c.th or k < c.kb - 1:
            return c.point(self, dat, k)
        if k > c.kt:
            return 0.0
        for kk in range(max(c.kb, 0), c.kt + 1):
            col[kk] = 0.0
        if c.kb - 1 >= outmin:
            col[c.kb - 1] = c.point(self, dat, c.kb - 1)
        self.add_top_bins(dat, c.g, c.e, c.kb, c.kt, outmin, pd(col))
        return col[k]

    def add_top_bins(
        self,
        dat: AM3Arrays,
        g: Float64,
        e: Float64,
        kb: Int,
        kt: Int,
        outmin: Int,
        col: FPtr,
    ):
        """Below the kinematic maximum, the spectrum peaks within a bin, and the
        point values of the bins miss the peak. AM3 bug. Over a scattering,
        AM3's photons carried 0.945-1.065 times the energy that the e+- lose by
        Jones' formula for 1e-3 <= L < 10. For 10 <= L < 1e3, AM3 averaged 100
        points per bin and booked them at the bin centers, which gave up to
        1.027 times that energy. For L >= 1e3, AM3 had a two-bin approximation
        of the upper halves of the bins. It added this approximation to the
        point value of the bin below the energy of the electron. So it counted
        the upper half of that bin twice, which gave 1.035-1.096 times that
        energy. To correct this, the code integrates the photons from the upper
        edge of bin kb - 1 up to the kinematic maximum, below grid point kt. The
        maximum is 2 L gamma / (1 + 2 L), with L = 2 gamma eps. The integrand
        is eq. 2.48 of Blumenthal & Gould (1970), the kernel of the AM3 paper.
        The code splits the photons between the grid points around each, so
        that they keep their number and energy. The integral runs in t = ln q,
        where the kernel is smooth up to q = 1 and 1 - K needs no subtraction.
        The photons then carry the energy to 8e-4, and their number is that of
        the scatterings to 4e-4."""
        var L = 2.0 * g * e
        var t_min = -c_log(4.0 * g * g)
        var kappa_min = 0.5 * L / g / g
        var h = dat.dlnE
        for k in range(max(kb, 1), kt + 1):
            var Ka = dat.egrid_pho[k - 1] / g
            var Kb = dat.egrid_pho[k] / g
            var lo = Ka * c_exp(0.5 * h) if k == kb else Ka
            var ta = max(c_log(lo / ((1.0 - lo) * 2.0 * L)), t_min)
            var tb = 0.0 if k == kt else c_log(Kb / ((1.0 - Kb) * 2.0 * L))
            if tb <= ta:
                continue

            def kn(t: Float64, w: Float64) {imm} -> Tuple[Float64, Float64]:
                var q = c_exp(t)
                var gq = 2.0 * L * q
                var omq = -c_expm1(t)
                var F = (
                    2.0 * q * t
                    + (1.0 + 2.0 * q) * omq
                    + 0.5 * gq * gq * omq / (1.0 + gq)
                )
                var K = gq / (1.0 + gq)
                return (K, w * F * K / (1.0 + gq))

            # The integral runs in panels, because in the Klein-Nishina regime
            # the top bin is ln(L) long in t.
            var r: Float64
            var up: Float64
            var dn: Float64
            r, up, dn = split_panels(
                kn, ta, tb, 0.5, Ka, Kb, self.gl_x, self.gl_w
            )
            var f = 0.75 * r / (g * e * (Kb - Ka) * h)
            if k >= outmin and kappa_min < Kb:
                col[unsafe_offset=k] += f * up / dat.egrid_pho[k]
            if k - 1 >= outmin and kappa_min < Ka:
                col[unsafe_offset=k - 1] += f * dn / dat.egrid_pho[k - 1]

    def initialize_kernels(
        mut self,
        dat: AM3Arrays,
        photonLoss: Bool,
        outmin: Int,
        inmax: Int,
    ):
        self.build_factorised_kernel(dat, inmax, outmin)
        if photonLoss:
            # L = 2 E_i gamma_j depends only on i + j on the logarithmic grids.
            var npho = dat.nbins_pho
            var nl = dat.nbins_lep
            var t = zeros(npho + nl - 1)
            for m in range(npho + nl - 1):
                var j0 = max(0, m - npho + 1)
                var L = 2.0 * dat.egrid_pho[m - j0] * dat.egrid_lep[j0]
                # Below L = 1e-3, AM3 took 1 - 4L/3, which is 2.6e-6 too small
                # at 1e-3. Above, it took the closed form, which cancels and is
                # up to 1.2e-7 off near 1e-3. AM3 bug.
                if L < 0.3:
                    t[m] = self.s_tot_series(L)
                elif L <= 1000.0:
                    t[m] = self.s_tot_full(L)
                else:
                    t[m] = self.s_tot_KN(L)
            self.KER_IC_s_tot = DiagonalKernel[3](
                npho, nl, t^, dat.dlnE, smooth_below=True
            )

    def build_factorised_kernel(
        mut self, dat: AM3Arrays, inmax_in: Int, outmin: Int
    ):
        var npho = dat.nbins_pho
        var nl = dat.nbins_lep
        var inmax = min(inmax_in, npho)
        var K = ICKernel2D()
        K.npho = npho
        K.nl = nl
        K.ipho = dat.ind_min_energy_pho
        K.inmax = inmax
        K.outmin = outmin
        K.ns = inmax + nl
        K.d0 = outmin - nl
        K.nd = K.ipho - K.d0 + 1
        var phi = zeros(K.nd * K.ns)
        var seen = List[Bool](length=K.nd * K.ns, fill=False)
        K.w = zeros(nl)
        K.u = zeros(inmax)
        K.ihi = zerosi(nl)
        for j in range(nl):
            K.w[j] = 1.0 / (dat.egrid_lep[j] * dat.egrid_lep[j])
        for i in range(inmax):
            K.u[i] = 1.0 / dat.egrid_pho[i]
        for j in range(nl):
            var g = dat.egrid_lep[j]
            var n = inmax
            for i in range(inmax):
                if 2.0 * dat.egrid_pho[i] * g > 2.0 * g * g - 0.5:
                    n = i
                    break
            K.ihi[j] = n
        # phi(d, s) comes from the first regular entry (i <= k - 2, below the
        # zeroed columns) of the lowest electron bin with a value there, as in
        # AM3's kernel. The entries that differ from the table by more than
        # EX_TOL are exceptions. Only the entries next to the branches of the
        # kernel can be exceptions (Comp.column), because the others of one
        # (d, s) agree to rounding. A computation of all 49.5 million entries
        # finds the same exceptions, but it takes longer than all the rest of
        # this kernel.
        var nt = max(1, min(self.nthreads, nl))
        var j_lo = VecI(length=K.ns, fill=-1)
        for s in range(K.ns):
            var j = max(0, s - inmax + 1)
            while j <= min(s, nl - 1) and s - j >= K.ihi[j]:
                j += 1
            if j <= min(s, nl - 1):
                j_lo[s] = j
        var risky = List[Bool](length=K.ns, fill=False)
        for j in range(nl):
            var g = dat.egrid_lep[j]
            for i in range(inmax):
                var L = 2.0 * dat.egrid_pho[i] * g
                if (L > 2.0 * g * g - 0.5) != (i >= K.ihi[j]):
                    risky[i + j] = True
        var risky_s = VecI()
        for s in range(K.ns):
            if j_lo[s] >= 0 and not risky[s]:
                risky[s] = ICColumn(dat, s - j_lo[s], j_lo[s]).near_branch(
                    dat, j_lo[s]
                )
            if risky[s]:
                risky_s.append(s)
        var nr = len(risky_s)
        var job = ICInitJob(
            Pointer(to=self).unsafe_origin_cast[MutUntrackedOrigin](),
            Pointer(to=dat)
            .unsafe_mut_cast[True]()
            .unsafe_origin_cast[MutUntrackedOrigin](),
            Pointer(to=K).unsafe_origin_cast[MutUntrackedOrigin](),
            pd(phi),
            seen.unsafe_ptr()
            .unsafe_mut_cast[True]()
            .unsafe_origin_cast[MutUntrackedOrigin](),
            j_lo^,
            risky^,
            risky_s^,
            nt,
        )
        parallel_run[ic_table_work](job, nt)
        if nr > 0:
            parallel_tasks[ic_risky_work](job, nr, nt)
        self.separable_parts(dat, K, phi, seen)
        parallel_run[ic_exceptions_work](job, nt)
        # The job reaches phi and seen through untracked pointers, so they must
        # live until here. Without these lines, Mojo frees them after their last
        # use above, before the workers read phi.
        _ = phi^
        _ = seen^
        var keys = VecI()
        var vals = Vec()
        for t in range(nt):
            for e in range(len(job.ex_key[t])):
                keys.append(job.ex_key[t][e])
                vals.append(job.ex_v[t][e])
        # The sort is by k, then j, then i, because the emission adds the
        # exceptions of a bin k in this order.
        var ne = len(keys)
        var order = VecI(capacity=ne)
        for e in range(ne):
            order.append(keys[e] * ne + e)
        sort(order)
        K.ex_start = zerosi(npho + 1)
        K.ex_j = zerosi(ne)
        K.ex_i = zerosi(ne)
        K.ex_v = zeros(ne)
        for p in range(ne):
            var e = order[p] % ne
            K.ex_j[p] = (keys[e] // inmax) % nl
            K.ex_i[p] = keys[e] % inmax
            K.ex_v[p] = vals[e] / (K.w[K.ex_j[p]] * K.u[K.ex_i[p]])
            K.ex_start[keys[e] // (inmax * nl) + 1] += 1
        for k in range(npho):
            K.ex_start[k + 1] += K.ex_start[k]
        K.built = True
        # The next step sizes the work arrays for this kernel.
        self.w_S = Vec()
        self.K2 = K^

    def separable_parts(
        self,
        dat: AM3Arrays,
        mut K: ICKernel2D,
        mut phi: Vec,
        seen: List[Bool],
    ):
        """The exceptions need a value at every (d, s) that the emission uses.
        So on return, phi holds the functions below where it has no regular
        entry.

        Below L = 1e-3 (s < s_th), Thomson's cross section depends on
        R = K / L = e^(t dl) / 2 alone, so phi(d, s) is a function of t = d - s.
        Above, the point values of the full cross section are
        phi = A0(d) + A1(d) / L + A2(d) ln(L) / L + A3(d) / L^2, with the L of
        s. As K goes to 0, they go to Thomson's function."""
        var dl = dat.dlnE
        var ns = K.ns
        K.dl = dl
        K.s_th = ns
        for s in range(ns):
            if 2.0 * c_exp(Float64(s - K.ipho) * dl) >= 0.001:
                K.s_th = s
                break
        # K < Kmax(L) is R < 2 / (1 + 2L). No grid point lies between the bounds
        # of the lowest and the highest L of the Thomson branch.
        K.tm = 0
        while 0.5 * c_exp(Float64(K.tm + 1) * dl) < 2.0 / 1.002:
            K.tm += 1
        K.d1 = K.ipho + 1 - N_HIGH
        K.x0 = K.s_th + K.d1 - 1
        # _ic_edge_table reads the table from t = tm + 3 - KB - (uhi - ulo) on.
        # Where the targets span many bins, this lies below the t of the rows.
        K.tlo = min(min(K.d0, K.d1 - K.nl), K.tm + 2 - KB) - ns
        K.fth = zeros(K.inmax + K.tm + 4 * KB - K.tlo)
        var g1 = zeros(K.tm + 1 - K.tlo)
        var g2 = zeros(K.tm + 1 - K.tlo)
        for x in range(K.tm + 1 - K.tlo):
            var lq = Float64(x + K.tlo) * dl + LOG_Q
            var q = c_exp(lq)
            K.fth[x] = 0.75 * (1.0 + q * (1.0 + 2.0 * lq) - 2.0 * q * q)
            g1[x] = 0.75 * q * (3.0 + 2.0 * lq - 4.0 * q)
            g2[x] = 0.75 * (0.5 + q * (3.5 + 2.0 * lq) - 6.0 * q * q)
        for dd in range(max(0, min(K.d1 - K.d0, K.nd))):
            var Kd = c_exp(Float64(K.d0 + dd - K.ipho) * dl)
            for s in range(ns):
                var t = K.d0 + dd - s
                if t > K.tm:
                    continue
                var v = K.fth[t - K.tlo]
                if s >= K.s_th:
                    v += Kd * (g1[t - K.tlo] + Kd * g2[t - K.tlo])
                var x = dd * ns + s
                if not seen[x]:
                    phi[x] = v
                elif v != 0.0:
                    K.sep_worst = max(K.sep_worst, abs(phi[x] / v - 1.0))
        self._fit_high_rows(K, phi)
        self._set_up_sums(K)

    def _fit_high_rows(self, mut K: ICKernel2D, mut phi: Vec):
        var ns = K.ns
        var dl = K.dl
        var w = ns + 3 * KB
        var rows = zeros(N_HIGH * w)
        K.far = zeros(N_HIGH * N_TOP)
        K.t0 = zerosi(N_ROWB)
        K.t1 = zerosi(N_ROWB)
        K.near_off = zerosi(N_ROWB + 1)
        var G = _far_functions(ns, dl)
        var next = _next_bin_weights(G, ns)
        # The values of empty rows leave the limits of their block to the
        # others.
        var first = VecI(length=N_HIGH, fill=2 * ns)
        var end = zerosi(N_HIGH)
        var start = VecI(length=N_HIGH, fill=-ns)
        for r in range(N_HIGH):
            var dd = K.d1 + r - K.d0
            if dd < 0:
                continue
            var y = pd(phi).unsafe_offset(dd * ns)
            var lo: Int
            lo, end[r] = nonzero_range(y, ns)
            if end[r] == 0:
                continue
            first[r] = lo
            start[r] = ns + RB
            if K.d1 + r >= K.ipho - 1:
                if K.d1 + r + TOP_GAP + 2 * N_TOP <= end[r]:
                    start[r] = K.d1 + r + TOP_GAP
                continue
            # From L = 2e on, every bin up to ipho - 2 is below the kinematic
            # maximum.
            var s = K.ipho + 10
            if s + _step_bin(N_FAR - 1) >= end[r]:
                continue
            while s > max(lo, K.s_th):
                var v = 0.0
                for q in range(N_FAR):
                    v += next[q] * y[unsafe_offset=s + _step_bin(q)]
                if abs(v - y[unsafe_offset=s - 1]) > FAR_TOL * abs(v):
                    break
                s -= 1
            start[r] = s
        var jc = 0
        for j in range(K.nl):
            if K.ihi[j] < min(K.ipho + j, K.inmax):
                jc = j + 1
        K.jc = zerosi(N_ROWB)
        K.ct1 = 0
        K.a_base = K.x0
        K.a_hi = K.inmax
        var near_lo = K.ns
        var near_hi = -2 * K.ns
        for b in range(N_ROWB):
            var tc = K.d1 + N_HIGH
            var t1 = -ns
            for r in range(b * RB, b * RB + RB):
                tc = min(tc, K.d1 + r - start[r])
                t1 = max(t1, K.d1 + r - first[r])
            t1 = max(t1, tc + 2 * RB - 2)
            K.t0[b] = tc + 1
            K.t1[b] = t1
            K.near_off[b + 1] = K.near_off[b] + (t1 - tc + 2 * RB - 2) * RB
            K.ct1 = max(K.ct1, t1)
            # From jc on, the targets of a near part end below k and ihi[j],
            # and the far part starts below the first bin of the output block.
            # ihi[j] matters only where it is below d + j.
            var low = 0
            for j in range(jc):
                if K.ihi[j] < K.d1 + b * RB + RB - 1 + j:
                    low = j + 1
            K.jc[b] = max(low, (KB - tc) // 2)
            if b > 0:
                K.jc[b] = max(K.jc[b], K.jc[b - 1])
            var d = K.d1 + b * RB
            K.a_base = min(K.a_base, 2 * d - tc)
            K.a_hi = max(K.a_hi, d - tc)
            near_lo = min(near_lo, K.t0[b] - 2 * d - 2 * RB + 2)
            near_hi = max(near_hi, t1 - 2 * d + KB)
        K.near_first = near_lo
        K.near_reach = near_hi - near_lo
        var near = zeros(K.near_off[N_ROWB])
        for b in range(N_ROWB):
            for r in range(RB):
                var row = b * RB + r
                var d = K.d1 + row
                if d < K.d0:
                    continue
                var y = pd(phi).unsafe_offset((d - K.d0) * ns)
                var s0 = d - K.t0[b] + 1
                var nf = N_TOP if d >= K.ipho - 1 else N_FAR
                # In a block of empty rows, s0 is negative. Without this test,
                # the fit of an empty row reads and writes the entries before
                # it.
                if end[row] > 0 and s0 + 2 * nf <= end[row]:
                    var c = _fit_row(G, ns, y, s0, end[row], nf)
                    for s in range(s0, ns):
                        var v = _far_value(G, ns, c, s - s0)
                        if y[unsafe_offset=s] != 0.0:
                            K.sep_worst = max(
                                K.sep_worst, abs(v / y[unsafe_offset=s] - 1.0)
                            )
                        else:
                            y[unsafe_offset=s] = v
                    for f in range(nf):
                        K.far[row * N_TOP + f] = c[f]
                for s in range(ns):
                    rows[row * w + KB + s] = y[unsafe_offset=s]
                for t in range(K.t0[b], K.t1[b] + 1):
                    if d - t >= 0 and d - t < ns:
                        near[
                            K.near_off[b]
                            + (t - 2 * r - K.t0[b] + 2 * RB - 2) * RB
                            + r
                        ] = y[unsafe_offset=d - t]
        K.tab_f = power_of_2(largest(pd(rows), len(rows)), TAB_TOP)
        K.rows = zerosf(len(rows))
        to_f32(K.tab_f, pd(rows), len(rows), pf(K.rows))
        K.near = zerosf(len(near))
        to_f32(K.tab_f, pd(near), len(near), pf(K.near))
        _ = rows^
        _ = near^
        var ld = N_HIGH + 2 * KB
        var jtop = K.jc[N_ROWB - 1]
        K.dc = VecI(length=jtop, fill=K.d1 + N_HIGH)
        for j in range(jtop):
            for b in range(N_ROWB - 1, -1, -1):
                if K.jc[b] > j:
                    K.dc[j] = K.d1 + b * RB
        var tc0 = 1 - 2 * (jtop - 1)
        K.corner = zeros((K.ct1 - tc0 + 1 + RB) * ld)
        for row in range(N_HIGH):
            var d = K.d1 + row
            for t in range(tc0, K.ct1 + 1):
                if d >= K.d0 and d - t >= 0 and d - t < ns:
                    K.corner[(t - tc0) * ld + KB + row] = phi[
                        (d - K.d0) * ns + d - t
                    ]

    def _set_up_sums(self, mut K: ICKernel2D):
        var dl = K.dl
        K.a_lo = min(
            min(K.d1, 0) - K.nl - 64, min(K.a_base, 0) - K.inmax - 4 * KB
        )
        # Where the target limit is low, two readers reach beyond these bounds,
        # where the sums and the targets are 0. _ic_low_rows reads the sums from
        # a = x0 - k0 down, and x0 lies above all targets where every electron
        # scatters every target in the Thomson branch. _ic_corner reads the
        # targets from k0 - ct1 - 2 jtop - RB + 3 to k0 + KB - 2, for k0 up to
        # ipho + jtop - 1.
        var jtop = K.jc[N_ROWB - 1]
        K.a_lo = min(K.a_lo, K.outmin - K.ct1 - 2 * jtop - 2 * KB)
        K.a_hi = max(K.a_hi, max(K.x0 // 2 + KB + 1, K.ipho + jtop))
        K.a_hi += 6 * KB
        var nb = K.target_blocks()
        K.loc_off = zerosi(nb + 1)
        for b in range(nb):
            var k0 = K.outmin + b * KB
            var lo = K.a_base - k0 - KB + 1
            K.loc_off[b + 1] = K.loc_off[b] + max(0, k0 + 2 * KB - lo)
            if lo >= k0:
                K.loc_off[b + 1] = K.loc_off[b]
        K.cj = zeros(N_D * K.nl)
        for j in range(K.nl):
            var x = -dl * Float64(j)
            var s = K.row_scale(j)
            var y2 = _scaled_exp(2.0 * x, 2 * s)
            var y3 = _scaled_exp(3.0 * x, 3 * s)
            var y4 = _scaled_exp(4.0 * x, 4 * s)
            var p = j * N_D
            K.cj[p] = 1.0
            K.cj[p + 2] = y2
            K.cj[p + 3] = Float64(j) * y2
            K.cj[p + 4] = y4
            K.cj[p + 5] = y3
            K.cj[p + 6] = Float64(j) * y4
            K.cj[p + 7] = Float64(j) * y3
            K.cj[p + 8] = _scaled_exp(6.0 * x, 6 * s)
            K.cj[p + 9] = _scaled_exp(5.0 * x, 5 * s)
        K.xi = zeros(3 * K.inmax)
        for i in range(K.inmax):
            var x = c_exp(-dl * Float64(i))
            K.xi[i] = x
            K.xi[K.inmax + i] = Float64(i) * x
            K.xi[2 * K.inmax + i] = c_exp(-2.0 * dl * Float64(i))
        K.ez = zeros(2 * K.inmax + 6 * KB + max(0, -K.x0))
        for m in range(len(K.ez)):
            K.ez[m] = c_exp(-dl * Float64(m - 2 * KB))
        var nk = K.npho + KB
        K.kt = zeros(N_KT * nk)
        K.kv = zeros(nk * KB)
        for k in range(nk):
            var lk = LOG_Q + dl * Float64(k)
            var la = LOG_Q + dl * Float64(2 * k - K.x0)
            var el = c_exp(lk)
            var kap = c_exp(dl * Float64(k - K.ipho))
            var qa = c_exp(la)
            # In the products, e^lk, kap and qa go with g^-2, g^-1 and g^-2 of
            # the electrons. So they take the factors of the first electron
            # of bin k: 2^(-2s), 2^(-s) and 2^(-2s).
            var s = K.row_scale(k - K.d1 + 1)
            if s > 0:
                el = times_pow2(el, -2 * s)
                kap = times_pow2(kap, -s)
                qa = times_pow2(qa, -2 * s)
            var e = 0.75 * el
            K.kt[k] = e
            K.kt[nk + k] = 1.0 + 2.0 * lk
            K.kt[2 * nk + k] = 2.0 * e * el
            K.kt[3 * nk + k] = 0.75 * kap * qa
            K.kt[4 * nk + k] = 3.0 + 2.0 * la
            K.kt[5 * nk + k] = 3.0 * kap * qa * qa
            K.kt[6 * nk + k] = 0.375 * kap * kap
            K.kt[7 * nk + k] = 0.75 * kap * kap * qa
            K.kt[8 * nk + k] = 4.5 * kap * kap * qa * qa
            var p = k * KB
            K.kv[p] = kap * kap * e * (3.5 + 2.0 * lk)
            K.kv[p + 1] = kap * e * (3.0 + 2.0 * lk)
            K.kv[p + 2] = -2.0 * dl * kap * kap * e
            K.kv[p + 3] = -2.0 * dl * kap * e
            K.kv[p + 4] = -6.0 * kap * kap * e * el
            K.kv[p + 5] = -4.0 * kap * e * el
            K.kv[p + 6] = 0.375 * kap * kap

    def Calc_IC_Phot_Rad(
        mut self,
        dat: AM3Arrays,
        outs: Array[FPtr, N_LEP_IN],
        ins: Array[FPtr, N_LEP_IN],
        only_first: Bool,
        from_bin: Int = 0,
    ):
        """The kernel covers only the emitted photon bins from the minimum of
        the optimization limits of the last initialize_kernels. It covers the
        target photon bins up to the maximum of these limits. The e+- below
        from_bin emit nothing here, because the exact kernel of the slow e+-
        (SlowCompton) takes them."""
        if self.verbose:
            print(" Calculate IC Photon Emission term")
        var N_calc = 1 if only_first else N_LEP_IN
        var npho = dat.nbins_pho
        var nl = dat.nbins_lep
        for m in range(N_calc):
            var p = outs[m]
            for i in range(npho):
                p[unsafe_offset=i] = 0.0
        if not self.K2.built:
            return
        ref K = self.K2
        var inmax = K.inmax
        var na = K.a_hi - K.a_lo
        resize_zero(self.w_U, na)
        var ulo = inmax
        var uhi = 0
        for i in range(inmax):
            var U = dat.n[P_photons][i] * K.u[i]
            self.w_U[i - K.a_lo] = U
            if U != 0.0:
                ulo = min(ulo, i)
                uhi = i + 1
        # Electron bins where every input spectrum is zero add nothing. The code
        # leaves out the inputs that are zero everywhere, because their outputs
        # stay zero.
        var elo = nl
        var ehi = 0
        var src = ins.copy()
        if from_bin > 0:
            # Copies keep the densities of the caller.
            resize_zero(self.w_low, N_LEP_IN * nl)
            for m in range(N_calc):
                var d = pd(self.w_low).unsafe_offset(m * nl)
                var p = ins[m]
                for i in range(from_bin, nl):
                    d[unsafe_offset=i] = p[unsafe_offset=i]
                src[m] = d
        var ins_nz = ins.copy()
        var outs_nz = outs.copy()
        var n_in = 0
        for m in range(N_calc):
            var lo: Int
            var hi: Int
            lo, hi = nonzero_range(src[m], nl)
            if hi > lo:
                elo = min(elo, lo)
                ehi = max(ehi, hi)
                ins_nz[n_in] = src[m]
                outs_nz[n_in] = outs[m]
                n_in += 1
        if ehi <= elo or uhi <= ulo:
            return
        var nt = K.target_blocks()
        var hs = inmax + K.tm + 4 * KB
        var ldn = nl + 4 * KB
        var ldd = nl + 3 * KB
        var ldq = npho + KB
        if len(self.w_S) != N_TOP * na:
            self.w_S = zeros(N_TOP * na)
            self.w_H = zeros((nt + 1) * hs)
            self.w_P = zeros((nt + 1) * N_FAR)
            self.w_Sl = zeros(N_TOP * K.loc_off[nt])
            self.w_N = zeros(N_LEP_IN * ldn)
            self.w_D = zeros(N_LEP_IN * N_D * ldd)
            self.w_Q = zeros(N_LEP_IN * ldq)
        var job = ICJob(
            Pointer(to=self.K2).unsafe_origin_cast[MutUntrackedOrigin](),
            pd(self.w_U).unsafe_offset(-K.a_lo),
            Pointer(to=self.w_U32).unsafe_origin_cast[MutUntrackedOrigin](),
            Pointer(to=self.w_N32[0]).unsafe_origin_cast[MutUntrackedOrigin](),
            pd(self.w_S),
            pd(self.w_Sl),
            pd(self.w_H),
            hs,
            pd(self.w_P),
            pd(self.w_N).unsafe_offset(2 * KB),
            ldn,
            pd(self.w_D),
            ldd,
            pd(self.w_Q),
            ldq,
            outs_nz,
            ins_nz,
            n_in,
            dat.dlnE * dat.dlnE,
            pd(dat.egrid_pho),
            elo,
            ehi,
            ulo,
            uhi,
            min(nt, max(0, (uhi - K.outmin + KB - 1) // KB)),
        )
        parallel_tasks[ic_sums_work](job, 1 + N_EDGE + n_in, self.nthreads)
        parallel_tasks[ic_emission_work](job, K.n_blocks(), self.nthreads)

    def s_diff_th(self, e: Float64, z: Float64, g: Float64) -> Float64:
        var L = 2.0 * g * e
        var K = z / g
        var R = K / L
        var a1 = (R - 2.0) * (R + 1.0)
        var a2 = -2.0 * R * c_log(0.5 * R)
        var a3 = -0.75 / g / L
        var Kmax = 2.0 * L / (1.0 + 2.0 * L)
        if K < Kmax:
            return a3 * (a1 + a2)
        return 0.0

    def s_diff_full(self, e: Float64, z: Float64, g: Float64) -> Float64:
        var L = 2.0 * g * e
        var K = z / g
        var K_ = 1.0 - K
        var R = K / L
        var a1 = (R - 2.0 + 2.0 * K) * (R + 1.0 + 0.5 * K * K - K)
        var a2 = -2.0 * K_ * R * c_log(0.5 * R / K_)
        var a3 = -0.75 / g / L / K_ / K_
        var Kmax = 2.0 * L / (1.0 + 2.0 * L)
        if K < Kmax:
            return a3 * (a1 + a2)
        return 0.0

    def Calc_IC_Phot_Loss(mut self, dat: AM3Arrays, from_bin: Int = 0):
        """The e+- below from_bin scatter no photons here, because the exact
        kernel of the slow e+- (SlowCompton) takes them."""
        if self.verbose:
            print(" Calculate IC photon loss")
        if self.KER_IC_s_tot.rows == 0:
            fill_zero(self.aficG)
            return
        if from_bin <= 0:
            self.KER_IC_s_tot.apply(
                pd(dat.n[P_pairs]), dat.dlnE, pd(self.aficG)
            )
            return
        var nl = dat.nbins_lep
        resize_zero(self.w_lowp, nl)
        for i in range(from_bin, nl):
            self.w_lowp[i] = dat.n[P_pairs][i]
        self.KER_IC_s_tot.apply(pd(self.w_lowp), dat.dlnE, pd(self.aficG))

    def s_tot_series(self, L: Float64) -> Float64:
        var s = 0.0
        var k = 71
        while k >= 0:
            s = s * L + global_constant[KN_SERIES]()[k]
            k -= 1
        return s

    def s_tot_full(self, L: Float64) -> Float64:
        var a1 = -2.0 * L * (4.0 + 9.0 * L + L * L)
        var a2 = (
            (4.0 + L) * (1.0 + 2.0 * L) * (1.0 + 2.0 * L) * c_log(1.0 + 2.0 * L)
        )
        var a3 = 4.0 * L * (1.0 + 2.0 * L) * polylog(-2.0 * L)
        var a4 = 0.375 / L / L / L / (1.0 + 2.0 * L)
        return a4 * (a1 + a2 + a3)

    def s_tot_KN(self, L: Float64) -> Float64:
        return 0.75 * (c_log(2.0 * L) - 0.5) / L


struct HadIC(Copyable, Movable):
    var verbose: Bool
    var epsilonPIC: Vec
    var epsilonPiIC: Vec
    var epsilonMuIC: Vec
    var epsilonKIC: Vec
    var deltaE_p: VecI
    var jmax_p: VecI
    var deltaE_pi: VecI
    var jmax_pi: VecI
    var deltaE_mu: VecI
    var jmax_mu: VecI
    var deltaE_K: VecI
    var jmax_K: VecI
    # The charged charm hadrons D+-, Ds+-, Lambda_c+ and anti-Lambda_c- need
    # one set of steps per mass.
    var epsilonCIC: Vec
    var deltaE_C: List[VecI]
    var jmax_C: List[VecI]

    def __init__(out self, dat: AM3Arrays, verbose: Bool):
        self.verbose = verbose
        self.epsilonPIC = Vec()
        self.epsilonPiIC = Vec()
        self.epsilonMuIC = Vec()
        self.epsilonKIC = Vec()
        self.deltaE_p = VecI()
        self.jmax_p = VecI()
        self.deltaE_pi = VecI()
        self.jmax_pi = VecI()
        self.deltaE_mu = VecI()
        self.jmax_mu = VecI()
        self.deltaE_K = VecI()
        self.jmax_K = VecI()
        self.epsilonCIC = Vec()
        self.deltaE_C = [VecI(), VecI(), VecI()]
        self.jmax_C = [VecI(), VecI(), VecI()]
        self.clear_internal_arrays(dat)
        self.reinitialize_empty_kernels(dat)

    def clear_internal_arrays(mut self, dat: AM3Arrays):
        resize_zero(self.epsilonPIC, dat.nbins_pho)
        resize_zero(self.epsilonPiIC, dat.nbins_pho)
        resize_zero(self.epsilonMuIC, dat.nbins_pho)
        resize_zero(self.epsilonKIC, dat.nbins_pho)
        resize_zero(self.epsilonCIC, dat.nbins_pho)

    def reinitialize_empty_kernels(mut self, dat: AM3Arrays):
        self.deltaE_p = zerosi(dat.nbins_pho)
        self.jmax_p = VecI(length=dat.nbins_pho, fill=dat.nbins_pho)
        self.deltaE_pi = zerosi(dat.nbins_pho)
        self.jmax_pi = VecI(length=dat.nbins_pho, fill=dat.nbins_pho)
        self.deltaE_mu = zerosi(dat.nbins_pho)
        self.jmax_mu = VecI(length=dat.nbins_pho, fill=dat.nbins_pho)
        self.deltaE_K = zerosi(dat.nbins_pho)
        self.jmax_K = VecI(length=dat.nbins_pho, fill=dat.nbins_pho)
        for k in range(3):
            self.deltaE_C[k] = zerosi(dat.nbins_pho)
            self.jmax_C[k] = VecI(length=dat.nbins_pho, fill=dat.nbins_pho)

    @staticmethod
    def _steps(dat: AM3Arrays, mass: Float64, mut dE: VecI, mut jmax: VecI):
        for i in range(dat.nbins_had):
            var g = c_exp(Float64(i) * dat.dlnE) / mass
            var d = Int(c_log(g * g) / dat.dlnE)
            dE[i] = d
            var jmax1 = (
                Int(c_log(0.5 * mass / g) / dat.dlnE)
                + dat.ind_min_energy_pho_hadgrid
            )
            jmax[i] = dat.nbins_pho if (jmax1 + d) > dat.nbins_pho else (
                jmax1 + d
            )

    def initialize_kernels(mut self, dat: AM3Arrays):
        HadIC._steps(dat, MASS_P, self.deltaE_p, self.jmax_p)
        HadIC._steps(dat, MASS_PI, self.deltaE_pi, self.jmax_pi)
        HadIC._steps(dat, MASS_MU, self.deltaE_mu, self.jmax_mu)
        HadIC._steps(dat, MASS_K, self.deltaE_K, self.jmax_K)
        for k in range(3):
            var m = charm_mass(charged_charm_species(k))
            HadIC._steps(dat, m, self.deltaE_C[k], self.jmax_C[k])

    @staticmethod
    def _emit(
        dat: AM3Arrays,
        dE: VecI,
        jmax: VecI,
        part: Vec,
        coeff: Float64,
        mut out_: Vec,
    ):
        """The step approximation puts the photons of hadron bin i at the fixed
        shift dE[i] from their target photon bin, up to photon bin jmax[i]. Both
        limits grow with i. So a block of photon bins takes a range of hadron
        bins, and only those at its lower end reach a part of the block.

        The sums of HAD_GROUP hadron bins are in Float32, with factors for these
        hadrons and for their targets."""
        comptime W = HAD_ROWS
        comptime G = HAD_GROUP
        comptime V = SIMD[DType.float32, W]
        comptime assert W <= Pieces.ZEROS
        var npho = dat.nbins_pho
        var i0: Int
        var i1: Int
        i0, i1 = nonzero_range(pd(part), dat.nbins_had)
        if i0 >= i1:
            fill_zero(out_)
            return
        var groups = (i1 - 1) // G + 1
        var weights = zerosf(G * groups)
        var f_w = Vec(length=groups, fill=1.0)
        var reach = 0
        for g in range(i0 // G, groups):
            var first = max(g * G, i0)
            var n = min((g + 1) * G, i1) - first
            var of = pd(part).unsafe_offset(first)
            f_w[g] = power_of_2(largest(of, n), HAD_TOP)
            to_f32(f_w[g], of, n, pf(weights).unsafe_offset(first))
            reach = max(reach, dE[first + n - 1] - dE[first] + W)
        var targets = Pieces()
        targets.fill(pd(dat.n[P_photons_on_had_grid]), npho, reach, HAD_TOP)
        var w = pf(weights)
        var f = dat.dlnE * coeff
        var on = Array[UInt32, 2 * W](fill=0)
        for k in range(W):
            on[k] = UInt32.max
        var masks = Pointer(to=on[0])
        var i2 = i0
        for r in range(0, npho, W):
            var end = min(r + W, npho)
            while i2 < i1 and dE[i2] < end:
                i2 += 1
            var sum = SIMD[DType.float64, W](0.0)
            var i = i0
            while i < i2:
                var g = i // G
                var last = min((g + 1) * G, i2)
                var x: F32Ptr
                var f_x: Float64
                x, f_x = targets.at(r - dE[last - 1])
                x = x.unsafe_offset(dE[last - 1])
                var y = Array[V, 4](fill=0.0)
                while i < last:
                    var d = dE[i]
                    var hi = min(jmax[i] + 1, npho, npho + d)
                    if hi >= end:
                        break
                    if hi <= r:
                        i0 = i + 1
                    else:
                        var v = x.unsafe_offset(-d).unsafe_load[width=W]()
                        var m = masks.unsafe_offset(W - hi + r).unsafe_load[
                            width=W
                        ]()
                        v = bitcast[DType.float32, W](
                            bitcast[DType.uint32, W](v) & m
                        )
                        y[i & 3] = v.fma(V(w[unsafe_offset=i]), y[i & 3])
                    i += 1
                while i + 4 <= last:
                    comptime for c in range(4):
                        y[c] = (
                            x.unsafe_offset(-dE[i + c])
                            .unsafe_load[width=W]()
                            .fma(V(w[unsafe_offset=i + c]), y[c])
                        )
                    i += 4
                while i < last:
                    y[0] = (
                        x.unsafe_offset(-dE[i])
                        .unsafe_load[width=W]()
                        .fma(V(w[unsafe_offset=i]), y[0])
                    )
                    i += 1
                sum = (
                    ((y[0] + y[1]) + (y[2] + y[3]))
                    .cast[DType.float64]()
                    .fma(SIMD[DType.float64, W](f / (f_x * f_w[g])), sum)
                )
            count_ops(OPS_KERNEL, max(i2 - i0, 0) * W // 2)
            if r + W <= npho:
                pd(out_).unsafe_offset(r).unsafe_store(sum)
            else:
                for k in range(npho - r):
                    out_[r + k] = sum[k]
        _ = weights^
        _ = targets^

    def Calc_PIC(mut self, dat: AM3Arrays):
        if self.verbose:
            print("computing proton IC emission")
        var coeff_p = C_LIGHT * SIGMA_T / (MASS_P / MASS_E) / (MASS_P / MASS_E)
        resize_zero(self.epsilonPIC, dat.nbins_pho)
        HadIC._emit(
            dat,
            self.deltaE_p,
            self.jmax_p,
            dat.n[P_protons],
            coeff_p,
            self.epsilonPIC,
        )

    def Calc_PiIC(mut self, dat: AM3Arrays):
        if self.verbose:
            print("computing pion IC emission")
        var coeff_pi = (
            C_LIGHT * SIGMA_T / (MASS_PI / MASS_E) / (MASS_PI / MASS_E)
        )
        var w = zeros(dat.nbins_had)
        sum_into(w, pd(dat.n[P_pion_plus]), pd(dat.n[P_pion_minus]))
        resize_zero(self.epsilonPiIC, dat.nbins_pho)
        HadIC._emit(
            dat,
            self.deltaE_pi,
            self.jmax_pi,
            w,
            coeff_pi,
            self.epsilonPiIC,
        )

    def Calc_MuIC(mut self, dat: AM3Arrays):
        if self.verbose:
            print("computing muon IC emission")
        var coeff_mu = (
            C_LIGHT * SIGMA_T / (MASS_MU / MASS_E) / (MASS_MU / MASS_E)
        )
        var w = zeros(dat.nbins_had)
        sum_into(
            w,
            pd(dat.n[P_muon_plus_left]),
            pd(dat.n[P_muon_plus_right]),
            pd(dat.n[P_muon_minus_left]),
            pd(dat.n[P_muon_minus_right]),
        )
        resize_zero(self.epsilonMuIC, dat.nbins_pho)
        HadIC._emit(
            dat,
            self.deltaE_mu,
            self.jmax_mu,
            w,
            coeff_mu,
            self.epsilonMuIC,
        )

    def Calc_KIC(mut self, dat: AM3Arrays):
        if self.verbose:
            print("computing kaon IC emission")
        var coeff_K = C_LIGHT * SIGMA_T / (MASS_K / MASS_E) / (MASS_K / MASS_E)
        var w = zeros(dat.nbins_had)
        sum_into(w, pd(dat.n[P_kaon_plus]), pd(dat.n[P_kaon_minus]))
        resize_zero(self.epsilonKIC, dat.nbins_pho)
        HadIC._emit(
            dat,
            self.deltaE_K,
            self.jmax_K,
            w,
            coeff_K,
            self.epsilonKIC,
        )

    def Calc_CIC(mut self, dat: AM3Arrays):
        if self.verbose:
            print("computing charm-hadron IC emission")
        resize_zero(self.epsilonCIC, dat.nbins_pho)
        var w = zeros(dat.nbins_had)
        var q = zeros(dat.nbins_pho)
        for k in range(3):
            var s0 = charged_charm_species(k)
            var m = charm_mass(s0)
            sum_into(w, pd(dat.n[P_charm + s0]), pd(dat.n[P_charm + s0 + 1]))
            HadIC._emit(
                dat,
                self.deltaE_C[k],
                self.jmax_C[k],
                w,
                C_LIGHT * SIGMA_T / (m / MASS_E) / (m / MASS_E),
                q,
            )
            add_scaled(pd(self.epsilonCIC), pd(q), dat.nbins_pho)
