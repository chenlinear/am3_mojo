"""The channels gamma gamma -> mu+ mu-, gamma gamma -> pi+ pi- and
gamma gamma -> pi0 pi0. The fourth channel, gamma gamma -> hadrons, runs beside
them, with the sums of its own file (hadrons.mojo).

Rate. See tests/literature_checks/gamma_gamma/README.md, Photon loss. For
muons, Psi(U) = int_{s_th}^{U} s sigma(s) ds is
3 mu^2 phibar(U/(4 mu^2)) sigma_T, with mu = m_mu/m_e and AM3's phibar(x) of
x = e1 e2 (Pair.phibar). Klinger et al. (2024, App. A.3) print this phibar with
an extra pi^2/3.

Products. For e1 >> e2, a product takes the share x = (1 + u)/2 of e1 + e2, with
u = beta cos(theta) in the center-of-mass frame. The code uses this x for every
pair of photons. So the two products carry the energy of both photons, also
where e1 ~ e2. The distribution of the muons in u is Landau & Lifshitz's
eq. 88.13 times v^2, the factor of their Problem to Sec. 88. The muons are
unpolarized, because QED keeps parity and the photons are unpolarized. So half
of each charge is left-handed.

For charged pions (tests/literature_checks/gamma_gamma/README.md, Pion pairs),
the model is the sum of the Born term and the f2(1270) resonance. The model
leaves out the interference of the two and the other resonances. Both charges
have the same distribution, because s^2 dsigma/du is the same at u and -u.

For neutral pions (the same page, Neutral pion pairs), the model is the f2(1270)
alone. The two pi0 of a pair are identical. The tables hold the distribution of
one of them, so their integral is the cross section. The source of the pi0 is
thus twice the source of the channel (GGChannel.q).

Tables. The shares of a product on the points x_k = e^{-k dlnE} are linear in x
between two points, so they keep the number and the energy (_add_shares). The
Gauss-Legendre nodes in tau = sqrt(ln(s/s_th)) break at the s where an end of
the support (1 -+ beta)/2 crosses a point, so the shares are smooth in tau. For
pions, the nodes also break at s = M^2 + M Gamma tan(phi),
phi = -3pi/8, -pi/4, ..., 3pi/8, for both charges. These s are around the peak
of the f2 (mass M, width Gamma), which is narrow on the grid.

The table of the products, H_m[k] for m = i + j of the two photons, is
f_m sum_{r <= m} inc_r[k]: the shares inc_r[k] of the s of row r, summed up to
row m, with f_m = e^{-2 (m - 2 ip) dlnE} / 8. The distribution in x is a sum of
a few products of a function of s and a function of x (GGCoef: a polynomial in
x, 1/(x y) and 1/(x y)^2, y = 1 - x). A point k whose two cells lie inside the
support (1 -+ beta)/2 for every s of a row is an inner point of this row. There,
inc_r[k] = sum_t a_t[r] Psi_t[k]: a_t[r] is the integral of the function of s
over the row, and Psi_t[k] is the share of the function of x at the point. A
point stays an inner point from a row R(k) on. A row has about five other
points, the edge points, at the two ends of its support.

Sources. The source is q[p] = sum_m sum_k H_m[k] G_m[p + k], with the weights
G_m[b] of the pairs of photons at their points b (pairs.mojo). The code drops
the products below the hadron grid (1 GeV) and the few above its top. The sum
has millions of terms, but most of them are products of a few functions, so the
code takes it in three parts:

- The edge points of the near rows, term by term.
- The inner points k < GG_SOFT. With S_r = sum_{m >= r} f_m G_m and
  Y_t(r) = sum_{r' >= r} a_t[r'] S_r', the source is
  sum_k (E[k] S_R(k) + sum_t Psi_t[k] Y_t(R(k))), shifted by k, where
  E[k] = sum_{r < R(k)} inc_r[k]. The far rows enter through the moments of
  pairs.mojo: the sum of a_t from m1 to m is a sum of the far functions of m
  (_set_far). The points 0 and 1 are never inner points, because the support
  ends in the cell between them. In the far rows, their H_m[k] is a sum of the
  far functions too.
- The soft products, k >= GG_SOFT (_soft_products). For one l = m - k, their
  H_m[k] / f_m is a power series in x_k.

The far functions and the power series reproduce the entries of the tables to
1e-12 for muons, 1e-9 for charged pions and 2e-8 for neutral pions. The channels
do not depend on each other, and each runs on one thread. So the sources do not
depend on the number of threads."""

from std.math import floor, fma, sqrt
from am3_mojo.model.arrays import AM3Arrays
from am3_mojo.model.particles import P_photons
from am3_mojo.physics.gamma_gamma.common import GGCoef, _add_shares, _g01
from am3_mojo.physics.gamma_gamma.hadrons import GGHadrons
from am3_mojo.physics.gamma_gamma.muons import lepton_coef
from am3_mojo.physics.gamma_gamma.pairs import (
    F8,
    GG_LANES,
    GG_PASS,
    GG_SOFT,
    GGPairs,
    far_function,
    far_powers,
    far_value,
    first_row,
)
from am3_mojo.physics.gamma_gamma.pions import (
    F2_MASS,
    F2_WIDTH,
    neutral_pion_coef,
    pion_coef,
)
from am3_mojo.utils.buffers import (
    FPtr,
    Vec,
    VecI,
    WD,
    pd,
    pi_,
    resize_zero,
    zeros,
    zerosi,
)
from am3_mojo.utils.constants import (
    MASS_E,
    MASS_MU,
    MASS_PI,
    MASS_PI0,
    RATE_SSC,
)
from am3_mojo.utils.count import OPS_BLOCK, OPS_KERNEL, count_ops
from am3_mojo.utils.diagonals import DiagonalKernel
from am3_mojo.utils.float32 import power_of_2
from am3_mojo.utils.libm import c_exp, c_expm1, c_log
from am3_mojo.utils.linalg import COLUMN_PAD, Columns, least_squares
from am3_mojo.utils.parallel import parallel_phases, parallel_tasks
from am3_mojo.utils.specfun import gauss_legendre

comptime GG_MUONS = 0
comptime GG_PIONS = 1
comptime GG_NEUTRAL_PIONS = 2
comptime GG_HADRONS = 3
# The channels, in the order of their tasks in a step.
comptime GG_NCH = 4
comptime GG_NGL = 8
# GGCoef has this many functions of s.
comptime GG_NF = 7
# The power series of the soft products have one vector of powers.
comptime GG_POWERS = WD
# The soft products of the pairs far above the edge of the support need only
# this many far functions.
comptime TOP_FUNCTIONS = 4
# The last entry of the photon loss kernel is at least 2^KERNEL_LAST
# (GGChannel._set_kernel).
comptime KERNEL_LAST = -500


def gg_coef(kind: Int, mu: Float64, eps: Float64, beta: Float64) -> GGCoef:
    if kind == GG_PIONS:
        return pion_coef(mu, eps, beta)
    if kind == GG_NEUTRAL_PIONS:
        return neutral_pion_coef(mu, eps, beta)
    return lepton_coef(mu, eps)


@inline(.always)
def _coef_field(c: GGCoef, f: Int) -> Float64:
    if f == 0:
        return c.c0
    if f == 1:
        return c.c1
    if f == 2:
        return c.c2
    if f == 3:
        return c.c3
    if f == 4:
        return c.c4
    if f == 5:
        return c.a1
    return c.a2


def _unit_coef(f: Int) -> GGCoef:
    return GGCoef(
        1.0 if f == 0 else 0.0,
        1.0 if f == 1 else 0.0,
        1.0 if f == 2 else 0.0,
        1.0 if f == 3 else 0.0,
        1.0 if f == 4 else 0.0,
        1.0 if f == 5 else 0.0,
        1.0 if f == 6 else 0.0,
    )


def gg_terms(kind: Int, mut field: VecI, mut mix: Vec):
    """A term is one function of s (a field of GGCoef) times a function of x (a
    sum of the fields' functions of x, mix). The muons have c0, a1 and a2
    (lepton_coef). Of the charged pions' coefficients (pion_coef), c4 = -c3/2
    and c2 = -c1 - c3/2, so c1 and c3 carry the three: x - x^2 and
    x^3 - x^4/2 - x^2/2 = -x^2 (1 - x)^2 / 2. The neutral pions
    (neutral_pion_coef) have the same polynomial and no a1 or a2."""
    field.clear()
    mix.clear()
    var rows = List[List[Float64]]()
    if kind == GG_PIONS:
        field.append(0)
        rows.append([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        field.append(1)
        rows.append([0.0, 1.0, -1.0, 0.0, 0.0, 0.0, 0.0])
        field.append(3)
        rows.append([0.0, 0.0, -0.5, 1.0, -0.5, 0.0, 0.0])
        field.append(5)
        rows.append([0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0])
        field.append(6)
        rows.append([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
    elif kind == GG_NEUTRAL_PIONS:
        field.append(0)
        rows.append([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        field.append(1)
        rows.append([0.0, 1.0, -1.0, 0.0, 0.0, 0.0, 0.0])
        field.append(3)
        rows.append([0.0, 0.0, -0.5, 1.0, -0.5, 0.0, 0.0])
    else:
        field.append(0)
        rows.append([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        field.append(5)
        rows.append([0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0])
        field.append(6)
        rows.append([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
    for t in range(len(rows)):
        for f in range(GG_NF):
            mix.append(rows[t][f])


struct GGInitJob(Movable):
    var mu: Float64
    var kind: Int
    var m0: Int
    var dl: Float64
    var lnE0: Float64
    var brk: Vec
    var gx: Vec
    var gw: Vec
    var xk: Vec
    var yk: Vec
    var off: VecI
    var inc: Vec
    var psi: Vec
    var acoef: Vec
    var jl: VecI
    var jh: VecI

    def __init__(out self):
        self.mu = 0.0
        self.kind = 0
        self.m0 = 0
        self.dl = 0.0
        self.lnE0 = 0.0
        self.brk = Vec()
        self.gx = Vec()
        self.gw = Vec()
        self.xk = Vec()
        self.yk = Vec()
        self.off = VecI()
        self.inc = Vec()
        self.psi = Vec()
        self.acoef = Vec()
        self.jl = VecI()
        self.jh = VecI()


def gg_init_work(job: Pointer[GGInitJob, MutUntrackedOrigin], r: Int):
    ref J = job[]
    var m = J.m0 + r
    var lnr_b = Float64(m - J.m0) * J.dl + J.lnE0
    var lnr_a = max(lnr_b - J.dl, 0.0)
    var ta = sqrt(lnr_a)
    var tb = sqrt(lnr_b)
    var cuts = Vec()
    cuts.append(ta)
    for b in J.brk:
        if b > ta and b < tb:
            cuts.append(b)
    cuts.append(tb)
    var o = J.off[r]
    var kmax = J.off[r + 1] - o - 1
    var sh = zeros(kmax + 2)
    var ps = 0.0
    var jl = 1
    var jh = kmax
    for q in range(len(cuts) - 1):
        var a = cuts[q]
        var b = cuts[q + 1]
        for g in range(len(J.gx)):
            var tau = 0.5 * (a + b) + 0.5 * (b - a) * J.gx[g]
            var eps = c_exp(-tau * tau)
            var beta = sqrt(-c_expm1(-tau * tau))
            # The factor 2 tau comes from d ln s = 2 tau d tau.
            var w = 0.5 * (b - a) * J.gw[g] * 2.0 * tau
            var co = gg_coef(J.kind, J.mu, eps, beta)
            ps += _add_shares(
                co, beta, eps, w, pd(J.xk), pd(J.yk), kmax, J.dl, pd(sh)
            )
            for f in range(GG_NF):
                J.acoef[r * GG_NF + f] += w * _coef_field(co, f)
            # These are the two tests of _add_shares for a whole cell.
            var xlo = eps / (2.0 * (1.0 + beta))
            var xhi = 0.5 * (1.0 + beta)
            while jl <= kmax and J.xk[jl] >= xhi:
                jl += 1
            while jh >= 0 and J.xk[jh + 1] <= xlo:
                jh -= 1
    for k in range(kmax + 1):
        J.inc[o + k] = sh[k]
    J.psi[r] = ps
    J.jl[r] = jl
    J.jh[r] = jh


struct GGTables(Movable):
    """The tables of a channel while the code builds it."""

    var rows: Int
    var points: Int
    var h: Vec
    var total: Vec
    var nt: Int
    var a: Vec
    var psi: Vec
    var inner: VecI

    def __init__(
        out self,
        kind: Int,
        mass: Float64,
        dat: AM3Arrays,
        rows: Int,
        points: Int,
        nthreads: Int,
    ):
        var dl = dat.dlnE
        var job = GGInitJob()
        job.mu = mass / MASS_E
        job.kind = kind
        job.dl = dl
        var mf = 2.0 * c_log(job.mu) / dl
        job.lnE0 = (floor(mf) + 1.0 - mf) * dl
        var last = points - 1
        job.xk = zeros(last + 3)
        job.yk = zeros(last + 3)
        for k in range(last + 3):
            job.xk[k] = c_exp(-Float64(k) * dl)
            job.yk[k] = -c_expm1(-Float64(k) * dl)
        for k in range(1, last + 2):
            var t2 = -c_log(4.0 * job.xk[k] * job.yk[k])
            if t2 > 0.0:
                job.brk.append(sqrt(t2))
        if kind != GG_MUONS:
            var sth = 4.0 * mass * mass
            var r2 = sqrt(2.0)
            var tans: List[Float64] = [
                -1.0 - r2,
                -1.0,
                1.0 - r2,
                0.0,
                r2 - 1.0,
                1.0,
                1.0 + r2,
            ]
            for tk in tans:
                var sk = F2_MASS * (F2_MASS + F2_WIDTH * tk)
                if sk > sth:
                    job.brk.append(sqrt(c_log(sk / sth)))
        sort(job.brk)
        gauss_legendre(GG_NGL, job.gx, job.gw)
        job.off = zerosi(rows + 1)
        for r in range(rows):
            var lnr = Float64(r) * dl + job.lnE0
            var eps = c_exp(-lnr)
            var beta = sqrt(-c_expm1(-lnr))
            var kb = Int(floor(-c_log(eps / (2.0 * (1.0 + beta))) / dl))
            job.off[r + 1] = job.off[r] + min(kb + 1, last) + 1
        job.inc = zeros(job.off[rows])
        job.psi = zeros(rows)
        job.acoef = zeros(rows * GG_NF)
        job.jl = zerosi(rows)
        job.jh = zerosi(rows)
        parallel_tasks[gg_init_work](job, rows, nthreads)

        self.rows = rows
        self.points = points
        self.h = zeros(rows * points)
        self.total = zeros(rows)
        var field = VecI()
        var mix = Vec()
        gg_terms(kind, field, mix)
        var nt = len(field)
        self.nt = nt
        self.psi = zeros(points * nt)
        self.inner = zerosi(points)
        self.a = zeros(rows * nt)
        var acc = zeros(points)
        var sum_ = 0.0
        for r in range(rows):
            var o = job.off[r]
            for k in range(job.off[r + 1] - o):
                acc[k] += job.inc[o + k]
                self.h[r * points + k] = acc[k]
            sum_ += job.psi[r]
            self.total[r] = sum_

        # Cell 0 ends at x = 1, outside every support, so the points 0 and 1
        # are never inner points.
        for f in range(GG_NF):
            var uc = _unit_coef(f)
            var below = 0.0
            for k in range(1, last + 1):
                var x0 = job.xk[k + 1]
                var x1 = job.xk[k]
                var g = _g01(uc, x0, x1, job.yk[k + 1], job.yk[k])
                var h = 1.0 / (x1 - x0)
                if k >= 2:
                    var v = h * (g[1] - x0 * g[0]) + below
                    for t in range(nt):
                        if mix[t * GG_NF + f] != 0.0:
                            self.psi[k * nt + t] += mix[t * GG_NF + f] * v
                below = h * (x1 * g[0] - g[1])
        for r in range(rows):
            for k in range(points):
                if not (k - 1 >= job.jl[r] and k <= job.jh[r]):
                    self.inner[k] = r + 1
        for r in range(rows):
            for t in range(nt):
                self.a[r * nt + t] = job.acoef[r * GG_NF + field[t]]


def _relative_fit(functions: VecI, y: Vec, dl: Float64) -> Vec:
    var n = len(y)
    var nf = len(functions)
    var A = zeros((nf + 1) * n)
    for mu in range(n):
        var s2 = c_exp(2.0 * Float64(mu) * dl)
        for g in range(nf):
            A[g * n + mu] = far_value(functions[g], mu, dl) * s2 / y[mu]
        A[nf * n + mu] = 1.0
    return least_squares(A, n, nf)


struct GGChannel(Movable):
    var kind: Int
    var mass: Float64
    var built: Bool
    var m0: Int
    var t: Vec
    var ker: DiagonalKernel[3]
    var ker_scale: Float64
    var hoff: VecI
    var dl: Float64
    var nt: Int
    var near: Int
    var f1: Float64
    var f: Vec
    var a: Vec
    var psi: Vec
    var first: VecI
    # The first TOP_FUNCTIONS of the far functions are enough far above m1. The
    # second of these is mu times the third.
    var functions: VecI
    var n_rows: Int
    var start: List[Columns]
    var ends: Columns
    var n_pass: Int
    var passes: Vec
    var inner: List[Columns]
    var inner_k: VecI
    var edges: Columns
    var edge_end: VecI
    var power: Int
    var n_band: Int
    var band: Vec
    var soft: Vec
    var top: Vec
    var sums: Vec
    var alpha: Vec
    var q: Vec

    def __init__(out self, kind: Int, mass: Float64):
        self.kind = kind
        self.mass = mass
        self.built = False
        self.m0 = 0
        self.t = Vec()
        self.ker = DiagonalKernel[3]()
        self.ker_scale = 1.0
        self.hoff = VecI()
        self.dl = 0.0
        self.nt = 0
        self.near = 0
        self.f1 = 0.0
        self.f = Vec()
        self.a = Vec()
        self.psi = Vec()
        self.first = VecI()
        self.functions = VecI()
        self.n_rows = 0
        self.start = List[Columns]()
        self.ends = Columns()
        self.n_pass = 0
        self.passes = Vec()
        self.inner = List[Columns]()
        self.inner_k = VecI()
        self.edges = Columns()
        self.edge_end = VecI()
        self.power = 0
        self.n_band = 0
        self.band = Vec()
        self.soft = Vec()
        self.top = Vec()
        self.sums = Vec()
        self.alpha = Vec()
        self.q = Vec()

    def clear_products(mut self, dat: AM3Arrays):
        resize_zero(self.alpha, dat.nbins_pho)
        resize_zero(self.q, dat.nbins_had)

    def build_kernels(mut self, dat: AM3Arrays, P: GGPairs, nthreads: Int):
        var n = dat.nbins_pho
        var nm = 2 * n - 1
        self.dl = dat.dlnE
        self.m0 = first_row(self.mass, dat)
        self.near = P.m1 - self.m0
        # The fits take more rows and points than a small grid has.
        var T = GGTables(
            self.kind,
            self.mass,
            dat,
            max(nm - self.m0, self.near + 260),
            max(P.np, GG_SOFT + 100),
            nthreads,
        )
        self.nt = T.nt
        self.t = zeros(nm)
        self.hoff = zerosi(max(nm - self.m0, 0) + 1)
        for m in range(self.m0, nm):
            var r = m - self.m0
            self.t[m] = T.total[r] * self._f(m, P)
            var k = P.np
            while k > 0 and T.h[r * T.points + k - 1] == 0.0:
                k -= 1
            self.hoff[r + 1] = self.hoff[r] + k
        self._set_kernel(n)
        self.functions = VecI()
        if self.kind == GG_MUONS:
            for c in [(0, 1), (1, 0), (0, 0), (0, -1)]:
                self.functions.append(far_function(c[0], c[1]))
            self.n_rows = 4
            for c in [(0, -2), (1, 1), (1, -1), (2, 0)]:
                self.functions.append(far_function(c[0], c[1]))
            self.power = 1
        else:
            for c in [(0, 0), (1, -1), (0, -1), (0, -2), (1, -2)]:
                self.functions.append(far_function(c[0], c[1]))
            for e in range(3, 7):
                self.functions.append(far_function(0, -e))
            self.n_rows = len(self.functions)
            self.power = 4 if self.kind == GG_PIONS else 6
        self.f1 = self._f(P.m1, P)
        self._set_near(T, P)
        self._set_far(T, P)
        self._set_soft(T, P)
        self.built = True

    @inline(.always)
    def _f(self, m: Int, P: GGPairs) -> Float64:
        return 1.0 / (8.0 * c_exp(2.0 * Float64(m - 2 * P.ip) * self.dl))

    def _set_kernel(mut self, n: Int):
        """The smooth upper end of the kernel is a fit relative to its entries,
        which squares their inverses. Below about 2^-512, these squares
        overflow and the fit fails. Then the Float32 band holds the whole
        kernel, and its entries below about 7e-52 of the largest one are 0. The
        photons of these entries make pions but are not lost. The pion kernels
        fall about as f_m and reach such entries on grids from E_max = 1e46 eV.
        So the kernel holds t times a power of 2 that lifts its last entry to
        2^KERNEL_LAST, and the loss rates divide this factor out. A power of 2
        changes no digit. The factor is 1 where the last entry lies above
        2^KERNEL_LAST: for the muons on every grid, and for the pions on grids
        to about 6e44 eV."""
        var last = len(self.t) - 1
        while last > 0 and self.t[last] == 0.0:
            last -= 1
        self.ker_scale = max(1.0, power_of_2(self.t[last], KERNEL_LAST))
        var t = self.t.copy()
        for m in range(len(t)):
            t[m] *= self.ker_scale
        self.ker = DiagonalKernel[3](n, n, t^, self.dl)

    def _set_near(mut self, T: GGTables, P: GGPairs):
        """A point is an inner point only from the row R(k) on. So it joins
        after the last pass whose rows all lie at or above R(k)."""
        comptime R = GG_PASS
        var nt = T.nt
        var near = self.near
        self.f = zeros(near)
        self.a = zeros(near * nt)
        for r in range(near):
            self.f[r] = self._f(self.m0 + r, P)
            for t in range(nt):
                self.a[r * nt + t] = T.a[r * nt + t]
        self.first = zerosi(GG_SOFT)
        self.psi = zeros(GG_SOFT * (nt + 1))
        self.n_pass = 0
        for k in range(GG_SOFT):
            self.first[k] = near
            if k >= 2:
                var g = (near - T.inner[k]) // R
                debug_assert(g >= 0, "a hard product starts in the far rows")
                self.first[k] = near - g * R
                self.n_pass = max(self.n_pass, g)
                self.psi[k * (nt + 1)] = T.h[(self.first[k] - 1) * T.points + k]
                for t in range(nt):
                    self.psi[k * (nt + 1) + 1 + t] = T.psi[k * nt + t]
        self.passes = Vec()
        for g in range(self.n_pass):
            # Row j of the pass is r = top - j. With S_0 the sum before the
            # pass, S_j = S_0 + sum_{i <= j} f_i G_i, and Y_t gets
            # sum_j a_t[r_j] S_j
            # = (sum_j a_t[r_j]) S_0 + sum_i (f_i sum_{j >= i} a_t[r_j]) G_i.
            var top = near - 1 - g * R
            for j in range(R):
                self.passes.append(self.f[top - j])
            for t in range(nt):
                var c = zeros(R)
                var below = 0.0
                for j in range(R - 1, -1, -1):
                    below += self.a[(top - j) * nt + t]
                    c[j] = self.f[top - j] * below
                self.passes.append(below)
                self.passes.extend(c^)
        self.inner = List[Columns]()
        self.inner_k = VecI()
        for g in range(self.n_pass + 1):
            var c = Columns()
            var low = 0
            for k in range(GG_SOFT - 1, 1, -1):
                if self.first[k] == near - g * R:
                    low = k
                    for t in range(nt + 1):
                        c.add(t * P.stride + k, self.psi[k * (nt + 1) + t])
            self.inner.append(c^)
            self.inner_k.append(low)
        self.edges = Columns()
        self.edge_end = zerosi(GG_SOFT)
        for k in range(GG_SOFT):
            for r in range(self.first[k]):
                var h = T.h[r * T.points + k]
                if h != 0.0:
                    self.edges.add((near - 1 - r) * P.stride + k, h * self.f[r])
            self.edge_end[k] = len(self.edges.w)
        self.sums = zeros((nt + 1) * P.stride)

    def _set_far(mut self, T: GGTables, P: GGPairs):
        var rows = VecI()
        for g in range(self.n_rows):
            rows.append(self.functions[g])
        self.start = List[Columns]()
        var c = Columns()
        c.add(far_function(0, 0) * P.stride, self.f1)
        self.start.append(c^)
        for t in range(T.nt):
            var y = Vec()
            var s = 0.0
            for r in range(self.near, T.rows):
                s += T.a[r * T.nt + t]
                y.append(s)
            var x = _relative_fit(rows, y, self.dl)
            c = Columns()
            for g in range(len(rows)):
                c.add(rows[g] * P.stride, self.f1 * x[g])
            self.start.append(c^)
        self.ends = Columns()
        for k in range(2):
            var y = Vec()
            for r in range(self.near, T.rows):
                y.append(T.h[r * T.points + k])
            var x = _relative_fit(self.functions, y, self.dl)
            for g in range(len(x)):
                self.ends.add(self.functions[g] * P.stride + k, self.f1 * x[g])

    def _set_soft(mut self, T: GGTables, P: GGPairs):
        comptime K = GG_SOFT
        comptime N = GG_POWERS
        var dl = self.dl
        var low = 0
        for k in range(K, T.points):
            var r = 0
            while r < T.rows and T.h[r * T.points + k] == 0.0:
                r += 1
            low = min(low, r - self.near - (k - K))
        self.n_band = -low
        var nk = T.points - K
        var x = zeros(nk)
        var lead = zeros(nk)
        for k in range(nk):
            x[k] = c_exp(-Float64(k) * dl)
            lead[k] = c_exp(Float64((self.power - 2) * k) * dl)
        self.band = Vec()
        for mu in range(low, 0):
            var A = zeros((N + 1) * nk)
            for k in range(nk):
                var h = T.h[(self.near + mu + k) * T.points + K + k] * lead[k]
                if h > 0.0:
                    var v = 1.0 / h
                    for a in range(N):
                        A[a * nk + k] = v
                        v *= x[k]
                    A[N * nk + k] = 1.0
            var s2 = self.f1 * c_exp(-2.0 * Float64(mu) * dl)
            var c = least_squares(A, nk, N)
            for a in range(N):
                self.band.append(c[a] * s2)
            for a in range(N):
                self.band.append(c[a] * s2 * c_exp(Float64(mu) * dl))
        var nl = T.rows - self.near - nk
        var A = zeros((N + nl) * nk)
        var size = zeros(nl)
        for mu in range(nl):
            size[mu] = T.h[(self.near + mu) * T.points + K]
        for k in range(nk):
            var v = 1.0
            for a in range(N):
                A[a * nk + k] = v
                v *= x[k]
            for mu in range(nl):
                A[(N + mu) * nk + k] = (
                    T.h[(self.near + mu + k) * T.points + K + k]
                    * lead[k]
                    / size[mu]
                )
        var series = least_squares(A, nk, N, nl)
        self.soft = self._fit_series(series, size, 0, self.n_rows)
        self.top = self._fit_series(series, size, P.top_row(), TOP_FUNCTIONS)

    def _fit_series(self, series: Vec, size: Vec, mu0: Int, nf: Int) -> Vec:
        comptime N = GG_POWERS
        var n = len(size) - mu0
        var A = zeros((nf + N) * n)
        for q in range(n):
            var mu = mu0 + q
            var s2 = c_exp(2.0 * Float64(mu) * self.dl)
            for g in range(nf):
                A[g * n + q] = (
                    far_value(self.functions[g], mu, self.dl) * s2 / size[mu]
                )
            for a in range(N):
                A[(nf + a) * n + q] = series[mu * N + a]
        var c = least_squares(A, n, nf, N)
        var res = zeros(nf * N)
        for g in range(nf):
            for a in range(N):
                res[g * N + a] = c[a * nf + g] * self.f1
        return res^

    def table(self, P: GGPairs, r: Int, k: Int) -> Float64:
        """The tests read the tables through this method. It gives H_m[k] as a
        step uses it."""
        if k >= self.hoff[r + 1] - self.hoff[r]:
            return 0.0
        var mu = r - self.near
        var v = 0.0
        if k >= GG_SOFT:
            mu -= k - GG_SOFT
            if mu < -self.n_band:
                return 0.0
            for a in range(GG_POWERS):
                var c = 0.0
                if mu < 0:
                    c = self.band[(mu + self.n_band) * 2 * GG_POWERS + a]
                else:
                    for g in range(self.n_rows):
                        c += self.soft[g * GG_POWERS + a] * far_value(
                            self.functions[g], mu, self.dl
                        )
                v += c * c_exp(
                    -Float64((k - GG_SOFT) * (self.power + a)) * self.dl
                )
            return v
        if k < 2 and mu >= 0:
            for c in range(len(self.ends.w)):
                if self.ends.at[c] % P.stride == k:
                    var f = self.ends.at[c] // P.stride
                    v += self.ends.w[c] * far_value(f, mu, self.dl)
            return v
        if r < self.first[k]:
            var at = -(mu + 1) * P.stride + k
            for c in range(len(self.edges.w)):
                if self.edges.at[c] == at:
                    return self.edges.w[c]
            return 0.0
        var nt1 = self.nt + 1
        var f = self.f1 * c_exp(-2.0 * Float64(mu) * self.dl)
        v = self.psi[k * nt1] * f
        for t in range(self.nt):
            var s = 0.0
            for rr in range(self.first[k], min(r + 1, self.near)):
                s += self.a[rr * self.nt + t]
            s *= f
            if mu >= 0:
                ref c = self.start[t + 1]
                for g in range(len(c.w)):
                    s += c.w[g] * far_value(c.at[g] // P.stride, mu, self.dl)
            v += s * self.psi[k * nt1 + 1 + t]
        return v

    # --------------------------------------------------------------------------
    # per step
    # --------------------------------------------------------------------------
    def photon_loss(self, photons: FPtr):
        self.ker.apply(photons, self.dl / self.ker_scale, pd(self.alpha))

    def products(self, P: GGPairs):
        """The source of the channel must be zero before the call."""
        var q = pd(self.q)
        var nh = len(self.q)
        var y = pd(self.sums)
        for k in range(len(self.sums)):
            y[unsafe_offset=k] = 0.0
        for t in range(self.nt + 1):
            self.start[t].add_to(
                pd(P.moments), 0, P.np, y.unsafe_offset(t * P.stride)
            )
        self.ends.add_to(pd(P.moments), 0, min(nh, P.np), q)
        for g in range(self.n_pass + 1):
            self.inner[g].add_to(y, 0, min(nh, P.np - self.inner_k[g]), q)
            if g < self.n_pass:
                # The charged pions have five terms, the others three
                # (gg_terms).
                if self.nt == 5:
                    self._pass[5](P, g)
                else:
                    self._pass[3](P, g)
        # The rows end at the point np - 1, so the last blocks of points need
        # only the edge points with a low k.
        var p = 0
        while p < min(nh, P.np):
            var k = min(GG_SOFT, P.np - p) - 1
            var end = min(p + COLUMN_PAD, min(nh, P.np))
            self.edges.add_to(P.near_row(P.m1 - 1), p, end, q, self.edge_end[k])
            p = end
        self._soft_products(P)
        # The photon loss is per unit of AM3's code time (T_SSC). The solvers
        # of the muons and the pions work in cm and s, so their sources take
        # RATE_SSC.
        var f = RATE_SSC * self.dl
        for i in range(nh):
            q[unsafe_offset=i] *= f

    @inline(.never)
    def _pass[NT: Int](self, P: GGPairs, g: Int):
        comptime R = GG_PASS
        count_ops(OPS_BLOCK, P.np * (NT * (R + 1) + R))
        var c = pd(self.passes).unsafe_offset(g * (R + NT * (R + 1)))
        var y = pd(self.sums)
        var G = Array[FPtr, R](fill=y)
        comptime for j in range(R):
            G[j] = P.near_row(P.m1 - 1 - g * R - j)
        for b in range(0, P.np, WD):
            var sp = y.unsafe_offset(b)
            var s = sp.unsafe_load[width=WD]()
            var gv = Array[F8, R](fill=F8(0.0))
            comptime for j in range(R):
                gv[j] = G[j].unsafe_offset(b).unsafe_load[width=WD]()
            comptime for t in range(NT):
                var ct = c.unsafe_offset(R + t * (R + 1))
                var yp = sp.unsafe_offset((t + 1) * P.stride)
                var v = s.fma(
                    F8(ct[unsafe_offset=0]), yp.unsafe_load[width=WD]()
                )
                comptime for j in range(R):
                    v = gv[j].fma(F8(ct[unsafe_offset=j + 1]), v)
                yp.unsafe_store(v)
            comptime for j in range(R):
                s = gv[j].fma(F8(c[unsafe_offset=j]), s)
            sp.unsafe_store(s)

    @inline(.never)
    def _soft_products(self, P: GGPairs):
        """At the point p, the photon i of a pair with d >= dcut gives
        k = i - c0 - p, and its partner j gives l = j + c0 + p. Let i_p be the
        photon with k = GG_SOFT. All photons i >= i_p make pairs with all
        partners j <= i_p - dcut. So the sum over these pairs is the product of
        two sums for each power: n (over i) and s (over j, from the window of
        i_p and the lines of the band). The share wd of the point above has a
        part with e^{-d dlnE}, which is a product too (n1 and s1).

        The other pairs are those with higher partners and those with d < dcut.
        For them, l lies far above the edge of the support, so the
        TOP_FUNCTIONS are enough. Each of these functions has one sum over the
        pairs for each power (tops). From one point to the one below, l falls
        and k grows by one for the old pairs. The new pairs are those of one
        partner and those with d < dcut at one b."""
        comptime N = GG_POWERS
        comptime K = GG_SOFT
        comptime T = TOP_FUNCTIONS
        var dl = self.dl
        var q = pd(self.q)
        var nh = len(self.q)
        var x = P.photons()
        var far = pd(P.far)
        var window = pd(P.window)
        var similar = pd(P.similar)
        var band = pd(self.band)
        var soft = pd(self.soft)
        var nb = self.n_band
        var r0 = F8(0.0)
        for a in range(N):
            r0[a] = c_exp(-Float64(self.power + a) * dl)
        var r1 = r0 * c_exp(-dl)
        var shift = Array[F8, T](fill=F8(0.0))
        var top = Array[F8, T](fill=F8(0.0))
        var place = pi_(self.functions)
        for g in range(T):
            top[g] = pd(self.top).unsafe_offset(g * N).unsafe_load[width=N]()
            var e = far_powers(place[unsafe_offset=g])[1]
            shift[g] = r0 * c_exp(Float64(2 - e) * dl)
        var tops = Array[F8, T](fill=F8(0.0))
        var w_low = 1.0 - P.w_inf
        var w_cut = P.c_w * c_exp(-Float64(P.dcut) * dl)
        var n0 = F8(0.0)
        var n1 = F8(0.0)
        count_ops(OPS_BLOCK, max(0, P.np - K + 1) * N * (6 * T + 10))
        for b in range(P.np - 1, K - 2, -1):
            var p = b - K
            var i = b + P.c0
            var m0 = n0
            var m1 = n1
            n0 = fma(r0, n0, F8(x[unsafe_offset=i]))
            n1 = fma(r1, n1, F8(x[unsafe_offset=i]))
            if i < P.hi:
                count_ops(OPS_KERNEL, 2 * N * (nb + self.n_rows))
                var s0 = F8(0.0)
                var s1 = F8(0.0)
                var j = P.m1 - i - nb
                for l in range(max(0, -j), nb):
                    var nj = F8(x[unsafe_offset=j + l])
                    var c = band.unsafe_offset(l * 2 * N)
                    s0 = fma(c.unsafe_load[width=N](), nj, s0)
                    s1 = fma(c.unsafe_offset(N).unsafe_load[width=N](), nj, s1)
                var w = window.unsafe_offset(b * GG_LANES)
                for g in range(self.n_rows):
                    var c = soft.unsafe_offset(g * N).unsafe_load[width=N]()
                    var f = place[unsafe_offset=g]
                    s0 = fma(c, F8(w[unsafe_offset=f]), s0)
                    s1 = fma(c, F8(w[unsafe_offset=f - 1]), s1)
                var v = (n0 * s0).reduce_add()
                var u = P.c_w * P.decay(i) * (n1 * s1).reduce_add()
                if p + 1 < nh:
                    q[unsafe_offset=p + 1] += P.w_inf * v + u
                if p >= 0 and p < nh:
                    q[unsafe_offset=p] += w_low * v - u
            if p < 0:
                break
            var j = i - P.dcut
            var mu = i + j - P.m1
            var lower = r0 * (w_low * m0 - w_cut * m1)
            lower *= x[unsafe_offset=j + 1]
            var upper = r0 * (P.w_inf * n0 + w_cut * n1)
            upper *= x[unsafe_offset=j]
            var t2 = far.unsafe_offset((mu + 1) * GG_LANES)
            var t0 = far.unsafe_offset((mu - 1) * GG_LANES)
            tops[1] -= tops[2]
            var total = F8(0.0)
            comptime for g in range(T):
                var f = place[unsafe_offset=g]
                var v = fma(
                    shift[g],
                    tops[g],
                    F8(similar[unsafe_offset=b * GG_LANES + f]),
                )
                v = fma(lower, F8(t2[unsafe_offset=f]), v)
                v = fma(upper, F8(t0[unsafe_offset=f]), v)
                tops[g] = v
                total = fma(v, top[g], total)
            if p < nh:
                q[unsafe_offset=p] += total.reduce_add()


def gg_work(step: Pointer[GammaGamma, MutUntrackedOrigin], k: Int):
    ref G = step[]
    if k < 2:
        # The hadrons do not use the sums over the pairs of photons.
        if not (G.on[GG_MUONS] or G.on[GG_PIONS] or G.on[GG_NEUTRAL_PIONS]):
            return
        if k == 0:
            G.pairs.near_rows()
        else:
            G.pairs.far_moments()
    elif k < 2 + GG_NCH:
        G.photon_loss(k - 2)
    else:
        G.products(k - 2 - GG_NCH)


struct GammaGamma(Movable):
    var nthreads: Int
    var pairs: GGPairs
    var muons: GGChannel
    var pions: GGChannel
    var neutral_pions: GGChannel
    var hadrons: GGHadrons
    var on: List[Bool]
    var photons: FPtr

    def __init__(out self, dat: AM3Arrays):
        self.nthreads = 1
        self.pairs = GGPairs()
        self.muons = GGChannel(GG_MUONS, MASS_MU)
        self.pions = GGChannel(GG_PIONS, MASS_PI)
        self.neutral_pions = GGChannel(GG_NEUTRAL_PIONS, MASS_PI0)
        self.hadrons = GGHadrons()
        self.on = List[Bool](length=GG_NCH, fill=False)
        self.photons = pd(dat.n[P_photons])
        self.clear_internal_arrays(dat)

    def clear_internal_arrays(mut self, dat: AM3Arrays):
        self.muons.clear_products(dat)
        self.pions.clear_products(dat)
        self.neutral_pions.clear_products(dat)
        self.hadrons.clear_products(dat)

    def free_kernels(mut self):
        self.pairs = GGPairs()
        self.muons = GGChannel(GG_MUONS, MASS_MU)
        self.pions = GGChannel(GG_PIONS, MASS_PI)
        self.neutral_pions = GGChannel(GG_NEUTRAL_PIONS, MASS_PI0)
        self.hadrons = GGHadrons()

    def ready(self, dat: AM3Arrays, kind: Int) -> Bool:
        var built = self.muons.built
        if kind == GG_PIONS:
            built = self.pions.built
        elif kind == GG_NEUTRAL_PIONS:
            built = self.neutral_pions.built
        elif kind == GG_HADRONS:
            built = self.hadrons.built
        return built and self.pairs.n == dat.nbins_pho

    def initialize_kernels(
        mut self,
        dat: AM3Arrays,
        muons: Bool,
        pions: Bool,
        neutral_pions: Bool,
        hadrons: Bool,
    ):
        if self.pairs.n != dat.nbins_pho:
            self.free_kernels()
            self.pairs.set_grid(dat)
        if muons and not self.muons.built:
            self.muons.build_kernels(dat, self.pairs, self.nthreads)
        if pions and not self.pions.built:
            self.pions.build_kernels(dat, self.pairs, self.nthreads)
        if neutral_pions and not self.neutral_pions.built:
            self.neutral_pions.build_kernels(dat, self.pairs, self.nthreads)
        if hadrons and not self.hadrons.built:
            self.hadrons.build_kernels(dat)

    # --------------------------------------------------------------------------
    # per step
    # --------------------------------------------------------------------------
    def Calc_GG(
        mut self,
        dat: AM3Arrays,
        muons: Bool,
        pions: Bool,
        neutral_pions: Bool,
        hadrons: Bool,
    ):
        """SimulationManager.Calc_GG runs the two parts of this method itself:
        start_step, then gg_work on the threads."""
        var ends = self.start_step(dat, muons, pions, neutral_pions, hadrons)
        parallel_phases[gg_work](self, ends, self.nthreads)

    def start_step(
        mut self,
        dat: AM3Arrays,
        muons: Bool,
        pions: Bool,
        neutral_pions: Bool,
        hadrons: Bool,
    ) -> List[Int]:
        self.clear_internal_arrays(dat)
        self.on[GG_MUONS] = muons and self.muons.built
        self.on[GG_PIONS] = pions and self.pions.built
        self.on[GG_NEUTRAL_PIONS] = neutral_pions and self.neutral_pions.built
        self.on[GG_HADRONS] = hadrons and self.hadrons.built
        if True not in self.on:
            return []
        self.photons = pd(dat.n[P_photons])
        if not self.pairs.start(self.photons):
            # No pair makes a product on the hadron grid.
            return [2 + GG_NCH]
        return [2 + GG_NCH, 2 + 2 * GG_NCH]

    def photon_loss(self, channel: Int):
        if not self.on[channel]:
            return
        if channel == GG_MUONS:
            self.muons.photon_loss(self.photons)
        elif channel == GG_PIONS:
            self.pions.photon_loss(self.photons)
        elif channel == GG_NEUTRAL_PIONS:
            self.neutral_pions.photon_loss(self.photons)
        else:
            self.hadrons.photon_loss(self.photons)

    def products(self, channel: Int):
        if not self.on[channel]:
            return
        if channel == GG_MUONS:
            self.muons.products(self.pairs)
        elif channel == GG_PIONS:
            self.pions.products(self.pairs)
        elif channel == GG_NEUTRAL_PIONS:
            self.neutral_pions.products(self.pairs)
        else:
            self.hadrons.products(self.photons)
