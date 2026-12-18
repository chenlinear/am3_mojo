"""Neutron decay, n -> p e- anti-nu_e (100 %, PDG 2026). See
tests/literature_checks/neutron_decay/README.md.

The kernels boost each product exactly to the energy of every hadron bin, also
for slow neutrons (beta < 1). So the kernels are not Toeplitz matrices: they do
not depend on the ratio of the two energies alone.

Limits:
* The lepton spectra have no recoil (that of the proton is at most 751 eV) and
  no weak magnetism.
* The code has no radiative corrections (Sirlin's outer correction) and no
  radiative-decay photons.
* The Fermi function is that of a point charge (no relativistic or finite-size
  terms). The code has no bound decay into hydrogen.
* AM3's solver keeps the two lowest bins of every grid empty. So the solver
  removes the neutrons below 1.2 GeV. Some electrons of the slowest decaying
  neutrons fall into the two lowest lepton bins, and the solver removes them
  too.
* As for AM3's decays (pions.mojo, muons.mojo), the products of a step come
  from the neutrons at its end. In a steady state, this is exact. Otherwise, it
  is first order in the time step."""

from std.math import floor, sqrt
from am3_mojo.model.arrays import AM3Arrays
from am3_mojo.model.particles import P_neutrons
from am3_mojo.physics.decay.common import GLRules, N_REST
from am3_mojo.utils.buffers import (
    FPtr,
    Vec,
    any_nonzero,
    pd,
    resize_zero,
    zeros,
)
from am3_mojo.utils.constants import ALPHA, MASS_E, MASS_N, MASS_P, PI
from am3_mojo.utils.libm import c_exp, c_expm1, c_log
from am3_mojo.utils.linalg import MatD, gemv_d
from am3_mojo.utils.parallel import parallel_run


def neutron_beta_endpoint() -> Float64:
    var mn = MASS_N
    var mp = MASS_P
    var me = MASS_E
    return ((mn - mp) * (mn + mp) + me * me) / (2.0 * mn)


def neutron_beta_density(T: Float64, Enu: Float64) -> Float64:
    """F is the Fermi function of a charge Z = 1, and F p is finite at
    p = 0."""
    var me = MASS_E
    var E = me + T
    var p = sqrt(T * (T + 2.0 * me))
    var c = 2.0 * PI * ALPHA * E
    var fp = c if p <= 0.0 else c / (-c_expm1(-c / p))
    return fp * E * Enu * Enu


@inline(.always)
def _interval(v: Float64, x: FPtr, n: Int, dl: Float64) -> Int:
    var j = min(n - 2, max(0, Int(floor(c_log(v / x[unsafe_offset=0]) / dl))))
    while j > 0 and x[unsafe_offset=j] > v:
        j -= 1
    while j < n - 2 and x[unsafe_offset=j + 1] <= v:
        j += 1
    return j


def _bin_box(
    a: Float64,
    b: Float64,
    w: Float64,
    x: FPtr,
    n: Int,
    N: FPtr,
    En: FPtr,
    T: FPtr,
    size: Int,
):
    """The grid must be logarithmic and ascending. The tree T
    (_share_to_points) holds the density of a box for the intervals that the
    box covers whole. So a box costs O(log n) steps. With one step per
    interval, the build of the kernels took three times as long. A running sum
    of the densities, up where a box starts and down where it ends, cancels in
    the tails of the spectra."""
    var dl = c_log(x[unsafe_offset=1] / x[unsafe_offset=0])
    if not (b - a > 0.0):
        var m = 0.5 * (a + b)
        if m < x[unsafe_offset=0] or m >= x[unsafe_offset=n - 1]:
            return
        var j = _interval(m, x, n, dl)
        N[unsafe_offset=j] += w
        En[unsafe_offset=j] += w * m
        return
    var lo = max(a, x[unsafe_offset=0])
    var hi = min(b, x[unsafe_offset=n - 1])
    if not (hi > lo):
        return
    var dens = w / (b - a)
    var ja = _interval(lo, x, n, dl)
    var jb = _interval(hi, x, n, dl)
    var xa = x[unsafe_offset=ja + 1]
    if ja == jb:
        xa = hi
    var d = dens * (xa - lo)
    N[unsafe_offset=ja] += d
    En[unsafe_offset=ja] += d * 0.5 * (lo + xa)
    if jb == ja:
        return
    var xb = x[unsafe_offset=jb]
    if hi > xb:
        d = dens * (hi - xb)
        N[unsafe_offset=jb] += d
        En[unsafe_offset=jb] += d * 0.5 * (xb + hi)
    var l = ja + 1 + size
    var r = jb + size
    while l < r:
        if (l & 1) == 1:
            T[unsafe_offset=l] += dens
            l += 1
        if (r & 1) == 1:
            r -= 1
            T[unsafe_offset=r] += dens
        l >>= 1
        r >>= 1


def _share_to_points(
    x: FPtr, n: Int, N: FPtr, En: FPtr, T: FPtr, size: Int, out_: FPtr
):
    """The products between x[j] and x[j + 1] go to these two grid points
    linearly in x, because this keeps their number and energy."""
    var k = 1
    while k < size:
        var s = T[unsafe_offset=k]
        T[unsafe_offset=2 * k] += s
        T[unsafe_offset=2 * k + 1] += s
        T[unsafe_offset=k] = 0.0
        k += 1
    for j in range(n - 1):
        var x0 = x[unsafe_offset=j]
        var x1 = x[unsafe_offset=j + 1]
        var d = T[unsafe_offset=size + j] * (x1 - x0)
        N[unsafe_offset=j] += d
        En[unsafe_offset=j] += d * 0.5 * (x0 + x1)
    for j in range(size):
        T[unsafe_offset=size + j] = 0.0
    for j in range(n):
        out_[unsafe_offset=j] = 0.0
    for j in range(n - 1):
        var nj = N[unsafe_offset=j]
        var ej = En[unsafe_offset=j]
        if nj == 0.0 and ej == 0.0:
            continue
        var x0 = x[unsafe_offset=j]
        var x1 = x[unsafe_offset=j + 1]
        var dx = x1 - x0
        out_[unsafe_offset=j] += (x1 * nj - ej) / dx
        out_[unsafe_offset=j + 1] += (ej - x0 * nj) / dx


struct NDecInitJob(Movable):
    var nh: Int
    var nl: Int
    var nn: Int
    var Eh: Vec
    var El: Vec
    var Enu: Vec
    var T: Vec
    var pe: Vec
    var Ev: Vec
    var w: Vec
    var Ke: Vec
    var Knu: Vec

    def __init__(out self, dat: AM3Arrays):
        self.nh = dat.nbins_had
        self.nl = dat.nbins_lep
        self.nn = dat.nbins_nu
        self.Eh = dat.egrid_had.copy()
        self.El = zeros(self.nl)
        for j in range(self.nl):
            self.El[j] = MASS_E * dat.egrid_lep[j]
        self.Enu = dat.egrid_nu.copy()
        self.T = zeros(N_REST)
        self.pe = zeros(N_REST)
        self.Ev = zeros(N_REST)
        self.w = zeros(N_REST)
        self.Ke = zeros(self.nl * self.nh)
        self.Knu = zeros(self.nn * self.nh)
        # The nodes use the substitution E = m_e + (E_0 - m_e) sin^2(pi u / 2)
        # of the kaon decays of kaons.mojo. With it, both distances from the
        # ends, T and Ev = E_0 - E, have full precision. The factor 0.5 halves
        # the weights of the rule, because u covers half the length of the
        # rule's interval.
        var gl = GLRules()
        var me = MASS_E
        var L = neutron_beta_endpoint() - me
        var tot = 0.0
        for n in range(N_REST):
            var s = gl.so[n]
            var c = gl.co[n]
            self.T[n] = L * s * s
            self.Ev[n] = L * c * c
            self.pe[n] = sqrt(self.T[n] * (self.T[n] + 2.0 * me))
            self.w[n] = (
                0.5
                * PI
                * L
                * s
                * c
                * gl.wo[n]
                * neutron_beta_density(self.T[n], self.Ev[n])
            )
            tot += self.w[n]
        for n in range(N_REST):
            self.w[n] /= tot


def _ndec_column(
    J: NDecInitJob,
    i: Int,
    xl: FPtr,
    xn: FPtr,
    N: FPtr,
    En: FPtr,
    T: FPtr,
    size: Int,
):
    var mn = MASS_N
    var me = MASS_E
    var En_n = J.Eh[i]
    var g = En_n / mn
    var beta = sqrt((g - 1.0) * (g + 1.0)) / g
    var omb = 1.0 / (g * g * (1.0 + beta))
    for j in range(J.nl):
        xl[unsafe_offset=j] = J.El[j] / En_n
    for j in range(J.nl):
        N[unsafe_offset=j] = 0.0
        En[unsafe_offset=j] = 0.0
    for n in range(N_REST):
        var p = J.pe[n]
        var E = me + J.T[n]
        # The form E - beta p = me^2 / (E + p) + (1 - beta) p has no
        # cancellation.
        var lo = (me * me / (E + p) + omb * p) / mn
        var hi = (E + beta * p) / mn
        _bin_box(lo, hi, J.w[n], xl, J.nl, N, En, T, size)
    _share_to_points(xl, J.nl, N, En, T, size, pd(J.Ke).unsafe_offset(i * J.nl))
    for j in range(J.nn):
        xn[unsafe_offset=j] = J.Enu[j] / En_n
    for j in range(J.nn):
        N[unsafe_offset=j] = 0.0
        En[unsafe_offset=j] = 0.0
    for n in range(N_REST):
        var Ev = J.Ev[n]
        _bin_box(
            omb * Ev / mn,
            (1.0 + beta) * Ev / mn,
            J.w[n],
            xn,
            J.nn,
            N,
            En,
            T,
            size,
        )
    _share_to_points(
        xn, J.nn, N, En, T, size, pd(J.Knu).unsafe_offset(i * J.nn)
    )


def ndec_init_work(
    job: Pointer[NDecInitJob, MutUntrackedOrigin], t: Int, nt: Int
):
    ref J = job[]
    var m = max(J.nl, J.nn)
    var xl = zeros(J.nl)
    var xn = zeros(J.nn)
    var N = zeros(m)
    var En = zeros(m)
    var size = 1
    while size < m - 1:
        size *= 2
    var T = zeros(2 * size)
    var i = t
    # The threads share J, and each writes only its own columns of the kernels.
    # So _ndec_column takes J read-only and writes through pointers: with J
    # mutable, each thread stores all fields of J back after each column.
    while i < J.nh:
        _ndec_column(J, i, pd(xl), pd(xn), pd(N), pd(En), pd(T), size)
        i += nt


struct NeutronDecay(Copyable, Movable):
    var verbose: Bool
    var K_e: MatD
    var K_nu: MatD
    var ps0: Vec
    var ps1: Vec
    var q_p: Vec
    var q_e: Vec
    var q_nu: Vec
    var w: Vec
    var nthreads: Int
    var built_nh: Int

    def __init__(out self, dat: AM3Arrays, verbose: Bool):
        self.verbose = verbose
        self.K_e = MatD()
        self.K_nu = MatD()
        self.ps0 = Vec()
        self.ps1 = Vec()
        self.q_p = Vec()
        self.q_e = Vec()
        self.q_nu = Vec()
        self.w = Vec()
        self.nthreads = 1
        self.built_nh = -1
        self.clear_internal_arrays(dat)

    def free_kernels(mut self):
        self.K_e = MatD()
        self.K_nu = MatD()
        self.ps0 = Vec()
        self.ps1 = Vec()
        self.built_nh = -1

    def ready(self, dat: AM3Arrays) -> Bool:
        return self.built_nh == dat.nbins_had

    def clear_internal_arrays(mut self, dat: AM3Arrays):
        resize_zero(self.q_p, dat.nbins_had)
        resize_zero(self.q_e, dat.nbins_lep)
        resize_zero(self.q_nu, dat.nbins_nu)

    def initialize_kernels(mut self, dat: AM3Arrays):
        var job = NDecInitJob(dat)
        parallel_run[ndec_init_work](job, min(self.nthreads, job.nh))
        var nh = dat.nbins_had
        self.K_e = MatD(dat.nbins_lep, nh)
        self.K_e.data = job.Ke.copy()
        self.K_e.analyze()
        self.K_nu = MatD(dat.nbins_nu, nh)
        self.K_nu.data = job.Knu.copy()
        self.K_nu.analyze()
        var f = neutron_beta_endpoint() / MASS_N
        self.ps0 = zeros(nh)
        self.ps1 = zeros(nh)
        for i in range(nh):
            var r = dat.egrid_had[i - 1] / dat.egrid_had[i] if i > 0 else c_exp(
                -dat.dlnE
            )
            self.ps1[i] = f / (1.0 - r)
            self.ps0[i] = 1.0 - self.ps1[i]
        self.built_nh = nh

    def Calc_NtoX(mut self, dat: AM3Arrays, rate: Vec):
        if self.verbose:
            print("computing neutron decay terms")
        self.clear_internal_arrays(dat)
        if not self.ready(dat):
            return
        var nh = dat.nbins_had
        resize_zero(self.w, nh)
        var w = pd(self.w)
        var n = pd(dat.n[P_neutrons])
        var r = pd(rate)
        for i in range(nh):
            w[unsafe_offset=i] = n[unsafe_offset=i] * r[unsafe_offset=i]
        if not any_nonzero(self.w):
            return
        var q = pd(self.q_p)
        var p0 = pd(self.ps0)
        var p1 = pd(self.ps1)
        for k in range(nh - 1):
            q[unsafe_offset=k] = (
                p0[unsafe_offset=k] * w[unsafe_offset=k]
                + p1[unsafe_offset=k + 1] * w[unsafe_offset=k + 1]
            )
        self.q_p[nh - 1] = self.ps0[nh - 1] * self.w[nh - 1]
        gemv_d(self.K_e, pd(self.w), 1.0, pd(self.q_e))
        gemv_d(self.K_nu, pd(self.w), 1.0, pd(self.q_nu))
