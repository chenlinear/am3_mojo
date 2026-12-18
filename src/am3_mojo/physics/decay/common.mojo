"""Several decays of physics/decay/ share the parts of this file. The file holds
no process of its own, so it has no switch."""

from std.math import floor, sqrt
from am3_mojo.utils.buffers import FPtr, Vec, zeros
from am3_mojo.utils.constants import PI
from am3_mojo.utils.libm import c_cos, c_exp, c_log, c_sin
from am3_mojo.utils.specfun import gauss_legendre


def _sized(mut sets: List[Vec], n: Int, size: Int):
    while len(sets) < n:
        sets.append(zeros(size))
    for k in range(len(sets)):
        if len(sets[k]) != size:
            sets[k] = zeros(size)


# The densities are low-order polynomials along a Dalitz line, so the
# Gauss-Legendre rule with these points is exact.
comptime N_DALITZ = 24
comptime N_REST = 256


def _sin2_angles(x: Vec, mut s: Vec, mut c: Vec):
    """The decay tables use the nodes of a rule in every bin. The code takes
    their sines and cosines once per rule, which saves a fifth of the time of
    charm_decay_tables."""
    s = zeros(len(x))
    c = zeros(len(x))
    for n in range(len(x)):
        var a = 0.25 * PI * (x[n] + 1.0)
        s[n] = c_sin(a)
        c[n] = c_cos(a)


def _sin2_node(
    s: Float64, c: Float64, w: Float64, lo: Float64, hi: Float64
) -> Tuple[Float64, Float64]:
    """The substitution E = lo + (hi - lo) sin^2(pi u / 2), u in [0, 1],
    absorbs square-root edges at both ends."""
    var L = hi - lo
    # The code takes E from the nearer end, so that E - lo and hi - E keep their
    # precision.
    var E = lo + L * s * s if s < c else hi - L * c * c
    return (E, 0.5 * PI * L * s * c * w)


struct GLRules(Copyable, Movable):
    var xi: Vec
    var wi: Vec
    var xo: Vec
    var wo: Vec
    var so: Vec
    var co: Vec

    def __init__(out self):
        self.xi = Vec()
        self.wi = Vec()
        self.xo = Vec()
        self.wo = Vec()
        self.so = Vec()
        self.co = Vec()
        gauss_legendre(N_DALITZ, self.xi, self.wi)
        gauss_legendre(N_REST, self.xo, self.wo)
        _sin2_angles(self.xo, self.so, self.co)

    def rest_node(
        self, n: Int, m: Float64, Emax: Float64
    ) -> Tuple[Float64, Float64]:
        """The Dalitz line of the energy E of a product of mass m has a length
        proportional to p p_j'. Here p is the momentum of the product, and p_j'
        is that of a second product in the rest frame of the other two. The
        length vanishes like a square root at E = m if the product is massive,
        and at E = Emax if the other two are. At the other edges, it vanishes
        linearly. The substitution of _sin2_node turns the square roots into
        sines and cosines of pi u / 2, and the linear edges into their
        squares."""
        return _sin2_node(self.so[n], self.co[n], self.wo[n], m, Emax)


@inline(.always)
def l3_density(
    M: Float64,
    mpi: Float64,
    ml: Float64,
    Epi: Float64,
    El: Float64,
    Fp: Float64,
    Fm: Float64,
    pol: Bool,
) -> Float64:
    var Enu = M - Epi - El
    var t = M * M + mpi * mpi - 2.0 * M * Epi
    var Kl = M * El
    var Knu = M * Enu
    var pil = 0.5 * (M * M - 2.0 * M * Enu - mpi * mpi - ml * ml)
    var pinu = 0.5 * (M * M + ml * ml - 2.0 * M * El - mpi * mpi)
    var lnu = 0.5 * (t - ml * ml)
    var nuH = Fp * (Knu + pinu) + Fm * (Knu - pinu)
    var lH = Fp * (Kl + pil) + Fm * (Kl - pil)
    var H2 = (
        Fp * Fp * (M * M + mpi * mpi + 2.0 * M * Epi)
        + 2.0 * Fp * Fm * (M * M - mpi * mpi)
        + Fm * Fm * t
    )
    if not pol:
        return 2.0 * nuH * lH - H2 * lnu
    var pl = sqrt(max(El * El - ml * ml, 1e-300))
    var ppi2 = Epi * Epi - mpi * mpi
    var pnu2 = Enu * Enu
    var ppi_pl = 0.5 * (pnu2 - ppi2 - pl * pl)
    var pnu_pl = 0.5 * (ppi2 - pnu2 - pl * pl)
    var Ks = M * pl / ml
    var pis = (Epi * pl - El * ppi_pl / pl) / ml
    var nus = (Enu * pl - El * pnu_pl / pl) / ml
    var Hs = Fp * (Ks + pis) + Fm * (Ks - pis)
    return ml * (2.0 * nuH * Hs - H2 * nus)


def _emax(M: Float64, mi: Float64, others: Float64) -> Float64:
    return (M * M + mi * mi - others * others) / (2.0 * M)


def _dalitz_line(
    M: Float64, mi: Float64, mj: Float64, mk: Float64, E: Float64
) -> Tuple[Float64, Float64]:
    var P = sqrt(max(E * E - mi * mi, 0.0))
    var mjk2 = M * M + mi * mi - 2.0 * M * E
    var mjk = sqrt(max(mjk2, 1e-300))
    var Ejs = (mjk2 + mj * mj - mk * mk) / (2.0 * mjk)
    var pjs = sqrt(max(Ejs * Ejs - mj * mj, 0.0))
    var lo = ((M - E) * Ejs - P * pjs) / mjk
    var hi = ((M - E) * Ejs + P * pjs) / mjk
    return (lo, hi)


def _bin_node(
    M: Float64,
    m: Float64,
    E: Float64,
    wg: Float64,
    wG: Float64,
    xc: Vec,
    dlnE: Float64,
    mut N: FPtr,
    mut En: FPtr,
):
    var K = len(xc) - 1
    var p = sqrt(max(E * E - m * m, 0.0))
    if p <= 0.0:
        return
    var a = (E - p) / M
    var b = (E + p) / M
    var dens = M / (2.0 * p)
    var qlo = max(0, Int(floor(-c_log(b) / dlnE)) - 1)
    var qhi = K - 1
    if a > 0.0:
        qhi = min(K - 1, Int(floor(-c_log(a) / dlnE)) + 1)
    var c1 = E / p
    var c2 = m * m / (p * M)
    for q in range(qlo, qhi + 1):
        var x2 = min(b, xc[q])
        var x1 = max(a, xc[q + 1])
        if x2 <= x1:
            continue
        var L1 = x2 - x1
        var L2 = 0.5 * (x2 - x1) * (x2 + x1)
        var n = wg * L1
        var e = wg * L2
        if wG != 0.0:
            n += wG * (c1 * L1 - c2 * c_log(x2 / x1))
            e += wG * (c1 * L2 - c2 * L1)
        N[unsafe_offset=q] += dens * n
        En[unsafe_offset=q] += dens * e


def _bins_to_table(N: Vec, En: Vec, off: Int, xc: Vec, dlnE: Float64) -> Vec:
    """The function shares the products between x_(q+1) and x_q linearly in x,
    because this keeps their number and energy. Both shares are positive,
    because the mean x of the products of a bin, En / N, lies in the bin."""
    var K = len(xc) - 1
    var C = zeros(K + 1)
    for q in range(K):
        var n = N[off + q]
        var e = En[off + q]
        var dx = xc[q] - xc[q + 1]
        C[q] += (e - xc[q + 1] * n) / dx / dlnE
        C[q + 1] += (xc[q] * n - e) / dx / dlnE
    return C^


def _fraction_grid(dlnE: Float64, K: Int) -> Vec:
    var xc = zeros(K + 1)
    for k in range(K + 1):
        xc[k] = c_exp(-Float64(k) * dlnE)
    return xc^
