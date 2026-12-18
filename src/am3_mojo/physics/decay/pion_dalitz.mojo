"""The Dalitz decay pi0 -> e+ e- gamma, the second decay mode of the pi0
(PDG 2026: (1.174 +- 0.035) %).

The spectra follow Kroll & Wada (1955, Phys. Rev. 98, 1355, eqs. 8 and 13).
The form factor of the pi0 gamma gamma* vertex has its linear form 1 + a x
(PDG 2026, pi0 listing, p. 6). Here x = s / m_pi0^2, and s is the squared mass
of the pair.
tests/literature_checks/pion_dalitz/README.md holds the derivations.

The direct photons of the pp collisions (proton_proton/photons.mojo) come
without their pi0. For them, the pair takes the place of a photon and has the
energy of that photon. This is the limit of a pair of no mass. The mean of x is
0.033, so the pairs get 3 % too little energy this way.

Limits:
  * The pi0 is fast (E >> m_pi0), as for its decay into two photons.
  * The code leaves out the radiative corrections to the spectrum, the double
    Dalitz decay pi0 -> e+ e- e+ e- (3.3e-5) and pi0 -> e+ e- (6.5e-8).
  * Only the pi0 has the mode. The code leaves out the Dalitz decays of the eta
    and of the other mesons.
"""

from std.math import floor, sqrt
from am3_mojo.utils.buffers import Vec, zeros
from am3_mojo.utils.constants import MASS_E, MASS_PI0
from am3_mojo.utils.libm import c_exp, c_expm1, c_log
from am3_mojo.utils.specfun import gauss_legendre

# PDG 2026, pi0 listing, p. 2, pi0 DECAY MODES: e+ e- gamma
# (1.174 +- 0.035) % (2 gamma: (98.823 +- 0.034) %)
comptime BR_PI0_DALITZ = 0.01174
# PDG 2026, pi0 listing, p. 6, LINEAR COEFFICIENT OF pi0 ELECTROMAGNETIC FORM
# FACTOR: (3.32 +- 0.29) x 10^-2, OUR AVERAGE
comptime PI0_FORM_FACTOR_SLOPE = 0.0332
comptime DALITZ_MASS_PANELS = 64


def dalitz_mass_weight(w: Float64) -> Float64:
    """The argument is w = ln(x / 4 r^2), with r = m_e / m_pi0, so
    4 r^2 / x = e^-w in the rate."""
    var x = 4.0 * MASS_E * MASS_E / (MASS_PI0 * MASS_PI0) * c_exp(w)
    if w <= 0.0 or x >= 1.0:
        return 0.0
    var ff = 1.0 + PI0_FORM_FACTOR_SLOPE * x
    return (
        (1.0 - x)
        * (1.0 - x)
        * (1.0 - x)
        * (1.0 + 0.5 * c_exp(-w))
        * sqrt(-c_expm1(-w))
        * ff
        * ff
    )


def _angle_primitive(c: Float64, e: Float64) -> Float64:
    var p = (1.0 + e) * (c + 1.0) + (1.0 - e) * (c * c * c + 1.0) / 3.0
    return p / (2.0 * (1.0 + e) + 2.0 * (1.0 - e) / 3.0)


struct _UniformBins(Movable):
    """The struct holds the bins of a table of dalitz_tables. `add` takes an
    even distribution between a and b, of the weight w. It gives each bin the
    share of this distribution that lies in the bin."""

    var F: Vec
    var G: Vec
    var dlnE: Float64
    var last: Int

    def __init__(out self, K: Int, dlnE: Float64):
        self.F = zeros(K)
        self.G = zeros(K + 1)
        self.dlnE = dlnE
        self.last = 0

    def _bin(self, v: Float64) -> Int:
        var K = len(self.F)
        if v <= 0.0:
            return K
        return min(max(Int(floor(-c_log(v) / self.dlnE + 0.5)), 0), K)

    def _hi(self, q: Int) -> Float64:
        return min(c_exp(-(Float64(q) - 0.5) * self.dlnE), 1.0)

    def add(mut self, a: Float64, b: Float64, w: Float64):
        var K = len(self.F)
        if b <= a or b <= 0.0:
            return
        var qb = self._bin(b)
        var qa = self._bin(a)
        if qb >= K:
            return
        self.last = max(self.last, qa)
        if qa == qb:
            self.F[qb] += w
            return
        var d = w / (b - a)
        self.F[qb] += d * (b - self._hi(qb + 1))
        if qa < K:
            self.F[qa] += d * (self._hi(qa) - a)
        self.G[qb + 1] += d
        self.G[qa] -= d

    def finish(mut self, mut out_: Vec):
        var run = 0.0
        for q in range(len(out_)):
            # No distribution reaches the bins after `last`. The sum of G is 0
            # there, but its rounding can make it negative.
            run = run + self.G[q] if q <= self.last else 0.0
            out_[q] = self.F[q] + run * (self._hi(q) - self._hi(q + 1))


def dalitz_tables(dlnE: Float64, mut Fg: Vec, mut Fe: Vec, mut Fz: Vec):
    """The mass of the pair has Gauss-Legendre nodes in t = w^(1/2), because
    the rate has no root at the threshold in t. Here w = ln(s / 4 m^2), and m
    is the electron mass. For Fe, the panels of the angle end where the largest
    energy of the e+ crosses an edge of a bin. The share of the e+ in the bin
    has a kink there. For Fz, the integral over the angle is exact."""
    for q in range(len(Fz)):
        Fz[q] = 0.0
    var bg = _UniformBins(len(Fg), dlnE)
    var be = _UniformBins(len(Fe), dlnE)
    var gx = Vec()
    var gw = Vec()
    gauss_legendre(8, gx, gw)
    var r = MASS_E / MASS_PI0
    var t_max = sqrt(-2.0 * c_log(2.0 * r))
    var h = t_max / Float64(DALITZ_MASS_PANELS)
    var ws = zeros(8 * DALITZ_MASS_PANELS)
    var ts = zeros(8 * DALITZ_MASS_PANELS)
    var norm = 0.0
    for a in range(DALITZ_MASS_PANELS):
        for k in range(8):
            var t = (Float64(a) + 0.5 + 0.5 * gx[k]) * h
            var v = 0.5 * h * gw[k] * dalitz_mass_weight(t * t) * 2.0 * t
            ts[8 * a + k] = t
            ws[8 * a + k] = v
            norm += v
    var cuts = Vec()
    for n in range(len(ws)):
        var w = ts[n] * ts[n]
        var x = 4.0 * r * r * c_exp(w)
        var e = c_exp(-w)
        var beta = sqrt(-c_expm1(-w))
        var p = ws[n] / norm
        bg.add(0.0, 1.0 - x, p)
        var B0 = 0.5 * (1.0 + x)
        var B1 = 0.5 * (1.0 - x) * beta
        cuts.clear()
        cuts.append(1.0)
        for k in range(1, len(Fe)):
            var c = (c_exp(-(Float64(k) - 0.5) * dlnE) - B0) / B1
            if c <= -1.0:
                break
            if c < 1.0:
                cuts.append(c)
        cuts.append(-1.0)
        var cn = 2.0 * (1.0 + e) + 2.0 * (1.0 - e) / 3.0
        for a in range(len(cuts) - 1):
            var mid = 0.5 * (cuts[a] + cuts[a + 1])
            var half = 0.5 * (cuts[a] - cuts[a + 1])
            for k in range(8):
                var c = mid + half * gx[k]
                var pc = half * gw[k] * (1.0 + c * c + e * (1.0 - c * c)) / cn
                var es = 0.5 * (B0 + B1 * c)
                var ps = sqrt(max(es * es - r * r, 0.0))
                be.add(es - ps, es + ps, p * pc)
        for q in range(len(Fz)):
            var z2 = min(c_exp(-(Float64(q) - 0.5) * dlnE), 1.0)
            var z1 = c_exp(-(Float64(q) + 0.5) * dlnE)
            var c2 = min(max((2.0 * z2 - 1.0) / beta, -1.0), 1.0)
            var c1 = min(max((2.0 * z1 - 1.0) / beta, -1.0), 1.0)
            if c2 > c1:
                Fz[q] += p * (_angle_primitive(c2, e) - _angle_primitive(c1, e))
            if c1 <= -1.0:
                break
    bg.finish(Fg)
    be.finish(Fe)


def table_bin(ratio: Float64, dlnE: Float64) -> Int:
    var q = Int(floor(-c_log(ratio) / dlnE + 0.5))
    return q if q >= 0 else -1
