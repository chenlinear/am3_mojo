"""The decays at once of the pions below the hadron grid.

AM3's solver keeps hadron bins 0 and 1 empty (E < e^0.15 GeV = 1.16 GeV), so it
cannot follow these pions. They decay within 65 m (c tau gamma), and their
muons within 7.2 km. So the code turns them into their products at once. The
derivations are in tests/literature_checks/pp_low_energy/README.md.
  * pi+ -> mu+ nu_mu: in the pion frame, the muon has the momentum
    p* = (m_pi^2 - m_mu^2) / (2 m_pi) = 29.8 MeV, isotropic. Its helicity is
    -1, so its spin points against its momentum.
  * mu+ -> e+ nu_e anti-nu_mu: in the muon frame, with x = E / (m_mu / 2) and
    c the cosine to the muon's direction in the pion frame, the e+ and the
    anti-nu_mu have x^2 [(3 - 2x) - (2x - 1) c] and the nu_e has
    6 x^2 (1 - x)(1 + c) per unit x and c (V-A theory, massless products).
  * The boost along the muon's direction gives the energy E' = gamma* E (1 +
    beta* c) in the pion frame. Each product is isotropic there, because the
    muon's direction is. So the boost to the lab spreads E' evenly over
    [gamma_pi E' (1 - beta_pi), gamma_pi E' (1 + beta_pi)].
  * The chain of a pi- is the charge conjugate: its e- and nu_mu have the
    spectra of the e+ and anti-nu_mu above, and its anti-nu_e that of the
    nu_e.
  * pi0 -> gamma gamma: each photon has m_pi0 / 2 in the pion frame, so the
    two photons spread evenly over [E (1 - beta) / 2, E (1 + beta) / 2].

The quadrature in x and c puts each product between the two grid points around
it, with the shares that keep its number and energy. So the rows keep the
number of products and their energy exactly, whatever the quadrature.

Limits:
  * The code neglects the energy that the pions and their muons lose before
    they decay.
  * It neglects the decay pi+- -> e+- nu, and the Dalitz decay
    pi0 -> e+ e- gamma (1.174 %, decay/pion_dalitz.mojo).
"""

from std.math import sqrt
from am3_mojo.model.arrays import AM3Arrays
from am3_mojo.utils.buffers import (
    Vec,
    VecI,
    add_scaled,
    pd,
    resize_zero,
    zeros,
    zerosi,
)
from am3_mojo.utils.constants import MASS_MU, MASS_PI, MASS_PI0
from am3_mojo.utils.specfun import gauss_legendre

comptime SLOW_E = 0
comptime SLOW_NU_A = 1
comptime SLOW_NU_B = 2
comptime SLOW_NU_PI = 3
comptime SLOW_GAMMA = 4
comptime N_SLOW = 5
comptime NX = 32
comptime NC = 8


struct Points(Copyable, Movable):
    """The points of the energy grid must increase."""

    var e: Vec

    def __init__(out self, e: Vec):
        self.e = e.copy()

    def _below(self, E: Float64) -> Int:
        var lo = 0
        var hi = len(self.e)
        if hi == 0 or E < self.e[0]:
            return -1
        while hi - lo > 1:
            var m = (lo + hi) // 2
            if self.e[m] <= E:
                lo = m
            else:
                hi = m
        return lo

    def put(self, E: Float64, w: Float64, mut row: Vec):
        var k = self._below(E)
        var n = len(self.e)
        if k < 0 or k >= n - 1:
            if k == n - 1 and E == self.e[n - 1]:
                row[k] += w
            return
        var f = (E - self.e[k]) / (self.e[k + 1] - self.e[k])
        row[k] += (1.0 - f) * w
        row[k + 1] += f * w

    def put_box(self, E1: Float64, E2: Float64, w: Float64, mut row: Vec):
        if w == 0.0:
            return
        if E2 <= E1 * (1.0 + 1e-12):
            self.put(0.5 * (E1 + E2), w, row)
            return
        var n = len(self.e)
        var k = max(self._below(E1), 0)
        var density = w / (E2 - E1)
        var lo = E1
        if lo < self.e[0]:
            lo = min(self.e[0], E2)
        while lo < E2 and k < n - 1:
            var hi = min(self.e[k + 1], E2)
            if hi > lo:
                var num = density * (hi - lo)
                var mean = 0.5 * (hi + lo)
                var f = (mean - self.e[k]) / (self.e[k + 1] - self.e[k])
                row[k] += (1.0 - f) * num
                row[k + 1] += f * num
            lo = hi
            k += 1


struct SlowPionDecays(Movable):
    """rows[p] holds, for each pion node m, the products p of one decay on
    their grid: the e+- on the lepton grid [gamma], the neutrinos on the
    neutrino grid [GeV] and the photons on the photon grid [m_e c^2]. The
    products of a step [cm^-3 s^-1 per unit ln E] are pairs (e-, e+), nu
    (nu_e, anti-nu_e, nu_mu, anti-nu_mu of the muons), nu_pi (nu_mu of the
    pi+, anti-nu_mu of the pi-) and gamma."""

    var rows: List[List[Vec]]
    var lo: List[VecI]
    var built: Bool
    var pairs: List[Vec]
    var nu: List[Vec]
    var nu_pi: List[Vec]
    var gamma: Vec

    def __init__(out self):
        self.rows = List[List[Vec]]()
        self.lo = List[VecI]()
        self.built = False
        self.pairs = [Vec(), Vec()]
        self.nu = [Vec(), Vec(), Vec(), Vec()]
        self.nu_pi = [Vec(), Vec()]
        self.gamma = Vec()

    def free(mut self):
        self.rows = List[List[Vec]]()
        self.lo = List[VecI]()
        self.built = False

    def clear_products(mut self, dat: AM3Arrays):
        for k in range(2):
            resize_zero(self.pairs[k], dat.nbins_lep)
            resize_zero(self.nu_pi[k], dat.nbins_nu)
        for k in range(4):
            resize_zero(self.nu[k], dat.nbins_nu)
        resize_zero(self.gamma, dat.nbins_pho)

    def decay(
        mut self,
        dat: AM3Arrays,
        pip: Vec,
        pim: Vec,
        pi0: Vec,
        pions: Bool,
        muons: Bool,
        photons: Bool,
    ):
        self.clear_products(dat)
        if not self.built:
            return
        var r = 1.0 / dat.dlnE
        # The sums go into local arrays, because add reads self.
        var e: List[Vec] = [zeros(dat.nbins_lep), zeros(dat.nbins_lep)]
        var nu = List[Vec]()
        for _ in range(4):
            nu.append(zeros(dat.nbins_nu))
        var nu_pi: List[Vec] = [zeros(dat.nbins_nu), zeros(dat.nbins_nu)]
        var g = zeros(dat.nbins_pho)
        if pions:
            self.add(SLOW_NU_PI, pip, nu_pi[0], r)
            self.add(SLOW_NU_PI, pim, nu_pi[1], r)
            if muons:
                self.add(SLOW_E, pim, e[0], r)
                self.add(SLOW_E, pip, e[1], r)
                self.add(SLOW_NU_B, pip, nu[0], r)
                self.add(SLOW_NU_B, pim, nu[1], r)
                self.add(SLOW_NU_A, pim, nu[2], r)
                self.add(SLOW_NU_A, pip, nu[3], r)
        if photons:
            self.add(SLOW_GAMMA, pi0, g, r)
        self.pairs = e^
        self.nu = nu^
        self.nu_pi = nu_pi^
        self.gamma = g^

    @staticmethod
    def _trim(row: Vec, mut lo: Int) -> Vec:
        var a = 0
        var b = len(row)
        while a < b and row[a] == 0.0:
            a += 1
        while b > a and row[b - 1] == 0.0:
            b -= 1
        lo = a
        var out = zeros(b - a)
        for i in range(b - a):
            out[i] = row[a + i]
        return out^

    def build(
        mut self,
        nodes_c: Vec,
        nodes_0: Vec,
        leptons: Points,
        neutrinos: Points,
        photons: Points,
        m_e: Float64,
    ):
        self.rows = List[List[Vec]]()
        self.lo = List[VecI]()
        for p in range(N_SLOW):
            var n = len(nodes_0) if p == SLOW_GAMMA else len(nodes_c)
            var lows = zerosi(n)
            var per_node = List[Vec](capacity=n)
            for m in range(n):
                var row: Vec
                if p == SLOW_GAMMA:
                    row = SlowPionDecays._node_row(p, nodes_0[m], photons, m_e)
                elif p == SLOW_E:
                    row = SlowPionDecays._node_row(p, nodes_c[m], leptons, m_e)
                else:
                    row = SlowPionDecays._node_row(
                        p, nodes_c[m], neutrinos, 1.0
                    )
                var first = 0
                var kept = SlowPionDecays._trim(row, first)
                lows[m] = first
                per_node.append(kept^)
            self.rows.append(per_node^)
            self.lo.append(lows^)
        self.built = True

    @staticmethod
    def _node_row(p: Int, E: Float64, pts: Points, unit: Float64) -> Vec:
        var xq = Vec()
        var xw = Vec()
        gauss_legendre(NX, xq, xw)
        var cq = Vec()
        var cw = Vec()
        gauss_legendre(NC, cq, cw)
        var p_star = (MASS_PI * MASS_PI - MASS_MU * MASS_MU) / (2.0 * MASS_PI)
        var e_mu = (MASS_PI * MASS_PI + MASS_MU * MASS_MU) / (2.0 * MASS_PI)
        var g_mu = e_mu / MASS_MU
        var b_mu = p_star / e_mu
        var W = 0.5 * MASS_MU
        var mass = MASS_PI0 if p == SLOW_GAMMA else MASS_PI
        var g = max(E / mass, 1.0)
        var bg = sqrt(max((g - 1.0) * (g + 1.0), 0.0))
        # gamma (1 - beta) = 1 / [gamma (1 + beta)] has no cancellation.
        var hi_f = g + bg
        var lo_f = 1.0 / hi_f
        var row = zeros(len(pts.e))
        if p == SLOW_GAMMA:
            var h = 0.5 * MASS_PI0 / unit
            pts.put_box(h * lo_f, h * hi_f, 2.0, row)
        elif p == SLOW_NU_PI:
            var h = p_star / unit
            pts.put_box(h * lo_f, h * hi_f, 1.0, row)
        else:
            for i in range(NX):
                var x = 0.5 * (xq[i] + 1.0)
                for k in range(NC):
                    var c = cq[k]
                    var dens: Float64
                    if p == SLOW_NU_B:
                        dens = 6.0 * x * x * (1.0 - x) * (1.0 + c)
                    else:
                        dens = x * x * ((3.0 - 2.0 * x) - (2.0 * x - 1.0) * c)
                    var w = 0.5 * xw[i] * cw[k] * dens
                    var e1 = g_mu * W * x * (1.0 + b_mu * c) / unit
                    pts.put_box(e1 * lo_f, e1 * hi_f, w, row)
        return row^

    def add(self, p: Int, pions: Vec, mut out: Vec, scale: Float64 = 1.0):
        for m in range(len(pions)):
            var w = scale * pions[m]
            if w == 0.0:
                continue
            add_scaled(
                pd(out).unsafe_offset(self.lo[p][m]),
                pd(self.rows[p][m]),
                len(self.rows[p][m]),
                w,
            )
