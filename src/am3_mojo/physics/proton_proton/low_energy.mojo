"""The pions of pp collisions of protons below about 11 GeV.

AM3's delta approximation gives a proton of energy E_p its pions at
E_pi = K_pi (E_p - m_p). Below E_hole = m_p + e^0.15 GeV / K_pi = 11.48 GeV,
the charged pions fall into hadron bins 0 and 1, which the solver keeps empty.
The pi0 decay at once, so those of bins 0 and 1 make photons. But none come
from protons below m_p + e^-0.05 GeV / K_pi, the lower edge of bin 0. So these
protons lose energy to pp collisions but make few products (P13). This module
gives them the pions of a model for low energies. The derivations are in
tests/literature_checks/pp_low_energy/README.md.
  * The pi0 cross section is that of Kafexhiu et al. (2014), which AM3's pp
    photons take (PPPhotons.sigma_pi).
  * The pi+ and pi- cross sections are sigma_pi0 times a ratio R. Below
    T_p = 1 GeV, one pion comes from the Delta(1232), whose isospin gives
    pi+ : pi0 = 5 : 1 and no pi-. Above 2 GeV, R is the ratio of the fits of
    Blattnig et al. (2000, eqs. 29-31). In between, ln R is linear in ln T_p
    (R_- goes linearly from 0 at the pi+ pi- threshold).
  * Below T_p = 3 GeV, the pions have the spectrum of the isobar model of
    Stecker (1970), as Moskalenko & Strong (1998, eqs. B1-B2) give it. The
    Delta moves forwards or backwards in the center-of-mass frame, and decays
    isotropically. Above 7 GeV, they have the spectra of Blattnig et al.
    (eqs. 24, 26 and 28). In between, the spectrum goes linearly in T_p from
    one to the other, as in Moskalenko & Strong.
  * A collision rate is n_H sigma beta_p c, with the proton's speed.

The code normalizes each shape to one pion, so the cross sections alone set
the number of pions. The pions at or above e^0.15 GeV go onto the hadron grid.
The code puts the others on the nodes of nodes_charged and nodes_neutral, from
which they decay at once (decay/slow_pions.mojo).

Limits:
  * The ratio R_+ = 5 holds for one pion of a Delta. Between T_p = 0.56 and
    1 GeV, sigma_pi0 also holds the channels with two pions, whose charges
    differ. The model gives them the same ratio.
  * The model starts the pi+ at the threshold of the pi0. With the mass of the
    neutron, their own threshold is T_p = 0.2923 GeV.
  * The beam takes the neutrons as protons, as AM3's pp collisions do.
  * The muons of the pions on the grid follow AM3's decay of the pions
    (decay/pions.mojo). A fast pion gives its muon from 57 % to 100 % of its
    energy. So a pion just above e^0.15 GeV makes some of its muons below this
    edge, and AM3's kernel of the pion decay drops them. These pions lose the
    e+-, the nu_e or anti-nu_e and the second muon neutrino of their muons.
    They keep the neutrino of the pion. Without this loss, each muon neutrino
    of a decay pi+- -> mu+- nu has one electron neutrino of a muon decay. For
    the protons of one T_p, the first then outnumber the second by 4.4 % at
    T_p = 2.38 GeV, 8.1 % at 3.54 GeV and 23 % at 10.1 GeV. The last value is
    for the proton bin 24, which the edge E_hole cuts. Above the edge, its
    protons follow the delta approximation, which puts their pions into bin 2,
    just above the grid's lower edge.
"""

from std.builtin.globals import global_constant
from std.math import sqrt
from am3_mojo.model.arrays import AM3Arrays
from am3_mojo.physics.proton_proton.photons import PPPhotons
from am3_mojo.utils.buffers import (
    Vec,
    add_scaled,
    fill_zero,
    pd,
    resize_zero,
    zeros,
)
from am3_mojo.utils.constants import (
    C_LIGHT,
    MASS_P,
    MASS_PI,
    MASS_PI0,
    MILLIBARN,
)
from am3_mojo.utils.libm import c_atan, c_exp, c_log, c_pow, c_tan
from am3_mojo.utils.specfun import gauss_legendre

comptime N_SUB = 43  # The nodes below the grid are about 0.05 apart in ln E.
comptime T_DELTA: Float64 = 1.0
comptime T_RATIO: Float64 = 2.0
comptime T_ISOBAR: Float64 = 3.0
comptime T_SCALING: Float64 = 7.0
# PDG 2026, Delta(1232) listing: Breit-Wigner mass 1230-1234 MeV and full
# width 114-120 MeV, OUR ESTIMATE. The isobar model takes the centers, and the
# half width Gamma / 2 as its Gamma.
comptime M_DELTA: Float64 = 1.232
comptime GAMMA_DELTA: Float64 = 0.5 * 0.117
comptime N_MASS = 48

# The arrays hold the fits of Blattnig et al. (2000), eqs. 24, 26 and 28
# (their Tables).
comptime BL_PI0: Array[Float64, 17] = [
    1.3e-10,
    -2.86,
    4.27e-9,
    -2.4,
    22.3,
    -1.87,
    1.28,
    -1.25,
    -33.2,
    0.0938,
    -23.6,
    0.0313,
    2.5e6,
    0.25,
    60322.0,
    1.07,
    -67.5,
]
comptime BL_PIP: Array[Float64, 17] = [
    4.5e-11,
    -2.98,
    1.18e-9,
    -2.55,
    22.3,
    -0.765,
    -35.3,
    0.0938,
    -22.5,
    0.0313,
    2.5e6,
    0.25,
    60322.0,
    1.18,
    -72.2,
    0.941,
    0.1,
]
comptime BL_PIM: Array[Float64, 17] = [
    2.39e-10,
    -2.8,
    1.14e-8,
    -2.3,
    22.3,
    -2.23,
    -31.3,
    0.0938,
    -24.9,
    0.0313,
    2.5e6,
    0.25,
    60322.0,
    1.1,
    -65.9,
    -9.39,
    -1.25,
]

comptime PIP = 0
comptime PI0 = 1
comptime PIM = 2


def blattnig_total(c: Int, T: Float64) -> Float64:
    """The pion cross sections [mb] are those of Blattnig et al.,
    eqs. 29-31."""
    if c == PI0:
        return 1.0 / (0.007 + 0.1 * c_log(T) / T + 0.3 / (T * T))
    if c == PIP:
        return 1.0 / (0.00717 + 0.0652 * c_log(T) / T + 0.162 / (T * T))
    return 1.0 / (0.00456 + 0.0846 / sqrt(T) + 0.577 / (T * sqrt(T)))


def blattnig_spectrum(c: Int, T: Float64, Tpi: Float64) -> Float64:
    """The spectrum dsigma/dE [mb/GeV] is that of Blattnig et al., eqs. 24, 26
    and 28."""
    if c == PI0:
        ref B = global_constant[BL_PI0]()
        var F2 = B[0] * c_pow(Tpi, B[1]) + B[2] * c_pow(T, B[3])
        var F1 = c_exp(
            B[4]
            + B[5] / sqrt(T)
            + B[6] * c_pow(T, B[7])
            + B[8] * c_pow(Tpi, B[9])
            + B[10] * c_pow(Tpi, B[11])
        )
        return B[12] * c_pow(Tpi, B[13]) * F1 / F2 + B[14] * c_pow(
            Tpi, B[15]
        ) * c_exp(B[16] * sqrt(Tpi))
    if c == PIP:
        return _blattnig_charged(global_constant[BL_PIP](), T, Tpi)
    return _blattnig_charged(global_constant[BL_PIM](), T, Tpi)


def _blattnig_charged(
    D: Array[Float64, 17], T: Float64, Tpi: Float64
) -> Float64:
    var F2 = D[0] * c_pow(Tpi, D[1]) + D[2] * c_pow(T, D[3])
    var F1 = c_exp(
        D[4]
        + D[5] / sqrt(T)
        + D[6] * c_pow(Tpi, D[7])
        + D[8] * c_pow(Tpi, D[9])
    )
    return D[10] * c_pow(Tpi, D[11]) * F1 / F2 + D[12] * c_pow(
        Tpi, D[13]
    ) * c_exp(D[14] * sqrt(Tpi) + D[15] * c_pow(T, D[16]))


def charge_ratio(c: Int, T: Float64) -> Float64:
    """The module docstring gives the ratio R = sigma_c / sigma_pi0 for
    c = PIP or PIM."""
    if c == PI0:
        return 1.0
    # The pi+ pi- pair needs 2 m_p + 2 m_pi in the center-of-mass frame.
    var t2 = (2.0 * MASS_PI) * (2.0 * MASS_PI + 4.0 * MASS_P) / (2.0 * MASS_P)
    var r_hi = blattnig_total(c, T_RATIO) / blattnig_total(PI0, T_RATIO)
    if T >= T_RATIO:
        return blattnig_total(c, T) / blattnig_total(PI0, T)
    if c == PIP:
        if T <= T_DELTA:
            return 5.0
        var u = c_log(T / T_DELTA) / c_log(T_RATIO / T_DELTA)
        return c_exp((1.0 - u) * c_log(5.0) + u * c_log(r_hi))
    if T <= t2:
        return 0.0
    return r_hi * (T - t2) / (T_RATIO - t2)


def pion_max_energy(T: Float64, m_pi: Float64) -> Float64:
    """The lab energy of a pion of pp -> p p pi is largest where the pion
    takes the largest center-of-mass momentum and moves forwards. The two
    protons are then at rest together."""
    var s = 2.0 * MASS_P * (T + 2.0 * MASS_P)
    var rs = sqrt(s)
    var e_cm = (s + m_pi * m_pi - 4.0 * MASS_P * MASS_P) / (2.0 * rs)
    var p_cm = sqrt(max(e_cm * e_cm - m_pi * m_pi, 0.0))
    var g = (T + 2.0 * MASS_P) / rs
    var bg = sqrt(max(g * g - 1.0, 0.0))
    return g * e_cm + bg * p_cm


struct PPLowEnergy(Movable):
    """rows[c][j] holds the pions of charge c of one collision of a proton of
    bin j. Their points are those of _points(c): first the nodes below the
    grid, then the hadron grid points from bin 2 on. The pions of a row sum to
    one pion."""

    var built: Bool
    var nh: Int
    var K_pi: Float64
    var E_trans: Float64
    var model: Int
    var top_bin: Int
    var j_top: List[Int]
    var nodes_charged: Vec
    var nodes_neutral: Vec
    var rate: List[Vec]
    var rows: List[List[Vec]]
    var qpip: Vec
    var qpim: Vec
    var qpi0: Vec
    var sub_p: Vec
    var sub_m: Vec
    var sub_0: Vec

    def __init__(out self):
        self.built = False
        self.nh = 0
        self.K_pi = 0.0
        self.E_trans = 0.0
        self.model = -1
        self.top_bin = 0
        self.j_top = [-1, -1, -1]
        self.nodes_charged = Vec()
        self.nodes_neutral = Vec()
        self.rate = List[Vec]()
        self.rows = List[List[Vec]]()
        self.qpip = Vec()
        self.qpim = Vec()
        self.qpi0 = Vec()
        self.sub_p = zeros(N_SUB)
        self.sub_m = zeros(N_SUB)
        self.sub_0 = zeros(N_SUB)

    def free(mut self):
        self.built = False
        self.rows = List[List[Vec]]()
        self.rate = List[Vec]()

    def clear_products(mut self, dat: AM3Arrays):
        resize_zero(self.qpip, dat.nbins_had)
        resize_zero(self.qpim, dat.nbins_had)
        resize_zero(self.qpi0, dat.nbins_had)
        fill_zero(self.sub_p)
        fill_zero(self.sub_m)
        fill_zero(self.sub_0)

    @staticmethod
    def floor_energy(dat: AM3Arrays) -> Float64:
        """The floor is the lower edge of hadron bin 2 [GeV], because the
        solver keeps the bins below empty."""
        return c_exp(1.5 * dat.dlnE)

    @staticmethod
    def hole_edges(
        dat: AM3Arrays, K_pi: Float64, E_trans: Float64
    ) -> Tuple[Float64, Float64]:
        """The edges are the proton energies [GeV] below which AM3 makes no
        charged pions, and no pi0, on the grid. AM3's kernel gives the protons
        above E_trans / 5 only the pions from K_pi E_trans up, so the model's
        rows of these protons stop there (build). Where the kernel's pions
        start below the hadron bin 2 (E_trans up to 14.88 GeV), both edges are
        E_trans / 5."""
        # `first` is the first bin of the kernel's pions, i_trans of build.
        # Where it is below the bin 2, the kernel takes the protons above
        # E_trans / 5 with a loss that pays for no pions below the grid.
        # Without the cap, the pions of the model come on top of this loss.
        var e_first = E_trans * K_pi
        var first = Int(c_log(e_first) / dat.dlnE) if e_first > 1.0 else 0
        if not (K_pi > 0.0) or first < 2:
            var cap = E_trans / 5.0
            return (cap, cap)
        var charged = MASS_P + PPLowEnergy.floor_energy(dat) / K_pi
        var neutral = MASS_P + c_exp(-0.5 * dat.dlnE) / K_pi
        return (charged, neutral)

    @staticmethod
    def sub_nodes(m_pi: Float64, top: Float64) -> Vec:
        var v = zeros(N_SUB)
        var h = c_log(top / m_pi) / Float64(N_SUB - 1)
        for m in range(N_SUB):
            v[m] = m_pi * c_exp(Float64(m) * h)
        v[N_SUB - 1] = top
        return v^

    def _points(self, dat: AM3Arrays, c: Int) -> Vec:
        var pts = zeros(N_SUB + self.top_bin - 1)
        for m in range(N_SUB):
            pts[m] = (
                self.nodes_neutral[m] if c == PI0 else self.nodes_charged[m]
            )
        for i in range(2, self.top_bin + 1):
            pts[N_SUB + i - 2] = dat.egrid_had[i]
        return pts^

    @staticmethod
    def _put(pts: Vec, E: Float64, w: Float64, mut row: Vec):
        """A pion at E goes to the two points around it, with the shares that
        keep its number and energy."""
        var n = len(pts)
        if E <= pts[0]:
            row[0] += w
            return
        if E >= pts[n - 1]:
            row[n - 1] += w
            return
        var lo = 0
        var hi = n - 1
        while hi - lo > 1:
            var m = (lo + hi) // 2
            if pts[m] <= E:
                lo = m
            else:
                hi = m
        var f = (E - pts[lo]) / (pts[lo + 1] - pts[lo])
        row[lo] += (1.0 - f) * w
        row[lo + 1] += f * w

    @staticmethod
    def _put_box(pts: Vec, E1: Float64, E2: Float64, w: Float64, mut row: Vec):
        if E2 <= E1 * (1.0 + 1e-12):
            PPLowEnergy._put(pts, 0.5 * (E1 + E2), w, row)
            return
        var density = w / (E2 - E1)
        var lo = E1
        var k = 0
        while k + 1 < len(pts) and pts[k + 1] <= lo:
            k += 1
        while lo < E2:
            var hi = E2 if k + 1 >= len(pts) else min(pts[k + 1], E2)
            if hi > lo:
                PPLowEnergy._put(pts, 0.5 * (lo + hi), density * (hi - lo), row)
                lo = hi
            k += 1

    @staticmethod
    def _isobar(T: Float64, m_pi: Float64, pts: Vec, mut row: Vec):
        """The model is that of Moskalenko & Strong (1998), eqs. B1-B2. The
        Delta mass m follows a Breit-Wigner between m_p + m_pi and
        sqrt(s) - m_p. In the center-of-mass frame, the Delta has
        gamma* = (s + m^2 - m_p^2) / (2 sqrt(s) m), forwards or backwards. It
        decays isotropically into N pi, so each direction gives an even box in
        the lab energy of the pion."""
        var s = 2.0 * MASS_P * (T + 2.0 * MASS_P)
        var rs = sqrt(s)
        var g_c = (T + 2.0 * MASS_P) / rs
        var bg_c = sqrt(max(g_c * g_c - 1.0, 0.0))
        var m_lo = MASS_P + m_pi
        var m_hi = rs - MASS_P
        if m_hi <= m_lo:
            return
        var a_lo = c_atan((m_lo - M_DELTA) / GAMMA_DELTA)
        var a_hi = c_atan((m_hi - M_DELTA) / GAMMA_DELTA)
        var xq = Vec()
        var xw = Vec()
        gauss_legendre(N_MASS, xq, xw)
        for q in range(N_MASS):
            # In a = arctan((m - M) / Gamma), the Breit-Wigner is flat. So the
            # Gauss-Legendre nodes in a have the weights w_q / 2.
            var a = 0.5 * ((a_hi - a_lo) * xq[q] + (a_hi + a_lo))
            var m = M_DELTA + GAMMA_DELTA * c_tan(a)
            var w = 0.5 * xw[q]
            var g_d = (s + m * m - MASS_P * MASS_P) / (2.0 * rs * m)
            var bg_d = sqrt(max(g_d * g_d - 1.0, 0.0))
            var g_p = (m * m + m_pi * m_pi - MASS_P * MASS_P) / (2.0 * m * m_pi)
            var bg_p = sqrt(max(g_p * g_p - 1.0, 0.0))
            for sign in range(2):
                var sg = 1.0 if sign == 0 else -1.0
                var g_lab = g_c * g_d + sg * bg_c * bg_d
                var bg_lab = sqrt(max(g_lab * g_lab - 1.0, 0.0))
                var e_lo = m_pi * (g_lab * g_p - bg_lab * bg_p)
                var e_hi = m_pi * (g_lab * g_p + bg_lab * bg_p)
                PPLowEnergy._put_box(pts, max(e_lo, m_pi), e_hi, 0.5 * w, row)

    @staticmethod
    def _scaling(c: Int, T: Float64, m_pi: Float64, pts: Vec, mut row: Vec):
        var top = pion_max_energy(T, m_pi)
        var xq = Vec()
        var xw = Vec()
        gauss_legendre(8, xq, xw)
        var tmp = zeros(len(row))
        var total = 0.0
        # The pieces start at a kinetic energy of 1 MeV. Below it, the fits
        # hold less than 0.04 % of their pions.
        var cuts = List[Float64]()
        cuts.append(m_pi + 1e-3)
        for k in range(len(pts)):
            if pts[k] > cuts[0] and pts[k] < top:
                cuts.append(pts[k])
        cuts.append(top)
        for p in range(len(cuts) - 1):
            var h = 0.5 * (cuts[p + 1] - cuts[p])
            var m0 = 0.5 * (cuts[p + 1] + cuts[p])
            var n = 0.0
            var e = 0.0
            for q in range(8):
                var E = m0 + h * xq[q]
                var f = h * xw[q] * blattnig_spectrum(c, T, E - m_pi)
                n += f
                e += f * E
            if n > 0.0:
                PPLowEnergy._put(pts, e / n, n, tmp)
                total += n
        if total <= 0.0:
            return
        for k in range(len(row)):
            row[k] += tmp[k] / total

    def build(
        mut self, dat: AM3Arrays, K_pi: Float64, E_trans: Float64, model: Int
    ):
        """K_pi and E_trans are those of AM3's pp kernels, and model is the pi0
        model of Kafexhiu et al."""
        self.nh = dat.nbins_had
        self.K_pi = K_pi
        self.E_trans = E_trans
        self.model = model
        var f = PPLowEnergy.floor_energy(dat)
        self.nodes_charged = PPLowEnergy.sub_nodes(MASS_PI, f)
        self.nodes_neutral = PPLowEnergy.sub_nodes(MASS_PI0, f)
        var edges = PPLowEnergy.hole_edges(dat, K_pi, E_trans)
        var ph = PPPhotons()
        # A proton bin takes the share of its width in ln E that lies below
        # the edge, because AM3 covers the rest.
        var share = List[Vec]()
        var e_top = 0.0
        for c in range(3):
            var edge = edges[1] if c == PI0 else edges[0]
            var w = zeros(self.nh)
            var j_top = -1
            for j in range(2, self.nh):
                var u = c_log(edge) / dat.dlnE - Float64(j) + 0.5
                w[j] = min(max(u, 0.0), 1.0)
                if w[j] > 0.0:
                    j_top = j
            self.j_top[c] = j_top
            if j_top >= 0:
                e_top = max(e_top, dat.egrid_had[j_top])
            share.append(w^)
        var e_max = pion_max_energy(max(e_top - MASS_P, 1e-3), MASS_PI0)
        self.top_bin = 2
        while self.top_bin + 1 < self.nh and dat.egrid_had[self.top_bin] < (
            e_max * 1.2
        ):
            self.top_bin += 1
        var e_pi = E_trans * K_pi
        var i_trans = (
            min(Int(c_log(e_pi) / dat.dlnE), self.nh) if e_pi > 1.0 else 0
        )
        self.rate = List[Vec]()
        self.rows = List[List[Vec]]()
        for c in range(3):
            var m_pi = MASS_PI0 if c == PI0 else MASS_PI
            var pts = self._points(dat, c)
            var rate_c = zeros(self.nh)
            var rows_c = List[Vec](capacity=self.j_top[c] + 1)
            for j in range(self.j_top[c] + 1):
                var row = zeros(len(pts))
                var E = dat.egrid_had[j]
                var T = E - MASS_P
                if share[c][j] > 0.0 and T > ph.Tp_th:
                    var beta = sqrt(max(1.0 - (MASS_P / E) * (MASS_P / E), 0.0))
                    rate_c[j] = (
                        ph.sigma_pi(T, model)
                        * charge_ratio(c, T)
                        * MILLIBARN
                        * beta
                        * C_LIGHT
                        * share[c][j]
                    )
                    var u = (T - T_ISOBAR) / (T_SCALING - T_ISOBAR)
                    u = min(max(u, 0.0), 1.0)
                    var iso = zeros(len(pts))
                    var sca = zeros(len(pts))
                    if u < 1.0:
                        PPLowEnergy._isobar(T, m_pi, pts, iso)
                    if u > 0.0:
                        PPLowEnergy._scaling(c, T, m_pi, pts, sca)
                    var sum = 0.0
                    for k in range(len(pts)):
                        row[k] = (1.0 - u) * iso[k] + u * sca[k]
                        sum += row[k]
                    # Below the threshold of the charge, the shapes are
                    # empty, and so is the source.
                    if not (sum > 0.0):
                        rate_c[j] = 0.0
                    # AM3's kernel gives a proton above E_trans / 5 its pions
                    # from the bin i_trans up (PPPions.sources), so the model
                    # leaves those bins to it.
                    if dat.egrid_had[j] > E_trans / 5.0:
                        for i in range(max(i_trans, 2), self.top_bin + 1):
                            row[N_SUB + i - 2] = 0.0
                        if c == PI0 and i_trans < 2:
                            var e_cut = c_exp(
                                (Float64(i_trans) - 0.5) * dat.dlnE
                            )
                            for m in range(N_SUB):
                                if pts[m] > e_cut:
                                    row[m] = 0.0
                rows_c.append(row^)
            self.rate.append(rate_c^)
            self.rows.append(rows_c^)
        self.built = True

    def sources(mut self, dat: AM3Arrays, beam: Vec, n_H: Float64, pi0: Bool):
        self.clear_products(dat)
        if not self.built or self.nh != dat.nbins_had or not (n_H > 0.0):
            return
        var n_sub = N_SUB
        for c in range(3):
            if c == PI0 and not pi0:
                continue
            var out = zeros(n_sub + self.top_bin - 1)
            for j in range(2, self.j_top[c] + 1):
                var w = beam[j] * dat.dlnE * n_H * self.rate[c][j]
                if w == 0.0:
                    continue
                add_scaled(
                    pd(out), pd(self.rows[c][j]), len(self.rows[c][j]), w
                )
            for m in range(n_sub):
                if c == PIP:
                    self.sub_p[m] = out[m]
                elif c == PIM:
                    self.sub_m[m] = out[m]
                else:
                    self.sub_0[m] = out[m]
            for i in range(2, self.top_bin + 1):
                var v = out[n_sub + i - 2] / dat.dlnE
                if c == PIP:
                    self.qpip[i] = v
                elif c == PIM:
                    self.qpim[i] = v
                else:
                    self.qpi0[i] = v
