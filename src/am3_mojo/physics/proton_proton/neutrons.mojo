"""The neutrons of pp collisions, and the collisions of neutrons with the target
gas, follow tests/literature_checks/pp_neutrons/README.md.

Let V = (E + p) / m_n for a neutron in the lab, so ln(V) is its rapidity. Then
x_F = a V - b / V, where a and b depend on the proton alone. So the line
dn/dx_F = A - B x_F is, per dV, a sum of four products of a factor of the proton
and a factor of the neutron:

    A a - B a^2 V + A b V^-2 + B b^2 V^-3.

The spectrum of a proton covers the rapidities from y_cm to y_cm + y_max. So a
neutron bin takes the protons of a window of bins, and the window moves up with
the neutron bin (PPNeutrons._add_windows). Only the bins at the two ends of a
spectrum have entries of their own."""

from std.math import sqrt
from am3_mojo.model.arrays import AM3Arrays
from am3_mojo.model.particles import P_neutrons, P_protons
from am3_mojo.model.runparams import RunParams
from am3_mojo.utils.buffers import (
    FPtr,
    Vec,
    VecI,
    nonzero_top,
    pd,
    pi_,
    resize_zero,
    zeros,
)
from am3_mojo.utils.constants import C_LIGHT, MASS_N, MASS_P, MASS_PI
from am3_mojo.utils.count import OPS_BLOCK, OPS_PAIR, count_ops
from am3_mojo.utils.libm import c_exp, c_log
from am3_mojo.utils.specfun import gauss_legendre


# ------------------------------------------------------------------------------
# neutron production in pp collisions
# ------------------------------------------------------------------------------
# This line is an am3_mojo fit to the neutrons of NA49 at 158 GeV/c (Anticic et
# al. 2009, Table 11), without those of baryon pairs and with those of the
# hyperon decays.
comptime PPN_A = 0.5104
comptime PPN_B = 0.3018
# The spectrum is a sum of four products (the docstring of this file).
comptime PPN_TERMS = 4
comptime Terms = SIMD[DType.float64, PPN_TERMS]
comptime BOTH = 2 * PPN_TERMS
comptime Beams = SIMD[DType.float64, BOTH]


def pp_neutron_density(x_F: Float64) -> Float64:
    return PPN_A - PPN_B * x_F


def pp_neutron_p_max(Ep: Float64) -> Float64:
    """The neutron of p p -> p n pi+ has at most this momentum [GeV] in the
    center-of-momentum frame."""
    var s = 2.0 * MASS_P * (MASS_P + Ep)
    var up = MASS_P + MASS_PI + MASS_N
    var dn = MASS_P + MASS_PI - MASS_N
    if s <= up * up:
        return 0.0
    return sqrt((s - up * up) * (s - dn * dn) / (4.0 * s))


struct NeutronRange(Copyable, Movable):
    var p_max: Float64
    var y_cm: Float64
    var y_max: Float64

    def __init__(out self, Ep: Float64):
        var mn = MASS_N
        var p = pp_neutron_p_max(Ep)
        self.p_max = p
        self.y_cm = 0.5 * c_log(
            (Ep + sqrt((Ep - MASS_P) * (Ep + MASS_P))) / MASS_P
        )
        self.y_max = c_log((p + sqrt(p * p + mn * mn)) / mn)


def _rapidities(dat: AM3Arrays) -> Vec:
    var y = Vec()
    for l in range(dat.nbins_had):
        var E = dat.egrid_had[l]
        y.append(c_log((E + sqrt((E - MASS_N) * (E + MASS_N))) / MASS_N))
    return y^


def _fill_neutron_column(
    dat: AM3Arrays, j: Int, grid: Vec, gx: Vec, gw: Vec, mut n: Vec
) -> Float64:
    """The variable is the rapidity, because the momentum in the
    center-of-momentum frame, from the energies of the lab, loses its digits at
    high energies. The panels end at the energies of the grid, because the
    shares of the bins have kinks there."""
    var Ej = dat.egrid_had[j]
    var mn = MASS_N
    var of = NeutronRange(Ej)
    var y_cm = of.y_cm
    var p = of.p_max
    var y_max = of.y_max
    var e = 0.0
    for l in range(dat.nbins_had - 1):
        var E0 = dat.egrid_had[l]
        var E1 = dat.egrid_had[l + 1]
        var y0 = max(0.0, grid[l] - y_cm)
        var y1 = min(y_max, grid[l + 1] - y_cm)
        if y0 >= y_max:
            break
        if y1 <= y0:
            continue
        for q in range(len(gx)):
            var y = 0.5 * (y0 + y1) + 0.5 * (y1 - y0) * gx[q]
            var u = c_exp(y)
            var v = c_exp(y + y_cm)
            var x_F = 0.5 * mn * (u - 1.0 / u) / p
            var dx_F = 0.5 * mn * (u + 1.0 / u) / p * 0.5 * (y1 - y0) * gw[q]
            var dn = pp_neutron_density(x_F) * dx_F
            var E = 0.5 * mn * (v + 1.0 / v)
            var w = (E - E0) / (E1 - E0)
            n[l] += (1.0 - w) * dn
            n[l + 1] += w * dn
            e += dn * E / Ej
    return e


struct PPNeutrons(Copyable, Movable):
    """A collision turns a proton into a neutron as often as a neutron into a
    proton, so one kernel serves both."""

    var built: Bool
    var active: Bool
    var loss: Bool
    var proton: Vec
    var neutron: Vec
    var first: VecI
    var last: VecI
    var end_l: VecI
    var end_j: VecI
    var end_w: Vec
    var sig_n: Vec
    var sig_e: Vec
    var rate: Vec
    var gain: Vec
    var q_neutrons: Vec
    var q_protons: Vec

    def __init__(out self):
        self.built = False
        self.active = False
        self.loss = False
        self.proton = Vec()
        self.neutron = Vec()
        self.first = VecI()
        self.last = VecI()
        self.end_l = VecI()
        self.end_j = VecI()
        self.end_w = Vec()
        self.sig_n = Vec()
        self.sig_e = Vec()
        self.rate = Vec()
        self.gain = Vec()
        self.q_neutrons = Vec()
        self.q_protons = Vec()

    def clear_products(mut self, dat: AM3Arrays):
        resize_zero(self.rate, dat.nbins_had)
        resize_zero(self.gain, dat.nbins_had)
        resize_zero(self.q_neutrons, dat.nbins_had)
        resize_zero(self.q_protons, dat.nbins_had)

    def free_kernels(mut self, nh: Int):
        self.proton = Vec()
        self.neutron = Vec()
        self.first = VecI()
        self.last = VecI()
        self.end_l = VecI()
        self.end_j = VecI()
        self.end_w = Vec()
        self.sig_n = zeros(nh)
        self.sig_e = zeros(nh)
        self.built = False
        self.active = False
        self.loss = False

    def build_kernels(mut self, dat: AM3Arrays, sigma_inel_pipm: Vec):
        var nh = dat.nbins_had
        self.free_kernels(nh)
        var gx = Vec()
        var gw = Vec()
        gauss_legendre(4, gx, gw)
        var y = _rapidities(dat)
        self._build_neutron_factors(dat, y, gx, gw)
        self.proton = zeros(PPN_TERMS * nh)
        self.first = VecI(length=nh, fill=nh)
        self.last = VecI(length=nh, fill=-1)
        for j in range(nh):
            if pp_neutron_p_max(dat.egrid_had[j]) <= 0.0:
                continue
            var n = zeros(nh)
            var e = _fill_neutron_column(dat, j, y, gx, gw, n)
            var of = NeutronRange(dat.egrid_had[j])
            var a = 0.5 * MASS_N / of.p_max * c_exp(-of.y_cm)
            var b = 0.5 * MASS_N / of.p_max * c_exp(of.y_cm)
            var rate = C_LIGHT * sigma_inel_pipm[j]
            var f = rate * Terms(
                PPN_A * a, -PPN_B * a * a, PPN_A * b, PPN_B * b * b
            )
            pd(self.proton).unsafe_offset(PPN_TERMS * j).unsafe_store(f)
            var total = 0.0
            for l in range(nh):
                total += n[l]
                if n[l] == 0.0:
                    continue
                if (
                    y[max(l - 1, 0)] >= of.y_cm
                    and y[min(l + 1, nh - 1)] <= of.y_cm + of.y_max
                ):
                    self.first[l] = min(self.first[l], j)
                    debug_assert(
                        j - 1 <= max(self.last[l], self.first[l] - 1),
                        "the windows have no gaps",
                    )
                    self.last[l] = j
                else:
                    self.end_l.append(l)
                    self.end_j.append(j)
                    self.end_w.append(rate * n[l])
            self.sig_n[j] = sigma_inel_pipm[j] * total
            self.sig_e[j] = sigma_inel_pipm[j] * e
        self.built = True

    def _build_neutron_factors(
        mut self, dat: AM3Arrays, y: Vec, gx: Vec, gw: Vec
    ):
        var nh = dat.nbins_had
        self.neutron = zeros(PPN_TERMS * nh)
        for l in range(nh - 1):
            var E0 = dat.egrid_had[l]
            var E1 = dat.egrid_had[l + 1]
            for q in range(len(gx)):
                var h = 0.5 * (y[l + 1] - y[l])
                var V = c_exp(0.5 * (y[l] + y[l + 1]) + h * gx[q])
                var w = (0.5 * MASS_N * (V + 1.0 / V) - E0) / (E1 - E0)
                # dV = V dy
                var f = h * gw[q] * Terms(V, V * V, 1.0 / V, 1.0 / (V * V))
                for t in range(PPN_TERMS):
                    self.neutron[PPN_TERMS * l + t] += (1.0 - w) * f[t]
                    self.neutron[PPN_TERMS * (l + 1) + t] += w * f[t]

    def rates_into(self, mut rate: Vec, mut gain: Vec, app: Vec, n_p: Float64):
        """`app` is the rate at which the nucleons lose energy to all products
        of the collisions. Those that turn into the other nucleon lost a part
        of it, `gain`, so the others lose less. They gain no energy, also
        where the pions of a low transition energy take less than this part."""
        var nh = len(self.sig_n)
        resize_zero(rate, nh)
        resize_zero(gain, nh)
        var f = n_p * C_LIGHT
        for i in range(nh):
            rate[i] = f * self.sig_n[i]
            gain[i] = min(f * (self.sig_n[i] - self.sig_e[i]), -app[i])

    def sources(mut self, rp: RunParams, dat: AM3Arrays, app: Vec):
        """The nucleons of the start of the step make the sources, as they do
        in the photo-hadronic interactions."""
        self.clear_products(dat)
        if not self.loss or len(self.first) != dat.nbins_had:
            return
        var n_p = rp.pp_target_proton_density
        # The method takes the arrays out of self, because rates_into reads
        # self.
        var rate = Vec()
        var gain = Vec()
        swap(rate, self.rate)
        swap(gain, self.gain)
        self.rates_into(rate, gain, app, n_p)
        swap(rate, self.rate)
        swap(gain, self.gain)
        ref protons = dat.n[P_protons]
        ref neutrons = dat.n[P_neutrons]
        var top = max(nonzero_top(protons), nonzero_top(neutrons))
        self._add_windows(pd(protons), pd(neutrons), top, n_p)
        var bins = pi_(self.end_j)
        var rows = pi_(self.end_l)
        var weights = pd(self.end_w)
        var p = pd(protons)
        var n = pd(neutrons)
        var to_n = pd(self.q_neutrons)
        var to_p = pd(self.q_protons)
        var k = 0
        while k < len(self.end_w) and bins[unsafe_offset=k] < top:
            var l = rows[unsafe_offset=k]
            var j = bins[unsafe_offset=k]
            var w = n_p * weights[unsafe_offset=k]
            to_n[unsafe_offset=l] += w * p[unsafe_offset=j]
            to_p[unsafe_offset=l] += w * n[unsafe_offset=j]
            k += 1
        count_ops(OPS_PAIR, 2 * k)

    def _add_windows(
        mut self, protons: FPtr, neutrons: FPtr, top: Int, n_p: Float64
    ):
        """The method splits each window at a bin `mid` and adds the sums of
        the two parts. So each nucleon bin adds to at most two sums, and no sum
        subtracts the bins that leave the window. These bins can hold far more
        nucleons than those that stay."""
        var x = Vec(unsafe_uninit_length=BOTH * top)
        var low = Vec(unsafe_uninit_length=BOTH * top)
        var px = pd(x)
        var pl = pd(low)
        var factors = pd(self.proton)
        for j in range(top):
            var f = (
                n_p
                * factors.unsafe_offset(PPN_TERMS * j).unsafe_load[
                    width=PPN_TERMS
                ]()
            )
            px.unsafe_offset(BOTH * j).unsafe_store(
                (f * protons[unsafe_offset=j]).join(
                    f * neutrons[unsafe_offset=j]
                )
            )
        var to_n = pd(self.q_neutrons)
        var to_p = pd(self.q_protons)
        var first = pi_(self.first)
        var last = pi_(self.last)
        factors = pd(self.neutron)
        var mid = 0
        var end = 0
        var high = Beams(0.0)
        for l in range(len(self.first)):
            var lo = first[unsafe_offset=l]
            var hi = min(last[unsafe_offset=l] + 1, top)
            if hi <= lo:
                continue
            if lo >= mid:
                var s = Beams(0.0)
                for j in range(hi - 1, lo - 1, -1):
                    s += px.unsafe_offset(BOTH * j).unsafe_load[width=BOTH]()
                    pl.unsafe_offset(BOTH * j).unsafe_store(s)
                mid = hi
                end = hi
                high = 0.0
            while end < hi:
                high += px.unsafe_offset(BOTH * end).unsafe_load[width=BOTH]()
                end += 1
            var s = high + pl.unsafe_offset(BOTH * lo).unsafe_load[width=BOTH]()
            var f = factors.unsafe_offset(PPN_TERMS * l).unsafe_load[
                width=PPN_TERMS
            ]()
            to_n[unsafe_offset=l] += (f * s.slice[PPN_TERMS]()).reduce_add()
            to_p[unsafe_offset=l] += (
                f * s.slice[PPN_TERMS, offset=PPN_TERMS]()
            ).reduce_add()
        # The count is two additions and a product of a nucleon bin, and an
        # addition and a product of a neutron bin, for each term.
        count_ops(OPS_BLOCK, 5 * BOTH * top)
        _ = x^
        _ = low^
