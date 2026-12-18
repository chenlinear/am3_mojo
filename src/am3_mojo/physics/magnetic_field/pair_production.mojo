"""The derivations of the pairs of single photons in the magnetic field,
gamma -> e+ e-, are in tests/literature_checks/magnetic_pairs/README.md.

The rate is that of a constant field far below B_CRIT and of ultra-relativistic
pairs (Elkina et al. 2011, eq. 3), for unpolarized photons. The average over
their directions needs two functions of one argument. They depend on neither the
field nor the energy, so the code tabulates them once."""

from std.math import sqrt
from am3_mojo.model.arrays import AM3Arrays
from am3_mojo.model.lepton_deposit import deposit_lepton
from am3_mojo.utils.buffers import Vec, copy_into, pd, resize_zero, zeros
from am3_mojo.utils.constants import (
    ALPHA,
    B_CRIT,
    H_PLANCK,
    MASS_E,
    T_SSC,
)
from am3_mojo.utils.libm import c_cosh, c_exp, c_expm1, c_log
from am3_mojo.utils.linalg import MatD, gemv_d
from am3_mojo.utils.specfun import (
    LogTable,
    gauss_legendre,
    gsl_bessel_Knu,
    log_table,
    mean_k23,
)

# Above this argument, the functions are below e^-100. The code takes no pairs
# there.
comptime XI_MAX: Float64 = 100.0
# The tables start at the argument 8 / (3 chi) of the photon for chi = 2.7e14: a
# photon of 1.4e21 eV at a tenth of B_CRIT. Below, the functions take their
# limits for z -> 0.
comptime XI_MIN: Float64 = 1.0e-14


def mean_k13_integral(z: Float64) -> Float64:
    """With 1 / sin(theta) = cosh(u), the average over the directions is the
    integral of an even and analytic function over all u. So the trapezoidal
    rule converges faster than any power of its step. The step follows the width
    of the function, about 1 / sqrt(z) at large z."""
    var h = min(0.25, 0.7 / sqrt(z))
    var s = 0.0
    var n = 1
    while True:
        var c = c_cosh(Float64(n) * h)
        var v = z * gsl_bessel_Knu(1.0 / 3.0, z * c) * (c - 1.0 / c)
        s += v
        if v <= 1.0e-17 * s:
            return h * s
        n += 1


def _shares_of_step(x: Float64) -> Tuple[Float64, Float64]:
    """The closed form of the share of a particle that comes within the step
    loses digits at small x, so the code uses its series there."""
    if x < 1.0e-3:
        var late = 0.5 - x * (1.0 / 6.0 - x * (1.0 / 24.0 - x / 120.0))
        return (1.0 - x * late, late)
    var early = -c_expm1(-x) / x
    return (early, (1.0 - early) / x)


struct MagneticPairs(Movable):
    var k23: LogTable
    var k13: LogTable
    var K: MatD
    var rate: Vec
    var alpha: Vec
    var q: Vec

    def __init__(out self):
        self.k23 = LogTable()
        self.k13 = LogTable()
        self.K = MatD()
        self.rate = Vec()
        self.alpha = Vec()
        self.q = Vec()

    def clear_internal_arrays(mut self, dat: AM3Arrays):
        resize_zero(self.alpha, dat.nbins_pho)
        resize_zero(self.q, dat.nbins_lep)

    def free_kernels(mut self):
        self.K = MatD()
        self.rate = Vec()

    def initialize_kernels(mut self, dat: AM3Arrays, b_gauss: Float64):
        self.free_kernels()
        var ip = dat.ind_min_energy_pho
        var nl = dat.nbins_lep
        var xi1 = 8.0 * B_CRIT / (3.0 * b_gauss)
        if xi1 / dat.egrid_pho[dat.nbins_pho - 1] >= XI_MAX:
            return
        if len(self.k23.g) == 0:
            self.k23 = log_table[mean_k23](XI_MIN, XI_MAX, 0.1)
            self.k13 = log_table[mean_k13_integral](XI_MIN, XI_MAX, 0.1)
        self.K = MatD(nl, nl)
        self.rate = zeros(dat.nbins_pho)
        var gx = Vec()
        var gw = Vec()
        gauss_legendre(3, gx, gw)
        var rate = 2.0 * ALPHA * MASS_E / H_PLANCK / sqrt(3.0) * T_SSC
        # Below the tables, the average of K_2/3 goes as z^(-2/3) (to 1e-18),
        # and that of the integral of K_1/3 is constant (to 1e-9). In the
        # strongest fields, z underflows, and xi1 is 0 where 3 b_gauss
        # overflows. So ln z comes from the logarithms of their factors.
        var k23_min = self.k23(XI_MIN)
        var k13_min = self.k13(XI_MIN)
        var u_min = c_log(XI_MIN)
        var u1 = c_log(8.0 * B_CRIT / 3.0) - c_log(b_gauss)
        var cuts = Vec()
        for j in range(nl):
            var w = dat.egrid_pho[j + ip]
            var xi = xi1 / w
            # Above about 6e11 G, xi is below XI_MAX even for photons that have
            # less energy than a pair at rest.
            if w <= 2.0 or xi >= XI_MAX:
                continue
            # The pairs end where xi cosh^2(v/2) = XI_MAX or the lower energy is
            # m_e c^2. v is the logarithm of the ratio of the two energies.
            var r = sqrt(XI_MAX / xi)
            var v_max = min(2.0 * c_log(r + sqrt(r * r - 1.0)), c_log(w - 1.0))
            # The shares of the bins have kinks where one of the two particles
            # is at a grid energy.
            cuts.clear()
            cuts.append(0.0)
            cuts.append(v_max)
            for l in range(j):
                var v = abs(c_log(w / dat.egrid_lep[l] - 1.0))
                if v < v_max:
                    cuts.append(v)
            sort(cuts)
            var total = 0.0
            for c in range(len(cuts) - 1):
                var h = 0.5 * (cuts[c + 1] - cuts[c])
                if h <= 0.0:
                    continue
                for g in range(3):
                    var v = cuts[c] + h * (1.0 + gx[g])
                    var lower = w / (1.0 + c_exp(v))
                    var p = lower / w * (1.0 - lower / w)
                    var z = xi / (4.0 * p)
                    if z >= XI_MAX:
                        continue
                    # Each branch has its own product, so that the compiler
                    # rounds the rates within the tables as before.
                    var f: Float64
                    if z >= XI_MIN:
                        f = (
                            h
                            * gw[g]
                            * (rate / w)
                            * ((1.0 - 2.0 * p) * self.k23(z) + p * self.k13(z))
                        )
                    else:
                        var u = u1 - c_log(4.0 * p * w)
                        var k23 = k23_min * c_exp(2.0 / 3.0 * (u_min - u))
                        f = (
                            h
                            * gw[g]
                            * (rate / w)
                            * ((1.0 - 2.0 * p) * k23 + p * k13_min)
                        )
                    # The node also stands for the pair with the electron and
                    # the positron exchanged.
                    deposit_lepton(dat, self.K, j, lower, f)
                    deposit_lepton(dat, self.K, j, w - lower, f)
                    total += 2.0 * f
            self.rate[j + ip] = total
        self.K.analyze()

    def Calc_Magnetic_Pairs(
        mut self,
        dat: AM3Arrays,
        photons: Vec,
        source: Vec,
        loss: Vec,
        dt: Float64,
    ):
        """No time step resolves the life of these photons, which is 3.5 us at
        1 PeV in 1e4 G. So the pairs come from the mean density of the photons
        over the step. With the density at its start, each photon that the user
        sets, or that a stronger field finds, makes many pairs.

        The e+- evolve before the photons. So the source and the loss rate of
        the photons are those of the last step."""
        # In a weak field, no photon of the grid makes pairs.
        if len(self.rate) == 0:
            self.clear_internal_arrays(dat)
            return
        var nl = dat.nbins_lep
        var mean = zeros(nl)
        for j in range(nl):
            var i = j + dat.ind_min_energy_pho
            if self.rate[i] == 0.0:
                continue
            var others = loss[i] - self.alpha[i]
            var early: Float64
            var late: Float64
            early, late = _shares_of_step((self.rate[i] + others) * dt)
            mean[j] = photons[i] * early + source[i] * dt * late
        copy_into(self.alpha, self.rate)
        gemv_d(self.K, pd(mean), 1.0, pd(self.q))
        _ = mean^
