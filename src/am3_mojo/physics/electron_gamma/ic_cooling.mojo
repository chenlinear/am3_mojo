"""The inverse-Compton cooling rate of a species (Jones 1965).

A particle of the Lorentz factor gamma loses energy to photons of the energy w,
in units of its mass, at a rate that goes as

    F(gamma, w) = gamma [f1(z) - f1(z')] - w [f2(z) - f2(z')],

with z = w g, z' = w / g and g = gamma + sqrt(gamma^2 - 1). AM3 multiplies the
photon densities by the dense kernel of all pairs (gamma, w) at every step. But
f1 and f2 are simple away from z = 1, and ICCooling uses this:
  * For z <= Z_SOFT, they are powers of z times short polynomials. So F is a
    sum of N_SOFT powers of w, and one running sum over the photons for each
    power serves every gamma.
  * For z >= Z_HARD, they are sums of powers of z times 1, ln z and ln^2 z. So F
    is a sum of N_HARD functions of w, with one running sum for each.
  * Only the photons between take an entry of the kernel for each gamma: 27
    photon bins for dlnE = 0.1.

The loss is -dgamma/dt = (3/16) sigma_T c Int dw n(w) F(gamma, w) /
(gamma^2 w^2). Here n is per unit w, and sigma_T is that of the species,
~ m^-2. F is exact. The exact rate in an isotropic photon field has gamma p in
place of gamma^2 (Jones 1965, eq. 13). So this loss is beta times the exact
one, as in AM3.
"""

from std.builtin.globals import global_constant
from std.math import sqrt
from std.utils.numerics import isfinite
from am3_mojo.utils.buffers import (
    FPtr,
    Vec,
    VecI,
    WD,
    pd,
    pi_,
    zeros,
    zerosi,
)
from am3_mojo.utils.constants import PI
from am3_mojo.utils.count import OPS_BLOCK, OPS_KERNEL, count_ops
from am3_mojo.utils.libm import c_exp, c_log
from am3_mojo.utils.parallel import parallel_run
from am3_mojo.utils.specfun import polylog

# The Taylor coefficients are correctly rounded from their exact fractions,
# which Jones (1965, Table I) gives to z^10. Below z = 0.3, they give f1 and f2
# to 1e-14, where the closed forms cancel.
comptime _JONES_F1: Array[Float64, 72] = [
    0.8888888888888888,
    -2.8,
    7.84,
    -20.520634920634922,
    51.156462585034014,
    -123.04761904761905,
    288.15802469135804,
    -661.1523232323233,
    1492.8396694214875,
    -3327.8010878010878,
    7341.119188503804,
    -16054.776766091052,
    34856.30984126984,
    -75207.78039215686,
    161406.96655132642,
    -344796.060390628,
    733551.3666974454,
    -1555006.6718796992,
    3285786.7135023708,
    -6923045.281043068,
    14548879.375837773,
    -30503025.18415459,
    63815969.702728204,
    -133250583.8192768,
    277736152.3568338,
    -577937856.598848,
    1200798385.2996774,
    -2491426072.928597,
    5162480298.808741,
    -10684159189.208212,
    22086606292.66267,
    -45609581674.52152,
    94091510511.60535,
    -193926975892.11368,
    399340463041.45306,
    -821651303219.3251,
    1689238355133.3508,
    -3470338732351.995,
    7124383564295.075,
    -14616145326374.787,
    29966982586816.67,
    -61403226761380.35,
    125744744598303.53,
    -257365630527456.72,
    526482705955178.44,
    -1076466708571015.9,
    2199932978925292.2,
    -4493859309136797.5,
    9175694323046120.0,
    -1.8727319088641636e16,
    3.820645906459604e16,
    -7.791648355506709e16,
    1.5883995213733453e17,
    -3.2369359564106323e17,
    6.594140410964019e17,
    -1.3428807621645345e18,
    2.7338649322104765e18,
    -5.563932941014062e18,
    1.1320264868926521e19,
    -2.3025313969763357e19,
    4.682017003839249e19,
    -9.517937366504309e19,
    1.934367173088333e20,
    -3.930291878099027e20,
    7.983695229609276e20,
    -1.6213606500393146e21,
    3.291963179498523e21,
    -6.682407559704041e21,
    1.3561772593895814e22,
    -2.751745064341665e22,
    5.582269389814734e22,
    -1.1322093772804558e23,
]
comptime _JONES_F2: Array[Float64, 73] = [
    1.3333333333333333,
    -2.8444444444444446,
    7.0,
    -16.784761904761904,
    39.161904761904765,
    -89.46938775510205,
    201.13015873015874,
    -446.4556677890011,
    980.9713131313131,
    -2137.4887899978808,
    4625.0780330780335,
    -9948.640405748098,
    21291.26949241235,
    -45365.32257703081,
    96287.12156862745,
    -203671.2150387503,
    429508.16001223103,
    -903297.7615969749,
    1895069.37729779,
    -3966927.3904475095,
    8287146.793696422,
    -17280364.29458441,
    35971943.25618729,
    -74764637.46931966,
    155167728.2435891,
    -321606810.04197145,
    665746185.3186749,
    -1376538931.5230095,
    2843136902.5071015,
    -5866329186.8255415,
    12092653550.100166,
    -24905083917.450417,
    51249326205.07221,
    -105376236120.283,
    216506277789.37976,
    -444517632156.77264,
    912040692838.5878,
    -1870083421637.9263,
    3832154421050.4565,
    -7848253111503.487,
    16064336845842.28,
    -32864226192270.2,
    67199352941430.086,
    -137340122163096.67,
    280562351644138.62,
    -572887549606710.1,
    1169298207415220.0,
    -2385637744683685.0,
    4865348900370246.0,
    -9918827100666918.0,
    2.021387957335048e16,
    -4.118014682169874e16,
    8.386494917740326e16,
    -1.707389816062935e17,
    3.4749569618920294e17,
    -7.070260326850543e17,
    1.4381197723254328e18,
    -2.9243719569563663e18,
    5.945003009061234e18,
    -1.2082513264275579e19,
    2.4550020101506433e19,
    -4.9869987335619535e19,
    1.0127979235174074e20,
    -2.056390733904525e20,
    4.174368430746753e20,
    -8.47190539765541e20,
    1.719013752687128e21,
    -3.4872908665780406e21,
    7.073104642675997e21,
    -1.4343247776892899e22,
    2.9080558447760524e22,
    -5.894921557959749e22,
    1.1947457636058854e23,
]

# The polynomials of the two outer zones agree with f1 and f2 to 3e-10 of them:
#   f1 = z^3 S1(z),  f2 = z^2 S2(z)  for z <= Z_SOFT, and
#   f1 = (z + 6 + 3 / z) L - L^2 + z H1(1 / (2 z)),
#   f2 = (z + 31 / 6 + 5 / z + 3 / (2 z^2)) L - L^2 / 2 + z H2(1 / (2 z))
# with L = ln(2 z) for z >= Z_HARD. The terms with L are exact.
comptime Z_SOFT = 0.1
comptime Z_HARD = 1.5
comptime N_SOFT = 8
comptime N_HARD = 16
comptime _S1: Array[Float64, N_SOFT] = [
    0.8888888886900487,
    -2.799999745037418,
    7.839945978440649,
    -20.516237600038824,
    50.978597583465515,
    -119.0643549266933,
    236.8608869091387,
    -285.4397520020494,
]
comptime _S2: Array[Float64, N_SOFT] = [
    1.3333333332002073,
    -2.8444442737513236,
    6.999963841675415,
    -16.781819935026363,
    39.04299456790648,
    -86.80968547941464,
    166.95194010027816,
    -197.17988188414895,
]
comptime _H1: Array[Float64, 9] = [
    -1.8333333334483848,
    -17.913069544672616,
    15.999995459282754,
    4.666809907668042,
    -0.9745201628496913,
    -0.02881816414226392,
    0.44083950436725894,
    -0.4811252732641256,
    0.2271223289738389,
]
comptime _H2: Array[Float64, 9] = [
    -1.833333333298751,
    -16.62320148389856,
    1.3746524353759214e-06,
    14.666622812177263,
    5.250716239697223,
    -1.515117930500038,
    0.5197875450979753,
    -0.11803661351134552,
    -0.002200740516093435,
]
# The hard form leaves out f1(z') and f2(z'). A row takes it only if they are
# below this part of its terms.
comptime HARD_TOL = 1e-9
# The hard form of a row expands about a reference photon at most this far from
# the bottom of its window, in units of ln w. Its functions then stay below
# e^(9 HARD_REACH) = 2e156, and its coefficients within that factor of those
# for a reference photon at the bottom of the window. So its sums stay finite
# up to photon densities of about 1e150.
comptime HARD_REACH = 40.0
# The sums of this many rows go through the entries of the middle zone
# together, so that the chains of their multiply-adds overlap.
comptime COOL_ROWS = 2 * WD


@inline(.always)
def jones_f12(z: Float64) -> Tuple[Float64, Float64]:
    """Jones' f1 and f2 both take log(1 + 2z) and Li_2(-2z). AM3's Fic_1 and
    Fic_2 compute them twice."""
    if z < 0.3:
        # AM3 takes three terms below z = 0.1, which are 2.4 % (f1) and
        # 1.2 % (f2) off there (an AM3 bug). Jones' terms to z^10 are still
        # 1.8e-5 and 1.6e-6 off at 0.1, and the closed forms up to 7.5e-12
        # between 0.1 and 0.3. The sum takes the terms that z needs: below
        # z = 0.26, those after them stay below 2^-60 of the sum. From there
        # to 0.3, the 72 terms of f1 and 73 of f2 leave out up to 7.3e-15
        # and 1.2e-15. With all 72 at every z, the set-up of the cooling
        # rates of all eight species takes 12.3 ms on one thread, not 10.3.
        var n = 72
        if z < 1e-3:
            n = 7
        elif z < 0.01:
            n = 12
        elif z < 0.03:
            n = 16
        elif z < 0.1:
            n = 29
        elif z < 0.2:
            n = 51
        var s1 = 0.0
        var s2 = global_constant[_JONES_F2]()[n]
        var k = n - 1
        while k >= 0:
            s1 = s1 * z + global_constant[_JONES_F1]()[k]
            s2 = s2 * z + global_constant[_JONES_F2]()[k]
            k -= 1
        return (z * z * z * s1, z * z * s2)
    if z > 1e100:
        # From z = 2.9e102 on, 22/3 z^3 overflowed, and these photons did not
        # cool the particle. The terms that this form leaves out go as
        # ln(z) / z, below 1e-199 of f1 and f2. The top e+- meet such photons
        # on grids above E_max = 3.6e55 eV.
        var L = c_log(2.0 * z)
        return (
            (z + 6.0) * L - L * L - 11.0 / 6.0 * z - (17.0 + PI * PI) / 3.0,
            (z + 31.0 / 6.0) * L
            - 0.5 * L * L
            - 11.0 / 6.0 * z
            - (40.0 + PI * PI) / 6.0,
        )
    var p = 1.0 + 2.0 * z
    var lp = c_log(p)
    # The code takes the dilogarithm to rounding. AM3 takes 20 RK4 steps
    # from Li_2(-0.1) for -20 < -2z < -0.1 (an AM3 bug). These steps put f1
    # up to 4.6e-5 and f2 up to 1.9e-5 off below z = 10, where the
    # dilogarithm jumps to an asymptotic form.
    var li = polylog(-2.0 * z)
    var num1 = 22.0 / 3.0 * z * z * z + 24.0 * z * z + 18.0 * z + 4.0
    var num2 = (
        22.0 / 3.0 * z * z * z + 28.0 * z * z + 103.0 / 3.0 * z + 17.0 + 3.0 / z
    )
    return (
        (z + 6.0 + 3.0 / z) * lp - num1 / (p * p) - 2.0 + 2.0 * li,
        (z + 31.0 / 6.0 + 5.0 / z + 1.5 / (z * z)) * lp
        - num2 / (p * p)
        - 2.0
        + li,
    )


def jones_loss(gamma: Float64, w: Float64) -> Float64:
    """g is NaN below gamma = 1, in the lowest bins of the charm hadrons. The
    result is then 0."""
    var g = gamma + sqrt(gamma * gamma - 1.0 + 1.0e-10)
    var a1: Float64
    var a2: Float64
    var b1: Float64
    var b2: Float64
    a1, a2 = jones_f12(w * g)
    b1, b2 = jones_f12(w / g)
    var y = gamma * (a1 - b1) - w * (a2 - b2)
    return y if y > 0.0 else 0.0


struct _EntryJob(Movable):
    var C: Pointer[ICCooling, MutUntrackedOrigin]
    var gam: FPtr
    var w: FPtr

    def __init__(
        out self,
        C: Pointer[ICCooling, MutUntrackedOrigin],
        gam: FPtr,
        w: FPtr,
    ):
        self.C = C
        self.gam = gam
        self.w = w


def _entry_work(job: Pointer[_EntryJob, MutUntrackedOrigin], t: Int, nt: Int):
    ref C = job[].C[]
    var i = t
    while i < C.nb:
        var gm = job[].gam[unsafe_offset=i]
        var p = i // COOL_ROWS
        for j in range(C.soft_end[i], C.mid_end[i]):
            var w = job[].w[unsafe_offset=j]
            C.mid[
                C.mid_off[p] + (j - C.mid_lo[p]) * COOL_ROWS + i % COOL_ROWS
            ] = (C.norm * jones_loss(gm, w) / w / w / gm / gm / gm)
        i += nt


struct ICCooling(Copyable, Movable):
    var ready: Bool
    var nb: Int
    var nphot: Int
    var norm: Float64
    var soft_end: VecI
    var mid_end: VecI
    var hard_end: VecI
    var soft: Vec
    var rho: Vec
    var hard: Vec
    var ref_bin: VecI
    var phi: Vec
    var phi_lo: Int
    var mid_lo: VecI
    var mid_hi: VecI
    var mid_off: VecI
    var mid: Vec

    def __init__(out self):
        self.ready = False
        self.nb = 0
        self.nphot = 0
        self.norm = 0.0
        self.soft_end = VecI()
        self.mid_end = VecI()
        self.hard_end = VecI()
        self.soft = Vec()
        self.rho = Vec()
        self.hard = Vec()
        self.ref_bin = VecI()
        self.phi = Vec()
        self.phi_lo = 0
        self.mid_lo = VecI()
        self.mid_hi = VecI()
        self.mid_off = VecI()
        self.mid = Vec()

    def __init__(
        out self, gam: Vec, w: Vec, dlnE: Float64, norm: Float64, nthreads: Int
    ):
        self = ICCooling()
        self.ready = True
        self.nb = len(gam)
        self.nphot = len(w)
        self.norm = norm
        self._zones(gam, w)
        self._soft_rows(gam, w, dlnE)
        self._hard_rows(gam, w, dlnE)
        var np = (self.nb + COOL_ROWS - 1) // COOL_ROWS
        self.mid_lo = zerosi(np)
        self.mid_hi = zerosi(np)
        self.mid_off = zerosi(np)
        var total = 0
        for p in range(np):
            var lo = self.nphot
            var hi = 0
            for i in range(p * COOL_ROWS, min((p + 1) * COOL_ROWS, self.nb)):
                if self.mid_end[i] > self.soft_end[i]:
                    lo = min(lo, self.soft_end[i])
                    hi = max(hi, self.mid_end[i])
            self.mid_lo[p] = min(lo, hi)
            self.mid_hi[p] = hi
            self.mid_off[p] = total
            total += (hi - min(lo, hi)) * COOL_ROWS
        self.mid = zeros(total)
        var job = _EntryJob(
            Pointer(to=self).unsafe_origin_cast[MutUntrackedOrigin](),
            pd(gam),
            pd(w),
        )
        parallel_run[_entry_work](job, max(1, min(nthreads, self.nb)))

    def _zones(mut self, gam: Vec, w: Vec):
        self.soft_end = zerosi(self.nb)
        self.mid_end = zerosi(self.nb)
        self.hard_end = zerosi(self.nb)
        # The window of the hard form only grows from row to row, so that the
        # sums over it only add photons.
        var lo = 0
        var hi = -1
        for i in range(self.nb):
            var gm = gam[i]
            var g = gm + sqrt(gm * gm - 1.0 + 1.0e-10)
            if not g > 0.0:
                continue
            var top = self.nphot
            while top > 0 and jones_loss(gm, w[top - 1]) == 0.0:
                top -= 1
            var s = 0
            while s < top and w[s] * g <= Z_SOFT:
                s += 1
            # The terms of F cancel near gamma = 1, where the loss changes sign
            # among the soft photons.
            while s > 0 and not (
                jones_loss(gm, w[s - 1]) > 0.1 * gm * jones_f12(w[s - 1] * g)[0]
            ):
                s -= 1
            var h = s
            while h < top and w[h] * g < Z_HARD:
                h += 1
            self.soft_end[i] = s
            self.mid_end[i] = top
            self.hard_end[i] = top
            if h < top and (hi < 0 or (h <= lo and top >= hi)):
                var u = w[top - 1]
                var b1: Float64
                var b2: Float64
                b1, b2 = jones_f12(u / g)
                if gm * b1 + u * b2 <= HARD_TOL * gm * jones_f12(u * g)[0]:
                    self.mid_end[i] = h
                    lo = h
                    hi = top

    def _soft_rows(mut self, gam: Vec, w: Vec, dlnE: Float64):
        """The sum of the power k + 1 of w starts at the photon bin below
        soft_end, where the power is 1. So no power leaves the range of a
        Float64."""
        self.rho = zeros(N_SOFT)
        for k in range(N_SOFT):
            self.rho[k] = c_exp(-Float64(k + 1) * dlnE)
        self.soft = zeros(N_SOFT * self.nb)
        for i in range(self.nb):
            if self.soft_end[i] == 0:
                continue
            var gm = gam[i]
            var g = gm + sqrt(gm * gm - 1.0 + 1.0e-10)
            var u = w[self.soft_end[i] - 1]
            var up = g * g
            var dn = 1.0 / (g * g)
            for k in range(N_SOFT):
                var c1 = global_constant[_S1]()[k]
                var c2 = global_constant[_S2]()[k]
                self.soft[N_SOFT * i + k] = (
                    self.norm
                    * u
                    * (gm * c1 * (up * g - dn / g) - c2 * (up - dn))
                    / (gm * gm * gm)
                )
                up *= g * u
                dn *= u / g

    def _hard_rows(mut self, gam: Vec, w: Vec, dlnE: Float64):
        """With w = wr x, F / w^2 is a sum of the functions phi of x, times
        powers of wr g and of ln(2 wr g) from ln(2 z) = ln(2 wr g) + ln x.
        The functions go up to x^-9 = (wr / w)^9, and the coefficients with
        them up to wr^-9. So the reference photon wr must lie near the photons
        of the window. Far above them, a function overflows. Far below them, a
        coefficient overflows, and its function is 0 or a subnormal with few
        digits. The rows take the photon in the middle of the grid while it
        lies within HARD_REACH of the bottom of their window. This holds on
        every grid of up to 800 photon bins. Otherwise a row takes the bottom
        of its window, and the rows after it take that photon while it lies
        close enough. (With the middle of the grid for every row, the e+- lost
        their inverse-Compton cooling without a message. An example is the
        e+- from 1.4e9 to 6.7e14 eV on the grid of photons from 1e-100 eV to
        1e15 eV.)"""
        self.ref_bin = zerosi(self.nb)
        var r = self.nphot // 2
        var lo = self.nphot
        var hi = -self.nphot
        for i in range(self.nb):
            var a = self.mid_end[i]
            if a == self.hard_end[i]:
                continue
            if abs(Float64(r - a) * dlnE) > HARD_REACH:
                r = a
            self.ref_bin[i] = r
            lo = min(lo, a - r)
            hi = max(hi, self.hard_end[i] - r)
        self.phi_lo = lo
        self.phi = zeros(N_HARD * max(hi - lo, 0))
        for d in range(lo, hi):
            var l = Float64(d) * dlnE
            var q = pd(self.phi).unsafe_offset(N_HARD * (d - lo))
            q[unsafe_offset=0] = 1.0
            q[unsafe_offset=1] = l
            var x = c_exp(-l)
            q[unsafe_offset=2] = x
            q[unsafe_offset=3] = x * l
            q[unsafe_offset=4] = x * l * l
            var x2 = c_exp(-2.0 * l)
            q[unsafe_offset=5] = x2
            q[unsafe_offset=6] = x2 * l
            q[unsafe_offset=7] = x2 * l * l
            var x3 = c_exp(-3.0 * l)
            q[unsafe_offset=8] = x3
            q[unsafe_offset=9] = x3 * l
            for m in range(2, 8):
                q[unsafe_offset=8 + m] = c_exp(-Float64(m + 2) * l)
        self.hard = zeros(N_HARD * self.nb)
        for i in range(self.nb):
            if self.mid_end[i] == self.hard_end[i]:
                continue
            var wr = w[self.ref_bin[i]]
            var gm = gam[i]
            var Z = wr * (gm + sqrt(gm * gm - 1.0 + 1.0e-10))
            var L = c_log(2.0 * Z)
            var f = self.norm / (wr * wr) / (gm * gm * gm)
            var c = pd(self.hard).unsafe_offset(N_HARD * i)
            ref H1 = global_constant[_H1]()
            ref H2 = global_constant[_H2]()
            var z0 = 6.0 * gm - 5.0 * wr / Z
            var z1 = gm * Z - 31.0 / 6.0 * wr
            var zm = 3.0 * gm / Z - 1.5 * wr / (Z * Z)
            c[unsafe_offset=0] = -wr * Z * (L + H2[0])
            c[unsafe_offset=1] = -wr * Z
            c[unsafe_offset=2] = (
                z1 * L + 0.5 * wr * L * L + gm * H1[0] * Z - 0.5 * wr * H2[1]
            )
            c[unsafe_offset=3] = z1 + wr * L
            c[unsafe_offset=4] = 0.5 * wr
            c[unsafe_offset=5] = (
                z0 * L - gm * L * L + 0.5 * gm * H1[1] - 0.25 * wr * H2[2] / Z
            )
            c[unsafe_offset=6] = z0 - 2.0 * gm * L
            c[unsafe_offset=7] = -gm
            c[unsafe_offset=8] = (
                zm * L + 0.25 * gm * H1[2] / Z - 0.125 * wr * H2[3] / (Z * Z)
            )
            c[unsafe_offset=9] = zm
            var v = 0.25 / (Z * Z)
            for m in range(2, 8):
                var h2 = H2[m + 2] if m + 2 < 9 else 0.0
                c[unsafe_offset=8 + m] = v * (
                    0.5 * gm * H1[m + 1] - 0.25 * wr * h2 / Z
                )
                v *= 0.5 / Z
            for k in range(N_HARD):
                c[unsafe_offset=k] *= f

    def rates(self, n: FPtr, f: Float64, res: FPtr):
        """The running sums of a zone add photon densities with one sign, so no
        digits cancel between photons."""
        self._mid_sums(n, res)
        self._add_soft(n, res)
        self._add_hard(n, res)
        for i in range(self.nb):
            # The photons at the energy of the particles cool them least. Far
            # more of them than of all others leave a sum of rounding errors.
            # A sum that is not finite stays as it is, so that the step stops
            # at the rate. (max(NaN, 0) is 0, which hid sums that overflowed.)
            var r = res[unsafe_offset=i]
            res[unsafe_offset=i] = f * (0.0 if r < 0.0 and isfinite(r) else r)

    @inline(.never)
    def _mid_sums(self, n: FPtr, res: FPtr):
        for p in range(len(self.mid_lo)):
            var lo = self.mid_lo[p]
            var hi = self.mid_hi[p]
            count_ops(OPS_KERNEL, (hi - lo) * COOL_ROWS)
            var a = Array[SIMD[DType.float64, WD], 2](
                fill=SIMD[DType.float64, WD](0.0)
            )
            var q = pd(self.mid).unsafe_offset(self.mid_off[p])
            for j in range(lo, hi):
                var v = SIMD[DType.float64, WD](n[unsafe_offset=j])
                comptime for b in range(2):
                    a[b] = (
                        q.unsafe_offset(b * WD)
                        .unsafe_load[width=WD]()
                        .fma(v, a[b])
                    )
                q = q.unsafe_offset(COOL_ROWS)
            for l in range(min(COOL_ROWS, self.nb - p * COOL_ROWS)):
                res[unsafe_offset=p * COOL_ROWS + l] = a[l // WD][l % WD]

    @inline(.never)
    def _add_soft(self, n: FPtr, res: FPtr):
        """The soft zone ends at lower photons for more energetic particles, so
        its sums run up from the last row. Near gamma = 1, it can end lower
        again. The sums then start anew."""
        comptime V = SIMD[DType.float64, N_SOFT]
        var rho = pd(self.rho).unsafe_load[width=N_SOFT]()
        var S = V(0.0)
        var sj = 0
        var c = pd(self.soft)
        var ends = pi_(self.soft_end)
        for i in range(self.nb - 1, -1, -1):
            var e = ends[unsafe_offset=i]
            if e < sj:
                S = V(0.0)
                sj = 0
            count_ops(OPS_BLOCK, (e - sj) * N_SOFT)
            count_ops(OPS_KERNEL, N_SOFT)
            while sj < e:
                S = S.fma(rho, V(n[unsafe_offset=sj]))
                sj += 1
            res[unsafe_offset=i] += (
                c.unsafe_offset(N_SOFT * i).unsafe_load[width=N_SOFT]() * S
            ).reduce_add()

    @inline(.never)
    def _add_hard(self, n: FPtr, res: FPtr):
        """The window of the hard zone grows at both ends from row to row."""
        comptime V = SIMD[DType.float64, N_HARD]
        var H = V(0.0)
        var lo = 0
        var hi = -1
        var r = -1
        var at = 0
        var phi = pd(self.phi)
        var c = pd(self.hard)
        for i in range(self.nb):
            var a = self.mid_end[i]
            var b = self.hard_end[i]
            if a >= b:
                continue
            if self.ref_bin[i] != r:
                r = self.ref_bin[i]
                at = r + self.phi_lo
                H = V(0.0)
                lo = a
                hi = a
            count_ops(OPS_KERNEL, (lo - a + b - hi + 1) * N_HARD)
            while lo > a:
                lo -= 1
                H = (
                    phi.unsafe_offset(N_HARD * (lo - at))
                    .unsafe_load[width=N_HARD]()
                    .fma(V(n[unsafe_offset=lo]), H)
                )
            while hi < b:
                H = (
                    phi.unsafe_offset(N_HARD * (hi - at))
                    .unsafe_load[width=N_HARD]()
                    .fma(V(n[unsafe_offset=hi]), H)
                )
                hi += 1
            res[unsafe_offset=i] += (
                c.unsafe_offset(N_HARD * i).unsafe_load[width=N_HARD]() * H
            ).reduce_add()
