"""The program prints the integral of am3_mojo's full gamma-gamma pair spectrum
over phibar, for tests/unit/test_fixes.py (1/4 is exact)."""

from std.math import sqrt

from am3_mojo.model.arrays import AM3Arrays
from am3_mojo.model.runparams import RunParams
from am3_mojo.physics.gamma_gamma.electrons import Pair
from am3_mojo.utils.libm import c_exp


def gamma_gamma_norm_of(pair: Pair, x: Float64, x1: Float64) -> Float64:
    var T = x + x1
    var v_max = pair._v_max(x, x1)
    # The integral is in v = ln(gm / gp), where the spectrum is flat up to its
    # edges. The panels are short enough for its lines where both photons are
    # above m_e c^2.
    var m = 1 + Int(512.0 * v_max)
    var r = v_max / Float64(m)
    var total = 0.0
    for p in range(m):
        var c = -v_max + (2.0 * Float64(p) + 1.0) * r
        for n in range(len(pair.gl_x)):
            var v = c + r * pair.gl_x[n]
            var gm = T / (1.0 + c_exp(-v))
            var gp = T / (1.0 + c_exp(v))
            total += pair.gl_w[n] * r * pair.RggD1(gm, x, x1) * gm * gp / T
    return total / pair.phibar(x, x1)


def gamma_gamma_norm(dat: AM3Arrays):
    var rp = RunParams()
    var pair = Pair(rp, dat, False)
    var products: List[Float64] = [
        1.11,
        1.22,
        1.5,
        2.2,
        5.0,
        20.0,
        400.0,
        8e3,
        1e5,
    ]
    var ratios: List[Float64] = [1.0, 10.0, 1e2, 1e4, 1e9, 1e15, 1e21]
    for s in products:
        for q in ratios:
            var x1 = sqrt(s / q)
            print(gamma_gamma_norm_of(pair, s / x1, x1))


def main() raises:
    gamma_gamma_norm(AM3Arrays())
