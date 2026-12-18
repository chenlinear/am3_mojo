"""The program prints, for tests/unit/test_added_processes.py, the e+e-
annihilation spectrum v dsigma/dk / (sigma_T c) (eq. 55 of Svensson 1982, both
photons).

Arguments: triples (k, gamma_+, gamma_-), with k in m_e c^2."""

from std.sys import argv

from am3_mojo.physics.electron_positron.annihilation import (
    _emissivity,
    beta_gamma,
    gcm_limits,
)
from am3_mojo.utils.constants import PI_RE2


def main() raises:
    var args = argv()
    for i in range(1, len(args) - 2, 3):
        var k = Float64(String(args[i]))
        var gp = Float64(String(args[i + 1]))
        var gm = Float64(String(args[i + 2]))
        var gcm_min: Float64
        var gcm_max: Float64
        gcm_min, gcm_max = gcm_limits(gp, gm)
        var pref = PI_RE2 / (beta_gamma(gp) * gp * beta_gamma(gm) * gm)
        print(_emissivity(k, gp, gm, gcm_min, gcm_max, pref))
