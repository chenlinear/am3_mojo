"""The neutrino flavors after oscillations, far from the source.

A source beyond the Solar System is many oscillation lengths away. One
oscillation takes the length 4 pi E / Delta m^2 (hbar = c = 1). For the smaller
splitting, Delta m^2_21 = 7.60e-5 eV^2, and E = 1 PeV, this length is 3.3e15 cm
(0.001 pc). The spread of the energies in a bin then averages the oscillating
terms to zero. So the code uses the average,

    P(a -> b) = sum_i |U_ai|^2 |U_bi|^2,

which is the same for neutrinos and antineutrinos
(tests/literature_checks/neutrino_oscillation/README.md).

Limits:
  * The probabilities are those in vacuum. They leave out matter, which changes
    the mixing in a dense source and inside the Earth.
  * They leave out neutrino decay and other physics beyond three flavors.
  * The getters mix the densities in the source. They apply no escape,
    distance, redshift or Doppler factor.
  * The code leaves out the errors of the parameters. One parameter at the end
    of its error changes the P(a -> b) by up to 0.016. All four together change
    them by up to 0.027.
  * Within a few oscillation lengths of the source, the average does not hold.
"""

from std.math import cos, sqrt
from am3_mojo.utils.constants import (
    DELTA_CP,
    SIN2_THETA12,
    SIN2_THETA13,
    SIN2_THETA23,
    SIN2_THETA23_INVERTED,
)

comptime N_FLAVORS = 3


def mixing_squares(inverted: Bool) -> Array[Float64, 9]:
    """Of the parameters of PDG 2026, only sin^2(theta_23) depends on the mass
    ordering."""
    var s12 = SIN2_THETA12
    var s23 = SIN2_THETA23_INVERTED if inverted else SIN2_THETA23
    var s13 = SIN2_THETA13
    var c12 = 1.0 - s12
    var c23 = 1.0 - s23
    var c13 = 1.0 - s13
    var j = 2.0 * sqrt(s12 * c12 * s23 * c23 * s13) * cos(DELTA_CP)
    var e1 = c12 * c13
    var e2 = s12 * c13
    var e3 = s13
    var m1 = s12 * c23 + c12 * s23 * s13 + j
    var m2 = c12 * c23 + s12 * s23 * s13 - j
    var m3 = s23 * c13
    var u: Array[Float64, 9] = [
        e1,
        e2,
        e3,
        m1,
        m2,
        m3,
        1.0 - e1 - m1,
        1.0 - e2 - m2,
        1.0 - e3 - m3,
    ]
    return u^


def oscillation_probabilities(inverted: Bool) -> Array[Float64, 9]:
    var u = mixing_squares(inverted)
    var p: Array[Float64, 9] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    for a in range(N_FLAVORS):
        for b in range(N_FLAVORS):
            var s = 0.0
            for i in range(N_FLAVORS):
                s += u[N_FLAVORS * a + i] * u[N_FLAVORS * b + i]
            p[N_FLAVORS * a + b] = s
    return p^
