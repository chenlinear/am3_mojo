"""The model of the charged pions is the Born term of point-like pions times a
form factor, plus the f2(1270) resonance. The model of the neutral pions is the
f2(1270) alone, because the photons do not couple to point-like neutral
pions."""

from std.math import sqrt
from am3_mojo.physics.gamma_gamma.common import GGCoef
from am3_mojo.utils.constants import (
    C_LIGHT,
    H_PLANCK,
    MASS_E,
    MASS_PI,
    MASS_PI0,
    PI,
    SIGMA_T,
)

# The constants are the f2(1270) of PDG 2026, the radius of its width, and the
# s0 of F(s), fitted to the measured cross sections. See
# tests/literature_checks/gamma_gamma/README.md, Pion pairs.
comptime HBARC: Float64 = H_PLANCK / (2.0 * PI) * C_LIGHT
comptime F2_MASS: Float64 = 1.2754
comptime F2_WIDTH: Float64 = 0.1866
comptime F2_GAMMA_GAMMA: Float64 = 2.6e-6
# This value is for pi pi. 2/3 of the pi pi are pi+ pi-, and 1/3 are pi0 pi0.
comptime F2_B_PIPI: Float64 = 0.843
comptime F2_RADIUS: Float64 = 1.0e-13 / HBARC
comptime PION_S0: Float64 = 1.3
# q^5 in f2_width overflows from q = 4.5e61 (s = 3e123 GeV^2), which grids
# from E_max = 1e71 eV reach. So from F2_Q_LARGE on, the function divides
# q^5 by D(z) first. There, sigma_f2 is 0 in Float64 anyway, because
# s (s - M^2)^2 overflows from s = 6e102 GeV^2. So the switch changes no
# result.
comptime F2_Q_LARGE: Float64 = 1.0e60


def f2_width(
    s: Float64, beta: Float64, mass: Float64
) -> Tuple[Float64, Float64]:
    """The energy dependence of the width is the Blatt-Weisskopf form with
    D(z) = z^2 + 3 z + 9."""
    var M = F2_MASS
    var W = sqrt(s)
    var pR2 = 0.25 * M * M - mass * mass
    var R2 = F2_RADIUS * F2_RADIUS
    var zR = pR2 * R2
    var z = 0.25 * s * beta * beta * R2
    var q = 0.5 * W / sqrt(pR2)
    var q2 = q * q
    var b2 = beta * beta
    var g5: Float64
    if q < F2_Q_LARGE:
        g5 = (
            F2_WIDTH
            * (q2 * q2 * q)
            * (M / W)
            * (zR * zR + 3.0 * zR + 9.0)
            / (z * z + 3.0 * z + 9.0)
        )
    else:
        # z = q^2 beta^2 zR, so q^5 / D(z) is
        # q / (beta^4 zR^2 + 3 beta^2 zR / q^2 + 9 / q^4).
        g5 = (
            F2_WIDTH
            * q
            * (M / W)
            * (zR * zR + 3.0 * zR + 9.0)
            / (b2 * b2 * zR * zR + 3.0 * b2 * zR / q2 + 9.0 / (q2 * q2))
        )
    return (g5 * b2 * b2 * beta, g5)


def f2_term(
    sme: Float64, beta: Float64, mass: Float64, share: Float64
) -> Float64:
    var s = sme * MASS_E * MASS_E
    # The factor 40 is 8 (2 J + 1) with J = 2.
    var M2 = F2_MASS * F2_MASS
    var G = f2_width(s, beta, mass)
    var dm = s - M2
    var sig5 = (
        40.0
        * PI
        * F2_GAMMA_GAMMA
        * share
        * G[1]
        * M2
        / (s * (dm * dm + M2 * G[0] * G[0]))
        * (HBARC * HBARC)
    )
    return sme * sme * (15.0 / 16.0) * sig5 / SIGMA_T


def pion_coef(mu: Float64, eps: Float64, beta: Float64) -> GGCoef:
    var sme = 4.0 * mu * mu / eps
    var s = sme * MASS_E * MASS_E
    var r = s / PION_S0
    var r2 = r * r
    var f = 1.5 * mu * mu / eps / sqrt(1.0 + r2 * r2)
    var p4 = f2_term(sme, beta, MASS_PI, F2_B_PIPI * 2.0 / 3.0)
    return GGCoef(
        f + p4 * eps * eps,
        -8.0 * p4 * eps,
        p4 * (16.0 + 8.0 * eps),
        -32.0 * p4,
        16.0 * p4,
        -2.0 * f * eps,
        2.0 * f * eps * eps,
    )


def neutral_pion_coef(mu: Float64, eps: Float64, beta: Float64) -> GGCoef:
    """The coefficients give the distribution of one pi0 of the pair. So their
    integral over u is the cross section, and a collision makes two pi0 of this
    distribution."""
    var sme = 4.0 * mu * mu / eps
    var p4 = f2_term(sme, beta, MASS_PI0, F2_B_PIPI / 3.0)
    return GGCoef(
        p4 * eps * eps,
        -8.0 * p4 * eps,
        p4 * (16.0 + 8.0 * eps),
        -32.0 * p4,
        16.0 * p4,
        0.0,
        0.0,
    )
