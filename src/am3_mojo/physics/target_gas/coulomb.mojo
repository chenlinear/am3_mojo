"""The Coulomb losses of the protons and the e+- to the electrons of the cold
target gas.

The loss, -dE/dt = (3/2) sigma_T m_e c^3 n_e ln(Lambda) / beta, is the form of
Dermer, Miller & Li (1996, ApJ 456, 106, Sec. 3.2), with
4 pi r_e^2 = (3/2) sigma_T. With a constant ln(Lambda) = 20 for protons, it is
eq. 4.22 of Mannheim & Schlickeiser (1994) for a cold plasma (their eq. 29).
tests/literature_checks/target_gas/README.md gives the derivations.

Limits:
  * The gas is cold. The Coulomb rate is correct for particles much faster
    than the electrons of the gas, beta >> (k T / m_e c^2)^(1/2). Lepton bin 0
    (gamma = 1) has no loss (AM3's solver keeps bins 0 and 1 empty).
  * The code leaves out the Coulomb losses to the protons of the gas, which
    are smaller by about m_e / m_p per proton. So n_p does not enter the
    Coulomb loss. This is correct while n_e >> n_p / 1836.
  * The code leaves out pions, muons and kaons, because they decay long before
    they lose energy to the gas.
"""

from std.math import sqrt
from am3_mojo.utils.constants import (
    C_LIGHT,
    E_CHARGE,
    H_PLANCK,
    MASS_E,
    MEC2_ERG,
    PI,
    SIGMA_T,
)
from am3_mojo.utils.libm import c_log


def plasma_energy(n_e: Float64) -> Float64:
    var m_e = MEC2_ERG / (C_LIGHT * C_LIGHT)
    return (
        H_PLANCK / (2.0 * PI) * sqrt(4.0 * PI * n_e * E_CHARGE * E_CHARGE / m_e)
    )


def coulomb_log(m: Float64, E: Float64, hw: Float64) -> Float64:
    """The result is zero where the logarithm is negative, because the form
    needs Lambda >> 1."""
    var p2 = E * E - m * m
    if p2 <= 0.0 or hw <= 0.0:
        return 0.0
    var p = sqrt(p2)
    var s = m * m + MASS_E * MASS_E + 2.0 * MASS_E * E
    var pstar = MASS_E * p / sqrt(s)
    return max(c_log(p / E * pstar / hw), 0.0)


def coulomb_loss(m: Float64, E: Float64, n_e: Float64) -> Float64:
    var p2 = E * E - m * m
    if p2 <= 0.0 or n_e <= 0.0:
        return 0.0
    var beta = sqrt(p2) / E
    var L = coulomb_log(m, E, plasma_energy(n_e))
    return 1.5 * SIGMA_T * C_LIGHT * n_e * MASS_E * L / (beta * E)
