"""Bremsstrahlung of the e+- on the protons and the electrons of the target
gas.

The code follows Blumenthal & Gould (1970, Rev. Mod. Phys. 42, 237). Their
eq. 3.1 is the cross section on an unshielded charge Ze in the extreme
relativistic limit (E_i, E_f >> m c^2). In that limit, e-e bremsstrahlung on
electrons at rest equals e-p bremsstrahlung (their Sec. 3.4). So the gas
counts n_p + n_e charges per cm^3. With n_e = n_p, this count is
Z (Z + 1) = 2 per proton, as in their eq. 3.53 for a completely ionized
medium.

The continuous loss of the e+- is the grid sum of the emission, so that the
photons get the energy that the e+- lose. Up to the grid and the cut at
E_f = m c^2 (2.8 % at gamma = 10), this loss is the form of eq. 3.53 with
n_p + n_e for its sum. At n_e = n_p, it is eq. 3.53 itself.
tests/literature_checks/target_gas/README.md gives the derivations.

Limits:
  * Eq. 3.1 is correct for E_i, E_f >> m c^2. Below gamma ~ 2 and for the
    photons that leave the e+- near rest, it is only approximate. There, with
    n_e near n_p, the Coulomb losses are larger by far (about 3500 times at
    gamma = 2 for n_e = n_p = 1 cm^-3). With far fewer electrons, they are
    not.
  * The bremsstrahlung loss is continuous, but an e+- is likely to lose a
    large part of its energy to one photon. Sec. 5.4 of Blumenthal & Gould
    treats the discrete loss.
"""

from am3_mojo.model.arrays import AM3Arrays
from am3_mojo.utils.buffers import Vec, zeros
from am3_mojo.utils.constants import ALPHA_RE2, C_LIGHT, SIGMA_T, T_SSC
from am3_mojo.utils.libm import c_exp, c_log
from am3_mojo.utils.linalg import MatD


def brems_cross_section(g: Float64, eps: Float64) -> Float64:
    """The cross section per unit ln(eps) is eq. 3.1 of Blumenthal & Gould for
    Z = 1, in units of alpha r_0^2."""
    var gf = g - eps
    if eps <= 0.0 or gf < 1.0:
        return 0.0
    return (
        4.0
        * (g * g + gf * gf - (2.0 / 3.0) * g * gf)
        / (g * g)
        * (c_log(2.0 * g * gf / eps) - 0.5)
    )


def brems_kernel(dat: AM3Arrays, mut K: MatD, mut aloss1: Vec):
    """The bin of the cut at E_f = m c^2 takes the energy of its photons below
    the cut, as photons of the bin energy. The photons of that bin carry the
    largest energy. With the cross section at the bin energy alone, the loss
    is 2-4 % off eq. 3.53."""
    var nl = dat.nbins_lep
    var ng = dat.nbins_pho
    var dl = dat.dlnE
    K = MatD(ng, nl)
    aloss1 = zeros(nl)
    # These are the nodes and the weights of 8-point Gauss-Legendre on [-1, 1].
    var xs: List[Float64] = [
        0.1834346424956498,
        0.5255324099163290,
        0.7966664774136267,
        0.9602898564975363,
    ]
    var ws: List[Float64] = [
        0.3626837833783620,
        0.3137066458778873,
        0.2223810344533745,
        0.1012285362903763,
    ]
    var f = ALPHA_RE2 * SIGMA_T * C_LIGHT * T_SSC
    for i in range(nl):
        var g = dat.egrid_lep[i]
        if g <= 1.0:
            continue
        var tcut = c_log(g - 1.0)
        var e = 0.0
        for k in range(ng):
            var eps = dat.egrid_pho[k]
            var t = c_log(eps)
            var lo = t - 0.5 * dl
            if lo >= tcut:
                break
            var v: Float64
            if t + 0.5 * dl <= tcut:
                v = brems_cross_section(g, eps)
            else:
                var h = 0.5 * (tcut - lo)
                var m = lo + h
                var w = 0.0
                for j in range(4):
                    for s in [-1.0, 1.0]:
                        var x = c_exp(m + s * h * xs[j])
                        w += ws[j] * x * brems_cross_section(g, x)
                v = w * h / (eps * dl)
            v *= f
            K.set(k, i, v)
            e += eps * v
        aloss1[i] = e * dl / g
