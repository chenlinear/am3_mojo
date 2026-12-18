"""Several products of pp collisions share these parts. sigma_inel_Kafexhiu is
AM3's inelastic cross section (ProtonProton.cc)."""

from std.math import sqrt
from am3_mojo.model.arrays import AM3Arrays
from am3_mojo.model.at_once_decay import AtOnceDecay
from am3_mojo.utils.buffers import FPtr, Vec, VecI, fill_zero, pd, zeros
from am3_mojo.utils.constants import C_LIGHT, MASS_P, MILLIBARN
from am3_mojo.utils.libm import c_exp, c_log, c_pow
from am3_mojo.utils.linalg import MatD
from am3_mojo.utils.specfun import grid_share


def sigma_inel_Kafexhiu(Eproton: Float64, mpi: Float64) -> Float64:
    """The cross section is that of AM3 (Kafexhiu et al. 2014, eq. 1)."""
    var T_th = 2.0 * mpi + mpi * mpi / (2.0 * MASS_P)
    var T_p = Eproton - MASS_P
    var L = c_log(T_p / T_th)
    var cutoff = c_pow(T_th / T_p, 1.9)
    if T_p > T_th:
        return (
            (30.7 - 0.96 * L + 0.18 * L * L)
            * c_pow(1.0 - cutoff, 3.0)
            * MILLIBARN
        )
    return 0.0


@inline(.always)
def _split_bins(E: Float64, dat: AM3Arrays) -> Tuple[Int, Float64]:
    """The hadron grid starts at 1 GeV, so ln E_0 = 0."""
    return grid_share(E, pd(dat.egrid_had), 0.0, dat.dlnE, dat.nbins_had)


@inline(.always)
def _add_split(
    q: FPtr,
    ref l: VecI,
    ref w: Vec,
    ref n: Vec,
    dens: Float64,
    beam: FPtr,
    nh: Int,
):
    for j in range(nh):
        var lj = l[j]
        if lj < 0:
            continue
        var r = n[j] * dens * beam[unsafe_offset=j]
        q[unsafe_offset=lj] += (1.0 - w[j]) * r
        q[unsafe_offset=lj + 1] += w[j] * r


# ------------------------------------------------------------------------------
# hadrons of pp collisions that decay at once: the eta and the hyperons
# ------------------------------------------------------------------------------
def _at_once_moments[
    F: def(Float64, Float64) thin -> Float64
](Ep: Float64, m: Float64) -> Tuple[Float64, Float64]:
    """F = 0 at the first and last points, x = m / E_p and x = 1. The sum leaves
    out the first point, because rounding can put it on either side of the
    threshold. The sum takes x = 1 for the last point. There, exp of the
    rounded ln x can fall an ulp below 1. At that x, x^alpha of the F_pi of
    Kelner et al. rounds to 1, and F_pi is 0 times infinity."""
    comptime N = 4000
    var lx0 = c_log(m / Ep)
    var h = -lx0 / Float64(N)
    var n = 0.0
    var e = 0.0
    for k in range(1, N + 1):
        var x = 1.0 if k == N else c_exp(lx0 + Float64(k) * h)
        var w = h * (0.5 if k == N else 1.0)
        var f = F(x, Ep) * x
        n += w * f
        e += w * f * x
    return (n, e)


def _threshold_fit(
    Ep: Float64,
    n_t: Float64,
    sqrt_s_th: Float64,
    E_t: Float64,
    a: Float64,
    b: Float64,
) -> Float64:
    var mp = MASS_P
    var s = 2.0 * mp * mp + 2.0 * mp * Ep
    var st = sqrt_s_th * sqrt_s_th
    if s <= st:
        return 0.0
    var s1 = 2.0 * mp * mp + 2.0 * mp * E_t
    return n_t * c_pow((1.0 - st / s) / (1.0 - st / s1), a) * c_pow(s / s1, b)


def _fill_at_once_source[
    F: def(Float64, Float64) thin -> Float64,
    mult_fit: def(Float64, Float64) thin -> Float64,
](
    dat: AM3Arrays,
    sigma_inel: Vec,
    decay: AtOnceDecay,
    E_t: Float64,
    m: Float64,
    mut KER: MatD,
    mut sig_kappa: Vec,
    mut n_h: Vec,
    mut e_h: Vec,
):
    """In sig_kappa, the pi+- count from hadron bin 2 on, because the solver
    empties bins 0 and 1 after every step. The pi0 count from every bin,
    because they decay into photons at once."""
    var nh = dat.nbins_had
    var dlnE = dat.dlnE
    KER = MatD(nh, nh)
    var mp = MASS_P
    var nt: Float64
    var et: Float64
    nt, et = _at_once_moments[F](E_t, m)
    var K_h = et * E_t / nt / (E_t - mp)
    var h = zeros(nh)
    var pip = zeros(nh)
    var pim = zeros(nh)
    var pi0 = zeros(nh)
    var photons = zeros(dat.nbins_pho_hadgrid)
    for j in range(nh):
        var Ej = dat.egrid_had[j]
        fill_zero(h)
        if Ej >= E_t:
            for l in range(j):
                var El = dat.egrid_had[l]
                h[l] = F(El / Ej, Ej) * El / Ej
        else:
            var n = mult_fit(Ej, nt) / dlnE
            if n <= 0.0:
                continue
            var g_cm = sqrt((Ej + mp) / (2.0 * mp))
            var l: Int
            var w: Float64
            l, w = _split_bins(max(K_h * (Ej - mp), g_cm * m), dat)
            if l < 0:
                continue
            h[l] = (1.0 - w) * n
            h[l + 1] = w * n
        var csig = C_LIGHT * sigma_inel[j]
        for l in range(nh):
            n_h[j] += dlnE * h[l]
            e_h[j] += dlnE * h[l] * dat.egrid_had[l] / Ej
            KER.set(l, j, csig * h[l])
        decay.apply(pd(h), dlnE, pd(pip), pd(pim), pd(pi0), pd(photons))
        var e = 0.0
        for i in range(nh):
            var pions = pi0[i] + (pip[i] + pim[i] if i >= 2 else 0.0)
            e += pions * dat.egrid_had[i]
        for i in range(len(photons)):
            e += photons[i] * dat.egrid_had_photons[i]
        sig_kappa[j] = dlnE * sigma_inel[j] * e / Ej
