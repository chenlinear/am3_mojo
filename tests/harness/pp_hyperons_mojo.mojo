"""The program prints am3_mojo's hyperons of pp collisions
(tests/unit/test_added_processes.py).

Arguments: F E x... | moments E... | shares | grid | D | kernel | column j...,
with the proton energy E in GeV and the proton bin j.
"""

from std.sys import argv

from am3_mojo.model.arrays import AM3Arrays
from am3_mojo.model.decay_particles import (
    N_AT_ONCE_PROD,
    X_LAM,
    X_SIG0,
    X_SIGM,
    X_SIGP,
    X_XI0,
    X_XIM,
    at_once_product,
)
from am3_mojo.physics.decay.short_lived import (
    at_once_tables,
    short_lived_tables,
)
from am3_mojo.physics.proton_proton.hyperons import (
    pp_hyperon_F,
    pp_hyperon_moments,
    pp_hyperon_share,
    pp_hyperon_species,
)
from am3_mojo.physics.proton_proton.proton_proton import ProtonProton
from am3_mojo.utils.buffers import Vec, pd, zeros
from am3_mojo.utils.constants import C_LIGHT


def print_row(v: Vec):
    var line = String()
    for k in range(len(v)):
        line += String(v[k], " ")
    print(line)


def main() raises:
    var args = argv()
    var mode = String(args[1]) if len(args) > 1 else String("kernel")
    if mode == "F":
        var E = Float64(String(args[2]))
        for k in range(3, len(args)):
            print(pp_hyperon_F(Float64(String(args[k])), E))
    elif mode == "moments":
        for k in range(2, len(args)):
            var n: Float64
            var e: Float64
            n, e = pp_hyperon_moments(Float64(String(args[k])))
            print(n, e)
    elif mode == "shares":
        var ys: List[Int] = [X_LAM, X_SIGP, X_SIG0, X_SIGM, X_XI0, X_XIM]
        for y in ys:
            print(pp_hyperon_share(y))
    elif mode == "grid":
        var dat = AM3Arrays()
        print(
            dat.nbins_had,
            dat.nbins_pho_hadgrid,
            dat.ind_min_energy_pho_hadgrid,
            dat.dlnE,
        )
        var line = String()
        for i in range(dat.nbins_had):
            line += String(dat.egrid_had[i], " ")
        print(line)
        line = String()
        for i in range(dat.nbins_pho_hadgrid):
            line += String(dat.egrid_had_photons[i], " ")
        print(line)
    elif mode == "D":
        var dat = AM3Arrays()
        var K = dat.nbins_had - 1 + dat.ind_min_energy_pho_hadgrid
        var sp = pp_hyperon_species()
        var F = short_lived_tables(dat.dlnE, K, sp)
        for k in range(K + 1):
            var line = String()
            for q in range(N_AT_ONCE_PROD):
                var d = 0.0
                for y in sp:
                    d += pp_hyperon_share(y) * F[y][at_once_product(q)][k]
                line += String(d, " ")
            print(line)
    elif mode == "kernel":
        var dat = AM3Arrays()
        var pp = ProtonProton(dat, False)
        pp.initialize_kernels(
            dat,
            100.0,
            0,
            0,
            False,
            False,
            False,
            True,
            False,
            False,
            False,
            at_once_tables(dat, ProtonProton.at_once_species(False, True)),
        )
        for j in range(dat.nbins_had):
            print(
                dat.egrid_had[j],
                C_LIGHT * pp.sigma_inel_pipm[j],
                pp.hyperons.n_Y[j],
                pp.hyperons.e_Y[j],
                pp.hyperons.sig_kappa_Y[j],
            )
    elif mode == "column":
        var dat = AM3Arrays()
        var pp = ProtonProton(dat, False)
        pp.initialize_kernels(
            dat,
            100.0,
            0,
            0,
            False,
            False,
            False,
            True,
            False,
            False,
            False,
            at_once_tables(dat, ProtonProton.at_once_species(False, True)),
        )
        for k in range(2, len(args)):
            var j = Int(String(args[k]))
            var source = zeros(dat.nbins_had)
            for l in range(dat.nbins_had):
                source[l] = pp.hyperons.KER_PP2Y.get(l, j)
            var pip = zeros(dat.nbins_had)
            var pim = zeros(dat.nbins_had)
            var pi0 = zeros(dat.nbins_had)
            var photons = zeros(dat.nbins_pho_hadgrid)
            pp.hyperons.decay.apply(
                pd(source), dat.dlnE, pd(pip), pd(pim), pd(pi0), pd(photons)
            )
            _ = source^  # The products read it through a pointer.
            print_row(pip)
            print_row(pim)
            print_row(pi0)
            print_row(photons)
    else:
        raise Error("unknown mode " + mode)
