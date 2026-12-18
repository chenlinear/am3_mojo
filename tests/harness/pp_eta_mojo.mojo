"""The program prints am3_mojo's eta mesons of pp collisions
(tests/unit/test_added_processes.py).

Arguments: F E x... | moments E... | D | kernel | column j..., with the
proton energy E in GeV and the proton bin j.
"""

from std.sys import argv

from am3_mojo.model.arrays import AM3Arrays
from am3_mojo.model.decay_particles import (
    N_AT_ONCE_PROD,
    X_ETA,
    at_once_product,
)
from am3_mojo.physics.decay.short_lived import (
    at_once_tables,
    short_lived_tables,
)
from am3_mojo.physics.proton_proton.eta import (
    pp_eta_F,
    pp_eta_moments,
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
            print(pp_eta_F(Float64(String(args[k])), E))
    elif mode == "moments":
        for k in range(2, len(args)):
            var n: Float64
            var e: Float64
            n, e = pp_eta_moments(Float64(String(args[k])))
            print(n, e)
    elif mode == "D":
        var dat = AM3Arrays()
        var K = dat.nbins_had - 1 + dat.ind_min_energy_pho_hadgrid
        var sp: List[Int] = [X_ETA]
        var F = short_lived_tables(dat.dlnE, K, sp)
        for k in range(K + 1):
            var line = String()
            for q in range(N_AT_ONCE_PROD):
                line += String(F[X_ETA][at_once_product(q)][k], " ")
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
            True,
            False,
            False,
            False,
            False,
            at_once_tables(dat, ProtonProton.at_once_species(True, False)),
        )
        for j in range(dat.nbins_had):
            print(
                dat.egrid_had[j],
                C_LIGHT * pp.sigma_inel_pipm[j],
                pp.eta.n_E[j],
                pp.eta.e_E[j],
                pp.eta.sig_kappa_E[j],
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
            True,
            False,
            False,
            False,
            False,
            at_once_tables(dat, ProtonProton.at_once_species(True, False)),
        )
        for k in range(2, len(args)):
            var j = Int(String(args[k]))
            var source = zeros(dat.nbins_had)
            for l in range(dat.nbins_had):
                source[l] = pp.eta.KER_PP2E.get(l, j)
            var pip = zeros(dat.nbins_had)
            var pim = zeros(dat.nbins_had)
            var pi0 = zeros(dat.nbins_had)
            var photons = zeros(dat.nbins_pho_hadgrid)
            pp.eta.decay.apply(
                pd(source), dat.dlnE, pd(pip), pd(pim), pd(pi0), pd(photons)
            )
            _ = source^  # The products read it through a pointer.
            print_row(pip)
            print_row(pim)
            print_row(pi0)
            print_row(photons)
    else:
        raise Error("unknown mode " + mode)
