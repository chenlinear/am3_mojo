"""The program prints am3_mojo's eta mesons of photo-hadronic interactions
(tests/unit/test_added_processes.py).

Arguments: source j, with the hadron bin j.
"""

from std.sys import argv

from am3_mojo.model.arrays import AM3Arrays
from am3_mojo.model.particles import (
    P_neutrons,
    P_photons_on_had_grid,
    P_protons,
)
from am3_mojo.physics.decay.short_lived import (
    at_once_tables,
    short_lived_branches,
)
from am3_mojo.physics.proton_gamma.proton_gamma import ProtonGamma
from am3_mojo.utils.buffers import fill_zero
from am3_mojo.utils.constants import MASS_P


def main() raises:
    var args = argv()
    if String(args[1]) != "source":
        raise Error("unknown mode " + String(args[1]))
    var j = Int(String(args[2]))
    var dat = AM3Arrays()
    var P = ProtonGamma(
        dat, False, short_lived_branches(ProtonGamma.hyperon_species())
    )
    P.initialize_kernels(
        dat,
        dat.nbins_pho_hadgrid,
        False,
        True,
        False,
        at_once_tables(dat, ProtonGamma.at_once_species(True)),
    )
    P.set_kaons(False)
    P.set_charm(False)
    P.set_eta(True)
    var nh = dat.nbins_had
    var dl = dat.dlnE
    for nucleon in range(2):
        for k in range(dat.nbins_pho_hadgrid):
            fill_zero(dat.n[P_protons])
            fill_zero(dat.n[P_neutrons])
            fill_zero(dat.n[P_photons_on_had_grid])
            dat.n[P_protons if nucleon == 0 else P_neutrons][j] = 1.0
            dat.n[P_photons_on_had_grid][k] = 1.0
            P.Calc_PG_PhotonConvolution(dat)
            P.Calc_PG_PionSrc(dat)
            P.Calc_PG_EtaSrc(dat)
            var n_eta = 0.0
            var e_eta = 0.0
            var n_q: List[Float64] = [0.0, 0.0, 0.0, 0.0]
            var e_q: List[Float64] = [0.0, 0.0, 0.0, 0.0]
            for i in range(nh):
                var E = dat.egrid_had[i] / dat.egrid_had[j]
                n_eta += P.eta.qE[i]
                e_eta += P.eta.qE[i] * E
                n_q[0] += P.eta.qpip_E[i]
                n_q[1] += P.eta.qpim_E[i]
                n_q[2] += P.eta.qpi0_E[i]
                e_q[0] += P.eta.qpip_E[i] * E
                e_q[1] += P.eta.qpim_E[i] * E
                e_q[2] += P.eta.qpi0_E[i] * E
            for i in range(dat.nbins_pho_hadgrid):
                var E = dat.egrid_had_photons[i] / dat.egrid_had[j]
                n_q[3] += P.eta.qgam_E[i]
                e_q[3] += P.eta.qgam_E[i] * E
            var y2 = 2.0 * dat.egrid_had[j] * dat.egrid_had_photons[k] / MASS_P
            var line = String(nucleon, " ", k, " ", y2, " ")
            line += String(n_eta * dl, " ", e_eta * dl)
            for q in range(4):
                line += String(" ", n_q[q] * dl, " ", e_q[q] * dl)
            print(line)
