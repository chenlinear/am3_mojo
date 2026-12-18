"""The program prints what ProtonGamma's step functions make of the nucleons of
one hadron bin (tests/unit/test_added_processes.py).

Arguments: the hadron bin, then 1 or 0 for kaons, for eta and for charm
hadrons."""

from std.sys import argv

from am3_mojo.model.arrays import AM3Arrays
from am3_mojo.model.particles import (
    CDM,
    CDP,
    CDSM,
    CDSP,
    CLC,
    CLCB,
    KM,
    KP,
    N_CHARM,
    N_KAON,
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
    var j = Int(String(args[1]))
    var kaons = Int(String(args[2])) == 1
    var eta = Int(String(args[3])) == 1
    var charm = Int(String(args[4])) == 1
    var dat = AM3Arrays()
    var P = ProtonGamma(
        dat, False, short_lived_branches(ProtonGamma.hyperon_species())
    )
    P.initialize_kernels(
        dat,
        dat.nbins_pho_hadgrid,
        kaons,
        eta,
        charm,
        at_once_tables(dat, ProtonGamma.at_once_species(eta)),
    )
    P.set_kaons(kaons)
    P.set_eta(eta)
    P.set_charm(charm)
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
            P.Calc_PG_ProtonNeutronReinj(dat)
            P.Calc_PG_ProtonNeutronLoss()
            P.Calc_PG_PionSrc(dat)
            P.Calc_PG_KaonSrc(dat)
            P.Calc_PG_EtaSrc(dat)
            P.Calc_PG_CharmSrc(dat)
            var lost = P.pions.afPG_PRO[j] * dl
            if lost <= 0.0:
                continue
            # The two-body kaon steps keep the nucleon's energy but can change
            # its type (PGHyperons.set_conversion). The nucleons that they make
            # are in QPG_PROGen and QPG_NTRGen, so the ones that they take away
            # count against the products.
            var conv = (
                P.hyperons.afPG_convP[j] if nucleon
                == 0 else P.hyperons.afPG_convN[j]
            )
            var q = -conv if nucleon == 0 else 0.0
            var nb = -conv
            var e = -conv * dat.egrid_had[j]
            for i in range(nh):
                var E = dat.egrid_had[i]
                q += P.pions.QPG_PROGen[i] + P.pions.qpip[i] - P.pions.qpim[i]
                q += P.kaons.qK[KP][i] - P.kaons.qK[KM][i]
                q += (
                    P.charm.qC[CDP][i]
                    - P.charm.qC[CDM][i]
                    + P.charm.qC[CDSP][i]
                )
                q += (
                    P.charm.qC[CLC][i]
                    - P.charm.qC[CDSM][i]
                    - P.charm.qC[CLCB][i]
                )
                nb += P.pions.QPG_PROGen[i] + P.pions.QPG_NTRGen[i]
                var n = (
                    P.pions.QPG_PROGen[i]
                    + P.pions.QPG_NTRGen[i]
                    + P.pions.qpi0[i]
                )
                n += P.pions.qpip[i] + P.pions.qpim[i]
                for s in range(N_KAON):
                    n += P.kaons.qK[s][i]
                n += P.eta.qE[i]
                for s in range(N_CHARM):
                    n += P.charm.qC[s][i]
                e += n * E
            var y2 = 2.0 * dat.egrid_had[j] * dat.egrid_had_photons[k] / MASS_P
            print(
                nucleon,
                k,
                y2,
                q * dl / lost,
                nb * dl / lost,
                e * dl / (lost * dat.egrid_had[j]),
                lost,
            )
