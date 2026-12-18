"""The program prints am3_mojo's neutrons of pp collisions
(tests/unit/test_added_processes.py).

Arguments: density x_F... | kernel. For each proton bin, `kernel` prints the
proton energy E in GeV, the neutrons per collision and their share of E.
"""

from std.sys import argv

from am3_mojo.model.arrays import AM3Arrays
from am3_mojo.model.particles import P_protons
from am3_mojo.model.runparams import RunParams
from am3_mojo.physics.decay.short_lived import at_once_tables
from am3_mojo.physics.proton_proton.neutrons import pp_neutron_density
from am3_mojo.physics.proton_proton.proton_proton import ProtonProton
from am3_mojo.utils.buffers import zeros
from am3_mojo.utils.constants import C_LIGHT


def main() raises:
    var args = argv()
    if String(args[1]) == "density":
        for k in range(2, len(args)):
            print(pp_neutron_density(Float64(String(args[k]))))
        return
    var dat = AM3Arrays()
    var pp = ProtonProton(dat, False)
    pp.initialize_kernels(
        dat,
        100.0,
        0,
        0,
        True,
        False,
        False,
        False,
        False,
        False,
        False,
        at_once_tables(dat, ProtonProton.at_once_species(False, False)),
    )
    pp.neutrons.loss = True
    var rp = RunParams()
    rp.pp_target_proton_density = 1.0
    var app = zeros(dat.nbins_had)
    for j in range(dat.nbins_had):
        dat.n[P_protons][j] = 1.0
        pp.neutrons.sources(rp, dat, app)
        dat.n[P_protons][j] = 0.0
        var csig = C_LIGHT * pp.sigma_inel_pipm[j]
        var n = 0.0
        var e = 0.0
        for l in range(dat.nbins_had):
            var q = pp.neutrons.q_neutrons[l]
            if q != 0.0:
                n += q / csig
                e += q / csig * dat.egrid_had[l] / dat.egrid_had[j]
        print(dat.egrid_had[j], n, e)
