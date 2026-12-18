"""The program prints am3_mojo's charm production in pp collisions
(tests/unit/test_added_processes.py).

Arguments: kernel [pp] | sigma E... | inel E... | shape d E, with the proton
energy E in GeV. With `pp`, the kernel has the charm fractions measured in pp
collisions.
"""

from std.sys import argv

from am3_mojo.model.arrays import AM3Arrays
from am3_mojo.physics.decay.short_lived import at_once_tables
from am3_mojo.physics.proton_proton.charm import (
    pp_charm_shape,
    pp_charm_sigma_cc,
)
from am3_mojo.physics.proton_proton.proton_proton import ProtonProton
from am3_mojo.utils.constants import C_LIGHT, MASS_PI


def kernel(pp_fractions: Bool):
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
        False,
        True,
        pp_fractions,
        False,
        at_once_tables(dat, ProtonProton.at_once_species(False, False)),
    )
    var nh = dat.nbins_had
    for j in range(nh):
        var Ej = dat.egrid_had[j]
        var line = String(Ej, " ", pp.charm.sig_kappa_C[j])
        for h in range(4):
            var n = 0.0
            var e = 0.0
            for i in range(nh):
                var k = pp.charm.KER_PP2C[h].get(i, j) / C_LIGHT
                n += dat.dlnE * k
                e += dat.dlnE * k * dat.egrid_had[i] / Ej
            var l = pp.charm.cd_l[h][j]
            if l >= 0:
                var w = pp.charm.cd_w[h][j]
                n = pp.charm.cd_n[h][j] / C_LIGHT
                e = (
                    n
                    * ((1.0 - w) * dat.egrid_had[l] + w * dat.egrid_had[l + 1])
                    / Ej
                )
            line += String(" ", n, " ", e / n if n > 0.0 else 0.0)
        print(line)


def main() raises:
    var args = argv()
    var mode = String(args[1]) if len(args) > 1 else String("kernel")
    if mode == "kernel":
        kernel(len(args) > 2)
    elif mode == "sigma":
        for k in range(2, len(args)):
            print(pp_charm_sigma_cc(Float64(String(args[k]))))
    elif mode == "inel":
        var dat = AM3Arrays()
        var pp = ProtonProton(dat, False)
        for k in range(2, len(args)):
            print(pp.sigma_inel_Kafexhiu(Float64(String(args[k])), MASS_PI))
    elif mode == "shape":
        var g = pp_charm_shape(
            Float64(String(args[3])), Float64(String(args[2]))
        )
        for v in g:
            print(v)
    else:
        raise Error("unknown mode " + mode)
