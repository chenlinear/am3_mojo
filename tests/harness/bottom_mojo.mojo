"""The program prints am3_mojo's bottom hadrons
(tests/unit/test_added_processes.py).

Arguments: sigma E... | kernel | tables dlnE K | yields dlnE K, with the
proton energy E in GeV.
"""

from std.sys import argv

from am3_mojo.model.arrays import AM3Arrays
from am3_mojo.model.decay_particles import N_BPROD, N_CPROD
from am3_mojo.model.particles import N_BOTTOM, N_CHARM
from am3_mojo.physics.decay.bottom import bottom_species_tables
from am3_mojo.physics.decay.charm import charm_decay_tables
from am3_mojo.physics.decay.short_lived import at_once_tables
from am3_mojo.physics.proton_proton.bottom import pp_bottom_sigma_bb
from am3_mojo.physics.proton_proton.proton_proton import ProtonProton
from am3_mojo.utils.buffers import Vec
from am3_mojo.utils.constants import C_LIGHT
from am3_mojo.utils.libm import c_exp


def built(dat: AM3Arrays) -> ProtonProton:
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
        False,
        True,
        at_once_tables(dat, ProtonProton.at_once_species(False, False)),
    )
    return pp^


def kernel():
    var dat = AM3Arrays()
    var pp = built(dat)
    var nh = dat.nbins_had
    for j in range(nh):
        var Ej = dat.egrid_had[j]
        var sig = 0.0
        var e = 0.0
        for i in range(nh):
            var k = pp.bottom.KER_PP2B.ptr()[unsafe_offset=j * nh + i]
            sig += dat.dlnE * k / C_LIGHT
            e += dat.dlnE * k / C_LIGHT * dat.egrid_had[i] / Ej
        var l = pp.bottom.bd_l[j]
        if l >= 0:
            var n = pp.bottom.bd_n[j] / C_LIGHT
            var w = pp.bottom.bd_w[j]
            sig += n
            e += (
                n
                * ((1.0 - w) * dat.egrid_had[l] + w * dat.egrid_had[l + 1])
                / Ej
            )
        print(Ej, pp.bottom.sig_kappa_B[j], sig, e / sig if sig > 0.0 else 0.0)


def moments(T: Vec, dlnE: Float64) -> Tuple[Float64, Float64]:
    var n = 0.0
    var e = 0.0
    for k in range(len(T)):
        n += dlnE * T[k]
        e += dlnE * T[k] * c_exp(-Float64(k) * dlnE)
    return n, e


def yields(dlnE: Float64, K: Int):
    var T = bottom_species_tables(dlnE, K)
    var Tc = charm_decay_tables(dlnE, K)
    for h in range(N_BOTTOM):
        for p in range(N_CPROD):
            var n: Float64
            var e: Float64
            n, e = moments(T[h][p], dlnE)
            for s in range(N_CHARM):
                var nc: Float64
                var ec: Float64
                nc, ec = moments(T[h][N_CPROD + s], dlnE)
                var np: Float64
                var ep: Float64
                np, ep = moments(Tc[s * N_CPROD + p], dlnE)
                n += nc * np
                e += ec * ep
            print(h, p, n, e)


def main() raises:
    var args = argv()
    if args[1] == "sigma":
        for k in range(2, len(args)):
            print(pp_bottom_sigma_bb(Float64(String(args[k]))))
    elif args[1] == "kernel":
        kernel()
    elif args[1] == "yields":
        yields(Float64(String(args[2])), Int(String(args[3])))
    else:
        var dlnE = Float64(String(args[2]))
        var K = Int(String(args[3]))
        var T = bottom_species_tables(dlnE, K)
        for h in range(N_BOTTOM):
            for p in range(N_BPROD):
                var n = 0.0
                var e = 0.0
                for k in range(K + 1):
                    n += dlnE * T[h][p][k]
                    e += dlnE * T[h][p][k] * c_exp(-Float64(k) * dlnE)
                print(h, p, n, e)
