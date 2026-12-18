"""The program prints what am3_mojo's triplet pair production computes
(physics/electron_gamma/triplet.mojo), for the unit tests
(tests/support/harness.py, Triplet).

Argument: tables or rows.

The mode `rows` takes one lepton and one photon for each bin of
P = gamma eps, so the sources are the products of one interaction rate. The
lepton has the highest bin that this P allows. So its products stay on the grid,
except on photons above about 0.25 m_e c^2."""

from std.sys import argv

from am3_mojo.model.arrays import AM3Arrays
from am3_mojo.physics.electron_gamma.triplet import TripletPairProduction
from am3_mojo.utils.buffers import zeros
from am3_mojo.utils.libm import c_exp


def main() raises:
    var args = argv()
    var mode = String(args[1])
    var dat = AM3Arrays()
    var T = TripletPairProduction(dat)
    T._parse_tables()
    if mode == "tables":
        var N = len(T.tk)
        print(N)
        for n in range(N):
            print(T.tk[n], T.tsig[n])
    elif mode == "rows":
        T.initialize_kernels(dat)
        var dl = dat.dlnE
        var nl = dat.nbins_lep
        print(T.m0, dl, nl - T.m0)
        for q in range(nl - T.m0):
            var i = min(T.m0 + q + dat.ind_min_energy_pho, nl - 1)
            var j = T.m0 + q + dat.ind_min_energy_pho - i
            var ele = zeros(nl)
            ele[i] = 1.0
            var pho = zeros(dat.nbins_pho)
            pho[j] = 1.0 / dl
            T.Calc_TPP_Lep(dat, pho, ele, zeros(nl))
            T.Calc_TPP_Phot_Sink(dat, ele, zeros(nl))
            print(
                c_exp(Float64(T.m0 + q) * dl),
                T.alpha_g[j] / dl,
                T.eloss[i],
                i + 1,
            )
            for o in range(i + 1):
                print(T.q_pos[i - o])
            for o in range(i + 1):
                print(T.q_ele[i - o])
    else:
        raise Error("unknown mode: " + mode)
