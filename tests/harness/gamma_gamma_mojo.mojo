"""The program prints am3_mojo's gamma gamma -> mu+ mu- (channel mu),
gamma gamma -> pi+ pi- (channel pi), gamma gamma -> pi0 pi0 (channel pi0) or
gamma gamma -> hadrons (channel hadrons) on the default grids
(tests/unit/test_added_processes.py). For pi0, the source is that of the
channel: half of the source of the pi0. For hadrons, it is the source of each
of the three pions.

Arguments: mu|pi|pi0, then kernel | tables | shift | source file. The file holds
the photon densities, one value per photon bin, in code units.
hadrons takes source file, or one of these:
sigma W...    the cross section [sigma_T] at the cm energies W [GeV]
pions W...    for each W, a line with the pions of one charge at the shares
              z = e^(-0.1 k) of the energy of a photon, k = 0, 1, ...
"""

from std.sys import argv

from am3_mojo.model.arrays import AM3Arrays
from am3_mojo.model.particles import P_photons
from am3_mojo.physics.gamma_gamma.gamma_gamma import GGChannel, GammaGamma
from am3_mojo.physics.gamma_gamma.hadrons import (
    hadron_sigma,
    pion_spectrum,
)
from am3_mojo.physics.gamma_gamma.pairs import GGPairs
from am3_mojo.utils.buffers import Vec
from am3_mojo.utils.parallel import default_num_threads


def print_kernel(C: GGChannel, P: GGPairs, dat: AM3Arrays, mode: String):
    if mode == "kernel":
        print(dat.ind_min_energy_pho, dat.nbins_pho, dat.nbins_had, C.m0)
        for m in range(C.m0, len(C.t)):
            var r = m - C.m0
            print(m, C.t[m], C.hoff[r + 1] - C.hoff[r])
        return
    for m in range(C.m0, len(C.t)):
        var r = m - C.m0
        for k in range(C.hoff[r + 1] - C.hoff[r]):
            print(m, k, C.table(P, r, k))


def print_step(alpha: Vec, q: Vec, dat: AM3Arrays):
    for i in range(dat.nbins_pho):
        print(alpha[i])
    for p in range(dat.nbins_had):
        print(q[p])


def print_hadrons(mode: String) raises:
    var args = argv()
    var v = List[Float64]()
    for i in range(3, len(args)):
        v.append(Float64(String(args[i])))
    if mode == "sigma":
        for W in v:
            print(hadron_sigma(W * W))
    else:
        for W in v:
            var D = pion_spectrum(W, 0.0, 0.1)
            for k in range(len(D)):
                print(D[k], end=" ")
            print()


def main() raises:
    var args = argv()
    var channel = String(args[1])
    if channel not in ["mu", "pi", "pi0", "hadrons"]:
        raise Error("the channel is mu, pi, pi0 or hadrons, not " + channel)
    var muons = channel == "mu"
    var pions = channel == "pi"
    var neutral = channel == "pi0"
    var hadrons = channel == "hadrons"
    var mode = String(args[2])
    if hadrons and mode != "source":
        print_hadrons(mode)
        return
    var dat = AM3Arrays()
    var G = GammaGamma(dat)
    G.nthreads = default_num_threads()
    G.initialize_kernels(dat, muons, pions, neutral, hadrons)
    if mode == "kernel" or mode == "tables":
        if muons:
            print_kernel(G.muons, G.pairs, dat, mode)
        elif pions:
            print_kernel(G.pions, G.pairs, dat, mode)
        else:
            print_kernel(G.neutral_pions, G.pairs, dat, mode)
        return
    if mode == "shift":
        for d in range(len(G.pairs.ad)):
            print(G.pairs.ad[d], G.pairs.wd[d])
        return
    var path = String(args[3])
    var text: String
    with open(path, "r") as f:
        text = f.read()
    var vals = text.split()
    for i in range(dat.nbins_pho):
        dat.n[P_photons][i] = Float64(String(vals[i]))
    G.Calc_GG(dat, muons, pions, neutral, hadrons)
    if muons:
        print_step(G.muons.alpha, G.muons.q, dat)
    elif pions:
        print_step(G.pions.alpha, G.pions.q, dat)
    elif neutral:
        print_step(G.neutral_pions.alpha, G.neutral_pions.q, dat)
    else:
        print_step(G.hadrons.alpha, G.hadrons.q, dat)
