"""The proton-proton and the photohadronic processes share the decay of the eta
and of the hyperons.

The struct is in model/, because a module of physics/ imports no physics module
outside its own folder. The manager hands it the tables of the decay code."""

from am3_mojo.model.arrays import AM3Arrays
from am3_mojo.model.decay_particles import N_AT_ONCE_PROD, at_once_product
from am3_mojo.utils.buffers import FPtr, Vec, zeros
from am3_mojo.utils.diagonals import DiagonalKernel


struct AtOnceDecay(Copyable, Movable):
    """The struct gives the pi+, pi-, pi0 and photons (at_once_product) from a
    source of hadrons that decay at once."""

    var products: List[DiagonalKernel[1]]

    def __init__(out self):
        self.products = List[DiagonalKernel[1]]()

    def __init__(
        out self,
        dat: AM3Arrays,
        tables: List[List[Vec]],
        species: List[Int],
        shares: List[Float64],
    ):
        """The source holds the given shares of the species. The caller must
        give the `tables` of at_once_tables (physics/decay/short_lived.mojo)."""
        self = Self()
        var nh = dat.nbins_had
        var ind = dat.ind_min_energy_pho_hadgrid
        for q in range(N_AT_ONCE_PROD):
            var rows = dat.nbins_pho_hadgrid if q == 3 else nh
            var t = zeros(rows + nh - 1)
            for s in range(len(species)):
                ref T = tables[species[s]][at_once_product(q)]
                debug_assert(len(T) == nh + ind + 1, "tables of another grid")
                # The photon grid (q == 3) starts ind bins below the hadron
                # grid, so the photon bins shift by ind.
                var top = nh - 1 + (ind if q == 3 else 0)
                for m in range(min(len(t), top + 1)):
                    t[m] += shares[s] * T[top - m]
            self.products.append(
                DiagonalKernel[1](rows, nh, t^, dat.dlnE, of_sum=False)
            )

    def apply(
        self,
        hadrons: FPtr,
        alpha: Float64,
        pip: FPtr,
        pim: FPtr,
        pi0: FPtr,
        photons: FPtr,
    ):
        self.products[0].apply(hadrons, alpha, pip)
        self.products[1].apply(hadrons, alpha, pim)
        self.products[2].apply(hadrons, alpha, pi0)
        self.products[3].apply(hadrons, alpha, photons)
