"""The user can inject the hadrons that decay at once: the hyperons, the bottom
hadrons and the eta mesons. This file holds their decays. Their modes are those
of short_lived.mojo and bottom.mojo.

The interactions make a fixed mixture of species, so they need one table for
each product of the mixture (AtOnceDecay of model/at_once_decay.mojo,
BottomDecay). The user injects each species on its own. So each species has its
own tables here."""

from std.math import floor
from am3_mojo.model.arrays import AM3Arrays
from am3_mojo.model.decay_particles import N_BPROD, N_CPROD, X_ETA, X_LAM
from am3_mojo.model.particles import (
    IN_BOTTOM,
    IN_ETA,
    N_HYPERON,
    N_IN_AT_ONCE,
    bottom_mixing,
)
from am3_mojo.physics.decay.bottom import (
    BottomDecay,
    bottom_product_conjugate,
    bottom_species_tables,
)
from am3_mojo.physics.decay.short_lived import short_lived_tables
from am3_mojo.utils.buffers import (
    Vec,
    add_scaled,
    any_nonzero,
    nonzero_range,
    pd,
    resize_zero,
)
from am3_mojo.utils.libm import c_log


def _bins_below(dat: AM3Arrays, p: Int) -> Int:
    """The grid of the product p has this many bins below the hadron grid."""
    var x = BottomDecay._energy(dat, p, 0) / dat.egrid_had[0]
    return Int(floor(-c_log(x) / dat.dlnE + 0.5))


struct InjectedDecays(Copyable, Movable):
    """Hadrons that decay at once make their products at the rate of their
    injection, which only the user changes. So a step computes the products
    (`out`, in the order of BottomDecay) only after such a change."""

    var out: List[Vec]
    var tables: List[List[Vec]]
    var K: Int
    var nthreads: Int

    def __init__(out self):
        self.out = List[Vec](length=N_BPROD, fill=Vec())
        self.tables = List[List[Vec]]()
        self.K = 0
        self.nthreads = 1

    def _build_tables(mut self, dat: AM3Arrays):
        """The species s of model/particles.mojo (IN_*) and its antiparticle
        share the tables s // 2. The tables reach down to the lowest energy
        fraction of a product on its grid, with one point more, as those of
        at_once_tables. They start there, so that the fractions rise with the
        bin of the product."""
        var K = 0
        for p in range(N_BPROD):
            K = max(K, _bins_below(dat, p) + dat.nbins_had)
        if K == self.K:
            return
        self.K = K
        var light: List[Int] = [X_ETA]
        for h in range(N_HYPERON):
            light.append(X_LAM + h)
        var F = short_lived_tables(dat.dlnE, K, light)
        self.tables = List[List[Vec]]()
        for h in range(N_HYPERON):
            self.tables.append(F[X_LAM + h].copy())
        self.tables.extend(bottom_species_tables(dat.dlnE, K, self.nthreads))
        self.tables.append(F[X_ETA].copy())
        for t in range(len(self.tables)):
            for p in range(len(self.tables[t])):
                self.tables[t][p].reverse()

    def _add_products(mut self, dat: AM3Arrays, s: Int, q: Vec):
        """The bin i of a product gets dlnE sum_j T(E_i / E_j) q[j]. An
        antiparticle makes the antiparticle of each product."""
        var lo: Int
        var hi: Int
        lo, hi = nonzero_range(pd(q), len(q))
        for p in range(len(self.tables[s // 2])):
            var of = p if s % 2 == 0 else bottom_product_conjugate(p)
            ref T = self.tables[s // 2][of]
            if not any_nonzero(T):
                continue
            var below = _bins_below(dat, p)
            for j in range(lo, hi):
                add_scaled(
                    pd(self.out[p]),
                    pd(T).unsafe_offset(self.K - below - j),
                    min(len(self.out[p]), below + j + 1),
                    dat.dlnE * q[j],
                )

    def calculate(mut self, dat: AM3Arrays, rates: List[Vec]):
        self._build_tables(dat)
        for p in range(N_BPROD):
            resize_zero(self.out[p], BottomDecay._rows(dat, p))
        for s in range(N_IN_AT_ONCE):
            var q = rates[s].copy()
            if s >= IN_BOTTOM and s < IN_ETA:
                var mixed = bottom_mixing((s - IN_BOTTOM) // 2)
                for j in range(len(q)):
                    q[j] += mixed * (rates[s ^ 1][j] - q[j])
            self._add_products(dat, s, q)
