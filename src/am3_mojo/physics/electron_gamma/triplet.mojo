"""Triplet pair production is e+- + gamma -> e+- + e+ + e-.

The total cross section sigma(k) and the energy distributions of the products
come from tables (tools/triplet, physics/electron_gamma/triplet_tables.mojo).
The tables use the exact lowest-order QED matrix element, which includes all
eight Feynman diagrams. k is the photon energy in the rest frame of the target
lepton [m_e c^2].

The code uses the limit of gamma >> 1 and a soft photon (eps << gamma, here
eps <= m_e c^2). In this limit, the lab energy of a product is the fraction
x = (p.k)/(p1.k) of the energy of the lepton. This fraction does not depend on
the photon direction. So in an isotropic photon field, the rate and the
products depend only on P = gamma eps. The electron of higher energy counts as
the target after the interaction. It keeps the fraction 1 - xi, where
xi = x+ + x_low is the energy that the pair takes.

The code shares the pairs between grid points to keep the number and energy of
each product. The returning lepton loses the energy that the pair takes as a
continuous loss (a cooling term of the lepton solvers).

The loss is continuous for these reasons. Where the triplet loss exceeds the
inverse-Compton loss (gamma eps >~ 3e8), the lepton loses <~6e-7 of its energy
per interaction. At gamma eps = 1e6, where the process takes half as much as
inverse Compton, this fraction is 7e-5. Where the lepton loses much
(<xi> = 0.018 at gamma eps = 1e3, 0.085 at 1e2), the inverse-Compton loss
dominates. AM3 treats that loss as continuous too. If a source re-adds the
lepton at the energy that it keeps, the lepton moves down by at most one
interaction per step. This is because sources come from the densities at the
start of the step. But the process often cools the leptons through more than
one bin per step, even at short steps. An example is leptohadronic_all at the
end of its run (step 300). There, the triplet energy-loss time of the pairs
from 1e14 to 1e16 eV is 3-7 s, but the step is 30 s (3e-3 R/c). AM3's solver
integrates a continuous loss within the step, also where the loss is fast.

Limits, with their measured sizes
(tests/literature_checks/triplet/README.md derives the equations):
  * The code is for soft photons only (eps <= m_e c^2, gamma >> 1), because
    the lab energies x gamma neglect the energy and the direction of the
    photon. Against the exact lab energies, the positron spectrum on the grid
    changes by 0.1-0.9 % up to eps = 0.1, by 2.5-2.8 % at eps = 0.3 and by
    19-23 % at eps = 1. The change is half the summed absolute change of the
    bins, for gamma = 1e4 and 1e6 in isotropic photons. On photons above
    about 0.25 m_e c^2, some products fall below the lepton grid into bin 0.
    AM3's solver empties bins 0 and 1 every step. Of the positrons made on
    photons of 0.3, 0.5 and 1 m_e c^2, 1 %, 9-10 % and 30-34 % land in these
    two bins. In the scenario leptohadronic_all at the end of its run, 13 % of
    the triplet positrons land there. The code still absorbs their photons,
    and the lepton still loses their energy.
  * The code neglects the spread of the energy that the returning lepton loses
    per interaction. Interactions in which the lepton loses more than a grid
    bin (xi > 0.095) carry 41 %, 24 % and 20 % of the loss at k = 1e3, 1e5
    and 1e6.
  * The pairs of a step come from the leptons at its start (as AM3's other
    sources do). So each generation of a cascade takes one step.
  * The photon sink of a step comes from the leptons after the solver's step
    (as the inverse-Compton photon loss does). The pairs of the step come from
    the leptons at its start. Where the leptons cool in a time t_cool, a step
    thus absorbs fewer or more photons than it makes pairs. The difference is
    about 0.8 dt / t_cool for electrons of 1 TeV on photons of 1 meV to 10 eV
    (t_cool = 609 s: 1.3 % at dt = 10 s, 11 % at 100 s). For a difference of
    1 %, keep the time step below about t_cool / 100.
  * Above the last table node (k = 1e10), the code extrapolates the
    distributions. A fit of the same laws to fewer nodes gives the mean
    energies of the nodes left out within 0.1-2 % one decade beyond the fit,
    and within 2.5-6.4 % three decades beyond.
  * The tabulated sigma(k) has Monte Carlo errors. Along the spline between
    the nodes, sigma(k) is within 1.8e-4 of the exact cross section (Lee et
    al. 2021, eq. 4.4, with the factor 2 of J_11 that the page derives). It
    is within 8e-4 of Haug's (1975) Table 1.
  * The code is of lowest order (Born). It neglects radiative corrections (of
    relative order alpha) and the energy of the photon in the energy balance
    (eps <= m_e c^2 against gamma m_e c^2).
"""

from std.math import floor, frexp, sqrt
from am3_mojo.model.arrays import AM3Arrays
from am3_mojo.physics.electron_gamma.triplet_tables import (
    TPP_DIST,
    TPP_DLY,
    TPP_K,
    TPP_LY0,
    TPP_SIG,
)
from am3_mojo.utils.buffers import (
    F32Ptr,
    FPtr,
    Vec,
    VecF,
    VecI,
    clear,
    pd,
    pf,
    resize_zero,
    zeros,
    zerosf,
    zerosi,
)
from am3_mojo.utils.constants import ALPHA_RE2, PI
from am3_mojo.utils.count import OPS_BLOCK, OPS_KERNEL, OPS_PAIR, count_ops
from am3_mojo.utils.float32 import largest, power_of_2, to_f32
from am3_mojo.utils.lane_sums import (
    AHEAD,
    BLOCKS,
    Eight,
    LaneInputs,
    LaneSums,
    Lanes,
    PlainSums,
    SETS,
    TableSums,
    largest_cancelled,
    padded,
    table_rows,
)
from am3_mojo.utils.libm import c_exp, c_log
from am3_mojo.utils.parallel import parallel_phases, parallel_tasks
from am3_mojo.utils.specfun import gauss_legendre
from am3_mojo.utils.split_sums import SPLIT

comptime K_ASYM: Float64 = 1000.0
comptime K_FIT: Float64 = 1e6
comptime Y_SW: Float64 = 100.0
comptime X_LO: Float64 = 1e-5
# The products that the interpolation between two nodes leaves beyond the
# kinematic limit go to those with ln x > -LN_TOP.
comptime LN_TOP: Float64 = 0.7
comptime TPP_NGL = 4
comptime N_ROLES = 3
comptime ROLE_POS = 0
comptime ROLE_LOW = 1
comptime ROLE_HIGH = 2
comptime N_KR = 2
comptime K_NODES: Float64 = 20.0
comptime FAR_MIN = 8
# NEAR offsets of each role have exact products. The terms of two nodes overlap
# over up to 11 cells, and the first of them cuts off their tables.
comptime NEAR = 12
comptime NEAR_R = N_KR * NEAR // 4
comptime FAR_R = 2
comptime NEAR_TASKS = 5
comptime OUT_TASKS = 5
# Float32 covers the numbers from 2^-126 to 2^128. So the largest product of a
# lepton and a photon becomes about 2^PRODUCT_TOP, and the largest lepton and
# photon at most 2^INPUT_TOP (_Factors). Where a sum has one input alone, its
# largest entry becomes 2^SINGLE_TOP.
comptime PRODUCT_TOP = 90
comptime INPUT_TOP = 100
comptime INPUT_MOST: Float64 = 2.0**110
comptime SINGLE_TOP = 50
comptime LEAST: Float64 = 1e-25
# The sums read PAD zeros around the inputs.
comptime PAD = 64
# A sum of differences has an error of up to about 1e-7 of the largest row that
# cancels in it. Where this row is STEEP times as large as the sum, the sum is a
# plain one. The second limit, STEEP_FAINT, is for the faint rows. The
# reference is the number of pairs that has, in the top bin, the squared
# energies of all pairs. A faint row has less than FAINT of this number. These
# rows have less than about 1e-12 of the number and of the energy of the
# largest row. A row holds the pairs of both charges, so the error of one
# charge refers to all pairs of its bin.
comptime STEEP: Float64 = 7.0
comptime STEEP_FAINT: Float64 = 1e3
comptime FAINT: Float64 = 1e-14
# The weights of the rows span at most the factor that the squared energies span
# over WEIGHT_ROWS rows, the rows of the default grid. On a larger grid, a lower
# power of the energies weights the products. Otherwise the first rows of the
# tables fall below the range of Float32, and the inputs of the far cells rise
# above it. A grid is larger from 345 lepton bins on, with its highest energy
# from about 4.5e20 eV. The lower power changes the pairs there by less than
# 1e-6, and the tables keep their range on every grid up to 1e80 eV.
comptime WEIGHT_ROWS = 360
# The loss rows and the far weights of the cells fall as 1/k, by up to e^-170
# on the widest grids, far below the range of Float32. A cell takes Float32
# sums while its largest row is at least ROW_LEAST, and sums in Float64 above.
# Grids whose highest energy is about 1e27 eV or more have such cells.
# The smallest far weights that count, the slopes of the middle products, are
# 2^-24 of the largest. So Float32 keeps the products of photons down to about
# 1e-30 of the largest.
comptime ROW_LEAST: Float64 = 2.0**-48


struct _Factors(Movable):
    """The lepton a takes the photons up to a, so its largest product is about
    n[a] times the largest of them. Where n falls and amp rises by many decades,
    the largest values of both have no product that counts. So the factors fit
    the leptons whose products are above LEAST of the largest one, and their
    photons. The others can exceed INPUT_MOST. They are then zero (_narrow)."""

    var lep: Float64
    var amp: Float64
    var amp_w: Float64
    var pairs: Bool

    def __init__(out self, n: FPtr, amp: FPtr, amp_w: FPtr, count: Int):
        var blocks = (count + SPLIT - 1) // SPLIT
        var x = zeros(blocks)
        var y = zeros(blocks)
        var y_w = zeros(blocks)
        var top = 0.0
        var top_w = 0.0
        for b in range(blocks):
            var m = min(SPLIT, count - SPLIT * b)
            var before = max(b - 1, 0)
            x[b] = largest(n.unsafe_offset(SPLIT * b), m)
            y[b] = max(y[before], largest(amp.unsafe_offset(SPLIT * b), m))
            y_w[b] = max(
                y_w[before], largest(amp_w.unsafe_offset(SPLIT * b), m)
            )
            top = max(top, x[b] * y[b])
            top_w = max(top_w, x[b] * y_w[b])
        self.pairs = top > 0.0
        self.lep = 1.0
        self.amp = 1.0
        self.amp_w = 1.0
        if not self.pairs:
            return
        var most = 0.0
        var last = 0
        for b in range(blocks):
            if x[b] * y[b] > LEAST * top or x[b] * y_w[b] > LEAST * top_w:
                most = max(most, x[b])
                last = b
        var spare = Int(frexp(most * y[last] / top)[1])
        var spare_w = Int(frexp(most * y_w[last] / top_w)[1])
        var of_lep = min((PRODUCT_TOP + spare_w) // 2, INPUT_TOP)
        self.lep = power_of_2(most, of_lep)
        self.amp = power_of_2(
            y[last], min(PRODUCT_TOP + spare - of_lep, INPUT_TOP)
        )
        self.amp_w = power_of_2(
            y_w[last], min(PRODUCT_TOP + spare_w - of_lep, INPUT_TOP)
        )


@inline(.always)
def _narrow(x: Eight) -> Lanes:
    return x.gt(INPUT_MOST).select(Eight(0.0), x).cast[DType.float32]()


@inline(.always)
def _far_sum(y: VecF, wide: Vec, i: Int) -> Float64:
    if len(wide) > 0:
        return Float64(y[i]) + wide[i]
    return Float64(y[i])


def _parse(s: StringSpan) raises -> Vec:
    var out = Vec()
    for tok in s.split(" "):
        if tok.byte_length() > 0:
            out.append(atof(tok))
    return out^


@inline(.always)
def tpp_nbins(k: Float64) -> Int:
    return Int(floor((c_log(k) + 0.1 - TPP_LY0) / TPP_DLY)) + 1


def sigma_threshold(k: Float64) -> Float64:
    """The form is that of Lee et al. (2021, arXiv:2010.15430) near
    threshold."""
    var s = 1.0 + 2.0 * k
    var r = (s - 9.0) / (s - 1.0)
    return (
        PI
        / (3.0 * sqrt(3.0))
        * (r * r * (4.0 / 27.0 + r * (602.0 / 243.0 + r * 4217.0 / 4374.0)))
    )


def sigma_asym(k: Float64) -> Float64:
    """The form is the high-energy expansion of Lee et al.
    (arXiv:2010.15430), with the 1/k terms and rounded coefficients."""
    var L = c_log(2.0 * k)
    return (
        28.0 / 9.0 * L
        - 218.0 / 27.0
        - (4.0 / 3.0 * L * L * L - 4.08 * L * L + 12.85 * L - 30.89) / k
    )


def sigma_threshold_slope(k: Float64) -> Float64:
    var r = 1.0 - 4.0 / k
    var p = 4.0 / 27.0 + r * (602.0 / 243.0 + r * 4217.0 / 4374.0)
    var dp = 602.0 / 243.0 + 2.0 * r * 4217.0 / 4374.0
    return (k - 4.0) * 4.0 / (k * k) * (2.0 / r + dp / p)


def sigma_asym_slope(k: Float64) -> Float64:
    var L = c_log(2.0 * k)
    var poly = 4.0 / 3.0 * L * L * L - 4.08 * L * L + 12.85 * L - 30.89
    var dpoly = 4.0 * L * L - 8.16 * L + 12.85
    return (
        (k - 4.0) * (28.0 / 9.0 / k - (dpoly - poly) / (k * k)) / sigma_asym(k)
    )


struct _Middle(Movable):
    """The struct holds the products of the cells q > first (_SetUp.far_terms)
    that the tables of the far terms leave out."""

    var first: Int
    var d0: Int
    var c: List[Vec]
    var w: Vec
    var g: Vec

    def __init__(out self):
        self.first = 0
        self.d0 = 0
        self.c = List[Vec]()
        self.w = Vec()
        self.g = Vec()

    def at(self, r: Int, q: Int, k: Int) -> Float64:
        return self.c[r][k] * (
            self.w[r] + self.g[r] * Float64(q - self.first - 1)
        )


struct _Term(Movable):
    var first: Int
    var by_offset: Bool
    var w: Vec
    var h: List[Vec]

    def __init__(out self, first: Int, var w: Vec, by_offset: Bool = False):
        self.first = first
        self.by_offset = by_offset
        self.w = w^
        self.h = List[Vec]()


struct _SetUp(Movable):
    """The cell q holds ln k from ln_k0 + q dl to ln_k0 + (q + 1) dl, and t
    from 0 to 1 is the position in it. Products of one y have the offset
    o = q + t + beta from the lepton, with beta = (ln_k0 - ln y) / dl. So their
    place delta = q - o is the same for all cells. At large k, the
    distributions over y change slowly with k. Neighboring cells can therefore
    share a table over delta."""

    var T: Pointer[TripletPairProduction, MutUntrackedOrigin]
    var dl: Float64
    var e1: Float64
    var m0: Int
    var nq: Int
    var ln_k0: Float64
    var nodes: Vec
    var gx: Vec
    var gw: Vec
    var whole: VecI
    var rest: Vec
    var part: Vec
    var cuts: Vec
    # The tables of a cell hold delta from dlo on, so that m0 + dlo is a
    # multiple of SPLIT.
    var dlo: Int
    var width: Int
    var low: Int
    var last: Int
    var end: Int
    var exact: VecI
    var X: Vec
    var t: List[Vec]
    var w: List[Vec]
    var cell: List[Vec]
    var node: List[Vec]

    def __init__(
        out self, T: Pointer[TripletPairProduction, MutUntrackedOrigin]
    ):
        self.T = T
        self.dl = T[].dl
        self.e1 = c_exp(-self.dl)
        self.m0 = T[].m0
        self.nq = T[].nq
        self.ln_k0 = c_log(2.0) + Float64(self.m0 - 1) * self.dl
        self.nodes = Vec()
        for k in T[].tk:
            self.nodes.append((c_log(k) - self.ln_k0) / self.dl)
        self.gx = Vec()
        self.gw = Vec()
        gauss_legendre(TPP_NGL, self.gx, self.gw)
        var last_node = self.nodes[len(self.nodes) - 1]
        var top = max(Float64(self.nq), last_node + 1.0)
        var nb = tpp_nbins(c_exp(self.ln_k0 + top * self.dl))
        self.whole = zerosi(nb)
        self.rest = zeros(nb)
        self.part = zeros(nb)
        self.cuts = Vec()
        self.exact = zerosi(self.nq)
        self.X = zeros(self.nq)
        self.t = List[Vec](length=self.nq, fill=Vec())
        self.w = List[Vec](length=self.nq, fill=Vec())
        self.cell = List[Vec](length=self.nq, fill=Vec())
        self.node = List[Vec](length=len(self.nodes), fill=Vec())
        for b in range(nb):
            var ln_y = TPP_LY0 + (Float64(b) + 0.5) * TPP_DLY
            var beta = (self.ln_k0 - ln_y) / self.dl
            self.whole[b] = Int(floor(beta))
            self.rest[b] = beta - floor(beta)
            self.part[b] = c_exp(-self.rest[b] * self.dl)
            var cut = 1.0 - self.rest[b]
            var known = False
            for c in self.cuts:
                known = known or abs(c - cut) < 1e-9
            if not known:
                self.cuts.append(cut)
        self.dlo = -self.whole[0] - 2
        self.dlo -= (self.m0 + self.dlo) % SPLIT
        self.width = Int(top) - self.dlo + Int(0.2 / self.dl) + 3
        var n = 0
        while T[].tk[n] < K_NODES:
            n += 1
        self.low = min(Int(floor(self.nodes[n])) + 1, self.nq)
        self.last = Int(floor(last_node))
        self.end = min(self.last, self.nq)
        # Above the last node, only the cells that far_terms takes need a
        # table.
        var far = self.last + 1
        for q in range(self.nq):
            self.exact[q] = Int(
                q <= far + 1 or q == self.nq - 1 or self.nq - far < FAR_MIN
            )

    def panels(self, lo: Float64, var cuts: Vec, mut t: Vec, mut w: Vec):
        """The integrand has kinks at the cuts."""
        cuts.append(lo)
        cuts.append(1.0)
        sort(cuts)
        t = Vec()
        w = Vec()
        for p in range(1, len(cuts)):
            var r = 0.5 * (cuts[p] - cuts[p - 1])
            if cuts[p - 1] < lo or cuts[p] > 1.0:
                continue
            for g in range(TPP_NGL):
                t.append(cuts[p - 1] + r * (1.0 + self.gx[g]))
                w.append(r * self.gw[g])

    def deposit(self, t: Float64, f: Vec, w: Float64, mut h: Vec):
        """The function shares the products f between the grid points next to
        them, so that their number and energy stay."""
        var nb = len(f) // N_ROLES
        var at_t = c_exp(-t * self.dl)
        for b in range(nb):
            var past = self.rest[b] + t >= 1.0
            var x = self.part[b] * at_t / (self.e1 if past else 1.0)
            var down = (1.0 - x) / (1.0 - self.e1)
            var d = -self.whole[b] - Int(past) - self.dlo
            for r in range(N_KR):
                var n = w * TPP_DLY * f[r * nb + b]
                if n > 0.0:
                    h[r * self.width + d] += n * (1.0 - down)
                    h[r * self.width + d - 1] += n * down

    def fill_cell(mut self, q: Int):
        ref T = self.T[]
        var cuts = self.cuts.copy()
        for n in self.nodes:
            cuts.append(n - Float64(q))
        # The threshold is k = 4.
        var lo = max((c_log(4.0) - self.ln_k0) / self.dl - Float64(q), 0.0)
        var t = Vec()
        var w = Vec()
        self.panels(lo, cuts^, t, w)
        var h = zeros(N_KR * self.width if self.exact[q] > 0 else 0)
        var f = Vec()
        var all = 0.0
        for i in range(len(t)):
            var k = c_exp(self.ln_k0 + (Float64(q) + t[i]) * self.dl)
            w[i] *= (
                self.dl
                * c_exp(2.0 * (self.ln_k0 + t[i] * self.dl))
                * T.sigma(k)
            )
            all += w[i]
            if self.exact[q] > 0:
                T.distributions(k, f)
                self.deposit(t[i], f, w[i], h)
        self.X[q] = all
        self.t[q] = t^
        self.w[q] = w^
        self.cell[q] = h^

    def fill_node(mut self, n: Int):
        """The cells next to a node share its products. The products are the
        mean over a cell in which the rate rises as near the node."""
        ref T = self.T[]
        var t = Vec()
        var w = Vec()
        self.panels(0.0, self.cuts.copy(), t, w)
        var k = T.tk[n]
        var up = c_log(T.sigma(k * 1.0001) / T.sigma(k * 0.9999)) / 2e-4
        var h = zeros(N_KR * self.width)
        var f = T.node_table(n)
        for i in range(len(t)):
            self.deposit(t[i], f, w[i] * c_exp((2.0 + up) * self.dl * t[i]), h)
        for r in range(N_KR):
            var s = 0.0
            for d in range(self.width):
                s += h[r * self.width + d]
            for d in range(self.width):
                h[r * self.width + d] /= s
        self.node[n] = h^

    def table(self, q: Int, n: Int) -> List[Vec]:
        var out = List[Vec]()
        for r in range(N_KR):
            var h = zeros(n)
            for d in range(n):
                h[d] = self.cell[q][r * self.width + d] / self.X[q]
            out.append(h^)
        return out^

    def single_terms(self) -> List[_Term]:
        """Two kinds of cells share no table. Below K_NODES, the distributions
        change fast with k. At the last node, the extrapolation of
        TripletPairProduction.distributions begins."""
        var out = List[_Term]()
        for q in range(self.nq):
            var far = q > self.last and self.nq - self.last - 1 < FAR_MIN
            if q < self.low or q == self.last or far:
                var term = _Term(q, [self.X[q]])
                term.h = self.table(q, q - self.dlo + 1)
                out.append(term^)
        return out^

    def shared_terms(self, lowest: VecI, mut terms: List[_Term]):
        var first = len(terms)
        var n = 0
        var n0 = -1
        for q in range(self.low, self.end):
            for i in range(len(self.t[q])):
                var x = Float64(q) + self.t[q][i]
                while self.nodes[n + 1] <= x:
                    n += 1
                if n0 < 0:
                    n0 = n
                var up = (x - self.nodes[n]) / (
                    self.nodes[n + 1] - self.nodes[n]
                )
                for j in range(2):
                    var t = first + n - n0 + j
                    if t == len(terms):
                        terms.append(_Term(q, Vec()))
                    if len(terms[t].w) == q - terms[t].first:
                        terms[t].w.append(0.0)
                    terms[t].w[q - terms[t].first] += self.w[q][i] * (
                        up if j == 1 else 1.0 - up
                    )
        for t in range(first, len(terms)):
            # Nothing lies above the highest energy of the first cell.
            var c = terms[t].first - self.dlo + 1
            for r in range(N_KR):
                var h = zeros(c)
                for d in range(c - lowest[r]):
                    h[d] = self.node[n0 + t - first][r * self.width + d]
                terms[t].h.append(h^)

    def far_terms(self, mut terms: List[_Term], mut middle: _Middle):
        """In the cells above the last node, the distributions follow two laws
        (TripletPairProduction._fit_asymptotics). At fixed y, they are
        linear in 1 / ln k. At fixed x, the products per interaction are linear
        in ln k, over k. So two cells give each law. The first one goes by
        delta, and takes the tables up to d0. The second one goes by the offset,
        below n_o. Between the two, the first law holds, but its range grows
        with the cell."""
        var qa = self.last + 1
        var qb = self.nq - 1
        if self.nq - qa < FAR_MIN:
            return
        var n_o = Int(floor(-c_log(X_LO) / self.dl)) + 2
        var d0 = qa - n_o
        var n = d0 - self.dlo + 1
        var nc = self.nq - qa
        middle.first = qa
        middle.d0 = d0
        var last = self.table(qb, qb - self.dlo + 1)
        var next = self.table(qa + 1, n + 1)
        for r in range(N_KR):
            var c = zeros(nc - 1)
            for k in range(nc - 1):
                c[k] = last[r][n + k] * self.X[qb]
            var w = next[r][n] * self.X[qa + 1] / c[0]
            middle.c.append(c^)
            middle.w.append(w)
            middle.g.append((1.0 - w) / Float64(qb - qa - 1))
        var w = List[Vec](length=4, fill=zeros(nc))
        var ka = self.ln_k0 + (Float64(qa) + 0.5) * self.dl
        var kb = self.ln_k0 + (Float64(qb) + 0.5) * self.dl
        for e in range(nc):
            var lk = ka + Float64(e) * self.dl
            var up = (1.0 / ka - 1.0 / lk) / (1.0 / ka - 1.0 / kb)
            w[0][e] = self.X[qa + e] * (1.0 - up)
            w[1][e] = self.X[qa + e] * up
            var x = self.X[qa + e] * c_exp(-Float64(e) * self.dl)
            w[2][e] = x * (lk - kb) / (ka - kb)
            w[3][e] = x * (lk - ka) / (kb - ka)
        for j in range(4):
            var q = qb if j % 2 == 1 else qa
            var term = _Term(qa, w[j].copy(), by_offset=j >= 2)
            if j < 2:
                term.h = self.table(q, n)
            else:
                var all = self.table(q, q - self.dlo + 1)
                var f = c_exp(Float64(q - qa) * self.dl)
                for r in range(N_KR):
                    var h = zeros(n_o)
                    for o in range(n_o):
                        h[o] = all[r][q - self.dlo - o] * f
                    term.h.append(h^)
            terms.append(term^)
        # The mean number of the two products is the rate.
        var first = len(terms) - 4
        for e in range(nc):
            var made = 0.0
            for r in range(N_KR):
                for j in range(4):
                    for h in terms[first + j].h[r]:
                        made += w[j][e] * h
                for k in range(e):
                    made += middle.at(r, qa + e, k)
            var f = self.X[qa + e] * Float64(N_KR) / made
            terms[first].w[e] *= f
            terms[first + 1].w[e] *= f

    def sum_of(self, terms: List[_Term], middle: _Middle) -> Vec:
        var a = zeros(self.nq * N_KR * self.width)
        for t in range(len(terms)):
            ref term = terms[t]
            for e in range(len(term.w)):
                var q = term.first + e
                for r in range(N_KR):
                    var to = (q * N_KR + r) * self.width
                    var top = q - self.dlo
                    for d in range(min(len(term.h[r]), top + 1)):
                        a[to + (top - d if term.by_offset else d)] += (
                            term.w[e] * term.h[r][d]
                        )
        if len(middle.c) > 0:
            for q in range(middle.first + 1, self.nq):
                for r in range(N_KR):
                    var to = (q * N_KR + r) * self.width
                    for k in range(q - middle.first):
                        a[to + middle.d0 + 1 - self.dlo + k] += middle.at(
                            r, q, k
                        )
        return a^

    def lowest_offsets(self) -> VecI:
        var out = zerosi(N_KR)
        for r in range(N_KR):
            for o in range(self.nq):
                var found = self.end <= self.low
                for q in range(self.low, self.end):
                    found = found or (
                        self.cell[q][r * self.width + q - self.dlo - o] > 0.0
                    )
                if found:
                    out[r] = o
                    break
        return out^

    def near_tables(self, lowest: VecI, lc: Int, mut a: Vec) -> List[Vec]:
        """At the first NEAR offsets of each role, the products are steep, and
        the products of a cell are exact. One factor for each cell and role
        keeps the number of the products."""
        var out = List[Vec]()
        var n = padded(self.end + self.m0 - lc)
        for r in range(N_KR):
            for _ in range(NEAR):
                out.append(zeros(n))
            for q in range(self.low, self.end):
                var at = r * self.width + q - self.dlo - lowest[r]
                var to = q * N_KR * self.width
                var exact = 0.0
                var far = self.X[q]
                for d in range(self.width):
                    far -= a[to + r * self.width + d]
                for o in range(NEAR):
                    exact += self.cell[q][at - o]
                    far += a[to + at - o]
                for o in range(NEAR):
                    var new = self.cell[q][at - o] * far / exact
                    out[r * NEAR + o][q + self.m0 - lowest[r] - o - lc] = (
                        new - a[to + at - o]
                    )
                    a[to + at - o] = new
        return out^


def _set_up_work(job: Pointer[_SetUp, MutUntrackedOrigin], k: Int):
    """The cells with the most products come first."""
    var nq = job[].nq
    if k < nq:
        job[].fill_cell(nq - 1 - k)
    else:
        job[].fill_node(k - nq)


def _sign(s: Int, r: Int) -> Float64:
    """The set 0 of the sums takes the electrons plus the positrons, and the
    set 1 the electrons minus the positrons. A positron makes the products of
    an electron with the charges exchanged. So the sum of the two sets is
    twice the source of the electrons, and their difference twice that of the
    positrons."""
    return -1.0 if s == 1 and r == ROLE_POS else 1.0


def _rising_share(k: Int, n: Int) -> Int:
    """The work in a block rises in proportion to its number."""
    return Int(Float64(n) * sqrt(Float64(k) / Float64(NEAR_TASKS)) + 0.5)


def tpp_lep_work(
    step: Pointer[TripletPairProduction, MutUntrackedOrigin], k: Int
):
    """The phases are those of start_lep. The longest tasks come first."""
    ref T = step[]
    if k < BLOCKS:
        T._fill_block(BLOCKS - 1 - k)
    elif k < BLOCKS + NEAR_TASKS:
        T._fill_near(k - BLOCKS)
    elif k == BLOCKS + NEAR_TASKS:
        T._fill_loss()
    else:
        T._fill_products(BLOCKS + NEAR_TASKS + OUT_TASKS - k)


struct TripletPairProduction(Movable):
    """A step does not sum the products of each pair of a lepton bin and a
    photon bin. Three properties of the cells of k (_SetUp) save most of this
    work:
      * One running sum over the photons gives the weight of a cell
        (start_lep). The photons that a lepton of the bin i needs for the cell
        c depend on i - c alone.
      * A product of given y lands in a bin that depends on y and on these
        photons, but not on the lepton. Above k = K_NODES, the distributions
        over y change slowly with k. So the cells take their products from
        tables for the nodes next to them (_SetUp.shared_terms). The leptons
        of all cells that share a table add up first. Each table then needs
        one sum over one index. Close to the energy of the lepton, the
        products fall steeply. There, at the first NEAR offsets of each
        product, every cell keeps its own products (_SetUp.near_tables).
      * Above the last node, each of the two laws is a sum of two products, of
        a function of y or x and a function of k. So the tables of two cells
        give all others (_SetUp.far_terms).

    On the default grid, 70 tables serve the 333 cells. Against a table for
    each cell, they change the pair sources by up to 7e-4 in leptohadronic_all
    and blazar_simple, and the energy loss by up to 7e-5. The split sums in
    Float32 change the sources by less than 1e-6."""

    var nthreads: Int
    var parsed: Bool
    var tk: Vec
    var tsig: Vec
    var nsp: Int
    var tsu: Vec
    var tsv: Vec
    var tsm: Vec
    var toff: VecI
    var tdist: Vec
    var nby: Int
    var nlx: Int
    var eg0: Vec
    var eg1: Vec
    var eA: Vec
    var eB: Vec
    var ea0: Vec
    var eb0: Vec
    var built: Bool
    var dl: Float64
    var m0: Int
    var nq: Int
    var rate: PlainSums
    var loss: PlainSums
    var loss_n: Int
    var loss_wide: Vec
    # The sums hold the products times the square of their energies (a lower
    # power on a grid of more than WEIGHT_ROWS rows), because these vary less
    # from row to row than the numbers. So the tables and the photons of the
    # cells have the factor rise[n] = exp(n p), with p = 2 dl up to WEIGHT_ROWS
    # rows. sq[n] is exp(2 n dl) on all grids.
    var first_cell: VecI
    var w: List[VecF]
    var l0: Int
    var sums: LaneSums
    var rise: Vec
    var fall: Vec
    var sq: Vec
    var amp_w: VecF
    var f_w: Float64
    var near_rows: Int
    var near_l: Int
    var lowest: VecI
    var near: TableSums[NEAR_R]
    var far_n: Int
    var far_first: Int
    var far_l: Int
    var far_h: VecF
    var far_f: Int
    var far_wide: Vec
    var two: Bool
    var top: Int
    var amp: VecF
    var amp_loss: VecF
    var amp_d: Vec
    var amp_far: Vec
    var lep: List[VecF]
    var one: List[VecF]
    var middle: List[Vec]
    var near_q: List[Vec]
    var f_loss: Float64
    var f_lep: Float64
    var f_out: Float64
    var q_ele: Vec
    var q_pos: Vec
    var eloss: Vec
    var alpha_g: Vec

    def __init__(out self, dat: AM3Arrays):
        self.nthreads = 1
        self.parsed = False
        self.tk = Vec()
        self.tsig = Vec()
        self.nsp = 0
        self.tsu = Vec()
        self.tsv = Vec()
        self.tsm = Vec()
        self.toff = VecI()
        self.tdist = Vec()
        self.nby = 0
        self.nlx = 0
        self.eg0 = Vec()
        self.eg1 = Vec()
        self.eA = Vec()
        self.eB = Vec()
        self.ea0 = Vec()
        self.eb0 = Vec()
        self.built = False
        self.dl = 0.0
        self.m0 = 0
        self.nq = 0
        self.rate = PlainSums()
        self.loss = PlainSums()
        self.loss_n = 0
        self.loss_wide = Vec()
        self.first_cell = VecI()
        self.w = List[VecF]()
        self.l0 = 0
        self.sums = LaneSums()
        self.rise = Vec()
        self.fall = Vec()
        self.sq = Vec()
        self.amp_w = VecF()
        self.f_w = 1.0
        self.near_rows = 0
        self.near_l = 0
        self.lowest = VecI()
        self.near = TableSums[NEAR_R]()
        self.far_n = 0
        self.far_first = 0
        self.far_l = 0
        self.far_h = VecF()
        self.far_f = 0
        self.far_wide = Vec()
        self.two = False
        self.top = -1
        self.amp = VecF()
        self.amp_loss = VecF()
        self.amp_d = Vec()
        self.amp_far = Vec()
        self.lep = List[VecF]()
        self.one = List[VecF]()
        self.middle = List[Vec]()
        self.near_q = List[Vec]()
        for _ in range(SETS):
            self.lep.append(VecF())
            self.one.append(VecF())
            self.middle.append(Vec())
            self.near_q.append(Vec())
        self.f_loss = 0.0
        self.f_lep = 0.0
        self.f_out = 0.0
        self.q_ele = Vec()
        self.q_pos = Vec()
        self.eloss = Vec()
        self.alpha_g = Vec()
        self.clear_internal_arrays(dat)

    def clear_internal_arrays(mut self, dat: AM3Arrays):
        resize_zero(self.eloss, dat.nbins_lep)
        resize_zero(self.alpha_g, dat.nbins_pho)
        resize_zero(self.q_ele, dat.nbins_lep)
        resize_zero(self.q_pos, dat.nbins_lep)

    def free_kernels(mut self):
        self.built = False
        self.rate = PlainSums()
        self.loss = PlainSums()
        self.loss_wide = Vec()
        self.first_cell = VecI()
        self.w = List[VecF]()
        self.sums = LaneSums()
        self.near = TableSums[NEAR_R]()
        self.far_h = VecF()
        self.far_wide = Vec()
        self.amp_d = Vec()
        self.amp_far = Vec()

    def ready(self, dat: AM3Arrays) -> Bool:
        return self.built and self.nq == max(dat.nbins_lep - self.m0, 0)

    # --------------------------------------------------------------------------
    # tables
    # --------------------------------------------------------------------------
    def _parse_tables(mut self) raises:
        if self.parsed:
            return
        self.tk = _parse(TPP_K)
        self.tsig = _parse(TPP_SIG)
        self.tdist = _parse(TPP_DIST)
        self.toff = VecI()
        var o = 0
        for n in range(len(self.tk)):
            self.toff.append(o)
            o += N_ROLES * tpp_nbins(self.tk[n])
        if o != len(self.tdist) or len(self.tsig) != len(self.tk):
            raise Error("triplet tables are inconsistent")
        # The printed digits of a spectrum give its number to about 1e-6.
        for n in range(len(self.tk)):
            var nb = tpp_nbins(self.tk[n])
            for r in range(N_ROLES):
                var s = 0.0
                for b in range(nb):
                    s += self._node(n, r, b)
                for b in range(nb):
                    self.tdist[self.toff[n] + r * nb + b] /= s * TPP_DLY
        self._fit_sigma_spline()
        self._fit_asymptotics()
        self.parsed = True

    def _fit_sigma_spline(mut self):
        var n = 0
        while n < len(self.tk) and self.tk[n] <= K_ASYM:
            n += 1
        self.nsp = n
        self.tsu = Vec()
        self.tsv = Vec()
        for i in range(n):
            self.tsu.append(c_log(self.tk[i] - 4.0))
            self.tsv.append(c_log(self.tsig[i]))
        var h = zeros(n - 1)
        for i in range(n - 1):
            h[i] = self.tsu[i + 1] - self.tsu[i]
        var a = zeros(n)
        var d = zeros(n)
        a[0] = 2.0 * h[0]
        d[0] = 6.0 * (
            (self.tsv[1] - self.tsv[0]) / h[0]
            - sigma_threshold_slope(self.tk[0])
        )
        for i in range(1, n - 1):
            a[i] = 2.0 * (h[i - 1] + h[i])
            d[i] = 6.0 * (
                (self.tsv[i + 1] - self.tsv[i]) / h[i]
                - (self.tsv[i] - self.tsv[i - 1]) / h[i - 1]
            )
        a[n - 1] = 2.0 * h[n - 2]
        d[n - 1] = 6.0 * (
            sigma_asym_slope(self.tk[n - 1])
            - (self.tsv[n - 1] - self.tsv[n - 2]) / h[n - 2]
        )
        for i in range(1, n):
            var w = h[i - 1] / a[i - 1]
            a[i] -= w * h[i - 1]
            d[i] -= w * d[i - 1]
        self.tsm = zeros(n)
        self.tsm[n - 1] = d[n - 1] / a[n - 1]
        var i = n - 2
        while i >= 0:
            self.tsm[i] = (d[i] - h[i] * self.tsm[i + 1]) / a[i]
            i -= 1

    def _node_at(self, n: Int, r: Int, ly: Float64) -> Float64:
        var u = (ly - TPP_LY0) / TPP_DLY - 0.5
        var b = Int(floor(u))
        var t = u - Float64(b)
        return (1.0 - t) * self._node(n, r, b) + t * self._node(n, r, b + 1)

    def _fit_asymptotics(mut self, k_fit: Float64 = K_FIT):
        var n0 = 0
        while n0 < len(self.tk) and self.tk[n0] < k_fit:
            n0 += 1
        var N = len(self.tk)
        self.nby = Int(floor((c_log(Y_SW) - TPP_LY0) / TPP_DLY)) + 1
        self.nlx = Int(floor(-c_log(X_LO) / TPP_DLY)) + 1
        self.eg0 = zeros(N_ROLES * self.nby)
        self.eg1 = zeros(N_ROLES * self.nby)
        self.eA = zeros(N_ROLES * self.nlx)
        self.eB = zeros(N_ROLES * self.nlx)
        self.ea0 = zeros(N_ROLES)
        self.eb0 = zeros(N_ROLES)

        @inline(.always)
        def line(z: Vec, v: Vec) -> Tuple[Float64, Float64]:
            var m = Float64(len(z))
            var sz = 0.0
            var sv = 0.0
            var szz = 0.0
            var szv = 0.0
            for i in range(len(z)):
                sz += z[i]
                sv += v[i]
                szz += z[i] * z[i]
                szv += z[i] * v[i]
            var c1 = (m * szv - sz * sv) / (m * szz - sz * sz)
            return ((sv - c1 * sz) / m, c1)

        for r in range(N_ROLES):
            for b in range(self.nby):
                var z = Vec()
                var v = Vec()
                for n in range(n0, N):
                    z.append(1.0 / c_log(self.tk[n]))
                    v.append(self._node(n, r, b))
                var c: Tuple[Float64, Float64] = line(z, v)
                self.eg0[r * self.nby + b] = c[0]
                self.eg1[r * self.nby + b] = c[1]
            for j in range(self.nlx):
                var lx = c_log(X_LO) + Float64(j) * TPP_DLY
                var z = Vec()
                var v = Vec()
                for n in range(n0, N):
                    var lk = c_log(self.tk[n])
                    z.append(lk)
                    v.append(self.tk[n] * self._node_at(n, r, lx + lk))
                var c: Tuple[Float64, Float64] = line(z, v)
                self.eB[r * self.nlx + j] = c[0]
                self.eA[r * self.nlx + j] = c[1]
            var lx0 = c_log(X_LO)
            self.ea0[r] = self.eA[r * self.nlx] * X_LO
            self.eb0[r] = self.eB[r * self.nlx] * X_LO - self.ea0[r] * lx0

    def sigma(self, k: Float64) -> Float64:
        if k <= 4.0:
            return 0.0
        if k >= K_ASYM:
            return sigma_asym(k)
        if k <= self.tk[0]:
            return sigma_threshold(k)
        var n = 0
        while n + 2 < self.nsp and self.tk[n + 1] < k:
            n += 1
        # The spline is in ln(k - 4), because sigma ~ (k - 4)^2 at threshold.
        var h = self.tsu[n + 1] - self.tsu[n]
        var t = (c_log(k - 4.0) - self.tsu[n]) / h
        var s = 1.0 - t
        return c_exp(
            s * self.tsv[n]
            + t * self.tsv[n + 1]
            + h
            * h
            / 6.0
            * (
                (s * s * s - s) * self.tsm[n]
                + (t * t * t - t) * self.tsm[n + 1]
            )
        )

    def sigma_on_photon_grid(mut self, dat: AM3Arrays) raises -> Vec:
        self._parse_tables()
        var v = zeros(dat.nbins_pho)
        for j in range(dat.nbins_pho):
            v[j] = self.sigma(dat.egrid_pho[j])
        return v^

    def _node(self, n: Int, r: Int, b: Int) -> Float64:
        var nb = tpp_nbins(self.tk[n])
        if b < 0 or b >= nb:
            return 0.0
        return self.tdist[self.toff[n] + r * nb + b]

    def node_table(self, n: Int) -> Vec:
        var out = Vec()
        for e in range(N_ROLES * tpp_nbins(self.tk[n])):
            out.append(self.tdist[self.toff[n] + e])
        return out^

    def distributions(self, k: Float64, mut out: Vec):
        var nb = tpp_nbins(k)
        out = zeros(N_ROLES * nb)
        if k <= self.tk[len(self.tk) - 1]:
            self._between_nodes(k, nb, out)
        else:
            self._above_nodes(k, nb, out)

    def _between_nodes(self, k: Float64, nb: Int, mut out: Vec):
        """The upper of the two nodes around k has products beyond the
        kinematic limit of k (x > 1, or xi >= 1 for the recoil). Their number
        goes to the products next to the limit (LN_TOP), in proportion, because
        the range of the products grows with k, but their number does not."""
        var lk = c_log(k)
        var n = 0
        while n + 2 < len(self.tk) and self.tk[n + 1] < k:
            n += 1
        var t = 0.0
        if k > self.tk[n]:
            t = c_log(k / self.tk[n]) / c_log(self.tk[n + 1] / self.tk[n])
        t = min(t, 1.0)
        for r in range(N_ROLES):
            var beyond = 0.0
            var top = 0.0
            for b in range(tpp_nbins(self.tk[n + 1])):
                var v = (1.0 - t) * self._node(n, r, b) + t * self._node(
                    n + 1, r, b
                )
                var ln_x = TPP_LY0 + (Float64(b) + 0.5) * TPP_DLY - lk
                if ln_x >= 0.0:
                    beyond += v
                    continue
                out[r * nb + b] = v
                if ln_x >= -LN_TOP:
                    top += v
            if beyond > 0.0:
                for b in range(nb):
                    var ln_x = TPP_LY0 + (Float64(b) + 0.5) * TPP_DLY - lk
                    if ln_x >= -LN_TOP:
                        out[r * nb + b] *= 1.0 + beyond / top

    def _above_nodes(self, k: Float64, nb: Int, mut out: Vec):
        var lk = c_log(k)
        for r in range(N_ROLES):
            var s = 0.0
            for b in range(nb):
                var ly = TPP_LY0 + (Float64(b) + 0.5) * TPP_DLY
                if ly >= lk:
                    break
                var v: Float64
                if b < self.nby:
                    v = (
                        self.eg0[r * self.nby + b]
                        + self.eg1[r * self.nby + b] / lk
                    )
                else:
                    var u = (ly - lk - c_log(X_LO)) / TPP_DLY
                    if u >= 0.0:
                        var j = min(Int(floor(u)), self.nlx - 2)
                        var t = u - Float64(j)
                        var o = r * self.nlx + j
                        var A = (1.0 - t) * self.eA[o] + t * self.eA[o + 1]
                        var B = (1.0 - t) * self.eB[o] + t * self.eB[o + 1]
                        v = (A * lk + B) / k
                    else:
                        v = (self.ea0[r] * ly + self.eb0[r]) * c_exp(-ly)
                out[r * nb + b] = max(v, 0.0)
                s += out[r * nb + b]
            for b in range(nb):
                out[r * nb + b] /= s * TPP_DLY

    # --------------------------------------------------------------------------
    # kernels
    # --------------------------------------------------------------------------
    def initialize_kernels(mut self, dat: AM3Arrays) raises:
        self._parse_tables()
        self.dl = dat.dlnE
        # With P = exp(m dl), the threshold is P = 2 (k = 2P = 4).
        self.m0 = Int(floor(c_log(2.0) / self.dl)) + 1
        self.nq = max(dat.nbins_lep - self.m0, 0)
        # Each cell and each node has its own arrays, so the kernels do not
        # depend on the thread count.
        var job = _SetUp(
            Pointer(to=self).unsafe_origin_cast[MutUntrackedOrigin]()
        )
        parallel_tasks[_set_up_work](job, self.nq + len(self.tk), self.nthreads)
        var terms = job.single_terms()
        var middle = _Middle()
        var lowest = job.lowest_offsets()
        job.shared_terms(lowest, terms)
        job.far_terms(terms, middle)
        var made = job.sum_of(terms, middle)
        self._build_near(job, lowest, made)
        self._build_rates(job, made)
        self._build_far(terms, middle)
        self._build_sums(job, terms)
        self.amp = zerosf(self.nq + 2 * PAD)
        self.amp_w = zerosf(self.nq + 2 * PAD)
        self.amp_loss = zerosf(self.nq + 2 * PAD)
        self.built = True

    def _build_rates(mut self, job: _SetUp, made: Vec):
        """A lepton at P loses its energy to the cells up to P. The energy that
        the pair takes, which the lepton loses, is exactly that of the
        products. It falls as 1/k, so the rows below ROW_LEAST at the top of a
        wide grid take a sum in Float64 (_fill_loss)."""
        var rate = zeros(self.nq)
        var loss = zeros(self.nq)
        var f = 0.5 * c_exp(-2.0 * Float64(self.m0) * self.dl) * ALPHA_RE2
        var all = 0.0
        for q in range(self.nq):
            all = all * c_exp(-2.0 * self.dl) + job.X[q]
            rate[q] = f * all
            var energy = 0.0
            for d in range(q - job.dlo + 1):
                var x = c_exp(-Float64(q - job.dlo - d) * self.dl)
                for r in range(N_KR):
                    energy += made[(q * N_KR + r) * job.width + d] * x
            loss[q] = energy
        self.rate = PlainSums(rate)
        self.loss_n = self.nq
        while self.loss_n > 0 and loss[self.loss_n - 1] < ROW_LEAST:
            self.loss_n -= 1
        var head = Vec(capacity=self.loss_n)
        for q in range(self.loss_n):
            head.append(loss[q])
        self.loss = PlainSums(head)
        self.loss_wide = zeros(self.nq - self.loss_n + AHEAD)
        for q in range(self.loss_n, self.nq):
            self.loss_wide[q - self.loss_n] = loss[q]

    def _build_near(mut self, job: _SetUp, lowest: VecI, mut made: Vec):
        self.near_rows = 0
        if job.end <= job.low:
            return
        self.lowest = lowest.copy()
        var highest = max(lowest[ROLE_POS], lowest[ROLE_LOW]) + NEAR - 1
        self.near_l = (job.low + self.m0 - highest) // SPLIT * SPLIT
        self.near_rows = (self.nq + SPLIT - 1) // SPLIT
        self.near.build(
            job.near_tables(lowest, self.near_l, made), self.near_rows
        )

    def _build_far(mut self, terms: List[_Term], middle: _Middle):
        self.far_n = 0
        self.far_f = 0
        if len(middle.c) == 0:
            return
        self.far_first = middle.first
        self.far_n = self.nq - middle.first
        self.far_l = self.m0 + middle.d0 + 1
        comptime L = 4 * FAR_R
        var h = zeros(self.far_n * L)
        for e in range(self.far_n):
            for j in range(2):
                h[e * L + j] = terms[len(terms) - 2 + j].w[e]
        for k in range(self.far_n - 1):
            for s in range(SETS):
                var g0 = 0.0
                var g1 = 0.0
                for r in range(N_KR):
                    var c = middle.c[r][k] * _sign(s, r)
                    g0 += c * middle.g[r]
                    g1 += c * (middle.w[r] + middle.g[r] * Float64(k))
                h[k * L + 2 + 2 * s] = g0
                h[k * L + 3 + 2 * s] = g1
        self.far_h = zerosf(self.far_n * L)
        for i in range(self.far_n * L):
            self.far_h[i] = Float32(h[i])
        # The weights fall as 1/k from cell to cell. The cells from the first
        # one whose largest weight is below ROW_LEAST take Float64. The sums
        # of _far_wide read SPLIT rows of zeros above them.
        self.far_f = self.far_n
        for e in range(self.far_n):
            var most = 0.0
            for j in range(L):
                most = max(most, abs(h[e * L + j]))
            if most < ROW_LEAST:
                self.far_f = e
                break
        self.far_wide = zeros((self.far_n - self.far_f + SPLIT) * L)
        for i in range((self.far_n - self.far_f) * L):
            self.far_wide[i] = h[self.far_f * L + i]

    def _build_sums(mut self, job: _SetUp, terms: List[_Term]):
        self.l0 = self.m0 + job.dlo
        self.first_cell = VecI()
        self.w = List[VecF]()
        var rows = (self.m0 + self.nq - self.l0 + SPLIT - 1) // SPLIT
        var p = (
            2.0
            * self.dl
            * min(1.0, Float64(WEIGHT_ROWS) / Float64(SPLIT * rows))
        )
        self.rise = zeros(SPLIT * rows)
        self.fall = zeros(SPLIT * rows)
        self.sq = zeros(SPLIT * rows)
        for n in range(SPLIT * rows):
            self.rise[n] = c_exp(Float64(n) * p)
            self.fall[n] = c_exp(Float64(SPLIT * rows - n) * p)
            self.sq[n] = c_exp(Float64(2 * n) * self.dl)
        var h = List[List[Vec]]()
        var first = VecI()
        var room = VecI()
        for t in range(len(terms)):
            ref term = terms[t]
            self.first_cell.append(term.first)
            var w = zerosf(len(term.w))
            for e in range(len(w)):
                w[e] = Float32(term.w[e])
            self.w.append(w^)
            room.append((self.nq - term.first + SPLIT - 1) // SPLIT)
            var n = len(term.h[0])
            var at = 0
            if term.by_offset:
                at = term.first + self.m0 - n + 1 - self.l0
            first.append(at // SPLIT)
            at %= SPLIT
            var sets = List[Vec]()
            for s in range(SETS):
                var v = zeros(padded(at + n))
                for d in range(n):
                    for r in range(N_KR):
                        v[at + (n - 1 - d if term.by_offset else d)] += (
                            _sign(s, r) * term.h[r][d]
                        )
                for d in range(at, at + n):
                    v[d] /= self.fall[SPLIT * first[t] + d]
                sets.append(v^)
            h.append(sets^)
        self.sums.build(h, first^, room, rows)
        for s in range(SETS):
            self.middle[s] = zeros(SPLIT * rows)
            self.near_q[s] = zeros(SPLIT * rows)

    # --------------------------------------------------------------------------
    # per step
    # --------------------------------------------------------------------------
    def Calc_TPP_Lep(mut self, dat: AM3Arrays, pho: Vec, ele: Vec, pos: Vec):
        var ends = self.start_lep(dat, pho, ele, pos)
        parallel_phases[tpp_lep_work](self, ends, self.nthreads)

    def start_lep(
        mut self, dat: AM3Arrays, pho: Vec, ele: Vec, pos: Vec
    ) -> List[Int]:
        """Without `pos`, `ele` holds both, and all pairs go to the
        electrons."""
        var nl = dat.nbins_lep
        self.two = len(pos) == nl
        # The photons go up to eps = 1 (m_e c^2), the soft-photon limit.
        var j0 = dat.ind_min_energy_pho
        var down = c_exp(-2.0 * self.dl)
        var f = 0.5 * c_exp(-2.0 * Float64(self.m0) * self.dl) * self.dl
        var amp = zeros(self.nq + SPLIT)
        var amp_w = zeros(self.nq + SPLIT)
        var all = 0.0
        for a in range(self.nq):
            all *= down
            if j0 - a >= 0 and j0 - a < dat.nbins_pho:
                all += f * pho[j0 - a]
            amp[a] = all
            amp_w[a] = all * self.rise[a]
        var n = zeros(nl)
        self.top = -1
        for i in range(nl):
            n[i] = ele[i] + (pos[i] if self.two else 0.0)
            if n[i] != 0.0:
                self.top = i
        var f_loss = power_of_2(largest(pd(amp), self.nq), SINGLE_TOP)
        to_f32(f_loss, pd(amp), self.nq, pf(self.amp_loss).unsafe_offset(PAD))
        var of = _Factors(
            pd(n).unsafe_offset(self.m0), pd(amp), pd(amp_w), self.nq
        )
        if not of.pairs:
            self.top = -1
        for a in range(0, self.nq, SPLIT):
            var x = pd(amp).unsafe_offset(a).unsafe_load[width=SPLIT]()
            var y = pd(amp_w).unsafe_offset(a).unsafe_load[width=SPLIT]()
            self._amp().unsafe_offset(a).unsafe_store(_narrow(of.amp * x))
            pf(self.amp_w).unsafe_offset(PAD + a).unsafe_store(
                _narrow(of.amp_w * y)
            )
        # The sums in Float64 read the same photons as the Float32 ones.
        if self.loss_n < self.nq:
            resize_zero(self.amp_d, self.nq + 2 * PAD)
            for a in range(self.nq):
                self.amp_d[PAD + a] = amp[a]
        if self.far_f < self.far_n:
            resize_zero(self.amp_far, self.nq + 2 * PAD)
            for a in range(self.nq):
                var x = of.amp * amp[a]
                self.amp_far[PAD + a] = x if x <= INPUT_MOST else 0.0
        for s in range(SETS):
            if len(self.lep[s]) != nl + PAD:
                self.lep[s] = zerosf(nl + PAD)
                self.one[s] = zerosf(nl + PAD)
        for i in range(nl):
            var fits = of.lep if of.lep * n[i] <= INPUT_MOST else 0.0
            var e = fits * ele[i]
            var p = fits * pos[i] if self.two else 0.0
            self.lep[0][i] = Float32(e + p)
            self.lep[1][i] = Float32(e - p)
            self.one[0][i] = Float32(e)
            self.one[1][i] = Float32(p if self.two else e)
        _ = amp^
        _ = amp_w^
        _ = n^
        self.f_w = of.amp_w / of.amp
        self.f_loss = ALPHA_RE2 / f_loss
        self.f_lep = of.lep
        self.f_out = ALPHA_RE2 / of.amp / of.lep
        for t in range(self.sums.terms()):
            self.sums.x_rows[t] = (
                max(self.top - self.m0 - self.first_cell[t] + SPLIT, 0) // SPLIT
            )
        if self.near_rows > 0:
            self.near.put(self._amp())
        clear(self.q_ele)
        clear(self.q_pos)
        var sums = BLOCKS + NEAR_TASKS + 1
        return [sums, sums + OUT_TASKS]

    @inline(.always)
    def _amp(self) -> F32Ptr:
        return pf(self.amp).unsafe_offset(PAD)

    def _fill_block(mut self, k: Int):
        if self.top < self.m0:
            return
        var x = self.sums.inputs(k)
        var t1 = self.sums.block[k + 1]
        var far = self.sums.terms() - (2 if self.far_n > 0 else 0)
        for t in range(self.sums.block[k], min(t1, far)):
            if self.two:
                self._put_input[2](x, t)
            else:
                self._put_input[1](x, t)
        if t1 > far:
            self._put_far(x, max(self.sums.block[k], far) - far, t1 - far)
        self.sums.sums(
            x, k, (self.top - self.l0) // SPLIT + 1, 1 + Int(self.two)
        )

    def _put_input[S: Int](self, x: LaneInputs, t: Int):
        # The accumulators fill half of the registers.
        comptime N = 8 // S
        var w = pf(self.w[t])
        var cells = len(self.w[t])
        var first = self.m0 + self.first_cell[t]
        var rows = self.sums.x_rows[t]
        var to = self.sums.input(x, t, 0)
        var to_1 = self.sums.input(x, t, S - 1)
        for b in range(0, rows, N):
            var v = Array[Lanes, N * S](fill=0.0)
            var at = first + SPLIT * b
            var m = min(cells, self.top - at + 1)
            # A pair of Float32 values counts as one operation.
            count_ops(OPS_KERNEL, N * S * SPLIT * (m + 1) // 2)
            for e in range(m):
                var f = Lanes(w[unsafe_offset=e])
                comptime for s in range(S):
                    comptime for i in range(N):
                        v[i * S + s] = f.fma(
                            pf(self.lep[s])
                            .unsafe_offset(at + e + SPLIT * i)
                            .unsafe_load[width=SPLIT](),
                            v[i * S + s],
                        )
            for i in range(min(N, rows - b)):
                var amp = (
                    pf(self.amp_w)
                    .unsafe_offset(PAD + SPLIT * (b + i))
                    .unsafe_load[width=SPLIT]()
                )
                to.put(b + i, amp * v[i * S])
                comptime if S == 2:
                    to_1.put(b + i, amp * v[i * S + 1])

    def _put_far(mut self, x: LaneInputs, j0: Int, j1: Int):
        """With i = q + a, the sums over q and a separate. The inputs of the two
        terms by offset are n[m0 + i] sum_q w[q] amp[i - q]. The middle
        products c[k] (w + g (q - first - 1)) of the far cells q >= first go to
        the bin far_l + m with m = a + k. They come from all
        i >= first + 1 + m, so they take
          N0 sum_k c[k] (w + g k) amp[m - k] + N1 sum_k c[k] g amp[m - k],
        where N0 is the sum of n[m0 + i] and N1 that of
        (i - first - 1 - m) n[m0 + i]. The cells from far_f on add their parts
        of these sums in Float64 (_far_wide)."""
        comptime L = 4 * FAR_R
        comptime N = SPLIT
        var n = self.far_n
        var y = VecF(unsafe_uninit_length=(n + N) * L)
        for m in range(0, n, N):
            table_rows[FAR_R, N](
                pf(self.far_h),
                self.far_f,
                self._amp(),
                n,
                m,
                pf(y).unsafe_offset(m * L),
            )
        var first = self.m0 + self.far_first
        var wide = self._far_wide(self.top - first + 1)
        for j in range(j0, j1):
            var t = self.sums.terms() - 2 + j
            for s in range(1 + Int(self.two)):
                var to = self.sums.input(x, t, s)
                for b in range(self.sums.x_rows[t]):
                    var v = Eight(0.0)
                    for e in range(min(SPLIT, n - SPLIT * b)):
                        v[e] = (
                            _far_sum(y, wide, (SPLIT * b + e) * L + j)
                            * self.f_w
                            * self.rise[SPLIT * b + e]
                        )
                    to.put(
                        b,
                        _narrow(v)
                        * pf(self.lep[s])
                        .unsafe_offset(first + SPLIT * b)
                        .unsafe_load[width=SPLIT](),
                    )
        for s in range(1 + Int(self.two) if j1 == 2 else 0):
            var lep = pf(self.lep[s]).unsafe_offset(first)
            var to = pd(self.middle[s]).unsafe_offset(self.far_l - self.l0)
            var n0 = 0.0
            var n1 = 0.0
            for m in reversed(range(n - 1)):
                n1 += n0
                n0 += Float64(lep[unsafe_offset=m + 1])
                var g0 = _far_sum(y, wide, m * L + 2 + 2 * s)
                var g1 = _far_sum(y, wide, m * L + 3 + 2 * s)
                to[unsafe_offset=m] = n0 * g1 + n1 * g0
        count_ops(OPS_PAIR, 12 * n)

    def _far_wide(self, rows: Int) -> Vec:
        comptime L = 4 * FAR_R
        comptime N = 4
        comptime Row = SIMD[DType.float64, L]
        var n = self.far_n
        var end = min(rows, n)
        if self.far_f >= n:
            return Vec()
        var out = zeros((n + N) * L)
        # far_wide ends in SPLIT rows of zeros, and amp_far has PAD zeros on
        # each side. A row reads the zeros below the photons for the cells above
        # it.
        var h = pd(self.far_wide).unsafe_offset(-self.far_f * L)
        var amp = pd(self.amp_far).unsafe_offset(PAD)
        for m in range(self.far_f, end, N):
            var a = Array[Row, N](fill=0.0)
            for d in range(self.far_f, m + N):
                var w = h.unsafe_offset(d * L).unsafe_load[width=L]()
                comptime for i in range(N):
                    a[i] = w.fma(Row(amp[unsafe_offset=m + i - d]), a[i])
            count_ops(OPS_BLOCK, (m + N - self.far_f) * N * L)
            comptime for i in range(N):
                pd(out).unsafe_offset((m + i) * L).unsafe_store(a[i])
        return out^

    def _fill_loss(mut self):
        var y = pd(self.eloss).unsafe_offset(self.m0)
        self.loss.apply(
            pf(self.amp_loss).unsafe_offset(PAD), self.nq, self.f_loss, y
        )
        # loss_wide ends in AHEAD zeros, and amp_d has PAD zeros on each side.
        # A row reads the zeros below the photons for the cells above it.
        var h = pd(self.loss_wide).unsafe_offset(-self.loss_n)
        var amp = pd(self.amp_d).unsafe_offset(PAD)
        for i in range(self.loss_n, self.nq, SPLIT):
            var end = min(i + SPLIT, self.nq)
            var a = Array[Eight, AHEAD](fill=0.0)
            for d in range(self.loss_n, end, AHEAD):
                comptime for k in range(AHEAD):
                    a[k] = (
                        amp.unsafe_offset(i - d - k)
                        .unsafe_load[width=SPLIT]()
                        .fma(Eight(h[unsafe_offset=d + k]), a[k])
                    )
            count_ops(OPS_KERNEL, (end - self.loss_n) * SPLIT)
            comptime for k in range(1, AHEAD):
                a[0] += a[k]
            for r in range(end - i):
                y[unsafe_offset=i + r] += ALPHA_RE2 * a[0][r]

    def _fill_near(mut self, k: Int):
        comptime L = 4 * NEAR_R
        comptime N = TableSums[NEAR_R].N
        if self.near_rows == 0 or self.top < self.near_l:
            return
        var blocks = (self.top - self.near_l) // SPLIT + 1
        var groups = (blocks + N - 1) // N
        var n0 = N * _rising_share(k, groups)
        var n1 = min(N * _rising_share(k + 1, groups), blocks)
        if n1 <= n0:
            return
        var z = VecF(unsafe_uninit_length=TableSums[NEAR_R].Z)
        var y = VecF(unsafe_uninit_length=SPLIT * L)
        self.near.start(n0, pf(z))
        for n in range(n0, n1, N):
            self.near.sums(n, pf(z))
            for i in range(min(N, n1 - n)):
                if self._is_steep(n + i):
                    self.near.plain(self._amp(), n + i, pf(y))
                else:
                    self.near.join(pf(z), i, pf(y))
                self._near_products(self.near_l + SPLIT * (n + i), pf(y))
        _ = z^
        _ = y^

    def _is_steep(self, n: Int) -> Bool:
        """The result is True if amp changes so much near the block n that the
        terms that cancel in TableSums can exceed its rows."""
        var amp = self._amp().unsafe_offset(SPLIT * n)
        var rows = amp.unsafe_load[width=SPLIT]()
        for r in range(max(self.nq - SPLIT * n, 0), SPLIT):
            rows[r] = Float32.max
        return largest_cancelled(amp).gt(Float32(STEEP) * rows).reduce_or()

    def _near_products(mut self, l: Int, y: F32Ptr):
        comptime L = 4 * NEAR_R
        count_ops(OPS_BLOCK, SPLIT * L)
        comptime for s in range(SETS):
            var v = Eight(0.0)
            comptime for i in range(SPLIT):
                var a = SIMD[DType.float32, 4](0.0)
                comptime for r in range(N_KR):
                    # A positron makes the products of an electron with the
                    # charges exchanged.
                    var n = pf(self.one[s if r == ROLE_LOW else 1 - s])
                    n = n.unsafe_offset(l + i + self.lowest[r])
                    comptime for j in range(0, NEAR, 4):
                        a = (
                            y.unsafe_offset(i * L + r * NEAR + j)
                            .unsafe_load[width=4]()
                            .fma(n.unsafe_offset(j).unsafe_load[width=4](), a)
                        )
                v[i] = Float64(a.reduce_add())
            pd(self.near_q[s]).unsafe_offset(l - self.l0).unsafe_store(v)

    def _fill_products(mut self, k: Int):
        """The products below the grid go into bin 0."""
        if self.top < self.m0:
            return
        var end = (self.top - self.l0) // SPLIT + 1
        var zero = -self.l0 // SPLIT
        # The first task takes the bin 0, and so the blocks below it.
        var up = OUT_TASKS - 1
        var b0 = zero + ((end - zero) * k + up) // OUT_TASKS if k > 0 else 0
        var b1 = zero + ((end - zero) * (k + 1) + up) // OUT_TASKS
        if b1 <= b0:
            return
        var lo = max(b0 - 1, 0)
        var hi = min(b1 + 1, end)
        var sets = 1 + Int(self.two)
        # The buffer lies between zeros, because the first and the last block
        # have a neighbor less.
        var buf = zeros(SETS * SPLIT * (hi - lo + 2))
        var y = Array[FPtr, SETS](fill=pd(buf).unsafe_offset(SPLIT))
        y[1] = y[0].unsafe_offset(SPLIT * (hi - lo + 2))
        for s in range(sets):
            self.sums.join(s, lo, hi, y[s])
        # The blocks stop at cut, and the tail adds the bins from there, so
        # that no bin counts twice.
        var all = Eight(0.0)
        var cut = self.m0 + SPLIT * ((self.top - self.m0) // SPLIT)
        for i in range(self.m0, cut, SPLIT):
            all += (
                pf(self.lep[0])
                .unsafe_offset(i)
                .unsafe_load[width=SPLIT]()
                .cast[DType.float64]()
                * pd(self.eloss).unsafe_offset(i).unsafe_load[width=SPLIT]()
                * pd(self.sq)
                .unsafe_offset(i - self.l0)
                .unsafe_load[width=SPLIT]()
            )
        for i in range(cut, self.top + 1):
            all[0] += (
                Float64(self.lep[0][i]) * self.eloss[i] * self.sq[i - self.l0]
            )
        var few = (
            FAINT
            * all.reduce_add()
            / (self.f_out * self.f_lep * self.sq[self.top - self.l0])
        )
        var q_ele = pd(self.q_ele)
        var q_pos = pd(self.q_pos)
        for b in range(b0, b1):
            var l = self.l0 + SPLIT * b
            var v = Array[Eight, SETS](fill=0.0)
            var m = Array[Eight, SETS](fill=0.0)
            var near = Array[Eight, SETS](fill=0.0)
            for s in range(sets):
                v[s] = (
                    y[s]
                    .unsafe_offset(SPLIT * (b - lo))
                    .unsafe_load[width=SPLIT]()
                )
                m[s] = (
                    pd(self.middle[s])
                    .unsafe_offset(SPLIT * b)
                    .unsafe_load[width=SPLIT]()
                )
                near[s] = (
                    pd(self.near_q[s])
                    .unsafe_offset(SPLIT * b)
                    .unsafe_load[width=SPLIT]()
                )
            var unit = (
                pd(self.fall)
                .unsafe_offset(SPLIT * b)
                .unsafe_load[width=SPLIT]()
                / self.f_w
            )
            var row = unit * v[0] + m[0] + near[0] + near[1]
            var most = unit * largest_cancelled(
                y[0].unsafe_offset(SPLIT * (b - lo))
            )
            var steep = most.gt(
                row * row.gt(few).select(Eight(STEEP), Eight(STEEP_FAINT))
            )
            for i in range(max(self.top - l + 1, 0), SPLIT):
                steep[i] = False
            for s in range(sets):
                if steep.reduce_or():
                    v[s] = self.sums.plain(b, s)
                v[s] *= unit
            var ele = near[0] + v[0] + m[0]
            var pos = near[1]
            if self.two:
                ele = near[0] + 0.5 * (v[0] + m[0] + v[1] + m[1])
                pos = near[1] + 0.5 * (v[0] + m[0] - v[1] - m[1])
            # Rounding can leave a negative number.
            ele = self.f_out * max(ele, Eight(0.0))
            pos = self.f_out * max(pos, Eight(0.0))
            for i in range(min(SPLIT, self.top - l + 1)):
                q_ele[unsafe_offset=max(l + i, 0)] += ele[i]
                if self.two:
                    q_pos[unsafe_offset=max(l + i, 0)] += pos[i]
        _ = buf^

    def Calc_TPP_Phot_Sink(mut self, dat: AM3Arrays, ele: Vec, pos: Vec):
        var nl = dat.nbins_lep
        var two = len(pos) == nl
        var top = nl - 1
        while top >= 0 and ele[top] == 0.0 and (not two or pos[top] == 0.0):
            top -= 1
        clear(self.alpha_g)
        var n = top - self.m0 + 1
        if n <= 0:
            return
        var sums = zeros(n)
        var most = 0.0
        for e in range(n):
            sums[e] = ele[top - e] + (pos[top - e] if two else 0.0)
            most = max(most, sums[e])
        var f_lep = power_of_2(most, SINGLE_TOP)
        var lep = zerosf(n + 2 * PAD)
        for e in range(n):
            lep[PAD + e] = Float32(f_lep * sums[e])
        var y = zeros(n)
        self.rate.apply(pf(lep).unsafe_offset(PAD), n, self.dl / f_lep, pd(y))
        _ = lep^
        # There is no sink above eps = m_e c^2.
        var j0 = dat.ind_min_energy_pho
        for e in range(n):
            var j = j0 - (n - 1 - e)
            if j >= 0 and j < dat.nbins_pho:
                self.alpha_g[j] = y[e]
