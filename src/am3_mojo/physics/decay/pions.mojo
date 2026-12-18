"""The decays of the charged pions and of the pi0.

On the grids of one dlnE, every spectrum is a function of the number of bins
between the product and the pion. The comments marked "AM3 bug" say where a
kernel differs from AM3's."""

from std.math import ceil
from am3_mojo.model.arrays import AM3Arrays
from am3_mojo.physics.decay.common import _sized
from am3_mojo.physics.decay.pion_dalitz import (
    BR_PI0_DALITZ,
    dalitz_tables,
    table_bin,
)
from am3_mojo.utils.buffers import (
    FPtr,
    Vec,
    WD,
    add_scaled,
    fill_zero,
    nonzero_top,
    pd,
    resize_zero,
    zeros,
)
from am3_mojo.utils.constants import MASS_MU, MASS_PI, TAU_PI
from am3_mojo.utils.count import OPS_BLOCK, count_ops
from am3_mojo.utils.diagonals import DiagonalKernel, first_of_diagonal
from am3_mojo.utils.libm import c_exp, c_log

comptime F64W = SIMD[DType.float64, WD]


def PMu1(x: Float64) -> Float64:
    """The distribution of the mu+_R (mu-_L) of pi+ (pi-) decay is from the
    AM3 paper and Lipari et al. 2007."""
    var rpi = MASS_MU * MASS_MU / MASS_PI / MASS_PI
    return rpi * (c_log(x) - x) / (1.0 - rpi) / (1.0 - rpi)


def PMu2(x: Float64) -> Float64:
    var rpi = MASS_MU * MASS_MU / MASS_PI / MASS_PI
    return (x - rpi * c_log(x)) / (1.0 - rpi) / (1.0 - rpi)


@inline(.never)
def _muons_of_pions(
    T1: FPtr,
    T2: FPtr,
    nk: Int,
    wp: FPtr,
    wm: FPtr,
    n: Int,
    res: Array[FPtr, 4],
):
    """The vectors wp and wm must hold zeros above the bin n."""
    count_ops(OPS_BLOCK, 4 * nk * n)
    var i = 0
    while i < n:
        var pl = F64W(0.0)
        var pr = F64W(0.0)
        var ml = F64W(0.0)
        var mr = F64W(0.0)
        for k in range(nk):
            var a = wp.unsafe_offset(i + k).unsafe_load[width=WD]()
            var b = wm.unsafe_offset(i + k).unsafe_load[width=WD]()
            var t1 = F64W(T1[unsafe_offset=k])
            var t2 = F64W(T2[unsafe_offset=k])
            pl = a.fma(t2, pl)
            pr = a.fma(t1, pr)
            ml = b.fma(t1, ml)
            mr = b.fma(t2, mr)
        if i + WD <= n:
            res[0].unsafe_offset(i).unsafe_store(pl)
            res[1].unsafe_offset(i).unsafe_store(pr)
            res[2].unsafe_offset(i).unsafe_store(ml)
            res[3].unsafe_offset(i).unsafe_store(mr)
        else:
            for l in range(n - i):
                res[0][unsafe_offset=i + l] = pl[l]
                res[1][unsafe_offset=i + l] = pr[l]
                res[2][unsafe_offset=i + l] = ml[l]
                res[3][unsafe_offset=i + l] = mr[l]
        i += WD


@inline(.never)
def _flat_spectrum[
    N: Int
](
    w: Array[FPtr, N],
    top: Int,
    c0: Float64,
    c: Float64,
    r: Float64,
    row0: Int,
    rows: Int,
    res: Array[FPtr, N],
):
    """The spectrum is flat below the bin of the parent: c0 in that bin and
    c r^k at k >= 1 bins below it. So one running sum over the parents gives
    the products."""
    comptime V = SIMD[DType.float64, N]
    count_ops(OPS_BLOCK, 3 * N * max(top + row0, 0))
    var sum = V(0.0)
    for j in range(top - 1, -row0 - 1, -1):
        var y = sum * V(c * r)
        sum = sum * V(r)
        if j >= 0:
            var x = V(0.0)
            comptime for v in range(N):
                x[v] = w[v][unsafe_offset=j]
            y = x.fma(V(c0), y)
            sum = sum + x
        var i = j + row0
        if i < rows:
            comptime for v in range(N):
                res[v][unsafe_offset=i] += y[v]


comptime N_DALITZ_SETS = 4
comptime DALITZ_ALL = 0
comptime DALITZ_PG = 1
comptime DALITZ_PP = 2
comptime DALITZ_GG = 3


struct PionDecay(Copyable, Movable):
    var verbose: Bool
    var QPI2EGen: List[Vec]
    var KER_FMU1: Vec
    var KER_FMU2: Vec
    var KER_DalitzG: DiagonalKernel[1]
    var KER_DalitzE: DiagonalKernel[1]
    var KER_PairSplit: DiagonalKernel[1]
    var rate: Vec

    def __init__(out self, dat: AM3Arrays, verbose: Bool):
        self.verbose = verbose
        self.QPI2EGen = List[Vec]()
        self.KER_FMU1 = Vec()
        self.KER_FMU2 = Vec()
        self.KER_DalitzG = DiagonalKernel[1]()
        self.KER_DalitzE = DiagonalKernel[1]()
        self.KER_PairSplit = DiagonalKernel[1]()
        self.rate = Vec()
        self.clear_internal_arrays(dat)

    def clear_internal_arrays(mut self, dat: AM3Arrays):
        self.clear_dalitz_pairs(dat)

    def clear_dalitz_pairs(mut self, dat: AM3Arrays):
        _sized(self.QPI2EGen, N_DALITZ_SETS, dat.nbins_lep)
        for k in range(N_DALITZ_SETS):
            fill_zero(self.QPI2EGen[k])

    def initialize_kernels(mut self, dat: AM3Arrays):
        var nh = dat.nbins_had
        self.rate = zeros(nh)
        for i in range(nh):
            self.rate[i] = MASS_PI / TAU_PI / dat.egrid_had[i]
        # An entry holds the muons of a decay whose energy fraction lies in the
        # bin of a grid point. With these bins, every decay makes one muon. AM3
        # took the distributions at the grid points and dropped x = 1, where the
        # distribution of the mu+_L is largest. In AM3, a decay made
        # 0.876 muons with 15 % too little energy (AM3 bug).
        var rpi = MASS_MU * MASS_MU / MASS_PI / MASS_PI
        self.KER_FMU1 = Vec()
        self.KER_FMU2 = Vec()
        while True:
            var k = Float64(len(self.KER_FMU1))
            var lo = max(c_exp(-(k + 0.5) * dat.dlnE), rpi)
            var hi = min(max(c_exp(-(k - 0.5) * dat.dlnE), rpi), 1.0)
            if hi <= lo:
                break
            self.KER_FMU1.append(PMu1(hi) - PMu1(lo))
            self.KER_FMU2.append(PMu2(hi) - PMu2(lo))
        var npho = dat.nbins_pho
        # The grids differ by whole steps, so a ratio of two grid energies is
        # a point of the Dalitz tables.
        var nl = dat.nbins_lep
        var Fg = zeros(npho + nh)
        var Fe = zeros(nl + nh)
        var Fz = zeros(nl + npho)
        dalitz_tables(dat.dlnE, Fg, Fe, Fz)
        var dg = zeros(npho + nh - 1)
        for m in range(npho + nh - 1):
            var i: Int
            var j: Int
            i, j = first_of_diagonal(m, nh)
            var q = table_bin(
                dat.egrid_had_photons[i] / dat.egrid_had[j], dat.dlnE
            )
            if q >= 0 and q < len(Fg):
                dg[m] = Fg[q] / dat.dlnE
        # Far below the pion's energy, the photons of a decay go as x. The next
        # terms are x^4 to x^6.
        self.KER_DalitzG = DiagonalKernel[1](
            npho,
            nh,
            dg^,
            dat.dlnE,
            SIMD[DType.float64, 4](1, 4, 5, 6),
            of_sum=False,
        )
        var de = zeros(nl + nh - 1)
        for m in range(nl + nh - 1):
            var i: Int
            var j: Int
            i, j = first_of_diagonal(m, nh)
            var q = table_bin(
                dat.egrid_had_leptons[i] / dat.egrid_had[j], dat.dlnE
            )
            if q >= 0 and q < len(Fe):
                de[m] = Fe[q] / dat.dlnE
        self.KER_DalitzE = DiagonalKernel[1](
            nl, nh, de^, dat.dlnE, of_sum=False
        )
        var dz = zeros(nl + npho - 1)
        for m in range(nl + npho - 1):
            var i: Int
            var j: Int
            i, j = first_of_diagonal(m, npho)
            var q = table_bin(
                dat.egrid_had_leptons[i] / dat.egrid_had_photons[j], dat.dlnE
            )
            if q >= 0 and q < len(Fz):
                dz[m] = Fz[q] / dat.dlnE
        self.KER_PairSplit = DiagonalKernel[1](
            nl, npho, dz^, dat.dlnE, of_sum=False
        )

    def _decays(
        self, dat: AM3Arrays, first: Int, mut wp: Vec, mut wm: Vec
    ) -> Int:
        var nh = dat.nbins_had
        var pad = len(self.KER_FMU1) + WD
        if len(wp) != nh + pad:
            wp = zeros(nh + pad)
            wm = zeros(nh + pad)
        var plus = pd(dat.n[first])
        var minus = pd(dat.n[first + 1])
        var r = pd(self.rate)
        var p = pd(wp)
        var m = pd(wm)
        for i in range(nh):
            p[unsafe_offset=i] = plus[unsafe_offset=i] * r[unsafe_offset=i]
            m[unsafe_offset=i] = minus[unsafe_offset=i] * r[unsafe_offset=i]
        return max(nonzero_top(dat.n[first]), nonzero_top(dat.n[first + 1]))

    def Calc_PItoMU(self, dat: AM3Arrays, pions: List[Int], res: List[FPtr]):
        if self.verbose:
            print("computing pion decay to muon term")
        var wp = Vec()
        var wm = Vec()
        for k in range(len(pions)):
            _ = self._decays(dat, pions[k], wp, wm)
            _muons_of_pions(
                pd(self.KER_FMU1),
                pd(self.KER_FMU2),
                len(self.KER_FMU1),
                pd(wp),
                pd(wm),
                dat.nbins_had,
                [res[4 * k], res[4 * k + 1], res[4 * k + 2], res[4 * k + 3]],
            )

    def Calc_PItoNU(self, dat: AM3Arrays, pions: List[Int], res: List[FPtr]):
        """The neutrinos take any fraction of the pion's energy up to
        1 - (m_mu / m_pi)^2 with the same chance."""
        if self.verbose:
            print("computing pion decay to neutrino term")
        var x_max = 1.0 - MASS_MU * MASS_MU / MASS_PI / MASS_PI
        var below = Int(ceil(-c_log(x_max) / dat.dlnE))
        var c = dat.dlnE / x_max * c_exp(-Float64(below) * dat.dlnE)
        var wp = Vec()
        var wm = Vec()
        for k in range(len(pions)):
            var top = self._decays(dat, pions[k], wp, wm)
            _flat_spectrum[2](
                [pd(wp), pd(wm)],
                top,
                c,
                c,
                c_exp(-dat.dlnE),
                dat.ind_min_energy_nu - below,
                dat.nbins_nu,
                [res[2 * k], res[2 * k + 1]],
            )

    def Calc_PItoG(self, dat: AM3Arrays, QPI0: Vec, dalitz: Bool, mut res: Vec):
        if self.verbose:
            print("computing pion_0 decay to gamma term")
        # An entry holds the photons of a decay whose energy fraction lies in
        # the bin of grid point i, as for the muons. So every decay makes two
        # photons, with 1.001 of the pion's energy. AM3 took 2 x at
        # x = 2 E_gamma / (E_j + E_j+1), the pion between its grid point and
        # the next. In AM3, the photons of a decay carried 1.048 times its
        # energy (AM3 bug).
        var half = c_exp(0.5 * dat.dlnE)
        var two = 2.0 * (1.0 - BR_PI0_DALITZ) if dalitz else 2.0
        resize_zero(res, dat.nbins_pho)
        _flat_spectrum[1](
            [pd(QPI0)],
            nonzero_top(QPI0),
            two * (1.0 - 1.0 / half),
            two * (half - 1.0 / half),
            c_exp(-dat.dlnE),
            dat.ind_min_energy_pho_hadgrid,
            dat.nbins_pho,
            [pd(res)],
        )
        if not dalitz:
            return
        var w = zeros(self.KER_DalitzG.rows)
        self.KER_DalitzG.apply(pd(QPI0), BR_PI0_DALITZ * dat.dlnE, pd(w))
        add_scaled(pd(res), pd(w), len(w))
        _ = w^  # The sum reads it through a pointer.

    def Calc_PItoE(mut self, dat: AM3Arrays, k: Int, QPI0: Vec):
        self.KER_DalitzE.apply(
            pd(QPI0),
            BR_PI0_DALITZ * dat.dlnE,
            pd(self.QPI2EGen[k]),
        )

    def add_pairs_of_photons(mut self, dat: AM3Arrays, k: Int, Q: Vec):
        """Q holds photons of pi0 decays whose pi0 the code does not follow.
        The decays that made the 2 - B photons of Q made B pairs, with
        B = BR_PI0_DALITZ."""
        var w = zeros(self.KER_PairSplit.rows)
        self.KER_PairSplit.apply(
            pd(Q),
            BR_PI0_DALITZ / (2.0 - BR_PI0_DALITZ) * dat.dlnE,
            pd(w),
        )
        add_scaled(pd(self.QPI2EGen[k]), pd(w), len(w))
        _ = w^  # The sum reads it through a pointer.
