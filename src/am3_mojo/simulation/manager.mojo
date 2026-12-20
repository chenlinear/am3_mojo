from std.atomic import Atomic
from std.math import fma
from std.os import abort
from std.time import perf_counter_ns
from am3_mojo.model.arrays import AM3Arrays
from am3_mojo.model.decay_particles import (
    CP_EM,
    CP_EP,
    CP_GAM,
    CP_KP,
    CP_MUML,
    CP_MUMR,
    CP_MUPL,
    CP_MUPR,
    CP_N,
    CP_NUE,
    CP_NUEB,
    CP_NUM,
    CP_NUMB,
    CP_NUT,
    CP_NUTB,
    CP_P,
    CP_PI0,
    CP_PIM,
    CP_PIP,
    N_CPROD,
    N_KPROD,
    PR_EM,
    PR_MUML,
    PR_MUMR,
    PR_MUPL,
    PR_MUPR,
    PR_NUE,
    PR_NUEB,
    PR_NUM,
    PR_NUMB,
    PR_PI0,
    PR_PIM,
    PR_PIP,
)
from am3_mojo.model.cold_pairs import (
    HeldTerms,
    LossSplit,
    PartnerTerms,
    cold_pair_step,
    cooled_below_grid,
)
from am3_mojo.model.lepton_deposit import FIRST_LEPTON_BIN
from am3_mojo.model.particles import *
from am3_mojo.model.runparams import RunParams
from am3_mojo.physics.decay.bottom import BottomDecay
from am3_mojo.physics.decay.charm import CharmDecay
from am3_mojo.physics.decay.injected import InjectedDecays
from am3_mojo.physics.decay.kaons import KaonDecay
from am3_mojo.physics.decay.muons import MuonDecay
from am3_mojo.physics.decay.neutrons import NeutronDecay
from am3_mojo.physics.decay.pions import (
    DALITZ_ALL,
    DALITZ_GG,
    DALITZ_PG,
    DALITZ_PP,
    PionDecay,
)
from am3_mojo.physics.decay.slow_pions import Points, SlowPionDecays
from am3_mojo.physics.decay.short_lived import (
    at_once_tables,
    short_lived_branches,
)
from am3_mojo.physics.electron_gamma.inverse_compton import Comp, HadIC
from am3_mojo.physics.electron_gamma.slow_compton import (
    N_PARTS as N_SLOW_PARTS,
    SlowCompton,
)
from am3_mojo.physics.electron_gamma.triplet import (
    TripletPairProduction,
    tpp_lep_work,
)
from am3_mojo.physics.electron_positron.annihilation import (
    PairAnnihilation,
    ann_step_work,
)
from am3_mojo.physics.electron_positron.gas_annihilation import (
    GasAnnihilation,
)
from am3_mojo.physics.gamma_gamma.double_pairs import DoublePairs
from am3_mojo.physics.gamma_gamma.electrons import Pair, pair_lep_work
from am3_mojo.physics.gamma_gamma.gamma_gamma import (
    GG_HADRONS,
    GG_MUONS,
    GG_NEUTRAL_PIONS,
    GG_PIONS,
    GammaGamma,
    gg_work,
)
from am3_mojo.physics.magnetic_field.pair_production import MagneticPairs
from am3_mojo.physics.magnetic_field.synchrotron import Syn, SynP
from am3_mojo.physics.proton_gamma.electrons import BetheHeitler, bh_rad_work
from am3_mojo.physics.proton_gamma.proton_gamma import ProtonGamma
from am3_mojo.physics.proton_proton.low_energy import PPLowEnergy
from am3_mojo.physics.proton_proton.pions import PP_E_TRANS_NEGATIVE
from am3_mojo.physics.proton_proton.proton_proton import ProtonProton
from am3_mojo.physics.source_region.acceleration import Acc
from am3_mojo.physics.source_region.escape import Escape
from am3_mojo.physics.source_region.expansion import Expansion
from am3_mojo.physics.source_region.extra_cooling import ExtraCooling
from am3_mojo.physics.source_region.injection import Injection, injects
from am3_mojo.physics.target_gas.target_gas import TargetGas
from am3_mojo.simulation.coeff_ids import *
from am3_mojo.simulation.evolve import (
    CoolJob,
    Evolution,
    EvolveJob,
    StepStore,
    default_lanes,
    run_cooling,
    run_evolution,
)
from am3_mojo.simulation.solver_ids import *
from am3_mojo.solver.solver import SolverAlgorithm
from am3_mojo.utils.buffers import (
    WD,
    FPtr,
    VPtr,
    Vec,
    VecI,
    add_scaled,
    any_nonzero,
    clear,
    copy_into,
    fill,
    fill_zero,
    pd,
    resize_zero,
    set_scaled,
    vp,
    zeros,
    zerosi,
)
from am3_mojo.utils.constants import (
    L_SSC,
    MASS_E,
    MASS_MU,
    MASS_N,
    MASS_P,
    MASS_PI,
    MEC2_EV,
    N_SSC,
    RATE_SSC,
    TAU_MU,
    TAU_N,
    TAU_PI,
    T_SSC,
)
from am3_mojo.utils.count import COUNTING, counted
from am3_mojo.utils.libm import c_expm1, fbool
from am3_mojo.utils.linalg import axpy, lu_columns_dominant, lu_solve
from am3_mojo.utils.parallel import (
    N_LISTS,
    close_task_lists,
    default_num_threads,
    finish_tasks,
    open_task_lists,
    parallel_phases,
    parallel_tasks,
    post_tasks,
)
from am3_mojo.utils.text import (
    COOLING_COLUMN,
    DETAIL_COLUMN,
    EMISSION_COLUMN,
    LINE_WIDTH,
    NOTE_COLUMN,
    VALUE_COLUMN,
    cells,
    format_number,
    row,
    wrap,
)

# A species that does not decay gets this mean life [s] (AM3's t_nodecay_s). The
# neutrinos and the photons get this mass [GeV] (AM3's mass_nu and mass_g).
comptime T_NO_DECAY = 1.0e7
comptime MASS_NONE = 1e-100

# The slow-Compton moves of a step (SimulationManager._evolve_moving).
# MOVES_AT_START is a limit on the largest share of the e+- of a bin that the
# moves take in a step. Up to this limit, the step guesses the moves from those
# at its start, which needs one solution of the rows. A larger step solves for
# the moves in the step, which needs a solution for each bin that the moves
# leave. The guess takes the ratio of the moves of the last step to those at
# its start. The ratio stays within MOVES_RATIO_LOW to MOVES_RATIO_HIGH, so
# that a bad ratio cannot make a bad guess. A bin can give MOVES_ROUNDING of
# the e+- of its row more than it holds, for rounding.
comptime MOVES_AT_START = 0.1
comptime MOVES_RATIO_LOW = 0.25
comptime MOVES_RATIO_HIGH = 4.0
comptime MOVES_ROUNDING = 1e-15


@always_inline
def _read[T: AnyType, //](ref x: T) -> Pointer[T, ImmUntrackedOrigin]:
    return (
        Pointer(to=x)
        .unsafe_mut_cast[False]()
        .unsafe_origin_cast[ImmUntrackedOrigin]()
    )


def _moves_source(
    base: Vec,
    z: Vec,
    shares: List[VPtr],
    span: List[Tuple[Int, Int]],
    mut q: Vec,
):
    if len(q) != len(base):
        q = base.copy()
    _sum_columns(pd(q), pd(base), shares, z, span, len(base))


# _sum_columns keeps this number of vectors of WD values in registers at
# once. Each waits for its own multiply-adds, so one alone leaves the core
# idle most of the time.
comptime COLUMN_VECS = 4


def _sum_columns(
    dst: FPtr,
    start: FPtr,
    cols: List[VPtr],
    z: Vec,
    span: List[Tuple[Int, Int]],
    n: Int,
):
    """Each element takes the fused multiply-adds of one axpy per column, x
    by x, so the sums are those of axpy to the bit. One pass over dst holds
    COLUMN_VECS vectors in registers. So it loads and stores each element of
    dst once, and the chains of multiply-adds of the vectors run side by
    side."""
    comptime V = SIMD[DType.float64, WD]
    comptime BW = COLUMN_VECS * WD
    var nx = len(z)
    var lane = SIMD[DType.int64, WD](0)
    comptime for l in range(WD):
        lane[l] = Int64(l)
    var m = 0
    while m + BW <= n:
        var acc = Array[V, COLUMN_VECS](fill=V(0.0))
        comptime for b in range(COLUMN_VECS):
            acc[b] = start.unsafe_offset(m + b * WD).unsafe_load[width=WD]()
        for x in range(nx):
            var lo = span[x][0]
            var hi = span[x][1]
            if z[x] == 0.0 or hi <= lo or hi <= m or lo >= m + BW:
                continue
            var c = pd(cols[x][]).unsafe_offset(m)
            var zv = V(z[x])
            if lo <= m and m + BW <= hi:
                comptime for b in range(COLUMN_VECS):
                    acc[b] = (
                        c.unsafe_offset(b * WD)
                        .unsafe_load[width=WD]()
                        .fma(zv, acc[b])
                    )
            else:
                # A block at an end of the span keeps the elements outside.
                comptime for b in range(COLUMN_VECS):
                    var i = lane + Int64(m + b * WD)
                    var inside = i.ge(Int64(lo)) & i.lt(Int64(hi))
                    acc[b] = inside.select(
                        c.unsafe_offset(b * WD)
                        .unsafe_load[width=WD]()
                        .fma(zv, acc[b]),
                        acc[b],
                    )
        comptime for b in range(COLUMN_VECS):
            dst.unsafe_offset(m + b * WD).unsafe_store(acc[b])
        m += BW
    # The rest goes column by column, so that its elements do not wait for
    # each other. Each element still takes the columns in their order.
    if dst != start:
        for i in range(m, n):
            dst[unsafe_offset=i] = start[unsafe_offset=i]
    for x in range(nx):
        var lo = max(span[x][0], m)
        var hi = min(span[x][1], n)
        if z[x] != 0.0 and hi > lo:
            axpy(
                hi - lo,
                z[x],
                pd(cols[x][]).unsafe_offset(lo),
                dst.unsafe_offset(lo),
            )


comptime MOVE_LANES = 4


def _span_sums(cols: List[VPtr], span: List[Tuple[Int, Int]]) -> Vec:
    """Each sum adds bin by bin from the first, as one loop per column adds
    it. MOVE_LANES columns go at once, a column in each lane, so that their
    chains of additions run side by side."""
    comptime V = SIMD[DType.float64, MOVE_LANES]
    var n = len(cols)
    var sums = zeros(n)
    for x0 in range(0, n, MOVE_LANES):
        var lo = 0
        var hi = 0
        var los = SIMD[DType.int64, MOVE_LANES](0)
        var his = SIMD[DType.int64, MOVE_LANES](0)
        var ps = Array[FPtr, MOVE_LANES](fill=pd(cols[x0][]))
        comptime for l in range(MOVE_LANES):
            if x0 + l < n and span[x0 + l][1] > span[x0 + l][0]:
                los[l] = Int64(span[x0 + l][0])
                his[l] = Int64(span[x0 + l][1])
                ps[l] = pd(cols[x0 + l][])
                if hi == 0 or span[x0 + l][0] < lo:
                    lo = span[x0 + l][0]
                hi = max(hi, span[x0 + l][1])
        var acc = V(0.0)
        for i in range(lo, hi):
            var v = V(0.0)
            var at = Int64(i)
            var inside = los.le(at) & his.gt(at)
            comptime for l in range(MOVE_LANES):
                if inside[l]:
                    v[l] = ps[l][unsafe_offset=i]
            acc = inside.select(acc + v, acc)
        comptime for l in range(MOVE_LANES):
            if x0 + l < n:
                sums[x0 + l] = acc[l]
    return sums^


struct _MoveColumns(Movable):
    """The tasks build the matrices 1 - W of SimulationManager._solve_moves.
    Each task writes its own columns or matrix, with the operations of one
    loop over them, so the threads do not change the results."""

    var splits: Pointer[List[LossSplit], MutUntrackedOrigin]
    var resp: Pointer[List[Vec], MutUntrackedOrigin]
    var shares: Pointer[List[VPtr], ImmUntrackedOrigin]
    var span: Pointer[List[Tuple[Int, Int]], ImmUntrackedOrigin]
    var lu: Pointer[List[Vec], MutUntrackedOrigin]
    var grid: Vec
    var bins: List[Int]
    var lanes: List[Vec]
    var none: Vec
    var nk: Int
    var nl: Int
    var groups: Int
    var dt: Float64
    var most: Float64

    def __init__(
        out self,
        splits: Pointer[List[LossSplit], MutUntrackedOrigin],
        resp: Pointer[List[Vec], MutUntrackedOrigin],
        shares: Pointer[List[VPtr], ImmUntrackedOrigin],
        span: Pointer[List[Tuple[Int, Int]], ImmUntrackedOrigin],
        lu: Pointer[List[Vec], MutUntrackedOrigin],
        var grid: Vec,
        var bins: List[Int],
        nl: Int,
        dt: Float64,
        most: Float64,
    ):
        self.splits = splits
        self.resp = resp
        self.shares = shares
        self.span = span
        self.lu = lu
        self.grid = grid^
        self.bins = bins^
        self.nk = len(self.bins)
        self.nl = nl
        self.groups = (self.nk + MOVE_LANES - 1) // MOVE_LANES
        self.dt = dt
        self.most = most
        self.none = zeros(nl)
        var tasks = len(lu[]) * self.groups
        self.lanes = List[Vec](capacity=tasks)
        for _ in range(tasks):
            self.lanes.append(zeros(nl * MOVE_LANES))

    def columns(mut self, t: Int):
        var c = t // self.groups
        var x0 = MOVE_LANES * (t % self.groups)
        var nk = self.nk
        var dt = self.dt
        var used = min(MOVE_LANES, nk - x0)
        var n1 = Array[FPtr, MOVE_LANES](fill=pd(self.none))
        var qs = Array[FPtr, MOVE_LANES](fill=pd(self.none))
        var tops = Array[Int, MOVE_LANES](fill=-1)
        for l in range(used):
            n1[l] = pd(self.resp[][c * nk + x0 + l])
            qs[l] = pd(self.shares[][x0 + l][])
            tops[l] = min(max(self.span[][x0 + l][1] - 1, 0), self.nl - 2)
        var lanes = pd(self.lanes[t])
        self.splits[][c].moved_lanes[MOVE_LANES](n1, qs, tops, dt, lanes)
        var M = pd(self.lu[][c])
        for l in range(used):
            var x = x0 + l
            var col = 0.0
            for y in range(nk):
                # W >= 0, except for rounding and for the error of the split
                # in a window of regime 3 (LossSplit.run).
                var m = lanes[unsafe_offset=self.bins[y] * MOVE_LANES + l]
                M[unsafe_offset=y * nk + x] = -max(m, 0.0) / dt
                col -= M[unsafe_offset=y * nk + x]
            # The step of s_x brings in its shares on the grid per unit of
            # z_x and of time. The moves take out at most the part most of
            # them. The error of the split can make the column add up to
            # all of them. Such a column takes the bound instead. So the
            # columns add up to less than 1. Thus 1 - W keeps the dominant
            # diagonal of lu_columns_dominant, and (1 - W)^-1 >= 0 keeps the
            # z of moves D >= 0 at least 0.
            if col > 0.0 and col >= self.grid[x]:
                var f = self.grid[x] * self.most / col
                for y in range(nk):
                    M[unsafe_offset=y * nk + x] *= f
            M[unsafe_offset=x * nk + x] += 1.0


def _column_work(p: Pointer[_MoveColumns, MutUntrackedOrigin], t: Int):
    var nw = len(p[].lu[]) * p[].groups
    if t < nw:
        p[].columns(t)
    else:
        lu_columns_dominant(p[].lu[][t - nw], p[].nk)


struct _MoveRows(Movable):
    """Each task ends SimulationManager._solve_moves for one row, and writes
    only the results of that row."""

    var z: Pointer[List[Vec], MutUntrackedOrigin]
    var lu: Pointer[List[Vec], MutUntrackedOrigin]
    var shares: Pointer[List[VPtr], ImmUntrackedOrigin]
    var span: Pointer[List[Tuple[Int, Int]], ImmUntrackedOrigin]
    var saved: Pointer[List[Vec], ImmUntrackedOrigin]
    var class_of: List[Int]
    var n: List[FPtr]
    var q: List[FPtr]
    var cols: List[List[VPtr]]
    var whole: List[Tuple[Int, Int]]
    var down: Vec
    var below: Vec
    var nk: Int
    var nl: Int
    var dt: Float64

    def __init__(
        out self,
        z: Pointer[List[Vec], MutUntrackedOrigin],
        lu: Pointer[List[Vec], MutUntrackedOrigin],
        resp: Pointer[List[Vec], MutUntrackedOrigin],
        shares: Pointer[List[VPtr], ImmUntrackedOrigin],
        span: Pointer[List[Tuple[Int, Int]], ImmUntrackedOrigin],
        saved: Pointer[List[Vec], ImmUntrackedOrigin],
        var class_of: List[Int],
        nk: Int,
        nl: Int,
        dt: Float64,
        var down: Vec,
    ):
        self.z = z
        self.lu = lu
        self.shares = shares
        self.span = span
        self.saved = saved
        self.below = zeros(len(class_of))
        self.class_of = class_of^
        self.n = List[FPtr]()
        self.q = List[FPtr]()
        self.cols = List[List[VPtr]]()
        self.whole = List[Tuple[Int, Int]](length=nk, fill=(0, nl))
        self.down = down^
        self.nk = nk
        self.nl = nl
        self.dt = dt
        for c in range(len(lu[])):
            var cl = List[VPtr](capacity=nk)
            for x in range(nk):
                cl.append(vp(resp[][c * nk + x]))
            self.cols.append(cl^)

    def row(mut self, r: Int):
        var c = self.class_of[r]
        ref z = self.z[][r]
        lu_solve(self.lu[][c], self.nk, z)
        _sum_columns(self.n[r], self.n[r], self.cols[c], z, self.whole, self.nl)
        _sum_columns(
            self.q[r],
            pd(self.saved[][r]),
            self.shares[],
            z,
            self.span[],
            self.nl,
        )
        var gone = 0.0
        for x in range(self.nk):
            gone += z[x] * self.down[x]
        self.below[r] = gone * self.dt


def _row_work(p: Pointer[_MoveRows, MutUntrackedOrigin], r: Int):
    p[].row(r)


struct _MoveStart(Movable):
    """Each task starts SimulationManager._evolve_moving for one row. It
    writes only the results of that row, whose density and source no other
    row has."""

    var m: Pointer[SimulationManager, MutUntrackedOrigin]
    var rows: Pointer[List[Evolution], ImmUntrackedOrigin]
    var K: Pointer[List[Int], ImmUntrackedOrigin]
    var shares: Pointer[List[VPtr], ImmUntrackedOrigin]
    var span: Pointer[List[Tuple[Int, Int]], ImmUntrackedOrigin]
    var n0: Pointer[List[Vec], MutUntrackedOrigin]
    var saved: Pointer[List[Vec], MutUntrackedOrigin]
    var z: Pointer[List[Vec], MutUntrackedOrigin]
    var source: Bool

    @always_inline
    def __init__(
        out self,
        m: Pointer[SimulationManager, MutUntrackedOrigin],
        rows: Pointer[List[Evolution], ImmUntrackedOrigin],
        K: Pointer[List[Int], ImmUntrackedOrigin],
        shares: Pointer[List[VPtr], ImmUntrackedOrigin],
        span: Pointer[List[Tuple[Int, Int]], ImmUntrackedOrigin],
        n0: Pointer[List[Vec], MutUntrackedOrigin],
        saved: Pointer[List[Vec], MutUntrackedOrigin],
        z: Pointer[List[Vec], MutUntrackedOrigin],
        source: Bool,
    ):
        self.m = m
        self.rows = rows
        self.K = K
        self.shares = shares
        self.span = span
        self.n0 = n0
        self.saved = saved
        self.z = z
        self.source = source

    def row(mut self, r: Int):
        ref M = self.m[]
        ref SC = M.oSlowCompton
        ref row = self.rows[][r]
        ref K = self.K[]
        var nk = len(K)
        var nl = M.dat.nbins_lep
        self.n0[][r] = M.dat.n[row.target].copy()
        self.saved[][r] = M.c[row.q].copy()
        var a = row.a
        var lag = a < len(M.moves_ratio) and len(M.moves_ratio[a]) == nl
        var zr = zeros(nk)
        for x in range(nk):
            var j = SC.j_lo + K[x]
            zr[x] = SC.move_sum[K[x]] * self.n0[][r][j]
            if lag:
                zr[x] *= M.moves_ratio[a][j]
        self.z[][r] = zr^
        if self.source:
            _moves_source(
                self.saved[][r],
                self.z[][r],
                self.shares[],
                self.span[],
                M.c[row.q],
            )


def _start_work(p: Pointer[_MoveStart, MutUntrackedOrigin], r: Int):
    p[].row(r)


struct _TotalRuns(Movable):
    var splits: Pointer[List[LossSplit], MutUntrackedOrigin]
    var split: List[Int]
    var n0: List[VPtr]
    var n1: List[VPtr]
    var q: List[VPtr]
    var moved: List[Vec]
    var dt: Float64
    var nl: Int

    def __init__(
        out self,
        splits: Pointer[List[LossSplit], MutUntrackedOrigin],
        dt: Float64,
        nl: Int,
    ):
        self.splits = splits
        self.split = List[Int]()
        self.n0 = List[VPtr]()
        self.n1 = List[VPtr]()
        self.q = List[VPtr]()
        self.moved = List[Vec]()
        self.dt = dt
        self.nl = nl

    def add(mut self, k: Int, ref n0: Vec, ref n1: Vec, ref q: Vec):
        """The run reads the arrays through pointers, so they must live until
        the tasks end."""
        self.split.append(k)
        self.n0.append(vp(n0))
        self.n1.append(vp(n1))
        self.q.append(vp(q))
        self.moved.append(Vec())

    def run(mut self, t: Int):
        var moved = zeros(self.nl)
        _ = self.splits[][self.split[t]].run[True](
            self.n0[t][], self.n1[t][], self.q[t][], self.dt, self.nl - 2, moved
        )
        self.moved[t] = moved^


def _total_work(p: Pointer[_TotalRuns, MutUntrackedOrigin], t: Int):
    p[].run(t)


# Profiler slots 0-35 are AM3's sub-steps (get_profiled_time_labels). The other
# slots are those of the added processes, in the order of the README table.
comptime T_SLOW_COMPTON = 36
comptime T_PAIR_ANN = 37
comptime T_TRIPLET = 38
comptime T_MAGNETIC_PAIRS = 39
comptime T_DOUBLE_PAIRS = 40
comptime T_GAMMA_GAMMA = 41
comptime T_TARGET_GAS = 42
comptime T_BREMS_EMISSION = 43
comptime T_GAS_ANN = 44
comptime T_GAS_PHOTONS = 45
comptime T_PP_LOW = 46
comptime T_NEUTRON_DECAY = 47
comptime T_KAON_COEFF = 48
comptime T_KAON_EVOLVE = 49
comptime T_KAON_SYN = 50
comptime T_KAON_IC = 51
comptime T_CHARM_COEFF = 52
comptime T_CHARM_EVOLVE = 53
comptime T_CHARM_SYN = 54
comptime T_CHARM_IC = 55
comptime N_TIMING = 56

# The lists of tasks that a step posts (post_tasks) have these places, in the
# order in which the step needs their results. A thread without work takes the
# next task of the first list that has one.
comptime L_KAONS = 0
comptime L_CHARM = 1
comptime L_PIONS = 2
comptime L_GAMMA_GAMMA = 3
comptime L_TRIPLET = 4
comptime L_PAIRS = 5
comptime L_PAIR_ANN = 6
comptime L_BETHE_HEITLER = 7
comptime L_GAS = 8
comptime L_DALITZ = 9
comptime L_NEUTRINOS = 10
comptime L_PHOTONS = 11
comptime L_HAD_PHOTONS = 12
comptime L_FIRST_PHOTONS = 13

# The photons of these pi0 are parts of the sets DALITZ_GG and DALITZ_PP, so
# their numbers follow those of the sets (_hadron_photons).
comptime PI0_HGG = DALITZ_GG + 1
comptime PI0_LPP = DALITZ_GG + 2

comptime G_MAIN = 0
comptime G_NEUTRINOS = 1

# The small lists of a step get this much room when the step makes them. A list
# that grows entry by entry asks for new memory up to six times.
comptime ROOM = 64

# The coefficient blocks of coeff_ids.mojo hold the decay products in the order
# of model/decay_particles.mojo. Calc_C asserts the layout of the blocks.
comptime N_KPROD_HAD = PR_MUMR - PR_PIP + 1
comptime N_KPROD_NU = PR_NUMB - PR_NUE + 1
comptime N_CPROD_NU = CP_NUTB - CP_NUE + 1


struct KernelRows(Movable):
    """The sections and rows of the kernel table of init_kernels follow the
    switch table (print_process_switches). The state is `kept` where
    init_kernels keeps the kernels of an earlier call that are still valid. The
    state is `later` for the kernels that take the magnetic field, which come
    in the first step. A title prints with the first row of its section, so
    that a section without kernels prints nothing."""

    var on: Bool
    var title: String

    def __init__(out self, on: Bool):
        self.on = on
        self.title = String()

    def section(mut self, title: String):
        self.title = title

    def row(
        mut self,
        label: String,
        items: List[String] = [],
        kept: Bool = False,
        state: String = "built",
    ):
        if not self.on:
            return
        if self.title.byte_length() > 0:
            print("  " + self.title)
            self.title = String()
        if kept:
            self.status_row(label, "kept")
        else:
            self.status_row(label, state, items)

    def head(self):
        if self.on:
            print(
                cells(
                    "Kernels",
                    ["state", "holds"],
                    [VALUE_COLUMN, DETAIL_COLUMN],
                )
            )

    def status_row(
        self,
        label: String,
        status: String,
        items: List[String] = [],
        indent: Int = 4,
    ):
        if not self.on:
            return
        var lines = wrap(items, LINE_WIDTH - DETAIL_COLUMN)
        print(
            row(
                label,
                [status, lines[0]],
                [VALUE_COLUMN, DETAIL_COLUMN],
                indent,
            )
        )
        for i in range(1, len(lines)):
            print(cells("", [lines[i]], [DETAIL_COLUMN]))


def _particle_row(
    mut k: KernelRows, label: String, parts: List[Bool], kept: List[Bool]
):
    var names: List[String] = ["photo-pion", "pp", "decay"]
    var held = List[String]()
    var all_kept = True
    for i in range(len(names)):
        if parts[i]:
            held.append(names[i] + (" kept" if kept[i] else ""))
            all_kept = all_kept and kept[i]
    if len(held) == 0:
        return
    if all_kept:
        k.row(label, kept=True)
    else:
        k.row(label, [", ".join(held)])


def _scale_by(mut v: Vec, f: Vec):
    var n = min(len(v), len(f))
    var p = pd(v)
    var q = pd(f)
    var i = 0
    while i + WD <= n:
        var x = p.unsafe_offset(i)
        x.unsafe_store(
            x.unsafe_load[width=WD]()
            * q.unsafe_offset(i).unsafe_load[width=WD]()
        )
        i += WD
    for k in range(i, n):
        p[unsafe_offset=k] *= q[unsafe_offset=k]


def _part_work[
    at: Int
](m: Pointer[SimulationManager, MutUntrackedOrigin], k: Int):
    m[]._part[at](m[].parts[at][k])


def _run_or_post[
    T: AnyType,
    //,
    work: def(Pointer[T, MutUntrackedOrigin], Int) thin -> None,
](post: Bool, at: Int, ref x: T, var ends: List[Int], nthreads: Int):
    var p = (
        Pointer(to=x)
        .unsafe_mut_cast[True]()
        .unsafe_origin_cast[MutUntrackedOrigin]()
    )
    if post:
        post_tasks[work](at, p, ends^)
    else:
        parallel_phases[work](p[], ends, nthreads)


struct GroupState(Movable):
    """The groups of rows of a step share this state
    (SimulationManager._group_jobs). The neutrinos have their own state,
    because they can evolve beside the others."""

    var fresh: List[Int]
    var fresh_nphot: List[Int]
    var seen_target: VecI
    var seen_stamp: Int
    # These lists of _group_jobs keep their memory between the calls.
    var live: List[Bool]
    var lead: List[Int]
    var firsts: List[Int]
    var steps: StepStore

    def __init__(out self):
        self.fresh = List[Int]()
        self.fresh_nphot = List[Int]()
        self.seen_target = VecI()
        self.seen_stamp = 0
        self.live = List[Bool]()
        self.lead = List[Int]()
        self.firsts = List[Int]()
        self.steps = StepStore()


struct SimulationManager(Movable):
    var rp: RunParams
    var dat: AM3Arrays

    var oAcc: Acc
    var oPair: Pair
    var oSyn: Syn
    var oComp: Comp
    var oSynP: SynP
    var oHadIC: HadIC
    var oBH: BetheHeitler
    var oProtonGamma: ProtonGamma
    var oProtonProton: ProtonProton
    var oPionDec: PionDecay
    var oMuonDec: MuonDecay
    var oEscape: Escape
    var oInj: Injection
    var oExtraCool: ExtraCooling
    var oSlowCompton: SlowCompton
    var oPairAnn: PairAnnihilation
    var oGasAnn: GasAnnihilation
    var oPPLow: PPLowEnergy
    var oSlowPions: SlowPionDecays
    var oTPP: TripletPairProduction
    var oMagneticPairs: MagneticPairs
    var oDoublePairs: DoublePairs
    var oGG: GammaGamma
    var oGas: TargetGas
    var oNeutronDec: NeutronDecay
    var oKaonDec: KaonDecay
    var oCharmDec: CharmDecay
    var oBottomDec: BottomDecay
    var oInDec: InjectedDecays

    var estimate_max_energies: Bool
    var process_parse_sed: Bool
    var process_hadronic: Bool
    var process_merge_positrons_into_electrons: Bool
    var process_escape: Bool
    var process_adiabatic_cooling: Bool
    var process_expansion: Bool
    var process_electron_syn: Bool
    var process_electron_syn_emission: Bool
    var process_electron_syn_cooling: Bool
    var process_quantum_syn: Bool
    var process_quantum_syn_cooling: Bool
    var process_ssa: Bool
    var process_proton_syn: Bool
    var process_proton_syn_emission: Bool
    var process_proton_syn_cooling: Bool
    var process_muon_syn: Bool
    var process_muon_syn_emission: Bool
    var process_muon_syn_cooling: Bool
    var process_pion_syn: Bool
    var process_pion_syn_emission: Bool
    var process_pion_syn_cooling: Bool
    var process_electron_compton: Bool
    var process_electron_compton_emission: Bool
    var process_electron_compton_cooling: Bool
    var process_compton_photon_energy_loss: Bool
    var process_proton_compton: Bool
    var process_proton_compton_emission: Bool
    var process_proton_compton_cooling: Bool
    var process_pion_compton: Bool
    var process_pion_compton_emission: Bool
    var process_pion_compton_cooling: Bool
    var process_muon_compton: Bool
    var process_muon_compton_emission: Bool
    var process_muon_compton_cooling: Bool
    var process_pion_decay: Bool
    var process_muon_decay: Bool
    var process_annihilation: Bool
    var process_annihilation_cooling: Bool
    var process_annihilation_emission: Bool
    var process_bethe_heitler: Bool
    var process_bethe_heitler_emission: Bool
    var process_bethe_heitler_cooling: Bool
    var process_photopion: Bool
    var process_photopion_emission: Bool
    var process_photopion_cooling: Bool
    var process_photopion_photon_loss: Bool
    var process_pp: Bool
    var process_pp_emission: Bool
    var process_pp_emission_pi0_into_cascade: Bool
    var process_pp_cooling: Bool
    var process_slow_electron_compton: Bool
    var process_pair_annihilation: Bool
    var process_pair_annihilation_emission: Bool
    var process_pair_annihilation_cooling: Bool
    var process_triplet_pair_production: Bool
    var process_triplet_pair_production_emission: Bool
    var process_triplet_pair_production_cooling: Bool
    var process_magnetic_pair_production: Bool
    var process_double_pair_production: Bool
    var process_muon_pair_production: Bool
    var process_pion_pair_production: Bool
    var process_neutral_pion_pair_production: Bool
    var process_gamma_gamma_hadrons: Bool
    var process_bremsstrahlung: Bool
    var process_bremsstrahlung_emission: Bool
    var process_bremsstrahlung_cooling: Bool
    var process_coulomb_losses: Bool
    var process_gas_annihilation: Bool
    var process_gas_annihilation_emission: Bool
    var process_gas_compton: Bool
    var process_gas_compton_emission: Bool
    var process_gas_pair_production: Bool
    var process_gas_pair_production_emission: Bool
    var process_pp_low_energy: Bool
    var pp_low_live: Bool
    var process_pion_dalitz_decay: Bool
    var process_pp_neutrons: Bool
    var process_neutron_decay: Bool
    var process_kaons: Bool
    var process_kaon_syn: Bool
    var process_kaon_syn_emission: Bool
    var process_kaon_syn_cooling: Bool
    var process_kaon_compton: Bool
    var process_kaon_compton_emission: Bool
    var process_kaon_compton_cooling: Bool
    var process_kaon_decay: Bool
    var process_eta: Bool
    var process_hyperons: Bool
    var process_charm: Bool
    var process_charm_syn: Bool
    var process_charm_syn_emission: Bool
    var process_charm_syn_cooling: Bool
    var process_charm_compton: Bool
    var process_charm_compton_emission: Bool
    var process_charm_compton_cooling: Bool
    var process_charm_decay: Bool
    var process_charm_pp_fractions: Bool
    var process_bottom: Bool
    var verbose: Bool

    var optimize_compton_emission_emin: Int
    var optimize_compton_target_emax: Int
    var optimize_annihilation_pair_emission: Bool
    var optimize_bethe_heitler_incoming_protons_min: Int
    var optimize_bethe_heitler_target_photon_max: Int
    var optimize_photopion_target_photon_max: Int
    var asked_compton_emission_emin: Float64
    var asked_compton_target_emax: Float64
    var asked_bethe_heitler_incoming_protons_min: Float64
    var asked_bethe_heitler_target_photon_max: Float64
    var asked_photopion_target_photon_max: Float64
    var pp_model_charged_pions: Int
    var pp_model_neutral_pions: Int
    var pp_transition_energy_to_delta_approx: Float64
    var step_counter: Int
    var solver_simpleqintegration: Bool
    var solver_threshold_cool_dom: Float64
    var solver_threshold_esc_dom: Float64
    var solver_threshold_matrix: Float64

    var S: List[SolverAlgorithm]

    var c: List[Vec]

    var profile_timing: Bool
    var pg_conv_fresh: Bool
    var kc_idle: Bool
    var kc_zeroed: Bool
    var had_photons: Bool
    var kernels_ready: Bool
    var pair_halves_valid: Bool
    var cold_ele: Float64
    var cold_pos: Float64
    var cold_n0_ele: Vec
    var cold_n0_pos: Vec
    var cold_n0_recoil: Vec
    var cold_rest_rate: Float64
    var moves_ratio: List[Vec]
    var cold_kick_ele: Float64
    var cold_kick_pos: Float64
    var cold_mean: Float64
    # The getters report the photon sinks of the last step, whatever the
    # switches are now (add_slow_photon_loss). So these flags record whether
    # that step added the sink of slow Compton and the sink of the cold e+-
    # (_slow_compton_photon_rates).
    var slow_loss_step: Bool
    var cold_loss_step: Bool
    var keep_ele: Vec
    var keep_pos: Vec
    var components_stale: Bool
    # The solvers (SolverAlgorithm.rates_gen) and the loss arrays that the
    # getters read carry the number of the step that computed them. They take it
    # from gen, which each step and clear_particle_densities raise. So no flag
    # apart from the rates can name the wrong array after a clear or a switch.
    var gen: Int
    var proton_loss_gen: Int
    # This is the pp cooling switch of the last step. With the neutrons.loss
    # of the step, it tells whether the pp collisions of the step turned
    # protons into neutrons (pp_neutrons_made), whatever the switches are now.
    var pp_cooling_step: Bool
    var photon_pg_loss_gen: Int
    var gg_loss_gen: Int
    var qpi0_gg: Vec
    var pchain: List[Bool]
    var pchain_live: List[Bool]
    var gchain: Bool
    var gchain_live: Bool
    var kaons_ev: List[Bool]
    var kaons_live: List[Bool]
    var kchain: List[Bool]
    var kchain_live: List[Bool]
    var dchain: List[Bool]
    var dchain_live: List[Bool]
    var charm_ev: List[Bool]
    var charm_live: List[Bool]
    var ckaons_ev: List[Bool]
    var ckaons_live: List[Bool]
    var cchain: List[Bool]
    var cchain_live: List[Bool]
    # The step evolves kaons or charm hadrons that the user set or injects, or
    # takes the decay products of injected hadrons that decay at once
    # (_find_in_hadrons).
    var kaons_in_ev: Bool
    var charm_in_ev: Bool
    var at_once_in_ev: Bool
    var syn_built: Bool
    var syn_field: Float64
    var syn_qsyn: Bool
    var synp_built: Bool
    var synp_field: Float64
    var synp_kaons: Bool
    var synp_charm: Bool
    var magnetic_pairs_built: Bool
    var magnetic_pairs_field: Float64
    var hadronic_built: Bool
    var ic_built: Bool
    var bh_built: Bool
    var pp_neutrons_at_init: Bool
    var kaons_at_init: Bool
    var eta_at_init: Bool
    var hyperons_at_init: Bool
    var muons_gg_at_init: Bool
    var pions_gg_at_init: Bool
    var neutral_pions_gg_at_init: Bool
    var hadrons_gg_at_init: Bool
    var gas_compton_at_init: Bool
    var grid_gen: Int
    var ic_grid: Int
    var pair_grid: Int
    var pg_grid: Int
    var pp_grid: Int
    var pp_low_grid: Int
    var syn_grid: Int
    var synp_grid: Int
    var bh_grid: Int
    var pidec_grid: Int
    var slow_compton_grid: Int
    var pair_ann_grid: Int
    var tpp_grid: Int
    var magnetic_pairs_grid: Int
    var double_pairs_grid: Int
    var gg_grid: Int
    var gas_grid: Int
    var gas_ann_grid: Int
    var gas_compton_grid: Int
    var gas_pair_grid: Int
    var ndec_grid: Int
    var kdec_grid: Int
    var cdec_grid: Int
    var bdec_grid: Int
    var pp_built_e_trans: Float64
    var pp_built_charged: Int
    var pp_built_neutral: Int
    var pg_built_photon_max: Int
    var bh_built_protons_min: Int
    var bh_built_photon_max: Int
    var ic_built_emin: Int
    var ic_built_photon_max: Int
    var timing: List[Float64]
    var nthreads: Int
    var lanes: Int
    var groups: List[GroupState]
    var cool_ahead: List[Int]
    var had_leads: List[Int]
    var had_leads_gen: Int
    var parts: List[List[Int]]
    var neutrino_error: String
    var pi0_decay: Bool
    var overlap: Bool

    def __init__(out self):
        self.rp = RunParams()
        self.dat = AM3Arrays()
        self.oAcc = Acc()
        self.oPair = Pair(self.rp, self.dat, False)
        self.oSyn = Syn(self.rp, self.dat, False)
        self.oComp = Comp(self.dat, False)
        self.oSynP = SynP(self.rp, self.dat, False)
        self.oHadIC = HadIC(self.dat, False)
        self.oBH = BetheHeitler(self.dat, False)
        self.oProtonGamma = ProtonGamma(
            self.dat, False, short_lived_branches(ProtonGamma.hyperon_species())
        )
        self.oProtonProton = ProtonProton(self.dat, False)
        self.oPionDec = PionDecay(self.dat, False)
        self.oMuonDec = MuonDecay(False)
        self.oEscape = Escape(self.dat, False)
        self.oInj = Injection(self.dat, False)
        self.oExtraCool = ExtraCooling(self.dat)
        self.oSlowCompton = SlowCompton()
        self.oPairAnn = PairAnnihilation(self.dat, False)
        self.oGasAnn = GasAnnihilation(self.dat)
        self.oPPLow = PPLowEnergy()
        self.oSlowPions = SlowPionDecays()
        self.oTPP = TripletPairProduction(self.dat)
        self.oMagneticPairs = MagneticPairs()
        self.oDoublePairs = DoublePairs()
        self.oGG = GammaGamma(self.dat)
        self.oGas = TargetGas(self.dat)
        self.oNeutronDec = NeutronDecay(self.dat, False)
        self.oKaonDec = KaonDecay(False)
        self.oCharmDec = CharmDecay(False)
        self.oBottomDec = BottomDecay(self.dat)
        self.oInDec = InjectedDecays()
        self.nthreads = default_num_threads()
        self.lanes = default_lanes()
        self.groups = List[GroupState]()
        self.groups.append(GroupState())
        self.groups.append(GroupState())
        self.parts = List[List[Int]]()
        for _ in range(N_LISTS):
            self.parts.append(List[Int]())
        self.neutrino_error = String()
        self.pi0_decay = False
        self.overlap = False
        self.cool_ahead = List[Int]()
        self.had_leads = List[Int]()
        self.had_leads_gen = -1
        self.oComp.nthreads = self.nthreads
        self.oSlowCompton.nthreads = self.nthreads
        self.oBH.nthreads = self.nthreads
        self.oSyn.nthreads = self.nthreads
        self.oPair.nthreads = self.nthreads
        self.oProtonProton.nthreads = self.nthreads
        self.oPairAnn.nthreads = self.nthreads
        self.oTPP.nthreads = self.nthreads
        self.oGG.nthreads = self.nthreads
        self.oNeutronDec.nthreads = self.nthreads
        self.oKaonDec.nthreads = self.nthreads
        self.oCharmDec.nthreads = self.nthreads
        self.oBottomDec.nthreads = self.nthreads
        self.oInDec.nthreads = self.nthreads

        self.solver_threshold_matrix = 10.0
        self.solver_threshold_cool_dom = 1e-2
        self.solver_threshold_esc_dom = 1e-2
        self.solver_simpleqintegration = False
        self.estimate_max_energies = False
        self.process_parse_sed = True
        self.process_hadronic = True
        self.process_merge_positrons_into_electrons = False
        self.process_escape = True
        self.process_expansion = False
        self.process_adiabatic_cooling = False
        self.process_electron_syn = True
        self.process_electron_syn_emission = True
        self.process_electron_syn_cooling = True
        self.process_quantum_syn = False
        self.process_quantum_syn_cooling = False
        self.process_proton_syn = True
        self.process_proton_syn_emission = True
        self.process_proton_syn_cooling = True
        self.process_muon_syn = True
        self.process_muon_syn_emission = True
        self.process_muon_syn_cooling = True
        self.process_pion_syn = True
        self.process_pion_syn_emission = True
        self.process_pion_syn_cooling = True
        self.process_ssa = True
        self.process_electron_compton = True
        self.process_electron_compton_emission = True
        self.process_electron_compton_cooling = True
        self.process_compton_photon_energy_loss = True
        self.process_proton_compton = True
        self.process_proton_compton_emission = True
        self.process_proton_compton_cooling = True
        self.process_muon_compton = True
        self.process_muon_compton_emission = True
        self.process_muon_compton_cooling = True
        self.process_pion_compton = True
        self.process_pion_compton_emission = True
        self.process_pion_compton_cooling = True
        self.optimize_compton_emission_emin = 100
        self.optimize_compton_target_emax = 280
        self.process_annihilation = True
        self.process_annihilation_cooling = True
        self.process_annihilation_emission = True
        self.optimize_annihilation_pair_emission = True
        self.process_bethe_heitler = True
        self.process_bethe_heitler_cooling = True
        self.process_bethe_heitler_emission = True
        self.optimize_bethe_heitler_incoming_protons_min = 70
        self.optimize_bethe_heitler_target_photon_max = 280
        self.process_photopion = True
        self.process_photopion_emission = True
        self.process_photopion_cooling = True
        self.process_photopion_photon_loss = True
        self.optimize_photopion_target_photon_max = 280
        self.asked_compton_emission_emin = (
            self.dat.egrid_pho[self.optimize_compton_emission_emin] * MEC2_EV
        )
        self.asked_compton_target_emax = (
            self.dat.egrid_pho[self.optimize_compton_target_emax] * MEC2_EV
        )
        self.asked_bethe_heitler_incoming_protons_min = (
            self.dat.egrid_had[self.optimize_bethe_heitler_incoming_protons_min]
            * 1e9
        )
        self.asked_bethe_heitler_target_photon_max = (
            self.dat.egrid_pho[self.optimize_bethe_heitler_target_photon_max]
            * MEC2_EV
        )
        self.asked_photopion_target_photon_max = (
            self.dat.egrid_pho[self.optimize_photopion_target_photon_max]
            * MEC2_EV
        )
        self.process_pp = True
        self.process_pp_emission = True
        self.process_pp_emission_pi0_into_cascade = False
        self.process_pp_cooling = True
        self.pp_transition_energy_to_delta_approx = 100.0
        self.pp_model_charged_pions = 0
        self.pp_model_neutral_pions = 0
        self.process_pion_decay = True
        self.process_muon_decay = True
        self.process_slow_electron_compton = True
        self.process_pair_annihilation = True
        self.process_pair_annihilation_emission = True
        self.process_pair_annihilation_cooling = True
        self.process_triplet_pair_production = True
        self.process_triplet_pair_production_emission = True
        self.process_triplet_pair_production_cooling = True
        self.process_magnetic_pair_production = True
        self.process_double_pair_production = True
        self.process_muon_pair_production = True
        self.process_pion_pair_production = True
        self.process_neutral_pion_pair_production = True
        self.process_gamma_gamma_hadrons = True
        self.process_bremsstrahlung = True
        self.process_bremsstrahlung_emission = True
        self.process_bremsstrahlung_cooling = True
        self.process_coulomb_losses = True
        self.process_gas_annihilation = True
        self.process_gas_annihilation_emission = True
        self.process_gas_compton = True
        self.process_gas_compton_emission = True
        self.process_gas_pair_production = True
        self.process_gas_pair_production_emission = True
        self.process_pp_low_energy = True
        self.pp_low_live = False
        self.process_pion_dalitz_decay = True
        self.process_pp_neutrons = True
        self.process_neutron_decay = True
        self.process_kaons = True
        self.process_kaon_syn = True
        self.process_kaon_syn_emission = True
        self.process_kaon_syn_cooling = True
        self.process_kaon_compton = True
        self.process_kaon_compton_emission = True
        self.process_kaon_compton_cooling = True
        self.process_kaon_decay = True
        self.process_eta = True
        self.process_hyperons = True
        self.process_charm = True
        self.process_charm_syn = True
        self.process_charm_syn_emission = True
        self.process_charm_syn_cooling = True
        self.process_charm_compton = True
        self.process_charm_compton_emission = True
        self.process_charm_compton_cooling = True
        self.process_charm_decay = True
        self.process_charm_pp_fractions = False
        self.process_bottom = True
        self.verbose = False

        self.c = List[Vec](capacity=C_COUNT)
        for _ in range(C_COUNT):
            self.c.append(Vec())
        self.S = List[SolverAlgorithm]()
        self.step_counter = 0
        self.profile_timing = False
        self.pg_conv_fresh = False
        self.kc_idle = False
        self.kc_zeroed = False
        self.had_photons = False
        self.kernels_ready = False
        self.hadronic_built = False
        self.ic_built = False
        self.bh_built = False
        self.pp_neutrons_at_init = False
        self.kaons_at_init = False
        self.eta_at_init = False
        self.hyperons_at_init = False
        self.muons_gg_at_init = False
        self.pions_gg_at_init = False
        self.neutral_pions_gg_at_init = False
        self.hadrons_gg_at_init = False
        self.gas_compton_at_init = False
        self.grid_gen = 0
        self.ic_grid = -1
        self.pair_grid = -1
        self.pg_grid = -1
        self.pp_grid = -1
        self.pp_low_grid = -1
        self.syn_grid = -1
        self.synp_grid = -1
        self.bh_grid = -1
        self.pidec_grid = -1
        self.slow_compton_grid = -1
        self.pair_ann_grid = -1
        self.tpp_grid = -1
        self.magnetic_pairs_grid = -1
        self.double_pairs_grid = -1
        self.gg_grid = -1
        self.gas_grid = -1
        self.gas_ann_grid = -1
        self.gas_compton_grid = -1
        self.gas_pair_grid = -1
        self.ndec_grid = -1
        self.kdec_grid = -1
        self.cdec_grid = -1
        self.bdec_grid = -1
        self.pp_built_e_trans = 0.0
        self.pp_built_charged = 0
        self.pp_built_neutral = 0
        self.pg_built_photon_max = 0
        self.bh_built_protons_min = 0
        self.bh_built_photon_max = 0
        self.ic_built_emin = 0
        self.ic_built_photon_max = 0
        self.pair_halves_valid = True
        self.cold_ele = 0.0
        self.cold_pos = 0.0
        self.cold_n0_ele = Vec()
        self.cold_n0_pos = Vec()
        self.cold_n0_recoil = Vec()
        self.cold_rest_rate = 0.0
        self.moves_ratio = List[Vec]()
        self.cold_kick_ele = 0.0
        self.cold_kick_pos = 0.0
        self.cold_mean = 0.0
        self.slow_loss_step = False
        self.cold_loss_step = False
        self.keep_ele = Vec()
        self.keep_pos = Vec()
        self.components_stale = False
        self.gen = 0
        self.proton_loss_gen = -1
        self.pp_cooling_step = False
        self.photon_pg_loss_gen = -1
        self.gg_loss_gen = -1
        self.qpi0_gg = Vec()
        self.pchain = [False, False]
        self.pchain_live = [False, False]
        self.gchain = False
        self.gchain_live = False
        self.kaons_ev = [False, False]
        self.kaons_live = [False, False]
        self.kchain = [False, False]
        self.kchain_live = [False, False]
        self.dchain = List[Bool](length=N_CHAINS, fill=False)
        self.dchain_live = List[Bool](length=N_CHAINS, fill=False)
        self.charm_ev = List[Bool](length=N_CHARM_ORIGINS, fill=False)
        self.charm_live = List[Bool](length=N_CHARM_ORIGINS, fill=False)
        self.ckaons_ev = List[Bool](length=N_CHARM_ORIGINS, fill=False)
        self.ckaons_live = List[Bool](length=N_CHARM_ORIGINS, fill=False)
        self.cchain = List[Bool](length=N_CHARM_ORIGINS, fill=False)
        self.cchain_live = List[Bool](length=N_CHARM_ORIGINS, fill=False)
        self.kaons_in_ev = False
        self.charm_in_ev = False
        self.at_once_in_ev = False
        self.syn_built = False
        self.syn_field = 0.0
        self.syn_qsyn = False
        self.synp_built = False
        self.synp_field = 0.0
        self.synp_kaons = False
        self.synp_charm = False
        self.magnetic_pairs_built = False
        self.magnetic_pairs_field = 0.0
        self.timing = zeros(N_TIMING)
        self.Initialize_Solver_Algorithms()
        self.reset_coefficients()  # The getters must work before init_kernels.
        # Their constructors know no grid, and the photon timescale getters
        # read these rates as those of the other photon processes.
        self.oMagneticPairs.clear_internal_arrays(self.dat)
        self.oDoublePairs.clear_internal_arrays(self.dat)

    # --------------------------------------------------------------------------
    def _add(mut self, q: Int, x: VPtr, f: Float64 = 1.0):
        var n = len(self.c[q])
        debug_assert(f == 0.0 or len(x[]) >= n, "_add: too few values")
        add_scaled(pd(self.c[q]), pd(x[]), n, f)

    def _add_all(mut self, q: Int, *src: Int):
        for k in src:
            self._add(q, vp(self.c[k]))

    def _add_densities(
        mut self, all: Int, a: Int, b: Int, fa: Float64 = 1.0, fb: Float64 = 1.0
    ):
        var n = len(self.dat.n[all])
        set_scaled(pd(self.dat.n[all]), pd(self.dat.n[a]), n, fa)
        add_scaled(pd(self.dat.n[all]), pd(self.dat.n[b]), n, fb)

    def _add_had(mut self, q: Int, x: VPtr, f: Float64):
        var n = len(self.c[q])
        debug_assert(f == 0.0 or len(x[]) >= n, "_add_had: too few values")
        self.dat.had2lep.add(pd(self.c[q]), pd(x[]), n, f)

    def _bh_kernel_detail(self) -> List[String]:
        var protons = self.dat.grid_energy(
            self.optimize_bethe_heitler_incoming_protons_min
        )
        var photons = self.dat.egrid_pho[
            self.optimize_bethe_heitler_target_photon_max
        ]
        return [
            "e+- emission",
            "(protons >= " + format_number(protons * 1e9) + " eV,",
            "photons < " + format_number(photons * MEC2_EV) + " eV),",
            "proton loss",
        ]

    def _block_nonzero(self, id0: Int, n: Int) -> Bool:
        for k in range(n):
            if self._nonzero(id0 + k):
                return True
        return False

    def _build_bh_kernels(mut self) raises:
        self.oBH.initialize_kernels(
            self.dat,
            self.optimize_bethe_heitler_incoming_protons_min,
            self.optimize_bethe_heitler_target_photon_max,
        )
        self.bh_built = True
        self.bh_grid = self.grid_gen
        self.bh_built_protons_min = (
            self.optimize_bethe_heitler_incoming_protons_min
        )
        self.bh_built_photon_max = self.optimize_bethe_heitler_target_photon_max

    def _build_pg_kernels(mut self, kaons: Bool, eta: Bool, charm: Bool):
        """The "every n-th target photon" option is unreachable, because the
        optimize_photopion_target_photon_grid switch is a C++ bool."""
        self.oProtonGamma.reinitialize_empty_kernels()
        self.oProtonGamma.initialize_kernels(
            self.dat,
            self.optimize_photopion_target_photon_max,
            kaons,
            eta,
            charm,
            at_once_tables(self.dat, ProtonGamma.at_once_species(eta)),
        )
        self.pg_grid = self.grid_gen
        self.pg_built_photon_max = self.optimize_photopion_target_photon_max

    def _build_pp_kernels(
        mut self,
        neutrons: Bool,
        kaons: Bool,
        eta: Bool,
        hyperons: Bool,
        charm: Bool,
        charm_pp_fractions: Bool,
        bottom: Bool,
    ):
        self.oProtonProton.reinitialize_empty_kernels(self.dat)
        self.oProtonProton.initialize_kernels(
            self.dat,
            self.pp_transition_energy_to_delta_approx,
            self.pp_model_charged_pions,
            self.pp_model_neutral_pions,
            neutrons,
            kaons,
            eta,
            hyperons,
            charm,
            charm_pp_fractions,
            bottom,
            at_once_tables(
                self.dat, ProtonProton.at_once_species(eta, hyperons)
            ),
        )
        self.pp_grid = self.grid_gen
        self.pp_built_e_trans = self.pp_transition_energy_to_delta_approx
        self.pp_built_charged = self.pp_model_charged_pions
        self.pp_built_neutral = self.pp_model_neutral_pions

    def _check_pp_transition_energy(self) raises:
        """The transition energy of the pp delta approximation must lie on the
        hadron grid. Above the top of the grid, AM3 crashes. Without this check,
        the pions get no energy. A negative energy stands for
        PP_E_TRANS_NEGATIVE, which can lie above a small grid. An energy within
        1e-9 of a grid point is that point. The reason is that the value of the
        setter, times 1e-9, can come out an ulp above the top point. NaN also
        fails the check."""
        var etop = self.dat.egrid_had[self.dat.nbins_had - 1]
        var e_trans = self.pp_transition_energy_to_delta_approx
        if e_trans < 0.0:
            e_trans = PP_E_TRANS_NEGATIVE
        if not (e_trans * (1.0 - 1e-9) <= etop):
            raise Error(
                String(
                    "the transition energy of the pp delta approximation (",
                    format_number(e_trans * 1e9, exact=True),
                    " eV) is not a number or lies above the hadron grid",
                    " (top: ",
                    format_number(etop * 1e9, exact=True),
                    " eV): set_pp_transition_energy_to_delta_approx() a lower",
                    " value or update_energy_grid() a larger grid",
                )
            )

    def _coeff_nonzero(self, q: Int) -> Bool:
        return any_nonzero(self.c[q])

    def _empty_arrays(
        mut self, q0: Int, n: Int, rows: Int, mut res: List[FPtr]
    ):
        for q in range(q0, q0 + n):
            resize_zero(self.c[q], rows)
            res.append(pd(self.c[q]))

    def _ic_kernel_detail(self) -> List[String]:
        return [
            "emission: separable,",
            String("table of ", len(self.oComp.K2.near), " values,"),
            String(len(self.oComp.K2.ex_v), " exceptions,"),
            "closed forms to",
            format_number(self.oComp.K2.sep_worst),
        ]

    def _live(self, id: Int, q: Int) -> Bool:
        """The step evolves a component that holds particles or gets some, also
        when its process is off. So the component escapes and cools like the
        total that it is part of. AM3 froze the component while the total
        evolved."""
        return self._nonzero(id) or self._coeff_nonzero(q)

    def _nonzero(self, id: Int) -> Bool:
        return any_nonzero(self.dat.n[id])

    def _particle_rows(
        self,
        mut k: KernelRows,
        pg: Bool,
        pp: Bool,
        pg_kept: Bool,
        pp_kept: Bool,
        decays: List[Bool],
        decays_kept: List[Bool],
    ):
        """The eta and the hyperons decay at once, so the kernels of their
        production hold their decays."""
        _particle_row(
            k,
            "neutrons",
            [False, pp and self.oProtonProton.neutrons.built, decays[0]],
            [pg_kept, pp_kept, decays_kept[0]],
        )
        _particle_row(
            k,
            "kaons",
            [
                pg and self.oProtonGamma.kaons.built,
                pp and self.oProtonProton.kaons.built,
                decays[1],
            ],
            [pg_kept, pp_kept, decays_kept[1]],
        )
        _particle_row(
            k,
            "eta mesons",
            [
                pg and self.oProtonGamma.eta.built,
                pp and self.oProtonProton.eta.built,
                False,
            ],
            [pg_kept, pp_kept, False],
        )
        _particle_row(
            k,
            "hyperons",
            [False, pp and self.oProtonProton.hyperons.built, False],
            [pg_kept, pp_kept, False],
        )
        _particle_row(
            k,
            "charm hadrons",
            [
                pg and self.oProtonGamma.charm.built,
                pp and self.oProtonProton.charm.built,
                decays[2],
            ],
            [pg_kept, pp_kept, decays_kept[2]],
        )
        _particle_row(
            k,
            "bottom hadrons",
            [False, pp and self.oProtonProton.bottom.built, decays[3]],
            [pg_kept, pp_kept, decays_kept[3]],
        )

    def _pg_kernel_detail(self) -> List[String]:
        var photons = self.dat.egrid_pho[
            self.optimize_photopion_target_photon_max
        ]
        return [
            "pions (Hankel form),",
            "target photons < " + format_number(photons * MEC2_EV) + " eV,",
            "nucleon and photon loss",
        ]

    @staticmethod
    def _pp_kernel_detail() -> List[String]:
        return [
            "pions (emission, delta approx.),",
            "direct pi0 -> gamma gamma",
        ]

    def _rate(mut self, q: Int, all: Float64, x: VPtr, f: Float64 = 1.0):
        fill(self.c[q], all)
        self._add(q, x, f)

    def _rebuild_changed_kernels(mut self) raises:
        """A setting that changes after init_kernels acts as one set before it.
        AM3's kernels keep the settings of init_kernels, while the getters
        report the new ones. If the user switches on a process after an
        init_kernels without it, the process makes nothing (inverse Compton,
        Bethe-Heitler, pp, as in AM3). For photo-pion production, evolve_step
        raises instead."""
        var pp = (
            self.process_hadronic
            and self.process_pp
            and self.pp_grid == self.grid_gen
            and (
                self.pp_transition_energy_to_delta_approx
                != self.pp_built_e_trans
                or self.pp_model_charged_pions != self.pp_built_charged
                or self.pp_model_neutral_pions != self.pp_built_neutral
            )
        )
        # The check comes first, so that a bad energy raises before the rebuild
        # of any kernel.
        if pp:
            self._check_pp_transition_energy()
            self._warn_pp_transition_energy()
        var ic = False
        var bh = False
        var pg = False
        # The rebuild makes only the emission kernel, because the photon-loss
        # kernel takes neither limit.
        if (
            self.process_electron_compton
            and self.process_electron_compton_emission
            and self.ic_built
            and (
                self.optimize_compton_emission_emin != self.ic_built_emin
                or self.optimize_compton_target_emax != self.ic_built_photon_max
            )
        ):
            self.oComp.initialize_kernels(
                self.dat,
                False,
                self.optimize_compton_emission_emin,
                self.optimize_compton_target_emax,
            )
            self.ic_built_emin = self.optimize_compton_emission_emin
            self.ic_built_photon_max = self.optimize_compton_target_emax
            ic = True
        if self.process_hadronic:
            # The proton-loss kernel takes neither limit.
            if (
                self.process_bethe_heitler
                and self.process_bethe_heitler_emission
                and self.bh_built
                and (
                    self.optimize_bethe_heitler_incoming_protons_min
                    != self.bh_built_protons_min
                    or self.optimize_bethe_heitler_target_photon_max
                    != self.bh_built_photon_max
                )
            ):
                self._build_bh_kernels()
                bh = True
            if (
                self.process_photopion
                and self.pg_grid == self.grid_gen
                and self.optimize_photopion_target_photon_max
                != self.pg_built_photon_max
            ):
                var kaons = self.oProtonGamma.kaons.built
                var eta = self.oProtonGamma.eta.built
                var charm = self.oProtonGamma.charm.built
                self._build_pg_kernels(kaons, eta, charm)
                pg = True
            if pp:
                var neutrons = self.oProtonProton.neutrons.built
                var kaons = self.oProtonProton.kaons.built
                var eta = self.oProtonProton.eta.built
                var hyperons = self.oProtonProton.hyperons.built
                var charm = self.oProtonProton.charm.built
                var charm_pp_fractions = self.oProtonProton.charm.pp_fractions
                var bottom = self.oProtonProton.bottom.built
                self._build_pp_kernels(
                    neutrons,
                    kaons,
                    eta,
                    hyperons,
                    charm,
                    charm_pp_fractions,
                    bottom,
                )
        if self.verbose and (ic or bh or pg or pp):
            print("Kernels rebuilt for the changed settings")
            var k = KernelRows(True)
            k.section("Inverse Compton")
            if ic:
                k.row("e+-", self._ic_kernel_detail())
            k.section("Hadronic interactions")
            if bh:
                k.row("Bethe-Heitler", self._bh_kernel_detail())
            if pg:
                k.row("photo-pion", self._pg_kernel_detail())
            if pp:
                k.row("pp", self._pp_kernel_detail())
            k.section("Hadrons and muons")
            var none: List[Bool] = [False, False, False, False]
            self._particle_rows(k, pg, pp, False, False, none, none)

    def _reset_coeffs(mut self, begin: Int, end: Int, n: Int):
        for id in range(begin, end):
            resize_zero(self.c[id], n)

    # x is a pointer, as in _add, _rate, _take_had and _add_had. The array can
    # belong to this struct, and a call with `mut self` borrows the struct
    # whole.
    def _take(mut self, q: Int, x: VPtr, f: Float64 = 1.0):
        var n = len(self.c[q])
        debug_assert(f == 0.0 or len(x[]) >= n, "_take: too few values")
        set_scaled(pd(self.c[q]), pd(x[]), n, f)

    def _take_had(mut self, q: Int, x: VPtr, f: Float64):
        var n = len(self.c[q])
        debug_assert(f == 0.0 or len(x[]) >= n, "_take_had: too few values")
        self.dat.had2lep.fill(pd(self.c[q]), pd(x[]), n, f)

    def _warn_gas_annihilation_line(self):
        """The solver keeps the photon bins 0 and 1 empty, so a line in them
        is lost (GasAnnihilation.line_lost). Like the pp warning, it prints
        whatever the verbosity is."""
        if GasAnnihilation.line_lost(self.dat):
            var lines = wrap(
                [
                    "Warning: the photon grid starts above 418 keV,",
                    "so the 511 keV line of gas annihilation falls",
                    "into a bin that the solver keeps empty, and is lost.",
                ],
                LINE_WIDTH,
            )
            for line in lines:
                print(line)

    def _warn_pp_transition_energy(self):
        """As in AM3, the warning prints whatever the verbosity is. It gives
        the energies in eV, because eV is the unit of the setter."""
        if self.pp_transition_energy_to_delta_approx < 0.0:
            var lines = wrap(
                [
                    "Warning: the pp transition energy ("
                    + format_number(
                        self.pp_transition_energy_to_delta_approx * 1e9
                    )
                    + " eV) is below 0:",
                    format_number(PP_E_TRANS_NEGATIVE * 1e9)
                    + " eV is used instead.",
                ],
                LINE_WIDTH,
            )
            for line in lines:
                print(line)

    def clear_am3(mut self):
        if self.verbose:
            print("Sim.Manager: clear_am3")
        self.clear_particle_densities()
        self.reset_coefficients()
        self.ReInit_Physics_Modules()
        self.Initialize_Solver_Algorithms()

    def clear_particle_densities(mut self):
        if self.verbose:
            print("Sim.Manager: clear_particle_densities")
        self.dat.clear_all_particle_arrays()
        # The nucleons of the last step's charm decays are a source of the next
        # step.
        fill_zero(self.c[C_qpro_C])
        fill_zero(self.c[C_qntr_C])
        # The next step makes its pairs from the gamma-gamma photon loss of the
        # last step, before the photon stage computes the loss anew. AM3 bug: a
        # rerun with photons set after the clear made pairs from the rates of
        # the old run.
        fill_zero(self.oPair.afpairG)
        # The pairs of photons in the field take the source and the loss rates
        # of the photons in the last step too.
        fill_zero(self.c[C_qgma])
        fill_zero(self.c[C_agma])
        fill_zero(self.oMagneticPairs.alpha)
        # The clear drops the profiled times of the last run's steps. AM3 keeps
        # them.
        fill_zero(self.timing)
        self.step_counter = 0
        # After the clear, no step is the last. The rates of the step before
        # stay, because the maximum-energy estimates read them.
        self.gen += 1
        self.pair_halves_valid = True
        self.cold_ele = 0.0
        self.cold_pos = 0.0
        self.cold_rest_rate = 0.0
        self.moves_ratio = List[Vec]()
        self.cold_kick_ele = 0.0
        self.cold_kick_pos = 0.0
        self.cold_mean = 0.0
        self.slow_loss_step = False
        self.cold_loss_step = False
        self.components_stale = False
        self.pchain_live = [False, False]
        self.gchain_live = False
        self.kaons_live = [False, False]
        self.kchain_live = [False, False]
        self.dchain_live = List[Bool](length=N_CHAINS, fill=False)
        self.charm_live = List[Bool](length=N_CHARM_ORIGINS, fill=False)
        self.ckaons_live = List[Bool](length=N_CHARM_ORIGINS, fill=False)
        self.cchain_live = List[Bool](length=N_CHARM_ORIGINS, fill=False)
        self.kc_zeroed = False
        # The clear restores the estimated maximum energies of a fresh object.
        # Otherwise, the first step (without an estimate) reports those of the
        # last run.
        var fresh = RunParams()
        self.rp.estimated_electron_emax = fresh.estimated_electron_emax
        self.rp.estimated_proton_emax = fresh.estimated_proton_emax

    def init_kernels(mut self) raises:
        var pp_on = self.process_hadronic and self.process_pp
        if pp_on:
            self._check_pp_transition_energy()
        print("Initializing the am3_mojo kernels")
        if pp_on:
            self._warn_pp_transition_energy()
        if self.process_gas_annihilation:
            self._warn_gas_annihilation_line()
        print()
        self.print_process_switches()
        print()
        self.rp.print_params()
        print()
        var k = KernelRows(self.verbose)
        k.head()
        # The synchrotron kernels take the magnetic field, so the first step
        # builds them.
        k.status_row(
            "Synchrotron", "later", ["at the first step, for its field"], 2
        )

        k.section("Inverse Compton")
        # The e+- inverse-Compton kernels depend on the grid and the two limits,
        # for which _rebuild_changed_kernels rebuilds them. The full gamma-gamma
        # pair kernel depends on the grid alone. So init_kernels keeps them
        # while these are the ones that it built them with, as it keeps the
        # grid-only kernels below. They take most of a re-init, and the full
        # kernel takes the largest part.
        var ic_kept = (
            self.process_electron_compton
            and self.ic_grid == self.grid_gen
            and self.ic_built_emin == self.optimize_compton_emission_emin
            and self.ic_built_photon_max == self.optimize_compton_target_emax
        )
        if not ic_kept:
            self.oComp.reinitialize_empty_kernels()
            self.ic_grid = -1
            if self.process_electron_compton:
                # The C++ "every 2nd grid point" options are unreachable,
                # because the optimize_*_grid switches are C++ bools, that is,
                # step 1.
                self.oComp.initialize_kernels(
                    self.dat,
                    True,
                    self.optimize_compton_emission_emin,
                    self.optimize_compton_target_emax,
                )
                self.ic_grid = self.grid_gen
                self.ic_built_emin = self.optimize_compton_emission_emin
                self.ic_built_photon_max = self.optimize_compton_target_emax
        self.ic_built = self.process_electron_compton
        if self.process_electron_compton:
            k.row("e+-", self._ic_kernel_detail(), kept=ic_kept)
        if self.process_hadronic:
            self.oHadIC.reinitialize_empty_kernels(self.dat)
            # The step tables are cheap, and init_kernels always builds them. So
            # an emission switched on after init_kernels gets the right table.
            self.oHadIC.initialize_kernels(self.dat)
            k.row("protons", ["step-approx. emission"])
            k.row("pions", ["step-approx. emission"])
            k.row("muons", ["step-approx. emission"])
            var made = self.process_photopion or self.process_pp
            var charm = self.process_charm and made
            if charm or (self.process_kaons and made):
                k.row("kaons", ["step-approx. emission"])
            if charm:
                k.row("charm hadrons", ["step-approx. emission"])
        if self.process_electron_compton:
            k.row("photon loss by upscattering", kept=ic_kept)
        if self.process_slow_electron_compton and self.process_electron_compton:
            var kept = (
                self.slow_compton_grid == self.grid_gen
                and self.oSlowCompton.ready(self.dat)
            )
            if not kept:
                self.oSlowCompton.initialize_kernels(self.dat, FIRST_LEPTON_BIN)
                self.slow_compton_grid = self.grid_gen
            k.row(
                "slow e+- (gamma < 10)", self._slow_compton_detail(), kept=kept
            )
        else:
            self.oSlowCompton.free_kernels()
            self.slow_compton_grid = -1

        k.section("Pair production and annihilation")
        # Only the grid enters the kernels of e+e- annihilation, triplet pair
        # production, the photon-photon collisions below, and the neutron, kaon
        # and charm decays. So init_kernels keeps them while the grid is the one
        # that it built them on, as at a re-init after a switch. They take
        # half of a default init_kernels. The condition below ignores the
        # positron merge, because the user can switch off the merge after
        # init_kernels.
        if self.process_pair_annihilation:
            var kept = self.pair_ann_grid == self.grid_gen
            if not kept:
                self.oPairAnn.initialize_kernels(self.dat)
                self.pair_ann_grid = self.grid_gen
            k.row("e+ e- -> gamma gamma", kept=kept)
        else:
            # Otherwise, stale kernels of another grid stay.
            self.oPairAnn.free_kernels()
            self.pair_ann_grid = -1
        if self.process_triplet_pair_production:
            var kept = self.tpp_grid == self.grid_gen
            if not kept:
                self.oTPP.initialize_kernels(self.dat)
                self.tpp_grid = self.grid_gen
            k.row("e gamma -> e e+ e-", kept=kept)
        else:
            self.oTPP.free_kernels()
            self.tpp_grid = -1
        if self.magnetic_pairs_on():
            k.row(
                "gamma B -> e+ e-",
                ["at the first step, for its field"],
                state="later",
            )
        else:
            self.oMagneticPairs.free_kernels()
            self.magnetic_pairs_built = False

        k.section("Photon-photon collisions")
        # A full kernel built at a step after the last init is on its grid too.
        # An init without the full kernel frees it: 81 MiB on the default grid.
        var pair_kept = (
            self.process_annihilation
            and not self.optimize_annihilation_pair_emission
            and self.oPair.full_built
            and self.pair_grid == self.grid_gen
        )
        if not pair_kept:
            self.oPair.reinitialize_empty_kernels()
            if self.process_annihilation:
                self.oPair.initialize_kernels(
                    self.rp, self.dat, self.optimize_annihilation_pair_emission
                )
        self.pair_grid = self.grid_gen
        if self.process_annihilation:
            var detail: List[String] = [
                "photon loss;",
                "e+- by eight-bin approx.",
            ]
            if not self.optimize_annihilation_pair_emission:
                detail = [
                    "photon loss;",
                    "full e+- kernel,",
                    String(self.oPair.full_kernel_size(), " values"),
                ]
            k.row("gamma gamma -> e+ e-", detail, kept=pair_kept)
        if self.process_double_pair_production:
            var kept = self.double_pairs_grid == self.grid_gen
            if not kept:
                self.oDoublePairs.initialize_kernels(self.dat)
                self.double_pairs_grid = self.grid_gen
            k.row("gamma gamma -> 2 e+ 2 e-", kept=kept)
        else:
            self.oDoublePairs.free_kernels()
            self.double_pairs_grid = -1
        if self.process_hadronic:
            var muons = self.process_muon_pair_production
            var pions = self.process_pion_pair_production
            var neutral = self.process_neutral_pion_pair_production
            var hadrons = self.process_gamma_gamma_hadrons
            if muons or pions or neutral or hadrons:
                if self.gg_grid != self.grid_gen:
                    self.oGG.free_kernels()
                    self.gg_grid = self.grid_gen
                var muons_kept = self.oGG.ready(self.dat, GG_MUONS)
                var pions_kept = self.oGG.ready(self.dat, GG_PIONS)
                var neutral_kept = self.oGG.ready(self.dat, GG_NEUTRAL_PIONS)
                var hadrons_kept = self.oGG.ready(self.dat, GG_HADRONS)
                self.oGG.initialize_kernels(
                    self.dat, muons, pions, neutral, hadrons
                )
                if muons:
                    k.row("gamma gamma -> mu+ mu-", kept=muons_kept)
                if pions:
                    k.row("gamma gamma -> pi+ pi-", kept=pions_kept)
                if neutral:
                    k.row("gamma gamma -> pi0 pi0", kept=neutral_kept)
                if hadrons:
                    k.row("gamma gamma -> hadrons", kept=hadrons_kept)
            else:
                self.oGG.free_kernels()
                self.gg_grid = -1

        k.section("Target gas (n_p and n_e)")
        if self.process_bremsstrahlung:
            var kept = self.gas_grid == self.grid_gen
            if not kept:
                self.oGas.initialize_kernels(self.dat)
                self.gas_grid = self.grid_gen
            k.row("bremsstrahlung", kept=kept)
        else:
            self.oGas.free_kernels()
            self.gas_grid = -1
        if self.process_gas_annihilation:
            var kept = self.gas_ann_grid == self.grid_gen
            if not kept:
                self.oGasAnn.initialize_kernels(self.dat)
                self.gas_ann_grid = self.grid_gen
            k.row("positron annihilation", kept=kept)
        else:
            self.oGasAnn.free_kernels()
            self.gas_ann_grid = -1
        # The cold e+- below the grid scatter with the kernel of the gas
        # electrons, so slow Compton needs it too.
        var rest = self._cold_compton_wanted()
        if self.process_gas_compton or rest:
            var kept = self.gas_compton_grid == self.grid_gen
            if not kept:
                self.oGas.initialize_compton_kernels(self.dat, self.nthreads)
                self.gas_compton_grid = self.grid_gen
            if self.process_gas_compton:
                k.row("Compton scattering", kept=kept)
            else:
                k.row("Compton at rest", ["for the cold e+-"], kept=kept)
        else:
            self.oGas.free_compton_kernels()
            self.gas_compton_grid = -1
        if self.process_gas_pair_production:
            var kept = self.gas_pair_grid == self.grid_gen
            if not kept:
                var tsig = self.oTPP.sigma_on_photon_grid(self.dat)
                self.oGas.initialize_pair_kernels(self.dat, tsig, self.nthreads)
                self.gas_pair_grid = self.grid_gen
            k.row("pair production", kept=kept)
        else:
            self.oGas.free_pair_kernels()
            self.gas_pair_grid = -1

        # The pion-decay kernels take the grid alone. The Bethe-Heitler,
        # photo-pion and pp kernels take the grid and the settings that
        # _rebuild_changed_kernels follows. The photo-pion kernels also take the
        # kaon, eta and charm switches. The pp kernels also take the neutron,
        # kaon, eta, hyperon and charm switches. So init_kernels keeps them
        # while these are the ones that it built them with. On the default
        # grid, they take nearly all of a re-init: 75 ms on one thread.
        var bh_kept = (
            self.process_hadronic
            and self.process_bethe_heitler
            and self.bh_built
            and self.bh_grid == self.grid_gen
            and self.bh_built_protons_min
            == self.optimize_bethe_heitler_incoming_protons_min
            and self.bh_built_photon_max
            == self.optimize_bethe_heitler_target_photon_max
        )
        if not bh_kept:
            self.bh_built = False
        if self.process_hadronic:
            k.section("Hadronic interactions")
            if not self.process_bethe_heitler:
                self.oBH.reinitialize_empty_kernels()
            else:
                if not bh_kept:
                    self._build_bh_kernels()
                k.row("Bethe-Heitler", self._bh_kernel_detail(), kept=bh_kept)
            # init_kernels resets the modules to the current grid, so that no
            # kernel of an earlier grid survives. With the process off, the
            # kernels of this grid stay, as in AM3, so that the user can switch
            # on the process again.
            var pg_kept = False
            if self.process_photopion:
                pg_kept = (
                    self.pg_grid == self.grid_gen
                    and self.pg_built_photon_max
                    == self.optimize_photopion_target_photon_max
                    and self.oProtonGamma.kaons.built == self.process_kaons
                    and self.oProtonGamma.eta.built == self.process_eta
                    and self.oProtonGamma.charm.built == self.process_charm
                )
                if pg_kept:
                    # Each step sets them again, as after a rebuild.
                    self.oProtonGamma.set_kaons(False)
                    self.oProtonGamma.set_eta(False)
                    self.oProtonGamma.set_charm(False)
                else:
                    self._build_pg_kernels(
                        self.process_kaons,
                        self.process_eta,
                        self.process_charm,
                    )
                k.row("photo-pion", self._pg_kernel_detail(), kept=pg_kept)
            elif self.pg_grid != self.grid_gen:
                self.oProtonGamma.reinitialize_empty_kernels()
                self.pg_grid = -1
            var pp_kept = False
            if self.process_pp:
                pp_kept = (
                    self.pp_grid == self.grid_gen
                    and self.pp_built_e_trans
                    == self.pp_transition_energy_to_delta_approx
                    and self.pp_built_charged == self.pp_model_charged_pions
                    and self.pp_built_neutral == self.pp_model_neutral_pions
                    and self.oProtonProton.neutrons.built
                    == self.process_pp_neutrons
                    and self.oProtonProton.kaons.built == self.process_kaons
                    and self.oProtonProton.eta.built == self.process_eta
                    and self.oProtonProton.hyperons.built
                    == self.process_hyperons
                    and self.oProtonProton.charm.built == self.process_charm
                    and self.oProtonProton.charm.pp_fractions
                    == self.process_charm_pp_fractions
                    and self.oProtonProton.bottom.built
                    == (self.process_charm and self.process_bottom)
                )
                if pp_kept:
                    # Each step sets them again, as after a rebuild.
                    self.oProtonProton.neutrons.active = False
                    self.oProtonProton.neutrons.loss = False
                    self.oProtonProton.kaons.active = False
                    self.oProtonProton.kaons.loss = False
                    self.oProtonProton.eta.active = False
                    self.oProtonProton.eta.loss = False
                    self.oProtonProton.hyperons.active = False
                    self.oProtonProton.hyperons.loss = False
                    self.oProtonProton.charm.active = False
                    self.oProtonProton.charm.loss = False
                    self.oProtonProton.bottom.active = False
                    self.oProtonProton.bottom.loss = False
                else:
                    self._build_pp_kernels(
                        self.process_pp_neutrons,
                        self.process_kaons,
                        self.process_eta,
                        self.process_hyperons,
                        self.process_charm,
                        self.process_charm_pp_fractions,
                        self.process_charm and self.process_bottom,
                    )
                k.row("pp", self._pp_kernel_detail(), kept=pp_kept)
                if self.process_pp_low_energy:
                    var low_kept = self._pp_low_ready()
                    if not low_kept:
                        self._build_pp_low()
                    k.row(
                        "pp below 11 GeV", self._pp_low_detail(), kept=low_kept
                    )
                else:
                    self.oPPLow.free()
                    self.oSlowPions.free()
            elif self.pp_grid != self.grid_gen:
                self.oProtonProton.reinitialize_empty_kernels(self.dat)
                self.pp_grid = -1

            k.section("Hadrons and muons")
            var pions_kept = self.pidec_grid == self.grid_gen
            if not pions_kept:
                self.oPionDec.initialize_kernels(self.dat)
                self.pidec_grid = self.grid_gen
            k.row(
                "pions",
                [
                    "decays: mu nu,",
                    "gamma gamma,",
                    "e+ e- gamma",
                ],
                kept=pions_kept,
            )
            self.oMuonDec.initialize_kernels(self.dat)
            k.row("muons", ["decay: neutrinos,", "e+-"])
            # The charm decays make kaons, so init_kernels also builds the kaon
            # kernels with charm.
            var decays: List[Bool] = [
                self.process_neutron_decay,
                self.process_kaons or self.process_charm,
                self.process_charm,
                self.process_charm and self.process_bottom,
            ]
            var decays_kept: List[Bool] = [
                self.ndec_grid == self.grid_gen,
                self.kdec_grid == self.grid_gen,
                self.cdec_grid == self.grid_gen,
                self.bdec_grid == self.grid_gen,
            ]
            if not decays[0]:
                self.oNeutronDec.free_kernels()
                self.ndec_grid = -1
            elif not decays_kept[0]:
                self.oNeutronDec.initialize_kernels(self.dat)
                self.ndec_grid = self.grid_gen
            if not decays[1]:
                self.oKaonDec.free_kernels()
                self.kdec_grid = -1
            elif not decays_kept[1]:
                self.oKaonDec.initialize_kernels(self.dat)
                self.kdec_grid = self.grid_gen
            if not decays[2]:
                self.oCharmDec.free_kernels()
                self.cdec_grid = -1
            elif not decays_kept[2]:
                self.oCharmDec.initialize_kernels(self.dat)
                self.cdec_grid = self.grid_gen
            if not decays[3]:
                self.oBottomDec.free_kernels()
                self.bdec_grid = -1
            elif not decays_kept[3]:
                self.oBottomDec.initialize_kernels(self.dat)
                self.bdec_grid = self.grid_gen
            self._particle_rows(
                k,
                self.process_photopion,
                self.process_pp,
                pg_kept,
                pp_kept,
                decays,
                decays_kept,
            )
        # init_kernels ends with clear_am3, as in AM3. Its line closes the
        # table, in place of the lines of clear_am3 and of the four functions
        # that it calls.
        if self.verbose:
            print()
        k.status_row(
            "Reset (clear_am3)",
            "done",
            ["densities, rates, coefficients,", "step counter"],
            0,
        )
        var verbose = self.verbose
        self.verbose = False
        self.clear_am3()
        self.verbose = verbose
        self.kernels_ready = True
        self.hadronic_built = self.process_hadronic
        # Kernels kept from an earlier init on the same grid stay built while
        # these processes are off. So the switch at the last init decides.
        self.pp_neutrons_at_init = self.process_pp_neutrons
        self.kaons_at_init = self.process_kaons
        self.eta_at_init = self.process_eta
        self.hyperons_at_init = self.process_hyperons
        self.muons_gg_at_init = self.process_muon_pair_production
        self.pions_gg_at_init = self.process_pion_pair_production
        self.neutral_pions_gg_at_init = (
            self.process_neutral_pion_pair_production
        )
        self.hadrons_gg_at_init = self.process_gamma_gamma_hadrons
        # init_kernels builds the gas-Compton kernels also for the cold e+-
        # (_cold_compton_wanted), so the kernels alone do not tell whether the
        # process was on.
        self.gas_compton_at_init = self.process_gas_compton

    def print_process_switches(self):
        """The sections go from the particles that the field and the photons
        act on to the hadrons that the collisions make. The rows of the added
        processes are in their one order (tests/unit/test_structure.py tests
        it). Each switch has one cell with True or False, where AM3 prints
        1/0. A dash marks a process that acts but has no switch of its own. A
        blank cell marks a process that does not exist, such as the emission of
        the Coulomb losses.

        The sections are: general switches, synchrotron, inverse Compton, pair
        production and annihilation, photon-photon collisions, the target gas,
        hadronic interactions, and hadrons and muons."""

        @inline(.always)
        def b(x: Bool) -> String:
            return "True" if x else "False"

        def switch_row(
            label: String,
            on: String,
            emission: String = "",
            cooling: String = "",
            note: String = "",
        ):
            print(
                row(
                    label,
                    [on, emission, cooling, note],
                    [
                        VALUE_COLUMN,
                        EMISSION_COLUMN,
                        COOLING_COLUMN,
                        NOTE_COLUMN,
                    ],
                )
            )

        print(
            cells(
                String("Process switches at step ", self.step_counter),
                ["on", "emission", "cooling"],
                [VALUE_COLUMN, EMISSION_COLUMN, COOLING_COLUMN],
            )
        )
        print("  General")
        switch_row("estimate maximum energies", b(self.estimate_max_energies))
        switch_row("parse SED components", b(self.process_parse_sed))
        switch_row(
            "merge e+ into e-", b(self.process_merge_positrons_into_electrons)
        )
        switch_row("escape", b(self.process_escape))
        switch_row("expansion", b(self.process_expansion))
        switch_row("adiabatic cooling", b(self.process_adiabatic_cooling))
        switch_row("hadronic processes", b(self.process_hadronic))
        print("  Synchrotron")
        switch_row(
            "e+-",
            b(self.process_electron_syn),
            b(self.process_electron_syn_emission),
            b(self.process_electron_syn_cooling),
        )
        switch_row(
            "protons",
            b(self.process_proton_syn),
            b(self.process_proton_syn_emission),
            b(self.process_proton_syn_cooling),
        )
        switch_row(
            "pions",
            b(self.process_pion_syn),
            b(self.process_pion_syn_emission),
            b(self.process_pion_syn_cooling),
        )
        switch_row(
            "muons",
            b(self.process_muon_syn),
            b(self.process_muon_syn_emission),
            b(self.process_muon_syn_cooling),
        )
        switch_row(
            "kaons",
            b(self.process_kaon_syn),
            b(self.process_kaon_syn_emission),
            b(self.process_kaon_syn_cooling),
        )
        switch_row(
            "charm hadrons",
            b(self.process_charm_syn),
            b(self.process_charm_syn_emission),
            b(self.process_charm_syn_cooling),
        )
        switch_row("self-absorption", b(self.process_ssa))
        switch_row(
            "quantum regime",
            "",
            b(self.process_quantum_syn),
            b(self.process_quantum_syn_cooling),
            "emission: e+- only",
        )
        print("  Inverse Compton")
        switch_row(
            "e+-",
            b(self.process_electron_compton),
            b(self.process_electron_compton_emission),
            b(self.process_electron_compton_cooling),
        )
        switch_row(
            "protons",
            b(self.process_proton_compton),
            b(self.process_proton_compton_emission),
            b(self.process_proton_compton_cooling),
            "step-approx. emission",
        )
        switch_row(
            "pions",
            b(self.process_pion_compton),
            b(self.process_pion_compton_emission),
            b(self.process_pion_compton_cooling),
            "step-approx. emission",
        )
        switch_row(
            "muons",
            b(self.process_muon_compton),
            b(self.process_muon_compton_emission),
            b(self.process_muon_compton_cooling),
            "step-approx. emission",
        )
        switch_row(
            "kaons",
            b(self.process_kaon_compton),
            b(self.process_kaon_compton_emission),
            b(self.process_kaon_compton_cooling),
            "step-approx. emission",
        )
        switch_row(
            "charm hadrons",
            b(self.process_charm_compton),
            b(self.process_charm_compton_emission),
            b(self.process_charm_compton_cooling),
            "step-approx. emission",
        )
        switch_row(
            "photon loss by upscattering",
            b(self.process_compton_photon_energy_loss),
        )
        switch_row(
            "slow e+- (gamma < 10)",
            b(self.process_slow_electron_compton),
            "-",
            "-",
            "follows e+- Compton",
        )
        print("  Pair production and annihilation")
        switch_row(
            "e+ e- -> gamma gamma",
            b(self.process_pair_annihilation),
            b(self.process_pair_annihilation_emission),
            b(self.process_pair_annihilation_cooling),
        )
        switch_row(
            "e gamma -> e e+ e-",
            b(self.process_triplet_pair_production),
            b(self.process_triplet_pair_production_emission),
            b(self.process_triplet_pair_production_cooling),
        )
        switch_row(
            "gamma B -> e+ e-",
            b(self.process_magnetic_pair_production),
            "-",
            "-",
            "needs quantum regime",
        )
        print("  Photon-photon collisions")
        switch_row(
            "gamma gamma -> e+ e-",
            b(self.process_annihilation),
            b(self.process_annihilation_emission),
            b(self.process_annihilation_cooling),
            "eight-bin kernel" if (
                self.optimize_annihilation_pair_emission
            ) else "full kernel",
        )
        switch_row(
            "gamma gamma -> 2 e+ 2 e-",
            b(self.process_double_pair_production),
            "-",
            "-",
        )
        switch_row(
            "gamma gamma -> mu+ mu-",
            b(self.process_muon_pair_production),
            "-",
            "-",
            "needs hadronic",
        )
        switch_row(
            "gamma gamma -> pi+ pi-",
            b(self.process_pion_pair_production),
            "-",
            "-",
            "needs hadronic",
        )
        switch_row(
            "gamma gamma -> pi0 pi0",
            b(self.process_neutral_pion_pair_production),
            "-",
            "-",
            "needs hadronic",
        )
        switch_row(
            "gamma gamma -> hadrons",
            b(self.process_gamma_gamma_hadrons),
            "-",
            "-",
            "needs hadronic",
        )
        print("  Target gas (n_p and n_e)")
        switch_row(
            "bremsstrahlung",
            b(self.process_bremsstrahlung),
            b(self.process_bremsstrahlung_emission),
            b(self.process_bremsstrahlung_cooling),
        )
        switch_row(
            "Coulomb losses",
            b(self.process_coulomb_losses),
            "",
            "-",
            "e+- and protons",
        )
        switch_row(
            "positron annihilation",
            b(self.process_gas_annihilation),
            b(self.process_gas_annihilation_emission),
            "",
            "e+ on n_e and cold e-",
        )
        switch_row(
            "Compton scattering",
            b(self.process_gas_compton),
            b(self.process_gas_compton_emission),
            "",
            "photons on n_e",
        )
        switch_row(
            "pair production",
            b(self.process_gas_pair_production),
            b(self.process_gas_pair_production_emission),
            "",
            "photons on n_p + n_e",
        )
        print("  Hadronic interactions")
        switch_row(
            "Bethe-Heitler",
            b(self.process_bethe_heitler),
            b(self.process_bethe_heitler_emission),
            b(self.process_bethe_heitler_cooling),
        )
        switch_row(
            "photo-pion",
            b(self.process_photopion),
            b(self.process_photopion_emission),
            b(self.process_photopion_cooling),
            "photon loss: " + b(self.process_photopion_photon_loss),
        )
        switch_row(
            "pp",
            b(self.process_pp),
            b(self.process_pp_emission),
            b(self.process_pp_cooling),
        )
        switch_row(
            "pp pi0 into the cascade",
            b(self.process_pp_emission_pi0_into_cascade),
        )
        switch_row(
            "pp below 11 GeV",
            b(self.process_pp_low_energy),
            note="needs pp emission",
        )
        # One row holds the production and the decay of a particle, because the
        # two are the steps of one chain.
        print(
            cells(
                "  Hadrons and muons",
                ["made", "decay"],
                [VALUE_COLUMN, EMISSION_COLUMN],
            )
        )
        switch_row("pions", "-", b(self.process_pion_decay))
        switch_row(
            "pi0 -> e+ e- gamma",
            "",
            b(self.process_pion_dalitz_decay),
            note="needs pion decay",
        )
        switch_row("muons", "-", b(self.process_muon_decay))
        switch_row(
            "neutrons",
            b(self.process_pp_neutrons),
            b(self.process_neutron_decay),
            note="by pp",
        )
        switch_row(
            "kaons",
            b(self.process_kaons),
            b(self.process_kaon_decay),
            note="by photo-pion and pp",
        )
        switch_row(
            "eta mesons",
            b(self.process_eta),
            "at once",
            note="by photo-pion and pp",
        )
        switch_row(
            "hyperons",
            b(self.process_hyperons),
            "at once",
            note="by pp",
        )
        switch_row(
            "charm hadrons",
            b(self.process_charm),
            b(self.process_charm_decay),
            note="by photo-pion and pp",
        )
        switch_row(
            "charm fractions of pp data",
            b(self.process_charm_pp_fractions),
            note="measured by ALICE",
        )
        switch_row(
            "bottom hadrons",
            b(self.process_bottom),
            "at once",
            note="by pp, needs charm",
        )

    def ReInit_Physics_Modules(mut self):
        if self.verbose:
            print("Sim.Manager: ReInit_Physics_Modules")
        self.oSyn.clear_internal_arrays(self.dat)
        self.oSynP.clear_internal_arrays(self.dat)
        self.oComp.clear_internal_arrays(self.dat)
        self.oHadIC.clear_internal_arrays(self.dat)
        self.oPair.clear_internal_arrays(self.dat)
        self.oBH.clear_internal_arrays(self.dat)
        self.oProtonGamma.clear_internal_arrays(self.dat)
        self.oProtonProton.clear_internal_arrays(self.dat)
        self.oPionDec.clear_internal_arrays(self.dat)
        self.oEscape.clear_internal_arrays(self.dat)
        self.oInj.clear_internal_arrays(self.dat)
        self.oExtraCool.clear_internal_arrays(self.dat)
        self.oSlowCompton.clear_internal_arrays(self.dat)
        self.oPairAnn.clear_internal_arrays(self.dat)
        self.oGasAnn.clear_internal_arrays(self.dat)
        self.oPPLow.clear_products(self.dat)
        self.oSlowPions.clear_products(self.dat)
        self.pp_low_live = False
        self.oTPP.clear_internal_arrays(self.dat)
        self.oMagneticPairs.clear_internal_arrays(self.dat)
        self.oDoublePairs.clear_internal_arrays(self.dat)
        self.oGG.clear_internal_arrays(self.dat)
        self.oGas.clear_internal_arrays(self.dat)
        self.oNeutronDec.clear_internal_arrays(self.dat)
        self.oBottomDec.clear_internal_arrays(self.dat)

    def reset_coefficients(mut self):
        if self.verbose:
            print("Sim.Manager: reset_coefficients")
        self._reset_coeffs(C_HAD_BEGIN, C_HAD_END, self.dat.nbins_had)
        self._reset_coeffs(C_NU_BEGIN, C_NU_END, self.dat.nbins_nu)
        self._reset_coeffs(C_LEP_BEGIN, C_LEP_END, self.dat.nbins_lep)
        self._reset_coeffs(C_PHO_BEGIN, C_PHO_END, self.dat.nbins_pho)
        self._reset_coeffs(C_EXT_HAD_BEGIN, C_EXT_HAD_END, self.dat.nbins_had)
        self._reset_coeffs(C_EXT_NU_BEGIN, C_EXT_NU_END, self.dat.nbins_nu)
        self._reset_coeffs(C_EXT_LEP_BEGIN, C_EXT_LEP_END, self.dat.nbins_lep)
        self._reset_coeffs(C_EXT_PHO_BEGIN, C_EXT_PHO_END, self.dat.nbins_pho)
        resize_zero(self.dat.n[P_photons_on_had_grid], self.dat.nbins_pho)

    def share_out(
        mut self,
        made: List[Int],
        rest: Int,
        old: Vec,
        new: Vec,
        parts: List[Int] = List[Int](),
    ):
        """The step evolves the kaons, the charm hadrons and the nu_tau of each
        origin apart and adds them up. So a total that the user sets must be
        shared out among them. The particles that the origins made stay as they
        are, as AM3's components do, and the array `rest` takes the others. Only
        where the new total holds fewer, the particles of every origin fall by
        one factor, and so do the `parts` of these origins. A bin that keeps
        its total keeps its shares too. So a get/set round trip changes no bit
        of the next step."""
        for i in range(len(new)):
            if new[i] == old[i]:
                continue
            var held = 0.0
            for id in made:
                held += self.dat.n[id][i]
            if new[i] < held:
                for id in made:
                    self.dat.n[id][i] *= new[i] / held
                for id in parts:
                    self.dat.n[id][i] *= new[i] / held
                held = new[i]
            self.dat.n[rest][i] = new[i] - held

    def update_verbosity(mut self, v: Bool):
        if v:
            print("updated verbosity to ", 1 if v else 0, sep="")
        self.verbose = v
        self.oBH.verbose = v
        self.oComp.verbose = v
        self.oEscape.verbose = v
        self.oHadIC.verbose = v
        self.oInj.verbose = v
        self.oMuonDec.verbose = v
        self.oPair.verbose = v
        self.oProtonGamma.verbose = v
        self.oProtonProton.verbose = v
        self.oPionDec.verbose = v
        self.oSyn.verbose = v
        self.oSynP.verbose = v
        self.oPairAnn.verbose = v
        self.oNeutronDec.verbose = v
        self.oKaonDec.verbose = v
        self.oCharmDec.verbose = v
        for i in range(len(self.S)):
            self.S[i].verbose = v

    def zero_components(mut self):
        """The kaons and charm hadrons of each origin, the kaons of the charm
        decays and the nu_tau of the charm decay chains are not components. Nor
        are those that the user set or injects. The step evolves them without
        parse_sed too. Their parts from bottom hadrons are components, as all
        parts are."""
        comptime assert (
            P_neutrons_pp + 1 - P_pion_plus_gg == 2 + 4 + 1
            and P_muon_plus_left_Kpp + 4 - P_pion_plus_Kpg == 2 * (2 + 4)
            and P_muon_plus_left_Lpp + 4 - P_pion_plus_Epg == N_CHAINS * (2 + 4)
            and P_muon_plus_left_Bpp + 4 - P_kaon_plus_Bpp
            == N_KAON + N_CHARM_ORIGINS * (2 + 4)
            and P_neutrino_el_Bpp + 4 - P_neutrino_mu_pidec_pg
            == 3 * 2 + 4 + 1 + 2 * 4 + (N_CHAINS + N_CHARM_ORIGINS) * 4
            and P_neutrino_tau_Cpg == P_neutrino_el_Bpp + 4
            and P_pairs_ndec + 1 - P_pairs_in_ele == 2 * N_PAIR_COMP + 6
            and P_photons_cic + 1 - P_photons_slow_compton
            == P_EXT_PHO_END - P_EXT_PHO_BEGIN
        )
        var first: List[Int] = [
            P_pion_plus_pg,
            P_muon_plus_left_pg,
            P_pion_plus_gg,
            P_pion_plus_Kpg,
            P_pion_plus_Epg,
            P_charm_Bpp,
            P_kaon_plus_Bpp,
            P_neutrino_el_pg,
            P_neutrino_mu_pidec_pg,
            P_neutrino_tau_Bpp,
            P_pairs_in,
            P_pairs_in_ele,
            P_photons_insy,
            P_photons_slow_compton,
        ]
        var last: List[Int] = [
            P_pion_0_pp,
            P_muon_minus_right_pp,
            P_neutrons_pp,
            P_muon_plus_left_Kpp + 3,
            P_muon_plus_left_Lpp + 3,
            P_charm_Bpp + N_CHARM - 1,
            P_muon_plus_left_Bpp + 3,
            P_neutrino_mu_anti_pp,
            P_neutrino_el_Bpp + 3,
            P_neutrino_tau_Bpp + 1,
            P_pairs_pp,
            P_pairs_ndec,
            P_photons_inj,
            P_photons_cic,
        ]
        for r in range(len(first)):
            for id in range(first[r], last[r] + 1):
                fill_zero(self.dat.n[id])
        self.pair_halves_valid = True
        self.pchain_live = [False, False]
        self.gchain_live = False
        self.kchain_live = [False, False]
        self.dchain_live = List[Bool](length=N_CHAINS, fill=False)
        self.cchain_live = List[Bool](length=N_CHARM_ORIGINS, fill=False)
        self.charm_live[O_BPP] = False
        self.ckaons_live[O_BPP] = False
        self.components_stale = False

    # --------------------------------------------------------------------------
    # solver algorithms
    # --------------------------------------------------------------------------
    def _mk(
        self,
        name: String,
        NB: Int,
        PGO: Int,
        XUG: Float64,
        LUC: Float64,
        TUS: Float64,
        HLS: Float64,
        MR: Float64,
    ) -> SolverAlgorithm:
        return SolverAlgorithm(
            name, NB, PGO, self.dat.dlnE, XUG, LUC, TUS, HLS, MR, self.verbose
        )

    def _mk_charm(self, s: Int) -> SolverAlgorithm:
        return self._mk_hadron(charm_name(s), charm_lifetime(s), charm_mass(s))

    def _mk_hadron(
        self, name: String, tau: Float64, mass: Float64
    ) -> SolverAlgorithm:
        var S = self._mk(
            name,
            self.dat.nbins_had,
            -self.dat.ind_min_energy_pho_hadgrid,
            1.0,
            1.0,
            1.0,
            tau,
            mass / MASS_E,
        )
        # The photons on the hadron grid end at the photon grid's top, and the
        # hadron grid can reach higher (50 bins on the default grid). Nothing
        # reads the IC cooling kernel's columns above the photons.
        S.N_PHOT = min(S.N_PHOT, self.dat.nbins_pho_hadgrid)
        return S^

    def _mk_kaon(self, s: Int) -> SolverAlgorithm:
        return self._mk_hadron(kaon_name(s), kaon_lifetime(s), kaon_mass(s))

    def _mk_lepton(self, name: String) -> SolverAlgorithm:
        return self._mk(
            name,
            self.dat.nbins_lep,
            -self.dat.ind_min_energy_pho,
            MASS_E,
            L_SSC,
            T_SSC,
            T_NO_DECAY,
            1.0,
        )

    def _mk_neutrino(self, name: String) -> SolverAlgorithm:
        return self._mk(
            name,
            self.dat.nbins_nu,
            -self.dat.ind_min_energy_pho_hadgrid,
            1.0,
            1.0,
            1.0,
            T_NO_DECAY,
            MASS_NONE / MASS_E,
        )

    def _mk_photon(self, name: String) -> SolverAlgorithm:
        return self._mk(
            name,
            self.dat.nbins_pho,
            0,
            MASS_NONE,
            L_SSC,
            T_SSC,
            T_NO_DECAY,
            1.0,
        )

    def Initialize_Solver_Algorithms(mut self):
        if self.verbose:
            print("Sim.Manager: Initialize_Solver_Algorithms")

        var S = List[SolverAlgorithm](capacity=N_SOLVERS)
        S.append(self._mk_hadron("proton", T_NO_DECAY, MASS_P))
        # The neutron has the PDG 2026 mean life and mass, for the neutron
        # decay. AM3 gives the neutron solver 879.5 s and m_p, with the decay
        # off.
        S.append(self._mk_hadron("neutron", TAU_N, MASS_N))
        var pion_names = List[String]()
        pion_names.append("pion_plus")
        pion_names.append("pion_minus")
        pion_names.append("pgamma_produced_pion_plus")
        pion_names.append("pgamma_produced_pion_minus")
        pion_names.append("pp_produced_pion_plus")
        pion_names.append("pp_produced_pion_minus")
        for k in range(6):
            S.append(self._mk_hadron(pion_names[k], TAU_PI, MASS_PI))
        var mu_names = List[String]()
        for pre in ["", "pgamma_produced_", "pp_produced_"]:
            for n in [
                "muon_plus_left",
                "muon_plus_right",
                "muon_minus_left",
                "muon_minus_right",
            ]:
                mu_names.append(String(pre) + String(n))
        for k in range(12):
            S.append(self._mk_hadron(mu_names[k], TAU_MU, MASS_MU))
        var nu_names = List[String]()
        for pre in ["", "pgamma_produced_", "pp_produced_"]:
            for n in [
                "electron_neutrino",
                "electron_anti_neutrino",
                "muon_neutrino",
                "muon_anti_neutrino",
            ]:
                nu_names.append(String(pre) + String(n))
        for k in range(12):
            S.append(self._mk_neutrino(nu_names[k]))
        var lep_names = List[String]()
        for n in [
            "electron",
            "positron",
            "electron+positron",
            "injected_pairs",
            "photon_annihilated_pairs",
            "bethe_heitler_pairs",
            "pgamma_produced_pairs",
            "pp_produced_pairs",
        ]:
            lep_names.append(String(n))
        for k in range(8):
            S.append(self._mk_lepton(lep_names[k]))
        var g_names = List[String]()
        for n in [
            "photon",
            "photons_without_ext_inj",
            "photon_injected_syn",
            "photon_injected_IC",
            "photon_pair-produced_syn",
            "photon_pair-produced_IC",
            "photon_BH-produced_syn",
            "photon_BH-produced_IC",
            "photon_p-gamma-produced_syn",
            "photon_p-gamma-produced_IC",
            "photon_p-p-produced_sy",
            "photon_p-p-produced_IC",
            "photon_proton_syn",
            "photon_proton_IC",
            "photon_pion_syn",
            "photon_pion_IC",
            "photon_muon_syn",
            "photon_muon_IC",
            "photon_pi0_pg",
            "photon_pi0_pp",
            "photon_injected",
        ]:
            g_names.append(String(n))
        for k in range(21):
            S.append(self._mk_photon(g_names[k]))
        # The species of the added processes follow the order of
        # solver_ids.mojo: hadrons, neutrinos, e+- and photons.
        var gpre = String("gammagamma_produced_")
        var kpre: List[String] = ["pgamma_kaon_decay_", "pp_kaon_decay_"]
        var dpre: List[String] = [
            "pgamma_eta_decay_",
            "pp_eta_decay_",
            "pp_hyperon_decay_",
            "gammagamma_hadrons_",
            "pp_low_energy_",
        ]
        var cpre: List[String] = ["pgamma_charm_decay_", "pp_charm_decay_"]
        for k in range(2):
            S.append(self._mk_hadron(gpre + pion_names[k], TAU_PI, MASS_PI))
        for k in range(4):
            S.append(self._mk_hadron(gpre + mu_names[k], TAU_MU, MASS_MU))
        for s in range(N_KAON):
            S.append(self._mk_kaon(s))
        for s in range(N_KAON):
            S.append(self._mk_kaon(s))
        for o in range(2):
            for k in range(2):
                S.append(
                    self._mk_hadron(kpre[o] + pion_names[k], TAU_PI, MASS_PI)
                )
        for o in range(2):
            for k in range(4):
                S.append(
                    self._mk_hadron(kpre[o] + mu_names[k], TAU_MU, MASS_MU)
                )
        for d in range(N_CHAINS):
            for k in range(2):
                S.append(
                    self._mk_hadron(dpre[d] + pion_names[k], TAU_PI, MASS_PI)
                )
        for d in range(N_CHAINS):
            for k in range(4):
                S.append(
                    self._mk_hadron(dpre[d] + mu_names[k], TAU_MU, MASS_MU)
                )
        for s in range(N_CHARM):
            S.append(self._mk_charm(s))
        for s in range(N_CHARM):
            S.append(self._mk_charm(s))
        for _ in range(2):
            for s in range(N_KAON):
                S.append(self._mk_kaon(s))
        for o in range(2):
            for k in range(2):
                S.append(
                    self._mk_hadron(cpre[o] + pion_names[k], TAU_PI, MASS_PI)
                )
        for o in range(2):
            for k in range(4):
                S.append(
                    self._mk_hadron(cpre[o] + mu_names[k], TAU_MU, MASS_MU)
                )
        var ppre: List[String] = [
            "pgamma_produced_pion_decay_",
            "pp_produced_pion_decay_",
            gpre + "pion_decay_",
        ]
        for o in range(3):
            for k in range(2, 4):
                S.append(self._mk_neutrino(ppre[o] + nu_names[k]))
        for k in range(4):
            S.append(self._mk_neutrino(gpre + nu_names[k]))
        S.append(self._mk_neutrino("neutron_decay_electron_anti_neutrino"))
        for o in range(2):
            for k in range(4):
                S.append(self._mk_neutrino(kpre[o] + nu_names[k]))
        for d in range(N_CHAINS):
            for k in range(4):
                S.append(self._mk_neutrino(dpre[d] + nu_names[k]))
        for o in range(2):
            for k in range(4):
                S.append(self._mk_neutrino(cpre[o] + nu_names[k]))
        var tau_names: List[String] = ["tau_neutrino", "tau_anti_neutrino"]
        for o in range(2):
            for k in range(2):
                S.append(self._mk_neutrino(cpre[o] + tau_names[k]))
        S.append(self._mk_lepton("triplet_produced_pairs"))
        S.append(self._mk_lepton("magnetic-field_produced_pairs"))
        S.append(self._mk_lepton("double_pairs"))
        S.append(self._mk_lepton("target-gas_produced_pairs"))
        S.append(self._mk_lepton("pi0_dalitz_pairs"))
        S.append(self._mk_lepton("neutron_decay_electrons"))
        S.append(self._mk_lepton("gas_compton_recoil_electrons"))
        for n in [
            "photon_slow_compton",
            "photon_pair_annihilation",
            "photon_triplet-produced_syn",
            "photon_triplet-produced_IC",
            "photon_magnetic-field-produced_syn",
            "photon_magnetic-field-produced_IC",
            "photon_double-pairs_syn",
            "photon_double-pairs_IC",
            "photon_pi0_gg",
            "photon_pi0_gg-hadrons",
            "photon_bremsstrahlung",
            "photon_gas_annihilation",
            "photon_gas_compton",
            "photon_target-gas-produced_syn",
            "photon_target-gas-produced_IC",
            "photon_pi0_pp-low-energy",
            "photon_dalitz-pairs_syn",
            "photon_dalitz-pairs_IC",
            "photon_neutron-decay-electrons_syn",
            "photon_neutron-decay-electrons_IC",
            "photon_kaon_syn",
            "photon_kaon_IC",
            "photon_charm_syn",
            "photon_charm_IC",
        ]:
            S.append(self._mk_photon(String(n)))
        comptime assert (
            SA_Pip_gg == 61
            and SA_MpL_gg == 63
            and SA_Kpg == 67
            and SA_Kpp == 71
            and SA_Pip_Kpg == 75
            and SA_Pip_Kpp == 77
            and SA_MpL_Kpg == 79
            and SA_MpL_Kpp == 83
            and SA_Pip_Epg == 87
            and SA_MpL_Epg == SA_Pip_Epg + 2 * N_CHAINS
            and SA_Cpg == SA_MpL_Epg + 4 * N_CHAINS
            and SA_Cpg == 117
            and SA_Cpp == 125
            and SA_K_Cpg == 133
            and SA_K_Cpp == 137
            and SA_Pip_Cpg == 141
            and SA_Pip_Cpp == 143
            and SA_MpL_Cpg == 145
            and SA_MpL_Cpp == 149
            and SA_num_pidec_pg == 153
            and SA_num_pidec_pp == 155
            and SA_num_pidec_gg == 157
            and SA_nue_gg == 159
            and SA_nueA_ndec == 163
            and SA_nue_Kpg == 164
            and SA_nue_Kpp == 168
            and SA_nue_Epg == 172
            and SA_nue_Cpg == SA_nue_Epg + 4 * N_CHAINS
            and SA_nue_Cpg == 192
            and SA_nue_Cpp == 196
            and SA_nutau_Cpg == 200
            and SA_nutau_Cpp == 202
            and SA_eptpp == 204
            and SA_epmag == 205
            and SA_epdbl == 206
            and SA_epgas == 207
            and SA_epdal == 208
            and SA_endec == 209
            and SA_erecoil == 210
            and SA_gslow_compton == 211
            and SA_gpair_ann == 212
            and SA_gtppsy == 213
            and SA_gtppic == 214
            and SA_gmagsy == 215
            and SA_gmagic == 216
            and SA_gdblsy == 217
            and SA_gdblic == 218
            and SA_gpi0_gg == 219
            and SA_gpi0_Hgg == 220
            and SA_gbrems == 221
            and SA_ggas_ann == 222
            and SA_ggas_compton == 223
            and SA_ggassy == 224
            and SA_ggasic == 225
            and SA_gpi0_Lpp == 226
            and SA_gdalsy == 227
            and SA_gdalic == 228
            and SA_gndecsy == 229
            and SA_gndecic == 230
            and SA_gksy == 231
            and SA_gkic == 232
            and SA_gcsy == 233
            and SA_gcic == 234
            and N_SOLVERS == 235
        )
        # The ids above are the indices of S. A name missing from a list shifts
        # the ids after it, and the step then reads past the end of S.
        if len(S) != N_SOLVERS:
            abort(String("Initialize_Solver_Algorithms: ", len(S), " solvers"))
        # The new solvers take the inverse-Compton cooling kernels of the
        # solvers before. The kernels depend only on the grid, the units and the
        # mass (same_ic_kernel). So the step after a clear_am3 does not compute
        # them again. AM3 computes them again, and so does a step on a new grid.
        if len(self.S) == len(S):
            for k in range(len(S)):
                if self.S[k].ic.ready and S[k].same_ic_kernel(self.S[k]):
                    swap(S[k].ic, self.S[k].ic)
        self.S = S^

    # --------------------------------------------------------------------------
    # species evolution
    # --------------------------------------------------------------------------
    def _block_rows(
        self,
        mut rows: List[Evolution],
        variant: Int,
        solver0: Int,
        target0: Int,
        q0: Int,
        a: Int,
        A: Int,
    ):
        var o = 4 * variant
        for k in range(4):
            rows.append(
                Evolution(
                    solver0 + o + k,
                    target0 + o + k,
                    a,
                    A,
                    q0 + o + k,
                    P_photons_on_had_grid,
                )
            )

    def _early_cooling(mut self) raises -> List[CoolJob]:
        """The protons, the hadron-grid leads of the last step (cool_ahead)
        and the e+- lead get their cooling rates together. A lead takes 2 to
        3 us, so a section of their own for the few leads of each group costs
        more than it saves."""
        var cand = List[Int](capacity=ROOM)
        var nphot = List[Int](capacity=ROOM)
        cand.append(SA_proton)
        nphot.append(P_photons_on_had_grid)
        for j in self.cool_ahead:
            cand.append(j)
            nphot.append(P_photons_on_had_grid)
        cand.append(
            SA_ep if self.process_merge_positrons_into_electrons else SA_e
        )
        nphot.append(P_photons)
        var jobs = List[CoolJob](capacity=ROOM)
        for c in range(len(cand)):
            var k = cand[c]
            var known = False
            ref G = self.groups[G_MAIN]
            for f in range(len(G.fresh)):
                if G.fresh_nphot[f] == nphot[c] and self.S[
                    G.fresh[f]
                ].same_cooling(self.S[k]):
                    known = True
                    break
            if known:
                continue
            self.ensure_ic_kernel(k)
            jobs.append(
                CoolJob(
                    Pointer(to=self.S[k]).unsafe_origin_cast[
                        MutUntrackedOrigin
                    ](),
                    vp(self.dat.n[nphot[c]]),
                    self.rp.mag_field,
                )
            )
            self.groups[G_MAIN].fresh.append(k)
            self.groups[G_MAIN].fresh_nphot.append(nphot[c])
        return jobs^

    def _group_jobs(
        mut self,
        rows: List[Evolution],
        skip_empty: Bool,
        mut jobs: List[EvolveJob],
        g: Int,
        nthreads: Int,
    ) raises -> Bool:
        """Cooling rates depend only on the species, the field and the target
        photons, which are all fixed during a step. So solvers with the same
        settings share the rates. With skip_empty, the group leaves out a row
        without particles and without a source, because its step changes
        nothing. Only the getters read the cooling rates of such a row, so the
        code computes the rates when a getter asks for them
        (AM3._current_cooling). In a model without hadrons, these rows otherwise
        take most of the time of the hadron stages."""
        var b = self.rp.mag_field
        var shared = False
        var live = List[Bool]()
        var lead = List[Int]()
        var firsts = List[Int]()
        swap(live, self.groups[g].live)
        swap(lead, self.groups[g].lead)
        swap(firsts, self.groups[g].firsts)
        live.clear()
        live.resize(len(rows), True)
        lead.clear()
        lead.resize(len(rows), -1)
        firsts.clear()
        if skip_empty:
            for r in range(len(rows)):
                live[r] = self._live(rows[r].target, rows[r].q)
        var cjobs = List[CoolJob]()
        if len(self.groups[g].seen_target) != len(self.dat.n):
            self.groups[g].seen_target = zerosi(len(self.dat.n))
        self.groups[g].seen_stamp += 1
        var stamp = self.groups[g].seen_stamp
        for r in range(len(rows)):
            var k = rows[r].solver
            self.S[k].updateDeltaT(self.rp.dt)
            if not live[r]:
                continue
            if self.groups[g].seen_target[rows[r].target] == stamp:
                shared = True
            self.groups[g].seen_target[rows[r].target] = stamp
            var ld = -1
            for f in firsts:
                if rows[f].nphot == rows[r].nphot and self.S[
                    rows[f].solver
                ].same_cooling(self.S[k]):
                    ld = lead[f]
                    break
            if ld < 0:
                firsts.append(r)
                for f in range(len(self.groups[g].fresh)):
                    var j = self.groups[g].fresh[f]
                    if self.groups[g].fresh_nphot[f] == rows[
                        r
                    ].nphot and self.S[j].same_cooling(self.S[k]):
                        ld = j
                        break
                if ld >= 0 and ld != k and self.S[ld].rates_gen != self.gen:
                    # A getter computes the rates anew for a solver that the
                    # step leaves out (AM3._current_cooling). So such a solver
                    # must not hold the rates of others.
                    var old = Pointer(to=self.S[ld]).unsafe_origin_cast[
                        MutUntrackedOrigin
                    ]()
                    self.S[k].swap_cooling(old[])
                    for f in range(len(self.groups[g].fresh)):
                        if self.groups[g].fresh[f] == ld:
                            self.groups[g].fresh[f] = k
                    ld = k
            if ld < 0:
                self.ensure_ic_kernel(k)
                cjobs.append(
                    CoolJob(
                        Pointer(to=self.S[k]).unsafe_origin_cast[
                            MutUntrackedOrigin
                        ](),
                        vp(self.dat.n[rows[r].nphot]),
                        b,
                    )
                )
                ld = k
            lead[r] = ld
        run_cooling(cjobs, nthreads)
        for r in range(len(rows)):
            if not live[r]:
                continue
            var k = rows[r].solver
            if lead[r] == k:
                var seen = False
                for f in range(len(self.groups[g].fresh)):
                    if self.groups[g].fresh[f] == k:
                        seen = True
                if not seen:
                    self.groups[g].fresh.append(k)
                    self.groups[g].fresh_nphot.append(rows[r].nphot)
            else:
                self.S[k].follow_cooling(lead[r])
        for r in range(len(rows)):
            if live[r]:
                self.S[rows[r].solver].rates_gen = self.gen
                if (
                    g == G_MAIN
                    and rows[r].nphot == P_photons_on_had_grid
                    and lead[r] not in self.had_leads
                ):
                    self.had_leads.append(lead[r])
        for r in range(len(rows)):
            if not live[r]:
                continue
            ref R = rows[r]
            jobs.append(
                EvolveJob(
                    Pointer(to=self.S[R.solver]).unsafe_origin_cast[
                        MutUntrackedOrigin
                    ](),
                    Pointer(to=self.S[lead[r]]).unsafe_origin_cast[
                        MutUntrackedOrigin
                    ](),
                    vp(self.c[R.a]),
                    vp(self.c[R.A]),
                    vp(self.c[R.q]),
                    vp(self.dat.n[R.target]),
                )
            )
        swap(live, self.groups[g].live)
        swap(lead, self.groups[g].lead)
        swap(firsts, self.groups[g].firsts)
        return shared

    def _pion_decay_rows(
        self, mut rows: List[Evolution], solver0: Int, target0: Int, q0: Int
    ):
        for k in range(2):
            rows.append(
                Evolution(
                    solver0 + k,
                    target0 + k,
                    C_anu,
                    C_Anu,
                    q0 + k,
                    P_photons_on_had_grid,
                )
            )

    def _pion_rows(
        self,
        mut rows: List[Evolution],
        solver0: Int,
        target0: Int,
        qp: Int,
        qm: Int,
    ):
        rows.append(
            Evolution(
                solver0, target0, C_apip, C_Apip, qp, P_photons_on_had_grid
            )
        )
        rows.append(
            Evolution(
                solver0 + 1,
                target0 + 1,
                C_apim,
                C_Apim,
                qm,
                P_photons_on_had_grid,
            )
        )

    def cooling_solver(self, k: Int) -> Int:
        return self.S[k].cool_from if self.S[k].cool_from >= 0 else k

    def ensure_ic_kernel(mut self, k: Int) raises:
        """IC cooling kernels are identical for solvers with the same grid,
        units and mass."""
        if not self.S[k].process_ic or self.S[k].ic.ready:
            return
        for o in range(len(self.S)):
            if (
                o != k
                and self.S[o].ic.ready
                and self.S[k].same_ic_kernel(self.S[o])
            ):
                self.S[k].ic = self.S[o].ic.copy()
                return
        self.S[k].compute_ic_ker(self.nthreads)

    def evolve_group(
        mut self,
        rows: List[Evolution],
        skip_empty: Bool = False,
        g: Int = G_MAIN,
    ) raises:
        # The neutrinos evolve in a task of a list (_neutrino_part).
        var nt = 1 if g == G_NEUTRINOS and self.overlap else self.nthreads
        var jobs = List[EvolveJob](capacity=len(rows))
        var shared = self._group_jobs(rows, skip_empty, jobs, g, nt)
        run_evolution(jobs, nt, self.groups[g].steps, shared, self.lanes)

    # --------------------------------------------------------------------------
    # evolve one step
    # --------------------------------------------------------------------------
    def _evolve_hadrons(mut self) raises:
        var t0 = self._tic()
        self.Pass_LepG2HadG()
        self._toc(0, t0)
        # One section computes the cooling rates of the leads of the step, which
        # need the photons on the hadron grid. Its time goes to "evolve proton",
        # the first stage that uses them.
        t0 = self._tic()
        var cjobs = self._early_cooling()
        run_cooling(cjobs, self.nthreads)
        self._toc(3, t0)
        t0 = self._tic()
        self.Calc_Coeff_proton_NTR()
        self._toc(1, t0)
        # The neutrons come before the protons, so that their decays feed this
        # step's protons, e- and anti-nu_e. AM3, where the two are independent
        # within a step, evolves the protons first.
        t0 = self._tic()
        self.Pass_Coeff_NTR()
        self._toc(4, t0)
        t0 = self._tic()
        self.Calc_NTR()
        self._toc(5, t0)
        t0 = self._tic()
        self.Calc_NTR_Decay()
        self._toc(T_NEUTRON_DECAY, t0)
        t0 = self._tic()
        self.Pass_Coeff_PRO()
        self._toc(2, t0)
        t0 = self._tic()
        self.Calc_PRO()
        self.oProtonProton.set_beam(self.dat)
        self._toc(3, t0)
        # The kaons and charm hadrons come before the pions, because their
        # decays feed this step's pions, muons and neutrinos. Without any
        # (kc_idle), the stage only sets their products and totals to zero. The
        # step skips it after a step without any (kc_zeroed), and the sums of
        # the later stages leave them out.
        self.kc_idle = not self.in_hadrons_on() and (
            not (
                self.kaons_ev[0]
                or self.kaons_ev[1]
                or self.ckaons_ev[0]
                or self.ckaons_ev[1]
                or self.charm_ev[0]
                or self.charm_ev[1]
                or self.kchain[0]
                or self.kchain[1]
                or self.cchain[0]
                or self.cchain[1]
            )
            or self._kaons_and_charm_empty()
        )
        var kc = not (self.kc_idle and self.kc_zeroed)
        self.kc_zeroed = False
        self.pg_conv_fresh = False
        t0 = self._tic()
        if kc:
            self.Calc_Coeff_K()
        self._toc(T_KAON_COEFF, t0)
        t0 = self._tic()
        if kc:
            self.Calc_Coeff_C()
        self._toc(T_CHARM_COEFF, t0)
        t0 = self._tic()
        self.Calc_Coeff_PI()
        self._toc(6, t0)
        t0 = self._tic()
        self._bethe_heitler_pairs()
        self._toc(15, t0)
        t0 = self._tic()
        if kc:
            self.Calc_K()
        self._toc(T_KAON_EVOLVE, t0)
        t0 = self._tic()
        if kc:
            self.Calc_C()
        self._toc(T_CHARM_EVOLVE, t0)
        self.kc_zeroed = self.kc_idle
        t0 = self._tic()
        self._first_hadron_photons()
        self._toc(18, t0)
        t0 = self._tic()
        self.Pass_Coeff_PI()
        self._toc(7, t0)
        t0 = self._tic()
        self._dalitz_pairs()
        self._toc(16, t0)
        t0 = self._tic()
        self.Calc_PI()
        self._toc(8, t0)
        t0 = self._tic()
        self.Calc_Coeff_MU()
        self._toc(9, t0)
        t0 = self._tic()
        self.Pass_Coeff_MU()
        self._toc(10, t0)
        t0 = self._tic()
        self.Calc_MU()
        self._toc(11, t0)
        self.neutrino_error = String()
        self._hand_out[L_NEUTRINOS]([0])
        if not self.overlap:
            self._raise_neutrino_error()
        t0 = self._tic()
        self._hadron_photons()
        self._toc(18, t0)

    def _evolve_stages(mut self) raises:
        if self.profile_timing:
            # The step zeroes the slots before it times any stage. So a stage
            # that the step skips takes no time, as in a run without it. AM3
            # keeps the time of its last step with it.
            fill_zero(self.timing)
        self._rebuild_changed_kernels()
        self._build_syn_kernels()
        self._build_magnetic_pair_kernels()
        self._sync_decay_sinks()
        self.sync_cooling_switches()
        self._sync_solver_settings()
        var t_slow = self._tic()
        self._slow_compton_cooling()
        self._toc(T_SLOW_COMPTON, t_slow)
        # The e+- step (slot 17) takes these rates and moves, as slot 0 takes
        # _early_cooling. So the stages of the profiler hold the cooling, and
        # slot 36 is a part of slots 17 and 18.
        self._toc(17, t_slow)
        if not self.process_parse_sed:
            self.components_stale = True
        var had = self.process_hadronic
        self.cool_ahead.clear()
        if self.had_leads_gen == self.gen:
            swap(self.cool_ahead, self.had_leads)
        self.had_leads.clear()
        self.gen += 1
        self.had_leads_gen = self.gen
        self.oProtonGamma.set_kaons(had and self.kaons_pg_active())
        # The two-body kaon steps convert the nucleons whether or not the step
        # follows the emission, like the pp loss below. With the emission off,
        # the nucleons lost the conversion.
        self.oProtonGamma.kaons.set_loss(
            had and self.process_photopion and self.kaons_can_act(0)
        )
        self.oProtonProton.neutrons.active = had and self.pp_neutrons_active()
        # As for AM3's pp loss, the protons turn into neutrons whether or not
        # the step follows the emission.
        self.oProtonProton.neutrons.loss = (
            had and self.process_pp and self.pp_neutrons_can_act()
        )
        self.pp_cooling_step = self.process_pp_cooling
        self.oProtonProton.kaons.active = had and self.kaons_pp_active()
        # As for AM3's pions, the protons lose the energy that goes into kaons,
        # whether or not the step follows the emission.
        self.oProtonProton.kaons.loss = (
            had and self.process_pp and self.kaons_can_act(1)
        )
        # The eta of the photo-hadronic interactions take energy that the
        # nucleons do not lose, like the two-body kaons.
        self.oProtonGamma.set_eta(had and self.eta_pg_active())
        self.oProtonProton.eta.active = had and self.eta_pp_active()
        self.oProtonProton.eta.loss = (
            had and self.process_pp and self.eta_can_act(1)
        )
        self.oProtonProton.hyperons.active = had and self.hyperons_pp_active()
        self.oProtonProton.hyperons.loss = (
            had and self.process_pp and self.hyperons_can_act()
        )
        self.oProtonGamma.set_charm(had and self.charm_pg_active())
        self.oProtonProton.charm.active = had and self.charm_pp_active()
        self.oProtonProton.charm.loss = (
            had and self.process_pp and self.charm_can_act(1)
        )
        self.oProtonProton.bottom.active = had and self.bottom_pp_active()
        self.oProtonProton.bottom.loss = (
            had and self.process_pp and self.bottom_can_act()
        )
        self._update_pion_chains(had)
        self._update_gg_chain(had)
        self._update_chains(had)
        self._update_populations(had)
        self._update_kaon_chain()
        self._update_charm_chain(had)
        # The gas rates come before the estimates, which take them, so that a
        # density set between steps acts in this step's estimates.
        var t0: Int
        t0 = self._tic()
        self._target_gas_rates()
        self._toc(T_TARGET_GAS, t0)
        if self.estimate_max_energies and self.step_counter > 0:
            self._inject_to_estimated_energies()
        # Some work does not need the stages before it. The step posts it as
        # early as it can, so that the other threads have work while a stage
        # runs on one.
        if self.process_hadronic:
            # The photon-photon pairs come before the pions and muons that they
            # feed.
            t0 = self._tic()
            self.Calc_GG()
            self._toc(T_GAMMA_GAMMA, t0)
        t0 = self._tic()
        self._early_sources()
        self._toc(15, t0)
        if self.process_hadronic:
            self._evolve_hadrons()
        t0 = self._tic()
        self.Calc_Coeff_Lep()
        self._toc(15, t0)
        t0 = self._tic()
        self.Pass_Coeff_Lep()
        self._toc(16, t0)
        t0 = self._tic()
        self.Calc_Lep()
        self._toc(17, t0)
        t0 = self._tic()
        self.Calc_Coeff_Phot()
        self._toc(18, t0)
        t0 = self._tic()
        self.Pass_Coeff_Phot()
        self._toc(19, t0)
        t0 = self._tic()
        self.Calc_Phot()
        self._toc(20, t0)
        if self.process_hadronic:
            self._finish(L_NEUTRINOS)
            self._raise_neutrino_error()
        self.step_counter += 1

    def _finish(self, at: Int):
        if self.overlap:
            finish_tasks(at)

    def _hand_out[at: Int](mut self, var parts: List[Int]):
        self.parts[at] = parts^
        var ends: List[Int] = [len(self.parts[at])]
        _run_or_post[_part_work[at]](
            self.overlap, at, self, ends^, self.nthreads
        )

    def _inject_to_estimated_energies(mut self):
        """The estimates are energies of the grid. So most steps find those of
        the step before and keep its power laws."""
        self.estimate_maximum_lepton_energy()
        self.estimate_maximum_proton_energy()
        ref rp = self.rp
        if (
            not self.oInj.electron_law
            or rp.powerlaw_injection_electrons_emax
            != rp.estimated_electron_emax
        ):
            rp.powerlaw_injection_electrons_emax = rp.estimated_electron_emax
            self.oInj.Calc_IN_Electron_powerlaw(rp, self.dat)
        if (
            not self.oInj.proton_law
            or rp.powerlaw_injection_protons_emax != rp.estimated_proton_emax
        ):
            rp.powerlaw_injection_protons_emax = rp.estimated_proton_emax
            self.oInj.Calc_IN_Proton_powerlaw(rp, self.dat)

    def _part[at: Int](mut self, part: Int):
        """A part must write only its own arrays, and it must not start a
        section (post_tasks)."""
        comptime if at == L_KAONS:
            self._kaon_part(part)
        elif at == L_CHARM:
            self._charm_part(part)
        elif at == L_PIONS:
            self._pion_part(part)
        elif at == L_GAS:
            self._gas_part(part)
        elif at == L_DALITZ:
            self._dalitz_part(part)
        elif at == L_NEUTRINOS:
            self._neutrino_part()
        else:
            comptime assert (
                at == L_PHOTONS or at == L_HAD_PHOTONS or at == L_FIRST_PHOTONS
            )
            self._photon_part(part)

    def _set_cooling(mut self, k0: Int, n: Int, sy: Bool, qsc: Bool, ic: Bool):
        for k in range(k0, k0 + n):
            self.S[k].process_sy = sy
            self.S[k].process_quantum_syn_cooling = qsc
            self.S[k].process_ic = ic

    def _sync_decay_sinks(mut self):
        """The decay sink of each solver must agree with the decay products of
        the step. The solvers start with every switch off
        (SolverAlgorithm.__init__), so each step sets the sinks, also those
        set before init_kernels. AM3's solvers take the switches at
        init_kernels. So a decay switched off after init_kernels still removed
        the particles, without products. A decay switched on after it made
        products but did not remove the particles. This is an AM3 bug for pion
        and muon decay."""
        var pid = self.process_pion_decay
        var mud = self.process_muon_decay
        var kad = self.kaon_decay_sink()
        var chd = self.charm_decay_sink()
        for k in range(SA_Pip, SA_Pim_pp + 1):
            self.S[k].process_decay = pid
        for k in range(SA_MpL, SA_MmR_pp + 1):
            self.S[k].process_decay = mud
        for k in range(2):
            self.S[SA_Pip_gg + k].process_decay = pid
        for k in range(4):
            self.S[SA_MpL_gg + k].process_decay = mud
        self.S[SA_neutron].process_decay = self.neutron_decay_sink()
        for o in range(2):
            var kpi = SA_Pip_Kpg if o == 0 else SA_Pip_Kpp
            var kmu = SA_MpL_Kpg if o == 0 else SA_MpL_Kpp
            for s in range(N_KAON):
                self.S[kaon_solver(s, o == 1)].process_decay = kad
            for k in range(2):
                self.S[kpi + k].process_decay = pid
            for k in range(4):
                self.S[kmu + k].process_decay = mud
        for k in range(2 * N_CHAINS):
            self.S[SA_Pip_Epg + k].process_decay = pid
        for k in range(4 * N_CHAINS):
            self.S[SA_MpL_Epg + k].process_decay = mud
        for o in range(2):
            var ck = SA_K_Cpg if o == 0 else SA_K_Cpp
            var cpi = SA_Pip_Cpg if o == 0 else SA_Pip_Cpp
            var cmu = SA_MpL_Cpg if o == 0 else SA_MpL_Cpp
            for s in range(N_CHARM):
                self.S[charm_solver(s, o == 1)].process_decay = chd
            for s in range(N_KAON):
                self.S[ck + s].process_decay = kad
            for k in range(2):
                self.S[cpi + k].process_decay = pid
            for k in range(4):
                self.S[cmu + k].process_decay = mud

    def _sync_solver_settings(mut self):
        """The solvers start with AM3's defaults (SolverAlgorithm.__init__), so
        each step sets the regime thresholds and the source integral, also
        those set before init_kernels. AM3's solvers take them when clear_am3
        builds the solvers. So AM3 ignored a setting changed after the build,
        while its getter reported it. This is an AM3 bug."""
        for k in range(len(self.S)):
            self.S[k].threshold_cool_dom = self.solver_threshold_cool_dom
            self.S[k].threshold_esc_dom = self.solver_threshold_esc_dom
            self.S[k].threshold_matrix = self.solver_threshold_matrix
            self.S[k].simpleqintegration = self.solver_simpleqintegration

    @inline(.always)
    def _tic(self) -> Int:
        comptime if COUNTING:
            return counted()
        else:
            return perf_counter_ns() if self.profile_timing else 0

    @inline(.always)
    def _toc(mut self, idx: Int, t0: Int):
        # _toc adds, because the step can time a sub-step in several parts, and
        # threads can run these at once. evolve_step zeroes every slot before
        # the first part.
        if self.profile_timing:
            _ = Atomic[Float64].fetch_add(
                pd(self.timing).unsafe_offset(idx), Float64(self._tic() - t0)
            )

    def Calc_Coeff_proton_NTR(mut self):
        if self.verbose:
            print(" Calculate proton + neutron coefficient")
        self.proton_loss_gen = self.gen
        # The loss rates of a process that is off are zero, because the getters
        # and the proton maximum-energy estimate read them. AM3 kept those of
        # its last step with the process on.
        if self.process_bethe_heitler and self.process_bethe_heitler_cooling:
            self.oBH.Calc_BH_Cool(self.dat)
        else:
            clear(self.oBH.ABHHadP)
        if self.process_photopion and self.process_photopion_cooling:
            # Without nucleons, the reinjection gives zeros.
            self.oProtonGamma.Calc_PG_PhotonConvolution(self.dat)
            self.oProtonGamma.Calc_PG_ProtonNeutronReinj(self.dat)
            self.oProtonGamma.Calc_PG_ProtonNeutronLoss()
        else:
            clear(self.oProtonGamma.pions.afPG_PRO)
            clear(self.oProtonGamma.hyperons.afPG_convP)
            clear(self.oProtonGamma.hyperons.afPG_convN)
        if self.process_pp and self.process_pp_cooling:
            self.oProtonProton.Calc_PP_ProtonLoss(self.rp)
            self.oProtonProton.Calc_PP_NeutronSrc(self.rp, self.dat)
        else:
            clear(self.oProtonProton.APP_PRO)
            self.oProtonProton.neutrons.clear_products(self.dat)
            self.oProtonProton.app_density = self.rp.pp_target_proton_density
            self.oProtonProton.keep_switches(False)

    def Calc_NTR(mut self) raises:
        if self.verbose:
            print(" Calculate neutrons")
        var rows = List[Evolution](capacity=ROOM)
        rows.append(
            Evolution(
                SA_neutron,
                P_neutrons,
                C_antr,
                C_Antr,
                C_qntr,
                P_photons_on_had_grid,
            )
        )
        if self.process_parse_sed:
            rows.append(
                Evolution(
                    SA_neutron,
                    P_neutrons_pp,
                    C_antr,
                    C_Antr,
                    C_qntr_pp,
                    P_photons_on_had_grid,
                )
            )
        self.evolve_group(rows, skip_empty=True)

    def Calc_PRO(mut self) raises:
        if self.verbose:
            print(" Calculate protons")
        var rows = List[Evolution](capacity=ROOM)
        rows.append(
            Evolution(
                SA_proton,
                P_protons,
                C_apro,
                C_Apro,
                C_qpro,
                P_photons_on_had_grid,
            )
        )
        # The protons take their cooling rates also without any protons, because
        # the proton estimate of the next step reads them (_early_cooling).
        self.evolve_group(rows)

    def charm_decay_sink(self) -> Bool:
        return self.process_charm_decay and self.oCharmDec.ready(self.dat)

    def evolve_step(mut self) raises:
        if self.verbose:
            print("evolve for 1 step")
        for g in range(len(self.groups)):
            self.groups[g].fresh.clear()
            self.groups[g].fresh_nphot.clear()
        if not self.kernels_ready:
            raise Error(
                "init_kernels() must be called before evolve_step() (and"
                " again after update_energy_grid())"
            )
        if self.process_hadronic and not self.hadronic_built:
            raise Error(
                "the hadronic processes were switched on after init_kernels():"
                " call init_kernels() again"
            )
        # Without its kernels, photo-pion production does nothing while switched
        # on. AM3 crashes. Inverse Compton, gamma-gamma and Bethe-Heitler pair
        # production and pp collisions without theirs make nothing, as in AM3,
        # and their docstrings say so.
        if (
            self.process_hadronic
            and self.process_photopion
            and self.pg_grid != self.grid_gen
        ):
            raise Error(
                "photo-pion production was switched on after an init_kernels()"
                " without it: call init_kernels() again"
            )
        self._find_in_hadrons()
        # A posted list runs beside the stages that come before its results.
        # With the profiler, its time then goes to their slots. With verbose
        # output, its messages then come between theirs. So the step posts no
        # lists in these two cases.
        comptime assert L_FIRST_PHOTONS == N_LISTS - 1
        self.overlap = (
            not self.verbose
            and not self.profile_timing
            and open_task_lists(self.nthreads)
        )
        try:
            self._evolve_stages()
        finally:
            if self.overlap:
                close_task_lists()
            self.overlap = False

    def kaon_decay_sink(self) -> Bool:
        return self.process_kaon_decay and self.oKaonDec.ready(self.dat)

    def neutron_decay_sink(self) -> Bool:
        return self.process_neutron_decay and self.oNeutronDec.ready(self.dat)

    def Pass_Coeff_NTR(mut self):
        if self.verbose:
            print("Pass neutrons")
        var pgc = fbool(
            self.process_photopion and self.process_photopion_cooling
        )
        var esc = fbool(self.process_escape)
        var exh = fbool(self.process_expansion) * Expansion.afExpHad(self.rp)
        ref pg = self.oProtonGamma
        self._take(C_Antr, vp(self.oExtraCool.AExtraCoolNTR))
        self._rate(C_antr, exh, vp(self.oEscape.afescNTR), esc)
        self._add(C_antr, vp(pg.pions.afPG_PRO), pgc)
        self._add(C_antr, vp(pg.hyperons.afPG_convN), pgc)
        self._take(C_qntr, vp(pg.pions.QPG_NTRGen), pgc)
        self._add(C_qntr, vp(self.oInj.inj_neutron))
        var made = self.pp_neutrons_made()
        self._take(
            C_qntr_pp,
            vp(self.oProtonProton.neutrons.q_neutrons),
            fbool(made),
        )
        if made:
            ref pp = self.oProtonProton
            self._add(C_Antr, vp(pp.APP_PRO))
            self._add(C_Antr, vp(pp.neutrons.gain))
            self._add(C_antr, vp(pp.neutrons.rate))
            self._add(C_qntr, vp(pp.neutrons.q_neutrons))
        self._add_all(C_qntr, C_qntr_C)
        if self.at_once_in_ev:
            self._add(C_qntr, vp(self.oInDec.out[CP_N]))

    def Pass_Coeff_PRO(mut self):
        if self.verbose:
            print("Pass proton coefficient")
        var adi = fbool(self.process_adiabatic_cooling) * Expansion.AAdiHad(
            self.rp
        )
        var bh = fbool(
            self.process_bethe_heitler and self.process_bethe_heitler_cooling
        )
        var ppc = fbool(self.process_pp and self.process_pp_cooling)
        var pgc = fbool(
            self.process_photopion and self.process_photopion_cooling
        )
        var esc = fbool(self.process_escape)
        var exh = fbool(self.process_expansion) * Expansion.afExpHad(self.rp)
        ref pg = self.oProtonGamma
        self._rate(C_Apro, adi, vp(self.oBH.ABHHadP), bh)
        self._add(C_Apro, vp(self.oProtonProton.APP_PRO), ppc)
        self._add(C_Apro, vp(self.oExtraCool.AExtraCoolPRO))
        if self.oGas.n_e > 0.0:
            self._add(C_Apro, vp(self.oGas.acoul_pro), -1.0)
        self._rate(C_apro, exh, vp(self.oEscape.afescPRO), esc)
        self._add(C_apro, vp(pg.pions.afPG_PRO), pgc)
        self._add(C_apro, vp(pg.hyperons.afPG_convP), pgc)
        self._take(C_qpro, vp(pg.pions.QPG_PROGen), pgc)
        self._add(C_qpro, vp(self.oInj.inj_proton))
        if self.pp_neutrons_made():
            ref pp = self.oProtonProton.neutrons
            self._add(C_Apro, vp(pp.gain))
            self._add(C_apro, vp(pp.rate))
            self._add(C_qpro, vp(pp.q_protons))
        if self.neutron_decay_on():
            self._add_all(C_qpro, C_qpro_ndec)
        self._add_all(C_qpro, C_qpro_C)
        if self.at_once_in_ev:
            self._add(C_qpro, vp(self.oInDec.out[CP_P]))

    def Pass_LepG2HadG(mut self):
        if self.verbose:
            print("Pass photons to had. grid")
        self.photons_to_had_grid(pd(self.dat.n[P_photons_on_had_grid]))

    def photons_to_had_grid(mut self, dest: FPtr):
        """The kaon and charm cooling getters map the photons too
        (AM3._current_cooling). The method is mut, because `dest` can point
        into self.dat."""
        self.dat.lep2had.fill(
            dest, pd(self.dat.n[P_photons]), self.dat.nbins_pho, N_SSC
        )

    def sync_cooling_switches(mut self):
        """The solvers start with every switch off (SolverAlgorithm.__init__),
        so each step sets the cooling switches, also those set before
        init_kernels. AM3's solvers take the switches at init_kernels, from
        Initialize_Solver_Algorithms. So a cooling switched off after
        init_kernels still cooled the particles whose emission stopped. A
        cooling switched on after it did not cool them. This is an AM3 bug."""
        var qsc = self.process_quantum_syn_cooling
        var p_sy = self.process_proton_syn and self.process_proton_syn_cooling
        var p_ic = (
            self.process_proton_compton and self.process_proton_compton_cooling
        )
        var pi_sy = self.process_pion_syn and self.process_pion_syn_cooling
        var pi_ic = (
            self.process_pion_compton and self.process_pion_compton_cooling
        )
        var mu_sy = self.process_muon_syn and self.process_muon_syn_cooling
        var mu_ic = (
            self.process_muon_compton and self.process_muon_compton_cooling
        )
        var e_sy = (
            self.process_electron_syn and self.process_electron_syn_cooling
        )
        # Inverse Compton cools the e+- only with the kernels of their emission
        # and photon loss. Otherwise, inverse Compton switched on after an
        # init_kernels without it cools them without photons.
        var e_ic = (
            self.process_electron_compton
            and self.process_electron_compton_cooling
            and self.ic_built
        )
        var k_sy = self.process_kaon_syn and self.process_kaon_syn_cooling
        var k_ic = (
            self.process_kaon_compton and self.process_kaon_compton_cooling
        )
        var c_sy = self.process_charm_syn and self.process_charm_syn_cooling
        var c_ic = (
            self.process_charm_compton and self.process_charm_compton_cooling
        )
        self._set_cooling(SA_proton, 1, p_sy, qsc, p_ic)
        self._set_cooling(SA_Pip, SA_Pim_pp + 1 - SA_Pip, pi_sy, qsc, pi_ic)
        self._set_cooling(SA_MpL, SA_MmR_pp + 1 - SA_MpL, mu_sy, qsc, mu_ic)
        self._set_cooling(SA_e, SA_eppp + 1 - SA_e, e_sy, qsc, e_ic)
        self._set_cooling(SA_eptpp, SA_erecoil + 1 - SA_eptpp, e_sy, qsc, e_ic)
        self._set_cooling(SA_Pip_gg, 2, pi_sy, qsc, pi_ic)
        self._set_cooling(SA_MpL_gg, 4, mu_sy, qsc, mu_ic)
        for o in range(2):
            var kpi = SA_Pip_Kpg if o == 0 else SA_Pip_Kpp
            var kmu = SA_MpL_Kpg if o == 0 else SA_MpL_Kpp
            for s in range(N_KAON):
                var ch = s == KP or s == KM
                self._set_cooling(
                    kaon_solver(s, o == 1),
                    1,
                    k_sy and ch,
                    qsc and ch,
                    k_ic and ch,
                )
            self._set_cooling(kpi, 2, pi_sy, qsc, pi_ic)
            self._set_cooling(kmu, 4, mu_sy, qsc, mu_ic)
        self._set_cooling(SA_Pip_Epg, 2 * N_CHAINS, pi_sy, qsc, pi_ic)
        self._set_cooling(SA_MpL_Epg, 4 * N_CHAINS, mu_sy, qsc, mu_ic)
        for o in range(2):
            var ck = SA_K_Cpg if o == 0 else SA_K_Cpp
            var cpi = SA_Pip_Cpg if o == 0 else SA_Pip_Cpp
            var cmu = SA_MpL_Cpg if o == 0 else SA_MpL_Cpp
            for s in range(N_CHARM):
                var ch = charm_charged(s)
                self._set_cooling(
                    charm_solver(s, o == 1),
                    1,
                    c_sy and ch,
                    qsc and ch,
                    c_ic and ch,
                )
            for s in range(N_KAON):
                var ch = s == KP or s == KM
                self._set_cooling(
                    ck + s, 1, k_sy and ch, qsc and ch, k_ic and ch
                )
            self._set_cooling(cpi, 2, pi_sy, qsc, pi_ic)
            self._set_cooling(cmu, 4, mu_sy, qsc, mu_ic)

    # --------------------------------------------------------------------------
    # neutron decay: n -> p e- anti-nu_e
    # --------------------------------------------------------------------------
    def Calc_NTR_Decay(mut self):
        if self.verbose:
            print(" Calculate neutron decay")
        if self.neutron_decay_on():
            self.oNeutronDec.Calc_NtoX(self.dat, self.S[SA_neutron].alpha_decay)
        else:
            self.oNeutronDec.clear_internal_arrays(self.dat)
        self._take(C_qpro_ndec, vp(self.oNeutronDec.q_p))
        self._take(C_qe_ndec, vp(self.oNeutronDec.q_e), 1.0 / RATE_SSC)
        self._take(C_qnuea_ndec, vp(self.oNeutronDec.q_nu))

    def neutron_decay_on(self) -> Bool:
        """The neutron solver's decay sink needs the product kernels of
        init_kernels (_sync_decay_sinks), and the two must agree."""
        return (
            self.process_hadronic
            and self.S[SA_neutron].process_decay
            and self.oNeutronDec.ready(self.dat)
        )

    def pp_neutrons_active(self) -> Bool:
        return (
            self.pp_neutrons_can_act()
            and self.process_hadronic
            and self.process_pp
            and self.process_pp_emission
        )

    def pp_neutrons_can_act(self) -> Bool:
        return (
            self.process_pp_neutrons
            and self.pp_neutrons_at_init
            and self.oProtonProton.neutrons.built
        )

    def pp_neutrons_made(self) -> Bool:
        """The flags are those of the last step, so a switch acts from the
        next step, also on get_t_neutron_proton_proton."""
        return self.oProtonProton.neutrons.loss and self.pp_cooling_step

    # --------------------------------------------------------------------------
    # pions: pi+, pi-, pi0 (AM3)
    # --------------------------------------------------------------------------
    def _pion_chain_nonzero(self, o: Int) -> Bool:
        var p0 = P_pion_plus_pg if o == 0 else P_pion_plus_pp
        var m0 = P_muon_plus_left_pg if o == 0 else P_muon_plus_left_pp
        var n0 = P_neutrino_el_pg if o == 0 else P_neutrino_el_pp
        var d0 = P_neutrino_mu_pidec_pg if o == 0 else P_neutrino_mu_pidec_pp
        return (
            self._block_nonzero(p0, 2)
            or self._block_nonzero(m0, 4)
            or self._block_nonzero(n0, 4)
            or self._block_nonzero(d0, 2)
        )

    def _pion_part(mut self, part: Int):
        if part == 0:
            self.oProtonGamma.Calc_PG_PionSrc(self.dat)
        elif part == 1:
            self.oProtonGamma.Calc_PG_EtaSrc(self.dat)
        elif part == 2:
            self.oProtonProton.Calc_PP_PionSrc(
                self.rp, self.dat, self.process_pp_emission_pi0_into_cascade
            )
        elif part == 3:
            self.oProtonProton.Calc_PP_EtaSrc(self.rp, self.dat)
        elif part == 4:
            self.oProtonProton.Calc_PP_HyperonSrc(self.rp, self.dat)
        elif part == 5:
            self.oProtonProton.Calc_PP_P2Pi02GG(self.rp, self.dat)
        else:
            self._pp_low_energy_part()

    def _update_pion_chains(mut self, had: Bool):
        """The step evolves the pion, muon and neutrino components of each
        origin's interactions while the interactions make pions, otherwise
        while any are left. So they decay and escape like the totals that
        they are part of. AM3 froze them once the user switched off the
        emission. pchain_live is false where the code knows that the components
        are zero. This spares the scan."""
        for o in range(2):
            var chain = False
            if self.process_parse_sed and had:
                if o == 0:
                    chain = (
                        self.process_photopion
                        and self.process_photopion_emission
                    )
                else:
                    chain = self.process_pp and self.process_pp_emission
                if not chain and self.pchain_live[o]:
                    chain = self._pion_chain_nonzero(o)
                self.pchain_live[o] = chain
            self.pchain[o] = chain

    def Calc_Coeff_PI(mut self):
        """Without nucleons, the products are the zeros that the interactions
        give for none, and the stage does not compute them. Otherwise, such
        stages of empty parents take much of a step of a model without
        hadrons."""
        if self.verbose:
            print(" Calculate pion coefficient")
        var protons = self._nonzero(P_protons)
        var pg = False
        var pp = False
        if self.process_photopion and self.process_photopion_emission:
            if not (protons or self._nonzero(P_neutrons)):
                fill_zero(self.oProtonGamma.pions.qpi0)
                fill_zero(self.oProtonGamma.pions.qpip)
                fill_zero(self.oProtonGamma.pions.qpim)
                self.oProtonGamma.clear_eta_products(self.dat)
            else:
                self._photon_convolution()
                pg = True
        if self.process_pp and self.process_pp_emission:
            if not self._pp_beam():
                fill_zero(self.oProtonProton.pions.qpip)
                fill_zero(self.oProtonProton.pions.qpim)
                fill_zero(self.oProtonProton.pions.qpi0)
                self.oProtonProton.clear_eta_products(self.dat)
                self.oProtonProton.clear_hyperon_products(self.dat)
                self.oProtonProton.photons.clear_products(self.dat)
            else:
                pp = True
        # Each part writes only the products of its own interaction and hadron.
        # The longest come first. The eta and the hyperons decay at once, so
        # this stage also makes their pions and photons.
        var parts = List[Int](capacity=ROOM)
        if pg:
            parts.append(0)
        if pp:
            parts.append(3)
        if pg:
            parts.append(1)
        if pp:
            parts.append(4)
            parts.append(2)
            if self._direct_pp_photons():
                parts.append(5)
        # Part 6 makes the products of the protons below the hole of AM3's pp
        # pions (P13). It writes only oPPLow and oSlowPions.
        var low = pp and self.process_pp_low_energy and self._pp_kernels_built()
        if low and not self._pp_low_ready():
            self._build_pp_low()
        if low:
            parts.append(6)
        elif self.pp_low_live:
            self.oPPLow.clear_products(self.dat)
            self.oSlowPions.clear_products(self.dat)
        self.pp_low_live = low
        self._hand_out[L_PIONS](parts^)

    def Calc_PI(mut self) raises:
        if self.verbose:
            print(" Calculate pions")
        # AM3 evolves all pion components with the pi+ solver. The identical
        # pi- and component solvers give the same result, in parallel.
        comptime assert (
            SA_Pim == SA_Pip + 1
            and SA_Pim_pg == SA_Pip_pg + 1
            and SA_Pim_pp == SA_Pip_pp + 1
            and P_pion_minus == P_pion_plus + 1
            and P_pion_minus_pg == P_pion_plus_pg + 1
            and P_pion_minus_pp == P_pion_plus_pp + 1
            and P_pion_minus_Kpg == P_pion_plus_Kpg + 1
            and P_pion_minus_Kpp == P_pion_plus_Kpp + 1
        )
        var rows = List[Evolution](capacity=ROOM)
        self._pion_rows(rows, SA_Pip, P_pion_plus, C_qpip, C_qpim)
        if self.pchain[0]:
            self._pion_rows(
                rows, SA_Pip_pg, P_pion_plus_pg, C_qpip_pg, C_qpim_pg
            )
        if self.pchain[1]:
            self._pion_rows(
                rows, SA_Pip_pp, P_pion_plus_pp, C_qpip_pp, C_qpim_pp
            )
        if self.gchain:
            self._pion_rows(
                rows, SA_Pip_gg, P_pion_plus_gg, C_qpi_gg, C_qpi_gg + 1
            )
        for o in range(2):
            if self.kaon_chain_evolved(o):
                self._pion_rows(
                    rows,
                    SA_Pip_Kpg if o == 0 else SA_Pip_Kpp,
                    P_pion_plus_Kpg if o == 0 else P_pion_plus_Kpp,
                    C_qpip_Kpg if o == 0 else C_qpip_Kpp,
                    C_qpim_Kpg if o == 0 else C_qpim_Kpp,
                )
        for d in range(N_CHAINS):
            if self.dchain[d]:
                var q0 = C_qpi_Epg + 2 * d
                self._pion_rows(
                    rows,
                    SA_Pip_Epg + 2 * d,
                    P_pion_plus_Epg + 2 * d,
                    q0,
                    q0 + 1,
                )
        for o in range(N_CHARM_ORIGINS):
            if self.charm_chain_evolved(o):
                var q0 = C_qpi_Cpg + 2 * o
                self._pion_rows(
                    rows,
                    SA_Pip_Cpg if o == 0 else SA_Pip_Cpp,
                    P_pion_plus_Cpg + 2 * o,
                    q0,
                    q0 + 1,
                )
        self.evolve_group(rows, skip_empty=True)

    def Pass_Coeff_PI(mut self):
        if self.verbose:
            print("Pass pion coefficient")
        self._finish(L_PIONS)
        self._finish(L_GAMMA_GAMMA)
        var adi = fbool(self.process_adiabatic_cooling) * Expansion.AAdiHad(
            self.rp
        )
        var esc = fbool(self.process_escape)
        var exh = fbool(self.process_expansion) * Expansion.afExpHad(self.rp)
        var pge = fbool(
            self.process_photopion and self.process_photopion_emission
        )
        var ppe = fbool(self.process_pp and self.process_pp_emission)
        var ppe0 = fbool(
            self.process_pp
            and self.process_pp_emission
            and self.process_pp_emission_pi0_into_cascade
        )
        # The sources of the chains below rely on this order: _Epg, _Epp, _Ypp.
        comptime assert D_EPG == 0 and D_EPP == 1 and D_YPP == 2
        comptime q_hgg = C_qpi_Epg + 2 * D_HGG
        comptime q_lpp = C_qpi_Epg + 2 * D_LPP
        ref pg = self.oProtonGamma
        ref pp = self.oProtonProton
        var gg = fbool(self.pions_gg_active())
        var hadrons = self.hadrons_gg_active()
        for k in range(2):
            self._take(C_qpi_gg + k, vp(self.oGG.pions.q), gg)
            self._take(q_hgg + k, vp(self.oGG.hadrons.q), fbool(hadrons))
            if hadrons:
                self._add(C_qpi_gg + k, vp(self.oGG.hadrons.q))
        for A in [C_Apip, C_Apim]:
            self._rate(A, adi, vp(self.oExtraCool.AExtraCoolPipm))
        for a in [C_apip, C_apim]:
            self._rate(a, exh, vp(self.oEscape.afescPipm), esc)
        self._take(C_qpip_pg, vp(pg.pions.qpip), pge)
        self._take(C_qpim_pg, vp(pg.pions.qpim), pge)
        self._take(C_qpip_pp, vp(pp.pions.qpip), ppe)
        self._take(C_qpim_pp, vp(pp.pions.qpim), ppe)
        var low = fbool(self.pp_low_live) * ppe
        self._add(C_qpip_pp, vp(self.oPPLow.qpip), low)
        self._add(C_qpim_pp, vp(self.oPPLow.qpim), low)
        self._take(q_lpp, vp(self.oPPLow.qpip), low)
        self._take(q_lpp + 1, vp(self.oPPLow.qpim), low)
        self._take(C_qpi_Epg, vp(pg.eta.qpip_E), pge)
        self._take(C_qpi_Epg + 1, vp(pg.eta.qpim_E), pge)
        self._take(C_qpi_Epg + 2, vp(pp.eta.qpip_E), ppe)
        self._take(C_qpi_Epg + 3, vp(pp.eta.qpim_E), ppe)
        self._take(C_qpi_Epg + 4, vp(pp.hyperons.qpip_Y), ppe)
        self._take(C_qpi_Epg + 5, vp(pp.hyperons.qpim_Y), ppe)
        self._take(C_qpip, vp(self.oInj.inj_piplus))
        self._take(C_qpim, vp(self.oInj.inj_piminus))
        self._add_all(C_qpip, C_qpip_pg, C_qpip_pp, C_qpip_Kpg, C_qpip_Kpp)
        self._add_all(C_qpim, C_qpim_pg, C_qpim_pp, C_qpim_Kpg, C_qpim_Kpp)
        for q0 in [
            C_qpi_gg,
            C_qpi_Epg,
            C_qpi_Epg + 2,
            C_qpi_Epg + 4,
            C_qpi_Cpg,
            C_qpi_Cpp,
        ]:
            self._add_all(C_qpip, q0)
            self._add_all(C_qpim, q0 + 1)
        if self.in_hadrons_on():
            self._add_all(C_qpip, C_qpip_Cin)
            self._add_all(C_qpim, C_qpip_Cin + (CP_PIM - CP_PIP))
        self._take(C_qpi0_pg, vp(pg.pions.qpi0), pge)
        self._add(C_qpi0_pg, vp(pg.eta.qpi0_E), pge)
        self._add_all(
            C_qpi0_pg,
            C_qpi0_Kpg,
            C_qpip_Cpg + (CP_PI0 - CP_PIP),
            C_qpip_KCpg + (PR_PI0 - PR_PIP),
        )
        # The pi0 from kaon decays, from the eta of photo-hadronic interactions
        # and from hyperon and charm decays always go through
        # pi0 -> gamma gamma. Those of the pp eta do so only with the pp pi0,
        # because the spectra of Kafexhiu et al. hold them in AM3's photons of
        # pp collisions.
        self._take(C_qpi0_pp, vp(pp.pions.qpi0), ppe0)
        self._add(
            C_qpi0_pp, vp(self.oPPLow.qpi0), fbool(self.pp_low_live) * ppe0
        )
        self._add(C_qpi0_pp, vp(pp.eta.qpi0_E), ppe0)
        self._add(C_qpi0_pp, vp(pp.hyperons.qpi0_Y), ppe)
        self._add_all(
            C_qpi0_pp,
            C_qpi0_Kpp,
            C_qpip_Cpp + (CP_PI0 - CP_PIP),
            C_qpip_KCpp + (PR_PI0 - PR_PIP),
        )
        self._take(C_qpi0, vp(self.oInj.inj_pi0))
        self._add_all(C_qpi0, C_qpi0_pg, C_qpi0_pp)
        if self.in_hadrons_on():
            self._add_all(C_qpi0, C_qpip_Cin + (CP_PI0 - CP_PIP))
        # A collision gamma gamma -> pi0 pi0 makes two pi0, and the source of
        # the channel is that of one of them. The pi0 of two photons are the
        # third part of the total: their photons and e+- have their own
        # components (_decay_photons and _dalitz_pairs).
        var nh = self.dat.nbins_had
        resize_zero(self.qpi0_gg, nh)
        if self.neutral_pions_gg_active():
            set_scaled(pd(self.qpi0_gg), pd(self.oGG.neutral_pions.q), nh, 2.0)
        if hadrons:
            add_scaled(pd(self.qpi0_gg), pd(self.oGG.hadrons.q), nh)
        if self.pi0_gg_active():
            self._add(C_qpi0, vp(self.qpi0_gg))

    # --------------------------------------------------------------------------
    # pp collisions of the protons below about 11 GeV (added)
    # --------------------------------------------------------------------------
    def _build_pp_low(mut self):
        ref pions = self.oProtonProton.pions
        self.oPPLow.build(
            self.dat, pions.K_pi, pions.E_trans, self.pp_model_neutral_pions
        )
        self.oSlowPions.build(
            self.oPPLow.nodes_charged,
            self.oPPLow.nodes_neutral,
            Points(self.dat.egrid_lep),
            Points(self.dat.egrid_nu),
            Points(self.dat.egrid_pho),
            MASS_E,
        )
        self.pp_low_grid = self.grid_gen

    def _pp_kernels_built(self) -> Bool:
        """The hole of AM3's pp pions follows from its kernels."""
        return self.oProtonProton.pions.KER_PP2Pipm.rows > 0

    def _pp_low_detail(self) -> List[String]:
        if not self._pp_kernels_built():
            return ["at the first step with pp"]
        var edges = PPLowEnergy.hole_edges(
            self.dat,
            self.oProtonProton.pions.K_pi,
            self.oProtonProton.pions.E_trans,
        )
        var edge = Float64(Int(edges[0] * 10.0 + 0.5)) / 10.0
        return [
            "protons below " + format_number(edge) + " GeV;",
            "decays at once",
        ]

    def _pp_low_energy_part(mut self):
        var t0 = self._tic()
        self.oPPLow.sources(
            self.dat,
            self.oProtonProton.beam,
            self.rp.pp_target_proton_density,
            self.process_pp_emission_pi0_into_cascade,
        )
        self.oSlowPions.decay(
            self.dat,
            self.oPPLow.sub_p,
            self.oPPLow.sub_m,
            self.oPPLow.sub_0,
            self.process_pion_decay,
            self.process_muon_decay,
            True,
        )
        self._toc(T_PP_LOW, t0)

    def _pp_low_ready(self) -> Bool:
        ref pions = self.oProtonProton.pions
        return (
            self.oPPLow.built
            and self.oSlowPions.built
            and self.pp_low_grid == self.grid_gen
            and self.oPPLow.K_pi == pions.K_pi
            and self.oPPLow.E_trans == pions.E_trans
            and self.oPPLow.model == self.pp_model_neutral_pions
        )

    def _slow_pion_neutrinos(mut self):
        if not self._slow_pions_on():
            return
        comptime assert (
            C_qnum_tot_dec == C_qnue_tot_dec + 2
            and C_qnuma_tot_dec == C_qnue_tot_dec + 3
            and C_qnuma_pp == C_qnue_pp + 3
        )
        for k in range(4):
            self._add(C_qnue_tot_dec + k, vp(self.oSlowPions.nu[k]))
        self._add(C_qnum_tot_dec, vp(self.oSlowPions.nu_pi[0]))
        self._add(C_qnuma_tot_dec, vp(self.oSlowPions.nu_pi[1]))
        if self.pchain[1]:
            for k in range(4):
                self._add(C_qnue_pp + k, vp(self.oSlowPions.nu[k]))
            self._add(C_qnum_pidec_pp, vp(self.oSlowPions.nu_pi[0]))
            self._add(C_qnum_pidec_pp + 1, vp(self.oSlowPions.nu_pi[1]))
        if self.dchain[D_LPP]:
            comptime q = C_qnu_Epg + 4 * D_LPP
            for k in range(4):
                self._add(q + k, vp(self.oSlowPions.nu[k]))
            self._add(q + 2, vp(self.oSlowPions.nu_pi[0]))
            self._add(q + 3, vp(self.oSlowPions.nu_pi[1]))

    def _slow_pion_pairs(mut self):
        if not self._slow_pions_on():
            return
        var r = 1.0 / RATE_SSC
        self._add(C_qe_tot_dec, vp(self.oSlowPions.pairs[0]), r)
        self._add(C_qp_tot_dec, vp(self.oSlowPions.pairs[1]), r)
        if self.process_parse_sed:
            self._add(C_qepp, vp(self.oSlowPions.pairs[0]), r)
            self._add(C_qppp, vp(self.oSlowPions.pairs[1]), r)

    def _slow_pions_on(self) -> Bool:
        """A step without the hadronic part makes no products of the pions
        below the grid."""
        return self.process_hadronic and self.pp_low_live

    def pp_low_active(self) -> Bool:
        return (
            self.process_hadronic
            and self.process_pp
            and self.process_pp_emission
            and self.process_pp_low_energy
            and self._pp_kernels_built()
        )

    # --------------------------------------------------------------------------
    # photon-photon collisions into muon pairs, pion pairs and hadrons
    # --------------------------------------------------------------------------
    def _gg_chain_nonzero(self) -> Bool:
        return (
            self._block_nonzero(P_pion_plus_gg, 2)
            or self._block_nonzero(P_muon_plus_left_gg, 4)
            or self._block_nonzero(P_neutrino_el_gg, 4)
            or self._block_nonzero(P_neutrino_mu_pidec_gg, 2)
        )

    def _update_gg_chain(mut self, had: Bool):
        var chain = False
        if self.process_parse_sed and had:
            chain = self.gg_active()
            if not chain and self.gchain_live:
                chain = self._gg_chain_nonzero()
            self.gchain_live = chain
        self.gchain = chain

    def Calc_GG(mut self):
        if self.verbose:
            print(" Calculate photon-photon muon pairs, pion pairs and hadrons")
        var mu = self.muons_gg_active()
        var pi = self.pions_gg_active()
        var p0 = self.neutral_pions_gg_active()
        var had = self.hadrons_gg_active()
        if not (mu or pi or p0 or had):
            self.oGG.clear_internal_arrays(self.dat)
            return
        var ends = self.oGG.start_step(self.dat, mu, pi, p0, had)
        self.gg_loss_gen = self.gen
        _run_or_post[gg_work](
            self.overlap, L_GAMMA_GAMMA, self.oGG, ends^, self.nthreads
        )

    def gg_active(self) -> Bool:
        """The muons and the charged pions have their own components, the chain
        of _update_gg_chain. The pi0 of gamma gamma -> pi0 pi0 decay at once
        and have none, so this method leaves them out."""
        return (
            self.muons_gg_active()
            or self.pions_gg_active()
            or self.hadrons_gg_active()
        )

    def hadrons_gg_active(self) -> Bool:
        """gamma gamma -> hadrons acts with the hadronic processes, which
        evolve the pions, and with its kernel built."""
        return (
            self.process_hadronic
            and self.process_gamma_gamma_hadrons
            and self.hadrons_gg_at_init
            and self.gg_grid == self.grid_gen
            and self.oGG.ready(self.dat, GG_HADRONS)
        )

    def muons_gg_active(self) -> Bool:
        """gamma gamma -> mu+ mu- acts with the hadronic processes, which evolve
        the muons, and with its kernel built."""
        return (
            self.process_hadronic
            and self.process_muon_pair_production
            and self.muons_gg_at_init
            and self.gg_grid == self.grid_gen
            and self.oGG.ready(self.dat, GG_MUONS)
        )

    def neutral_pions_gg_active(self) -> Bool:
        """gamma gamma -> pi0 pi0 acts with the hadronic processes, which
        compute the photons and the e+- of the pi0 decays, and with its kernel
        built."""
        return (
            self.process_hadronic
            and self.process_neutral_pion_pair_production
            and self.neutral_pions_gg_at_init
            and self.gg_grid == self.grid_gen
            and self.oGG.ready(self.dat, GG_NEUTRAL_PIONS)
        )

    def pi0_gg_active(self) -> Bool:
        return self.neutral_pions_gg_active() or self.hadrons_gg_active()

    def pions_gg_active(self) -> Bool:
        return (
            self.process_hadronic
            and self.process_pion_pair_production
            and self.pions_gg_at_init
            and self.gg_grid == self.grid_gen
            and self.oGG.ready(self.dat, GG_PIONS)
        )

    # --------------------------------------------------------------------------
    # kaons: K+-, K0_S and K0_L
    # --------------------------------------------------------------------------
    def _find_in_hadrons(mut self) raises:
        """The step evolves the kaons and charm hadrons that the user set or
        injects while they have a source, otherwise while any are left
        (_update_populations). Their decay needs the tables of init_kernels,
        which builds none for the processes that are off. Without this check,
        these particles would not decay, although their decay is on.

        The injected hadrons that decay at once need no such tables. But the
        bottom hadrons among them make kaons and charm hadrons."""
        var used = self.process_hadronic and self.oInj.in_used
        self.at_once_in_ev = used and injects(self.oInj.inj_at_once)
        var bottom = self.at_once_in_ev and injects(
            self.oInj.inj_at_once, IN_BOTTOM, IN_ETA
        )
        self.charm_in_ev = used and (
            bottom
            or injects(self.oInj.inj_charm)
            or self._block_nonzero(P_charm_in, N_CHARM)
        )
        self.kaons_in_ev = used and (
            bottom
            or injects(self.oInj.inj_kaons)
            or self._block_nonzero(P_kaon_plus_in, N_KAON)
            or (self.charm_in_ev and self.charm_decay_sink())
        )
        if (
            self.charm_in_ev
            and self.process_charm_decay
            and not self.charm_decay_sink()
        ):
            raise Error(
                "the set or injected charm hadrons cannot decay, because"
                " set_process_charm was off at init_kernels(): switch it on,"
                " call init_kernels() and set them again (injected bottom"
                " hadrons make charm hadrons too)"
            )
        if (
            self.kaons_in_ev
            and self.process_kaon_decay
            and not self.kaon_decay_sink()
        ):
            raise Error(
                "the set or injected kaons cannot decay, because"
                " set_process_kaons and set_process_charm were off at"
                " init_kernels(): switch one on, call init_kernels() and set"
                " them again (injected charm and bottom hadrons make kaons too)"
            )
        if self.at_once_in_ev and self.oInj.at_once_changed:
            self.oInDec.calculate(self.dat, self.oInj.inj_at_once)
            self.oInj.at_once_changed = False

    def _kaon_chain_nonzero(self, origin: Int) -> Bool:
        var p0 = P_pion_plus_Kpg if origin == 0 else P_pion_plus_Kpp
        var m0 = P_muon_plus_left_Kpg if origin == 0 else P_muon_plus_left_Kpp
        var n0 = P_neutrino_el_Kpg if origin == 0 else P_neutrino_el_Kpp
        return (
            self._block_nonzero(p0, 2)
            or self._block_nonzero(m0, 4)
            or self._block_nonzero(n0, 4)
        )

    def _kaon_charm_escape_cooling(mut self, charm: Bool):
        var adi = fbool(self.process_adiabatic_cooling) * Expansion.AAdiHad(
            self.rp
        )
        var esc = fbool(self.process_escape)
        var exh = fbool(self.process_expansion) * Expansion.afExpHad(self.rp)
        var A = C_AC if charm else C_AK
        var a = C_aC if charm else C_aK
        var A0 = C_AC0 if charm else C_AK0
        var a0 = C_aC0 if charm else C_aK0
        var x = vp(self.oExtraCool.AExtraCoolC) if charm else vp(
            self.oExtraCool.AExtraCoolK
        )
        self._rate(A, adi, x)
        self._take(A0, x)
        self._rate(a, exh, vp(self.oEscape.afescPipm), esc)
        self._rate(a0, exh, vp(self.oEscape.afescNTR), esc)

    def _kaon_part(mut self, origin: Int):
        if origin == 0:
            self.oProtonGamma.Calc_PG_KaonSrc(self.dat)
            for s in range(N_KAON):
                copy_into(self.c[C_qKpg + s], self.oProtonGamma.kaons.qK[s])
        else:
            self.oProtonProton.Calc_PP_KaonSrc(self.rp, self.dat)
            for s in range(N_KAON):
                copy_into(self.c[C_qKpp + s], self.oProtonProton.kaons.qK[s])

    def _kaon_products(
        mut self, had: Int, lep: Int, nu: Int, mut res: List[FPtr]
    ):
        comptime assert (
            PR_PIP == 0
            and PR_EM == PR_PIP + N_KPROD_HAD
            and PR_NUE == PR_EM + 2
            and N_KPROD == PR_NUE + N_KPROD_NU
            and C_qmupl_Kpg == C_qpip_Kpg + PR_MUPL
            and C_qmumr_Kpg == C_qpip_Kpg + PR_MUMR
            and C_qmupl_Kpp == C_qpip_Kpp + PR_MUPL
            and C_qp_Kpg == C_qe_Kpg + 1
            and C_qp_Kpp == C_qe_Kpp + 1
            and C_qnuma_Kpg == C_qnue_Kpg + 3
        )
        self._empty_arrays(had, N_KPROD_HAD, self.dat.nbins_had, res)
        self._empty_arrays(lep, 2, self.dat.nbins_lep_hadgrid, res)
        self._empty_arrays(nu, N_KPROD_NU, self.dat.nbins_nu, res)

    def _photon_convolution(mut self):
        """The sources of the photo-hadronic interactions need the convolution
        of this step. With the cooling on, Calc_Coeff_proton_NTR computed it."""
        if (
            self.process_photopion and self.process_photopion_cooling
        ) or self.pg_conv_fresh:
            return
        self.oProtonGamma.Calc_PG_PhotonConvolution(self.dat)
        self.pg_conv_fresh = True

    def _update_kaon_chain(mut self):
        """The step evolves the kaon decay products of each origin while those
        kaons decay, otherwise while any are left. So they escape like their
        species. kchain_live is false where the code knows that the products
        are zero. This spares the scan without kaons."""
        for o in range(2):
            var on = self.kaons_ev[o]
            var chain = False
            if self.process_parse_sed:
                if on and self.kaon_decay_on():
                    chain = True
                elif self.kchain_live[o]:
                    chain = self._kaon_chain_nonzero(o)
                self.kchain_live[o] = chain
            self.kchain[o] = chain

    def _update_populations(mut self, had: Bool):
        """The step evolves the kaons and the charm hadrons of each origin's
        interactions while the interactions make them, otherwise while any are
        left. So they decay and escape like AM3's pions, which the step evolves
        whatever the switches of their production are. The live flags are false
        where the code knows that the populations are zero. This spares the
        scans."""
        for o in range(2):
            var k = self.kaons_pg_on() if o == 0 else self.kaons_pp_on()
            if had and not k and self.kaons_live[o]:
                k = self._block_nonzero(
                    P_kaon_plus_pg if o == 0 else P_kaon_plus_pp, N_KAON
                )
                self.kaons_live[o] = k
            if k:
                self.kaons_live[o] = True
            self.kaons_ev[o] = k
        for o in range(N_CHARM_ORIGINS):
            var c = self.charm_pg_on() if o == 0 else self.charm_pp_on()
            var left = had
            if o == O_BPP:
                # The part from bottom hadrons is a component (parse_sed).
                c = self.process_parse_sed and self.bottom_pp_on()
                left = had and self.process_parse_sed
            if left and not c and self.charm_live[o]:
                c = self._block_nonzero(P_charm_pg + N_CHARM * o, N_CHARM)
                self.charm_live[o] = c
            if c:
                self.charm_live[o] = True
            self.charm_ev[o] = c

    def any_kaons_evolved(self) -> Bool:
        return (
            self.kaons_evolved()
            or self.ckaons_ev[0]
            or self.ckaons_ev[1]
            or self.kaons_in_ev
        )

    def Calc_Coeff_K(mut self):
        if self.verbose:
            print(" Calculate kaon coefficient")
        if not self.kaons_evolved():
            return
        var parts = List[Int](capacity=ROOM)
        if self.kaons_pg_on():
            self._photon_convolution()
            parts.append(0)
        else:
            for s in range(N_KAON):
                fill_zero(self.c[C_qKpg + s])
        if self.kaons_pp_on():
            parts.append(1)
        else:
            for s in range(N_KAON):
                fill_zero(self.c[C_qKpp + s])
        self._kaon_charm_escape_cooling(False)
        self._hand_out[L_KAONS](parts^)

    def Calc_K(mut self) raises:
        if self.verbose:
            print(" Calculate kaons")
        self._finish(L_KAONS)
        comptime assert (
            P_kaon_minus == P_kaon_plus + KM
            and P_kaon_0S == P_kaon_plus + KS
            and P_kaon_0L == P_kaon_plus + KL
        )
        var pg = self.kaons_ev[0]
        var pp = self.kaons_ev[1]
        var rows = List[Evolution](capacity=ROOM)
        for s in range(N_KAON):
            var a = C_aK if s <= KM else C_aK0
            var A = C_AK if s <= KM else C_AK0
            if pg:
                rows.append(
                    Evolution(
                        kaon_solver(s),
                        P_kaon_plus_pg + s,
                        a,
                        A,
                        C_qKpg + s,
                        P_photons_on_had_grid,
                    )
                )
            if pp:
                rows.append(
                    Evolution(
                        kaon_solver(s, True),
                        P_kaon_plus_pp + s,
                        a,
                        A,
                        C_qKpp + s,
                        P_photons_on_had_grid,
                    )
                )
        if len(rows) > 0:
            self.evolve_group(rows, skip_empty=True)
        for s in range(N_KAON):
            self._add_densities(
                P_kaon_plus + s,
                P_kaon_plus_pg + s,
                P_kaon_plus_pp + s,
                fbool(pg),
                fbool(pp),
            )
        var res = List[FPtr](capacity=ROOM)
        self._kaon_products(C_qpip_Kpg, C_qe_Kpg, C_qnue_Kpg, res)
        self._kaon_products(C_qpip_Kpp, C_qe_Kpp, C_qnue_Kpp, res)
        if self.kaon_decay_on():
            self.oKaonDec.Calc_KtoX(
                self.dat, [P_kaon_plus_pg, P_kaon_plus_pp], [pg, pp], res
            )

    def in_hadrons_on(self) -> Bool:
        """If not, the products of the hadrons that the user set or injected
        (C_qpip_Cin ...) are those of an earlier step."""
        return self.kaons_in_ev or self.charm_in_ev or self.at_once_in_ev

    def kaon_chain_evolved(self, origin: Int) -> Bool:
        return self.kchain[origin]

    def kaon_decay_on(self) -> Bool:
        """The decay sink of the kaon solvers (_sync_decay_sinks) and the decay
        products must agree."""
        return self.kaons_evolved() and self.S[SA_Kpg].process_decay

    def kaons_can_act(self, origin: Int) -> Bool:
        """Kaons switched on after an init_kernels without them stay off until
        the next init_kernels (set_process_kaons). Their kernels do not tell
        this. An init_kernels with kaons off keeps the production kernels with
        kaons that an earlier init_kernels built where their process is off now.
        It also keeps the kaon decay tables while charm is on, because the charm
        decays make kaons. The decay does not follow kaons_can_act. Its sink and
        its products follow the decay switch and tables (kaon_decay_sink,
        kaon_decay_on), so that kaons left after a switch-off still decay. The
        sink and the products agree, because they read the same switch."""
        var built = self.oProtonProton.kaons.built
        if origin == 0:
            built = self.oProtonGamma.kaons.built
        return (
            self.process_kaons
            and self.kaons_at_init
            and built
            and self.oKaonDec.ready(self.dat)
        )

    def kaons_evolved(self) -> Bool:
        return self.kaons_ev[0] or self.kaons_ev[1]

    def kaons_pg_active(self) -> Bool:
        return (
            self.kaons_can_act(0)
            and self.process_hadronic
            and self.process_photopion
            and self.process_photopion_emission
        )

    def kaons_pg_on(self) -> Bool:
        return self.oProtonGamma.kaons.active

    def kaons_pp_active(self) -> Bool:
        return (
            self.kaons_can_act(1)
            and self.process_hadronic
            and self.process_pp
            and self.process_pp_emission
        )

    def kaons_pp_on(self) -> Bool:
        return self.oProtonProton.kaons.active

    # --------------------------------------------------------------------------
    # eta mesons (they decay at once)
    # --------------------------------------------------------------------------
    def eta_can_act(self, origin: Int) -> Bool:
        if not (self.process_eta and self.eta_at_init):
            return False
        if origin == 0:
            return self.oProtonGamma.eta.built
        return self.oProtonProton.eta.built

    def eta_pg_active(self) -> Bool:
        return (
            self.eta_can_act(0)
            and self.process_hadronic
            and self.process_photopion
            and self.process_photopion_emission
        )

    def eta_pp_active(self) -> Bool:
        return (
            self.eta_can_act(1)
            and self.process_hadronic
            and self.process_pp
            and self.process_pp_emission
        )

    # --------------------------------------------------------------------------
    # hyperons of pp collisions (they decay at once)
    # --------------------------------------------------------------------------
    def hyperons_can_act(self) -> Bool:
        return (
            self.process_hyperons
            and self.hyperons_at_init
            and self.oProtonProton.hyperons.built
        )

    def hyperons_pp_active(self) -> Bool:
        return (
            self.hyperons_can_act()
            and self.process_hadronic
            and self.process_pp
            and self.process_pp_emission
        )

    # --------------------------------------------------------------------------
    # the chains of particles.mojo: the pions of the decays of the eta (of each
    # origin) and of the hyperons (of pp collisions), and the parts of
    # gamma gamma -> hadrons and of the pp collisions at low energies, with
    # their muons and their neutrinos
    # --------------------------------------------------------------------------
    def _chain_nonzero(self, d: Int) -> Bool:
        return (
            self._block_nonzero(P_pion_plus_Epg + 2 * d, 2)
            or self._block_nonzero(P_muon_plus_left_Epg + 4 * d, 4)
            or self._block_nonzero(P_neutrino_el_Epg + 4 * d, 4)
        )

    def _update_chains(mut self, had: Bool):
        """AM3's components of each origin take the pions, muons and neutrinos
        of each at-once chain, so they evolve with these components
        (parse_sed). The parts are components too."""
        for d in range(N_CHAINS):
            var chain = False
            if self.process_parse_sed and had:
                chain = self.chain_active(d)
                if not chain and self.dchain_live[d]:
                    chain = self._chain_nonzero(d)
                self.dchain_live[d] = chain
            self.dchain[d] = chain

    def chain_active(self, d: Int) -> Bool:
        if d == D_EPG:
            return self.eta_pg_active()
        if d == D_EPP:
            return self.eta_pp_active()
        if d == D_YPP:
            return self.hyperons_pp_active()
        if d == D_HGG:
            return self.hadrons_gg_active()
        return self.pp_low_active()

    # --------------------------------------------------------------------------
    # charm hadrons: D+-, D0, anti-D0, Ds+-, Lambda_c+ and anti-Lambda_c-
    # --------------------------------------------------------------------------
    def _charm_chain_nonzero(self, origin: Int) -> Bool:
        return (
            self._block_nonzero(P_pion_plus_Cpg + 2 * origin, 2)
            or self._block_nonzero(P_muon_plus_left_Cpg + 4 * origin, 4)
            or self._block_nonzero(P_neutrino_el_Cpg + 4 * origin, 4)
            or self._block_nonzero(P_neutrino_tau_Cpg + 2 * origin, 2)
        )

    def _charm_kaons_nonzero(self, origin: Int) -> Bool:
        return self._block_nonzero(P_kaon_plus_Cpg + N_KAON * origin, N_KAON)

    def _charm_part(mut self, part: Int):
        if part == 0:
            self.oProtonGamma.Calc_PG_CharmSrc(self.dat)
            for s in range(N_CHARM):
                copy_into(self.c[C_qCpg + s], self.oProtonGamma.charm.qC[s])
            return
        var h = part - 1
        if h < N_CHARM // 2:
            self.oProtonProton.Calc_PP_CharmSrc(self.rp, self.dat, h)
            for s in range(2 * h, 2 * h + 2):
                copy_into(self.c[C_qCpp + s], self.oProtonProton.charm.qC[s])
            return
        self.oProtonProton.Calc_PP_BottomSrc(self.rp, self.dat)
        self.oBottomDec.Calc_BtoX(self.dat, self.oProtonProton.bottom.qB)

    def _charm_products(
        mut self, had: Int, lep: Int, nu: Int, gam: Int, mut res: List[FPtr]
    ):
        comptime assert (
            CP_PIP == 0
            and CP_N == CP_PIP + N_CPROD_HAD - 1
            and CP_EM == CP_N + 1
            and CP_NUE == CP_EM + 2
            and CP_GAM == CP_NUE + N_CPROD_NU
            and N_CPROD == CP_GAM + 1
            and C_qp_Cpg == C_qe_Cpg + 1
            and C_qp_Cpp == C_qe_Cpp + 1
        )
        self._empty_arrays(had, N_CPROD_HAD, self.dat.nbins_had, res)
        self._empty_arrays(lep, 2, self.dat.nbins_lep_hadgrid, res)
        self._empty_arrays(nu, N_CPROD_NU, self.dat.nbins_nu, res)
        self._empty_arrays(gam, 1, self.dat.nbins_pho_hadgrid, res)

    def _in_kaon_products(mut self, res: List[FPtr]):
        """The kaons that the user set or injects, and those of the decays of
        such charm hadrons, join the kaon totals. Their products add to those of
        the charm hadrons (res), because only the totals take the two."""
        comptime assert (
            CP_KP == CP_PIP + N_KPROD_HAD
            and CP_PI0 - CP_PIP == PR_PI0 - PR_PIP
            and CP_MUPL - CP_PIP == PR_MUPL - PR_PIP
            and CP_MUMR - CP_PIP == PR_MUMR - PR_PIP
            and CP_EP == CP_EM + 1
            and CP_NUMB - CP_NUE == PR_NUMB - PR_NUE
        )
        for s in range(N_KAON):
            add_scaled(
                pd(self.dat.n[P_kaon_plus + s]),
                pd(self.dat.n[P_kaon_plus_in + s]),
                self.dat.nbins_had,
            )
        if not self.S[SA_K_Cpg].process_decay:
            return
        var kres = List[FPtr](capacity=ROOM)
        for p in range(N_KPROD_HAD):
            kres.append(res[CP_PIP + p])
        kres.append(res[CP_EM])
        kres.append(res[CP_EP])
        for p in range(N_KPROD_NU):
            kres.append(res[CP_NUE + p])
        self.oKaonDec.Calc_KtoX(self.dat, [P_kaon_plus_in], [True], kres)

    def _kaons_and_charm_empty(self) -> Bool:
        """The call comes after the step evolves its nucleons, because they make
        the kaons and charm hadrons."""
        if self._nonzero(P_protons) or self._nonzero(P_neutrons):
            return False
        for k0 in [P_kaon_plus_pg, P_kaon_plus_pp]:
            if self._block_nonzero(k0, N_KAON):
                return False
        for o in range(N_CHARM_ORIGINS):
            if self._block_nonzero(
                P_charm_pg + N_CHARM * o, N_CHARM
            ) or self._charm_kaons_nonzero(o):
                return False
        return True

    def _update_charm_chain(mut self, had: Bool):
        """The step evolves the kaons of each origin's charm decays while those
        charm hadrons decay, otherwise while any are left. So they escape like
        their species. With the hadronic processes off, the step evolves no
        kaons (as in _update_populations). In that case, ckaons_live keeps
        whether any are left for when the hadronic processes are on again."""
        for o in range(N_CHARM_ORIGINS):
            var on = self.charm_ev[o]
            var dec = on and self.charm_decay_on()
            var kaons = dec
            var left = had and (o != O_BPP or self.process_parse_sed)
            if left and not kaons and self.ckaons_live[o]:
                kaons = self._charm_kaons_nonzero(o)
                self.ckaons_live[o] = kaons
            if kaons:
                self.ckaons_live[o] = True
            self.ckaons_ev[o] = kaons
            var kdec = kaons and self.S[SA_K_Cpg].process_decay
            var chain = False
            if self.process_parse_sed:
                if dec or kdec:
                    chain = True
                elif self.cchain_live[o]:
                    chain = self._charm_chain_nonzero(o)
                self.cchain_live[o] = chain
            self.cchain[o] = chain

    def Calc_C(mut self) raises:
        """With a lag of one step, the decay products of the charm hadrons and
        their kaons also feed the nucleons
        (tests/literature_checks/charm/README.md, "Source of the decay
        products"). Pass_Coeff_PRO and Pass_Coeff_NTR add these products to the
        sources of the nucleons. In a closed box, take Lambda_c that decay in a
        step of 1e-16 s and then in a step 100 times longer. They give 1.98
        times the nucleons per decay of a constant time step."""
        if self.verbose:
            print(" Calculate charm hadrons")
        self._finish(L_CHARM)
        if self.charm_evolved() and self.bottom_pp_on():
            for s in range(N_CHARM):
                self._add(C_qCpp + s, vp(self.oBottomDec.out[N_CPROD + s]))
        var pg = self.charm_ev[0]
        var pp = self.charm_ev[1]
        var part = self.bottom_part_evolved()
        if part:
            var made = fbool(self.bottom_pp_on())
            for s in range(N_CHARM):
                self._take(
                    C_qC_Bpp + s, vp(self.oBottomDec.out[N_CPROD + s]), made
                )
        if self.charm_in_ev:
            for s in range(N_CHARM):
                self._take(C_qCin + s, vp(self.oInj.inj_charm[s]))
                if self.at_once_in_ev:
                    self._add(C_qCin + s, vp(self.oInDec.out[N_CPROD + s]))
        var rows = List[Evolution](capacity=ROOM)
        for s in range(N_CHARM):
            var ch = charm_charged(s)
            var a = C_aC if ch else C_aC0
            var A = C_AC if ch else C_AC0
            if pg:
                rows.append(
                    Evolution(
                        charm_solver(s),
                        P_charm_pg + s,
                        a,
                        A,
                        C_qCpg + s,
                        P_photons_on_had_grid,
                    )
                )
            if pp:
                rows.append(
                    Evolution(
                        charm_solver(s, True),
                        P_charm_pp + s,
                        a,
                        A,
                        C_qCpp + s,
                        P_photons_on_had_grid,
                    )
                )
            if self.charm_ev[O_BPP]:
                rows.append(
                    Evolution(
                        charm_solver(s, True),
                        P_charm_Bpp + s,
                        a,
                        A,
                        C_qC_Bpp + s,
                        P_photons_on_had_grid,
                    )
                )
            if self.charm_in_ev:
                # The solvers of a species have the same settings for every
                # origin. So the hadrons without an origin take the first one.
                rows.append(
                    Evolution(
                        charm_solver(s),
                        P_charm_in + s,
                        a,
                        A,
                        C_qCin + s,
                        P_photons_on_had_grid,
                    )
                )
        if len(rows) > 0:
            self.evolve_group(rows, skip_empty=True)
        for s in range(N_CHARM):
            self._add_densities(
                P_charm + s,
                P_charm_pg + s,
                P_charm_pp + s,
                fbool(pg),
                fbool(pp),
            )
            if self.charm_in_ev:
                add_scaled(
                    pd(self.dat.n[P_charm + s]),
                    pd(self.dat.n[P_charm_in + s]),
                    self.dat.nbins_had,
                )
        comptime assert (
            C_qpip_Cpp == C_qpip_Cpg + N_CPROD_HAD
            and C_qpip_Bpp == C_qpip_Cpg + N_CPROD_HAD * O_BPP
            and C_qpip_KCpg == C_qpip_Bpp + N_CPROD_HAD
            and C_qpip_KCpp == C_qpip_KCpg + N_KPROD_HAD
            and C_qpip_KBpp == C_qpip_KCpg + N_KPROD_HAD * O_BPP
            and C_qpi_Cpg == C_qpip_KBpp + N_KPROD_HAD
            and C_qpi_Bpp == C_qpi_Cpg + 2 * O_BPP
            and C_qmu_Bpp == C_qmu_Cpg + 4 * O_BPP
            and C_qnue_Cpp == C_qnue_Cpg + N_CPROD_NU
            and C_qnue_Bpp == C_qnue_Cpg + N_CPROD_NU * O_BPP
            and C_qnue_KCpg == C_qnue_Bpp + N_CPROD_NU
            and C_qnue_KCpp == C_qnue_KCpg + N_KPROD_NU
            and C_qnue_KBpp == C_qnue_KCpg + N_KPROD_NU * O_BPP
            and C_qnu_Cpg == C_qnue_KBpp + N_KPROD_NU
            and C_qnu_Bpp == C_qnu_Cpg + 4 * O_BPP
            and P_charm_Bpp == P_charm_pg + N_CHARM * O_BPP
            and P_kaon_plus_Cpp == P_kaon_plus_Cpg + N_KAON
            and P_kaon_plus_Bpp == P_kaon_plus_Cpg + N_KAON * O_BPP
            and P_pion_plus_Bpp == P_pion_plus_Cpg + 2 * O_BPP
            and P_muon_plus_left_Bpp == P_muon_plus_left_Cpg + 4 * O_BPP
            and P_neutrino_el_Bpp == P_neutrino_el_Cpg + 4 * O_BPP
            and P_neutrino_tau_Bpp == P_neutrino_tau_Cpg + 2 * O_BPP
        )
        var res = List[FPtr](capacity=ROOM)
        self._charm_products(C_qpip_Cpg, C_qe_Cpg, C_qnue_Cpg, C_qgma_Cpg, res)
        self._charm_products(C_qpip_Cpp, C_qe_Cpp, C_qnue_Cpp, C_qgma_Cpp, res)
        if part:
            # No row takes the nucleons, e+- and photons of the part, because
            # the pp origin has them.
            self._charm_products(
                C_qpip_Bpp, C_qe_Bpp, C_qnue_Bpp, C_qgma_Bpp, res
            )
        var origins = N_CHARM_ORIGINS if part else O_BPP
        var dec = self.charm_decay_on()
        if dec and (pg or pp or self.charm_ev[O_BPP]):
            self.oCharmDec.Calc_CtoX(
                self.dat,
                [P_charm_pg, P_charm_pp, P_charm_Bpp],
                self.charm_ev,
                res,
            )
        if dec and self.bottom_pp_on():
            for o in range(1, origins):
                if not self.charm_ev[o]:
                    continue
                for p in range(N_CPROD):
                    ref out = self.oBottomDec.out[p]
                    add_scaled(res[o * N_CPROD + p], pd(out), len(out))
        self._take(C_qpro_C, vp(self.c[C_qpip_Cpg + CP_P]))
        self._add_all(C_qpro_C, C_qpip_Cpp + CP_P)
        self._take(C_qntr_C, vp(self.c[C_qpip_Cpg + CP_N]))
        self._add_all(C_qntr_C, C_qpip_Cpp + CP_N)
        var inres = List[FPtr](capacity=ROOM)
        if self.in_hadrons_on():
            self._charm_products(
                C_qpip_Cin, C_qe_Cin, C_qnue_Cin, C_qgma_Cin, inres
            )
            if dec and self.charm_in_ev:
                self.oCharmDec.Calc_CtoX(self.dat, [P_charm_in], [True], inres)
            self._add_all(C_qpro_C, C_qpip_Cin + CP_P)
            self._add_all(C_qntr_C, C_qpip_Cin + CP_N)
            if self.at_once_in_ev:
                # The nucleons of this step took theirs already
                # (Pass_Coeff_PRO, Pass_Coeff_NTR).
                for p in range(N_CPROD):
                    if p != CP_P and p != CP_N:
                        ref out = self.oInDec.out[p]
                        add_scaled(inres[p], pd(out), len(out))
        var krows = List[Evolution](capacity=ROOM)
        for o in range(N_CHARM_ORIGINS):
            if not self.charm_kaons_evolved(o):
                continue
            var hb = C_qpip_Cpg + N_CPROD_HAD * o
            for s in range(N_KAON):
                krows.append(
                    Evolution(
                        (SA_K_Cpg if o == 0 else SA_K_Cpp) + s,
                        P_kaon_plus_Cpg + N_KAON * o + s,
                        C_aK if s <= KM else C_aK0,
                        C_AK if s <= KM else C_AK0,
                        hb + (CP_KP - CP_PIP) + s,
                        P_photons_on_had_grid,
                    )
                )
        if self.kaons_in_ev:
            for s in range(N_KAON):
                var q = C_qpip_Cin + (CP_KP - CP_PIP) + s
                self._add(q, vp(self.oInj.inj_kaons[s]))
                krows.append(
                    Evolution(
                        SA_K_Cpg + s,
                        P_kaon_plus_in + s,
                        C_aK if s <= KM else C_aK0,
                        C_AK if s <= KM else C_AK0,
                        q,
                        P_photons_on_had_grid,
                    )
                )
        if len(krows) > 0:
            self._kaon_charm_escape_cooling(False)
            self.evolve_group(krows, skip_empty=True)
        var kdec = List[Bool](capacity=ROOM)
        for o in range(N_CHARM_ORIGINS):
            kdec.append(
                self.charm_kaons_evolved(o) and self.S[SA_K_Cpg].process_decay
            )
            # The kaons of the pp origin hold those of the part.
            if o == O_BPP or not self.charm_kaons_evolved(o):
                continue
            for s in range(N_KAON):
                add_scaled(
                    pd(self.dat.n[P_kaon_plus + s]),
                    pd(self.dat.n[P_kaon_plus_Cpg + N_KAON * o + s]),
                    self.dat.nbins_had,
                )
        # The e+- of the kaons add to those of the charm hadrons.
        var kres = List[FPtr](capacity=ROOM)
        for o in range(origins):
            self._empty_arrays(
                C_qpip_KCpg + N_KPROD_HAD * o,
                N_KPROD_HAD,
                self.dat.nbins_had,
                kres,
            )
            kres.append(res[o * N_CPROD + CP_EM])
            kres.append(res[o * N_CPROD + CP_EP])
            self._empty_arrays(
                C_qnue_KCpg + N_KPROD_NU * o,
                N_KPROD_NU,
                self.dat.nbins_nu,
                kres,
            )
        if kdec[0] or kdec[1] or kdec[O_BPP]:
            self.oKaonDec.Calc_KtoX(
                self.dat,
                [P_kaon_plus_Cpg, P_kaon_plus_Cpp, P_kaon_plus_Bpp],
                kdec,
                kres,
            )
        if self.kaons_in_ev:
            self._in_kaon_products(inres)
        comptime assert CP_PIM == CP_PIP + 1 and PR_PIM == PR_PIP + 1
        for o in range(origins):
            var hb = C_qpip_Cpg + N_CPROD_HAD * o
            var kb = C_qpip_KCpg + N_KPROD_HAD * o
            var q0 = C_qpi_Cpg + 2 * o
            for k in range(2):
                self._take(q0 + k, vp(self.c[hb + k]))
                self._add_all(q0 + k, kb + k)

    def Calc_Coeff_C(mut self):
        if self.verbose:
            print(" Calculate charm coefficient")
        if not self.charm_evolved():
            return
        var parts = List[Int](capacity=ROOM)
        if self.bottom_pp_on():
            parts.append(1 + N_CHARM // 2)
        if self.charm_pg_on():
            self._photon_convolution()
            parts.append(0)
        else:
            for s in range(N_CHARM):
                fill_zero(self.c[C_qCpg + s])
        if self.charm_pp_on():
            for h in range(N_CHARM // 2):
                parts.append(1 + h)
        else:
            for s in range(N_CHARM):
                fill_zero(self.c[C_qCpp + s])
        self._kaon_charm_escape_cooling(True)
        self._hand_out[L_CHARM](parts^)

    def charm_can_act(self, origin: Int) -> Bool:
        """The rule is that of kaons_can_act. It needs charm switched on and the
        kaon and charm decay tables of the last init_kernels, because the charm
        decays make kaons."""
        var built = self.oProtonProton.charm.built
        if origin == 0:
            built = self.oProtonGamma.charm.built
        return (
            self.process_charm
            and built
            and self.oCharmDec.ready(self.dat)
            and self.oKaonDec.ready(self.dat)
        )

    def charm_chain_evolved(self, origin: Int) -> Bool:
        return self.cchain[origin]

    def charm_decay_on(self) -> Bool:
        return self.charm_evolved() and self.S[SA_Cpg].process_decay

    def charm_evolved(self) -> Bool:
        return self.charm_ev[0] or self.charm_ev[1] or self.charm_in_ev

    def charm_kaons_evolved(self, origin: Int) -> Bool:
        return self.ckaons_ev[origin]

    def charm_pg_active(self) -> Bool:
        return (
            self.charm_can_act(0)
            and self.process_hadronic
            and self.process_photopion
            and self.process_photopion_emission
        )

    def charm_pg_on(self) -> Bool:
        return self.oProtonGamma.charm.active

    def charm_pp_active(self) -> Bool:
        return (
            self.charm_can_act(1)
            and self.process_hadronic
            and self.process_pp
            and self.process_pp_emission
        )

    def charm_pp_on(self) -> Bool:
        return self.oProtonProton.charm.active

    # --------------------------------------------------------------------------
    # bottom hadrons of pp collisions (they decay at once)
    # --------------------------------------------------------------------------
    def bottom_can_act(self) -> Bool:
        """The bottom hadrons need the charm hadrons of pp collisions, which
        their decays make, and the tables of the last init_kernels."""
        return (
            self.process_bottom
            and self.oProtonProton.bottom.built
            and self.oBottomDec.ready(self.dat)
            and self.charm_can_act(1)
        )

    def bottom_part_evolved(self) -> Bool:
        """The part of the pp charm chain that comes from bottom hadrons."""
        return (
            self.charm_ev[O_BPP] or self.ckaons_ev[O_BPP] or self.cchain[O_BPP]
        )

    def bottom_pp_active(self) -> Bool:
        return (
            self.bottom_can_act()
            and self.charm_pp_active()
            and self.charm_decay_sink()
        )

    def bottom_pp_on(self) -> Bool:
        return self.oProtonProton.bottom.active

    # --------------------------------------------------------------------------
    # muons, neutrinos, e+- and photons; the field and the estimates (AM3)
    # --------------------------------------------------------------------------
    def _add_block(mut self, q0: Int, src: Int):
        for k in range(4):
            self._add_all(q0 + k, src + k)

    def _add_decay_pairs(mut self, origin: Int, qe: Int, qp: Int):
        var r = 1.0 / RATE_SSC
        self._add_had(C_qe_tot_dec, vp(self.c[qe]), r)
        self._add_had(C_qp_tot_dec, vp(self.c[qp]), r)
        if self.process_parse_sed:
            self._add_had(C_qepg if origin == 0 else C_qepp, vp(self.c[qe]), r)
            self._add_had(C_qppg if origin == 0 else C_qppp, vp(self.c[qp]), r)

    def _bethe_heitler_pairs(mut self):
        if not (
            self.process_bethe_heitler and self.process_bethe_heitler_emission
        ):
            return
        # Without protons, the pairs are zero.
        if not self._nonzero(P_protons):
            clear(self.oBH.QBH_LGen)
            return
        var ends = self.oBH.start_rad(self.dat)
        _run_or_post[bh_rad_work](
            self.overlap, L_BETHE_HEITLER, self.oBH, ends^, self.nthreads
        )

    def _build_magnetic_pair_kernels(mut self):
        """The kernels depend on the grid and the field, as those of the
        synchrotron emission do."""
        var b = self.rp.mag_field
        if not self.magnetic_pairs_on() or (
            self.magnetic_pairs_built
            and self.magnetic_pairs_field == b
            and self.magnetic_pairs_grid == self.grid_gen
        ):
            return
        if self.verbose:
            print("magnetic pair kernels in " + format_number(b) + " G")
        self.oMagneticPairs.initialize_kernels(self.dat, b)
        self.magnetic_pairs_built = True
        self.magnetic_pairs_field = b
        self.magnetic_pairs_grid = self.grid_gen

    def _build_syn_kernels(mut self):
        """The synchrotron kernels depend on the grid and the field. The e+-
        kernel also depends on the quantum-synchrotron switch. The kernels of
        the hadrons also depend on which hadrons the init can make and on which
        ones the user sets or injects. So they stay while they hold all of
        these, also across init_kernels, as the other kernels do. Kernels
        without particles change no result. AM3 builds them at every
        set_mag_field and at init_kernels, for the field then. So it builds
        them twice for an init_kernels and a set_mag_field. The build makes
        every kernel of the field, whatever the emission and SSA switches are,
        so that a process switched on later finds its kernel. AM3 built only
        those of the switches on. Otherwise, AM3 emptied the e+- kernel, which
        then gave no emission and no SSA. The kernels of the hadrons kept an
        earlier field."""
        var b = self.rp.mag_field
        if not (
            self.syn_built
            and self.syn_field == b
            and self.syn_qsyn == self.process_quantum_syn
            and self.syn_grid == self.grid_gen
        ):
            if self.verbose:
                print("synchrotron kernels for e+/- in ", b, " G")
            self.oSyn.b_gauss = b
            self.oSyn.initialize_kernels(self.dat, self.process_quantum_syn)
            self.syn_built = True
            self.syn_field = b
            self.syn_qsyn = self.process_quantum_syn
            self.syn_grid = self.grid_gen
        if not self.process_hadronic:
            return
        var charm = (
            self.oProtonGamma.charm.built
            or self.oProtonProton.charm.built
            or self.charm_in_ev
        )
        var kaons = (
            charm
            or self.oProtonGamma.kaons.built
            or self.oProtonProton.kaons.built
            or self.kaons_in_ev
        )
        if not (
            self.synp_built
            and self.synp_field == b
            and self.synp_grid == self.grid_gen
            and (self.synp_kaons or not kaons)
            and (self.synp_charm or not charm)
        ):
            if self.verbose:
                print("synchrotron kernels for hadrons in ", b, " G")
            self.oSynP.b_gauss = b
            self.oSynP.initialize_kernels(self.dat, kaons, charm)
            self.synp_built = True
            self.synp_field = b
            self.synp_grid = self.grid_gen
            self.synp_kaons = kaons
            self.synp_charm = charm

    def _charm_tau_nonzero(self, origin: Int) -> Bool:
        return self._block_nonzero(P_neutrino_tau_Cpg + 2 * origin, 2)

    def _cold_compton_wanted(self) -> Bool:
        """Slow Compton scatters photons on the cold e+- while the step
        follows them (cold_pairs_on), with the kernel of the gas electrons.
        The merge of the positrons does not count, because the user can switch
        it off after init_kernels. The annihilation kernels stay built for the
        same reason."""
        return (
            self.process_slow_electron_compton
            and self.process_electron_compton
            and self.process_gas_annihilation
        )

    def _cold_kicks(mut self) -> Float64:
        """The photons kick the share 1 - e^-x of the cold e+- onto the grid in
        this step. Here x = r dt, and r is the kick rate of one e+- at rest.
        The store then drains as e^-(r t), so its mean over the step is phi
        times its start, with phi = (1 - e^-x) / x. The kicked e+- enter the
        grid at the rate r phi times the store, with the spectrum of the
        recoils, and leave the store (_step_cold_pairs). The photons scatter
        on the mean store (cold_mean). The result is r phi / s, the factor of
        q_rest_recoil per cold e+-, with s the sum of q_rest_recoil. So it
        holds no division by dt. The store takes the kicks at the start of the
        step. So a step longer than 1 / r kicks the feed of the step only in
        the next one (the help of set_process_slow_electron_compton).

        Measured: in the steady state of a closed box with a photon line at
        4 m_e c^2, the photons lose 1.2045, 1.2070, 1.1984, 1.1984 and 1.1984
        times the energy of the kicks at dt = 3, 30, 300, 3000 and 3e4 s."""
        self.cold_kick_ele = 0.0
        self.cold_kick_pos = 0.0
        self.cold_mean = self.cold_ele + self.cold_pos
        if not (
            self.cold_compton_on() and self.process_electron_compton_cooling
        ):
            return 0.0
        var s = 0.0
        for i in range(self.dat.nbins_lep):
            s += self.oGas.q_rest_recoil[i]
        s *= self.dat.dlnE
        if not (s > 0.0):
            return 0.0
        var x = s * N_SSC * (self.rp.dt / T_SSC)
        var phi = -c_expm1(-x) / x if x > 0.0 else 1.0
        self.cold_kick_ele = self.cold_ele * x * phi
        self.cold_kick_pos = self.cold_pos * x * phi
        self.cold_mean = (self.cold_ele + self.cold_pos) * phi
        return N_SSC * phi

    def _cold_partners(
        self,
        solver: Int,
        id: Int,
        sink: Int,
        q: Int,
        n0: Vec,
        guess: Float64,
        mut T: PartnerTerms,
    ) -> Float64:
        """The split and the chain are those of _cooled_below_grid, so the
        feed is the same."""
        var split = LossSplit(
            self.c[sink],
            self._lepton_cooling(solver),
            self.S[self.cooling_solver(solver)].slow_move,
            FIRST_LEPTON_BIN,
            len(n0),
            -c_expm1(-self.dat.dlnE),
            self.S[solver].threshold_esc_dom,
        )
        return split.partners(
            n0,
            self.dat.n[id],
            self.c[q],
            self.rp.dt / T_SSC,
            len(n0) - 2,
            self.oGasAnn.rate,
            guess,
            T,
        )

    def _cooled_below_grid(
        self, solver: Int, id: Int, sink: Int, q: Int, n0: Vec
    ) -> Float64:
        """The rates are those of the step: the sink and the source of its row,
        and the cooling and the slow-Compton moves of the lead of the solver
        (StepPlan.set_rates). So the source holds the source of the moves
        (_evolve_moving)."""
        return cooled_below_grid(
            n0,
            self.dat.n[id],
            self.c[q],
            self.c[sink],
            self._lepton_cooling(solver),
            self.S[self.cooling_solver(solver)].slow_move,
            FIRST_LEPTON_BIN,
            self.rp.dt / T_SSC,
            -c_expm1(-self.dat.dlnE),
            self.S[solver].threshold_esc_dom,
        )

    def _dalitz_pairs(mut self):
        """The pi0 decay at once, so the pairs come from the pi0 sources of
        this step. The sets follow the photons of the pi0 decays
        (_decay_photons)."""
        self.oPionDec.clear_dalitz_pairs(self.dat)
        self.pi0_decay = self._pi0_decays()
        if not (self.pi0_decay and self.pion_dalitz_on()):
            return
        var sets: List[Int] = [DALITZ_ALL]
        if self.process_parse_sed:
            if self._pi0_set_live(0):
                sets.append(DALITZ_PG)
            if self._pi0_set_live(1) or self._direct_pp_photons():
                sets.append(DALITZ_PP)
            if self.pi0_gg_active():
                sets.append(DALITZ_GG)
        self._hand_out[L_DALITZ](sets^)

    def _dalitz_part(mut self, k: Int):
        """The direct photons of the pp collisions come without their pi0.
        There, the pairs take the place of photons."""
        if k == DALITZ_ALL:
            self.oPionDec.Calc_PItoE(self.dat, k, self.c[C_qpi0])
        elif k == DALITZ_PG:
            self.oPionDec.Calc_PItoE(self.dat, k, self.c[C_qpi0_pg])
        elif k == DALITZ_GG:
            self.oPionDec.Calc_PItoE(self.dat, k, self.qpi0_gg)
        elif self._pi0_set_live(1):
            self.oPionDec.Calc_PItoE(self.dat, k, self.c[C_qpi0_pp])
        if (k == DALITZ_ALL or k == DALITZ_PP) and self._direct_pp_photons():
            self.oPionDec.add_pairs_of_photons(
                self.dat,
                k,
                self.oProtonProton.photons.epsilon_gamma_p2pi02GG,
            )

    def _decay_neutrino_sources(
        mut self,
        pions: List[Int],
        muons: List[Int],
        blocks: List[Int],
        pblocks: List[Int],
    ):
        """Every step computes the neutrino sources again. AM3 never resets the
        total nu_mu sources with pion decay off and muon decay on."""
        # Without pions or muons, the sources are the zeros that their decays
        # give.
        var on_p = self.process_pion_decay and self._sets_nonzero(pions, 2)
        var on_m = self.process_muon_decay and self._sets_nonzero(muons, 4)
        var of_muons = List[FPtr](capacity=ROOM)
        var of_pions = List[FPtr](capacity=ROOM)
        for k in range(len(blocks)):
            var q0 = blocks[k]
            for i in range(4):
                of_muons.append(pd(self.c[q0 + i]))
            if not on_m:
                self._zero_block(q0)
            var qpi = pblocks[k]
            for i in range(2):
                if qpi >= 0:
                    fill_zero(self.c[qpi + i])
                of_pions.append(pd(self.c[(qpi if qpi >= 0 else q0 + 2) + i]))
        if on_m:
            self.oMuonDec.Calc_MUtoNU(self.dat, muons, of_muons)
        if on_p:
            self.oPionDec.Calc_PItoNU(self.dat, pions, of_pions)

    def _decay_photons(mut self, k: Int):
        """The total takes all pi0 (pg, pp and injected) plus the direct pp
        photons, with or without the components. AM3 summed the components,
        which miss injected pi0, and dropped the direct pp photons without
        them."""
        comptime assert (
            C_qgma_pi0_pg == C_qgma_pi0 + DALITZ_PG
            and C_qgma_pi0_pp == C_qgma_pi0 + DALITZ_PP
        )
        var all = k == DALITZ_ALL
        var pg = all or k == DALITZ_PG
        var pp = all or k == DALITZ_PP
        var q = C_qgma_pi0_gg if k == DALITZ_GG else C_qgma_pi0 + k
        var r = 1.0 / RATE_SSC
        fill_zero(self.c[q])
        # Without pi0 and the nucleons that make the direct pp photons, the
        # photons are the zeros above.
        if self.pi0_decay:
            if pp and self._direct_pp_photons():
                self._take_had(
                    q, vp(self.oProtonProton.photons.epsilon_gamma_p2pi02GG), r
                )
            if all:
                self._pi0_photons(q, vp(self.c[C_qpi0]))
            elif k == DALITZ_GG:
                if self.pi0_gg_active():
                    self._pi0_photons(q, vp(self.qpi0_gg))
            elif self._pi0_set_live(0 if pg else 1):
                self._pi0_photons(q, vp(self.c[C_qpi0_pg if pg else C_qpi0_pp]))
            # The pi0 below the hadron grid decay at once.
            if pp and self._slow_pions_on():
                self._add(q, vp(self.oSlowPions.gamma), r)
        if pg and self.oProtonGamma.eta.active:
            self._add_had(q, vp(self.oProtonGamma.eta.qgam_E), r)
        if pp and self.process_pp and self.process_pp_emission:
            if (
                self.process_pp_emission_pi0_into_cascade
                and self.oProtonProton.eta.active
            ):
                self._add_had(q, vp(self.oProtonProton.eta.qgam_E), r)
            if self.oProtonProton.hyperons.active:
                self._add_had(q, vp(self.oProtonProton.hyperons.qgam_Y), r)
        # While kc_idle, the charm decays make no photons.
        if self.charm_decay_on() and not self.kc_idle:
            if pg:
                self._add_had(q, vp(self.c[C_qgma_Cpg]), r)
            if pp:
                self._add_had(q, vp(self.c[C_qgma_Cpp]), r)
        if all and self.in_hadrons_on():
            self._add_had(q, vp(self.c[C_qgma_Cin]), r)

    def _direct_pp_photons(self) -> Bool:
        """With these switches, the pp collisions make the photons of their
        pi0, not the pi0 themselves."""
        return (
            self.process_pp
            and self.process_pp_emission
            and not self.process_pp_emission_pi0_into_cascade
        )

    def _early_sources(mut self):
        """Some sources read only the photons and the e+- of the start of the
        step. They are e+e- annihilation, the e+- of triplet pair production, of
        photons in the field and of two photons, and the photons that scatter
        or make pairs in the gas. Only Calc_Lep and Calc_Phot change these
        densities. So the step posts these sources before its other stages, and
        Pass_Coeff_Lep waits for them. The photons in the field also need the
        photon source and loss rates of the last step, which Pass_Coeff_Phot
        replaces."""
        var t0 = self._tic()
        if self.pair_annihilation_active():
            var ends = self.oPairAnn.start_step(
                self.dat, self.dat.n[P_electrons], self.dat.n[P_positrons]
            )
            _run_or_post[ann_step_work](
                self.overlap, L_PAIR_ANN, self.oPairAnn, ends^, self.nthreads
            )
        else:
            self.oPairAnn.clear_internal_arrays(self.dat)
        self._toc(T_PAIR_ANN, t0)
        t0 = self._tic()
        if self.gas_annihilation_active():
            self.oGasAnn.flight(
                self.dat,
                self.dat.n[P_positrons],
                self._gas_electrons(),
                self.cold_ele,
                self.cold_pos,
            )
        else:
            self.oGasAnn.clear_internal_arrays(self.dat)
        self._toc(T_GAS_ANN, t0)
        t0 = self._tic()
        if self.triplet_active():
            # The job points to the densities, so the call passes them in place.
            var ends: List[Int]
            if self.process_merge_positrons_into_electrons:
                ends = self.oTPP.start_lep(
                    self.dat, self.dat.n[P_photons], self.dat.n[P_pairs], Vec()
                )
            else:
                ends = self.oTPP.start_lep(
                    self.dat,
                    self.dat.n[P_photons],
                    self.dat.n[P_electrons],
                    self.dat.n[P_positrons],
                )
            _run_or_post[tpp_lep_work](
                self.overlap, L_TRIPLET, self.oTPP, ends^, self.nthreads
            )
        else:
            self.oTPP.clear_internal_arrays(self.dat)
        self._toc(T_TRIPLET, t0)
        t0 = self._tic()
        if self.magnetic_pairs_on():
            self.oMagneticPairs.Calc_Magnetic_Pairs(
                self.dat,
                self.dat.n[P_photons],
                self.c[C_qgma],
                self.c[C_agma],
                self.rp.dt / T_SSC,
            )
        else:
            self.oMagneticPairs.clear_internal_arrays(self.dat)
        self._toc(T_MAGNETIC_PAIRS, t0)
        t0 = self._tic()
        if self.double_pairs_active():
            self.oDoublePairs.Calc_Double_Pairs(self.dat, self.dat.n[P_photons])
        else:
            self.oDoublePairs.clear_internal_arrays(self.dat)
        self._toc(T_DOUBLE_PAIRS, t0)
        if self.process_annihilation and self.process_annihilation_emission:
            if self.optimize_annihilation_pair_emission:
                self.oPair.Calc_Pair_Lep_OPT(self.dat)
            else:
                var ends = self.oPair.start_lep(self.dat)
                _run_or_post[pair_lep_work](
                    self.overlap, L_PAIRS, self.oPair, ends^, self.nthreads
                )
        var gas = List[Int]()
        if self.gas_compton_active():
            gas.append(0)
        else:
            clear(self.oGas.q_scat)
            clear(self.oGas.q_recoil)
        if self.gas_pair_active() and self.process_gas_pair_production_emission:
            gas.append(1)
        else:
            clear(self.oGas.q_pair)
        if self.cold_compton_on():
            gas.append(2)
        else:
            clear(self.oGas.q_rest_scat)
            clear(self.oGas.q_rest_recoil)
        self._hand_out[L_GAS](gas^)

    def _electron_synchrotron(mut self):
        var outs: Array[FPtr, N_LEP_IN] = [
            pd(self.c[C_qgma_sy]),
            pd(self.c[C_qgma_insy]),
            pd(self.c[C_qgma_bhsy]),
            pd(self.c[C_qgma_pairsy]),
            pd(self.c[C_qgma_pgsy]),
            pd(self.c[C_qgma_ppsy]),
            pd(self.c[C_qgma_tppsy]),
            pd(self.c[C_qgma_magsy]),
            pd(self.c[C_qgma_dblsy]),
            pd(self.c[C_qgma_gassy]),
            pd(self.c[C_qgma_dalsy]),
            pd(self.c[C_qgma_ndecsy]),
        ]
        self.oSyn.Calc_SY_Phot_Emit(
            self.dat,
            outs,
            self._lep_ins(),
            not self.process_parse_sed,
        )

    def _evolve_moving(
        mut self,
        rows: List[Evolution],
        mut below: List[Float64],
        mut saved: List[Vec],
    ) raises:
        """The solver takes the moves out of each bin j as a sink of rate R_j
        (slow_move). By the split of the bin's losses (LossSplit), the step
        moves D_j out of the bin. The moved e+- arrive in their target bins as
        a source z_j s_j, with s_j the shares of the bin's moves
        (SlowCompton.move_shares). With z_j dt = D_j, the step keeps the
        number of the e+-. The totals of a sink (the rows of all e-, all e+ or
        all e+-) take their own split. Each other row of the sink, a
        component, takes the totals' moves of a bin times its share of the
        bin (_moves_by_share). So the components add up to the totals, and
        none takes the rounding of the bins above, which a split of its own
        holds. Two ways reach the moves:
          * Where the moves take at most MOVES_AT_START of a bin in the step
            (rho = max_j R_j dt), the step guesses z_j = c_j R_j n0_j. This
            is the moves at its start times c_j, the ratio of the moves of
            the last step to those at its start (moves_ratio). The rows of
            the same sink share it, so the guess stays linear across them.
            One solution of the rows then gives the D_j. They differ from
            those of the z that solve the step by at most rho times the error
            of the guess. The moves below the grid take them. The bin takes
            back the rest of the difference, the e+- that the solver moved
            out but that did not arrive (_settle_moves). So the step needs no
            other solution.
          * Otherwise, or if the guess makes a bin give more e+- than it
            holds, the z solve the step (_solve_moves).
        The ratio c_j holds in a steady state, so both ways reach the same
        steady state. Where the split is exact, this state does not depend on
        the time step. In a change, the bins of the lowest energies relax
        within a step, so the moves at the start of a step lag by a step. The
        ratio takes out most of that lag.

        Measured: a box has an escape time of 1e4 s, and hard photons move the
        e+- of its lowest bins. Its steady number of e+- is the same to 2e-11
        at dt from 3 s (every step guesses) to 300 s (every step solves), and
        to 2e-8 at 3000 s. A closed box with the Coulomb losses in a gas keeps
        its number of e+- to 7 digits in steps of 3e4 s. In blazar_simple,
        take the cold e+- after one light-crossing time of the blob. They
        differ from a run with 100 times shorter steps by -7.6e-4 (e+) and
        -9.6e-5 (e-) of their number, in both ways. A guess without the
        ratio, with the moves below the grid at the guess, gave -1.9e-2 and
        -4.7e-3."""
        ref SC = self.oSlowCompton
        var dt = self.rp.dt / T_SSC
        var nl = self.dat.nbins_lep
        var lo = FIRST_LEPTON_BIN
        # Each row takes the moves' source into its own source.
        for r in range(len(rows)):
            for r2 in range(r):
                if rows[r2].q == rows[r].q:
                    raise Error("Calc_Lep: two rows of the e+- share a source")
        var K = List[Int]()
        var rho = 0.0
        for jj in range(len(SC.moves)):
            var j = SC.j_lo + jj
            if j >= lo and j <= nl - 2 and SC.move_sum[jj] > 0.0:
                K.append(jj)
                rho = max(rho, SC.move_sum[jj] * dt)
        var nk = len(K)
        var shares = List[VPtr](capacity=nk)
        var span = List[Tuple[Int, Int]](capacity=nk)
        var down = zeros(nk)
        comptime assert FIRST_LEPTON_BIN == 2, "SlowCompton.shares start there"
        for x in range(nk):
            shares.append(vp(SC.shares[K[x]]))
            span.append((SC.share_lo[K[x]], SC.share_hi[K[x]]))
            down[x] = SC.share_below[K[x]]
        # The rows of the same sink have the same rates. They share the ratio
        # of their totals, so that the step stays linear across them and the
        # components keep their sum.
        var total = List[Bool](capacity=len(rows))
        for r in range(len(rows)):
            var t = rows[r].target
            total.append(t == P_electrons or t == P_positrons or t == P_pairs)
        for r in range(len(rows)):
            var any_total = False
            for r2 in range(len(rows)):
                if rows[r2].a == rows[r].a and total[r2]:
                    any_total = True
            if not any_total:
                total[r] = True
        var n0 = List[Vec](length=len(rows), fill=Vec())
        var z = List[Vec](length=len(rows), fill=Vec())
        if len(saved) != 0:
            raise Error("_evolve_moving: saved must start empty")
        for _ in range(len(rows)):
            saved.append(Vec())
        var start = _MoveStart(
            Pointer(to=self).unsafe_origin_cast[MutUntrackedOrigin](),
            _read(rows),
            _read(K),
            _read(shares),
            _read(span),
            Pointer(to=n0).unsafe_origin_cast[MutUntrackedOrigin](),
            Pointer(to=saved).unsafe_origin_cast[MutUntrackedOrigin](),
            Pointer(to=z).unsafe_origin_cast[MutUntrackedOrigin](),
            rho <= MOVES_AT_START,
        )
        parallel_tasks[_start_work](start, len(rows), self.nthreads)
        var settled = False
        if rho <= MOVES_AT_START:
            self.evolve_group(rows)
            settled = self._settle_moves(rows, K, down, n0, total, z, below)
            if not settled:
                for r in range(len(rows)):
                    copy_into(self.dat.n[rows[r].target], n0[r])
                    copy_into(self.c[rows[r].q], saved[r])
        if not settled:
            self._solve_moves(
                rows, K, shares, span, down, n0, total, z, saved, below
            )
        for r in range(len(rows)):
            var a = rows[r].a
            var first = True
            for r2 in range(r):
                if rows[r2].a == a:
                    first = False
            if not first:
                continue
            while len(self.moves_ratio) <= a:
                self.moves_ratio.append(Vec())
            if len(self.moves_ratio[a]) != nl:
                self.moves_ratio[a] = Vec(length=nl, fill=1.0)
            for x in range(nk):
                var j = SC.j_lo + K[x]
                var moved = 0.0
                var start = 0.0
                for r2 in range(r, len(rows)):
                    if rows[r2].a == a and total[r2]:
                        moved += z[r2][x]
                        start += SC.move_sum[K[x]] * n0[r2][j]
                var c = 1.0
                if start > 0.0:
                    c = min(
                        max(moved / start, MOVES_RATIO_LOW), MOVES_RATIO_HIGH
                    )
                self.moves_ratio[a][j] = c

    def _first_hadron_photons(mut self):
        """An array of a process that is off is zero if a getter reads it, and
        otherwise the sums leave it out (Pass_Coeff_Phot)."""
        # While kc_idle, there are no kaons and charm hadrons and so no
        # emission.
        var kaons = self.any_kaons_evolved() and not self.kc_idle
        var charm = self.charm_evolved() and not self.kc_idle
        var parts = List[Int](capacity=ROOM)
        if self.process_proton_compton and self.process_proton_compton_emission:
            parts.append(29)
        if (
            kaons
            and self.process_kaon_compton
            and self.process_kaon_compton_emission
        ):
            parts.append(T_KAON_IC)
        else:
            clear(self.oHadIC.epsilonKIC)
        if (
            charm
            and self.process_charm_compton
            and self.process_charm_compton_emission
        ):
            parts.append(T_CHARM_IC)
        else:
            clear(self.oHadIC.epsilonCIC)
        if self.process_proton_syn and self.process_proton_syn_emission:
            parts.append(28)
        if kaons and self.process_kaon_syn and self.process_kaon_syn_emission:
            parts.append(T_KAON_SYN)
        else:
            clear(self.oSynP.epsilonsyK)
        if charm and self.process_charm_syn and self.process_charm_syn_emission:
            parts.append(T_CHARM_SYN)
        else:
            clear(self.oSynP.epsilonsyC)
        if self.process_photopion and self.process_photopion_photon_loss:
            parts.append(27)
        else:
            clear(self.oProtonGamma.pions.afPG_Rad)
        self.photon_pg_loss_gen = self.gen
        self._hand_out[L_FIRST_PHOTONS](parts^)

    def _gas_electrons(self) -> Float64:
        return self.rp.target_electron_density / N_SSC

    def _gas_part(mut self, part: Int):
        var t0 = self._tic()
        if part == 0:
            self.oGas.Calc_Compton(self.dat, self.dat.n[P_photons])
        elif part == 1:
            self.oGas.Calc_Pairs(self.dat, self.dat.n[P_photons])
        else:
            self.oGas.Calc_Compton_at_rest(self.dat, self.dat.n[P_photons])
        self._toc(T_GAS_PHOTONS, t0)

    def _gas_photon_sources(mut self):
        """The photon stage of this step takes the scattered photons
        (Pass_Coeff_Phot), so the photons that leave their bins are those that
        enter others."""
        clear(self.c[C_qegas])
        clear(self.c[C_qpgas])
        clear(self.c[C_qepgas])
        clear(self.c[C_qe_recoil])
        var pairs = (
            self.gas_pair_active() and self.process_gas_pair_production_emission
        )
        var recoil = fbool(
            self.gas_compton_active() and self.process_gas_compton_emission
        )
        var per_kick = self._cold_kicks()
        if recoil == 0.0 and not pairs and per_kick == 0.0:
            return
        self._add(C_qpgas, vp(self.oGas.q_pair))
        self._add(C_qegas, vp(self.oGas.q_recoil), recoil)
        # The recoils go back to the gas when they cool below the grid
        # (P_recoil_ele), so the step follows them apart.
        self._add(C_qe_recoil, vp(self.oGas.q_recoil), recoil)
        self._add_all(C_qegas, C_qpgas)
        # The step does not know the components of the cold e+-, so those that
        # the photons kick onto the grid join the gas component.
        var kick_e = per_kick * self.cold_ele
        var kick_p = per_kick * self.cold_pos
        self._add(C_qegas, vp(self.oGas.q_rest_recoil), kick_e)
        self._add(C_qpgas, vp(self.oGas.q_rest_recoil), kick_p)
        # The store loses what the grid gets. For a huge dt, the source of the
        # kicks, a rate, underflows, while the kicks of _cold_kicks take all of
        # the store.
        var got_e = 0.0
        var got_p = 0.0
        for i in range(self.dat.nbins_lep):
            got_e += self.oGas.q_rest_recoil[i] * kick_e
            got_p += self.oGas.q_rest_recoil[i] * kick_p
        var dtc = self.rp.dt / T_SSC
        self.cold_kick_ele = min(got_e * self.dat.dlnE * dtc, self.cold_ele)
        self.cold_kick_pos = min(got_p * self.dat.dlnE * dtc, self.cold_pos)
        self._add_all(C_qepgas, C_qegas, C_qpgas)
        self._add_all(C_qele, C_qegas)
        self._add_all(C_qpos, C_qpgas)
        if self.process_merge_positrons_into_electrons:
            self._add_all(C_qep, C_qepgas)

    def _hadron_photons(mut self):
        """_first_hadron_photons has the photons of the hadrons other than the
        pions and muons, so that the threads have work while the pions and
        muons evolve."""
        var parts = List[Int](capacity=ROOM)
        if self.process_pion_compton and self.process_pion_compton_emission:
            parts.append(31)
        if self.process_muon_compton and self.process_muon_compton_emission:
            parts.append(33)
        for k in [
            DALITZ_ALL,
            DALITZ_PG,
            DALITZ_PP,
            DALITZ_GG,
            PI0_HGG,
            PI0_LPP,
        ]:
            if k == DALITZ_ALL or self.process_parse_sed:
                parts.append(34 + 100 * k)
        if self.process_pion_syn and self.process_pion_syn_emission:
            parts.append(30)
        if self.process_muon_syn and self.process_muon_syn_emission:
            parts.append(32)
        self._hand_out[L_HAD_PHOTONS](parts^)

    def _held(
        self,
        split: LossSplit,
        terms: HeldTerms,
        j: Int,
        n0: Vec,
        target: Int,
        dt: Float64,
        ramp: Bool,
    ) -> Float64:
        ref n1 = self.dat.n[target]
        var g = split.ramp(j, n0[j + 1], n1[j + 1]) if ramp else 0.0
        return LossSplit.integral_of(terms, n0[j], n1[j], g, dt)

    def _lep_ins(self) -> Array[FPtr, N_LEP_IN]:
        var _r: Array[FPtr, N_LEP_IN] = [
            pd(self.dat.n[P_pairs]),
            pd(self.dat.n[P_pairs_in]),
            pd(self.dat.n[P_pairs_bh]),
            pd(self.dat.n[P_pairs_pair]),
            pd(self.dat.n[P_pairs_pg]),
            pd(self.dat.n[P_pairs_pp]),
            pd(self.dat.n[P_pairs_tpp]),
            pd(self.dat.n[P_pairs_mag]),
            pd(self.dat.n[P_pairs_dbl]),
            pd(self.dat.n[P_pairs_gas]),
            pd(self.dat.n[P_pairs_dal]),
            pd(self.dat.n[P_pairs_ndec]),
        ]
        return _r^

    def _lepton_cooling(self, solver: Int) -> Vec:
        ref S = self.S[self.cooling_solver(solver)]
        var nl = self.dat.nbins_lep
        var A = zeros(nl)
        for i in range(nl):
            var ci = self.c[C_Ae][i]
            if S.cooling_on:
                ci += S.Asy[i] + S.Aic[i]
            A[i] = -ci
        return A^

    def _loss_split(self, row: Evolution) -> LossSplit:
        """The split takes the rates of the step of the row, as
        _cooled_below_grid takes them."""
        return LossSplit(
            self.c[row.a],
            self._lepton_cooling(row.solver),
            self.S[self.cooling_solver(row.solver)].slow_move,
            FIRST_LEPTON_BIN,
            self.dat.nbins_lep,
            -c_expm1(-self.dat.dlnE),
            self.S[row.solver].threshold_esc_dom,
        )

    def _moves_by_share(
        self,
        rows: List[Evolution],
        K: List[Int],
        total: List[Bool],
        n0: List[Vec],
        mut D: List[Vec],
        made: List[Int] = List[Int](),
        splits: List[LossSplit] = List[LossSplit](),
    ):
        """All e+- of a bin move at the same rate. So a row that is not a total
        takes a share of the moves of the totals of its sink in a bin of K
        (_evolve_moving). The share is that of the row in the integral of their
        density over the step. The integral comes from the densities n0 at the
        start and self.dat.n at the end. It takes the change of the inflow from
        the bin above (_held). It is linear in the densities, so the rows add
        up to the totals. And the shares are exact where the inflow changes
        linearly in the step. The integral of a row of the sink can come out
        below 0, as at a steep front. All rows of the sink then take the
        integral for an inflow that does not change, which is at least 0. So no
        share is below 0, and the rows still add up. A part (is_pair_part) is
        in no sum, so it takes that integral alone, and the other rows do not
        depend on it. The totals' chain also passes moves down through bins
        that no row holds e+- in, as below a window of regime 4 that lost its
        pile-up. Such a bin takes the shares of the nearest bin above that
        holds some, from the bin above K on, so that the rows add up there too.
        A split of its own for each row also holds the rounding of the bins
        above. This rounding can outgrow the moves of the row in the tail of
        its spectrum (LossSplit.run). And the splits of the rows add up to that
        of the totals only to that rounding.

        Measured, in the bins above 1e-6 of the peak. In leptohadronic_all,
        the components of the pairs and the electrons of the neutron decay
        add up to the pairs to 2.1e-12 of a bin at every checkpoint (1.4e-12
        with gas Compton off). A ratio of the guess for each row keeps the
        sum only up to the errors of the guesses: it gave 6.2e-6 and 3.7e-6.
        A split for each row keeps it only up to the rounding and the clamps
        of the rows, which do not add up: it gave 1.6e-9 and 5.9e-9. In
        blazar_simple, the sum misses by 9.9e-15 (7.8e-14 above 1e-12 of the
        peak). In a box of injected e+- in photons at m_e c^2, at dt = 1e2,
        1e4 and 1e6 s, it misses by 1.1e-15 or less. There, a ratio for each
        row gave up to 2.3e-6, a split for each row 1.2e-13, and shares of
        the totals' z 3.4e-3 at 1e6 s.

        The next figures compare the shares with a split for each row, which
        is exact at the peak in regime 2 (every checkpoint). In
        leptohadronic_all, the injected pairs differ by at most 5.3e-4, the
        pairs of the gas by 1.4e-4, the electrons by 7e-8 and the photons by
        6e-8. The electrons differ through the cold e+-, as the recoils of gas
        Compton are a component of them. In exotic, the spectra differ by
        4.3e-9, and in blazar_simple by 5e-15. With an inflow that does not
        change in the step, the injected pairs and the pairs of the gas of
        leptohadronic_all differ by 1.4e-3 and 2.7e-4. The pairs of the gas
        of exotic differ by 3.2e-8."""
        ref SC = self.oSlowCompton
        var dt = self.rp.dt / T_SSC
        var w = zeros(len(rows))
        for r in range(len(rows)):
            if total[r]:
                continue
            var a = rows[r].a
            var lead = True
            for t in range(r):
                if rows[t].a == a and not total[t]:
                    lead = False
                    break
            if not lead:
                continue
            var first = -1
            for t in range(len(rows)):
                if total[t] and rows[t].a == a:
                    first = t
                    break
            # All rows of the sink share its rates.
            var known = -1
            for k in range(len(made)):
                if made[k] == first:
                    known = k
            var split = splits[
                known
            ].copy() if known >= 0 else self._loss_split(rows[first])
            var last_w = zeros(len(rows))
            var last_held = 0.0
            if len(K) > 0:
                var jt = SC.j_lo + K[len(K) - 1] + 1
                if jt <= self.dat.nbins_lep - 2:
                    var tt = split.held_terms(jt, dt)
                    for t in range(len(rows)):
                        if rows[t].a == a:
                            last_w[t] = self._held(
                                split, tt, jt, n0[t], rows[t].target, dt, False
                            )
                            if total[t]:
                                last_held += last_w[t]
            for xx in range(len(K)):
                var x = len(K) - 1 - xx
                var j = SC.j_lo + K[x]
                var terms = split.held_terms(j, dt)
                var ramp = True
                for t in range(len(rows)):
                    if rows[t].a == a:
                        w[t] = self._held(
                            split, terms, j, n0[t], rows[t].target, dt, True
                        )
                        ramp = ramp and (
                            w[t] >= 0.0 or is_pair_part(rows[t].target)
                        )
                for t in range(len(rows)):
                    if rows[t].a == a and (not ramp or w[t] < 0.0):
                        w[t] = self._held(
                            split, terms, j, n0[t], rows[t].target, dt, False
                        )
                var held = 0.0
                var gone = 0.0
                for t in range(len(rows)):
                    if total[t] and rows[t].a == a:
                        held += w[t]
                        gone += D[t][x]
                if held > 0.0:
                    last_held = held
                    for t in range(len(rows)):
                        if rows[t].a == a:
                            last_w[t] = w[t]
                elif gone != 0.0 and last_held > 0.0:
                    # The moves of an empty bin are inflow from above.
                    held = last_held
                    for t in range(len(rows)):
                        if rows[t].a == a:
                            w[t] = last_w[t]
                for t in range(len(rows)):
                    if rows[t].a == a and not total[t]:
                        D[t][x] = gone * (w[t] / held) if held > 0.0 else 0.0

    def _muon_to_pair_sources(
        mut self, muons: List[Int], qe: List[Int], qp: List[Int]
    ):
        """Without muons, the sources are the zeros that their decays give."""
        var on = self.process_muon_decay and self._sets_nonzero(muons, 4)
        var e = zeros(self.dat.nbins_lep)
        var p = zeros(self.dat.nbins_lep)
        var r = 1.0 / RATE_SSC
        for k in range(len(muons)):
            if k == 0 or qe[k] != qe[k - 1]:
                fill_zero(self.c[qe[k]])
                fill_zero(self.c[qp[k]])
            if on:
                self.oMuonDec.Calc_MUtoE(self.dat, muons[k], pd(e), pd(p))
                self._add_had(qe[k], vp(e), r)
                self._add_had(qp[k], vp(p), r)
        _ = e^
        _ = p^

    def _neutrino_part(mut self):
        """The rest of the step does not need the stages of the neutrinos."""
        try:
            var t0 = self._tic()
            self.Calc_Coeff_NU()
            self._toc(12, t0)
            t0 = self._tic()
            self.Pass_Coeff_NU()
            self._toc(13, t0)
            t0 = self._tic()
            self.Calc_NU()
            self._toc(14, t0)
        except e:
            self.neutrino_error = String(e)

    @staticmethod
    def _pair_component(k: Int) -> Int:
        """k follows the order of P_pairs_in_ele."""
        # A name after `case` would bind a new variable, not compare with it.
        comptime assert PAIR_MAG == 6 and PAIR_DBL == 7 and PAIR_DAL == 9
        match k:
            case 0:
                return P_pairs_in
            case 1:
                return P_pairs_bh
            case 2:
                return P_pairs_pair
            case 3:
                return P_pairs_pg
            case 5:
                return P_pairs_tpp
            case 6:
                return P_pairs_mag
            case 7:
                return P_pairs_dbl
            case 8:
                return P_pairs_gas
            case 9:
                return P_pairs_dal
            case _:
                return P_pairs_pp

    def _pair_muons(self, origin: Int) -> Bool:
        for d in range(N_AT_ONCE):
            if self.dchain[d] and at_once_origin(d) == origin:
                return True
        return (
            self.pchain[origin]
            or self.kaon_chain_evolved(origin)
            or self.charm_chain_evolved(origin)
        )

    def _photon_part(mut self, part: Int):
        """A part has the number of its profiler slot. The decay photons have
        several, which lie 100 apart."""
        var t0 = self._tic()
        var slot = part % 100
        if slot == 22:
            self._electron_synchrotron()
        elif slot == 23:
            self.oSyn.Calc_SY_Phot_Sink(self.dat)
        elif slot == 25:
            self.oComp.Calc_IC_Phot_Loss(self.dat, self._slow_top())
        elif slot == T_SLOW_COMPTON:
            self.oSlowCompton.photons_part(
                self.dat,
                self.dat.n[P_pairs],
                self.dat.n[P_photons],
                part // 100,
            )
        elif slot == 26:
            self.oPair.Calc_Pair_Phot(self.dat)
        elif slot == 27:
            self.oProtonGamma.Calc_PG_PhotonLoss(self.dat)
        elif slot == 28:
            self.oSynP.Calc_SY_PRO(self.dat)
        elif slot == 29:
            self.oHadIC.Calc_PIC(self.dat)
        elif slot == 30:
            self.oSynP.Calc_SY_Pi(self.dat)
        elif slot == 31:
            self.oHadIC.Calc_PiIC(self.dat)
        elif slot == 32:
            self.oSynP.Calc_SY_Mu(self.dat)
        elif slot == 33:
            self.oHadIC.Calc_MuIC(self.dat)
        elif slot == 34:
            if part // 100 < PI0_HGG:
                self._decay_photons(part // 100)
            else:
                self._pi0_part_photons(part // 100)
        elif slot == T_TRIPLET:
            if self.process_merge_positrons_into_electrons:
                self.oTPP.Calc_TPP_Phot_Sink(
                    self.dat, self.dat.n[P_pairs], Vec()
                )
            else:
                self.oTPP.Calc_TPP_Phot_Sink(
                    self.dat,
                    self.dat.n[P_electrons],
                    self.dat.n[P_positrons],
                )
        elif slot == T_BREMS_EMISSION:
            if self.process_merge_positrons_into_electrons:
                self.oGas.Calc_Brems_Phot(self.dat, self.dat.n[P_pairs], Vec())
            else:
                self.oGas.Calc_Brems_Phot(
                    self.dat,
                    self.dat.n[P_electrons],
                    self.dat.n[P_positrons],
                )
        elif slot == T_KAON_SYN:
            self.oSynP.Calc_SY_K(self.dat)
        elif slot == T_KAON_IC:
            self.oHadIC.Calc_KIC(self.dat)
        elif slot == T_CHARM_SYN:
            self.oSynP.Calc_SY_C(self.dat)
        elif slot == T_CHARM_IC:
            self.oHadIC.Calc_CIC(self.dat)
        else:
            debug_assert(False, "_photon_part: no such part")
        self._toc(slot, t0)

    def _pi0_decays(self) -> Bool:
        """Without pi0 and the nucleons that make the direct pp photons, the pi0
        decays make nothing."""
        return self.process_pion_decay and (
            self._pp_beam()
            or self._coeff_nonzero(C_qpi0)
            or self._coeff_nonzero(C_qpi0_pg)
            or self._coeff_nonzero(C_qpi0_pp)
        )

    def _pi0_part_photons(mut self, k: Int):
        """These photons have the conditions of _decay_photons, whose sets hold
        them too. With the direct photons of the pp collisions, the protons at
        low energies make no pi0 of their own (PPLowEnergy.sources)."""
        var q = C_qgma_pi0_Hgg if k == PI0_HGG else C_qgma_pi0_Lpp
        fill_zero(self.c[q])
        if not self.pi0_decay:
            return
        if k == PI0_HGG:
            if self.hadrons_gg_active():
                self._pi0_photons(q, vp(self.oGG.hadrons.q))
        elif self._slow_pions_on():
            self._pi0_photons(q, vp(self.oPPLow.qpi0))
            self._add(q, vp(self.oSlowPions.gamma), 1.0 / RATE_SSC)

    def _pi0_photons(mut self, q: Int, pi0: VPtr):
        var x = Vec()
        self.oPionDec.Calc_PItoG(self.dat, pi0[], self.pion_dalitz_on(), x)
        self._add_had(q, vp(x), 1.0 / RATE_SSC)
        _ = x^

    def _pi0_set_live(self, origin: Int) -> Bool:
        if origin == 0:
            return (
                (self.process_photopion and self.process_photopion_emission)
                or self.kaons_ev[0]
                or self.charm_ev[0]
                or self.charm_kaons_evolved(0)
            )
        return (
            (
                self.process_pp
                and self.process_pp_emission
                and self.process_pp_emission_pi0_into_cascade
            )
            or self.kaons_ev[1]
            or self.oProtonProton.hyperons.active
            or self.charm_ev[1]
            or self.charm_kaons_evolved(1)
        )

    def _pp_beam(self) -> Bool:
        return self._nonzero(P_protons) or (
            self.oProtonProton.neutrons.active and self._nonzero(P_neutrons)
        )

    def _raise_neutrino_error(self) raises:
        if self.neutrino_error.byte_length() > 0:
            raise Error(self.neutrino_error)

    def _set_slow_rates(mut self, k: Int, lo: Int, hi: Int):
        self.S[k].slow_lo = lo
        self.S[k].slow_hi = hi
        if hi > lo:
            self.S[k].slow_ic = self.oSlowCompton.A_cool.copy()
            self.S[k].slow_move = self.oSlowCompton.sink.copy()
        else:
            self.S[k].slow_move = Vec()

    def _sets_nonzero(self, firsts: List[Int], n: Int) -> Bool:
        for id in firsts:
            if self._block_nonzero(id, n):
                return True
        return False

    def _settle_moves(
        mut self,
        rows: List[Evolution],
        K: List[Int],
        down: Vec,
        n0: List[Vec],
        total: List[Bool],
        mut z: List[Vec],
        mut below: List[Float64],
    ) -> Bool:
        """The solver moved D_j out of the bin j. The share down[j] of them
        goes below the grid. The rest belongs in the grid, where
        z_j dt (1 - down[j]) arrived, so the bin takes back the difference.
        The source takes the same. So the balance of each bin, and the e+-
        that cool below the grid (_cooled_below_grid), stay those of the step
        of the solver. A part that gives more than it holds keeps 0 in the bin,
        so that the other e+- do not depend on it."""
        ref SC = self.oSlowCompton
        var dt = self.rp.dt / T_SSC
        var nl = self.dat.nbins_lep
        var nk = len(K)
        # The totals of the same sink and solver share the split.
        var lead = List[Int]()
        var splits = List[LossSplit]()
        var D = List[Vec](capacity=len(rows))
        var of = List[Tuple[Int, Int]]()
        for r in range(len(rows)):
            D.append(zeros(nk))
            if not total[r]:
                continue
            var k = -1
            for i in range(len(lead)):
                if (
                    rows[lead[i]].a == rows[r].a
                    and rows[lead[i]].solver == rows[r].solver
                ):
                    k = i
                    break
            if k < 0:
                k = len(lead)
                lead.append(r)
                splits.append(self._loss_split(rows[r]))
            of.append((r, k))
        var runs = _TotalRuns(
            Pointer(to=splits).unsafe_origin_cast[MutUntrackedOrigin](), dt, nl
        )
        for x in of:
            var r = x[0]
            runs.add(x[1], n0[r], self.dat.n[rows[r].target], self.c[rows[r].q])
        parallel_tasks[_total_work](runs, len(runs.split), self.nthreads)
        var t = 0
        for r in range(len(rows)):
            if total[r]:
                for x in range(nk):
                    D[r][x] = runs.moved[t][SC.j_lo + K[x]]
                t += 1
        self._moves_by_share(rows, K, total, n0, D, lead, splits)
        var back = List[Vec](capacity=len(rows))
        for r in range(len(rows)):
            var b = zeros(nk)
            for x in range(nk):
                var j = SC.j_lo + K[x]
                var d = (D[r][x] - z[r][x] * dt) * (1.0 - down[x])
                var left = self.dat.n[rows[r].target][j] + d
                if left < 0.0:
                    var number = 0.0
                    for i in range(nl):
                        number += n0[r][i]
                    if left < -MOVES_ROUNDING * number and not is_pair_part(
                        rows[r].target
                    ):
                        return False
                    d -= left
                b[x] = d
            back.append(b^)
        for r in range(len(rows)):
            var gone = 0.0
            for x in range(nk):
                var j = SC.j_lo + K[x]
                self.dat.n[rows[r].target][j] += back[r][x]
                self.c[rows[r].q][j] += back[r][x] / dt
                z[r][x] = D[r][x] / dt
                gone += D[r][x] * down[x]
            below[r] = gone
        return True

    def _slow_compton_cooling(mut self):
        var on = (
            self.slow_compton_active() and self.process_electron_compton_cooling
        )
        var lo = 0
        var hi = 0
        if on:
            self.oSlowCompton.leptons(self.dat, self.dat.n[P_photons])
            lo = self.oSlowCompton.j_lo
            hi = self.oSlowCompton.j_s
        else:
            self.oSlowCompton.any_moves = False
        for k in range(SA_e, SA_eppp + 1):
            self._set_slow_rates(k, lo, hi)
        for k in range(SA_eptpp, SA_erecoil + 1):
            self._set_slow_rates(k, lo, hi)

    def _slow_compton_detail(self) -> List[String]:
        var mb = Float64(self.oSlowCompton.kernel_bytes()) * 1e-6
        return [
            "exact kernel,",
            String(
                "bins ",
                self.oSlowCompton.j_lo,
                " to ",
                self.oSlowCompton.j_s - 1,
                ",",
            ),
            String(Int(mb + 0.5), " MB"),
        ]

    def _slow_compton_photon_rates(mut self, icl: Float64):
        """The source follows the e+- emission switch, and the sink follows the
        photon loss switch, as for AM3's inverse Compton."""
        clear(self.c[C_qgma_slow_compton])
        self.slow_loss_step = False
        self.cold_loss_step = False
        if not self.slow_compton_active():
            return
        var em = fbool(self.process_electron_compton_emission)
        self._take(C_qgma_slow_compton, vp(self.oSlowCompton.q_gamma), em)
        self._add(C_agma, vp(self.oSlowCompton.a_gamma), icl)
        self.slow_loss_step = icl > 0.0
        if self.cold_compton_on():
            self.cold_loss_step = icl > 0.0
            # The photons scatter on the store as the kicks drain it over the
            # step (_cold_kicks).
            var n = self.cold_mean * N_SSC
            self._add(C_qgma_slow_compton, vp(self.oGas.q_rest_scat), em * n)
            self._add(C_agma, vp(self.oGas.a_rest), icl * n)

    def _slow_top(self) -> Int:
        """AM3's inverse Compton takes the e+- from this bin up."""
        return self.oSlowCompton.j_s if self.slow_compton_active() else 0

    def _solve_moves(
        mut self,
        rows: List[Evolution],
        K: List[Int],
        shares: List[VPtr],
        span: List[Tuple[Int, Int]],
        down: Vec,
        n0: List[Vec],
        total: List[Bool],
        mut z: List[Vec],
        saved: List[Vec],
        mut below: List[Float64],
    ) raises:
        """A step of a row is linear in its source, so
        D_j = D_j(u) + sum_k z_k D_j(v_k). Here u is the step without the
        source of the moves, and v_k is the step of the source s_k alone, from
        no particles. These are k equations for the z of the k bins that the
        moves leave. In their matrix 1 - W, the column k of W adds up to less
        than 1 - b_k, with b_k the share of the moves of the bin k below the
        grid. The reason is that the moves cannot take out more e+- than the
        step of s_k brings in. The error of the split in a window of regime 3
        can break this. Such a column takes the bound
        (1 - b_k)(1 - (1 - e^-rho) / rho) of the moves of a source even in the
        step, below 1. So the elimination needs no pivots. A total takes D(u)
        from its split. The other rows of its sink take their share of the
        totals' D(u) at the densities of u (_moves_by_share). The equations
        are linear, so the rows still add up to the totals. A share of the
        totals' z misses the moves out of a bin that only the moves fill in
        the step, as u holds no e+- there."""
        ref SC = self.oSlowCompton
        var dt = self.rp.dt / T_SSC
        var nl = self.dat.nbins_lep
        var nk = len(K)
        var jobs = List[EvolveJob](capacity=len(rows))
        var shared = self._group_jobs(rows, False, jobs, G_MAIN, self.nthreads)
        if shared or len(jobs) != len(rows):
            raise Error("Calc_Lep: two rows of the e+- evolve the same density")
        # The rows of equal rates share the split and the steps of the shares.
        var lead = List[Int]()
        var class_of = List[Int](length=len(rows), fill=-1)
        for r in range(len(rows)):
            for c in range(len(lead)):
                if jobs[lead[c]].same_rates(jobs[r]):
                    class_of[r] = c
                    break
            if class_of[r] < 0:
                class_of[r] = len(lead)
                lead.append(r)
        var resp = List[Vec](capacity=len(lead) * nk)
        for _ in range(len(lead) * nk):
            resp.append(zeros(nl))
        for c in range(len(lead)):
            var sa = jobs[lead[c]].sa
            var cool = jobs[lead[c]].cool
            var a = jobs[lead[c]].a
            var A = jobs[lead[c]].A
            for x in range(nk):
                jobs.append(
                    EvolveJob(sa, cool, a, A, shares[x], vp(resp[c * nk + x]))
                )
        run_evolution(
            jobs, self.nthreads, self.groups[G_MAIN].steps, False, self.lanes
        )
        # The moves take an e+- out at a rate of at most rho / dt, and once at
        # most. A source even in the step brings an e+- in at a time t of the
        # step. The moves take it out with a chance of at most
        # 1 - e^-(rho (1 - t / dt)). Over the step, this chance is at most
        # most = 1 - (1 - e^-rho) / rho, below 1.
        var rho = 0.0
        for x in range(nk):
            rho = max(rho, SC.move_sum[K[x]] * dt)
        var most = 1.0 + c_expm1(-rho) / rho if rho > 0.0 else 0.0
        var moved = zeros(nl)
        var splits = List[LossSplit](capacity=len(lead))
        var lu = List[Vec](capacity=len(lead))
        for c in range(len(lead)):
            splits.append(self._loss_split(rows[lead[c]]))
            lu.append(zeros(nk * nk))
        var bins = List[Int](capacity=nk)
        for y in range(nk):
            bins.append(SC.j_lo + K[y])
        var cols = _MoveColumns(
            Pointer(to=splits).unsafe_origin_cast[MutUntrackedOrigin](),
            Pointer(to=resp).unsafe_origin_cast[MutUntrackedOrigin](),
            _read(shares),
            _read(span),
            Pointer(to=lu).unsafe_origin_cast[MutUntrackedOrigin](),
            _span_sums(shares, span),
            bins^,
            nl,
            dt,
            most,
        )
        var nw = len(lead) * cols.groups
        parallel_phases[_column_work](cols, [nw, nw + len(lead)], self.nthreads)
        for r in range(len(rows)):
            if not total[r]:
                continue
            var c = class_of[r]
            _ = splits[c].run[True](
                n0[r],
                self.dat.n[rows[r].target],
                self.c[rows[r].q],
                dt,
                nl - 2,
                moved,
            )
            for y in range(nk):
                # D(u) >= 0, except for rounding and for the error of the
                # split, like W in _MoveColumns.columns.
                z[r][y] = max(moved[SC.j_lo + K[y]], 0.0) / dt
        self._moves_by_share(rows, K, total, n0, z)
        var ends = _MoveRows(
            Pointer(to=z).unsafe_origin_cast[MutUntrackedOrigin](),
            Pointer(to=lu).unsafe_origin_cast[MutUntrackedOrigin](),
            Pointer(to=resp).unsafe_origin_cast[MutUntrackedOrigin](),
            _read(shares),
            _read(span),
            _read(saved),
            class_of.copy(),
            nk,
            nl,
            dt,
            down.copy(),
        )
        for r in range(len(rows)):
            ends.n.append(pd(self.dat.n[rows[r].target]))
            ends.q.append(pd(self.c[rows[r].q]))
        parallel_tasks[_row_work](ends, len(rows), self.nthreads)
        for r in range(len(rows)):
            below[r] = ends.below[r]
        # The tasks hold untracked pointers to these. So they live to here.
        _ = lu^
        _ = resp^
        _ = splits^

    def _split_merged_pairs(mut self):
        """In a bin without e- and e+ before the step, all pairs become e-. The
        merged pairs count as electrons, as AM3's switch puts it. The e- and e+
        getters follow the merged pairs, and the steps after the user switches
        off the merge go on from them. AM3 kept the e- and e+ of the last step
        before the merge, and the first step after it summed them into the
        pairs. So the pairs lost what the merged steps changed."""
        for i in range(self.dat.nbins_lep):
            var ne = self.dat.n[P_electrons][i]
            var npo = self.dat.n[P_positrons][i]
            var fe = ne / (ne + npo) if ne + npo > 0.0 else 1.0
            # Each share comes from its own particles. The difference 1 - fe
            # cancels where the e+ are rare, and is 0 below about 1e-16 of the
            # e-.
            var fp = npo / (ne + npo) if ne + npo > 0.0 else 0.0
            # The neutron-decay electrons stay electrons, because the step
            # evolves this component whole while the components are on. The code
            # splits the rest of the pairs, so that the components still add up
            # after the merge.
            var nd = 0.0
            if self.process_parse_sed:
                nd = min(self.dat.n[P_pairs_ndec][i], self.dat.n[P_pairs][i])
            self.dat.n[P_electrons][i] = fe * (self.dat.n[P_pairs][i] - nd) + nd
            self.dat.n[P_positrons][i] = fp * (self.dat.n[P_pairs][i] - nd)

    def _split_pair_components(mut self):
        """The step splits the pair components into e- and e+ again, for
        example when the user switches on pair annihilation again. The split
        leaves out the neutron-decay electrons, as _split_merged_pairs does."""
        for k in range(N_PAIR_COMP):
            var t = Self._pair_component(k)
            for i in range(self.dat.nbins_lep):
                # The neutron-decay electrons evolve whole, not in the halves.
                var ne = max(
                    self.dat.n[P_electrons][i] - self.dat.n[P_pairs_ndec][i],
                    0.0,
                )
                var npo = self.dat.n[P_positrons][i]
                var fe = ne / (ne + npo) if ne + npo > 0.0 else 0.5
                # Each share comes from its own particles, as in
                # _split_merged_pairs.
                var fp = npo / (ne + npo) if ne + npo > 0.0 else 0.5
                self.dat.n[P_pairs_in_ele + k][i] = fe * self.dat.n[t][i]
                self.dat.n[P_pairs_in_pos + k][i] = fp * self.dat.n[t][i]
        self.pair_halves_valid = True

    def _step_cold_pairs(
        mut self,
        feed_e: Float64,
        feed_p: Float64,
        rows: List[Evolution],
        T_ele: PartnerTerms,
        T_pos: PartnerTerms,
    ):
        """The cold e+- escape and dilute at the rates of the slowest e+- on
        the grid. The solver took the annihilations in flight at the cold
        densities of the start of the step. T_ele and T_pos are the terms of
        its step (LossSplit.partners). The exchange corrects them for the cold
        densities at the end of the step (GasAnnihilation.exchange). The rows
        of the e- and e+ (by their sinks C_ae_ele and C_ae_pos) keep their
        shares. So each annihilation takes one e+ and one e-."""
        var dt = self.rp.dt / T_SSC
        var a = self.c[C_ae][FIRST_LEPTON_BIN]
        var k = self.oGasAnn.k_rest
        var n_gas = self._gas_electrons()
        var x1: Float64
        var y1: Float64
        var xbar: Float64
        var mutual: Float64
        x1, y1, xbar, mutual = cold_pair_step(
            self.cold_pos - self.cold_kick_pos,
            self.cold_ele - self.cold_kick_ele,
            feed_p,
            feed_e,
            dt,
            a + k * n_gas,
            a,
            k,
            T_ele,
            T_pos,
            self.dat.dlnE,
        )
        self.oGasAnn.exchange(
            self.dat,
            T_ele,
            T_pos,
            y1,
            x1,
            dt,
            self.keep_ele,
            self.keep_pos,
            self.nthreads,
        )
        for row in rows:
            if row.a == C_ae_ele:
                _scale_by(self.dat.n[row.target], self.keep_ele)
            elif row.a == C_ae_pos:
                _scale_by(self.dat.n[row.target], self.keep_pos)
        self.cold_pos = x1
        self.cold_ele = y1
        # At dt = 0, the mutual rate is that of the end of the step.
        var rate = mutual / dt if dt > 0.0 else k * x1 * y1
        self.cold_rest_rate = k * n_gas * xbar + rate
        self.oGasAnn.rest(self.dat, self.cold_rest_rate)

    def _target_gas_rates(mut self):
        """For the getters and the energy estimates, the loss rates of a
        process that is off are zero, because such a process does not act."""
        self.oGas.set_density(
            self.dat,
            self.rp.pp_target_proton_density,
            self.rp.target_electron_density,
        )
        if not (
            self.bremsstrahlung_active() and self.process_bremsstrahlung_cooling
        ):
            clear(self.oGas.abrems)
        if not self.process_coulomb_losses:
            clear(self.oGas.acoul_pro)
            clear(self.oGas.acoul_lep)
        if not self.gas_compton_active():
            clear(self.oGas.ascat)
            clear(self.oGas.acomp)
        if not self.process_gas_pair_production:
            clear(self.oGas.apair)

    def _triplet_sources(mut self, tpp: Bool):
        clear(self.c[C_qetpp])
        clear(self.c[C_qptpp])
        clear(self.c[C_qeptpp])
        if not (tpp and self.process_triplet_pair_production_emission):
            return
        if self.process_merge_positrons_into_electrons:
            self._take(C_qeptpp, vp(self.oTPP.q_ele))
            self._add_all(C_qep, C_qeptpp)
            return
        self._take(C_qetpp, vp(self.oTPP.q_ele))
        self._take(C_qptpp, vp(self.oTPP.q_pos))
        self._add_all(C_qeptpp, C_qetpp, C_qptpp)
        self._add_all(C_qele, C_qetpp)
        self._add_all(C_qpos, C_qptpp)

    def _zero_block(mut self, q0: Int):
        for k in range(4):
            fill_zero(self.c[q0 + k])

    def add_slow_photon_loss(self, mut rate: Vec):
        """The getters report the sink of the last step, so it takes the gates
        of that step (_slow_compton_photon_rates)."""
        if not self.slow_loss_step:
            return
        ref a = self.oSlowCompton.a_gamma
        for i in range(min(len(rate), len(a))):
            rate[i] += a[i]
        if self.cold_loss_step:
            var n = self.cold_mean * N_SSC
            ref r = self.oGas.a_rest
            for i in range(min(len(rate), len(r))):
                rate[i] += r[i] * n

    def bremsstrahlung_active(self) -> Bool:
        return (
            self.process_bremsstrahlung
            and self.oGas.ready(self.dat)
            and self.oGas.brems_density() > 0.0
        )

    def Calc_Coeff_Lep(mut self):
        if self.verbose:
            print(" Calculate electron coefficient")
        if self.process_hadronic:
            # The totals take all muons, also with the components on. AM3 summed
            # the components, which miss injected and set particles (AM3 bug).
            # All muon sets decay with the muon decay switch. AM3 gave the
            # components the e+- of muon decay only with pion decay on too. So
            # after the user switched off pion decay, they missed those of the
            # muons left.
            var muons = List[Int](capacity=ROOM)
            var qe = List[Int](capacity=ROOM)
            var qp = List[Int](capacity=ROOM)
            muons.append(P_muon_plus_left)
            qe.append(C_qe_tot_dec)
            qp.append(C_qp_tot_dec)
            for o in range(2):
                if not (self.process_muon_decay and self._pair_muons(o)):
                    continue
                var first = len(muons)
                if self.pchain[o]:
                    muons.append(
                        P_muon_plus_left_pg if o == 0 else P_muon_plus_left_pp
                    )
                if self.kaon_chain_evolved(o):
                    muons.append(
                        P_muon_plus_left_Kpg if o == 0 else P_muon_plus_left_Kpp
                    )
                for d in range(N_AT_ONCE):
                    if self.dchain[d] and at_once_origin(d) == o:
                        muons.append(P_muon_plus_left_Epg + 4 * d)
                if self.charm_chain_evolved(o):
                    muons.append(
                        P_muon_plus_left_Cpg if o == 0 else P_muon_plus_left_Cpp
                    )
                for _ in range(first, len(muons)):
                    qe.append(C_qepg if o == 0 else C_qepp)
                    qp.append(C_qppg if o == 0 else C_qppp)
            if self.process_muon_decay and self.gchain:
                muons.append(P_muon_plus_left_gg)
                qe.append(C_qepair_gg)
                qp.append(C_qppair_gg)
            self._muon_to_pair_sources(muons, qe, qp)
        else:
            # No muons decay, so the totals are zero, not those of the last
            # step. AM3 with parse_sed on summed them from the zeroed
            # components.
            clear(self.c[C_qe_tot_dec])
            clear(self.c[C_qp_tot_dec])

    def Calc_Coeff_MU(mut self):
        """Without pion decay, the pion part of the muon sources is zero. AM3
        kept the last sources."""
        if self.verbose:
            print(" Calculate muon coefficient")
        comptime assert (
            P_pion_minus == P_pion_plus + 1
            and P_pion_minus_pg == P_pion_plus_pg + 1
            and P_pion_minus_pp == P_pion_plus_pp + 1
        )
        var pions = List[Int](capacity=ROOM)
        var blocks = List[Int](capacity=ROOM)
        pions.append(P_pion_plus)
        blocks.append(C_qmupl_tot_dec)
        if self.pchain[0]:
            pions.append(P_pion_plus_pg)
            blocks.append(C_qmupl_pg)
        if self.pchain[1]:
            pions.append(P_pion_plus_pp)
            blocks.append(C_qmupl_pp)
        if self.gchain:
            pions.append(P_pion_plus_gg)
            blocks.append(C_qmu_gg)
        for o in range(2):
            if self.kaon_chain_evolved(o):
                pions.append(P_pion_plus_Kpg if o == 0 else P_pion_plus_Kpp)
                blocks.append(C_qmu_Kpg if o == 0 else C_qmu_Kpp)
        for d in range(N_CHAINS):
            if self.dchain[d]:
                pions.append(P_pion_plus_Epg + 2 * d)
                blocks.append(C_qmu_Epg + 4 * d)
        for o in range(N_CHARM_ORIGINS):
            if self.charm_chain_evolved(o):
                pions.append(P_pion_plus_Cpg + 2 * o)
                blocks.append(C_qmu_Cpg + 4 * o)
        # Without pions, the sources are the zeros that their decays give.
        if self.process_pion_decay and self._sets_nonzero(pions, 2):
            var res = List[FPtr](capacity=ROOM)
            for q0 in blocks:
                for k in range(4):
                    res.append(pd(self.c[q0 + k]))
            self.oPionDec.Calc_PItoMU(self.dat, pions, res)
        else:
            for q0 in blocks:
                self._zero_block(q0)
        # The muons are unpolarized (QED keeps parity), so each helicity takes
        # half.
        comptime assert (
            C_qmupr_tot_dec == C_qmupl_tot_dec + 1
            and C_qmuml_tot_dec == C_qmupl_tot_dec + 2
            and C_qmumr_tot_dec == C_qmupl_tot_dec + 3
        )
        if self.muons_gg_active():
            for k in range(4):
                self._add(C_qmupl_tot_dec + k, vp(self.oGG.muons.q), 0.5)
                if self.gchain:
                    self._add(C_qmu_gg + k, vp(self.oGG.muons.q), 0.5)
        comptime assert (
            PR_MUPR == PR_MUPL + 1
            and PR_MUML == PR_MUPL + 2
            and PR_MUMR == PR_MUPL + 3
            and CP_MUPR == CP_MUPL + 1
            and CP_MUML == CP_MUPL + 2
            and CP_MUMR == CP_MUPL + 3
        )
        comptime cmu = CP_MUPL - CP_PIP
        comptime kmu = PR_MUPL - PR_PIP
        if not self.kc_idle:
            self._add_block(C_qmupl_tot_dec, C_qmupl_Kpg)
            self._add_block(C_qmupl_tot_dec, C_qmupl_Kpp)
            self._add_block(C_qmupl_tot_dec, C_qpip_Cpg + cmu)
            self._add_block(C_qmupl_tot_dec, C_qpip_Cpp + cmu)
            self._add_block(C_qmupl_tot_dec, C_qpip_KCpg + kmu)
            self._add_block(C_qmupl_tot_dec, C_qpip_KCpp + kmu)
            if self.in_hadrons_on():
                self._add_block(C_qmupl_tot_dec, C_qpip_Cin + cmu)
        for o in range(2):
            if self.kaon_chain_evolved(o):
                self._add_block(
                    C_qmu_Kpg if o == 0 else C_qmu_Kpp,
                    C_qmupl_Kpg if o == 0 else C_qmupl_Kpp,
                )
        for o in range(N_CHARM_ORIGINS):
            if self.charm_chain_evolved(o):
                var q0 = C_qmu_Cpg + 4 * o
                self._add_block(q0, C_qpip_Cpg + N_CPROD_HAD * o + cmu)
                self._add_block(q0, C_qpip_KCpg + N_KPROD_HAD * o + kmu)

    def Calc_Coeff_NU(mut self):
        if self.verbose:
            print(" Calculate neutrino coefficient")
        comptime assert (
            P_pion_minus == P_pion_plus + 1
            and P_muon_plus_right == P_muon_plus_left + 1
        )
        comptime assert (
            P_muon_minus_left == P_muon_plus_left + 2
            and P_muon_minus_right == P_muon_plus_left + 3
        )
        var pions = List[Int](capacity=ROOM)
        var muons = List[Int](capacity=ROOM)
        var blocks = List[Int](capacity=ROOM)
        var pblocks = List[Int](capacity=ROOM)
        pions.append(P_pion_plus)
        muons.append(P_muon_plus_left)
        blocks.append(C_qnue_tot_dec)
        pblocks.append(-1)
        if self.pchain[0]:
            pions.append(P_pion_plus_pg)
            muons.append(P_muon_plus_left_pg)
            blocks.append(C_qnue_pg)
            pblocks.append(C_qnum_pidec_pg)
        if self.pchain[1]:
            pions.append(P_pion_plus_pp)
            muons.append(P_muon_plus_left_pp)
            blocks.append(C_qnue_pp)
            pblocks.append(C_qnum_pidec_pp)
        if self.gchain:
            pions.append(P_pion_plus_gg)
            muons.append(P_muon_plus_left_gg)
            blocks.append(C_qnu_gg)
            pblocks.append(C_qnum_pidec_gg)
        for o in range(2):
            if self.kaon_chain_evolved(o):
                pions.append(P_pion_plus_Kpg if o == 0 else P_pion_plus_Kpp)
                muons.append(
                    P_muon_plus_left_Kpg if o == 0 else P_muon_plus_left_Kpp
                )
                blocks.append(C_qnu_Kpg if o == 0 else C_qnu_Kpp)
                pblocks.append(-1)
        for d in range(N_CHAINS):
            if self.dchain[d]:
                pions.append(P_pion_plus_Epg + 2 * d)
                muons.append(P_muon_plus_left_Epg + 4 * d)
                blocks.append(C_qnu_Epg + 4 * d)
                pblocks.append(-1)
        for o in range(N_CHARM_ORIGINS):
            if self.charm_chain_evolved(o):
                pions.append(P_pion_plus_Cpg + 2 * o)
                muons.append(P_muon_plus_left_Cpg + 4 * o)
                blocks.append(C_qnu_Cpg + 4 * o)
                pblocks.append(-1)
        self._decay_neutrino_sources(pions, muons, blocks, pblocks)
        self._slow_pion_neutrinos()
        if self.neutron_decay_on():
            self._add_all(C_qnuea_tot_dec, C_qnuea_ndec)
        if not self.kc_idle:
            self._add_block(C_qnue_tot_dec, C_qnue_Kpg)
            self._add_block(C_qnue_tot_dec, C_qnue_Kpp)
        comptime assert (
            PR_NUEB == PR_NUE + 1
            and PR_NUM == PR_NUE + 2
            and PR_NUMB == PR_NUE + 3
            and CP_NUEB == CP_NUE + 1
            and CP_NUM == CP_NUE + 2
            and CP_NUMB == CP_NUE + 3
        )
        if not self.kc_idle:
            self._add_block(C_qnue_tot_dec, C_qnue_Cpg)
            self._add_block(C_qnue_tot_dec, C_qnue_Cpp)
            self._add_block(C_qnue_tot_dec, C_qnue_KCpg)
            self._add_block(C_qnue_tot_dec, C_qnue_KCpp)
            if self.in_hadrons_on():
                self._add_block(C_qnue_tot_dec, C_qnue_Cin)
        for o in range(2):
            if self.kaon_chain_evolved(o):
                self._add_block(
                    C_qnu_Kpg if o == 0 else C_qnu_Kpp,
                    C_qnue_Kpg if o == 0 else C_qnue_Kpp,
                )
        for o in range(N_CHARM_ORIGINS):
            if self.charm_chain_evolved(o):
                var q0 = C_qnu_Cpg + 4 * o
                self._add_block(q0, C_qnue_Cpg + N_CPROD_NU * o)
                self._add_block(q0, C_qnue_KCpg + N_KPROD_NU * o)

    def Calc_Coeff_Phot(mut self):
        """The inverse-Compton emission of the e+- runs in parallel itself. The
        other parts of the e+- are independent of it and of each other, because
        each writes its own arrays (_photon_part). The profiler slots time each
        part, so with several threads the parts can add up to more than the
        stage."""
        if self.verbose:
            print(" Calculate photon coefficient")
        var t0 = self._tic()
        copy_into(self.c[C_qgma_inj], self.oInj.inj_photon)
        self._toc(21, t0)
        var parts = List[Int](capacity=ROOM)
        if self.process_electron_syn and self.process_electron_syn_emission:
            parts.append(22)
        else:
            # After a switch-off, these are zero, not those of the last step
            # (AM3 bug).
            for id in [
                C_qgma_sy,
                C_qgma_insy,
                C_qgma_bhsy,
                C_qgma_pairsy,
                C_qgma_pgsy,
                C_qgma_ppsy,
                C_qgma_tppsy,
                C_qgma_magsy,
                C_qgma_dblsy,
                C_qgma_gassy,
                C_qgma_dalsy,
                C_qgma_ndecsy,
            ]:
                fill_zero(self.c[id])
        if (
            self.bremsstrahlung_active()
            and self.process_bremsstrahlung_emission
        ):
            parts.append(T_BREMS_EMISSION)
        else:
            clear(self.oGas.q_gamma)
        if self.triplet_active():
            parts.append(T_TRIPLET)
        # The rates have the gate of Pass_Coeff_Phot and are zero while off,
        # because the getter reads them. AM3 computed them with the e+-
        # synchrotron off, and kept those of its last step with SSA.
        if self.process_electron_syn and self.process_ssa:
            parts.append(23)
        else:
            clear(self.oSyn.afsyG)
        if (
            self.process_electron_compton
            and self.process_compton_photon_energy_loss
        ):
            parts.append(25)
        else:
            clear(self.oComp.aficG)
        if self.slow_compton_active() and (
            self.process_electron_compton_emission
            or self.process_compton_photon_energy_loss
        ):
            # The parts run as tasks of their own, each on its own photon
            # bins.
            self.oSlowCompton.photons_begin(self.dat)
            for p in range(N_SLOW_PARTS):
                parts.append(T_SLOW_COMPTON + 100 * p)
        else:
            clear(self.oSlowCompton.q_gamma)
            clear(self.oSlowCompton.a_gamma)
        # The pair emission takes its number from these rates, also with the
        # photon loss off. AM3 refreshed them only with it on, so pairs came
        # from the rates of its last step, or none at all. The rates are zero
        # while the process is off. So the step after the user switches it on
        # again makes no pairs of rates before the switch-off.
        if self.process_annihilation and (
            self.process_annihilation_cooling
            or self.process_annihilation_emission
        ):
            parts.append(26)
        else:
            fill_zero(self.oPair.afpairG)
        self._hand_out[L_PHOTONS](parts^)
        t0 = self._tic()
        if (
            self.process_electron_compton
            and self.process_electron_compton_emission
        ):
            var outs: Array[FPtr, N_LEP_IN] = [
                pd(self.c[C_qgma_ic]),
                pd(self.c[C_qgma_inic]),
                pd(self.c[C_qgma_bhic]),
                pd(self.c[C_qgma_pairic]),
                pd(self.c[C_qgma_pgic]),
                pd(self.c[C_qgma_ppic]),
                pd(self.c[C_qgma_tppic]),
                pd(self.c[C_qgma_magic]),
                pd(self.c[C_qgma_dblic]),
                pd(self.c[C_qgma_gasic]),
                pd(self.c[C_qgma_dalic]),
                pd(self.c[C_qgma_ndecic]),
            ]
            self.oComp.Calc_IC_Phot_Rad(
                self.dat,
                outs,
                self._lep_ins(),
                not self.process_parse_sed,
                self._slow_top(),
            )
        else:
            for id in [
                C_qgma_ic,
                C_qgma_inic,
                C_qgma_bhic,
                C_qgma_pairic,
                C_qgma_pgic,
                C_qgma_ppic,
                C_qgma_tppic,
                C_qgma_magic,
                C_qgma_dblic,
                C_qgma_gasic,
                C_qgma_dalic,
                C_qgma_ndecic,
            ]:
                fill_zero(self.c[id])
        self._toc(24, t0)
        # Slot 35, "photon coeff: escape", stays 0. AM3 times there its
        # commented-out photon escape, which only the escape setters change.

    def Calc_Lep(mut self) raises:
        if self.verbose:
            print(" Calculate electrons/positrons")
        var rows = List[Evolution](capacity=ROOM)
        # Each charge has its own sink while a process annihilates the e+-.
        var ann = self.pair_annihilation_active() or (
            self.gas_annihilation_active()
        )
        var rows_e = List[Evolution](capacity=ROOM)
        var rows_p = List[Evolution](capacity=ROOM)
        var comps = List[Int](capacity=ROOM)

        def lep(solver: Int, target: Int, q: Int) {mut rows}:
            rows.append(Evolution(solver, target, C_ae, C_Ae, q, P_photons))

        var tpp = self.triplet_active()

        def comp(
            solver: Int, k: Int, target: Int, q: Int, qe: Int, qp: Int
        ) {mut, imm ann}:
            if not ann:
                lep(solver, target, q)
                return
            comps.append(k)
            rows_e.append(
                Evolution(
                    solver, P_pairs_in_ele + k, C_ae_ele, C_Ae, qe, P_photons
                )
            )
            rows_p.append(
                Evolution(
                    solver, P_pairs_in_pos + k, C_ae_pos, C_Ae, qp, P_photons
                )
            )

        if self.process_merge_positrons_into_electrons:
            lep(SA_ep, P_pairs, C_qep)
        else:
            rows.append(
                Evolution(
                    SA_e,
                    P_electrons,
                    C_ae_ele if ann else C_ae,
                    C_Ae,
                    C_qele,
                    P_photons,
                )
            )
            rows.append(
                Evolution(
                    SA_p,
                    P_positrons,
                    C_ae_pos if ann else C_ae,
                    C_Ae,
                    C_qpos,
                    P_photons,
                )
            )
        if self.process_parse_sed:
            comp(SA_epin, 0, P_pairs_in, C_qepin, C_qein, C_qpin)
            if self._live(P_pairs_pair, C_qeppair):
                comp(
                    SA_eppair,
                    2,
                    P_pairs_pair,
                    C_qeppair,
                    C_qepair_gg,
                    C_qppair_gg,
                )
            if self._live(P_pairs_bh, C_qepbh):
                comp(SA_epbh, 1, P_pairs_bh, C_qepbh, C_qebh, C_qpbh)
            if self._live(P_pairs_pg, C_qeppg):
                comp(SA_eppg, 3, P_pairs_pg, C_qeppg, C_qepg, C_qppg)
            if self._live(P_pairs_pp, C_qeppp):
                comp(SA_eppp, 4, P_pairs_pp, C_qeppp, C_qepp, C_qppp)
            # The component evolves also after the user switches off the
            # process, so that it escapes and cools like the pairs that it is
            # part of.
            if (
                tpp and self.process_triplet_pair_production_emission
            ) or self._nonzero(P_pairs_tpp):
                comp(SA_eptpp, 5, P_pairs_tpp, C_qeptpp, C_qetpp, C_qptpp)
            if self._live(P_pairs_mag, C_qep_mag):
                comp(
                    SA_epmag,
                    PAIR_MAG,
                    P_pairs_mag,
                    C_qep_mag,
                    C_qe_mag,
                    C_qp_mag,
                )
            if self._live(P_pairs_dbl, C_qep_dbl):
                comp(
                    SA_epdbl,
                    PAIR_DBL,
                    P_pairs_dbl,
                    C_qep_dbl,
                    C_qe_dbl,
                    C_qp_dbl,
                )
            if self._live(P_pairs_gas, C_qepgas):
                comp(SA_epgas, 8, P_pairs_gas, C_qepgas, C_qegas, C_qpgas)
            if self._live(P_pairs_dal, C_qep_dal):
                comp(
                    SA_epdal,
                    PAIR_DAL,
                    P_pairs_dal,
                    C_qep_dal,
                    C_qe_dal,
                    C_qp_dal,
                )
            # Neutron decay makes electrons only, so the step evolves them
            # whole, with the sink of the electrons.
            if self.neutron_decay_on() or self._nonzero(P_pairs_ndec):
                rows.append(
                    Evolution(
                        SA_endec,
                        P_pairs_ndec,
                        C_ae_ele if ann else C_ae,
                        C_Ae,
                        C_qe_ndec,
                        P_photons,
                    )
                )
        # The recoils of gas Compton are a part of the e- (P_recoil_ele). The
        # merge has no e- apart and no cold store, so the step then drops them.
        var recoil = -1
        if self.process_merge_positrons_into_electrons:
            fill_zero(self.dat.n[P_recoil_ele])
        elif self._live(P_recoil_ele, C_qe_recoil):
            recoil = len(rows)
            rows.append(
                Evolution(
                    SA_erecoil,
                    P_recoil_ele,
                    C_ae_ele if ann else C_ae,
                    C_Ae,
                    C_qe_recoil,
                    P_photons,
                )
            )
        if len(comps) > 0 and not self.pair_halves_valid:
            self._split_pair_components()
        for row in rows_e:
            rows.append(row)
        for row in rows_p:
            rows.append(row)
        var cold = self.cold_pairs_on()
        if cold:
            copy_into(self.cold_n0_ele, self.dat.n[P_electrons])
            copy_into(self.cold_n0_pos, self.dat.n[P_positrons])
            copy_into(self.cold_n0_recoil, self.dat.n[P_recoil_ele])
        # The totals set the moves of the other rows, so the components keep
        # their sum (_evolve_moving).
        var below = List[Float64](length=len(rows), fill=0.0)
        var saved = List[Vec]()
        if self.oSlowCompton.any_moves and self.rp.dt > 0.0:
            self._evolve_moving(rows, below, saved)
        else:
            self.evolve_group(rows)
        var feed_e = 0.0
        var feed_p = 0.0
        var T_ele = PartnerTerms()
        var T_pos = PartnerTerms()
        if cold:
            feed_e = self._cold_partners(
                SA_e,
                P_electrons,
                C_ae_ele if ann else C_ae,
                C_qele,
                self.cold_n0_ele,
                self.oGasAnn.guess_pos,
                T_ele,
            )
            feed_p = self._cold_partners(
                SA_p,
                P_positrons,
                C_ae_pos if ann else C_ae,
                C_qpos,
                self.cold_n0_pos,
                self.oGasAnn.guess_ele,
                T_pos,
            )
            for r in range(len(rows)):
                if rows[r].target == P_electrons:
                    feed_e += below[r]
                elif rows[r].target == P_positrons:
                    feed_p += below[r]
            if recoil >= 0:
                # The recoils that reach the bottom of the grid go back to
                # the gas, which the step holds at a fixed density (the value
                # of set_target_electron_density). A feed below 0 from
                # rounding counts as 0.
                var back = (
                    self._cooled_below_grid(
                        SA_erecoil,
                        P_recoil_ele,
                        C_ae_ele if ann else C_ae,
                        C_qe_recoil,
                        self.cold_n0_recoil,
                    )
                    + below[recoil]
                )
                feed_e = max(feed_e - back, 0.0)
        # The getters read the sources without the source of the moves.
        for r in range(len(saved) - 1, -1, -1):
            swap(self.c[rows[r].q], saved[r])
        if cold:
            self._step_cold_pairs(
                feed_e * self.dat.dlnE,
                feed_p * self.dat.dlnE,
                rows,
                T_ele,
                T_pos,
            )
        else:
            self.cold_ele = 0.0
            self.cold_pos = 0.0
            self.cold_rest_rate = 0.0
        if len(comps) > 0:
            for k in comps:
                self._add_densities(
                    self._pair_component(k),
                    P_pairs_in_ele + k,
                    P_pairs_in_pos + k,
                )
        # The halves follow the components only while they evolve apart. In a
        # step without the components, neither changes.
        if self.process_parse_sed:
            self.pair_halves_valid = ann
        if self.process_merge_positrons_into_electrons:
            self._split_merged_pairs()
        else:
            self._add_densities(P_pairs, P_electrons, P_positrons)

    def Calc_MU(mut self) raises:
        if self.verbose:
            print(" Calculate muons")
        comptime assert SA_MpL_pg == SA_MpL + 4 and SA_MpL_pp == SA_MpL + 8
        comptime assert (
            P_muon_plus_left_pg == P_muon_plus_left + 4
            and C_qmupl_pg == C_qmupl + 4
        )
        var rows = List[Evolution](capacity=ROOM)
        self._block_rows(
            rows, 0, SA_MpL, P_muon_plus_left, C_qmupl, C_amu, C_Amu
        )
        if self.pchain[0]:
            self._block_rows(
                rows, 1, SA_MpL, P_muon_plus_left, C_qmupl, C_amu, C_Amu
            )
        if self.pchain[1]:
            self._block_rows(
                rows, 2, SA_MpL, P_muon_plus_left, C_qmupl, C_amu, C_Amu
            )
        if self.gchain:
            self._block_rows(
                rows, 0, SA_MpL_gg, P_muon_plus_left_gg, C_qmu_gg, C_amu, C_Amu
            )
        for o in range(2):
            if self.kaon_chain_evolved(o):
                self._block_rows(
                    rows,
                    0,
                    SA_MpL_Kpg if o == 0 else SA_MpL_Kpp,
                    P_muon_plus_left_Kpg if o == 0 else P_muon_plus_left_Kpp,
                    C_qmu_Kpg if o == 0 else C_qmu_Kpp,
                    C_amu,
                    C_Amu,
                )
        for d in range(N_CHAINS):
            if self.dchain[d]:
                self._block_rows(
                    rows,
                    0,
                    SA_MpL_Epg + 4 * d,
                    P_muon_plus_left_Epg + 4 * d,
                    C_qmu_Epg + 4 * d,
                    C_amu,
                    C_Amu,
                )
        for o in range(N_CHARM_ORIGINS):
            if self.charm_chain_evolved(o):
                self._block_rows(
                    rows,
                    0,
                    SA_MpL_Cpg if o == 0 else SA_MpL_Cpp,
                    P_muon_plus_left_Cpg + 4 * o,
                    C_qmu_Cpg + 4 * o,
                    C_amu,
                    C_Amu,
                )
        self.evolve_group(rows, skip_empty=True)

    def Calc_NU(mut self) raises:
        if self.verbose:
            print(" Calculate neutrinos")
        comptime assert SA_nue_pg == SA_nue + 4 and SA_nue_pp == SA_nue + 8
        comptime assert (
            P_neutrino_el_pg == P_neutrino_el + 4 and C_qnue_pg == C_qnue + 4
        )
        var rows = List[Evolution](capacity=ROOM)
        self._block_rows(rows, 0, SA_nue, P_neutrino_el, C_qnue, C_anu, C_Anu)
        if self.pchain[0]:
            self._block_rows(
                rows, 1, SA_nue, P_neutrino_el, C_qnue, C_anu, C_Anu
            )
            self._pion_decay_rows(
                rows, SA_num_pidec_pg, P_neutrino_mu_pidec_pg, C_qnum_pidec_pg
            )
        if self.pchain[1]:
            self._block_rows(
                rows, 2, SA_nue, P_neutrino_el, C_qnue, C_anu, C_Anu
            )
            self._pion_decay_rows(
                rows, SA_num_pidec_pp, P_neutrino_mu_pidec_pp, C_qnum_pidec_pp
            )
        if self.gchain:
            self._block_rows(
                rows, 0, SA_nue_gg, P_neutrino_el_gg, C_qnu_gg, C_anu, C_Anu
            )
            self._pion_decay_rows(
                rows, SA_num_pidec_gg, P_neutrino_mu_pidec_gg, C_qnum_pidec_gg
            )
        # The anti-nu_e component of neutron decay evolves also after the user
        # switches off the process. So it escapes like the neutrinos that it is
        # part of.
        if self.process_parse_sed and (
            self.neutron_decay_on() or self._nonzero(P_neutrino_el_anti_ndec)
        ):
            rows.append(
                Evolution(
                    SA_nueA_ndec,
                    P_neutrino_el_anti_ndec,
                    C_anu,
                    C_Anu,
                    C_qnuea_ndec,
                    P_photons_on_had_grid,
                )
            )
        for o in range(2):
            if self.kaon_chain_evolved(o):
                self._block_rows(
                    rows,
                    0,
                    SA_nue_Kpg if o == 0 else SA_nue_Kpp,
                    P_neutrino_el_Kpg if o == 0 else P_neutrino_el_Kpp,
                    C_qnu_Kpg if o == 0 else C_qnu_Kpp,
                    C_anu,
                    C_Anu,
                )
        for d in range(N_CHAINS):
            if self.dchain[d]:
                self._block_rows(
                    rows,
                    0,
                    SA_nue_Epg + 4 * d,
                    P_neutrino_el_Epg + 4 * d,
                    C_qnu_Epg + 4 * d,
                    C_anu,
                    C_Anu,
                )
        for o in range(N_CHARM_ORIGINS):
            if self.charm_chain_evolved(o):
                self._block_rows(
                    rows,
                    0,
                    SA_nue_Cpg if o == 0 else SA_nue_Cpp,
                    P_neutrino_el_Cpg + 4 * o,
                    C_qnu_Cpg + 4 * o,
                    C_anu,
                    C_Anu,
                )
        # The step evolves the nu_tau and anti-nu_tau of the charm decay chains
        # with or without the components, because no total holds them. The same
        # holds for those that the user sets or injects. The part from bottom
        # hadrons is a component.
        comptime assert CP_NUTB == CP_NUT + 1
        comptime nut = CP_NUT - CP_NUE
        for o in range(N_CHARM_ORIGINS):
            var on = self.charm_chain_evolved(o)
            if o != O_BPP:
                on = self.charm_kaons_evolved(o) or self._charm_tau_nonzero(o)
            if on:
                for k in range(2):
                    rows.append(
                        Evolution(
                            (SA_nutau_Cpg if o == 0 else SA_nutau_Cpp) + k,
                            P_neutrino_tau_Cpg + 2 * o + k,
                            C_anu,
                            C_Anu,
                            C_qnue_Cpg + N_CPROD_NU * o + nut + k,
                            P_photons_on_had_grid,
                        )
                    )
        if self.oInj.in_used:
            for k in range(2):
                rows.append(
                    Evolution(
                        SA_nutau_Cpg + k,
                        P_neutrino_tau_in + k,
                        C_anu,
                        C_Anu,
                        C_qnut_in + k,
                        P_photons_on_had_grid,
                    )
                )
        self.evolve_group(rows, skip_empty=True, g=G_NEUTRINOS)

    def Calc_Phot(mut self) raises:
        if self.verbose:
            print(" Calculate photons")
        var rows = List[Evolution](capacity=ROOM)

        def comp(solver: Int, target: Int, q: Int) {mut rows}:
            rows.append(Evolution(solver, target, C_agma, C_Agma, q, P_photons))

        comp(SA_g, P_photons, C_qgma)
        if self.process_parse_sed:
            comp(SA_ginsy, P_photons_insy, C_qgma_insy)
            comp(SA_ginic, P_photons_inic, C_qgma_inic)
            comp(SA_gbhsy, P_photons_bhsy, C_qgma_bhsy)
            comp(SA_gbhic, P_photons_bhic, C_qgma_bhic)
            comp(SA_gpairsy, P_photons_pairsy, C_qgma_pairsy)
            comp(SA_gpairic, P_photons_pairic, C_qgma_pairic)
            comp(SA_gpgsy, P_photons_pgsy, C_qgma_pgsy)
            comp(SA_gpgic, P_photons_pgic, C_qgma_pgic)
            comp(SA_gppsy, P_photons_ppsy, C_qgma_ppsy)
            comp(SA_gppic, P_photons_ppic, C_qgma_ppic)
            comp(SA_gpi0_pg, P_photons_pi0_pg, C_qgma_pi0_pg)
            comp(SA_gpi0_pp, P_photons_pi0_pp, C_qgma_pi0_pp)
            comp(SA_gpsy, P_photons_psy, C_qgma_psy)
            comp(SA_gpic, P_photons_pic, C_qgma_pic)
            comp(SA_gpisy, P_photons_pisy, C_qgma_pisy)
            comp(SA_gpiic, P_photons_piic, C_qgma_piic)
            comp(SA_gmusy, P_photons_musy, C_qgma_musy)
            comp(SA_gmuic, P_photons_muic, C_qgma_muic)
            comp(SA_ginj, P_photons_inj, C_qgma_inj)
        comp(SA_g1, P_photons_except_injected, C_qgma1)
        if self.process_parse_sed:
            # The component evolves also after the user switches off the
            # process, so that it escapes like the photons that it is part of.
            if self._live(P_photons_slow_compton, C_qgma_slow_compton):
                comp(
                    SA_gslow_compton,
                    P_photons_slow_compton,
                    C_qgma_slow_compton,
                )
            if self.pair_annihilation_active() or self._nonzero(
                P_photons_pair_ann
            ):
                comp(SA_gpair_ann, P_photons_pair_ann, C_qgma_pair_ann)
            # The step evolves the e+- of the triplet pairs and of neutron decay
            # also after the user switches off their process, and these e+-
            # radiate.
            if self._live(P_photons_tppsy, C_qgma_tppsy):
                comp(SA_gtppsy, P_photons_tppsy, C_qgma_tppsy)
            if self._live(P_photons_tppic, C_qgma_tppic):
                comp(SA_gtppic, P_photons_tppic, C_qgma_tppic)
            if self._live(P_photons_magsy, C_qgma_magsy):
                comp(SA_gmagsy, P_photons_magsy, C_qgma_magsy)
            if self._live(P_photons_magic, C_qgma_magic):
                comp(SA_gmagic, P_photons_magic, C_qgma_magic)
            if self._live(P_photons_dblsy, C_qgma_dblsy):
                comp(SA_gdblsy, P_photons_dblsy, C_qgma_dblsy)
            if self._live(P_photons_dblic, C_qgma_dblic):
                comp(SA_gdblic, P_photons_dblic, C_qgma_dblic)
            if self._live(P_photons_pi0_gg, C_qgma_pi0_gg):
                comp(SA_gpi0_gg, P_photons_pi0_gg, C_qgma_pi0_gg)
            if self._live(P_photons_pi0_Hgg, C_qgma_pi0_Hgg):
                comp(SA_gpi0_Hgg, P_photons_pi0_Hgg, C_qgma_pi0_Hgg)
            if self._live(P_photons_brems, C_qgma_brems):
                comp(SA_gbrems, P_photons_brems, C_qgma_brems)
            if self._live(P_photons_gas_ann, C_qgma_gas_ann):
                comp(SA_ggas_ann, P_photons_gas_ann, C_qgma_gas_ann)
            if self._live(P_photons_gas_compton, C_qgma_gas_compton):
                comp(SA_ggas_compton, P_photons_gas_compton, C_qgma_gas_compton)
            if self._live(P_photons_gassy, C_qgma_gassy):
                comp(SA_ggassy, P_photons_gassy, C_qgma_gassy)
            if self._live(P_photons_gasic, C_qgma_gasic):
                comp(SA_ggasic, P_photons_gasic, C_qgma_gasic)
            if self._live(P_photons_pi0_Lpp, C_qgma_pi0_Lpp):
                comp(SA_gpi0_Lpp, P_photons_pi0_Lpp, C_qgma_pi0_Lpp)
            if self._live(P_photons_dalsy, C_qgma_dalsy):
                comp(SA_gdalsy, P_photons_dalsy, C_qgma_dalsy)
            if self._live(P_photons_dalic, C_qgma_dalic):
                comp(SA_gdalic, P_photons_dalic, C_qgma_dalic)
            if self._live(P_photons_ndecsy, C_qgma_ndecsy):
                comp(SA_gndecsy, P_photons_ndecsy, C_qgma_ndecsy)
            if self._live(P_photons_ndecic, C_qgma_ndecic):
                comp(SA_gndecic, P_photons_ndecic, C_qgma_ndecic)
            if self.any_kaons_evolved() or self._nonzero(P_photons_ksy):
                comp(SA_gksy, P_photons_ksy, C_qgma_ksy)
            if self.any_kaons_evolved() or self._nonzero(P_photons_kic):
                comp(SA_gkic, P_photons_kic, C_qgma_kic)
            if self.charm_evolved() or self._nonzero(P_photons_csy):
                comp(SA_gcsy, P_photons_csy, C_qgma_csy)
            if self.charm_evolved() or self._nonzero(P_photons_cic):
                comp(SA_gcic, P_photons_cic, C_qgma_cic)
        self.evolve_group(rows)

    def cold_compton_on(self) -> Bool:
        return (
            self.slow_compton_active()
            and self.cold_pairs_on()
            and self.oGas.compton_ready(self.dat)
        )

    def cold_pairs_on(self) -> Bool:
        """The step follows the cold e+- below the lepton grid while a process
        acts on them. Otherwise they leave, as in AM3. With the positrons merged
        into the electrons, the step cannot tell the charges apart, so they
        leave too."""
        return self.gas_annihilation_active()

    def double_pairs_active(self) -> Bool:
        return self.process_double_pair_production and self.oDoublePairs.ready(
            self.dat
        )

    def estimate_maximum_lepton_energy(mut self):
        if self.verbose:
            print("estimating maximum lepton energy")
        var nl = self.dat.nbins_lep
        var total_loss = zeros(nl)
        var sy = fbool(
            self.process_electron_syn and self.process_electron_syn_cooling
        )
        var ic = fbool(
            self.process_electron_compton
            and self.process_electron_compton_cooling
        )
        var adi = fbool(self.process_adiabatic_cooling) * Expansion.AAdiLep(
            self.rp
        )
        # The estimate takes the triplet pair-production loss, which the e+-
        # cooling of Pass_Coeff_Lep has too.
        var tpp = self.triplet_active()
        var tco = fbool(tpp and self.process_triplet_pair_production_cooling)
        # AM3 used SA_e, which AM3 does not evolve with the positrons merged. So
        # AM3 had no cooling here (AM3 bug).
        var k = self.pair_solver()
        # The estimate has no synchrotron term while it is off. syn_rates keeps
        # the switch of the last step. So after a switch-off in a field above
        # about 6e151 G, its rates are infinite, and 0 * inf is NaN.
        var asy = self.S[k].syn_rates(self.rp.mag_field)
        # The loss takes the extra cooling, which the e+- cooling has too. AM3
        # left it out.
        for i in range(nl):
            total_loss[i] = (
                (-sy * asy[i] if sy > 0.0 else 0.0)
                - ic * self.S[k].Aic[i]
                - adi
                - self.oExtraCool.AExtraCoolE[i]
            )
            if tpp:
                total_loss[i] += tco * self.oTPP.eloss[i]
            total_loss[i] += self.oGas.abrems[i] + self.oGas.acoul_lep[i]
        var imax = 0
        while (
            imax < nl
            and self.oAcc.AAClepBohm(self.rp, self.dat, imax)
            >= total_loss[imax]
        ):
            imax += 1
        # If acceleration wins on the whole grid, the C++ code reads one element
        # past the end of egrid_lep. The code here uses the next grid point
        # instead.
        self.rp.estimated_electron_emax = (
            self.dat.grid_energy(imax) * MASS_E * 1e9
        )

    def estimate_maximum_proton_energy(mut self):
        if self.verbose:
            print("estimating maximum proton energy")
        var nh = self.dat.nbins_had
        var total_loss = zeros(nh)
        var sy = fbool(
            self.process_proton_syn and self.process_proton_syn_cooling
        )
        var ic = fbool(
            self.process_proton_compton and self.process_proton_compton_cooling
        )
        var adi = fbool(self.process_adiabatic_cooling) * Expansion.AAdiHad(
            self.rp
        )
        var pg = fbool(
            self.process_photopion and self.process_photopion_cooling
        )
        # The pp loss comes from the steps with the hadronic processes. After a
        # switch-off during a run, the estimate keeps the loss of their last
        # step, as AM3 does (app_set, at the density now, as below). Before
        # their first step since the last clear, it has no pp loss, as a fresh
        # object without them. (The loss at the density now came from the
        # kernels of an init_kernels with them, which stay.)
        var pp = fbool(
            self.process_pp
            and self.process_pp_cooling
            and (self.process_hadronic or self.oProtonProton.app_set)
        )
        var bh = fbool(
            self.process_bethe_heitler and self.process_bethe_heitler_cooling
        )
        # The estimate has no synchrotron term while it is off, as for the e+-.
        var asy = self.S[SA_proton].syn_rates(self.rp.mag_field)
        # The estimate takes the pp loss at the target density now, as it takes
        # the synchrotron loss at the field now. APP_PRO holds the loss at the
        # density of the last step. AM3 read APP_PRO, so a density set between
        # steps acted a step late. At another density, the loss takes the
        # switches of APP_PRO, so a switch lags one step whatever the density
        # is. So the estimate has no pp loss if pp cooling was off.
        var app = Vec()
        var n_pp = self.rp.pp_target_proton_density
        var pp_now = (
            pp > 0.0
            and self.oProtonProton.app_on
            and n_pp != self.oProtonProton.app_density
        )
        if pp_now:
            self.oProtonProton.proton_loss_into(app, n_pp, kept=True)
            pp_now = len(app) == nh
        if not pp_now:
            app = self.oProtonProton.APP_PRO.copy()
        self.oProtonProton.add_neutron_loss(app, n_pp)
        # The loss takes the extra cooling, which the proton cooling has too.
        # AM3 left it out.
        for i in range(nh):
            total_loss[i] = (
                (-sy * asy[i] if sy > 0.0 else 0.0)
                - ic * self.S[SA_proton].Aic[i]
                - adi
                + pg * self.oProtonGamma.pions.afPG_PRO[i]
                - pp * app[i]
                - bh * self.oBH.ABHHadP[i]
                - self.oExtraCool.AExtraCoolPRO[i]
            ) + self.oGas.acoul_pro[i]
        var imax = 0
        while (
            imax < nh
            and self.oAcc.AAChadBohm(self.rp, self.dat, imax)
            >= total_loss[imax]
        ):
            imax += 1
        self.rp.estimated_proton_emax = self.dat.grid_energy(imax) * 1e9

    def gas_annihilation_active(self) -> Bool:
        return (
            self.process_gas_annihilation
            and not self.process_merge_positrons_into_electrons
            and self.oGasAnn.ready(self.dat)
        )

    def gas_compton_active(self) -> Bool:
        """Like the other processes, gas Compton switched on after an
        init_kernels without it stays off until the next init_kernels."""
        return (
            self.process_gas_compton
            and self.gas_compton_at_init
            and self.oGas.compton_ready(self.dat)
            and self.oGas.n_e > 0.0
        )

    def gas_pair_active(self) -> Bool:
        return (
            self.process_gas_pair_production
            and self.oGas.pair_ready(self.dat)
            and self.oGas.brems_density() > 0.0
        )

    def magnetic_pairs_on(self) -> Bool:
        """The process is the counterpart of the quantum regime of the
        synchrotron emission and needs it. For e+- of chi above 1, the classical
        spectrum has photons of more than the energy of the e+-. With the
        pairs of such photons, the energy per particle grows without end. For
        example, e+- of chi = 30 lose 78 % of their energy off the top of the
        grid."""
        return (
            self.process_magnetic_pair_production and self.process_quantum_syn
        )

    def pair_annihilation_active(self) -> Bool:
        return (
            self.process_pair_annihilation
            and not self.process_merge_positrons_into_electrons
            and self.oPairAnn.ready(self.dat)
        )

    def pair_solver(self) -> Int:
        """This is the solver that evolved the e+- in the last step. It is SA_ep
        if that step merged the positrons, whatever the merge switch is now."""
        if self.S[SA_ep].rates_gen > self.S[SA_e].rates_gen:
            return SA_ep
        return SA_e

    def Pass_Coeff_Lep(mut self):
        if self.verbose:
            print("Pass electron/positron coefficient")
        for at in range(L_TRIPLET, L_DALITZ + 1):
            self._finish(at)
        var bh_on = (
            self.process_hadronic
            and self.process_bethe_heitler
            and self.process_bethe_heitler_emission
        )
        # The muon e+- of the pg and pp components follow the conditions of
        # Calc_Coeff_Lep.
        var pg_on = (
            self.process_hadronic
            and self.process_muon_decay
            and self._pair_muons(0)
        )
        var pp_on = (
            self.process_hadronic
            and self.process_muon_decay
            and self._pair_muons(1)
        )
        var gg_on = (
            self.process_hadronic and self.process_muon_decay and self.gchain
        )
        var r = 1.0 / RATE_SSC
        for q in [C_qebh, C_qpbh]:
            self._take_had(q, vp(self.oBH.QBH_LGen), r * fbool(bh_on))
        if not pg_on:
            fill_zero(self.c[C_qepg])
            fill_zero(self.c[C_qppg])
        if not pp_on:
            fill_zero(self.c[C_qepp])
            fill_zero(self.c[C_qppp])
        if not gg_on:
            fill_zero(self.c[C_qepair_gg])
            fill_zero(self.c[C_qppair_gg])
        if self.pion_dalitz_on() and self.pi0_decay:
            var d = vp(self.oPionDec.QPI2EGen[DALITZ_ALL])
            self._add_had(C_qe_tot_dec, d, r)
            self._add_had(C_qp_tot_dec, d, r)
            if self.process_parse_sed:
                var d_pg = vp(self.oPionDec.QPI2EGen[DALITZ_PG])
                var d_pp = vp(self.oPionDec.QPI2EGen[DALITZ_PP])
                self._add_had(C_qepg, d_pg, r)
                self._add_had(C_qppg, d_pg, r)
                self._add_had(C_qepp, d_pp, r)
                self._add_had(C_qppp, d_pp, r)
                # The pairs of the pi0 of gamma gamma -> pi0 pi0 join the e+- of
                # the photon-photon origin, as do the e+- of the muons of
                # gamma gamma -> mu+ mu-.
                var d_gg = vp(self.oPionDec.QPI2EGen[DALITZ_GG])
                self._add_had(C_qepair_gg, d_gg, r)
                self._add_had(C_qppair_gg, d_gg, r)
        # The kaon and charm parts are zero without kaons and charm hadrons
        # (kc_idle) and in a step without the hadronic part, which evolves none.
        # Their sources then keep the values of the last hadronic step.
        if self.process_hadronic and not self.kc_idle:
            if self.kaon_decay_on():
                self._add_decay_pairs(0, C_qe_Kpg, C_qp_Kpg)
                self._add_decay_pairs(1, C_qe_Kpp, C_qp_Kpp)
            self._add_decay_pairs(0, C_qe_Cpg, C_qp_Cpg)
            self._add_decay_pairs(1, C_qe_Cpp, C_qp_Cpp)
            if self.in_hadrons_on():
                self._add_had(C_qe_tot_dec, vp(self.c[C_qe_Cin]), r)
                self._add_had(C_qp_tot_dec, vp(self.c[C_qp_Cin]), r)
        self._slow_pion_pairs()
        var adi = fbool(self.process_adiabatic_cooling) * Expansion.AAdiLep(
            self.rp
        )
        var esc = fbool(self.process_escape)
        var exl = fbool(self.process_expansion) * Expansion.afExpLep(self.rp)
        var ann = fbool(
            self.process_annihilation and self.process_annihilation_emission
        )
        var pac = fbool(
            self.pair_annihilation_active()
            and self.process_pair_annihilation_cooling
        )
        var tpp = self.triplet_active()
        var tco = fbool(tpp and self.process_triplet_pair_production_cooling)
        var gas = self.oGas.brems_density() > 0.0
        var ndec = self.neutron_decay_on()
        if not ndec:
            fill_zero(self.c[C_qe_ndec])
        self._rate(C_Ae, adi, vp(self.oExtraCool.AExtraCoolE))
        self._add(C_Ae, vp(self.oTPP.eloss), -tco)
        if gas:
            self._add(C_Ae, vp(self.oGas.abrems), -1.0)
            self._add(C_Ae, vp(self.oGas.acoul_lep), -1.0)
        self._rate(C_ae, exl, vp(self.oEscape.afescE), esc)
        self._take(C_ae_ele, vp(self.c[C_ae]))
        self._take(C_ae_pos, vp(self.c[C_ae]))
        self._add(C_ae_ele, vp(self.oPairAnn.Gamma_ele), pac)
        self._add(C_ae_pos, vp(self.oPairAnn.Gamma_pos), pac)
        var gac = fbool(self.gas_annihilation_active())
        self._add(C_ae_ele, vp(self.oGasAnn.Gamma_ele), gac)
        self._add(C_ae_pos, vp(self.oGasAnn.Gamma_pos), gac)
        self._take(C_qein, vp(self.oInj.inj_electron))
        self._take(C_qpin, vp(self.oInj.inj_positron))
        self._take(C_qepair, vp(self.oPair.epspairL), ann)
        self._take(C_qppair, vp(self.oPair.epspairL), ann)
        for q in [C_qepair, C_qppair]:
            if self.magnetic_pairs_on():
                self._add(q, vp(self.oMagneticPairs.q))
            if self.double_pairs_active():
                self._add(q, vp(self.oDoublePairs.q))
        self._add_all(C_qepair_gg, C_qepair)
        self._add_all(C_qppair_gg, C_qppair)
        self._take(C_qele, vp(self.c[C_qein]))
        self._take(C_qpos, vp(self.c[C_qpin]))
        self._add_all(C_qele, C_qepair, C_qebh, C_qe_tot_dec)
        self._add_all(C_qpos, C_qppair, C_qpbh, C_qp_tot_dec)
        if self.process_merge_positrons_into_electrons:
            self._take(C_qep, vp(self.c[C_qele]))
            self._add_all(C_qep, C_qpos)
        # The loss rates with their cooling off are zero, because they do not
        # act (for the getters and the next step's estimate). The emission does
        # not take them.
        if pac == 0.0:
            clear(self.oPairAnn.Gamma_ele)
            clear(self.oPairAnn.Gamma_pos)
        if tco == 0.0:
            clear(self.oTPP.eloss)
        if self.process_parse_sed:
            for q in [C_qepin, C_qepbh, C_qeppair, C_qeppg, C_qeppp]:
                fill_zero(self.c[q])
            self._add_all(C_qepin, C_qein, C_qpin)
            self._add_all(C_qepbh, C_qebh, C_qpbh)
            self._add_all(C_qeppair, C_qepair_gg, C_qppair_gg)
            self._add_all(C_qeppg, C_qepg, C_qppg)
            self._add_all(C_qeppp, C_qepp, C_qppp)
            # The parts take the sources that the components above took.
            var mag = fbool(self.magnetic_pairs_on())
            var dbl = fbool(self.double_pairs_active())
            var dal = fbool(self.pion_dalitz_on() and self.pi0_decay)
            var d_all = vp(self.oPionDec.QPI2EGen[DALITZ_ALL])
            for k in range(2):
                self._take(C_qe_mag + k, vp(self.oMagneticPairs.q), mag)
                self._take(C_qe_dbl + k, vp(self.oDoublePairs.q), dbl)
                self._take_had(C_qe_dal + k, d_all, dal * r)
            comptime assert (
                C_qp_mag == C_qe_mag + 1
                and C_qp_dbl == C_qe_dbl + 1
                and C_qp_dal == C_qe_dal + 1
            )
            self._take(C_qep_mag, vp(self.c[C_qe_mag]), 2.0)
            self._take(C_qep_dbl, vp(self.c[C_qe_dbl]), 2.0)
            self._take(C_qep_dal, vp(self.c[C_qe_dal]), 2.0)
        var t0 = self._tic()
        self._triplet_sources(tpp)
        self._toc(T_TRIPLET, t0)
        t0 = self._tic()
        self._gas_photon_sources()
        self._toc(T_GAS_PHOTONS, t0)
        if ndec:
            self._add_all(C_qele, C_qe_ndec)
            if self.process_merge_positrons_into_electrons:
                self._add_all(C_qep, C_qe_ndec)

    def Pass_Coeff_MU(mut self):
        if self.verbose:
            print("Pass muon coefficient")
        var adi = fbool(self.process_adiabatic_cooling) * Expansion.AAdiHad(
            self.rp
        )
        var esc = fbool(self.process_escape)
        var exh = fbool(self.process_expansion) * Expansion.afExpHad(self.rp)
        self._rate(C_Amu, adi, vp(self.oExtraCool.AExtraCoolMu))
        self._rate(C_amu, exh, vp(self.oEscape.afescMu), esc)
        # Each species takes its own external injection. AM3 swapped those of
        # mu+_L and mu-_R (AM3 bug).
        self._take(C_qmuml, vp(self.oInj.inj_muminusleft))
        self._take(C_qmupl, vp(self.oInj.inj_muplusleft))
        self._take(C_qmumr, vp(self.oInj.inj_muminusright))
        self._take(C_qmupr, vp(self.oInj.inj_muplusright))
        self._add_all(C_qmuml, C_qmuml_tot_dec)
        self._add_all(C_qmupl, C_qmupl_tot_dec)
        self._add_all(C_qmumr, C_qmumr_tot_dec)
        self._add_all(C_qmupr, C_qmupr_tot_dec)

    def Pass_Coeff_NU(mut self):
        if self.verbose:
            print("Pass neutrino coefficient")
        var esc = fbool(self.process_escape)
        var exh = fbool(self.process_expansion) * Expansion.afExpHad(self.rp)
        self._take(C_Anu, vp(self.oExtraCool.AExtraCoolNU))
        self._rate(C_anu, exh, vp(self.oEscape.afescNU), esc)
        # Each flavor takes its own external injection. AM3 added that of nu_e
        # to all four and ignored the other three (AM3 bug).
        self._take(C_qnue, vp(self.oInj.inj_nue))
        self._take(C_qnuea, vp(self.oInj.inj_antinue))
        self._take(C_qnum, vp(self.oInj.inj_numu))
        self._take(C_qnuma, vp(self.oInj.inj_antinumu))
        self._add_all(C_qnue, C_qnue_tot_dec)
        self._add_all(C_qnuea, C_qnuea_tot_dec)
        self._add_all(C_qnum, C_qnum_tot_dec)
        self._add_all(C_qnuma, C_qnuma_tot_dec)
        comptime nut = CP_NUT - CP_NUE
        if self.oInj.in_used:
            for k in range(2):
                self._take(C_qnut_in + k, vp(self.oInj.inj_nutau[k]))
                if self.in_hadrons_on():
                    self._add_all(C_qnut_in + k, C_qnue_Cin + nut + k)

    def Pass_Coeff_Phot(mut self):
        if self.verbose:
            print("Pass photon coefficient")
        self._finish(L_FIRST_PHOTONS)
        self._finish(L_HAD_PHOTONS)
        self._finish(L_PHOTONS)
        if self.process_hadronic:
            self.had_photons = True
            var r = 1.0 / RATE_SSC
            var psy = (
                fbool(
                    self.process_proton_syn and self.process_proton_syn_emission
                )
                / RATE_SSC
            )
            var pic = (
                fbool(
                    self.process_proton_compton
                    and self.process_proton_compton_emission
                )
                / RATE_SSC
            )
            var pisy = (
                fbool(self.process_pion_syn and self.process_pion_syn_emission)
                / RATE_SSC
            )
            var piic = (
                fbool(
                    self.process_pion_compton
                    and self.process_pion_compton_emission
                )
                / RATE_SSC
            )
            var musy = (
                fbool(self.process_muon_syn and self.process_muon_syn_emission)
                / RATE_SSC
            )
            var muic = (
                fbool(
                    self.process_muon_compton
                    and self.process_muon_compton_emission
                )
                / RATE_SSC
            )
            var pgl = (
                fbool(
                    self.process_photopion
                    and self.process_photopion_photon_loss
                )
                * T_SSC
            )
            # There are no kaons and charm hadrons while kc_idle.
            var kc = 0.0 if self.kc_idle else r
            ref sy = self.oSynP
            ref ic = self.oHadIC
            self._take_had(C_qgma_psy, vp(sy.epsilonsyP), psy)
            self._take_had(C_qgma_pic, vp(ic.epsilonPIC), pic)
            self._take_had(C_qgma_pisy, vp(sy.epsilonsyPi), pisy)
            self._take_had(C_qgma_piic, vp(ic.epsilonPiIC), piic)
            self._take_had(C_qgma_musy, vp(sy.epsilonsyMu), musy)
            self._take_had(C_qgma_muic, vp(ic.epsilonMuIC), muic)
            self._take_had(C_qgma_ksy, vp(sy.epsilonsyK), kc)
            self._take_had(C_qgma_kic, vp(ic.epsilonKIC), kc)
            self._take_had(C_qgma_csy, vp(sy.epsilonsyC), kc)
            self._take_had(C_qgma_cic, vp(ic.epsilonCIC), kc)
            self._take_had(C_agma_pg, vp(self.oProtonGamma.pions.afPG_Rad), pgl)
            self._take(C_qgma_had, vp(self.c[C_qgma_pi0]))
            self._add_all(
                C_qgma_had,
                C_qgma_psy,
                C_qgma_pic,
                C_qgma_pisy,
                C_qgma_piic,
                C_qgma_musy,
                C_qgma_muic,
            )
            if not self.kc_idle:
                self._add_all(
                    C_qgma_had, C_qgma_ksy, C_qgma_kic, C_qgma_csy, C_qgma_cic
                )
        elif self.had_photons:
            # The zeros cover the photon components of hadronic origin too. AM3
            # evolved them with the sources of the last step with the hadronic
            # processes.
            self.had_photons = False
            for id in [
                C_qgma_had,
                C_agma_pg,
                C_qgma_pi0,
                C_qgma_pi0_pg,
                C_qgma_pi0_pp,
                C_qgma_pi0_gg,
                C_qgma_pi0_Hgg,
                C_qgma_pi0_Lpp,
                C_qgma_psy,
                C_qgma_pic,
                C_qgma_pisy,
                C_qgma_piic,
                C_qgma_musy,
                C_qgma_muic,
                C_qgma_ksy,
                C_qgma_kic,
                C_qgma_csy,
                C_qgma_cic,
            ]:
                fill_zero(self.c[id])
        var ann = fbool(
            self.process_annihilation and self.process_annihilation_cooling
        )
        var ssa = fbool(self.process_electron_syn and self.process_ssa)
        var icl = fbool(
            self.process_electron_compton
            and self.process_compton_photon_energy_loss
        )
        var exl = fbool(self.process_expansion) * Expansion.afExpLep(self.rp)
        var esc = fbool(self.process_escape)
        var pae = fbool(
            self.pair_annihilation_active()
            and self.process_pair_annihilation_emission
        )
        self._take(C_qgma_pair_ann, vp(self.oPairAnn.q_gamma), pae)
        self._take(C_qgma_brems, vp(self.oGas.q_gamma))
        var gae = fbool(
            self.gas_annihilation_active()
            and self.process_gas_annihilation_emission
        )
        self._take(C_qgma_gas_ann, vp(self.oGasAnn.q_gamma), gae)
        self._take(C_Agma, vp(self.oExtraCool.AExtraCoolG))
        self._rate(C_agma, exl, vp(self.oEscape.afescG), esc)
        self._add(C_agma, vp(self.oPair.afpairG), ann)
        self._add(C_agma, vp(self.oSyn.afsyG), ssa)
        self._add(C_agma, vp(self.oComp.aficG), icl)
        self._add_all(C_agma, C_agma_pg)
        if self.triplet_active():
            self._add(C_agma, vp(self.oTPP.alpha_g))
        if self.magnetic_pairs_on():
            self._add(C_agma, vp(self.oMagneticPairs.alpha))
        if self.double_pairs_active():
            self._add(C_agma, vp(self.oDoublePairs.alpha))
        if self.gg_active() or self.neutral_pions_gg_active():
            self._add(C_agma, vp(self.oGG.muons.alpha))
            self._add(C_agma, vp(self.oGG.pions.alpha))
            self._add(C_agma, vp(self.oGG.neutral_pions.alpha))
            self._add(C_agma, vp(self.oGG.hadrons.alpha))
        var scatter = self.gas_compton_active()
        if scatter or self.gas_pair_active():
            self._add(C_agma, vp(self.oGas.acomp))
            self._add(C_agma, vp(self.oGas.apair))
        self._take(C_qgma_gas_compton, vp(self.oGas.q_scat), fbool(scatter))
        self._slow_compton_photon_rates(icl)
        self._take(C_qgma1, vp(self.c[C_qgma_had]))
        self._add_all(
            C_qgma1,
            C_qgma_sy,
            C_qgma_ic,
            C_qgma_slow_compton,
            C_qgma_pair_ann,
            C_qgma_brems,
            C_qgma_gas_ann,
            C_qgma_gas_compton,
        )
        self._take(C_qgma, vp(self.c[C_qgma1]))
        self._add_all(C_qgma, C_qgma_inj)

    def pion_dalitz_on(self) -> Bool:
        return (
            self.process_hadronic
            and self.process_pion_decay
            and self.process_pion_dalitz_decay
        )

    def slow_compton_active(self) -> Bool:
        """Slow Compton refines AM3's inverse Compton of the e+- below
        GAMMA_SLOW, so it needs that process and its kernels."""
        return (
            self.process_slow_electron_compton
            and self.process_electron_compton
            and self.ic_built
            and self.oSlowCompton.ready(self.dat)
        )

    def triplet_active(self) -> Bool:
        return self.process_triplet_pair_production and self.oTPP.ready(
            self.dat
        )

    def Update_Mag_Field(mut self, b_Gauss: Float64):
        if self.verbose:
            print("Magnetic field strength updated to ", b_Gauss)
        self.rp.mag_field = b_Gauss
