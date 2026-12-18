"""The `Evolution` rows with equal rates form a class (run_evolution), and
each class has one plan (StepPlan). The components of a class take their steps
in batches of up to W_LANES.

The results are bitwise the same for any number of threads and for any limit
that the AM3_MOJO_LANES environment variable sets."""

from std.atomic import Atomic, Ordering
from std.os import getenv
from am3_mojo.solver.solver import SolverAlgorithm
from am3_mojo.solver.step import (
    STEP_BAD_RATES,
    STEP_BAD_SOURCE,
    STEP_GAP,
    STEP_ON,
    CountHelp,
    HelpPtr,
    StepPlan,
    StepScratch,
    W_LANES,
    help_count,
)
from am3_mojo.utils.buffers import FPtr, VPtr, Vec, WD, pd
from am3_mojo.utils.parallel import parallel_run, parallel_tasks, spin_pause

# The plans stay between the calls of run_evolution, because some rates are
# the same in every step. These are the rates of the neutrinos, and of hadrons
# that only decay and escape. A step has up to about 20 classes of rates.
comptime N_PLANS = 32


def default_lanes() -> Int:
    var s = getenv("AM3_MOJO_LANES")
    if s.byte_length() > 0:
        try:
            var k = Int(s)
            if k >= 1 and k <= W_LANES:
                return k
            print(
                "am3_mojo: AM3_MOJO_LANES=",
                s,
                " is not from 1 to ",
                W_LANES,
                "; using ",
                W_LANES,
                sep="",
            )
        except:
            print(
                "am3_mojo: AM3_MOJO_LANES=",
                s,
                " is not a whole number; using ",
                W_LANES,
                sep="",
            )
    return W_LANES


comptime SPtr = Pointer[SolverAlgorithm, MutUntrackedOrigin]


@fieldwise_init
struct Evolution(Copyable, ImplicitlyCopyable, Movable):
    var solver: Int
    var target: Int
    var a: Int
    var A: Int
    var q: Int
    var nphot: Int


struct EvolveJob(Copyable, Movable):
    var sa: SPtr
    var cool: SPtr
    var a: VPtr
    var A: VPtr
    var q: VPtr
    var n: VPtr
    var failed: Bool
    var msg: String

    def __init__(
        out self, sa: SPtr, cool: SPtr, a: VPtr, A: VPtr, q: VPtr, n: VPtr
    ):
        self.sa = sa
        self.cool = cool
        self.a = a
        self.A = A
        self.q = q
        self.n = n
        self.failed = False
        self.msg = String()

    def same_rates(self, other: EvolveJob) -> Bool:
        """Two jobs whose rates come from the same arrays have equal rates. Jobs
        with other arrays can have equal rates too (run_evolution)."""
        return (
            self.a == other.a
            and self.A == other.A
            and self.cool == other.cool
            and self.sa[].same_settings(other.sa[])
        )

    def fail(mut self, var msg: String):
        self.failed = True
        self.msg = msg^


struct StepLists(Movable):
    var lead: List[Int]
    var lead_class: List[Int]
    var class_of: List[Int]
    var plan_of: List[Int]
    var members: List[Int]
    var class_first: List[Int]
    var first: List[Int]
    var batch_class: List[Int]
    # The flags of the classes and the number of the next task change within the
    # parallel section. So they lie outside the structs: the compiler can load a
    # whole struct into registers and write it back later.
    var flags: List[Int]
    # The list only grows, and only between the parallel sections.
    var helps: List[CountHelp]

    def __init__(out self):
        self.lead = List[Int]()
        self.lead_class = List[Int]()
        self.class_of = List[Int]()
        self.plan_of = List[Int]()
        self.members = List[Int]()
        self.class_first = List[Int]()
        self.first = List[Int]()
        self.batch_class = List[Int]()
        self.flags = List[Int]()
        self.helps = List[CountHelp]()

    def clear(mut self):
        self.lead.clear()
        self.lead_class.clear()
        self.class_of.clear()
        self.plan_of.clear()
        self.members.clear()
        self.class_first.clear()
        self.first.clear()
        self.batch_class.clear()
        self.flags.clear()


struct StepStore(Movable):
    var plans: List[StepPlan]
    var scratch: List[StepScratch]
    # The lists keep their memory between the calls.
    var lists: StepLists
    var calls: Int

    def __init__(out self):
        self.plans = List[StepPlan]()
        self.scratch = List[StepScratch]()
        self.lists = StepLists()
        self.calls = 0

    def free_plan(mut self, nb: Int) -> Int:
        if len(self.plans) < N_PLANS:
            self.plans.append(StepPlan())
            return len(self.plans) - 1
        var slot = -1
        for k in range(len(self.plans)):
            if self.plans[k].used == self.calls:
                continue
            if slot < 0:
                slot = k
                continue
            var fits = self.plans[k].nb == nb
            if fits != (self.plans[slot].nb == nb):
                if fits:
                    slot = k
            elif self.plans[k].used < self.plans[slot].used:
                slot = k
        if slot < 0:
            self.plans.append(StepPlan())
            slot = len(self.plans) - 1
        return slot


struct _StepTasks(Movable):
    var jobs: Pointer[List[EvolveJob], MutUntrackedOrigin]
    var store: Pointer[StepStore, MutUntrackedOrigin]
    var lists: StepLists
    var shared: Bool
    var nt: Int

    def __init__(
        out self,
        jobs: Pointer[List[EvolveJob], MutUntrackedOrigin],
        store: Pointer[StepStore, MutUntrackedOrigin],
        shared: Bool,
    ):
        self.jobs = jobs
        self.store = store
        self.lists = StepLists()
        self.shared = shared
        self.nt = 1

    def help(self, c: Int) -> HelpPtr:
        return (
            self.lists.helps.unsafe_ptr()
            .unsafe_mut_cast[True]()
            .unsafe_origin_cast[MutUntrackedOrigin]()
            .unsafe_offset(c)
        )

    def flag(self, c: Int) -> Pointer[Int, MutUntrackedOrigin]:
        return (
            self.lists.flags.unsafe_ptr()
            .unsafe_mut_cast[True]()
            .unsafe_origin_cast[MutUntrackedOrigin]()
            .unsafe_offset(c)
        )


def _highest_bin(n: FPtr, q: FPtr, NB: Int) -> Int:
    """The result is at least the `top` of StepPlan.state."""
    if n[unsafe_offset=NB - 1] != 0.0 or q[unsafe_offset=NB - 1] != 0.0:
        return NB - 2
    var i = NB - 1
    while i >= WD:
        var none = n.unsafe_offset(i - WD).unsafe_load[width=WD]().eq(0.0) & (
            q.unsafe_offset(i - WD).unsafe_load[width=WD]().eq(0.0)
        )
        if not none.reduce_and():
            break
        i -= WD
    return i - 1


def _make_plan(T: _StepTasks, c: Int, mut scratch: StepScratch):
    """The plan covers the bins that its components reach. A plan of an earlier
    call can cover enough of them."""
    ref L = T.lists
    ref P = T.store[].plans[L.plan_of[c]]
    if P.finite:
        var top = 2
        if T.shared:
            top = P.nb - 2
        else:
            for x in range(L.class_first[c], L.class_first[c + 1]):
                ref J = T.jobs[][L.members[x]]
                top = max(top, _highest_bin(pd(J.n[]), pd(J.q[]), P.nb))
        if not (P.ready and P.top >= top):
            # The threads that wait for the plan can take its count.
            if T.nt > 1:
                P.help = T.help(c)
            _try_plan(P, top, scratch, Vec())
            P.help = None
    Atomic[Int].store[ordering=Ordering.release](T.flag(c), 1)


def _try_plan(mut P: StepPlan, top: Int, mut scratch: StepScratch, on: Vec):
    try:
        P.make(top, scratch, on)
    except e:
        P.join_count()
        print(
            "Something went wrong in the solver - don't trust the results!",
            " Rerun your code with verbosity=1 to debug",
        )
        print(e)


def _step_jobs[
    W: Int
](
    T: _StepTasks,
    P: StepPlan,
    n: Int,
    on: Array[Int, W_LANES],
    tops: Array[Int, W_LANES],
    mut scratch: StepScratch,
):
    var ns = Array[FPtr, W](fill=pd(scratch.none))
    var qs = Array[FPtr, W](fill=pd(scratch.none))
    var ts = Array[Int, W](fill=-1)
    var failed = Array[Bool, W](fill=False)
    for l in range(n):
        ref J = T.jobs[][on[l]]
        ns[l] = pd(J.n[])
        qs[l] = pd(J.q[])
        ts[l] = tops[l]
    P.step[W](ns, qs, ts, scratch, failed)
    for l in range(n):
        if failed[l]:
            ref J = T.jobs[][on[l]]
            J.fail(String("the solution for ", J.sa[].particle_name, " is NaN"))


def _run_batch(T: _StepTasks, b: Int, mut scratch: StepScratch):
    ref L = T.lists
    var c = L.batch_class[b]
    ref P = T.store[].plans[L.plan_of[c]]
    var n = 0
    var on = Array[Int, W_LANES](fill=0)
    var tops = Array[Int, W_LANES](fill=0)
    var h = T.help(c)
    while Atomic[Int].load[ordering=Ordering.acquire](T.flag(c)) != 1:
        if not help_count(h):
            spin_pause()
    scratch.fit(P.nb)
    for x in range(L.first[b], L.first[b + 1]):
        ref J = T.jobs[][L.members[x]]
        var top = 0
        var state = P.state(pd(J.q[]), pd(J.n[]), top)
        if state == STEP_ON:
            on[n] = L.members[x]
            tops[n] = top
            n += 1
        elif state == STEP_GAP:
            var alone = StepPlan()
            alone.set_rates(J.sa[], J.cool[], pd(J.a[]), pd(J.A[]))
            _try_plan(alone, top, scratch, alone.mask(pd(J.q[]), pd(J.n[])))
            _step_jobs[1](
                T,
                alone,
                1,
                Array[Int, W_LANES](fill=L.members[x]),
                Array[Int, W_LANES](fill=top),
                scratch,
            )
        elif state == STEP_BAD_SOURCE:
            J.fail(
                String("the source of ", J.sa[].particle_name, " is not finite")
            )
        elif state == STEP_BAD_RATES:
            J.fail(
                String(
                    "the escape or cooling rates of ",
                    J.sa[].particle_name,
                    " are not finite",
                )
            )
        if J.sa[].verbose:
            P.report(J.sa[].particle_name, state, pd(J.q[]), pd(J.n[]))
    if n == 0:
        return
    comptime assert W_LANES == 4
    if n == 1:
        _step_jobs[1](T, P, n, on, tops, scratch)
    elif n == 2:
        _step_jobs[2](T, P, n, on, tops, scratch)
    else:
        _step_jobs[4](T, P, n, on, tops, scratch)


def _step_work(tasks: Pointer[_StepTasks, MutUntrackedOrigin], t: Int, nt: Int):
    """The plans come first in the list of tasks, so the plan that a batch
    waits for is done or in work."""
    ref T = tasks[]
    ref scratch = T.store[].scratch[t]
    var plans = len(T.lists.plan_of)
    var all = plans + len(T.lists.batch_class)
    while True:
        var k = Atomic[Int].fetch_add(T.flag(plans), 1)
        if k >= all:
            return
        if k < plans:
            _make_plan(T, k, scratch)
        else:
            _run_batch(T, k - plans, scratch)


def run_evolution(
    mut jobs: List[EvolveJob],
    nthreads: Int,
    mut store: StepStore,
    shared: Bool = False,
    lanes: Int = W_LANES,
) raises:
    """A step reads only the rates and the source of its job, and it writes only
    its density. So the batches run in any order. With `shared` (a density
    belongs to several jobs), the jobs take their steps one after the other, in
    their order."""
    var n = len(jobs)
    if n == 0:
        return
    store.calls += 1
    var T = _StepTasks(
        Pointer(to=jobs).unsafe_origin_cast[MutUntrackedOrigin](),
        Pointer(to=store).unsafe_origin_cast[MutUntrackedOrigin](),
        shared,
    )
    swap(T.lists, store.lists)
    ref L = T.lists
    L.clear()
    for i in range(n):
        var c = -1
        for k in range(len(L.lead)):
            if jobs[L.lead[k]].same_rates(jobs[i]):
                c = L.lead_class[k]
                break
        if c < 0:
            c = _find_class(jobs[i], store, L.plan_of)
            L.lead.append(i)
            L.lead_class.append(c)
        L.class_of.append(c)
    L.flags.resize(len(L.plan_of) + 1, 0)
    var size = 1 if shared else min(max(lanes, 1), W_LANES)
    for c in range(len(L.plan_of)):
        L.class_first.append(len(L.members))
        var left = 0
        for i in range(n):
            if L.class_of[i] != c:
                continue
            if left == 0 or jobs[i].sa[].verbose:
                L.first.append(len(L.members))
                L.batch_class.append(c)
                left = size
            L.members.append(i)
            left -= 1
    L.class_first.append(len(L.members))
    L.first.append(len(L.members))
    if shared:
        L.members.clear()
        L.batch_class.clear()
        for i in range(n):
            L.members.append(i)
            L.batch_class.append(L.class_of[i])
    var nt = min(1 if shared else nthreads, len(L.batch_class))
    T.nt = nt
    while len(L.helps) < len(L.plan_of):
        L.helps.append(CountHelp())
    while len(store.scratch) < max(nt, 1):
        store.scratch.append(StepScratch())
    parallel_run[_step_work](T, nt)
    swap(T.lists, store.lists)
    _raise_failed(jobs)


def _find_class(
    J: EvolveJob, mut store: StepStore, mut plan_of: List[Int]
) -> Int:
    """The rates of pi+ and pi-, for example, come from different arrays and
    are equal."""
    var slot = store.free_plan(J.sa[].N_BINS)
    store.plans[slot].set_rates(J.sa[], J.cool[], pd(J.a[]), pd(J.A[]))
    for c in range(len(plan_of)):
        if store.plans[plan_of[c]].same_rates(store.plans[slot]):
            return c
    for k in range(len(store.plans)):
        if store.plans[k].ready and store.plans[k].same_rates(
            store.plans[slot]
        ):
            slot = k
            break
    store.plans[slot].used = store.calls
    plan_of.append(slot)
    return len(plan_of) - 1


def _raise_failed(jobs: List[EvolveJob]) raises:
    for i in range(len(jobs)):
        if jobs[i].failed:
            raise Error(
                String("error in SolverAlgorithm.evolve: ", jobs[i].msg)
            )


struct CoolJob(Copyable, Movable):
    var sa: SPtr
    var n: VPtr
    var b: Float64

    def __init__(out self, sa: SPtr, n: VPtr, b: Float64):
        self.sa = sa
        self.n = n
        self.b = b


struct CoolTasks(Movable):
    var jobs: Pointer[List[CoolJob], MutUntrackedOrigin]
    var on: List[Int]

    def __init__(
        out self,
        jobs: Pointer[List[CoolJob], MutUntrackedOrigin],
        var on: List[Int],
    ):
        self.jobs = jobs
        self.on = on^

    def ntasks(self) -> Int:
        return len(self.on)


def cool_work(tasks: Pointer[CoolTasks, MutUntrackedOrigin], k: Int):
    ref T = tasks[]
    ref J = T.jobs[][T.on[k]]
    J.sa[].compute_syn_ic(J.b, J.n[])


def prepare_cooling(mut jobs: List[CoolJob]) -> CoolTasks:
    """The solvers of the jobs must be distinct: a task (cool_work) computes the
    rates of one solver. The tasks read the jobs through a pointer, so the
    caller must keep `jobs` until the tasks are done."""
    var on = List[Int](capacity=len(jobs))
    for i in range(len(jobs)):
        if jobs[i].sa[].start_cooling(jobs[i].b, jobs[i].n[]):
            on.append(i)
    return CoolTasks(
        Pointer(to=jobs).unsafe_origin_cast[MutUntrackedOrigin](), on^
    )


def run_cooling(mut jobs: List[CoolJob], nthreads: Int):
    var tasks = prepare_cooling(jobs)
    if tasks.ntasks() > 0:
        parallel_tasks[cool_work](tasks, tasks.ntasks(), nthreads)
