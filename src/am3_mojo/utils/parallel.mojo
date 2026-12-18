"""Parallel sections run on workers that are tasks of the Mojo runtime
(`std.runtime._asyncrt.TaskGroup`, the mechanism behind `parallelize()` in
MAX).

A step runs 2 to 13 sections. A new task for each share of a section takes
microseconds to start, because the runtime's threads sleep between tasks. These
starts take a sizable part of a step on 4 threads. So the workers stay on their
threads between the sections and wait for their next share on an atomic flag. A
worker's task ends after _WAIT_NS (0.1 ms) without work, so that no thread
spins while the process does other work. The runtime's own threads sleep too:
on import, the module sets MODULAR_THREAD_BUSY_WAIT_US to 0 unless the user
set it (PyInit_am3_mojo in tools/gen_bindings.py).

A step also posts 2 to 14 lists of tasks (post_tasks). The workers take these
tasks while they have no share of a section, and so beside the parts of the step
that run on the calling thread alone.

A process forked after the runtime started (os.fork, multiprocessing with the
fork or forkserver start method) has none of the runtime's threads. A task
handed to these threads never runs. In such a process, every section runs
serially.
"""

from std.atomic import Atomic, Ordering
from std.ffi import _Global, external_call
from std.memory import Layout, alloc
from std.os import getenv
from std.runtime import parallelism_level
from std.runtime._asyncrt import TaskGroup
from std.sys import CompilationTarget, llvm_intrinsic, num_logical_cores
from std.time import perf_counter_ns
from am3_mojo.utils.count import COUNTING


def default_num_threads() -> Int:
    var s = getenv("AM3_MOJO_THREADS")
    var n = max(1, parallelism_level())
    if s.byte_length() > 0:
        try:
            var k = Int(s)
            # More threads than logical CPUs only take memory and time.
            var cpus = max(1, num_logical_cores())
            if k > cpus:
                print(
                    "am3_mojo: AM3_MOJO_THREADS=",
                    s,
                    " is more than the ",
                    cpus,
                    " logical CPUs; using ",
                    cpus,
                    " threads",
                    sep="",
                )
                return cpus
            if k >= 1:
                return k
            print(
                "am3_mojo: AM3_MOJO_THREADS=",
                s,
                " is below 1; using ",
                n,
                " threads",
                sep="",
            )
        except:
            print(
                "am3_mojo: AM3_MOJO_THREADS=",
                s,
                " is not a whole number; using ",
                n,
                " threads",
                sep="",
            )
    return n


# Apple silicon has memory pages of 16 KiB. Elsewhere, the code takes 4 KiB,
# because the boundaries of a larger page are among those of 4 KiB.
comptime _PAGE = 16384 if CompilationTarget.is_apple_silicon() else 4096
# A share gets _CLEAR bytes of stack without a page boundary in it. This is at
# most half a page, so that the stack below the frame of _below_boundary has as
# much.
comptime _CLEAR = 4096 if _PAGE == 16384 else 2048


@inline(.never)
def _below_boundary[
    T: AnyType, work: def(Pointer[T, MutUntrackedOrigin], Int, Int) thin -> None
](ctx: Pointer[T, MutUntrackedOrigin], t: Int, nt: Int):
    """The frame of this function holds _CLEAR bytes, so `work` starts below
    the page boundary that _share found. The stores keep the bytes in the
    frame: the compiler removes an array that nothing can read."""
    var pad = Array[Int, _CLEAR // 8](uninitialized=True)
    var p = pad.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
    p.unsafe_store[volatile=True](Int(p))
    work(ctx, t, nt)
    pad.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]().unsafe_store[
        volatile=True
    ](t)


@inline(.never)
def _stack_position() -> Int:
    """The function gives the address of one of its locals, which lies just
    below the frame of the caller. A local of the caller itself can lie anywhere
    in its frame, and the frame of init_kernels takes 6.5 KiB."""
    var mark = 0
    return Int(Pointer(to=mark))


@inline(.always)
def _share[
    T: AnyType, work: def(Pointer[T, MutUntrackedOrigin], Int, Int) thin -> None
](ctx: Pointer[T, MutUntrackedOrigin], t: Int, nt: Int):
    """The kernels keep values on the stack across their calls of the math
    library, two values to a 16-byte access. Such an access that lies on both
    sides of a page boundary takes about 4 times as long (11 ns instead of
    3 ns on an Apple M5). The frame of a kernel meets a boundary at a few of
    the 1024 stack positions of a 16 KiB page. The kernel set-up of e+e-
    annihilation then took up to 1.8 times as long. The position depends on
    the environment and the arguments of the process and on the build. So a
    share whose first _CLEAR bytes of stack hold a boundary starts below it.
    The frames of the work functions take less than 2 KiB. Code that runs
    outside a section has no such start."""
    if _stack_position() % _PAGE < _CLEAR:
        _below_boundary[T, work](ctx, t, nt)
    else:
        work(ctx, t, nt)


__async def _task[
    T: AnyType, work: def(Pointer[T, MutUntrackedOrigin], Int, Int) thin -> None
](ctx: Pointer[T, MutUntrackedOrigin], t: Int, nt: Int):
    _share[T, work](ctx, t, nt)


comptime _Ctx = Pointer[NoneType, MutUntrackedOrigin]
comptime _Work = def(_Ctx, Int, Int) thin -> None
comptime _CPtr = Pointer[Int, MutUntrackedOrigin]
comptime _TaskWork = def(_Ctx, Int) thin -> None
# _CALL is a share that waits for the worker, and _RUN is a share that it runs.
# So the calling thread can take back the shares of the workers that are still
# busy with a posted task.
comptime _GONE = 0
comptime _IDLE = 1
comptime _CALL = 2
comptime _RUN = 3
# The steps took as long with 1 ms, and the workers spin for less time.
comptime _WAIT_NS = 100_000
# A cell has this many Ints, so that each worker's state has a cache line of
# its own.
comptime _LINE = 16


def _no_work(ctx: _Ctx, t: Int, nt: Int):
    pass


def _no_task(ctx: _Ctx, k: Int):
    pass


def _erased[
    T: AnyType, work: def(Pointer[T, MutUntrackedOrigin], Int, Int) thin -> None
](ctx: _Ctx, t: Int, nt: Int):
    _share[T, work](ctx.unsafe_bitcast[T](), t, nt)


def _one_task[
    T: AnyType, work: def(Pointer[T, MutUntrackedOrigin], Int) thin -> None
](ctx: Pointer[T, MutUntrackedOrigin], k: Int, _nt: Int):
    work(ctx, k)


def _erased_task[
    T: AnyType, work: def(Pointer[T, MutUntrackedOrigin], Int) thin -> None
](ctx: _Ctx, k: Int):
    _share[T, _one_task[T, work]](ctx.unsafe_bitcast[T](), k, 1)


struct _Posted(Movable):
    """Only the thread that posts writes a posted list, while the list before in
    this place is done. The others read it after they took a task."""

    var work: _TaskWork
    var ctx: _Ctx
    var ends: List[Int]

    def __init__(out self, work: _TaskWork, ctx: _Ctx, var ends: List[Int]):
        self.work = work
        self.ctx = ctx
        self.ends = ends^

    def end_after(self, k: Int) -> Int:
        for e in self.ends:
            if e > k:
                return e
        return 0

    def ntasks(self) -> Int:
        var n = 0
        for e in self.ends:
            n = max(n, e)
        return n


comptime _PoolPtr = Pointer[_Pool, MutUntrackedOrigin]


struct _Pool(Movable):
    """The pool has a cell for each logical CPU, so that the cells never move
    while workers read them."""

    var cells: List[Int]
    var groups: List[TaskGroup]
    var work: _Work
    var ctx: _Ctx
    var nt: Int
    var posted: List[_Posted]

    def __init__(out self):
        var n = max(1, num_logical_cores())
        self.cells = List[Int](length=(n + 1 + 2 * N_LISTS) * _LINE, fill=_GONE)
        self.groups = List[TaskGroup]()
        for _ in range(n):
            self.groups.append(TaskGroup())
        self.work = _no_work
        # No section ran yet, so any pointer will do.
        self.ctx = (
            self.cells.unsafe_ptr()
            .unsafe_mut_cast[True]()
            .unsafe_origin_cast[MutUntrackedOrigin]()
            .unsafe_bitcast[NoneType]()
        )
        self.nt = 1
        self.posted = List[_Posted]()
        for _ in range(N_LISTS):
            self.posted.append(_Posted(_no_task, self.ctx, List[Int]()))

    def cell(self, w: Int) -> _CPtr:
        return (
            self.cells.unsafe_ptr()
            .unsafe_mut_cast[True]()
            .unsafe_origin_cast[MutUntrackedOrigin]()
            .unsafe_offset(w * _LINE)
        )

    def list_threads(self) -> _CPtr:
        return self.cell(len(self.groups))

    def ticket(self, at: Int) -> _CPtr:
        return self.cell(len(self.groups) + 1 + 2 * at)

    def done(self, at: Int) -> _CPtr:
        return self.cell(len(self.groups) + 2 + 2 * at)


def _new_pool() -> _PoolPtr:
    """The pool stays until the process ends. A worker still reads it for
    _WAIT_NS after its last share, also while a program destroys its global
    values."""
    var p = alloc(Layout[_Pool].single()).unsafe_leak()
    p.unsafe_write(_Pool())
    return p.unsafe_origin_cast[MutUntrackedOrigin]()


comptime _POOL = _Global["am3_mojo_worker_pool", _new_pool]


def _getpid() -> Int:
    return Int(external_call["getpid", Int32]())


comptime _RUNTIME_PID = _Global["am3_mojo_runtime_pid", _getpid]


def note_runtime_start():
    """PyInit_am3_mojo calls this function right after initialize_runtime(), so
    that the function records the process that starts the runtime."""
    try:
        _ = _RUNTIME_PID.get_or_create_ptr()
    except:
        pass


def _forked() -> Bool:
    try:
        return _RUNTIME_PID.get_or_create_ptr()[] != _getpid()
    except:
        return True


@inline(.always)
def _pause():
    """The spin-loop hint makes the core take less power from the cores at
    work."""
    comptime if CompilationTarget.is_x86():
        llvm_intrinsic["llvm.x86.sse2.pause", NoneType]()
    else:
        llvm_intrinsic["llvm.aarch64.hint", NoneType](Int32(1))


@inline(.always)
def spin_pause():
    """The function gives the spin-loop hint to the waits of other modules."""
    _pause()


# The ticket of a list is a number of three parts: how often a list was posted
# in this place, the end of the open phase and the next task. A thread takes a
# task by raising the ticket that it read. This fails if any part changed.
comptime _PART = 1 << 16


def _open_phase(pool: _PoolPtr, at: Int, k: Int):
    var end = pool[].posted[at].end_after(k)
    var t = pool[].ticket(at)
    var times = Atomic[Int].load(t) // (_PART * _PART)
    Atomic[Int].store[ordering=Ordering.release](
        t, (times * _PART + end) * _PART + k
    )


def _run_posted(pool: _PoolPtr, at: Int) -> Bool:
    var t = Atomic[Int].load[ordering=Ordering.acquire](pool[].ticket(at))
    while t % _PART < t // _PART % _PART:
        if Atomic[Int].compare_exchange(pool[].ticket(at), t, t + 1):
            var end = t // _PART % _PART
            pool[].posted[at].work(pool[].posted[at].ctx, t % _PART)
            # After the last task is done, the list can be another one.
            var more = pool[].posted[at].end_after(end) > 0
            if Atomic[Int].fetch_add(pool[].done(at), 1) + 1 == end and more:
                _open_phase(pool, at, end)
            return True
    return False


def _run_any_posted(pool: _PoolPtr) -> Bool:
    for at in range(N_LISTS):
        if _run_posted(pool, at):
            return True
    return False


__async def _worker(pool: _PoolPtr, w: Int):
    """The shares of a section come before the posted tasks, because the calling
    thread waits for them."""
    var st = pool[].cell(w)
    var last = perf_counter_ns()
    var n = 0
    while True:
        var call = _CALL
        if Atomic[Int].load[ordering=Ordering.acquire](st) == _CALL and Atomic[
            Int
        ].compare_exchange(st, call, _RUN):
            pool[].work(pool[].ctx, w, pool[].nt)
            Atomic[Int].store[ordering=Ordering.release](st, _IDLE)
            last = perf_counter_ns()
            continue
        if w < Atomic[Int].load(pool[].list_threads()) and _run_any_posted(
            pool
        ):
            last = perf_counter_ns()
            continue
        _pause()
        n += 1
        if n % 64 == 0 and perf_counter_ns() - last > _WAIT_NS:
            var idle = _IDLE
            if Atomic[Int].compare_exchange(st, idle, _GONE):
                return


def _start_worker(pool: _PoolPtr, w: Int, state: Int):
    """The last task of this worker ended or is ending."""
    pool[].groups[w].wait()
    pool[].groups[w] = TaskGroup()
    Atomic[Int].store(pool[].cell(w), state)
    pool[].groups[w].create_task(_worker(pool, w))


def _can_share(nthreads: Int) -> Bool:
    return nthreads > 1 and not COUNTING and not _forked()


def parallel_run[
    T: AnyType,
    //,
    work: def(Pointer[T, MutUntrackedOrigin], Int, Int) thin -> None,
](mut ctx: T, nthreads: Int):
    """The calling thread takes its share instead of waiting idle. Then it also
    takes the shares of the workers that did not start yet. So a share must not
    wait for one that did not start. A section within a section finds the pool
    in use, so it runs on tasks of its own. So does a section with more shares
    than the runtime's threads and the caller. A worker beyond them starts only
    when another worker's task ends, _WAIT_NS after its last share. The call
    borrows `ctx`, so the borrow checker keeps it alive while the workers use
    the (untracked) pointer to it."""
    var p = Pointer(to=ctx).unsafe_origin_cast[MutUntrackedOrigin]()
    if not _can_share(nthreads):
        _share[T, work](p, 0, 1)
        return
    var pool: _PoolPtr
    try:
        pool = _pool()
    except:
        _run_on_tasks[work](p, nthreads)
        return
    var free = 0
    if (
        nthreads - 1 > parallelism_level()
        or len(pool[].groups) < nthreads
        or not Atomic[Int].compare_exchange(pool[].cell(0), free, 1)
    ):
        _run_on_tasks[work](p, nthreads)
        return
    pool[].work = _erased[T, work]
    pool[].ctx = p.unsafe_bitcast[NoneType]()
    pool[].nt = nthreads
    for w in range(1, nthreads):
        var idle = _IDLE
        if not Atomic[Int].compare_exchange(pool[].cell(w), idle, _CALL):
            _start_worker(pool, w, _CALL)
    _share[T, work](p, 0, nthreads)
    for w in range(1, nthreads):
        var call = _CALL
        if Atomic[Int].compare_exchange(pool[].cell(w), call, _IDLE):
            _share[T, work](p, w, nthreads)
            continue
        while (
            Atomic[Int].load[ordering=Ordering.acquire](pool[].cell(w)) == _RUN
        ):
            _pause()
    Atomic[Int].store[ordering=Ordering.release](pool[].cell(0), 0)


def _run_on_tasks[
    T: AnyType,
    //,
    work: def(Pointer[T, MutUntrackedOrigin], Int, Int) thin -> None,
](p: Pointer[T, MutUntrackedOrigin], nthreads: Int):
    var tg = TaskGroup()
    for t in range(1, nthreads):
        tg.create_task(_task[T, work](p, t, nthreads))
    _share[T, work](p, 0, nthreads)
    tg.wait()


struct _TaskCounter[T: AnyType]:
    var ctx: Pointer[Self.T, MutUntrackedOrigin]
    var next: Atomic[Int]
    var end: Int

    def __init__(
        out self, ctx: Pointer[Self.T, MutUntrackedOrigin], first: Int, end: Int
    ):
        self.ctx = ctx
        self.next = Atomic[Int](first)
        self.end = end


def _take_tasks[
    T: AnyType, work: def(Pointer[T, MutUntrackedOrigin], Int) thin -> None
](c: Pointer[_TaskCounter[T], MutUntrackedOrigin], t: Int, nt: Int):
    var k = c[].next.fetch_add(1)
    while k < c[].end:
        work(c[].ctx, k)
        k = c[].next.fetch_add(1)


def parallel_tasks[
    T: AnyType,
    //,
    work: def(Pointer[T, MutUntrackedOrigin], Int) thin -> None,
](mut ctx: T, ntasks: Int, nthreads: Int):
    """Each thread takes the next task when it is done with one, so that a
    slower thread takes fewer. Each task must write only its own outputs, so
    that the results do not depend on which thread runs it."""
    parallel_phases[work](ctx, [ntasks], nthreads)


def parallel_phases[
    T: AnyType,
    //,
    work: def(Pointer[T, MutUntrackedOrigin], Int) thin -> None,
](mut ctx: T, ends: List[Int], nthreads: Int):
    var first = 0
    for end in ends:
        if end > first:
            var c = _TaskCounter[T](
                Pointer(to=ctx).unsafe_origin_cast[MutUntrackedOrigin](),
                first,
                end,
            )
            parallel_run[_take_tasks[T, work]](c, min(nthreads, end - first))
        first = max(first, end)


# A thread that looks for a task goes through the places in their order. So the
# list that the step needs first belongs in the first place.
comptime N_LISTS = 14


def _pool() raises -> _PoolPtr:
    return _POOL.get_or_create_ptr()[]


def open_task_lists(nthreads: Int) -> Bool:
    """If the result is False, the caller must run its tasks itself."""
    if not _can_share(nthreads) or nthreads - 1 > parallelism_level():
        return False
    try:
        var pool = _pool()
        var free = 0
        return len(pool[].groups) >= nthreads and Atomic[Int].compare_exchange(
            pool[].list_threads(), free, nthreads
        )
    except:
        return False


def post_tasks[
    T: AnyType,
    //,
    work: def(Pointer[T, MutUntrackedOrigin], Int) thin -> None,
](at: Int, ctx: Pointer[T, MutUntrackedOrigin], var ends: List[Int]):
    """`ctx` must stay in its place until finish_tasks. A task must not start a
    section of several threads, because the calling thread needs the workers for
    its own."""
    finish_tasks(at)
    try:
        var pool = _pool()
        pool[].posted[at] = _Posted(
            _erased_task[T, work], ctx.unsafe_bitcast[NoneType](), ends^
        )
        debug_assert(
            pool[].posted[at].ntasks() < _PART,
            "post_tasks: too many tasks for the ticket",
        )
        Atomic[Int].store(pool[].done(at), 0)
        _ = Atomic[Int].fetch_add(pool[].ticket(at), _PART * _PART)
        _open_phase(pool, at, 0)
        for w in range(1, Atomic[Int].load(pool[].list_threads())):
            if Atomic[Int].load(pool[].cell(w)) == _GONE:
                _start_worker(pool, w, _IDLE)
    except:
        pass  # There is a pool since open_task_lists.


def finish_tasks(at: Int):
    try:
        var pool = _pool()
        var n = pool[].posted[at].ntasks()
        while Atomic[Int].load[ordering=Ordering.acquire](pool[].done(at)) < n:
            if not _run_posted(pool, at):
                _pause()
    except:
        pass  # There is a pool since open_task_lists.


def close_task_lists():
    for at in range(N_LISTS):
        finish_tasks(at)
    try:
        Atomic[Int].store[ordering=Ordering.release](
            _pool()[].list_threads(), 0
        )
    except:
        pass  # There is a pool since open_task_lists.
