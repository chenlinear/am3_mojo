"""The module counts the operations that a step runs, for the speed limit of
tests/benchmark/speed_limit.py.

Only a counting build (`mojo build -D AM3_COUNT=1`, `make build-count`) counts.
In every other build, `count_ops` is empty, so the kernels compile to the code
that they have without it.

The counters are not atomic, so a counting build runs every parallel section on
the calling thread (parallel_run).

Mojo has no global variables. `_Global` is the store of the standard library for
the state of a process."""

from std.ffi import _Global
from std.os import getenv
from std.sys import is_defined

comptime COUNTING = is_defined["AM3_COUNT"]()

# The kinds differ in what a multiply-add reads from memory, which sets the rate
# that a core reaches (tests/benchmark/speed_limit_rates.mojo measures it). A
# loop counts as the kind nearest to the number of values that it reads for each
# multiply-add: few (OPS_BLOCK), one (OPS_KERNEL) or two (OPS_PAIR).
comptime OPS_BLOCK = 0
comptime OPS_KERNEL = 1
comptime OPS_PAIR = 2
comptime OPS_LIBM = 3
comptime N_OPS = 4


struct _Counters(Movable):
    var n: Array[Int, N_OPS]
    var kind: Int

    def __init__(out self):
        self.n = Array[Int, N_OPS](fill=0)
        self.kind = 0
        try:
            var k = Int(getenv("AM3_COUNT_KIND"))
            if k >= 0 and k < N_OPS:
                self.kind = k
        except:
            pass


def _new_counters() -> _Counters:
    return _Counters()


comptime _COUNTERS = _Global["am3_mojo_op_counters", _new_counters]


def _add(kind: Int, n: Int):
    try:
        _COUNTERS.get_or_create_ptr()[].n[kind] += n
    except:
        pass


@inline(.always)
def count_ops(kind: Int, n: Int):
    comptime if COUNTING:
        _add(kind, n)


def counted() -> Int:
    try:
        ref c = _COUNTERS.get_or_create_ptr()[]
        return c.n[c.kind]
    except:
        return 0


def counted_of(kind: Int) -> Int:
    try:
        return _COUNTERS.get_or_create_ptr()[].n[kind]
    except:
        return 0
