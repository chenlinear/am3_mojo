from std.math import fma

comptime FPtr = Pointer[Float64, MutUntrackedOrigin]
comptime F32Ptr = Pointer[Float32, MutUntrackedOrigin]
comptime IPtr = Pointer[Int, MutUntrackedOrigin]

comptime Vec = List[Float64]
comptime VecF = List[Float32]
comptime VecI = List[Int]

comptime VPtr = Pointer[Vec, MutUntrackedOrigin]

# A NEON register holds 2 x f64. LLVM splits the wider vectors of the hot loops,
# which gives extra instruction-level parallelism.
comptime WD = 8


@inline(.always)
def zeros(n: Int) -> Vec:
    return Vec(length=n, fill=0.0)


@inline(.always)
def zerosf(n: Int) -> VecF:
    return VecF(length=n, fill=Float32(0.0))


@inline(.always)
def zerosi(n: Int) -> VecI:
    return VecI(length=n, fill=0)


@inline(.always)
def pd(ref v: Vec) -> FPtr:
    return (
        v.unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_origin_cast[MutUntrackedOrigin]()
    )


@inline(.always)
def pf(ref v: VecF) -> F32Ptr:
    return (
        v.unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_origin_cast[MutUntrackedOrigin]()
    )


@inline(.always)
def pi_(ref v: VecI) -> IPtr:
    return (
        v.unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_origin_cast[MutUntrackedOrigin]()
    )


@inline(.always)
def vp(ref v: Vec) -> VPtr:
    return (
        Pointer(to=v)
        .unsafe_mut_cast[True]()
        .unsafe_origin_cast[MutUntrackedOrigin]()
    )


def fill_zero(mut v: Vec):
    var p = pd(v)
    for i in range(len(v)):
        p[unsafe_offset=i] = 0.0


def fill_zero(mut v: VecF):
    var p = pf(v)
    for i in range(len(v)):
        p[unsafe_offset=i] = 0.0


def clear(p: FPtr, n: Int):
    """In a step, most arrays of the processes that are off are zero already.
    To see this takes less time than to write them again."""
    comptime W = 4 * WD
    var bits = p.unsafe_bitcast[UInt64]()
    var i = 0
    while i + W <= n:
        if bits.unsafe_offset(i).unsafe_load[width=W]().reduce_or() != 0:
            break
        i += W
    while i < n:
        p[unsafe_offset=i] = 0.0
        i += 1


def clear(mut v: Vec):
    clear(pd(v), len(v))


def fill(mut v: Vec, value: Float64):
    var p = pd(v)
    for i in range(len(v)):
        p[unsafe_offset=i] = value


def resize_zero(mut v: Vec, n: Int):
    if len(v) != n:
        v = zeros(n)
    else:
        fill_zero(v)


@inline(.always)
def _all_zero(p: FPtr) -> Bool:
    return p.unsafe_load[width=WD]().eq(0.0).reduce_and()


@inline(.always)
def nonzero_range(p: FPtr, n: Int, start: Int = 0) -> Tuple[Int, Int]:
    var hi = n
    while hi - WD >= start and _all_zero(p.unsafe_offset(hi - WD)):
        hi -= WD
    while hi > start and p[unsafe_offset=hi - 1] == 0.0:
        hi -= 1
    if hi <= start:
        return (0, 0)
    var lo = start
    while lo + WD <= hi and _all_zero(p.unsafe_offset(lo)):
        lo += WD
    while p[unsafe_offset=lo] == 0.0:
        lo += 1
    return (lo, hi)


def any_nonzero(v: Vec) -> Bool:
    """The search starts at the top, because most spectra that hold anything
    reach further up than down."""
    var p = pd(v)
    var i = len(v)
    while i >= WD:
        i -= WD
        if not _all_zero(p.unsafe_offset(i)):
            return True
    while i > 0:
        i -= 1
        if p[unsafe_offset=i] != 0.0:
            return True
    return False


def nonzero_top(v: Vec) -> Int:
    return nonzero_range(pd(v), len(v))[1]


def copy_into(mut dst: Vec, src: Vec):
    """If the lengths agree, the copy needs no allocation. The lengths differ
    the first time, or on another grid."""
    if len(dst) != len(src):
        dst = src.copy()
        return
    var d = pd(dst)
    var q = pd(src)
    for i in range(len(src)):
        d[unsafe_offset=i] = q[unsafe_offset=i]


# Most sources and rates of a step are sums of arrays. In a loop over
# self.c[q][i], the compiler loads the address of each array again for every
# bin. It cannot tell that the stores leave the addresses alone. So the sums go
# through the two functions below. A factor of 0 stands for a process that is
# off, whose array can hold anything.


def sum_into(mut q: Vec, *x: FPtr):
    set_scaled(pd(q), x[0], len(q))
    for k in range(1, len(x)):
        add_scaled(pd(q), x[k], len(q))


@inline(.never)
def set_scaled(q: FPtr, x: FPtr, n: Int, f: Float64 = 1.0):
    if f == 0.0:
        for i in range(n):
            q[unsafe_offset=i] = 0.0
        return
    for i in range(n):
        q[unsafe_offset=i] = f * x[unsafe_offset=i]


@inline(.never)
def add_scaled(q: FPtr, x: FPtr, n: Int, f: Float64 = 1.0):
    if f == 0.0:
        return
    var fw = SIMD[DType.float64, WD](f)
    var i = 0
    while i + WD <= n:
        var p = q.unsafe_offset(i)
        p.unsafe_store(
            fma(
                fw,
                x.unsafe_offset(i).unsafe_load[width=WD](),
                p.unsafe_load[width=WD](),
            )
        )
        i += WD
    while i < n:
        q[unsafe_offset=i] = fma(f, x[unsafe_offset=i], q[unsafe_offset=i])
        i += 1
