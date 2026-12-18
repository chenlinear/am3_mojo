"""Sums in Float32 take their values from this module. A register holds twice
as many Float32 values as Float64 values, and the memory takes half the time.

A Float32 has 24 bits and covers the numbers from 2^-126 to 2^128. So the values
get a factor that moves the largest one near the upper end. The factor is a
power of two, so the rounding of a value does not depend on the others.

The number of photons falls by up to 80 decades over the photon grid, which is
more than a Float32 covers. The photons at the upper end are few, but some
products come from them alone. So a sum takes such an input in pieces with
factors of their own (Pieces)."""

from std.math import frexp, isfinite, ldexp
from std.memory import bitcast
from am3_mojo.utils.buffers import F32Ptr, FPtr, Vec, WD, pd


# The largest factor is 2^_MOST, so that a product of such a factor with values
# near 1 is finite.
comptime _MOST = 900


def power_of_2(top: Float64, exponent: Int) -> Float64:
    if not (top > 0.0 and isfinite(top)):
        return 1.0
    return ldexp(
        Float64(1.0), min(Int32(exponent) - Int32(frexp(top)[1]), _MOST)
    )


def times_pow2(x: Float64, n: Int) -> Float64:
    """Mojo's ldexp takes n only from -1022 to 1023, so the factor comes in
    steps of up to 2^1000. The result is exact unless it falls below the normal
    numbers."""
    var y = x
    var m = n
    while m < -1000:
        y *= ldexp(Float64(1.0), Int32(-1000))
        m += 1000
    while m > 1000:
        y *= ldexp(Float64(1.0), Int32(1000))
        m -= 1000
    return y * ldexp(Float64(1.0), Int32(m))


def largest(x: FPtr, n: Int) -> Float64:
    var all = SIMD[DType.float64, WD](0.0)
    var i = 0
    while i + WD <= n:
        all = max(all, abs(x.unsafe_offset(i).unsafe_load[width=WD]()))
        i += WD
    var top = all.reduce_max()
    while i < n:
        top = max(top, abs(x[unsafe_offset=i]))
        i += 1
    return top


def to_f32(f: Float64, x: FPtr, n: Int, y: F32Ptr):
    var i = 0
    while i + WD <= n:
        y.unsafe_offset(i).unsafe_store(
            (f * x.unsafe_offset(i).unsafe_load[width=WD]()).cast[
                DType.float32
            ]()
        )
        i += WD
    while i < n:
        y[unsafe_offset=i] = Float32(f * x[unsafe_offset=i])
        i += 1


def _extremes(x: FPtr, n: Int) -> Tuple[Float64, Float64]:
    """The extremes come from the upper halves of the values, which hold the
    exponent and 20 digits."""
    comptime Half = SIMD[DType.uint32, WD]
    comptime DIGITS = UInt32(0x7FFFFFFF)
    var most = Half(0)
    # A zero minus 1 is the largest UInt32, so a zero is never the smallest
    # value.
    var least = Half(UInt32.max)
    var i = 0
    while i < n:
        var v: SIMD[DType.float64, WD]
        if i + WD <= n:
            v = x.unsafe_offset(i).unsafe_load[width=WD]()
        else:
            v = 0.0
            for l in range(n - i):
                v[l] = x[unsafe_offset=i + l]
        var h = (bitcast[DType.uint64, WD](v) >> 32).cast[DType.uint32]()
        h &= Half(DIGITS)
        most = max(most, h)
        least = min(least, h - 1)
        i += WD
    var top = UInt64(most.reduce_max()) << 32
    if top == 0:
        return (0.0, Float64.max)
    var low = (UInt64(least.reduce_min()) + 1) << 32
    return (bitcast[DType.float64](top), bitcast[DType.float64](low))


struct Pieces(Copyable, Movable):
    """The pieces of an input overlap. A block of sums then takes all its terms
    from one piece (at), and so with one factor.

    A piece takes one more block as long as its values span at most SPAN. So
    most inputs have few pieces, and no product of such a value is too small for
    a Float32."""

    comptime STEP = 64
    comptime ZEROS = 32
    comptime SPAN = 1.0e30

    var blocks: Int
    var values: Vec

    def __init__(out self):
        self.blocks = 0
        self.values = Vec()

    def fill(
        mut self,
        x: FPtr,
        n: Int,
        reach: Int,
        top: Int,
        reverse: Bool = False,
        all_before: Bool = False,
    ):
        comptime S = Self.STEP
        var blocks = (max(n, 1) + S - 1) // S
        var room = (
            2 * blocks
            + (Self.ZEROS + blocks * (S + reach + Self.ZEROS)) // 2
            + 1
        )
        if len(self.values) < room:
            self.values = Vec(unsafe_uninit_length=room)
        self.blocks = blocks
        var all = pd(self.values).unsafe_bitcast[Float32]()
        var to = 4 * blocks + Self.ZEROS
        _fill_zero(all.unsafe_offset(to - Self.ZEROS), Self.ZEROS)
        var most = 0.0
        var block = 0
        while block < blocks:
            var first = block * S
            if not all_before:
                most = 0.0
            var least = Float64.max
            var end = first
            var next = block
            while next < blocks:
                var stop = min((next + 1) * S + reach - 1, n)
                var m = max(stop - end, 0)
                var of = n - stop if reverse else end
                var hi: Float64
                var lo: Float64
                hi, lo = _extremes(x.unsafe_offset(of), m)
                hi = max(hi, most)
                lo = min(lo, least)
                if next > block and hi > Self.SPAN * lo:
                    break
                most = hi
                least = lo
                end = max(stop, end)
                next += 1
            var f = power_of_2(most, top)
            var m = end - first
            if reverse:
                _to_f32_reversed(
                    f, x.unsafe_offset(n - end), m, all.unsafe_offset(to)
                )
            else:
                to_f32(f, x.unsafe_offset(first), m, all.unsafe_offset(to))
            _fill_zero(all.unsafe_offset(to + m), Self.ZEROS)
            for b in range(block, next):
                self.values[2 * b] = f
                self.values[2 * b + 1] = Float64(to - first)
            to += m + Self.ZEROS
            block = next

    @inline(.always)
    def at(self, i: Int) -> Tuple[F32Ptr, Float64]:
        """A sum can read only the entries from i to i + reach - 1 of the input
        and the zeros beside it."""
        var b = min(max(i, 0) // Self.STEP, self.blocks - 1)
        return (
            pd(self.values)
            .unsafe_bitcast[Float32]()
            .unsafe_offset(Int(self.values[2 * b + 1]) + i),
            self.values[2 * b],
        )

    def smallest_factor(self) -> Float64:
        var f = self.values[0]
        for b in range(1, self.blocks):
            f = min(f, self.values[2 * b])
        return f


def _fill_zero(x: F32Ptr, n: Int):
    for i in range(n):
        x[unsafe_offset=i] = 0.0


def _to_f32_reversed(f: Float64, x: FPtr, n: Int, y: F32Ptr):
    var i = 0
    while i + WD <= n:
        y.unsafe_offset(i).unsafe_store(
            (f * x.unsafe_offset(n - WD - i).unsafe_load[width=WD]())
            .cast[DType.float32]()
            .reversed()
        )
        i += WD
    while i < n:
        y[unsafe_offset=i] = Float32(f * x[unsafe_offset=n - 1 - i])
        i += 1
