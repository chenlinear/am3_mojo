"""The peak rates of one core of this machine, for speed_limit.py: operations
per second of each kind that am3_mojo.utils.count counts.

usage: speed_limit_rates (no arguments)
The program prints one JSON line: {"block": rate, "kernel": rate, ...}, with
the names of the kinds in lower case as keys.

Each multiply-add loop does nothing but the operation of its kind, on data that
stays in the first-level cache. It runs with several vector widths and numbers
of sums in flight. The fastest counts, because the best shape depends on the
processor (its vector registers, and how many multiply-adds it starts per
cycle). The libm rate is the mean over exp, expm1 and log, the calls of the
solver.
"""

from std.sys import simd_width_of
from std.time import perf_counter_ns
from am3_mojo.utils.buffers import FPtr, Vec, pd
from am3_mojo.utils.libm import c_exp, c_expm1, c_log

comptime NW = simd_width_of[DType.float64]()
comptime N = 512
comptime MIN_NS = 20000000
comptime BEST_OF = 5


def block[W: Int, R: Int, C: Int](p: FPtr, u: FPtr) -> Float64:
    """The loop reads its values as the register blocks of the inverse-Compton
    emission do."""
    comptime V = SIMD[DType.float64, W]
    var a = Array[V, R * C](fill=V(0))
    for s in range(N):
        var x = Array[V, R](fill=V(0))
        comptime for q in range(R):
            x[q] = p.unsafe_offset((s * R + q) * W).unsafe_load[width=W]()
        comptime for l in range(C):
            var ul = V(u[unsafe_offset=s + l])
            comptime for q in range(R):
                a[l * R + q] = x[q].fma(ul, a[l * R + q])
    var t = V(0)
    comptime for k in range(R * C):
        t += a[k]
    return t.reduce_add()


def kernel[W: Int, A: Int](p: FPtr, u: FPtr) -> Float64:
    """Every multiply-add reads its own kernel value, as in the products with
    a kernel of one index (DiagonalKernel)."""
    comptime V = SIMD[DType.float64, W]
    var a = Array[V, A](fill=V(0))
    for s in range(N):
        var ul = V(u[unsafe_offset=s])
        comptime for k in range(A):
            a[k] = (
                p.unsafe_offset(s + k * W).unsafe_load[width=W]().fma(ul, a[k])
            )
    var t = V(0)
    comptime for k in range(A):
        t += a[k]
    return t.reduce_add()


def pair[W: Int, A: Int](p: FPtr, u: FPtr) -> Float64:
    comptime V = SIMD[DType.float64, W]
    var a = Array[V, A](fill=V(0))
    for s in range(N // 2):
        comptime for k in range(A):
            var o = (s * A + k) * W
            a[k] = (
                p.unsafe_offset(o)
                .unsafe_load[width=W]()
                .fma(u.unsafe_offset(o).unsafe_load[width=W](), a[k])
            )
    var t = V(0)
    comptime for k in range(A):
        t += a[k]
    return t.reduce_add()


def libm(p: FPtr, u: FPtr) -> Float64:
    var s = 0.0
    for i in range(N):
        s += (
            c_exp(p[unsafe_offset=i])
            + c_expm1(p[unsafe_offset=i])
            + c_log(u[unsafe_offset=i])
        )
    return s


def rate[
    run: def(FPtr, FPtr) thin -> Float64
](p: FPtr, u: FPtr, ops: Int) -> Float64:
    """Each pass writes its result into the input, so the compiler cannot take
    the pass out of the loop. The change is far below the round-off of the
    value there."""
    var reps = 1
    var best = 0.0
    var timings = 0
    while timings < BEST_OF:
        var t0 = perf_counter_ns()
        for _ in range(reps):
            u[unsafe_offset=0] = 1.0 + 1.0e-300 * run(p, u)
        var dt = perf_counter_ns() - t0
        if dt < MIN_NS and timings == 0:
            reps *= 2
            continue
        best = max(best, Float64(ops) * Float64(reps) * 1.0e9 / Float64(dt))
        timings += 1
    return best


def main():
    # pair[NW, 16] reads 8 NW N values of both inputs. The shapes of width 8
    # read up to 16 N values, and the scalar reads end at N + 3.
    var n = max(8 * NW, 16) * N + 64
    var kern = Vec(length=n, fill=0.0)
    var vec = Vec(length=n, fill=0.0)
    for i in range(len(kern)):
        kern[i] = 1.0 - 1.0e-7 * Float64(i % 1000)
        vec[i] = 1.0 + 1.0e-7 * Float64(i % 777)
    var p = pd(kern)
    var u = pd(vec)
    var r_block = max(
        max(
            rate[block[NW, 2, 2]](p, u, 4 * NW * N),
            rate[block[NW, 2, 4]](p, u, 8 * NW * N),
        ),
        max(
            rate[block[NW, 4, 2]](p, u, 8 * NW * N),
            rate[block[NW, 4, 4]](p, u, 16 * NW * N),
        ),
    )
    r_block = max(
        r_block,
        max(
            rate[block[8, 1, 4]](p, u, 32 * N),
            rate[block[8, 2, 4]](p, u, 64 * N),
        ),
    )
    var r_kernel = max(
        max(
            rate[kernel[NW, 4]](p, u, 4 * NW * N),
            rate[kernel[NW, 8]](p, u, 8 * NW * N),
        ),
        max(
            rate[kernel[NW, 16]](p, u, 16 * NW * N),
            rate[kernel[8, 4]](p, u, 32 * N),
        ),
    )
    var r_pair = max(
        max(
            rate[pair[NW, 4]](p, u, 4 * NW * (N // 2)),
            rate[pair[NW, 8]](p, u, 8 * NW * (N // 2)),
        ),
        max(
            rate[pair[NW, 16]](p, u, 16 * NW * (N // 2)),
            rate[pair[8, 4]](p, u, 32 * (N // 2)),
        ),
    )
    for i in range(N):
        kern[i] = -20.0 + 40.0 * Float64(i) / Float64(N)
        vec[i] = 1.0e-6 + 3.0 * Float64(i) / Float64(N)
    var r_libm = rate[libm](p, u, 3 * N)
    print(
        '{"block": ',
        r_block,
        ', "kernel": ',
        r_kernel,
        ', "pair": ',
        r_pair,
        ', "libm": ',
        r_libm,
        "}",
        sep="",
    )
    _ = kern^  # The rates read and write these vectors through pointers.
    _ = vec^
