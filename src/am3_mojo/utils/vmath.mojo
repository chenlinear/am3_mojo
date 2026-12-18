"""The module gives exp, expm1, log and log1p of several values at once.

The C library takes one value per call. These functions take as many values as
the SIMD type holds, in about the time of one or two calls. A value does not
depend on the others or on their number. The errors are below 2 units in the
last place. The module std.math has no expm1 of this kind, and its exp is
less accurate."""

from am3_mojo.utils.count import OPS_BLOCK, count_ops
from am3_mojo.utils.libm import c_log

comptime F64v[W: Int] = SIMD[DType.float64, W]

comptime _INV_LN2 = 1.4426950408889634
# ln 2 = _LN2 + _LN2_REST. A fused multiply-add takes k ln 2 off x with one
# rounding.
comptime _LN2 = 0.6931471805599453
comptime _LN2_REST = 2.3190468138462996e-17
# log adds k _LN2_HI, which is exact.
comptime _LN2_HI = 6.93147180369123816490e-01
comptime _LN2_LO = 1.90821492927058770002e-10
# Below this, exp returns 0 in place of a number under 1e-307.
comptime _EXP_LOW = -707.0
comptime _EXP_HIGH = 709.4
# The bits of sqrt(1/2).
comptime _SQRT_HALF = 0x3FE6A09E667F3BCD


@inline(.always)
def _reduce[W: Int](x: F64v[W]) -> Tuple[F64v[W], F64v[W], F64v[W]]:
    """The result holds for x in the range of exp."""
    var k = (x * _INV_LN2).__round__()
    var r = (-k).fma(F64v[W](_LN2), x)
    r = (-k).fma(F64v[W](_LN2_REST), r)
    var r2 = r * r
    var r4 = r2 * r2
    # With |r| <= ln(2) / 2, the first term that the Taylor series leaves out
    # is 1.2e-17 of the sum.
    var a = r.fma(F64v[W](1.0 / 24.0), F64v[W](1.0 / 6.0))
    var b = r.fma(F64v[W](1.0 / 720.0), F64v[W](1.0 / 120.0))
    var c = r.fma(F64v[W](1.0 / 40320.0), F64v[W](1.0 / 5040.0))
    var d = r.fma(F64v[W](1.0 / 3628800.0), F64v[W](1.0 / 362880.0))
    var e = r.fma(F64v[W](1.0 / 479001600.0), F64v[W](1.0 / 39916800.0))
    var f = F64v[W](1.0 / 6227020800.0)
    var ab = r2.fma(b, a)
    var cd = r2.fma(d, c)
    var ef = r2.fma(f, e)
    var q = r4.fma(r4.fma(ef, cd), ab)
    q = r.fma(q, F64v[W](0.5))
    q = r.fma(q, F64v[W](1.0))
    var bits = (k.cast[DType.int64]() + 1023) << 52
    return (r, q, F64v[W](from_bits=bits.cast[DType.uint64]()))


@inline(.always)
def v_exp[W: Int](x: F64v[W]) -> F64v[W]:
    count_ops(OPS_BLOCK, 18 * W)
    var y = x.clamp(_EXP_LOW, _EXP_HIGH)
    var r: F64v[W]
    var q: F64v[W]
    var s: F64v[W]
    r, q, s = _reduce[W](y)
    var e = s.fma(r * q, s)
    return x.lt(_EXP_LOW).select(F64v[W](0.0), e)


@inline(.always)
def v_exp_phi1[W: Int](x: F64v[W]) -> Tuple[F64v[W], F64v[W]]:
    """The result holds for x below _EXP_HIGH."""
    count_ops(OPS_BLOCK, 21 * W)
    var y = x.clamp(_EXP_LOW, _EXP_HIGH)
    var r: F64v[W]
    var q: F64v[W]
    var s: F64v[W]
    r, q, s = _reduce[W](y)
    var p = r * q
    var e = s.fma(p, s)
    var phi = s.eq(1.0).select(q, s.fma(p, s - 1.0) / x)
    return (x.lt(_EXP_LOW).select(F64v[W](0.0), e), phi)


@inline(.always)
def v_phi1[W: Int](x: F64v[W]) -> F64v[W]:
    return v_exp_phi1[W](x)[1]


@inline(.always)
def _log_parts[W: Int](u: F64v[W], rest: F64v[W]) -> F64v[W]:
    """The method is that of FreeBSD's e_log.c. The result holds for a small
    rest."""
    var ix = u.to_bits[DType.uint64]().cast[DType.int64]()
    var k = (ix - _SQRT_HALF) >> 52
    var z = F64v[W](from_bits=(ix - (k << 52)).cast[DType.uint64]())
    var dk = k.cast[DType.float64]()
    var f = z - 1.0
    var s = f / (f + 2.0)
    var w = s * s
    var w2 = w * w
    var t1 = w2.fma(
        w2.fma(
            F64v[W](1.531383769920937332e-01), F64v[W](2.222219843214978396e-01)
        ),
        F64v[W](3.999999999940941908e-01),
    )
    var t2 = w2.fma(
        w2.fma(
            w2.fma(
                F64v[W](1.479819860511658591e-01),
                F64v[W](1.818357216161805012e-01),
            ),
            F64v[W](2.857142874366239149e-01),
        ),
        F64v[W](6.666666666666735130e-01),
    )
    var R = w.fma(w.fma(t1, t2), F64v[W](0.0))
    var h = 0.5 * f * f
    var low = s.fma(h + R, dk.fma(F64v[W](_LN2_LO), rest))
    return dk.fma(F64v[W](_LN2_HI), f - (h - low))


@inline(.always)
def v_log[W: Int](x: F64v[W]) -> F64v[W]:
    count_ops(OPS_BLOCK, 20 * W)
    var y = _log_parts(x, F64v[W](0.0))
    var odd = ~(x.ge(2.3e-308) & x.le(1.7e308))
    if odd.reduce_or():
        for i in range(W):
            if odd[i]:
                y[i] = c_log(x[i])
    return y


@inline(.always)
def v_log1p[W: Int](x: F64v[W]) -> F64v[W]:
    """The result holds for x > -1 and x below 1e300. The sum 1 + x drops digits
    of x, which c gives back."""
    count_ops(OPS_BLOCK, 24 * W)
    var u = x + 1.0
    var c = x.gt(1.0).select(1.0 - (u - x), x - (u - 1.0))
    return _log_parts(u, c / u)
