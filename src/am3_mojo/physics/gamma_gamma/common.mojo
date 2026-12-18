"""The channels gamma gamma -> mu+ mu- and gamma gamma -> pi+ pi- share the
parts of this file."""

from std.math import floor
from am3_mojo.utils.buffers import FPtr
from am3_mojo.utils.libm import c_log, c_log1p


@fieldwise_init
struct GGCoef(Copyable, ImplicitlyCopyable, Movable):
    var c0: Float64
    var c1: Float64
    var c2: Float64
    var c3: Float64
    var c4: Float64
    var a1: Float64
    var a2: Float64


@inline(.always)
def _g01(
    c: GGCoef, xa: Float64, xb: Float64, ya: Float64, yb: Float64
) -> Tuple[Float64, Float64]:
    """The caller must give ya = 1 - xa and yb = 1 - xb accurately. Where xb/xa
    or yb/ya is close to 1, the code takes its logarithm from
    xb - xa = ya - yb (log1p). So nothing cancels where x or 1 - x is small."""
    var dx = xb - xa
    var p = xa
    var S1 = xb + p
    p *= xa
    var S2 = xb * S1 + p
    p *= xa
    var S3 = xb * S2 + p
    p *= xa
    var S4 = xb * S3 + p
    p *= xa
    var S5 = xb * S4 + p
    var g0 = (
        2.0
        * dx
        * (
            c.c0
            + c.c1 * S1 / 2.0
            + c.c2 * S2 / 3.0
            + c.c3 * S3 / 4.0
            + c.c4 * S4 / 5.0
        )
    )
    var g1 = (
        2.0
        * dx
        * (
            c.c0 * S1 / 2.0
            + c.c1 * S2 / 3.0
            + c.c2 * S3 / 4.0
            + c.c3 * S4 / 5.0
            + c.c4 * S5 / 6.0
        )
    )
    if c.a1 != 0.0 or c.a2 != 0.0:
        var dlnx = c_log1p(dx / xa) if dx < 0.5 * xa else c_log(xb / xa)
        var dlny = c_log1p(-dx / ya) if dx < 0.5 * ya else c_log(yb / ya)
        var dlnxy = dlnx - dlny
        var dinvy = dx / (ya * yb)
        var dinvx = dx / (xa * xb)
        g0 += 0.5 * c.a1 * dlnxy + 0.125 * c.a2 * (dinvx + dinvy + 2.0 * dlnxy)
        g1 += -0.5 * c.a1 * dlny + 0.125 * c.a2 * (dlnxy + dinvy)
    return (g0, g1)


def _add_shares(
    c: GGCoef,
    beta: Float64,
    eps: Float64,
    w: Float64,
    xk: FPtr,
    yk: FPtr,
    kmax: Int,
    dl: Float64,
    dst: FPtr,
) -> Float64:
    """dst must hold kmax + 2 values. The last value is partial."""
    var xlo = eps / (2.0 * (1.0 + beta))
    var ylo = 0.5 * (1.0 + beta)
    var xhi = ylo
    var yhi = xlo
    var tot = _g01(c, xlo, xhi, ylo, yhi)[0]
    var ktop = Int(floor(-c_log(xhi) / dl))
    var kbot = min(Int(floor(-c_log(xlo) / dl)), kmax)
    for k in range(max(ktop, 0), kbot + 1):
        var x0 = xk[unsafe_offset=k + 1]
        var x1 = xk[unsafe_offset=k]
        var xa = x0
        var ya = yk[unsafe_offset=k + 1]
        if x0 <= xlo:
            xa = xlo
            ya = ylo
        var xb = x1
        var yb = yk[unsafe_offset=k]
        if x1 >= xhi:
            xb = xhi
            yb = yhi
        if xb <= xa:
            continue
        var g = _g01(c, xa, xb, ya, yb)
        var h = w / (x1 - x0)
        dst[unsafe_offset=k] += h * (g[1] - x0 * g[0])
        dst[unsafe_offset=k + 1] += h * (x1 * g[0] - g[1])
    return w * tot
