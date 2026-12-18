"""The module follows the piece of GSL that AM3 uses from `gsl_spline`."""

from std.utils.numerics import nan
from am3_mojo.utils.buffers import FPtr


struct LinearSpline(Copyable, Movable):
    """The struct follows `gsl_spline` with `gsl_interp_linear` +
    `gsl_interp_accel`.

    GSL copies the arrays on `gsl_spline_init`, but the spline keeps raw
    pointers to them. The caller must make sure that the arrays outlive the
    spline and do not change during its use, as in AM3."""

    var xa: FPtr
    var ya: FPtr
    var size: Int
    var xmin: Float64
    var xmax: Float64
    var cache: Int
    var error: Bool

    def __init__(out self, xa: FPtr, ya: FPtr, size: Int):
        self.xa = xa
        self.ya = ya
        self.size = size
        self.xmin = xa[unsafe_offset=0]
        self.xmax = xa[unsafe_offset=size - 1]
        self.cache = 0
        self.error = False

    @inline(.always)
    def _bsearch(self, x: Float64, index_lo: Int, index_hi: Int) -> Int:
        var ilo = index_lo
        var ihi = index_hi
        while ihi > ilo + 1:
            var i = (ihi + ilo) // 2
            if self.xa[unsafe_offset=i] > x:
                ihi = i
            else:
                ilo = i
        return ilo

    @inline(.always)
    def _find(mut self, x: Float64) -> Int:
        """GSL bisects the whole range above or below the cached cell. Here the
        search starts next to it, with steps that double, because the callers' x
        mostly move by a few cells. The cell found is the same."""
        var c = self.cache
        if x < self.xa[unsafe_offset=c]:
            var hi = c
            var step = 1
            var lo = max(hi - step, 0)
            while lo > 0 and self.xa[unsafe_offset=lo] > x:
                hi = lo
                step *= 2
                lo = max(hi - step, 0)
            self.cache = self._bsearch(x, lo, hi)
        elif x >= self.xa[unsafe_offset=c + 1]:
            var lo = min(c + 1, self.size - 2)
            var step = 1
            var hi = min(lo + step, self.size - 1)
            while hi < self.size - 1 and self.xa[unsafe_offset=hi] <= x:
                lo = hi
                step *= 2
                hi = min(lo + step, self.size - 1)
            self.cache = self._bsearch(x, lo, hi)
        return self.cache

    @inline(.always)
    def hint(mut self, i: Int):
        """Any cell gives the same result."""
        self.cache = min(max(i, 0), self.size - 2)

    @inline(.always)
    def eval(mut self, x: Float64) -> Float64:
        """eval follows gsl_spline_eval. Out-of-range input is a GSL domain
        error, which aborts the C++ program. Here, eval sets `error` and returns
        NaN for it, as for a NaN input, which GSL lets through."""
        if not (x >= self.xmin and x <= self.xmax):
            self.error = True
            return nan[DType.float64]()
        var index = self._find(x)
        var x_lo = self.xa[unsafe_offset=index]
        var x_hi = self.xa[unsafe_offset=index + 1]
        var y_lo = self.ya[unsafe_offset=index]
        var y_hi = self.ya[unsafe_offset=index + 1]
        var dx = x_hi - x_lo
        if dx > 0.0:
            return y_lo + (x - x_lo) / dx * (y_hi - y_lo)
        return 0.0
