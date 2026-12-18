"""AM3's muon decays, mu -> e nu_mu nu_e, of the mu+ and mu- of both
helicities.

The spectra are polynomials of the energy fraction x:

    x FNU1(x, 1) = 4/3 (x - x^4),
    x FNU1(x, -1) = 2 x - 6 x^3 + 4 x^4,
    x FNU2(x, 1) = 4 (x - 3 x^2 + 3 x^3 - x^4),
    x FNU2(x, -1) = 12 (x^2 - 2 x^3 + x^4).

One grid step down takes x to r x, with r = exp(-dlnE). So the running sums over
the muons from each bin on,

    T_m[j] = sum_(k >= j) (E_j / E_k)^m w[k],  m = 1 .. 4,

come from those of the next bin, and the four of them give every product.

All spectra vanish at x = 1. So no muon makes a product in its own bin, and bin
j takes the sums T_m[j + 1]. The first products of a muon have x = r. There, the
powers cancel each other up to a factor of 3000, which takes four of the 16
digits of the sums.

The comment marked "AM3 bug" says where a spectrum differs from AM3's."""

from am3_mojo.model.arrays import AM3Arrays
from am3_mojo.utils.buffers import FPtr, Vec, nonzero_top, pd, zeros
from am3_mojo.utils.constants import MASS_MU, TAU_MU
from am3_mojo.utils.count import OPS_BLOCK, count_ops
from am3_mojo.utils.libm import c_exp

# The helicity +1 spectra belong to mu-_L and mu+_R, and the helicity -1
# spectra to mu-_R and mu+_L.
comptime F4 = SIMD[DType.float64, 4]
comptime F2 = SIMD[DType.float64, 2]


@inline(.never)
def _products[
    neutrinos: Bool
](
    muons: Array[FPtr, 4],
    rate: FPtr,
    top: Int,
    row0: Int,
    rows: Int,
    dlnE: Float64,
    nu_mu: Array[FPtr, 2],
    nu_e: Array[FPtr, 2],
):
    """Both spectra share g, the terms x and x^4 of helicity +1 and the term x^4
    of helicity -1:
    FNU1 = g + 2 x - 6 x^3 and FNU2 = 3 (g + 4 x^2 - 8 x^3) - 12 x^2 + 12 x^3,
    where the last two terms are those of helicity +1."""
    var r = c_exp(-dlnE)
    var r2 = r * r
    var r3 = r2 * r
    var r4 = r2 * r2
    var t1 = F4(0.0)
    var t2 = F4(0.0)
    var t3 = F4(0.0)
    var t4 = F4(0.0)
    for i in range(max(top + row0, 0), rows):
        for c in range(2):
            nu_mu[c][unsafe_offset=i] = 0.0
            comptime if neutrinos:
                nu_e[c][unsafe_offset=i] = 0.0
    count_ops(OPS_BLOCK, max(top + row0, 0) * (40 if neutrinos else 26))
    for j in range(top - 1, -row0 - 1, -1):
        var i = j + row0
        if i < rows:
            var p1 = t1.slice[2, offset=0]()
            var p4 = t4.slice[2, offset=0]()
            var m1 = t1.slice[2, offset=2]()
            var m3 = t3.slice[2, offset=2]()
            var m4 = t4.slice[2, offset=2]()
            var g = p1.fma(
                F2(4.0 / 3.0 * r),
                p4.fma(F2(-4.0 / 3.0 * r4), m4 * F2(4.0 * r4)),
            )
            var f1 = m1.fma(F2(2.0 * r), m3.fma(F2(-6.0 * r3), g))
            nu_mu[0][unsafe_offset=i] = f1[0]
            nu_mu[1][unsafe_offset=i] = f1[1]
            comptime if neutrinos:
                var d2 = t2.slice[2, offset=2]() - t2.slice[2, offset=0]()
                var d3 = m3.fma(F2(-2.0), t3.slice[2, offset=0]())
                var f2 = F2(3.0) * d2.fma(F2(4.0 * r2), d3.fma(F2(4.0 * r3), g))
                nu_e[0][unsafe_offset=i] = f2[0]
                nu_e[1][unsafe_offset=i] = f2[1]
        var w = F4(0.0)
        if j >= 0:
            w = F4(
                muons[0][unsafe_offset=j],
                muons[1][unsafe_offset=j],
                muons[2][unsafe_offset=j],
                muons[3][unsafe_offset=j],
            ) * F4(rate[unsafe_offset=j])
        t1 = t1.fma(F4(r), w)
        comptime if neutrinos:
            t2 = t2.fma(F4(r2), w)
        t3 = t3.fma(F4(r3), w)
        t4 = t4.fma(F4(r4), w)


struct MuonDecay(Copyable, Movable):
    var verbose: Bool
    var rate: Vec

    def __init__(out self, verbose: Bool):
        self.verbose = verbose
        self.rate = Vec()

    def initialize_kernels(mut self, dat: AM3Arrays):
        self.rate = zeros(dat.nbins_had)
        for i in range(dat.nbins_had):
            self.rate[i] = MASS_MU / TAU_MU / dat.egrid_had[i] * dat.dlnE

    @staticmethod
    def _set(dat: AM3Arrays, first: Int) -> Tuple[Array[FPtr, 4], Int]:
        var top = 0
        for s in range(4):
            top = max(top, nonzero_top(dat.n[first + s]))
        var m: Array[FPtr, 4] = [
            pd(dat.n[first + 2]),
            pd(dat.n[first + 1]),
            pd(dat.n[first + 3]),
            pd(dat.n[first]),
        ]
        return (m^, top)

    def Calc_MUtoNU(self, dat: AM3Arrays, muons: List[Int], res: List[FPtr]):
        if self.verbose:
            print("computing muon decay to neutrinos terms")
        for k in range(len(muons)):
            var s = Self._set(dat, muons[k])
            _products[True](
                s[0],
                pd(self.rate),
                s[1],
                dat.ind_min_energy_nu,
                dat.nbins_nu,
                dat.dlnE,
                [res[4 * k + 2], res[4 * k + 3]],
                [res[4 * k + 1], res[4 * k]],
            )

    def Calc_MUtoE(self, dat: AM3Arrays, muons: Int, ele: FPtr, pos: FPtr):
        """The e+- have the spectrum of the nu_mu-type neutrino (V-A). AM3 gave
        the e+- of both helicities 4/3 (1 - x^3), the spectrum of helicity +1.
        So the e+- of helicity -1 got 0.40 of the muon energy, not 0.30
        (AM3 bug)."""
        if self.verbose:
            print("computing muon decay to pairs terms")
        var s = Self._set(dat, muons)
        var res: Array[FPtr, 2] = [ele, pos]
        _products[False](
            s[0],
            pd(self.rate),
            s[1],
            dat.ind_min_energy_lep_hadgrid,
            dat.nbins_lep,
            dat.dlnE,
            res,
            res,
        )
