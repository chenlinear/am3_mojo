"""Two photons into hadrons, gamma gamma -> hadrons, above 1.5 GeV. The
derivations are in tests/literature_checks/gamma_gamma_hadrons/README.md.

The cross section is the fit of the Particle Data Group. The hadrons are pions,
which take all the energy, as AM3's pions of pp collisions do. Their spectrum is
the one that Boyarski et al. (1976) measured for photons on protons, in the
direction of the photon. By factorization, the target does not matter there, so
each of the two photons makes the pions of its hemisphere.

A pion has the energy z1 e1 + z2 e2. Here z1 and z2 are its shares of the
light-cone momenta of the two photons, and z1 z2 = m_T^2 / s. Above 1 GeV, where
the hadron grid starts, one of the two terms is far larger than the other. So
the sum over both photons of all pions at z e counts each pion once.

The spectrum of z depends on s only through the soft pions. The code tabulates
it at a few energies (nodes) and takes linear weights in ln s between them,
which keeps the energy. Above the last node, the spectrum stays that of the
node, so only pions below z = 1e-5 are missing.

The fit of the cross section has a constant, a squared logarithm and one power
of s. So the integrals of s sigma(s) are exactly sums of five functions of the
bins. The loss rates of all nodes thus take the same five running sums over the
photons (PairRates)."""

from std.math import floor, fma, sqrt
from am3_mojo.model.arrays import AM3Arrays
from am3_mojo.utils.buffers import (
    FPtr,
    Vec,
    VecI,
    add_scaled,
    nonzero_range,
    pd,
    resize_zero,
    zeros,
)
from am3_mojo.utils.constants import (
    MASS_E,
    MASS_PI,
    MASS_PI0,
    MASS_RHO0,
    MILLIBARN,
    PI,
    RATE_SSC,
    SIGMA_T,
)
from am3_mojo.utils.count import OPS_BLOCK, OPS_PAIR, count_ops
from am3_mojo.utils.diagonals import Band, BandInput
from am3_mojo.utils.libm import c_exp, c_log
from am3_mojo.utils.linalg import least_squares
from am3_mojo.utils.specfun import gauss_legendre
from am3_mojo.utils.split_sums import (
    PAIRS,
    PlainRows,
    ROWS,
    SPLIT,
    SPLIT_PAD,
    SplitBand,
    SplitInputs,
    SplitRows,
    join_rows,
    loses_digits,
    split_factor,
    split_table,
)

# PDG 2016 (C. Patrignani et al., Chin. Phys. C 40, 100001), Sec. 51, p. 9, the
# model HPR1R2: H, P of pp and R_1 of gamma gamma [mb], M [GeV].
comptime PDG_M: Float64 = 2.1206
comptime PDG_H: Float64 = 0.2720
comptime PDG_ETA1: Float64 = 0.4473
comptime PDG_DELTA: Float64 = 3.063e-3
comptime PDG_P: Float64 = 34.41
comptime PDG_R1: Float64 = -4.0e-6
comptime PDG_S_M: Float64 = (2.0 * MASS_RHO0 + PDG_M) ** 2

# Boyarski et al. (1976), Table X, hydrogen: A_n, B_n and C_n [1/GeV] for n = 1
# to 4, and D [1/GeV], for pi+ and for pi-.
comptime PLUS_A: Array[Float64, 4] = [5.423, -8.576, 8.593, -3.962]
comptime PLUS_B: Array[Float64, 4] = [-5.007, 12.207, -20.98, 13.67]
comptime PLUS_C: Array[Float64, 4] = [1.276, 1.766, 2.299, 2.450]
comptime PLUS_D: Float64 = 7.139
comptime MINUS_A: Array[Float64, 4] = [1.154, -0.531, 0.899, -0.992]
comptime MINUS_B: Array[Float64, 4] = [-0.319, 1.906, -8.877, 7.709]
comptime MINUS_C: Array[Float64, 4] = [1.395, 2.775, 2.796, 2.580]
comptime MINUS_D: Float64 = 6.597

comptime GGH_W0: Float64 = 1.5
comptime GGH_STEP: Float64 = 1.6
comptime GGH_NODES = 10

# The five functions of the loss rates take the number u of bins above a start,
# with the step dl: 1, u, u (u - 1) / 2, e^{-PDG_ETA1 u dl} and e^{-2 u dl}.
# The last one is that of a node whose weight ends below the pairs, because its
# integral no longer grows.
comptime N_FAR = 5
comptime FAR_CLOSED = 4
# The sum of the nodes starts at the threshold, where the functions cancel. So
# the rows of this many bins stay in the band.
comptime NEAR_THRESHOLD = 2


def hadron_sigma(s: Float64) -> Float64:
    """The code takes the fit from 1.5 GeV on, where the data start."""
    var r = c_log(s / PDG_S_M)
    var mb = PDG_DELTA * PDG_DELTA * (PDG_H * r * r + PDG_P)
    mb += PDG_R1 * c_exp(-PDG_ETA1 * r)
    return mb * MILLIBARN / SIGMA_T


struct PionFit(Movable):
    """The unit of the fit drops out, because the pions take all the energy."""

    var c: Array[Float64, 4]

    def __init__(out self, mT: Float64):
        self.c = Array[Float64, 4](fill=0.0)
        self._add[PLUS_A, PLUS_B, PLUS_C](PLUS_D, mT)
        self._add[MINUS_A, MINUS_B, MINUS_C](MINUS_D, mT)

    def _add[
        A: Array[Float64, 4], B: Array[Float64, 4], C: Array[Float64, 4]
    ](mut self, D: Float64, mT: Float64):
        var pT2 = mT * mT - MASS_PI * MASS_PI
        comptime for n in range(4):
            comptime a = A[n]
            comptime b = B[n]
            comptime c2 = C[n] * C[n]
            self.c[n] += 0.5 * (a + b * c_exp(-c2 * pT2)) * c_exp(-D * mT)

    def __call__(self, x: Float64) -> Float64:
        var v = 1.0 - x
        return v * (
            self.c[0] + v * (self.c[1] + v * (self.c[2] + v * self.c[3]))
        )


def pion_p_max(s: Float64, mT: Float64) -> Float64:
    """The limit is that of gamma gamma -> pi+ pi- pi0, the lightest final state
    of three hadrons."""
    var recoil = MASS_PI + MASS_PI0
    var q = s + MASS_PI * MASS_PI - recoil * recoil
    return sqrt(max(q * q / (4.0 * s) - mT * mT, 0.0))


def pion_spectrum(W: Float64, shift: Float64, dl: Float64) -> Vec:
    """The shares of the points are linear in z, so they keep the number and the
    energy. The three charges have the same spectrum and take all the energy."""
    var gx = Vec()
    var gw = Vec()
    gauss_legendre(8, gx, gw)
    var hx = Vec()
    var hw = Vec()
    gauss_legendre(4, hx, hw)
    var s = W * W
    var mT_max = sqrt(pion_p_max(s, MASS_PI) ** 2 + MASS_PI * MASS_PI)
    var last = Int(-2.0 * c_log(MASS_PI / W) / dl + shift) + 3
    var D = zeros(last)
    # The invariant cross section falls by e^-20 over the panels of mT.
    var edges: List[Float64] = [0.0, 0.1, 0.3, 0.7, 1.5, 3.0]
    for p in range(len(edges) - 1):
        var a = MASS_PI + edges[p]
        var b = min(MASS_PI + edges[p + 1], mT_max)
        if b <= a:
            break
        for g in range(8):
            var mT = 0.5 * (a + b) + 0.5 * (b - a) * gx[g]
            var p_max = pion_p_max(s, mT)
            var fit = PionFit(mT)
            var top = c_log((p_max + sqrt(p_max * p_max + mT * mT)) / mT)
            # d^2 pT = 2 pi mT dmT
            var w = 0.5 * (b - a) * gw[g] * 2.0 * PI * mT
            for sign in [1.0, -1.0]:
                var at0 = -c_log(mT / W) / dl + shift
                var y0 = 0.0
                while y0 < top:
                    var at = at0 - sign * y0 / dl
                    var edge = floor(at + 1.0e-9) + 1.0
                    if sign > 0.0:
                        edge = -floor(-at + 1.0e-9) - 1.0
                    var y1 = min(sign * (at0 - edge) * dl, top)
                    var k = Int(min(edge, edge + sign))
                    var z1 = c_exp(-(Float64(k) - shift) * dl)
                    var z0 = c_exp(-(Float64(k + 1) - shift) * dl)
                    for h in range(4):
                        var y = 0.5 * (y0 + y1) + 0.5 * (y1 - y0) * hx[h]
                        var ey = c_exp(y)
                        var x = 0.5 * mT * (ey - 1.0 / ey) / p_max
                        var v = w * 0.5 * (y1 - y0) * hw[h] * fit(x)
                        var z = mT / W * (ey if sign > 0.0 else 1.0 / ey)
                        var share = (z - z0) / (z1 - z0)
                        D[k] += v * share
                        D[k + 1] += v * (1.0 - share)
                    y0 = y1
    var energy = 0.0
    for k in range(last):
        energy += D[k] * c_exp(-(Float64(k) - shift) * dl)
    for k in range(last):
        D[k] /= 3.0 * energy
    return D^


struct RunningSums(Movable):
    var top: Int
    var rows: Int
    var sums: Vec

    def __init__(out self, x: FPtr, x0: Int, x1: Int, lowest: Int, dl: Float64):
        """The photons x are zero outside the bins from x0 to x1 - 1."""
        self.top = x1 - 1
        self.rows = max(self.top - lowest + 1, 0)
        self.sums = Vec(unsafe_uninit_length=N_FAR * self.rows)
        count_ops(OPS_BLOCK, N_FAR * self.rows)
        var n = x1 - x0
        var r = c_exp(-PDG_ETA1 * dl)
        var r2 = c_exp(-2.0 * dl)
        var s = Array[Float64, N_FAR](fill=0.0)
        var to = pd(self.sums)
        for k in range(self.rows):
            var v = x[unsafe_offset=self.top - k] if k < n else 0.0
            s[2] += s[1]
            s[1] += s[0]
            s[0] += v
            s[3] = fma(s[3], r, v)
            s[4] = fma(s[4], r2, v)
            comptime for f in range(N_FAR):
                to[unsafe_offset=f * self.rows + k] = s[f]


struct PairRates(Copyable, Movable):
    var start: Int
    var band: Band
    var c: Array[Float64, N_FAR]

    def __init__(out self, t: Vec, start: Int):
        self.start = start
        self.band = Band(t, nonzero_range(pd(t), len(t))[0], start)
        self.c = Array[Float64, N_FAR](fill=0.0)

    def fit(mut self, t: Vec, dl: Float64):
        var n = len(t) - self.start
        var A = zeros((N_FAR + 1) * n)
        for u in range(n):
            var x = Float64(u)
            var f: Array[Float64, N_FAR] = [
                1.0,
                x,
                0.5 * x * (x - 1.0),
                c_exp(-PDG_ETA1 * x * dl),
                c_exp(-2.0 * x * dl),
            ]
            for k in range(N_FAR):
                A[k * n + u] = f[k] / t[self.start + u]
            A[N_FAR * n + u] = 1.0
        var c = least_squares(A, n, N_FAR)
        for k in range(N_FAR):
            self.c[k] = c[k]

    def apply(
        self,
        z: BandInput,
        far: RunningSums,
        first: Int,
        n: Int,
        alpha: Float64,
        res: FPtr,
    ):
        z.product(self.band, first, n, alpha, res)
        # The row i takes the sums from J = start - first - i on.
        var k0 = far.top - self.start + first
        var i0 = max(0, -k0)
        if i0 >= n:
            return
        for f in range(N_FAR):
            if self.c[f] != 0.0:
                count_ops(OPS_PAIR, n - i0)
                add_scaled(
                    res.unsafe_offset(i0),
                    pd(far.sums).unsafe_offset(f * far.rows + k0 + i0),
                    n - i0,
                    alpha * self.c[f],
                )


struct GGHadrons(Movable):
    var built: Bool
    var dl: Float64
    var total: PairRates
    var loss: List[PairRates]
    var longest: Int
    var first: Int
    var energy: Vec
    var per_energy: Vec
    var lost: SplitInputs
    var pions: SplitBand
    var plain: Vec
    var n_plain: Int
    var largest: Float64
    var rates: List[Vec]
    var alpha: Vec
    # The source of the pi+ is also the source of the pi- and of the pi0.
    var q: Vec

    def __init__(out self):
        self.built = False
        self.dl = 0.0
        self.total = PairRates(Vec(), 0)
        self.loss = List[PairRates]()
        self.longest = 0
        self.first = 0
        self.energy = Vec()
        self.per_energy = Vec()
        self.lost = SplitInputs(0, 0)
        self.pions = SplitBand(List[Vec](), List[Int](), 0)
        self.plain = Vec()
        self.n_plain = 0
        self.largest = 0.0
        self.rates = List[Vec]()
        self.alpha = Vec()
        self.q = Vec()

    def clear_products(mut self, dat: AM3Arrays):
        resize_zero(self.alpha, dat.nbins_pho)
        resize_zero(self.q, dat.nbins_had)

    def build_kernels(mut self, dat: AM3Arrays):
        self.dl = dat.dlnE
        self._build_loss(dat)
        self._build_pions(dat)
        self.rates = List[Vec](
            length=GGH_NODES, fill=zeros(max(dat.nbins_pho - self.first, 0))
        )
        self.built = True

    def _build_loss(mut self, dat: AM3Arrays):
        comptime T = GGH_NODES
        var n = dat.nbins_pho
        var gx = Vec()
        var gw = Vec()
        gauss_legendre(8, gx, gw)
        var u0 = 2.0 * c_log(GGH_W0)
        var du = 2.0 * c_log(GGH_STEP)
        var sums = zeros(T)
        var t = List[Vec](length=T, fill=zeros(2 * n - 1))
        var all = zeros(2 * n - 1)
        var above = 0
        var last = VecI(length=T, fill=0)
        for m in range(2 * n - 1):
            # The photons of the row m have e1 e2 = e^x m_e^2, so s <= 4 e^x
            # m_e^2.
            var x = Float64(m - 2 * dat.ind_min_energy_pho) * self.dl
            var hi = 2.0 * c_log(2.0 * MASS_E) + x
            var lo = max(hi - self.dl, u0)
            if hi < u0 + Float64(T - 1) * du:
                above = m + 1
            # The weights of the nodes have kinks at the nodes.
            while lo < hi:
                var a = min(Int(floor((lo - u0) / du + 1.0e-9)), T - 1)
                var b = min(hi, u0 + Float64(a + 1) * du) if a < T - 1 else hi
                for g in range(8):
                    var u = 0.5 * (lo + b) + 0.5 * (b - lo) * gx[g]
                    var s = c_exp(u)
                    var v = 0.5 * (b - lo) * gw[g] * s * s * hadron_sigma(s)
                    var up = (u - u0) / du - Float64(a) if a < T - 1 else 0.0
                    sums[a] += v * (1.0 - up)
                    if a < T - 1:
                        sums[a + 1] += v * up
                last[a] = m
                last[min(a + 1, T - 1)] = m
                lo = b
            # Below the threshold, the rates are 0. No sum started there, and
            # the sum of the lowest node starts first. On a grid that starts
            # below 7e-73 eV, f underflows to 0 in these rows.
            if sums[0] == 0.0:
                continue
            var f = 8.0 * c_exp(2.0 * x) * MASS_E**4
            for a in range(T):
                t[a][m] = sums[a] / f
                all[m] += t[a][m]
        self.loss = List[PairRates]()
        for a in range(T - 1):
            var node = PairRates(t[a], last[a])
            node.c[FAR_CLOSED] = t[a][last[a]]
            self.loss.append(node^)
        var node = PairRates(t[T - 1], above)
        node.fit(t[T - 1], self.dl)
        self.loss.append(node^)
        self.total = PairRates(all, self.loss[0].band.lo + NEAR_THRESHOLD)
        self.total.fit(all, self.dl)
        self.longest = self.total.band.length()
        for node in self.loss:
            self.longest = max(self.longest, node.band.length())

    def _build_pions(mut self, dat: AM3Arrays):
        var g = c_log(dat.egrid_had[0] / MASS_E) / self.dl
        self.first = dat.ind_min_energy_pho + Int(floor(g))
        var shift = g - floor(g)
        var W = GGH_W0
        var spectra = List[Vec]()
        var tables = List[Vec]()
        var nodes = List[Int]()
        for a in range(GGH_NODES):
            var D = pion_spectrum(W, shift, self.dl)
            for k in range(len(D)):
                D[k] *= c_exp(-Float64(k) * self.dl)
            while len(D) % SPLIT != 0:
                D.append(0.0)
            tables.append(split_table(D))
            spectra.append(D^)
            nodes.append(a)
            W *= GGH_STEP
        self.n_plain = len(spectra[GGH_NODES - 1])
        self.plain = zeros(GGH_NODES * self.n_plain)
        self.largest = 0.0
        for a in range(GGH_NODES):
            for k in range(len(spectra[a])):
                self.plain[a * self.n_plain + k] = spectra[a][k]
                self.largest = max(self.largest, spectra[a][k])
        var n = max(dat.nbins_pho - self.first, 0)
        self.energy = Vec()
        for i in range(n):
            self.energy.append(c_exp(Float64(i) * self.dl))
        self.per_energy = Vec()
        for i in range(dat.nbins_had):
            self.per_energy.append(c_exp(-Float64(i) * self.dl))
        self.lost = SplitInputs(GGH_NODES, (n + SPLIT - 1) // SPLIT)
        self.pions = SplitBand(tables, nodes, self.lost.stride)

    # --------------------------------------------------------------------------
    # per step
    # --------------------------------------------------------------------------
    def photon_loss(self, photons: FPtr):
        var n = len(self.alpha)
        var z = BandInput(photons, n, True, self.longest)
        if z.x1 <= z.x0:
            return
        var far = RunningSums(
            photons, z.x0, z.x1, self.total.start - (n - 1), self.dl
        )
        self.total.apply(z, far, 0, n, self.dl, pd(self.alpha))
        for a in range(GGH_NODES):
            self.loss[a].apply(
                z, far, self.first, n - self.first, self.dl, pd(self.rates[a])
            )

    def products(self, photons: FPtr):
        var n = len(self.alpha) - self.first
        var x = photons.unsafe_offset(self.first)
        var lo: Int
        var hi: Int
        lo, hi = nonzero_range(x, n)
        ref P = self.pions
        # The second half of the tables gives the row a + shift[1].
        var rows = (min(hi, len(self.q)) + SPLIT - 1) // SPLIT
        var run = P.run(lo, hi, -P.shift[1], rows)
        if hi <= 0 or run.blocks == 0:
            return
        var stride = (n + SPLIT_PAD + SPLIT - 1) // SPLIT * SPLIT
        var lost = zeros(GGH_NODES * stride)
        var e = zeros(n)
        for i in range(n):
            e[i] = x[unsafe_offset=i] * self.energy[i]
        for node in range(GGH_NODES):
            var r = pd(self.rates[node])
            var to = pd(lost).unsafe_offset(node * stride)
            for i in range(n):
                to[unsafe_offset=i] = e[i] * r[unsafe_offset=i]
        var alpha = pd(self.alpha).unsafe_offset(self.first)
        var above = zeros(stride // SPLIT)
        var all = 0.0
        for i in range(n - 1, -1, -1):
            all += e[i] * alpha[unsafe_offset=i]
            if i % SPLIT == 0:
                above[i // SPLIT] = all
        var f = split_factor(all)
        for node in range(GGH_NODES):
            self.lost.split(
                node,
                pd(lost).unsafe_offset(node * stride),
                f,
                0,
                (n + SPLIT - 1) // SPLIT,
            )
        var parts = SplitRows(2 * run.stride())
        for p in range(PAIRS + 1):
            P.sum_part(p, run, self.lost, parts, 0)
        # The rows come in whole registers, so some lie below the grid.
        var y = zeros(
            SPLIT * (ROWS + run.first_row + P.shift[1] + run.stride())
        )
        var first = pd(y).unsafe_offset(SPLIT * ROWS)
        var cancel = zeros(len(y) // SPLIT)
        for u in range(2):
            var a = run.first_row + P.shift[u]
            var skip = max(-a, 0) // ROWS * ROWS
            join_rows(
                parts,
                0,
                run,
                u,
                skip,
                run.stride() - skip,
                1.0 / f,
                first.unsafe_offset(SPLIT * (a + skip)),
                pd(cancel).unsafe_offset(ROWS + a + skip),
            )
        for a in range(rows):
            var z = first.unsafe_offset(SPLIT * a)
            if loses_digits(z, cancel[ROWS + a]):
                self._plain_rows(a, pd(lost), stride, above, z)
        # The split sums can have small errors of either sign where a spectrum
        # ends.
        var q = pd(self.q)
        for i in range(min(hi, len(self.q))):
            q[unsafe_offset=i] = (
                RATE_SSC * self.per_energy[i] * max(first[unsafe_offset=i], 0.0)
            )
        _ = lost^  # The functions read the two through pointers.
        _ = y^

    def _plain_rows(self, a: Int, lost: FPtr, stride: Int, above: Vec, y: FPtr):
        var rows = PlainRows()
        for k in range(min(self.n_plain // SPLIT, len(above) - a - 1)):
            for node in range(GGH_NODES):
                rows.add(
                    pd(self.plain).unsafe_offset(
                        node * self.n_plain + SPLIT * k
                    ),
                    lost.unsafe_offset(node * stride + SPLIT * (a + k)),
                )
            if rows.complete(self.largest * above[a + k + 1]):
                break
        rows.store(y)
