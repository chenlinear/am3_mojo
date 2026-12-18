"""The annihilation of positrons with the electrons at rest: those of the target
gas and the cold e+- below the lepton grid.

The derivations are in tests/literature_checks/gas_annihilation/README.md.
  * In flight, a positron of Lorentz factor gamma annihilates with an electron
    at rest at the rate sigma beta c of Dirac's cross section. This is
    Svensson's (1982) eq. 13 at gamma_r = gamma, which ann_rate gives. The two
    photons have Svensson's spectrum for one particle at rest (eq. 41), which
    equals that of Aharonian & Atoyan (2000, eqs. 19-20). An electron of the
    grid meets a cold positron in the same way.
  * At rest, the e+- have the temperature T of the gas. A cold positron forms
    positronium by radiative recombination at the rate alpha_Ps(T) n_e, with
    alpha_Ps(T) = 4 alpha_H(2T) and the case A fit of Hui & Gnedin (1997) for
    alpha_H. It annihilates directly at the rate pi r_e^2 c J(a) n_e, where
    J(a) is the Sommerfeld factor of the Coulomb attraction, averaged over a
    Maxwellian. Of the positronium, 1/4 is para-positronium, which decays
    into two photons of 511 keV. The other 3/4 is ortho-positronium, which
    decays into three photons with the spectrum of Ore & Powell (1949).

Limits:
  * The gas is fully ionized hydrogen, as in TargetGas. So a positron does not
    form positronium in flight by charge exchange with atoms, and it does not
    annihilate with bound electrons.
  * The rates at rest hold for kT << m_e c^2. The fit of alpha_H holds from
    3 K to 1e9 K, which is 1.5 K to 5e8 K for positronium.
  * The code neglects that collisions turn ortho- into para-positronium or
    break it up. This matters above n_e of about 1e14 cm^-3 or near
    T = 1e5 K, where kT nears the binding energy of 6.8 eV.
  * The line has no width: the grid bins are 10 % wide, and the thermal width
    at 1e4 K is about 1 keV.
  * The photons in flight on the gas come from the positrons at the start of
    the step, as AM3's other sources do. The solver removes the positrons that
    annihilate over the whole step. Take a bin whose positrons only annihilate,
    at the rate Gamma. In a step dt, the solver removes the share
    1 - e^(-Gamma dt) of them, and the source counts Gamma dt of them. So the
    step makes Gamma dt / (1 - e^(-Gamma dt)) times the photons of the
    positrons that it removes. The annihilation time 1 / Gamma is at least
    1 / (pi r_e^2 c n_e), which is 1.3e14 s divided by n_e in cm^-3. Steps well
    below this time avoid the excess.
  * The step of the cold e+- has limits of its own (model/cold_pairs.mojo).
"""

from std.math import floor, sqrt
from std.utils.numerics import isfinite
from am3_mojo.model.arrays import AM3Arrays
from am3_mojo.model.cold_pairs import (
    PartnerTerms,
    partner_count,
    partner_keep,
)
from am3_mojo.physics.electron_positron.annihilation import (
    ann_at_rest_segment,
    ann_k_limits,
    ann_rate,
)
from am3_mojo.utils.buffers import (
    Vec,
    VecI,
    WD,
    add_scaled,
    fill_zero,
    pd,
    resize_zero,
    zeros,
    zerosi,
)
from am3_mojo.utils.constants import (
    ALPHA,
    C_LIGHT,
    DEFAULT_GAS_TEMPERATURE,
    K_BOLTZMANN_EV,
    MEC2_EV,
    PI,
    PI_RE2,
    SIGMA_T,
    T_HI,
)
from am3_mojo.utils.libm import c_exp, c_expm1, c_log, c_log1p
from am3_mojo.utils.parallel import parallel_tasks
from am3_mojo.utils.specfun import gauss_legendre, grid_share

# Below this x, the Ore-Powell bracket loses digits to cancellation, so the
# code takes its Taylor series. The series is good to 1e-16 there.
comptime ORE_SERIES_X: Float64 = 0.05


def sommerfeld_mean(a: Float64) -> Float64:
    """J(a) = (4 a / sqrt(pi)) int_0^inf x exp(-x^2) / (1 - exp(-a / x)) dx.
    J tends to 1 for a -> 0 and to 2 a / sqrt(pi) for a -> inf."""
    var x = Vec()
    var w = Vec()
    gauss_legendre(16, x, w)
    # The integrand falls as exp(-x^2), so [0, 8] holds it to 1e-27. The
    # panels resolve the bend of 1 - exp(-a / x) near x = a.
    var edges: List[Float64] = [0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 8.0]
    var total = 0.0
    for p in range(len(edges) - 1):
        var h = 0.5 * (edges[p + 1] - edges[p])
        var m = 0.5 * (edges[p + 1] + edges[p])
        for q in range(16):
            var t = m + h * x[q]
            total += h * w[q] * t * c_exp(-t * t) / (-c_expm1(-a / t))
    return 4.0 * a / sqrt(PI) * total


def sommerfeld_parameter(T: Float64) -> Float64:
    """a = 2 pi alpha c / v_th, with v_th = sqrt(4 k T / m_e) the most probable
    relative speed of an e+ and an e- at the temperature T [K]."""
    return 2.0 * PI * ALPHA / sqrt(4.0 * K_BOLTZMANN_EV * T / MEC2_EV)


def direct_rate(T: Float64) -> Float64:
    return PI_RE2 * sommerfeld_mean(sommerfeld_parameter(T))


def positronium_rate(T: Float64) -> Float64:
    """alpha_Ps(T) = 4 alpha_H(2 T) [sigma_T c], with the case A fit of Hui &
    Gnedin (1997): alpha_H = 1.269e-13 lam^1.503 / [1 + (lam / 0.522)^0.470]^
    1.923 cm^3/s and lam = 2 T_HI / T_H. At T_H = 2 T, lam = T_HI / T."""
    var lam = T_HI / T
    var a_h = (
        1.269e-13
        * c_exp(1.503 * c_log(lam))
        / c_exp(1.923 * c_log(1.0 + c_exp(0.470 * c_log(lam / 0.522))))
    )
    return 4.0 * a_h / (SIGMA_T * C_LIGHT)


def ore_powell(x: Float64) -> Float64:
    """The spectrum integrates to 3 photons with the energy 2 m_e c^2."""
    var pref = 6.0 / (PI * PI - 9.0)
    if x < ORE_SERIES_X:
        var c: List[Float64] = [
            5.0 / 6.0,
            1.0 / 6.0,
            -1.0 / 15.0,
            -1.0 / 10.0,
            -29.0 / 420.0,
            -13.0 / 420.0,
            -1.0 / 315.0,
            4.0 / 315.0,
            137.0 / 6930.0,
            149.0 / 6930.0,
            922.0 / 45045.0,
        ]
        var s = 0.0
        for k in range(len(c) - 1, -1, -1):
            s = s * x + c[k]
        return pref * s * x
    var y = 1.0 - x
    var t = 2.0 - x
    var ln_y = c_log1p(-x) if x < 1.0 else 0.0
    return pref * (
        t / x
        + y * x / (t * t)
        - 2.0 * y * y * ln_y / (t * t * t)
        + 2.0 * y * ln_y / (x * x)
    )


comptime ROW_VECS = 2
comptime ROW_BLOCK = ROW_VECS * WD


struct GasAnnihilation(Movable):
    """A row of `spec` holds the two photons of one annihilation in flight of a
    particle of bin i with a partner at rest. A step scales the rows with the
    annihilations of the bin, so it sums each row once for all partners."""

    var nl: Int
    var ng: Int
    var x_pho: Int
    var built: Bool
    var rate: Vec
    var lo: VecI
    var hi: VecI
    var off: VecI
    var spec: Vec
    var first: VecI
    var end: VecI
    var ortho: Vec
    var k_rest: Float64
    var f_ps: Float64
    var Gamma_pos: Vec
    var Gamma_ele: Vec
    var guess_ele: Float64
    var guess_pos: Float64
    var q_flight: Vec
    var q_gamma: Vec

    def __init__(out self, dat: AM3Arrays):
        self.nl = 0
        self.ng = 0
        self.x_pho = 0
        self.built = False
        self.rate = Vec()
        self.lo = VecI()
        self.hi = VecI()
        self.off = VecI()
        self.spec = Vec()
        self.first = VecI()
        self.end = VecI()
        self.ortho = Vec()
        self.k_rest = 0.0
        self.f_ps = 0.0
        self.Gamma_pos = Vec()
        self.Gamma_ele = Vec()
        self.guess_ele = 0.0
        self.guess_pos = 0.0
        self.q_flight = Vec()
        self.q_gamma = Vec()
        self.set_temperature(DEFAULT_GAS_TEMPERATURE)
        self.clear_internal_arrays(dat)

    def set_temperature(mut self, T: Float64):
        var a_ps = positronium_rate(T)
        var a_da = direct_rate(T)
        self.k_rest = a_ps + a_da
        self.f_ps = a_ps / (a_ps + a_da)

    def clear_internal_arrays(mut self, dat: AM3Arrays):
        resize_zero(self.Gamma_pos, dat.nbins_lep)
        resize_zero(self.Gamma_ele, dat.nbins_lep)
        self.guess_ele = 0.0
        self.guess_pos = 0.0
        resize_zero(self.q_flight, dat.nbins_pho)
        resize_zero(self.q_gamma, dat.nbins_pho)

    def free_kernels(mut self):
        self.rate = Vec()
        self.lo = VecI()
        self.hi = VecI()
        self.off = VecI()
        self.spec = Vec()
        self.first = VecI()
        self.end = VecI()
        self.ortho = Vec()
        self.built = False

    @staticmethod
    def line_lost(dat: AM3Arrays) -> Bool:
        """The 511 keV line is at the photon bin ind_min_energy_pho. The solver
        keeps the bins 0 and 1 empty, so on a grid that starts above 418 keV
        (511 keV e^-0.2) the line is lost."""
        return dat.ind_min_energy_pho < 2

    def ready(self, dat: AM3Arrays) -> Bool:
        return (
            self.built
            and self.nl == dat.nbins_lep
            and self.ng == dat.nbins_pho
            and self.x_pho == dat.ind_min_energy_pho
        )

    # --------------------------------------------------------------------------
    # kernels
    # --------------------------------------------------------------------------
    @staticmethod
    def _deposit(
        dat: AM3Arrays, mut buf: Vec, l0: Int, n_ph: Float64, e_ph: Float64
    ) -> Float64:
        """The photons go to the two grid points around their mean energy, with
        the shares that keep their number and energy."""
        if n_ph <= 0.0:
            return 0.0
        var l: Int
        var w: Float64
        l, w = grid_share(
            e_ph / n_ph,
            pd(dat.egrid_pho),
            -Float64(dat.ind_min_energy_pho) * dat.dlnE,
            dat.dlnE,
            dat.nbins_pho,
        )
        if l < 0:
            return n_ph
        var m = l - l0
        if m >= 0 and m < len(buf):
            buf[m] += (1.0 - w) * n_ph
        if m + 1 >= 0 and m + 1 < len(buf):
            buf[m + 1] += w * n_ph
        return 0.0

    @staticmethod
    def _edge(dat: AM3Arrays, m: Int) -> Float64:
        return c_exp((Float64(m - dat.ind_min_energy_pho) + 0.5) * dat.dlnE)

    @staticmethod
    def _bin(dat: AM3Arrays, k: Float64) -> Int:
        return Int(
            floor(c_log(k) / dat.dlnE + Float64(dat.ind_min_energy_pho) + 0.5)
        )

    def _flight_row(self, dat: AM3Arrays, g: Float64, mut buf: Vec, l0: Int):
        """Eq. 41 gives the photons in closed form between the bin edges. The
        row then holds two photons, which the quadrature of ann_rate keeps.
        The photons that fall off the grid count in the two, so that a row
        never holds more energy than its annihilation. On a photon grid that
        starts above the softest photons, they leave, as in AM3's
        annihilation of the pairs."""
        if g == 1.0:
            # Both are at rest, so the photons are the 511 keV line.
            _ = GasAnnihilation._deposit(dat, buf, l0, 2.0, 2.0)
            return
        var kL: Float64
        var kU: Float64
        kL, _, _, kU = ann_k_limits(1.0, g)
        var k_lo = kL
        var d_lo = 1.0 + g - kL
        var lost = 0.0
        var m = GasAnnihilation._bin(dat, kL)
        while GasAnnihilation._edge(dat, m) <= k_lo:
            m += 1
        while k_lo < kU:
            var e_hi = GasAnnihilation._edge(dat, m)
            var top = e_hi >= kU
            var k_hi = kU if top else e_hi
            var d_hi = kL if top else 1.0 + g - k_hi
            var n_bin: Float64
            var e_bin: Float64
            n_bin, e_bin = ann_at_rest_segment(k_lo, k_hi, g, d_lo, d_hi)
            lost += GasAnnihilation._deposit(dat, buf, l0, n_bin, e_bin)
            k_lo = k_hi
            d_lo = d_hi
            m += 1
        var total = lost
        for k in range(len(buf)):
            total += buf[k]
        for k in range(len(buf)):
            buf[k] *= 2.0 / total

    def _build_ortho(mut self, dat: AM3Arrays):
        """Near x = 1, the spectrum has a kink like (1 - x) ln(1 - x). So the
        quadrature there cuts the top bin at 1 - 10^-k, for k from 2 to 12."""
        var gx = Vec()
        var gw = Vec()
        gauss_legendre(8, gx, gw)
        self.ortho = zeros(self.ng)
        var top = GasAnnihilation._bin(dat, 1.0)
        var m = top
        while m >= 0:
            var a = GasAnnihilation._edge(dat, m - 1)
            var b = min(GasAnnihilation._edge(dat, m), 1.0)
            var cuts = List[Float64]()
            cuts.append(a)
            if m == top:
                var k = 2
                while k <= 12:
                    var c = 1.0 - c_exp(-Float64(k) * c_log(10.0))
                    if c > a:
                        cuts.append(c)
                    k += 1
            cuts.append(b)
            var n_bin = 0.0
            var e_bin = 0.0
            for p in range(len(cuts) - 1):
                var h = 0.5 * (cuts[p + 1] - cuts[p])
                var c0 = 0.5 * (cuts[p + 1] + cuts[p])
                for q in range(8):
                    var x = c0 + h * gx[q]
                    var f = h * gw[q] * ore_powell(x)
                    n_bin += f
                    e_bin += f * x
            _ = GasAnnihilation._deposit(dat, self.ortho, 0, n_bin, e_bin)
            # Below 1e-12, a bin holds less than 1e-24 of the photons.
            if b < 1e-12:
                break
            m -= 1

    def initialize_kernels(mut self, dat: AM3Arrays):
        var nl = dat.nbins_lep
        var dlnE = dat.dlnE
        self.nl = nl
        self.ng = dat.nbins_pho
        self.x_pho = dat.ind_min_energy_pho
        var gl_mu = Vec()
        var gl_w = Vec()
        gauss_legendre(8, gl_mu, gl_w)
        self.rate = zeros(nl)
        self.lo = zerosi(nl)
        self.hi = zerosi(nl)
        self.off = zerosi(nl + 1)
        var rows = List[Vec](capacity=nl)
        for i in range(nl):
            var g = c_exp(Float64(i) * dlnE)
            self.rate[i] = ann_rate(g, 1.0, gl_mu, gl_w)
            var kL: Float64
            var kU: Float64
            kL, _, _, kU = ann_k_limits(1.0, g)
            var l0 = max(GasAnnihilation._bin(dat, kL) - 1, 0)
            var l1 = min(GasAnnihilation._bin(dat, kU) + 1, self.ng - 1)
            var buf = zeros(l1 - l0 + 1)
            self._flight_row(dat, g, buf, l0)
            self.lo[i] = l0
            self.hi[i] = l0 + len(buf)
            var b0 = l0 // ROW_BLOCK
            var b1 = (self.hi[i] + ROW_BLOCK - 1) // ROW_BLOCK
            self.off[i + 1] = self.off[i] + max(b1 - b0, 0) * ROW_BLOCK
            rows.append(buf^)
        self.spec = zeros(self.off[nl])
        for i in range(nl):
            var at = self.off[i] + self.lo[i] % ROW_BLOCK
            for k in range(len(rows[i])):
                self.spec[at + k] = rows[i][k]
        var blocks = (self.ng + ROW_BLOCK - 1) // ROW_BLOCK
        self.first = zerosi(blocks)
        self.end = zerosi(blocks)
        for k in range(blocks):
            self.first[k] = nl
            for i in range(nl):
                if (
                    self.lo[i] < ROW_BLOCK * (k + 1)
                    and self.hi[i] > ROW_BLOCK * k
                ):
                    self.first[k] = min(self.first[k], i)
                    self.end[k] = i + 1
        self._build_ortho(dat)
        self.built = True

    # --------------------------------------------------------------------------
    # a step
    # --------------------------------------------------------------------------
    def flight(
        mut self,
        dat: AM3Arrays,
        pos: Vec,
        n_gas: Float64,
        cold_ele: Float64,
        cold_pos: Float64,
    ):
        """The solver takes the sinks (SimulationManager.Pass_Coeff_Lep adds
        them), so the photons on the gas follow the e+ of the step start. A
        step much longer than the annihilation time makes too many of them (the
        help of set_process_gas_annihilation). The sinks take the cold
        densities cold_ele and cold_pos of the start of the step as the guesses
        of their densities over the step. The exchange after the solver
        corrects the annihilations with them for the cold densities at the end
        of the step, and gives their photons (exchange)."""
        var dlnE = dat.dlnE
        fill_zero(self.q_flight)
        if not self.ready(dat):
            fill_zero(self.Gamma_pos)
            fill_zero(self.Gamma_ele)
            self.guess_ele = 0.0
            self.guess_pos = 0.0
            return
        self.guess_ele = cold_ele
        self.guess_pos = cold_pos
        var w = zeros(self.nl)
        for i in range(self.nl):
            var r = self.rate[i]
            self.Gamma_pos[i] = (n_gas + cold_ele) * r
            self.Gamma_ele[i] = cold_pos * r
            w[i] = n_gas * pos[i] * dlnE * r
        self._add_rows(w)
        for l in range(self.ng):
            self.q_flight[l] /= dlnE

    def exchange(
        mut self,
        dat: AM3Arrays,
        T_ele: PartnerTerms,
        T_pos: PartnerTerms,
        cold_ele: Float64,
        cold_pos: Float64,
        dt: Float64,
        mut keep_ele: Vec,
        mut keep_pos: Vec,
        nthreads: Int = 1,
    ):
        """The method takes the annihilations in flight of the e- and e+ of the
        grid with the cold e+ and e- of the end of the step.
        cold_pairs.cold_pair_step takes the same numbers from the store. The
        solver took these annihilations at the guesses of flight. So bin i
        keeps the shares keep_ele[i] and keep_pos[i] of its e- and e+
        (partner_keep). These shares are 1 where the cold densities are the
        guesses, as in a steady state. The photons of all the annihilations of
        the step, those of the solver and the correction, join q_flight."""
        var nl = dat.nbins_lep
        resize_zero(keep_ele, nl)
        resize_zero(keep_pos, nl)
        for i in range(nl):
            keep_ele[i] = 1.0
            keep_pos[i] = 1.0
        if not (self.ready(dat) and dt > 0.0):
            return
        var w = zeros(self.nl)
        for i in range(self.nl):
            keep_ele[i] = partner_keep(T_ele, i, cold_pos)
            keep_pos[i] = partner_keep(T_pos, i, cold_ele)
            var wi = (
                partner_count(T_ele, i, cold_pos)
                + partner_count(T_pos, i, cold_ele)
            ) / dt
            if wi > 0.0:
                w[i] = wi
        if nthreads > 1:
            var blocks = _Blocks(
                Pointer(to=self).unsafe_origin_cast[MutUntrackedOrigin](),
                Pointer(to=w).unsafe_origin_cast[MutUntrackedOrigin](),
            )
            parallel_tasks[_block_work](blocks, len(self.first), nthreads)
            # The tasks hold an untracked pointer to w. So it lives to here.
            _ = w^
        else:
            self._add_rows(w)

    def _add_rows(mut self, w: Vec):
        for k in range(len(self.first)):
            self._add_block(w, k)

    def _add_block(mut self, w: Vec, k: Int):
        """Each bin takes one fused multiply-add per row, in the order of the
        rows, as one axpy per row gives it. The block stays in registers while
        the rows that reach it add to it, so that a step loads and stores
        q_flight once. A row adds its zeros to the bins of the block outside its
        own. This changes nothing: fma(0, w, s) is s, as s is not -0 (a sum
        from +0 is -0 only if all its terms are) and w is finite. A row with
        any other w adds to its own bins only."""
        comptime V = SIMD[DType.float64, WD]
        var q = pd(self.q_flight)
        var spec = pd(self.spec)
        var b0 = ROW_BLOCK * k
        var whole = b0 + ROW_BLOCK <= self.ng
        var at = q.unsafe_offset(b0)
        var tail = Vec()
        if not whole:
            tail = zeros(ROW_BLOCK)
            for l in range(self.ng - b0):
                tail[l] = at[unsafe_offset=l]
            at = pd(tail)
        var acc = Array[V, ROW_VECS](fill=V(0.0))
        comptime for v in range(ROW_VECS):
            acc[v] = at.unsafe_offset(v * WD).unsafe_load[width=WD]()
        for i in range(self.first[k], self.end[k]):
            var wi = w[i]
            if wi == 0.0:
                continue
            var lo = self.lo[i]
            var row = spec.unsafe_offset(
                self.off[i] + b0 - (lo // ROW_BLOCK) * ROW_BLOCK
            )
            var wv = V(wi)
            if isfinite(wi):
                comptime for v in range(ROW_VECS):
                    acc[v] = (
                        row.unsafe_offset(v * WD)
                        .unsafe_load[width=WD]()
                        .fma(wv, acc[v])
                    )
            else:
                var lane = SIMD[DType.int64, WD](0)
                comptime for l in range(WD):
                    lane[l] = Int64(l)
                comptime for v in range(ROW_VECS):
                    var l = lane + Int64(b0 + v * WD)
                    var inside = l.ge(Int64(lo)) & l.lt(Int64(self.hi[i]))
                    acc[v] = inside.select(
                        row.unsafe_offset(v * WD)
                        .unsafe_load[width=WD]()
                        .fma(wv, acc[v]),
                        acc[v],
                    )
        comptime for v in range(ROW_VECS):
            at.unsafe_offset(v * WD).unsafe_store(acc[v])
        if not whole:
            for l in range(self.ng - b0):
                q[unsafe_offset=b0 + l] = tail[l]

    def rest(mut self, dat: AM3Arrays, n_ann: Float64):
        var dlnE = dat.dlnE
        for l in range(self.ng):
            self.q_gamma[l] = self.q_flight[l]
        if n_ann <= 0.0 or not self.ready(dat):
            return
        # A grid that starts above 511 keV has no bin for the line
        # (line_lost).
        if self.x_pho >= 0 and self.x_pho < self.ng:
            self.q_gamma[self.x_pho] += n_ann * (2.0 - 1.5 * self.f_ps) / dlnE
        add_scaled(
            pd(self.q_gamma),
            pd(self.ortho),
            self.ng,
            n_ann * 0.75 * self.f_ps / dlnE,
        )


struct _Blocks(Movable):
    """Each task of GasAnnihilation.exchange writes only the photon bins of its
    block."""

    var ga: Pointer[GasAnnihilation, MutUntrackedOrigin]
    var w: Pointer[Vec, MutUntrackedOrigin]

    def __init__(
        out self,
        ga: Pointer[GasAnnihilation, MutUntrackedOrigin],
        w: Pointer[Vec, MutUntrackedOrigin],
    ):
        self.ga = ga
        self.w = w


def _block_work(p: Pointer[_Blocks, MutUntrackedOrigin], k: Int):
    p[].ga[]._add_block(p[].w[], k)
