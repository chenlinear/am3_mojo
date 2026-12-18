"""Bethe-Heitler pair production, p + gamma -> p + e+ e-, as in AM3's
BetheHeitler.cc.

The kernel of the pair emission depends only on the ratio of the pair and proton
energies and on the product of the proton and photon energies. So on the grids,
it is a table of two bin differences, which fits into the cache (BetheHeitler).
AM3 reads the dense kernel (about 120 MB on the default grids) at every step.
Where the photon energy in the frame of the proton reaches omega = 600, the
kernel factorizes (the saturated part). On the default grids, this part holds
four fifths of the non-zero entries of the kernel.

The target gas has the same process with the proton at rest
(physics/target_gas/pair_production.mojo). Its cross section has no angle,
because its pairs need no boost. The page of the target gas
(tests/literature_checks/target_gas/README.md) relates the two."""

from std.builtin.globals import global_constant
from std.math import fma, sqrt
from am3_mojo.model.arrays import AM3Arrays
from am3_mojo.model.particles import P_photons_on_had_grid, P_protons
from am3_mojo.utils.buffers import (
    F32Ptr,
    FPtr,
    Vec,
    VecF,
    VecI,
    WD,
    fill_zero,
    nonzero_range,
    pd,
    pf,
    resize_zero,
    set_scaled,
    zeros,
    zerosf,
)
from am3_mojo.utils.constants import ALPHA, C_LIGHT, MASS_E, MASS_P, PI, SIGMA_T
from am3_mojo.utils.count import OPS_BLOCK, OPS_PAIR, count_ops
from am3_mojo.utils.diagonals import DiagonalKernel
from am3_mojo.utils.float32 import largest, power_of_2
from am3_mojo.utils.libm import c_asinh, c_cosh, c_log, c_sinh
from am3_mojo.utils.linalg import axpy
from am3_mojo.utils.parallel import parallel_tasks
from am3_mojo.utils.specfun import GL16_W, GL16_X, GL8_W, GL8_X


@inline(.always)
def bh_sigma_W(omega: Float64, E_: Float64, ksi: Float64) -> Float64:
    """Half the integral over ksi is bh_pair_spectrum of
    physics/target_gas/pair_production.mojo."""
    if omega < 2.0001 or omega > 600.0:
        return 0.0
    var REG = 1.0e-30
    var k = omega
    var g = E_
    var u = ksi
    var p = sqrt(g * g - 1.0 + REG)
    var g1 = k - g
    var p1 = sqrt(g1 * g1 - 1.0 + REG)
    var D = g - u * p
    var T = sqrt(k * k + p * p - 2.0 * k * p * u)
    var d1T = c_log((T + p1) / (T - p1))
    var y1 = c_log((g1 + p1) / (g1 - p1)) / p1
    var Y = 2.0 * c_log((g * g1 + p * p1 + 1.0) / k) / (p * p)
    var A0 = p * p1 / (k * k * k)
    var A1 = (
        -4.0 * (1.0 - u * u) * (2.0 * g * g + 1.0) / (p * p * D * D * D * D)
    )
    var A2 = (5.0 * g * g - 2.0 * g * g1 + 3.0) / (p * p * D * D)
    var A3 = (p * p - k * k) / (T * T * D * D)
    var A4 = 2.0 * g1 / (p * p * D)
    var A50 = Y / (p * p1)
    var A51 = 2.0 * g * (1.0 - u * u) * (3.0 * k + p * p * g1) / (D * D * D * D)
    var A52 = (
        (
            2.0 * g * g * (g * g + g1 * g1)
            - 7.0 * g * g
            - 3.0 * g * g1
            - g1 * g1
            + 1.0
        )
        / D
        / D
    )
    var A53 = k * (g * g - g * g1 - 1.0) / D
    var A6 = -(d1T / p1 / T) * (
        2.0 / D / D - 3.0 * k / D - k * (p * p - k * k) / T / T / D
    )
    var A7 = -2.0 * y1 / D
    return A0 * (A1 + A2 + A3 + A4 + A50 * (A51 + A52 + A53) + A6 + A7)


@inline(.always)
def bh_inner(gp: Float64, Ee: Float64, omega: Float64, E_: Float64) -> Float64:
    var REG = 1.0e-20
    var p_ = sqrt(E_ * E_ - 1.0 + REG)
    var ksi = (gp * E_ - Ee) / (gp * p_)
    if ksi < -1.0 or ksi > 1.0 or E_ < 1.0 or E_ > omega - 1.0:
        return 0.0
    return omega * bh_sigma_W(omega, E_, ksi) / p_


@inline(.always)
def _electron_side(
    gp: Float64, Ee: Float64, omega: Float64, w: Float64
) -> Float64:
    return w * bh_inner(gp, Ee, omega, 1.0 + w * w)


@inline(.always)
def _positron_side(
    gp: Float64, Ee: Float64, omega: Float64, t: Float64
) -> Float64:
    return t * bh_inner(gp, Ee, omega, omega - 1.0 - t * t)


def bh_outer(gp: Float64, Ee: Float64, omega: Float64) -> Float64:
    var REG = 1.0e-5
    var lower = (gp * gp + Ee * Ee) / (2.0 * gp * Ee) + REG
    var upper = omega - 1.0 - REG
    var diff = (upper - lower) / lower
    var tolerance = 1.0e-4
    # omega is at least (gp + Ee)^2 / (2 gp Ee), the lower limit of the integral
    # over omega. So diff >= -2 REG, and AM3's error for diff < -tolerance
    # cannot occur.
    if -tolerance < diff and diff < tolerance:
        return 0.0
    # The integrand is smooth in the square roots of the kinetic energies:
    # w = sqrt(E_ - 1) of the electron and t = sqrt(omega - E_ - 1) of the
    # positron. Its 1 / p_ near E_ = 1 and the momentum of the positron near
    # E_ = omega - 1 are square roots in E_, but not in w and t. Each variable
    # covers the half of the range in which its particle is the slower one.
    var mid = 0.5 * omega
    var y = 0.0
    if lower < mid:
        var w0 = sqrt(lower - 1.0)
        var hw = 0.5 * (sqrt(mid - 1.0) - w0)
        var sw = 0.0
        for m in range(8):
            var x = hw * global_constant[GL16_X]()[m]
            sw += global_constant[GL16_W]()[m] * (
                _electron_side(gp, Ee, omega, w0 + hw - x)
                + _electron_side(gp, Ee, omega, w0 + hw + x)
            )
        y = 2.0 * hw * sw
    var t0 = sqrt(REG)
    var ht = 0.5 * (sqrt(omega - max(lower, mid) - 1.0) - t0)
    var st = 0.0
    for m in range(8):
        var x = ht * global_constant[GL16_X]()[m]
        st += global_constant[GL16_W]()[m] * (
            _positron_side(gp, Ee, omega, t0 + ht - x)
            + _positron_side(gp, Ee, omega, t0 + ht + x)
        )
    return y + 2.0 * ht * st


@inline(.always)
def _omega_side(
    gp: Float64, Ee: Float64, lower: Float64, s: Float64
) -> Float64:
    var c = c_cosh(s)
    return lower * c_sinh(2.0 * s) * bh_outer(gp, Ee, lower * c * c)


def bh_kernal_elec_gen(Ee: Float64, gp: Float64, Eph: Float64) -> Float64:
    # omega, the photon energy in the frame of the proton, runs from the pair
    # threshold to head-on collisions. But omega does not go beyond 600, where
    # bh_sigma_W ends (AM3's Born limit). AM3 spread its 5 steps over the whole
    # range. Above 2 gp Eph ~ 600, these steps sampled the part below 600 more
    # and more coarsely, and above ~8000 not at all. So the pairs vanished, but
    # the protons still lost the energy.
    var upper = min(2.0 * gp * Eph, 600.0)
    var lower = (gp + Ee) * (gp + Ee) / (2.0 * gp * Ee)
    var diff = (upper - lower) / lower
    var tolerance = 1.0e-8
    if diff < tolerance:
        return 0.0
    # AM3's 5 Simpson steps per level did not converge. From 2 gp Eph ~ 600 on,
    # its pairs were wrong by -7 % to +17 % per e+- bin and by +4 % in energy.
    # In s, with omega = lower cosh(s)^2, the integrand is smooth. The integral
    # over E_ rises as (omega - lower)^(3/2) from the threshold, and varies with
    # ln(omega) far above it. With these rules, the pair spectra are within 4e-7
    # of the converged integral in every e+- bin above 1e-5 of their peak. The
    # rules take 256 values of bh_sigma_W per entry (AM3: 225).
    var h = 0.5 * c_asinh(sqrt(diff))
    var s = 0.0
    for m in range(4):
        var x = h * global_constant[GL8_X]()[m]
        s += global_constant[GL8_W]()[m] * (
            _omega_side(gp, Ee, lower, h - x)
            + _omega_side(gp, Ee, lower, h + x)
        )
    return h * s * Ee / 2.0 / gp / gp / gp / Eph / Eph


def bh_eloss_kernal_semiana_phi(x: Float64) -> Float64:
    var y = 0.0
    if x < 2.0 + 1.0e-6:
        pass
    elif x < 25.0:
        var z = x - 2.0
        y = (
            (PI / 12.0)
            * z
            * z
            * z
            * z
            / (
                1.0
                + 0.8048 * z
                + 0.1459 * z * z
                + 1.137e-3 * z * z * z
                - 3.879e-6 * z * z * z * z
            )
        )
    else:
        var z = c_log(x)
        y = (
            x
            * (-86.07 + 50.96 * z - 14.45 * z * z + 8.0 / 3.0 * z * z * z)
            / (1.0 - 2.910 / x - 78.35 / x / x - 1837.0 / x / x / x)
        )
    return y


def bh_kernal_proton_loss(gp: Float64, Eph: Float64) -> Float64:
    return (
        0.5 * bh_eloss_kernal_semiana_phi(2.0 * gp * Eph) / gp / gp / Eph / Eph
    )


struct BHInitJob(Movable):
    """The saturated diagonals s >= sat_s stay zero, because they are the
    factorized part."""

    var dat: Pointer[AM3Arrays, MutUntrackedOrigin]
    var T: FPtr
    var proton_in_min: Int
    var kmax: Int
    var d0: Int
    var ns: Int
    var sat_s: Int

    def __init__(
        out self,
        dat: Pointer[AM3Arrays, MutUntrackedOrigin],
        T: FPtr,
        proton_in_min: Int,
        kmax: Int,
        d0: Int,
        ns: Int,
        sat_s: Int,
    ):
        self.dat = dat
        self.T = T
        self.proton_in_min = proton_in_min
        self.kmax = kmax
        self.d0 = d0
        self.ns = ns
        self.sat_s = sat_s


def bh_init_work(job: Pointer[BHInitJob, MutUntrackedOrigin], r: Int):
    ref J = job[]
    ref dat = J.dat[]
    var d = J.d0 + r
    var jlo = max(J.proton_in_min, -d)
    var jhi = min(dat.nbins_had, dat.nbins_lep - d)
    if jhi <= jlo:
        return
    for s in range(jlo, min(jhi + J.kmax - 1, J.sat_s)):
        var j = max(jlo, s - J.kmax + 1)
        J.T[unsafe_offset=r * J.ns + s - J.proton_in_min] = bh_kernal_elec_gen(
            dat.egrid_had_leptons[d + j] / MASS_E,
            dat.egrid_had[j] / MASS_P,
            dat.egrid_had_photons[s - j] / MASS_E,
        )


# The emission sums this many proton bins at once for BH_DIAGONALS diagonals of
# the table. The sums of these bins use 16 NEON registers, so that their chains
# of multiply-adds overlap. Each photon value that a sum loads serves all the
# diagonals. The sums are in Float32. Their inputs have the largest values
# 2^_X_TOP (photons) and 2^_TAB_TOP (table), so a target counts down to 1e-60 of
# the densest photon bin.
comptime BH_BINS = 2 * WD
comptime BH_DIAGONALS = 4
comptime _X_TOP = 90
comptime _TAB_TOP = 20
# The pairs that a block puts outside the grid go to a margin on either side.
comptime BH_MARGIN = BH_BINS + BH_DIAGONALS
comptime BH_TASKS = 16


@inline(.always)
def _bh_block(t: F32Ptr, n: Int, x: F32Ptr, prot: FPtr, q: FPtr):
    comptime D = BH_DIAGONALS
    comptime V = SIMD[DType.float32, BH_BINS]
    var a = Array[V, D](fill=0.0)
    for r in range(n):
        var v = x.unsafe_offset(-r).unsafe_load[width=BH_BINS]()
        var row = t.unsafe_offset(D * r).unsafe_load[width=D]()
        comptime for c in range(D):
            a[c] = v.fma(V(row[c]), a[c])
    var p = prot.unsafe_load[width=BH_BINS]()
    comptime for c in range(D):
        var to = q.unsafe_offset(c)
        to.unsafe_store(
            p.fma(a[c].cast[DType.float64](), to.unsafe_load[width=BH_BINS]())
        )


def bh_rad_work(bh: Pointer[BetheHeitler, MutUntrackedOrigin], g: Int):
    """The diagonals of a task add their pairs to an array of the task. So the
    order of the additions does not depend on the threads."""
    ref B = bh[]
    var nt = len(B.task) - 1
    if g == nt:
        B._saturated_sums()
        return
    if g > nt:
        B._sum_tasks()
        return
    var nl = len(B.QBH_LGen)
    var q = pd(B.w_q).unsafe_offset(g * (nl + 2 * BH_MARGIN))
    for i in range(nl + 2 * BH_MARGIN):
        q[unsafe_offset=i] = 0.0
    for p in range(B.task[g], B.task[g + 1]):
        var d = B.tab_d + BH_DIAGONALS * p
        var n = B.tab_n[p]
        var t = pf(B.tab).unsafe_offset(B.tab_off[p])
        # The bins of e+- outside the grid are in the margins of q.
        var j = max(B.plo, 1 - BH_DIAGONALS - d)
        var jend = min(B.phi, nl - d)
        while j < jend:
            count_ops(OPS_BLOCK, BH_DIAGONALS * n * BH_BINS // 2)
            count_ops(OPS_PAIR, BH_DIAGONALS * BH_BINS)
            _bh_block(
                t,
                n,
                pf(B.w_x).unsafe_offset(B.sat_s - 1 - B.tab_s[p] + j),
                pd(B.w_prot).unsafe_offset(j),
                q.unsafe_offset(BH_MARGIN + j + d),
            )
            j += BH_BINS


struct BetheHeitler(Copyable, Movable):
    var verbose: Bool
    var QBH_LGen: Vec
    var ABHHadP: Vec
    var KER_BH_LOSS: DiagonalKernel[4]
    var tab: VecF
    var tab_f: Float64
    var tab_d: Int
    var tab_s: VecI
    var tab_n: VecI
    var tab_off: VecI
    var task: VecI
    var dat: Pointer[AM3Arrays, MutUntrackedOrigin]
    var w_x: VecF
    var w_prot: Vec
    var w_q: Vec
    var plo: Int
    var phi: Int
    var nthreads: Int
    var pmin: Int
    var sat_B: DiagonalKernel[1]
    var sat_s: Int
    var sat_kmax: Int
    var inv_gp2: Vec
    var inv_eph2: Vec
    var u_sat: Vec
    var w_sat: Vec
    var q_sat: Vec

    def __init__(out self, dat: AM3Arrays, verbose: Bool):
        self.verbose = verbose
        self.QBH_LGen = Vec()
        self.ABHHadP = Vec()
        self.KER_BH_LOSS = DiagonalKernel[4]()
        self.tab = VecF()
        self.tab_f = 1.0
        self.tab_d = 0
        self.tab_s = VecI()
        self.tab_n = VecI()
        self.tab_off = VecI()
        self.task = VecI()
        self.dat = (
            Pointer(to=dat)
            .unsafe_mut_cast[True]()
            .unsafe_origin_cast[MutUntrackedOrigin]()
        )
        self.w_x = VecF()
        self.w_prot = Vec()
        self.w_q = Vec()
        self.plo = 0
        self.phi = 0
        self.nthreads = 1
        self.pmin = 0
        self.sat_B = DiagonalKernel[1]()
        self.sat_s = 0
        self.sat_kmax = 0
        self.inv_gp2 = Vec()
        self.inv_eph2 = Vec()
        self.u_sat = Vec()
        self.w_sat = Vec()
        self.q_sat = Vec()
        self.clear_internal_arrays(dat)

    def clear_internal_arrays(mut self, dat: AM3Arrays):
        resize_zero(self.QBH_LGen, dat.nbins_lep)
        resize_zero(self.ABHHadP, dat.nbins_had)
        resize_zero(self.w_sat, dat.nbins_had)
        resize_zero(self.q_sat, dat.nbins_lep)

    def reinitialize_empty_kernels(mut self):
        # If the process is off at init_kernels, the emission and the cooling
        # that the user switches on later make no pairs and no loss. AM3's zero
        # kernels do the same, but they take 120 MB on the default grids.
        self._clear_table()
        self.KER_BH_LOSS = DiagonalKernel[4]()

    def _clear_table(mut self):
        self.tab = VecF()
        self.tab_s = VecI()
        self.tab_n = VecI()
        self.tab_off = VecI()
        self.task = VecI()
        self.sat_B = DiagonalKernel[1]()
        self.sat_kmax = 0
        # start_rad writes only the photon bins of the table into w_x. The
        # other bins must be 0, not the photons of an earlier table.
        self.w_x = VecF()

    def initialize_kernels(
        mut self,
        dat: AM3Arrays,
        proton_in_min: Int,
        photon_in_max: Int,
    ):
        """The function builds both kernels, whatever the emission and cooling
        switches, so that a switch turned on after init_kernels finds its
        kernel. AM3 built each kernel only with its switch on, so cooling
        switched on later made pairs with no proton loss.

        The pair kernel has an entry for e+- bin i, proton bin j and photon bin
        k. The entry depends on the energies only through Ee / gp and gp Eph.
        The three grids share dlnE, so the entry is a function of i - j and
        j + k. The code computes its values once per pair (i - j, j + k). Where
        they saturate (below), it computes them once per i - j. AM3 computes the
        23 million entries of the default grids one by one. The threads take the
        rows of this table in turn, because their cost varies.

        Where 2 gp Eph >= 600, the upper limit of the integral over omega is 600
        itself. So the entry is B(i - j) / (gp Eph)^2, with B = y Ee / (2 gp) of
        the integral y."""
        self.pmin = max(proton_in_min, 0)
        self._clear_table()
        var pmin = self.pmin
        var kmax = min(photon_in_max, dat.nbins_pho_hadgrid)
        if pmin < dat.nbins_had and kmax > 0:
            var d0 = 1 - dat.nbins_had
            var nd = dat.nbins_lep - pmin - d0
            var ns = dat.nbins_had - pmin + kmax - 1
            var sat_s = self._saturated_diagonal(dat, pmin, kmax, ns)
            var T = zeros(nd * ns)
            var job = BHInitJob(
                Pointer(to=dat)
                .unsafe_mut_cast[True]()
                .unsafe_origin_cast[MutUntrackedOrigin](),
                pd(T),
                pmin,
                kmax,
                d0,
                ns,
                sat_s,
            )
            parallel_tasks[bh_init_work](job, nd, self.nthreads)
            self._store_table(T, d0, nd, ns)
            self._saturated_part(dat, pmin, kmax, d0, nd, sat_s)
        # gp Eph = e^((i + j - ind) dlnE) / (m_p m_e) depends on i + j alone.
        var nh = dat.nbins_had
        var t = zeros(nh + dat.nbins_pho - 1)
        for m in range(len(t)):
            var j = max(0, m - (nh - 1))
            t[m] = bh_kernal_proton_loss(
                dat.egrid_had[m - j] / MASS_P, dat.egrid_had_photons[j] / MASS_E
            )
        self.KER_BH_LOSS = DiagonalKernel[4](nh, dat.nbins_pho, t^, dat.dlnE)

    def _store_table(mut self, T: Vec, d0: Int, nd: Int, ns: Int):
        """The emission reads only the rows from the pair threshold up. Near
        the threshold, the rows of neighboring diagonals start at most a few
        photon bins apart."""
        comptime D = BH_DIAGONALS
        var first = VecI(length=nd + D, fill=ns)
        var last = VecI(length=nd + D, fill=0)
        var lo = nd
        var hi = 0
        for r in range(nd):
            for c in range(ns):
                if T[r * ns + c] != 0.0:
                    first[r] = min(first[r], c)
                    last[r] = c + 1
            if last[r] > 0:
                lo = min(lo, r)
                hi = r + 1
        self.tab_d = d0 + lo
        self.tab_f = power_of_2(largest(pd(T), len(T)), _TAB_TOP)
        var work = 0
        for r in range(lo, hi, D):
            var s0 = ns
            var s1 = 0
            for c in range(r, r + D):
                s0 = min(s0, first[c])
                s1 = max(s1, last[c])
            var n = max(s1 - s0, 0)
            self.tab_s.append(self.pmin + s0)
            self.tab_n.append(n)
            self.tab_off.append(len(self.tab))
            for s in range(s0, s0 + n):
                for c in range(r, r + D):
                    self.tab.append(
                        Float32(self.tab_f * T[c * ns + s]) if c < nd else 0.0
                    )
            work += n
        self.task = VecI(length=BH_TASKS + 1, fill=len(self.tab_n))
        self.task[0] = 0
        var done = 0
        var g = 1
        for p in range(len(self.tab_n)):
            done += self.tab_n[p]
            while g < BH_TASKS and done * BH_TASKS >= g * work:
                self.task[g] = p + 1
                g += 1

    def _saturated_diagonal(
        self, dat: AM3Arrays, pmin: Int, kmax: Int, ns: Int
    ) -> Int:
        """gp Eph grows along j + k."""
        for s in range(pmin, pmin + ns):
            var saturated = True
            for j in range(max(pmin, s - kmax + 1), min(dat.nbins_had, s + 1)):
                var gp = dat.egrid_had[j] / MASS_P
                if 2.0 * gp * (dat.egrid_had_photons[s - j] / MASS_E) < 600.0:
                    saturated = False
                    break
            if saturated:
                return s
        return pmin + ns

    def _saturated_part(
        mut self,
        dat: AM3Arrays,
        pmin: Int,
        kmax: Int,
        d0: Int,
        nd: Int,
        sat_s: Int,
    ):
        """Every 2 gp Eph >= 600 gives the same integral over omega."""
        var nh = dat.nbins_had
        var nl = dat.nbins_lep
        var t = zeros(nl + nh - 1)
        for r in range(nd):
            var d = d0 + r
            var jlo = max(pmin, -d)
            if jlo >= min(nh, nl - d):
                continue
            var gp = dat.egrid_had[jlo] / MASS_P
            var gpe = 600.0
            var Ee = dat.egrid_had_leptons[d + jlo] / MASS_E
            t[r] = bh_kernal_elec_gen(Ee, gp, gpe / gp) * gpe * gpe
        self.sat_B = DiagonalKernel[1](nl, nh, t^, dat.dlnE, of_sum=False)
        self.sat_s = sat_s
        self.sat_kmax = kmax
        resize_zero(self.inv_gp2, nh)
        for j in range(nh):
            var g = MASS_P / dat.egrid_had[j]
            self.inv_gp2[j] = g * g
        resize_zero(self.inv_eph2, kmax)
        for k in range(kmax):
            var e = MASS_E / dat.egrid_had_photons[k]
            self.inv_eph2[k] = e * e
        resize_zero(self.u_sat, kmax + 1)

    def _saturated_sums(mut self):
        ref dat = self.dat[]
        var nh = dat.nbins_had
        ref pho = dat.n[P_photons_on_had_grid]
        fill_zero(self.w_sat)
        var kk = self.sat_kmax
        var x = pd(pho)
        var e2 = pd(self.inv_eph2)
        var u = pd(self.u_sat)
        var sum = 0.0
        u[unsafe_offset=kk] = sum
        for k in range(kk - 1, -1, -1):
            sum = fma(x[unsafe_offset=k], e2[unsafe_offset=k], sum)
            u[unsafe_offset=k] = sum
        var n = pd(dat.n[P_protons])
        var g2 = pd(self.inv_gp2)
        var w = pd(self.w_sat)
        for j in range(max(self.pmin, self.sat_s - kk + 1), nh):
            w[unsafe_offset=j] = (
                n[unsafe_offset=j]
                * g2[unsafe_offset=j]
                * u[unsafe_offset=max(self.sat_s - j, 0)]
            )
        self.sat_B.apply(pd(self.w_sat), 1.0, pd(self.q_sat))

    def _sum_tasks(mut self):
        var nl = len(self.QBH_LGen)
        var lq = nl + 2 * BH_MARGIN
        var dlnE = self.dat[].dlnE
        var k_inj_rate = C_LIGHT * 3.0 / (16.0 * PI) * SIGMA_T * ALPHA
        var f = dlnE * dlnE * k_inj_rate
        var sum_ = pd(self.q_sat)
        for g in range(len(self.task) - 1):
            axpy(nl, 1.0, pd(self.w_q).unsafe_offset(g * lq + BH_MARGIN), sum_)
        set_scaled(pd(self.QBH_LGen), sum_, nl, f)

    def start_rad(mut self, dat: AM3Arrays) -> List[Int]:
        """The emission covers only the protons and the target photons within
        the optimization limits of the last initialize_kernels."""
        if self.verbose:
            print(" computing BH radiation term")
        if self.sat_kmax == 0:
            fill_zero(self.QBH_LGen)
            return List[Int]()
        self.dat = (
            Pointer(to=dat)
            .unsafe_mut_cast[True]()
            .unsafe_origin_cast[MutUntrackedOrigin]()
        )
        var nh = dat.nbins_had
        var nl = dat.nbins_lep
        ref pho = dat.n[P_photons_on_had_grid]
        ref prot = dat.n[P_protons]
        # Proton bins with exactly zero density only add exact zeros, so the
        # sums skip them.
        self.plo, self.phi = nonzero_range(pd(prot), nh, self.pmin)
        var k0 = max(self.sat_s - self.sat_kmax, 0)
        # The entry m holds the photon bin sat_s - 1 - m, so that a row of the
        # table and BH_BINS proton bins read a run of it. The table ends at
        # j + k = sat_s - 1.
        var rows = 0
        for p in range(len(self.tab_n)):
            rows = max(rows, self.sat_s - self.tab_s[p])
        var nx = nh + BH_BINS + rows
        if len(self.w_x) != nx:
            self.w_x = zerosf(nx)
        var x = pd(pho)
        var y = pf(self.w_x)
        var k1 = min(self.sat_s, nx)
        var f = power_of_2(
            largest(x.unsafe_offset(self.sat_s - k1), max(k1 - k0, 0)), _X_TOP
        )
        for m in range(k0, k1):
            y[unsafe_offset=m] = Float32(
                f * x[unsafe_offset=self.sat_s - 1 - m]
            )
        resize_zero(self.w_prot, nh + BH_BINS)
        set_scaled(
            pd(self.w_prot).unsafe_offset(self.plo),
            pd(prot).unsafe_offset(self.plo),
            max(self.phi - self.plo, 0),
            1.0 / (f * self.tab_f),
        )
        var lq = nl + 2 * BH_MARGIN
        if len(self.w_q) != BH_TASKS * lq:
            self.w_q = zeros(BH_TASKS * lq)
        return [len(self.task), len(self.task) + 1]

    def Calc_BH_Cool(mut self, dat: AM3Arrays):
        if self.verbose:
            print("computing BH proton cooling term")
        fill_zero(self.ABHHadP)
        if self.KER_BH_LOSS.rows == 0:
            return
        var k_rate_semiana = (
            (3.0 / 8.0 / PI) * ALPHA * SIGMA_T * C_LIGHT * (MASS_E / MASS_P)
        )
        # AM3 skips the photons with Eph < 1/gp. Their entries are zero.
        self.KER_BH_LOSS.apply(
            pd(dat.n[P_photons_on_had_grid]),
            -k_rate_semiana * dat.dlnE,
            pd(self.ABHHadP),
        )
