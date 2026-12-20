"""This file holds the decays of the bottom hadrons B+-, B0, B0_s and Lambda_b0
(tests/literature_checks/bottom/README.md, "Decays"). The bottom hadrons decay
at once, at the place of their production. So set_process_bottom switches their
production and their decays together.

The modes (bottom_decay_modes) are an inclusive model, not a list of exclusive
modes. The model takes its rates from the inclusive rates of PDG 2026 (B+-/B0
admixture).

Limits:
  * The model leaves out measured exclusive modes and matrix elements. Every
    mode is phase space, so the energy distributions of the leptons are
    approximate.
  * The model leaves out the polarization of the tau+.
  * The model leaves out the differences between the species. The B0_s and the
    anti-Lambda_b0 take the rates of the B+-/B0 admixture.
  * The code leaves out the B_c+, and the b baryons other than the Lambda_b0:
    it takes every b baryon as a Lambda_b0.
  * The bottom hadrons do not cool before they decay
    (tests/literature_checks/bottom/README.md, "Decay at once").
"""

from std.math import floor
from am3_mojo.model.arrays import AM3Arrays
from am3_mojo.model.decay_particles import (
    CP_GAM,
    N_BPROD,
    N_CPROD,
    X_A1P,
    X_CHARM,
    X_EP,
    X_K0,
    X_KP,
    X_LAM,
    X_MUP,
    X_N,
    X_NUE,
    X_NUM,
    X_NUT,
    X_OMEGA,
    X_P,
    X_PHI,
    X_PI0,
    X_PIM,
    X_PIP,
    X_RHO0,
    X_RHOM,
    X_RHOP,
    X_TAU0,
    charm_product_conjugate,
    charm_product_grid,
)
from am3_mojo.model.particles import (
    BB0,
    BBP,
    BBS,
    BLB,
    CD0B,
    CDM,
    CDSM,
    CDSP,
    CLCB,
    N_BOTTOM,
    N_CHARM,
    bottom_fraction,
    bottom_mass,
)
from am3_mojo.physics.decay.common import _fraction_grid
from am3_mojo.physics.decay.network import XMode, XRules, _resolve, x_ps
from am3_mojo.physics.decay.products import DecayProducts
from am3_mojo.physics.decay.short_lived import (
    _short_lived_order,
    short_lived_tables,
    tau_decay_modes,
)
from am3_mojo.utils.buffers import Vec, pd, resize_zero, zeros
from am3_mojo.utils.constants import MASS_TAU
from am3_mojo.utils.libm import c_log
from am3_mojo.utils.parallel import parallel_tasks

# ------------------------------------------------------------------------------
# inclusive rates (PDG 2026, Bottom Mesons Summary Table, B+-/B0 ADMIXTURE,
# B DECAY MODES)
# ------------------------------------------------------------------------------
# p. 51: l+ nu_l anything (10.82 +- 0.15) %, for l = e and for l = mu
comptime B_BR_LNU = 0.1082
# p. 51: D tau+ nu_tau (8.4 +- 0.7) x 10^-3 and
# D* tau+ nu_tau (1.43 +- 0.07) %
comptime B_BR_TAUNU = 0.0084 + 0.0143
# p. 51: D+- anything (23.3 +- 1.2) %
comptime B_N_DPM = 0.233
# p. 52: D0 / anti-D0 anything (64.6 +- 2.0) %
comptime B_N_D0 = 0.646
# p. 52: Ds+- anything (10.6 +- 0.6) %
comptime B_N_DS = 0.106
# p. 53: Lambda_c+ / anti-Lambda_c- anything (3.53 +- 0.34) %
comptime B_N_LC = 0.0353
# p. 53: anti-Lambda_c- p anything (2.01 +- 0.31) %
comptime B_N_LC_P = 0.0201
comptime B_BR_NO_CHARM = 1.0 - B_N_DPM - B_N_D0 - B_N_LC
# The B+ makes only anti-D0, and the B+ and B0 together make the inclusive
# rates above. These two facts give the share of the anti-D0 among the D mesons
# of the B0 decays.
comptime B0_SHARE_D0 = 2.0 * B_N_D0 / (B_N_DPM + B_N_D0) - 1.0

# This mixture of one to six pions for the hadrons of the virtual W
# (W+ -> u anti-d) is a model. With it, the B+ and B0 together make 3.6 pi+- and
# 2.2 pi0 per decay, with their charm decays and K0_S included (PDG 2026,
# p. 53: pi+- anything (358 +- 7) %, pi0 anything (235 +- 11) %).
comptime B_W_PI = 0.03
comptime B_W_RHO = 0.10
comptime B_W_A1 = 0.15
comptime B_W_RHO_2PI0 = 0.20
comptime B_W_RHO_OMEGA = 0.27
comptime B_W_3RHO = 0.25


def _joined(a: List[Int], b: List[Int]) -> List[Int]:
    var r = a.copy()
    for x in b:
        r.append(x)
    return r^


def _b_mode(
    mut t: List[XMode],
    br: Float64,
    a: List[Int],
    b: List[Int],
    lepton: Bool = False,
):
    """With `lepton`, the l+ has the helicity of V-A (P0 = 1, as in the
    non-resonant semileptonic charm modes)."""
    if br <= 0.0:
        return
    var m = x_ps(br, _joined(a, b))
    if lepton:
        m.P0 = 1.0
    t.append(m^)


def bottom_decay_modes(h: Int) -> List[XMode]:
    """All four hadrons take the rates of the B+-/B0 admixture
    (tests/literature_checks/bottom/README.md, "Decays")."""
    var cc = X_CHARM + CD0B
    var spec = List[List[Int]]()
    var share = List[Float64]()
    if h == BBP:
        spec.append([cc])
        share.append(1.0)
    elif h == BB0:
        spec.append([X_CHARM + CDM])
        share.append(1.0 - B0_SHARE_D0)
        spec.append([cc, X_PIM])
        share.append(B0_SHARE_D0)
    elif h == BBS:
        spec.append([X_CHARM + CDSM])
        share.append(1.0)
    else:
        spec.append([X_CHARM + CLCB])
        share.append(1.0)
    var lc = X_CHARM + CLCB
    var baryon = B_N_LC if h != BLB else 0.0
    var pions = (
        1.0 - 2.0 * B_BR_LNU - B_BR_TAUNU - B_N_DS - baryon - B_BR_NO_CHARM
    )
    var t = List[XMode]()
    for k in range(len(spec)):
        var w = share[k]
        _b_mode(t, w * B_BR_LNU, spec[k], [X_EP, X_NUE], lepton=True)
        _b_mode(t, w * B_BR_LNU, spec[k], [X_MUP, X_NUM], lepton=True)
        _b_mode(t, w * B_BR_TAUNU, spec[k], [X_TAU0, X_NUT])
        _b_mode(t, w * B_N_DS, spec[k], [X_CHARM + CDSP])
        _b_mode(t, w * pions * B_W_PI, spec[k], [X_PIP])
        _b_mode(t, w * pions * B_W_RHO, spec[k], [X_RHOP])
        _b_mode(t, w * pions * B_W_A1, spec[k], [X_A1P])
        _b_mode(t, w * pions * B_W_RHO_2PI0, spec[k], [X_RHOP, X_PI0, X_PI0])
        _b_mode(t, w * pions * B_W_RHO_OMEGA, spec[k], [X_RHOP, X_OMEGA])
        _b_mode(t, w * pions * B_W_3RHO, spec[k], [X_RHOP, X_RHOP, X_RHOM])
    # X_P and X_N stand for the antinucleons too, as CP_P and CP_N do.
    var fp = B_N_LC_P / B_N_LC
    if h == BBP:
        _b_mode(t, baryon * fp, [lc, X_P], [X_PIP, X_PI0])
        _b_mode(t, baryon * (1.0 - fp), [lc, X_N], [X_PIP, X_PIP])
        _b_mode(t, B_BR_NO_CHARM, [X_KP], [X_RHO0, X_RHO0])
    elif h == BB0:
        _b_mode(t, baryon * fp, [lc, X_P], [X_PIP, X_PIM])
        _b_mode(t, baryon * (1.0 - fp), [lc, X_N], [X_PIP, X_PI0])
        _b_mode(t, B_BR_NO_CHARM, [X_K0], [X_RHO0, X_RHO0])
    elif h == BBS:
        _b_mode(t, baryon, [lc, X_LAM], [X_PIP, X_PI0])
        _b_mode(t, B_BR_NO_CHARM, [X_PHI], [X_RHO0, X_RHO0])
    else:
        _b_mode(t, B_BR_NO_CHARM, [X_N, X_K0], [X_RHO0, X_RHO0])
    return t^


struct BDecInitJob(Movable):
    """The job owns the inputs of the tasks, so that they live until the tasks
    end."""

    var tau: List[XMode]
    var F: List[List[Vec]]
    var xc: Vec
    var gl: XRules
    var dlnE: Float64
    var K: Int
    var T: List[List[Vec]]

    def __init__(
        out self,
        var tau: List[XMode],
        var F: List[List[Vec]],
        var xc: Vec,
        var gl: XRules,
        dlnE: Float64,
        K: Int,
    ):
        self.tau = tau^
        self.F = F^
        self.xc = xc^
        self.gl = gl^
        self.dlnE = dlnE
        self.K = K
        self.T = List[List[Vec]](length=N_BOTTOM, fill=List[Vec]())


def bdec_init_work(job: Pointer[BDecInitJob, MutUntrackedOrigin], h: Int):
    """Task h resolves the species h alone, so the tables are bitwise the same
    on any thread count."""
    ref J = job[]
    J.T[h] = _resolve(
        bottom_mass(h),
        bottom_decay_modes(h),
        J.tau,
        J.F,
        J.xc,
        J.dlnE,
        J.K,
        J.gl,
        charm=True,
    )


def bottom_species_tables(
    dlnE: Float64, K: Int, nthreads: Int = 1
) -> List[List[Vec]]:
    var F = short_lived_tables(dlnE, K, _short_lived_order())
    var gl = XRules()
    var xc = _fraction_grid(dlnE, K)
    var tau = tau_decay_modes()
    var t = _resolve(MASS_TAU, tau, tau, F, xc, dlnE, K, gl)
    F[X_TAU0] = t^
    var job = BDecInitJob(tau^, F^, xc^, gl^, dlnE, K)
    parallel_tasks[bdec_init_work](job, N_BOTTOM, nthreads)
    var T = List[List[Vec]]()
    for h in range(N_BOTTOM):
        T.append(job.T[h].copy())
    return T^


def bottom_product_conjugate(p: Int) -> Int:
    if p < N_CPROD:
        return charm_product_conjugate(p)
    return N_CPROD + ((p - N_CPROD) ^ 1)


def bottom_decay_tables(dlnE: Float64, K: Int, nthreads: Int = 1) -> List[Vec]:
    var T = bottom_species_tables(dlnE, K, nthreads)
    var tabs = List[Vec]()
    for _ in range(N_BPROD):
        tabs.append(zeros(K + 1))
    for h in range(N_BOTTOM):
        var f = bottom_fraction(h)
        for p in range(N_BPROD):
            var q = bottom_product_conjugate(p)
            # The sum is the same to the bit for p and q.
            for k in range(K + 1):
                tabs[p][k] += f * (T[h][p][k] + T[h][q][k])
    return tabs^


struct BottomDecay(Copyable, Movable):
    var sums: DecayProducts
    # A task of the step fills the products, before their final arrays are free.
    var out: List[Vec]
    var nthreads: Int
    var built_nh: Int

    def __init__(out self, dat: AM3Arrays):
        comptime assert N_BPROD == N_CPROD + N_CHARM
        self.sums = DecayProducts(N_BPROD, [0], 1)
        self.out = List[Vec](length=N_BPROD, fill=Vec())
        self.nthreads = 1
        self.built_nh = -1
        self.clear_internal_arrays(dat)

    @staticmethod
    def _energy(dat: AM3Arrays, p: Int, i: Int) -> Float64:
        if p >= N_CPROD:
            return dat.egrid_had[i]
        var g = charm_product_grid(p)
        if g == 0:
            return dat.egrid_had[i]
        if g == 1:
            return dat.egrid_had_leptons[i]
        return dat.egrid_nu[i] if g == 2 else dat.egrid_had_photons[i]

    @staticmethod
    def _rows(dat: AM3Arrays, p: Int) -> Int:
        if p >= N_CPROD:
            return dat.nbins_had
        var g = charm_product_grid(p)
        if g == 0:
            return dat.nbins_had
        if g == 1:
            return dat.nbins_lep_hadgrid
        return dat.nbins_nu if g == 2 else dat.nbins_pho_hadgrid

    def Calc_BtoX(mut self, dat: AM3Arrays, q: Vec):
        """`q` must be the source of the bottom hadrons of the anti-b quarks
        only. The b quarks make as many, and the tables hold the products of
        both hadrons of a b anti-b pair (bottom_decay_tables)."""
        self.clear_internal_arrays(dat)
        if not self.ready(dat) or len(q) != dat.nbins_had:
            return
        self.sums.set_parents(0, [pd(q)])
        self.sums.calculate([pd(x) for x in self.out])

    def clear_internal_arrays(mut self, dat: AM3Arrays):
        for p in range(N_BPROD):
            resize_zero(self.out[p], BottomDecay._rows(dat, p))

    def free_kernels(mut self):
        self.sums.free()
        self.built_nh = -1

    def initialize_kernels(mut self, dat: AM3Arrays):
        var nh = dat.nbins_had
        # K is the k of the lowest energy fraction on the hadron, lepton and
        # neutrino grids, as for the charm decays.
        var K = 0
        for p in range(CP_GAM):
            var x = BottomDecay._energy(dat, p, 0) / dat.egrid_had[nh - 1]
            K = max(K, Int(floor(-c_log(x) / dat.dlnE + 0.5)))
        self.sums.build[
            BottomDecay._rows, BottomDecay._energy, bottom_product_conjugate
        ](
            dat,
            bottom_decay_tables(dat.dlnE, K, self.nthreads),
            [Vec(length=nh, fill=1.0)],
        )
        self.built_nh = nh

    def ready(self, dat: AM3Arrays) -> Bool:
        return self.built_nh == dat.nbins_had
