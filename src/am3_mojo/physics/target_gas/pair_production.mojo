"""Pair production of the photons on the protons and the electrons of the
target gas (gamma p -> p e+ e- and gamma e -> e e+ e-).

The gas is fully ionized, so no atomic electrons screen the charges. The code
thus uses the Bethe-Heitler cross section of an unscreened point charge
(Berestetskii, Lifshitz & Pitaevskii 1982, eq. 94.2).
tests/literature_checks/target_gas/README.md gives the derivations.

AM3's Bethe-Heitler process (physics/proton_gamma/electrons.mojo) is the same
process in the frame of a fast proton. The two stay apart, because neither
replaces the other. AM3's cross section, bh_sigma_W, also needs the angle of
the electron for the boost of its pairs, which the spectrum here does not
have. The integral of bh_sigma_W over the angle takes a quadrature at each
energy. Also, bh_sigma_W ends at k = 600, far below the photons of the gas.

On the grid, each positron and electron goes to the two bins around its
energy, with the shares that keep its number and energy. So the pairs get
exactly the energy of the absorbed photons, up to the shares in lepton bins
0 and 1.

Limits:
  * The Born approximation has no Coulomb corrections (of order (alpha Z)^2:
    below 0.1 % for hydrogen) and no radiative corrections (of order alpha).
  * On the gas electrons, the pair takes the whole photon energy, because the
    recoil electron stays in the gas. In fact, the recoil takes 1/6 of the
    energy at the threshold k = 4, and a fraction of order 1/k far above.
  * The code leaves out the shares of the e+- in lepton bins 0 and 1, because
    AM3's solver keeps these bins empty. So the run loses an e+- below bin 1
    (gamma < e^dlnE = 1.105) whole, and one below bin 2 (gamma < 1.221) in
    part.
  * The gas is hydrogen, so helium and heavier nuclei make no pairs.
"""

from std.math import ceil, sqrt
from am3_mojo.model.arrays import AM3Arrays
from am3_mojo.model.lepton_deposit import deposit_lepton_row
from am3_mojo.utils.buffers import FPtr, Vec, pd, zeros
from am3_mojo.utils.constants import ALPHA_RE2, C_LIGHT, SIGMA_T, T_SSC
from am3_mojo.utils.libm import c_exp, c_log
from am3_mojo.utils.linalg import MatD
from am3_mojo.utils.parallel import parallel_tasks
from am3_mojo.utils.specfun import gauss_legendre

# Below this floor of E+ - 1, the spectrum holds less than 1e-5 of the cross
# section.
comptime BH_Y_FLOOR = 1e-4
comptime BH_Y_STEP = 0.2


def bh_pair_spectrum(k: Float64, ep: Float64) -> Float64:
    """In Float64, this form is correct to 2e-9 for
    E+ - 1 >= BH_Y_FLOOR min(1, k/2 - 1), up to k = 2.4e74, above the top of
    the largest grid (k < 1.9e74)."""
    var em = k - ep
    if ep <= 1.0 or em <= 1.0:
        return 0.0
    var pp = sqrt(ep * ep - 1.0)
    var pm = sqrt(em * em - 1.0)
    var lp = 2.0 * c_log(ep + pp)
    var lm = 2.0 * c_log(em + pm)
    var L = 2.0 * c_log((ep * em + pp * pm + 1.0) / k)
    var p3 = pp * pp * pp
    var m3 = pm * pm * pm
    # p3 m3 = (pp pm)^3 overflows from pp pm = 5.6e102 on, which the pairs of
    # photons from 2.4e57 eV on reach. With the cube, the first term of L is
    # then 0, and the cross section turns negative. So above pp pm = 1e100,
    # the code takes the factor k^2 / (p3 m3) of this term without the cube.
    # Below, the factor keeps its form, so the photons below 1.6e56 eV keep
    # their rates to the bit. If the code leaves out the cube at every k, the
    # rates of every grid change (by up to 1.4e-10 on the grid to 1e21 eV).
    var c = k * k / (p3 * m3)
    if pp * pm > 1.0e100:
        var q = k / (pp * pm)
        c = q * q / (pp * pm)
    var t = (
        -4.0 / 3.0
        - 2.0 * ep * em * (pp * pp + pm * pm) / (pp * pp * pm * pm)
        + lp * em / p3
        + lm * ep / m3
        - lp * lm / (pp * pm)
        + L
        * (
            c * (ep * ep * em * em + pp * pp * pm * pm)
            - 8.0 / 3.0 * ep * em / (pp * pm)
            - k
            / (2.0 * pp * pm)
            * (
                (ep * em - pp * pp) / p3 * lp
                + (ep * em - pm * pm) / m3 * lm
                + 2.0 * k * ep * em / (pp * pp * pm * pm)
            )
        )
    )
    return pp * pm / (k * k * k) * t


def pair_kernel(dat: AM3Arrays, mut K: MatD, mut sig: Vec, nthreads: Int = 1):
    """The electrons use the kernel of the positrons, because the cross
    section is symmetric in E+ and E-. The quadrature cells end where the
    positron or the electron is at a grid energy, because the shares of the
    bins have kinks there. Each photon bin is a task of its own (_pair_work).
    The bins of high energy take the most cells, so their tasks come first: a
    slow core then gets a short task last."""
    var ng = dat.nbins_pho
    var nl = dat.nbins_lep
    K = MatD(nl, ng)
    sig = zeros(ng)
    var job = _PairJob(
        Pointer(to=dat)
        .unsafe_mut_cast[True]()
        .unsafe_origin_cast[MutUntrackedOrigin](),
        Pointer(to=K).unsafe_origin_cast[MutUntrackedOrigin](),
        pd(sig),
    )
    parallel_tasks[_pair_work](job, ng, nthreads)
    K.analyze()


struct _PairJob(Movable):
    """The task of the photon bin j writes only the column j of K and the
    entry j of sig."""

    var dat: Pointer[AM3Arrays, MutUntrackedOrigin]
    var K: Pointer[MatD, MutUntrackedOrigin]
    var sig: FPtr
    var gx: Vec
    var gw: Vec

    def __init__(
        out self,
        dat: Pointer[AM3Arrays, MutUntrackedOrigin],
        K: Pointer[MatD, MutUntrackedOrigin],
        sig: FPtr,
    ):
        self.dat = dat
        self.K = K
        self.sig = sig
        self.gx = Vec()
        self.gw = Vec()
        gauss_legendre(8, self.gx, self.gw)


def _pair_work(job: Pointer[_PairJob, MutUntrackedOrigin], t: Int):
    ref J = job[]
    ref dat = J.dat[]
    var j = dat.nbins_pho - 1 - t
    var row = pd(J.K[].data).unsafe_offset(j * dat.nbins_lep)
    # The nodes are locals, so that the stores into K do not make the loop
    # load them again.
    var gx = Array[Float64, 8](fill=0.0)
    var gw = Array[Float64, 8](fill=0.0)
    for q in range(8):
        gx[q] = J.gx[q]
        gw[q] = J.gw[q]
    var nl = dat.nbins_lep
    var f = ALPHA_RE2 * SIGMA_T * C_LIGHT * T_SSC
    var k = dat.egrid_pho[j]
    if k <= 2.0:
        return
    var half = 0.5 * k - 1.0
    var hi = c_log(half)
    var lo = c_log(BH_Y_FLOOR * min(1.0, half))
    var brk = Vec()
    brk.append(lo)
    brk.append(hi)
    for i in range(1, nl):
        var g = dat.egrid_lep[i]
        for c in range(2):
            var e = g - 1.0 if c == 0 else k - g - 1.0
            if e > 0.0:
                var y = c_log(e)
                if y > lo and y < hi:
                    brk.append(y)
        if g > k:
            break
    sort(brk)
    var s = 0.0
    for b in range(len(brk) - 1):
        var width = brk[b + 1] - brk[b]
        if width <= 0.0:
            continue
        var n = max(1, Int(ceil(width / BH_Y_STEP)))
        var h = width / Float64(n)
        for a in range(n):
            var mid = brk[b] + (Float64(a) + 0.5) * h
            for q in range(8):
                var e = c_exp(mid + 0.5 * h * gx[q])
                var ep = 1.0 + e
                # By the symmetry, the node also stands for the positron
                # at k - E+.
                var w = 0.5 * h * gw[q] * bh_pair_spectrum(k, ep) * e
                s += 2.0 * w
                deposit_lepton_row(dat, row, ep, f * w)
                deposit_lepton_row(dat, row, k - ep, f * w)
    J.sig[unsafe_offset=j] = s
