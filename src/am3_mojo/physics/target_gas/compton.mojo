"""Compton scattering of the photons on the electrons of the target gas
(gamma e -> gamma e, with the electron at rest).

The code uses the Klein-Nishina cross section (Klein & Nishina 1929;
Berestetskii, Lifshitz & Pitaevskii 1982, eq. 86.10).
tests/literature_checks/target_gas/README.md gives the derivations.

The two bins around the energy of a scattered photon or of a recoil electron
share it, with the shares that keep its number and its energy. So the photons
lose exactly the energy that the electrons take. This is also true where a
scattering moves a photon of the energy eps (in m_e c^2) by far less than one
bin (eps << 1). There, the shares give the mean loss
d eps / d t = -eps^2 sigma_T n_e c of the Thomson limit. The sink counts only
the photons that leave their bin, because the scattering neither removes nor
adds the photons that stay in it.

Limits:
  * The gas electrons are at rest. The form is correct for photons far above
    the thermal energy of the gas, eps >> k T / (m_e c^2). The code leaves out
    the energy gain of softer photons (thermal Comptonization) and induced
    scattering.
  * The scattering changes only the energy of the photons, which are isotropic.
    It does not delay their escape. This is correct while the Thomson depth of
    the region, n_e sigma_T R, is below 1.
  * The shares of the recoil electrons in lepton bins 0 and 1 stay in the gas,
    because AM3's solver keeps these bins empty. Their energy leaves the
    system. So the run loses an electron below bin 1 (gamma < e^dlnE = 1.105,
    54 keV of kinetic energy) whole, and one below bin 2 (gamma < 1.221,
    113 keV) in part.
  * The code leaves out double Compton scattering, which is of order alpha.
"""

from std.math import ceil, floor
from am3_mojo.model.arrays import AM3Arrays
from am3_mojo.model.lepton_deposit import deposit_lepton_row
from am3_mojo.utils.buffers import FPtr, Vec, pd, zeros
from am3_mojo.utils.constants import C_LIGHT, SIGMA_T, T_SSC
from am3_mojo.utils.libm import c_exp, c_expm1, c_log1p
from am3_mojo.utils.linalg import MatD
from am3_mojo.utils.parallel import parallel_tasks
from am3_mojo.utils.specfun import gauss_legendre


def kn_spectrum(eps: Float64, u: Float64) -> Float64:
    if eps <= 0.0 or u > 0.0 or u < -c_log1p(2.0 * eps):
        return 0.0
    var x = c_exp(u)
    var mu = 1.0 - c_expm1(-u) / eps
    return 0.375 / eps * (x + 1.0 / x - 1.0 + mu * mu) * x


def compton_kernels(
    dat: AM3Arrays,
    mut K: MatD,
    mut Kr: MatD,
    mut sig: Vec,
    mut leave: Vec,
    nthreads: Int = 1,
):
    """The quadrature cells in ln x end where the scattered photon or the
    recoil electron is at a grid energy. The shares of the bins have kinks
    there. A node of the top bin (x > e^-dlnE) leaves the share
    (1 - x) / (1 - e^-dlnE) to the bin below. The code uses expm1 for this
    share, because expm1 gives it to rounding for any eps. Each photon bin is a
    task of its own (_compton_work). The bins of high energy take the most
    cells, so their tasks come first: a slow core then gets a short task last.
    """
    var ng = dat.nbins_pho
    var nl = dat.nbins_lep
    K = MatD(ng, ng)
    Kr = MatD(nl, ng)
    sig = zeros(ng)
    leave = zeros(ng)
    var job = _ComptonJob(
        Pointer(to=dat)
        .unsafe_mut_cast[True]()
        .unsafe_origin_cast[MutUntrackedOrigin](),
        Pointer(to=K).unsafe_origin_cast[MutUntrackedOrigin](),
        Pointer(to=Kr).unsafe_origin_cast[MutUntrackedOrigin](),
        pd(sig),
        pd(leave),
    )
    parallel_tasks[_compton_work](job, ng, nthreads)
    K.analyze()
    Kr.analyze()


struct _ComptonJob(Movable):
    """The task of the photon bin j writes only the column j of K and Kr and
    the entries j of sig and leave. So the tasks share no value that one of
    them writes."""

    var dat: Pointer[AM3Arrays, MutUntrackedOrigin]
    var K: Pointer[MatD, MutUntrackedOrigin]
    var Kr: Pointer[MatD, MutUntrackedOrigin]
    var sig: FPtr
    var leave: FPtr
    var gx: Vec
    var gw: Vec

    def __init__(
        out self,
        dat: Pointer[AM3Arrays, MutUntrackedOrigin],
        K: Pointer[MatD, MutUntrackedOrigin],
        Kr: Pointer[MatD, MutUntrackedOrigin],
        sig: FPtr,
        leave: FPtr,
    ):
        self.dat = dat
        self.K = K
        self.Kr = Kr
        self.sig = sig
        self.leave = leave
        self.gx = Vec()
        self.gw = Vec()
        gauss_legendre(8, self.gx, self.gw)


def _compton_work(job: Pointer[_ComptonJob, MutUntrackedOrigin], t: Int):
    ref J = job[]
    ref dat = J.dat[]
    var ng = dat.nbins_pho
    var j = ng - 1 - t
    # The nodes are locals, so that the stores into K do not make the loop
    # load them again.
    var gx = Array[Float64, 8](fill=0.0)
    var gw = Array[Float64, 8](fill=0.0)
    for q in range(8):
        gx[q] = J.gx[q]
        gw[q] = J.gw[q]
    var row = pd(J.K[].data).unsafe_offset(j * ng)
    var lep = pd(J.Kr[].data).unsafe_offset(j * dat.nbins_lep)
    var nl = dat.nbins_lep
    var dl = dat.dlnE
    var f = SIGMA_T * C_LIGHT * T_SSC
    var top = -c_expm1(-dl)
    var brk = Vec()
    var eps = dat.egrid_pho[j]
    var span = c_log1p(2.0 * eps)
    brk.append(-span)
    brk.append(0.0)
    for m in range(1, Int(floor(span / dl)) + 1):
        if Float64(m) * dl < span:
            brk.append(-Float64(m) * dl)
    var most = 2.0 * eps / (1.0 + 2.0 * eps)
    for i in range(1, nl):
        var v = (dat.egrid_lep[i] - 1.0) / eps
        if v >= most:
            break
        if v > 0.0:
            brk.append(c_log1p(-v))
    sort(brk)
    var s = 0.0
    var out = 0.0
    for b in range(len(brk) - 1):
        var width = brk[b + 1] - brk[b]
        if width <= 0.0:
            continue
        var n = max(1, Int(ceil(width / (0.5 * dl))))
        var h = width / Float64(n)
        for a in range(n):
            var mid = brk[b] + (Float64(a) + 0.5) * h
            for q in range(8):
                var u = min(mid + 0.5 * h * gx[q], 0.0)
                var w = 0.5 * h * gw[q] * kn_spectrum(eps, u)
                s += w
                var m = Int(floor(-u / dl))
                var low = -c_expm1(u + Float64(m) * dl) / top
                var up = j - m
                if m > 0 and up >= 0:
                    row[unsafe_offset=up] += f * w * (1.0 - low)
                if up >= 1:
                    row[unsafe_offset=up - 1] += f * w * low
                out += w * low if m == 0 else w
                deposit_lepton_row(dat, lep, 1.0 - eps * c_expm1(u), f * w)
    J.sig[unsafe_offset=j] = s
    J.leave[unsafe_offset=j] = out
