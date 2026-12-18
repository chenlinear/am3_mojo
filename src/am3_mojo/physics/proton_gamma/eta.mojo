"""The eta of gamma N -> eta N come in steps of the photon energy in the nucleon
rest frame. Above them, the multi-pion types of Hümmer et al. (2010) make eta
(pg_eta_steps)."""

from am3_mojo.model.arrays import AM3Arrays
from am3_mojo.model.at_once_decay import AtOnceDecay
from am3_mojo.model.decay_particles import X_ETA
from am3_mojo.physics.proton_gamma.common import (
    PGResponses,
    PGSources,
    PGSum,
    PG_ETA,
    StepResponse,
    _step_response,
)
from am3_mojo.physics.proton_gamma.pion_tables import (
    IT3Em,
    IT3Ex,
    IT3MnPi0,
    IT3MpPi0,
    IT3kai,
    IT3sig,
)
from am3_mojo.physics.proton_gamma.pions import _charge_cuts, _type_pion_energy
from am3_mojo.utils.buffers import Vec, pd, resize_zero, zeros

# In pp collisions at 400 GeV/c, the eta are these shares of the pi0, in number
# and in energy (NA27, Aguilar-Benitez et al. 1991). The eta page derives them
# (tests/literature_checks/eta/README.md, "The multi-pion types").
comptime PG_ETA_PER_PI0 = 0.078
comptime PG_ETA_ENERGY_PER_PI0 = 0.16


struct PGEtaStep(Copyable, Movable, StepResponse):
    """A step with mtype >= 0 is a part of the multi-pion type M(mtype + 1) of
    Hümmer et al. (2010, Table 6)."""

    var sigma: Float64
    var emin: Float64
    var emax: Float64
    var mp: Float64
    var mn: Float64
    var chi_p: Float64
    var chi_n: Float64
    var mtype: Int

    def __init__(
        out self,
        sigma: Float64,
        emin: Float64,
        emax: Float64,
        mp: Float64,
        mn: Float64,
        chi_p: Float64,
        chi_n: Float64,
        mtype: Int,
    ):
        self.sigma = sigma
        self.emin = emin
        self.emax = emax
        self.mp = mp
        self.mn = mn
        self.chi_p = chi_p
        self.chi_n = chi_n
        self.mtype = mtype

    def f(self, y: Float64) -> Float64:
        return _step_response(self.sigma, self.emin, self.emax, y)


def _multi_pion_eta(
    chi: Float64, m_low: Float64, m_lead: Float64
) -> Tuple[Float64, Float64, Float64]:
    """The leading eta share the chi of the leading pi0."""
    var lead = PG_ETA_ENERGY_PER_PI0 * m_lead
    var low = PG_ETA_PER_PI0 * (m_low + m_lead) - lead
    return (lead, low, PG_ETA_ENERGY_PER_PI0 * m_low * chi / low)


def pg_eta_steps() -> List[PGEtaStep]:
    """The steps are the tables of the eta page
    (tests/literature_checks/eta/README.md).

    * gamma N -> eta N ("The steps"): the cross sections of a step [mubarn] are
      the means of the measured ones over the step. Its chi are the means
      weighted by them (two-body kinematics, <cos theta> = 0).
    * M4 - M7, 5 GeV - 5e6 GeV ("The multi-pion types"): the eta of a type are
      the shares PG_ETA_PER_PI0 and PG_ETA_ENERGY_PER_PI0 of its pi0."""
    var s = List[PGEtaStep]()
    var two_body: List[Array[Float64, 6]] = [
        [0.708, 0.75, 11.1, 8.98, 0.371, 0.371],
        [0.75, 0.85, 14.9, 9.77, 0.378, 0.378],
        [0.85, 1.0, 7.26, 5.78, 0.388, 0.388],
        [1.0, 1.25, 3.06, 3.87, 0.403, 0.402],
        [1.25, 1.65, 2.09, 1.96, 0.418, 0.418],
        [1.65, 2.2, 1.34, 1.21, 0.435, 0.435],
        [2.2, 3.0, 0.757, 0.680, 0.449, 0.449],
        [3.0, 5.0, 0.301, 0.271, 0.463, 0.463],
    ]
    for r in two_body:
        # The two nucleons share the response function of a unit cross section.
        s.append(PGEtaStep(1.0, r[0], r[1], r[2], r[3], r[4], r[5], -1))
    for t in range(3, 7):
        var it = 2 * t
        var chi = IT3kai(it)
        var p = _multi_pion_eta(chi, IT3MpPi0(it), IT3MpPi0(it + 1))
        var n = _multi_pion_eta(chi, IT3MnPi0(it), IT3MnPi0(it + 1))
        var sig = IT3sig(it)
        var lo = IT3Em(it)
        var hi = IT3Ex(it)
        s.append(PGEtaStep(sig, lo, hi, p[1], n[1], p[2], n[2], t))
        chi = IT3kai(it + 1)
        s.append(PGEtaStep(sig, lo, hi, p[0], n[0], chi, chi, t))
    return s^


struct PGEta(Copyable, Movable):
    var active: Bool
    var built: Bool
    var esteps: List[PGEtaStep]
    var responses: List[PGSum]
    var src: PGSources
    var qE: Vec
    var qpip_E: Vec
    var qpim_E: Vec
    var qpi0_E: Vec
    var qgam_E: Vec
    var decay: AtOnceDecay
    var pion_cut: Vec

    def __init__(out self):
        self.active = False
        self.built = False
        self.esteps = pg_eta_steps()
        self.responses = List[PGSum]()
        self.src = PGSources()
        self.qE = Vec()
        self.qpip_E = Vec()
        self.qpim_E = Vec()
        self.qpi0_E = Vec()
        self.qgam_E = Vec()
        self.decay = AtOnceDecay()
        self.pion_cut = Vec()
        self.set_pion_cuts()

    def clear_products(mut self, dat: AM3Arrays):
        resize_zero(self.qE, dat.nbins_had)
        resize_zero(self.qpip_E, dat.nbins_had)
        resize_zero(self.qpim_E, dat.nbins_had)
        resize_zero(self.qpi0_E, dat.nbins_had)
        resize_zero(self.qgam_E, dat.nbins_pho_hadgrid)

    def free_kernels(mut self):
        self.responses = List[PGSum]()
        self.src = PGSources()
        self.decay = AtOnceDecay()
        self.built = False
        self.set_active(False)

    def set_active(mut self, active: Bool):
        self.active = active and self.built

    def build_kernels(
        mut self,
        dat: AM3Arrays,
        mut resp: PGResponses,
        tables: List[List[Vec]],
    ):
        self.src = PGSources(1, dat)
        for c in range(len(self.esteps)):
            ref st = self.esteps[c]
            self.responses.append(resp.add(resp.table(dat, st), PG_ETA))
            ref r = self.responses[c]
            if st.chi_p == st.chi_n:
                self.src.add(0, r, st.chi_p, st.mp, st.mn)
            else:
                self.src.add(0, r, st.chi_p, st.mp, 0.0)
                self.src.add(0, r, st.chi_n, 0.0, st.mn)
        var species: List[Int] = [X_ETA]
        var shares: List[Float64] = [1.0]
        self.decay = AtOnceDecay(dat, tables, species, shares)
        self.built = True

    def set_pion_cuts(mut self):
        """The eta of a multi-pion type take the place of some of its pions, as
        the kaons do (PGKaons.set_pion_cuts)."""
        var nst = len(self.esteps)
        self.pion_cut = zeros(6 * nst)
        for c in range(nst):
            ref st = self.esteps[c]
            if st.mtype < 0:
                continue
            var e_pi_p: Float64
            var e_pi_n: Float64
            e_pi_p, e_pi_n = _type_pion_energy(st.mtype)
            var cut_p = _charge_cuts(
                st.mtype, 0, st.chi_p * st.mp / e_pi_p, 0.0
            )
            var cut_n = _charge_cuts(
                st.mtype, 1, st.chi_n * st.mn / e_pi_n, 0.0
            )
            for k in range(3):
                self.pion_cut[6 * c + k] = cut_p[k]
                self.pion_cut[6 * c + 3 + k] = cut_n[k]

    def cut_pions(self, mut r: PGSum, t: Int, nucleon: Int, pion: Int):
        for c in range(len(self.esteps)):
            if self.esteps[c].mtype != t:
                continue
            r.add(self.responses[c], -self.pion_cut[6 * c + 3 * nucleon + pion])

    def sources(mut self, dat: AM3Arrays, resp: PGResponses):
        """The code drops the eta below the hadron grid (1 GeV) with their
        products."""
        self.clear_products(dat)
        if not self.active:
            return
        self.src.calculate(dat, resp, pd(self.qE))
        self.decay.apply(
            pd(self.qE),
            dat.dlnE,
            pd(self.qpip_E),
            pd(self.qpim_E),
            pd(self.qpi0_E),
            pd(self.qgam_E),
        )
