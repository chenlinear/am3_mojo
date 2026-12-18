"""The charm hadrons D+-, D0, anti-D0, Ds+-, Lambda_c+ and anti-Lambda_c- come
in steps of the photon energy inside the multi-pion types of
Hümmer et al. (2010) (pg_charm_steps)."""

from std.math import ceil
from am3_mojo.model.arrays import AM3Arrays
from am3_mojo.model.particles import (
    CD0B,
    CDM,
    CDP,
    CDSM,
    CDSP,
    CLC,
    CLCB,
    N_CHARM,
    charm_mass,
)
from am3_mojo.physics.proton_gamma.common import (
    PGResponses,
    PGSources,
    PGSum,
    PG_CHARM,
    StepResponse,
    _step_response,
)
from am3_mojo.physics.proton_gamma.pion_tables import IT3kaiPN, IT3sig
from am3_mojo.physics.proton_gamma.pions import _charge_cuts, _type_pion_energy
from am3_mojo.utils.buffers import Vec, fill_zero, pd, resize_zero, zeros
from am3_mojo.utils.constants import FRAG_D, FRAG_D0, FRAG_DS, FRAG_LC
from am3_mojo.utils.libm import c_log


struct PGCharmPart(Copyable, Movable):
    """A hadron and its antiparticle have the same share chi of the energy of
    the nucleon."""

    var chi: Array[Float64, N_CHARM]
    var mp: Array[Float64, N_CHARM]
    var mn: Array[Float64, N_CHARM]

    def __init__(
        out self,
        chi: Array[Float64, N_CHARM],
        mp: Array[Float64, N_CHARM],
        mn: Array[Float64, N_CHARM],
    ):
        self.chi = chi.copy()
        self.mp = mp.copy()
        self.mn = mn.copy()


struct PGCharmStep(Copyable, Movable, StepResponse):
    """A step is inside multi-pion type M(mtype + 1) of Table 6 of Hümmer et al.
    and has the cross section of that type. The parts of a step share its
    response function, so the step needs one photon convolution."""

    var sigma: Float64
    var emin: Float64
    var emax: Float64
    var mtype: Int
    var parts: List[PGCharmPart]

    def __init__(
        out self, sigma: Float64, emin: Float64, emax: Float64, mtype: Int
    ):
        self.sigma = sigma
        self.emin = emin
        self.emax = emax
        self.mtype = mtype
        self.parts = List[PGCharmPart]()

    def f(self, y: Float64) -> Float64:
        return _step_response(self.sigma, self.emin, self.emax, y)


def _pairs(n: Float64) -> Array[Float64, N_CHARM]:
    var m: Array[Float64, N_CHARM] = [
        n * FRAG_D,
        n * FRAG_D,
        n * FRAG_D0,
        n * FRAG_D0,
        n * FRAG_DS,
        n * FRAG_DS,
        n * FRAG_LC,
        n * FRAG_LC,
    ]
    return m^


def _by_kind(
    chi_d: Float64, chi_ds: Float64, chi_lc: Float64
) -> Array[Float64, N_CHARM]:
    var v: Array[Float64, N_CHARM] = [
        chi_d,
        chi_d,
        chi_d,
        chi_d,
        chi_ds,
        chi_ds,
        chi_lc,
        chi_lc,
    ]
    return v^


@inline(.always)
def _charm_charge(s: Int) -> Float64:
    if s == CDP or s == CDSP or s == CLC:
        return 1.0
    if s == CDM or s == CDSM or s == CLCB:
        return -1.0
    return 0.0


def pg_charm_steps() -> List[PGCharmStep]:
    """The derivation is in tests/literature_checks/charm/README.md. The steps
    are inside the multi-pion types M4 to M7 of Hümmer et al. (2010, Table 6)
    and use their cross sections. The associated Lambda_c+ has the energy
    fraction of the outgoing nucleon of its type. It comes in addition to that
    nucleon (at most 4e-4 per interaction).
    tests/literature_checks/charm/charm_production.py recomputes the rows of
    `cs` from the measured data
    (tests/support/measured/charm_photoproduction.py).

    Each number of a row is a mean over the step, with equal weight per
    ln(eps_r). The means of h_a and h_N use the pairs R as the weight. The
    means of chi use the pairs of their part as the weight, that is, R times
    the share of the part. The chi of D averages D+, D0 and their
    antiparticles, weighted by their fractions. That of the associated anti-D
    weights D- and anti-D0 by their fractions too. The chi of Ds and that of
    Lambda_c average the particle and its antiparticle."""
    var cs: List[Array[Float64, 11]] = [
        [3.0, 8.71, 15.0, 0.0001049, 1.0, 0.0, 0.0, 0.0, 0.0, 0.3027, 0.0],
        [
            3.0,
            15.0,
            30.0,
            0.0006556,
            0.5884,
            0.0,
            0.1961,
            0.2093,
            0.2486,
            0.2166,
            0.0,
        ],
        [
            3.0,
            30.0,
            50.0,
            0.0016,
            0.2182,
            0.0,
            0.1423,
            0.1511,
            0.1788,
            0.1468,
            0.0,
        ],
        [
            4.0,
            50.0,
            150.0,
            0.00371,
            0.05347,
            0.006119,
            0.08039,
            0.08518,
            0.1007,
            0.09086,
            0.1266,
        ],
        [
            4.0,
            150.0,
            500.0,
            0.008741,
            0.007343,
            0.03075,
            0.03723,
            0.03941,
            0.04655,
            0.04273,
            0.08143,
        ],
        [
            5.0,
            500.0,
            1500.0,
            0.01733,
            0.0009727,
            0.05628,
            0.01733,
            0.01831,
            0.02153,
            0.01938,
            0.07124,
        ],
        [
            5.0,
            1500.0,
            5000.0,
            0.03176,
            0.0001304,
            0.08246,
            0.008173,
            0.00862,
            0.01008,
            0.009288,
            0.05161,
        ],
        [
            6.0,
            5000.0,
            5.0e4,
            0.07543,
            7.42e-6,
            0.1275,
            0.002672,
            0.002812,
            0.003263,
            0.003956,
            0.03066,
        ],
        [
            6.0,
            5.0e4,
            5.0e5,
            0.1349,
            1.588e-7,
            0.1468,
            0.0007218,
            0.0007578,
            0.0008739,
            0.00102,
            0.02013,
        ],
        [
            6.0,
            5.0e5,
            5.0e6,
            0.1799,
            2.75e-9,
            0.1468,
            0.0001895,
            0.0001987,
            0.0002282,
            0.0002654,
            0.01434,
        ],
    ]
    var aD0 = FRAG_D0 / (FRAG_D0 + FRAG_D)
    var steps = List[PGCharmStep]()
    for r in cs:
        var t = Int(r[0])
        var R = r[3]
        var h_a = r[4]
        var h_N = r[5]
        var st = PGCharmStep(IT3sig(2 * t), r[1], r[2], t)
        if 1.0 - h_a - h_N > 0.0:
            var photon = _pairs(R * (1.0 - h_a - h_N))
            var chi_ph = _by_kind(r[6], r[7], r[8])
            st.parts.append(PGCharmPart(chi_ph, photon, photon))
        if h_N > 0.0:
            var nucleon = _pairs(R * h_N)
            var chi_nu = _by_kind(r[10], r[10], r[10])
            st.parts.append(PGCharmPart(chi_nu, nucleon, nucleon))
        if h_a > 0.0:
            var a = R * h_a
            var zero = _pairs(0.0)
            var mp = zero.copy()
            var mn = zero.copy()
            mp[CD0B] = a * aD0
            mp[CDM] = a * (1.0 - aD0)
            mn[CD0B] = a * (1.0 - aD0)
            mn[CDM] = a * aD0
            var chi_ad = _by_kind(r[9], r[9], r[9])
            st.parts.append(PGCharmPart(chi_ad, mp, mn))
            var lc = zero.copy()
            lc[CLC] = a
            var chi_lc = _by_kind(IT3kaiPN(2 * t), 0.0, IT3kaiPN(2 * t))
            st.parts.append(PGCharmPart(chi_lc, lc, lc))
        steps.append(st^)
    return steps^


struct PGCharm(Copyable, Movable):
    var active: Bool
    var built: Bool
    var csteps: List[PGCharmStep]
    var responses: List[PGSum]
    var src: PGSources
    var qC: List[Vec]
    var pion_cut: Vec

    def __init__(out self):
        self.active = False
        self.built = False
        self.csteps = pg_charm_steps()
        self.responses = List[PGSum]()
        self.src = PGSources()
        self.qC = List[Vec]()
        for _ in range(N_CHARM):
            self.qC.append(Vec())
        self.pion_cut = Vec()
        self.set_pion_cuts()

    def clear_products(mut self, dat: AM3Arrays):
        for s in range(N_CHARM):
            resize_zero(self.qC[s], dat.nbins_had)

    def free_kernels(mut self):
        self.responses = List[PGSum]()
        self.src = PGSources()
        self.built = False
        self.set_active(False)

    def set_active(mut self, active: Bool):
        self.active = active and self.built

    def build_kernels(mut self, dat: AM3Arrays, mut resp: PGResponses):
        """A hadron takes the energy chi E_N, as from a nucleon of beta -> 1. If
        that energy is below the mass m of the hadron, the hadron goes to m
        instead. Such hadrons come from the slow nucleons that target photons
        above the default limit of set_optimize_photopion_target_photon_max
        reach. PGSources splits such a hadron between the two bins around m
        with the share of number_split, which keeps its number and energy."""
        self.src = PGSources(N_CHARM, dat)
        for c in range(len(self.csteps)):
            ref st = self.csteps[c]
            self.responses.append(resp.add(resp.table(dat, st), PG_CHARM))
            ref r = self.responses[c]
            var first = resp.first_row(r)
            for part in st.parts:
                for s in range(0, N_CHARM, 2):
                    if part.chi[s] == 0.0:
                        continue
                    var xm = c_log(charm_mass(s)) / dat.dlnE
                    var i0 = Int(ceil(xm - c_log(part.chi[s]) / dat.dlnE))
                    self.src.add_pair(
                        s,
                        s + 1,
                        r,
                        part.chi[s],
                        part.mp[s],
                        part.mn[s],
                        part.mp[s + 1],
                        part.mn[s + 1],
                        min(i0, dat.nbins_had) if i0 > first else 0,
                        xm,
                    )
        self.built = True

    def set_pion_cuts(mut self):
        """The charm hadrons of a step take the place of some of the pions of
        its multi-pion type, as the kaons do (PGKaons.set_pion_cuts)."""
        var nst = len(self.csteps)
        self.pion_cut = zeros(6 * nst)
        for c in range(nst):
            var t = self.csteps[c].mtype
            var e_pi_p: Float64
            var e_pi_n: Float64
            e_pi_p, e_pi_n = _type_pion_energy(t)
            var e_c_p = 0.0
            var e_c_n = 0.0
            var q_p = 0.0
            var q_n = 0.0
            for k in range(len(self.csteps[c].parts)):
                ref part = self.csteps[c].parts[k]
                for s in range(N_CHARM):
                    e_c_p += part.chi[s] * part.mp[s]
                    e_c_n += part.chi[s] * part.mn[s]
                    q_p += _charm_charge(s) * part.mp[s]
                    q_n += _charm_charge(s) * part.mn[s]
            var cut_p = _charge_cuts(t, 0, e_c_p / e_pi_p, q_p)
            var cut_n = _charge_cuts(t, 1, e_c_n / e_pi_n, q_n)
            for k in range(3):
                self.pion_cut[6 * c + k] = cut_p[k]
                self.pion_cut[6 * c + 3 + k] = cut_n[k]

    def cut_pions(self, mut r: PGSum, t: Int, nucleon: Int, pion: Int):
        """A step has the cross section sigma_t of its type. So f_t - cut f_r is
        the response function of the cross section (1 - cut) sigma_t in the step
        and sigma_t elsewhere. f_t is the response of the type, and f_r is that
        of the step."""
        for c in range(len(self.csteps)):
            if self.csteps[c].mtype != t:
                continue
            r.add(self.responses[c], -self.pion_cut[6 * c + 3 * nucleon + pion])

    def sources(mut self, dat: AM3Arrays, resp: PGResponses):
        if not self.active:
            for s in range(N_CHARM):
                fill_zero(self.qC[s])
            return
        comptime assert N_CHARM == 8
        self.src.calculate(
            dat,
            resp,
            pd(self.qC[0]),
            pd(self.qC[1]),
            pd(self.qC[2]),
            pd(self.qC[3]),
            pd(self.qC[4]),
            pd(self.qC[5]),
            pd(self.qC[6]),
            pd(self.qC[7]),
        )
