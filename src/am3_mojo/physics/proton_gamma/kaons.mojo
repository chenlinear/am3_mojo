"""The kaons of the two-body steps N gamma -> K Y near threshold and of the
multi-pion types of Hümmer et al. (2010) (pg_kaon_channels)."""

from am3_mojo.model.arrays import AM3Arrays
from am3_mojo.model.particles import KL, KM, KP, KS, N_KAON
from am3_mojo.physics.proton_gamma.common import (
    PGResponses,
    PGSources,
    PGSum,
    PG_KAONS,
    StepResponse,
    _step_response,
)
from am3_mojo.physics.proton_gamma.pion_tables import IT3kai, IT3sig
from am3_mojo.physics.proton_gamma.pions import _charge_cuts, _type_pion_energy
from am3_mojo.utils.buffers import (
    Vec,
    fill_zero,
    pd,
    resize_zero,
    set_scaled,
    zeros,
)


struct PGKaonChannel(Copyable, Movable, StepResponse):
    """The channel is in the framework of Hümmer et al. (2010). A channel with
    mtype >= 0 is a part of the multi-pion type M(mtype + 1) of their
    Table 6."""

    var sigma: Float64
    var emin: Float64
    var emax: Float64
    var chi_p: Array[Float64, N_KAON]
    var chi_n: Array[Float64, N_KAON]
    var mp: Array[Float64, N_KAON]
    var mn: Array[Float64, N_KAON]
    var mtype: Int

    def __init__(
        out self,
        sigma: Float64,
        emin: Float64,
        emax: Float64,
        chi_p: Array[Float64, N_KAON],
        chi_n: Array[Float64, N_KAON],
        mp: Array[Float64, N_KAON],
        mn: Array[Float64, N_KAON],
        mtype: Int,
    ):
        self.sigma = sigma
        self.emin = emin
        self.emax = emax
        self.chi_p = chi_p.copy()
        self.chi_n = chi_n.copy()
        self.mp = mp.copy()
        self.mn = mn.copy()
        self.mtype = mtype

    def f(self, y: Float64) -> Float64:
        return _step_response(self.sigma, self.emin, self.emax, y)


def _species(
    kp: Float64, km: Float64, k0: Float64, k0bar: Float64
) -> Array[Float64, N_KAON]:
    """A K0 or anti-K0 is half K0_S and half K0_L."""
    var m: Array[Float64, N_KAON] = [
        kp,
        km,
        0.5 * (k0 + k0bar),
        0.5 * (k0 + k0bar),
    ]
    return m^


def _per_charge(
    k_charged: Float64, k_neutral: Float64
) -> Array[Float64, N_KAON]:
    var v: Array[Float64, N_KAON] = [
        k_charged,
        k_charged,
        k_neutral,
        k_neutral,
    ]
    return v^


def ky_kaons(
    ch: PGKaonChannel, nucleon: Int, k0: Int
) -> Tuple[Float64, Float64]:
    """A K0 is half K0_S and half K0_L (_species), so the K0 of a two-body step
    are the sum of the two."""
    if nucleon == 0:
        if k0 == 0:
            return (ch.mp[KP], ch.chi_p[KP])
        return (ch.mp[KS] + ch.mp[KL], ch.chi_p[KS])
    if k0 == 0:
        return (ch.mn[KP], ch.chi_n[KP])
    return (ch.mn[KS] + ch.mn[KL], ch.chi_n[KS])


def pg_kaon_channels() -> List[PGKaonChannel]:
    """The derivation is in tests/literature_checks/kaons/README.md.

    * Two-body associated production N gamma -> K Y (Y = Lambda, Sigma) near
      threshold has six steps of the photon energy eps_r in the nucleon rest
      frame. The cross sections [mubarn] are the step means of the data of
      SAPHIR (Glander et al. 2004, Lawall et al. 2005), CLAS (McCracken et al.
      2010, Dey et al. 2010, Anefalos Pereira et al. 2010, Compton et al.
      2017) and A2 (Akondi et al. 2019). Beyond the data, K0 Sigma0 above
      1.36 GeV follows K0 Sigma+, scaled to the A2 data. The first three
      steps refine the K+ channel of Hümmer et al. (2010, Sec. 4.5). The
      measured fall-off replaces its constant 2.7 mubarn up to the highest
      energies. The chi come from two-body kinematics (Hümmer et al. Eq. 16
      with m_p -> m_Y and m_pi -> m_K, s with m_N) at the measured mean CM
      angle of the kaon. tests/support/measured/ky_angular.py computes both.
      These steps keep the energy of the nucleon. Where the nucleon N' of
      the hyperon decay Y -> N' pi is not the nucleon that interacted, the
      nucleon changes its type (PGHyperons.set_conversion). So each mode
      keeps charge and baryon number. For a Sigma0, the code neglects the
      photon of Sigma0 -> Lambda gamma. The photon leaves the Lambda 0.94 of
      the energy of the Sigma0, so its pion takes 7 % too much energy.
    * The multi-pion types M2 - M7 of Hümmer et al. make kaons with further
      particles (for example K Y pi and K anti-K N). The types keep the cross
      sections and the energy ranges of their Table 6. The multiplicities
      follow from strangeness balance and inclusive photo- and
      hadro-production data. A low part has chi = 1.6 x that of the
      low-energy pions of the type. At the same rapidity, the energy of a
      kaon is the kaon/pion transverse-mass ratio at pT = 0.35 GeV times that
      of a pion. The leading part takes a share h+ of the K+ and K0, close to
      that of the pions of the type. It takes the share h- = 0.6 h+ of the K-
      and anti-K0, which share no quark with the nucleon (NA49, Anticic et al.
      2010, Table 5: K+ and K- at x_F > 0.2 in pp collisions at 17.2 GeV).
      M2 (0.9 - 1.5 GeV) makes kaons from 1.15 GeV, the threshold of
      gamma N -> K Lambda pi (1.152 - 1.168 GeV for the four charge states).
      Their cross section lies at the middle of the measured three-body cross
      sections (SAPHIR, CBELSA/TAPS and ABBHHM, see
      tests/literature_checks/kaons/multibody_strangeness.py).
      M3 (1.5 - 5 GeV), where the yields rise most, has two steps
      (1.5 - 2.5, 2.5 - 5 GeV). The yields of the steps are the middle of the
      ranges from two sources, times 1.21 and 1.32. The first source is the
      strange-particle events of the ABBHHM bubble chamber (Erbe et al.
      1969). The second source is the cross sections measured with a hyperon
      and further particles at 1.5 - 2.5 GeV (ABBHHM, SAPHIR of Schulday et
      al. 2010, and CBELSA/TAPS of Nanova et al. 2008). The SLAC bubble
      chamber and DESY count more visible strange-particle decays than
      ABBHHM. The factors are the middle of the range of the three
      experiments, raised to the least that DESY allows
      (multibody_strangeness.py). M2 and M3 take h+ = 0.25, the share of the
      pions of M3.
      M4 (5 - 50 GeV) also has two steps (5 - 15, 15 - 50 GeV). Their yields
      lie on the line in log eps_r through two points. These points are M3 at
      2.5 - 5 GeV and the kaons that balance the strange particles measured at
      20 GeV (Abe et al. 1985). The K0 share of the kaons with a Lambda comes
      from the K0_S Lambda pairs of that measurement. The chi of the low part
      is 1.8 and 0.93 x that of the low-energy pions of the type. This gives
      the K0_S the mean energy fraction measured there (Abe et al. 1984),
      taken to the middle of each step
      (tests/support/measured/strange_20gev.py).
      M5 - M7 (50 GeV - 5e6 GeV) have 0.070, 0.085 and 0.100 kaons per pion
      of the type before the energy bookkeeping scales its pions. These
      values are close to the kaons per pion of pp and p-pbar collisions at
      their energies (NA49, NA27 of Aguilar-Benitez et al. 1991, and UA5 of
      Alner et al. 1985 and Ansorge et al. 1987). The kaons exceed the
      antikaons by the hyperons per interaction, 0.08 - 0.10 (0.074 at
      20 GeV). K+ exceeds K0 by 0.015, about as much as the kaons that come
      with a hyperon at 20 GeV. K- exceeds anti-K0 by 0.005.
    """
    var c = List[PGKaonChannel]()
    var ky: List[Array[Float64, 10]] = [
        [0.91, 1.05, 0.30, 0.30, 0.30, 0.34, 1.31, 0.0, 0.0, 0.81],
        [1.05, 1.25, 0.29, 0.32, 0.29, 0.35, 3.00, 0.31, 0.49, 1.78],
        [1.25, 1.65, 0.29, 0.30, 0.30, 0.33, 4.09, 0.55, 1.28, 1.89],
        [1.65, 2.2, 0.26, 0.29, 0.29, 0.29, 2.44, 0.26, 1.03, 0.80],
        [2.2, 3.0, 0.23, 0.30, 0.29, 0.27, 1.25, 0.083, 0.90, 0.28],
        [3.0, 5.0, 0.19, 0.23, 0.22, 0.19, 0.44, 0.030, 0.39, 0.10],
    ]
    for r in ky:
        # The channel has a unit cross section, and the cross sections per
        # species are its multiplicities.
        c.append(
            PGKaonChannel(
                1.0,
                r[0],
                r[1],
                _per_charge(r[2], r[3]),
                _per_charge(r[4], r[5]),
                _species(r[6], 0.0, r[7], 0.0),
                _species(r[8], 0.0, r[9], 0.0),
                -1,
            )
        )
    var mpi: List[Array[Float64, 10]] = [
        [1.0, 1.15, 1.5, 0.0051, 0.0060, 0.0, 0.0, 0.25, 0.15, 1.6],
        [2.0, 1.5, 2.5, 0.0278, 0.0206, 0.0030, 0.0034, 0.25, 0.15, 1.6],
        [2.0, 2.5, 5.0, 0.0585, 0.0449, 0.0214, 0.0201, 0.25, 0.15, 1.6],
        [3.0, 5.0, 15.0, 0.0935, 0.0687, 0.0468, 0.0461, 0.15, 0.09, 1.8],
        [3.0, 15.0, 50.0, 0.1316, 0.0988, 0.0794, 0.0796, 0.15, 0.09, 0.93],
        [4.0, 50.0, 500.0, 0.185, 0.170, 0.140, 0.135, 0.07, 0.04, 1.6],
        [5.0, 500.0, 5000.0, 0.350, 0.335, 0.300, 0.295, 0.05, 0.03, 1.6],
        [6.0, 5000.0, 5.0e6, 0.575, 0.560, 0.520, 0.515, 0.035, 0.02, 1.6],
    ]
    for r in mpi:
        var t = Int(r[0])
        var kp = r[3]
        var k0 = r[4]
        var km = r[5]
        var k0b = r[6]
        for lead in range(2):
            var it = 2 * t + lead
            var hp = r[7] if lead == 1 else 1.0 - r[7]
            var hm = r[8] if lead == 1 else 1.0 - r[8]
            var chi = IT3kai(it) if lead == 1 else r[9] * IT3kai(it)
            c.append(
                PGKaonChannel(
                    IT3sig(it),
                    r[1],
                    r[2],
                    _per_charge(chi, chi),
                    _per_charge(chi, chi),
                    _species(hp * kp, hm * km, hp * k0, hm * k0b),
                    _species(hp * k0, hm * k0b, hp * kp, hm * km),
                    t,
                )
            )
    return c^


struct PGKaons(Copyable, Movable):
    var active: Bool
    var loss: Bool
    var built: Bool
    var kchan: List[PGKaonChannel]
    var responses: List[PGSum]
    var src: PGSources
    var qK: List[Vec]
    var pion_cut: Vec

    def __init__(out self):
        self.active = False
        self.loss = False
        self.built = False
        self.kchan = pg_kaon_channels()
        self.responses = List[PGSum]()
        self.src = PGSources()
        self.qK = List[Vec]()
        for _ in range(N_KAON):
            self.qK.append(Vec())
        self.pion_cut = Vec()
        self.set_pion_cuts()

    def clear_products(mut self, dat: AM3Arrays):
        for s in range(N_KAON):
            resize_zero(self.qK[s], dat.nbins_had)

    def free_kernels(mut self):
        self.responses = List[PGSum]()
        self.src = PGSources()
        self.built = False
        self.set_active(False)
        self.set_loss(False)

    def set_active(mut self, active: Bool):
        self.active = active and self.built

    def set_loss(mut self, loss: Bool):
        self.loss = loss and self.built

    def build_kernels(mut self, dat: AM3Arrays, mut resp: PGResponses):
        """The K0_L take the source of the K0_S, because a K0 is half of each
        (_species)."""
        self.src = PGSources(KL, dat)
        for c in range(len(self.kchan)):
            ref ch = self.kchan[c]
            self.responses.append(resp.add(resp.table(dat, ch), PG_KAONS))
            for s in range(KL):
                ref r = self.responses[c]
                if ch.chi_p[s] == ch.chi_n[s]:
                    self.src.add(s, r, ch.chi_p[s], ch.mp[s], ch.mn[s])
                else:
                    self.src.add(s, r, ch.chi_p[s], ch.mp[s], 0.0)
                    self.src.add(s, r, ch.chi_n[s], 0.0, ch.mn[s])
        self.built = True

    def set_pion_cuts(mut self):
        """The multi-pion types of Hümmer et al. put the whole inelastic energy
        into pions (their fractions reproduce those of SOPHIA). The kaons of a
        channel take E_K = sum chi * M_K of the nucleon energy. The pions of
        its type take E_pi = sum chi * M_pi. To keep the energy, the code
        leaves out the share E_K / E_pi of the pions of the type in the photon
        energies of the channel (cut_pions). The kaons also carry the net charge
        of their K+ and K-. The pions that the code leaves out carry this charge
        instead (_charge_cuts). The eta of a type and the charm hadrons of a
        step do the same (PGEta.set_pion_cuts and PGCharm.set_pion_cuts)."""
        var n = len(self.kchan)
        self.pion_cut = zeros(6 * n)
        for c in range(n):
            ref ch = self.kchan[c]
            var t = ch.mtype
            if t < 0:
                continue
            var e_pi_p: Float64
            var e_pi_n: Float64
            e_pi_p, e_pi_n = _type_pion_energy(t)
            var e_k_p = 0.0
            var e_k_n = 0.0
            for s in range(N_KAON):
                e_k_p += ch.chi_p[s] * ch.mp[s]
                e_k_n += ch.chi_n[s] * ch.mn[s]
            var cut_p = _charge_cuts(
                t, 0, e_k_p / e_pi_p, ch.mp[KP] - ch.mp[KM]
            )
            var cut_n = _charge_cuts(
                t, 1, e_k_n / e_pi_n, ch.mn[KP] - ch.mn[KM]
            )
            for k in range(3):
                self.pion_cut[6 * c + k] = cut_p[k]
                self.pion_cut[6 * c + 3 + k] = cut_n[k]

    def cut_pions(self, mut r: PGSum, t: Int, nucleon: Int, pion: Int):
        for c in range(len(self.kchan)):
            if self.kchan[c].mtype != t:
                continue
            r.add(self.responses[c], -self.pion_cut[6 * c + 3 * nucleon + pion])

    def sources(mut self, dat: AM3Arrays, resp: PGResponses):
        if not self.active:
            for s in range(N_KAON):
                fill_zero(self.qK[s])
            return
        self.src.calculate(
            dat, resp, pd(self.qK[KP]), pd(self.qK[KM]), pd(self.qK[KS])
        )
        # The copy goes through pointers, because copy_into cannot take two
        # elements of qK.
        set_scaled(pd(self.qK[KL]), pd(self.qK[KS]), len(self.qK[KS]))
