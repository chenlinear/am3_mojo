"""The hyperons of the two-body kaon steps N gamma -> K Y (the kaons are in
kaons.mojo)."""

from am3_mojo.model.arrays import AM3Arrays
from am3_mojo.model.decay_particles import (
    DecayBranch,
    X_LAM,
    X_N,
    X_P,
    X_PI0,
    X_PIM,
    X_PIP,
    X_SIGM,
    X_SIGP,
    x_mass,
)
from am3_mojo.physics.proton_gamma.common import (
    PGResponses,
    PGSources,
    PGSum,
)
from am3_mojo.physics.proton_gamma.kaons import PGKaons, ky_kaons
from am3_mojo.utils.buffers import Vec, resize_zero
from am3_mojo.utils.constants import MASS_N, MASS_P, MASS_PI, MASS_PI0


def _decay_pion_share(m_y: Float64, m_n: Float64, m_pi: Float64) -> Float64:
    """The mean share of the pion is E*_pi / m_Y, because the decay is
    isotropic in the rest frame of the hyperon. The code takes the hyperons as
    unpolarized."""
    return (m_y * m_y + m_pi * m_pi - m_n * m_n) / (2.0 * m_y * m_y)


struct PGHyperonBranch(Copyable, Movable):
    var nucleon: Int
    var pion: Int
    var br: Float64
    var share: Float64

    def __init__(
        out self, nucleon: Int, pion: Int, br: Float64, share: Float64
    ):
        self.nucleon = nucleon
        self.pion = pion
        self.br = br
        self.share = share


def pg_hyperon_species() -> List[Int]:
    return [X_LAM, X_SIGP, X_SIGM]


def pg_hyperon_branches(
    y: Int, modes: List[DecayBranch]
) -> List[PGHyperonBranch]:
    """The modes are those of decay/short_lived.mojo (short_lived_modes),
    PDG 2026, renormalized to their sum. The code keeps only the two-body modes
    Y -> N pi. It leaves out the weak radiative and semileptonic modes, which
    are all below 0.2 %."""
    var r = List[PGHyperonBranch]()
    for k in range(len(modes)):
        ref md = modes[k]
        var nucleon = -1
        var pion = -1
        for x in md.prod:
            if x == X_P:
                nucleon = 0
            elif x == X_N:
                nucleon = 1
            elif x == X_PI0:
                pion = 0
            elif x == X_PIP:
                pion = 1
            elif x == X_PIM:
                pion = 2
        if nucleon < 0 or pion < 0:
            continue
        var m_n = MASS_P if nucleon == 0 else MASS_N
        var m_pi = MASS_PI0 if pion == 0 else MASS_PI
        r.append(
            PGHyperonBranch(
                nucleon, pion, md.br, _decay_pion_share(x_mass(y), m_n, m_pi)
            )
        )
    return r^


def ky_hyperon(nucleon: Int, k0: Int) -> Int:
    """The steps p -> K+ Sigma0 and n -> K0 Sigma0 give a Lambda here, because
    the Sigma0 decays through its Lambda."""
    if nucleon == 0:
        return X_LAM if k0 == 0 else X_SIGP
    return X_SIGM if k0 == 0 else X_LAM


struct PGHyperons(Copyable, Movable):
    """The switch of the kaons turns these hyperons on
    (AM3.set_process_kaons)."""

    var ky_br: List[List[PGHyperonBranch]]
    var conv: List[PGSum]
    var afPG_convP: Vec
    var afPG_convN: Vec

    def __init__(out self, decays: List[List[DecayBranch]]):
        var sp = pg_hyperon_species()
        debug_assert(
            len(decays) == len(sp),
            "PGHyperons needs the decays of pg_hyperon_species",
        )
        self.ky_br = List[List[PGHyperonBranch]]()
        self.conv = [PGSum(), PGSum()]
        self.afPG_convP = Vec()
        self.afPG_convN = Vec()
        for nucleon in range(2):
            for k0 in range(2):
                var y = ky_hyperon(nucleon, k0)
                for i in range(len(sp)):
                    if sp[i] == y:
                        self.ky_br.append(pg_hyperon_branches(y, decays[i]))

    def clear_products(mut self, dat: AM3Arrays):
        resize_zero(self.afPG_convP, dat.nbins_had)
        resize_zero(self.afPG_convN, dat.nbins_had)

    def set_conversion(mut self, kaons: PGKaons, resp: PGResponses):
        """The two-body kaon steps N gamma -> K Y keep the energy of the
        nucleon (pg_kaon_channels). But the decay Y -> N' pi of the hyperon can
        change the type of the nucleon. So the new nucleons go into the same
        bin."""
        self.conv = [PGSum(), PGSum()]
        for c in range(len(kaons.responses)):
            if kaons.kchan[c].mtype >= 0:
                continue
            ref r = kaons.responses[c]
            for nucleon in range(2):
                var w = 0.0
                for k0 in range(2):
                    var m = ky_kaons(kaons.kchan[c], nucleon, k0)[0]
                    ref br = self.ky_br[2 * nucleon + k0]
                    for b in range(len(br)):
                        if br[b].nucleon != nucleon:
                            w += m * br[b].br
                for i in range(len(r.w)):
                    self.conv[nucleon].add(r.col[i], w * r.w[i])
        for nucleon in range(2):
            self.conv[nucleon].place(resp.stride)

    def add_pions(self, mut src: PGSources, kaons: PGKaons):
        for c in range(len(kaons.responses)):
            if kaons.kchan[c].mtype >= 0:
                continue
            for nucleon in range(2):
                for k0 in range(2):
                    var m: Float64
                    var chi: Float64
                    m, chi = ky_kaons(kaons.kchan[c], nucleon, k0)
                    if m <= 0.0:
                        continue
                    ref br = self.ky_br[2 * nucleon + k0]
                    for b in range(len(br)):
                        var mb = m * br[b].br
                        src.add(
                            br[b].pion,
                            kaons.responses[c],
                            (1.0 - chi) * br[b].share,
                            mb if nucleon == 0 else 0.0,
                            mb if nucleon == 1 else 0.0,
                        )
