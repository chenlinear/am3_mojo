"""ProtonGamma is AM3's PhotoPion (PhotoPion.cc) under the name of the process,
because it makes more than pions. Calc_PG_PionSrc is AM3's Calc_PhotoPion_Rad.
AM3's other methods Calc_PhotoPion_X are Calc_PG_X here. AM3's Bethe-Heitler
pairs are apart (electrons.mojo)."""

from am3_mojo.model.arrays import AM3Arrays
from am3_mojo.model.decay_particles import DecayBranch, X_ETA
from am3_mojo.physics.proton_gamma.charm import PGCharm
from am3_mojo.physics.proton_gamma.common import (
    PGResponses,
    PGSources,
    PG_CHARM,
    PG_ETA,
    PG_KAONS,
    PG_PIONS,
)
from am3_mojo.physics.proton_gamma.eta import PGEta
from am3_mojo.physics.proton_gamma.hyperons import (
    PGHyperons,
    pg_hyperon_species,
)
from am3_mojo.physics.proton_gamma.kaons import PGKaons
from am3_mojo.physics.proton_gamma.pions import PGPions, PG_NTR, PG_PRO
from am3_mojo.utils.buffers import Vec, fill_zero


struct ProtonGamma(Copyable, Movable):
    var verbose: Bool
    var responses: PGResponses
    var pions: PGPions
    var kaons: PGKaons
    var eta: PGEta
    var hyperons: PGHyperons
    var charm: PGCharm
    var nucleons_for: Int
    var pions_for: Int

    def __init__(
        out self,
        dat: AM3Arrays,
        verbose: Bool,
        hyperon_decays: List[List[DecayBranch]],
    ):
        self.verbose = verbose
        self.responses = PGResponses()
        self.pions = PGPions()
        self.kaons = PGKaons()
        self.eta = PGEta()
        self.hyperons = PGHyperons(hyperon_decays)
        self.charm = PGCharm()
        self.nucleons_for = -1
        self.pions_for = -1
        self.clear_internal_arrays(dat)

    def clear_internal_arrays(mut self, dat: AM3Arrays):
        self.pions.clear_products(dat)
        self.kaons.clear_products(dat)
        self.eta.clear_products(dat)
        self.hyperons.clear_products(dat)
        self.charm.clear_products(dat)

    def reinitialize_empty_kernels(mut self):
        self.responses = PGResponses()
        self.pions.free_kernels()
        self.kaons.free_kernels()
        self.eta.free_kernels()
        self.charm.free_kernels()
        self.nucleons_for = -1
        self.pions_for = -1

    def initialize_kernels(
        mut self,
        dat: AM3Arrays,
        photon_in_max: Int,
        build_kaons: Bool,
        build_eta: Bool,
        build_charm: Bool,
        tables: List[List[Vec]],
    ):
        """reinitialize_empty_kernels must run first.

        The function builds all the kernels, whatever the emission, cooling
        and photon-loss switches. So a switch that the user turns on after
        init_kernels finds its kernel. The re-injection of the nucleons, which
        is a part of their cooling, uses the channels of the products. AM3
        built each kernel only with its switch on. If emission was off at
        init_kernels, the cooling removed the interacting nucleons. If the user
        switched cooling on later, the re-injection created them.

        The losses of the nucleons and of the photons use the target photons of
        the products, below photon_in_max. AM3 used all the photons. So the
        nucleons that interact with photons above the limit vanished without
        products."""
        self.responses = PGResponses(
            dat, min(photon_in_max, dat.nbins_pho_hadgrid)
        )
        self.pions.build_kernels(dat, self.responses)
        if build_kaons:
            self.kaons.build_kernels(dat, self.responses)
        self.hyperons.set_conversion(self.kaons, self.responses)
        if build_eta:
            self.eta.build_kernels(dat, self.responses, tables)
        if build_charm:
            self.charm.build_kernels(dat, self.responses)

    @staticmethod
    def hyperon_species() -> List[Int]:
        """__init__ needs the decay modes of these hyperons, in this order, as
        its argument hyperon_decays."""
        return pg_hyperon_species()

    @staticmethod
    def at_once_species(build_eta: Bool) -> List[Int]:
        """initialize_kernels needs the decay tables of these particles."""
        var sp = List[Int]()
        if build_eta:
            sp.append(X_ETA)
        return sp^

    def Calc_PG_PhotonConvolution(mut self, dat: AM3Arrays):
        """The losses and the sources of a step take these responses. The kaon
        steps convert nucleons (kaons.loss) also while they make no kaons."""
        if self.verbose:
            print("computing photo-hadron photon-convolution")
        var users = PG_PIONS
        if self.kaons.active or self.kaons.loss:
            users |= PG_KAONS
        if self.eta.active:
            users |= PG_ETA
        if self.charm.active:
            users |= PG_CHARM
        self.responses.convolve(dat, users)

    def Calc_PG_ProtonNeutronLoss(mut self):
        if self.verbose:
            print("computing photo-hadron proton/neutron cooling term")
        self.pions.nucleon_loss(self.responses)

    def Calc_PG_PhotonLoss(mut self, dat: AM3Arrays):
        if self.verbose:
            print("computing photo-hadron photon loss term")
        self.pions.photon_loss(dat)

    def Calc_PG_ProtonNeutronReinj(mut self, dat: AM3Arrays):
        """With the kaons on (kaons.loss), a proton and a neutron change their
        type at the rates afPG_convP and afPG_convN (PGHyperons.set_conversion).
        The rates take the densities at the start of the step, as AM3's other
        nucleon products do."""
        if self.verbose:
            print("computing photo-hadron proton/neutron reinjection term")
        ref conv = self.hyperons.conv
        var key = 1 if self.kaons.loss else 0
        if self.nucleons_for != key:
            self.pions.set_nucleons(dat)
            if self.kaons.loss:
                self.pions.nucleons.add(PG_NTR, conv[0], 1.0, 1.0, 0.0)
                self.pions.nucleons.add(PG_PRO, conv[1], 1.0, 0.0, 1.0)
            self.nucleons_for = key
        self.pions.reinjection(dat, self.responses)
        if self.kaons.loss:
            self.responses.rate(conv[0], self.hyperons.afPG_convP)
            self.responses.rate(conv[1], self.hyperons.afPG_convN)
        else:
            fill_zero(self.hyperons.afPG_convP)
            fill_zero(self.hyperons.afPG_convN)

    def _set_pions(mut self, dat: AM3Arrays):
        """The kaons, the eta and the charm hadrons of a multi-pion type take
        the energy and the charge of some of its pions. So each charge has fewer
        pions in the photon range of their steps (PGKaons.set_pion_cuts)."""
        self.pions.pions = PGSources(3, dat)
        for c in range(len(self.pions.responses)):
            ref ch = self.pions.channels[c]
            var t = ch.mtype()
            if t < 0 or not (
                self.kaons.active or self.eta.active or self.charm.active
            ):
                self.pions.add_pions(c)
                continue
            for nucleon in range(2):
                for k in range(3):
                    var r = self.pions.responses[c].copy()
                    if self.kaons.active:
                        self.kaons.cut_pions(r, t, nucleon, k)
                    if self.eta.active:
                        self.eta.cut_pions(r, t, nucleon, k)
                    if self.charm.active:
                        self.charm.cut_pions(r, t, nucleon, k)
                    self.pions.pions.add(
                        k,
                        r,
                        ch.chi,
                        ch.mp[k] if nucleon == 0 else 0.0,
                        ch.mn[k] if nucleon == 1 else 0.0,
                    )
        if self.kaons.active:
            self.hyperons.add_pions(self.pions.pions, self.kaons)

    def Calc_PG_PionSrc(mut self, dat: AM3Arrays):
        if self.verbose:
            print("computing photo-hadron pion-generation term")
        var key = (
            Int(self.kaons.active)
            + 2 * Int(self.eta.active)
            + 4 * Int(self.charm.active)
        )
        if self.pions_for != key:
            self._set_pions(dat)
            self.pions_for = key
        self.pions.rad(dat, self.responses)

    def set_kaons(mut self, active: Bool):
        self.kaons.set_active(active)
        self.kaons.set_loss(active)

    def Calc_PG_KaonSrc(mut self, dat: AM3Arrays):
        self.kaons.sources(dat, self.responses)

    def set_eta(mut self, active: Bool):
        self.eta.set_active(active)

    def clear_eta_products(mut self, dat: AM3Arrays):
        self.eta.clear_products(dat)

    def Calc_PG_EtaSrc(mut self, dat: AM3Arrays):
        self.eta.sources(dat, self.responses)

    def set_charm(mut self, active: Bool):
        self.charm.set_active(active)

    def Calc_PG_CharmSrc(mut self, dat: AM3Arrays):
        self.charm.sources(dat, self.responses)
