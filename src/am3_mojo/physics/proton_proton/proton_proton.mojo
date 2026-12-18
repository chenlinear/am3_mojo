"""ProtonProton follows AM3's ProtonProton.cc. The pions (pions.mojo) and the
photons (photons.mojo) are AM3's products."""

from am3_mojo.model.arrays import AM3Arrays
from am3_mojo.model.decay_particles import X_ETA
from am3_mojo.model.particles import P_neutrons, P_protons
from am3_mojo.model.runparams import RunParams
from am3_mojo.physics.proton_proton.bottom import PPBottom
from am3_mojo.physics.proton_proton.charm import PPCharm
from am3_mojo.physics.proton_proton.common import sigma_inel_Kafexhiu
from am3_mojo.physics.proton_proton.eta import PPEta
from am3_mojo.physics.proton_proton.hyperons import (
    PPHyperons,
    pp_hyperon_species,
)
from am3_mojo.physics.proton_proton.kaons import PPKaons
from am3_mojo.physics.proton_proton.neutrons import PPNeutrons
from am3_mojo.physics.proton_proton.photons import PPPhotons
from am3_mojo.physics.proton_proton.pions import PPPions
from am3_mojo.utils.buffers import (
    Vec,
    add_scaled,
    copy_into,
    pd,
    resize_zero,
    zeros,
)
from am3_mojo.utils.constants import C_LIGHT, MASS_PI, MASS_PI0


struct ProtonProton(Copyable, Movable):
    var verbose: Bool
    var nthreads: Int
    var sigma_inel_pipm: Vec
    var sigma_inel_pi0: Vec
    var beam: Vec
    var APP_PRO: Vec
    var app_density: Float64
    var app_on: Bool
    var app_set: Bool
    var app_neutrons: Bool
    var app_kaons: Bool
    var app_eta: Bool
    var app_hyperons: Bool
    var app_charm: Bool
    var app_bottom: Bool
    var pions: PPPions
    var photons: PPPhotons
    var neutrons: PPNeutrons
    var kaons: PPKaons
    var eta: PPEta
    var hyperons: PPHyperons
    var charm: PPCharm
    var bottom: PPBottom

    def __init__(out self, dat: AM3Arrays, verbose: Bool):
        self.verbose = verbose
        self.nthreads = 1
        self.sigma_inel_pipm = Vec()
        self.sigma_inel_pi0 = Vec()
        self.beam = Vec()
        self.APP_PRO = Vec()
        self.app_density = 0.0
        self.app_on = True
        self.app_set = False
        self.app_neutrons = False
        self.app_kaons = False
        self.app_eta = False
        self.app_hyperons = False
        self.app_charm = False
        self.app_bottom = False
        self.pions = PPPions()
        self.photons = PPPhotons()
        self.neutrons = PPNeutrons()
        self.kaons = PPKaons()
        self.eta = PPEta()
        self.hyperons = PPHyperons()
        self.charm = PPCharm()
        self.bottom = PPBottom()
        self.reinitialize_empty_kernels(dat)
        self.clear_internal_arrays(dat)

    def clear_internal_arrays(mut self, dat: AM3Arrays):
        resize_zero(self.beam, dat.nbins_had)
        resize_zero(self.APP_PRO, dat.nbins_had)
        self.app_density = 0.0
        self.app_on = True
        self.app_set = False
        self.pions.clear_products(dat)
        self.photons.clear_products(dat)
        self.neutrons.clear_products(dat)
        self.kaons.clear_products(dat)
        self.eta.clear_products(dat)
        self.hyperons.clear_products(dat)
        self.charm.clear_products(dat)
        self.bottom.clear_products(dat)

    def clear_eta_products(mut self, dat: AM3Arrays):
        self.eta.clear_products(dat)

    def clear_hyperon_products(mut self, dat: AM3Arrays):
        self.hyperons.clear_products(dat)

    def reinitialize_empty_kernels(mut self, dat: AM3Arrays):
        var nh = dat.nbins_had
        self.sigma_inel_pipm = zeros(nh)
        self.sigma_inel_pi0 = zeros(nh)
        # Without kernels, Calc_PP_PionSrc and Calc_PP_P2Pi02GG add nothing
        # until initialize_kernels, as with the zero kernels of AM3.
        self.pions.free_kernels(dat)
        self.photons.free_kernels()
        self.neutrons.free_kernels(nh)
        self.kaons.free_kernels(nh)
        self.eta.free_kernels(nh)
        self.hyperons.free_kernels(nh)
        self.charm.free_kernels(nh)
        self.bottom.free_kernels(nh)

    def initialize_kernels(
        mut self,
        dat: AM3Arrays,
        EtransGeV: Float64,
        pp_model_charged_pions: Int,
        pp_model_neutral_pions: Int,
        build_neutrons: Bool,
        build_kaons: Bool,
        build_eta: Bool,
        build_hyperons: Bool,
        build_charm: Bool,
        charm_pp_fractions: Bool,
        build_bottom: Bool,
        tables: List[List[Vec]],
    ):
        """`tables` must be the decay tables of the particles of
        at_once_species (at_once_tables of decay/short_lived.mojo)."""
        # The setters take only the models that exist.
        debug_assert(
            pp_model_charged_pions >= 0 and pp_model_charged_pions <= 1,
            "pp_model_charged_pions must be 0 or 1",
        )
        debug_assert(
            pp_model_neutral_pions >= 0 and pp_model_neutral_pions <= 3,
            "pp_model_neutral_pions must be 0 to 3",
        )
        var nh = dat.nbins_had
        for i in range(nh):
            self.sigma_inel_pipm[i] = sigma_inel_Kafexhiu(
                dat.egrid_had[i], MASS_PI
            )
            self.sigma_inel_pi0[i] = sigma_inel_Kafexhiu(
                dat.egrid_had[i], MASS_PI0
            )
        self.pions.build_kernels(
            dat,
            EtransGeV,
            pp_model_charged_pions,
            self.sigma_inel_pipm,
            self.sigma_inel_pi0,
        )
        self.photons.build_kernels(dat, pp_model_neutral_pions)
        self.neutrons.sig_n = zeros(nh)
        self.neutrons.sig_e = zeros(nh)
        if build_neutrons:
            self.neutrons.build_kernels(dat, self.sigma_inel_pipm)
        self.kaons.kappa_K = zeros(nh)
        if build_kaons:
            self.kaons.build_kernels(
                dat,
                pp_model_charged_pions,
                self.sigma_inel_pipm,
                self.nthreads,
            )
        self.eta.sig_kappa_E = zeros(nh)
        self.eta.n_E = zeros(nh)
        self.eta.e_E = zeros(nh)
        if build_eta:
            self.eta.build_kernels(dat, self.sigma_inel_pipm, tables)
        self.hyperons.sig_kappa_Y = zeros(nh)
        self.hyperons.n_Y = zeros(nh)
        self.hyperons.e_Y = zeros(nh)
        if build_hyperons:
            self.hyperons.build_kernels(dat, self.sigma_inel_pipm, tables)
        self.charm.sig_kappa_C = zeros(nh)
        if build_charm:
            self.charm.build_kernels(
                dat, self.sigma_inel_pipm, charm_pp_fractions, self.nthreads
            )
        self.bottom.sig_kappa_B = zeros(nh)
        if build_bottom:
            self.bottom.build_kernels(dat, self.sigma_inel_pipm, self.nthreads)

    @staticmethod
    def at_once_species(build_eta: Bool, build_hyperons: Bool) -> List[Int]:
        """initialize_kernels needs the decay tables of these particles. Each
        comes after those that it decays into."""
        var sp = List[Int]()
        if build_eta:
            sp.append(X_ETA)
        if build_hyperons:
            for y in pp_hyperon_species():
                sp.append(y)
        return sp^

    def add_neutron_loss(self, mut app: Vec, n_p: Float64):
        """The estimate of the highest proton energy counts the protons that
        turn into neutrons as lost."""
        var on = self.app_neutrons if self.app_set else self.neutrons.loss
        if not (on and self.app_on and len(app) == len(self.neutrons.sig_n)):
            return
        var rate = Vec()
        var gain = Vec()
        self.neutrons.rates_into(rate, gain, app, n_p)
        for i in range(len(app)):
            app[i] += gain[i] - rate[i]

    def set_beam(mut self, dat: AM3Arrays):
        """The sources of a step come from the nucleons at its end, as AM3's
        pions come from the protons."""
        copy_into(self.beam, dat.n[P_protons])
        if self.neutrons.active:
            add_scaled(pd(self.beam), pd(dat.n[P_neutrons]), dat.nbins_had)

    def sigma_inel_Kafexhiu(self, Eproton: Float64, mpi: Float64) -> Float64:
        return sigma_inel_Kafexhiu(Eproton, mpi)

    def Calc_PP_ProtonLoss(mut self, rp: RunParams):
        if self.verbose:
            print("computing proton-proton proton-cooling term")
        var app = Vec()
        swap(app, self.APP_PRO)
        self.proton_loss_into(app, rp.pp_target_proton_density)
        swap(app, self.APP_PRO)
        self.app_density = rp.pp_target_proton_density
        self.keep_switches(True)

    def keep_switches(mut self, on: Bool):
        """APP_PRO keeps the switches that computed it. The estimates then take
        the loss at another density with these switches, as they take the
        synchrotron rates of another field (Solver.syn_rates). So the
        estimates lag a switch by one step at every density."""
        self.app_on = on
        self.app_set = True
        self.app_neutrons = self.neutrons.loss
        self.app_kaons = self.kaons.loss
        self.app_eta = self.eta.loss
        self.app_hyperons = self.hyperons.loss
        self.app_charm = self.charm.loss
        self.app_bottom = self.bottom.loss

    def proton_loss_into(self, mut dst: Vec, n_p: Float64, kept: Bool = False):
        var k = kept and self.app_set
        var kaons = self.app_kaons if k else self.kaons.loss
        var eta = self.app_eta if k else self.eta.loss
        var hyperons = self.app_hyperons if k else self.hyperons.loss
        var charm = self.app_charm if k else self.charm.loss
        var bottom = self.app_bottom if k else self.bottom.loss
        var nh = len(self.pions.kappa_prot_pipm)
        resize_zero(dst, nh)
        var f = -n_p * C_LIGHT
        for i in range(nh):
            dst[i] = f * (
                2.0 * (self.pions.kappa_prot_pipm[i] * self.sigma_inel_pipm[i])
                + self.pions.kappa_prot_pi0[i] * self.sigma_inel_pi0[i]
            )
        if kaons and len(self.kaons.kappa_K) == nh:
            for i in range(nh):
                dst[i] += f * self.kaons.kappa_K[i] * self.sigma_inel_pipm[i]
        if eta and len(self.eta.sig_kappa_E) == nh:
            for i in range(nh):
                dst[i] += f * self.eta.sig_kappa_E[i]
        if hyperons and len(self.hyperons.sig_kappa_Y) == nh:
            for i in range(nh):
                dst[i] += f * self.hyperons.sig_kappa_Y[i]
        if charm and len(self.charm.sig_kappa_C) == nh:
            for i in range(nh):
                dst[i] += f * self.charm.sig_kappa_C[i]
        if bottom and len(self.bottom.sig_kappa_B) == nh:
            for i in range(nh):
                dst[i] += f * self.bottom.sig_kappa_B[i]

    def Calc_PP_NeutronSrc(mut self, rp: RunParams, dat: AM3Arrays):
        """The call comes after Calc_PP_ProtonLoss, whose loss the method
        splits."""
        self.neutrons.sources(rp, dat, self.APP_PRO)

    def Calc_PP_PionSrc(
        mut self, rp: RunParams, dat: AM3Arrays, pi0_into_cascade: Bool
    ):
        if self.verbose:
            print("computing proton-proton pion-generation term")
        self.pions.sources(rp, dat, self.beam, pi0_into_cascade)

    def Calc_PP_P2Pi02GG(mut self, rp: RunParams, dat: AM3Arrays):
        if self.verbose:
            print("computing proton-proton direct pi0->gamma+gamma term")
        self.photons.sources(rp, dat, self.beam)

    def Calc_PP_KaonSrc(mut self, rp: RunParams, dat: AM3Arrays):
        self.kaons.sources(rp, dat, self.beam)

    def Calc_PP_EtaSrc(mut self, rp: RunParams, dat: AM3Arrays):
        self.eta.sources(rp, dat, self.beam)

    def Calc_PP_HyperonSrc(mut self, rp: RunParams, dat: AM3Arrays):
        self.hyperons.sources(rp, dat, self.beam)

    def Calc_PP_CharmSrc(mut self, rp: RunParams, dat: AM3Arrays, h: Int):
        self.charm.source(rp, dat, self.beam, h)

    def Calc_PP_BottomSrc(mut self, rp: RunParams, dat: AM3Arrays):
        self.bottom.sources(rp, dat, self.beam)
