"""The pions and the nucleons of photo-hadronic interactions, in the model of
Hümmer et al. (2010).

The module follows AM3's PhotoPion.cc."""

from am3_mojo.model.arrays import AM3Arrays
from am3_mojo.model.particles import P_neutrons, P_protons
from am3_mojo.physics.proton_gamma.common import (
    PGResponses,
    PGSources,
    PGSum,
    PG_PIONS,
    StepResponse,
)
from am3_mojo.physics.proton_gamma.pion_tables import (
    IT1Bout,
    IT1Er,
    IT1G,
    IT1MnNTR,
    IT1MnPRO,
    IT1MnPi0,
    IT1MnPim,
    IT1MnPip,
    IT1MpNTR,
    IT1MpPRO,
    IT1MpPi0,
    IT1MpPim,
    IT1MpPip,
    IT1kai,
    IT1kaiPN,
    IT2Em,
    IT2Ex,
    IT2MnNTR,
    IT2MnPRO,
    IT2MnPi0,
    IT2MnPim,
    IT2MnPip,
    IT2MpNTR,
    IT2MpPRO,
    IT2MpPi0,
    IT2MpPim,
    IT2MpPip,
    IT2kai,
    IT2kaiPN,
    IT3Em,
    IT3Ex,
    IT3MnNTR,
    IT3MnPRO,
    IT3MnPi0,
    IT3MnPim,
    IT3MnPip,
    IT3MpNTR,
    IT3MpPRO,
    IT3MpPi0,
    IT3MpPim,
    IT3MpPip,
    IT3kai,
    IT3kaiPN,
    IT3sig,
)
from am3_mojo.utils.buffers import (
    Vec,
    pd,
    resize_zero,
    sum_into,
    zeros,
)
from am3_mojo.utils.diagonals import DiagonalKernel
from am3_mojo.utils.libm import c_log, c_log10

comptime N_PION_CHANNELS = 28 + 9 + 14

comptime PG_PI0 = 0
comptime PG_PIP = 1
comptime PG_PIM = 2
comptime PG_PRO = 0
comptime PG_NTR = 1


@inline(.always)
def pg_Theta(x: Float64) -> Float64:
    return 1.0 if x >= 0.0 else 0.0


@inline(.always)
def pg_fres(it: Int, y: Float64) -> Float64:
    return pg_Theta(2.0 * y - IT1Er(it)) / (2.0 * y * y)


def pg_fmult(it: Int, y: Float64) -> Float64:
    if y < 0.5 * IT3Em(it):
        return 0.0
    elif y < 0.5 * IT3Ex(it) and y >= 0.5 * IT3Em(it):
        return 1.0 - IT3Em(it) * IT3Em(it) / (4.0 * y * y)
    return (IT3Ex(it) * IT3Ex(it) - IT3Em(it) * IT3Em(it)) / (4.0 * y * y)


def pg_Idir(it: Int, z: Float64) -> Float64:
    var x = c_log10(0.5 * z)
    if it < 3:
        if z < 0.17:
            return 0.0
        elif z >= 0.17 and z < 0.96:
            return (
                35.95
                + 84.08 * x
                + 110.76 * x * x
                + 102.73 * x * x * x
                + 40.47 * x * x * x * x
            )
        return (
            30.20
            + 40.55 * x
            + 2.031 * x * x
            - 0.3879 * x * x * x
            + 0.02504 * x * x * x * x
        )
    if z < 0.4:
        return 0.0
    return -3.4083 + 16.2864 / z + 40.7160 * c_log(z)


def pg_fdir(it: Int, y: Float64) -> Float64:
    if y < 0.5 * IT2Em(it):
        return 0.0
    elif y < 0.5 * IT2Ex(it) and y >= 0.5 * IT2Em(it):
        return (pg_Idir(it, 2.0 * y) - pg_Idir(it, IT2Em(it))) / (2.0 * y * y)
    return (pg_Idir(it, IT2Ex(it)) - pg_Idir(it, IT2Em(it))) / (2.0 * y * y)


struct PGPionChannel(Copyable, Movable, StepResponse):
    """A channel is a row of the tables 3 to 6 of Hümmer et al. The rows are the
    resonances (0 to 27), direct production (28 to 36) and the multi-pion types
    M1 to M7, two rows for each type (37 to 50).

    A row without nucleons holds further pions of an interaction that another
    row counts."""

    var c: Int
    var chi: Float64
    var chi_n: Float64
    var mp: Array[Float64, 3]
    var mn: Array[Float64, 3]
    var np: Array[Float64, 2]
    var nn: Array[Float64, 2]

    def __init__(out self, c: Int):
        self.c = c
        if c < 28:
            self.chi = IT1kai(c)
            self.chi_n = IT1kaiPN(c)
            self.mp = [IT1MpPi0(c), IT1MpPip(c), IT1MpPim(c)]
            self.mn = [IT1MnPi0(c), IT1MnPip(c), IT1MnPim(c)]
            self.np = [IT1MpPRO(c), IT1MpNTR(c)]
            self.nn = [IT1MnPRO(c), IT1MnNTR(c)]
        elif c < 37:
            var it = c - 28
            self.chi = IT2kai(it)
            self.chi_n = IT2kaiPN(it)
            self.mp = [IT2MpPi0(it), IT2MpPip(it), IT2MpPim(it)]
            self.mn = [IT2MnPi0(it), IT2MnPip(it), IT2MnPim(it)]
            self.np = [IT2MpPRO(it), IT2MpNTR(it)]
            self.nn = [IT2MnPRO(it), IT2MnNTR(it)]
        else:
            var it = c - 37
            self.chi = IT3kai(it)
            self.chi_n = IT3kaiPN(it)
            self.mp = [IT3MpPi0(it), IT3MpPip(it), IT3MpPim(it)]
            self.mn = [IT3MnPi0(it), IT3MnPip(it), IT3MnPim(it)]
            self.np = [IT3MpPRO(it), IT3MpNTR(it)]
            self.nn = [IT3MnPRO(it), IT3MnNTR(it)]

    def mtype(self) -> Int:
        return (self.c - 37) // 2 if self.c >= 37 else -1

    def makes_nucleon(self) -> Bool:
        return self.np[0] + self.np[1] > 0.0

    def f(self, y: Float64) -> Float64:
        var c = self.c
        if c < 28:
            return IT1Er(c) * IT1Bout(c) * IT1G(c) * pg_fres(c, y)
        elif c < 37:
            return pg_fdir(c - 28, y)
        return IT3sig(c - 37) * pg_fmult(c - 37, y)


def _type_pion_energy(t: Int) -> Tuple[Float64, Float64]:
    """The pion cuts need this E_pi (PGKaons.set_pion_cuts)."""
    var e_pi_p = 0.0
    var e_pi_n = 0.0
    for it in range(2 * t, 2 * t + 2):
        e_pi_p += IT3kai(it) * (IT3MpPi0(it) + IT3MpPip(it) + IT3MpPim(it))
        e_pi_n += IT3kai(it) * (IT3MnPi0(it) + IT3MnPip(it) + IT3MnPim(it))
    return (e_pi_p, e_pi_n)


def _charge_cuts(
    t: Int, nucleon: Int, cut: Float64, q: Float64
) -> Array[Float64, 3]:
    """With these cuts, the interaction keeps its energy and its charge, as
    AM3's types do."""
    var n_p = 0.0
    var n_m = 0.0
    var e_p = 0.0
    var e_m = 0.0
    for it in range(2 * t, 2 * t + 2):
        var m_p = IT3MpPip(it) if nucleon == 0 else IT3MnPip(it)
        var m_m = IT3MpPim(it) if nucleon == 0 else IT3MnPim(it)
        n_p += m_p
        n_m += m_m
        e_p += IT3kai(it) * m_p
        e_m += IT3kai(it) * m_m
    var dq = (q - cut * (n_p - n_m)) / (e_p * n_m + e_m * n_p)
    var cuts: Array[Float64, 3] = [cut, cut + dq * e_m, cut - dq * e_p]
    return cuts^


struct PGPions(Copyable, Movable):
    var QPG_PROGen: Vec
    var QPG_NTRGen: Vec
    var afPG_PRO: Vec
    var qpi0: Vec
    var qpip: Vec
    var qpim: Vec
    var afPG_Rad: Vec
    var channels: List[PGPionChannel]
    var responses: List[PGSum]
    var loss: PGSum
    var KER_FPGara: DiagonalKernel[3]
    var nucleons: PGSources
    var pions: PGSources
    var w_in: Vec

    def __init__(out self):
        self.QPG_PROGen = Vec()
        self.QPG_NTRGen = Vec()
        self.afPG_PRO = Vec()
        self.qpi0 = Vec()
        self.qpip = Vec()
        self.qpim = Vec()
        self.afPG_Rad = Vec()
        self.channels = List[PGPionChannel]()
        for c in range(N_PION_CHANNELS):
            self.channels.append(PGPionChannel(c))
        self.responses = List[PGSum]()
        self.loss = PGSum()
        self.KER_FPGara = DiagonalKernel[3]()
        self.nucleons = PGSources()
        self.pions = PGSources()
        self.w_in = Vec()

    def clear_products(mut self, dat: AM3Arrays):
        resize_zero(self.QPG_PROGen, dat.nbins_had)
        resize_zero(self.QPG_NTRGen, dat.nbins_had)
        resize_zero(self.afPG_PRO, dat.nbins_had)
        resize_zero(self.qpi0, dat.nbins_had)
        resize_zero(self.qpip, dat.nbins_had)
        resize_zero(self.qpim, dat.nbins_had)
        resize_zero(self.afPG_Rad, dat.nbins_pho)

    def free_kernels(mut self):
        self.responses = List[PGSum]()
        self.loss = PGSum()
        self.KER_FPGara = DiagonalKernel[3]()

    def build_kernels(mut self, dat: AM3Arrays, mut resp: PGResponses):
        """free_kernels must run first."""
        var t = zeros(resp.nh + resp.nc - 1)
        for c in range(N_PION_CHANNELS):
            var h = resp.table(dat, self.channels[c])
            self.responses.append(resp.add(h, PG_PIONS))
            if self.channels[c].makes_nucleon():
                for k in range(len(h)):
                    t[k] += h[k]
                ref r = self.responses[c]
                for k in range(len(r.w)):
                    self.loss.add(r.col[k], r.w[k])
        self.loss.place(resp.stride)
        self.KER_FPGara = DiagonalKernel[3](resp.nc, resp.nh, t^, dat.dlnE)

    def set_nucleons(mut self, dat: AM3Arrays):
        self.nucleons = PGSources(2, dat)
        for c in range(len(self.responses)):
            ref ch = self.channels[c]
            self.nucleons.add_pair(
                PG_PRO,
                PG_NTR,
                self.responses[c],
                ch.chi_n,
                ch.np[PG_PRO],
                ch.nn[PG_PRO],
                ch.np[PG_NTR],
                ch.nn[PG_NTR],
            )

    def add_pions(mut self, c: Int):
        ref ch = self.channels[c]
        ref r = self.responses[c]
        self.pions.add(PG_PI0, r, ch.chi, ch.mp[PG_PI0], ch.mn[PG_PI0])
        self.pions.add_pair(
            PG_PIP,
            PG_PIM,
            r,
            ch.chi,
            ch.mp[PG_PIP],
            ch.mn[PG_PIP],
            ch.mp[PG_PIM],
            ch.mn[PG_PIM],
        )

    def nucleon_loss(mut self, resp: PGResponses):
        resp.rate(self.loss, self.afPG_PRO)

    def photon_loss(mut self, dat: AM3Arrays):
        """The photons above the target photons of the grid lose nothing."""
        resize_zero(self.afPG_Rad, dat.nbins_pho)
        resize_zero(self.w_in, dat.nbins_had)
        sum_into(self.w_in, pd(dat.n[P_protons]), pd(dat.n[P_neutrons]))
        self.KER_FPGara.apply(pd(self.w_in), 1.0, pd(self.afPG_Rad))

    def reinjection(mut self, dat: AM3Arrays, resp: PGResponses):
        self.nucleons.calculate(
            dat, resp, pd(self.QPG_PROGen), pd(self.QPG_NTRGen)
        )

    def rad(mut self, dat: AM3Arrays, resp: PGResponses):
        self.pions.calculate(
            dat, resp, pd(self.qpi0), pd(self.qpip), pd(self.qpim)
        )
