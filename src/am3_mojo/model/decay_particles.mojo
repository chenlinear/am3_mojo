"""The decay code (physics/decay/), the production processes
(physics/proton_gamma/, physics/proton_proton/) and the manager
(simulation/manager.mojo) share the ids of the decay products.

These ids are in model/ because a module of physics/ imports no physics
module outside its own folder. So a production process cannot import X_*,
at_once_product or DecayBranch out of physics/decay/. PR_* and CP_* stay
beside them, because they are the ids of the coefficient blocks of the
manager."""

from am3_mojo.model.particles import IN_HYPERONS
from am3_mojo.utils.constants import (
    MASS_A1,
    MASS_D,
    MASS_D0,
    MASS_DS,
    MASS_E,
    MASS_ETA,
    MASS_ETAP,
    MASS_F0,
    MASS_K,
    MASS_K0,
    MASS_KSTAR,
    MASS_KSTAR0,
    MASS_LAMBDA,
    MASS_LC,
    MASS_MU,
    MASS_N,
    MASS_OMEGA,
    MASS_P,
    MASS_PHI,
    MASS_PI,
    MASS_PI0,
    MASS_RHO,
    MASS_RHO0,
    MASS_SIGMA0,
    MASS_SIGMA_MINUS,
    MASS_SIGMA_PLUS,
    MASS_TAU,
    MASS_XI0,
    MASS_XI_MINUS,
)

comptime PR_PIP = 0
comptime PR_PIM = 1
comptime PR_PI0 = 2
comptime PR_MUPL = 3
comptime PR_MUPR = 4
comptime PR_MUML = 5
comptime PR_MUMR = 6
comptime PR_EM = 7
comptime PR_EP = 8
comptime PR_NUE = 9
comptime PR_NUEB = 10
comptime PR_NUM = 11
comptime PR_NUMB = 12
comptime N_KPROD = 13


@inline(.always)
def kaon_product_grid(p: Int) -> Int:
    if p <= PR_MUMR:
        return 0
    return 1 if p <= PR_EP else 2


@inline(.always)
def kaon_product_conjugate(p: Int) -> Int:
    """Under CP, a mu+ of helicity L becomes a mu- of helicity R."""
    var cc: Array[Int, N_KPROD] = [
        PR_PIM,
        PR_PIP,
        PR_PI0,
        PR_MUMR,
        PR_MUML,
        PR_MUPR,
        PR_MUPL,
        PR_EP,
        PR_EM,
        PR_NUEB,
        PR_NUE,
        PR_NUMB,
        PR_NUM,
    ]
    return cc[p]


# The products of the decay network (the charm decays and the decays at once)
# are in the order of the coefficient blocks of simulation/coeff_ids.mojo.
comptime CP_PIP = 0
comptime CP_PIM = 1
comptime CP_PI0 = 2
comptime CP_MUPL = 3
comptime CP_MUPR = 4
comptime CP_MUML = 5
comptime CP_MUMR = 6
comptime CP_KP = 7
comptime CP_KM = 8
comptime CP_KS = 9
comptime CP_KL = 10
comptime CP_P = 11
comptime CP_N = 12
comptime CP_EM = 13
comptime CP_EP = 14
comptime CP_NUE = 15
comptime CP_NUEB = 16
comptime CP_NUM = 17
comptime CP_NUMB = 18
comptime CP_NUT = 19
comptime CP_NUTB = 20
comptime CP_GAM = 21
comptime N_CPROD = 22


@inline(.always)
def charm_product_grid(p: Int) -> Int:
    if p <= CP_N:
        return 0
    if p <= CP_EP:
        return 1
    return 2 if p <= CP_NUTB else 3


@inline(.always)
def charm_product_conjugate(p: Int) -> Int:
    """In the CP-conjugate decay, a mu+ of helicity L becomes a mu- of helicity
    R, and antinucleons count as nucleons."""
    var cc: Array[Int, N_CPROD] = [
        CP_PIM,
        CP_PIP,
        CP_PI0,
        CP_MUMR,
        CP_MUML,
        CP_MUPR,
        CP_MUPL,
        CP_KM,
        CP_KP,
        CP_KS,
        CP_KL,
        CP_P,
        CP_N,
        CP_EP,
        CP_EM,
        CP_NUEB,
        CP_NUE,
        CP_NUMB,
        CP_NUM,
        CP_NUTB,
        CP_NUT,
        CP_GAM,
    ]
    return cc[p]


comptime N_AT_ONCE_PROD = 4


def at_once_product(q: Int) -> Int:
    var cp: Array[Int, N_AT_ONCE_PROD] = [CP_PIP, CP_PIM, CP_PI0, CP_GAM]
    return cp[q]


comptime X_PIP = 0
comptime X_PIM = 1
comptime X_PI0 = 2
comptime X_MUP = 3
comptime X_MUM = 4
comptime X_KP = 5
comptime X_KM = 6
comptime X_K0 = 7
comptime X_P = 8
comptime X_N = 9
comptime X_EP = 10
comptime X_EM = 11
comptime X_NUE = 12
comptime X_NUEB = 13
comptime X_NUM = 14
comptime X_NUMB = 15
comptime X_NUT = 16
comptime X_NUTB = 17
comptime X_GAM = 18
comptime N_XFIN = 19
comptime X_TAUP = 19
comptime X_ETA = 20
comptime X_ETAP = 21
comptime X_OMEGA = 22
comptime X_PHI = 23
comptime X_RHOP = 24
comptime X_RHO0 = 25
comptime X_RHOM = 26
comptime X_KSTP = 27
comptime X_KSTM = 28
comptime X_KST0 = 29
comptime X_KST0B = 30
comptime X_F0 = 31
comptime X_A1P = 32
comptime X_LAM = 33
comptime X_SIGP = 34
comptime X_SIG0 = 35
comptime X_SIGM = 36
comptime X_XI0 = 37
comptime X_XIM = 38
comptime X_TAU0 = 39
# The charm hadrons of the bottom decays (physics/decay/bottom.mojo) are in the
# order of the charm species of model/particles.mojo: X_CHARM + s is the
# species s.
comptime X_CHARM = 40
comptime N_X = 48
comptime N_BPROD = N_CPROD + 8


def x_mass(x: Int) -> Float64:
    var m: Array[Float64, N_X] = [
        MASS_PI,
        MASS_PI,
        MASS_PI0,
        MASS_MU,
        MASS_MU,
        MASS_K,
        MASS_K,
        MASS_K0,
        MASS_P,
        MASS_N,
        MASS_E,
        MASS_E,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        MASS_TAU,
        MASS_ETA,
        MASS_ETAP,
        MASS_OMEGA,
        MASS_PHI,
        MASS_RHO,
        MASS_RHO0,
        MASS_RHO,
        MASS_KSTAR,
        MASS_KSTAR,
        MASS_KSTAR0,
        MASS_KSTAR0,
        MASS_F0,
        MASS_A1,
        MASS_LAMBDA,
        MASS_SIGMA_PLUS,
        MASS_SIGMA0,
        MASS_SIGMA_MINUS,
        MASS_XI0,
        MASS_XI_MINUS,
        MASS_TAU,
        MASS_D,
        MASS_D,
        MASS_D0,
        MASS_D0,
        MASS_DS,
        MASS_DS,
        MASS_LC,
        MASS_LC,
    ]
    return m[x]


@inline(.always)
def in_hyperon(x: Int) -> Int:
    """The place of the hyperon x in Injection.inj_at_once. Its antiparticle
    follows it."""
    return IN_HYPERONS + 2 * (x - X_LAM)


struct DecayBranch(Copyable, Movable):
    """The manager hands these decay modes from physics/decay/ to the production
    processes, which do not import the decay code."""

    var br: Float64
    var prod: List[Int]

    def __init__(out self, br: Float64, prod: List[Int]):
        self.br = br
        self.prod = prod.copy()
