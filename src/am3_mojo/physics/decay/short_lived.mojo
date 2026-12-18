"""The particles that decay at once: the eta, the hyperons and the other
short-lived products of the charm decays.

The file has no switch of its own, because the switches of the processes that
make these particles control it."""

from am3_mojo.model.arrays import AM3Arrays
from am3_mojo.model.decay_particles import (
    DecayBranch,
    N_CPROD,
    N_X,
    X_A1P,
    X_EM,
    X_EP,
    X_ETA,
    X_ETAP,
    X_F0,
    X_GAM,
    X_K0,
    X_KM,
    X_KP,
    X_KST0,
    X_KST0B,
    X_KSTM,
    X_KSTP,
    X_LAM,
    X_MUP,
    X_N,
    X_NUE,
    X_NUM,
    X_NUTB,
    X_OMEGA,
    X_P,
    X_PHI,
    X_PI0,
    X_PIM,
    X_PIP,
    X_RHO0,
    X_RHOM,
    X_RHOP,
    X_SIG0,
    X_SIGM,
    X_SIGP,
    X_XI0,
    X_XIM,
    x_mass,
)
from am3_mojo.physics.decay.common import _fraction_grid
from am3_mojo.physics.decay.network import (
    XMode,
    XRules,
    _resolve,
    x_michel,
    x_ps,
    x_two,
)
from am3_mojo.utils.buffers import Vec, zeros
from am3_mojo.utils.constants import MASS_A1, MASS_RHO, MASS_TAU


def _short_lived_order() -> List[Int]:
    """Each particle must come after the particles that it decays into."""
    var o: List[Int] = [
        X_ETA,
        X_RHOP,
        X_RHO0,
        X_RHOM,
        X_KSTP,
        X_KSTM,
        X_KST0,
        X_KST0B,
        X_F0,
        X_OMEGA,
        X_PHI,
        X_ETAP,
        X_A1P,
        X_LAM,
        X_SIGP,
        X_SIG0,
        X_SIGM,
        X_XI0,
        X_XIM,
    ]
    return o^


# ------------------------------------------------------------------------------
# decay modes (PDG 2026)
# ------------------------------------------------------------------------------
def _renormalised(var t: List[XMode]) -> List[XMode]:
    var s = 0.0
    for k in range(len(t)):
        s += t[k].br
    for k in range(len(t)):
        t[k].br /= s
    return t^


def tau_decay_modes() -> List[XMode]:
    """The list holds the eleven tau+ modes above 0.5 % of PDG 2026 (charge
    conjugates of its tau- modes). The code renormalizes them to their sum
    (97.045 %)."""
    var mt2 = MASS_TAU * MASS_TAU
    var mr2 = MASS_RHO * MASS_RHO
    var ma2 = MASS_A1 * MASS_A1
    var a_rho = -(mt2 - 2.0 * mr2) / (mt2 + 2.0 * mr2)
    var a_a1 = -(mt2 - 2.0 * ma2) / (mt2 + 2.0 * ma2)
    var t = List[XMode]()
    t.append(x_michel(0.1737, X_MUP, X_NUM, X_NUTB))  # G3
    t.append(x_michel(0.1785, X_EP, X_NUE, X_NUTB))  # G5
    t.append(x_two(0.1082, X_PIP, X_NUTB, a0=-1.0))  # G9
    t.append(x_two(0.00697, X_KP, X_NUTB, a0=-1.0))  # G10
    t.append(x_two(0.2549, X_RHOP, X_NUTB, a0=a_rho))  # G14
    t.append(x_two(0.0926 + 0.0899, X_A1P, X_NUTB, a0=a_a1))  # G20, G70
    t.append(x_ps(0.0104, [X_PIP, X_PI0, X_PI0, X_PI0, X_NUTB]))  # G27
    t.append(x_ps(0.00838, [X_PIP, X_K0, X_NUTB]))  # G36
    t.append(x_ps(0.0274, [X_PIP, X_PIP, X_PIM, X_PI0, X_NUTB]))  # G78
    t.append(x_ps(0.0195, [X_PIP, X_OMEGA, X_NUTB]))  # G178
    return _renormalised(t^)


def short_lived_modes(x: Int) -> List[XMode]:
    """The list holds every mode of 0.5 % and above of PDG 2026. The rho
    decays into pi pi only, which PDG gives as about 100 %, and the "neutrals"
    of the omega are not a final state. PDG gives no charge split of the K*
    and f0(980) decays into K pi and pi pi. There, isospin gives 2/3 and 1/3,
    and the larger share goes to the final states with charged pions. The a1+
    decays as in the two three-pion modes of the tau."""
    var t = List[XMode]()
    if x == X_ETA:
        t.append(x_two(0.3936, X_GAM, X_GAM))
        t.append(x_ps(0.3256, [X_PI0, X_PI0, X_PI0]))
        t.append(x_ps(0.2302, [X_PIP, X_PIM, X_PI0]))
        t.append(x_ps(0.0428, [X_PIP, X_PIM, X_GAM]))
        t.append(x_ps(0.00696, [X_EP, X_EM, X_GAM]))
    elif x == X_ETAP:
        t.append(x_ps(0.425, [X_PIP, X_PIM, X_ETA]))
        t.append(x_two(0.2948, X_RHO0, X_GAM))
        t.append(x_ps(0.224, [X_PI0, X_PI0, X_ETA]))
        t.append(x_two(0.0252, X_OMEGA, X_GAM))
        t.append(x_two(0.02307, X_GAM, X_GAM))
    elif x == X_OMEGA:
        t.append(x_ps(0.892, [X_PIP, X_PIM, X_PI0]))
        t.append(x_two(0.0833, X_PI0, X_GAM))
        t.append(x_two(0.0153, X_PIP, X_PIM))
    elif x == X_PHI:
        t.append(x_two(0.501, X_KP, X_KM))
        t.append(x_two(0.336, X_K0, X_K0))
        t.append(x_ps(0.147, [X_PIP, X_PIM, X_PI0]))
        t.append(x_two(0.01306, X_ETA, X_GAM))
    elif x == X_RHOP:
        t.append(x_two(1.0, X_PIP, X_PI0))
    elif x == X_RHO0:
        t.append(x_two(1.0, X_PIP, X_PIM))
    elif x == X_RHOM:
        t.append(x_two(1.0, X_PIM, X_PI0))
    elif x == X_KSTP:
        t.append(x_two(2.0 / 3.0, X_K0, X_PIP))
        t.append(x_two(1.0 / 3.0, X_KP, X_PI0))
    elif x == X_KSTM:
        t.append(x_two(2.0 / 3.0, X_K0, X_PIM))
        t.append(x_two(1.0 / 3.0, X_KM, X_PI0))
    elif x == X_KST0:
        t.append(x_two(2.0 / 3.0, X_KP, X_PIM))
        t.append(x_two(1.0 / 3.0, X_K0, X_PI0))
    elif x == X_KST0B:
        t.append(x_two(2.0 / 3.0, X_KM, X_PIP))
        t.append(x_two(1.0 / 3.0, X_K0, X_PI0))
    elif x == X_F0:
        t.append(x_two(2.0 / 3.0, X_PIP, X_PIM))
        t.append(x_two(1.0 / 3.0, X_PI0, X_PI0))
    elif x == X_A1P:
        t.append(x_ps(0.0926, [X_PIP, X_PI0, X_PI0]))
        t.append(x_ps(0.0899, [X_PIP, X_PIP, X_PIM]))
    elif x == X_LAM:
        t.append(x_two(0.641, X_P, X_PIM))
        t.append(x_two(0.359, X_N, X_PI0))
    elif x == X_SIGP:
        t.append(x_two(0.5147, X_P, X_PI0))
        t.append(x_two(0.4843, X_N, X_PIP))
    elif x == X_SIG0:
        t.append(x_two(1.0, X_LAM, X_GAM))
        t.append(x_ps(0.005, [X_LAM, X_EP, X_EM]))
    elif x == X_SIGM:
        t.append(x_two(0.99848, X_N, X_PIM))
    elif x == X_XI0:
        t.append(x_two(0.99517, X_LAM, X_PI0))
    elif x == X_XIM:
        t.append(x_two(0.99887, X_LAM, X_PIM))
    return _renormalised(t^)


def short_lived_tables(
    dlnE: Float64, K: Int, which: List[Int]
) -> List[List[Vec]]:
    """Each x of `which` must come after the particles that it decays into (as
    in _short_lived_order)."""
    var gl = XRules()
    var xc = _fraction_grid(dlnE, K)
    var tau = tau_decay_modes()
    var F = List[List[Vec]]()
    for _ in range(N_X):
        var z = List[Vec]()
        for _ in range(N_CPROD):
            z.append(zeros(K + 1))
        F.append(z^)
    for x in which:
        var t = _resolve(
            x_mass(x), short_lived_modes(x), tau, F, xc, dlnE, K, gl
        )
        F[x] = t^
    return F^


def short_lived_branches(which: List[Int]) -> List[List[DecayBranch]]:
    var r = List[List[DecayBranch]]()
    for x in which:
        var modes = short_lived_modes(x)
        var b = List[DecayBranch]()
        for k in range(len(modes)):
            b.append(DecayBranch(modes[k].br, modes[k].prod))
        r.append(b^)
    return r^


def at_once_tables(dat: AM3Arrays, which: List[Int]) -> List[List[Vec]]:
    """The lowest x of a product on its grid is that of a photon in bin 0 from a
    hadron in the top hadron bin. The tables have one point more, because the
    last point of a table lacks the share of the cell below it."""
    if len(which) == 0:
        return List[List[Vec]]()
    var K = dat.nbins_had + dat.ind_min_energy_pho_hadgrid
    return short_lived_tables(dat.dlnE, K, which)
