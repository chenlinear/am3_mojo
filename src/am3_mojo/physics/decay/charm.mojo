"""The decays of the charm hadrons D+-, D0, anti-D0, Ds+- and Lambda_c+-
(tests/literature_checks/charm/README.md, "Decays").

The modes (charm_decay_modes) are from PDG 2026. They are every mode above
0.5 %, every exclusive semileptonic mode above 0.1 % and the leptonic modes of
D+ and Ds+."""

from std.math import floor
from am3_mojo.model.arrays import AM3Arrays
from am3_mojo.model.decay_particles import (
    CP_GAM,
    N_CPROD,
    X_EP,
    X_ETA,
    X_ETAP,
    X_F0,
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
    X_NUT,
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
    X_TAUP,
    X_XI0,
    X_XIM,
    charm_product_conjugate,
    charm_product_grid,
)
from am3_mojo.model.particles import (
    CD0,
    CD0B,
    CDM,
    CDP,
    CDSM,
    CDSP,
    CLC,
    CLCB,
    N_CHARM,
    N_CHARM_ORIGINS,
    charm_lifetime,
    charm_mass,
)
from am3_mojo.physics.decay.common import _fraction_grid
from am3_mojo.physics.decay.network import (
    XMode,
    XRules,
    _resolve,
    x_bl3,
    x_pl3,
    x_ps,
    x_two,
    x_vl3,
)
from am3_mojo.physics.decay.products import DecayProducts, decay_rates
from am3_mojo.physics.decay.short_lived import (
    _short_lived_order,
    short_lived_tables,
    tau_decay_modes,
)
from am3_mojo.utils.buffers import FPtr, Vec, pd
from am3_mojo.utils.constants import (
    MASS_D,
    MASS_D0_STAR,
    MASS_D1,
    MASS_DS,
    MASS_DS0_STAR,
    MASS_DS1,
    MASS_DS_STAR,
    MASS_D_STAR,
)
from am3_mojo.utils.libm import c_log
from am3_mojo.utils.parallel import parallel_tasks


# ------------------------------------------------------------------------------
# decay modes (PDG 2026)
# ------------------------------------------------------------------------------
def _sl_pp(
    mut t: List[XMode],
    be: Float64,
    bmu: Float64,
    h: Int,
    cs: Bool,
    alpha: Float64,
):
    var mp = MASS_DS_STAR if cs else MASS_D_STAR
    var m0 = MASS_DS0_STAR if cs else MASS_D0_STAR
    t.append(x_pl3(be, h, X_EP, X_NUE, mp, alpha, m0))
    t.append(x_pl3(bmu, h, X_MUP, X_NUM, mp, alpha, m0))


def _sl_pv(
    mut t: List[XMode],
    be: Float64,
    bmu: Float64,
    v: Int,
    cs: Bool,
    rV: Float64,
    r2: Float64,
):
    var mV = MASS_DS_STAR if cs else MASS_D_STAR
    var mA = MASS_DS1 if cs else MASS_D1
    var m0 = MASS_DS if cs else MASS_D
    t.append(x_vl3(be, v, X_EP, X_NUE, rV, r2, mV, mA, m0))
    t.append(x_vl3(bmu, v, X_MUP, X_NUM, rV, r2, mV, mA, m0))


def _sl_ps(
    mut t: List[XMode],
    be: Float64,
    bmu: Float64,
    var hadrons: List[Int],
):
    """The l+ has the helicity of V-A (P0 = 1). The mu+ of these modes then
    have the mean polarization 0.93 in D+ and D0 decays. Those of the
    three-body modes have 0.955."""
    if be > 0.0:
        var pe = hadrons.copy()
        pe.append(X_EP)
        pe.append(X_NUE)
        var me = x_ps(be, pe^)
        me.P0 = 1.0
        t.append(me^)
    if bmu > 0.0:
        var pm = hadrons^
        pm.append(X_MUP)
        pm.append(X_NUM)
        var mm = x_ps(bmu, pm^)
        mm.P0 = 1.0
        t.append(mm^)


def _scaled(var t: List[XMode], s: Float64) -> List[XMode]:
    for k in range(len(t)):
        t[k].br *= s
    return t^


def charm_decay_modes(s: Int) -> List[XMode]:
    """The modes of D+, D0, Ds+ and Lambda_c+ are from PDG 2026
    (tests/literature_checks/charm/README.md, "Decays"). The comments give the
    PDG names of the modes.

    The semileptonic modes are every exclusive mode above 0.1 % that does not
    overlap another mode. The alpha of the modified pole is from BESIII 2015.
    r_V = V(0)/A1(0) and r_2 = A2(0)/A1(0) are from PDG 2026, the SEMILEPTONIC
    FORM FACTORS of the listing of the parent. The comment above each mode
    cites them. The code takes the mu modes that PDG does not list
    (Ds+ -> K0, K*0, f0) equal to the e modes. Lambda_c+ -> n l+ nu (not in
    PDG 2026) is from Meinel (2018, eqs. 20-21). The code scales the modes so
    that the e+ modes add up to the inclusive e+ rate of PDG.

    The hadronic modes are every mode above 0.5 %. Their values leave out the
    parts of their final states that come from the eta, eta', omega or phi of
    another listed mode. A K0S x 2 counts as a K0 or anti-K0 (two K0S x 4)."""
    var sl = List[XMode]()
    var lep = List[XMode]()
    var had = List[XMode]()
    var incl: Float64
    if s == CDP:
        _sl_pp(sl, 0.0881, 0.0868, X_K0, True, 0.309)  # G17, G18
        # r_V = 1.47 +- 0.04 (p. 66), r_2 = 0.786 +- 0.018 (p. 67), OUR AVERAGE
        _sl_pv(sl, 0.0540, 0.0526, X_KST0B, True, 1.47, 0.786)  # G29, G36
        _sl_ps(sl, 0.00228, 0.0019, [X_KM, X_PIP])  # G25, G35
        _sl_ps(sl, 0.001206, 0.00128, [X_K0, X_PI0])  # 2 G20, 2 G31
        _sl_pp(sl, 0.00372, 0.00350, X_PI0, False, 0.279)  # G44, G45
        _sl_pp(sl, 0.00111, 0.00104, X_ETA, False, 0.0)  # G46, G47
        # D+,D0 -> rho e+ nu_e: r_V = 1.53 +- 0.08, r_2 = 0.82 +- 0.05 (p. 66),
        # OUR AVERAGE
        _sl_pv(sl, 0.00187, 0.00164, X_RHO0, False, 1.53, 0.82)  # G50, G53
        _sl_ps(sl, 0.00062, 0.00072, [X_PIP, X_PIM])  # G49, G52 (f0(500))
        # r_V = 1.24 +- 0.09 +- 0.06, r_2 = 1.06 +- 0.15 +- 0.05 (p. 65,
        # ABLIKIM 15W)
        _sl_pv(sl, 0.00169, 0.00177, X_OMEGA, False, 1.24, 1.06)  # G54, G55
        _sl_ps(sl, 0.00123, 0.00109, [X_KM, X_PIP, X_PI0])  # G37, G40 (K1)
        lep.append(x_two(0.000402, X_MUP, X_NUM, P0=-1.0))  # G15
        lep.append(x_two(0.00099, X_TAUP, X_NUT, P0=-1.0))  # G16
        incl = 0.1607  # G1
    elif s == CD0:
        _sl_pp(sl, 0.03537, 0.03418, X_KM, True, 0.309)  # G20, G21
        # r_V = 1.45 +- 0.04, r_2 = 0.720 +- 0.033 (p. 129), OUR AVERAGE
        _sl_pv(sl, 0.0216, 0.0201, X_KSTM, True, 1.45, 0.720)  # G22, G23
        _sl_ps(sl, 0.00085, 0.00075, [X_K0, X_PIM])  # G26, G30
        _sl_ps(sl, 0.0, 0.000409, [X_KM, X_PI0])  # G28 (mu only)
        _sl_pp(sl, 0.00291, 0.00267, X_PIM, False, 0.279)  # G39, G40
        # These are the D+,D0 -> rho e+ nu_e averages of the D+- listing
        # (p. 66). The D0 listing refers to them.
        _sl_pv(sl, 0.00146, 0.00135, X_RHOM, False, 1.53, 0.82)  # G42, G43
        incl = 0.0649  # G5
    elif s == CDSP:
        # r_V = 1.76 +- 0.07 (p. 60), r_2 = 0.83 +- 0.08 (p. 59), OUR AVERAGE
        _sl_pv(sl, 0.0234, 0.0224, X_PHI, True, 1.76, 0.83)  # G26, G29
        _sl_pp(sl, 0.0227, 0.0224, X_ETA, True, 0.0)  # G30, G32
        _sl_pp(sl, 0.0081, 0.0080, X_ETAP, True, 0.0)  # G31, G33
        _sl_pp(sl, 0.00288, 0.00288, X_K0, False, 0.0)  # G35
        # r_V = 1.67 +- 0.34 +- 0.16, r_2 = 0.77 +- 0.28 +- 0.07 (p. 62,
        # ABLIKIM 19D)
        _sl_pv(sl, 0.00205, 0.00205, X_KST0, False, 1.67, 0.77)  # G36
        _sl_pp(sl, 0.00243, 0.00243, X_F0, True, 0.0)  # G39 + G40
        lep.append(x_two(0.00537, X_MUP, X_NUM, P0=-1.0))  # G21
        lep.append(x_two(0.0539, X_TAUP, X_NUT, P0=-1.0))  # G22
        incl = 0.0633  # G1
    else:
        sl.append(x_bl3(0.0356, X_LAM, X_EP, X_NUE, 0))  # G109
        sl.append(x_bl3(0.0348, X_LAM, X_MUP, X_NUM, 0))  # G115
        sl.append(x_bl3(0.00410, X_N, X_EP, X_NUE, 1))  # Meinel 2018
        sl.append(x_bl3(0.00400, X_N, X_MUP, X_NUM, 1))
        incl = 0.0406  # G116
    if s == CDP:
        had.append(x_ps(0.03108, [X_K0, X_PIP]))  # G66, K0S x 2
        had.append(x_ps(0.0931, [X_KM, X_PIP, X_PIP]))  # G68
        had.append(x_ps(0.1462, [X_K0, X_PIP, X_PI0]))  # G78, K0S x 2
        had.append(x_ps(0.0142, [X_K0, X_PIP, X_OMEGA]))  # G88, K0S x 2
        had.append(x_ps(0.0254, [X_K0, X_PIP, X_ETA]))  # G89, K0S x 2
        had.append(x_ps(0.0635, [X_KM, X_PIP, X_PIP, X_PI0]))  # G93
        had.append(
            x_ps(0.061383, [X_K0, X_PIP, X_PIP, X_PIM])
        )  # G107, remainder
        had.append(x_ps(0.0578, [X_K0, X_PIP, X_PI0, X_PI0]))  # G108, K0S x 2
        had.append(x_ps(0.0057, [X_KM, X_PIP, X_PIP, X_PIP, X_PIM]))  # G117
        had.append(
            x_ps(0.012087, [X_K0, X_PIP, X_PIP, X_PIM, X_PI0])
        )  # G124, remainder
        had.append(
            x_ps(0.0027298, [X_K0, X_PIP, X_PI0, X_PI0, X_PI0])
        )  # G125, remainder
        had.append(
            x_ps(0.010812, [X_PIP, X_PIP, X_PIM, X_PI0])
        )  # G147, remainder
        had.append(x_ps(0.0107, [X_PIP, X_PIP, X_PIM, X_PI0, X_PI0]))  # G150
        had.append(x_ps(0.00604, [X_K0, X_KP]))  # G170, K0S x 2
        had.append(x_ps(0.01014, [X_K0, X_KP, X_PI0]))  # G172, K0S x 2
        had.append(x_ps(0.0067543, [X_KP, X_KM, X_PIP]))  # G177, remainder
        had.append(x_ps(0.0057, [X_PHI, X_PIP]))  # G185
        had.append(x_ps(0.00662, [X_KP, X_KM, X_PIP, X_PI0]))  # G186
        had.append(x_ps(0.01188, [X_K0, X_K0, X_PIP]))  # G187, K0S K0S x 4
        had.append(
            x_ps(0.00536, [X_K0, X_K0, X_PIP, X_PI0])
        )  # G190, K0S K0S x 4
        had.append(x_ps(0.01016, [X_KP, X_K0, X_K0]))  # G128, K0S K0S x 4
    elif s == CD0:
        had.append(x_ps(0.03936, [X_KM, X_PIP]))  # G47
        had.append(x_ps(0.02478, [X_K0, X_PI0]))  # G48, K0S x 2
        had.append(x_ps(0.05646, [X_K0, X_PIP, X_PIM]))  # G53, remainder
        had.append(x_ps(0.144, [X_KM, X_PIP, X_PI0]))  # G68
        had.append(x_ps(0.0182, [X_K0, X_PI0, X_PI0]))  # G77, K0S x 2
        had.append(
            x_ps(0.011892, [X_K0, X_PI0, X_PI0, X_PI0])
        )  # G86, remainder
        had.append(
            x_ps(0.081481, [X_KM, X_PIP, X_PIP, X_PIM])
        )  # G87, remainder
        had.append(x_ps(0.08039, [X_K0, X_PIP, X_PIM, X_PI0]))  # G98, remainder
        had.append(x_ps(0.0886, [X_KM, X_PIP, X_PI0, X_PI0]))  # G101
        had.append(
            x_ps(0.0033787, [X_KM, X_PIP, X_PI0, X_PI0, X_PI0])
        )  # G102, remainder
        had.append(
            x_ps(0.005586, [X_K0, X_PIP, X_PIM, X_PI0, X_PI0])
        )  # G103, remainder
        had.append(
            x_ps(0.0084334, [X_KM, X_PIP, X_PIP, X_PIM, X_PI0])
        )  # G104, remainder
        had.append(x_ps(0.0339, [X_KM, X_PIP, X_OMEGA]))  # G107
        had.append(x_ps(0.017, [X_K0, X_PI0, X_OMEGA]))  # G109, K0S x 2
        had.append(x_ps(0.0202, [X_K0, X_ETA, X_PI0]))  # G110, K0S x 2
        had.append(x_ps(0.0188, [X_KM, X_PIP, X_ETA]))  # G113
        had.append(x_ps(0.0056, [X_K0, X_PIP, X_PIM, X_ETA]))  # G118, K0S x 2
        had.append(
            x_ps(0.0054, [X_K0, X_PIP, X_PIP, X_PIM, X_PIM])
        )  # G120, K0S x 2
        had.append(x_ps(0.01016, [X_K0, X_ETA]))  # G128, K0S x 2
        had.append(x_ps(0.0222, [X_K0, X_OMEGA]))  # G129, K0S x 2
        had.append(x_ps(0.01898, [X_K0, X_ETAP]))  # G130, K0S x 2
        had.append(x_ps(0.00643, [X_KM, X_PIP, X_ETAP]))  # G133
        had.append(x_ps(0.00504, [X_K0, X_ETAP, X_PI0]))  # G134, K0S x 2
        had.append(x_ps(0.00486, [X_K0, X_KP, X_KM]))  # G136, remainder
        had.append(x_ps(0.0082236, [X_K0, X_PHI]))  # G141, derived
        had.append(x_ps(0.0149, [X_PIP, X_PIM, X_PI0]))  # G153
        had.append(x_ps(0.00715, [X_PIP, X_PIP, X_PIM, X_PIM]))  # G171
        had.append(x_ps(0.01002, [X_PIP, X_PIM, X_PI0, X_PI0]))  # G212
        had.append(x_ps(0.0068, [X_K0, X_KM, X_PIP]))  # G268, K0S x 2
    elif s == CDSP:
        had.append(x_ps(0.0295, [X_KP, X_K0]))  # G51
        had.append(x_ps(0.031955, [X_KP, X_KM, X_PIP]))  # G52, remainder
        had.append(x_ps(0.045, [X_PHI, X_PIP]))  # G53
        had.append(x_ps(0.02942, [X_KP, X_K0, X_PI0]))  # G65, K0S x 2
        had.append(x_ps(0.01812, [X_K0, X_K0, X_PIP]))  # G46, derived
        had.append(x_ps(0.049, [X_PHI, X_RHOP]))  # G73, resonant
        had.append(x_ps(0.018218, [X_KP, X_KM, X_PIP, X_PI0]))  # G74, remainder
        had.append(
            x_ps(0.0063133, [X_K0, X_KM, X_PIP, X_PIP])
        )  # G82, remainder
        had.append(x_ps(0.01868, [X_KP, X_K0, X_PIP, X_PIM]))  # G89, K0S x 2
        had.append(x_ps(0.0564, [X_KSTP, X_KST0B]))  # G84, resonant
        had.append(
            x_ps(0.0005379, [X_KP, X_KM, X_PIP, X_PIP, X_PIM])
        )  # G90, remainder
        had.append(x_ps(0.0121, [X_PHI, X_PIP, X_PIP, X_PIM]))  # G91
        had.append(x_ps(0.0109, [X_PIP, X_PIP, X_PIM]))  # G99
        had.append(x_ps(0.0052, [X_PIP, X_PI0, X_PI0]))  # G110
        had.append(
            x_ps(0.013214, [X_PIP, X_PIP, X_PIM, X_PI0])
        )  # G117, remainder
        had.append(x_ps(0.01686, [X_ETA, X_PIP]))  # G116
        had.append(
            x_ps(0.0077552, [X_PIP, X_PIP, X_PIP, X_PIM, X_PIM])
        )  # G129, remainder
        had.append(
            x_ps(0.011699, [X_PIP, X_PIP, X_PIM, X_PI0, X_PI0])
        )  # G130, remainder
        had.append(x_ps(0.091, [X_ETA, X_PIP, X_PI0]))  # G140
        had.append(x_ps(0.028, [X_OMEGA, X_PIP, X_PI0]))  # G143
        had.append(x_ps(0.0308, [X_ETA, X_PIP, X_PIP, X_PIM]))  # G144
        had.append(
            x_ps(0.021995, [X_PIP, X_PIP, X_PIP, X_PIM, X_PIM, X_PI0])
        )  # G152, remainder
        had.append(x_ps(0.016, [X_OMEGA, X_PIP, X_PIP, X_PIM]))  # G153
        had.append(x_ps(0.0395, [X_ETAP, X_PIP]))  # G154
        had.append(x_ps(0.0054, [X_OMEGA, X_ETA, X_PIP]))  # G156
        had.append(x_ps(0.0614, [X_ETAP, X_PIP, X_PI0]))  # G158
        had.append(x_ps(0.00623, [X_KP, X_PIP, X_PIM]))  # G165
        had.append(x_ps(0.01018, [X_K0, X_PIP, X_PI0]))  # G176, K0S x 2
        had.append(x_ps(0.0056, [X_K0, X_PIP, X_PIP, X_PIM]))  # G182, K0S x 2
        had.append(x_ps(0.0097, [X_KP, X_PIP, X_PIM, X_PI0]))  # G183
    else:
        had.append(x_ps(0.0326, [X_P, X_K0]))  # G1, K0S x 2
        had.append(x_ps(0.0637, [X_P, X_KM, X_PIP]))  # G3
        had.append(x_ps(0.0424, [X_P, X_K0, X_PI0]))  # G17, K0S x 2
        had.append(x_ps(0.0372, [X_N, X_K0, X_PIP]))  # G19, K0S x 2
        had.append(x_ps(0.017, [X_N, X_K0, X_PIP, X_PI0]))  # G21, K0S x 2
        had.append(x_ps(0.019, [X_N, X_KM, X_PIP, X_PIP]))  # G22
        had.append(x_ps(0.009, [X_P, X_K0, X_ETA]))  # G23
        had.append(x_ps(0.0326, [X_P, X_K0, X_PIP, X_PIM]))  # G24, K0S x 2
        had.append(x_ps(0.0454, [X_P, X_KM, X_PIP, X_PI0]))  # G26
        had.append(x_ps(0.01, [X_P, X_KM, X_PIP, X_PI0, X_PI0]))  # G31
        had.append(x_ps(0.0064, [X_N, X_PIP, X_PI0]))  # G40
        had.append(x_ps(0.0132, [X_LAM, X_PIP]))  # G50
        had.append(x_ps(0.0716, [X_LAM, X_PIP, X_PI0]))  # G52
        had.append(
            x_ps(0.036671, [X_LAM, X_PIP, X_PIP, X_PIM])
        )  # G56, remainder
        had.append(
            x_ps(0.0052002, [X_LAM, X_PIP, X_PIP, X_PIM, X_PI0])
        )  # G62, remainder
        had.append(x_ps(0.015, [X_LAM, X_PIP, X_OMEGA]))  # G63
        had.append(x_ps(0.0192, [X_LAM, X_PIP, X_ETA]))  # G65
        had.append(x_ps(0.0059, [X_LAM, X_KP, X_K0]))  # G69
        had.append(x_ps(0.0129, [X_SIG0, X_PIP]))  # G71
        had.append(x_ps(0.0076, [X_SIG0, X_PIP, X_ETA]))  # G72
        had.append(x_ps(0.0127, [X_SIGP, X_PI0]))  # G73
        had.append(x_ps(0.045437, [X_SIGP, X_PIP, X_PIM]))  # G76, remainder
        had.append(x_ps(0.0187, [X_SIGM, X_PIP, X_PIP]))  # G78
        had.append(x_ps(0.036, [X_SIG0, X_PIP, X_PI0]))  # G79
        had.append(x_ps(0.0157, [X_SIGP, X_PI0, X_PI0]))  # G80
        had.append(x_ps(0.0113, [X_SIG0, X_PIP, X_PIP, X_PIM]))  # G81
        had.append(x_ps(0.0172, [X_SIGP, X_OMEGA]))  # G82
        had.append(x_ps(0.021, [X_SIGM, X_PIP, X_PIP, X_PI0]))  # G83
        had.append(x_ps(0.0055, [X_XI0, X_KP]))  # G90
        had.append(x_ps(0.0063, [X_XIM, X_KP, X_PIP]))  # G91
        had.append(x_ps(0.0078, [X_XI0, X_KP, X_PI0]))  # G92
        had.append(x_ps(0.0074, [X_XI0, X_K0, X_PIP]))  # G93, K0S x 2
    var se = 0.0
    for k in range(len(sl)):
        if sl[k].prod[len(sl[k].prod) - 2] == X_EP:
            se += sl[k].br
    var t = _scaled(sl^, incl / se)
    var b_sl = 0.0
    for k in range(len(t)):
        b_sl += t[k].br
    var b_lep = 0.0
    for k in range(len(lep)):
        b_lep += lep[k].br
        t.append(lep[k].copy())
    var b_had = 0.0
    for k in range(len(had)):
        b_had += had[k].br
    var h = _scaled(had^, (1.0 - b_sl - b_lep) / b_had)
    for k in range(len(h)):
        t.append(h[k].copy())
    return t^


struct CDecInitJob(Movable):
    """The job owns the inputs of the tasks, so that they live until the tasks
    end."""

    var tau: List[XMode]
    var F: List[List[Vec]]
    var xc: Vec
    var gl: XRules
    var dlnE: Float64
    var K: Int
    var parents: List[Int]
    var T: List[List[Vec]]

    def __init__(
        out self,
        var tau: List[XMode],
        var F: List[List[Vec]],
        var xc: Vec,
        var gl: XRules,
        dlnE: Float64,
        K: Int,
    ):
        self.tau = tau^
        self.F = F^
        self.xc = xc^
        self.gl = gl^
        self.dlnE = dlnE
        self.K = K
        self.parents = [CDP, CD0, CDSP, CLC]
        self.T = List[List[Vec]](length=len(self.parents), fill=List[Vec]())


def cdec_init_work(job: Pointer[CDecInitJob, MutUntrackedOrigin], q: Int):
    """Task q resolves parent q alone, so the tables are bitwise the same on
    any number of threads."""
    ref J = job[]
    var s = J.parents[q]
    J.T[q] = _resolve(
        charm_mass(s), charm_decay_modes(s), J.tau, J.F, J.xc, J.dlnE, J.K, J.gl
    )


def charm_decay_tables(dlnE: Float64, K: Int, nthreads: Int = 1) -> List[Vec]:
    var F = short_lived_tables(dlnE, K, _short_lived_order())
    var job = CDecInitJob(
        tau_decay_modes(), F^, _fraction_grid(dlnE, K), XRules(), dlnE, K
    )
    parallel_tasks[cdec_init_work](job, len(job.parents), nthreads)
    var tabs = List[Vec]()
    for _ in range(N_CHARM * N_CPROD):
        tabs.append(Vec())
    for q in range(len(job.parents)):
        var s = job.parents[q]
        ref T = job.T[q]
        for p in range(N_CPROD):
            tabs[(s + 1) * N_CPROD + charm_product_conjugate(p)] = T[p].copy()
            tabs[s * N_CPROD + p] = T[p].copy()
    return tabs^


struct CharmDecay(Copyable, Movable):
    var verbose: Bool
    var sums: DecayProducts
    var nthreads: Int
    var built_nh: Int

    def __init__(out self, verbose: Bool):
        self.verbose = verbose
        self.sums = DecayProducts(
            N_CPROD,
            [CDM, CDP, CD0B, CD0, CDSM, CDSP, CLCB, CLC],
            N_CHARM_ORIGINS,
        )
        self.nthreads = 1
        self.built_nh = -1

    def free_kernels(mut self):
        self.sums.free()
        self.built_nh = -1

    def ready(self, dat: AM3Arrays) -> Bool:
        return self.built_nh == dat.nbins_had

    @staticmethod
    def _rows(dat: AM3Arrays, p: Int) -> Int:
        var g = charm_product_grid(p)
        if g == 0:
            return dat.nbins_had
        if g == 1:
            return dat.nbins_lep_hadgrid
        return dat.nbins_nu if g == 2 else dat.nbins_pho_hadgrid

    @staticmethod
    def _energy(dat: AM3Arrays, p: Int, i: Int) -> Float64:
        var g = charm_product_grid(p)
        if g == 0:
            return dat.egrid_had[i]
        if g == 1:
            return dat.egrid_had_leptons[i]
        return dat.egrid_nu[i] if g == 2 else dat.egrid_had_photons[i]

    def initialize_kernels(mut self, dat: AM3Arrays):
        var nh = dat.nbins_had
        # The grids are logarithmic with step dlnE, so E_i / E_j = x_k with
        # integer k. K is the k of the lowest x on the hadron, lepton and
        # neutrino grids. The series of the tables give the photons below it
        # (DecaySeries).
        var K = 0
        for p in range(CP_GAM):
            var x = CharmDecay._energy(dat, p, 0) / dat.egrid_had[nh - 1]
            K = max(K, Int(floor(-c_log(x) / dat.dlnE + 0.5)))
        var T = charm_decay_tables(dat.dlnE, K, self.nthreads)
        self.sums.build[
            CharmDecay._rows, CharmDecay._energy, charm_product_conjugate
        ](dat, T, decay_rates[charm_mass, charm_lifetime](dat, N_CHARM))
        self.built_nh = nh

    def Calc_CtoX(
        mut self,
        dat: AM3Arrays,
        base: List[Int],
        on: List[Bool],
        res: List[FPtr],
    ):
        """The origin o has the parents base[o] + s, and its products follow
        those of the origin before in res. One call for all origins lets the
        threads share them.

        With the table T of a product, the sum over the grid counts
        dlnE sum_k T(x_k) products per decay. They carry the share
        dlnE sum_k x_k T(x_k) of the energy of the parent. The tables hold
        the exact number and energy of the products, so the source keeps
        both."""
        if self.verbose:
            print("computing charm decay terms")
        if not self.ready(dat):
            return
        for o in range(self.sums.n_origins):
            var n = List[FPtr](capacity=N_CHARM)
            if o < len(on) and on[o]:
                for s in range(N_CHARM):
                    n.append(pd(dat.n[base[o] + s]))
            self.sums.set_parents(o, n)
        self.sums.calculate(res, self.nthreads)
