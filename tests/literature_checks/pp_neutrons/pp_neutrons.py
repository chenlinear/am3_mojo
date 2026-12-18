"""Derivation checks of the page on the neutrons from pp collisions,
tests/literature_checks/pp_neutrons/README.md, against its sources:
  - Anticic et al. (2009, arXiv:0904.2708, NA49): the definition of x_F
    (eq. 2), the numbers of the protons, antiprotons and neutrons (Tables 9
    and 11, and eq. 11), the pairs of baryons (Table 10), and the sentences on
    their energy dependence, TeX source and PDF.
  - Anticic et al. (2010, arXiv:1004.1889, NA49): the mean numbers of the
    charged particles (Table 6, eqs. 16 and 20), TeX source and PDF.
  - Particle Data Group, C. Patrignani et al. (2016, Chin. Phys. C 40, 100001),
    Sec. 51, pp. 8 and 9: the fits of the total cross sections, PDF.
The leading hyperons and their decays come from the page on hyperons, and the
spectra of the kaons from the page on kaons. The masses are the code's
(src/am3_mojo/utils/constants.mojo).

tests/unit/test_added_processes.py takes from here the measured neutrons
(proton_neutrons), and the line and its largest momentum (density, p_max). It
also takes the number and the energy of the neutrons (neutron_number,
energy_share).

Run from the repository root:
  .venv/bin/python tests/literature_checks/common/run.py pp_neutrons
"""

import functools, re

import numpy as np
import sympy as sp
from sympy.physics.quantum.cg import CG

import gamma_gamma_hadrons as GGH
import hyperon_production as HYP
import kaon_production as KP
import latex
import mojo_constants
from verify import (
    Entry,
    Result,
    absent,
    derivation,
    exact,
    in_pdf,
    in_source,
    rounds_to,
)

PAGE = "pp_neutrons"
L = latex.page(PAGE)
NA49_P = "arXiv-0904.2708v1.tar.gz"
NA49_P_PDF = "arXiv-0904.2708v1_Anticic-et-al-2009-NA49.pdf"
NA49_K = "arXiv-1004.1889v1.tar.gz"
NA49_K_PDF = "arXiv-1004.1889v1_Anticic-et-al-2010-NA49.pdf"
# Both PDF files have two pages before the page 1.
FIRST = -1
MOJO = "proton_proton/neutrons.mojo"
PAIRS_HEAD = (
    r"| Pair | $\bar{\mathrm p}\mathrm n$ | $\bar{\mathrm p}\mathrm p$ | "
    r"$\bar{\mathrm n}\mathrm n$ | $\bar{\mathrm n}\mathrm p$ |"
)
POINTS_HEAD = "| $x_F$ | 0.1 | 0.2 | 0.3 | 0.4 | 0.5 | 0.6 | 0.75 | 0.9 |"
SHARE_HEAD = "| $E_p$ [GeV] | 2 | 5 | 10 | 100 | 1000 |"

# common/inventory.py reads the equations of this module from this list.
INVENTORY = [
    Entry(
        "ppn.x_F",
        r"x_F = \frac{p_L}{\sqrt{s}/2}",
        "transcribed",
        "Anticic et al. 2009, eq. 2, p. 1",
        NA49_P,
        file=PAGE,
    ),
    Entry(
        "ppn.pair_numbers",
        PAIRS_HEAD,
        "transcribed",
        "Anticic et al. 2009, Table 10, p. 56",
        NA49_P,
        file=PAGE,
    ),
    Entry(
        "ppn.pairs",
        r"\frac{\mathrm n_\mathrm{pair}}{\bar{\mathrm p}} = \frac{0.5 + 1}",
        "derived",
        "the numbers of ppn.pair_numbers",
        NA49_P,
        file=PAGE,
    ),
    Entry(
        "ppn.hyperons",
        r"\frac{dn}{dx} = \frac{N_Y}{z}\thinspace F",
        "derived",
        "the leading hyperons and their decays of the page hyperons (hyp.F, "
        "hyp.products), with the same share of the energy for all neutrons",
        file=PAGE,
    ),
    Entry(
        "ppn.points",
        POINTS_HEAD,
        "derived",
        "Anticic et al. 2009, Table 11, p. 57, and Table 9, p. 50, with "
        "ppn.pairs and ppn.hyperons",
        NA49_P,
        file=PAGE,
    ),
    Entry(
        "ppn.fit",
        r"\frac{dn}{dx_F} = A - Bx_F",
        "model",
        "am3_mojo: the least-squares line through ppn.points "
        f"({MOJO} pp_neutron_density)",
        file=PAGE,
    ),
    Entry(
        "ppn.number",
        r"f_n = \int_0^1\frac{dn}{dx_F}\thinspace dx_F = A - \frac{B}{2}",
        "derived",
        "the integral of ppn.fit",
        file=PAGE,
    ),
    Entry(
        "ppn.baryon",
        r"\nu_p + \nu_n + \nu_Y = 0.948",
        "derived",
        "the protons and antiprotons of Anticic et al. 2009, p. 55, the "
        "neutrons of ppn.points and the hyperons of the page hyperons",
        NA49_P,
        file=PAGE,
    ),
    Entry(
        "ppn.charge",
        r"\nu_n = \frac{1}{2}\left[\frac{2}{3}\bar{\mathrm p}",
        "derived",
        "the baryon number less the charge number, with Anticic et al. 2010, "
        "pp. 42 to 44",
        NA49_K,
        file=PAGE,
    ),
    Entry(
        "ppn.scaling",
        "am3_mojo takes the same line at all energies of the beam proton.",
        "model",
        "am3_mojo: Feynman scaling, with the limits of Anticic et al. 2009, "
        "pp. 42, 49 and 62",
        NA49_P,
        file=PAGE,
    ),
    Entry(
        "ppn.resonance",
        r"\frac{1}{2}\left(\frac{3}{4} + \frac{1}{4}\cdot\frac{1}{3}\right)",
        "derived",
        "the isospin of pp -> N Delta and of Delta+ -> n pi+",
        file=PAGE,
    ),
    Entry(
        "ppn.p_max",
        r"p_{\max} = \left\lbrace\frac{\left[s - (m_p + m_\pi + m_n)^2",
        "derived",
        "the kinematics of a neutron and a system of the mass m_p + m_pi "
        f"({MOJO} pp_neutron_p_max)",
        file=PAGE,
    ),
    Entry(
        "ppn.energy",
        r"E_n = m_n\cosh(y^\ast + y_\mathrm{cm})",
        "derived",
        f"the Lorentz boost along the beam ({MOJO} _fill_neutron_column)",
        file=PAGE,
    ),
    Entry(
        "ppn.share",
        r"\epsilon_n(E_p) = \int_0^1\frac{E_n}{E_p}\thinspace\frac{dn}{dx_F}",
        "derived",
        "the mean of ppn.energy over ppn.fit",
        file=PAGE,
    ),
    Entry(
        "ppn.projectiles",
        "So am3_mojo turns neutrons into protons with the same line",
        "model",
        "am3_mojo: isospin symmetry, with the total cross sections of PDG "
        "2016, Sec. 51, p. 9, and Anticic et al. 2009, p. 64",
        "PDF " + GGH.REVIEW,
        file=PAGE,
    ),
    Entry(
        "ppn.balance",
        r"\Gamma\kappa E = \Gamma\left(f_n - \epsilon_n\right)E + LE",
        "derived",
        "the energy of the nucleons before and after a collision",
        file=PAGE,
    ),
    Entry(
        "ppn.loss",
        r"L = \Gamma\left[\kappa - (f_n - \epsilon_n)\right]",
        "derived",
        f"ppn.balance solved for L ({MOJO} PPNeutrons.rates_into)",
        file=PAGE,
    ),
    Entry(
        "ppn.grid",
        r"E_iQ_n(E_i) = n_H\sum_jK_{ij}\thinspace E_jN_p(E_j)",
        "model",
        "am3_mojo: the two points around each neutron share it "
        f"({MOJO} PPNeutrons.build_kernels)",
        file=PAGE,
    ),
    Entry(
        "ppn.sums",
        r"\sum_iK_{ij} = c\thinspace\sigma_\mathrm{inel}(E_j)\thinspace f_n",
        "derived",
        "the sums of the hat functions of ppn.grid",
        file=PAGE,
    ),
    Entry(
        "ppn.x_F_of_V",
        r"x_F = aV - \frac{b}{V}",
        "derived",
        "the sinh of ppn.energy, with V = exp(y* + y_cm)",
        file=PAGE,
    ),
    Entry(
        "ppn.terms",
        r"\frac{dn}{dx_F}\thinspace\frac{dx_F}{dV} = Aa - Ba^2V",
        "derived",
        "ppn.fit times the derivative of ppn.x_F_of_V "
        f"({MOJO} PPNeutrons._build_neutron_factors)",
        file=PAGE,
    ),
]
# The check of an entry also covers these relations of its display lines.
# common/inventory.py tests that each pin occurs exactly once in the page.
ALSO = {
    "ppn.fit": ("A = 0.5104", "B = 0.3018"),
    "ppn.p_max": ("s = 2m_p(m_p + E_p)",),
    "ppn.energy": (
        r"m_n\sinh y^\ast = x_Fp_{\max}",
        r"y_\mathrm{cm} = \frac{1}{2}\ln\frac{E_p + p_p}{m_p}",
    ),
    "ppn.grid": (
        r"K_{ij} = c\thinspace\sigma_\mathrm{inel}(E_j)\int_0^1h_i(E_n)",
    ),
    "ppn.sums": (r"\sum_iK_{ij}\thinspace\frac{E_i}{E_j} = ",),
    "ppn.x_F_of_V": (
        r"a = \frac{m_ne^{-y_\mathrm{cm}}}{2p_{\max}}",
        r"b = \frac{m_ne^{y_\mathrm{cm}}}{2p_{\max}}",
    ),
}

# ------------------------------------------------------------- the sources
P_BEAM = 158.0  # the momentum of the beam of NA49 [GeV/c]
# Anticic et al. 2009, Table 11: x_F, dn/dx_F of the neutrons, its error [%].
TABLE_11 = (
    ("0.1", "0.481", "20.8"),
    ("0.2", "0.407", "14.7"),
    ("0.3", "0.378", "13.2"),
    ("0.4", "0.325", "11.5"),
    ("0.5", "0.325", "12.3"),
    ("0.6", "0.293", "10.2"),
    ("0.75", "0.286", "10.5"),
    ("0.9", "0.215", "27.9"),
)
# Table 9: x_F, the mean p_T^2 of the protons [GeV^2], dn/dx_F of the
# antiprotons. The antiprotons end at x_F = 0.4.
TABLE_9 = (
    ("0.0", "0.3601", "0.1477"),
    ("0.025", "0.3629", "0.1407"),
    ("0.05", "0.3658", "0.1247"),
    ("0.075", "0.3671", "0.1031"),
    ("0.1", "0.3655", "0.08245"),
    ("0.125", "0.3585", "0.06394"),
    ("0.15", "0.3510", "0.04872"),
    ("0.2", "0.3341", "0.02772"),
    ("0.25", "0.3242", "0.01475"),
    ("0.3", "0.3216", "0.007262"),
    ("0.35", "0.3220", "0.003491"),
    ("0.4", "0.3248", "0.001562"),
    ("0.45", "0.3237", ""),
    ("0.5", "0.3108", ""),
    ("0.55", "0.2891", ""),
    ("0.6", "0.2746", ""),
    ("0.65", "0.2645", ""),
    ("0.7", "0.2559", ""),
    ("0.75", "0.2402", ""),
    ("0.8", "0.2195", ""),
    ("0.85", "0.2032", ""),
    ("0.9", "0.1875", ""),
    ("0.95", "0.1859", ""),
)
# Table 10, with its line of the relative yields, and the ratios after it.
TABLE_10 = (
    r"$\overline{\textrm{p}}$n & $\overline{\textrm{p}}$p & "
    r"$\overline{\textrm{n}}$p \\ & & $\overline{\textrm{n}}$n & \\ \hline "
    r"\multirow{2}{25mm}{relative yield} & 0.5 & 1 & 1.5 \\ & & 1 & \\"
)
PAIR_RATIOS = (
    r"\textrm{p}(\textrm{pair produced})/\overline{\textrm{p}} &= 1.66",
    r"\textrm{n}(\textrm{pair produced})/\overline{\textrm{n}} &= 0.60",
    r"\overline{\textrm{n}}/\overline{\textrm{p}} &= 1.66",
)
# The sentences of Anticic et al. 2009 that the page cites, with their pages.
SENTENCES = {
    "no subtraction of the pairs": (
        55,
        "the contribution of pair produced protons has not been subtracted",
        "minus the K0 L and the anti-neutron contribution",
    ),
    "the subtraction of the hyperon decays": (
        16,
        "For neutrons the feed-down correction corresponds to the full "
        "relative yield from",
    ),
    "the kind of the errors": (
        57,
        "It is governed by the systematic uncertainties",
    ),
    "the scaling of the protons": (
        49,
        "within the xF range of 0.1 to 0.3 the scaling of proton densities",
        "from SPS through ISR up to RHIC energies",
    ),
    "the highest energy of this scaling": (
        47,
        "baryonic data [43] from p+p collisions at√s = 200 GeV",
    ),
    "the energy of the photon-proton collisions": (
        59,
        "mean energies of about 130 GeV in the photon-proton cms",
    ),
    "their neutrons": (
        62,
        "In the region 0.45 < xF < 0.7 both yields are equal to within "
        "about 7-8%",
    ),
    "the decrease at large x_F": (
        42,
        "this decrease starts at xF ∼ 0.75 with a few percent depletion and "
        "reaches its maximum at xF ∼ 0.90–0.95 with an almost 40% effect",
        "from √s = 8 to √s = 63 GeV",
    ),
    "the transverse momentum of the neutrons": (
        58,
        "the proton transverse momentum distributions provide a fair "
        "description of the neutron data",
    ),
    "the kind of the other particle": (
        64,
        "independence of target fragmentation on the type of hadronic "
        "projectile used",
        "well established with pion, kaon and baryon beams",
    ),
}
# The mean numbers per collision of both papers: the symbol of the page, the
# text of the PDF, and the page.
NUMBERS_P = {"p": ("1.1623", "1.1623"), "pbar": ("0.0386", "0.03860")}
NUMBERS_K = {
    "pi+": ("3.018", "⟨nπ⟩ 3.018 2.360 5.378", 42),
    "pi-": ("2.360", "⟨nπ⟩ 3.018 2.360 5.378", 42),
    "K+": ("0.2267", "= 0.2267", 42),
    "K-": ("0.1303", "= 0.1303", 42),
    "Sigma+": ("0.054", "= 0.054", 43),
    "Sigma-": ("0.016", "= 0.016", 43),
}
PION_SHIFT = (
    "deviation of the π+ yield by 1.5% accompanied by an upward shift of the "
    "π− yield by the same relative amount",
    44,
)
# PDG 2016, p. 9: P, R_1 and R_2 [mb] of the fits for pp and pn, and the two
# exponents.
PDG_PP = ("34.41", "13.07", "7.394")
PDG_PN = ("34.71", "12.52", "6.66")
PDG_ROWS = (
    "34.41 ± 0.13 13.07 ± 0.17 7.394 ± 0.081 ¯p(p)/p",
    "34.71 ± 0.17 12.52 ± 0.34 6.66 ± 0.15 ¯p(p)/n",
    "η1 = 0.4473 ± 0.0077 η2 = 0.5486 ± 0.0049",
)
PDG_ETA = (0.4473, 0.5486)

# ------------------------------------------------------------- the symbols
x, z, NY, u = sp.symbols("x z N_Y u", positive=True)
A, B, xF, V = sp.symbols("A B x_F V", positive=True)
mp, mn, mpi, s, Ep, pp = sp.symbols("m_p m_n m_pi s E_p p_p", positive=True)
Gam, kap, fn, en, E, Lo = sp.symbols(
    "Gamma kappa f_n epsilon_n E L", positive=True
)
F = sp.Function("F")

C = {
    name: float(value)
    for name, value in mojo_constants.read(
        ("MASS_N", "MASS_P", "MASS_PI")
    ).items()
}


# ------------------------------------------------------------- the page
def rhs(tex, n=1):
    tex = latex.sides(tex)[n].rstrip(".")
    return tex.replace(r"\lbrace", "(").replace(r"\rbrace", ")")


NUMBER = re.compile(r"\d+(?:\.\d+)?(?:/\d+)?")


def printed(anchor, left=None):
    line = L.line(anchor)
    line = line[line.index(anchor) :]
    left = anchor if left is None else left
    return NUMBER.match(line, line.index(left) + len(left)).group(0)


def percent(what, value, text):
    return Result(what, rounds_to(100 * value, text), f"{100 * value:.2f} %")


@functools.cache
def page_line():
    eq = L.display(r"\frac{dn}{dx_F} = A - Bx_F")
    form = L.to_sympy(
        rhs(L.part(eq, r"\frac{dn}{dx_F}")), {"A": A, "B": B, "x_F": xF}
    )
    assert sp.expand(form - (A - B * xF)) == 0, eq
    return tuple(float(rhs(L.part(eq, f"{k} ="))) for k in "AB")


def density(x_F):
    a, b = page_line()
    return a - b * x_F


def neutron_number():
    a, b = page_line()
    return a - b / 2


@functools.cache
def page_p_max():
    eq = L.display(r"p_{\max} = \left\lbrace\frac{\left[s - (m_p")
    tokens = {"m_p": mp, "m_n": mn, r"m_\pi": mpi, "s": s, "E_p": Ep}
    return (
        L.to_sympy(rhs(L.part(eq, r"p_{\max}")), tokens),
        L.to_sympy(rhs(L.part(eq, "s =")), tokens),
    )


def masses(e):
    return e.subs({mp: C["MASS_P"], mn: C["MASS_N"], mpi: C["MASS_PI"]})


@functools.cache
def _p_max():
    form, s_ = page_p_max()
    return sp.lambdify(Ep, masses(form.subs(s, s_)), "numpy")


def p_max(E_p):
    return _p_max()(E_p)


@functools.cache
def page_energy():
    eq = L.display(r"E_n = m_n\cosh(y^\ast + y_\mathrm{cm})")
    ystar, ycm, pm = sp.symbols("ystar y_cm p_max", positive=True)
    tokens = {
        r"y^\ast": ystar,
        r"y_\mathrm{cm}": ycm,
        "m_n": mn,
        "m_p": mp,
        "x_F": xF,
        r"p_{\max}": pm,
        "E_p": Ep,
        "p_p": pp,
    }
    sinh = L.part(eq, r"m_n\sinh y^\ast =")
    assert latex.sides(sinh)[0] == r"m_n\sinh y^\ast", sinh
    return (
        L.to_sympy(rhs(L.part(eq, "E_n =")), tokens),
        L.to_sympy(rhs(sinh), tokens),
        L.to_sympy(rhs(L.part(eq, r"y_\mathrm{cm} =")), tokens),
        (ystar, ycm, pm),
    )


@functools.cache
def _neutron_energy():
    energy, sinh, frame, (ystar, ycm, pm) = page_energy()
    form = energy.subs(ystar, sp.asinh(sinh / mn)).subs(ycm, frame)
    form = form.subs(pp, sp.sqrt(Ep**2 - mp**2))
    # The mass of the neutron is the transverse mass where p_T is not zero.
    form = form.subs(mp, C["MASS_P"])
    return sp.lambdify((xF, Ep, pm, mn), form, "numpy")


def neutron_energy(x_F, E_p, pT2=0.0):
    mT = np.sqrt(C["MASS_N"] ** 2 + pT2)
    return _neutron_energy()(x_F, E_p, p_max(E_p), mT)


NODES, WEIGHTS = np.polynomial.legendre.leggauss(400)
X01, W01 = 0.5 * (NODES + 1.0), 0.5 * WEIGHTS


def energy_share(E_p, pT2=None, side=1):
    """The other side of the collision has negative x_F."""
    t = 0.0 if pT2 is None else pT2(X01)
    e = neutron_energy(side * X01, E_p, t)
    return float((W01 * density(X01) * e).sum() / E_p)


def beam_energy(momentum):
    return float(np.hypot(momentum, C["MASS_P"]))


def cm_energy(E_p):
    return float(np.sqrt(2.0 * C["MASS_P"] * (C["MASS_P"] + E_p)))


# ------------------------------------------------------- the neutrons of NA49
def column(table, i):
    return np.array([float(row[i] or 0) for row in table])


@functools.cache
def hyperon_neutrons():
    number = printed(r"make $N_{Y}$ = ")
    energy = printed(r"energy $\epsilon_Y$ = ")
    return number, energy, float(energy) / float(number)


def leading_hyperons(share):
    """The first part of the F_Y of the page hyperons."""
    c, a, n, _ = HYP.page_params()
    share = np.asarray(share, float)
    inside = (share > 0) & (share < 1)
    v = np.where(inside, share, 0.5)
    return np.where(inside, c * v ** (a - 1) * (1 - v) ** n, 0.0)


@functools.cache
def lab_share():
    """x(x_F) and dx/dx_F of the page hyperons for a neutron of NA49, without
    a momentum across the beam, and with p_L = x_F sqrt(s)/2."""
    form, es, _ = HYP.readme_xlab()
    g, bg = HYP.readme_frame()
    E158 = beam_energy(P_BEAM)
    form = form.subs(HYP.ES_, es).subs({HYP.G_: g, HYP.BG_: bg})
    form = form.subs(
        {
            HYP.PS_: cm_energy(E158) / 2,
            HYP.MT_: C["MASS_N"],
            HYP.S_: cm_energy(E158) ** 2,
            HYP.MP_: C["MASS_P"],
            HYP.PP_: P_BEAM,
            HYP.EP: E158,
        }
    )
    return (
        sp.lambdify(HYP.XF_, form, "numpy"),
        sp.lambdify(HYP.XF_, sp.diff(form, HYP.XF_), "numpy"),
    )


def decay_neutrons(x_F):
    share, slope = lab_share()
    number, _, part = hyperon_neutrons()
    dn_dx = float(number) / part * leading_hyperons(share(x_F) / part)
    return dn_dx * slope(x_F)


def antiprotons():
    """The paper has no antiprotons above x_F = 0.4, so they are zero
    there."""
    known = {row[0]: float(row[2] or 0) for row in TABLE_9}
    return np.array([known[row[0]] for row in TABLE_11])


def proton_neutrons(decays=True):
    x_F, value = column(TABLE_11, 0), column(TABLE_11, 1)
    error = value * column(TABLE_11, 2) / 100
    value = value - antiprotons()
    return x_F, value + (decay_neutrons(x_F) if decays else 0.0), error


def straight_line(x_F, value, error):
    M = np.column_stack([np.ones_like(x_F), -x_F]) / error[:, None]
    cov = np.linalg.inv(M.T @ M)
    par = cov @ M.T @ (value / error)
    return par, cov, float((((M @ par) - value / error) ** 2).sum())


HALF = np.array([1.0, -0.5])  # A - B/2 = HALF @ (A, B)


def line_shares(weight):
    """In the limit of high energies, the energy of a neutron is x_F E_p."""
    count = W01 * density(X01)
    return tuple(
        float((v * weight(X01)).sum() / v.sum()) for v in (count, count * X01)
    )


# ------------------------------------------------------------- the checks
def cited(*names):
    return [
        in_pdf(
            f"{name} (p. {SENTENCES[name][0]})",
            NA49_P_PDF,
            SENTENCES[name][0],
            *SENTENCES[name][1:],
            first=FIRST,
        )
        for name in names
    ]


@derivation("ppn.x_F")
def check_x_F():
    """The page's definition is that of the paper. The page's sqrt(s) is that
    of the beam, and the neutrons of the other side take the energies that the
    page states."""
    W = cm_energy(beam_energy(P_BEAM))
    out = [
        in_source("eq. 2", NA49_P, r"x_F = \frac{p_L}{\sqrt{s}/2}"),
        in_pdf("eq. 2, p. 1", NA49_P_PDF, 1, "xF = pL", first=FIRST),
        Result(
            "sqrt(s) at 158 GeV/c",
            rounds_to(W, printed(r"At 158 GeV/c, $\sqrt{s}$ is ")),
            f"{W:.3f} GeV",
        ),
    ]
    line = "They take 5 % of the beam proton's energy at 10 GeV, "
    for E_p, left in (
        (10.0, "They take "),
        (beam_energy(P_BEAM), "at 10 GeV, "),
    ):
        out.append(
            percent(
                f"the neutrons of the target proton at {E_p:.0f} GeV",
                energy_share(E_p, side=-1),
                printed(line, left),
            )
        )
    return out + cited(
        "no subtraction of the pairs", "the subtraction of the hyperon decays"
    )


def pair_numbers():
    (row,) = L.table(PAIRS_HEAD)
    return dict(
        zip(("pbar n", "pbar p", "nbar n", "nbar p"), map(sp.Rational, row[1:]))
    )


@derivation("ppn.pair_numbers")
def check_pair_numbers():
    """The page's row is that of Table 10. It gives the three ratios that the
    paper prints after the table."""
    r = pair_numbers()
    protons = r["pbar p"] + r["nbar p"]
    neutrons = r["pbar n"] + r["nbar n"]
    anti_p = r["pbar n"] + r["pbar p"]
    anti_n = r["nbar n"] + r["nbar p"]
    ratios = (protons / anti_p, neutrons / anti_n, anti_n / anti_p)
    return [
        in_source("Table 10 and the ratios", NA49_P, TABLE_10, *PAIR_RATIOS),
        in_pdf(
            "Table 10, p. 56",
            NA49_P_PDF,
            56,
            "relative yield 0.5 1 1.5 1",
            first=FIRST,
        ),
        Result(
            "the page's row",
            list(r.values()) == [sp.Rational(1, 2), 1, 1, sp.Rational(3, 2)],
            ", ".join(f"{k} {v}" for k, v in r.items()),
        ),
        # The paper cuts 5/3 to 1.66.
        Result(
            "the ratios of the paper",
            all(
                0 <= float(v) - t < 0.01
                for v, t in zip(ratios, (1.66, 0.60, 1.66))
            ),
            ", ".join(str(v) for v in ratios),
        ),
    ]


@derivation("ppn.pairs")
def check_pairs():
    """The neutrons are in two of the pairs, and the antiprotons in two."""
    r = pair_numbers()
    eq = L.display(
        r"\frac{\mathrm n_\mathrm{pair}}{\bar{\mathrm p}} = \frac{0.5 + 1}"
    )
    value = L.to_sympy(rhs(eq), {})
    ratio = (r["pbar n"] + r["nbar n"]) / (r["pbar n"] + r["pbar p"])
    return [
        exact("neutrons per antiproton", ratio - 1),
        Result(
            "the page's fraction",
            abs(value - 1) < 1e-12 and rhs(eq, 2) == "1",
            f"{float(value):g}",
        ),
    ]


@derivation("ppn.hyperons")
def check_hyperons():
    """With x = z u, the number of neutrons in dx is N_Y times the number of
    hyperons in du, at the same u. So the neutrons have N_Y times the number
    and z N_Y = epsilon_Y times the energy of the hyperons."""
    eq = L.display(r"\frac{dn}{dx} = \frac{N_Y}{z}\thinspace F")
    form = L.to_sympy(rhs(eq), {"N_Y": NY, "z": z, "x": x}, funcs={"F": F})
    count, energy = HYP.per_lambda_sigma0()["n"]
    number, share, part = hyperon_neutrons()
    text = printed(r"the mean share $z = \epsilon_Y/N_Y$ = ")
    return [
        exact("dn = N_Y F(u) du", form.subs(x, z * u) * z - NY * F(u)),
        Result(
            "N_Y and epsilon_Y are those of the page hyperons",
            rounds_to(count, number) and rounds_to(energy, share),
            f"{float(count):.4f} and {float(energy):.4f}",
        ),
        Result(
            "z = epsilon_Y/N_Y",
            rounds_to(part, text) and rounds_to(energy / count, text),
            f"{part:.4f}",
        ),
    ]


def table_9():
    """The cells of a row of Table 9 are x_F, eight numbers of the protons,
    and eight of the antiprotons."""
    tex = latex.tex_source(NA49_P)
    if tex is None:
        return None
    block = latex.between(tex, r"\label{sec:ptint_dist}", r"\label{tab:integr}")
    rows = re.findall(r"^\s*(0\.\d+)\s*&([^\\]*)\\\\", block, re.M)
    out = []
    for name, rest in rows:
        cells = [c.strip() for c in rest.split("&")]
        out.append((name, cells[6], cells[10]))
    return tuple(out)


@derivation("ppn.points")
def check_points():
    """The rows of the page's table are those of the paper's Tables 11 and 9,
    and the neutrons of the hyperon decays follow from ppn.hyperons."""
    rows = {row[0]: row[1:] for row in L.table(POINTS_HEAD)}
    x_F, total, _ = proton_neutrons()
    decays = decay_neutrons(x_F)
    rows_9 = table_9()
    known = {row[0]: row[2] or "0" for row in TABLE_9}
    out = [
        in_source(
            "Table 11",
            NA49_P,
            *(" & ".join(row) + r" \\" for row in TABLE_11),
        ),
        in_pdf(
            "Table 11, p. 57",
            NA49_P_PDF,
            57,
            " ".join(" ".join(row) for row in TABLE_11),
            first=FIRST,
        ),
        absent("Table 9", NA49_P)
        if rows_9 is None
        else Result("Table 9", rows_9 == TABLE_9, f"{len(rows_9)} rows"),
        in_pdf(
            "Table 9, p. 50",
            NA49_P_PDF,
            50,
            "Table 9: pT integrated invariant cross section",
            first=FIRST,
        ),
        Result(
            "the measured neutrons and their errors",
            rows["Measured neutrons"] == [row[1] for row in TABLE_11]
            and rows["Their error [%]"] == [row[2] for row in TABLE_11],
            "the rows of Table 11",
        ),
        Result(
            "the antiprotons",
            all(
                rounds_to(sp.Rational(known[row[0]]), text)
                for row, text in zip(TABLE_11, rows["Antiprotons"], strict=True)
            ),
            ", ".join(known[row[0]] for row in TABLE_11),
        ),
    ]
    for name, values in (
        ("Neutrons of hyperon decays", decays),
        ("Neutrons of the beam proton", total),
    ):
        out.append(
            Result(
                name,
                all(
                    rounds_to(float(v), text)
                    for v, text in zip(values, rows[name], strict=True)
                ),
                ", ".join(f"{v:.4f}" for v in values),
            )
        )
    return out


@derivation("ppn.fit")
def check_fit():
    """The page's A and B are the least-squares line through the last row of
    its table, with the errors of the measured neutrons."""
    (a, b), _, chi2 = straight_line(*proton_neutrons())
    eq = L.display(r"\frac{dn}{dx_F} = A - Bx_F")
    text = printed(r"add up to $\chi^2$ = ")
    page_line()
    return [
        Result(
            "A and B",
            rounds_to(a, rhs(L.part(eq, "A =")))
            and rounds_to(b, rhs(L.part(eq, "B ="))),
            f"{a:.5f} and {b:.5f}",
        ),
        Result("chi^2", rounds_to(chi2, text), f"{chi2:.3f}"),
    ]


@derivation("ppn.number")
def check_number():
    """The integral of the line. The covariance of the fit gives its error for
    independent points. A shift of all points by their errors changes the
    integral by the number that the page states."""
    eq = L.display(
        r"f_n = \int_0^1\frac{dn}{dx_F}\thinspace dx_F = A - \frac{B}{2}"
    )
    form = L.to_sympy(rhs(eq, 2), {"A": A, "B": B})
    x_F, value, error = proton_neutrons()
    _, cov, _ = straight_line(x_F, value, error)
    spread = float(np.sqrt(HALF @ cov @ HALF))
    shift = float(HALF @ straight_line(x_F, error, error)[0])
    line = "If the points err independently, "
    text, common = printed(line, "error of "), printed(line, "changes by ")
    return [
        exact("the integral", sp.integrate(A - B * xF, (xF, 0, 1)) - form),
        Result(
            "f_n",
            rounds_to(neutron_number(), rhs(eq, 3)),
            f"{neutron_number():.5f}",
        ),
        Result("its error", rounds_to(spread, text), f"{spread:.4f}"),
        Result(
            "a common error of the points",
            rounds_to(shift, common),
            f"{shift:.4f}",
        ),
    ] + cited("the kind of the errors")


def leading_number():
    """The integral of leading_hyperons."""
    c, a, n, _ = HYP.page_params()
    return float(c * sp.beta(a, n + 1))


def hyperons_per_lambda():
    return float(sum(sp.Rational(f) for f in HYP.readme_shares().values()))


@functools.cache
def baryon_parts():
    line = "find 1.1623 protons and "
    protons, anti = float(printed(line, "find ")), float(printed(line))
    pairs = sp.Rational(printed(line, "The pairs hold "))
    par, _, _ = straight_line(*proton_neutrons(decays=False))
    return {
        "p": (protons - float(pairs) * anti) / 2,
        "n": float(HALF @ par),
        "Y": hyperons_per_lambda() * leading_number(),
    }


@derivation("ppn.baryon")
def check_baryon():
    """The numbers of the paper are for both hemispheres. The number of protons
    in the pairs follows from ppn.pair_numbers."""
    parts = baryon_parts()
    eq = L.display(r"\nu_p + \nu_n + \nu_Y = 0.948")
    line = "find 1.1623 protons and "
    numbers = (printed(line, "find "), printed(line))
    r = pair_numbers()
    per_anti = (r["pbar p"] + r["nbar p"]) / (r["pbar n"] + r["pbar p"])
    _, _, error = proton_neutrons()
    x_F = column(TABLE_11, 0)
    shift = float(HALF @ straight_line(x_F, error, error)[0])
    total = sum(parts.values())
    leading = r"The leading part $F({x})$ holds "
    out = [
        in_pdf(
            "the protons and the antiprotons, p. 55",
            NA49_P_PDF,
            55,
            *(text for _, text in NUMBERS_P.values()),
            first=FIRST,
        ),
        Result(
            "the page's numbers of both",
            numbers == tuple(v for v, _ in NUMBERS_P.values()),
            " and ".join(numbers),
        ),
        exact(
            "the protons of the pairs per antiproton",
            per_anti - sp.Rational(printed(line, "The pairs hold ")),
        ),
        Result(
            "the Lambda + Sigma0 of the leading part",
            rounds_to(leading_number(), printed(leading)),
            f"{leading_number():.5f}",
        ),
        Result(
            "the hyperons per Lambda + Sigma0",
            rounds_to(hyperons_per_lambda(), printed(leading, "with ")),
            f"{hyperons_per_lambda():.4f}",
        ),
    ]
    for name, where, left in (
        ("p", line, r"$\nu_p$ = "),
        ("n", "A line through the measured neutrons less", r"$\nu_n$ = "),
        ("Y", leading, r"$\nu_Y$ = "),
    ):
        out.append(
            Result(
                f"nu_{name}",
                rounds_to(parts[name], printed(where, left)),
                f"{parts[name]:.4f}",
            )
        )
    missing = "The missing "
    out += [
        Result("their sum", rounds_to(total, rhs(eq)), f"{total:.4f}"),
        Result(
            "the missing part",
            rounds_to(1 - total, printed(missing)),
            f"{1 - total:.4f}",
        ),
        Result(
            "a common error of the neutron points",
            rounds_to(shift, printed(missing, "compares with the ")),
            f"{shift:.4f}",
        ),
    ]
    return out


@derivation("ppn.charge")
def check_charge():
    """A hemisphere has the baryon number 1 and the charge number 1. The pairs
    have no baryon number. Their charge follows from ppn.pair_numbers."""
    eq = L.display(r"\nu_n = \frac{1}{2}\left[\frac{2}{3}\bar{\mathrm p}")
    names = {
        "pi+": r"\pi^+",
        "pi-": r"\pi^-",
        "K+": r"\mathrm K^+",
        "K-": r"\mathrm K^-",
        "Sigma+": r"\Sigma^+",
        "Sigma-": r"\Sigma^-",
    }
    sym = {k: sp.Symbol(f"n_{i}", positive=True) for i, k in enumerate(names)}
    anti, nu_p, nu_n, nu_Y = sp.symbols("pbar nu_p nu_n nu_Y", positive=True)
    tokens = {tex: sym[k] for k, tex in names.items()}
    tokens |= {r"\bar{\mathrm p}": anti, r"\nu_Y": nu_Y}
    form = L.to_sympy(rhs(eq), tokens)
    r = pair_numbers()
    pairs = (r["nbar p"] - r["pbar n"]) / (r["pbar n"] + r["pbar p"])
    mesons = sum(sym[k] * (1 if k.endswith("+") else -1) for k in names)
    charge = nu_p + (pairs * anti + mesons) / 2 - 1
    solved = sp.solve([nu_p + nu_n + nu_Y - 1, charge], [nu_p, nu_n])[nu_n]
    values = {sym[k]: float(v[0]) for k, v in NUMBERS_K.items()}
    values |= {
        anti: float(NUMBERS_P["pbar"][0]),
        nu_Y: baryon_parts()["Y"],
    }
    number = float(form.subs(values))
    moved = dict(values)
    line = r"A shift of the $\pi^+$ and the $\pi^-$ by "
    part = float(printed(line)) / 100
    moved[sym["pi+"]] *= 1 - part
    moved[sym["pi-"]] *= 1 + part
    change = number - float(form.subs(moved))
    text = L.line(r"give 3.018 $\pi^+$, 2.360 $\pi^-$")
    return (
        [
            exact("the baryon number less the charge number", solved - form),
            exact(
                "the charge of the pairs per antiproton",
                pairs - sp.Rational(2, 3),
            ),
        ]
        + [
            in_pdf(
                f"the {name}, p. {page}", NA49_K_PDF, page, piece, first=FIRST
            )
            for name, (_, piece, page) in NUMBERS_K.items()
        ]
        + [
            Result(
                "the page's numbers",
                all(
                    f"{v[0]} ${names[k]}$" in text for k, v in NUMBERS_K.items()
                ),
                ", ".join(v[0] for v in NUMBERS_K.values()),
            ),
            in_pdf(
                "the shift of the pions, p. 44",
                NA49_K_PDF,
                PION_SHIFT[1],
                PION_SHIFT[0],
                first=FIRST,
            ),
            Result(
                "nu_n of the charge",
                rounds_to(number, rhs(eq, 2)),
                f"{number:.4f}",
            ),
            Result(
                "the change by the shift",
                rounds_to(change, printed(line, r"changes $\nu_n$ by ")),
                f"{change:.4f}",
            ),
            Result(
                "it covers the difference from the measured nu_n",
                abs(number - baryon_parts()["n"]) < change,
                f"{number - baryon_parts()['n']:.4f}",
            ),
        ]
    )


@derivation("ppn.scaling")
def check_scaling():
    """The paper's sentences give the range of the scaling and the decrease.
    The line gives the part of the neutrons that the decrease concerns."""
    line = "The line has 21 % of its neutrons"
    above = line_shares(lambda v: np.where(v > 0.7, 1.0, 0.0))
    # The nodes do not resolve the step at 0.7, so this integral is exact.
    a, b = page_line()
    exact_above = [
        float(
            sp.integrate((a - b * xF) * xF**k, (xF, 0.7, 1))
            / sp.integrate((a - b * xF) * xF**k, (xF, 0, 1))
        )
        for k in (0, 1)
    ]
    lost = line_shares(lambda v: 0.4 * np.clip((v - 0.7) / 0.2, 0.0, 1.0))
    return [
        percent(
            "the neutrons above x_F = 0.7",
            exact_above[0],
            printed(line, "The line has "),
        ),
        percent("their energy", exact_above[1], printed(line, "with ")),
        Result(
            "the sum over the nodes",
            max(abs(u - v) for u, v in zip(above, exact_above)) < 5e-3,
            f"{above[0]:.4f} and {above[1]:.4f}",
        ),
        percent(
            "the neutrons that the decrease takes",
            lost[0],
            printed(line, "stays, takes "),
        ),
        percent(
            "their energy",
            lost[1],
            printed(line, "These have "),
        ),
    ] + cited(
        "the scaling of the protons",
        "the highest energy of this scaling",
        "the energy of the photon-proton collisions",
        "their neutrons",
        "the decrease at large x_F",
    )


@derivation("ppn.resonance")
def check_resonance():
    """Two protons have the isospin 1 with the third component 1. The squares
    of the Clebsch-Gordan coefficients of 1/2 x 3/2 -> 1 and of
    1/2 x 1 -> 3/2 give the fractions."""
    half = sp.Rational(1, 2)
    with_pp = CG(half, -half, 3 * half, 3 * half, 1, 1).doit() ** 2
    with_p = CG(half, half, 3 * half, half, 1, 1).doit() ** 2
    to_p = CG(half, half, 1, 1, 3 * half, 3 * half).doit() ** 2
    to_n = CG(half, -half, 1, 1, 3 * half, half).doit() ** 2
    eq = L.display(
        r"\frac{1}{2}\left(\frac{3}{4} + \frac{1}{4}\cdot\frac{1}{3}"
    )
    left, right = (L.to_sympy(v.rstrip("."), {}) for v in latex.sides(eq))
    return [
        exact("n Delta++ is three times p Delta+", with_pp - 3 * with_p),
        exact("the two make up all", with_pp + with_p - 1),
        exact("Delta++ -> p pi+ always", to_p - 1),
        exact("Delta+ -> n pi+ in 1/3 of the cases", to_n - sp.Rational(1, 3)),
        exact("the page's numbers", (with_pp + with_p * to_n) / 2 - left),
        exact("their sum", left - right),
        percent(
            "more than f_n",
            float(right) / neutron_number() - 1,
            printed("This is 16 % more than $f_n$.", "This is "),
        ),
    ]


@derivation("ppn.p_max")
def check_p_max():
    """The neutron and the system of the other products share sqrt(s) and have
    opposite momenta. A larger mass X of the system lowers the energy of the
    neutron, and m_p + m_pi is the smallest one."""
    form, s_ = page_p_max()
    X = sp.Symbol("X", positive=True)
    energy = (s + mn**2 - X**2) / (2 * sp.sqrt(s))
    W = cm_energy(beam_energy(P_BEAM))
    below = 1 - p_max(beam_energy(P_BEAM)) / (W / 2)
    return [
        exact("s", (Ep + mp) ** 2 - (Ep**2 - mp**2) - s_),
        exact(
            "the energies add up to sqrt(s)",
            (sp.sqrt(s) - energy) ** 2 - X**2 - (energy**2 - mn**2),
        ),
        exact(
            "p_max^2 = E^2 - m_n^2 for X = m_p + m_pi",
            energy.subs(X, mp + mpi) ** 2 - mn**2 - form**2,
        ),
        Result(
            "a larger X lowers the energy",
            sp.simplify(sp.diff(energy, X) + X / sp.sqrt(s)) == 0,
            "dE/dX = -X/sqrt(s)",
        ),
        percent(
            "below sqrt(s)/2 at 158 GeV/c",
            below,
            printed(r"At 158 GeV/c, $p_{\max}$ is "),
        ),
    ]


@functools.cache
def proton_pT2():
    x_F, values = column(TABLE_9, 0), column(TABLE_9, 1)
    return lambda v: np.interp(v, x_F, values)


@derivation("ppn.energy")
def check_energy():
    """The boost from the center-of-momentum frame to the lab has the rapidity
    y_cm. In this frame, the target proton moves with -y_cm and the beam proton
    with +y_cm."""
    energy, sinh, frame, (ystar, ycm, pm) = page_energy()
    g, bg = sp.cosh(ycm), sp.sinh(ycm)
    boosted = g * mn * sp.cosh(ystar) + bg * mn * sp.sinh(ystar)
    e, p = sp.symbols("E p", positive=True)
    rapidity = L.to_sympy(L.inline(r"\ln[(E + p)/(E - p)]/2"), {"E": e, "p": p})
    beam = rapidity.subs({e: Ep, p: pp})
    beam_at = lambda v: float(
        v.subs({Ep: beam_energy(P_BEAM), pp: P_BEAM, mp: C["MASS_P"]})
    )
    E158 = beam_energy(P_BEAM)
    gamma = (E158 + C["MASS_P"]) / cm_energy(E158)
    rise = lambda E_p: energy_share(E_p, proton_pT2()) / energy_share(E_p) - 1
    at_01 = neutron_energy(0.1, E158, proton_pT2()(0.1))
    line = "With the mean $p_T^2$ of the protons (Table 9, p. 50)"
    return [
        exact("the boost", sp.expand_trig(energy) - sp.expand(boosted)),
        exact("the momentum of x_F", sinh - xF * pm),
        exact(
            "E = m cosh y and p = m sinh y",
            sp.simplify(
                sp.exp(2 * rapidity)
                .subs({e: mn * sp.cosh(ystar), p: mn * sp.sinh(ystar)})
                .rewrite(sp.exp)
                - sp.exp(2 * ystar)
            ),
        ),
        Result(
            "the frame has half the rapidity of the beam proton",
            abs(beam_at(frame) - beam_at(beam) / 2) < 1e-9,
            f"{beam_at(frame):.5f}",
        ),
        Result(
            "its Lorentz factor is (E_p + m_p)/sqrt(s)",
            abs(np.cosh(beam_at(frame)) / gamma - 1) < 1e-9,
            f"{gamma:.4f}",
        ),
        percent(
            "the momentum across the beam: E_n at x_F = 0.1",
            float(at_01 / neutron_energy(0.1, E158)) - 1,
            printed(line, "$E_n$ rises by "),
        ),
        percent(
            "all neutrons at 158 GeV/c",
            rise(E158),
            printed(line, "together rises by "),
        ),
        percent(
            "all neutrons at 10 GeV",
            rise(10.0),
            printed(line, "and by "),
        ),
    ] + cited("the transverse momentum of the neutrons")


@derivation("ppn.share")
def check_share():
    """The table and the limit follow from the page's E_n and its line. The
    limit of E_n/E_p is x_F."""
    eq = L.display(r"\epsilon_n(E_p) = \int_0^1\frac{E_n}{E_p}\thinspace")
    assert rhs(eq) == (
        r"\int_0^1\frac{E_n}{E_p}\thinspace\frac{dn}{dx_F}\thinspace dx_F"
    ), eq
    line = "At high energies, $E_n$ is $x_{F}E_p$, and "
    tex = latex.between(L.line(line), r"$\epsilon_n$ is $", "$ = ")
    text = printed(line, "$A/2 - B/3$ = ")
    form = L.to_sympy(tex, {"A": A, "B": B})
    a, b = page_line()
    limit = float(form.subs({A: a, B: b}))
    x_F = np.linspace(0.01, 1.0, 100)
    far = np.abs(neutron_energy(x_F, 1e9) / (x_F * 1e9) - 1).max()
    out = [
        Result(
            "E_n is x_F E_p from x_F = 0.01 on",
            far < 1e-4,
            f"at 1e9 GeV within {far:.0e}",
        ),
        exact("the limit", sp.integrate(xF * (A - B * xF), (xF, 0, 1)) - form),
        Result("its value", rounds_to(limit, text), f"{limit:.5f}"),
    ]
    (row,) = L.table(SHARE_HEAD)
    energies = SHARE_HEAD.strip("|").split("|")[1:]
    for E_p, cell in zip(energies, row[1:], strict=True):
        share = energy_share(float(E_p))
        out.append(
            Result(
                f"the share at {E_p.strip()} GeV",
                rounds_to(share, cell),
                f"{share:.4f}",
            )
        )
    return out


def pdg_total(W, rows, mass):
    """The second exponent of the fit of the PDG has the sign of a particle,
    not of an antiparticle."""
    P_, R1, R2 = (float(v) for v in rows)
    par = GGH.page_parameters()
    ratio = (mass + par["$M$"][0]) ** 2 / W**2
    log = par["$H$"][0] * np.log(ratio) ** 2
    return log + P_ + R1 * ratio ** PDG_ETA[0] - R2 * ratio ** PDG_ETA[1]


def kaon_energy(kind, E_p):
    """The energy of one kind of kaon of a proton, from the page kaons, times
    the same cross section for all kinds."""
    label, mass = {
        "K+": (r"$\mathrm{K}^+$", "K+"),
        "K-": (r"$\mathrm{K}^-$", "K+"),
        "K0": (r"$\mathrm{K}^0$", "K0"),
        "K0b": (r"$\bar{\mathrm{K}}^0$", "K0"),
    }[kind]
    n = KP.koers_n(label, KP.MASS[mass])
    lo, hi = np.log(float(KP.MASS[mass])), np.log(E_p)
    u_ = lo + (hi - lo) * X01
    values = [float(n(float(v), E_p)) for v in np.exp(u_)]
    return float((W01 * (hi - lo) * np.exp(2 * u_) * values).sum())


@derivation("ppn.projectiles")
def check_projectiles():
    """The review fits both total cross sections with the same formula. The
    page kaons gives the energy of the kaons of a proton."""
    both = C["MASS_P"] + C["MASS_N"]
    W = np.geomspace(5.0, 1e6, 400)
    ratio = pdg_total(W, PDG_PN, both) / pdg_total(W, PDG_PP, 2 * C["MASS_P"])
    line = "The two fits differ by at most "
    excess = {}
    for E_p in (1e3, 1e4, 1e5, 1e6):
        e = {k: kaon_energy(k, E_p) for k in ("K+", "K-", "K0", "K0b")}
        excess[E_p] = (e["K+"] + e["K-"]) / (e["K0"] + e["K0b"]) - 1
    kaons = "its charged kaons have "
    low, high = printed(kaons), printed(kaons, " to ")
    return [
        in_pdf("the fits of the PDG, p. 9", GGH.REVIEW, 9, *PDG_ROWS),
        percent(
            "the largest difference for sqrt(s) >= 5 GeV",
            np.abs(ratio - 1).max(),
            printed(line),
        ),
        Result(
            "the charged kaons have more energy",
            rounds_to(100 * min(excess.values()), low)
            and rounds_to(100 * max(excess.values()), high),
            ", ".join(f"{100 * v:.1f} %" for v in excess.values()),
        ),
    ] + cited("the kind of the other particle")


@derivation("ppn.balance")
def check_balance():
    """Per proton and unit time, the protons lose the energy E of the share
    Gamma f_n and L E. The neutrons gain Gamma epsilon_n E. The difference is
    the energy of the other products."""
    eq = L.display(
        r"\Gamma\kappa E = \Gamma\left(f_n - \epsilon_n\right)E + LE"
    )
    tokens = {
        r"\Gamma": Gam,
        r"\kappa": kap,
        "f_n": fn,
        r"\epsilon_n": en,
        "E": E,
        "L": Lo,
    }
    left, right = (L.to_sympy(v.rstrip("."), tokens) for v in latex.sides(eq))
    protons = Gam * fn * E + Lo * E
    neutrons = Gam * en * E
    return [
        exact("the energy of the products", left - Gam * kap * E),
        exact("the energy that the nucleons lose", protons - neutrons - right),
    ]


@derivation("ppn.loss")
def check_loss():
    """The page's L solves the balance of ppn.balance. The line gives the
    difference f_n - epsilon_n."""
    eq = L.display(r"L = \Gamma\left[\kappa - (f_n - \epsilon_n)\right]")
    tokens = {r"\Gamma": Gam, r"\kappa": kap, "f_n": fn, r"\epsilon_n": en}
    form = L.to_sympy(rhs(eq), tokens)
    (solved,) = sp.solve(Gam * kap * E - Gam * (fn - en) * E - Lo * E, Lo)
    a, b = page_line()
    value = neutron_number() - (a / 2 - b / 3)
    text = printed(r"At high energies, $f_n - \epsilon_n$ is ")
    return [
        exact("ppn.balance solved for L", solved - form),
        Result(
            "f_n - epsilon_n at high energies",
            rounds_to(value, text),
            f"{value:.4f}",
        ),
    ]


def hat(i, grid, energy):
    values = np.zeros(len(grid))
    values[i] = 1.0
    return np.interp(energy, grid, values)


@derivation("ppn.sums")
def check_sums():
    """Between two points of the grid, only their two hat functions differ from
    zero. The sums over the rows of the kernel then give the number and the
    energy of the neutrons. No neutron lies below the grid."""
    lo, hi, e = sp.symbols("E_1 E_2 E", positive=True)
    up, down = (e - lo) / (hi - lo), (hi - e) / (hi - lo)
    out = [
        exact("the two hat functions add up to 1", sp.simplify(up + down) - 1),
        exact(
            "their energies add up to E",
            sp.simplify(hi * up + lo * down) - e,
        ),
    ]
    grid = np.exp(0.1 * np.arange(0, 120))
    worst = 0.0
    for j in (10, 23, 46, 100):
        energies = neutron_energy(X01, grid[j])
        column_ = [
            (W01 * density(X01) * hat(i, grid, energies)).sum()
            for i in range(len(grid))
        ]
        number = sum(column_) / neutron_number()
        energy = (column_ * grid).sum() / grid[j] / energy_share(grid[j])
        worst = max(worst, abs(number - 1), abs(energy - 1))
    out.append(
        Result(
            "the sums of the kernel over its rows",
            worst < 1e-12,
            f"at most {worst:.0e} off f_n and epsilon_n",
        )
    )
    threshold = (C["MASS_P"] + C["MASS_N"] + C["MASS_PI"]) ** 2 / (
        2 * C["MASS_P"]
    ) - C["MASS_P"]
    smallest = [
        C["MASS_N"] * (E_p + C["MASS_P"]) / cm_energy(E_p)
        for E_p in (threshold, 2.0, 10.0, 1e3)
    ]
    text = printed("The lowest energy of the grid is 1 GeV", "this is ")
    out.append(
        Result(
            "the smallest energy of a neutron",
            rounds_to(smallest[0], text)
            and smallest == sorted(smallest)
            and smallest[0] > 1,
            f"{smallest[0]:.4f} GeV at the threshold of {threshold:.3f} GeV",
        )
    )
    return out


@functools.cache
def page_V():
    eq = L.display(r"x_F = aV - \frac{b}{V}")
    a, b, ycm, pm = sp.symbols("a b y_cm p_max", positive=True)
    tokens = {
        "m_n": mn,
        r"y_\mathrm{cm}": ycm,
        r"p_{\max}": pm,
        "a": a,
        "b": b,
        "V": V,
    }
    return (
        L.to_sympy(rhs(L.part(eq, "x_F =")), tokens),
        L.to_sympy(rhs(L.part(eq, "a =")), tokens),
        L.to_sympy(rhs(L.part(eq, "b =")), tokens),
        (a, b, ycm, pm),
    )


@derivation("ppn.x_F_of_V")
def check_x_F_of_V():
    """With V = exp(y* + y_cm), the energy of the neutron is m_n (V + 1/V) / 2.
    Its m_n sinh y* is x_F p_max, and this gives the page's x_F."""
    energy, sinh, _, (ystar, ycm, pm) = page_energy()
    x_, a, b, (a_, b_, ycm_, pm_) = page_V()
    given = x_.subs({a_: a, b_: b}).subs({ycm_: ycm, pm_: pm})
    y = sp.log(V) - ycm
    (solved,) = sp.solve(mn * sp.sinh(y).rewrite(sp.exp) - sinh, xF)
    return [
        exact(
            "the energy of the neutron",
            sp.simplify(
                energy.subs(ystar, y).rewrite(sp.exp) - mn * (V + 1 / V) / 2
            ),
        ),
        exact("x_F as a function of V", sp.simplify(solved - given)),
    ]


@derivation("ppn.terms")
def check_terms():
    """The line of ppn.fit times dx_F/dV has no other terms than the four of the
    page."""
    eq = L.display(r"\frac{dn}{dx_F}\thinspace\frac{dx_F}{dV} = Aa - Ba^2V")
    x_, _, _, (a_, b_, _, _) = page_V()
    tokens = {"A": A, "B": B, "a": a_, "b": b_, "V": V}
    form = L.to_sympy(rhs(eq), tokens)
    return [
        exact(
            "the line of ppn.fit, per unit V",
            sp.expand((A - B * x_) * sp.diff(x_, V) - form),
        )
    ]
