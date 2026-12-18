"""Derivation checks of the photon-photon page,
tests/literature_checks/gamma_gamma/README.md, against its sources:
  - Berestetskii, Lifshitz & Pitaevskii (1982, Quantum Electrodynamics, Landau
    & Lifshitz vol. 4, 2nd ed.), a book without TeX (transcribed below):
    eqs. 88.13 and 88.15 (p. 370) and the Problem to Sec. 88 (p. 371), the
    cross section of Breit & Wheeler. The PDF is a scan. The checks read the
    equation numbers and the sentences about the equations from these two
    pages. The text of the scan does not hold the form of the equations, so
    no check compares the form with the scan.
  - Klinger et al. (2024, ApJS 275, 4), TeX source of arXiv:2312.13371v2,
    App. A.3: the kernel R_gamma,pair of the photon loss by
    gamma gamma -> e+ e- and its function phibar, whose misprint the page
    corrects.
  - Kłusek-Gawenda & Szczurek (2013, PRC 87, 054908), TeX source of
    arXiv:1302.4204v2: the Born amplitude of gamma gamma -> pi+ pi- (eqs. 2.1
    to 2.4, 2.6) and the width of the f2(1270) (eqs. 2.13 and 2.14). The
    file of the right panel of their Fig. 9 (sig_W_sum_pi0pi0.eps) gives the
    measured cross sections of gamma gamma -> pi0 pi0 of Crystal Ball and
    Belle (tests/support/measured/neutral_pion_pairs.py). The checks compare
    the page's model of the neutral pions with them.
  - PDG 2026, the listing of the f2(1270), a PDF without TeX (transcribed
    below): its parameters. The checks read each value, with its errors and
    its label, from its page of the PDF.
  - the HEPData records of the cross sections of gamma gamma -> pi+ pi-
    (tests/support/measured/pion_pairs.py), to which the checks fit the
    page's model, and the TeX sources of Mori et al. (2007,
    arXiv:0704.3538v1) and Nakazawa et al. (2005, hep-ex/0412058v2)
The checks also read the code's constants (mojo_constants, and the parameters
of the f2(1270) and of the fit in pions.mojo) for the page's table of
parameters.

Run from the repository root:
  .venv/bin/python tests/literature_checks/common/run.py gamma_gamma
"""

import decimal, functools, os, re, tarfile

import mpmath as mp
import numpy as np
import sympy as sp
from sympy.physics.quantum.cg import CG

import latex
import mojo_constants
from verify import (
    Entry,
    Result,
    absent,
    derivation,
    exact,
    exact_fails,
    in_pdf,
    in_pdf_order,
    in_source,
    mdot,
    numeric,
    rng,
    rounds_to,
)

PAGE = "gamma_gamma"
L = latex.page(PAGE)
LL4_FILE = (
    "Course of Theoretical Physics Vol 4 Quantum Electrodynamics - "
    "Landau, L D.pdf"
)
LL4 = "PDF " + LL4_FILE
# The file starts with 17 pages of front matter, which have no numbers or
# their own numbers. So this is not the number of a page. It is the constant
# offset of the main text: the headers of pp. 370 and 371 print these numbers.
LL4_FIRST = -16
AM3 = "arXiv-2312.13371v2.tar.gz"  # Klinger et al. 2024
TEX_AM3 = "TeX " + AM3
KGS = "arXiv-1302.4204v2.tar.gz"  # Kłusek-Gawenda & Szczurek 2013
MORI07 = "arXiv-0704.3538v1.tar.gz"  # Mori et al. 2007 (Belle)
NAKAZAWA05 = "arXiv-hep-ex0412058v2.tar.gz"  # Nakazawa et al. 2005 (Belle)
PDG_F2 = "PDG-2026_listing_f2-1270.pdf"
TEX_KGS = "TeX " + KGS
PDF_PDG = "PDF " + PDG_F2
LISTED = {
    "F2_MASS": "mass",
    "F2_WIDTH": "width",
    "F2_GAMMA_GAMMA": "Gamma_gg",
    "F2_B_PIPI": "B_pipi",
}
# This path of the sources under test is the same as MOJO_SRC of
# tests/support/paths.py.
CODE = (
    latex.ROOT
    / os.environ.get("AM3_MOJO_SRC", "src")
    / "am3_mojo"
    / "physics"
    / "gamma_gamma"
)
# electrons.mojo, AM3's gamma gamma -> e+ e-, is not part of the page.
CODE_FILES = ("common.mojo", "gamma_gamma.mojo", "muons.mojo", "pions.mojo")

# common/inventory.py reads the equations of this module from this list.
INVENTORY = [
    Entry(
        "gg.ll8813",
        r"d\sigma = \frac{r_e^2m^2}{4\varepsilon\vert\mathbf p\vert}",
        "transcribed",
        "Berestetskii, Lifshitz & Pitaevskii 1982, eq. 88.13 (p. 370)",
        LL4,
        file=PAGE,
    ),
    Entry(
        "gg.ll8815",
        r"\sigma = \pi r_e^2\thinspace\frac{1 - v^2}{4v}",
        "transcribed",
        "Berestetskii, Lifshitz & Pitaevskii 1982, eq. 88.15 (p. 370)",
        LL4,
        file=PAGE,
    ),
    Entry(
        "gg.form",
        r"\sigma_\mathrm{form} = 2v^2\sigma_\mathrm{ann}",
        "transcribed",
        "Berestetskii, Lifshitz & Pitaevskii 1982, the Problem to Sec. 88, "
        "eq. 1 (p. 371): Breit & Wheeler's cross section; checked against "
        "gg.ll8815",
        LL4,
        file=PAGE,
    ),
    Entry(
        "gg.dsdu",
        r"s^2\frac{d\sigma}{du} = \frac{3\mu^2}{\xi}\thinspace A(u)",
        "derived",
        "gg.ll8813 times v^2 (the Problem to Sec. 88) for the muon, in "
        "u = v cos(theta) and the code's units (muons.mojo lepton_coef)",
        LL4,
        file=PAGE,
    ),
    Entry(
        "gg.Aint",
        r"\int_{-v}^{v}A(u)\thinspace du = (3 - v^4)",
        "derived",
        "the integral of gg.dsdu over u; gg.form for the muon",
        LL4,
        file=PAGE,
    ),
    Entry(
        "gg.piamp",
        r"\mathcal M = e^2\varepsilon_{1\mu}\varepsilon_{2\nu}\left[2g^{\mu\nu}",
        "transcribed",
        "Kłusek-Gawenda & Szczurek 2013, eqs. 2.1 to 2.4, with t = "
        "(q_1 - p_-)^2 and u = (q_1 - p_+)^2, which their eq. 2.6 (gauge "
        "invariance) requires; checked against the TeX",
        TEX_KGS,
        file=PAGE,
    ),
    Entry(
        "gg.piM2",
        r"\frac{1}{4}\sum\vert\mathcal M\vert^2 = 2e^4A_\pi(u)",
        "derived",
        "gg.piamp squared, in the cm frame, over the polarizations",
        TEX_KGS,
        file=PAGE,
    ),
    Entry(
        "gg.pihel",
        r"\vert\mathcal M_0\vert^2 = \frac{4e^4\xi^2}{(1 - u^2)^2}",
        "derived",
        "gg.piamp for the photon helicities of J_z = 0 and 2",
        TEX_KGS,
        file=PAGE,
    ),
    Entry(
        "gg.pidsdu",
        r"s^2\frac{d\sigma_B}{du} = \frac{3\mu^2}{2\xi}\thinspace A_\pi(u)",
        "derived",
        "gg.piM2 in d sigma/d Omega of the cm frame, in u and the code's "
        "units (pions.mojo pion_coef)",
        file=PAGE,
    ),
    Entry(
        "gg.piAint",
        r"\int_{-v}^{v}A_\pi(u)\thinspace du = 2v(2 - v^2)",
        "derived",
        "the integral of gg.pidsdu over u",
        file=PAGE,
    ),
    Entry(
        "gg.pimodel",
        r"\frac{d\sigma}{du} = F(s)\frac{d\sigma_B}{du} + \frac{d\sigma_{f_2}}{du}",
        "model",
        "the Born term times F(s) plus the f2(1270), without interference, "
        "with s_0 fitted to the measured cross sections (pions.mojo "
        "pion_coef)",
        "HEPData ins304882, ins345437, ins749358, ins667712, ins626022",
        file=PAGE,
    ),
    Entry(
        "gg.f2ang",
        r"\frac{d\sigma_{f_2}}{du} = \frac{15}{16}\thinspace\sigma_{f_2}",
        "derived",
        "the decay of the f2 of helicity 2, |Y_2^2|^2, in u (pions.mojo "
        "pion_coef)",
        file=PAGE,
    ),
    Entry(
        "gg.f2sigma",
        r"\sigma_{f_2} = \frac{8\pi(2J + 1)\Gamma_{\gamma\gamma}B_{+-}\Gamma(W)M^2}",
        "model",
        "a relativistic Breit-Wigner of the f2(1270) with the parameters of "
        "PDG 2026 (pions.mojo f2_term)",
        PDF_PDG,
        file=PAGE,
    ),
    Entry(
        "gg.f2width",
        r"\Gamma(W) = \Gamma\left(\frac{p}{p_R}\right)^5\frac{M}{W}",
        "model",
        "the D-wave width with Kłusek-Gawenda & Szczurek's Blatt-Weisskopf "
        "factor (eq. 2.14) and radius (pions.mojo f2_width)",
        TEX_KGS,
        file=PAGE,
    ),
    Entry(
        "gg.f2low",
        r"\int\sigma_{f_2}\thinspace dW^2 = \frac{8\pi^2(2J + 1)",
        "derived",
        "the integral of gg.f2sigma over W^2 for a narrow resonance",
        file=PAGE,
    ),
    Entry(
        "gg.pi0model",
        r"\sigma_{00} = \frac{8\pi(2J + 1)\Gamma_{\gamma\gamma}B_{00}",
        "model",
        "gg.f2sigma and gg.f2ang for pi0 pi0: the f2(1270) alone, with the "
        "share 1/3 of its pi pi decays and the pi0 mass (pions.mojo "
        "neutral_pion_coef), compared with the points of Crystal Ball and "
        "Belle in Fig. 9 of Kłusek-Gawenda & Szczurek",
        TEX_KGS,
        file=PAGE,
    ),
    Entry(
        "gg.pi0yield",
        r"\frac{d\sigma_{\pi^0}}{du} = 2\thinspace\frac{d\sigma_{00}}{du}",
        "derived",
        "the two identical pi0 of a pair, at u and -u, with gg.pi0model even "
        "in u (manager.mojo SimulationManager.Pass_Coeff_PI)",
        file=PAGE,
    ),
    Entry(
        "gg.iso",
        r"\frac{1}{2}\int_{-1}^{1}(1 - c)\thinspace\sigma(2e_1e_2(1 - c))",
        "derived",
        "the mean collision rate over isotropic directions, with "
        "s = 2 e_1 e_2 (1 - c)",
        file=PAGE,
    ),
    Entry(
        "gg.alpha",
        r"\alpha(e_1) = \int d\ln e_2\thinspace n(e_2)",
        "standard",
        "the loss rate of the photons e_1: gg.iso over the density of the "
        "photons e_2",
        file=PAGE,
    ),
    Entry(
        "gg.am3R",
        r"R_{\gamma,\mathrm{pair}}(\varepsilon_2, \varepsilon_1) = "
        r"\frac{3}{8}",
        "transcribed",
        "Klinger et al. 2024, App. A.3, with their v and u renamed y and z; "
        "checked against the TeX",
        TEX_AM3,
        file=PAGE,
    ),
    Entry(
        "gg.phibar",
        r"\bar\varphi(z, y) = \left[2y + (1 + y)^{-1}\right]\ln z",
        "corrected",
        "Klinger et al. 2024, App. A.3, eq. phibaruv without its extra "
        "pi^2/3 (tests/reference/README.md, Misprints of the AM3 paper)",
        TEX_AM3,
        file=PAGE,
    ),
    Entry(
        "gg.psi",
        r"\frac{\Psi(4e_1e_2)}{8e_1^2e_2^2} = \frac{3\mu^2}{8e_1^2e_2^2}"
        r"\thinspace\bar\varphi(z, y)",
        "derived",
        "gg.iso with gg.form scaled to the muon mass; gg.am3R at mu = 1",
        TEX_AM3,
        file=PAGE,
    ),
    Entry(
        "gg.boost",
        r"E = \frac{e_1 + e_2}{2} + \frac{e_1 - e_2}{2}\thinspace u",
        "derived",
        "a Lorentz boost from the cm frame of head-on photons; its limit "
        "e_2 << e_1",
        file=PAGE,
    ),
    Entry(
        "gg.tau",
        r"\Psi(U) = \int_0^{T}2\tau\thinspace d\tau",
        "derived",
        "gg.iso's Psi in tau = (ln(s / 4 mu^2))^(1/2) "
        "(gamma_gamma.mojo gg_init_work)",
        file=PAGE,
    ),
    Entry(
        "gg.grid",
        r"t_m = \frac{\Psi(U_m)}{8E_m^2}",
        "model",
        "gg.alpha on the photon grid, a Hankel kernel as AM3's of "
        "gamma gamma -> e+ e- (gamma_gamma.mojo GGChannel)",
        file=PAGE,
    ),
    Entry(
        "gg.table",
        r"H_m(k) = \frac{1}{8E_m^2}\int_{4\mu^2}^{U_m}\frac{ds}{s}",
        "model",
        "the shares of gg.dsdu on the points x_k (gamma_gamma.mojo "
        "gg_init_work, common.mojo _add_shares)",
        file=PAGE,
    ),
    Entry(
        "gg.g01",
        r"\int\frac{du}{1 - u^2} = \frac{1}{2}\ln\frac{x}{\bar x}",
        "derived",
        "the antiderivatives of the rational part of gg.dsdu "
        "(common.mojo _g01)",
        file=PAGE,
    ),
    Entry(
        "gg.g01x",
        r"\int\frac{x\thinspace du}{1 - u^2} = -\frac{1}{2}\ln\bar x",
        "derived",
        "gg.g01 with the factor x (common.mojo _g01)",
        file=PAGE,
    ),
    Entry(
        "gg.Q",
        r"Q_{ij}(k) = \Delta^2c_{ij}\thinspace n_in_j\thinspace H_{i+j}(k)",
        "model",
        "each collision of the photons i >= j once (pairs.mojo GGPairs, "
        "gamma_gamma.mojo GGChannel.products)",
        file=PAGE,
    ),
    Entry(
        "gg.shift",
        r"\varphi_d = \frac{1}{\Delta}\ln\frac{m_ec^2(1 + e^{-d\Delta})}"
        r"{1\thinspace\mathrm{GeV}}",
        "derived",
        "the hadron-grid index of e_i (1 + e^{-d Delta}) and its two-point "
        "shares (pairs.mojo GGPairs.set_grid)",
        file=PAGE,
    ),
]
ALSO = {
    "gg.dsdu": (
        r"A(u) = -1 + \frac{2(1 + \xi)}{1 - u^2} - \frac{2\xi^2}{(1 - u^2)^2}",
    ),
    "gg.piM2": (
        r"A_\pi(u) = 1 - \frac{2\xi}{1 - u^2} + \frac{2\xi^2}{(1 - u^2)^2}",
    ),
    "gg.pihel": (
        r"\vert\mathcal M_2\vert^2 = 4e^4\left(1 - \frac{\xi}{1 - u^2}\right)^2",
    ),
    "gg.pimodel": (
        r"F(s) = \left[1 + \left(\frac{s}{s_0}\right)^4\right]^{-1/2}",
    ),
    "gg.f2sigma": (r"B_{+-} = \frac{2}{3}B_{\pi\pi}",),
    "gg.f2width": (r"p = \left(\frac{W^2}{4} - m_\pi^2\right)^{1/2}",),
    "gg.pi0model": (
        r"\frac{d\sigma_{00}}{du} = \frac{15}{16}\thinspace\sigma_{00}",
        r"B_{00} = \frac{1}{3}B_{\pi\pi}",
    ),
    "gg.pi0yield": (
        r"\int_{-v}^{v}\frac{d\sigma_{\pi^0}}{du}\thinspace du = 2\sigma_{00}",
    ),
    "gg.iso": (
        r"\Psi(U) = \int_{4\mu^2}^{U}s\thinspace\sigma(s)\thinspace ds",
    ),
    "gg.am3R": (
        r"y = \varepsilon_2\varepsilon_1 - 1",
        r"z = \frac{\sqrt{y + 1} + \sqrt{y}}{\sqrt{y + 1} - \sqrt{y}}",
    ),
    "gg.psi": (r"y = \frac{e_1e_2}{\mu^2} - 1",),
    "gg.boost": (r"x = \frac{1 + u}{2}",),
    "gg.tau": (r"\tau = \left(\ln\frac{s}{4\mu^2}\right)^{1/2}",),
    "gg.grid": (
        r"\alpha_i = \Delta\sum_jt_{i+j}n_j",
        r"E_m = e_ie_j",
        r"U_m = 4E_m",
    ),
    "gg.g01": (
        r"\int\frac{du}{(1 - u^2)^2} = \frac{1}{8}\left(-\frac{1}{x} + "
        r"\frac{1}{\bar x} + 2\ln\frac{x}{\bar x}\right)",
    ),
    "gg.g01x": (
        r"\int\frac{x\thinspace du}{(1 - u^2)^2} = \frac{1}{8}\left(\ln"
        r"\frac{x}{\bar x} + \frac{1}{\bar x}\right)",
    ),
    "gg.Q": (r"c_{ij} = 1 - \frac{1}{2}\delta_{ij}",),
    "gg.shift": (
        r"a_d = \lfloor\varphi_d\rfloor",
        r"w_d = \frac{e^{\Delta\varphi_d}e^{-\Delta a_d} - 1}{e^\Delta - 1}",
    ),
}

# ------------------------------------------------------ the transcriptions
# This is eq. 88.13 (p. 370) of Berestetskii, Lifshitz & Pitaevskii 1982 (a
# book). It is the angular distribution of the photons of
# e+ e- -> gamma gamma in the cm frame, "d sigma = ... do", with hbar = c = 1.
# Each particle has the energy epsilon and the momentum p. The angle between
# the electron and one photon is theta. The element of solid angle is do, and
# r_e = e^2/m.
# The text of the PDF does not hold the form of this equation.
LL_8813 = (
    r"\frac{r_e^2m^2}{4\varepsilon|\mathbf p|}\left[\frac{\varepsilon^2 + "
    r"\mathbf p^2(1 + \sin^2\theta)}{\varepsilon^2 - \mathbf p^2\cos^2\theta}"
    r" - \frac{2\mathbf p^4\sin^4\theta}{(\varepsilon^2 - \mathbf p^2"
    r"\cos^2\theta)^2}\right]"
)
# This is eq. 88.15 (p. 370), "where v = |p|/epsilon ... is the velocity of
# the colliding particles". Its log is the natural logarithm.
# The text of the PDF does not hold the form of this equation.
LL_8815 = (
    r"\pi r_e^2\frac{1 - v^2}{4v}\left[\frac{3 - v^4}{v}\log\frac{1 + v}"
    r"{1 - v} - 2(2 - v^2)\right]"
)
# The Problem to Sec. 88 (p. 371) is "the formation of an electron pair in the
# collision of two photons (G. Breit and J. A. Wheeler, 1934)". In the cm
# frame, d sigma_form = v^2 d sigma_ann, and "the result is not to be divided
# by 2". Both forms below are its eq. 1.
# The text of the PDF does not hold the form of this equation. It holds two
# of its factors, (3 - v^4) log and (2 - v^2).
LL_FORM_ANN = r"2v^2\sigma_{ann}"
LL_FORM = (
    r"\frac{1}{2}\pi r_e^2(1 - v^2)\left\{(3 - v^4)\log\frac{1 + v}{1 - v} - "
    r"2v(2 - v^2)\right\}"
)
# These are the words before each of these equations and the sentences about
# them, as the text of the scan holds them. The scan has e for epsilon in
# v = |p|/epsilon.
LL_WORDS = {
    "88.13": "we find the angular distribution of the annihilation photons:",
    "88.15": "The total cross-section is obtained from (88.6):",
    "1": "Hence, in the centre-of-mass system,",
}
LL_VELOCITY = (
    "(88.15) where v = |p|/e =",
    "is the velocity of the colliding particles.",
)
LL_PROBLEM = (
    "PROBLEM Find the cross-section for the formation of an electron pair in "
    "the collision of two photons (G. Breit and J. A. Wheeler, 1934).",
    "where v is the velocity of the components of the pair.",
    "result is not to be divided by 2 (as in the case of annihilation), "
    "because the two final particles (electron and positron) are not "
    "identical.",
    "To change to the frame K, we must therefore put in (1)",
)
# These are from App. A.3 of Klinger et al. 2024 (TeX of arXiv:2312.13371v2),
# as the TeX has them: the kernel, phibar (with the misprinted pi^2/3) and the
# variables.
AM3_R = (
    r"R_{\gamma, \mathrm{pair}}(\varepsilon_{2},\varepsilon_{1})=\dfrac{3}{8} "
    r"\frac{\sigma_{\mathrm{T}, e} c}{\varepsilon_{2}^{2}\varepsilon_{1}^{2}} "
    r"\bar{\varphi}(u,v)"
)
AM3_PHIBAR = (
    r"\bar{\varphi}(u,v)=\left[2v+(1+v)^{-1}\right]\ln u - \ln^{2}u - "
    r"\frac{2(2v+1)v^{1/2}}{(v+1)^{1/2}} + 4\ln u \ln(1+u) + "
    r"\frac{\pi^{2}}{3}-4\left[{\rm Li}_{2}(-1)-{\rm Li}_{2}(-u)\right]"
)
AM3_VU = (
    r"v=\varepsilon_{2}\varepsilon_{1}-1, \hspace{5mm} u=\dfrac{\sqrt{v+1}+"
    r"\sqrt{v}}{\sqrt{v+1}-\sqrt{v}}"
)
AM3_THRESHOLD = r"\dfrac{4}{3}v^{3/2} & {\rm ~for~} v<<1"

# ------------------------------------------------------------- the symbols
re_, m, me, al, ep, p = sp.symbols(
    "r_e m m_e alpha varepsilon p", positive=True
)
th, v, u, xi, mu = sp.symbols("theta v u xi mu", positive=True)
s, e1, e2, c, k, U = sp.symbols("s e_1 e_2 c k U", positive=True)
y, z, t, x = sp.symbols("y z t x", positive=True)
Dl, phi, a, M = sp.symbols("Delta varphi a M", positive=True)
d_ = sp.Symbol("d", integer=True)
tau, sT = sp.symbols("tau sigma_T", positive=True)
ann = sp.Symbol("sigma_ann")
uu = sp.Symbol("u")
# Above the threshold, t = 1 + w > 1 with w > 0 gives the rational forms
# v = (t^2 - 1)/(t^2 + 1) and y = ((t - 1/t)/2)^2. SymPy can take their
# logarithms and roots: 1 + v and 1 - v are 2 t^2/(t^2 + 1) and 2/(t^2 + 1).
w_ = sp.Symbol("w", positive=True)
T_OF_W = 1 + w_
V_OF_W = w_ * (w_ + 2) / (w_**2 + 2 * w_ + 2)
Y_OF_W = (w_ * (w_ + 2) / (2 * (1 + w_))) ** 2
LI2 = {r"\mathrm{Li}_ 2": lambda q: sp.polylog(2, q)}


def rhs(tex):
    return latex.sides(tex)[1]


# ------------------------------------------------------------ the code
def code_text():
    return "\n\n\n".join((CODE / f).read_text() for f in CODE_FILES)


# ====================================================== the muon pairs
LL_TOKENS = {
    "r_e": re_,
    "m": m,
    r"\varepsilon": ep,
    r"\vert\mathbf p\vert": p,
    r"|\mathbf p|": p,
    r"\mathbf p": p,
    r"\theta": th,
}


def readme_ll8813():
    eq = L.display(
        r"d\sigma = \frac{r_e^2m^2}{4\varepsilon\vert\mathbf p\vert}"
    )
    right = rhs(eq)
    if not right.endswith("do."):
        raise ValueError(right[-20:])
    return L.to_sympy(right[:-3], LL_TOKENS)


def readme_ll8815():
    eq = L.display(r"\sigma = \pi r_e^2\thinspace\frac{1 - v^2}{4v}")
    return L.to_sympy(rhs(eq), {"r_e": re_, "v": v})


def readme_form():
    eq = L.display(r"\sigma_\mathrm{form} = 2v^2\sigma_\mathrm{ann}")
    _, first, second = latex.sides(eq)
    tokens = {r"\sigma_\mathrm{ann}": ann, "r_e": re_, "v": v}
    return L.to_sympy(first, tokens), L.to_sympy(second, tokens)


@derivation("gg.form")
def check_form():
    """The page's sigma_form is the Problem's eq. 1, which is 2 v^2 times
    eq. 88.15."""
    first, second = readme_form()
    tokens = {r"\sigma_{ann}": ann, "r_e": re_, "v": v}
    book_first = L.to_sympy(LL_FORM_ANN, tokens)
    book_second = L.to_sympy(LL_FORM, tokens)
    sann = readme_ll8815()
    return [
        exact(
            "the page's eq. 88.15 = the book's (p. 370)",
            sann - L.to_sympy(LL_8815, {"r_e": re_, "v": v}),
        ),
        exact("the page's 2 v^2 sigma_ann = the book's", first - book_first),
        exact("the page's eq. 1 = the book's (p. 371)", second - book_second),
        exact("2 v^2 eq. 88.15 = eq. 1", first.subs(ann, sann) - second),
        book_eq("1", 371),
        in_pdf(
            "p. 371: the Problem, the velocity v, the result that is not "
            "divided by 2, and the frame K",
            LL4_FILE,
            371,
            *LL_PROBLEM,
            first=LL4_FIRST,
        ),
        in_pdf(
            "p. 371: the factors (3 - v^4) log and (2 - v^2) of the "
            "transcription, before the number of eq. 1",
            LL4_FILE,
            371,
            *book_factors(),
            first=LL4_FIRST,
        ),
    ]


def book_factors():
    """The text of the scan holds two factors of LL_FORM, and an exponent
    follows its base on the line. The text does not hold the first factor,
    (1 - v^2)."""
    _, first, second = re.findall(r"\(\d - v\^\d\)", LL_FORM)
    return (
        first.replace("^", "") + " log",
        second.replace("^", "") + "]. (1)",
    )


@derivation("gg.ll8813")
def check_ll8813():
    """The scan of the book has eq. 88.13 on p. 370, after the words on the
    angular distribution of the annihilation photons."""
    # check_dsdu compares the page's quote with the transcription.
    return [book_eq("88.13", 370)]


@derivation("gg.ll8815")
def check_ll8815():
    """The scan of the book has eq. 88.15 on p. 370, and after it the velocity
    v = |p|/epsilon of the colliding particles."""
    # check_form compares the page's quote with the transcription.
    return [
        book_eq("88.15", 370),
        in_pdf(
            "p. 370: v = |p|/epsilon is the velocity of the colliding "
            "particles",
            LL4_FILE,
            370,
            *LL_VELOCITY,
            first=LL4_FIRST,
        ),
    ]


def readme_A():
    eq = L.display(r"s^2\frac{d\sigma}{du} = \frac{3\mu^2}{\xi}")
    first = L.part(eq, r"s^2\frac{d\sigma}{du}")
    head = r"s^2\frac{d\sigma}{du} = "
    tail = r"\thinspace A(u)"
    if not (first.startswith(head) and first.endswith(tail)):
        raise ValueError(first)
    pre = L.to_sympy(first[len(head) : -len(tail)], {r"\mu": mu, r"\xi": xi})
    A = L.to_sympy(rhs(L.part(eq, "A(u) =")), {r"\xi": xi, "u": uu})
    return pre, A


def physical_dsdu(expr):
    f = expr.subs(sp.sin(th) ** 2, 1 - sp.cos(th) ** 2)
    f = f.subs(sp.sin(th) ** 4, (1 - sp.cos(th) ** 2) ** 2)
    f = f.subs(sp.cos(th), uu / v).subs(p, v * ep)
    return (f * 2 * sp.pi / v * v**2).subs(re_, al / m)


def code_units(dsdu):
    eps_v = m / sp.sqrt(1 - v**2)
    s_phys = 4 * eps_v**2
    sigma_T = sp.Rational(8, 3) * sp.pi * (al / me) ** 2
    out = (s_phys / me**2) ** 2 * dsdu.subs(ep, eps_v) / sigma_T
    return out.subs(m, mu * me)


@derivation("gg.dsdu")
def check_dsdu():
    """The page's s^2 d sigma/du is eq. 88.13 times v^2 for the muon pair,
    in u = v cos(theta) and the code's units.
    The page's eq. 88.13 is the book's (p. 370)."""
    book = L.to_sympy(LL_8813, LL_TOKENS)
    page = readme_ll8813()
    pre, A = readme_A()
    mine = (pre * A).subs(xi, 1 - v**2)
    derived = code_units(physical_dsdu(page))
    return [
        exact("the page's eq. 88.13 = the book's (p. 370)", page - book),
        exact(
            "s^2 d sigma/du = eq. 88.13 times v^2 in the code's units, at "
            "xi = 1 - v^2",
            derived - mine,
        ),
    ]


def readme_Aint():
    eq = L.display(r"\int_{-v}^{v}A(u)\thinspace du =")
    left, right = latex.sides(eq)
    if left != r"\int_{-v}^{v}A(u)\thinspace du":
        raise ValueError(left)
    return L.to_sympy(right, {"v": v})


def real_log(lg):
    """For -1 < u < 1, ln(1 - u) and ln(1 + u) are the real forms of the
    logarithms of SymPy, and they have the same derivative."""
    (root,) = sp.solve(lg.args[0], uu)
    forms = {1: sp.log(1 - uu), -1: sp.log(1 + uu)}
    return forms[sp.simplify(root)]


def antiderivative_A(A):
    f = sp.apart(A.subs(xi, 1 - v**2), uu)
    F = sp.integrate(f, uu)
    return f, F.replace(lambda a: isinstance(a, sp.log), real_log)


def integral_A(A):
    F = antiderivative_A(A)[1]
    return F.subs(uu, v) - F.subs(uu, -v)


@derivation("gg.Aint")
def check_Aint():
    """The integral of A over u is (3 - v^4) L - 2 v (2 - v^2), and s^2 sigma
    is the Problem's sigma_form for the muon.
    The substitution v = (t^2 - 1)/(t^2 + 1) with t = 1 + w covers all v
    between 0 and 1. The muon has the radius r_e/mu, with
    pi r_e^2 = 3 sigma_T/8 and s = 4 mu^2/xi."""
    pre, A = readme_A()
    total = readme_Aint()
    form = readme_form()[1]
    sigma_mu = form.subs(re_, re_ / mu) / (sp.Rational(8, 3) * sp.pi * re_**2)
    s_code = 4 * mu**2 / (1 - v**2)
    f, F = antiderivative_A(A)
    return [
        exact("dF/du = A for SymPy's antiderivative F", sp.diff(F, uu) - f),
        exact(
            "int_-v^v A du = F(v) - F(-v) = the page's form",
            (integral_A(A) - total).subs(v, V_OF_W),
        ),
        exact(
            "(3 mu^2/xi) int A du = s^2 sigma_form/sigma_T for the muon",
            pre.subs(xi, 1 - v**2) * total - s_code**2 * sigma_mu,
        ),
    ]


# ====================================================== the pion pairs
# These are from Sec. II A of Kłusek-Gawenda & Szczurek 2013 (PRC 87, 054908),
# as the TeX source of arXiv:1302.4204v2 writes them. Eqs. 2.1 to 2.3 are the
# three terms of the Born amplitude, and eq. 2.4 is their sum. Eq. 2.6 is its
# gauge invariance ("It is straightforward to show that"). The authors write
# the propagators with t and u, which they do not define.
_KGS_ARGS = r"\left( q_1, q_2, p_{\pi^+}, p_{\pi^-} \right) = "
KGS_C = (
    r"\mathcal{M}_{\lambda_1 \lambda_2}^{\pi,c} "
    + _KGS_ARGS
    + r"e^2 \sum 2 g^{\mu\nu} \varepsilon_\mu (\lambda_1) "
    r"\varepsilon_\nu (\lambda_2)"
)
KGS_T = (
    r"\mathcal{M}_{\lambda_1 \lambda_2}^{\pi,t} "
    + _KGS_ARGS
    + r"e^2 \sum \left(2 p_{\pi^-}^\mu - q_1^\mu\right) "
    r"\varepsilon_\mu(q_1,\lambda_1) \left(2 p_{\pi^+}^\nu - q_2^\nu\right) "
    r"\varepsilon_\nu(q_2,\lambda_2) \frac{1}{t-m_\pi^2}"
)
KGS_U = (
    r"\mathcal{M}_{\lambda_1 \lambda_2}^{\pi,u} "
    + _KGS_ARGS
    + r"e^2 \sum \left(2 p_{\pi^+}^\mu - q_1^\mu\right) "
    r"\varepsilon_\mu(q_1,\lambda_1) \left(2 p_{\pi^-}^\nu - q_2^\nu\right) "
    r"\varepsilon_\nu(q_2,\lambda_2) \frac{1}{u-m_\pi^2}"
)
KGS_SUM = (
    r"\mathcal{M}_{\lambda_1 \lambda_2}^\pi = "
    r"\mathcal{M}_{\lambda_1 \lambda_2}^{\pi,c} + "
    r"\mathcal{M}_{\lambda_1 \lambda_2}^{\pi,t} + "
    r"\mathcal{M}_{\lambda_1 \lambda_2}^{\pi,u}"
)
KGS_GAUGE = r"q_{1\mu} \mathcal{M}^{\pi,\mu \nu} = 0"
# These are from Sec. II B: the width of a resonance R (eq. 2.13), its
# Blatt-Weisskopf factor for J = 2 (eq. 2.14) and the text below eq. 2.14.
KGS_WIDTH = (
    r"\Gamma_R(W)= \Gamma_R "
    r"\frac{\sqrt{\frac{W^2}{4}-m_\pi^2}}{\sqrt{\frac{m_R^2}{4}-m_\pi^2}} "
    r"F^J\left(W,R\right)"
)
KGS_BW2 = (
    r"\frac{ \left(R p_R \right)^4 +3\left(R p_R\right)^2+9}"
    r"{ \left(R p\right)^4 +3\left(R p\right)^2+9}"
)
KGS_P = (
    r"p_R=\sqrt{\frac{m_R^2}{4}-m_\pi^2}",
    r"p=\sqrt{\frac{W^2}  {4}-m_\pi^2}",
    "and R = 1 fm.",
)
# These values are from PDG 2026, the listing of the f2(1270) (a PDF without
# TeX), transcribed as the listing prints them. Each page is the listing's own
# ("Page N" in its footer, the PDF's page). The fraction into pi pi is Gamma_1
# of the decay modes (p. 4) and of the fit (Gamma_1/Gamma on p. 8: 0.843 +0.028
# -0.010). The ratio of helicity 0 to helicity 2 in gamma gamma -> f2 -> pi pi
# is one measurement, in units of 1e-2.
F2_LISTING = {
    "mass": ("1275.4 ± 0.8 MeV", "OUR AVERAGE", "p. 1"),
    "width": ("186.6 +2.8 −2.2 MeV", "OUR FIT", "p. 2"),
    "mean width": ("185.8 +2.8 −2.1 MeV", "OUR AVERAGE", "p. 2"),
    "Gamma_gg": ("2.6 ± 0.5 keV", "OUR FIT", "p. 6"),
    "B_pipi": ("84.3 +2.8 −1.0 %", "OUR FIT", "pp. 4 and 8"),
    "helicity ratio": ("3.7 ± 0.3 +15.9 −2.9 × 10^-2", "UEHARA 08A", "p. 8"),
}
# These are from Mori et al. 2007 and Nakazawa et al. 2005 (Belle), the TeX
# sources of arXiv:0704.3538v1 and hep-ex/0412058v2. They hold the range of
# cos(theta*) of both papers, and the f0(980) of the first (abstract). They
# also hold the power law and the angular distribution of the second (Sec. 4
# and eq. 4). Nakazawa et al. write them with their macros, which the TeX
# defines. So the snippets hold the macros and their definitions (\costh is
# |cos theta*|, \highr is 3.0 GeV < W < 4.1 GeV).
MORI_TEXT = (
    r"region of $0.8~\GeV/c^2 < W < 1.5~\GeV/c^2$ and $|\cos \theta^*| < 0.6$",
    (
        r"A clear signal of the $f_0\lr{980}$ resonance is observed in "
        r"addition to the $f_2\lr{1270}$ resonance."
    ),
)
NAKAZAWA_TEXT = (
    r"\def \costh {|\cos\:\theta^{*}|}",
    r"\def \cosre {\costh < 0.6}",
    r"\def \highr {3.0\,{\rm GeV} < W < 4.1\,{\rm GeV}}",
    r"\def \sinf {\sin^{4}\:\theta^{*}}",
    r"\newcommand{\ValPIPowers}{-7.9 \pm 0.4 \pm 1.5}",
    (
        r"We find $n=\ValPIPowers$ for $\pipi$ and $\ValKKPowers$ for "
        r"$\KK$, for $\highr$."
    ),
    r"\frac{1}{\sigma_0} \frac{d\sigma}{d\costh}",
    r"= \frac{1.227}{\sinf}. \label{eq:sin4}",
    (
        r"These curves match the data well for $\highr$, but are more "
        r"shallow than the data for $W < 3.0\,{\rm GeV}$."
    ),
)


# The listing prints each value in the first row under the heading of its
# section, with its label after it. The mean width is the second row of its
# section. The fraction into pi pi is a row of the decay modes on its first
# page, and a fraction of 1 on its second page.
F2_COLUMNS = "DOCUMENT ID TECN COMMENT"
F2_HEADS = {
    "mass": "f2(1270) MASS VALUE ({unit}) EVTS",
    "width": "f2(1270) WIDTH VALUE ({unit}) EVTS",
    "mean width": None,
    "Gamma_gg": "VALUE ({unit}) EVTS",
    "B_pipi": "Γ1/Γ VALUE EVTS",
    "helicity ratio": "VALUE (units {unit})",
}
F2_MODE = "Γ1 π π ({row} ) {unit}"


def listed_rows(key):
    """The PDF repeats a bold row, so the heading and the label of the
    helicity ratio are in two snippets. The listing prints the fraction into
    pi pi as a share of 1 with the digits of the percentage, so the conversion
    keeps a last zero."""
    value, label, pages = F2_LISTING[key]
    *row, unit = value.replace("×", "").split()
    row = " ".join(row)
    pages = [int(n) for n in re.findall(r"\d+", pages)]
    head = F2_HEADS[key]
    if head is None:
        rows = [[f"{row} {label}"]]
    elif key == "B_pipi":
        share = " ".join(
            x[: x[0] in "+−"] + str(decimal.Decimal(x.lstrip("+−")).scaleb(-2))
            for x in row.split()
        )
        rows = [
            [F2_MODE.format(row=row, unit=unit)],
            [f"{head} {F2_COLUMNS} {share} {label}"],
        ]
    else:
        head = f"{head.format(unit=unit.replace('^', ''))} {F2_COLUMNS} {row}"
        rows = [
            [head, f"{row} {label}"]
            if key == "helicity ratio"
            else [f"{head} {label}"]
        ]
    if len(rows) != len(pages):
        raise ValueError(f"{key}: {len(pages)} pages for {len(rows)} rows")
    # The footer of a page prints its number.
    return [
        (page, [*snippets, f"https://pdg.lbl.gov Page {page} Created"])
        for page, snippets in zip(pages, rows)
    ]


def numbered(what, name, page, words, number, first, reach=80):
    """This check reads only the words before an equation and the number of
    the equation. It does not read the equation."""
    return in_pdf_order(what, name, page, words, number, first=first, gap=reach)


def book_eq(key, page):
    return numbered(
        f"the scan of the book has eq. {key} on p. {page}, after "
        f'"{LL_WORDS[key]}"',
        LL4_FILE,
        page,
        LL_WORDS[key],
        f"({key})",
        LL4_FIRST,
    )


def listed_tex(q):
    x, up, down = F2_LISTING[q][0].split()[:3]
    return f"{x}^{{{up}}}_ {{{down.replace('−', '-')}}}"


def find(pattern, pin):
    m = re.search(pattern, L.line(pin))
    if m is None:
        raise LookupError(f"no match of {pattern[:60]} in the line of {pin}")
    return m.groups()


# -------------------------------------------------------- the pion symbols
e_, Ap, Mb, dU = sp.symbols("e A_pi Mbar dU", positive=True)
Jf, Gf, Ggg, Bpp, Bpm = sp.symbols(
    "J Gamma Gamma_gg B_pipi B_pm", positive=True
)
Mf, Wf, GW, Rf, pf, pRf = sp.symbols("M W Gamma_W R p p_R", positive=True)
mpi, s0f, S2, FJ = sp.symbols("m_pi s_0 sigma_f2 F_J", positive=True)
r_ = sp.Symbol("r", positive=True)
# With tan(theta/2) = r, the cosine and sine of the angle in the cm frame of
# the photons are rational.
COS_R = (1 - r_**2) / (1 + r_**2)
SIN_R = 2 * r_ / (1 + r_**2)


@functools.cache
def code_constants():
    defs = dict(
        re.findall(r"\ncomptime (\w+): Float64 = ([^#\n]*)", code_text())
    )
    used = {
        n
        for expr in defs.values()
        for n in re.findall(r"\b[A-Z_][A-Z0-9_]*\b", expr)
    } - set(defs)
    used |= {"MASS_E", "MASS_PI", "SIGMA_T"}
    out = dict(mojo_constants.read(sorted(used)))
    for name, expr in defs.items():
        out[name] = sp.sympify(expr.strip(), locals=dict(out), rational=True)
    return out


# ----------------------------------------------------- the Born amplitude
VECTORS = {"p_-": "Pm", "p_+": "Pp", "q_1": "Q1", "q_2": "Q2"}


def four_vector(text, vecs):
    for token, name in VECTORS.items():
        text = text.replace(token, f" {name} ")
    expr = sp.sympify(re.sub(r"(\d)\s*([A-Z])", r"\1*\2", text))
    syms = [sp.Symbol(n) for n in VECTORS.values()]
    if expr.free_symbols - set(syms):
        raise ValueError(f"not a combination of the momenta: {text}")
    coef = {q: expr.coeff(q) for q in syms}
    if sp.expand(expr - sum(c * q for q, c in coef.items())) != 0:
        raise ValueError(f"not linear in the momenta: {text}")
    return [sum(coef[q] * vecs[str(q)][i] for q in syms) for i in range(4)]


def amplitude(terms, vecs, e1, e2, m2, mand=None):
    total = 0
    for num, den in terms:
        if den is None:
            m = re.fullmatch(r"(-?)(\d*)g\^\{\\mu\\nu\}", num)
            sign = -1 if m.group(1) else 1
            total += sign * int(m.group(2) or 1) * mdot(e1, e2)
            continue
        factors = re.findall(r"\(([^()]*)\)", num)
        if "".join(f"({f})" for f in factors) != num:
            raise ValueError(num)
        value = 1
        for f in factors:
            (index,) = set(re.findall(r"\^\\(mu|nu)", f))
            q = four_vector(re.sub(r"\^\\(mu|nu)", "", f), vecs)
            value *= mdot(q, e1 if index == "mu" else e2)
        sq = re.fullmatch(r"\((.*)\)\^2 - m_\\pi\^2", den)
        if sq:
            q = four_vector(sq.group(1), vecs)
            total += value / (mdot(q, q) - m2)
        else:
            tu = re.fullmatch(r"([tu])-m_\\pi\^2", den)
            total += value / (mand[tu.group(1)] - m2)
    return total


def readme_amplitude():
    head = r"\mathcal M = e^2\varepsilon_{1\mu}\varepsilon_{2\nu}\left["
    eq = L.display(head)
    tail = r"\right]."
    if not (eq.startswith(head) and eq.endswith(tail)):
        raise ValueError(eq)
    terms = []
    for term in latex.split_top(eq[len(head) : -len(tail)], " + "):
        term = term.strip()
        if term.startswith(r"\frac{"):
            num = latex.between(term, r"\frac{", "}{")
            terms.append((num, term[len(r"\frac{" + num + "}{") : -1]))
        else:
            terms.append((term, None))
    return terms


def kgs_term(tex):
    """The polarizations eps_mu(q_1, lambda_1) and eps_nu(q_2, lambda_2) of
    Kłusek-Gawenda & Szczurek are the page's eps_1 and eps_2."""
    t = re.sub(r"\s+", "", tex).split(re.sub(r"\s+", "", _KGS_ARGS), 1)[1]
    if not t.startswith(r"e^2\sum"):
        raise ValueError(t)
    t = t[len(r"e^2\sum") :]
    for old, new in (
        (r"\left(", "("),
        (r"\right)", ")"),
        (r"p_{\pi^-}", "p_-"),
        (r"p_{\pi^+}", "p_+"),
        (r"\varepsilon_\mu(q_1,\lambda_1)", ""),
        (r"\varepsilon_\nu(q_2,\lambda_2)", ""),
        (r"\varepsilon_\mu(\lambda_1)", ""),
        (r"\varepsilon_\nu(\lambda_2)", ""),
    ):
        t = t.replace(old, new)
    if r"\frac{1}{" not in t:
        return t, None
    num, den = t.split(r"\frac{1}{")
    if not den.endswith("}"):
        raise ValueError(den)
    return num, den[:-1]


def cm_kinematics():
    E = sp.Symbol("E", positive=True)
    c_, s_ = COS_R, SIN_R
    vecs = {
        "Q1": (E, 0, 0, E),
        "Q2": (E, 0, 0, -E),
        "Pm": (E, E * v * s_, 0, E * v * c_),
        "Pp": (E, -E * v * s_, 0, -E * v * c_),
    }
    return vecs, E**2 * (1 - v**2)


def readme_M2():
    eq = L.display(r"\frac{1}{4}\sum\vert\mathcal M\vert^2 = 2e^4A_\pi(u)")
    first, adef = latex.parts(eq)
    left, right = latex.sides(first)
    if left != r"\frac{1}{4}\sum\vert\mathcal M\vert^2":
        raise ValueError(left)
    mean = L.to_sympy(right, {"e": e_, r"A_\pi(u)": Ap})
    head, A = latex.sides(adef)
    if head != r"A_\pi(u)":
        raise ValueError(head)
    return mean, L.to_sympy(A, {r"\xi": xi, "u": uu})


def readme_hel():
    eq = L.display(r"\vert\mathcal M_0\vert^2 = \frac{4e^4\xi^2}{(1 - u^2)^2}")
    out = []
    for part, left in zip(
        latex.parts(eq),
        (r"\vert\mathcal M_0\vert^2", r"\vert\mathcal M_2\vert^2"),
    ):
        lhs, right = latex.sides(part)
        if lhs != left:
            raise ValueError(lhs)
        out.append(L.to_sympy(right, {"e": e_, r"\xi": xi, "u": uu}))
    return out


LINEAR = ((0, 1, 0, 0), (0, 0, 1, 0))
CIRC_P = tuple(q / sp.sqrt(2) for q in (0, 1, sp.I, 0))
CIRC_M = tuple(q / sp.sqrt(2) for q in (0, 1, -sp.I, 0))


def at_cm(expr):
    return expr.subs(xi, 1 - v**2).subs(uu, v * COS_R)


@derivation("gg.piamp")
def check_piamp():
    """The page's amplitude is the sum of Kłusek-Gawenda & Szczurek's eqs. 2.1
    to 2.3, with t = (q_1 - p_-)^2 and u = (q_1 - p_+)^2, and it is gauge
    invariant, as their eq. 2.6 states.
    The TeX holds the terms. With eps_1 -> q_1 and with t and u swapped, M is
    not 0. So only the page's t and u are gauge invariant."""
    page = readme_amplitude()
    kgs = [kgs_term(tex) for tex in (KGS_C, KGS_T, KGS_U)]
    comps = {
        n: sp.symbols(f"{n}_0:4", real=True)
        for n in ("Q1", "Q2", "Pm", "Pp", "a", "b")
    }
    vecs = {n: comps[n] for n in ("Q1", "Q2", "Pm", "Pp")}
    m2 = sp.Symbol("m2", positive=True)
    q1m = [a - b for a, b in zip(vecs["Q1"], vecs["Pm"])]
    q1p = [a - b for a, b in zip(vecs["Q1"], vecs["Pp"])]
    mand = {"t": mdot(q1m, q1m), "u": mdot(q1p, q1p)}
    ea, eb = comps["a"], comps["b"]
    general = amplitude(page, vecs, ea, eb, m2)
    cm, m2_cm = cm_kinematics()
    gauge1 = amplitude(page, cm, cm["Q1"], eb, m2_cm)
    gauge2 = amplitude(page, cm, ea, cm["Q2"], m2_cm)
    cm_t = mdot(*[[a - b for a, b in zip(cm["Q1"], cm["Pm"])]] * 2)
    cm_u = mdot(*[[a - b for a, b in zip(cm["Q1"], cm["Pp"])]] * 2)
    kgs_swap = amplitude(kgs, cm, cm["Q1"], eb, m2_cm, {"t": cm_u, "u": cm_t})
    return [
        in_source(
            "eqs. 2.1 to 2.4 and 2.6 of Kłusek-Gawenda & Szczurek",
            KGS,
            KGS_C,
            KGS_T,
            KGS_U,
            KGS_SUM,
            KGS_GAUGE,
        ),
        Result(
            "the page's terms: contact, then t and u",
            [d is None for _, d in page] == [True, False, False]
            and [d is None for _, d in kgs] == [True, False, False],
            f"{len(page)} terms",
        ),
        exact(
            "the page's M = eqs. 2.1 + 2.2 + 2.3 (2.4), at t = (q_1 - p_-)^2 "
            "and u = (q_1 - p_+)^2, in any frame",
            general - amplitude(kgs, vecs, ea, eb, m2, mand),
        ),
        exact("gauge invariance: eps_1 -> q_1 gives M = 0", gauge1),
        exact("gauge invariance: eps_2 -> q_2 gives M = 0", gauge2),
        exact_fails(
            "with t and u swapped, eps_1 -> q_1 does not give 0", kgs_swap
        ),
    ]


@derivation("gg.piM2")
def check_piM2():
    """The mean of |M|^2 over the polarizations of the photons is
    2 e^4 A_pi(u)."""
    terms = readme_amplitude()
    mean, A = readme_M2()
    cm, m2 = cm_kinematics()
    total = sum(
        amplitude(terms, cm, a, b, m2) ** 2 for a in LINEAR for b in LINEAR
    )
    page = at_cm(mean.subs(Ap, A) / e_**4)
    return [
        exact(
            "(1/4) sum of |M|^2/e^4 over linear polarizations = 2 A_pi",
            total / 4 - page,
        ),
    ]


@derivation("gg.pihel")
def check_pihel():
    """The page's |M_0|^2 and |M_2|^2 are the squared amplitudes of total
    helicity 0 and 2, and A_pi is their sum over 4 e^4.
    The photon along +z has the polarization (0, 1, i, 0)/2^(1/2), helicity
    +1. The other photon moves along -z, so (0, 1, -i, 0)/2^(1/2) gives
    J_z = 0 and (0, 1, i, 0)/2^(1/2) gives J_z = 2. With the helicities -1, the
    same follows (parity)."""
    terms = readme_amplitude()
    M0, M2 = readme_hel()
    _, A = readme_M2()
    cm, m2 = cm_kinematics()
    amp0 = amplitude(terms, cm, CIRC_P, CIRC_M, m2)
    amp2 = amplitude(terms, cm, CIRC_P, CIRC_P, m2)
    sq = lambda a: sp.cancel(sp.expand(a * sp.conjugate(a)))
    return [
        exact(
            "|M(J_z = 0)|^2/e^4 = the page's |M_0|^2/e^4",
            sq(amp0) - at_cm(M0 / e_**4),
        ),
        exact(
            "|M(J_z = 2)|^2/e^4 = the page's |M_2|^2/e^4",
            sq(amp2) - at_cm(M2 / e_**4),
        ),
        exact(
            "A_pi = (|M_0|^2 + |M_2|^2)/(4 e^4)", (M0 + M2) / (4 * e_**4) - A
        ),
    ]


def readme_piA():
    eq = L.display(r"s^2\frac{d\sigma_B}{du} = ")
    left, right = latex.sides(eq)
    tail = r"\thinspace A_\pi(u)."
    if left != r"s^2\frac{d\sigma_B}{du}" or not right.endswith(tail):
        raise ValueError(eq)
    pre = L.to_sympy(right[: -len(tail)], {r"\mu": mu, r"\xi": xi})
    return pre, readme_M2()[1]


def readme_cm_rules():
    # The page has this formula in two spans, because an inline span holds at
    # most 60 characters.
    left = r"d\sigma/d\Omega"
    right = r"= v\langle\vert\mathcal M\vert^2\rangle/(64\pi^2s)"
    L.line(f"${left}$ ${right}$")
    dsdo = f"{left} {right}"
    domega = L.inline(r"d\Omega = 2\pi\thinspace du/v")
    charge = L.inline(r"e^2 = 4\pi\alpha")
    f = L.to_sympy(
        rhs(dsdo),
        {"v": v, r"\langle\vert\mathcal M\vert^2\rangle": Mb, "s": s},
    )
    dO = sp.diff(L.to_sympy(rhs(domega), {"du": dU, "v": v}), dU)
    return f, dO, L.to_sympy(rhs(charge), {r"\alpha": al})


@derivation("gg.pidsdu")
def check_pidsdu():
    """In the code's units, s^2 dsigma_B/du = (3 mu^2/(2 xi)) A_pi(u)."""
    f, dO, e2 = readme_cm_rules()
    mean, _ = readme_M2()
    pre, _ = readme_piA()
    dsdu = (f * dO).subs(Mb, mean).subs(e_, sp.sqrt(e2))
    s_phys = 4 * mu**2 * me**2 / xi
    sigma_T = sp.Rational(8, 3) * sp.pi * (al / me) ** 2
    code = (s_phys / me**2) ** 2 * dsdu.subs(s, s_phys) / sigma_T
    return [
        exact(
            "dsigma/du = pi alpha^2 A_pi/s from the page's rules",
            dsdu - sp.pi * al**2 * Ap / s,
        ),
        exact(
            "s^2 dsigma_B/du/sigma_T at s = 4 mu^2/xi = (3 mu^2/(2 xi)) A_pi",
            code - pre * Ap,
        ),
    ]


def readme_piAint():
    eq = L.display(r"\int_{-v}^{v}A_\pi(u)\thinspace du = 2v(2 - v^2)")
    left, right = latex.sides(eq)
    if left != r"\int_{-v}^{v}A_\pi(u)\thinspace du":
        raise ValueError(left)
    return L.to_sympy(right, {"v": v})


@derivation("gg.piAint")
def check_piAint():
    """The integral of A_pi over u is 2v(2 - v^2) - (1 - v^4) L, with
    L = ln((1 + v)/(1 - v))."""
    _, A = readme_piA()
    total = readme_piAint()
    f, F = antiderivative_A(A)
    return [
        exact("dF/du = A_pi for SymPy's antiderivative F", sp.diff(F, uu) - f),
        exact(
            "int_-v^v A_pi du = F(v) - F(-v) = the page's form",
            (integral_A(A) - total).subs(v, V_OF_W),
        ),
        Result(
            "A_pi is even in u (both pions have the same distribution)",
            sp.simplify(A - A.subs(uu, -uu)) == 0,
            "A_pi(u) - A_pi(-u) = 0",
        ),
    ]


# ------------------------------------------------------- the f2(1270)
def readme_F():
    eq = L.display(r"\frac{d\sigma}{du} = F(s)\frac{d\sigma_B}{du}")
    first, fdef = latex.parts(eq)
    if first != (
        r"\frac{d\sigma}{du} = F(s)\frac{d\sigma_B}{du} + "
        r"\frac{d\sigma_{f_2}}{du}"
    ):
        raise ValueError(first)
    left, right = latex.sides(fdef)
    if left != "F(s)":
        raise ValueError(left)
    return L.to_sympy(right, {"s": s, "s_0": s0f})


def readme_f2ang():
    eq = L.display(r"\frac{d\sigma_{f_2}}{du} = ")
    left, right = latex.sides(eq)
    if left != r"\frac{d\sigma_{f_2}}{du}":
        raise ValueError(left)
    return L.to_sympy(right, {r"\sigma_{f_2}": S2, "v": v, "u": uu})


def readme_f2sigma():
    eq = L.display(r"\sigma_{f_2} = \frac{8\pi(2J + 1)")
    first, bdef = latex.parts(eq)
    left, right = latex.sides(first)
    if left != r"\sigma_{f_2}":
        raise ValueError(left)
    tokens = {
        "J": Jf,
        r"\Gamma_{\gamma\gamma}": Ggg,
        "B_{+-}": Bpm,
        r"\Gamma(W)": GW,
        "M": Mf,
        "W": Wf,
    }
    blhs, brhs = latex.sides(bdef)
    if blhs != "B_{+-}":
        raise ValueError(blhs)
    return L.to_sympy(right, tokens), L.to_sympy(brhs, {r"B_{\pi\pi}": Bpp})


def readme_f2width():
    eq = L.display(r"\Gamma(W) = \Gamma\left(")
    first, pdef = latex.parts(eq)
    left, right = latex.sides(first)
    if left != r"\Gamma(W)":
        raise ValueError(left)
    tokens = {r"\Gamma": Gf, "p_R": pRf, "p": pf, "M": Mf, "W": Wf, "R": Rf}
    plhs, prhs = latex.sides(pdef)
    if plhs != "p":
        raise ValueError(plhs)
    return (
        L.to_sympy(right, tokens),
        L.to_sympy(prhs, {"W": Wf, r"m_\pi": mpi}),
    )


def readme_f2low():
    eq = L.display(r"\int\sigma_{f_2}\thinspace dW^2 = ")
    left, right = latex.sides(eq)
    if left != r"\int\sigma_{f_2}\thinspace dW^2":
        raise ValueError(left)
    tokens = {"J": Jf, r"\Gamma_{\gamma\gamma}": Ggg, "B_{+-}": Bpm, "M": Mf}
    return L.to_sympy(right, tokens)


def readme_peak():
    peak = L.inline(r"8\pi(2J + 1)\Gamma_{\gamma\gamma}B_{+-}/(M^2\Gamma)")
    tokens = {
        "J": Jf,
        r"\Gamma_{\gamma\gamma}": Ggg,
        "B_{+-}": Bpm,
        "M": Mf,
        r"\Gamma": Gf,
    }
    (nb,) = find(r"\$, which is ([\d.]+) nb\.", peak)
    return L.to_sympy(peak, tokens), nb


@derivation("gg.pimodel")
def check_pimodel():
    """The page's F(s) is 1 near the threshold and falls as (s_0/s)^2 at
    large s. The fit of the model to the data gives the page's numbers
    (fit_results)."""
    F = readme_F()
    out = [
        Result(
            "F(s) -> 1 at s << s_0, and F (s/s_0)^2 -> 1 at s >> s_0",
            sp.limit(F, s, 0) == 1
            and sp.limit(F * (s / s0f) ** 2, s, sp.oo) == 1,
            f"F = {F}",
        ),
    ]
    return out + fit_results()


@derivation("gg.f2ang")
def check_f2ang():
    """The f2 of helicity 2 decays with |Y_2^2(theta, phi)|^2:
    dsigma_f2/du = (15/16) sigma_f2 (v^2 - u^2)^2/v^5, which integrates to
    sigma_f2. Its share at |cos theta| < 0.6 is 0.884."""
    f = readme_f2ang()
    ph = sp.Symbol("phi", real=True)
    Y = sp.expand_func(sp.Ynm(2, 2, th, ph))
    dist = sp.simplify(2 * sp.pi * Y * sp.conjugate(Y))
    from_y = S2 * dist.subs(sp.sin(th), sp.sqrt(1 - (uu / v) ** 2)) / v
    share = (
        sp.integrate(
            f.subs(uu, v * c), (c, -sp.Rational(3, 5), sp.Rational(3, 5))
        )
        * v
        / S2
    )
    (printed,) = find(
        r"and ([\d.]+) of \$\\sigma_\{f_2\}\$",
        r"the integral of $A_\pi$ from $-0.6{v}$ to $0.6{v}$",
    )
    return [
        exact(
            "2 pi |Y_2^2|^2 = (15/16) sin^4(theta)",
            dist - sp.Rational(15, 16) * sp.sin(th) ** 4,
        ),
        exact("dsigma_f2/du = sigma_f2 2 pi |Y_2^2|^2/v", f - from_y),
        exact(
            "int_-v^v dsigma_f2/du du = sigma_f2",
            sp.integrate(f, (uu, -v, v)) - S2,
        ),
        Result(
            f"the share at |cos theta| < 0.6: {printed}",
            rounds_to(share, printed),
            f"{float(share):.6f}",
        ),
    ]


PARAMETERS_HEAD = "| Parameter | Value | Source |"
PARAMETERS = {
    "$M$": ("F2_MASS", "GeV"),
    r"$\Gamma$": ("F2_WIDTH", "GeV"),
    r"$\Gamma_{\gamma\gamma}$": ("F2_GAMMA_GAMMA", "keV"),
    r"$B_{\pi\pi}$": ("F2_B_PIPI", ""),
    "$R$": ("F2_RADIUS", "fm"),
    "$s_0$": ("PION_S0", "GeV²"),
}


def page_parameters():
    K = code_constants()
    unit = {
        "GeV": 1,
        "GeV²": 1,
        "keV": sp.Rational(1, 10**6),
        "": 1,
        "fm": sp.Rational(1, 10**13) / K["HBARC"],
    }
    out, rows = {}, L.table(PARAMETERS_HEAD)
    for name, value, _ in rows:
        code, u_ = PARAMETERS[name]
        number, given = re.fullmatch(r"([\d.]+) ?(\S*)", value).groups()
        if given != u_:
            raise ValueError(f"{name}: {value}")
        out[code] = sp.Rational(number) * unit[u_]
    return out, rows


@derivation("gg.f2sigma")
def check_f2sigma():
    """At W = M, the page's sigma_f2 is the page's peak, 236 nb, with J = 2
    and (hbar c)^2.
    The table's parameters are the code's constants and PDG 2026's values (the
    listing, transcribed in F2_LISTING and read from its PDF). B_+- = (2/3)
    B_pipi follows from
    isospin: it is the share of pi+ pi- in the pi pi state of isospin 0."""
    sig, Bdef = readme_f2sigma()
    peak, nb = readme_peak()
    K = code_constants()
    par, rows = page_parameters()
    at_peak = sig.subs({Wf: Mf, GW: Gf})
    hbarc_cm = K["HBARC"]
    peak_nb = (
        peak.subs({Bpm: Bdef, Jf: 2}).subs(
            {
                Ggg: par["F2_GAMMA_GAMMA"],
                Bpp: par["F2_B_PIPI"],
                Mf: par["F2_MASS"],
                Gf: par["F2_WIDTH"],
            }
        )
        * hbarc_cm**2
        * 10**33
    )
    code_ok = all(par[n] == K[n] for n in par)
    sources = []
    for name, value, source in rows:
        m = re.fullmatch(
            r"PDG 2026: ([\d.]+)(?: ± [\d.]+)? (MeV|keV|%), our (average|fit)",
            source,
        )
        if m is None:
            continue
        number, unit, kind = m.groups()
        scale = {"MeV": sp.Rational(1, 1000), "keV": sp.Rational(1, 10**6)}
        code = PARAMETERS[name][0]
        given = sp.Rational(number) * scale.get(unit, sp.Rational(1, 100))
        value, label, _ = F2_LISTING[LISTED[code]]
        listed = (value.split()[0], value.split()[-1], label)
        sources.append(
            (
                code,
                given == par[code],
                kind,
                listed == (number, unit, "OUR " + kind.upper()),
            )
        )
    cg = sum(CG(1, m1, 1, -m1, 0, 0).doit() ** 2 for m1 in (1, -1))
    widths = (listed_tex("width"), listed_tex("mean width"))
    out = [
        exact(
            "sigma_f2 at W = M, Gamma(M) = Gamma: the page's peak",
            at_peak - peak,
        ),
        Result(
            f"the peak: {nb} nb",
            rounds_to(float(peak_nb), nb),
            f"{float(peak_nb):.2f} nb",
        ),
        Result(
            "the table's values = the code's constants (F2_*, PION_S0)",
            code_ok and len(par) == len(PARAMETERS),
            ", ".join(f"{n} = {float(par[n]):.6g}" for n in par),
        ),
        Result(
            "the table's PDG values = its values: M, Gamma, Gamma_gg, B_pipi",
            [c for c, _, _, _ in sources]
            == ["F2_MASS", "F2_WIDTH", "F2_GAMMA_GAMMA", "F2_B_PIPI"]
            and all(ok for _, ok, _, _ in sources),
            ", ".join(f"{c} ({k})" for c, _, k, _ in sources),
        ),
        Result(
            "the table's PDG values are the listing's (value, unit, fit or "
            "average)",
            len(sources) == 4 and all(agree for _, _, _, agree in sources),
            ", ".join(F2_LISTING[LISTED[c]][0] for c, _, _, _ in sources),
        ),
        Result(
            "the page quotes the fit's width and the mean width",
            all(L.text().count(f"${w}$ MeV") == 1 for w in widths),
            ", ".join(widths),
        ),
        Result(
            "isospin: pi+ pi- is 2/3 of the pi pi state of I = 0",
            cg == Bdef / Bpp,
            f"sum of CG^2 = {cg}",
        ),
    ]
    out += [
        in_pdf(
            f"the PDF of the listing prints this {key} on p. {page}: "
            f"{F2_LISTING[key][0]} ({F2_LISTING[key][1]})",
            PDG_F2,
            page,
            *snippets,
        )
        for key in F2_LISTING
        for page, snippets in listed_rows(key)
    ]
    (ratio,) = find(
        r"PDG 2026 gives ([\d.]+) for the ratio of helicity 0 to helicity 2",
        "for the ratio of helicity 0 to helicity 2",
    )
    listed = F2_LISTING["helicity ratio"][0]
    out.append(
        Result(
            f"the page's helicity ratio {ratio} is PDG's",
            sp.Rational(ratio) == sp.Rational(listed.split()[0]) / 100
            and listed.endswith("× 10^-2"),
            f"{listed} ({F2_LISTING['helicity ratio'][1]})",
        )
    )
    return out


@derivation("gg.f2width")
def check_f2width():
    """The page's Blatt-Weisskopf factor is Kłusek-Gawenda & Szczurek's
    eq. 2.14 for J = 2, and the page's Gamma(W) is their eq. 2.13 times
    (p/p_R)^4 M/W. The page's p is beta W/2."""
    width, pW = readme_f2width()
    on_shell = {mpi: Wf * sp.sqrt(1 - v**2) / 2}
    p_W = pW.subs(on_shell)
    bw = width / (Gf * (pf / pRf) ** 5 * Mf / Wf)
    kgs_bw = L.to_sympy(KGS_BW2, {"R": Rf, "p_R": pRf, "p": pf})
    kgs = L.to_sympy(
        KGS_WIDTH.split("=", 1)[1],
        {
            r"\Gamma_R": Gf,
            "W": Wf,
            r"m_\pi": mpi,
            "m_R": Mf,
            r"F^J(W,R)": FJ,
        },
    )
    kgs = kgs.subs(FJ, kgs_bw).subs({pf: pW, pRf: pW.subs(Wf, Mf)})
    mine = width.subs({pf: pW, pRf: pW.subs(Wf, Mf)})
    ratio = (pW / pW.subs(Wf, Mf)) ** 4 * Mf / Wf
    return [
        in_source(
            "eqs. 2.13 and 2.14 (J = 2), p, p_R and R = 1 fm",
            KGS,
            KGS_WIDTH,
            KGS_BW2,
            *KGS_P,
        ),
        exact(
            "the page's p at m_pi^2 = W^2 (1 - beta^2)/4 is beta W/2",
            p_W - v * Wf / 2,
        ),
        exact("the page's factor = eq. 2.14 for J = 2", bw - kgs_bw),
        exact(
            "the page's Gamma(W) = eq. 2.13 times (p/p_R)^4 M/W",
            mine - kgs * ratio,
        ),
    ]


@derivation("gg.f2low")
def check_f2low():
    """For a narrow f2, the integral of sigma_f2 over W^2 is Low's formula.
    Over the peak, Gamma(W) = Gamma and the factor 1/W^2 is 1/M^2."""
    sig, _ = readme_f2sigma()
    low = readme_f2low()
    xw = sp.Symbol("x_W", real=True)
    narrow = sig.subs(GW, Gf).subs(Wf, sp.sqrt(xw)) * xw / Mf**2
    total = sp.integrate(narrow, (xw, -sp.oo, sp.oo))
    return [
        exact("int sigma_f2 dW^2 (narrow) = Low's formula", total - low),
    ]


# ------------------------------------------------------ the fit to the data
DATA_HEAD = (
    r"| Data set | Record | $W$ from (GeV) | to (GeV) | Points | "
    r"Data (nb GeV) | Model (nb GeV) | $\chi^2$ |"
)
COS_MAX = sp.Rational(3, 5)  # the data's |cos(theta)| < 0.6


@functools.cache
def pion_model():
    K = code_constants()
    par, _ = page_parameters()
    nb = 10**33
    F = readme_F()
    pre, A = readme_piA()
    _, Fa = antiderivative_A(A)
    f = readme_f2ang()
    sig, Bdef = readme_f2sigma()
    width, pW = readme_f2width()
    vals = {
        Mf: par["F2_MASS"],
        Gf: par["F2_WIDTH"],
        Ggg: par["F2_GAMMA_GAMMA"],
        Bpp: par["F2_B_PIPI"],
        Rf: par["F2_RADIUS"],
        mpi: K["MASS_PI"],
    }
    gw = width.subs({pf: pW, pRf: pW.subs(Wf, Mf)})
    sigma_f2 = sig.subs({Bpm: Bdef, Jf: 2, GW: gw}) * K["HBARC"] ** 2 * nb
    f2 = sp.lambdify(Wf, sigma_f2.subs(vals), "numpy")
    share = float(
        sp.integrate(f.subs(uu, v * c), (c, -COS_MAX, COS_MAX)) * v / S2
    )
    mu_pi = K["MASS_PI"] / K["MASS_E"]
    Wv = sp.Symbol("W_", positive=True)
    s_me = Wv**2 / K["MASS_E"] ** 2
    xi_W = 4 * mu_pi**2 / s_me
    v_W = sp.sqrt(1 - xi_W)
    band = Fa.subs(uu, COS_MAX * v) - Fa.subs(uu, -COS_MAX * v)
    born_expr = (
        K["SIGMA_T"] * nb / s_me**2 * pre.subs(mu, mu_pi).subs(xi, xi_W)
    ) * band.subs(v, v_W)
    born = sp.lambdify(Wv, born_expr, "numpy")
    Ff = sp.lambdify((s, s0f), F, "numpy")

    def model(W, s0):
        W = np.asarray(W, float)
        return Ff(W * W, s0) * born(W) + share * f2(W)

    return dict(
        born=born,
        f2=f2,
        share=share,
        F=Ff,
        model=model,
        s0=float(par["PION_S0"]),
    )


def record_rows(ins, table, reaction="GAMMA GAMMA --> PI+ PI-"):
    rec = latex.hepdata(ins)
    if rec is None or table not in rec:
        return None
    (block,) = [b for b in rec[table] if b[0] == reaction]
    return block[1], [[float(q.rstrip("%")) for q in r] for r in block[2]]


def record_qualifiers(ins, table):
    files = sorted(latex.HEPDATA.glob(f"HEPData-{ins}-v*csv.tgz"))
    if not files:
        return None
    with tarfile.open(files[-1]) as tar:
        member = [
            m for m in tar.getmembers() if m.name.endswith(f"/{table}.csv")
        ]
        text = tar.extractfile(member[0]).read().decode("utf-8")
    return [q for q in text.splitlines() if q.startswith("#: ")]


def records_results(P):
    out = []
    for name, ins, table, rows in P.SETS:
        what = f"{name}: HEPData {ins} {table}"
        got = record_rows(ins, table)
        if got is None:
            out.append(absent(what, f"HEPData-{ins}", latex.HEPDATA))
            continue
        header, rec = got
        err = ["total +"] if len(rows[0]) == 3 else ["stat +", "sys +"]
        cols = [0, header.index("SIG [NB]")] + [header.index(e) for e in err]
        ok = len(rec) == len(rows) and all(
            np.allclose([r[k] for k in cols], m, rtol=1e-9, atol=0)
            for r, m in zip(rec, rows)
        )
        # The record of Mori et al. states no range of cos(theta*). Their paper
        # states it (MORI_TEXT).
        cos = [q for q in record_qualifiers(ins, table) if "COS(THETA" in q]
        ok_cos = ins == "ins749358" or (
            cos and all(re.search(r"(<|-) ?0\.6", q) for q in cos)
        )
        out.append(
            Result(
                what + ", |cos theta*| < 0.6",
                ok and bool(ok_cos),
                f"{len(rec)} rows; {' '.join(cos) or 'no qualifier'}",
            )
        )
    return out


def weighted_slope(W, sig, err, born):
    """The weight of a point is sig/err, the inverse of the error of the
    logarithm."""
    lw = sig / err
    Amat = np.vstack([np.log(W * W), np.ones_like(W)]).T * lw[:, None]
    return np.linalg.lstsq(Amat, np.log(sig / born) * lw, rcond=None)[0][0]


def fit_tables(s0=None):
    """The fit varies only s_0."""
    P = latex.measured("pion_pairs")
    Mdl = pion_model()
    s0 = Mdl["s0"] if s0 is None else s0
    out = []
    for name, ins, table, rows in P.SETS:
        W, sig, err = P.points(rows)
        mod = Mdl["model"](W, s0)
        out.append(
            dict(
                name=name,
                ins=ins,
                table=table,
                W=W,
                sig=sig,
                err=err,
                model=mod,
                chi2=float(np.sum(((mod - sig) / err) ** 2)),
            )
        )
    return out


def table_results(sets):
    P = latex.measured("pion_pairs")
    rows = L.table(DATA_HEAD)
    bad = []
    for cells, d in zip(rows, sets):
        name, record, lo, hi, npts, data, model, chi2 = cells
        ok = (
            name == d["name"]
            and record == f"{d['ins']}, Table {d['table'][5:]}"
            and rounds_to(d["W"][0], lo)
            and rounds_to(d["W"][-1], hi)
            and int(npts) == len(d["W"])
            and rounds_to(P.trapezoid(d["W"], d["sig"]), data)
            and rounds_to(P.trapezoid(d["W"], d["model"]), model)
            and rounds_to(d["chi2"], chi2)
        )
        if not ok:
            bad.append(name)
    return Result(
        "the table of the data sets: ranges, points, integrals and chi^2 at "
        "the page's s_0",
        len(rows) == len(sets) and not bad,
        ", ".join(bad) or f"{len(rows)} sets",
    )


def fit_results():
    from scipy.optimize import minimize_scalar

    P = latex.measured("pion_pairs")
    Mdl = pion_model()
    sets = fit_tables()
    out = records_results(P)
    out.append(table_results(sets))

    def chi2(s0):
        return sum(d["chi2"] for d in fit_tables(s0))

    best = minimize_scalar(
        chi2, bounds=(1.0, 1.6), method="bounded", options={"xatol": 1e-8}
    )
    tot, npts, s0_best, s0_page, dchi = find(
        r"\$\\chi\^2\$ is (\d+) for the (\d+) points\. The best \$s_0\$ is "
        r"([\d.]+) GeV², and \$s_0 = ([\d.]+)\$ GeV² raises \$\\chi\^2\$ by "
        r"less than ([\d.]+)\.",
        r"The fit varies only $s_0$",
    )
    at_page = sum(d["chi2"] for d in sets)
    out.append(
        Result(
            f"chi^2 = {tot} for {npts} points; best s_0 = {s0_best}; "
            f"s_0 = {s0_page} adds < {dchi}",
            rounds_to(at_page, tot)
            and int(npts) == sum(len(d["W"]) for d in sets)
            and rounds_to(best.x, s0_best)
            and float(s0_page) == Mdl["s0"]
            and at_page - best.fun < float(dchi),
            f"chi^2 {at_page:.2f}, best s_0 {best.x:.5f} "
            f"(chi^2 {best.fun:.2f})",
        )
    )
    peaks = find(
        r"peak at (\d+), (\d+) and (\d+) nb \(Mark II, CELLO and Mori et "
        r"al\.\)\. The model peaks at (\d+) nb, at \$W\$ = ([\d.]+) GeV\.",
        "The three sets that cover it peak at",
    )
    top = minimize_scalar(
        lambda w: -Mdl["model"](w, Mdl["s0"]),
        bounds=(1.1, 1.45),
        method="bounded",
        options={"xatol": 1e-7},
    )
    maxima = [float(d["sig"].max()) for d in sets[:3]]
    out.append(
        Result(
            "the peaks of the data and of the model near the f2: "
            + ", ".join(peaks),
            all(rounds_to(m, q) for m, q in zip(maxima, peaks[:3]))
            and rounds_to(-top.fun, peaks[3])
            and rounds_to(top.x, peaks[4]),
            f"data {maxima}, model {-top.fun:.2f} nb at {top.x:.4f} GeV",
        )
    )
    a1, a2, b1, b2 = map(
        float,
        find(
            r"the data lie above the model between ([\d.]+) and ([\d.]+) "
            r"GeV, and below it between ([\d.]+) and ([\d.]+) GeV\.",
            "In each of the three sets, the data lie above the model",
        ),
    )
    pattern = []
    for d in sets[:3]:
        above = (d["W"] >= a1) & (d["W"] < a2)
        below = (d["W"] >= b1) & (d["W"] < b2)
        pattern.append(
            bool(
                above.any()
                and below.any()
                and np.all(d["sig"][above] > d["model"][above])
                and np.all(d["sig"][below] < d["model"][below])
            )
        )
    out.append(
        Result(
            f"in the three sets, data > model at {a1} to {a2} GeV and "
            f"data < model at {b1} to {b2} GeV",
            all(pattern),
            f"{pattern}",
        )
    )
    split, lo, hi, r1, r2 = find(
        r"Below (\d) GeV, the integrals of the data are ([\d.]+) to "
        r"([\d.]+) times those of the model\. Above \d GeV, they are "
        r"([\d.]+) and ([\d.]+) times\.",
        "the integrals of the data are",
    )
    ratios = [
        P.trapezoid(d["W"], d["sig"]) / P.trapezoid(d["W"], d["model"])
        for d in sets
    ]
    low = [q for q, d in zip(ratios, sets) if d["W"][-1] < float(split)]
    high = [q for q, d in zip(ratios, sets) if d["W"][0] > float(split)]
    out.append(
        Result(
            f"data/model integrals: {lo} to {hi} below {split} GeV, "
            f"{r1} and {r2} above",
            len(low) + len(high) == len(sets)
            and rounds_to(min(low), lo)
            and rounds_to(max(low), hi)
            and rounds_to(high[0], r1)
            and rounds_to(high[1], r2),
            ", ".join(f"{q:.4f}" for q in ratios),
        )
    )
    (power,) = find(
        r"the ratio of each data set to the Born term falls as "
        r"\$s\^\{(-[\d.]+)\}\$",
        "the ratio of each data set to the Born term falls as",
    )
    slopes = [
        weighted_slope(d["W"], d["sig"], d["err"], Mdl["born"](d["W"]))
        for d in sets
        if d["W"][0] > 2
    ]
    out.append(
        Result(
            f"above 2 GeV, data/Born falls as s^{power} in each set",
            len(slopes) == 2 and all(rounds_to(q, power) for q in slopes),
            ", ".join(f"{q:.4f}" for q in slopes),
        )
    )
    out += model_fit_results(sets, Mdl, at_page)
    return out


def model_fit_results(sets, Mdl, at_page):
    chi, npts = find(
        r"Its fit to the data has \$\\chi\^2\$ = (\d+) for (\d+) points\.",
        "Its fit to the data has",
    )
    top, law, lo, hi, n, dn = find(
        r"Above ([\d.]+) GeV, there are no data in the fit\. The model falls "
        r"as \$W\^\{(-\d+)\}\$\. Between ([\d.]+) and ([\d.]+) GeV, Nakazawa "
        r"et al\. fitted \$W\^\{(-[\d.]+)\}\$ to their data, with an error of "
        r"([\d.]+) in the power\.",
        "there are no data in the fit",
    )
    W = np.array([300.0, 300.0 * 1.001])
    m = Mdl["model"](W, Mdl["s0"])
    slope = np.log(m[1] / m[0]) / np.log(W[1] / W[0])
    flat_W, flat_pc = find(
        r"Above ([\d.]+) GeV, the Born term varies by less than (\d+) % over "
        r"\$\\vert\\cos\\theta\\vert \\lt 0\.6\$\.",
        "the Born term varies by less than",
    )
    _, A = readme_piA()
    K = code_constants()
    xi_flat = 4 * K["MASS_PI"] ** 2 / sp.Rational(flat_W) ** 2
    A_u = (
        A.subs(xi, xi_flat)
        .subs(uu, COS_MAX * v * c)
        .subs(v, sp.sqrt(1 - xi_flat))
    )
    spread = float(1 - A_u.subs(c, 1) / A_u.subs(c, 0))
    sin4 = find(
        r"Between ([\d.]+) and ([\d.]+) GeV, Nakazawa et al\. \(2005\) "
        r"measured a distribution close to \$\\sin\^\{-4\}\\theta\$\. Below "
        r"([\d.]+) GeV, it is steeper still\.",
        "measured a distribution close to",
    )
    return [
        Result(
            f"the model: its fit has chi^2 = {chi} for {npts} points",
            rounds_to(at_page, chi)
            and int(npts) == sum(len(d["W"]) for d in sets),
            f"{at_page:.2f}",
        ),
        Result(
            f"the data end at {top} GeV; the model falls as W^{law}",
            rounds_to(max(d["W"][-1] for d in sets), top)
            and abs(slope - int(law)) < 1e-3,
            f"d ln sigma/d ln W = {slope:.5f} at 300 GeV",
        ),
        Result(
            f"Nakazawa et al.: W^{n} at {lo} to {hi} GeV, error {dn} (0.4 and "
            "1.5 in quadrature); sin^-4 above "
            f"{sin4[0]} GeV, steeper below {sin4[2]} GeV",
            rounds_to(np.hypot(0.4, 1.5), dn)
            and (lo, hi, n) == ("3.0", "4.1", "-7.9")
            and sin4 == ("3.0", "4.1", "3.0"),
            f"error {np.hypot(0.4, 1.5):.3f}",
        ),
        Result(
            f"above {flat_W} GeV, A_pi varies by < {flat_pc} % at |cos| < 0.6",
            0 < spread < float(flat_pc) / 100,
            f"{100 * spread:.3f} % at W = {flat_W} GeV (less above)",
        ),
        in_source(
            "Nakazawa et al.: |cos| < 0.6, n = -7.9 +- 0.4 +- 1.5 at 3.0 to "
            "4.1 GeV, sin^-4 there and shallower than the data below",
            NAKAZAWA05,
            *NAKAZAWA_TEXT,
        ),
        in_source(
            "Mori et al.: |cos| < 0.6 and a clear signal of the f0(980)",
            MORI07,
            *MORI_TEXT,
        ),
    ]


def pion_forms():
    """The unit tests use the page's model in the code's units."""
    Mdl = pion_model()
    K = code_constants()
    par, _ = page_parameters()
    F = readme_F().subs(s0f, Mdl["s0"])
    pre, A = readme_piA()
    total = readme_piAint()
    (lg,) = total.atoms(sp.log)
    Ls, q = sp.symbols("L q", positive=True)
    f = readme_f2ang() / S2
    eta = lambda e: sp.expand(sp.simplify(e.subs(uu, sp.sqrt(1 - 1 / q)) / q))
    f2_eta = eta(f)
    return dict(
        F=sp.lambdify(s, F, "numpy"),
        pre=sp.lambdify((mu, xi), pre, "numpy"),
        Aint=sp.lambdify((v, Ls), total.subs(lg, Ls), "numpy"),
        A_eta=sp.lambdify((q, xi), eta(A), "numpy"),
        f2_eta=sp.lambdify((q, xi, v), f2_eta.subs(v**2, 1 - xi), "numpy"),
        sigma_f2=lambda S: Mdl["f2"](np.sqrt(S)) * 1e-33,
        mu=float(K["MASS_PI"] / K["MASS_E"]),
        M=float(par["F2_MASS"]),
        Gamma=float(par["F2_WIDTH"]),
        m_e=float(K["MASS_E"]),
        sigma_T=float(K["SIGMA_T"]),
    )


# ================================================= the neutral pion pairs
B00, G0W, S00 = sp.symbols("B_00 Gamma_0W sigma_00", positive=True)
COS_MAX0 = sp.Rational(4, 5)  # the data's |cos(theta)| < 0.8
DATA0_HEAD = (
    r"| Data set | $W$ from (GeV) | to (GeV) | Points | Peak (nb) | "
    r"Data (nb GeV) | Model (nb GeV) |"
)
# These are from the right panel of Fig. 9 of Kłusek-Gawenda & Szczurek. They
# are the file of the figure, its caption, the sentence about its data and
# the two references.
KGS_FIG = "sig_W_sum_pi0pi0.eps"
KGS_FIG_LABEL = r"\caption{\label{fig:sig_W_sum}"
KGS_FIG_TEXT = (
    r"\includegraphics[width=1.05\textwidth]{sig_W_sum_pi0pi0.eps}",
    KGS_FIG_LABEL + r" \small Results of the fit: the total cross section "
    r"($\gamma\gamma\to\pi^+\pi^-$ for $|\cos\theta|<$ 0.6, "
    r"$\gamma\gamma\to\pi^0\pi^0$ for $|\cos\theta|<$ 0.8).}",
    r"In Fig.\ref{fig:sig_W_sum} we show our model calculations against "
    r"world data for $\gamma\gamma\to\pi\pi$ \cite{Aleph, Belle_Mori, "
    r"Belle_Nakazawa, Cello, Cleo, Gamma, Mark_II, Venus, Belle_Uehara09, "
    r"Crystal_Ball}.",
    r"\bibitem{Belle_Uehara09} Belle Collaboration (S. Uehara et al.), "
    r"Phys. Rev. {\bf D79} (2009) 052009.",
    r"\bibitem{Crystal_Ball} Crystal Ball Collaboration (H. Marsiske et "
    r"al.), %(ok czcionka) Phys. Rev. {\bf D41} (1990) 3324.",
)
# The figure draws the points of a set with one operator, and its legend names
# the set after the list of the points.
KGS_FIG_SETS = {"circles": ("m20", "Crystal Ball"), "squares": ("m21", "Belle")}


def readme_pi0model():
    eq = L.display(r"\sigma_{00} = \frac{8\pi(2J + 1)")
    ang, sig, bdef = latex.parts(eq)
    heads = [latex.sides(q)[0] for q in (ang, sig, bdef)]
    if heads != [r"\frac{d\sigma_{00}}{du}", r"\sigma_{00}", "B_{00}"]:
        raise ValueError(heads)
    tokens = {
        "J": Jf,
        r"\Gamma_{\gamma\gamma}": Ggg,
        "B_{00}": B00,
        r"\Gamma_0(W)": G0W,
        "M": Mf,
        "W": Wf,
    }
    return (
        L.to_sympy(rhs(ang), {r"\sigma_{00}": S00, "v": v, "u": uu}),
        L.to_sympy(rhs(sig), tokens),
        L.to_sympy(rhs(bdef), {r"B_{\pi\pi}": Bpp}),
    )


def readme_peak0():
    peak = L.inline(r"8\pi(2J + 1)\Gamma_{\gamma\gamma}B_{00}/(M^2\Gamma)")
    tokens = {
        "J": Jf,
        r"\Gamma_{\gamma\gamma}": Ggg,
        "B_{00}": B00,
        "M": Mf,
        r"\Gamma": Gf,
    }
    (nb,) = find(r"\$, which is ([\d.]+) nb\. This is half of the peak", peak)
    return L.to_sympy(peak, tokens), nb


@functools.cache
def neutral_pion_model():
    K = code_constants()
    par, _ = page_parameters()
    ang, sig, Bdef = readme_pi0model()
    width, pW = readme_f2width()
    m0 = mojo_constants.read(("MASS_PI0",))["MASS_PI0"]
    vals = {
        Mf: par["F2_MASS"],
        Gf: par["F2_WIDTH"],
        Ggg: par["F2_GAMMA_GAMMA"],
        Bpp: par["F2_B_PIPI"],
        Rf: par["F2_RADIUS"],
        mpi: m0,
    }
    gw = width.subs({pf: pW, pRf: pW.subs(Wf, Mf)})
    sigma = sig.subs({B00: Bdef, Jf: 2, G0W: gw}) * K["HBARC"] ** 2 * 10**33
    share = sp.integrate(ang.subs(uu, v * c), (c, -COS_MAX0, COS_MAX0)) * v
    return dict(
        sigma=sp.lambdify(Wf, sigma.subs(vals), "numpy"),
        share=float(share / S00),
        mass=m0,
    )


def figure_markers():
    """The file of the figure draws the last point of a set twice."""
    eps = latex.tar_member(KGS, KGS_FIG)
    if eps is None:
        return None
    flat = " ".join(eps.split())
    out = {}
    for shape, (op, _) in KGS_FIG_SETS.items():
        m = re.search(
            r"/w 23 def /w2 \{w 2 div\} def /w3 \{w 3 div\} def ((?:\d+ )+)"
            rf"(\d+) \{{ {op}\}} R /w 39 def /w2 \{{w 2 div\}} def /w3 "
            rf"\{{w 3 div\}} def \d+ \d+ {op} black gsave [\d. ]+ C [\d. ]+ t "
            r"0 r /Helvetica findfont [\d.]+ sf 0 0 m \(([^)]*)\) show",
            flat,
        )
        if m is None:
            raise LookupError(f"{KGS_FIG}: no points drawn with {op}")
        nums = [int(q) for q in m.group(1).split()]
        pts = list(zip(nums[::2], nums[1::2]))
        if len(pts) != int(m.group(2)) or pts[-1] != pts[-2]:
            raise ValueError(f"{KGS_FIG}: {len(pts)} points with {op}")
        out[shape] = (m.group(3), pts[:-1])
    return flat, out


def figure_results(P):
    what = f"the points of the figure's file {KGS_FIG}"
    got = figure_markers()
    if got is None:
        return [absent(what, KGS)]
    flat, marks = got
    same = [
        marks[shape][0] == KGS_FIG_SETS[shape][1]
        and name.endswith(f"({marks[shape][0]})")
        and marks[shape][1] == [(x, y) for _, x, y in rows]
        for name, shape, rows in P.SETS
    ]
    xt = sorted({int(q) for q in re.findall(r"(\d+) 381 m -53 Y s", flat)})
    labels = re.findall(
        r"([\d.]+) 247\.624 t 0 r /Helvetica findfont [\d.]+ sf 0 0 m "
        r"\((\d)\) show",
        flat,
    )
    x_ok = (
        xt == [P.X_ZERO + P.X_PER_GEV * k for k in range(7)]
        and [q for _, q in labels] == [str(k) for k in range(7)]
        # A label starts about 24 units left of its tick (the 1: 16 units).
        and all(abs(float(x) + 24 - t) < 10 for (x, _), t in zip(labels, xt))
    )
    # The y axis has the labels 10^-2, 10^-1, 10^2 and 10^3. The file writes
    # a minus sign as \255.
    expo = {r"\2552": -2, r"\2551": -1, "2": 2, "3": 3}
    ylab = [
        (float(y), expo[q])
        for x, y, q in re.findall(
            r"([\d.]+) ([\d.]+) t 0 r /Helvetica findfont [\d.]+ sf 0 0 m "
            r"\(([^)]*)\) show",
            flat,
        )
        if q in expo and 260 < float(x) < 300
    ]
    decade = (P.Y_HIGH - P.Y_LOW) / (P.LOG_HIGH - P.LOG_LOW)
    frame = (P.X_ZERO, P.Y_LOW, P.Y_HIGH - P.Y_LOW)
    y_ok = (
        f"1752 {P.X_ZERO} {P.Y_LOW} bl" in flat
        and frame == (340, 328, 1752)
        and sorted(e for _, e in ylab) == [-2, -1, 2, 3]
        and all(
            abs(y - (P.Y_LOW + decade * (e - P.LOG_LOW))) < 3 for y, e in ylab
        )
    )
    off = max(
        abs(x - P.X_ZERO - P.X_PER_GEV * w)
        for _, _, rows in P.SETS
        for w, x, _ in rows
    )
    steps = {
        name: sorted({round(float(d), 6) for d in np.diff(P.points(rows)[0])})
        for name, _, rows in P.SETS
    }
    tex = latex.tex_source(KGS)
    before = tex[: tex.index(KGS_FIG_LABEL)].splitlines()
    number = 1 + sum(
        r"\caption{\label{fig:" in ln and not ln.lstrip().startswith("%")
        for ln in before
    )
    (fig,) = find(
        r"the right panel of Fig\. (\d+) of Kłusek-Gawenda & Szczurek",
        "It reads them from the right panel of Fig.",
    )
    return [
        Result(
            what + " = the data module's, by set (the legend's names)",
            len(same) == 2 and all(same),
            ", ".join(
                f"{marks[shape][0]}: {len(rows)} points"
                for _, shape, rows in P.SETS
            ),
        ),
        Result(
            "the x axis: the major ticks 0 to 6 GeV, 302 units per GeV from "
            "340",
            x_ok,
            f"ticks at {xt}",
        ),
        Result(
            "the y axis: the frame spans 0.01 to 1000 nb on a log scale "
            "(the labels of four decades)",
            y_ok,
            ", ".join(f"10^{e} at {y:g}" for y, e in sorted(ylab)),
        ),
        Result(
            "each point lies within one unit of the center of its bin of W",
            off < 1
            and steps[P.SETS[0][0]] == [0.05, 0.1]
            and steps[P.SETS[1][0]] == [0.02, 0.03, 0.04, 0.07, 0.1, 0.4],
            f"largest distance {off:.2f} units; steps of W "
            + "; ".join(f"{q}" for q in steps.values()),
        ),
        Result(
            f"the figure is Fig. {fig}: the captions before it in the TeX",
            number == int(fig),
            f"figure {number}",
        ),
        in_source(
            "the caption (|cos theta| < 0.8), the sentence about the data, "
            "and the references of Belle and Crystal Ball",
            KGS,
            *KGS_FIG_TEXT,
        ),
    ]


def neutral_sets():
    P = latex.measured("neutral_pion_pairs")
    Mdl = neutral_pion_model()
    out = []
    for name, _, rows in P.SETS:
        W, sig = P.points(rows)
        out.append(
            dict(name=name, W=W, sig=sig, model=Mdl["share"] * Mdl["sigma"](W))
        )
    return P, Mdl, out


def band(P, d, lo, hi, weight=0):
    k = (d["W"] >= lo) & (d["W"] <= hi)
    w = d["W"][k] ** weight
    data = P.trapezoid(d["W"][k], w * d["sig"][k])
    model = P.trapezoid(d["W"][k], w * d["model"][k])
    return data, model, data / model


def comparison_results():
    from scipy.optimize import minimize_scalar

    P, Mdl, sets = neutral_sets()
    rows = L.table(DATA0_HEAD)
    bad = []
    for cells, d in zip(rows, sets):
        name, lo, hi, npts, peak, data, model = cells
        ok = (
            name == d["name"]
            and float(lo) == d["W"][0]
            and float(hi) == d["W"][-1]
            and int(npts) == len(d["W"])
            and rounds_to(d["sig"].max(), peak)
            and rounds_to(P.trapezoid(d["W"], d["sig"]), data)
            and rounds_to(P.trapezoid(d["W"], d["model"]), model)
        )
        if not ok:
            bad.append(name)
    (share,) = find(
        r"The model takes the share of \$\\sigma_\{00\}\$ at "
        r"\$\\vert\\cos\\theta\\vert \\lt 0\.8\$, which is ([\d.]+)\.",
        "The model takes the share of",
    )
    peak, at = find(
        r"It peaks at (\d+) nb, at \$W\$ = ([\d.]+) GeV\.",
        "The model is too low.",
    )
    top = minimize_scalar(
        lambda w: -Mdl["sigma"](w),
        bounds=(1.1, 1.45),
        method="bounded",
        options={"xatol": 1e-8},
    )
    line = "The model is too low."
    a1, a2, r1, r2 = find(
        r"Between ([\d.]+) and ([\d.]+) GeV, the two sets integrate to "
        r"([\d.]+) and ([\d.]+) times the model \(Crystal Ball and Belle\)\.",
        line,
    )
    b1, b2, q1, q2 = find(
        r"Between ([\d.]+) and ([\d.]+) GeV, the factors are ([\d.]+) and "
        r"([\d.]+)\. Below",
        line,
    )
    low, rlow = find(
        r"Below ([\d.]+) GeV, the Crystal Ball set integrates to ([\d.]+) "
        r"times the model",
        line,
    )
    c1, c2, t1, t2 = find(
        r"Between ([\d.]+) and ([\d.]+) GeV, the factors are ([\d.]+) and "
        r"([\d.]+)\. Above",
        line,
    )
    high, rhigh = find(
        r"Above ([\d.]+) GeV, the Belle set integrates to ([\d.]+) times the "
        r"model\.",
        line,
    )
    cb, belle = sets
    ranges = [
        (a1, a2, (r1, r2)),
        (b1, b2, (q1, q2)),
        (c1, c2, (t1, t2)),
    ]
    got = [
        [band(P, d, float(lo), float(hi))[2] for d in sets]
        for lo, hi, _ in ranges
    ]
    got_low = band(P, cb, 0.0, float(low))[2]
    got_high = band(P, belle, float(high), 10.0)[2]
    (weighted,) = find(
        r"the data give ([\d.]+) times this integral of the model\.",
        "On the points of each set, the data give",
    )
    w3 = [band(P, d, 0.0, 10.0, weight=3)[2] for d in sets]
    (end,) = find(
        r"Above ([\d.]+) GeV, there are no data in the comparison\.",
        "there are no data in the comparison",
    )
    return [
        Result(
            "the table of the data sets: ranges, points, peaks and integrals",
            len(rows) == len(sets) and not bad,
            ", ".join(bad) or f"{len(rows)} sets",
        ),
        Result(
            f"the share of sigma_00 at |cos theta| < 0.8: {share}",
            rounds_to(Mdl["share"], share),
            f"{Mdl['share']:.6f}",
        ),
        Result(
            f"the model peaks at {peak} nb (|cos theta| < 0.8), at {at} GeV",
            rounds_to(-top.fun * Mdl["share"], peak) and rounds_to(top.x, at),
            f"{-top.fun * Mdl['share']:.3f} nb at {top.x:.5f} GeV",
        ),
        Result(
            "data/model integrals (Crystal Ball, Belle): "
            + "; ".join(
                f"{lo} to {hi} GeV: {' and '.join(r)}" for lo, hi, r in ranges
            ),
            (a2, b1, b2, c1, c2) == ("1.5", "0.7", "1.0", "1.5", "2.0")
            and all(
                rounds_to(g, r)
                for row, (_, _, rs) in zip(got, ranges)
                for g, r in zip(row, rs)
            ),
            "; ".join(", ".join(f"{g:.4f}" for g in row) for row in got),
        ),
        Result(
            f"Crystal Ball below {low} GeV: {rlow} times the model; Belle "
            f"above {high} GeV: {rhigh} times",
            rounds_to(got_low, rlow)
            and rounds_to(got_high, rhigh)
            and (low, high) == ("0.7", "2.0"),
            f"{got_low:.4f}, {got_high:.4f}",
        ),
        Result(
            f"the integrals of W^3 sigma: the data are {weighted} times the "
            "model in each set",
            all(rounds_to(q, weighted) for q in w3),
            ", ".join(f"{q:.4f}" for q in w3),
        ),
        Result(
            f"the data end at {end} GeV",
            float(end) == max(d["W"][-1] for d in sets),
            f"{max(d['W'][-1] for d in sets)} GeV",
        ),
    ]


@derivation("gg.pi0model")
def check_pi0model():
    """The page's sigma_00 and its distribution are those of the f2 for the
    charged pions, with B_00 for B_+- and Gamma_0(W) for Gamma(W). B_00 =
    B_pipi/3 follows from isospin: it is the share of pi0 pi0 in the pi pi
    state of isospin 0. At W = M, sigma_00 is the page's peak, 118 nb, half
    of the peak of the charged pions. The points of Crystal Ball and Belle
    are those of the file of Fig. 9 of Kłusek-Gawenda & Szczurek. The page's
    numbers of the comparison follow from them."""
    ang, sig, Bdef = readme_pi0model()
    charged, Bpm_def = readme_f2sigma()
    peak, nb = readme_peak0()
    charged_peak, _ = readme_peak()
    K = code_constants()
    par, _ = page_parameters()
    at_peak = sig.subs({Wf: Mf, G0W: Gf})
    peak_nb = (
        peak.subs({B00: Bdef, Jf: 2}).subs(
            {
                Ggg: par["F2_GAMMA_GAMMA"],
                Bpp: par["F2_B_PIPI"],
                Mf: par["F2_MASS"],
                Gf: par["F2_WIDTH"],
            }
        )
        * K["HBARC"] ** 2
        * 10**33
    )
    cg = CG(1, 0, 1, 0, 0, 0).doit() ** 2
    L.inline(r"B_{+-} + B_{00} = B_{\pi\pi}")
    Mdl = neutral_pion_model()
    out = [
        exact(
            "d sigma_00/du = gg.f2ang with sigma_00 for sigma_f2",
            ang - readme_f2ang().subs(S2, S00),
        ),
        exact(
            "sigma_00 = gg.f2sigma with B_00 for B_+- and Gamma_0(W) for "
            "Gamma(W)",
            sig - charged.subs({Bpm: B00, GW: G0W}),
        ),
        Result(
            "isospin: pi0 pi0 is 1/3 of the pi pi state of I = 0, and "
            "B_+- + B_00 = B_pipi",
            cg == Bdef / Bpp and sp.simplify(Bpm_def + Bdef - Bpp) == 0,
            f"CG^2 = {cg}",
        ),
        exact(
            "sigma_00 at W = M, Gamma_0(M) = Gamma: the page's peak",
            at_peak - peak,
        ),
        Result(
            f"the peak: {nb} nb, half of the peak of sigma_f2",
            rounds_to(float(peak_nb), nb)
            and sp.simplify(
                peak.subs(B00, Bdef) / charged_peak.subs(Bpm, Bpm_def)
            )
            == sp.Rational(1, 2),
            f"{float(peak_nb):.2f} nb",
        ),
        Result(
            "the mass in p and p_R is the code's MASS_PI0, below MASS_PI",
            0 < Mdl["mass"] < K["MASS_PI"],
            f"{float(Mdl['mass'])} GeV",
        ),
    ]
    P = latex.measured("neutral_pion_pairs")
    return out + figure_results(P) + comparison_results()


def readme_pi0yield():
    eq = L.display(r"\frac{d\sigma_{\pi^0}}{du} = 2\thinspace")
    first, second = latex.parts(eq)
    left, right = latex.sides(first)
    if left != r"\frac{d\sigma_{\pi^0}}{du}":
        raise ValueError(left)
    D00 = sp.Symbol("dsigma_00", positive=True)
    factor = L.to_sympy(right, {r"\frac{d\sigma_{00}}{du}": D00}) / D00
    ileft, iright = latex.sides(second)
    if ileft != r"\int_{-v}^{v}\frac{d\sigma_{\pi^0}}{du}\thinspace du":
        raise ValueError(ileft)
    return factor, L.to_sympy(iright, {r"\sigma_{00}": S00})


@derivation("gg.pi0yield")
def check_pi0yield():
    """The integral of d sigma_00/du over u from -v to v is sigma_00: the
    distribution counts each pair once. It is even in u, so the pi0 at u and
    the pi0 at -u of the pairs add up to twice the distribution. Thus the
    integral of the pi0 is 2 sigma_00."""
    ang, _, _ = readme_pi0model()
    factor, total = readme_pi0yield()
    pairs = sp.integrate(ang, (uu, -v, v))
    both = ang + ang.subs(uu, -uu)
    return [
        exact("int d sigma_00/du du from -v to v = sigma_00", pairs - S00),
        exact("d sigma_00/du is even in u", ang - ang.subs(uu, -uu)),
        exact(
            "the pi0 at u and at -u: twice d sigma_00/du, the page's factor",
            both - factor * ang,
        ),
        exact(
            "the integral of the pi0: the page's 2 sigma_00",
            sp.integrate(both, (uu, -v, v)) - total,
        ),
    ]


def neutral_pion_forms():
    """The unit tests use the page's model of the neutral pions in the code's
    units."""
    Mdl = neutral_pion_model()
    K = code_constants()
    par, _ = page_parameters()
    ang, _, _ = readme_pi0model()
    q = sp.Symbol("q", positive=True)
    # With u^2 = 1 - 1/q, (v^2 - u^2)^2 is (1/q - xi)^2. The factored form
    # keeps its digits near the threshold, where 1/q is close to xi.
    top = (ang / S00 * v**5).subs(uu, sp.sqrt(1 - 1 / q)).subs(v**2, 1 - xi)
    eta = sp.factor(top) / (q * v**5)
    return dict(
        f2_eta=sp.lambdify((q, xi, v), eta, "numpy"),
        sigma=lambda S: Mdl["sigma"](np.sqrt(S)) * 1e-33,
        mu=float(Mdl["mass"] / K["MASS_E"]),
        M=float(par["F2_MASS"]),
        Gamma=float(par["F2_WIDTH"]),
        m_e=float(K["MASS_E"]),
        sigma_T=float(K["SIGMA_T"]),
    )


# ======================================================= the photon loss
def sigma_code(mass):
    form = readme_form()[1]
    sig = form.subs(re_, re_ / mass) / (sp.Rational(8, 3) * sp.pi * re_**2)
    return sp.Lambda(s, sig.subs(v, sp.sqrt(1 - 4 * mass**2 / s)))


def readme_iso():
    eq = L.display(r"\frac{1}{2}\int_{-1}^{1}(1 - c)\thinspace\sigma(2e_1e_2")
    first, second = latex.parts(eq)
    left, right = latex.sides(first)
    head, tail = r"\frac{1}{2}\int_{-1}^{1}", r"\thinspace dc"
    if not (left.startswith(head) and left.endswith(tail)):
        raise ValueError(left)
    psi_left, psi_right = latex.sides(second)
    if psi_left != r"\Psi(U)" or not psi_right.startswith(r"\int_{4\mu^2}^{U}"):
        raise ValueError(second)
    if not psi_right.endswith(r"\thinspace ds"):
        raise ValueError(second)
    inner = psi_right[len(r"\int_{4\mu^2}^{U}") : -len(r"\thinspace ds")]
    lower = L.to_sympy(r"4\mu^2", {r"\mu": mu})

    def parsed(sig, psi):
        funcs = {r"\sigma": sig}
        integrand = L.to_sympy(
            left[len(head) : -len(tail)], {"e_1": e1, "e_2": e2, "c": c}, funcs
        )
        mean = sp.Rational(1, 2) * integrand  # the page's 1/2 in `head`
        rate = L.to_sympy(right, {"e_1": e1, "e_2": e2}, {r"\Psi": psi})
        psi_integrand = L.to_sympy(inner, {"s": s}, funcs)
        return mean, rate, psi_integrand

    return parsed, lower


@derivation("gg.iso")
def check_iso():
    """The mean of (1 - c) sigma(s) over isotropic directions is
    Psi(4 e_1 e_2)/(8 e_1^2 e_2^2), with Psi the integral of s sigma from the
    threshold.
    The check is exact for sigma = s^k (k > 0). For the cross section of a pair
    of mass 1.4 m_e with its threshold, it is numeric, at random photon energies
    (30 digits)."""
    parsed, lower = readme_iso()
    q = sp.Symbol("q", positive=True)
    power = sp.Lambda(s, s**k)
    psi0 = sp.Lambda(U, U ** (k + 2) / (k + 2))
    mean, rate, inner = parsed(power, psi0)
    f = sp.expand_power_base(mean.subs(c, 1 - q), force=True)
    lhs = sp.integrate(sp.powsimp(f, force=True), (q, 0, 2), conds="none")
    diff = sp.simplify(
        sp.powsimp(sp.expand_power_base(lhs - rate, force=True), force=True)
    )

    def sides(mass):
        sig = sp.lambdify(s, sigma_code(mass)(s), "mpmath")
        thr_r = sp.Rational(lower.subs(mu, mass))

        def f(S, thr):
            return sig(S) if S > thr else mp.mpf(0)

        def left(E1, E2):
            thr = mp.mpf(thr_r.p) / thr_r.q
            g = lambda C: (1 - C) * f(2 * E1 * E2 * (1 - C), thr)
            return mp.quad(g, [-1, 1 - thr / (2 * E1 * E2)]) / 2

        def right(E1, E2):
            thr = mp.mpf(thr_r.p) / thr_r.q
            psi = mp.quad(lambda S: S * f(S, thr), [thr, 4 * E1 * E2])
            return psi / (8 * E1**2 * E2**2)

        return left, right

    R = rng(3)
    pts = [
        (mp.mpf(R.uniform(1.5, 40)), mp.mpf(R.uniform(1.5, 40)))
        for _ in range(4)
    ]
    left, right = sides(sp.Rational(7, 5))
    return [
        Result(
            "sigma = s^k: the mean = Psi(4 e_1 e_2)/(8 e_1^2 e_2^2)",
            diff == 0,
            "exact: 0" if diff == 0 else f"exact: not zero ({diff})",
        ),
        exact("Psi's integrand is s sigma(s)", inner - s * s**k),
        numeric(
            "the mean = Psi(4 e_1 e_2)/(8 e_1^2 e_2^2) for the cross section "
            "of a pair of mass 1.4 m_e, with its threshold",
            left,
            right,
            pts,
            dps=30,
        ),
    ]


# --------------------------------------------------- AM3's kernel and phibar
E1s, E2s, cl, Phi = sp.symbols("varepsilon_1 varepsilon_2 c_light phibar")


def readme_R():
    eq = L.display(r"R_{\gamma,\mathrm{pair}}(\varepsilon_2, \varepsilon_1)")
    first, ydef, zdef = latex.parts(eq)
    tokens = {
        r"\sigma_T": sT,
        "c": cl,
        r"\varepsilon_2": E2s,
        r"\varepsilon_1": E1s,
        r"\bar\varphi(z, y)": Phi,
    }
    R = L.to_sympy(rhs(first).replace(r"\sigma_Tc", r"\sigma_T c"), tokens)
    Y = L.to_sympy(rhs(ydef), {r"\varepsilon_2": E2s, r"\varepsilon_1": E1s})
    Z = L.to_sympy(rhs(zdef), {"y": y})
    return R, Y, Z


def tex_R():
    tokens = {
        r"\sigma_{\mathrm{T}, e}": sT,
        "c": cl,
        r"\varepsilon_{2}": E2s,
        r"\varepsilon_{1}": E1s,
        r"\bar{\varphi}(u,v)": Phi,
    }
    R = L.to_sympy(AM3_R.split("=", 1)[1], tokens)
    vdef, udef = AM3_VU.split(r", \hspace{5mm}")
    Y = L.to_sympy(
        vdef.split("=", 1)[1],
        {r"\varepsilon_{2}": E2s, r"\varepsilon_{1}": E1s},
    )
    Z = L.to_sympy(udef.split("=", 1)[1], {"v": y})
    return R, Y, Z


@derivation("gg.am3R")
def check_am3R():
    """The page's kernel R and its variables y and z are those of Klinger et
    al.'s App. A.3, with their v and u renamed y and z."""
    page, tex = readme_R(), tex_R()
    return [
        in_source("the kernel R_gamma,pair", AM3, AM3_R),
        in_source("its v and u", AM3, AM3_VU),
        exact("the page's R = the TeX's", page[0] - tex[0]),
        exact("the page's y = the TeX's v", page[1] - tex[1]),
        exact("the page's z = the TeX's u", page[2] - tex[2]),
    ]


def readme_D():
    eq = L.inline(r"D(z) = -\mathrm{Li}_ 2(-1) + \mathrm{Li}_ 2(-z)")
    return sp.Lambda(z, L.to_sympy(rhs(eq), {"z": z}, LI2))


def readme_phibar():
    eq = L.display(r"\bar\varphi(z, y) = \left[2y + (1 + y)^{-1}\right]\ln z")
    f = L.to_sympy(rhs(eq), {"z": z, "y": y}, {"D": readme_D()})
    return sp.Lambda((z, y), f)


def tex_phibar():
    """The parser reads the 4 ln u ln(1+u) of the TeX as ln(u ln(1 + u)), so the
    function adds brackets."""
    right = AM3_PHIBAR.split("=", 1)[1]
    right = right.replace(r"4\ln u \ln(1+u)", r"4\ln(u)\ln(1+u)")
    funcs = {r"{\rm Li}_{2}": lambda q: sp.polylog(2, q)}
    return sp.Lambda((z, y), L.to_sympy(right, {"u": z, "v": y}, funcs))


def along_t(mass, phib, Z):
    Uw = 4 * mass**2 * (Y_OF_W + 1)
    left = sp.diff(3 * mass**2 * phib(Z.subs(y, Y_OF_W), Y_OF_W), w_)
    sig = sigma_code(mass)
    right = Uw * sig(Uw) * sp.diff(Uw, w_)
    return sp.expand_func(left), sp.expand_func(right), Z.subs(y, Y_OF_W)


@derivation("gg.phibar")
def check_phibar():
    """The page's phibar is Klinger et al.'s without its pi^2/3, and 3 phibar
    is Psi of the electron pair: the integral of s sigma from the threshold.
    The TeX holds the printed phibar. The check finds
    d(3 phibar)/dt = U sigma(U) dU/dt exactly, and the page's phibar is 0 at the
    threshold t = 1. The printed one is pi^2/3 there."""
    phib = readme_phibar()
    printed = tex_phibar()
    _, _, Z = readme_R()
    left, right, zt = along_t(1, phib, Z)
    return [
        in_source("phibar(u, v), with its pi^2/3", AM3, AM3_PHIBAR),
        in_source("its form 4/3 v^(3/2) for v << 1", AM3, AM3_THRESHOLD),
        exact(
            "the page's phibar = the printed one minus pi^2/3",
            phib(z, y) - (printed(z, y) - sp.pi**2 / 3),
        ),
        exact("z = t^2 at y = ((t - 1/t)/2)^2", zt - T_OF_W**2),
        exact("d(3 phibar)/dt = U sigma(U) dU/dt (electrons)", left - right),
        exact(
            "the page's phibar at the threshold (z = 1, y = 0) = 0", phib(1, 0)
        ),
        exact_fails(
            "the printed phibar at the threshold is not 0", printed(1, 0)
        ),
        exact(
            "the printed phibar at the threshold = pi^2/3",
            printed(1, 0) - sp.pi**2 / 3,
        ),
    ]


def readme_psi():
    eq = L.display(r"\frac{\Psi(4e_1e_2)}{8e_1^2e_2^2} =")
    first, ydef = latex.parts(eq)
    left, right = latex.sides(first)
    Psi = sp.Function("Psi")
    tokens = {"e_1": e1, "e_2": e2, r"\mu": mu, r"\bar\varphi(z, y)": Phi}
    lhs = L.to_sympy(left, tokens, {r"\Psi": Psi})
    rhs_ = L.to_sympy(right, tokens)
    Y = L.to_sympy(rhs(ydef), {"e_1": e1, "e_2": e2, r"\mu": mu})
    scale = 8 * e1**2 * e2**2
    return sp.expand(lhs * scale), sp.expand(rhs_ * scale), Y, Psi


@derivation("gg.psi")
def check_psi():
    """For the muon, Psi(4 e_1 e_2) = 3 mu^2 phibar at y = e_1 e_2/mu^2 - 1:
    the cross section scaled to the muon mass. At mu = 1, the page's rate is
    AM3's kernel over sigma_T c.
    The cross section sigma_mu is the Problem's eq. 1 for the radius r_e/mu."""
    lhs, rhs_, Y, Psi = readme_psi()
    phib = readme_phibar()
    _, _, Z = readme_R()
    R_, Ytex, _ = readme_R()
    left, right, _ = along_t(mu, phib, Z)
    return [
        Result(
            "the left side is Psi(4 e_1 e_2) over 8 e_1^2 e_2^2",
            sp.simplify(lhs - Psi(4 * e1 * e2)) == 0,
            f"{lhs}",
        ),
        exact(
            "the right side is 3 mu^2 phibar over 8 e_1^2 e_2^2",
            rhs_ - 3 * mu**2 * Phi,
        ),
        exact(
            "4 e_1 e_2 = 4 mu^2 (y + 1) at the page's y",
            (4 * mu**2 * (Y + 1) - 4 * e1 * e2),
        ),
        exact("d(3 mu^2 phibar)/dt = U sigma_mu(U) dU/dt", left - right),
        exact(
            "at mu = 1: the rate = R/(sigma_T c), with y = AM3's",
            (rhs_.subs(mu, 1) / (8 * e1**2 * e2**2))
            - R_.subs({E1s: e1, E2s: e2}) / (sT * cl),
        ),
        exact(
            "at mu = 1: the page's y = AM3's",
            Y.subs(mu, 1) - Ytex.subs({E1s: e1, E2s: e2}),
        ),
    ]


# ========================================== the energies of the products
def readme_boost():
    eq = L.display(r"E = \frac{e_1 + e_2}{2} +")
    first, xdef = latex.parts(eq)
    E = L.to_sympy(rhs(first), {"e_1": e1, "e_2": e2, "u": uu})
    X = L.to_sympy(rhs(xdef), {"u": uu})
    return E, X


@derivation("gg.boost")
def check_boost():
    """A muon of u = v cos(theta) in the cm frame of head-on photons
    e_1 >= e_2 has E = (e_1 + e_2)/2 + (e_1 - e_2) u/2. For e_2 << e_1, it
    takes the share x = (1 + u)/2 of e_1 + e_2.
    In this frame, the photon e_1 moves along the boost."""
    E, X = readme_boost()
    rs = 2 * sp.sqrt(e1 * e2)
    bc, gc = (e1 - e2) / (e1 + e2), (e1 + e2) / rs
    E_lab = gc * (rs / 2 + bc * (v * rs / 2) * sp.cos(th))
    k1 = (gc * (e1 - bc * e1), gc * (e1 - bc * e1))
    r_ = sp.Symbol("r", positive=True)
    share = sp.limit(sp.simplify((E / (e1 + e2)).subs(e2, r_ * e1)), r_, 0)
    return [
        exact(
            "s = (e_1 + e_2)^2 - (e_1 - e_2)^2 = 4 e_1 e_2",
            (e1 + e2) ** 2 - (e1 - e2) ** 2 - rs**2,
        ),
        exact(
            "in the cm frame, the photon e_1 moves along the boost",
            k1[0] - k1[1],
        ),
        Result(
            "... with a positive energy",
            sp.simplify(k1[0] - sp.sqrt(e1 * e2)) == 0,
            f"its energy {sp.simplify(k1[0])}",
        ),
        exact(
            "E = the boost of the muon at u = v cos(theta)",
            E_lab.subs(sp.cos(th), uu / v) - E,
        ),
        exact("E/(e_1 + e_2) -> x for e_2/e_1 -> 0", share - X),
    ]


# ============================================================= the grid
def readme_tau():
    eq = L.display(r"\Psi(U) = \int_0^{T}")
    first, tdef = latex.parts(eq)
    right = rhs(first)
    head, mid = r"\int_0^{T}", r"\thinspace d\tau"
    inner = r"\int_{-v}^{v}s^2\frac{d\sigma}{du}\thinspace du"
    if not (right.startswith(head) and right.endswith(mid + inner)):
        raise ValueError(right)
    measure = L.to_sympy(right[len(head) : -len(mid + inner)], {r"\tau": tau})
    tau_s = L.to_sympy(rhs(tdef), {"s": s, r"\mu": mu})
    return measure, tau_s


@derivation("gg.tau")
def check_tau():
    """Psi = int s sigma ds is the integral over tau of 2 tau times
    int s^2 dsigma/du du.
    The page's tau has s = 4 mu^2 exp(tau^2), so d ln s = 2 tau d tau. The
    inner integral is s^2 sigma (gg.Aint)."""
    measure, tau_s = readme_tau()
    s_tau = 4 * mu**2 * sp.exp(tau**2)
    v_tau = L.to_sympy(
        rhs(L.inline(r"v = (1 - e^{-\tau^2})^{1/2}")), {r"\tau": tau}
    )
    dlns = sp.diff(sp.log(s_tau), tau)
    return [
        exact(
            "tau(s) at s = 4 mu^2 exp(tau^2) is tau", tau_s.subs(s, s_tau) - tau
        ),
        exact("d ln s / d tau = the page's measure", dlns - measure),
        exact(
            "v(tau) = (1 - 4 mu^2/s)^(1/2)",
            v_tau**2 - (1 - 4 * mu**2 / s_tau),
        ),
        Result(
            "tau = 0 at the threshold s = 4 mu^2",
            tau_s.subs(s, 4 * mu**2) == 0,
            f"tau(4 mu^2) = {tau_s.subs(s, 4 * mu**2)}",
        ),
    ]


def readme_antiderivatives(pin):
    eq = L.display(pin)
    X = (1 + uu) / 2
    out = []
    for part in latex.parts(eq):
        left, right = latex.sides(part)
        if not left.startswith(r"\int\frac{"):
            raise ValueError(left)
        num = latex.between(left, r"\int\frac{", "}")
        den = left[len(r"\int\frac{" + num + "}") :]
        if num.endswith(r"\thinspace du"):
            num = num[: -len(r"\thinspace du")]
        elif num == "du":
            num = "1"
        else:
            raise ValueError(num)
        integrand = L.to_sympy(r"\frac{" + num + "}" + den, {"u": uu, "x": X})
        anti = L.to_sympy(right, {r"\bar x": sp.Symbol("xbar"), "x": x})
        out.append((integrand, anti))
    return out


def antiderivative_checks(pin, names):
    pairs = readme_antiderivatives(pin)
    xbar = sp.Symbol("xbar")
    X, Xb = (1 + uu) / 2, (1 - uu) / 2
    results = []
    for (integrand, anti), name in zip(pairs, names):
        in_u = anti.subs({x: X, xbar: Xb})
        results.append(
            exact(
                f"d/du of the antiderivative of {name} = its integrand",
                sp.diff(in_u, uu) - integrand,
            )
        )
    return results


@derivation("gg.g01")
def check_g01():
    """The page gives the antiderivatives of 1/(1 - u^2) and 1/(1 - u^2)^2 in
    x = (1 + u)/2 and xbar = 1 - x."""
    return antiderivative_checks(
        r"\int\frac{du}{1 - u^2} = \frac{1}{2}\ln\frac{x}{\bar x}",
        ("1/(1 - u^2)", "1/(1 - u^2)^2"),
    )


@derivation("gg.g01x")
def check_g01x():
    """The page gives the antiderivatives of x/(1 - u^2) and x/(1 - u^2)^2."""
    return antiderivative_checks(
        r"\int\frac{x\thinspace du}{1 - u^2} = -\frac{1}{2}\ln\bar x",
        ("x/(1 - u^2)", "x/(1 - u^2)^2"),
    )


def readme_shift():
    """The parser knows the masses of the muons and of the pions too. So one
    of these masses in phi_d fails the Result of check_shift instead of the
    parser."""
    eq = L.display(
        r"\varphi_d = \frac{1}{\Delta}\ln\frac{m_ec^2(1 + e^{-d\Delta})}"
    )
    phi_part, a_part, w_part = latex.parts(eq)
    mass = mojo_constants.read(("MASS_E", "MASS_MU", "MASS_PI"))
    phi_d = L.to_sympy(
        rhs(phi_part),
        {
            r"\Delta": Dl,
            "d": d_,
            "m_e": mass["MASS_E"],
            r"m_\mu": mass["MASS_MU"],
            r"m_\pi": mass["MASS_PI"],
            "c": 1,
            r"\mathrm{GeV}": 1,
        },
    )
    w_d = L.to_sympy(rhs(w_part), {r"\Delta": Dl, r"\varphi_d": phi, "a_d": a})
    return phi_d, a_part, w_d


@derivation("gg.shift")
def check_shift():
    """The weights 1 - w_d and w_d of the points a_d and a_d + 1 of the hadron
    grid keep the energy of e_i (1 + e^(-d Delta)) m_e c^2, which lies at
    phi_d plus the index of e_i.
    On the grid of e^(p Delta) GeV, phi_d is the place of m_e c^2 (1 +
    e^(-d Delta)), with the code's m_e. Because a_d is the floor of phi_d,
    w_d lies in [0, 1)."""
    phi_d, a_part, w_d = readme_shift()
    energy = (1 - w_d) * sp.exp(a * Dl) + w_d * sp.exp((a + 1) * Dl)
    q = sp.Symbol("q", positive=True)
    rise = sp.diff(w_d, phi).subs(Dl, sp.log(1 + q))
    m_e = mojo_constants.read(("MASS_E",))["MASS_E"]
    return [
        exact(
            "e^(Delta phi_d) x 1 GeV = m_e c^2 (1 + e^(-d Delta)), the "
            "code's m_e",
            sp.exp(Dl * phi_d) - m_e * (1 + sp.exp(-d_ * Dl)),
        ),
        Result(
            "a_d = floor(phi_d), and w_d is 0 at phi_d = a_d, 1 at a_d + 1 "
            "and rises between: 0 <= w_d < 1",
            a_part == r"a_d = \lfloor\varphi_d\rfloor"
            and sp.simplify(w_d.subs(phi, a)) == 0
            and sp.simplify(w_d.subs(phi, a + 1)) == 1
            and rise.is_positive is True,
            a_part,
        ),
        exact("the two points keep the energy", energy - sp.exp(phi * Dl)),
    ]
