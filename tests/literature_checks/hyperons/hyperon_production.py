"""Derivation checks of the hyperon page,
tests/literature_checks/hyperons/README.md. Sources:
  - Anticic et al. (NA49, 2010), arXiv:1004.1889v1, Sec. 9.3 (pp. 42-43): the
    Sigma ratios and yields, from the TeX source.
  - Aduszkiewicz et al. (NA61/SHINE, 2016, Eur. Phys. J. C 76, 198),
    arXiv:1510.03720v4, a PDF (transcribed below): the Lambda holds the
    Sigma0 (p. 2), x_F = p_L / p_beam in the cms (p. 2), <Lambda> (p. 10),
    Table 5 (p. 18) and Table 6 (p. 19).
  - Aduszkiewicz et al. (NA61/SHINE, 2020, Eur. Phys. J. C 80, 833),
    arXiv:2006.02062v2, a PDF (transcribed below): <Xi-> of Table 7 (p. 17).
  - Gazdzicki & Roehrich (1996, Z. Phys. C 71, 55), arXiv:hep-ex/9607004v1, a
    PDF (transcribed below): Table 1 (p. 16) and its text (p. 3).
  - Kichimi et al. (1978, Phys. Lett. B 72, 411): Table 1 of the HEPData
    record ins122211 and the abstract (transcribed below). The record's
    keyword gives sqrt(s) = 23.761 GeV (300 GeV/c). The title and the
    abstract give 405 GeV/c.
  - Kichimi et al. (1979, Phys. Rev. D 20, 37): sigma(Lambda) = 4.01 mb at
    405 GeV/c (abstract).
  - Ansorge et al. (UA5, 1989, Nucl. Phys. B 328, 36): the abstract and the
    HEPData record ins277298. The record says that their "LAMBDA" is the sum
    of LAMBDA, LAMBDABAR, SIGMA0 and SIGMABAR0. It gives a systematic error
    of 20 % (its Table 7).
  - Acharya et al. (ALICE, 2021, Eur. Phys. J. C 81, 256), arXiv:2005.11120v2,
    a PDF (transcribed below): Table 8 (p. 23) and the feed-down (p. 16).
  - Kelner, Aharonian & Bugayov (2006), arXiv:astro-ph/0606058v1, from the TeX
    source: eqs. 1 and 3 (the definition of F_pi) and eqs. 10-12 (SIBYLL).
  - PDG 2026, the listings of the six hyperons, PDF files: the hyperon
    decays as charm/pdg_charm.py transcribes them (SHORT_LIVED), and the mean
    lives (transcribed below).
The checks read the transcriptions of the PDF sources from the pages of the
PDF files: the numbers, the rows of the tables and the sentences. The page
takes one equation from them, x_F = p_L / p_beam. The check hyp.xlab reads
it from the text of the PDF and parses it. The abstracts of Kichimi et al.
and of Ansorge et al. are not in knowledge/papers/, so no check reads them.
The masses and constants are the code's (src/am3_mojo/utils/constants.mojo).

Run from the repository root:
  .venv/bin/python tests/literature_checks/common/run.py hyperon_production
"""

import decimal, math, re, unicodedata
from functools import lru_cache

import numpy as np
import sympy as sp
from scipy.integrate import quad
from scipy.optimize import brentq, least_squares
from scipy.special import beta as beta_fn

import latex
import mojo_constants
import pdf
import pdg_charm
from latex import KELNER, NA49
from verify import (
    Entry,
    Result,
    absent,
    derivation,
    exact,
    in_pdf,
    in_source,
    rounds_to,
    worst_of,
)

PAGE = "hyperons"
L = latex.page(PAGE)
# Each of these PDF files prints the page number 1 on its first page, so
# pdf.page_text needs no `first`.
GR_FILE = "arXiv-hep-ex9607004v1_Gazdzicki-Roehrich-1996.pdf"
NA61_16_FILE = "arXiv-1510.03720v4_Aduszkiewicz-et-al-2016-NA61.pdf"
NA61_20_FILE = "arXiv-2006.02062v2_Aduszkiewicz-et-al-2020-NA61.pdf"
ALICE_FILE = "arXiv-2005.11120v2_Acharya-et-al-2021-ALICE.pdf"
PDG_FILES = {
    "Lambda": "PDG-2026_listing_lambda.pdf",
    "Sigma+": "PDG-2026_listing_sigma-plus.pdf",
    "Sigma0": "PDG-2026_listing_sigma-zero.pdf",
    "Sigma-": "PDG-2026_listing_sigma-minus.pdf",
    "Xi0": "PDG-2026_listing_xi-zero.pdf",
    "Xi-": "PDG-2026_listing_xi-minus.pdf",
}
GR = "PDF " + GR_FILE
NA61_16 = "PDF " + NA61_16_FILE
ALICE = "PDF " + ALICE_FILE
PDG = "PDF PDG-2026_listing_lambda.pdf, _sigma-plus.pdf, _sigma-zero.pdf, "
PDG += "_sigma-minus.pdf, _xi-zero.pdf, _xi-minus.pdf"

# common/inventory.py reads the equations of this module from this list.
INVENTORY = [
    Entry(
        "hyp.shares",
        r"| Hyperon | Per $\Lambda + \Sigma^0$ | From |",
        "derived",
        "Anticic et al. 2010 (NA49), Sec. 9.3; Aduszkiewicz et al. 2020 "
        "(NA61/SHINE), Table 7; Xi0 = Xi- by isospin",
        "TeX " + NA49,
        file=PAGE,
    ),
    Entry(
        "hyp.F",
        r"F_Y(x, E_p) = c\thinspace x^{a - 1}(1 - x)^n",
        "model",
        "am3_mojo: a leading part with Feynman scaling and a central part in "
        "proportion to Kelner et al. 2006's F_pi (eq. 12)",
        "TeX " + KELNER,
        file=PAGE,
    ),
    Entry(
        "hyp.xlab",
        r"x = \frac{\gamma_\mathrm{cm}E^\ast + "
        r"\beta_\mathrm{cm}\gamma_\mathrm{cm}x_Fp^\ast}{E_p}",
        "derived",
        "a Lorentz transformation from the center-of-momentum frame to the "
        "lab; x_F of Aduszkiewicz et al. 2016 (p. 2)",
        NA61_16,
        file=PAGE,
    ),
    Entry(
        "hyp.jacobian",
        r"\frac{dn}{dx} = \frac{dn}{dx_F}\left(\frac{dx}{dx_F}\right)^{-1}",
        "derived",
        "the change of variables x_F -> x of hyp.xlab at fixed m_T",
        file=PAGE,
    ),
    Entry(
        "hyp.fit",
        r"| $c$ | $a$ | $n$ | $r_c$ | $\chi^2$ | Points |",
        "derived",
        "least squares of hyp.F to Aduszkiewicz et al. 2016 (Table 6, "
        "<Lambda>), Kichimi et al. 1978 (HEPData Table 1) and GR's Table 1 "
        "at 405 GeV/c",
        NA61_16,
        file=PAGE,
    ),
    Entry(
        "hyp.validation",
        r"| $E_p$ [GeV] | $10^2$ | $10^3$ | $10^4$ | $10^5$ | $10^6$ | $10^8$ |",
        "derived",
        "hyp.F with the parameters of hyp.fit, against GR's Table 1, UA5 "
        "(Ansorge et al. 1989) and ALICE (Acharya et al. 2021, Table 8)",
        ALICE,
        file=PAGE,
    ),
    Entry(
        "hyp.EY",
        r"$E_Y = \max(K_YT_p, \gamma_\mathrm{cm}m_\Lambda)$",
        "model",
        "am3_mojo, as for the kaons (kaons/README.md, pp.KK)",
        file=PAGE,
    ),
    Entry(
        "hyp.KY",
        r"$K_Y = E_t\langle x\rangle/(E_t-m_p)$",
        "model",
        "am3_mojo: the mean fraction of T_p at E_t, as K_K of the kaons",
        file=PAGE,
    ),
    Entry(
        "hyp.delta",
        r"\tilde n_Y(E_p) = n_t\left(\frac{1 - s_\mathrm{th}/s}"
        r"{1 - s_\mathrm{th}/s_t}\right)^{a_Y}",
        "model",
        "am3_mojo: the delta-functional approximation of Kelner et al. 2006 "
        "(eqs. 75-77), as for the kaons; fitted in hyp.lowfit",
        "TeX " + KELNER,
        file=PAGE,
    ),
    Entry(
        "hyp.lowfit",
        r"The exponents $a_Y$ = 3.076 and $b_Y$ = 0.01710 are a least-squares "
        r"fit to GR's Table 1.",
        "derived",
        "least squares of hyp.delta to GR's Table 1 below 100 GeV/c; n_t, "
        "<x> and K_Y from hyp.F at E_t",
        GR,
        file=PAGE,
    ),
    Entry(
        "hyp.kappa",
        r"\sigma_\mathrm{inel}(E_j)\thinspace\kappa_Y(E_j) = ",
        "derived",
        "the energy of the products of hyp.grid, which the protons lose",
        file=PAGE,
    ),
    Entry(
        "hyp.synchrotron",
        r"$\gamma \approx 2.6 \times 10^{14}$ $(1\ \mathrm{G}/B)$",
        "derived",
        "the synchrotron loss time of a charged hyperon equal to its decay "
        "time; PDG 2026 mean lives",
        PDG,
        file=PAGE,
    ),
    Entry(
        "hyp.twobody",
        r"$E^\ast = (M^2 + m_1^2 - m_2^2)/(2M)$",
        "standard",
        "two-body decay at rest; the mean share E*/M of an isotropic decay "
        "(hyp.kept derives both)",
        file=PAGE,
    ),
    Entry(
        "hyp.kept",
        r"| Hyperon | Modes | Share of the energy in pions and photons |",
        "derived",
        "PDG 2026 modes (charm/pdg_charm.py), renormalized, and two-body "
        "kinematics",
        PDG,
        file=PAGE,
    ),
    Entry(
        "hyp.products",
        r"| Product | Per $\Lambda + \Sigma^0$ | Energy, in units of the "
        r"energy of the $\Lambda + \Sigma^0$ |",
        "derived",
        "hyp.kept per Lambda + Sigma0 with the shares of hyp.shares",
        PDG,
        file=PAGE,
    ),
    Entry(
        "hyp.D",
        r"$D_q(x_k) = \sum_y f_yT_{y\to q}(x_k)$",
        "model",
        "am3_mojo: the products per Lambda + Sigma0 on the grid of the charm "
        "tables (charm/README.md, Tables on the grid)",
        file=PAGE,
    ),
    Entry(
        "hyp.grid",
        r"E_iQ_q(E_i) = n_H\Delta\sum_jK^q_{ij}\thinspace E_jN_p(E_j)",
        "derived",
        "the pp source of the kaon page (pp.source) with the products of the "
        "hyperons, on AM3's logarithmic grids (the rectangle rule in ln E_p "
        "and ln E_Y)",
        file=PAGE,
    ),
]
ALSO = {
    "hyp.xlab": (
        r"E^\ast = \left(m_T^2 + x_F^2p^{\ast 2}\right)^{1/2}",
        r"p^\ast = \left(\frac{s}{4} - m_p^2\right)^{1/2}",
    ),
    "hyp.jacobian": (
        r"\frac{dx}{dx_F} = \left(\frac{\gamma_\mathrm{cm}x_Fp^\ast}{E^\ast} + "
        r"\beta_\mathrm{cm}\gamma_\mathrm{cm}\right)\frac{p^\ast}{E_p}",
    ),
    "hyp.delta": (
        r"n_t = \int_0^1F_Y(x, E_t)\thinspace dx",
        r"s = 2m_p^2 + 2m_pE_p",
    ),
    "hyp.grid": (
        r"K^q_{ij} = c\thinspace\sigma_\mathrm{inel}(E_j)\sum_lY_{lj}",
        r"Y_{lj} = \Delta\thinspace\frac{E_l}{E_j}F_Y\negthinspace",
    ),
}

# ------------------------------------------------------ the transcriptions
# These snippets are from Sec. 9.3 of Anticic et al. (NA49) 2010, TeX source:
# the averages of the bubble-chamber data, the Lambda at sqrt(s) = 17.2 GeV and
# the charged Sigma.
NA49_TEX = (
    r"with values between 0.1 and 0.74 with an average of 0.4",
    r"which varies between 0.83 and 1.09 with an average of 0.99",
    r"shows a variation from 2 to 5.2 with an average of 3.3",
    r"to $\langle n_{\Lambda} \rangle$~=~0.12 per inelastic",
    r"This results in a contribution of 0.07 per inelastic event from "
    r"charged hyperons",
    r"\langle n_{\Sigma^+} \rangle &= 0.054",
    r"\langle n_{\Sigma^-} \rangle &= 0.016",
)
# The strings below with Greek letters are pieces of the text of the PDF
# files, as the PDF pages print them. The checks look for them on the pages.
# Both papers of NA61/SHINE have this beam momentum [GeV/c].
NA61_PLAB = 158.0
# Aduszkiewicz et al. (NA61/SHINE) 2020, Table 7 (p. 17), give
# <Xi-> = (3.3 +- 0.1 +- 0.6) x 10^-3 in inelastic p+p interactions at
# 158 GeV/c.
NA61_XI = ("3.3", "0.1", "0.6", -3)
NA61_XI_PAGE = 17
NA61_T7_CAPTION = (
    "Table 7: The mean multiplicity of Ξ− and Ξ+ hyperons produced in "
    "inelastic p+p interactions at {:.0f} GeV/c"
)
# The heading of the column holds the power of ten.
NA61_T7_HEAD = "⟨Ξ−⟩×10{}"
NA61_T7_ROW = "NA61/SHINE {} ± {} ± {}"
# These are the rows of x_F > 0 of Table 6 (p. 19) of Aduszkiewicz et al.
# (NA61/SHINE) 2016: x_F, dn/dx_F x 10^3, Delta_stat, Delta_sys^- and
# Delta_sys^+.
NA61_T6 = (
    ("0.05", "127.2", "2.3", "14.4", "3.0"),
    ("0.15", "107.3", "2.7", "18.5", "3.0"),
    ("0.25", "86.0", "3.8", "9.8", "4.0"),
    ("0.35", "67.0", "6.1", "25.8", "11.6"),
)
NA61_T6_PAGE = 19
# The caption and the headings give the order of the columns (the lower
# systematic error before the upper one) and the factor 10^3.
NA61_T6_HEAD = (
    "Table 6 pT integrated yield dn xF and the invariant cross section F(xF ).",
    "xF dn dxF ∆stat ∆ − sys ∆ + sys F(xF ) ∆stat ∆ − sys ∆ + sys",
    "×103 ×103 (mb)",
)
# Table 5 (p. 18) gives <m_T> - m_Lambda [GeV/c^2] at y = -1.5 ... 1.0.
NA61_T5 = ("0.156", "0.1687", "0.1813", "0.1777", "0.1697", "0.1640")
NA61_T5_PAGE = 18
# <m_T> - m_Lambda and its three errors are the last four columns.
NA61_T5_HEAD = (
    "Table 5 pT integrated yield dn dy , the inverse slope parameter T and "
    "the mean transverse mass ⟨mT ⟩− mΛ .",
    "⟨mT ⟩− mΛ ∆stat ∆ − sys ∆ + sys ×103 (MeV) ( GeV c2 )",
)
# P. 10 gives <Lambda> = 0.120 +- 0.006 (stat.) +- 0.010 (sys.). P. 2 gives
# x_F = p_L/p_beam, "with p_beam the incident proton momentum in the cms".
NA61_MULT = ("0.120", "0.006", "0.010")
NA61_MULT_PAGE = 10
NA61_MULT_ROW = (
    "interactions at {:.0f} GeV/c then reads as follows: "
    "⟨Λ⟩ = {} ± {} (stat.) ± {} (sys.)"
)
# P. 2 defines x_F with this equation, as the PDF prints it. The PDF breaks
# the word "incident" over two lines, so the sentence is in two pieces here.
NA61_XF_EQ = "xF = pL/pbeam"
NA61_XF = (
    NA61_XF_EQ + " is Feynman’s scaling variable with pbeam",
    "proton momentum in the cms",
)
# P. 2: the Lambda of NA61/SHINE holds the Sigma0.
NA61_SIGMA0 = (
    "denotes the sum of both Λ directly produced in strong p+p interactions "
    "and Λ from decays of Σ 0 hyperons"
)
# This is Table 1 (p. 16) of Gazdzicki & Roehrich 1996: p_LAB [GeV/c],
# <Lambda>_pp and its error. P. 3 says: "the results obtained at 24.5 GeV/c
# [14] are not included because the Lambda hyperon multiplicity presented there
# (see Table 1) is two times lower than the value expected using the
# systematics of all other measurements."
GR_T1 = (
    ("2.807", "0.00068", "0.00019"),
    ("3.67", "0.0033", "0.0006"),
    ("4.95", "0.0073", "0.0003"),
    ("5.52", "0.0127", "0.0011"),
    ("6", "0.0109", "0.0007"),
    ("6.92", "0.0172", "0.0010"),
    ("7.87", "0.0201", "0.0010"),
    ("12", "0.0388", "0.0006"),
    ("12.4", "0.035", "0.004"),
    ("19", "0.061", "0.002"),
    ("24", "0.0657", "0.0008"),
    ("24.5", "0.037", "0.007"),
    ("69", "0.109", "0.006"),
    ("100", "0.112", "0.013"),
    ("102", "0.099", "0.012"),
    ("147", "0.133", "0.006"),
    ("200", "0.08", "0.02"),
    ("205", "0.103", "0.011"),
    ("300", "0.111", "0.015"),
    ("300", "0.11", "0.01"),
    ("360", "0.12", "0.02"),
    ("400", "0.12", "0.01"),
    ("405", "0.125", "0.008"),
)
GR_T1_PAGE = 16
# The PDF text has no bar on the second <Lambda>, that of the anti-Lambda.
GR_T1_HEAD = ("Table 1", "pLAB [GeV/c] ⟨Λ⟩pp ⟨Λ⟩pp ⟨K0 S⟩pp")
GR_TEXT_PAGE = 3
GR_LEFT_OUT = (
    "the results obtained at 24.5 GeV/c [14] are not included because the Λ "
    "hyperon multiplicity presented there (see Table 1) is two times lower "
    "than the value expected using the systematics of all other measurements."
)
# P. 3: the Lambda of the compilation holds some of the Lambda of the Xi
# decays (the page's first section).
GR_XI = (
    "the Λ hyperons from Ξ decays are (at least in part) included in the "
    "published ⟨Λ⟩ multiplicity"
)
# This is Table 1 of Kichimi et al. 1978, HEPData ins122211, for
# pp -> Lambda X at 405 GeV/c: the |x_F| bin (x_F = p_L / p_max in the cms),
# d sigma / d|x_F| [mb] and its error. The abstract gives
# sigma(Lambda) = 4.05 +- 0.39 mb and sigma(Lambda-bar) = 0.63 +- 0.17 mb.
KICHIMI_T1 = (
    ("0.0", "0.2", "5.7", "1.1"),
    ("0.2", "0.4", "6.4", "1.0"),
    ("0.4", "0.6", "4.4", "0.8"),
    ("0.6", "0.8", "3.2", "0.8"),
    ("0.8", "1.0", "0.59", "0.34"),
)
KICHIMI_PLAB = 405.0
KICHIMI_ABSTRACT = ("4.05", "0.63")
# The abstract of Kichimi et al. 1979 gives sigma(Lambda) = 4.01 +- 0.35 mb at
# 405 GeV/c.
KICHIMI79_SIGMA = "4.01"
# The abstract of Ansorge et al. (UA5) 1989 gives the Lambda per inelastic
# event at sqrt(s) = 200 and 900 GeV. By the HEPData record, these are
# Lambda + Lambda-bar + Sigma0 + Sigma0-bar.
UA5 = (("200", "0.42", "0.11"), ("900", "0.66", "0.14"))
# Table 7 of the record gives a further systematic error of 20 % on these
# rates.
UA5_SYS = "20"
# This is Table 8 (p. 23) of Acharya et al. (ALICE) 2021, at
# sqrt(s) = 13 TeV: dN/dy of pi+ + pi-, Lambda + Lambda-bar and Xi- + Xi-bar+.
# By p. 16, the authors correct the Lambda for the feed-down of the Xi (not of
# the Sigma0).
ALICE_T8 = {"pi": "4.775", "Lambda": "0.1807", "Xi": "0.0198"}
ALICE_T8_PAGE = 23
ALICE_T8_CAPTION = (
    "Table 8: Average transverse momentum ⟨pT⟩ and pT-integrated yield dN/dy "
    "values"
)
# The table has a block for each energy. The PDF text has no bar on the
# antiparticles.
ALICE_T8_BLOCK = (
    "Collision energy: √s = 13 TeV",
    "Collision energy: √s = 7 TeV",
)
ALICE_T8_LABELS = {"pi": "π + + π−", "Lambda": "Λ + Λ", "Xi": "Ξ− + Ξ +"}
ALICE_FEED_PAGE = 16
ALICE_FEED = (
    "The yields for Λ (Λ) are significantly affected by secondary particles "
    "coming from the decays of Ξ− (Ξ + ) and Ξ0 (Ξ 0 ). The feed-down "
    "fraction is computed"
)
# These are from the TeX of Kelner, Aharonian & Bugayov 2006: eq. 1 (the
# definition of F_pi), eq. 3 (it counts the neutral pions) and eqs. 10-12
# (SIBYLL). The threshold factor ends eq. 12.
KELNER_EQ1 = (
    r"F_\pi(x,\,E_p)=\frac{E_p}{\sigma_{\rm inel}} \int"
    r"\frac{d^3 \sigma}{dp^3} \ d^2 p_t^{}"
)
KELNER_EQ3 = r"is the number of neutral $\pi$-mesons per one $p-p$ interaction"
KELNER_EQ12 = (
    r"4\alpha B_\pi x^{\alpha-1}\left(\frac{1-x^\alpha}"
    r"{1+rx^\alpha(1-x^\alpha)}\right)^4",
    r"\left(\frac{1}{1-x^\alpha}+\frac{r\,(1-2x^\alpha)}"
    r"{1+rx^\alpha(1-x^\alpha)}\right)",
    r"\left(1-\frac{m_\pi}{x\,E_p}\right)^{1/2}",
)
KELNER_EQ10 = (r"B_\pi=a+0.25", r"\alpha=\frac{0.98}{\sqrt{a}}")
KELNER_EQ10R = r"r=\frac{2.6}{\sqrt{a}}"
KELNER_EQ11 = (r"a=3.67+0.83\,L+0.075\,L^2", r"L=\ln(E_p/1\,{\rm TeV})")
# These are the mean lives [10^-10 s] of the PDG 2026 listings (OUR AVERAGE),
# with their pages: Lambda (p. 1), Sigma+ (p. 2), Sigma- (p. 1), Xi0 (p. 1),
# Xi- (p. 2).
TAU = {
    "Lambda": "2.617",
    "Sigma+": "0.8018",
    "Sigma-": "1.479",
    "Xi0": "2.90",
    "Xi-": "1.639",
}
TAU_PAGE = {"Lambda": 1, "Sigma+": 2, "Sigma-": 1, "Xi0": 1, "Xi-": 2}
# A listing prints the title of a section, then notes, then the heading of
# the columns, then the row of the average.
TAU_TITLE = {
    "Lambda": "Λ MEAN LIFE",
    "Sigma+": "Σ + MEAN LIFE",
    "Sigma-": "Σ − MEAN LIFE",
    "Xi0": "Ξ 0 MEAN LIFE",
    "Xi-": "Ξ − MEAN LIFE",
}
TAU_HEAD = "VALUE (10−10 s) EVTS DOCUMENT ID TECN COMMENT"
PDG_NAMES = (
    ("Gamma", "Γ"),
    ("Lambda", "Λ"),
    ("gamma", "γ"),
    ("pi", "π"),
    (" +- ", "±"),
    (" x 10^", " × 10"),
)

CONST = mojo_constants.read(
    (
        "MASS_P",
        "MASS_N",
        "MASS_PI",
        "MASS_PI0",
        "MASS_K",
        "MASS_E",
        "MASS_LAMBDA",
        "MASS_SIGMA_PLUS",
        "MASS_SIGMA0",
        "MASS_SIGMA_MINUS",
        "MASS_XI0",
        "MASS_XI_MINUS",
        "SIGMA_T",
        "C_LIGHT",
        "MEC2_ERG",
    )
)
MP, ML, MK = (float(CONST[k]) for k in ("MASS_P", "MASS_LAMBDA", "MASS_K"))
MASS = {
    "p": CONST["MASS_P"],
    "n": CONST["MASS_N"],
    "pi+": CONST["MASS_PI"],
    "pi-": CONST["MASS_PI"],
    "pi0": CONST["MASS_PI0"],
    "gamma": sp.Integer(0),
    "Lambda": CONST["MASS_LAMBDA"],
    "Sigma+": CONST["MASS_SIGMA_PLUS"],
    "Sigma0": CONST["MASS_SIGMA0"],
    "Sigma-": CONST["MASS_SIGMA_MINUS"],
    "Xi0": CONST["MASS_XI0"],
    "Xi-": CONST["MASS_XI_MINUS"],
}
NAMES = {
    r"$\Lambda$": "Lambda",
    r"$\Sigma^+$": "Sigma+",
    r"$\Sigma^0$": "Sigma0",
    r"$\Sigma^-$": "Sigma-",
    r"$\Xi^0$": "Xi0",
    r"$\Xi^-$": "Xi-",
    r"$\pi^+$": "pi+",
    r"$\pi^-$": "pi-",
    r"$\pi^0$": "pi0",
    r"$\gamma$": "gamma",
    r"$\mathrm p$": "p",
    r"$\mathrm n$": "n",
    r"$\mathrm e^+\mathrm e^-$ pairs": "ee",
}
KEPT = ("pi+", "pi-", "pi0", "gamma")
WORDS = {"ten": 10, "twelve": 12, "nine": 9, "four": 4}
E_T = 100.0  # the page's E_t [GeV], which check_lowfit checks


# ------------------------------------------------- the pages of the PDF files
def plain(text):
    """As pdf.flat, but with the spaces: they separate the cells of a row of
    a table."""
    return unicodedata.normalize("NFKC", text).translate(pdf.DASHES)


def read_pdf(what, name, page, problems):
    text = pdf.page_text(name, page)
    if text is None:
        return absent(what, name)
    lost = problems(plain(text))
    return Result(
        what,
        not lost,
        f"p. {page} of {name}" if not lost else " | ".join(lost)[:200],
    )


def rows_below(text, caption):
    """A number of a row can occur in another table of the page, so a check
    reads only the rows of its table."""
    lines = text.splitlines()
    at = [i for i, row in enumerate(lines) if row.startswith(plain(caption))]
    if len(at) != 1:
        return []
    return [row.split() for row in lines[at[0] + 1 :]]


def na61_table6(text):
    rows = rows_below(text, "Table 6")
    return [
        " ".join(want)
        for want in NA61_T6
        if [r[:5] for r in rows].count(list(want)) != 1
    ]


def na61_table5(text):
    """A row of Table 5 has y and three values with three errors each."""
    rows = [r for r in rows_below(text, "Table 5") if len(r) == 13]
    got = tuple(r[-4] for r in rows)
    return [] if got == NA61_T5 else [f"the table has {got}"]


def gr_table1(text):
    rows = [
        (r[0], r[1], r[3])
        for r in rows_below(text, "Table 1")
        if len(r) > 3 and r[2] == "±"
    ]
    if len(rows) != len(GR_T1):
        return [f"the table has {len(rows)} rows"]
    return [" ".join(g) for g, want in zip(rows, GR_T1) if g != want]


def alice_table8(text):
    """The block of 13 TeV prints dN/dy after the name of the hadron, as a
    number or as a number times a power of ten. Both have the statistical
    and the systematic error."""
    start, end = map(plain, ALICE_T8_BLOCK)
    if text.count(start) != 1 or text.count(end) != 1:
        return ["the two blocks of the table"]
    block = text.partition(start)[2].partition(end)[0].splitlines()
    lost = []
    for key, label in ALICE_T8_LABELS.items():
        label = plain(label)
        cells = [
            re.match(
                r" \(?([\d.]+) ± [\d.]+ ± [\d.]+\)?(?: × 10-(\d+))? ",
                row[len(label) :],
            )
            for row in block
            if row.startswith(label)
        ]
        if len(cells) != 1 or cells[0] is None:
            lost.append(f"no row of {label}")
            continue
        mantissa, power = cells[0].groups()
        value = decimal.Decimal(mantissa).scaleb(-int(power or 0))
        if value != decimal.Decimal(ALICE_T8[key]):
            lost.append(f"{label}: {value}")
    return lost


def mean_life(y):
    """The listing of the Xi- also has the mean life of the Xi-bar+ on the
    same page. So the heading of the columns alone does not mark the row."""

    def problems(text):
        text = pdf.flat(text)
        notes, head, row = text.partition(pdf.flat(TAU_TITLE[y]) * 4)[
            2
        ].partition(pdf.flat(TAU_HEAD))
        found = (
            head
            and "MEANLIFE" not in notes
            and re.match(re.escape(TAU[y]) + r"±[\d.]+OURAVERAGE", row)
        )
        return [] if found else [f"{TAU_TITLE[y]}: {row[:40]}"]

    return read_pdf(
        f"the PDF of the listing prints the mean life of {y} on "
        f"p. {TAU_PAGE[y]}",
        PDG_FILES[y],
        TAU_PAGE[y],
        problems,
    )


def listed_mode(mode):
    """The eta page uses this function too (eta/eta_production.py)."""
    row = f"{mode['pdg']} {mode['pdg_value']}"
    for name, printed in PDG_NAMES:
        row = row.replace(name, printed)
    return row


def listed_modes(y, file):
    return [
        in_pdf(
            f"the PDF of the listing prints {y}: {m['pdg']} on p. {m['page']}",
            file,
            m["page"],
            listed_mode(m),
        )
        for m in pdg_charm.SHORT_LIVED[y]["modes"]
    ]


def page_cites(what, citation):
    n = latex.text(PAGE).count(citation)
    return Result(what, n == 1, citation if n == 1 else f"{n} times")


def plab_to_E(p):
    return math.hypot(p, MP)


def s_of(E):
    return 2 * MP * MP + 2 * MP * E


# ------------------------------------------------------------ the shares
SHARES_HEAD = r"| Hyperon | Per $\Lambda + \Sigma^0$ | From |"
NA49_PIN = r"estimate the charged $\Sigma$ (their Sec. 9.3, pp. 42–43)"
XI_PIN = r"(NA61/SHINE) measured $\langle\Xi^-\rangle = "


def readme_shares():
    return {NAMES[r[0]]: r[1] for r in L.table(SHARES_HEAD)}


def shares():
    return {k: float(v) for k, v in readme_shares().items()}


def na49_numbers():
    text = L.line(NA49_PIN) + " " + L.line(XI_PIN)
    num = r"(\d+(?:\.\d+)?)"
    get = lambda pat: re.search(pat, text).groups()
    (s0,) = get(rf"\$\\Sigma\^0/\\Lambda\$ = {num}")
    (tot,) = get(
        rf"\$\(\\Sigma\^- \+ \\Sigma\^0 \+ \\Sigma\^\+\)/\\Lambda\$ = {num}"
    )
    (pm,) = get(rf"\$\\Sigma\^\+/\\Sigma\^-\$ = {num}")
    (lam,) = get(rf"\$\\langle\\Lambda\\rangle\$ = {num} per inelastic")
    (charged,) = get(rf"they find {num} charged")
    (sp_,) = get(rf"\$\\langle\\Sigma\^\+\\rangle\$ = {num}")
    (sm,) = get(rf"\$\\langle\\Sigma\^-\\rangle\$ = {num}")
    their = get(
        rf"Their {num} is \$\({num} - {num}\) \\times {num}\$ = {num}\."
    )
    xi = get(
        rf"\\langle\\Xi\^-\\rangle = \({num} \\pm {num} \\pm {num}\) "
        r"\\times 10\^\{(-?\d+)\}"
    )
    return dict(
        s0=s0,
        tot=tot,
        pm=pm,
        lam=lam,
        charged=charged,
        sp=sp_,
        sm=sm,
        their=their,
        xi=(*xi[:3], int(xi[3])),
    )


# These keys of na49_numbers() are in the order of the snippets of NA49_TEX.
NA49_KEYS = ("s0", "tot", "pm", "lam", "charged", "sp", "sm")


def na49_tex_numbers():
    return {
        k: re.findall(r"\d+(?:\.\d+)?", s)[-1]
        for k, s in zip(NA49_KEYS, NA49_TEX)
    }


def shares_results():
    n = na49_numbers()
    R = lambda t: sp.Rational(t)
    charged = (R(n["tot"]) - R(n["s0"])) * R(n["lam"])
    other = (R(n["tot"]) - R(n["s0"])) * R(n["lam"]) / (1 + R(n["s0"]))
    splus = charged * R(n["pm"]) / (1 + R(n["pm"]))
    sminus = charged / (1 + R(n["pm"]))
    rows = readme_shares()
    xi = R(n["xi"][0]) * sp.Integer(10) ** n["xi"][3]
    tex = na49_tex_numbers()
    want = {
        "Lambda": 1 - R(n["s0"]),
        "Sigma+": R(n["sp"]) / R(n["lam"]),
        "Sigma0": R(n["s0"]),
        "Sigma-": R(n["sm"]) / R(n["lam"]),
        "Xi0": xi / R(n["lam"]),
        "Xi-": xi / R(n["lam"]),
    }
    total = re.search(
        r"These are (\d+(?:\.\d+)?) hyperons per",
        L.line(r"The function `pp_hyperon_share`"),
    ).group(1)
    xi_line = L.line(r"The $\Xi$ are ")
    xi_sum, pct = re.search(
        r"The \$\\Xi\$ are (\d+(?:\.\d+)?) per .* at most (\d+(?:\.\d+)?) % of",
        xi_line,
    ).groups()
    return [
        Result(
            "the page's NA49 numbers are those of NA49_TEX: "
            + ", ".join(tex.values()),
            all(n[k] == tex[k] for k in tex),
            ", ".join(f"{k} {n[k]}" for k in tex if n[k] != tex[k])
            or "all equal",
        ),
        Result(
            f"NA49: ({n['tot']} - {n['s0']}) x {n['lam']} = "
            f"{n['their'][4]}, their {n['charged']} charged Sigma",
            n["their"][1:4] == (n["tot"], n["s0"], n["lam"])
            and n["their"][0] == n["charged"]
            and charged == R(n["their"][4])
            and rounds_to(charged, n["charged"]),
            f"{float(charged):.4f}",
        ),
        Result(
            "the other reading (ratios over the Lambda without the Sigma0) "
            f"gives {float(other):.4f}, not {n['charged']}",
            not rounds_to(other, n["charged"]),
            f"{float(other):.4f}",
        ),
        Result(
            f"Sigma+ = {n['sp']} and Sigma- = {n['sm']} from Sigma+/Sigma- = "
            f"{n['pm']}",
            rounds_to(splus, n["sp"]) and rounds_to(sminus, n["sm"]),
            f"{float(splus):.4f}, {float(sminus):.4f}",
        ),
        Result(
            "the table's shares: 1 - Sigma0/Lambda, <Sigma+>/<Lambda>, "
            "Sigma0/Lambda, <Sigma->/<Lambda>, <Xi->/<Lambda> (twice)",
            all(rounds_to(want[k], rows[k]) for k in want)
            and set(rows) == set(want),
            ", ".join(f"{k} {float(v):.5g}" for k, v in want.items()),
        ),
        Result(
            f"{total} hyperons per Lambda + Sigma0 (the sum of the table)",
            rounds_to(sum(sp.Rational(v) for v in rows.values()), total),
            f"{float(sum(sp.Rational(v) for v in rows.values())):.5f}",
        ),
        Result(
            f"the Xi are {xi_sum} per Lambda + Sigma0, {pct} %",
            rounds_to(want["Xi0"] + want["Xi-"], xi_sum)
            and rounds_to(100 * (want["Xi0"] + want["Xi-"]), pct),
            f"{float(want['Xi0'] + want['Xi-']):.4f}",
        ),
        Result(
            "the page's <Xi-> is NA61/SHINE's (Table 7)",
            n["xi"] == NA61_XI,
            "({} +- {} +- {}) x 10^{}".format(*n["xi"]),
        ),
    ]


@derivation("hyp.shares")
def check_shares():
    """The shares of the hyperons per Lambda + Sigma0 follow from NA49's
    averages and NA61/SHINE's Xi-. NA49's 0.07 charged Sigma need both ratios
    over the measured Lambda, which holds the Sigma0. The page quotes these
    numbers as the transcriptions give them."""
    out = [
        in_source("NA49's Sec. 9.3 as transcribed", NA49, *NA49_TEX),
        in_pdf(
            f"the PDF of NA61/SHINE 2020 prints <Xi-> in Table 7 "
            f"(p. {NA61_XI_PAGE})",
            NA61_20_FILE,
            NA61_XI_PAGE,
            NA61_T7_CAPTION.format(NA61_PLAB),
            NA61_T7_HEAD.format(NA61_XI[3]),
            NA61_T7_ROW.format(*NA61_XI[:3]),
        ),
        page_cites(
            "the page cites this page of NA61/SHINE 2020",
            f"(their Table 7, p. {NA61_XI_PAGE})",
        ),
        in_pdf(
            "the PDF of NA61/SHINE 2016: the Lambda holds the Sigma0 (p. 2)",
            NA61_16_FILE,
            2,
            NA61_SIGMA0,
        ),
    ]
    return out + shares_results()


# ------------------------------------------------- Kelner et al.'s F_pi
X, EP = sp.symbols("x E_p", positive=True)


@lru_cache(None)
def kelner_hat():
    """The energies are in GeV, so L = ln(E_p / 1000)."""
    al, B, r, a, Ls = sp.symbols("alpha B_pi r a L", positive=True)
    toks = {r"\alpha": al, r"B_\pi": B, "x": X, "r": r}
    shape = latex.to_sympy(KELNER_EQ12[0], toks) * latex.to_sympy(
        KELNER_EQ12[1], toks
    )
    sub = {
        B: latex.to_sympy(KELNER_EQ10[0].split("=")[1], {"a": a}),
        al: latex.to_sympy(KELNER_EQ10[1].split("=")[1], {"a": a}),
        r: latex.to_sympy(KELNER_EQ10R.split("=")[1], {"a": a}),
    }
    a_of_L = latex.to_sympy(KELNER_EQ11[0].split("=")[1], {"L": Ls})
    expr = shape.subs(sub).subs(a, a_of_L).subs(Ls, sp.log(EP / 1000))
    return sp.nsimplify(expr, rational=True)


@lru_cache(None)
def kelner_hat_np():
    return sp.lambdify((X, EP), kelner_hat(), "numpy")


# ------------------------------------------------------- the spectrum F_Y
F_PIN = r"F_Y(x, E_p) = c\thinspace x^{a - 1}(1 - x)^n"
C_, A_, N_, RC_, ML_ = sp.symbols("c a n r_c m_Lambda", positive=True)
FHAT = sp.Function("Fhat")


def readme_F():
    eq = L.display(F_PIN)
    return L.to_sympy(
        L.sides(eq)[1],
        {
            "c": C_,
            "x": X,
            "a": A_,
            "n": N_,
            "r_c": RC_,
            r"m_\Lambda": ML_,
            "E_p": EP,
        },
        {r"\hat F_\pi": FHAT},
    )


def readme_fit_params():
    head = r"| $c$ | $a$ | $n$ | $r_c$ | $\chi^2$ | Points |"
    (row,) = L.table(head)
    return row


def F_numeric():
    """F_Y is zero for x E_p <= m_Lambda and for x >= 1, as the page's text
    states."""
    expr = readme_F().subs(ML_, sp.nsimplify(CONST["MASS_LAMBDA"]))
    f = sp.lambdify(
        (X, EP, C_, A_, N_, RC_), expr, [{"Fhat": kelner_hat_np()}, "numpy"]
    )

    def F(x, Ep, p):
        x = np.asarray(x, float)
        ok = (x * Ep > ML) & (x < 1)
        xs = np.where(ok, x, 0.5)
        with np.errstate(invalid="ignore"):
            return np.where(ok, f(xs, Ep, *p), 0.0)

    return F


def moments(F, Ep, p, N=4000):
    """The sum leaves out the first point, because rounding can put it on
    either side of the threshold."""
    u0 = math.log(ML / Ep)
    h = -u0 / N
    x = np.exp(u0 + h * np.arange(N + 1))
    x[-1] = 1.0
    w = np.full(N + 1, h)
    w[0] = w[-1] = h / 2
    f = F(x, Ep, p) * x
    f[0] = 0.0
    return float(np.sum(w * f)), float(np.sum(w * f * x))


# ----------------------------------------------- x_F and x (hyp.xlab)
XLAB_PIN = (
    r"x = \frac{\gamma_\mathrm{cm}E^\ast + "
    r"\beta_\mathrm{cm}\gamma_\mathrm{cm}x_Fp^\ast}{E_p}"
)
JAC_PIN = r"\frac{dn}{dx} = \frac{dn}{dx_F}\left(\frac{dx}{dx_F}\right)^{-1}"
G_, BG_, ES_, XF_, PS_, MT_, S_, MP_, PP_ = sp.symbols(
    "gamma_cm betagamma_cm E_star x_F p_star m_T s m_p p_p", positive=True
)
XTOK = {
    r"\gamma_\mathrm{cm}": G_,
    r"\beta_\mathrm{cm}\gamma_\mathrm{cm}": BG_,
    r"E^\ast": ES_,
    "x_F": XF_,
    r"p^{\ast 2}": PS_**2,
    r"p^\ast": PS_,
    "E_p": EP,
    "m_T": MT_,
    "s": S_,
    "m_p": MP_,
}


def readme_xlab():
    eq = L.display(XLAB_PIN)
    x_ = L.to_sympy(L.sides(L.part(eq, "x ="))[1], XTOK)
    es = L.to_sympy(L.sides(L.part(eq, r"E^\ast ="))[1], XTOK)
    ps = L.to_sympy(L.sides(L.part(eq, r"p^\ast ="))[1], XTOK)
    return x_, es, ps


def readme_frame():
    g = L.to_sympy(
        L.after(r"Lorentz factor $\gamma_\mathrm{cm} = ").rstrip("$"),
        {"E_p": EP, "m_p": MP_, "s": S_},
    )
    line = L.line(r"Its $\beta_\mathrm{cm}\gamma_\mathrm{cm}$ is $")
    bg = L.to_sympy(
        re.search(r"is \$([^$]+)\$, with the beam", line).group(1),
        {"p_p": PP_, "s": S_},
    )
    return g, bg


def readme_mT():
    line = L.line(r"The fit takes one transverse mass, $m_T = m_\Lambda$ + ")
    return float(
        re.search(r"\$m_T = m_\\Lambda\$ \+ (\d+(?:\.\d+)?) GeV", line).group(1)
    )


@lru_cache(None)
def lab_functions():
    x_, es, ps = readme_xlab()
    g, bg = readme_frame()
    eq = L.display(JAC_PIN)
    jac = L.to_sympy(L.sides(L.part(eq, r"\frac{dx}{dx_F} ="))[1], XTOK)
    sub = lambda e: e.subs({ES_: es}).subs({PS_: ps, G_: g, BG_: bg})
    full = {
        "x": sub(x_),
        "jac": sub(jac),
    }
    vals = {
        MP_: sp.nsimplify(CONST["MASS_P"]),
        MT_: sp.nsimplify(CONST["MASS_LAMBDA"]) + sp.nsimplify(readme_mT()),
    }
    args = (XF_, PP_)

    def at(e):
        e = e.subs({S_: 2 * MP_**2 + 2 * MP_ * EP}).subs(
            {EP: sp.sqrt(PP_**2 + MP_**2)}
        )
        return sp.lambdify(args, e.subs(vals), "numpy")

    return at(full["x"]), at(full["jac"])


def printed_pl():
    """The p_beam of NA61/SHINE 2016 is the p* of the page."""
    p_l = sp.Symbol("p_L", positive=True)
    names = {"xF": XF_, "pL": p_l, "pbeam": PS_}
    left, right = NA61_XF_EQ.split(" = ")
    upper, lower = right.split("/")
    return sp.solve(sp.Eq(names[left], names[upper] / names[lower]), p_l)[0]


def xlab_results():
    x_, es, ps = readme_xlab()
    g, bg = readme_frame()
    Ep_, pp_, m = EP, PP_, MP_
    s_ = 2 * m**2 + 2 * m * Ep_
    beta = pp_ / (Ep_ + m)
    gam = 1 / sp.sqrt(1 - beta**2)
    on_shell = {Ep_: sp.sqrt(pp_**2 + m**2)}
    p_l = printed_pl()
    lab_E = gam * (ES_ + beta * p_l)
    p_cm = gam * (pp_ - beta * Ep_)
    # The parameterization p_p = m (v^2 - 1)/(2v), E_p = m (v^2 + 1)/(2v) is
    # rational. With v = (1 + w)^2, sqrt(s) = m (v + 1)/(1 + w) is rational too.
    w = sp.Symbol("w", positive=True)
    v = (1 + w) ** 2
    par = {pp_: m * (v**2 - 1) / (2 * v), EP: m * (v**2 + 1) / (2 * v)}
    simp = lambda e: sp.simplify(sp.factor(e.subs(on_shell).subs(par)))
    page_x = x_ * Ep_
    lhs = {S_: s_}
    out = [
        exact(
            "gamma_cm = (E_p + m_p)/sqrt(s) is the Lorentz factor of the "
            "frame of zero momentum, s = 2 m_p^2 + 2 m_p E_p",
            simp(g.subs(lhs) - gam),
        ),
        exact(
            "beta_cm gamma_cm = p_p/sqrt(s)",
            simp(bg.subs(lhs) - beta * gam),
        ),
        exact(
            "p* = (s/4 - m_p^2)^(1/2) is the beam proton's momentum in that "
            "frame",
            simp(ps.subs(lhs) - p_cm),
        ),
        exact(
            "x E_p = gamma_cm E* + beta_cm gamma_cm x_F p*: the hyperon's lab "
            "energy",
            simp((page_x.subs({G_: g, BG_: bg}).subs(lhs)) - lab_E),
        ),
        exact(
            "E* = (m_T^2 + p_L*^2)^(1/2) with p_L* = x_F p*",
            sp.simplify(es**2 - (MT_**2 + p_l**2)),
        ),
    ]
    xf, _ = lab_functions()
    at158 = [float(xf(v_, NA61_PLAB)) for v_ in (0.05, 0.35)]
    at405 = [float(xf(v_, KICHIMI_PLAB)) for v_ in (0.2, 0.4, 1.0)]
    line = L.line(r"At 158 GeV/c, $x_F$ = 0.05 to 0.35 become")
    got158 = re.search(
        r"At 158 GeV/c, \$x_F\$ = 0.05 to 0.35 become \$x\$ = (\d+(?:\.\d+)?) to "
        r"(\d+(?:\.\d+)?)\.",
        line,
    ).groups()
    got405 = re.search(
        r"At 405 GeV/c, \$x_F\$ = 0.2, 0.4 and 1 become \$x\$ = (\d+(?:\.\d+)?), "
        r"(\d+(?:\.\d+)?) and (\d+(?:\.\d+)?)\.",
        line,
    ).groups()
    out += [
        Result(
            f"at 158 GeV/c, x_F = 0.05 and 0.35 give x = {', '.join(got158)}",
            all(rounds_to(a, b) for a, b in zip(at158, got158)),
            ", ".join(f"{v_:.4f}" for v_ in at158),
        ),
        Result(
            f"at 405 GeV/c, x_F = 0.2, 0.4 and 1 give x = {', '.join(got405)}",
            all(rounds_to(a, b) for a, b in zip(at405, got405)),
            ", ".join(f"{v_:.4f}" for v_ in at405),
        ),
    ]
    # Kichimi et al.'s p_max is that of the Lambda against the lightest
    # recoil, p K+.
    E405 = plab_to_E(KICHIMI_PLAB)
    s405 = s_of(E405)
    M = MP + MK
    pmax = math.sqrt((s405 - (ML + M) ** 2) * (s405 - (ML - M) ** 2)) / (
        2 * math.sqrt(s405)
    )
    pstar = math.sqrt(s405 / 4 - MP * MP)
    (less,) = re.search(
        r"for \$p\^\\ast\$, (\d+(?:\.\d+)?) % less at 405 GeV/c",
        L.line(r"Kichimi et al. take the largest momentum"),
    ).groups()
    mT = readme_mT()
    t5 = [float(v_) for v_ in NA61_T5]
    (lo, hi) = re.search(
        r"exceeds \$m_\\Lambda\$ by (\d+(?:\.\d+)?) to (\d+(?:\.\d+)?) GeV",
        L.line(r"the mean transverse mass exceeds"),
    ).groups()
    out += [
        Result(
            f"p_max of a Lambda (recoil p K+) is {less} % less than p* at "
            "405 GeV/c",
            rounds_to(100 * (1 - pmax / pstar), less),
            f"{100 * (1 - pmax / pstar):.3f} %",
        ),
        Result(
            f"m_T - m_Lambda = {mT} GeV lies in NA61's {lo} to {hi} GeV "
            "(Table 5)",
            min(t5) <= mT <= max(t5)
            and rounds_to(min(t5), lo)
            and rounds_to(max(t5), hi),
            f"{min(t5)}-{max(t5)}",
        ),
    ]
    return out


@derivation("hyp.xlab")
def check_xlab():
    """The page's x(x_F) is the Lorentz transformation of a hyperon of
    transverse mass m_T from the center-of-momentum frame to the lab, and its
    numbers follow. The PDF of NA61/SHINE 2016 prints the definition of x_F
    and the transverse masses of Table 5."""
    return [
        in_pdf(
            "the PDF of NA61/SHINE 2016 defines x_F in the cms (p. 2)",
            NA61_16_FILE,
            2,
            *NA61_XF,
        ),
        in_pdf(
            f"the PDF prints the heading of Table 5 (p. {NA61_T5_PAGE})",
            NA61_16_FILE,
            NA61_T5_PAGE,
            *NA61_T5_HEAD,
        ),
        read_pdf(
            "the six <m_T> - m_Lambda of Table 5 are those of the PDF",
            NA61_16_FILE,
            NA61_T5_PAGE,
            na61_table5,
        ),
    ] + xlab_results()


@derivation("hyp.jacobian")
def check_jacobian():
    """dx/dx_F is the derivative of the page's x(x_F) at fixed m_T, and
    dn/dx follows by the chain rule."""
    x_, es, ps = readme_xlab()
    eq = L.display(JAC_PIN)
    jac = L.to_sympy(L.sides(L.part(eq, r"\frac{dx}{dx_F} ="))[1], XTOK)
    DNF, J = sp.symbols("dndxF J", positive=True)
    chain = L.to_sympy(
        L.sides(L.part(eq, r"\frac{dn}{dx} ="))[1],
        {r"\frac{dn}{dx_F}": DNF, r"\frac{dx}{dx_F}": J},
    )
    deriv = sp.diff(x_.subs(ES_, es), XF_)
    return [
        exact(
            "dx/dx_F = d/dx_F of (gamma E* + beta gamma x_F p*)/E_p",
            sp.simplify(jac.subs(ES_, es) - deriv),
        ),
        exact(
            "dn/dx = (dn/dx_F) / (dx/dx_F)",
            chain - DNF / J,
        ),
    ]


# -------------------------------------------------------------- the fit
def fit_points(F):
    """The ten points of the fit and their residuals. Each residual is in
    units of the error of its point, so the fit weights the points by their
    errors.
      - NA61/SHINE 2016 at 158 GeV/c: dn/dx_F at x_F = 0.05, 0.15, 0.25 and
        0.35, the forward hemisphere of Table 6. The error adds the
        statistical error and the larger systematic error in quadrature. The
        page's x(x_F) and dx/dx_F turn each point into dn/dx at x.
      - Kichimi et al. 1978 at 405 GeV/c: d sigma/d|x_F| in the four bins
        from |x_F| = 0.2 to 1. The bins cover both hemispheres, so half of
        it over sigma_inel gives dn/dx_F. Here sigma_inel is the Lambda
        cross section of Kichimi et al. 1979 over GR's multiplicity at
        405 GeV/c. There x is close to x_F (hyp.xlab), so the fit takes the
        bins in x_F as bins in x. It compares the mean of F over each bin.
      - The multiplicities <Lambda> at 158 GeV/c (NA61/SHINE 2016, p. 10,
        its two errors added in quadrature) and at 405 GeV/c (the last row
        of GR's Table 1)."""
    xf, jac = lab_functions()
    na61 = []
    for xF, v, st, sm, spl in NA61_T6:
        e = math.hypot(float(st), max(float(sm), float(spl)))
        J = float(jac(float(xF), NA61_PLAB))
        x = float(xf(float(xF), NA61_PLAB))
        na61.append((x, float(v) * 1e-3 / J, e * 1e-3 / J))
    sigma = float(KICHIMI79_SIGMA) / float(GR_T1[-1][1])
    kich = [
        (float(lo), float(hi), float(v) / 2 / sigma, float(e) / 2 / sigma)
        for lo, hi, v, e in KICHIMI_T1
        if float(lo) >= 0.2
    ]
    mult = [
        (
            NA61_PLAB,
            float(NA61_MULT[0]),
            math.hypot(*map(float, NA61_MULT[1:])),
        ),
        (405.0, float(GR_T1[-1][1]), float(GR_T1[-1][2])),
    ]
    E158 = plab_to_E(NA61_PLAB)
    E405 = plab_to_E(KICHIMI_PLAB)

    def resid(p):
        r = [(F(xl, E158, p) - v) / e for xl, v, e in na61]
        for lo, hi, v, e in kich:
            m = quad(lambda x: float(F(x, E405, p)), lo, hi, limit=200)[0]
            r.append((m / (hi - lo) - v) / e)
        for pl, v, e in mult:
            r.append((moments(F, plab_to_E(pl), p)[0] - v) / e)
        return np.array(r, float)

    return resid, sigma, len(na61) + len(kich) + len(mult)


@lru_cache(None)
def refit():
    F = F_numeric()
    resid, sigma, npts = fit_points(F)
    best = least_squares(
        resid,
        [0.3, 1.5, 1.5, 0.05],
        bounds=([0, 0.01, 0.01, 0], [10, 5, 10, 1]),
        xtol=1e-14,
        ftol=1e-14,
    )
    return tuple(best.x), float((best.fun**2).sum()), sigma, npts


def fit_results():
    p, chi2, sigma, npts = refit()
    binned = sum(
        (float(hi) - float(lo)) * float(v) for lo, hi, v, _ in KICHIMI_T1
    )
    row = readme_fit_params()
    printed = row[:4]
    line = L.line(
        r"over the inelastic cross section of $\mathrm{pp}$ collisions, "
    )
    (sig_text,) = re.search(
        r"collisions, \$\\sigma_\\mathrm\{inel\}\$ = (\d+(?:\.\d+)?) mb", line
    ).groups()
    return [
        Result(
            f"c, a, n, r_c = {', '.join(printed)} (least squares, "
            f"{npts} points)",
            all(rounds_to(g, c) for g, c in zip(p, printed)),
            ", ".join(f"{g:.6g}" for g in p),
        ),
        Result(
            f"chi^2 = {row[4]} for {row[5]} points",
            rounds_to(chi2, row[4]) and int(row[5]) == npts,
            f"{chi2:.4f}",
        ),
        Result(
            f"sigma_inel = {KICHIMI79_SIGMA} mb / {GR_T1[-1][1]} = "
            f"{sig_text} mb",
            rounds_to(sigma, sig_text),
            f"{sigma:.3f} mb",
        ),
        Result(
            "Kichimi et al.'s bins add up to the sigma(Lambda) of their "
            f"abstract, {KICHIMI_ABSTRACT[0]} mb, within 1 % (so the table "
            "is d sigma/d|x_F| in mb)",
            abs(binned / float(KICHIMI_ABSTRACT[0]) - 1) < 0.01,
            f"{binned:.3f} mb",
        ),
    ]


@derivation("hyp.fit")
def check_fit():
    """The page's four parameters are the least-squares fit of its F_Y to
    the transcribed data, converted to x by the page's x(x_F)."""
    out = [
        in_source(
            "Kelner et al.'s eqs. 1, 3 and 10-12 as transcribed",
            KELNER,
            KELNER_EQ1,
            KELNER_EQ3,
            *KELNER_EQ12,
            *KELNER_EQ10,
            KELNER_EQ10R,
            *KELNER_EQ11,
        ),
        in_pdf(
            f"the PDF of NA61/SHINE 2016 prints the heading of Table 6 "
            f"(p. {NA61_T6_PAGE})",
            NA61_16_FILE,
            NA61_T6_PAGE,
            *NA61_T6_HEAD,
        ),
        read_pdf(
            "the four rows of x_F > 0 of Table 6 are those of the PDF",
            NA61_16_FILE,
            NA61_T6_PAGE,
            na61_table6,
        ),
        in_pdf(
            f"the PDF prints <Lambda> at 158 GeV/c (p. {NA61_MULT_PAGE})",
            NA61_16_FILE,
            NA61_MULT_PAGE,
            NA61_MULT_ROW.format(NA61_PLAB, *NA61_MULT),
        ),
    ]
    return out + fit_results()


# ------------------------------------------------- the spectrum, checked
VALID_HEAD = (
    r"| $E_p$ [GeV] | $10^2$ | $10^3$ | $10^4$ | $10^5$ | $10^6$ | $10^8$ |"
)


def page_params():
    return tuple(float(v) for v in readme_fit_params()[:4])


def validation_results():
    F = F_numeric()
    p = page_params()
    (row,) = L.table(VALID_HEAD)
    energies = [10.0 ** int(e) for e in re.findall(r"10\^(\d+)", VALID_HEAD)]
    model = [moments(F, E, p)[0] for E in energies]
    out = [
        Result(
            "Lambda + Sigma0 per collision at 10^2 ... 10^8 GeV",
            all(rounds_to(m, v) for m, v in zip(model, row[1:])),
            ", ".join(f"{m:.4f}" for m in model),
        )
    ]
    c, a, n, rc = p
    lead = c * beta_fn(a, n + 1)
    text = L.line(r"The leading part makes ")
    (lead_text,) = re.search(r"makes (\d+(?:\.\d+)?) of them", text).groups()
    out.append(
        Result(
            f"the leading part, c B(a, n + 1) = {lead_text}",
            rounds_to(lead, lead_text),
            f"{lead:.5f}",
        )
    )
    gr = [
        (float(a_), float(b_), float(e_))
        for a_, b_, e_ in GR_T1
        if float(a_) >= 100
    ]
    pulls = [(v - moments(F, plab_to_E(pl), p)[0]) / e for pl, v, e in gr]
    gline = L.line(r"GR's Table 1 from 100 to 405 GeV/c holds")
    n_all, n_in, within, at, above = re.search(
        r"holds (\w+) points, one of them in the fit\. (\w+) lie within "
        r"(\d+(?:\.\d+)?) standard deviations of the spectrum\. The point at "
        r"(\d+(?:\.\d+)?) GeV/c lies (\d+(?:\.\d+)?) standard",
        gline,
    ).groups()
    big = max(range(len(gr)), key=lambda i: abs(pulls[i]))
    rest = [abs(q) for i, q in enumerate(pulls) if i != big]
    out.append(
        Result(
            f"GR from 100 GeV/c: {n_all} points, {n_in} within {within} sigma, "
            f"the {at} GeV/c point {above} sigma above",
            WORDS[n_all] == len(gr)
            and WORDS[n_in.lower()] == len(rest)
            and worst_of(rest) <= float(within)
            and gr[big][0] == float(at)
            and rounds_to(pulls[big], above),
            ", ".join(f"{q:+.2f}" for q in pulls),
        )
    )
    # UA5's numbers are Lambda + Lambda-bar + Sigma0 + Sigma0-bar, so the
    # spectrum compares with half of them. In p pbar collisions, only the
    # proton makes a leading Lambda. So half of their number is the mean of
    # the Lambda + Sigma0 and the Lambda-bar + Sigma0-bar of pp collisions.
    # The Lambda + Sigma0 lie above this mean by half the leading part. The
    # standard deviations take UA5's statistical errors only.
    uline = L.line(r"The spectrum lies ")
    s1, s2 = re.search(
        r"The spectrum lies (\d+(?:\.\d+)?) and (\d+(?:\.\d+)?) standard deviations above "
        r"half",
        uline,
    ).groups()
    half_lead = re.search(
        r"by half the leading part, (\d+(?:\.\d+)?)\.", uline
    ).group(1)
    sys_t = re.search(r"a systematic error of (\d+) %", uline).group(1)
    ups = []
    for rs, v, e in UA5:
        E = (float(rs) ** 2 - 2 * MP * MP) / (2 * MP)
        ups.append((moments(F, E, p)[0] - float(v) / 2) / (float(e) / 2))
    out.append(
        Result(
            f"UA5: the spectrum {s1} and {s2} sigma (statistical) above half "
            f"of their numbers, half the leading part {half_lead}, the "
            f"record's systematic error {sys_t} %",
            rounds_to(ups[0], s1)
            and rounds_to(ups[1], s2)
            and rounds_to(lead / 2, half_lead)
            and sys_t == UA5_SYS,
            f"{ups[0]:.3f}, {ups[1]:.3f}; {lead / 2:.4f}",
        )
    )
    aline = L.line(r"(ALICE) give the number of particles per collision")
    lam_t, pi_t, ratio, rc_t = re.search(
        r"\(their Table 8, p\. 23\): (\d+(?:\.\d+)?) for .* and (\d+(?:\.\d+)?) for "
        r".* The ratio, (\d+(?:\.\d+)?), compares with \$r_c\$ = (\d+(?:\.\d+)?)\.",
        aline,
    ).groups()
    r_alice = float(ALICE_T8["Lambda"]) / float(ALICE_T8["pi"])
    out.append(
        Result(
            f"ALICE: (Lambda + Lambda-bar)/(pi+ + pi-) = {ratio}, r_c = {rc_t}",
            lam_t == ALICE_T8["Lambda"]
            and pi_t == ALICE_T8["pi"]
            and rounds_to(r_alice, ratio)
            and rounds_to(rc, rc_t),
            f"{r_alice:.4f}",
        )
    )
    xline = L.line(r"give 0.0198 for $\Xi^- + \bar\Xi^+$")
    xi_t, frac_t, times = re.search(
        r"give (\d+(?:\.\d+)?) for .* This is (\d+(?:\.\d+)?) of their .*, (\w+) times the "
        r"share",
        xline,
    ).groups()
    frac = float(ALICE_T8["Xi"]) / float(ALICE_T8["Lambda"])
    share_xi = shares()["Xi-"]
    out.append(
        Result(
            f"ALICE's Xi: {frac_t} of their Lambda, {times} times the share "
            "of the Xi-",
            xi_t == ALICE_T8["Xi"]
            and rounds_to(frac, frac_t)
            and round(frac / share_xi) == WORDS[times],
            f"{frac:.4f}, {frac / share_xi:.2f}",
        )
    )
    cline = L.line(r"the central part takes ")
    (pct,) = re.search(
        r"the central part takes (\d+(?:\.\d+)?) % of", cline
    ).groups()
    n6, e6 = moments(F, 1e6, p)
    lead_only = moments(F, 1e6, (c, a, n, 0.0))[1]
    out.append(
        Result(
            f"at 10^6 GeV, the central part takes {pct} % of the energy",
            rounds_to(100 * (e6 - lead_only) / e6, pct),
            f"{100 * (e6 - lead_only) / e6:.2f} %",
        )
    )
    return out


@derivation("hyp.validation")
def check_validation():
    """The page's multiplicities and its comparisons with GR, UA5 and ALICE
    follow from its F_Y, fit and shares. So do its numbers on ALICE's Xi and
    the central part. The PDF of ALICE prints the three dN/dy of Table 8 and
    the feed-down."""
    return [
        in_pdf(
            f"the PDF of ALICE prints the caption of Table 8 "
            f"(p. {ALICE_T8_PAGE})",
            ALICE_FILE,
            ALICE_T8_PAGE,
            ALICE_T8_CAPTION,
        ),
        read_pdf(
            "the three dN/dy at 13 TeV of Table 8 are those of the PDF",
            ALICE_FILE,
            ALICE_T8_PAGE,
            alice_table8,
        ),
        in_pdf(
            f"the PDF of ALICE: the feed-down of the Xi (p. {ALICE_FEED_PAGE})",
            ALICE_FILE,
            ALICE_FEED_PAGE,
            ALICE_FEED,
        ),
        page_cites(
            "the page cites this page of ALICE",
            f"but not the $\\Xi$ decays (their p. {ALICE_FEED_PAGE})",
        ),
    ] + validation_results()


# ------------------------------------------------- below 100 GeV
DELTA_PIN = (
    r"\tilde n_Y(E_p) = n_t\left(\frac{1 - s_\mathrm{th}/s}"
    r"{1 - s_\mathrm{th}/s_t}\right)^{a_Y}"
)
LOW_LINE = r"The threshold of $\mathrm{pp} \to"
LOWFIT_LINE = r"are a least-squares fit to GR's Table 1."
NT_, ST_, STH_, AY_, BY_ = sp.symbols("n_t s_t s_th a_Y b_Y", positive=True)


def readme_delta():
    eq = L.display(DELTA_PIN)
    return L.to_sympy(
        L.sides(L.part(eq, r"\tilde n_Y(E_p) ="))[1],
        {
            "n_t": NT_,
            r"s_\mathrm{th}": STH_,
            "s_t": ST_,
            "s": S_,
            "a_Y": AY_,
            "b_Y": BY_,
        },
    )


def readme_exponents():
    a_t, b_t = re.search(
        r"\$a_Y\$ = (\d+(?:\.\d+)?) and \$b_Y\$ = (\d+(?:\.\d+)?)",
        L.line(LOWFIT_LINE),
    ).groups()
    return float(a_t), float(b_t)


def n_tilde_numeric():
    """The threshold is that of pp -> p Lambda K+."""
    sth = (MP + ML + MK) ** 2
    f = sp.lambdify(
        (S_, AY_, BY_, NT_),
        readme_delta().subs({STH_: sth, ST_: s_of(E_T)}),
        "numpy",
    )

    def n(E, a, b, nt):
        s = s_of(np.asarray(E, float))
        above = s > sth
        return np.where(above, f(np.where(above, s, 2 * sth), a, b, nt), 0.0)

    return n


def lowfit_results():
    """The fit takes the points of GR's Table 1 below 100 GeV/c, each
    weighted by its error. It leaves out the point at 24.5 GeV/c, as GR do,
    because its Lambda are half of what the other points give (GR_LEFT_OUT).
    The factor n_t is that of the spectrum at E_t, so only the two exponents
    are free. A second fit with a free factor in place of n_t shows what
    this costs in chi^2, and how far its factor lies from the spectrum."""
    F = F_numeric()
    p = page_params()
    nt, et = moments(F, E_T, p)
    xm = et / nt
    KY = E_T * xm / (E_T - MP)
    line = L.line(LOW_LINE) + " " + L.line(LOWFIT_LINE)
    nt_t, xm_t, KY_t = re.search(
        r"The spectrum gives \$n_t\$ = (\d+(?:\.\d+)?), \$\\langle x\\rangle\$ = "
        r"(\d+(?:\.\d+)?) and \$K_\{Y\}\$ = (\d+(?:\.\d+)?)\.",
        line,
    ).groups()
    a_t, b_t = re.search(
        r"\$a_Y\$ = (\d+(?:\.\d+)?) and \$b_Y\$ = (\d+(?:\.\d+)?)", line
    ).groups()
    (nwords,) = re.search(
        r"The fit takes its (\w+) points below", line
    ).groups()
    (chi_t,) = re.search(
        r"The fit has \$\\chi\^2\$ = (\d+(?:\.\d+)?)\.", line
    ).groups()
    at, above = re.search(
        r"The point at (\d+(?:\.\d+)?) GeV/c lies (\d+(?:\.\d+)?) standard",
        line,
    ).groups()
    chi_free, n_free, pct = re.search(
        r"gives \$\\chi\^2\$ = (\d+(?:\.\d+)?)\. But it also gives (\d+(?:\.\d+)?) .* "
        r"(\d+(?:\.\d+)?) % more",
        line,
    ).groups()
    left = re.search(
        r"without the point at (\d+(?:\.\d+)?) GeV/c that GR leave out", line
    ).group(1)
    expr = readme_delta()
    sth = (MP + ML + MK) ** 2
    f = n_tilde_numeric()
    pts = [
        (float(pl), float(v), float(e))
        for pl, v, e in GR_T1
        if float(pl) < E_T and pl != left
    ]
    E_ = np.array([plab_to_E(pl) for pl, _, _ in pts])
    y = np.array([v for _, v, _ in pts])
    err = np.array([e for _, _, e in pts])
    fit = least_squares(
        lambda q: (f(E_, q[0], q[1], nt) - y) / err,
        [3.0, 0.02],
        xtol=1e-14,
        ftol=1e-14,
    )
    free = least_squares(
        lambda q: (f(E_, q[0], q[1], q[2]) - y) / err,
        [3.0, 0.02, 0.1],
        xtol=1e-14,
        ftol=1e-14,
    )
    chi = float((fit.fun**2).sum())
    pull = dict(zip([pl for pl, _, _ in pts], -fit.fun))
    gcm = lambda E: (E + MP) / math.sqrt(s_of(E))
    E_floor = brentq(lambda E: KY * (E - MP) - gcm(E) * ML, MP + 0.01, E_T)
    (floor_t,) = re.search(
        r"takes over below \$E_p\$ = (\d+(?:\.\d+)?) GeV",
        L.line(r"The floor $\gamma_\mathrm{cm}m_\Lambda$ is"),
    ).groups()
    E_th = (sth - 2 * MP * MP) / (2 * MP)
    (pth_t,) = re.search(
        r"at the beam momentum (\d+(?:\.\d+)?) GeV/c",
        line,
    ).groups()
    return [
        Result(
            f"n_t = {nt_t}, <x> = {xm_t}, K_Y = {KY_t} at E_t",
            rounds_to(nt, nt_t) and rounds_to(xm, xm_t) and rounds_to(KY, KY_t),
            f"{nt:.6f}, {xm:.5f}, {KY:.5f}",
        ),
        Result(
            f"a_Y = {a_t}, b_Y = {b_t} (least squares, {nwords} points, GR's "
            f"{left} GeV/c left out)",
            rounds_to(fit.x[0], a_t)
            and rounds_to(fit.x[1], b_t)
            and WORDS[nwords] == len(pts),
            f"{fit.x[0]:.6g}, {fit.x[1]:.6g}",
        ),
        Result(
            f"chi^2 = {chi_t}; the {at} GeV/c point {above} sigma above",
            rounds_to(chi, chi_t) and rounds_to(pull[float(at)], above),
            f"{chi:.3f}, {pull[float(at)]:+.3f}",
        ),
        Result(
            f"a free factor: chi^2 = {chi_free}, {n_free} at E_t, {pct} % more",
            rounds_to(float((free.fun**2).sum()), chi_free)
            and rounds_to(free.x[2], n_free)
            and rounds_to(100 * (free.x[2] / nt - 1), pct),
            f"{float((free.fun**2).sum()):.3f}, {free.x[2]:.4f}",
        ),
        exact(
            "n-tilde_Y(E_t) = n_t: continuous at E_t",
            expr.subs(S_, ST_) - NT_,
        ),
        Result(
            f"the floor gamma_cm m_Lambda takes over below {floor_t} GeV",
            rounds_to(E_floor, floor_t),
            f"{E_floor:.3f} GeV",
        ),
        Result(
            f"the threshold of pp -> p Lambda K+ at {pth_t} GeV/c",
            rounds_to(math.sqrt(E_th**2 - MP * MP), pth_t),
            f"{math.sqrt(E_th**2 - MP * MP):.4f} GeV/c",
        ),
    ]


@derivation("hyp.lowfit")
def check_lowfit():
    """Below E_t, the page's exponents are the least-squares fit of its
    n-tilde_Y to GR's Table 1, pinned to the spectrum at E_t, and its other
    numbers follow."""
    page_et = re.search(
        r"transition energy \$E_t\$ = (\d+(?:\.\d+)?) GeV",
        L.line(r"Above the transition"),
    ).group(1)
    out = [
        Result(
            "E_t = 100 GeV",
            float(page_et) == E_T,
            page_et,
        ),
        in_pdf(
            f"the PDF of GR prints the heading of Table 1 (p. {GR_T1_PAGE})",
            GR_FILE,
            GR_T1_PAGE,
            " ".join(GR_T1_HEAD),
        ),
        read_pdf(
            f"the {len(GR_T1)} rows of Table 1 are those of the PDF",
            GR_FILE,
            GR_T1_PAGE,
            gr_table1,
        ),
        in_pdf(
            f"the PDF of GR: the point at 24.5 GeV/c and the Lambda of the "
            f"Xi decays (p. {GR_TEXT_PAGE})",
            GR_FILE,
            GR_TEXT_PAGE,
            GR_LEFT_OUT,
            GR_XI,
        ),
    ]
    return out + lowfit_results()


# ------------------------------------------------- the proton loss
KAPPA_PIN = r"\sigma_\mathrm{inel}(E_j)\thinspace\kappa_Y(E_j) = "


def kappa_results():
    eq = L.display(KAPPA_PIN)
    rhs = L.sides(eq)[1]
    pre, summand = rhs.split(r"\sum_q\sum_i")
    toks = {r"\Delta": Dl, "c": cc, "E_i": Ei, "E_j": Ej}
    front = L.to_sympy(pre, toks)
    nb, nq = 3, 2
    E0 = sp.Symbol("E_0", positive=True)
    Eg = [E0 * sp.exp(k * Dl) for k in range(nb)]
    nn = sp.symbols("n_0:3", positive=True)
    Kv = [
        [[sp.Symbol(f"K{q}_{i}{j}") for j in range(nb)] for i in range(nb)]
        for q in range(nq)
    ]
    term = lambda q, i, j: L.to_sympy(
        summand.replace(r"K^q_{ij}", "K_{x}"),
        {**toks, "K_{x}": Kv[q][i][j], "E_i": Eg[i], "E_j": Eg[j]},
    )
    sigkap = [
        front * sum(term(q, i, j) for q in range(nq) for i in range(nb))
        for j in range(nb)
    ]
    # The products have E_i Q_q(E_i) = n_H Delta sum_j K n_j (hyp.grid).
    made = sum(
        Dl * Eg[i] * nH * Dl * sum(Kv[q][i][j] * nn[j] for j in range(nb))
        for q in range(nq)
        for i in range(nb)
    )
    lost = sum(Dl * nn[j] * nH * cc * sigkap[j] * Eg[j] for j in range(nb))
    F = F_numeric()
    p = page_params()
    estar_tex = readme_twobody()
    estar = lambda M, m1, m2: estar_tex.subs({M_: M, M1_: m1, M2_: m2})
    f = {k: sp.Rational(v) for k, v in readme_shares().items()}
    kept = sum(
        f[y] * sum(e for k, (n, e) in products(y, estar).items() if k in KEPT)
        for y in f
    )
    line = L.line(r"Above $E_t$, $\kappa_Y$ is about ")
    k_t, a_t, b_t = re.search(
        r"is about (\d+(?:\.\d+)?) times .* This is (\d+(?:\.\d+)?) at 100 GeV and "
        r"(\d+(?:\.\d+)?) at \$10\^6\$ GeV\.",
        line,
    ).groups()
    ka = float(kept) * moments(F, 100.0, p)[1]
    kb = float(kept) * moments(F, 1e6, p)[1]
    return [
        exact(
            "on the grid, the energy of the products = the energy the "
            "protons lose (any K, n_j)",
            sp.expand(made - lost),
        ),
        Result(
            f"kappa_Y = {k_t} x int x F_Y dx: {a_t} at 100 GeV, {b_t} at "
            "10^6 GeV",
            rounds_to(kept, k_t) and rounds_to(ka, a_t) and rounds_to(kb, b_t),
            f"{float(kept):.5f}; {ka:.5f}, {kb:.5f}",
        ),
    ]


@derivation("hyp.kappa")
def check_kappa():
    """The page's sigma kappa_Y makes the protons lose exactly the energy of
    the products of hyp.grid, and its numbers follow from the decays."""
    return kappa_results()


# --------------------------------------------------------- synchrotron
def synchrotron_results():
    c = float(CONST["C_LIGHT"])
    line = L.line(r"their decay lengths $c\tau$ at rest run from")
    lo_t, lo_y, hi_t, hi_y = re.search(
        r"run from (\d+(?:\.\d+)?) cm \((\$[^$]+\$)\) to "
        r"(\d+(?:\.\d+)?) cm \((\$[^$]+\$)\)",
        line,
    ).groups()
    ctau = {k: float(v) * 1e-10 * c for k, v in TAU.items()}
    lo = min(ctau, key=ctau.get)
    hi = max(ctau, key=ctau.get)
    # This synchrotron loss of a particle of mass m is correct for beta -> 1.
    g, B, m, me, sT, cl, tau = sp.symbols(
        "gamma B m m_e sigma_T c tau", positive=True
    )
    P = sp.Rational(4, 3) * sT * cl * g**2 * B**2 / (8 * sp.pi) * (me / m) ** 2
    t_syn = g * m * cl**2 / P
    g_eq = sp.solve(sp.Eq(t_syn, g * tau), g)[0]
    form = 6 * sp.pi * me * cl * (m / me) ** 3 / (sT * tau)
    me_c = float(CONST["MEC2_ERG"]) / c
    val = {}
    for y in ("Sigma+", "Sigma-", "Xi-"):
        ratio = float(MASS[y] / CONST["MASS_E"])
        val[y] = math.sqrt(
            6
            * math.pi
            * me_c
            * ratio**3
            / (float(CONST["SIGMA_T"]) * float(TAU[y]) * 1e-10)
        )
    (g_t,) = re.search(
        r"\$\\gamma \\approx (\d+(?:\.\d+)?) \\times 10\^\{14\}\$",
        L.line(r"a charged hyperon radiates its energy away"),
    ).groups()
    order = sorted(val, key=val.get)
    return [
        exact(
            "gamma^2 = 6 pi m_e c (m/m_e)^3/(sigma_T tau B^2): loss time = "
            "decay time",
            sp.simplify(g_eq**2 * B**2 - form),
        ),
        Result(
            f"c tau from {lo_t} cm ({lo}) to {hi_t} cm ({hi})",
            rounds_to(ctau[lo], lo_t)
            and rounds_to(ctau[hi], hi_t)
            and lo == NAMES[lo_y]
            and hi == NAMES[hi_y],
            ", ".join(f"{k} {v:.3f}" for k, v in ctau.items()),
        ),
        Result(
            f"the lowest gamma B is the Sigma-'s, {g_t} x 10^14 G, then Xi- "
            "and Sigma+",
            order == ["Sigma-", "Xi-", "Sigma+"]
            and rounds_to(val["Sigma-"] / 1e14, g_t),
            ", ".join(f"{k} {v:.3e}" for k, v in val.items()),
        ),
    ]


@derivation("hyp.synchrotron")
def check_synchrotron():
    """The decay lengths and the synchrotron limit of the page's section
    Evolution follow from PDG's mean lives and the synchrotron loss. The
    PDF files of the listings print these mean lives."""
    return [mean_life(y) for y in TAU] + synchrotron_results()


# --------------------------------------------------------- the decays
KEPT_HEAD = r"| Hyperon | Modes | Share of the energy in pions and photons |"
PROD_HEAD = (
    r"| Product | Per $\Lambda + \Sigma^0$ | Energy, in units of the energy of "
    r"the $\Lambda + \Sigma^0$ |"
)
M_, M1_, M2_ = sp.symbols("M m_1 m_2", positive=True)


def readme_twobody():
    tex = L.inline(r"E^\ast = (M^2 + m_1^2 - m_2^2)/(2M)")
    return L.to_sympy(L.sides(tex)[1], {"M": M_, "m_1": M1_, "m_2": M2_})


def modes(y):
    out = []
    for m in pdg_charm.SHORT_LIVED[y]["modes"]:
        fs = list(m["fs"])
        if "e+" in fs and "e-" in fs:
            fs = [q for q in fs if q not in ("e+", "e-")] + ["ee"]
        out.append((sp.Rational(repr(m["br"])), fs))
    total = sum(b for b, _ in out)
    return [(b / total, fs) for b, fs in out]


def products(y, estar):
    out = {}
    M = MASS[y]
    for br, fs in modes(y):
        assert len(fs) == 2, fs
        for a, b in (fs, fs[::-1]):
            ma = MASS.get(a, sp.Integer(0))
            mb = MASS.get(b, sp.Integer(0))
            share = estar(M, ma, mb) / M
            if (
                a in pdg_charm.SHORT_LIVED
                and a != y
                and a in MASS
                and a not in KEPT
            ):
                for k, (nn, ee) in products(a, estar).items():
                    n0, e0 = out.get(k, (0, 0))
                    out[k] = (n0 + br * nn, e0 + br * ee * share)
            else:
                n0, e0 = out.get(a, (0, 0))
                out[a] = (n0 + br, e0 + br * share)
    return out


def estar_function():
    tex = readme_twobody()
    return lambda M, m1, m2: tex.subs({M_: M, M1_: m1, M2_: m2})


def per_lambda_sigma0(shares=None):
    estar = estar_function()
    if shares is None:
        shares = readme_shares()
    total = {}
    for y, f in shares.items():
        f = sp.Rational(f) if isinstance(f, str) else sp.nsimplify(f)
        for k, (n, e) in products(y, estar).items():
            n0, e0 = total.get(k, (0, 0))
            total[k] = (n0 + f * n, e0 + f * e)
    return total


def decay_results():
    estar = estar_function()
    f = {k: sp.Rational(v) for k, v in readme_shares().items()}
    out = []
    kept_rows = L.table(KEPT_HEAD)
    per = {}
    total = {}
    ok_kept, got_kept, ok_modes = True, [], True
    for name, modes_t, kept_t in kept_rows:
        y = NAMES[name]
        d = products(y, estar)
        per[y] = d
        kept = sum(e for k, (n, e) in d.items() if k in KEPT)
        got_kept.append(f"{float(kept):.4f}")
        ok_kept &= rounds_to(kept, kept_t)
        fs = sorted("".join(sorted(m)) for _, m in modes(y))
        page = sorted(
            "".join(sorted(PAGE_PARTICLES[t.strip()] for t in part))
            for part in mode_parts(modes_t)
        )
        ok_modes &= fs == page
        for k, (n, e) in d.items():
            n0, e0 = total.get(k, (0, 0))
            total[k] = (n0 + f[y] * n, e0 + f[y] * e)
    out.append(
        Result(
            "each hyperon's share of the energy in pions and photons",
            ok_kept,
            ", ".join(got_kept),
        )
    )
    out.append(
        Result(
            "the modes column lists PDG's modes of 0.5 % and above",
            ok_modes,
            "",
        )
    )
    prod_rows = L.table(PROD_HEAD)
    ok = True
    for name, n_t, e_t in prod_rows:
        k = NAMES[name]
        n, e = total[k]
        ok &= rounds_to(n, n_t) and rounds_to(e, e_t)
    out.append(
        Result(
            "the products per Lambda + Sigma0 (numbers and energies)",
            ok and {NAMES[r[0]] for r in prod_rows} == set(total),
            ", ".join(
                f"{k} {float(n):.4f}/{float(e):.4f}"
                for k, (n, e) in total.items()
            ),
        )
    )
    line = L.line(r"The energies add up to ")
    all_t, kept_t, diff_t = re.search(
        r"The energies add up to (\d+(?:\.\d+)?), .* The pions and photons carry "
        r"(\d+(?:\.\d+)?) of it\. The decays make (\d+(?:\.\d+)?) more",
        line,
    ).groups()
    energy = sum(e for _, e in total.values())
    kept = sum(e for k, (_, e) in total.items() if k in KEPT)
    diff = total["pi-"][0] - total["pi+"][0]
    out.append(
        Result(
            f"the energies add up to {all_t}, the pions and photons carry "
            f"{kept_t}, {diff_t} more pi- than pi+",
            rounds_to(energy, all_t)
            and rounds_to(sum(f.values()), all_t)
            and rounds_to(kept, kept_t)
            and rounds_to(diff, diff_t),
            f"{float(energy):.5f}, {float(kept):.5f}, {float(diff):.4f}",
        )
    )
    return out


PAGE_PARTICLES = {
    r"\mathrm p": "p",
    r"\mathrm n": "n",
    r"\pi^-": "pi-",
    r"\pi^+": "pi+",
    r"\pi^0": "pi0",
    r"\Lambda": "Lambda",
    r"\gamma": "gamma",
    r"\mathrm e^+\mathrm e^-": "ee",
}


def mode_parts(cell):
    out = []
    for tex in re.findall(r"\$([^$]+)\$", cell):
        parts, rest = [], tex
        while rest:
            for key in sorted(PAGE_PARTICLES, key=len, reverse=True):
                if rest.startswith(key):
                    parts.append(key)
                    rest = rest[len(key) :]
                    break
            else:
                raise ValueError(f"unknown particle in {tex}")
        out.append(parts)
    return out


def twobody_results():
    estar = readme_twobody()
    P, E1, ct, b, g = sp.symbols("P E_1 c_theta beta gamma", real=True)
    e1 = sp.solve(sp.Eq(M2_**2, M_**2 - 2 * M_ * E1 + M1_**2), E1)[0]
    pstar = sp.sqrt(estar**2 - M1_**2)
    mean = sp.integrate(g * (estar + b * pstar * ct) / 2, (ct, -1, 1))
    return [
        exact(
            "E* = (M^2 + m_1^2 - m_2^2)/(2M): four-momentum conservation",
            estar - e1,
        ),
        exact(
            "an isotropic decay gives the mean lab energy gamma E*, the share "
            "E*/M of the parent's gamma M",
            mean / (g * M_) - estar / M_,
        ),
    ]


@derivation("hyp.kept")
def check_kept():
    """The shares of each hyperon's energy in pions and photons follow from
    PDG's modes and two-body kinematics, the Lambda's decays included. The
    PDF files of the listings print the modes of charm/pdg_charm.py."""
    listed = [r for y, file in PDG_FILES.items() for r in listed_modes(y, file)]
    return listed + twobody_results() + decay_results()[:2]


@derivation("hyp.products")
def check_products():
    """The products per Lambda + Sigma0 are those of each hyperon times its
    share, and the page's sums follow."""
    return decay_results()[2:]


# ------------------------------------------------- the grid
GRID_PIN = r"E_iQ_q(E_i) = n_H\Delta\sum_jK^q_{ij}\thinspace E_jN_p(E_j)"
KAON_SOURCE_PIN = r"Q_K(E_K) = c\thinspace n_H\int \frac{dE_p}{E_p}"
SIG, NPF, FY, DQ = (sp.Function(n_) for n_ in ("sigma", "N_p", "F_Y", "D_q"))
Dl, nH, cc = sp.symbols("Delta n_H c", positive=True)
Ei, Ej, El = sp.symbols("E_i E_j E_l", positive=True)


def readme_grid():
    eq = L.display(GRID_PIN)
    q_rhs = L.sides(L.part(eq, r"E_iQ_q(E_i) ="))[1]
    k_rhs = L.sides(L.part(eq, r"K^q_{ij} ="))[1]
    y_rhs = L.sides(L.part(eq, r"Y_{lj} ="))[1]
    pre_q, sum_q = q_rhs.split(r"\sum_j")
    pre_k, sum_k = k_rhs.split(r"\sum_l")
    toks = {"n_H": nH, r"\Delta": Dl, "c": cc, "E_i": Ei, "E_j": Ej, "E_l": El}
    Y = L.to_sympy(y_rhs, toks, {"F_Y": FY})
    K = L.to_sympy(pre_k, toks, {r"\sigma_\mathrm{inel}": SIG}) * L.to_sympy(
        sum_k.replace(r"Y_{lj}", r"Y_{l}"), {**toks, "Y_{l}": Y}, {"D_q": DQ}
    )
    Q = L.to_sympy(pre_q, toks) * L.to_sympy(
        sum_q.replace(r"K^q_{ij}", r"K_{x}"), {**toks, "K_{x}": K}, {"N_p": NPF}
    )
    return sp.expand(Q / Dl**2)


def continuous_integrand():
    eq = L.display(KAON_SOURCE_PIN, file="kaons")
    rhs = L.sides(eq)[1]
    pre, integrand = rhs.split(r"\int \frac{dE_p}{E_p}")
    EK, Ep = sp.symbols("E_K E_p", positive=True)
    xq = sp.Symbol("x_q", positive=True)
    Fq = sp.Function("F_q")
    body = L.to_sympy(
        integrand,
        {"E_K": EK, "E_p": Ep},
        {r"\sigma_{\rm inel}": SIG, "N_p": NPF, "F_K": Fq},
    )
    front = L.to_sympy(pre, {"c": cc, "n_H": nH})
    per_lnEp = EK * front * body
    x = El / Ep
    inner = (1 / xq) * FY(x, Ep) * DQ(xq / x) * x
    return sp.expand(
        per_lnEp.replace(Fq, lambda a1, a2: inner.subs(xq, a1)).subs(
            {EK: Ei, Ep: Ej}
        )
    )


def grid_results():
    page = readme_grid()
    cont = continuous_integrand()
    return [
        exact(
            "the page's summand / Delta^2 = the integrand of the pp source of "
            "the kaon page with the hyperons' products, per unit ln E_p and "
            "ln E_l",
            sp.simplify(page - cont),
        )
    ]


@derivation("hyp.grid")
def check_grid():
    """The page's source of the products is the rectangle rule of the pp
    source (kaon page) in ln E_p and ln E_l. The hyperons' products D_q are
    per unit ln x."""
    return grid_results()
