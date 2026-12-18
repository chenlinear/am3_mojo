"""Derivation checks of the kaon production equations of
tests/literature_checks/kaons/README.md (its sections Production in
photo-hadronic interactions and Production in pp collisions). Sources, from
their arXiv TeX (equation and page numbers of these versions):
  - Hümmer, Rüger, Spanier & Winter (2010), arXiv:1002.1310v3: eqs. 3-8
    (pp. 6-7), 13-16 (p. 11), 27-28 (p. 15), 41-42 (p. 22) and Table 6 (p. 20).
    Their E_p, \\varepsilon, m_p, Gamma^IT, IT and N_p are the page's E_N,
    epsilon, m_p c^2, t_{c,N}^-1 (they set c = 1), channel c and N_N. Their
    lower limits eps_th are the page's 0: their cross sections vanish below.
    Their pion angle is from the nucleon (eq. 14), and the page's theta is from
    the photon:
    cos theta_pi = -cos theta.
  - Koers, Pe'er & Wijers (2006), arXiv:hep-ph/0611219v1: eqs. 16-18 (p. 7),
    Table III (p. 17), and the proton energies of their simulations (abstract:
    1 TeV to 1 PeV), where the factor of pp.fade ends. Their "m c^2" (the
    meson's mass, energies in GeV) is the page's m_K. Their \\log is log10: they
    write \\ln elsewhere, and eq. 17a completes the square of eq. 17b only with
    log10.
  - Kelner, Aharonian & Bugayov (2006), arXiv:astro-ph/0606058v1: the threshold
    factor of F_pi (eqs. 6 and 12), the pp source (eqs. 70-71) and the
    delta-functional approximation (eqs. 75-77, where eq. 76 prints k for
    kappa).
  - Anticic et al. (NA49, 2010), arXiv:1004.1889v1, Table 11. Its points below
    100 GeV are Fesefeldt et al.'s (1979, Nucl. Phys. B 147, 317, Table 1). The
    page's multiplicity fit keeps their K0_S but not their K+-. Fesefeldt et al.
    derived these K+- by taking pp -> K+ K- X equal to pp -> K0 anti-K0 X
    (p. 324). Their paper is a scan without TeX, and the check pp.fit reads
    their words on this step from pp. 323-324 of the PDF. The K+ fit has a
    second term, for the two K+ points at sqrt(s) = 2.9 GeV near threshold
    (kplus_term_results).
Masses are the code's (src/am3_mojo/utils/constants.mojo, which cites PDG 2026
for them). Two numbers come from PDG 2026 listings, which are PDF files
without TeX: the Sigma(1385)+ mass (Sigma(1385) listing, p. 1) and the charge
asymmetry A_L (K0_L listing, p. 34). The checks kp.thresholds and pp.neutral
read these two numbers from the pages of the PDF files.

Kinematics come from Lorentz transformations.

Run from the repository root:
  .venv/bin/python tests/literature_checks/common/run.py kaon_production
"""

import decimal, itertools, math, re
from functools import lru_cache

import mpmath as mp
import numpy as np
import sympy as sp
from scipy.optimize import least_squares

import latex
import mojo_constants
from latex import HUEMMER, KELNER, KOERS, NA49
from production import (
    CODE_MASS,
    H_EPSR,
    H_EQ27,
    H_EQ28,
    H_EQ4,
    H_EQ5,
    H_EQ8,
    H_T6,
    eq27_regimes,
    piece,
    table6,
)
from verify import (
    Entry,
    Result,
    derivation,
    exact,
    exact_fails,
    in_pdf,
    in_source,
    rounds_to,
    worst_of,
)

L = latex.page("kaons")
PAGE = "kaons"
SIGMA_1385_FILE = "PDG-2026_listing_sigma-1385.pdf"
K0L_FILE = "PDG-2026_listing_K-zero-L.pdf"
FESEFELDT_FILE = "fesefeldt1979.pdf"
# The first page of the scan is the first page of the article, p. 317 of the
# journal.
FESEFELDT_FIRST = 317

# common/inventory.py reads the equations of this module from this list.
INVENTORY = [
    Entry(
        "kp.eq4",
        r"\Gamma^{\rm IT}(E_p) = \frac{1}{2}\frac{m_p^2}{E_p^2}",
        "transcribed",
        "Hümmer et al. 2010, eq. 4",
        "TeX " + HUEMMER,
        file=PAGE,
    ),
    Entry(
        "kp.eq27",
        r"f^{\rm IT}(y) = \frac{1}{2y^2}\int_{\epsilon_{\rm th}}^{2y}",
        "transcribed",
        "Hümmer et al. 2010, eqs. 8 and 27",
        "TeX " + HUEMMER,
        file=PAGE,
    ),
    Entry(
        "kp.y",
        r"With $y = E_N \epsilon/(m_p c^2)$",
        "transcribed",
        "Hümmer et al. 2010, eq. 8",
        "TeX " + HUEMMER,
        file=PAGE,
    ),
    Entry(
        "kp.rate",
        r"t_{c,N}^{-1}(E_N) = c\int dy",
        "rearranged",
        "Hümmer et al. 2010, eqs. 3-4 with eq. 27",
        "TeX " + HUEMMER,
        file=PAGE,
    ),
    Entry(
        "kp.grid",
        r"t_{c,N}^{-1}(E_i) \simeq c\thinspace\Delta\sum_j",
        "derived",
        "kp.rate on AM3's logarithmic grids (the rectangle rule in ln eps)",
        file=PAGE,
    ),
    Entry(
        "kp.eq28",
        r"Q_b^{\rm IT} = N_p(E_b/\chi^{\rm IT})",
        "transcribed",
        "Hümmer et al. 2010, eq. 28",
        "TeX " + HUEMMER,
        file=PAGE,
    ),
    Entry(
        "kp.source",
        r"Q_K(E_K) = \sum_c \sum_{N=p,n}",
        "rearranged",
        "Hümmer et al. 2010, eq. 28 (from eqs. 7, 27)",
        "TeX " + HUEMMER,
        file=PAGE,
    ),
    Entry(
        "kp.source_grid",
        r"E_K\thinspace Q_K(E_K) = \sum_{c,N}",
        "derived",
        "kp.source per unit ln E_K",
        file=PAGE,
    ),
    Entry(
        "kp.split",
        r"the upper bin takes $r' = (e^{r\Delta} - 1)/(e^\Delta - 1)$",
        "model",
        "the weights of a source between two grid bins (number_split); what "
        "they and AM3's weight keep: derived",
        file=PAGE,
    ),
    Entry(
        "kp.fc",
        r"f_c(y) = \sigma_c [\min(4y^2, \epsilon_\mathrm{max}^2) - "
        r"\epsilon_\mathrm{min}^2]/(4y^2)",
        "derived",
        "Hümmer et al. 2010, eq. 27 with a constant cross section",
        "TeX " + HUEMMER,
        file=PAGE,
    ),
    Entry(
        "kp.eq16",
        r"\chi(\epsilon_r) = "
        r"\frac{s(\epsilon_r) - m_p^2 + m_\pi^2}{2s(\epsilon_r)}",
        "transcribed",
        "Hümmer et al. 2010, eqs. 16 and 5; the kaon replacements and the "
        "angle of Sec. 3.2",
        "TeX " + HUEMMER,
        file=PAGE,
    ),
    Entry(
        "kp.chi",
        r"\chi = \frac{s - m_Y^2 + m_K^2}{2s}\thinspace "
        r"\big(1 - \beta^\ast \cos\theta\big)",
        "derived",
        "Hümmer et al. 2010, eq. 16 (with eqs. 5, 14-15; masses replaced)",
        "TeX " + HUEMMER,
        file=PAGE,
    ),
    Entry(
        "kp.isotropic",
        r"the isotropic value that Hümmer et al. assume "
        r"($\langle\cos\theta\rangle = 0$)",
        "derived",
        "isotropic emission; chi linear and falling in cos theta (kp.chi); "
        "Hümmer et al. 2010's chi_K+ = 0.35",
        "TeX " + HUEMMER,
        file=PAGE,
    ),
    Entry(
        "kp.steps",
        r"| 0.91–1.05 | 1.31 μb, $\chi = 0.30$ |",
        "model",
        "am3_mojo: the steps of the measured cross sections and angles "
        "(tests/support/measured/ky_angular.py)",
        file=PAGE,
    ),
    Entry(
        "kp.rule4",
        r"fall as power laws fitted to their last GeV of data, "
        r"$\propto E^{-2.7}$ and $E^{-2.9}$",
        "model",
        "am3_mojo: power laws fitted to the last GeV of data "
        "(tests/support/measured/ky_angular.py)",
        file=PAGE,
    ),
    Entry(
        "kp.analogues",
        r"follows $\mathrm K^+\Sigma^0$ with 2.0",
        "model",
        "am3_mojo: ratios of the measured cross sections over the last "
        "0.6 GeV of data (tests/support/measured/ky_angular.py)",
        file=PAGE,
    ),
    Entry(
        "kp.huemmer_kplus",
        r"2.0 μb at 1.0–1.2 GeV and 3.7 μb at "
        r"1.2–1.65 GeV (their eqs. 41–42)",
        "transcribed",
        "Hümmer et al. 2010, eqs. 41-42 (their K+ channel KP)",
        "TeX " + HUEMMER,
        file=PAGE,
    ),
    Entry(
        "kp.table6",
        r"The types' photon ranges and cross sections are those of "
        r"their Table 6",
        "transcribed",
        "Hümmer et al. 2010, Table 6 (M7 up to AM3's top); the low parts' "
        "factors on chi_L: am3_mojo",
        "TeX " + HUEMMER,
        file=PAGE,
    ),
    Entry(
        "kp.mT",
        r"$m_{T,K}/m_{T,\pi} = 1.6$",
        "derived",
        "kinematics: E = m_T cosh y at rapidity y; PDG 2026 masses "
        "(constants.mojo)",
        file=PAGE,
    ),
    Entry(
        "kp.thresholds",
        r"The threshold of $\gamma\mathrm N \to \mathrm K\Lambda\pi$ is "
        r"1.152–1.168 GeV",
        "derived",
        "kinematics: the page's s at the summed masses "
        "(PDG 2026, constants.mojo; the Sigma(1385)+ mass: Sigma(1385) "
        "listing, p. 1)",
        "PDF " + SIGMA_1385_FILE,
        file=PAGE,
    ),
    Entry(
        "kp.mpi_sigma",
        r"The $\mathrm K^+ + \mathrm K^0$ cross section of a row is the "
        r"type's cross section times its",
        "derived",
        "the products of the table's columns",
        file=PAGE,
    ),
    Entry(
        "kp.lead",
        r"leading part takes $h_- = 0.6\thinspace h_+$",
        "model",
        "am3_mojo: antikaons share no quark with the nucleon "
        "(the h_- of the multi-pion table)",
        file=PAGE,
    ),
    Entry(
        "kp.s_tr",
        r"s_{t,r} = 1 - \frac{\sum_{c \in t,\thinspace K}",
        "model",
        "am3_mojo (energy bookkeeping)",
        file=PAGE,
    ),
    Entry(
        "kp.charge",
        r"\kappa^\pm = \kappa \pm \frac{q_{t,r}",
        "model",
        "am3_mojo (charge bookkeeping)",
        file=PAGE,
    ),
    Entry(
        "kp.ky_pion",
        r"= (m_Y^2 + m_\pi^2 - m_{N'}^2)/(2m_Y)",
        "standard",
        "kinematics: the shares of a two-body final state add up to 1, and "
        "a decay at rest isotropic",
        file=PAGE,
    ),
    Entry(
        "kp.chi_m4",
        r"$\chi = (E^\ast - p^\ast_L)/\sqrt{s}$",
        "derived",
        "kinematics: the light-cone share E - p_L of the nucleon's, "
        "boost invariant along the photon",
        file=PAGE,
    ),
    Entry(
        "pp.etrans",
        r"Above the transition energy $E_t$ = 100 GeV, AM³ makes pions",
        "model",
        "AM3 (ProtonProton.cc: E_trans, between the delta approximation and "
        "Kelner et al.'s F_pi); the kaons' E_t",
        file=PAGE,
    ),
    Entry(
        "pp.eq71",
        r"\Phi_\gamma(E_\gamma) = c\thinspace n_H\int_{E_\gamma}^\infty",
        "transcribed",
        "Kelner et al. 2006, eqs. 70-71",
        "TeX " + KELNER,
        file=PAGE,
    ),
    Entry(
        "pp.source",
        r"Q_K(E_K) = c\thinspace n_H\int \frac{dE_p}{E_p}",
        "transcribed",
        "Kelner et al. 2006, eq. 71 with F_K (AM3's pion source): "
        "the collisions counted",
        "TeX " + KELNER,
        file=PAGE,
    ),
    Entry(
        "pp.grid",
        r"E_i\thinspace Q_K(E_i) \simeq c\thinspace n_H\Delta\sum_j",
        "derived",
        "pp.source on AM3's logarithmic grid (the rectangle rule in ln E_p); "
        "kappa_K likewise",
        file=PAGE,
    ),
    Entry(
        "pp.koers_n",
        r"n(\epsilon) = n_0\thinspace \epsilon^{-1}",
        "transcribed",
        "Koers et al. 2006, eqs. 16, 17a-b",
        "TeX " + KOERS,
        file=PAGE,
    ),
    Entry(
        "pp.koers_beta",
        r"\beta = 10^{-(\epsilon/\epsilon_3)^{p_{30}}}",
        "transcribed",
        "Koers et al. 2006, eqs. 17c-e",
        "TeX " + KOERS,
        file=PAGE,
    ),
    Entry(
        "pp.koers_params",
        r"with $\epsilon_3 = 10^{p_2+p_4}$, $\epsilon_5 = 10^{p_2+p_6}$",
        "transcribed",
        "Koers et al. 2006, eqs. 18a-e, the definitions after "
        "eq. 17; Table III",
        "TeX " + KOERS,
        file=PAGE,
    ),
    Entry(
        "pp.neutral",
        r"$= \tfrac12(F_{\mathrm K^0} + F_{\bar{\mathrm K}^0})$",
        "standard",
        "K0 = (KS + KL)/sqrt 2; CP violation: PDG 2026, A_L of the "
        "K0_L listing (p. 34)",
        "PDF " + K0L_FILE,
        file=PAGE,
    ),
    Entry(
        "pp.extension",
        r"F_K(x,E_p) = R(x)\thinspace \hat F_\pi(x,E_p)",
        "model",
        "am3_mojo extension",
        file=PAGE,
    ),
    Entry(
        "pp.scaling",
        r"$\mathrm K^+/\pi^0 = 0.123\text{–}0.126$",
        "derived",
        "Koers et al. 2006, eqs. 16-18 and Table III as the page gives them "
        "(Feynman scaling of the K/pi0 ratio)",
        "TeX " + KOERS,
        file=PAGE,
    ),
    Entry(
        "pp.low_x",
        r"$\to R(10^{-4})$ "
        r"$\rho(\min(xE_p, 10^{-4}E^\ast))/\rho(10^{-4}E^\ast)$",
        "model",
        "am3_mojo extension",
        file=PAGE,
    ),
    Entry(
        "pp.eq75",
        r"\tilde F_\pi = "
        r"\tilde n\thinspace\delta\negthinspace\left(E_\pi - "
        r"\frac{\kappa}{\tilde n}E_{\rm kin}\right)",
        "transcribed",
        "Kelner et al. 2006, eqs. 75-77 (eq. 76 prints k for kappa)",
        "TeX " + KELNER,
        file=PAGE,
    ),
    Entry(
        "pp.gamma_cm",
        r"$\gamma_\mathrm{cm} = \sqrt{(E_p + m_p)/(2m_p)}$ "
        r"$= (E_p + m_p)/\sqrt{s}$",
        "derived",
        "kinematics",
        file=PAGE,
    ),
    Entry(
        "pp.KK",
        r"$K_K = E_t\langle x\rangle/(E_t - m_p)$",
        "derived",
        "the mean fraction of T_p per kaon; Kelner et al. 2006's K_pi = "
        "kappa/n-tilde (eqs. 75-77)",
        file=PAGE,
    ),
    Entry(
        "pp.delta",
        r"\tilde n_K(E_p) = f(s)",
        "model",
        "am3_mojo (fit to NA49's Table 11: pp.fit); the delta approximation "
        "of Kelner et al. 2006, eqs. 75-77",
        "TeX " + KELNER,
        file=PAGE,
    ),
    Entry(
        "pp.split",
        r"$w = (E_K - E_l)/(E_{l+1} - E_l)$",
        "derived",
        "the kaons of a proton bin shared between two grid energies, number "
        "and energy kept",
        file=PAGE,
    ),
    Entry(
        "pp.loss",
        r"$\dot E/E = -n_H c \sigma_\mathrm{inel} \sum_\pi \kappa_\pi$",
        "model",
        "AM3; the kaons' term is the energy of the kaons of pp.source",
        file=PAGE,
    ),
    Entry(
        "pp.fit",
        r"| Kaon | $A$ | $a$ | $b$ | $C$ | $d$ | $\sqrt{s_\mathrm{th}}$ "
        r"[GeV] | Threshold channel |",
        "derived",
        "least squares to Anticic et al. 2010 (NA49), Table 11; "
        "the thresholds: kinematics; the K+- points left out: Fesefeldt et "
        "al. 1979, p. 324",
        "TeX " + NA49 + ", scan " + FESEFELDT_FILE,
        file=PAGE,
    ),
    Entry(
        "pp.fade",
        r"c_K(E_p) = c_t + (1 - "
        r"c_t)\thinspace\frac{\ln(E_p/E_t)}{\ln(E_1/E_t)}",
        "model",
        "am3_mojo: Koers et al.'s spectra joined to the fit (pp.fit) at E_t; "
        "Koers et al. 2006, abstract: their simulations start at 1 TeV",
        "TeX " + KOERS,
        file=PAGE,
    ),
]
# Each pin must be a whole relation, as latex.parts cuts it.
ALSO = {
    "kp.eq27": (r"y = \frac{E_p\thinspace\varepsilon}{m_p}",),
    "kp.rate": (r"f_{c,N}(y) = \frac{1}{2y^2}\int_0^{2y}",),
    "kp.grid": (r"y_{ij} = E_i\epsilon_j/(m_p c^2)",),
    "kp.eq16": (r"s(\epsilon_r) = m_p^2 + 2m_p\epsilon_r",),
    "kp.chi": (r"s = m_N^2 + 2m_N\epsilon_r",),
    "pp.grid": (r"x_{ij} = E_i/E_j",),
    "pp.koers_n": (
        r"n_0 = 1.21\times 10^{\thinspace p_0 + p_1 p_2^2}",
        r"\alpha = \epsilon^{\thinspace p_1(\log\epsilon - 2p_2)}",
    ),
    "pp.koers_beta": (
        r"\gamma_1 = \tanh\negthinspace \big(p_{70}\log(\epsilon/m_K)\big)",
        r"\gamma_2 = \tanh\negthinspace \big(p_{80}\log(E_p/\epsilon)\big)",
    ),
    "pp.extension": (
        r"R(x) = \frac{E^\ast \thinspace n_K(x_s E^\ast;E^\ast)}"
        r"{\hat F_\pi(x_s,E^\ast)}",
        r"x_s = \max(x, 10^{-4})",
    ),
    "pp.eq75": (
        r"q_\pi(E_\pi) = \tilde n\thinspace\frac{c\thinspace n_H}{K_\pi}",
        r"K_\pi = \kappa/\tilde n",
    ),
    "pp.delta": (
        r"f(s) = A\left(1-\frac{s_{\rm th}}{s}\right)^{a}"
        r"\left(\frac{s}{s_{\rm th}}\right)^{b}",
    ),
    "pp.fade": (r"c_t = \frac{f(s_t)}{\langle n_K\rangle_{\rm KPW}(E_t)}",),
    "pp.gamma_cm": (r"s = 2m_p^2 + 2m_pE_p",),
}


def braced(tex):
    """The parsers expect \\mathrm{K}^+, not \\mathrm K^+."""
    return re.sub(r"\\mathrm ([A-Za-z])", r"\\mathrm{\1}", tex)


E, eps, m, c, y, er, eth = sp.symbols(
    "E_N epsilon m_p c y epsilon_r epsilon_th", positive=True
)
EK, chi, M, x = sp.symbols("E_K chi M x", positive=True)
W, mN, mY, mK, Es, ps, u, w = sp.symbols(
    "W m_N m_Y m_K E_star p_star u w", positive=True
)
mu, ct = sp.symbols("mu c_theta", real=True)
n, G, sigma, N = (sp.Function(name) for name in ("n_gamma", "G", "sigma", "N"))
MC2 = m * c**2  # Hümmer's m_p


def rational(e):
    return sp.nsimplify(e, rational=True)


def integrand(expr):
    ints = [a for a in sp.Mul.make_args(expr) if isinstance(a, sp.Integral)]
    assert len(ints) == 1 and len(ints[0].limits) == 1, expr
    return (expr / ints[0]) * ints[0].function, ints[0].limits[0]


# --- Hümmer et al. (2010), TeX source (\drb = Gamma^IT, \dsb = sigma^IT,
#     \dcb = chi^IT). More in common/production.py ---

H_EQ3 = (
    r"\drb (E_p) = \int d \varepsilon \int\limits_{-1}^{+1} "
    r"\frac{d \cos \theta_{p \gamma}}{2} \, (1- \cos \theta_{p \gamma}) "
    r"\, n_\gamma(\varepsilon,\cos \theta_{p \gamma}) \, \dsb(\epsilon_r)"
)
H_EQ7 = (
    r"Q_b(E_b) = \int\limits_{E_b}^{\infty} \frac{dE_p}{E_p} \, N_p(E_p) \, "
    r"\int\limits_{\frac{\epsilon_{\mathrm{th}} m_p}{2 E_p}}^{\infty} "
    r"d\varepsilon \, n_\gamma(\varepsilon) \,  R_b( x,y )"
)
H_EQ14 = (
    r"E_\pi=\gamma_\text{cm} E_\pi^\text{cm} (1+ "
    r"\beta_\pi^\text{cm}\cos{\theta_\pi^\text{cm}}) = E_p \, "
    r"\frac{E_\pi^\text{cm}}{\sqrt{s}}"
    r"(1+\beta_\pi^\text{cm}\cos{\theta_\pi^\text{cm}})"
)
H_BACK = (
    r"Note that backward scattering of the pion means that "
    r"$\cos{\theta_\pi^\text{cm}}=-1$"
)
H_EQ15 = r"E_{\pi}^\text{cm}=\frac{s-m_p^2+m_\pi^2}{2\sqrt{s}}"
H_EQ16 = (
    r"\chi(\epsilon_r)=  \frac{s(\epsilon_r)-m_p^2+m_\pi^2}{2 s(\epsilon_r)} "
    r"(1+\beta_\pi^{\mathrm{cm}} \cos{\theta_\pi})"
)
H_KAON = (
    r"we also use Eq.~(\ref{eqn:1pion}) for the kaon production (with "
    r"the rough estimate $\left<\cos{\theta_\pi}\right> \simeq 0$), "
    r"where the replacements $m_p\rightarrow m_\Lambda$ and "
    r"$m_\pi\rightarrow m_K$ have to be made"
)
H_CHI35 = (
    r"we have $\chi_{K^+} \simeq 0.35$ (computed for "
    r"$\epsilon_r \simeq 1.4 \, \mathrm{GeV} $ at the peak)"
)

# --- the page's quotes of Hümmer et al.: eqs. 4, 8, 27, 28, 16 and 5. The
#     quotes write Hümmer's m_p (a rest energy, c = 1) as m_p c^2 and E_p as
#     E_N. The page's own forms then follow by substitution ---

EQ4_PIN, F27_PIN, EQ28_PIN, EQ16_PIN = (
    r"\Gamma^{\rm IT}(E_p) = ",
    r"f^{\rm IT}(y) = ",
    r"Q_b^{\rm IT} = ",
    r"\chi(\epsilon_r) = ",
)
TOK_PAGE = {
    "E_p": E,
    "m_p": MC2,
    r"\varepsilon": eps,
    r"\epsilon_r": er,
    r"\epsilon_{\rm th}": eth,
    "y": y,
}


def eq4_pieces():
    rhs = L.sides(L.display(EQ4_PIN))[1]
    pre, lo, outer, ilo, ihi, inner = re.fullmatch(
        r"(.+?)\\int_\{(.+?)\}\^\\infty d\\varepsilon\\thinspace "
        r"(.+?)\\int_\{(.+?)\}\^\{(.+?)\} d\\epsilon_r\\thinspace (.+)",
        rhs,
    ).groups()
    tok, fn = TOK_PAGE, {r"\sigma^{\rm IT}": sigma, r"n_\gamma": n}
    return {
        k: L.to_sympy(v, tok, funcs=fn)
        for k, v in zip(
            ("pre", "lo", "outer", "ilo", "ihi", "inner"),
            (pre, lo, outer, ilo, ihi, inner),
        )
    }


def eq27_pieces():
    disp = L.display(F27_PIN)
    y_tex = L.sides(L.part(disp, "y ="))[1]
    pre, lo, hi, body = re.fullmatch(
        r"(.+?)\\int_\{(.+?)\}\^\{(.+?)\} d\\epsilon_r\\thinspace (.+)",
        L.sides(L.part(disp, r"f^{\rm IT}(y) ="))[1],
    ).groups()
    tok, fn = TOK_PAGE, {r"\sigma^{\rm IT}": sigma}
    return {
        k: L.to_sympy(v, tok, funcs=fn)
        for k, v in zip(
            ("y", "pre", "lo", "hi", "body"), (y_tex, pre, lo, hi, body)
        )
    }


def eq27_fG(arg):
    q = eq27_pieces()
    assert q["lo"] == eth and q["body"] == er * sigma(er)
    return (q["pre"] * G(q["hi"])).subs(y, arg)


def eq28_pieces(f):
    rhs = L.sides(L.display(EQ28_PIN))[1]
    head, lo, body = re.fullmatch(
        r"(.+?)\\int_\{(.+?)\}\^\\infty dy\\thinspace (.+)", rhs
    ).groups()
    tok = {"E_b": EK, r"\chi^{\rm IT}": chi, r"M_b^{\rm IT}": M, **TOK_PAGE}
    fn = {"N_p": N, r"n_\gamma": n, r"f^{\rm IT}": f}
    return (
        L.to_sympy(head, tok, funcs=fn),
        L.to_sympy(lo, tok),
        L.to_sympy(body, tok, funcs=fn),
    )


TOK_TEX = {
    r"\epsilon_{\mathrm{th}}": eth,
    "E_b": EK,
    r"\chi^{\mathrm{IT}}": chi,
    r"M_b^{\mathrm{IT}}": M,
    **TOK_PAGE,
}


def tex_pieces(snippet, pattern, funcs):
    found = re.fullmatch(pattern, snippet)
    assert found, snippet
    return [L.to_sympy(g, TOK_TEX, funcs=funcs) for g in found.groups()]


def same(what, page, source):
    assert len(page) == len(source)
    return exact(what, sum((a - b) ** 2 for a, b in zip(page, source)))


@derivation("kp.eq4")
def check_eq4():
    """The page's eq. 4 is Hümmer et al.'s: the factor, the limits and the
    integrands."""
    fn = {r"\dsb": sigma, r"n_\gamma": n}
    tex = tex_pieces(
        H_EQ4.split(" = ")[1],
        r"(.+?) \\int\\limits_\{(.+)\}\^\{\\infty\} d \\varepsilon (.+?) "
        r"\\int\\limits_\{(.+?)\}\^\{(.+?)\} d \\epsilon_r \\, (.+)",
        fn,
    )
    q = eq4_pieces()
    return [
        in_source("eq. 4 as transcribed", HUEMMER, H_EQ4),
        same(
            "the page's eq. 4 = the source's (factor, limits, integrands)",
            [q[k] for k in ("pre", "lo", "outer", "ilo", "ihi", "inner")],
            tex,
        ),
    ]


def eq8_y():
    return L.to_sympy(H_EQ8.split(r"y\equiv ")[1], TOK_TEX)


@derivation("kp.eq27")
def check_eq27():
    """The page's y and f^IT(y) are Hümmer et al.'s eqs. 8 and 27."""
    fn = {r"\sigma^{\mathrm{IT}}": sigma}
    f_tex = H_EQ27.split(r"\equiv ")[1]
    tex = tex_pieces(
        f_tex,
        r"(.+?) \\int\\limits_\{(.+?)\}\^\{(.+?)\} d \\epsilon_r \\, (.+)",
        fn,
    )
    q = eq27_pieces()
    return [
        in_source("eqs. 8 and 27 as transcribed", HUEMMER, H_EQ8, H_EQ27),
        exact("the page's y in E_p = eq. 8's", q["y"] - eq8_y()),
        same(
            "the page's f^IT(y) = eq. 27's (factor, limits, integrand)",
            [q[k] for k in ("pre", "lo", "hi", "body")],
            tex,
        ),
    ]


@derivation("kp.y")
def check_y():
    """The page's own y = E_N eps/(m_p c^2) is Hümmer et al.'s eq. 8, with
    m_p c^2 for their m_p."""
    return [
        in_source("eq. 8 as transcribed", HUEMMER, H_EQ8),
        exact("the page's y = eq. 8's", readme_y() - eq8_y()),
    ]


@derivation("kp.eq28")
def check_eq28():
    """The page's eq. 28 is Hümmer et al.'s: the factor, the lower limit and
    the integrand."""
    f = sp.Function("f_IT")
    fn = {"N_p": N, r"n_\gamma": n, r"f^{\mathrm{IT}}": f}
    tex = tex_pieces(
        H_EQ28.split(" = ")[1],
        r"(.+?) \\int\\limits_\{(.+?)\}\^\\infty dy \\, (.+)",
        fn,
    )
    return [
        in_source("eq. 28 as transcribed", HUEMMER, H_EQ28),
        same(
            "the page's eq. 28 = the source's (factor, limit, integrand)",
            eq28_pieces(f),
            tex,
        ),
    ]


def RATE():
    return L.display(r"t_{c,N}^{-1}(E_N) = c\int dy")


def readme_y():
    return L.to_sympy(
        L.sides(L.inline(r"y = E_N \epsilon/(m_p c^2)"))[1],
        {"E_N": E, r"\epsilon": eps, "m_p": m, "c": c},
    )


def readme_f_parts():
    lhs, rhs = L.sides(L.part(RATE(), "f_{c,N}(y)"))
    pre, integral = rhs.split(r"\int", 1)
    lo, up, body = re.fullmatch(
        r"_(\w+)\^\{(.+?)\} (.+)\\thinspace d\\epsilon_r", integral
    ).groups()
    assert (
        lhs == "f_{c,N}(y)"
        and body == r"\epsilon_r\thinspace \sigma_{c,N}(\epsilon_r)"
    ), rhs
    return (
        L.to_sympy(pre, {"y": y}),
        L.to_sympy(lo, {}),
        L.to_sympy(up, {"y": y}),
        L.to_sympy(body, {r"\epsilon_r": er}, funcs={r"\sigma_{c,N}": sigma}),
    )


def readme_rate(EN=E):
    lhs, rhs = L.sides(L.part(RATE(), r"t_{c,N}^{-1}(E_N)"))
    head, body = rhs.split(r"\int dy\thinspace ")
    pre, lo, up, _ = readme_f_parts()
    assert lhs == r"t_{c,N}^{-1}(E_N)" and lo == 0
    fG = lambda a: (pre * G(up)).subs(y, a)
    return (
        L.to_sympy(head, {"c": c}),
        L.to_sympy(
            body,
            {"m_p": m, "c": c, "E_N": EN, "y": y},
            funcs={r"n_\gamma": n, "f_{c,N}": fG},
        ),
    )


def lab_share(Estar, pLstar):
    EN_, PN_ = mN * (u + 1 / u) / 2, mN * (u - 1 / u) / 2
    k = (W**2 - mN**2) / (2 * mN) / u
    assert sp.simplify((EN_ + k) ** 2 - (PN_ - k) ** 2 - W**2) == 0
    e_eta = (EN_ + PN_ + k - k) / W
    # pLstar is along the photon, which moves along -z, so p*_z = -pLstar.
    EK_ = (e_eta * (Estar - pLstar) + (Estar + pLstar) / e_eta) / 2
    return EK_ / EN_


@derivation("kp.rate")
def check_rate():
    """The README's t_{c,N}^-1 is Hümmer et al.'s eq. 4 (eq. 3 for isotropic
    photons) with f of eq. 27."""
    y_of_eps = readme_y()
    pre, lo, up, body = readme_f_parts()
    epsr = L.to_sympy(
        H_EPSR.strip("$").split("=")[1],
        {"E_p": E, r"\varepsilon": eps, "m_p": MC2, r"\cos_{p \gamma}": mu},
    )
    avg = sp.Integral((1 - mu) / 2 * sigma(epsr), (mu, -1, 1)).transform(
        mu, (sp.solve(epsr - er, mu)[0], er)
    )
    ours = (pre * sp.Integral(body, (er, lo, up))).subs(y, y_of_eps)
    (a, la), (b, lb) = integrand(avg), integrand(ours)
    out = [
        in_source("eq. 3 and eps_r as transcribed", HUEMMER, H_EQ3, H_EPSR),
        Result(
            "eq. 3, isotropic photons: (1/2) int dcos (1 - cos) sigma = "
            "README f_{c,N}(y), y = E_N eps/(m_p c^2) (limits)",
            la == lb,
            f"{la} and {lb}",
        ),
        exact(
            "eq. 3, isotropic photons: the angle average = README f_{c,N} "
            "(integrands)",
            a - b,
        ),
    ]
    # G(u) = int_eps_th^u eps_r sigma = int_0^u, because sigma = 0 below eps_th.
    q = eq4_pieces()
    out.append(
        Result(
            "the inner integral of the page's eq. 4 is eq. 27's G: "
            "from eps_th, of eps_r sigma(eps_r)",
            q["ilo"] == eth and q["inner"] == er * sigma(er),
            f"{q['ilo']}, {q['inner']}",
        )
    )
    e4 = (
        c
        * q["pre"]
        * sp.Integral(q["outer"] * G(q["ihi"]), (eps, q["lo"], sp.oo))
    )
    in_y = e4.replace(
        lambda a: isinstance(a, sp.Integral),
        lambda a: a.transform(eps, (sp.solve(y_of_eps - y, eps)[0], y)),
    )
    (h, lim), (head, body_y) = integrand(in_y), readme_rate()
    out += [
        exact(
            "eq. 4 at eps = m_p c^2 y/E_N (times c) = README t^-1 integrand",
            h - head * body_y,
        ),
        Result(
            "eq. 4's lower limit eps_th m_p/(2E_p) is y = eps_th/2, "
            "below which f = 0 (README: all y)",
            lim[1] == eth / 2,
            f"y from {lim[1]}",
        ),
    ]
    out.append(
        exact(
            "README f_{c,N}(y) = eq. 27's f^IT(y) "
            "(lower limit 0 for eps_th: sigma = 0 below it)",
            pre * G(up) - eq27_fG(y),
        )
    )
    return out


GRID_PIN = r"t_{c,N}^{-1}(E_i) \simeq c\thinspace\Delta\sum_j"
E0, e0, Dl = sp.symbols("E_0 epsilon_0 Delta", positive=True)
ii, jj = sp.symbols("i j", integer=True)


def readme_grid():
    disp = L.display(GRID_PIN)
    lhs, rhs = (
        s_.strip() for s_ in L.part(disp, r"t_{c,N}^{-1}(E_i)").split(r"\simeq")
    )
    factor, summand = rhs.split(r"\sum_j ")
    Ei, Y = sp.symbols("E_i Y", positive=True)
    y_ij = L.to_sympy(
        L.sides(L.part(disp, "y_{ij} ="))[1],
        {"E_i": Ei, r"\epsilon_j": eps, "m_p": m, "c": c},
    )
    pre = L.to_sympy(factor, {"c": c, r"\Delta": Dl})
    body = L.to_sympy(
        summand,
        {"y_{ij}": Y, r"\epsilon_j": eps},
        funcs={"f_{c,N}": sp.Function("F"), r"n_\gamma": n},
    )
    assert lhs == r"t_{c,N}^{-1}(E_i)", lhs
    return (pre / Dl * body).subs(Y, y_ij).subs(Ei, E), y_ij.subs(Ei, E)


@derivation("kp.grid")
def check_grid():
    """On AM3's logarithmic grids the rate is the rectangle rule of its integral
    in ln eps.
    y_ij depends on i + j only, so the code keeps one vector per channel."""
    Fc = sp.Function("F")
    head, _ = readme_rate()
    _, rhs = L.sides(L.part(RATE(), r"t_{c,N}^{-1}(E_N)"))
    _, integrand_tex = rhs.split(r"\int dy\thinspace ")
    rate_y = L.to_sympy(
        integrand_tex,
        {"m_p": m, "c": c, "E_N": E, "y": y},
        funcs={r"n_\gamma": n, "f_{c,N}": Fc},
    )
    sub = L.to_sympy(
        L.sides(L.inline(r"\epsilon = m_p c^2 y/E_N"))[1],
        {"m_p": m, "c": c, "y": y, "E_N": E},
    )
    yv = sp.solve(sub - eps, y)[0]
    per_ln_eps = head * (rate_y * sp.diff(yv, eps)).subs(y, yv) * eps

    grid, y_ij = readme_grid()
    grid = grid.replace(sp.Function("F"), Fc)
    Ei = E0 * sp.exp(ii * Dl)
    ej = e0 * sp.exp(jj * Dl)
    y_at = y_ij.subs({E: Ei, eps: ej})
    return [
        exact(
            "summand/Delta = the integrand in ln eps at eps_j "
            "(eps = m_p c^2 y/E_N, dy m_p c^2/E_N = eps dln eps)",
            grid - per_ln_eps,
        ),
        exact(
            "y_ij at (i + 1, j - 1) = y_ij: it depends on i + j only",
            sp.expand(y_at.subs({ii: ii + 1, jj: jj - 1}) - y_at),
        ),
        exact(
            "E_i eps_j grows by e^Delta with each step of i + j",
            sp.simplify(y_at.subs(ii, ii + 1) / y_at)
            - sp.exp(
                L.to_sympy(L.inline(r"e^\Delta").split("^")[1], {r"\Delta": Dl})
            ),
        ),
    ]


@derivation("kp.source")
def check_source():
    """Q_K is Hümmer et al.'s eq. 28 (from their eqs. 7 and 27), summed over
    channels and nucleons."""
    pin = r"Q_K(E_K) = \sum_c \sum_{N=p,n}"
    lhs, rhs = L.sides(L.parts(L.display(pin))[0])
    assert lhs == "Q_K(E_K)" and rhs == (
        r"\sum_c \sum_{N=p,n} \frac{M_{c,N}^K}{\chi_{c,N}^K}\thinspace "
        r"\Big[N_N\thinspace t_{c,N}^{-1}\Big]_ {E_N = E_K/\chi_{c,N}^K}"
    ), rhs
    tok = {"M_{c,N}^K": M, r"\chi_{c,N}^K": chi, "E_K": EK}
    factor = L.to_sympy(
        L.between(rhs, r"\sum_{N=p,n} ", r"\thinspace \Big["), tok
    )
    nn, tt = sp.symbols("N_N t_inv")
    bracket = L.to_sympy(
        L.between(rhs, r"\Big[", r"\Big]"), {"N_N": nn, "t_{c,N}^{-1}": tt}
    )

    at = L.sides(rhs.split(r"\Big]_ {")[1][:-1])
    assert at[0] == "E_N"
    EN_at = L.to_sympy(at[1], tok)
    head, body = readme_rate(EN_at)
    ours = sp.expand(factor * bracket.subs({nn: N(EN_at), tt: head}) * body)
    # The page's eq. 28 is the TeX's eq. 28 times c, because c = 1 there.
    head28, _, body28 = eq28_pieces(eq27_fG)
    # In eqs. 7 and 27, E_p and eps can start from 0: the delta puts
    # E_p = E_b/chi > E_b, and f = 0 below eps_th.
    Ep = sp.Symbol("E_p", positive=True)
    xv = L.to_sympy(piece(H_EQ8, r"\frac{E_b}{E_p}"), {"E_b": EK, "E_p": Ep})
    yv = L.to_sympy(
        piece(H_EQ8, r"\frac{E_p \, \varepsilon}{m_p}"),
        {"E_p": Ep, r"\varepsilon": eps, "m_p": MC2},
    )
    over_Ep = sp.Integral(
        N(Ep) / Ep * sp.DiracDelta(xv - chi) * M * eq27_fG(yv), (Ep, 0, sp.oo)
    )
    done = over_Ep.transform(Ep, (EK / x, x)).doit()
    q7 = sp.Integral(n(eps) * done, (eps, 0, sp.oo)).transform(
        eps, (sp.solve(yv.subs(Ep, EK / chi) - y, eps)[0], y)
    )
    from7, _ = integrand(q7)
    return [
        in_source(
            "eqs. 7, 8, 27 and 28 as transcribed",
            HUEMMER,
            H_EQ7,
            H_EQ8,
            H_EQ27,
            H_EQ28,
        ),
        exact(
            "eqs. 7 and 27 (the delta integrated over E_p, eps -> y) "
            "give eq. 28 (integrands)",
            from7 - head28 * body28,
        ),
        exact(
            "README (M/chi) [N_N t^-1] at E_N = E_K/chi = c x eq. 28 "
            "(N_p -> N_N, IT -> channel c)",
            ours - c * head28 * body28,
        ),
    ]


SOURCE_GRID_PIN = r"E_K\thinspace Q_K(E_K) = \sum_{c,N}"


def readme_source_grid():
    lhs, rhs = L.sides(L.parts(L.display(SOURCE_GRID_PIN))[0])
    assert lhs == r"E_K\thinspace Q_K(E_K)", lhs
    tok = {"M_{c,N}^K": M, r"\chi_{c,N}^K": chi, "E_K": EK}
    factor = L.to_sympy(
        L.between(rhs, r"\sum_{c,N} ", r"\thinspace \Big["), tok
    )
    EN_at = L.to_sympy(L.sides(rhs.split(r"\Big]_ {")[1][:-1])[1], tok)
    nn, tt = sp.symbols("N_N t_inv")
    bracket = L.to_sympy(
        L.between(rhs, r"\Big[", r"\Big]"),
        {"E_N": E, "N_N": nn, "t_{c,N}^{-1}": tt},
    )
    return factor * bracket.subs(
        {E: EN_at, nn: N(EN_at), tt: sp.Function("t")(EN_at)}
    )


@derivation("kp.source_grid")
def check_source_grid():
    """E_K Q_K, the source per unit ln E_K, is M [E_N N_N t^-1] at
    E_N = E_K/chi: Q_K times E_K = chi E_N."""
    pin = r"Q_K(E_K) = \sum_c \sum_{N=p,n}"
    rhs = L.sides(L.parts(L.display(pin))[0])[1]
    tok = {"M_{c,N}^K": M, r"\chi_{c,N}^K": chi, "E_K": EK}
    factor = L.to_sympy(
        L.between(rhs, r"\sum_{N=p,n} ", r"\thinspace \Big["), tok
    )
    EN_at = L.to_sympy(L.sides(rhs.split(r"\Big]_ {")[1][:-1])[1], tok)
    term = factor * N(EN_at) * sp.Function("t")(EN_at)
    EK_of = L.to_sympy(
        L.sides(L.inline(r"E_K = \chi_{c,N}^K E_N"))[1],
        {r"\chi_{c,N}^K": chi, "E_N": E},
    )

    return [
        exact(
            "E_K times the page's Q_K term = the grid form's term "
            "(any N_N, t^-1)",
            EK * term - readme_source_grid(),
        ),
        exact(
            "E_K = chi E_N is the E_N of the bracket, E_K/chi",
            EK_of.subs(E, EN_at) - EK,
        ),
    ]


E1, E2, SC = sp.symbols("epsilon_min epsilon_max sigma_c", positive=True)


def readme_fc(branch_min):
    lhs, rhs = L.sides(L.display(r"f_c(y) = \sigma_c [\min(4y^2"))
    assert lhs == "f_c(y)"
    args_tex = L.between(rhs, r"\min(", ")")
    tok = {
        "y": y,
        r"\epsilon_\mathrm{max}": E2,
        r"\epsilon_\mathrm{min}": E1,
        r"\sigma_c": SC,
    }
    args = [L.to_sympy(a, tok) for a in args_tex.split(", ")]
    return L.to_sympy(
        rhs, {**tok, r"\min(" + args_tex + ")": branch_min(*args)}
    )


@derivation("kp.fc")
def check_fc():
    """f_c = sigma_c [min(4y^2, eps_max^2) - eps_min^2]/(4y^2) is eq. 27 for a
    constant cross section, 2y >= eps_min."""
    L.inline(r"2y \ge \epsilon_\mathrm{min}")
    pre, lo, up, body = readme_f_parts()
    Y = sp.Symbol("Y", positive=True)
    sig = SC * (sp.Heaviside(er - E1) - sp.Heaviside(er - E2))
    integral = pre * sp.integrate(body.subs(sigma(er), sig), (er, lo, Y)).subs(
        Y, up
    )
    return eq27_regimes(integral, readme_fc, y, E1, E2)


CHI_PIN = r"\chi = \frac{s - m_Y^2 + m_K^2}{2s}"


def eq16_parts(tokens=None):
    tok = tokens or {
        r"s(\epsilon_r)": sp.Symbol("s"),
        "m_p": sp.Symbol("m_p"),
        r"m_\pi": sp.Symbol("m_pi"),
        "beta": sp.Symbol("beta"),
        "theta": sp.Symbol("theta_pi"),
    }
    disp = L.display(EQ16_PIN)
    chi_tex = L.sides(L.part(disp, r"\chi(\epsilon_r) ="))[1]
    s_tex = L.sides(L.part(disp, r"s(\epsilon_r) ="))[1]
    names = {"beta": r"\beta_\pi^{\rm cm}", "theta": r"\theta_\pi"}
    t16 = {names.get(k, k): v for k, v in tok.items() if k != r"\epsilon_r"}
    chi_ = L.to_sympy(chi_tex, t16)
    s_ = L.to_sympy(s_tex, {"m_p": tok["m_p"], r"\epsilon_r": er})
    return chi_, s_


@derivation("kp.eq16")
def check_eq16():
    """The page's eq. 16 and its s are Hümmer et al.'s eqs. 16 and 5. The check
    also finds their replacements for kaons and their mean angle."""
    chi_, s_ = eq16_parts()
    m_, mpi_, s_sym, beta, th = sp.symbols("m_p m_pi s beta theta_pi")
    chi_tex = L.to_sympy(
        H_EQ16.split("=  ")[1],
        {
            r"s(\epsilon_r)": s_sym,
            "m_p": m_,
            r"m_\pi": mpi_,
            r"\beta_\pi^{\mathrm{cm}}": beta,
            r"\theta_\pi": th,
        },
    )
    s_tex = L.to_sympy(H_EQ5.split(" = ")[1], {"m_p": m_, r"\epsilon_r": er})
    return [
        in_source(
            "eqs. 5 and 16, the replacements and <cos theta_pi> = 0 for kaons",
            HUEMMER,
            H_EQ5,
            H_EQ16,
            H_KAON,
        ),
        exact("the page's eq. 16 = the source's", chi_ - chi_tex),
        exact("the page's s = eq. 5", s_ - s_tex),
    ]


# Eqs. 41-42, the K+ channel KP: the rows of sigma^KP up to the factor 2.7.
H_EQ41 = [
    r"0 & \epsilon_r < 1.0 \, \mathrm{GeV} \\",
    r"2.0 \, \mu \mathrm{barn}  & 1.0 \, \mathrm{GeV}\le \epsilon_r < 1.2 "
    r"\, \mathrm{GeV}\\",
    r"3.7 \, \mu \mathrm{barn}   & 1.2 \, \mathrm{GeV}\le  \epsilon_r < "
    r"1.65 \, \mathrm{GeV}\\",
    r"2.7 \, \mu \mathrm{barn}    & \epsilon_r \ge 1.65 \, \mathrm{GeV} \\",
]


@derivation("kp.huemmer_kplus")
def check_huemmer_kplus():
    """The page's numbers of Hümmer et al.'s K+ channel are the steps of their
    eq. 41."""
    line = L.line("The code takes two-body production near threshold")
    number_ = r"(\d+\.\d+)"
    steps = re.findall(number_ + r" μb at " + number_ + "–" + number_, line)
    last = re.search(
        r"Above ([\d.]+) GeV, the measured fall-off replaces their constant "
        r"([\d.]+) μb",
        line,
    ).groups()
    tex = [re.findall(number_, row) for row in H_EQ41]
    return [
        in_source("eq. 41 as transcribed", HUEMMER, "".join(H_EQ41)),
        Result(
            "the page's two steps of sigma are those of eq. 41",
            [list(v) for v in steps] == tex[1:3],
            str(steps),
        ),
        Result(
            "the page's constant above the steps is that of eq. 41",
            list(last)[::-1] == tex[3] and tex[2][2] == last[0],
            str(last),
        ),
    ]


def eq5():
    return eq16_parts(
        tokens={
            r"s(\epsilon_r)": W**2,
            "m_p": mN,
            r"m_\pi": mK,
            "beta": ps / Es,
            "theta": ct,
        }
    )[1]


def readme_s():
    return L.to_sympy(
        L.sides(L.part(L.display(CHI_PIN), "s ="))[1],
        {"m_N": mN, r"\epsilon_r": er},
    )


@lru_cache(None)
def numeric_s():
    return sp.lambdify((mN, er), readme_s(), "numpy")


def readme_chi(s_, beta, angle):
    return L.to_sympy(
        L.sides(L.part(L.display(CHI_PIN), r"\chi ="))[1],
        {"s": s_, "m_Y": mY, "m_K": mK, r"\beta^\ast": beta, r"\theta": angle},
    )


def two_body_Estar():
    EKs, EYs = sp.symbols("E_K_star E_Y_star")
    return sp.solve(
        [EKs + EYs - W, EKs**2 - mK**2 - (EYs**2 - mY**2)],
        [EKs, EYs],
        dict=True,
    )[0][EKs]


@lru_cache(None)
def numeric_chi():
    """By kp.chi, the README's chi is linear in cos theta. The code's chi in
    tests/support/measured/ky_angular.py uses this function."""
    Estar_ = two_body_Estar()
    chi = readme_chi(
        readme_s(), sp.sqrt(Estar_**2 - mK**2) / Estar_, sp.acos(ct)
    ).subs(W, sp.sqrt(readme_s()))
    return sp.lambdify((mN, mY, mK, er, ct), chi, "numpy")


@derivation("kp.chi")
def check_chi():
    """chi = (s - m_Y^2 + m_K^2)/(2s) (1 - beta* cos theta) is two-body
    kinematics and Hümmer et al.'s eq. 16."""
    s_ours, ours = readme_s(), readme_chi
    th = sp.Symbol("theta", positive=True)
    # The page's angle is from the photon, so the page's eq. 16 takes
    # theta = pi - theta_pi.
    eq16 = lambda angle: eq16_parts(
        tokens={
            r"s(\epsilon_r)": W**2,
            "m_p": mY,
            r"m_\pi": mK,
            "beta": ps / Es,
            "theta": angle,
        }
    )[0]
    thp = sp.Symbol("theta_pi", positive=True)
    rel = L.sides(L.inline(r"\theta = \pi - \theta_\pi"))
    theta_pi = sp.solve(
        L.to_sympy(rel[0], {r"\theta": th})
        - L.to_sympy(rel[1], {r"\theta_\pi": thp}),
        thp,
    )[0]
    s5 = eq5()
    E15 = L.to_sympy(H_EQ15.split("=")[1], {"s": W**2, "m_p": mY, r"m_\pi": mK})
    E14 = L.to_sympy(
        H_EQ14.split("=")[2],
        {
            "E_p": E,
            r"E_\pi^\text{cm}": E15,
            "s": W**2,
            r"\beta_\pi^\text{cm}": ps / Es,
            r"\theta_\pi^\text{cm}": sp.pi - th,
        },
    )
    Estar = two_body_Estar()
    lab = sp.limit(lab_share(Estar, ps * ct), u, sp.oo)
    k_ = er / u  # because eps_r = p_N.k/m_N = k u
    s_kin = (mN * (u + 1 / u) / 2 + k_) ** 2 - (mN * (u - 1 / u) / 2 - k_) ** 2
    chi_kin = ours(W**2, ps / Estar, sp.acos(ct))
    d2 = sp.diff(ours(W**2, ps / Es, sp.acos(ct)), ct, 2)
    return [
        in_source(
            "eqs. 5, 14-16, the angle of eq. 14 and the replacements for "
            "kaons as transcribed",
            HUEMMER,
            H_EQ5,
            H_EQ14,
            H_BACK,
            H_EQ15,
            H_EQ16,
            H_KAON,
        ),
        exact("README s = eq. 5 (m_p -> m_N)", s_ours - s5),
        exact("README s = (p_N + k)^2, eps_r = p_N.k/m_N", s_ours - s_kin),
        exact(
            "README chi = eq. 16 (m_p -> m_Y, m_pi -> m_K, the page's "
            "theta_pi = pi - theta)",
            ours(W**2, ps / Es, th) - eq16(theta_pi),
        ),
        exact_fails(
            "eq. 16 with theta_pi = theta differs "
            "(Hümmer's angle is from the nucleon)",
            ours(W**2, ps / Es, th) - eq16(th),
        ),
        exact(
            "eq. 16 = eq. 14 / E_p with E*_pi of eq. 15 (Hümmer's step)",
            eq16(sp.pi - th) - E14 / E,
        ),
        exact(
            "two-body kinematics: lim E_K/E_N (E_N -> oo, s fixed) = README "
            "chi, beta* = p*/E*",
            lab - chi_kin,
        ),
        exact("chi is linear in cos theta (its mean is chi(<cos theta>))", d2),
    ]


def readme_isotropic():
    lhs, rhs = L.sides(
        L.after(r"the isotropic value that Hümmer et al. assume ($")
    )
    assert lhs == r"\langle\cos\theta\rangle", lhs
    return L.to_sympy(rhs, {})


@derivation("kp.isotropic")
def check_isotropic():
    """Isotropic emission has <cos theta> = 0, and chi falls with cos theta, so
    forward peaking lowers chi below its isotropic value. Hümmer et al.'s
    chi_K+ = 0.35 is the README's chi at the isotropic <cos theta>."""
    c_ = sp.Symbol("c", real=True)
    slope = sp.diff(readme_chi(W**2, ps / Es, sp.acos(ct)), ct)
    # Hümmer's chi_K+ is for gamma p -> K+ Lambda.
    k_lambda = {mY: MASS["Lambda"], mK: MASS["K+"]}
    s35 = eq5().subs({mN: MASS["p"], er: sp.Rational(14, 10)})
    beta35 = (sp.sqrt(two_body_Estar() ** 2 - mK**2) / two_body_Estar()).subs(
        {W: sp.sqrt(s35), **k_lambda}
    )

    iso = readme_isotropic()
    chi35 = readme_chi(s35, beta35, sp.acos(iso)).subs(k_lambda)
    return [
        in_source("Hümmer et al.'s chi_K+ = 0.35", HUEMMER, H_CHI35),
        exact(
            "d chi/d cos theta = -beta* (s - m_Y^2 + m_K^2)/(2s)",
            slope + ps / Es * (W**2 - mY**2 + mK**2) / (2 * W**2),
        ),
        Result(
            "s - m_Y^2 + m_K^2 > 0 (W > m_Y): chi falls with cos theta, "
            "so forward peaking lowers it",
            sp.expand((W**2 - mY**2 + mK**2).subs(W, mY + w)).is_positive,
            "for every W = m_Y + w, w > 0",
        ),
        exact(
            "isotropic: <cos theta> = (1/2) int_-1^1 c dc = the README's value",
            sp.integrate(c_ / 2, (c_, -1, 1)) - iso,
        ),
        Result(
            "Hümmer's chi_K+ = 0.35 at eps_r = 1.4 GeV = the "
            "README's chi at that <cos theta> (two-body beta*)",
            abs(chi35 - 0.35) < 0.01,
            f"{float(chi35):.4f}",
        ),
    ]


def readme_steps():
    rows = []
    for cells in L.table(r"| $\epsilon_r$ [GeV] | $\mathrm p \to \mathrm K^+$"):
        lo, hi = re.fullmatch(r"([\d.]+)–([\d.]+)", cells[0]).groups()
        cols = [
            None
            if cl == "—"
            else re.fullmatch(
                r"([\d.]+) μb, (?:\$\\chi = )?([\d.]+)\$?", cl
            ).groups()
            for cl in cells[1:]
        ]
        rows.append((lo, hi, cols))
    return rows


@derivation("kp.steps")
def check_steps():
    """The two-body steps of the page (sigma and chi of every channel column)
    are means of the measured data.
    The data are the cross sections and angles of
    tests/support/measured/ky_angular.py. No test compares the code's table
    with the page's."""
    ky = L.measured("ky_angular")
    table = ky.steps_table()

    rows = readme_steps()
    finest = max(
        len(cell[0].split(".")[1])
        for _, _, cols in rows
        for cell in cols
        if cell
    )
    bad = []
    for i, (lo, hi, cols) in enumerate(rows):
        for col, cell in zip(ky.COLUMNS, cols):
            s_, x_ = table[col][i]
            ok = (
                round(s_, finest) == 0
                if cell is None
                else (rounds_to(s_, cell[0]) and rounds_to(x_, cell[1]))
            )
            if not ok:
                bad.append(
                    f"{lo}-{hi} {col}: README {cell}, data {s_:.4f} "
                    f"mubarn, {x_:.4f}"
                )
    return [
        Result(
            "the README's steps of eps_r = ky_angular's STEPS",
            [(float(lo), float(hi)) for lo, hi, _ in rows] == ky.STEPS,
            f"{len(rows)} steps",
        ),
        Result(
            "every cell: sigma and chi rounded as printed; a dash "
            "where sigma rounds to 0 at the table's finest decimal "
            f"({10**-finest:g} mubarn)",
            not bad,
            "; ".join(bad) or f"{4 * len(rows)} cells",
        ),
    ]


@derivation("kp.rule4")
def check_rule4():
    """Above all data (3.8 GeV), K+ Lambda and K+ Sigma0 fall as the page's
    power laws.
    The laws are fits to their last GeV of data
    (tests/support/measured/ky_angular.py)."""
    ky = L.measured("ky_angular")
    fit = {r: ky.power_law(r)[0] for r in ("K+L", "K+S0")}
    last = max(
        max(pt[0] for pt in points)
        for sets in ky.DATA.values()
        for _, points in sets
    )

    line = L.line(r"fall as power laws fitted to their last GeV of data, $")
    top = re.search(r"\*Above ([\d.]+) GeV\*, where all data end", line).group(
        1
    )
    n1, n2 = re.search(
        r"\$\\propto E\^\{(-[\d.]+)\}\$ and "
        r"\$E\^\{(-[\d.]+)\}\$",
        line,
    ).groups()
    return [
        Result(
            f"all data end at {top} GeV",
            rounds_to(last, top),
            f"the last point at {last:.4f} GeV",
        ),
        Result(
            f"K+ Lambda: E^{n1}, the fit to its last GeV of data",
            rounds_to(fit["K+L"], n1),
            f"exponent {fit['K+L']:.3f}",
        ),
        Result(
            f"K+ Sigma0: E^{n2}",
            rounds_to(fit["K+S0"], n2),
            f"exponent {fit['K+S0']:.3f}",
        ),
    ]


KY_NAMES = {
    r"\mathrm{K}^+\Lambda": "K+L",
    r"\mathrm{K}^+\Sigma^0": "K+S0",
    r"\mathrm{K}^0\Sigma^+": "K0S+",
    r"\mathrm{K}^+\Sigma^-": "K+S-",
    r"\mathrm{K}^0\Lambda": "K0L",
    r"\mathrm{K}^0\Sigma^0": "K0S0",
}


def readme_analogues():
    out = {}
    for cells in L.table(
        r"| Reaction | SAPHIR | CLAS | A2 | Above its data, follows |"
    ):
        f = re.fullmatch(r"\$(.+?)\$ \(([\d.]+)x\)", braced(cells[-1]))
        if f:
            out[
                KY_NAMES[
                    re.fullmatch(
                        r"\$\\gamma\\mathrm\{[pn]\} \\to (.+)\$",
                        braced(cells[0]),
                    ).group(1)
                ]
            ] = (KY_NAMES[f.group(1)], f.group(2))
    return out


@derivation("kp.analogues")
def check_analogues():
    """Above its data, a reaction follows its analogous reaction times the
    page's factor.
    The factor is the ratio of their mean measured cross sections over its last
    0.6 GeV of data (tests/support/measured/ky_angular.py). For K+ Sigma-, 2.0
    is the square of isospin's sqrt(2)."""
    ky = L.measured("ky_angular")
    factor = {r: ky.analogue_factor(r) for r, v in ky.REACTIONS.items() if v[3]}

    table = readme_analogues()
    bad = [
        f"{r}: README {sub} x {f}, data {ky.REACTIONS[r][3]} x {factor[r]:.4f}"
        for r, (sub, f) in table.items()
        if sub != ky.REACTIONS[r][3] or not rounds_to(factor[r], f)
    ]
    text = braced(L.text())
    prose = {
        KY_NAMES[a]: (KY_NAMES[b], f)
        for a, b, f in re.findall(
            r"\$(\\mathrm\{K\}[^$]+)\$ follows \$(\\mathrm\{K\}[^$]+)\$ "
            r"with (\d+(?:\.\d+)?)",
            text,
        )
    }
    prose["K0S0"] = (
        table["K0S0"][0],
        re.search(
            r"because it lacks kaon exchange too\. Its factor, "
            r"(\d+(?:\.\d+)?), comes",
            text,
        ).group(1),
    )
    root = L.to_sympy(
        re.search(
            r"makes a neutron couple \$([^$]+)\$ times as strongly", text
        ).group(1),
        {},
    )
    return [
        Result(
            "every factor of the table: the analogous reaction, "
            "and the ratio of the measured cross sections rounded "
            "as printed",
            not bad and set(table) == set(factor),
            "; ".join(bad)
            or ", ".join(
                f"{r} {f} ({factor[r]:.4f})" for r, (_, f) in table.items()
            ),
        ),
        Result(
            "the text's factors are the table's",
            prose == table,
            str(sorted(prose.items())),
        ),
        Result(
            "K+ Sigma-: the square of the coupling ratio sqrt(2) is its factor",
            root**2 == sp.nsimplify(table["K+S-"][1]),
            f"({root})^2 = {root**2}",
        ),
    ]


# --- masses, charges and thresholds of the README's s (also for the scripts and
#     the tests) ---

SAME_MASS = {"K-": "K+", "K0b": "K0", "K0S": "K0", "pi-": "pi+"}
_CODE_MASS = mojo_constants.read(CODE_MASS.values())
MASS = {
    q: float(_CODE_MASS[CODE_MASS[SAME_MASS.get(q, q)]])
    for q in (
        "p",
        "n",
        "K+",
        "K-",
        "K0",
        "K0b",
        "K0S",
        "pi0",
        "pi+",
        "pi-",
        "Lambda",
        "Sigma+",
        "Sigma0",
        "Sigma-",
    )
}
# The code does not have this mass. PDG 2026, Sigma(1385) listing (a PDF
# without TeX), p. 1, "Sigma(1385)+ MASS", VALUE (MeV), OUR AVERAGE: the
# value and its error.
SIGMA_1385_MEV = ("1382.83", "0.34")
MASS["Sigma*+"] = float(decimal.Decimal(SIGMA_1385_MEV[0]).scaleb(-3))
CHARGE = {
    "p": 1,
    "n": 0,
    "K+": 1,
    "K-": -1,
    "K0": 0,
    "K0b": 0,
    "pi0": 0,
    "pi+": 1,
    "pi-": -1,
    "Lambda": 0,
    "Sigma+": 1,
    "Sigma0": 0,
    "Sigma-": -1,
}
STRANGENESS = {
    "K+": 1,
    "K0": 1,
    "K-": -1,
    "K0b": -1,
    "Lambda": -1,
    "Sigma+": -1,
    "Sigma0": -1,
    "Sigma-": -1,
}
KAON, ANTIKAON, PION, SIGMA, NUCLEON = (
    ("K+", "K0"),
    ("K-", "K0b"),
    ("pi+", "pi0", "pi-"),
    ("Sigma+", "Sigma0", "Sigma-"),
    ("p", "n"),
)


def final_states(charge, *groups):
    return [
        c
        for c in itertools.product(*groups)
        if sum(CHARGE[q] for q in c) == charge
    ]


@lru_cache(None)
def photon_threshold():
    """The module ky_angular.py uses this function too."""
    total = sp.Symbol("M", positive=True)
    return sp.lambdify((mN, total), sp.solve(readme_s() - total**2, er)[0])


def threshold(m_target, *masses):
    return float(photon_threshold()(m_target, sum(masses)))


def threshold_span(targets, *groups):
    v = [
        readme_threshold()(t, c)
        for t in targets
        for c in final_states(CHARGE[t], *groups)
    ]
    return min(v), max(v), len(v)


def readme_threshold():
    f = photon_threshold()
    return lambda target, final: f(MASS[target], sum(MASS[q] for q in final))


@derivation("kp.thresholds")
def check_thresholds():
    """The thresholds that the page gives follow from its s and the masses."""

    m2 = braced(L.line("for the four charge states"))
    start, lo, hi, states = re.search(
        r"only above ([\d.]+) GeV\. The threshold of .+? is "
        r"([\d.]+)–([\d.]+) GeV for the (\w+) charge states",
        m2,
    ).groups()
    ksp = re.search(
        r"\$\\mathrm\{K\}\\Sigma\\pi\$ starts at ([\d.]+) GeV", m2
    ).group(1)
    kk = re.search(
        r"from ([\d.]+) GeV on \(\$\\gamma\\mathrm\{N\} \\to "
        r"\\mathrm\{N\}\\mathrm\{K\}\\bar\{\\mathrm\{K\}\}\$\)",
        m2,
    ).group(1)
    steps = braced(L.line("as those with one start at"))
    y1385 = re.search(
        r"only above ([\d.]+) GeV, the threshold of "
        r"\$\\Sigma\(1385\)\\mathrm\{K\}\$",
        steps,
    ).group(1)
    kkpi = re.search(r"as those with one start at ([\d.]+) GeV", steps).group(1)
    m2_start = re.search(
        r"M2 makes kaons only above ([\d.]+) GeV",
        L.line("M2 makes kaons only above"),
    ).group(1)
    lam = threshold_span(NUCLEON, KAON, ("Lambda",), PION)
    words = {"two": 2, "three": 3, "four": 4, "five": 5, "six": 6}
    return [
        Result(
            f"gamma N -> K Lambda pi: {lo}-{hi} GeV, {states} charge states",
            rounds_to(lam[0], lo)
            and rounds_to(lam[1], hi)
            and words.get(states) == lam[2],
            f"{lam[0]:.4f}-{lam[1]:.4f} GeV, {lam[2]}",
        ),
        Result(
            f"kaons with a third particle from {start} GeV, and M2's "
            f"from {m2_start} GeV: that threshold",
            rounds_to(lam[0], start) and rounds_to(lam[0], m2_start),
            f"{lam[0]:.4f} GeV",
        ),
        Result(
            f"gamma N -> K Sigma pi from {ksp} GeV",
            rounds_to(threshold_span(NUCLEON, KAON, SIGMA, PION)[0], ksp),
            f"{threshold_span(NUCLEON, KAON, SIGMA, PION)[0]:.4f} GeV",
        ),
        Result(
            f"gamma N -> N K K-bar from {kk} GeV",
            rounds_to(threshold_span(NUCLEON, NUCLEON, KAON, ANTIKAON)[0], kk),
            f"{threshold_span(NUCLEON, NUCLEON, KAON, ANTIKAON)[0]:.4f} GeV",
        ),
        Result(
            f"N K K-bar with a pion from {kkpi} GeV",
            rounds_to(
                threshold_span(NUCLEON, NUCLEON, KAON, ANTIKAON, PION)[0],
                kkpi,
            ),
            f"{
                threshold_span(NUCLEON, NUCLEON, KAON, ANTIKAON, PION)[
                    0
                ]:.4f} GeV",
        ),
        Result(
            f"gamma p -> K0 Sigma(1385)+ from {y1385} GeV",
            rounds_to(threshold(MASS["p"], MASS["K0"], MASS["Sigma*+"]), y1385),
            f"{threshold(MASS['p'], MASS['K0'], MASS['Sigma*+']):.4f} GeV",
        ),
        in_pdf(
            "the PDF of the Sigma(1385) listing prints the Sigma(1385)+ mass "
            "of this threshold (p. 1)",
            SIGMA_1385_FILE,
            1,
            "Σ(1385)+ MASS VALUE (MeV) EVTS DOCUMENT ID TECN COMMENT "
            "{}±{} OUR AVERAGE".format(*SIGMA_1385_MEV),
        ),
    ]


MPI_TABLE = (
    r"| Type, photon energy $\epsilon_r$ | Cross section of the type [μb] |"
)


def mpi_rows():
    out = []
    for cells in L.table(MPI_TABLE):
        mult = [sp.Rational(v) for v in cells[2].split(", ")]
        out.append((cells[0], sp.Rational(cells[1]), mult, cells[3]))
    return out


def readme_mpi_steps():
    out = []
    for name, *_ in mpi_rows():
        m_ = re.fullmatch(
            r"M(\d), (?:([\d.]+)–([\d.]+)|\$(.+?)\\text\{–\}(.+?)\$) GeV", name
        )
        lo, hi = (
            (m_.group(2), m_.group(3))
            if m_.group(2)
            else (m_.group(4), m_.group(5))
        )
        out.append(
            (
                int(m_.group(1)) - 1,
                float(L.to_sympy(lo, {})),
                float(L.to_sympy(hi, {})),
            )
        )
    return out


def readme_type_ranges():
    line = L.line("describe multi-pion production by seven interaction types")
    out = {
        int(n) - 1: (float(lo), float(hi))
        for n, lo, hi in re.findall(r"M(\d) ([\d.]+)–([\d.]+) GeV", line)
    }
    out[6] = (
        out[5][1],
        float(
            L.to_sympy(
                re.search(r"M7 above, up to \$([^$]+)\$ GeV", line).group(1), {}
            )
        ),
    )
    return out


@derivation("kp.table6")
def check_table6():
    """The types' photon ranges, cross sections and leading chi are those of
    Hümmer et al.'s Table 6. The low parts have the stated factors times its
    chi of the L sample."""
    t6, ranges, steps = table6(), readme_type_ranges(), readme_mpi_steps()
    line = L.line("The types' photon ranges and cross sections are those of")
    factor, *m4 = map(
        sp.Rational,
        re.search(
            r"takes ([\d.]+) times the \$\\chi\$ of the low-energy pions, and "
            r"([\d.]+) and ([\d.]+) times in the two steps of M4",
            line,
        ).groups(),
    )
    out = [
        in_source("Table 6 as transcribed", HUEMMER, *H_T6),
        Result(
            "the ranges M1-M7 = Table 6's (M7: no upper end there)",
            sorted(ranges) == list(range(7))
            and all(
                lo == float(t6[t]["lo"])
                and (t == 6 or hi == float(t6[t]["hi"]))
                for t, (lo, hi) in ranges.items()
            )
            and t6[6]["hi"] == sp.oo,
            str(ranges),
        ),
        Result(
            "the steps of M3-M7 fill these ranges without a gap, and M2's "
            "ends with its range",
            all(
                [lo for t, lo, _ in steps if t == k]
                == [ranges[k][0]] + [hi for t, _, hi in steps if t == k][:-1]
                for k in range(2, 7)
            )
            and all(
                [hi for t, _, hi in steps if t == k][-1] == ranges[k][1]
                for k in range(1, 7)
            ),
            str(steps),
        ),
    ]
    bad = []
    low = {3: iter(m4)}
    for (t, *_), cells in zip(steps, L.table(MPI_TABLE), strict=True):
        chi_low, chi_lead = cells[5].split(", ")
        want = next(low[t]) if t in low else factor
        if not (
            sp.Rational(cells[1]) == t6[t]["sigma"]
            and sp.Rational(chi_lead) == t6[t]["chi_H"]
            and rounds_to(float(want * t6[t]["chi_L"]), chi_low)
        ):
            bad.append(cells[0])
    out.append(
        Result(
            "the rows: sigma and the leading chi = Table 6's, the low chi = "
            "the factor x chi_L",
            not bad,
            f"differ: {bad}" if bad else f"{len(steps)} rows",
        )
    )
    return out


@derivation("kp.mpi_sigma")
def check_mpi_sigma():
    """The K+ + K0 cross section of each row of the multi-pion table is the
    type's cross section times K+ + K0 per interaction."""

    rows = mpi_rows()
    bad = [
        f"{t}: {float(sg * (mu_[0] + mu_[1]))} for {printed}"
        for t, sg, mu_, printed in rows
        if not rounds_to(float(sg * (mu_[0] + mu_[1])), printed)
    ]
    m7 = [mu_ for t, _, mu_, _ in rows if t.startswith("M7")][0]
    said = sp.Rational(
        re.search(
            r"M7 makes ([\d.]+) per interaction", L.line("M7 makes")
        ).group(1)
    )
    return [
        Result(
            f"the {len(rows)} rows: sigma x (K+ + K0) rounds to the "
            "printed column",
            not bad,
            f"differ: {bad}" if bad else "all rows",
        ),
        Result(
            "M7 makes 1.135 K+ + K0 per interaction "
            "(> 1: the column exceeds the type's cross section)",
            said == m7[0] + m7[1] and said > 1,
            f"{float(m7[0])} + {float(m7[1])} = {float(m7[0] + m7[1])}",
        ),
    ]


@derivation("kp.mT")
def check_mT():
    """At the same rapidity a kaon carries m_T,K/m_T,pi times a pion's energy,
    1.6 at p_T = 0.35 GeV."""
    m_, pT, yr = sp.symbols("m p_T y_r", positive=True)
    mT = L.to_sympy(
        L.sides(L.inline(r"m_T = (m^2 + p_T^2)^{1/2}"))[1], {"m": m_, "p_T": pT}
    )
    E_, pz = mT * sp.cosh(yr), mT * sp.sinh(yr)
    mK_, mpi_ = sp.symbols("m_K m_pi", positive=True)

    ratio = re.search(
        r"\$m_\{T,K\}/m_\{T,\\pi\} = ([\d.]+)\$ at \$p_T\$ = ([\d.]+) GeV",
        L.line(r"$m_{T,K}/m_{T,\pi} = "),
    ).groups()
    vals = [
        float(
            mT.subs({m_: MASS[k], pT: sp.Rational(ratio[1])})
            / mT.subs({m_: MASS[q], pT: sp.Rational(ratio[1])})
        )
        for k in ("K+", "K0")
        for q in ("pi+", "pi0")
    ]
    return [
        exact(
            "E = m_T cosh y and p_z = m_T sinh y: E^2 - p_z^2 - p_T^2 = m^2",
            sp.simplify(E_**2 - pz**2 - pT**2 - m_**2),
        ),
        exact(
            "at the same rapidity and p_T, E_K/E_pi = m_T,K/m_T,pi",
            sp.simplify(
                E_.subs(m_, mK_) / E_.subs(m_, mpi_)
                - mT.subs(m_, mK_) / mT.subs(m_, mpi_)
            ),
        ),
        Result(
            f"m_T,K/m_T,pi at p_T = {ratio[1]} GeV rounds to "
            f"{ratio[0]} (K+-, K0 over pi+-, pi0)",
            all(rounds_to(v, ratio[0]) for v in vals),
            ", ".join(f"{v:.4f}" for v in vals),
        ),
    ]


@derivation("kp.chi_m4")
def check_chi_m4():
    """The share (E* - p*_L)/sqrt(s) of the nucleon energy is the lab E_K/E_N of
    a fast nucleon."""
    pL, xr, mT = (
        sp.Symbol("p_L", real=True),
        sp.Symbol("x", real=True),
        sp.Symbol("m_T", positive=True),
    )
    tok = {r"E^\ast": Es, r"p^\ast_L": pL, "s": W**2}

    chi_ = L.to_sympy(
        L.sides(L.after(r"A kaon's share of the nucleon energy is $"))[1],
        tok,
    )
    x_ = L.to_sympy(L.sides(L.inline(r"x = 2p^\ast_L/\sqrt{s}"))[1], tok)
    lab = sp.limit(lab_share(Es, pL), u, sp.oo)
    in_x = chi_.subs(Es, sp.sqrt(mT**2 + pL**2)).subs(
        pL, sp.solve(x_ - xr, pL)[0]
    )
    return [
        exact(
            "lim E_K/E_N (E_N -> oo, s fixed) of a kaon of CM energy "
            "E* and momentum p*_L along the photon = the page's chi",
            lab - chi_,
        ),
        exact(
            "with E* = sqrt(m_T^2 + p*_L^2) and the page's x: "
            "chi = (sqrt(x^2 + 4 m_T^2/s) - x)/2",
            sp.simplify(in_x - (sp.sqrt(xr**2 + 4 * mT**2 / W**2) - xr) / 2),
        ),
    ]


K_T3 = (
    r"& $\pi^+ $& $\pi^-$ & $\pi^0$ &  $K^+ $& $K^-$ & $K^0$ & "
    r"$\overline{K^0} $"
)
Ep, mKs = sp.symbols("E_p m_K", positive=True)
P = {
    name: sp.Symbol(name.replace("{", "").replace("}", ""))
    for name in ["p_0", "p_1", "p_2", "p_4", "p_6"]
    + [f"p_{{{i}{j}}}" for i in range(9) for j in range(2)]
}
TOK_K = {
    r"\epsilon": eps,
    r"\epsilon_3": sp.Symbol("epsilon_3"),
    r"\epsilon_5": sp.Symbol("epsilon_5"),
    "E_p": Ep,
    "n_0": sp.Symbol("n_0"),
    **P,
}


KFUNCS = {
    r"\alpha": sp.Function("alpha"),
    r"\beta": sp.Function("beta"),
    r"\gamma_1": sp.Function("gamma_1"),
    r"\gamma_2": sp.Function("gamma_2"),
}

KOERS_N = r"n(\epsilon) = n_0\thinspace \epsilon^{-1}"
KOERS_BETA = r"\beta = 10^{-(\epsilon/\epsilon_3)^{p_{30}}}"


def readme_koers(pin):
    out = {}
    for p in L.parts(L.display(pin)):
        lhs, rhs = L.sides(p)
        out[lhs] = L.to_sympy(rhs, {**TOK_K, "m_K": mKs}, funcs=KFUNCS)
    return out


SIGI, NPF, FKF = (
    sp.Function("sigma_inel"),
    sp.Function("N_p"),
    sp.Function("F_K"),
)
nH = sp.Symbol("n_H", positive=True)


def readme_pp_source():
    lhs, rhs = L.sides(L.parts(L.display(r"Q_K(E_K) = c\thinspace n_H\int"))[0])
    head, rest = rhs.split(r"\int ", 1)
    measure, body = rest.split(r"\thinspace ", 1)
    assert lhs == "Q_K(E_K)", lhs
    dEp = sp.Symbol("dE_p")
    weight = sp.diff(L.to_sympy(measure, {"dE_p": dEp, "E_p": Ep}), dEp)
    tokens = {"c": c, "n_H": nH, "E_p": Ep, "E_K": EK}
    return (
        L.to_sympy(head, tokens) * weight,
        L.to_sympy(
            body, tokens, {r"\sigma_{\rm inel}": SIGI, "N_p": NPF, "F_K": FKF}
        ),
    )


# --- Kelner, Aharonian & Bugayov (2006), TeX source (\t = \tilde, \d = \delta).
#     Their units have c = 1 in energies ---
KEL_EQ70 = r"dN_p=J_p(E_p)\,dE_p"
KEL_EQ71 = (
    r"\ds c\,n_{H}^{}\int\limits_{E_\gamma}^\infty\! "
    r"\sigma_{\rm inel}(E_p)\, J_p(E_p)\,F_\gamma\!\left("
    r"\frac{E_\gamma}{E_p},\,E_p\right)\frac{dE_p}{E_p}"
)
KEL_EQ75 = (
    r"\t F_\pi=\t n\,\d\left(E_\pi-\frac{\kappa}{\t n}\,E_{\rm kin}\right)"
)
KEL_EQ76 = (
    r"\int\!\t F_\pi\,dE_\pi=\t n\,,\quad {\rm and} \quad "
    r"\int\!E_\pi\,\t F_\pi\,dE_\pi=k\,E_{\rm kin}"
)
KEL_EQ77 = (
    r"q_\pi(E_\pi)=\t n\,\frac{c\,n_H^{}}{K_\pi}\,"
    r"\sigma_{\rm inel}\!\left(m_p+\frac{E_\pi}{K_\pi}\right) "
    r"J_p\!\left(m_p+\frac{E_\pi}{K_\pi}\right)"
)
KEL_WORDS = (
    r"where $E_{\rm kin}=E_p-m_p$ is the kinetic energy of protons",
    r"where $K_\pi=\kappa/\t n$",
)
EQ71_PIN = r"\Phi_\gamma(E_\gamma) = c\thinspace n_H\int_{E_\gamma}^\infty"


def eq71_integrand(tex):
    lower = re.search(r"_\{E_\\gamma\}\^\\infty", tex)
    tex = tex.replace(r"\ds ", "").replace(r"\int\limits", r"\int")
    tex = re.sub(r"\\int_\{E_\\gamma\}\^\\infty", "", tex)
    tokens = {
        "c": c,
        "n_{H}^{}": nH,
        "n_H": nH,
        "E_p": Ep,
        r"E_\gamma": EK,
        "dE_p": sp.Integer(1),
    }
    funcs = {r"\sigma_{\rm inel}": SIGI, "J_p": NPF, r"F_\gamma": FKF}
    return L.to_sympy(tex, tokens, funcs), bool(lower)


@derivation("pp.eq71")
def check_eq71():
    """The page's eq. 71 is Kelner et al.'s: the integrand and the lower
    limit."""
    page, page_lower = eq71_integrand(L.sides(L.display(EQ71_PIN))[1])
    tex, tex_lower = eq71_integrand(KEL_EQ71)
    return [
        in_source("eqs. 70 and 71 as transcribed", KELNER, KEL_EQ70, KEL_EQ71),
        exact("the integrand of the page's eq. 71 = the source's", page - tex),
        Result(
            "both integrals run over E_p from E_gamma",
            page_lower and tex_lower,
            "from E_gamma",
        ),
    ]


@derivation("pp.source")
def check_pp_source():
    """The page's kaon source is Kelner et al.'s eq. 71 with F_K for F_gamma and
    N_p for J_p."""
    pre, body = readme_pp_source()
    return [
        in_source("eq. 71 as transcribed", KELNER, KEL_EQ71),
        exact(
            "the integrand of the page's Q_K = eq. 71's with F_K, N_p and E_K",
            pre * body - eq71_integrand(KEL_EQ71)[0],
        ),
    ]


PPGRID_PIN = r"E_i\thinspace Q_K(E_i) \simeq c\thinspace n_H\Delta\sum_j"


def readme_pp_grid():
    disp = L.display(PPGRID_PIN)
    lhs, rhs = (
        s_.strip()
        for s_ in L.part(disp, r"E_i\thinspace Q_K(E_i)").split(r"\simeq")
    )
    factor, summand = rhs.split(r"\sum_j ")
    X = sp.Symbol("X", positive=True)
    x_ij = L.to_sympy(
        L.sides(L.part(disp, "x_{ij} ="))[1], {"E_i": EK, "E_j": Ep}
    )
    pre = L.to_sympy(factor, {"c": c, "n_H": nH, r"\Delta": Dl})
    body = L.to_sympy(
        summand,
        {"E_j": Ep, "x_{ij}": X},
        {r"\sigma_{\rm inel}": SIGI, "N_p": NPF, "F_K": FKF},
    )
    assert lhs == r"E_i\thinspace Q_K(E_i)", lhs
    return (pre / Dl * body).subs(X, x_ij), x_ij


@derivation("pp.grid")
def check_pp_grid():
    """On the grid the pp source and kappa_K are rectangle rules, and the
    protons lose the kaons' energy exactly."""
    weight, body = readme_pp_source()
    per_ln = EK * weight * body * Ep

    grid, x_ij = readme_pp_grid()
    kap = L.sides(
        L.inline(r"\kappa_K = \Delta\sum_i x_{ij}^2 F_K(x_{ij}, E_j)")
    )[1]
    X = sp.Symbol("X", positive=True)
    kap_sum = L.to_sympy(
        kap.split(r"\sum_i ")[1],
        {"x_{ij}": sp.exp(X), "E_j": Ep},
        {"F_K": FKF},
    )
    kap_ln = sp.Integral(x * FKF(x, Ep), (x, 0, 1)).transform(x, (sp.exp(X), X))
    Eg = [E0 * sp.exp(k_ * Dl) for k_ in range(3)]
    sg, nn = (
        sp.symbols("sigma_0:3", positive=True),
        sp.symbols("n_0:3", positive=True),
    )
    Fv = [[sp.Symbol(f"F_{i_}{j_}") for j_ in range(3)] for i_ in range(3)]
    xg = lambda i_, j_: Eg[i_] / Eg[j_]
    made = sum(
        Dl
        * Eg[i_]
        * c
        * nH
        * Dl
        * sum(sg[j_] * nn[j_] * xg(i_, j_) * Fv[i_][j_] for j_ in range(3))
        for i_ in range(3)
    )
    lost = sum(
        Dl
        * nn[j_]
        * Eg[j_]
        * nH
        * c
        * sg[j_]
        * Dl
        * sum(xg(i_, j_) ** 2 * Fv[i_][j_] for i_ in range(3))
        for j_ in range(3)
    )
    below = L.to_sympy(
        L.sides(L.inline(r"\kappa_K = \tilde n_K E_K/E_p"))[1],
        {r"\tilde n_K": sp.Symbol("n_t"), "E_K": EK, "E_p": Ep},
    )
    E_ = sp.Symbol("E", positive=True)
    delta_energy = (
        sp.integrate(
            E_ * sp.Symbol("n_t") * sp.DiracDelta(E_ - EK), (E_, 0, sp.oo)
        )
        / Ep
    )
    return [
        exact(
            "summand/Delta = E_K times the page's Q_K integrand per "
            "unit ln E_p, x = E_K/E_p",
            grid - per_ln,
        ),
        exact(
            "kappa_K's summand/Delta = x^2 F_K(x): int x F_K dx in ln x",
            integrand(kap_ln)[0] - kap_sum,
        ),
        exact(
            "on the grid, the energy the kaons get = the energy the "
            "protons lose (any sigma, N_p, F)",
            sp.expand(made - lost),
        ),
        exact(
            "below E_t: n-tilde_K kaons of energy E_K carry the "
            "fraction n-tilde_K E_K/E_p of E_p",
            below - delta_energy,
        ),
    ]


def readme_neutral(FK0, FK0b):
    line = braced(
        L.line(
            r"is half $\mathrm K^0_\mathrm S$ and half "
            r"$\mathrm K^0_\mathrm L$: $F_{\mathrm K^0_\mathrm S}$"
        )
    )
    tex = re.search(
        r"\$F_\{\\mathrm\{K\}\^0_\\mathrm\{S\}\}\$ "
        r"\$= F_\{\\mathrm\{K\}\^0_\\mathrm\{L\}\}\$ \$= (.+?)\$\.",
        line,
    ).group(1)
    return L.to_sympy(
        tex, {r"F_{\mathrm{K}^0}": FK0, r"F_{\bar{\mathrm{K}}^0}": FK0b}
    )


@lru_cache(None)
def numeric_neutral():
    a, b = sp.symbols("a b")
    return sp.lambdify((a, b), readme_neutral(a, b), "numpy")


# PDG 2026, K0_L listing (a PDF without TeX), p. 34: the heading of the
# charge asymmetries with its first sentence, the heading of A_L, and the
# first row of the table of A_L, VALUE (%), OUR AVERAGE: the value and its
# error.
A_L_PAGE = 34
A_L_HEAD = "CHARGE ASYMMETRY IN K 0 ℓ3 DECAYS Such asymmetry violates CP."
A_L_TITLE = "AL = weighted average of AL(µ) and AL(e) In previous editions"
A_L_PERCENT = ("0.332", "0.006")


@derivation("pp.neutral")
def check_neutral():
    """The page gives K0_S and K0_L each half of the K0 and of the anti-K0.
    The PDF of the K0_L listing prints the charge asymmetry A_L that this
    module holds (p. 34). A_L is the size of the CP violation that the two
    halves neglect."""
    a, b = sp.symbols("F_K0 F_K0b", positive=True)
    value, error = A_L_PERCENT
    return [
        exact(
            "the page's F_K0S = F_K0L is half the sum of F_K0 and F_anti-K0",
            readme_neutral(a, b) - (a + b) / 2,
        ),
        in_pdf(
            f"the PDF of the K0_L listing prints this A_L under the heading "
            f"of the CP-violating charge asymmetry (p. {A_L_PAGE})",
            K0L_FILE,
            A_L_PAGE,
            A_L_HEAD,
            A_L_TITLE,
            f"VALUE (%) EVTS DOCUMENT ID TECN COMMENT {value}±{error} "
            "OUR AVERAGE",
        ),
        Result(
            "the asymmetry that the two halves neglect is below 1%",
            decimal.Decimal(value) < 1,
            f"A_L = ({value} ± {error})%",
        ),
    ]


Estar = sp.Symbol("E_ast", positive=True)


# --- Koers, Pe'er & Wijers (2006), TeX source (\ep = \epsilon, \lb and \rb =
#     parentheses) ---
KOERS_EQS = {
    r"n(\epsilon)": r"n(\ep) = n_0   \ep^{-1} \alpha (\ep) \beta(\ep) "
    r"\gamma_1 (\ep)  \gamma_2 (\ep)",
    "n_0": r"n_0& = &  1.21 \times 10^{p_0 + p_1 p_2^2}",
    r"\alpha": r"\alpha (\ep) & = &  \ep^{p_1 (\log (\ep) - 2 p_2 )}",
    r"\beta": r"\beta (\ep) & = &  10^{- (\ep/\ep_3)^{p_{30}}} "
    r"10^{- (\ep/\ep_5)^{p_{50}}}",
    r"\gamma_1": r"\gamma_1 (\ep) & = & \tanh \lb p_{70} \log \lb "
    r"\ep / m c^2 \rb \rb",
    r"\gamma_2": r"\gamma_2 (\ep) & = & \tanh \lb p_{80} \log \lb "
    r"E_p / \ep \rb \rb",
}
KOERS_PARAMS = {
    r"\epsilon_3": r"$\ep_3 \equiv 10^{p_2 + p_4}$",
    r"\epsilon_5": r"$\ep_5 \equiv 10^{p_2 + p_6}$",
    "p_0": r"p_0 & = & p_{00} + p_{01} \log (E_p)",
    "p_1": r"p_1 & = & p_{10} + p_{11} \log (E_p)",
    "p_2": r"p_2 & =&  p_{20} + p_{21} \log (E_p)",
    "p_4": r"p_4 & = & p_{40} - p_2",
    "p_6": r"p_6 & = & p_{60} + p_2",
}


def koers_sympy(tex):
    rhs = re.split(r"\\equiv|=", tex.replace("&", "").strip("$"))[1]
    for a, b in ((r"\lb", "("), (r"\rb", ")"), (r"\ep", r"\epsilon")):
        rhs = re.sub(re.escape(a) + r"(?![A-Za-z])", lambda _, b=b: b, rhs)
    return L.to_sympy(rhs, {**TOK_K, "m c^2": mKs}, funcs=KFUNCS)


def koers_results(page, quotes):
    quotes = {k: quotes[k] for k in page}
    return [
        in_source("these equations as transcribed", KOERS, *quotes.values())
    ] + [
        exact(f"the page's {k} = the source's", page[k] - koers_sympy(tex))
        for k, tex in quotes.items()
    ]


@derivation("pp.koers_n")
def check_koers_n():
    """The page's n(epsilon), n_0 and alpha are Koers et al.'s eqs. 16 and
    17a-b."""
    return koers_results(readme_koers(KOERS_N), KOERS_EQS)


@derivation("pp.koers_beta")
def check_koers_beta():
    """The page's beta, gamma_1 and gamma_2 are Koers et al.'s eqs. 17c-e, with
    m_K for their m c^2."""
    return koers_results(readme_koers(KOERS_BETA), KOERS_EQS)


@derivation("pp.koers_params")
def check_koers_params():
    """The page's p_0 to p_6, epsilon_3 and epsilon_5 are Koers et al.'s
    eqs. 18a-e and the text after eq. 17. The check pp.scaling reads
    Table III."""
    return koers_results(readme_params(), KOERS_PARAMS)


def koers_n(label, mass):
    n_parts, b_parts = readme_koers(KOERS_N), readme_koers(KOERS_BETA)
    params, (names, rows) = readme_params(), readme_table3()
    table = {P[k]: v for k, v in zip(names, rows[label])}
    ps_ = {P[k]: params[k].subs(table) for k in ("p_0", "p_1", "p_2")}
    ps_.update({P[k]: params[k].subs(table).subs(ps_) for k in ("p_4", "p_6")})
    e35 = {
        sp.Symbol("epsilon_3"): params[r"\epsilon_3"].subs(ps_),
        sp.Symbol("epsilon_5"): params[r"\epsilon_5"].subs(ps_),
    }
    expr = (
        (
            n_parts["n_0"]
            * eps**-1
            * n_parts[r"\alpha"]
            * b_parts[r"\beta"].subs(e35)
            * b_parts[r"\gamma_1"]
            * b_parts[r"\gamma_2"]
        )
        .subs(ps_)
        .subs(table)
        .subs(mKs, mass)
    )
    return sp.lambdify(
        (eps, Ep),
        rational(expr).replace(sp.log, lambda a: sp.log(a) / sp.log(10)),
        "mpmath",
    )


@derivation("pp.scaling")
def check_pp_scaling():
    """The page's Koers et al. spectra keep K+/pi0 and K0/pi0 at fixed x nearly
    constant from 10^3 to 10^6 GeV.
    The page's Table III is the transcription of Koers et al.'s."""
    spec = {
        "K+": (r"$\mathrm{K}^+$", MASS["K+"]),
        "K-": (r"$\mathrm{K}^-$", MASS["K+"]),
        "K0": (r"$\mathrm{K}^0$", MASS["K0"]),
        "K0b": (r"$\bar{\mathrm{K}}^0$", MASS["K0"]),
        "pi0": (r"$\pi^0$", MASS["pi0"]),
    }
    nf = {k: koers_n(*v) for k, v in spec.items()}
    energies = [mp.mpf(10) ** (3 + k_ / mp.mpf(10)) for k_ in range(31)]
    ratio = lambda k, x_: [
        nf[k](x_ * e, e) / nf["pi0"](x_ * e, e) for e in energies
    ]

    res = braced(L.line(r"ratios still rise by "))
    (a, b, xa, c_, d, xb, lo_e, hi_e) = re.search(
        r"\$\\mathrm\{K\}\^\+/\\pi\^0 = ([\d.]+)\\text\{–\}([\d.]+)\$ at "
        r"\$x = ([\d.]+)\$ and \$([\d.]+)\\text\{–\}([\d.]+)\$ at "
        r"\$x = ([\d.]+)\$ from \$10\^(\d)\$ to \$10\^(\d)\$ GeV",
        res,
    ).groups()
    r1, r2, r3, r4 = re.search(
        r"rise by (\d+)–(\d+)% at \$x = [\d.]+\$ and fall by (\d+)–(\d+)% "
        r"at \$x = [\d.]+\$",
        res,
    ).groups()
    kp1, kp9 = ratio("K+", mp.mpf(xa)), ratio("K+", mp.mpf(xb))
    rise = [
        100 * (ratio(k, mp.mpf(xa))[-1] / ratio(k, mp.mpf(xa))[0] - 1)
        for k in ("K-", "K0b")
    ]
    fall = [
        100 * (1 - ratio(k, mp.mpf(xb))[-1] / ratio(k, mp.mpf(xb))[0])
        for k in ("K-", "K0b")
    ]
    near = float(
        L.to_sympy(L.inline(r"x \gtrsim 0.03").split(r"\gtrsim")[1], {})
    )
    # A NaN ratio counts as an infinite spread, because max() and min() drop
    # it.
    spread = worst_of(
        float(max(r_) / min(r_) - 1)
        if all(v == v for v in r_)
        else float("inf")
        for k in ("K+", "K0")
        for x_ in (near, 0.1, 0.3, 0.9)
        for r_ in (ratio(k, mp.mpf(x_)),)
    )
    names, table = readme_table3()
    t3_names, t3 = koers_table3()
    differ = [
        f"{label} {n}"
        for label, values in table.items()
        for n, v, t in zip(names, values, t3.get(label, ()))
        if v != t
    ]
    c_t, times = readme_ct()
    return [
        in_source("Table III as transcribed", KOERS, K_T3, "".join(K_T3_ROWS)),
        Result(
            "the page's Table III (K+, K-, K0, anti-K0, pi0) = the "
            "transcription",
            (names, table) == (t3_names, t3),
            f"{sum(map(len, table.values()))} values"
            + (f"; differ: {', '.join(differ)}" if differ else ""),
        ),
        Result(
            "c_t = f(s_t)/<n_K>_KPW(E_t): the fit's K+, K- and neutral "
            f"kaons are {', '.join(times)} times theirs",
            all(rounds_to(v, t) for v, t in zip(c_t, times)),
            ", ".join(f"{v:.4f}" for v in c_t),
        ),
        Result(
            f"K+/pi0 = {a}-{b} at x = {xa} and {c_}-{d} at x = {xb} "
            f"from 10^{lo_e} to 10^{hi_e} GeV",
            (lo_e, hi_e) == ("3", "6")
            and all(v == v for v in list(kp1) + list(kp9))
            and rounds_to(float(min(kp1)), a)
            and rounds_to(float(max(kp1)), b)
            and rounds_to(float(min(kp9)), c_)
            and rounds_to(float(max(kp9)), d),
            f"{float(min(kp1)):.4f}-{float(max(kp1)):.4f}, "
            f"{float(min(kp9)):.4f}-{float(max(kp9)):.4f}",
        ),
        Result(
            f"K-/pi0 and anti-K0/pi0 rise by {r1}-{r2} % at x = {xa} "
            f"and fall by {r3}-{r4} % at x = {xb}",
            sorted(round(float(v)) for v in rise) == [int(r1), int(r2)]
            and sorted(round(float(v)) for v in fall) == [int(r3), int(r4)],
            f"{', '.join(f'{float(v):+.1f}' for v in rise)}; "
            f"{', '.join(f'{-float(v):+.1f}' for v in fall)} %",
        ),
        Result(
            f"nearly independent of E_p at x >= {near}: K+/pi0 and "
            "K0/pi0 vary by less than 10 % over that range",
            spread < 0.1,
            f"at most {100 * spread:.1f} %",
        ),
    ]


def readme_gamma_cm():
    line = L.line(r"frame is $\gamma_\mathrm{cm} = ")
    return re.search(
        r"\$\\gamma_\\mathrm\{cm\} = ([^$]+)\$ \$= ([^$]+)\$", line
    ).groups()


@derivation("pp.gamma_cm")
def check_gamma_cm():
    """gamma_cm = sqrt((E_p + m_p)/(2m_p)) = (E_p + m_p)/sqrt(s),
    s = 2m_p^2 + 2m_p E_p: kinematics of a fixed target."""
    tok = {"E_p": Ep, "m_p": m}
    s_ours = L.to_sympy(
        L.sides(L.part(L.display(r"s = 2m_p^2 + 2m_pE_p"), "s ="))[1], tok
    )

    a, b = readme_gamma_cm()
    first, second = L.to_sympy(a, tok), L.to_sympy(b, {**tok, "s": s_ours})
    qv = 1 + w
    at = {Ep: m * (qv**2 + qv**-2) / 2}
    P_ = m * (qv**2 - qv**-2) / 2
    s_kin = (at[Ep] + m) ** 2 - P_**2
    g_kin = 1 / sp.sqrt(1 - (P_ / (at[Ep] + m)) ** 2)
    th = sp.Symbol("theta")
    E_lab = lambda angle: (
        g_kin * (Es + sp.sqrt(1 - 1 / g_kin**2) * ps * sp.cos(angle))
    )
    return [
        exact("s = (p_1 + p_2)^2 = 2m_p^2 + 2m_p E_p", s_kin - s_ours.subs(at)),
        exact(
            "gamma_cm = 1/sqrt(1 - beta^2), beta = P/(E_p + m_p): "
            "= sqrt((E_p + m_p)/(2m_p))",
            g_kin - first.subs(at),
        ),
        exact("= (E_p + m_p)/sqrt(s)", g_kin - second.subs(at)),
        exact(
            "a kaon of CM energy E*: E_lab(theta) + E_lab(pi - theta) = "
            "2 gamma_cm E* (>= 2 gamma_cm m_K; pp is forward-backward "
            "symmetric)",
            sp.expand(E_lab(th) + E_lab(sp.pi - th) - 2 * g_kin * Es),
        ),
    ]


EQ75_PIN = r"\tilde F_\pi = "


def eq75_parts(nt, kappa, Epi=None, Ekin=None):
    Epi_, Ekin_, K = sp.symbols("E_pi E_kin K_pi", positive=True)
    tok = {
        r"\tilde n": nt,
        r"\kappa": kappa,
        r"E_\pi": Epi_ if Epi is None else Epi,
        r"E_{\rm kin}": Ekin_ if Ekin is None else Ekin,
        r"K_\pi": K,
        "c": c,
        "n_H": nH,
        "n_H^{}": nH,
        "m_p": m,
    }
    fn = {r"\sigma_{\rm inel}": SIGI, "J_p": NPF, r"\delta": sp.DiracDelta}
    disp = L.display(EQ75_PIN)
    F_tex, q_tex, K_tex = (
        L.sides(L.part(disp, s_))[1]
        for s_ in (r"\tilde F_\pi =", r"q_\pi(E_\pi) =", r"K_\pi =")
    )
    return (
        L.to_sympy(F_tex, tok, fn),
        L.to_sympy(q_tex, tok, fn),
        L.to_sympy(K_tex, tok),
    )


@derivation("pp.eq75")
def check_eq75():
    """The page's F_pi-tilde, q_pi and K_pi are Kelner et al.'s eqs. 75 and 77.
    The moments of eq. 75 are those of eq. 76, with kappa for its printed k."""
    nt, kap, Epi, Ekin, K = sp.symbols(
        "n_t kappa E_pi E_kin K_pi", positive=True
    )
    tok = {
        r"\t n": nt,
        r"\kappa": kap,
        r"E_\pi": Epi,
        r"E_{\rm kin}": Ekin,
        r"K_\pi": K,
        "c": c,
        "n_H^{}": nH,
        "m_p": m,
    }
    fn = {r"\sigma_{\rm inel}": SIGI, "J_p": NPF, r"\d": sp.DiracDelta}
    F75 = L.to_sympy(KEL_EQ75.split("=")[1], tok, fn)
    q77 = L.to_sympy(KEL_EQ77.split("=")[1], tok, fn)
    K77 = L.to_sympy(KEL_WORDS[1].strip("$").split("=")[1], tok)
    F_, q_, K_ = eq75_parts(nt, kap, Epi, Ekin)
    return [
        in_source(
            "eqs. 75, 76 (it prints k) and 77, E_kin and K_pi as transcribed",
            KELNER,
            KEL_EQ75,
            KEL_EQ76,
            KEL_EQ77,
            *KEL_WORDS,
        ),
        exact("the page's F_pi-tilde = eq. 75", F_ - F75),
        exact("the page's q_pi = eq. 77", q_ - q77),
        exact(
            "the page's K_pi = kappa/n-tilde, the text after eq. 77", K_ - K77
        ),
        exact(
            "eq. 76: eq. 75 has n-tilde pions",
            sp.integrate(F75, (Epi, 0, sp.oo)) - nt,
        ),
        exact(
            "eq. 76: they carry kappa E_kin, so its k is kappa",
            sp.integrate(Epi * F75, (Epi, 0, sp.oo)) - kap * Ekin,
        ),
    ]


@derivation("pp.KK")
def check_KK():
    """K_K = E_t <x>/(E_t - m_p) is the mean fraction of T_p per kaon at E_t.
    For the distribution of eq. 75, it is Kelner et al.'s
    K_pi = kappa/n-tilde."""
    Et, xbar, nt, kap = sp.symbols("E_t x_bar n_t kappa", positive=True)
    Tp_of = lambda e: L.to_sympy(
        L.sides(L.inline(r"T_p = E_p - m_p"))[1], {"E_p": e, "m_p": m}
    )
    Epi = sp.Symbol("E_pi", positive=True)

    KK = L.to_sympy(
        L.sides(
            L.after(
                r"per kaon of the Koers et al. spectra "
                r"at $E_t$: $"
            )
        )[1],
        {"E_t": Et, r"\langle x\rangle": xbar, "m_p": m},
    )
    F75 = eq75_parts(nt, kap, Epi=Epi, Ekin=Tp_of(Et))[0]
    mean_x = (
        sp.integrate(Epi * F75, (Epi, 0, sp.oo))
        / sp.integrate(F75, (Epi, 0, sp.oo))
        / Et
    )
    K_pi = eq75_parts(nt, kap)[2]
    return [
        exact(
            "K_K = <x> E_t/T_p(E_t): the mean kaon energy over the "
            "kinetic energy of the proton",
            KK - xbar * Et / Tp_of(Et),
        ),
        exact(
            "for eq. 75's distribution at E_t, K_K = kappa/n-tilde = "
            "K_pi (eq. 77)",
            KK.subs(xbar, mean_x) - K_pi,
        ),
    ]


@derivation("pp.split")
def check_pp_split():
    """Below E_t the weights of the two grid energies around E_K keep the number
    and the energy of the kaons."""
    El, d, D = sp.symbols("E_l d D", positive=True)
    at = {"E_K": El + d, "E_l": El, "E_{l+1}": El + d + D}

    w_ = L.to_sympy(
        L.sides(L.after(r"The upper one takes the weight $"))[1], at
    )
    order = L.inline(r"E_l \le E_K \lt E_{l+1}")
    return [
        exact(
            "(1 - w) + w = 1: the number of kaons is kept",
            (1 - w_) + w_ - 1,
        ),
        exact(
            "(1 - w) E_l + w E_{l+1} = E_K: their energy is kept",
            (1 - w_) * El + w_ * (El + d + D) - (El + d),
        ),
        Result(
            f"0 <= w < 1 for {order}",
            bool(w_.is_nonnegative) and bool(sp.factor(1 - w_).is_positive),
            f"w = {w_}",
        ),
    ]


DELTA_PIN = r"\tilde n_K(E_p) = f(s)"


FADE_PIN = (
    r"c_K(E_p) = c_t + (1 - c_t)\thinspace\frac{\ln(E_p/E_t)}{\ln(E_1/E_t)}"
)
FADE_TEXT = r"At $E_t$, the fit and the spectra of"
KPW_SPECIES = {
    "K+": ((r"$\mathrm{K}^+$",), "K+"),
    "K-": ((r"$\mathrm{K}^-$",), "K+"),
    "K0S": ((r"$\mathrm{K}^0$", r"$\bar{\mathrm{K}}^0$"), "K0"),
}


def kpw_multiplicity(kind, e_p):
    """The integral runs from m_K to E_p, as that of pp_kaon_moments does. The
    K0_S is half the K0 and the anti-K0."""
    rows, mass = KPW_SPECIES[kind]
    n_ = [koers_n(row, MASS[mass]) for row in rows]
    return float(
        sum(
            mp.quad(lambda e_: f_(e_, e_p), [MASS[mass], 1, 10, e_p])
            for f_ in n_
        )
    ) / len(rows)


def readme_fade():
    ct = sp.Symbol("c_t", positive=True)
    e_t = sp.Integer(
        re.search(
            r"E_p \\lt E_t\$ = (\d+) GeV",
            L.line(r"$E_p \lt E_t$ = "),
        ).group(1)
    )
    e_1 = 1000 * sp.Integer(
        re.search(r"\$E_1\$ = (\d+) TeV", L.line(FADE_TEXT)).group(1)
    )
    c_k = L.to_sympy(
        L.sides(L.part(L.display(FADE_PIN), "c_K(E_p) ="))[1],
        {"c_t": ct, "E_p": Ep, "E_t": e_t, "E_1": e_1},
    )
    return sp.lambdify((ct, Ep), c_k, "numpy"), float(e_t), float(e_1)


# Koers et al.'s Table III (columns pi+, pi-, pi0, K+, K-, K0, anti-K0). The
# README has the last five.
K_T3_ROWS = [
    r"$p_{00}$&$-0.497$&$-0.501$&$-0.456$&$-1.23$&$-1.46$&$-1.29$&$-1.50$\\",
    r"$p_{01}$&$0.0934$&$0.0934$&$0.0950$&$0.0657$&$0.101$&$0.0690$&$0.101$\\",
    r"$p_{10}$&$-0.140$&$-0.128$&$-0.142$&$-0.147$&$-0.109$&$-0.142$&$-0.118$"
    r"\\",
    r"$p_{11}$&$0.0131$&$0.0118$&$0.0135$&$0.0161$&$0.00865$&$0.0154$&"
    r"$0.0101$\\",
    r"$p_{20}$&$-0.455$&$-0.437$&$-0.457$&$-0.00411$&$-0.0577$&$-0.00717$&"
    r"$-0.0567$\\",
    r"$p_{21}$&$0.495$&$0.494$&$0.494$&$0.493$&$0.491$&$0.493$&$0.491$\\",
    r"$p_{30}$&$-2.06$&$-0.945$&$-1.49$&$-0.989$&$-1.22$&$-1.03$&$-1.25$\\",
    r"$p_{40}$&$-0.896$&$-1.03$&$-0.981$&$-0.345$&$-0.164$&$-0.294$&$-0.169$\\",
    r"$p_{50}$&$1.11$&$0.963$&$1.01$&$0.777$&$1.04$&$0.839$&$1.05$\\",
    r"$p_{60}$&$0.791$&$0.598$&$0.723$&$-0.235$&$-0.279$&$-0.272$&$-0.272$\\",
    r"$p_{70}$&$37.7$&$15.3$&$22.1$&$42.7$&$18.6$&$33.8$&$21.2$\\",
    r"$p_{80}$&$7.69$&$7.23$&$8.53$&$12.0$&$4.23$&$10.1$&$4.07$\\",
]
ISR = r"\cite{albrow2,albrow3,albrow4,albrow5,capi,alper,guettler}"
# Anticic et al.'s Table 11: ref., sqrt(s) [GeV], F(0) [mb] and <n> of K+, K-,
# K0_S. A value in (...) is derived.
NA49_T11 = [
    r"\cite{louttit}&2.9&&&&0.00462&&0.00082\\",
    r"\cite{hogan,reed}&2.9&0.042&&&0.00481&&\\",
    r"\cite{alex}&3.45&&&&0.00802&&0.00294\\",
    r"\cite{eisner}&3.59&&&&&&0.00670\\",
    r"\cite{fire}&4.04&&&&0.01760&0.00080&0.00719\\",
    r"\cite{blobel}&4.9&&&0.120&&&0.0190\\",
    r"\cite{fesef}&4.9&&&&0.0473&0.00747&0.0198\\",
    r"\cite{boggild}&6.1&&&0.185&&&0.0420\\",
    r"\cite{blobel}&6.8&&&0.206&&&0.0410\\",
    r"\cite{fesef}&6.8&&&&0.0999&0.0330&0.0493\\",
    r"\cite{allaby1}&6.84&0.440&0.120&(0.280)&0.107&0.0262&(0.0666)\\",
    r"\cite{bogo}&7.8&&&0.300&&&0.0636\\",
    r"\cite{abramov}&11.5&0.549&0.322&(0.435)&&&\\",
    r"\cite{ammosov}&11.5&&&0.375&&&0.109\\",
    r"\cite{alston}&13.8&&&&&&0.121\\",
    r"\cite{chapman}&13.9&&&0.505&&&0.146\\",
    r"\cite{brick}&16.7&&&0.490&&&0.158\\",
    r"NA49&17.2&0.672&0.477&(0.575)&0.227&0.130&(0.179)\\",
    r"\cite{jaeger2}&19.7&&&0.590&&&0.181\\",
    ISR + r"&23.0&0.718&0.547&(0.633)&0.273&0.171&(0.222)\\",
    r"\cite{sheng}&23.8&&&0.670&&&0.224\\",
    r"\cite{lopinto}&23.8&&&&&&0.212\\",
    r"\cite{bailly}&25.7&&&0.670&&&0.262\\",
    r"\cite{kass}&27.4&&&&&&0.200\\",
    r"\cite{kichimi}&27.6&&&0.680&&&0.232\\",
    ISR + r"&31.0&0.767&0.614&(0.691)&0.327&0.220&(0.274)\\",
    ISR + r"&45.0&0.861&0.714&(0.788)&0.409&0.290&(0.350)\\",
    ISR + r"&52.0&0.907&0.766&(0.837)&0.448&0.328&(0.388)\\",
    ISR + r"&63.0&0.959&0.811&(0.885)&0.493&0.363&(0.428)\\",
    ISR + r"&200.0&1.361&1.192&(1.277)&0.819&0.651&(0.735)\\",
    r"\cite{ansorge1}&200.0&&&1.680&&&0.700\\",
    r"\cite{ansorge1}&546.0&&&2.306&&&1.000\\",
]
SPECIES = {
    r"$\mathrm{K}^+$": "K+",
    r"$\mathrm{K}^-$": "K-",
    r"$\mathrm{K}^0$": "K0",
    r"$\bar{\mathrm{K}}^0$": "K0b",
    r"$\pi^0$": "pi0",
}
CHANNELS = {
    r"$\mathrm{pp} \to \mathrm{p}\Lambda\mathrm{K}^+$": ("p", "Lambda", "K+"),
    r"$\mathrm{pp} \to \mathrm{ppK}^+\mathrm{K}^-$": ("p", "p", "K+", "K-"),
    r"$\mathrm{pp} \to \mathrm{p}\Sigma^+\mathrm{K}^0$": ("p", "Sigma+", "K0"),
}
FIT_TABLE = (
    r"| Kaon | $A$ | $a$ | $b$ | $C$ | $d$ | $\sqrt{s_\mathrm{th}}$ "
    r"[GeV] | Threshold channel |"
)


def fit_kind(label):
    label = braced(label)
    return (
        "K0S"
        if label.startswith(r"$\mathrm{K}^0_\mathrm{S}$")
        else SPECIES[label]
    )


def fields(row):
    return [v.strip() for v in row.rstrip(" \\").split("&")]


def na49_table():
    out = []
    for row in NA49_T11:
        c = fields(row)
        n = {
            k: float(v)
            for k, v in zip(("K+", "K-", "K0S"), c[5:])
            if v and not v.startswith("(")
        }
        out.append((c[0], float(c[1]), n))
    return out


def readme_params():
    line = L.line(r"with $\epsilon_3 = 10^{p_2+p_4}$")
    spans = re.findall(
        r"\$([^$]+?) = ([^$]+?)\$", line.split(r", and $n = 0$")[0]
    )
    return {lhs: L.to_sympy(rhs, TOK_K) for lhs, rhs in spans}


def readme_table3():
    head = L.line(r"| | $p_{00}$ | $p_{01}$ |")
    rows = {
        braced(cells[0]): [sp.Rational(v.replace("−", "-")) for v in cells[1:]]
        for cells in L.table(head)
    }
    return re.findall(r"\$(p_\{\d\d\})\$", head), rows


T3_LABEL = {
    r"$K^+$": r"$\mathrm{K}^+$",
    r"$K^-$": r"$\mathrm{K}^-$",
    r"$K^0$": r"$\mathrm{K}^0$",
    r"$\overline{K^0}$": r"$\bar{\mathrm{K}}^0$",
    r"$\pi^0$": r"$\pi^0$",
}


def koers_table3():
    heads = [h.replace(" ", "") for h in K_T3.split("&")[1:]]
    rows = [fields(row) for row in K_T3_ROWS]
    return [row[0].strip("$") for row in rows], {
        T3_LABEL[h]: [sp.Rational(row[i].strip("$")) for row in rows]
        for i, h in enumerate(heads, start=1)
        if h in T3_LABEL
    }


def readme_ct():
    times = re.search(
        r"The fit's \$\\mathrm\{K\}\^\+\$ are ([\d.]+) times theirs, its "
        r"\$\\mathrm\{K\}\^-\$ ([\d.]+) times and its neutral kaons "
        r"([\d.]+) times\.",
        braced(L.line(FADE_TEXT)),
    ).groups()
    _, e_t, _ = readme_fade()
    s_t = L.to_sympy(
        L.sides(L.part(L.display(DELTA_PIN), "s ="))[1], {"E_p": Ep, "m_p": m}
    ).subs({Ep: e_t, m: MASS["p"]})
    fit, f = readme_fit(), f_numeric()
    c_t = [
        float(f(*fit[k][:5], float(s_t), fit[k][5] ** 2))
        / kpw_multiplicity(k, e_t)
        for k in ("K+", "K-", "K0S")
    ]
    return c_t, list(times)


def fit_points():
    top = float(
        re.search(
            r"\$\\sqrt\{s\} \\le\$ (\d+) GeV", L.line(r"$\sqrt{s} \le$ ")
        ).group(1)
    )
    return {
        k: [
            (rs, n[k])
            for ref, rs, n in na49_table()
            if k in n
            and rs <= top
            and not (ref == r"\cite{fesef}" and k != "K0S")
        ]
        for k in ("K+", "K-", "K0S")
    }


def readme_f():
    syms = sp.symbols("A a b C d s s_th", positive=True)
    tokens = dict(zip(("A", "a", "b", "C", "d", "s", r"s_{\rm th}"), syms))
    return L.to_sympy(
        L.sides(L.part(L.display(DELTA_PIN), "f(s) ="))[1], tokens
    ), syms


def readme_fit():
    return {
        fit_kind(cells[0]): tuple(
            0.0 if v == "—" else float(v) for v in cells[1:7]
        )
        for cells in L.table(FIT_TABLE)
    }


def f_numeric():
    expr, syms = readme_f()
    return sp.lambdify(syms, expr, "numpy")


def fit_kind_params(kind, rth, f):
    """rth must be the unrounded threshold of the channel. For K- and K0S,
    C = 0 makes the fit a linear problem in ln A, a and b. For the K+, f is
    not linear in its parameters, so the fit takes the best of a grid of
    starts."""
    pts = fit_points()[kind]
    s_ = np.array([rs**2 for rs, _ in pts])
    y = np.log([v for _, v in pts])
    if kind != "K+":
        sol = np.linalg.lstsq(
            np.stack(
                [
                    np.ones_like(s_),
                    np.log(1 - rth**2 / s_),
                    np.log(s_ / rth**2),
                ],
                axis=1,
            ),
            y,
            rcond=None,
        )[0]
        return (math.exp(sol[0]), sol[1], sol[2])
    best = None
    for start in itertools.product(
        (0.05, 0.1, 0.2),
        (2.0, 4.0, 6.0),
        (0.25,),
        (0.1, 0.5, 1.0),
        (2.0, 5.0, 8.0),
    ):
        r = least_squares(
            lambda p: np.log(f(*p, s_, rth**2)) - y,
            start,
            bounds=([1e-6, 0, -2, 0, 0], [10, 20, 3, 100, 40]),
            xtol=1e-15,
            ftol=1e-15,
            gtol=1e-15,
        )
        best = r if best is None or r.cost < best.cost else best
    return tuple(best.x)


# Fesefeldt et al. (1979), the scan. p. 323: the four reactions with a kaon
# and an antikaon, pp -> K0 anti-K0 X (13), K+ anti-K0 X (14), K0 K- X (15)
# and K+ K- X (16). The character recognition reads each arrow as "+" and
# K0 anti-K0 as "K°Ko". p. 324: the two assumptions that give the cross
# section of reaction (16), which they did not measure.
FESEFELDT_REACTIONS = (
    "pp + K°KoX , pp + K+K'X , pp + K'K-X , pp+K+K-X. (13) (14) (15) (16)"
)
FESEFELDT_WORDS = (
    (
        "assumes equal production cross sections for the two "
        "charge-conjugated states of the"
    ),
    "assume equal cross sections for reactions (13) and (16)",
)


@derivation("pp.fit")
def check_pp_fit():
    """The README's multiplicity fit is least squares in ln n of its f(s) to
    NA49's Table 11, at the thresholds of the channels. The check reads from
    the scan of Fesefeldt et al. how they derived the K+- points that the fit
    leaves out. They derived these points from their cross sections for
    channels with two strange particles. In this derivation, they set the
    unmeasured cross section of pp -> K+ K- X equal to that of
    pp -> K0 anti-K0 X, where X is anything else. They got the latter from
    their K0_S K0_S events. For this, they assumed equal cross sections for
    the two charge-conjugation states of K0 anti-K0 (their p. 324)."""
    out = [
        in_source("NA49's Table 11 as transcribed", NA49, "".join(NA49_T11)),
        in_pdf(
            "the scan of Fesefeldt et al. numbers pp -> K0 anti-K0 X and "
            "pp -> K+ K- X as its reactions (13) and (16) (p. 323)",
            FESEFELDT_FILE,
            323,
            FESEFELDT_REACTIONS,
            first=FESEFELDT_FIRST,
        ),
        in_pdf(
            "the scan's words on the equal cross sections of these two "
            "reactions and of the two states of K0 anti-K0 (p. 324)",
            FESEFELDT_FILE,
            324,
            *FESEFELDT_WORDS,
            first=FESEFELDT_FIRST,
        ),
    ]
    kinds = {"K+": ("K+",), "K-": ("K-",), "K0S": ("K0", "K0b")}
    f = f_numeric()
    for cells in L.table(FIT_TABLE):
        kind, final = fit_kind(cells[0]), CHANNELS[braced(cells[7])]
        rth = sum(MASS[q] for q in final)
        # The lowest channel that makes the kaon has two baryons and one kaon,
        # or two nucleons and a kaon pair, because pions add mass.
        cands = [
            c
            for c in (
                final_states(2, NUCLEON, ("Lambda",) + SIGMA, KAON)
                + final_states(2, NUCLEON, NUCLEON, KAON, ANTIKAON)
            )
            if any(k in c for k in kinds[kind])
            and sum(STRANGENESS.get(q, 0) for q in c) == 0
        ]
        lowest = min(cands, key=lambda c: sum(MASS[q] for q in c))
        got = fit_kind_params(kind, rth, f)
        printed = cells[1:6] if kind == "K+" else cells[1:4]
        out += [
            Result(
                f"{kind}: sqrt(s_th) = {cells[6]} GeV is {'+'.join(final)}, "
                "the lowest channel that makes it",
                rounds_to(rth, cells[6])
                and sum(CHARGE[q] for q in final) == 2
                and sorted(lowest) == sorted(final),
                f"{rth:.5f} GeV",
            ),
            Result(
                f"{kind}: {'A, a, b, C, d' if kind == 'K+' else 'A, a, b'} "
                f"= {', '.join(printed)} (least squares in ln n, "
                f"{len(fit_points()[kind])} points)"
                + ("" if kind == "K+" else f"; C = {cells[4]}, d {cells[5]}"),
                all(rounds_to(g, c_) for g, c_ in zip(got, printed))
                and (kind == "K+" or (cells[4], cells[5]) == ("0", "—")),
                ", ".join(f"{g:.6g}" for g in got),
            ),
        ]
    return out + kplus_term_results()


KPLUS_TERM = r"Only the $\mathrm K^+$ has the second term."
WORDS = {
    "two": 2,
    "three": 3,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
}


def kplus_term_results():
    """The function recomputes the page's paragraph on the second term of the
    K+. The term follows the two points at sqrt(s) = 2.9 GeV. The first term
    alone, fitted to the other points, lies below them. Near threshold,
    1 - s_th/s is proportional to Q = sqrt(s) - sqrt(s_th), so the term grows
    as Q^2. The nonrelativistic phase space of three particles grows the same
    way. Their kinetic energy is quadratic in the momenta, and the measure of
    two free momenta is six-dimensional."""
    text, num = braced(L.line(KPLUS_TERM)), r"([\d.]+)"
    n_two, rs_left, above = re.search(
        r"It follows the (\w+) \$\\mathrm\{K\}\^\+\$ points at \$\\sqrt\{s\}\$ "
        rf"= {num} GeV, {num} GeV above the threshold",
        text,
    ).groups()
    below = re.search(
        r"Without it, the first term, fitted to the other (\w+) points, "
        rf"lies {num} and {num} times below them",
        text,
    ).groups()
    rs_cut, share = re.search(
        rf"from \$\\sqrt\{{s\}}\$ = {num} GeV on, "
        rf"it is less than (\d+)% of the fit",
        text,
    ).groups()
    n_all, lo, hi = re.search(
        r"The (\w+) \$\\mathrm\{K\}\^\+\$ points lie at "
        rf"{num} to {num} times the fit",
        text,
    ).groups()
    A, a, b, C, d, rs_th = readme_fit()["K+"]
    rth = sum(MASS[q] for q in ("p", "Lambda", "K+"))
    f = f_numeric()
    pts = fit_points()["K+"]
    near = [p_ for p_ in pts if p_[0] == float(rs_left)]
    rest = [p_ for p_ in pts if p_ not in near]
    s_ = np.array([rs**2 for rs, _ in rest])
    sol = np.linalg.lstsq(
        np.stack(
            [np.ones_like(s_), np.log(1 - rth**2 / s_), np.log(s_ / rth**2)],
            axis=1,
        ),
        np.log([v for _, v in rest]),
        rcond=None,
    )[0]
    first = lambda rs: (
        math.exp(sol[0])
        * (1 - rth**2 / rs**2) ** sol[1]
        * (rs**2 / rth**2) ** sol[2]
    )
    off = sorted(v / first(rs) for rs, v in near)
    Q, St = sp.symbols("Q s_th", positive=True)
    xq = 1 - St / (sp.sqrt(St) + Q) ** 2
    lead = sp.limit(xq / Q, Q, 0)
    lam = sp.Symbol("lambda", positive=True)
    p1, p2 = sp.symbols("p1:4", real=True), sp.symbols("q1:4", real=True)
    m1, m2, m3 = sp.symbols("m1:4", positive=True)
    T = (
        sum(c**2 for c in p1) / (2 * m1)
        + sum(c**2 for c in p2) / (2 * m2)
        + sum((c1 + c2) ** 2 for c1, c2 in zip(p1, p2)) / (2 * m3)
    )
    homogeneous = sp.simplify(
        T.subs({c: lam * c for c in p1 + p2}, simultaneous=True) - lam**2 * T
    )
    # The phase space is d^6p delta(Q - T(p)). With p = sqrt(Q) u,
    # d^6p = Q^(6/2) d^6u and delta(Q (1 - T(u))) = delta(1 - T(u))/Q.
    power = sp.Rational(len(p1 + p2), 2) - 1
    tail = lambda rs: (
        C
        * (1 - rs_th**2 / rs**2) ** 2
        * (rs_th**2 / rs**2) ** d
        / f(A, a, b, C, d, rs**2, rs_th**2)
    )
    grid = np.linspace(rs_th + 1e-6, 1e3, 400000)
    shares = tail(grid)
    first_below = grid[np.argmax(shares < float(share) / 100)]
    after = shares[grid >= first_below]
    ratios = [v / f(A, a, b, C, d, rs**2, rs_th**2) for rs, v in pts]
    return [
        Result(
            f"the second term follows the {n_two} K+ points at sqrt(s) = "
            f"{rs_left} GeV, {above} GeV above the threshold",
            WORDS[n_two] == len(near) == 2
            and rounds_to(float(rs_left) - rth, above),
            f"{[rs for rs, _ in near]}, {float(rs_left) - rth:.4f} GeV",
        ),
        Result(
            f"the first term alone, fitted to the other {below[0]} points, "
            f"lies {below[1]} and {below[2]} times below them",
            WORDS[below[0]] == len(rest)
            and all(rounds_to(o, b_) for o, b_ in zip(off, below[1:])),
            ", ".join(f"{o:.3f}" for o in off),
        ),
        exact(
            "near threshold 1 - s_th/s = 2Q/sqrt(s_th) + O(Q^2): "
            "proportional to Q, the term to Q^2",
            lead - 2 / sp.sqrt(St),
        ),
        exact(
            "three free particles: their kinetic energy is quadratic in the "
            "momenta, T(lambda p) = lambda^2 T(p)",
            homogeneous,
        ),
        exact(
            "so their phase space d^6p delta(Q - T) grows as "
            "Q^((6/2) - 1) = Q^2",
            power - 2,
        ),
        Result(
            f"from sqrt(s) = {rs_cut} GeV on, the second term is less than "
            f"{share} % of the fit (the table's)",
            rounds_to(first_below, rs_cut)
            and bool(np.all(after < float(share) / 100)),
            f"from {first_below:.3f} GeV; at 63 GeV {tail(63.0):.1e}",
        ),
        Result(
            f"the {n_all} K+ points lie at {lo} to {hi} times the fit",
            WORDS[n_all] == len(pts)
            and all(r == r for r in ratios)
            and rounds_to(min(ratios), lo)
            and rounds_to(max(ratios), hi),
            f"{len(pts)} points, {min(ratios):.3f}-{max(ratios):.3f}",
        ),
    ]
