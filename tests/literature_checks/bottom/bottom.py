"""Derivation checks of the bottom-hadron page,
tests/literature_checks/bottom/README.md, against its sources:
  - Bhattacharya et al. (2016, arXiv:1607.00193): the fragmentation function
    (eq. A.3 and Table 5, TeX source) and the NLO cross section of b b-bar
    pairs (Fig. 3, left: the vertices of the curve in the figure's PDF, as
    tools/charm_pp_extract.py reads them into
    tests/support/measured/charm_pp.py).
  - Kniehl, Kramer, Schienbein & Spiesberger (2008, arXiv:0705.4392), eq. 2
    and Table I: the fit that this fragmentation function comes from (TeX
    source).
  - Frixione, Mangano, Nason & Ridolfi (1998, arXiv:hep-ph/9702287), Table 2:
    the NLO cross section at sqrt(s) = 39.2 GeV (TeX source).
  - Klinger et al. (2024, arXiv:2312.13371), eq. A7: the synchrotron loss
    of a charged particle (TeX source).
  - Kafexhiu et al. (2014, arXiv:1406.7369), eq. 1: the inelastic cross
    section of pp collisions (TeX source).
  - PDG 2026, summary tables of the bottom mesons, the bottom, strange
    mesons and the bottom baryons, PDFs without TeX. This module holds their
    values in the notation of the tables, with their pages. The checks read
    each value from its row on its page of the PDF.
  - The charm page, tests/literature_checks/charm/README.md: the source, the
    closed form of the quarks and the sums on the grid, which the bottom
    page gives in the form of the bottom hadrons.
The code's masses, fractions, cross-section table and rates come from
src/am3_mojo/utils/constants.mojo, physics/proton_proton/bottom.mojo and
physics/decay/bottom.mojo. Three constants of the charm quarks come from
physics/proton_proton/charm.mojo. The checks compare them with the page's
numbers.

Run from the repository root:
  .venv/bin/python tests/literature_checks/common/run.py bottom
"""

import decimal, re

import mpmath as mp
import sympy as sp

import latex
import mojo_constants
from verify import (
    Entry,
    Result,
    derivation,
    exact,
    in_pdf,
    in_source,
    rounds_to,
)

PAGE = "bottom"
L = latex.page(PAGE)
C = dict(file=PAGE)
BERSS16 = "arXiv-1607.00193v2.tar.gz"
KKSS08 = "arXiv-0705.4392v2.tar.gz"
FMNR98_TAR = "arXiv-hep-ph9702287v2.tar.gz"
AM3 = "arXiv-2312.13371v2.tar.gz"  # Klinger et al. 2024
KAF14 = "arXiv-1406.7369v2.tar.gz"  # Kafexhiu et al. 2014
CHARM = "charm"
PDG_STEM = "PDG-2026_summary-table"
PDG_TABLES = (
    "_bottom-mesons.pdf",
    "_bottom-strange-mesons.pdf",
    "_bottom-baryons.pdf",
)
MESONS_FILE, STRANGE_FILE, BARYONS_FILE = (PDG_STEM + t for t in PDG_TABLES)
PDG_B = "PDF " + PDG_STEM + ", ".join(PDG_TABLES)

MIXING_PIN = r"Its probability is $\chi_d$ = "
RATES_PIN = r"B_0 = 1 - n_{\mathrm{D}^\pm} - n_{\mathrm{D}^0} - n_{\Lambda_c}"
G_PIN = r"g_b(x) = A_b\thinspace P_b(x)"
SOURCE_PIN = r"Q_B(E) = c\thinspace n_H\int \frac{dE_p}{E_p}"
GRID_PIN = r"E_iQ_B(E_i) \approx n_H\Delta\sum_j K_{ij}"
COOLING_PIN = (
    r"-\dot\gamma_\mathrm{syn} = \frac{4}{3}\thinspace\frac{\sigma_T c}{mc^2}"
)
AT_ONCE_PIN = r"t_\mathrm{syn} = \frac{\gamma}{-\dot\gamma_\mathrm{syn}}"

# common/inventory.py reads the equations of this module from this list.
INVENTORY = [
    Entry(
        "bt.cooling",
        COOLING_PIN,
        "transcribed",
        "Klinger et al. 2024, eq. (A7); the Thomson cross section of a "
        "particle of mass m is the electron's times (m_e/m)^2",
        "TeX " + AM3,
        **C,
    ),
    Entry(
        "bt.at_once",
        AT_ONCE_PIN,
        "derived",
        "the synchrotron loss time of bt.cooling against the decay time "
        "gamma tau; PDG 2026, B+- mean life",
        PDG_B,
        **C,
    ),
    Entry(
        "bt.source",
        SOURCE_PIN,
        "model",
        "the source of the charm hadrons (charm page, cpp.source), for all "
        "species together and with one hadron per quark (bottom.mojo "
        "PPBottom.sources)",
        **C,
    ),
    Entry(
        "bt.g",
        G_PIN,
        "model",
        "the closed form of the charm quarks (charm page, cpp.g) with the "
        "transverse mass and the exponent of bt.shape (bottom.mojo "
        "pp_bottom_shape, charm.mojo pp_quark_shape)",
        **C,
    ),
    Entry(
        "bt.shape",
        r"m_{T,b} = \frac{m_b}{m_c}\thinspace m_T",
        "model",
        "am3_mojo: the closed form of the charm quarks with a scaled "
        "transverse mass and one exponent fitted to the neutrino ratios of "
        "Bhattacharya et al. 2016, Fig. 17 (left)",
        "TeX " + BERSS16,
        **C,
    ),
    Entry(
        "bt.frag",
        r"D(z) = N z^\alpha(1-z)^\beta",
        "transcribed",
        "Bhattacharya et al. 2016, eq. (A.3) and Table 5; normalized to one "
        "hadron per quark",
        "TeX " + BERSS16,
        **C,
    ),
    Entry(
        "bt.fractions",
        r"| Fraction $f_h$ in am3_mojo | 0.3609 |",
        "transcribed",
        "PDG 2026, Bottom Mesons Summary Table, p. 56: the production "
        "fractions in pp collisions, renormalized; the masses of the "
        "summary tables",
        PDG_B,
        **C,
    ),
    Entry(
        "bt.sigma_table",
        r"| $\sigma_{b\bar b}$ [μb] | 0.768 |",
        "transcribed",
        "Bhattacharya et al. 2016, Fig. 3 (left): the central curve of the "
        "free proton target, read from the figure's PDF",
        "TeX " + BERSS16,
        **C,
    ),
    Entry(
        "bt.continuation",
        r"Up to $10^{11}$ GeV, the slope of the last decade continues.",
        "model",
        "am3_mojo extension, as for the charm pairs",
        **C,
    ),
    Entry(
        "bt.threshold",
        r"\sigma_{b\bar b} = \sigma_4\left(\frac{s}{s_4}\right)^{q}",
        "model",
        "am3_mojo: a threshold form below the published curve; threshold "
        "pp -> p Lambda_b0 B+",
        **C,
    ),
    Entry(
        "bt.exponents",
        r"q = \kappa - a\thinspace\frac{u_4}{1 - u_4}",
        "derived",
        "the slope of bt.threshold at 1e4 GeV and its value at "
        "sqrt(s) = 39.2 GeV; Frixione et al. 1998, Table 2 (m_b = 4.5 GeV, "
        "MRSA')",
        "TeX " + FMNR98_TAR,
        **C,
    ),
    Entry(
        "bt.delta",
        r"Below the transition energy $E_t = 10^4$ GeV, a "
        r"$\delta$-functional approximation applies",
        "model",
        "the delta-functional approximation of the charm page (cpp.delta)",
        **C,
    ),
    Entry(
        "bt.kernel",
        GRID_PIN,
        "derived",
        "the source of bt.source per unit ln E and ln z, and the rectangle "
        "rules of the charm page (cpp.kernel) on the grid (bottom.mojo "
        "pp_bottom_init_work, PPBottom.sources)",
        **C,
    ),
    Entry(
        "bt.loss",
        r"\sigma\kappa_B = 2\int_0^1 x\thinspace d\sigma_B",
        "model",
        "am3_mojo (energy bookkeeping, as for the charm hadrons)",
        **C,
    ),
    Entry(
        "bd.source",
        r"E_iQ_X(E_i) = \Delta\sum_j T_{B\to X}",
        "model",
        "the decay sum of the charm page for hadrons that decay at once, "
        "with the mean over the species and the CP conjugates (decay/"
        "bottom.mojo bottom_decay_tables, BottomDecay.Calc_BtoX)",
        **C,
    ),
    Entry(
        "bd.mixing",
        MIXING_PIN,
        "transcribed",
        "PDG 2026, Bottom Mesons Summary Table, p. 28, and Bottom, Strange "
        "Mesons Summary Table, p. 1: the mixing probabilities of the B0 and "
        "the B0_s (decay/injected.mojo InjectedDecays)",
        PDG_B,
        **C,
    ),
    Entry(
        "bd.inputs",
        r"| Rate | Symbol | Value | Page |",
        "transcribed",
        "PDG 2026, Bottom Mesons Summary Table, B+-/B0 admixture, pp. 51-53",
        PDG_B,
        **C,
    ),
    Entry(
        "bd.rates",
        RATES_PIN,
        "derived",
        "the modes of the model add up to one, and the B+ and B0 together "
        "make the measured D+- and D0 (decay/bottom.mojo "
        "bottom_decay_modes)",
        **C,
    ),
    Entry(
        "bd.yields",
        r"| Per decay | am3_mojo |",
        "model",
        "the products of the model against PDG 2026's inclusive rates",
        PDG_B,
        **C,
    ),
]
ALSO = {
    "bt.at_once": (r"(EB)^2 = \frac{6\pi\thinspace(mc^2)^5}",),
    "bt.source": (r"x\frac{d\sigma_B}{dx} = \sigma_{b\bar b}\int_x^1",),
    "bt.g": (
        r"P_b(u) = \frac{(1-u)^{n_b}}{1 + u/x_0}",
        r"x_b = \frac{m_{T,b}}{\sqrt{s}}",
        r"\int_{x_b^2}^1 g_b(x)\thinspace\frac{dx}{x} = 1",
    ),
    "bt.kernel": (r"K_{ij} = c\thinspace\sigma_{b\bar b}\thinspace d\sum_l",),
    "bt.shape": (r"n_b = n + \delta_n",),
    "bt.frag": (
        r"\int_0^1 D(z)\thinspace dz = 1",
        r"\langle z\rangle = \frac{\alpha + 1}{\alpha + \beta + 2}",
    ),
    "bt.threshold": (
        r"\sqrt{s_{\rm th}} = m_p + m_{\Lambda_b} + m_{\mathrm{B}^+}",
    ),
    "bt.exponents": (
        r"a = \frac{\ln(\sigma_1/\sigma_4) - \kappa\ln(s_1/s_4)}",
        r"u_4 = \frac{s_{\rm th}}{s_4}",
    ),
    "bd.source": (r"T_{B\to X}(x) = \sum_h f_h",),
    "bd.rates": (
        r"B_\pi = 1 - 2B_\ell - B_\tau - B_{\mathrm D_s} - n_{\Lambda_c} - B_0",
        r"s_0 = \frac{2n_{\mathrm{D}^0}}{n_{\mathrm{D}^\pm} + n_{\mathrm{D}^0}}"
        r" - 1",
    ),
}

# ------------------------------------------------------ the transcriptions
# Bhattacharya et al. 2016, eq. (A.3) and the rows of Table 5 (Particle, N,
# B_b, alpha, beta)
BERSS16_FRAG = r"D_b(z) = N z^\alpha (1-z)^\beta"
# Kniehl et al. 2008, eq. (2) and the row of the power ansatz in Table I
KKSS08_FRAG = r"D(x,\mu_0^2)=Nx^\alpha(1-x)^\beta."
KKSS08_TABLE1 = "4684.1  & 16.87    & 2.628    & -- & 1.495"
BERSS16_TABLE5 = (
    r"$B^0$ & 3991 &0.337 &  16.87 & 2.63 \\",
    r"$B^+$ & 3991  &0.337 &  16.87 & 2.63 \\",
    r"$B_s^+$ & 1066 & 0.090 & 16.87 & 2.63 \\",
    r"$\Lambda_b$ & 2795 &0.236 & 16.87 & 2.63 \\",
)
TABLE5 = tuple(
    tuple(c.strip() for c in row.split("&")[1:3]) for row in BERSS16_TABLE5
)
# Bhattacharya et al. 2016, Section 2: the quark masses. Table 6:
# the paper's decays of the bottom hadrons to neutrinos are the direct ones.
BERSS16_MASSES = (
    r"value of $m_b=4.5$ GeV",
    r"the running charm quark mass of $m_c=1.27$ GeV",
)
BERSS16_TABLE6 = (
    r"$B^0\to \nu_\ell$ & 0.10& 2.0 & 455.7\\",
    r"$B^+ \to \nu_\ell$ & 0.11 & 2.0 & 491.1\\",
    r"\label{table:hbranching}",
)
# Bhattacharya et al. 2016, the captions of Fig. 3 (the curve of
# bt.sigma_table) and of Fig. 17 (the ratios of bt.shape)
BERSS16_FIG3 = (
    r"PDFs for protons incident on a free proton target (dashed red",
    r"The central curves are for $(M_F,M_R)=(2.1,1.6)m_Q$",
)
BERSS16_FIG17 = (
    r"The fluxes from B hadrons have a ratio of about 2 \%,  7 (6)\% and "
    r"9 (7) \% to those from charm at $10^3$, $10^6$ and $10^8$\gev, "
    r"respectively, for nitrogen (Proton) PDF."
)
# Frixione et al. 1998, Table 2: "Total cross sections in nb for bottom
# production at HERA-B. The central values correspond to mu = m_b, upper and
# lower values to mu = m_b/2 and mu = 2 m_b respectively." This is the row
# of m_b = 4.5 GeV. The second column is MRSA'.
FMNR98_ROW = (
    r"4.5  & $ 12.9{+7.7 \atop -5.1} $ & $ 16.5{+12.8 \atop -\phantom{1}7.3} $"
)
FMNR98_SQRT_S = (
    r"production in proton--copper collisions, at $\sqrt{S}=39.2\;$GeV."
)
# sigma_1 [nb], its upper and lower scale variations and sqrt(s_1) [GeV],
# read from the two snippets above
FMNR98 = (
    re.search(
        r"\$ ([\d.]+)\{\+([\d.]+) \\atop -\\phantom\{1\}([\d.]+)\} \$$",
        FMNR98_ROW,
    ).groups()
    + re.search(r"\\sqrt\{S\}=([\d.]+)", FMNR98_SQRT_S).groups()
)
# Klinger et al. 2024, eq. (A7) (the first of its two forms) and the note on
# sigma_T before it
AM3_EQA7 = (
    r"- \dot{\gamma}_{X, \mathrm{syn}}=\dfrac{4}{3}"
    r"\frac{\sigma_\mathrm{T} c}{m_Xc^2} \frac{B^2}{8\pi} \gamma_X^{2} ="
)
AM3_NOTE = (
    r"Note that $\sigma_\mathrm{T}$ and $B_\mathrm{crit}$ depend on the "
    r"particle mass."
)
# Kafexhiu et al. 2014, eq. (1): the two brackets [mb] and the threshold
KAF14_EQ1 = (
    (
        r"\sigma_{\rm inel}=&\left[ 30.7 - 0.96\,\log\left("
        r"\frac{T_p}{T_p^{\rm th}}\right) + 0.18\,\log^2\left("
        r"\frac{T_p}{T_p^{\rm th}}\right) \right] \\"
    ),
    (
        r"\times\left[1-\left(\frac{T_p^{\rm th}}{T_p} \right)^{1.9}"
        r"\right]^3~{\rm mb}."
    ),
)
KAF14_THRESHOLD = (
    r"$T_p^{\rm th}= 2m_\pi+m_\pi^2/2m_p\approx0.2797$~GeV is the threshold "
    r"kinetic energy. $m_p$ and $m_\pi$ are the proton and $\pi^0$ masses"
)
# PDG 2026, Bottom Mesons Summary Table (a PDF without TeX). The three
# files number their pages from 1, and each page prints its number.
# p. 2, B+-: mean life (1.637 +- 0.004) x 10^-12 s. The page uses 1.637 ps.
PDG_TAU_B = "1.637e-12"
PDG_TAU_B_PAGE = 2
# The page and the code use the mean life and the masses without their
# errors. The rows of the PDF hold the errors, and a snippet with the error
# can match only its row. So the rows below hold the errors.
PDG_TAU_B_ROW = "Mean life τ B± = ({} ± 0.004) × 10−{} s"
# p. 56, production fractions in pp collisions [%]: B+, B0, B0_s, b baryons
PDG_FRACTIONS = (
    ("36.0", "0.5"),
    ("36.0", "0.5"),
    ("9.04", "0.25"),
    ("18.7", "1.1"),
)
# p. 56, the same list: B_c+, (2.7 +- 0.5) x 10^-3
PDG_BC = ("2.7", "0.5", -3)
PDG_FRACTIONS_PAGE = 56
# P. 56 of the PDF has three lists of fractions: at the Z, in p anti-p
# collisions (Tevatron) and in pp collisions (LHC). The text of the PDF has
# no bar, so the last two headings both read "at p p". Only the list of the
# LHC follows its heading directly, and only this list has the row of the
# B_c+. These are the heading and the labels of its rows.
PDG_FRACTIONS_HEAD = "Production fractions at p p"
PDG_FRACTIONS_LABELS = ("B+ atp p", "B0 atp p", "B0 s atp p", "b -baryon atp p")
PDG_BC_LABEL = "B+ c atp p"
# The masses [MeV] of the B+-, the B0, the B0_s and the Lambda_b0.
PDG_MASSES = ("5279.41", "5279.72", "5366.93", "5619.57")
# The file, the page and the row of each mass. The row of the Lambda_b0 has
# no index at its m, so its snippet goes on to the next row, which names the
# hadron.
PDG_MASS_ROWS = (
    (MESONS_FILE, 2, "Mass mB± = {} ± 0.07 MeV"),
    (MESONS_FILE, 28, "Mass mB0 = {} ± 0.08 MeV"),
    (STRANGE_FILE, 1, "Mass mB0 s = {} ± 0.10 MeV"),
    (BARYONS_FILE, 1, "Mass m = {} ± 0.16 MeV mΛ0 b − mB0 ="),
)
# The mixing probabilities of the B0 and the B0_s, with the file, the page and
# the row of each. The text of the PDF has no bar and breaks at the indices.
PDG_MIXING = (
    (
        ("0.1849", "0.0010"),
        (MESONS_FILE, 28, "B0 mixing probability) = {} ± {}"),
    ),
    (
        ("0.499313", "0.000006"),
        (STRANGE_FILE, 1, "s mixing parameter) = {} ± {}"),
    ),
)
# pp. 51-53, B+-/B0 admixture, inclusive rates [%] and their pages. The table
# prints D tau+ nu_tau as (8.4 +- 0.7) x 10^-3. The section starts on p. 50,
# and the next section starts on p. 55.
PDG_ADMIXTURE = (
    50,
    "B±/B0 ADMIXTURE CP violation",
    "The branching fraction measurements are for an admixture of B mesons "
    "at the Υ(4S).",
)
PDG_NEXT_SECTION = (55, "B±/B0/B0 s /b-baryon ADMIXTURE These measurements")
PDG_RATES = {
    "B_LNU": ("10.82", "0.15", 51),
    "D_TAU": ("0.84", "0.07", 51),
    "DST_TAU": ("1.43", "0.07", 51),
    "N_DPM": ("23.3", "1.2", 51),
    "N_D0": ("64.6", "2.0", 52),
    "N_DS": ("10.6", "0.6", 52),
    "N_LC": ("3.53", "0.34", 53),
    "N_LC_P": ("2.01", "0.31", 53),
}
# pp. 52-53, the same list, the light mesons [%] and their pages: K+-
# anything, K0 / anti-K0 anything, pi+- anything, pi0 anything
PDG_LIGHT = {
    r"$\pi^\pm$": ("358", "7", 53),
    r"$\pi^0$": ("235", "11", 53),
    r"$\mathrm{K}^\pm$": ("78.9", "2.5", 52),
    r"$\mathrm{K}^0$, $\bar{\mathrm{K}}^0$": ("64", "4", 52),
}
# The label of each row of PDG_RATES and PDG_LIGHT, as the PDF prints it
# before the value. The text of the PDF has no bar: "D0 /D0" is D0 or
# anti-D0, and "Λ− c p" is anti-Lambda_c- p. The second entry is the unit of
# the row in percent: the table prints one row in units of 10^-3.
PDG_LISTED = {
    "B_LNU": ("ℓ+ νℓ anything [a,r]", "1"),
    "D_TAU": ("D τ + ντ", "0.1"),
    "DST_TAU": ("D∗τ + ντ", "1"),
    "N_DPM": ("D± anything", "1"),
    "N_D0": ("D0 /D0 anything", "1"),
    "N_DS": ("D± s anything [n]", "1"),
    "N_LC": ("Λ+ c / Λ− c anything", "1"),
    "N_LC_P": ("Λ− c p anything", "1"),
    r"$\pi^\pm$": ("π± anything [n,y]", "1"),
    r"$\pi^0$": ("π0 anything", "1"),
    r"$\mathrm{K}^\pm$": ("K ± anything [n]", "1"),
    r"$\mathrm{K}^0$, $\bar{\mathrm{K}}^0$": ("K 0 /K 0 anything [n]", "1"),
}


def listed_rate(key):
    value, error, _ = (PDG_RATES | PDG_LIGHT)[key]
    label, unit = PDG_LISTED[key]
    value, error = (
        str(decimal.Decimal(v) / decimal.Decimal(unit)) for v in (value, error)
    )
    return f"{label} ({value} ± {error}) " + ("%" if unit == "1" else "× 10−3")


def listed_fractions():
    rows = [
        f"{label} ({value} ± {error}) % –"
        for label, (value, error) in zip(PDG_FRACTIONS_LABELS, PDG_FRACTIONS)
    ]
    value, error, power = PDG_BC
    rows.append(f"{PDG_BC_LABEL} ({value} ± {error}) × 10{power} –")
    return " ".join([PDG_FRACTIONS_HEAD, *rows])


# ------------------------------------------------------------ the code
CONST = mojo_constants.read(
    (
        "MASS_P",
        "MASS_PI",
        "MASS_PI0",
        "MASS_E",
        "MASS_B",
        "MASS_B0",
        "MASS_BS",
        "MASS_LB",
        "MASS_D",
        "TAU_D",
        "FRAG_B",
        "FRAG_B0",
        "FRAG_BS",
        "FRAG_LB",
        "MIX_B0",
        "MIX_BS",
        "SIGMA_T",
        "C_LIGHT",
        "GEV_PER_ERG",
    )
)
SRC = mojo_constants.PATH.parents[1]
PP_FILE = SRC / "physics" / "proton_proton" / "bottom.mojo"
DECAY_FILE = SRC / "physics" / "decay" / "bottom.mojo"


def comptime(path):
    out = {}
    lines = path.read_text().splitlines()
    for i, line in enumerate(lines):
        m = re.match(r"comptime (\w+)(?:: \w+)? = (.*)", line)
        if not m:
            continue
        expr, j = m.group(2).split("#")[0], i
        while expr.count("(") > expr.count(")"):
            j += 1
            expr += " " + lines[j].split("#")[0]
        try:
            out[m.group(1)] = sp.sympify(expr, locals=dict(out), rational=True)
        except sp.SympifyError, TypeError:
            pass
    return out


PP = comptime(PP_FILE)
DEC = comptime(DECAY_FILE)


def code_sigma_table():
    text = PP_FILE.read_text()
    body = re.search(
        r"var tab: Array\[Float64, 7\] = \[(.*?)\]", text, re.S
    ).group(1)
    return [sp.Rational(v) for v in re.findall(r"[\d.]+", body)]


def number(pattern, pin):
    m = re.search(pattern, L.line(pin))
    if m is None:
        raise LookupError(f"{pattern} not in the line of {pin}")
    return m.groups()


def close(value, text):
    return rounds_to(sp.Rational(mp.nstr(mp.mpf(value), 25)), text)


def f(x):
    return mp.mpf(str(sp.N(x, 40)))


# -------------------------------------------------------------- the checks
ST, ME, MX, CL, BF, GAM, EN, TAU = sp.symbols(
    "sigma_T m_e m c B gamma E tau", positive=True
)
COOL_TOK = {
    r"\sigma_T": ST,
    "m_e": ME,
    "m": MX,
    "c": CL,
    "B": BF,
    "E": EN,
    r"\gamma": GAM,
    r"\tau": TAU,
}


def readme_cooling():
    lhs, rhs = latex.sides(L.display(COOLING_PIN))
    assert lhs == r"-\dot\gamma_\mathrm{syn}", lhs
    return L.to_sympy(rhs, COOL_TOK)


@derivation("bt.cooling")
def check_cooling():
    """Eq. (A7) of Klinger et al. has the Thomson cross section of the
    particle X, which the paper also writes sigma_T. For a particle of charge
    e and mass m, it is (8 pi/3) (e^2 / (m c^2))^2, the electron's times
    (m_e/m)^2. The page writes this factor out."""
    paper = L.to_sympy(
        latex.between(AM3_EQA7, "=", "="),
        {
            r"\sigma_\mathrm{T}": ST * (ME / MX) ** 2,
            "m_X": MX,
            "c": CL,
            "B": BF,
            r"\gamma_X": GAM,
        },
    )
    return [
        in_source(
            "Klinger et al. 2024, eq. (A7) and the note on sigma_T",
            AM3,
            AM3_EQA7,
            AM3_NOTE,
        ),
        exact(
            "the page's rate = eq. (A7) with sigma_T (m_e/m)^2 for the "
            "particle's Thomson cross section",
            readme_cooling() - paper,
        ),
    ]


@derivation("bt.at_once")
def check_at_once():
    """With gamma = E / (m c^2), the rate of bt.cooling gives the page's loss
    time. The hadron decays in gamma tau. The two times are equal at the
    page's (E B)^2. The equations have Gaussian units: E in erg, B in G.
    The PDF of the summary table prints the mean life on p. 2."""
    eq = L.display(AT_ONCE_PIN)
    # The parser reads \pi before a bracket as a function.
    dot = lambda tex: tex.replace(r"\pi\thinspace(", r"\pi\cdot(")
    lhs, ratio, closed = latex.sides(L.part(eq, r"t_\mathrm{syn}"))
    assert lhs == r"t_\mathrm{syn}", lhs
    ratio = L.to_sympy(
        ratio, {r"\gamma": GAM, r"\dot\gamma_\mathrm{syn}": -readme_cooling()}
    )
    t_syn = L.to_sympy(dot(closed), COOL_TOK)
    lhs2, rhs2 = latex.sides(L.part(eq, "(EB)^2"))
    assert lhs2 == "(EB)^2", lhs2
    eb2 = L.to_sympy(dot(rhs2), COOL_TOK)
    gamma = EN / (MX * CL**2)
    erg = lambda gev: f(gev) / f(CONST["GEV_PER_ERG"])

    def product(mass, tau):
        value = eb2.subs(
            {
                MX: erg(mass) / f(CONST["C_LIGHT"]) ** 2,
                ME: erg(CONST["MASS_E"]) / f(CONST["C_LIGHT"]) ** 2,
                CL: f(CONST["C_LIGHT"]),
                ST: f(CONST["SIGMA_T"]),
                TAU: mp.mpf(tau),
            }
        )
        return mp.sqrt(f(value)) * f(CONST["GEV_PER_ERG"]) * mp.mpf("1e9")

    (life,) = number(
        r"lives \$([\d.]+) \\times 10\^\{-12\}\$ s at rest", "$ s at rest"
    )
    (quoted,) = number(
        r"exceeds \$([\d.]+ \\times 10\^\{\d+\})\$ eV G", "exceeds $"
    )
    b = product(CONST["MASS_B"], PDG_TAU_B)
    d = product(CONST["MASS_D"], f(CONST["TAU_D"]))
    return [
        exact(
            "t_syn = gamma / (-d gamma/dt) with gamma = E / (m c^2)",
            ratio.subs(GAM, gamma) - t_syn,
        ),
        exact(
            "t_syn = gamma tau at the page's (E B)^2",
            (t_syn - gamma * TAU).subs(EN, sp.sqrt(eb2) / BF),
        ),
        in_pdf(
            "the PDF of the summary table prints the mean life of the B+- "
            f"(p. {PDG_TAU_B_PAGE})",
            MESONS_FILE,
            PDG_TAU_B_PAGE,
            PDG_TAU_B_ROW.format(*PDG_TAU_B.split("e-")),
        ),
        Result(
            "the page's mean life of the B+- and its page are PDG 2026's",
            sp.Rational(life) * sp.Rational(10) ** -12 == sp.Rational(PDG_TAU_B)
            and f"Bottom Mesons Summary Table, p. {PDG_TAU_B_PAGE})"
            in L.line("$ s at rest"),
            f"{life} x 10^-12 s, p. {PDG_TAU_B_PAGE}",
        ),
        Result(
            "E B where the two times are equal [eV G]",
            close(b, quoted),
            f"{mp.nstr(b, 4)} (the page: {quoted})",
        ),
        Result(
            "for the D+-, the product is about ten times lower",
            9 < b / d < 12,
            f"{mp.nstr(d, 4)} eV G, a factor {mp.nstr(b / d, 3)}",
        ),
    ]


XQ, UQ, NQ, NB, X0, XB, AQ, MT, MTB, SS, DN, MBQ, MCQ, EP, MP_ = sp.symbols(
    "x u n n_b x_0 x_b A m_T m_Tb s delta_n m_b m_c E_p m_p", positive=True
)
PF = sp.Function("P")
CHARM_G_PIN = r"g(x) = A\thinspace P(x)\thinspace"
CHARM_FIT_PIN = r"\log_{10} x_0 = b_0 + b_1 l + b_2 l^2"
CHARM_PARAMS = r"with $s = 2m_p(m_p + E_p)$, $m_T$ = "
S_INLINE = r"s = 2m_p(m_p + E_p)"


def readme_g():
    eq = L.display(G_PIN)
    P = L.to_sympy(
        latex.sides(L.part(eq, "P_b(u)"))[1], {"u": UQ, "n_b": NB, "x_0": X0}
    )
    xb = L.to_sympy(
        latex.sides(L.part(eq, "x_b"))[1], {"m_{T,b}": MTB, "s": SS}
    )
    s = L.to_sympy(latex.sides(L.inline(S_INLINE))[1], {"m_p": MP_, "E_p": EP})
    return P, xb, s


def readme_shape():
    eq = L.display(r"m_{T,b} = \frac{m_b}{m_c}\thinspace m_T")
    return (
        L.to_sympy(
            latex.sides(L.part(eq, "m_{T,b}"))[1],
            {"m_b": MBQ, "m_c": MCQ, "m_T": MT},
        ),
        L.to_sympy(
            latex.sides(L.part(eq, "n_b"))[1], {"n": NQ, r"\delta_n": DN}
        ),
    )


@derivation("bt.g")
def check_g():
    """The page's g_b is the charm page's g with m_T,b for m_T and n_b for
    n."""
    eq, charm = L.display(G_PIN), L.display(CHARM_G_PIN, CHARM)
    P, xb, _ = readme_g()
    g_b = L.to_sympy(
        latex.sides(L.part(eq, "g_b(x)"))[1],
        {"A_b": AQ, "x": XQ, "x_b": XB},
        {"P_b": PF},
    )
    g_c = L.to_sympy(
        latex.sides(L.part(charm, "g(x)"))[1],
        {"A": AQ, "x": XQ, "x_c": XB},
        {"P": PF},
    )
    P_c = L.to_sympy(
        latex.sides(L.part(charm, "P(u)"))[1], {"u": UQ, "n": NQ, "x_0": X0}
    )
    x_c = L.to_sympy(latex.sides(L.part(charm, "x_c"))[1], {"m_T": MT, "s": SS})
    norm = L.part(charm, r"\int").replace("x_c", "x_b").replace("g(", "g_b(")
    return [
        exact("g_b = A_b P_b(x) P_b(x_b^2/x): the charm page's g", g_b - g_c),
        exact("P_b: the charm page's P with n_b for n", P - P_c.subs(NQ, NB)),
        exact(
            "x_b: the charm page's x_c with m_T,b for m_T",
            xb - x_c.subs(MT, MTB),
        ),
        Result(
            "the normalization and s are the charm page's",
            L.part(eq, r"\int") == norm
            and "$" + S_INLINE + "$" in L.line(CHARM_PARAMS, CHARM),
            norm + "; " + S_INLINE,
        ),
    ]


@derivation("bt.shape")
def check_shape():
    """The page's quark masses and delta_n are the code's, and the page's
    m_T,b follows from them and the charm page's m_T. The paper's caption has
    the ratios that the page quotes."""
    mb, mc, mT = MBQ, MCQ, MT
    expr, _ = readme_shape()
    line = "The quark masses are those of"
    b, c, t = number(
        r"\$m_b\$ = ([\d.]+) GeV and \$m_c\$ = ([\d.]+) GeV, so "
        r"\$m_\{T,b\}\$ = ([\d.]+) GeV",
        line,
    )
    (charm_mt,) = number(
        r"Here \$m_\{T\}\$ = ([\d.]+) GeV and \$n\$", "Here $m_{T}$ = "
    )
    (charm_page,) = re.search(
        r"\$m_T\$ = ([\d.]+) GeV", L.line(CHARM_PARAMS, CHARM)
    ).groups()
    (dn,) = number(r"The number \$\\delta_n = ([\d.]+)\$ makes", line)
    charm = comptime(PP_FILE.parent / "charm.mojo")
    value = expr.subs(
        {mb: sp.Rational(b), mc: sp.Rational(c), mT: sp.Rational(charm_mt)}
    )
    return [
        Result(
            "m_T,b",
            rounds_to(value, t),
            f"{sp.N(value, 6)} GeV (the page: {t})",
        ),
        Result(
            "the code's ratio of the quark masses, m_T and delta_n",
            PP["BPP_MASS_RATIO"] == sp.Rational(b) / sp.Rational(c)
            and charm["CPP_MT"] == sp.Rational(charm_mt)
            and PP["BPP_DN"] == sp.Rational(dn),
            f"{b}/{c}, {charm_mt} GeV, {dn}",
        ),
        Result(
            "the page's m_T is the charm page's",
            charm_mt == charm_page,
            f"{charm_page} GeV",
        ),
        in_source(
            "Bhattacharya et al. 2016: m_b = 4.5 GeV and m_c = 1.27 GeV",
            BERSS16,
            *BERSS16_MASSES,
        ),
        Result(
            "the page's quark masses are the paper's",
            f"$m_b={b}$" in BERSS16_MASSES[0]
            and f"$m_c={c}$" in BERSS16_MASSES[1],
            f"{b} GeV and {c} GeV",
        ),
        in_source(
            "Bhattacharya et al. 2016, Table 6: the direct decays of the "
            "bottom hadrons to neutrinos",
            BERSS16,
            *BERSS16_TABLE6,
        ),
        in_source(
            "Bhattacharya et al. 2016, caption of Fig. 17: the ratios",
            BERSS16,
            BERSS16_FIG17,
        ),
        Result(
            "the page quotes these ratios",
            "about 2 %, 6 % and 7 % at $10^3$, $10^6$ and $10^8$ GeV for "
            "free target protons, and about 2 %, 7 % and 9 % for nitrogen"
            in L.line("give this ratio for the atmosphere"),
            "2, 6, 7 % (proton) and 2, 7, 9 % (nitrogen)",
        ),
    ]


@derivation("bt.frag")
def check_frag():
    """D(z) = N z^alpha (1 - z)^beta with one hadron per quark has
    N = 1/B(alpha + 1, beta + 1), and its mean of z is
    B(alpha + 2, beta + 1)/B(alpha + 1, beta + 1) = (alpha + 1)/
    (alpha + beta + 2). Table 5's N times B(alpha + 1, beta + 1) is its
    fraction B_b."""
    al, be, z = sp.symbols("alpha beta z", positive=True)
    eq = L.display(r"D(z) = N z^\alpha(1-z)^\beta")
    tok = {r"\alpha": al, r"\beta": be, "z": z, "N": sp.Integer(1)}
    shape = L.to_sympy(latex.sides(L.part(eq, "D(z)"))[1], tok)
    paper = L.to_sympy(latex.sides(BERSS16_FRAG)[1], tok)
    fit = L.to_sympy(
        latex.sides(KKSS08_FRAG)[1], {**tok, "x": z, "z": sp.Integer(0)}
    )
    (b_fit,) = number(
        r"Table I of Kniehl et al\. has \$\\beta = ([\d.]+)\$",
        "Table I of Kniehl et al. has",
    )
    mean = L.to_sympy(latex.sides(L.part(eq, r"\langle z\rangle"))[1], tok)
    beta = lambda a, b: sp.gamma(a) * sp.gamma(b) / sp.gamma(a + b)
    a_page, b_page = number(
        r"with \$\\alpha = ([\d.]+)\$ and \$\\beta = ([\d.]+)\$",
        "The constant $N$",
    )
    (mean_page,) = number(
        r"\$\\langle z\\rangle\$ = ([\d.]+) is the mean", "The constant $N$"
    )
    value = mean.subs({al: sp.Rational(a_page), be: sp.Rational(b_page)})
    with mp.workdps(30):
        norm = mp.beta(mp.mpf(a_page) + 1, mp.mpf(b_page) + 1)
        table5 = [mp.mpf(n) * norm / mp.mpf(bb) - 1 for n, bb in TABLE5]
    quoted = L.line("uses these exponents for all four species")
    return [
        exact(
            "the page's D(z) is eq. (A.3) of Bhattacharya et al.",
            shape - paper,
        ),
        exact("and eq. (2) of Kniehl et al., with z for their x", shape - fit),
        exact(
            "<z> = B(alpha + 2, beta + 1)/B(alpha + 1, beta + 1)",
            sp.gammasimp(beta(al + 2, be + 1) / beta(al + 1, be + 1)) - mean,
        ),
        Result(
            "<z> for the page's exponents",
            rounds_to(value, mean_page),
            f"{sp.N(value, 6)} (the page: {mean_page})",
        ),
        in_source(
            "Bhattacharya et al. 2016, eq. (A.3) and Table 5",
            BERSS16,
            BERSS16_FRAG,
            *BERSS16_TABLE5,
        ),
        in_source(
            "Kniehl et al. 2008, eq. (2) and Table I: the same exponents",
            KKSS08,
            KKSS08_FRAG,
            KKSS08_TABLE1,
        ),
        Result(
            "the page's and the code's exponents are Table 5's",
            all(f"{a_page} & {b_page}" in row for row in BERSS16_TABLE5)
            and PP["BPP_ALPHA"] == sp.Rational(a_page)
            and PP["BPP_BETA"] == sp.Rational(b_page),
            f"alpha = {a_page}, beta = {b_page}",
        ),
        Result(
            "Kniehl et al.'s beta, as the page quotes it, rounds to Table 5's",
            f"& {a_page}    & {b_fit}    &" in KKSS08_TABLE1
            and rounds_to(sp.Rational(b_fit), b_page),
            f"{b_fit} -> {b_page}",
        ),
        Result(
            "Table 5: N B(alpha + 1, beta + 1) = B_b to 1 %",
            max(abs(t) for t in table5) < mp.mpf("0.01"),
            ", ".join(mp.nstr(t, 2) for t in table5),
        ),
        Result(
            "the page quotes Table 5's fractions",
            all(bb in quoted for _, bb in TABLE5),
            ", ".join(bb for _, bb in TABLE5),
        ),
    ]


def page_row(head):
    row = L.line(head)
    return [c.strip() for c in row.strip().strip("|").split("|")][1:]


@derivation("bt.fractions")
def check_fractions():
    """The page's fractions are PDG 2026's, divided by their sum, and they
    are the code's. The page's masses are PDG 2026's and the code's. The
    PDFs of the summary tables print the fractions and the masses on the
    pages that the page cites."""
    pdg = page_row("| Fraction of PDG 2026 |")
    ours = page_row("| Fraction $f_h$ in am3_mojo |")
    masses = page_row("| Mass [MeV] | 5279.41 |")
    total = sum(sp.Rational(v) for v, _ in PDG_FRACTIONS) / 100
    (total_page,) = number(
        r"The four fractions of PDG add up to ([\d.]+),",
        "The four fractions of PDG add up to",
    )
    code = [CONST[n] for n in ("FRAG_B", "FRAG_B0", "FRAG_BS", "FRAG_LB")]
    code_mass = [CONST[n] for n in ("MASS_B", "MASS_B0", "MASS_BS", "MASS_LB")]
    bc_value, bc_error = number(
        r"\(([\d.]+) ± ([\d.]+)\) %", "It leaves out the $\\mathrm B_c^+$"
    )
    in_percent = lambda v: sp.Rational(v) * sp.Integer(10) ** (PDG_BC[2] + 2)
    mass_pages = [page for _, page, _ in PDG_MASS_ROWS]
    return [
        in_pdf(
            "the PDF of the summary table prints the four fractions and "
            f"that of the B_c+ (p. {PDG_FRACTIONS_PAGE})",
            MESONS_FILE,
            PDG_FRACTIONS_PAGE,
            listed_fractions(),
        ),
        *(
            in_pdf(
                f"the PDF prints the mass {mass} MeV (p. {page})",
                name,
                page,
                row.format(mass),
            )
            for mass, (name, page, row) in zip(PDG_MASSES, PDG_MASS_ROWS)
        ),
        Result(
            "the page cites these pages",
            f"Bottom Mesons Summary Table, p. {PDG_FRACTIONS_PAGE}, "
            "production fractions"
            in L.line("production fractions in $\\mathrm{pp}$ collisions")
            and "(Bottom Mesons Summary Table, pp. {} and {}; Bottom, Strange "
            "Mesons Summary Table, p. {}; Bottom Baryons Summary Table, "
            "p. {})".format(*mass_pages)
            in L.line("The four fractions of PDG add up to"),
            f"p. {PDG_FRACTIONS_PAGE}; pp. "
            + ", ".join(str(p) for p in mass_pages),
        ),
        Result(
            "the page's row of PDG 2026",
            pdg == [f"({v} ± {e}) %" for v, e in PDG_FRACTIONS],
            ", ".join(pdg),
        ),
        Result(
            "their sum",
            total == sp.Rational(total_page),
            str(sp.N(total, 4)),
        ),
        Result(
            "the page's f_h = PDG's fractions over their sum = the code's",
            all(
                rounds_to(sp.Rational(v) / 100 / total, o)
                and c == sp.Rational(v) / 100 / total
                for (v, _), o, c in zip(PDG_FRACTIONS, ours, code)
            ),
            ", ".join(ours),
        ),
        Result(
            "the page's masses are PDG 2026's and the code's",
            masses == list(PDG_MASSES)
            and all(
                sp.Rational(m) == 1000 * c for m, c in zip(masses, code_mass)
            ),
            ", ".join(masses) + " MeV",
        ),
        Result(
            "the page's fraction of the B_c+ is PDG 2026's",
            sp.Rational(bc_value) == in_percent(PDG_BC[0])
            and sp.Rational(bc_error) == in_percent(PDG_BC[1]),
            f"({bc_value} ± {bc_error}) %",
        ),
    ]


def page_sigma():
    energies = [
        10 ** int(e)
        for e in re.findall(
            r"\$10\^\{?(\d+)\}?\$", L.line("| $E_p$ [GeV] | $10^4$ |")
        )
    ]
    return dict(zip(energies, page_row(r"| $\sigma_{b\bar b}$ [μb] | 0.768 |")))


@derivation("bt.sigma_table")
def check_sigma_table():
    """The page's table is the code's. From 1e5 GeV on, its values are the
    vertices of the curve in the figure's PDF. The first vertex lies on the
    lower frame edge (1 microbarn), where the figure cuts the curve. So the
    value at 1e4 GeV extends the line through the first two vertices."""
    page = page_sigma()
    code = code_sigma_table()
    data = latex.measured("charm_pp").BERSS16_FIG3_BB
    (cut,) = number(
        r"at \$([\d.]+ \\times 10\^\d+)\$ GeV\. The value", "The figure cuts"
    )
    inside = {}
    for E in list(page)[1:]:
        hit = [y for x, y in data if abs(x / E - 1) < 2e-4]
        inside[E] = hit[0] if len(hit) == 1 else None
    (x0, y0), (x1, y1) = data[0], data[1]
    slope = mp.log(y1 / y0) / mp.log(x1 / x0)
    first = y0 * (mp.mpf(10) ** 4 / x0) ** slope
    return [
        Result(
            "the page's table = the code's (pp_bottom_sigma_bb) [microbarn]",
            [sp.Rational(v) for v in page.values()] == code
            and list(page) == [10**k for k in range(4, 11)],
            ", ".join(page.values()),
        ),
        Result(
            "1e5 ... 1e10 GeV: the vertices of the curve, rounded",
            all(y is not None and close(y, page[E]) for E, y in inside.items()),
            ", ".join(f"{y:.5g}" for y in inside.values()),
        ),
        Result(
            "the first vertex: the cut at 1 microbarn",
            y0 == 1 and close(x0, cut),
            f"({x0:.5g} GeV, {y0:g} microbarn)",
        ),
        Result(
            "1e4 GeV: the first line, extended",
            close(first, page[10**4]),
            f"{mp.nstr(first, 5)} (the page: {page[10**4]})",
        ),
        in_source(
            "Bhattacharya et al. 2016, caption of Fig. 3: the free proton "
            "target and the central scales",
            BERSS16,
            *BERSS16_FIG3,
        ),
    ]


def kafexhiu():
    """Eq. (1) of Kafexhiu et al. 2014 [mb], read from its TeX. The paper's
    log is the natural one."""
    T, Tth = sp.symbols("T_p T_th", positive=True)
    tok = {r"T_p^{\rm th}": Tth, "T_p": T}
    first = latex.between(KAF14_EQ1[0], r"=&\left[", r"\right] \\")
    # The parser does not read \log^2(...).
    first = re.sub(
        r"\\log\^2\\left\((.+?)\\right\)", r"\\log\\left(\1\\right)^2", first
    )
    second = latex.between(KAF14_EQ1[1], r"\times", r"~{\rm mb}")
    return T, Tth, L.to_sympy(first, tok) * L.to_sympy(second, tok)


def threshold(m_pi):
    """The paper writes the second term of T_p^th as m_pi^2/2m_p."""
    return 2 * f(m_pi) + f(m_pi) ** 2 / (2 * f(CONST["MASS_P"]))


def sigma_inel(E):
    """This is AM3's inelastic cross section [mb]: eq. (1) of Kafexhiu et
    al. 2014 with the mass of the charged pion in the threshold, as the page
    states."""
    T, Tth, form = kafexhiu()
    return f(
        form.subs(
            {
                T: mp.mpf(E) - f(CONST["MASS_P"]),
                Tth: threshold(CONST["MASS_PI"]),
            }
        )
    )


@derivation("bt.continuation")
def check_continuation():
    """At 1e11 GeV, the last decade's slope gives sigma = sigma(1e10)^2 /
    sigma(1e9). Over AM3's inelastic cross section, it is the page's number
    of pairs per inelastic collision."""
    page = page_sigma()
    top = mp.mpf(page[10**10]) ** 2 / mp.mpf(page[10**9])
    (quoted,) = number(
        r"is ([\d.]+) pairs per inelastic collision", "pairs per inelastic"
    )
    ratio = top * mp.mpf("1e-3") / sigma_inel(mp.mpf(10) ** 11)
    return [
        Result(
            "sigma_bb / sigma_inel at 1e11 GeV",
            close(ratio, quoted),
            f"{mp.nstr(top, 6)} microbarn / "
            f"{mp.nstr(sigma_inel(mp.mpf(10) ** 11), 6)} mb = "
            f"{mp.nstr(ratio, 5)} (the page: {quoted})",
        ),
        in_source(
            "Kafexhiu et al. 2014, eq. (1) and its threshold",
            KAF14,
            *KAF14_EQ1,
            KAF14_THRESHOLD,
        ),
        Result(
            "the threshold formula with the mass of the pi0: the paper's "
            "value [GeV]",
            close(threshold(CONST["MASS_PI0"]), "0.2797"),
            mp.nstr(threshold(CONST["MASS_PI0"]), 6),
        ),
        Result(
            "the page names this cross section and the pion of its threshold",
            "eq. 1 of Kafexhiu et al. (2014), with the mass of the charged "
            "pion in its threshold" in L.line("pairs per inelastic"),
            f"T_th = {mp.nstr(threshold(CONST['MASS_PI']), 6)} GeV",
        ),
        Result(
            "the code holds the ratio above this energy (BPP_E_TOP)",
            PP["BPP_E_TOP"] == 10**11 and PP["BPP_E_FIT"] == 10**4,
            "1e11 GeV; the closed form from 1e4 GeV on",
        ),
    ]


def charm_fit(l):
    """The fit and its parameters come from the charm page (cpp.fit), with
    l = log10(E_p / 1e6 GeV). The page caps l at 5, and this function takes l
    below the cap."""
    assert l < 5, l
    fit = L.display(CHARM_FIT_PIN, CHARM)
    names = ("b_0", "b_1", "b_2", "n_0", "n_1")
    values = re.search(
        r"\$b_0 = (-?[\d.]+)\$, \$b_1 = (-?[\d.]+)\$, \$b_2 = (-?[\d.]+)\$, "
        r"\$n_0 = (-?[\d.]+)\$ and \$n_1 = (-?[\d.]+)\$\.",
        L.line(CHARM_PARAMS, CHARM),
    ).groups()
    tok = {**dict(zip(names, map(sp.Rational, values))), "l": l}
    lhs, log_x0 = latex.sides(L.part(fit, r"\log_{10} x_0"))
    assert lhs == r"\log_{10} x_0", lhs
    n = L.to_sympy(latex.sides(L.part(fit, "n ="))[1], tok)
    return mp.mpf(10) ** f(L.to_sympy(log_x0, tok)), f(n)


def mean_x(E):
    """The page normalizes g_b so that the integral of g_b dx/x is 1. So
    the mean energy fraction of an anti-quark is the integral of g_b dx over
    the integral of g_b dx/x."""
    P, xb, s = readme_g()
    mtb, nb = readme_shape()
    line = "The quark masses are those of"
    b, c = number(
        r"\$m_b\$ = ([\d.]+) GeV and \$m_c\$ = ([\d.]+) GeV, so", line
    )
    (dn,) = number(r"The number \$\\delta_n = ([\d.]+)\$ makes", line)
    (mt,) = number(
        r"Here \$m_\{T\}\$ = ([\d.]+) GeV and \$n\$", "Here $m_{T}$ = "
    )
    x0, n = charm_fit(sp.log(sp.Rational(E) / 10**6, 10))
    s = f(s.subs({MP_: CONST["MASS_P"], EP: E}))
    xb = f(
        xb.subs(
            MTB,
            mtb.subs(
                {MBQ: sp.Rational(b), MCQ: sp.Rational(c), MT: sp.Rational(mt)}
            ),
        ).subs(SS, sp.Rational(mp.nstr(s, 30)))
    )
    nb = f(nb.subs({NQ: sp.Rational(mp.nstr(n, 30)), DN: sp.Rational(dn)}))
    Pf = sp.lambdify((UQ, NB, X0), P, "mpmath")
    # At the lower limit, rounding can put x_b^2 / x above 1.
    g = lambda x: Pf(x, nb, x0) * Pf(min(xb**2 / x, mp.mpf(1)), nb, x0)
    cuts = [2 * mp.log(xb), mp.log(xb), -1, 0]
    return mp.quad(lambda y: g(mp.exp(y)) * mp.exp(y), cuts) / mp.quad(
        lambda y: g(mp.exp(y)), cuts
    )


@derivation("bt.delta")
def check_delta():
    """K_B is the mean energy of a hadron at E_t over T_p: the mean energy
    fraction of a quark times the mean share <z> of the hadron, times
    E_t / (E_t - m_p). The floor is the larger energy up to the proton energy
    where K_B T_p = gamma_cm m_B+."""
    X, Z, ET = sp.symbols("X Z E_t", positive=True)
    frag = L.display(r"D(z) = N z^\alpha(1-z)^\beta")
    a_page, b_page = number(
        r"with \$\\alpha = ([\d.]+)\$ and \$\\beta = ([\d.]+)\$",
        "The constant $N$",
    )
    mean_z = L.to_sympy(
        latex.sides(L.part(frag, r"\langle z\rangle"))[1],
        {r"\alpha": sp.Rational(a_page), r"\beta": sp.Rational(b_page)},
    )
    lhs, rhs = latex.sides(
        L.inline(r"K_B = \langle x\rangle\langle z\rangle E_t/(E_t - m_p)")
    )
    form = L.to_sympy(
        rhs,
        {
            r"\langle x\rangle": X,
            r"\langle z\rangle": Z,
            "E_t": ET,
            "m_p": MP_,
        },
    )
    s = readme_g()[2]
    gamma = L.to_sympy(
        latex.sides(L.inline(r"\gamma_{\rm cm} = (E_p + m_p)/\sqrt{s}"))[1],
        {"E_p": EP, "m_p": MP_, "s": SS},
    ).subs(SS, s)
    (k_page,) = number(
        r"The factor \$K_\{B\}\$ = ([\d.]+) is", "The factor $K_{B}$ = "
    )
    (cross_page,) = number(
        r"larger of the two energies below about (\d+) TeV", "The floor is"
    )
    with mp.workdps(30):
        x = mean_x(PP["BPP_E_FIT"])
        k = f(
            form.subs(
                {
                    X: sp.Rational(mp.nstr(x, 30)),
                    Z: mean_z,
                    ET: PP["BPP_E_FIT"],
                    MP_: CONST["MASS_P"],
                }
            )
        )
        floor = sp.lambdify(
            EP,
            gamma.subs(MP_, CONST["MASS_P"]) * CONST["MASS_B"],
            "mpmath",
        )
        cross = mp.findroot(
            lambda E: k * (E - f(CONST["MASS_P"])) - floor(E), 5000
        )
    return [
        Result(
            "the page's E_t is the code's (BPP_E_FIT)",
            "energy $E_t = 10^4$ GeV" in L.line("The factor $K_{B}$ = ")
            and PP["BPP_E_FIT"] == 10**4,
            "1e4 GeV",
        ),
        exact(
            "gamma_cm = (E_p + m_p)/sqrt(s) is the Lorentz factor of the "
            "frame of zero momentum, beta = p_p/(E_p + m_p)",
            gamma**2 * (1 - (EP**2 - MP_**2) / (EP + MP_) ** 2) - 1,
        ),
        Result(
            "K_B = <x> <z> E_t / (E_t - m_p) for the page's g_b and D",
            lhs == "K_B" and close(k, k_page),
            f"<x> = {mp.nstr(x, 6)}, <z> = {sp.N(mean_z, 6)}, "
            f"K_B = {mp.nstr(k, 5)} (the page: {k_page})",
        ),
        Result(
            "K_B T_p = gamma_cm m_B+ at about the page's energy",
            close(cross / 1000, cross_page),
            f"{mp.nstr(cross / 1000, 4)} TeV (the page: about {cross_page})",
        ),
    ]


PSI, NPF, DF, GF = map(sp.Function, ("Psi", "N_p", "D", "g_b"))
NH, LAM, ZQ, EI, EJ, ZL = sp.symbols("n_H lambda z E_i E_j z_l", positive=True)
CHARM_NAMES = (
    ("Q_h", "Q_B"),
    (r"\sigma_h", r"\sigma_B"),
    (r"c\bar c", r"b\bar b"),
    ("D_h", "D"),
    (r"g\negthinspace", r"g_b\negthinspace"),
)


def as_bottom(tex):
    for old, new in CHARM_NAMES:
        tex = tex.replace(old, new)
    return tex


def readme_fragmented():
    lhs, rhs = L.sides(L.parts(L.display(SOURCE_PIN))[1])
    assert lhs == r"x\frac{d\sigma_B}{dx}", lhs
    return L.to_sympy(
        re.fullmatch(
            r"\\sigma_\{b\\bar b\}\\int_x\^1 dz\\thinspace (.+)", rhs
        ).group(1),
        {"z": ZQ, "x": XQ},
        {"D": DF, "g_b": GF},
    )


@derivation("bt.kernel")
def check_kernel():
    """The page's source and its sums on the grid are the charm page's, with
    the symbols of the bottom hadrons. Per unit ln E_p and ln z, the
    integrands of the source are the summands of the sums: the rectangle
    rules with the steps Delta and d."""
    source, grid = L.display(SOURCE_PIN), L.display(GRID_PIN)
    charm_source = L.display(
        r"Q_h(E) = c\thinspace n_H\int \frac{dE_p}{E_p}", CHARM
    )
    charm_grid = L.display(r"E_iQ_h(E_i) \approx n_H\Delta\sum_j", CHARM)
    first, second = L.parts(source)
    lhs, rhs = L.sides(first)
    assert lhs == "Q_B(E)", lhs
    head, weight, bracket = re.fullmatch(
        r"(.+?)\\int \\frac\{dE_p\}\{E_p\}\\thinspace (.+?)"
        r"\\left\[(.+?)\\right\]_ \{x = E/E_p\}",
        rhs,
    ).groups()
    assert bracket == r"\frac{d\sigma_B}{dx}", bracket
    # E Q_B per unit ln E_p: E times the integrand times E_p
    per_ln_Ep = (
        EN
        * L.to_sympy(head, {"c": CL, "n_H": NH})
        * L.to_sympy(weight, {"E_p": EP}, {"N_p": NPF})
        * PSI(EN / EP)
    )
    body = readme_fragmented()
    disc, kij = L.parts(grid)
    lhs3, rhs3 = (p.strip() for p in disc.split(r"\approx"))
    assert lhs3 == "E_iQ_B(E_i)", lhs3
    summand3 = L.to_sympy(
        re.fullmatch(r"n_H\\Delta\\sum_j K_\{ij\}\\thinspace (.+)", rhs3).group(
            1
        ),
        {"E_j": EJ},
        {"N_p": NPF},
    )
    lhs4, rhs4 = L.sides(kij)
    assert lhs4 == "K_{ij}", lhs4
    summand4 = L.to_sympy(
        re.fullmatch(
            r"c\\thinspace\\sigma_\{b\\bar b\}\\thinspace d\\sum_l (.+)", rhs4
        ).group(1),
        {"z_l": ZL, "E_i": EI, "E_j": EJ},
        {"D": DF, "g_b": GF},
    )
    K = sp.Symbol("K_ij", positive=True)
    loss = L.to_sympy(
        re.fullmatch(
            r"\\Delta\\sum_i (.+)",
            L.inline(r"\Delta\sum_i (K_{ij}/c)\thinspace E_i/E_j"),
        ).group(1),
        {"K_{ij}": K, "c": CL, "E_i": EI, "E_j": EJ},
    )
    norms = (r"d\sum_m g_b(e^{-md}) = 1", r"d\sum_l z_lD(z_l) = 1")
    charm = comptime(PP_FILE.parent / "charm.mojo")
    (sub,) = number(r"with the step \$d = \\Delta/(\d+)\$:", "The second runs")
    cut, tiny = number(
        r"stops at \$z_l = e\^\{-([\d.]+)\}\$\. There, \$z\{D\}\$ is below "
        r"\$(10\^\{-\d+\})\$ of its largest value",
        "The sum over $l$ stops",
    )
    a_page, b_page = number(
        r"with \$\\alpha = ([\d.]+)\$ and \$\\beta = ([\d.]+)\$",
        "The constant $N$",
    )
    zd = lambda z: z ** (1 + mp.mpf(a_page)) * (1 - z) ** mp.mpf(b_page)
    peak = (1 + mp.mpf(a_page)) / (1 + mp.mpf(a_page) + mp.mpf(b_page))
    ratio = zd(mp.exp(-mp.mpf(cut))) / zd(peak)
    return [
        Result(
            "the source and the sums are the charm page's, with Q_B, "
            "sigma_B, b b-bar, D and g_b",
            as_bottom(charm_source) == source and as_bottom(charm_grid) == grid,
            "cpp.source and cpp.kernel of the charm page",
        ),
        exact(
            "K_ij's summand at z_l = e^(-lambda), E_i/E_j = x: the "
            "integrand of x dsigma_B/dx per unit ln z (dz = z d ln z)",
            summand4.subs({ZL: sp.exp(-LAM), EI: XQ * EJ})
            - (ZQ * body).subs(ZQ, sp.exp(-LAM)),
        ),
        exact(
            "the summand K_ij E_j N_p(E_j) at E_j = E_p, with K_ij -> "
            "c [x dsigma_B/dx]: the integrand of E Q_B per unit ln E_p",
            NH * CL * XQ * PSI(XQ) * summand3.subs(EJ, EP)
            - per_ln_Ep.subs(EN, XQ * EP),
        ),
        exact(
            "the proton loss on the grid: with K_ij/c -> x dsigma_B/dx, the "
            "summand is the integrand of x dsigma_B per unit ln x",
            loss.subs({K: CL * XQ * PSI(XQ), EI: XQ * EJ}) - XQ * PSI(XQ) * XQ,
        ),
        Result(
            "the finer grid: the page's step and cut are the code's (CPP_SUB, "
            "CPP_LN_ZMIN), and z D at the cut over its largest value",
            charm["CPP_SUB"] == sp.Rational(sub)
            and charm["CPP_LN_ZMIN"] == sp.Rational(cut)
            and ratio < sp.Rational(1, 10) ** int(tiny[5:-1]),
            f"Delta/{sub}, e^-{cut}, {mp.nstr(ratio, 2)} (the page: below "
            f"{tiny})",
        ),
        Result(
            "the page states the normalizations of g_b and z D on the "
            "finer grid",
            all(L.inline(n) == n for n in norms),
            "; ".join(norms),
        ),
    ]


@derivation("bt.loss")
def check_loss():
    """The integral of x dsigma_B is sigma_bb times the integral of
    D(z) g_b(x/z) over 0 < x < z < 1. With x = z y, it is the integral of
    z D(z) g_b(y) over the unit square: <z> times <x>. The page's two values
    follow with the page's table and AM3's inelastic cross section."""
    Y, X, Z, SIG = sp.symbols("y X Z sigma_bb", positive=True)
    rhs = L.inline(r"2\sigma_{b\bar b}\langle x\rangle\langle z\rangle")
    L.line(r"So $\sigma\kappa_B$ is $" + rhs + "$ above $E_t$")
    form = L.to_sympy(
        rhs,
        {
            r"\sigma_{b\bar b}": SIG,
            r"\langle x\rangle": X,
            r"\langle z\rangle": Z,
        },
    )
    display = L.display(r"\sigma\kappa_B = 2\int_0^1 x\thinspace d\sigma_B")
    frag = L.display(r"D(z) = N z^\alpha(1-z)^\beta")
    a_page, b_page = number(
        r"with \$\\alpha = ([\d.]+)\$ and \$\\beta = ([\d.]+)\$",
        "The constant $N$",
    )
    mean_z = L.to_sympy(
        latex.sides(L.part(frag, r"\langle z\rangle"))[1],
        {r"\alpha": sp.Rational(a_page), r"\beta": sp.Rational(b_page)},
    )
    low, high = number(
        r"is \$([\d.]+ \\times 10\^\{-\d+\})\$ of \$\\sigma_\{\\rm inel\}\$ at "
        r"\$10\^6\$ GeV and \$([\d.]+ \\times 10\^\{-\d+\})\$ at "
        r"\$10\^\{10\}\$ GeV",
        "The term is small",
    )
    page = page_sigma()
    with mp.workdps(30):
        values = [
            f(
                form.subs(
                    {
                        SIG: sp.Rational(page[E]) / 1000,
                        X: sp.Rational(mp.nstr(mean_x(sp.Integer(E)), 30)),
                        Z: mean_z,
                    }
                )
            )
            / sigma_inel(E)
            for E in (10**6, 10**10)
        ]
    return [
        exact(
            "x = z y: the integrand D(z) g_b(x/z) dx dz is z D(z) g_b(y) dy dz",
            readme_fragmented().subs(XQ, ZQ * Y) * ZQ - ZQ * DF(ZQ) * GF(Y),
        ),
        Result(
            "the page's sigma kappa_B above E_t has the factor 2 of the "
            "display",
            display.startswith(r"\sigma\kappa_B = 2\int_0^1 x")
            and form == 2 * SIG * X * Z,
            "2 sigma_bb <x> <z>",
        ),
        Result(
            "sigma kappa_B over sigma_inel at 1e6 GeV and 1e10 GeV",
            close(values[0], low) and close(values[1], high),
            f"{mp.nstr(values[0], 4)} and {mp.nstr(values[1], 4)} "
            f"(the page: {low} and {high})",
        ),
    ]


S4, STH, S, S1, Q, A, KAPPA, U4, SIG4, SIG1 = sp.symbols(
    "s_4 s_th s s_1 q a kappa u_4 sigma_4 sigma_1", positive=True
)
TH_TOK = {
    r"\sigma_4": SIG4,
    r"\sigma_1": SIG1,
    r"s_{\rm th}": STH,
    "s_4": S4,
    "s_1": S1,
    "s": S,
    "q": Q,
    "a": A,
    r"\kappa": KAPPA,
    "u_4": U4,
}


def readme_threshold():
    eq = L.display(r"\sigma_{b\bar b} = \sigma_4\left(\frac{s}{s_4}\right)^{q}")
    form = L.to_sympy(latex.sides(L.part(eq, r"\sigma_{b\bar b}"))[1], TH_TOK)
    lhs, rhs = latex.sides(L.part(eq, r"\sqrt{s_{\rm th}}"))
    names = {
        "m_p": "MASS_P",
        r"m_{\Lambda_b}": "MASS_LB",
        r"m_{\mathrm{B}^+}": "MASS_B",
    }
    return form, L.to_sympy(rhs, {t: CONST[n] for t, n in names.items()})


def readme_exponents():
    eq = L.display(r"q = \kappa - a\thinspace\frac{u_4}{1 - u_4}")
    return tuple(
        L.to_sympy(latex.sides(L.part(eq, start))[1], TH_TOK)
        for start in ("q =", "a =", "u_4 =")
    )


@derivation("bt.exponents")
def check_exponents():
    """With the page's q and a, the page's form has the slope kappa at s_4
    and the value sigma_1 at s_1. The numbers follow from the code's masses,
    the table and Frixione et al.'s cross section."""
    form, root = readme_threshold()
    q_page, a_page, u_page = readme_exponents()
    slope = (sp.diff(sp.log(form), S) * S).subs(S, S4)
    log_value = sp.expand_log(sp.log(form.subs(S, S1) / SIG1), force=True)
    a_solved = sp.solve(
        log_value.subs(Q, q_page.subs(U4, u_page)), A, dict=True
    )
    mp_ = CONST["MASS_P"]
    s_of = lambda E: 2 * mp_ * (mp_ + E)
    page = page_sigma()
    tab = [sp.Rational(v) for v in page.values()]
    sig1, up, down, root_s1 = FMNR98
    with mp.workdps(30):
        s4, sth = f(s_of(10**4)), f(root) ** 2
        s1 = mp.mpf(root_s1) ** 2
        kappa = mp.log10(f(tab[1] / tab[0])) * s4 / (2 * f(mp_) * 10**4)
        values = {
            S4: s4,
            STH: sth,
            S1: s1,
            KAPPA: kappa,
            SIG4: f(tab[0]),
            SIG1: mp.mpf(sig1) / 1000,
        }
        u4 = sp.lambdify(list(values), u_page, "mpmath")(*values.values())
        a = sp.lambdify(list(values), a_page.subs(U4, u_page), "mpmath")(
            *values.values()
        )
        q = kappa - a * u4 / (1 - u4)
        e_th = (sth - 2 * f(mp_) ** 2) / (2 * f(mp_))
        e_1 = (s1 - 2 * f(mp_) ** 2) / (2 * f(mp_))
    line = "Two conditions fix the exponents"
    (eth_page,) = number(r"at \$E_p\$ = ([\d.]+) GeV\. Two conditions", line)
    (kappa_page,) = number(r"\$\\kappa\$ = ([\d.]+)\. The form", line)
    decade = L.inline(rf"\log_{{10}}({page[10**5]}/{page[10**4]})")
    chain = L.to_sympy(
        latex.sides(L.inline(r"d\ln s/d\ln E_p = 2m_pE_p/s"))[1],
        {"m_p": MP_, "E_p": EP, "s": S},
    )
    s_page = readme_g()[2]
    slope_page = L.to_sympy(
        L.inline(r"q + a\thinspace u_4/(1 - u_4)"), {"q": Q, "a": A, "u_4": U4}
    )
    sig_page, root_page, e1_page = number(
        r"\$\\sigma_1\$ = ([\d.]+) nb at \$\\sqrt\{s_1\}\$ = ([\d.]+) GeV, "
        r"which is \$E_p\$ = ([\d.]+) GeV",
        line,
    )
    a_text, q_text = number(
        r"so \$a\$ = ([\d.]+) and \$q\$ = ([\d.]+)\.", "so $a$ = "
    )
    up_page, down_page = number(
        r"it is ([\d.]+) nb and ([\d.]+) nb", "With half and twice this scale"
    )
    return [
        exact(
            "d ln sigma / d ln s at s_4 = kappa, with the page's q",
            (slope - KAPPA).subs(Q, q_page).subs(U4, STH / S4),
        ),
        exact("u_4 = s_th / s_4", u_page - STH / S4),
        exact(
            "the slope of the form at s_4, as the page gives it",
            slope - slope_page.subs(U4, STH / S4),
        ),
        exact(
            "d ln s / d ln E_p = 2 m_p E_p / s, with the page's s",
            sp.diff(sp.log(s_page), EP) * EP - chain.subs(S, s_page),
        ),
        Result(
            "sigma(s_1) = sigma_1 gives the page's a",
            len(a_solved) == 1
            and exact(
                "",
                sp.expand_log(a_solved[0][A], force=True)
                - sp.expand_log(a_page.subs(U4, u_page), force=True),
            ).ok,
            "solved for a: the page's expression",
        ),
        Result(
            "the threshold: p Lambda_b0 B+",
            close(e_th, eth_page),
            f"sqrt(s_th) = {sp.N(root, 8)} GeV, E_p = {mp.nstr(e_th, 5)} GeV",
        ),
        Result(
            "kappa, from the table's first decade: " + decade + " times "
            "s_4 / (2 m_p 10^4 GeV)",
            close(kappa, kappa_page),
            mp.nstr(kappa, 6),
        ),
        Result(
            "a and q",
            close(a, a_text) and close(q, q_text),
            f"a = {mp.nstr(a, 6)}, q = {mp.nstr(q, 6)}",
        ),
        Result(
            "E_p at sqrt(s_1)",
            close(e_1, e1_page),
            f"{mp.nstr(e_1, 5)} GeV",
        ),
        in_source(
            "Frixione et al. 1998, Table 2, the row of m_b = 4.5 GeV, and "
            "sqrt(S) = 39.2 GeV",
            FMNR98_TAR,
            FMNR98_ROW,
            FMNR98_SQRT_S,
        ),
        Result(
            "the page's sigma_1, sqrt(s_1) and scale range are the table's",
            (sig_page, root_page) == (sig1, root_s1)
            and sp.Rational(up_page) == sp.Rational(sig1) + sp.Rational(up)
            and sp.Rational(down_page) == sp.Rational(sig1) - sp.Rational(down),
            f"{sig1} nb (+{up}, -{down}) at {root_s1} GeV",
        ),
        Result(
            "the code's reference point (BPP_SQRT_S_REF, BPP_SIGMA_REF)",
            PP["BPP_SQRT_S_REF"] == sp.Rational(root_s1)
            and PP["BPP_SIGMA_REF"] == sp.Rational(sig1) / 1000,
            f"{root_s1} GeV, {sig1} nb",
        ),
    ]


BL, BT, BDS, ND, ND0, NLC, B0 = sp.symbols(
    "B_l B_tau B_Ds n_D n_D0 n_Lc B_0", positive=True
)
RATE_TOK = {
    r"n_{\mathrm{D}^\pm}": ND,
    r"n_{\mathrm{D}^0}": ND0,
    r"n_{\Lambda_c}": NLC,
    r"B_\ell": BL,
    r"B_\tau": BT,
    r"B_{\mathrm D_s}": BDS,
    "B_0": B0,
}


def readme_rates():
    eq = L.display(RATES_PIN)
    return tuple(
        L.to_sympy(latex.sides(L.part(eq, start))[1], RATE_TOK)
        for start in ("B_0 =", r"B_\pi =", "s_0 =")
    )


def rate_cell(symbol, column=2):
    rows = [
        r
        for r in latex.text(PAGE).splitlines()
        if r.startswith("|") and r.split("|")[2].strip() == f"${symbol}$"
    ]
    if len(rows) != 1:
        raise LookupError(f"{len(rows)} rows of {symbol}")
    return [c.strip() for c in rows[0].strip().strip("|").split("|")][column]


@derivation("bd.mixing")
def check_mixing():
    """The page's mixing probabilities are PDG 2026's and the code's. The PDFs
    of the summary tables print them on the pages that the page cites."""
    pages = [source[1] for _, source in PDG_MIXING]
    values = [value for value, _ in PDG_MIXING]
    got = number(
        r"chi_d\$ = ([\d.]+) ± ([\d.]+) for .*"
        r"chi_s\$ = ([\d.]+) ± ([\d.]+) for ",
        MIXING_PIN,
    )
    return [
        *(
            in_pdf(
                f"the PDF prints the mixing probability {value[0]} (p. {page})",
                name,
                page,
                row.format(*value),
            )
            for value, (name, page, row) in PDG_MIXING
        ),
        Result(
            "the page's values and their sources",
            tuple(got) == (*values[0], *values[1])
            and "Bottom Mesons Summary Table, p. {}; Bottom, Strange Mesons "
            "Summary Table, p. {})".format(*pages)
            in L.line(MIXING_PIN),
            ", ".join(got),
        ),
        Result(
            "the code's values",
            [CONST["MIX_B0"], CONST["MIX_BS"]]
            == [sp.Rational(value) for value, _ in values],
            f"{CONST['MIX_B0']}, {CONST['MIX_BS']}",
        ),
    ]


@derivation("bd.inputs")
def check_inputs():
    """The PDF of the Bottom Mesons Summary Table prints the eight rates
    that this module holds, each in its row and on its page, in the section
    of the B+-/B0 admixture. The page's table has these rates and pages."""
    pct = lambda key: f"({PDG_RATES[key][0]} ± {PDG_RATES[key][1]}) %"
    table = {
        r"B_\ell": pct("B_LNU"),
        r"B_\tau": pct("D_TAU") + " + " + pct("DST_TAU"),
        r"n_{\mathrm{D}^\pm}": pct("N_DPM"),
        r"n_{\mathrm{D}^0}": pct("N_D0"),
        r"B_{\mathrm D_s}": pct("N_DS"),
        r"n_{\Lambda_c}": pct("N_LC"),
        r"n_{\Lambda_c\mathrm{p}}": pct("N_LC_P"),
    }
    pages = {
        r"B_\ell": "B_LNU",
        r"B_\tau": "D_TAU",
        r"n_{\mathrm{D}^\pm}": "N_DPM",
        r"n_{\mathrm{D}^0}": "N_D0",
        r"B_{\mathrm D_s}": "N_DS",
        r"n_{\Lambda_c}": "N_LC",
        r"n_{\Lambda_c\mathrm{p}}": "N_LC_P",
    }
    start, *heading = PDG_ADMIXTURE
    end, next_heading = PDG_NEXT_SECTION
    listed = [page for _, _, page in PDG_RATES.values()]
    return [
        in_pdf(
            f"the section of the B+-/B0 admixture starts on p. {start}",
            MESONS_FILE,
            start,
            *heading,
        ),
        in_pdf(
            f"the next section starts on p. {end}",
            MESONS_FILE,
            end,
            next_heading,
        ),
        Result(
            "the pages of the rates lie in the section",
            start <= min(listed) and max(listed) < end,
            f"pp. {min(listed)} to {max(listed)}",
        ),
        *(
            in_pdf(
                f"the PDF prints {key} on p. {page}",
                MESONS_FILE,
                page,
                listed_rate(key),
            )
            for key, (_, _, page) in PDG_RATES.items()
        ),
        Result(
            "the pages of the rates, as this module holds them",
            all(
                rate_cell(symbol, 3) == str(PDG_RATES[key][2])
                for symbol, key in pages.items()
            )
            and PDG_RATES["DST_TAU"][2] == PDG_RATES["D_TAU"][2],
            ", ".join(str(PDG_RATES[key][2]) for key in pages.values()),
        ),
        Result(
            "the page's table of rates is PDG 2026's (as this module holds it)",
            all(rate_cell(symbol) == cell for symbol, cell in table.items()),
            "; ".join(table.values()),
        ),
    ]


@derivation("bd.rates")
def check_rates():
    """The modes of a meson have the branching ratios 2 B_l, B_tau, B_Ds,
    B_pi, n_Lc and B_0. With the page's B_pi, they add up to one. A B+ makes
    1 - n_Lc - B_0 anti-D0. A B0 makes the share s_0 of them as anti-D0 and
    the rest as D-. Half of each gives the measured n_D0 and n_D+-."""
    b0, bpi, s0 = readme_rates()
    spect = 1 - NLC - b0
    code = {
        BL: DEC["B_BR_LNU"],
        BT: DEC["B_BR_TAUNU"],
        BDS: DEC["B_N_DS"],
        ND: DEC["B_N_DPM"],
        ND0: DEC["B_N_D0"],
        NLC: DEC["B_N_LC"],
    }
    rate = lambda key: sp.Rational(PDG_RATES[key][0]) / 100
    line = "The rate $B_0$ = "
    b0_page, bpi_page, bpi_lb, s0_page = number(
        r"\$B_0\$ = ([\d.]+) is the rest.*\$B_\\pi\$ = ([\d.]+) of the other "
        r"modes.*its \$B_\\pi\$ is ([\d.]+)\. The share \$s_0\$ = ([\d.]+) is",
        line,
    )
    b0_value = b0.subs(code)
    bpi_value = bpi.subs(B0, b0).subs(code)
    s0_value = s0.subs(code)
    (proton,) = number(
        r"n_\{\\Lambda_c\\mathrm\{p\}\}/n_\{\\Lambda_c\}\$ = ([\d.]+) %",
        "The pions of the $\\mathrm{W}^+$ are a mixture",
    )
    spectator = L.line("| Spectator |")
    shares = [
        DEC[n]
        for n in (
            "B_W_PI",
            "B_W_RHO",
            "B_W_A1",
            "B_W_RHO_2PI0",
            "B_W_RHO_OMEGA",
            "B_W_3RHO",
        )
    ]
    made = L.to_sympy(L.inline(r"1 - n_{\Lambda_c} - B_0"), RATE_TOK)
    made_d = L.to_sympy(
        L.inline(r"n_{\mathrm{D}^\pm} + n_{\mathrm{D}^0}"), RATE_TOK
    )
    mean_d0 = L.to_sympy(
        L.inline(r"(n_{\mathrm{D}^\pm} + n_{\mathrm{D}^0})(1 + s_0)/2"),
        {**RATE_TOK, "s_0": s0},
    )
    quoted_shares = re.findall(
        r"\((\d+) %\)",
        L.line("The pions of the $\\mathrm{W}^+$ are a mixture").split(
            "The shares are chosen"
        )[0],
    )
    return [
        exact(
            "the branching ratios of a meson's modes add up to one",
            2 * BL + BT + BDS + bpi.subs(B0, b0) + NLC + b0 - 1,
        ),
        exact(
            "B+ and B0 together: n_D0 anti-D0 per decay",
            spect * (1 + s0) / 2 - ND0,
        ),
        exact(
            "B+ and B0 together: n_D+- D- per decay",
            spect * (1 - s0) / 2 - ND,
        ),
        exact(
            "the page's number of spectators of a meson, 1 - n_Lc - B_0",
            made.subs(B0, b0) - spect,
        ),
        exact("it is n_D+- + n_D0", spect - made_d),
        exact(
            "the page's mean number of anti-D0 gives n_D0 with the page's s_0",
            mean_d0 - ND0,
        ),
        Result(
            "the code's rates are the table's",
            code
            == {
                BL: rate("B_LNU"),
                BT: rate("D_TAU") + rate("DST_TAU"),
                BDS: rate("N_DS"),
                ND: rate("N_DPM"),
                ND0: rate("N_D0"),
                NLC: rate("N_LC"),
            }
            and DEC["B_N_LC_P"] == rate("N_LC_P"),
            "decay/bottom.mojo",
        ),
        Result(
            "B_0, B_pi and s_0 for these rates = the code's",
            rounds_to(b0_value, b0_page)
            and rounds_to(bpi_value, bpi_page)
            and rounds_to(bpi_value + code[NLC], bpi_lb)
            and rounds_to(s0_value, s0_page)
            and DEC["B_BR_NO_CHARM"] == b0_value
            and DEC["B0_SHARE_D0"] == s0_value,
            f"{sp.N(b0_value, 4)}, {sp.N(bpi_value, 4)} "
            f"({sp.N(bpi_value + code[NLC], 4)} for the anti-Lambda_b0), "
            f"{sp.N(s0_value, 4)}",
        ),
        Result(
            "the spectator's shares of the B0",
            f"({float(100 * (1 - s0_value)):.1f} %)" in spectator
            and f"({float(100 * s0_value):.1f} %)" in spectator,
            f"{float(100 * (1 - s0_value)):.1f} % and "
            f"{float(100 * s0_value):.1f} %",
        ),
        Result(
            "the pions of the W+: the page's shares are the code's and add "
            "up to one",
            [sp.Rational(v, 100) for v in quoted_shares] == shares
            and sum(shares) == 1,
            ", ".join(quoted_shares) + " %",
        ),
        Result(
            "the share of the protons in the modes with baryons",
            rounds_to(100 * DEC["B_N_LC_P"] / DEC["B_N_LC"], proton),
            f"{proton} %",
        ),
    ]


@derivation("bd.yields")
def check_yields():
    """The column of PDG 2026 holds the inclusive rates of the summary table
    as numbers per decay. The first four rows are the inputs of the model,
    and the code's constants. The values of am3_mojo in the last four rows
    come from runs of the compiled code, and no test compares them with the
    code (tests/literature_checks/README.md). Of these, this check reads only
    the two kaon values: the sentence on the kaons must repeat them. The PDF
    of the summary table prints the rates of the last four rows on their
    pages. The check of bd.inputs reads the inputs from the PDF."""
    rows = {r[0]: r[1:] for r in L.table("| Per decay | am3_mojo |")}
    inputs = {
        r"$\mathrm{D}^\pm$": ("N_DPM", "B_N_DPM"),
        r"$\mathrm{D}^0$, $\bar{\mathrm{D}}^0$": ("N_D0", "B_N_D0"),
        r"$\mathrm D_s^\pm$": ("N_DS", "B_N_DS"),
        r"$\Lambda_c^\pm$": ("N_LC", "B_N_LC"),
    }

    def per_decay(cell, value, error):
        m = re.fullmatch(r"([\d.]+) ± ([\d.]+)(?: \(input\))?", cell)
        return (
            m is not None
            and sp.Rational(m.group(1)) == sp.Rational(value) / 100
            and sp.Rational(m.group(2)) == sp.Rational(error) / 100
        )

    line = L.line("The model has too few kaons")
    charged, charged_pdg, neutral, neutral_pdg = re.search(
        r"too few kaons: ([\d.]+) charged ones against ([\d.]+), and "
        r"([\d.]+) neutral ones against ([\d.]+)\.",
        line,
    ).groups()
    kaons = (r"$\mathrm{K}^\pm$", r"$\mathrm{K}^0$, $\bar{\mathrm{K}}^0$")
    (span,) = re.search(
        r"\(PDG 2026, pp\. (\d+–\d+)\)", L.line("The table compares the model")
    ).groups()
    listed = [v[2] for v in (*PDG_RATES.values(), *PDG_LIGHT.values())]
    return [
        Result(
            "the table has the rows of the inputs and of the light mesons",
            list(rows) == [*inputs, *PDG_LIGHT],
            f"{len(rows)} rows",
        ),
        Result(
            "the inputs: PDG 2026's rates per decay, and the code's",
            all(
                per_decay(rows[name][1], *PDG_RATES[key][:2])
                and rows[name][1].endswith("(input)")
                and sp.Rational(rows[name][0]) == DEC[const]
                for name, (key, const) in inputs.items()
            ),
            ", ".join(rows[name][1] for name in inputs),
        ),
        *(
            in_pdf(
                f"the PDF prints the row {PDG_LISTED[name][0]} on p. {page}",
                MESONS_FILE,
                page,
                listed_rate(name),
            )
            for name, (_, _, page) in PDG_LIGHT.items()
        ),
        Result(
            "the pions and the kaons: PDG 2026's rates per decay",
            all(
                per_decay(rows[name][1], *value[:2])
                for name, value in PDG_LIGHT.items()
            ),
            ", ".join(rows[name][1] for name in PDG_LIGHT),
        ),
        Result(
            "the pages that the page names hold these rates",
            span == f"{min(listed)}–{max(listed)}",
            "pp. " + span,
        ),
        Result(
            "the sentence on the kaons repeats the table",
            (charged, neutral) == tuple(rows[k][0] for k in kaons)
            and all(
                rounds_to(sp.Rational(PDG_LIGHT[k][0]) / 100, q)
                for k, q in zip(kaons, (charged_pdg, neutral_pdg))
            ),
            f"{charged} against {charged_pdg}, {neutral} against {neutral_pdg}",
        ),
    ]
