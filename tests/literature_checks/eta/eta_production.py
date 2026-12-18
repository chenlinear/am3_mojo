"""Derivation checks of the eta page, tests/literature_checks/eta/README.md.
Sources of the photo-hadronic eta (gamma N -> eta N):
  - Hümmer et al. (2010), arXiv:1002.1310v3, from the TeX source: Table 2 (the
    row of N(1535)).
  - Mücke et al. (SOPHIA, 2000), arXiv:astro-ph/9903478v1, from the TeX
    source: Table 2 (N(1535) and the definition of sigma_max) and Table 4 (the
    decays of N(1535)).
  - McNicoll et al. (2010, Phys. Rev. C 82, 035208), Crede et al. (2009, Phys.
    Rev. C 80, 055202) and Crede et al. (2005, Phys. Rev. Lett. 94, 012004):
    Table 1 of the HEPData record ins860725, Table 55 of ins836340 and Table 1
    of ins633776, as tests/support/measured/eta_photoproduction.py holds them.
  - Braunschweig et al. (1970, Phys. Lett. B 33, 236): Tables 1 and 2 of the
    HEPData record ins63065.
  - Werthmüller et al. (2014, Phys. Rev. C 90, 015205): the tables gp-tcs and
    gn-tcs of the HEPData record ins1308107.
  - The kaon page (kaons/kaon_production.py): its chi and its source on the
    grid.
Sources of the eta of the multi-pion types:
  - Hümmer et al. (2010): Table 6 (the types, as common/production.py
    transcribes it).
  - Aguilar-Benitez et al. (NA27, 1991): Table 4 (p. 12) and the HEPData
    record ins314091, Tables 2 and 6 (d sigma/dx_F of the pi0 and the eta) and
    Tables 54 and 58 (their d sigma/dp_T^2). The checks read the tables of the
    pi0 from the record.
  - Agakishiev et al. (HADES, 2012, Eur. Phys. J. A 48, 64),
    arXiv:1112.3607v1, from the TeX source: Table 1 (the cross sections of the
    pi0 and the eta).
  - Mücke et al. (SOPHIA, 2000): the decays of their unstable particles.
Sources of the eta of pp collisions:
  - Kelner, Aharonian & Bugayov (2006), arXiv:astro-ph/0606058v1, from the TeX
    source: eq. 13 (F_eta), the range of eq. 12 and Sec. 4.1 (the photons of
    the eta decays).
  - Aguilar-Benitez et al. (NA27, 1991, Z. Phys. C 50, 405), the preprint
    CERN-PPE/91-21 (a scan, transcribed below): sigma_inel (p. 3), the
    measured eta (p. 9), Table 4 (p. 12) and the limit at 69 GeV/c (p. 12).
    The checks read these numbers from the pages of the PDF.
    The HEPData record ins314091: Table 6 (d sigma/dx_F of the eta, their
    Fig. 17) and Table 58 (d sigma/dp_T^2, their Fig. 20), transcribed below.
  - Jancso et al. (1977, Nucl. Phys. B 124, 1): Table 4 of the HEPData record
    ins119346.
  - Acharya et al. (ALICE, 2018, Eur. Phys. J. C 78, 263), arXiv:1708.08745v2,
    a PDF (transcribed below): Table 6 (p. 20). The checks read its rows
    from the page of the PDF.
  - Bergdolt et al. (1993, Phys. Rev. D 48, R2969): Table 1 of the HEPData
    record ins364575.
  - Balestra et al. (DISTO, 2004, Phys. Rev. C 69, 064003): Table 6 of the
    HEPData record ins653991.
  - Kafexhiu et al. (2014, Phys. Rev. D 90, 123014), arXiv:1406.7369v2, from
    the TeX source: eq. 1 (sigma_inel), eq. 7 and Table 4 (the multiplicity of
    SIBYLL) and the caption of Fig. 4.
Sources of the width and the decays:
  - PDG 2026, eta listing, a PDF: the width (transcribed below, p. 1) and
    the eta modes as charm/pdg_charm.py transcribes them (SHORT_LIVED, pp. 1
    and 2). The checks read the width and the rows of the modes from the
    pages of the PDF.
The masses are the code's (src/am3_mojo/utils/constants.mojo). The step of the
grids is the code's (src/am3_mojo/model/arrays.mojo). The conversion from x_F
to x is the hyperon page's (hyperons/hyperon_production.py reads it). That
module also gives the rows of the PDG modes as the listings print them
(listed_mode).

Run from the repository root:
  .venv/bin/python tests/literature_checks/common/run.py eta_production
"""

import math, re
from functools import lru_cache

import numpy as np
import sympy as sp
from scipy.integrate import quad
from scipy.optimize import brentq, least_squares

import hyperon_production as HYP
import kaon_production as KP
import latex
import mojo_constants
import pdf
import pdg_charm
import production
from latex import HUEMMER, KELNER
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

PAGE = "eta"
L = latex.page(PAGE)
SOPHIA = "arXiv-astro-ph9903478v1.tar.gz"  # Mücke et al. (2000)
HADES = "arXiv-1112.3607v1.tar.gz"  # Agakishiev et al. (2012)
KAFEXHIU = "arXiv-1406.7369v2.tar.gz"  # Kafexhiu et al. (2014)
NA27_FILE = (
    "CERN-PPE-91-21_Aguilar-Benitez-et-al-1991-NA27_"
    "inclusive-particle-production-400GeV.pdf"
)
# The file has the title page and the abstract before the page that prints
# "Page 1". So the title page is page -1 for pdf.page_text.
NA27_FIRST = -1
NA27_TITLE_PAGE = -1
ALICE_FILE = "arXiv-1708.08745v2_Acharya-et-al-2018-ALICE.pdf"
PDG_FILE = "PDG-2026_listing_eta.pdf"
NA27 = "PDF " + NA27_FILE
ALICE = "PDF " + ALICE_FILE
PDG = "PDF " + PDG_FILE

# common/inventory.py reads the equations of this module from this list.
INVENTORY = [
    Entry(
        "eta.pg_n1535",
        r"So its $\mathrm N\eta$ branch peaks at 15.0 μb.",
        "derived",
        "Hümmer et al. 2010, Table 2 (N(1535), 45 %), and SOPHIA (Mücke et al. "
        "2000), Tables 2 (sigma_max) and 4 (N eta, 55 %)",
        "TeX " + SOPHIA,
        file=PAGE,
    ),
    Entry(
        "eta.pg_steps",
        r"| $\epsilon_r$ [GeV] | $\gamma\mathrm p \to \eta\mathrm p$ | "
        r"$\gamma\mathrm n \to \eta\mathrm n$ |",
        "derived",
        "the means over each step of the cross sections of eta.pg_data and "
        "eta.pg_ratio, and of the chi of eta.pg_chi weighted by them "
        "(tests/support/measured/eta_photoproduction.py)",
        file=PAGE,
    ),
    Entry(
        "eta.pg_chi",
        r"\chi = \frac{s-m_N^2+m_\eta^2}{2s}",
        "derived",
        "the kaon page's two-body chi (kp.chi, Hümmer et al. 2010, eq. 16) at "
        "<cos theta> = 0, with m_N for m_Y and m_eta for m_K",
        "TeX " + HUEMMER,
        file=PAGE,
    ),
    Entry(
        "eta.pg_data",
        r"| Data | $\epsilon_r$ [GeV] | Points | HEPData |",
        "derived",
        "McNicoll et al. 2010, Crede et al. 2009 and 2005 (HEPData), "
        "extrapolated as the kaon page's rule 4; checked against Braunschweig "
        "et al. 1970 at 4 and 6 GeV",
        "HEPData ins860725, ins836340, ins633776, ins63065",
        file=PAGE,
    ),
    Entry(
        "eta.pg_ratio",
        r"The code takes $\sigma_n = R\thinspace\sigma_p$.",
        "derived",
        "the ratio of Werthmüller et al. 2014's gamma n -> eta n and gamma p "
        "-> eta p on deuterium, held constant beyond their bins",
        "HEPData ins1308107",
        file=PAGE,
    ),
    Entry(
        "eta.pg_ratios",
        r"So am3_mojo takes $r_N$ = 0.078, with an error of 0.006.",
        "derived",
        "NA27's eta and pi0 per collision (Table 4) and their spectra "
        "d sigma/dx_F (HEPData Tables 6 and 2); against HADES (Agakishiev et "
        "al. 2012, Table 1) and ALICE (Acharya et al. 2018, Table 6)",
        NA27,
        file=PAGE,
    ),
    Entry(
        "eta.pg_types",
        r"M_l^\eta = r_N\left(M_l + M_h\right) - r_E M_h",
        "model",
        "am3_mojo: the eta of the types M4-M7 of Hümmer et al. 2010 (Table 6) "
        "are r_N of their pi0 in number and r_E in energy",
        "TeX " + HUEMMER,
        file=PAGE,
    ),
    Entry(
        "eta.pg_cut",
        r"The $\eta$ of a type take the energy $r_E\left(\chi_l M_l + "
        r"\chi_h M_h\right)$",
        "derived",
        "eta.pg_types over the energy of all pions of the type (Hümmer et al. "
        "2010, Table 6), with the products of eta.products",
        "TeX " + HUEMMER,
        file=PAGE,
    ),
    Entry(
        "eta.pg_source",
        r"E_\eta\thinspace Q_\eta(E_\eta) = \sum_{c,N}",
        "derived",
        "the kaon page's source on the grid (kp.source_grid)",
        file=PAGE,
    ),
    Entry(
        "eta.pg_grid",
        r"So the steps make no $\eta$ from nucleons below",
        "derived",
        "number_split of the eta at chi on the hadron grid from 1 GeV "
        "(kp.split)",
        file=PAGE,
    ),
    Entry(
        "eta.F",
        r"F_\eta(x, E_p) = c_\eta\left(0.55 + 0.028\ln x\right)",
        "model",
        "am3_mojo: eq. 13 of Kelner et al. 2006 times a factor c_eta, fitted "
        "in eta.fit",
        "TeX " + KELNER,
        file=PAGE,
    ),
    Entry(
        "eta.fit",
        r"| $c_\eta$ | $\chi^2$ | Points |",
        "derived",
        "least squares of eta.F to NA27's d sigma/dx_F (HEPData Table 6), "
        "converted to x as on the hyperon page with NA27's m_T (Table 58)",
        NA27,
        file=PAGE,
    ),
    Entry(
        "eta.validation",
        r"| $E_p$ [GeV] | $10^2$ | $10^3$ | $10^4$ | $10^5$ | $10^6$ | $10^8$ |",
        "derived",
        "eta.F with the c_eta of eta.fit, against NA27's <eta> (Table 4), "
        "Jancso et al. 1977 and ALICE (Acharya et al. 2018, Table 6)",
        ALICE,
        file=PAGE,
    ),
    Entry(
        "eta.Eeta",
        r"$E_\eta = \max(K_\eta T_p, \gamma_\mathrm{cm}m_\eta)$",
        "model",
        "am3_mojo, as for the hyperons (hyperons/README.md, hyp.EY)",
        file=PAGE,
    ),
    Entry(
        "eta.Keta",
        r"$K_\eta = E_t\langle x\rangle/(E_t-m_p)$",
        "model",
        "am3_mojo: the mean fraction of T_p at E_t, as K_Y of the hyperons",
        file=PAGE,
    ),
    Entry(
        "eta.delta",
        r"\tilde n_\eta(E_p) = n_t\left(\frac{1 - s_\mathrm{th}/s}"
        r"{1 - s_\mathrm{th}/s_t}\right)^{a_\eta}",
        "model",
        "am3_mojo: the delta-functional approximation of the hyperon page "
        "(hyp.delta); fitted in eta.lowfit",
        file=PAGE,
    ),
    Entry(
        "eta.lowfit",
        r"The exponents $a_\eta$ = 1.214 and $b_\eta$ = 0.7499 are a "
        r"least-squares fit",
        "derived",
        "least squares of eta.delta to Bergdolt et al. 1993 and DISTO "
        "(Balestra et al. 2004) over sigma_inel of Kafexhiu et al. 2014 "
        "(eq. 1); n_t, <x> and K_eta from eta.F at E_t",
        "TeX " + KAFEXHIU,
        file=PAGE,
    ),
    Entry(
        "eta.kafexhiu",
        r"| $\pi^0$ per collision at $E_p$ [GeV] |",
        "derived",
        "Kafexhiu et al. 2014, eq. 7 with Table 4 (SIBYLL), against the "
        "pi0 and eta of Kelner et al. 2006 (eqs. 12, 13)",
        "TeX " + KAFEXHIU,
        file=PAGE,
    ),
    Entry(
        "eta.kappa",
        r"$\kappa_\eta$ is about 0.9954 times",
        "derived",
        "the energy of the kept products of eta.products, which the protons "
        "lose (the hyperon page's hyp.kappa)",
        file=PAGE,
    ),
    Entry(
        "eta.life",
        r"is a mean life of $5.0 \times 10^{-19}$ s",
        "derived",
        "tau = hbar / Gamma with PDG 2026's width",
        PDG,
        file=PAGE,
    ),
    Entry(
        "eta.products",
        r"| Product | Per $\eta$ | Energy, in units of the energy of the "
        r"$\eta$ |",
        "derived",
        "PDG 2026 modes (charm/pdg_charm.py), renormalized, flat in phase "
        "space",
        PDG,
        file=PAGE,
    ),
]
ALSO = {
    "eta.pg_chi": (r"s = m_N^2 + 2m_N\epsilon_r",),
    "eta.pg_types": (
        r"\chi_l^\eta = \frac{r_E\thinspace\chi_l M_l}{M_l^\eta}",
    ),
    "eta.delta": (
        r"n_t = \int_0^1F_\eta(x, E_t)\thinspace dx",
        r"s = 2m_p^2 + 2m_pE_p",
    ),
}

# ------------------------------------------------------ the transcriptions
# Kelner, Aharonian & Bugayov 2006, TeX: eq. 13 and its condition, the range
# of eq. 12, and Sec. 4.1 (the photons of the eta decays and their pion
# spectrum)
KELNER_EQ13 = (
    r"F_\eta(x,\,E_p)=(0.55+0.028\,\ln x)\left(1-\frac{m_\eta}{x\,E_p}"
    r"\right)F_\pi(x,\,E_p)"
)
KELNER_EQ13_ZERO = r"with the condition $F_\eta(x,\,E_p)=0$ at $x<m_\eta/E_p$."
KELNER_RANGE = r"describes the spectra of pions at $x\agt10^{-3}$"
KELNER_PHOTONS = (
    r"Approximately 3.2 gamma-ray photons are produced per decay of "
    r"$\eta$-meson;",
    r"the energy transferred to all gamma-rays is $0.81\,E_\eta$.",
)
KELNER_CHAIN = (
    r"from the decay chains $\eta\to 3\,\pi^0_{}\to6\gamma$",
    r"for different extreme forms of function $g(E_\pi^0)$ the results vary "
    r"within 5 percent.",
)
# Kafexhiu et al. 2014, TeX: eq. 1, eq. 7, the SIBYLL row of Table 4 (T_p
# range, a_1 ... a_5) and the caption of Fig. 4
KAF_EQ1 = (
    r"30.7 - 0.96\,\log\left(\frac{T_p}{T_p^{\rm th}}\right) + 0.18\,"
    r"\log^2\left(\frac{T_p}{T_p^{\rm th}}\right) \right]",
    r"\times\left[1-\left(\frac{T_p^{\rm th}}{T_p} \right)^{1.9}\right]^3~"
    r"{\rm mb}",
    r"$T_p^{\rm th}= 2m_\pi+m_\pi^2/2m_p\approx0.2797$~GeV",
)
KAF_EQ7 = (
    r"Setting $\xi_p=(T_p-3~{\rm GeV})/m_p$",
    r"\left\langle n_{\pi^0} \right\rangle = a_1\,&\xi_p^{a_4}\,\left[1+ "
    r"\exp\left(-a_2\,\xi_p^{a_5}\right)\right] \times",
    r"& \times \left[1-\exp\left(-a_3\,\xi_p^{1/4}\right)\right] .",
)
KAF_T4_SIBYLL = ("5.436", "0.254", "0.072", "0.075", "0.166")
KAF_FIG4 = (
    r"Note that SIBYLL~2.1 and QGSJET-I multiplicities were calculated using "
    r"the parametrizations of the $\pi^0$ and $\eta$ spectra that are "
    r"provided in ref.~\cite{Kelner2006}."
)
# Aguilar-Benitez et al. (NA27) 1991, CERN-PPE/91-21. P. 3: "the results
# presented in this paper correspond to 28.6 mb from 32.8 mb of total
# inelastic cross section". P. 9: "The measured integrated cross section (x_F >
# 0.021) for eta meson production is (4.03 +- 0.26) mb". Table 4 (p. 12): eta,
# x_F > .021, 4.03 +- 0.26 mb measured, 9.8 +- 0.6 mb in all, n = 0.30 +- 0.02.
# Table 4: pi0, n = 3.87 +- 0.12. P. 12: "At 69 GeV/c [21] only an upper limit
# (sigma(eta) < 6 mb) is obtained."
NA27_PLAB = 400.0
NA27_SIGMA_INEL = "32.8"
NA27_MEASURED = ("4.03", "0.26")
NA27_ETA = ("0.30", "0.02")
NA27_PI0 = ("3.87", "0.12")
NA27_LIMIT_PLAB = 69.0
NA27_LIMIT_69 = "6"
# The character recognition of the scan gives these pieces of text. It reads
# the eta as "17" or "ry", and it reads "[21]" as "(21)". On p. 9 it lost the
# decimal point of the error 0.26, so the checks read the error from Table 4.
NA27_TABLE4 = 'Table 4: Cross sections for "stable" particles.'
NA27_P9 = (
    "The measured integrated cross section (xp > 0.021) for 17 meson "
    "production is"
)
# The x_F intervals of Table 4 mark the rows of the eta and the pi0.
NA27_ROW_ETA = ">.021"
NA27_ROW_PI0 = ">.006"


def na27_row(what, interval, first, last):
    """A value with its error can occur in two rows of NA27's Table 4
    (p. 12). So the check takes the one line of the page that holds the x_F
    interval."""
    text = pdf.page_text(NA27_FILE, 12, NA27_FIRST)
    if text is None:
        return absent(what, NA27_FILE)
    rows = [pdf.flat(r) for r in text.splitlines() if interval in r]
    start = pdf.flat(interval + (first or ""))
    ok = (
        len(rows) == 1 and start in rows[0] and rows[0].endswith(pdf.flat(last))
    )
    return Result(
        what,
        ok,
        f"p. 12 of {NA27_FILE}" if ok else f"not in the row: {rows}"[:200],
    )


def pm(value, error):
    return f"{value}±{error}"


# HEPData ins314091, Table 6: pp -> eta X at 400 GeV/c, the record's XL LOW
# and XL HIGH, d sigma/d XL [mb] and its error
NA27_T6 = (
    ("-1.414499999", "1.485500001", "32.279", "3.8828"),
    ("-2.424999997", "2.575000003", "29.76", "3.124"),
    ("-2.375", "2.625", "13.432", "2.29"),
    ("-2.325", "2.675", "6.124", "1.5784"),
    ("-4.7500001", "5.2500001", "3.477", "0.5391"),
    ("-4.6500001", "5.3500001", "1.531", "0.3524"),
    ("-4.5500001", "5.4500001", "0.9116", "0.2097"),
    ("-4.4500001", "5.5500001", "0.2717", "0.093510002"),
    ("0.6", "0.8", "0.082500003", "0.031410001"),
    ("0.8", "1.0", "0.02083", "0.0098000001"),
)
# Table 58: pp -> eta X at 400 GeV/c, the record's PT**2 LOW and HIGH
# [GeV^2], d sigma/d PT**2 [mb/GeV^2] and its error
NA27_T58 = (
    ("-4.950000099", "5.050000101", "15.96", "2.329"),
    ("-4.8500001", "5.1500001", "6.489", "1.479"),
    ("-4.7500001", "5.2500001", "3.016", "1.362"),
    ("-4.6500001", "5.3500001", "3.388", "0.9675"),
    ("-4.5500001", "5.4500001", "3.355", "0.7692"),
    ("-4.4500001", "5.5500001", "2.341", "0.5687"),
    ("-4.3500001", "5.6500001", "1.75", "0.5247"),
    ("-4.2500001", "5.7500001", "1.589", "0.48"),
    ("0.8", "1.1", "0.64633", "0.19377"),
    ("1.1", "1.4", "0.518", "0.11387"),
    ("1.4", "1.8", "0.27125", "0.060400002"),
    ("1.8", "2.3", "0.12614", "0.03534"),
    ("2.3", "3.0", "0.015871", "0.014371"),
)
# Jancso et al. 1977, HEPData ins119346, Table 4: <eta> at sqrt(s) = 53 GeV
JANCSO = ("53.0", "0.92", "0.58")
# Acharya et al. (ALICE) 2018, Table 6 (p. 20): sqrt(s) [TeV], <p_T> of the
# eta [GeV/c], eta/pi0 and its statistical, systematic and fit errors
ALICE_T6 = (
    ("8", "0.929", "0.050", ("0.010", "0.022", "0.008")),
    ("2.76", "0.647", "0.139", ("0.028", "0.040", "0.061")),
)
ALICE_T6_PAGE = 20
ALICE_T6_CAPTION = "Table 6: The mean transverse momenta, ⟨pT⟩, and integrated"
# Each energy has a block of the table, and each block starts with this row.
ALICE_T6_HEAD = "√s = {} TeV ⟨pT⟩ (GeV/c) dN/dy|y ≈ 0 Fextpol"


def alice_block(k):
    """Table 6 prints the two energies one below the other, with the same
    row labels. So the check looks for a row only in the block of its
    energy."""
    rs, pt, val, errs = ALICE_T6[k]
    what = f"the PDF prints the rows of the eta at {rs} TeV in Table 6 (p. 20)"
    text = pdf.page_text(ALICE_FILE, ALICE_T6_PAGE)
    if text is None:
        return absent(what, ALICE_FILE)
    text = pdf.flat(text)
    head = pdf.flat(ALICE_T6_HEAD.format(rs))
    block = text.partition(head)[2].split("√s=")[0]
    rows = (
        f"η {pt} ±",
        "η/π0 {} ± {}(stat) ± {}(sys) ± {}(fit sys)".format(val, *errs),
    )
    lost = [r for r in rows if pdf.flat(r) not in block]
    return Result(
        what,
        text.count(head) == 1 and not lost,
        f"p. {ALICE_T6_PAGE} of {ALICE_FILE}"
        if text.count(head) == 1 and not lost
        else f"not in the block: {' | '.join(lost)}",
    )


# Bergdolt et al. 1993, HEPData ins364575, Table 1: T_p [MeV], sigma(pp -> pp
# eta) [nb] and its error
BERGDOLT = (
    ("1260.0", "90.0", "15.0"),
    ("1265.0", "790.0", "120.0"),
    ("1300.0", "3460.0", "690.0"),
)
# Balestra et al. (DISTO) 2004, HEPData ins653991, Table 6: T_p [GeV] and
# 4 pi d sigma/d Omega [mub] with its error in the ten bins of cos theta of the
# eta, 0.05 ... 0.95
DISTO_T6 = (
    (
        "2.15",
        ("97", "96", "95", "95", "90", "85", "88", "77", "69", "58"),
        ("10", "10", "11", "12", "12", "12", "13", "12", "11", "10"),
    ),
    (
        "2.5",
        ("142", "135", "112", "112", "115", "105", "117", "108", "101", "104"),
        ("14", "15", "13", "14", "15", "15", "17", "17", "16", "17"),
    ),
    (
        "2.85",
        ("141", "122", "138", "141", "136", "137", "129", "133", "140", "133"),
        ("14", "13", "16", "18", "18", "19", "19", "21", "23", "22"),
    ),
)
# PDG 2026, eta listing p. 1: the width, 1.31 +- 0.05 keV (OUR FIT)
PDG_WIDTH_KEV = "1.31"
PDG_WIDTH_ERROR_KEV = "0.05"
# The listing prints the width in the first row under this heading.
PDG_WIDTH_HEAD = "η WIDTH"
PDG_WIDTH_ROW = "VALUE (keV) DOCUMENT ID {} OUR FIT"
HBAR_EV_S = sp.Rational("6.582119569e-16")  # CODATA, exact in SI

CONST = mojo_constants.read(
    ("MASS_P", "MASS_N", "MASS_ETA", "MASS_PI0", "MASS_PI", "MASS_E")
)
MP, MN, META, MPI0, MPI, MEL = (
    float(CONST[k])
    for k in ("MASS_P", "MASS_N", "MASS_ETA", "MASS_PI0", "MASS_PI", "MASS_E")
)
MASS = {
    "pi+": MPI,
    "pi-": MPI,
    "pi0": MPI0,
    "gamma": 0.0,
    "e+": MEL,
    "e-": MEL,
}
NAMES = {
    r"$\pi^+$": "pi+",
    r"$\pi^-$": "pi-",
    r"$\pi^0$": "pi0",
    r"$\gamma$": "gamma",
    r"$\mathrm e^+\mathrm e^-$ pairs": "ee",
}
KEPT = ("pi+", "pi-", "pi0", "gamma")
WORDS = {"six": 6, "ten": 10, "nine": 9, "eight": 8, "three": 3}
E_T = 100.0  # GeV, the E_t of the page (check_lowfit checks it)


def number(text):
    return float(text.replace("−", "-"))


def plab_to_E(p):
    return math.hypot(p, MP)


def s_of(E):
    return 2 * MP * MP + 2 * MP * E


def find(pattern, pin):
    m = re.search(pattern, L.line(pin))
    if m is None:
        raise LookupError(f"{pattern} not in the line of {pin}")
    return m.groups()


# =========================================== photo-hadronic interactions
PG_STEPS_HEAD = (
    r"| $\epsilon_r$ [GeV] | $\gamma\mathrm p \to \eta\mathrm p$ | "
    r"$\gamma\mathrm n \to \eta\mathrm n$ |"
)
PG_DATA_HEAD = r"| Data | $\epsilon_r$ [GeV] | Points | HEPData |"
PG_S_PIN = r"s = m_N^2 + 2m_N\epsilon_r"
PG_SOURCE_PIN = r"E_\eta\thinspace Q_\eta(E_\eta) = \sum_{c,N}"
PG_GRID_PIN = r"So the steps make no $\eta$ from nucleons below"
PG_TYPES_PIN = r"M_l^\eta = r_N\left(M_l + M_h\right) - r_E M_h"
PG_TYPES_HEAD = (
    r"| Type, $\epsilon_r$ [GeV] | $\sigma$ [μb] | $M_l^\eta$, $\chi_l^\eta$ | "
    r"$M_h^\eta$, $\chi_h$ |"
)
# Hümmer et al. 2010, TeX: the row of N(1535) of their Table 2 (M, Gamma,
# sigma_0, eps_th, w and the total B_out of the interaction types 1-3)
HUEMMER_N1535 = (
    r"$N_{\mathrm{IT}}(1535)$ & $1.525$ & $0.10$  & $6.948$  & $0.152$ & "
    r"$0.38$ & 45\% & - & -   \\"
)
# Mücke et al. 2000, TeX: the row of N(1535) of their Table 2 (M, Gamma,
# 10^3 b_gamma^+, sigma_0^+, sigma_max^+, ...), its definition of sigma_max,
# and the decays of N(1535) in their Table 4
SOPHIA_T2 = (
    r"$N(1535)$ & 1.525 & 0.10 & 2.5 & 6.948 & 27.244 & 2.5 & 6.928 &",
    r"$\sigma_{\rm max} = 4 m_N^2 M^2 \sigma_0/(M^2 - m_N^2)^2$",
)
SOPHIA_T4 = (
    r"N(1535) & x$<$0.71 & x$\ge$0.71 & total \\\hline "
    r"fraction & 31\% & 69\% & \\\hline "
    r"N$\pi$ & 100\% & 25\% & 45\%\\ "
    r"N$\eta$ & - & 75\% & 55\%\\"
)
SOPHIA_N1535 = ("1.525", "6.948", "27.244")  # M [GeV], sigma_0, sigma_max
SOPHIA_DECAYS = (
    r"decays of all unstable particles are carried out in the {\sc Sybill} "
    r"routine {\tt DECSIB}."
)
# Agakishiev et al. (HADES) 2012, TeX: the beam, and the head and the first two
# cells of Table 1 (PYTHIA's extrapolation, and UrQMD's in brackets)
HADES_T_P = 3.5
HADES_BEAM = r"in p+p interactions at 3.5 GeV beam kinetic energy"
HADES_T1 = (
    r"\hline\hline  & $\pi^{o}$ & $\eta$ & $\Delta^{o,+}$ & $\rho$ & "
    r"$\omega$ \\",
    r"\hline  $\sigma_{i}$ [mb]: & 18$\pm$ 2.7 (16 $\pm$ 2.6) &  "
    r"1.14$\pm$0.2 (0.93$\pm$ 0.14)&",
)
HADES_PI0, HADES_ETA = ("18", "2.7"), ("1.14", "0.2")
# Braunschweig et al. 1970, HEPData ins63065, Tables 1 and 2: "Axis error
# includes +- 19/19 contribution."
BRAUNSCHWEIG_NORM = "19"
PG_RECORDS = (
    ("ins860725", "Table1", "MCNICOLL"),
    ("ins836340", "Table55", "CREDE09"),
    ("ins633776", "Table1", "CREDE05"),
    ("ins63065", "Table1", "BRAUNSCHWEIG_4"),
    ("ins63065", "Table2", "BRAUNSCHWEIG_6"),
)


def measured():
    return L.measured("eta_photoproduction")


def pg_n1535_results():
    D = measured()
    b_h, b_s, smax_t, peak_t, mp_t, ep_t = find(
        r"Their Table 2 gives the resonance N\(1535\) the branching ratio "
        r"(\d+) % into their pion channel\. In SOPHIA, N\(1535\) also decays "
        r"into a nucleon and an \$\\eta\$ \(\$\\mathrm N\\eta\$\), with "
        r"(\d+) % .* SOPHIA's N\(1535\) peaks "
        r"at (\d+\.\d+) μb on a proton .* So its \$\\mathrm N\\eta\$ branch "
        r"peaks at (\d+\.\d) μb\. The measured \$\\gamma\\mathrm p \\to "
        r"\\eta\\mathrm p\$ peaks at (\d+\.\d) μb, at the photon energy "
        r"\$\\epsilon_r\$ = (\d\.\d+) GeV in the rest frame",
        r"Their Table 2 gives the resonance N(1535)",
    )
    M_, s0, smax = (float(v) for v in SOPHIA_N1535)
    formula = 4 * MP**2 * M_**2 * s0 / (M_**2 - MP**2) ** 2
    E = np.linspace(0.709, 0.9, 19101)
    s = D.sigma_p(E)
    i = int(np.argmax(s))
    return [
        Result(
            f"Hümmer et al.'s N(1535): {b_h} % (Table 2); SOPHIA's: N eta "
            f"{b_s} % (Table 4), sigma_max {smax_t} mubarn (Table 2)",
            b_h == "45" and b_s == "55" and smax_t == SOPHIA_N1535[2],
            "as transcribed",
        ),
        Result(
            "sigma_max from SOPHIA's definition, with the proton mass, "
            "within 1e-3 of their 27.244 mubarn",
            abs(formula / smax - 1) < 1e-3,
            f"{formula:.4f} mubarn",
        ),
        Result(
            f"the N eta branch peaks at {peak_t} mubarn = {b_s} % of "
            f"{smax_t}; the data peak at {mp_t} mubarn at {ep_t} GeV",
            rounds_to(0.01 * int(b_s) * smax, peak_t)
            and rounds_to(s[i], mp_t)
            and rounds_to(E[i], ep_t),
            f"{0.01 * int(b_s) * smax:.4f}; {s[i]:.4f} at {E[i]:.4f} GeV",
        ),
    ]


@derivation("eta.pg_n1535")
def check_pg_n1535():
    """Hümmer et al. keep the pion branch of SOPHIA's N(1535) and leave out
    its N eta branch. That branch peaks where the measured gamma p -> eta p
    does, at about its height, so the code's eta count nothing twice."""
    out = [
        in_source(
            "Hümmer et al.'s Table 2: N(1535), 45 % into interaction type 1",
            HUEMMER,
            HUEMMER_N1535,
        ),
        in_source(
            "Mücke et al.'s Table 2 (N(1535), sigma_max) and Table 4 (its "
            "decays)",
            SOPHIA,
            *SOPHIA_T2,
            SOPHIA_T4,
        ),
    ]
    out += pg_n1535_results()
    return out


def readme_pg_steps():
    rows = []
    for cells in L.table(PG_STEPS_HEAD):
        lo, hi = re.fullmatch(r"([\d.]+)–([\d.]+)", cells[0]).groups()
        p, n = (
            re.fullmatch(r"([\d.]+) μb, (?:\$\\chi = )?([\d.]+)\$?", c).groups()
            for c in cells[1:]
        )
        rows.append((lo, hi, p[0], n[0], p[1], n[1]))
    return rows


def pg_steps_results():
    D = measured()
    rows = readme_pg_steps()
    table = D.steps_table()
    bad = [
        f"{r[0]}-{r[1]}: README {r[2:]}, data "
        + ", ".join(f"{v:.5f}" for v in t)
        for r, t in zip(rows, table)
        if not all(rounds_to(v, c) for v, c in zip(t, r[2:]))
    ]
    th_p, th_n = find(
        r"The thresholds are \$\\epsilon_r\$ = (\d\.\d+) GeV for the proton "
        r"and (\d\.\d+) GeV for the neutron\.",
        r"The thresholds are $\epsilon_r$",
    )
    (top_t,) = find(r"the last step ends at (\d+) GeV", r"the last step ends")
    edges = [(float(r[0]), float(r[1])) for r in rows]
    return [
        Result(
            "the steps of eps_r = eta_photoproduction.STEPS",
            edges == D.STEPS and len(rows) == len(table),
            f"{len(rows)} steps",
        ),
        Result(
            "every cell: sigma_p, sigma_n, chi_p and chi_n rounded as printed",
            not bad,
            "; ".join(bad) or f"{4 * len(rows)} cells",
        ),
        Result(
            f"thresholds {th_p} (p) and {th_n} (n) GeV; the first step starts "
            f"above both, the last ends at {top_t} GeV",
            rounds_to(D.threshold(MP), th_p)
            and rounds_to(D.threshold(MN), th_n)
            and edges[0][0] > max(D.threshold(MP), D.threshold(MN))
            and edges[-1][1] == float(top_t),
            f"{D.threshold(MP):.6f}, {D.threshold(MN):.6f}",
        ),
    ]


@derivation("eta.pg_steps")
def check_pg_steps():
    """The steps of gamma N -> eta N are the means of the measured cross
    sections over the steps, and their chi the means weighted by them
    (tests/support/measured/eta_photoproduction.py)."""
    return pg_steps_results()


def pg_chi_parts():
    meta = sp.Symbol("m_eta", positive=True)
    eq = L.display(PG_S_PIN)
    s_page = L.to_sympy(
        L.sides(L.part(eq, "s ="))[1], {"m_N": KP.mN, r"\epsilon_r": KP.er}
    )
    s_ = sp.Symbol("s", positive=True)
    chi_page = L.to_sympy(
        L.sides(L.part(eq, r"\chi ="))[1],
        {"s": s_, "m_N": KP.mN, r"m_\eta": meta},
    )
    return chi_page, s_page, s_, meta


def pg_chi_results():
    chi_page, s_page, s_, meta = pg_chi_parts()
    kaon = KP.readme_chi(s_, sp.Symbol("beta", positive=True), sp.pi / 2).subs(
        {KP.mY: KP.mN, KP.mK: meta}
    )
    f = sp.lambdify(
        (KP.mN, KP.er), chi_page.subs(s_, s_page).subs(meta, META), "numpy"
    )
    D = measured()
    E = np.linspace(0.71, 5.0, 50)
    worst = worst_of(
        np.max(np.abs(f(m, E) / D.chi(E, m) - 1.0)) for m in (MP, MN)
    )
    return [
        exact(
            "chi = the kaon page's two-body chi at <cos theta> = 0, with "
            "m_Y -> m_N and m_K -> m_eta",
            chi_page - kaon,
        ),
        exact("s = the kaon page's s", s_page - KP.readme_s()),
        Result(
            "eta_photoproduction.chi is the page's chi (p and n, 0.71-5 GeV)",
            worst < 1e-13,
            f"largest relative difference {worst:.1e}",
        ),
    ]


@derivation("eta.pg_chi")
def check_pg_chi():
    """An eta of gamma N -> eta N takes the energy fraction of a two-body kaon
    at <cos theta> = 0 (kaon page, kp.chi). The nucleon stands for the hyperon
    and the eta for the kaon."""
    return pg_chi_results()


def readme_pg_data():
    out = []
    for cells in L.table(PG_DATA_HEAD):
        who, year = re.match(r"(.+?) \((\d{4})\), ", cells[0]).groups()
        lo, hi = re.fullmatch(r"([\d.]+)–([\d.]+)", cells[1]).groups()
        ins, tab = re.fullmatch(r"(ins\d+), Table (\d+)", cells[3]).groups()
        out.append((f"{who} {year}", lo, hi, cells[2], ins, tab))
    return out


def record_rows(ins, table):
    rec = L.hepdata(ins)
    if rec is None or table not in rec:
        return None
    return [[float(v.rstrip("%")) for v in r] for r in rec[table][0][2]]


def pg_records_results():
    """The comparison allows 1e-9 of a value, because the record's bin
    centers have rounding noise (for example 1002.5999999999999 MeV)."""
    D = measured()
    out = []
    cols = {"MCNICOLL": (0, 6, 7), "CREDE09": (0, 6, 7, 9)}
    for ins, table, name in PG_RECORDS:
        rows = record_rows(ins, table)
        what = f"{name}: HEPData {ins} {table}"
        if rows is None:
            out.append(absent(what, f"HEPData-{ins}", L.HEPDATA))
            continue
        c = cols.get(name, (0, 3, 4) if name == "CREDE05" else (0, 1, 2))
        mine = getattr(D, name)
        ok = len(rows) == len(mine) and all(
            np.allclose([r[k] for k in c], m, rtol=1e-9, atol=0)
            for r, m in zip(rows, mine)
        )
        out.append(Result(what, ok, f"{len(rows)} rows"))
    p, n = (
        record_rows("ins1308107", "gp-tcs"),
        record_rows("ins1308107", "gn-tcs"),
    )
    what = "WERTHMUELLER: HEPData ins1308107 gp-tcs and gn-tcs"
    if p is None or n is None:
        out.append(absent(what, "HEPData-ins1308107", L.HEPDATA))
    else:
        ok = len(p) == len(n) == len(D.WERTHMUELLER) and all(
            np.allclose([a[0], a[1], a[2], b[1], b[2]], m, rtol=1e-9, atol=0)
            and a[0] == b[0]
            for a, b, m in zip(p, n, D.WERTHMUELLER)
        )
        out.append(Result(what, ok, f"{len(p)} bins of W"))
    return out


def pg_data_results():
    D = measured()
    out = []
    rows = readme_pg_data()
    sets = dict(D.proton_sets())
    bad = []
    for name, lo, hi, npts, ins, tab in rows:
        pts = sets.get(name)
        if (
            pts is None
            or not (rounds_to(pts[0][0], lo) and rounds_to(pts[-1][0], hi))
            or len(pts) != int(npts)
        ):
            bad.append(name)
    names = {
        "McNicoll et al. 2010": ("ins860725", "1"),
        "Crede et al. 2009": ("ins836340", "55"),
        "Crede et al. 2005": ("ins633776", "1"),
    }
    out.append(
        Result(
            "the data sets of gamma p -> eta p: their ranges, points and "
            "records",
            not bad
            and [r[0] for r in rows] == list(sets)
            and all(names[r[0]] == (r[4], r[5]) for r in rows),
            ", ".join(bad) or f"{len(rows)} sets",
        )
    )
    n, lnA, top = D.power_law()
    last = max(p[-1][0] for p in sets.values())
    top_t, n_t, k_t = find(
        r"Above (\d\.\d+) GeV, where the data end, the cross section falls as "
        r"a power law of the photon energy \$E\$, "
        r"\$\\propto E\^\{(-\d\.\d+)\}\$\. The law is fitted to the (\d+) points of the last GeV of data\.",
        r"where the data end, the cross section falls as a power law",
    )
    out.append(
        Result(
            f"above {top_t} GeV, E^{n_t}: the fit to the {k_t} points of the "
            "last GeV",
            rounds_to(last, top_t)
            and rounds_to(n, n_t)
            and len(top) == int(k_t),
            f"exponent {n:.4f}, {len(top)} points",
        )
    )
    law = lambda E: math.exp(lnA) * E**n
    t4, t6, i4, i6, p4, p6, norm_t = find(
        r"They measured up to \$\\vert t\\vert\$ = (\d\.\d+) GeV² at 4 GeV "
        r"and (\d\.\d+) GeV² at 6 GeV\. Over these ranges, their "
        r"\$d\\sigma/dt\$ integrates to (\d\.\d+) and (\d\.\d+) μb\. These "
        r"values lie (\d+) % and (\d+) % below the power law\. Their "
        r"normalization has an error of (\d+) %\.",
        r"They measured up to $\vert t\vert$",
    )
    b4 = D.braunschweig_integral(D.BRAUNSCHWEIG_4)
    b6 = D.braunschweig_integral(D.BRAUNSCHWEIG_6)
    out.append(
        Result(
            f"Braunschweig et al.: |t| up to {t4} and {t6} GeV^2, integrals "
            f"{i4} and {i6} mubarn, {p4} % and {p6} % below the law, "
            f"normalization {norm_t} %",
            rounds_to(D.BRAUNSCHWEIG_4[-1][0], t4)
            and rounds_to(D.BRAUNSCHWEIG_6[-1][0], t6)
            and rounds_to(b4, i4)
            and rounds_to(b6, i6)
            and rounds_to(100 * (1 - b4 / law(4.0)), p4)
            and rounds_to(100 * (1 - b6 / law(6.0)), p6)
            and norm_t == BRAUNSCHWEIG_NORM,
            f"{b4:.4f}, {b6:.4f}; law {law(4.0):.4f}, {law(6.0):.4f}",
        )
    )
    return out


@derivation("eta.pg_data")
def check_pg_data():
    """The page's data sets of gamma p -> eta p are those of the data module,
    which holds their HEPData records. Above the data, the power law is the
    fit to their last GeV. Braunschweig et al.'s d sigma/dt at 4 and 6 GeV,
    integrated over the |t| that they measured, lies below it by the page's
    shares."""
    out = pg_records_results() + pg_data_results()
    rec = record_rows("ins63065", "Table1")
    if rec is not None:
        path = sorted(L.HEPDATA.glob("HEPData-ins63065-v*csv.tgz"))[-1]
        import tarfile

        with tarfile.open(path) as t:
            text = "".join(
                t.extractfile(m).read().decode()
                for m in t.getmembers()
                if m.name.endswith(".csv")
            )
        out.append(
            Result(
                f"Braunschweig et al.'s normalization error, "
                f"{BRAUNSCHWEIG_NORM} %, in both tables of the record",
                text.count(
                    f"Axis error includes +- {BRAUNSCHWEIG_NORM}/"
                    f"{BRAUNSCHWEIG_NORM} contribution."
                )
                == 2,
                "#: description of Tables 1 and 2",
            )
        )
    return out


def pg_ratio_results():
    D = measured()
    W = np.array([w for w, *_ in D.WERTHMUELLER])
    R = np.array([n / p for _, p, _, n, _ in D.WERTHMUELLER])
    nb_t, w0_t, w1_t = find(
        r"Their (\d+) bins run from \$W\$ = (\d\.\d+) to (\d\.\d+) GeV",
        r"Their 44 bins run from",
    )
    e0_t, e1_t = find(
        r"meets photons of \$\\epsilon_r\$ = (\d\.\d+)–(\d\.\d+) GeV",
        r"A proton of these $W$ meets photons",
    )
    r0_t, r6_t, r2_t = find(
        r"\$R\$ is that of the first bin, (\d\.\d+)\. Above their last bin, "
        r"\$R\$ is the ratio of their mean cross sections over their last 0\.6 "
        r"GeV, (\d\.\d+)\. .* Over their last 0\.2 GeV, this ratio is "
        r"(\d\.\d+)\.",
        r"$R$ is that of the first bin",
    )
    rpk_t, wpk_t = find(
        r"has a narrow peak that the proton lacks, and \$R\$ reaches "
        r"(\d\.\d+) at \$W\$ = (\d\.\d+) GeV\.",
        r"has a narrow peak that the proton lacks",
    )
    r6, r2 = D.last_ratio()
    E = D.photon_energy(W)
    table = D.steps_table()
    k = [i for i, (a, b) in enumerate(D.STEPS) if (a, b) == (1.0, 1.25)]
    larger = [i for i, t in enumerate(table) if t[1] > t[0]]
    return [
        Result(
            f"{nb_t} bins of W from {w0_t} to {w1_t} GeV: eps_r {e0_t}-{e1_t} "
            "GeV for a proton",
            len(W) == int(nb_t)
            and rounds_to(W[0], w0_t)
            and rounds_to(W[-1], w1_t)
            and rounds_to(E[0], e0_t)
            and rounds_to(E[-1], e1_t),
            f"{E[0]:.5f}-{E[-1]:.5f} GeV",
        ),
        Result(
            f"R: {r0_t} below the first bin, {r6_t} above the last (last 0.6 "
            f"GeV; {r2_t} over the last 0.2 GeV)",
            rounds_to(R[0], r0_t)
            and rounds_to(r6, r6_t)
            and rounds_to(r2, r2_t),
            f"{R[0]:.5f}, {r6:.5f}, {r2:.5f}",
        ),
        Result(
            f"R peaks at {rpk_t}, at W = {wpk_t} GeV, and only in the step "
            "1.0-1.25 GeV does sigma_n exceed sigma_p",
            rounds_to(R.max(), rpk_t)
            and rounds_to(W[np.argmax(R)], wpk_t)
            and larger == k,
            f"peak at W = {W[np.argmax(R)]} GeV, R = {R.max():.3f}",
        ),
    ]


@derivation("eta.pg_ratio")
def check_pg_ratio():
    """The neutron's cross section is the proton's times the ratio that
    Werthmüller et al. measured, extrapolated as rule 3 of the kaon page."""
    return pg_ratio_results()


# ------------------------------------------------------ the multi-pion types
def page_ratios():
    rN, _ = find(
        r"So am3_mojo takes \$r_N\$ = (0\.\d+), with an error of (0\.\d+)\.",
        r"So am3_mojo takes $r_N$",
    )
    (rE,) = find(
        r"So am3_mojo takes \$r_E\$ = (0\.\d+)\.", r"So am3_mojo takes $r_E$"
    )
    return float(rN), float(rE)


def ratio(a, b):
    a, b = [[float(v) for v in x] for x in (a, b)]
    r = a[0] / b[0]
    return r, r * math.hypot(a[1] / a[0], b[1] / b[0])


def contiguous_bins(rows, first):
    """The bins of a spectrum d sigma/dx_F of the record follow each other
    from `first` on around its centers. The record's half widths are 1, 100,
    1000 or 10^4 times theirs."""
    out, lo = [], first
    for a, b, v, e in rows:
        a, b = float(a), float(b)
        hi = a + b - lo
        wrong = math.log10((b - a) / (hi - lo))
        assert abs(wrong - round(wrong)) < 1e-3, (a, b)
        out.append((lo, hi, float(v), float(e)))
        lo = hi
    return out


def x_weighted(bins):
    return (
        sum((lo + hi) / 2 * (hi - lo) * v for lo, hi, v, _ in bins),
        math.sqrt(
            sum(((lo + hi) / 2 * (hi - lo) * e) ** 2 for lo, hi, _, e in bins)
        ),
    )


def cm_energy(bins, per_collision, m, pt2_bins):
    """All mesons have the mean transverse mass of their d sigma/dp_T^2. The
    mesons below the first bin of x_F are what NA27's multiplicity leaves,
    half way to that bin."""
    num = sum(
        v * quad(lambda q: math.sqrt(m * m + q), lo, hi)[0]
        for lo, hi, v, _ in pt2_bins
    )
    mT = num / sum(v * (hi - lo) for lo, hi, v, _ in pt2_bins)
    s = s_of(plab_to_E(NA27_PLAB))
    p = math.sqrt(s / 4 - MP * MP)
    parts = [((lo + hi) / 2, (hi - lo) * v) for lo, hi, v, _ in bins]
    all_ = float(per_collision) * float(NA27_SIGMA_INEL) / 2
    parts.append((bins[0][0] / 2, all_ - sum(w for _, w in parts)))
    return sum(w * math.hypot(mT, x * p) for x, w in parts)


def pg_ratios_results():
    rN, rE = page_ratios()
    n_e, e_e, n_p, e_p = find(
        r"Per collision, NA27 find (0\.\d+) ± (0\.\d+) \$\\eta\$ and "
        r"(\d\.\d+) ± (\d\.\d+) \$\\pi\^0\$ \(their Table 4\)\.",
        r"Per collision, NA27 find",
    )
    r, dr = ratio(NA27_ETA, NA27_PI0)
    (dr_t,) = find(
        r"\$r_N\$ = 0\.\d+, with an error of (0\.\d+)\.",
        r"So am3_mojo takes $r_N$",
    )
    out = [
        Result(
            f"r_N = {rN} ± {dr_t} from NA27's Table 4",
            (n_e, e_e) == NA27_ETA
            and (n_p, e_p) == NA27_PI0
            and rounds_to(r, str(rN))
            and rounds_to(dr, dr_t),
            f"{r:.5f} ± {dr:.5f}",
        )
    ]
    sums_t = find(
        r"Weighted with \$x_F\$, the spectra add up to (0\.\d+) mb for the "
        r"\$\\eta\$ above \$x_F\$ = (0\.\d+) and to (\d\.\d+) mb for the "
        r"\$\\pi\^0\$ above (0\.\d+)\. Their ratio is (0\.\d+) ± (0\.\d+)\.",
        r"Weighted with $x_F$, the spectra add up to",
    )
    (cm_t,) = find(
        r"With it, the ratio of the energies is (0\.\d+)\.",
        r"With it, the ratio of the energies is",
    )
    what = "r_E from NA27's spectra (HEPData ins314091, Tables 2, 6, 54, 58)"
    rows = {t: L.hepdata_yaml("ins314091", f"Table{t}") for t in (2, 6, 54, 58)}
    if None in rows.values():
        return out + [absent(what, "HEPData-ins314091", L.HEPDATA)]
    eta, pi0 = (
        contiguous_bins(rows[t], float(first))
        for t, first in ((6, sums_t[1]), (2, sums_t[3]))
    )
    x_eta, x_pi0 = x_weighted(eta), x_weighted(pi0)
    q, dq = ratio(x_eta, x_pi0)
    cm = cm_energy(eta, NA27_ETA[0], META, record_bins(rows[58])[0])
    cm /= cm_energy(pi0, NA27_PI0[0], MPI0, record_bins(rows[54])[0])
    return out + [
        Result(
            "the transcribed Tables 6 and 58 are the record's",
            rows[6] == NA27_T6 and rows[58] == NA27_T58,
            f"{len(NA27_T6)} and {len(NA27_T58)} bins",
        ),
        Result(
            "the bins of both spectra end at x_F = 1",
            abs(eta[-1][1] - 1) < 1e-6 and abs(pi0[-1][1] - 1) < 1e-6,
            f"{len(eta)} and {len(pi0)} bins",
        ),
        Result(
            f"{what}: {sums_t[4]} ± {sums_t[5]} in x_F, {cm_t} in energy; "
            f"r_E = {rE} lies between them",
            rounds_to(x_eta[0], sums_t[0])
            and rounds_to(x_pi0[0], sums_t[2])
            and rounds_to(q, sums_t[4])
            and rounds_to(dq, sums_t[5])
            and rounds_to(cm, cm_t)
            and cm < rE < q,
            f"{x_eta[0]:.4f} / {x_pi0[0]:.4f} = {q:.5f} ± {dq:.5f}; {cm:.5f}",
        ),
    ]


def other_ratios_results():
    rN, _ = page_ratios()
    rs_t, e_t, de_t, p_t, dp_t, lo_t, r_t, dr_t, z_t, hi_t, za_t = find(
        r"At \$\\sqrt\{s\}\$ = (\d\.\d+) GeV, .* "
        r"measured (\d\.\d+) ± (\d\.\d+) mb for the \$\\eta\$ "
        r"and (\d+) ± (\d\.\d+) mb for the \$\\pi\^0\$ .* "
        r"M4 starts at \$\\sqrt\{s\}\$ = (\d\.\d+) GeV\. HADES's ratio is "
        r"(\d\.\d+) ± (\d\.\d+), "
        r"(\d\.\d+) standard deviation below \$r_N\$\. "
        r"M7 ends at \$\\sqrt\{s\}\$ = (\d\.\d+) TeV\. .* lie within (\d\.\d+) "
        r"standard deviations of \$r_N\$\.",
        r"Data at other energies agree with $r_N$.",
    )
    r, dr = ratio(HADES_ETA, HADES_PI0)
    W = lambda eps: math.sqrt(MP * MP + 2 * MP * eps)
    types = pg_types()
    pulls = [
        abs(float(v) - rN) / math.hypot(*[float(e) for e in errs])
        for _, _, v, errs in ALICE_T6
    ]
    return [
        Result(
            f"HADES at sqrt(s) = {rs_t} GeV: {r_t} ± {dr_t}, {z_t} standard "
            "deviation below r_N",
            (e_t, de_t) == HADES_ETA
            and (p_t, dp_t) == HADES_PI0
            and rounds_to(math.sqrt(s_of(HADES_T_P + MP)), rs_t)
            and rounds_to(r, r_t)
            and rounds_to(dr, dr_t)
            and rounds_to((rN - r) / dr, z_t),
            f"{r:.5f} ± {dr:.5f}",
        ),
        Result(
            f"M4 starts at {lo_t} GeV, M7 ends at {hi_t} TeV; ALICE's ratios "
            f"lie within {za_t} standard deviations of r_N",
            rounds_to(W(types["M4"][0]), lo_t)
            and rounds_to(1e-3 * W(types["M7"][1]), hi_t)
            and rounds_to(max(pulls), za_t),
            ", ".join(f"{p:.3f}" for p in pulls),
        ),
    ]


@derivation("eta.pg_ratios")
def check_pg_ratios():
    """The two ratios follow from NA27's eta and pi0, which one experiment
    measured in the same collisions. HADES measured both mesons at the energy
    where M4 starts, and ALICE at those where M7 ends. Both agree with the
    ratio of the numbers."""
    out = [
        na27_row(
            "the scan of NA27 prints the eta per collision (Table 4, p. 12)",
            NA27_ROW_ETA,
            None,
            pm(*NA27_ETA),
        ),
        na27_row(
            "the scan of NA27 prints the pi0 per collision (Table 4, p. 12)",
            NA27_ROW_PI0,
            None,
            pm(*NA27_PI0),
        ),
        in_source(
            "Agakishiev et al.'s beam and Table 1 (pi0 and eta)",
            HADES,
            HADES_BEAM,
            *HADES_T1,
        ),
        in_source(
            "Mücke et al. let all unstable particles decay",
            SOPHIA,
            SOPHIA_DECAYS,
        ),
    ]
    return out + pg_ratios_results() + other_ratios_results()


def huemmer_types():
    out = {}
    for k, row in enumerate(production.H_T6):
        c = [v.strip() for v in row.rstrip(" \\").split("&")]
        if k >= 6:
            n = [float(v) for v in c[6:12]]
            out.setdefault(f"M{k // 2 + 1}", []).append(
                (float(c[4]), n[:3], n[3:])
            )
    return out


def pg_types():
    Ml, Mh, cl, ch, rN, rE, Me = sp.symbols(
        "M_l M_h chi_l chi_h r_N r_E M_e", positive=True
    )
    tok = {
        r"M_l^\eta": Me,
        "M_l": Ml,
        "M_h": Mh,
        r"\chi_l": cl,
        "r_N": rN,
        "r_E": rE,
    }
    low, frac = (
        L.to_sympy(L.sides(p)[1], tok) for p in L.parts(L.display(PG_TYPES_PIN))
    )
    f = sp.lambdify((Ml, Mh, cl, rN, rE), (low, frac.subs(Me, low)))
    T6 = production.table6()
    out = {}
    for name, parts in huemmer_types().items():
        t = T6[int(name[1]) - 1]
        (c_l, p_l, _), (c_h, p_h, _) = parts
        n, chi = f(p_l[0], p_h[0], c_l, *page_ratios())
        top = 5e6 if t["hi"] == sp.oo else float(t["hi"])
        lead = page_ratios()[1] * p_h[0]
        out[name] = (
            float(t["lo"]),
            top,
            float(t["sigma"]),
            (n, chi),
            (lead, c_h),
        )
    return out


def readme_pg_types():
    out = {}
    for cells in L.table(PG_TYPES_HEAD):
        name, lo, hi = re.fullmatch(
            r"(M\d), \$?(\d+)(?:–|\\text\{–\})(\d+|5 \\times 10\^6\$)", cells[0]
        ).groups()
        hi = "5e6" if hi.startswith("5 ") else hi
        out[name] = (lo, hi, cells[1], *[c.split(", ") for c in cells[2:]])
    return out


def pg_types_results():
    page, mine = readme_pg_types(), pg_types()
    bad = [
        name
        for name, (lo, hi, sig, low, lead) in mine.items()
        if name not in page
        or [float(v) for v in page[name][:3]] != [lo, hi, sig]
        or not all(rounds_to(v, c) for v, c in zip(low, page[name][3]))
        or not all(rounds_to(v, c) for v, c in zip(lead, page[name][4]))
    ]
    rN, rE = page_ratios()
    worst = 0.0
    equal = True
    for name, parts in huemmer_types().items():
        (c_l, p_l, n_l), (c_h, p_h, n_h) = parts
        low, lead = mine[name][3:]
        number = rN * (p_l[0] + p_h[0])
        share = rE * (c_l * p_l[0] + c_h * p_h[0])
        worst = max(
            worst,
            abs((low[0] + lead[0]) / number - 1),
            abs((low[0] * low[1] + lead[0] * lead[1]) / share - 1),
        )
        equal &= p_l[0] == n_l[0] and p_h[0] == n_h[0]
    m3 = sum(float(production.H_T6[k].split("&")[6]) for k in (4, 5)) * float(
        production.table6()[2]["sigma"]
    )
    (m3_t,) = find(
        r"The ratio \$r_N\$ gives (\d\.\d) μb of \$\\eta\$ "
        r"for M3 \(1\.5–5 GeV\)\.",
        r"gives 7.0 μb of $\eta$ for M3",
    )
    return [
        Result(
            "every cell of the table: the ranges, the cross sections, the "
            "numbers and the energy fractions",
            not bad and len(page) == len(mine) == 4,
            ", ".join(bad) or f"{len(page)} types",
        ),
        Result(
            "a type's eta are r_N of its pi0 in number and r_E in energy",
            worst < 1e-14,
            f"largest relative difference {worst:.1e}",
        ),
        Result(
            "Table 6 has the same pi0 for a proton and a neutron",
            equal,
            "M4-M7",
        ),
        Result(
            f"r_N of the pi0 of M3 is {m3_t} mubarn",
            rounds_to(rN * m3, m3_t),
            f"{rN * m3:.4f} mubarn",
        ),
    ]


@derivation("eta.pg_types")
def check_pg_types():
    """The eta of the types follow from the two ratios and the pi0 of Hümmer
    et al.'s Table 6. The leading eta share the chi of the leading pi0. The
    low ones take the rest of the number and of the energy."""
    return [
        in_source(
            "Table 6 of Hümmer et al., as transcribed",
            HUEMMER,
            *production.H_T6,
        )
    ] + pg_types_results()


def pg_cut_results():
    cells = find(
        r"This is (\d\.\d), (\d\.\d), (\d\.\d) and (\d\.\d) % of the energy of "
        r"all pions of M4, M5, M6 and M7\.",
        r"The $\eta$ of a type take the energy",
    )
    ph_lo, ph_hi, ch_lo, ch_hi = find(
        r"The photons of these types then gain (\d\.\d)–(\d\.\d) % in energy, "
        r"and their charged pions lose (\d\.\d)–(\d\.\d) %\.",
        r"The photons of these types then gain",
    )
    P = products_per_eta()
    to_photons = P["gamma"][1] + P["pi0"][1]
    to_charged = P["pi+"][1] + P["pi-"][1]
    cuts, gain, loss = [], [], []
    for name, parts in huemmer_types().items():
        e0, ep, em = (sum(chi * n[k] for chi, n, _ in parts) for k in range(3))
        e = page_ratios()[1] * e0
        cut = e / (e0 + ep + em)
        cuts.append(100 * cut)
        gain.append(100 * (to_photons * e / e0 - cut))
        loss.append(100 * (cut - to_charged * e / (ep + em)))
    return [
        Result(
            f"the shares of the pions left out: {', '.join(cells)} %",
            all(rounds_to(c, t) for c, t in zip(cuts, cells)),
            ", ".join(f"{c:.3f}" for c in cuts),
        ),
        Result(
            f"photons +{ph_lo} to +{ph_hi} %, charged pions -{ch_lo} to "
            f"-{ch_hi} %",
            rounds_to(min(gain), ph_lo)
            and rounds_to(max(gain), ph_hi)
            and rounds_to(min(loss), ch_lo)
            and rounds_to(max(loss), ch_hi),
            f"{min(gain):.3f}-{max(gain):.3f}, {min(loss):.3f}-{max(loss):.3f}",
        ),
    ]


@derivation("eta.pg_cut")
def check_pg_cut():
    """The eta of a type take the place of a share of its pions. The pi0 that
    are left and the decays of the eta make the photons, and the pi+- of both
    are the charged pions."""
    return pg_cut_results()


def readme_pg_source():
    lhs, rhs = L.sides(L.parts(L.display(PG_SOURCE_PIN))[0])
    assert lhs == r"E_\eta\thinspace Q_\eta(E_\eta)", lhs
    tok = {r"\chi_{c,N}": KP.chi, r"E_\eta": KP.EK}
    EN_at = L.to_sympy(L.sides(rhs.split(r"\Big]_ {")[1][:-1])[1], tok)
    nn, tt = sp.symbols("N_N t_inv")
    bracket = L.to_sympy(
        L.between(rhs, r"\Big[", r"\Big]"),
        {"E_N": KP.E, "N_N": nn, "t_{c,N}^{-1}": tt},
    )
    prefix = L.between(rhs, "", r"\Big[").strip()
    assert prefix == r"\sum_{c,N} M_{c,N}\thinspace", rhs
    return KP.M * bracket.subs(
        {KP.E: EN_at, nn: KP.N(EN_at), tt: sp.Function("t")(EN_at)}
    )


def pg_source_results():
    return [
        exact(
            "E_eta Q_eta = the kaon page's E_K Q_K",
            readme_pg_source() - KP.readme_source_grid(),
        )
    ]


@derivation("eta.pg_source")
def check_pg_source():
    """The eta source per unit ln E is the kaon page's (kp.source_grid)."""
    return pg_source_results()


def grid_step():
    src = (
        latex.ROOT / "src" / "am3_mojo" / "model" / "arrays.mojo"
    ).read_text()
    return float(
        sp.Rational(re.search(r"self\.dlnE = ([^\s#]+)", src).group(1))
    )


def pg_grid_results():
    d = grid_step()
    chis = [float(c) for r in readme_pg_steps() for c in r[4:]]
    # The page shares the eta between the two hadron bins around its energy.
    # For the nucleon bin i, these are i + q (q < 0) and i + q + 1, with
    # q = floor(ln chi / d). So nucleons below the bin -q make no eta.
    floors = [math.exp(-math.floor(math.log(c) / d) * d) for c in chis]
    lo_t, hi_t = find(
        r"nucleons below (\d\.\d)–(\d\.\d) GeV, by step",
        PG_GRID_PIN,
    )
    return [
        Result(
            f"the lowest nucleons whose eta reach 1 GeV: {lo_t}-{hi_t} GeV "
            "over the steps' chi",
            rounds_to(min(floors), lo_t) and rounds_to(max(floors), hi_t),
            f"{min(floors):.4f}-{max(floors):.4f} GeV",
        )
    ]


@derivation("eta.pg_grid")
def check_pg_grid():
    """The hadron grid starts at 1 GeV. The eta of the nucleons below the
    page's energies fall below it, and the code drops them."""
    return pg_grid_results()


# ========================================================= pp collisions
# ------------------------------------------------------- the spectrum F_eta
F_PIN = r"F_\eta(x, E_p) = c_\eta\left(0.55 + 0.028\ln x\right)"
X, EP, CE, ME_ = sp.symbols("x E_p c_eta m_eta", positive=True)
FPI = sp.Function("F_pi")


def readme_F():
    return L.to_sympy(
        L.sides(L.display(F_PIN))[1],
        {"c_\\eta": CE, "x": X, "m_\\eta": ME_, "E_p": EP},
        {r"F_\pi": FPI},
    )


def kelner_eq13():
    rhs = KELNER_EQ13.split("=", 1)[1].replace(r"\,", " ")
    return L.to_sympy(rhs, {"x": X, "m_\\eta": ME_, "E_p": EP}, {r"F_\pi": FPI})


def page_c():
    return float(L.table(FIT_HEAD)[0][0])


def F_numeric():
    """F_pi is Kelner et al.'s (eq. 12, with the threshold factor of the pi0
    mass). The zeros for x E_p <= m_eta, for x >= 1 and where
    0.55 + 0.028 ln x <= 0 follow the page's text."""
    expr = readme_F().subs(ME_, sp.nsimplify(CONST["MASS_ETA"]))
    fhat = HYP.kelner_hat_np()

    def fpi(x, E):
        return fhat(x, E) * np.sqrt(1 - MPI0 / (x * E))

    f = sp.lambdify((X, EP, CE), expr, [{"F_pi": fpi}, "numpy"])

    def F(x, Ep, c):
        x = np.asarray(x, float)
        a = 0.55 + 0.028 * np.log(np.where(x > 0, x, 1.0))
        ok = (x * Ep > META) & (x < 1) & (a > 0)
        xs = np.where(ok, x, 0.5)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(ok, f(xs, Ep, c), 0.0)

    return F


def F_pi_numeric():
    """This F_pi is eq. 12 of Kelner et al. with the threshold factor of the
    pi0."""
    fhat = HYP.kelner_hat_np()

    def F(x, Ep):
        x = np.asarray(x, float)
        ok = (x * Ep > MPI0) & (x < 1)
        xs = np.where(ok, x, 0.5)
        with np.errstate(invalid="ignore"):
            return np.where(
                ok, fhat(xs, Ep) * np.sqrt(1 - MPI0 / (xs * Ep)), 0.0
            )

    return F


def moments(F, Ep, c, m=META, N=4000):
    """F = 0 at both ends. The sum leaves out the first point, because
    rounding can put it on either side of the threshold."""
    u0 = math.log(m / Ep)
    h = -u0 / N
    x = np.exp(u0 + h * np.arange(N + 1))
    x[-1] = 1.0
    w = np.full(N + 1, h)
    w[0] = w[-1] = h / 2
    f = F(x, Ep, c) * x
    f[0] = 0.0
    return float(np.sum(w * f)), float(np.sum(w * f * x))


# --------------------------------------------- NA27's bins and the fit
FIT_HEAD = r"| $c_\eta$ | $\chi^2$ | Points |"
EDGES_PIN = r"The fit takes the edges 0.021, "


def record_bins(rows):
    """The record gives some bins with edges that lie 100 half widths from
    the center."""
    out, rebuilt = [], 0
    for lo, hi, v, e in rows:
        lo, hi = float(lo), float(hi)
        if lo < 0:
            c, h = (lo + hi) / 2, (hi - lo) / 2 / 100
            lo, hi = c - h, c + h
            rebuilt += 1
        out.append((lo, hi, float(v), float(e)))
    return out, rebuilt


def readme_edges():
    text = L.line(EDGES_PIN)
    (seq,) = re.search(
        r"The fit takes the edges ([\d., and]+)\.", text
    ).groups()
    return [float(t) for t in re.split(r", (?:and )?| and ", seq)]


def readme_mT():
    (dm,) = find(
        r"The fit takes \$m_T = m_\\eta\$ \+ (\d+(?:\.\d+)?) GeV",
        r"The fit takes $m_T = m_\eta$ + ",
    )
    return float(dm)


@lru_cache(None)
def lab_functions(mT):
    x_, es, ps = HYP.readme_xlab()
    g, bg = HYP.readme_frame()
    jac_eq = HYP.L.display(HYP.JAC_PIN)
    jac = HYP.L.to_sympy(
        HYP.L.sides(HYP.L.part(jac_eq, r"\frac{dx}{dx_F} ="))[1], HYP.XTOK
    )
    out = {}
    for half in (False, True):
        pstar = sp.sqrt(HYP.S_) / 2 if half else ps
        sub = lambda e: e.subs({HYP.ES_: es}).subs(
            {HYP.PS_: pstar, HYP.G_: g, HYP.BG_: bg}
        )
        vals = {
            HYP.MP_: sp.nsimplify(CONST["MASS_P"]),
            HYP.MT_: sp.nsimplify(CONST["MASS_ETA"]) + sp.nsimplify(mT),
        }

        def at(e):
            e = e.subs({HYP.S_: 2 * HYP.MP_**2 + 2 * HYP.MP_ * EP}).subs(
                {EP: sp.sqrt(HYP.PP_**2 + HYP.MP_**2)}
            )
            return sp.lambdify((HYP.XF_, HYP.PP_), e.subs(vals), "numpy")

        out[half] = (at(sub(x_)), at(sub(jac)))
    return out


def model_bins(F, c, mT, half=False):
    xf, jac = lab_functions(mT)[half]
    bins, _ = record_bins(NA27_T6)
    E = plab_to_E(NA27_PLAB)
    sig = float(NA27_SIGMA_INEL)
    out = []
    for lo, hi, _, _ in bins:
        f = lambda u: float(
            F(float(xf(u, NA27_PLAB)), E, c) * jac(u, NA27_PLAB)
        )
        out.append(sig * quad(f, lo, hi, limit=200)[0] / (hi - lo))
    return np.array(out)


@lru_cache(None)
def refit(mT, half=False):
    F = F_numeric()
    m = model_bins(F, 1.0, mT, half)
    bins, _ = record_bins(NA27_T6)
    d = np.array([b[2] for b in bins])
    e = np.array([b[3] for b in bins])
    c = float(np.sum(m * d / e**2) / np.sum(m**2 / e**2))
    pulls = (d - c * m) / e
    return c, float(np.sum(pulls**2)), pulls, len(bins)


def mean_mT():
    bins, rebuilt = record_bins(NA27_T58)
    num = sum(
        v * quad(lambda q: math.sqrt(META**2 + q), lo, hi)[0]
        for lo, hi, v, _ in bins
    )
    den = sum(v * (hi - lo) for lo, hi, v, _ in bins)
    return num / den - META, rebuilt, bins


def fit_results():
    mT = readme_mT()
    c, chi2, pulls, npts = refit(mT)
    (row,) = L.table(FIT_HEAD)
    bins, rebuilt = record_bins(NA27_T6)
    edges = [bins[0][0]] + [b[1] for b in bins]
    contiguous = all(
        abs(a[1] - b[0]) < 1e-6 for a, b in zip(bins[:-1], bins[1:])
    )
    total = sum((hi - lo) * v for lo, hi, v, _ in bins)
    sum_t, meas_t, err_t = find(
        r"The bins then add up to (\d+\.\d+) mb, and NA27 measured "
        r"(\d+\.\d+) ± (\d+\.\d+) mb",
        r"The bins then add up to ",
    )
    (sig_t,) = find(
        r"inelastic cross section of (\d+\.\d+) mb", r"NA27's inelastic"
    )
    dmT, rebuilt58, _ = mean_mT()
    (dmT_t,) = find(
        r"gives a mean transverse mass (\d+\.\d+) GeV above",
        r"gives a mean transverse mass ",
    )
    (n58_t,) = find(r"The record's first (\w+) bins of", r"The record's first ")
    lo_t, hi_t, pct_t = find(
        r"With (\d+\.\d+) or (\d+\.\d+) GeV in place of \d+\.\d+ GeV, "
        r"\$c_\\eta\$ changes by (\d+) %",
        r"or 0.28 GeV in place of",
    )
    c_lo, c_hi = refit(float(lo_t))[0], refit(float(hi_t))[0]
    (half_t,) = find(
        r"With \$\\sqrt\{s\}/2\$ in its place, \$c_\\eta\$ changes by "
        r"(\d+\.\d+) %",
        r"in its place, $c_\eta$ changes by",
    )
    c_half = refit(mT, True)[0]
    at_lo, at_hi, above_t, n_rest, within_t = find(
        r"The bin from \$x_F\$ = (\d+\.\d+) to (\d+\.\d+) lies (\d+\.\d+) "
        r"standard deviations above the spectrum\. The other (\w+) lie "
        r"within (\d+\.\d+) standard",
        r"The bin from $x_F$ = ",
    )
    big = int(np.argmax(np.abs(pulls)))
    rest = np.abs(np.delete(pulls, big))
    return [
        Result(
            f"the record's {rebuilt} faulty bins rebuilt: contiguous, the "
            f"page's edges {readme_edges()}",
            contiguous
            and len(edges) == len(readme_edges())
            and np.allclose(edges, readme_edges(), atol=1e-6),
            ", ".join(f"{e:.4g}" for e in edges),
        ),
        Result(
            f"the bins add up to {sum_t} mb, NA27's {meas_t} ± {err_t} mb",
            rounds_to(total, sum_t)
            and (meas_t, err_t) == NA27_MEASURED
            and abs(total - float(meas_t)) < float(err_t),
            f"{total:.4f} mb",
        ),
        Result(
            f"sigma_inel = {sig_t} mb (NA27, p. 3)",
            sig_t == NA27_SIGMA_INEL,
            sig_t,
        ),
        Result(
            f"Table 58: <m_T> - m_eta = {dmT_t} GeV ({n58_t} bins rebuilt); "
            f"the fit takes {mT}",
            rounds_to(dmT, dmT_t)
            and WORDS[n58_t] == rebuilt58
            and rounds_to(dmT, f"{mT:.2f}"),
            f"{dmT:.5f} GeV",
        ),
        Result(
            f"c_eta = {row[0]}, chi^2 = {row[1]} for {row[2]} bins",
            rounds_to(c, row[0])
            and rounds_to(chi2, row[1])
            and int(row[2]) == npts,
            f"{c:.6f}, {chi2:.4f}",
        ),
        Result(
            f"m_T - m_eta = {lo_t} or {hi_t} GeV: c_eta changes by {pct_t} %",
            round(100 * abs(c_lo / c - 1)) == int(pct_t)
            and round(100 * abs(c_hi / c - 1)) == int(pct_t),
            f"{c_lo:.5f}, {c_hi:.5f}",
        ),
        Result(
            f"sqrt(s)/2 for p*: c_eta changes by {half_t} %",
            rounds_to(100 * abs(c_half / c - 1), half_t),
            f"{c_half:.6f}",
        ),
        Result(
            f"the bin {at_lo} - {at_hi} lies {above_t} sigma above, the other "
            f"{n_rest} within {within_t}",
            abs(bins[big][0] - float(at_lo)) < 1e-6
            and abs(bins[big][1] - float(at_hi)) < 1e-6
            and rounds_to(pulls[big], above_t)
            and WORDS[n_rest] == len(rest)
            and rest.max() <= float(within_t),
            ", ".join(f"{p:+.2f}" for p in pulls),
        ),
    ]


@derivation("eta.fit")
def check_fit():
    """The page's c_eta is the least-squares fit of its F_eta to NA27's
    d sigma/dx_F, converted to x as on the hyperon page. Its F_eta is c_eta
    times Kelner et al.'s eq. 13."""
    out = [
        in_source(
            "Kelner et al.'s eq. 13, its condition and the range of eq. 12",
            KELNER,
            KELNER_EQ13,
            KELNER_EQ13_ZERO,
            KELNER_RANGE,
        ),
        exact(
            "the page's F_eta = c_eta x Kelner et al.'s eq. 13",
            readme_F() - CE * kelner_eq13(),
        ),
        in_pdf(
            "the scan of NA27 prints the beam momentum on its title page",
            NA27_FILE,
            NA27_TITLE_PAGE,
            f"in {NA27_PLAB:.0f} GeV/c pp-interactions",
            first=NA27_FIRST,
        ),
        in_pdf(
            "the scan of NA27 prints this sigma_inel (p. 3)",
            NA27_FILE,
            3,
            f"mb from {NA27_SIGMA_INEL} mb of total inelastic cross section",
            first=NA27_FIRST,
        ),
        in_pdf(
            "the scan of NA27 prints the measured cross section (p. 9)",
            NA27_FILE,
            9,
            f"{NA27_P9} ( {NA27_MEASURED[0]}±",
            first=NA27_FIRST,
        ),
        na27_row(
            "the scan of NA27 prints it with its error in Table 4 (p. 12)",
            NA27_ROW_ETA,
            pm(*NA27_MEASURED),
            pm(*NA27_ETA),
        ),
    ]
    out += fit_results()
    return out


# ------------------------------------------------- the spectrum, checked
VALID_HEAD = (
    r"| $E_p$ [GeV] | $10^2$ | $10^3$ | $10^4$ | $10^5$ | $10^6$ | $10^8$ |"
)


def validation_results():
    F = F_numeric()
    c = page_c()
    (row,) = L.table(VALID_HEAD)
    energies = [10.0 ** int(e) for e in re.findall(r"10\^(\d+)", VALID_HEAD)]
    model = [moments(F, E, c)[0] for E in energies]
    out = [
        Result(
            "eta per collision at 10^2 ... 10^8 GeV",
            all(rounds_to(m, v) for m, v in zip(model, row[1:])),
            ", ".join(f"{m:.4f}" for m in model),
        )
    ]
    E400 = plab_to_E(NA27_PLAB)
    n400 = moments(F, E400, c)[0]
    kel_t, na_t, na_e = find(
        r"eq\. 13 gives (\d+\.\d+) \$\\eta\$ per collision\. .* measured "
        r"(\d+\.\d+) ± (\d+\.\d+) there",
        r"At 400 GeV/c, Kelner et al.'s eq. 13 gives",
    )
    kel = moments(F, E400, 1.0)[0]
    (n400_t,) = find(
        r"the spectrum gives (\d+\.\d+) \$\\eta\$ per collision\. NA27",
        r"NA27 extrapolate their own fit",
    )
    out.append(
        Result(
            f"at 400 GeV/c: Kelner et al.'s eq. 13 {kel_t}, the spectrum "
            f"{n400_t}, NA27 {na_t} ± {na_e}",
            rounds_to(kel, kel_t)
            and rounds_to(n400, n400_t)
            and (na_t, na_e) == NA27_ETA,
            f"{kel:.4f}, {n400:.4f}",
        )
    )
    (frac_t,) = find(
        r"Per \$\\mathrm\{pp\}\$ collision, the \$\\eta\$ are about "
        r"(\d+\.\d+) of the",
        r"Per $\mathrm{pp}$ collision, the $\eta$ are about",
    )
    pi_t, pi_m, pi_e, from_t = find(
        r"\$F_\\pi\$ gives (\d+\.\d+) \$\\pi\^0\$ per collision\. NA27 "
        r"measured (\d+\.\d+) ± (\d+\.\d+) \(Table 4\), (\d+\.\d+) of them",
        r"$F_\pi$ gives ",
    )
    npi = moments(lambda x, E, c_: F_pi_numeric()(x, E), E400, 0, MPI0)[0]
    per_eta = products_per_eta()["pi0"][0]
    out.append(
        Result(
            f"NA27: {frac_t} eta per pi0; F_pi gives {pi_t} pi0, NA27 "
            f"{pi_m} ± {pi_e}, {from_t} from the eta decays",
            rounds_to(float(NA27_ETA[0]) / float(NA27_PI0[0]), frac_t)
            and rounds_to(npi, pi_t)
            and (pi_m, pi_e) == NA27_PI0
            and rounds_to(per_eta * float(NA27_ETA[0]), from_t),
            f"{float(NA27_ETA[0]) / float(NA27_PI0[0]):.4f}, {npi:.4f}, "
            f"{per_eta * float(NA27_ETA[0]):.4f}",
        )
    )
    v_t, e_t, rs_t, got_t, sd_t = find(
        r"give (\d+\.\d+) ± (\d+\.\d+) \$\\eta\$ per collision at "
        r"\$\\sqrt\{s\}\$ = (\d+) GeV .* The spectrum gives (\d+\.\d+), "
        r"(\d+\.\d+) standard deviations below",
        r"Jancso et al. (1977)",
    )
    rs, v, e = (float(t) for t in JANCSO)
    E53 = (rs**2 - 2 * MP * MP) / (2 * MP)
    n53 = moments(F, E53, c)[0]
    out.append(
        Result(
            f"Jancso et al.: {v_t} ± {e_t} at {rs_t} GeV, the spectrum "
            f"{got_t}, {sd_t} sigma below",
            (v_t, e_t) == JANCSO[1:]
            and float(rs_t) == rs
            and rounds_to(n53, got_t)
            and rounds_to((v - n53) / e, sd_t),
            f"{n53:.4f}, {(v - n53) / e:.3f}",
        )
    )
    line = L.line(r"(ALICE) give the ratio of the $\eta$ and $\pi^0$ yields")
    vals = re.search(
        r"It is (\d+\.\d+) ± (\d+\.\d+) at \$\\sqrt\{s\}\$ = (\d+) TeV and "
        r"(\d+\.\d+) ± (\d+\.\d+) at (\d+\.\d+) TeV",
        line,
    ).groups()
    pts = re.search(
        r"are (\d+\.\d+) GeV/c at \d+ TeV and (\d+\.\d+) GeV/c at", line
    ).groups()
    rat = re.search(
        r"\$F_\\eta/F_\\pi\$ is (\d+\.\d+) and (\d+\.\d+)\. This is "
        r"(\d+\.\d+) standard deviations above their ratio at \d+ TeV and "
        r"(\d+\.\d+) below",
        line,
    ).groups()
    fpi = F_pi_numeric()
    ok, got, xs = True, [], []
    for k, (rs_a, pt, val, errs) in enumerate(ALICE_T6):
        rs = float(rs_a) * 1e3
        E = (rs**2 - 2 * MP * MP) / (2 * MP)
        x = math.hypot(META, float(pt)) / rs
        r = float(F(x, E, c) / fpi(x, E))
        err = math.sqrt(sum(float(q) ** 2 for q in errs))
        pull = (r - float(val)) / err
        ok &= (
            vals[3 * k : 3 * k + 3] == (val, f"{err:.3f}", rs_a)
            and pts[k] == pt
            and rounds_to(r, rat[k])
            and rounds_to(abs(pull), rat[2 + k])
            and (pull > 0) == (k == 0)
        )
        got.append(f"{r:.4f} ({pull:+.2f})")
        xs.append(x)
    out.append(
        Result(
            "ALICE: their ratios and errors, F_eta/F_pi at x = m_T/sqrt(s) "
            "and the pulls",
            ok and max(xs) < 1e-3,
            ", ".join(got),
        )
    )
    x0_t, E0_t = find(
        r"below \$x = (\d+\.\d+ \\times 10\^\{-9\})\$, .* above \$E_p = "
        r"(\d+\.\d+ \\times 10\^8)\$ GeV",
        r"It also sets $F_\eta = 0$ below",
    )
    x0 = math.exp(-0.55 / 0.028)
    out.append(
        Result(
            f"0.55 + 0.028 ln x < 0 below x = {x0_t}, E_p = m_eta / x = {E0_t}",
            rounds_to(x0, x0_t) and rounds_to(META / x0, E0_t),
            f"{x0:.4g}, {META / x0:.4g}",
        )
    )
    return out


@derivation("eta.validation")
def check_validation():
    """The page's numbers of eta per collision and its comparisons with NA27,
    Jancso et al. and ALICE follow from its F_eta and c_eta. The PDF files
    of NA27 and ALICE print the numbers that this module holds."""
    return [
        in_pdf(
            "the scan of NA27 prints the heading of Table 4 (p. 12)",
            NA27_FILE,
            12,
            NA27_TABLE4,
            first=NA27_FIRST,
        ),
        na27_row(
            "the scan of NA27 prints <eta> in the row of the eta",
            NA27_ROW_ETA,
            pm(*NA27_MEASURED),
            pm(*NA27_ETA),
        ),
        na27_row(
            "the scan of NA27 prints <pi0> in the row of the pi0",
            NA27_ROW_PI0,
            None,
            pm(*NA27_PI0),
        ),
        in_pdf(
            "the PDF of ALICE prints the caption of Table 6 (p. 20)",
            ALICE_FILE,
            ALICE_T6_PAGE,
            ALICE_T6_CAPTION,
        ),
        *(alice_block(k) for k in range(len(ALICE_T6))),
    ] + validation_results()


# ------------------------------------------------- below 100 GeV
DELTA_PIN = (
    r"\tilde n_\eta(E_p) = n_t\left(\frac{1 - s_\mathrm{th}/s}"
    r"{1 - s_\mathrm{th}/s_t}\right)^{a_\eta}"
)
LOW_LINE = r"The threshold of $\mathrm{pp} \to \mathrm{pp}\eta$ is"
NT_, ST_, STH_, AE_, BE_, S_ = sp.symbols(
    "n_t s_t s_th a_eta b_eta s", positive=True
)


def readme_delta():
    eq = L.display(DELTA_PIN)
    return L.to_sympy(
        L.sides(L.part(eq, r"\tilde n_\eta(E_p) ="))[1],
        {
            "n_t": NT_,
            r"s_\mathrm{th}": STH_,
            "s_t": ST_,
            "s": S_,
            r"a_\eta": AE_,
            r"b_\eta": BE_,
        },
    )


def readme_exponents():
    a_t, b_t = find(
        r"\$a_\\eta\$ = (\d+\.\d+) and \$b_\\eta\$ = (\d+\.\d+)", LOW_LINE
    )
    return float(a_t), float(b_t)


def s_threshold():
    return (2 * MP + META) ** 2


def n_tilde_numeric():
    sth = s_threshold()
    f = sp.lambdify(
        (S_, AE_, BE_, NT_),
        readme_delta().subs({STH_: sth, ST_: s_of(E_T)}),
        "numpy",
    )

    def n(E, a, b, nt):
        s = s_of(np.asarray(E, float))
        above = s > sth
        return np.where(above, f(np.where(above, s, 2 * sth), a, b, nt), 0.0)

    return n


def sigma_inel(E):
    """This is eq. 1 of Kafexhiu et al. [mb] with the mass of the charged
    pion, as the hyperon page states (its section On the grid)."""
    Tth = 2 * MPI + MPI * MPI / (2 * MP)
    Tp = E - MP
    if Tp <= Tth:
        return 0.0
    Lg = math.log(Tp / Tth)
    return (30.7 - 0.96 * Lg + 0.18 * Lg * Lg) * (1 - (Tth / Tp) ** 1.9) ** 3


def disto_points():
    """DISTO give d sigma/d Omega, the cross section per unit of the solid
    angle Omega of the eta. A point is the mean of their 4 pi d sigma/d Omega
    in the ten bins of the angle of the eta. Its error takes the ten bins as
    independent."""
    out = []
    for T, v, e in DISTO_T6:
        v = np.array([float(q) for q in v])
        e = np.array([float(q) for q in e])
        out.append((float(T), v.mean(), math.sqrt(np.sum(e**2)) / len(e)))
    return out


def low_points():
    pts = [
        (float(T) / 1e3, float(v) * 1e-6, float(e) * 1e-6)
        for T, v, e in BERGDOLT
    ]
    pts += [(T, v * 1e-3, e * 1e-3) for T, v, e in disto_points()]
    return [
        (T, v / sigma_inel(T + MP), e / sigma_inel(T + MP)) for T, v, e in pts
    ]


def lowfit_results():
    F = F_numeric()
    c = page_c()
    nt, et = moments(F, E_T, c)
    xm = et / nt
    K = E_T * xm / (E_T - MP)
    nt_t, xm_t, K_t = find(
        r"The spectrum gives \$n_t\$ = (\d+\.\d+), \$\\langle x\\rangle\$ = "
        r"(\d+\.\d+) and \$K_\\eta\$ = (\d+\.\d+)\.",
        LOW_LINE,
    )
    a_t, b_t = readme_exponents()
    (nwords,) = find(r"least-squares fit to (\w+) cross sections", LOW_LINE)
    f = n_tilde_numeric()
    pts = low_points()
    E_ = np.array([T + MP for T, _, _ in pts])
    y = np.array([v for _, v, _ in pts])
    err = np.array([e for _, _, e in pts])
    fit = least_squares(
        lambda q: (f(E_, q[0], q[1], nt) - y) / err,
        [1.0, 0.8],
        xtol=1e-14,
        ftol=1e-14,
    )
    chi = float((fit.fun**2).sum())
    pulls = -fit.fun
    chi_t, at_t, above_t = find(
        r"it has \$\\chi\^2\$ = (\d+\.\d+)\. The point at (\d+\.\d+) GeV lies "
        r"(\d+\.\d+) standard deviations above it",
        r"The fit weights each point by its error, and it has",
    )
    big = int(np.argmax(np.abs(pulls)))
    berg = re.search(
        r"(\d+) ± (\d+), (\d+) ± (\d+) and (\d+) ± (\d+) nb at \$T_p\$ = "
        r"(\d\.\d+), (\d\.\d+) and (\d\.\d+) GeV",
        L.line(r"Bergdolt et al. (1993)"),
    ).groups()
    disto = re.search(
        r"(\d+\.\d) ± (\d\.\d), (\d+\.\d) ± (\d\.\d) and (\d+\.\d) ± (\d\.\d) "
        r"μb at \$T_p\$ = (\d\.\d+), (\d\.\d+) and (\d\.\d+) GeV",
        L.line(r"Balestra et al. (2004)"),
    ).groups()
    dp = disto_points()
    data_ok = all(
        float(berg[2 * k]) == float(BERGDOLT[k][1])
        and float(berg[2 * k + 1]) == float(BERGDOLT[k][2])
        and abs(float(berg[6 + k]) * 1e3 - float(BERGDOLT[k][0])) < 1e-6
        for k in range(3)
    ) and all(
        rounds_to(dp[k][1], disto[2 * k])
        and rounds_to(dp[k][2], disto[2 * k + 1])
        and float(disto[6 + k]) == dp[k][0]
        for k in range(3)
    )
    gcm = lambda E: (E + MP) / math.sqrt(s_of(E))
    E_floor = brentq(lambda E: K * (E - MP) - gcm(E) * META, MP + 0.01, E_T)
    (floor_t,) = find(
        r"takes over below \$E_p\$ = (\d+\.\d+) GeV",
        r"The floor $\gamma_\mathrm{cm}m_\eta$ is",
    )
    E_grid = brentq(lambda E: gcm(E) * META - 1.0, E_floor / 10, E_floor)
    (grid_t,) = find(
        r"Below \$E_p\$ = (\d+\.\d+) GeV, \$E_\\eta\$ lies below 1 GeV",
        r"$E_\eta$ lies below 1 GeV",
    )
    E_th = (s_threshold() - 2 * MP * MP) / (2 * MP)
    (pth_t,) = find(r"at the beam momentum (\d+\.\d+) GeV/c", LOW_LINE)
    n69_t, s69_t, lim_t = find(
        r"At 69 GeV/c, the fit gives (\d+\.\d+) \$\\eta\$ per collision, a "
        r"cross section of (\d+\.\d+) mb\. NA27 cite an upper limit of (\d+) mb",
        r"At 69 GeV/c, the fit gives",
    )
    E69 = plab_to_E(NA27_LIMIT_PLAB)
    n69 = float(f(E69, a_t, b_t, nt))
    (T2_t,) = find(
        r"such as \$\\mathrm\{pp\}\\pi\^0\\eta\$, open from \$T_p\$ = "
        r"(\d+\.\d+) GeV",
        r"Other final states, such as",
    )
    s2 = (2 * MP + MPI0 + META) ** 2
    T2 = (s2 - 2 * MP * MP) / (2 * MP) - MP
    return [
        Result(
            f"n_t = {nt_t}, <x> = {xm_t}, K_eta = {K_t} at E_t",
            rounds_to(nt, nt_t) and rounds_to(xm, xm_t) and rounds_to(K, K_t),
            f"{nt:.6f}, {xm:.6f}, {K:.6f}",
        ),
        Result(
            "the page's data: Bergdolt et al.'s Table 1 and DISTO's means",
            data_ok,
            ", ".join(f"{T} {v:.2f} ± {e:.2f}" for T, v, e in dp),
        ),
        Result(
            f"a_eta = {a_t}, b_eta = {b_t} (least squares, {nwords} points)",
            rounds_to(fit.x[0], f"{a_t}")
            and rounds_to(fit.x[1], f"{b_t}")
            and WORDS[nwords] == len(pts),
            f"{fit.x[0]:.6g}, {fit.x[1]:.6g}",
        ),
        Result(
            f"chi^2 = {chi_t}; the point at {at_t} GeV {above_t} sigma above",
            rounds_to(chi, chi_t)
            and abs(pts[big][0] - float(at_t)) < 1e-9
            and rounds_to(pulls[big], above_t),
            f"{chi:.3f}, " + ", ".join(f"{p:+.2f}" for p in pulls),
        ),
        exact(
            "n-tilde_eta(E_t) = n_t: continuous at E_t",
            readme_delta().subs(S_, ST_) - NT_,
        ),
        Result(
            f"the floor gamma_cm m_eta takes over below {floor_t} GeV",
            rounds_to(E_floor, floor_t),
            f"{E_floor:.3f} GeV",
        ),
        Result(
            f"gamma_cm m_eta = 1 GeV, the bottom of the hadron grid, at "
            f"{grid_t} GeV (below the floor's {floor_t} GeV)",
            rounds_to(E_grid, grid_t) and E_grid < E_floor,
            f"{E_grid:.4f} GeV",
        ),
        Result(
            f"the threshold of pp -> pp eta at {pth_t} GeV/c",
            rounds_to(math.sqrt(E_th**2 - MP * MP), pth_t),
            f"{math.sqrt(E_th**2 - MP * MP):.4f} GeV/c",
        ),
        Result(
            f"69 GeV/c: {n69_t} eta per collision, {s69_t} mb, under NA27's "
            f"limit of {lim_t} mb",
            rounds_to(n69, n69_t)
            and rounds_to(n69 * sigma_inel(E69), s69_t)
            and lim_t == NA27_LIMIT_69
            and n69 * sigma_inel(E69) < float(lim_t),
            f"{n69:.4f}, {n69 * sigma_inel(E69):.3f} mb",
        ),
        Result(
            f"pp -> pp pi0 eta opens at T_p = {T2_t} GeV",
            rounds_to(T2, T2_t),
            f"{T2:.4f} GeV",
        ),
    ]


@derivation("eta.lowfit")
def check_lowfit():
    """Below E_t, the page's exponents are the least-squares fit of its
    n-tilde_eta to the cross sections of pp -> pp eta over Kafexhiu et al.'s
    sigma_inel. The spectrum pins the fit at E_t. The page's other numbers
    follow."""
    (page_et,) = find(
        r"transition energy \$E_t\$ = (\d+(?:\.\d+)?) GeV",
        r"Above the transition energy",
    )
    out = [
        Result("E_t = 100 GeV", float(page_et) == E_T, page_et),
        in_source("Kafexhiu et al.'s eq. 1 as transcribed", KAFEXHIU, *KAF_EQ1),
        in_pdf(
            "the scan of NA27 prints the limit at 69 GeV/c (p. 12)",
            NA27_FILE,
            12,
            f"At {NA27_LIMIT_PLAB:.0f} GeV /c(21) only an upper limit",
            f"< {NA27_LIMIT_69} mb) is obtained.",
            first=NA27_FIRST,
        ),
    ]
    out += lowfit_results()
    return out


# ---------------------------------------- Kafexhiu et al.'s multiplicity
KAF_HEAD = r"| $\pi^0$ per collision at $E_p$ [GeV] |"


def kafexhiu_sibyll(Tp):
    """This is eq. 7 of Kafexhiu et al. with the SIBYLL row of their
    Table 4."""
    a1, a2, a3, a4, a5 = (float(t) for t in KAF_T4_SIBYLL)
    xi = (Tp - 3.0) / MP
    return (
        a1
        * xi**a4
        * (1 + math.exp(-a2 * xi**a5))
        * (1 - math.exp(-a3 * xi**0.25))
    )


def kafexhiu_results():
    F = F_numeric()
    fpi = F_pi_numeric()
    head = L.line(KAF_HEAD)
    energies = [10.0 ** int(e) for e in re.findall(r"10\^(\d+)", head)]
    rows = L.table(KAF_HEAD)
    per = products_per_eta()["pi0"][0]
    kaf, kel, kel_pi = [], [], []
    for E in energies:
        npi = moments(lambda x, E_, c_: fpi(x, E_), E, 0, MPI0)[0]
        neta = moments(F, E, 1.0)[0]
        kaf.append(kafexhiu_sibyll(E - MP))
        kel.append(npi + neta)
        kel_pi.append(npi + per * neta)
    ok = (
        all(rounds_to(v, t) for v, t in zip(kaf, rows[0][1:]))
        and all(rounds_to(v, t) for v, t in zip(kel, rows[1][1:]))
        and all(rounds_to(v, t) for v, t in zip(kel_pi, rows[2][1:]))
        and rounds_to(
            per, re.search(r"(\d\.\d+) \$\\pi\^0\$ per", rows[2][0]).group(1)
        )
    )
    (within_t,) = find(
        r"The second row agrees with the first within (\d+) %",
        r"The second row agrees",
    )
    lo_t, hi_t = find(r"lies (\d+) to (\d+) % above it", r"lies 5 to ")
    dev = [abs(b / a - 1) for a, b in zip(kaf, kel)]
    dev_pi = [b / a - 1 for a, b in zip(kaf, kel_pi)]
    (times_t,) = find(
        r"about (\w+) times the \$\\eta\$ of am3_mojo", r"about three times"
    )
    return [
        Result(
            "Kafexhiu et al.'s SIBYLL multiplicity, Kelner et al.'s pi0 + eta "
            "and pi0 + 1.208 eta",
            ok,
            "; ".join(
                f"{a:.3f} {b:.3f} {q:.3f}" for a, b, q in zip(kaf, kel, kel_pi)
            ),
        ),
        Result(
            f"within {within_t} %; with the pi0 of the decays {lo_t} to "
            f"{hi_t} % above; {times_t} times the eta of am3_mojo",
            max(dev) <= float(within_t) / 100
            and round(100 * min(dev_pi)) == int(lo_t)
            and round(100 * max(dev_pi)) == int(hi_t)
            and round(1 / page_c()) == WORDS[times_t],
            ", ".join(f"{100 * d:.2f}" for d in dev)
            + "; "
            + ", ".join(f"{100 * d:.2f}" for d in dev_pi),
        ),
    ]


@derivation("eta.kafexhiu")
def check_kafexhiu():
    """AM3's default pp photons hold the eta of Kelner et al.'s eq. 13:
    Kafexhiu et al.'s SIBYLL multiplicity counts each of them as one pi0."""
    out = [
        in_source(
            "Kafexhiu et al.'s eq. 7, the SIBYLL row of Table 4 and Fig. 4",
            KAFEXHIU,
            *KAF_EQ7,
            r"SIBYLL & $>100$ & " + " & ".join(KAF_T4_SIBYLL),
            KAF_FIG4,
        )
    ]
    out += kafexhiu_results()
    return out


# ------------------------------------------------- the proton loss
def kappa_results():
    F = F_numeric()
    c = page_c()
    P = products_per_eta()
    kept = sum(e for k, (_, e) in P.items() if k in KEPT)
    k_t, a_t, b_t = find(
        r"\$\\kappa_\\eta\$ is about (\d\.\d+) times .* This is (\d\.\d+) at "
        r"100 GeV and (\d\.\d+) at \$10\^6\$ GeV\.",
        r"$\kappa_\eta$ is about",
    )
    ka = kept * moments(F, 100.0, c)[1]
    kb = kept * moments(F, 1e6, c)[1]
    return [
        Result(
            f"kappa_eta = {k_t} x int x F_eta dx: {a_t} at 100 GeV, {b_t} at "
            "10^6 GeV",
            rounds_to(kept, k_t) and rounds_to(ka, a_t) and rounds_to(kb, b_t),
            f"{kept:.6f}; {ka:.5f}, {kb:.5f}",
        )
    ]


@derivation("eta.kappa")
def check_kappa():
    """Above E_t, the protons lose the energy of the kept products: their
    share of the eta's energy times the eta's share of E_p."""
    return kappa_results()


# ================================================== evolution and decays
# ----------------------------------------------------------- the width
def life_results():
    (tau_t,) = find(
        r"is a mean life of \$(\d+\.\d+ \\times 10\^\{-19\})\$ s",
        r"is a mean life of",
    )
    (w_t,) = find(r"its width of (\d+\.\d+) keV", r"its width of ")
    tau = HBAR_EV_S / (sp.Rational(w_t) * 1000)
    return [
        Result(
            f"hbar / ({w_t} keV) = {tau_t} s; PDG's {PDG_WIDTH_KEV} keV",
            w_t == PDG_WIDTH_KEV and rounds_to(tau, tau_t),
            f"{float(tau):.4g} s",
        )
    ]


@derivation("eta.life")
def check_life():
    """The mean life of the eta is hbar over its width, and the PDF of the
    listing prints this width."""
    width = pm(PDG_WIDTH_KEV, PDG_WIDTH_ERROR_KEV)
    return [
        in_pdf(
            "the PDF of the eta listing prints the width (p. 1)",
            PDG_FILE,
            1,
            PDG_WIDTH_HEAD,
            PDG_WIDTH_ROW.format(width),
        )
    ] + life_results()


# --------------------------------------------------------- the decays
PROD_HEAD = (
    r"| Product | Per $\eta$ | Energy, in units of the energy of the "
    r"$\eta$ |"
)


def kallen(a, b, c):
    return a * a + b * b + c * c - 2 * a * b - 2 * b * c - 2 * c * a


def flat_share(M, fs, i):
    """The energy distribution p R_2(m_rec), R_2 = lambda^(1/2)/m^2, follows
    the charm page's recursion."""
    m = MASS[fs[i]]
    o = [MASS[q] for j, q in enumerate(fs) if j != i]
    Emax = (M * M + m * m - (o[0] + o[1]) ** 2) / (2 * M)

    def w(E):
        p = math.sqrt(max(E * E - m * m, 0.0))
        mr2 = M * M + m * m - 2 * M * E
        if mr2 <= (o[0] + o[1]) ** 2:
            return 0.0
        return p * math.sqrt(max(kallen(mr2, o[0] ** 2, o[1] ** 2), 0.0)) / mr2

    kw = dict(limit=200, epsabs=0, epsrel=1e-13)
    n = quad(w, m, Emax, **kw)[0]
    e = quad(lambda E: E * w(E), m, Emax, **kw)[0]
    return e / n / M


def eta_modes():
    modes = [
        (m["br"], list(m["fs"])) for m in pdg_charm.SHORT_LIVED["eta"]["modes"]
    ]
    return modes, sum(b for b, _ in modes)


@lru_cache(None)
def products_per_eta():
    modes, total = eta_modes()
    out = {}
    for br, fs in modes:
        for i, q in enumerate(fs):
            share = 0.5 if len(fs) == 2 else flat_share(META, fs, i)
            key = "ee" if q in ("e+", "e-") else q
            n, e = out.get(key, (0.0, 0.0))
            dn = 0.5 if key == "ee" else 1.0
            out[key] = (n + dn * br / total, e + br / total * share)
    return out


def products_results():
    modes, total = eta_modes()
    out = []
    line = L.line(r"These are $\gamma\gamma$, $3\pi^0$")
    (sum_t,) = re.search(
        r"renormalized to their sum, (\d\.\d+)\.", line
    ).groups()
    names = re.findall(
        r"\$([^$]+)\$", line.split("These are ")[1].split("renormalized")[0]
    )
    page_modes = {
        r"\gamma\gamma": ["gamma", "gamma"],
        r"3\pi^0": ["pi0", "pi0", "pi0"],
        r"\pi^+\pi^-\pi^0": ["pi+", "pi-", "pi0"],
        r"\pi^+\pi^-\gamma": ["pi+", "pi-", "gamma"],
        r"\mathrm e^+\mathrm e^-\gamma": ["e+", "e-", "gamma"],
    }
    out.append(
        Result(
            f"the five modes of PDG 2026 of 0.5 % and above, their sum {sum_t}",
            [sorted(page_modes[n]) for n in names]
            == [sorted(f) for _, f in modes]
            and all(b >= 0.005 for b, _ in modes)
            and rounds_to(total, sum_t),
            f"{total:.6f}",
        )
    )
    P = products_per_eta()
    rows = L.table(PROD_HEAD)
    ok = {NAMES[r[0]] for r in rows} == set(P)
    for name, n_t, e_t in rows:
        n, e = P[NAMES[name]]
        ok &= rounds_to(n, n_t) and rounds_to(e, e_t)
    out.append(
        Result(
            "the products per eta (numbers and energies)",
            ok,
            ", ".join(f"{k} {n:.6f}/{e:.6f}" for k, (n, e) in P.items()),
        )
    )
    kept = sum(e for k, (_, e) in P.items() if k in KEPT)
    (kept_t,) = find(
        r"The pions and photons carry (\d\.\d+) of the energy",
        r"The pions and photons carry",
    )
    ng_t, eg_t, kn_t, ke_t = find(
        r"So an \$\\eta\$ makes (\d\.\d+) photons with (\d\.\d+) of its "
        r"energy\. Kelner et al\. give about (\d\.\d) photons with (\d\.\d+) "
        r"of the energy",
        r"So an $\eta$ makes",
    )
    ng = P["gamma"][0] + 2 * P["pi0"][0]
    eg = P["gamma"][1] + P["pi0"][1]
    (lost_t,) = find(
        r"They take (\d\.\d+) % of the energy of the \$\\eta\$",
        r"They take ",
    )
    out.append(
        Result(
            f"kept {kept_t}; {ng_t} photons with {eg_t} after the pi0 decays "
            f"(Kelner et al. {kn_t}, {ke_t}); the pairs take {lost_t} %",
            rounds_to(kept, kept_t)
            and rounds_to(ng, ng_t)
            and rounds_to(eg, eg_t)
            and rounds_to(100 * P["ee"][1], lost_t)
            and abs(ng - float(kn_t)) < 0.1
            and abs(eg - float(ke_t)) < 0.005,
            f"{kept:.6f}, {ng:.4f}, {eg:.5f}",
        )
    )
    return out


@derivation("eta.products")
def check_products():
    """The products per eta follow from PDG's modes, renormalized, with the
    three-body modes flat in phase space. Kelner et al.'s photons per eta
    agree."""
    out = [
        in_source(
            "Kelner et al.'s photons of the eta decays (Sec. 4.1)",
            KELNER,
            *KELNER_PHOTONS,
            *KELNER_CHAIN,
        )
    ]
    out += [
        in_pdf(
            f"the PDF of the eta listing prints {m['pdg']} on p. {m['page']}",
            PDG_FILE,
            m["page"],
            HYP.listed_mode(m),
        )
        for m in pdg_charm.SHORT_LIVED["eta"]["modes"]
    ]
    out += products_results()
    return out
