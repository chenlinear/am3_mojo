"""Derivation checks of the target gas page,
tests/literature_checks/target_gas/README.md, against its sources:
  - Blumenthal & Gould (1970, Rev. Mod. Phys. 42, 237), a scan without TeX:
    the cross section of eq. 3.1 (p. 247), e-e bremsstrahlung in Sec. 3.4
    (pp. 250-251), the loss of eq. 3.53 (p. 255) and the discrete loss of
    Sec. 5.4 (p. 266)
  - Dermer, Miller & Li (1996, ApJ 456, 106), the preprint astro-ph/9508069v1,
    a PDF without TeX: the Thomson depth (p. 3) and the dynamical time
    (eq. 6, p. 4), eq. 29 (p. 13), the Coulomb loss of Sec. 3.2 and eqs. 32
    and 33 (p. 15)
  - Sarazin (1999, ApJ 520, 529), the preprint astro-ph/9901061v2, a PDF
    without TeX: eqs. 9 (p. 3) and 10 (p. 4)
  - Vurm & Poutanen (2009, ApJ 698, 293), TeX source of arXiv:0807.2540v2,
    App. F: the Coulomb exchange rate (eqs. F1, F3 and F5).
  - Berestetskii, Lifshitz & Pitaevskii (1982, Quantum Electrodynamics, Landau
    & Lifshitz vol. 4, 2nd ed.), a scan of the book without TeX: the
    Klein-Nishina cross section of eqs. 86.8-86.11 (pp. 356-357) and its
    total of eqs. 86.16-86.19 (p. 358) in the variable of eq. 86.15
    (p. 357), the Bethe-Heitler cross section of eq. 94.1 in the directions
    of the pair, its spectrum of eq. 94.2 (both p. 410) and its total of
    eq. 94.6 (p. 411)
  - Klinger et al. (2024, ApJS 275, 4), TeX source of arXiv:2312.13371v2, the
    AM3 paper: the factor of the Bethe-Heitler pairs and their cross section
    in the energy and the angle of the electron
  - Maximon (1968, J. Res. NBS 72B, 79), a scan without TeX: the unit of his
    cross sections (eq. 2, p. 79), two series for the total Bethe-Heitler
    cross section, eq. 10 (p. 81) with the parameter of eqs. 7 and 8
    (p. 80), and eq. 12 (p. 81), with their errors at k = 4 (p. 81).
    tg.maximon also compares them with the integral of the page's
    differential cross section.
Five of the sources have no TeX. This module holds their equations, numbers
and sentences with their pages (the transcriptions below). The checks read
them on these pages of the PDF files in knowledge/papers/. What a check can
read differs between the files:
  - Sarazin's PDF holds his two equations as rows of characters. The checks
    read both equations with their numbers.
  - The text of Dermer, Miller & Li's PDF holds the names of the glyphs in
    the order of print, without the layout of a fraction or an exponent. The
    checks read the characters of each equation, and not its form.
  - The text of the two scans and of the book comes from character
    recognition. It does not hold the forms of the equations. The checks
    read the equation numbers, the words around the equations and the
    numbers that the text holds. Nothing compares the forms of these
    equations with the PDF files.
The constants are the code's (src/am3_mojo/utils/constants.mojo). tg.cutbin
and tg.share read the grid step and the first photon bin from
model/arrays.mojo.

Run from the repository root:
  .venv/bin/python tests/literature_checks/common/run.py target_gas
"""

import functools, re

import mpmath as mp
import numpy as np
import sympy as sp

import latex
import mojo_constants
import pdf
from latex import VURM
from verify import (
    Entry,
    Result,
    absent,
    derivation,
    exact,
    in_pdf,
    in_source,
    log_uniform,
    numeric,
    rng,
    rounds_to,
    split_number,
)

PAGE = "target_gas"
L = latex.page(PAGE)
BG_FILE = "blumenthal1970.pdf"
MAXIMON_FILE = "JResNBS-72B-79_Maximon-1968.pdf"
DML_FILE = "arXiv-astro-ph9508069v1_Dermer-Miller-Li-1996.pdf"
SARAZIN_FILE = "arXiv-astro-ph9901061v2_Sarazin-1999.pdf"
LL_FILE = (
    "Course of Theoretical Physics Vol 4 Quantum Electrodynamics - "
    "Landau, L D.pdf"
)
BG = "scan " + BG_FILE
MAXIMON = "scan " + MAXIMON_FILE
DML = "PDF " + DML_FILE
SARAZIN = "PDF " + SARAZIN_FILE
LL4 = "PDF " + LL_FILE
TEX_VP = "TeX " + VURM
AM3 = "arXiv-2312.13371v2.tar.gz"  # Klinger et al. 2024

# common/inventory.py reads the equations of this module from this list.
INVENTORY = [
    Entry(
        "tg.bg31",
        r"d\sigma = 4Z^2\alpha r_0^2\thinspace\frac{d\omega}{\omega}",
        "transcribed",
        "Blumenthal & Gould 1970, eq. 3.1 (p. 247)",
        BG,
        file=PAGE,
    ),
    Entry(
        "tg.xsec",
        r"\frac{d\sigma}{d\ln\epsilon} = 4\alpha r_0^2\thinspace\frac{\gamma^2 "
        r"+ \gamma_f^2 - \frac{2}{3}\gamma\gamma_f}{\gamma^2}",
        "rearranged",
        "Blumenthal & Gould 1970, eq. 3.1 at Z = 1, energies in units of mc^2 "
        "(bremsstrahlung.mojo brems_cross_section)",
        BG,
        file=PAGE,
    ),
    Entry(
        "tg.bg353",
        r"-\frac{dE}{dt} = 4\alpha r_0^2c\left(\sum n_ZZ(Z + 1)\right)",
        "transcribed",
        "Blumenthal & Gould 1970, eq. 3.53 (p. 255), weak shielding or "
        "completely ionized: a neutral medium",
        BG,
        file=PAGE,
    ),
    Entry(
        "tg.charges",
        r"\sum n_ZZ^2 + \sum n_ZZ =",
        "derived",
        "the charges on which the e+- radiate: sum n_Z Z^2 for the nuclei "
        "and n_e for the electrons (Blumenthal & Gould 1970, Sec. 3.4); "
        "eq. 3.53's sum in a neutral medium, n_p + n_e in am3_mojo's gas",
        BG,
        file=PAGE,
    ),
    Entry(
        "tg.lossint",
        r"(n_p + n_e)\thinspace c\int_0^1 4\alpha r_0^2\thinspace P(u)",
        "derived",
        "tg.xsec weighted with the photon energy, on the n_p + n_e charges "
        "of the gas (tg.charges; target_gas.mojo TargetGas.brems_density)",
        BG,
        file=PAGE,
    ),
    Entry(
        "tg.Pint",
        r"\int_0^1 P(u)\thinspace du = 1",
        "derived",
        "the integrals of P over the photon's share of the energy",
        file=PAGE,
    ),
    Entry(
        "tg.loss",
        r"4\alpha r_0^2\thinspace c\thinspace(n_p + n_e)\left(\ln 2\gamma "
        r"- \frac{1}{3}\right)",
        "derived",
        "tg.lossint with tg.Pint; at n_e = n_p, Blumenthal & Gould 1970, "
        "eq. 3.53 for ionized hydrogen",
        BG,
        file=PAGE,
    ),
    Entry(
        "tg.dml33",
        r"\frac{t_{ff}}{t_{dyn}} \cong \frac{\pi}{3\alpha_f\tau_p[\ln(2\gamma) "
        r"- 1/3]}",
        "transcribed",
        "Dermer, Miller & Li 1996, eq. 33 (p. 15), a neutral plasma; "
        "checked against tg.loss at n_e = n_p",
        DML,
        file=PAGE,
    ),
    Entry(
        "tg.sarazin10",
        r"b_\mathrm{brem}(\gamma) \approx 1.51 \times 10^{-16}n_e\gamma",
        "transcribed",
        "Sarazin 1999, eq. 10 (p. 4), a neutral gas; checked against "
        "tg.bg353 and tg.charges",
        SARAZIN,
        file=PAGE,
    ),
    Entry(
        "tg.dmlcoul",
        r"-\dot\gamma_{Coul} = 4\pi n_pr_e^2c\ln\Lambda/\beta",
        "transcribed",
        "Dermer, Miller & Li 1996, Sec. 3.2 (p. 15), a neutral plasma: "
        "n_p is also its electron density",
        DML,
        file=PAGE,
    ),
    Entry(
        "tg.coul",
        r"-\frac{dE}{dt} = \frac{3}{2}\sigma_Tm_ec^3n_e\frac{\ln\Lambda}{\beta}",
        "rearranged",
        "Dermer, Miller & Li 1996, Sec. 3.2, times m_e c^2, "
        "4 pi r_e^2 = (3/2) sigma_T, with the electron density n_e of the "
        "gas for their n_p (coulomb.mojo coulomb_loss)",
        DML,
        file=PAGE,
    ),
    Entry(
        "tg.dml29",
        r"\frac{t_{Coul}}{t_{dyn}} \cong 49\thinspace",
        "transcribed",
        "Dermer, Miller & Li 1996, eq. 29 (p. 13), after Mannheim & "
        "Schlickeiser 1994, eq. 4.22",
        DML,
        file=PAGE,
    ),
    Entry(
        "tg.cold",
        r"\frac{t_{Coul}}{t_{dyn}} = \frac{2m_p}{75m_e}",
        "derived",
        "tg.coul for protons at n_e = n_p; Dermer, Miller & Li 1996, "
        "eq. 29 in a cold plasma",
        DML,
        file=PAGE,
    ),
    Entry(
        "tg.dml32",
        r"\frac{t_{Coul}}{t_{dyn}} \cong \frac{2(p - \beta)}{75\tau_p"
        r"\Lambda_{25}}",
        "transcribed",
        "Dermer, Miller & Li 1996, eq. 32 (p. 15); checked against tg.coul "
        "at n_e = n_p",
        DML,
        file=PAGE,
    ),
    Entry(
        "tg.vp",
        r"a(\gamma, \gamma_1) = \frac{3}{4}\thinspace\frac{c\sigma_T\ln"
        r"\Lambda}{\gamma\gamma_1pp_1}",
        "transcribed",
        "Vurm & Poutanen 2009, App. F, eqs. F1 and F3, after Nayakshin & "
        "Melia 1998",
        TEX_VP,
        file=PAGE,
    ),
    Entry(
        "tg.vplim",
        r"\lim_{\gamma_1 \to 1}a(\gamma, \gamma_1) = -\frac{3}{2}\thinspace"
        r"\frac{c\sigma_T\ln\Lambda}{\beta}",
        "derived",
        "tg.vp for background electrons at rest",
        TEX_VP,
        file=PAGE,
    ),
    Entry(
        "tg.lnL",
        r"\ln\Lambda = \ln\frac{\beta p^\ast}{\hbar\omega_p}",
        "model",
        "am3_mojo's Coulomb logarithm: the screening length v/omega_p over "
        "hbar/p*, omega_p of the gas electrons (coulomb.mojo coulomb_log, "
        "plasma_energy)",
        file=PAGE,
    ),
    Entry(
        "tg.pstar",
        r"p^\ast = m_e\left(\frac{\gamma - 1}{2}\right)^{1/2}",
        "derived",
        "tg.lnL for an electron",
        file=PAGE,
    ),
    Entry(
        "tg.sarazin9",
        r"b_\mathrm{Coul}(\gamma) \approx 1.2 \times 10^{-12}n_e",
        "transcribed",
        "Sarazin 1999, eq. 9 (p. 3), after Rephaeli 1979",
        SARAZIN,
        file=PAGE,
    ),
    Entry(
        "tg.asym",
        r"\frac{3}{2}\sigma_Tc\thinspace n_e\left(\ln\frac{m_e}{\sqrt{2}"
        r"\thinspace\hbar\omega_1}",
        "derived",
        "tg.coul and tg.lnL for an electron of gamma >> 1; the code's "
        "constants",
        file=PAGE,
    ),
    Entry(
        "tg.kn10",
        r"d\sigma = \pi r_e^2\thinspace\frac{m\thinspace d\omega'}{\omega^2}",
        "transcribed",
        "Berestetskii, Lifshitz & Pitaevskii 1982, eq. 86.10 (p. 357), the "
        "Klein-Nishina cross section in the energy of the scattered photon",
        LL4,
        file=PAGE,
    ),
    Entry(
        "tg.kn",
        r"\frac{d\sigma}{dx} = \frac{3\sigma_T}{8\epsilon}",
        "rearranged",
        "tg.kn10 in epsilon = omega/m and x = omega'/omega, with eq. 86.8 "
        "for the scattering angle (compton.mojo kn_spectrum)",
        LL4,
        file=PAGE,
    ),
    Entry(
        "tg.kntot",
        r"\sigma_\mathrm{KN} = \frac{3\sigma_T}{4}",
        "derived",
        "the integral of tg.kn over x; Berestetskii, Lifshitz & Pitaevskii "
        "1982, eq. 86.16 (p. 358)",
        LL4,
        file=PAGE,
    ),
    Entry(
        "tg.knloss",
        r"\lim_{\epsilon \to 0}\frac{1}{\epsilon\thinspace\sigma_T}",
        "derived",
        "the mean energy that a photon loses per scattering (tg.kn), in the "
        "Thomson limit",
        file=PAGE,
    ),
    Entry(
        "tg.bh",
        r"\frac{d\sigma}{dE_+} = \alpha r_e^2\thinspace\frac{p_+p_-}{k^3}",
        "rearranged",
        "Berestetskii, Lifshitz & Pitaevskii 1982, eq. 94.2 (p. 410), the "
        "Bethe-Heitler cross section at Z = 1 in units of the electron mass "
        "(pair_production.mojo bh_pair_spectrum)",
        LL4,
        file=PAGE,
    ),
    Entry(
        "tg.bhlogs",
        r"l_\pm = 2\ln(E_\pm + p_\pm)",
        "rearranged",
        "the logarithms of eq. 94.2, with E^2 - p^2 = 1 and E_+ + E_- = k",
        LL4,
        file=PAGE,
    ),
    Entry(
        "tg.bh946",
        r"\sigma_p = \frac{28}{9}\alpha r_e^2\left(\ln 2k - \frac{109}{42}"
        r"\right)",
        "transcribed",
        "Berestetskii, Lifshitz & Pitaevskii 1982, eq. 94.6 (p. 411), at "
        "Z = 1; checked against the integral of tg.bh",
        LL4,
        file=PAGE,
    ),
    Entry(
        "tg.maximon",
        r"\frac{2\pi}{3}\left(\frac{k - 2}{k}\right)^3",
        "transcribed",
        "Maximon 1968, eq. 10 (p. 81) with the parameter of eqs. 7 and 8 "
        "(p. 80): the series near the threshold; checked against the "
        "integral of tg.bh",
        MAXIMON,
        file=PAGE,
    ),
    Entry(
        "tg.maximon_high",
        r"\sigma_p = \alpha r_e^2\left[\frac{28}{9}\ln 2k - \frac{218}{27}",
        "transcribed",
        "Maximon 1968, eq. 12 (p. 81): the series far from the threshold; "
        "checked against the integral of tg.bh and against tg.bh946",
        MAXIMON,
        file=PAGE,
    ),
    Entry(
        "tg.bhangle",
        r"\frac{\alpha r_e^2}{2}\int_{-1}^{1} W(k, E_-, \xi)",
        "derived",
        "the integral over the angle of the cross section of AM3's "
        "Bethe-Heitler process (proton_gamma/electrons.mojo bh_sigma_W), "
        "which is eq. 94.1 over the directions of the positron, is tg.bh "
        "(target_gas/pair_production.mojo bh_pair_spectrum)",
        LL4,
        file=PAGE,
    ),
    Entry(
        "tg.pairrate",
        r"\frac{1}{t_\mathrm{pair}} = c\left[n_p\thinspace\sigma_p(k)",
        "model",
        "the pairs on the protons (tg.bh) and on the electrons: the total "
        "cross section of triplet pair production on an electron at rest "
        "(target_gas.mojo TargetGas.set_density, TargetGas.pair_density); "
        "the kinematics at its threshold and the lower limit of the nodes "
        "(pair_production.mojo pair_kernel)",
        file=PAGE,
    ),
    Entry(
        "tg.kernel",
        r"K_{ki} = c\thinspace\frac{d\sigma}{d\ln\epsilon}(\gamma_i, "
        r"\epsilon_k)",
        "model",
        "am3_mojo's emission kernel below the cut, for one charge of the gas "
        "per cm^3 (bremsstrahlung.mojo brems_kernel)",
        file=PAGE,
    ),
    Entry(
        "tg.cutbin",
        r"K_{ki} = \frac{c}{\epsilon_k\Delta}\int_{\ln\epsilon_k - "
        r"\Delta/2}^{\ln(\gamma_i - 1)}",
        "model",
        "the photon bin of the cut, by its photons' energy "
        "(bremsstrahlung.mojo brems_kernel, 8-point Gauss-Legendre); checked "
        "against the loss without this bin",
        file=PAGE,
    ),
    Entry(
        "tg.gridloss",
        r"\frac{(n_p + n_e)\Delta}{\gamma_i}\sum_k\epsilon_kK_{ki}",
        "model",
        "the e+- lose the energy of their photons, on the n_p + n_e charges "
        "of the gas (bremsstrahlung.mojo brems_kernel aloss1, target_gas.mojo "
        "TargetGas.brems_density, set_density)",
        file=PAGE,
    ),
    Entry(
        "tg.cut",
        r"\lim_{\gamma \to \infty}\gamma\left[\int_0^{1 - 1/\gamma}P(u)",
        "derived",
        "tg.lossint up to the cut gamma_f = 1, against tg.loss",
        file=PAGE,
    ),
    Entry(
        "tg.share",
        r"s = \frac{e^{-m\Delta} - x}{e^{-m\Delta}\left(1 - e^{-\Delta}"
        r"\right)}",
        "model",
        "the share of the lower of the two photon bins around the scattered "
        "photon (compton.mojo compton_kernels); the recoil electrons that "
        "lepton_deposit.mojo deposit_lepton_row leaves out",
        file=PAGE,
    ),
    Entry(
        "tg.sharesum",
        r"(1 - s)\thinspace e^{-m\Delta} + s\thinspace e^{-(m + 1)\Delta} = x",
        "derived",
        "tg.share keeps the energy of the scattered photon",
        file=PAGE,
    ),
    Entry(
        "tg.thomson",
        r"s\left(1 - e^{-\Delta}\right) = 1 - x",
        "derived",
        "tg.share at m = 0: the grid has the mean loss of tg.knloss where a "
        "scattering moves a photon by far less than one bin",
        file=PAGE,
    ),
]
ALSO = {
    "tg.xsec": (r"\gamma_f = \gamma - \epsilon",),
    "tg.bg353": (r"$Z(Z + 1)$ per nucleus",),
    "tg.charges": (
        r"so the electron density is $\sum n_ZZ$",
        r"$\sum n_ZZ^2 + n_e$ = $n_p + n_e$",
    ),
    "tg.lossint": (r"P(u) = 1 + (1 - u)^2 - \frac{2}{3}(1 - u)",),
    "tg.Pint": (r"\int_0^1 P(u)\ln\frac{1 - u}{u}\thinspace du = \frac{1}{6}",),
    "tg.dml33": (
        r"$t_{ff} = -\gamma/(d\gamma/dt)$",
        r"$t_{dyn} = R/c$",
        r"$\tau_p = n_p\sigma_TR$",
        r"$\sigma_T = 8\pi r_0^2/3$",
    ),
    "tg.sarazin10": (
        r"$4\alpha r_0^2c \times 2.6/1.2$ = $1.506 \times 10^{-16}$",
    ),
    "tg.coul": (r"$4\pi r_e^2 = (3/2)\sigma_T$",),
    "tg.cold": (
        r"$t_{Coul} = (\gamma - 1)m_pc^2/(-dE/dt)$",
        r"and $\ln\Lambda = 25\Lambda_{25}$",
    ),
    "tg.dml32": (
        r"$t_{Coul} = (\gamma - 1)m_ec^2/(-dE/dt)$",
        r"longer by the factor $n_p/n_e$",
    ),
    "tg.vp": (
        r"\chi(\gamma, \gamma_1) = \int_{\gamma_{rel}^-}^{\gamma_{rel}^+}"
        r"\frac{\gamma_{rel}^2}{p_{rel}(\gamma_{rel} - 1)}\thinspace "
        r"d\gamma_{rel}",
        r"$\gamma_{rel}^\pm = \gamma\gamma_1 \pm pp_1$",
    ),
    "tg.kn": (r"\mu = 1 - \frac{1}{\epsilon}\left(\frac{1}{x} - 1\right)",),
    "tg.bhlogs": (r"L = 2\ln\frac{E_+E_- + p_+p_- + 1}{k}",),
    "tg.maximon": (r"\rho = \frac{2k - 4}{2 + k + 2\sqrt{2k}}",),
    "tg.lnL": (
        r"p^\ast = \frac{m_ep}{\sqrt{s}}",
        r"s = m^2 + m_e^2 + 2m_eE",
        r"\hbar\omega_p = \hbar\left(\frac{4\pi n_ee^2}{m_e}\right)^{1/2}",
    ),
}

# ------------------------------------------------------ the transcriptions
# The checks read the cited pages of the PDF files (common/pdf.py). A page
# has the number that the source prints on it. FIRST holds the number of the
# first page of each file. The two preprints start at 1. The book has pages
# before its p. 1: its number here holds for the pages 356 to 411.
FIRST = {BG_FILE: 237, MAXIMON_FILE: 79, LL_FILE: -16}


def on_page(what, name, page, *snippets):
    return in_pdf(what, name, page, *snippets, first=FIRST.get(name, 1))


# Blumenthal & Gould 1970 (a scan), p. 247, eq. 3.1: the cross section "for
# emitting a bremsstrahlung photon of energy within hbar d omega" on an
# unshielded static charge Ze, E_f = E_i - hbar omega. It is exact in the
# highly relativistic limit (their Sec. 3.3, p. 249). Sec. 3.4 (pp. 250-251):
# with one electron at rest, e-e bremsstrahlung is "identical to that for
# electron-proton bremsstrahlung", and positrons radiate as electrons do.
# Sec. 5.4 (p. 266): "an electron is likely to lose a significant portion of
# its energy to one photon".
# The text of the PDF does not hold the form of this equation. It does not
# hold the number (3.1) on p. 247 either. So tg.bg31 reads the sentences
# around the equation there, and the number with the same words on p. 249.
BG_31 = (
    r"4Z^2\alpha r_0^2\frac{d\omega}{\omega}\frac{1}{E_i^2}"
    r"(E_i^2 + E_f^2 - \frac{2}{3}E_iE_f)"
    r"(\ln\frac{2E_iE_f}{mc^2\hbar\omega} - \frac{1}{2})"
)
# p. 255, eq. 3.53, -(dE/dt) for weak shielding or a completely ionized
# medium, E and E_i in units of mc^2. The sum N_Z of n_Z Z (Z + 1) runs over
# the charges Z. Its Z (Z + 1) is Z^2 for the nucleus and Z for its electrons:
# the medium is neutral.
# The text of the PDF does not hold the form of this equation. It mixes the
# two columns of p. 255 and does not hold the number (3.53). So tg.bg353 reads
# the label of the equation, "(weak shielding or completely ionized)", and
# the numbers of the equations before and after it.
BG_353 = r"4\alpha r_0^2c(N_Z)(\ln 2E_i - \frac{1}{3})E_i"
# Dermer, Miller & Li 1996 (astro-ph/9508069v1, a PDF), p. 3: "the Thomson
# depth tau_p = n_p sigma_T R", for a corona of radius R (also eq. 2, p. 4),
# and p. 4, eq. 6: the dynamical time scale t_dyn = R/c. Eq. 7 (p. 4) defines
# a loss time scale as |gamma-dot/(gamma - 1)|^-1.
# The text of the PDF does not hold the forms of the equations of this
# source. It holds each equation as the row of its glyphs in the order of
# print. A fraction is its numerator and then its denominator, without the
# bar. An exponent is a character on the line. So the checks read the
# characters of each equation, and not its form (dml_page and dml_row below).
DML_TAU = r"n_p\sigma_T R"
DML_TDYN = "R/c"
# P. 15, Sec. 3.2: the
# Coulomb energy-loss rate of an electron, "-gamma-dot_Coul = 4 pi n_p r_e^2
# c ln Lambda / beta (see Gould 1972 ...)". The plasma is neutral hydrogen
# (eq. 33 below): n_p is also the density of its electrons, which take the
# energy. The code has the electron density n_e of the gas in its place.
DML_COUL = r"4\pi n_pr_e^2c\ln\Lambda/\beta"
# p. 15, eq. 32, valid for beta >> (3 theta_e)^(1/2), and eq. 33, for "a fully
# ionized hydrogen plasma (e.g., Blumenthal & Gould 1970)". Eq. 33 has square
# brackets around the logarithm, as the PDF prints them.
DML_32 = r"\frac{2(p - \beta)}{75\tau_p\Lambda_{25}}"
# The sign for "far above" in the range is one of the control characters
# that dml_page leaves out.
DML_32_RANGE = r"\beta \gg (3\theta_e)^{1/2}"
DML_33 = r"\frac{\pi}{3\alpha_f\tau_p[\ln(2\gamma) - 1/3]}"
# p. 13, eq. 29, for protons, from Mannheim & Schlickeiser's eq. 4.22, with
# "the Coulomb logarithm Lambda ... given by Lambda = 25 Lambda_25". Their
# Lambda is the ln Lambda of the page (tg.dml32 confirms it).
DML_29 = (
    r"49\frac{(3.8\theta_{pl}^{3/2} + \beta^3)(\gamma - 1)}"
    r"{\tau_p\beta^2\Lambda_{25}}"
)
DML_LOG = r"25\Lambda_{25}"


# The text of this PDF holds the name of each glyph after a "/": "/3" for 3
# and "/BnZr" for the minus sign. A letter of a word has no "/". The name of
# a Greek letter is a control character. It is the character with the code
# of the letter in the font of the formulas (the math italic font of TeX).
# The text does not say the font of a glyph, and the same code is another
# glyph in another font. So this table holds for the formulas, and not for
# the words.
DML_GREEK = {
    "Lambda": "\x03",
    "alpha": "\x0b",
    "beta": "\x0c",
    "gamma": "\x0d",
    "theta": "\x12",
    "pi": "\x19",
    "sigma": "\x1b",
    "tau": "\x1c",
}
DML_NAMES = {code: f"<{name}>" for name, code in DML_GREEK.items()}
DML_NAMES["BnZr"] = "-"


def dml_page(page):
    """The font of the formulas names the fraction slash "=", the decimal
    point ":", the comma ";" and the dot above a letter "_". The function
    leaves out the control characters that are not in DML_GREEK. They are
    signs such as the tilde of the sign for "about equal"."""
    text = pdf.page_text(DML_FILE, page)
    if text is None:
        return None
    name = lambda m: DML_NAMES.get(m.group(1), m.group(1))
    text = re.sub(r"/(BnZr|[^ \n/])", name, text)
    return pdf.flat(re.sub(r"[\x00-\x1f]", " ", text))


def dml_row(tex):
    """The PDF prints the numerator of a fraction before its denominator, as
    TeX writes them. It prints an exponent before the index of the same
    letter, and the dot above a letter before the letter."""
    tex = re.sub(r"_(\{[^{}]*\}|\w)\^(\{[^{}]*\}|\w)", r"\2\1", tex)
    names = {"ln": "ln", "dot": "˙", **{n: f"<{n}>" for n in DML_GREEK}}
    tex = re.sub(r"\\([A-Za-z]+)", lambda m: names.get(m.group(1), ""), tex)
    tex = re.sub(r"[{}_^\s]", "", tex)
    return tex.translate(str.maketrans("/.˙", "=:_"))


def in_dml(what, page, *rows):
    text = dml_page(page)
    if text is None:
        return absent(what, DML_FILE)
    lost = [r for r in rows if pdf.flat(r) not in text]
    return Result(
        what,
        not lost,
        f"p. {page} of {DML_FILE}"
        if not lost
        else f"not on p. {page} of {DML_FILE}: {' | '.join(lost)[:200]}",
    )


# Sarazin 1999 (astro-ph/9901061v2, a PDF), p. 3, eq. 9, b_Coul(gamma) =
# -d gamma/dt ~ 1.2e-12 n_e [1.0 + ln(gamma/n_e)/75] s^-1, and p. 4, eq. 10,
# b_brem ~ 1.51e-16 n_e gamma [ln(gamma) + 0.36] s^-1: "includes
# electron-ion and electron-electron bremsstrahlung, and assumes a helium
# abundance by number of 10% of hydrogen"
SARAZIN_9 = ("1.2", -12, "75")
SARAZIN_10 = ("1.51", -16, "0.36")
HE_PER_H = sp.Rational(1, 10)


def sarazin_rows():
    """The text of the PDF holds the form of eq. 10. It holds the fraction
    of eq. 9 as its numerator and then its denominator, without the bar."""
    k9, p9, div9 = SARAZIN_9
    k10, p10, const10 = SARAZIN_10
    return (
        f"bCoul(γ) ≈ {k9} × 10{p9}ne [ 1.0 + ln(γ/ne) {div9} ] s−1 , (9)",
        f"bbrem(γ) ≈ {k10} × 10{p10}neγ[ln(γ) + {const10}]s−1 , (10)",
    )


# Vurm & Poutanen 2009, App. F, from the TeX source: eqs. F1, F3 (with its
# primitive) and F5, and the Coulomb logarithm
VP_F1 = (
    r"a(\gamma,\gamma_1) = \frac{3}{4} \frac{c \sigmat \ln{\Lambda}}"
    r"{\gamma\gamma_1 p p_1} (\gamma_1 - \gamma) \, \chi(\gamma,\gamma_1)"
)
VP_F3 = (
    r"\chi(\gamma,\gamma_1) = \int_{\gamma_{\rm rel}^{-}}^{\gamma_{\rm rel}"
    r"^{+}}",
    r"\frac{\gammarel^2}{\prel \, (\gammarel-1)} \, \rmd \gammarel =",
    r"\left.\left[ \prel - \frac{\gammarel + 1 }{\prel} + \ln(\gammarel + "
    r"\prel) \right] \right|_{\gamma_{\rm rel}^{-}}^{\gamma_{\rm rel}^{+}}",
)
VP_F5 = r"\gamma_{\rm rel}^{\pm} = \gamma\gamma_1 \pm p p_1."
VP_LOG = r"where $\ln\Lambda\sim20$ is the Coulomb logarithm"

# ------------------------------------------------------------- the symbols
Z, al, r0, c = sp.symbols("Z alpha r_0 c", positive=True)
Ei, Ef, m, hw = sp.symbols("E_i E_f m hbar_omega", positive=True)
g, eps, u = sp.symbols("gamma epsilon u", positive=True)
n_p, n_e, n_Z, R = sp.symbols("n_p n_e n_Z R", positive=True)
sT, me, mp_, b = sp.symbols("sigma_T m_e m_p beta", positive=True)
lnL, L25, re_ = sp.symbols("lnLambda Lambda_25 r_e", positive=True)
E, p, hbar = sp.symbols("E p hbar", positive=True)
g1, p1, X = sp.symbols("gamma_1 p_1 chi", positive=True)
hw1, e_ch = sp.symbols("hbar_omega_1 e", positive=True)
v, w = sp.symbols("v w", positive=True)

CONST = mojo_constants.read(
    (
        "SIGMA_T",
        "C_LIGHT",
        "MASS_E",
        "MASS_P",
        "ALPHA",
        "H_PLANCK",
        "E_CHARGE",
        "MEC2_ERG",
        "PI",
    )
)


def mpf(x):
    return mp.mpf(str(sp.N(x, 40)))


def mpf_of(x):
    """rounds_to takes a sympy number."""
    return sp.Rational(mp.nstr(x, 30))


def spaced(tex):
    """latex.to_sympy does not read a letter token next to letters
    (sigma_Tm_e) as a token. So sigma_T needs a space after it."""
    return tex.replace(r"\sigma_T", r"\sigma_T ")


def rhs(tex):
    return latex.sides(tex)[1]


def cong(tex):
    left, right = tex.split(r"\cong")
    return right.strip().rstrip(",.").strip()


def number(text):
    return sp.Rational(text)


# ------------------------------------------------------- bremsstrahlung
def per_dlnw(tex):
    piece = r"\frac{d\omega}{\omega}"
    if tex.count(piece) != 1:
        raise LookupError(f"no single {piece} in {tex}")
    return tex.replace(piece, "")


BG31_TOKENS = {
    "Z": Z,
    r"\alpha": al,
    "r_0": r0,
    "E_i": Ei,
    "E_f": Ef,
    r"\hbar\omega": hw,
    "m": m,
    "c": c,
}


def readme_bg31():
    eq = L.display(r"d\sigma = 4Z^2\alpha r_0^2")
    return L.to_sympy(per_dlnw(rhs(eq)), BG31_TOKENS)


def readme_xsec():
    eq = L.display(r"\frac{d\sigma}{d\ln\epsilon} = 4\alpha r_0^2")
    gf = L.to_sympy(
        rhs(L.part(eq, r"\gamma_f =")), {r"\gamma": g, r"\epsilon": eps}
    )
    tokens = {
        r"\alpha": al,
        "r_0": r0,
        r"\gamma_f": gf,
        r"\gamma": g,
        r"\epsilon": eps,
    }
    return L.to_sympy(rhs(L.part(eq, r"\frac{d\sigma}")), tokens)


def readme_sum():
    eq = L.display(r"-\frac{dE}{dt} = 4\alpha r_0^2c\left(\sum n_ZZ(Z + 1)")
    inner = latex.between(eq, r"\left(\sum ", r"\right)")
    return L.to_sympy(inner, {"n_Z": n_Z, "Z": Z})


def readme_bg353():
    eq = L.display(r"-\frac{dE}{dt} = 4\alpha r_0^2c\left(\sum n_ZZ(Z + 1)")
    tex = rhs(eq).replace(r"\left(\sum n_ZZ(Z + 1)\right)", "(N_Z)")
    return L.to_sympy(
        tex,
        {"N_Z": sp.Symbol("N_Z"), r"\alpha": al, "r_0": r0, "c": c, "E_i": Ei},
    )


def bg353():
    return L.to_sympy(
        BG_353,
        {"N_Z": sp.Symbol("N_Z"), r"\alpha": al, "r_0": r0, "c": c, "E_i": Ei},
    )


SPECIES = {"n_Z": n_Z, "Z": Z}


def summand(tex):
    tex = tex.strip()
    if not tex.startswith(r"\sum "):
        raise ValueError(f"not a sum: {tex}")
    return L.to_sympy(tex[len(r"\sum ") :], SPECIES)


def readme_charges():
    eq = L.display(r"\sum n_ZZ^2 + \sum n_ZZ =")
    left, right = L.sides(eq.rstrip("."))
    nuclei, electrons = latex.split_top(left, " + ")
    return summand(nuclei), summand(electrons), summand(right)


def over_nuclei(term, species):
    return sum(term.subs({Z: z, n_Z: dens}) for z, dens in species)


HYDROGEN = [(1, n_p)]


def readme_gas_sum():
    line = L.line(r"So am3_mojo takes the sum $\sum n_ZZ^2 + n_e$ = ")
    general, value = re.search(
        r"takes the sum \$([^$]+)\$ = \$([^$]+)\$\.", line
    ).groups()
    nuclei, electrons = latex.split_top(general, " + ")
    return (
        summand(nuclei),
        L.to_sympy(electrons, {"n_e": n_e}),
        L.to_sympy(value, {"n_p": n_p, "n_e": n_e}),
    )


def readme_hydrogen_sum():
    line = L.line(r"For neutral hydrogen, $n_e = n_p$, this is $")
    return L.to_sympy(
        latex.between(line, r"$n_e = n_p$, this is $", "$"), {"n_p": n_p}
    )


@derivation("tg.charges")
def check_charges():
    """The e+- radiate on the nuclei (sum n_Z Z^2) and on the n_e electrons
    of the gas. In a neutral medium, the two add up to eq. 3.53's sum, and in
    am3_mojo's gas they are n_p + n_e. The scan holds the sentences of
    Sec. 3.4 by which an electron at rest counts as a proton does."""
    nuclei, electrons, total = readme_charges()
    Za, Zb, na, nb = sp.symbols("Z_a Z_b n_a n_b", positive=True)
    two = [(Za, na), (Zb, nb)]
    neutral = L.after(r"so the electron density is $")
    gas_nuclei, gas_electrons, gas_value = readme_gas_sum()
    gas = over_nuclei(gas_nuclei, HYDROGEN) + gas_electrons
    hydrogen = readme_hydrogen_sum()
    return [
        exact(
            "sum n_Z Z^2 + sum n_Z Z = sum n_Z Z (Z + 1), two kinds of nuclei",
            over_nuclei(nuclei, two)
            + over_nuclei(electrons, two)
            - over_nuclei(total, two),
        ),
        exact(
            "the right side is the sum of the page's eq. 3.53",
            total - readme_sum(),
        ),
        exact(
            "the second sum is the electron density of a neutral medium, "
            "sum n_Z Z (the page), Z electrons per nucleus",
            electrons - summand(neutral),
        ),
        exact(
            "the general sum has the first summand, and n_e for the electrons",
            (gas_nuclei - nuclei) ** 2 + (gas_electrons - n_e) ** 2,
        ),
        exact(
            "for protons (Z = 1, n_Z = n_p) and any n_e, it is n_p + n_e "
            "(the page)",
            gas - gas_value,
        ),
        exact(
            "at n_e = n_p, it is 2 n_p (the page), eq. 3.53's sum for hydrogen",
            (gas.subs(n_e, n_p) - hydrogen) ** 2
            + (hydrogen - over_nuclei(readme_sum(), HYDROGEN)) ** 2,
        ),
        on_page(
            "the scan's heading of Sec. 3.4 (p. 250)",
            BG_FILE,
            250,
            "3.4 Electron-Electron Bremsstrahlung",
        ),
        on_page(
            "the scan's sentences on an electron at rest and on positrons "
            "(Sec. 3.4, p. 251)",
            BG_FILE,
            251,
            "the cross section for e-e bremsstrahlung where one electron is "
            "initially at rest should be identical to that for "
            "electron-proton bremsstrahlung",
            "bremsstrahlung from incident positrons",
            "would also be equivalent",
        ),
    ]


LOSSINT = r"(n_p + n_e)\thinspace c\int_0^1 4\alpha r_0^2\thinspace P(u)"


def readme_P():
    eq = L.display(LOSSINT)
    return L.to_sympy(rhs(L.part(eq, "P(u) =")), {"u": u})


def readme_lossint():
    eq = L.display(LOSSINT)
    right = rhs(L.part(eq, r"-\frac{1}{\gamma}"))
    if right.count(r"\int_0^1 ") != 1 or not right.endswith("du"):
        raise ValueError(right)
    head, body = right.split(r"\int_0^1 ")
    pre = L.to_sympy(head, {"n_p": n_p, "n_e": n_e, "c": c})
    tokens = {
        "P(u)": readme_P(),
        r"\alpha": al,
        "r_0": r0,
        r"\gamma": g,
        "u": u,
    }
    return pre, L.to_sympy(body[:-2], tokens)


def integral01(f):
    f = sp.expand(sp.expand_log(f, force=True))
    return sp.simplify(sp.integrate(f, (u, 0, 1)))


@derivation("tg.bg31")
def check_bg31():
    """The page's eq. 3.1 is the transcription. The scan holds the sentences
    before and after the equation on p. 247. It holds the number (3.1) with
    the words of the first sentence on p. 249. Nothing compares the form of
    the equation with the scan."""
    return [
        on_page(
            "the scan's sentences before and after eq. 3.1 (p. 247)",
            BG_FILE,
            247,
            "3.1 Low-Frequency Limit",
            "electrons incident on an unshielded static charge Ze",
            "section for emitting a bremsstrahlung photon of energy",
            "is (cf. JR55)",
            "In the low-frequency limit this expression reduces to",
        ),
        on_page(
            "the scan's number (3.1) for this cross section, exact in the "
            "highly relativistic limit (Sec. 3.3, p. 249)",
            BG_FILE,
            249,
            "the exact (in the highly relativistic limit) expression (3.1) "
            "for the cross section for emitting a bremsstrahlung photon of "
            "energy",
        ),
        exact(
            "the page's eq. 3.1 = Blumenthal & Gould's (p. 247)",
            readme_bg31() - L.to_sympy(per_dlnw(BG_31), BG31_TOKENS),
        ),
    ]


@derivation("tg.xsec")
def check_xsec():
    """The page's d sigma / d ln eps is Blumenthal & Gould's eq. 3.1 at Z = 1,
    with the energies in units of mc^2 and d omega / omega = d ln eps.
    tg.bg31 compares the page's eq. 3.1 with the transcription."""
    units = {
        Z: 1,
        Ei: g * m * c**2,
        Ef: (g - eps) * m * c**2,
        hw: eps * m * c**2,
    }
    xsec = readme_xsec()
    return [
        exact(
            "d sigma / d ln eps = eq. 3.1 at Z = 1, E = gamma mc^2, "
            "hbar omega = eps mc^2",
            xsec - readme_bg31().subs(units),
        ),
    ]


@derivation("tg.lossint")
def check_lossint():
    """The loss integral is the cross section weighted with the photon's
    energy share, on the n_p + n_e charges of the gas per unit volume.
    The prefactor is c times the sum of tg.charges for protons and any n_e.
    At n_e = n_p, it is c times the sum of eq. 3.53 for hydrogen (Z = 1,
    n_Z = n_p)."""
    pre, integrand = readme_lossint()
    share = (eps / g) * sp.diff(sp.log(eps), eps) * sp.diff(u * g, u)
    gas_nuclei, gas_electrons, _ = readme_gas_sum()
    gas = over_nuclei(gas_nuclei, HYDROGEN) + gas_electrons
    dens = {"n_p": n_p, "n_e": n_e}
    photon_rate = L.to_sympy(
        latex.between(
            L.line(r"\thinspace d\sigma/d\ln\epsilon$ photons per unit time"),
            "emits $",
            r"\thinspace d\sigma/d\ln\epsilon$",
        ),
        {**dens, "c": c},
    )
    eps_k, Delta = sp.symbols("epsilon_k Delta", positive=True)
    kernel = L.display(r"(\gamma_i, \epsilon_k).")
    kernel_factor = L.to_sympy(
        latex.between(kernel, "K_{ki} = ", r"\thinspace\frac{d\sigma}"),
        {"c": c},
    )
    cutbin = L.display(r"\int_{\ln\epsilon_k - \Delta/2}^{\ln(\gamma_i - 1)}")
    cut_factor = L.to_sympy(
        latex.between(cutbin, "K_{ki} = ", r"\int_{\ln\epsilon_k"),
        {"c": c, r"\epsilon_k": eps_k, r"\Delta": Delta},
    )
    factor = L.to_sympy(
        L.inline(r"(E_i^2 + E_f^2 - 2E_iE_f/3)/E_i^2"), {"E_i": Ei, "E_f": Ef}
    )
    return [
        exact(
            "P(u) = the factor of eq. 3.1 (the text) at E_f = (1 - u) E_i",
            factor.subs(Ef, (1 - u) * Ei) - readme_P(),
        ),
        exact(
            "the page's eq. 3.1 has this factor",
            readme_bg31()
            - 4
            * Z**2
            * al
            * r0**2
            * factor
            * (sp.log(2 * Ei * Ef / (m * c**2 * hw)) - sp.S.Half),
        ),
        exact(
            "the photon rate (the text) has the prefactor of the loss",
            photon_rate - pre,
        ),
        exact(
            "the cut bin has the kernel's factor over eps_k Delta",
            cut_factor - kernel_factor / (eps_k * Delta),
        ),
        exact(
            "the integrand = d sigma / d ln eps at eps = u gamma",
            integrand - readme_xsec().subs(eps, u * g),
        ),
        exact(
            "(eps / gamma) d ln eps = du at eps = u gamma",
            share.subs(eps, u * g) - 1,
        ),
        exact(
            "the prefactor (n_p + n_e) c = c (sum n_Z Z^2 + n_e) at Z = 1, "
            "n_Z = n_p (tg.charges), any n_e",
            pre - c * gas,
        ),
        exact(
            "at n_e = n_p, the prefactor = c n_Z Z (Z + 1) at Z = 1, "
            "n_Z = n_p (eq. 3.53's sum)",
            pre.subs(n_e, n_p) - c * over_nuclei(readme_sum(), HYDROGEN),
        ),
    ]


def readme_Pint():
    eq = L.display(r"\int_0^1 P(u)\thinspace du = 1")
    first, second = L.parts(eq)
    if first != r"\int_0^1 P(u)\thinspace du = 1":
        raise ValueError(first)
    left, right = L.sides(second)
    inner = latex.between(left, r"\int_0^1 ", r"\thinspace du")
    tokens = {"P(u)": readme_P(), "u": u}
    return L.to_sympy(inner, tokens), L.to_sympy(right, {})


@derivation("tg.Pint")
def check_Pint():
    """The integrals of P over 0 < u < 1 are 1 and 1/6."""
    P = readme_P()
    f, value = readme_Pint()
    return [
        exact("int_0^1 P du = 1", integral01(P) - 1),
        exact("int_0^1 P ln((1 - u)/u) du = 1/6", integral01(f) - value),
    ]


def readme_loss():
    eq = L.display(r"4\alpha r_0^2\thinspace c\thinspace(n_p + n_e)")
    tokens = {
        r"\alpha": al,
        "r_0": r0,
        "c": c,
        "n_p": n_p,
        "n_e": n_e,
        r"\gamma": g,
    }
    return L.to_sympy(rhs(eq), tokens)


def readme_t_dyn():
    return L.to_sympy(rhs(L.inline(r"t_{dyn} = R/c")), {"R": R, "c": c})


@derivation("tg.bg353")
def check_bg353():
    """The page's eq. 3.53 is the transcription. The scan holds the label of
    the equation on p. 255, and the numbers of the equations before and
    after it. It does not hold the number (3.53) there. Nothing compares the
    form of the equation with the scan."""
    return [
        on_page(
            "the scan's label of eq. 3.53 and the numbers of eqs. 3.52 and "
            "3.54 (p. 255)",
            BG_FILE,
            255,
            "(3.52)",
            "(weak shielding or completely ionized)",
            "(strong shielding) . (3.54)",
        ),
        exact(
            "the page's eq. 3.53 = Blumenthal & Gould's (p. 255)",
            readme_bg353() - bg353(),
        ),
    ]


@derivation("tg.loss")
def check_loss():
    """The loss 4 alpha r_0^2 c (n_p + n_e) (ln 2 gamma - 1/3) is the
    integral of the loss integrand for any n_p and n_e, and eq. 3.53 for
    hydrogen at n_e = n_p. The scan holds the sentence of Sec. 5.4 on the
    loss to one photon, which the page cites."""
    pre, integrand = readme_lossint()
    loss = readme_loss()
    one_charge = integral01(readme_xsec().subs(eps, u * g))
    line = L.line(r"For $n_e = n_p$, this is eq. 3.53 with the sum $")
    hydrogen = L.to_sympy(
        latex.between(line, r"this is eq. 3.53 with the sum $", "$"),
        {"n_p": n_p},
    )

    def eq353(total):
        return bg353().subs(sp.Symbol("N_Z"), total).subs(Ei, g) / g

    source = eq353(over_nuclei(readme_sum(), HYDROGEN))
    return [
        exact(
            "(n_p + n_e) c int_0^1 (integrand) du = the loss, any n_p and n_e",
            pre * integral01(integrand) - loss,
        ),
        exact(
            "the loss = c (n_p + n_e) int_0^1 (d sigma / d ln eps at "
            "eps = u gamma) du, one charge's integral",
            loss - c * (n_p + n_e) * one_charge,
        ),
        exact(
            "the sum of eq. 3.53 for hydrogen = 2 n_p (the page)",
            hydrogen - over_nuclei(readme_sum(), HYDROGEN),
        ),
        exact(
            "at n_e = n_p, the loss = eq. 3.53 / E_i at the sum 2 n_p",
            loss.subs(n_e, n_p) - source,
        ),
        exact(
            "for any n_e, the loss = eq. 3.53's form / E_i at the sum "
            "n_p + n_e (tg.charges)",
            loss - eq353(readme_gas_sum()[2]),
        ),
        on_page(
            "the scan's sentence on the loss to one photon (Sec. 5.4, p. 266)",
            BG_FILE,
            266,
            "an electron is likely to lose a significant portion of its "
            "energy to one photon",
        ),
    ]


@derivation("tg.dml33")
def check_dml33():
    """Dermer, Miller & Li's eq. 33 is the loss tg.loss at n_e = n_p as a
    time scale.
    The page's eq. 33 is the transcription. Their plasma is neutral
    hydrogen. The PDF holds the characters of eq. 33, of the Thomson depth
    and of the dynamical time (dml_page)."""
    tok = {
        r"\alpha_f": al,
        r"\tau_p": n_p * sT * R,
        r"\gamma": g,
    }
    page = L.to_sympy(cong(L.display(r"\frac{t_{ff}}{t_{dyn}} \cong")), tok)
    sigma = L.to_sympy(rhs(L.inline(r"\sigma_T = 8\pi r_0^2/3")), {"r_0": r0})
    tau = L.to_sympy(
        spaced(rhs(L.inline(r"\tau_p = n_p\sigma_TR"))),
        {"n_p": n_p, r"\sigma_T": sT, "R": R},
    )
    gdot = sp.Symbol("gamma_dot")
    t_ff = L.to_sympy(
        rhs(L.inline(r"t_{ff} = -\gamma/(d\gamma/dt)")),
        {r"d\gamma/dt": gdot, r"\gamma": g},
    ).subs(gdot, -g * readme_loss())
    general = (t_ff / readme_t_dyn()).subs(r0, sp.sqrt(3 * sT / (8 * sp.pi)))
    derived = general.subs(n_e, n_p)
    return [
        in_dml(
            "the PDF's characters of eq. 33, for a fully ionized hydrogen "
            "plasma (p. 15)",
            15,
            "fully ionized hydrogen plasma (e.g., Blumenthal & Gould 1970), "
            f"we obtain t ff t dyn = {dml_row(DML_33)} ; (33)",
        ),
        in_dml(
            "the PDF's characters of the Thomson depth (p. 3)",
            3,
            "the Thomson depth " + dml_row(r"\tau_p = " + DML_TAU),
        ),
        in_dml(
            "the PDF's characters of the dynamical time, eq. 6, and the "
            "number of eq. 7 (p. 4)",
            4,
            "The dynamical time scale of the system is given by t dyn [s] "
            + dml_row(DML_TDYN)
            + " =",
            "; (6) and the Thomson energy-loss time scale for an electron "
            "is given by",
            "; (7)",
        ),
        exact(
            "the page's eq. 33 = Dermer et al.'s",
            page - L.to_sympy(DML_33, tok),
        ),
        exact(
            "sigma_T = 8 pi r_0^2 / 3 (the page)",
            sigma.subs(r0, sp.sqrt(3 * sT / (8 * sp.pi))) - sT,
        ),
        exact(
            "tau_p = n_p sigma_T R (the page) = Dermer et al.'s (p. 3)",
            tau - L.to_sympy(DML_TAU, {"n_p": n_p, r"\sigma_T": sT, "R": R}),
        ),
        exact(
            "t_dyn = R/c (the page) = Dermer et al.'s eq. 6 (p. 4)",
            readme_t_dyn() - L.to_sympy(DML_TDYN, {"R": R, "c": c}),
        ),
        exact(
            "t_ff / t_dyn from the loss at n_e = n_p = eq. 33", derived - page
        ),
        exact(
            "for any n_e, t_ff / t_dyn = eq. 33 times 2 n_p / (n_p + n_e)",
            general - page * 2 * n_p / (n_p + n_e),
        ),
    ]


@derivation("tg.sarazin10")
def check_sarazin10():
    """Sarazin's eq. 10 is eq. 3.53 for a neutral gas with 10 % helium by
    number.
    The PDF holds eq. 10 with this module's numbers, and the sentence on the
    helium.
    The sum n_Z Z (Z + 1) is 2.6 n_H, and the gas holds 1.2 n_H electrons.
    The code's constants give 4 alpha r_0^2 c 2.6/1.2 = 1.506e-16 cm^3/s and
    ln 2 - 1/3 = 0.360, which round to Sarazin's 1.51e-16 and 0.36."""
    nH = sp.Symbol("n_H", positive=True)
    S = readme_sum()
    mix = [(1, nH), (2, HE_PER_H * nH)]
    total = over_nuclei(S, mix)
    electrons = nH + 2 * HE_PER_H * nH
    gas_nuclei = over_nuclei(readme_gas_sum()[0], mix)
    nuclei_text, electrons_text = re.search(
        r"The nuclei give \$([\d.]+)n_\\mathrm\{H\}\$ of the sum, and the "
        r"electrons give \$([\d.]+)n_\\mathrm\{H\}\$\.",
        L.line(r"The nuclei give $"),
    ).groups()
    line = L.line(r"For $n_\mathrm{He} = 0.1n_\mathrm{H}$, the sum is ")
    sum_text, ne_text = re.search(
        r"the sum is \$([\d.]+)n_\\mathrm\{H\}\$, and the gas holds "
        r"\$n_e = ([\d.]+)n_\\mathrm\{H\}\$",
        line,
    ).groups()
    factor_text, const_text = re.search(
        r"\$4\\alpha r_0\^2c \\times 2\.6/1\.2\$ = \$([^$]+)\$ cm³ s⁻¹\. "
        r"The constant is \$\\ln 2 - 1/3\$ = ([\d.]+)\.",
        line,
    ).groups()
    eq = L.display(r"b_\mathrm{brem}(\gamma) \approx")
    printed = re.search(
        r"\\approx ([\d.]+) \\times 10\^\{(-\d+)\}n_e\\gamma"
        r"\[\\ln\(\\gamma\) \+ ([\d.]+)\]",
        eq,
    ).groups()
    re2 = 3 * CONST["SIGMA_T"] / (8 * CONST["PI"])
    factor = 4 * CONST["ALPHA"] * re2 * CONST["C_LIGHT"] * total / electrons
    const = mpf(sp.log(2) - sp.Rational(1, 3))
    A = sp.Symbol("A", positive=True)
    form = A * (sp.log(2 * g) - sp.Rational(1, 3))
    sarazin = A * (sp.log(g) + sp.log(2) - sp.Rational(1, 3))
    return [
        on_page(
            "the PDF prints eq. 10 with these numbers (p. 4)",
            SARAZIN_FILE,
            4,
            "(e.g., Blumenthal & Gould 1970) " + sarazin_rows()[1],
        ),
        on_page(
            "the PDF's sentence on the electrons and the helium (p. 4)",
            SARAZIN_FILE,
            4,
            "includes electron-ion and electron-electron bremsstrahlung, "
            f"and assumes a helium abundance by number of {100 * HE_PER_H}% "
            "of hydrogen",
        ),
        Result(
            "the page's eq. 10 is Sarazin's (p. 4)",
            printed == (SARAZIN_10[0], str(SARAZIN_10[1]), SARAZIN_10[2]),
            f"{printed}",
        ),
        exact(
            f"the sum for 10 % helium = {sum_text} n_H (the page)",
            total - number(sum_text) * nH,
        ),
        exact(
            f"the electrons = {ne_text} n_H (the page)",
            electrons - number(ne_text) * nH,
        ),
        exact(
            f"sum n_Z Z^2 = {nuclei_text} n_H and n_e = {electrons_text} n_H "
            "(the page)",
            (gas_nuclei - number(nuclei_text) * nH) ** 2
            + (electrons - number(electrons_text) * nH) ** 2,
        ),
        exact(
            "sum n_Z Z^2 + n_e (tg.charges) = eq. 3.53's sum in this "
            "neutral gas",
            gas_nuclei + electrons - total,
        ),
        exact("ln 2 gamma - 1/3 = ln gamma + (ln 2 - 1/3)", form - sarazin),
        Result(
            f"4 alpha r_0^2 c 2.6/1.2 = {factor_text} (the page) and "
            f"{printed[0]}e{printed[1]} (Sarazin)",
            rounds_to(factor, factor_text)
            and rounds_to(factor, f"{printed[0]}e{printed[1]}"),
            f"{mp.nstr(mpf(factor), 6)} cm^3 s^-1",
        ),
        Result(
            f"ln 2 - 1/3 = {const_text} (the page) and {printed[2]} (Sarazin)",
            rounds_to(const, const_text) and rounds_to(const, printed[2]),
            f"{mp.nstr(const, 6)}",
        ),
    ]


# ------------------------------------------------------------- Coulomb
def readme_dmlcoul():
    eq = L.display(r"-\dot\gamma_{Coul} = 4\pi n_pr_e^2c")
    tokens = {"n_p": n_p, "r_e": re_, "c": c, r"\ln\Lambda": lnL, r"\beta": b}
    return L.to_sympy(rhs(eq), tokens)


def readme_coul():
    eq = L.display(r"\sigma_Tm_ec^3n_e\frac{\ln\Lambda}{\beta}")
    tokens = {
        r"\sigma_T": sT,
        "m_e": me,
        "c": c,
        "n_e": n_e,
        r"\ln\Lambda": lnL,
        r"\beta": b,
    }
    return L.to_sympy(spaced(rhs(eq)), tokens)


def dml_coul():
    return L.to_sympy(
        DML_COUL,
        {"n_p": n_p, "r_e": re_, "c": c, r"\ln\Lambda": lnL, r"\beta": b},
    )


@derivation("tg.dmlcoul")
def check_dmlcoul():
    """The page's Coulomb loss is the transcription. The PDF holds the
    characters of this expression in its Sec. 3.2 on p. 15 (dml_page)."""
    return [
        in_dml(
            "the PDF's characters of the Coulomb loss in Sec. 3.2 (p. 15)",
            15,
            "3.2. Electron Acceleration and Energy Losses",
            "we use the simple expression "
            + dml_row(r"-\dot\gamma_{Coul} = " + DML_COUL)
            + " (see Gould 1972",
        ),
        exact(
            "the page's -gamma-dot_Coul = Dermer et al.'s (p. 15)",
            readme_dmlcoul() - dml_coul(),
        ),
    ]


@derivation("tg.coul")
def check_coul():
    """The loss -dE/dt = (3/2) sigma_T m_e c^3 n_e ln Lambda / beta is Dermer,
    Miller & Li's -gamma-dot m_e c^2, with 4 pi r_e^2 = (3/2) sigma_T and the
    electron density n_e of the gas for their n_p.
    Their plasma is neutral, so their n_p is also its electron density: the
    page's loss is theirs at n_e = n_p only. The page's m_e/m_p = 1/1836 has
    the code's masses."""
    source = dml_coul()
    radius = {re_: sp.sqrt(3 * sT / (8 * sp.pi))}
    four = L.inline(r"4\pi r_e^2 = (3/2)\sigma_T")
    lhs4, rhs4 = L.sides(four)
    identity = L.to_sympy(lhs4, {"r_e": re_}) - L.to_sympy(
        rhs4, {r"\sigma_T": sT}
    )
    coul = readme_coul()
    mass_ratio = re.search(
        r"smaller by about \$m_e/m_p\$ = 1/(\d+)\.",
        L.line(r"Per proton, this loss is smaller by about $m_e/m_p$ = 1/"),
    ).group(1)
    limit = re.search(
        r"This holds while \$n_e\$ is far above \$n_p/(\d+)\$\.",
        L.line(r"This holds while $n_e$ is far above "),
    ).group(1)
    return [
        exact(
            "4 pi r_e^2 = (3/2) sigma_T for sigma_T = 8 pi r_e^2 / 3",
            identity.subs(radius),
        ),
        exact(
            "-dE/dt = m_e c^2 (-gamma-dot) with n_e for Dermer et al.'s n_p "
            "(their neutral plasma)",
            coul - (me * c**2 * source).subs(radius).subs(n_p, n_e),
        ),
        Result(
            "-dE/dt is in proportion to n_e and has no n_p",
            n_p not in coul.free_symbols
            and sp.simplify(sp.diff(coul / n_e, n_e)) == 0,
            f"-dE/dt / n_e = {coul / n_e}",
        ),
        Result(
            "the page's m_e/m_p = 1/1836 and its limit n_p/1836: the code's "
            "masses",
            mass_ratio
            == limit
            == str(int(mp.nint(mpf(CONST["MASS_P"]) / mpf(CONST["MASS_E"])))),
            f"m_p/m_e = {mp.nstr(mpf(CONST['MASS_P']) / mpf(CONST['MASS_E']), 8)}",
        ),
    ]


T_COUL = {
    mp_: r"t_{Coul} = (\gamma - 1)m_pc^2/(-dE/dt)",
    me: r"t_{Coul} = (\gamma - 1)m_ec^2/(-dE/dt)",
}


def readme_lnL25():
    return L.to_sympy(L.after(r"and $\ln\Lambda = "), {r"\Lambda_{25}": L25})


def coulomb_time(mass, neutral=True):
    """With `neutral`, n_e = n_p, as in the neutral plasma of Dermer et al."""
    loss = readme_coul().subs(lnL, readme_lnL25())
    if neutral:
        loss = loss.subs(n_e, n_p)
    rate = sp.Symbol("rate")
    t = (
        L.to_sympy(
            rhs(L.inline(T_COUL[mass])),
            {"-dE/dt": rate, r"\gamma": g, "m_p": mp_, "m_e": me, "c": c},
        ).subs(rate, loss)
        / readme_t_dyn()
    )
    return t.subs(R, sp.Symbol("tau_p", positive=True) / (n_p * sT))


def readme_density_factor():
    return L.to_sympy(L.inline(r"n_p/n_e"), {"n_p": n_p, "n_e": n_e})


COLD_TOKENS = {
    "m_p": mp_,
    "m_e": me,
    r"\beta": b,
    r"\gamma": g,
    r"\tau_p": sp.Symbol("tau_p", positive=True),
    r"\Lambda_{25}": L25,
    r"\theta_{pl}": sp.Symbol("theta", positive=True),
}


def readme_dml29():
    return L.to_sympy(
        cong(L.display(r"\frac{t_{Coul}}{t_{dyn}} \cong 49")), COLD_TOKENS
    )


@derivation("tg.dml29")
def check_dml29():
    """The page's eq. 29 and its ln Lambda = 25 Lambda_25 are the
    transcriptions. The PDF holds the characters of eq. 29 and of its Coulomb
    logarithm on p. 13 (dml_page), and the source of the equation."""
    return [
        in_dml(
            "the PDF's characters of eq. 29, after Mannheim & Schlickeiser's "
            "eq. 4.22 (p. 13)",
            13,
            "we use equation (4.22) of Mannheim & Schlickeiser (1994)",
            f"through the expression t Coul t dyn = {dml_row(DML_29)} ; (29)",
        ),
        in_dml(
            "the PDF's characters of the Coulomb logarithm (p. 13)",
            13,
            dml_row(
                r"the Coulomb logarithm \Lambda is given by \Lambda = "
                + DML_LOG
            ),
        ),
        exact(
            "the page's eq. 29 = Dermer et al.'s (p. 13)",
            readme_dml29() - L.to_sympy(DML_29, COLD_TOKENS),
        ),
        exact(
            "the page's ln Lambda = Dermer et al.'s Lambda (p. 13)",
            readme_lnL25() - L.to_sympy(DML_LOG, {r"\Lambda_{25}": L25}),
        ),
    ]


@derivation("tg.cold")
def check_cold():
    """For protons, the loss at n_e = n_p gives t_Coul / t_dyn = (2 m_p /
    75 m_e) beta (gamma - 1) / (tau_p Lambda_25), which is Dermer et al.'s
    eq. 29 at theta_pl = 0 up to 49 for 48.96.
    The page's 48.96 is 2 m_p / (75 m_e) with the code's masses."""
    page = L.to_sympy(
        rhs(L.display(r"\frac{t_{Coul}}{t_{dyn}} = \frac{2m_p}{75m_e}")),
        COLD_TOKENS,
    )
    eq29 = readme_dml29()
    cold = eq29.subs(sp.Symbol("theta", positive=True), 0)
    value_text = re.search(
        r"and \$2 m_p/\(75 m_e\)\$ = ([\d.]+)\.",
        L.line(r"and $2 m_p/(75 m_e)$ = "),
    ).group(1)
    ratio = 2 * CONST["MASS_P"] / (75 * CONST["MASS_E"])
    return [
        exact(
            "t_Coul / t_dyn of a proton at n_e = n_p",
            coulomb_time(mp_) - page,
        ),
        exact(
            "at any n_e, it is n_p / n_e times that (the page)",
            coulomb_time(mp_, neutral=False) - readme_density_factor() * page,
        ),
        exact(
            "eq. 29 at theta_pl = 0 = the page's form with 49 for "
            "2 m_p / (75 m_e)",
            cold - page.subs(mp_, 49 * 75 * me / 2),
        ),
        Result(
            f"2 m_p / (75 m_e) = {value_text} (the page), 49 to 0.1 %",
            rounds_to(ratio, value_text) and abs(49 / ratio - 1) < 1e-3,
            f"{mp.nstr(mpf(ratio), 6)}",
        ),
    ]


@derivation("tg.dml32")
def check_dml32():
    """For electrons, the loss at n_e = n_p gives Dermer et al.'s eq. 32,
    t_Coul / t_dyn = 2 (p - beta) / (75 tau_p Lambda_25).
    The page's eq. 32 is the transcription. The PDF holds the characters of
    eq. 32 and of its range on p. 15 (dml_page)."""
    tau = sp.Symbol("tau_p", positive=True)
    tok = {"p": b * g, r"\beta": b, r"\tau_p": tau, r"\Lambda_{25}": L25}
    page = L.to_sympy(
        cong(L.display(r"\frac{t_{Coul}}{t_{dyn}} \cong \frac{2(p - \beta)}")),
        tok,
    )
    # The page states the range of eq. 32.
    L.inline(DML_32_RANGE)
    return [
        in_dml(
            "the PDF's characters of eq. 32 and of its range, which the "
            "page states (p. 15)",
            15,
            f"we therefore have t Coul t dyn = {dml_row(DML_32)} ; (32) "
            f"which is valid for {dml_row(DML_32_RANGE)}",
        ),
        exact(
            "the page's eq. 32 = Dermer et al.'s (p. 15)",
            page - L.to_sympy(DML_32, tok),
        ),
        exact(
            "t_Coul / t_dyn of an electron at n_e = n_p = eq. 32",
            coulomb_time(me) - page,
        ),
        exact(
            "at any n_e, it is n_p / n_e times eq. 32 (the page)",
            coulomb_time(me, neutral=False) - readme_density_factor() * page,
        ),
    ]


VP_TOKENS = {
    r"\chi(\gamma, \gamma_1)": X,
    "c": c,
    r"\sigma_T": sT,
    r"\ln\Lambda": lnL,
    r"\gamma_1": g1,
    r"\gamma": g,
    "p_1": p1,
    "p": p,
}


def readme_vp():
    eq = L.display(r"a(\gamma, \gamma_1) = \frac{3}{4}")
    a = L.to_sympy(rhs(L.part(eq, r"a(\gamma")), VP_TOKENS)
    chi = L.part(eq, r"\chi(\gamma")
    head = r"\chi(\gamma, \gamma_1) = \int_{\gamma_{rel}^-}^{\gamma_{rel}^+}"
    assert chi.startswith(head) and chi.endswith(r"\thinspace d\gamma_{rel}")
    x = sp.Symbol("x", positive=True)
    integrand = L.to_sympy(
        chi[len(head) : -len(r"\thinspace d\gamma_{rel}")],
        {r"\gamma_{rel}": x, "p_{rel}": sp.sqrt(x**2 - 1)},
    )
    limits = L.inline(r"\gamma_{rel}^\pm = \gamma\gamma_1 \pm pp_1")
    lim = [
        L.to_sympy(
            rhs(limits),
            {r"\gamma_1": g1, r"\gamma": g, "p_1": p1, "p": p},
            sign=sgn,
        )
        for sgn in (-1, 1)
    ]
    return a, sp.Lambda(x, integrand), lim


@derivation("tg.vp")
def check_vp():
    """The page's a(gamma, gamma_1), chi and limits are Vurm & Poutanen's
    eqs. F1, F3 and F5."""
    a, chi, lim = readme_vp()
    tex_a = L.to_sympy(
        rhs(VP_F1)
        .replace(r"\sigmat", r"\sigma_T")
        .replace(r"\ln{\Lambda}", r"\ln\Lambda"),
        {**VP_TOKENS, r"\chi(\gamma,\gamma_1)": X},
    )
    x = sp.Symbol("x", positive=True)
    tex_f = L.to_sympy(
        VP_F3[1]
        .split(r" \, \rmd")[0]
        .replace(r"\gammarel", r"\gamma_{rel}")
        .replace(r"\prel", r"p_{rel}"),
        {r"\gamma_{rel}": x, "p_{rel}": sp.sqrt(x**2 - 1)},
    )
    tex_lim = [
        L.to_sympy(
            rhs(VP_F5.rstrip(".")),
            {r"\gamma_1": g1, r"\gamma": g, "p_1": p1, "p": p},
            sign=sgn,
        )
        for sgn in (-1, 1)
    ]
    return [
        in_source("eq. F1", VURM, VP_F1),
        in_source("eq. F3", VURM, *VP_F3),
        in_source("eq. F5", VURM, VP_F5),
        in_source("ln Lambda ~ 20", VURM, VP_LOG),
        exact("the page's a = eq. F1", a - tex_a),
        exact("the page's chi integrand = eq. F3's", chi(x) - tex_f),
        exact(
            "the page's limits = eq. F5",
            (lim[0] - tex_lim[0]) ** 2 + (lim[1] - tex_lim[1]) ** 2,
        ),
    ]


@derivation("tg.vplim")
def check_vplim():
    """For background electrons at rest (gamma_1 -> 1), a(gamma, gamma_1) is
    -(3/2) c sigma_T ln Lambda / beta, the loss of tg.coul."""
    a, chi, lim = readme_vp()
    eq = L.display(r"\lim_{\gamma_1 \to 1}a(\gamma, \gamma_1) =")
    tok = {"c": c, r"\sigma_T": sT, r"\ln\Lambda": lnL, r"\beta": b}
    limit = L.to_sympy(rhs(eq), tok)
    x = sp.Symbol("x", positive=True)
    f = sp.lambdify(x, chi(x), "mpmath")
    a_f = sp.lambdify((g, g1, p, p1, X, c, sT, lnL), a, "mpmath")
    lo_f = sp.lambdify((g, g1, p, p1), lim[0], "mpmath")
    hi_f = sp.lambdify((g, g1, p, p1), lim[1], "mpmath")

    def rate(G):
        G1 = 1 + mp.mpf(10) ** -30
        P, P1 = mp.sqrt(G**2 - 1), mp.sqrt(G1**2 - 1)
        chi_v = mp.quad(f, [lo_f(G, G1, P, P1), hi_f(G, G1, P, P1)])
        return a_f(G, G1, P, P1, chi_v, 1, 1, 1)

    def at_rest(expr):
        h = sp.lambdify((b, c, sT, lnL), expr, "mpmath")
        return lambda G: h(mp.sqrt(1 - 1 / G**2), 1, 1, 1)

    r = rng(31)
    points = [(log_uniform(r, 1.001, 1e4),) for _ in range(8)]
    prel = sp.sqrt(x**2 - 1)
    primitive = prel - (x + 1) / prel + sp.log(x + prel)
    xv = (v**2 + v**-2) / 2
    derivative = (sp.diff(primitive, x) - chi(x)).subs(x, xv).subs(v, 1 + w)
    return [
        exact("eq. F3's primitive has the page's integrand", derivative),
        numeric(
            "a(gamma, 1 + 1e-30) = the limit, 8 points in [1.001, 1e4]",
            rate,
            at_rest(limit),
            points,
            dps=60,
            tol=mp.mpf(10) ** -20,
        ),
        exact(
            "the limit = tg.coul's -dE/dt / (m_e c^2 n_e)",
            limit - (-readme_coul() / (me * c**2 * n_e)),
        ),
    ]


PS, WP = sp.symbols("pstar omega_p", positive=True)


def readme_lnL():
    eq = L.display(r"\ln\Lambda = \ln\frac{\beta p^\ast}{\hbar\omega_p}")
    s_val = L.to_sympy(rhs(L.part(eq, "s =")), {"m_e": me, "m": m, "E": E})
    pstar = L.to_sympy(
        rhs(L.part(eq, r"p^\ast =")), {"m_e": me, "p": p, "s": s_val}
    )
    wp = L.to_sympy(
        rhs(L.part(eq, r"\hbar\omega_p =")),
        {r"\hbar": hbar, "n_e": n_e, "m_e": me, "e": e_ch},
    )
    log = L.to_sympy(
        rhs(L.part(eq, r"\ln\Lambda =")),
        {r"\beta": b, r"p^\ast": PS, r"\hbar\omega_p": WP},
    )
    return log, pstar, s_val, wp


@derivation("tg.lnL")
def check_lnL():
    """The page's p* is the momentum in the center-of-momentum frame."""
    log, pstar, s_val, wp = readme_lnL()
    kin = (s_val - (m + me) ** 2) * (s_val - (m - me) ** 2) / (4 * s_val)
    return [
        exact(
            "p*^2 = two-body momentum^2 at p^2 = E^2 - m^2",
            (pstar**2 - kin).subs(p, sp.sqrt(E**2 - m**2)),
        ),
    ]


def readme_pstar():
    eq = L.display(r"p^\ast = m_e\left(\frac{\gamma - 1}{2}\right)^{1/2}")
    return L.to_sympy(rhs(eq), {"m_e": me, r"\gamma": g})


@derivation("tg.pstar")
def check_pstar():
    """For an electron, p* = m_e ((gamma - 1)/2)^(1/2).
    The check compares the squares, because both sides are positive."""
    log, pstar, s_val, wp = readme_lnL()
    electron = {m: me, E: g * me, p: me * sp.sqrt(g**2 - 1)}
    page = readme_pstar()
    return [
        exact("p*^2 of an electron", (pstar.subs(electron)) ** 2 - page**2),
    ]


def readme_asym():
    eq = L.display(r"\frac{3}{2}\sigma_Tc\thinspace n_e\left(\ln")
    tokens = {
        r"\sigma_T": sT,
        "c": c,
        "n_e": n_e,
        "m_e": me,
        r"\hbar\omega_1": hw1,
        r"\gamma": g,
    }
    return L.to_sympy(spaced(rhs(eq)), tokens)


@functools.cache
def _coulomb_functions():
    log, pstar, s_val, wp = readme_lnL()
    me_g = CONST["MEC2_ERG"] / CONST["C_LIGHT"] ** 2
    units = {
        hbar: CONST["H_PLANCK"] / (2 * CONST["PI"]),
        e_ch: CONST["E_CHARGE"],
    }
    rate = (
        (readme_coul() / E)
        .subs(me, CONST["MASS_E"] / c**2)
        .subs({sT: CONST["SIGMA_T"], c: CONST["C_LIGHT"]})
    )
    return (
        sp.lambdify((b, PS, WP), log, "mpmath"),
        sp.lambdify((m, E, p), pstar.subs(me, CONST["MASS_E"]), "mpmath"),
        sp.lambdify(n_e, wp.subs(units).subs(me, me_g), "mpmath"),
        sp.lambdify((lnL, b, E, n_e), rate, "mpmath"),
    )


def coulomb_rate(mass, energy, dens):
    """The unit tests (tests/unit/test_added_processes.py) use this rate. It
    is the page's Coulomb loss (tg.coul) with the page's ln Lambda (tg.lnL). A
    negative ln Lambda counts as 0, as in the code. The constants are the
    code's."""
    log, pstar, wp, rate = _coulomb_functions()
    with mp.workdps(30):
        M, En = mp.mpf(mass), mp.mpf(energy)
        if En <= M or dens <= 0:
            return 0.0
        P = mp.sqrt((En - M) * (En + M))
        lam = max(log(P / En, pstar(M, En, P), wp(mp.mpf(dens))), 0)
        return float(rate(lam, P / En, En, mp.mpf(dens)))


def hbar_omega_1():
    wp = readme_lnL()[3]
    return mpf(
        wp.subs(
            {
                hbar: CONST["H_PLANCK"] / (2 * CONST["PI"]),
                e_ch: CONST["E_CHARGE"],
                me: CONST["MEC2_ERG"] / CONST["C_LIGHT"] ** 2,
                n_e: 1,
            }
        )
    )


def electron_lnL(gam, dens):
    log = readme_lnL()[0]
    G = mp.mpf(gam)
    ps = mpf(readme_pstar().subs({me: CONST["MASS_E"], g: sp.Integer(gam)}))
    f = sp.lambdify((b, PS, WP), log, "mpmath")
    return f(mp.sqrt(1 - 1 / G**2), ps, hbar_omega_1() * mp.sqrt(dens))


def readme_sarazin9():
    eq9 = L.display(r"b_\mathrm{Coul}(\gamma) \approx")
    return re.search(
        r"\\approx ([\d.]+) \\times 10\^\{(-\d+)\}n_e\\left\[1\.0 \+ "
        r"\\frac\{\\ln\(\\gamma/n_e\)\}\{(\d+)\}\\right\]",
        eq9,
    ).groups()


@derivation("tg.sarazin9")
def check_sarazin9():
    """The page's eq. 9 is the transcription. The PDF holds eq. 9 with this
    module's numbers on p. 3, after its source."""
    k9, p9, div9 = readme_sarazin9()
    return [
        on_page(
            "the PDF prints eq. 9 with these numbers, after Rephaeli 1979 "
            "(p. 3)",
            SARAZIN_FILE,
            3,
            "(e.g., Rephaeli 1979) " + sarazin_rows()[0],
        ),
        Result(
            "the page's eq. 9 is Sarazin's (p. 3)",
            (k9, int(p9), div9) == SARAZIN_9,
            f"{k9}e{p9}, 1/{div9}",
        ),
    ]


@derivation("tg.asym")
def check_asym():
    """For gamma >> 1 (beta -> 1, gamma - 1 -> gamma), the model's electron
    loss takes Sarazin's form, with the factor 1.10e-12 s^-1 and the divisor
    73.6.
    The page's numbers (the factor, the divisor, 8 % below eq. 9 and
    ln Lambda at the two ends) use the code's constants (mpmath)."""
    log, pstar, s_val, wp = readme_lnL()
    page = readme_asym()
    wp1 = wp.subs(n_e, 1)
    # The substitution of g + 1 for g puts gamma for the gamma - 1 of tg.pstar.
    asym_log = log.subs(
        {b: 1, PS: readme_pstar().subs(g, g + 1), WP: hw1 * sp.sqrt(n_e)}
    )
    full = readme_coul().subs({b: 1, lnL: asym_log}) / (me * c**2)
    hw1_v = hbar_omega_1()
    L0 = mp.log(mpf(CONST["MASS_E"]) / (mp.sqrt(2) * hw1_v))
    factor = mpf(sp.Rational(3, 2) * CONST["SIGMA_T"] * CONST["C_LIGHT"]) * L0
    divisor = 2 * L0
    line = L.line("The model's factor of $n_e$ is ")
    f_text, d_text, pct, g9, n9 = re.search(
        r"is \$([^$]+)\$ s⁻¹, and its logarithm has the divisor ([\d.]+)\. "
        r"So the model's loss is (\d+)% below eq\. 9 at \$\\gamma = "
        r"10\^(\d+)\$ and \$n_e = 10\^\{(-?\d+)\}\$",
        line,
    ).groups()
    ends = re.findall(
        r"\$\\ln\\Lambda\$ = ([\d.]+) at \$\\gamma = (10\^\d+|\d+)\$ and "
        r"\$n_e = 10\^\{?(-?\d+)\}?\$",
        line,
    )
    k9, p9, div9 = readme_sarazin9()
    G9, N9 = mp.mpf(10) ** int(g9), mp.mpf(10) ** int(n9)
    sar = mp.mpf(k9) * mp.mpf(10) ** int(p9) * (1 + mp.log(G9 / N9) / int(div9))
    model = factor * (1 + mp.log(G9 / N9) / divisor)
    lnL_ends = []
    for value, gam, dens in ends:
        G = 10 ** int(gam[3:]) if gam.startswith("10^") else int(gam)
        lnL_ends.append(
            (value, G, dens, electron_lnL(G, mp.mpf(10) ** int(dens)))
        )
    return [
        exact(
            "ln Lambda at beta = 1, gamma - 1 -> gamma: the page's bracket",
            full - page,
        ),
        exact(
            "hbar omega_p = hbar omega_1 n_e^(1/2)",
            wp - wp1 * sp.sqrt(n_e),
        ),
        Result(
            f"the factor (3/2) sigma_T c ln(m_e / sqrt(2) hbar omega_1) = "
            f"{f_text} s^-1",
            rounds_to(factor, f_text),
            f"{mp.nstr(factor, 6)} (hbar omega_1 = "
            f"{mp.nstr(hw1_v * 1e9, 6)} eV)",
        ),
        Result(
            f"the divisor 2 ln(m_e / sqrt(2) hbar omega_1) = {d_text}",
            rounds_to(divisor, d_text),
            f"{mp.nstr(divisor, 6)}",
        ),
        Result(
            f"{pct} % below eq. 9 at gamma = 1e{g9}, n_e = 1e{n9}",
            rounds_to(100 * (1 - model / sar), pct),
            f"model / eq. 9 = {mp.nstr(model / sar, 6)}",
        ),
        Result(
            "ln Lambda of an electron at the page's two ends",
            len(lnL_ends) == 2
            and all(rounds_to(x, val) for val, _, _, x in lnL_ends),
            ", ".join(
                f"{mp.nstr(x, 5)} at gamma = {G}, n_e = 1e{d}"
                for _, G, d, x in lnL_ends
            ),
        ),
    ]


# --------------------------------------------------------- on the grid
def readme_cut():
    eq = L.display(r"\lim_{\gamma \to \infty}\gamma\left[\int_0^{1 - 1/\gamma}")
    left, right = L.sides(eq)
    head = r"\lim_{\gamma \to \infty}\gamma\left[\int_0^{1 - 1/\gamma}"
    assert left.startswith(head) and left.endswith(r"\right]"), left
    inner = left[len(head) : -len(r"\right]")]
    integrand, rest = inner.rsplit("du", 1)
    tokens = {"P(u)": readme_P(), r"\gamma": g, "u": u}
    return (
        L.to_sympy(integrand, tokens),
        L.to_sympy(rest, {r"\gamma": g}),
        L.to_sympy(right, {}),
    )


def cut_integral(f):
    f = sp.expand(sp.expand_log(f, force=True))
    return sp.integrate(f, (u, 0, 1 - 1 / g))


@derivation("tg.cut")
def check_cut():
    """The loss up to the cut gamma_f = 1 exceeds the loss to u = 1 by
    (3/2 - ln 2)/gamma at large gamma."""
    integrand, rest, limit = readme_cut()
    lim = sp.limit(g * (cut_integral(integrand) + rest), g, sp.oo)
    line = L.line("The integral exceeds eq. 3.53 by ")
    pairs = re.findall(r"([\d.]+)% at \$\\gamma\$ = (\d+)", line)
    excess = []
    with mp.workdps(30):
        f = sp.lambdify((u, g), integrand, "mpmath")
        for pct, gam in pairs:
            G = mp.mpf(gam)
            val = mp.quad(lambda x: f(x, G), [0, 1 / G, 0.5, 1 - 1 / G])
            excess.append(
                (pct, gam, 100 * (val / (mp.log(2 * G) - mp.mpf(1) / 3) - 1))
            )
    return [
        exact(
            "the integrand = the loss integrand over 4 alpha r_0^2",
            integrand - readme_lossint()[1] / (4 * al * r0**2),
        ),
        exact("the limit = 3/2 - ln 2", lim - limit),
        Result(
            "the page's excess over eq. 3.53 at gamma = 10 and 100",
            len(excess) == 2
            and all(rounds_to(mpf(x), pct) for pct, _, x in excess),
            ", ".join(f"{mp.nstr(x, 4)} % at {gam}" for _, gam, x in excess),
        ),
    ]


ARRAYS = "model/arrays.mojo"


def grid_step():
    page = re.search(
        r"have the same step \$\\Delta\$ = ([\d.]+) in",
        L.line(r"have the same step $\Delta$ = "),
    ).group(1)
    code = re.search(
        r"self\.dlnE = ([^\s#]+)", mojo_constants.source(ARRAYS)
    ).group(1)
    return sp.Rational(page), sp.Rational(code)


def first_photon_bin():
    """The first photon bin of the code is at e^(-n Delta), with the
    constant n of the code (model/arrays.mojo)."""
    src = mojo_constants.source(ARRAYS)
    return -int(re.search(r"self\.ind_min_energy_pho = (\d+)", src).group(1))


@derivation("tg.cutbin")
def check_cutbin():
    """Without the bin of the cut, the grid loss is too small. Take the
    page's cross section at the bin energy for every photon bin whose energy
    is below the cut. For the lepton bins from gamma = 1e3 to 1e8, the loss
    is then 2 % to 4 % below the page's closed form (tg.loss), as the page
    says. The grids are the page's, gamma_i = e^(i Delta) and photon bins at
    whole powers of e^Delta, with the code's step and first photon bin."""
    step, code_step = grid_step()
    i_sym = sp.Symbol("i", positive=True)
    gamma_i = L.to_sympy(
        rhs(L.inline(r"\gamma_i = e^{i\Delta}")), {"i": i_sym, r"\Delta": step}
    )
    L.line(r"and the photon bins are at whole powers of $e^{\Delta}$ too.")
    lo_pct, hi_pct, g_lo, g_hi = re.search(
        r"For \$\\gamma\$ from \$10\^(\d+)\$ to \$10\^(\d+)\$, the loss is then "
        r"(\d+)% to (\d+)% below the closed form",
        L.line("the loss is then "),
    ).group(3, 4, 1, 2)
    xsec = sp.lambdify((g, eps), readme_xsec().subs({al: 1, r0: 1}), "mpmath")
    closed = sp.lambdify(
        g,
        (readme_loss() / (c * (n_p + n_e))).subs({al: 1, r0: 1}),
        "mpmath",
    )
    k0 = first_photon_bin()
    deficits = []
    with mp.workdps(20):
        d = mpf(step)
        first = int(mp.ceil(int(g_lo) * mp.log(10) / d))
        last = int(mp.floor(int(g_hi) * mp.log(10) / d))
        for i in range(first, last + 1):
            G = mpf(gamma_i.subs(i_sym, i))
            total = mp.mpf(0)
            for kk in range(k0, i + 1):
                e = mp.e ** (kk * d)
                if e < G - 1:
                    total += e * xsec(G, e)
            deficits.append(100 * (1 - total * d / G / closed(G)))
    return [
        Result(
            "the page's grid step is the code's (model/arrays.mojo)",
            step == code_step,
            f"{step} and {code_step}",
        ),
        Result(
            f"with the cross section at the bin energy alone, the loss is "
            f"{lo_pct} % to {hi_pct} % below the closed form for gamma from "
            f"1e{g_lo} to 1e{g_hi} (the page)",
            rounds_to(mpf_of(min(deficits)), lo_pct)
            and rounds_to(mpf_of(max(deficits)), hi_pct),
            f"{mp.nstr(min(deficits), 4)} % to {mp.nstr(max(deficits), 4)} % "
            f"at {len(deficits)} lepton bins",
        ),
    ]


# ------------------------------------------------------------ the photons
# Berestetskii, Lifshitz & Pitaevskii 1982 (a book), p. 357, eq. 86.10: the
# Klein-Nishina cross section for a photon of energy omega on an electron at
# rest, in the energy omega' of the scattered photon (hbar = c = 1, r_e =
# e^2/m). omega' runs from omega/(1 + 2 omega/m) to omega (eq. 86.11). P. 356,
# eq. 86.8: 1/omega' - 1/omega = (1 - cos theta)/m, with theta the angle of
# scattering.
# The text of the PDF does not hold the forms of the equations of the book.
# It holds the numbers (86.10) and (86.11) at their equations. It does not
# hold the number (86.8) at its equation, so tg.kn reads the sentence before
# the equation and the next sentence, which cites the number.
LL_8610 = (
    r"\pi r_e^2\frac{m}{\omega^2}(\frac{\omega}{\omega'} + "
    r"\frac{\omega'}{\omega} + (\frac{m}{\omega'} - \frac{m}{\omega})^2 - "
    r"2m(\frac{1}{\omega'} - \frac{1}{\omega}))"
)
LL_868 = (
    r"\frac{1}{\omega'} - \frac{1}{\omega} = \frac{1}{m}(1 - \cos\vartheta)"
)
# p. 358, eq. 86.16: the total cross section in the x = (s - m^2)/m^2 of
# eq. 86.15 (p. 357), which is 2 omega/m in the laboratory system (eq. 86.19).
# Eqs. 86.17 and 86.18 are its leading terms: (8 pi/3) r_e^2 (1 - x) for
# x << 1 and 2 pi r_e^2 (1/x)(log x + 1/2) for x >> 1.
# The text holds the numbers (86.15) and (86.17) to (86.19) at their
# equations. It does not hold the number (86.16) at its equation, so
# tg.kntot reads the words before the equation and a sentence that cites it.
LL_8616 = (
    r"2\pi r_e^2\frac{1}{X}((1 - \frac{4}{X} - \frac{8}{X^2})\ln(1 + X) + "
    r"\frac{1}{2} + \frac{8}{X} - \frac{1}{2(1 + X)^2})"
)
# p. 410, eq. 94.1: the cross section of the same process in the energy of the
# positron and in the directions of the pair, per d epsilon_+, sin theta_+-
# d theta_+- and d phi. theta_+- are the angles to the photon, and phi is the
# angle between the planes of the two. Here c_+- is cos theta_+-, s_+- is sin
# theta_+- and f is cos phi. kappa_+- = epsilon_+- - p_+- cos theta_+-, and q
# = p_+ + p_- - k is the momentum of the nucleus. The text holds the number at
# the equation, and not its form.
LL_941 = (
    r"-\frac{Z^2\alpha r_e^2}{2\pi}\frac{m^2p_+p_-}{\omega^3Q^2}("
    r"\frac{p_+^2}{\kappa_+^2}(4\epsilon_-^2 - Q)s_+^2 + "
    r"\frac{p_-^2}{\kappa_-^2}(4\epsilon_+^2 - Q)s_-^2 - "
    r"\frac{2\omega^2}{\kappa_+\kappa_-}(p_+^2s_+^2 + p_-^2s_-^2) - "
    r"\frac{2p_+p_-}{\kappa_+\kappa_-}(2\epsilon_+^2 + 2\epsilon_-^2 - Q)"
    r"s_+s_-f)"
)  # Q is q^2
# p. 410, eq. 94.2: the energy distribution of the components of the pair
# that a photon of energy omega makes in the field of a nucleus of charge Z
# (Bethe & Heitler 1934). It is per unit energy of the positron. epsilon_+-
# and p_+- are the energies and momenta of the positron and the electron,
# epsilon_+ + epsilon_- = omega. The logarithms are
# l_+- = log[(epsilon_+- + p_+-)/(epsilon_+- - p_+-)] and
# L = log[(epsilon_+ epsilon_- + p_+ p_- + m^2)/(epsilon_+ epsilon_- -
# p_+ p_- + m^2)].
# The text does not hold the number (94.2) at its equation, so tg.bh reads
# the sentence before the equation and a sentence that cites the number. It
# holds the number (94.6) at its equation.
LL_942 = (
    r"Z^2\alpha r_e^2\frac{p_+p_-}{\omega^3}(-\frac{4}{3} - "
    r"2\epsilon_+\epsilon_-\frac{p_+^2 + p_-^2}{p_+^2p_-^2} + "
    r"m^2(l_-\frac{\epsilon_+}{p_-^3} + l_+\frac{\epsilon_-}{p_+^3} - "
    r"\frac{l_+l_-}{p_+p_-}) + L(-\frac{8}{3}\frac{\epsilon_+\epsilon_-}"
    r"{p_+p_-} + \frac{\omega^2}{p_+^3p_-^3}(\epsilon_+^2\epsilon_-^2 + "
    r"p_+^2p_-^2 - m^2\epsilon_+\epsilon_-) - \frac{m^2\omega}{2p_+p_-}"
    r"(l_+\frac{\epsilon_+\epsilon_- - p_+^2}{p_+^3} + "
    r"l_-\frac{\epsilon_+\epsilon_- - p_-^2}{p_-^3})))"
)
# P. 410, after eq. 94.2: the formulae "are valid under the conditions
# Z e^2/v_+- << 1" (the Born approximation), and p. 411: "Near the reaction
# threshold (omega -> 2m), the Born approximation is invalid."
# p. 411, eq. 94.6: the total cross section for omega >> m
LL_946 = r"\frac{28}{9}Z^2\alpha r_e^2(\ln\frac{2\omega}{m} - \frac{109}{42})"
# Maximon 1968 (a scan), p. 79, eq. 2: the unit of his cross sections,
# phi-bar = (e^2/hbar c)(Z e^2/mc^2)^2 = Z^2 alpha r_e^2 =
# Z^2 5.7938 x 10^-28 cm^2. The photon energy k is in units of mc^2.
MAXIMON_UNIT = r"5.7938 \times 10^{-28}"  # cm^2
# P. 80, eqs. 7 and 8: the expansion parameters eta and rho of the two series
# near the threshold.
# The text of the PDF does not hold the forms of the equations of this
# source. It holds the numbers (7), (8), (10) and (12) and the words before
# the equations. Of eq. 12, it also holds the numerators 28 and 218 and the
# denominators 9 and 27 of the two leading terms, the piece
# ln^3 2k - ln^2 2k, and the value of zeta(3). Of eq. 10, it holds no
# coefficient.
MAXIMON_7 = r"\frac{k - 2}{k + 2}"
MAXIMON_8 = r"\frac{2\eta}{1 + \sqrt{1 - \eta^2}}"
# p. 81, eq. 10: the series in rho, in units of phi-bar
MAXIMON_10 = (
    r"\frac{2\pi}{3}(\frac{k - 2}{k})^3(1 + \frac{1}{2}\rho + "
    r"\frac{23}{40}\rho^2 + \frac{11}{60}\rho^3 + \frac{29}{960}\rho^4)"
)
# p. 81, eq. 12: the series for large k, in units of phi-bar, with
# zeta(3) = sum 1/n^3 = 1.2020569... (the scan prints these digits and three
# dots)
MAXIMON_ZETA3 = "1.2020569"
MAXIMON_12_PIECE = r"\ln^3 2k - \ln^2 2k"
MAXIMON_12 = (
    r"\frac{28}{9}\ln 2k - \frac{218}{27} + (\frac{2}{k})^2(6\ln 2k - "
    r"\frac{7}{2} + \frac{2}{3}\ln^3 2k - \ln^2 2k - \frac{1}{3}\pi^2\ln 2k + "
    r"2\zeta(3) + \frac{\pi^2}{6}) - (\frac{2}{k})^4(\frac{3}{16}\ln 2k + "
    r"\frac{1}{8}) - (\frac{2}{k})^6(\frac{29}{9 \cdot 256}\ln 2k - "
    r"\frac{77}{27 \cdot 512})"
)
# p. 81: "for k = 4, the fractional error, delta, (sigma_approx =
# sigma_exact (1 + delta)) involved in using the terms shown explicitly in (12)
# is only +4.4 x 10^-5", and that of eq. 10 is -1.1 x 10^-4. "For k > 4, the
# errors in (12) become smaller and for k < 4 the errors in (9) and (10)
# become smaller." The abstract (p. 79) gives the same two errors as limits,
# without their signs.
MAXIMON_ERRORS = (r"-1.1 \times 10^{-4}", r"+4.4 \times 10^{-5}")


def scan_number(tex):
    """The text of Maximon's scan holds X for the multiplication sign, and
    the exponent on the line."""
    return re.sub(r"\\times 10\^\{(-?\d+)\}", r"X 10\1", tex)


def maximon_12_lead():
    n1, d1, n2, d2 = re.match(
        r"\\frac\{(\d+)\}\{(\d+)\}\\ln 2k - \\frac\{(\d+)\}\{(\d+)\}",
        MAXIMON_12,
    ).groups()
    return (n1, n2), (d1, d2)


om, om1, x, mu = sp.symbols("omega omega_prime x mu", positive=True)
Ep, Em, pp_, pm_, k = sp.symbols("E_+ E_- p_+ p_- k", positive=True)
lp, lm, LL = sp.symbols("l_+ l_- L", real=True)
m_int, D = sp.symbols("m_int Delta", positive=True)
s_share = sp.Symbol("s", positive=True)
PAIR_TOKENS = {
    r"\alpha": al,
    "r_e": re_,
    "p_+": pp_,
    "p_-": pm_,
    "E_+": Ep,
    "E_-": Em,
    "l_+": lp,
    "l_-": lm,
    "L": LL,
    "k": k,
}
# The series of Maximon and the integral of the page's spectrum agree to this
# (at k = 4, where the page cuts the first series off).
MAXIMON_TOL = mp.mpf("1.1e-4")
MAXIMON_K = (
    "2.01",
    "2.1",
    "2.5",
    "3",
    "4",
    "5",
    "6",
    "10",
    "30",
    "100",
    "1e3",
    "1e5",
)


def readme_kn10():
    eq = L.display(r"d\sigma = \pi r_e^2\thinspace\frac{m\thinspace d\omega'}")
    tex = rhs(eq)
    piece = r"\thinspace d\omega'"
    if tex.count(piece) != 1:
        raise LookupError(f"no single {piece} in {tex}")
    return L.to_sympy(
        tex.replace(piece, ""),
        {r"\pi": sp.pi, "r_e": re_, "m": m, r"\omega'": om1, r"\omega": om},
    )


def readme_kn():
    eq = L.display(r"\frac{d\sigma}{dx} = \frac{3\sigma_T}{8\epsilon}")
    mu_x = L.to_sympy(rhs(L.part(eq, r"\mu =")), {r"\epsilon": eps, "x": x})
    tokens = {r"\sigma_T": sT, r"\epsilon": eps, "x": x, r"\mu": mu_x}
    return L.to_sympy(spaced(rhs(L.part(eq, r"\frac{d\sigma}"))), tokens), mu_x


def readme_kntot():
    eq = L.display(r"\sigma_\mathrm{KN} = \frac{3\sigma_T}{4}")
    return L.to_sympy(spaced(rhs(eq)), {r"\sigma_T": sT, r"\epsilon": eps})


def ll_8610():
    return L.to_sympy(
        LL_8610,
        {r"\pi": sp.pi, "r_e": re_, "m": m, r"\omega'": om1, r"\omega": om},
    )


@derivation("tg.kn10")
def check_kn10():
    """The page's eq. 86.10 is the transcription. The scan of the book holds
    the numbers (86.10) and (86.11) and the words before these equations on
    p. 357. Nothing compares the form of the equation with the scan."""
    return [
        on_page(
            "the book's numbers (86.10) and (86.11) and the words before "
            "these equations (p. 357)",
            LL_FILE,
            357,
            "of the scattered photon:",
            "(86.10) with",
            "varying in the range",
            "(86.11)",
        ),
        exact(
            "the page's eq. 86.10 = the transcription",
            readme_kn10() - ll_8610(),
        ),
    ]


@derivation("tg.kn")
def check_kn():
    """The page's d sigma/dx is eq. 86.10 with omega = epsilon m and
    omega' = x omega, times d omega'/dx = omega, with pi r_e^2 = (3/8)
    sigma_T. Its mu is the cosine of the scattering angle of eq. 86.8. The
    page states the range of x, eq. 86.11 in x. The scan of the book holds
    the sentence before eq. 86.8 and the next sentence, which cites the
    number, on p. 356."""
    dsdx, mu_x = readme_kn()
    book = ll_8610()
    scaled = {om1: x * eps * m, om: eps * m, re_: sp.sqrt(3 * sT / (8 * sp.pi))}
    left, right = LL_868.split("=")
    tok = {"m": m, r"\omega'": om1, r"\omega": om, r"\cos\vartheta": mu}
    angle = sp.solve(
        (L.to_sympy(left, tok) - L.to_sympy(right, tok)).subs(scaled), mu
    )
    page_868 = L.inline(r"1/\omega' - 1/\omega = (1 - \cos\vartheta)/m")
    pl, pr = page_868.split("=")
    L.line(r"from $\omega/(1 + 2\omega/m)$ to $\omega$ (their eq. 86.11)")
    L.line(r"The share $x$ runs from $1/(1 + 2\epsilon)$ to 1.")
    return [
        exact(
            "the page's eq. 86.8 = the transcription",
            L.to_sympy(pl, tok)
            - L.to_sympy(pr, tok)
            - L.to_sympy(left, tok)
            + L.to_sympy(right, tok),
        ),
        Result(
            "eq. 86.8 gives the page's mu",
            len(angle) == 1 and sp.simplify(angle[0] - mu_x) == 0,
            f"mu = {angle[0] if angle else None}",
        ),
        exact(
            "d sigma/dx = eq. 86.10 times d omega'/dx",
            dsdx - (book * eps * m).subs(scaled),
        ),
        on_page(
            "the book's sentences before and after eq. 86.8 (p. 356)",
            LL_FILE,
            356,
            "is the angle of scattering of the photon. This equation gives "
            "the relation between the photon energy change and the "
            "scattering angle:",
            "we find, using (86.8),",
        ),
    ]


def kn_integral(weight):
    dsdx, _ = readme_kn()
    return sp.integrate(sp.expand(weight * dsdx), (x, 1 / (1 + 2 * eps), 1))


def kn_numeric(expr):
    f = sp.lambdify(eps, expr.subs(sT, 1), "mpmath")
    return lambda e: f(e)


@derivation("tg.kntot")
def check_kntot():
    """The integral of the page's d sigma/dx over x is the page's total cross
    section, which is eq. 86.16 with x = 2 omega/m = 2 epsilon (eq. 86.19).
    Its leading terms are sigma_T (1 - 2 epsilon) for small epsilon
    (eq. 86.17) and (3 sigma_T/(8 epsilon))(ln 2 epsilon + 1/2) for large
    epsilon (eq. 86.18), as the page says. The scan of the book holds the
    numbers of these equations and the words around them on pp. 357 and
    358."""
    total = readme_kntot()
    X = sp.Symbol("X", positive=True)
    book = L.to_sympy(LL_8616, {r"\pi": sp.pi, "r_e": re_, "X": X}).subs(
        {X: 2 * eps, re_: sp.sqrt(3 * sT / (8 * sp.pi))}
    )
    integral = kn_integral(1)
    r = rng(11)
    points = [
        (log_uniform(r, mp.mpf("1e-3"), mp.mpf("1e6")),) for _ in range(40)
    ]
    low = sp.series(total / sT, eps, 0, 2).removeO()
    high = sp.limit(total / (3 * sT / (8 * eps)) - sp.log(2 * eps), eps, sp.oo)
    L.line(r"it falls as $(3\sigma_T/8\epsilon)(\ln 2\epsilon + 1/2)$")
    L.line(r"whose variable is $2\epsilon$ in this frame (their eq. 86.19)")
    return [
        numeric(
            "the integral of d sigma/dx = the page's total",
            kn_numeric(integral),
            kn_numeric(total),
            points,
        ),
        numeric(
            "the page's total = eq. 86.16 at x = 2 epsilon",
            kn_numeric(book),
            kn_numeric(total),
            points,
        ),
        exact("small epsilon: sigma_T (1 - 2 epsilon)", low - (1 - 2 * eps)),
        exact(
            "large epsilon: (3 sigma_T/(8 epsilon))(ln 2 epsilon + 1/2)",
            high - sp.Rational(1, 2),
        ),
        on_page(
            "the book's variable x of eq. 86.15 (p. 357)",
            LL_FILE,
            357,
            "x=(s-m2)/m",
            "(86.15) we obtain",
        ),
        on_page(
            "the book's numbers (86.17) to (86.19), the words before "
            "eq. 86.16 and a sentence that cites it (p. 358)",
            LL_FILE,
            358,
            "and after the elementary integration",
            "(the non-relativistic case) are",
            "(86.17) The first term is the classical Thomson cross-section",
            "the expansion of (86.16) gives",
            "(86.18) In the laboratory system,",
            "/m, (86.19)",
        ),
    ]


@derivation("tg.knloss")
def check_knloss():
    """The integral of (1 - x) d sigma/dx over epsilon sigma_T goes to 1 as
    epsilon goes to 0: 1 - (21/5) epsilon in the first order."""
    eq = L.display(r"\lim_{\epsilon \to 0}\frac{1}{\epsilon\thinspace\sigma_T}")
    verbatim = (
        r"\lim_{\epsilon \to 0}\frac{1}{\epsilon\thinspace\sigma_T}"
        r"\int_{1/(1 + 2\epsilon)}^{1}(1 - x)\thinspace\frac{d\sigma}{dx}"
        r"\thinspace dx = 1."
    )
    mean = kn_integral(1 - x) / (eps * sT)
    lead = sp.series(mean, eps, 0, 2).removeO()
    return [
        Result("the page's limit, verbatim", eq == verbatim, eq[:60]),
        exact(
            "the mean loss over epsilon is 1 - (21/5) epsilon",
            lead - (1 - sp.Rational(21, 5) * eps),
        ),
    ]


def readme_bh():
    eq = L.display(
        r"\frac{d\sigma}{dE_+} = \alpha r_e^2\thinspace\frac{p_+p_-}"
    )
    return L.to_sympy(rhs(eq), PAIR_TOKENS)


def readme_bhlogs():
    eq = L.display(r"l_\pm = 2\ln(E_\pm + p_\pm)")
    lpm = rhs(L.part(eq, r"l_\pm ="))
    big = L.to_sympy(rhs(L.part(eq, "L =")), PAIR_TOKENS)
    return (
        L.to_sympy(lpm, PAIR_TOKENS, sign=1),
        L.to_sympy(lpm, PAIR_TOKENS, sign=-1),
        big,
    )


@derivation("tg.bh")
def check_bh():
    """The page's d sigma/dE_+ is eq. 94.2 at Z = 1 and m = 1, with the
    energies E_+- for epsilon_+- and k for omega. The page collects the
    terms of L in another order. The scan of the book holds the sentence
    before eq. 94.2 and the sentences on the Born approximation on pp. 410
    and 411."""
    book = L.to_sympy(
        LL_942,
        {
            **PAIR_TOKENS,
            "Z": 1,
            "m": 1,
            r"\omega": k,
            r"\epsilon_+": Ep,
            r"\epsilon_-": Em,
        },
    )
    L.line(r"The Born approximation needs $Z\alpha/v_\pm \ll 1$")
    pct = re.search(
        r"of order \$\(\\alpha Z\)\^2\$: below ([\d.]+)% for hydrogen",
        L.line(r"the Coulomb corrections are of order $(\alpha Z)^2$"),
    ).group(1)
    alpha2 = CONST["ALPHA"] ** 2
    return [
        exact("d sigma/dE_+ = eq. 94.2 at Z = 1, m = 1", readme_bh() - book),
        Result(
            f"(alpha Z)^2 at Z = 1 is below {pct} % (the page)",
            bool(100 * alpha2 < sp.Rational(pct)),
            f"alpha^2 = {mp.nstr(mpf(alpha2), 4)}",
        ),
        on_page(
            "the book's sentence before eq. 94.2, and the range of the Born "
            "approximation with the number (94.2) (p. 410)",
            LL_FILE,
            410,
            "(H. A. Bethe and W. Heitler, 1934)",
            "the energy distribution of the components of the pair:",
            "Since the above formulae are based on the Born approximation, "
            "they are valid under the conditions Ze2",
            "The symmetry of (94.1) and (94.2)",
        ),
        on_page(
            "the book's sentence on the threshold (p. 411)",
            LL_FILE,
            411,
            "Near the reaction threshold",
            "the Born approximation is invalid",
        ),
    ]


@derivation("tg.bhlogs")
def check_bhlogs():
    """With E^2 - p^2 = 1, the book's log[(E + p)/(E - p)] is 2 ln(E + p)."""
    l_plus, l_minus, big = readme_bhlogs()
    L.line(r"$l_\pm = \ln[(E_\pm + p_\pm)/(E_\pm - p_\pm)]$")
    L.line(r"$L = \ln[(E_+E_- + p_+p_- + 1)/(E_+E_- - p_+p_- + 1)]$")
    a, b = sp.symbols("a b", positive=True)
    on = {
        Ep: sp.cosh(a),
        pp_: sp.sinh(a),
        Em: sp.cosh(b),
        pm_: sp.sinh(b),
        k: sp.cosh(a) + sp.cosh(b),
    }
    f = lambda e: sp.lambdify((a, b), e.subs(on), "mpmath")
    r = rng(12)
    points = [
        (log_uniform(r, mp.mpf("1e-2"), 8), log_uniform(r, mp.mpf("1e-2"), 8))
        for _ in range(30)
    ]
    return [
        numeric(
            "l_+ = log[(E_+ + p_+)/(E_+ - p_+)]",
            f(l_plus),
            f(sp.log((Ep + pp_) / (Ep - pp_))),
            points,
        ),
        numeric(
            "l_- = log[(E_- + p_-)/(E_- - p_-)]",
            f(l_minus),
            f(sp.log((Em + pm_) / (Em - pm_))),
            points,
        ),
        numeric(
            "L = log[(E_+ E_- + p_+ p_- + 1)/(E_+ E_- - p_+ p_- + 1)]",
            f(big),
            f(sp.log((Ep * Em + pp_ * pm_ + 1) / (Ep * Em - pp_ * pm_ + 1))),
            points,
        ),
    ]


@functools.cache
def bh_spectrum():
    l_plus, l_minus, big = readme_bhlogs()
    expr = readme_bh().subs({lp: l_plus, lm: l_minus, LL: big})
    expr = expr.subs({pp_: sp.sqrt(Ep**2 - 1), pm_: sp.sqrt(Em**2 - 1)})
    expr = expr.subs(Em, k - Ep).subs({al: 1, re_: 1})
    return sp.lambdify((k, Ep), expr, "mpmath")


def bh_total(kk):
    """The spectrum is symmetric, so the integral over E_+ from 1 to k - 1 is
    twice the integral to k/2."""
    f = bh_spectrum()
    kk = mp.mpf(kk)
    edges = mp.linspace(mp.log(mp.mpf(10) ** -12), mp.log(kk / 2 - 1), 12)
    return 2 * mp.quad(lambda y: f(kk, 1 + mp.e**y) * mp.e**y, edges)


def readme_maximon():
    low = L.display(r"\frac{2\pi}{3}\left(\frac{k - 2}{k}\right)^3")
    rho = L.to_sympy(rhs(L.part(low, r"\rho =")), {"k": k})
    first = L.to_sympy(
        rhs(L.part(low, r"\sigma_p =")),
        {r"\alpha": 1, "r_e": 1, r"\pi": sp.pi, r"\rho": rho, "k": k},
    )
    high = L.display(r"\sigma_p = \alpha r_e^2\left[\frac{28}{9}\ln 2k")
    second = L.to_sympy(
        rhs(high),
        {r"\alpha": 1, "r_e": 1, r"\pi": sp.pi, "k": k},
        funcs={r"\zeta": sp.zeta},
    )
    return first, second


def readme_bh946():
    eq = L.display(r"\sigma_p = \frac{28}{9}\alpha r_e^2\left(\ln 2k")
    return L.to_sympy(rhs(eq), {r"\alpha": al, "r_e": re_, "k": k})


@derivation("tg.maximon")
def check_maximon():
    """The page's two series are Maximon's eqs. 10 and 12, and its rho is
    that of his eqs. 7 and 8. The integral of the page's d sigma/dE_+ is the
    first series up to k = 4 and the second series above, to MAXIMON_TOL, the
    page's number (30 digits). So the series are an independent check of
    the transcribed spectrum, from the threshold to k = 1e5. The page's
    differences at k = 4 are this module's, and Maximon's errors there are
    close to them. The scan holds these errors and the unit of his cross
    sections. Of eqs. 7, 8 and 10, it holds the numbers and the words before
    them, and not the forms."""
    first, second = readme_maximon()
    f1 = sp.lambdify(k, first, "mpmath")
    f2 = sp.lambdify(k, second, "mpmath")
    worst = away = mp.mpf(0)
    with mp.workdps(30):
        for text in MAXIMON_K:
            kk = mp.mpf(text)
            series = f1(kk) if kk <= 4 else f2(kk)
            worst = max(worst, abs(bh_total(kk) / series - 1))
            if kk <= 3 or kk >= 5:
                away = max(away, abs(bh_total(kk) / series - 1))
        total4 = bh_total(4)
        at4 = (f1(mp.mpf(4)) / total4 - 1, f2(mp.mpf(4)) / total4 - 1)
    line = L.line("cross section above: they agree to ")
    quoted = latex.between(line, "they agree to $", "$ from $k$ = 2.01")
    below, above, his1, his2, far = re.search(
        r"the first series is \$([^$]+)\$ below the integral, and the second "
        r"series is \$([^$]+)\$ above it\. Maximon gives the errors "
        r"\$([^$]+)\$ and \$([^$]+)\$ there \(his p\. 81\)\. For \$k \\le 3\$ "
        r"and \$k \\ge 5\$, the series and the integral agree to "
        r"\$10\^\{(-\d+)\}\$\.",
        line,
    ).groups()
    v = sp.Symbol("v", positive=True)
    eta = L.to_sympy(MAXIMON_7, {"k": k})
    rho = L.to_sympy(MAXIMON_8, {r"\eta": eta})
    series = {r"\pi": sp.pi, "k": k}
    eq10 = L.to_sympy(MAXIMON_10, {**series, r"\rho": rho})
    eq12 = L.to_sympy(MAXIMON_12, series, funcs={r"\zeta": sp.zeta})
    page_rho = L.to_sympy(
        rhs(L.inline(r"\rho = 2\eta/(1 + \sqrt{1 - \eta^2})")),
        {
            r"\eta": L.to_sympy(
                rhs(L.inline(r"\eta = (k - 2)/(k + 2)")), {"k": k}
            )
        },
    )
    his = [
        sp.Rational(a.lstrip("+")) * sp.Integer(10) ** b
        for a, b in map(split_number, (his1, his2))
    ]
    low_error, high_error = map(scan_number, MAXIMON_ERRORS)
    mantissa, power = split_number(MAXIMON_UNIT)
    unit = sp.Rational(mantissa) * sp.Integer(10) ** power
    alpha_re2 = 3 * CONST["ALPHA"] / (8 * CONST["PI"]) * CONST["SIGMA_T"]
    return [
        on_page(
            "the scan's unit of the cross sections, eq. 2, and the limits "
            "of the two errors in the abstract (p. 79)",
            MAXIMON_FILE,
            79,
            f"{scan_number(MAXIMON_UNIT)} cm2",
            "(2)",
            "in units of mc2",
            f"high energy expansion is < {high_error.lstrip('+')}",
            f"low energy expansion is < {low_error.lstrip('-')}",
        ),
        Result(
            "the code's alpha r_e^2 is Maximon's unit at Z = 1 to 0.02 %",
            bool(abs(alpha_re2 / unit - 1) < sp.Rational(2, 10**4)),
            f"{mp.nstr(mpf(alpha_re2), 6)} and {mp.nstr(mpf(unit), 6)} cm^2",
        ),
        on_page(
            "the scan's numbers (7) and (8) and the words before these "
            "equations (p. 80)",
            MAXIMON_FILE,
            80,
            "series, one in the expansion parameter (7)",
            "the other in the somewhat more complicated expansion parameter",
            "(8)",
        ),
        on_page(
            "the scan's number (10) and the words before eqs. 9 and 10 (p. 81)",
            MAXIMON_FILE,
            81,
            "This second series has the advantage of being more rapidly "
            "convergent. These expansions are",
            "(10)",
        ),
        on_page(
            "the scan's errors of eqs. 10 and 12 at k = 4 (p. 81)",
            MAXIMON_FILE,
            81,
            f"in (12) is only {high_error}",
            f"and {low_error}, respectively",
            "For k > 4, the errors in (12) become smaller and for k < 4 the "
            "errors in (9) and (10) become smaller",
        ),
        exact(
            "the page's first series = Maximon's eq. 10 (p. 81) with the rho "
            "of his eqs. 7 and 8 (p. 80), at k = 2 v^2",
            (first - eq10).subs(k, 2 * v**2),
        ),
        exact(
            "the page's eqs. 7 and 8 (the text) = Maximon's, at k = 2 v^2",
            (page_rho - rho).subs(k, 2 * v**2),
        ),
        exact(
            "the page's second series = Maximon's eq. 12 (p. 81)", second - eq12
        ),
        Result(
            "the series = the integral of the spectrum",
            worst <= MAXIMON_TOL,
            f"max rel. difference {mp.nstr(worst, 3)} at {len(MAXIMON_K)} "
            "photon energies from 2.01 to 1e5",
        ),
        Result(
            "the page's number is this module's tolerance",
            rounds_to(sp.Rational(str(MAXIMON_TOL)), quoted),
            quoted,
        ),
        Result(
            f"at k = 4, the first series is {below} below the integral and "
            f"the second is {above} above it (the page)",
            rounds_to(mpf_of(-at4[0]), below)
            and rounds_to(mpf_of(at4[1]), above),
            f"{mp.nstr(at4[0], 4)}, {mp.nstr(at4[1], 4)}",
        ),
        Result(
            "the page's errors of Maximon are his (p. 81), and each is "
            "within 10 % of this module's",
            (his1, his2) == MAXIMON_ERRORS
            and all(abs(mpf(h) / a - 1) < 0.1 for h, a in zip(his, at4)),
            f"{his1}, {his2}",
        ),
        Result(
            f"for k <= 3 and k >= 5, they agree to 1e{far} (the page)",
            away <= mp.mpf(10) ** int(far),
            f"max rel. difference {mp.nstr(away, 3)}",
        ),
    ]


@derivation("tg.bh946")
def check_bh946():
    """The page's eq. 94.6 is the transcription at Z = 1 and m = 1. The scan
    of the book holds the number (94.6) and the sentence before the equation
    on p. 411. Nothing compares the form of the equation with the scan."""
    book = L.to_sympy(
        LL_946, {"Z": 1, "m": 1, r"\alpha": al, "r_e": re_, r"\omega": k}
    )
    return [
        on_page(
            "the book's number (94.6) and the sentence before the equation "
            "(p. 411)",
            LL_FILE,
            411,
            "gives the total cross-section for pair production by a photon "
            "having a given energy:",
            "m. (94.6)",
        ),
        exact("the page's eq. 94.6 = the transcription", readme_bh946() - book),
    ]


@derivation("tg.maximon_high")
def check_maximon_high():
    """The first two terms of the page's second series are the page's
    eq. 94.6 (tg.bh946). The other terms fall as (ln k)^3/k^2. Of eq. 12,
    the scan holds the number, the numbers of the two leading terms, a piece
    of the next term and the value of zeta(3)."""
    _, second = readme_maximon()
    (n1, n2), (d1, d2) = maximon_12_lead()
    lead = sp.Rational(int(n1), int(d1)) * sp.log(2 * k) - sp.Rational(
        int(n2), int(d2)
    )
    rest = sp.limit((second - lead) * k, k, sp.oo)
    if MAXIMON_12_PIECE not in MAXIMON_12:
        raise LookupError(f"no {MAXIMON_12_PIECE} in eq. 12")
    zeta3 = str(sp.N(sp.zeta(3), 20))
    return [
        on_page(
            "the scan's number (12), the numerators and the denominators of "
            "its two leading terms, a piece of its next term and zeta(3) "
            "(p. 81)",
            MAXIMON_FILE,
            81,
            "For large k we derive an expansion in the parameter",
            "(12)",
            f"{{{n1} {n2}",
            # The text holds (2)2 for the factor (2/k)^2 of the next term.
            f"{d1} {d2} (2)2",
            MAXIMON_12_PIECE.replace("\\", "").replace("^", ""),
            f"= {MAXIMON_ZETA3}",
        ),
        Result(
            "the zeta(3) of sympy begins with the scan's digits",
            zeta3.startswith(MAXIMON_ZETA3),
            zeta3[:12],
        ),
        exact(
            "eq. 94.6 = (28/9) ln 2k - 218/27, times alpha r_e^2",
            readme_bh946() - al * re_**2 * lead,
        ),
        exact("the rest of the series falls faster than 1/k", rest),
    ]


@derivation("tg.pairrate")
def check_pairrate():
    """The pairs on a gas electron: at the threshold of the page, the photon
    and the electron at rest have the invariant mass 3 (s = 1 + 2k), and the
    three leptons share the energy k + 1 equally. So each has the Lorentz
    factor 5/3, and the electron that was hit takes 1/6 of the photon's
    energy. The pairs on a proton: the grid's nodes have a lower limit. The
    part of the page's spectrum below it is less than the page's fraction of
    the total cross section (30 digits)."""
    k_thr = sp.Integer(
        re.search(
            r"with the threshold \$k = (\d+)\$\.",
            L.line("on an electron at rest, with the threshold $k = "),
        ).group(1)
    )
    total = L.to_sympy(
        latex.between(
            L.line("Each then has a third of the total energy $"),
            "a third of the total energy $",
            "$",
        ),
        {"k": k},
    )
    lorentz, kinetic, share = re.search(
        r"so its Lorentz factor is (\d+/\d+)\. The electron that was hit thus "
        r"takes the kinetic energy (\d+/\d+), which is (\d+/\d+) of the "
        r"photon's energy\.",
        L.line("so its Lorentz factor is "),
    ).groups()
    s_inv = total**2 - k**2
    each = (total / 3).subs(k, k_thr)
    floor_text, part_text = re.search(
        r"from \$E_\+ - 1 = 10\^\{(-\d+)\}\\min\(1, k/2 - 1\)\$ to .* The part "
        r"below the lower limit is less than \$10\^\{(-\d+)\}\$ of the cross "
        r"section\.",
        L.line("The part below the lower limit is less than "),
    ).groups()
    spectrum = bh_spectrum()
    worst = mp.mpf(0)
    energies = ("2.0001", "2.01", "2.5", "4", "10", "1e3", "1e5")
    with mp.workdps(30):
        for text in energies:
            kk = mp.mpf(text)
            top = mp.log(mp.mpf(10) ** int(floor_text) * min(1, kk / 2 - 1))
            low = 2 * mp.quad(
                lambda y, kk=kk: spectrum(kk, 1 + mp.e**y) * mp.e**y,
                mp.linspace(top - 40, top, 6),
            )
            worst = max(worst, low / bh_total(kk))
    return [
        exact(
            "at the page's threshold, s = (k + 1)^2 - k^2 = 3^2",
            s_inv.subs(k, k_thr) - 9,
        ),
        Result(
            f"each lepton has the Lorentz factor {lorentz} and the kinetic "
            f"energy {kinetic}, {share} of k (the page)",
            each == sp.Rational(lorentz)
            and each - 1 == sp.Rational(kinetic)
            and (each - 1) / k_thr == sp.Rational(share),
            f"{each}, {each - 1}, {(each - 1) / k_thr}",
        ),
        Result(
            f"the part of the spectrum below E_+ - 1 = 1e{floor_text} "
            f"min(1, k/2 - 1) is less than 1e{part_text} of the total "
            "(the page)",
            worst < mp.mpf(10) ** int(part_text),
            f"at most {mp.nstr(worst, 3)} at {len(energies)} photon energies "
            f"from {energies[0]} to {energies[-1]}",
        ),
    ]


# Eq. 94.1 over the directions of the pair and the page's spectrum agree to
# this at these photon energies and shares of the kinetic energy (the page's
# numbers). The peaks of eq. 94.1 narrow as 1/k, so the points end at k = 20.
BH_ANGLE_TOL = 1e-10
BH_ANGLE_K = ("2.01", "2.5", "4", "8", "20")
BH_ANGLE_SHARES = (0.2, 0.65)
# The definition of the cross section in the energy and the angle of the
# electron, and the factor of the rate, as the AM3 paper's TeX prints them.
AM3_SIGMA_W = (
    r"\sigma_W \equiv \mathrm{d}\sigma^2/\mathrm{d}E_{-} \mathrm{d} "
    r"\cos\theta_{-}"
)
AM3_BH_FACTOR = r"\frac{3 }{16 \pi } \alpha \sigma_T c"


@functools.cache
def pair_941():
    names = "Q kap_p kap_m s_p s_m c_p c_m f"
    Q, kapp, kapm, sinp, sinm, cp_, cm_, f_ = sp.symbols(names)
    expr = L.to_sympy(
        LL_941,
        {
            **PAIR_TOKENS,
            "Z": 1,
            "m": 1,
            r"\pi": sp.pi,
            r"\omega": k,
            r"\epsilon_+": Ep,
            r"\epsilon_-": Em,
            r"\kappa_+": kapp,
            r"\kappa_-": kapm,
            "Q": Q,
            "s_+": sinp,
            "s_-": sinm,
            "f": f_,
        },
    )
    q2 = (
        pp_**2
        + pm_**2
        + k**2
        - 2 * k * (pp_ * cp_ + pm_ * cm_)
        + 2 * pp_ * pm_ * (cp_ * cm_ + sinp * sinm * f_)
    )
    expr = expr.subs(Q, q2).subs({kapp: Ep - pp_ * cp_, kapm: Em - pm_ * cm_})
    expr = expr.subs({sinp: sp.sqrt(1 - cp_**2), sinm: sp.sqrt(1 - cm_**2)})
    expr = expr.subs({pp_: sp.sqrt(Ep**2 - 1), pm_: sp.sqrt(Em**2 - 1)})
    expr = expr.subs(Ep, k - Em).subs({al: 1, re_: 1})
    return sp.lambdify((k, Em, cp_, cm_, f_), expr, "numpy")


def pair_941_angles(kk, em, nodes=140, planes=96):
    """The nodes of each angle are in ln kappa, because the cross section
    peaks where kappa is small."""
    y, wy = np.polynomial.legendre.leggauss(nodes)

    def cosines(energy):
        mom = np.sqrt(energy * energy - 1)
        half = np.log(energy + mom)
        kap = np.exp(half * y)
        return (energy - kap) / mom, half * wy * kap / mom

    cplus, wplus = cosines(kk - em)
    cminus, wminus = cosines(em)
    cphi = np.cos(np.pi * (np.arange(planes) + 0.5) / planes)
    vals = pair_941()(
        kk,
        em,
        cplus[:, None, None],
        cminus[None, :, None],
        cphi[None, None, :],
    )
    return float(wplus @ vals.sum(axis=2) @ wminus) * 2 * np.pi / planes


@derivation("tg.bhangle")
def check_bhangle():
    """Eq. 94.1 over the directions of the positron is the cross section W in
    the energy and the angle of the electron, in units of alpha r_e^2/2. So its
    integral over the directions of both particles is the integral of the
    page's equation. It is the page's d sigma/dE_+ at E_+ = k - E_-. The text
    of the book holds the number of eq. 94.1 and the words before it, and not
    its form. The AM3 paper defines W, and its factor of the rate is c alpha
    r_e^2/2."""
    page = bh_spectrum()
    eq = L.display(r"\frac{\alpha r_e^2}{2}\int_{-1}^{1} W(k, E_-, \xi)")
    lhs, rhs_ = latex.sides(eq.strip().rstrip("."))
    points = [
        (float(kk), 1 + share * (float(kk) - 2))
        for kk in BH_ANGLE_K
        for share in BH_ANGLE_SHARES
    ]
    # The terms of the spectrum cancel near the threshold, so it takes more
    # digits than the integral of eq. 94.1.
    with mp.workdps(40):
        spectrum = [
            float(page(mp.mpf(kk), mp.mpf(kk) - mp.mpf(em)))
            for kk, em in points
        ]
    worst = max(
        abs(pair_941_angles(kk, em) / ref - 1)
        for (kk, em), ref in zip(points, spectrum)
    )
    quoted = (
        f"to $10^{{{round(np.log10(BH_ANGLE_TOL))}}}$ at {len(points)} points "
        f"from $k$ = {BH_ANGLE_K[0]} to {BH_ANGLE_K[-1]}."
    )
    factor = L.to_sympy(
        spaced(L.inline(r"3\alpha\sigma_Tc/(16\pi)")),
        {r"\alpha": al, r"\sigma_T": sT, "c": c, r"\pi": sp.pi},
    )
    unit = L.to_sympy(
        L.inline(r"c\thinspace\alpha r_e^2/2"),
        {r"\alpha": al, "r_e": re_, "c": c},
    )
    return [
        Result(
            "the page's equation is (alpha r_e^2/2) int W d xi = d sigma/dE_+",
            r"\frac{\alpha r_e^2}{2}\int_{-1}^{1}" in lhs
            and rhs_.strip() == r"\frac{d\sigma}{dE_+}",
            eq.strip(),
        ),
        on_page(
            "the words before eq. 94.1 and its number (p. 410)",
            LL_FILE,
            410,
            "differential cross-section for pair production by an unpolarized "
            "photon",
            "(94.1)",
        ),
        Result(
            "eq. 94.1 over the directions of both particles = the page's "
            "d sigma/dE_+",
            worst <= BH_ANGLE_TOL,
            f"max rel. difference {worst:.2g} at {len(points)} points, k from "
            f"{BH_ANGLE_K[0]} to {BH_ANGLE_K[-1]}",
        ),
        Result(
            "the page's numbers are this module's",
            quoted in L.line("agrees with the spectrum above to"),
            quoted,
        ),
        in_source(
            "the AM3 paper's definition of W and its factor of the rate",
            AM3,
            AM3_SIGMA_W,
            AM3_BH_FACTOR,
        ),
        exact(
            "the factor of the AM3 paper is c alpha r_e^2/2",
            factor.subs(sT, 8 * sp.pi * re_**2 / 3) - unit,
        ),
    ]


def readme_share():
    eq = L.display(r"s = \frac{e^{-m\Delta} - x}")
    return L.to_sympy(rhs(eq), {"m": m_int, r"\Delta": D, "x": x})


SHARE_TOKENS = {"m": m_int, r"\Delta": D, "x": x, "s": s_share}


@derivation("tg.share")
def check_share():
    """The lepton bins 0 and 1 stay empty, so the code leaves out their
    shares. It leaves out a recoil electron below the bin 1 (gamma < e^Delta)
    whole, and one below the bin 2 (gamma < e^(2 Delta)) in part. The page's
    numbers follow from the grid step, the code's electron mass, the page's
    recoil Lorentz factor 1 + epsilon (1 - x) and the page's smallest x,
    1/(1 + 2 epsilon)."""
    step, code_step = grid_step()
    line = L.line("A recoil electron below the lepton bin 1 (")
    g1, t1 = re.search(
        r"\(\$\\gamma \\lt e\^\{\\Delta\}\$ = ([\d.]+), a kinetic energy of "
        r"(\d+) keV\) is left out whole",
        line,
    ).groups()
    g2, t2 = re.search(
        r"\(\$\\gamma \\lt e\^\{2\\Delta\}\$ = ([\d.]+), a kinetic energy of "
        r"(\d+) keV\) is left out in part",
        line,
    ).groups()
    e_text = re.search(
        r"The photons below \$\\epsilon\$ = ([\d.]+) make only electrons "
        r"below the bin 1\.",
        line,
    ).group(1)
    recoil = L.to_sympy(
        rhs(L.inline(r"\gamma = 1 + \epsilon(1 - x)")),
        {r"\epsilon": eps, "x": x},
    )
    x_min = L.to_sympy(
        latex.between(
            L.line(r"The share $x$ runs from $1/(1 + 2\epsilon)$ to 1."),
            "runs from $",
            "$ to 1.",
        ),
        {r"\epsilon": eps},
    )
    largest = sp.lambdify(eps, recoil.subs(x, x_min), "mpmath")
    kev = mpf(CONST["MASS_E"]) * 10**6
    with mp.workdps(30):
        d = mpf(step)
        edges = [mp.e**d, mp.e ** (2 * d)]
        e_lim = mp.findroot(lambda e: largest(e) - edges[0], mp.mpf("0.3"))
    return [
        Result(
            "the page's grid step is the code's (model/arrays.mojo)",
            step == code_step,
            f"{step} and {code_step}",
        ),
        Result(
            f"e^Delta = {g1} and e^(2 Delta) = {g2} (the page)",
            rounds_to(mpf_of(edges[0]), g1) and rounds_to(mpf_of(edges[1]), g2),
            f"{mp.nstr(edges[0], 6)}, {mp.nstr(edges[1], 6)}",
        ),
        Result(
            f"their kinetic energies are {t1} keV and {t2} keV (the page)",
            rounds_to(mpf_of((edges[0] - 1) * kev), t1)
            and rounds_to(mpf_of((edges[1] - 1) * kev), t2),
            f"{mp.nstr((edges[0] - 1) * kev, 5)}, "
            f"{mp.nstr((edges[1] - 1) * kev, 5)} keV",
        ),
        Result(
            f"the largest recoil Lorentz factor is e^Delta at epsilon = "
            f"{e_text} (the page)",
            rounds_to(mpf_of(e_lim), e_text),
            f"{mp.nstr(e_lim, 6)}",
        ),
    ]


@derivation("tg.sharesum")
def check_sharesum():
    """With the page's share s, the two bins e^(-m Delta) and
    e^(-(m + 1) Delta) get the energy x of the scattered photon."""
    eq = L.display(r"(1 - s)\thinspace e^{-m\Delta} + s\thinspace e^{-(m + 1)")
    left, right = L.sides(eq.rstrip("."))
    s_value = readme_share()
    diff = (
        L.to_sympy(left, SHARE_TOKENS) - L.to_sympy(right, SHARE_TOKENS)
    ).subs(s_share, s_value)
    return [exact("the two bins get the energy x", sp.simplify(diff))]


@derivation("tg.thomson")
def check_thomson():
    """At m = 0, the page's share times 1 - e^(-Delta) is 1 - x. A photon
    that moves down one bin loses the share 1 - e^(-Delta) of its energy. So
    the grid's mean loss per scattering is 1 - x, as in tg.knloss."""
    eq = L.display(r"s\left(1 - e^{-\Delta}\right) = 1 - x")
    relation, at, where = eq.rstrip(".").partition(r"\quad\text{at}\quad")
    left, right = L.sides(relation)
    diff = (
        L.to_sympy(left, SHARE_TOKENS) - L.to_sympy(right, SHARE_TOKENS)
    ).subs(s_share, readme_share())
    return [
        Result(
            "the page's condition is m = 0", where.strip() == "m = 0", where
        ),
        exact(
            "s (1 - e^-Delta) = 1 - x at m = 0",
            sp.simplify(diff.subs(m_int, 0)),
        ),
    ]
