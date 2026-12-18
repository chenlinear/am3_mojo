"""Derivation checks of the gas annihilation page,
tests/literature_checks/gas_annihilation/README.md, against its sources:
  - Svensson (1982, ApJ 258, 321), a scan, through the annihilation page and
    its module: Dirac's cross section (eq. 6, with its misprint corrected),
    the rate of a positron on an electron at rest (p. 328) and the spectrum
    of such a pair (eq. 41).
  - Aharonian & Atoyan (2000, A&A 362, 937), TeX source: the spectrum of a
    positron that annihilates in flight with electrons at rest (eqs. 19-20).
  - von der Linden et al. (2023, arXiv:2306.17110), TeX source: the direct
    annihilation rate at rest (eq. 5.1 and the J(a) of the sentence after
    it) and the radiative recombination into positronium (eqs. 5.2-5.3).
  - Hui & Gnedin (1997, MNRAS 292, 27), TeX source: the case A recombination
    coefficient of hydrogen (pp. 27-28).
  - Manohar & Ruiz-Femenia (2004, PRD 69, 053003), TeX source: the spectrum of
    ortho-positronium of Ore & Powell (eqs. 16-18).
The checks read the printed equation numbers from the PDFs. The constants are
the code's (src/am3_mojo/utils/constants.mojo), as numbers.

Run from the repository root:
  .venv/bin/python tests/literature_checks/common/run.py gas_annihilation
"""

import itertools
import re
from fractions import Fraction

import mpmath as mp
import sympy as sp

import annihilation as ann
import latex
import mojo_constants
from verify import (
    Entry,
    Result,
    derivation,
    exact,
    exact_fails,
    in_pdf,
    in_pdf_order,
    in_source,
    rounds_to,
    SVENSSON,
)

PAGE = "gas_annihilation"
L = latex.page(PAGE)
AA = "arXiv-astro-ph0009009v1.tar.gz"
AA_PDF = "arXiv-astro-ph0009009v1_Aharonian-Atoyan-2000.pdf"
VDL = "arXiv-2306.17110v1.tar.gz"
VDL_PDF = "arXiv-2306.17110v1_von-der-Linden-et-al-2023.pdf"
HG = "arXiv-astro-ph9612232v1.tar.gz"
HG_PDF = "arXiv-astro-ph9612232v1_Hui-Gnedin-1997.pdf"
MRF = "arXiv-hep-ph0311002v2.tar.gz"
MRF_PDF = "arXiv-hep-ph0311002v2_Manohar-Ruiz-Femenia-2004.pdf"

# common/inventory.py reads the equations of this module from this list.
INVENTORY = [
    Entry(
        "ga.rate",
        r"\nu = n_ec\beta\sigma",
        "rearranged",
        "Svensson 1982, p. 328: the rate c beta sigma of a positron on an "
        "electron at rest, with Dirac's cross section of eq. 6 (corrected on "
        "the annihilation page) at gamma_cm = [(gamma + 1)/2]^(1/2) of eq. 1a "
        "(annihilation.mojo ann_rate; gas_annihilation.mojo "
        "GasAnnihilation.initialize_kernels)",
        SVENSSON,
        file=PAGE,
    ),
    Entry(
        "ga.aa19",
        r"q_\mathrm{ann}(\varepsilon) = \frac{\pi r_e^2cn_e}{\gamma p}",
        "transcribed",
        "Aharonian & Atoyan 2000, eqs. 19-20: the photons of a positron in "
        "flight on electrons at rest, and their range; Svensson's eq. 41 "
        "times n_e",
        AA,
        file=PAGE,
    ),
    Entry(
        "ga.counts",
        r"\int q_\mathrm{ann}\thinspace d\varepsilon = 2\nu",
        "derived",
        "the integrals of ga.aa19 over its range: two photons per "
        "annihilation, with the energy gamma + 1 (gas_annihilation.mojo "
        "GasAnnihilation._flight_row)",
        AA,
        file=PAGE,
    ),
    Entry(
        "ga.grid",
        r"\Gamma_i = n_eR_i",
        "model",
        "the sink of the positrons of the grid on the gas (gas_annihilation.mojo "
        "GasAnnihilation.flight; manager.mojo "
        "SimulationManager.Pass_Coeff_Lep), with the sinks on the cold "
        "particles at their guess",
        file=PAGE,
    ),
    Entry(
        "ga.source",
        r"\dot n_l = n_e\sum_iN_i^+R_iK_{il}",
        "model",
        "the photon source of the annihilations in flight on the gas, from "
        "the positrons at the start of the step (gas_annihilation.mojo "
        "GasAnnihilation.flight)",
        file=PAGE,
    ),
    Entry(
        "ga.cooled",
        r"L_i = N_i^0 - N_i^1 + q_i\thinspace\delta t + F_{i+1}",
        "model",
        "the particles that the solver's step cools below the grid "
        "(cold_pairs.mojo cooled_below_grid)",
        file=PAGE,
    ),
    Entry(
        "ga.vdl51",
        r"\Gamma_d = \pi r_0^2cn_eJ(a)",
        "transcribed",
        "von der Linden et al. 2023, eq. 5.1 and the sentence after it, as "
        "printed: the direct annihilation rate with the Sommerfeld factor J, "
        "whose integrand has the misprint e^-x",
        VDL,
        file=PAGE,
    ),
    Entry(
        "ga.maxwell",
        r"\frac{dP}{dx} = \frac{4}{\sqrt{\pi}}x^2e^{-x^2}",
        "standard",
        "the distribution of Maxwell of the relative speed, in units of its "
        "most probable value",
        file=PAGE,
    ),
    Entry(
        "ga.sommerfeld",
        r"\langle\sigma v\rangle_\mathrm{da} = \pi r_e^2cJ(a)",
        "corrected",
        "ga.vdl51 with e^(-x^2): the mean of the Sommerfeld factor over "
        "ga.maxwell (gas_annihilation.mojo sommerfeld_mean, "
        "sommerfeld_parameter, direct_rate)",
        VDL,
        file=PAGE,
    ),
    Entry(
        "ga.vdl53",
        r"\alpha_\mathrm{Ps} = 256\cdot 3^{-3/2}",
        "transcribed",
        "von der Linden et al. 2023, eq. 5.3: the coefficient of radiative "
        "recombination into positronium, the hydrogenic one at m_e/2 "
        "(eq. 5.2)",
        VDL,
        file=PAGE,
    ),
    Entry(
        "ga.scaling",
        r"\alpha_\mathrm{Ps}(T) = 4\thinspace\alpha_\mathrm{H}(2T)",
        "derived",
        "ga.vdl53 with 2 m_e for m_e and 2T for T, for any phi and g "
        "(gas_annihilation.mojo positronium_rate)",
        VDL,
        file=PAGE,
    ),
    Entry(
        "ga.hg",
        r"\alpha_\mathrm{H} = 1.269\times 10^{-13}",
        "transcribed",
        "Hui & Gnedin 1997, pp. 27-28: their fit to the case A "
        "recombination coefficient of hydrogen (gas_annihilation.mojo "
        "positronium_rate; constants.mojo T_HI)",
        HG,
        file=PAGE,
    ),
    Entry(
        "ga.shares",
        r"k = \alpha_\mathrm{Ps} + \langle\sigma v\rangle_\mathrm{da}",
        "model",
        "the rate coefficient at rest and the share through positronium "
        "(gas_annihilation.mojo GasAnnihilation.set_temperature)",
        file=PAGE,
    ),
    Entry(
        "ga.photons",
        r"N_\mathrm{line} = 2(1 - f) + \frac{2f}{4} = 2 - \frac{3f}{2}",
        "derived",
        "the photons of the three ways at rest, with para- and "
        "ortho-positronium as 1 : 3 (gas_annihilation.mojo "
        "GasAnnihilation.rest)",
        file=PAGE,
    ),
    Entry(
        "ga.mrf16",
        r"\frac{d\Gamma_{3\gamma}}{dx} = \frac{4m\alpha^6}{9\pi}",
        "transcribed",
        "Manohar & Ruiz-Femenia 2004, eqs. 16-17: the spectrum of Ore & "
        "Powell and the decay rate of ortho-positronium",
        MRF,
        file=PAGE,
    ),
    Entry(
        "ga.ore",
        r"\frac{dN}{dx} = \frac{3}{\Gamma_{3\gamma}}\frac{d\Gamma_{3\gamma}}"
        r"{dx}",
        "derived",
        "the photons of one decay: three times ga.mrf16 over the rate; its "
        "series below x = 0.05 (gas_annihilation.mojo ore_powell, "
        "GasAnnihilation._build_ortho)",
        MRF,
        file=PAGE,
    ),
    Entry(
        "ga.cold_ode",
        r"\frac{dn_c^+}{dt} = F^+ - l_+n_c^+ - kn_c^+n_c^- - S^+",
        "model",
        "the rate equations of the cold positrons and electrons "
        "(cold_pairs.mojo cold_pair_step)",
        file=PAGE,
    ),
    Entry(
        "ga.losses",
        r"L_\pm(z) = \Delta\sum_iD_i^\mp(z)",
        "model",
        "the annihilations of a step between the cold particles and a grid "
        "bin: those of the solver at the guess of the cold density, and one "
        "cell of backward Euler on each side of it (cold_pairs.mojo "
        "LossSplit.partners, PartnerTerms, partner_count, partner_keep, "
        "GridPartners, _Shares)",
        file=PAGE,
    ),
    Entry(
        "ga.step",
        r"x_1 = x_0e^{-\tau_+} + g(\tau_+)\left[F^+\delta t - k\delta "
        r"t\thinspace x_1y_1 - L_+(x_1)\right]",
        "derived",
        "the exact solution of ga.cold_ode over a step, with the feed, the "
        "product and the losses to the grid held (cold_pairs.mojo "
        "cold_pair_step; manager.mojo SimulationManager._step_cold_pairs)",
        file=PAGE,
    ),
    Entry(
        "ga.mean",
        r"\bar x = x_0g(\tau_+) + \left[F^+\delta t - k\delta t\thinspace "
        r"x_1y_1 - L_+(x_1)\right]h(\tau_+)",
        "derived",
        "the mean of the cold positrons over the step of ga.step and their "
        "balance (cold_pairs.mojo cold_pair_step, _phi2)",
        file=PAGE,
    ),
    Entry(
        "ga.rest_rate",
        r"\dot N_\mathrm{rest} = kn_e\bar x + kx_1y_1",
        "model",
        "the annihilations at rest of a step, with the gas over the mean of "
        "the step and with the cold electrons at the rate that the step "
        "holds (manager.mojo SimulationManager._step_cold_pairs)",
        file=PAGE,
    ),
    Entry(
        "ga.quadratic",
        r"c_-x_1^2 + (1 + c_+Y - c_-X)\thinspace x_1 - X = 0",
        "derived",
        "the step of ga.step without the grid, the start of its iteration "
        "(cold_pairs.mojo _start, _inner, cold_pair_step)",
        file=PAGE,
    ),
    Entry(
        "ga.roots",
        r"u = \frac{2}{\beta + \sqrt{\beta^2 + 4c_-X}}",
        "derived",
        "the positive root of ga.quadratic in two forms without "
        "cancellation (cold_pairs.mojo _start)",
        file=PAGE,
    ),
    Entry(
        "ga.exchange",
        r"\dot n_l^\prime = \sum_i\frac{D_i^-(x_1) + D_i^+(y_1)}{\delta t}",
        "model",
        "the photons of the annihilations of the grid with the cold "
        "particles, those of the solver and of the correction, as a rate "
        "over the step (gas_annihilation.mojo GasAnnihilation.exchange)",
        file=PAGE,
    ),
]
ALSO = {
    "ga.rate": (r"\sigma = \frac{\pi r_e^2}{\gamma + 1}",),
    "ga.aa19": (r"\gamma + 1 - p \le 2\varepsilon \le \gamma + 1 + p",),
    "ga.counts": (
        r"\int\varepsilon\thinspace q_\mathrm{ann}\thinspace d\varepsilon = "
        r"(\gamma + 1)\thinspace\nu",
    ),
    "ga.cooled": (r"F_i = L_i\thinspace\frac",),
    "ga.vdl51": (
        r"J(a) = \frac{4a}{\pi^{1/2}}",
        r"a = \sqrt{\frac{2\pi^2Ry}{k_BT}}",
    ),
    "ga.sommerfeld": (
        r"J(a) = \frac{4a}{\sqrt{\pi}}",
        r"a = \frac{2\pi\alpha c}{v_\mathrm{th}}",
    ),
    "ga.hg": (
        r"\lambda = \frac{2T_\mathrm{HI}}{T}",
        r"T_\mathrm{HI} = 157807\ \mathrm{K}",
    ),
    "ga.shares": (r"f = \frac{\alpha_\mathrm{Ps}}",),
    "ga.photons": (r"N_\mathrm{cont} = \frac{3\cdot 3f}{4}",),
    "ga.mrf16": (r"\Gamma_{3\gamma} = \frac{2(\pi^2 - 9)m\alpha^6}{9\pi}",),
    "ga.ore": (
        r"\int_0^1\frac{dN}{dx}\thinspace dx = 3",
        r"\int_0^1x\thinspace\frac{dN}{dx}\thinspace dx = 2",
    ),
    "ga.cold_ode": (
        r"\frac{dn_c^-}{dt} = F^- - l_-n_c^- - kn_c^+n_c^- - S^-",
        r"S^\pm = n_c^\pm\Delta\sum_iN_i^\mp R_i",
    ),
    "ga.losses": (
        r"D_i(z) = N_i + C_i - N_i^\prime(z)",
        r"N_i^\prime(z) = N_i\thinspace\frac{1 + \beta_i\hat z}{1 + \beta_i z}",
        r"\beta_i = \frac{b_i}{N_i}\quad (z \le \hat z)",
        r"\beta_i = \frac{b_i}{N_i + O_i}\quad (z \gt \hat z)",
    ),
    "ga.step": (
        (
            r"y_1 = y_0e^{-\tau_-} + g(\tau_-)\left[F^-\delta t - k\delta "
            r"t\thinspace x_1y_1 - L_-(y_1)\right]"
        ),
    ),
    "ga.mean": (
        r"h(\tau) = \frac{1 - g(\tau)}{\tau}",
        (
            r"x_0 + F^+\delta t - x_1 = \tau_+\bar x + k\delta t\thinspace "
            r"x_1y_1 + L_+(x_1)"
        ),
    ),
    "ga.roots": (r"u = \frac{\sqrt{\beta^2 + 4c_-X} - \beta}{2c_-X}",),
}

# ------------------------------------------------------ the transcriptions
# Aharonian & Atoyan 2000, eqs. 19-20 (p. 9 of the arXiv PDF), as the TeX
# source prints them. Their gamma_+ and p_+ are the page's gamma and p.
AA_EQ19 = (
    r"\frac{\pi r_{\rm e}^2 c n_{\rm e}}{\gamma_{+}\,p_{+}}",
    r"\left( \frac{\varepsilon}{\gamma_{+}+1 -\varepsilon}"
    r"+\frac{\gamma_{+}+1 -\varepsilon}{\varepsilon} \right)",
    r"2 \left(\frac{1}{\varepsilon} +\frac{1}{\gamma_{+}+1-\varepsilon}\right)"
    r" - \left(\frac{1}{\varepsilon} +\frac{1}{\gamma_{+}+1-\varepsilon}"
    r"\right)^2",
)
AA_EQ20 = r"\gamma_{+}+1-p_{+}\leq 2 \varepsilon\leq \gamma_{+}+1+p_{+}"
AA_PAGE = 9
AA_PRINTED = (
    "γ+ + 1 − p+ ≤ 2ε ≤ γ+ + 1 + p+ . (20)",
    "+ (19)",
)
# von der Linden et al. 2023, eq. 5.1 (p. 18) and the sentence after it, as
# the TeX source prints them. The integrand of J has e^{-x}.
VDL_EQ51 = r"\Gamma_d = \pi r_0^2 c n_e J(a)"
VDL_J = (
    r"$J(a)=\frac{4a}{\pi^{1/2}} \int_0^\infty \frac{x e^{-x}}{1-e^{-a/x}}"
    r" \diff x $"
)
VDL_A = r"$a=\sqrt{2\pi^2 Ry/kT}$"
# Eqs. 5.2 and 5.3 (p. 19).
VDL_EQ52 = (
    r"\Gamma_r = n_e  \alpha_{Ps} = n_e \alpha_{H}(m_e \rightarrow m_e/2)"
)
VDL_EQ53 = (
    r"\alpha_{Ps} = 256 \cdot 3^{-3/2} \alpha^3 \pi \left( \frac{\hbar^2}"
    r"{m_e e^2} \right)^2 \sqrt{\frac{4kT}{\pi m_e}} \frac{Ry}{2 kT} \phi "
    r"\left(\frac{Ry}{2kT} \right) \bar{g} \left(\frac{Ry}{2kT} \right)"
)
VDL_59 = "exceeds direct annihilation below $59$ eV"
VDL_PRINTED = {
    18: ("Γd = πr2 0cneJ(a), (5.1)",),
    19: (
        "Γr = neαPs = neαH(me → me/2). (5.2)",
        "exceeds direct annihilation below 59 eV",
    ),
}
VDL_PRINTED_53 = ("αPs = 256 · 3−3/2α3π", "2kT ϕ", ", (5.3)")
# Hui & Gnedin 1997, pp. 27-28, as the TeX source prints them.
HG_LAMBDA = r"\lambda_j = 2{T^{\rm (TR)}_{j}\over T}"
HG_THRESHOLD = r"T^{\rm (TR)}_{\HI} & = & 157807\dim{K}"
HG_FIT = (
    r"RI^A_{\HII} = 1.269\times10^{-13}\dim{cm}^3\dim{sec}^{-1}"
    r"{\lambda_{\HI}^{1.503}\over"
    r"\left(1.0+(\lambda_{\HI}/0.522)^{0.470}\right)^{1.923}}"
)
HG_RANGE = r"accurate to 2\% from $3\dim{K}$ to $10^9\dim{K}$"
HG_CONSTANTS = ("1.269e-13", "1.503", "0.522", "0.470", "1.923")
# Manohar & Ruiz-Femenia 2004, eqs. 16-18 (p. 3), as the TeX source prints
# them (their labels 3.13, 1.23 and 3.14).
MRF_EQ16 = (
    r"{{\rm d}\Gamma_{3\gamma} \over {\rm d} x}&=&{4 m \alpha^6 \over 9 \pi}",
    r"\Biggl[\frac{2 - x}{x}"
    r"+ \frac{\left( 1 - x\right) \,x}{{\left( 2 - x \right) }^2}"
    r"- \frac{2\,{\left( 1 - x \right) }^2\,\log (1 - x)}"
    r"{{\left( 2 - x \right)}^3}\nn"
    r"&& + \frac{2\,\left( 1 - x\right) \,\log (1 - x)}{x^2} \Biggr],",
)
MRF_EQ17 = (
    r"\Gamma_{3\gamma}  &=&{2 \left(\pi^2-9\right) m \alpha^6 \over 9 \pi}."
)
MRF_EQ18 = (
    r"{2 m \alpha^6 \over 9 \pi} \left[ {5 x \over 3} + \mathcal{O}(x^2) "
    r"\right]"
)
MRF_PRINTED = ("] , (16)", "9π . (17)", "O(x2) ] , (18)")

# ------------------------------------------------------------- the symbols
g, eps, p_, ne, c, rE = sp.symbols("gamma epsilon p n_e c r_e", positive=True)
w = sp.Symbol("w", positive=True)
x, a_, T, m, k, hb, e0 = sp.symbols("x a T m k hbar e", positive=True)
al, Ry, vth, v = sp.symbols("alpha Ry v_th v", positive=True)
f = sp.Symbol("f", positive=True)
phi, gbar = sp.Function("phi"), sp.Function("gbar")
x0, y0, x1, y1 = sp.symbols("x_0 y_0 x_1 y_1", positive=True)
dt, a2, Fp, Fm, kr = sp.symbols("delta_t a_2 F_p F_m k_r", positive=True)
ncp, ncm = sp.symbols("n_cp n_cm", positive=True)
# XS has no sign, because a sign drops one of the roots of a quadratic.
XS = sp.Symbol("xs")

CONST = mojo_constants.read(
    ("K_BOLTZMANN_EV", "MEC2_EV", "ALPHA", "T_HI", "SIGMA_T", "C_LIGHT")
)


def rhs(tex):
    return latex.sides(tex)[1]


def lorentz():
    """A rational parametrization of gamma (verify.zero_numerator)."""
    return ann.lorentz(w)


# ------------------------------------------------------------ in flight
RATE_TOKENS = {r"\gamma": g, "r_e": rE, "n_e": ne, "c": c}


def readme_sigma():
    eq = L.display(r"\nu = n_ec\beta\sigma")
    return L.to_sympy(rhs(L.part(eq, r"\sigma =")), RATE_TOKENS)


@derivation("ga.rate")
def check_rate():
    """Dirac's cross section of the page is Svensson's eq. 6, with its
    misprint corrected on the annihilation page, at gamma_cm =
    [(gamma + 1)/2]^(1/2). Times c beta, it tends to pi r_e^2 c for slow
    positrons (his eq. 19a)."""
    eq = L.display(r"\nu = n_ec\beta\sigma")
    sigma = readme_sigma()
    v_ = 1 + w
    gcm = (v_ + 1 / v_) / 2
    lab = sigma.subs(g, lorentz())
    slow = sp.limit(
        (sigma * sp.sqrt(1 - 1 / g**2)).subs(g, 1 + w) / (sp.pi * rE**2), w, 0
    )
    return [
        Result(
            "the rate per positron is n_e c beta sigma",
            L.part(eq, r"\nu =") == r"\nu = n_ec\beta\sigma",
            L.part(eq, r"\nu ="),
        ),
        exact(
            "sigma is Svensson's corrected eq. 6 at gamma_cm = "
            "[(gamma + 1)/2]^(1/2)",
            lab - ann.page_sigma(gcm),
        ),
        Result(
            "c beta sigma tends to pi r_e^2 c (eq. 19a)",
            slow == 1,
            f"limit of beta sigma / (pi r_e^2): {slow}",
        ),
    ]


AA_TOKENS = {
    r"\varepsilon": eps,
    r"\gamma": g,
    "p": p_,
    "r_e": rE,
    "n_e": ne,
    "c": c,
}


def readme_q():
    eq = L.display(r"q_\mathrm{ann}(\varepsilon) = ")
    q = L.to_sympy(rhs(L.part(eq, r"q_\mathrm{ann}")), AA_TOKENS)
    lo, mid, hi = re_split_le(L.part(eq, r"\gamma + 1 - p"))
    assert mid == r"2\varepsilon", mid
    return q, L.to_sympy(lo, AA_TOKENS) / 2, L.to_sympy(hi, AA_TOKENS) / 2


def re_split_le(tex):
    return [s.strip() for s in re.split(r"\\le(?![A-Za-z])", tex)]


def aa_eq19():
    """The transcription of eq. 19, in the page's symbols."""
    s = g + 1 - eps
    return (
        sp.pi
        * rE**2
        * c
        * ne
        / (g * p_)
        * ((eps / s + s / eps) + 2 * (1 / eps + 1 / s) - (1 / eps + 1 / s) ** 2)
    )


@derivation("ga.aa19")
def check_aa19():
    """The page's spectrum is eq. 19 of Aharonian & Atoyan, and its range is
    their eq. 20. Over n_e, both are Svensson's eq. 41 and its range, with
    his k for epsilon and gamma_r for gamma."""
    q, lo, hi = readme_q()
    sv, sv_lo, sv_hi = ann.readme_eq41()
    gam = lorentz()
    mom = sp.sqrt(gam**2 - 1)
    to_sv = {eps: ann.k, g: gam, p_: mom, rE: ann.re, c: ann.c}
    sv_g = {ann.g: gam}
    return [
        in_source("eq. 19 in the TeX source", AA, *AA_EQ19),
        in_source("eq. 20 in the TeX source", AA, AA_EQ20),
        in_pdf("the numbers of eqs. 19 and 20", AA_PDF, AA_PAGE, *AA_PRINTED),
        exact("the page's spectrum is eq. 19", q - aa_eq19()),
        exact(
            "eq. 19 over n_e is Svensson's eq. 41",
            (q / ne).subs(to_sv) - sv.subs(sv_g),
        ),
        exact(
            "the lower ends of the ranges",
            lo.subs(to_sv) - sv_lo.subs(sv_g),
        ),
        exact(
            "the upper ends of the ranges",
            hi.subs(to_sv) - sv_hi.subs(sv_g),
        ),
    ]


def primitive(f):
    """The logarithms of the antiderivative get positive arguments on the
    range of eq. 20. The check differentiates the antiderivative."""
    F = sp.integrate(sp.apart(sp.together(f), eps), eps)
    probe = {g: 3, p_: 2 * sp.sqrt(2), eps: 2}
    return F.replace(
        lambda a: isinstance(a, sp.log),
        lambda a: sp.log(-a.args[0]) if a.args[0].subs(probe) < 0 else a,
    )


@derivation("ga.counts")
def check_counts():
    """The integral of eq. 19 over its range is twice the rate nu of the page,
    and the integral of epsilon times eq. 19 is gamma + 1 times nu."""
    q, lo, hi = readme_q()
    F_number, F_energy = primitive(q), primitive(eps * q)
    gam = lorentz()
    mom = sp.sqrt(gam**2 - 1)
    nu = ne * c * (mom / gam) * readme_sigma().subs(g, gam)
    on = {g: gam, p_: mom}
    number = (F_number.subs(eps, hi) - F_number.subs(eps, lo)).subs(on)
    energy = (F_energy.subs(eps, hi) - F_energy.subs(eps, lo)).subs(on)
    page = L.display(r"\int q_\mathrm{ann}\thinspace d\varepsilon = 2\nu")
    return [
        Result(
            "the page's integrals",
            [rhs(s) for s in latex.parts(page)]
            == [r"2\nu", r"(\gamma + 1)\thinspace\nu"],
            page,
        ),
        exact("the antiderivative of the number", sp.diff(F_number, eps) - q),
        exact(
            "the antiderivative of the energy",
            sp.diff(F_energy, eps) - eps * q,
        ),
        exact("two photons per annihilation", number - 2 * nu),
        exact("with the energy gamma + 1", energy - (gam + 1) * nu),
    ]


# ------------------------------------------------------------- at rest
def readme_j(display_pin, start):
    eq = L.display(display_pin)
    tex = rhs(L.part(eq, start))
    pre, rest = tex.split(r"\int_0^\infty")
    integrand = rest.split(r"\thinspace dx")[0]
    tokens = {"a": a_, "x": x}
    return L.to_sympy(pre, tokens), L.to_sympy(integrand, tokens)


def readme_a(display_pin, start, tokens):
    eq = L.display(display_pin)
    return L.to_sympy(rhs(L.part(eq, start)), tokens)


def j_value(a, corrected=True):
    with mp.workdps(30):
        tail = (lambda t: mp.exp(-(t**2))) if corrected else mp.exp
        return (
            4
            * a
            / mp.sqrt(mp.pi)
            * mp.quad(
                lambda t: t * tail(t) / -mp.expm1(-a / t),
                [0, 0.25, 0.5, 1, 2, 4, 8, mp.inf],
            )
        )


def page_a(tokens):
    eq = L.display(r"\langle\sigma v\rangle_\mathrm{da} = \pi r_e^2cJ(a)")
    return L.to_sympy(latex.sides(L.part(eq, "a ="))[2], tokens)


def a_value(T_):
    with mp.workdps(30):
        kb, mec2, alpha = (
            mp.mpf(str(sp.N(CONST[n], 30)))
            for n in ("K_BOLTZMANN_EV", "MEC2_EV", "ALPHA")
        )
        form = page_a({r"\alpha": al, "mc^2": m, "k_B": k, "T": T})
        return sp.lambdify((al, m, k, T), form, "mpmath")(
            alpha, mec2, kb, mp.mpf(T_)
        )


@derivation("ga.vdl51")
def check_vdl51():
    """The page prints eq. 5.1 of von der Linden et al. and the J(a) and a of
    the sentence after it as the source does: with e^-x in the integrand."""
    pre, integrand = readme_j(r"\Gamma_d = \pi r_0^2cn_eJ(a)", "J(a) =")
    a_page = readme_a(
        r"\Gamma_d = \pi r_0^2cn_eJ(a)",
        "a =",
        {"Ry": Ry, "k_B": k, "T": T},
    )
    return [
        in_source(
            "eq. 5.1, J and a in the TeX source", VDL, VDL_EQ51, VDL_J, VDL_A
        ),
        *[
            in_pdf(f"the printed numbers on p. {pg}", VDL_PDF, pg, *snippets)
            for pg, snippets in VDL_PRINTED.items()
        ],
        exact("the page's prefactor of J", pre - 4 * a_ / sp.sqrt(sp.pi)),
        exact(
            "the page's integrand of J, as printed",
            integrand - x * sp.exp(-x) / (1 - sp.exp(-a_ / x)),
        ),
        exact("the page's a", a_page - sp.sqrt(2 * sp.pi**2 * Ry / (k * T))),
    ]


@derivation("ga.sommerfeld")
def check_sommerfeld():
    """The mean of the Sommerfeld factor 2 pi eta / (1 - exp(-2 pi eta)),
    eta = alpha c / v, over the distribution of Maxwell of the relative
    speed v = x v_th is the page's J with e^(-x^2), with the page's a. The
    printed e^-x gives J(0) = 8 / sqrt(pi) instead of 1. The page's a is that
    of von der Linden et al."""
    pre, integrand = readme_j(
        r"\langle\sigma v\rangle_\mathrm{da} = \pi r_e^2cJ(a)", "J(a) ="
    )
    a_page = readme_a(
        r"\langle\sigma v\rangle_\mathrm{da} = \pi r_e^2cJ(a)",
        "a =",
        {r"\alpha": al, "c": c, r"v_\mathrm{th}": vth},
    )
    a_last = page_a({r"\alpha": al, "mc^2": m * c**2, "k_B": k, "T": T})
    maxwell = L.display(r"\frac{dP}{dx} = \frac{4}{\sqrt{\pi}}x^2e^{-x^2}")
    weight = L.to_sympy(rhs(maxwell), {"x": x})
    two_pi_eta = 2 * sp.pi * al * c / (x * vth)
    s_factor = two_pi_eta / (1 - sp.exp(-two_pi_eta))
    thermal = sp.sqrt(4 * k * T / m)
    ryd = al**2 * m * c**2 / 2
    printed = 4 * a_ / sp.sqrt(sp.pi) * x * sp.exp(-x) / (1 - sp.exp(-a_ / x))
    small = sp.integrate(sp.limit(pre * integrand, a_, 0), (x, 0, sp.oo))
    small_printed = sp.integrate(sp.limit(printed, a_, 0), (x, 0, sp.oo))
    large = sp.integrate(
        sp.limit(pre * integrand / a_, a_, sp.oo), (x, 0, sp.oo)
    )
    quoted = L.line("With $e^{-x}$, it tends to")
    four51 = re.search(r"\$8/\\sqrt\{\\pi\}\$ = ([\d.]+)\.", quoted).group(1)
    at_1e4 = L.line("At $T = 10^4$ K, $a$")
    a_quoted, j_quoted = re.search(
        r"\$a\$ = ([\d.]+) and \$J\$ = ([\d.]+)\.", at_1e4
    ).groups()
    a_1e4 = a_value(10**4)
    j_1e4 = j_value(a_1e4)
    return [
        exact(
            "the distribution of the relative speed is normalised",
            sp.integrate(weight, (x, 0, sp.oo)) - 1,
        ),
        exact(
            "the mean of the Sommerfeld factor is the page's J",
            weight * s_factor - (pre * integrand).subs(a_, a_page),
        ),
        exact(
            "the page's a is 2 pi alpha c / v_th = pi alpha (mc^2/k_B T)^1/2",
            (a_page - a_last).subs(vth, thermal),
        ),
        exact(
            "and equals the a of von der Linden et al.",
            a_last - sp.sqrt(2 * sp.pi**2 * Ry / (k * T)).subs(Ry, ryd),
        ),
        exact("the corrected J tends to 1 for a -> 0", small - 1),
        exact_fails("the printed J does not", small_printed - 1),
        Result(
            "the printed J tends to 8/sqrt(pi) as the page says",
            small_printed == 8 / sp.sqrt(sp.pi)
            and rounds_to(
                sp.Rational(str(sp.N(8 / sp.sqrt(sp.pi), 30))), four51
            ),
            f"{small_printed} = {float(small_printed):.4f} (the page: {four51})",
        ),
        exact(
            "J / a tends to 2/sqrt(pi) for a -> oo", large - 2 / sp.sqrt(sp.pi)
        ),
        Result(
            "a and J at 1e4 K with the code's constants",
            rounds_to(sp.Rational(mp.nstr(a_1e4, 20)), a_quoted)
            and rounds_to(sp.Rational(mp.nstr(j_1e4, 20)), j_quoted),
            f"a = {mp.nstr(a_1e4, 5)}, J = {mp.nstr(j_1e4, 5)}",
        ),
    ]


def EQ53(T_, m_):
    """Eq. 5.3 of von der Linden et al. for the electron mass m_, with the
    Rydberg energy of that mass."""
    ryd = m_ * e0**4 / (2 * hb**2)
    arg = ryd / (2 * k * T_)
    return (
        256
        * sp.Integer(3) ** sp.Rational(-3, 2)
        * al**3
        * sp.pi
        * (hb**2 / (m_ * e0**2)) ** 2
        * sp.sqrt(4 * k * T_ / (sp.pi * m_))
        * arg
        * phi(arg)
        * gbar(arg)
    )


def readme_eq53():
    tokens = {
        r"\alpha": al,
        r"\hbar": hb,
        "m_e": m,
        "e": e0,
        "k_B": k,
        "T": T,
    }
    ryd = L.to_sympy(rhs(L.inline(r"Ry = m_ee^4/(2\hbar^2)")), tokens)
    return L.to_sympy(
        rhs(L.display(r"\alpha_\mathrm{Ps} = 256\cdot 3^{-3/2}")),
        {**tokens, "Ry": ryd},
        funcs={r"\phi": phi, r"\bar{g}": gbar},
    )


@derivation("ga.vdl53")
def check_vdl53():
    """The page's coefficient is eq. 5.3 of von der Linden et al., and the
    page's Ry is the Rydberg energy alpha^2 m_e c^2/2 of this page. The text
    of the PDF holds the number of eq. 5.3 and parts of the formula."""
    rydberg = L.to_sympy(
        rhs(L.inline(r"Ry = \alpha^2mc^2/2")), {r"\alpha": al, "mc^2": m * c**2}
    )
    return [
        in_source(
            "eqs. 5.2 and 5.3 in the TeX source", VDL, VDL_EQ52, VDL_EQ53
        ),
        in_pdf_order(
            "the start and the number of eq. 5.3 on p. 19",
            VDL_PDF,
            19,
            *VDL_PRINTED_53,
        ),
        exact("the page's eq. 5.3 is the source's", readme_eq53() - EQ53(T, m)),
        exact(
            "m_e e^4/(2 hbar^2) is alpha^2 m_e c^2/2 with alpha = e^2/(hbar c)",
            rydberg.subs(al, e0**2 / (hb * c)) - m * e0**4 / (2 * hb**2),
        ),
    ]


@derivation("ga.scaling")
def check_scaling():
    """Eq. 5.3 is eq. 5.2's hydrogenic coefficient with m_e/2 for m_e. So the
    coefficient of hydrogen is eq. 5.3 with 2 m_e for m_e. With 2 m_e for m_e
    and 2T for T, eq. 5.3 is a quarter of itself, for any phi and g."""
    eq53 = readme_eq53()
    scaled = L.display(
        r"\alpha_\mathrm{Ps}(T) = 4\thinspace\alpha_\mathrm{H}(2T)"
    )
    hydrogen = eq53.subs(m, 2 * m)
    page = L.to_sympy(
        rhs(latex.parts(scaled)[0]),
        {"T": T},
        funcs={r"\alpha_\mathrm{H}": sp.Lambda(T, hydrogen)},
    )
    return [
        exact(
            "eq. 5.3 at (T, m_e) is 4 times eq. 5.3 at (2T, 2 m_e)",
            eq53 - page,
        ),
    ]


def hg_fit(lam):
    c0, e1, l0, e2, e3 = (mp.mpf(s) for s in HG_CONSTANTS)
    return c0 * lam**e1 / (1 + (lam / l0) ** e2) ** e3


@derivation("ga.hg")
def check_hg():
    """The page's fit is the case A coefficient of Hui & Gnedin, with their
    lambda and T_HI. At 2T, their lambda is T_HI / T."""
    eq = L.display(r"\alpha_\mathrm{H} = 1.269\times 10^{-13}")
    fit = rhs(L.part(eq, r"\alpha_\mathrm{H}"))
    numbers = re.findall(r"\d+\.\d+", fit)
    lam = L.to_sympy(
        rhs(L.part(eq, r"\lambda =")), {"T": T, r"T_\mathrm{HI}": a_}
    )
    t_hi = CONST["T_HI"]
    return [
        in_source(
            "the fit, lambda and T_HI in the TeX source",
            HG,
            HG_FIT,
            HG_LAMBDA,
            HG_THRESHOLD,
            HG_RANGE,
        ),
        in_pdf(
            "the fit and its range on p. 28",
            HG_PDF,
            28,
            "rate to 2% from 3 K to 109 K",
            "1.269 × 10−13 cm3 sec−1 λ1.503 H i (1.0 + (λH i/0.522)0.470)1.923",
        ),
        Result(
            "the page's numbers are those of the fit",
            numbers == ["1.269", "1.503", "0.522", "0.470", "1.923"],
            ", ".join(numbers),
        ),
        exact("lambda = 2 T_HI / T", lam - 2 * a_ / T),
        Result(
            "T_HI of the page and of constants.mojo is 157807 K",
            t_hi == 157807 and "157807" in L.part(eq, r"T_\mathrm{HI} ="),
            f"T_HI = {t_hi}",
        ),
        exact(
            "at 2T, the page's lambda = T_HI / T",
            lam.subs(T, 2 * T)
            - L.to_sympy(
                rhs(L.inline(r"\lambda = T_\mathrm{HI}/T")),
                {"T": T, r"T_\mathrm{HI}": a_},
            ),
        ),
    ]


def rates(T_):
    """The unit tests use the page's alpha_Ps = 4 alpha_H(2T) and
    <sigma v>_da [cm^3/s] with the code's constants."""
    with mp.workdps(30):
        T_ = mp.mpf(T_)
        sigma_t, c_light, t_hi = (
            mp.mpf(str(sp.N(CONST[n], 30)))
            for n in ("SIGMA_T", "C_LIGHT", "T_HI")
        )
        a_ps = 4 * hg_fit(t_hi / T_)
        a_da = 3 * sigma_t / 8 * c_light * j_value(a_value(T_))
        return a_ps, a_da


def page_temperature(cell):
    """The page prints a power of ten as $10^4$."""
    m_ = re.fullmatch(r"\$10\^(\d+)\$", cell)
    return 10 ** int(m_.group(1)) if m_ else int(cell)


@derivation("ga.shares")
def check_shares():
    """The table of the page holds the two rates and f with the code's
    constants. The two rates are equal at the temperature that the page
    gives, near the 59 eV of von der Linden et al."""
    rows = L.table(r"| $T$ (K) | $\alpha_\mathrm{Ps}$ (cm³ s⁻¹) |")
    out = []
    for cells in rows:
        T_ = page_temperature(cells[0])
        a_ps, a_da = rates(T_)
        share = a_ps / (a_ps + a_da)
        out.append(
            Result(
                f"the row of {cells[0]} K",
                all(
                    rounds_to(sp.Rational(mp.nstr(val, 20)), cell)
                    for val, cell in zip((a_ps, a_da, share), cells[1:])
                ),
                f"{mp.nstr(a_ps, 5)}, {mp.nstr(a_da, 5)}, {mp.nstr(share, 5)}",
            )
        )
    with mp.workdps(30):
        lt = mp.findroot(
            lambda u: mp.log(rates(mp.e**u)[0] / rates(mp.e**u)[1]),
            mp.log(7e5),
        )
        t_eq = mp.e**lt
        kt = t_eq * mp.mpf(str(sp.N(CONST["K_BOLTZMANN_EV"], 30)))
    line = L.line("The two rates are equal at")
    t_text, e_text = re.search(
        r"at \$T\$ = (\$[^$]+\$) K, where \$k_\{B\}T\$ = ([\d.]+) eV", line
    ).groups()
    return [
        *out,
        Result(
            "the two rates are equal at the page's temperature",
            rounds_to(sp.Rational(mp.nstr(t_eq, 20)), t_text)
            and rounds_to(sp.Rational(mp.nstr(kt, 20)), e_text),
            f"{mp.nstr(t_eq, 4)} K, {mp.nstr(kt, 4)} eV",
        ),
        in_source("von der Linden et al.'s 59 eV", VDL, VDL_59),
    ]


@derivation("ga.photons")
def check_photons():
    """Of the positronium, 1/4 is para (two photons of the energy 1) and 3/4
    is ortho (three photons with the energy 2). The share 1 - f annihilates
    directly into two photons of the energy 1."""
    line_eq = L.display(r"N_\mathrm{line} = 2(1 - f) + \frac{2f}{4}")
    tokens = {"f": f}
    line_sides = [
        L.to_sympy(s, tokens)
        for s in latex.sides(L.part(line_eq, r"N_\mathrm{line}"))[1:]
    ]
    cont_sides = [
        L.to_sympy(s, tokens)
        for s in latex.sides(L.part(line_eq, r"N_\mathrm{cont}"))[1:]
    ]
    direct, para, ortho = 1 - f, f / 4, 3 * f / 4
    return [
        *[
            exact("the photons in the line", s - (2 * direct + 2 * para))
            for s in line_sides
        ],
        *[
            exact("the photons of ortho-positronium", s - 3 * ortho)
            for s in cont_sides
        ],
        exact(
            "all photons carry the energy 2",
            line_sides[-1] * 1 + ortho * 2 - 2,
        ),
    ]


MRF_TOKENS = {"x": x, "m": m, r"\alpha": al}


def mrf_bracket():
    """The bracket of eq. 16 (their labels 3.13), transcribed."""
    y_, t_ = 1 - x, 2 - x
    return (
        t_ / x
        + y_ * x / t_**2
        - 2 * y_**2 * sp.log(1 - x) / t_**3
        + 2 * y_ * sp.log(1 - x) / x**2
    )


def readme_mrf():
    eq = L.display(r"\frac{d\Gamma_{3\gamma}}{dx} = \frac{4m\alpha^6}{9\pi}")
    spectrum = L.to_sympy(
        rhs(L.part(eq, r"\frac{d\Gamma_{3\gamma}}{dx}")), MRF_TOKENS
    )
    rate = L.to_sympy(rhs(L.part(eq, r"\Gamma_{3\gamma} =")), MRF_TOKENS)
    return spectrum, rate


@derivation("ga.mrf16")
def check_mrf16():
    """The page's spectrum and rate are eqs. 16 and 17 of Manohar &
    Ruiz-Femenia (their labels 3.13 and 1.23)."""
    spectrum, rate = readme_mrf()
    return [
        in_source("eqs. 16 and 17 in the TeX source", MRF, *MRF_EQ16, MRF_EQ17),
        in_pdf("the printed numbers of eqs. 16-18", MRF_PDF, 3, *MRF_PRINTED),
        exact(
            "the page's eq. 16",
            spectrum - 4 * m * al**6 / (9 * sp.pi) * mrf_bracket(),
        ),
        exact(
            "the page's eq. 17",
            rate - 2 * (sp.pi**2 - 9) * m * al**6 / (9 * sp.pi),
        ),
    ]


def bracket_series(n):
    """x^2 times the bracket of eq. 16 is a power series in x: (2 - x) x +
    (1 - x) x^3/(2 - x)^2 - 2 (1 - x)^2 x^2 L/(2 - x)^3 + 2 (1 - x) L, with
    L = ln(1 - x)."""
    size = n + 3

    def mul(u, v):
        out = [Fraction(0)] * size
        for i, ui in enumerate(u):
            if ui:
                for j in range(size - i):
                    out[i + j] += ui * v[j]
        return out

    def poly(*cs):
        return [Fraction(c_) for c_ in cs] + [Fraction(0)] * (size - len(cs))

    inv = [Fraction(1, 2 ** (k + 1)) for k in range(size)]
    inv2 = mul(inv, inv)
    log1m = [Fraction(0)] + [Fraction(-1, k) for k in range(1, size)]
    y_ = poly(1, -1)
    terms = (
        mul(poly(2, -1), poly(0, 1)),
        mul(mul(y_, poly(0, 0, 0, 1)), inv2),
        [
            -2 * c_
            for c_ in mul(
                mul(mul(y_, y_), poly(0, 0, 1)), mul(log1m, mul(inv2, inv))
            )
        ],
        [2 * c_ for c_ in mul(y_, log1m)],
    )
    total = [sum(t_[k] for t_ in terms) for k in range(size)]
    if any(total[:3]):
        raise ValueError(f"the bracket has terms below x: {total[:3]}")
    return [sp.Rational(c_.numerator, c_.denominator) for c_ in total[3:]]


def ore_value(xv, coeffs):
    """Below 0.05 the terms of the bracket cancel, so the function takes the
    Taylor series of the bracket there."""
    pref = 6 / (mp.pi**2 - 9)
    if xv < mp.mpf("0.05"):
        return pref * sum(c_ * xv ** (n_ + 1) for n_, c_ in enumerate(coeffs))
    y_, t_ = 1 - xv, 2 - xv
    ly = mp.log1p(-xv) if xv < 1 else 0
    return pref * (
        t_ / xv + y_ * xv / t_**2 - 2 * y_**2 * ly / t_**3 + 2 * y_ * ly / xv**2
    )


@derivation("ga.ore")
def check_ore():
    """Three times eq. 16 over eq. 17 has the prefactor 6/(pi^2 - 9). It
    holds three photons with the energy 2. Its bracket starts as 5x/6, which
    is eq. 18. The Taylor series of the bracket to the page's x^11 holds it
    below the page's x = 0.05 to 2e-16."""
    spectrum, rate = readme_mrf()
    pref = sp.simplify(3 * spectrum / rate / mrf_bracket())
    # 40 terms hold the bracket below 0.05 to 1e-52 for the integrals.
    exact_coeffs = bracket_series(40)
    points = [0, "0.05", "0.5", "0.9", "0.99", 1]
    with mp.workdps(60):
        coeffs = [mp.mpf(c_.p) / c_.q for c_ in exact_coeffs]
        number = mp.quad(lambda t: ore_value(t, coeffs), points) - 3
        energy = mp.quad(lambda t: t * ore_value(t, coeffs), points) - 2
        low = mp.quad(lambda t: ore_value(t, coeffs), [0, "1e-4"]) / 3
        # Directly below 0.05, ore_value takes the series. At 0.05, it takes
        # the closed form.
        at = mp.mpf("0.05")
        closed = ore_value(at, coeffs)
        joint = ore_value(at * (1 - mp.mpf(10) ** -50), coeffs) / closed - 1
        kept = sum(c_ * at ** (n_ + 1) for n_, c_ in enumerate(coeffs[:11]))
        left = abs(1 - kept * 6 / (mp.pi**2 - 9) / closed)
    taylor = L.line("the Taylor series of the bracket to")
    eq18 = sp.Rational(2, 9) * sp.Rational(5, 3) / sp.Rational(4, 9)
    return [
        exact(
            "3 dGamma/dx / Gamma has the prefactor 6/(pi^2 - 9)",
            pref - 6 / (sp.pi**2 - 9),
        ),
        Result(
            "the page names this prefactor",
            "$6/(\\pi^2 - 9)$" in L.line("The prefactor of the bracket in"),
            "6/(pi^2 - 9)",
        ),
        Result(
            "the photons of one decay",
            abs(number) < mp.mpf(10) ** -40,
            f"the integral - 3 = {mp.nstr(number, 3)}",
        ),
        Result(
            "their energy",
            abs(energy) < mp.mpf(10) ** -40,
            f"the integral - 2 = {mp.nstr(energy, 3)}",
        ),
        exact(
            "the bracket starts as 5x/6, which is eq. 18",
            exact_coeffs[0] - eq18,
        ),
        in_source("eq. 18 in the TeX source", MRF, MRF_EQ18),
        Result(
            "the page takes the series to x^11 below 0.05",
            "Below $x$ = 0.05, the terms of the bracket cancel" in taylor
            and "the Taylor series of the bracket to $x^{11}$" in taylor,
            "the limits of the two results below",
        ),
        Result(
            "the series and the closed form agree at 0.05",
            abs(joint) < mp.mpf(10) ** -45,
            mp.nstr(joint, 3),
        ),
        Result(
            "at 0.05, the terms after x^11 are below 2e-16 of the bracket",
            left < mp.mpf("2e-16"),
            mp.nstr(left, 3),
        ),
        Result(
            "the photons below 1e-4 are less than 1e-8 of all",
            low < mp.mpf("1e-8"),
            mp.nstr(low, 3),
        ),
    ]


# ----------------------------------------------------- the cold particles
lp, lm, Sp, Sm = sp.symbols("l_p l_m S_p S_m", positive=True)
taup, taum, tau = sp.symbols("tau_p tau_m tau", positive=True)
s_, z, b_, R_, N0 = sp.symbols("s z b R N_0", positive=True)
xbar, Xs, Ys, cp, cm = sp.symbols("xbar X Y c_p c_m", positive=True)
beta = sp.Symbol("beta", real=True)
u = sp.Symbol("u", positive=True)
Lp, Lm = sp.Function("L_p"), sp.Function("L_m")
ODE_TOKENS = {
    "F^+": Fp,
    "F^-": Fm,
    "l_+": lp,
    "l_-": lm,
    "k": kr,
    "n_c^+": ncp,
    "n_c^-": ncm,
    "S^+": Sp,
    "S^-": Sm,
}
STEP_TOKENS = {
    "x_0": x0,
    "y_0": y0,
    "x_1": x1,
    "y_1": y1,
    r"\tau_+": taup,
    r"\tau_-": taum,
    "F^+": Fp,
    "F^-": Fm,
    r"\delta t": dt,
    "k": kr,
    r"\bar x": xbar,
    "n_e": ne,
    "c_+": cp,
    "c_-": cm,
    "X": Xs,
    "Y": Ys,
    "u": u,
    r"\beta": beta,
}


def cold_funcs():
    g_tau = L.to_sympy(
        rhs(L.inline(r"g(\tau) = (1 - e^{-\tau})/\tau")), {r"\tau": tau}
    )
    gf = sp.Lambda(tau, g_tau)
    eq = L.display(r"\bar x = x_0g(\tau_+)")
    h_tau = L.to_sympy(
        rhs(L.part(eq, r"h(\tau) =")), {r"\tau": tau}, funcs={"g": gf}
    )
    return {"g": gf, "h": sp.Lambda(tau, h_tau), "L_+": Lp, "L_-": Lm}


def cold(tex, funcs=None):
    return L.to_sympy(tex, STEP_TOKENS, funcs=funcs or cold_funcs())


def page_taus():
    tex = L.inline(r"\tau_\pm = l_\pm\delta t")
    tok = {"l_+": lp, "l_-": lm, r"\delta t": dt}
    return {
        taup: L.to_sympy(rhs(latex.instantiate(tex, 1)), tok),
        taum: L.to_sympy(rhs(latex.instantiate(tex, -1)), tok),
    }


def readme_ode():
    eq = L.display(r"\frac{dn_c^+}{dt} = F^+ - l_+n_c^+")
    return [
        L.to_sympy(rhs(L.part(eq, start)), ODE_TOKENS)
        for start in (r"\frac{dn_c^+}{dt}", r"\frac{dn_c^-}{dt}")
    ]


def readme_step(funcs):
    eq = L.display(r"x_1 = x_0e^{-\tau_+} + g(\tau_+)")
    return [cold(rhs(L.part(eq, start)), funcs) for start in ("x_1 =", "y_1 =")]


def held_solution(rate, n_c, start, S, loss):
    nf = sp.Function("n")
    held = rate.subs(ncp * ncm, x1 * y1).subs(S, loss / dt).subs(n_c, nf(s_))
    sol = sp.dsolve(sp.Eq(nf(s_).diff(s_), held), nf(s_), ics={nf(0): start})
    return sol.rhs


@derivation("ga.grid")
def check_grid():
    """In a bin that only annihilates, a step makes Gamma dt /
    (1 - e^(-Gamma dt)) times the photons of the positrons that the solver
    removes. The annihilation time is at least 1 / (pi r_e^2 c n_e), because
    c beta sigma falls from pi r_e^2 c at rest. The docstring of
    gas_annihilation.mojo gives both (Limits)."""
    eq = L.display(r"\Gamma_i = n_eR_i")
    excess, bound = mojo_constants.in_docstring(
        "physics/electron_positron/gas_annihilation.mojo",
        r"So the step makes (.+?) times the photons of the positrons that it "
        r"removes\. The annihilation time 1 / Gamma is at least "
        r"1 / \(pi r_e\^2 c n_e\), which is (\S+) s divided by n_e in cm\^-3\.",
    )
    G_ = sp.Symbol("Gamma", positive=True)
    nf = sp.Function("n")
    kept = sp.dsolve(
        sp.Eq(nf(s_).diff(s_), -G_ * nf(s_)), nf(s_), ics={nf(0): N0}
    ).rhs.subs(s_, dt)
    counted = G_ * N0 * dt
    ratio = L.plain(excess, {"Gamma": G_, "dt": dt, "e": sp.E})
    sigma = readme_sigma()
    bv = sp.Symbol("beta_v", positive=True)
    slow = sp.series(
        (bv * sigma / (sp.pi * rE**2)).subs(g, 1 / sp.sqrt(1 - bv**2)),
        bv,
        0,
        6,
    ).removeO()
    f_rate = sp.lambdify(
        g, sp.sqrt(1 - 1 / g**2) * sigma / (sp.pi * rE**2), "mpmath"
    )
    with mp.workdps(40):
        gams = [1 + mp.mpf(10) ** -k for k in range(6, 0, -1)]
        gams += [mp.e ** (mp.mpf(i) / 10) for i in range(1, 200)]
        vals = [f_rate(gv) for gv in gams]
    falls = all(b <= a for a, b in itertools.pairwise(vals)) and vals[0] < 1
    sigma_t = CONST["SIGMA_T"]
    c_light = CONST["C_LIGHT"]
    time = 8 / (3 * sigma_t * c_light)
    return [
        Result(
            "the page's sink and source",
            latex.parts(eq)
            == [r"\Gamma_i = n_eR_i", r"\dot n_l = n_e\sum_iN_i^+R_iK_{il}"],
            eq,
        ),
        exact(
            "a step makes Gamma dt / (1 - e^(-Gamma dt)) times the photons of "
            "the positrons that it removes",
            ratio - counted / (N0 - kept),
        ),
        exact(
            "c beta sigma / (pi r_e^2 c) = 1 - 3 beta^4/20 + ... at rest",
            slow - (1 - sp.Rational(3, 20) * bv**4),
        ),
        Result(
            "c beta sigma falls with gamma from pi r_e^2 c, so the "
            "annihilation time is at least 1/(pi r_e^2 c n_e), the number of "
            "the docstring",
            falls and rounds_to(time, bound),
            f"8/(3 sigma_T c) = {sp.N(time, 4)} s cm^-3; c beta sigma/(pi "
            f"r_e^2 c) from {mp.nstr(vals[0], 12)} down to "
            f"{mp.nstr(vals[-1], 3)}",
        ),
    ]


@derivation("ga.losses")
def check_losses():
    """The solver's sink takes the share R zh / r of the loss L of a grid bin
    to the cold partners at their guess zh: C = b zh, with b = R L / r. At
    the partner density z, the bin keeps N' and the partners take
    D = N + C - N'. Below the guess, N' is one cell of backward Euler with
    the annihilations alone, from N + C. Above the guess, N' is one cell with
    all the losses, from N + L. Both give N' = N and D = C at zh. D(0) = 0, D
    rises and is concave on both sides, and at zh the slope above is
    (N + C)/(N + L) times that below. Above, beta is at most R/(r - R zh), so
    N'/N is at least the ratio r/(r + R(z - zh)) of the steady states. The
    grid loses C and N - N', together D. The series u - u^2 + u^3 of
    u/(1 + u) has the relative error u^3, at most 1e-18 where u <= 1e-6. So D
    is a sum of shares u/(1 + u), and the three sums of the series give it."""
    eq = L.display(r"L_\pm(z) = \Delta\sum_iD_i^\mp(z)")
    beq = L.display(r"\beta_i = \frac{b_i}{N_i}\quad")
    N_, C_, O_, Li, r_, zh, Np = sp.symbols(
        "N C O L_i r zhat Nprime", positive=True
    )
    bt, ci = sp.symbols("beta_i c_i", positive=True)
    tok = {
        "c_i": ci,
        "u": u,
        "N_i": N_,
        "C_i": C_,
        "O_i": O_,
        "L_i": Li,
        "b_i": b_,
        "R_i": R_,
        "r_i": r_,
        r"\hat z": zh,
        "z": z,
        r"N_i^\prime(z)": Np,
        r"\beta_i": bt,
    }

    def page(tex):
        return L.to_sympy(tex, tok)

    D_page = page(rhs(L.part(eq, "D_i(z) =")))
    keep_page = page(rhs(L.part(eq, r"N_i^\prime(z) =")))
    beta_parts = latex.parts(beq)
    conds = [p.split(r"\quad")[1].strip() for p in beta_parts]
    lo_beta, hi_beta = (page(rhs(p.split(r"\quad")[0])) for p in beta_parts)
    C_page = page(rhs(L.inline(r"C_i = b_i\hat z")))
    b_page = page(rhs(L.inline(r"b_i = R_iL_i/r_i")))
    O_page = page(rhs(L.inline(r"O_i = L_i - C_i")))

    def model(expr):
        return expr.subs(O_, O_page).subs(C_, C_page).subs(b_, b_page)

    keeps = {
        "lo": keep_page.subs(bt, lo_beta),
        "hi": keep_page.subs(bt, hi_beta),
    }
    D = {side: D_page.subs(Np, keeps[side]) for side in keeps}
    betas = {"lo": lo_beta, "hi": hi_beta}
    slope = {side: sp.diff(D[side], z) for side in D}
    curve = {side: sp.diff(D[side], z, 2) for side in D}
    ratio = page(L.inline(r"\left(N_i + C_i\right)/(N_i + L_i)"))
    bound = page(L.inline(r"R_i/(r_i - R_i\hat z)"))
    steady = page(L.inline(r"r_i/(r_i + R_i(z - \hat z))"))
    # The code takes D and N'/N in these forms.
    share_lo = page(rhs(L.inline(r"D_i = (N_i + C_i)\thinspace u/(1 + u)")))
    share_hi = page(
        rhs(L.inline(r"D_i = c_i + N_i(1 + \beta_i\hat z)\thinspace u/(1 + u)"))
    ).subs(ci, page(rhs(L.inline(r"c_i = C_iO_i/(N_i + O_i)"))))
    keep_form = page(L.inline(r"(1/\beta_i + \hat z)/(1/\beta_i + z)"))
    taken = u / (1 + u)
    series = L.to_sympy(L.inline(r"u - u^2 + u^3"), {"u": u})
    error_line = L.line("These bins take the series $u - u^2 + u^3$")
    error = re.search(
        r"Its relative error is \$u\^3\$, at most \$10\^\{(-\d+)\}\$",
        error_line,
    )
    limit = re.search(
        r"Some bins have \$u\$ of at most \$10\^\{(-\d+)\}\$", error_line
    )
    return [
        Result(
            "the page's losses, the bin's terms and its two cells",
            latex.parts(eq)
            == [
                r"L_\pm(z) = \Delta\sum_iD_i^\mp(z)",
                r"D_i(z) = N_i + C_i - N_i^\prime(z)",
                (
                    r"N_i^\prime(z) = N_i\thinspace\frac{1 + \beta_i\hat z}"
                    r"{1 + \beta_i z}"
                ),
            ]
            and conds == [r"(z \le \hat z)", r"(z \gt \hat z)"],
            f"{len(latex.parts(eq))} relations; beta for {', '.join(conds)}",
        ),
        exact(
            "the partners take the share R zh / r of the loss of the bin",
            model(C_) - Li * R_ * zh / r_,
        ),
        exact(
            "below the guess: at zh the bin keeps N",
            model(keeps["lo"].subs(z, zh)) - N_,
        ),
        exact(
            "below the guess: at zh the partners take C",
            model(D["lo"].subs(z, zh) - C_),
        ),
        exact(
            "above the guess: at zh the bin keeps N",
            model(keeps["hi"].subs(z, zh)) - N_,
        ),
        exact(
            "above the guess: at zh the partners take C",
            model(D["hi"].subs(z, zh) - C_),
        ),
        exact(
            "without partners the bin keeps N + C, and D(0) = 0",
            model(D["lo"].subs(z, 0)),
        ),
        exact(
            "below the guess, N' is backward Euler with the annihilations "
            "alone: (N + C)/(1 + beta z)",
            model(keeps["lo"] - (N_ + C_) / (1 + lo_beta * z)),
        ),
        exact(
            "above the guess, N' is backward Euler with all the losses: "
            "N + L = N' (1 + (O + b z)/N)",
            model(keeps["hi"] * (1 + (O_ + b_ * z) / N_) - (N_ + Li)),
        ),
        *(
            exact(
                f"D rises on the side {side}: dD/dz = K beta/(1 + beta z)^2",
                slope[side]
                - N_
                * (1 + betas[side] * zh)
                * betas[side]
                / (1 + betas[side] * z) ** 2,
            )
            for side in ("lo", "hi")
        ),
        *(
            exact(
                f"D is concave on the side {side}: d2D/dz2 = "
                "-2 K beta^2/(1 + beta z)^3",
                curve[side]
                + 2
                * N_
                * (1 + betas[side] * zh)
                * betas[side] ** 2
                / (1 + betas[side] * z) ** 3,
            )
            for side in ("lo", "hi")
        ),
        exact(
            "at zh, the slope above is (N + C)/(N + L) times that below",
            model(slope["hi"].subs(z, zh) / slope["lo"].subs(z, zh) - ratio),
        ),
        exact(
            "above the guess, beta is at most R/(r - R zh): the difference "
            "is R r N/((r - R zh)(r N + L (r - R zh)))",
            model(bound - hi_beta)
            - R_ * r_ * N_ / ((r_ - R_ * zh) * (r_ * N_ + Li * (r_ - R_ * zh))),
        ),
        exact(
            "N'/N falls with beta above the guess: its derivative is "
            "(zh - z)/(1 + beta z)^2",
            sp.diff(keep_page / N_, bt) - (zh - z) / (1 + bt * z) ** 2,
        ),
        exact(
            "at that bound, N'/N is the ratio of the steady states at z and zh",
            (keep_page / N_).subs(bt, bound) - steady,
        ),
        exact(
            "that ratio is q/(r - R zh + R z) over q/r, with r - R zh the rate "
            "of the other losses",
            steady - r_ / (r_ - R_ * zh + R_ * z),
        ),
        exact(
            "the grid loses C in the solver and N - N' in the correction: D",
            C_ + (N_ - Np) - D_page,
        ),
        exact(
            "below the guess, D is the page's (N + C) u/(1 + u), u = beta z",
            model(share_lo.subs(u, lo_beta * z) - D["lo"]),
        ),
        exact(
            "above the guess, D is the page's c + N (1 + beta zh) u/(1 + u)",
            model(share_hi.subs(bt, hi_beta).subs(u, hi_beta * z) - D["hi"]),
        ),
        exact(
            "the page's (1/beta + zh)/(1/beta + z) is N'/N",
            keep_form - keep_page / N_,
        ),
        exact(
            "the page's series is that of u/(1 + u) to the third order",
            series - sp.series(taken, u, 0, 4).removeO(),
        ),
        exact(
            "its relative error is u^3: it overshoots by u^4/(1 + u)",
            (series - taken) / taken - u**3,
        ),
        Result(
            "the page's bound of u and of the error: (1e-6)^3 = 1e-18",
            limit is not None
            and error is not None
            and int(limit.group(1)) == -6
            and int(error.group(1)) == 3 * int(limit.group(1)),
            error_line[:60] if error is None else error.group(0),
        ),
    ]


@derivation("ga.step")
def check_step():
    """The page's step is the exact solution of its rate equations over the
    step, with the feed, the product x_1 y_1 and the losses L to the grid
    held constant. Without the annihilations it decays as e^-tau, a steady
    state is a fixed point, and the mutual annihilations are the same in the
    two equations."""
    funcs = cold_funcs()
    dx, dy = readme_ode()
    sx, sy = readme_step(funcs)
    taus = page_taus()
    ex = held_solution(dx, ncp, x0, Sp, Lp(x1)).subs(s_, dt)
    ey = held_solution(dy, ncm, y0, Sm, Lm(y1)).subs(s_, dt)
    tok = {"a_2": a2, "k": kr, "n_e": ne}
    l_page = {
        lp: L.to_sympy(rhs(L.inline(r"l_+ = a_2 + kn_e")), tok),
        lm: L.to_sympy(rhs(L.inline(r"l_- = a_2")), tok),
    }
    xs_, ys_ = sp.symbols("x_s y_s", positive=True)
    steady = {
        Fp: lp * xs_ + kr * xs_ * ys_ + Lp(xs_) / dt,
        Fm: lm * ys_ + kr * xs_ * ys_ + Lm(ys_) / dt,
        x0: xs_,
        y0: ys_,
        x1: xs_,
        y1: ys_,
    }
    gx = funcs["g"](taup)
    gy = funcs["g"](taum)
    bracket_x = sp.expand((sx - x0 * sp.exp(-taup)) / gx)
    bracket_y = sp.expand((sy - y0 * sp.exp(-taum)) / gy)
    return [
        exact(
            "the step of the positrons solves its equation exactly",
            ex - sx.subs(taus),
        ),
        exact(
            "the step of the electrons solves its equation exactly",
            ey - sy.subs(taus),
        ),
        exact(
            "without the annihilations, a step without feed decays as e^-tau",
            sx.subs({Fp: 0, kr: 0}).subs(Lp(x1), 0) - x0 * sp.exp(-taup),
        ),
        exact(
            "a steady state of the equations is a fixed point of the step",
            sx.subs(taus).subs(steady) - xs_,
        ),
        exact(
            "the same for the electrons",
            sy.subs(taus).subs(steady) - ys_,
        ),
        exact(
            "the mutual annihilations are the same in both equations",
            sp.diff(bracket_x - bracket_y, kr),
        ),
        exact(
            "the gas takes k n_e x of the cold positrons, and no electrons",
            l_page[lp] - l_page[lm] - kr * ne,
        ),
    ]


@derivation("ga.mean")
def check_mean():
    """The mean of the exact solution over the step is the page's mean, with
    h = (1 - g)/tau. The balance of the cold positrons follows: the linear
    losses take tau_+ times the mean, the annihilations the rest. Near 0, h
    has the page's series, and the page's number of its terms holds h to
    rounding where the page takes them. At dt = 0 the mean is x_1."""
    funcs = cold_funcs()
    dx, _ = readme_ode()
    sx, _ = readme_step(funcs)
    taus = page_taus()
    eq = L.display(r"\bar x = x_0g(\tau_+)")
    mean_page = cold(rhs(L.part(eq, r"\bar x =")), funcs)
    sol = held_solution(dx, ncp, x0, Sp, Lp(x1))
    mean = sp.integrate(sol, (s_, 0, dt)) / dt
    bal = L.display(r"x_0 + F^+\delta t - x_1 = ")
    # The end density on the left is not the held x_1 on the right, so it
    # gets its own symbol.
    x_end = sp.Symbol("x_e", positive=True)
    left_tex, right_tex = latex.sides(bal)
    left = L.to_sympy(left_tex, {**STEP_TOKENS, "x_1": x_end}, funcs=funcs)
    right = cold(right_tex, funcs)
    h = funcs["h"](tau)
    ser = sp.series(h, tau, 0, 14).removeO()
    coeffs = [ser.coeff(tau, n) for n in range(14)]
    # The parser knows no factorial, so the check reads the page's
    # coefficient as text.
    L.inline(r"(-1)^n/{(n + 2)!}")
    nn = sp.Symbol("n", integer=True)
    page_coeff = (-1) ** nn / sp.factorial(nn + 2)
    series_line = re.search(
        r"So below \$\\vert\\tau\\vert\$ = ([\d.]+), the function takes (\d+) "
        r"terms of the series of \$h\$\.",
        L.line("terms of the series of $h$"),
    )
    limit, count = mp.mpf(series_line.group(1)), int(series_line.group(2))
    with mp.workdps(50):
        h_num = sp.lambdify(tau, h, "mpmath")
        worst = max(
            abs(
                mp.fsum(
                    (-1) ** n * at**n / mp.factorial(n + 2)
                    for n in range(count)
                )
                / h_num(at)
                - 1
            )
            for at in (
                sign * limit * j / 50 for sign in (1, -1) for j in range(1, 51)
            )
        )
    # dt -> 0: the feed and the losses vanish with dt.
    Fx, Lx = sp.symbols("F_x L_x", positive=True)
    small = {Lp(x1): Lx * dt, Fp: Fx}
    x1_0 = sp.limit(sx.subs(taus).subs(small), dt, 0)
    mean_0 = sp.limit(mean_page.subs(taus).subs(small), dt, 0)
    return [
        exact(
            "the mean of the solution over the step",
            mean - mean_page.subs(taus),
        ),
        exact(
            "the balance of the cold positrons",
            (left - right).subs(x_end, sx).subs(xbar, mean_page),
        ),
        Result(
            "the series of h has the page's coefficients",
            all(
                sp.simplify(coeffs[n] - page_coeff.subs(nn, n)) == 0
                for n in range(14)
            ),
            f"{coeffs[:4]} ...",
        ),
        Result(
            "the page's number of terms holds h to rounding below the "
            "page's |tau|",
            worst < mp.mpf(2) ** -53,
            f"{count} terms, |tau| <= {mp.nstr(limit, 3)}: max rel. "
            f"difference {mp.nstr(worst, 3)}",
        ),
        exact("at dt = 0 the step keeps x_0", x1_0 - x0),
        exact("at dt = 0 the mean is x_0 = x_1", mean_0 - x0),
    ]


@derivation("ga.rest_rate")
def check_rest_rate():
    """The step's mutual annihilations k dt x_1 y_1 over dt are the page's
    rate k x_1 y_1. With the mean at dt = 0, the rate is k x_1 (n_e + y_1).
    Two bins below 511 keV is 511 keV e^-0.2, the page's energy."""
    eq = L.display(r"\dot N_\mathrm{rest} = kn_e")
    rate = cold(rhs(eq))
    at_0 = cold(L.inline(r"kx_1(n_e + y_1)"))
    edge = CONST["MEC2_EV"] * sp.exp(sp.Rational(-2, 10)) / 1000
    claim = re.search(
        r"If the photon grid starts above (\d+) keV, two bins below 511 keV",
        L.line("If the photon grid starts above"),
    )
    return [
        exact(
            "the mutual annihilations of the step over dt",
            kr * dt * x1 * y1 / dt - (rate - kr * ne * xbar),
        ),
        exact(
            "at dt = 0 the mean is x_1, and the rate is k x_1 (n_e + y_1)",
            rate.subs(xbar, x1) - at_0,
        ),
        Result(
            "two bins below 511 keV is the page's energy",
            claim is not None and int(claim.group(1)) == round(float(edge)),
            f"511 keV e^-0.2 = {sp.N(edge, 6)} keV",
        ),
    ]


@derivation("ga.quadratic")
def check_quadratic():
    """With X, Y and c_+- of the page, the step is the page's equation of
    the electrons and of the positrons. The root y_1 of the first falls as
    x_1 rises, while x_1 y_1 rises, so the second rises in x_1. Without the
    grid, the step is the page's quadratic equation, whose roots have the
    product -X/c_-. The root of z (1 + c) + g L(z) = T lies above the page's
    bound, because a concave L with L(0) = 0 is at most L'(0) z."""
    funcs = cold_funcs()
    sx, sy = readme_step(funcs)
    defs = {}
    for tex, sym in (
        (r"X = x_0e^{-\tau_+} + g(\tau_+)F^+\delta t", Xs),
        (r"Y = y_0e^{-\tau_-} + g(\tau_-)F^-\delta t", Ys),
    ):
        defs[sym] = cold(rhs(L.inline(tex)), funcs)
    c_tex = L.inline(r"c_\pm = k\delta t\thinspace g(\tau_\pm)")
    defs[cp] = cold(rhs(latex.instantiate(c_tex, 1)), funcs)
    defs[cm] = cold(rhs(latex.instantiate(c_tex, -1)), funcs)
    inner = [
        cold(side, funcs)
        for side in latex.sides(
            L.inline(r"y_1(1 + c_-x_1) + g(\tau_-)L_-(y_1) = Y")
        )
    ]
    outer = [
        cold(side, funcs)
        for side in latex.sides(
            L.inline(r"x_1 + c_+x_1y_1 + g(\tau_+)L_+(x_1) = X")
        )
    ]
    no_grid = cold(rhs(L.inline(r"y_1 = Y/(1 + c_-x_1)")), funcs)
    quad = cold(L.sides(L.display(r"c_-x_1^2 + (1 + c_+Y"))[0], funcs)
    product = cold(L.inline(r"-X/c_{-}").replace("c_{-}", "c_-"), funcs)
    roots = sp.solve(quad.subs(x1, XS), XS)
    # Implicit derivatives of the inner root: y(x) with
    # y (1 + c x) + g L(y) = Y, where Ld is L'(y) > 0.
    gg, Ld = sp.symbols("g_y L_d", positive=True)
    dydx = -(cm * y1) / (1 + cm * x1 + gg * Ld)
    dmdx = cm * y1 + cm * x1 * dydx
    cc, TT = sp.symbols("c_c T_r", positive=True)
    bound = L.to_sympy(
        L.inline("T/(1 + c + gL'(0))").replace("L'(0)", "d"),
        {"T": TT, "c": cc, "g": gg, "d": Ld},
    )
    return [
        exact(
            "the equation of the electrons is the step of the electrons",
            (inner[0] - inner[1]).subs(defs) - (y1 - sy),
        ),
        exact(
            "the equation of the positrons is the step of the positrons",
            (outer[0] - outer[1]).subs(defs) - (x1 - sx),
        ),
        Result(
            "the inner root falls and the product x_1 y_1 rises with x_1",
            dydx.is_negative and sp.factor(dmdx).is_positive,
            f"dy/dx = {dydx}; d(c x y)/dx = {sp.factor(dmdx)}",
        ),
        exact(
            "without the grid, y_1 solves the equation of the electrons",
            (inner[0] - inner[1]).subs(Lm(y1), 0).subs(y1, no_grid),
        ),
        exact(
            "and the equation of the positrons becomes the quadratic",
            sp.expand(
                (outer[0] - outer[1]).subs(Lp(x1), 0).subs(y1, no_grid)
                * (1 + cm * x1)
            )
            - quad,
        ),
        exact("the product of its roots is -X/c_-", sp.prod(roots) - product),
        exact(
            "with the bound L'(0) z for L(z), the root is the page's bound",
            sp.solve(z * (1 + cc) + gg * Ld * z - TT, z)[0] - bound,
        ),
    ]


@derivation("ga.roots")
def check_roots():
    """With u = x_1/X, the quadratic is c_- X u^2 + beta u - 1 = 0. Both
    forms of the page are its positive root. Where a scale s divides beta and
    2 sqrt(c_- X), the root is 1/s times the first form."""
    funcs = cold_funcs()
    eq = L.display(r"u = \frac{2}{\beta + \sqrt{\beta^2 + 4c_-X}}")
    forms = [
        cold(rhs(L.part(eq, start).split(r"\quad")[0]), funcs)
        for start in (r"u = \frac{2}", r"u = \frac{\sqrt")
    ]
    quad = cold(L.sides(L.display(r"c_-x_1^2 + (1 + c_+Y"))[0], funcs)
    b_page = cold(rhs(L.inline(r"\beta = 1 + c_+Y - c_-X")), funcs)
    in_u = sp.expand(quad.subs(x1, u * Xs) / Xs)
    m_ = cm * Xs
    roots = sp.solve(m_ * XS**2 + beta * XS - 1, XS)
    positive = [r_ for r_ in roots if r_.subs({beta: 1, cm: 1, Xs: 1}) > 0]
    # The page divides beta and 2 sqrt(c_- X) by the larger of the two.
    sc = sp.Symbol("s", positive=True)
    r_page = cold(L.inline(r"2\sqrt{c_-X}"), funcs)
    p_s, q_s = beta / sc, r_page / sc
    return [
        exact(
            "with u = x_1/X, the quadratic is c_- X u^2 + beta u - 1 = 0",
            in_u - (m_ * u**2 + b_page * u - 1),
        ),
        *[
            exact(
                "a form of the page is the positive root",
                form - positive[0].subs(XS, u),
            )
            for form in forms
        ],
        exact(
            "with beta and 2 (c_- X)^(1/2) over s, the root is the same",
            (2 / sc) / (p_s + sp.sqrt(p_s**2 + q_s**2)) - forms[0],
        ),
    ]


@derivation("ga.exchange")
def check_exchange():
    """The photons of the page are those of the losses L_+(x_1) and L_-(y_1)
    of its step: the cold positrons lose D^-(x_1) to each bin of the
    electrons, and the cold electrons D^+(y_1) to each bin of the
    positrons."""
    eq = L.display(r"\dot n_l^\prime = \sum_i")
    lpart = L.part(
        L.display(r"L_\pm(z) = \Delta\sum_iD_i^\mp(z)"), r"L_\pm(z) ="
    )
    term = lpart.removeprefix(r"L_\pm(z) = \Delta\sum_i")
    terms = [
        latex.instantiate(term, sign).replace("(z)", "(" + zz + ")")
        for sign, zz in ((1, "x_1"), (-1, "y_1"))
    ]
    return [
        Result(
            "the photons are those of the losses L_+(x_1) and L_-(y_1), as a "
            "rate over the step",
            terms == [r"D_i^-(x_1)", r"D_i^+(y_1)"]
            and L.part(eq, r"\dot n_l^\prime")
            == r"\dot n_l^\prime = \sum_i\frac{"
            + " + ".join(terms)
            + r"}{\delta t}\thinspace K_{il}",
            ", ".join(terms),
        ),
    ]
