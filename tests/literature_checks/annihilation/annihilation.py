"""Derivation checks of tests/literature_checks/annihilation/README.md
(electron-positron annihilation): from Svensson (1982, ApJ 258, 321) to the
sinks and the photon source on the code's grids. The sv_ functions transcribe
the equations of his that the checks start from, in his notation, from the NASA
ADS scan. The page quotes his equations as printed.
The checks read the pages of the scan (a PDF without TeX). Its text comes from
character recognition: it holds the words and the equation numbers, but the
form of only a few equations. For each transcribed equation, a check reads the
equation number from its page, after the words that lead to the equation.
Where the text holds the form of an equation as a row of characters, the
module holds this row (SCAN_ROWS). A check reads it from the page, and the
checks compare its sympy form with the page's quote and with the
transcription. For the other equations, no check compares the form with the
scan. But the checks derive eq. 16 from eq. 13, and eq. 18 from eqs. 6 and 16.
They derive eqs. 55 to 58 from eqs. 26 and 50, and eq. 41 from eq. 55, as the
page quotes them. So an error in the quote of one of them fails a check.
His eq. 6 (Dirac's cross section) has a typo. The paper prints the argument of
its logarithm as (1 + beta_cm)/(1 + beta_cm) instead of
(1 + beta_cm)/(1 - beta_cm). The text of the scan does not hold this argument.
The checks read the page and the sources, not the code.

Run from the repository root:
  .venv/bin/python tests/literature_checks/common/run.py annihilation
"""

from re import (
    escape as re_escape,
    findall as re_findall,
    match as re_match,
    search as re_search,
    split as re_split,
)

import mpmath as mp
import sympy as sp
from sympy.integrals.quadrature import gauss_legendre as sympy_gauss_legendre
from sympy.integrals.rationaltools import ratint

import latex
import pdf
from verify import (
    SVENSSON,
    Entry,
    Result,
    derivation,
    dirac,
    exact,
    in_pdf,
    in_pdf_order,
    log_uniform,
    mdot,
    numeric,
    rng,
    slash,
    worst_of,
)

PAGE = "annihilation"
L = latex.page(PAGE)

# common/inventory.py reads the equations of this module from this list.
# The entries are in the order of the page.
INVENTORY = [
    Entry(
        "ann.notation",
        r"$\sigma_T = 8\pi r_e^2/3$",
        "standard",
        "notation: Svensson 1982 (p. 322); sigma_T (PDG 2026, Table 1.1)",
        SVENSSON,
        file=PAGE,
    ),
    Entry(
        "ann.eq6",
        r"\sigma(\gamma_{cm}) = "
        r"r_e^2\thinspace\frac{\pi}{4\beta_{cm}\gamma_{cm}^2}",
        "transcribed",
        "Svensson 1982, eq. 6 (p. 323), as printed; the misprint of "
        "its logarithm",
        SVENSSON,
        file=PAGE,
    ),
    Entry(
        "ann.eq1a",
        r"v_+\cdot v_- = \gamma_+\gamma_-(1 - \beta_+\beta_-\mu) = "
        r"2\gamma_{cm}^2 - 1 = \gamma_r",
        "transcribed",
        "Svensson 1982, eq. 1a (p. 322); the four-momenta",
        SVENSSON,
        file=PAGE,
    ),
    Entry(
        "ann.relations",
        r"\gamma_{cm} = \left[\frac{\gamma_r + 1}{2}\right]^{1/2}",
        "derived",
        "Svensson 1982, eq. 1a and p. 328; his L(beta) of eq. 18",
        SVENSSON,
        file=PAGE,
    ),
    Entry(
        "ann.eq13",
        r"\overline{v\sigma}(\gamma_+,\gamma_-) \equiv "
        r"\frac{1}{\gamma_+\gamma_-}\int_{-1}^{1}",
        "transcribed",
        "Svensson 1982, eq. 13 (p. 324)",
        SVENSSON,
        file=PAGE,
    ),
    Entry(
        "ann.eq16",
        r"\overline{v\sigma}(\gamma_+,\gamma_-) = "
        r"\frac{1}{\beta_+\gamma_+^2\beta_-\gamma_-^2}"
        r"\int_{\gamma_{cm}^{\min}}",
        "transcribed",
        "Svensson 1982, eq. 16 (p. 324), eq. 13 in gamma_cm by eq. 1a",
        SVENSSON,
        file=PAGE,
    ),
    Entry(
        "ann.eq17",
        r"\gamma_{cm}^{\max} = "
        r"\left[\tfrac{1}{2}(1 + \gamma_+\gamma_- + "
        r"\gamma_+\gamma_-\beta_+\beta_-)\right]^{1/2}",
        "transcribed",
        "Svensson 1982, eqs. 17a-b (p. 324)",
        SVENSSON,
        file=PAGE,
    ),
    Entry(
        "ann.eq18",
        r"\overline{v\sigma}(\gamma_+,\gamma_-) = "
        r"cr_e^2\thinspace\frac{\pi}"
        r"{\beta_+\gamma_+^2\beta_-\gamma_-^2}\Big[",
        "transcribed",
        "Svensson 1982, eq. 18 (p. 324), the integral of eq. 16; eq. 19a",
        SVENSSON,
        file=PAGE,
    ),
    Entry(
        "ann.gr_limits",
        r"\gamma_r^{\max} = \gamma_+\gamma_-(1 + \beta_+\beta_-)",
        "derived",
        "Svensson 1982, eqs. 1a and 17",
        SVENSSON,
        file=PAGE,
    ),
    Entry(
        "ann.integrand",
        r"2\beta_{cm}\gamma_{cm}^2\thinspace\sigma(\gamma_{cm}) = "
        r"\frac{\pi r_e^2}{1 + \gamma_r}",
        "derived",
        "Svensson 1982, eqs. 6 (corrected), 13 and 1a; the e+e- -> gamma "
        "gamma trace",
        SVENSSON,
        file=PAGE,
    ),
    Entry(
        "ann.quadrature",
        r"$= [\gamma_r^{\max}(1 - \mu) + \gamma_r^{\min}(1 + \mu)]/2$",
        "derived",
        "Svensson 1982, eqs. 1a and 13; the Gauss-Legendre rule",
        SVENSSON,
        file=PAGE,
    ),
    Entry(
        "ann.series",
        r"\frac{L(\beta_{cm})}{\beta_r\gamma_r} = 1 - \frac{\gamma_r - 1}{3}",
        "derived",
        "the series of L(beta_cm)/(beta_r gamma_r) at gamma_r = 1",
        file=PAGE,
    ),
    Entry(
        "ann.eq14",
        r"\dot n_+ = n_+n_-\langle\overline{v\sigma}\rangle",
        "transcribed",
        "Svensson 1982, eqs. 14-15 (p. 324)",
        SVENSSON,
        file=PAGE,
    ),
    Entry(
        "ann.sinks",
        r"\frac{d\dot n_+}{d\gamma_+} = n_+n_-f_+(\gamma_+)",
        "rearranged",
        "Svensson 1982, eqs. 14-15: the annihilations per unit Lorentz factor",
        SVENSSON,
        file=PAGE,
    ),
    Entry(
        "ann.eq25",
        r"\dot n(k) = "
        r"n_+n_-\Big\langle\overline{v\frac{d\sigma}{dk}}(k)\Big\rangle",
        "transcribed",
        "Svensson 1982, eqs. 23-25 (p. 325)",
        SVENSSON,
        file=PAGE,
    ),
    Entry(
        "ann.norm",
        r"\int\overline{v\frac{d\sigma}{dk}}(k,\gamma_+,\gamma_-)\thinspace "
        r"dk = 2\thinspace\overline{v\sigma}(\gamma_+,\gamma_-)",
        "derived",
        "Svensson 1982, eqs. 18, 21 and 55-58 (p. 331)",
        SVENSSON,
        file=PAGE,
    ),
    Entry(
        "ann.eq30",
        r"k_{\max}k_{\min} = \gamma_{cm}^2",
        "derived",
        "Svensson 1982, eqs. 2a, 29 and 30 (p. 326)",
        SVENSSON,
        file=PAGE,
    ),
    Entry(
        "ann.eq31",
        r"\gamma_{cm}^{\ast 2} = k\thinspace(\gamma_+ + \gamma_- - k)",
        "transcribed",
        "Svensson 1982, eq. 31 (p. 326)",
        SVENSSON,
        file=PAGE,
    ),
    Entry(
        "ann.eq32",
        r"\gamma_{cm}^{(U)} = \min\left[\gamma_{cm}^{\max},\ "
        r"\gamma_{cm}^\ast\right]",
        "transcribed",
        "Svensson 1982, eq. 32 (p. 326)",
        SVENSSON,
        file=PAGE,
    ),
    Entry(
        "ann.kLU",
        r"$k_L = \tfrac12[\gamma_+(1-\beta_+) + \gamma_-(1-\beta_-)]$",
        "transcribed",
        "Svensson 1982, eqs. 33a and 33d (p. 326)",
        SVENSSON,
        file=PAGE,
    ),
    Entry(
        "ann.peaks",
        r"k_\pm = \tfrac{1}{2}\left[\gamma_\pm(1+\beta_\pm) + "
        r"\gamma_\mp(1-\beta_\mp)\right]",
        "transcribed",
        "Svensson 1982, eqs. 33b-c (p. 326); the peaks (p. 331)",
        SVENSSON,
        file=PAGE,
    ),
    Entry(
        "ann.k_stable",
        r"$\gamma(1 - \beta) = 1/[\gamma(1 + \beta)]$",
        "derived",
        "Svensson's gamma and beta",
        file=PAGE,
    ),
    Entry(
        "ann.eq26",
        r"\overline{v\frac{d\sigma}{dk}}(k,\gamma_+,\gamma_-) = "
        r"\frac{1}{\beta_+\gamma_+^2\beta_-\gamma_-^2}\int",
        "transcribed",
        "Svensson 1982, eq. 26 (p. 325)",
        SVENSSON,
        file=PAGE,
    ),
    Entry(
        "ann.eq50",
        r"\frac{d\sigma}{dk} = "
        r"r_e^2\thinspace\frac{1}{4\beta_{cm}\gamma_{cm}^3}",
        "transcribed",
        "Svensson 1982, eq. 50 (p. 330)",
        SVENSSON,
        file=PAGE,
    ),
    Entry(
        "ann.eq51",
        r"G_\pm = \left(2\gamma_{cm}^2 + 2 - "
        r"\frac{1}{\gamma_{cm}^2}\right)\frac{1}{u_\pm}",
        "transcribed",
        "Svensson 1982, eq. 51 (p. 330)",
        SVENSSON,
        file=PAGE,
    ),
    Entry(
        "ann.cdu",
        r"d_\pm = \gamma_\mp(\gamma_+ + \gamma_-) \pm k(\gamma_+ - \gamma_-)",
        "transcribed",
        "Svensson 1982, eqs. 52-54 (p. 330)",
        SVENSSON,
        file=PAGE,
    ),
    Entry(
        "ann.eq55",
        r"\overline{v\frac{d\sigma}{dk}}(k,\gamma_+,\gamma_-) = "
        r"cr_e^2\thinspace\frac{\pi}"
        r"{\beta_+\gamma_+^2\beta_-\gamma_-^2}\Big\lbrace",
        "transcribed",
        "Svensson 1982, eq. 55 (p. 330), the integral of eq. 26 with eq. 50; "
        "his tests of p. 331",
        SVENSSON,
        file=PAGE,
    ),
    Entry(
        "ann.H",
        r"H_\pm = \left(2 + "
        r"\frac{1 - \gamma_{cm}^{\ast 2}}{c_\pm}\right)I_\pm",
        "transcribed",
        "Svensson 1982, eq. 56 (p. 330)",
        SVENSSON,
        file=PAGE,
    ),
    Entry(
        "ann.I",
        r"I_\pm = \begin{cases}",
        "transcribed",
        "Svensson 1982, eq. 57 (p. 330)",
        SVENSSON,
        file=PAGE,
    ),
    Entry(
        "ann.eq58",
        r"H_\pm = \left(\tfrac{2}{3}\gamma_{cm}^3 + 2\gamma_{cm}",
        "transcribed",
        "Svensson 1982, eq. 58 (p. 331), the limit c -> 0 of eq. 56",
        SVENSSON,
        file=PAGE,
    ),
    Entry(
        "ann.u_zero",
        r"There the second term of $H_\pm$ tends to zero",
        "derived",
        "Svensson 1982, p. 331; eqs. 52-56",
        SVENSSON,
        file=PAGE,
    ),
    Entry(
        "ann.Hx",
        r"H_\pm = \frac{2\gamma_{cm}}{\gamma_{cm}^\ast}G(x_\pm)",
        "derived",
        "Svensson 1982, eqs. 56-58: eq. 56 without its terms in 1/c "
        "(annihilation.mojo _H4)",
        SVENSSON,
        file=PAGE,
    ),
    Entry(
        "ann.GF",
        r"G(x) = \frac{\sinh^{-1}\sqrt{x}}{\sqrt{x}}",
        "derived",
        "the functions of eq. 56 near c = 0 (ann.Hx)",
        SVENSSON,
        file=PAGE,
    ),
    Entry(
        "ann.eq41",
        r"\overline{v\frac{d\sigma}{dk}}(k,\gamma_r,1) = "
        r"cr_e^2\thinspace\frac{\pi}{\beta_r\gamma_r^2}",
        "transcribed",
        "Svensson 1982, eq. 41 (p. 328)",
        SVENSSON,
        file=PAGE,
    ),
    Entry(
        "ann.rest_primitives",
        r"P(k) = "
        r"cr_e^2\thinspace\frac{\pi}{\beta_r\gamma_r^2}\left[\frac{1}{k}",
        "derived",
        "Svensson 1982, eq. 41; p. 328 (the rate on a particle at rest)",
        SVENSSON,
        file=PAGE,
    ),
    Entry(
        "ann.eq59",
        r"\overline{v\frac{d\sigma}{dk}}(k,\gamma_+,\gamma_-) \approx",
        "transcribed",
        "Svensson 1982, eq. 59 (p. 331)",
        SVENSSON,
        file=PAGE,
    ),
    Entry(
        "ann.sink_grid",
        r"\Gamma_\mp(\gamma_j) = \sigma_T c\thinspace\Delta"
        r"\sum_i R_{ij}\thinspace N_\pm(\gamma_i)",
        "model",
        "the page's annihilations per unit Lorentz factor, with the "
        "particles of each bin at its grid point",
        file=PAGE,
    ),
    Entry(
        "ann.deposit",
        r"(1 - w)\thinspace k_l + w\thinspace k_{l+1} = \bar k",
        "model",
        "photons shared between two grid points, number and energy kept",
        file=PAGE,
    ),
    Entry(
        "ann.cos_map",
        r"t = \frac{1 - \cos\pi s}{2} = \sin^2\frac{\pi s}{2}",
        "standard",
        "the map of the quadrature nodes",
        file=PAGE,
    ),
    Entry(
        "ann.source_grid",
        r"Q_\gamma(k_l) = \sigma_T c\thinspace\Delta"
        r"\sum_{i,j} N_+(\gamma_i)\thinspace N_-(\gamma_j)\thinspace K_{ij}(l)",
        "model",
        "Svensson's eqs. 23-25 with the particles of each bin at its "
        "grid point",
        file=PAGE,
    ),
]
# Each pin is a whole relation, as latex.parts cuts it.
ALSO = {
    "ann.GF": (r"F(x) = \frac{G(x) - (1 + x)^{-1/2}}{x}",),
    "ann.relations": (
        r"\beta_{cm} = "
        r"\left[\frac{\gamma_r - 1}{\gamma_r + 1}\right]^{1/2}",
        r"L(\beta_{cm}) = \ln[\gamma_r(1 + \beta_r)]",
        r"$2\beta_{cm}\gamma_{cm}^2$ is $\beta_r\gamma_r$",
    ),
    "ann.eq17": (
        r"\gamma_{cm}^{\min} = \left[\tfrac{1}{2}(1 + "
        r"\gamma_+\gamma_- - "
        r"\gamma_+\gamma_-\beta_+\beta_-)\right]^{1/2}",
    ),
    "ann.eq18": (
        r"L(\beta) = \ln\frac{1 + \beta}{1 - \beta}",
        r"$4\beta_{cm}\gamma_{cm}^3\sigma(\gamma_{cm})/(\pi r_e^2)$",
    ),
    "ann.gr_limits": (
        r"\gamma_r^{\min} = \gamma_+\gamma_-(1 - "
        r"\beta_+\beta_-) = "
        r"\frac{\gamma_+^2 + \gamma_-^2 - 1}{\gamma_r^{\max}}",
        r"$\gamma_r^{\max}\gamma_r^{\min} = \gamma_+^2 + "
        r"\gamma_-^2 - 1$",
    ),
    "ann.eq14": (
        r"\langle\overline{v\sigma}\rangle \equiv "
        r"\int_1^\infty d\gamma_+",
    ),
    "ann.sinks": (r"\frac{d\dot n_+}{d\gamma_-} = n_+n_-f_-(\gamma_-)",),
    "ann.eq25": (
        r"\Big\langle\overline{v\frac{d\sigma}{dk}}(k)\Big\rangle "
        r"\equiv \int_{\gamma_+^{(L)}}",
    ),
    "ann.norm": (
        r"\int k\thinspace\overline{v\frac{d\sigma}{dk}}(k,\gamma_+,\gamma_-)"
        r"\thinspace dk = (\gamma_+ + "
        r"\gamma_-)\thinspace\overline{v\sigma}(\gamma_+,\gamma_-)",
    ),
    "ann.eq30": (
        r"k_{\max} + k_{\min} = \gamma_+ + \gamma_-",
        r"$\gamma_c = (\gamma_+ + \gamma_-)/(2\gamma_{cm})$",
    ),
    "ann.eq32": (r"\gamma_{cm}^{(L)} = \gamma_{cm}^{\min}",),
    "ann.kLU": (
        r"$k_U = \tfrac12[\gamma_+(1+\beta_+) + \gamma_-(1+\beta_-)]$",
    ),
    "ann.cdu": (
        r"u_\pm = (c_\pm\gamma_{cm}^2 + \gamma_{cm}^{\ast 2})^{1/2}",
        r"c_\pm = (\gamma_\mp - k)^2 - 1",
    ),
    "ann.eq55": (
        r"$dH_\pm/d\gamma_{cm} = G_\pm$",
        r"$k_T = (\gamma_+ + \gamma_-)/2$",
    ),
    "ann.u_zero": (r"$k = \gamma_\mp$",),
    "ann.eq41": (
        r"[\gamma_r(1 - \beta_r) + 1]/2 \le k \le [\gamma_r(1 + "
        r"\beta_r) + 1]/2",
    ),
    "ann.rest_primitives": (
        r"E(k) = cr_e^2\thinspace\frac{\pi}{\beta_r\gamma_r^2}\left[-(3 + "
        r"\gamma_r)(1 + \gamma_r)",
        r"$= c\beta_r\sigma(\gamma_{cm})$",
        r"$1 + \gamma_r - k_U = k_L$",
    ),
    "ann.eq59": (r"$k_+ + k_- = \gamma_+ + \gamma_{-}$",),
    "ann.sink_grid": (
        r"R_{ij} = \frac{\overline{v\sigma}(\gamma_i,\gamma_j)}{\sigma_T c}",
        r"$N_\pm(\gamma) = \gamma\thinspace n_\pm f_\pm(\gamma)$",
        r"$= -\Gamma_\mp(\gamma_j)\thinspace N_\mp(\gamma_j)$",
    ),
    "ann.deposit": (r"w = \frac{\bar k - k_l}{k_{l+1} - k_l}",),
    "ann.cos_map": (r"dt = \frac{\pi}{2}\sin(\pi s)\thinspace ds",),
    "ann.source_grid": (r"$K_{ji} = K_{ij}$", r"$\sum_l K_{ij}(l) = 2R_{ij}$"),
}

gp, gm, g, k, x, c, re = sp.symbols(
    "gamma_p gamma_m gamma k x c r_e", positive=True
)
gcm, gst = sp.symbols("gamma_cm gamma_cm_star", positive=True)
C, D, U, I_ = sp.symbols("c d u I", real=True)
cp = sp.Symbol("c_p", positive=True)
w1, w2 = sp.symbols("w_1 w_2", positive=True)
UNITS = {c: 1, re: 1}


def lorentz(w):
    """This parametrization is rational (see verify.zero_numerator)."""
    v = 1 + w
    return (v**2 + v**-2) / 2


GCM = (1 + w1 + 1 / (1 + w1)) / 2
AB = {gp: lorentz(w1), gm: lorentz(w2)}
BRANCHES = ((0, "c > 0", cp**2), (1, "c < 0", -(cp**2)))

EE, PP, ct, st = sp.symbols("E P c_theta s_theta", real=True)


def ee_gg_trace():
    """Gauge invariance allows the polarization sums -g_mu nu."""
    gam, _, one = dirac()
    met = (1, -1, -1, -1)
    p1, p2 = (EE, 0, 0, PP), (EE, 0, 0, -PP)
    k1, k2 = (EE, EE * st, 0, EE * ct), (EE, -EE * st, 0, -EE * ct)
    d1, d2 = -2 * mdot(p1, k1), -2 * mdot(p1, k2)
    q1 = slash([a - b for a, b in zip(p1, k1)]) + one
    q2 = slash([a - b for a, b in zip(p1, k2)]) + one
    total = 0
    for m in range(4):
        for n in range(4):
            vertex = gam[n] * q1 * gam[m] * d2 + gam[m] * q2 * gam[n] * d1
            total += (
                met[m]
                * met[n]
                * sp.expand(
                    (
                        (slash(p2) - one)
                        * vertex
                        * (slash(p1) + one)
                        * gam[0]
                        * vertex.H
                        * gam[0]
                    ).trace()
                )
            )
    return sp.expand(sp.expand(total).subs(st**2, 1 - ct**2)), (d1 * d2) ** 2


def spin_averaged_M2():
    """The value is a quarter of ee_gg_trace() (ann.integrand)."""
    pk1, pk2 = EE * (EE - PP * ct), EE * (EE + PP * ct)
    a_ = 1 / pk1 + 1 / pk2
    return 2 * (pk2 / pk1 + pk1 / pk2 + 2 * a_ - a_**2)


def cm_dsigma_domega(M2):
    return M2 * 16 * sp.pi**2 * re**2 / (64 * sp.pi**2 * 4 * EE**2) * EE / PP


def sigma_from_trace(trace, denominator):
    """The factor 1/2 is for identical photons."""
    dsdO = sp.cancel(cm_dsigma_domega(trace / (4 * denominator)))
    prim = ratint(dsdO, ct)
    return (
        sp.Rational(1, 2) * 2 * sp.pi * (prim.subs(ct, 1) - prim.subs(ct, -1))
    )


# --- Svensson (1982), transcribed from the scan (journal page numbers) ---


def sv_beta(gam):
    """The velocity of the four-velocity gamma(1, beta) (p. 322)."""
    return sp.sqrt(1 - 1 / gam**2)


# --- the scan of Svensson (1982) ---
SCAN = SVENSSON.removeprefix("scan ")
# The file starts at the journal page 321. The headers of pp. 322 and 331
# print their numbers.
FIRST = 321
# The text of the scan comes from character recognition. It holds the words of
# the paper and the numbers of the equations, but not the layout of the
# formulas. So each entry holds the page of an equation, the words before the
# equation and its number, both as the text has them. The text has (la) for
# (1a). Some numbers follow their equations in a block, so the words before
# them are a number or the left side of a row. The text has no number for
# eq. 29.
REACH = 100
SCAN_EQS = {
    "1a": (322, "(and r-frame in the first case), respectively,", "(la)"),
    "2a": (322, "one can derive useful expressions for", "(2a)"),
    "6": (
        323,
        "gives the total annihilation cross section first derived by Dirac "
        "(1930),",
        "(6)",
    ),
    "8": (
        323,
        "is given by (Jauch and Rohrlich 1976; Landau and Lifshitz 1975)",
        "(8)",
    ),
    "13": (
        324,
        "we define the angle-averaged reaction rate per pair of particles:",
        "(13)",
    ),
    "14": (324, "and the distribution averaged reaction rate", "(14)"),
    "15": (324, "Then the pair annihilation rate becomes", "(15)"),
    "16": (324, "this variable substitution gives", "(16)"),
    "17a": (324, "where ycmmax =", "(17a)"),
    "17b": (324, "and ycmmin =", "(17b)"),
    "18": (
        324,
        "The result of performing the integration in equation (16) is",
        "(18)",
    ),
    "19a": (
        325,
        "The behavior at low energies is, as expected (cf. eq. [11]),",
        "(19a)",
    ),
    "21": (325, "Then the annihilation cooling rate,", "(21)"),
    "23": (
        325,
        "with arbitrary isotropic distribution functions, is given by "
        "(cf. eq. [12])",
        "(23)",
    ),
    "24": (
        325,
        "we introduce the angle-averaged emissivity per pair of particles,",
        "(24)",
    ),
    "25": (325, "and the distribution averaged emissivity", "(25)", 200),
    "26": (
        325,
        "A change of integration variable in equation (24) from",
        "(26)",
    ),
    "30": (326, "The product and sum of", "(30)"),
    "31": (326, "the critical Lorentz factor ycm* is obtained:", "(31)"),
    "32": (326, "integration in equation (26) are", "(32)"),
    "33a": (
        326,
        "Using equations (17a), (17b), and (31), we find that",
        "(33a)",
    ),
    "33b": (326, "(33a) k+=", "(33b)"),
    "33c": (326, "(33b)", "(33c)"),
    "33d": (326, "(33c) kL =", "(33d)"),
    "37": (
        327,
        "the integration limits for y+ and y_ in equation (25) are easily "
        "determined:",
        "(37)",
        150,
    ),
    "41": (328, "after some algebraic manipulations,", "(41)"),
    "50": (330, "equation (49) is rewritten as", "(50)"),
    "51": (330, "where G± =", "(51)"),
    "52": (330, "(51)", "(52)"),
    "53": (330, "(52) «± =", "(53)"),
    "54": (330, "(53) c± =", "(54)"),
    "55": (330, "from monoenergetic particle distributions:", "(55)", 200),
    "56": (330, "where and H± =", "(56)", 150),
    "57": (330, "ln[7cm(c±)1/2 + «±]", "(57)"),
    "58": (331, "If c± = 0, we have", "(58)"),
    "59": (331, "can then be approximated by", "(59)"),
}
# These rows of the text hold the form of an equation, between the braces
# (the text has no braces). The recognition reads gamma as y or 7, 1 as l,
# mu as n, u as «, and the sign -+ of gamma_-+ as t. An exponent follows its
# base on the line. The recognition reads the fraction 1/2 as i. SCAN_HALF
# stands for it, and the checks give it the value of the transcription. So
# they read the form of these rows, but not this factor. In the row of
# eq. 17b the text has i for 1 too, and Y12 for the end of the bracket and its
# exponent. So the checks read only the two products of this row.
SCAN_ROWS = {
    "1a": (322, "{y+y_(l - ß+ß_ n)}={2ycm2 - l} = yr, (la)"),
    "17a": (324, "ycmmax = {[i(l + y+y- +y+y- ß+ ß- )]1/2} (17a)"),
    "17b": (324, "ycmmin = [i(i + {y+ y- - y+ y- ß+ ß-})Y12 ■ (17b)"),
    "L": (324, "where L(ß) = {ln [(1 + ß)/(l — ß)]}. Equation (18) describes"),
    "31": (326, "7cm*2 = {k(y+ + y- - k)} • (31)"),
    "33d": (326, "kL = {i[y+(l-ß+) + y-(l-ß-)]}. (33d)"),
    "p328": (
        328,
        "From equation (la) we have ycm = {[(yr + 1)/2]1/2} and "
        "ßcm = {[(yr — l)/(yr + 1)]1/2}.",
    ),
    "41": (
        328,
        "(41) for {[yr(l — ßr) + l]/2} <k< {[yr(l + ßr) + l]/2}, where the "
        "spectral limits were determined using equations (33a) and (33d)",
    ),
    "53": (330, "«± = {(C± 7cm2 + 7cm*2)1/2} » (53)"),
    "54": (330, "c± = {(7t — k)2 — 1}, (54)"),
    "57": (330, "{ln[7cm(c±)1/2 + «±]} sin-^i-cj 1/2"),
}
# A longer piece of a row comes before a piece that starts it.
SCAN_GLYPHS = (
    ("ln", "log"),
    ("7cm*2", "gst**2"),
    ("7cm2", "gcm**2"),
    ("ycm2", "gcm**2"),
    ("7cm", "gcm"),
    ("yr", "gr"),
    ("ßr", "br"),
    ("y+", "gp"),
    ("y_", "gm"),
    ("y-", "gm"),
    ("ß+", "bp"),
    ("ß_", "bm"),
    ("ß-", "bm"),
    ("ß", "b"),
    ("7t", "go"),
    ("C±", "cc"),
    ("c±", "cc"),
    ("«±", "uu"),
    ("]1/2", ")**(1/2)"),
    (")1/2", ")**(1/2)"),
    (")2", ")**2"),
    ("[", "("),
    ("]", ")"),
    ("(", "("),
    (")", ")"),
    ("l", "1"),
    ("i", "half"),
    ("n", "mu"),
    ("k", "k"),
)
SCAN_HALF = sp.Symbol("half", positive=True)
SCAN_BETA = sp.Symbol("beta", positive=True)
SCAN_MU = sp.Symbol("mu", real=True)
SCAN_OTHER = sp.Symbol("gamma_mp", positive=True)


def scan_eq(key):
    """This check reads only the words before the equation and the number of
    the equation. It does not read the equation."""
    page, words, number, *reach = SCAN_EQS[key]
    return in_pdf_order(
        f'the scan has eq. {key} on p. {page}, after "{words[:44]}"',
        SCAN,
        page,
        words,
        number,
        first=FIRST,
        gap=reach[0] if reach else REACH,
    )


def scan_text(what, page, *snippets):
    return in_pdf(what, SCAN, page, *snippets, first=FIRST)


def scan_row(key):
    page, row = SCAN_ROWS[key]
    row = row.replace("{", "").replace("}", "")
    name = f"eq. {key}" if key[0].isdigit() else {"L": "L(beta)"}.get(key, key)
    return scan_text(
        f"the text of the scan holds this row of {name}: {row}", page, row
    )


def scan_form(text):
    """The text of the scan has no sign between the factors of a product."""
    names = {
        "gp": gp,
        "gm": gm,
        "gr": g,
        "gcm": gcm,
        "gst": gst,
        "go": SCAN_OTHER,
        "bp": sv_beta(gp),
        "bm": sv_beta(gm),
        "br": sv_beta(g),
        "b": SCAN_BETA,
        "k": k,
        "mu": SCAN_MU,
        "cc": C,
        "uu": U,
        "half": SCAN_HALF,
    }
    text = text.translate(pdf.DASHES)
    out, at, operand = [], 0, False
    while at < len(text):
        number = re_match(r"\d+", text[at:])
        old, new = next(
            (g_ for g_ in SCAN_GLYPHS if text.startswith(g_[0], at)),
            (None, None),
        )
        if text[at] == " ":
            at += 1
        elif old is not None:
            if operand and not new.startswith(")"):
                out.append("*")
            out.append(new)
            operand = new not in ("log", "(")
            at += len(old)
        elif number:
            out.append(("*" if operand else "") + number.group())
            operand = True
            at += number.end()
        elif text[at] in "+-/":
            out.append(text[at])
            operand = False
            at += 1
        else:
            raise ValueError(f"no glyph for {text[at:]!r} in {text!r}")
    return sp.sympify("".join(out), locals=names)


def scan_forms(key):
    return [scan_form(f) for f in re_findall(r"\{([^}]*)\}", SCAN_ROWS[key][1])]


def sv_p328(gr):
    """P. 328, from eq. 1a: gamma_cm and beta_cm, as the text of the scan
    holds them (SCAN_ROWS)."""
    return tuple(form.subs(g, gr) for form in scan_forms("p328"))


def sv_eq8(gr):
    """Eq. 8 (p. 323), the rate of two beams: its factor
    [(v_+ . v_-)^2 - 1]^(1/2), with v_+ . v_- = gamma_r (eq. 1a)."""
    # The text of the PDF does not hold the form of this equation.
    return sp.sqrt(gr**2 - 1)


def sv_gc(gam):
    """Eq. 2a (p. 322)."""
    # The text of the PDF does not hold the form of this equation.
    return (gp + gm) / (2 * gam)


def sv_eq14(f_p, f_m, rate, n_p, n_m):
    """Eqs. 14-15 (p. 324): the integrand of the double integral."""
    return n_p * n_m * f_p(gp) * f_m(gm) * rate(gp, gm)


def sv_gcm(sign, a=gp, b=gm):
    """Eqs. 17a (sign +1, gamma_cm^max) and 17b (sign -1, gamma_cm^min)."""
    return sp.sqrt((1 + a * b + sign * a * b * sv_beta(a) * sv_beta(b)) / 2)


def sv_eq19a():
    """Eq. 19a (p. 325): the rate of slow pairs
    (alpha << beta_+, beta_- << 1)."""
    return c * re**2 * sp.pi


def sv_eq29(sign, gam):
    """Eq. 29 (p. 326): k_max (sign +1) and k_min (-1)."""
    # The text of the PDF does not hold the form of this equation.
    gc = sv_gc(gam)
    return gam * gc * (1 + sign * sv_beta(gc))


def sv_gstar2():
    """Eq. 31 (p. 326), as the text of the scan holds it (SCAN_ROWS)."""
    (form,) = scan_forms("31")
    return form


def sv_cdu(sign):
    """Eqs. 52-54: c, d, u of the given sign (gamma_mp is gamma_- for +)."""
    other = gm if sign > 0 else gp
    cc = (other - k) ** 2 - 1
    dd = other * (gp + gm) + sign * k * (gp - gm)
    return cc, dd, sp.sqrt(cc * gcm**2 + gst**2)


def sv_I(cc, uu):
    """Eq. 57: the branches for c > 0 and c < 0."""
    return (
        sp.log(gcm * sp.sqrt(cc) + uu) / sp.sqrt(cc),
        sp.asin(gcm / gst * sp.sqrt(-cc)) / sp.sqrt(-cc),
    )


def sv_H(gam, gs, cc, dd, uu, ii):
    """Eq. 56."""
    # The text of the PDF does not hold the form of this equation.
    return (
        (2 + (1 - gs**2) / cc) * ii
        + (1 / gam - gam / cc + gam / (2 * gs**2) * (2 * cc - dd)) / uu
        + gam / cc * uu
    )


def sv_H58(gam, gs, dd):
    """Eq. 58 (p. 331), H for c = 0."""
    # The text of the PDF does not hold the form of this equation.
    return (sp.Rational(2, 3) * gam**3 + 2 * gam + 1 / gam) / gs + (
        sp.Rational(2, 3) * gam**3 - dd * gam
    ) / (2 * gs**3)


# --- the page, read at each call ---


def _display(pin):
    return lambda: L.display(pin)


def _tex(s):
    """latex.to_sympy reads this form of the page's LaTeX."""
    return s.replace(r"\lbrace", "(").replace(r"\rbrace", ")")


EQ6 = _display(
    r"\sigma(\gamma_{cm}) = "
    r"r_e^2\thinspace\frac{\pi}{4\beta_{cm}\gamma_{cm}^2}"
)
EQ1A = _display(r"v_+\cdot v_- = \gamma_+\gamma_-(1 - \beta_+\beta_-\mu)")
RELS = _display(r"\gamma_{cm} = \left[\frac{\gamma_r + 1}{2}\right]^{1/2}")
EQ13 = _display(
    r"\overline{v\sigma}(\gamma_+,\gamma_-) \equiv "
    r"\frac{1}{\gamma_+\gamma_-}\int_{-1}^{1}"
)
EQ16 = _display(
    r"\overline{v\sigma}(\gamma_+,\gamma_-) = "
    r"\frac{1}{\beta_+\gamma_+^2\beta_-\gamma_-^2}\int_{\gamma_{cm}^{\min}}"
)
EQ26 = _display(
    r"\int_{\gamma_{cm}^{(L)}}^{\gamma_{cm}^{(U)}}d\gamma_{cm}\thinspace 4"
)
EQ50 = _display(r"\frac{d\sigma}{dk} = r_e^2\thinspace\frac{1}{4\beta_{cm}")
EQ51 = _display(r"G_\pm = \left(2\gamma_{cm}^2 + 2")
EQ58 = _display(r"H_\pm = \left(\tfrac{2}{3}\gamma_{cm}^3 + 2\gamma_{cm}")
EQ17 = _display(r"\gamma_{cm}^{\max} = \left[\tfrac{1}{2}(1 + \gamma_+\gamma_-")
EQ18 = _display(r"\overline{v\sigma}(\gamma_+,\gamma_-) = cr_e^2")
GRLIM = _display(r"\gamma_r^{\max} = \gamma_+\gamma_-(1 + \beta_+\beta_-)")
INTEG = _display(r"2\beta_{cm}\gamma_{cm}^2\thinspace\sigma(\gamma_{cm}) = ")
SERIES = _display(r"\frac{L(\beta_{cm})}{\beta_r\gamma_r} = 1")
SINKS = _display(r"\frac{d\dot n_+}{d\gamma_+} = ")
NORM = _display(
    r"\int\overline{v\frac{d\sigma}{dk}}(k,\gamma_+,\gamma_-)\thinspace dk = "
)
EQ30 = _display(r"k_{\max} + k_{\min} = \gamma_+ + \gamma_-")
EQ31 = _display(r"\gamma_{cm}^{\ast 2} = k\thinspace(")
PEAKS = _display(r"k_\pm = \tfrac{1}{2}\left[\gamma_\pm(1+\beta_\pm)")
CDU = _display(r"d_\pm = \gamma_\mp(\gamma_+ + \gamma_-)")
EQ55 = _display(r"H_+ + H_-\Big\rbrace_ {")
HLINE = _display(
    r"H_\pm = \left(2 + \frac{1 - \gamma_{cm}^{\ast 2}}{c_\pm}\right)I_\pm"
)
ILINE = _display(r"I_\pm = \begin{cases}")
HX = _display(r"H_\pm = \frac{2\gamma_{cm}}{\gamma_{cm}^\ast}G(x_\pm)")
GF = _display(r"G(x) = \frac{\sinh^{-1}\sqrt{x}}{\sqrt{x}}")
EQ41 = _display(r"\overline{v\frac{d\sigma}{dk}}(k,\gamma_r,1) = ")
PRIM_P = _display(r"P(k) = cr_e^2")
PRIM_E = _display(r"E(k) = cr_e^2")
NODES = r"= [\gamma_r^{\max}(1 - \mu) + \gamma_r^{\min}(1 + \mu)]/2"


def relation(display, start=None):
    parts = L.parts(display())
    if start is None:
        assert len(parts) == 1, parts
        return L.sides(parts[0])
    return L.sides(L.part(display(), start))


def leptons(a=gp, b=gm):
    return {
        r"\gamma_+": a,
        r"\gamma_-": b,
        r"\gamma_{-}": b,
        r"\beta_+": sv_beta(a),
        r"\beta_-": sv_beta(b),
    }


def cm(gam):
    return {r"\gamma_{cm}": gam, r"\beta_{cm}": sv_beta(gam)}


def readme_eq6(corrected=False):
    lhs, rhs = relation(EQ6)
    assert lhs == r"\sigma(\gamma_{cm})", lhs
    if corrected:
        printed = r"\left(\frac{1 + \beta_{cm}}{1 + \beta_{cm}}\right)"
        assert rhs.count(printed) == 1, rhs
        rhs = rhs.replace(
            printed, r"\left(" + L.after("The argument is $") + r"\right)"
        )
    return L.to_sympy(rhs, {**cm(gcm), "r_e": re})


def page_sigma(gam):
    return readme_eq6(corrected=True).subs(gcm, gam)


def eq1a():
    s = relation(EQ1A)
    assert s[0] == r"v_+\cdot v_-" and s[3] == r"\gamma_r", s
    return s


def readme_gr_mu(mu, a=gp, b=gm):
    return L.to_sympy(eq1a()[1], {**leptons(a, b), r"\mu": mu})


def readme_relations(gr):
    tokens = {r"\gamma_r": gr, r"\beta_r": sv_beta(gr)}
    return tuple(
        L.to_sympy(relation(RELS, start)[1], tokens)
        for start in (r"\gamma_{cm}", r"\beta_{cm}", r"L(\beta_{cm})")
    )


def readme_eq17(sign, a=gp, b=gm):
    return L.to_sympy(
        relation(
            EQ17, r"\gamma_{cm}^{\max}" if sign > 0 else r"\gamma_{cm}^{\min}"
        )[1],
        leptons(a, b),
    )


def readme_L(b):
    return L.to_sympy(relation(EQ18, r"L(\beta)")[1], {r"\beta": b})


def eq18_tokens(gam):
    b = sv_beta(gam)
    return {
        r"\gamma_{cm}": gam,
        r"\beta_{cm}": b,
        r"L(\beta_{cm})": readme_L(b),
        r"L^2(\beta_{cm})": readme_L(b) ** 2,
    }


def eq18_parts():
    rhs = relation(EQ18, r"\overline{v\sigma}")[1]
    pre, rest = rhs.split(r"\Big[", 1)
    bracket, limits = rest.split(r"\Big]")
    assert limits == r"_ {\gamma_{cm}^{\min}}^{\gamma_{cm}^{\max}}", limits
    return pre, bracket


def readme_eq18():
    pre, bracket = eq18_parts()
    return (
        L.to_sympy(pre, {**leptons(), "c": c, "r_e": re}),
        lambda gam: L.to_sympy(bracket, eq18_tokens(gam)),
    )


def readme_rate(a=gp, b=gm, ends="eq. 17"):
    """Both values of ends give the same rate (ann.relations, ann.gr_limits).
    The code takes the form of ends "gamma_r". This form avoids the
    cancellations in eq. 17b and in 1 - beta_cm for fast particles."""
    pre, bracket = readme_eq18()
    if ends == "gamma_r":
        tex = eq18_parts()[1]

        def at(gr):
            gam, b_cm, l_cm = readme_relations(gr)
            return L.to_sympy(
                tex,
                {
                    r"\gamma_{cm}": gam,
                    r"\beta_{cm}": b_cm,
                    r"L(\beta_{cm})": l_cm,
                    r"L^2(\beta_{cm})": l_cm**2,
                },
            )

        up, lo = (at(readme_gr_limit(w, a, b)) for w in ("max", "min"))
    else:
        up, lo = bracket(readme_eq17(1, a, b)), bracket(readme_eq17(-1, a, b))
    return pre.subs({gp: a, gm: b}) * (up - lo)


def readme_gr_limit(which, a=gp, b=gm):
    """The function reads gamma_r^min in the last form of the page, because
    this form has no cancellation."""
    if which == "max":
        return L.to_sympy(relation(GRLIM, r"\gamma_r^{\max}")[1], leptons(a, b))
    s = relation(GRLIM, r"\gamma_r^{\min}")
    return L.to_sympy(
        s[2],
        {**leptons(a, b), r"\gamma_r^{\max}": readme_gr_limit("max", a, b)},
    )


def readme_integrand(gr):
    lhs, rhs = relation(INTEG)
    gam, b_cm, l_cm = readme_relations(gr)
    left = L.to_sympy(
        lhs,
        {r"\gamma_{cm}": gam, r"\beta_{cm}": b_cm},
        funcs={r"\sigma": page_sigma},
    )
    right = L.to_sympy(
        rhs,
        {
            r"\gamma_r": gr,
            r"\beta_r": sv_beta(gr),
            r"L(\beta_{cm})": l_cm,
            "r_e": re,
        },
    )
    return left, right


def readme_gs2(kk=k, a=gp, b=gm):
    return L.to_sympy(relation(EQ31)[1], {**leptons(a, b), "k": kk})


def readme_cdu(sign, gs=gst):
    tokens = {
        **leptons(),
        "k": k,
        r"\gamma_{cm}": gcm,
        r"\gamma_{cm}^{\ast 2}": gs**2,
    }
    cc = L.to_sympy(relation(CDU, r"c_\pm")[1], tokens, sign=sign)
    dd = L.to_sympy(relation(CDU, r"d_\pm")[1], tokens, sign=sign)
    uu = L.to_sympy(
        relation(CDU, r"u_\pm")[1], {**tokens, "c_+": cc, "c_-": cc}, sign=sign
    )
    return cc, dd, uu


def readme_I(sign, cc, uu, gs=gst):
    part = L.parts(ILINE())[0]
    assert part.startswith(r"I_\pm = \begin{cases}") and part.endswith(
        r"\end{cases}"
    ), part
    cases = L.between(part, r"\begin{cases}", r"\end{cases}")
    rows = [
        [s.strip() for s in L.split_top(row, "&")]
        for row in L.split_top(cases, r"\cr")
    ]
    assert [r[1] for r in rows] == [r"c_\pm \gt 0", r"c_\pm \lt 0"], rows
    tokens = {
        r"\gamma_{cm}": gcm,
        r"\gamma_{cm}^\ast": gs,
        "c_+": cc,
        "c_-": cc,
        "u_+": uu,
        "u_-": uu,
    }
    return tuple(L.to_sympy(r[0], tokens, sign=sign) for r in rows)


def h_tokens(sign, gam, gs, cc=C, dd=D, uu=U, ii=I_):
    s = "+" if sign > 0 else "-"
    return {
        r"\gamma_{cm}": gam,
        r"\gamma_{cm}^\ast": gs,
        r"\gamma_{cm}^{\ast 2}": gs**2,
        r"\gamma_{cm}^{\ast 3}": gs**3,
        f"c_{s}": cc,
        f"d_{s}": dd,
        f"u_{s}": uu,
        f"I_{s}": ii,
    }


def readme_H(sign, gam, gs, cc, dd, uu, ii):
    return L.to_sympy(
        relation(HLINE)[1], h_tokens(sign, gam, gs, cc, dd, uu, ii), sign=sign
    )


def readme_GF():
    x = sp.Symbol("x")
    G = sp.Lambda(x, L.to_sympy(relation(GF, "G(x)")[1], {"x": x}))
    F = sp.Lambda(
        x, L.to_sympy(relation(GF, "F(x)")[1], {"x": x}, funcs={"G": G})
    )
    return G, F


def readme_Hx(sign, gam, gs, cc, dd, uu, G, F):
    s = "+" if sign > 0 else "-"
    tokens = h_tokens(sign, gam, gs, cc, dd, uu)
    tokens[f"x_{s}"] = cc * gam**2 / gs**2
    return L.to_sympy(
        relation(HX)[1], tokens, funcs={"G": G, "F": F}, sign=sign
    )


def readme_k(name, a=gp, b=gm):
    if name in ("k_L", "k_U"):
        tex = re_search(
            r"\$(" + name + r" = [^$]+)\$",
            L.line("the kinematic limits $k_L = "),
        ).group(1)
        return L.to_sympy(L.sides(tex)[1], leptons(a, b))
    return L.to_sympy(
        relation(PEAKS)[1], leptons(a, b), sign=1 if name == "k_+" else -1
    )


def integrand_of(display, integral, cross_section):
    rhs = L.parts(display())[0]
    rhs = L.sides(rhs)[1] if "equiv" not in rhs else rhs.split(r"\equiv")[1]
    pre, rest = rhs.split(integral, 1)
    names = (
        r"\sigma(\gamma_{cm})",
        r"\frac{d\sigma}{dk}(k,\gamma_+,\gamma_-,\gamma_{cm})",
    )
    (name,) = [n for n in names if n in rest]
    tokens = {**leptons(), **cm(gcm), "c": c, "S": cross_section}
    return L.to_sympy(pre, tokens) * L.to_sympy(rest.replace(name, "S"), tokens)


def readme_eq50(g_plus, g_minus):
    return L.to_sympy(
        _tex(L.sides(L.parts(EQ50())[0])[1]),
        {
            **leptons(),
            **cm(gcm),
            "r_e": re,
            "G_+": g_plus,
            "G_-": g_minus,
        },
    )


def readme_G(sign, uu=U):
    return L.to_sympy(
        L.sides(L.parts(EQ51())[0])[1],
        h_tokens(sign, gcm, gst, uu=uu),
        sign=sign,
    )


def readme_H58(sign, gam, gs, dd):
    return L.to_sympy(
        L.sides(L.parts(EQ58())[0])[1],
        h_tokens(sign, gam, gs, dd=dd),
        sign=sign,
    )


def readme_eq41():
    p = L.parts(EQ41())
    tokens = {"k": k, r"\gamma_r": g, r"\beta_r": sv_beta(g), "c": c, "r_e": re}
    lo, mid, hi = (s.strip() for s in re_split(r"\\le(?![A-Za-z])", p[1]))
    assert mid == "k", p[1]
    return (
        L.to_sympy(_tex(L.sides(p[0])[1]), tokens),
        L.to_sympy(lo, tokens),
        L.to_sympy(hi, tokens),
    )


def eq55_parts():
    lhs, rhs = relation(EQ55)
    pre, rest = rhs.split(r"\Big\lbrace", 1)
    brace, limits = rest.split(r"\Big\rbrace")
    assert limits == r"_ {\gamma_{cm}^{(L)}}^{\gamma_{cm}^{(U)}}", limits
    return L.to_sympy(pre, {**leptons(), "c": c, "r_e": re}), brace


def _lambdify(args, expr):
    return sp.lambdify(args, expr.subs(UNITS), "mpmath")


def spectrum_function():
    pre, brace = eq55_parts()
    gmax, gmin, gs = readme_eq17(1), readme_eq17(-1), sp.sqrt(readme_gs2())
    sign_c = [readme_cdu(s)[0] for s in (1, -1)]

    def F(bp, bm):
        GS = sp.Symbol("GS")
        hs = {}
        for sign, branch in ((1, bp), (-1, bm)):
            cc, dd, uu = readme_cdu(sign, gs=GS)
            hs[sign] = readme_H(
                sign,
                gcm,
                GS,
                cc,
                dd,
                uu,
                readme_I(sign, cc, uu, gs=GS)[branch],
            )
        expr = L.to_sympy(
            _tex(brace),
            {**leptons(), r"\gamma_{cm}": gcm, "H_+": hs[1], "H_-": hs[-1]},
        )
        return expr.subs(GS, gs)

    args = (gcm, k, gp, gm)
    f = {(bp, bm): _lambdify(args, F(bp, bm)) for bp in (0, 1) for bm in (0, 1)}
    pre_f, gmax_f, gmin_f, gs_f = (
        _lambdify((k, gp, gm), e) for e in (pre, gmax, gmin, gs)
    )
    c_f = [_lambdify((k, gp, gm), e) for e in sign_c]

    def spectrum(kk, a, b):
        up, lo = min(gmax_f(kk, a, b), gs_f(kk, a, b)), gmin_f(kk, a, b)
        if up <= lo:
            return mp.mpf(0)
        branch = tuple(0 if cf(kk, a, b) > 0 else 1 for cf in c_f)
        return pre_f(kk, a, b) * (
            f[branch](up, kk, a, b) - f[branch](lo, kk, a, b)
        )

    return spectrum


@derivation("ann.relations")
def check_relations():
    """gamma_cm and beta_cm of gamma_r follow from eq. 1a, as Svensson gives
    them (p. 328). L(beta_cm) is ln[gamma_r (1 + beta_r)]. The factor
    2 beta_cm gamma_cm^2 of eq. 13 is beta_r gamma_r, that is the factor
    [(v_+.v_-)^2 - 1]^(1/2) of eq. 8."""
    t = lorentz(w1)
    gam, b_cm, l_cm = readme_relations(t)
    y = sp.Symbol("y", positive=True)
    from_1a = sp.solve(L.to_sympy(eq1a()[2], {r"\gamma_{cm}": y}) - t, y)
    assert len(from_1a) == 1, from_1a
    factor = re_search(
        r"the factor \$([^$]+)\$ is \$([^$]+)\$",
        L.line(r"and the factor $2\beta_{cm}\gamma_{cm}^2$ is $"),
    )
    f_cm = L.to_sympy(factor.group(1), cm(gam))
    f_r = L.to_sympy(factor.group(2), {r"\beta_r": sv_beta(t), r"\gamma_r": t})
    p328 = sv_p328(t)
    return [
        exact(
            "gamma_cm = [(gamma_r + 1)/2]^(1/2) solves 2 gamma_cm^2 - 1 "
            "= gamma_r of eq. 1a",
            gam - from_1a[0],
        ),
        exact(
            "beta_cm = [(gamma_r - 1)/(gamma_r + 1)]^(1/2) is the "
            "velocity of that gamma_cm",
            b_cm - sv_beta(gam),
        ),
        exact(
            "both as Svensson gives them (p. 328)",
            (gam - p328[0]) ** 2 + (b_cm - p328[1]) ** 2,
        ),
        exact(
            "L(beta_cm) = ln[(1 + beta_cm)/(1 - beta_cm)] (eq. 18) = "
            "ln[gamma_r (1 + beta_r)]",
            readme_L(b_cm) - l_cm,
        ),
        exact("2 beta_cm gamma_cm^2 = beta_r gamma_r", f_cm - f_r),
        exact(
            "= [(v_+.v_-)^2 - 1]^(1/2) of eq. 8 at v_+.v_- = gamma_r (eq. 1a)",
            f_r - sv_eq8(t),
        ),
        scan_row("p328"),
        scan_eq("8"),
        scan_text(
            "p. 322: the four-velocities gamma(1, beta) and the cosine mu",
            322,
            "are the four-velocities of the positron and the electron",
            "is the interaction-angle cosine",
        ),
    ]


@derivation("ann.gr_limits")
def check_gr_limits():
    """gamma_r^max and gamma_r^min are eq. 1a at mu = -1 and 1,
    gamma_r^min = (gamma_+^2 + gamma_-^2 - 1)/gamma_r^max, and with eq. 1a they
    give eq. 17's limits."""
    prod = L.sides(
        L.inline(
            r"\gamma_r^{\max}\gamma_r^{\min} = "
            r"\gamma_+^2 + \gamma_-^2 - 1"
        )
    )
    grmax, grmin = readme_gr_limit("max"), readme_gr_limit("min")
    direct = L.to_sympy(relation(GRLIM, r"\gamma_r^{\min}")[1], leptons())
    return [
        exact(
            "gamma_r^max = eq. 1a at mu = -1, and gamma_+ gamma_- "
            "(1 - beta_+ beta_-) at mu = 1",
            (
                (grmax - readme_gr_mu(-1)) ** 2
                + (direct - readme_gr_mu(1)) ** 2
            ).subs(AB),
        ),
        exact(
            "gamma_r^max gamma_r^min = gamma_+^2 + gamma_-^2 - 1",
            (grmax * direct - L.to_sympy(prod[1], leptons())).subs(AB),
        ),
        exact(
            "(gamma_+^2 + gamma_-^2 - 1)/gamma_r^max = gamma_r^min",
            (grmin - direct).subs(AB),
        ),
        exact(
            "[(1 + gamma_r^max)/2]^(1/2) and [(1 + gamma_r^min)/2]^(1/2) "
            "= eq. 17's gamma_cm^max and gamma_cm^min",
            (
                (readme_relations(grmax)[0] - readme_eq17(1)) ** 2
                + (readme_relations(grmin)[0] - readme_eq17(-1)) ** 2
            ).subs(AB),
        ),
    ]


@derivation("ann.integrand")
def check_integrand():
    """Eq. 13's integrand in gamma_r is 2 beta_cm gamma_cm^2 times eq. 6
    corrected, and the cross section of the e+e- -> gamma gamma trace. The
    integrand tends to pi r_e^2 for slow particles (eq. 19a)."""
    trace, denominator = ee_gg_trace()
    sigma = sigma_from_trace(trace, denominator)
    textbook = 4 * spin_averaged_M2() * denominator
    on_shell = {EE: GCM, PP: (1 + w1 - 1 / (1 + w1)) / 2}
    t = lorentz(w1)
    left, right = readme_integrand(t)
    e = sp.Symbol("e", positive=True)
    slow = sp.limit(readme_integrand(1 + e)[1], e, 0, "+")
    return [
        exact(
            "the right side = the left, eq. 6 corrected at the gamma_cm of "
            "gamma_r (the page's relations)",
            left - right,
        ),
        exact(
            "the trace (explicit Dirac matrices) = "
            "8 e^4 [p_1.k_2/p_1.k_1 + p_1.k_1/p_1.k_2 + "
            "2(1/p_1.k_1 + 1/p_1.k_2) - (1/p_1.k_1 + 1/p_1.k_2)^2], "
            "the spin-averaged |M|^2 x 4",
            (trace - textbook).subs(on_shell),
        ),
        exact(
            "the right side = 2 beta_cm gamma_cm^2 sigma with sigma = (1/2) "
            "int dOmega <|M|^2>/(64 pi^2 s) E/P from the trace "
            "(e^4 = 16 pi^2 r_e^2)",
            right - (2 * PP * EE * sigma).subs(on_shell),
        ),
        exact(
            "slow particles: -> pi r_e^2 as gamma_r -> 1 (eq. 19a over c)",
            slow - sv_eq19a() / c,
        ),
    ]


def gauss_legendre():
    pin = "There the code takes the integral of eq. 13 with the "
    line = L.line(pin)
    assert L.line(
        r"Where $\beta_+\gamma_+\beta_-\gamma_-$ is below a hundredth of "
        r"$\gamma_r^{\max}$, the brackets at "
        "the two limits nearly cancel."
    )
    n = int(
        re_search(
            re_escape(pin) + r"(\d+)-node Gauss–Legendre rule in \$\\mu\$", line
        ).group(1)
    )
    bound = mp.mpf(
        str(
            sp.N(
                L.to_sympy(
                    re_search(
                        r"whose error is below \$([^$]+)\$ there", line
                    ).group(1),
                    {},
                ),
                20,
            )
        )
    )
    nodes = sympy_gauss_legendre(n, 70)
    gr_, mu = sp.Symbol("gamma_r", positive=True), sp.Symbol("mu", real=True)
    integrand = _lambdify((gr_,), readme_integrand(gr_)[1])
    at_node = _lambdify(
        (mu, gp, gm),
        L.to_sympy(
            L.sides(L.inline(NODES))[1],
            {
                r"\gamma_r^{\max}": readme_gr_limit("max"),
                r"\gamma_r^{\min}": readme_gr_limit("min"),
                r"\mu": mu,
            },
        ),
    )
    rate = _lambdify((gp, gm), readme_rate())
    r, worst = rng(7), mp.mpf(0)
    with mp.workdps(60):
        mus, ws = ([mp.mpf(str(v)) for v in q] for q in nodes)
        for i in range(40):
            a = mp.mpf(10) ** mp.mpf(r.uniform(0.0005, 8))
            f = (
                mp.mpf(10) ** -2
                if i % 4 == 0
                else mp.mpf(10) ** mp.mpf(r.uniform(-12, -2))
            )
            bm = f * a / (mp.sqrt(a * a - 1) * (1 - f))
            if bm >= 1:
                continue
            b = 1 / mp.sqrt(1 - bm * bm)
            mean = sum(
                wq * integrand(at_node(mq, a, b)) for mq, wq in zip(mus, ws)
            ) / (2 * a * b)
            worst = worst_of((worst, abs(mean / rate(a, b) - 1)))
    return Result(
        f"the {n}-node Gauss-Legendre rule in mu for eq. 13 = eq. 18 to below "
        f"{mp.nstr(bound, 2)}",
        worst < bound,
        f"numeric: largest rel. error {mp.nstr(worst, 3)} (60 digits)",
    )


@derivation("ann.quadrature")
def check_quadrature():
    """The code's 8-node rule gives eq. 13 to the page's 1e-30 where
    beta_+ gamma_+ beta_- gamma_- is below a hundredth of gamma_r^max. At the
    nodes of the rule, gamma_r is eq. 1a's."""
    mu = sp.Symbol("mu", real=True)
    # The page writes "$\gamma_r$ $= ...$" in two spans.
    lhs, rhs = L.sides(L.after(r"At its nodes, $\gamma_r$ $"))
    nodes = L.to_sympy(
        rhs,
        {
            r"\gamma_r^{\max}": readme_gr_limit("max"),
            r"\gamma_r^{\min}": readme_gr_limit("min"),
            r"\mu": mu,
        },
    )
    return [
        exact(
            "gamma_r at the nodes = eq. 1a's gamma_+ gamma_- "
            "(1 - beta_+ beta_- mu)",
            (nodes - readme_gr_mu(mu)).subs(AB),
        ),
        gauss_legendre(),
    ]


@derivation("ann.series")
def check_series():
    """The series of L(beta_cm)/(beta_r gamma_r) at gamma_r = 1, and the size of
    the first term that the code leaves out."""
    e = sp.Symbol("e", positive=True)

    def terms():
        lhs, rhs = relation(SERIES)
        assert lhs == r"\frac{L(\beta_{cm})}{\beta_r\gamma_r}" and rhs.endswith(
            r" - \ldots"
        ), (lhs, rhs)
        return L.to_sympy(rhs[: -len(r" - \ldots")], {r"\gamma_r": 1 + e})

    l_cm = readme_relations(1 + e)[2]
    ratio = l_cm / (sv_beta(1 + e) * (1 + e))
    series = sp.series(ratio, e, 0, 3).removeO()
    line = L.line(
        "the code takes the first two terms of the series of the "
        "ratio in the bracket"
    )
    near = L.to_sympy(
        re_search(r"For \$\\gamma_r\$ within \$([^$]+)\$ of 1", line).group(1),
        {},
    )
    left_out = L.to_sympy(
        re_search(
            r"the first term it leaves out is below \$([^$]+)\$",
            L.line("and the first term it leaves out is below $"),
        ).group(1),
        {},
    )
    two = sp.lambdify(
        e,
        sp.expand(terms()).coeff(e, 0) + sp.expand(terms()).coeff(e, 1) * e,
        "mpmath",
    )
    exact_ratio = sp.lambdify(e, ratio, "mpmath")
    with mp.workdps(50):
        at, left_out = (mp.mpf(str(sp.N(q, 30))) for q in (near, left_out))
        dev = abs(exact_ratio(at) - two(at))
    return [
        exact(
            "L(beta_cm)/(beta_r gamma_r) at gamma_r = 1 + e = 1 - e/3 + "
            "2e^2/15 + O(e^3)",
            sp.expand(terms() - series),
        ),
        Result(
            f"at gamma_r - 1 = {near}, the two terms are within "
            f"{mp.nstr(left_out, 2)}",
            dev < left_out,
            f"numeric: {mp.nstr(dev, 3)} (50 digits)",
        ),
    ]


FP, FM = sp.Function("f_+"), sp.Function("f_-")
NP, NM = sp.symbols("n_p n_m", positive=True)
SV = sp.Function("V")
AN, BN = sp.symbols("A B", positive=True)


def readme_sinks(which):
    lhs, rhs = relation(SINKS, r"\frac{d\dot n_+}{d\gamma_" + which + "}")
    other = "-" if which == "+" else "+"
    head, body = rhs.split(r"\int_1^\infty d\gamma_" + other + r"\thinspace ")
    tokens = {
        "n_+": NP,
        "n_-": NM,
        r"\gamma_+": gp,
        r"\gamma_-": gm,
        r"\overline{v\sigma}(\gamma_+,\gamma_-)": SV(gp, gm),
    }
    funcs = {"f_+": FP, "f_-": FM}
    return L.to_sympy(head, tokens, funcs), L.to_sympy(body, tokens, funcs)


def on_lines(expr, a, b):
    return (
        expr.subs({gp: a, gm: b})
        .replace(FP, lambda z: AN / NP if z == a else 0)
        .replace(FM, lambda z: BN / NM if z == b else 0)
    )


@derivation("ann.sinks")
def check_sinks():
    """The annihilations per unit gamma_+ and per unit gamma_- are the
    integrands of eq. 14's outer integral in either order. On lines, they
    remove one positron and one electron per annihilation."""
    theirs = sv_eq14(FP, FM, SV, NP, NM)
    out = []
    for which in ("+", "-"):
        head, body = readme_sinks(which)
        out.append(
            exact(
                f"d n_dot_+/d gamma_{which} times its integrand = "
                "eq. 14's double integrand (any f_+-, vsigma)",
                head * body - theirs,
            )
        )
    a, b = lorentz(w1), lorentz(w2)
    removed = [on_lines(sp.Mul(*readme_sinks(w)), a, b) for w in ("+", "-")]
    out.append(
        exact(
            "lines (A at gamma_1, B at gamma_2): positrons removed = "
            "electrons removed = A B vsigma(gamma_1, gamma_2), "
            "the annihilations of eq. 14",
            sum((q - AN * BN * SV(a, b)) ** 2 for q in removed),
        )
    )
    return out


def readme_counts(a, b):
    tokens = {
        r"\overline{v\sigma}(\gamma_+,\gamma_-)": 1,
        r"\gamma_+": a,
        r"\gamma_-": b,
    }
    return (
        L.to_sympy(relation(NORM, r"\int\overline")[1], tokens),
        L.to_sympy(relation(NORM, r"\int k")[1], tokens),
    )


@derivation("ann.norm")
def check_norm():
    """The quoted eq. 55 integrates to 2 vsigma photons with the energy
    (gamma_+ + gamma_-) vsigma. So each annihilation makes two photons with
    the energy of the pair that it removes."""
    spec = spectrum_function()
    rate = _lambdify((gp, gm), readme_rate(ends="gamma_r"))
    ks = {
        n: _lambdify((gp, gm), readme_k(n))
        for n in ("k_L", "k_-", "k_+", "k_U")
    }
    pairs = [
        (mp.mpf(a), mp.mpf(b))
        for a, b in (
            (1.5, 1.02),
            (3, 7),
            (20, 2.5),
            (1e3, 30),
            (1e4, 1e4 * 1.1),
        )
    ]
    # This is the tolerance of verify.numeric at 30 digits.
    digits, tol = 30, mp.mpf(10) ** -20
    with mp.workdps(digits):
        integrals = []
        for a, b in pairs:
            nodes = sorted(f(a, b) for f in ks.values())
            integrals.append(
                (
                    mp.quad(lambda kk: spec(kk, a, b), nodes),
                    mp.quad(lambda kk: kk * spec(kk, a, b), nodes),
                )
            )

    factors = [_lambdify((gp, gm), q) for q in readme_counts(gp, gm)]
    with mp.workdps(digits):
        number, energy = [
            [
                abs(q[i] / (factors[i](a, b) * rate(a, b)) - 1)
                for (a, b), q in zip(pairs, integrals)
            ]
            for i in (0, 1)
        ]
    figure = mp.mpf(
        str(
            sp.N(
                L.to_sympy(
                    re_search(
                        r"photon number and energy above, "
                        r"to \$([^$]+)\$ in a 30-digit quadrature",
                        L.line("in a 30-digit quadrature"),
                    )
                    .group(1)
                    .replace(r"\times", r"\cdot"),
                    {},
                ),
                20,
            )
        )
    )
    worst = worst_of(number + energy)
    a, b = lorentz(w1), lorentz(w2)
    n_photons, e_photons = (AN * BN * q * SV(a, b) for q in readme_counts(a, b))
    removed = [on_lines(sp.Mul(*readme_sinks(w)), a, b) for w in ("+", "-")]
    return (
        [
            scan_eq("21"),
            scan_text(
                "p. 331: the integral of eq. 55 over k, divided by 2, against "
                "eq. 18",
                331,
                "the result of numerically integrating equation (55) over k and "
                "dividing by 2 is in excellent agreement with",
            ),
        ]
        + [
            Result(
                what,
                worst_of(errs) <= tol,
                f"numeric: quadrature ({digits} digits) within "
                f"{mp.nstr(worst_of(errs), 3)} for 5 pairs, gamma 1.02 to 1.1e4 "
                f"(tolerance {mp.nstr(tol, 1)})",
            )
            for what, errs in (
                ("photon number = 2 vsigma (eq. 18)", number),
                ("photon energy = (gamma_+ + gamma_-) vsigma", energy),
            )
        ]
        + [
            Result(
                f"the page's figure {mp.nstr(figure, 2)} is the largest of "
                "these, rounded",
                mp.nstr(worst, 2) == mp.nstr(figure, 2),
                f"numeric: {mp.nstr(worst, 3)}",
            ),
            exact(
                "lines: photons made = 2 x the annihilations "
                "(the positrons removed)",
                n_photons - 2 * removed[0],
            ),
            exact(
                "their energy = gamma_1 (positrons removed) + gamma_2 "
                "(electrons removed)",
                e_photons - a * removed[0] - b * removed[1],
            ),
        ]
    )


@derivation("ann.eq30")
def check_eq30():
    """k_max k_min = gamma_cm^2 and k_max + k_min = gamma_+ + gamma_- follow
    from eqs. 2a and 29 as quoted."""
    gc_tex = L.sides(
        L.inline(r"\gamma_c = (\gamma_+ + \gamma_-)/(2\gamma_{cm})")
    )[1]
    k29 = L.after("between $k_{\\min}$ and $k_{\\max}$, which are $")
    gc = L.to_sympy(gc_tex, {**leptons(), r"\gamma_{cm}": gcm})

    def energies():  # The upper sign of the page's -+ gives k_min.
        return [
            L.to_sympy(
                k29,
                {r"\gamma_{cm}": gcm, r"\gamma_c": gc, r"\beta_c": sv_beta(gc)},
                sign=s,
            )
            for s in (1, -1)
        ]

    kmin, kmax = energies()

    p1, p2 = (
        relation(EQ30, r"k_{\max}k_{\min}"),
        relation(EQ30, r"k_{\max} +"),
    )
    tokens = {
        r"k_{\max}": kmax,
        r"k_{\min}": kmin,
        r"\gamma_{cm}": gcm,
        **leptons(),
    }
    rel = [
        L.to_sympy(s[0], tokens) - L.to_sympy(s[1], tokens) for s in (p1, p2)
    ]
    v = {gcm: sp.Symbol("q", positive=True)}
    return [
        scan_eq("2a"),
        scan_text(
            "the row of eq. 29 on p. 326, between the words before it and "
            "the words before eq. 30 (the text has (^) for its number)",
            326,
            "From equation (Id) kmax“ 7cm7c(l ßc) and kmin ßc) • (^) "
            "The product and sum of",
        ),
        scan_eq("30"),
        exact("gamma_c = eq. 2a", gc - sv_gc(gcm)),
        exact(
            "k_min, k_max = eq. 29",
            (kmin - sv_eq29(-1, gcm)) ** 2 + (kmax - sv_eq29(1, gcm)) ** 2,
        ),
        exact(
            "k_max k_min = gamma_cm^2 (gamma_c^2 (1 - beta_c^2) = 1)",
            sp.simplify(rel[0].subs(v)),
        ),
        exact(
            "k_max + k_min = gamma_+ + gamma_- (2 gamma_cm gamma_c)",
            sp.simplify(rel[1].subs(v)),
        ),
    ]


@derivation("ann.k_stable")
def check_k_stable():
    """gamma(1 - beta) = 1/[gamma(1 + beta)]: the page's k_L, k_U and k_+-
    without the cancellation in 1 - beta."""
    gv = lorentz(w1)
    tokens = {r"\gamma": gv, r"\beta": sv_beta(gv)}

    lhs, rhs = L.sides(L.after("and $k_U$ with $"))
    cancels = L.to_sympy(L.after("which avoids the cancellation in $"), tokens)
    return [
        exact(
            "gamma(1 - beta) = 1/[gamma(1 + beta)], as gamma^2 "
            "(1 - beta^2) = 1",
            L.to_sympy(lhs, tokens) - L.to_sympy(rhs, tokens),
        ),
        exact(
            "the factor the page names, 1 - beta, is the one of "
            "gamma(1 - beta)",
            L.to_sympy(lhs, tokens) - gv * cancels,
        ),
    ]


@derivation("ann.u_zero")
def check_u_zero():
    """u_+- is real and vanishes only at gamma_cm = gamma_cm* for k = gamma_-+,
    where the second term of H_+- tends to 0."""
    kk = L.to_sympy(L.sides(L.inline(r"k = \gamma_\mp"))[1], leptons(), sign=1)
    cc, dd, uu = readme_cdu(1)
    gs = sp.sqrt(readme_gs2(kk))
    bracket = L.to_sympy(
        L.between(relation(HLINE)[1], r"+ \left[", r"\right]\frac{1}{u_\pm}"),
        h_tokens(1, gcm, gs, cc.subs(k, kk), dd.subs(k, kk)),
        sign=1,
    )
    least = L.to_sympy(
        L.after(r"On the range of the integral, $c_\pm$ is at least $"), {}
    )
    return [
        scan_text(
            "p. 331: the second term of H_+- gives nothing at the upper "
            "limit, although u_+- = 0",
            331,
            "Note that the second term in H± (eq. [56]) gives a zero "
            "contribution at",
        ),
        Result(
            f"c_+ is at least {least} (its minimum over k, at k = gamma_-)",
            sp.minimum(cc, k) == least and cc.subs(k, gm) == least,
            f"exact: minimum {sp.minimum(cc, k)}",
        ),
        exact(
            "u_+^2 - (gamma_cm*^2 - gamma_cm^2) = (c_+ + 1) gamma_cm^2 and "
            "c_+ + 1 = (gamma_- - k)^2: u_+ is real, and zero only at "
            "gamma_cm = gamma_cm* with c_+ = -1",
            sp.expand(uu**2 - (gst**2 - gcm**2) - (gm - k) ** 2 * gcm**2),
        ),
        exact(
            "at k = gamma_-, the bracket of the second term of H_+ is "
            "(gamma_cm*^2 - gamma_cm^2)/(gamma_cm gamma_cm*^2) = "
            "u_+^2/(gamma_cm gamma_cm*^2): the term, "
            "u_+/(gamma_cm gamma_cm*^2), tends to 0",
            bracket - (gs**2 - gcm**2) / (gcm * gs**2),
        ),
    ]


def readme_primitives(gv=g):
    tokens = {
        "k": k,
        r"\gamma_r": gv,
        r"\beta_r": sv_beta(gv),
        "c": c,
        "r_e": re,
    }
    return tuple(L.to_sympy(relation(d)[1], tokens) for d in (PRIM_P, PRIM_E))


def rest_rate():
    """The page's eq. 18 as gamma_- -> 1 is its c beta_r sigma(gamma_cm)
    (Svensson p. 328)."""
    rate = _lambdify((gp, gm), readme_rate())
    rel = L.sides(L.inline(r"= c\beta_r\sigma(\gamma_{cm})"))[1]
    rest = _lambdify(
        (g,),
        L.to_sympy(
            rel,
            {
                "c": c,
                r"\beta_r": sv_beta(g),
                r"\gamma_{cm}": readme_relations(g)[0],
            },
            funcs={r"\sigma": page_sigma},
        ),
    )
    r, worst = rng(9), mp.mpf(0)
    with mp.workdps(60):
        for _ in range(8):
            gam = log_uniform(r, 1.01, 1e6)
            worst = worst_of(
                (worst, abs(rate(gam, 1 + mp.mpf(10) ** -30) / rest(gam) - 1))
            )
    return Result(
        "eq. 18 at (gamma_r, 1 + 1e-30) = c beta_r sigma(gamma_cm), 8 gamma_r "
        "from 1.01 to 1e6",
        worst < 1e-20,
        f"numeric: largest rel. difference {mp.nstr(worst, 3)} (60 digits)",
    )


@derivation("ann.rest_primitives")
def check_rest_primitives():
    """The code's primitives P(k) and E(k) of eq. 41: their derivatives, their
    totals, 1 + gamma_r - k_U = k_L and the logarithms between the ends of a
    segment."""
    gv = lorentz(w1)
    spec, lo, hi = (q.subs(g, gv) for q in readme_eq41())
    P, E = readme_primitives(gv)
    rel = L.sides(L.inline(r"= c\beta_r\sigma(\gamma_{cm})"))[1]
    rate1 = L.to_sympy(
        rel,
        {
            "c": c,
            r"\beta_r": sv_beta(gv),
            r"\gamma_{cm}": readme_relations(gv)[0],
        },
        funcs={r"\sigma": page_sigma},
    )
    totals = re_search(
        r"they give \$([^$]+)\$ photons with the energy \$([^$]+)\$",
        L.line("Over the whole range, they give $"),
    )
    R1 = sp.Symbol("R1")
    n_tot, e_tot = (
        L.to_sympy(s, {r"\overline{v\sigma}(\gamma_r, 1)": R1, r"\gamma_r": gv})
        for s in totals.groups()
    )
    top = L.sides(L.inline(r"1 + \gamma_r - k_U = k_L"))
    GR, KH, Q1, Q2 = sp.symbols("G_r k_hi q_1 q_2", positive=True)
    term = L.to_sympy(
        L.between(L.line("terms become $"), "Their $", "$"),
        {r"\gamma_r": GR, "k": k},
    )
    ratio = L.to_sympy(
        L.after("terms become $"),
        {r"\gamma_r": GR, r"k_{\rm hi}": KH, r"k_{\rm lo}": sp.Symbol("k_lo")},
    )
    on_segment = {GR: KH + Q1 - 1, sp.Symbol("k_lo"): KH + Q1 - Q2}
    return [
        scan_text(
            "p. 328: the integral of eq. 41 over k, times 1/2, is the rate "
            "on a particle at rest",
            328,
            "By integrating equation (41) over k and multiplying by",
            "to account for the two final photon states, we get",
        ),
        exact("dP/dk = eq. 41 (the quote)", sp.diff(P, k) - spec),
        exact("dE/dk = k times eq. 41", sp.diff(E, k) - k * spec),
        exact(
            "P(k_U) - P(k_L) = 2 vsigma(gamma_r, 1), with vsigma(gamma_r, "
            "1) = c beta_r sigma(gamma_cm)",
            P.subs(k, hi) - P.subs(k, lo) - n_tot.subs(R1, rate1),
        ),
        exact(
            "E(k_U) - E(k_L) = (1 + gamma_r) vsigma(gamma_r, 1)",
            E.subs(k, hi) - E.subs(k, lo) - e_tot.subs(R1, rate1),
        ),
        exact(
            "1 + gamma_r - k_U = k_L (eq. 41's range)",
            L.to_sympy(top[0], {r"\gamma_r": gv, "k_U": hi})
            - L.to_sympy(top[1], {"k_L": lo}),
        ),
        exact(
            "the ln(1 + gamma_r - k) terms between k_lo and k_hi: "
            "ln[(1 + gamma_r - k_hi)/(1 + gamma_r - k_lo)]",
            (term.subs(k, KH) - term.subs(k, sp.Symbol("k_lo")) - ratio).subs(
                on_segment
            ),
        ),
        rest_rate(),
    ]


@derivation("ann.GF")
def check_GF():
    """The page's G and F are analytic at x = 0, with G(0) = 1 and
    F(0) = 1/3."""

    def analytic(name, f, at0):
        x = sp.Symbol("x")
        s = sp.series(f(x), x, 0, 6).removeO()
        return Result(
            f"{name} is analytic at x = 0 with {name}(0) = {at0} (its "
            "series to x^5 is a polynomial)",
            s.is_polynomial(x) and s.subs(x, 0) == at0,
            "sympy series",
        )

    G, F = readme_GF()
    return [analytic("G", G, 1), analytic("F", F, sp.Rational(1, 3))]


@derivation("ann.Hx")
def check_Hx():
    """The page's H_+- in x = c gamma_cm^2 / gamma_cm*^2 is eq. 56 for c < 0,
    and eq. 56 less (2 + (1 - gamma_cm*^2) / c) ln(gamma_cm*) / c^(1/2) (no
    gamma_cm) for c > 0. At c = 0, it is eq. 58."""
    out = []
    G, F = readme_GF()
    r = rng(11)
    pts = []
    for _ in range(12):
        gs_ = log_uniform(r, 1.5, 1e3)
        pts.append(
            (
                1 + (gs_ - 1) * mp.mpf(r.random()),
                gs_,
                mp.sqrt(log_uniform(r, 1e-6, 0.9)),
                (gs_**2 + 1) * mp.mpf(r.random()) * 4,
            )
        )
    args = (gcm, gst, cp, D)

    def ours(branch):
        cc = BRANCHES[branch][2]
        uu = sp.sqrt(cc * gcm**2 + gst**2)
        return _lambdify(args, readme_Hx(1, gcm, gst, cc, D, uu, G, F))

    for branch, name, cc in BRANCHES:
        uu = sp.sqrt(cc * gcm**2 + gst**2)
        theirs = sv_H(gcm, gst, cc, D, uu, sv_I(cc, uu)[branch])
        if branch == 0:
            theirs -= (2 + (1 - gst**2) / cc) * sp.log(gst) / sp.sqrt(cc)
        out.append(
            numeric(
                "H_+ of the page = eq. 56"
                + (" less the term without gamma_cm" if branch == 0 else "")
                + f" ({name}, |c| from 1e-6 to 0.9)",
                ours(branch),
                _lambdify(args, theirs),
                pts,
                dps=80,
                tol=mp.mpf(10) ** -40,
            )
        )
    one, third = (
        sp.Lambda(sp.Symbol("x"), 1),
        sp.Lambda(sp.Symbol("x"), sp.Rational(1, 3)),
    )
    for sign, s in ((1, "+"), (-1, "-")):
        out.append(
            exact(
                f"H_{s} of the page at c = 0 (G(0) = 1, F(0) = 1/3, ann.GF) "
                "= eq. 58",
                readme_Hx(sign, gcm, gst, 0, D, gst, one, third)
                - sv_H58(gcm, gst, D),
            )
        )
    return out


# --- the transcribed equations, read from the scan ---
BORN = "Then the Born approximation is valid and Coulomb corrections"


@derivation("ann.eq6")
def check_eq6():
    """The scan has eq. 6 on p. 323, and the range of the Born approximation
    on p. 322.
    The text of the PDF does not hold the form of this equation. So no check
    reads the misprint of its logarithm from the scan."""
    return [
        scan_eq("6"),
        scan_text(
            "the sentence after eq. 6 follows its number",
            323,
            "(6) The cross section is expressed in terms of",
        ),
        scan_text(
            "p. 322: the Born approximation, for velocities above alpha c",
            322,
            "Only particle velocities",
            BORN,
        ),
    ]


@derivation("ann.eq1a")
def check_eq1a():
    """The page's eq. 1a is the row that the text of the scan holds on
    p. 322."""
    angle, cm_form = scan_forms("1a")
    return [
        scan_eq("1a"),
        scan_row("1a"),
        exact(
            "the row's gamma_+ gamma_- (1 - beta_+ beta_- mu) and "
            "2 gamma_cm^2 - 1 = the page's",
            (
                (angle - readme_gr_mu(SCAN_MU)) ** 2
                + (cm_form - L.to_sympy(eq1a()[2], {r"\gamma_{cm}": gcm})) ** 2
            ).subs(AB),
        ),
    ]


@derivation("ann.eq13")
def check_eq13():
    """The scan has eq. 13 on p. 324."""
    # The text of the PDF does not hold the form of this equation.
    return [scan_eq("13")]


@derivation("ann.eq16")
def check_eq16():
    """The scan has eq. 16 on p. 324. The page's eq. 16 is its eq. 13 with
    gamma_cm for mu: eq. 1a gives d mu, and mu = 1 is the lower limit."""
    # The text of the PDF does not hold the form of this equation.
    S = sp.Symbol("S", positive=True)
    old = integrand_of(EQ13, r"\int_{-1}^{1}\frac{d\mu}{2}", S) / 2
    new = integrand_of(
        EQ16,
        r"\int_{\gamma_{cm}^{\min}}^{\gamma_{cm}^{\max}}d\gamma_{cm}",
        S,
    )
    mu = sp.Symbol("mu", real=True)
    angle, cm_form = eq1a()[1:3]
    product = L.to_sympy(angle, {**leptons(), r"\mu": mu})
    form = L.to_sympy(cm_form, {r"\gamma_{cm}": gcm})
    dmu = -sp.diff(form, gcm) / sp.diff(product, mu)
    return [
        scan_eq("16"),
        exact(
            "eq. 13's integrand times -d mu/d gamma_cm = eq. 16's",
            (old * dmu / S - new / S).subs({**AB, gcm: lorentz(w1)}),
        ),
    ]


@derivation("ann.eq17")
def check_eq17():
    """The page's eq. 17a is the row that the text of the scan holds on
    p. 324, with 1/2 for the fraction that the text does not hold. The two
    products of eq. 17b are the row's."""
    (upper,) = scan_forms("17a")
    (products,) = scan_forms("17b")
    upper = upper.subs(SCAN_HALF, sp.Rational(1, 2))
    return [
        scan_eq("17a"),
        scan_eq("17b"),
        scan_row("17a"),
        scan_row("17b"),
        exact(
            "the row of eq. 17a, squared = the page's gamma_cm^max and the "
            "transcription, squared",
            (
                (upper**2 - readme_eq17(1) ** 2) ** 2
                + (upper**2 - sv_gcm(1) ** 2) ** 2
            ).subs(AB),
        ),
        exact(
            "the products of the row of eq. 17b, gamma_+ gamma_- - gamma_+ "
            "gamma_- beta_+ beta_-, = 2 (gamma_cm^min)^2 - 1 of the page and "
            "of the transcription",
            (
                (products - 2 * readme_eq17(-1) ** 2 + 1) ** 2
                + (products - 2 * sv_gcm(-1) ** 2 + 1) ** 2
            ).subs(AB),
        ),
    ]


@derivation("ann.eq18")
def check_eq18():
    """The scan has eq. 18 on p. 324 and eq. 19a on p. 325. The page's L(beta)
    is the row that the text of the scan holds after eq. 18. The page's eq. 18
    is the integral of its eq. 16 with its corrected eq. 6."""
    # The text of the PDF does not hold the form of eqs. 18 and 19a.
    (log_form,) = scan_forms("L")
    pre, bracket = readme_eq18()
    S = sp.Symbol("S", positive=True)
    eq16 = integrand_of(
        EQ16,
        r"\int_{\gamma_{cm}^{\min}}^{\gamma_{cm}^{\max}}d\gamma_{cm}",
        S,
    )
    slope = L.to_sympy(
        L.inline(
            r"4\beta_{cm}\gamma_{cm}^3\sigma(\gamma_{cm})/(\pi r_e^2)"
        ).replace(r"\sigma(\gamma_{cm})", "S"),
        {**cm(gcm), "S": page_sigma(gcm), "r_e": re},
    )
    at = {gcm: lorentz(w1)}
    return [
        scan_eq("18"),
        scan_row("L"),
        exact(
            "the row's ln[(1 + beta)/(1 - beta)] = the page's L(beta)",
            (log_form - readme_L(SCAN_BETA)).subs(SCAN_BETA, sv_beta(GCM)),
        ),
        exact(
            "the derivative of eq. 18's bracket = the page's 4 beta_cm "
            "gamma_cm^3 sigma/(pi r_e^2), with eq. 6 corrected",
            (sp.diff(bracket(gcm), gcm) - slope).subs(at),
        ),
        exact(
            "times eq. 18's factor, it is eq. 16's integrand",
            (pre * slope - eq16.subs(S, page_sigma(gcm))).subs({**AB, **at}),
        ),
        scan_eq("19a"),
    ]


@derivation("ann.eq14")
def check_eq14():
    """The scan has eqs. 14 and 15 on p. 324."""
    # The text of the PDF does not hold the form of these equations.
    return [scan_eq("14"), scan_eq("15")]


@derivation("ann.eq25")
def check_eq25():
    """The scan has eqs. 23 to 25 on p. 325, and eq. 37 on p. 327."""
    # The text of the PDF does not hold the form of these equations.
    return [scan_eq(key) for key in ("23", "24", "25", "37")]


@derivation("ann.eq31")
def check_eq31():
    """The page's eq. 31 is the row that the text of the scan holds on
    p. 326."""
    return [
        scan_eq("31"),
        scan_row("31"),
        exact(
            "the row's k (gamma_+ + gamma_- - k) = the page's gamma_cm*^2",
            readme_gs2() - sv_gstar2(),
        ),
    ]


@derivation("ann.eq32")
def check_eq32():
    """The scan has eq. 32 on p. 326. Its text holds the minimum of the
    upper limit and the lower limit."""
    # The check reads these rows, but it does not parse them: the text has
    # yJU) and yJL) for the two left sides.
    return [
        scan_eq("32"),
        scan_text(
            "the row of eq. 32: min[gamma_cm^max, gamma_cm*], and "
            "gamma_cm^min before the number",
            326,
            "= min [ycmmax, ycm*] and",
            "= ycmmin, (32)",
        ),
    ]


@derivation("ann.kLU")
def check_kLU():
    """The page's k_L is the row of eq. 33d that the text of the scan holds on
    p. 326, with 1/2 for the fraction that the text does not hold."""
    # The text of the PDF does not hold the form of eq. 33a: it has i for 1
    # and for 1/2, and no left side.
    (lower,) = scan_forms("33d")
    return [
        scan_eq("33a"),
        scan_eq("33d"),
        scan_row("33d"),
        exact(
            "the row of eq. 33d = the page's k_L",
            (lower.subs(SCAN_HALF, sp.Rational(1, 2)) - readme_k("k_L")).subs(
                AB
            ),
        ),
    ]


@derivation("ann.peaks")
def check_peaks():
    """The scan has eqs. 33b and 33c on p. 326. On p. 331 it has the peaks at
    k_+ and k_- and the symmetry about k_T."""
    # The text of the PDF does not hold the form of these equations.
    return [
        scan_eq("33b"),
        scan_eq("33c"),
        scan_text(
            "p. 331: the emissivity peaks at k_+ and k_-, and the spectrum "
            "is symmetric about k_T",
            331,
            "i) The emissivity peaks at k+ and",
            "Thus the spectrum is symmetrical around kT",
        ),
    ]


@derivation("ann.eq26")
def check_eq26():
    """The scan has eq. 26 on p. 325."""
    # The text of the PDF does not hold the form of this equation.
    return [scan_eq("26")]


@derivation("ann.eq50")
def check_eq50():
    """The scan has eq. 50 on p. 330."""
    # The text of the PDF does not hold the form of this equation.
    return [scan_eq("50")]


@derivation("ann.eq51")
def check_eq51():
    """The scan has eq. 51 on p. 330."""
    # The text of the PDF does not hold the form of this equation.
    return [scan_eq("51")]


@derivation("ann.cdu")
def check_cdu():
    """The page's u_+- and c_+- are the rows of eqs. 53 and 54 that the text
    of the scan holds on p. 330."""
    # The text of the PDF does not hold the form of eq. 52.
    (root,) = scan_forms("53")
    (square,) = scan_forms("54")
    out = [scan_eq(key) for key in ("52", "53", "54")]
    out += [scan_row("53"), scan_row("54")]
    for sign, other in ((1, gm), (-1, gp)):
        cc, _, uu = readme_cdu(sign)
        theirs = sv_cdu(sign)
        out.append(
            exact(
                f"the rows of eqs. 53 and 54 = the page's and the "
                f"transcription's u and c (sign {sign:+d}, squared for u)",
                (root.subs(C, cc) ** 2 - uu**2) ** 2
                + (root.subs(C, theirs[0]) ** 2 - theirs[2] ** 2) ** 2
                + (square.subs(SCAN_OTHER, other) - cc) ** 2
                + (square.subs(SCAN_OTHER, other) - theirs[0]) ** 2,
            )
        )
    return out


@derivation("ann.eq55")
def check_eq55():
    """The scan has eq. 55 on p. 330, and its three tests on p. 331. The page's
    eq. 55 is the integral of its eq. 26 with its eq. 50. The square root of
    its brace has the derivative of the first term of eq. 50, and
    dH_+-/d gamma_cm = G_+-. Eq. 55 is symmetric and tends to eq. 41."""
    # The text of the PDF does not hold the form of this equation.
    pre, brace = eq55_parts()
    S = sp.Symbol("S", positive=True)
    hp, hm, g_p, g_m = sp.symbols("H_p H_m G_p G_m", real=True)
    root = L.to_sympy(
        _tex(brace),
        {**leptons(), r"\gamma_{cm}": gcm, "H_+": hp, "H_-": hm},
    )
    eq26 = integrand_of(
        EQ26, r"\int_{\gamma_{cm}^{(L)}}^{\gamma_{cm}^{(U)}}d\gamma_{cm}", S
    )
    slope = (
        sp.diff(root, gcm) + g_p * sp.diff(root, hp) + g_m * sp.diff(root, hm)
    )
    derivatives = []
    for sign, s in ((1, "+"), (-1, "-")):
        # u^2 = c gamma_cm^2 + gamma_cm*^2, and I has the derivative 1/u
        # (ann.I).
        h = readme_H(sign, gcm, gst, C, D, U, I_)
        total = (
            sp.diff(h, gcm)
            + sp.diff(h, U) * C * gcm / U
            + sp.diff(h, I_) / U
            - readme_G(sign)
        )
        derivatives.append(
            exact(
                f"dH_{s}/d gamma_cm = G_{s} (eqs. 56, 53 and 51)",
                sp.numer(sp.together(total)).subs(C, (U**2 - gst**2) / gcm**2),
            )
        )
    spec = spectrum_function()
    at_rest = [_lambdify((k, g), e) for e in readme_eq41()]
    with mp.workdps(60):
        near, swapped = [], []
        for gr in (mp.mpf("1.3"), mp.mpf(4), mp.mpf(300)):
            lo, hi = at_rest[1](1, gr), at_rest[2](1, gr)
            for part in (0.1, 0.4, 0.8):
                kk = lo + (hi - lo) * mp.mpf(part)
                near.append(
                    spec(kk, gr, 1 + mp.mpf(10) ** -24) / at_rest[0](kk, gr) - 1
                )
                swapped.append(
                    spec(kk, gr, mp.mpf(2)) - spec(kk, mp.mpf(2), gr)
                )
        near, swapped = (
            worst_of([abs(q) for q in qs]) for qs in (near, swapped)
        )
    return [
        exact(
            "eq. 55's factor times the derivative of its brace = eq. 26 with "
            "eq. 50",
            (pre * slope - eq26.subs(S, readme_eq50(g_p, g_m))).subs(
                {**AB, gcm: lorentz(w1)}
            ),
        ),
        *derivatives,
        Result(
            "eq. 55 tends to eq. 41 as gamma_- tends to 1",
            near < mp.mpf(10) ** -10,
            f"numeric: {mp.nstr(near, 3)} at gamma_- - 1 = 1e-24, 9 points",
        ),
        Result(
            "eq. 55 is symmetric in gamma_+ and gamma_-",
            swapped < mp.mpf(10) ** -40,
            f"numeric: {mp.nstr(swapped, 3)} (60 digits)",
        ),
        scan_eq("55"),
        scan_text(
            "p. 331: the symmetry, the limit of eq. 41 and the integral "
            "over k against eq. 18",
            331,
            "The expected symmetry during the transformation",
            "A numerical evaluation shows that equation (55) approaches "
            "equation (41)",
            "the result of numerically integrating equation (55) over k and "
            "dividing by 2 is in excellent agreement with",
        ),
    ]


@derivation("ann.H")
def check_H():
    """The scan has eq. 56 on p. 330. The page's H_+- is the transcription
    from which ann.Hx starts. ann.eq55 takes its derivative."""
    # The text of the PDF does not hold the form of this equation.
    return [scan_eq("56")] + [
        exact(
            f"the page's H of the sign {sign:+d} = the transcription",
            readme_H(sign, gcm, gst, C, D, U, I_) - sv_H(gcm, gst, C, D, U, I_),
        )
        for sign in (1, -1)
    ]


@derivation("ann.I")
def check_I():
    """The scan has eq. 57 on p. 330. Its text holds the logarithm of the
    case c_+- > 0 and the conditions of the two cases. The page's two branches
    are the transcription, and the derivative of both is 1/u_+-."""
    # The text of the PDF does not hold the rest of this equation.
    (log_form,) = scan_forms("57")
    positive = {C: cp**2, U: sp.sqrt(cp**2 * gcm**2 + gst**2)}
    branches = []
    for branch, name, cc in BRANCHES:
        uu = sp.sqrt(cc * gcm**2 + gst**2)
        for sign in (1, -1):
            page = readme_I(sign, cc, uu)[branch]
            branches.append(
                exact(
                    f"the page's I of the sign {sign:+d} = the transcription "
                    f"({name})",
                    page - sv_I(cc, uu)[branch],
                )
            )
        slope = sp.diff(page, gcm) * uu
        branches.append(
            exact(f"dI/d gamma_cm = 1/u ({name})", sp.simplify(slope) - 1)
        )
    return [
        scan_eq("57"),
        scan_row("57"),
        scan_text(
            "the conditions of the two cases, c > 0 and c < 0",
            330,
            "(c±>0) (c± < 0)",
        ),
        exact(
            "the row's ln[gamma_cm c^(1/2) + u] = c^(1/2) times the "
            "transcription's I for c > 0",
            log_form.subs(positive) - cp * sv_I(positive[C], positive[U])[0],
        ),
        *branches,
    ]


@derivation("ann.eq58")
def check_eq58():
    """The scan has eq. 58 on p. 331. Its derivative is G_+- at c_+- = 0, where
    u_+- = gamma_cm*. ann.Hx gives eq. 58 as the limit of eq. 56, up to a
    constant."""
    # The text of the PDF does not hold the form of this equation.
    return [
        scan_eq("58"),
        *[
            exact(
                f"the derivative of the page's eq. 58 = G at c = 0 (sign "
                f"{sign:+d})",
                sp.diff(readme_H58(sign, gcm, gst, D), gcm)
                - readme_G(sign, uu=gst),
            )
            for sign in (1, -1)
        ],
        exact(
            "the page's eq. 58 = the transcription",
            readme_H58(1, gcm, gst, D) - sv_H58(gcm, gst, D),
        ),
        scan_text(
            "the sentence after eq. 58 follows its number",
            331,
            "(58) most easily obtained by setting c± = 0 in G± (eq. [51])",
        ),
    ]


@derivation("ann.eq41")
def check_eq41():
    """The scan has eq. 41 on p. 328. The page's range of k is the row that
    the text of the scan holds after the equation."""
    # The text of the PDF does not hold the form of the spectrum of eq. 41.
    _, lo, hi = readme_eq41()
    lower, upper = scan_forms("41")
    return [
        scan_eq("41"),
        scan_row("41"),
        exact(
            "the row's limits [gamma_r (1 -+ beta_r) + 1]/2 = the page's",
            ((lower - lo) ** 2 + (upper - hi) ** 2).subs(g, lorentz(w1)),
        ),
    ]


@derivation("ann.eq59")
def check_eq59():
    """The scan has eq. 59 on p. 331."""
    # The text of the PDF does not hold the form of this equation.
    return [
        scan_eq("59"),
        scan_text(
            "the sentence after eq. 59 names eqs. 18, 33b and 33c",
            331,
            "(59) with",
            "given by equations (18), (33b), and (33c), respectively",
        ),
    ]
