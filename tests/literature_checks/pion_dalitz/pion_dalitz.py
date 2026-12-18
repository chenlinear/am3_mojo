"""These derivation checks compare the Dalitz decay page,
tests/literature_checks/pion_dalitz/README.md, with its sources:
  - Kroll & Wada (1955, Phys. Rev. 98, 1355), a scan without TeX
    (transcribed below): the rate of pi0 -> e+ e- gamma per unit pair mass,
    over the rate of pi0 -> gamma gamma (eq. 13, p. 1358), and the
    distribution of the pair's energies that it comes from (eqs. 8 and 9,
    p. 1356). The text of the scan comes from character recognition. It
    does not hold the form of the three equations. The checks read from
    its pages the numbers of the equations, the polynomials of eqs. 8 and 9
    that the text keeps (KW_PRINTED below), the value of eq. 13 and the
    sentences that this module quotes.
  - PDG 2026, pi0 listing, a PDF without TeX (transcribed below): the
    branching fractions of 2 gamma, e+ e- gamma, e+ e+ e- e- and e+ e-
    (p. 2) and the linear form factor with its slope (p. 6). The checks
    read each row and the form factor from its page of the PDF.
The masses and the fine-structure constant are the code's
(src/am3_mojo/utils/constants.mojo).

Run from the repository root:
  .venv/bin/python tests/literature_checks/common/run.py pion_dalitz
"""

import decimal, re

import mpmath as mp
import sympy as sp

import latex
import mojo_constants
import pdf
from verify import (
    Entry,
    Result,
    derivation,
    exact,
    in_pdf,
    in_pdf_order,
    rounds_to,
)

PAGE = "pion_dalitz"
L = latex.page(PAGE)
PI0_FILE = "PDG-2026_listing_pi-zero.pdf"
KW_FILE = "PhysRev-98-1355_Kroll-Wada-1955.pdf"
# The first page of the scan is p. 1355 of the journal. The pages of the
# listing have their own numbers, from 1.
KW_FIRST = 1355
PDG_PI0 = "PDF " + PI0_FILE
KW = "scan " + KW_FILE

# common/inventory.py reads the equations of this module from this list.
INVENTORY = [
    Entry(
        "pd.rate",
        r"\frac{1}{\Gamma_{\gamma\gamma}}\frac{d\Gamma}{dx} = \frac{2\alpha}"
        r"{3\pi}",
        "transcribed",
        "Kroll & Wada 1955, eq. 13: the rate per unit pair mass over the "
        "two-photon rate, in x = (pair mass / pion mass)^2 and with the "
        "form factor of pd.ff, which the paper takes as 1 "
        "(pion_dalitz.mojo dalitz_mass_weight)",
        KW,
        file=PAGE,
    ),
    Entry(
        "pd.ff",
        r"F(x) = 1 + ax",
        "transcribed",
        "PDG 2026, pi0 listing, p. 6: the linear expansion of the form "
        "factor and its slope, OUR AVERAGE",
        PDG_PI0,
        file=PAGE,
    ),
    Entry(
        "pd.ratio",
        r"\frac{\Gamma_{\mathrm{e}^+\mathrm{e}^-\gamma}}{\Gamma_{\gamma\gamma}}"
        r" = \int_{4r^2}^{1}",
        "derived",
        "the integral of pd.rate; PDG 2026, pi0 listing, p. 2: the "
        "branching fractions of 2 gamma and e+ e- gamma",
        PDG_PI0,
        file=PAGE,
    ),
    Entry(
        "pd.kw8",
        r"\frac{dN}{dy} \propto 1 + y^2 + \frac{4m_e^2}{s}",
        "transcribed",
        "Kroll & Wada 1955, eq. 8 (p. 1356) with R_L = 0 (p. 1358), for one "
        "mass of the pair: the distribution of their y, in the page's s for "
        "the square of their x",
        KW,
        file=PAGE,
    ),
    Entry(
        "pd.angle",
        r"\frac{dN}{d\cos\theta} \propto 1 + \cos^2\theta",
        "derived",
        "pd.kw8 with y = beta cos(theta), from the energies of pd.kin "
        "(pion_dalitz.mojo dalitz_tables)",
        KW,
        file=PAGE,
    ),
    Entry(
        "pd.kin",
        r"E_\gamma^\ast = \frac{m_{\pi^0}}{2}(1 - x)",
        "derived",
        "two-body kinematics of the pi0 and a Lorentz boost of the pair "
        "(pion_dalitz.mojo dalitz_tables)",
        file=PAGE,
    ),
    Entry(
        "pd.lab",
        r"\frac{E^\ast - p^\ast}{m_{\pi^0}} \le \frac{E}{E_{\pi^0}}",
        "standard",
        "an isotropic product of a fast parent: its energy is even between "
        "the two limits",
        file=PAGE,
    ),
    Entry(
        "pd.pairs",
        r"\frac{N_{\mathrm{e}^+\mathrm{e}^-}}{N_\gamma} = \frac{B}{2 - B}",
        "derived",
        "the pairs per photon of pi0 decays (pions.mojo "
        "PionDecay.add_pairs_of_photons)",
        file=PAGE,
    ),
    Entry(
        "pd.z",
        r"z = \frac{1 + \beta\cos\theta}{2}",
        "derived",
        "pd.kin for a pair without mass: the positron's share of the "
        "energy of the pair",
        file=PAGE,
    ),
]
ALSO = {
    "pd.rate": (r"x = \frac{s}{m_{\pi^0}^2}", r"r = \frac{m_e}{m_{\pi^0}}"),
    "pd.ff": (r"a = 0.0332 \pm 0.0029",),
    "pd.kin": (
        r"E_+^\ast = \frac{m_{\pi^0}}{4}",
        r"\beta = \left(1 - \frac{4r^2}{x}\right)^{1/2}",
    ),
}

# ------------------------------------------------------ the transcriptions
# PDG 2026, pi0 listing (a PDF), p. 2, pi0 DECAY MODES: Gamma_1 2 gamma
# (98.823 +- 0.034) %, Gamma_2 e+ e- gamma (1.174 +- 0.035) %, both with the
# scale factor S = 1.5. Gamma_4 e+ e+ e- e- (3.34 +- 0.16) x 10^-5, Gamma_5
# e+ e- (6.46 +- 0.33) x 10^-8.
PDG_2GAMMA = ("98.823", "0.034")
PDG_DALITZ = ("1.174", "0.035")
PDG_DOUBLE_DALITZ = "3.34e-5"
PDG_EE = "6.46e-8"
PDG_MODES_PAGE = 2
# The code and the page use the two rarer fractions without their errors.
# The row of the PDF holds the error between the value and the power of ten,
# so the comparison with the row needs it.
PDG_DOUBLE_DALITZ_ERROR = "0.16"
PDG_EE_ERROR = "0.33"
# p. 6, pi0 ELECTROMAGNETIC FORM FACTOR, the sentences under the heading, as
# the PDF prints them. The linear form is PDG_FF_PRINTED.
PDG_FF_PRINTED = "F(x) = 1 + ax"
PDG_FF_WORDS = (
    "The amplitude for the process π0 → e+ e− γ contains a form factor F(x) "
    "at the π0 γ γ vertex, where x = [me+ e−/mπ0 ]2. The parameter a in the "
    f"linear expansion {PDG_FF_PRINTED} is listed below."
)
# LINEAR COEFFICIENT OF pi0 ELECTROMAGNETIC FORM FACTOR: 3.32 +- 0.29 (units
# 10^-2), OUR AVERAGE.
PDG_SLOPE = ("0.0332", "0.0029")
PDG_FF_PAGE = 6


def listed_modes():
    rows = [
        f"{label} ({value}±{error}) % S=1.5"
        for label, (value, error) in (
            ("Γ1 2γ", PDG_2GAMMA),
            ("Γ2 e+ e− γ", PDG_DALITZ),
        )
    ]
    for label, number, error in (
        ("Γ4 e+ e+ e− e−", PDG_DOUBLE_DALITZ, PDG_DOUBLE_DALITZ_ERROR),
        ("Γ5 e+ e−", PDG_EE, PDG_EE_ERROR),
    ):
        mantissa, power = number.split("e-")
        rows.append(f"{label} ({mantissa}±{error}) × 10−{power}")
    return rows


def listed_slope():
    """The PDF repeats the bold title four times, so the snippet starts in
    the last of them."""
    value, error = (
        str(decimal.Decimal(v) / decimal.Decimal("0.01")) for v in PDG_SLOPE
    )
    return (
        "LINEAR COEFFICIENT OF π0 ELECTROMAGNETIC FORM FACTOR "
        "VALUE (units 10−2) EVTS DOCUMENT ID TECN COMMENT "
        f"{value}±{error} OUR AVERAGE"
    )


def printed_polynomial(text, names):
    """The text of a PDF page holds a polynomial as a row of characters,
    without the layout. A digit after a letter or after a bracket is an
    exponent, and the factors of a product stand side by side."""
    row = re.sub(r"(?<=[A-Za-z)])(\d)", r"**\1", pdf.flat(text))
    row = re.sub(r"(?<=[\w)])(?=[A-Za-z(])", "*", row)
    return sp.sympify(row, locals=names)


# ------------------------------------------------------------- the symbols
al, x, r, a_ff = sp.symbols("alpha x r a", positive=True)
M, beta, B = sp.symbols("m_pi0 beta B", positive=True)
cos = sp.Symbol("cos_theta", real=True)
PDG_FF = printed_polynomial(PDG_FF_PRINTED.split("=")[1], {"a": a_ff, "x": x})

# Kroll & Wada 1955 (a scan). Their x is the mass of the pair. Their y =
# (p_01 - p_02)/|p_1 + p_2| is the difference of the two energies over the
# momentum of the pair (footnote 7 and the caption of Fig. 2). The text of
# the PDF does not hold the form of this equation. Their m is the
# electron mass, and E is the energy that the pair or the photon takes. M is
# the mass of the system that recoils. R_T and R_L are the ratios of the
# transverse and the longitudinal source for the virtual photon to that for
# the real one.
xk, yk, mk, Ek, Mk, RT, RL = sp.symbols(
    "x_KW y m E M_KW R_T R_L", positive=True
)
mu = sp.Symbol("mu", positive=True)
# The words of the scan that the checks read, as its text holds them.
# Footnote 7 (p. 1356) and the caption of Fig. 2 (p. 1358) define y.
KW_Y_NOTE = (
    "Note that y=",
    "is essentially a measure of the energy partition",
)
KW_Y_CAPTION = (
    "FIG. 2. Energy partition of inner pairs arising from the process"
)
# p. 1356, the sentences before eq. 8 and before eq. 9.
KW_BEFORE_8 = "is given by"
KW_BEFORE_9 = (
    "The y integration can also be performed without specifying RT and RL, "
    "to yield"
)
# p. 1358, (b) Reaction pi0 -> gamma + e+ + e-, before eq. 13 and after it.
KW_M0 = "the recoiling system is, of course, the other photon, so that M= 0."
KW_RL0 = "Furthermore, RL vanishes for both scalar and pseudoscalar mesons."
KW_RT = "It is therefore reasonable to take RT=k'/k"
KW_DOUBLED = (
    "In obtaining (13), (8) has been doubled to take into account the fact "
    "that either photon can convert."
)
# The text of the scan keeps three fractions of eqs. 8 and 9 as rows of
# characters: the numerator and the denominator of each. "front" is the
# factor after (k'/k). "long" is the factor of R_L without its number, 4 in
# eq. 8 and 2 in eq. 9. "kk" is (k'/k)^2, in the line under eq. 8. The
# numerator of "kk" ends with + x^4. The text has "x*" for this term, so
# this module adds it in KW_KK.
KW_PRINTED = {
    "front": ("(E+M)2+M2-x2", "(E+M)2+M2"),
    "long": ("(E+M)2x", "(2EM+E2+x2)2"),
    "kk": ("(2EM+E2)2-2x2(2M2+2EM+E2)", "(2EM+E2)2"),
}
KW_PARSED = {
    key: tuple(
        printed_polynomial(row, {"E": Ek, "M": Mk, "x": xk}) for row in rows
    )
    for key, rows in KW_PRINTED.items()
}
# p. 1356, eq. 8: the conversion coefficient rho is the integral of this over
# x from 2m to E and over y from -eta to eta. eta = [1 - (2m/x)^2]^(1/2).
# The line under eq. 8 gives (k'/k)^2, the square of KW_KK.
# The text of the PDF does not hold the form of this equation. It holds the
# polynomials of KW_PRINTED.
KW_KK = sp.sqrt(KW_PARSED["kk"][0] + xk**4) / sp.sqrt(KW_PARSED["kk"][1])
KW_FRONT = KW_PARSED["front"][0] / KW_PARSED["front"][1]
KW_LONG = KW_PARSED["long"][0] / KW_PARSED["long"][1]
KW_EQ8 = (
    al
    / (4 * sp.pi)
    * KW_KK
    * KW_FRONT
    * (
        ((1 + yk**2) / xk + 4 * mk**2 / xk**3) * RT
        + (1 - yk**2) * 4 * KW_LONG * RL
    )
)
KW_ETA = sp.sqrt(1 - (2 * mk / xk) ** 2)
# p. 1356, eq. 9, after the sentence KW_BEFORE_9.
# The text of the PDF does not hold the form of this equation. It holds the
# polynomials of KW_PRINTED.
KW_EQ9 = (
    2
    * al
    / (3 * sp.pi)
    * KW_KK
    * KW_FRONT
    * sp.sqrt(1 - 4 * mk**2 / xk**2)
    * (1 + 2 * mk**2 / xk**2)
    * (RT / xk + 2 * KW_LONG * RL)
)
# p. 1358, (b) Reaction pi0 -> gamma + e+ + e-: the sentences KW_M0, KW_RL0
# and KW_RT. Eq. 13, with mu the mass of the pion: rho is the integral of
# this over x from 2m to mu, "= 2 alpha/(3 pi) (ln mu^2/m^2 - 7/2) =
# 0.0118". The sentence KW_DOUBLED follows.
# The text of the PDF does not hold the form of this equation.
KW_EQ13 = (
    4
    * al
    / (3 * sp.pi)
    * (1 - xk**2 / mu**2) ** 3
    * sp.sqrt(1 - 4 * mk**2 / xk**2)
    * (1 + 2 * mk**2 / xk**2)
    / xk
)
KW_CLOSED = 2 * al / (3 * sp.pi) * (sp.log(mu**2 / mk**2) - sp.Rational(7, 2))
KW_VALUE = "0.0118"

CONST = mojo_constants.read(("ALPHA", "MASS_E", "MASS_PI0"))


def rhs(tex):
    return latex.sides(tex)[1]


def readme_slope():
    eq = L.display(r"F(x) = 1 + ax")
    value, error = rhs(L.part(eq, "a =")).split(r"\pm")
    return value.strip(), error.strip()


def readme_form_factor():
    eq = L.display(r"F(x) = 1 + ax")
    return L.to_sympy(rhs(L.part(eq, "F(x) =")), {"a": a_ff, "x": x})


def readme_rate():
    eq = L.display(r"\frac{1}{\Gamma_{\gamma\gamma}}\frac{d\Gamma}{dx} = ")
    tex = rhs(L.part(eq, r"\frac{1}{\Gamma_{\gamma\gamma}}"))
    piece = "F(x)^2"
    if tex.count(piece) != 1:
        raise LookupError(f"no single {piece} in {tex}")
    bare = L.to_sympy(
        tex.replace(piece, ""), {r"\alpha": al, r"\pi": sp.pi, "x": x, "r": r}
    )
    return bare * readme_form_factor() ** 2


def readme_closed_form():
    """The page prints Kroll & Wada's prefactor as they do, 2 alpha/3 pi, for
    2 alpha/(3 pi)."""
    line = L.line("Without the form factor ($a = 0$), the ratio is ")
    tex = latex.between(line, "give the closed form $", "$")
    front = r"(2\alpha/3\pi)"
    if tex.count(front) != 1:
        raise LookupError(f"no single {front} in {tex}")
    closed = L.to_sympy(
        tex.replace(front, r"\frac{2\alpha}{3\pi}"),
        {r"\alpha": al, r"\pi": sp.pi, r"m_{\pi^0}": mu, "m_e": mk},
    )
    value, accuracy = re.search(
        r"and the value ([\d.]+) \(eq\. 13\)\. The closed form leaves out "
        r"terms of the order \$r\^2\$ and agrees with the integral to "
        r"\$([\d.]+ \\times 10\^\{-\d+\})\$\.",
        line,
    ).groups()
    return closed, value, accuracy


def numbers(slope):
    r_value = CONST["MASS_E"] / CONST["MASS_PI0"]
    g = sp.lambdify(
        x,
        readme_rate().subs({al: CONST["ALPHA"], r: r_value, a_ff: slope}),
        "mpmath",
    )
    # At the threshold, the argument of the root rounds to slightly below 0.
    f = lambda v: mp.re(g(v))
    with mp.workdps(30):
        lo = 4 * mp.mpf(str(sp.N(r_value, 40))) ** 2
        pts = [lo, "1e-4", "1e-3", "1e-2", "0.1", "0.5", 1]
        total = mp.quad(f, pts)
        mean = mp.quad(lambda v: v * f(v), pts) / total
    return total, mean


@derivation("pd.rate")
def check_rate():
    """The page's rate without the form factor is eq. 13 of Kroll & Wada,
    with the page's x for the square of their x over the pion mass. The
    page's closed form and value are those of eq. 13. The closed form leaves
    out terms of the order (m/mu)^2, so it is the integral to the accuracy
    that the page states. The value that they print, 0.0118, is the integral
    with the code's constants, 0.011851, to 0.5 %. The scan holds the value
    and the number of eq. 13, the sentences on M, R_L and R_T, and the
    polynomials of eq. 9."""
    page = readme_rate().subs(a_ff, 0)
    page_closed, page_value, page_accuracy = readme_closed_form()
    to_page = {xk: mu * sp.sqrt(x), mk: r * mu}
    kw = KW_EQ13.subs(to_page) * mu / (2 * sp.sqrt(x))
    pion = {Mk: 0, Ek: mu, RL: 0}
    kk = 1 - xk**2 / mu**2
    eq9 = (2 * KW_EQ9.subs(pion)).subs(KW_KK.subs(pion), kk).subs(RT, kk)
    y_done = sp.integrate(KW_EQ8, (yk, -KW_ETA, KW_ETA))
    r_value = CONST["MASS_E"] / CONST["MASS_PI0"]
    bare, _ = numbers(0)
    with mp.workdps(30):
        closed = mp.mpf(
            str(
                sp.N(
                    page_closed.subs({al: CONST["ALPHA"], mk: r_value * mu}), 30
                )
            )
        )
        printed = mp.mpf(page_value)
        off = abs(closed / bare - 1)
    return [
        in_pdf(
            "the scan prints the value and the number of eq. 13, and the "
            "sentence after it (p. 1358)",
            KW_FILE,
            1358,
            f"={KW_VALUE}. (13)",
            KW_DOUBLED,
            first=KW_FIRST,
        ),
        in_pdf(
            "the scan's sentences on M, R_L and R_T (p. 1358)",
            KW_FILE,
            1358,
            f"{KW_M0} {KW_RL0}",
            KW_RT,
            first=KW_FIRST,
        ),
        in_pdf_order(
            "the scan holds the polynomials of eq. 9 between its sentence "
            "and its number (p. 1356)",
            KW_FILE,
            1356,
            KW_BEFORE_9,
            KW_PRINTED["front"][1],
            *KW_PRINTED["long"],
            "(9)",
            first=KW_FIRST,
        ),
        exact(
            "the page's rate for F = 1 is eq. 13 in x = (x_KW/mu)^2",
            page - kw,
        ),
        exact(
            "for M = 0 and E = mu, (k'/k)^2 = (1 - x_KW^2/mu^2)^2",
            KW_KK.subs(pion) ** 2 - kk**2,
        ),
        exact(
            "eq. 13 is twice eq. 9 for M = 0, E = mu, R_T = k'/k",
            eq9 - KW_EQ13,
        ),
        exact("eq. 9 is the integral of eq. 8 over y", y_done - KW_EQ9),
        exact(
            "the page's closed form is that of eq. 13", page_closed - KW_CLOSED
        ),
        Result(
            "the page's value is that of eq. 13",
            page_value == KW_VALUE,
            f"{page_value} (the paper: {KW_VALUE})",
        ),
        Result(
            "the closed form is the integral to the page's accuracy",
            rounds_to(sp.Rational(mp.nstr(off, 20)), page_accuracy),
            f"{mp.nstr(closed, 8)} against {mp.nstr(bare, 8)}: "
            f"{mp.nstr(off, 3)} (the page: {page_accuracy})",
        ),
        Result(
            "the value that Kroll & Wada print is the integral to 0.5 %",
            abs(bare / printed - 1) < mp.mpf("0.005"),
            f"{mp.nstr(bare, 6)} (the paper: {KW_VALUE})",
        ),
    ]


ANGLE_TOKENS = {
    r"\cos^2\theta": cos**2,
    r"\sin^2\theta": 1 - cos**2,
    r"\cos\theta": cos,
    r"\beta": beta,
    "m_e": r * M,
    "s": x * M**2,
    "y": yk,
}


def readme_pair_speed():
    tex = L.inline(r"\beta = (1 - 4m_e^2/s)^{1/2}")
    return L.to_sympy(rhs(tex), ANGLE_TOKENS)


def readme_y_distribution():
    eq = L.display(r"\frac{dN}{dy} \propto 1 + y^2 + \frac{4m_e^2}{s}")
    return L.to_sympy(eq.split(r"\propto")[1], ANGLE_TOKENS)


@derivation("pd.kw8")
def check_kw8():
    """For R_L = 0, eq. 8 of Kroll & Wada gives the pairs of one mass the
    page's distribution of y, up to a factor that does not depend on y. The
    page's s is the square of their x, and y runs from -beta to beta. The
    scan holds the polynomials and the number of eq. 8, and the sentences
    on y and on R_L."""
    page = readme_y_distribution()
    to_page = {xk: M * sp.sqrt(x), mk: r * M}
    kw = KW_EQ8.subs(RL, 0).subs(to_page)
    numerator, denominator = KW_PRINTED["kk"]
    return [
        in_pdf_order(
            "the scan holds the polynomials of eq. 8 and of (k'/k)^2 "
            "before its number (p. 1356)",
            KW_FILE,
            1356,
            KW_BEFORE_8,
            *KW_PRINTED["front"],
            *KW_PRINTED["long"],
            numerator + "+x",
            denominator,
            "(8) " + KW_BEFORE_9,
            first=KW_FIRST,
        ),
        in_pdf(
            "the scan's footnote 7 on y (p. 1356)",
            KW_FILE,
            1356,
            *KW_Y_NOTE,
            first=KW_FIRST,
        ),
        in_pdf(
            "the scan's caption of Fig. 2 and its sentence on R_L (p. 1358)",
            KW_FILE,
            1358,
            KW_Y_CAPTION,
            KW_RL0,
            first=KW_FIRST,
        ),
        Result(
            "the page cites the page of the sentence on R_L",
            "(their p. 1358)" in L.line("Kroll & Wada state this as"),
            "p. 1358",
        ),
        exact(
            "eq. 8 for R_L = 0 is the page's distribution times a factor "
            "without y",
            kw * page.subs(yk, 0) - kw.subs(yk, 0) * page,
        ),
        exact(
            "the limit eta of y is the page's beta",
            KW_ETA.subs(to_page) ** 2 - readme_pair_speed() ** 2,
        ),
    ]


@derivation("pd.angle")
def check_angle():
    """Kroll & Wada's y is the difference of the two energies over the
    momentum of the pair. With the page's energies, it is beta cos(theta).
    The page's distribution of y then is the page's distribution of
    cos(theta)."""
    e_gamma, e_plus, beta_page = readme_kin()
    y = sp.simplify((e_plus - e_plus.subs(cos, -cos)) / e_gamma)
    eq = L.display(r"\frac{dN}{d\cos\theta} \propto 1 + \cos^2\theta")
    page = L.to_sympy(eq.split(r"\propto")[1], ANGLE_TOKENS)
    speed = readme_pair_speed()
    L.inline(r"y = \beta\cos\theta")
    L.inline(r"\beta^2 = 1 - 4m_e^2/s")
    return [
        exact("y = (E_+ - E_-)/E_gamma is beta cos(theta)", y - beta * cos),
        exact(
            "the speed of the angle section is the beta of the energies",
            speed**2 - beta_page**2,
        ),
        exact(
            "the distribution of y at y = beta cos(theta) is that of the angle",
            (readme_y_distribution().subs(yk, beta * cos) - page).subs(
                beta, speed
            ),
        ),
    ]


@derivation("pd.ff")
def check_form_factor():
    """The PDF of the pi0 listing of PDG 2026 prints the linear form factor
    and its slope on p. 6. The page's form factor and slope are these."""
    slope, error = readme_slope()
    cited = L.line("gives the form factor in its linear form")
    return [
        in_pdf(
            f"the PDF of the listing prints the linear form (p. {PDG_FF_PAGE})",
            PI0_FILE,
            PDG_FF_PAGE,
            PDG_FF_WORDS,
        ),
        exact(
            "the page's form factor is the printed one",
            readme_form_factor() - PDG_FF,
        ),
        in_pdf(
            f"the PDF of the listing prints the slope (p. {PDG_FF_PAGE})",
            PI0_FILE,
            PDG_FF_PAGE,
            listed_slope(),
        ),
        Result(
            "the page's slope and its page are PDG 2026's",
            (slope, error) == PDG_SLOPE
            and f"listing, p. {PDG_FF_PAGE}):" in cited,
            f"a = {slope} +- {error}, p. {PDG_FF_PAGE}",
        ),
    ]


@derivation("pd.ratio")
def check_ratio():
    """The integral of the page's rate, with the code's masses and alpha and
    the page's slope, is the page's ratio of the two rates. The page's
    measured ratio is that of PDG 2026's two branching fractions, and the
    integral lies within its error. The page's B and its rarer decays are
    PDG 2026's, and the PDF of the listing prints the four fractions on
    p. 2. Per pion, 2 (1 - B) photons take half of the energy each on
    average, and B photons take (1 - <x>)/2. A pair of the pp photons gets
    the mean energy of these 2 - B photons, and a true pair has
    (1 + <x>)/2."""
    slope, _ = readme_slope()
    total, mean = numbers(sp.Rational(slope))
    bare, _ = numbers(0)
    eq = L.display(
        r"\frac{\Gamma_{\mathrm{e}^+\mathrm{e}^-\gamma}}{\Gamma_{\gamma\gamma}}"
    )
    quoted = eq.rsplit("=", 1)[1].strip().rstrip(".")
    line = L.line("Without the form factor ($a = 0$), the ratio is ")
    no_ff = latex.between(line, "the ratio is $", "$")
    pdg, pdg_value, pdg_error, agree = re.search(
        r"give ([\d./]+) = \$\(([\d.]+) \\pm ([\d.]+)\) \\times 10\^\{-2\}\$"
        r"\. So the rate agrees with the measured ratio to ([\d.]+) %",
        line,
    ).groups()
    num, den = (sp.Rational(v) for v in pdg.split("/"))
    measured = num / den
    spread = sp.Rational(
        str(
            sp.N(
                measured
                * sp.sqrt(
                    (sp.Rational(PDG_DALITZ[1]) / num) ** 2
                    + (sp.Rational(PDG_2GAMMA[1]) / den) ** 2
                ),
                30,
            )
        )
    )
    head = L.line("A neutral pion decays into two photons")
    shares = L.line("On average, the photon takes the fraction")
    photon, pair = re.search(
        r"= ([\d.]+) of the energy of the pion, and the pair takes ([\d.]+)\.",
        shares,
    ).groups()
    b_page, double, ee = re.search(
        r"branching fraction, \$B\$ = ([\d.]+)\..* \(\$([\d.]+ \\times "
        r"10\^\{-5\})\$\) and .* \(\$([\d.]+ \\times 10\^\{-8\})\$\)\.",
        line,
    ).groups()
    b = sp.Rational(PDG_DALITZ[0]) / 100
    one_photon, true_pair, deficit, pairs = re.search(
        r"has the fraction ([\d.]+) of its energy\. A true pair has the "
        r"fraction \$\(1 \+ \\langle x\\rangle\)/2\$ = ([\d.]+)\. So these "
        r"pairs get ([\d.]+) % too little energy\. They are ([\d.]+) % of "
        r"the photons\.",
        L.line("A third table of `dalitz_tables` holds the distribution"),
    ).groups()
    mean_x = re.search(
        r"The mean of \$x\$ is ([\d.]+)\.", L.line("The mean of $x$ is ")
    ).group(1)
    return [
        in_pdf(
            "the PDF of the listing prints the four fractions (p. "
            f"{PDG_MODES_PAGE})",
            PI0_FILE,
            PDG_MODES_PAGE,
            "π0 DECAY MODES",
            *listed_modes(),
        ),
        Result(
            "the integral of the rate = the page's ratio",
            rounds_to(sp.Rational(mp.nstr(total, 20)), quoted),
            f"{mp.nstr(total, 8)} (the page: {quoted})",
        ),
        Result(
            "without the form factor",
            rounds_to(sp.Rational(mp.nstr(bare, 20)), no_ff),
            f"{mp.nstr(bare, 8)} (the page: {no_ff})",
        ),
        Result(
            "the page's branching fractions are PDG 2026's",
            (str(num), str(den)) == ("587/500", "98823/1000")
            and f"{PDG_2GAMMA[0]} %" in head
            and f"({PDG_DALITZ[0]} ± {PDG_DALITZ[1]}) %" in head
            and f"listing, p. {PDG_MODES_PAGE})" in head,
            f"{pdg}, p. {PDG_MODES_PAGE}",
        ),
        Result(
            "their ratio and its error",
            rounds_to(100 * measured, pdg_value)
            and rounds_to(100 * spread, pdg_error),
            f"({mp.nstr(mp.mpf(str(sp.N(100 * measured, 20))), 6)} +- "
            f"{mp.nstr(mp.mpf(str(sp.N(100 * spread, 20))), 3)}) x 10^-2",
        ),
        Result(
            "the integral agrees with the measured ratio as the page says",
            rounds_to(
                100 * abs(sp.Rational(mp.nstr(total, 20)) / measured - 1), agree
            )
            and abs(sp.Rational(mp.nstr(total, 20)) - measured) < spread,
            f"{mp.nstr(100 * (total / mp.mpf(str(sp.N(measured, 30))) - 1), 3)}"
            " %",
        ),
        Result(
            "the mean of x",
            rounds_to(sp.Rational(mp.nstr(mean, 20)), mean_x),
            mp.nstr(mean, 6),
        ),
        Result(
            "the mean energy fractions of the photon and the pair",
            rounds_to(sp.Rational(mp.nstr((1 - mean) / 2, 20)), photon)
            and rounds_to(sp.Rational(mp.nstr((1 + mean) / 2, 20)), pair),
            f"{mp.nstr((1 - mean) / 2, 5)}, {mp.nstr((1 + mean) / 2, 5)}",
        ),
        Result(
            "the page's B is PDG 2026's branching fraction",
            sp.Rational(b_page) == b,
            f"B = {b_page}",
        ),
        Result(
            "the rarer decays are PDG 2026's",
            rounds_to(sp.Rational(PDG_DOUBLE_DALITZ), double)
            and rounds_to(sp.Rational(PDG_EE), ee),
            f"{double}, {ee}",
        ),
        *pp_pairs(mean, b, one_photon, true_pair, deficit, pairs),
    ]


def pp_pairs(mean, b, one_photon, true_pair, deficit, pairs):
    mean = sp.Rational(mp.nstr(mean, 20))
    photon = ((1 - b) + b * (1 - mean) / 2) / (2 - b)
    pair = (1 + mean) / 2
    return [
        Result(
            "the mean energy fraction of the 2 - B photons of a pion",
            rounds_to(photon, one_photon),
            f"{float(photon):.5f} (the page: {one_photon})",
        ),
        Result(
            "the mean energy fraction of a true pair",
            rounds_to(pair, true_pair),
            f"{float(pair):.5f} (the page: {true_pair})",
        ),
        Result(
            "a pair with the energy of a photon gets too little energy",
            rounds_to(100 * (1 - photon / pair), deficit),
            f"{float(100 * (1 - photon / pair)):.2f} % (the page: {deficit} %)",
        ),
        Result(
            "the pairs per photon, B / (2 - B)",
            rounds_to(100 * b / (2 - b), pairs),
            f"{float(100 * b / (2 - b)):.3f} % (the page: {pairs} %)",
        ),
    ]


KIN_TOKENS = {
    r"m_{\pi^0}": M,
    "x": x,
    r"\beta": beta,
    r"\cos\theta": cos,
    "r": r,
}


def readme_kin():
    eq = L.display(r"E_\gamma^\ast = \frac{m_{\pi^0}}{2}(1 - x)")
    return tuple(
        L.to_sympy(rhs(L.part(eq, start)), KIN_TOKENS)
        for start in (r"E_\gamma^\ast", r"E_+^\ast", r"\beta =")
    )


@derivation("pd.kin")
def check_kin():
    """The pi0 at rest decays into a photon and a pair of mass^2
    s = x m_pi0^2: the photon has the energy (m_pi0^2 - s)/(2 m_pi0), and the
    pair has this momentum and the energy (m_pi0^2 + s)/(2 m_pi0)."""
    e_gamma, e_plus, beta_page = readme_kin()
    s = x * M**2
    photon = (M**2 - s) / (2 * M)
    e_pair = (M**2 + s) / (2 * M)
    e_rest, p_rest = sp.sqrt(s) / 2, beta * sp.sqrt(s) / 2
    boosted = (e_pair * e_rest + photon * p_rest * cos) / sp.sqrt(s)
    return [
        exact("the photon's energy", e_gamma - photon),
        exact(
            "the photon and the pair share the pion's mass",
            photon + e_pair - M,
        ),
        exact(
            "beta gives the positron the mass r m_pi0",
            (e_rest**2 - p_rest**2 - (r * M) ** 2).subs(beta, beta_page),
        ),
        exact("the boosted positron has the page's energy", e_plus - boosted),
    ]


@derivation("pd.pairs")
def check_pairs():
    """Of the pi0, the share 1 - B makes two photons, and the share B makes
    one photon and one pair: 2 - B photons and B pairs per pion."""
    eq = L.display(r"\frac{N_{\mathrm{e}^+\mathrm{e}^-}}{N_\gamma} = ")
    page = L.to_sympy(rhs(eq.rstrip(".")), {"B": B})
    return [
        exact("B pairs per 2 (1 - B) + B photons", page - B / (2 * (1 - B) + B))
    ]


@derivation("pd.z")
def check_z():
    """The positron's share of the energy of the pair is E_+ over
    (m_pi0/2)(1 + x). For x -> 0 at a fixed beta, it is the page's z."""
    _, e_plus, _ = readme_kin()
    eq = L.display(r"z = \frac{1 + \beta\cos\theta}{2}")
    z = L.to_sympy(rhs(eq), KIN_TOKENS)
    share = e_plus / (M * (1 + x) / 2)
    return [
        exact("the limit of the share for x -> 0", sp.limit(share, x, 0) - z)
    ]
