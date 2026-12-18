"""These derivation checks compare the page on the pairs from photons in the
magnetic field, tests/literature_checks/magnetic_pairs/README.md, with its
sources:
  - Elkina et al. (2011, Phys. Rev. ST Accel. Beams 14, 054401), TeX: the
    quantum parameter (eq. 2), the spectra of the emission and of the pairs
    (eqs. 1 and 3) and the limits of the rate of the pairs (eqs. 6a and 6b).
    The checks read the equations from the TeX.
  - Berestetskii, Lifshitz & Pitaevskii, Quantum Electrodynamics, a scan
    without TeX (transcribed below): the same spectrum of the pairs (eq. 91.8,
    p. 387) and the factors of the same limits (eqs. 91.11 and 91.12, p. 388).
    Also the power of the emission (eq. 90.25, p. 383) and its limits (eqs.
    90.26 and 90.27, pp. 383 and 384). The checks read from its pages the words
    around the equations.
  - The Digital Library of Mathematical Functions (DLMF, https://dlmf.nist.gov):
    two relations of the Bessel functions (eqs. 10.29.1 and 10.32.17).
  - Story & Baring (2014, ApJ 790, 61), TeX: the fields in which the threshold
    changes the rate (Sec. 2).
  - Klinger et al. (2024, ApJS 275, 4), TeX of arXiv:2312.13371v2: the density
    of the photons after a time step (eqs. B74 and B75, p. 29).
The constants are the code's (src/am3_mojo/utils/constants.mojo).

Run from the repository root:
  .venv/bin/python tests/literature_checks/common/run.py magnetic_pairs
"""

import functools, re

import mpmath as mp
import numpy as np
import sympy as sp
from scipy.special import airy, kv

import latex
import mojo_constants
from verify import (
    Entry,
    Result,
    derivation,
    exact,
    in_pdf,
    in_pdf_order,
    in_source,
    log_uniform,
    numeric,
    rng,
    rounds_to,
)

PAGE = "magnetic_pairs"
L = latex.page(PAGE)
ELKINA = "arXiv-1010.4528v1.tar.gz"
STORY = "arXiv-1406.2767v1.tar.gz"
AM3 = "arXiv-2312.13371v2.tar.gz"
LL4_FILE = (
    "Course of Theoretical Physics Vol 4 Quantum Electrodynamics - "
    "Landau, L D.pdf"
)
# The file starts with 17 pages of front matter. This is the constant offset of
# the main text.
LL4_FIRST = -16
TEX = "TeX " + ELKINA
LL4 = "PDF " + LL4_FILE
MOJO = "magnetic_field/pair_production.mojo"

# common/inventory.py reads the equations of this module from this list.
INVENTORY = [
    Entry(
        "mag.chi",
        r"\chi_\gamma = \epsilon\thinspace b\sin\theta",
        "rearranged",
        "Elkina et al. 2011, eq. 2 without an electric field, in units of the "
        "critical field (constants.mojo B_CRIT)",
        TEX,
        file=PAGE,
    ),
    Entry(
        "mag.eq3",
        r"\frac{dW}{d\varepsilon_e} = \frac{\alpha m_e^2c^4}",
        "transcribed",
        "Elkina et al. 2011, eq. 3 (p. 3), and Berestetskii, Lifshitz & "
        "Pitaevskii, eq. 91.8 (p. 387): the spectrum of the pair",
        TEX,
        file=PAGE,
    ),
    Entry(
        "mag.airy",
        r"\mathrm{Ai}(x) = \frac{1}{\pi}\sqrt{\frac{x}{3}}",
        "standard",
        "the Airy function and its derivative as modified Bessel functions",
        file=PAGE,
    ),
    Entry(
        "mag.v",
        r"v = \ln\frac{\epsilon_+}{\epsilon_-}",
        "derived",
        "the energies of the two particles, whose sum is that of the photon",
        file=PAGE,
    ),
    Entry(
        "mag.spectrum",
        r"\frac{dW}{dv} = \frac{\alpha m_ec^2}",
        "derived",
        f"mag.eq3 with mag.airy and mag.v ({MOJO} "
        "MagneticPairs.initialize_kernels)",
        file=PAGE,
    ),
    Entry(
        "mag.limits",
        r"W \approx 0.23\thinspace\frac{\alpha m_e^2c^4}",
        "transcribed",
        "Elkina et al. 2011, eqs. 6a and 6b (p. 3), and Berestetskii, "
        "Lifshitz & Pitaevskii, eqs. 91.11 and 91.12 (p. 388)",
        TEX,
        file=PAGE,
    ),
    Entry(
        "mag.kbar",
        r"\bar K(z) = \int_0^1K_{2/3}",
        "derived",
        "the average of K_2/3 over the directions",
        file=PAGE,
    ),
    Entry(
        "mag.ibar",
        r"\bar I(z) = \int_0^1\left[\int_{z/\sin\theta}^\infty",
        "derived",
        "the average of the integral of K_1/3 over the directions, by parts "
        f"({MOJO} mean_k13_integral)",
        file=PAGE,
    ),
    Entry(
        "mag.recurrence",
        r"\frac{K_{2/3}(y)}{y^2} = \frac{9}{40}",
        "derived",
        "the recurrence relation DLMF 10.29.1, applied twice",
        file=PAGE,
    ),
    Entry(
        "mag.square",
        r"\int_0^\infty K_{2\nu}(z\cosh u)\thinspace du",
        "rearranged",
        "DLMF 10.32.17 with two equal orders, at the argument z/2",
        file=PAGE,
    ),
    Entry(
        "mag.kbar_closed",
        r"\bar K(z) = \frac{9z^2}{80}",
        "derived",
        "mag.kbar with mag.recurrence and mag.square (specfun.mojo mean_k23)",
        file=PAGE,
    ),
    Entry(
        "mag.rate",
        r"\frac{1}{t_\mathrm{pair}} = \frac{2\alpha m_ec^2}",
        "derived",
        "the integral of mag.spectrum over v, averaged over the directions "
        f"({MOJO} MagneticPairs.initialize_kernels)",
        file=PAGE,
    ),
    Entry(
        "mag.scaling",
        r"\frac{1}{t_\mathrm{pair}} = \frac{\alpha m_ec^2}{\hbar}\thinspace b",
        "derived",
        "mag.rate as the field times a function of the photon's parameter",
        file=PAGE,
    ),
    Entry(
        "mag.source",
        r"\epsilon_lQ(\epsilon_l) = \sum_jK_{lj}",
        "model",
        "am3_mojo: the two bins around each electron share it, so that its "
        f"number and its energy are kept ({MOJO} "
        "MagneticPairs.Calc_Magnetic_Pairs)",
        file=PAGE,
    ),
    Entry(
        "mag.step",
        r"N_\gamma(t + \Delta t) = N_\gamma(t)",
        "transcribed",
        "Klinger et al. 2024, eq. B75 (p. 29): the density after a step with a "
        "constant source and a constant loss rate",
        "TeX " + AM3,
        file=PAGE,
    ),
    Entry(
        "mag.mean",
        r"\bar N_\gamma = N_\gamma(t)\thinspace\phi(h)",
        "derived",
        f"the mean of mag.step over the step ({MOJO} _shares_of_step and "
        "MagneticPairs.Calc_Magnetic_Pairs)",
        file=PAGE,
    ),
    Entry(
        "mag.classical",
        r"which is $1.5\thinspace\chi_e$ times the energy",
        "derived",
        "the classical synchrotron spectrum: half of its power is above the "
        "critical energy, 3/2 chi_e of the energy of the particle",
        file=PAGE,
    ),
    Entry(
        "mag.power",
        r"I = -\frac{\alpha m_e^2c^4\chi_e^2}{2\hbar}",
        "transcribed",
        "Berestetskii, Lifshitz & Pitaevskii, eq. 90.25 (p. 383): the power "
        "that one e+- emits",
        LL4,
        file=PAGE,
    ),
    Entry(
        "mag.power_bessel",
        r"I = \frac{\sqrt{3}\thinspace\alpha m_e^2c^4\chi_e^2}{4\pi\hbar}",
        "derived",
        "mag.power with mag.airy",
        file=PAGE,
    ),
    Entry(
        "mag.loss",
        r"G(\chi_\perp) = \frac{\langle I\rangle}",
        "derived",
        "mag.power_bessel averaged over the directions with mag.kbar, over the "
        "classical power (syn_cooling.mojo QuantumLoss)",
        file=PAGE,
    ),
]
# The check of an entry also covers these relations of its display lines.
# common/inventory.py tests that each pin occurs exactly once in the page.
ALSO = {
    "mag.chi": (
        r"\epsilon = \frac{\varepsilon_\gamma}{m_ec^2}",
        r"b = \frac{B}{B_\mathrm{cr}}",
        r"B_\mathrm{cr} = \frac{m_e^2c^3}{e\hbar}",
    ),
    "mag.eq3": (r"x = \left(\frac{\chi_\gamma}{\chi_e\chi_e'}\right)^{2/3}",),
    "mag.airy": (
        r"\mathrm{Ai}'(x) = -\frac{x}{\sqrt{3}\thinspace\pi}",
        r"\xi = \frac{2}{3}x^{3/2}",
    ),
    "mag.v": (
        r"p = \frac{\epsilon_+\epsilon_-}{\epsilon^2} = \frac{1}{4",
        r"\left\vert\frac{d\epsilon_-}{dv}\right\vert = \epsilon\thinspace p",
    ),
    "mag.spectrum": (r"\xi = \frac{2}{3\chi_\gamma p}",),
    "mag.limits": (r"W \approx 0.38\thinspace\frac{\alpha m_e^2c^4}",),
    "mag.rate": (r"z = \frac{2}{3\chi_\perp p} = \frac{8\cosh^2(v/2)}",),
    "mag.source": (
        r"\sum_lK_{lj} = \frac{1}{t_\mathrm{pair}(\epsilon_j)}",
        r"\sum_l2\epsilon_lK_{lj} = \frac{\epsilon_j}",
    ),
    "mag.mean": (
        r"\phi(h) = \frac{1 - e^{-h}}{h}",
        r"\psi(h) = \frac{1 - \phi(h)}{h}",
    ),
    "mag.power_bessel": (r"q(a) = \frac{4 + 5a + 4a^2}{(1 + a)^4}",),
}

# ------------------------------------------------------------- the sources
# Elkina et al. 2011. Their eqs. 1 and 3 have the integral of the Airy function
# and its derivative, which the checks replace by two symbols.
EQ1 = (
    r"\frac{dW_{rad}(\varepsilon_\gamma)}{d\varepsilon_\gamma}="
    r"-\frac{\alpha m^2c^4}{\hbar\varepsilon_e^2}"
)
EQ3 = (
    r"\frac{dW_{cr}(\varepsilon_e)}{d\varepsilon_e}="
    r"\frac{\alpha m^2c^4}{\hbar\varepsilon_\gamma^2}"
)
X_OF_CHI = r"$x=(\chi_\gamma/\chi_e\chi_e')^{2/3}$"
EQ2 = (
    r"\chi=\frac{e\hbar}{m^3c^4}\sqrt{\left(\frac{\varepsilon\vec{E}}{c}"
    "\n"
    r"+\vec{p}\times\vec{H}\right)^2-(\vec{p}\cdot\vec{E})^2}"
)
EQ6A = (
    r"0.23\frac{\alpha m^2c^4}{\hbar\varepsilon_\gamma}\chi_\gamma "
    r"e^{-8/3\chi_\gamma},\quad\chi_\gamma\ll 1"
)
EQ6B = (
    r"W_{cr}\approx 0.38\frac{\alpha"
    "\n"
    r"m^2c^4}{\hbar\varepsilon_\gamma}\chi_\gamma^{2/3},\quad\chi_\gamma\gg 1"
)
# Berestetskii, Lifshitz & Pitaevskii. The units have c = hbar = 1, and
# Phi(x) = sqrt(pi) Ai(x). Their kappa is chi_gamma at theta = pi/2, and w is
# the rate.
# p. 387, eq. 91.8: dw = m^2 e^2 / sqrt(pi) d(e_+)/omega^2 {int_x^inf
# Phi(xi) d(xi) + (2/x - kappa sqrt(x)) Phi'(x)}, with the
# x = (m^3 omega / (|e| H e_+ e_-))^(2/3) of eq. 91.9 (p. 388).
# The text of the PDF does not hold the form of these equations.
# p. 388, eq. 91.11: w = 3^(3/2) |e|^3 H / (2^(9/2) m) e^(-8/(3 kappa)) for
# kappa << 1.
LL_LOW = 3 ** sp.Rational(3, 2) / 2 ** sp.Rational(9, 2)
# p. 388, eq. 91.12: w = 3^(1/6) 5 Gamma^2(2/3) / (2^(4/3) 7 pi^(1/2)
# Gamma(7/6)) |e|^3 H / (m kappa^(1/3)) = 0.38 |e|^3 H / (m kappa^(1/3)) for
# kappa >> 1.
LL_HIGH = (
    3 ** sp.Rational(1, 6)
    * 5
    * sp.gamma(sp.Rational(2, 3)) ** 2
    / (
        2 ** sp.Rational(4, 3)
        * 7
        * sp.sqrt(sp.pi)
        * sp.gamma(sp.Rational(7, 6))
    )
)
LL_MAX = ("has a maximum value of 0.11", "11.")
# Their chi is chi_e, and I_cl = 2 e^2 m^2 chi^2 / (3 hbar^2) (p. 382).
# p. 383, eq. 90.25: I = -e^2 m^2 chi^2 / (2 sqrt(pi) hbar^2) int_0^inf
# (4 + 5 chi x^(3/2) + 4 chi^2 x^3) / (1 + chi x^(3/2))^4 Phi'(x) x dx.
# The text of the PDF does not hold the form of this equation.
LL_POWER = (
    "With two integrations by parts in the first term in (90.23), we find",
    "(90-25)",
)
# p. 383, eq. 90.26: I = I_cl (1 - 55 sqrt(3)/16 chi + 48 chi^2 - ...) for
# chi << 1. These are the factors of chi and of chi^2.
LL_POWER_LOW = (-55 * sp.sqrt(3) / 16, 48)
# p. 384, eq. 90.27: I = 32 Gamma(2/3) e^2 m^2 / (243 hbar^2) (3 chi)^(2/3) for
# chi >> 1. This is the factor of e^2 m^2 / hbar^2 chi^(2/3).
LL_POWER_HIGH = 32 * sp.gamma(sp.Rational(2, 3)) / 243 * 3 ** sp.Rational(2, 3)
# Story & Baring 2014, Sec. 2. B is in units of the critical field.
STORY_HIGH = (
    r"However at higher field strengths, namely"
    "\n"
    r"\teq{B \gtrsim  0.1}, pair production will occur fairly close to"
    "\n"
    r"or at threshold, where Erber's asymptotic expression overestimates"
    "\n"
    r"the exact rate by orders of magnitude"
)
# Klinger et al. 2024. x is the logarithm of the energy.
EQ_B74 = (
    r"\partial_{t}n(x,t)=-\alpha(x,t)n(x,t)+\epsilon(x,t)",
    r"species without advection terms like photons, neutrons and neutrinos "
    r"always fall in this regime",
)
EQ_B75 = (
    r"n(x, t) e^{-\alpha(x,t) \Delta t} + \frac{\epsilon(x,t)}{\alpha(x, t)} "
    r"\left( 1 - e^{-\alpha(x,t) \Delta t} \right)"
)

# ------------------------------------------------------------- the symbols
al, me, cl, hb, qe, BF = sp.symbols("alpha m_e c hbar e B", positive=True)
eg, ee, chg, che, chp = sp.symbols(
    "e_gamma e_e chi_gamma chi_e chi_p", positive=True
)
x, xi, Z, p, eps = sp.symbols("x xi z p epsilon", positive=True)
theta = sp.Symbol("theta", positive=True)
v = sp.Symbol("v", real=True)
n0, src, tau, dt = sp.symbols("N_0 S tau Delta_t", positive=True)
AI, DAI, K23, I13 = sp.symbols("A_int A_der K_23 I_13")
K = sp.Function("K")

CONST = {
    name: mp.mpf(str(sp.N(value, 40)))
    for name, value in mojo_constants.read(
        ("ALPHA", "MASS_E", "H_PLANCK", "B_CRIT", "MEC2_EV")
    ).items()
}
RATE = CONST["ALPHA"] * CONST["MASS_E"] / (CONST["H_PLANCK"] / (2 * mp.pi))


def rhs(tex):
    return latex.sides(tex)[1]


# ------------------------------------------------------------- the page
def source_bracket(tex):
    for old, new in (
        (r"\vphantom{\int\limits_x^\infty}", ""),
        (r"\int\limits_x^\infty {\rm Ai}\,(\xi)\,d\xi", " A "),
        (r"\,{\rm Ai}'(x)", " D "),
        (r"\nonumber\\\left.", ""),
        (r"\left\{", "("),
        (r"\right\}", ")"),
        (r"\right.", ""),
        (r"\frac2{x}", r"\frac{2}{x}"),
    ):
        if old not in tex:
            raise LookupError(f"no {old} in {tex}")
        tex = tex.replace(old, new)
    return tex.strip().rstrip(",")


def source_equation(start):
    text = latex.tex_source(ELKINA)
    if text is None:
        return None
    squeezed = re.sub(r"\s+", " ", text)
    start = re.sub(r"\s+", " ", start)
    i = squeezed.index(start) + len(start)
    body = squeezed[i : squeezed.index(r"\label", i)]
    factor = start.split("=", 1)[1]
    return L.to_sympy(
        factor
        + r"\cdot"
        + source_bracket(body.replace(r"\\ \left.", r"\\\left.")),
        {
            r"\alpha": al,
            "m": me,
            "c": cl,
            r"\hbar": hb,
            r"\varepsilon_\gamma": eg,
            r"\varepsilon_e": ee,
            r"\chi_\gamma": chg,
            "x": x,
            "A": AI,
            "D": DAI,
        },
    )


def page_eq3():
    tex = rhs(L.part(L.display(r"\frac{dW}{d\varepsilon_e} ="), r"\frac{dW}"))
    for old, new in (
        (r"\int_x^\infty\mathrm{Ai}(t)\thinspace dt", " A "),
        (r"\mathrm{Ai}'(x)", " D "),
    ):
        if tex.count(old) != 1:
            raise LookupError(f"no single {old} in {tex}")
        tex = tex.replace(old, new)
    return L.to_sympy(
        tex,
        {
            r"\alpha": al,
            "m_e": me,
            "c": cl,
            r"\hbar": hb,
            r"\varepsilon_\gamma": eg,
            r"\chi_\gamma": chg,
            "x": x,
            "A": AI,
            "D": DAI,
        },
    )


def page_x():
    return L.to_sympy(
        rhs(L.part(L.display(r"\frac{dW}{d\varepsilon_e} ="), "x =")),
        {r"\chi_\gamma": chg, r"\chi_e'": chp, r"\chi_e": che},
    )


def page_b_cr():
    eq = L.display(r"\chi_\gamma = \epsilon\thinspace b\sin\theta")
    formula, number = latex.sides(L.part(eq, r"B_\mathrm{cr} ="))[1:]
    tokens = {"m_e": me, "c": cl, "e": qe, r"\hbar": hb}
    return L.to_sympy(formula, tokens), number.split(r"\ \mathrm")[0]


def page_airy():
    eq = L.display(r"\mathrm{Ai}(x) = \frac{1}{\pi}")
    read = lambda start: rhs(L.part(eq, start))
    swap = lambda tex: tex.replace(r"K_{1/3}(\xi)", " G ").replace(
        r"K_{2/3}(\xi)", " H "
    )
    tokens = {r"\pi": sp.pi, "x": x, "G": I13, "H": K23}
    return (
        L.to_sympy(swap(read(r"\mathrm{Ai}(x)")), tokens),
        L.to_sympy(swap(read(r"\mathrm{Ai}'(x)")), tokens),
        L.to_sympy(read(r"\xi ="), {"x": x}),
    )


def page_p():
    eq = L.display(r"v = \ln\frac{\epsilon_+}{\epsilon_-}")
    return L.to_sympy(latex.sides(L.part(eq, "p ="))[2], {"v": v})


def page_power():
    eq = rhs(L.display(r"I = -\frac{\alpha m_e^2c^4\chi_e^2}{2\hbar}"))
    factor, integrand = eq.split(r"\int_0^\infty")
    old = r"\mathrm{Ai}'(x)\thinspace dx."
    assert integrand.endswith(old), integrand
    tokens = {r"\alpha": al, "m_e": me, "c": cl, r"\hbar": hb, r"\chi_e": che}
    return (
        L.to_sympy(factor, tokens),
        L.to_sympy(
            integrand.replace(old, " D "), {r"\chi_e": che, "x": x, "D": DAI}
        ),
    )


def page_second_power():
    eq = L.display(
        r"I = \frac{\sqrt{3}\thinspace\alpha m_e^2c^4\chi_e^2}{4\pi\hbar}"
    )
    factor, integrand = rhs(L.part(eq, "I =")).split(r"\int_0^\infty")
    assert integrand == (
        r"\xi\thinspace K_{2/3}(\xi)\thinspace "
        r"q\left(\frac{3}{2}\chi_e\xi\right)d\xi"
    ), integrand
    tokens = {
        r"\alpha": al,
        "m_e": me,
        "c": cl,
        r"\hbar": hb,
        r"\pi": sp.pi,
        r"\chi_e": che,
    }
    q = rhs(L.part(eq, "q(a) ="))
    return L.to_sympy(factor, tokens), lambda a: L.to_sympy(q, {"a": a})


def page_orders(tex, argument, power=""):
    tokens = {}
    for letter, n in zip("ABCD", (1, 2, 4, 8)):
        tex = tex.replace(f"K_{{{n}/3}}{power}({argument})", f" {letter} ")
        tokens[letter] = K(sp.Rational(n, 3))
    return tex, tokens


def page_kbar():
    tex, tokens = page_orders(
        rhs(L.display(r"\bar K(z) = \frac{9z^2}{80}")), "z/2", "^2"
    )
    return L.to_sympy(tex, {"z": Z, **tokens})


def page_spectrum():
    eq = L.display(r"\frac{dW}{dv} =")
    tex = rhs(L.part(eq, r"\frac{dW}{dv}"))
    for old, new in (
        (r"K_{2/3}(\xi)", " G "),
        (r"\int_\xi^\infty K_{1/3}(t)\thinspace dt", " H "),
    ):
        if tex.count(old) != 1:
            raise LookupError(f"no single {old} in {tex}")
        tex = tex.replace(old, new)
    tokens = {
        r"\alpha": al,
        "m_e": me,
        "c": cl,
        r"\hbar": hb,
        r"\pi": sp.pi,
        r"\epsilon": eps,
        "p": p,
        "G": K23,
        "H": I13,
    }
    return (
        L.to_sympy(tex, tokens),
        L.to_sympy(rhs(L.part(eq, r"\xi =")), {r"\chi_\gamma": chg, "p": p}),
    )


def page_table(name, first):
    head = rf"| $\chi_\perp$ | {first} |"
    (row,) = L.table(head)
    heads = [c.strip() for c in L.line(head).strip().strip("|").split("|")]
    assert row[0] == rf"${name}(\chi_\perp)$", row
    number = lambda c: c.strip("$").replace("10^4", r"1 \times 10^4")
    return [number(c) for c in heads[1:]], [c.strip("$") for c in row[1:]]


def value_of(text):
    mantissa, _, power = text.partition(r"\times")
    out = mp.mpf(mantissa.strip())
    if power:
        out *= mp.mpf(10) ** int(re.search(r"\^\{?(-?\d+)", power).group(1))
    return out


# ------------------------------------------------------------- the functions
TWO, ONE = mp.mpf(2) / 3, mp.mpf(1) / 3


def int_k13(z):
    top = mp.acosh(2 + (mp.mp.prec + 10) / z)
    return mp.quad(
        lambda u: mp.exp(-z * mp.cosh(u)) * mp.cosh(u / 3) / mp.cosh(u),
        mp.linspace(0, top, 9),
    )


def nodes(a, b, n=64):
    t, w = np.polynomial.legendre.leggauss(n)
    return 0.5 * (b - a) * (t + 1.0) + a, 0.5 * (b - a) * w


def v_top(chi):
    """Above this v, the functions are below e^-60 of their values at v = 0,
    where their argument is 8/(3 chi)."""
    return 2.0 * np.arccosh(np.sqrt(1.0 + 60.0 * 3.0 * chi / 8.0))


@functools.cache
def _spectrum_forms():
    bracket, xi_of = page_spectrum()
    unit = al * me * cl**2 / (hb * eps)
    return (
        sp.lambdify((p, K23, I13), sp.simplify(bracket / unit), "numpy"),
        sp.lambdify((chg, p), xi_of, "numpy"),
        sp.lambdify(v, page_p(), "numpy"),
    )


def spectrum_in_v(chi, vs, isotropic=True):
    """The average over the directions is the integral over mu = tanh(u) of the
    spectrum at chi sin(theta). So it does not use the page's averages of the
    two functions."""
    shape, ratio, p_of = _spectrum_forms()
    u, wu = nodes(0.0, 9.0, 96) if isotropic else (np.zeros(1), np.ones(1))
    weight = wu / np.cosh(u) ** 2 if isotropic else wu
    share = p_of(vs)[:, None]
    z = ratio(chi / np.cosh(u)[None, :], share)
    t, wt = nodes(0.0, 24.0, 256)
    integral = np.einsum(
        "ijk,k->ij",
        np.exp(-np.minimum(z[:, :, None] * np.cosh(t), 700.0)),
        wt * np.cosh(t / 3.0) / np.cosh(t),
    )
    return shape(share, kv(2.0 / 3.0, z), integral) @ weight / chi


def reduced_rate(chi, isotropic=True):
    vs, wv = nodes(0.0, v_top(chi), 160)
    return 2.0 * float(wv @ spectrum_in_v(chi, vs, isotropic))


def rate_limits(chi):
    low = float(LL_LOW) * np.exp(-8.0 / (3.0 * chi))
    return low, float(sp.N(LL_HIGH)) * chi ** (-1.0 / 3.0)


def power_over_classical(chi):
    """This function takes the page's integral over x in each direction, so it
    does not use the page's average of K_2/3."""
    a, wa = nodes(0.0, 0.5 * np.pi, 48)
    factor, integrand = page_power()
    shape = sp.lambdify((che, x, DAI), integrand, "numpy")
    unit = float(factor.subs({al: 1, me: 1, cl: 1, hb: 1, che: 1}))
    s, ws = nodes(np.log(1e-12), np.log(40.0), 400)
    xs = np.exp(s)
    slope = airy(xs)[1]
    power = [
        unit * float((ws * xs) @ shape(c, xs, slope)) / (2.0 / 3.0)
        for c in chi * np.sin(a)
    ]
    return 1.5 * float((wa * np.sin(a) ** 3) @ power)


def page_loss_factor():
    eq = L.display(r"G(\chi_\perp) = \frac{\langle I\rangle}")
    factor, integrand = latex.sides(eq)[2].split(r"\int_0^\infty")
    assert integrand == (
        r" z\thinspace\bar K(z)\thinspace "
        r"q\left(\frac{3}{2}\chi_\perp z\right)dz."
    ), integrand
    return L.to_sympy(factor, {r"\pi": sp.pi})


def loss_factor(chi):
    s, ws = nodes(np.log(1e-18), np.log(60.0), 600)
    z = np.exp(s)
    orders = [sp.Rational(n, 3) for n in (1, 2, 4)]
    average = sp.lambdify((Z, *map(K, orders)), page_kbar(), "numpy")
    k_mean = average(z, *(kv(float(nu), 0.5 * z) ** 2 for nu in orders))
    a = sp.Symbol("a", positive=True)
    q = sp.lambdify(a, page_second_power()[1](a), "numpy")
    return float(page_loss_factor()) * float(
        (ws * z * z) @ (k_mean * q(1.5 * chi * z))
    )


# ------------------------------------------------------------- the checks
@derivation("mag.chi")
def check_chi():
    """Without an electric field, eq. 2 of Elkina et al. is the page's quantum
    parameter for a photon of the momentum epsilon/c at the angle theta. The
    critical field is the code's B_CRIT. The quantum of the gyration equals the
    rest energy in this field."""
    eq = L.display(r"\chi_\gamma = \epsilon\thinspace b\sin\theta")
    bcr, printed = page_b_cr()
    chi = L.to_sympy(
        rhs(L.part(eq, r"\chi_\gamma =")),
        {
            r"\epsilon": eg / (me * cl**2),
            "b": BF / bcr,
            r"\theta": theta,
        },
    )
    # |p x H| = (epsilon/c) B sin(theta)
    paper = qe * hb / (me**3 * cl**4) * (eg / cl) * BF * sp.sin(theta)
    return [
        in_source("Elkina et al. 2011, eq. 2", ELKINA, EQ2),
        exact("eq. 2 without an electric field = the page's", paper - chi),
        exact(
            "hbar e B / (m_e c) = m_e c^2 at B_cr",
            hb * qe * bcr / (me * cl) - me * cl**2,
        ),
        Result(
            "the page's B_cr = the code's",
            rounds_to(CONST["B_CRIT"], printed),
            f"{mp.nstr(CONST['B_CRIT'], 8)} G",
        ),
    ]


@derivation("mag.eq3")
def check_eq3():
    """The page's spectrum of the pair is eq. 3 of Elkina et al., read from
    their TeX, and it is symmetric in the two particles. The book has the same
    equation as eq. 91.8 on p. 387, after the sentence that the check reads.
    Story & Baring state the fields in which the threshold matters."""
    page = page_eq3()
    paper = source_equation(EQ3)
    out = [
        in_source("Elkina et al. 2011, eq. 3 and its x", ELKINA, X_OF_CHI),
        in_pdf(
            "the book, the sentence before eq. 91.8",
            LL4_FILE,
            387,
            "the probability of pair production by an unpolarized photon",
            "therefore be obtained directly by analogy with (90.23)",
            first=LL4_FIRST,
        ),
        in_pdf(
            "the book, its kappa in eq. 91.9",
            LL4_FILE,
            388,
            "The total pair production probability per unit time",
            first=LL4_FIRST,
        ),
        in_source(
            "Story & Baring 2014, Sec. 2, the threshold above 0.1 B_cr",
            STORY,
            STORY_HIGH,
        ),
        exact(
            "x does not change when the two particles change places",
            page_x() - page_x().subs({che: chp, chp: che}, simultaneous=True),
        ),
    ]
    if paper is not None:
        out.append(exact("the page's equation = eq. 3", page - paper))
    return out


@derivation("mag.airy")
def check_airy():
    """The two relations and the integral of the Airy function hold for
    arguments from 10^-4 to 20."""
    ai, dai, xi_of = page_airy()
    f_ai = sp.lambdify((x, I13), ai, "mpmath")
    f_dai = sp.lambdify((x, K23), dai, "mpmath")
    f_xi = sp.lambdify(x, xi_of, "mpmath")
    r = rng(1)
    points = [(log_uniform(r, 1e-4, 20),) for _ in range(12)]
    front = L.line(r"With $d\xi = \sqrt{x}\thinspace dx$, the integral of")
    assert r"divided by $\sqrt{3}\thinspace\pi$" in front
    return [
        numeric(
            "Ai(x)",
            lambda a: f_ai(a, mp.besselk(mp.mpf(1) / 3, f_xi(a))),
            mp.airyai,
            points,
            dps=30,
        ),
        numeric(
            "Ai'(x)",
            lambda a: f_dai(a, mp.besselk(mp.mpf(2) / 3, f_xi(a))),
            lambda a: mp.airyai(a, derivative=1),
            points,
            dps=30,
        ),
        exact(
            "d xi = sqrt(x) dx",
            sp.diff(xi_of, x) - sp.sqrt(x),
        ),
        numeric(
            "the integral of Ai = that of K_1/3 over sqrt(3) pi",
            lambda a: int_k13(f_xi(a)) / (mp.sqrt(3) * mp.pi),
            lambda a: mp.quad(mp.airyai, [a, a + 1, a + 3, a + 8, a + 30]),
            points[:5],
            dps=20,
            tol=mp.mpf("1e-12"),
        ),
    ]


@derivation("mag.v")
def check_v():
    """With epsilon_+ + epsilon_- = epsilon, v gives the energies
    epsilon/(1 + e^-v) and epsilon/(1 + e^v). Their product and the derivative
    are the page's."""
    plus, minus = eps / (1 + sp.exp(-v)), eps / (1 + sp.exp(v))
    page = page_p()
    zero = lambda e: sp.simplify(e.rewrite(sp.exp))
    eq = L.display(r"v = \ln\frac{\epsilon_+}{\epsilon_-}")
    product = latex.sides(L.part(eq, "p ="))[1]
    assert product == r"\frac{\epsilon_+\epsilon_-}{\epsilon^2}", product
    slope = rhs(L.part(eq, r"\left\vert"))
    assert slope == r"\epsilon\thinspace p", slope
    out = []
    for what, e in (
        ("the sum of the energies", plus + minus - eps),
        ("v = ln(epsilon_+/epsilon_-)", sp.exp(v) - plus / minus),
        ("p = the product of the shares", plus * minus / eps**2 - page),
        ("|d epsilon_-/dv| = epsilon p", -sp.diff(minus, v) - eps * page),
    ):
        n = zero(e)
        out.append(Result(what, n == 0, f"exact: {n}"))
    return out


@derivation("mag.spectrum")
def check_spectrum():
    """Eq. 3 times |d epsilon_e/dv| is the page's spectrum in v. The parameters
    of the two particles are their shares of chi_gamma, so x^(3/2) =
    1/(chi_gamma p)."""
    bracket, xi_of = page_spectrum()
    ones = {al: 1, me: 1, cl: 1, hb: 1}
    ours = sp.lambdify((eps, p, K23, I13), bracket.subs(ones), "mpmath")
    f_xi = sp.lambdify((chg, p), xi_of, "mpmath")
    eq3 = sp.lambdify((eg, chg, x, AI, DAI), page_eq3().subs(ones), "mpmath")
    f_x = sp.lambdify((chg, che, chp), page_x(), "mpmath")

    def from_airy(e, c, s):
        arg = f_x(c, c * s, c * (1 - s))
        integral = mp.quad(
            mp.airyai, [arg, arg + 1, arg + 3, arg + 8, arg + 30]
        )
        value = eq3(e, c, arg, integral, mp.airyai(arg, derivative=1))
        return value * e * s * (1 - s)

    def from_page(e, c, s):
        q = s * (1 - s)
        z = f_xi(c, q)
        return ours(e, q, mp.besselk(TWO, z), int_k13(z))

    r = rng(2)
    points = [
        (
            log_uniform(r, 1e3, 1e15),
            log_uniform(r, 0.3, 1e4),
            mp.mpf(r.uniform(0.02, 0.98)),
        )
        for _ in range(8)
    ]
    xs = sp.symbols("s", positive=True)
    return [
        exact(
            "x^(3/2) = 1/(chi_gamma p)",
            page_x().subs({che: chg * xs, chp: chg * (1 - xs)})
            ** sp.Rational(3, 2)
            - 1 / (chg * xs * (1 - xs)),
        ),
        numeric(
            "eq. 3 times |d epsilon_e/dv| = the page's spectrum",
            from_airy,
            from_page,
            points,
            dps=20,
            tol=mp.mpf("1e-12"),
        ),
    ]


@derivation("mag.limits")
def check_limits():
    """The page's limits are eqs. 6a and 6b of Elkina et al. Their factors are
    those of the book, rounded. The integral of the page's spectrum over v goes
    to both limits: its distance from them falls with chi_gamma as a first
    correction does. It also has the maximum that the book gives, 0.11 at
    chi_gamma = 11."""
    eq = L.display(r"W \approx 0.23\thinspace\frac{\alpha m_e^2c^4}")
    low, high = (q for q in latex.parts(eq))
    assert latex.sides(low)[0].startswith(r"W \approx 0.23")
    assert r"\chi_\gamma e^{-8/(3\chi_\gamma)}" in low, low
    assert r"\chi_\gamma^{2/3}" in high and "0.38" in high, high
    line = L.line("The factor 0.23 is ")
    factor = L.to_sympy(latex.between(line, "The factor 0.23 is $", "$"), {})
    at = {c: reduced_rate(c, isotropic=False) for c in (0.02, 0.04, 1e5, 1e6)}
    d = {c: at[c] / rate_limits(c)[c > 1.0] - 1.0 for c in at}
    grid = np.arange(5.0, 20.0, 0.5)
    curve = [reduced_rate(c, isotropic=False) for c in grid]
    top = int(np.argmax(curve))
    return [
        in_source("Elkina et al. 2011, eq. 6a", ELKINA, EQ6A),
        in_source("Elkina et al. 2011, eq. 6b", ELKINA, EQ6B),
        exact("the page's 3 sqrt(3)/(16 sqrt(2)) = eq. 91.11", factor - LL_LOW),
        Result(
            "the factors of the book round to 0.23 and 0.38",
            rounds_to(sp.N(LL_LOW, 30), "0.23")
            and rounds_to(sp.N(LL_HIGH, 30), "0.38"),
            f"{float(LL_LOW):.5f} and {float(sp.N(LL_HIGH)):.5f}",
        ),
        Result(
            "chi_gamma << 1: the first correction is proportional to chi_gamma",
            abs(d[0.04] / d[0.02] - 2.0) < 0.05 and abs(d[0.02]) < 5e-3,
            f"{d[0.02]:.2e} at 0.02, {d[0.04]:.2e} at 0.04",
        ),
        Result(
            "chi_gamma >> 1: the first correction falls as chi_gamma^(-2/3)",
            abs(d[1e5] / d[1e6] / 10.0 ** (2.0 / 3.0) - 1.0) < 0.05
            and abs(d[1e6]) < 1e-3,
            f"{d[1e5]:.2e} at 10^5, {d[1e6]:.2e} at 10^6",
        ),
        in_pdf(
            "the book, the maximum of the rate",
            LL4_FILE,
            388,
            *LL_MAX,
            first=LL4_FIRST,
        ),
        Result(
            "the maximum is 0.11 at chi_gamma = 11",
            round(curve[top], 2) == 0.11 and abs(grid[top] - 11.0) <= 1.0,
            f"{curve[top]:.4f} at {grid[top]:.1f}",
        ),
    ]


def average(f, z):
    half = mp.pi / 2
    return mp.quad(
        lambda a: f(z / mp.cos(a)) * mp.cos(a), [0, half / 2, half * 0.9, half]
    )


@derivation("mag.kbar")
def check_kbar():
    """The two forms of the average of K_2/3 are equal."""
    eq = L.display(r"\bar K(z) = \int_0^1K_{2/3}")
    assert latex.sides(eq)[2] == (
        r"\int_0^\infty\frac{K_{2/3}(z\cosh u)}{\cosh^2u}\thinspace du,"
    ), eq
    second = lambda z: mp.quad(
        lambda u: mp.besselk(TWO, z * mp.cosh(u)) / mp.cosh(u) ** 2,
        [0, 1, 2, 4, 8, 20],
    )
    points = [(mp.mpf(z),) for z in ("0.001", "0.05", "1", "12")]
    return [
        numeric(
            "over the angle = over u",
            lambda z: average(lambda s: mp.besselk(TWO, s), z),
            second,
            points,
            dps=15,
            tol=mp.mpf("1e-9"),
        )
    ]


@derivation("mag.ibar")
def check_ibar():
    """The two forms of the average of the integral of K_1/3 are equal. The
    integration by parts multiplies tanh(u), the integral of dmu, by the
    derivative of the integral of K_1/3 in u. This derivative is -z sinh(u)
    K_1/3(z cosh u). And tanh(u) sinh(u) = cosh(u) - 1/cosh(u)."""
    eq = L.display(r"\bar I(z) = \int_0^1\left[")
    assert latex.sides(eq)[2] == (
        r"z\int_0^\infty K_{1/3}(z\cosh u)\left(\cosh u - "
        r"\frac{1}{\cosh u}\right)du."
    ), eq
    u = sp.Symbol("u", positive=True)
    identity = sp.simplify(
        (sp.tanh(u) * sp.sinh(u) - (sp.cosh(u) - 1 / sp.cosh(u))).rewrite(
            sp.exp
        )
    )
    second = lambda z: (
        z
        * mp.quad(
            lambda t: (
                mp.besselk(ONE, z * mp.cosh(t)) * (mp.cosh(t) - 1 / mp.cosh(t))
            ),
            [0, 1, 2, 4, 8, 20],
        )
    )
    points = [(mp.mpf(z),) for z in ("0.01", "0.3", "2")]
    return [
        Result(
            "tanh(u) sinh(u) = cosh(u) - 1/cosh(u)",
            identity == 0,
            f"exact: {identity}",
        ),
        numeric(
            "over the angle = over u",
            lambda z: average(int_k13, z),
            second,
            points,
            dps=15,
            tol=mp.mpf("1e-8"),
        ),
    ]


@derivation("mag.recurrence")
def check_recurrence():
    """The page's recurrence relation gives K_nu(y)/y as the difference of two
    other orders. The order 2/3 thus gives the orders 5/3 and 1/3, and these
    give the orders of the page, with K_-nu = K_nu."""
    relation = r"K_{\nu+1}(y) - K_{\nu-1}(y) = (2\nu/y)\thinspace K_\nu(y)"
    assert L.inline(relation) == relation
    over_y = lambda nu: (K(nu + 1) - K(abs(nu - 1))) / (2 * nu)
    tex, tokens = page_orders(
        rhs(L.display(r"\frac{K_{2/3}(y)}{y^2} = \frac{9}{40}")), "y"
    )
    r = rng(3)
    points = [
        (mp.mpf(r.uniform(-2, 2)), log_uniform(r, 1e-2, 20)) for _ in range(8)
    ]
    return [
        numeric(
            "the recurrence relation",
            lambda nu, y: mp.besselk(nu + 1, y) - mp.besselk(nu - 1, y),
            lambda nu, y: 2 * nu / y * mp.besselk(nu, y),
            points,
            dps=30,
        ),
        exact(
            "applied twice",
            over_y(sp.Rational(2, 3)).replace(K, over_y)
            - L.to_sympy(tex, tokens),
        ),
    ]


@derivation("mag.square")
def check_square():
    """DLMF 10.32.17 is K_mu(z) K_nu(z) = 2 int_0^inf K_(mu+nu)(2 z cosh(t))
    cosh((mu - nu) t) dt. With mu = nu, and z/2 for z, it is the page's
    equation."""
    eq = L.display(r"\int_0^\infty K_{2\nu}(z\cosh u)\thinspace du")
    assert rhs(eq) == r"\frac{1}{2}\thinspace K_\nu^2(z/2).", eq
    r = rng(4)
    orders = [mp.mpf(n) / 3 for n in (1, 2, 4)] + [
        mp.mpf(r.uniform(0, 2)) for _ in range(3)
    ]
    return [
        numeric(
            "the integral over u",
            lambda nu, z: mp.quad(
                lambda u: mp.besselk(2 * nu, z * mp.cosh(u)),
                mp.linspace(0, mp.acosh(1 + 60 / z), 9),
            ),
            lambda nu, z: mp.besselk(nu, z / 2) ** 2 / 2,
            [(nu, log_uniform(r, 1e-3, 20)) for nu in orders],
            dps=20,
            tol=mp.mpf("1e-14"),
        )
    ]


@derivation("mag.kbar_closed")
def check_kbar_closed():
    """The terms of mag.recurrence, with the integrals of mag.square, give the
    closed form. It is the average over the angle."""
    tex, tokens = page_orders(
        rhs(L.display(r"\frac{K_{2/3}(y)}{y^2} = \frac{9}{40}")), "y"
    )
    # An integral of K_(2 nu) is half of the square of K_nu.
    terms = L.to_sympy(tex, tokens).replace(K, lambda nu: K(nu / 2) / 2)
    closed = page_kbar()
    squares = [K(sp.Rational(n, 3)) for n in (1, 2, 4)]
    form = sp.lambdify((Z, *squares), closed, "mpmath")
    value = lambda z: form(
        z, *(mp.besselk(mp.mpf(n) / 3, z / 2) ** 2 for n in (1, 2, 4))
    )
    return [
        exact("z^2 times the integral of the terms", Z**2 * terms - closed),
        numeric(
            "the closed form = the average over the angle",
            lambda z: average(lambda s: mp.besselk(TWO, s), z),
            value,
            [(mp.mpf(z),) for z in ("0.001", "0.05", "1", "12")],
            dps=15,
            tol=mp.mpf("1e-9"),
        ),
    ]


def rate_from_averages(chi):
    bracket, _ = page_spectrum()
    p_of = sp.lambdify(v, page_p(), "numpy")
    vs, wv = nodes(0.0, v_top(chi), 160)
    u, wu = nodes(0.0, 24.0, 400)
    z = 2.0 / (3.0 * chi * p_of(vs))
    arg = np.minimum(z[:, None] * np.cosh(u), 700.0)
    k_mean = kv(2.0 / 3.0, arg) @ (wu / np.cosh(u) ** 2)
    i_mean = z * (kv(1.0 / 3.0, arg) @ (wu * (np.cosh(u) - 1.0 / np.cosh(u))))
    q = p_of(vs)
    integrand = (1.0 - 2.0 * q) * k_mean + q * i_mean
    return 2.0 * float(wv @ integrand) / (np.sqrt(3.0) * np.pi * chi)


@functools.cache
def both_rates():
    chis = [float(value_of(c)) for c in page_table("T", "0.1")[0]]
    return (
        chis,
        [rate_from_averages(c) for c in chis],
        [reduced_rate(c) for c in chis],
    )


@derivation("mag.rate")
def check_rate():
    """The page's rate with the two averages is the average over the directions
    of the total rate at each direction. The rate per photon has the same factor
    as the spectrum, twice the integral from v = 0."""
    eq = L.display(r"\frac{1}{t_\mathrm{pair}} = \frac{2\alpha m_ec^2}")
    first = L.part(eq, r"\frac{1}{t_\mathrm{pair}}")
    factor = rhs(first).split(r"\int_0^\infty")[0]
    tokens = {
        r"\alpha": al,
        "m_e": me,
        "c": cl,
        r"\hbar": hb,
        r"\pi": sp.pi,
        r"\epsilon": eps,
    }
    bracket, xi_of = page_spectrum()
    assert r"\left[(1 - 2p)\thinspace\bar K(z) + p\thinspace\bar I(z)" in first
    z_forms = latex.sides(L.part(eq, "z ="))[1:]
    chi = sp.Symbol("chi_perp", positive=True)
    forms = [
        L.to_sympy(t, {r"\chi_\perp": chi, "p": p, "v": v}) for t in z_forms
    ]
    chis, ours, direct = both_rates()
    worst = max(abs(a / b - 1.0) for a, b in zip(ours, direct))
    same = sp.simplify((forms[0].subs(p, page_p()) - forms[1]).rewrite(sp.exp))
    return [
        exact(
            "the factor = twice that of the spectrum",
            L.to_sympy(factor, tokens) - 2 * bracket.subs({K23: 1, I13: 2}),
        ),
        exact("z = xi across the field", forms[0] - xi_of.subs(chg, chi)),
        Result("the two forms of z", same == 0, f"exact: {same}"),
        Result(
            "the averages of the two functions = the average of the rate",
            worst < 1e-6,
            f"max rel. difference {worst:.1e} at {len(chis)} values",
        ),
    ]


@derivation("mag.scaling")
def check_scaling():
    """The factor of the rate per gauss, the table of T, the product of energy
    and field at chi_perp = 1 and the two mean times are the page's, with the
    code's constants."""
    eq = L.display(r"\frac{1}{t_\mathrm{pair}} = \frac{\alpha m_ec^2}{\hbar}")
    printed = latex.sides(eq)[2].split(r"\ \mathrm{s}")[0]
    per_gauss = RATE / CONST["B_CRIT"]
    chis, ours, _ = both_rates()
    heads, cells = page_table("T", "0.1")
    wrong = [(c, float(t)) for c, t in zip(cells, ours) if not rounds_to(t, c)]
    line = L.line("A photon has ")
    product = latex.between(line, r"$\varepsilon_\gamma B$ is $", "$")
    unit = CONST["MEC2_EV"] * CONST["B_CRIT"]
    quoted = re.search(
        r"\$\\chi_\\perp\$ = 0\.1 \(([\d.]+) PeV\) lives for ([\d.]+) hours, "
        r"and one of \$\\chi_\\perp\$ = 0\.2 \(([\d.]+) PeV\) lives for (\d+) "
        r"ms",
        line,
    ).groups()
    assert "In a field of $10^4$ G" in line
    at = dict(zip(heads, ours))
    time = lambda c: 1 / (per_gauss * 10**4 * mp.mpf(at[c]))
    energy = lambda c: mp.mpf(c) * unit / 10**4 / mp.mpf("1e15")
    values = (
        energy("0.1"),
        time("0.1") / 3600,
        energy("0.2"),
        time("0.2") * 1000,
    )
    return [
        Result(
            "alpha m_e c^2 / (hbar B_cr)",
            rounds_to(per_gauss, printed),
            f"{mp.nstr(per_gauss, 7)} /s/G",
        ),
        Result(
            "the table of T",
            not wrong,
            f"{len(cells)} values" if not wrong else f"not the page's: {wrong}",
        ),
        Result(
            "energy times field at chi_perp = 1",
            rounds_to(unit, product),
            f"{mp.nstr(unit, 6)} eV G",
        ),
        Result(
            "the energies and mean times in 10^4 G",
            all(rounds_to(a, b) for a, b in zip(values, quoted)),
            ", ".join(mp.nstr(a, 4) for a in values),
        ),
    ]


def page_step():
    tex = rhs(L.display(r"N_\gamma(t + \Delta t) = N_\gamma(t)"))
    start = r"N_\gamma(t)\thinspace e"
    assert tex.count(start) == 1
    return L.to_sympy(
        tex.replace(start, r"F \cdot e"),
        {"F": n0, "S": src, r"\tau": tau, r"\Delta t": dt},
    )


@derivation("mag.step")
def check_step():
    """The page's density is eq. B75 of the AM3 paper, and it solves the
    paper's eq. B74."""
    paper = L.to_sympy(
        EQ_B75.replace("n(x, t)", r"F \cdot")
        .replace(r"\alpha(x,t)", r"\alpha")
        .replace(r"\alpha(x, t)", r"\alpha")
        .replace(r"\epsilon(x,t)", r"\epsilon"),
        {"F": n0, r"\alpha": 1 / tau, r"\epsilon": src, r"\Delta t": dt},
    )
    n = page_step()
    return [
        in_source("eqs. B74 and B75", AM3, *EQ_B74, EQ_B75),
        exact("the page's density = eq. B75", n - paper),
        exact("it solves eq. B74", sp.diff(n, dt) + n / tau - src),
        exact("it starts from the density at t", n.subs(dt, 0) - n0),
    ]


@derivation("mag.mean")
def check_mean():
    """The page's mean is the integral of mag.step over the step, divided by the
    length of the step. The number that the step loses follows from it. The mean
    life of a photon of 1 PeV is that of the page's rate."""
    eq = L.display(r"\bar N_\gamma = N_\gamma(t)\thinspace\phi(h)")
    h = sp.Symbol("h", positive=True)
    phi = L.to_sympy(rhs(L.part(eq, r"\phi(h) =")), {"h": h})
    psi = L.to_sympy(
        rhs(L.part(eq, r"\psi(h) =")).replace(r"\phi(h)", "F"),
        {"F": phi, "h": h},
    )
    mean = L.to_sympy(
        rhs(L.part(eq, r"\bar N_\gamma ="))
        .replace(r"N_\gamma(t)", "F")
        .replace(r"\phi(h)", "G")
        .replace(r"\psi(h)", "H"),
        {"F": n0, "G": phi, "H": psi, "S": src, r"\Delta t": dt},
    ).subs(h, dt / tau)
    s = sp.Symbol("s", positive=True)
    n = page_step()
    integral = sp.integrate(sp.expand(n.subs(dt, s)), (s, 0, dt)) / dt
    line = L.line("Photons of large $\\chi_\\perp$ live much shorter")
    quoted = re.search(
        r"In a field of \$10\^4\$ G, a photon of 1 PeV lives for ([\d.]+) μs",
        line,
    ).group(1)
    b = 10**4 / CONST["B_CRIT"]
    chi = mp.mpf("1e15") / CONST["MEC2_EV"] * b
    life = 1 / (RATE * b * mp.mpf(reduced_rate(float(chi))))
    lost = L.inline(r"N_\gamma(t) + S\Delta t - N_\gamma(t + \Delta t)")
    return [
        exact("the mean of the density over the step", mean - integral),
        Result(
            "the number that the step loses",
            bool(lost)
            and sp.simplify(dt / tau * mean - (n0 + src * dt - n)) == 0,
            "exact: h times the mean = start + source - end",
        ),
        exact(
            "h -> 0: the density at the start of the step",
            sp.limit(phi, h, 0) - 1,
        ),
        Result(
            "the mean life at 1 PeV in 10^4 G",
            rounds_to(life * 10**6, quoted),
            f"{mp.nstr(life * 10**6, 4)} microseconds",
        ),
    ]


@derivation("mag.classical")
def check_classical():
    """Half of the classical synchrotron power is in photons above the critical
    energy, which is 3/2 chi_e of the energy of the particle. With the
    classical limit of eq. 1 of Elkina et al., the argument of the Bessel
    functions is the photon's energy over this critical energy."""

    def share_above(x0):
        t, w = nodes(np.log(x0), np.log(60.0), 400)
        u, wu = nodes(0.0, 14.0, 500)
        r = np.exp(t)
        inner = np.exp(-np.minimum(np.outer(r, np.cosh(u)), 700.0)) @ (
            wu * np.cosh(5.0 * u / 3.0) / np.cosh(u)
        )
        return 9.0 * np.sqrt(3.0) / (8.0 * np.pi) * float(w @ (r * r * inner))

    half = share_above(1.0)
    everything = share_above(1e-7)
    y = sp.Symbol("y", positive=True)
    arg = sp.Rational(2, 3) * (chg / (che * chp)).subs(
        {chg: che * y, chp: che * (1 - y)}
    )
    return [
        exact(
            "y << 1: the argument 2/3 x^(3/2) of eq. 1 = y / (3/2 chi_e)",
            sp.limit(arg / y, y, 0) - 1 / (sp.Rational(3, 2) * che),
        ),
        Result(
            "the classical spectrum: all of the power, and half of it above "
            "the critical energy",
            abs(everything - 1.0) < 1e-5 and abs(half - 0.5) < 1e-5,
            f"{everything:.6f} and {half:.6f}",
        ),
        Result(
            "chi_e = 2/3: the critical energy is that of the particle",
            "for $\\chi_e$ above 2/3" in L.line("By default, AM³ takes"),
            "1.5 times 2/3 = 1",
        ),
    ]


def power_limits():
    factor, integrand = page_power()
    factor = factor / (al * me**2 * cl**4 / hb * che**2)
    third = sp.Rational(1, 3)
    a = sp.Symbol("a", positive=True)
    shape = sp.simplify((integrand / DAI / x).subs(x, (a / che) ** (2 * third)))

    def moment(power):
        """The integral of x^power Ai'(x), by parts from the Mellin transform
        of Ai (DLMF 9.10.17)."""
        s = (power + 2) * third
        return -sp.gamma(power + 1) / (3**s * sp.gamma(s))

    series = sp.series(shape, a, 0, 3).removeO()
    low = [
        sp.simplify(
            factor * series.coeff(a, n) * moment(1 + sp.Rational(3 * n, 2))
        )
        for n in range(3)
    ]
    # For chi_e >> 1, the fraction falls at small x, where Ai' is Ai'(0). Then
    # x dx is 2/3 chi_e^(-4/3) a^(1/3) da.
    top = sp.Poly(sp.numer(sp.together(shape)), a)
    beta = lambda s: sp.gamma(s) * sp.gamma(4 - s) / sp.gamma(4)
    high = sum(c * beta(4 * third + n) for (n,), c in top.terms())
    return low, factor * sp.airyaiprime(0) * 2 * third * high


@derivation("mag.power")
def check_power():
    """The page's power is the integral of the photon energy over eq. 1 of
    Elkina et al., read from their TeX. Let y be the photon's share of the
    energy of the e+-. Two integrations by parts, with Ai'' = x Ai, replace the
    integral of the Airy function by its derivative. The boundary terms vanish,
    because y is 0 at x = 0 and the Airy function falls exponentially. The power
    has the limits that the book gives, and the first one is the classical
    power."""
    factor, integrand = page_power()
    y, gamma = sp.symbols("y gamma", positive=True)
    kept = che * x ** sp.Rational(3, 2)
    share = kept / (1 + kept)
    low, high = power_limits()
    classical = L.to_sympy(
        rhs(L.inline(r"I_\mathrm{cl} = 2\alpha m_e^2c^4\chi_e^2/(3\hbar)")),
        {r"\alpha": al, "m_e": me, "c": cl, r"\hbar": hb, r"\chi_e": che},
    )
    chi = gamma * BF * qe * hb / (me**2 * cl**3) * sp.sin(theta)
    out = [
        in_pdf(
            "the book, eq. 90.25", LL4_FILE, 383, *LL_POWER, first=LL4_FIRST
        ),
        in_pdf_order(
            "the book, the numbers of eq. 90.26",
            LL4_FILE,
            383,
            "55",
            "48",
            "(90.26)",
            first=LL4_FIRST,
        ),
        in_pdf_order(
            "the book, the numbers of eq. 90.27",
            LL4_FILE,
            384,
            "243",
            "(90.27)",
            first=LL4_FIRST,
        ),
        exact(
            "chi_e << 1: the page's classical power",
            low[0] * al * me**2 * cl**4 / hb * che**2 - classical,
        ),
        exact(
            "the classical power = 2/3 e^4 (gamma B sin(theta))^2 / (m^2 c^3)",
            classical.subs({al: qe**2 / (hb * cl), che: chi})
            - sp.Rational(2, 3)
            * qe**4
            * (gamma * BF * sp.sin(theta)) ** 2
            / (me**2 * cl**3),
        ),
        exact("eq. 90.26, the term in chi", low[1] / low[0] - LL_POWER_LOW[0]),
        exact(
            "eq. 90.26, the term in chi^2", low[2] / low[0] - LL_POWER_LOW[1]
        ),
        exact("eq. 90.27", sp.simplify(sp.expand_func(high - LL_POWER_HIGH))),
        exact(
            "chi_e x^(3/2) = the photon's energy over the rest",
            (che * page_x() ** sp.Rational(3, 2)).subs(
                {chg: che * y, chp: che * (1 - y)}
            )
            - y / (1 - y),
        ),
    ]
    paper = source_equation(EQ1)
    if paper is not None:
        emitted = sp.expand((y * ee**2 * paper).subs(chg, che * y))
        whole = sp.integrate(emitted.coeff(AI), (y, 0, share))
        out.append(
            exact(
                "the photon energy integrated over eq. 1 = the page's power",
                emitted.coeff(DAI).subs(y, share) * sp.diff(share, x)
                - sp.diff(whole / x, x)
                - factor * integrand / DAI,
            )
        )
    return out


@derivation("mag.power_bessel")
def check_power_bessel():
    """The page's xi and its form of Ai' turn the power into the page's second
    form. There, chi_e x^(3/2) is 3/2 chi_e xi."""
    factor, integrand = page_power()
    second, q = page_second_power()
    _, slope, xi_of = page_airy()
    over_xi = second * xi * K23 * q(sp.Rational(3, 2) * che * xi)
    return [
        exact(
            "the power as an integral over xi",
            factor * integrand.subs(DAI, slope)
            - over_xi.subs(xi, xi_of) * sp.diff(xi_of, x),
        )
    ]


@derivation("mag.loss")
def check_loss():
    """The factor of G is that of mag.power_bessel over the classical power,
    with the average 2/3 of sin^2(theta). G is the average of mag.power over the
    directions. The table and the power law at large chi_perp are the page's.
    In all directions, the classical power is the code's classical loss,
    4/3 sigma_T c U_B gamma^2."""
    mu, gamma, mass = sp.symbols("mu gamma m", positive=True)
    mean_square = sp.integrate(1 - mu**2, (mu, 0, 1))
    classical = (
        mean_square * sp.Rational(2, 3) * al * me**2 * cl**4 * che**2 / hb
    )
    bcr, _ = page_b_cr()
    thomson = 8 * sp.pi / 3 * (qe**2 / (me * cl**2)) ** 2
    heads, cells = page_table("G", "0.001")
    ours = [loss_factor(float(value_of(c))) for c in heads]
    wrong = [(c, g) for c, g in zip(cells, ours) if not rounds_to(g, c)]
    chis = (1e-3, 0.1, 3.0, 100.0, 1e4)
    worst = max(abs(power_over_classical(c) / loss_factor(c) - 1) for c in chis)
    fall = np.log10(loss_factor(1e9) / loss_factor(1e10))
    L.inline(r"\chi_\perp = \gamma b\thinspace(m_e/m)^2")
    return [
        exact(
            "the factor of G",
            page_loss_factor() - page_second_power()[0] / classical,
        ),
        Result(
            "G = the average of the power over the directions",
            worst < 1e-8,
            f"max rel. difference {worst:.1e} at {len(chis)} values",
        ),
        Result(
            "the table of G",
            not wrong,
            f"{len(cells)} values" if not wrong else f"not the page's: {wrong}",
        ),
        Result(
            "chi_perp >> 1: G falls as chi_perp^(-4/3)",
            abs(fall - 4.0 / 3.0) < 1e-5,
            f"the power is -{fall:.6f} between 10^9 and 10^10",
        ),
        exact(
            "the classical power in all directions = 4/3 sigma_T c U_B gamma^2",
            classical.subs({al: qe**2 / (hb * cl), che: gamma * BF / bcr})
            - sp.Rational(4, 3)
            * thomson
            * cl
            * (BF**2 / (8 * sp.pi))
            * gamma**2,
        ),
        exact(
            "the critical field grows with the square of the mass",
            bcr / bcr.subs(me, mass) - (me / mass) ** 2,
        ),
    ]
