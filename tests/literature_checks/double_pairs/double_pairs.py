"""These derivation checks compare the page on double pair production,
tests/literature_checks/double_pairs/README.md, with its sources:
  - Heiter et al. (2018, Astropart. Phys. 102, 39), TeX: the cross section of
    double pair production (Sec. 4.3) and that of a single pair (Sec. 4.2).
  - Demidov & Kalashev (2009, J. Exp. Theor. Phys. 108, 764), TeX: the
    energies and directions of the four particles (Sec. 2, eqs. 1 to 4) and the
    loss rate of the photons (Sec. 3, eqs. 9 and 10).
The checks read the equations from the TeX. The equation numbers are those of
the PDF. The electron mass and the Thomson cross section are the code's
(src/am3_mojo/utils/constants.mojo).

tests/unit/test_added_processes.py takes from here the rate of the page as a
closed form (mean_rate) and the page's Phi (page_phi) in its variable r.

Run from the repository root:
  .venv/bin/python tests/literature_checks/common/run.py double_pairs
"""

import functools

import mpmath as mp
import sympy as sp

import latex
import mojo_constants
from verify import (
    Entry,
    Result,
    derivation,
    exact,
    in_source,
    log_uniform,
    numeric,
    rng,
    rounds_to,
)

PAGE = "double_pairs"
L = latex.page(PAGE)
HEITER = "arXiv-1710.11406v2.tar.gz"
DEMIDOV = "arXiv-0812.0859v2.tar.gz"
MOJO = "gamma_gamma/double_pairs.mojo"

# common/inventory.py reads the equations of this module from this list.
INVENTORY = [
    Entry(
        "dpp.sigma",
        r"\sigma_{4e}(s) = \sigma_\infty\left(1 -",
        "transcribed",
        "Heiter et al. 2018, Sec. 4.3, after Brown et al. 1973 "
        f"({MOJO} double_pair_sigma)",
        "TeX " + HEITER,
        file=PAGE,
    ),
    Entry(
        "dpp.where",
        r"up to $\sqrt s$ = 0.74 GeV, where the two cross sections are equal",
        "derived",
        "dpp.sigma at half of its limit, and against the cross section of a "
        "single pair (Heiter et al. 2018, Sec. 4.2)",
        "TeX " + HEITER,
        file=PAGE,
    ),
    Entry(
        "dpp.shape",
        r"\frac{d\sigma}{dE^\ast} = \frac{\sigma_{4e}(s)}{\sqrt s}",
        "transcribed",
        "Demidov & Kalashev 2009, eq. 1: the energy of each particle in the "
        "cm frame",
        "TeX " + DEMIDOV,
        file=PAGE,
    ),
    Entry(
        "dpp.integrals",
        r"\int_0^1r\phi(r)\thinspace dr = 1",
        "transcribed",
        "Demidov & Kalashev 2009, eqs. 2 and 3: the energy and the number of "
        "the four particles",
        "TeX " + DEMIDOV,
        file=PAGE,
    ),
    Entry(
        "dpp.phi",
        r"\phi(r) = \frac{5}{3} + (2r - 1)^2",
        "transcribed",
        "Demidov & Kalashev 2009, eq. 4: the fit for high energies "
        f"({MOJO} double_pair_spectrum)",
        "TeX " + DEMIDOV,
        file=PAGE,
    ),
    Entry(
        "dpp.source_frame",
        r"E = re",
        "derived",
        "the boost of a particle that moves along the axis of the collision",
        file=PAGE,
    ),
    Entry(
        "dpp.second",
        r"E_2 = e_2 + \frac{M^2 + p_T^2}{4e_2}",
        "derived",
        "the energy and the momentum along the axis of the two pairs",
        file=PAGE,
    ),
    Entry(
        "dpp.near",
        r"r = \frac{E - 1}{e - 2}",
        "model",
        "am3_mojo: both particles have at least their rest energy "
        f"({MOJO} DoublePairs._build_pairs)",
        file=PAGE,
    ),
    Entry(
        "dpp.rate",
        r"\alpha(e_1) = c\int d\ln e_2\thinspace n_\gamma(e_2)",
        "derived",
        "the mean over the directions of the rate, and Demidov & Kalashev "
        f"2009, eqs. 9 and 10 ({MOJO} DoublePairs._build_loss)",
        "TeX " + DEMIDOV,
        file=PAGE,
    ),
    Entry(
        "dpp.dominates",
        "the product of the two photon energies is above 0.27 GeV²",
        "derived",
        "dpp.rate with the cross sections of two pairs and of one pair",
        "TeX " + HEITER,
        file=PAGE,
    ),
    Entry(
        "dpp.grid",
        r"e_lQ(e_l) = \sum_jK_{lj}\thinspace\alpha_jn_j",
        "model",
        "am3_mojo: the two bins around each electron share it, so that its "
        f"number and its energy are kept ({MOJO} "
        "DoublePairs.Calc_Double_Pairs)",
        file=PAGE,
    ),
]
# The check of an entry also covers these relations of its display lines.
# common/inventory.py tests that each pin occurs exactly once in the page.
ALSO = {
    "dpp.sigma": (r"\sigma_\infty = 6.45\ \mu\mathrm{b}",),
    "dpp.shape": (r"r = \frac{2E^\ast}{\sqrt s}",),
    "dpp.integrals": (r"\int_0^1\phi(r)\thinspace dr = 2",),
    "dpp.source_frame": (r"\frac{dn}{dr} = \frac{\phi(r)}{2}",),
    "dpp.rate": (r"\Psi(U) = \int_{16}^{U}s\thinspace\sigma_{4e}(s)",),
    "dpp.grid": (
        r"\sum_lK_{lj} = 1",
        r"\sum_le_lK_{lj} = \frac{e_j}{2}",
    ),
}

# ------------------------------------------------------------- the sources
# Heiter et al. 2018.
SIGMA_DPP = r"\SI{6.45}{\micro\barn}\left(1-\frac{16 m_e^2 c^4}{s} \right)^6"
SIGMA_PP = (
    r"\sigma_\mathrm{PP} =& \frac{3}{16}\; \sigma_\mathrm{T}\; (1-\beta^2)",
    r"\left[ (3-\beta^4) \ln\left( \frac{1+\beta}{1-\beta} \right) "
    r"- 2 \beta (2-\beta^2) \right]",
    r"$\beta(s) = (1 - 4 m_e^2 c^4 s^{-1})^{1/2}$",
)
# Demidov & Kalashev 2009.
EQ1 = (
    r"\frac{d\sigma}{dE^*} \equiv \frac{1}{\sqrt{s}} \phi"
    "\n"
    r"\left(\frac{E^*}{\sqrt{s}/2},s\right)\sigma_{tot}(s)"
)
ENERGY = (
    r"\sqrt{s}\sigma_{tot}(s) = 4\int_0^{\sqrt{s}/2} E^*"
    "\n"
    r"\frac{d\sigma}{dE^*}\,dE^*"
)
EQ2 = r"\int_0^1 r\phi (r,s)\,dr = 1\;. \label{phiIntR}"
NUMBER = r"\sigma_{tot}(s) = \int_0^{\sqrt{s}/2} \frac{d\sigma}{dE^*}\,dE^*"
EQ3 = r"\int_0^1 \phi (r,s)\,dr = 2\;. \label{phiInt}"
EQ4 = r"\frac{5}{3} + (2r-1)^2"
CONE = (
    r"$ \mid 1 - \cos{\Theta^*} \mid < 1/50$ is 96.8\% for"
    "\n"
    r"$\sqrt{s}=1.0$~GeV"
)
SAME_SIDE = (
    r"the probability of producing two forward secondaries of the same type"
)
SAME_SIDE_RATE = r"is of order $10^{-3}$"
BORDERS = (
    r"these distributions are concentrated at the borders of the plot",
    r"1) $\sqrt{s}$ =",
    r"3) $\sqrt{s}$ = $10.0$~GeV",
)
NONLEADING = (
    r"Here we neglect the nonleading pair"
    "\n"
    r"produced in the interaction."
)
EQ9 = (
    r"- \frac{N_{\gamma}(E_{\gamma},t)}{8E_{\gamma}^2}",
    r"\int_{s_{th}}^{s_{max}} ds\,s\, \sigma_{\rm DPP} (s)",
    r"I_{\epsilon}(\frac{s}{4E_{\gamma}}) \label{gammaeqs}",
)
EQ10 = (
    r"I_{\epsilon}(x) = \int_x^{\epsilon_{max}}"
    r"\frac{n(\epsilon)}{\epsilon^2}d\epsilon"
)

# ------------------------------------------------------------- the symbols
s, sinf, me, cl = sp.symbols("s sigma_inf m_e c", positive=True)
r, e, E, e1, e2, U = sp.symbols("r e E e_1 e_2 U", positive=True)
M, pT = sp.symbols("M p_T", positive=True)

CONST = {
    name: mp.mpf(str(sp.N(value, 40)))
    for name, value in mojo_constants.read(
        ("SIGMA_T", "MICROBARN", "MEC2_EV")
    ).items()
}


# ------------------------------------------------------------- the page
def rhs(tex):
    return latex.sides(tex)[1]


def page_sigma():
    eq = L.display(r"\sigma_{4e}(s) = \sigma_\infty\left(1 -")
    tex = rhs(L.part(eq, r"\sigma_{4e}(s)"))
    full = L.to_sympy(tex, {r"\sigma_\infty": sinf, "m_e": me, "c": cl, "s": s})
    return full.subs({me: 1, cl: 1})


def page_limit():
    eq = L.display(r"\sigma_{4e}(s) = \sigma_\infty\left(1 -")
    return rhs(L.part(eq, r"\sigma_\infty =")).split(r"\ \mu")[0]


def page_phi():
    return L.to_sympy(
        rhs(L.display(r"\phi(r) = \frac{5}{3} + (2r - 1)^2")), {"r": r}
    )


def page_fraction():
    eq = L.display(r"\alpha(e_1) = c\int d\ln e_2")
    tex = rhs(L.part(eq, r"\alpha(e_1)"))
    head = r"c\int d\ln e_2\thinspace n_\gamma(e_2)\thinspace"
    if not tex.startswith(head) or tex.count(r"\Psi(4e_1e_2)") != 1:
        raise LookupError(tex)
    psi = sp.Symbol("P", positive=True)
    return psi, L.to_sympy(
        tex[len(head) :].replace(r"\Psi(4e_1e_2)", " P "),
        {"P": psi, "e_1": e1, "e_2": e2},
    )


@functools.cache
def page_psi():
    eq = L.display(r"\alpha(e_1) = c\int d\ln e_2")
    tex = rhs(L.part(eq, r"\Psi(U) =")).rstrip(".")
    if tex != r"\int_{16}^{U}s\thinspace\sigma_{4e}(s)\thinspace ds":
        raise LookupError(tex)
    primitive = sp.integrate(sp.expand(s * page_sigma()), s)
    return primitive.subs(s, U) - primitive.subs(s, 16)


@functools.cache
def _rate_form():
    psi, fraction = page_fraction()
    full = fraction.subs(psi, page_psi().subs(U, 4 * e1 * e2))
    limit = sp.Rational(page_limit())
    return sp.lambdify((e1, e2), full.subs(sinf, limit), "mpmath")


def mean_rate(product):
    """The mean of (1 - cos) sigma_4e over the directions [microbarn], for two
    photons whose energies have this product [m_e^2 c^4]. It is zero below the
    threshold, 4."""
    product = mp.mpf(product)
    if product <= 4:
        return mp.mpf(0)
    # The closed form cancels near the threshold.
    with mp.workdps(40):
        return +_rate_form()(product, mp.mpf(1))


def single_pair_sigma(v):
    """Heiter et al. print this cross section of a single pair (SIGMA_PP). It
    is in microbarn, at s = v m_e^2 c^4."""
    beta = mp.sqrt(1 - 4 / mp.mpf(v))
    thomson = CONST["SIGMA_T"] / CONST["MICROBARN"]
    # (1 + beta)/(1 - beta) = (1 + beta)^2 s/4
    log = mp.log((1 + beta) ** 2 * v / 4)
    bracket = (3 - beta**4) * log - 2 * beta * (2 - beta**2)
    return mp.mpf(3) / 16 * thomson * (4 / mp.mpf(v)) * bracket


# ------------------------------------------------------------- the checks
@derivation("dpp.sigma")
def check_sigma():
    """The page's cross section is that of Heiter et al., read from their TeX.
    It is zero at the threshold, which is the rest energy of four particles."""
    page = page_sigma()
    out = [
        in_source("Heiter et al. 2018, Sec. 4.3", HEITER, SIGMA_DPP),
        in_source(
            "Heiter et al. 2018 follow Brown et al.",
            HEITER,
            r"We follow \cite{Brown_DPP} in approximating",
        ),
        exact("zero at s = 16 m_e^2 c^4 = (4 m_e c^2)^2", page.subs(s, 16)),
        exact("the limit", sp.limit(page, s, sp.oo) - sinf),
    ]
    paper = L.to_sympy(
        SIGMA_DPP.replace(r"\SI{6.45}{\micro\barn}", "6.45"),
        {"m_e": me, "c": cl, "s": s},
    ).subs({me: 1, cl: 1})
    ours = page.subs(sinf, sp.Rational(page_limit()))
    out.append(
        exact("the page's equation = theirs", sp.nsimplify(paper) - ours)
    )
    return out


@derivation("dpp.where")
def check_where():
    """The cm energies at which the cross section is half of its limit and at
    which it equals that of a single pair."""
    f = sp.lambdify(s, page_sigma().subs(sinf, 1), "mpmath")
    limit = mp.mpf(page_limit())
    half = mp.findroot(lambda v: f(v) - mp.mpf(1) / 2, (100, 200))
    equal = mp.findroot(
        lambda x: mp.log(single_pair_sigma(mp.exp(x)) / limit / f(mp.exp(x))),
        (mp.log(1e6), mp.log(1e7)),
    )
    mev = lambda v: mp.sqrt(v) * CONST["MEC2_EV"] / 10**6
    line = L.line("The cross section reaches half of its limit at ")
    printed_half = latex.between(line, r"at $\sqrt s$ = ", " MeV")
    printed_equal = latex.between(line, r"up to $\sqrt s$ = ", " GeV")
    return [
        in_source("Heiter et al. 2018, Sec. 4.2", HEITER, *SIGMA_PP),
        Result(
            "half of the limit",
            rounds_to(mev(half), printed_half),
            f"{mp.nstr(mev(half), 5)} MeV",
        ),
        Result(
            "equal to the cross section of a single pair",
            rounds_to(mev(mp.exp(equal)) / 1000, printed_equal),
            f"{mp.nstr(mev(mp.exp(equal)) / 1000, 5)} GeV",
        ),
        Result(
            "above, a single pair is less likely",
            all(
                single_pair_sigma(mp.exp(equal) * k)
                < limit * f(mp.exp(equal) * k)
                for k in (1.1, 10, 1e4, 1e10)
            ),
            "at 1.1, 10, 10^4 and 10^10 times this s",
        ),
    ]


@derivation("dpp.shape")
def check_shape():
    """The page's distribution is eq. 1 of Demidov & Kalashev. The sentences
    about the directions of the particles are theirs."""
    eq = L.display(r"\frac{d\sigma}{dE^\ast} = \frac{\sigma_{4e}(s)}{\sqrt s}")
    first, second = latex.parts(eq)
    assert rhs(first) == (r"\frac{\sigma_{4e}(s)}{\sqrt s}\thinspace\phi(r)"), (
        first
    )
    assert rhs(second).rstrip(".") == r"\frac{2E^\ast}{\sqrt s}", second
    return [
        in_source("Demidov & Kalashev 2009, eq. 1", DEMIDOV, EQ1),
        in_source("the directions at 1 GeV", DEMIDOV, CONE),
        in_source(
            "two particles of one charge on the same side",
            DEMIDOV,
            SAME_SIDE,
            SAME_SIDE_RATE,
        ),
    ]


@derivation("dpp.integrals")
def check_integrals():
    """The two integrals follow from eq. 1 with the number and the energy of
    the four particles: E* = r sqrt(s)/2, so the integral of d sigma/dE* is
    the integral of phi over 2, and four times the integral of E* d sigma/dE*
    is sqrt(s) times the integral of r phi."""
    W, sig = sp.symbols("W sigma", positive=True)
    f = sp.Function("phi")
    per_energy = sig / W * f(r)
    number = per_energy * W / 2 / (sig * f(r))
    total = 4 * (r * W / 2) * per_energy * W / 2 / (W * sig * r * f(r))
    eq = L.display(r"\int_0^1r\phi(r)\thinspace dr = 1")
    energy, count = latex.parts(eq)
    return [
        in_source("Demidov & Kalashev 2009, eq. 2", DEMIDOV, ENERGY, EQ2),
        in_source("Demidov & Kalashev 2009, eq. 3", DEMIDOV, NUMBER, EQ3),
        exact(
            "the number: the integral of phi",
            number - sp.Integer(1) / L.to_sympy(rhs(count).rstrip("."), {}),
        ),
        exact(
            "the energy: the integral of r phi",
            total - L.to_sympy(rhs(energy), {}),
        ),
    ]


@derivation("dpp.phi")
def check_phi():
    """The page's fit is eq. 4, read from the TeX, and it has both
    integrals."""
    page = page_phi()
    paper = L.to_sympy(EQ4, {"r": r})
    return [
        in_source(
            "Demidov & Kalashev 2009, eq. 4",
            DEMIDOV,
            r"\phi_{fit}(r) = " + EQ4 + ".",
        ),
        in_source("the energies of the computations", DEMIDOV, *BORDERS),
        exact("the page's fit = eq. 4", page - paper),
        exact("the integral of phi is 2", sp.integrate(page, (r, 0, 1)) - 2),
        exact(
            "the integral of r phi is 1",
            sp.integrate(r * page, (r, 0, 1)) - 1,
        ),
    ]


@derivation("dpp.source_frame")
def check_source_frame():
    """Two photons e_1 and e_2 that meet head-on have s = 4 e_1 e_2, and their
    cm frame moves with the velocity (e_1 - e_2)/(e_1 + e_2) along e_1. A
    massless particle that takes the share r of the photon e_1 there has the
    energy r e_1 in the frame of the source. On the other side, it has r e_2.
    The photons also meet at other angles. The share is then the same, because
    a particle with r times the four-momentum of the photon has r times its
    energy in every frame."""
    eq = L.display(r"E = re")
    first, second = latex.parts(eq)
    lab = L.to_sympy(rhs(first).replace("re", r"r \cdot e"), {"r": r, "e": e})
    per_photon = L.to_sympy(
        rhs(second).replace(r"\phi(r)", "F").rstrip("."), {"F": page_phi()}
    )
    W = 2 * sp.sqrt(e1 * e2)
    gamma, beta = (e1 + e2) / W, (e1 - e2) / (e1 + e2)
    energy = r * W / 2
    forward = gamma * (energy + beta * energy)
    backward = gamma * (energy - beta * energy)
    return [
        exact(
            "the cm frame: gamma^2 (1 - beta^2) = 1",
            gamma**2 * (1 - beta**2) - 1,
        ),
        exact(
            "the pair that follows e_1", sp.simplify(forward) - lab.subs(e, e1)
        ),
        exact(
            "the pair that follows e_2",
            sp.simplify(backward) - lab.subs(e, e2),
        ),
        exact(
            "one electron per photon",
            sp.integrate(per_photon, (r, 0, 1)) - 1,
        ),
        exact(
            "its mean energy is e/2",
            sp.integrate(per_photon * lab, (r, 0, 1)) - e / 2,
        ),
    ]


@derivation("dpp.second")
def check_second():
    """With P = energy + momentum and N = energy - momentum along the photon
    e_1, each pair has P N = M^2 + p_T^2. The sums over both pairs are P = 2
    e_1 and N = 2 e_2. The page's E_2 gives the pair that follows e_2 the
    whole N. The exact solution, at random masses, differs from it by a term
    that falls as 1/e_1. The energy E_2 is never below the mass of the pair."""
    page = L.to_sympy(
        rhs(L.display(r"E_2 = e_2 + \frac{M^2 + p_T^2}{4e_2}")).rstrip("."),
        {"M": M, "p_T": pT, "e_2": e2},
    )
    line = L.line("The second term comes from the photon $e_1$.")
    share = L.to_sympy(
        latex.between(line, "It is the share $", "$"),
        {"M": M, "p_T": pT, "e_1": e1, "e_2": e2},
    )
    N = 2 * e2
    E2 = sp.lambdify((e2, M, pT), page, "mpmath")

    def solved(a, b, m1, m2, pt):
        t1, t2 = m1**2 + pt**2, m2**2 + pt**2
        n = mp.findroot(lambda n: n + t1 / (2 * a - t2 / n) - 2 * b, 2 * b)
        return (n + t2 / n) / 2

    g = rng(3)
    sample = [
        (
            log_uniform(g, 0.01, 10),
            mp.mpf(g.uniform(2, 6)),
            mp.mpf(g.uniform(2, 6)),
            mp.mpf(g.uniform(0, 3)),
        )
        for _ in range(6)
    ]
    worst = {}
    for a in (mp.mpf(10) ** 6, mp.mpf(10) ** 8):
        worst[a] = max(
            abs(solved(a, b, m1, m2, pt) / E2(b, m2, pt) - 1)
            for b, m1, m2, pt in sample
        )
    low, high = worst.values()
    return [
        exact(
            "E_2 = (N + (M^2 + p_T^2)/N)/2 with N = 2 e_2",
            (N + (M**2 + pT**2) / N) / 2 - page,
        ),
        exact("the second term over e_1", (page - e2) / e1 - share),
        Result(
            "the exact energy goes to E_2 as 1/e_1",
            low < 1e-2 and abs(high * 100 / low - 1) < 0.05,
            f"differences {mp.nstr(low, 2)} at 10^6, {mp.nstr(high, 2)} at "
            "10^8",
        ),
        exact(
            "E_2 - M = (e_2 - M/2)^2/e_2 for p_T = 0, never negative",
            page.subs(pT, 0) - M - (e2 - M / 2) ** 2 / e2,
        ),
        in_source(
            "the pair that Demidov & Kalashev neglect", DEMIDOV, NONLEADING
        ),
    ]


@derivation("dpp.near")
def check_near():
    """The share is 0 where the electron is at rest and 1 where the positron
    is, so both have at least their rest energy. The two shares add up to 1,
    and the mean energy is e/2."""
    page = L.to_sympy(
        rhs(L.display(r"r = \frac{E - 1}{e - 2}")).rstrip("."),
        {"E": E, "e": e},
    )
    phi = page_phi()
    (energy,) = sp.solve(page - r, E)
    return [
        exact("r = 0 at E = 1", page.subs(E, 1)),
        exact("r = 1 at E = e - 1", page.subs(E, e - 1) - 1),
        exact("the positron has 1 - r", page.subs(E, e - E) - (1 - page)),
        exact("phi(1 - r) = phi(r)", phi.subs(r, 1 - r) - phi),
        exact(
            "the mean energy is e/2",
            sp.integrate(phi / 2 * energy, (r, 0, 1)) - e / 2,
        ),
        exact(
            "E/e for high energies",
            sp.limit(page.subs(E, r * e), e, sp.oo) - r,
        ),
    ]


@derivation("dpp.rate")
def check_rate():
    """The page's fraction is the mean of (1 - c) sigma_4e(2 e_1 e_2 (1 - c))
    over the cosine c between the two photons. Eqs. 9 and 10 of Demidov &
    Kalashev give the same rate for photons of one energy e_2. Their integral
    I is 1/e_2^2 up to s = 4 e_1 e_2. At high energies, the fraction goes to
    the limit of the cross section."""
    psi, fraction = page_fraction()
    full = fraction.subs(psi, page_psi().subs(U, 4 * e1 * e2))
    c = sp.Symbol("c_12", real=True)
    f = sp.lambdify((e1, e2), full.subs(sinf, 1), "mpmath")
    sigma = sp.lambdify(s, page_sigma().subs(sinf, 1), "mpmath")

    def over_angles(a, b):
        top = 1 - 8 / (a * b)
        return (
            mp.quad(lambda t: (1 - t) * sigma(2 * a * b * (1 - t)), [-1, top])
            / 2
        )

    of_s = 2 * e1 * e2 * (1 - c)
    g = rng(4)
    points = [
        (p / b, b)
        for p, b in (
            (log_uniform(g, 4.5, 1e4), log_uniform(g, 1e-6, 1e3))
            for _ in range(8)
        )
    ]
    # N/(8 E^2) times the integral of s sigma I, with I = 1/e_2^2
    theirs = page_psi().subs(U, 4 * e1 * e2) / (8 * e1**2) / e2**2
    return [
        exact(
            "(1 - c) dc / 2 = s ds / (8 e_1^2 e_2^2)",
            (1 - c) / 2 - of_s / (8 * e1**2 * e2**2) * -sp.diff(of_s, c),
        ),
        numeric(
            "the mean over the angles = the page's fraction",
            over_angles,
            f,
            points,
            dps=30,
            tol=mp.mpf("1e-15"),
        ),
        in_source("Demidov & Kalashev 2009, eq. 9", DEMIDOV, *EQ9),
        in_source("Demidov & Kalashev 2009, eq. 10", DEMIDOV, EQ10),
        exact("the rate of eqs. 9 and 10", theirs - full),
        exact(
            "Psi(U) goes to sigma_inf U^2/2",
            sp.limit(page_psi() / U**2, U, sp.oo) - sinf / 2,
        ),
    ]


@derivation("dpp.dominates")
def check_dominates():
    """The product of the photon energies at which both rates are equal. The
    rates are the integrals of s sigma(s) up to s = 4 e_1 e_2."""
    limit = mp.mpf(page_limit())
    psi = sp.lambdify(U, page_psi().subs(sinf, 1), "mpmath")

    def one_pair(top):
        return mp.quad(
            lambda x: mp.exp(2 * x) * single_pair_sigma(mp.exp(x)),
            mp.linspace(mp.log(mp.mpf(4)) + mp.mpf(10) ** -12, mp.log(top), 12),
        )

    x = mp.findroot(
        lambda x: mp.log(one_pair(mp.exp(x)) / limit / psi(mp.exp(x))),
        (mp.log(3e6), mp.log(5e6)),
        tol=1e-12,
    )
    product = mp.exp(x) / 4 * CONST["MEC2_EV"] ** 2
    line = L.line("On photons of a single energy, the loss to two pairs")
    gev2 = latex.between(line, "energies is above ", " GeV²")
    eev = latex.between(line, "this holds above ", " EeV")
    return [
        Result(
            "the product of the energies",
            rounds_to(product / mp.mpf(10) ** 18, gev2),
            f"{mp.nstr(product / mp.mpf(10) ** 18, 5)} GeV^2",
        ),
        Result(
            "on photons of 1 eV",
            rounds_to(product / mp.mpf(10) ** 18, eev),
            f"{mp.nstr(product / mp.mpf(10) ** 18, 5)} EeV",
        ),
        Result(
            "above, two pairs are faster",
            one_pair(mp.exp(x) * 100) < limit * psi(mp.exp(x) * 100),
            "at 100 times this product",
        ),
    ]
