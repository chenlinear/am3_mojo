"""Derivation checks of the page on hadrons from two photons,
tests/literature_checks/gamma_gamma_hadrons/README.md, against its sources:
  - Particle Data Group, C. Patrignani et al. (2016, Chin. Phys. C 40, 100001),
    Sec. 51, pp. 8 and 9: the fit of the total cross sections, PDF.
  - Particle Data Group (2026), the lists of the measured total cross sections
    of gamma gamma -> hadrons and gamma p -> hadrons.
  - Boyarski et al. (1976, Phys. Rev. D 14, 1733), as the preprint
    SLAC-PUB-1694, a scan: the invariant cross sections of the hadrons from
    photons of 18 GeV on hydrogen, their fit (Table X, p. 81) and the measured
    ones of the pions (Tables IV and V, pp. 75 and 76).
This module takes the numbers of the scan from the picture, because the text
layer of the scan has errors. The checks look for the sentences and the
numbers that the text layer does hold.
The masses, the Thomson cross section and hbar c are the code's
(src/am3_mojo/utils/constants.mojo).

tests/unit/test_added_processes.py takes from here the constants (C), the
cross section of the page (hadron_sigma), the number of pions per collision
(pions_per_collision) and their spectrum (z_spectrum).

Run from the repository root:
  .venv/bin/python tests/literature_checks/common/run.py gamma_gamma_hadrons
"""

import functools

import mpmath as mp
import numpy as np
import sympy as sp

import gamma_gamma as GG
import latex
import mojo_constants
from verify import (
    Entry,
    Result,
    absent,
    derivation,
    exact,
    exact_fails,
    in_pdf,
    in_pdf_order,
    log_uniform,
    numeric,
    rng,
    rounds_to,
)

PAGE = "gamma_gamma_hadrons"
L = latex.page(PAGE)
REVIEW = "PDG-2016_review_cross-section-plots.pdf"
BOYARSKI = "PRD-14-1733_Boyarski-et-al-1976_SLAC-PUB-1694.pdf"
PDG_GG = "PDG-2026_rpp2022-gammagamma_hadrons.dat"
PDG_GP = "PDG-2026_rpp2022-gammap_total.dat"
MOJO = "gamma_gamma/hadrons.mojo"
DATA_HEAD = r"| $\sqrt s$ [GeV] | Points | Mean of data/fit | $\chi^2$ |"
FIT_HEAD = (
    r"| $n$ | $A_n(\pi^+)$ | $B_n(\pi^+)$ | $C_n(\pi^+)$ | $A_n(\pi^-)$ | "
    r"$B_n(\pi^-)$ | $C_n(\pi^-)$ |"
)
PIONS_HEAD = r"| $\sqrt s$ [GeV] | 1.5 | 2 | 3 | 6 | 10 | 30 | 100 |"

# common/inventory.py reads the equations of this module from this list.
INVENTORY = [
    Entry(
        "ggh.sigma",
        r"\sigma_{\gamma\gamma}(s) = \delta^2\left[H\ln^2\frac{s}{s_M} + P",
        "corrected",
        "PDG 2016, Sec. 51, p. 8, the model HPR1R2 for two photons "
        f"({MOJO} hadron_sigma)",
        "PDF " + REVIEW,
        note="Where the review goes from protons to photons, it prints pi H "
        "for H",
        file=PAGE,
    ),
    Entry(
        "ggh.parameters",
        "| Parameter | Value |",
        "transcribed",
        "PDG 2016, Sec. 51, p. 9",
        "PDF " + REVIEW,
        file=PAGE,
    ),
    Entry(
        "ggh.data",
        DATA_HEAD,
        "derived",
        "ggh.sigma against the cross sections that PDG 2026 lists",
        PDG_GG,
        file=PAGE,
    ),
    Entry(
        "ggh.pairs",
        "with this weight, the pairs are 1 % of the hadrons",
        "derived",
        "the cross sections of the pion pairs on the page gamma_gamma "
        "(pi.f2sigma, pi.born and pi0.sigma) against ggh.sigma",
        file=PAGE,
    ),
    Entry(
        "ggh.fit",
        r"E\frac{d^3\sigma}{dp^3} = 1000\sum_{n=1}^{4}\left(A_n",
        "transcribed",
        "Boyarski et al. 1976, Table X, p. 81, with the variables of p. 38",
        "scan " + BOYARSKI,
        file=PAGE,
    ),
    Entry(
        "ggh.coefficients",
        FIT_HEAD,
        "transcribed",
        "Boyarski et al. 1976, Table X, p. 81, hydrogen, against the measured "
        f"points of Tables IV and V ({MOJO} PionFit)",
        "scan " + BOYARSKI,
        file=PAGE,
    ),
    Entry(
        "ggh.per_collision",
        r"\frac{dN}{dy\thinspace d^2p_\perp} = \frac{1}{\sigma}E",
        "derived",
        "d^3p/E = dy d^2p_perp, and the target does not matter (Boyarski et "
        "al. 1976, p. 3)",
        "scan " + BOYARSKI,
        file=PAGE,
    ),
    Entry(
        "ggh.p_max",
        r"p_{\max}^\ast = \left[\frac{\left(s + m_\pi^2",
        "derived",
        "the kinematics of a pion and a system of the mass m_pi + m_pi0 "
        f"({MOJO} pion_p_max)",
        file=PAGE,
    ),
    Entry(
        "ggh.four_momentum",
        r"p = z_1k_1 + z_2k_2 + p_\perp",
        "derived",
        "the square of the four-momentum of a pion",
        file=PAGE,
    ),
    Entry(
        "ggh.shares",
        r"z_1 = \frac{\mu}{\sqrt s}e^{y}",
        "derived",
        "ggh.four_momentum in the cm frame",
        file=PAGE,
    ),
    Entry(
        "ggh.energy",
        r"E = z_1e_1 + z_2e_2",
        "derived",
        "the mean of ggh.four_momentum over the directions around the axis, "
        "and over the directions of the photons",
        file=PAGE,
    ),
    Entry(
        "ggh.spectrum",
        r"z\frac{dN}{dz} = \frac{2\pi}{\sigma}\int\mu\thinspace d\mu",
        "derived",
        f"ggh.per_collision in the variable z ({MOJO} pion_spectrum)",
        file=PAGE,
    ),
    Entry(
        "ggh.all_energy",
        r"3\int_0^1z\frac{dN}{dz}\thinspace dz = 1",
        "model",
        "am3_mojo: the pions take all the energy, as in AM3's pp collisions. "
        "The measured total cross section (PDG 2026) gives nearly the same "
        "factor",
        PDG_GP,
        file=PAGE,
    ),
    Entry(
        "ggh.number",
        PIONS_HEAD,
        "derived",
        "ggh.spectrum with ggh.all_energy",
        file=PAGE,
    ),
    Entry(
        "ggh.rate",
        r"\alpha(e_1) = c\int d\ln e_2\thinspace\frac{n_\gamma(e_2)}",
        "derived",
        "the mean over the directions of the rate, on the page gamma_gamma "
        f"({MOJO} GGHadrons._build_loss)",
        file=PAGE,
    ),
    Entry(
        "ggh.nodes",
        r"\frac{dN}{dz} = \sum_tw_t(s)\thinspace\frac{dN_t}{dz}",
        "model",
        "am3_mojo: linear weights in ln s between ten energies "
        f"({MOJO} GGHadrons._build_loss)",
        file=PAGE,
    ),
    Entry(
        "ggh.source",
        r"Q(E) = \sum_t\int d\ln e\thinspace\frac{n_\gamma(e)}{e}",
        "derived",
        "ggh.nodes and ggh.energy",
        file=PAGE,
    ),
    Entry(
        "ggh.grid",
        r"E_lQ(E_l) = \sum_t\sum_jK_{lj}^t\thinspace\alpha_{tj}n_j",
        "model",
        "am3_mojo: the two bins around each pion share it, so that the number "
        f"and the energy are kept ({MOJO} GGHadrons.products)",
        file=PAGE,
    ),
]
# The check of an entry also covers these relations of its display lines.
# common/inventory.py tests that each pin occurs exactly once in the page.
ALSO = {
    "ggh.sigma": (r"s_M = (2m_\rho + M)^2",),
    "ggh.four_momentum": (r"z_1z_2 = \frac{\mu^2}{s}",),
    "ggh.shares": (r"z_2 = \frac{\mu}{\sqrt s}e^{-y}",),
    "ggh.energy": (r"z_1e_1\cdot z_2e_2 = \mu^2\frac{e_1e_2}{s}",),
    "ggh.spectrum": (
        r"x' = \frac{\mu}{p_{\max}^\ast}\sinh\left(\ln\frac{z\sqrt s}{\mu}",
    ),
    "ggh.nodes": (
        r"w_{t + 1}(s) = 1 - w_t(s) = \frac{\ln(s/s_t)}{\ln(s_{t + 1}/s_t)}",
    ),
    "ggh.grid": (r"3\sum_lE_lK_{lj}^t = e_j",),
}

# ------------------------------------------------------------- the sources
# PDG 2016, p. 9: the model HPR1R2, the row of the proton and that of gamma
# gamma. The text layer has no line breaks inside the rows.
PDG_ROWS = (
    "M=2.1206 ± 0.0094 [GeV] H=0.2720 ± 0.0024 [mb]",
    "η1 = 0.4473 ± 0.0077",
    "δ = (3.063 ± 0.014) × 10−3",
    "34.41 ± 0.13 13.07 ± 0.17 7.394 ± 0.081 ¯p(p)/p",
    "(−4. ± 17.) × 10−6 γ/γ",
)
PDG_RANGE = "at √s ≥ 5GeV"
# p. 8, the definitions, and the substitution for two photons with its pi H.
PDG_H = "H = π (ℏc)2 M2 in mb"
PDG_SM = "= (ma + mb + M)2 are in GeV2"
# The text of the first formula, sigma = H log^2(s/s_M) + P + ..., and of the
# substitution. The characters between the pieces are those of the fractions.
PDG_FORMULA = ("σa∓b = H log2", "+ P ab + Rab 1")
PDG_SUBSTITUTION = ("πH log2", "+ P γγ ⇒ δ2", "πH log2", "+ P pp")

# Boyarski et al. 1976, Table X, hydrogen: A_n, B_n, C_n for n = 1 to 4, D.
# The table writes a dash for a parameter that the fit sets to zero.
TABLE_X = {
    "pi+": (
        (5.423, -8.576, 8.593, -3.962),
        (-5.007, 12.207, -20.98, 13.67),
        (1.276, 1.766, 2.299, 2.450),
        7.139,
    ),
    "pi-": (
        (1.154, -0.531, 0.899, -0.992),
        (-0.319, 1.906, -8.877, 7.709),
        (1.395, 2.775, 2.796, 2.580),
        6.597,
    ),
    "K+": (
        (3.175, -10.19, 12.71, -5.284),
        (-3.254, 9.396, -6.862, 0.0),
        (1.565, 1.565, 1.565, 0.0),
        6.662,
    ),
    "K-": (
        (0.294, -0.082, 0.115, -0.167),
        (-0.281, 0.372, 0.0, 0.0),
        (2.076, 2.076, 0.0, 0.0),
        6.444,
    ),
    "p": (
        (0.130, 45.82, -69.34, 36.77),
        (-10.43, 11.26, 0.0, 0.0),
        (2.008, 2.008, 0.0, 0.0),
        7.527,
    ),
    "pbar": (
        (2.223, 17.39, -15.34, 0.0),
        (-5.774, 7.890, 0.0, 0.0),
        (1.339, 1.339, 0.0, 0.0),
        8.599,
    ),
}
# The rows of the pions in the text layer, as far as it reads them.
TABLE_X_TEXT = (
    "-5.007 1.276 -8.576 12.207 1.766 8.593",
    "-20.98",
    "-0.319 1.395 -0.531 1.906 2.775 0.899",
    "-8.877",
)
# p. 38: the fitted function has x' = p*_par/p*_par,max(p_perp). p. 39: the
# transverse variable mu. p. 3: the target. p. 16 and 17: the energy. p. 44:
# the two charges.
P38 = (
    "calculated assuming a three body final state with the minimum",
    "the fits provide",
    "representation of the data and are adequate for purposes of",
)
P3 = ("prediction common to several theoretical",)
P4 = (
    "structure functions in the photon fragmentation region should",
    "be independent of target particle",
)
P16 = ("Feynman scaling is valid, the invariant cross section is a",)
P17 = ("independent of incident energy", "transverse momentum")
P44 = (
    "differences between the photoproduction of particle and",
    "must be due to exchanges of odd charge",
)

# ------------------------------------------------------------- the symbols
s, sM, dl, H, P, R1, eta1 = sp.symbols(
    "s s_M delta H P R_1 eta_1", positive=True
)
mr, M, hbc = sp.symbols("m_rho M hbar_c", positive=True)
mu, y, z = sp.symbols("mu y z", positive=True)
mpi, mp0 = sp.symbols("m_pi m_pi0", positive=True)

C = {
    name: float(value)
    for name, value in mojo_constants.read(
        (
            "MASS_E",
            "MASS_K",
            "MASS_LAMBDA",
            "MASS_N",
            "MASS_P",
            "MASS_PI",
            "MASS_PI0",
            "MASS_RHO0",
            "MILLIBARN",
            "SIGMA_T",
        )
    ).items()
}
BEAM = 18.0  # the photon energy of the fits on protons [GeV]
S_P = C["MASS_P"] ** 2 + 2.0 * C["MASS_P"] * BEAM


# ------------------------------------------------------------- the page
def rhs(tex):
    """The parser needs the braces of a root."""
    return latex.sides(tex)[1].replace(r"\sqrt s", r"\sqrt{s}")


def number(text):
    text = text.strip().rstrip(".")
    power = 0
    if r"\times 10^{" in text:
        text, rest = text.strip("$").split(r"\times 10^{")
        power = int(rest.split("}")[0])
        text = text.strip().strip("()").replace(r"\pm", "±")
    value, error = text.replace("−", "-").split("±")
    return float(value) * 10.0**power, float(error.split()[0]) * 10.0**power


@functools.cache
def page_parameters():
    return {
        row[0]: number(row[1].split(" mb")[0].split(" GeV")[0])
        for row in L.table("| Parameter | Value |")
    }


@functools.cache
def page_sigma():
    eq = L.display(r"\sigma_{\gamma\gamma}(s) = \delta^2\left[H\ln^2")
    tex = rhs(L.part(eq, r"\sigma_{\gamma\gamma}(s)"))
    scale = rhs(L.part(eq, "s_M =")).rstrip(".")
    tokens = {
        r"\delta": dl,
        "H": H,
        "s_M": sM,
        "P": P,
        "R_1": R1,
        r"\eta_1": eta1,
        "s": s,
    }
    return L.to_sympy(tex, tokens), L.to_sympy(scale, {r"m_\rho": mr, "M": M})


@functools.cache
def _sigma_form(factor=1.0):
    form, scale = page_sigma()
    par = page_parameters()
    values = {
        dl: par[r"$\delta$"][0],
        H: factor * par["$H$"][0],
        P: par["$P$"][0],
        R1: par["$R_1$"][0],
        eta1: par[r"$\eta_1$"][0],
    }
    s_M = float(scale.subs({mr: C["MASS_RHO0"], M: par["$M$"][0]}))
    return sp.lambdify(s, form.subs(values).subs(sM, s_M), "numpy")


def hadron_sigma(W, factor=1.0):
    """The page's cross section [nb] at the cm energy W [GeV]."""
    return _sigma_form(factor)(np.asarray(W, float) ** 2) * 1e6


@functools.cache
def page_coefficients():
    rows = [
        [float(c.replace("−", "-")) for c in row] for row in L.table(FIT_HEAD)
    ]
    assert [r[0] for r in rows] == [1, 2, 3, 4]
    line = L.line(r"The exponent has $D$ = ")
    D = (
        float(latex.between(line, "$D$ = ", " GeV")),
        float(latex.between(line, r"for the $\pi^+$ and ", " GeV")),
    )
    cols = list(zip(*rows))
    return {"pi+": (*cols[1:4], D[0]), "pi-": (*cols[4:7], D[1])}


@functools.cache
def page_term():
    eq = L.display(r"E\frac{d^3\sigma}{dp^3} = 1000\sum_{n=1}^{4}")
    tex = rhs(eq).rstrip(".")
    head = r"1000\sum_{n=1}^{4}"
    if not tex.startswith(head):
        raise LookupError(tex)
    A, B, Cn, n, pp, xp, D = names = sp.symbols("A B C n p x D", positive=True)
    tokens = {
        "A_n": A,
        "B_n": B,
        "C_n": Cn,
        r"p_\perp": pp,
        "x'": xp,
        r"\mu": mu,
        "D": D,
        "n": n,
    }
    term = L.to_sympy(tex[len(head) :], tokens)
    return sp.lambdify((*names, mu), 1000 * term, "numpy")


def invariant(coefficients, x, pT, mass):
    f = page_term()
    A, B, Cn, D = coefficients
    mT = np.hypot(pT, mass)
    return sum(f(A[i], B[i], Cn[i], i + 1, pT, x, D, mT) for i in range(4))


def pion_fit(x, mT):
    pT = np.sqrt(mT * mT - C["MASS_PI"] ** 2)
    fits = page_coefficients()
    return 0.5 * sum(
        invariant(fits[k], x, pT, C["MASS_PI"]) for k in ("pi+", "pi-")
    )


def p_max(s_, mass, mT, recoil):
    """For the pions of two photons, this formula is the page's equation
    (ggh.p_max)."""
    q = s_ + mass**2 - recoil**2
    return np.sqrt(np.maximum(q * q / (4.0 * s_) - mT * mT, 0.0))


# ------------------------------------------------------------- integrals
EDGES = (0.0, 0.1, 0.2, 0.4, 0.8, 1.5, 3.0)


def gauss(a, b, n):
    x, w = np.polynomial.legendre.leggauss(n)
    return 0.5 * (b - a) * x + 0.5 * (a + b), 0.5 * (b - a) * w


def phase_space(W, fit, mass, recoil):
    s_ = W * W
    top = p_max(s_, mass, mass, recoil)
    panels = [
        gauss(a, min(b, top), 40) for a, b in zip(EDGES, EDGES[1:]) if a < top
    ]
    pT, wT = (np.concatenate(v) for v in zip(*panels))
    mT = np.hypot(mass, pT)
    pm = p_max(s_, mass, mT, recoil)
    Y = np.arcsinh(pm / mT)
    t, wt = gauss(0.0, 1.0, 200)
    yy = Y[:, None] * t
    x = mT[:, None] * np.sinh(yy) / pm[:, None]
    weight = 2.0 * np.pi * (wT * pT * Y)[:, None] * wt
    return mT[:, None], yy, weight * fit(x, pT[:, None])


def two_photon_pions(x, pT):
    return pion_fit(x, np.hypot(C["MASS_PI"], pT))


RECOIL = C["MASS_PI"] + C["MASS_PI0"]


@functools.cache
def moments(W):
    mT, yy, v = phase_space(W, two_photon_pions, C["MASS_PI"], RECOIL)
    zs = 2.0 * mT * np.cosh(yy) / W
    hard = v * (mT**2 - C["MASS_PI"] ** 2 > 0.64)
    return (
        2.0 * v.sum(),
        (v * zs).sum(),
        2.0 * (v * mT**2).sum(),
        2.0 * hard.sum(),
    )


def pions_per_collision(W):
    """The number of pions of one charge, when the three charges have all the
    energy."""
    count, energy, _, _ = moments(W)
    return count / (3.0 * energy)


def z_spectrum(W, zs):
    """z dN/dz of one charge at the shares zs, with the page's equations of
    the spectrum and of its factor."""
    pT, wT = gauss(0.0, 3.0, 1500)
    mT = np.hypot(C["MASS_PI"], pT)
    pm = p_max(W * W, C["MASS_PI"], mT, RECOIL)
    with np.errstate(divide="ignore", invalid="ignore"):
        x = np.abs(mT * np.sinh(np.log(zs[:, None] * W / mT))) / pm
    inside = (pm > 0.0) & (x < 1.0)
    f = np.where(inside, pion_fit(np.where(inside, x, 0.0), mT), 0.0)
    # mu dmu = p_perp dp_perp
    return 2.0 * np.pi * f @ (wT * pT) / (3.0 * moments(W)[1])


ZS = np.geomspace(1e-6, 0.97, 400)


@functools.cache
def spectrum(W):
    return z_spectrum(W, ZS)


# ------------------------------------------------------------- the checks
@derivation("ggh.sigma")
def check_sigma():
    """The review's formula for hadrons is H log^2(s/s_M) + P, with H = pi
    (hbar c)^2/M^2. The value of H in its table is this one. So the pi H of
    its substitution for two photons counts pi twice, and the page prints H."""
    form, scale = page_sigma()
    par = page_parameters()
    out = [
        in_pdf_order("PDG 2016, the formula", REVIEW, 8, *PDG_FORMULA),
        in_pdf_order(
            "PDG 2016, the substitution prints pi H",
            REVIEW,
            8,
            *PDG_SUBSTITUTION,
        ),
        in_pdf("the definitions", REVIEW, 8, PDG_H, PDG_SM),
        exact(
            "the page's bracket and its last term",
            form
            - dl**2 * (H * sp.log(s / sM) ** 2 + P)
            - R1 * (s / sM) ** (-eta1),
        ),
        exact("s_M = (m + m + M)^2 for m = m_rho", scale - (mr + mr + M) ** 2),
    ]
    # The page gives H in words. HBARC^2 is in GeV^2 cm^2.
    tex = L.inline(r"H = \pi(\hbar c)^2/M^2")
    value = L.to_sympy(
        rhs(tex).replace(r"(\hbar c)", " q"), {"q": hbc, "M": M}
    ).subs({hbc: float(GG.code_constants()["HBARC"]), M: par["$M$"][0]})
    millibarn = float(value) / C["MILLIBARN"]
    out.append(
        Result(
            "H = pi (hbar c)^2/M^2 is the value of the table",
            rounds_to(millibarn, "0.2720"),
            f"{millibarn:.5f} mb",
        )
    )
    out.append(exact_fails("pi H differs", sp.pi * H - H))
    right = compare(lambda W: W >= 5.0)
    wrong = compare(lambda W: W >= 5.0, np.pi)
    out.append(
        Result(
            "the data from 5 GeV on exclude pi H",
            right[3] < right[0] < 5 * right[0] < wrong[3],
            f"chi^2 {wrong[3]:.0f} with pi H and {right[3]:.0f} with H, for "
            f"{right[0]} points",
        )
    )
    line = L.line(r"It is 322 nb at $\sqrt s$ = 1.5 GeV")
    for W, tail in ((1.5, "It is "), (3, "1.5 GeV and "), (10, "grows, to ")):
        printed = latex.between(line, tail, " nb")
        out.append(
            Result(
                f"the cross section at {W} GeV",
                rounds_to(float(hadron_sigma(W)), printed),
                f"{hadron_sigma(W):.1f} nb",
            )
        )
    printed = latex.between(line, "10 GeV and ", " nb")
    out.append(
        Result(
            "the cross section at 100 GeV",
            rounds_to(float(hadron_sigma(100)), printed),
            f"{hadron_sigma(100):.1f} nb",
        )
    )
    rho = latex.between(
        L.line(r"The scale $s_M$ holds"), r"$m_\rho$ = ", " GeV"
    )
    out.append(
        Result(
            "the mass of the rho is the code's",
            float(rho) == C["MASS_RHO0"],
            f"{C['MASS_RHO0']} GeV",
        )
    )
    return out


@derivation("ggh.parameters")
def check_parameters():
    """The page's table holds the numbers of the review."""
    par = page_parameters()
    want = {
        "$M$": (2.1206, 0.0094),
        "$H$": (0.2720, 0.0024),
        r"$\eta_1$": (0.4473, 0.0077),
        r"$\delta$": (3.063e-3, 0.014e-3),
        "$P$": (34.41, 0.13),
        "$R_1$": (-4e-6, 17e-6),
    }
    same = par.keys() == want.keys() and all(
        np.allclose(par[k], want[k], rtol=1e-12) for k in want
    )
    return [
        in_pdf("PDG 2016, p. 9, the fit", REVIEW, 9, *PDG_ROWS),
        in_pdf("the range of the fit", REVIEW, 9, PDG_RANGE),
        Result("the page's table", same, ", ".join(par)),
    ]


def pdg_list(name):
    path = latex.PAPERS / name
    if not path.exists():
        return None
    rows = []
    for line in path.read_text().splitlines():
        cells = line.split()
        if len(cells) > 9 and cells[0].isdigit() and "." in cells[1]:
            rows.append([float(c) for c in cells[1:9]] + [cells[9]])
    return rows


def compare(select, factor=1.0):
    W, sigma, error = latex.measured("gamma_gamma_hadrons").points()
    keep = select(W)
    fit = hadron_sigma(W[keep], factor)
    ratio, e = sigma[keep] / fit, error[keep] / fit
    w = e**-2
    return (
        int(keep.sum()),
        float((ratio * w).sum() / w.sum()),
        float(w.sum() ** -0.5),
        float((((ratio - 1) / e) ** 2).sum()),
    )


@derivation("ggh.data")
def check_data():
    """The repository's table of the measured cross sections is the PDG's
    list. The page's numbers follow from it."""
    data = latex.measured("gamma_gamma_hadrons")
    rows = pdg_list(PDG_GG)
    if rows is None:
        out = [absent("the PDG's list", PDG_GG)]
    else:
        same = len(rows) == len(data.ROWS) and all(
            np.allclose([r[0], r[3] * 1e6, r[4] * 1e6], d[:3], rtol=1e-7)
            and (r[6], r[7]) == d[3]
            and r[4] == r[5]
            for r, d in zip(rows, data.ROWS)
        )
        out = [Result("the PDG's list", same, f"{len(rows)} points")]
    W = data.points()[0]
    line = L.line("The PDG lists 52 measured cross sections")
    low, high = (
        latex.between(line, r"from $\sqrt s$ = ", " GeV"),
        latex.between(line, "1.5 GeV to ", " GeV"),
    )
    out.append(
        Result(
            "the number and the range of the points",
            len(W) == 52
            and rounds_to(W.min(), low)
            and rounds_to(W.max(), high),
            f"{len(W)} points from {W.min()} to {W.max()} GeV",
        )
    )
    table = L.table(DATA_HEAD)
    for row, select in zip(
        table, (lambda W: W < 5.0, lambda W: W >= 5.0), strict=True
    ):
        n, mean, error, chi2 = compare(select)
        low, high = row[0].split(" to ")
        inside = W[select(W)]
        value, spread = row[2].split(" ± ")
        out.append(
            Result(
                f"the points of {row[0]} GeV",
                n == int(row[1])
                and rounds_to(inside.min(), low)
                and rounds_to(inside.max(), high)
                and rounds_to(mean, value)
                and rounds_to(error, spread)
                and rounds_to(chi2, row[3]),
                f"{n} points, data/fit {mean:.3f} +- {error:.3f}, "
                f"chi^2 {chi2:.1f}",
            )
        )
    below = compare(lambda W: W < 5.0)
    out.append(
        Result(
            "the fit is 12 % below the mean of the data",
            rounds_to(100 * (below[1] - 1), "12"),
            f"{100 * (below[1] - 1):.1f} %",
        )
    )
    return out


@derivation("ggh.pairs")
def check_pairs():
    """The pion pairs of the page gamma_gamma, from the models of its module
    (all angles), and their part of the integral of s sigma(s) ds."""
    charged, neutral = GG.pion_model(), GG.neutral_pion_model()
    share = GG.pion_forms()

    def pairs(W):
        W = np.asarray(W, float)
        S = W * W
        xi = 4.0 * (C["MASS_PI"] / W) ** 2
        beta = np.sqrt(1.0 - xi)
        log = np.log((1.0 + beta) / (1.0 - beta))
        s_me = S / C["MASS_E"] ** 2
        born = share["F"](S) * share["pre"](share["mu"], xi)
        born = born * share["Aint"](beta, log) / s_me**2
        born = born * C["SIGMA_T"] * 1e33
        return born + charged["f2"](W) + neutral["sigma"](W)

    line = L.line(r"The cross sections of $\pi^+\pi^-$ and $\pi^0\pi^0$ add")
    printed = (
        (1.5, latex.between(line, "add up to ", " nb")),
        (2.0, latex.between(line, "1.5 GeV, ", " nb")),
        (3.0, latex.between(line, "2 GeV and ", " nb")),
    )
    out = [
        Result(
            f"the pairs at {W} GeV",
            rounds_to(float(pairs(W)), text),
            f"{float(pairs(W)):.2f} nb",
        )
        for W, text in printed
    ]
    W, w = gauss(1.5, 3.0, 200)
    part = (w * W**3 * pairs(W)).sum() / (w * W**3 * hadron_sigma(W)).sum()
    text = latex.between(line, "the pairs are ", " % of the hadrons")
    out.append(
        Result(
            "their part of the integral of s sigma ds up to 3 GeV",
            rounds_to(100 * part, text),
            f"{100 * part:.2f} %",
        )
    )
    return out


def measured_ratio(charge):
    """The largest momentum is that of the paper's definition, for a final
    state of three particles: pi0 n for the pi+, pi+ p for the pi-."""
    data = latex.measured("photon_pions")
    name, key, recoil = {
        "pi+": ("plus", "pi+", C["MASS_PI0"] + C["MASS_N"]),
        "pi-": ("minus", "pi-", C["MASS_PI"] + C["MASS_P"]),
    }[charge]
    s_, along, pT, value, *_ = data.points(name, C["MASS_P"], C["MASS_PI"])
    mT = np.hypot(pT, C["MASS_PI"])
    x = along / p_max(s_, C["MASS_PI"], mT, recoil)
    fit = invariant(page_coefficients()[key], x, pT, C["MASS_PI"])
    return pT, fit / value


@derivation("ggh.fit")
def check_fit():
    """The text layer of the scan does not hold the form of the equation.
    Three facts support the transcription: the paper's words about its
    variables, the measured points that it fits (ggh.coefficients), and the
    limits of the function. The function is zero at x' = 1, and it falls as
    e^(-D mu) at large mu."""
    f = page_term()
    zero = f(1.3, 0.7, 1.1, 2, 0.4, 1.0, 7.0, 0.5)
    ratio = f(1.0, 0.0, 1.1, 1, 0.4, 0.2, 7.0, 0.9) / f(
        1.0, 0.0, 1.1, 1, 0.4, 0.2, 7.0, 0.5
    )
    return [
        in_pdf("the variables of the fit", BOYARSKI, 38, *P38[:1], first=0),
        in_pdf("the quality of the fit", BOYARSKI, 38, *P38[1:], first=0),
        Result("zero at x' = 1", abs(zero) < 1e-300, f"{zero}"),
        Result(
            "the factor e^(-D mu)",
            abs(ratio / np.exp(-7.0 * 0.4) - 1) < 1e-12,
            f"{ratio:.6f}",
        ),
    ]


@derivation("ggh.coefficients")
def check_coefficients():
    """The page's table is Table X for the pions. With these coefficients, the
    function gives the measured cross sections of Tables IV and V."""
    page = page_coefficients()
    same = all(page[k] == TABLE_X[k] for k in ("pi+", "pi-"))
    out = [
        in_pdf(
            "Boyarski et al. 1976, Table X, the rows of the pions",
            BOYARSKI,
            82,  # The printed page 81: a blank page before it has no number.
            *TABLE_X_TEXT,
            first=0,
        ),
        Result("the page's table", same, "pi+ and pi-"),
    ]
    line = L.line(r"Up to $p_\perp$ = 1 GeV, the fit of the $\pi^+$ gives")
    limits = {
        "pi+": latex.between(line, "measured cross sections within ", " %"),
        "pi-": latex.between(
            line, r"The fit of the $\pi^-$ gives them within ", " %"
        ),
    }
    mean = float(latex.between(line, "both fits are within ", " %"))
    for charge, limit in limits.items():
        pT, ratio = measured_ratio(charge)
        ratio = ratio[pT < 1.05]
        worst = 100 * np.abs(ratio - 1).max()
        out.append(
            Result(
                f"the fit of the {charge} at the measured points",
                float(limit) - 1 < worst < float(limit) + 0.05
                and abs(ratio.mean() - 1) * 100 < mean,
                f"{len(ratio)} points: at most {worst:.1f} % off, "
                f"mean {ratio.mean():.3f}",
            )
        )
    return out


@derivation("ggh.per_collision")
def check_per_collision():
    """With E = mu cosh y and p = mu sinh y, dp/E is dy. The paper's sentences
    hold the two assumptions. The target does not matter in the direction of
    the photon, and the difference between the charges is odd under charge
    conjugation."""
    energy, momentum = mu * sp.cosh(y), mu * sp.sinh(y)
    return [
        in_pdf("the target, p. 3", BOYARSKI, 3, *P3, first=0),
        in_pdf("the target, p. 4", BOYARSKI, 4, *P4, first=0),
        in_pdf("the two charges", BOYARSKI, 44, *P44, first=0),
        exact("dp/E = dy", sp.diff(momentum, y) / energy - 1),
        exact(
            "E^2 - p^2 = mu^2",
            sp.expand((energy**2 - momentum**2).rewrite(sp.exp)) - mu**2,
        ),
    ]


def page_p_max():
    tex = rhs(L.display(r"p_{\max}^\ast = \left[\frac{\left(s + m_\pi^2"))
    return L.to_sympy(
        tex.rstrip("."),
        {"s": s, r"m_{\pi^0}": mp0, r"m_\pi": mpi, r"\mu": mu},
    )


@derivation("ggh.p_max")
def check_p_max():
    """At this momentum, the two other pions have the energy that a system of
    the mass m_pi + m_pi0 needs. A larger mass of the system lowers the
    momentum. So the smallest mass, of two pions that move together, gives the
    largest momentum."""
    page = page_p_max()
    X, p = sp.symbols("M_X p", positive=True)
    W = sp.sqrt(s)
    form = sp.sqrt((s + mpi**2 - X**2) ** 2 / (4 * s) - mu**2)
    # The energy of the pion is E, so that of the system is W - E, and the
    # momenta are opposite: (W - E)^2 = X^2 + E^2 - m_pi^2.
    energy = (s + mpi**2 - X**2) / (2 * W)
    values = {mpi: C["MASS_PI"], mp0: C["MASS_PI0"]}
    f = sp.lambdify((s, mu), page.subs(values), "numpy")
    g = rng(7)
    ok = True
    for _ in range(200):
        W_, mT = (
            float(log_uniform(g, 1.5, 100)),
            float(log_uniform(g, 0.14, 0.4)),
        )
        ours = p_max(W_**2, C["MASS_PI"], mT, RECOIL)
        ok &= abs(f(W_**2, mT) / ours - 1) < 1e-12
    return [
        exact(
            "the energies of the pion and of the system add up to sqrt(s)",
            (W - energy) ** 2 - X**2 - energy**2 + mpi**2,
        ),
        exact("the page's equation", page**2 - form.subs(X, mpi + mp0) ** 2),
        Result(
            "a larger mass lowers the energy of the pion",
            sp.diff(energy, X) == -X / W,
            str(sp.diff(energy, X)),
        ),
        Result("the function of this module", ok, "200 points"),
    ]


def random_photons(g):
    return (
        float(log_uniform(g, 1e-2, 1e6)),
        float(log_uniform(g, 1e-2, 1e6)),
        2.0 * g.random() - 1.0,
    )


@derivation("ggh.four_momentum")
def check_four_momentum():
    """k_1^2 = k_2^2 = 0 and 2 k_1 k_2 = s, and p_perp has the square -p_T^2
    and no product with k_1 and k_2. So p^2 = z_1 z_2 s - p_T^2. The sum of
    all four-momenta is k_1 + k_2, so the shares add up to 1."""
    z1, z2, pT2 = sp.symbols("z_1 z_2 p_T2", positive=True)
    eq = L.display(r"p = z_1k_1 + z_2k_2 + p_\perp")
    product = L.to_sympy(
        rhs(L.part(eq, "z_1z_2 =")).rstrip("."), {r"\mu": mu, "s": s}
    )
    square = z1 * z2 * s - pT2
    return [
        exact(
            "p^2 = m_pi^2 gives z_1 z_2",
            square.subs(z1, product / z2) - (mu**2 - pT2),
        )
    ]


@derivation("ggh.shares")
def check_shares():
    """In the cm frame, k_1 and k_2 have the energy sqrt(s)/2 and opposite
    directions. Then E + p = z_1 sqrt(s) and E - p = z_2 sqrt(s)."""
    eq = L.display(r"z_1 = \frac{\mu}{\sqrt s}e^{y}")
    z1 = L.to_sympy(rhs(L.part(eq, "z_1 =")), {r"\mu": mu, "s": s, "y": y})
    z2 = L.to_sympy(
        rhs(L.part(eq, "z_2 =")).rstrip("."), {r"\mu": mu, "s": s, "y": y}
    )
    W = sp.sqrt(s)
    energy, momentum = mu * sp.cosh(y), mu * sp.sinh(y)
    expand = lambda e: sp.simplify(e.rewrite(sp.exp))
    return [
        exact("E = (z_1 + z_2) sqrt(s)/2", expand(energy - (z1 + z2) * W / 2)),
        exact(
            "p = (z_1 - z_2) sqrt(s)/2", expand(momentum - (z1 - z2) * W / 2)
        ),
        exact("z_1 z_2 = mu^2/s", expand(z1 * z2 - mu**2 / s)),
    ]


@derivation("ggh.energy")
def check_energy():
    """For random photons at any angle, a random pion is built from its
    shares and its p_perp at 12 angles around the axis. The mean of its energy
    is the page's. The product of the two terms is mu^2/4 for photons that
    meet head-on. With the weight s ds of a constant cross section, the mean of
    4 e_1 e_2/s is 2."""
    g = rng(11)
    worst_mean = worst_mass = 0.0
    for _ in range(200):
        e1, e2, c = random_photons(g)
        sn = np.sqrt(1.0 - c * c)
        k1 = e1 * np.array([1.0, 0.0, 0.0, 1.0])
        k2 = e2 * np.array([1.0, sn, 0.0, c])
        s_ = 2.0 * e1 * e2 * (1.0 - c)
        pT = float(log_uniform(g, 0.01, 2.0))
        mT = np.hypot(pT, C["MASS_PI"])
        z1 = float(log_uniform(g, 1e-4, 1.0))
        z2 = mT * mT / (s_ * z1)
        # These two unit vectors are at right angles to k1 and k2. One is out
        # of the plane of the photons, and one is in it with a part along the
        # time.
        out = np.array([0.0, 0.0, 1.0, 0.0])
        a = np.sqrt((1.0 + c) / (1.0 - c))
        plane = np.array([a, 1.0, 0.0, a])
        energies = []
        for k in range(12):
            phi = 2.0 * np.pi * k / 12
            p = z1 * k1 + z2 * k2
            p = p + pT * (np.cos(phi) * plane + np.sin(phi) * out)
            square = p[0] ** 2 - (p[1:] ** 2).sum()
            worst_mass = max(
                worst_mass, abs(square - C["MASS_PI"] ** 2) / p[0] ** 2
            )
            energies.append(p[0])
        page = z1 * e1 + z2 * e2
        worst_mean = max(worst_mean, abs(np.mean(energies) / page - 1.0))
    e1, e2, U = sp.symbols("e_1 e_2 U", positive=True)
    eq = L.display(r"E = z_1e_1 + z_2e_2")
    product = L.to_sympy(
        rhs(L.part(eq, r"z_1e_1\cdot z_2e_2 =")).rstrip("."),
        {r"\mu": mu, "e_1": e1, "e_2": e2, "s": s},
    )
    head_on = product.subs(s, 4 * e1 * e2)
    mean = sp.integrate(product * s, (s, 0, U)) / sp.integrate(s, (s, 0, U))
    out = [
        Result(
            "the pion has its mass",
            worst_mass < 1e-9,
            f"200 pairs of photons: at most {worst_mass:.1e} E^2 off",
        ),
        Result(
            "the mean energy around the axis",
            worst_mean < 1e-9,
            f"at most {worst_mean:.1e} off",
        ),
        exact("head-on: mu^2/4", head_on - mu**2 / 4),
        exact(
            "the mean over the directions: mu^2/2",
            mean.subs(U, 4 * e1 * e2) - mu**2 / 2,
        ),
    ]
    line = L.line(r"The mean of $\mu^2$ is ")
    printed = latex.between(line, r"The mean of $\mu^2$ is ", " GeV²")
    squares = {W: moments(W)[2] / moments(W)[0] for W in (5, 10, 30, 100)}
    out.append(
        Result(
            "the mean of mu^2 from 5 GeV on",
            all(rounds_to(v, printed) for v in squares.values()),
            ", ".join(f"{v:.3f}" for v in squares.values()) + " GeV^2",
        )
    )
    # The two terms add up to 1 GeV, with the product mu^2/2.
    small = 0.5 * (1.0 - np.sqrt(1.0 - 2.0 * squares[5]))
    out.append(
        Result(
            "the smaller term of a pion of 1 GeV",
            rounds_to(
                small,
                latex.between(
                    line, "the smaller of the two terms is about ", " GeV"
                ),
            ),
            f"{small:.3f} GeV",
        )
    )
    return out


@derivation("ggh.spectrum")
def check_spectrum():
    """At a constant mu, z = (mu/sqrt(s)) e^y has dz/z = dy. The page's x' is
    mu sinh(y)/p_max. The integral over z of the page's spectrum equals the
    integral over the rapidity."""
    eq = L.display(r"z\frac{dN}{dz} = \frac{2\pi}{\sigma}\int\mu")
    assert rhs(L.part(eq, r"z\frac{dN}{dz}")) == (
        r"\frac{2\pi}{\sigma}\int\mu\thinspace d\mu\thinspace "
        r"F(\vert x'\vert, \mu)"
    ), eq
    Pm = sp.Symbol("P_m", positive=True)
    xp = L.to_sympy(
        rhs(L.part(eq, "x' =")).rstrip(".").replace(r"p_{\max}^\ast", "P"),
        {r"\mu": mu, "P": Pm, "z": z, "s": s},
    )
    share = mu / sp.sqrt(s) * sp.exp(y)
    out = [
        exact("dz/z = dy", sp.diff(share, y) / share - 1),
        exact(
            "x' = mu sinh(y)/p_max",
            sp.simplify(
                (xp.subs(z, share) - mu * sp.sinh(y) / Pm).rewrite(sp.exp)
            ),
        ),
        exact(
            "d^2p_perp = 2 pi mu dmu",
            sp.diff(sp.pi * (mu**2 - mpi**2), mu) - 2 * sp.pi * mu,
        ),
    ]
    for W in (2.0, 10.0):
        lnz = np.log(ZS)
        zs = spectrum(W)
        count = np.trapezoid(zs, lnz) / pions_per_collision(W)
        energy = 3.0 * np.trapezoid(zs * ZS, lnz)
        out.append(
            Result(
                f"the number and the energy at {W:g} GeV",
                abs(count - 1) < 2e-3 and abs(energy - 1) < 2e-3,
                f"{count:.5f} and {energy:.5f} of those of the integral over y",
            )
        )
    return out


@functools.cache
def hadrons_on_protons():
    recoil = {
        "pi+": C["MASS_PI0"] + C["MASS_N"],
        "pi-": C["MASS_PI"] + C["MASS_P"],
        "K+": C["MASS_PI0"] + C["MASS_LAMBDA"],
        "K-": C["MASS_K"] + C["MASS_P"],
        "p": 2.0 * C["MASS_PI0"],
        "pbar": 2.0 * C["MASS_P"],
    }
    mass = {
        "pi+": C["MASS_PI"],
        "pi-": C["MASS_PI"],
        "K+": C["MASS_K"],
        "K-": C["MASS_K"],
        "p": C["MASS_P"],
        "pbar": C["MASS_P"],
    }
    W = float(np.sqrt(S_P))
    out = {}
    for h, coefficients in TABLE_X.items():
        fit = lambda x, pT: invariant(coefficients, x, pT, mass[h])
        mT, yy, v = phase_space(W, fit, mass[h], recoil[h])
        out[h] = (
            float((v * mT * np.exp(yy)).sum() / W),
            float((v * mT * np.exp(-yy)).sum() / W),
        )
    return out


@derivation("ggh.all_energy")
def check_all_energy():
    """The condition replaces the measured cross section of 18 GeV photons on
    protons. With this cross section instead, the pions have nearly all the
    energy, down to about 3 GeV. The fits of Table X to the other hadrons
    give their part."""
    line = L.line("This condition takes the place of the factor")
    sigma = latex.between(line, r"the PDG lists $\sigma$ = ", " μb")
    at = float(latex.between(line, "For photons of ", " GeV on protons"))
    rows = pdg_list(PDG_GP)
    if rows is None:
        out = [absent("the PDG's list", PDG_GP)]
    else:
        listed = [r[3] * 1e3 for r in rows if r[0] == at]
        out = [
            Result(
                f"the cross section at {at} GeV",
                any(rounds_to(v, sigma) for v in listed),
                ", ".join(f"{v:.2f}" for v in listed) + " microbarn",
            )
        ]
    W = float(np.sqrt(S_P))
    out.append(
        Result(
            "the cm energy of the measurement",
            rounds_to(W, latex.between(line, "is close to the ", " GeV")),
            f"{W:.3f} GeV",
        )
    )
    part = lambda W: 3.0 * moments(W)[1] / float(sigma)
    printed = {
        6.0: latex.between(line, "the left side is ", r" at $\sqrt s$ = 6 GeV"),
        3.0: latex.between(line, "it is smaller: ", " at 3 GeV"),
        2.0: latex.between(line, "at 3 GeV, ", " at 2 GeV"),
        1.5: latex.between(line, "at 2 GeV and ", " at 1.5 GeV"),
    }
    for W, text in printed.items():
        out.append(
            Result(
                f"the energy of the pions at {W:g} GeV",
                rounds_to(part(W), text),
                f"{part(W):.4f}",
            )
        )
    text = latex.between(line, "It is ", " from 10 GeV on")
    high = [part(W) for W in (10.0, 30.0, 100.0, 1000.0)]
    out.append(
        Result(
            "the energy of the pions from 10 GeV on",
            all(rounds_to(v, text) for v in high),
            ", ".join(f"{v:.4f}" for v in high),
        )
    )
    h = hadrons_on_protons()
    # The pi0 count as the mean of pi+ and pi-, the neutral kaons as the
    # charged ones, and the neutrons as the protons.
    groups = {
        "pions": (1.5, ("pi+", "pi-")),
        "kaons": (2.0, ("K+", "K-")),
        "baryons": (2.0, ("p", "pbar")),
    }
    ahead = {g: f * sum(h[k][0] for k in ks) for g, (f, ks) in groups.items()}
    both = sum(f * sum(sum(h[k]) for k in ks) for f, ks in groups.values())
    line = L.line("The paper also fits the kaons, the protons")
    for g, text in (
        ("pions", latex.between(line, "the pions then have ", " %")),
        ("kaons", latex.between(line, "the hadrons, the kaons ", " %")),
        ("baryons", latex.between(line, "and the baryons ", " %")),
    ):
        value = 100 * ahead[g] / sum(ahead.values())
        out.append(
            Result(
                f"the {g} in the direction of the photon",
                rounds_to(value, text),
                f"{value:.1f} % of the energy",
            )
        )
    value = 100 * (both / float(sigma) - 1)
    out.append(
        Result(
            "the energy of all hadrons above that of the photons",
            rounds_to(
                value, latex.between(line, "hadrons together hold ", " %")
            ),
            f"{value:.1f} %",
        )
    )
    return out


@derivation("ggh.number")
def check_number():
    """The table of the charged pions, two of the three charges."""
    head = [float(c) for c in L.line(PIONS_HEAD).strip("| ").split("|")[1:]]
    (row,) = L.table(PIONS_HEAD)
    out = []
    for W, text in zip(head, row[1:], strict=True):
        value = 2.0 * pions_per_collision(W)
        out.append(
            Result(
                f"charged pions at {W:g} GeV",
                rounds_to(value, text),
                f"{value:.2f}",
            )
        )
    line = L.line("This is Feynman scaling.")
    limit = float(latex.between(line, "but fewer than ", " % of the pions"))
    share = [100 * moments(W)[3] / moments(W)[0] for W in (2, 6, 30, 100)]
    out.append(
        Result(
            "the pions with p_perp above 0.8 GeV",
            limit - 1 < max(share) < limit,
            ", ".join(f"{v:.1f} %" for v in share),
        )
    )
    out.append(in_pdf("scaling, p. 16", BOYARSKI, 16, *P16, first=0))
    out.append(in_pdf("scaling, p. 17", BOYARSKI, 17, *P17, first=0))
    return out


@derivation("ggh.rate")
def check_rate():
    """The mean over the directions of the rate (1 - cos) sigma(2 e_1 e_2 (1 -
    cos)). With sigma in closed form, the two integrals agree."""
    eq = rhs(L.display(r"\alpha(e_1) = c\int d\ln e_2\thinspace\frac"))
    assert eq.rstrip(".") == (
        r"c\int d\ln e_2\thinspace\frac{n_\gamma(e_2)}{8e_1^2e_2^2}"
        r"\int_{s_0}^{4e_1e_2}s\thinspace\sigma_{\gamma\gamma}(s)"
        r"\thinspace ds"
    ), eq
    unit = C["MASS_E"] ** 2  # GeV^2 per unit of s
    s0 = 1.5**2 / unit
    form = _sigma_form()
    sigma = lambda v: form(v * unit) * 1e6 if v > s0 else 0.0

    def page(product):
        top = 4.0 * float(product)
        x, w = gauss(np.log(s0), np.log(top), 60)
        v = np.exp(x)
        total = (w * v * v * np.array([sigma(q) for q in v])).sum()
        return mp.mpf(total / (8.0 * float(product) ** 2))

    def directions(product):
        top = 1.0 - s0 / (2.0 * float(product))
        x, w = gauss(-1.0, top, 400)
        v = 2.0 * float(product) * (1.0 - x)
        return mp.mpf(
            0.5 * (w * (1.0 - x) * np.array([sigma(q) for q in v])).sum()
        )

    g = rng(5)
    points = [(log_uniform(g, 0.3 * s0, 1e4 * s0),) for _ in range(20)]
    return [
        numeric(
            "the mean over the directions", page, directions, points, tol=1e-8
        )
    ]


@functools.cache
def page_nodes():
    line = L.line(r"The code computes it at ten energies $\sqrt{s_t}$")
    first = float(latex.between(line, "The first one is ", " GeV"))
    step = float(latex.between(line, "each one is ", " times"))
    last = latex.between(line, "the one before, up to ", " GeV")
    nodes = first * step ** np.arange(10)
    assert rounds_to(nodes[-1], last), nodes
    return nodes


@derivation("ggh.nodes")
def check_nodes():
    """The weights add up to 1, and each is 1 at its node. The errors that the
    page gives are those between the nodes and above the last one."""
    eq = L.display(r"\frac{dN}{dz} = \sum_tw_t(s)")
    a, b = sp.symbols("a b", positive=True)
    weight = L.to_sympy(
        rhs(L.part(eq, "w_{t + 1}(s) =").split(" = ", 1)[1])
        .rstrip(".")
        .replace("s_{t + 1}", "b")
        .replace("s_t", "a"),
        {"s": s, "a": a, "b": b},
    )
    out = [
        exact("the upper weight at the upper node", weight.subs(s, b) - 1),
        exact("the upper weight at the lower node", weight.subs(s, a)),
    ]
    up = sp.lambdify((s, a, b), weight, "numpy")
    nodes = page_nodes()
    count = shape = 0.0
    for lo, hi in zip(nodes, nodes[1:]):
        for f in (0.25, 0.5, 0.75):
            W = lo * (hi / lo) ** f
            w = up(W * W, lo * lo, hi * hi)
            n = (1 - w) * pions_per_collision(lo) + w * pions_per_collision(hi)
            count = max(count, n / pions_per_collision(W) - 1)
            zs = spectrum(W)
            mixed = (1 - w) * spectrum(lo) + w * spectrum(hi)
            shape = max(shape, np.abs(mixed - zs).max() / zs.max())
    line = L.line("It has at most ")
    limit = float(latex.between(line, "at most ", " % too many"))
    out.append(
        Result(
            "too many pions between the nodes",
            limit - 0.1 < 100 * count < limit,
            f"{100 * count:.2f} %",
        )
    )
    limit = float(latex.between(line, "is wrong by at most ", " %"))
    out.append(
        Result(
            "z dN/dz between the nodes",
            limit - 1 < 100 * shape < limit,
            f"{100 * shape:.1f} % of its maximum",
        )
    )
    limit = float(latex.between(line, "changes by less than ", " %"))
    keep = (ZS > 1e-3) & (ZS < 0.9)
    change = max(
        np.abs(spectrum(W)[keep] / spectrum(nodes[-1])[keep] - 1).max()
        for W in (300.0, 1e3, 1e4)
    )
    out.append(
        Result(
            "dN/dz above the last node",
            limit - 1 < 100 * change < limit,
            f"{100 * change:.1f} % for z > 10^-3",
        )
    )
    return out


@derivation("ggh.source")
def check_source():
    """Each photon that is lost makes pions with all its energy: the integral
    of 3 E Q over E is the energy that the photons lose. The check uses a
    density and rates of simple forms, with the page's spectra of two nodes."""
    eq = rhs(L.display(r"Q(E) = \sum_t\int d\ln e\thinspace"))
    assert eq.rstrip(".") == (
        r"\sum_t\int d\ln e\thinspace\frac{n_\gamma(e)}{e}\thinspace"
        r"\alpha_t(e)\thinspace\frac{dN_t}{dz}\left(\frac{E}{e}\right)"
    ), eq
    lne, we = gauss(0.0, 5.0, 40)
    e = np.exp(lne)
    density = e**-1.2
    rates = {3.84: 1.0 / (1.0 + 10.0 / e), 6.144: 0.3 * np.exp(-3.0 / e)}
    lnE = np.linspace(np.log(1e-6), 5.0, 6001)
    E = np.exp(lnE)
    Q = np.zeros_like(E)
    for W, alpha in rates.items():
        per_share = spectrum(W) / ZS
        for ek, nk, ak, wk in zip(e, density, alpha, we):
            dNdz = np.interp(E / ek, ZS, per_share, left=0.0, right=0.0)
            Q += wk * nk / ek * ak * dNdz
    made = 3.0 * np.trapezoid(E * E * Q, lnE)
    lost = (we * e * density * sum(rates.values())).sum()
    line = L.line(r"So $Q$ holds each of its pions twice")
    product = 0.5 * moments(10.0)[2] / moments(10.0)[0]
    return [
        Result(
            "the energy of the pions is that of the lost photons",
            abs(made / lost - 1) < 3e-3,
            f"{made / lost:.5f}",
        ),
        Result(
            "the product of the two energies of a pion",
            rounds_to(
                product,
                latex.between(
                    line, "The product of these energies is about ", " GeV²"
                ),
            ),
            f"{product:.3f} GeV^2 (mu^2/2)",
        ),
    ]


@derivation("ggh.grid")
def check_grid():
    """Two bins E_l and E_(l+1) that share a pion of the energy E in between,
    with a share that is linear in E, keep its number and its energy."""
    E, a, b = sp.symbols("E a b", positive=True)
    up = (E - a) / (b - a)
    eq = L.display(r"E_lQ(E_l) = \sum_t\sum_jK_{lj}^t")
    assert rhs(L.part(eq, r"3\sum_lE_lK_{lj}^t")).rstrip(".") == "e_j", eq
    return [
        exact("the number", (1 - up) + up - 1),
        exact("the energy", (1 - up) * a + up * b - E),
    ]
