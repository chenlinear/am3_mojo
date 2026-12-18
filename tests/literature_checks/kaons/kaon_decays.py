"""Derivation checks of the kaon decays (the section "Decays" of
tests/literature_checks/kaons/README.md) against their sources:
  - the PDG 2026 listings of K+-, K0_S and K0_L, PDF files without TeX: the
    branching ratios, the charge asymmetries, the slopes of the form factors
    and the Dalitz-plot coefficients of the page, and the expansions and
    definitions that the page quotes. The checks read each of these numbers
    from the page of the PDF that the README cites. The PDF files have no
    TeX, so this module holds the expansions and definitions as the PDF
    prints them (PRINTED_... below). For K0_L -> 3pi0, the listing gives only
    h, the coefficient of u^2 (p. 22). The page derives its
    1 + h(u^2 + v^2/3) from PDG's expansion (p. 20).
  - Chounet, Gaillard & Gaillard (1972, Phys. Rep. 4, 199), eqs. 6.6-6.9
    (pp. 249-250), which the page transcribes from the scan. The text of the
    scan does not hold these equations. The checks read only the words around
    them from the two pages of the PDF. In their notation, the kaon has the
    momentum k and the mass M, and the pion has the momentum q and the mass
    mu. The lepton has the mass m and the energy E_mu (also for K_e3), and
    E_nu = M - E_pi - E_mu.
  - Lipari, Lusignoli & Meloni (2007), the TeX source of arXiv:0704.0718v1:
    eqs. 13, 15, 16, 18 and 19.
The module derives again, exactly, the kinematics that the page states without a
source. K -> mu nu, where angular momentum makes the mu+ left-handed, fixes the
sign convention of the spin s (kd.W). The numeric checks take the masses from
src/am3_mojo/utils/constants.mojo, as inputs.

branching_ratios() reads the page's branching ratios for
kaons/multibody_strangeness.py.

Run from the repository root:
  .venv/bin/python tests/literature_checks/common/run.py kaon_decays
"""

import decimal, re
from itertools import permutations

import mpmath as mp
import sympy as sp
from sympy.parsing.sympy_parser import (
    implicit_multiplication,
    parse_expr,
    standard_transformations,
)

import latex
import mojo_constants
import pdf
from latex import LIPARI
from verify import (
    PDG,
    Entry,
    Result,
    absent,
    derivation,
    dirac,
    exact,
    in_pdf,
    in_source,
    mdot,
    rounds_to,
    slash,
    split_number,
    worst_of,
)

L = latex.page("kaons")

KD = "kaons"
KPM_FILE = "PDG-2026_listing_K-plus-minus.pdf"
K0S_FILE = "PDG-2026_listing_K-zero-S.pdf"
K0L_FILE = "PDG-2026_listing_K-zero-L.pdf"
CGG_FILE = "chounet1972.pdf"
# The file of the scan starts with a cover page. From p. 201 on, the page with
# the printed number n is the page n - 198 of the file.
CGG_FIRST = 199
CGG = "scan " + CGG_FILE
# common/inventory.py reads the equations of this module from this list.
INVENTORY = [
    Entry(
        "kd.asym",
        r"probability $\left(1 + A_{L}\right)/2$",
        "standard",
        "charge asymmetry: PDG 2026, K0_L listing pp. 34-35",
        "PDF " + K0L_FILE,
        file=KD,
    ),
    Entry(
        "kd.modes",
        r"F_{s\to X}(x) = "
        r"\frac{\sum_m B_m\thinspace \nu_{mX}\thinspace F_{mX}(x)}{\sum_m B_m}",
        "model",
        "the modes of the table (PDG 2026), renormalised to their sum",
        PDG + ", _K-zero-S.pdf",
        file=KD,
    ),
    Entry(
        "kd.current",
        r"$H = f_+(t)(p_K + p_\pi) + f_-(t)(p_K - p_\pi)$",
        "standard",
        "K_l3 hadronic current: Chounet, Gaillard & Gaillard 1972, "
        "eqs. 6.7-6.8",
        CGG,
        file=KD,
    ),
    Entry(
        "kd.W",
        r"\vert \mathcal M\vert^2 \propto W_0 + W_{\rm pol}(s)",
        "derived",
        "V-A trace; W_0: Chounet, Gaillard & Gaillard 1972, eq. 6.9 "
        "(kd.cgg_w0)",
        CGG,
        file=KD,
    ),
    Entry(
        "kd.spin_sum",
        r"summed over its spin, $\vert\mathcal M\vert^2 \propto 2W_0$",
        "derived",
        "the spin sum of W_0 + W_pol(s) (W_pol linear in s)",
        file=KD,
    ),
    Entry(
        "kd.cgg",
        r"\rho \propto Af_+^2 + Bf_+f_- + Cf_-^2",
        "transcribed",
        "Chounet, Gaillard & Gaillard 1972, eq. 6.9 (pp. 249-250)",
        CGG,
        file=KD,
    ),
    Entry(
        "kd.cgg_w0",
        r"$W_0 = 4M\thinspace\rho$",
        "derived",
        "the V-A density W_0 against Chounet, Gaillard & Gaillard "
        "1972, eq. 6.9",
        CGG,
        file=KD,
    ),
    Entry(
        "kd.fminus",
        r"$f_- = (f_0 - f_+)(M^2 - m_\pi^2)/t$",
        "rearranged",
        "kd.f0 solved for f_-",
        PDG,
        file=KD,
    ),
    Entry(
        "kd.f0",
        r"$f_0 = f_+ + f_-\thinspace t/(m_K^2 - m_\pi^2)$",
        "transcribed",
        "PDG 2026, K± listing p. 37 (K0_L p. 23): the definition of f_0",
        PDG,
        file=KD,
    ),
    Entry(
        "kd.formfactors",
        r"f_+(t) = 1 + \lambda'_ +\frac{t}{m_{\pi^+}^2}",
        "transcribed",
        "PDG 2026, K± listing p. 37 (K0_L p. 23)",
        PDG,
        file=KD,
    ),
    Entry(
        "kd.fminus_code",
        r"f_-(t) = "
        r"(M^2 - m_\pi^2)\left[\frac{\lambda_0 - \lambda'_ +}{m_{\pi^+}^2}",
        "derived",
        "kd.fminus with the expansions of kd.formfactors",
        file=KD,
    ),
    Entry(
        "kd.dalitz",
        r"\vert \mathcal M\vert^2 \propto 1 + g\thinspace u + h\thinspace "
        r"u^2 + k\thinspace v^2",
        "transcribed",
        "PDG 2026, K± listing p. 32 (note, eq. 1)",
        PDG,
        note="its values: kd.dalitz_values",
        file=KD,
    ),
    Entry(
        "kd.dalitz_values",
        r"$= (-0.21134, 0.01848, -0.00463)$",
        "transcribed",
        "PDG 2026, K0_L listing p. 42: the CP-violating j and f the page "
        "leaves out (the values: K± listing pp. 33-35, K0_L listing "
        "pp. 21-22)",
        PDG,
        file=KD,
    ),
    Entry(
        "kd.KL3pi0",
        r"$1 + h(u^2 + v^2/3)$",
        "derived",
        "PDG 2026 (K0_L listing pp. 20, 22) with Bose symmetry",
        "PDF " + K0L_FILE,
        file=KD,
    ),
    Entry(
        "kd.phase_space",
        r"$d\Gamma \propto \rho\thinspace dE_i\thinspace dE_j$",
        "standard",
        "three-body phase space",
        file=KD,
    ),
    Entry(
        "kd.frame",
        r"p_K\negthinspace\cdot\negthinspace p_a = ME_a",
        "derived",
        "kinematics (kaon frame, p_K = p_a + p_b + p_c)",
        file=KD,
    ),
    Entry(
        "kd.spin",
        r"s = \frac{1}{m_\ell}\left(\vert\vec p_\ell\vert,\thinspace "
        r"E_\ell\thinspace\hat p_\ell\right)",
        "standard",
        "the spin 4-vector of helicity +1/2 and its products",
        file=KD,
    ),
    Entry(
        "kd.line",
        r"E_j^{\rm lo,hi} = "
        r"\frac{(M - E^\ast)\thinspace E_j' \mp p^\ast p_j'}{m_{jk}}",
        "derived",
        "kinematics (the boundary of the Dalitz plot)",
        file=KD,
    ),
    Entry(
        "kd.g",
        r"g(E^\ast) = \frac{1}{Z}\int_{E_j^{\rm lo}}^{E_j^{\rm hi}} "
        r"\rho\thinspace dE_j",
        "derived",
        "the Dalitz density (kd.phase_space) projected on one energy",
        file=KD,
    ),
    Entry(
        "kd.quad",
        r"$E^\ast = m + (E_{\max} - m)\sin^2(\pi u/2)$",
        "model",
        "the rest-frame quadratures of decay/common.mojo (GLRules)",
        file=KD,
    ),
    Entry(
        "kd.flat",
        r"$x \in [(E^\ast - p^\ast)/M, (E^\ast + p^\ast)/M]$ with density "
        r"$M/(2p^\ast)$",
        "derived",
        "kinematics (isotropic decay, ultra-relativistic parent)",
        file=KD,
    ),
    Entry(
        "kd.F",
        r"F(x) = \frac{M}{2}\int_{E_{\rm lo}(x)}^{E_{\max}} "
        r"\frac{g(E^\ast)}{p^\ast}",
        "derived",
        "kinematics",
        file=KD,
    ),
    Entry(
        "kd.two_body",
        r"$E^\ast = (M^2 + m^2 - m_b^2)/(2M)$",
        "standard",
        "two-body kinematics",
        file=KD,
    ),
    Entry(
        "kd.htilde",
        r"$\tilde h = (E^\ast M x - m^2)/(p^\ast M x)$",
        "derived",
        "kinematics (decay-plane average)",
        file=KD,
    ),
    Entry(
        "kd.FRL",
        r"F_{R,L}(x) = \frac{M}{2}\int",
        "derived",
        "kinematics",
        file=KD,
    ),
    Entry(
        "kd.lipari",
        r"F_{\mu_R^+}(x) = \frac{r\thinspace (1 - x)}{(1 - r)^2\thinspace x}",
        "derived",
        "kd.FRL for K -> mu nu = Lipari, Lusignoli & Meloni 2007, eqs. 18-19 "
        "(m_pi -> m_K); eqs. 15-16",
        "TeX " + LIPARI,
        file=KD,
    ),
    Entry(
        "kd.scaling",
        r"\frac{dn_{a \to b}}{dE}(E_b; E_a) = \frac{1}{E_a}",
        "transcribed",
        "Lipari, Lusignoli & Meloni 2007, eq. 13",
        "TeX " + LIPARI,
        file=KD,
    ),
    Entry(
        "kd.source",
        r"Q_X(E) = \sum_s \int_E^\infty",
        "standard",
        "decay source: the decays counted, with kd.scaling (as nd.source)",
        file=KD,
    ),
    Entry(
        "kd.persource",
        r"E\thinspace Q_X(E) = \sum_s \int_{\ln E}^\infty",
        "derived",
        "kd.source per unit ln E",
        file=KD,
    ),
    Entry(
        "kd.grid",
        r"E_iQ_X(E_i) = \Delta\sum_s\sum_j",
        "derived",
        "kd.persource on the logarithmic grid",
        file=KD,
    ),
    Entry(
        "kd.table",
        r"T_k = \frac{e_k - x_{k+1}n_k}{\Delta\thinspace (x_k - x_{k+1})}",
        "model",
        "the sharing of decay/kaons.mojo (kaon_decay_tables), keeping "
        "number and energy",
        file=KD,
    ),
    Entry(
        "kd.node",
        r"\int_{x_a}^{x_b} \frac{M}{2p^\ast}"
        r"\left(w_g + w_G\thinspace\tilde h\right) dx = ",
        "derived",
        "kd.flat and kd.htilde integrated over a bin (decay/common.mojo, "
        "_bin_node)",
        file=KD,
    ),
    Entry(
        "kd.weights",
        r"w_g = \tfrac12\mathcal B\thinspace g(E^\ast_n)\thinspace\omega_n",
        "derived",
        "the quadrature of kd.FRL",
        file=KD,
    ),
]
ALSO = {
    "kd.W": (
        r"W_0 = 2\thinspace (p_\nu\negthinspace",
        r"W_{\rm pol}(s) = m_\ell\left[2\thinspace",
    ),
    "kd.cgg": (
        r"A = M(2E_\mu E_\nu - ME'_ \pi) + m^2\left(\tfrac14 E'_ \pi - "
        r"E_\nu\right)",
        r"B = m^2\left(E_\nu - \tfrac12 E'_ \pi\right)",
        r"C = \tfrac14 m^2E'_ \pi",
    ),
    "kd.formfactors": (r"f_0(t) = 1 + \lambda_0\frac{t}{m_{\pi^+}^2}",),
    "kd.dalitz": (
        r"u = \frac{s_3 - s_0}{m_{\pi^+}^2}",
        r"v = \frac{s_2 - s_1}{m_{\pi^+}^2}",
        r"s_i = (p_K - p_i)^2",
        r"s_0 = \tfrac13\textstyle\sum_i s_i",
    ),
    "kd.frame": (
        r"2\thinspace p_a\negthinspace\cdot\negthinspace p_b = "
        r"M^2 - 2ME_c + m_c^2 - m_a^2 - m_b^2",
    ),
    "kd.spin": (
        r"p_a\negthinspace\cdot\negthinspace s = "
        r"\frac{E_a\vert\vec p_\ell\vert - "
        r"E_\ell\thinspace\vec p_a\negthinspace\cdot\negthinspace\hat p_\ell}"
        r"{m_\ell}",
        r"2\thinspace\vec p_a\negthinspace\cdot\negthinspace\vec p_\ell = "
        r"\vert\vec p_b\vert^2 - \vert\vec p_a\vert^2 - "
        r"\vert\vec p_\ell\vert^2",
    ),
    "kd.line": (
        r"m_{jk}^2 = M^2 + m^2 - 2ME^\ast",
        r"E_j' = \frac{m_{jk}^2 + m_j^2 - m_k^2}{2m_{jk}}",
        r"E_{\max} = \frac{M^2 + m^2 - (m_j + m_k)^2}{2M}",
    ),
    "kd.g": (
        r"G(E^\ast) = \frac{1}{Z}\int_{E_j^{\rm lo}}^{E_j^{\rm hi}} "
        r"\rho\thinspace\mathcal P\thinspace dE_j",
        r"Z = \iint\rho\thinspace dE_i\thinspace dE_j",
    ),
    "kd.F": (r"E_{\rm lo}(x) = \frac{M^2x^2 + m^2}{2Mx}\ \ (\ge m)",),
    "kd.lipari": (r"F_{\mu_L^+}(x) = \frac{x - r}{(1 - r)^2\thinspace x}",),
    "kd.persource": (r"T(x) = x\thinspace F(x)",),
    "kd.grid": (r"x_k = e^{-k\Delta} = \frac{E_i}{E_j}",),
    "kd.table": (
        r"n_q = \int_{x_{q+1}}^{x_q} F\thinspace dx",
        r"e_q = \int_{x_{q+1}}^{x_q} xF\thinspace dx",
    ),
    "kd.node": (
        r"\int_{x_a}^{x_b} \frac{M}{2p^\ast}\left(w_g + "
        r"w_G\thinspace\tilde h\right) x\thinspace dx = ",
    ),
    "kd.weights": (
        r"w_G = \pm\tfrac12\mathcal B\thinspace "
        r"G(E^\ast_n)\thinspace\omega_n",
    ),
}

M, m, x, Es, ps, q = sp.symbols("M m x E_s p_s q", positive=True)
c = sp.Symbol("c", real=True)
g_, G_ = sp.symbols("g G", real=True)
GAM, GB = (q + 1 / q) / 2, (q - 1 / q) / 2


def boost(a):
    return (GAM * a[0] + GB * a[3], a[1], a[2], GAM * a[3] + GB * a[0])


def parse(tex, raw, tokens=None, funcs=None):
    """The pieces of LaTeX of `raw` are as written on the page, for example
    with \\negthinspace, which the normalization of to_sympy changes."""
    tokens = dict(tokens or {})
    for n, (piece, value) in enumerate(raw.items()):
        if piece not in tex:
            raise LookupError(f"{piece} not in {tex}")
        tex = tex.replace(piece, r" \Upsilon_{%d} " % n)
        tokens[r"\Upsilon_{%d}" % n] = value
    return L.to_sympy(tex, tokens, funcs)


def relations(pin):
    out = {}
    for part in L.parts(L.display(pin)):
        sides = L.sides(part)
        out[sides[0]] = sides[-1] if len(sides) == 2 else sides[1:]
    return out


# --- PDG 2026 listings, PDF files without TeX ---
# The rows below are as the PDF prints them. In the text of the PDF, an
# exponent or an index follows its base as a plain character (m2 π+ is the
# square of m_pi+). A fraction of two lines has no bar.
# K± listing p. 37 and K0_L listing p. 23, the notes on the K_l3 form factors:
# the definition of f_0, after the sentence on f_+ and f_-.
PRINTED_F0 = {
    "K±": (KPM_FILE, "f0 = f+ + f− t/(m2 K + − m2 π0)."),
    "K0": (K0L_FILE, "f0(t) = f+(t) + f−(t) t/(m2 K 0 − m2 π+)."),
}
PRINTED_VECTOR = "f+ and f− are form factors for the vector matrix element."
# The same two notes. They print the linear expansion of f_+ only, and this
# sentence gives f_0 the same form with lambda_0.
PRINTED_SLOPES = "λ+ and λ0 are the linear expansion coeﬃcients of f+ and f0:"
PRINTED_LINEAR = "f+(t) = f+(0) (1 + λ+t /m2 π+)"
# The PDF prints lambda''_+ over 2 as a fraction of two lines. Its text holds
# the 2 after the lambda''_+.
PRINTED_QUADRATIC = "f+(t) = f+(0) (1 + λ′+t /m2 π+ + λ′′+ 2 t2/m4 π+ )"
# The first row under each of these headings is the fit that assumes mu-e
# universality. The K± listing has no quadratic fit with universality, so the
# page takes the slope of the linear fit of K± for lambda'_+. The heading of
# the lambda_0 of K± is the last one of p. 38, and its rows start p. 39.
FORM_FACTOR_ROWS = {
    "K0": (
        K0L_FILE,
        {
            "lambda'_+": (
                (25,),
                "λ′+(LINEAR K 0 e3 FORM FACTOR FROM QUADRATIC FIT)",
            ),
            "lambda''_+": ((26,), "λ′′+(QUADRATIC K 0 e3 FORM FACTOR)"),
            "lambda_0": (
                (27,),
                "λ0(LINEAR f 0 K 0 µ3 FORM FACTOR FROM QUADRATIC FIT)",
            ),
        },
    ),
    "K±": (
        KPM_FILE,
        {
            "lambda'_+": (
                (38,),
                "λ+ (LINEAR ENERGY DEPENDENCE OF f+ IN K ± e3 DECAY)",
            ),
            "lambda_0": (
                (38, 39),
                "λ0 (LINEAR ENERGY DEPENDENCE OF f0 IN K ± µ3 DECAY)",
            ),
        },
    ),
}
UNIVERSAL = "Assuming µ-e universality"
# K± listing p. 32, the note "Dalitz plot parameters for K -> 3pi decays",
# eq. 1: |M|^2 ∝ 1 + g (s3 - s0)/m_pi+^2 + h [(s3 - s0)/m_pi+^2]^2
# + j (s2 - s1)/m_pi+^2 + k [(s2 - s1)/m_pi+^2]^2
# + f (s2 - s1)/m_pi+^2 (s3 - s0)/m_pi+^2 + ...
# The text of the PDF does not hold the form of this equation. It holds the
# terms in this order, each numerator before its denominator.
PRINTED_EQ1 = (
    "∝ 1 + g (s3 − s0) m2 π+ + h [s3 − s0 m2 π+ ]2 "
    "+j (s2 − s1) m2 π+ + k [s2 − s1 m2 π+ ]2 "
    "+f (s2 − s1) m2 π+ (s3 − s0) m2 π+ + · · · , (1)"
)
# The same page: s_i = (P_K - P_i)^2 = (m_K - m_i)^2 - 2 m_K T_i (T_i the
# kinetic energy of pion i), and s0 = (1/3) sum_i s_i
# = (1/3)(m_K^2 + m_1^2 + m_2^2 + m_3^2). The PDF prints the third as a
# fraction of two lines.
PRINTED_SI = "si = (PK − Pi)2 = (mK − mi)2 − 2mKTi"
PRINTED_S0 = "s0 = 1 3 ∑ i si"
PRINTED_EQ1_WORDS = (
    "the index 3 is used for the odd pion",
    (
        "The coeﬃcient j is related to the asymmetry of the plot and must be "
        "zero if CP invariance holds"
    ),
)
# The headings of the tables of the coefficients. The K± listing prints the
# expansion without the CP-violating terms j v and f u v, on the first page
# that the README cites for the coefficients (p. 33). The K0_L listing prints
# it with them (p. 20).
PRINTED_DALITZ = {
    "K±": "1 + gu + hu2 + kv2",
    "K0L": "1 + gu + hu2 + jv + kv2 + fuv",
}
K0L_DALITZ_PAGE = 20
PRINTED_UV = "where u = (s3 − s0) / m2 π and v = (s2 − s1) / m2 π"
# The pages of g, h and k of each decay, and the decay as the headings of the
# tables print it ("LINEAR COEFFICIENT g FOR ...").
DALITZ_ROWS = {
    r"\mathrm K^+ \to \pi^+\pi^+\pi^-": (
        KPM_FILE,
        "K ± → π± π+ π−",
        (33, 33, 34),
    ),
    r"\mathrm K^+ \to \pi^+\pi^0\pi^0": (
        KPM_FILE,
        "K ± → π± π0 π0",
        (34, 35, 35),
    ),
    r"\mathrm K^0_\mathrm L \to \pi^+\pi^-\pi^0": (
        K0L_FILE,
        "K 0 L → π+ π− π0",
        (21, 22, 22),
    ),
}
THREE_PI0 = "K 0 L → π0 π0 π0"
DEGREE = {
    "g": "LINEAR",
    "h": "QUADRATIC",
    "k": "QUADRATIC",
    "j": "LINEAR",
    "f": "QUADRATIC",
}
# K0_L listing p. 42, "CHARGE ASYMMETRY IN π+ π− π0 DECAYS": the tables of
# the CP-violating j and f.
CP_PAGE = 42
# K0_L listing pp. 34-35: the headings of the two charge asymmetries, with e
# or µ for the lepton. SUM is the sum of the two rates. The text of the PDF
# does not hold the bar of the antineutrino of the second rate.
PRINTED_AL = "AL({0}) = [Γ(π− {0}+ ν{0}) − Γ(π+ {0}− ν{0})]/SUM"
# The listings print the pair of a K0 semileptonic mode with the other order
# of the signs, and with the flavor of the neutrino.
PRINTED_MODE = {
    r"\pi^\mp\mathrm e^\pm\nu": "π± e∓ νe",
    r"\pi^\mp\mu^\pm\nu": "π± µ∓ νµ",
}
PRINTED_SYMBOL = (
    (r"\mathrm e", "e"),
    (r"\pi", "π"),
    (r"\mu", "µ"),
    (r"\nu", "ν"),
    ("^", ""),
    ("_", ""),
    ("-", "−"),
)
# Chounet, Gaillard & Gaillard (1972), the scan. p. 249: eq. 6.6 (the
# notation: K -> pi l nu with the four-momenta k and q and the masses M, mu
# and m), eq. 6.7 (t = (k - q)^2 = M^2 + mu^2 - 2 M E_pi) and eq. 6.8 (the
# current, (k + q) f_+(t) + (k - q) f_-(t)). pp. 249-250: eq. 6.9, the
# density rho with A, B, C and E'_pi, as the page gives it.
# The text of the PDF does not hold the form of these equations.
CGG_WORDS = {
    249: (
        "the transition matrix elements for",
        "denote the invariant momentum transfer by",
    ),
    250: ("eqs. (6.9) is that the", "B and C proportional to"),
}


# --- Lipari, Lusignoli & Meloni (2007), the TeX source (arXiv:0704.0718v1),
#     copied ---
LIP_13 = (
    r"\frac{dn_{a \to b}}{dE} (E_b; E_a) = \frac{1}{E_a} ~ F_{a \to b} "
    r"\left  ( \frac{E_b}{E_a}\right )"
)
LIP_15 = r"F_{\pi^+ \to \mu^+} (x) = {1 \over 1 -r_\pi } ~ \Theta (x-r_\pi)"
LIP_16 = (
    r"h_{\pi^+ \to \mu^+}(x) = \frac{2\,r_\pi}{\left( 1 - r_\pi \right) \,x} "
    r"-\frac{1 + r_\pi}{1 - r_\pi}"
)
LIP_18 = (
    r"F_{\pi^+ \to \mu^+_R} (x) = F_{\pi^- \to \mu^-_L} (x) = "
    r"\frac{r_\pi (1-x)}{(1-r_\pi)^2 \, x} ~ \Theta (x-r_\pi)"
)
# The source prints mu^+_R for mu^-_R. The page notes this misprint.
LIP_19 = (
    r"F_{\pi^+ \to \mu^+_L} (x) = F_{\pi^- \to \mu^+_R} (x) = "
    r"\frac{x - r_\pi}{(1-r_\pi)^2 \, x} ~ \Theta (x-r_\pi)"
)
LIP_TEXT = (
    r"$r_\pi = (m_\mu/m_\pi)^2$",
    r"is also valid for the decay mode $K^+ \to \mu^+ \nu_\mu$ (and "
    r"charge conjugate), with the simple replacement $m_\pi \to m_K$",
)


def lipari(tex):
    r = sp.Symbol("r", positive=True)
    return L.to_sympy(tex.replace("~", " "), {r"r_\pi": r, "x": x}), r


PRODUCT = {r"E^\ast": Es, r"p^\ast": ps, "M": M, "m": m, "x": x}
TABLE = "| Kaon | Mode | Branching ratio |"
KAONS = {
    r"$\mathrm K^+$": "K+",
    r"$\mathrm K^0_\mathrm S$": "K0S",
    r"$\mathrm K^0_\mathrm L$": "K0L",
}


def readme_range():
    tex = L.after("is spread uniformly over $")
    assert tex.startswith(r"x \in [") and tex.endswith("]"), tex
    return [
        L.to_sympy(e, PRODUCT)
        for e in L.split_top(tex[len(r"x \in [") : -1], ",")
    ]


def readme_density():
    return L.to_sympy(L.after("/M]$ with density $"), PRODUCT)


def readme_htilde(E=Es, p=ps):
    return L.to_sympy(
        L.after(r"with $\tilde h = "), {**PRODUCT, r"E^\ast": E, r"p^\ast": p}
    )


F_PIN = r"F(x) = \frac{M}{2}\int_{E_{\rm lo}(x)}"


def readme_Elo():
    p = L.sides(L.part(L.display(F_PIN), r"E_{\rm lo}(x)"))
    assert p[0] == r"E_{\rm lo}(x)" and p[1].endswith(r"\ \ (\ge m)"), p
    return L.to_sympy(p[1][: -len(r"\ \ (\ge m)")], {"M": M, "m": m, "x": x})


def readme_F(sign=None, g=g_, G=G_, ht=None, E=Es, p=ps):
    pin, lhs = (
        (F_PIN, "F(x)")
        if sign is None
        else (r"F_{R,L}(x) = \frac{M}{2}\int", "F_{R,L}(x)")
    )
    part = L.parts(L.display(pin))[0]
    left, right = L.sides(part)
    pre, integrand = right.split(r"\int_{E_{\rm lo}(x)}^{E_{\max}} ")
    assert left == lhs and integrand.endswith(r"\thinspace dE^\ast"), part
    funcs = {"g": lambda a: g, "G": lambda a: G, r"\tilde h": lambda a, b: ht}
    tokens = {r"E^\ast": E, "x": x, r"p^\ast": p}
    return L.to_sympy(pre, {"M": M}) * L.to_sympy(
        integrand[: -len(r"\thinspace dE^\ast")], tokens, funcs, sign
    )


def readme_two_body():
    E0 = L.to_sympy(
        L.sides(L.after(r"Two-body decays have one $"))[1],
        {"M": M, "m": m, "m_b": 0},
    )
    return E0, (M**2 - m**2) / (2 * M)


def readme_P():
    return L.to_sympy(L.sides(L.after(r"For $\mathrm K \to \mu\nu$, $"))[1], {})


DOT = re.compile(r"\(([^()]+?)\\negthinspace \\cdot\\negthinspace ([^()]+?)\)")


def readme_W(vectors, dot, ml):
    line = L.display(r"\vert \mathcal M\vert^2 \propto W_0 + W_{\rm pol}(s)")
    assert (
        L.parts(line)[0]
        == r"\vert \mathcal M\vert^2 \propto W_0 + W_{\rm pol}(s)"
    ), line
    out = []
    for lhs in ("W_0 =", r"W_{\rm pol}(s) =")[: 2 if "s" in vectors else 1]:
        tokens = {r"m_\ell": ml, "H^2": dot(vectors["H"], vectors["H"])}

        def value(match):
            name = r"\Xi_{%d}" % len(tokens)
            tokens[name] = dot(vectors[match.group(1)], vectors[match.group(2)])
            return " " + name + " "

        out.append(
            L.to_sympy(DOT.sub(value, L.sides(L.part(line, lhs))[1]), tokens)
        )
    return out


def readme_H(fp, fm, pK, ppi):
    tex = L.after(r"with the hadronic current $")
    return L.to_sympy(
        L.sides(tex)[1],
        {"p_K": pK, r"p_\pi": ppi, "t": sp.Symbol("t")},
        funcs={"f_+": lambda a: fp, "f_-": lambda a: fm},
    )


def DALITZ():
    return L.display(
        r"\vert \mathcal M\vert^2 \propto 1 + g\thinspace u + "
        r"h\thinspace u^2 + k\thinspace v^2"
    )


def readme_uv(s, mpi):
    line = DALITZ()
    assert L.part(line, "s_i =") == "s_i = (p_K - p_i)^2", line
    third, rest = L.sides(L.part(line, "s_0 ="))[1].split(r"\textstyle")
    assert rest == r"\sum_i s_i", rest
    tokens = {
        "s_1": s[0],
        "s_2": s[1],
        "s_3": s[2],
        "s_0": L.to_sympy(third, {}) * sum(s),
        r"m_{\pi^+}": mpi,
    }
    return [
        L.to_sympy(L.sides(L.part(line, n + " ="))[1], tokens) for n in "uv"
    ]


def readme_dalitz(s, mpi, g, h, k):
    u, v = readme_uv(s, mpi)
    return L.to_sympy(
        L.parts(DALITZ())[0].split(r"\propto")[1],
        {"g": g, "h": h, "k": k, "u": u, "v": v},
    )


def laurent_integral(expr, var, lo, hi):
    total = 0
    for term in sp.Add.make_args(sp.expand(expr)):
        coeff, n = term.as_coeff_exponent(var)
        assert not coeff.has(var), term
        total += coeff * (
            sp.log(hi / lo)
            if n == -1
            else (hi ** (n + 1) - lo ** (n + 1)) / (n + 1)
        )
    return total


FRAME_PIN = r"p_K\negthinspace\cdot\negthinspace p_a = ME_a"
SPIN_PIN = r"s = \frac{1}{m_\ell}\left(\vert\vec p_\ell\vert,"


def readme_frame():
    rel = relations(FRAME_PIN)
    Ea, Ec, ma, mb, mc = sp.symbols("E_a E_c m_a m_b m_c", real=True)
    one = L.to_sympy(
        rel[r"p_K\negthinspace\cdot\negthinspace p_a"], {"M": M, "E_a": Ea}
    )
    two = (
        L.to_sympy(
            rel[r"2\thinspace p_a\negthinspace\cdot\negthinspace p_b"],
            {"M": M, "E_c": Ec, "m_a": ma, "m_b": mb, "m_c": mc},
        )
        / 2
    )
    return (
        (lambda E: one.subs(Ea, E)),
        (lambda E, a, b, c_: two.subs({Ec: E, ma: a, mb: b, mc: c_})),
    )


def readme_spin():
    rel = relations(SPIN_PIN)
    P, El, ml, Ea, D, A2, B2, P2 = sp.symbols(
        "P E_l m_l E_a D A2 B2 P2", real=True
    )
    pm = re.fullmatch(
        r"(\\frac\{1\}\{m_\\ell\})\\left\((.*),\\thinspace "
        r"(.*)\\right\)",
        rel["s"],
    )
    pre = L.to_sympy(pm.group(1), {r"m_\ell": ml})
    s0 = pre * parse(pm.group(2), {r"\vert\vec p_\ell\vert": P})
    s3 = pre * parse(pm.group(3), {r"\hat p_\ell": 1}, {r"E_\ell": El})
    dot = parse(
        rel[r"p_a\negthinspace\cdot\negthinspace s"],
        {
            r"\vec p_a\negthinspace\cdot\negthinspace\hat p_\ell": D,
            r"\vert\vec p_\ell\vert": P,
        },
        {"E_a": Ea, r"E_\ell": El, r"m_\ell": ml},
    )
    vec = (
        parse(
            rel[
                r"2\thinspace\vec p_a\negthinspace\cdot\negthinspace\vec p_\ell"
            ],
            {
                r"\vert\vec p_b\vert": sp.sqrt(B2),
                r"\vert\vec p_a\vert": sp.sqrt(A2),
                r"\vert\vec p_\ell\vert": sp.sqrt(P2),
            },
        )
        / 2
    )
    sym = (P, El, ml, Ea, D, A2, B2, P2)
    return (s0, s3), dot, vec, sym


def l3_dot(Epi, El, mpi, ml, P=None):
    kdot, pair = readme_frame()
    E = {"pi": Epi, "l": El, "nu": M - Epi - El}
    mass = {"pi": mpi, "l": ml, "nu": 0}
    gram = {("K", "K"): M**2}
    for a in E:
        gram[("K", a)] = kdot(E[a])
        gram[(a, a)] = mass[a] ** 2
    for a, b in (("pi", "l"), ("pi", "nu"), ("l", "nu")):
        c_ = ({"pi", "l", "nu"} - {a, b}).pop()
        gram[(a, b)] = pair(E[c_], mass[a], mass[b], mass[c_])
    if P is not None:
        _, sdot, vdot, (Ps, Els, mls, Ea, D, A2, B2, P2) = readme_spin()
        mom2 = {a: E[a] ** 2 - mass[a] ** 2 for a in E}
        for a in ("K", "pi", "l", "nu"):
            if a == "K":
                d = 0
            elif a == "l":
                d = P
            else:
                b = "nu" if a == "pi" else "pi"
                d = vdot.subs({A2: mom2[a], B2: mom2[b], P2: P**2}) / P
            gram[("s", a)] = sdot.subs(
                {Ea: M if a == "K" else E[a], D: d, Ps: P, Els: El, mls: ml}
            )

    def dot(u, v):
        return sum(
            cu * cv * gram.get((a, b), gram.get((b, a)))
            for a, cu in u.items()
            for b, cv in v.items()
        )

    return dot


def l3_vectors(fp, fm):
    PK, PPI = sp.symbols("P_K P_pi")
    H = sp.expand(readme_H(fp, fm, PK, PPI))
    return {
        r"p_\nu": {"nu": 1},
        r"p_\ell": {"l": 1},
        "H": {"K": H.coeff(PK), "pi": H.coeff(PPI)},
        "s": {"s": 1},
    }


def readme_l3(fp, fm, Epi, El, mpi, ml, P=None):
    vec = l3_vectors(fp, fm)
    if P is None:
        del vec["s"]
    return readme_W(vec, l3_dot(Epi, El, mpi, ml, P), ml)


ML = sp.Symbol("m_l", positive=True)
EPI, EL, MPI, FP, FM = sp.symbols("E_pi E_l m_pi f_p f_m", real=True)
PK, PPI = sp.symbols("P_K P_pi")  # k and q of CGG


def number(cell):
    mantissa, power = split_number(cell)
    return sp.Rational(mantissa) * sp.Integer(10) ** power


def branching_ratios():
    out, kaon = {}, None
    for cells in L.table(TABLE):
        kaon = KAONS[cells[0]] if cells[0] else kaon
        out.setdefault(kaon, {})[cells[1]] = float(number(cells[2]))
    return out


LISTINGS = {"K+": KPM_FILE, "K0S": K0S_FILE, "K0L": K0L_FILE}


def listed(name, pages, title):
    """A listing prints a heading and the row of a fit or an average in bold,
    and the text of the PDF holds a bold row four times. So the four copies
    mark where the row ends. The table can start on the page after its
    heading, so `pages` holds one or two pages."""
    texts = [pdf.page_text(name, page) for page in pages]
    if None in texts:
        return None
    text = ""
    for page, t in zip(pages, texts):
        t = pdf.flat(t)
        # The footer of a page prints its number.
        if pdf.flat(f"Page {page} Created:") not in t:
            raise LookupError(f"{name}: p. {page} has no footer with 'Page'")
        text += t
    found = re.search(
        re.escape(pdf.flat(title))
        # The search takes the first table after the heading, and no other
        # row (a row has the sign ±) before the row that it reads.
        + r"(?:(?!VALUE).)*?VALUE(?:\(([^()]*)\))?[^±]*?"
        + r"(([+-]?\d[\d.]*?)((?:±[\d.]+?)+?)(OURFIT|OURAVERAGE|))\2{3}"
        + r"(?:Errorincludesscalefactorof[\d.]+\.)?"
        + "("
        + re.escape(pdf.flat(UNIVERSAL))
        + ")?",
        text,
    )
    if found is None:
        raise LookupError(
            f"no bold first row under '{title}' on p. "
            f"{', '.join(map(str, pages))} of {name}"
        )
    unit, _, value, errors, label, universal = found.groups()
    if unit not in (None, "%") and not re.fullmatch(r"units10-\d+", unit):
        raise LookupError(f"{name}, '{title}': the unit {unit}")
    power = 0 if unit is None else 2 if unit == "%" else int(unit[8:])
    return value, errors.split("±")[1:], power, label, bool(universal)


def digits(text):
    return text.lstrip("+-").replace(".", "").lstrip("0")


def listed_result(what, name, pages, title, held, label=None, universal=False):
    try:
        row = listed(name, pages, title)
    except LookupError as error:
        return Result(what, False, str(error))
    if row is None:
        return absent(what, name)
    value, errors, power, row_label, row_universal = row
    mantissa, exponent = split_number(held)
    same = (
        decimal.Decimal(value).scaleb(-power)
        == decimal.Decimal(mantissa).scaleb(exponent)
        and digits(value) == digits(mantissa)
        and (label is None or row_label == pdf.flat(label))
        and (row_universal or not universal)
    )
    return Result(
        what,
        same,
        f"p. {pages[-1]} of {name}: {value} ± {' ± '.join(errors)}"
        + (f", in units of 10^-{power}" if power else "")
        + (f", {row_label[:3]} {row_label[3:]}" if row_label else "")
        + (f", {UNIVERSAL}" if row_universal else ""),
    )


def printed_expr(text, tokens):
    names = {}

    def name(match):
        names[f"X{len(names)}"] = tokens[match.group(0)]
        return f" (X{len(names) - 1}) "

    pieces = "|".join(
        re.escape(k) for k in sorted(tokens, key=len, reverse=True)
    )
    plain = re.sub(pieces, name, text).replace("−", "-")
    if not re.fullmatch(r"[X\d\s()+\-/]*", plain):
        raise ValueError(f"not a printed expression: {text}")
    return parse_expr(
        plain,
        local_dict=names,
        transformations=standard_transformations + (implicit_multiplication,),
    )


def printed_mode(cell):
    tex = cell.split("$")[1]
    if tex in PRINTED_MODE:
        return PRINTED_MODE[tex]
    for command, symbol in PRINTED_SYMBOL:
        tex = tex.replace(command, symbol)
    return tex


def shown(cell):
    mantissa, power = split_number(cell)
    return f"{mantissa}e{power}" if power else mantissa


@derivation("kd.modes")
def check_modes():
    """The PDF of each kaon's listing prints the branching ratio of each row of
    the page's table as the fit of its Gamma_i/Gamma, on the page that the row
    cites. The sums of the rows are the fractions of the decays that the page
    states."""
    out, kaon, total = [], None, {}
    for cells in L.table(TABLE):
        kaon = KAONS[cells[0]] if cells[0] else kaon
        page, index = re.fullmatch(
            r"p\. (\d+), \$\\Gamma_\{?(\d+)\}?\$", cells[3]
        ).groups()
        mode = printed_mode(cells[1])
        out.append(
            listed_result(
                f"{kaon} -> {mode.replace(' ', '')}: {shown(cells[2])} is "
                f"the fit of Γ{index}/Γ (p. {page})",
                LISTINGS[kaon],
                (int(page),),
                f"Γ ( {mode} ) /Γtotal Γ{index}/Γ",
                cells[2],
                "OUR FIT",
            )
        )
        total[kaon] = total.get(kaon, 0) + number(cells[2])
    charged, long_lived = re.search(
        r"Together they cover ([\d.]+)% of \$\\mathrm K\^\\pm\$ decays, all "
        r"of \$\\mathrm K\^0_\\mathrm S\$ and ([\d.]+)% of "
        r"\$\\mathrm K\^0_\\mathrm L\$",
        L.line("Together they cover"),
    ).groups()
    out.append(
        Result(
            f"the rows add up to {charged}% (K±), all (K0_S, to three "
            f"decimals) and {long_lived}% (K0_L)",
            rounds_to(100 * total["K+"], charged)
            and rounds_to(total["K0S"], "1.000")
            and rounds_to(100 * total["K0L"], long_lived),
            ", ".join(f"{k}: {float(v):.6f}" for k, v in total.items()),
        )
    )
    return out


def printed_asymmetry(text, rate):
    _, *signs = re.fullmatch(
        r"AL\((.)\) = \[Γ\(π([−+]) \1([−+]) ν\1\) − "
        r"Γ\(π([−+]) \1([−+]) ν\1\)\]/SUM",
        text,
    ).groups()
    # The pion has the charge opposite to the lepton's.
    if sorted(signs[:2]) != ["+", "−"] or signs[:2] != signs[:1:-1]:
        raise ValueError(f"not the two conjugate final states: {text}")
    return (rate[signs[1]] - rate[signs[3]]) / (rate["+"] + rate["−"])


@derivation("kd.asym")
def check_asym():
    """The PDF of the K0_L listing prints the page's two averages of A_L under
    the headings that define them, on the pages that the page cites (pp. 34
    and 35). The page's probabilities of the two final states give this
    A_L."""
    line = L.line("Its averages are")
    A = sp.Symbol("A_L", real=True)
    rate = {
        "+": L.to_sympy(
            L.between(line, r"$\pi^-\ell^+\nu$ with probability $", "$"),
            {"A_{L}": A},
        ),
        "−": L.to_sympy(
            L.between(line, r"$\pi^+\ell^-\bar\nu$ with $", "$"),
            {"A_{L}": A},
        ),
    }
    first, last, e_value, e_page, mu_value, mu_page = re.search(
        r"listing, pp\. (\d+)–(\d+)\)\. Its averages are \$A_L = ([^$]+)\$ "
        r"\(\$\\mathrm e\$, p\. (\d+)\) and \$([^$]+)\$ \(\$\\mu\$, "
        r"p\. (\d+)\)",
        line,
    ).groups()
    out = []
    for lepton, name, value, page in (
        ("e", "e", e_value, e_page),
        ("µ", "mu", mu_value, mu_page),
    ):
        head = PRINTED_AL.format(lepton)
        out += [
            listed_result(
                f"A_L({name}) = {shown(value)} is the average under the "
                f"heading that defines it (p. {page})",
                K0L_FILE,
                (int(page),),
                head,
                value,
                "OUR AVERAGE",
            ),
            exact(
                f"the page's two probabilities in the printed definition of "
                f"A_L({name}) give A_L",
                printed_asymmetry(head, rate) - A,
            ),
        ]
    out.append(
        Result(
            f"the two pages are the page's pp. {first}–{last}",
            sorted((int(mu_page), int(e_page))) == [int(first), int(last)],
            f"mu: p. {mu_page}, e: p. {e_page}",
        )
    )
    return out


@derivation("kd.W")
def check_W():
    """W_0 +- W_pol(s) is the V-A trace for an l+ of spin s (s along the
    momentum: helicity +1/2). K -> mu nu fixes the sign."""
    _, g5, one = dirac()
    H, n, l, s = (
        sp.symbols(f"{v}0:4", real=True) for v in ("H", "n", "l", "s")
    )

    def trace(spin):
        rho_l = (slash(l) - ML * one) * (one + g5 * slash(spin)) / 2
        return sp.expand(
            (
                slash(n) * slash(H) * (one - g5) * rho_l * slash(H) * (one - g5)
            ).trace()
        )

    T, Tm = trace(s), trace(tuple(-a for a in s))
    vecs = {r"p_\nu": n, r"p_\ell": l, "H": H, "s": s}
    W0, Wp = readme_W(vecs, mdot, ML)
    L.line(
        r"$\mathrm K^-$ decays are the CP conjugates of $\mathrm K^+$ decays "
        r"(a left-handed $\mu^+$ becomes a right-handed $\mu^-$)"
    )
    rho_minus = (slash(l) + ML * one) * (one + g5 * slash(s)) / 2
    T_minus = sp.expand(
        (
            rho_minus * slash(H) * (one - g5) * slash(n) * (one + g5) * slash(H)
        ).trace()
    )
    out = [
        exact(
            "trace = 4 [W_0 + W_pol(s)] (any H, p_nu, p_l, s)",
            T - 4 * (W0 + Wp),
        ),
        exact("summed over s, -s: 4 x 2 W_0", T + Tm - 8 * W0),
        exact(
            "an l- (CP conjugate): 4 [W_0 - W_pol(s)], its helicities "
            "those of the l+ exchanged",
            T_minus - 4 * (W0 - Wp),
        ),
    ]
    # The spin-0 kaon and the left-handed nu make the mu+ left-handed, so s
    # along the momentum (helicity +1/2) must give no rate.
    E0, p0 = readme_two_body()
    pK, pmu, pnu, s_up = (
        (M, 0, 0, 0),
        (E0, 0, 0, p0),
        (p0, 0, 0, -p0),
        (p0 / m, 0, 0, E0 / m),
    )
    W0_2, Wp_2 = readme_W(
        {r"p_\nu": pnu, r"p_\ell": pmu, "H": pK, "s": s_up}, mdot, m
    )
    out += [
        exact(
            "K -> mu nu: p_K = p_mu + p_nu, s.p_mu = 0, s^2 = -1",
            sum((a - b - d) ** 2 for a, b, d in zip(pK, pmu, pnu))
            + mdot(s_up, pmu) ** 2
            + (mdot(s_up, s_up) + 1) ** 2,
        ),
        exact(
            "K -> mu nu: W_0 + W_pol(s) = 0 for helicity +1/2 "
            "(the mu+ is left-handed)",
            W0_2 + Wp_2,
        ),
        exact(
            "K -> mu nu: P = W_pol(s)/W_0 = the page's P = -1",
            Wp_2 / W0_2 - readme_P(),
        ),
    ]
    return out


@derivation("kd.spin_sum")
def check_spin_sum():
    """Summed over the lepton's spin (s and -s), the page's W_0 + W_pol(s) is
    its 2 W_0: W_pol is linear in s."""
    H, n, l, s = (
        sp.symbols(f"{v}0:4", real=True) for v in ("H", "n", "l", "s")
    )
    vectors = lambda spin: {r"p_\nu": n, r"p_\ell": l, "H": H, "s": spin}
    W0, Wp = readme_W(vectors(s), mdot, ML)
    Wm = readme_W(vectors(tuple(-a for a in s)), mdot, ML)[1]

    def summed():
        lhs, rhs = L.after(r"and, summed over its spin, $").split(r"\propto")
        assert lhs.strip() == r"\vert\mathcal M\vert^2", lhs
        return L.to_sympy(rhs, {"W_0": W0})

    return [
        exact("W_pol(-s) = -W_pol(s) (any p_nu, p_l, H, s)", Wp + Wm),
        exact(
            "the page: W_0 + W_pol(s) summed over s and -s = its 2 W_0",
            (W0 + Wp) + (W0 + Wm) - summed(),
        ),
    ]


CGG_PIN = r"\rho \propto Af_+^2 + Bf_+f_- + Cf_-^2"


def readme_cgg(E_pi, E_mu, M_, mu, m_, fp, fm):
    rel = relations(CGG_PIN)
    Emax = L.to_sympy(
        L.after(r"with $E_\pi^{\max}$ $= "), {"M": M_, r"\mu": mu, "m": m_}
    )
    Ep = L.to_sympy(
        L.after(r"and $E'_ \pi$ is $"), {r"E_\pi^{\max}": Emax, r"E_\pi": E_pi}
    )
    tokens = {
        "M": M_,
        "m": m_,
        r"E_\mu": E_mu,
        r"E_\nu": M_ - E_pi - E_mu,
        r"E'_ \pi": Ep,
    }
    coeff = {k: L.to_sympy(rel[k], tokens) for k in "ABC"}
    lhs, rhs = L.parts(L.display(CGG_PIN))[0].split(r"\propto")
    assert lhs.strip() == r"\rho", lhs
    return L.to_sympy(rhs, {**coeff, "f_+": fp, "f_-": fm})


@derivation("kd.current")
def check_current():
    """The scan of Chounet, Gaillard & Gaillard holds, on p. 249, the words
    that lead to its eqs. 6.5 and 6.7. Its text does not hold eqs. 6.6 to
    6.8 themselves."""
    # The text of the PDF does not hold the form of this equation.
    return [
        in_pdf(
            "the scan's words before the matrix element and the momentum "
            "transfer t (p. 249)",
            CGG_FILE,
            249,
            *CGG_WORDS[249],
            first=CGG_FIRST,
        )
    ]


@derivation("kd.cgg")
def check_cgg():
    """The scan of Chounet, Gaillard & Gaillard holds, on p. 250, the sentence
    after eq. 6.9 that calls its terms B and C proportional to m^2. The page's
    B and C have this factor."""
    rel = relations(CGG_PIN)
    Ep, Emu, Enu = sp.symbols("E_pi_prime E_mu E_nu", positive=True)
    tokens = {
        "M": M,
        "m": m,
        r"E_\mu": Emu,
        r"E_\nu": Enu,
        r"E'_ \pi": Ep,
    }
    A, B, C = (L.to_sympy(rel[key], tokens) for key in "ABC")
    reduced = [sp.cancel(term / m**2) for term in (A, B, C)]
    return [
        # The text of the PDF does not hold the form of this equation.
        in_pdf(
            "the scan's sentence after eq. 6.9, with its number and its B "
            "and C (p. 250)",
            CGG_FILE,
            250,
            *CGG_WORDS[250],
            first=CGG_FIRST,
        ),
        Result(
            "the page's B and C are m^2 times forms without m (with "
            "E'_pi held), and its A is not",
            [term.has(m) for term in reduced] == [True, False, False],
            f"B/m^2 = {reduced[1]}, C/m^2 = {reduced[2]}",
        ),
    ]


@derivation("kd.cgg_w0")
def check_cgg_w0():
    """W_0 of the page (V-A, kd.W) is 4M times CGG's rho (eq. 6.9) at every
    point of the Dalitz plot."""
    W0 = readme_l3(FP, FM, EPI, EL, MPI, ML)[0]
    # The page must have this pin once.
    L.inline(r"W_0 = 4M\thinspace\rho")
    ratio = L.to_sympy(
        L.sides(L.after(r"With these energies, $"))[1], {"M": M, r"\rho": 1}
    )
    rho = readme_cgg(EPI, EL, M, MPI, ML, FP, FM)
    return [
        exact(
            "W_0 = 4M rho in the energies E_pi, E_l (any f+, f-, masses)",
            W0 - ratio * rho,
        ),
    ]


def readme_f0(fp, fm, t, mK, mpi):
    left, right = L.sides(L.after(r"PDG's definition $"))
    assert left == "f_0", left
    return L.to_sympy(
        right, {"f_+": fp, "f_-": fm, "t": t, "m_K": mK, r"m_\pi": mpi}
    )


@derivation("kd.fminus")
def check_fminus():
    """f_- = (f_0 - f_+)(M^2 - m_pi^2)/t is the page's quotation of PDG's
    definition of f_0 solved for f_-."""
    f0, fp, fm, t, mpi = sp.symbols("f_0 f_p f_m t m_pi", real=True)
    tokens = {"f_0": f0, "f_+": fp, "M": M, r"m_\pi": mpi, "t": t}
    pdg = sp.solve(sp.Eq(f0, readme_f0(fp, fm, t, M, mpi)), fm)
    ours = L.to_sympy(L.after(r"fits, with $f_- = "), tokens)
    return [
        exact(
            "the page's f_- = its f_0 definition solved for f_- "
            "(m_K = M, m_pi of the mode)",
            ours - pdg[0],
        ),
    ]


FF_PIN = r"f_+(t) = 1 + \lambda'_ +\frac{t}{m_{\pi^+}^2}"
T_, MPIP, L1, L2, L0 = sp.symbols("t m_pip lambda1 lambda2 lambda0", real=True)
FF_TOKENS = {
    r"\lambda'_ +": L1,
    r"\lambda''_ +": L2,
    r"\lambda_0": L0,
    "t": T_,
    r"m_{\pi^+}": MPIP,
}


def readme_fplus():
    return L.to_sympy(
        L.sides(L.part(L.display(FF_PIN), "f_+(t)"))[1], FF_TOKENS
    )


def readme_fzero():
    return L.to_sympy(
        L.sides(L.part(L.display(FF_PIN), "f_0(t)"))[1], FF_TOKENS
    )


FMC_PIN = r"f_-(t) = (M^2 - m_\pi^2)\left["


def readme_fminus_code(mpi=MPI):
    left, right = L.sides(L.display(FMC_PIN))
    assert left == "f_-(t)", left
    return L.to_sympy(right.rstrip("."), {**FF_TOKENS, "M": M, r"m_\pi": mpi})


@derivation("kd.fminus_code")
def check_fminus_code():
    """With the expansions of f_+ and f_0, f_- = (f_0 - f_+)(M^2 - m_pi^2)/t is
    the page's form, finite at t = 0."""
    fm = L.to_sympy(
        L.after(r"fits, with $f_- = "),
        {
            "f_0": readme_fzero(),
            "f_+": readme_fplus(),
            "M": M,
            r"m_\pi": MPI,
            "t": T_,
        },
    )
    ours = readme_fminus_code()
    return [
        exact(
            "(f_0 - f_+)(M^2 - m_pi^2)/t with the page's expansions = "
            "the page's f_-(t)",
            fm - ours,
        ),
        Result(
            "finite at t = 0 (no 1/t)",
            not sp.denom(sp.together(ours)).has(T_),
            f"f_-(0) = {ours.subs(T_, 0)}",
        ),
    ]


def note_pages():
    charged, neutral = re.search(
        r"expansions in \$t\$ \(\$\\mathrm K\^\\pm\$ listing, p\. (\d+), and "
        r"\$\\mathrm K\^0_\\mathrm L\$ listing, p\. (\d+)\)",
        L.line("The form factors themselves are"),
    ).groups()
    return {"K±": int(charged), "K0": int(neutral)}


@derivation("kd.f0")
def check_f0():
    """The PDF of each listing prints PDG's definition of f_0 that this module
    holds, on the page that the page cites (K± listing p. 37, K0_L listing
    p. 23). The page's definition is this printed form."""
    fp, fm, t, mK, mpi = sp.symbols("f_p f_m t m_K m_pi", real=True)
    ours = readme_f0(fp, fm, t, mK, mpi)
    # The printed masses are those of the kaon and of the pion of the mode.
    tokens = {
        "f+(t)": fp,
        "f+": fp,
        "f−(t)": fm,
        "f−": fm,
        "t": t,
        "m2 K +": mK**2,
        "m2 K 0": mK**2,
        "m2 π0": mpi**2,
        "m2 π+": mpi**2,
    }
    out = []
    for kaon, (name, printed) in PRINTED_F0.items():
        right = printed.rstrip(".").split(" = ")[1]
        out += [
            in_pdf(
                f"the PDF prints the definition of f_0 for {kaon} "
                f"(p. {note_pages()[kaon]})",
                name,
                note_pages()[kaon],
                PRINTED_VECTOR,
                printed,
            ),
            exact(
                f"{kaon}: the page's definition is the printed form",
                printed_expr(right, tokens) - ours,
            ),
        ]
    pions = (
        r"the $\pi^0$ for $\mathrm K^\pm$ and the $\pi^\pm$ for "
        r"$\mathrm K^0$"
    )
    out.append(
        Result(
            "the pion of each printed definition is the page's: pi0 for K±, "
            "pi± for K0",
            pions in L.line("is the mass of the mode's pion")
            and "− m2 π0)" in PRINTED_F0["K±"][1]
            and "− m2 π+)" in PRINTED_F0["K0"][1],
            "m_pi0 in the K± listing, m_pi+ in the K0_L listing",
        )
    )
    return out


def readme_slopes():
    line, number_ = L.line(r"The $\mathrm K^0$ values are"), r"([\d.]+)"
    values = (
        rf"values are \$\\lambda'_ \+ = {number_}\$, "
        rf"\$\\lambda''_ \+ = {number_}\$ and \$\\lambda_0 = {number_}\$ \("
    )
    pages = r" listing, pp\. (\d+)–(\d+)\)"
    neutral = re.search(
        r"The \$\\mathrm K\^0\$ "
        + values
        + r"quadratic fit, \$\\mathrm K\^0_\\mathrm L\$"
        + pages,
        line,
    ).groups()
    charged = re.search(
        r"The \$\\mathrm K\^\\pm\$ "
        + values
        + r"\$\\mathrm K\^\\pm\$"
        + pages
        + r"\. They come from the linear fit",
        line,
    ).groups()
    names = ("lambda'_+", "lambda''_+", "lambda_0")
    return {
        kaon: (dict(zip(names, found[:3])), tuple(map(int, found[3:])))
        for kaon, found in (("K0", neutral), ("K±", charged))
    }


@derivation("kd.formfactors")
def check_formfactors():
    """The PDF of each listing prints the expansions of f_+ that this module
    holds, in the note that the page cites, and the page's f_+ and f_0 are
    these expansions over f_+(0). The PDF prints the page's slopes as the fits
    that assume mu-e universality, on the pages that the page cites."""
    f00, lam = sp.symbols("f_00 lambda", real=True)
    tokens = {
        "f+(0)": f00,
        "λ′′+ 2": L2 / 2,
        "λ′+": L1,
        "λ+": lam,
        "t2": T_**2,
        "t": T_,
        "m4 π+": MPIP**4,
        "m2 π+": MPIP**2,
    }
    quadratic = printed_expr(PRINTED_QUADRATIC.split(" = ")[1], tokens)
    linear = printed_expr(PRINTED_LINEAR.split(" = ")[1], tokens)
    out = [
        in_pdf(
            f"the PDF prints the two expansions of f_+ for {kaon} "
            f"(p. {note_pages()[kaon]})",
            name,
            note_pages()[kaon],
            f"{PRINTED_SLOPES} {PRINTED_LINEAR} For quadratic expansion "
            f"{PRINTED_QUADRATIC} as used by KTeV.",
        )
        for kaon, (name, _) in PRINTED_F0.items()
    ] + [
        exact(
            "the page's f_+(t) is the printed quadratic expansion over f_+(0)",
            quadratic / f00 - readme_fplus(),
        ),
        exact(
            "the page's f_0(t) is the printed linear expansion over f_+(0), "
            "with lambda_0 for lambda_+",
            linear.subs(lam, L0) / f00 - readme_fzero(),
        ),
    ]
    slopes = readme_slopes()
    for kaon, (name, rows) in FORM_FACTOR_ROWS.items():
        values, (first, last) = slopes[kaon]
        for slope, (pages, title) in rows.items():
            out.append(
                listed_result(
                    f"{kaon}: {slope} = {values[slope]} is the fit with "
                    f"universality (p. {pages[-1]})",
                    name,
                    pages,
                    title,
                    values[slope],
                    "OUR FIT",
                    universal=True,
                )
            )
        held = sorted({p for pages, _ in rows.values() for p in pages})
        out.append(
            Result(
                f"{kaon}: these pages are the page's pp. {first}–{last}",
                (held[0], held[-1]) == (first, last),
                ", ".join(map(str, held)),
            )
        )
    out.append(
        Result(
            "K±: the page takes lambda''_+ = 0, because the slope is that "
            "of the linear fit",
            slopes["K±"][0]["lambda''_+"] == "0"
            and "lambda''_+" not in FORM_FACTOR_ROWS["K±"][1],
            FORM_FACTOR_ROWS["K±"][1]["lambda'_+"][1],
        )
    )
    return out


def printed_uv(s, mpi):
    third = sp.Rational(
        *map(int, re.fullmatch(r"s0 = (\d) (\d) ∑ i si", PRINTED_S0).groups())
    )
    tokens = {
        "s1": s[0],
        "s2": s[1],
        "s3": s[2],
        "s0": third * sum(s),
        "m2 π": mpi**2,
    }
    u, v = re.fullmatch(r"where u = (.+) and v = (.+)", PRINTED_UV).groups()
    return printed_expr(u, tokens), printed_expr(v, tokens)


def printed_dalitz(form, values):
    total = 0
    for term in form.split(" + "):
        if term == "1":
            total += 1
            continue
        name, powers = re.fullmatch(r"([fghjk])((?:[uv]\d?)+)", term).groups()
        total += values[name] * sp.Mul(
            *(
                values[base] ** int(exponent or 1)
                for base, exponent in re.findall(r"([uv])(\d?)", powers)
            )
        )
    return total


def readme_coefficients():
    line = L.line(r"The coefficients ($\mathrm K^\pm$ listing")
    ranges = re.search(
        r"The coefficients \(\$\\mathrm K\^\\pm\$ listing, pp\. (\d+)–(\d+), "
        r"and \$\\mathrm K\^0_\\mathrm L\$ listing, pp\. (\d+)–(\d+)\)",
        line,
    ).groups()
    values = {
        decay: re.search(
            r"\(([-\d., ]+?)(?:\\right)?\)\$ for \$" + re.escape(decay) + r"\$",
            line,
        )
        .group(1)
        .split(", ")
        for decay in DALITZ_ROWS
    }
    return (
        line,
        values,
        {
            KPM_FILE: tuple(map(int, ranges[:2])),
            K0L_FILE: tuple(map(int, ranges[2:])),
        },
    )


@derivation("kd.dalitz")
def check_dalitz():
    """The PDF of the K± listing prints the terms of eq. 1 of PDG's note on
    p. 32, and the expansion without the CP-violating terms as the heading of
    its tables on p. 33. The page's expansion is this heading, with the
    printed u and v."""
    s = sp.symbols("s_1:4", real=True)
    mpi, g, h, k = sp.symbols("m_pi g h k", real=True)
    line, _, pages = readme_coefficients()
    note = int(
        re.search(
            r"This is eq\. 1 of PDG's note on the Dalitz-plot parameters "
            r"\(\$\\mathrm K\^\\pm\$ listing, p\. (\d+)\) without its "
            r"CP-violating terms",
            line,
        ).group(1)
    )
    form, heading = PRINTED_DALITZ["K±"], pages[KPM_FILE][0]
    u, v = printed_uv(s, mpi)
    printed = printed_dalitz(form, {"g": g, "h": h, "k": k, "u": u, "v": v})
    return [
        # The text of the PDF does not hold the form of this equation.
        in_pdf(
            f"the PDF prints the terms of eq. 1 in the order that this "
            f"module holds (p. {note})",
            KPM_FILE,
            note,
            PRINTED_EQ1,
        ),
        in_pdf(
            f"the PDF's s_i, s_0, odd pion and rule for j (p. {note})",
            KPM_FILE,
            note,
            PRINTED_SI,
            PRINTED_S0,
            *PRINTED_EQ1_WORDS,
        ),
        in_pdf(
            "the PDF prints the expansion without the CP-violating terms "
            f"as the heading of the tables (p. {heading})",
            KPM_FILE,
            heading,
            f"= {form} {PRINTED_UV}",
        ),
        exact(
            "the page's expansion is the printed heading, with the printed "
            "u and v",
            readme_dalitz(s, mpi, g, h, k) - printed,
        ),
    ]


def dalitz_title(coefficient, decay):
    return f"{DEGREE[coefficient]} COEFFICIENT {coefficient} FOR {decay}"


@derivation("kd.dalitz_values")
def check_dalitz_values():
    """The PDF of each listing prints the page's g, h and k of each decay as
    the first row of the table of the coefficient, on the pages that the
    page cites. The CP-violating j and f of K0_L -> pi+ pi- pi0 (p. 42) are
    within two standard errors of zero."""
    _, values, ranges = readme_coefficients()
    out, held = [], {}
    for decay, (name, printed, pages) in DALITZ_ROWS.items():
        for coefficient, value, page in zip("ghk", values[decay], pages):
            out.append(
                listed_result(
                    f"{printed}: {coefficient} = {value} (p. {page})",
                    name,
                    (page,),
                    dalitz_title(coefficient, printed),
                    value,
                )
            )
            held.setdefault(name, []).append(page)
    out.append(
        Result(
            "these pages are the page's "
            + " and ".join(f"pp. {a}–{b}" for a, b in ranges.values()),
            all(
                (min(held[name]), max(held[name])) == ranges[name]
                for name in ranges
            ),
            "; ".join(
                ", ".join(map(str, sorted(set(p)))) for p in held.values()
            ),
        )
    )
    name, printed, _ = DALITZ_ROWS[r"\mathrm K^0_\mathrm L \to \pi^+\pi^-\pi^0"]
    what = (
        f"{printed}: the CP-violating j and f are within two standard "
        f"errors of zero (p. {CP_PAGE})"
    )
    try:
        rows = [
            listed(name, (CP_PAGE,), dalitz_title(c, printed)) for c in "jf"
        ]
    except LookupError as error:
        return out + [Result(what, False, str(error))]
    if None in rows:
        return out + [absent(what, name)]
    sizes = [
        (
            decimal.Decimal(value).scaleb(-power),
            sum(decimal.Decimal(e).scaleb(-power) ** 2 for e in errors).sqrt(),
        )
        for value, errors, power, _, _ in rows
    ]
    return out + [
        Result(
            what,
            all(abs(value) <= 2 * error for value, error in sizes),
            ", ".join(
                f"{c} = {value} ± {' ± '.join(errors)}"
                for c, (value, errors, *_) in zip("jf", rows)
            ),
        )
    ]


@derivation("kd.KL3pi0")
def check_KL3pi0():
    """1 + h(u^2 + v^2/3) is PDG's expansion (K0_L listing p. 20) symmetric
    under the permutations of three pi0. The expansion is on p. 20 of the
    PDF, and the page's h is on p. 22."""
    s = sp.symbols("s_1:4", real=True)
    mpi, g, h, j, k, f, U, V = sp.symbols("m_pi g h j k f u v", real=True)
    u, v = readme_uv(s, mpi)

    form = PRINTED_DALITZ["K0L"]
    coefficients = {"g": g, "h": h, "j": j, "k": k, "f": f}

    def general(si):
        uu, vv = readme_uv(si, mpi)
        return printed_dalitz(form, {**coefficients, "u": uu, "v": vv})

    conditions = []
    for perm in permutations(s):
        conditions += sp.Poly(
            sp.expand(general(perm) - general(s)), *s
        ).coeffs()
    sym = sp.solve(conditions, [g, j, k, f], dict=True)
    readme = L.to_sympy(
        L.after(r"\to 3\pi^0$ has $"), {"h": h, "u": U, "v": V}
    ).subs({U: u, V: v})
    value, value_page = re.search(
        r"with \$h = ([\d.]+)\$ \(\$\\mathrm K\^0_\\mathrm L\$ listing, "
        r"p\. (\d+)\)",
        L.line(r"\to 3\pi^0$ has $"),
    ).groups()
    return [
        in_pdf(
            f"the PDF prints the expansion that this module holds as the "
            f"heading of the tables (p. {K0L_DALITZ_PAGE})",
            K0L_FILE,
            K0L_DALITZ_PAGE,
            f"= {form} {PRINTED_UV}",
        ),
        listed_result(
            f"{THREE_PI0}: h = {value} (p. {value_page})",
            K0L_FILE,
            (int(value_page),),
            dalitz_title("h", THREE_PI0),
            value,
        ),
        Result(
            "symmetric under the 6 permutations: g = j = f = 0, k = h/3",
            sym == [{g: 0, j: 0, f: 0, k: h / 3}],
            f"solution {sym}",
        ),
        exact(
            "the page's form = the symmetric expansion "
            "(h = the coefficient of u^2, as PDG's h)",
            readme - general(s).subs(sym[0]),
        ),
    ]


@derivation("kd.frame")
def check_frame():
    """p_K . p_a = M E_a (kaon at rest), and 2 p_a . p_b follows from
    (p_a + p_b)^2 = (p_K - p_c)^2."""
    Ea, Eb, Pa, Pb, cb = sp.symbols("E_a E_b P_a P_b c_b", real=True)
    sb = sp.sqrt(1 - cb**2)
    p = {"a": (Ea, 0, 0, Pa), "b": (Eb, Pb * sb, 0, Pb * cb)}
    p["c"] = (M - Ea - Eb, -Pb * sb, 0, -Pa - Pb * cb)
    pK = (M, 0, 0, 0)
    mass2 = {k: sp.expand(mdot(v, v)) for k, v in p.items()}
    kdot, pair = readme_frame()
    out = [
        exact(
            "p_K . p_a = M E_a for each product",
            sum((mdot(pK, v) - kdot(v[0])) ** 2 for v in p.values()),
        )
    ]
    for a, b in (("a", "b"), ("a", "c"), ("b", "c")):
        cc = ({"a", "b", "c"} - {a, b}).pop()
        ours = pair(p[cc][0], *(sp.sqrt(mass2[k]) for k in (a, b, cc)))
        out.append(
            exact(
                f"p_{a} . p_{b} from the energy of {cc} and the three masses",
                sp.expand(mdot(p[a], p[b]) - ours),
            )
        )
    return out


LINE_PIN = r"E_j^{\rm lo,hi} = \frac{(M - E^\ast)"
MJ, MK_ = sp.symbols("m_j m_k", positive=True)


def readme_line(E=Es, p=ps, mi=m, mj=MJ, mk=MK_):
    rel = relations(LINE_PIN)
    tokens = {"M": M, "m": mi, "m_j": mj, "m_k": mk, r"E^\ast": E, r"p^\ast": p}
    mjk2 = L.to_sympy(rel["m_{jk}^2"], tokens)
    Ejp = L.to_sympy(rel["E_j'"], {**tokens, "m_{jk}": sp.sqrt(mjk2)})
    Emax = L.to_sympy(rel[r"E_{\max}"], tokens)
    ends = [
        L.to_sympy(
            rel[r"E_j^{\rm lo,hi}"],
            {
                **tokens,
                "E_j'": Ejp,
                "p_j'": sp.sqrt(Ejp**2 - mj**2),
                "m_{jk}": sp.sqrt(mjk2),
            },
            sign=sg,
        )
        for sg in (1, -1)
    ]
    return ends[0], ends[1], mjk2, Ejp, Emax


@derivation("kd.line")
def check_line():
    """The Dalitz line of product i: m_jk^2 = (p_K - p_i)^2, E_j' of the pair's
    rest frame, the ends and E_max. The ends are at the collinear
    configurations, and the line closes at E_max."""
    Ej = sp.Symbol("E_j", real=True)
    lo, hi, mjk2, Ejp, Emax = readme_line()
    on_shell = {ps**2: Es**2 - m**2}
    pk2, pj2 = (M - Es - Ej) ** 2 - MK_**2, Ej**2 - MJ**2
    quad = sp.Poly(sp.expand((pk2 - ps**2 - pj2) ** 2 - 4 * ps**2 * pj2), Ej)
    a2, a1, a0 = quad.all_coeffs()
    return [
        exact(
            "m_jk^2 = (p_K - p_i)^2 = M^2 - 2 M E* + m^2",
            mjk2 - (M**2 - 2 * M * Es + m**2),
        ),
        exact(
            "E_j' = (m_jk^2 + m_j^2 - m_k^2)/(2 m_jk): the pair's "
            "two-body decay at rest",
            ((sp.sqrt(mjk2) - Ejp) ** 2 - MK_**2) - (Ejp**2 - MJ**2),
        ),
        exact(
            "lo + hi = the sum of the boundary's roots in E_j",
            sp.expand((lo + hi) * a2 + a1).subs(on_shell),
        ),
        exact(
            "lo hi = the product of the boundary's roots",
            sp.expand(lo * hi * a2 - a0).subs(on_shell),
        ),
        exact(
            "E_max: the E* where m_jk = m_j + m_k (p_j' = 0, the line closes)",
            sp.solve(sp.Eq(mjk2, (MJ + MK_) ** 2), Es)[0] - Emax,
        ),
        exact("at E_max, E_j' = m_j", Ejp.subs(Es, Emax) - MJ),
    ]


def l3_values():
    label = r"$\mathrm K^\pm$"
    m_ = re.search(
        re.escape(f"The {label} values are ")
        + r"\$\\lambda'_ \+ = (.+?)\$, \$\\lambda''_ \+ = (.+?)\$ "
        r"and \$\\lambda_0 = (.+?)\$",
        L.line(f"The {label} values are"),
    )
    return {
        L1: sp.Rational(m_.group(1)),
        L2: sp.Rational(m_.group(2)),
        L0: sp.Rational(m_.group(3)),
    }


MASSES = mojo_constants.read(["MASS_K", "MASS_PI", "MASS_PI0", "MASS_MU"])


def dalitz_moments(rho, masses, M_, polar=None, dps=40):
    E = sp.symbols("E_1:4", real=True)
    Esym, Ej = sp.symbols("E_star E_j", real=True)
    out = {"Z": [], "E": [], "gG": []}
    with mp.workdps(dps):
        for i in range(3):
            j, k = (1, 2) if i == 0 else (0, 2) if i == 1 else (0, 1)
            sub = {E[i]: Esym, E[j]: Ej, E[k]: M_ - Esym - Ej}
            prim = sp.integrate(sp.expand(rho.subs(sub)), Ej)
            lo, hi, _, _, Emax = readme_line(
                Esym,
                sp.sqrt(Esym**2 - masses[i] ** 2),
                masses[i],
                masses[j],
                masses[k],
            )
            lo, hi, Emax = (e.subs(M, M_) for e in (lo, hi, Emax))
            line = sp.lambdify(
                Esym, prim.subs(Ej, hi) - prim.subs(Ej, lo), "mpmath"
            )
            bounds = [
                mp.mpf(sp.Float(masses[i], dps + 5)),
                mp.mpf(sp.Float(Emax, dps + 5)),
            ]
            out["Z"].append(mp.quad(line, bounds))
            out["E"].append(mp.quad(lambda e: e * line(e), bounds))
            if polar is not None and polar[0] == i:
                pprim = sp.integrate(sp.expand(polar[1].subs(sub)), Ej)
                pline = sp.lambdify(
                    Esym,
                    (pprim.subs(Ej, hi) - pprim.subs(Ej, lo)).subs(
                        polar[2], sp.sqrt(Esym**2 - masses[i] ** 2)
                    ),
                    "mpmath",
                )
                out["gG"] = [
                    (line(e), pline(e))
                    for e in (
                        bounds[0] + (bounds[1] - bounds[0]) * f
                        for f in (mp.mpf("0.1"), mp.mpf("0.5"), mp.mpf("0.9"))
                    )
                ]
    return out


def readme_g_norm():
    """The function asserts the integration bounds and the integrands as
    written, so g and G are the line integrals of kd.line."""
    rel = relations(r"g(E^\ast) = \frac{1}{Z}\int")
    Zs = sp.Symbol("Z", positive=True)
    out = []
    for lhs, body in (
        ("g(E^\\ast)", r"\rho\thinspace dE_j"),
        ("G(E^\\ast)", r"\rho\thinspace\mathcal P\thinspace dE_j"),
    ):
        pre, rest = rel[lhs].split(r"\int_{E_j^{\rm lo}}^{E_j^{\rm hi}} ")
        assert rest == body, rest
        out.append(L.to_sympy(pre, {"Z": Zs}))
    assert rel["Z"] == r"\iint\rho\thinspace dE_i\thinspace dE_j", rel["Z"]
    return out, Zs


@derivation("kd.g")
def check_g():
    """g and G integrate the density along the Dalitz lines of kd.line. Z is the
    same from every product's lines, and each g has the integral 1. The mean
    energies add up to M, and |G| <= g (40 digits)."""
    mK, mpi, mpi0, mmu = (
        MASSES[k] for k in ("MASS_K", "MASS_PI", "MASS_PI0", "MASS_MU")
    )
    E = sp.symbols("E_1:4", real=True)
    (pre_g, pre_G), Zs = readme_g_norm()
    gk = [
        sp.Rational(v)
        for v in L.after(r"$\left(g, h, k\right)$ $= ").strip("()").split(", ")
    ]
    s = [mK**2 + mpi**2 - 2 * mK * e for e in E]
    # PDG's index 3 is the odd pion, so E_3 is its energy.
    rho3 = readme_dalitz(s, mpi, *gk)
    res3 = dalitz_moments(rho3, (mpi, mpi, mpi), mK)
    P = sp.Symbol("P", positive=True)
    ff = l3_values()
    tval = mK**2 + mpi0**2 - 2 * mK * E[0]
    fp = readme_fplus().subs({**ff, T_: tval, MPIP: mpi})
    fm = readme_fminus_code(mpi0).subs({**ff, T_: tval, MPIP: mpi, M: mK})
    W0, Wp = (
        w.subs(M, mK) for w in readme_l3(fp, fm, E[0], E[1], mpi0, mmu, P)
    )
    resl = dalitz_moments(W0, (mpi0, mmu, 0), mK, polar=(1, Wp, P))
    out = []
    fg, fG = (sp.lambdify(Zs, f, "mpmath") for f in (pre_g, pre_G))
    for name, res in (("K+ -> pi+ pi+ pi-", res3), ("K+ -> pi0 mu+ nu", resl)):
        Z = res["Z"][0]
        with mp.workdps(40):
            norm = [fg(Z) * z for z in res["Z"]]
            energy = sum(fg(Z) * e for e in res["E"])
        worst = worst_of(
            [abs(n_ - 1) for n_ in norm]
            + [abs(energy / mp.mpf(sp.Float(mK, 45)) - 1)]
        )
        out.append(
            Result(
                f"{name}: Z the same from each product, int g dE* = 1, "
                "sum of the mean energies = M",
                worst < mp.mpf(10) ** -30,
                f"max rel. difference {mp.nstr(worst, 3)}, 40 digits",
            )
        )
    ratio = [
        abs(fG(resl["Z"][0]) * G) / (fg(resl["Z"][0]) * g)
        for g, G in resl["gG"]
    ]
    out.append(
        Result(
            "K+ -> pi0 mu+ nu: |G| <= g on the muon's line (|P| <= 1)",
            all(r <= 1 for r in ratio),
            "|G|/g = " + ", ".join(mp.nstr(r, 4) for r in ratio),
        )
    )
    return out


@derivation("kd.flat")
def check_flat():
    """x = E/E_K is (E* + p* cos theta*)/M for gamma -> oo: uniform over the
    page's range with density M/(2p*)."""
    xc = sp.limit(boost((Es, 0, 0, ps * c))[0] / (GAM * M), q, sp.oo)
    lo, hi = readme_range()
    return [
        Result(
            "x is linear in cos theta* (so uniform)",
            sp.diff(xc, c, 2) == 0,
            f"x = {xc}",
        ),
        exact(
            "x at cos theta* = -1, +1: the page's ends (E* -+ p*)/M",
            (xc.subs(c, -1) - lo) ** 2 + (xc.subs(c, 1) - hi) ** 2,
        ),
        exact(
            "(1/2)/(dx/dcos theta*) = the page's density M/(2p*)",
            sp.Rational(1, 2) / sp.diff(xc, c) - readme_density(),
        ),
    ]


@derivation("kd.F")
def check_F():
    """F(x) adds the flat spectra of the nodes E* whose range holds x: those
    with E* >= E_lo(x) (>= m)."""
    E, v, w1 = sp.symbols("E v w_1", positive=True)
    Elo = readme_Elo()
    lo, hi = (e.subs({Es: E, ps: sp.sqrt(E**2 - m**2)}) for e in readme_range())
    inside = sp.expand((x - lo) * (x - hi))
    ends = sp.solve(inside, E)
    out = [
        Result(
            "x is at an end of the range of one node E* only",
            len(ends) == 1,
            f"E* = {ends}",
        ),
        exact("it is the page's E_lo(x)", ends[0] - Elo),
        exact(
            "M^2 (x - x_lo)(x - x_hi) = -2Mx (E* - E_lo): x is in the "
            "range of the node iff E* >= E_lo",
            M**2 * inside + 2 * M * x * (E - Elo),
        ),
        exact(
            "E_lo - m = (Mx - m)^2/(2Mx) >= 0 (the page's >= m)",
            Elo - m - (M * x - m) ** 2 / (2 * M * x),
        ),
        exact(
            "the page's integrand (M/2) g/p* = g times the flat density "
            "of kd.flat",
            readme_F() - g_ * readme_density(),
        ),
    ]
    # The page's F keeps the number and energy of g = p* (a0 + a1 E* + a2 E*^2)
    # on [m, E_max].
    a = sp.symbols("a0:3", real=True)
    poly = a[0] + a[1] * E + a[2] * E**2
    Ev, pv, vmax = m * (v**2 + v**-2) / 2, m * (v**2 - v**-2) / 2, 1 + w1
    Emax, pmax = Ev.subs(v, vmax), pv.subs(v, vmax)

    F = laurent_integral(
        readme_F(g=ps * poly.subs(E, Es)).subs(Es, E), E, Elo, Emax
    )
    xs = ((Emax - pmax) / M, (Emax + pmax) / M)
    ours = [laurent_integral(F * x**k, x, *xs) for k in (0, 1)]
    gv = pv * poly.subs(E, Ev) * sp.diff(Ev, v)
    truth = [
        laurent_integral(gv, v, 1, vmax),
        laurent_integral(gv * Ev / M, v, 1, vmax),
    ]
    out += [
        exact(
            "int F dx = int g dE* (g = p* (a0 + a1 E* + a2 E*^2))",
            ours[0] - truth[0],
        ),
        exact(
            "int x F dx = int (E*/M) g dE* (each flat range has the "
            "mean x = E*/M)",
            ours[1] - truth[1],
        ),
    ]
    return out


@derivation("kd.htilde")
def check_htilde():
    """A muon polarized along its kaon-frame momentum has the lab helicity P h~
    (gamma -> oo). Transverse polarization averages out."""
    phi = sp.Symbol("phi", real=True)
    mm, sth = sp.sqrt(Es**2 - ps**2), sp.sqrt(1 - c**2)
    lab = boost((Es, ps * sth, 0, ps * c))
    plab = sp.sqrt(lab[0] ** 2 - mm**2)
    helicity = lambda a: mm * boost(a)[0] / plab
    sL = (ps / mm, Es / mm * sth, 0, Es / mm * c)
    e1, e2 = (0, c, 0, -sth), (0, 0, 1, 0)
    trans = [
        tuple(sp.cos(phi) * a + sp.sin(phi) * b for a, b in zip(e1, e2)),
        tuple(-sp.sin(phi) * a + sp.cos(phi) * b for a, b in zip(e1, e2)),
    ]
    hL = sp.limit(helicity(sL), q, sp.oo)
    cx = sp.solve(sp.Eq(sp.limit(lab[0] / (GAM * M), q, sp.oo), x), c)
    ht = readme_htilde().subs(m, mm)
    lo, hi = readme_range()
    return [
        exact(
            "s_L: s.p = 0, s^2 = -1",
            mdot(sL, (Es, ps * sth, 0, ps * c)) ** 2 + (mdot(sL, sL) + 1) ** 2,
        ),
        Result("one cos theta* for each x", len(cx) == 1, f"cos theta* = {cx}"),
        exact(
            "lab helicity of s_L for gamma -> oo = the page's h~",
            (hL - ht).subs(c, cx[0]),
        ),
        exact(
            "polarisation normal to the momentum (in and out of the decay "
            "plane): 0 on average over its orientation",
            sum(
                sp.integrate(helicity(a), (phi, 0, 2 * sp.pi)) ** 2
                for a in trans
            ),
        ),
        exact(
            "h~ = -1 at x = (E* - p*)/M (backward), +1 at (E* + p*)/M",
            (ht.subs(x, lo) + 1) ** 2 + (ht.subs(x, hi) - 1) ** 2,
        ),
        exact(
            "dh~/dx = m^2/(p* M x^2) > 0 (|h~| <= 1 on the range)",
            sp.diff(ht, x) - mm**2 / (ps * M * x**2),
        ),
    ]


@derivation("kd.FRL")
def check_FRL():
    """F_R,L: a muon is right-handed with probability (1 + P h~)/2. Along the
    Dalitz line, that gives (g +- G h~)/2."""
    y, y1, y2 = sp.symbols("y y_1 y_2", real=True)
    a, b = sp.symbols("a0:3", real=True), sp.symbols("b0:2", real=True)
    rho, P = a[0] + a[1] * y + a[2] * y**2, b[0] + b[1] * y
    g, G = sp.integrate(rho, (y, y1, y2)), sp.integrate(rho * P, (y, y1, y2))
    ht = readme_htilde()
    out = []
    for sign, n in ((1, "R"), (-1, "L")):
        events = sp.integrate(
            rho * readme_density() * (1 + sign * P * ht) / 2, (y, y1, y2)
        )
        out.append(
            exact(
                f"the page's F_{n} integrand = int along the line of "
                f"rho (M/2p*) (1 {'+-'[sign < 0]} P h~)/2",
                readme_F(sign, g, G, ht) - events,
            )
        )
    out.append(
        exact(
            "F_R + F_L = F",
            readme_F(1, ht=ht) + readme_F(-1, ht=ht) - readme_F(),
        )
    )
    return out


SCALING_PIN = r"\frac{dn_{a \to b}}{dE}(E_b; E_a) = \frac{1}{E_a}"


@derivation("kd.scaling")
def check_scaling():
    """The page's scaling form of a decay spectrum is Lipari et al.'s
    eq. 13."""
    Ea, Eb = sp.symbols("E_a E_b", positive=True)
    page, tex = (
        L.to_sympy(
            t.replace("~", " ").split(" = ")[1],
            {"E_a": Ea, "E_b": Eb},
            {r"F_{a \to b}": sp.Function("F_ab")},
        )
        for t in (L.display(SCALING_PIN), LIP_13)
    )
    return [
        in_source("eq. 13 as transcribed", LIPARI, LIP_13),
        exact("the page's dn/dE = eq. 13", page - tex),
    ]


LIPARI_PIN = r"F_{\mu_R^+}(x) = "


def readme_lipari(r):
    rel = relations(LIPARI_PIN)
    return [
        L.to_sympy(rel[k], {"r": r, "x": x})
        for k in (r"F_{\mu_R^+}(x)", r"F_{\mu_L^+}(x)")
    ]


@derivation("kd.lipari")
def check_lipari():
    """For K -> mu nu, F_R,L (P = -1) give the page's F_mu+R,L = Lipari et al.'s
    eqs. 18-19 with m_pi -> m_K. P h~ is their eq. 16, and F_R + F_L is their
    eq. 15."""
    r = sp.Symbol("r", positive=True)
    rdef = L.to_sympy(
        L.sides(L.inline(r"r = m_\mu^2/M^2"))[1], {r"m_\mu": m, "M": M}
    )
    E0, p0 = readme_two_body()
    P = readme_P()
    ht = readme_htilde(E0, p0)
    ours = [readme_F(sg, 1, P, ht, E0, p0) for sg in (1, -1)]
    page = readme_lipari(r)
    to_r = {m: M * sp.sqrt(r)}
    eq18, rl = lipari(LIP_18.split(" = ")[2].split(" ~ ")[0])
    eq19, _ = lipari(LIP_19.split(" = ")[2].split(" ~ ")[0])
    eq16, _ = lipari(LIP_16.split(" = ")[1])
    eq15, _ = lipari(
        LIP_15.split(" = ")[1]
        .split(" ~ ")[0]
        .replace(r"{1 \over 1 -r_\pi }", r"\frac{1}{1 - r_\pi}")
    )
    lo, hi = (e.subs({Es: E0, ps: p0}) for e in readme_range())
    return [
        in_source(
            "eqs. 13, 15, 16, 18 and 19 and the text as copied",
            LIPARI,
            LIP_13,
            LIP_15,
            LIP_16,
            LIP_18,
            LIP_19,
            *LIP_TEXT,
        ),
        exact(
            "r = m_mu^2/M^2 (their r_pi = (m_mu/m_pi)^2 with m_pi -> M)",
            rdef - m**2 / M**2,
        ),
        exact(
            "the page's F_R,L for K -> mu nu (P = -1) = its F_mu+R, F_mu+L",
            sum(
                (sp.simplify(o.subs(to_r)) - p_) ** 2
                for o, p_ in zip(ours, page)
            ),
        ),
        exact(
            "= Lipari et al.'s eqs. 18 (F_R) and 19 (F_L), r_pi -> r",
            (page[0] - eq18.subs(rl, r)) ** 2
            + (page[1] - eq19.subs(rl, r)) ** 2,
        ),
        exact(
            "F_R + F_L = eq. 15's 1/(1 - r) on r <= x <= 1 "
            "(the range of kd.flat)",
            (page[0] + page[1] - eq15.subs(rl, r)) ** 2
            + (sp.simplify(lo.subs(to_r)) - r) ** 2
            + (sp.simplify(hi.subs(to_r)) - 1) ** 2,
        ),
        exact(
            "P h~ = eq. 16's helicity, -1 at x = 1",
            sp.simplify((P * ht).subs(to_r)) - eq16.subs(rl, r),
        ),
        in_source(
            "eq. 19 prints F_{pi- -> mu+_R} for the conjugate decay",
            LIPARI,
            r"F_{\pi^- \to \mu^+_R}",
        ),
    ]


def readme_decay_source(EK, Ns, FX, tau):
    lhs, rhs = L.sides(L.parts(L.display(r"Q_X(E) = \sum_s \int_E^\infty"))[0])
    head, rest = rhs.split(r"\int_E^\infty ", 1)
    measure, body = rest.split(r"\thinspace ", 1)
    assert lhs == "Q_X(E)" and head.strip() == r"\sum_s", rhs
    ms, cl, dEK = sp.symbols("m_s c dE_K", positive=True)
    gamma = L.to_sympy(
        L.sides(L.inline(r"\gamma_K = E_K/(m_s c^2)"))[1],
        {"E_K": EK, "m_s": ms, "c": cl},
    )
    weight = sp.diff(L.to_sympy(measure, {"dE_K": dEK, "E_K": EK}), dEK)
    tokens = {
        "E": sp.Symbol("E", positive=True),
        "E_K": EK,
        r"\gamma_K": gamma,
        r"\tau_s": tau,
    }
    return (
        weight,
        L.to_sympy(body, tokens, {"N_s": Ns, r"F_{s\to X}": FX}),
        gamma,
    )


PERSOURCE_PIN = r"E\thinspace Q_X(E) = \sum_s \int_{\ln E}^\infty"


def readme_persource(EK, E, N, T, F, tau, gamma):
    rel = relations(PERSOURCE_PIN)
    rhs = rel[r"E\thinspace Q_X(E)"]
    head, rest = rhs.split(r"\int_{\ln E}^\infty ", 1)
    assert head.strip() == r"\sum_s" and rest.endswith(r" d\ln E_K"), rhs
    integrand = L.to_sympy(
        rest[: -len(r" d\ln E_K")],
        {"E_K": EK, "E": E, r"\gamma_K": gamma, r"\tau_s": tau},
        {"N_s": N, r"T_{s\to X}": T},
    )
    Tx = L.to_sympy(rel["T(x)"], {"x": x}, {"F": F})
    return integrand, Tx


@derivation("kd.persource")
def check_persource():
    """E Q_X per d ln E_K: the page's Q_X (dE_K/E_K = d ln E_K) times E, with
    T(x) = x F(x)."""
    EK, E, tau = sp.symbols("E_K E tau_s", positive=True)
    N, F, T = sp.Function("N_s"), sp.Function("F"), sp.Function("T")
    weight, body, gamma = readme_decay_source(EK, N, F, tau)

    integrand, Tx = readme_persource(EK, E, N, T, F, tau, gamma)
    per_lnE = integrand.replace(T, lambda a: Tx.subs(x, a))
    return [
        exact(
            "E Q_X: the per-ln-E integrand = E E_K times the page's Q_X "
            "integrand per dE_K",
            per_lnE - E * EK * weight * body,
        ),
    ]


GRID_PIN = r"E_iQ_X(E_i) = "


def readme_grid(Ej, N, gj, tau, Tk, D):
    rel = relations(GRID_PIN)
    rhs = rel["E_iQ_X(E_i)"]
    pre, summand = rhs.split(r"\sum_s\sum_j ")
    summand = parse(
        summand,
        {r"T_{s\to X,\thinspace k}": Tk},
        {"E_j": Ej, r"\gamma_j": gj, r"\tau_s": tau},
        {"N_s": N},
    )
    return (
        (L.to_sympy(pre, {r"\Delta": D}) if pre.strip() else sp.Integer(1)),
        summand,
    )


@derivation("kd.grid")
def check_grid():
    """On the grid E_j = e^(j Delta), with x_k = E_i/E_j = e^(-k Delta)
    (k = j - i), Delta times the sum is the rectangle rule in ln E_K. This rule
    keeps the products' number and energy per decay exactly."""
    D, tau, gam = sp.symbols("Delta tau_s gamma_j", positive=True)
    i, j, kk = sp.symbols("i j k", integer=True)
    Ej, EK, E = sp.symbols("E_j E_K E", positive=True)
    N, T = sp.Function("N_s"), sp.Function("T")
    Tk = sp.Symbol("T_k")
    grid = lambda n: L.to_sympy(
        L.sides(L.inline(r"E_j = e^{j\Delta}"))[1], {"j": n, r"\Delta": D}
    )
    xk = relations(GRID_PIN)[r"x_k"]
    xk_e = L.to_sympy(xk[0], {"k": kk, r"\Delta": D})
    xk_r = L.to_sympy(xk[1], {"E_i": grid(i), "E_j": grid(j)})
    pre, summand = readme_grid(Ej, N, gam, tau, Tk, D)
    integrand, Tx = readme_persource(
        EK, E, N, T, sp.Function("F"), tau, sp.Symbol("gamma_K", positive=True)
    )
    at_node = integrand.subs(
        {EK: Ej, sp.Symbol("gamma_K", positive=True): gam}
    ).replace(T, lambda a: Tk)
    J, K = 4, 3
    w = sp.symbols(f"w0:{J}", positive=True)
    T_ = sp.symbols(f"t0:{K}", positive=True)
    xs = [sp.exp(-n * D) for n in range(K)]
    Eg = [grid(n) for n in range(-K, J)]
    src = {
        n: pre * sum(T_[jj - n] * w[jj] for jj in range(J) if 0 <= jj - n < K)
        for n in range(-K, J)
    }
    number = D * sum(src.values()) - (D * sum(T_)) * (D * sum(w))
    energy = D * sum(Eg[n + K] * src[n] for n in src) - (
        D * sum(a * b for a, b in zip(xs, T_))
    ) * (D * sum(grid(n) * w[n] for n in range(J)))
    return [
        exact(
            "x_k = e^(-k Delta) = E_i/E_j on the grid E_j = e^(j Delta) "
            "GeV, k = j - i",
            (xk_e.subs(kk, j - i) - xk_r) ** 2,
        ),
        exact(
            "the summand = the per-ln-E integrand at E_K = E_j "
            "(gamma_j, T at x_k)",
            summand - at_node,
        ),
        exact(
            "Delta in front: the rectangle rule in ln E_K on the grid of "
            "step Delta",
            pre - D,
        ),
        exact(
            "number: Delta sum_i E_i Q_i "
            "= (Delta sum_k T_k)(Delta sum_j E_j N_j/(gamma_j tau_s))",
            sp.expand(number),
        ),
        exact(
            "energy: Delta sum_i E_i E_i Q_i "
            "= (Delta sum_k x_k T_k)(Delta sum_j E_j E_j N_j/(gamma_j tau_s))",
            sp.expand(energy),
        ),
    ]


NODE_PIN = (
    r"\int_{x_a}^{x_b} \frac{M}{2p^\ast}\left(w_g + "
    r"w_G\thinspace\tilde h\right) dx = "
)
NODE_E_PIN = (
    r"\int_{x_a}^{x_b} \frac{M}{2p^\ast}\left(w_g + "
    r"w_G\thinspace\tilde h\right) x\thinspace dx = "
)
WG, WGG, XA, XB = sp.symbols("w_g w_G x_a x_b", positive=True)


def readme_node(pin, ht):
    left, right = L.sides(L.display(pin))
    head, integrand = left.split(r"\int_{x_a}^{x_b} ")
    assert head == "", left
    integrand = integrand.removesuffix(" dx").removesuffix(r"\thinspace")
    tokens = {
        "M": M,
        r"p^\ast": ps,
        r"E^\ast": Es,
        "m": m,
        "w_g": WG,
        "w_G": WGG,
        "x_a": XA,
        "x_b": XB,
        "x": x,
    }
    return (
        parse(integrand, {r"\tilde h": ht}, tokens),
        L.to_sympy(right.rstrip(".,"), tokens),
    )


@derivation("kd.node")
def check_node():
    """The bin integrals of a node's flat spectrum M/(2p*) (w_g + w_G h~), and
    of x times it, in closed form."""
    ht = readme_htilde()
    out = []
    for name, pin in (("number", NODE_PIN), ("energy", NODE_E_PIN)):
        integrand, closed = readme_node(pin, ht)
        exact_int = sp.integrate(sp.expand(integrand), (x, XA, XB))
        out.append(
            exact(
                f"{name}: int over [x_a, x_b] = the page's closed form",
                exact_int - closed,
            )
        )
    out.append(
        Result(
            "the energy integrand is x times the number's",
            sp.simplify(
                readme_node(NODE_E_PIN, ht)[0] / readme_node(NODE_PIN, ht)[0]
                - x
            )
            == 0,
            "as written",
        )
    )
    return out


WEIGHTS_PIN = (
    r"w_g = \tfrac12\mathcal B\thinspace g(E^\ast_n)\thinspace\omega_n"
)


def readme_weights(sign):
    rel = relations(WEIGHTS_PIN)
    Bc, om, En = sp.symbols("B omega_n E_n", positive=True)
    tokens = {r"\mathcal B": Bc, r"\omega_n": om, r"E^\ast_n": En}
    funcs = {"g": lambda a: g_, "G": lambda a: G_}
    return (
        L.to_sympy(rel["w_g"], tokens, funcs),
        L.to_sympy(rel["w_G"], tokens, funcs, sign),
        Bc,
        om,
    )


@derivation("kd.weights")
def check_weights():
    """With w_g = B g omega/2 and w_G = +-B G omega/2, the node densities are
    the quadrature of B F_R,L. Twice w_g and no w_G give B F. A two-body node
    (g omega = 1, G = P g) gives B times Lipari et al.'s spectra (kd.lipari)."""
    ht = readme_htilde()
    out = []
    node = lambda wg, wG: M / (2 * ps) * (wg + wG * ht)
    assert (
        sp.simplify(
            readme_node(NODE_PIN, ht)[0].subs({WG: g_, WGG: G_}) - node(g_, G_)
        )
        == 0
    )
    for sign, n in ((1, "R"), (-1, "L")):
        wg, wG, Bc, om = readme_weights(sign)
        out.append(
            exact(
                f"{n}: the node's density = B omega_n (M/2) "
                f"(g {'+-'[sign < 0]} G h~)/(2p*), the F_{n} integrand",
                node(wg, wG) - Bc * om * readme_F(sign, g_, G_, ht),
            )
        )
    wg, wG, Bc, om = readme_weights(1)
    out.append(
        exact(
            "another product: 2 w_g and no w_G give B omega_n (M/2) "
            "g/p*, the F integrand",
            node(2 * wg, 0) - Bc * om * readme_F(None, g_, G_, ht),
        )
    )
    r = sp.Symbol("r", positive=True)
    E0, p0 = readme_two_body()
    P = readme_P()
    htwo = readme_htilde(E0, p0)
    two = [
        (M / (2 * p0) * (w1 + w2 * htwo)).subs({g_: 1 / om, G_: P / om})
        for w1, w2 in (readme_weights(1)[:2], readme_weights(-1)[:2])
    ]
    lip = readme_lipari(r)
    out.append(
        exact(
            "two-body (g omega_n = 1, G = P g): B times the page's "
            "F_mu+R, F_mu+L of K -> mu nu",
            sum(
                (sp.simplify(t.subs(m, M * sp.sqrt(r))) - Bc * l_) ** 2
                for t, l_ in zip(two, lip)
            ),
        )
    )
    return out
