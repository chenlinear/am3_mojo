"""Derivation checks of the Decays section of charm/README.md (the decays of the
charm hadrons) against their sources:
  - the PDG 2026 listings (PDF files), transcribed with their pages in
    pdg_charm.py: the decay modes of D+, D0, Ds+ and Lambda_c+, the inclusive
    e+ rates, the tau's decay parameters and the decays of the short-lived
    products. The tau's decay modes, the form-factor ratios r_V and r_2 and
    the I(J^P) of the pole states are only on the page (their listings:
    PDG_TAU, PDG_C, PDG_POLES). The checks read all of these from the text of
    the PDF pages. They find each row of a decay table on the page that its
    transcription cites, with its number, particles, fraction and errors. The
    text of the PDF does not hold the bars of the antiparticles
  - Ablikim et al. (BESIII 2015), TeX source of arXiv:1508.07560v1: the modified
    pole (eq. II.4) and its alpha in Tables XIII and XV (D -> K 0.309, D -> pi
    0.279) and in the text (eqs. VI.25-26: 0.310, 0.279)
  - Richman & Burchat (1995), the full preprint UCSB-HEP-95-08 in
    knowledge/papers/ (PostScript, because the arXiv entry has only the abstract
    and the contents), transcribed below (RB_*): the currents (eqs. 81-86), the
    pole form (eq. 88), the quantum numbers of the poles (pp. 73-74) and the
    P -> V distribution (eqs. 113, 115-116). No check reads this file, because
    the PDF reader does not read PostScript
  - Meinel (2017), TeX source of arXiv:1611.09696v2 (Lambda_c -> Lambda): the
    z expansion (eq. 3) with its t_+ and pole masses (text), the nominal fit
    (Table IV) and its supplemental file
  - Meinel (2018), TeX source of arXiv:1712.05783v4 (Lambda_c -> N): the
    helicity form factors (eqs. 1-2, 5-7), the z expansion (eqs. 10-13), the
    pole states (Table IV), the nominal fit (Table V) and its supplemental file,
    the differential rate (eq. 17) and B(Lambda_c -> n l+ nu) (eqs. 20-21).

key() gives the final-state keys of tests/support/code_decays.py
(tests/unit/test_added_processes.py, kaons/multibody_strangeness.py).

Run from the repository root:
  .venv/bin/python tests/literature_checks/common/run.py charm_decays
"""

import decimal, functools, re

import mpmath as mp
import sympy as sp

import latex
import mojo_constants
import pdf
import pdg_charm as PDG
from verify import (
    PDG_C,
    RB,
    Entry,
    Result,
    absent,
    derivation,
    dirac,
    exact,
    in_pdf,
    in_pdf_pattern,
    in_source,
    mdot,
    rng,
    rounds_to,
    slash,
    worst_of,
)

PAGE = "charm"
L = latex.page(PAGE)

BESIII = "arXiv-1508.07560v1.tar.gz"  # Ablikim et al. 2015
MEINEL17 = "arXiv-1611.09696v2.tar.gz"  # Meinel 2017, Lambda_c -> Lambda
MEINEL18 = "arXiv-1712.05783v4.tar.gz"  # Meinel 2018, Lambda_c -> N
PDG_TAU = "PDF PDG-2026_listing_tau.pdf"
PDG_SHORT = (
    "PDF PDG-2026_listing_eta.pdf, _eta-prime-958.pdf, "
    "_omega-782.pdf, _phi-1020.pdf, _rho-770.pdf, _K-star-892.pdf, "
    "_f0-980.pdf, _a1-1260.pdf, _lambda.pdf, _sigma-plus.pdf, "
    "_sigma-zero.pdf, _sigma-minus.pdf, _xi-zero.pdf, _xi-minus.pdf"
)
PDG_POLES = (
    "PDF PDG-2026_listing_D-star-2010-plus-minus.pdf, "
    "_D0-star-2300.pdf, _D1-2420.pdf, _Ds-star-plus-minus.pdf, "
    "_Ds0-star-2317-plus-minus.pdf, _Ds1-2460-plus-minus.pdf"
)

# common/inventory.py reads the equations of this module from this list.
INVENTORY = [
    Entry(
        "cd.source",
        r"E\thinspace Q_X(E) = \sum_s \int_E^\infty",
        "derived",
        "the kaon decays' source, per unit ln E: the decays counted",
        file=PAGE,
    ),
    Entry(
        "cd.grid",
        r"E_i\thinspace Q_X(E_i) = \Delta\sum_s\sum_j",
        "derived",
        "the source on the logarithmic grids (sum over ln E_C); number and "
        "energy kept",
        file=PAGE,
    ),
    Entry(
        "cd.semileptonic",
        r"every exclusive mode above 0.1% that no other mode contains",
        "transcribed",
        "PDG 2026 semileptonic modes (pdg_charm.py); Meinel 2018, eqs. 20-21",
        PDG_C + ", TeX " + MEINEL18,
        file=PAGE,
    ),
    Entry(
        "cd.leptonic",
        r"$\mathrm D^+$ and $\mathrm D_s^+$ $\to \mu^+\nu$, $\tau^+\nu$",
        "transcribed",
        "PDG 2026, D+- and Ds+- listings",
        "PDF PDG-2026_listing_D-plus-minus.pdf, _Ds-plus-minus.pdf",
        file=PAGE,
    ),
    Entry(
        "cd.hadronic",
        r"every mode above 0.5%, renormalized to the rest of the width",
        "transcribed",
        "PDG 2026 hadronic modes (K0S x 2, overlap subtractions; pdg_charm.py)",
        PDG_C,
        file=PAGE,
    ),
    Entry(
        "cd.k0s",
        r"$\Gamma(\mathrm K^0) = 2\Gamma(\mathrm K^0_\mathrm S)$",
        "transcribed",
        "PDG 2026, D+- listing p. 2 and D0 listing p. 15 (decay table headers)",
        "PDF PDG-2026_listing_D-plus-minus.pdf, _D-zero.pdf, "
        "_Ds-plus-minus.pdf",
        file=PAGE,
    ),
    Entry(
        "cd.coverage",
        r"The hadronic modes cover 60–78% of the rates before the "
        r"renormalization",
        "derived",
        "sums of the PDG 2026 branching ratios of the hadronic modes",
        PDG_C,
        file=PAGE,
    ),
    Entry(
        "cd.summary",
        r"| Scale factor of the semileptonic modes |",
        "derived",
        "the rules applied to PDG 2026's modes and inclusive e+ rates "
        "(pdg_charm.py) and Meinel 2018, eqs. 20-21",
        PDG_C + ", TeX " + MEINEL18,
        file=PAGE,
    ),
    Entry(
        "cd.counts",
        r"| Hadronic modes | 21 | 29 | 30 | 32 |",
        "derived",
        "the modes the rules give (PDG 2026)",
        PDG_C,
        file=PAGE,
    ),
    Entry(
        "cd.sl_table",
        r"| Parent | Mode | $\mathcal B_\mathrm e$ | $\mathcal B_\mu$ | PDG "
        r"2026 | Matrix element |",
        "transcribed",
        "PDG 2026 semileptonic modes (pdg_charm.py) and form factors; "
        "Ablikim et al. 2015, Tables XIII, XV; Meinel 2018, eqs. 20-21",
        PDG_C + ", TeX " + BESIII + ", TeX " + MEINEL18,
        file=PAGE,
    ),
    Entry(
        "cd.trace",
        r"\vert\mathcal M\vert^2_{\rm sum} = "
        r"8\left[2(p_\nu\cdot J_r)(p_\ell\cdot J_r)",
        "derived",
        "V-A trace with explicit Dirac matrices (any complex current)",
        file=PAGE,
    ),
    Entry(
        "cd.pol",
        r"\vert\mathcal M\vert^2(s) = \tfrac12\thinspace"
        r"\vert\mathcal M\vert^2_{\rm sum}(p_\ell \to p_\ell + m_\ell s)",
        "derived",
        "V-A trace with explicit Dirac matrices (the spin projector of the l+)",
        file=PAGE,
    ),
    Entry(
        "cd.ppcurrent",
        r"$H = f_+(t)(p + p') + f_-(t)(p - p')$",
        "transcribed",
        "Richman & Burchat 1995, eqs. 81-82 (p. 73)",
        RB,
        file=PAGE,
    ),
    Entry(
        "cd.fminus",
        r"$f_- = (f_0 - f_+)(M^2 - m^2)/t$",
        "rearranged",
        "Richman & Burchat 1995, eq. 83",
        RB,
        file=PAGE,
    ),
    Entry(
        "cd.formfactors",
        r"f_+(t) = \frac{1}{(1 - t/m_{\rm p}^2)(1 - \alpha t/m_{\rm p}^2)}",
        "transcribed",
        "Ablikim et al. 2015 (BESIII), eq. II.4, Tables XIII and XV, "
        "eqs. VI.25-26; Richman & Burchat 1995, eqs. 81-83, 88",
        "TeX " + BESIII + ", " + RB,
        file=PAGE,
    ),
    Entry(
        "cd.rb85",
        r"\langle\mathrm V\vert V^\mu - A^\mu\vert\mathrm P\rangle = ",
        "transcribed",
        "Richman & Burchat 1995, eqs. 85-86 (pp. 73-74)",
        RB,
        file=PAGE,
    ),
    Entry(
        "cd.pv",
        r"V(t) = \frac{r_V}{1 - t/m_V^2}",
        "transcribed",
        "Richman & Burchat 1995, eq. 88 (n = 1) and p. 87 (r_V, r_2); "
        "PDG 2026 semileptonic form factors",
        RB,
        file=PAGE,
    ),
    Entry(
        "cd.a0",
        r"$A_0(0) = [(M + m) - (M - m)r_2]/(2m)$",
        "derived",
        "Richman & Burchat 1995, eq. 86 with A_0(0) = A_3(0) (p. 74)",
        RB,
        file=PAGE,
    ),
    Entry(
        "cd.pv_result",
        r"\sum_\varepsilon\vert\mathcal M\vert^2_{\rm sum} = 2(q^2 "
        r"- m_\ell^2)",
        "derived",
        "V-A trace of Richman & Burchat's eq. 85; their eqs. 113, 115-116 "
        "(lepton mass terms derived)",
        RB,
        file=PAGE,
    ),
    Entry(
        "cd.poles",
        r"Richman & Burchat assign $J^P = 1^-$ to $f_+$ and $V$",
        "model",
        "Richman & Burchat 1995, pp. 73-75; Meinel 2018, Table IV; PDG 2026 "
        "I(J^P) of the states",
        RB + ", TeX " + MEINEL18 + ", " + PDG_POLES,
        file=PAGE,
    ),
    Entry(
        "cd.bcurrent",
        r"J^\mu = \bar u_\mathrm B\left[F\gamma^\mu + aP^\mu + bq^\mu",
        "rearranged",
        "Meinel 2018, eqs. 1-2 (Detmold, Lehner & Meinel 2015, eqs. 3-5)",
        "TeX " + MEINEL18,
        file=PAGE,
    ),
    Entry(
        "cd.zexp",
        r"f(q^2) = "
        r"\frac{a_0^f + a_1^fz + a_2^fz^2}{1 - q^2/(m_{\rm pole}^f)^2}",
        "transcribed",
        "Meinel 2017, eq. 3, text and Table IV; Meinel 2018, eqs. 10-13, "
        "Tables IV-V; supplemental files",
        "TeX " + MEINEL17 + ", TeX " + MEINEL18,
        file=PAGE,
    ),
    Entry(
        "cd.zw",
        r"c = \frac{(M - m_\mathrm B)\thinspace w\left[",
        "derived",
        "the z expansion with g_+ and g_perp sharing a_0 and the pole "
        "(Meinel 2018, eq. 7)",
        "TeX " + MEINEL18,
        file=PAGE,
    ),
    Entry(
        "cd.bilinear",
        r"\sum\vert\mathcal M\vert^2 = "
        r"\tfrac12 G_F^2\vert V_{cq}\vert^2\thinspace W",
        "derived",
        "V-A trace of Meinel's current with explicit Dirac matrices",
        file=PAGE,
    ),
    Entry(
        "cd.onshell",
        r"$P^2 = 2(M^2 + m_\mathrm B^2) - q^2$",
        "standard",
        "kinematics (baryons on shell)",
        file=PAGE,
    ),
    Entry(
        "cd.free_quark",
        r"$W = 256\thinspace(p\cdot p_\ell)(p'\cdot p_\nu)$",
        "derived",
        "the bilinear form with all form factors 1 "
        "(the free-quark V-A current)",
        file=PAGE,
    ),
    Entry(
        "cd.lc_rate",
        r"Integrated over the lepton energy at fixed $q^2$, $W$ gives "
        r"Meinel's differential rate",
        "derived",
        "Meinel 2018, eq. 17, from the README's W (numerically, 30 digits)",
        "TeX " + MEINEL18,
        file=PAGE,
    ),
    Entry(
        "cd.two_body",
        r"$E^\ast = (M^2 + m^2 - m_b^2)/(2M)$",
        "standard",
        "two-body kinematics",
        file=PAGE,
    ),
    Entry(
        "cd.phase_space",
        r"g(E) \propto p\thinspace R_{n-1}(m_{\rm rec})",
        "standard",
        "n-body phase space (its recursion over two-body phase spaces)",
        file=PAGE,
    ),
    Entry(
        "cd.kallen",
        r"$\lambda(a, b, c) = a^2 + b^2 + c^2 - 2ab - 2bc - 2ca$",
        "standard",
        "two-body kinematics (Kallen function)",
        file=PAGE,
    ),
    Entry(
        "cd.tau_pol",
        r"The $\tau^+$ is left-handed in the parent frame.",
        "derived",
        "V-A trace with explicit Dirac matrices (angular momentum, as kd.W)",
        file=PAGE,
    ),
    Entry(
        "cd.tau_decays",
        r"It decays by its eleven modes above 0.5%, renormalized.",
        "transcribed",
        "PDG 2026, tau listing pp. 6-13 (basis modes and their footnote)",
        PDG_TAU,
        file=PAGE,
    ),
    Entry(
        "cd.tau_table",
        r"| Mode | Branching ratio | PDG 2026 | Angular distribution |",
        "transcribed",
        "PDG 2026, tau listing pp. 6-11 (basis modes, charge conjugated)",
        PDG_TAU,
        file=PAGE,
    ),
    Entry(
        "cd.tau_ang",
        r"\frac{dN}{d\cos\theta} = "
        r"\frac{1 + a\thinspace\mathcal P\cos\theta}{2}",
        "derived",
        "V-A traces of tau+ -> h+ anti-nu (spin 0 and 1); PDG 2026 chirality "
        "parameters (tau listing pp. 88-89)",
        PDG_TAU,
        file=PAGE,
    ),
    Entry(
        "cd.michel",
        r"\frac{dN_\ell}{dx} = 2x^2(3 - 2x)",
        "derived",
        "V-A trace of tau+ -> l+ nu anti-nu; Michel parameters "
        "(PDG 2026, tau listing pp. 83-87)",
        PDG_TAU,
        file=PAGE,
    ),
    Entry(
        "cd.tau_frame",
        r"The $\tau^+$ decays in its parent's frame instead, with its "
        r"polarization.",
        "derived",
        "the polarised tau's decays are not isotropic (V-A trace)",
        file=PAGE,
    ),
    Entry(
        "cd.tau_boost",
        r"E = \gamma_\tau\left(E' + \beta_\tau p'\cos\theta\right)",
        "standard",
        "Lorentz boost; two-body kinematics of D(s)+ -> tau+ nu",
        file=PAGE,
    ),
    Entry(
        "cd.flat",
        r"is spread uniformly over $x$ between $(E^\ast - p^\ast)/M$ and "
        r"$(E^\ast + p^\ast)/M$",
        "derived",
        "kinematics (isotropic decay, ultra-relativistic parent)",
        file=PAGE,
    ),
    Entry(
        "cd.bins",
        r"\Delta\thinspace T(x_k) = "
        r"\frac{\mathcal E_k - x_{k+1}\mathcal N_k}{x_k - x_{k+1}}",
        "model",
        "the tables' shares of the bins (number and energy kept)",
        file=PAGE,
    ),
    Entry(
        "cd.short_lived",
        r"gives each its PDG 2026 modes of 0.5% and above, renormalized",
        "transcribed",
        "PDG 2026 listings of the short-lived products "
        "(pdg_charm.SHORT_LIVED); isospin",
        PDG_SHORT,
        file=PAGE,
    ),
    Entry(
        "cd.cascade",
        r"F_{s\to X}(x) = F^{\rm direct}_ {s\to X}(x) + \sum_Y \int_x^1",
        "derived",
        "kinematics: light-cone fractions multiply (isotropic decays)",
        file=PAGE,
    ),
    Entry(
        "cd.conv",
        r"T_{s\to X}(x_k) = T^{\rm direct}_ {s\to X}(x_k) + \Delta\sum_Y",
        "derived",
        "the cascade on the grid (number and energy kept)",
        file=PAGE,
    ),
    Entry(
        "cd.aligned",
        r"but their decays into spinless products are even in "
        r"the polar angle",
        "derived",
        "angular distribution of a polarised vector meson's decay into "
        "spinless products",
        file=PAGE,
    ),
]
ALSO = {
    "cd.source": (
        r"n_s = E_CN_s",
        r"T_{s\to X}(x) = x\thinspace F_{s\to X}(x)",
    ),
    "cd.formfactors": (r"f_0(t) = \frac{1}{1 - t/m_0^2}",),
    "cd.rb85": (r"A_3 = \frac{(M + m)A_1 - (M - m)A_2}{2m}",),
    "cd.pv": (
        r"A_1(t) = \frac{1}{1 - t/m_A^2}",
        r"A_2(t) = \frac{r_2}{1 - t/m_A^2}",
        r"A_0(t) = \frac{A_0(0)}{1 - t/m_0^2}",
    ),
    "cd.pv_result": (r"H_t = \frac{2Mp_\mathrm VA_0}{\sqrt{q^2}}",),
    "cd.bcurrent": (
        r"P = p + p'",
        r"q = p - p',\qquad s_\pm",
        r"s_\pm = (M \pm m_\mathrm B)^2 - q^2",
        r"F = f_\perp",
        r"G = g_\perp",
        r"a = \frac{(M + m_\mathrm B)(f_+ - f_\perp)}{s_+}",
        r"b = (M - m_\mathrm B)\left[\frac{f_0 - f_+}{q^2} - "
        r"\frac{a}{M + m_\mathrm B}\right]",
        r"c = \frac{(M - m_\mathrm B)(g_+ - g_\perp)}{s_-}",
        r"d = (M + m_\mathrm B)\left[\frac{g_0 - g_+}{q^2} - "
        r"\frac{c}{M - m_\mathrm B}\right]",
    ),
    "cd.zexp": (
        r"z = \frac{\sqrt{t_+ - q^2} - \sqrt{t_+ - t_0}}"
        r"{\sqrt{t_+ - q^2} + \sqrt{t_+ - t_0}}",
        r"t_0 = (M - m_\mathrm B)^2",
    ),
    "cd.zw": (
        r"w = \frac{z}{s_-} = "
        r"\frac{1}{\left(\sqrt{t_+ - q^2} + \sqrt{t_+ - t_0}\right)^2}",
    ),
    "cd.bilinear": (
        r"W = K_g\thinspace p_\ell\cdot p_\nu + K_{PP}",
        r"K_{PP} = 32\left[F^2 + G^2",
        r"K_{qq} = -32\left[",
        r"K_S = -64\left[",
        r"K_A = -128\thinspace FG",
        r"K_g = -16\left[4Mm_\mathrm B",
    ),
    "cd.phase_space": (
        r"m_{\rm rec}^2 = M^2 + m^2 - 2ME",
        r"R_2(m) = \frac{\lambda^{1/2}(m^2, m_1^2, m_2^2)}{m^2}",
        r"R_k(m) = \int dm'\thinspace 2m'\thinspace "
        r"R_2(m; m_1, m')\thinspace R_{k-1}(m')",
    ),
    "cd.tau_ang": (
        r"a_\pi = a_\mathrm K = -1",
        r"a_\rho = "
        r"-\frac{m_\tau^2 - 2m_\rho^2}{m_\tau^2 + 2m_\rho^2}",
    ),
    "cd.michel": (
        r"a_\ell = \frac{2x - 1}{3 - 2x}",
        r"\frac{dN_\nu}{dx} = 12x^2(1 - x)",
        r"a_\nu = -1",
    ),
    "cd.tau_boost": (r"\gamma_\tau = \frac{M^2 + m_\tau^2}{2Mm_\tau}",),
    "cd.conv": (r"x_jx_{k-j} = x_k",),
}

SPECIES = ("D+", "D0", "Ds+", "Lambda_c+")


def key(names):
    """K0 and anti-K0 give the same key (the code's X_K0)."""
    return tuple(sorted("K0" if n == "K0bar" else n for n in names))


def rat(x):
    """The floats of pdg_charm are exact as printed, so repr gives the exact
    value."""
    return sp.Rational(repr(x))


def printed(cell, value):
    return rounds_to(
        value, re.match(r"\s*(-?[\d.]+(?:[eE][-+]?\d+)?)", cell).group(1)
    )


def gamma_number(label):
    return int(re.match(r"Gamma(\d+)", label).group(1))


# --- Richman & Burchat (1995), UCSB-HEP-95-08, transcribed from the PostScript
def RB_86(M, mV, A1, A2):
    return (M + mV) / (2 * mV) * A1 - (M - mV) / (2 * mV) * A2


def RB_113(c, Hp, Hm, H0):
    """This is eq. 113 for D decays (eta = -1), integrated over theta_V and
    chi, over the common factor 4/3."""
    return (1 + c) ** 2 * Hp**2 + (1 - c) ** 2 * Hm**2 + 2 * (1 - c**2) * H0**2


def RB_helicity(M, mV, q2, pV, V, A1, A2):
    """These are eqs. 115-116."""
    return (
        (M + mV) * A1 - 2 * M * pV / (M + mV) * V,
        (M + mV) * A1 + 2 * M * pV / (M + mV) * V,
        ((M**2 - mV**2 - q2) * (M + mV) * A1 - 4 * M**2 * pV**2 / (M + mV) * A2)
        / (2 * mV * sp.sqrt(q2)),
    )


SOURCE_PIN = r"E\thinspace Q_X(E) = \sum_s \int_E^\infty"


def readme_source(E, EC, gC, tau, N, F):
    disp = L.display(SOURCE_PIN)
    lhs, rhs = L.sides(L.parts(disp)[0])
    assert lhs == r"E\thinspace Q_X(E)", lhs
    head, rest = rhs.split(r"\int_E^\infty ", 1)
    assert head.strip() == r"\sum_s", head
    measure, body = rest.split(r"\thinspace", 1)
    dEC, x, Nsym = (
        sp.Symbol("dE_C", positive=True),
        sp.Symbol("x", positive=True),
        sp.Symbol("N"),
    )
    weight = sp.diff(L.to_sympy(measure, {"dE_C": dEC, "E_C": EC}), dEC)
    n_l, n_r = L.sides(L.part(disp, "n_s ="))
    assert n_l == "n_s", n_l
    n_of = L.to_sympy(n_r, {"E_C": EC, "N_s": Nsym})
    t_l, t_r = L.sides(L.part(disp, r"T_{s\to X}(x) ="))
    assert t_l == r"T_{s\to X}(x)", t_l
    T_of = L.to_sympy(t_r, {"x": x}, {r"F_{s\to X}": F})
    n_fun = lambda a: n_of.subs({EC: a, Nsym: N(a)}, simultaneous=True)
    T_fun = lambda a: T_of.subs(x, a)
    integrand = L.to_sympy(
        body,
        {"E": E, "E_C": EC, r"\gamma_C": gC, r"\tau_s": tau},
        {"n_s": n_fun, r"T_{s\to X}": T_fun},
    )
    return weight, integrand, n_fun, T_fun


@derivation("cd.source")
def check_source():
    """The source per unit ln E counts the decays: N_s dE_C hadrons decay at
    1/(gamma tau) and make F dx products."""
    E, EC, gC, tau = sp.symbols("E E_C gamma_C tau_s", positive=True)
    N, F = sp.Function("N_s"), sp.Function("F")
    weight, integrand, _, _ = readme_source(E, EC, gC, tau, N, F)
    # dx/dE = 1/E_C gives the factor 1/E_C. The source is per unit ln E, so it
    # has the factor E.
    counted = E * N(EC) / (gC * tau) * F(E / EC) / EC
    rate = L.to_sympy(
        L.inline(r"1/(\gamma_C\tau_s)"), {r"\gamma_C": gC, r"\tau_s": tau}
    )
    M, m, mb = sp.symbols("M m m_b", positive=True)
    Es = (M**2 + m**2 - mb**2) / (2 * M)
    xmax = (Es + sp.sqrt(Es**2 - m**2)) / M
    gen = rng(11)
    below = all(
        xmax.subs(
            {
                M: 2,
                m: sp.Rational(gen.randint(1, 9), 10),
                mb: sp.Rational(gen.randint(1, 9), 10),
            }
        )
        < 1
        for _ in range(10)
    )
    return [
        exact(
            "E Q_X(E) = E x the decays counted per unit energy "
            "(any N_s, F; integrands in E_C)",
            weight * integrand - counted,
        ),
        exact(
            "the rate 1/(gamma_C tau_s) is the time-dilated decay rate",
            rate - 1 / (gC * tau),
        ),
        exact(
            "the integral from E_C = E: a product's x = E/E_C reaches 1 "
            "only against a massless partner",
            sp.simplify(
                xmax.subs(mb, 0).subs(M, m + sp.Symbol("d", positive=True))
            )
            - 1,
        ),
        Result(
            "and stays below 1 otherwise (10 random two-body decays)",
            below,
            "all",
        ),
    ]


GRID_PIN = r"E_i\thinspace Q_X(E_i) = \Delta\sum_s\sum_j"


def readme_grid(T, n, Ei, Ej, gj, tau):
    lhs, rhs = L.sides(L.display(GRID_PIN))
    assert lhs == r"E_i\thinspace Q_X(E_i)", lhs
    head = r"\Delta\sum_s\sum_j "
    assert rhs.startswith(head), rhs
    return L.to_sympy(
        rhs[len(head) :],
        {"E_i": Ei, "E_j": Ej, r"\gamma_j": gj, r"\tau_s": tau},
        {r"T_{s\to X}": T, "n_s": n},
    )


def grid_conservation(summand_of):
    r, D, tau = sp.symbols("r Delta tau", positive=True)
    J, K = 3, 4
    t = sp.symbols(f"t0:{K + 1}")
    w = sp.symbols(f"w0:{J}")
    E = lambda j: r ** (-j)
    g = lambda j: sp.Symbol(f"g{j}", positive=True)

    def T(arg):
        k = sp.simplify(sp.log(arg) / sp.log(r))
        return t[int(k)] if k.is_integer and 0 <= k <= K else 0

    def n(arg):
        j = -sp.simplify(sp.log(arg) / sp.log(r))
        return w[int(j)] * g(int(j)) * tau

    Q = {}
    for i in range(-K, J):
        Q[i] = sum(
            D * summand_of(T, n, E(i), E(j), g(j), tau) for j in range(J)
        )
    number = sum(D * Q[i] for i in Q) - (D * sum(w)) * (D * sum(t))
    energy = sum(D * E(i) * Q[i] for i in Q) - (
        D * sum(w[j] * E(j) for j in range(J))
    ) * (D * sum(r**k * t[k] for k in range(K + 1)))
    return sp.expand(number), sp.expand(energy)


@derivation("cd.grid")
def check_grid():
    """On the logarithmic grids, the source is the sum over ln E_C, and it keeps
    the number and energy of the products."""
    E, EC, gC, tau = sp.symbols("E E_C gamma_C tau_s", positive=True)
    N, F = sp.Function("N_s"), sp.Function("F")
    weight, integrand, n_fun, T_fun = readme_source(E, EC, gC, tau, N, F)
    per_ln = sp.expand(weight * integrand * EC)
    summand = readme_grid(T_fun, n_fun, E, EC, gC, tau)
    out = [
        exact(
            "the grid's summand = the integrand per unit ln E_C "
            "(E_i = E, E_j = E_C; d ln E_C -> Delta)",
            sp.expand(summand) - per_ln,
        )
    ]
    nb, en = grid_conservation(
        lambda T_, n_, Ei, Ej, gj, tau_: readme_grid(T_, n_, Ei, Ej, gj, tau_)
    )
    out += [
        exact(
            "number: Delta sum_i E_i Q_X(E_i) = "
            "(Delta sum_j n_j/(gamma_j tau)) x (Delta sum_k T(x_k))",
            nb,
        ),
        exact(
            "energy: Delta sum_i E_i [E_i Q_X(E_i)] = "
            "(Delta sum_j E_j n_j/(gamma_j tau)) x "
            "(Delta sum_k x_k T(x_k))",
            en,
        ),
    ]
    return out


# Meinel 2018, eqs. 20-21 (in percent)
MEINEL_BR = (
    r"\mathcal{B}(\Lambda_c\to n\, e^+\nu_e)  &=& "
    r"\left( 0.410 \pm 0.026_{\,\rm LQCD}",
    r"\mathcal{B}(\Lambda_c\to n\, \mu^+\nu_\mu)  &=& "
    r"\left( 0.400 \pm 0.026_{\,\rm LQCD}",
)


def meinel_n_rates():
    return [
        sp.Rational(re.search(r"\\left\( ([\d.]+) \\pm", s).group(1)) / 100
        for s in MEINEL_BR
    ]


@functools.cache
def sl_modes(s, thr=sp.Rational(1, 1000)):
    """The rates of Lambda_c -> n l+ nu are Meinel's. PDG lacks some Ds+ mu+
    modes, so the function takes them equal to the e+ modes (pdg None)."""
    out = []
    for md in PDG.DECAYS[s]["semileptonic"]:
        if md["in_sum"] and (rat(md["br"]) > thr or md["swave"]):
            out.append(
                dict(
                    lepton=md["lepton"],
                    hadrons=tuple(
                        f
                        for f in md["fs"]
                        if f not in ("e+", "nu_e", "mu+", "nu_mu")
                    ),
                    br=rat(md["br"]),
                    pdg=md["pdg"],
                    md=md,
                )
            )
    if s == "Lambda_c+":
        for lepton, br in zip(("e", "mu"), meinel_n_rates()):
            out.append(
                dict(lepton=lepton, hadrons=("n",), br=br, pdg=None, md=None)
            )
    if s == "Ds+":
        mu = {m["hadrons"] for m in out if m["lepton"] == "mu"}
        out += [
            dict(m, lepton="mu", pdg=None, md=None)
            for m in out
            if m["lepton"] == "e" and m["hadrons"] not in mu
        ]
    return out


def readme_coverage():
    ln = L.line("of the rates before the renormalization")
    lo, hi = re.search(
        r"The hadronic modes cover (\d+)–(\d+)% of the rates", ln
    ).groups()
    return int(lo), int(hi)


@derivation("cd.coverage")
def check_coverage():
    """The hadronic modes cover 60-78 % of the rates (the sums of their PDG
    branching ratios, rounded)."""
    lo, hi = readme_coverage()
    pct = {
        s: float(sum(rat(md["br"]) for md in PDG.DECAYS[s]["hadronic"]) * 100)
        for s in SPECIES
    }
    got = (round(min(pct.values())), round(max(pct.values())))
    return [
        Result(
            "README's range = the smallest and largest sum of the PDG "
            "2026 branching ratios of the hadronic modes",
            (lo, hi) == got,
            ", ".join(f"{s} {v:.2f} %" for s, v in pct.items()),
        ),
    ]


SUMMARY_HEAD = (
    r"| | $\mathrm D^+$ | $\mathrm D^0$ | $\mathrm D_s^+$ | $\Lambda_c^+$ |"
)


def readme_summary():
    return {row[0]: row[1:] for row in L.table(SUMMARY_HEAD)}


@functools.cache
def summary_values():
    out = {
        k: {}
        for k in (
            "modes",
            "sum_e",
            "incl",
            "scale",
            "sl",
            "lep",
            "lep_gammas",
            "had",
            "sum_had",
            "renorm",
        )
    }
    for s in SPECIES:
        modes = sl_modes(s)
        e = [m for m in modes if m["lepton"] == "e"]
        mu = [m for m in modes if m["lepton"] == "mu"]
        se, smu = sum(m["br"] for m in e), sum(m["br"] for m in mu)
        incl = PDG.INCLUSIVE_E[s]
        scale = rat(incl["br"]) / se
        lep = PDG.DECAYS[s]["leptonic"]
        b_lep = sum((rat(md["br"]) for md in lep), sp.Integer(0))
        had = PDG.DECAYS[s]["hadronic"]
        b_had = sum(rat(md["br"]) for md in had)
        out["modes"][s] = (len(e), len(mu))
        out["sum_e"][s] = se
        out["incl"][s] = (
            rat(incl["br"]),
            gamma_number(incl["pdg"]),
            incl["page"],
        )
        out["scale"][s] = scale
        out["sl"][s] = scale * (se + smu)
        out["lep"][s] = b_lep
        out["lep_gammas"][s] = sorted(gamma_number(md["pdg"]) for md in lep)
        out["had"][s] = len(had)
        out["sum_had"][s] = b_had
        out["renorm"][s] = (1 - scale * (se + smu) - b_lep) / b_had
    return out


def summary_results():
    rows, v = readme_summary(), summary_values()
    out = []

    def row(label, ok_of, detail):
        cells = rows[label]
        ok = len(cells) == 4 and all(
            ok_of(c, s) for c, s in zip(cells, SPECIES)
        )
        out.append(
            Result(f'README row "{label}" = the rules\' values', ok, detail)
        )

    row(
        r"Semileptonic modes, $\mathrm e^+$ and $\mu^+$",
        lambda c, s: (
            tuple(map(int, re.fullmatch(r"(\d+) and (\d+)", c).groups()))
            == v["modes"][s]
        ),
        str(v["modes"]),
    )
    row(
        r"Sum of their $\mathrm e^+$ branching ratios",
        lambda c, s: printed(c, v["sum_e"][s]),
        ", ".join(f"{s} {v['sum_e'][s]}" for s in SPECIES),
    )

    def incl_ok(c, s):
        m = re.fullmatch(r"([\d.]+) \(Γ(\d+), p\. (\d+)\)", c)
        return (
            m is not None
            and (sp.Rational(m.group(1)), int(m.group(2)), int(m.group(3)))
            == v["incl"][s]
        )

    row(
        r"PDG's inclusive $\mathrm e^+$ rate",
        incl_ok,
        str({s: v["incl"][s] for s in SPECIES}),
    )
    row(
        "Scale factor of the semileptonic modes",
        lambda c, s: printed(c, v["scale"][s]),
        ", ".join(f"{s} {float(v['scale'][s]):.6f}" for s in SPECIES),
    )
    row(
        "Semileptonic branching ratio, scaled",
        lambda c, s: printed(c, v["sl"][s]),
        ", ".join(f"{s} {float(v['sl'][s]):.6f}" for s in SPECIES),
    )

    def lep_ok(c, s):
        m = re.fullmatch(r"([\d.]+)(?: \(Γ(\d+) \+ Γ(\d+)\))?", c)
        gs = sorted(int(g) for g in m.groups()[1:] if g)
        return (
            m is not None
            and printed(m.group(1), v["lep"][s])
            and gs == v["lep_gammas"][s]
        )

    row(
        "Leptonic branching ratio",
        lep_ok,
        ", ".join(f"{s} {v['lep'][s]} {v['lep_gammas'][s]}" for s in SPECIES),
    )
    row(
        "Sum of their branching ratios",
        lambda c, s: printed(c, v["sum_had"][s]),
        ", ".join(f"{s} {float(v['sum_had'][s]):.6f}" for s in SPECIES),
    )
    row(
        "Renormalization factor of the hadronic modes",
        lambda c, s: printed(c, v["renorm"][s]),
        ", ".join(f"{s} {float(v['renorm'][s]):.6f}" for s in SPECIES),
    )
    return out


@derivation("cd.summary")
def check_summary():
    """The table of the modes is what the rules make of PDG 2026: counts, sums,
    scale and renormalization factors. Meinel's B(Lambda_c -> n l+ nu) among
    the Lambda_c+ modes is that of his TeX."""
    rates = PDG.INCLUSIVE_E
    notes = [e["note"] for e in rates.values() if "note" in e]
    return [
        in_source(
            "Meinel 2018, eqs. 20-21 as transcribed", MEINEL18, *MEINEL_BR
        ),
        read_rows(
            "the PDF of each listing prints the row of the inclusive e+ "
            "rate: number, name, fraction, error and footnote mark",
            [
                (s, e["pdg"], e["pdg_value"], e["page"])
                for s, e in rates.items()
            ],
        ),
        Result(
            "'br' and 'err' of each inclusive e+ rate are its printed fraction",
            all(same_fraction(e) for e in rates.values()),
            f"{len(rates)} rates",
        ),
        read_quotes(
            "the PDF of the Ds+ listing prints the footnote of its e+ "
            "rate that the note quotes",
            "Ds+",
            notes,
            (),
        ),
    ] + summary_results()


def readme_hadronic_mode_counts():
    return dict(zip(SPECIES, map(int, readme_summary()["Hadronic modes"])))


@derivation("cd.counts")
def check_counts():
    """The numbers of hadronic modes that the README states are those of PDG
    2026 by the README's rules."""
    counts = readme_hadronic_mode_counts()
    pdg = {s: len(PDG.DECAYS[s]["hadronic"]) for s in SPECIES}
    return [
        Result(
            "README's numbers = PDG 2026's modes by the rules (pdg_charm)",
            counts == pdg,
            f"{pdg}",
        ),
    ]


# --- The PDG 2026 listings, read from the text of their PDF pages -------------
# pdg_charm.py and the README hold transcriptions of the listings. The checks
# below find each transcription on the page that it cites.

# The text of the PDF does not hold the bars of the antiparticles, so "bar"
# has no character.
GLYPHS = (
    ("nu_e_bar", "νe"),
    ("nu_e", "νe"),
    ("nu_mu", "νµ"),
    ("nu_tau", "ντ"),
    ("delta xi", "δξ"),
    ("eta'", "η′"),
    ("eta", "η"),
    ("omega", "ω"),
    ("phi", "φ"),
    ("rho", "ρ"),
    ("gamma", "γ"),
    ("pi", "π"),
    ("mu", "µ"),
    ("tau", "τ"),
    ("xi", "ξ"),
    ("Lambda", "Λ"),
    ("Sigma", "Σ"),
    ("Xi", "Ξ"),
    ("K*", "K∗"),
    ("bar", ""),
    ("->", "→"),
    ("+-", "±"),
    ("x 10^", "×10"),
    ("~", "∼"),
)
MARK = r"\[[a-z,]+\]"
FRACTION = re.compile(
    r"(<\s*)?\(?\s*(\d[\d.]*)\s*(?:\+-\s*([\d.]+)|\+([\d.]+)\s*-([\d.]+))?"
    r"\s*\)?\s*(%|x 10\^(-\d+))"
)
LISTED = re.compile(
    r"(<)?\(?(\d[\d.]*)(?:±[\d.]+|\+[\d.]+-[\d.]+)?\)?(%|×10-(\d+))"
)
INPUT = re.compile(r"(Gamma\d+ .+?) = (.+?) \(p(\d+)\)")
WITH_ERROR = (
    r"\((\d[\d.]* (?:\+- [\d.]+|\+[\d.]+ -[\d.]+))\) (%|x 10\^-\d+)"
    r"(?: S=[\d.]+)?"
)
BARE = r"(<\s*)?(\d[\d.]*) ?(%|e-\d+)"
RESONANCES = {
    "B_OMEGA_2PI": ("omega", ["pi+", "pi-"]),
    "B_OMEGA_3PI": ("omega", ["pi+", "pi-", "pi0"]),
    "B_ETA_3PIC": ("eta", ["pi+", "pi-", "pi0"]),
    "B_ETA_3PI0": ("eta", ["pi0", "pi0", "pi0"]),
    "B_PHI_3PI": ("phi", ["pi+", "pi-", "pi0"]),
    "B_PHI_KK": ("phi", ["K+", "K-"]),
    "B_PHI_KSKL": ("phi", ["K0", "K0bar"]),
    "B_ETAP_PIPIETA": ("etap", ["pi+", "pi-", "eta"]),
}
KINDS = ("hadronic", "semileptonic", "leptonic")


def as_listed(text):
    for name, glyph in GLYPHS:
        text = text.replace(name, glyph)
    return pdf.flat(text)


def listed_value(value):
    """A listing prints the footnote mark of a fraction before the fraction."""
    marks = "".join(re.findall(MARK, value))
    return as_listed(marks + re.sub(r"\s*" + MARK, "", value))


def row_pattern(label, value):
    """A listing has its own short name for the resonance of a sub-decay (K0_1
    for K1(1270)0bar). So the pattern takes the mode before the comma and the
    products. The look-ahead stops a row that prints a scale factor or a
    confidence level that the transcription lacks."""
    name = label.split(" ", 1)[1]
    sub = re.fullmatch(r"(.+?), (.+?) -> (.+)", name)
    if sub:
        head = (
            re.escape(as_listed(sub.group(1)))
            + ",[^→]*→"
            + re.escape(as_listed(sub.group(3)))
        )
    else:
        head = re.escape(as_listed(name))
    return head + re.escape(listed_value(value)) + r"(?!S=|CL=)"


@functools.cache
def listed_rows(name, page):
    """A name can start with a digit, so the function splits the rows before
    it removes the spaces. A page can hold a Gamma number in two tables, so
    each number has a list of rows."""
    text = pdf.page_text(name, page)
    if text is None:
        return None
    rows = {}
    for n, body in re.findall(
        r"Γ(\d+)\s(.*?)(?=Γ\d+\s|https://pdg\.lbl\.gov|\Z)", text, re.S
    ):
        rows.setdefault(int(n), []).append(pdf.flat(body))
    return rows


def read_rows(what, rows):
    rows = list(dict.fromkeys(rows))
    lost = []
    for particle, label, value, page in rows:
        name = PDG.listing(particle)
        try:
            got = listed_rows(name, page)
        except IndexError as error:
            return Result(what, False, str(error))
        if got is None:
            return absent(what, name)
        pattern = row_pattern(label, value)
        if not any(
            re.match(pattern, row) for row in got.get(gamma_number(label), ())
        ):
            lost.append(f"{particle} {label} {value} (p. {page})")
    return Result(
        what,
        bool(rows) and not lost,
        f"{len(rows)} rows on their pages"
        if not lost
        else ("not found: " + "; ".join(lost))[:300],
    )


def input_row(particle, text):
    label, value, page = INPUT.fullmatch(text).groups()
    return particle, label, value, int(page)


def mode_rows(s, kind):
    rows = []
    for md in PDG.DECAYS[s][kind]:
        rows.append((s, md["pdg"], md["pdg_value"], md["page"]))
        rows += [input_row(s, text) for text in md.get("inputs", ())]
    return rows


def table_pages(s):
    """Some comments of pdg_charm.py name no page. Such a comment quotes a row
    of one of the pages that pdg_charm.py cites for the decay table."""
    pages = [row[3] for kind in KINDS for row in mode_rows(s, kind)] + [
        limit["page"] for limit in PDG.DECAYS[s]["leptonic_limits"]
    ]
    return range(min(pages), max(pages) + 1)


def fraction(value):
    m = FRACTION.search(value)
    scale = (
        sp.Rational(1, 100)
        if m.group(6) == "%"
        else sp.Integer(10) ** int(m.group(7))
    )
    number = lambda g: None if g is None else sp.Rational(g) * scale
    sym = number(m.group(3))
    return (
        number(m.group(2)),
        sym or number(m.group(4)),
        sym or number(m.group(5)),
    )


def listed_fraction(row):
    m = LISTED.search(row)
    if m is None:
        return None
    scale = (
        sp.Rational(1, 100)
        if m.group(3) == "%"
        else sp.Integer(10) ** -int(m.group(4))
    )
    return bool(m.group(1)), sp.Rational(m.group(2)) * scale


def half_unit(x):
    exponent = decimal.Decimal(repr(x)).as_tuple().exponent
    return sp.Rational(1, 2) * sp.Integer(10) ** exponent


def resonance_fraction(name):
    if name == "B_ETAP_3PIC":
        return fraction(PDG.ETAP_3PIC["pdg_value"])
    s, fs = RESONANCES[name]
    (value,) = [
        m["pdg_value"] for m in PDG.SHORT_LIVED[s]["modes"] if m["fs"] == fs
    ]
    return fraction(value)


def follows(md):
    own = "G" + str(gamma_number(md["pdg"]))
    quoted_ = {own: fraction(md["pdg_value"])}
    for text in md.get("inputs", ()):
        _, label, value, _ = input_row(None, text)
        quoted_["G" + str(gamma_number(label))] = fraction(value)
    names = sorted(set(re.findall(r"\b(?:G\d+|B_\w+)\b", md["calc"])))
    for n in names:
        if n.startswith("B_"):
            quoted_[n] = resonance_fraction(n)
    if not set(names) <= set(quoted_):
        return False
    symbols = {n: sp.Symbol(n) for n in names}
    expr = sp.sympify(md["calc"], locals=symbols, rational=True)
    at = {symbols[n]: quoted_[n][0] for n in names}
    value, br = expr.subs(at), rat(md["br"])
    if md["kind"] in ("total", "k0s", "resonant"):
        ok = value == br
    else:
        ok = abs(value - br) <= half_unit(md["br"])
    if isinstance(md["err"], tuple):
        return ok and tuple(map(rat, md["err"])) == quoted_[own][1:]
    variance = sum(
        (sp.diff(expr, symbols[n]).subs(at) * max(quoted_[n][1:])) ** 2
        for n in names
    )
    err, half = rat(md["err"]), half_unit(md["err"])
    return ok and max(err - half, 0) ** 2 <= variance <= (err + half) ** 2


def same_fraction(e, share=1):
    value, plus, minus = fraction(e["pdg_value"])
    close = lambda a, b: abs(a - float(b) * share) < 1e-12
    if not close(e["br"], value):
        return False
    if e.get("err") is None:
        # An entry of below() has no 'err'.
        return "err" not in e or plus is None
    return plus is not None and plus == minus and close(e["err"], plus)


def quoted(text):
    """A comment rounds a fraction without errors or changes its unit. So such
    a fraction is (is a limit, value) and not the text of the listing. After
    the short "G<n>", a comment gives its own name or none, so the name is
    empty."""
    out = []
    for m in re.finditer(r"(?<![A-Za-z])G(?:amma)?(\d+)\b", text):
        rest = text[m.end() :]
        stop = re.search(r"(?<![A-Za-z])G(?:amma)?\d+\b|;", rest)
        clause = rest[: stop.start()] if stop else rest
        full = re.search(WITH_ERROR, clause)
        if full:
            page = re.match(r",? \(?p(\d+)", clause[full.end() :])
            out.append(
                (
                    int(m.group(1)),
                    as_listed(clause[: full.start()].strip(" ="))
                    if m.group(0).startswith("Gamma")
                    else "",
                    as_listed(full.group(0)),
                    page and int(page.group(1)),
                )
            )
            continue
        bare = (
            None
            if re.match(r"\s*[-/]", clause)
            else re.match(r"[^,.]*?" + BARE, clause)
        )
        if bare:
            unit = bare.group(3)
            scale = (
                sp.Rational(1, 100)
                if unit == "%"
                else sp.Integer(10) ** int(unit[1:])
            )
            out.append(
                (
                    int(m.group(1)),
                    "",
                    (bool(bare.group(1)), sp.Rational(bare.group(2)) * scale),
                    None,
                )
            )
    return out


def read_quoted(what, particle, texts, pages):
    name, lost, n = PDG.listing(particle), [], 0
    for text in texts:
        for number, label, value, page in quoted(text):
            n += 1
            rows = []
            for p in pages if page is None else (page,):
                got = listed_rows(name, p)
                if got is None:
                    return absent(what, name)
                rows += got.get(number, ())
            if isinstance(value, str):
                # A comment leaves out the mass of a resonance: K*0bar for
                # K*(892)0bar.
                pattern = (
                    re.escape(label)
                    + (f"(?:{MARK})?" if label else ".*?")
                    + re.escape(value)
                    + "(?!S=)"
                )
                found = any(
                    re.match(pattern, row)
                    or re.match(pattern, re.sub(r"\(\d+\)", "", row))
                    for row in rows
                )
            else:
                found = any(listed_fraction(row) == value for row in rows)
            if not found:
                lost.append(f"Gamma{number} {label} {value} in: {text[:60]}")
    return Result(
        what,
        n > 0 and not lost,
        f"{n} fractions in their rows"
        if not lost
        else ("not found: " + "; ".join(lost))[:300],
    )


def read_quotes(what, particle, texts, pages):
    name, lost, n = PDG.listing(particle), [], 0
    for text in texts:
        named = set(re.findall(r"\bp(\d+)\b", text))
        where = (int(named.pop()),) if len(named) == 1 else pages
        for quote in re.findall(r'"([^"]+)"', text):
            n += 1
            missing = [pdf.missing(name, p, as_listed(quote)) for p in where]
            if None in missing:
                return absent(what, name)
            if all(missing):
                lost.append(f"{quote} (p. {', '.join(map(str, where))})")
    return Result(
        what,
        n > 0 and not lost,
        f"{n} quotes on their pages"
        if not lost
        else ("not found: " + "; ".join(lost))[:300],
    )


def comments(s, kind):
    return [
        md[k] for md in PDG.DECAYS[s][kind] for k in ("k0", "note") if k in md
    ]


def mode_results(kind, also=lambda s: []):
    out = []
    for s in SPECIES:
        if not PDG.DECAYS[s][kind]:
            continue
        out.append(
            read_rows(
                f"the PDF of the {s} listing prints the rows of the {kind} "
                "modes and of their inputs: number, particles, fraction, "
                "errors, scale factor and footnote mark",
                mode_rows(s, kind),
            )
        )
        texts = comments(s, kind) + also(s)
        if any(quoted(text) for text in texts):
            out.append(
                read_quoted(
                    f"the PDF of the {s} listing prints the fractions that "
                    f"the comments of the {kind} modes quote with a Gamma "
                    "number",
                    s,
                    texts,
                    table_pages(s),
                )
            )
        if any('"' in text for text in texts):
            out.append(
                read_quotes(
                    f"the PDF of the {s} listing prints the words that the "
                    f"comments of the {kind} modes quote",
                    s,
                    texts,
                    table_pages(s),
                )
            )
    wrong = [
        f"{s} {md['pdg']}"
        for s in SPECIES
        for md in PDG.DECAYS[s][kind]
        if not follows(md)
    ]
    n = sum(len(PDG.DECAYS[s][kind]) for s in SPECIES)
    out.append(
        Result(
            f"'br' and 'err' of each {kind} mode follow from the printed "
            "fractions by its 'calc' (errors in quadrature)",
            not wrong,
            f"{n} modes" if not wrong else "; ".join(wrong)[:300],
        )
    )
    return out


@derivation("cd.hadronic")
def check_hadronic():
    """The hadronic modes of pdg_charm.py are rows of the decay tables of the
    PDG 2026 listings. The check reads the rows from the PDF pages."""
    return mode_results("hadronic", lambda s: list(PDG.DECAYS[s]["excluded"]))


@derivation("cd.semileptonic")
def check_semileptonic():
    """The semileptonic modes of pdg_charm.py are rows of the decay tables of
    the PDG 2026 listings, read from the PDF pages. cd.summary reads Meinel's
    rates of Lambda_c -> n l+ nu from his TeX."""
    return mode_results("semileptonic")


@derivation("cd.leptonic")
def check_leptonic():
    """The leptonic modes and limits of pdg_charm.py are rows of the D+- and
    Ds+- listings, read from the PDF pages. They are the modes of the
    README."""
    out = mode_results("leptonic")
    limits = [
        (s, f"{d['pdg'].split()[0]} {d['mode']}", d["pdg"].split(" ", 1)[1], d)
        for s in SPECIES
        for d in PDG.DECAYS[s]["leptonic_limits"]
    ]
    out.append(
        read_rows(
            "the PDF prints the rows of the leptonic limits",
            [(s, label, value, d["page"]) for s, label, value, d in limits],
        )
    )
    out.append(
        Result(
            "'limit' of each leptonic limit is the printed number",
            all(
                rat(d["limit"]) == fraction(value)[0]
                for _, _, value, d in limits
            ),
            f"{len(limits)} limits",
        )
    )
    modes = {
        s: sorted(tuple(md["fs"]) for md in PDG.DECAYS[s]["leptonic"])
        for s in SPECIES
        if PDG.DECAYS[s]["leptonic"]
    }
    both = [("mu+", "nu_mu"), ("tau+", "nu_tau")]
    out.append(
        Result(
            "the leptonic modes are the README's: D+ and Ds+ -> mu+ nu, "
            "tau+ nu",
            modes == {"D+": both, "Ds+": both},
            str(modes),
        )
    )
    return out


# The header of the decay tables of the D+- and D0 listings gives this warning.
K0S_WARNING = (
    "interference between Cabibbo-allowed and doubly Cabibbo-suppressed modes "
    "can invalidate the assumption that 2 Γ(K0 S ) = Γ(K0)"
)
K0S_PAGES = {"D+": 2, "D0": 15}


@derivation("cd.k0s")
def check_k0s():
    """The D+- and D0 listings name the assumption Gamma(K0) = 2 Gamma(K0S) in
    the header of their decay tables. The check reads the sentence from the
    PDF pages. The Ds+- listing has no such sentence (the 'k0' of its K+ K0S
    pi0 mode)."""
    line = L.line(r"$\Gamma(\mathrm K^0) = 2\Gamma(\mathrm K^0_\mathrm S)$")
    page = int(
        re.search(r"\$\\mathrm D\^\\pm\$ listing names \(p\. (\d+)\)", line)[1]
    )
    out = [
        Result(
            "the README cites the page of the D+- listing that this module "
            "reads",
            page == K0S_PAGES["D+"],
            f"p. {page}",
        )
    ]
    out += [
        in_pdf(
            f"the PDF of the {s} listing prints the warning about "
            f"2 Gamma(K0S) = Gamma(K0) on p. {p}",
            PDG.listing(s),
            p,
            K0S_WARNING,
        )
        for s, p in K0S_PAGES.items()
    ]
    # The header is on the page of the first row of the table.
    name = PDG.listing("Ds+")
    pages = range(PDG.INCLUSIVE_E["Ds+"]["page"], table_pages("Ds+")[-1] + 1)
    lost = [pdf.missing(name, p, "invalidate") for p in pages]
    what = (
        "the PDF of the Ds+ listing has no such warning on the pages of its "
        "decay table"
    )
    out.append(
        absent(what, name)
        if None in lost
        else Result(what, all(lost), f"pp. {pages[0]}-{pages[-1]}")
    )
    return out


SL_HEAD = (
    r"| Parent | Mode | $\mathcal B_\mathrm e$ | $\mathcal B_\mu$ | PDG "
    r"2026 | Matrix element |"
)
PARENTS = {
    r"$\mathrm D^+$": "D+",
    r"$\mathrm D^0$": "D0",
    r"$\mathrm D_s^+$": "Ds+",
    r"$\Lambda_c^+$": "Lambda_c+",
}
# The listings give the form-factor ratios r_V and r_2 under these headings,
# on these pages (r_V, then r_2). D0 -> rho- takes the average of the D+-
# listing.
FORM_RATIOS = {
    ("D+", 29): ("D+", "D+ → K ∗(892)0 ℓ+ νℓ", 66, 67),
    ("D+", 50): ("D+", "D+,D0 → ρe+ νe", 66, 66),
    ("D+", 54): ("D+", "D+ → ω e+ νe", 65, 65),
    ("D0", 22): ("D0", "D0 → K ∗(892)− ℓ+ νℓ", 129, 129),
    ("D0", 42): ("D+", "D+,D0 → ρe+ νe", 66, 66),
    ("Ds+", 26): ("Ds+", "D+ s → φℓ+ νℓ", 60, 59),
    ("Ds+", 36): ("Ds+", "D+ s → K ∗(892)0 e+ νe", 62, 62),
}
RATIO_HEADS = (r"r[vV]≡V\(0\)/A1\(0\)in", r"r2≡A2\(0\)/A1\(0\)in")


def readme_sl_table():
    out, s = {}, None
    cell = lambda c: None if c == "—" else c
    for parent, _, b_e, b_mu, numbers, element in L.table(SL_HEAD):
        s = PARENTS[parent] if parent else s
        out.setdefault(s, []).append(
            (
                cell(b_e),
                cell(b_mu),
                frozenset(map(int, re.findall(r"Γ(\d+)", numbers))),
                element,
            )
        )
    return out


def sl_groups(s):
    groups = {}
    for m in sl_modes(s):
        groups.setdefault(m["hadrons"], {})[m["lepton"]] = m
    return [
        (
            g["e"]["br"] if "e" in g else None,
            g["mu"]["br"] if "mu" in g else None,
            frozenset(
                int(n)
                for m in g.values()
                if m["md"]
                for n in re.findall(r"G(\d+)", m["md"]["calc"])
            ),
        )
        for g in groups.values()
    ]


def sl_row_ok(row, group):
    same = lambda cell, br: (
        (cell is None) == (br is None)
        if cell is None or br is None
        # A row without Gamma numbers has Meinel's rates, which the README
        # rounds.
        else (sp.Rational(cell) == br if group[2] else printed(cell, br))
    )
    return same(row[0], group[0]) and same(row[1], group[1])


@derivation("cd.sl_table")
def check_sl_table():
    """The table of the semileptonic modes has the branching ratios and the
    Gamma numbers of pdg_charm.py, which cd.semileptonic reads from the PDF
    pages. The check reads the form-factor ratios r_V and r_2 from the PDF
    pages of the listings. The alpha of the last column are those of
    cd.formfactors."""
    table = readme_sl_table()
    out = []
    for s in SPECIES:
        rows, groups = table.get(s, []), sl_groups(s)
        by_numbers = {g[2]: g for g in groups}
        ok = len(rows) == len(groups) == len(by_numbers) and all(
            r[2] in by_numbers and sl_row_ok(r, by_numbers[r[2]]) for r in rows
        )
        out.append(
            Result(
                f"README rows of {s} = the modes of pdg_charm.py: both "
                "branching ratios and the Gamma numbers",
                ok,
                f"{len(rows)} rows",
            )
        )
    line = L.line("The table lists the semileptonic modes with")
    said = re.search(
        r"entries are on pp\. (\d+)–(\d+) of its listing\. Those of the "
        r"\$\\mathrm D\^0\$ are on p\. (\d+), of the \$\\mathrm D_s\^\+\$ on "
        r"p\. (\d+) and of the \$\\Lambda_c\^\+\$ on p\. (\d+)\.",
        line,
    )
    said = said and tuple(map(int, said.groups()))
    pages = {
        s: sorted({m["md"]["page"] for m in sl_modes(s) if m["md"]})
        for s in SPECIES
    }
    out.append(
        Result(
            "the README cites the pages of the rows that pdg_charm.py cites",
            said is not None
            and [list(range(said[0], said[1] + 1))] + [[p] for p in said[2:]]
            == [pages[s] for s in SPECIES],
            str(pages),
        )
    )
    vector = {
        (s, min(r[2])): re.search(
            r"\$r_V = ([\d.]+)\$, \$r_2 = ([\d.]+)\$", r[3]
        ).groups()
        for s in SPECIES
        for r in table.get(s, [])
        if "r_V" in r[3]
    }
    out.append(
        Result(
            "each README row with r_V and r_2 has a heading of a listing in "
            "FORM_RATIOS",
            set(vector) == set(FORM_RATIOS),
            f"{len(vector)} rows",
        )
    )
    for key_, values in vector.items():
        if key_ not in FORM_RATIOS:
            continue
        listing, decay, *where = FORM_RATIOS[key_]
        for label, head, value, page in zip(
            ("r_V", "r_2"), RATIO_HEADS, values, where
        ):
            out.append(
                in_pdf_pattern(
                    f"the PDF prints {label} = {value} of {key_[0]} "
                    f"Gamma{key_[1]} under the heading of {decay} on "
                    f"p. {page}",
                    PDG.listing(listing),
                    page,
                    head
                    + re.escape(pdf.flat(decay))
                    + r"(?:(?!≡).)*?COMMENT"
                    + re.escape(value)
                    + "±",
                )
            )
    line = L.line("The ratios are PDG's averages, or single measurements")
    said = re.search(
        r"\$\\mathrm D\^\\pm\$ listing pp\. (\d+)–(\d+), \$\\mathrm D\^0\$ "
        r"p\. (\d+), \$\\mathrm D_s\^\\pm\$ pp\. (\d+)–(\d+)\)",
        line,
    )
    spans = {}
    for listing, _, *where in FORM_RATIOS.values():
        spans[listing] = spans.get(listing, []) + where
    out.append(
        Result(
            "the README cites the pages of the ratios",
            said is not None
            and tuple(map(int, said.groups()))
            == (
                min(spans["D+"]),
                max(spans["D+"]),
                *set(spans["D0"]),
                min(spans["Ds+"]),
                max(spans["Ds+"]),
            ),
            str({k: (min(v), max(v)) for k, v in spans.items()}),
        )
    )
    return out


TAU_HEAD = "| Mode | Branching ratio | PDG 2026 | Angular distribution |"
TAU_FILE = PDG.listing("tau")
# This footnote of the decay table of the tau marks a basis mode.
TAU_BASIS = ("[a] Basis mode for the τ.", 13)
WORDS = {"eleven": 11}
# The listing prints the tau- modes for the README's tau+ modes. The text of
# the PDF does not hold the bars of the antineutrinos.
TAU_PARTICLES = (
    (r"\bar\nu_\tau", "ντ"),
    (r"\nu_\mathrm e", "νe"),
    (r"\nu_\mu", "νµ"),
    (r"\mathrm e^+", "e−"),
    (r"\mu^+", "µ−"),
    (r"\pi^+", "π−"),
    (r"\pi^-", "π+"),
    (r"\pi^0", "π0"),
    (r"\mathrm K^+", "K−"),
    (r"\mathrm K^0", "K0"),
    (r"\omega", "ω"),
)


def readme_tau_table():
    return [
        (mode.strip("$"), sp.Rational(br), int(number.lstrip("Γ")))
        for mode, br, number, _ in L.table(TAU_HEAD)
    ]


def conjugate_particles(mode):
    out = []
    while mode:
        tex, glyph = next(p for p in TAU_PARTICLES if mode.startswith(p[0]))
        out.append(pdf.flat(glyph))
        mode = mode[len(tex) :]
    return sorted(out)


def listed_particles(row):
    """A row of the tau's decay table ends with the excluded particles
    "(ex.K0)" and the footnote mark."""
    name = re.sub(r"\(ex\.[^)]*\)", "", row.split("[")[0])
    glyphs = "|".join(re.escape(pdf.flat(g)) for _, g in TAU_PARTICLES)
    parts = re.findall(rf"(\d?)({glyphs})", name)
    if "".join(n + g for n, g in parts) != name:
        return None
    return sorted(g for n, g in parts for _ in range(int(n or 1)))


def readme_tau_pages():
    a, b = re.search(
        r"basis modes \(pp\. (\d+)–(\d+)\)",
        L.line(r"the charge conjugates of PDG's $\tau^-$ basis modes"),
    ).groups()
    return range(int(a), int(b) + 1)


def tau_rows(pages):
    out = {}
    for p in pages:
        got = listed_rows(TAU_FILE, p)
        if got is None:
            return None
        for n, rows in got.items():
            for row in rows:
                if re.search(r"\[a\]\(?[\d.]+±", row):
                    out[n] = (p, row)
    return out


@derivation("cd.tau_table")
def check_tau_table():
    """The table of the tau modes holds rows of the decay table of the tau
    listing: the Gamma number, the fraction and the particles (charge
    conjugated). The check reads them from the PDF pages that the README
    cites."""
    table, pages = readme_tau_table(), readme_tau_pages()
    what = (
        "the PDF of the tau listing prints each README row on the README's "
        "pages: Gamma number, fraction, particles, mark of a basis mode"
    )
    listed = tau_rows(pages)
    if listed is None:
        rows = absent(what, TAU_FILE)
    else:
        lost = [
            f"Gamma{n} {mode}"
            for mode, br, n in table
            if n not in listed
            or listed_fraction(listed[n][1]) != (False, br)
            or listed_particles(listed[n][1]) != conjugate_particles(mode)
        ]
        used = sorted({listed[n][0] for _, _, n in table if n in listed})
        rows = Result(
            what,
            not lost and used[:1] + used[-1:] == [pages[0], pages[-1]],
            f"{len(table)} rows on pp. {used}"
            if not lost
            else "; ".join(lost)[:300],
        )
    total = re.search(
        r"renormalized to their sum, ([\d.]+):",
        L.line("The modes are renormalized to their sum"),
    )[1]
    return [
        rows,
        exact(
            f"the README's sum {total} = the sum of the rows",
            sum(br for _, br, _ in table) - sp.Rational(total),
        ),
    ]


@derivation("cd.tau_decays")
def check_tau_decays():
    """The eleven modes of the README are the basis modes of the tau listing
    above 0.5 %. The check reads the decay table and the footnote of the
    basis modes from the PDF pages."""
    word, threshold = re.search(
        r"It decays by its (\w+) modes above ([\d.]+)%, renormalized",
        L.line("It decays by its eleven modes above 0.5%, renormalized."),
    ).groups()
    table = readme_tau_table()
    note, last = TAU_BASIS
    what = (
        "the README's modes are the basis modes of the PDF above the "
        "README's threshold"
    )
    listed = tau_rows(range(readme_tau_pages()[0], last + 1))
    if listed is None:
        basis = absent(what, TAU_FILE)
    else:
        above = sorted(
            n
            for n, (_, row) in listed.items()
            if listed_fraction(row)[1] > sp.Rational(threshold) / 100
        )
        basis = Result(
            what,
            above == sorted(n for _, _, n in table),
            f"Gamma {above}",
        )
    return [
        Result(
            f'the README\'s "{word}" = the number of rows of its table',
            WORDS.get(word) == len(table),
            f"{len(table)} rows",
        ),
        in_pdf(
            f"the PDF of the tau listing prints the footnote of the basis "
            f"modes on p. {last}",
            TAU_FILE,
            last,
            note,
        ),
        basis,
    ]


def tau_parameter(name):
    value, error, page = PDG.TAU_DECAY_PARAMETERS[name]
    digits = max(
        -decimal.Decimal(repr(x)).as_tuple().exponent for x in (value, error)
    )
    symbol = name.replace("(e or mu)", "")
    return in_pdf(
        f"the PDF of the tau listing prints {name} = {value} +- {error} "
        f"(OUR FIT) and the V-A value on p. {page}",
        TAU_FILE,
        page,
        as_listed(
            f"{name} PARAMETER (V −A) theory predicts {symbol} = "
            f"{PDG.TAU_VA[name]:g}. VALUE EVTS DOCUMENT ID TECN COMMENT "
            f"{value:.{digits}f}±{error:.{digits}f} OUR FIT"
        ),
    )


def short_lived_rows():
    rows = []
    for s, d in PDG.SHORT_LIVED.items():
        entries = d["modes"] + ([d["below"]] if d["below"] else [])
        rows += [
            (
                s,
                re.sub(r" x \d/\d \(isospin\)", "", e["pdg"]),
                e["pdg_value"],
                e["page"],
            )
            for e in entries
        ]
        rows += [input_row(s, text) for text in d["not_final"]]
    e = PDG.ETAP_3PIC
    rows.append(("etap", e["pdg"], e["pdg_value"], e["page"]))
    rows += [(s, *limit) for s, limit in PDG.LIMITS.items()]
    rows += [
        (s, label, "seen", page)
        for s, seen in PDG.SEEN.items()
        for label, page in seen
    ]
    return rows


@derivation("cd.short_lived")
def check_short_lived():
    """The modes of the short-lived products in pdg_charm.SHORT_LIVED are rows
    of the decay tables of their PDG 2026 listings. The check reads the rows
    from the PDF pages."""
    out = [
        read_rows(
            "the PDF of each listing prints the rows of the short-lived "
            "products: the modes, the largest mode below 0.5 %, the entries "
            'that are no final state, the limits and the "seen" modes',
            short_lived_rows(),
        )
    ]
    wrong = []
    for s, d in PDG.SHORT_LIVED.items():
        for e in d["modes"]:
            share = re.search(r" x (\d)/(\d) \(isospin\)", e["pdg"])
            share = int(share[1]) / int(share[2]) if share else 1
            if not same_fraction(e, share):
                wrong.append(f"{s} {e['pdg']}")
        if d["below"] and not same_fraction(d["below"]):
            wrong.append(f"{s} {d['below']['pdg']}")
        notes = [e["note"] for e in d["modes"] if "note" in e]
        pages = sorted({e["page"] for e in d["modes"]})
        if any(quoted(text) for text in notes):
            out.append(
                read_quoted(
                    f"the PDF of the {s} listing prints the fraction that "
                    "the note of its mode quotes",
                    s,
                    notes,
                    pages,
                )
            )
        if any('"' in text for text in notes):
            out.append(
                read_quotes(
                    f"the PDF of the {s} listing prints the words that the "
                    "note of its mode quotes",
                    s,
                    notes,
                    pages,
                )
            )
    if not same_fraction(PDG.ETAP_3PIC):
        wrong.append("ETAP_3PIC")
    out.append(
        Result(
            "'br' and 'err' of each entry are its printed fraction (K*(892): "
            "times the isospin share)",
            not wrong,
            "; ".join(wrong) or "all entries",
        )
    )
    return out


# The name and the isospin are as p. 1 of each listing prints them. The README
# gives J^P in the order vector, scalar, axial vector.
POLES = (
    ("D-star-2010-plus-minus", "D∗(2010)±", "1 2", "MASS_D_STAR"),
    ("D0-star-2300", "D∗ 0(2300)", "1 2", "MASS_D0_STAR"),
    ("D1-2420", "D1(2420)", "1 2", "MASS_D1"),
    ("Ds-star-plus-minus", "D∗± s", "0", "MASS_DS_STAR"),
    ("Ds0-star-2317-plus-minus", "D∗ s0(2317)±", "0", "MASS_DS0_STAR"),
    ("Ds1-2460-plus-minus", "Ds1(2460)±", "0", "MASS_DS1"),
)


@derivation("cd.poles")
def check_poles():
    """The pole states have the J^P that the README assigns to the form
    factors, and the code holds their PDG 2026 masses. The check reads I(J^P)
    and the mass from p. 1 of the PDF of each listing. The assignment of J^P
    to the form factors is Richman & Burchat's. Their preprint is a PostScript
    file, which this check does not read."""
    line = L.line("Richman & Burchat assign $J^P = 1^-$ to $f_+$ and $V$")
    spins = re.search(
        r"assign \$J\^P = (\d\^[-+])\$ to \$f_\+\$ and \$V\$, "
        r"\$(\d\^[-+])\$ to \$f_0\$ and \$(\d\^[-+])\$ to \$A_1\$",
        line,
    ).groups()
    masses = mojo_constants.definitions()
    out = []
    for (file, name, isospin, constant), jp in zip(POLES, spins * 2):
        listing = f"PDG-2026_listing_{file}.pdf"
        # The code holds GeV, and the listing prints MeV.
        mass = format(decimal.Decimal(masses[constant]).scaleb(3), "f")
        out.append(
            in_pdf(
                f"the PDF prints I(J^P) = {isospin.replace(' ', '/')}"
                f"({jp.replace('^', '')}) for {file} on p. 1",
                listing,
                1,
                f"{name} I (JP ) = {isospin}({jp.replace('^', '')})",
            )
        )
        out.append(
            in_pdf_pattern(
                f"the PDF prints the mass {mass} MeV of {constant} for "
                f"{file} on p. 1",
                listing,
                1,
                re.escape(pdf.flat(name + " MASS"))
                + r"(?:(?!WIDTH).)*?COMMENT"
                + re.escape(mass)
                + r"±[\d.]+OUR(?:FIT|AVERAGE)",
            )
        )
    return out


def eps4(a, b, c, d):
    return sp.Matrix([list(a), list(b), list(c), list(d)]).det()


def eps_raised(a, b, c):
    unit = [[int(i == j) for j in range(4)] for i in range(4)]
    low = [eps4(unit[i], a, b, c) for i in range(4)]
    return [low[0], -low[1], -low[2], -low[3]]


def projector(p, m, s):
    _, g5, one = dirac()
    return (slash(p) - m * one) * (one + g5 * slash(s)) / 2


def lepton_trace(Jr, Ji, nu, rho, chirality=-1):
    _, g5, one = dirac()
    J = [a + sp.I * b for a, b in zip(Jr, Ji)]
    Jc = [a - sp.I * b for a, b in zip(Jr, Ji)]
    return sp.expand(
        (
            slash(nu)
            * slash(J)
            * (one + chirality * g5)
            * rho
            * (one - chirality * g5)
            * slash(Jc)
        ).trace()
    )


@functools.cache
def generic_lepton_side():
    Jr, Ji, nu, l, s = (
        sp.symbols(f"{v}0:4", real=True) for v in ("r", "i", "n", "l", "s")
    )
    m = sp.Symbol("m", positive=True)
    one = dirac()[2]
    spin = lepton_trace(Jr, Ji, nu, projector(l, m, s))
    summed = lambda p, chirality=-1: lepton_trace(
        Jr, Ji, nu, slash(p) - m * one, chirality
    )
    return Jr, Ji, nu, l, s, m, spin, summed


TRACE_PIN = (
    r"\vert\mathcal M\vert^2_{\rm sum} = "
    r"8\left[2(p_\nu\cdot J_r)(p_\ell\cdot J_r)"
)


def readme_trace(Jr, Ji, nu, l):
    lhs, rhs = L.sides(L.display(TRACE_PIN))
    assert lhs == r"\vert\mathcal M\vert^2_{\rm sum}", lhs
    toks = {
        r"(p_\nu\cdot J_r)": mdot(nu, Jr),
        r"(p_\ell\cdot J_r)": mdot(l, Jr),
        r"(p_\nu\cdot J_i)": mdot(nu, Ji),
        r"(p_\ell\cdot J_i)": mdot(l, Ji),
        r"(p_\nu\cdot p_\ell)": mdot(nu, l),
        "J_r^2": mdot(Jr, Jr),
        "J_i^2": mdot(Ji, Ji),
        r"\epsilon(J_r, J_i, p_\nu, p_\ell)": eps4(Jr, Ji, nu, l),
    }
    return L.to_sympy(rhs, toks)


@derivation("cd.trace")
def check_trace():
    """V-A, massless neutrino: the spin-summed trace of a complex current is the
    README's form, with eps_{0123} = +1."""
    Jr, Ji, nu, l, s, m, spin, summed = generic_lepton_side()
    readme = readme_trace(Jr, Ji, nu, l)
    H, zero = Jr, (0, 0, 0, 0)
    # This is the K_l3 density of the kaons, in the form of CGG eq. 6.9.
    W0 = 2 * mdot(nu, H) * mdot(l, H) - mdot(H, H) * mdot(nu, l)
    return [
        exact(
            "README's form = Tr[p_nu-slash J-slash (1 - g5)(p_l-slash - "
            "m)(1 + g5) J*-slash] (any J, p_nu, p_l)",
            readme - summed(l),
        ),
        exact(
            "real current (J_i = 0): the bracket is the kaons' K_l3 "
            "density W_0, |M|^2_sum = 8 W_0",
            readme_trace(Jr, zero, nu, l) - 8 * W0,
        ),
    ]


def readme_pol():
    lhs, rhs = L.sides(
        L.parts(L.display(r"\vert\mathcal M\vert^2(s) = \tfrac12"))[0]
    )
    assert lhs == r"\vert\mathcal M\vert^2(s)", lhs
    m = re.fullmatch(
        r"(.*)\\thinspace"
        r"\\vert\\mathcal M\\vert\^2_\{\\rm sum\}\(p_\\ell \\to (.*)\)",
        rhs,
    )
    pl, ml, s = sp.symbols("p_l m_l s")
    sub = L.to_sympy(m.group(2), {r"p_\ell": pl, r"m_\ell": ml, "s": s})

    def substituted(p, mass, spin):
        return [sub.subs({pl: a, ml: mass, s: b}) for a, b in zip(p, spin)]

    return L.to_sympy(m.group(1), {}), substituted


@derivation("cd.pol")
def check_pol():
    """V-A, massless neutrino: an l+ of spin s has 1/2
    |M|^2_sum(p_l -> p_l + m_l s), for any hadronic current."""
    Jr, Ji, nu, l, s, m, spin, summed = generic_lepton_side()
    coef, sub = readme_pol()
    rule = coef * summed(sub(l, m, s))
    va_plus = lepton_trace(Jr, Ji, nu, projector(l, m, s), chirality=1)
    v = sp.Symbol("v", positive=True)
    E, P = m * (v + 1 / v) / 2, m * (v - 1 / v) / 2
    pz, sh = (E, 0, 0, P), (P / m, 0, 0, E / m)
    neg = [a - m * b for a, b in zip(pz, sh)]
    diff_tex = L.inline(
        r"\vert\mathcal M\vert^2_{\rm sum}(p_\ell \to m_\ell s)"
    )
    ms = L.to_sympy(
        re.fullmatch(
            r"\\vert\\mathcal M\\vert\^2_\{\\rm sum\}\(p_\\ell \\to (.*)\)",
            diff_tex,
        ).group(1),
        {r"m_\ell": m, "s": sp.Symbol("s_")},
    )
    return [
        exact(
            "trace with v v-bar = (p-slash - m)(1 + g5 s-slash)/2 = "
            "README's 1/2 |M|^2_sum(p_l + m_l s) (any complex current J, "
            "any p_l, s, p_nu)",
            spin - rule,
        ),
        exact(
            "V+A instead (1 + g5): the rule needs p_l - m_l s, so the "
            "README's rule is that of V-A",
            va_plus
            - coef * summed([a - m * b for a, b in zip(l, s)], chirality=1),
        ),
        exact(
            "the helicities +1/2 and -1/2 add up to |M|^2_sum (s -> -s)",
            rule + coef * summed(sub(l, m, [-a for a in s])) - summed(l),
        ),
        exact(
            "they differ by the README's |M|^2_sum(p_l -> m_l s): "
            "the trace is linear in p_l",
            rule
            - coef * summed(sub(l, m, [-a for a in s]))
            - summed([ms.subs(sp.Symbol("s_"), b) for b in s]),
        ),
        exact(
            "helicity -1/2: p_l - m_l s_h = (m/v)(1, 0, 0, -1) -> 0 as "
            "m_l -> 0: a massless l+ is right-handed",
            sum((a - b) ** 2 for a, b in zip(neg, (m / v, 0, 0, -m / v))),
        ),
    ]


def readme_fminus(f0, fp, M, m, t):
    lhs, rhs = L.sides(
        L.between(L.line("which gives $f_- ="), "which gives $", "$")
    )
    assert lhs == "f_-", lhs
    return L.to_sympy(rhs, {"f_0": f0, "f_+": fp, "M": M, "m": m, "t": t})


@derivation("cd.fminus")
def check_fminus():
    """f_- follows from Richman & Burchat's eq. 83, F_0 = f_+ + q^2
    f_-/(M^2 - m^2), with F_0 = f_0 and q^2 = t."""
    f0, fp, fm, M, m, t = sp.symbols("f_0 f_p f_m M m t")
    readme = readme_fminus(f0, fp, M, m, t)
    solved = sp.solve(sp.Eq(f0, fp + t / (M**2 - m**2) * fm), fm)[0]
    return [exact("README f_- = eq. 83 solved for f_-", readme - solved)]


FORMFACTOR_PIN = r"f_+(t) = \frac{1}{(1 - t/m_{\rm p}^2)"
# Ablikim et al. (BESIII 2015): eq. II.4, the rows of Tables XIII and XV, and
# eqs. VI.25-26
BES_EQ4 = (
    r"f_+(q^2)=\frac{f_+(0)}{(1-\frac{q^2}{M^2_{\rm pole}})"
    r"(1-\alpha \frac{q^2}{M^2_{\rm pole}})}"
)
BES_T13 = (
    r"\multicolumn{5}{c}{Modified pole model}\\ "
    r"Decay mode & $f_+^{K(\pi)}(0)|V_{cs(d)}|$ & $\alpha$ & & "
    r"$\chi^2/$d.o.f. \\ "
    r"$D^0\to K^- e^+\nu_e$ & $  0.7163\pm0.0024\pm 0.0034$ & "
    r"$  0.309\pm0.020\pm 0.013$ & & $20.2/16$ \\ "
    r"$D^0\to \pi^- e^+\nu_e$ & $  0.1437\pm0.0017\pm 0.0008$ & "
    r"$  0.279\pm0.035\pm 0.011$"
)
BES_T15 = r"BESIII (This work) & $0.309 \pm  0.020 \pm 0.013$ & $0.279 \pm 0.03"
BES_EQ25 = r"\alpha^{D \rightarrow K}   = 0.310 \pm  0.020 \pm 0.013"
BES_EQ26 = r"\alpha^{D \rightarrow \pi} = 0.279 \pm 0.035 \pm 0.011"


@derivation("cd.formfactors")
def check_formfactors():
    """The page's f_+(t) is Ablikim et al.'s eq. II.4 over f_+(0), and its
    alpha are those of their tables and text. The check does not read the pole
    form of f_0: its source, Richman & Burchat, is a PostScript file."""
    t, mp_, al, m0, f0 = sp.symbols("t m_p alpha m_0 f_0", positive=True)
    disp = L.display(FORMFACTOR_PIN)
    fp, fz = (
        L.to_sympy(
            L.sides(L.part(disp, start))[1],
            {"t": t, r"m_{\rm p}": mp_, r"\alpha": al, "m_0": m0},
        )
        for start in ("f_+(t) =", "f_0(t) =")
    )
    tex = L.to_sympy(
        BES_EQ4.split(")=", 1)[1].replace(r"M^2_{\rm pole}", "Mpole^2"),
        {"f_+(0)": f0, "q^2": t, "Mpole": mp_, r"\alpha": al},
    )
    line = L.line("the tables of Ablikim et al. give")
    said = re.search(
        r"give \$\\alpha = ([\d.]+)\$ \(Tables XIII and XV\), and their text "
        r"([\d.]+) \(eq\. VI\.25\)\..*For \$\\mathrm D \\to \\pi\$ both give "
        r"([\d.]+)\.",
        line,
    ).groups()
    numbers = [
        re.search(pattern, row).group(1)
        for pattern, row in (
            (r"This work\) & \$([\d.]+)", BES_T15),
            (r"= ([\d.]+)", BES_EQ25),
            (r"= ([\d.]+)", BES_EQ26),
        )
    ]
    used = {
        value
        for rows in readme_sl_table().values()
        for r in rows
        for value in re.findall(r"\$\\alpha = ([\d.]+)\$", r[3])
        if value != "0"
    }
    return [
        in_source(
            "eqs. II.4, VI.25-26 and the rows of alpha in Tables XIII and XV",
            BESIII,
            BES_EQ4,
            BES_T13,
            BES_T15,
            BES_EQ25,
            BES_EQ26,
        ),
        exact("the page's f_+(t) = eq. II.4 / f_+(0)", fp - tex / f0),
        exact(
            "f_+(0) = f_0(0) = 1",
            (fp.subs(t, 0) - 1) ** 2 + (fz.subs(t, 0) - 1) ** 2,
        ),
        Result(
            "the page's alpha = theirs (D -> K: tables, text; D -> pi)",
            list(said) == numbers,
            f"{said}",
        ),
        Result(
            "the modes of the page's table with alpha > 0 use the tables' "
            "values",
            used == {said[0], said[2]},
            ", ".join(sorted(used)),
        ),
    ]


def readme_a0(M, m, r2):
    lhs, rhs = L.sides(L.between(L.line("Hence $A_0(0) ="), "Hence $", "$"))
    assert lhs == "A_0(0)", lhs
    return L.to_sympy(rhs, {"M": M, "m": m, "r_2": r2})


@derivation("cd.a0")
def check_a0():
    """A_0(0) = A_3(0) (RB p. 74) with eq. 86 at t = 0, which keeps the q^mu
    term of the current finite at q^2 = 0."""
    M, m, r2, mA, m0, t = sp.symbols("M m r_2 m_A m_0 t", positive=True)
    a0 = readme_a0(M, m, r2)
    A1, A2 = 1 / (1 - t / mA**2), r2 / (1 - t / mA**2)
    A3 = RB_86(M, m, A1, A2)
    finite = sp.limit((A3 - a0 / (1 - t / m0**2)) / t, t, 0)
    return [
        exact(
            "A_0(0) = A_3(0) of RB eq. 86 with A_1(0) = 1, A_2(0) = r_2",
            a0 - A3.subs(t, 0),
        ),
        Result(
            "(A_3 - A_0)/q^2 has a finite limit at q^2 = 0 with the "
            "README's A_0(0)",
            finite.is_finite,
            f"limit {sp.simplify(finite)}",
        ),
    ]


@functools.cache
def pv_frame():
    Q, mV, u, w, m, M = sp.symbols("Q m_V u w m M", positive=True)
    EV, K = mV * (u + 1 / u) / 2, mV * (u - 1 / u) / 2
    k, p, q = (EV, 0, 0, -K), (Q + EV, 0, 0, -K), (Q, 0, 0, 0)
    c, s = (1 - w**2) / (1 + w**2), 2 * w / (1 + w**2)
    Es, ps = (Q**2 + m**2) / (2 * Q), (Q**2 - m**2) / (2 * Q)
    l, nu = (Es, ps * s, 0, ps * c), (ps, -ps * s, 0, -ps * c)
    pols = [(0, 1, 0, 0), (0, 0, 1, 0), (K / mV, 0, 0, -EV / mV)]
    return dict(
        Q=Q,
        mV=mV,
        m=m,
        M=M,
        EV=EV,
        K=K,
        k=k,
        p=p,
        q=q,
        c=c,
        s=s,
        l=l,
        nu=nu,
        pols=pols,
        rel=M**2 - (Q**2 + 2 * Q * EV + mV**2),
    )


def pv_sum(fr, trace, V, A1, A2, A0):
    """The current is i x RB eq. 85 with eps_{0123} = +1."""
    Jr, Ji, nu, l = generic_lepton_side()[:4]
    M, mV, p, k, q = fr["M"], fr["mV"], fr["p"], fr["k"], fr["q"]
    A3 = RB_86(M, mV, A1, A2)
    q2 = mdot(q, q)
    tot = 0
    for e in fr["pols"]:
        eq = mdot(e, q)
        J_re = [2 * V / (M + mV) * x for x in eps_raised(e, p, k)]
        J_im = [
            -(
                (M + mV) * A1 * e[i]
                - A2 / (M + mV) * eq * (p[i] + k[i])
                - 2 * mV / q2 * (A3 - A0) * eq * q[i]
            )
            for i in range(4)
        ]
        tot += trace.xreplace(
            {
                **dict(zip(Jr, J_re)),
                **dict(zip(Ji, J_im)),
                **dict(zip(nu, fr["nu"])),
                **dict(zip(l, fr["l"])),
            }
        )
    return tot


def reduced(expr, fr):
    return sp.expand(
        sp.rem(sp.expand(sp.numer(sp.together(expr))), fr["rel"], fr["M"])
    )


PV_RESULT_PIN = (
    r"\sum_\varepsilon\vert\mathcal M\vert^2_{\rm sum} = 2(q^2 - m_\ell^2)"
)


def readme_pv_result(c, Q, m, Hp, Hm, H0, M, pV, A0):
    disp = L.display(PV_RESULT_PIN)
    ht = L.to_sympy(
        L.sides(L.part(disp, "H_t ="))[1],
        {"M": M, r"p_\mathrm V": pV, "A_0": A0, "q^2": Q**2},
    )
    rhs = L.sides(L.parts(disp)[0])[1]
    toks = {
        r"\cos\theta_\ell": c,
        r"\sin^2\theta_\ell": 1 - c**2,
        "H_+": Hp,
        "H_-": Hm,
        "H_0": H0,
        "H_t": ht,
        "q^2": Q**2,
        r"m_\ell": m,
    }
    return L.to_sympy(rhs, toks)


@derivation("cd.pv_result")
def check_pv_result():
    """P -> V l+ nu: the V-A |M|^2 of Richman & Burchat's current (eq. 85) is
    their eq. 113, plus lepton-mass terms."""
    fr = pv_frame()
    _, _, _, l, _, _, _, summed = generic_lepton_side()
    trace = summed(l)
    V, A1, A2, A0 = sp.symbols("V A_1 A_2 A_0", real=True)
    Q, mV, K, c, mm_, M_ = fr["Q"], fr["mV"], fr["K"], fr["c"], fr["m"], fr["M"]
    pV = Q * K / M_
    Hp, Hm, H0 = RB_helicity(M_, mV, Q**2, pV, V, A1, A2)
    readme = readme_pv_result(c, Q, mm_, Hp, Hm, H0, M_, pV, A0)
    total = pv_sum(fr, trace, V, A1, A2, A0)
    return [
        exact(
            "polarisation sum: the three real vectors give -g + k k/m_V^2",
            sum(
                (
                    sum(e[i] * e[j] for e in fr["pols"])
                    - (
                        -(1 if i == 0 else -1) * int(i == j)
                        + fr["k"][i] * fr["k"][j] / mV**2
                    )
                )
                ** 2
                for i in range(4)
                for j in range(4)
            ),
        ),
        Result(
            "README's density (H_+-, H_0 of RB eqs. 115-116, its H_t) = the "
            "trace summed over the V polarisations and l+ spins",
            reduced(total - readme, fr) == 0,
            "exact (M^2 = q^2 + 2 sqrt(q^2) E_V + m_V^2)",
        ),
        Result(
            "m_l -> 0: 2 q^2 x RB's eq. 113 for D decays (eta = -1), "
            "integrated over theta_V and chi",
            reduced((total - 2 * Q**2 * RB_113(c, Hp, Hm, H0)).subs(mm_, 0), fr)
            == 0,
            "exact",
        ),
    ]


MEINEL_CURRENT = (
    r"f_0(q^2)\: (m_{\Lambda_c}-m_N)\frac{q^\mu}{q^2}",
    r"+ f_+(q^2) \frac{m_{\Lambda_c}+m_N}{s_+}\left( p^\mu + p^{\prime \mu} - "
    r"(m_{\Lambda_c}^2-m_N^2)\frac{q^\mu}{q^2}  \right)",
    r"+ f_\perp(q^2) \left(\gamma^\mu - \frac{2m_N}{s_+} p^\mu - "
    r"\frac{2 m_{\Lambda_c}}{s_+} p^{\prime \mu} \right)",
    r"-\overline{u}_N(p^\prime,s^\prime) \:\gamma_5 \bigg[ g_0(q^2)\: "
    r"(m_{\Lambda_c}+m_N)\frac{q^\mu}{q^2}",
    r"+ g_+(q^2)\frac{m_{\Lambda_c}-m_N}{s_-}\left( p^\mu + p^{\prime \mu} - "
    r"(m_{\Lambda_c}^2-m_N^2)\frac{q^\mu}{q^2}  \right)",
    r"+ g_\perp(q^2) \left(\gamma^\mu + \frac{2m_N}{s_-} p^\mu - "
    r"\frac{2 m_{\Lambda_c}}{s_-} p^{\prime \mu} \right)",
    r"$s_\pm =(m_{\Lambda_c} \pm m_N)^2-q^2$",
)


def meinel_current(M, m, q2, f, sp_, sm):
    """These are eqs. 1-2 of Meinel 2018 as transcribed, with q = p - p'. The
    axial bracket is that of <|A|> = -u-bar g5 [...] u."""
    vec = (
        f["fperp"],
        f["f0"] * (M - m) / q2
        + f["fplus"] * (M + m) / sp_ * (1 - (M**2 - m**2) / q2)
        - f["fperp"] * 2 * m / sp_,
        -f["f0"] * (M - m) / q2
        + f["fplus"] * (M + m) / sp_ * (1 + (M**2 - m**2) / q2)
        - f["fperp"] * 2 * M / sp_,
    )
    ax = (
        f["gperp"],
        f["g0"] * (M + m) / q2
        + f["gplus"] * (M - m) / sm * (1 - (M**2 - m**2) / q2)
        + f["gperp"] * 2 * m / sm,
        -f["g0"] * (M + m) / q2
        + f["gplus"] * (M - m) / sm * (1 + (M**2 - m**2) / q2)
        - f["gperp"] * 2 * M / sm,
    )
    return vec, ax


BCURRENT_PIN = r"J^\mu = \bar u_\mathrm B\left[F\gamma^\mu + aP^\mu + bq^\mu"
BCOEFFS = ("F", "G", "a", "b", "c", "d")


def readme_bcurrent(M, m, q2, f):
    disp = L.display(BCURRENT_PIN)
    lhs, rhs = L.sides(L.parts(disp)[0])
    inner = L.between(rhs, r"\left[", r"\right]u_")
    vec_tex, ax_tex = inner.split(r"\gamma_5\left(")
    ax_tex = ax_tex.rsplit(r"\right)", 1)[0]
    vec_tex = vec_tex.strip().rstrip("+").strip()
    G_, P_, Q_ = sp.symbols("Gam Pm Qm")
    co = {k: sp.Symbol("c_" + k) for k in BCOEFFS}
    toks = {r"\gamma^\mu": G_, r"P^\mu": P_, r"q^\mu": Q_, **co}
    vec, ax = L.to_sympy(vec_tex, toks), L.to_sympy(ax_tex, toks)
    p, pp = sp.symbols("p pp")
    PP = L.to_sympy(L.sides(L.part(disp, "P ="))[1], {"p'": pp, "p": p})
    QQ = L.to_sympy(L.sides(L.part(disp, "q ="))[1], {"p'": pp, "p": p})
    spm = L.sides(L.part(disp, r"s_\pm ="))[1]
    s_plus = L.to_sympy(spm, {"M": M, r"m_\mathrm B": m, "q^2": q2}, sign=1)
    s_minus = L.to_sympy(spm, {"M": M, r"m_\mathrm B": m, "q^2": q2}, sign=-1)
    coeffs = readme_bcoeffs(M, m, q2, f, s_plus, s_minus)

    def basis(e):
        e = sp.expand(e.subs({P_: PP, Q_: QQ}).subs(coeffs))
        return tuple(sp.expand(e.coeff(x)) for x in (G_, p, pp))

    return basis(vec), basis(ax), s_plus, s_minus


def readme_bcoeffs(M, m, q2, f, s_plus, s_minus):
    """The loop reads b after a and d after c, because b contains a and d
    contains c."""
    disp = L.display(r"F = f_\perp,\qquad G = g_\perp")
    toks = {
        "M": M,
        r"m_\mathrm B": m,
        "q^2": q2,
        "f_+": f["fplus"],
        r"f_\perp": f["fperp"],
        "f_0": f["f0"],
        "g_+": f["gplus"],
        r"g_\perp": f["gperp"],
        "g_0": f["g0"],
        "s_+": s_plus,
        "s_-": s_minus,
    }
    out = {}
    for k in BCOEFFS:
        lhs, rhs = L.sides(L.part(disp, k + " ="))
        out[k] = L.to_sympy(rhs, {**toks, **{c: out[c] for c in out}})
    return {sp.Symbol("c_" + k): v for k, v in out.items()}


@derivation("cd.bcurrent")
def check_bcurrent():
    """The README's regrouped current, with F, G, a, b, c, d, is Meinel's 2018
    eqs. 1-2 (the V - A combination)."""
    M, m, q2 = sp.symbols("M m_B q2", positive=True)
    f = {
        k: sp.Symbol(k)
        for k in ("fplus", "fperp", "f0", "gplus", "gperp", "g0")
    }
    vec, ax, s_plus, s_minus = readme_bcurrent(M, m, q2, f)
    mv, ma = meinel_current(M, m, q2, f, s_plus, s_minus)
    return [
        in_source(
            "Meinel 2018, eqs. 1-2 and s_+- as transcribed",
            MEINEL18,
            *MEINEL_CURRENT,
        ),
        exact(
            "s_+ - s_- = README's (M +- m_B)^2 - q^2 differ by 4 M m_B",
            s_plus - s_minus - 4 * M * m,
        ),
        exact(
            "vector part: README (F, a + b, a - b) on (gamma, p, p') = "
            "Meinel's eq. 1",
            sum((a - b) ** 2 for a, b in zip(vec, mv)),
        ),
        exact(
            "axial part: J = V - A = u-bar[... + g5 (eq. 2's bracket)]u: "
            "README (G, c + d, c - d) = Meinel's",
            sum((a - b) ** 2 for a, b in zip(ax, ma)),
        ),
    ]


ZW_PIN = r"c = \frac{(M - m_\mathrm B)\thinspace w\left["


ZEXP_PIN = r"f(q^2) = \frac{a_0^f + a_1^fz + a_2^fz^2}"
# Meinel 2017, eq. 3 and the text after it. Meinel 2018, eqs. 10-13, has the
# same f and z.
MEINEL_F = (
    r"f(q^2) = \frac{1}{1-q^2/(m_{\rm pole}^f)^2} "
    r"\sum_{n=0}^{n_{\rm max}} a_n^f [z(q^2)]^n"
)
MEINEL_Z = (
    r"\frac{\sqrt{t_+-q^2}-\sqrt{t_+-t_0}}{\sqrt{t_+-q^2}+\sqrt{t_+-t_0}}"
)
MEINEL_17_TEXT = (
    r"with $t_0 = q^2_{\rm max} = (m_{\Lambda_c} - m_{\Lambda})^2$ and "
    r"$t_+ = (m_D + m_K)^2$",
    r"$m_{\rm pole}^{f_+,f_\perp}=2.112$ GeV, "
    r"$m_{\rm pole}^{f_0}=2.318$ GeV, $m_{\rm pole}^{g_+,g_\perp}=2.460$ GeV, "
    r"$m_{\rm pole}^{g_0}=1.968$ GeV",
)
MEINEL_18_TEXT = (
    r"t_+ = (m_D + m_\pi)^2",
    r"t_0 = q^2_{\rm max} = (m_{\Lambda_c} - m_N)^2",
    r"$f_+$, $f_\perp$, $h_+$, $h_\perp$ && $1^-$ && $2.010$ \\",
    r"$f_0$ && $0^+$ && $2.351$ \\",
    r"$g_+$, $g_\perp$, $\widetilde{h}_+$, $\widetilde{h}_\perp$ && $1^+$ && "
    r"$2.423$ \\",
    r"$g_0$ && $0^-$ && $1.870$ \\",
)
SUPPLEMENTS = {
    MEINEL17: "anc/LambdacLambda_results.dat",
    MEINEL18: "anc/Lambdacproton_results.dat",
}


def nominal_fit(tarball):
    text = latex.tex_source(tarball)
    if text is None:
        return None
    rows = re.findall(
        r"\$a_([012])\^\{([^$]+)\}\$[\s&]*\$(?:\\wm)?\s*(-?[\d.]+)\\pm", text
    )
    short = {
        r"f_\perp": "fperp",
        "f_+": "fplus",
        "f_0": "f0",
        r"g_\perp,g_+": "gpp",
        r"g_\perp": "gperp",
        "g_+": "gplus",
        "g_0": "g0",
    }
    return {f"a{n}_{short[f]}": v for n, f, v in rows if f in short}


@derivation("cd.zexp")
def check_zexp():
    """The page's f(q^2), z and t_0 are the z expansion of Meinel (2017, 2018)
    with three terms. The values of the supplemental files round to the
    nominal fits of the two tables."""
    q2, pole, z, tp, t0, M, m = sp.symbols(
        "q2 m_pole z t_p t_0 M m_B", positive=True
    )
    a = sp.symbols("a_0:3")
    disp = L.display(ZEXP_PIN)
    tok = {"q^2": q2, "t_+": tp, "t_0": t0, r"m_{\rm pole}^f": pole, "z": z}
    page = L.to_sympy(
        L.sides(L.part(disp, "f(q^2) ="))[1],
        tok | {f"a_{n}^f": a[n] for n in range(3)},
    )
    factor, summand = MEINEL_F.split(" = ", 1)[1].split(
        r"\sum_{n=0}^{n_{\rm max}}"
    )
    n, an = sp.symbols("n a_n")
    term = L.to_sympy(
        summand.replace("[z(q^2)]^n", "z^{n}"), {"a_n^f": an, "z": z, "n": n}
    )
    tex = L.to_sympy(factor, tok) * sum(
        term.subs({an: a[k], n: k}) for k in range(3)
    )
    page_z = L.to_sympy(L.sides(L.part(disp, "z ="))[1], tok)
    page_t0 = L.to_sympy(
        L.sides(L.part(disp, "t_0 ="))[1], {"M": M, r"m_\mathrm B": m}
    )
    said = L.line("Here $f$ stands for each of the six form factors")
    out = [
        in_source(
            "2017: eq. 3, z, t_0, t_+ and the pole masses as transcribed",
            MEINEL17,
            MEINEL_F,
            MEINEL_Z,
            *MEINEL_17_TEXT,
        ),
        in_source(
            "2018: eqs. 10-13 and the poles of Table IV as transcribed",
            MEINEL18,
            MEINEL_F,
            MEINEL_Z,
            *MEINEL_18_TEXT,
        ),
        exact("the page's f(q^2) = eq. 3 with n_max = 2", page - tex),
        exact("the page's z = theirs", page_z - L.to_sympy(MEINEL_Z, tok)),
        exact("the page's t_0 = (M - m_B)^2, theirs", page_t0 - (M - m) ** 2),
        Result(
            "the page's t_+: (m_D + m_K)^2 for Lambda, (m_D + m_pi)^2 for n",
            r"$(m_\mathrm D + m_\mathrm K)^2$ for $\Lambda$ and "
            r"$(m_\mathrm D + m_\pi)^2$ for $\mathrm n$" in said,
            "in the page's sentence",
        ),
    ]
    for tarball, member in SUPPLEMENTS.items():
        what = f"the values of {member} round to the nominal fit of the table"
        table = nominal_fit(tarball)
        if table is None:
            out.append(absent(what, tarball))
            continue
        digits = dict(
            line.split()
            for line in latex.tar_member(tarball, member).splitlines()
        )
        bad = [
            k for k, v in table.items() if not rounds_to(float(digits[k]), v)
        ]
        out.append(
            Result(
                what,
                len(table) == 17 and not bad,
                f"differ: {bad}" if bad else f"{len(table)} values",
            )
        )
    return out


def readme_zw(sym):
    disp = L.display(ZW_PIN)
    sides_w = L.sides(L.part(disp, "w ="))
    toks = {
        "z": sym["z"],
        "s_-": sym["sm"],
        "t_+": sym["tp"],
        "t_0": sym["t0"],
        "q^2": sym["q2"],
    }
    w_forms = [L.to_sympy(s_, toks) for s_ in sides_w[1:]]
    c = L.to_sympy(
        L.sides(L.parts(disp)[0])[1],
        {
            "M": sym["M"],
            r"m_\mathrm B": sym["m"],
            "w": sym["w"],
            "z": sym["z"],
            "q^2": sym["q2"],
            "a_1^{g_+}": sym["a1p"],
            r"a_1^{g_\perp}": sym["a1q"],
            "a_2^{g_+}": sym["a2p"],
            r"a_2^{g_\perp}": sym["a2q"],
            r"m_{\rm pole}^{g_+}": sym["mg"],
        },
    )
    return w_forms, c


@derivation("cd.zw")
def check_zw():
    """z = s_- w, and if g_+ and g_perp share a_0 and the pole, the README's c
    is (M - m)(g_+ - g_perp)/s_- (no 0/0)."""
    u, v, m, a0 = sp.symbols("u v m_B a0", positive=True)
    tp, mg = sp.symbols("t_p m_g", positive=True)
    a1p, a1q, a2p, a2q = sp.symbols("a1p a1q a2p a2q", real=True)
    q2, t0 = tp - u**2, tp - v**2
    M = m + sp.sqrt(t0)
    z = (u - v) / (u + v)
    sm = (M - m) ** 2 - q2  # s_- (cd.bcurrent)
    sym = dict(
        z=z,
        sm=sm,
        tp=tp,
        t0=t0,
        q2=q2,
        M=M,
        m=m,
        w=sp.Symbol("w"),
        a1p=a1p,
        a1q=a1q,
        a2p=a2p,
        a2q=a2q,
        mg=mg,
    )
    w_forms, c = readme_zw(sym)
    pole = 1 / (1 - q2 / mg**2)
    gp = (a0 + a1p * z + a2p * z**2) * pole
    gq = (a0 + a1q * z + a2q * z**2) * pole
    c_def = (M - m) * (gp - gq) / sm
    return [
        exact(
            "w = z/s_- = 1/(sqrt(t_+ - q^2) + sqrt(t_+ - t_0))^2 "
            "(t_0 = (M - m_B)^2)",
            (w_forms[0] - w_forms[1]) ** 2,
        ),
        exact(
            "README c (w the README's) = (M - m_B)(g_+ - g_perp)/s_- of "
            "the z expansions sharing a_0 and the pole",
            c.subs(sym["w"], w_forms[1]) - c_def,
        ),
        exact(
            "g_+ = g_perp at q^2 = t_0 (Meinel 2018 eq. 7): z = 0 there",
            (gp - gq).subs(u, v),
        ),
    ]


BILINEAR_PIN = (
    r"\sum\vert\mathcal M\vert^2 = "
    r"\tfrac12 G_F^2\vert V_{cq}\vert^2\thinspace W"
)
K_LINES = (r"K_{qq} = -32\left[", r"K_S = -64\left[", r"+ (aP + bq)^2\right)")


def readme_W(dots, co, M, m, q2):
    disp = L.display(BILINEAR_PIN)
    pre = L.to_sympy(
        L.sides(L.parts(disp)[0])[1],
        {"G_F": 1, r"\vert V_{cq}\vert": 1, "W": 1},
    )
    toks = {
        "M": M,
        r"m_\mathrm B": m,
        "s_+": (M + m) ** 2 - q2,
        "s_-": (M - m) ** 2 - q2,
        **co,
    }
    P2 = 2 * (M**2 + m**2) - q2  # README's P^2, P.q (cd.onshell)
    Pq = M**2 - m**2
    sq = {
        "(aP + bq)^2": co["a"] ** 2 * P2
        + 2 * co["a"] * co["b"] * Pq
        + co["b"] ** 2 * q2,
        "(cP + dq)^2": co["c"] ** 2 * P2
        + 2 * co["c"] * co["d"] * Pq
        + co["d"] ** 2 * q2,
    }
    K = {}
    for pin in K_LINES:
        for part in L.parts(L.display(pin)):
            lhs, rhs = L.sides(part)
            K[lhs] = L.to_sympy(rhs, {**toks, **sq})
    w_rhs = L.sides(L.part(disp, "W ="))[1]
    return pre, L.to_sympy(w_rhs, {**dots, **{k: v for k, v in K.items()}})


def W_dot_tokens(P, q, l, k):
    return {
        r"p_\ell\cdot p_\nu": mdot(l, k),
        r"(P\cdot p_\ell)": mdot(P, l),
        r"(P\cdot p_\nu)": mdot(P, k),
        r"(q\cdot p_\ell)": mdot(q, l),
        r"(q\cdot p_\nu)": mdot(q, k),
    }


@functools.cache
def baryon_trace_point(seed):
    gam, g5, one = dirac()
    gen = rng(seed)
    M = sp.Rational(gen.randint(20, 30), 10)
    m = sp.Rational(gen.randint(9, 13), 10)
    v = sp.Rational(gen.randint(11, 19), 10)
    w = sp.Rational(gen.randint(1, 9), 10)
    Ep, Pp = m * (v + 1 / v) / 2, m * (v - 1 / v) / 2
    p, pp = (
        (M, 0, 0, 0),
        (Ep, Pp * 2 * w / (1 + w**2), 0, Pp * (1 - w**2) / (1 + w**2)),
    )
    l = tuple(sp.Rational(gen.randint(-9, 9), 10) for _ in range(4))
    k = tuple(sp.Rational(gen.randint(-9, 9), 10) for _ in range(4))
    P = [a + b for a, b in zip(p, pp)]
    q = [a - b for a, b in zip(p, pp)]
    co = {s: sp.Symbol(s, real=True) for s in BCOEFFS}
    g = [1, -1, -1, -1]
    Gam = [
        co["F"] * gam[i]
        + (co["a"] * P[i] + co["b"] * q[i]) * one
        + g5 * (co["G"] * gam[i] + (co["c"] * P[i] + co["d"] * q[i]) * one)
        for i in range(4)
    ]
    Gbar = [gam[0] * G.H * gam[0] for G in Gam]
    Hm = [
        [
            (
                (slash(pp) + m * one) * Gam[i] * (slash(p) + M * one) * Gbar[j]
            ).trace()
            for j in range(4)
        ]
        for i in range(4)
    ]
    Lm = [
        [
            g[i]
            * g[j]
            * (
                slash(k) * gam[i] * (one - g5) * slash(l) * (one + g5) * gam[j]
            ).trace()
            for j in range(4)
        ]
        for i in range(4)
    ]
    trace = sp.expand(
        sum(Hm[i][j] * Lm[i][j] for i in range(4) for j in range(4))
    )
    q2 = mdot(q, q)
    return trace, co, (M, m, q2, P, q, l, k, p, pp)


@derivation("cd.bilinear")
def check_bilinear():
    """Summed over the spins, Meinel's current with the V-A lepton tensor gives
    the README's W (explicit traces)."""
    out = []
    for seed in (1, 2, 3):
        trace, co, (M, m, q2, P, q, l, k, p, pp) = baryon_trace_point(seed)
        pre, W = readme_W(W_dot_tokens(P, q, l, k), co, M, m, q2)
        out.append(
            exact(
                f"point {seed}: H^{{mu nu}} L_{{mu nu}} = README W "
                "(any F, G, a, b, c, d; on-shell baryons)",
                sp.expand(W) - trace,
            )
        )
    trace, co, (M, m, q2, P, q, l, k, p, pp) = baryon_trace_point(1)
    out.append(
        Result(
            "the trace is real: no eps tensor survives",
            sp.im(trace) == 0 and not trace.has(sp.I),
            "as written",
        )
    )
    out.append(
        Result(
            "README's prefactor: sum |M|^2 = (G_F^2 |V_cq|^2 / 2) W, "
            "H_eff = G_F/sqrt(2) V_cq [V - A][V - A]",
            pre == sp.Rational(1, 2),
            f"{pre}",
        )
    )
    return out


@derivation("cd.free_quark")
def check_free_quark():
    """With all form factors 1, the current is the free-quark V - A current,
    and the README's W is 256 (p.l)(p'.nu)."""
    M, m, q2 = sp.symbols("M m_B q2", positive=True)
    f = {k: 1 for k in ("fplus", "fperp", "f0", "gplus", "gperp", "g0")}
    s_plus, s_minus = (M + m) ** 2 - q2, (M - m) ** 2 - q2
    co = {
        str(k)[2:]: v
        for k, v in readme_bcoeffs(M, m, q2, f, s_plus, s_minus).items()
    }
    p, pp, l, k = (
        sp.symbols(f"{v}0:4", real=True) for v in ("p", "pp", "l", "k")
    )
    P = [a + b for a, b in zip(p, pp)]
    q = [a - b for a, b in zip(p, pp)]
    _, W = readme_W(W_dot_tokens(P, q, l, k), co, M, m, mdot(q, q))

    def readme_free():
        lhs, rhs = L.sides(
            L.between(
                L.line("the free-quark current, $W ="),
                "the free-quark current, $",
                "$",
            )
        )
        return L.to_sympy(
            rhs,
            {r"(p\cdot p_\ell)": mdot(p, l), r"(p'\cdot p_\nu)": mdot(pp, k)},
        )

    free = readme_free()
    return [
        Result(
            "all form factors 1: F = G = 1, a = b = c = d = 0 by the "
            "README's coefficients",
            co == {"F": 1, "G": 1, "a": 0, "b": 0, "c": 0, "d": 0},
            f"{co}",
        ),
        exact(
            "README W = README's 256 (p.p_l)(p'.p_nu) for any momenta",
            sp.expand(W - free),
        ),
    ]


MEINEL_RATE = (  # eq. 17, one snippet per term
    r"\frac{G_F^2 |V_{cd}|^2 \sqrt{s_+s_-} }{768 \pi ^3 m_{\Lambda_c}^3 } "
    r"\left(1-\frac{m_\ell^2}{q^2}\right)^2",
    r"\times\Bigg\{4 \left(m_\ell^2+2 q^2\right) "
    r"\left( s_+ \left[  g_\perp  \right]^2 "
    r"+ s_- \left[f_\perp\right]^2 \right)",
    r"+2 \frac{m_\ell^2+2 q^2}{q^2} "
    r"\left(s_+ \left[\left(m_{\Lambda_c}-m_N\right) g_+ \right]^2"
    r"+s_- \left[\left(m_{\Lambda_c}+m_N\right)f_+ \right]^2\right)",
    r"+\frac{6 m_\ell^2}{q^2} "
    r"\left(s_+ \left[ \left(m_{\Lambda_c}-m_N\right) f_0 \right]^2 "
    r"+ s_- \left[ \left(m_{\Lambda_c}+m_N\right) g_0  \right]^2"
    r"\right)\Bigg\}.",
)


def meinel_rate(M, m, ml, q2, f):
    """This is eq. 17 of Meinel 2018, as transcribed, over G_F^2 |V|^2."""
    sp_, sm = (M + m) ** 2 - q2, (M - m) ** 2 - q2
    return (
        mp.sqrt(sp_ * sm)
        / (768 * mp.pi**3 * M**3)
        * (1 - ml**2 / q2) ** 2
        * (
            4
            * (ml**2 + 2 * q2)
            * (sp_ * f["gperp"] ** 2 + sm * f["fperp"] ** 2)
            + 2
            * (ml**2 + 2 * q2)
            / q2
            * (
                sp_ * ((M - m) * f["gplus"]) ** 2
                + sm * ((M + m) * f["fplus"]) ** 2
            )
            + 6
            * ml**2
            / q2
            * (sp_ * ((M - m) * f["f0"]) ** 2 + sm * ((M + m) * f["g0"]) ** 2)
        )
    )


def readme_rate(M, m, ml, q2, f):
    """The factor 1/(512 pi^3 M^2) comes from the three-body phase space:
    d^2 Gamma/(dE_B dE_l) = |M|^2-bar/(64 pi^3 M), |M|^2-bar = W/4 and
    dq^2 = 2M dE_B."""
    E_B = (M**2 + m**2 - q2) / (2 * M)
    pB = mp.sqrt(E_B**2 - m**2)
    Q = mp.sqrt(q2)
    El_s, pl_s = (q2 + ml**2) / (2 * Q), (q2 - ml**2) / (2 * Q)
    lo, hi = (
        ((M - E_B) * El_s - pB * pl_s) / Q,
        ((M - E_B) * El_s + pB * pl_s) / Q,
    )
    Ms, ms, q2s = sp.symbols("M m_B q2", positive=True)
    fs = {k: sp.Symbol(k) for k in f}
    co = {
        str(k)[2:]: v
        for k, v in readme_bcoeffs(
            Ms, ms, q2s, fs, (Ms + ms) ** 2 - q2s, (Ms - ms) ** 2 - q2s
        ).items()
    }
    dots = sp.symbols("d_lk d_Pl d_Pk d_ql d_qk")
    tok = dict(
        zip(
            (
                r"p_\ell\cdot p_\nu",
                r"(P\cdot p_\ell)",
                r"(P\cdot p_\nu)",
                r"(q\cdot p_\ell)",
                r"(q\cdot p_\nu)",
            ),
            dots,
        )
    )
    _, W = readme_W(tok, co, Ms, ms, q2s)
    Wf = sp.lambdify((*dots, Ms, ms, q2s, *fs.values()), W, "mpmath")

    def integrand(El):
        Enu = M - E_B - El
        pl = mp.sqrt(El**2 - ml**2)
        c = (Enu**2 - pB**2 - pl**2) / (2 * pB * pl)
        s = mp.sqrt(max(1 - c**2, 0))
        p, pp = (M, 0, 0, 0), (E_B, 0, 0, pB)
        lv = (El, pl * s, 0, pl * c)
        kv = tuple(a - b - c_ for a, b, c_ in zip(p, pp, lv))
        P = [a + b for a, b in zip(p, pp)]
        q = [a - b for a, b in zip(p, pp)]
        d = (mdot(lv, kv), mdot(P, lv), mdot(P, kv), mdot(q, lv), mdot(q, kv))
        return Wf(*d, M, m, q2, *f.values())

    return mp.quad(integrand, [lo, hi]) / (512 * mp.pi**3 * M**2)


@derivation("cd.lc_rate")
def check_lc_rate():
    """Integrated over the lepton energy, the README's W gives Meinel's
    dGamma/dq^2 (2018 eq. 17) to 30 digits."""
    gen = rng(5)
    worst = mp.mpf(0)
    with mp.workdps(40):
        for _ in range(3):
            M, m, ml = (
                mp.mpf("2.28646"),
                mp.mpf("0.939565") + gen.random() / 5,
                mp.mpf("0.1056584") * gen.random(),
            )
            q2 = ml**2 + (mp.mpf(gen.random()) * 0.9 + 0.05) * (
                (M - m) ** 2 - ml**2
            )
            f = {
                k: mp.mpf(gen.uniform(-1.5, 1.5))
                for k in ("fplus", "fperp", "f0", "gplus", "gperp", "g0")
            }
            a, b = readme_rate(M, m, ml, q2, f), meinel_rate(M, m, ml, q2, f)
            worst = worst_of((worst, abs(a / b - 1)))
    return [
        in_source("Meinel 2018, eq. 17 as transcribed", MEINEL18, *MEINEL_RATE),
        Result(
            "README W integrated over E_l (fixed q^2) = Meinel's eq. 17 "
            "(any form factors, m_l, m_B)",
            worst < mp.mpf(10) ** -30,
            f"max rel. difference {mp.nstr(worst, 3)} at 3 points, 40 digits",
        ),
    ]


def leptonic_rate(lepton_mass, helicity):
    """The current of a pseudoscalar is proportional to its momentum."""
    m, v = lepton_mass, sp.Symbol("v", positive=True)
    E, P = m * (v + 1 / v) / 2, m * (v - 1 / v) / 2
    l, nu = (E, 0, 0, P), (P, 0, 0, -P)
    J = [a + b for a, b in zip(l, nu)]
    s = (helicity * P / m, 0, 0, helicity * E / m)
    return lepton_trace(J, (0, 0, 0, 0), nu, projector(l, m, s))


@derivation("cd.tau_pol")
def check_tau_pol():
    """D(s)+ -> l+ nu: the spin-0 parent and the left-handed nu make the l+
    left-handed (P = -1)."""
    m = sp.Symbol("m_l", positive=True)
    up, down = leptonic_rate(m, 1), leptonic_rate(m, -1)
    pol = sp.simplify((up - down) / (up + down))
    readme_P = L.to_sympy(L.sides(L.inline(r"\mathcal P = -1"))[1], {})
    return [
        exact(
            "|M|^2 of helicity +1/2 = 0 (any lepton mass): the l+ is "
            "left-handed",
            up,
        ),
        Result(
            "P = (|M|^2(+) - |M|^2(-))/(sum) = -1 = the README's P",
            pol == -1 and readme_P == -1,
            f"P = {pol}",
        ),
    ]


@functools.cache
def tau_two_body(spin_one):
    gam, g5, one = dirac()
    mt, mh = sp.symbols("m_tau m_h", positive=True)
    c = sp.Symbol("c", real=True)
    sn = sp.sqrt(1 - c**2)
    Eh, pp = (mt**2 + mh**2) / (2 * mt), (mt**2 - mh**2) / (2 * mt)
    ph, k = (Eh, pp * sn, 0, pp * c), (pp, -pp * sn, 0, -pp * c)
    rho = projector((mt, 0, 0, 0), mt, (0, 0, 0, 1))
    g = [1, -1, -1, -1]
    if not spin_one:
        M2 = (
            slash(ph) * (one - g5) * slash(k) * (one + g5) * slash(ph) * rho
        ).trace()
    else:
        M2 = 0
        for a in range(4):
            for b in range(4):
                Pab = -g[a] * int(a == b) + ph[a] * ph[b] * g[a] * g[b] / mh**2
                if Pab != 0:
                    M2 += (
                        Pab
                        * (
                            gam[a]
                            * (one - g5)
                            * slash(k)
                            * (one + g5)
                            * gam[b]
                            * rho
                        ).trace()
                    )
    M2 = sp.factor(sp.simplify(sp.expand(M2)))
    return M2, c, mt, mh


def asymmetry(density, c):
    return sp.simplify(sp.diff(density, c) / density.subs(c, 0))


TAU_ANG_PIN = (
    r"\frac{dN}{d\cos\theta} = \frac{1 + a\thinspace\mathcal P\cos\theta}{2}"
)


def readme_tau_ang(a, P, ct, mt, mr):
    disp = L.display(TAU_ANG_PIN)
    dist = L.to_sympy(
        L.sides(L.parts(disp)[0])[1],
        {"a": a, r"\mathcal P": P, r"\cos\theta": ct},
    )
    sides = L.sides(L.part(disp, r"a_\pi ="))
    assert sides[:2] == [r"a_\pi", r"a_\mathrm K"], sides
    spin0 = [L.to_sympy(sides[2], {})]
    arho = L.to_sympy(
        L.sides(L.part(disp, r"a_\rho ="))[1], {r"m_\tau": mt, r"m_\rho": mr}
    )
    return dist, spin0, arho


@derivation("cd.tau_ang")
def check_tau_ang():
    """tau+ -> h+ anti-nu: (1 + a P cos)/2 with a = -1 (spin 0) and a_rho
    (spin 1) from the traces, and PDG's xi agree."""
    a, P, ct = sp.symbols("a P c")
    mt, mh = sp.symbols("m_tau m_h", positive=True)
    dist, spin0, arho = readme_tau_ang(a, P, ct, mt, mh)
    M2_0, c0, mt0, mh0 = tau_two_body(False)
    M2_1, c1, mt1, mh1 = tau_two_body(True)
    a0 = asymmetry(M2_0, c0)  # The spin is along +z, so P = +1.
    a1 = asymmetry(M2_1, c1).subs({mt1: mt, mh1: mh})
    pulls = {
        k: (PDG.TAU_DECAY_PARAMETERS[k][0] - PDG.TAU_VA[k])
        / PDG.TAU_DECAY_PARAMETERS[k][1]
        for k in ("xi(pi)", "xi(rho)", "xi(a1)")
    }
    return [
        exact(
            "the distribution is normalised: int (1 + a P cos)/2 dcos "
            "over [-1, 1] = 1",
            sp.integrate(dist, (ct, -1, 1)) - 1,
        ),
        exact(
            "tau+ -> pi+ (K+) anti-nu: |M|^2 = 2 m_tau^2 "
            "(m_tau^2 - m^2)(1 - cos theta), spin up",
            M2_0 - 2 * mt0**2 * (mt0**2 - mh0**2) * (1 - c0),
        ),
        exact(
            "a_pi = a_K = -1 = the spin-0 trace's asymmetry",
            sum((s_ - a0) ** 2 for s_ in spin0),
        ),
        exact(
            "a_rho = README = the spin-1 trace's asymmetry, summed over "
            "the hadron's spin",
            arho - a1,
        ),
        exact(
            "the anti-nu_tau of a two-body mode goes opposite: asymmetry "
            "-a (cos -> -cos)",
            asymmetry(M2_0.subs(c0, -c0), c0) + a0,
        ),
        Result(
            "PDG 2026's chirality parameters xi(pi), xi(rho), xi(a1) "
            "agree with the V-A value 1 within 2 sigma, on the "
            "README's pages",
            all(abs(p_) < 2 for p_ in pulls.values())
            and readme_pages("chirality parameters")
            == pages_of(("xi(pi)", "xi(rho)", "xi(a1)")),
            ", ".join(f"{k} {v:+.2f} sigma" for k, v in pulls.items()),
        ),
    ] + [tau_parameter(k) for k in pulls]


def readme_pages(after):
    line = L.line(after)
    a, b = re.search(
        re.escape(after) + r".*?\(pp\. (\d+)–(\d+)\)", line
    ).groups()
    return int(a), int(b)


def pages_of(names):
    pages = [PDG.TAU_DECAY_PARAMETERS[n][2] for n in names]
    return min(pages), max(pages)


@functools.cache
def michel_matrix_element():
    gam, g5, one = dirac()
    a, b, c, p, s = (sp.symbols(f"{v}0:4", real=True) for v in "abcps")
    m = sp.Symbol("m", positive=True)
    g = [1, -1, -1, -1]
    rho = projector(p, m, s)
    L1 = [
        [
            (
                slash(a) * gam[i] * (one - g5) * slash(b) * (one + g5) * gam[j]
            ).trace()
            for j in range(4)
        ]
        for i in range(4)
    ]
    L2 = [
        [
            (gam[i] * (one - g5) * slash(c) * (one + g5) * gam[j] * rho).trace()
            for j in range(4)
        ]
        for i in range(4)
    ]
    M2 = sp.expand(
        sum(
            L1[i][j] * L2[i][j] * g[i] * g[j]
            for i in range(4)
            for j in range(4)
        )
    )
    return M2, (a, b, c, p, s, m)


def two_body_tensor():
    Q0 = sp.Symbol("Q0", positive=True)
    th, ph = sp.symbols("theta phi", real=True)
    w = Q0 / 2
    n = (sp.sin(th) * sp.cos(ph), sp.sin(th) * sp.sin(ph), sp.cos(th))
    k1, k2 = (w, *[w * x for x in n]), (w, *[-w * x for x in n])
    # The factor 1/8 comes from d^3k1/(2E1) delta(Q0 - 2|k1|) /(2E2)
    # = w^2 dw dOmega/(4 w^2) delta(Q0 - 2w) = dOmega/8.
    I = [
        [
            sp.integrate(
                sp.integrate(k1[i] * k2[j] * sp.sin(th) / 8, (th, 0, sp.pi)),
                (ph, 0, 2 * sp.pi),
            )
            for j in range(4)
        ]
        for i in range(4)
    ]
    return I, Q0


MICHEL_PIN = r"\frac{dN_\ell}{dx} = 2x^2(3 - 2x)"


def readme_michel(x):
    disp = L.display(MICHEL_PIN)
    get = lambda start: L.to_sympy(L.sides(L.part(disp, start))[1], {"x": x})
    return (
        get(r"\frac{dN_\ell}{dx} ="),
        get(r"a_\ell ="),
        get(r"\frac{dN_\nu}{dx} ="),
        get(r"a_\nu ="),
    )


@derivation("cd.michel")
def check_michel():
    """tau+ -> l+ nu anti-nu (V-A, massless): the README's spectra and
    asymmetries, which are Michel's with V-A parameters."""
    M2, (a, b, c4, p, s, m) = michel_matrix_element()
    ps = readme_pol()[1](p, m, s)  # The tau+ also takes p + m s.
    out = [
        exact(
            "|M|^2 = 128 ((p + m s).p_nu_l)(p_l.p_anti-nu_tau), p + m s "
            "by the spin rule (traces)",
            M2 - 128 * mdot(ps, a) * mdot(b, c4),
        ),
        exact(
            "|M|^2 symmetric in l+ <-> anti-nu_tau: the anti-nu_tau has "
            "the l+'s spectrum and asymmetry",
            (128 * mdot(ps, a) * mdot(b, c4))
            - (128 * mdot(ps, a) * mdot(c4, b)),
        ),
    ]
    I, Q0 = two_body_tensor()
    out.append(
        exact(
            "int k1^a k2^b over massless two-body phase space = "
            "(pi/24)(Q^2 g^ab + 2 Q^a Q^b)",
            sum(
                (
                    I[i][j]
                    - sp.pi
                    / 24
                    * (
                        Q0**2 * (1 if i == j == 0 else -1 if i == j else 0)
                        + 2 * (Q0 if i == 0 else 0) * (Q0 if j == 0 else 0)
                    )
                )
                ** 2
                for i in range(4)
                for j in range(4)
            ),
        )
    )
    x, ct, mm = (
        sp.Symbol("x", positive=True),
        sp.Symbol("c", real=True),
        sp.Symbol("m", positive=True),
    )
    E = x * mm / 2
    st = sp.sqrt(1 - ct**2)
    k = (E, E * st, 0, E * ct)
    pp_ = (mm, 0, 0, mm)
    Q = [mm - k[0], -k[1], -k[2], -k[3]]
    gQ = lambda u, v: mdot(Q, Q) * mdot(u, v) + 2 * mdot(Q, u) * mdot(Q, v)
    # The factor E comes from d^3k/2E -> E dE.
    dens_l = sp.expand(E * gQ(pp_, k))
    # For the nu_l, g_ab I^ab = (pi/24) 6 Q^2 gives the factor 6 Q^2.
    dens_nu = sp.expand(E * mdot(pp_, k) * 6 * mdot(Q, Q))
    spec = lambda d: sp.factor(sp.integrate(d, (ct, -1, 1)))
    norm = lambda f: f / sp.integrate(f, (x, 0, 1))
    Nl, al, Nn, an = readme_michel(x)
    out += [
        exact(
            "l+: README dN/dx = the trace's spectrum, normalised",
            norm(spec(dens_l)) - Nl,
        ),
        exact(
            "l+: README a_l = the trace's asymmetry about the tau spin",
            asymmetry(dens_l, ct) - al,
        ),
        exact(
            "nu_l: README dN/dx = the trace's spectrum, normalised",
            norm(spec(dens_nu)) - Nn,
        ),
        exact(
            "nu_l: README a_nu = the trace's asymmetry",
            asymmetry(dens_nu, ct) - an,
        ),
        exact(
            "README's spectra are normalised to one product",
            (sp.integrate(Nl, (x, 0, 1)) - 1) ** 2
            + (sp.integrate(Nn, (x, 0, 1)) - 1) ** 2,
        ),
    ]
    said = L.line(r"These are Michel's spectra with the V−A parameters")
    va = re.search(
        r"\$\\rho = \\delta = (\d)/(\d)\$, \$\\xi = (\d)\$ and "
        r"\$\\eta = (\d)\$",
        said,
    ).groups()
    rho = delta = sp.Rational(int(va[0]), int(va[1]))
    xi, eta = int(va[2]), int(va[3])
    michel = x**2 * (
        3 * (1 - x)
        + 2 * rho / 3 * (4 * x - 3)
        + ct * xi * ((1 - x) + 2 * delta / 3 * (4 * x - 3))
    )
    out.append(
        exact(
            "Michel's x^2[3(1 - x) + (2 rho/3)(4x - 3) + xi cos "
            "((1 - x) + (2 delta/3)(4x - 3))] with the README's V-A values "
            "(eta = 0 term absent for massless l+) = README's l+ density",
            (norm(spec(michel)) - Nl) ** 2
            + (asymmetry(michel, ct) - al) ** 2
            + eta**2,
        )
    )
    pulls = {
        k_: (PDG.TAU_DECAY_PARAMETERS[k_][0] - PDG.TAU_VA[k_])
        / PDG.TAU_DECAY_PARAMETERS[k_][1]
        for k_ in (
            "rho(e or mu)",
            "xi(e or mu)",
            "eta(e or mu)",
            "(delta xi)(e or mu)",
        )
    }
    out.append(
        Result(
            "PDG 2026's fits of the tau Michel parameters (e or mu) agree with "
            "V-A within 2 sigma, on the README's pages, and the README's "
            "values are PDG's V-A predictions",
            all(abs(p_) < 2 for p_ in pulls.values())
            and float(rho) == PDG.TAU_VA["rho(e or mu)"]
            and xi == PDG.TAU_VA["xi(e or mu)"]
            and eta == PDG.TAU_VA["eta(e or mu)"]
            and readme_pages("which PDG's fits match")
            == pages_of(tuple(pulls)),
            ", ".join(f"{k_} {v:+.2f} sigma" for k_, v in pulls.items()),
        )
    )
    return out + [tau_parameter(k_) for k_ in pulls]


@derivation("cd.tau_frame")
def check_tau_frame():
    """The cascade needs an isotropic decay, but the decay of the polarized
    tau+ is not isotropic, so the tau+ decays in its parent's frame."""
    M2, c, mt, mh = tau_two_body(False)
    zt = sp.Symbol("z", positive=True)
    # The tau's spin points backwards for P = -1.
    Es, ps = (mt**2 + mh**2) / (2 * mt), (mt**2 - mh**2) / (2 * mt)
    cos_z = (zt * mt - Es) / ps
    weight = M2.subs(c, -cos_z)
    flatness = sp.simplify(sp.diff(sp.simplify(weight / M2.subs(c, 0)), zt))
    return [
        exact(
            "isotropic decay: z = (E* + p* cos)/m flat (dz/dcos constant): "
            "F_Y->X depends on z alone",
            sp.diff(sp.diff(Es / mt + ps / mt * c, c), c),
        ),
        Result(
            "tau+ -> pi+ anti-nu with P = -1: dN/dz is not flat "
            "(it rises with z), so no F_tau->pi(x/y) of the tau alone",
            flatness != 0,
            f"d/dz of the weight = {flatness}",
        ),
    ]


def readme_flat():
    ln = L.line("is spread uniformly over $x$ between")
    lo, hi = re.search(
        r"between \$(.+?)\$ and \$(.+?)\$ in the lab", ln
    ).groups()
    toks = {
        r"E^\ast": sp.Symbol("E", positive=True),
        r"p^\ast": sp.Symbol("p", positive=True),
        "M": sp.Symbol("M", positive=True),
    }
    return L.to_sympy(lo, toks), L.to_sympy(hi, toks)


@derivation("cd.flat")
def check_flat():
    """An isotropic decay of an ultra-relativistic parent spreads a product
    uniformly over (E* -+ p*)/M."""
    E, p, M = sp.symbols("E p M", positive=True)
    beta, c = sp.symbols("beta c", real=True)
    lo, hi = readme_flat()
    x = sp.limit((E + beta * p * c) / M, beta, 1)
    return [
        exact(
            "x = (E* + p* cos)/M is linear in cos, so isotropy makes "
            "it uniform",
            sp.diff(x, c, 2),
        ),
        exact(
            "its ends at cos = -1, +1 are the README's",
            (x.subs(c, -1) - lo) ** 2 + (x.subs(c, 1) - hi) ** 2,
        ),
    ]


CASCADE_PIN = r"F_{s\to X}(x) = F^{\rm direct}_ {s\to X}(x) + \sum_Y \int_x^1"


def readme_cascade(f1, f2, x, y):
    lhs, rhs = L.sides(L.parts(L.display(CASCADE_PIN))[0])
    assert lhs == r"F_{s\to X}(x)" and rhs.startswith(
        r"F^{\rm direct}_ {s\to X}(x) + "
        r"\sum_Y \int_x^1 \frac{dy}{y}\thinspace"
    ), rhs
    lo, hi = re.search(r"\\int_(\w)\^(\w)", rhs).groups()
    integrand = rhs.split(r"\frac{dy}{y}\thinspace", 1)[1]
    tokens = {"x": x, "y": y}
    expr = L.to_sympy(
        r"\frac{1}{y}\thinspace " + integrand,
        tokens,
        funcs={r"F_{s\to Y}": f1, r"F_{Y\to X}": f2},
    )
    return expr, L.to_sympy(lo, tokens), L.to_sympy(hi, tokens)


@derivation("cd.cascade")
def check_cascade():
    """A short-lived Y: light-cone fractions multiply, so number and energy
    multiply."""
    x, y, z = sp.symbols("x y z", positive=True)
    a, b = sp.symbols("a0:3", real=True), sp.symbols("b0:3", real=True)
    F1 = lambda u: sum(a[k] * u**k for k in range(3))
    F2 = lambda u: sum(b[k] * u ** (k + 1) for k in range(3))
    expr, lo, hi = readme_cascade(F1, F2, x, y)
    G = sp.integrate(sp.expand(expr), (y, lo, hi))
    product = lambda n: (
        sp.integrate(y**n * F1(y), (y, 0, 1))
        * sp.integrate(z**n * F2(z), (z, 0, 1))
    )
    out = []
    for n in range(4):
        what = {0: "number", 1: "energy"}.get(n, f"moment x^{n}")
        out.append(
            exact(
                f"{what}: int x^{n} F_cascade dx = int (yz)^{n} "
                "F_s->Y(y) F_Y->X(z) (delta(x - y z))",
                sp.integrate(sp.expand(x**n * G), (x, 0, 1)) - product(n),
            )
        )
    nl = (1, 0, 0, -1)
    pY, pX, ps = (sp.symbols(f"{v}0:4", real=True) for v in ("Y", "X", "S"))
    out.append(
        exact(
            "x = y z for the light-cone fractions n.p/n.p_parent (any momenta)",
            mdot(nl, pX) / mdot(nl, ps)
            - (mdot(nl, pX) / mdot(nl, pY)) * (mdot(nl, pY) / mdot(nl, ps)),
        )
    )
    out.append(
        exact(
            "x times the integrand = (1/y)[y F_s->Y(y)][(x/y) "
            "F_Y->X(x/y)]: a convolution in ln x",
            x * expr - (y * F1(y)) * ((x / y) * F2(x / y)) / y,
        )
    )
    return out


CONV_PIN = r"T_{s\to X}(x_k) = T^{\rm direct}_ {s\to X}(x_k) + \Delta\sum_Y"


def readme_conv():
    disp = L.display(CONV_PIN)
    rhs = L.sides(L.parts(disp)[0])[1]
    head = r"T^{\rm direct}_ {s\to X}(x_k) + \Delta\sum_Y\sum_{j=0}^k "
    assert rhs.startswith(head), rhs
    m = re.fullmatch(
        r"T_\{s\\to Y\}\(x_(\w|\{[^}]*\})\)\\thinspace "
        r"T_\{Y\\to X\}\(x_(\w|\{[^}]*\})\)",
        rhs[len(head) :],
    )
    j, k = sp.symbols("j k", integer=True)
    idx = [
        sp.sympify(g.strip("{}"), locals={"j": j, "k": k}) for g in m.groups()
    ]
    return idx, (j, k), L.sides(L.part(disp, "x_jx_{k-j} ="))


def conv_sums(idx, jk):
    j, k = jk
    K = 4
    r, D = sp.symbols("r Delta", positive=True)
    A = sp.symbols(f"A0:{K + 1}")
    B = sp.symbols(f"B0:{K + 1}")
    at = lambda tab, i: tab[int(i)] if 0 <= i <= K else 0
    C = [
        D
        * sum(
            at(A, idx[0].subs({j: jj, k: kk}))
            * at(B, idx[1].subs({j: jj, k: kk}))
            for jj in range(kk + 1)
        )
        for kk in range(2 * K + 1)
    ]
    number = D * sum(C) - (D * sum(A)) * (D * sum(B))
    energy = D * sum(r**kk * C[kk] for kk in range(len(C))) - (
        D * sum(r**i * A[i] for i in range(K + 1))
    ) * (D * sum(r**i * B[i] for i in range(K + 1)))
    return sp.expand(number), sp.expand(energy)


@derivation("cd.conv")
def check_conv():
    """The grid cascade is the convolution in ln x as a sum, and number and
    energy multiply exactly on the grid."""
    idx, jk, (xl, xr) = readme_conv()
    n, e = conv_sums(idx, jk)
    k, j, D = sp.symbols("k j Delta", positive=True)
    xk = lambda i: sp.exp(-i * D)
    rel = L.to_sympy(xl, {"x_j": xk(j), "x_{k-j}": xk(k - j)}) - L.to_sympy(
        xr, {"x_k": xk(k)}
    )
    j_, k_ = jk
    return [
        Result(
            "README's indices: T_s->Y at x_j, T_Y->X at x_{k-j}",
            idx[0] == j_ and sp.expand(idx[1] - (k_ - j_)) == 0,
            str(idx),
        ),
        exact(
            "number: sum_k Delta T_cascade(x_k) = "
            "(Delta sum_j T_s->Y)(Delta sum_l T_Y->X)",
            n,
        ),
        exact(
            "energy: sum_k Delta x_k T_cascade(x_k) = "
            "(Delta sum x_j T_s->Y)(Delta sum x_l T_Y->X)",
            e,
        ),
        exact(
            "README's x_j x_{k-j} = x_k on the grid x_k = e^(-k Delta)",
            sp.simplify(rel),
        ),
    ]


@derivation("cd.aligned")
def check_aligned():
    """A vector meson's decay into spinless products is even in the polar angle:
    the mean energy is exact, but the spread is not."""
    th, ph, al = sp.symbols("theta phi alpha", real=True)
    r0 = sp.Symbol("rho_00", positive=True)
    # W is for spin 1 -> 0 + 0 about the meson's axis z:
    # |d^1_{+-1 0}|^2 = sin^2/2 and |d^1_00|^2 = cos^2, with the populations
    # 1 - r0 and r0.
    W = (
        sp.Rational(3, 8)
        / sp.pi
        * ((1 - r0) * sp.sin(th) ** 2 + 2 * r0 * sp.cos(th) ** 2)
    )
    phat = (sp.sin(th) * sp.cos(ph), sp.sin(th) * sp.sin(ph), sp.cos(th))
    nhat = (sp.sin(al), 0, sp.cos(al))
    avg = lambda f, w: sp.integrate(
        sp.integrate(sp.expand(f * w * sp.sin(th)), (ph, 0, 2 * sp.pi)),
        (th, 0, sp.pi),
    )
    pn = sum(a * b for a, b in zip(phat, nhat))
    norm = sp.simplify(avg(1, W))
    first = sp.simplify(avg(pn, W))
    second = sp.simplify(avg(pn**2, W) - sp.Rational(1, 3))
    return [
        exact("the distribution is normalised for any populations", norm - 1),
        exact(
            "<p-hat . n-hat> = 0 for any populations and any n-hat: "
            "the mean light-cone fraction is E'/m",
            first,
        ),
        Result(
            "the second moment depends on the populations: the spread "
            "differs from isotropy",
            second != 0,
            f"<(p.n)^2> - 1/3 = {second}",
        ),
    ]
