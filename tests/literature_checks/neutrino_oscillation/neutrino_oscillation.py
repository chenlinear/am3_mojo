"""These derivation checks compare the neutrino-oscillation page,
tests/literature_checks/neutrino_oscillation/README.md, with its sources:
  - PDG 2026, review of neutrino masses, mixing and oscillations, a PDF
    without TeX: the oscillation probability in vacuum (eqs. 14.35 to 14.38,
    p. 8), the oscillation length (eq. 14.41, p. 9) and the standard form of
    the mixing matrix (eq. 14.34, p. 7). This module holds the matrix as the
    PDF prints its nine entries (PRINTED below). The checks read these
    entries from the PDF and compare the page's matrix with them.
  - PDG 2026, neutrino mixing listing, a PDF without TeX (transcribed
    below): the angles, the phase and Delta m^2_21, with their pages. The
    checks read each value from its page of the PDF. They also compare the
    code's constants (src/am3_mojo/utils/constants.mojo) with these values.

Run from the repository root:
  .venv/bin/python tests/literature_checks/common/run.py neutrino_oscillation
"""

import decimal, itertools, re

import mpmath as mp
import sympy as sp

import latex
import mojo_constants
import pdf
from verify import (
    Entry,
    Result,
    absent,
    derivation,
    exact,
    in_pdf,
    in_pdf_order,
    numeric,
    rng,
    rounds_to,
    split_number,
)

PAGE = "neutrino_oscillation"
L = latex.page(PAGE)
C = dict(file=PAGE)
REVIEW_FILE = "PDG-2026_review_neutrino-mixing.pdf"
LISTING_FILE = "PDG-2026_listing_neutrino-mixing.pdf"
PDG_REVIEW = "PDF " + REVIEW_FILE
PDG_LISTING = "PDF " + LISTING_FILE

# common/inventory.py reads the equations of this module from this list.
INVENTORY = [
    Entry(
        "osc.probability",
        r"P_{ab}(L) = \left\vert\sum_i U_{ai}^\ast U_{bi}",
        "standard",
        "the oscillation probability of ultra-relativistic neutrinos in vacuum",
        PDG_REVIEW,
        **C,
    ),
    Entry(
        "osc.length",
        r"L_{ij} = \frac{4\pi E}{\Delta m_{ij}^2}",
        "derived",
        "the distance over which the phase difference of osc.probability is "
        "2 pi; PDG 2026, Delta m^2_21",
        PDG_LISTING,
        **C,
    ),
    Entry(
        "osc.average",
        r"P_{ab} = \sum_i \vert U_{ai}\vert^2\thinspace\vert U_{bi}\vert^2",
        "derived",
        "the mean of osc.probability over the phases "
        "(neutrino_oscillation.mojo oscillation_probabilities)",
        **C,
    ),
    Entry(
        "osc.matrix",
        r"U = \begin{pmatrix} c_{12}c_{13} & s_{12}c_{13}",
        "transcribed",
        "PDG 2026, review of neutrino masses, mixing and oscillations, "
        "eq. 14.34 (p. 7): the standard form of the mixing matrix, with "
        "delta for delta_CP",
        PDG_REVIEW,
        **C,
    ),
    Entry(
        "osc.electron_row",
        r"\vert U_{e1}\vert^2 = c_{12}^2c_{13}^2",
        "derived",
        "the squared absolute values of the first row of osc.matrix "
        "(neutrino_oscillation.mojo mixing_squares)",
        PDG_REVIEW,
        **C,
    ),
    Entry(
        "osc.muon_row",
        r"\vert U_{\mu 1}\vert^2 = s_{12}^2c_{23}^2 + c_{12}^2s_{23}^2s_{13}^2"
        r" + J",
        "derived",
        "as osc.electron_row",
        PDG_REVIEW,
        **C,
    ),
    Entry(
        "osc.interference",
        r"J = 2s_{12}c_{12}s_{23}c_{23}s_{13}\cos\delta",
        "derived",
        "as osc.electron_row",
        PDG_REVIEW,
        **C,
    ),
    Entry(
        "osc.parameters",
        r"| Parameter | Value | Page |",
        "transcribed",
        "PDG 2026, neutrino mixing listing, pp. 19, 29, 45 and 52 "
        "(utils/constants.mojo SIN2_THETA12, SIN2_THETA23, "
        "SIN2_THETA23_INVERTED, SIN2_THETA13, DELTA_CP)",
        PDG_LISTING,
        **C,
    ),
    Entry(
        "osc.table",
        r"| Normal ordering | to $\nu_e$ | to $\nu_\mu$ | to $\nu_\tau$ |",
        "derived",
        "osc.average with the squares of the matrix and the parameters of "
        "osc.parameters",
        **C,
    ),
    Entry(
        "osc.getter",
        r"n_b^{\rm osc}(E) = \sum_a P_{ab}\thinspace n_a(E)",
        "model",
        "am3_mojo: the densities of the source, mixed (am3class.mojo "
        "AM3._nu_flavor)",
        **C,
    ),
]
ALSO = {
    "osc.probability": (r"\phi_i = \frac{m_i^2L}{2E}",),
    "osc.length": (r"\Delta m_{ij}^2 = m_i^2 - m_j^2",),
    "osc.electron_row": (
        r"\vert U_{e2}\vert^2 = s_{12}^2c_{13}^2",
        r"\vert U_{e3}\vert^2 = s_{13}^2",
    ),
    "osc.muon_row": (
        r"\vert U_{\mu 2}\vert^2 = c_{12}^2c_{23}^2 + s_{12}^2s_{23}^2s_{13}^2"
        r" - J",
        r"\vert U_{\mu 3}\vert^2 = s_{23}^2c_{13}^2",
        r"\vert U_{\tau i}\vert^2 = 1 - \vert U_{ei}\vert^2 - "
        r"\vert U_{\mu i}\vert^2",
    ),
}

# ------------------------------------------------------ the transcriptions
# PDG 2026, neutrino mixing listing (a PDF without TeX), part (B),
# Three-neutrino mixing parameters.
PDG = {
    # p. 19, sin^2(theta_12): 0.307 +- 0.012 (ABE 24B, FIT, KamLAND + global
    # solar, 3 nu), the one value that the listing uses.
    "SIN2_THETA12": ("0.307", "0.012", "0.012", 19),
    # p. 29, sin^2(theta_23): 0.533 +- 0.018, OUR FIT, "Assuming normal mass
    # ordering".
    "SIN2_THETA23": ("0.533", "0.018", "0.018", 29),
    # p. 29, sin^2(theta_23): 0.523 +0.031 -0.027, OUR FIT, "Assuming inverted
    # mass ordering" (the error includes a scale factor of 1.3).
    "SIN2_THETA23_INVERTED": ("0.523", "0.031", "0.027", 29),
    # p. 45, sin^2(theta_13), VALUE (units 10^-2): 2.17 +- 0.07, OUR AVERAGE
    # (the error includes a scale factor of 1.4).
    "SIN2_THETA13": ("0.0217", "0.0007", "0.0007", 45),
    # p. 52, delta, CP violating phase, VALUE (pi rad): 1.21 +0.19 -0.17, OUR
    # AVERAGE (the error includes a scale factor of 1.2).
    "DELTA_CP": ("1.21", "0.19", "0.17", 52),  # in units of pi
}
# p. 24, Delta m^2_21, VALUE (10^-5 eV^2): 7.60 +- 0.17, OUR AVERAGE.
PDG_DM21 = "7.60e-5"  # eV^2
PDG_DM21_PAGE = 24
# The listing prints each value in the first row under this heading, with
# this label after it. It prints sin^2(theta_13) in units of 10^-2.
HEAD = "VALUE DOCUMENT ID TECN COMMENT"
LISTED = {
    "SIN2_THETA12": (HEAD, "1", "1 ABE 24B FIT"),
    "SIN2_THETA23": (None, "1", "OUR FIT Assuming normal mass ordering"),
    "SIN2_THETA23_INVERTED": (HEAD, "1", "OUR FIT"),
    "SIN2_THETA13": (
        "VALUE (units 10−2) CL% DOCUMENT ID TECN COMMENT",
        "0.01",
        "OUR AVERAGE",
    ),
    "DELTA_CP": (
        "VALUE (π rad) CL% DOCUMENT ID TECN COMMENT",
        "1",
        "OUR AVERAGE",
    ),
}
DM21_HEAD = "VALUE (10−5 eV2) DOCUMENT ID TECN COMMENT"


def listed_row(key):
    """The PDF repeats a bold row. So the row after its heading and the row
    before its label are two pieces."""
    value, up, down, _ = PDG[key]
    head, unit, label = LISTED[key]
    value, up, down = (
        str(decimal.Decimal(x) / decimal.Decimal(unit))
        for x in (value, up, down)
    )
    row = value + (f"±{up}" if up == down else f"+{up} −{down}")
    return ([f"{head} {row}"] if head else []) + [f"{row} {label}"]


s12, s23, s13, c12, c23, c13 = sp.symbols(
    "s_12 s_23 s_13 c_12 c_23 c_13", positive=True
)
cosd, sind = sp.symbols("cos_delta sin_delta", real=True)
JJ = sp.Symbol("J", real=True)
E_PHASE = cosd + sp.I * sind
# PDG 2026, review of neutrino masses, mixing and oscillations (a PDF without
# TeX), p. 7, eq. 14.34: the mixing matrix of three Dirac neutrinos, with
# c_ij = cos(theta_ij), s_ij = sin(theta_ij) and the phase delta_CP. "In this
# case, the Majorana phases, eta_1 and eta_2, can be absorbed in the neutrino
# states". The rows are e, mu and tau.
# p. 8, eqs. 14.35 to 14.38: |nu_alpha> = sum_i U*_alpha,i |nu_i> (14.35),
# P_alpha,beta = |sum_i sum_j U*_alpha,i U_beta,j <nu_j|nu_i(t)>|^2 (14.37),
# with the plane waves |nu_i(t)> = e^(-i E_i t) |nu_i(0)> and
# E_i ~ p + m_i^2/(2E) (14.38).
# p. 9, eq. 14.41: the oscillation lengths L_0,ij = 4 pi E / |Delta m^2_ij|.
# "the Majorana phases cancel out in the oscillation probability."
# The nine entries as the PDF prints them, row by row. A product ends with its
# phase.
PRINTED = (
    ("c12 c13", "s12 c13", "s13 e−iδCP"),
    (
        "−s12 c23 −c12 s13 s23 eiδCP",
        "c12 c23 −s12 s13 s23 eiδCP",
        "c13 s23",
    ),
    (
        "s12 s23 −c12 s13 c23 eiδCP",
        "−c12 s23 −s12 s13 c23 eiδCP",
        "c13 c23",
    ),
)
PRINTED_FACTORS = {
    "c12": c12,
    "c13": c13,
    "c23": c23,
    "s12": s12,
    "s13": s13,
    "s23": s23,
    "e−iδCP": sp.conjugate(E_PHASE),
    "eiδCP": E_PHASE,
}


def printed_entry(text):
    total = 0
    for sign, product in re.findall(
        r"(−?)((?:[cs]\d\d|e\S+)(?: (?:[cs]\d\d|e\S+))*)", text
    ):
        term = sp.Mul(*(PRINTED_FACTORS[f] for f in product.split()))
        total += -term if sign else term
    return total


MATRIX = tuple(tuple(printed_entry(e) for e in row) for row in PRINTED)
MATRIX_PIN = r"U = \begin{pmatrix} c_{12}c_{13} & s_{12}c_{13}"
TOKENS = {
    r"e^{-i\delta}": sp.conjugate(E_PHASE),
    r"e^{i\delta}": E_PHASE,
    "s_{12}": s12,
    "s_{23}": s23,
    "s_{13}": s13,
    "c_{12}": c12,
    "c_{23}": c23,
    "c_{13}": c13,
    r"\cos\delta": cosd,
    "J": JJ,
}
CONST = mojo_constants.read((*(k for k in PDG), "H_PLANCK", "C_LIGHT", "PI"))


def rhs(tex):
    return latex.sides(tex)[1]


def readme_matrix():
    eq = L.display(MATRIX_PIN)
    body = latex.between(eq, r"\begin{pmatrix}", r"\end{pmatrix}")
    rows = [row.split("&") for row in body.split(r"\cr")]
    if [len(row) for row in rows] != [3, 3, 3]:
        raise ValueError(f"not a matrix of three rows and columns: {eq}")
    return [[L.to_sympy(entry, TOKENS) for entry in row] for row in rows]


def readme_squares():
    e_eq = L.display(r"\vert U_{e1}\vert^2 = c_{12}^2c_{13}^2")
    m_eq = L.display(r"\vert U_{\mu 2}\vert^2 = c_{12}^2c_{23}^2")
    j = L.to_sympy(
        rhs(L.display(r"J = 2s_{12}c_{12}s_{23}c_{23}s_{13}\cos\delta")),
        TOKENS,
    )
    row = lambda eq, name: [
        L.to_sympy(
            rhs(L.part(eq, rf"\vert U_{{{name}{i}}}\vert^2")), TOKENS
        ).subs(JJ, j)
        for i in (1, 2, 3)
    ]
    e, m = row(e_eq, "e"), row(m_eq, r"\mu ")
    rule = L.display(
        r"\vert U_{\tau i}\vert^2 = 1 - \vert U_{ei}\vert^2 - "
        r"\vert U_{\mu i}\vert^2"
    )
    assert rule.rstrip(".") == (
        r"\vert U_{\tau i}\vert^2 = 1 - \vert U_{ei}\vert^2 - "
        r"\vert U_{\mu i}\vert^2"
    ), rule
    return e, m, [1 - a - b for a, b in zip(e, m)]


def angle_points(n=20):
    r = rng(7)
    pts = []
    for _ in range(n):
        t12, t23, t13 = (mp.mpf(r.random()) * mp.pi / 2 for _ in range(3))
        pts.append((t12, t23, t13, mp.mpf(r.random()) * 2 * mp.pi))
    return pts


def at_angles(expr):
    f = sp.lambdify((s12, c12, s23, c23, s13, c13, cosd, sind), expr, "mpmath")
    return lambda t12, t23, t13, d: f(
        mp.sin(t12),
        mp.cos(t12),
        mp.sin(t23),
        mp.cos(t23),
        mp.sin(t13),
        mp.cos(t13),
        mp.cos(d),
        mp.sin(d),
    )


@derivation("osc.probability")
def check_probability():
    """The page's probability is eq. 14.37 of the review with the plane waves
    of eq. 14.38, <nu_j|nu_i(t)> = delta_ij e^(-i E_i t). With
    E_i = p + m_i^2/(2E) and t = L, the common phase p L drops out of the
    absolute value. The text of the PDF loses the fraction bars, and puts the
    limits of the sums on lines of their own. So the source checks read the
    summands of eqs. 14.35 to 14.37 and the terms of the energy in
    eq. 14.38."""
    eq = L.display(r"P_{ab}(L) = \left\vert\sum_i U_{ai}^\ast U_{bi}")
    assert rhs(L.part(eq, "P_{ab}(L)")) == (
        r"\left\vert\sum_i U_{ai}^\ast U_{bi}\thinspace "
        r"e^{-i\phi_i}\right\vert^2"
    ), eq
    m = sp.symbols("m_1:4", positive=True)
    length, E, p = sp.symbols("L E p", positive=True)
    x, y = sp.symbols("x_1:4", real=True), sp.symbols("y_1:4", real=True)
    page_phase = lambda mass: L.to_sympy(
        rhs(L.part(eq, r"\phi_i")), {"m_i": mass, "L": length, "E": E}
    )
    review_phase = lambda mass: (p + mass**2 / (2 * E)) * length
    probability = lambda phase: sp.expand(
        sum(
            (x[i] + sp.I * y[i])
            * (x[j] - sp.I * y[j])
            * sp.exp(-sp.I * sp.expand(phase(m[i]) - phase(m[j])))
            for i in range(3)
            for j in range(3)
        )
    )
    return [
        exact(
            "the phases E_i t of eq. 14.38 give the page's probability",
            probability(review_phase) - probability(page_phase),
        ),
        in_pdf_order(
            "the PDF of the review prints the state after a time t "
            "(eq. 14.36) and the probability (eq. 14.37)",
            REVIEW_FILE,
            8,
            "|να(t)⟩ =",
            "U∗ αi|νi(t)⟩. (14.36)",
            "Pαβ = |⟨νβ|να(t)⟩|2 = |",
            "U∗ αiUβj⟨νj|νi(t)⟩|2 . (14.37)",
            gap=120,
        ),
        in_pdf(
            "the PDF of the review prints the coefficients (eq. 14.35), the "
            "plane waves, their energy (eq. 14.38) and their orthogonality",
            REVIEW_FILE,
            8,
            "U∗ αi|νi⟩, (14.35)",
            "|νi(t)⟩ = e−iEit|νi(0)⟩",
            "≃p + m2 i 2E , (14.38)",
            "⟨νj|νi⟩ = δij",
        ),
    ]


@derivation("osc.length")
def check_length():
    """The phases phi_i - phi_j = Delta m^2_ij L / (2 E) differ by 2 pi at
    L = 4 pi E / Delta m^2_ij."""
    m_i, m_j, Lsym, E = sp.symbols("m_i m_j L E", positive=True)
    eq = L.display(r"L_{ij} = \frac{4\pi E}{\Delta m_{ij}^2}")
    dm = sp.Symbol("Dm", positive=True)
    length = L.to_sympy(
        rhs(L.part(eq, "L_{ij}")), {"E": E, r"\Delta m_{ij}^2": dm}
    )
    split = L.to_sympy(
        rhs(L.part(eq, r"\Delta m_{ij}^2")), {"m_i": m_i, "m_j": m_j}
    )
    phase_eq = L.display(r"P_{ab}(L) = \left\vert\sum_i U_{ai}^\ast U_{bi}")
    phase = L.to_sympy(
        rhs(L.part(phase_eq, r"\phi_i")), {"m_i": m_i, "L": Lsym, "E": E}
    )
    difference = phase - phase.subs(m_i, m_j)
    line = L.line("The smaller of the two measured differences is")
    dm_page, listing_page, cm_page, pc_page = re.search(
        r"\$\\Delta m_\{21\}\^2\$ = \$([\d.]+ \\times 10\^\{-5\})\$ eV² "
        r"\(PDG 2026, neutrino mixing listing, p\. (\d+)\)\..*its oscillation "
        r"length is \$([\d.]+ \\times 10\^\{15\})\$ cm, or ([\d.]+) pc",
        line,
    ).groups()
    with mp.workdps(30):
        h_ev_s = mp.mpf(str(sp.N(CONST["H_PLANCK"], 30))) * mp.mpf("1e9")
        c = mp.mpf(str(sp.N(CONST["C_LIGHT"], 30)))
        cm = 2 * h_ev_s * c * mp.mpf("1e15") / mp.mpf(PDG_DM21)
        pc = cm / mp.mpf("3.0857e18")
    return [
        exact(
            "the phase difference at L_ij is 2 pi",
            difference.subs(Lsym, length.subs(dm, split)) - 2 * sp.pi,
        ),
        Result(
            "the page's Delta m^2_21 is PDG 2026's",
            rounds_to(sp.Rational(PDG_DM21), dm_page)
            and split_number(dm_page)[0] == PDG_DM21.split("e")[0]
            and int(listing_page) == PDG_DM21_PAGE,
            f"{dm_page} eV^2, p. {listing_page}",
        ),
        in_pdf(
            "the PDF of the listing prints this Delta m^2_21",
            LISTING_FILE,
            PDG_DM21_PAGE,
            f"{DM21_HEAD} {PDG_DM21.split('e')[0]}±",
        ),
        in_pdf(
            "the PDF of the review prints the oscillation length (eq. 14.41)",
            REVIEW_FILE,
            9,
            "= 4πE |∆m2 ij| , (14.41)",
        ),
        Result(
            "the oscillation length at 1 PeV",
            rounds_to(sp.Rational(mp.nstr(cm, 20)), cm_page)
            and rounds_to(sp.Rational(mp.nstr(pc, 20)), pc_page),
            f"{mp.nstr(cm, 4)} cm = {mp.nstr(pc, 3)} pc",
        ),
    ]


@derivation("osc.average")
def check_average():
    """With A_i = U_ai^* U_bi, the probability is |sum_i A_i e^(-i phi_i)|^2.
    Its mean over each phase, uniform over a full turn, is sum_i |A_i|^2 =
    sum_i |U_ai|^2 |U_bi|^2."""
    phi = sp.symbols("phi_1:4", real=True)
    amp_re = sp.symbols("x_1:4", real=True)
    amp_im = sp.symbols("y_1:4", real=True)
    total = sum(
        (x + sp.I * y) * sp.exp(-sp.I * p)
        for x, y, p in zip(amp_re, amp_im, phi)
    )
    prob = sp.expand(total * sp.conjugate(total))
    mean = prob
    for p in phi:
        mean = sp.integrate(mean, (p, 0, 2 * sp.pi)) / (2 * sp.pi)
    eq = L.display(
        r"P_{ab} = \sum_i \vert U_{ai}\vert^2\thinspace\vert U_{bi}\vert^2"
    )
    assert rhs(eq).rstrip(".") == (
        r"\sum_i \vert U_{ai}\vert^2\thinspace\vert U_{bi}\vert^2"
    ), eq
    pts = angle_points()
    unit = []
    matrix = readme_matrix()
    for a, b in itertools.product(range(3), repeat=2):
        amp = sum(sp.conjugate(matrix[a][i]) * matrix[b][i] for i in range(3))
        g = at_angles(sp.expand(amp * sp.conjugate(amp)))
        target = mp.mpf(1 if a == b else 0)
        with mp.workdps(50):
            unit.append(max(abs(mp.re(g(*p)) - target) for p in pts))
    return [
        exact(
            "the mean over the three phases keeps sum_i |A_i|^2",
            sp.simplify(mean)
            - sum(x**2 + y**2 for x, y in zip(amp_re, amp_im)),
        ),
        Result(
            "at L = 0: P_ab = 1 for a = b and 0 otherwise (the matrix is "
            "unitary)",
            max(unit) < mp.mpf("1e-40"),
            f"max deviation {mp.nstr(max(unit), 3)} at {len(pts)} sets of "
            "angles, 50 digits",
        ),
    ]


@derivation("osc.matrix")
def check_matrix():
    """The PDF of the review of PDG 2026 prints the nine entries that this
    module holds in its eq. 14.34 on p. 7, and the entries of the page's
    matrix are these."""
    page = readme_matrix()
    names = ("e", "mu", "tau")
    what = "the PDF prints the nine entries in eq. 14.34 (p. 7)"
    text = pdf.page_text(REVIEW_FILE, 7)
    if text is None:
        printed = absent(what, REVIEW_FILE)
    else:
        entries = pdf.flat(" ".join(e for row in PRINTED for e in row))
        found = re.search(
            "U=.{0,6}" + re.escape(entries) + r".{0,6}\(14\.34\)",
            pdf.flat(text),
        )
        printed = Result(
            what,
            bool(found),
            f"p. 7 of {REVIEW_FILE}" if found else "not found",
        )
    return [
        printed,
        in_pdf(
            "the PDF's words on the Majorana phases (pp. 7 and 9)",
            REVIEW_FILE,
            7,
            "the Majorana phases, η1 and η2, can be absorbed in the "
            "neutrino states",
        ),
        in_pdf(
            "the Majorana phases in the probability (p. 9)",
            REVIEW_FILE,
            9,
            "the Majorana phases cancel out in the oscillation probability",
        ),
    ] + [
        exact(
            f"the row of {names[a]}",
            sum(
                (page[a][i] - MATRIX[a][i]) * sp.Symbol(f"t_{i}")
                for i in range(3)
            ),
        )
        for a in range(3)
    ]


def check_rows(which):
    page = readme_squares()
    matrix = readme_matrix()
    out = []
    names = ("e", "mu", "tau")
    for a in which:
        for i in range(3):
            entry = matrix[a][i]
            theirs = sp.expand(entry * sp.conjugate(entry))
            out.append(
                numeric(
                    f"|U_{names[a]}{i + 1}|^2 of the page's matrix",
                    at_angles(page[a][i]),
                    lambda *p, g=at_angles(theirs): mp.re(g(*p)),
                    angle_points(),
                )
            )
    return out


@derivation("osc.electron_row")
def check_electron_row():
    """The page's squares of the electron row against the page's matrix, at
    20 sets of angles."""
    return check_rows((0,))


@derivation("osc.muon_row")
def check_muon_row():
    """The page's squares of the muon row and, by the page's rule, of the tau
    row against the page's matrix."""
    return check_rows((1, 2))


@derivation("osc.interference")
def check_interference():
    """J is the term of |U_mu1|^2 that holds the phase: the product of the
    two parts of U_mu1 times 2 cos(delta)."""
    j = L.to_sympy(
        rhs(L.display(r"J = 2s_{12}c_{12}s_{23}c_{23}s_{13}\cos\delta")),
        TOKENS,
    )
    u_mu1 = readme_matrix()[1][0]
    square = sp.expand(u_mu1 * sp.conjugate(u_mu1)).subs(sind**2, 1 - cosd**2)
    return [
        exact(
            "J = 2 (s_12 c_23)(c_12 s_23 s_13) cos(delta)",
            j - 2 * (s12 * c23) * (c12 * s23 * s13) * cosd,
        ),
        exact(
            "J is the part of the page's |U_mu1|^2 that holds delta",
            square - square.subs(cosd, 0) - j,
        ),
    ]


def table_rows(head):
    text = latex.text(PAGE).splitlines()
    i = text.index(L.line(head))
    rows = text[i + 2 : i + 5]
    return [
        [c.strip() for c in r.strip().strip("|").split("|")][1:] for r in rows
    ]


def probabilities(values):
    v12, v23, v13, d = (mp.mpf(str(v)) for v in values)
    page = readme_squares()
    subs = {
        s12: mp.sqrt(v12),
        c12: mp.sqrt(1 - v12),
        s23: mp.sqrt(v23),
        c23: mp.sqrt(1 - v23),
        s13: mp.sqrt(v13),
        c13: mp.sqrt(1 - v13),
        cosd: mp.cos(d * mp.pi),
    }
    f = sp.lambdify(list(subs), [list(r) for r in page], "mpmath")
    u = f(*subs.values())
    return [
        [sum(u[a][i] * u[b][i] for i in range(3)) for b in range(3)]
        for a in range(3)
    ]


def central(inverted):
    t23 = "SIN2_THETA23_INVERTED" if inverted else "SIN2_THETA23"
    return [
        PDG[k][0] for k in ("SIN2_THETA12", t23, "SIN2_THETA13", "DELTA_CP")
    ]


@derivation("osc.parameters")
def check_parameters():
    """The PDF of the listing prints the values that this module holds on
    their pages. The page's table has these values and pages, and the code's
    constants are these values."""
    cells = {}
    for row in latex.text(PAGE).splitlines():
        m = re.fullmatch(r"\| (\$.+?) \| (.+?) \| (\d+) \|", row)
        if m:
            cells[m.group(1)] = (m.group(2), int(m.group(3)))
    expect = {
        r"$\sin^2\theta_{12}$": ("0.307 ± 0.012", 19),
        r"$\sin^2\theta_{23}$, normal mass ordering": ("0.533 ± 0.018", 29),
        r"$\sin^2\theta_{23}$, inverted mass ordering": (
            "0.523 +0.031 −0.027",
            29,
        ),
        r"$\sin^2\theta_{13}$": ("0.0217 ± 0.0007", 45),
        r"$\delta$": ("(1.21 +0.19 −0.17) π", 52),
    }
    held = {
        k: (
            f"{v} ± {up}" if up == down else f"{v} +{up} −{down}",
            page,
        )
        for k, (v, up, down, page) in PDG.items()
    }
    held["DELTA_CP"] = (f"({held['DELTA_CP'][0]}) π", 52)
    code = {k: CONST[k] / (CONST["PI"] if k == "DELTA_CP" else 1) for k in PDG}
    return [
        in_pdf(
            f"the PDF of the listing prints {key} on p. {PDG[key][3]}",
            LISTING_FILE,
            PDG[key][3],
            *listed_row(key),
        )
        for key in PDG
    ] + [
        Result(
            "the page's table",
            cells == expect and list(expect.values()) == list(held.values()),
            "; ".join(v for v, _ in expect.values()),
        ),
        Result(
            "the code's constants (utils/constants.mojo)",
            all(code[k] == sp.Rational(PDG[k][0]) for k in PDG),
            ", ".join(f"{k} = {PDG[k][0]}" for k in PDG),
        ),
    ]


@derivation("osc.table")
def check_table():
    """The page's two tables follow from the page's squares and parameters.
    The errors of the parameters change the probabilities by the two numbers
    in the docstring of neutrino_oscillation.mojo (Limits)."""
    out = []
    with mp.workdps(30):
        for inverted, head in (
            (False, r"| Normal ordering | to $\nu_e$ |"),
            (True, r"| Inverted ordering | to $\nu_e$ |"),
        ):
            p = probabilities(central(inverted))
            page = table_rows(head)
            name = "inverted" if inverted else "normal"
            out.append(
                Result(
                    f"{name} ordering: the page's table",
                    all(
                        rounds_to(sp.Rational(mp.nstr(p[a][b], 20)), page[a][b])
                        for a in range(3)
                        for b in range(3)
                    ),
                    "; ".join(
                        " ".join(mp.nstr(x, 4) for x in row) for row in p
                    ),
                )
            )
            out.append(
                Result(
                    f"{name} ordering: symmetric, and the rows add up to one",
                    all(
                        abs(p[a][b] - p[b][a]) < mp.mpf("1e-25")
                        for a in range(3)
                        for b in range(3)
                    )
                    and all(abs(sum(row) - 1) < mp.mpf("1e-25") for row in p),
                    "to 25 digits",
                )
            )
        p = probabilities(central(False))
        mixed = [(p[0][b] + 2 * p[1][b]) / 3 for b in range(3)]
        quoted = re.search(
            r"gives the fractions ([\d.]+), ([\d.]+) and ([\d.]+) after",
            L.line("in the ratio 1 : 2 : 0"),
        ).groups()
        out.append(
            Result(
                "a 1 : 2 : 0 source after the oscillations",
                all(
                    rounds_to(sp.Rational(mp.nstr(m, 20)), q)
                    for m, q in zip(mixed, quoted)
                ),
                ", ".join(mp.nstr(m, 4) for m in mixed),
            )
        )
        keys = ("SIN2_THETA12", "SIN2_THETA23", "SIN2_THETA13", "DELTA_CP")
        ends = [
            (
                mp.mpf(PDG[k][0]) - mp.mpf(PDG[k][2]),
                mp.mpf(PDG[k][0]) + mp.mpf(PDG[k][1]),
            )
            for k in keys
        ]
        change = lambda values: max(
            abs(x - y)
            for r1, r2 in zip(probabilities(values), p)
            for x, y in zip(r1, r2)
        )
        base = [mp.mpf(PDG[k][0]) for k in keys]
        single = max(
            change(base[:i] + [end] + base[i + 1 :])
            for i in range(4)
            for end in ends[i]
        )
        together = max(change(list(v)) for v in itertools.product(*ends))
        one, all_four = mojo_constants.in_docstring(
            "physics/propagation/neutrino_oscillation.mojo",
            r"changes the P\(a -> b\) by up to ([\d.]+)\. All four together "
            r"change them by up to ([\d.]+)\.",
        )
        out.append(
            Result(
                "the changes within the errors (normal ordering)",
                rounds_to(sp.Rational(mp.nstr(single, 20)), one)
                and rounds_to(sp.Rational(mp.nstr(together, 20)), all_four),
                f"{mp.nstr(single, 3)} (one parameter), "
                f"{mp.nstr(together, 3)} (all four)",
            )
        )
    return out
