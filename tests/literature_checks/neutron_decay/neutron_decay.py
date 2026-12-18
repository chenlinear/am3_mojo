"""These derivation checks compare the neutron decay page,
tests/literature_checks/neutron_decay/README.md, with its sources:
  - Hayen et al. (2018, Rev. Mod. Phys. 90, 015008), TeX source of
    arXiv:1709.07530v2 (energies in units of m_e c^2): the allowed spectrum
    (eq. 4), the point-charge Fermi function (eqs. 6-7) and the ratio of bound
    to free decay (Sec. VII.E, "Bound state beta decay")
  - Lipari, Lusignoli & Meloni (2007, PRD 75, 123005), TeX source of
    arXiv:0704.0718v1, Sec. VII.C: the mean energy share and the end point of
    the antineutrinos
  - Dubbers & Schmidt (2011, Rev. Mod. Phys. 83, 1111), arXiv:1105.3694v1, a PDF
    without TeX (transcribed below): the end-point energy of the decay protons
    (p. 48)
  - the PDG 2026 listing of p, a PDF (transcribed below): the proton's charge
    radius (p. 8)
  - the PDG 2026 listings of n, p and e, PDF files: the masses (p. 1 of each)
    and the neutron's mean life (p. 3 of the n listing).
The masses, the mean life and alpha are the code's
(src/am3_mojo/utils/constants.mojo, which cites PDG 2026 for them).
The checks read the PDF pages: the sentence of Dubbers & Schmidt, the charge
radius, the three masses and the mean life. The page takes no equation from
a PDF source.

Run from the repository root:
  .venv/bin/python tests/literature_checks/common/run.py neutron_decay
"""

import decimal, re

import mpmath as mp
import sympy as sp

import latex
import mojo_constants
import pdf
from latex import HAYEN, LIPARI
from verify import (
    PDG_N,
    Entry,
    Result,
    absent,
    derivation,
    exact,
    in_pdf,
    in_source,
    numeric,
    rng,
    rounds_to,
    split_number,
    worst_of,
)

PAGE = "neutron_decay"
L = latex.page(PAGE)
TEX_H, TEX_L = "TeX " + HAYEN, "TeX " + LIPARI
# Each of these PDF files prints the page number 1 on its first page, so
# pdf.page_text needs no `first`.
DUBBERS_FILE = "arXiv-1105.3694v1_Dubbers-Schmidt-2011.pdf"
PDG_P_FILE = "PDG-2026_listing_p.pdf"
PDG_N_FILE = PDG_N.removeprefix("PDF ")
PDG_E_FILE = "PDG-2026_listing_e.pdf"
DUBBERS_PDF = "PDF " + DUBBERS_FILE
PDG_P = "PDF " + PDG_P_FILE

# common/inventory.py reads the equations of this module from this list.
INVENTORY = [
    Entry(
        "nd.E0",
        r"E_0 = \frac{m_n^2 - m_p^2 + m_e^2}{2m_n}",
        "derived",
        "kinematics of n -> p e nu (the electron's largest energy); "
        "PDG 2026 masses",
        PDG_N,
        file=PAGE,
    ),
    Entry(
        "nd.recoil",
        r"m_n - E_0 = (m_n^2 + m_p^2 - m_e^2)/(2m_n)",
        "derived",
        "kinematics (the proton's largest energy); Dubbers & Schmidt 2011, "
        "p. 48: 750 eV",
        DUBBERS_PDF,
        file=PAGE,
    ),
    Entry(
        "nd.hayen4",
        r"N(W)\thinspace dW = \frac{G_V^2 V_{ud}^2}{2\pi^3}",
        "transcribed",
        "Hayen et al. 2018, eq. 4 (its first form, all corrections)",
        TEX_H,
        file=PAGE,
    ),
    Entry(
        "nd.bound",
        r"bound decay into a hydrogen atom, $4.2 \times 10^{-6}$ of "
        r"the decays",
        "transcribed",
        "Hayen et al. 2018, Sec. VII.E (Bound state beta decay)",
        TEX_H,
        file=PAGE,
    ),
    Entry(
        "nd.hayen67",
        r"F_0(Z, W) = 4 (2pR)^{2(\gamma - 1)}",
        "transcribed",
        "Hayen et al. 2018, eqs. 6 and 7: the Fermi function of a point charge",
        TEX_H,
        file=PAGE,
    ),
    Entry(
        "nd.gamma1",
        r"their $\gamma = \sqrt{1 - \alpha^2}$ (written $\gamma_1$ "
        r"here) set to 1",
        "transcribed",
        "Hayen et al. 2018, eq. 7 at Z = 1 (the proton)",
        TEX_H,
        file=PAGE,
    ),
    Entry(
        "nd.limit",
        r"\Gamma(1 + iy)\thinspace\Gamma(1 - iy) = \frac{\pi y}{\sinh \pi y}",
        "derived",
        "Hayen et al. 2018, eq. 6 at Z = 1 for gamma -> 1 "
        "(the reflection formula of the gamma function)",
        TEX_H,
        file=PAGE,
    ),
    Entry(
        "nd.spectrum",
        r"\frac{dN}{dE} \propto F(E)\thinspace p\thinspace E\thinspace "
        r"(E_0 - E)^2",
        "derived",
        "Hayen et al. 2018, eq. 4 without its corrections, F their eq. 6 for "
        "gamma -> 1",
        TEX_H,
        file=PAGE,
    ),
    Entry(
        "nd.size",
        r"R = \sqrt{5/3}\thinspace r_p",
        "derived",
        "Hayen et al. 2018, eqs. 6-7 at Z = 1 against F; PDG 2026 p listing, "
        "p. 8: r_p (MOHR 25)",
        PDG_P,
        file=PAGE,
    ),
    Entry(
        "nd.Fp",
        r"F(E)\thinspace p = \frac{2\pi\alpha E}{1 - e^{-2\pi\alpha E/p}}",
        "derived",
        "the spectrum's F times p, finite at p = 0 "
        "(as decay/neutrons.mojo neutron_beta_density computes it)",
        file=PAGE,
    ),
    Entry(
        "nd.nodes",
        r"E = m_e + (E_0 - m_e)\sin^2\frac{\pi u}{2}",
        "model",
        "am3_mojo's substitution for the rest-frame nodes "
        "(decay/neutrons.mojo NDecInitJob)",
        file=PAGE,
    ),
    Entry(
        "nd.weights",
        r"\omega_k \propto \frac{a_k}{2}\thinspace \frac{dE}{du}\thinspace "
        r"\frac{dN}{dE}",
        "model",
        "am3_mojo's Gauss-Legendre weights of the rest-frame nodes "
        "(NDecInitJob)",
        file=PAGE,
    ),
    Entry(
        "nd.source",
        r"Q_X(E) = \int \frac{dE_n}{E_n}",
        "derived",
        "the decays counted (time-dilated rate, x = E/E_n, densities per "
        "unit energy)",
        file=PAGE,
    ),
    Entry(
        "nd.box",
        r"x \in \left[\frac{E^\ast - \beta_n p^\ast}{m_n}",
        "derived",
        "kinematics (isotropic decay, Lorentz boost of any beta)",
        file=PAGE,
    ),
    Entry(
        "nd.density",
        r"with density $m_n/(2\beta_n p^\ast)$",
        "derived",
        "kinematics",
        file=PAGE,
    ),
    Entry(
        "nd.FX",
        r"F_X(x;\beta_n) = \int dE^\ast\thinspace f_X(E^\ast)",
        "derived",
        "the uniform ranges of nd.box summed over the rest-frame spectrum",
        file=PAGE,
    ),
    Entry(
        "nd.antinu",
        r"x \in \left[\frac{(1 - \beta_n)\thinspace E_{\bar\nu}}{m_n}",
        "derived",
        "nd.box for a massless product",
        file=PAGE,
    ),
    Entry(
        "nd.xp",
        r"$x_p = (m_n - E_0)/m_n$",
        "derived",
        "energy conservation (no recoil in the lepton spectra)",
        file=PAGE,
    ),
    Entry(
        "nd.stable",
        r"E^\ast - \beta_n p^\ast = \frac{m_e^2}{E^\ast + p^\ast} + (1 - "
        r"\beta_n)\thinspace p^\ast",
        "derived",
        "the lower ends of nd.box without cancellation "
        "(decay/neutrons.mojo _ndec_column)",
        file=PAGE,
    ),
    Entry(
        "nd.means",
        r"\langle x\rangle = \langle E^\ast\rangle/m_n",
        "derived",
        "the mean shares from the spectrum; Lipari et al. 2007, "
        "Sec. VII.C: 5.1e-4",
        TEX_L,
        file=PAGE,
    ),
    Entry(
        "nd.ends",
        r"x = 2(E_0 - m_e)/m_n = 1.664 \times 10^{-3}",
        "derived",
        "the antineutrino's largest share; Lipari et al. 2007, "
        "Sec. VII.C: 1.66e-3",
        TEX_L,
        file=PAGE,
    ),
    Entry(
        "nd.lnE",
        r"E\thinspace Q_X(E) = \int d\ln E_n",
        "derived",
        "nd.source per unit ln E",
        file=PAGE,
    ),
    Entry(
        "nd.grid",
        r"w_i = \frac{n_n(E_i)}{\gamma_i\tau_n}",
        "model",
        "AM3's grid sums over ln E "
        "(decay/neutrons.mojo NeutronDecay.Calc_NtoX)",
        file=PAGE,
    ),
    Entry(
        "nd.kernel",
        r"K_{ji} = \int dx\thinspace F_X(x;\beta_i)\thinspace \Lambda_j(x)",
        "model",
        "the products per decay at the grid points "
        "(NeutronDecay.initialize_kernels)",
        file=PAGE,
    ),
    Entry(
        "nd.hat",
        r"\Lambda_j(x) = \frac{x - x_{j-1}}{x_j - x_{j-1}}",
        "standard",
        "linear interpolation between grid points",
        file=PAGE,
    ),
    Entry(
        "nd.bin",
        r"\mathcal N_j = \omega_k\thinspace\frac{x_b - x_a}{b - a}",
        "derived",
        "the number and energy of a uniform box in an interval "
        "(decay/neutrons.mojo _bin_box)",
        file=PAGE,
    ),
    Entry(
        "nd.share",
        r"K_j^\mathrm{lo} = "
        r"\frac{x_{j+1}\mathcal N_j - \mathcal E_j}{x_{j+1} - x_j}",
        "derived",
        "the box's integrals against the hat functions "
        "(decay/neutrons.mojo _share_to_points)",
        file=PAGE,
    ),
    Entry(
        "nd.proton",
        r"s_i = \frac{E_0/m_n}{1 - E_{i-1}/E_i}",
        "derived",
        "the hat functions at x_p (NeutronDecay ps0, ps1)",
        file=PAGE,
    ),
]
ALSO = {
    "nd.E0": (
        r"E = (m_n^2 + m_e^2 - m_{p\bar\nu}^2)/(2m_n)",
        r"m_{p\bar\nu} = m_p",
    ),
    "nd.recoil": (
        r"$m_n - m_p - E_0$ = 751.2 eV",
        r"Dubbers & Schmidt (2011) give 750 eV",
    ),
    "nd.hayen4": (r"p = \sqrt{W^2 - 1}",),
    "nd.hayen67": (
        r"\gamma = \sqrt{1 - (\alpha Z)^2}",
        r"y = \pm \alpha Z W / p",
    ),
    "nd.gamma1": (r"\alpha^2 = 5.3 \times 10^{-5}",),
    "nd.limit": (
        r"F_0 \to e^{\pi y}\thinspace\frac{\pi y}{\sinh \pi y} = "
        r"\frac{2\pi y}{1 - e^{-2\pi y}}",
        r"$\Gamma(3)^2 = 4$",
        r"$\vert\Gamma(1 + iy)\vert^2$ "
        r"$= \Gamma(1 + iy)\thinspace\Gamma(1 - iy)$",
        r"\Gamma(1 + z) = z\thinspace\Gamma(z)",
        r"y = \alpha W/p",
    ),
    "nd.spectrum": (
        r"E_{\bar\nu} = E_0 - E",
        r"F(E) = \frac{2\pi\eta}{1 - e^{-2\pi\eta}}",
        r"\eta = \frac{\alpha E}{p}",
        r"W = E/m_e",
        r"W_0 = E_0/m_e",
    ),
    "nd.size": (r"$r_p$ = 0.84075 fm",),
    "nd.Fp": (r"\lim_{p \to 0} F(E)\thinspace p = 2\pi\alpha m_e",),
    "nd.nodes": (
        r"E_0 - E = (E_0 - m_e)\cos^2\frac{\pi u}{2}",
        r"\frac{dE}{du} = \pi\thinspace (E_0 - "
        r"m_e)\sin\frac{\pi u}{2}\cos\frac{\pi u}{2}",
        r"T = E - m_e",
    ),
    "nd.weights": (r"\sum_k \omega_k = 1", r"u_k = (1 + \xi_k)/2"),
    "nd.source": (r"dx = dE/E_n", r"F_X(x;\beta_n) = dn/dx"),
    "nd.box": (
        r"E = \gamma_n(E^\ast + \beta_n p^\ast\cos\theta^\ast)",
        r"x = (E^\ast + \beta_n p^\ast\cos\theta^\ast)/m_n",
    ),
    "nd.antinu": (r"p^\ast = E^\ast",),
    "nd.stable": (
        r"1 - \beta_n = \frac{1}{\gamma_n^2\thinspace (1 + \beta_n)}",
        r"\beta_n = \sqrt{(\gamma_n - 1)(\gamma_n + 1)}/\gamma_n",
        r"E^{\ast 2} - p^{\ast 2} = m_e^2",
    ),
    "nd.means": (
        r"$\langle E\rangle$ = 0.8121 MeV",
        r"$E_0 - \langle E\rangle$ = 0.4805 MeV",
        r"$x_p = 0.99862$",
        r"\langle E_{\bar\nu_e}\rangle/E_n \simeq 5.1 \times 10^{-4}",
    ),
    "nd.ends": (
        r"E_{\bar\nu}^{\max}/E_n$ $\simeq 2(m_n - m_p - "
        r"m_e)/m_n$ $\simeq 1.66 \times 10^{-3}",
    ),
    "nd.lnE": (r"n_n = E_n N_n",),
    "nd.grid": (
        r"q_X(E_j) = \sum_i K_{ji}\thinspace w_i",
        r"\gamma_i = E_i/m_n",
    ),
    "nd.kernel": (r"x_j = \frac{E_j}{E_i}",),
    "nd.hat": (
        r"\Lambda_j(x) = \frac{x_{j+1} - x}{x_{j+1} - x_j}",
        r"\sum_j x_j\Lambda_j(x) = x",
    ),
    "nd.bin": (
        r"\mathcal E_j = \mathcal N_j\thinspace\frac{x_a + x_b}{2}",
        r"x_a = \max(a, x_j)",
        r"x_b = \min(b, x_{j+1})",
    ),
    "nd.share": (
        r"K_j^\mathrm{hi} = "
        r"\frac{\mathcal E_j - x_j\mathcal N_j}{x_{j+1} - x_j}",
    ),
    "nd.proton": (
        r"q_p(E_i) = (1 - s_i)\thinspace w_i + "
        r"s_{i+1}\thinspace w_{i+1}",
    ),
}


def mpf(v):
    return mp.mpf(str(sp.N(v, 60)))


CONST = mojo_constants.read(
    ("MASS_N", "MASS_P", "MASS_E", "ALPHA", "H_PLANCK", "C_LIGHT", "TAU_N")
)
with mp.workdps(60):
    M_N, M_P, M_E = (
        mpf(CONST[n] * 1000) for n in ("MASS_N", "MASS_P", "MASS_E")
    )
    ALPHA = mpf(CONST["ALPHA"])
    HBARC = mpf(CONST["H_PLANCK"] * CONST["C_LIGHT"] * 10**16) / (2 * mp.pi)
    E0_MP = ((M_N - M_P) * (M_N + M_P) + M_E**2) / (2 * M_N)
ALPHA_X = CONST["ALPHA"]
# PDG 2026, p listing, p. 8, p CHARGE RADIUS: 0.84075 +- 0.00064 fm (MOHR 25,
# 2022 CODATA)
R_P = ("0.84075", "0.00064")
R_P_FM = mp.mpf(R_P[0])
R_P_PAGE = 8
R_P_LABEL = "1 MOHR 25 RVUE 2022 CODATA"
# PDG 2026, n listing, p. 3, n MEAN LIFE: 878.3 +- 0.4 s (OUR AVERAGE). The
# value is the code's TAU_N, and this is its error.
TAU_N_ERROR = "0.4"
# Dubbers & Schmidt 2011 (arXiv:1105.3694v1, a PDF), Sec. VI.A.4, p. 48: "The
# decay protons have an endpoint energy of 750 eV and for detection must be
# accelerated to typically 30 keV."
DUBBERS_END_POINT_EV = 750
DUBBERS_PAGE = 48
DUBBERS_SENTENCE = (
    "The decay protons have an endpoint energy of {} eV and for detection "
    "must be accelerated to typically 30 keV."
)
# The section of the proton's radius starts on p. 7 of the PDG 2026 listing
# of p, and its notes fill the rest of that page.
VALUE_MEV = "VALUE (MeV) DOCUMENT ID TECN COMMENT"
LISTED = {
    "MASS_N": (PDG_N_FILE, 1, 1, "n MASS (MeV)", VALUE_MEV),
    "MASS_P": (PDG_P_FILE, 1, 1, "p MASS (MeV)", VALUE_MEV),
    "MASS_E": (PDG_E_FILE, 1, 1, "e MASS", VALUE_MEV),
    "TAU_N": (
        PDG_N_FILE,
        3,
        3,
        "n MEAN LIFE",
        "VALUE (s) DOCUMENT ID TECN COMMENT",
    ),
    "R_P": (
        PDG_P_FILE,
        R_P_PAGE - 1,
        R_P_PAGE,
        "p CHARGE RADIUS",
        "VALUE (fm) DOCUMENT ID TECN COMMENT",
    ),
}
# The code holds the masses in GeV, and the listings print them in MeV.
PER_UNIT = {"MASS_N": 1000, "MASS_P": 1000, "MASS_E": 1000, "TAU_N": 1}


def printed(name):
    """The code's constants are exact decimal fractions."""
    value = CONST[name] * PER_UNIT[name]
    return str(decimal.Decimal(int(value.p)) / decimal.Decimal(int(value.q)))


def listed(what, key, row):
    """A listing prints the title of a section four times, then notes, then
    the heading of the columns, then the rows. Another section can have the
    same heading, so the check starts at the title."""
    name, first_page, last_page, title, head = LISTED[key]
    pages = [pdf.page_text(name, q) for q in range(first_page, last_page + 1)]
    if None in pages:
        return absent(what, name)
    section = pdf.flat(" ".join(pages)).partition(pdf.flat(title) * 4)[2]
    notes, found, rows = section.partition(pdf.flat(head))
    ok = bool(found) and "VALUE" not in notes and rows.startswith(pdf.flat(row))
    return Result(
        what,
        ok,
        f"p. {last_page} of {name}" if ok else f"{title}: {rows[:60]}",
    )


# Lipari et al. 2007, Sec. VII.C, from the TeX source
LIPARI_MEAN = (
    r"$\langle E_{\overline{\nu}_e}\rangle/E_n \simeq 5.1 \times 10^{-4}$"
)
LIPARI_END = (
    r"$E^{\rm max}_{\overline{\nu}_e}/E_n \simeq  2 (m_n - m_p - m_e)/m_n",
    r"\simeq 1.66 \times 10^{-3}$",
)
# Hayen et al. 2018, from the TeX source: eq. 4 (its two lines), eqs. 6 and 7,
# and Sec. VII.E, the ratio of bound to free decay
HAYEN_EQ4 = (
    r"N(W)dW & = \frac{G_V^2 V_{ud}^2}{2\pi^3} ~ F_{0}(Z, W) ~ L_0(Z, W) ~ "
    r"U(Z, W) ~ D_\text{FS}(Z, W, \beta_2) ~ R(W, W_0) ~ R_N(W,W_0, M)",
    r"& ~~~~ \times ~ Q(Z, W) ~ S(Z, W) ~ X(Z, W) ~ r(Z, W) ~ C(Z, W) ~ "
    r"D_C(Z, W, \beta_2) ~ p W (W_0 - W)^2 ~ dW",
)
HAYEN_EQ67 = (
    r"F_0(Z, W) = 4 (2pR)^{2(\gamma - 1)} e^{\pi y} "
    r"\frac{|\Gamma(\gamma + i y)|^2}{\left( \Gamma(1 + 2\gamma) \right)^2},",
    r"\gamma = \sqrt{1 - (\alpha Z)^2}, \quad y = \pm \alpha Z W / p",
)
HAYEN_BOUND = (
    r"For free neutron decay, this ratio is approximately $4.2\cdot 10^{-6}$"
)

mn, mp_, me = sp.symbols("m_n m_p m_e", positive=True)
E, p, Es, ps = sp.symbols("E p E_s p_s", positive=True)
b = sp.Symbol("beta", positive=True)
c = sp.Symbol("c", real=True)
eta, al = sp.symbols("eta alpha", positive=True)
Z, W, W0, pH, R = sp.symbols("Z W W_0 p_H R", positive=True)
y, g = sp.symbols("y gamma", positive=True)
E0 = sp.Symbol("E_0", positive=True)
x = sp.Symbol("x", positive=True)
GAMMA = {r"\Gamma": sp.gamma}
EXACT = {
    mn: CONST["MASS_N"] * 1000,
    mp_: CONST["MASS_P"] * 1000,
    me: CONST["MASS_E"] * 1000,
}


def number(text):
    mantissa, power = split_number(text)
    return mp.mpf(mantissa) * mp.mpf(10) ** power


# ----------------------------------------------------- the decay at rest
def readme_E0():
    s = L.sides(L.parts(L.display(r"{2m_n} = 1.29258\ \mathrm{MeV}"))[0])
    assert s[0] == "E_0" and s[2] == r"1.29258\ \mathrm{MeV}", s
    return L.to_sympy(s[1], {"m_n": mn, "m_p": mp_, "m_e": me})


def two_body(m_this, m_rest):
    """Four-momentum conservation in the decay of a neutron at rest gives
    (p_n - p)^2 = m_rest^2."""
    En = sp.Symbol("E_two")
    return sp.solve(sp.Eq(mn**2 - 2 * mn * En + m_this**2, m_rest**2), En)[0]


@derivation("nd.E0")
def check_E0():
    """E_0 is the electron's largest energy, two-body kinematics at the smallest
    mass m_p of the rest."""
    M = sp.Symbol("M", positive=True)
    tex = L.sides(L.inline(r"E = (m_n^2 + m_e^2 - m_{p\bar\nu}^2)/(2m_n)"))[1]
    readme_tb = L.to_sympy(tex, {"m_n": mn, "m_e": me, r"m_{p\bar\nu}": M})
    smallest = L.to_sympy(
        L.sides(L.inline(r"m_{p\bar\nu} = m_p"))[1], {"m_p": mp_}
    )
    kinetic = re.search(
        r"Its largest kinetic energy, \$E_0 - m_e\$, is ([\d.]+) keV\.",
        L.line("Its largest kinetic energy, $E_0 - m_e$, is "),
    ).group(1)
    readme = readme_E0()
    return [
        exact(
            "the page's E(m_p nu) = four-momentum conservation, "
            "(p_n - p_e)^2 = m_p nu^2",
            readme_tb - two_body(me, M),
        ),
        Result(
            "E falls with the mass of the rest: largest at the smallest, "
            "m_p + m_nu = m_p (massless nu)",
            bool(sp.diff(readme_tb, M).is_negative) and smallest == mp_,
            f"dE/dm = {sp.diff(readme_tb, M)}, smallest mass {smallest}",
        ),
        exact(
            "the page's E_0 = E at the smallest mass",
            readme - readme_tb.subs(M, smallest),
        ),
        *(
            listed(
                f"the PDF of the listing prints the code's {key}: "
                f"{printed(key)} MeV (p. {LISTED[key][2]})",
                key,
                printed(key) + "±",
            )
            for key in ("MASS_N", "MASS_P", "MASS_E")
        ),
        Result(
            "with the code's masses: E_0 = 1.29258 MeV, as printed",
            mp.nstr(E0_MP, 6) == "1.29258",
            f"E_0 = {mp.nstr(E0_MP, 12)} MeV",
        ),
        Result(
            f"kinetic end point E_0 - m_e = {kinetic} keV, as printed",
            rounds_to(1000 * (E0_MP - M_E), kinetic),
            f"{mp.nstr(1000 * (E0_MP - M_E), 8)} keV",
        ),
    ]


@derivation("nd.recoil")
def check_recoil():
    """The proton's m_n - E_0 is its largest energy, against an e nu-bar pair of
    mass m_e, and its kinetic part is 751.2 eV."""
    lhs, rhs = L.sides(L.inline(r"m_n - E_0 = (m_n^2 + m_p^2 - m_e^2)/(2m_n)"))
    tok = {"m_n": mn, "m_p": mp_, "m_e": me}
    left = L.to_sympy(lhs, {"m_n": mn, "E_0": readme_E0()})
    right = L.to_sympy(rhs, tok)
    line = L.line("Its kinetic part, $m_n - m_p - E_0$ = ")
    kin_lhs, kin = re.search(
        r"\$(m_n - m_p - E_0)\$ = ([\d.]+) eV,", line
    ).groups()
    value = mpf(
        10**6 * L.to_sympy(kin_lhs, {**tok, "E_0": readme_E0()}).subs(EXACT)
    )
    ds = int(
        re.search(
            r"Dubbers & Schmidt \(2011\) give (\d+) eV\.",
            L.line("Dubbers & Schmidt (2011) give "),
        ).group(1)
    )
    return [
        exact(
            "m_n - E_0 = the page's (m_n^2 + m_p^2 - m_e^2)/(2 m_n)",
            left - right,
        ),
        exact(
            "= the proton's energy against an e nu-bar pair of the "
            "smallest mass, m_e + m_nu = m_e",
            right - two_body(mp_, me),
        ),
        Result(
            f"its kinetic part with the code's masses: {kin} eV, as printed",
            rounds_to(value, kin),
            f"{mp.nstr(value, 10)} eV",
        ),
        Result(
            "Dubbers & Schmidt (p. 48): 750 eV as quoted, and the "
            "kinetic part rounds to it (to 10 eV)",
            ds == DUBBERS_END_POINT_EV and abs(value - ds) < 5,
            f"quoted {ds} eV",
        ),
        in_pdf(
            f"the PDF of Dubbers & Schmidt prints this sentence "
            f"(p. {DUBBERS_PAGE})",
            DUBBERS_FILE,
            DUBBERS_PAGE,
            DUBBERS_SENTENCE.format(DUBBERS_END_POINT_EV),
        ),
    ]


# ----------------------------------------------------- the spectrum
def readme_eq4():
    line = L.display(r"N(W)\thinspace dW = \frac{G_V^2 V_{ud}^2}{2\pi^3}")
    lhs, rhs = L.sides(L.parts(line)[0])
    assert lhs == r"N(W)\thinspace dW" and rhs.endswith(r"\thinspace dW"), (
        lhs,
        rhs[-20:],
    )
    names = (
        "L_0",
        "U",
        r"D_\mathrm{FS}",
        "R",
        "R_N",
        "Q",
        "S",
        "X",
        "r",
        "C",
        "D_C",
    )
    called = set()

    def correction(name):
        return lambda *a: called.add(name) or 1

    funcs = {
        "F_0": lambda z, w: sp.Function("F0")(z, w),
        **{n: correction(n) for n in names},
    }
    G, V, Mn, b2 = sp.symbols("G_V V_ud M beta_2", positive=True)
    tok = {
        "Z": Z,
        "W": W,
        "W_0": W0,
        "M": Mn,
        r"\beta_2": b2,
        "p": pH,
        "G_V": G,
        "V_{ud}": V,
    }
    return (
        L.to_sympy(rhs[: -len(r"\thinspace dW")], tok, funcs=funcs),
        len(called),
    )


def readme_eq67():
    parts = L.parts(L.display(r"F_0(Z, W) = 4 (2pR)^{2(\gamma - 1)}"))
    assert [q.split("=")[0].strip() for q in parts] == [
        "F_0(Z, W)",
        r"\gamma",
        "y",
    ], parts
    return parts


ABS_GAMMA = r"\vert\Gamma(\gamma + i y)\vert^2"


def bare(tex):
    """The function removes the differences of notation, so that Hayen et
    al.'s TeX and the page's display read alike."""
    tex = tex.replace(r"\vert", "|").replace(r"\text{", r"\mathrm{")
    tex = re.sub(r"_\{(\w)\}", r"_\1", tex)
    tex = re.sub(
        r"\\(thinspace|nonumber|times|q?quad)(?![A-Za-z])|\\\\|[~&\s]", "", tex
    )
    return tex.rstrip(".,")


def same_as(page, tex):
    if page == tex:
        return "the same"
    i = next(k for k, (u, v) in enumerate(zip(page + " ", tex + " ")) if u != v)
    return f"page {page[i : i + 30]!r}, TeX {tex[i : i + 30]!r}"


def readme_F0(gamma_value=None):
    """|Gamma(gamma + iy)|^2 is Gamma(gamma + iy) Gamma(gamma - iy) for real
    gamma, y."""
    f0, gam, _ = readme_eq67()
    rhs = L.sides(f0)[1]
    assert rhs.count(ABS_GAMMA) == 1, rhs
    rhs = rhs.replace(
        ABS_GAMMA, r"\Gamma(\gamma + i y)\thinspace\Gamma(\gamma - i y)"
    )
    gval = (
        L.to_sympy(L.sides(gam)[1], {r"\alpha": al, "Z": Z})
        if gamma_value is None
        else gamma_value
    )
    expr = L.to_sympy(
        rhs, {"p": pH, "R": R, r"\gamma": g, "y": y, "i": sp.I}, funcs=GAMMA
    )
    return expr.subs(g, gval).subs(Z, 1)


def readme_y(sign=1):
    """The + instance of the page's y of eq. 7 is for electrons."""
    return L.to_sympy(
        L.sides(readme_eq67()[2])[1],
        {r"\alpha": al, "Z": Z, "W": W, "p": pH},
        sign=sign,
    )


def readme_limit():
    first, second = L.parts(
        L.display(r"\Gamma(1 + iy)\thinspace\Gamma(1 - iy) = \frac")
    )
    tok = {"y": y, "i": sp.I}
    lhs, rhs = (L.to_sympy(s, tok, funcs=GAMMA) for s in L.sides(first))
    head, tail = second.split(r"\to")
    assert head.strip() == "F_0", head
    mid, last = (L.to_sympy(s, tok) for s in L.sides(tail))
    return lhs, rhs, mid, last


def readme_F(eta_value):
    return readme_spectrum()[3].subs(eta, eta_value)


def as_in_tex(name, pin, *tex):
    """The display of the page is the transcribed TeX, which is in Hayen et
    al.'s source."""
    ours, theirs = bare(L.display(pin)), bare("".join(tex))
    return [
        in_source(f"Hayen et al. 2018, {name} as transcribed", HAYEN, *tex),
        Result(
            f"the page gives Hayen et al.'s {name} (spacing aside)",
            ours == theirs,
            same_as(ours, theirs),
        ),
    ]


@derivation("nd.hayen4")
def check_hayen4():
    """The page's eq. 4 is that of Hayen et al.'s TeX. It has eleven factors
    besides F_0, as the text says, and am3_mojo sets all of them to 1."""
    _, n = readme_eq4()
    words = {"ten": 10, "eleven": 11, "twelve": 12}
    said = re.search(
        r"The (\w+) other factors correct the spectrum",
        L.line("other factors correct the spectrum"),
    ).group(1)
    set_to_1 = re.search(
        r"am3_mojo sets all (\w+) factors to 1", L.line("am3_mojo sets all")
    ).group(1)
    return [
        *as_in_tex(
            "eq. 4",
            r"N(W)\thinspace dW = \frac{G_V^2 V_{ud}^2}{2\pi^3}",
            *HAYEN_EQ4,
        ),
        Result(
            f"the page's eq. 4 has {n} corrections besides F_0, as its "
            f"text says ({said}, all set to 1)",
            words.get(said) == n and set_to_1 == said,
            f"{n} in the equation",
        ),
    ]


@derivation("nd.bound")
def check_bound():
    """The page's share of the bound decays is the ratio of Hayen et al.'s TeX.
    Theirs is the ratio of the bound to the free decays. The share of all
    decays is smaller by 4e-6 of itself, far below the printed digits."""
    bound = re.search(
        r"the bound decay into a hydrogen atom, \$([^$]+)\$ of the decays",
        L.line("am3_mojo sets all"),
    ).group(1)
    ratio = re.search(r"\$([\d.]+)\\cdot 10\^\{(-?\d+)\}\$", HAYEN_BOUND)
    return [
        in_source(
            "Hayen et al. 2018, Sec. VII.E as transcribed", HAYEN, HAYEN_BOUND
        ),
        Result(
            f"the bound decay, {bound} of the decays, is Hayen et al.'s "
            "ratio (Sec. VII.E)",
            split_number(bound) == (ratio.group(1), int(ratio.group(2))),
            f"TeX {ratio.group(1)} x 10^{ratio.group(2)}",
        ),
    ]


@derivation("nd.hayen67")
def check_hayen67():
    """The page's eqs. 6 and 7 are those of Hayen et al.'s TeX."""
    return as_in_tex(
        "eqs. 6-7", r"F_0(Z, W) = 4 (2pR)^{2(\gamma - 1)}", *HAYEN_EQ67
    )


@derivation("nd.gamma1")
def check_gamma1():
    """The page's gamma_1 is the gamma of Hayen et al.'s eq. 7 at Z = 1, the
    charge of the proton. The page's alpha^2 is the one of the code's alpha."""
    line = L.line(r"(written $\gamma_1$ here) set to 1")
    ours = re.search(r"their \$\\gamma = ([^$]+)\$ \(written", line).group(1)
    square = re.search(r"neglects \$\\alpha\^2 = ([^$]+)\$", line).group(1)
    eq7 = L.parts(L.display(r"F_0(Z, W) = 4 (2pR)^{2(\gamma - 1)}"))[1]
    left, right = L.sides(eq7)
    gamma = L.to_sympy(right, {r"\alpha": al, "Z": Z})
    return [
        in_source(
            "Hayen et al. 2018, eq. 7 as transcribed", HAYEN, HAYEN_EQ67[1]
        ),
        Result("the page's eq. 7 gives gamma", left == r"\gamma", left),
        exact(
            "gamma_1 is eq. 7 at Z = 1",
            gamma.subs(Z, 1) - L.to_sympy(ours, {r"\alpha": al}),
        ),
        Result(
            f"alpha^2 = {square} as printed",
            rounds_to(mpf(ALPHA_X) ** 2, square),
            mp.nstr(mpf(ALPHA_X) ** 2, 8),
        ),
    ]


@derivation("nd.limit")
def check_limit():
    """Eq. 6 at Z = 1 with gamma set to 1 is the page's F, by the reflection
    formula of the gamma function."""
    lhs, rhs, mid, last = readme_limit()
    f0 = readme_F0(gamma_value=1)
    g3 = L.to_sympy(L.sides(L.inline(r"\Gamma(3)^2 = 4"))[0], {}, funcs=GAMMA)
    n3 = L.to_sympy(L.sides(L.inline(r"\Gamma(3)^2 = 4"))[1], {})
    z = sp.Symbol("z", positive=True)
    rec = [
        L.to_sympy(s, {"z": z}, funcs=GAMMA)
        for s in L.sides(L.inline(r"\Gamma(1 + z) = z\thinspace\Gamma(z)"))
    ]
    y_line = L.to_sympy(
        L.sides(L.inline(r"y = \alpha W/p"))[1],
        {r"\alpha": al, "W": W, "p": pH},
    )
    z_y = int(
        re.search(
            r"At \$Z = (\d+)\$ their \$y = ",
            L.line("is the Sommerfeld parameter of the electron"),
        ).group(1)
    )
    fac = L.to_sympy(
        re.search(
            r"the factor \$([^$]+)\$ is 1, "
            r"which removes the cut-off radius",
            L.line("which removes the cut-off radius"),
        ).group(1),
        {"p": pH, "R": R, r"\gamma": g},
    )
    f0_gen = readme_F0(gamma_value=g)
    fac6 = f0_gen / f0_gen.subs(pH, 1 / (2 * R))
    out = [
        Result(
            "the page's (2pR)^(2(gamma - 1)) is eq. 6's factor with "
            "p and R, and is 1 at gamma = 1",
            sp.simplify(sp.powsimp(fac - fac6, force=True)) == 0
            and fac.subs(g, 1) == 1,
            f"{fac6}",
        ),
        exact("Gamma(3)^2 = 4 as printed", g3 - n3),
        Result("... which is eq. 6's prefactor 4", n3 == 4, f"{n3}"),
        Result(
            "Gamma(1 + z) = z Gamma(z) as printed",
            sp.gammasimp(rec[0] - rec[1]) == 0,
            "gammasimp: 0",
        ),
        Result(
            "the page's Gamma(1 + iy) Gamma(1 - iy) = pi "
            "y/sinh(pi y) (reflection formula)",
            sp.simplify(sp.gammasimp(lhs - rhs)) == 0,
            "gammasimp: 0",
        ),
        Result(
            "eq. 6 at gamma = 1 = the page's e^(pi y) pi "
            "y/sinh(pi y), any R (the identity used)",
            sp.simplify(sp.gammasimp(f0 - mid)) == 0,
            f"eq. 6 at gamma = 1: {sp.gammasimp(f0)}",
        ),
        exact(
            "= 2 pi y/(1 - e^(-2 pi y)), as printed",
            (mid - last).rewrite(sp.exp),
        ),
        exact("= the page's F(E) at eta = y", last - readme_F(y)),
        exact(
            f"their y at the page's Z = {z_y} (upper sign) = its alpha W/p",
            readme_y(+1).subs(Z, z_y) - y_line,
        ),
    ]
    rand = rng(3)
    pts = [(mp.mpf(10) ** mp.mpf(rand.uniform(-3, 1)),) for _ in range(20)]
    out.append(
        numeric(
            "|Gamma(1 + iy)|^2 = Gamma(1 + iy) Gamma(1 - iy) for real y "
            "(mpmath, 50 digits)",
            lambda yy: abs(mp.gamma(1 + 1j * yy)) ** 2,
            lambda yy: (mp.gamma(1 + 1j * yy) * mp.gamma(1 - 1j * yy)).real,
            pts,
        )
    )
    L.line(
        r"$\vert\Gamma(1 + iy)\vert^2$ $= \Gamma(1 + "
        r"iy)\thinspace\Gamma(1 - iy)$"
    )  # The page must print this identity.
    out.append(
        numeric(
            "... = pi y/sinh(pi y) (mpmath, 50 digits)",
            lambda yy: abs(mp.gamma(1 + 1j * yy)) ** 2,
            lambda yy: mp.pi * yy / mp.sinh(mp.pi * yy),
            pts,
        )
    )
    return out


def readme_spectrum(e0=E0):
    line = L.display(r"\frac{dN}{dE} \propto F(E)")
    lhs, rhs = L.parts(line)[0].split(r"\propto")
    assert lhs.strip() == r"\frac{dN}{dE}", lhs
    Fsym = sp.Function("F")
    rhs_of = lambda name, tokens: L.to_sympy(
        L.sides(L.part(line, name))[1], tokens
    )
    return (
        L.to_sympy(rhs, {"p": p, "E": E, "E_0": e0}, funcs={"F": Fsym}),
        Fsym,
        rhs_of(r"E_{\bar\nu} =", {"E": E, "E_0": e0}),
        rhs_of("F(E) =", {r"\eta": eta}),
        rhs_of(r"\eta =", {r"\alpha": al, "E": E, "p": p}),
    )


def readme_units():
    w = L.to_sympy(L.sides(L.inline(r"W = E/m_e"))[1], {"E": E, "m_e": me})
    w0 = L.to_sympy(
        L.sides(L.inline(r"W_0 = E_0/m_e"))[1], {"E_0": E0, "m_e": me}
    )
    L.line(r"and their $p$ is the electron's momentum over $m_e$")
    return {W: w, W0: w0, pH: p / me}


@derivation("nd.spectrum")
def check_spectrum():
    """The page's spectrum is its eq. 4 without the eleven corrections and with
    F_0 in the limit of nd.limit."""
    spec, Fsym, Enu, F, eta_ = readme_spectrum(E0)
    eq4, _ = readme_eq4()
    units = readme_units()
    last = readme_limit()[3]
    z = L.to_sympy(
        L.sides(L.after(r"the Fermi function of a point charge $"))[1], {}
    )
    hayen = (
        eq4.replace(sp.Function("F0"), lambda zz, w: last.subs(y, readme_y(+1)))
        .subs(Z, z)
        .subs(units)
        / me
    )
    page = spec.replace(Fsym, lambda e: F.subs(eta, eta_))
    r = sp.simplify(page / hayen)
    return [
        Result(
            "the page's dN/dE / (eq. 4 without corrections, in energies) "
            "is a constant (no E, no p)",
            not r.has(E) and not r.has(p),
            f"ratio {r}",
        ),
        exact(
            "E_nu-bar = E_0 - E: the leptons share E_0 "
            "(energy conservation, proton recoil neglected)",
            Enu - (E0 - E),
        ),
        exact(
            "eta = alpha E/p is Hayen et al.'s y at Z = 1 in energies "
            "(W = E/m_e, p -> p/m_e)",
            eta_ - readme_y(+1).subs(Z, 1).subs(readme_units()),
        ),
    ]


@derivation("nd.size")
def check_size():
    """Eq. 6 at Z = 1 with gamma_1 and the proton's size is within 10^-3 of the
    page's F above 0.1 keV.
    R = sqrt(5/3) r_p is the radius of a uniform sphere of charge radius r_p
    (PDG 2026)."""
    rr, rp = sp.symbols("r R_s", positive=True)
    mean_r2 = sp.integrate(rr**4, (rr, 0, rp)) / sp.integrate(
        rr**2, (rr, 0, rp)
    )
    r_p = sp.Symbol("r_p", positive=True)
    R_page = L.to_sympy(
        L.sides(L.inline(r"R = \sqrt{5/3}\thinspace r_p"))[1], {"r_p": r_p}
    )
    rp_page = number(
        re.search(r"\$r_p\$ = ([\d.]+) fm", L.line(r"$r_p$ = ")).group(1)
    )

    with mp.workdps(30):
        m = re.search(
            r"changes \$F\$ by less than \$10\^\{(-\d+)\}\$ for "
            r"kinetic energies above ([\d.]+) keV",
            L.line("for kinetic energies above"),
        )
        bound, t_min = mp.mpf(10) ** int(m.group(1)), mp.mpf(m.group(2)) / 1000
        R_units = mpf(R_page.subs(r_p, sp.Rational(str(rp_page)))) * M_E / HBARC
        F0 = sp.lambdify((y, pH, R), readme_F0().subs(al, ALPHA_X), "mpmath")
        Fp = sp.lambdify(eta, readme_F(eta), "mpmath")
        t = [
            t_min * (((E0_MP - M_E) / t_min) ** (mp.mpf(k) / 40))
            for k in range(41)
        ]
        dev = 0
        for T in t:
            w = 1 + T / M_E
            ph = mp.sqrt(w**2 - 1)
            yy = ALPHA * w / ph
            dev = worst_of((dev, abs(mp.re(F0(yy, ph, R_units)) / Fp(yy) - 1)))
        return [
            exact(
                "a uniform sphere of radius R has <r^2> = 3R^2/5: the page's "
                "R = sqrt(5/3) r_p has <r^2> = r_p^2",
                mean_r2.subs(rp, R_page) - r_p**2,
            ),
            Result(
                "r_p = 0.84075 fm: the PDG 2026 p listing (p. 8, MOHR 25)",
                rp_page == R_P_FM,
                f"{rp_page} fm",
            ),
            listed(
                f"the PDF of the p listing prints this r_p with its error in "
                f"the first row of p CHARGE RADIUS (p. {R_P_PAGE})",
                "R_P",
                # The PDF repeats a bold value four times.
                "±".join(R_P) * 4 + R_P_LABEL,
            ),
            Result(
                "eq. 6 at Z = 1 (gamma_1, R) / F - 1 stays below the page's "
                "bound above its 0.1 keV",
                dev < bound,
                f"at most {mp.nstr(dev, 3)} at 41 energies from 0.1 keV to "
                "the end point",
            ),
        ]


@derivation("nd.Fp")
def check_Fp():
    """F p = 2 pi alpha E/(1 - e^(-2 pi alpha E/p)) with the page's F and eta,
    finite (2 pi alpha m_e) at p -> 0."""
    first, second = L.parts(
        L.display(r"F(E)\thinspace p = \frac{2\pi\alpha E}")
    )
    lhs, rhs = L.sides(first)
    assert lhs == r"F(E)\thinspace p", lhs
    form = L.to_sympy(rhs, {r"\alpha": al, "E": E, "p": p})
    lim_lhs, lim_rhs = L.sides(second)
    assert lim_lhs == r"\lim_{p \to 0} F(E)\thinspace p", lim_lhs
    limit = L.to_sympy(lim_rhs, {r"\alpha": al, "m_e": me})
    Fp = readme_F(readme_spectrum()[4]) * p
    shell = form.subs(E, sp.sqrt(p**2 + me**2))
    grows = L.to_sympy(
        re.search(
            r"grows like \$([^$]+)\$ at the bottom", L.line("grows like")
        ).group(1),
        {"p": p},
    )
    return [
        exact(
            "the page's F(eta) p with eta = alpha E/p = its 2 pi "
            "alpha E/(1 - e^(-2 pi alpha E/p))",
            Fp - form,
        ),
        exact(
            "lim p -> 0 at E = sqrt(p^2 + m_e^2): the page's 2 pi alpha m_e",
            sp.limit(shell, p, 0, "+") - limit,
        ),
        exact(
            "F alone grows like the page's p^(-1) there: F/p^(-1) -> "
            "2 pi alpha m_e",
            sp.limit(shell / p / grows, p, 0, "+") - limit,
        ),
    ]


# ----------------------------------------------------- the lab frame
def readme_gamma_n(En):
    return L.to_sympy(
        L.sides(L.inline(r"\gamma_n = E_n/m_n"))[1], {"E_n": En, "m_n": mn}
    )


def readme_source(En, Nn, FX, beta):
    """Q_X and N_n are per unit energy, as the text says."""
    L.line(
        r"where $N_n$ is the neutron density per unit energy, $Q_{X}$ the "
        r"source of product $X$ per unit energy"
    )
    lhs, rhs = L.sides(
        L.parts(L.display(r"\frac{N_n(E_n)}{\gamma_n\thinspace \tau_n}"))[0]
    )
    assert lhs == "Q_X(E)", lhs
    measure, body = (
        L.between(rhs, r"\int ", r"\thinspace "),
        rhs.split(r"\thinspace ", 1)[1],
    )
    dEn = sp.Symbol("dE_n")
    m = L.to_sympy(measure, {"dE_n": dEn, "E_n": En})
    weight = sp.diff(m, dEn)
    assert sp.simplify(m - weight * dEn) == 0, measure
    tau = sp.Symbol("tau_n", positive=True)
    tokens = {
        "E_n": En,
        "E": E,
        r"\gamma_n": readme_gamma_n(En),
        r"\tau_n": tau,
        r"\beta_n": beta,
    }
    # The page writes F_X(x; beta_n), with a semicolon before the parameter.
    integrand = L.to_sympy(
        body.replace(";", ","), tokens, funcs={"N_n": Nn, "F_X": FX}
    )
    return weight, integrand


@derivation("nd.source")
def check_source():
    """Q_X counts the decays: N_n dE_n neutrons decay at the time-dilated rate,
    and each decay makes F_X dx products."""
    En, tau = sp.symbols("E_n tau_n", positive=True)
    Nn, FX = sp.Function("N_n"), sp.Function("F_X")
    beta = sp.Function("beta_n")(En)
    gamma = En / mn
    xx = L.to_sympy(L.sides(L.inline(r"x = E/E_n"))[1], {"E": E, "E_n": En})
    dE = sp.Symbol("dE")
    dx = L.to_sympy(L.sides(L.inline(r"dx = dE/E_n"))[1], {"dE": dE, "E_n": En})
    counted = Nn(En) / (gamma * tau) * FX(xx, beta) * sp.diff(xx, E)
    weight, integrand = readme_source(En, Nn, FX, beta)
    rate = L.to_sympy(
        L.inline(r"1/(\gamma_n\tau_n)"),
        {r"\gamma_n": readme_gamma_n(En), r"\tau_n": tau},
    )
    tau_page = re.search(
        r"The neutron's mean life is \$\\tau_n\$ = ([\d.]+) s,",
        L.line("The neutron's mean life is "),
    ).group(1)
    return [
        Result(
            f"the page's tau_n = {tau_page} s is the code's TAU_N",
            sp.Rational(tau_page) == CONST["TAU_N"],
            f"{printed('TAU_N')} s",
        ),
        listed(
            f"the PDF of the n listing prints the code's TAU_N as OUR "
            f"AVERAGE (p. {LISTED['TAU_N'][2]})",
            "TAU_N",
            f"{printed('TAU_N')} ± {TAU_N_ERROR} OUR AVERAGE",
        ),
        exact(
            "the page's Q_X = the count of the decays per unit energy "
            "(any N_n, F_X; integrands in E_n)",
            weight * integrand - counted,
        ),
        exact(
            "the page's dx = dE/E_n: x = E/E_n at a fixed E_n",
            dx - sp.diff(xx, E) * dE,
        ),
        exact(
            "the page's rate 1/(gamma_n tau_n) is the time-dilated one, "
            "gamma_n = E_n/m_n (c = 1)",
            rate - 1 / (gamma * tau),
        ),
    ]


def readme_box():
    tex = L.part(
        L.display(r"x \in \left[\frac{E^\ast - \beta_n p^\ast}{m_n}"), r"x \in"
    )
    assert tex.startswith(r"x \in \left[") and tex.endswith(r"\right]"), tex
    lo, hi = L.split_top(L.between(tex, r"\left[", r"\right]"), r",\ ")
    tok = {r"E^\ast": Es, r"\beta_n": b, r"p^\ast": ps, "m_n": mn}
    return L.to_sympy(lo, tok), L.to_sympy(hi, tok)


@derivation("nd.box")
def check_box():
    """The boost makes x = E/E_n linear in cos theta*: uniform over the page's
    range for an isotropic decay."""
    gam = 1 / sp.sqrt(1 - b**2)
    tok = {
        r"\gamma_n": gam,
        r"E^\ast": Es,
        r"\beta_n": b,
        r"p^\ast": ps,
        r"\cos\theta^\ast": c,
        "m_n": mn,
    }
    E_page = L.to_sympy(
        L.sides(
            L.inline(r"E = \gamma_n(E^\ast + \beta_n p^\ast\cos\theta^\ast)")
        )[1],
        tok,
    )
    x_page = L.to_sympy(
        L.sides(L.inline(r"x = (E^\ast + \beta_n p^\ast\cos\theta^\ast)/m_n"))[
            1
        ],
        tok,
    )
    boost = sp.Matrix([[gam, gam * b], [gam * b, gam]]) * sp.Matrix(
        [Es, ps * c]
    )
    Ens = sp.Symbol("E_n", positive=True)
    En = sp.solve(sp.Eq(readme_gamma_n(Ens), gam), Ens)[0]
    ends = lambda lo, hi: (
        (x_page.subs(c, -1) - lo) ** 2 + (x_page.subs(c, 1) - hi) ** 2
    )
    lo, hi = readme_box()
    return [
        exact(
            "the page's lab energy = the Lorentz boost along the "
            "neutron's direction",
            E_page - boost[0],
        ),
        exact(
            "the page's x = E/E_n with E_n from its gamma_n = E_n/m_n (c = 1)",
            x_page - E_page / En,
        ),
        Result(
            "x is linear in cos theta* (so uniform for an isotropic decay)",
            sp.diff(x_page, c, 2) == 0,
            f"x = {sp.simplify(x_page)}",
        ),
        exact("x at cos theta* = -1, +1: the page's ends", ends(lo, hi)),
    ]


@derivation("nd.density")
def check_density():
    """The density over the range: (1/2)/(dx/dcos theta*) = m_n/(2 beta_n
    p*)."""
    xx = (Es + b * ps * c) / mn
    density = L.to_sympy(
        L.inline(r"m_n/(2\beta_n p^\ast)"),
        {"m_n": mn, r"\beta_n": b, r"p^\ast": ps},
    )
    return [
        exact(
            "(1/2)/(dx/dc) = the page's density",
            sp.Rational(1, 2) / sp.diff(xx, c) - density,
        ),
    ]


def readme_FX():
    lhs, rhs = L.sides(
        L.parts(
            L.display(r"F_X(x;\beta_n) = \int dE^\ast\thinspace f_X(E^\ast)")
        )[0]
    )
    assert lhs == r"F_X(x;\beta_n)" and rhs.startswith(
        r"\int dE^\ast\thinspace f_X(E^\ast)\thinspace "
    ), rhs
    factor = L.between(rhs, r"f_X(E^\ast)\thinspace ", r"\thinspace H")
    arg = L.between(rhs, r"H\negthinspace\left(", r"\right)")
    absval = r"\vert m_n x - E^\ast\vert"
    assert arg.count(absval) == 1, arg
    tok = {
        "m_n": mn,
        r"\beta_n": b,
        r"p^\ast": ps,
        r"E^\ast": Es,
        "x": x,
        "A": sp.Abs(mn * x - Es),
    }
    return L.to_sympy(factor, tok), L.to_sympy(arg.replace(absval, "A"), tok)


@derivation("nd.FX")
def check_FX():
    """F_X sums the boxes of nd.box: its factor is the density, H is 1 on the
    range, and a box holds one product."""
    factor, arg = readme_FX()
    lo, hi = readme_box()
    dens = L.to_sympy(
        L.inline(r"m_n/(2\beta_n p^\ast)"),
        {"m_n": mn, r"\beta_n": b, r"p^\ast": ps},
    )
    return [
        exact(
            "the factor = the page's density m_n/(2 beta_n p*)",
            factor - dens,
        ),
        exact(
            "H's argument vanishes at the page's ends of the range",
            arg.subs(x, lo) ** 2 + arg.subs(x, hi) ** 2,
        ),
        exact(
            "... and is beta_n p* > 0 in its middle, E*/m_n",
            arg.subs(x, (lo + hi) / 2) - b * ps,
        ),
        exact(
            "one product per box: the integral of the factor over "
            "the range is 1",
            sp.integrate(factor, (x, lo, hi)) - 1,
        ),
        exact(
            "its mean share is E*/m_n (the middle of the range)",
            sp.integrate(x * factor, (x, lo, hi)) - Es / mn,
        ),
    ]


@derivation("nd.xp")
def check_xp():
    """The proton takes the page's m_n - E_0 (energy conservation), at rest in
    the neutron's frame:
    x_p = (m_n - E_0)/m_n."""
    E0s = sp.Symbol("E_0", positive=True)
    xp = L.to_sympy(
        L.sides(L.inline(r"x_p = (m_n - E_0)/m_n"))[1], {"m_n": mn, "E_0": E0s}
    )
    Ep = L.to_sympy(
        L.after("The proton takes the remaining $"), {"m_n": mn, "E_0": E0s}
    )
    lo, hi = readme_box()
    return [
        exact(
            "the proton's m_n - E_0: m_n less the electron's and "
            "antineutrino's E_0",
            Ep - (mn - E0s),
        ),
        exact(
            "a product at rest (p* = 0) has the single x = E*/m_n "
            "(the range of nd.box)",
            (lo - hi).subs(ps, 0),
        ),
        exact("x_p = (m_n - E_0)/m_n", xp - lo.subs({ps: 0, Es: Ep})),
    ]


def readme_antinu():
    tex = L.part(L.display(r"x \in \left[\frac{(1 - \beta_n"), r"x \in")
    assert tex.startswith(r"x \in \left[") and tex.endswith(r"\right]"), tex
    lo, hi = L.split_top(L.between(tex, r"\left[", r"\right]"), r",\ ")
    Enu = sp.Symbol("E_nu", positive=True)
    tok = {r"E_{\bar\nu}": Enu, r"\beta_n": b, "m_n": mn}
    return Enu, L.to_sympy(lo, tok), L.to_sympy(hi, tok)


@derivation("nd.antinu")
def check_antinu():
    """The antineutrino's range is that of nd.box for a massless product,
    p* = E* = E_nu-bar."""
    Enu, lo, hi = readme_antinu()
    star = L.to_sympy(L.sides(L.inline(r"p^\ast = E^\ast"))[1], {r"E^\ast": Es})
    blo, bhi = readme_box()
    sub = {ps: star}
    return [
        exact(
            "massless: E*^2 - p*^2 = 0 with the page's p* = E*",
            Es**2 - star**2,
        ),
        exact(
            "nd.box's ends at p* = E* = E_nu-bar: the page's range",
            (blo.subs(sub).subs(Es, Enu) - lo) ** 2
            + (bhi.subs(sub).subs(Es, Enu) - hi) ** 2,
        ),
    ]


@derivation("nd.stable")
def check_stable():
    """The lower ends without cancellation: the page's two forms are exact
    identities."""
    v, t = (
        (1 + sp.Symbol("w", positive=True)),
        (1 + sp.Symbol("s", positive=True)),
    )
    Ev, pv = me * (v**2 + v**-2) / 2, me * (v**2 - v**-2) / 2
    gv = (t**2 + t**-2) / 2
    first, second = L.parts(L.display(r"E^\ast - \beta_n p^\ast = \frac{m_e"))
    gm = sp.Symbol("gamma_n", positive=True)
    tok = {
        r"E^\ast": Ev,
        r"p^\ast": pv,
        r"\beta_n": b,
        "m_e": me,
        r"\gamma_n": gm,
    }
    beta = L.to_sympy(
        L.sides(
            L.inline(r"\beta_n = \sqrt{(\gamma_n - 1)(\gamma_n + 1)}/\gamma_n")
        )[1],
        {r"\gamma_n": gm},
    )
    shell = [
        L.to_sympy(s, {r"E^{\ast 2}": Ev**2, r"p^{\ast 2}": pv**2, "m_e": me})
        for s in L.sides(L.inline(r"E^{\ast 2} - p^{\ast 2} = m_e^2"))
    ]
    l1, r1 = (L.to_sympy(s, tok) for s in L.sides(first))
    l2, r2 = (L.to_sympy(s, tok) for s in L.sides(second))
    bv = beta.subs(gm, gv)
    return [
        exact(
            "the parametrisation is on the page's mass shell E*^2 - "
            "p*^2 = m_e^2",
            shell[0] - shell[1],
        ),
        exact(
            "the page's beta_n = sqrt(1 - 1/gamma_n^2)",
            (beta**2 - (1 - 1 / gm**2)).subs(gm, gv),
        ),
        exact(
            "E* - beta p* = m_e^2/(E* + p*) + (1 - beta) p*, any beta",
            l1 - r1,
        ),
        exact(
            "1 - beta = 1/(gamma^2 (1 + beta)) with the page's beta(gamma)",
            (l2 - r2).subs(b, bv).subs(gm, gv),
        ),
    ]


def spectrum_mean():
    spec, Fsym, _, F, eta_ = readme_spectrum(E0)
    num = {al: ALPHA_X, me: EXACT[me], E0: readme_E0().subs(EXACT)}
    dens = sp.lambdify(
        E,
        spec.replace(Fsym, lambda e: F.subs(eta, eta_))
        .subs(p, sp.sqrt(E**2 - me**2))
        .subs(num),
        "mpmath",
    )
    with mp.workdps(50):
        norm = mp.quad(dens, [M_E, E0_MP])
        return mp.quad(lambda e: e * dens(e), [M_E, E0_MP]) / norm


@derivation("nd.means")
def check_means():
    """The mean shares are <E*>/m_n at any beta, and the page's 5.11e-4,
    8.64e-4 and x_p = 0.99862 add up to 1.
    Lipari et al. give 5.1e-4."""
    with mp.workdps(50):
        mean = spectrum_mean()
    mid = L.to_sympy(
        L.after("Each range has its middle at $"),
        {r"E^\ast": Es, "m_n": mn},
    )
    L.line(
        r"a product therefore has "
        r"$\langle x\rangle = \langle E^\ast\rangle/m_n$ for any $\beta_n$"
    )
    lo, hi = readme_box()
    e_txt, nu_txt = re.search(
        r"the mean energy \$\\langle E\\rangle\$ = ([\d.]+) MeV, and the "
        r"antineutrino \$E_0 - \\langle E\\rangle\$ = ([\d.]+) MeV",
        L.line("the mean energy"),
    ).groups()
    m = re.search(
        r"the antineutrinos take \$([^$]+)\$ of the neutron's energy and "
        r"the electrons \$([^$]+)\$",
        L.line("on average the antineutrinos take"),
    )
    xp_txt = L.sides(L.inline(r"x_p = 0.99862"))[1]
    xp = L.to_sympy(
        L.sides(L.inline(r"x_p = (m_n - E_0)/m_n"))[1],
        {"m_n": mn, "E_0": E0},
    )
    Enu = readme_spectrum(E0)[2]
    # E_nu-bar = E_0 - E is linear in E, so its mean is its value at the mean
    # of the spectrum.
    Ebar = sp.Symbol("Ebar")
    with mp.workdps(50):
        nu_mean = sp.lambdify((E0, E), Enu, "mpmath")(E0_MP, mean)
        xp_val = mpf(xp.subs(E0, readme_E0()).subs(EXACT))
    total = xp + (Ebar + Enu.subs(E, Ebar)) / mn
    lip = L.sides(
        L.inline(
            r"\langle E_{\bar\nu_e}\rangle/E_n \simeq 5.1 \times 10^{-4}"
        ).replace(r"\simeq", "=")
    )[1]
    return [
        in_source(
            "Lipari et al.'s mean share as transcribed", LIPARI, LIPARI_MEAN
        ),
        exact(
            "the mean share over the range is its middle, the page's "
            "E*/m_n (any beta)",
            (lo + hi) / 2 - mid,
        ),
        Result(
            f"<E> = {e_txt} MeV from the page's spectrum, as printed",
            rounds_to(mean, e_txt),
            f"<E> = {mp.nstr(mean, 10)} MeV",
        ),
        Result(
            f"<E_nu-bar> = E_0 - <E> = {nu_txt} MeV, as printed",
            rounds_to(nu_mean, nu_txt),
            f"{mp.nstr(nu_mean, 10)} MeV",
        ),
        Result(
            f"antineutrino share {m.group(1)}, electron share "
            f"{m.group(2)}, as printed",
            rounds_to(nu_mean / M_N, m.group(1))
            and rounds_to(mean / M_N, m.group(2)),
            f"{mp.nstr(nu_mean / M_N, 6)}, {mp.nstr(mean / M_N, 6)}",
        ),
        Result(
            f"x_p = {xp_txt}, as printed",
            rounds_to(xp_val, xp_txt),
            f"x_p = {mp.nstr(xp_val, 10)}",
        ),
        exact(
            "x_p + <x_e> + <x_nu> = 1 (energy per decay; any mean <E>)",
            total - 1,
        ),
        Result(
            "Lipari et al.'s 5.1e-4 as quoted, and the share rounds to it",
            number(lip) == mp.mpf("5.1e-4") and rounds_to(nu_mean / M_N, lip),
            f"quoted {lip}",
        ),
    ]


@derivation("nd.ends")
def check_ends():
    """The antineutrino reaches x = 2(E_0 - m_e)/m_n = 1.664e-3 for beta -> 1,
    and Lipari et al.'s form leaves out the recoil. Their 2(m_n - m_p - m_e)/m_n
    puts m_n - m_p for E_0, and exceeds ours by twice the largest recoil over
    m_n."""
    line = L.line(
        "For an ultra-relativistic neutron the antineutrino takes up to"
    )
    formula, val = re.search(
        r"takes up to \$x = ([^$=]+) = ([^$=]+)\$ of "
        r"the energy",
        line,
    ).groups()
    tok = {"E_0": E0, "m_e": me, "m_n": mn, "m_p": mp_}
    page = L.to_sympy(formula, tok)
    Enu, _, hi = readme_antinu()
    nu_max = readme_spectrum(E0)[2].subs(E, me)
    quote = L.line(
        r"E_{\bar\nu}^{\max}/E_n$ $\simeq 2(m_n - m_p - "
        r"m_e)/m_n$ $\simeq 1.66 \times 10^{-3}"
    )
    lip_formula, lip_val = re.search(
        r"E_\{\\bar\\nu\}\^\{\\max\}/E_n\$ \$\\simeq ([^$]+)\$ "
        r"\$\\simeq ([^$]+)\$",
        quote,
    ).groups()
    lip = L.to_sympy(lip_formula, tok)
    e0 = readme_E0()
    with mp.workdps(30):
        v_page, v_lip = (
            mpf(page.subs(E0, e0).subs(EXACT)),
            mpf(lip.subs(EXACT)),
        )
    return [
        in_source(
            "Lipari et al.'s end point as transcribed", LIPARI, *LIPARI_END
        ),
        exact(
            "the upper end of the page's antineutrino range at beta = 1 "
            "and the largest E_nu-bar",
            hi.subs({b: 1, Enu: nu_max}) - page,
        ),
        Result(
            f"= {val} with the code's masses, as printed",
            rounds_to(v_page, val),
            mp.nstr(v_page, 8),
        ),
        exact(
            "Lipari et al.'s form = ours with the page's m_n - m_p for "
            "E_0 (the recoil left out)",
            lip
            - page.subs(
                E0,
                L.to_sympy(
                    re.search(
                        r"with \$([^$]+)\$ for \$E_0\$, which leaves out "
                        r"the recoil",
                        quote,
                    ).group(1),
                    tok,
                ),
            ),
        ),
        exact(
            "... so it exceeds ours by 2 (m_n - m_p - E_0)/m_n, "
            "twice the largest recoil over m_n",
            lip - page.subs(E0, e0) - 2 * (mn - mp_ - e0) / mn,
        ),
        Result(
            f"their {lip_val} as quoted; ours, {mp.nstr(v_page, 4)}, "
            f"rounds to it (their form gives {mp.nstr(v_lip, 4)})",
            number(lip_val) == mp.mpf("1.66e-3") and rounds_to(v_page, lip_val),
            f"quoted {lip_val}",
        ),
    ]


# ----------------------------------------------------- the sources on the grids
def readme_lnE(En, nn, FX, beta, tau, gamma):
    first, second = L.parts(L.display(r"E\thinspace Q_X(E) = \int d\ln E_n"))
    lhs, rhs = L.sides(first)
    assert lhs == r"E\thinspace Q_X(E)" and rhs.startswith(
        r"\int d\ln E_n\thinspace "
    ), (lhs, rhs)
    body = rhs[len(r"\int d\ln E_n\thinspace ") :].replace(";", ",")
    tok = {
        "x": E / En,
        r"\gamma_n": gamma,
        r"\tau_n": tau,
        r"\beta_n": beta,
        "E_n": En,
    }
    nlhs, nrhs = L.sides(second)
    assert nlhs == "n_n", nlhs
    return L.to_sympy(body, tok, funcs={"n_n": nn, "F_X": FX}), nrhs


@derivation("nd.lnE")
def check_lnE():
    """E Q_X(E) per d ln E_n is the page's Q_X times E, with dE_n/E_n = d ln E_n
    and n_n = E_n N_n."""
    En, tau = sp.symbols("E_n tau_n", positive=True)
    Nn, FX = sp.Function("N_n"), sp.Function("F_X")
    beta = sp.Function("beta_n")(En)
    gamma = readme_gamma_n(En)
    nrhs = readme_lnE(En, lambda e: e, FX, beta, tau, gamma)[1]
    n_of = L.to_sympy(nrhs, {"E_n": En, "N_n": Nn(En)})
    integrand = readme_lnE(En, lambda e: n_of, FX, beta, tau, gamma)[0]
    weight, q_integrand = readme_source(En, Nn, FX, beta)
    return [
        exact(
            "the page's integrand per d ln E_n = E x "
            "(Q_X's integrand per dE_n) x E_n",
            integrand - E * weight * q_integrand * En,
        )
    ]


def readme_hat():
    parts = L.parts(L.display(r"\Lambda_j(x) = \frac{x - x_{j-1}}"))
    pieces = []
    for q, cond in zip(
        parts, (r"(x_{j-1} \le x \le x_j)", r"(x_j \le x \le x_{j+1})")
    ):
        lhs, rhs = L.sides(q)
        frac, tail = rhs.split(r"\quad ")
        assert lhs == r"\Lambda_j(x)" and tail == cond, (lhs, tail)
        pieces.append(frac)
    xm, x0, x1 = sp.symbols("x_m x_0 x_1", positive=True)
    tok = {"x": x, "x_{j-1}": xm, "x_j": x0, "x_{j+1}": x1}
    rise, fall = (L.to_sympy(f, tok) for f in pieces)
    return (
        lambda X, a, b_: rise.subs({x: X, xm: a, x0: b_}, simultaneous=True),
        lambda X, a, b_: fall.subs({x: X, x0: a, x1: b_}, simultaneous=True),
    )


def readme_bin(w, a, b_, xa_, xb_):
    first, second = L.parts(
        L.display(r"\mathcal N_j = \omega_k\thinspace\frac{x_b - x_a}{b - a}")
    )
    tok = {r"\omega_k": w, "a": a, "b": b_, "x_a": xa_, "x_b": xb_}
    N = L.to_sympy(L.sides(first)[1], tok)
    En_ = L.to_sympy(L.sides(second)[1], {**tok, r"\mathcal N_j": N})
    return N, En_


@derivation("nd.bin")
def check_bin():
    """The page's N_j and E_j are the number and energy of a uniform box on its
    overlap with an interval."""
    w, a, b_, xa_, xb_ = sp.symbols("omega a b x_a x_b", positive=True)
    assert L.sides(L.inline(r"x_a = \max(a, x_j)"))[1] == r"\max(a, x_j)"
    assert (
        L.sides(L.inline(r"x_b = \min(b, x_{j+1})"))[1] == r"\min(b, x_{j+1})"
    )
    N, En_ = readme_bin(w, a, b_, xa_, xb_)
    dens = w / (b_ - a)
    # The three intervals need a < x_1 < x_2 < b.
    x1, x2 = sp.symbols("x_1 x_2", positive=True)
    total = sum(
        N.subs({xa_: lo_, xb_: hi_})
        for lo_, hi_ in ((a, x1), (x1, x2), (x2, b_))
    )
    return [
        exact(
            "N_j = the integral of the density over the overlap",
            N - sp.integrate(dens, (x, xa_, xb_)),
        ),
        exact(
            "E_j = the integral of x times the density over it",
            En_ - sp.integrate(x * dens, (x, xa_, xb_)),
        ),
        exact(
            "the overlaps of consecutive intervals hold the box's weight",
            total - w,
        ),
    ]


@derivation("nd.share")
def check_share():
    """The page's shares of an interval are the box's integrals against the hat
    functions: they keep number and energy."""
    w, a, b_, xa_, xb_, xj, xj1 = sp.symbols(
        "omega a b x_a x_b x_j x_j1", positive=True
    )
    first, second = L.parts(L.display(r"K_j^\mathrm{lo} = \frac"))
    N, En_ = readme_bin(w, a, b_, xa_, xb_)
    tok = {
        r"\mathcal N_j": N,
        r"\mathcal E_j": En_,
        "x_j": xj,
        "x_{j+1}": xj1,
    }
    assert (
        L.sides(first)[0] == r"K_j^\mathrm{lo}"
        and L.sides(second)[0] == r"K_j^\mathrm{hi}"
    )
    klo, khi = (
        L.to_sympy(L.sides(first)[1], tok),
        L.to_sympy(L.sides(second)[1], tok),
    )
    rise, fall = readme_hat()
    dens = w / (b_ - a)
    return [
        exact(
            "K_lo = the integral of the box against Lambda_j "
            "(falling on [x_j, x_{j+1}])",
            klo - sp.integrate(dens * fall(x, xj, xj1), (x, xa_, xb_)),
        ),
        exact(
            "K_hi = ... against Lambda_{j+1} (rising there)",
            khi - sp.integrate(dens * rise(x, xj, xj1), (x, xa_, xb_)),
        ),
        exact("K_lo + K_hi = N_j (the number)", klo + khi - N),
        exact(
            "x_j K_lo + x_{j+1} K_hi = E_j (the energy)",
            xj * klo + xj1 * khi - En_,
        ),
    ]


@derivation("nd.proton")
def check_proton():
    """The proton's down share s_i is Lambda_{i-1}(x_p), q_p keeps number and
    energy, and with the step 0.1, s_i = 0.0145.
    The down share of the lowest point is lost."""
    r = sp.Symbol("r", positive=True)
    first, second = L.parts(L.display(r"s_i = \frac{E_0/m_n}"))
    Eim, Ei = sp.symbols("E_im E_i", positive=True)
    s_page = L.to_sympy(
        L.sides(first)[1],
        {"E_0": readme_E0(), "m_n": mn, "E_{i-1}": Eim, "E_i": Ei},
    ).subs(Eim, r * Ei)
    xp = L.to_sympy(
        L.sides(L.inline(r"x_p = (m_n - E_0)/m_n"))[1],
        {"m_n": mn, "E_0": readme_E0()},
    )
    rise, fall = readme_hat()
    s, w = sp.symbols("s0:4"), sp.symbols("w0:4")
    qform = L.sides(second)
    assert qform[0] == "q_p(E_i)", qform
    q = lambda i: L.to_sympy(
        qform[1],
        {
            "s_i": s[i],
            "w_i": w[i],
            "s_{i+1}": s[i + 1] if i < 3 else 0,
            "w_{i+1}": w[i + 1] if i < 3 else 0,
        },
    )
    q4 = [q(i) for i in range(4)]
    lost = s[0] * w[0]
    decays_energy = (
        sum(w[k] * ((1 - s[k]) + s[k] * r) * r**-k for k in range(4)) - lost * r
    )
    energy = sum(r**-k * q4[k] for k in range(4)) - decays_energy
    m = re.search(
        r"in \$\\ln E\$ \(([\d.]+)\)",
        L.line(r"with the same step $\Delta$ in $\ln E$"),
    )
    step = sp.Rational(m.group(1))
    share = re.search(
        r"every \$s_i\$ the same, ([\d.]+)\.",
        L.line("The equal steps make every"),
    ).group(1)
    with mp.workdps(30):
        value = mpf(s_page.subs(r, sp.exp(-step)).subs(EXACT))
    return [
        exact(
            "s_i = Lambda_{i-1}(x_p) (falling piece on [E_{i-1}/E_i, 1])",
            s_page - fall(xp, r, 1),
        ),
        exact(
            "1 - s_i = Lambda_i(x_p) (rising piece)",
            1 - s_page - rise(xp, r, 1),
        ),
        exact(
            "the energy: (1 - s_i) E_i + s_i E_{i-1} = x_p E_i",
            (1 - s_page) + s_page * r - xp,
        ),
        exact(
            "sum_i q_p(E_i) = the decays less the lowest point's down share",
            sum(q4) - (sum(w) - lost),
        ),
        exact(
            "sum_i E_i q_p(E_i) = the energy of the decays' shares, "
            "less the lost one",
            energy,
        ),
        Result(
            f"with the step {step}: every s_i = {share}, as printed",
            rounds_to(value, share),
            mp.nstr(value, 6),
        ),
    ]
