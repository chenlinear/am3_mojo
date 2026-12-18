"""Derivation checks of the page of Compton scattering by slow e+-,
tests/literature_checks/slow_compton/README.md, against its sources:
  - Sarkar, Chluba & Lee (2019, arXiv:1905.00868v2, SCL19): the TeX source
    (knowledge/papers/arXiv-1905.00868v2.tar.gz) and the PDF of the same
    version. The module copies the TeX of each equation that it uses (the
    SCL_* constants), and the checks find each copy in the source. The checks
    parse the copies and compare them with the page.
  - Blumenthal & Gould (1970, Rev. Mod. Phys. 42, 237, BG70), a scan without
    TeX (transcribed below): the Thomson limit of the kernel of Jones (1968),
    eqs. 2.43 to 2.45 (p. 243).
The checks take every equation from the page, as the parser reads it, and
evaluate it with sympy or mpmath. They do not read the Mojo code: the
inventory and the page name the functions that use the equations.

Run from the repository root:
  .venv/bin/python tests/literature_checks/common/run.py slow_compton
"""

import functools, math, random, re, struct

import mpmath as mp
import sympy as sp

import latex
from verify import (
    Entry,
    Result,
    derivation,
    exact,
    exact_fails,
    in_pdf,
    in_source,
    numeric,
    rounds_to,
)

PAGE = "slow_compton"
L = latex.page(PAGE)
SCL_TEX = "arXiv-1905.00868v2.tar.gz"
SCL_PDF = "arXiv-1905.00868v2_Sarkar-Chluba-Lee-2019.pdf"
SCL = "TeX " + SCL_TEX + ", PDF " + SCL_PDF
BG_FILE = "blumenthal1970.pdf"
# The first page of the scan is p. 237 of the journal.
BG_FIRST = 237
BG = "scan " + BG_FILE

# common/inventory.py reads the equations of this module from this list.
INVENTORY = [
    Entry(
        "sc.kin",
        r"\frac{dn_0}{d\tau} = \int\left[\frac{\omega^2}{\omega_0^2}"
        r"P(\omega \to \omega_0)n(1 + n_0)",
        "transcribed",
        "SCL19, eq. 2: the kinetic equation of isotropic photons in the "
        "Thomson optical depth",
        SCL,
        file=PAGE,
    ),
    Entry(
        "sc.number",
        r"\frac{dN_0}{d\tau} = \int P(\omega \to \omega_0)N\thinspace d\omega"
        r" - \Sigma_0 N_0",
        "derived",
        "sc.kin without the induced scattering, for the photons per unit "
        "energy; Sigma_0 is SCL19's zeroth moment (eq. 6)",
        SCL,
        file=PAGE,
    ),
    Entry(
        "sc.conserve",
        r"\int\frac{dN_0}{d\tau}\thinspace d\omega_0 = 0",
        "derived",
        "sc.number: the photon number, as SCL19 state after eq. 2 "
        "(slow_compton.mojo slow_row: the row's sink is its photons)",
        SCL,
        file=PAGE,
    ),
    Entry(
        "sc.omscat",
        r"\omega = \frac{1 - \beta_0\mu_0}{1 - \beta_0\mu}",
        "transcribed",
        "SCL19, eq. 7: the energy of the scattered photon",
        SCL,
        file=PAGE,
    ),
    Entry(
        "sc.p",
        r"p = \sqrt{p_0^2 + 2\gamma_0(\omega_0 - \omega)"
        r" + (\omega_0 - \omega)^2}",
        "transcribed",
        "SCL19, eq. 11b: the momentum of the scattered e+- "
        "(slow_compton.mojo Kernel.at)",
        SCL,
        file=PAGE,
    ),
    Entry(
        "sc.limits",
        r"\omega_\mathrm{min} = \frac{(\gamma_0 - p_0)\omega_0}{\gamma_0 + p_0"
        r" + 2\omega_0}",
        "derived",
        "eq. 7 at the angles of the page; SCL19, eqs. 8, 9a and 9b. The text "
        "of SCL19 misprints the angles of omega_c (slow_compton.mojo "
        "Support)",
        SCL,
        file=PAGE,
    ),
    Entry(
        "sc.zones",
        r"\omega_\mathrm{c} - \omega_0 = \frac{2\omega_0(p_0 - \omega_0)}"
        r"{\gamma_0 - p_0 + 2\omega_0}",
        "derived",
        "sc.limits; SCL19 before eqs. 12 and 13 (slow_compton.mojo "
        "Support.b1, b2)",
        SCL,
        file=PAGE,
    ),
    Entry(
        "sc.P",
        r"P(\omega_0 \to \omega, p_0) = \frac{3}{8\gamma_0 p_0\omega_0^2}"
        r"\thinspace\mathcal{G}(\omega_0^\ast, \omega^\ast, \kappa)",
        "transcribed",
        "SCL19, eqs. 12 and 13, with the table of the zones "
        "(slow_compton.mojo Kernel, Kernel.at)",
        SCL,
        file=PAGE,
    ),
    Entry(
        "sc.bar",
        r"\bar\omega = \left(\frac{\omega\omega_0(\gamma + p)}{\gamma_0 + p_0}"
        r"\right)^{1/2}",
        "transcribed",
        "SCL19, eqs. 11g and 11h, and kappa_1, kappa_2 after eqs. 12 and 13",
        SCL,
        file=PAGE,
    ),
    Entry(
        "sc.SF",
        r"\mathcal{S}(x) = \frac{\sinh^{-1}\sqrt{x}}{\sqrt{x}}",
        "transcribed",
        "SCL19, eqs. 11e and 11f (slow_compton.mojo scl_SF)",
        SCL,
        file=PAGE,
    ),
    Entry(
        "sc.lambda",
        r"\lambda_+ = p_0^2 + 2\gamma_0\omega_0 + \omega_0^2",
        "transcribed",
        "SCL19, eqs. 11c and 11d, and the arguments of S and F in eq. 11a "
        "(slow_compton.mojo Kernel)",
        SCL,
        file=PAGE,
    ),
    Entry(
        "sc.G",
        r"\mathcal{G}(\omega_0^\ast, \omega^\ast, \kappa) = \kappa\left[2"
        r" + (\omega^\ast - \omega_0^\ast)^2",
        "transcribed",
        "SCL19, eq. 11a",
        SCL,
        file=PAGE,
    ),
    Entry(
        "sc.Gcode",
        r"\mathcal{G} = \kappa\left[2 + d^2(1 + \omega\omega_0)",
        "rearranged",
        "sc.G with F(x) = x F^(x) (slow_compton.mojo _G)",
        SCL,
        file=PAGE,
    ),
    Entry(
        "sc.sr",
        r"\bar\omega = sr",
        "derived",
        "sc.bar (slow_compton.mojo Kernel.at)",
        file=PAGE,
    ),
    Entry(
        "sc.kappa1",
        r"\kappa_1 = \frac{(\gamma_0 + p_0 + 2\omega_0)(\omega - "
        r"\omega_\mathrm{min})}{p_0 + \omega_0 + \omega + p}",
        "derived",
        "sc.bar with sc.p and sc.limits: kappa_1 without the difference of "
        "large numbers (slow_compton.mojo Kernel.at, k1)",
        file=PAGE,
    ),
    Entry(
        "sc.series",
        r"\mathcal{S}(x) = \sum_{n=0}^{\infty}\frac{(-1)^n b_n}{2n + 1}x^n",
        "derived",
        "the Taylor series of sc.SF; SCL19, eqs. 11i and 11j "
        "(slow_compton.mojo S_SERIES, F_SERIES, scl_SF)",
        SCL,
        file=PAGE,
    ),
    Entry(
        "sc.rest",
        r"P(\omega_0 \to \omega, 0) = \frac{3}{8\omega_0^2}\left[2",
        "derived",
        "the limit p_0 -> 0 of zone II; SCL19, eq. 15; the Klein-Nishina "
        "cross section of the target gas page (target_gas.mojo "
        "TargetGas.Calc_Compton_at_rest)",
        SCL,
        file=PAGE,
    ),
    Entry(
        "sc.sigma0",
        r"\Sigma_0 = \frac{3}{8\gamma_0\omega_0}\left[",
        "transcribed",
        "SCL19, eq. 23, and the integral of the kernel of the page",
        SCL,
        file=PAGE,
    ),
    Entry(
        "sc.sigma0nr",
        r"\Sigma_0 = 1 - 2\omega_0 + \frac{26}{5}\omega_0^2",
        "transcribed",
        "SCL19, eq. 24, the series of eq. 23",
        SCL,
        file=PAGE,
    ),
    Entry(
        "sc.doppler",
        r"P_\mathrm{D}(\omega_0 \to \omega) = \frac{3}{8\omega_0}\left(",
        "transcribed",
        "SCL19, eq. 18, the Doppler kernel, and its integral, eq. 19 "
        "(slow_compton.mojo Kernel)",
        SCL,
        file=PAGE,
    ),
    Entry(
        "sc.doppler_code",
        r"P_\mathrm{D} = \frac{3}{8\omega_0}\left((1 + t)",
        "rearranged",
        "sc.doppler with t_m = (gamma_0 + p_0)^2 (slow_compton.mojo Kernel: "
        "pre, ln_tm, dA to dD, Kernel.at)",
        SCL,
        file=PAGE,
    ),
    Entry(
        "sc.doppler_limit",
        r"P = P_\mathrm{D}\quad\text{for}\quad\gamma_0\omega_0 \lt 4 "
        r"\times 10^{-8}",
        "model",
        "the switch to sc.doppler (slow_compton.mojo DOPPLER_LIMIT)",
        file=PAGE,
    ),
    Entry(
        "sc.jones",
        r"P_\mathrm{J}(\omega_0 \to \omega) = \frac{3}{4\gamma_0^2\omega_0}",
        "rearranged",
        "BG70, eqs. 2.43 to 2.45, in the units of the page "
        "(inverse_compton.mojo Comp.s_diff_th, ICColumn)",
        BG,
        file=PAGE,
    ),
    Entry(
        "sc.jones_int",
        r"\int_{\omega_0}^{4\gamma_0^2\omega_0}P_\mathrm{J}\thinspace d\omega"
        r" = 1 - 3a - 3a^2\ln a + 2a^3",
        "derived",
        "the integral of sc.jones over the photons that gain energy",
        BG,
        file=PAGE,
    ),
    Entry(
        "sc.jones_grid",
        r"\sum_{m \ge 1}3q_m\left(2q_m\ln q_m + 1 + q_m - 2q_m^2\right)\Delta",
        "model",
        "AM3's sum of sc.jones over the photon grid points above omega_0 "
        "(inverse_compton.mojo ICColumn.point)",
        file=PAGE,
    ),
    Entry(
        "sc.share",
        r"\int\left(1 - \frac{\omega - \omega_k}{\omega_{k+1} - \omega_k}"
        r"\right)P\thinspace d\omega",
        "derived",
        "the linear shares of a piece of a row (slow_compton.mojo slow_row, "
        "_cuts, _shares), and the Float32 tables of a step "
        "(SlowCompton._store_photons, _store_moves)",
        file=PAGE,
    ),
    Entry(
        "sc.edge",
        r"\omega = \omega_\mathrm{e} \pm v^2",
        "model",
        "the nodes of the pieces near the edges (slow_compton.mojo _piece, "
        "_moments)",
        file=PAGE,
    ),
    Entry(
        "sc.cool",
        r"\frac{d\ln\gamma}{dt} = \frac{r_\uparrow(\gamma_{j+1} - \gamma_j)"
        r" - r_\downarrow(\gamma_j - \gamma_{j-1})}{\gamma_j}",
        "model",
        "the net move of an e+- bin as its cooling (slow_compton.mojo "
        "SlowCompton.leptons, A_cool)",
        file=PAGE,
    ),
    Entry(
        "sc.split",
        r"D_j = \frac{R_jL_j}{a_j + R_j + \vert A_j\vert/(1 - e^{-\Delta})}",
        "model",
        "the part of the moves in the loss of a bin in a step, by the split of "
        "the loss in the ratio of the rates, with the bound of its rounding "
        "and the local estimate (cold_pairs.mojo LossSplit, "
        "cooled_below_grid)",
        file=PAGE,
    ),
    Entry(
        "sc.held",
        r"I_j = \delta t\left(n_{0,j}\phi_1 + (n_{1,j} - n_{0,j}e^{-x})"
        r"\frac{\phi_2}{\phi_1} + g\delta t\left(\phi_3 - "
        r"\frac{\phi_2^2}{\phi_1}\right)\right)",
        "derived",
        "the integral of the density of a bin over the step, for an inflow "
        "that changes linearly in the step: the shares of the moves of the "
        "components and the local estimate of the loss (cold_pairs.mojo "
        "LossSplit.integral, ramp, _local; manager.mojo "
        "SimulationManager._held, _moves_by_share)",
        file=PAGE,
    ),
    Entry(
        "sc.moves",
        r"(1 - W)\thinspace z = z_u",
        "derived",
        "the moves of the e+- inside the step: the step is linear in their "
        "source, the e+- that they take out are those that they bring in, and "
        "a column of W that the error of the split breaks takes the bound of "
        "the moves (manager.mojo SimulationManager._evolve_moving, "
        "_solve_moves; linalg.mojo lu_columns_dominant, lu_solve)",
        file=PAGE,
    ),
    Entry(
        "sc.settle",
        r"z_j = c_jR_jn_{0,j}",
        "model",
        "the guess of the moves in a step, with the ratio that the rows of a "
        "sink share, the correction of the bins that they leave, which "
        "keeps the number of the e+-, and the shares of the components "
        "(manager.mojo SimulationManager._evolve_moving, _settle_moves)",
        file=PAGE,
    ),
    Entry(
        "sc.far",
        r"s_q(b) = x_1^{q+1}s_q(b + 1) + n_b",
        "model",
        "the fits of the entries far below a photon in the Klein-Nishina "
        "regime, their running sums in a step and the sinks that hold them "
        "(slow_compton.mojo SlowCompton._fit_far, _fit_bin, _far_sums, "
        "_far_sinks, photons_part, _moves_of)",
        file=PAGE,
    ),
]
ALSO = {
    "sc.moves": (
        r"n_1 = u + \sum_jz_jv_j",
        r"W_{jk} = \frac{D_j(v_k)}{\delta t}",
        r"z_{u,j} = \frac{D_j(u)}{\delta t}",
    ),
    "sc.settle": (r"d_j = (D_j - z_j\delta t)(1 - b_j)",),
    "sc.number": (r"\Sigma_0 = \int P(\omega_0 \to \omega)\thinspace d\omega",),
    "sc.limits": (
        r"\omega_\mathrm{c} = \frac{(\gamma_0 + p_0)\omega_0}{\gamma_0 - p_0"
        r" + 2\omega_0}",
    ),
    "sc.bar": (
        r"\bar\omega_0 = \left(\frac{\omega\omega_0(\gamma_0 + p_0)}"
        r"{\gamma + p}\right)^{1/2}",
        r"\kappa_1 = \frac{p_0 - p + \omega_0 + \omega}{2}",
        r"\kappa_2 = \frac{p - p_0 + \omega + \omega_0}{2}",
    ),
    "sc.SF": (r"\mathcal{F}(x) = \mathcal{S}(x) - \sqrt{1 + x}",),
    "sc.lambda": (
        r"\lambda_- = p_0^2 - 2\gamma_0\omega + \omega^2",
        r"x_+ = \frac{\kappa^2\lambda_+}{(\omega^\ast)^2}",
        r"x_- = \frac{\kappa^2\lambda_-}{(\omega_0^\ast)^2}",
    ),
    "sc.Gcode": (r"d = \frac{\omega^\ast - \omega_0^\ast}{\omega\omega_0}",),
    "sc.sr": (
        r"\bar\omega_0 = s/r",
        r"s = \sqrt{\omega\omega_0}",
        r"r = \sqrt{\frac{\gamma + p}{\gamma_0 + p_0}}",
    ),
    "sc.series": (
        r"\hat{\mathcal{F}}(x) = \sum_{n=0}^{\infty}",
        r"b_n = \frac{(2n)!}{4^n(n!)^2}",
    ),
    "sc.rest": (
        r"y = \frac{\omega}{\omega_0}",
        r"\mu_\mathrm{sc} = 1 - \frac{1}{\omega_0}\left(\frac{1}{y} - 1\right)",
    ),
    "sc.sigma0": (
        r"\alpha_\pm = 1 + 2(\gamma_0 \pm p_0)\omega_0",
        r"\eta = \alpha_+\alpha_-",
    ),
    "sc.jones": (r"q = \frac{\omega}{4\gamma_0^2\omega_0}",),
    "sc.jones_int": (r"a = \frac{1}{4\gamma_0^2}",),
    "sc.jones_grid": (r"q_m = \frac{e^{m\Delta}}{4\gamma_0^2}",),
    "sc.kappa1": (
        r"(p_0 + \omega_0 + \omega)^2 - p^2 = 2(\gamma_0 + p_0 + 2\omega_0)"
        r"(\omega - \omega_\mathrm{min})",
    ),
    "sc.doppler_code": (
        r"d_A = \frac{3 + 2p_0^2}{2p_0^6}",
        r"d_B = \frac{3 + 3p_0^2 + p_0^4}{\gamma_0 p_0^5}",
        r"d_C = \frac{1}{4p_0^6}",
        r"d_D = 10 + 8p_0^2 + 4p_0^4",
    ),
    "sc.edge": (r"d\omega = 2v\thinspace dv",),
}

# ---------------------------------------------- the transcriptions of SCL19
# The TeX of the equations, as the source prints them. The search for a copy
# in the source leaves out the white space.
# Eq. 2 and the sentence after it.
SCL_KIN = (
    r"\int \Bigg[\frac{\omega^2}{\omega_0^2} P(\omega \rightarrow \omega_0) "
    r"\,n(1+n_0) - P(\omega_0 \rightarrow \omega) \,n_0(1+n) \Bigg]\,"
    r"\text{d}\omega"
    "\n"
    r"\label{eq:kin_eq2}"
)
SCL_TAU = r"with Thomson scattering optical depth, $\tau = \int cN_{\rm e}\sigma_{\rm T}\text{d}t$."
SCL_NUMBER = (
    r"The factor $\omega^2/\omega_0^2$ ensures photon number conservation"
)
# Eq. 7, and the energy of the scattered e+- after it.
SCL_OMSCAT = (
    r"\omega = \frac{1-\beta_0\mu_0}{1-\beta_0\mu}\frac{\omega_0}"
    r"{1+\frac{\omega_0}{\gamma_0}\frac{1-\mu_{\rm sc}}{1-\beta_0\mu}}."
    r"\label{omscat}"
)
SCL_GAMMA = r"$\gamma=\gamma_0+\omega_0-\omega$ for the scattered electron"
# Eqs. 8, 9a and 9b, with the angles that the text gives for them. The angles
# of omega_c are a misprint (the page).
SCL_MIN_ANGLES = (
    r"the incident photon and electron travel in the same direction "
    r"($\mu_0=1$) and the photon is then back-scattered "
    r"($\mu=\mu_{\rm sc}=-1$)"
)
SCL_MIN = (
    r"\label{ommin}\omega_{\rm{min}}&=  \frac{(\gamma_0-p_0)\,\omega_0}"
    r"{\gamma_0+p_0+2\,\omega_0}."
)
SCL_T = r"one maximally obtains $\omega_{\rm max}\equiv\omega_{\rm t}=\gamma_0+\omega_0-1$"
SCL_MAX = (
    r"\gamma_0+\omega_0-1 &\text{for}\; \omega_0 > \frac{1}{2}(1+p_0-\gamma_0)"
)
SCL_MAX_C = (
    r"\omega_{\rm c} &\text{for}\; \omega_0 \leq "
    r"\frac{1}{2}(1+p_0-\gamma_0)"
)
SCL_C = (
    r"\label{omcrit}\omega_{\rm c}&=\frac{(\gamma_0+p_0)\,\omega_0}"
    r"{\gamma_0-p_0+2\,\omega_0}."
)
SCL_C_ANGLES = (
    r"the incident electron and photon experience a head-on collision "
    r"($\mu_0=-1$) with full back-scattering ($\mu=\mu_{\rm sc}=1$)"
)
SCL_C_T = (
    r"For $\omega_0=\frac{1}{2}(1+p_0-\gamma_0)<1/2$, one finds "
    r"$\omega_{\rm t}=\omega_0+\gamma_0-1 \equiv  \omega_{\rm c}$."
)
SCL_CUSPS = (
    r"Thus, the only singular points (i.e., cusps and corners) are present at "
    r"$\omega=\omega_{\rm c}$ and $\omega=\omega_0$."
)
SCL_ORDER = r"Assuming $\omega_{\rm c}\leq\omega_0$ (or $p_0\leq\omega_0$)"
SCL_ORDER_13 = r"Assuming $\omega_{\rm c}>\omega_0$ (or $p_0>\omega_0$)"
# Eq. 10.
SCL_ZONES = (
    r"\omega_{\rm min}&\leq \omega<\omega_{\rm I}",
    r"\omega_{\rm I}&\leq \omega < \omega_{\rm II}",
    r"\omega_{\rm II}&\leq \omega \leq \omega_{\rm max}",
)
# Eq. 11a, in its three lines.
SCL_G_HEAD = (
    r"\label{eq:kernel_main}\mathcal{G}(\omega^*_0, \omega^*, \kappa) &="
    r"\kappa\left\{"
)
SCL_G = (
    r"2+(\omega^* -\omega^*_0)^2 \frac{(1+\omega \omega_0)}{\omega^2 \omega_0^2}",
    r"\,+ 2 \!\left[\frac{1}{\omega^*} \mathcal{S}\left(\frac{\kappa^2 "
    r"\lambda_+}{{\omega^*}^2}\right) -\frac{1}{\omega^*_0}\mathcal{S}\left("
    r"\frac{\kappa^2 \lambda_-}{{\omega^*_0}^2}\right)\right]",
    r"\, +(1+\omega \omega_0) \!\left[ \frac{1}{\omega^* \lambda_+}\mathcal{F}"
    r"\!\left(\frac{\kappa^2 \lambda_+}{{\omega^*}^2}\right) - \frac{1}"
    r"{\omega^*_0 \lambda_-}\mathcal{F}\!\left(\frac{\kappa^2 \lambda_-}"
    r"{{\omega^*_0}^2}\right)\right]\Bigg\}",
)
# The arguments of S and F in eq. 11a.
SCL_XP = r"\frac{\kappa^2 \lambda_+}{{\omega^*}^2}"
SCL_XM = r"\frac{\kappa^2 \lambda_-}{{\omega^*_0}^2}"
# Eqs. 11b to 11f, and the sentence after them.
SCL_P = r"p &= \sqrt{p_0^2 + 2\gamma_0(\omega_0-\omega) + (\omega_0-\omega)^2}"
SCL_LP = r"& = p_0^2 +2\gamma_0\omega_0 + \omega_0^2"
SCL_LM = r"& = p_0^2 -2\gamma_0\omega + \omega^2"
SCL_S = (
    r"\mathcal{S}(x)"
    "\n"
    r"&=\frac{\sinh^{-1}\!\!\sqrt{x}}{\sqrt{x}}\equiv\frac{\sin^{-1}\!\!"
    r"\sqrt{-x}}{\sqrt{-x}},"
)
SCL_F = r"\mathcal{F}(x) &= \mathcal{S}(x) - \sqrt{1+x},"
SCL_POLE = (
    r"It is also worth noting that $\lambda_{+}>0$ for all energies, while "
    r"$\lambda_{-}$ vanishes if $\omega=\gamma_0\pm1$, however, without "
    r"causing a real pole"
)
# Eqs. 11g and 11h. A commented line stands between the two parts of eq. 11h.
SCL_BAR = r"\bar{\omega}&=\sqrt{\frac{\omega\omega_0(\gamma+p)}{\gamma_0+p_0}},"
SCL_BAR0 = (
    r"\bar{\omega}_0=\sqrt{\frac{\omega\omega_0(\gamma_0+p_0)}{\gamma+p}},"
)
SCL_IDENTITY = (
    r"which satisfy the useful identity "
    r"$\bar{\omega}\bar{\omega}_0=\omega\omega_0$"
)
SCL_LAMBDA = (
    r"&\Lambda(\omega_0, \omega, p_0, p)",
    r"=\frac{p_0-p+\omega_0+\omega}{2}.",
)
SCL_K1 = r"where $\kappa_1=\Lambda(\omega_0, \omega, p_0, p)$."
SCL_K2 = r"where $\kappa_2=\Lambda(\omega, \omega_0, p, p_0)$."
# Eqs. 11i and 11j.
SCL_SLOW = r"\mathcal{S}_{\rm low}(x) &\approx 1- \frac{x}{6} + \frac{3x^2}{40} - \frac{5x^3}{112},"
SCL_FLOW = r"\mathcal{F}_{\rm low}(x) &\approx  -\frac{2x}{3} + \frac{x^2}{5} - \frac{3x^3}{28},"
# Eqs. 12 and 13: the blocks after their labels hold the arguments of G in
# the order of the zones.
SCL_PRE = r"&=\frac{3}{8\gamma_0 p_0\omega_0^2}\, \mathcal{G}\left("
SCL_ZONE_LABELS = {12: r"\label{eq:P_ww0<1}", 13: r"\label{eq:P_ww0>1}"}
# Eq. 15 and the definition after it.
SCL_GREC = (
    r"p_0\left\{2+(\omega -\omega_0)^2\frac{(1+\omega \omega_0)}"
    r"{\omega^2\omega_0^2}+ 2\!\left[\frac{1}{\omega_0} -\frac{1}{\omega}"
    r"\right]\right\}"
)
SCL_PREC = (
    r"\frac{3}{8 \omega_0^2}\,\left\{1+\frac{\Delta_1^2}{1+\Delta_1}+\left["
    r"1-\frac{\Delta_1}{\omega_0}\right]^2\right\}"
)
SCL_DELTA1 = r"with $\Delta_1=(\nu_0-\nu)/\nu$."
# Eq. 18, the sentence after it, and eq. 19.
SCL_DOPPLER = (
    r"P_{\rm D}(\omega_0, \omega)"
    "\n"
    r"& =\frac{3}{8 \omega_0}\Bigg\{"
    "\n"
    r"\frac{(1+t)}{p_0^5}\left[\frac{3+2p_0^2}{2p_0}\left(\left|\ln t \right|"
    r"-\ln t_{\rm m}\right)\!+\!\frac{3+3p_0^2+p_0^4}{\gamma_0}\right]"
    "\n"
    r"\nonumber\\"
    "\n"
    r"&\qquad\quad-\frac{|1-t|}{4p_0^6 t}\left[1+(10+8p_0^2+4p_0^4) t + t^2"
    r"\right]"
    "\n"
    r"\Bigg\}"
)
SCL_DOPPLER_T = (
    r"with $t=\omega/\omega_0$ and $t_{\rm m}=(\gamma_0+p_0)/(\gamma_0-p_0)"
    r"=(1+\beta_0)/(1-\beta_0)$. The kernel is valid for $1/t_{\rm m}<t<"
    r"t_{\rm m}$. We will see below that this approximation works very well "
    r"as long as $\gamma_0\omega_0\ll 1$."
)
SCL_DOPPLER_LEFT = (
    r"For higher electron energies, Klein-Nishina corrections and recoil "
    r"start to become important but have been neglected in the derivation "
    r"of Eq.~\eqref{eq:P_Doppler}."
)
SCL_DOP = r"\Sigma_0^{\rm Dop} = 1"
# Eq. 23, its definitions and the sentence after it.
SCL_SIGMA_HEAD = r"\label{eq:mom0_exact}\Sigma_0(\omega_0, p_0) &="
SCL_SIGMA = (
    r"\frac{3}{8 \gamma_0 \omega_0}\left\{\frac{4\gamma_0 +9 \omega_0+ "
    r"2\gamma_0 \omega_0^2}{4 p_0 \omega_0^2}\,\ln\left(\frac{\alpha_+}"
    r"{\alpha_-}\right)",
    r"-\frac{1}{2}\left\{1+\frac{1}{\lambda}-\left[1-\frac{2}{\omega_0^2}"
    r"\right]\ln \lambda\right\}+\frac{\mathcal{F}(\omega_0,p_0)}"
    r"{p_0 \omega_0}\right\}.",
)
SCL_DILOG = (
    r"$\mathcal{F}(\omega_0,p_0) = \operatorname{Re}{\left[{\rm Li}_2"
    r"(1-\alpha_+)-{\rm Li}_2(1-\alpha_-)\right]}$"
)
SCL_ALPHA = r"$\alpha_{\pm}=1+2(\gamma_0\pm p_0) \omega_0$"
SCL_ETA = r"$\lambda=\alpha_{+}\alpha_{-}=1+4 (\gamma_0+\omega_0) \omega_0$"
SCL_KN = (
    r"It is straightforward to show that for resting electrons, "
    r"Eq.~\eqref{eq:mom0_exact} reduces to the Klein-Nishina cross section"
)
# Eq. 24.
SCL_NR = (
    r"= 1 - 2\omega_0 + \frac{26}{5} \omega_0^2 - \frac{133}{10} \omega_0^3"
    r" + \frac{1144}{35}\omega_0^4-\frac{544}{7} \omega_0^5",
    r"-\left(\frac{5}{3}- \frac{52}{5}\omega_0+\frac{931}{20}\omega_0^2"
    r"\right) \omega_0 p_0^2",
    r"+\frac{7}{12} \omega_0 p_0^4",
)
SCL_NR_REST = r"+\mathcal{O}(\omega^2_0 p_0^4)."

# ---------------------------------------------- the transcription of BG70
# Blumenthal & Gould 1970 (a scan), Sec. 2.6, p. 243. In the Thomson limit, a
# photon of the energy eps of an isotropic gas of the density n(eps) d eps
# scatters off an electron of the Lorentz factor gamma to the energy eps_1.
# Eq. 2.43 scales eps_1 to its largest value: E_1 = eps_1/(4 gamma^2 eps).
# Eq. 2.44: dN_{gamma,eps}/(dt dE_1) = 8 pi r_0^2 c n(eps) d eps f(E_1).
# Eq. 2.45: f(E_1) = 2 E_1 ln E_1 + E_1 + 1 - 2 E_1^2, and the moments that
# follow it: the integral of f over E_1 from 0 to 1 is 1/3.
# The text of the scan garbles these formulas. The checks read the numbers of
# the equations and the sentences around them.
BG_WORDS = (
    "where the distribution function is",
    "This distribution is plotted in Fig. 3; it has no peak",
    "FIG. 3. Scattered photon distribution function in the Thomson limit.",
)
BG_JONES = (
    "Here we shall merely quote the result, first obtained by Jones (J68)."
)
BG_GAMMA = "the only assumption or restriction made in its derivation is that"
BG_PAGE = 243
E1, eps, gam_bg, r0, c_bg = sp.symbols(
    "E_1 epsilon gamma_BG r_0 c", positive=True
)
BG_F = 2 * E1 * sp.log(E1) + E1 + 1 - 2 * E1**2
BG_E1 = sp.Symbol("epsilon_1", positive=True) / (4 * gam_bg**2 * eps)
BG_RATE = 8 * sp.pi * r0**2 * c_bg * BG_F
BG_SIGMA_T = sp.Rational(8, 3) * sp.pi * r0**2

# ------------------------------------------------------------- the symbols
w, w0, g0, p0 = sp.symbols("omega omega_0 gamma_0 p_0", positive=True)
gam, p = sp.symbols("gamma p", positive=True)
A0, A, K = sp.symbols("A_0 A kappa", positive=True)
LP, LM = sp.symbols("lambda_p lambda_m", real=True)
X = sp.Symbol("x", real=True)
SF_S, SF_F, SF_FH = (
    sp.Function("SCL_S"),
    sp.Function("SCL_F"),
    sp.Function("SCL_Fhat"),
)
T_D, TM_D = sp.symbols("t t_m", positive=True)
DOP_TOKENS = {r"t_\mathrm{m}": TM_D, r"t_{\rm m}": TM_D, "t": T_D}
ABS = {r"\mathrm{abs}": sp.Abs}
# With gamma_0 + p_0 = u, gamma_0^2 - p_0^2 = 1 holds, and t_m = u^2 has no
# root.
U_SHELL = sp.Symbol("u", positive=True)
ON_SHELL = {g0: (U_SHELL + 1 / U_SHELL) / 2, p0: (U_SHELL - 1 / U_SHELL) / 2}
BASE = {
    r"\omega_0": w0,
    r"\omega": w,
    r"\gamma_0": g0,
    "p_0": p0,
    r"\gamma": gam,
    "p": p,
}
TEX_BASE = BASE | {r"\omega^*_0": A0, r"\omega^*": A, r"\kappa": K}


def rhs(tex):
    return latex.sides(tex)[1]


def parse(tex, extra=None, funcs=None, sign=None):
    return L.to_sympy(tex, BASE | (extra or {}), funcs, sign)


def tex_clean(tex):
    """The parser does not read labels, alignment marks, \\{ \\} and
    \\left. \\right."""
    tex = re.sub(r"\\label\{[^}]*\}", "", tex)
    tex = tex.replace(r"\left\{", "(").replace(r"\right\}", ")")
    tex = tex.replace(r"\Bigg\}", ")").replace(r"\Bigg\{", "(")
    tex = tex.replace(r"\left.", "").replace(r"\right.", "")
    return tex.replace("&", "").strip()


def tex_rhs(tex):
    return tex_clean(tex).split("=", 1)[1].strip().rstrip(",.")


def squeeze(tex):
    return re.sub(r"\s+", "", tex)


def unbar(tex):
    """The parser reads an absolute value as a call \\mathrm{abs}(a), with
    ABS."""
    tex = tex.replace(r"\left|", "|").replace(r"\right|", "|")
    return re.sub(
        r"\|([^|]*)\|", r"\\mathrm{abs}(\1)", tex.replace(r"\vert", "|")
    )


def branch(expr, t_value):
    return expr.replace(sp.Abs, lambda a: a if a.subs(T_D, t_value) > 0 else -a)


def mpq(r):
    """The conversion to mpmath does not round the number through a float."""
    r = sp.Rational(r)
    return mp.mpf(r.p) / r.q


def found(what, name, *snippets):
    return in_source(what, name, *snippets)


def scl_pdf(what, page, *snippets):
    return in_pdf(what, SCL_PDF, page, *snippets)


def page_number(pattern):
    hits = re.findall(pattern, L.text())
    if len(hits) != 1:
        raise LookupError(f"{len(hits)} matches of {pattern} in the page")
    return hits[0]


def near(value, text):
    return rounds_to(sp.Rational(mp.nstr(value, 15)), text)


@functools.cache
def grid_step():
    return sp.Rational(L.inline(r"\Delta = 0.1").split("=")[1].strip())


@functools.cache
def slow_bins():
    first = page_number(
        r"for the \$\\mathrm\{e\}\^\\pm\$ bins from (\d+) up to the bin below "
        r"\$j_s\$\."
    )
    return range(int(first), int(page_number(r"\$j_s = (\d+)\$")))


# --------------------------------------------------------- the page's parts
@functools.cache
def readme_p0():
    return parse(rhs(L.inline(r"p_0 = (\gamma_0^2 - 1)^{1/2}")))


@functools.cache
def readme_gamma():
    return parse(rhs(L.inline(r"\gamma = \gamma_0 + \omega_0 - \omega")))


@functools.cache
def readme_p():
    eq = L.display(r"p = \sqrt{p_0^2 + 2\gamma_0(\omega_0 - \omega)")
    return parse(rhs(eq))


@functools.cache
def readme_limits():
    eq = L.display(r"\omega_\mathrm{min} = \frac{(\gamma_0 - p_0)\omega_0}")
    lo = parse(rhs(L.part(eq, r"\omega_\mathrm{min} =")))
    wc = parse(rhs(L.part(eq, r"\omega_\mathrm{c} =")))
    wt = parse(rhs(L.inline(r"\omega_\mathrm{t} = \gamma_0 + \omega_0 - 1")))
    above = L.inline(r"\omega_0 \gt (1 + p_0 - \gamma_0)/2").split(r"\gt")[1]
    return lo, wc, wt, parse(above)


@functools.cache
def readme_bar():
    eq = L.display(r"\bar\omega = \left(\frac{\omega\omega_0(\gamma + p)}")
    return {
        name: parse(rhs(L.part(eq, start)))
        for name, start in (
            ("bar", r"\bar\omega ="),
            ("bar0", r"\bar\omega_0 ="),
            ("k1", r"\kappa_1 ="),
            ("k2", r"\kappa_2 ="),
        )
    }


@functools.cache
def readme_lambda():
    eq = L.display(r"\lambda_+ = p_0^2 + 2\gamma_0\omega_0 + \omega_0^2")
    star = {
        r"\omega_0^\ast": A0,
        r"\omega^\ast": A,
        r"\kappa": K,
        r"\lambda_+": LP,
        r"\lambda_-": LM,
    }
    return (
        parse(rhs(L.part(eq, r"\lambda_+ ="))),
        parse(rhs(L.part(eq, r"\lambda_- ="))),
        parse(rhs(L.part(eq, "x_+ =")), star),
        parse(rhs(L.part(eq, "x_- =")), star),
    )


def star_tokens():
    xp, xm = readme_lambda()[2:]
    return {
        r"\omega_0^\ast": A0,
        r"\omega^\ast": A,
        r"\kappa": K,
        r"\lambda_+": LP,
        r"\lambda_-": LM,
        "x_+": xp,
        "x_-": xm,
    }


@functools.cache
def readme_G(fhat=False):
    eq = L.display(r"\mathcal{G}(\omega_0^\ast, \omega^\ast, \kappa) = ")
    f = (lambda a: a * SF_FH(a)) if fhat else SF_F
    return parse(
        rhs(eq), star_tokens(), {r"\mathcal{S}": SF_S, r"\mathcal{F}": f}
    )


@functools.cache
def readme_Gcode():
    eq = L.display(r"\mathcal{G} = \kappa\left[2 + d^2(1 + \omega\omega_0)")
    d = parse(rhs(L.part(eq, "d =")), star_tokens())
    return parse(
        rhs(L.part(eq, r"\mathcal{G} =")),
        star_tokens() | {"d": d},
        {r"\mathcal{S}": SF_S, r"\hat{\mathcal{F}}": SF_FH},
    )


@functools.cache
def readme_pre():
    eq = L.display(r"P(\omega_0 \to \omega, p_0) = \frac{3}")
    front, back = rhs(eq).split(r"\thinspace")
    if back.strip(" .") != r"\mathcal{G}(\omega_0^\ast, \omega^\ast, \kappa)":
        raise LookupError(f"not the function G: {back}")
    return parse(front)


def table_cell(cell):
    cell = cell.strip().strip("$")
    if not (cell.startswith(r"\mathcal{G}(") and cell.endswith(")")):
        raise LookupError(f"not G(...): {cell}")
    return [
        a.strip() for a in latex.split_top(cell[len(r"\mathcal{G}(") : -1], ",")
    ]


@functools.cache
def readme_table():
    rows = L.table(r"| Zone | $\omega_\mathrm{c} \le \omega_0$ (eq. 12) |")
    out = {}
    for zone, c12, c13 in rows:
        out[(zone, 12)] = table_cell(c12)
        out[(zone, 13)] = table_cell(c13)
    return out


def zone_tokens():
    bar = readme_bar()
    return {
        r"\bar\omega_0": bar["bar0"],
        r"\bar\omega": bar["bar"],
        r"\kappa_1": bar["k1"],
        r"\kappa_2": bar["k2"],
    }


@functools.cache
def readme_zone_args():
    return {
        key: tuple(parse(a, zone_tokens()) for a in args)
        for key, args in readme_table().items()
    }


@functools.cache
def readme_zones():
    lp, lm = readme_lambda()[:2]
    sub = {gam: readme_gamma(), p: readme_p()}
    G = readme_G()
    out = {}
    for key, (a0, a, k) in readme_zone_args().items():
        args = {A0: a0.subs(sub), A: a.subs(sub), K: k.subs(sub)}
        out[key] = readme_pre() * G.xreplace(args).xreplace({LP: lp, LM: lm})
    return out


@functools.cache
def readme_SF_numeric():
    """F of the page (eq. 11f) cancels at small x, so it takes more digits
    there."""
    eq = L.display(r"\mathcal{S}(x) = \frac{\sinh^{-1}\sqrt{x}}{\sqrt{x}}")
    s = L.to_sympy(latex.sides(L.part(eq, r"\mathcal{S}(x) ="))[1], {"x": X})
    f = L.to_sympy(
        rhs(L.part(eq, r"\mathcal{F}(x) =")),
        {"x": X},
        {r"\mathcal{S}": lambda a: s.subs(X, a)},
    )
    s_num = sp.lambdify(X, s, "mpmath")
    f_num = sp.lambdify(X, f, "mpmath")

    def S(x):
        return mp.mpf(1) if x == 0 else mp.re(s_num(mp.mpf(x)))

    def F(x):
        if x == 0:
            return mp.mpf(0)
        with mp.extradps(10 + max(0, int(-mp.log10(abs(x))))):
            return +mp.re(f_num(mp.mpf(x)))

    return S, F


@functools.cache
def readme_kernel_numeric():
    S, F = readme_SF_numeric()
    mods = [{"SCL_S": S, "SCL_F": F}, "mpmath"]
    zones = {
        key: sp.lambdify((w, w0, g0, p0), e, mods)
        for key, e in readme_zones().items()
    }
    lims = [sp.lambdify((w0, g0, p0), e, "mpmath") for e in readme_limits()]
    p0_of = sp.lambdify(g0, readme_p0(), "mpmath")
    return zones, lims, p0_of


def readme_kernel(w0v, g0v):
    """The zones follow the text of the page."""
    zones, (lo, wc, wt, above), p0_of = readme_kernel_numeric()
    w0v, g0v = mp.mpf(w0v), mp.mpf(g0v)
    p0v = p0_of(g0v)
    lo_v, wc_v = lo(w0v, g0v, p0v), wc(w0v, g0v, p0v)
    hi_v = wt(w0v, g0v, p0v) if w0v > above(w0v, g0v, p0v) else wc_v
    b1, b2 = min(wc_v, w0v), max(wc_v, w0v)
    col = 12 if wc_v <= w0v else 13

    def P(wv):
        if not lo_v <= wv <= hi_v:
            return mp.mpf(0)
        zone = "I" if wv < b1 else "II" if wv < b2 else "III"
        return zones[(zone, col)](wv, w0v, g0v, p0v)

    return P, (lo_v, b1, b2, hi_v)


@functools.cache
def readme_doppler():
    eq = L.display(
        r"P_\mathrm{D}(\omega_0 \to \omega) = \frac{3}{8\omega_0}\left("
    )
    tm = parse(
        rhs(L.inline(r"t_\mathrm{m} = (\gamma_0 + p_0)/(\gamma_0 - p_0)"))
    )
    return parse(unbar(rhs(eq)), DOP_TOKENS, ABS), tm


def tex_doppler():
    tex = SCL_DOPPLER.replace(r"\nonumber", "").replace("\\\\", "")
    return parse(unbar(tex_rhs(tex)), DOP_TOKENS, ABS)


@functools.cache
def doppler_numeric():
    """The edges of P_D are those that Kernel holds: the ends and the cusp
    at omega_0."""
    PD, tm = readme_doppler()
    args = (T_D, TM_D, p0, g0, w0)
    sides = [
        sp.lambdify(args, branch(PD, tv), "mpmath")
        for tv in (sp.Rational(1, 2), 2)
    ]
    tm_of = sp.lambdify((g0, p0), tm, "mpmath")
    p0_of = sp.lambdify(g0, readme_p0(), "mpmath")

    def kernel(w0v, g0v):
        w0v, g0v = mp.mpf(w0v), mp.mpf(g0v)
        p0v = p0_of(g0v)
        tmv = tm_of(g0v, p0v)
        lo_v, hi_v = w0v / tmv, w0v * tmv

        def P(wv):
            if not lo_v <= wv <= hi_v:
                return mp.mpf(0)
            t = wv / w0v
            return sides[t > 1](t, tmv, p0v, g0v, w0v)

        return P, (lo_v, w0v, w0v, hi_v)

    return kernel


def doppler_error(w0f, g0f, npts):
    with mp.workdps(max(ERR_DPS, kernel_dps(w0f) + 10)):
        w0v, g0v = mp.mpf(w0f), mp.mpf(g0f)
        P, (lo, _, _, hi) = readme_kernel(w0v, g0v)
        Pd, (_, _, _, top) = doppler_numeric()(w0v, g0v)
        tm = top / w0v
        pts = [w0v * tm ** (mp.mpf(2 * i) / npts - 1) for i in range(1, npts)]
        pts += [lo * (1 + mp.mpf(10) ** -e) for e in range(2, 12)]
        pts += [hi * (1 - mp.mpf(10) ** -e) for e in range(2, 12)]
        exact_v = [P(x) for x in pts]
        dop = [abs(Pd(x) - e) for x, e in zip(pts, exact_v)]
        i = max(range(len(pts)), key=dop.__getitem__)
        return dop[i] / max(exact_v), mp.log(pts[i] / w0v) / mp.log(tm)


def largest_term(w0f, g0f, npts):
    """The points are even in ln omega. The terms of G and the kernel are
    largest near omega_0, at the low end of a wide support."""
    S, F = readme_SF_numeric()
    terms = [
        sp.lambdify(
            (A0, A, K, w0, w, LP, LM),
            K * term,
            [{"SCL_S": S, "SCL_F": F}, "mpmath"],
        )
        for term in sp.Add.make_args(sp.expand(readme_G() / K, deep=False))
    ]
    names = (w, w0, g0, p0)
    sub = {gam: readme_gamma(), p: readme_p()}
    args = {
        key: [sp.lambdify(names, a.subs(sub), "mpmath") for a in zone]
        for key, zone in readme_zone_args().items()
    }
    lam = [sp.lambdify(names, e, "mpmath") for e in readme_lambda()[:2]]
    pre = sp.lambdify(names, readme_pre(), "mpmath")
    with mp.workdps(max(ERR_DPS, kernel_dps(w0f) + 10)):
        w0v, g0v = mp.mpf(w0f), mp.mpf(g0f)
        p0v = readme_kernel_numeric()[2](g0v)
        P, (lo, b1, b2, hi) = readme_kernel(w0v, g0v)
        peak = worst = mp.mpf(0)
        for i in range(1, npts):
            wv = lo * (hi / lo) ** (mp.mpf(i) / npts)
            peak = max(peak, P(wv))
            at = (wv, w0v, g0v, p0v)
            # omega_0 is below p_0 here, so the zones are those of eq. 13.
            zone = "I" if wv < b1 else "II" if wv < b2 else "III"
            point = [f(*at) for f in args[(zone, 13)]]
            point += [w0v, wv] + [f(*at) for f in lam]
            worst = max(worst, *(abs(pre(*at) * f(*point)) for f in terms))
        return worst / peak * w0v


@functools.cache
def readme_sigma0():
    eq = L.display(r"\Sigma_0 = \frac{3}{8\gamma_0\omega_0}\left[")
    ap, am, eta, D = sp.symbols("alpha_p alpha_m eta D", positive=True)
    alpha = {
        s: parse(rhs(L.part(eq, r"\alpha_\pm =")), sign=s) for s in (1, -1)
    }
    eta_v = parse(
        rhs(L.part(eq, r"\eta =")), {r"\alpha_+": ap, r"\alpha_-": am}
    )
    D_v = readme_D({r"\alpha_+": ap, r"\alpha_-": am})
    body = parse(
        rhs(L.part(eq, r"\Sigma_0 =")),
        {r"\alpha_+": ap, r"\alpha_-": am, r"\eta": eta, "D": D},
    )
    body = body.xreplace({eta: eta_v, D: D_v})
    return body.xreplace({ap: alpha[1], am: alpha[-1]})


LI2 = sp.Function("Li2")


def readme_D(tokens):
    m = re.search(
        r"Here \$D\$ is \$(.+?)\$ minus \$(.+?)\$, with the dilogarithm",
        L.line("Here $D$ is "),
    )
    if m is None:
        raise LookupError("no D in the page")
    funcs = {r"\mathrm{Li}_ 2": LI2}
    return parse(m.group(1), tokens, funcs) - parse(m.group(2), tokens, funcs)


@functools.cache
def sigma0_numeric():
    f = sp.lambdify(
        (w0, g0, p0),
        readme_sigma0(),
        [{"Li2": lambda z: mp.polylog(2, z)}, "mpmath"],
    )
    p0_of = sp.lambdify(g0, readme_p0(), "mpmath")
    return lambda w0v, g0v: f(mp.mpf(w0v), mp.mpf(g0v), p0_of(mp.mpf(g0v)))


# The terms of G cancel at small omega_0, so the numeric kernel takes 3 more
# digits for each decade of omega_0 below 1.
KERNEL_DPS = 30


def kernel_dps(w0v):
    return KERNEL_DPS + max(0, int(-3 * math.log10(w0v)))


ERR_DPS = 40


# ------------------------------------------------------------------ checks
@derivation("sc.kin")
def check_kin():
    """The page's eq. 2 is that of SCL19: the parser reads both integrands
    and finds them equal. The source holds the equation with its label, the
    optical depth and the sentence on the number of the photons."""
    tok = {
        r"P(\omega \to \omega_0)": sp.Symbol("P_in"),
        r"P(\omega_0 \to \omega)": sp.Symbol("P_out"),
        r"P(\omega \rightarrow \omega_0)": sp.Symbol("P_in"),
        r"P(\omega_0 \rightarrow \omega)": sp.Symbol("P_out"),
        "n_0": sp.Symbol("n_0"),
        "n": sp.Symbol("n"),
    }
    eq = L.display(r"\frac{dn_0}{d\tau} = ")
    page = parse(latex.between(eq, r"\int\left[", r"\right]d\omega"), tok)
    paper = parse(latex.between(SCL_KIN, r"\Bigg[", r"\Bigg]"), tok)
    tau = L.inline(r"\tau = \int cN_e\sigma_T\thinspace dt")
    return [
        exact("the page's integrand is that of SCL19, eq. 2", page - paper),
        Result(
            "the page's optical depth is SCL19's",
            squeeze(tau.replace(r"\thinspace", ""))
            == squeeze(
                latex.between(SCL_TAU, "$", "$")
                .replace(r"_{\rm e}", "_e")
                .replace(r"_{\rm T}", "_T")
                .replace(r"\text{d}", "d")
            ),
            tau,
        ),
        found(
            "SCL19 print eq. 2, the optical depth and the sentence on the "
            "photon number",
            SCL_TEX,
            SCL_KIN,
            SCL_TAU,
            SCL_NUMBER,
        ),
        scl_pdf(
            "the PDF prints eq. 2 and the sentence (p. 2)",
            2,
            "dω (2)",
            "ensures photon number conservation",
        ),
    ]


def readme_number_integrand(tokens):
    eq = L.display(r"\frac{dN_0}{d\tau} = ")
    left = rhs(L.part(eq, r"\frac{dN_0}{d\tau}"))
    gain, sink = left.split(r"\thinspace d\omega")
    if not gain.startswith(r"\int "):
        raise LookupError(f"not an integral: {gain}")
    sigma = rhs(L.part(eq, r"\Sigma_0 ="))
    if not (
        sigma.startswith(r"\int ") and sigma.endswith(r"\thinspace d\omega")
    ):
        raise LookupError(f"not an integral: {sigma}")
    sig = sp.Symbol("Sigma_0")
    sink = parse(sink, tokens | {r"\Sigma_0": sig})
    integrand = parse(
        sigma[len(r"\int ") : -len(r"\thinspace d\omega")], tokens
    )
    return parse(gain[len(r"\int ") :], tokens) + sink.subs(sig, integrand)


@derivation("sc.number")
def check_number():
    """Without the factors 1 + n of the induced scattering, eq. 2 is linear
    in n. For N proportional to omega^2 n, omega_0^2 times its integrand is
    the page's integrand of the equation for N_0. Sigma_0 is the integral of
    P(omega_0 -> omega) over omega, as in SCL19's eq. 6 for m = 0."""
    P_in, P_out, n0s, ns, N0s, Ns, eps_ = sp.symbols("P_in P_out n_0 n N_0 N e")
    tok = {
        r"P(\omega \to \omega_0)": P_in,
        r"P(\omega_0 \to \omega)": P_out,
        "n_0": n0s,
        "n": ns,
        "N_0": N0s,
        "N": Ns,
    }
    eq = L.display(r"\frac{dn_0}{d\tau} = ")
    kin = parse(latex.between(eq, r"\int\left[", r"\right]d\omega"), tok)
    linear = sp.diff(kin.subs({ns: eps_ * ns, n0s: eps_ * n0s}), eps_).subs(
        eps_, 0
    )
    N_of_n = parse(
        rhs(
            L.inline(r"N(\omega) \propto \omega^2 n(\omega)").replace(
                r"\propto", "="
            )
        ),
        {"n(\\omega)": ns},
    )
    per_n = sp.cancel(N_of_n / ns)
    in_N = (w0**2 * linear).subs({ns: Ns / per_n, n0s: N0s / per_n.subs(w, w0)})
    return [
        exact(
            "omega_0^2 times the linear part of eq. 2, in N = omega^2 n, is "
            "the page's integrand",
            readme_number_integrand(tok) - in_N,
        ),
        found(
            "SCL19 define the moments (eq. 6)",
            SCL_TEX,
            r"\Sigma_m(\omega_0, p_0)  = \int \Bigg(\frac{\omega-\omega_0}"
            r"{\omega_0}\Bigg)^m P(\omega_0 \rightarrow \omega, p_0) \, "
            r"\text{d}\omega",
        ),
        scl_pdf("the PDF prints eq. 6 (p. 3)", 3, "(6)"),
    ]


@derivation("sc.conserve")
def check_conserve():
    """The integrand of the equation for N_0 changes its sign when omega and
    omega_0 swap names. So its integral over both energies is 0: the
    scatterings keep the number of the photons."""
    Pf, Nf = sp.Function("P"), sp.Function("N")
    tok = {
        r"P(\omega \to \omega_0)": Pf(w, w0),
        r"P(\omega_0 \to \omega)": Pf(w0, w),
        "N_0": Nf(w0),
        "N": Nf(w),
    }
    f = readme_number_integrand(tok)
    eq = L.display(r"\int\frac{dN_0}{d\tau}\thinspace d\omega_0 = 0")
    return [
        exact(
            "the integrand is odd under the swap of omega and omega_0",
            f + f.xreplace({w: w0, w0: w}),
        ),
        Result("the page states the integral 0", rhs(eq) == "0.", eq),
        found("SCL19 state it after eq. 2", SCL_TEX, SCL_NUMBER),
    ]


@derivation("sc.omscat")
def check_omscat():
    """The page's eq. 7 is SCL19's: the parser reads both and finds them
    equal."""
    b0, mu0, mu, musc = sp.symbols("beta_0 mu_0 mu mu_sc", real=True)
    tok = {
        r"\beta_0": b0,
        r"\mu_0": mu0,
        r"\mu_\mathrm{sc}": musc,
        r"\mu_{\rm sc}": musc,
        r"\mu": mu,
    }
    eq = L.display(r"\omega = \frac{1 - \beta_0\mu_0}{1 - \beta_0\mu}")
    page = parse(rhs(eq), tok)
    paper = parse(tex_rhs(SCL_OMSCAT), tok)
    return [
        exact("the page's eq. 7 is SCL19's", page - paper),
        found("SCL19 print eq. 7", SCL_TEX, SCL_OMSCAT),
        scl_pdf("the PDF prints eq. 7 (p. 3)", 3, "(7)"),
    ]


def readme_omscat():
    b0, mu0, mu, musc = sp.symbols("beta_0 mu_0 mu mu_sc", real=True)
    eq = L.display(r"\omega = \frac{1 - \beta_0\mu_0}{1 - \beta_0\mu}")
    beta = parse(rhs(L.inline(r"\beta_0 = p_0/\gamma_0")))
    tok = {
        r"\beta_0": beta,
        r"\mu_0": mu0,
        r"\mu_\mathrm{sc}": musc,
        r"\mu": mu,
    }
    return parse(rhs(eq), tok), (mu0, mu, musc)


@derivation("sc.p")
def check_p():
    """The page's p is SCL19's eq. 11b. With gamma = gamma_0 + omega_0 -
    omega, it is the momentum (gamma^2 - 1)^(1/2) of the scattered e+-, as
    SCL19 state after eq. 7."""
    page = readme_p()
    paper = parse(tex_rhs(SCL_P))
    on_shell = (page**2 - (readme_gamma() ** 2 - 1)).subs(p0, readme_p0())
    return [
        exact("the page's p is SCL19's eq. 11b", page - paper),
        exact(
            "p^2 = gamma^2 - 1 for gamma = gamma_0 + omega_0 - omega", on_shell
        ),
        found("SCL19 print eq. 11b and gamma", SCL_TEX, SCL_P, SCL_GAMMA),
        scl_pdf("the PDF prints eq. 11b (p. 4)", 4, "(11b)"),
    ]


def page_angles(pattern):
    return [int(v) for v in page_number(pattern)]


@derivation("sc.limits")
def check_limits():
    """Eq. 7 at the angles that the page gives yields omega_min and omega_c,
    which are SCL19's eqs. 8 and 9b. The angles that SCL19's text gives for
    omega_c (mu = mu_sc = 1) do not. A photon that meets the e+- head-on and
    moves along it after the scattering turns around, so mu_sc = -1. At the
    threshold of eq. 9a, omega_c = omega_t, as SCL19 state."""
    lo, wc, wt, above = readme_limits()
    eq7, (mu0, mu, musc) = readme_omscat()
    m0, m = page_angles(
        r"\$\\omega_\\mathrm\{min\}\$\. This is the case "
        r"\$\\mu_0 = (-?1)\$ and \$\\mu = \\mu_\\mathrm\{sc\} = (-?1)\$",
    )
    c0, c, csc = page_angles(
        r"Its angles are \$\\mu_0 = (-?1)\$, \$\\mu = (-?1)\$ and "
        r"\$\\mu_\\mathrm\{sc\} = (-?1)\$",
    )
    s = page_angles(
        r"The text of SCL19 gives \$\\mu = \\mu_\\mathrm\{sc\} = (-?1)\$",
    )[0]
    v = sp.Symbol("v", positive=True)
    para = {g0: (v**2 + v**-2) / 2, p0: (v**2 - v**-2) / 2}
    at = parse(rhs(L.inline(r"\omega_0 = (1 + p_0 - \gamma_0)/2")))
    return [
        exact(
            "eq. 7 at mu_0 = 1, mu = mu_sc = -1 is omega_min",
            eq7.subs({mu0: m0, mu: m, musc: m}) - lo,
        ),
        exact(
            "eq. 7 at mu_0 = -1, mu = 1, mu_sc = -1 is omega_c",
            eq7.subs({mu0: c0, mu: c, musc: csc}) - wc,
        ),
        exact_fails(
            "eq. 7 at SCL19's angles mu_0 = -1, mu = mu_sc = 1 is not omega_c",
            eq7.subs({mu0: c0, mu: s, musc: s}) - wc,
        ),
        exact(
            "the page's omega_min is SCL19's eq. 8",
            lo - parse(tex_rhs(SCL_MIN)),
        ),
        exact(
            "the page's omega_c is SCL19's eq. 9b", wc - parse(tex_rhs(SCL_C))
        ),
        exact(
            "the page's omega_t is SCL19's",
            wt - parse(latex.between(SCL_T, r"\omega_{\rm t}=", "$")),
        ),
        exact(
            "the page's omega_t is the first case of SCL19's eq. 9a",
            wt - parse(SCL_MAX.split("&")[0]),
        ),
        exact(
            "the page's threshold is SCL19's eq. 9a",
            above - parse(SCL_MAX.split(">")[1]),
        ),
        exact(
            "omega_c = omega_t at the threshold",
            (wc - wt).subs(w0, at).subs(para),
        ),
        exact("the threshold is the page's", at - above),
        found(
            "SCL19 print eqs. 8, 9a and 9b, the angles and omega_c = omega_t",
            SCL_TEX,
            SCL_MIN,
            SCL_MAX,
            SCL_MAX_C,
            SCL_C,
            SCL_T,
            SCL_MIN_ANGLES,
            SCL_C_ANGLES,
            SCL_C_T,
        ),
        scl_pdf(
            "the PDF prints eqs. 8, 9a, 9b and the angles of omega_c (p. 3)",
            3,
            "(8)",
            "(9a)",
            "(9b)",
            "head-on collision (μ0 = −1) with full back-scattering "
            "(μ = μsc = 1)",
        ),
    ]


@derivation("sc.zones")
def check_zones():
    """omega_c - omega_0 has the page's form. Its denominator is positive, so
    its sign is that of p_0 - omega_0, as SCL19 state before eqs. 12 and 13.
    SCL19 print the three zones (eq. 10) and find the cusps and corners of the
    kernel only at omega_c and omega_0."""
    wc = readme_limits()[1]
    eq = L.display(r"\omega_\mathrm{c} - \omega_0 = ")
    diff = parse(rhs(eq))
    return [
        exact("omega_c - omega_0 has the page's form", wc - w0 - diff),
        exact(
            "omega_c - omega_0 is p_0 - omega_0 times a positive factor",
            diff / (p0 - w0)
            - 2
            * w0
            / (sp.Symbol("k", positive=True) + 2 * w0).subs(
                sp.Symbol("k", positive=True), g0 - p0
            ),
        ),
        found(
            "SCL19 state the order of omega_c and omega_0, the zones and the "
            "cusps",
            SCL_TEX,
            SCL_ORDER,
            SCL_ORDER_13,
            *SCL_ZONES,
            SCL_CUSPS,
        ),
        scl_pdf(
            "the PDF prints the cusps and eq. 10 (p. 4)",
            4,
            "Thus, the only singular points (i.e., cusps and corners) are "
            "present at ω = ωc and ω = ω0.",
            "(10a)",
        ),
    ]


def tex_zone_args(eq):
    tex = latex.tex_source(SCL_TEX)
    if tex is None:
        return None
    block = tex.split(SCL_ZONE_LABELS[eq], 1)[1].split(r"\end{subequations}")[0]
    return [
        re.sub(r"\s+", "", a)
        for a in re.findall(
            r"\\frac\{3\}\{8\\gamma_0 p_0\\omega_0\^2\}\\, \\mathcal\{G\}"
            r"\\left\((.*?)\\right\)",
            block,
        )
    ]


def page_to_tex(arg):
    return re.sub(r"\s+", "", arg.replace(r"\bar\omega", r"\bar{\omega}"))


def on_shell(expr):
    """The result is 0 if expr vanishes where p is the p of the page."""
    num = sp.expand(sp.numer(sp.together(expr)))
    return sp.expand(sp.rem(num, sp.expand(p**2 - readme_p() ** 2), p))


@derivation("sc.P")
def check_P():
    """The page's prefactor and table are SCL19's eqs. 12 and 13: the source
    prints the arguments of G in each zone, in the order of the zones."""
    table = readme_table()
    results = [
        exact(
            "the page's prefactor is SCL19's",
            readme_pre() - parse(latex.between(SCL_PRE, "&=", r"\,")),
        )
    ]
    for eq in (12, 13):
        page = [
            page_to_tex(",".join(table[(z, eq)])) for z in ("I", "II", "III")
        ]
        paper = tex_zone_args(eq)
        if paper is None:
            results.append(
                found(f"SCL19 print eq. {eq}", SCL_TEX, SCL_ZONE_LABELS[eq])
            )
            continue
        results.append(
            Result(
                f"the page's zones are those of SCL19's eq. {eq}",
                page == paper,
                f"page {page}, SCL19 {paper}",
            )
        )
    return results + [
        found(
            "SCL19 print the prefactor",
            SCL_TEX,
            SCL_PRE,
            *SCL_ZONE_LABELS.values(),
        ),
        scl_pdf(
            "the PDF prints eqs. 12 and 13 (p. 4)",
            4,
            "(12a)",
            "(12b)",
            "(12c)",
            "(13a)",
            "(13b)",
            "(13c)",
        ),
    ]


@derivation("sc.bar")
def check_bar():
    """The page's mean energies and kappa_1, kappa_2 are SCL19's eqs. 11g and
    11h, with kappa_1 = Lambda(omega_0, omega, p_0, p) and kappa_2 =
    Lambda(omega, omega_0, p, p_0). Their product is omega omega_0, as SCL19
    state."""
    bar = readme_bar()
    a, b, c, d = sp.symbols("a b c d", positive=True)
    lam = parse(
        SCL_LAMBDA[1].lstrip("=").rstrip("."),
        {r"\omega_0": a, r"\omega": b, "p_0": c, "p": d},
    )

    def Lambda(x1, x2, x3, x4):
        return lam.xreplace({a: x1, b: x2, c: x3, d: x4})

    product = parse(
        rhs(L.inline(r"\bar\omega\bar\omega_0 = \omega\omega_0")), {}
    )
    return [
        exact(
            "the page's bar omega is SCL19's",
            bar["bar"] - parse(tex_rhs(SCL_BAR)),
        ),
        exact(
            "the page's bar omega_0 is SCL19's",
            bar["bar0"] - parse(tex_rhs(SCL_BAR0)),
        ),
        exact(
            "kappa_1 = Lambda(omega_0, omega, p_0, p)",
            bar["k1"] - Lambda(w0, w, p0, p),
        ),
        exact(
            "kappa_2 = Lambda(omega, omega_0, p, p_0)",
            bar["k2"] - Lambda(w, w0, p, p0),
        ),
        exact(
            "bar omega bar omega_0 = omega omega_0",
            bar["bar"] * bar["bar0"] - product,
        ),
        found(
            "SCL19 print eqs. 11g, 11h, kappa_1, kappa_2 and the identity",
            SCL_TEX,
            SCL_BAR,
            SCL_BAR0,
            *SCL_LAMBDA,
            SCL_K1,
            SCL_K2,
            SCL_IDENTITY,
        ),
        scl_pdf("the PDF prints eqs. 11g and 11h (p. 4)", 4, "(11g)", "(11h)"),
    ]


@derivation("sc.SF")
def check_SF():
    """The page's S and F are SCL19's eqs. 11e and 11f. The two forms of S
    agree for x < 0, because asinh(i theta) = i asin(theta). The closed forms
    of the page's text, with r = |x|^(1/2) and q = (1 + x)^(1/2), are S and
    F^ = F/x."""
    eq = L.display(r"\mathcal{S}(x) = \frac{\sinh^{-1}\sqrt{x}}{\sqrt{x}}")
    tok = {"x": X}
    s1, s2 = (
        L.to_sympy(t, tok)
        for t in latex.sides(L.part(eq, r"\mathcal{S}(x) ="))[1:]
    )
    f = L.to_sympy(
        rhs(L.part(eq, r"\mathcal{F}(x) =")), tok, {r"\mathcal{S}": SF_S}
    )
    t1, t2 = (
        L.to_sympy(t, tok)
        for t in tex_clean(SCL_S).split("=", 1)[1].rstrip(",").split(r"\equiv")
    )
    tf = L.to_sympy(tex_rhs(SCL_F), tok, {r"\mathcal{S}": SF_S})
    s1n, s2n = (sp.lambdify(X, e, "mpmath") for e in (s1, s2))
    neg = [(mp.mpf(v),) for v in ("-0.99", "-0.5", "-0.06", "-1e-3")]
    th = sp.Symbol("theta", real=True)
    swap = [
        L.to_sympy(s_, {"i": sp.I, r"\theta": th})
        for s_ in latex.sides(
            L.inline(r"\sinh^{-1}(i\theta) = i\sin^{-1}\theta")
        )
    ]
    rr = sp.Symbol("r", positive=True)
    r_page = parse(
        unbar(rhs(L.inline(r"r = \sqrt{\vert x\vert}"))), {"x": X}, ABS
    )
    q_page = parse(rhs(L.inline(r"q = \sqrt{1 + x}")), {"x": X})
    asinh_page = [
        L.to_sympy(s_, {"r": rr, "q": q_page.subs(X, rr**2)})
        for s_ in latex.sides(L.inline(r"\sinh^{-1}r = \ln(r + q)"))
    ]
    asin_page = L.to_sympy(L.inline(r"\sin^{-1}r"), {"r": rr})
    fhat_page = L.to_sympy(
        rhs(L.inline(r"\hat{\mathcal{F}}(x) = (\mathcal{S}(x) - q)/x")),
        {"x": X, "q": q_page},
        {r"\mathcal{S}": SF_S},
    )
    return [
        exact("the page's first form of S is SCL19's", s1 - t1),
        exact("the page's second form of S is SCL19's", s2 - t2),
        exact("the page's F is SCL19's", f - tf),
        Result(
            "asinh(i theta) = i asin(theta)",
            sp.simplify(swap[0] - swap[1]) == 0,
            f"{swap[0]} = {swap[1]}",
        ),
        numeric(
            "the two forms of S agree for x < 0",
            lambda x: mp.re(s1n(x)),
            lambda x: s2n(x),
            neg,
            dps=30,
        ),
        exact(
            "asinh r = ln(r + q) for x = r^2 > 0",
            (asinh_page[0] - asinh_page[1]).rewrite(sp.log),
        ),
        exact(
            "asinh(r)/r is S for x > 0, with the page's r",
            s1.subs(X, rr**2)
            - (asinh_page[0] / rr).subs(rr, r_page.subs(X, rr**2)),
        ),
        exact(
            "asin(r)/r is S for x < 0, with the page's r",
            s2.subs(X, -(rr**2))
            - (asin_page / rr).subs(rr, r_page.subs(X, -(rr**2))),
        ),
        exact("the page's F^ = (S - q)/x is F/x", fhat_page - f / X),
        found("SCL19 print eqs. 11e and 11f", SCL_TEX, SCL_S, SCL_F),
        scl_pdf("the PDF prints eqs. 11e and 11f (p. 4)", 4, "(11e)", "(11f)"),
    ]


@derivation("sc.lambda")
def check_lambda():
    """The page's lambda_+ and lambda_- are SCL19's eqs. 11c and 11d, and
    x_+, x_- the arguments of S and F in eq. 11a. With p_0^2 = gamma_0^2 - 1,
    they are E^2 - 1 at the energies E that the page gives. So lambda_- is 0
    at omega = gamma_0 +- 1."""
    lp, lm, xp, xm = readme_lambda()
    tok = {
        r"\kappa": K,
        r"\lambda_+": LP,
        r"\lambda_-": LM,
        r"\omega^*_0": A0,
        r"\omega^*": A,
    }
    tex_xp = L.to_sympy(SCL_XP, tok)
    tex_xm = L.to_sympy(SCL_XM, tok)
    E_ = sp.Symbol("E", positive=True)
    square = parse(L.inline("E^2 - 1"), {"E": E_})
    energies = [
        parse(rhs(L.inline(s_)), {"E": E_})
        for s_ in (r"E = \gamma_0 + \omega_0", r"E = \gamma_0 - \omega")
    ]
    zero = [
        lm.subs(
            w, parse(rhs(L.inline(r"\omega = \gamma_0 \pm 1")), sign=s)
        ).subs(p0, readme_p0())
        for s in (1, -1)
    ]
    return [
        exact("the page's lambda_+ is SCL19's", lp - parse(tex_rhs(SCL_LP))),
        exact("the page's lambda_- is SCL19's", lm - parse(tex_rhs(SCL_LM))),
        exact("the page's x_+ is the argument in eq. 11a", xp - tex_xp),
        exact("the page's x_- is the argument in eq. 11a", xm - tex_xm),
        exact(
            "lambda_+ = E^2 - 1 at the page's first energy",
            (lp - square.subs(E_, energies[0])).subs(p0, readme_p0()),
        ),
        exact(
            "lambda_- = E^2 - 1 at the page's second energy",
            (lm - square.subs(E_, energies[1])).subs(p0, readme_p0()),
        ),
        exact("lambda_- = 0 at omega = gamma_0 + 1", zero[0]),
        exact("lambda_- = 0 at omega = gamma_0 - 1", zero[1]),
        found(
            "SCL19 print eqs. 11c, 11d, the arguments and the note on the pole",
            SCL_TEX,
            SCL_LP,
            SCL_LM,
            rf"\mathcal{{S}}\left({SCL_XP}\right)",
            rf"\mathcal{{S}}\left({SCL_XM}\right)",
            SCL_POLE,
        ),
        scl_pdf(
            "the PDF prints eqs. 11c, 11d and the note (p. 4)",
            4,
            "(11c)",
            "(11d)",
            "without causing a real pole",
        ),
    ]


@derivation("sc.G")
def check_G():
    """The page's G is SCL19's eq. 11a: the parser reads the three lines of
    the source and the page, and finds them equal."""
    paper = K * L.to_sympy(
        tex_clean("".join(SCL_G)).removesuffix(")"),
        TEX_BASE | {r"\lambda_+": LP, r"\lambda_-": LM},
        {r"\mathcal{S}": SF_S, r"\mathcal{F}": SF_F},
    )
    return [
        exact("the page's G is SCL19's eq. 11a", readme_G() - paper),
        found("SCL19 print eq. 11a", SCL_TEX, SCL_G_HEAD, *SCL_G),
        scl_pdf("the PDF prints eq. 11a (p. 4)", 4, "(11a)"),
    ]


@derivation("sc.Gcode")
def check_Gcode():
    """With F(x) = x F^(x) and the page's x_+-, the page's form of G without
    the divisions by lambda_- and x_+- is eq. 11a."""
    _, _, xp, _ = readme_lambda()
    step = L.inline(r"\mathcal{F}(x_+)/(\omega^\ast\lambda_+)")
    to = L.inline(r"= \hat{\mathcal{F}}(x_+)\kappa^2/(\omega^\ast)^3")
    funcs = {
        r"\mathcal{F}": lambda a: a * SF_FH(a),
        r"\hat{\mathcal{F}}": SF_FH,
    }
    left = parse(step, star_tokens(), funcs)
    right = parse(to.lstrip("= "), star_tokens(), funcs)
    return [
        exact("the page's step for the term of x_+", left - right),
        exact(
            "the page's form of G is eq. 11a with F(x) = x F^(x)",
            readme_Gcode() - readme_G(fhat=True),
        ),
    ]


@derivation("sc.sr")
def check_sr():
    """bar omega = s r and bar omega_0 = s / r with the page's s and r."""
    eq = L.display(r"\bar\omega = sr")
    sym = {
        "s": parse(rhs(L.part(eq, "s ="))),
        "r": parse(rhs(L.part(eq, "r ="))),
    }
    bar = readme_bar()
    return [
        exact(
            "bar omega = s r",
            bar["bar"] - parse(rhs(L.part(eq, r"\bar\omega =")), sym),
        ),
        exact(
            "bar omega_0 = s / r",
            bar["bar0"] - parse(rhs(L.part(eq, r"\bar\omega_0 =")), sym),
        ),
    ]


@derivation("sc.kappa1")
def check_kappa1():
    """The page's first relation holds for p^2 of eq. 11b and the page's
    omega_min, with no use of gamma_0^2 - p_0^2 = 1. So its kappa_1 is the
    table's (p_0 - p + omega_0 + omega)/2. The table's kappa_1 goes to 0 at
    omega_min, where p = p_0 + omega_0 + omega."""
    eq = L.display(
        r"\kappa_1 = \frac{(\gamma_0 + p_0 + 2\omega_0)(\omega - "
        r"\omega_\mathrm{min})}"
    )
    lo_page = readme_limits()[0]
    tok = {r"\omega_\mathrm{min}": lo_page}
    left, right = (
        parse(s_, tok)
        for s_ in latex.sides(
            L.part(eq, r"(p_0 + \omega_0 + \omega)^2 - p^2 =")
        )
    )
    k_page = parse(rhs(L.part(eq, r"\kappa_1 =")), tok)
    at_min = parse(rhs(L.inline(r"p = p_0 + \omega_0 + \omega")))
    return [
        exact(
            "(p_0 + omega_0 + omega)^2 - p^2 = 2(gamma_0 + p_0 + 2 omega_0)"
            "(omega - omega_min) for the page's p^2 and omega_min",
            (left - right).subs(p, readme_p()),
        ),
        exact(
            "the page's kappa_1 is the table's where p is the page's",
            on_shell(k_page - readme_bar()["k1"]),
        ),
        exact(
            "at omega_min, p = p_0 + omega_0 + omega",
            (readme_p() ** 2 - at_min**2).subs(w, lo_page),
        ),
        exact(
            "there the table's kappa_1 is 0", readme_bar()["k1"].subs(p, at_min)
        ),
    ]


@functools.cache
def taylor(n_terms):
    s = sp.asinh(sp.sqrt(X)) / sp.sqrt(X)
    fh = (s - sp.sqrt(1 + X)) / X
    s_ser = sp.series(s, X, 0, n_terms).removeO()
    f_ser = sp.series(fh, X, 0, n_terms).removeO()
    return (
        [s_ser.coeff(X, k) for k in range(n_terms)],
        [f_ser.coeff(X, k) for k in range(n_terms)],
    )


@derivation("sc.series")
def check_series():
    """The page's sums are the Taylor series of S and F^ = F/x, and the
    binomial series gives their terms, as the page says. SCL19's S_low and
    F_low/x are the first four and three terms. At the page's largest |x| of
    the series, the first terms left out are those of the page. The digits
    that the closed form of F^ loses there are also those of the page."""
    n = sp.Symbol("n", integer=True, nonnegative=True)
    t = sp.Symbol("t", positive=True)
    eq = L.display(r"\mathcal{S}(x) = \sum_{n=0}^{\infty}")
    bn = parse(
        rhs(L.part(eq, "b_n =")),
        {"(2n)!": sp.factorial(2 * n), "(n!)": sp.factorial(n), "n": n},
    )
    tok = {"b_{n+1}": bn.subs(n, n + 1), "b_n": bn, "n": n, "x": X, "t": t}
    head = r"\sum_{n=0}^{\infty}"
    s_tex = rhs(L.part(eq, r"\mathcal{S}(x) ="))
    f_tex = rhs(L.part(eq, r"\hat{\mathcal{F}}(x) ="))
    if not (s_tex.startswith(head) and f_tex.startswith(head)):
        raise LookupError("not sums from n = 0")
    s_term = L.to_sympy(s_tex[len(head) :], tok)
    f_term = L.to_sympy(f_tex[len(head) :], tok)
    x_text, n_text = page_number(
        r"Below \$\\vert x\\vert = ([\d.]+)\$ \(`SERIES_X`\), `scl_SF` therefore "
        r"sums the first (\d+) terms"
    )
    series_x, n_sum = sp.Rational(x_text), int(n_text)
    s_ref, f_ref = taylor(n_sum + 1)
    page_s = [sp.nsimplify(s_term.subs(n, k) / X**k) for k in range(n_sum + 1)]
    page_f = [sp.nsimplify(f_term.subs(n, k) / X**k) for k in range(n_sum + 1)]
    binom = L.to_sympy(
        L.inline(r"= \sum_n (-1)^n b_n t^{2n}").removeprefix(r"= \sum_n "), tok
    )
    base = L.to_sympy(L.inline(r"(1 + t^2)^{-1/2}"), tok)
    base_ser = sp.series(base, t, 0, 2 * n_sum).removeO()
    root_term = L.to_sympy(L.inline(r"(-1)^{n+1}b_n x^n/(2n - 1)"), tok)
    root_ser = sp.series(sp.sqrt(1 + X), X, 0, n_sum).removeO()
    power = L.to_sympy(L.inline(r"x^n/(2n + 1)"), tok)
    k_ = sp.Symbol("k", integer=True, nonnegative=True)
    integral = sp.integrate(t ** (2 * k_), (t, 0, sp.sqrt(X))) / sp.sqrt(X)
    s_low = L.to_sympy(
        tex_clean(SCL_SLOW).split(r"\approx")[1].rstrip(","), tok
    )
    f_low = L.to_sympy(
        tex_clean(SCL_FLOW).split(r"\approx")[1].rstrip(","), tok
    )
    line = L.line("the first term left out is ")
    left = re.search(
        r"the first term left out is \$([\d.]+ \\times 10\^\{-\d+\})\$ for "
        r"\$\\mathcal\{S\}\$ and \$([\d.]+ \\times 10\^\{-\d+\})\$ for",
        line,
    )
    times = re.search(
        r"is (\d+) times \(at \$x\$ = ([\d.]+)\) and (\d+) times \(at \$x\$ = "
        r"−([\d.]+)\) smaller",
        line,
    )
    digits = re.search(r"loses about ([\d.]+) of its (\d+) digits", line)
    ratios = []
    with mp.workdps(40):
        F = readme_SF_numeric()[1]
        for x in (mpq(series_x), -mpq(series_x)):
            ratios.append(mp.sqrt(1 + x) / abs(F(x)))
    first_s = abs(s_ref[n_sum]) * series_x**n_sum
    first_f = abs(f_ref[n_sum]) * series_x**n_sum
    return [
        exact(
            f"the page's sum is the Taylor series of S to x^{n_sum}",
            sum((a - b) ** 2 for a, b in zip(page_s, s_ref)),
        ),
        exact(
            f"the page's sum is the Taylor series of F/x to x^{n_sum}",
            sum((a - b) ** 2 for a, b in zip(page_f, f_ref)),
        ),
        exact(
            "the binomial series has the page's terms",
            sp.expand(base_ser - sum(binom.subs(n, k) for k in range(n_sum))),
        ),
        exact(
            "the integral of t^(2n) from 0 to sqrt(x), over sqrt(x), is the "
            "page's power",
            sp.simplify(integral - power.subs(n, k_)),
        ),
        exact(
            "sqrt(1 + x) has the page's terms",
            sp.expand(
                root_ser - sum(root_term.subs(n, k) for k in range(n_sum))
            ),
        ),
        exact(
            "S_low (eq. 11i) is the first four terms of S",
            s_low - sum(s_ref[k] * X**k for k in range(4)),
        ),
        exact(
            "F_low/x (eq. 11j) is the first three terms of F/x",
            sp.expand(f_low / X) - sum(f_ref[k] * X**k for k in range(3)),
        ),
        Result(
            "the first terms left out at that |x| are the page's",
            left is not None
            and rounds_to(first_s, left.group(1))
            and rounds_to(first_f, left.group(2)),
            f"{float(first_s):.3g} and {float(first_f):.3g}",
        ),
        Result(
            "at x = +-|x|, sqrt(1 + x) is the page's multiples of "
            "S - sqrt(1 + x)",
            times is not None
            and rounds_to(sp.Rational(mp.nstr(ratios[0], 15)), times.group(1))
            and rounds_to(sp.Rational(mp.nstr(ratios[1], 15)), times.group(3))
            and sp.Rational(times.group(2))
            == series_x
            == sp.Rational(times.group(4)),
            f"{mp.nstr(ratios[0], 5)} and {mp.nstr(ratios[1], 5)}",
        ),
        Result(
            "the closed form of F/x loses the page's digits of double "
            "precision",
            digits is not None
            and all(
                rounds_to(
                    sp.Rational(mp.nstr(mp.log10(q), 15)), digits.group(1)
                )
                for q in ratios
            )
            and rounds_to(
                sp.Rational(str(53 * math.log10(2))), digits.group(2)
            ),
            f"{mp.nstr(mp.log10(ratios[0]), 3)} and "
            f"{mp.nstr(mp.log10(ratios[1]), 3)} of {53 * math.log10(2):.2f}",
        ),
        found("SCL19 print eqs. 11i and 11j", SCL_TEX, SCL_SLOW, SCL_FLOW),
        scl_pdf("the PDF prints eqs. 11i and 11j (p. 4)", 4, "(11i)", "(11j)"),
    ]


@derivation("sc.rest")
def check_rest():
    """At p_0 -> 0, zone II of the page's kernel, with S = 1 - x/6 and
    F = -2x/3 + x^2/5 to the orders that the limit needs, is the page's
    first form. It is SCL19's eq. 15 and the page's second form, the
    Klein-Nishina cross section of the target gas page per unit omega. The
    Compton formula gives mu_sc. The support goes to the page's limits."""
    eq = L.display(r"P(\omega_0 \to \omega, 0) = ")
    y_ = parse(rhs(L.part(eq, "y =")))
    musc = parse(rhs(L.part(eq, r"\mu_\mathrm{sc} =")), {"y": y_})
    _, first, second = latex.sides(L.part(eq, r"P(\omega_0 \to \omega, 0) ="))
    first = parse(first)
    second = parse(second, {"y": y_, r"\mu_\mathrm{sc}": musc})
    zone = readme_zones()[("II", 12)]
    low = {
        SF_S: lambda a: 1 - a / 6,
        SF_F: lambda a: -2 * a / 3 + a**2 / 5,
    }
    for f_, impl in low.items():
        zone = zone.replace(f_, impl)
    zone = zone.subs(g0, sp.sqrt(1 + p0**2))
    limit = sp.limit(sp.cancel(zone), p0, 0)
    D1 = sp.Symbol("Delta_1")
    delta1 = L.to_sympy(
        latex.between(SCL_DELTA1, "=", "$"), {r"\nu_0": w0, r"\nu": w}
    )
    prec = L.to_sympy(tex_clean(SCL_PREC), BASE | {r"\Delta_1": D1}).subs(
        D1, delta1
    )
    grec = L.to_sympy(tex_clean(SCL_GREC), BASE)
    tg = L.display(
        r"\frac{d\sigma}{dx} = \frac{3\sigma_T}{8\epsilon}\left(x + \frac{1}{x}"
        r" - 1 + \mu^2\right)",
        file="target_gas",
    )
    xs = sp.Symbol("x_tg", positive=True)
    mu_tg = L.to_sympy(rhs(L.part(tg, r"\mu =")), {r"\epsilon": w0, "x": xs})
    kn = L.to_sympy(
        rhs(L.part(tg, r"\frac{d\sigma}{dx} =")),
        {r"\sigma_T": 1, r"\epsilon": w0, "x": xs, r"\mu": mu_tg},
    )
    eq7, (mu0, mu, msc) = readme_omscat()
    at_rest = eq7.subs({p0: 0, g0: 1})
    compton = L.inline(r"1/\omega - 1/\omega_0 = 1 - \mu_\mathrm{sc}")
    left, right = (
        parse(s_, {r"\mu_\mathrm{sc}": msc}) for s_ in latex.sides(compton)
    )
    lo, wc, wt, above = readme_limits()
    rest = {p0: 0, g0: 1}
    cs = parse(L.inline(r"\omega_0/(1 + 2\omega_0)"))
    return [
        exact("zone II at p_0 -> 0 is the page's first form", limit - first),
        exact("the page's two forms agree", first - second),
        exact("the first form is SCL19's P_recoil (eq. 15)", first - prec),
        exact(
            "the first form is SCL19's G_recoil (eq. 15) over the prefactor "
            "at gamma_0 = 1",
            first - sp.Rational(3, 8) / w0**2 * grec / p0,
        ),
        exact(
            "the second form is the Klein-Nishina cross section of the target "
            "gas page per unit omega",
            second - (kn / w0).subs(xs, w / w0),
        ),
        exact(
            "eq. 7 at rest gives the Compton formula",
            (left - right).subs(w, at_rest),
        ),
        exact(
            "the page's mu_sc solves the Compton formula",
            (left - right).subs(msc, musc),
        ),
        exact("omega_min -> omega_0/(1 + 2 omega_0)", lo.subs(rest) - cs),
        exact("omega_c -> omega_0/(1 + 2 omega_0)", wc.subs(rest) - cs),
        exact("omega_t -> omega_0", wt.subs(rest) - w0),
        exact("the threshold of eq. 9a -> 0", above.subs(rest)),
        found("SCL19 print eq. 15", SCL_TEX, SCL_GREC, SCL_PREC, SCL_DELTA1),
        scl_pdf("the PDF prints eq. 15 (p. 5)", 5, "(15)"),
    ]


def sigma0_points():
    """The points lie in both orders of the zones."""
    lep = [mp.e ** (mp.mpf(j) / 10) for j in (2, 9, 16, 23)]
    return [
        (mp.mpf(v), g)
        for v in ("1e-3", "0.03", "0.3", "1", "3", "30", "1e3")
        for g in lep
    ]


@derivation("sc.sigma0")
def check_sigma0():
    """The page's eq. 23 is SCL19's: the parser reads both, with their
    definitions. The integral of the page's kernel over omega, with at least
    30 digits, is eq. 23 to the page's accuracy. At p_0 -> 0, eq. 23 is the
    Klein-Nishina cross section of the target gas page, as SCL19 state."""
    ap, am, eta, D = sp.symbols("alpha_p alpha_m eta D", positive=True)
    tok = {r"\alpha_+": ap, r"\alpha_-": am}
    paper = L.to_sympy(
        tex_clean("".join(SCL_SIGMA)).rstrip("."),
        BASE | tok | {r"\lambda": eta, r"\mathcal{F}(\omega_0,p_0)": D},
    )
    eq = L.display(r"\Sigma_0 = \frac{3}{8\gamma_0\omega_0}\left[")
    page = parse(rhs(L.part(eq, r"\Sigma_0 =")), tok | {r"\eta": eta, "D": D})
    alpha_page = [
        parse(rhs(L.part(eq, r"\alpha_\pm =")), sign=s) for s in (1, -1)
    ]
    alpha_paper = [
        parse(latex.between(SCL_ALPHA, "=", "$"), sign=s) for s in (1, -1)
    ]
    eta_page = parse(rhs(L.part(eq, r"\eta =")), tok)
    tok_braced = tok | {r"\alpha_{+}": ap, r"\alpha_{-}": am}
    eta_paper = [
        parse(x_, tok_braced)
        for x_ in latex.between(SCL_ETA, "=", "$").split("=")
    ]
    d_page = readme_D(tok)
    d_paper = L.to_sympy(
        latex.between(SCL_DILOG, r"\operatorname{Re}{\left[", r"\right]}"),
        tok,
        {r"{\rm Li}_2": LI2},
    )
    s0 = sigma0_numeric()
    worst = mp.mpf(0)
    for w0v, g0v in sigma0_points():
        with mp.workdps(kernel_dps(w0v)):
            P, (lo, b1, b2, hi) = readme_kernel(w0v, g0v)
            pts = sorted({lo, b1, b2, hi})
            pts = [x for x in pts if lo <= x <= hi]
            total = mp.quad(P, pts)
            worst = max(worst, abs(total / s0(w0v, g0v) - 1))
    claim = re.search(
        r"The module integrates the kernel of this page with at least (\d+) "
        r"digits\. For \$\\omega_0\$ from \$10\^\{(-?\d+)\}\$ to "
        r"\$10\^(\d+)\$ and \$\\gamma_0\$ from ([\d.]+) to ([\d.]+), the "
        r"integral is eq\. 23 to \$10\^\{(-\d+)\}\$\.",
        L.line("The module integrates the kernel of this page with at least"),
    )
    tg = L.display(
        r"\sigma_\mathrm{KN} = \frac{3\sigma_T}{4}\left[", file="target_gas"
    )
    kn = sp.lambdify(
        w0,
        L.to_sympy(rhs(tg), {r"\sigma_T": 1, r"\epsilon": w0}),
        "mpmath",
    )
    sig = sp.lambdify(
        (w0, g0, p0),
        readme_sigma0(),
        [{"Li2": lambda z: mp.polylog(2, z)}, "mpmath"],
    )
    with mp.workdps(60):
        rest = [
            (mp.mpf(v), mp.mpf("1e-15"))
            for v in ("1e-3", "0.1", "1", "10", "1e3")
        ]
    return [
        exact("the page's eq. 23 is SCL19's", page - paper),
        exact(
            "the page's alpha_+- are SCL19's",
            (alpha_page[0] - alpha_paper[0]) ** 2
            + (alpha_page[1] - alpha_paper[1]) ** 2,
        ),
        exact("the page's eta is SCL19's lambda", eta_page - eta_paper[0]),
        exact(
            "SCL19's form of lambda, 1 + 4 (gamma_0 + omega_0) omega_0",
            (eta_page - eta_paper[1])
            .subs({ap: alpha_page[0], am: alpha_page[1]})
            .subs(p0, readme_p0()),
        ),
        exact("the page's D is SCL19's, without Re", d_page - d_paper),
        Result(
            "the integral of the kernel is eq. 23 to the page's accuracy",
            claim is not None
            and worst <= mp.mpf(10) ** int(claim.group(6))
            and int(claim.group(1)) == KERNEL_DPS
            and [int(claim.group(2)), int(claim.group(3))] == [-3, 3]
            and rounds_to(
                sp.Rational(mp.nstr(mp.e ** mp.mpf("0.2"), 15)), claim.group(4)
            )
            and rounds_to(
                sp.Rational(mp.nstr(mp.e ** mp.mpf("2.3"), 15)), claim.group(5)
            ),
            f"max rel. difference {mp.nstr(worst, 3)} at {len(sigma0_points())} points",
        ),
        numeric(
            "eq. 23 at p_0 = 1e-15 is sigma_KN of the target gas page",
            lambda v, pv: sig(v, mp.sqrt(1 + pv**2), pv),
            lambda v, pv: kn(v),
            rest,
            dps=60,
            tol=mp.mpf("1e-25"),
        ),
        found(
            "SCL19 print eq. 23, its definitions, the rest limit and eq. 19",
            SCL_TEX,
            SCL_SIGMA_HEAD,
            *SCL_SIGMA,
            SCL_DILOG,
            SCL_ALPHA,
            SCL_ETA,
            SCL_KN,
            SCL_DOP,
        ),
        scl_pdf(
            "the PDF prints eq. 23 and the rest limit (p. 9)",
            9,
            "(23)",
            "reduces to the Klein-Nishina cross section",
        ),
        scl_pdf("the PDF prints eq. 19 (p. 5)", 5, "(19)"),
    ]


@derivation("sc.sigma0nr")
def check_sigma0nr():
    """The page's eq. 24 is SCL19's. It is the series of eq. 23 to the
    total order 5 in omega_0 and p_0, with gamma_0 = (1 + p_0^2)^(1/2). The
    term without omega_0 is 1 at all p_0, the Thomson limit of SCL19's eq.
    19."""
    eq = L.display(r"\Sigma_0 = 1 - 2\omega_0 + \frac{26}{5}\omega_0^2")
    tex = rhs(eq)
    if not tex.endswith(r" + \ldots"):
        raise LookupError(f"no + ... at the end: {tex}")
    page = parse(tex.removesuffix(r" + \ldots"))
    paper = parse("".join(SCL_NR).lstrip("="))
    # Eq. 23 holds the logarithms of alpha_+-, of their ratio and of their
    # product, and Li2(1 - alpha_+-). Its largest prefactor is 1/omega_0^3.
    # So, with alpha_+- = 1 + u_+-, the series of ln(1 + u) and Li2(-u) to
    # u^9 give eq. 23 to omega_0^5.
    order = 9

    def ln1p(u):
        return sum((-1) ** (k + 1) * u**k / k for k in range(1, order + 1))

    def li2(z):
        return sum(z**k / sp.Integer(k) ** 2 for k in range(1, order + 1))

    ser = readme_sigma0().replace(
        lambda f: isinstance(f, sp.log),
        lambda f: sp.expand_log(f, force=True),
    )
    ser = ser.replace(
        lambda f: isinstance(f, sp.log), lambda f: ln1p(f.args[0] - 1)
    )
    ser = ser.replace(lambda f: isinstance(f, LI2), lambda f: li2(f.args[0]))
    ser = sp.expand(sp.series(sp.expand(ser), w0, 0, 6).removeO())
    g_of_p = sp.sqrt(1 + p0**2)
    coef = {}
    for (k,), c in sp.Poly(sp.expand(ser * w0**3), w0).terms():
        coef[k - 3] = sp.expand(
            sp.series(c.subs(g0, g_of_p), p0, 0, 6).removeO()
        )
    total = sum(c * w0**k for k, c in coef.items())
    kept = sum(
        t_
        for t_ in sp.Add.make_args(sp.expand(total))
        if sp.Poly(t_, w0, p0).total_degree() <= 5
    )
    low = [coef.get(-1, 0), sp.expand(coef.get(0, 0))]
    return [
        exact(
            "gamma_0 = (1 + p_0^2)^(1/2) gives the page's p_0",
            readme_p0().subs(g0, g_of_p) - p0,
        ),
        exact("the page's eq. 24 is SCL19's", page - paper),
        exact("eq. 23 to the total order 5 is the page's eq. 24", kept - page),
        exact("eq. 23 has no term in 1/omega_0", low[0]),
        exact("the term of eq. 23 without omega_0 is 1 at all p_0", low[1] - 1),
        found("SCL19 print eq. 24", SCL_TEX, *SCL_NR, SCL_NR_REST),
        scl_pdf("the PDF prints eq. 24 (p. 9)", 9, "(24)"),
    ]


@derivation("sc.doppler")
def check_doppler():
    """The page's P_D, t, t_m and support are SCL19's eq. 18 and the text
    after it: the parser reads both forms of P_D, with their absolute values
    on each side of t = 1. Its integral over omega is 1 (eq. 19) at the
    gamma_0 of each bin of the kernel. The page's eq. 23 goes to 1 for
    omega_0 -> 0."""
    PD, tm = readme_doppler()
    TX = tex_doppler()
    m = re.search(
        r"with \$t=(.*?)\$ and \$t_\{\\rm m\}=(.*?)=\(1\+\\beta_0\)",
        SCL_DOPPLER_T,
    )
    t_page = parse(rhs(L.inline(r"t = \omega/\omega_0")))
    support = L.inline(r"1/t_\mathrm{m} \lt t \lt t_\mathrm{m}")
    bins = slow_bins()
    kern = doppler_numeric()
    with mp.workdps(30):
        sig = []
        for j in bins:
            P, (lo, cusp, _, hi) = kern(mp.mpf(1), mp.e ** (mp.mpf(j) / 10))
            sig.append(abs(mp.quad(P, [lo, cusp, hi]) - 1))
    # (Sigma_0 - 1)/omega_0 of eq. 23 is the same number at omega_0 = 1e-10
    # and 1e-12, so Sigma_0 goes to 1 linearly.
    with mp.workdps(60):
        slopes = []
        for j in (bins[0], bins[-1]):
            g = mp.e ** (mp.mpf(j) / 10)
            slopes.append(
                [
                    (sigma0_numeric()(mp.mpf(x), g) - 1) / mp.mpf(x)
                    for x in ("1e-10", "1e-12")
                ]
            )
        eq23 = max(abs(a / b - 1) for a, b in slopes)
    return [
        *(
            exact(
                f"the page's P_D is SCL19's eq. 18 for t {side} 1",
                branch(PD, tv) - branch(TX, tv),
            )
            for side, tv in (("<", sp.Rational(1, 2)), (">", 2))
        ),
        exact("the page's t is SCL19's", t_page - parse(m.group(1))),
        exact("the page's t_m is SCL19's", tm - parse(m.group(2))),
        Result(
            "the page's support of P_D is SCL19's",
            r"$1/t_{\rm m}<t<t_{\rm m}$" in SCL_DOPPLER_T,
            support,
        ),
        Result(
            "the integral of the page's P_D over omega is 1 (eq. 19) at the "
            "gamma_0 of each bin of the kernel",
            max(sig) < mp.mpf("1e-25"),
            f"max |integral - 1| {mp.nstr(max(sig), 3)} at {len(sig)} bins",
        ),
        Result(
            "the page's eq. 23 goes to 1 for omega_0 -> 0, as omega_0",
            eq23 < mp.mpf("1e-3"),
            "(Sigma_0 - 1)/omega_0 at omega_0 = 1e-10 and 1e-12: "
            + "; ".join(f"{mp.nstr(a, 5)}, {mp.nstr(b, 5)}" for a, b in slopes),
        ),
        found(
            "SCL19 print eqs. 18 and 19, t, t_m, the support and what P_D "
            "leaves out",
            SCL_TEX,
            SCL_DOPPLER,
            SCL_DOPPLER_T,
            SCL_DOPPLER_LEFT,
            SCL_DOP,
        ),
        scl_pdf(
            "the PDF prints eqs. 18 and 19 (p. 5)",
            5,
            "(18)",
            "(19)",
            "The kernel is valid for",
        ),
    ]


@derivation("sc.doppler_code")
def check_doppler_code():
    """The page's second form of P_D, with its d_A to d_D, is the first, and
    t_m = (gamma_0 + p_0)^2 where gamma_0^2 - p_0^2 = 1. The page's ends of
    the support in omega are 1/t_m and t_m in t."""
    eq = L.display(r"P_\mathrm{D} = \frac{3}{8\omega_0}\left((1 + t)")
    ds = {f"d_{n}": parse(rhs(L.part(eq, f"d_{n} ="))) for n in "ABCD"}
    form = parse(
        unbar(rhs(L.part(eq, r"P_\mathrm{D} ="))), DOP_TOKENS | ds, ABS
    )
    PD, tm = readme_doppler()
    one = latex.sides(L.inline(r"(\gamma_0 - p_0)(\gamma_0 + p_0) = 1"))
    tm_sq = parse(rhs(L.inline(r"t_\mathrm{m} = (\gamma_0 + p_0)^2")))
    t_page = parse(rhs(L.inline(r"t = \omega/\omega_0")))
    ends = [
        parse(L.inline(s_), DOP_TOKENS)
        for s_ in (r"\omega_0/t_\mathrm{m}", r"\omega_0 t_\mathrm{m}")
    ]
    return [
        *(
            exact(
                f"the page's second form is its P_D for t {side} 1",
                branch(form, tv) - branch(PD, tv),
            )
            for side, tv in (("<", sp.Rational(1, 2)), (">", 2))
        ),
        exact(
            "(gamma_0 - p_0)(gamma_0 + p_0) = 1 for the page's p_0",
            (parse(one[0]) - parse(one[1])).subs(p0, readme_p0()),
        ),
        exact(
            "t_m = (gamma_0 + p_0)^2 for gamma_0^2 - p_0^2 = 1",
            (tm - tm_sq).subs(ON_SHELL),
        ),
        exact(
            "the lower end of the support is t = 1/t_m",
            t_page.subs(w, ends[0]) - 1 / TM_D,
        ),
        exact(
            "the upper end of the support is t = t_m",
            t_page.subs(w, ends[1]) - TM_D,
        ),
    ]


@derivation("sc.doppler_limit")
def check_doppler_limit():
    """The numbers behind the page's switch. P_D misses the page's kernel by
    the page's multiples of gamma_0 omega_0, most at the top end of the
    support. The largest term of G is the page's multiple of 1/omega_0, so
    the rounding of double precision leaves about 1e-15/omega_0. Both are at
    most the page's bound at the switch. The size 1e-15 itself is an
    estimate: the check only finds it between one and ten roundings of the
    largest term."""
    switch = r"(\d+) \\times 10\^\{(-\d+)\}"
    a, b = page_number(
        r"P = P_\\mathrm\{D\}\\quad\\text\{for\}\\quad\\gamma_0\\omega_0 "
        rf"\\lt {switch}\."
    )
    below = page_number(
        rf"Below \$\\gamma_0\\omega_0 = {switch}\$, `Kernel` therefore"
    )
    limit = int(a) * mp.mpf(10) ** int(b)
    t_lo, g_lo, t_hi, g_hi = page_number(
        r"its largest term is \$([\d.]+)/\\omega_0\$ at \$\\gamma_0\$ = "
        r"([\d.]+) and \$([\d.]+)/\\omega_0\$ at \$\\gamma_0\$ = ([\d.]+)\."
    )
    unit = page_number(
        r"rounds each number by up to \$([\d.]+ \\times 10\^\{-\d+\})\$ of"
    )
    loss = page_number(
        r"the general form loses up to about \$10\^\{(-\d+)\}/\\omega_0\$"
    )
    digits = page_number(r"with the exact kernel at (\d+) or more digits\.")
    c_lo, h_lo, c_hi, h_hi = page_number(
        r"The Doppler kernel misses the exact kernel by "
        r"\$([\d.]+)\\gamma_0\\omega_0\$ of its largest value at "
        r"\$\\gamma_0\$ = ([\d.]+), and by \$([\d.]+)\\gamma_0\\omega_0\$ at "
        r"\$\\gamma_0\$ = ([\d.]+)\. The error is largest at the top end of "
        r"the support\."
    )
    m, e = page_number(
        r"are both at most \$([\d.]+) \\times 10\^\{(-\d+)\}\$ of the largest"
    )
    bound = mp.mpf(m) * mp.mpf(10) ** int(e)
    step = mpq(grid_step())
    gs = [mp.exp(j * step) for j in slow_bins()]
    coef, top, at_switch = [], [], []
    for g in gs:
        d, t_at = doppler_error(1e-10, g, 200)
        coef.append(d / (g * mp.mpf(1e-10)))
        top.append(t_at)
        at_switch.append(doppler_error(limit / g, g, 200)[0])
    terms = [largest_term(1e-7, g, 400) for g in (gs[0], gs[-1])]
    lost = mp.mpf(10) ** int(loss)
    rounding = mp.mpf(2) ** -53
    general = max(lost * g / limit for g in gs)
    return [
        Result(
            "the page gives one switch, in the display and in the text",
            (a, b) == below,
            f"gamma_0 omega_0 = {mp.nstr(limit, 3)}",
        ),
        Result(
            "P_D misses the kernel by the page's multiples of gamma_0 omega_0",
            int(digits) == ERR_DPS
            and near(coef[0], c_lo)
            and near(coef[-1], c_hi)
            and near(gs[0], h_lo)
            and near(gs[-1], h_hi),
            f"{mp.nstr(coef[0], 4)} at gamma_0 = {mp.nstr(gs[0], 5)}, "
            f"{mp.nstr(coef[-1], 4)} at {mp.nstr(gs[-1], 5)}",
        ),
        Result(
            "the error of P_D is largest at the top end of the support",
            min(top) > mp.mpf("0.99"),
            f"min ln t / ln t_m at the largest error: {mp.nstr(min(top), 6)}",
        ),
        Result(
            "the largest term of G is the page's multiple of 1/omega_0",
            near(terms[0], t_lo)
            and near(terms[1], t_hi)
            and near(gs[0], g_lo)
            and near(gs[-1], g_hi),
            ", ".join(mp.nstr(v, 4) for v in terms),
        ),
        Result(
            "the page's rounding is that of double precision, 2^-53, and its "
            "loss is one to ten roundings of the largest term",
            near(rounding, unit)
            and rounding * max(terms) < lost < 10 * rounding * max(terms),
            f"2^-53 = {mp.nstr(rounding, 3)}",
        ),
        Result(
            "at the switch, both errors are at most the page's bound",
            max(at_switch) <= bound and general <= bound,
            f"P_D {mp.nstr(max(at_switch), 3)}, 1e-15/omega_0 "
            f"{mp.nstr(general, 3)}",
        ),
    ]


@derivation("sc.jones")
def check_jones():
    """BG70's eqs. 2.43 to 2.45, per photon, per unit omega and in units of
    sigma_T c, are the page's P_J. P_J is 0 at q = 1, and the page's upper end
    goes to 4 gamma_0^2 omega_0. The text of the scan garbles the formulas, so
    the check reads only the numbers of the equations and the sentences around
    them. No file shows that the transcription of f(E_1) is right, but its
    moment 1/3 (sc.jones_int) is the one that makes sigma_T c the rate."""
    eq = L.display(r"P_\mathrm{J}(\omega_0 \to \omega) = ")
    q_ = parse(rhs(L.part(eq, "q =")))
    page_q = L.part(eq, r"P_\mathrm{J}(\omega_0 \to \omega) =")
    page = parse(rhs(page_q), {"q": q_})
    eps1 = sp.Symbol("epsilon_1", positive=True)
    to_page = {gam_bg: g0, eps: w0, eps1: w}
    bg = (
        BG_RATE.subs(E1, BG_E1) * sp.diff(BG_E1, eps1) / (BG_SIGMA_T * c_bg)
    ).subs(to_page)
    top = parse(L.inline(r"4\gamma_0^2\omega_0/(1 + 4\gamma_0\omega_0)"))
    return [
        exact("BG70's eqs. 2.43 to 2.45 are the page's P_J", page - bg),
        exact(
            "the upper end is 4 gamma_0^2 omega_0 for gamma_0 omega_0 -> 0",
            sp.limit(top / (4 * g0**2 * w0), w0, 0) - 1,
        ),
        exact("P_J = 0 at q = 1", parse(rhs(page_q), {"q": sp.Integer(1)})),
        in_pdf(
            "the scan prints eqs. 2.42 to 2.45 and the words around them "
            "(p. 243)",
            BG_FILE,
            BG_PAGE,
            "(2.42)",
            "(2.43)",
            "(2 44)",
            "(2.45)",
            *BG_WORDS,
            first=BG_FIRST,
        ),
        in_pdf(
            "the scan states that the general kernel is Jones' and holds "
            "for gamma >> 1 (p. 243)",
            BG_FILE,
            BG_PAGE,
            BG_JONES,
            BG_GAMMA,
            "(2.48)",
            first=BG_FIRST,
        ),
    ]


@derivation("sc.jones_int")
def check_jones_int():
    """The integral of P_J from omega_0 to 4 gamma_0^2 omega_0 is the page's
    form. Over all q from 0 to 1, it is 1, as BG70's moment of f (1/3) gives.
    The part below q = a goes as 3a, and it is the page's number at gamma_0
    = e^0.2."""
    eq = L.display(r"\int_{\omega_0}^{4\gamma_0^2\omega_0}P_\mathrm{J}")
    a_ = parse(rhs(L.part(eq, "a =")))
    pj = L.display(r"P_\mathrm{J}(\omega_0 \to \omega) = ")
    q_ = parse(rhs(L.part(pj, "q =")))
    P_J = parse(
        rhs(L.part(pj, r"P_\mathrm{J}(\omega_0 \to \omega) =")), {"q": q_}
    )
    a = sp.Symbol("a", positive=True)
    form = parse(rhs(L.part(eq, r"\int_{\omega_0}")), {"a": a})
    lo_hi = latex.between(L.part(eq, r"\int_{\omega_0}"), r"\int_", "P")
    if lo_hi != r"{\omega_0}^{4\gamma_0^2\omega_0}":
        raise LookupError(f"not the page's limits: {lo_hi}")
    qs = sp.Symbol("q", positive=True)
    integral = sp.integrate(
        P_J.subs(w, 4 * g0**2 * w0 * qs) * 4 * g0**2 * w0,
        (qs, sp.Symbol("a_", positive=True), 1),
    )
    integral = integral.subs(sp.Symbol("a_", positive=True), a_)
    full = sp.integrate(
        P_J.subs(w, 4 * g0**2 * w0 * qs) * 4 * g0**2 * w0, (qs, 0, 1)
    )
    left, right = latex.sides(L.inline(r"3a = 3/(4\gamma_0^2)"))
    m = re.search(
        r"At \$\\gamma_0\$ = ([\d.]+), it is ([\d.]+)\.",
        L.line("it goes as $3a = 3/(4\\gamma_0^2)$"),
    )
    g = sp.exp(sp.Rational(2, 10))
    part = 1 - form.subs(a, a_.subs(g0, g))
    return [
        exact("the integral is the page's form", integral - form.subs(a, a_)),
        exact("the integral over q from 0 to 1 is 1", full - 1),
        exact(
            "BG70: the integral of f over E_1 from 0 to 1 is 1/3",
            sp.integrate(BG_F, (E1, 0, 1)) - sp.Rational(1, 3),
        ),
        exact(
            "the part below q = a goes as 3a",
            sp.limit((1 - form) / (3 * a), a, 0) - 1,
        ),
        exact(
            "3a = 3/(4 gamma_0^2)",
            parse(left, {"a": a_}) - parse(right),
        ),
        Result(
            "the part below q = a at gamma_0 = e^0.2 is the page's number",
            m is not None
            and rounds_to(sp.N(part, 20), m.group(2))
            and rounds_to(sp.N(g, 20), m.group(1)),
            f"{float(part):.4f} at gamma_0 = {float(g):.4f}",
        ),
    ]


def jones_terms():
    eq = L.display(r"\sum_{m \ge 1}3q_m\left(")
    qm, D, m_ = sp.symbols("q_m Delta m", positive=True)
    head = r"\sum_{m \ge 1}"
    term = parse(L.part(eq, head).removeprefix(head), {"q_m": qm, r"\Delta": D})
    qm_of = parse(rhs(L.part(eq, "q_m =")), {"m": m_, r"\Delta": D})
    return term, qm_of, (qm, D, m_)


def jones_sum(j, step):
    term, qm_of, (qm, D, m_) = jones_terms()
    f = sp.lambdify((qm, D), term, "mpmath")
    q = sp.lambdify((m_, g0, D), qm_of, "mpmath")
    with mp.workdps(30):
        g = mp.e ** (j * step)
        total, m = mp.mpf(0), 1
        while q(m, g, step) < 1:
            total += f(q(m, g, step), step)
            m += 1
    return total


@derivation("sc.jones_grid")
def check_jones_grid():
    """The page's sum is P_J at the photon grid points above omega_0, each
    with the width omega_m Delta of its bin. Its values at the page's grid
    points, and the integrals, are the page's table."""
    term, qm_of, (qm, D, m_) = jones_terms()
    pj = L.display(r"P_\mathrm{J}(\omega_0 \to \omega) = ")
    q_ = parse(rhs(L.part(pj, "q =")))
    P_J = parse(
        rhs(L.part(pj, r"P_\mathrm{J}(\omega_0 \to \omega) =")), {"q": q_}
    )
    wm = parse(
        rhs(L.inline(r"\omega_m = \omega_0 e^{m\Delta}")),
        {"m": m_, r"\Delta": D},
    )
    width = parse(L.inline(r"\omega_m\Delta"), {r"\omega_m": wm, r"\Delta": D})
    step = grid_step()
    js = [
        int(v)
        for v in page_number(r"with \$j\$ = ([\d, and]+):")
        .replace(" and", ",")
        .split(",")
    ]
    rows = L.table(r"| $\gamma_0$ | AM³ (the sum) | the integral | am3_mojo |")
    eq_int = L.display(r"\int_{\omega_0}^{4\gamma_0^2\omega_0}P_\mathrm{J}")
    a = sp.Symbol("a", positive=True)
    a_of = parse(rhs(L.part(eq_int, "a =")))
    form = parse(rhs(L.part(eq_int, r"\int_{\omega_0}")), {"a": a})
    table_ok, detail = len(rows) == len(js), []
    for j, row in zip(js, rows):
        g = sp.exp(j * step)
        s = jones_sum(j, mpq(step))
        integral = sp.N(form.subs(a, a_of.subs(g0, g)), 20)
        table_ok &= (
            rounds_to(sp.N(g, 20), row[0])
            and near(s, row[1])
            and rounds_to(integral, row[2])
            and row[3] == "1"
        )
        detail.append(f"{float(g):.4f}: {mp.nstr(s, 6)}, {float(integral):.6f}")
    return [
        exact(
            "the page's term is P_J omega_m Delta at the grid point omega_m",
            term.subs(qm, qm_of) - (P_J * width).subs(w, wm),
        ),
        exact("q_m is q at omega_m", qm_of - q_.subs(w, wm)),
        Result(
            "the table holds the sums and the integrals",
            table_ok,
            "; ".join(detail),
        ),
    ]


@derivation("sc.share")
def check_share():
    """The share 1 - f of the grid point omega_k is linear in omega between
    the two points. So the integral of the shares of the photons of a piece
    is the share of its mean energy, the page's identity. The shares keep the
    number and the energy. The page's two differences give the shares of the
    e+- at the energy gamma_0 + omega_0 - omega_m. At the lowest omega_0, the
    page's energy change and digits follow from its Doppler kernel. The
    page's bounds of the Float32 rounding follow from 2^-24."""
    eq = L.display(
        r"\int\left(1 - \frac{\omega - \omega_k}{\omega_{k+1} - \omega_k}"
    )
    wk, wk1, I0, I1, gk, gk1 = sp.symbols(
        "omega_k omega_k1 I_0 I_1 gamma_k gamma_k1", positive=True
    )
    tok = {
        r"\omega_{k+1}": wk1,
        r"\omega_k": wk,
        r"\gamma_{k+1}": gk1,
        r"\gamma_k": gk,
        r"\sigma_\mathrm{p}": I0,
        r"\omega_\mathrm{m}": I1 / I0,
    }
    left, right = latex.sides(eq)
    if not left.endswith(r"\right)P\thinspace d\omega"):
        raise LookupError(f"not the integral of the share times P: {left}")
    share = parse(latex.between(left, r"\int\left(", r"\right)P"), tok)
    # The integral of (c0 + c1 omega) P is c0 I0 + c1 I1.
    c1 = sp.diff(share, w)
    c0 = sp.expand(share - c1 * w)
    f_page = parse(
        rhs(
            L.inline(
                r"f = (\omega_\mathrm{m} - \omega_k)/(\omega_{k+1} - \omega_k)"
            )
        ),
        tok,
    )
    land = parse(L.text().split("rest of the energy, $")[1].split("$")[0], tok)
    far = parse(
        L.inline(r"(\gamma_0 - \gamma_k) + (\omega_0 - \omega_\mathrm{m})"),
        tok,
    )
    close = parse(
        L.inline(r"(\gamma_{k+1} - \gamma_0) - (\omega_0 - \omega_\mathrm{m})"),
        tok,
    )
    span = parse(L.inline(r"\gamma_{k+1} - \gamma_k"), tok)
    # The rounding of a sum near gamma_0 is half a spacing of the doubles
    # there.
    pho, lep, power, digits = page_number(
        r"For the photon bin (\d+) and the \$\\mathrm\{e\}\^\\pm\$ bin (\d+), "
        r"the energy change \$\\omega_0 - \\omega_\\mathrm\{m\}\$ is about "
        r"\$10\^\{(-\d+)\}\$\. In double precision, the sum \$\\gamma_0 \+ "
        r"\\omega_0 - \\omega_\\mathrm\{m\}\$ keeps only about (\d+) of its "
        r"digits\."
    )
    first = int(page_number(r"\$\\omega = e\^\{\(l - (\d+)\)\\Delta\}\$"))
    step = mpq(grid_step())
    with mp.workdps(30):
        w0v = mp.exp((int(pho) - first) * step)
        g0v = mp.exp(int(lep) * step)
        P, (lo, cusp, _, hi) = doppler_numeric()(w0v, g0v)
        change = mp.quad(lambda x: abs(w0v - x) * P(x), [lo, cusp, hi])
        kept = mp.log10(change / (math.ulp(float(g0v)) / 2))
    bits, about = page_number(
        r"The rounding changes an entry by at most \$2\^\{-(\d+)\}\$ of its "
        r"value, about \$(\d+ \\times 10\^\{-\d+\})\$\."
    )
    twice, balance = page_number(
        r"at most \$2 \\times 2\^\{-(\d+)\}\$ of the sum, about "
        r"\$([\d.]+ \\times 10\^\{-\d+\})\$\."
    )

    def as_f32(v):
        return struct.unpack("f", struct.pack("f", v))[0]

    # The Float32 numbers next to 1 are 2^-23 apart, so the nearest one is at
    # most 2^-24 of the value away.
    ulp = as_f32(1 + 2.0**-23) == 1 + 2.0**-23 and as_f32(1 + 2.0**-24) == 1
    return [
        exact(
            "the integral of the shares is the share of the mean energy",
            c0 * I0 + c1 * I1 - parse(right, tok),
        ),
        exact(
            "the page's f is 1 minus the share",
            1 - share.subs(w, I1 / I0) - f_page,
        ),
        exact(
            "the shares 1 - f and f keep the energy",
            (1 - f_page) * wk + f_page * wk1 - I1 / I0,
        ),
        exact(
            "the first difference over the step is the share of gamma_(k+1)",
            far / span - (land - gk) / (gk1 - gk),
        ),
        exact(
            "the second difference over the step is the share of gamma_k",
            close / span - (gk1 - land) / (gk1 - gk),
        ),
        Result(
            "at the lowest omega_0, the mean energy change and the digits that "
            "the sum keeps are the page's, for P_D",
            round(float(mp.log10(change))) == int(power)
            and round(float(kept)) == int(digits),
            f"mean |omega_0 - omega| {mp.nstr(change, 3)}, "
            f"{mp.nstr(kept, 3)} digits",
        ),
        Result(
            "Float32 rounds an entry by at most 2^-24 of its value, and twice "
            "this bounds the energy balance of a row, the page's numbers",
            ulp
            and int(bits) == int(twice) == 24
            and rounds_to(sp.Rational(1, 2**24), about)
            and rounds_to(sp.Rational(2, 2**24), balance),
            f"2^-24 = {2.0**-24:.3g}",
        ),
    ]


@derivation("sc.edge")
def check_edge():
    """The page's d omega = 2 v dv follows from omega = omega_e +- v^2, and a
    kernel that goes as the square root of the distance from the edge becomes
    a polynomial in v. A Gauss-Legendre rule of the page's 4 nodes integrates
    the powers up to the page's degree exactly, and not the next one. At
    omega_t, the page's p and kernel go as the square root. Near omega_c, the
    slope of the page's kernel changes as the page says."""
    eq = L.display(r"\omega = \omega_\mathrm{e} \pm v^2")
    v, e_, c_ = sp.symbols("v omega_e c", positive=True)
    tok = {r"\omega_\mathrm{e}": e_, "v": v}
    above_e, below_e = (
        parse(rhs(L.part(eq, r"\omega =")), tok, sign=s) for s in (1, -1)
    )
    dw = parse(rhs(L.part(eq, r"d\omega =")).replace(r"\thinspace dv", ""), tok)
    powers = L.inline(r"P\thinspace d\omega \propto 2v^2\thinspace dv")
    poly = parse(powers.split(r"\propto")[1].replace(r"\thinspace dv", ""), tok)
    nodes, degree = page_number(
        r"A rule of (\d+) nodes integrates the polynomials up to the degree "
        r"(\d+) exactly\."
    )
    x = sp.Symbol("x")
    n, deg = int(nodes), int(degree)
    rule = sp.Poly(sp.legendre(n, x), x)
    # The rule is exact for x^k if x^k, reduced modulo the polynomial whose
    # roots are the nodes, keeps its integral.
    misses = [
        sp.integrate(
            x**k - sp.rem(sp.Poly(x**k, x), rule).as_expr(), (x, -1, 1)
        )
        for k in range(deg + 2)
    ]
    wt = readme_limits()[2]
    delta = sp.Symbol("delta", positive=True)
    p_top = (readme_p() ** 2).subs(w, wt - delta).subs(p0, readme_p0())
    ratios = []
    with mp.workdps(40):
        for w0v, g0v in (
            (mp.mpf("0.5"), mp.e ** mp.mpf("0.9")),
            (mp.mpf("3"), mp.e ** mp.mpf("2.3")),
        ):
            P, (_, _, _, hi) = readme_kernel(w0v, g0v)
            r1, r2 = (
                P(hi - d) / mp.sqrt(d)
                for d in (mp.mpf("1e-12"), mp.mpf("1e-16"))
            )
            ratios.append(abs(r1 / r2 - 1))
    g_p, w_p, s1, f1, s2, f2, s3, f3 = page_number(
        r"For \$\\gamma_0\$ = ([\d.]+) and \$\\omega_0\$ = ([\d.]+), "
        r"\$P/\(\\omega_\\mathrm\{c\} - \\omega\)\$ is ([\d.]+) at ([\d.]+) "
        r"of the support below \$\\omega_\\mathrm\{c\}\$\. It is ([\d.]+) at "
        r"\$10\^\{(-\d+)\}\$ and ([\d.]+) at \$10\^\{(-\d+)\}\$ of the "
        r"support\."
    )
    with mp.workdps(50):
        g0v, w0v = mp.e ** mp.mpf("0.7"), mp.e ** mp.mpf("-1.1")
        P, (lo_v, _, b2, hi) = readme_kernel(w0v, g0v)

        def slope(frac):
            d = (hi - lo_v) * mp.mpf(frac)
            return P(b2 - d) / d

        vals = [slope(f_) for f_ in (f1, "1e" + f2, "1e" + f3)]
        end = slope("1e-7")
    return [
        exact("d omega = 2 v dv above the edge", sp.diff(above_e, v) - dw),
        exact("d omega = -2 v dv below the edge", sp.diff(below_e, v) + dw),
        exact(
            "P d omega for P = |omega - omega_e|^(1/2) is the page's 2 v^2 dv",
            sp.sqrt(above_e - e_) * dw - poly,
        ),
        Result(
            "a Gauss-Legendre rule of the page's nodes is exact to the page's "
            "degree, and not beyond",
            all(m == 0 for m in misses[:-1]) and misses[-1] != 0,
            f"{n} nodes, degree {deg}",
        ),
        exact(
            "p^2 = delta (delta + 2) at omega = omega_t - delta",
            sp.expand(p_top - delta * (delta + 2)),
        ),
        Result(
            "the kernel goes as the square root of omega_t - omega",
            max(ratios) < mp.mpf("1e-3"),
            f"P / sqrt(delta) at 1e-12 and 1e-16 differ by "
            f"{mp.nstr(max(ratios), 3)}",
        ),
        Result(
            "near omega_c, the slope of the kernel changes tenfold, as the page "
            "says",
            b2 == hi
            and near(g0v, g_p)
            and near(w0v, w_p)
            and all(near(a, b) for a, b in zip(vals, (s1, s2, s3)))
            and round(float(vals[2] / vals[0])) == 10
            and abs(end / vals[2] - 1) < mp.mpf("0.01"),
            f"P/(w_c - w): {', '.join(mp.nstr(v_, 5) for v_ in vals)}; "
            f"at 1e-7: {mp.nstr(end, 5)}",
        ),
    ]


@derivation("sc.cool")
def check_cool():
    """The page's d ln gamma/dt is the mean rate of the moves to the next bins
    over gamma_j. In steps down of gamma_j - gamma_(j-1), it is that rate
    over the step times 1 - e^-Delta, because gamma_(j-1) = gamma_j e^-Delta.
    The page's numbers of the bins follow from gamma = e^(j Delta). The kicks
    of the cold e+- keep their number, and phi is the mean of the store over
    the step."""
    eq = L.display(r"\frac{d\ln\gamma}{dt} = ")
    ru, rd, gj, D = sp.symbols("r_up r_down gamma_j Delta", positive=True)
    tok = {
        r"r_\uparrow": ru,
        r"r_\downarrow": rd,
        r"\gamma_{j+1}": gj * sp.exp(D),
        r"\gamma_{j-1}": gj * sp.exp(-D),
        r"\gamma_j": gj,
        r"\Delta": D,
    }
    page = parse(rhs(eq), tok)
    net = ru * (gj * sp.exp(D) - gj) - rd * (gj - gj * sp.exp(-D))
    down, drop = latex.sides(
        L.inline(r"\gamma_j - \gamma_{j-1} = \gamma_j(1 - e^{-\Delta})")
    )
    factor = parse(L.text().split("and multiplied by $")[1].split("$")[0], tok)
    step = grid_step()
    first, js = slow_bins().start, slow_bins().stop
    slow, g_js, g_first, g_last = page_number(
        r"at or above \$\\gamma_0 = (\d+)\$ \(`GAMMA_SLOW`\): \$j_s = \d+\$, "
        r"at \$\\gamma_0\$ = ([\d.]+)\. So the exact kernel takes the bins from "
        r"\$\\gamma_0\$ = ([\d.]+) to ([\d.]+),"
    )
    cold = page_number(
        r"The \$\\mathrm\{e\}\^\\pm\$ below the grid, \$\\gamma \\lt ([\d.]+)\$"
    )

    def at(j):
        return sp.N(sp.exp(j * step), 20)

    x, t_, r_, n_ = sp.symbols("x t r_k n_c", positive=True)
    phi = parse(rhs(L.inline(r"\phi = (1 - e^{-x})/x")), {"x": x})
    share = parse(L.inline(r"1 - e^{-x}"), {"x": x})
    T = sp.Symbol("delta_t", positive=True)
    kick_tok = {r"r_\mathrm{k}": r_, r"\delta t": T, "t": t_}
    x_page = parse(rhs(L.inline(r"x = r_\mathrm{k}\delta t")), kick_tok)
    store = n_ * parse(L.inline(r"e^{-r_\mathrm{k}t}"), kick_tok)
    return [
        exact(
            "the page's rate is the mean change over gamma_j", page - net / gj
        ),
        exact(
            "gamma_j - gamma_(j-1) = gamma_j (1 - e^-Delta)",
            parse(down, tok) - parse(drop, tok),
        ),
        exact(
            "the mean change over gamma_j - gamma_(j-1), times the page's "
            "factor, is the page's rate",
            net / parse(down, tok) * factor - page,
        ),
        Result(
            "j_s, the bins of the exact kernel and the cold e+- are the page's",
            at(js - 1) < int(slow) <= at(js)
            and rounds_to(at(js), g_js)
            and rounds_to(at(first), g_first)
            and rounds_to(at(js - 1), g_last)
            and rounds_to(at(first - sp.Rational(1, 2)), cold),
            f"j_s = {js} at {float(at(js)):.2f}; bins {first} to {js - 1}",
        ),
        exact(
            "the kicked share of the store is the page's",
            (n_ - store.subs(t_, T)) / n_ - share.subs(x, x_page),
        ),
        exact(
            "phi is the mean of the store over the step",
            sp.integrate(store, (t_, 0, T)) / (n_ * T) - phi.subs(x, x_page),
        ),
        exact(
            "the source r_k phi n_c over the step is the kicked share of n_c",
            (r_ * phi * n_ * T - share * n_).subs(x, x_page),
        ),
        exact("phi is 1 at x = 0", sp.limit(phi, x, 0) - 1),
    ]


@functools.cache
def held_page():
    s = dict(
        zip(
            ("x", "T", "t"),
            sp.symbols("x delta_t t", positive=True),
        )
    )
    s |= dict(
        zip(
            ("n0", "n1", "F0", "g"),
            sp.symbols("n_0 n_1 F_0 g", real=True),
        )
    )
    phi = [parse(rhs(L.inline(tex)), {"x": s["x"]}) for tex in PHI_TEX]
    tok = {
        "n_{0,j}": s["n0"],
        "n_{1,j}": s["n1"],
        r"\phi_1": phi[0],
        r"\phi_2": phi[1],
        r"\phi_3": phi[2],
        "g": s["g"],
        r"\delta t": s["T"],
        "x": s["x"],
        "F_0": s["F0"],
    }
    eq = L.display(r"I_j = \delta t\left(n_{0,j}\phi_1")
    end = L.inline(r"n_{1,j} = n_{0,j}e^{-x} + (F_0\phi_1 + g\phi_2)\delta t")
    return s, phi, tok, parse(rhs(eq).rstrip("."), tok), parse(rhs(end), tok)


@derivation("sc.split")
def check_split():
    """The moves take R_j n of the bin j per unit time, and all its losses r_j
    n. So over a step the moves take the share R_j / r_j of the loss, whatever
    the density does. This share is the page's D_j, with the page's r_j and
    k_j. The source and the inflow of a bin can change linearly in the step
    (sc.held). Then the page's loss L_j, with the inflow, is r_j times the
    integral of the density."""
    R_, L_, a_, A_, D_, k_, q_ = sp.symbols("R L a A Delta k q", positive=True)
    tok = {
        r"\vert A_j\vert": A_,
        "R_j": R_,
        "L_j": L_,
        "a_j": a_,
        "k_j": k_,
        r"\Delta": D_,
    }
    page = parse(rhs(L.display(r"D_j = \frac{R_jL_j}{a_j + R_j")), tok)
    k_page = parse(
        rhs(L.inline(r"k_j = \vert A_j\vert/(1 - e^{-\Delta})")), tok
    )
    r_page = parse(rhs(L.inline(r"r_j = a_j + R_j + k_j")), tok)
    s, _, held_tok, I_j, end = held_page()
    # F_0 + g t / dt is the source q with the inflow: over the step, the
    # inflow is the rest of its integral.
    inflow = (s["F0"] + s["g"] / 2) * s["T"] - q_ * s["T"]
    lost = parse(
        rhs(L.inline(r"L_j = n_{0,j} - n_{1,j} + q_j\delta t")),
        held_tok | {"q_j": q_},
    )
    return [
        exact(
            "D_j is the share R_j / r_j of the loss",
            page - R_ * L_ / r_page.subs(k_, k_page),
        ),
        exact(
            "the loss with the inflow is r_j I_j",
            (lost + inflow - s["x"] / s["T"] * I_j).subs(s["n1"], end),
        ),
    ]


PHI_TEX = (
    r"\phi_1 = (1 - e^{-x})/x",
    r"\phi_2 = (x - 1 + e^{-x})/x^2",
    r"\phi_3 = (x^2/2 - x + 1 - e^{-x})/x^3",
)


@derivation("sc.held")
def check_held():
    """The page's integral of the density of a bin over the step: the
    solution of dn/dt = -r n + F_0 + g t / dt, with x = r dt, ends at the
    page's n_1, and its integral with F_0 from n_1 is I_j. I_j is linear in
    the densities and g, so the shares of the components add up to 1. With
    g = 0, I_j is at least 0 for densities at least 0, and in a steady state
    it is n_0 dt. Where an empty bin starts to fill linearly, I_j with g = 0
    is 3/2 to 2 times the integral."""
    s, phi, tok, page, end = held_page()
    x, T, t, n0_, n1_, F0, g_ = (
        s[k] for k in ("x", "T", "t", "n0", "n1", "F0", "g")
    )
    r = sp.Symbol("r", positive=True)
    n_t = (
        n0_ * sp.exp(-r * t)
        + F0 * t * phi[0].subs(x, r * t)
        + g_ / T * t**2 * phi[1].subs(x, r * t)
    )
    inflow = parse(L.inline(r"F_0 + gt/\delta t"), tok | {"t": t})
    n_end = n_t.subs(t, T).subs(r, x / T)
    held = sp.integrate(n_t, (t, 0, T)).subs(r, x / T)
    f0 = sp.solve(sp.Eq(n1_, n_end), F0)[0]
    k_, n0u, n1u = sp.symbols("k n0_up n1_up", real=True)
    g_page = parse(
        rhs(L.inline(r"g = k_{j+1}(n_{1,j+1} - n_{0,j+1})")),
        {"k_{j+1}": k_, "n_{1,j+1}": n1u, "n_{0,j+1}": n0u},
    )
    above = n0u + (n1u - n0u) * t / T
    # With g = 0, the numerators of the factors of n_0 and n_1 are 0 at
    # x = 0. They rise, because their derivatives are x e^-x and 1 - e^-x.
    flat = sp.expand((page / T).subs(g_, 0))
    page_n0 = parse(L.inline(r"(1 - (1 + x)e^{-x})/(x^2\phi_1)"), tok)
    page_n1 = parse(L.inline(r"\phi_2/\phi_1"), tok)
    h0 = 1 - (1 + x) * sp.exp(-x)
    h1 = x - 1 + sp.exp(-x)
    front = {n0_: 0, F0: 0}
    ratio = sp.simplify(
        page.subs({g_: 0, n1_: n_end}).subs(front) / held.subs(front)
    )
    limits = (sp.limit(ratio, x, 0), sp.limit(ratio, x, sp.oo))
    low, high = page_number(
        r"comes out (\d/\d) to (\d) times too large, from small to large"
    )
    with mp.workdps(60):
        f = sp.lambdify(x, ratio, "mpmath")
        values = [f(mp.mpf(10) ** (mp.mpf(e) / 4)) for e in range(-24, 25)]
    rising = all(b > a for a, b in zip(values, values[1:]))
    return [
        exact(
            "n_0 e^-rt + F_0 t phi_1(rt) + g t^2 phi_2(rt) / dt of the page's "
            "phi solves dn/dt = -r n + F_0 + g t / dt",
            sp.diff(n_t, t) + r * n_t - inflow,
        ),
        exact("it starts at n_0", sp.limit(n_t, t, 0) - n0_),
        exact("it ends at the page's n_1", n_end - end),
        exact(
            "with F_0 from n_1, its integral over the step is the page's I_j",
            held.subs(F0, f0) - page,
        ),
        exact(
            "the page's g is the change of the inflow k n of the bin above, "
            "where its density changes linearly",
            sp.diff(k_ * above, t) * T - g_page,
        ),
        exact(
            "I_j is linear in n_0, n_1 and g, so the shares add up to 1",
            page - sum(v * sp.diff(sp.expand(page), v) for v in (n0_, n1_, g_)),
        ),
        exact(
            "with g = 0, the factor of n_0 is the page's",
            flat.coeff(n0_) - page_n0,
        ),
        exact(
            "with g = 0, the factor of n_1 is the page's",
            flat.coeff(n1_) - page_n1,
        ),
        Result(
            "both factors are at least 0: their numerators start at 0 and "
            "rise with x",
            h0.subs(x, 0) == h1.subs(x, 0) == 0
            and sp.simplify(sp.diff(h0, x) - x * sp.exp(-x)) == 0
            and sp.simplify(sp.diff(h1, x) - (1 - sp.exp(-x))) == 0
            and sp.simplify(page_n0 * x**2 * phi[0] - h0) == 0
            and sp.simplify(phi[1] * x**2 - h1) == 0,
            "1 - (1 + x) e^-x and x - 1 + e^-x",
        ),
        exact(
            "in a steady state, n_1 = n_0 and g = 0, I_j is n_0 dt, so the "
            "local estimate r_j I_j is exact",
            page.subs({n1_: n0_, g_: 0}) - n0_ * T,
        ),
        Result(
            "where an empty bin starts to fill linearly, I_j with g = 0 is "
            "3/2 to 2 times the integral, from small to large x",
            limits == (sp.Rational(low), sp.Integer(high)) and rising,
            f"limits {limits}, rising from x = 1e-6 to 1e6",
        ),
    ]


def moving_model(seed, rho=None, steady=False):
    """The model uses exact fractions. Its step is a backward-Euler step of
    the rates, n_1 = S (n_0 + q dt). This step is linear in its source, and
    its loss splits in the ratio of the rates, as the page asks of a step."""
    rnd = random.Random(seed)

    def frac():
        return sp.Rational(rnd.randint(1, 1000), 1000)

    n = 6
    R = [3 * frac() for _ in range(n - 1)] + [sp.Integer(0)]
    dt = sp.Rational(rnd.randint(1, 30), 3) if rho is None else rho / max(R)
    a, k = [frac() for _ in range(n)], [frac() for _ in range(n)]
    shares, b = sp.zeros(n, n), [sp.Integer(0)] * n
    for j in range(n - 1):
        raw = [sp.Integer(0) if i == j else frac() for i in range(n)]
        low = frac()
        for i in range(n):
            shares[i, j] = raw[i] / (sum(raw) + low)
        b[j] = low / (sum(raw) + low)
    rates = sp.diag(*[a[i] + R[i] + k[i] for i in range(n)])
    for i in range(n - 1):
        rates[i, i + 1] = -k[i + 1]
    q = sp.Matrix([frac() for _ in range(n)])
    m = {
        "n": n,
        "R": R,
        "a": a,
        "k": k,
        "b": b,
        "dt": dt,
        "q": q,
        "shares": shares,
        "S": (sp.eye(n) + rates * dt).inv(),
        # The direct solution needs the rates with the moves as gains too.
        "full": rates - shares * sp.diag(*R),
    }
    m["n0"] = (
        m["full"].inv() * q if steady else sp.Matrix([frac() for _ in range(n)])
    )
    return m


@functools.cache
def page_split():
    R_, L_, a_, k_ = sp.symbols("R L a k")
    tex = rhs(L.display(r"D_j = \frac{R_jL_j}{a_j + R_j"))
    k_tex = rhs(L.inline(r"k_j = \vert A_j\vert/(1 - e^{-\Delta})"))
    if k_tex not in tex:
        raise LookupError(f"no k_j in D_j: {tex}")
    expr = parse(
        tex.replace(k_tex, "k_j"),
        {"R_j": R_, "L_j": L_, "a_j": a_, "k_j": k_},
    )
    return sp.lambdify((R_, L_, a_, k_), expr, "sympy")


def moves_out(m, n0, n1, g):
    D, inflow = sp.zeros(m["n"], 1), sp.Integer(0)
    for j in reversed(range(m["n"])):
        R, a, k = m["R"][j], m["a"][j], m["k"][j]
        lost = n0[j] - n1[j] + g[j] * m["dt"] + inflow
        D[j] = page_split()(R, lost, a, k)
        inflow = lost * k / (a + R + k)
    return D


def solved_moves(m):
    n, dt, none = m["n"], m["dt"], sp.zeros(m["n"], 1)
    u = m["S"] * (m["n0"] + m["q"] * dt)
    v = m["S"] * m["shares"] * dt
    W = sp.zeros(n, n)
    for k in range(n):
        W[:, k] = moves_out(m, none, v[:, k], m["shares"][:, k]) / dt
    z_u = moves_out(m, m["n0"], u, m["q"]) / dt
    z = (sp.eye(n) - W).LUsolve(z_u)
    return W, z, u + v * z


@derivation("sc.moves")
def check_moves():
    """The page's closed form of the step with the moves, in exact fractions
    on a model whose step is linear and whose loss splits exactly
    (moving_model): it is the step with the moves as gains of their target
    bins, the moves take R_j n_(1,j) out of the bin j, and the number of the
    e+- changes only by the sources, the sinks, and what leaves the grid. The
    columns of W add up to less than 1 - b_k, and to at most rho (1 - b_k).
    A W >= 0 whose columns add up to less than 1 has (1 - W)^-1 >= 0, so no z
    is below 0. The page's bound of a column is the mean over the step of the
    chance that the moves take an e+- out. It holds for chains of bins whose
    step is exact in time, and one bin with the moves alone reaches it."""
    eq_n1 = L.display(r"n_1 = u + \sum_jz_jv_j")
    parts = latex.parts(L.display(r"(1 - W)\thinspace z = z_u"))
    same = out = kept = cols_ok = inverse_ok = True
    worst_col, seeds = sp.Integer(0), range(8)
    for seed in seeds:
        m = moving_model(seed, rho=sp.Rational(1, 30) if seed >= 5 else None)
        n, dt = m["n"], m["dt"]
        W, z, n1 = solved_moves(m)
        direct = (sp.eye(n) + m["full"] * dt).inv() * (m["n0"] + m["q"] * dt)
        same = same and n1 == direct
        out = out and all(z[j] == m["R"][j] * n1[j] for j in range(n))
        gone = (
            sum(m["a"][j] * n1[j] + z[j] * m["b"][j] for j in range(n))
            + m["k"][0] * n1[0]
        )
        kept = kept and sum(n1) - sum(m["n0"]) == (sum(m["q"]) - gone) * dt
        rho = max(m["R"]) * dt
        for j in range(n - 1):
            col, limit = sum(W[:, j]), 1 - m["b"][j]
            cols_ok = cols_ok and 0 < col < limit and col <= rho * limit
            worst_col = max(worst_col, col)
        inverse_ok = (
            inverse_ok
            and min((sp.eye(n) - W).inv()) >= 0
            and min(W) >= 0
            and min(z) >= 0
        )
    rnd = random.Random(11)
    for _ in range(20):
        n = rnd.randint(2, 6)
        W = sp.Matrix(n, n, lambda i, j: sp.Rational(rnd.randint(1, 9), 10))
        for j in range(n):
            W[:, j] *= sp.Rational(rnd.randint(50, 99), 100) / sum(W[:, j])
        inverse_ok = inverse_ok and min((sp.eye(n) - W).inv()) >= 0
    rho_s, t_s, dt_s, b_s = sp.symbols("rho t delta_t b_k", positive=True)
    extra = {r"\rho": rho_s, r"\delta t": dt_s, "t": t_s, "b_k": b_s}
    chance = parse(L.inline(r"1 - e^{-\rho(1 - t/\delta t)}"), extra)
    mean = parse(L.inline(r"1 - (1 - e^{-\rho})/\rho"), extra)
    bound = parse(L.inline(r"(1 - b_k)(1 - (1 - e^{-\rho})/\rho)"), extra)
    # The source s is even in the step (dt = 1), so the integral of the
    # densities over the step is A^-1 (A^-1 (e^A - 1) - 1) s.
    rnd = random.Random(23)
    chains_ok, worst, alone = True, mp.mpf(0), None
    n_chains = 60
    with mp.workdps(40):
        for case in range(n_chains + 1):
            one_bin = case == n_chains
            n = 1 if one_bin else rnd.randint(1, 5)
            a = [0 if one_bin else rnd.uniform(0, 2) for _ in range(n)]
            R = [mp.mpf(10) ** rnd.uniform(-2, 2) for _ in range(n)]
            k = [0 if one_bin else rnd.uniform(0, 5) for _ in range(n)]
            s = mp.matrix([mp.mpf(rnd.uniform(0.1, 1)) for _ in range(n)])
            M = mp.zeros(n, n)
            for j in range(n):
                M[j, j] = -(a[j] + R[j] + k[j])
                if j + 1 < n:
                    M[j, j + 1] = k[j + 1]
            Mi, one = mp.inverse(M), mp.eye(n)
            held = Mi * (Mi * (mp.expm(M) - one) - one) * s
            share = sum(R[j] * held[j] for j in range(n)) / sum(s)
            rho = max(R)
            share /= 1 - (1 - mp.exp(-rho)) / rho
            if one_bin:
                alone = abs(share - 1)
            else:
                chains_ok = chains_ok and share <= 1
                worst = max(worst, share)
    return [
        Result(
            "the page's step and equations are those of the model",
            rhs(eq_n1) == r"u + \sum_jz_jv_j."
            and [rhs(x_) for x_ in parts]
            == [
                "z_u",
                r"\frac{D_j(v_k)}{\delta t}",
                r"\frac{D_j(u)}{\delta t}",
            ],
            f"{eq_n1}; {'; '.join(parts)}",
        ),
        Result(
            "u + sum z v, with z of (1 - W) z = z_u and the page's D_j, is the "
            "step with the moves as gains of their target bins",
            same,
            f"{len(seeds)} models of 6 bins, exact",
        ),
        Result("the moves take R_j n_(1,j) out of the bin j", out, "exact"),
        Result(
            "the number of the e+- changes only by the sources, the sinks, the "
            "cooling and the moves below the grid",
            kept,
            "exact",
        ),
        Result(
            "a column of W adds up to less than 1 - b_k, and to at most "
            "rho (1 - b_k)",
            cols_ok,
            f"largest column sum {float(worst_col):.4f}",
        ),
        Result(
            "W, (1 - W)^-1 and z have no entry below 0, as for any W >= 0 "
            "whose columns add up to less than 1",
            inverse_ok,
            f"{len(seeds)} models and 20 random matrices, exact",
        ),
        exact(
            "the page's mean chance is the mean of 1 - e^-(rho (1 - t/dt)) "
            "over the step",
            sp.integrate(chance, (t_s, 0, dt_s)) / dt_s - mean,
        ),
        exact("the page's bound is 1 - b_k times it", bound - (1 - b_s) * mean),
        Result(
            "the mean chance goes from 0 to 1 and stays below 1",
            sp.limit(mean, rho_s, 0) == 0
            and sp.limit(mean, rho_s, sp.oo) == 1
            and all(
                0 < mean.subs(rho_s, r_) < 1
                for r_ in (sp.Rational(1, 1000), 1, 10**6)
            ),
            str(mean),
        ),
        Result(
            "the moves of chains whose step is exact in time stay within the "
            "bound, and one bin with the moves alone reaches it",
            chains_ok and alone < mp.mpf(10) ** -30,
            f"{n_chains} chains, largest moves / bound {mp.nstr(worst, 4)}",
        ),
    ]


@derivation("sc.settle")
def check_settle():
    """The page's first way: the guess z_j = c_j R_j n_(0,j), one step with
    its source, and the correction d_j = (D_j - z_j dt)(1 - b_j). The moves
    out of a bin add up as the page says, so the step keeps the number of the
    e+-. On the models of sc.moves with rho <= 0.1, the rate D/dt of the
    step's moves differs from the solution z* by W (z - z*). This difference
    is at most rho times the error of the guess. In a steady state, the ratio
    of the last step makes the guess the solution, with d = 0."""
    parts = latex.parts(L.display(r"z_j = c_jR_jn_{0,j}"))
    z_, c_, R_, n_, D_, t_, b_, d_ = sp.symbols(
        "z c R n_0 D delta_t b d", positive=True
    )
    tok = {
        "z_j": z_,
        "c_j": c_,
        "R_j": R_,
        "n_{0,j}": n_,
        "D_j": D_,
        r"\delta t": t_,
        "b_j": b_,
        "d_j": d_,
    }
    guess = sp.lambdify((c_, R_, n_), parse(rhs(parts[0]), tok), "sympy")
    settle = parse(rhs(parts[1]).rstrip("."), tok)
    back = sp.lambdify((D_, z_, t_, b_), settle, "sympy")
    adds = latex.sides(L.inline(r"D_j = z_j(1 - b_j)\delta t + D_jb_j + d_j"))

    def first_way(m, c):
        n, dt = range(m["n"]), m["dt"]
        z = sp.Matrix([guess(c[j], m["R"][j], m["n0"][j]) for j in n])
        g = m["q"] + m["shares"] * z
        n1 = m["S"] * (m["n0"] + g * dt)
        D = moves_out(m, m["n0"], n1, g)
        d = sp.Matrix([back(D[j], z[j], dt, m["b"][j]) for j in n])
        return z, D, d, n1

    number_ok = error_ok = steady_ok = True
    worst = sp.Integer(0)
    for seed in range(20, 26):
        rnd = random.Random(seed + 100)
        m = moving_model(seed, rho=sp.Rational(rnd.randint(1, 10), 100))
        n, dt = range(m["n"]), m["dt"]
        c = [sp.Rational(rnd.randint(25, 400), 100) for _ in n]
        z, D, d, n1 = first_way(m, c)
        gone = sum(m["a"][j] * n1[j] for j in n) + m["k"][0] * n1[0]
        number_ok = number_ok and sum(n1 + d) - sum(m["n0"]) == (
            sum(m["q"]) - gone
        ) * dt - sum(D[j] * m["b"][j] for j in n)
        W, zs, _ = solved_moves(m)
        miss = D / dt - zs
        error = sum(abs(v) for v in z - zs)
        ratio = sum(abs(v) for v in miss) / (max(m["R"]) * dt * error)
        error_ok = error_ok and miss == W * (z - zs) and ratio <= 1
        worst = max(worst, ratio)
    for seed in range(30, 33):
        m = moving_model(seed, rho=sp.Rational(1, 10), steady=True)
        zs = solved_moves(m)[1]
        c = [
            zs[j] / (m["R"][j] * m["n0"][j]) if m["R"][j] else sp.Integer(1)
            for j in range(m["n"])
        ]
        z, D, d, n1 = first_way(m, c)
        steady_ok = (
            steady_ok
            and z == zs == D / m["dt"]
            and d == sp.zeros(m["n"], 1)
            and n1 == m["n0"]
        )
    return [
        exact(
            "the e+- that the step moves out of a bin add up: "
            "D_j = z_j (1 - b_j) dt + D_j b_j + d_j",
            parse(adds[1], tok).subs(d_, settle) - parse(adds[0], tok),
        ),
        Result(
            "the first way keeps the number of the e+-: it changes only by the "
            "sources, the sinks, the cooling and the moves below the grid",
            number_ok,
            "6 models with rho from 0.01 to 0.1, exact",
        ),
        Result(
            "D/dt - z* = W (z - z*), at most rho times the error of the guess",
            error_ok,
            f"largest ratio to rho times the error {float(worst):.3f}",
        ),
        Result(
            "in a steady state, the ratio of the last step makes the guess "
            "the solution: d = 0, and the density stays",
            steady_ok,
            "3 models, exact",
        ),
    ]


@derivation("sc.far")
def check_far():
    """The page's recursion s_q(b) = x_1^(q+1) s_q(b+1) + n_b, from the top
    bin down, gives the sums of x_(l-b)^(q+1) n_l over l >= b, with the page's
    x_i = e^(-i Delta): exact polynomials in x_1."""
    tex = rhs(L.display(r"s_q(b) = x_1^{q+1}s_q(b + 1) + n_b")).rstrip(".")
    x1, after, n_b = sp.symbols("x_1 s_next n_b", positive=True)
    q, i, D = sp.symbols("q i Delta", positive=True)
    step = parse(tex, {"x_1": x1, "s_q(b + 1)": after, "n_b": n_b, "q": q})
    x_i = parse(rhs(L.inline(r"x_i = e^{-i\Delta}")), {"i": i, r"\Delta": D})
    n = sp.symbols("n0:8")
    ok = True
    for power in range(3):
        acc = sp.Integer(0)
        for b in reversed(range(len(n))):
            acc = sp.expand(step.subs({q: power, after: acc, n_b: n[b]}))
            direct = sum(
                n[l] * x1 ** ((l - b) * (power + 1)) for l in range(b, len(n))
            )
            ok = ok and sp.expand(acc - direct) == 0
    return [
        exact("x_i is the power i of x_1", x_i - x_i.subs(i, 1) ** i),
        Result(
            "the recursion gives the sums of the powers over the photons",
            ok,
            "exact, 3 powers, 8 bins",
        ),
    ]
