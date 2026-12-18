"""Derivation checks of the page of the pions of pp collisions below about
11 GeV, tests/literature_checks/pp_low_energy/README.md, against its sources:
  - Kafexhiu, Aharonian, Taylor & Vila (2014, Phys. Rev. D 90, 123014), TeX
    arXiv-1406.7369v2.tar.gz and its PDF: eqs. 1-7 and 10, and sigma_pi.
  - Blattnig, Swaminathan, Kruger, Ngom & Norbury (2000, Phys. Rev. D 62,
    094030), TeX arXiv-hep-ph0010170v1.tar.gz and its PDF: eqs. 24, 26 and
    28 with Tables 2, 4 and 6, and eqs. 29-31.
  - Moskalenko & Strong (1998, ApJ 493, 694), TeX
    arXiv-astro-ph9710124v1.tar.gz and its PDF: eqs. B1 and B2 of Appendix
    B.1, the isobar model of Stecker (1970).
  - Lipari, Lusignoli & Meloni (2007, Phys. Rev. D 75, 123005), TeX
    arXiv-0704.0718v1.tar.gz and its PDF: eqs. 15, 16 and 18-21.
  - PDG 2026, the listings of the Delta(1232), the pi+- and the muon (PDFs).
  - Kelner, Aharonian & Bugayov (2006, Phys. Rev. D 74, 034018), TeX
    arXiv-astro-ph0606058v1.tar.gz: eq. 12, which the page names for its
    F_pi(x, E_p).
The masses, the mean lives and the speed of light are the code's
(src/am3_mojo/utils/constants.mojo). All formulas come from the page or from
the sources.

tests/unit/test_added_processes.py takes the page's cross section of the pi0
(photons) and its charge ratios (low) from here, and compares the compiled
code with them.

Run from the repository root:
  .venv/bin/python tests/literature_checks/common/run.py pp_low_energy
"""

import functools
import re
import types

import latex
import mojo_constants
import mpmath as mp
import numpy as np
import sympy as sp
from sympy.physics.quantum.cg import CG
from verify import (
    Entry,
    Result,
    absent,
    derivation,
    exact,
    exact_fails,
    in_pdf,
    in_source,
    mdot,
    numeric,
    rounds_to,
    split_number,
)

PAGE = "pp_low_energy"
L = latex.page(PAGE)
KAF = "arXiv-1406.7369v2.tar.gz"
KAF_PDF = "arXiv-1406.7369v2_Kafexhiu-et-al-2014.pdf"
BL = "arXiv-hep-ph0010170v1.tar.gz"
BL_PDF = "arXiv-hep-ph0010170v1_Blattnig-et-al-2000.pdf"
MS = "arXiv-astro-ph9710124v1.tar.gz"
MS_PDF = "arXiv-astro-ph9710124v1_Moskalenko-Strong-1998.pdf"
LIP = latex.LIPARI
LIP_PDF = "arXiv-0704.0718v1_Lipari-Lusignoli-Meloni-2007.pdf"
PDG_D = "PDG-2026_listing_Delta-1232.pdf"
PDG_MU = "PDG-2026_listing_muon.pdf"
PDG_PI = "PDG-2026_listing_pi-plus-minus.pdf"
TEX_KAF = f"TeX {KAF}, PDF {KAF_PDF}"
TEX_BL = f"TeX {BL}, PDF {BL_PDF}"
TEX_MS = f"TeX {MS}, PDF {MS_PDF}"
TEX_LIP = f"TeX {LIP}, PDF {LIP_PDF}"

# common/inventory.py reads the equations of this module from this list.
INVENTORY = [
    Entry(
        "pl.kpi",
        r"K_\pi = \Delta\sum_i F_\pi",
        "model",
        "AM3's energy share of the pi0 of the delta approximation, from "
        "F_pi of Kelner, Aharonian & Bugayov 2006, eq. 12 (pions.mojo "
        "PPPions.build_kernels)",
        file=PAGE,
    ),
    Entry(
        "pl.hole",
        r"E_\mathrm{c} = m_p + \frac{e^{3\Delta/2}",
        "derived",
        "the inverse of E_pi = K_pi T_p at the lower edges of the bins 2 and 0 "
        "(low_energy.mojo PPLowEnergy.hole_edges), and the pion bins that the "
        "model leaves to AM3's kernel (PPLowEnergy.build)",
        file=PAGE,
    ),
    Entry(
        "pl.share",
        r"w_j = \frac{\ln(E_\mathrm{e}/\mathrm{GeV})}{\Delta}",
        "derived",
        "the share of a bin in ln E below an edge (low_energy.mojo "
        "PPLowEnergy.build)",
        file=PAGE,
    ),
    Entry(
        "pl.sigma",
        r"\sigma_\pi = \sigma_{1\pi} + \sigma_{2\pi}",
        "transcribed",
        "Kafexhiu et al. 2014, p. 5: sigma_pi below and above 2 GeV "
        "(photons.mojo PPPhotons.sigma_pi)",
        TEX_KAF,
        file=PAGE,
    ),
    Entry(
        "pl.sigma1",
        r"\sigma_{1\pi} = \sigma_0\eta^{1.95}",
        "transcribed",
        "Kafexhiu et al. 2014, eq. 2 (photons.mojo PPPhotons.sigma_1_pi)",
        TEX_KAF,
        file=PAGE,
    ),
    Entry(
        "pl.eta",
        r"\eta = \frac{\sqrt{(s - m_{\pi^0}^2 - 4m_p^2)^2",
        "transcribed",
        "Kafexhiu et al. 2014, eq. 3, and the two-body kinematics that gives "
        "it (photons.mojo PPPhotons.sigma_1_pi)",
        TEX_KAF,
        file=PAGE,
    ),
    Entry(
        "pl.fbw",
        r"f_\mathrm{BW}(\sqrt{s}) = \frac{m_pK}",
        "transcribed",
        "Kafexhiu et al. 2014, eq. 4, with M, Gamma_r and g for their M_res, "
        "Gamma_res and gamma (photons.mojo PPPhotons.sigma_1_pi)",
        TEX_KAF,
        file=PAGE,
    ),
    Entry(
        "pl.sigma2",
        r"\sigma_{2\pi} = \frac{5.7\thinspace\mathrm{mb}}",
        "transcribed",
        "Kafexhiu et al. 2014, eq. 5 (photons.mojo PPPhotons.sigma_2_pi)",
        TEX_KAF,
        file=PAGE,
    ),
    Entry(
        "pl.inel",
        r"\sigma_\mathrm{inel} = \left[30.7",
        "transcribed",
        "Kafexhiu et al. 2014, eq. 1, with ln for their log (photons.mojo "
        "PPPhotons.sigma_inel)",
        TEX_KAF,
        file=PAGE,
    ),
    Entry(
        "pl.mult6",
        r"\langle n_{\pi^0}\rangle = -6 \times 10^{-3}",
        "transcribed",
        "Kafexhiu et al. 2014, eq. 6 (photons.mojo PPPhotons.multip_pi0)",
        TEX_KAF,
        file=PAGE,
    ),
    Entry(
        "pl.mult7",
        r"\langle n_{\pi^0}\rangle = a_1\xi_p^{a_4}",
        "transcribed",
        "Kafexhiu et al. 2014, eq. 7 and Table IV, Geant 4 (photons.mojo "
        "_kaf_multiplicity)",
        TEX_KAF,
        file=PAGE,
    ),
    Entry(
        "pl.threshold",
        r"T_p^\mathrm{th} = 2m_{\pi^0} + \frac{m_{\pi^0}^2}{2m_p}",
        "derived",
        "sqrt(s) = M_X for pp pi0 and pp pi+ pi- (photons.mojo "
        "PPPhotons.Tp_th, low_energy.mojo charge_ratio)",
        TEX_KAF,
        file=PAGE,
    ),
    Entry(
        "pl.isospin",
        r"P(\mathrm{n}\Delta^{++}) = \frac{3}{4}",
        "derived",
        "the Clebsch-Gordan coefficients of pp -> N Delta and Delta+ -> N pi; "
        "PDG 2026, Delta(1232) listing, pp. 1 and 5 (low_energy.mojo "
        "charge_ratio)",
        f"PDF {PDG_D}",
        file=PAGE,
    ),
    Entry(
        "pl.totals",
        r"\sigma_{\pi^0} = \left(0.007 + 0.1\frac{\ln T_p}{T_p}",
        "transcribed",
        "Blattnig et al. 2000, eqs. 29-31 (low_energy.mojo blattnig_total)",
        TEX_BL,
        file=PAGE,
    ),
    Entry(
        "pl.ratio",
        r"R_+ = 5^{1 - u}\hat R_+^{\thinspace u}",
        "model",
        "the interpolation of the charge ratios between 1 and 2 GeV "
        "(low_energy.mojo charge_ratio)",
        file=PAGE,
    ),
    Entry(
        "pl.rate",
        r"\Gamma_q(E_j) = n_\mathrm{H}c",
        "model",
        "the rate of a proton bin, with the speed of the proton "
        "(low_energy.mojo PPLowEnergy.build)",
        file=PAGE,
    ),
    Entry(
        "pl.b1",
        r"f_\pi = \frac{1}{4m_\pi\gamma_\pi^\prime\beta_\pi^\prime}",
        "transcribed",
        "Moskalenko & Strong 1998, eq. B1 and the gamma_pm after it, with "
        "H_pm for their step functions (low_energy.mojo PPLowEnergy._isobar)",
        TEX_MS,
        file=PAGE,
    ),
    Entry(
        "pl.gc",
        r"\gamma_c = \frac{\sqrt{s}}{2m_p} = \frac{T_p + 2m_p}{\sqrt{s}}",
        "derived",
        "Moskalenko & Strong 1998, p. 10: gamma_c = sqrt(s)/2m_p, and the "
        "form of the code (low_energy.mojo PPLowEnergy._isobar)",
        TEX_MS,
        file=PAGE,
    ),
    Entry(
        "pl.gstar",
        r"\gamma_\Delta^\ast = \frac{s + m_\Delta^2 - m_p^2}"
        r"{2\sqrt{s}m_\Delta}",
        "corrected",
        "Moskalenko & Strong 1998, p. 10, print m_p for m_p^2 in gamma*; "
        "two-body kinematics gives the form of the page (low_energy.mojo "
        "PPLowEnergy._isobar)",
        TEX_MS,
        file=PAGE,
    ),
    Entry(
        "pl.box",
        r"\varepsilon_\pm^\mathrm{lo} = m_\pi\gamma_\pm\gamma_\pi^\prime"
        r"(1 - \beta_\pm\beta_\pi^\prime)",
        "derived",
        "the boost of a pion that is isotropic in the rest frame of the "
        "Delta, and the norm of eq. B1 (low_energy.mojo PPLowEnergy._isobar)",
        TEX_MS,
        file=PAGE,
    ),
    Entry(
        "pl.b2",
        r"F_\pi = \Gamma\left[\arctan\frac{\sqrt{s} - m_p - m_\Delta^0}"
        r"{\Gamma}",
        "transcribed",
        "Moskalenko & Strong 1998, eq. B2, with arctan for their tan^-1 "
        "(low_energy.mojo PPLowEnergy._isobar)",
        TEX_MS,
        file=PAGE,
    ),
    Entry(
        "pl.arctan",
        r"a = \arctan\frac{m_\Delta - m_\Delta^0}{\Gamma}",
        "derived",
        "the variable in which the Breit-Wigner of eq. B2 is flat "
        "(low_energy.mojo PPLowEnergy._isobar)",
        file=PAGE,
    ),
    Entry(
        "pl.width",
        r"\Gamma = \frac{\Gamma_\Delta}{2} = 58.5\thinspace\mathrm{MeV}",
        "derived",
        "the half maximum of the Breit-Wigner of eq. B2; PDG 2026, "
        "Delta(1232) listing, pp. 3 and 4 (low_energy.mojo M_DELTA, "
        "GAMMA_DELTA)",
        f"PDF {PDG_D}, {TEX_MS}",
        file=PAGE,
    ),
    Entry(
        "pl.bl0",
        r"F_2 = B_1T_\pi^{B_2} + B_3T_p^{B_4}",
        "transcribed",
        "Blattnig et al. 2000, eq. 24 and Table 2 (low_energy.mojo "
        "blattnig_spectrum, BL_PI0)",
        TEX_BL,
        file=PAGE,
    ),
    Entry(
        "pl.blc",
        r"F_2 = D_1T_\pi^{D_2} + D_3T_p^{D_4}",
        "transcribed",
        "Blattnig et al. 2000, eqs. 26 and 28 and Tables 4 and 6 "
        "(low_energy.mojo _blattnig_charged, BL_PIP, BL_PIM)",
        TEX_BL,
        file=PAGE,
    ),
    Entry(
        "pl.emax",
        r"E_\pi^\mathrm{cm} = \frac{s - 4m_p^2 + m_\pi^2}{2\sqrt{s}}",
        "transcribed",
        "Kafexhiu et al. 2014, eq. 10, for a pion of each charge "
        "(low_energy.mojo pion_max_energy)",
        TEX_KAF,
        file=PAGE,
    ),
    Entry(
        "pl.blend",
        r"Y_q = (1 - v)Y_q^\mathrm{iso} + vY_q^\mathrm{fit}",
        "model",
        "the linear connection of the two models between 3 and 7 GeV, as in "
        "Moskalenko & Strong 1998, p. 10 (low_energy.mojo PPLowEnergy.build)",
        TEX_MS,
        file=PAGE,
    ),
    Entry(
        "pl.source",
        r"Q_q(E_i) = \sum_jN_j",
        "model",
        "the pions on the grid and on the nodes below it (low_energy.mojo "
        "PPLowEnergy.sources)",
        file=PAGE,
    ),
    Entry(
        "pl.twobody",
        r"p^\ast = \frac{m_\pi^2 - m_\mu^2}{2m_\pi}",
        "standard",
        "two-body kinematics of pi -> mu nu (slow_pions.mojo "
        "SlowPionDecays._node_row)",
        file=PAGE,
    ),
    Entry(
        "pl.vminusa",
        r"\phi_\mathrm{e}(x, \cos\theta) = x^2",
        "standard",
        "the V-A spectra of a polarized muon with massless products; PDG "
        "2026, muon listing, pp. 9 and 10 (slow_pions.mojo "
        "SlowPionDecays._node_row)",
        f"PDF {PDG_MU}",
        file=PAGE,
    ),
    Entry(
        "pl.boost",
        r"y = \frac{x}{2}(1 + \cos\theta)",
        "derived",
        "the spectra of a fast muon from those of its rest frame",
        TEX_LIP,
        file=PAGE,
    ),
    Entry(
        "pl.lipari",
        r"F_{\mu^+ \to \bar\nu_\mu}(y, h) = \left(\frac{5}{3}",
        "transcribed",
        "Lipari, Lusignoli & Meloni 2007, eqs. 20 and 21, with y for their x",
        TEX_LIP,
        file=PAGE,
    ),
    Entry(
        "pl.lipari_pimu",
        r"F_\mathrm{R}(x_\mu) = \frac{r(1 - x_\mu)}{(1 - r)^2x_\mu}",
        "transcribed",
        "Lipari, Lusignoli & Meloni 2007, eqs. 18 and 19, with r for their "
        "r_pi",
        TEX_LIP,
        file=PAGE,
    ),
    Entry(
        "pl.chain",
        r"\frac{dN}{dz} = \int_r^1",
        "derived",
        "the chain pi -> mu -> e nu nu of Lipari et al. from eqs. 18-21; the "
        "chain in the rest frame of the pion gives it too (slow_pions.mojo "
        "SlowPionDecays._node_row)",
        TEX_LIP,
        file=PAGE,
    ),
    Entry(
        "pl.frame",
        r"E^\prime = \gamma^\ast Wx(1 + \beta^\ast\cos\theta)",
        "standard",
        "the boosts from the muon to the pion and from the pion to the gas "
        "(slow_pions.mojo SlowPionDecays._node_row)",
        file=PAGE,
    ),
    Entry(
        "pl.shares",
        r"\frac{\langle E_\mathrm{e}\rangle}{E_\pi} = \frac{3}{20} + "
        r"\frac{r}{5}",
        "derived",
        "the mean energies of the products of a pion, from pl.twobody and "
        "pl.vminusa; the chain of Lipari et al. gives them too",
        TEX_LIP,
        file=PAGE,
    ),
]
ALSO = {
    "pl.hole": (r"E_\mathrm{n} = m_p + \frac{e^{-\Delta/2}",),
    "pl.sigma": (r"\sigma_\pi = \sigma_\mathrm{inel}\langle n_{\pi^0}\rangle",),
    "pl.sigma1": (r"\sigma_0 = 7.66 \times 10^{-3}\thinspace\mathrm{mb}",),
    "pl.fbw": (
        r"K = \frac{\sqrt{8}M\Gamma_\mathrm{r}g}",
        r"g = \sqrt{M^2(M^2 + \Gamma_\mathrm{r}^2)}",
    ),
    "pl.mult6": (r"Q_p = \frac{T_p - T_p^\mathrm{th}}{m_p}",),
    "pl.mult7": (r"\xi_p = \frac{T_p - 3\thinspace\mathrm{GeV}}{m_p}",),
    "pl.threshold": (r"T_2 = 4m_\pi + \frac{2m_\pi^2}{m_p}",),
    "pl.isospin": (
        r"P(\mathrm{p}\Delta^+) = \frac{1}{4}",
        r"P(\Delta^+ \to \mathrm{p}\pi^0) = \frac{2}{3}",
        r"P(\Delta^+ \to \mathrm{n}\pi^+) = \frac{1}{3}",
    ),
    "pl.totals": (
        r"\sigma_{\pi^+} = \left(0.00717",
        r"\sigma_{\pi^-} = \left(0.00456",
    ),
    "pl.ratio": (
        r"u = \frac{\ln(T_p/\mathrm{GeV})}{\ln 2}",
        r"R_- = \hat R_-\frac{T_p - T_2}{2\thinspace\mathrm{GeV} - T_2}",
    ),
    "pl.b1": (r"\gamma_\pm = \gamma_c\gamma_\Delta^\ast(1 \pm \beta_c",),
    "pl.gstar": (
        (
            r"\gamma_\pi^\prime = \frac{m_\Delta^2 + m_\pi^2 - m_p^2}"
            r"{2m_\Delta m_\pi}"
        ),
    ),
    "pl.box": (
        (
            r"\varepsilon_\pm^\mathrm{hi} = m_\pi\gamma_\pm\gamma_\pi^\prime"
            r"(1 + \beta_\pm\beta_\pi^\prime)"
        ),
        (
            r"\frac{\varepsilon_\pm^\mathrm{hi} - \varepsilon_\pm^\mathrm{lo}}"
            r"{4m_\pi"
        ),
    ),
    "pl.arctan": (
        (
            r"\frac{da}{dm_\Delta} = \frac{\Gamma}{(m_\Delta - m_\Delta^0)^2 + "
            r"\Gamma^2}"
        ),
    ),
    "pl.width": (r"m_\Delta^0 = 1232\thinspace\mathrm{MeV}",),
    "pl.bl0": (
        r"F_1 = \exp\left(B_5",
        r"\frac{d\sigma}{dE} = B_{13}T_\pi^{B_{14}}\frac{F_1}{F_2}",
    ),
    "pl.blc": (
        r"F_1 = \exp\left(D_5",
        r"\frac{d\sigma}{dE} = D_{11}T_\pi^{D_{12}}\frac{F_1}{F_2}",
    ),
    "pl.emax": (
        (
            r"E_\pi^\mathrm{max} = \gamma_c\left(E_\pi^\mathrm{cm} + "
            r"\beta_cP_\pi^\mathrm{cm}\right)"
        ),
        r"P_\pi^\mathrm{cm} = \sqrt{(E_\pi^\mathrm{cm})^2 - m_\pi^2}",
    ),
    "pl.blend": (
        r"v = \frac{T_p - 3\thinspace\mathrm{GeV}}{4\thinspace\mathrm{GeV}}",
    ),
    "pl.source": (r"S_{q,k} = \Delta\sum_jN_j",),
    "pl.twobody": (
        r"E_\mu^\ast = \frac{m_\pi^2 + m_\mu^2}{2m_\pi}",
        r"\gamma^\ast = \frac{E_\mu^\ast}{m_\mu}",
        r"\beta^\ast = \frac{p^\ast}{E_\mu^\ast}",
    ),
    "pl.vminusa": (
        r"\phi_{\nu_e}(x, \cos\theta) = 6x^2(1 - x)(1 - h\cos\theta)",
    ),
    "pl.boost": (r"F(y) = \int_y^1\frac{2}{x}",),
    "pl.lipari": (r"F_{\mu^+ \to \nu_e}(y, h) = (2 - 6y^2 + 4y^3)",),
    "pl.lipari_pimu": (
        r"F_\mathrm{L}(x_\mu) = \frac{x_\mu - r}{(1 - r)^2x_\mu}",
        r"r = \frac{m_\mu^2}{m_\pi^2}",
    ),
    "pl.frame": (
        (
            r"\gamma_\pi E^\prime(1 - \beta_\pi) \le E \le \gamma_\pi E^\prime"
            r"(1 + \beta_\pi)"
        ),
    ),
    "pl.shares": (
        (
            r"\frac{\langle E_{\nu_e}\rangle}{E_\pi} = \frac{1}{5} + "
            r"\frac{r}{10}"
        ),
        r"\frac{\langle E_{\nu_\mu}\rangle}{E_\pi} = \frac{1 - r}{2}",
    ),
}

# ------------------------------------------------------ the transcriptions
# Kafexhiu et al. 2014 (TeX). eq:XSinel, eq. 1 (PDF p. 2), with the threshold
# of the text after it.
KAF_INEL = (
    (
        r"\sigma_{\rm inel}=&\left[ 30.7 - 0.96\,\log\left(\frac{T_p}"
        r"{T_p^{\rm th}}\right) + 0.18\,\log^2\left(\frac{T_p}{T_p^{\rm th}}"
        r"\right) \right]"
    ),
    (
        r"\times\left[1-\left(\frac{T_p^{\rm th}}{T_p} \right)^{1.9}\right]^3"
        r"~{\rm mb}."
    ),
)
KAF_TH = r"$T_p^{\rm th}= 2m_\pi+m_\pi^2/2m_p\approx0.2797$~GeV"
KAF_TH_PDF = "T th p = 2mπ+m2 π/2mp ≈ 0.2797 GeV"
# eq:XS1pi, eq. 2, the text after it, eq:XS1pi01 (eqs. 3 and 4) and s
# (PDF p. 3).
KAF_1PI = (
    (
        r"\sigma_{1\pi}= \sigma_0\times \eta^{1.95}(1+\eta+\eta^5)\times "
        r"\left[ f_{BW}(\sqrt{s}) \right]^{1.86}."
    ),
    (
        r"$\sigma_0=7.66\times 10^{-3}$ mb; $\eta=P_\pi^*/m_\pi$, where "
        r"$P_\pi^*$ is the maximum pion momentum in the center-of-mass system."
    ),
)
KAF_ETA = (
    (
        r"\eta= \frac{\sqrt{(s-m_\pi^2 - 4m_p^2)^2 -16m_\pi^2 m_p^2 }}"
        r"{2m_\pi\sqrt{s}}"
    ),
)
KAF_BW = (
    (
        r"f_{BW}(\sqrt{s}) &= \frac{m_p \times K}{\left( (\sqrt{s}-m_p)^2 - "
        r"M_{res}^2\right)^2 + M_{res}^2\Gamma_{res}^2},"
    ),
    (
        r"K&=\frac{\sqrt{8}M_{res}\Gamma_{res} \gamma }{\pi\sqrt{M_{res}^2 + "
        r"\gamma}},"
    ),
    r"\gamma &=\sqrt{M_{res}^2(M_{res}^2 + \Gamma_{res}^2)}",
    r"$s=2m_p(T_p+2m_p)$",
)
KAF_1PI_PDF = ("σ0 = 7.66 × 10−3 mb; η = P ∗ π/mπ",)
KAF_RES = r"$M_{res}=1.1883$~GeV and $\Gamma_{res}=0.2264$~GeV"
KAF_RES_PDF = ("Mres = 1.1883 GeV and Γres = 0.2264 GeV",)
# eq:XS2pi, eq. 5 (PDF p. 4).
KAF_2PI = (
    r"\sigma_{2\pi}= \frac{5.7~{\rm mb} }{1+\exp\left(-9.3(T_p-1.4)\right)}.",
)
KAF_2PI_PDF = ("σ2π = 5.7 mb 1 + exp (−9.3(Tp − 1.4)). (5)",)
# eq:multp1 and eq:multp2, eqs. 6 and 7, the Geant 4 row of Table IV and
# sigma_pi (PDF p. 5).
KAF_MULT6 = (
    (
        r"\left\langle n_{\pi^0} \right\rangle = -6\times10^{-3} + 0.237\,Q_p "
        r"-0.023\,Q_p^2"
    ),
    r"$Q_p=(T_p - T_p^{\rm th})/m_p$",
)
KAF_MULT7 = (
    (
        r"a_1\,&\xi_p^{a_4}\,\left[1+ \exp\left(-a_2\,\xi_p^{a_5}\right)"
        r"\right] \times"
    ),
    r"\times \left[1-\exp\left(-a_3\,\xi_p^{1/4}\right)\right]",
    r"$\xi_p=(T_p-3~{\rm GeV})/m_p$",
)
KAF_GEANT4 = ("0.728", "0.596", "0.491", "0.2503", "0.117")
# The other rows of the table start where the code can leave Geant 4.
KAF_OTHERS_TEX = (
    r"Pythia 8 & $>50$ &",
    r"SIBYLL & $>100$ &",
    r"QGSJET & $>100$ &",
    r"$T_p^{\rm tran}$ is a transition energy between Geant~4.10.0 and other "
    r"high energy models",
)
KAF_GEANT4_TEX = "Geant 4 & $\\geq5$ & " + " & ".join(KAF_GEANT4)
KAF_GEANT4_PDF = "Geant 4 ≥ 5 " + " ".join(KAF_GEANT4)
KAF_SIGMA = (
    r"$\sigma_{\pi} (T_p)=\sigma_{1\pi} + \sigma_{2\pi}$",
    r"\sigma_{\rm inel}(T_p) \times \left\langle n_{\pi^0} \right\rangle(T_p)",
)
# eq:EpiEgMAX, eq. 10 (PDF p. 6), and P_pi^CM in the text after it.
KAF_EMAX = (
    r"E_\pi^{CM}=& \frac{s - 4m_p^2 + m_\pi^2}{2\sqrt{s}}",
    (
        r"E_{\pi~LAB}^{max} =& \gamma_{CM}\,(E_\pi^{CM} + P_\pi^{CM}\, "
        r"\beta_{CM})"
    ),
    r"\gamma_{CM} =& \frac{T_p + 2m_p}{\sqrt{s}}",
    r"$P_\pi^{CM} = \sqrt{(E_\pi^{CM})^2 - m_\pi^2}$",
)
KAF_EMAX_PDF = (
    "ECM π =s − 4m2 p + m2 π 2√s ,",
    "Emax π LAB =γCM (ECM π + P CM π βCM) ,",
)

# Blattnig et al. 2000 (TeX para.tex, with \X for T_lab and \Y for T_pi).
BL_EQ24 = (
    r"F_2 &=& B_1\Y^{B_2}+B_3\X^{B_4}",
    (
        r"F_1 &=& \exp(B_5 + \frac{B_6}{\sqrt \X}+ B_7\X^{B_8}+B_9\Y^{B_{10}}"
        r"+B_{11}\Y^{B_{12}})"
    ),
    (
        r"B_{13}\Y^{B_{14}} \frac{F_1}{F_2} + B_{15}\Y^{B_{16}}\exp(B_{17} "
        r"\sqrt \Y)"
    ),
)
BL_EQ26 = (
    r"F_2 &=& D_1\Y^{D_2}+D_3\X^{D_4}",
    r"F_1 &=& \exp(D_5+ \frac{D_6}{\sqrt \X} +D_7\Y^{D_8}+D_9\Y^{D_{10}})",
    (
        r"D_{11}\Y^{D_{12}}\frac{F_1}{F_2}+ D_{13}\Y^{D_{14}}\exp(D_{15} "
        r"\sqrt{\Y} + D_{16} \X^{D_{17}})"
    ),
)
BL_EQ28 = (
    r"F_2 &=& H_1\Y^{H_2}+H_3\X^{H_4}",
    r"F_1 &=&\exp(H_5+  \frac{H_6}{\sqrt \X} +H_7\Y^{H_8}+H_9\Y^{H_{10}})",
    (
        r"H_{11}\Y^{H_{12}}\frac{F_1}{F_2}+ H_{13}\Y^{H_{14}}\exp(H_{15} "
        r"\sqrt{\Y} + H_{16}\X^{H_{17}})"
    ),
)
BL_TOTALS = (
    r"\sigma_{\pi^0}=(0.007 + 0.1 \frac{\ln(\X)}{\X} + \frac{0.3}{\X^2})^{-1}",
    (
        r"\sigma_{\pi^+} = (0.00717+0.0652\frac{\ln(\X)}{\X}+\frac{0.162}{\X^2})"
        r"^{-1}"
    ),
    (
        r"\sigma_{\pi^-} = (0.00456+\frac{0.0846}{\X^{0.5}}+\frac{0.577}"
        r"{\X^{1.5}})^{-1}"
    ),
)
BL_TOTALS_PDF = (
    "σπ0 = (0.007 + 0.1ln(Tlab) Tlab + 0.3 T 2 lab )−1 (29)",
    "σπ+ = (0.00717 + 0.0652ln(Tlab) Tlab + 0.162 T 2 lab )−1 (30)",
    "σπ− = (0.00456 + 0.0846 T 0.5 lab + 0.577 T 1.5 lab )−1 (31)",
)
BL_EQ24_PDF = "( dσ dE )lab = B13T B14 π F1 F2 + B15T B16 π exp(B17 √ T π) (24)"
BL_RANGE_PDF = (
    "the two regions consist of laboratory kinetic energies (Tlab) from "
    "0.3 GeV to 2 GeV and from 2 GeV to 50 GeV."
)

# Moskalenko & Strong 1998 (TeX preprint.tex, labels 4.1 and 4.2 for eqs.
# B1 and B2, PDF p. 10).
MS_B1 = (
    (
        r"f_\pi(\varepsilon_\pi, \varepsilon_p; m_\Delta)= \frac1{4 m_\pi "
        r"\gamma'_\pi \beta'_\pi}"
    ),
    (
        r"\frac1{\gamma^+_\Delta \beta^+_\Delta} H[ \gamma_\pi; \gamma^+_\Delta "
        r"\gamma'_\pi (1 -\beta^+_\Delta \beta'_\pi), \gamma^+_\Delta "
        r"\gamma'_\pi (1 +\beta^+_\Delta \beta'_\pi) ]"
    ),
    (
        r"+\frac1{\gamma^-_\Delta \beta^-_\Delta} H[ \gamma_\pi; \gamma^-_\Delta "
        r"\gamma'_\pi (1 -\beta^-_\Delta \beta'_\pi), \gamma^-_\Delta "
        r"\gamma'_\pi (1 +\beta^-_\Delta \beta'_\pi) ]"
    ),
    r"where $H[x;a,b]=1$ if $a\le x\le b$ and = 0 otherwise",
    (
        r"$\gamma^\pm_\Delta =\gamma_c \gamma^*_\Delta (1 \pm\beta_c "
        r"\beta^*_\Delta)$"
    ),
)
MS_GC = r"$\gamma_c=\sqrt{s}/2m_p$"
MS_GSTAR = r"$\gamma^*_\Delta =(s +m^2_\Delta -m_p) /2\sqrt{s}m_\Delta$"
MS_GPRIME = r"$\gamma'_\pi =(m^2_\Delta +m^2_\pi -m^2_p) /2m_\Delta m_\pi$"
MS_GSTAR_PDF = "γ∗ ∆ = (s + m2 ∆ − mp)/2√sm∆"
MS_B2 = (
    (
        r"F_\pi(\varepsilon_\pi, \varepsilon_p)= \Gamma \left\{ \tan^{-1}"
        r"\left(\frac {\sqrt{s} -m_p -m^0_\Delta} \Gamma \right)"
    ),
    (
        r"-\tan^{-1}\left(\frac {m_p +m_\pi -m^0_\Delta} \Gamma \right) "
        r"\right\}^{-1}"
    ),
    (
        r"\int_{m_p+m_\pi}^{\sqrt{s}-m_p} dm_\Delta \, \frac {f_\pi"
        r"(\varepsilon_\pi, \varepsilon_p; m_\Delta)} {(m_\Delta -m^0_\Delta)^2 "
        r"+\Gamma^2}"
    ),
)
MS_NOTE = (
    "(note that Γ here is a factor of 2 higher than the value usually given "
    "in particle data tables)"
)
MS_JOIN = (
    "In the transition region we join the models with a linear connection "
    "in the regime between 3 and 7 GeV."
)

# Lipari, Lusignoli & Meloni 2007 (TeX astro_flav.tex, PDF p. 6).
LIP_20 = (
    r"F_{\mu^+ \to \overline{\nu}_\mu} (x; h) = \left ( \frac{5}{3} - "
    r"3\,x^2 + \frac{4\,x^3}{3} \right ) + h~ \left ( - \frac{1}{3}  + "
    r"3\,x^2 - \frac{8\,x^3}{3} \right )"
)
LIP_21 = (
    r"F_{\mu^+ \to \nu_e} (x; h) = \left ( 2 - 6\,x^2 + 4\,x^3 \right ) + "
    r"h~ \left ( 2 - 12\,x + 18\,x^2 - 8\,x^3 \right )"
)
LIP_HELICITY = (
    "The scaling functions that describe the decay of a muon of helicity $h$ "
    "are:"
)
LIP_CP = (
    "Because of $CP$ invariance the spectra for the charged conjugate decays "
    "are obtained with the replacement $h \\to -h$."
)
LIP_19 = (
    r"F_{\pi^+ \to \mu^+_L} (x) = F_{\pi^- \to \mu^+_R} (x) = \frac{x - "
    r"r_\pi}{(1-r_\pi)^2 \, x} ~ \Theta (x-r_\pi)"
)
LIP_SNIPPETS = (
    "Fπ+→µ+(x) = 1 1 − rπ Θ(x − rπ) (15)",
    "hπ+→µ+(x) = 2 rπ (1 − rπ) x − 1 + rπ 1 − rπ . (16)",
    "Fπ+→µ+ R (x) = Fπ−→µ− L (x) = rπ(1 − x) (1 − rπ)2 x Θ(x − rπ) (18)",
    "the µ+ is created as a left–handed particle in the pion rest frame",
    (
        "The scaling functions that describe the decay of a muon of helicity h "
        "are:"
    ),
)

# Kelner, Aharonian & Bugayov 2006 (TeX). \label{SIBYLL2}, the twelfth numbered
# equation of the paper, its parameters (two equations above it) and a. The
# PDF file does not hold the equation numbers as text.
KEL_EQ12 = (
    (
        r"F_\pi(x,\,E_p)=4\alpha B_\pi x^{\alpha-1}\left(\frac{1-x^\alpha}"
        r"{1+rx^\alpha(1-x^\alpha)}\right)^4 \times"
    ),
    (
        r"\left(\frac{1}{1-x^\alpha}+\frac{r\,(1-2x^\alpha)}"
        r"{1+rx^\alpha(1-x^\alpha)}\right)"
    ),
    r"\left(1-\frac{m_\pi}{x\,E_p}\right)^{1/2}",
)
KEL_PARAMETERS = {
    "B": r"B_\pi=a+0.25",
    "alpha": r"\alpha=\frac{0.98}{\sqrt{a}}",
    "r": r"r=\frac{2.6}{\sqrt{a}}",
    "a": r"a=3.67+0.83\,L+0.075\,L^2",
    "L": r"L=\ln(E_p/1\,{\rm TeV})",
}

# PDG 2026 listings (PDFs).
PDG_D_ISOSPIN = "∆(1232) 3/2+ I (JP ) = 3 2( 3 2 +)"
PDG_D_MASS = "1230 to 1234 (≈ 1232) OUR ESTIMATE"
PDG_D_WIDTH = "114 to 120 (≈ 117) OUR ESTIMATE"
PDG_D_NPI = "Γ1 N π 99.4 %"
PDG_PI_TAU = ("2.6033", "2.6033 ±0.0005 OUR AVERAGE")  # 10^-8 s, p. 3
PDG_PI_MUNU = ("99.98770", "Γ1 µ+ νµ [a] (99.98770±0.00004) %")  # p. 4
PDG_PI_ENU = ("1.230e-4", "Γ3 e+ νe [a] ( 1.230 ±0.004 ) × 10−4")  # p. 4
PDG_MU_TAU = ("2.1969811", "2.1969811±0.0000022 OUR AVERAGE")  # 10^-6 s, p. 2
PDG_MU_RHO = "0.74979±0.00026 OUR AVERAGE"  # p. 9
PDG_MU_DELTA = "0.75047±0.00034 OUR AVERAGE"  # p. 10
PDG_MU_XIP = "1.0009 +0.0016 −0.0007 OUR AVERAGE"  # p. 10

# ------------------------------------------------------ the numbers
CONST = mojo_constants.read(
    (
        "C_LIGHT",
        "MASS_MU",
        "MASS_N",
        "MASS_P",
        "MASS_PI",
        "MASS_PI0",
        "TAU_MU",
        "TAU_PI",
    )
)


def mpf(v):
    """A SymPy number as an mpmath number of 40 digits, so that the
    numeric checks at 30 digits compare formulas, not roundings."""
    with mp.workdps(40):
        return mp.mpf(str(sp.N(v, 40)))


def exact_floats(expr):
    """parse_latex reads 0.1 as a Float of 15 digits. The page means the
    decimal, so the checks take it as a Rational."""
    return expr.xreplace({f: sp.Rational(str(f)) for f in expr.atoms(sp.Float)})


MP = {k: mpf(v) for k, v in CONST.items()}
# The step of the grid in ln E (the page: 0.1)
STEP = sp.Rational(1, 10)

DECIMAL = re.compile(r"(?<![\w.])(\d+)\.(\d+)")


def exact_sympy(tex, tokens, funcs=None):
    """parse_latex reads 0.1 as a Float of 15 digits, and SymPy then rounds
    the products of such decimals. The page means the decimals, so this
    function writes them as fractions before it parses the formula."""

    def fraction(m):
        digits = m.group(1) + m.group(2)
        return rf"\frac{{{int(digits)}}}{{{10 ** len(m.group(2))}}}"

    tex = DECIMAL.sub(fraction, tex)
    return L.to_sympy(tex, tokens, funcs)


def source_rhs(snippet, tokens, *replace):
    """The replacements remove the units and the spacing that the parser
    does not read."""
    tex = snippet.strip().strip("$").split("=", 1)[1].replace("&", "")
    for a, b in replace:
        tex = tex.replace(a, b)
    return exact_sympy(tex.strip().rstrip(",."), tokens)


def same_as_source(what, page, snippet, tokens, *replace):
    return exact(what, page - source_rhs(snippet, tokens, *replace))


RM = ((r"{\rm th}", r"\mathrm{th}"), (r"~{\rm GeV}", ""), (r"~{\rm mb}", ""))


@functools.cache
def kaf_sources():
    """The page's formulas of Kafexhiu et al. against their TeX: eqs. 1-7."""
    page = lambda pin, start, tok: exact_sympy(
        rhs(L.part(L.display(pin), start)), tok
    )
    S0, ETA, FBW = sp.symbols("sigma_0 eta f_BW", positive=True)
    Ms, Gs, gs, Ks = sp.symbols("M Gamma_r g K", positive=True)
    Tth, Q, xi = sp.symbols("T_th Q_p xi_p", positive=True)
    a = sp.symbols("a1:6")
    one = r"\sigma_{1\pi} = \sigma_0\eta^{1.95}"
    bw = r"f_\mathrm{BW}(\sqrt{s}) = \frac{m_pK}"
    m6 = r"\langle n_{\pi^0}\rangle = -6 \times 10^{-3}"
    m7 = r"\langle n_{\pi^0}\rangle = a_1\xi_p^{a_4}"
    inel = r"\sigma_\mathrm{inel} = \left[30.7"
    t1 = {r"\sigma_0": S0, r"\eta": ETA, r"f_\mathrm{BW}(\sqrt{s})": FBW}
    s1 = {r"\sigma_0": S0, r"\eta": ETA, r"f_{BW}(\sqrt{s})": FBW}
    tb = {
        "m_p": m_p,
        "s": s,
        "M": Ms,
        r"\Gamma_\mathrm{r}": Gs,
        "g": gs,
        "K": Ks,
    }
    sb = {
        "m_p": m_p,
        "s": s,
        "M_{res}": Ms,
        r"\Gamma_{res}": Gs,
        r"\gamma": gs,
        "K": Ks,
    }
    ta = {**{f"a_{k + 1}": a[k] for k in range(5)}, r"\xi_p": xi}
    tq = {
        r"T_p^\mathrm{th}": Tth,
        "T_p": T,
        "m_p": m_p,
        r"\mathrm{GeV}": 1,
        r"\mathrm{mb}": 1,
    }
    # The TeX breaks eq. 7 into two lines at a product, without a left side.
    eq7 = "= " + KAF_MULT7[0].removesuffix(r" \times") + " " + KAF_MULT7[1]
    eq1 = KAF_INEL[0] + " " + KAF_INEL[1]
    return {
        "sigma1": [
            same_as_source(
                "eq. 2 as the page writes it",
                page(one, r"\sigma_{1\pi} =", t1),
                KAF_1PI[0],
                s1,
            ),
        ],
        "fbw": [
            same_as_source(f"eq. 4: {k[0]}", page(bw, k[0], tb), k[1], sb)
            for k in (
                (r"f_\mathrm{BW}(\sqrt{s}) =", KAF_BW[0]),
                ("K =", KAF_BW[1]),
                ("g =", KAF_BW[2]),
            )
        ],
        "mult6": [
            same_as_source(
                "eq. 6 as the page writes it",
                page(m6, r"\langle n_{\pi^0}\rangle =", {"Q_p": Q}),
                KAF_MULT6[0],
                {"Q_p": Q},
            ),
            same_as_source(
                "Q_p as the page writes it",
                page(m6, "Q_p =", tq),
                KAF_MULT6[1],
                tq,
                *RM,
            ),
        ],
        "mult7": [
            same_as_source(
                "eq. 7 as the page writes it",
                page(m7, r"\langle n_{\pi^0}\rangle =", ta),
                eq7,
                ta,
            ),
            same_as_source(
                "xi_p as the page writes it",
                page(m7, r"\xi_p =", tq),
                KAF_MULT7[2],
                tq,
                *RM,
            ),
        ],
        "inel": [
            same_as_source(
                "eq. 1 as the page writes it",
                page(inel, r"\sigma_\mathrm{inel} =", tq),
                eq1,
                tq,
                *RM,
                (r"\log", r"\ln"),
            ),
        ],
    }


def rhs(tex):
    return latex.sides(tex)[1]


def page_number(line_prefix, pattern):
    m = re.search(pattern, L.line(line_prefix))
    if m is None:
        raise LookupError(f"no {pattern} in the line of {line_prefix}")
    return m.groups()


def rounds(what, value, text, where="the page"):
    return Result(
        what,
        rounds_to(sp.Rational(mp.nstr(value, 25)), text),
        f"{mp.nstr(value, 8)} ({where}: {text})",
    )


# ------------------------------------------------------------- the symbols
T, s, D, K, j_ = sp.symbols("T_p s Delta K_pi j", positive=True)
m_p, m0, mpi, mD, m0D, G = sp.symbols(
    "m_p m_pi0 m_pi m_Delta m0_Delta Gamma", positive=True
)
x, y, z, h, r, xm = sp.symbols("x y z h r x_mu", real=True)
c = sp.Symbol("cos_theta", real=True)
CODE_MASSES = {
    m_p: CONST["MASS_P"],
    m0: CONST["MASS_PI0"],
    mpi: CONST["MASS_PI"],
}
CODE_MASSES_P = {m_p: CONST["MASS_P"]}


def kel_pion_F():
    """F_pi(x, E_p) of eq. 12 of Kelner et al. without its threshold factor,
    and that factor. E_p is in GeV."""
    a, al, B, rr, LL, Ep, m = sp.symbols("a alpha B r_K L E_p m", positive=True)
    xx = sp.Symbol("x", positive=True)
    tok = {
        "a": a,
        r"\alpha": al,
        r"B_\pi": B,
        "r": rr,
        "L": LL,
        "E_p": Ep,
        r"m_\pi": m,
        "x": xx,
    }
    read = lambda tex: exact_sympy(tex.replace(r"1\,{\rm TeV}", "1000"), tok)
    value = {k: read(rhs(v)) for k, v in KEL_PARAMETERS.items()}
    F = read(rhs(KEL_EQ12[0]).removesuffix(r" \times")) * read(KEL_EQ12[1])
    F = F.subs({B: value["B"], al: value["alpha"], rr: value["r"]})
    F = F.subs(a, value["a"]).subs(LL, value["L"])
    return F, read(KEL_EQ12[2]), (xx, Ep, m)


E_i, E_j = sp.symbols("E_i E_j", positive=True)


def kpi_term():
    eq = L.display(r"K_\pi = \Delta\sum_i F_\pi")
    tex, F = rhs(eq), sp.Symbol("F_pi", positive=True)
    head = r"\Delta\sum_i F_\pi\negthinspace\left(\frac{E_i}{E_j}, E_j\right)"
    if not tex.startswith(head):
        raise LookupError(f"another sum: {tex}")
    tok = {"E_i": E_i, "E_j": E_j, "T_j": E_j - m_p, r"m_{\pi^0}": m0}
    return D * F * exact_sympy(tex.removeprefix(head), tok), F


@functools.cache
def kpi_function():
    term, F = kpi_term()
    form, _, (xx, Ep, _) = kel_pion_F()
    full = term.subs(F, form.subs({xx: E_i / E_j, Ep: E_j})).subs(D, STEP)
    return sp.lambdify(
        (E_i, E_j), exact_floats(full.subs(CODE_MASSES)), "mpmath"
    )


def grid(i):
    return mp.exp(i * mp.mpf(STEP.p) / STEP.q)


@functools.cache
def k_pi(E_t=100):
    term = kpi_function()
    with mp.workdps(30):
        j = next(n for n in range(400) if grid(n) > E_t * (1 + mp.mpf("1e-9")))
        return mp.fsum(term(grid(i), grid(j)) for i in range(1, j)), grid(j)


@derivation("pl.kpi")
def check_kpi():
    """The page's sum is the rectangle rule in ln E for the energy of the pi0
    over T_j. Its square root is the threshold factor of eq. 12 of Kelner et
    al. at the mass of the pi0. With the rest of eq. 12 for F_pi, the sum at
    the first grid point above 100 GeV, 109.9 GeV, gives K_pi = 0.1102."""
    kpi, Ej = k_pi()
    point, value = page_number(
        "It takes the sum at the first grid point above",
        r"which is ([\d.]+) GeV for \$E_t\$ = 100 GeV\. Then \$K_\\pi\$ = ([\d.]+)\.",
    )
    term, F = kpi_term()
    _, threshold, (xx, Ep, m) = kel_pion_F()
    threshold = threshold.subs({xx: E_i / E_j, Ep: E_j, m: m0})
    # The pions in dE are F dx = F dE/E_j, and dE = E d ln E.
    energy = E_i * F * threshold * E_i / E_j
    return [
        in_source(
            "eq. 12 of Kelner et al. and its parameters (TeX)",
            latex.KELNER,
            *KEL_EQ12,
            *KEL_PARAMETERS.values(),
        ),
        exact(
            "the term of the sum = Delta times the energy of the pi0 per unit "
            "ln E, over T_j",
            term - D * energy / (E_j - m_p),
        ),
        rounds("the first grid point above 100 GeV", Ej, point),
        rounds("K_pi at E_t = 100 GeV", kpi, value),
    ]


def page_edges():
    eq = L.display(r"E_\mathrm{c} = m_p + \frac{e^{3\Delta/2}")
    tok = {"m_p": m_p, r"\mathrm{GeV}": 1, r"K_\pi": K, r"\Delta": D, "e": sp.E}
    return tuple(
        exact_sympy(rhs(L.part(eq, start)), tok)
        for start in (r"E_\mathrm{c} =", r"E_\mathrm{n} =")
    )


@functools.cache
def edge_functions():
    return [
        sp.lambdify(
            K, exact_floats(e.subs(D, STEP).subs(CODE_MASSES)), "mpmath"
        )
        for e in page_edges()
    ]


def first_bin(kpi, e_t):
    tex = L.inline(r"\ln(K_\pi E_t/\mathrm{GeV})/\Delta")
    Et = sp.Symbol("E_t", positive=True)
    form = exact_sympy(
        tex, {r"K_\pi": K, "E_t": Et, r"\mathrm{GeV}": 1, r"\Delta": STEP}
    )
    L.inline(r"K_\pi E_t \le 1")
    if kpi * e_t <= 1:
        return 0
    return int(mp.floor(sp.lambdify((K, Et), form, "mpmath")(kpi, e_t)))


def crossing(edge_of):
    """K_pi is the same up to each grid point, so the crossing E_t = 5 E_e
    lies in the interval of the grid point whose K_pi gives it."""
    with mp.workdps(30):
        for j in range(60, 20, -1):
            kpi, point = k_pi(grid(j) * (1 - mp.mpf("1e-6")))
            if abs(point / grid(j) - 1) > mp.mpf("1e-20"):
                raise LookupError(f"k_pi takes {point}, not {grid(j)}")
            e_t = 5 * edge_of(kpi)
            if grid(j - 1) < e_t <= grid(j):
                return e_t
    raise LookupError("no crossing between e^2 and e^6 GeV")


@derivation("pl.hole")
def check_hole():
    """E_pi = K_pi (E_p - m_p) reaches e^(3 Delta/2) GeV, the lower edge of
    the bin 2, at E_c, and e^(-Delta/2) GeV, that of the bin 0, at E_n. With
    the page's K_pi, E_c = 11.48 GeV and E_n = 9.57 GeV, both below E_t/5 =
    20 GeV. A lower E_t gives a smaller K_pi and higher edges. Below the
    crossings, E_t/5 lies below an edge. The page's i_t, the first bin of the
    pions of AM3's kernel, is below 2 for each E_t up to the grid point
    e^2.7 GeV = 14.88 GeV, and 2 above it."""
    Ec, En = page_edges()
    edge_c, edge_n = edge_functions()
    Ep = sp.Symbol("E_p", positive=True)
    inverse = lambda edge: sp.solve(sp.Eq(K * (Ep - m_p), edge), Ep)[0]
    i = sp.Symbol("i")
    low_edge = L.to_sympy(
        L.inline(r"e^{(i - 1/2)\Delta}"), {"i": i, r"\Delta": D, "e": sp.E}
    )
    kpi, _ = k_pi()
    page_k, page_c, page_n = page_number(
        "With $K_\\pi$ = ",
        r"With \$K_\\pi\$ = ([\d.]+), \$E_\\mathrm\{c\}\$ = ([\d.]+) GeV and "
        r"\$E_\\mathrm\{n\}\$ = ([\d.]+) GeV\.",
    )
    (cap,) = page_number(
        "Both lie below $E_t/{5}$", r"\$E_t/\{5\}\$ = (\d+) GeV"
    )
    (floor,) = page_number(
        "So it drops the charged pions",
        r"\$e\^\{3\\Delta/2\}\$ GeV = ([\d.]+) GeV",
    )
    (bottom,) = page_number(
        "So AM³ loses only the", r"\$e\^\{-\\Delta/2\}\$ GeV = ([\d.]+) GeV"
    )
    (step,) = page_number("The step is $\\Delta$", r"\$\\Delta\$ = ([\d.]+)")
    low_t, low_k, low_c = page_number(
        "A lower $E_t$ gives a smaller",
        r"At \$E_t\$ = (\d+) GeV, \$K_\\pi\$ = ([\d.]+) and "
        r"\$E_\\mathrm\{c\}\$ = ([\d.]+) GeV\.",
    )
    t_c, t_n = page_number(
        "A lower $E_t$ gives a smaller",
        r"Below an \$E_t\$ of about (\d+) GeV, \$E_t/\{5\}\$ lies below "
        r"\$E_\\mathrm\{c\}\$\. Below about (\d+) GeV, it also lies below "
        r"\$E_\\mathrm\{n\}\$\.",
    )
    (cap_top,) = page_number(
        "So there `PPLowEnergy.hole_edges` gives",
        r"\$e\^\{2\.7\}\$ GeV = ([\d.]+) GeV",
    )
    k_low, _ = k_pi(int(low_t))
    with mp.workdps(30):
        near = 1 - mp.mpf("1e-6")
        starts = [
            first_bin(k_pi(grid(n) * near)[0], grid(n) * near)
            for n in range(1, 29)
        ]
        just_above = grid(27) * (2 - near)
        above = first_bin(k_pi(just_above)[0], just_above)
        values = [
            rounds("the lower edge of the bin 2 [GeV]", grid(1.5), floor),
            rounds("the lower edge of the bin 0 [GeV]", grid(-0.5), bottom),
            rounds("K_pi", kpi, page_k),
            rounds("E_c [GeV]", edge_c(kpi), page_c),
            rounds("E_n [GeV]", edge_n(kpi), page_n),
            Result(
                "both edges lie below E_t/5 at the default",
                int(cap) == 20 and edge_n(kpi) < edge_c(kpi) < 20,
                f"{cap} GeV",
            ),
            rounds(f"K_pi at E_t = {low_t} GeV", k_low, low_k),
            rounds(f"E_c [GeV] at E_t = {low_t} GeV", edge_c(k_low), low_c),
            rounds(
                "the E_t below which E_t/5 < E_c [GeV]", crossing(edge_c), t_c
            ),
            rounds(
                "the E_t below which E_t/5 < E_n [GeV]", crossing(edge_n), t_n
            ),
            rounds("the grid point e^2.7 GeV [GeV]", grid(27), cap_top),
        ]
    return [
        Result("the step of the grid", sp.Rational(step) == STEP, step),
        exact(
            "the lower edge of the bin 2",
            low_edge.subs(i, 2) - sp.exp(3 * D / 2),
        ),
        exact(
            "the lower edge of the bin 0", low_edge.subs(i, 0) - sp.exp(-D / 2)
        ),
        exact(
            "E_c is the inverse at e^(3 Delta/2) GeV",
            Ec - inverse(sp.exp(3 * D / 2)),
        ),
        exact(
            "E_n is the inverse at e^(-Delta/2) GeV",
            En - inverse(sp.exp(-D / 2)),
        ),
        Result(
            "i_t is below 2 up to the grid point e^2.7 GeV, and 2 above it",
            max(starts[:27]) < 2 and above == 2 and starts[27] >= 2,
            f"up to it: {sorted(set(starts[:27]))}; above it: {above}",
        ),
        *values,
    ]


@derivation("pl.share")
def check_share():
    """The bin j covers ln(E/GeV) from (j - 1/2) Delta to (j + 1/2) Delta, so
    the share of its width below ln(E_e/GeV) is the page's w_j. At the
    default, the edge of the charged pions falls in the bin 24 at 11.02 GeV,
    with w = 0.906."""
    eq = L.display(r"w_j = \frac{\ln(E_\mathrm{e}/\mathrm{GeV})}{\Delta}")
    le = sp.Symbol("lnE_e")
    w = exact_sympy(
        rhs(eq), {r"\ln(E_\mathrm{e}/\mathrm{GeV})": le, r"\Delta": D, "j": j_}
    )
    share = lambda j: sp.lambdify(le, w.subs({D: STEP, j_: j}), "mpmath")
    log_edge = mp.log(edge_functions()[0](k_pi()[0]))
    point, value = page_number(
        "At the default, the charged pions end with the bin 24",
        r"the bin 24 at ([\d.]+) GeV, with \$w_\{24\}\$ = ([\d.]+)\.",
    )
    return [
        exact(
            "the share below the edge",
            w - (le - (j_ - sp.Rational(1, 2)) * D) / D,
        ),
        rounds("the energy of the bin 24 [GeV]", grid(24), point),
        rounds("w_24", share(24)(log_edge), value),
        Result(
            "the bin 25 lies above the edge",
            share(25)(log_edge) < 0,
            f"w_25 = {mp.nstr(share(25)(log_edge), 4)} before the cut",
        ),
    ]


BW_VALUES = (
    "Its resonance has the mass",
    r"the mass \$M\$ = ([\d.]+) GeV and the width "
    r"\$\\Gamma_\\mathrm\{r\}\$ = ([\d.]+) GeV",
)


def bw_page():
    bw = L.display(r"f_\mathrm{BW}(\sqrt{s}) = \frac{m_pK}")
    Ms, Gs, gs, Ks = sp.symbols("M Gamma_r g K", positive=True)
    tok = {
        "m_p": m_p,
        "s": s,
        "M": Ms,
        r"\Gamma_\mathrm{r}": Gs,
        "g": gs,
        "K": Ks,
        r"\pi": sp.pi,
    }
    return (
        *(
            exact_sympy(rhs(L.part(bw, start)), tok)
            for start in (r"f_\mathrm{BW}(\sqrt{s}) =", "K =", "g =")
        ),
        (Ms, Gs, gs),
    )


@functools.cache
def kaf_page():
    tok = {"m_p": m_p, r"m_{\pi^0}": m0, "s": s}
    eta_eq = L.display(r"\eta = \frac{\sqrt{(s - m_{\pi^0}^2 - 4m_p^2)^2")
    eta = exact_sympy(rhs(eta_eq), tok)
    f_bw, k_bw, g_bw, (Ms, Gs, gs) = bw_page()
    M_val, G_val = page_number(*BW_VALUES)
    f_bw = (
        f_bw.subs(sp.Symbol("K", positive=True), k_bw)
        .subs(gs, g_bw)
        .subs({Ms: sp.Rational(M_val), Gs: sp.Rational(G_val)})
    )
    one = L.display(r"\sigma_{1\pi} = \sigma_0\eta^{1.95}")
    S0, ETA, FBW = sp.symbols("sigma_0 eta f_BW", positive=True)
    s1 = exact_sympy(
        rhs(L.part(one, r"\sigma_{1\pi} =")),
        {r"\sigma_0": S0, r"\eta": ETA, r"f_\mathrm{BW}(\sqrt{s})": FBW},
    )
    s0 = sp.Rational(
        split_number(
            rhs(L.part(one, r"\sigma_0 =")).replace(
                r"\thinspace\mathrm{mb}", ""
            )
        )[0]
    ) * sp.Rational(1, 1000)
    s1 = s1.subs({S0: s0, ETA: eta, FBW: f_bw})
    two = L.display(r"\sigma_{2\pi} = \frac{5.7\thinspace\mathrm{mb}}")
    s2 = exact_sympy(rhs(two), {"T_p": T, r"\mathrm{mb}": 1})
    Tth = sp.Symbol("T_th", positive=True)
    inel = exact_sympy(
        rhs(L.display(r"\sigma_\mathrm{inel} = \left[30.7")),
        {r"T_p^\mathrm{th}": Tth, "T_p": T, r"\mathrm{mb}": 1},
    )
    m6 = L.display(r"\langle n_{\pi^0}\rangle = -6 \times 10^{-3}")
    Q = sp.Symbol("Q_p")
    n6 = exact_sympy(rhs(L.part(m6, r"\langle n_{\pi^0}\rangle =")), {"Q_p": Q})
    q6 = exact_sympy(
        rhs(L.part(m6, "Q_p =")),
        {r"T_p^\mathrm{th}": Tth, "T_p": T, "m_p": m_p},
    )
    m7 = L.display(r"\langle n_{\pi^0}\rangle = a_1\xi_p^{a_4}")
    a = sp.symbols("a1:6")
    xi = sp.Symbol("xi_p")
    n7 = exact_sympy(
        rhs(L.part(m7, r"\langle n_{\pi^0}\rangle =")),
        {**{f"a_{k + 1}": a[k] for k in range(5)}, r"\xi_p": xi},
    )
    x7 = exact_sympy(
        rhs(L.part(m7, r"\xi_p =")), {"T_p": T, r"\mathrm{GeV}": 1, "m_p": m_p}
    )
    th = L.display(r"T_p^\mathrm{th} = 2m_{\pi^0} + \frac{m_{\pi^0}^2}{2m_p}")
    t_th = exact_sympy(
        rhs(L.part(th, r"T_p^\mathrm{th} =")), {r"m_{\pi^0}": m0, "m_p": m_p}
    )
    line = L.line("For Geant 4.10.0, their Table IV gives")
    coeffs = re.search(
        r"gives ([\d.]+), ([\d.]+), ([\d.]+), ([\d.]+) and ([\d.]+) for", line
    ).groups()
    sub = {**CODE_MASSES, s: 2 * m_p * (T + 2 * m_p)}
    sub_th = {Tth: t_th}
    out = types.SimpleNamespace(coeffs=coeffs, eta=eta, t_th=t_th)
    out.s1 = s1.subs(sub).subs(CODE_MASSES)
    out.s2 = s2
    out.inel = inel.subs(sub_th).subs(CODE_MASSES)
    out.n6 = n6.subs(Q, q6).subs(sub_th).subs(CODE_MASSES)
    out.n7 = n7.subs(
        {**{a[k]: sp.Rational(coeffs[k]) for k in range(5)}, xi: x7}
    ).subs(CODE_MASSES)
    return out


def lam(expr):
    return sp.lambdify(T, exact_floats(expr), "mpmath")


@functools.cache
def photons():
    """The unit tests compare the compiled code with sigma_pi [mb] at T_p
    [GeV]. The model is 0, Geant 4.10.0. Any other number gives the same
    cross section up to 50 GeV, and the page has no formula for it above."""
    kp = kaf_page()
    s1, s2, inel, n6, n7 = (
        lam(e) for e in (kp.s1, kp.s2, kp.inel, kp.n6, kp.n7)
    )
    start, two = map(
        mp.mpf,
        page_number(
            "Their eq. 5 holds from", r"eq\. 5 holds from ([\d.]+) to (\d+) GeV"
        ),
    )
    _, five = page_number("Eq. 6 holds for", r"from (\d+) to (\d+) GeV")
    (same,) = page_number("All four give the same", r"below (\d+) GeV")
    th = mpf(kp.t_th.subs(CODE_MASSES))
    ph = types.SimpleNamespace()
    ph.sigma_1_pi = lambda t: s1(mp.mpf(t)) if th < t < two else mp.mpf(0)
    ph.sigma_2_pi = lambda t: s2(mp.mpf(t)) if start <= t < two else mp.mpf(0)
    ph.sigma_inel = lambda t: inel(mp.mpf(t)) if t > th else mp.mpf(0)

    def multip_pi0(t, model=0):
        if model != 0 and t > int(same):
            raise ValueError(f"the page has no model {model} at {t} GeV")
        return (n6 if t < int(five) else n7)(mp.mpf(t))

    def sigma_pi(t, model=0):
        if t < two:
            return ph.sigma_1_pi(t) + ph.sigma_2_pi(t)
        return ph.sigma_inel(t) * multip_pi0(t, model)

    ph.sigma_pi = sigma_pi
    return ph


@functools.cache
def low():
    """The unit tests compare the compiled code with charge_ratio."""
    totals = [lam(f) for f in blattnig_totals_page()]
    rp, rm, uu, (Rp, Rm, u, t2) = ratio_page()
    f_plus = sp.lambdify((u, Rp), rp, "mpmath")
    f_minus = sp.lambdify((T, Rm, t2), rm, "mpmath")
    f_u = lam(uu)
    (one,) = page_number(
        "the model takes the pions from the", r"Below \$T_p\$ = (\d+) GeV"
    )
    (two,) = page_number(
        "on, the code takes the ratios of the fits", r"From \$T_p\$ = (\d+) GeV"
    )
    one, two = int(one), int(two)
    T_2 = thresholds_page()[1].subs(CODE_MASSES)

    def blattnig_total(ch, t):
        return totals[ch](mp.mpf(t))

    def total_ratio(ch, t):
        return blattnig_total(ch, t) / blattnig_total(1, t)

    def charge_ratio(ch, t):
        t = mp.mpf(t)
        if ch == 1:
            return mp.mpf(1)
        if t >= two:
            return total_ratio(ch, t)
        if ch == 0:
            return f_plus(f_u(max(t, one)), total_ratio(0, two))
        start = mpf(T_2)
        if t <= start:
            return mp.mpf(0)
        return f_minus(t, total_ratio(2, two), start)

    _, columns = readme_table()
    spectra = {}
    for ch, letter, col in zip(
        (1, 0, 2), "BDD", columns
    ):  # eq. 28 has the form of eq. 26
        ds, k, Tpi = blattnig_page(letter)
        spectra[ch] = sp.lambdify(
            (T, Tpi), exact_floats(ds.subs(dict(zip(k, col)))), "mpmath"
        )
    top = sp.lambdify((T, mpi), emax_page().full.subs(CODE_MASSES_P), "mpmath")
    return types.SimpleNamespace(
        charge_ratio=charge_ratio,
        blattnig_spectrum=lambda ch, t, e: spectra[ch](mp.mpf(t), mp.mpf(e)),
        pion_max_energy=lambda t, m: top(mp.mpf(t), mp.mpf(m)),
    )


@derivation("pl.sigma1")
def check_sigma1():
    """The page's sigma_1pi is eq. 2 of Kafexhiu et al., with their sigma_0."""
    one = L.display(r"\sigma_{1\pi} = \sigma_0\eta^{1.95}")
    s0 = rhs(L.part(one, r"\sigma_0 =")).replace(r"\thinspace\mathrm{mb}", "")
    printed = re.search(r"sigma_0=([^$]+)\$ mb", KAF_1PI[1]).group(1)
    return [
        in_source("eq. 2 and sigma_0 (TeX)", KAF, *KAF_1PI),
        in_source("s after eq. 4 (TeX)", KAF, KAF_BW[3]),
        *kaf_sources()["sigma1"],
        exact(
            "s as the page writes it",
            exact_sympy(
                rhs(L.inline("s = 2m_p(T_p + 2m_p)")), {"m_p": m_p, "T_p": T}
            )
            - source_rhs(KAF_BW[3], {"m_p": m_p, "T_p": T}),
        ),
        in_pdf("sigma_0 and eta (p. 3)", KAF_PDF, 3, *KAF_1PI_PDF),
        Result(
            "the page's sigma_0", split_number(s0) == split_number(printed), s0
        ),
    ]


@derivation("pl.fbw")
def check_fbw():
    """The page's f_BW, K and g are those of eq. 4 of Kafexhiu et al., with
    their mass and width. K is the factor that makes the integral of
    K/[(E^2 - M^2)^2 + M^2 Gamma_r^2] over E from 0 to infinity equal to 1."""
    M_page, G_page = page_number(*BW_VALUES)
    M, G_r = mp.mpf(M_page), mp.mpf(G_page)
    _, k_bw, g_bw, (Ms, Gs, gs) = bw_page()
    norm = sp.lambdify((Ms, Gs), k_bw.subs(gs, g_bw), "mpmath")
    with mp.workdps(30):
        integral = norm(M, G_r) * mp.quad(
            lambda e: 1 / ((e * e - M * M) ** 2 + (M * G_r) ** 2),
            [0, M - G_r, M, M + G_r, 2 * M, 10 * M, mp.inf],
        )
    return [
        in_source("eq. 4 (TeX)", KAF, *KAF_BW[:3]),
        *kaf_sources()["fbw"],
        in_source("M_res and Gamma_res (TeX)", KAF, KAF_RES),
        in_pdf("M_res and Gamma_res (p. 3)", KAF_PDF, 3, *KAF_RES_PDF),
        Result(
            "the page's M and Gamma_r",
            f"={M_page}$" in KAF_RES and f"={G_page}$" in KAF_RES,
            f"{M_page} and {G_page} GeV",
        ),
        Result(
            "K normalizes the distribution",
            abs(integral - 1) < mp.mpf("1e-15"),
            f"the integral is 1 to {mp.nstr(abs(integral - 1), 3)}",
        ),
    ]


@derivation("pl.eta")
def check_eta():
    """The pion has its largest momentum with the two protons at rest
    together: a two-body decay of sqrt(s) into the masses 2 m_p and m_pi0.
    Its momentum squared, lambda(s, 4 m_p^2, m_pi0^2)/(4 s), over m_pi0^2 is
    the square of the page's eta, which is eq. 3 of Kafexhiu et al."""
    eta = kaf_page().eta
    lam_ = (
        s**2
        + (4 * m_p**2) ** 2
        + m0**4
        - 2 * s * 4 * m_p**2
        - 2 * s * m0**2
        - 2 * 4 * m_p**2 * m0**2
    )
    return [
        in_source("eq. 3 (TeX)", KAF, *KAF_ETA),
        same_as_source(
            "eq. 3 as the page writes it",
            eta,
            KAF_ETA[0],
            {"s": s, "m_p": m_p, r"m_\pi": m0},
        ),
        exact("eta^2 = lambda/(4 s m_pi0^2)", eta**2 - lam_ / (4 * s * m0**2)),
    ]


@derivation("pl.sigma2")
def check_sigma2():
    """The page's eq. 5 and its range, 0.56 to 2 GeV, are those of Kafexhiu et
    al."""
    lo_, hi_ = page_number(
        "Their eq. 5 holds from", r"eq\. 5 holds from ([\d.]+) to (\d+) GeV"
    )
    return [
        in_source("eq. 5 (TeX)", KAF, *KAF_2PI),
        same_as_source(
            "eq. 5 as the page writes it",
            kaf_page().s2,
            KAF_2PI[0],
            {"T_p": T},
            *RM,
        ),
        in_pdf(
            "eq. 5 and its range (p. 4)",
            KAF_PDF,
            4,
            *KAF_2PI_PDF,
            f"{lo_} GeV ≤ Tp ≤ {hi_} GeV. For Tp < {lo_} GeV, σ2π = 0.",
        ),
    ]


@derivation("pl.inel")
def check_inel():
    """The page's eq. 1 is that of Kafexhiu et al. Their log is the natural
    logarithm: the page writes ln."""
    return [
        in_source("eq. 1 and its threshold (TeX)", KAF, *KAF_INEL, KAF_TH),
        *kaf_sources()["inel"],
        in_pdf("the threshold (p. 2)", KAF_PDF, 2, KAF_TH_PDF),
    ]


@derivation("pl.mult6")
def check_mult6():
    """The page's eq. 6 and Q_p are those of Kafexhiu et al."""
    return [
        in_source("eq. 6 and Q_p (TeX)", KAF, *KAF_MULT6),
        *kaf_sources()["mult6"],
    ]


@derivation("pl.mult7")
def check_mult7():
    """The page's eq. 7 and its Geant 4 coefficients are those of Kafexhiu
    et al. (TeX and Table IV of the PDF). Their other three models start at 50
    or 100 GeV, so all four give one sigma_pi below 50 GeV."""
    return [
        *kaf_sources()["mult7"],
        in_source(
            "eq. 7, xi_p and the Geant 4 row (TeX)",
            KAF,
            *KAF_MULT7,
            KAF_GEANT4_TEX,
        ),
        in_pdf(
            "Table IV and its Geant 4 row (p. 5)",
            KAF_PDF,
            5,
            "TABLE IV",
            KAF_GEANT4_PDF,
        ),
        Result(
            "the page's coefficients",
            kaf_page().coeffs == KAF_GEANT4,
            ", ".join(kaf_page().coeffs),
        ),
        in_source("the ranges of the other models (TeX)", KAF, *KAF_OTHERS_TEX),
        Result(
            "the page's sentence on the four models",
            "which AM³ can take above 50 or 100 GeV. All four give the same "
            r"$\sigma_\pi$ below 50 GeV" in L.text(),
            "",
        ),
    ]


@derivation("pl.sigma")
def check_sigma():
    """sigma_pi is sigma_1pi + sigma_2pi below 2 GeV and sigma_inel <n> above,
    as in Kafexhiu et al. (their p. 5)."""
    eq = L.display(r"\sigma_\pi = \sigma_{1\pi} + \sigma_{2\pi}")
    s1, s2, si, n = sp.symbols("s1 s2 s_inel n", positive=True)
    page_tok = {
        r"\sigma_{1\pi}": s1,
        r"\sigma_{2\pi}": s2,
        r"\sigma_\mathrm{inel}": si,
        r"\langle n_{\pi^0}\rangle": n,
    }
    tex_tok = {
        r"\sigma_{1\pi}": s1,
        r"\sigma_{2\pi}": s2,
        r"\sigma_{\rm inel}": si,
        r"\langle n_{\pi^0} \rangle": n,
    }
    below, above = (rhs(p) for p in latex.parts(eq))
    without = (("(T_p)", ""), (r"\left", ""), (r"\right", ""))
    return [
        in_source("sigma_pi in the text (TeX)", KAF, *KAF_SIGMA),
        same_as_source(
            "below 2 GeV",
            exact_sympy(below, page_tok),
            KAF_SIGMA[0],
            tex_tok,
            *without,
        ),
        same_as_source(
            "from 2 GeV on",
            exact_sympy(above, page_tok),
            "= " + KAF_SIGMA[1],
            tex_tok,
            *without,
        ),
        in_pdf(
            "the two ranges (p. 5)",
            KAF_PDF,
            5,
            "≤ Tp < 2 GeV the π0 production cross section is given by",
            "For energies between 2 GeV ≤ Tp",
        ),
    ]


def thresholds_page():
    th = L.display(r"T_p^\mathrm{th} = 2m_{\pi^0} + \frac{m_{\pi^0}^2}{2m_p}")
    tok = {r"m_{\pi^0}": m0, r"m_\pi": mpi, "m_p": m_p}
    return tuple(
        exact_sympy(rhs(L.part(th, start)), tok)
        for start in (r"T_p^\mathrm{th} =", "T_2 =")
    )


@derivation("pl.threshold")
def check_threshold():
    """sqrt(s) >= M_X with s = 2 m_p (T_p + 2 m_p) gives T_p >= (M_X^2 - 4
    m_p^2)/2 m_p. For M_X = 2 m_p + m_pi0 and 2 m_p + 2 m_pi, it gives the
    page's thresholds, 0.2797 GeV (as Kafexhiu et al. print it) and 0.5998
    GeV with the code's masses. With the neutron's mass, pp -> p n pi+ starts
    at 0.2923 GeV, as the docstring of low_energy.mojo says (Limits)."""
    t_th, t_2 = thresholds_page()
    t = lambda MX: (MX**2 - 4 * m_p**2) / (2 * m_p)
    p_th, p_2 = page_number(
        "With the masses of the code, $T_p^\\mathrm{th}$",
        r"\$T_p\^\\mathrm\{th\}\$ = ([\d.]+) GeV, as Kafexhiu et al\. give it, and \$T_2\$ = ([\d.]+) GeV",
    )
    (doc_n,) = mojo_constants.in_docstring(
        "physics/proton_proton/low_energy.mojo",
        r"The model starts the pi\+ at the threshold of the pi0\. With the "
        r"mass of the neutron, their own threshold is T_p = ([\d.]+) GeV\.",
    )
    n_th = t(CONST["MASS_P"] + CONST["MASS_N"] + CONST["MASS_PI"]).subs(
        m_p, CONST["MASS_P"]
    )
    return [
        exact("pp pi0", t_th - t(2 * m_p + m0)),
        exact("pp pi+ pi-", t_2 - t(2 * m_p + 2 * mpi)),
        in_source("the threshold of Kafexhiu et al. (TeX)", KAF, KAF_TH),
        rounds("T_th [GeV]", mpf(t_th.subs(CODE_MASSES)), p_th),
        rounds("T_2 [GeV]", mpf(t_2.subs(CODE_MASSES)), p_2),
        rounds(
            "the pi+ threshold with the neutron [GeV]",
            mpf(n_th),
            doc_n,
            "the docstring",
        ),
    ]


@derivation("pl.isospin")
def check_isospin():
    """The Clebsch-Gordan coefficients of |1,1> = N (x) Delta and of Delta+ =
    N (x) pi give the page's probabilities. So a collision makes 5/6 pi+,
    1/6 pi0 and no pi-: R+ = 5, the ratio of the page below 1 GeV. PDG 2026
    gives the isospin 3/2 and the N pi fraction 99.4 %."""
    eq = L.display(r"P(\mathrm{n}\Delta^{++}) = \frac{3}{4}")
    half, three = sp.Rational(1, 2), sp.Rational(3, 2)
    cg = {
        r"P(\mathrm{n}\Delta^{++}) =": CG(
            half, -half, three, three, 1, 1
        ).doit()
        ** 2,
        r"P(\mathrm{p}\Delta^+) =": CG(half, half, three, half, 1, 1).doit()
        ** 2,
        r"P(\Delta^+ \to \mathrm{p}\pi^0) =": CG(
            half, half, 1, 0, three, half
        ).doit()
        ** 2,
        r"P(\Delta^+ \to \mathrm{n}\pi^+) =": CG(
            half, -half, 1, 1, three, half
        ).doit()
        ** 2,
    }
    out = [
        exact(
            f"{k[:-2]} from the Clebsch-Gordan coefficient",
            exact_sympy(rhs(L.part(eq, k)), {}) - v,
        )
        for k, v in cg.items()
    ]
    pip = (
        cg[r"P(\mathrm{n}\Delta^{++}) ="]
        + cg[r"P(\mathrm{p}\Delta^+) ="]
        * cg[r"P(\Delta^+ \to \mathrm{n}\pi^+) ="]
    )
    pi0 = (
        cg[r"P(\mathrm{p}\Delta^+) ="]
        * cg[r"P(\Delta^+ \to \mathrm{p}\pi^0) ="]
    )
    return out + [
        Result(
            "the page's pions per collision",
            "$3/{4} + 1/{12} = 5/{6}$ $\\pi^+$, $1/{4} \\times 2/{3} = 1/{6}$ $\\pi^0$"
            in L.text()
            and pip == sp.Rational(5, 6)
            and pi0 == sp.Rational(1, 6),
            f"pi+ {pip}, pi0 {pi0}",
        ),
        Result(
            "R+ = 5 and R- = 0 on the page",
            pip / pi0 == 5
            and r"cross sections of the $\pi^+$ and the $\pi^0$ is 5."
            in L.text()
            and r"The ratio $R_{-}$ of the $\pi^-$ and the $\pi^0$ is 0."
            in L.text(),
            f"{pip / pi0}",
        ),
        in_pdf(
            "the isospin of the Delta(1232) (p. 1)", PDG_D, 1, PDG_D_ISOSPIN
        ),
        in_pdf("the N pi fraction (p. 5)", PDG_D, 5, PDG_D_NPI),
        Result(
            "the page's N pi fraction",
            "99.4% of its decays give" in L.text(),
            "99.4%",
        ),
    ]


def blattnig_totals_page():
    eq = L.display(r"\sigma_{\pi^0} = \left(0.007 + 0.1\frac{\ln T_p}{T_p}")
    return [
        exact_sympy(rhs(L.part(eq, k)), {"T_p": T})
        for k in (r"\sigma_{\pi^+} =", r"\sigma_{\pi^0} =", r"\sigma_{\pi^-} =")
    ]


@derivation("pl.totals")
def check_totals():
    """The page's eqs. 29-31 are those of Blattnig et al. (TeX and PDF). At
    2 GeV, the ratios are 1.660 and 0.4347."""
    page = blattnig_totals_page()
    out = [
        in_source("eqs. 29-31 (TeX)", BL, *BL_TOTALS),
        in_pdf("eqs. 29-31 (p. 16)", BL_PDF, 16, *BL_TOTALS_PDF),
    ]
    out += [
        same_as_source(
            f"eq. {29 + n} as the page writes it", f, BL_TOTALS[n], {r"\X": T}
        )
        for n, f in enumerate((page[1], page[0], page[2]))
    ]
    rp, rm = page_number(
        "At 2 GeV, the ratios are",
        r"\$\\hat R_\+\$ = ([\d.]+) and \$\\hat R_-\$ = ([\d.]+)\.",
    )
    at_2 = [mpf(f.subs(T, 2)) for f in page]
    out += [
        rounds("R+ at 2 GeV", at_2[0] / at_2[1], rp),
        rounds("R- at 2 GeV", at_2[2] / at_2[1], rm),
    ]
    return out


def ratio_page():
    eq = L.display(r"R_+ = 5^{1 - u}\hat R_+^{\thinspace u}")
    Rp, Rm, u, t2 = sp.symbols("Rp Rm u T_2", positive=True)
    rp = exact_sympy(rhs(L.part(eq, "R_+ =")), {r"\hat R_+": Rp, "u": u})
    uu = exact_sympy(
        rhs(L.part(eq, "u =")), {r"\ln(T_p/\mathrm{GeV})": sp.log(T)}
    )
    rm = exact_sympy(
        rhs(L.part(eq, "R_- =")),
        {r"\hat R_-": Rm, "T_p": T, "T_2": t2, r"\mathrm{GeV}": 1},
    )
    return rp, rm, uu, (Rp, Rm, u, t2)


@derivation("pl.ratio")
def check_ratio():
    """The page's R+ goes from 5 at 1 GeV to the ratio of Blattnig et al. at
    2 GeV, and ln R+ is linear in ln T_p. Its R- goes from 0 at T_2 to the
    ratio at 2 GeV, linear in T_p. So both ratios are continuous."""
    rp, rm, uu, (Rp, Rm, u, t2) = ratio_page()
    w = sp.Symbol("ln_T", real=True)
    log_rp = sp.expand_log(
        sp.log(rp.subs(u, uu.subs(T, sp.exp(w)))), force=True
    )
    return [
        exact("R+ = 5 at 1 GeV", rp.subs(u, uu.subs(T, 1)) - 5),
        exact(
            "R+ at 2 GeV is the ratio of the fits",
            rp.subs(u, uu.subs(T, 2)) - Rp,
        ),
        Result(
            "ln R+ is linear in ln T_p",
            sp.simplify(sp.diff(log_rp, w, 2)) == 0,
            f"ln R+ = {sp.simplify(log_rp)}",
        ),
        exact("R- = 0 at T_2", rm.subs(T, t2)),
        exact("R- at 2 GeV is the ratio of the fits", rm.subs(T, 2) - Rm),
        exact("R- is linear in T_p", sp.diff(rm, T, 2)),
    ]


@derivation("pl.b1")
def check_b1():
    """The page's eq. B1, the limits of its step functions and its gamma_pm are
    those of Moskalenko & Strong (TeX). They write gamma_Delta^pm for the
    page's gamma_pm. The PDF holds the numbers of the equations."""
    eq = L.display(r"f_\pi = \frac{1}{4m_\pi\gamma_\pi^\prime\beta_\pi^\prime}")
    gp, bp, g1, b1, g2, b2, H1, H2 = sp.symbols(
        "gp bp g1 b1 g2 b2 H1 H2", positive=True
    )
    page_tok = {
        r"m_\pi": mpi,
        r"\gamma_\pi^\prime": gp,
        r"\beta_\pi^\prime": bp,
        r"\gamma_+": g1,
        r"\beta_+": b1,
        r"\gamma_-": g2,
        r"\beta_-": b2,
        "H_+": H1,
        "H_-": H2,
    }
    tex_tok = {
        r"m_\pi": mpi,
        r"\gamma'_\pi": gp,
        r"\beta'_\pi": bp,
        r"\gamma^+_\Delta": g1,
        r"\beta^+_\Delta": b1,
        r"\gamma^-_\Delta": g2,
        r"\beta^-_\Delta": b2,
        "S_+": H1,
        "S_-": H2,
    }
    read = lambda tex: exact_sympy(tex.replace(r"\frac1", r"\frac{1}"), tex_tok)
    pieces, limits = [], []
    for tex, name in zip(MS_B1[1:3], ("S_+", "S_-")):
        head, inside = tex.split(" H[ ")
        point, ends = inside.removesuffix(" ]").split("; ")
        pieces.append(read(head.removeprefix("+") + " " + name))
        limits.append((point, [read(v) for v in ends.split(", ")]))
    theirs = read(rhs(MS_B1[0])) * sum(pieces)
    out = [
        in_source("eq. B1 and gamma_pm (TeX)", MS, *MS_B1),
        in_pdf(
            "eqs. B1 and B2 (p. 10)", MS_PDF, 10, "(B1)", "(B2)", "B.1. Stecker"
        ),
        exact(
            "eq. B1 as the page writes it",
            exact_sympy(rhs(L.part(eq, r"f_\pi =")), page_tok) - theirs,
        ),
    ]
    ends = [
        L.inline(r"\gamma_\pm\gamma_\pi^\prime(1 - \beta_\pm\beta_\pi^\prime)"),
        L.inline(r"\gamma_\pm\gamma_\pi^\prime(1 + \beta_\pm\beta_\pi^\prime)"),
    ]
    for (point, theirs_), sign in zip(limits, (1, -1)):
        ours = [exact_sympy(latex.instantiate(v, sign), page_tok) for v in ends]
        out.append(
            exact(
                f"the limits of H{'+' if sign > 0 else '-'}",
                (ours[0] - theirs_[0]) ** 2 + (ours[1] - theirs_[1]) ** 2,
            )
        )
        out.append(Result("in gamma_pi", point == r"\gamma_\pi", point))
    gc, bc, gd, bd = sp.symbols("gc bc gd bd", positive=True)
    page_g = {
        r"\gamma_c": gc,
        r"\beta_c": bc,
        r"\gamma_\Delta^\ast": gd,
        r"\beta_\Delta^\ast": bd,
    }
    tex_g = {
        r"\gamma_c": gc,
        r"\beta_c": bc,
        r"\gamma^*_\Delta": gd,
        r"\beta^*_\Delta": bd,
    }
    for sign in (1, -1):
        ours = latex.instantiate(rhs(L.part(eq, r"\gamma_\pm =")), sign)
        theirs_ = latex.instantiate(MS_B1[-1].strip("$").split("=")[1], sign)
        out.append(
            exact(
                f"gamma_{'+' if sign > 0 else '-'} as the page writes it",
                exact_sympy(ours, page_g) - exact_sympy(theirs_, tex_g),
            )
        )
    boost = gc * (gd + bc * gd * bd)
    ours = latex.instantiate(rhs(L.part(eq, r"\gamma_\pm =")), 1)
    out.append(
        exact(
            "gamma_+ is the boost of the forward Delta",
            exact_sympy(ours, page_g) - boost,
        )
    )
    return out


@derivation("pl.gc")
def check_gc():
    """With s = 2 m_p (T_p + 2 m_p), sqrt(s)/2 m_p of Moskalenko & Strong
    equals (T_p + 2 m_p)/sqrt(s): the total energy E_p + m_p over sqrt(s)."""
    eq = L.display(
        r"\gamma_c = \frac{\sqrt{s}}{2m_p} = \frac{T_p + 2m_p}{\sqrt{s}}"
    )
    part = L.part(eq, r"\gamma_c =")
    _, a, b = latex.sides(part)
    tok = {"s": s, "m_p": m_p, "T_p": T}
    A = exact_sympy(a, tok)
    B = exact_sympy(b, tok).subs(T, s / (2 * m_p) - 2 * m_p)
    return [
        exact("the two forms of gamma_c", A - B),
        in_source("gamma_c (TeX)", MS, MS_GC),
        same_as_source(
            "gamma_c of Moskalenko & Strong",
            A,
            MS_GC,
            tok,
            ("/2m_p", "/(2m_p)"),
        ),
        same_as_source(
            "gamma_CM of Kafexhiu et al., eq. 10",
            exact_sympy(b, tok),
            KAF_EMAX[2],
            tok,
        ),
    ]


@derivation("pl.gstar")
def check_gstar():
    """Two-body kinematics: the Delta of sqrt(s) -> Delta N has the energy
    (s + m_Delta^2 - m_p^2)/2 sqrt(s), and the pion of Delta -> N pi has
    (m_Delta^2 + m_pi^2 - m_p^2)/2 m_Delta. The form that Moskalenko &
    Strong print for gamma* differs: it has m_p for m_p^2."""
    eq = L.display(
        r"\gamma_\Delta^\ast = \frac{s + m_\Delta^2 - m_p^2}{2\sqrt{s}m_\Delta}"
    )
    tok = {r"m_\Delta": mD, r"m_\pi": mpi, "m_p": m_p, "s": s}
    gd = exact_sympy(rhs(L.part(eq, r"\gamma_\Delta^\ast =")), tok)
    gp = exact_sympy(rhs(L.part(eq, r"\gamma_\pi^\prime =")), tok)
    two_body = lambda M, m1, m2: (M**2 + m1**2 - m2**2) / (2 * M)
    printed = exact_sympy(
        L.inline(r"(s + m_\Delta^2 - m_p)/2\sqrt{s}m_\Delta"), tok
    )
    return [
        exact("gamma* of the page", gd - two_body(sp.sqrt(s), mD, m_p) / mD),
        exact("gamma' of the page", gp - two_body(mD, mpi, m_p) / mpi),
        exact_fails("the printed gamma* differs", printed - gd),
        in_source(
            "the printed gamma* and gamma' (TeX)", MS, MS_GSTAR, MS_GPRIME
        ),
        in_pdf("the printed gamma* (p. 10)", MS_PDF, 10, MS_GSTAR_PDF),
    ]


@derivation("pl.box")
def check_box():
    """A pion of the energy m_pi gamma' in the rest frame of the Delta,
    isotropic there, has the lab energy m_pi gamma_pm gamma' (1 + beta_pm
    beta' cos), even in cos. So it spreads over the page's box, and the
    factor of eq. B1 puts half a pion in each box."""
    eq = L.display(
        r"\varepsilon_\pm^\mathrm{lo} = m_\pi\gamma_\pm\gamma_\pi^\prime"
    )
    g, gp, b, bp = sp.symbols("g gp b bp", positive=True)
    lo_, hi_ = sp.symbols("lo hi")
    tok = {
        r"m_\pi": mpi,
        r"\gamma_\pm": g,
        r"\gamma_\pi^\prime": gp,
        r"\beta_\pm": b,
        r"\beta_\pi^\prime": bp,
    }
    lo_e = exact_sympy(rhs(L.part(eq, r"\varepsilon_\pm^\mathrm{lo} =")), tok)
    hi_e = exact_sympy(rhs(L.part(eq, r"\varepsilon_\pm^\mathrm{hi} =")), tok)
    ratio = L.part(eq, r"\frac{\varepsilon_\pm^\mathrm{hi}")
    left, right = latex.sides(ratio)
    tok2 = {
        **tok,
        r"\varepsilon_\pm^\mathrm{hi}": hi_,
        r"\varepsilon_\pm^\mathrm{lo}": lo_,
    }
    q = exact_sympy(left, tok2).subs({hi_: hi_e, lo_: lo_e})
    lab = mpi * g * gp * (1 + b * bp * c)
    return [
        exact("the lower end of the box (cos = -1)", lo_e - lab.subs(c, -1)),
        exact("the upper end of the box (cos = 1)", hi_e - lab.subs(c, 1)),
        exact("half a pion per box", q - exact_sympy(right, {})),
        exact(
            "the right side is 1/2", exact_sympy(right, {}) - sp.Rational(1, 2)
        ),
    ]


F_PI = sp.Symbol("f_pi", positive=True)
B2_TOKENS = {
    r"m_\Delta": mD,
    r"m_\pi": mpi,
    "m_p": m_p,
    "s": s,
    r"\Gamma": G,
}


def b2_page():
    eq = L.display(
        r"F_\pi = \Gamma\left[\arctan\frac{\sqrt{s} - m_p - m_\Delta^0}{\Gamma}"
    )
    tok = {**B2_TOKENS, r"m_\Delta^0": m0D, r"f_\pi": F_PI}
    factor, integral = rhs(eq).split(r"\int_{")
    lo_, rest = integral.split("}^{", 1)
    hi_, integrand = rest.split(r"}\frac", 1)
    # parse_latex needs brackets around the argument of each arctan.
    factor = re.sub(
        r"\\arctan(\\frac\{(?:[^{}]|\{[^{}]*\})*\}\{[^{}]*\})",
        r"\\arctan(\1)",
        factor,
    )
    integrand = r"\frac" + integrand.replace(r"\thinspace dm_\Delta", "")
    return (
        exact_sympy(factor, tok),
        (exact_sympy(lo_, tok), exact_sympy(hi_, tok)),
        exact_sympy(integrand, tok),
    )


@derivation("pl.b2")
def check_b2():
    """The page's eq. B2 is that of Moskalenko & Strong (TeX), with arctan for
    their tan^-1: the factor, the limits of the integral and the integrand."""
    factor, limits, integrand = b2_page()
    tok = {**B2_TOKENS, r"m^0_\Delta": m0D, r"f_\pi": F_PI, "d": 1}
    tex = MS_B2[0].split("=", 1)[1] + " " + MS_B2[1]
    for a, b in (
        (r"\left\{", r"\left("),
        (r"\right\}", r"\right)"),
        (r"\tan^{-1}", r"\arctan"),
        (r"} \Gamma \right)", r"}{\Gamma} \right)"),
        (r"\frac {", r"\frac{"),
    ):
        tex = tex.replace(a, b)
    lo_, rest = MS_B2[2].removeprefix(r"\int_{").split("}^{", 1)
    hi_, rest = rest.split("} dm_\\Delta \\, ")
    rest = rest.replace(r"(\varepsilon_\pi, \varepsilon_p; m_\Delta)", "")
    rest = rest.replace(r"\frac {", r"\frac{").replace("} {(", "}{(")
    return [
        in_source("eq. B2 (TeX)", MS, *MS_B2),
        exact("the factor of eq. B2", factor - exact_sympy(tex, tok)),
        exact(
            "the limits of the integral",
            (limits[0] - exact_sympy(lo_, tok)) ** 2
            + (limits[1] - exact_sympy(hi_, tok)) ** 2,
        ),
        exact("the integrand", integrand - exact_sympy(rest, tok)),
    ]


@derivation("pl.arctan")
def check_arctan():
    """da/dm_Delta is the Breit-Wigner weight, so the weights of eq. B2 sum to
    a_hi - a_lo, and its factor in front makes F_pi the mean of f_pi over an
    even a. The 48 Gauss-Legendre weights of the page sum to 2, so each node
    has half its weight."""
    eq = L.display(r"a = \arctan\frac{m_\Delta - m_\Delta^0}{\Gamma}")
    tok = {r"m_\Delta^0": m0D, r"m_\Delta": mD, r"\Gamma": G}
    a = exact_sympy(rhs(L.part(eq, "a =")), tok)
    da = exact_sympy(rhs(L.part(eq, r"\frac{da}{dm_\Delta} =")), tok)
    lo_, hi_ = sp.symbols("m_lo m_hi", positive=True)
    norm = sp.integrate(da, (mD, lo_, hi_))
    _, w = np.polynomial.legendre.leggauss(48)
    factor, (m_lo, m_hi), integrand = b2_page()
    width = a.subs(mD, m_hi) - a.subs(mD, m_lo)
    return [
        exact("da/dm is the page's weight", sp.diff(a, mD) - da),
        exact(
            "the weights integrate to a_hi - a_lo",
            sp.simplify(norm - (a.subs(mD, hi_) - a.subs(mD, lo_))),
        ),
        exact(
            "eq. B2 is the mean of f_pi over a: factor times integrand = "
            "f_pi da/dm / (a_hi - a_lo)",
            factor * integrand - F_PI * da / width,
        ),
        Result(
            "the 48 weights sum to 2",
            abs(w.sum() - 2) < 1e-13,
            f"{w.sum():.15f}",
        ),
    ]


@derivation("pl.width")
def check_width():
    """1/((m - m0)^2 + Gamma^2) falls to half its peak at m - m0 = +-Gamma, so
    its full width is 2 Gamma, and Gamma is half the full width of PDG 2026.
    The centers of the PDG ranges are 1232 and 117 MeV, the values of the
    page. Moskalenko & Strong's note on Gamma is in their TeX and PDF."""
    bw = 1 / ((mD - m0D) ** 2 + G**2)
    pm = page_number(
        "PDG 2026 gives the Breit–Wigner mass",
        r"Breit–Wigner mass of the \$\\Delta\(1232\)\$ as (\d+) to (\d+) MeV",
    )
    pw = page_number(
        "It gives the full width $\\Gamma_\\Delta$",
        r"full width \$\\Gamma_\\Delta\$ as (\d+) to (\d+) MeV",
    )
    center = lambda p: (int(p[0]) + int(p[1])) / 2
    eq = L.display(
        r"\Gamma = \frac{\Gamma_\Delta}{2} = 58.5\thinspace\mathrm{MeV}"
    )
    m_page = float(
        rhs(L.part(eq, r"m_\Delta^0 =")).replace(r"\thinspace\mathrm{MeV}", "")
    )
    g_page = float(
        latex.sides(L.part(eq, r"\Gamma ="))[2].replace(
            r"\thinspace\mathrm{MeV}", ""
        )
    )
    return [
        exact(
            "half the peak at m - m0 = Gamma",
            bw.subs(mD, m0D + G) - bw.subs(mD, m0D) / 2,
        ),
        in_pdf("the Breit-Wigner mass (p. 3)", PDG_D, 3, PDG_D_MASS),
        in_pdf("the Breit-Wigner width (p. 4)", PDG_D, 4, PDG_D_WIDTH),
        Result(
            "the page's ranges and centers",
            pm == ("1230", "1234")
            and pw == ("114", "120")
            and m_page == center(pm)
            and g_page == center(pw) / 2,
            f"{m_page} MeV, {g_page} MeV",
        ),
        in_source(
            "the note on Gamma (TeX)",
            MS,
            "(note that $\\Gamma$ here is a factor of 2 higher than the value usually given in particle data tables)",
        ),
        in_pdf("the note on Gamma (p. 10)", MS_PDF, 10, MS_NOTE),
    ]


def number(text):
    mantissa, power = split_number(text.replace("−", "-"))
    return sp.Rational(mantissa) * sp.Integer(10) ** power


def readme_table():
    rows = L.table("| $k$ | $B_k$ | $D_k$ | $H_k$ |")
    cols = list(zip(*rows))
    return [int(k) for k in cols[0]], [
        [number(v) for v in col] for col in cols[1:]
    ]


def tex_table(letter):
    tex = latex.tex_source(BL)
    found = {}
    for m in re.finditer(
        rf"\$\s*{letter}_\{{?(\d+)\}}?\s*=\s*([^$]+?)\s*\$", tex
    ):
        found.setdefault(int(m.group(1)), m.group(2))
    return [number(found[k]) for k in range(1, 18)]


def same_table(letter, number, page):
    what = f"the table's {letter}_k are those of Table {number} (TeX)"
    if latex.tex_source(BL) is None:
        return absent(what, BL)
    return Result(what, page == tex_table(letter), f"{len(page)} constants")


def blattnig_page(letter):
    eq = L.display(
        rf"F_2 = {letter}_1T_\pi^{{{letter}_2}} + {letter}_3T_p^{{{letter}_4}}"
    )
    Tpi, F1, F2 = sp.symbols("T_pi F1 F2", positive=True)
    k = sp.symbols(f"{letter}1:18")
    tok = {r"T_\pi": Tpi, "T_p": T, "F_1": F1, "F_2": F2}
    for n in range(1, 18):
        tok[f"{letter}_{n}" if n < 10 else f"{letter}_{{{n}}}"] = k[n - 1]
    f2 = exact_sympy(rhs(L.part(eq, "F_2 =")), tok)
    f1 = exact_sympy(rhs(L.part(eq, "F_1 =")), tok)
    ds = exact_sympy(rhs(L.part(eq, r"\frac{d\sigma}{dE} =")), tok)
    return ds.subs({F1: f1, F2: f2}), k, Tpi


def blattnig_sources(letter, eq, number, tex_letter=None):
    """The TeX writes \\X for T_p and \\Y for T_pi. Eq. 28 has the constants
    H_k for the D_k of eq. 26."""
    disp = L.display(
        rf"F_2 = {letter}_1T_\pi^{{{letter}_2}} + {letter}_3T_p^{{{letter}_4}}"
    )
    Tpi, F1, F2 = sp.symbols("T_pi F1 F2", positive=True)
    k = sp.symbols(f"{letter}1:18")
    names = lambda c: {
        (f"{c}_{n}" if n < 10 else f"{c}_{{{n}}}"): k[n - 1]
        for n in range(1, 18)
    }
    page_tok = {r"T_\pi": Tpi, "T_p": T, "F_1": F1, "F_2": F2}
    page_tok |= names(letter)
    tex_tok = {r"\X": T, r"\Y": Tpi, "F_1": F1, "F_2": F2}
    tex_tok |= names(tex_letter or letter)
    braces = ((r"\sqrt \X", r"\sqrt{\X}"), (r"\sqrt \Y", r"\sqrt{\Y}"))
    out = []
    for start, snippet in zip(("F_2 =", "F_1 =", r"\frac{d\sigma}{dE} ="), eq):
        page = exact_sympy(rhs(L.part(disp, start)), page_tok)
        tex = snippet if "=" in snippet else "= " + snippet
        what = f"eq. {number}: {start[:-2]} as the page writes it"
        out.append(same_as_source(what, page, tex, tex_tok, *braces))
    return out


@derivation("pl.bl0")
def check_bl0():
    """The page's eq. 24 and the B_k of its table are those of Blattnig et
    al. (TeX and PDF)."""
    ks, (B, _, _) = readme_table()
    return [
        in_source("eq. 24 (TeX)", BL, *BL_EQ24),
        *blattnig_sources("B", BL_EQ24, 24),
        in_pdf("eq. 24 (p. 14)", BL_PDF, 14, BL_EQ24_PDF),
        in_pdf("the ranges of the fits (p. 14)", BL_PDF, 14, BL_RANGE_PDF),
        same_table("B", 2, B),
        Result("the table's k", ks == list(range(1, 18)), "1 to 17"),
    ]


@derivation("pl.blc")
def check_blc():
    """The page's eq. 26 and the D_k and H_k of its table are those of
    Blattnig et al. (TeX). Their eq. 28 is the page's eq. 26 with the H_k for
    the D_k."""
    _, (_, Dk, H) = readme_table()
    return [
        in_source("eqs. 26 and 28 (TeX)", BL, *BL_EQ26, *BL_EQ28),
        *blattnig_sources("D", BL_EQ26, 26),
        *blattnig_sources("D", BL_EQ28, 28, "H"),
        same_table("D", 4, Dk),
        same_table("H", 6, H),
    ]


def emax_page():
    eq = L.display(
        r"E_\pi^\mathrm{cm} = \frac{s - 4m_p^2 + m_\pi^2}{2\sqrt{s}}"
    )
    Ecm, Pcm, gc_, bc_ = sp.symbols("Ecm Pcm gc bc", positive=True)
    tok = {
        r"E_\pi^\mathrm{cm}": Ecm,
        r"P_\pi^\mathrm{cm}": Pcm,
        r"\gamma_c": gc_,
        r"\beta_c": bc_,
        "m_p": m_p,
        r"m_\pi": mpi,
        "s": s,
    }
    out = types.SimpleNamespace(
        e_cm=exact_sympy(rhs(L.part(eq, r"E_\pi^\mathrm{cm} =")), tok),
        e_max=exact_sympy(rhs(L.part(eq, r"E_\pi^\mathrm{max} =")), tok),
        p_cm=exact_sympy(rhs(L.part(eq, r"P_\pi^\mathrm{cm} =")), tok),
        symbols=(Ecm, Pcm, gc_, bc_),
    )
    gamma = (T + 2 * m_p) / sp.sqrt(s)
    out.full = (
        out.e_max.subs(
            {Pcm: out.p_cm, gc_: gamma, bc_: sp.sqrt(1 - 1 / gamma**2)}
        )
        .subs(Ecm, out.e_cm)
        .subs(s, 2 * m_p * (T + 2 * m_p))
    )
    return out


@derivation("pl.emax")
def check_emax():
    """The page's eq. 10 is that of Kafexhiu et al. (TeX and PDF), for a
    pion of each charge. It is the two-body energy of a pion against the mass
    2 m_p, and the boost of a pion that moves forwards. For the pi0,
    P_cm = m_pi0 eta. The spectra of Blattnig et al. hold less than 0.04 %
    of their pions below a kinetic energy of 1 MeV, where the code starts
    them."""
    page = emax_page()
    Ecm, Pcm, gc_, bc_ = page.symbols
    tex_tok = {
        r"E_\pi^{CM}": Ecm,
        r"P_\pi^{CM}": Pcm,
        r"\gamma_{CM}": gc_,
        r"\beta_{CM}": bc_,
        "m_p": m_p,
        r"m_\pi": mpi,
        "s": s,
    }
    eta, lo = kaf_page().eta, low()
    W = sp.sqrt(s)
    out = [
        in_source("eq. 10 and P_cm (TeX)", KAF, *KAF_EMAX),
        in_pdf("eq. 10 (p. 6)", KAF_PDF, 6, *KAF_EMAX_PDF),
        same_as_source("E_cm of eq. 10", page.e_cm, KAF_EMAX[0], tex_tok),
        same_as_source("E_max of eq. 10", page.e_max, KAF_EMAX[1], tex_tok),
        same_as_source("P_cm after eq. 10", page.p_cm, KAF_EMAX[3], tex_tok),
        exact(
            "the two protons, at rest together, take the rest of sqrt(s)",
            (W - page.e_cm) ** 2 - (2 * m_p) ** 2 - (page.e_cm**2 - mpi**2),
        ),
        exact(
            "P_cm = m_pi0 eta for the pi0",
            (page.p_cm**2).subs(Ecm, page.e_cm).subs(mpi, m0) - (m0 * eta) ** 2,
        ),
    ]
    worst = mp.mpf(0)
    with mp.workdps(20):
        for t in (3, 5, 7, mp.mpf("10.08")):
            for ch, name in ((0, "MASS_PI"), (1, "MASS_PI0"), (2, "MASS_PI")):
                top = lo.pion_max_energy(t, MP[name]) - MP[name]
                g = lambda e, ch=ch, t=t: lo.blattnig_spectrum(ch, t, e)
                below = mp.quad(g, [0, mp.mpf("1e-4"), mp.mpf("1e-3")])
                total = mp.quad(
                    g,
                    [0, mp.mpf("1e-3"), mp.mpf("0.01"), mp.mpf("0.1"), 1, top],
                )
                worst = max(worst, below / total)
    out.append(
        Result(
            "less than 0.04 % below 1 MeV, at T_p = 3-10 GeV",
            worst < mp.mpf("4e-4")
            and "less than 0.04% of their pions" in L.text(),
            f"at most {mp.nstr(worst * 100, 3)} %",
        )
    )
    return out


@derivation("pl.blend")
def check_blend():
    """The page's mix is the isobar model at 3 GeV and the fits at 7 GeV, and
    linear in T_p in between. Moskalenko & Strong join their models between 3
    and 7 GeV with a linear connection (TeX and PDF)."""
    eq = L.display(r"Y_q = (1 - v)Y_q^\mathrm{iso} + vY_q^\mathrm{fit}")
    iso, fit, v = sp.symbols("Y_iso Y_fit v", positive=True)
    mix = exact_sympy(
        rhs(L.part(eq, "Y_q =")),
        {r"Y_q^\mathrm{iso}": iso, r"Y_q^\mathrm{fit}": fit, "v": v},
    )
    share = exact_sympy(
        rhs(L.part(eq, "v =")).replace(r"\thinspace\mathrm{GeV}", ""),
        {"T_p": T},
    )
    mix = mix.subs(v, share)
    return [
        exact("the isobar model at 3 GeV", mix.subs(T, 3) - iso),
        exact("the fits at 7 GeV", mix.subs(T, 7) - fit),
        exact("linear in T_p", sp.diff(mix, T, 2)),
        in_source(
            "the linear connection (TeX)",
            MS,
            "In the transition region we join the models with a linear "
            "connection in the regime between 3 and 7 GeV.",
        ),
        in_pdf("the linear connection (p. 10)", MS_PDF, 10, MS_JOIN),
    ]


lo_p, hi_p = sp.symbols("P_k P_k1", positive=True)


def grid_step():
    return mp.mpf(STEP.p) / STEP.q


@derivation("pl.source")
def check_source():
    """The shares f and 1 - f of the page keep the number and the energy of a
    pion between two points. The 43 nodes from m_pi to the lower edge of the
    bin 2 are about 0.05 apart in ln E. At the default, the grid points end
    at 12.18 GeV. This is the first one above 1.2 times the largest energy of
    a pi0 of the highest proton bin."""
    f = exact_sympy(
        rhs(L.inline(r"f = (E - P_k)/(P_{k+1} - P_k)")),
        {"E": E_i, "P_{k+1}": hi_p, "P_k": lo_p},
    )
    (count,) = page_number("The first are 43 nodes", r"first are (\d+) nodes")
    (apart,) = page_number("The first are 43 nodes", r"about ([\d.]+) apart")
    factor, page_top = page_number(
        "They end at the first grid point above",
        r"above ([\d.]+) times .* of the model, ([\d.]+) GeV",
    )
    steps = [
        mp.log(grid(1.5) / MP[m]) / (int(count) - 1)
        for m in ("MASS_PI", "MASS_PI0")
    ]
    # The bin of the edge E_c is the highest proton bin with a share w_j > 0.
    edge = edge_functions()[0](k_pi()[0])
    j_top = int(mp.floor(mp.log(edge) / grid_step() + mp.mpf(1) / 2))
    e_max = low().pion_max_energy(grid(j_top) - MP["MASS_P"], MP["MASS_PI0"])
    top = next(i for i in range(2, 400) if grid(i) >= mp.mpf(factor) * e_max)
    return [
        exact(
            "the two shares keep the energy", f * hi_p + (1 - f) * lo_p - E_i
        ),
        Result(
            "the shares run from 0 to 1 between the points",
            f.subs(E_i, lo_p) == 0 and sp.simplify(f.subs(E_i, hi_p)) == 1,
            f"f = {f}",
        ),
        *(
            rounds(f"the step of the nodes of the {name}", v, apart)
            for name, v in zip(("pi+-", "pi0"), steps)
        ),
        Result("the highest proton bin", j_top == 24, str(j_top)),
        rounds("the top grid point [GeV]", grid(top), page_top),
    ]


@derivation("pl.twobody")
def check_twobody():
    """The muon and the massless neutrino share the mass of the pion and have
    opposite momenta, which gives the page's p* and E*_mu. Its gamma* and
    beta* are E*_mu/m_mu and p*/E*_mu. With PDG 2026, the mean decay lengths of
    the pion and the muon below the grid are at most 64.5 m and 7.2 km."""
    eq = L.display(r"p^\ast = \frac{m_\pi^2 - m_\mu^2}{2m_\pi}")
    mmu = sp.Symbol("m_mu", positive=True)
    tok = {r"m_\pi": mpi, r"m_\mu": mmu}
    p = exact_sympy(rhs(L.part(eq, r"p^\ast =")), tok)
    e = exact_sympy(rhs(L.part(eq, r"E_\mu^\ast =")), tok)
    stars = {r"E_\mu^\ast": e, r"p^\ast": p, r"m_\mu": mmu}
    gs = exact_sympy(rhs(L.part(eq, r"\gamma^\ast =")), stars)
    bs = exact_sympy(rhs(L.part(eq, r"\beta^\ast =")), stars)
    vals = {mpi: CONST["MASS_PI"], mmu: CONST["MASS_MU"]}
    (pstar,) = page_number("So $p^\\ast$ = ", r"So \$p\^\\ast\$ = ([\d.]+) MeV")
    lines = page_number(
        "They make $c\\tau$",
        r"They make \$c\\tau\$ = ([\d.]+) m for the pion and ([\d.]+) m for the muon\. "
        r"So the mean decay length is at most ([\d.]+) m for the pion and ([\d.]+) km for its muon\.",
    )
    (gmax,) = page_number(
        "A pion below the grid has a Lorentz factor", r"at most ([\d.]+)\."
    )
    with mp.workdps(30):
        m_pi, m_mu = MP["MASS_PI"], MP["MASS_MU"]
        floor = mp.exp(mp.mpf(3) / 20)
        g = floor / m_pi
        bg = mp.sqrt(g * g - 1)
        ct_pi = MP["TAU_PI"] * MP["C_LIGHT"] / 100
        ct_mu = MP["TAU_MU"] * MP["C_LIGHT"] / 100
        ps, es = mpf(p.subs(vals)), mpf(e.subs(vals))
        e_mu = g * es + bg * ps
        bg_mu = mp.sqrt((e_mu / m_mu) ** 2 - 1)
    return [
        exact("the energies add up to m_pi", e + p - mpi),
        exact("the muon has its mass", e**2 - p**2 - mmu**2),
        exact("gamma*^2 (1 - beta*^2) = 1", gs**2 * (1 - bs**2) - 1),
        rounds("p* [MeV]", ps * 1000, pstar),
        rounds("the largest Lorentz factor", g, gmax),
        rounds("c tau of the pion [m]", ct_pi, lines[0]),
        rounds("c tau of the muon [m]", ct_mu, lines[1]),
        rounds(
            "the longest mean decay length of the pion [m]",
            ct_pi * bg,
            lines[2],
        ),
        rounds(
            "the longest mean decay length of the muon [km]",
            ct_mu * bg_mu / 1000,
            lines[3],
        ),
        in_pdf("the pi mean life (p. 3)", PDG_PI, 3, PDG_PI_TAU[1]),
        in_pdf(
            "the pi decay modes (p. 4)",
            PDG_PI,
            4,
            PDG_PI_MUNU[1],
            PDG_PI_ENU[1],
        ),
        in_pdf("the muon mean life (p. 2)", PDG_MU, 2, PDG_MU_TAU[1]),
        Result(
            "the code's mean lives are PDG 2026's",
            CONST["TAU_PI"]
            == sp.Rational(PDG_PI_TAU[0]) * sp.Rational(1, 10**8)
            and CONST["TAU_MU"]
            == sp.Rational(PDG_MU_TAU[0]) * sp.Rational(1, 10**6),
            "",
        ),
        rounds(
            "the page's branching fraction of mu nu [%]",
            mp.mpf(PDG_PI_MUNU[0]),
            page_number(
                "The decay $\\pi^+ \\to \\mu^+\\nu_\\mu$ makes",
                r"makes ([\d.]+)% of",
            )[0],
        ),
        Result(
            "the page's branching fraction of e nu",
            "with the branching fraction $1.230 \\times 10^{-4}$" in L.text(),
            PDG_PI_ENU[0],
        ),
        in_pdf(
            "the helicity of the mu+ (Lipari et al., p. 6)",
            LIP_PDF,
            6,
            LIP_SNIPPETS[3],
        ),
    ]


def phi_page():
    eq = L.display(r"\phi_\mathrm{e}(x, \cos\theta) = x^2")
    tok = {r"\cos\theta": c, "x": x, "h": h}
    pe = exact_sympy(rhs(L.part(eq, r"\phi_\mathrm{e}(x, \cos\theta) =")), tok)
    pn = exact_sympy(rhs(L.part(eq, r"\phi_{\nu_e}(x, \cos\theta) =")), tok)
    return pe, pn


@derivation("pl.vminusa")
def check_vminusa():
    """The V-A matrix element of mu+ -> e+ nu_e anti-nu_mu with massless
    products gives the page's two distributions, for any h. Each sums to 1.
    PDG 2026 gives the Michel parameters that the page quotes."""
    pe, pn = phi_page()
    norm = lambda f: sp.integrate(f, (x, 0, 1), (c, -1, 1))
    # In the rest frame of the muon with m_mu = 1, the matrix element squared is
    # proportional to [(P + S) . k_nu_e] (k_e . k_anti-nu_mu). S is the spin of
    # the mu+, h along its motion. It is symmetric in the e+ and the
    # anti-nu_mu. k is the product that stays fixed, and Q the sum of the other
    # two. The integral over the two massless particles of Q gives
    # k1 . k2 = Q^2/2 and k1^a k2^b -> (Q^2 g^ab + 2 Q^a Q^b)/12.
    sin = sp.sqrt(1 - c**2)
    P_spin = [sp.Integer(1), 0, 0, h]
    k = [x / 2, x * sin / 2, 0, x * c / 2]
    Q = [1 - k[0], -k[1], 0, -k[3]]
    Q2 = sp.expand(mdot(Q, Q))
    nu_e = mdot(P_spin, k) * Q2 / 2
    positron = (Q2 * mdot(P_spin, k) + 2 * mdot(P_spin, Q) * mdot(k, Q)) / 12
    # The phase space of k is proportional to x dx dcos.
    density = lambda f: sp.expand(x * f) / norm(sp.expand(x * f))
    W = L.inline(r"W = m_\mu/2")
    return [
        exact("phi_e sums to 1", norm(pe) - 1),
        exact("phi_nu_e sums to 1", norm(pn) - 1),
        exact("phi_e is that of the matrix element", pe - density(positron)),
        exact("phi_nu_e is that of the matrix element", pn - density(nu_e)),
        Result(
            "Q^2 = 1 - x is 0 at the largest energy, W = m_mu/2",
            sp.expand(Q2 - (1 - x)) == 0,
            W,
        ),
        in_pdf("rho (p. 9)", PDG_MU, 9, PDG_MU_RHO),
        in_pdf(
            "delta and xi P_mu (p. 10)", PDG_MU, 10, PDG_MU_DELTA, PDG_MU_XIP
        ),
        Result(
            "the page quotes them",
            all(
                t in L.text()
                for t in (
                    "0.74979 ± 0.00026",
                    "0.75047 ± 0.00034",
                    "1.0009 (+0.0016, −0.0007)",
                )
            ),
            "",
        ),
    ]


def lipari_page():
    tok = {"y": y, "h": h}
    fe = exact_sympy(
        rhs(L.display(r"F_{\mu^+ \to \bar\nu_\mu}(y, h) = \left(\frac{5}{3}")),
        tok,
    )
    fn = exact_sympy(
        rhs(L.display(r"F_{\mu^+ \to \nu_e}(y, h) = (2 - 6y^2 + 4y^3)")), tok
    )
    return fe, fn


def lipari_tex(snippet):
    tex = snippet.split("=", 1)[1].replace("~", " ").replace(r"\,", " ")
    return exact_sympy(tex, {"x": y, "h": h})


@derivation("pl.lipari")
def check_lipari():
    """The page's eqs. 20 and 21 are those of Lipari et al. (TeX), with y for
    their x."""
    fe, fn = lipari_page()
    return [
        in_source(
            "eqs. 20 and 21 and their text (TeX)",
            LIP,
            LIP_20,
            LIP_21,
            LIP_HELICITY,
            LIP_CP,
        ),
        in_pdf("the text before eq. 20 (p. 6)", LIP_PDF, 6, LIP_SNIPPETS[4]),
        exact("eq. 20", fe - lipari_tex(LIP_20)),
        exact("eq. 21", fn - lipari_tex(LIP_21)),
    ]


@derivation("pl.boost")
def check_boost():
    """For a fast muon, a product of the energy W x at the angle theta has the
    lab energy gamma W x (1 + cos theta), so y = x (1 + cos)/2 of
    E_mu = 2 gamma W. F(y) of phi_e and phi_nu_e is the page's eqs. 20 and
    21 for any h."""
    eq = L.display(r"y = \frac{x}{2}(1 + \cos\theta)")
    yy = exact_sympy(rhs(L.part(eq, "y =")), {"x": x, r"\cos\theta": c})
    pe, pn = phi_page()
    fe, fn = lipari_page()
    F = lambda phi: sp.integrate(2 / x * phi.subs(c, 2 * y / x - 1), (x, y, 1))
    gam, W = sp.symbols("gamma W", positive=True)
    return [
        exact(
            "y is the lab energy over E_mu",
            yy - gam * W * x * (1 + c) / (2 * gam * W),
        ),
        exact("F of phi_e is eq. 20", sp.expand(F(pe) - fe)),
        exact("F of phi_nu_e is eq. 21", sp.expand(F(pn) - fn)),
    ]


def pimu_page():
    eq = L.display(r"F_\mathrm{R}(x_\mu) = \frac{r(1 - x_\mu)}{(1 - r)^2x_\mu}")
    tok = {
        "x_\\mu": xm,
        "r": r,
        r"m_\mu": sp.Symbol("mmu", positive=True),
        r"m_\pi": mpi,
    }
    fr = exact_sympy(rhs(L.part(eq, r"F_\mathrm{R}(x_\mu) =")), tok)
    fl = exact_sympy(rhs(L.part(eq, r"F_\mathrm{L}(x_\mu) =")), tok)
    rr = exact_sympy(rhs(L.part(eq, "r =")), tok)
    return fr, fl, rr


@derivation("pl.lipari_pimu")
def check_lipari_pimu():
    """The page's eqs. 18 and 19 are those of Lipari et al. (TeX and PDF).
    Their sum is eq. 15, 1/(1 - r), and their difference over the sum is the
    helicity of eq. 16, which is -1 at x = 1."""
    fr, fl, rr = pimu_page()
    hel = 2 * r / ((1 - r) * xm) - (1 + r) / (1 - r)
    fl_tex = exact_sympy(
        LIP_19.split("=")[2].split("~")[0].replace(r"\,", " "),
        {"x": xm, "r_\\pi": r},
    )
    return [
        in_source("eq. 19 (TeX)", LIP, LIP_19),
        in_pdf("eqs. 15, 16 and 18 (p. 6)", LIP_PDF, 6, *LIP_SNIPPETS[:3]),
        exact("F_L is eq. 19", fl - fl_tex),
        exact("F_R + F_L = 1/(1 - r), eq. 15", fr + fl - 1 / (1 - r)),
        exact("(F_R - F_L)/(F_R + F_L) is eq. 16", (fr - fl) * (1 - r) - hel),
        exact("the helicity is -1 at x = 1", hel.subs(xm, 1) + 1),
        exact(
            "r = (m_mu/m_pi)^2",
            rr - sp.Symbol("mmu", positive=True) ** 2 / mpi**2,
        ),
        Result("the page's sum", "Their sum is $1/(1 - {r})$" in L.text(), ""),
    ]


def frame_page():
    two = L.display(r"p^\ast = \frac{m_\pi^2 - m_\mu^2}{2m_\pi}")
    mmu = sp.Symbol("m_mu", positive=True)
    tok = {r"m_\pi": mpi, r"m_\mu": mmu}
    p = exact_sympy(rhs(L.part(two, r"p^\ast =")), tok)
    e = exact_sympy(rhs(L.part(two, r"E_\mu^\ast =")), tok)
    W = exact_sympy(rhs(L.inline(r"W = m_\mu/2")), tok)
    eq = L.display(r"E^\prime = \gamma^\ast Wx(1 + \beta^\ast\cos\theta)")
    prime = exact_sympy(
        rhs(L.part(eq, r"E^\prime =")),
        {
            r"\gamma^\ast": e / mmu,
            r"\beta^\ast": p / e,
            "W": W,
            "x": x,
            r"\cos\theta": c,
        },
    )
    return sp.simplify((prime / (mpi * x)).subs(mmu, mpi * sp.sqrt(r_)))


r_ = sp.Symbol("r_pos", positive=True)


def rest_frame_chain(phi, rv, zv):
    """A product with x and cos has the page's E', and the boost spreads it
    evenly over z from 0 to 2 E'/m_pi = x (a + b cos). The integral over cos
    is in closed form."""
    a, b = (1 + rv) / 2, (1 - rv) / 2
    A = sp.lambdify(x, phi.subs(c, 0), "mpmath")
    B = sp.lambdify(x, sp.diff(phi, c), "mpmath")

    def inner(xv):
        clo = max(-1, (zv / xv - a) / b)
        if clo >= 1:
            return mp.mpf(0)
        Av, Bv = A(xv), B(xv)
        return (
            (Bv / b) * (1 - clo)
            + (Av - Bv * a / b) / b * mp.log((a + b) / (a + b * clo))
        ) / xv

    return mp.quad(inner, [zv, min(zv / rv, 1), 1] if zv / rv < 1 else [zv, 1])


def lipari_chain(F, fr, fl, rv, zv):
    frv, flv = (sp.lambdify(xm, e.subs(r, rv), "mpmath") for e in (fr, fl))
    Fp = sp.lambdify(y, F.subs(h, 1), "mpmath")
    Fm = sp.lambdify(y, F.subs(h, -1), "mpmath")
    lo_ = max(rv, zv)
    return mp.quad(
        lambda u: (frv(u) * Fp(zv / u) + flv(u) * Fm(zv / u)) / u, [lo_, 1]
    )


def chain_form():
    """The page's integrand is the one of lipari_chain: the right-handed muons
    with F at h = 1, and the left-handed ones at h = -1."""
    eq = L.display(r"\frac{dN}{dz} = \int_r^1")
    body = rhs(eq).removesuffix(".").removeprefix(r"\int_r^1")
    body = body.removesuffix(r"\frac{dx_\mu}{x_\mu}")
    zz, u = sp.symbols("z_pos u_pos", positive=True)
    R_, L_, F = sp.Function("F_R"), sp.Function("F_L"), sp.Function("F")
    form = exact_sympy(
        body,
        {r"x_\mu": u, "z": zz},
        {r"F_\mathrm{R}": R_, r"F_\mathrm{L}": L_, "F": F},
    )
    want = R_(u) * F(zz / u, 1) + L_(u) * F(zz / u, -1)
    return [
        Result(
            "the page's integrand sums the two helicities",
            sp.expand(form - want) == 0,
            str(form),
        )
    ]


@derivation("pl.chain")
def check_chain():
    """For a fast pi+, the chain in the rest frame of the pion (the page's
    phi_e and phi_nu_e at h = -1, and its E') gives the spectra of the e+ (and
    the anti-nu_mu) and of the nu_e of the page's chain of Lipari et al. The
    neutrino of the pion is even from 0 to 1 - r, as eq. 14 of Lipari et al.
    gives it."""
    pe, pn = phi_page()
    fe, fn = lipari_page()
    fr, fl, _ = pimu_page()
    rv = mpf(CONST["MASS_MU"] ** 2 / CONST["MASS_PI"] ** 2)
    pts = [(mp.mpf(v),) for v in ("0.05", "0.2", "0.4", "0.55", "0.7", "0.9")]
    out = [
        exact(
            "2 E'/m_pi = x [(1 + r) + (1 - r) cos]/2, the end of the box in z",
            2 * frame_page() - ((1 + r_) + (1 - r_) * c) / 2,
        ),
        *chain_form(),
    ]
    for name, phi, F in (("e+", pe, fe), ("nu_e", pn, fn)):
        out.append(
            numeric(
                f"the {name} of the rest frame is the chain of Lipari et al.",
                lambda zv, phi=phi: rest_frame_chain(phi.subs(h, -1), rv, zv),
                lambda zv, F=F: lipari_chain(F, fr, fl, rv, zv),
                pts,
                dps=30,
                tol=mp.mpf("1e-18"),
            )
        )
    mmu = sp.Symbol("mmu", positive=True)
    pstar = (mpi**2 - mmu**2) / (2 * mpi)
    out.append(
        exact(
            "the nu_mu of the pion reaches z = 1 - r",
            (2 * pstar / mpi) - (1 - mmu**2 / mpi**2),
        )
    )
    out.append(
        in_pdf(
            "eq. 14 (p. 6)",
            LIP_PDF,
            6,
            "Fπ+→νµ(x) = 1 1 − rπ Θ(1 − rπ − x) (14)",
        )
    )
    return out


@derivation("pl.frame")
def check_frame():
    """E' is the boost of a massless product, with the energy W x and the angle
    theta to the motion of the muon, from the muon to the pion. A second boost,
    from the pion to the gas, gives the ends of the box at cos = -1 and 1."""
    eq = L.display(r"E^\prime = \gamma^\ast Wx(1 + \beta^\ast\cos\theta)")
    g, b, W, Ep = sp.symbols("g b W E_prime", positive=True)
    e = exact_sympy(
        rhs(L.part(eq, r"E^\prime =")),
        {r"\gamma^\ast": g, r"\beta^\ast": b, "W": W, "x": x, r"\cos\theta": c},
    )
    boost = lambda energy, momentum: g * (energy + b * momentum)
    tok = {r"\gamma_\pi": g, r"\beta_\pi": b, r"E^\prime": Ep}
    low_end, middle, high_end = L.part(eq, r"\gamma_\pi E^\prime(1").split(
        r" \le "
    )
    return [
        exact("E' of the page is the boost", e - boost(W * x, W * x * c)),
        exact("the lower end", exact_sympy(low_end, tok) - boost(Ep, -Ep)),
        exact("the upper end", exact_sympy(high_end, tok) - boost(Ep, Ep)),
        Result("the box is in E", middle == "E", middle),
    ]


@derivation("pl.shares")
def check_shares():
    """With h = -1, <x> and <x cos> of phi_e and phi_nu_e, p* and E*_mu give
    the page's shares <E'>/m_pi. The four shares sum to 1. The mean z of
    the chain of Lipari et al. gives the same shares."""
    eq = L.display(
        r"\frac{\langle E_\mathrm{e}\rangle}{E_\pi} = \frac{3}{20} + \frac{r}{5}"
    )
    page = [
        exact_sympy(rhs(L.part(eq, k)), {"r": r})
        for k in (
            r"\frac{\langle E_\mathrm{e}\rangle}{E_\pi} =",
            r"\frac{\langle E_{\nu_e}\rangle}{E_\pi} =",
            r"\frac{\langle E_{\nu_\mu}\rangle}{E_\pi} =",
        )
    ]
    pe, pn = phi_page()
    mean = lambda f: sp.integrate(f, (x, 0, 1), (c, -1, 1))
    # In units of m_pi: E* = (1 + r)/2, p* = (1 - r)/2, gamma* W = E*/2.
    es, ps = (1 + r) / 2, (1 - r) / 2
    share = lambda phi: (
        (es / 2) * mean(x * phi.subs(h, -1))
        + (ps / 2) * mean(x * c * phi.subs(h, -1))
    )
    fe, fn = lipari_page()
    fr, fl, _ = pimu_page()
    my = lambda F, hv: sp.integrate(y * F.subs(h, hv), (y, 0, 1))
    chain = lambda F: sp.integrate(
        xm * (fr * my(F, 1) + fl * my(F, -1)), (xm, r, 1)
    )
    rv = mpf(CONST["MASS_MU"] ** 2 / CONST["MASS_PI"] ** 2)
    nums = page_number(
        "With $r$ = 0.5731",
        r"With \$r\$ = ([\d.]+), the \$\\mathrm\{e\}\^\+\$ and the \$\\bar\\nu_\\mu\$ take ([\d.]+) each\. "
        r"The \$\\nu_e\$ takes ([\d.]+), and the \$\\nu_\\mu\$ of the pion ([\d.]+)\.",
    )
    return [
        exact("the e+ share", page[0] - share(pe)),
        exact("the nu_e share", page[1] - share(pn)),
        exact("the nu_mu share of the pion: p*/m_pi", page[2] - ps),
        exact("the four shares sum to 1", 2 * page[0] + page[1] + page[2] - 1),
        exact("the chain of Lipari et al.: e+", chain(fe) - page[0]),
        exact("the chain of Lipari et al.: nu_e", chain(fn) - page[1]),
        rounds("r", rv, nums[0]),
        rounds(
            "the e+ share",
            mpf(page[0].subs(r, CONST["MASS_MU"] ** 2 / CONST["MASS_PI"] ** 2)),
            nums[1],
        ),
        rounds(
            "the nu_e share",
            mpf(page[1].subs(r, CONST["MASS_MU"] ** 2 / CONST["MASS_PI"] ** 2)),
            nums[2],
        ),
        rounds(
            "the nu_mu share",
            mpf(page[2].subs(r, CONST["MASS_MU"] ** 2 / CONST["MASS_PI"] ** 2)),
            nums[3],
        ),
    ]
