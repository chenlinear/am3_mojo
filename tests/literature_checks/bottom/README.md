# Bottom hadrons

At high energies, proton-proton ($\mathrm{pp}$) collisions also make pairs of a bottom quark and its anti-quark, $\mathrm{b}\bar{\mathrm{b}}$. Each quark of a pair becomes a bottom hadron: a meson $\mathrm{B}^\pm$, $\mathrm{B}^0$ or $\mathrm{B}^0_s$, or a baryon. This page covers those of $\mathrm{pp}$ collisions and their decays. In the atmosphere, their neutrinos add 2 to 9 % to the neutrinos of the charm hadrons ([Bhattacharya et al. 2016](https://arxiv.org/abs/1607.00193), Fig. 17). This page starts from the fragmentation function and the cross section of [Bhattacharya et al. (2016)](https://arxiv.org/abs/1607.00193), the cross section of [Frixione et al. (1998)](https://arxiv.org/abs/hep-ph/9702287) and the tables of the Particle Data Group ([PDG 2026](https://pdg.lbl.gov/2026/)). From them, the page derives the equations and tables that the Mojo code uses, and it names the struct or function that uses each. The model follows that of the charm hadrons ([Charm hadrons](../charm/README.md)). Where an equation comes from the charm page, this page gives it in the form of the bottom hadrons. The module [bottom.py](bottom.py) checks its steps: `.venv/bin/python tests/literature_checks/common/run.py bottom`. The method `AM3.set_process_bottom` in [am3class.mojo](../../../src/am3_mojo/api/am3class.mojo) turns the bottom hadrons on and off. They need the charm hadrons (`AM3.set_process_charm`), because their decays make charm hadrons.

## Decay at once

The bottom hadrons have no densities in the code: they decay where they are made, and the code does not cool them first. A $\mathrm{B}^\pm$ lives $1.637 \times 10^{-12}$ s at rest ([PDG 2026](https://pdg.lbl.gov/2026/), Bottom Mesons Summary Table, p. 2). This mean life is $\tau$. A hadron of mass $m$ and energy $E$ has the Lorentz factor $\gamma = E/(mc^2)$, where $c$ is the speed of light. It lives $\gamma\tau$ on average. In a magnetic field $B$, a charged hadron also loses energy to synchrotron radiation. The AM³ paper ([Klinger et al. 2024](https://arxiv.org/abs/2312.13371), eq. A7) gives the rate at which the Lorentz factor of a charged particle falls:

$$
-\dot\gamma_\mathrm{syn} = \frac{4}{3}\thinspace\frac{\sigma_T c}{mc^2}\left(\frac{m_e}{m}\right)^2\frac{B^2}{8\pi}\thinspace\gamma^2.
$$

Here the dot marks the time derivative, $\sigma_T$ is the Thomson cross section of the electron and $m_e$ is the electron mass. The equation is in Gaussian units, in which $B^2/(8\pi)$ is the energy density of the field. The paper writes $\sigma_T$ for the Thomson cross section of the particle itself. This cross section scales as the inverse square of the mass, and the factor $(m_e/m)^2$ stands for this scaling. The hadron thus loses its energy in the time $t_\mathrm{syn}$:

$$
t_\mathrm{syn} = \frac{\gamma}{-\dot\gamma_\mathrm{syn}} = \frac{6\pi\thinspace(mc^2)^4}{\sigma_T c\thinspace(m_ec^2)^2\thinspace E B^2},\qquad (EB)^2 = \frac{6\pi\thinspace(mc^2)^5}{\sigma_T c\thinspace(m_ec^2)^2\thinspace\tau}.
$$

The second relation gives the product $E{B}$ for which $t_\mathrm{syn}$ equals $\gamma\tau$. If its energy times the magnetic field exceeds $1.2 \times 10^{26}$ eV G, a $\mathrm{B}^\pm$ thus loses energy to synchrotron radiation faster than it decays. Below this product, it decays first. The field is in gauss (G). For the charm meson $\mathrm{D}^\pm$ of the charm page, this product is about ten times lower. The code therefore gives the bottom hadrons no arrays and no solvers (`N_BOTTOM` in [particles.mojo](../../../src/am3_mojo/model/particles.mojo)). The method `SimulationManager._charm_part` in [manager.mojo](../../../src/am3_mojo/simulation/manager.mojo) makes the hadrons and their decay products in the same time step.

## Production in pp collisions

### Source

The code makes one source for the hadrons of the anti-quarks $\bar{\mathrm{b}}$, of all species together. The hadrons of the quarks $\mathrm{b}$ have the same source. It has the form of the source of the charm hadrons ([Charm hadrons](../charm/README.md#production-in-pp-collisions)):

$$
Q_B(E) = c\thinspace n_H\int \frac{dE_p}{E_p}\thinspace N_p(E_p)\left[\frac{d\sigma_B}{dx}\right]_ {x = E/E_p},\qquad x\frac{d\sigma_B}{dx} = \sigma_{b\bar b}\int_x^1 dz\thinspace D(z)\thinspace g_b\negthinspace\left(\frac{x}{z}\right),
$$

with the number density $n_{H}$ of the target protons and the density $N_p$ of the protons per unit of their energy $E_p$. Here $Q_{B}$ is the number of these hadrons made per unit time, volume and energy, and $E$ is the energy of a hadron. In the first relation, $d\sigma_B/dx$ is the cross section of the hadrons per unit of their energy fraction $x = E/E_p$. The cross section of the pairs is $\sigma_{b\bar b}$. Per pair, an anti-quark has the distribution $g_b(x)\thinspace dx/x$ in its own energy fraction, also in units of $E_p$. A hadron takes the share $z$ of the energy of its quark, with the fragmentation function $D$. A hadron of the fraction $x$ thus comes from a quark of the fraction $x/z$, and the second relation sums over $z$. Every quark makes one hadron.

### Energy distribution of the quarks

The distribution $g_b$ has the closed form $g$ of the charm quarks ([Charm hadrons](../charm/README.md#production-in-pp-collisions)). am3_mojo fitted that form to published spectra of charm quarks. For the bottom quarks, it reads

$$
g_b(x) = A_b\thinspace P_b(x)\thinspace P_b\negthinspace\left(\frac{x_b^2}{x}\right),\qquad P_b(u) = \frac{(1-u)^{n_b}}{1 + u/x_0},\qquad x_b = \frac{m_{T,b}}{\sqrt{s}},\qquad \int_{x_b^2}^1 g_b(x)\thinspace\frac{dx}{x} = 1.
$$

Here $s = 2m_p(m_p + E_p)$ is the squared center-of-momentum energy, with the proton mass $m_p$. From here on, the page gives masses as energies, so the kinematic relations have no factors of $c$. The constant $A_b$ normalizes the distribution to one anti-quark per pair. The ratio $x_b$ sets the range of the distribution, which is zero below $x_b^2$, the lowest energy fraction of a quark. The shape parameter $x_0$ is that of the charm quarks at the same $E_p$. The transverse mass $m_{T,b}$ and the exponent $n_b$ differ from those of the charm quarks:

$$
m_{T,b} = \frac{m_b}{m_c}\thinspace m_T,\qquad n_b = n + \delta_n.
$$

Here $m_{T}$ = 1.66 GeV and $n$ are the fitted transverse mass and the exponent of the charm quarks, and $m_b$ and $m_c$ are the masses of the bottom and charm quarks. The charm page gives $x_0$ and $n$ as functions of $E_p$. The quark masses are those of [Bhattacharya et al. (2016)](https://arxiv.org/abs/1607.00193), $m_b$ = 4.5 GeV and $m_c$ = 1.27 GeV, so $m_{T,b}$ = 5.88 GeV. The number $\delta_n = 2.5$ makes the spectrum fall faster towards $x = 1$. The partons of a proton are its quarks and gluons. A pair of heavier quarks needs partons with larger fractions of the proton's momentum, and the densities of these partons fall steeply. The function `pp_bottom_shape` in [bottom.mojo](../../../src/am3_mojo/physics/proton_proton/bottom.mojo) gives $g_b$ on the code's grid. The constants `BPP_MASS_RATIO` and `BPP_DN` hold $m_b/m_c$ and $\delta_n$.

This distribution is a model, not a published spectrum. No source at hand gives the energy distribution of the bottom quarks. The number $\delta_n$ is fitted to one published result, the ratio of the neutrinos of the bottom hadrons to those of the charm hadrons. [Bhattacharya et al. (2016)](https://arxiv.org/abs/1607.00193) give this ratio for the atmosphere (Fig. 17, left): about 2 %, 6 % and 7 % at $10^3$, $10^6$ and $10^8$ GeV for free target protons, and about 2 %, 7 % and 9 % for nitrogen. With $\delta_n = 2.5$, the sources of am3_mojo have the ratios 1.9 %, 6.2 % and 9.1 %. The comparison is rough: three numbers of one digit fix one parameter. The comment at `BPP_DN` gives the conditions of the comparison.

### Fragmentation

The fragmentation function is that of [Bhattacharya et al. (2016)](https://arxiv.org/abs/1607.00193) (eq. A.3 and Table 5), who take it from [Kniehl et al. (2008)](https://arxiv.org/abs/0705.4392) (eq. 2 and Table I):

$$
D(z) = N z^\alpha(1-z)^\beta,\qquad \int_0^1 D(z)\thinspace dz = 1,\qquad \langle z\rangle = \frac{\alpha + 1}{\alpha + \beta + 2},
$$

with $\alpha = 16.87$ and $\beta = 2.63$. The constant $N$ normalizes $D$ to one hadron per quark, and $\langle z\rangle$ = 0.831 is the mean share of a hadron. This mean is $\int_0^1 zD(z)\thinspace dz$. This integral and that of $D$ are Euler beta functions, and their ratio is the fraction above. Table I of Kniehl et al. has $\beta = 2.628$, which Bhattacharya et al. round. Their paper uses these exponents for all four species. It normalizes the four functions to the fractions 0.337 ($\mathrm{B}^0$), 0.337 ($\mathrm{B}^+$), 0.090 ($\mathrm{B}^0_s$) and 0.236 (the baryon $\Lambda_b$). am3_mojo takes the fractions $f_h$ of the species $h$ from [PDG 2026](https://pdg.lbl.gov/2026/) (Bottom Mesons Summary Table, p. 56, production fractions in $\mathrm{pp}$ collisions):

| Hadron | $\mathrm{B}^+$ | $\mathrm{B}^0$ | $\mathrm{B}^0_s$ | b baryons |
|---|---|---|---|---|
| Fraction of [PDG 2026](https://pdg.lbl.gov/2026/) | (36.0 ± 0.5) % | (36.0 ± 0.5) % | (9.04 ± 0.25) % | (18.7 ± 1.1) % |
| Fraction $f_h$ in am3_mojo | 0.3609 | 0.3609 | 0.0906 | 0.1875 |
| Mass [MeV] | 5279.41 | 5279.72 | 5366.93 | 5619.57 |

The four fractions of PDG add up to 0.9974, and am3_mojo divides them by this sum. It leaves out the $\mathrm B_c^+$ meson, (0.27 ± 0.05) %. It takes every b baryon as a $\Lambda_b^0$, with the mass of the $\Lambda_b^0$ in the table. The masses are those of [PDG 2026](https://pdg.lbl.gov/2026/) (Bottom Mesons Summary Table, pp. 2 and 28; Bottom, Strange Mesons Summary Table, p. 1; Bottom Baryons Summary Table, p. 1). The anti-quark $\bar{\mathrm{b}}$ makes $\mathrm{B}^+$, $\mathrm{B}^0$, $\mathrm{B}^0_s$ and $\bar\Lambda_b^0$, and the quark $\mathrm{b}$ makes their antiparticles. The constants `FRAG_B`, `FRAG_B0`, `FRAG_BS` and `FRAG_LB` in [constants.mojo](../../../src/am3_mojo/utils/constants.mojo) hold the fractions $f_h$. The constants `MASS_B`, `MASS_B0`, `MASS_BS` and `MASS_LB` hold the masses. The constants `BPP_ALPHA` and `BPP_BETA` in [bottom.mojo](../../../src/am3_mojo/physics/proton_proton/bottom.mojo) hold the exponents, and the function `pp_bottom_fragmentation` gives $z{D}$ on the code's grid.

### Cross section

The cross section is the next-to-leading-order (NLO) $\sigma(\mathrm{pp} \to \mathrm{b}\bar{\mathrm{b}}X)$ of [Bhattacharya et al. (2016)](https://arxiv.org/abs/1607.00193) (Fig. 3, left), where $X$ stands for anything else. An NLO calculation depends on two scales that it must choose, the factorization scale and the renormalization scale. The cross section is the central curve for a free target proton, with these scales at $(2.1, 1.6)\thinspace m_b$. The paper has no table of this curve. The values below are the points of the curve in the figure's file:

| $E_p$ [GeV] | $10^4$ | $10^5$ | $10^6$ | $10^7$ | $10^8$ | $10^9$ | $10^{10}$ |
|---|---|---|---|---|---|---|---|
| $\sigma_{b\bar b}$ [μb] | 0.768 | 8.81 | 49.3 | 190 | 599 | 1651 | 4087 |

The figure cuts the curve at 1 μb, at $1.28 \times 10^4$ GeV. The value at $10^4$ GeV extends the first line down to that energy. am3_mojo interpolates the table linearly in log–log. Up to $10^{11}$ GeV, the slope of the last decade continues. There, $\sigma_{b\bar b}$ is 0.0765 pairs per inelastic collision. Above that energy, its ratio to AM³'s inelastic cross section $\sigma_{\rm inel}$ stays at this value, as for the charm pairs. This $\sigma_{\rm inel}$ is eq. 1 of [Kafexhiu et al. (2014)](https://arxiv.org/abs/1406.7369), with the mass of the charged pion in its threshold (`sigma_inel_Kafexhiu` in [common.mojo](../../../src/am3_mojo/physics/proton_proton/common.mojo)). Below $10^4$ GeV,

$$
\sigma_{b\bar b} = \sigma_4\left(\frac{s}{s_4}\right)^{q}\left[\frac{1 - s_{\rm th}/s}{1 - s_{\rm th}/s_4}\right]^{a},\qquad \sqrt{s_{\rm th}} = m_p + m_{\Lambda_b} + m_{\mathrm{B}^+},
$$

where $\sigma_4$ and $s_4$ are the cross section and $s$ at $10^4$ GeV, and $q$ and $a$ are two exponents. The masses $m_{\Lambda_b}$ and $m_{\mathrm{B}^+}$ are those of the $\Lambda_b^0$ and the $\mathrm{B}^+$ in the table above. The threshold $s_{\rm th}$ is that of $\mathrm{pp} \to \mathrm{p}\Lambda_b^0\mathrm{B}^+$, at $E_p$ = 73.7 GeV. Two conditions fix the exponents $q$ and $a$. The first keeps the slope $\kappa = d\ln\sigma_{b\bar b}/d\ln s$ of the table at $10^4$ GeV. In $\ln E_p$, the first decade of the table has the slope $\log_{10}(8.81/0.768)$. With $d\ln s/d\ln E_p = 2m_pE_p/s$, the slope in $\ln s$ is $\kappa$ = 1.060. The form above has the slope $q + a\thinspace u_4/(1 - u_4)$ at $s_4$, with the shorthand $u_4$ below. The second gives the cross section $\sigma_1$ = 16.5 nb at $\sqrt{s_1}$ = 39.2 GeV, which is $E_p$ = 818 GeV:

$$
q = \kappa - a\thinspace\frac{u_4}{1 - u_4},\qquad a = \frac{\ln(\sigma_1/\sigma_4) - \kappa\ln(s_1/s_4)}{\ln\dfrac{1 - s_{\rm th}/s_1}{1 - u_4} - \dfrac{u_4}{1 - u_4}\ln(s_1/s_4)},\qquad u_4 = \frac{s_{\rm th}}{s_4},
$$

so $a$ = 17.15 and $q$ = 0.931. The value $\sigma_1$ is the NLO cross section of [Frixione et al. (1998)](https://arxiv.org/abs/hep-ph/9702287) (Table 2) for $m_b$ = 4.5 GeV, the mass of the curve above. It is the central value of their column MRSA′, a set of parton densities, with the scale of the calculation at $m_b$. With half and twice this scale, it is 29.3 nb and 9.2 nb. Below $10^4$ GeV, the cross section is thus uncertain by a factor of about 2. The function `pp_bottom_sigma_bb` in [bottom.mojo](../../../src/am3_mojo/physics/proton_proton/bottom.mojo) holds the table and computes the cross section at all energies. The constants `BPP_SQRT_S_REF` and `BPP_SIGMA_REF` hold $\sqrt{s_1}$ and $\sigma_1$.

### Below the published curve

Below the transition energy $E_t = 10^4$ GeV, a $\delta$-functional approximation applies, as for the charm hadrons below theirs. This approximation puts all hadrons of a collision at one energy, a $\delta$ function in energy. The kinetic energy of the proton is $T_p = E_p - m_p$. The factor $K_{B}$ = 0.053 is the mean energy of a hadron in the closed form at $E_t$, in units of $T_p$. With the mean energy fraction $\langle x\rangle = \int g_b\thinspace dx$ of an anti-quark at $E_t$, it is $K_B = \langle x\rangle\langle z\rangle E_t/(E_t - m_p)$. The center-of-momentum frame moves with the Lorentz factor $\gamma_{\rm cm} = (E_p + m_p)/\sqrt{s}$. Each collision makes $\sigma_{b\bar b}/\sigma_{\rm inel}$ hadrons of the anti-quarks, of energy $\max(K_BT_p, \gamma_{\rm cm}m_{\mathrm{B}^+})$. The floor $\gamma_{\rm cm}m_{\mathrm{B}^+}$ is the energy of a $\mathrm{B}^+$ at rest in the center-of-momentum frame. The floor is the larger of the two energies below about 5 TeV. The method `PPBottom.build_kernels` in [bottom.mojo](../../../src/am3_mojo/physics/proton_proton/bottom.mojo) computes $K_{B}$ and splits each hadron between the two grid bins around its energy.

### On the grid

The code keeps densities per unit $\ln E$, on a grid with the step $\Delta$ in $\ln E$. In these units, the source is $E\thinspace Q_B(E)$, and its two integrals run over $\ln E_p$ and $\ln z$. The code computes them with the rectangle rules of the charm page. The first rule runs over the proton bins $j$, at the energies $E_j$. The second runs over the points $z_l = e^{-ld}$ of a finer grid, with the step $d = \Delta/4$:

$$
E_iQ_B(E_i) \approx n_H\Delta\sum_j K_{ij}\thinspace E_jN_p(E_j),\qquad K_{ij} = c\thinspace\sigma_{b\bar b}\thinspace d\sum_l z_lD(z_l)\thinspace g_b\negthinspace\left(\frac{E_i}{E_jz_l}\right).
$$

Here $E_i$ is the energy of the hadron bin $i$, and the kernel $K_{ij}$ links it to the proton bin $j$. The kernel takes $\sigma_{b\bar b}$ and $g_b$ at $E_j$. The factor $d$ in front of the sum is the step, not a differential. On the finer grid, $d\sum_m g_b(e^{-md}) = 1$ and $d\sum_l z_lD(z_l) = 1$ normalize $g_b$ and $D$. The integers $m$ and $l$ number the points of the finer grid. The sum over $l$ stops at $z_l = e^{-4.6}$. There, $z{D}$ is below $10^{-30}$ of its largest value. The source has no hadrons below the mass of the $\mathrm{B}^+$. In the code, `PPBottom.build_kernels` and `PPBottom.sources` in [bottom.mojo](../../../src/am3_mojo/physics/proton_proton/bottom.mojo) build and apply the kernel.

### Energy bookkeeping

As for the charm hadrons, the protons also lose the energy that the bottom hadrons take. The product $\sigma\kappa_B$ is the cross section times the fraction $\kappa_B$ of $E_p$ that these hadrons carry. AM³'s energy-loss rate of $\mathrm{pp}$ collisions gains $-n_Hc\thinspace\sigma\kappa_B$, with

$$
\sigma\kappa_B = 2\int_0^1 x\thinspace d\sigma_B.
$$

The factor 2 counts the hadrons of the quarks $\mathrm{b}$. On the grid, the integral is $\Delta\sum_i (K_{ij}/c)\thinspace E_i/E_j$ for the proton bin $j$. With $x = zy$, where $y$ is the energy fraction of the quark, the integral is $\sigma_{b\bar b}$ times the two means. So $\sigma\kappa_B$ is $2\sigma_{b\bar b}\langle x\rangle\langle z\rangle$ above $E_t$, with $\langle x\rangle$ at $E_p$. Below $E_t$, the integral is $\sigma_{b\bar b}$ times the energy of the hadron over $E_p$. The term is small: $\sigma\kappa_B$ is $2.2 \times 10^{-5}$ of $\sigma_{\rm inel}$ at $10^6$ GeV and $2.4 \times 10^{-4}$ at $10^{10}$ GeV. The method `ProtonProton.Calc_PP_ProtonLoss` in [proton_proton.mojo](../../../src/am3_mojo/physics/proton_proton/proton_proton.mojo) adds this term.

## Decays

### Source of the products

A decay gives $T_{h\to X}(x)$ products $X$ per unit $\ln x$, where $x$ is the share of the energy of the hadron $h$ that a product takes. This $x$ is not the energy fraction of a hadron, and from here on $X$ is a decay product. The charm page gives the source of the products for hadrons that decay at the rate $1/(\gamma\tau)$ ([Source of the decay products](../charm/README.md#source-of-the-decay-products)). Here, every hadron decays in the time step that makes it. So the source of the hadrons per unit $\ln E$ takes the place of that page's density times the decay rate. On the grid, the source of the products is then

$$
E_iQ_X(E_i) = \Delta\sum_j T_{B\to X}\negthinspace\left(\frac{E_i}{E_j}\right)E_jQ_B(E_j),\qquad T_{B\to X}(x) = \sum_h f_h\left[T_{h\to X}(x) + T_{h\to\bar X}(x)\right].
$$

Here $Q_{X}$ is the source of the products $X$ per unit energy. The product bin $i$ has the energy $E_i$, and the hadron bin $j$ has the energy $E_j$. The table $T_{B\to X}$ holds the products $X$ of both hadrons of a pair, as a mean over the species. The sum over $h$ runs over the four hadrons of the anti-quark, with their fractions $f_h$. The second term in the bracket stands for the hadrons of the quark: an antiparticle makes the CP conjugate $\bar X$ of each product, with C for charge conjugation and P for parity. The products are those of the charm decays, and the eight charm hadrons. The charm hadrons join those of the $\mathrm{pp}$ collisions, so they cool and decay as these do. The other products join those of the charm decays. The function `bottom_decay_tables` and the method `BottomDecay.Calc_BtoX` in [decay/bottom.mojo](../../../src/am3_mojo/physics/decay/bottom.mojo) build the tables and evaluate the sum. am3_mojo has no getter for the bottom hadrons, because they decay where they are made. The getters of the charm hadrons and of their products include what the bottom hadrons add. `AM3.get_charm_hadrons_bottom_decay_proton_proton` and `AM3.get_neutrinos_bottom_decay_proton_proton` in [am3class.mojo](../../../src/am3_mojo/api/am3class.mojo) give the charm hadrons and the neutrinos that they add.

### Injected bottom hadrons

The user can also inject bottom hadrons, with `set_injection_rate_B_plus` and the setters of the other species. They decay at once too, so they have no density to set. The user injects each species on its own, so the source of its products has the table $T_{h\to X}$ of this species, or $T_{h\to\bar X}$ for its antiparticle. No interaction made these hadrons, so only the totals take their products. Their charm hadrons and kaons join the injected ones and decay as these do.

A $\mathrm{B}^0$ can turn into a $\bar{\mathrm{B}}^0$ before it decays, and a $\mathrm{B}^0_s$ into a $\bar{\mathrm{B}}^0_s$. This is the mixing. Its probability is $\chi_d$ = 0.1849 ± 0.0010 for the $\mathrm{B}^0$ and $\chi_s$ = 0.499313 ± 0.000006 for the $\mathrm{B}^0_s$ ([PDG 2026](https://pdg.lbl.gov/2026/), Bottom Mesons Summary Table, p. 28; Bottom, Strange Mesons Summary Table, p. 1). The same holds for the antiparticles. So the share $1 - \chi_d$ of the injected $\mathrm{B}^0$ decays as $\mathrm{B}^0$, and the share $\chi_d$ decays as $\bar{\mathrm{B}}^0$. The $\mathrm{pp}$ collisions make as many antiparticles as particles, so the mixing changes nothing there. The constants `MIX_B0` and `MIX_BS` in [constants.mojo](../../../src/am3_mojo/utils/constants.mojo) hold the two probabilities. The struct `InjectedDecays` in [decay/injected.mojo](../../../src/am3_mojo/physics/decay/injected.mojo) computes the products.

### The model of the decays

A bottom hadron has hundreds of decay modes, and the measured ones cover only a part of its decays. am3_mojo thus uses an inclusive model, not a list of measured modes. In the model, the anti-quark $\bar{\mathrm{b}}$ becomes a charm anti-quark $\bar{\mathrm{c}}$ and a virtual $\mathrm{W}^+$ boson. The $\bar{\mathrm{c}}$ and the other quarks of the hadron make the charm hadron of the decay, the spectator. It is a charm meson ($\mathrm{D}$ or $\mathrm D_s$) or a charm baryon ($\Lambda_c$), for a part of the $\mathrm{B}^0$ with a pion $\pi^-$:

| Hadron | $\mathrm{B}^+$ | $\mathrm{B}^0$ | $\mathrm{B}^0_s$ | $\bar\Lambda_b^0$ |
|---|---|---|---|---|
| Spectator | $\bar{\mathrm{D}}^0$ | $\mathrm{D}^-$ (53.0 %) or $\bar{\mathrm{D}}^0\pi^-$ (47.0 %) | $\mathrm D_s^-$ | $\bar\Lambda_c^-$ |

The $\mathrm{W}^+$ makes the other products. The rates of the model are the inclusive rates of the mixture of $\mathrm{B}^\pm$ and $\mathrm{B}^0$ in [PDG 2026](https://pdg.lbl.gov/2026/) (Bottom Mesons Summary Table, $\mathrm{B}^\pm/\mathrm{B}^0$ admixture). An inclusive rate, "X anything" in the summary table, is the mean number of products $X$ per decay. In the table, $\ell$ stands for an electron $\mathrm{e}$ or a muon $\mu$, and $\tau$ is the tau lepton (not the mean life). The neutrinos of these leptons are $\nu_\ell$ and $\nu_\tau$, $\mathrm{p}$ is a proton, and $\mathrm{D}^\ast$ is an excited D meson:

| Rate | Symbol | Value | Page |
|---|---|---|---|
| $\ell^+\nu_\ell$ anything, for $\ell = \mathrm{e}$ and for $\ell = \mu$ | $B_\ell$ | (10.82 ± 0.15) % | 51 |
| $\mathrm{D}\tau^+\nu_\tau$ and $\mathrm{D}^\ast\tau^+\nu_\tau$ | $B_\tau$ | (0.84 ± 0.07) % + (1.43 ± 0.07) % | 51 |
| $\mathrm{D}^\pm$ anything | $n_{\mathrm{D}^\pm}$ | (23.3 ± 1.2) % | 51 |
| $\mathrm{D}^0$ or $\bar{\mathrm{D}}^0$ anything | $n_{\mathrm{D}^0}$ | (64.6 ± 2.0) % | 52 |
| $\mathrm D_s^\pm$ anything | $B_{\mathrm D_s}$ | (10.6 ± 0.6) % | 52 |
| $\Lambda_c^\pm$ anything | $n_{\Lambda_c}$ | (3.53 ± 0.34) % | 53 |
| $\bar\Lambda_c^-\mathrm{p}$ anything | $n_{\Lambda_c\mathrm{p}}$ | (2.01 ± 0.31) % | 53 |

The model has these kinds of mode. The branching ratio of a mode is the fraction of the decays that take it, and the branching ratios add up to one. The display below the table gives the branching ratios $B_\pi$ and $B_0$. In the table, $\Lambda$ is the lightest strange baryon, and $\phi$ and $\rho^0$ are mesons.

| Mode | Products | Branching ratio |
|---|---|---|
| Semileptonic | spectator, $\ell^+$, $\nu_\ell$ | $B_\ell$ for $\mathrm{e}$ and for $\mu$ |
| With a $\tau^+$ | spectator, $\tau^+$, $\nu_\tau$ | $B_\tau$ |
| With a $\mathrm D_s^+$ | spectator, $\mathrm D_s^+$ | $B_{\mathrm D_s}$ |
| With pions | spectator and the pions of the $\mathrm{W}^+$ | $B_\pi$ |
| With baryons (mesons only) | $\bar\Lambda_c^-$, a nucleon or a $\Lambda$, two pions | $n_{\Lambda_c}$ |
| Without a charm hadron | a kaon or a $\phi$, two $\rho^0$ (and a nucleon for $\bar\Lambda_b^0$) | $B_0$ |

Three numbers of the model follow from the measured rates:

$$
B_0 = 1 - n_{\mathrm{D}^\pm} - n_{\mathrm{D}^0} - n_{\Lambda_c},\qquad B_\pi = 1 - 2B_\ell - B_\tau - B_{\mathrm D_s} - n_{\Lambda_c} - B_0,\qquad s_0 = \frac{2n_{\mathrm{D}^0}}{n_{\mathrm{D}^\pm} + n_{\mathrm{D}^0}} - 1.
$$

The rate $B_0$ = 0.0857 is the rest that the decays with a $\mathrm{D}^\pm$, a $\mathrm{D}^0$ or a $\Lambda_c$ leave. It stands for three kinds of decay: into charmonium (a charm quark bound to its anti-quark), into strange charm baryons and into hadrons without charm. The pions get the rest $B_\pi$ = 0.5339 of the other modes. The $\bar\Lambda_b^0$ has no mode with baryons, so its $B_\pi$ is 0.5692. The share $s_0$ = 0.470 is that of the spectator $\bar{\mathrm{D}}^0\pi^-$ of the $\mathrm{B}^0$. A meson makes $1 - n_{\Lambda_c} - B_0$ spectators per decay, which is $n_{\mathrm{D}^\pm} + n_{\mathrm{D}^0}$. A $\mathrm{B}^+$ makes only $\bar{\mathrm{D}}^0$, and a $\mathrm{B}^0$ makes the share $s_0$ of them as $\bar{\mathrm{D}}^0$. Per decay, the mean of the two mesons thus makes $(n_{\mathrm{D}^\pm} + n_{\mathrm{D}^0})(1 + s_0)/2$ mesons $\bar{\mathrm{D}}^0$. This number is the measured $n_{\mathrm{D}^0}$, which gives $s_0$. With $s_0$, the $\mathrm{B}^+$ and the $\mathrm{B}^0$ together make the measured numbers of $\mathrm{D}^\pm$ and of $\mathrm{D}^0$. The constants `B_BR_NO_CHARM` and `B0_SHARE_D0` in [decay/bottom.mojo](../../../src/am3_mojo/physics/decay/bottom.mojo) hold $B_0$ and $s_0$.

The pions of the $\mathrm{W}^+$ are a mixture of six states, and this mixture is a model. The mesons $\rho$, $\omega$ and $a_1$ in it decay into pions. The states are $\pi^+$ (3 %), $\rho^+$ (10 %), $a_1^+$ (15 %), $\rho^+\pi^0\pi^0$ (20 %), $\rho^+\omega$ (27 %) and $\rho^+\rho^+\rho^-$ (25 %). The shares are chosen so that the numbers of pions per decay are close to the measured ones (table below). In the modes with baryons, the nucleon is a proton in the share $n_{\Lambda_c\mathrm{p}}/n_{\Lambda_c}$ = 56.9 % and a neutron in the rest. The $\mathrm{B}^0_s$ makes a $\Lambda$ instead.

Every mode has the energy distribution of phase space. Its matrix element is constant, so the phase-space volume alone sets the distribution of the momenta. The $\ell^+$ of a semileptonic mode has the longitudinal polarization of the V−A (vector minus axial-vector) current of the weak interaction. In the rest frame of the hadron, this polarization is the velocity of the $\ell^+$ in units of $c$. The non-resonant semileptonic modes of the charm hadrons have the same polarization ([Energy distributions at rest](../charm/README.md#energy-distributions-at-rest)). The $\tau^+$ has no polarization. It decays by the modes of the charm page. The function `bottom_decay_modes` in [decay/bottom.mojo](../../../src/am3_mojo/physics/decay/bottom.mojo) holds the modes, and `bottom_species_tables` turns them into the tables, with the functions of the charm decays.

### Products per decay

The table compares the model with the measured inclusive rates of the mixture ([PDG 2026](https://pdg.lbl.gov/2026/), pp. 51–53). The values of am3_mojo are the mean of $\mathrm{B}^+$ and $\mathrm{B}^0$. They include the products of the charm hadrons, and the pions of the short-lived neutral kaon $\mathrm{K}^0_\mathrm{S}$.

| Per decay | am3_mojo | [PDG 2026](https://pdg.lbl.gov/2026/) |
|---|---|---|
| $\mathrm{D}^\pm$ | 0.233 | 0.233 ± 0.012 (input) |
| $\mathrm{D}^0$, $\bar{\mathrm{D}}^0$ | 0.646 | 0.646 ± 0.020 (input) |
| $\mathrm D_s^\pm$ | 0.106 | 0.106 ± 0.006 (input) |
| $\Lambda_c^\pm$ | 0.0353 | 0.0353 ± 0.0034 (input) |
| $\pi^\pm$ | 3.56 | 3.58 ± 0.07 |
| $\pi^0$ | 2.17 | 2.35 ± 0.11 |
| $\mathrm{K}^\pm$ | 0.56 | 0.789 ± 0.025 |
| $\mathrm{K}^0$, $\bar{\mathrm{K}}^0$ | 0.51 | 0.64 ± 0.04 |

The model has too few kaons: 0.56 charged ones against 0.79, and 0.51 neutral ones against 0.64. Its mode without a charm hadron makes one kaon, and its mode with a $\mathrm D_s^+$ makes none besides those of the charm decays. Of the energy of a bottom hadron, the neutrinos get 8.1 %, and the electrons and positrons ($\mathrm{e}^\pm$) get 3.6 %. These two values include the products of the charm hadrons and are the mean over the four species.
