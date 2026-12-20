# Hyperons

Proton-proton ($\mathrm{pp}$) collisions make the hyperons $\Lambda$, $\Sigma^\pm$, $\Sigma^0$, $\Xi^0$ and $\Xi^-$. A hyperon is a baryon with one or more strange quarks. The two-body kaon channels of the photo-hadronic interactions (of nucleons with photons) also make hyperons. The hyperons [decay](#decays) at once, where they are made.

This page starts from measured data. [Aduszkiewicz et al. (2016)](https://arxiv.org/abs/1510.03720) (NA61/SHINE), [Kichimi et al. (1978)](https://doi.org/10.1016/0370-2693(78)90152-1) and the compilation of [Gaździcki & Röhrich (1996)](https://arxiv.org/abs/hep-ex/9607004) give the spectra and multiplicities of the $\Lambda$. A multiplicity is the mean number of a particle per inelastic collision. [Anticic et al. (2010)](https://arxiv.org/abs/1004.1889) (NA49) and [Aduszkiewicz et al. (2020)](https://arxiv.org/abs/2006.02062) (NA61/SHINE) give the $\Sigma$ and the $\Xi$. The page also uses the listings of the Particle Data Group ([PDG 2026](https://pdg.lbl.gov/2026/)) and AM³'s pions ($\pi^\pm$ and $\pi^0$) of [Kelner et al. (2006)](https://arxiv.org/abs/astro-ph/0606058).

From these sources, the page derives the equations and tables that the Mojo code uses. The module [hyperon_production.py](hyperon_production.py) checks every step: `.venv/bin/python tests/literature_checks/common/run.py hyperon_production`.

## Production in photo-hadronic interactions

The two-body kaon channels $\gamma\mathrm N \to \mathrm K\Lambda, \mathrm K\Sigma$ make a hyperon with each kaon, and the hyperon decays at once. Here $\gamma$ is a photon, $\mathrm N$ is a nucleon and $\mathrm K$ is a kaon. The kaon page gives these channels in its section [Two-body production near threshold](../kaons/README.md#two-body-production-near-threshold), and its section [Charge bookkeeping](../kaons/README.md#charge-bookkeeping) derives the decays. The struct `PGHyperons` in [hyperons.mojo](../../../src/am3_mojo/physics/proton_gamma/hyperons.mojo) holds the decays of the hyperon of each channel, and adds their pions to those of the photo-pion channels. It also gives the cross sections with which the decays change the type of the nucleon. The method `AM3.set_process_kaons` in [am3class.mojo](../../../src/am3_mojo/api/am3class.mojo) turns these hyperons on with the kaons.

## Production in pp collisions

In $\mathrm{pp}$ collisions, am3_mojo takes the hyperons from measured data. Fits give their spectrum above the transition energy $E_t$ of AM³'s pions and their number per collision below it.

AM³'s pions come from [Kelner et al.](https://arxiv.org/abs/astro-ph/0606058)'s $F_\pi$ above $E_t$ and from the $\delta$ approximation below it. Here $F_\pi$ is the energy spectrum of the pions of a collision. In the $\delta$ approximation, all pions of a collision have one energy.

Kelner et al. define $F_\pi$ by the inclusive cross section of the pions (their eq. 1). An inclusive cross section counts every pion, whatever else the collision makes. They do not say whether their simulations let the hyperons decay. As for the kaons, am3_mojo assumes that $F_\pi$ holds no pions of hyperon decays.

### The measured hyperons

The $\Sigma^0$ decays into $\Lambda\gamma$, a $\Lambda$ and a photon, before it leaves the target. So a measurement of the $\Lambda$ counts the $\Lambda$ of the $\Sigma^0$ decays too. [Aduszkiewicz et al. (2016)](https://arxiv.org/abs/1510.03720) (NA61/SHINE) say so (their p. 2). [Gaździcki & Röhrich (1996)](https://arxiv.org/abs/hep-ex/9607004) (GR) say that their compilation also holds some of the $\Lambda$ of the $\Xi$ decays (their p. 3). This page writes $\Lambda + \Sigma^0$ for the measured $\Lambda$. am3_mojo takes the spectrum of $\Lambda + \Sigma^0$ from these measurements, and it gives each of the six hyperons a fixed share of it.

[Anticic et al. (2010)](https://arxiv.org/abs/1004.1889) (NA49) estimate the charged $\Sigma$ (their Sec. 9.3, pp. 42–43). The energy of their collisions in the center-of-momentum frame is $\sqrt{s}$ = 17.2 GeV. They take three averages of bubble-chamber data: $\Sigma^0/\Lambda$ = 0.4, $(\Sigma^- + \Sigma^0 + \Sigma^+)/\Lambda$ = 0.99 and $\Sigma^+/\Sigma^-$ = 3.3. In these ratios, the symbol of a hyperon stands for its number per collision, which the angle brackets of $\langle\Lambda\rangle$ also mark. With $\langle\Lambda\rangle$ = 0.12 per inelastic collision, they find 0.07 charged $\Sigma$ per collision, $\langle\Sigma^+\rangle$ = 0.054 and $\langle\Sigma^-\rangle$ = 0.016. Their 0.07 is $(0.99 - 0.4) \times 0.12$ = 0.0708.

So they take both ratios over the same $\Lambda$, the 0.12 measured, which holds the $\Lambda$ of the $\Sigma^0$ decays. am3_mojo therefore takes the $\Sigma^0$ as 0.4 of $\Lambda + \Sigma^0$. [Aduszkiewicz et al. (2020)](https://arxiv.org/abs/2006.02062) (NA61/SHINE) measured $\langle\Xi^-\rangle = (3.3 \pm 0.1 \pm 0.6) \times 10^{-3}$ at the beam momentum 158 GeV/c, where $\sqrt{s}$ = 17.3 GeV (their Table 7, p. 17). The first error is statistical and the second is systematic. Isospin symmetry gives as many $\Xi^0$ as $\Xi^-$. The hyperons per $\Lambda + \Sigma^0$ are then:

| Hyperon | Per $\Lambda + \Sigma^0$ | From |
|---|---|---|
| $\Lambda$ | 0.6 | $1 - {0.4}$ |
| $\Sigma^+$ | 0.45 | 0.054/0.12 |
| $\Sigma^0$ | 0.4 | $\Sigma^0/\Lambda$ = 0.4 |
| $\Sigma^-$ | 0.1333 | 0.016/0.12 |
| $\Xi^0$ | 0.0275 | as many as $\Xi^-$ |
| $\Xi^-$ | 0.0275 | 0.0033/0.12 |

These are 1.638 hyperons per $\Lambda + \Sigma^0$. The function `pp_hyperon_share` in [hyperons.mojo](../../../src/am3_mojo/physics/proton_proton/hyperons.mojo) gives the shares.

The $\Xi$ are 0.055 per $\Lambda + \Sigma^0$. So at most 5.5 % of the $\Lambda + \Sigma^0$ of GR's compilation count twice.

The shares are those at $\sqrt{s}$ = 17.2 GeV. At $\sqrt{s}$ = 13 TeV, [Acharya et al. (2021)](https://arxiv.org/abs/2005.11120) give 0.0198 for $\Xi^- + \bar\Xi^+$ (their Table 8), where the bar marks the antiparticle. This is 0.11 of their $\Lambda + \bar\Lambda$, four times the share of the $\Xi^-$ here. Both numbers are per collision and per unit of rapidity at mid-rapidity. The rapidity measures a particle's velocity along the beam. At mid-rapidity, this velocity is close to zero in the center-of-momentum frame.

### The spectrum above 100 GeV

As for the kaons, $x = E_Y/E_p$ is the share of the proton energy $E_p$ that a hyperon of energy $E_{Y}$ takes. The number of $\Lambda + \Sigma^0$ per inelastic collision in $d{x}$ is $F_Y(x, E_p)\thinspace dx$. Above the transition energy $E_t$ = 100 GeV of AM³'s pions, am3_mojo takes:

$$
F_Y(x, E_p) = c\thinspace x^{a - 1}(1 - x)^n + r_c\thinspace\hat F_\pi(x, E_p)\left(1 - \frac{m_\Lambda}{xE_p}\right)^{1/2}.
$$

Here $c$, $a$, $n$ and $r_c$ are four parameters, and $m_\Lambda$ is the mass of the $\Lambda$. The function $\hat F_\pi$ is a pion spectrum of Kelner et al. am3_mojo sets $F_Y = 0$ for $xE_p \le m_\Lambda$ and for $x \ge 1$.

The first part does not change with $E_p$ at fixed $x$ (Feynman scaling). It is the leading part: the beam proton turns into a hyperon, which keeps a large share of its energy. The second part is the central part, made in proportion to the pions. Its $\hat F_\pi$ is the $F_\pi$ of eq. 12 of [Kelner, Aharonian & Bugayov (2006)](https://arxiv.org/abs/astro-ph/0606058) without its pion threshold factor, as for the kaons above $10^6$ GeV. The threshold factor of the $\Lambda$ mass $m_\Lambda$ takes its place.

Kelner et al.'s $F_\pi$ counts the $\pi^0$ (their eq. 3). So $r_c$ is the number of $\Lambda + \Sigma^0$ per $\pi^0$ in the central part, where the threshold factor is close to 1. The function `pp_hyperon_F` in [hyperons.mojo](../../../src/am3_mojo/physics/proton_proton/hyperons.mojo) gives $F_{Y}$.

The four parameters $c$, $a$, $n$ and $r_c$ are a least-squares fit to ten points at the beam momenta 158 and 405 GeV/c. Two points are the multiplicities $\langle\Lambda\rangle$ there, the second from GR's Table 1. The others are distributions in Feynman's variable $x_F$. The hyperon has the longitudinal momentum $p_L^\ast$ in the center-of-momentum frame, the beam proton has the momentum $p^\ast$ there, and $x_F = p_L^\ast/p^\ast$.

At 158 GeV/c, they are the $dn/dx_{F}$ of [Aduszkiewicz et al. (2016)](https://arxiv.org/abs/1510.03720) from $x_F$ = 0.05 to 0.35 (their Table 6). This is the number of $\Lambda$ per inelastic collision and per unit $x_F$. At 405 GeV/c, [Kichimi et al. (1978)](https://doi.org/10.1016/0370-2693(78)90152-1) give the cross section per unit $\vert x_F\vert$ from $\vert x_F\vert$ = 0.2 to 1. Half of it over the inelastic cross section of $\mathrm{pp}$ collisions, $\sigma_\mathrm{inel}$ = 32.1 mb, gives $dn/dx_{F}$.

Kichimi et al. take the largest momentum of a $\Lambda$ for $p^\ast$, 0.2 % less at 405 GeV/c. The fit takes $p^\ast$ for both experiments. The transverse mass of a hyperon is $m_T = (m_\Lambda^2 + p_T^2)^{1/2}$, where $p_T$ is its momentum across the beam. In the lab, a hyperon of transverse mass $m_T$ then has this share of $E_p$:

$$
x = \frac{\gamma_\mathrm{cm}E^\ast + \beta_\mathrm{cm}\gamma_\mathrm{cm}x_Fp^\ast}{E_p},\qquad E^\ast = \left(m_T^2 + x_F^2p^{\ast 2}\right)^{1/2},\qquad p^\ast = \left(\frac{s}{4} - m_p^2\right)^{1/2}.
$$

Here $s$ is the squared energy in the center-of-momentum frame, $m_p$ is the proton mass, and $E^\ast$ is the hyperon's energy in that frame. The frame moves with the Lorentz factor $\gamma_\mathrm{cm} = (E_p + m_p)/\sqrt{s}$ and the speed $\beta_\mathrm{cm}$, in units of the speed of light. Its $\beta_\mathrm{cm}\gamma_\mathrm{cm}$ is $p_p/\sqrt{s}$, with the beam momentum $p_p$. The fit takes one transverse mass, $m_T = m_\Lambda$ + 0.17 GeV. In Table 5 (p. 18) of [Aduszkiewicz et al. (2016)](https://arxiv.org/abs/1510.03720), the mean transverse mass exceeds $m_\Lambda$ by 0.156 to 0.181 GeV. The distributions in $x$ and $x_F$ then relate as:

$$
\frac{dn}{dx} = \frac{dn}{dx_F}\left(\frac{dx}{dx_F}\right)^{-1},\qquad \frac{dx}{dx_F} = \left(\frac{\gamma_\mathrm{cm}x_Fp^\ast}{E^\ast} + \beta_\mathrm{cm}\gamma_\mathrm{cm}\right)\frac{p^\ast}{E_p}.
$$

Here $dn/d{x}$ is the number of $\Lambda$ per inelastic collision and per unit $x$, which $F_{Y}$ fits. At 158 GeV/c, $x_F$ = 0.05 to 0.35 become $x$ = 0.104 to 0.364. At 405 GeV/c, $x_F$ = 0.2, 0.4 and 1 become $x$ = 0.210, 0.405 and 1.001. So there, the fit takes the bins in $x_F$ as bins in $x$. Its $\chi^2$ is the sum of the squared deviations, each in units of its error:

| $c$ | $a$ | $n$ | $r_c$ | $\chi^2$ | Points |
|---|---|---|---|---|---|
| 0.267 | 1.635 | 1.359 | 0.04096 | 3.18 | 10 |

The spectrum gives these numbers of $\Lambda + \Sigma^0$ per collision:

| $E_p$ [GeV] | $10^2$ | $10^3$ | $10^4$ | $10^5$ | $10^6$ | $10^8$ |
|---|---|---|---|---|---|---|
| $\Lambda + \Sigma^0$ | 0.0947 | 0.156 | 0.242 | 0.353 | 0.493 | 0.858 |

The leading part makes 0.049 of them at high energies. Other data check the fit:

- GR's Table 1 from 100 to 405 GeV/c holds ten points, one of them in the fit. Nine lie within 1.6 standard deviations of the spectrum. The point at 147 GeV/c lies 4.9 standard deviations above it.
- [Ansorge et al. (1989)](https://doi.org/10.1016/0550-3213(89)90090-4) (UA5) count $\Lambda + \bar\Lambda + \Sigma^0 + \bar\Sigma^0$ per inelastic proton-antiproton ($\mathrm{p}\bar{\mathrm{p}}$) collision at $\sqrt{s}$ = 200 and 900 GeV. The spectrum lies 1.2 and 1.6 standard deviations above half of their numbers. In $\mathrm{p}\bar{\mathrm{p}}$ collisions, only the proton makes a leading $\Lambda$. So the $\Lambda + \Sigma^0$ of $\mathrm{pp}$ collisions lie above half of the UA5 number by half the leading part, 0.024. Their record also gives a systematic error of 20 %, which these standard deviations leave out.
- [Acharya et al. (2021)](https://arxiv.org/abs/2005.11120) (ALICE) give the number of particles per collision and per unit of rapidity at mid-rapidity at $\sqrt{s}$ = 13 TeV (their Table 8, p. 23): 0.1807 for $\Lambda + \bar\Lambda$ and 4.775 for $\pi^+ + \pi^-$. Their $\Lambda$ hold the $\Sigma^0$ but not the $\Xi$ decays (their p. 16). The ratio, 0.038, compares with $r_c$ = 0.041.

No antihyperons are made. At 405 GeV/c, [Kichimi et al. (1978)](https://doi.org/10.1016/0370-2693(78)90152-1) find 0.63 mb of $\bar\Lambda$ against 4.05 mb of $\Lambda$. The central part makes about as many $\bar\Lambda$ as $\Lambda$. At $10^6$ GeV, the central part takes 21 % of the energy of the $\Lambda + \Sigma^0$.

### Below 100 GeV

As for the [kaons](../kaons/README.md#the-kaon-spectra), a $\delta$-functional approximation applies below $E_t$. The proton has the kinetic energy $T_p = E_p-m_p$, and the mean $x$ of $F_Y(x, E_t)$ is $\langle x\rangle$. So the factor $K_Y = E_t\langle x\rangle/(E_t-m_p)$ is the mean fraction of $T_p$ per $\Lambda + \Sigma^0$ at $E_t$. Each collision makes $\tilde n_Y$ $\Lambda + \Sigma^0$ of the energy $E_Y = \max(K_YT_p, \gamma_\mathrm{cm}m_\Lambda)$. The floor $\gamma_\mathrm{cm}m_\Lambda$ is the energy of a $\Lambda$ at rest in the center-of-momentum frame, and it takes over below $E_p$ = 12.7 GeV. The number per collision is:

$$
\tilde n_Y(E_p) = n_t\left(\frac{1 - s_\mathrm{th}/s}{1 - s_\mathrm{th}/s_t}\right)^{a_Y}\left(\frac{s}{s_t}\right)^{b_Y},\qquad n_t = \int_0^1F_Y(x, E_t)\thinspace dx,\qquad s = 2m_p^2 + 2m_pE_p.
$$

Here $s_t$ is the value of $s$ at $E_t$, $s_\mathrm{th}$ is its value at the threshold, and $a_Y$ and $b_Y$ are two exponents. The threshold of $\mathrm{pp} \to \mathrm p\Lambda\mathrm K^+$, where the $\mathrm K^+$ has the mass $m_{\mathrm K^+}$, is $\sqrt{s_\mathrm{th}} = m_p + m_\Lambda + m_{\mathrm K^+}$, at the beam momentum 2.34 GeV/c. At $E_t$, $\tilde n_Y$ equals the $n_t$ of the spectrum, so the number of hyperons per collision is continuous. The spectrum gives $n_t$ = 0.0947, $\langle x\rangle$ = 0.2538 and $K_{Y}$ = 0.2562.

The exponents $a_Y$ = 3.076 and $b_Y$ = 0.01710 are a least-squares fit to GR's Table 1. The fit takes its twelve points below 100 GeV/c, without the point at 24.5 GeV/c that GR leave out (their p. 3). The fit has $\chi^2$ = 48.6. The point at 69 GeV/c lies 3.2 standard deviations above it. A free factor in place of $n_t$ gives $\chi^2$ = 31.3. But it also gives 0.120 $\Lambda + \Sigma^0$ per collision at $E_t$, 26 % more than the spectrum there.

The functions `pp_hyperon_moments`, `pp_hyperon_mult_fit` and `pp_hyperon_sqrt_s_th` in [hyperons.mojo](../../../src/am3_mojo/physics/proton_proton/hyperons.mojo) give $n_t$ and the mean $x$ at $E_t$, the fit $\tilde n_Y$ and the threshold.

### Energy bookkeeping

The protons lose the energy of the pions and photons of the [decays](#decays). These products take the fraction $\kappa_Y$ of $E_p$. The density of the target protons is $n_H$. From here on, $c$ is the speed of light, not the parameter of $F_{Y}$. AM³'s energy-loss rate of $\mathrm{pp}$ collisions, $\dot E/E$ for a proton of energy $E$, then gains $-n_Hc\thinspace\sigma_\mathrm{inel}\kappa_Y$. The dot marks the time derivative.

The section [On the grid](#on-the-grid) derives the kernels $K^q_{ij}$ of the products $q$. A kernel gives the rate at which a proton of the bin $j$ makes products in the bin $i$. The bins have the energies $E_j$ and $E_i$, and $\Delta$ is the step of the grids in $\ln E$. With these kernels:

$$
\sigma_\mathrm{inel}(E_j)\thinspace\kappa_Y(E_j) = \frac{\Delta}{c}\sum_q\sum_iK^q_{ij}\thinspace\frac{E_i}{E_j}.
$$

The sum over $q$ runs over the pions and photons. The sum over $i$ runs over the bins that the solver keeps. These are the hadron bins from 2 on for the $\pi^\pm$, and all bins for the $\pi^0$ and the photons. So the protons lose exactly the energy of the products.

Above $E_t$, $\kappa_Y$ is about 0.304 times the share $\int_0^1xF_Y\thinspace dx$ of $E_p$ that the $\Lambda + \Sigma^0$ take. This is 0.0073 at 100 GeV and 0.0077 at $10^6$ GeV. The method `ProtonProton.Calc_PP_ProtonLoss` in [proton_proton.mojo](../../../src/am3_mojo/physics/proton_proton/proton_proton.mojo) adds the term.

## Evolution

The hyperons decay at once. All but the $\Sigma^0$ decay through the weak interaction. With the mean lives $\tau$ of [PDG 2026](https://pdg.lbl.gov/2026/), their decay lengths $c\tau$ at rest run from 2.4 cm ($\Sigma^+$) to 8.7 cm ($\Xi^0$). In flight, the Lorentz factor $\gamma$ multiplies them. In a magnetic field $B$ (in gauss, G), a charged hyperon radiates its energy away before it decays only above $\gamma \approx 2.6 \times 10^{14}$ $(1\ \mathrm{G}/B)$. This is the value of the $\Sigma^-$, and those of the $\Sigma^+$ and $\Xi^-$ are higher.

So am3_mojo does not evolve the hyperons. The method `AM3.set_process_hyperons` in [am3class.mojo](../../../src/am3_mojo/api/am3class.mojo) turns the hyperons of $\mathrm{pp}$ collisions on (default on). Their decay products also need the hadronic processes (`AM3.set_process_hadronic`) and $\mathrm{pp}$ collisions with emission (`AM3.set_process_pp` and `AM3.set_process_pp_emission`). The methods `SimulationManager.hyperons_can_act` and `SimulationManager.hyperons_pp_active` in [manager.mojo](../../../src/am3_mojo/simulation/manager.mojo) combine these switches. In each time step, the method `ProtonProton.Calc_PP_HyperonSrc` in [proton_proton.mojo](../../../src/am3_mojo/physics/proton_proton/proton_proton.mojo) computes the products.

The user can also inject hyperons, with `set_injection_rate_Lambda` and the setters of the other species and of the antiparticles. They decay at once too, by the same modes. No collision made them, so only the totals take their products. Here the nucleons of the decays count as products, because no proton of a collision continues as one of them. They join the protons and neutrons, and so do the antinucleons of the antihyperons. The code also keeps the electron-positron pairs of $\Sigma^0 \to \Lambda\mathrm e^+\mathrm e^-$. The struct `InjectedDecays` in [decay/injected.mojo](../../../src/am3_mojo/physics/decay/injected.mojo) computes the products.

## Decays

The six hyperons of $\mathrm{pp}$ collisions decay through their [PDG 2026](https://pdg.lbl.gov/2026/) modes, which the [charm page](../charm/README.md#short-lived-products) lists. They make protons ($\mathrm p$), neutrons ($\mathrm n$), pions, photons ($\gamma$) and electron-positron pairs ($\mathrm e^+\mathrm e^-$). The $\Lambda$ of the $\Sigma^0$ and $\Xi$ decays decays in turn.

Take a two-body decay of a hyperon of mass $M$ at rest. A product of mass $m_1$ next to a product of mass $m_2$ has the energy $E^\ast = (M^2 + m_1^2 - m_2^2)/(2M)$. A fast hyperon that decays isotropically (the hyperons are taken as unpolarized) gives it the mean share $E^\ast/M$ of its energy. The pions and photons of the decays then take these shares of the energy of each hyperon:

| Hyperon | Modes | Share of the energy in pions and photons |
|---|---|---|
| $\Lambda$ | $\mathrm p\pi^-$, $\mathrm n\pi^0$ | 0.154 |
| $\Sigma^+$ | $\mathrm p\pi^0$, $\mathrm n\pi^+$ | 0.195 |
| $\Sigma^0$ | $\Lambda\gamma$, $\Lambda\mathrm e^+\mathrm e^-$ | 0.206 |
| $\Sigma^-$ | $\mathrm n\pi^-$ | 0.199 |
| $\Xi^0$ | $\Lambda\pi^0$ | 0.277 |
| $\Xi^-$ | $\Lambda\pi^-$ | 0.280 |

Per $\Lambda + \Sigma^0$, the decays make:

| Product | Per $\Lambda + \Sigma^0$ | Energy, in units of the energy of the $\Lambda + \Sigma^0$ |
|---|---|---|
| $\pi^+$ | 0.218 | 0.0425 |
| $\pi^-$ | 0.837 | 0.132 |
| $\pi^0$ | 0.638 | 0.105 |
| $\gamma$ | 0.398 | 0.0249 |
| $\mathrm p$ | 0.908 | 0.741 |
| $\mathrm n$ | 0.730 | 0.593 |
| $\mathrm e^+\mathrm e^-$ pairs | 0.002 | 0.0001 |

The energies add up to 1.638, the hyperons per $\Lambda + \Sigma^0$, which all have the spectrum $F_{Y}$. The pions and photons carry 0.304 of it. The decays make 0.619 more $\pi^-$ than $\pi^+$ per $\Lambda + \Sigma^0$, mainly from $\Lambda \to \mathrm p\pi^-$.

The $\pi^\pm$ join AM³'s $\mathrm{pp}$ pions, which decay into muons and neutrinos as AM³'s do. The $\pi^-$ outnumber the $\pi^+$, so the neutrinos of these pions and of their muons have more electron antineutrinos ($\bar\nu_e$) than electron neutrinos ($\nu_e$).

The $\pi^0$ always decay into photons at once, as the $\pi^0$ of the kaon decays do. The photons join the photons of the $\pi^0$ decays of the $\mathrm{pp}$ collisions. The nucleons do not count as products. Each is the proton that continues after the collision, or one of the [neutrons of the collision](../pp_neutrons/README.md#neutrons-of-hyperon-decays). The $\mathrm e^+\mathrm e^-$ pairs of $\Sigma^0 \to \Lambda\mathrm e^+\mathrm e^-$ are dropped.

### On the grid

The [tables of the charm decays](../charm/README.md#tables-on-the-grid) give the products of each hyperon on a grid of energy fractions. Its points are $x_k = e^{-k\Delta}$ with integer $k$, where $\Delta$ is the step of the grids in $\ln E$. The index $y$ labels a hyperon. Here $T_{y\to q}(x_k)$ is the number of products $q$ per decay and per unit $\ln x$ at $x_k$. The tables include the decays of the $\Lambda$ of the $\Sigma^0$ and $\Xi$ decays, by the cascade of the [short-lived products](../charm/README.md#short-lived-products). The function `short_lived_tables` in [decay/short_lived.mojo](../../../src/am3_mojo/physics/decay/short_lived.mojo) builds the tables of the six hyperons.

The products per $\Lambda + \Sigma^0$ are then $D_q(x_k) = \sum_y f_yT_{y\to q}(x_k)$, with the shares $f_y$ of the section [The measured hyperons](#the-measured-hyperons). With densities per unit $\ln E$, the products $q$ have this source in the bin $i$:

$$
E_iQ_q(E_i) = n_H\Delta\sum_jK^q_{ij}\thinspace E_jN_p(E_j),\qquad K^q_{ij} = c\thinspace\sigma_\mathrm{inel}(E_j)\sum_lY_{lj}\thinspace D_q\negthinspace\left(\frac{E_i}{E_l}\right),\qquad Y_{lj} = \Delta\thinspace\frac{E_l}{E_j}F_Y\negthinspace\left(\frac{E_l}{E_j}, E_j\right).
$$

Here $n_H$ is the density of the target protons and $N_p$ that of the protons per unit energy. The source $Q_q$ is the number of products $q$ per unit energy, volume and time. The bins $i$, $j$ and $l$ have the energies $E_i$, $E_j$ and $E_l$, and $c$ is the speed of light. The proton bin $j$ makes $Y_{lj}$ $\Lambda + \Sigma^0$ per collision in the hadron bin $l$. The product of energy $E_i$ takes the share $E_i/E_l$ of the hyperon's energy. As for the kaons, $\sigma_\mathrm{inel}$ is eq. 1 of [Kafexhiu et al. (2014)](https://arxiv.org/abs/1406.7369), in its version for the charged pions.

Below $E_t$, $Y_{lj}$ shares $\tilde n_Y$ between the two hadron bins around $E_{Y}$, as for the kaons. The photons have their own grid, whose energies $e^{m\Delta}$ GeV, with integer $m$, lie on those of the hadron grid. Products outside their grid are dropped. These are pions below 1 GeV, and photons above the top of their grid, from protons above about $2 \times 10^{12}$ GeV.

The struct `PPHyperons` in [hyperons.mojo](../../../src/am3_mojo/physics/proton_proton/hyperons.mojo) computes this source with one matrix for all products, $c\thinspace\sigma_\mathrm{inel}(E_j)\thinspace Y_{lj}$. The function `_fill_at_once_source` in [common.mojo](../../../src/am3_mojo/physics/proton_proton/common.mojo) builds the matrix. The struct `AtOnceDecay` in [at_once_decay.mojo](../../../src/am3_mojo/model/at_once_decay.mojo) takes the sum over $l$ for each product.
