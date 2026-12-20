# The pions of pp collisions below about 11 GeV

In a $\mathrm{pp}$ collision, a proton of the beam hits a proton of the target gas. The collision can make charged pions ($\pi^\pm$) and neutral pions ($\pi^0$). AM³ puts the pions of the protons below about 11 GeV below its energy grid, where the solver drops them. Below a transition energy, AM³ takes a simple approximation for the pions. The edge at 11 GeV holds at the default transition energy, and it moves up as this energy falls.

This page derives the model that gives these protons their pions. It also derives the decays of the pions that fall below the grid. For each result, it names the struct and the functions of the code that use it. The page starts from these sources:

- the cross sections of the pions of [Kafexhiu et al. (2014)](https://arxiv.org/abs/1406.7369) and [Blattnig et al. (2000)](https://arxiv.org/abs/hep-ph/0010170)
- the isobar model of [Moskalenko & Strong (1998)](https://arxiv.org/abs/astro-ph/9710124)
- the resonance $\Delta(1232)$, the pion and the muon of [PDG 2026](https://pdg.lbl.gov/2026/)
- the decays of the pions of [Lipari, Lusignoli & Meloni (2007)](https://arxiv.org/abs/0704.0718)

The module [pp_low_energy.py](pp_low_energy.py) checks each step: `.venv/bin/python tests/literature_checks/common/run.py pp_low_energy`.

## The hole of AM³'s pions

### The grid

AM³ follows the hadrons on a grid of energies $E_i = e^{i\Delta}$ GeV. The step is $\Delta$ = 0.1 in $\ln E$, and the integer $i$ starts at 0. Outside this step, $\Delta$ names a resonance on this page ([The charges](#the-charges)). The bin $i$ holds the energies from $e^{(i - 1/2)\Delta}$ GeV to $e^{(i + 1/2)\Delta}$ GeV.

The solver keeps the bins 0 and 1 empty. So it drops the charged pions below the lower edge of the bin 2, $e^{3\Delta/2}$ GeV = 1.162 GeV. The $\pi^0$ of all bins decay into photons at once. So AM³ loses only the $\pi^0$ below the lower edge of the bin 0, $e^{-\Delta/2}$ GeV = 0.951 GeV.

### The δ approximation

Write $m_p$ for the mass of the proton and $E_p$ for its energy in the frame of the gas. Its kinetic energy is $T_p = E_p - m_p$. Masses and momenta are given as energies. Below the transition energy $E_t$, 100 GeV by default, AM³ uses a $\delta$-functional approximation for the pions (see the [kaon page](../kaons/README.md#production-in-pp-collisions)). In this approximation, an inelastic collision makes one pion of each charge, with the energy $E_\pi = K_\pi T_p$.

AM³ takes the factor $K_\pi$ from a distribution $F_\pi(x, E_p)$ in the energy fraction $x = E_\pi/E_p$ of the pion. Its source is [Kelner, Aharonian & Bugayov (2006)](https://arxiv.org/abs/astro-ph/0606058). This distribution gives the pions per collision and per unit of $x$. Write $m_{\pi^0}$ for the mass of the $\pi^0$, $E_j$ for a grid point of the protons and $T_j = E_j - m_p$. The share of $T_j$ that the $\pi^0$ of a collision take is:

$$
K_\pi = \Delta\sum_i F_\pi\negthinspace\left(\frac{E_i}{E_j}, E_j\right)\left(1 - \frac{m_{\pi^0}}{E_i}\right)^{1/2}\frac{E_i^2}{E_jT_j}.
$$

The sum runs over the grid points $1 \le i \lt j$. It is the rectangle rule in $\ln E$ for the energy of these pions over $T_j$. The square root is AM³'s threshold factor at the mass of the $\pi^0$.

AM³ takes eq. 12 of Kelner et al. for $F_\pi$ by default. It takes the sum at the first grid point above $E_t$, which is 109.9 GeV for $E_t$ = 100 GeV. Then $K_\pi$ = 0.1102. The method `PPPions.build_kernels` in [pions.mojo](../../../src/am3_mojo/physics/proton_proton/pions.mojo) computes $K_\pi$. AM³'s kernel with $F_\pi$ makes the pions above about $K_\pi E_t$, from the protons above $E_t/{5}$.

A proton below the energy $E_\mathrm{c}$ thus makes its charged pions below the bin 2. A proton below $E_\mathrm{n}$ makes its $\pi^0$ below the bin 0:

$$
E_\mathrm{c} = m_p + \frac{e^{3\Delta/2}\thinspace\mathrm{GeV}}{K_\pi},\qquad E_\mathrm{n} = m_p + \frac{e^{-\Delta/2}\thinspace\mathrm{GeV}}{K_\pi}.
$$

With $K_\pi$ = 0.1102, $E_\mathrm{c}$ = 11.48 GeV and $E_\mathrm{n}$ = 9.57 GeV. Both lie below $E_t/{5}$ = 20 GeV, so AM³'s kernel does not take these protons either. These protons lose energy in their collisions. But they make no charged pions and, below $E_\mathrm{n}$, no $\pi^0$.

The model of this page covers them. For the charged pions, it ends at $E_\mathrm{c}$, and for the $\pi^0$ at $E_\mathrm{n}$. The method `PPLowEnergy.hole_edges` in [low_energy.mojo](../../../src/am3_mojo/physics/proton_proton/low_energy.mojo) computes the two edges.

A lower $E_t$ gives a smaller $K_\pi$, so the edges move up. At $E_t$ = 30 GeV, $K_\pi$ = 0.0981 and $E_\mathrm{c}$ = 12.78 GeV. Below an $E_t$ of about 60 GeV, $E_t/{5}$ lies below $E_\mathrm{c}$. Below about 50 GeV, it also lies below $E_\mathrm{n}$.

AM³'s kernel then takes the protons above $E_t/{5}$, but it gives them only the pions of the bins from $i_\mathrm{t}$ up. Here $i_\mathrm{t}$ is the integer part of $\ln(K_\pi E_t/\mathrm{GeV})/\Delta$, or 0 where $K_\pi E_t \le 1$ GeV. The bins below $i_\mathrm{t}$ take the pions of the $\delta$ approximation (`PPPions.sources` in [pions.mojo](../../../src/am3_mojo/physics/proton_proton/pions.mojo)). So for a proton above $E_t/{5}$, `PPLowEnergy.build` leaves the pion bins from $\max(i_\mathrm{t}, 2)$ up to AM³'s kernel. If $i_\mathrm{t}$ is below 2, the $\pi^0$ of the kernel start in the bin $i_\mathrm{t}$. The model then also drops its $\pi^0$ below the grid above the lower edge of this bin, $e^{(i_\mathrm{t} - 1/2)\Delta}$ GeV.

But where $i_\mathrm{t}$ is below 2, the kernel takes the protons above $E_t/{5}$ with a loss that pays for no pions below the grid. With pions of the model for these protons, the pions come on top of that loss. So there `PPLowEnergy.hole_edges` gives $E_t/{5}$ for both edges, and the model takes the protons only up to $E_t/{5}$. This holds for $E_t$ up to the grid point $e^{2.7}$ GeV = 14.88 GeV.

Write $E_\mathrm{e}$ for the edge of a charge. The proton bin $j$ holds the energies $E$ with $\ln(E/\mathrm{GeV})$ from $(j - 1/2)\Delta$ to $(j + 1/2)\Delta$. Its share of the width below the edge is:

$$
w_j = \frac{\ln(E_\mathrm{e}/\mathrm{GeV})}{\Delta} - j + \frac{1}{2}.
$$

The code cuts $w_j$ to the range from 0 to 1. The model gives the bin $j$ the share $w_j$ of its pions, because AM³ covers the rest of the bin. At the default, the charged pions end with the bin 24 at 11.02 GeV, with $w_{24}$ = 0.906. The method `PPLowEnergy.build` computes the shares.

## The number of pions

### The cross section of the neutral pions

[Kafexhiu et al. (2014)](https://arxiv.org/abs/1406.7369) fit the inclusive cross section $\sigma_\pi$ of the $\pi^0$. Below $T_p$ = 2 GeV, $\sigma_\pi$ is the sum of two cross sections. The first, $\sigma_{1\pi}$, is that of $\mathrm{pp} \to \mathrm{pp}\pi^0$. The second, $\sigma_{2\pi}$, is that of the channels with two pions. From 2 GeV on, $\sigma_\pi$ is the inelastic cross section $\sigma_\mathrm{inel}$ times the mean number $\langle n_{\pi^0}\rangle$ of $\pi^0$ per collision (their p. 5):

$$
\sigma_\pi = \sigma_{1\pi} + \sigma_{2\pi},\qquad \sigma_\pi = \sigma_\mathrm{inel}\langle n_{\pi^0}\rangle.
$$

Write $s = 2m_p(T_p + 2m_p)$ for the square of the energy in the center-of-momentum frame. Write $P_\pi^\ast$ for the largest momentum of the pion in this frame, and $\eta = P_\pi^\ast/m_{\pi^0}$. Their eq. 2 gives $\sigma_{1\pi}$ with a constant $\sigma_0$ and a Breit–Wigner factor $f_\mathrm{BW}(\sqrt{s})$:

$$
\sigma_{1\pi} = \sigma_0\eta^{1.95}(1 + \eta + \eta^5)\left[f_\mathrm{BW}(\sqrt{s})\right]^{1.86},\qquad \sigma_0 = 7.66 \times 10^{-3}\thinspace\mathrm{mb}.
$$

The pion has its largest momentum with the two protons at rest together in this frame, as one particle of the mass $2{m_p}$. The two-body kinematics of this case gives their eq. 3:

$$
\eta = \frac{\sqrt{(s - m_{\pi^0}^2 - 4m_p^2)^2 - 16m_{\pi^0}^2m_p^2}}{2m_{\pi^0}\sqrt{s}}.
$$

Their eq. 4 is a relativistic Breit–Wigner distribution without units. Its resonance has the mass $M$ = 1.1883 GeV and the width $\Gamma_\mathrm{r}$ = 0.2264 GeV:

$$
f_\mathrm{BW}(\sqrt{s}) = \frac{m_pK}{\left[(\sqrt{s} - m_p)^2 - M^2\right]^2 + M^2\Gamma_\mathrm{r}^2},\qquad K = \frac{\sqrt{8}M\Gamma_\mathrm{r}g}{\pi\sqrt{M^2 + g}},\qquad g = \sqrt{M^2(M^2 + \Gamma_\mathrm{r}^2)}.
$$

Here $K$ normalizes the distribution, and $g$ is short for the root. Their eq. 5 holds from 0.56 to 2 GeV, with $T_p$ in GeV. Below 0.56 GeV, $\sigma_{2\pi}$ is zero:

$$
\sigma_{2\pi} = \frac{5.7\thinspace\mathrm{mb}}{1 + \exp\left[-9.3(T_p - 1.4)\right]}.
$$

Their eq. 1 gives the inelastic cross section, with the natural logarithm. Its threshold $T_p^\mathrm{th}$ is that of $\mathrm{pp} \to \mathrm{pp}\pi^0$ ([below](#thresholds)):

$$
\sigma_\mathrm{inel} = \left[30.7 - 0.96\ln(T_p/T_p^\mathrm{th}) + 0.18\ln^2(T_p/T_p^\mathrm{th})\right]\left[1 - \left(\frac{T_p^\mathrm{th}}{T_p}\right)^{1.9}\right]^3\thinspace\mathrm{mb}.
$$

Their eqs. 6 and 7 fit the $\langle n_{\pi^0}\rangle$ of the event generator Geant 4.10.0. Eq. 6 holds for $T_p$ from 1 to 5 GeV:

$$
\langle n_{\pi^0}\rangle = -6 \times 10^{-3} + 0.237Q_p - 0.023Q_p^2,\qquad Q_p = \frac{T_p - T_p^\mathrm{th}}{m_p}.
$$

Here $Q_p$ is the kinetic energy above the threshold in units of $m_p$. Eq. 7 holds from 5 GeV on, with the coefficients $a_1$ to $a_5$:

$$
\langle n_{\pi^0}\rangle = a_1\xi_p^{a_4}\left[1 + \exp(-a_2\xi_p^{a_5})\right]\left[1 - \exp(-a_3\xi_p^{1/4})\right],\qquad \xi_p = \frac{T_p - 3\thinspace\mathrm{GeV}}{m_p}.
$$

Here $\xi_p$ is the kinetic energy above 3 GeV in units of $m_p$. For Geant 4.10.0, their Table IV gives 0.728, 0.596, 0.491, 0.2503 and 0.117 for $a_1$ to $a_5$. Kafexhiu et al. fit three more event generators, which AM³ can take above 50 or 100 GeV. All four give the same $\sigma_\pi$ below 50 GeV. The methods `PPPhotons.sigma_pi`, `sigma_1_pi`, `sigma_2_pi`, `sigma_inel` and `multip_pi0` in [photons.mojo](../../../src/am3_mojo/physics/proton_proton/photons.mojo) compute these cross sections. AM³'s photons of the $\mathrm{pp}$ collisions use them too.

### Thresholds

To make particles of the total mass $M_{X}$, a collision needs $\sqrt{s} \ge M_{X}$, that is $T_p \ge (M_{X}^2 - 4m_p^2)/2m_p$. For $\mathrm{pp} \to \mathrm{pp}\pi^0$, $M_{X} = 2m_p + m_{\pi^0}$. Write $m_\pi$ for the mass of the charged pion. The lightest final state with a $\pi^-$ is $\mathrm{pp}\pi^+\pi^-$, with $M_{X} = 2m_p + 2m_\pi$. The two thresholds, $T_p^\mathrm{th}$ for the $\pi^0$ and $T_2$ for the $\pi^-$, are:

$$
T_p^\mathrm{th} = 2m_{\pi^0} + \frac{m_{\pi^0}^2}{2m_p},\qquad T_2 = 4m_\pi + \frac{2m_\pi^2}{m_p}.
$$

With the masses of the code, $T_p^\mathrm{th}$ = 0.2797 GeV, as Kafexhiu et al. give it, and $T_2$ = 0.5998 GeV. The model makes pions only above $T_p^\mathrm{th}$.

### The charges

Below $T_p$ = 1 GeV, the model takes the pions from the $\Delta(1232)$ resonance, an excited state of the nucleon: $\mathrm{pp} \to \mathrm{N}\Delta$, then $\Delta \to \mathrm{N}\pi$. Here $\mathrm{N}$ is a nucleon, $\mathrm{p}$ a proton and $\mathrm{n}$ a neutron. The $\Delta(1232)$ has the isospin 3/2, and 99.4% of its decays give $\mathrm{N}\pi$ (PDG 2026, $\Delta(1232)$ listing, pp. 1 and 5). Two protons have the isospin state $\vert 1, 1\rangle$: the isospin 1 with the third component 1. The Clebsch–Gordan coefficients of $1/{2} \otimes 3/{2} \to 1$ and of $1/{2} \otimes 1 \to 3/{2}$ give the probabilities $P$ of the final states:

$$
P(\mathrm{n}\Delta^{++}) = \frac{3}{4},\qquad P(\mathrm{p}\Delta^+) = \frac{1}{4},\qquad P(\Delta^+ \to \mathrm{p}\pi^0) = \frac{2}{3},\qquad P(\Delta^+ \to \mathrm{n}\pi^+) = \frac{1}{3}.
$$

The $\Delta^{++}$ decays into $\mathrm{p}\pi^+$. So a collision makes $3/{4} + 1/{12} = 5/{6}$ $\pi^+$, $1/{4} \times 2/{3} = 1/{6}$ $\pi^0$ and no $\pi^-$. So the ratio $R_+$ of the cross sections of the $\pi^+$ and the $\pi^0$ is 5. The ratio $R_{-}$ of the $\pi^-$ and the $\pi^0$ is 0. The ratio of the $\pi^0$ is $R_0 = 1$.

From $T_p$ = 2 GeV on, the code takes the ratios of the fits of [Blattnig et al. (2000)](https://arxiv.org/abs/hep-ph/0010170). They fit the total cross sections of the three pions. Their eqs. 29–31 give these as $\sigma_{\pi^0}$, $\sigma_{\pi^+}$ and $\sigma_{\pi^-}$, with $T_p$ in GeV:

$$
\sigma_{\pi^0} = \left(0.007 + 0.1\frac{\ln T_p}{T_p} + \frac{0.3}{T_p^2}\right)^{-1},\qquad \sigma_{\pi^+} = \left(0.00717 + 0.0652\frac{\ln T_p}{T_p} + \frac{0.162}{T_p^2}\right)^{-1},\qquad \sigma_{\pi^-} = \left(0.00456 + \frac{0.0846}{T_p^{0.5}} + \frac{0.577}{T_p^{1.5}}\right)^{-1}.
$$

Only their ratios enter the code, so their units cancel. At 2 GeV, the ratios are $\hat R_+$ = 1.660 and $\hat R_-$ = 0.4347. Between 1 and 2 GeV, the code interpolates $R_+$. The $\Delta$ makes no $\pi^-$, but the channels with two pions make $\pi^-$ from $T_2$ on. So $R_{-}$ grows linearly from $T_2$ to 2 GeV:

$$
R_+ = 5^{1 - u}\hat R_+^{\thinspace u},\qquad u = \frac{\ln(T_p/\mathrm{GeV})}{\ln 2},\qquad R_- = \hat R_-\frac{T_p - T_2}{2\thinspace\mathrm{GeV} - T_2}.
$$

The variable $u$ grows from 0 at 1 GeV to 1 at 2 GeV. So $\ln R_+$ is linear in $\ln T_p$. Below $T_2$, $R_{-}$ is zero. Both ratios are continuous. The functions `charge_ratio` and `blattnig_total` in [low_energy.mojo](../../../src/am3_mojo/physics/proton_proton/low_energy.mojo) compute them.

### The rate

Write $q$ for the charge of the pion, $n_\mathrm{H}$ for the density of the target protons and $c$ for the speed of light. A proton of the bin $j$ has the kinetic energy $T_j$ and the speed $\beta_jc$. It makes pions of the charge $q$ at the rate:

$$
\Gamma_q(E_j) = n_\mathrm{H}c\thinspace\beta_j\thinspace\sigma_\pi(T_j)\thinspace R_q(T_j)\thinspace w_j.
$$

AM³'s rates of the $\mathrm{pp}$ collisions take a speed of 1. This model keeps the speed, because its protons are slow. The method `PPLowEnergy.build` computes $\Gamma_q/n_\mathrm{H}$ for each proton bin. The spectra below hold one pion per collision. So the rate alone sets the number of the pions.

## The spectra

### The isobar model

Below $T_p$ = 3 GeV, the pions have the spectrum of the isobar model of Stecker (1970). [Moskalenko & Strong (1998)](https://arxiv.org/abs/astro-ph/9710124) give it in their Appendix B.1. A collision makes a $\Delta$ of the mass $m_\Delta$. In the center-of-momentum frame, the $\Delta$ moves forwards or backwards along the direction of the protons. It decays isotropically into a nucleon and a pion. In this section, $m_\pi$ is the mass of the pion of each charge.

Write $\gamma_c$ for the Lorentz factor of the center-of-momentum frame in the frame of the gas. In the center-of-momentum frame, the $\Delta$ has the Lorentz factor $\gamma_\Delta^\ast$. In the rest frame of the $\Delta$, the pion has the Lorentz factor $\gamma_\pi^\prime$. In the frame of the gas, the forward and the backward $\Delta$ have the Lorentz factors $\gamma_+$ and $\gamma_-$. Each speed $\beta$ belongs to the Lorentz factor $\gamma$ of the same label, with $\beta = (1 - \gamma^{-2})^{1/2}$.

A pion of the energy $\varepsilon_\pi$ in the frame of the gas has the Lorentz factor $\gamma_\pi = \varepsilon_\pi/m_\pi$. The step function $H_\pm$ is 1 for a $\gamma_\pi$ between two limits, and 0 otherwise. The limits are $\gamma_\pm\gamma_\pi^\prime(1 - \beta_\pm\beta_\pi^\prime)$ and $\gamma_\pm\gamma_\pi^\prime(1 + \beta_\pm\beta_\pi^\prime)$. Their eq. B1 gives the distribution $f_\pi$ of the pions in $\varepsilon_\pi$:

$$
f_\pi = \frac{1}{4m_\pi\gamma_\pi^\prime\beta_\pi^\prime}\left(\frac{H_+}{\gamma_+\beta_+} + \frac{H_-}{\gamma_-\beta_-}\right),\qquad \gamma_\pm = \gamma_c\gamma_\Delta^\ast(1 \pm \beta_c\beta_\Delta^\ast),\qquad \gamma_c = \frac{\sqrt{s}}{2m_p} = \frac{T_p + 2m_p}{\sqrt{s}}.
$$

Two-body kinematics gives the other two Lorentz factors:

$$
\gamma_\Delta^\ast = \frac{s + m_\Delta^2 - m_p^2}{2\sqrt{s}m_\Delta},\qquad \gamma_\pi^\prime = \frac{m_\Delta^2 + m_\pi^2 - m_p^2}{2m_\Delta m_\pi}.
$$

In the center-of-momentum frame, the $\Delta$ and a nucleon share the energy $\sqrt{s}$. In the rest frame of the $\Delta$, the pion and a nucleon share the energy $m_\Delta$. The code takes the mass $m_p$ for both nucleons. Moskalenko & Strong print $\gamma_\Delta^\ast$ with $m_p$ for $m_p^2$: $(s + m_\Delta^2 - m_p)/2\sqrt{s}m_\Delta$. This form has the wrong dimension, so the code uses the correct one.

In the rest frame of the $\Delta$, the pion moves isotropically. So its energy in the frame of the gas is evenly distributed between two limits, $\varepsilon_\pm^\mathrm{lo}$ and $\varepsilon_\pm^\mathrm{hi}$. For each direction of the $\Delta$, $f_\pi$ spreads half a pion over this range:

$$
\varepsilon_\pm^\mathrm{lo} = m_\pi\gamma_\pm\gamma_\pi^\prime(1 - \beta_\pm\beta_\pi^\prime),\qquad \varepsilon_\pm^\mathrm{hi} = m_\pi\gamma_\pm\gamma_\pi^\prime(1 + \beta_\pm\beta_\pi^\prime),\qquad \frac{\varepsilon_\pm^\mathrm{hi} - \varepsilon_\pm^\mathrm{lo}}{4m_\pi\gamma_\pi^\prime\beta_\pi^\prime\gamma_\pm\beta_\pm} = \frac{1}{2}.
$$

So $f_\pi$ holds one pion. Write $m_\Delta^0$ for the mass at the peak of a Breit–Wigner distribution and $\Gamma$ for its half width at half maximum. Their eq. B2 averages $f_\pi$ over this distribution of $m_\Delta$. The mean $F_\pi$ is not the $F_\pi(x, E_p)$ of AM³'s kernel:

$$
F_\pi = \Gamma\left[\arctan\frac{\sqrt{s} - m_p - m_\Delta^0}{\Gamma} - \arctan\frac{m_p + m_\pi - m_\Delta^0}{\Gamma}\right]^{-1}\int_{m_p + m_\pi}^{\sqrt{s} - m_p}\frac{f_\pi\thinspace dm_\Delta}{(m_\Delta - m_\Delta^0)^2 + \Gamma^2}.
$$

The mass $m_\Delta$ runs from $m_p + m_\pi$ to $\sqrt{s} - m_p$. At the lower end, the nucleon and the pion of the decay are at rest together. At the upper end, the other nucleon is at rest in the center-of-momentum frame. In the variable $a$, the distribution is flat:

$$
a = \arctan\frac{m_\Delta - m_\Delta^0}{\Gamma},\qquad \frac{da}{dm_\Delta} = \frac{\Gamma}{(m_\Delta - m_\Delta^0)^2 + \Gamma^2}.
$$

So $F_\pi$ is the mean of $f_\pi$ over an even $a$, between the values $a_\mathrm{lo}$ and $a_\mathrm{hi}$ at the two ends of the mass. The function `PPLowEnergy._isobar` in [low_energy.mojo](../../../src/am3_mojo/physics/proton_proton/low_energy.mojo) takes 48 Gauss–Legendre nodes in $a$.

The Breit–Wigner distribution falls to half its peak at $m_\Delta - m_\Delta^0 = \pm\Gamma$. So its full width at half maximum is $2\Gamma$. PDG 2026 gives the Breit–Wigner mass of the $\Delta(1232)$ as 1230 to 1234 MeV ($\Delta(1232)$ listing, p. 3). It gives the full width $\Gamma_\Delta$ as 114 to 120 MeV (p. 4). The code takes the centers of these ranges:

$$
m_\Delta^0 = 1232\thinspace\mathrm{MeV},\qquad \Gamma = \frac{\Gamma_\Delta}{2} = 58.5\thinspace\mathrm{MeV}.
$$

These are `M_DELTA` and `GAMMA_DELTA` in [low_energy.mojo](../../../src/am3_mojo/physics/proton_proton/low_energy.mojo). Moskalenko & Strong note under eq. B2 that their $\Gamma$ is a factor of 2 higher than the width of the particle data tables. For the form of eq. B2, it is a factor of 2 lower.

### The fits of Blattnig et al.

Above $T_p$ = 7 GeV, the pions have the spectra of [Blattnig et al. (2000)](https://arxiv.org/abs/hep-ph/0010170). They fit these spectra from 2 to 50 GeV. Write $T_\pi$ for the kinetic energy of the pion in the frame of the gas. With $T_p$ and $T_\pi$ in GeV, their eq. 24 gives the spectrum $d\sigma/dE$ of the $\pi^0$, with the constants $B_k$. Here $E$ is the energy of the pion, and $F_1$ and $F_2$ are short for two parts of the formula:

$$
F_2 = B_1T_\pi^{B_2} + B_3T_p^{B_4},\qquad F_1 = \exp\left(B_5 + \frac{B_6}{\sqrt{T_p}} + B_7T_p^{B_8} + B_9T_\pi^{B_{10}} + B_{11}T_\pi^{B_{12}}\right),\qquad \frac{d\sigma}{dE} = B_{13}T_\pi^{B_{14}}\frac{F_1}{F_2} + B_{15}T_\pi^{B_{16}}\exp\left(B_{17}\sqrt{T_\pi}\right).
$$

Their eq. 26 gives the spectrum of the $\pi^+$, with the constants $D_k$:

$$
F_2 = D_1T_\pi^{D_2} + D_3T_p^{D_4},\qquad F_1 = \exp\left(D_5 + \frac{D_6}{\sqrt{T_p}} + D_7T_\pi^{D_8} + D_9T_\pi^{D_{10}}\right),\qquad \frac{d\sigma}{dE} = D_{11}T_\pi^{D_{12}}\frac{F_1}{F_2} + D_{13}T_\pi^{D_{14}}\exp\left(D_{15}\sqrt{T_\pi} + D_{16}T_p^{D_{17}}\right).
$$

Their eq. 28 for the $\pi^-$ has the same form, with the constants $H_k$ for the $D_k$. Their Tables 2, 4 and 6 give the constants:

| $k$ | $B_k$ | $D_k$ | $H_k$ |
|---|---|---|---|
| 1 | $1.3 \times 10^{-10}$ | $4.5 \times 10^{-11}$ | $2.39 \times 10^{-10}$ |
| 2 | −2.86 | −2.98 | −2.8 |
| 3 | $4.27 \times 10^{-9}$ | $1.18 \times 10^{-9}$ | $1.14 \times 10^{-8}$ |
| 4 | −2.4 | −2.55 | −2.3 |
| 5 | 22.3 | 22.3 | 22.3 |
| 6 | −1.87 | −0.765 | −2.23 |
| 7 | 1.28 | −35.3 | −31.3 |
| 8 | −1.25 | 0.0938 | 0.0938 |
| 9 | −33.2 | −22.5 | −24.9 |
| 10 | 0.0938 | 0.0313 | 0.0313 |
| 11 | −23.6 | $2.5 \times 10^6$ | $2.5 \times 10^6$ |
| 12 | 0.0313 | 0.25 | 0.25 |
| 13 | $2.5 \times 10^6$ | 60322 | 60322 |
| 14 | 0.25 | 1.18 | 1.1 |
| 15 | 60322 | −72.2 | −65.9 |
| 16 | 1.07 | 0.941 | −9.39 |
| 17 | −67.5 | 0.1 | −1.25 |

The function `blattnig_spectrum` in [low_energy.mojo](../../../src/am3_mojo/physics/proton_proton/low_energy.mojo) computes these spectra, with the constants `BL_PI0`, `BL_PIP` and `BL_PIM`. The spectra end at the largest energy of the pion. Write $E_\pi^\mathrm{cm}$ and $P_\pi^\mathrm{cm}$ for the energy and the momentum of the pion in the center-of-momentum frame, with the two protons at rest together. This is the largest momentum of the pion in this frame. A pion has the largest energy $E_\pi^\mathrm{max}$ as it moves forwards with this momentum (Kafexhiu et al., eq. 10):

$$
E_\pi^\mathrm{cm} = \frac{s - 4m_p^2 + m_\pi^2}{2\sqrt{s}},\qquad E_\pi^\mathrm{max} = \gamma_c\left(E_\pi^\mathrm{cm} + \beta_cP_\pi^\mathrm{cm}\right),\qquad P_\pi^\mathrm{cm} = \sqrt{(E_\pi^\mathrm{cm})^2 - m_\pi^2}.
$$

For the $\pi^0$, $P_\pi^\mathrm{cm} = m_{\pi^0}\eta$. The function `pion_max_energy` computes $E_\pi^\mathrm{max}$. The function `PPLowEnergy._scaling` integrates a spectrum from $T_\pi$ = 1 MeV to $E_\pi^\mathrm{max}$, and it normalizes the result to one pion. Below 1 MeV, the spectra hold less than 0.04% of their pions.

### From one model to the other

Write $Y_q^\mathrm{iso}$ for the pions of one collision in the isobar model, and $Y_q^\mathrm{fit}$ for those in the fits. Between $T_p$ = 3 and 7 GeV, the code mixes them into the pions $Y_q$ of a collision. The fits have the share $v$:

$$
Y_q = (1 - v)Y_q^\mathrm{iso} + vY_q^\mathrm{fit},\qquad v = \frac{T_p - 3\thinspace\mathrm{GeV}}{4\thinspace\mathrm{GeV}}.
$$

The code cuts $v$ to the range from 0 to 1. Moskalenko & Strong join their two models in the same way between 3 and 7 GeV (their p. 10).

### On the points

The code puts the pions on points. The first are 43 nodes from the mass of the pion to $e^{3\Delta/2}$ GeV, evenly spaced in $\ln E$, about 0.05 apart. Then come the grid points $E_i$ from $i = 2$ on. They end at the first grid point above 1.2 times the largest energy of a $\pi^0$ of the model, 12.18 GeV at the default. The function `PPLowEnergy.sub_nodes` makes the nodes.

A pion of the energy $E$ between two points $P_k \le E \lt P_{k+1}$ goes to both. The upper point takes the share $f = (E - P_k)/(P_{k+1} - P_k)$, and the lower one $1 - {f}$. So the number and the energy of the pions stay the same. The function `PPLowEnergy._put` does this, and `PPLowEnergy._put_box` does it for each piece of a box between two points.

Write $N_j$ for the density of the nucleons per unit $\ln E$ in the proton bin $j$. Write $Y_{q,ij}$ for the pions of the charge $q$ at the point $i$ of one collision of a proton of the bin $j$. The source $Q_q$ of the pions on the grid is per unit $\ln E$, volume and time. The node $k$ below the grid gets $S_{q,k}$ pions per unit volume and time. Here $\Delta$ is the step of the grid:

$$
Q_q(E_i) = \sum_jN_j\thinspace\Gamma_q(E_j)\thinspace Y_{q,ij},\qquad S_{q,k} = \Delta\sum_jN_j\thinspace\Gamma_q(E_j)\thinspace Y_{q,kj}.
$$

The source $Q_q$ joins AM³'s pions of the $\mathrm{pp}$ collisions. The pions of the nodes decay at once. The method `PPLowEnergy.sources` computes both.

## Decays at once

A pion below the grid has a Lorentz factor of at most 8.3. PDG 2026 gives the mean lives $\tau$ of the $\pi^\pm$ and the muon ($\pi^\pm$ listing, p. 3, and muon listing, p. 2). They make $c\tau$ = 7.80 m for the pion and 658.6 m for the muon. So the mean decay length is at most 64.5 m for the pion and 7.2 km for its muon. The code lets them decay at once. The struct `SlowPionDecays` in [slow_pions.mojo](../../../src/am3_mojo/physics/decay/slow_pions.mojo) holds the products of one pion of each node.

### The decay of the pion

The decay $\pi^+ \to \mu^+\nu_\mu$ makes 99.988% of the decays of the $\pi^+$ (PDG 2026, $\pi^\pm$ listing, p. 4). Its products are a muon and a muon neutrino. The code neglects the decay $\pi^+ \to \mathrm{e}^+\nu_e$, with the branching fraction $1.230 \times 10^{-4}$. Write $m_\mu$ for the mass of the muon. In the rest frame of the pion, the muon and the neutrino have the momentum $p^\ast$. The muon has the energy $E_\mu^\ast$, the Lorentz factor $\gamma^\ast$ and the speed $\beta^\ast$:

$$
p^\ast = \frac{m_\pi^2 - m_\mu^2}{2m_\pi},\qquad E_\mu^\ast = \frac{m_\pi^2 + m_\mu^2}{2m_\pi},\qquad \gamma^\ast = \frac{E_\mu^\ast}{m_\mu},\qquad \beta^\ast = \frac{p^\ast}{E_\mu^\ast}.
$$

So $p^\ast$ = 29.79 MeV. The neutrino is left-handed, and the pion has no spin. So the spin of the $\mu^+$ points against its momentum. The helicity $h$ is 1 for a spin along the momentum and −1 for a spin against it. So this $\mu^+$ has $h = -1$, as Lipari et al. state (their p. 6).

### The decay of the muon

Take a product of the decay $\mu^+ \to \mathrm{e}^+\nu_e\bar\nu_\mu$ in the rest frame of the muon. It has the fraction $x$ of the largest energy $W = m_\mu/2$. From here on, $x$ has this meaning. In this frame, write $\theta$ for the angle between the product and the motion of the muon in the rest frame of the pion. For massless products, V−A theory gives the distributions per unit $x$ and $\cos\theta$:

$$
\phi_\mathrm{e}(x, \cos\theta) = x^2\left[(3 - 2x) + h(2x - 1)\cos\theta\right],\qquad \phi_{\nu_e}(x, \cos\theta) = 6x^2(1 - x)(1 - h\cos\theta).
$$

Here $\phi_\mathrm{e}$ is the distribution of the $\mathrm{e}^+$ and of the $\bar\nu_\mu$, which the matrix element treats alike. The distribution of the $\nu_e$ is $\phi_{\nu_e}$. Each sums to 1 over $0 \le x \le 1$ and $-1 \le \cos\theta \le 1$.

The Michel parameters describe the spectrum of the $\mathrm{e}^+$ ($\rho$) and its change with the angle to the spin of the muon ($\delta$ and $\xi$). PDG 2026 lists $\rho$ = 0.74979 ± 0.00026 and $\delta$ = 0.75047 ± 0.00034 (muon listing, pp. 9 and 10). It lists the parameter $\xi$ times the polarization of the muon as 1.0009 (+0.0016, −0.0007) (p. 10). V−A theory predicts 0.75, 0.75 and 1.

In a frame where the muon is fast, a product takes the fraction $y$ of the energy of the muon. Its distribution $F$ in $y$ follows from $\phi$:

$$
y = \frac{x}{2}(1 + \cos\theta),\qquad F(y) = \int_y^1\frac{2}{x}\thinspace\phi\negthinspace\left(x, \frac{2y}{x} - 1\right)dx.
$$

With $\phi_\mathrm{e}$ and $\phi_{\nu_e}$ for $\phi$, $F$ is the spectrum of eqs. 20 and 21 of Lipari, Lusignoli & Meloni. They give it for a muon of the helicity $h$, with $x$ for $y$. For the $\bar\nu_\mu$, and so for the $\mathrm{e}^+$, it is:

$$
F_{\mu^+ \to \bar\nu_\mu}(y, h) = \left(\frac{5}{3} - 3y^2 + \frac{4y^3}{3}\right) + h\left(-\frac{1}{3} + 3y^2 - \frac{8y^3}{3}\right).
$$

For the $\nu_e$, it is:

$$
F_{\mu^+ \to \nu_e}(y, h) = (2 - 6y^2 + 4y^3) + h(2 - 12y + 18y^2 - 8y^3).
$$

### The chain

Write $x_\mu$ for the fraction of the energy of a fast $\pi^+$ that its muon takes. Lipari et al. give the spectra in $x_\mu$ in their eqs. 18 and 19. These are $F_\mathrm{R}$ of the right-handed ($h = 1$) $\mu^+$ and $F_\mathrm{L}$ of the left-handed ($h = -1$) one:

$$
F_\mathrm{R}(x_\mu) = \frac{r(1 - x_\mu)}{(1 - r)^2x_\mu},\qquad F_\mathrm{L}(x_\mu) = \frac{x_\mu - r}{(1 - r)^2x_\mu},\qquad r = \frac{m_\mu^2}{m_\pi^2}.
$$

Both hold for $r \le x_\mu \le 1$. Their sum is $1/(1 - {r})$, the even spectrum of their eq. 15. Write $z$ for the fraction of the energy of the pion that a product of the chain takes. The number $N$ of these products per unit $z$ is:

$$
\frac{dN}{dz} = \int_r^1\left[F_\mathrm{R}(x_\mu)F\negthinspace\left(\frac{z}{x_\mu}, 1\right) + F_\mathrm{L}(x_\mu)F\negthinspace\left(\frac{z}{x_\mu}, -1\right)\right]\frac{dx_\mu}{x_\mu}.
$$

Here $F$ is the spectrum of the product, eq. 20 or 21. Its arguments stand for $y$ and $h$, and it is zero for $z \gt x_\mu$.

The code follows the chain in the rest frame of the pion, where the muon has the helicity $h = -1$. There, a product with $x$ and $\theta$ has the energy $E^\prime$. The direction of the muon is isotropic, so the product is isotropic in this frame too. Write $\gamma_\pi$ and $\beta_\pi$ for the Lorentz factor and the speed of the pion. The energy $E$ of the product in the frame of the gas is then evenly distributed between two limits:

$$
E^\prime = \gamma^\ast Wx(1 + \beta^\ast\cos\theta),\qquad \gamma_\pi E^\prime(1 - \beta_\pi) \le E \le \gamma_\pi E^\prime(1 + \beta_\pi).
$$

The code takes $\phi_\mathrm{e}$ and $\phi_{\nu_e}$ with $h = -1$ at 32 Gauss–Legendre nodes in $x$ and 8 in $\cos\theta$. The neutrino of the pion has $E^\prime = p^\ast$. The chain of a $\pi^-$ is the charge conjugate. Its $\mathrm{e}^-$ and $\nu_\mu$ have the spectrum of the $\mathrm{e}^+$, and its $\bar\nu_e$ has that of the $\nu_e$. A $\pi^0$ makes two photons of the energy $m_{\pi^0}/2$ each in its rest frame. For a fast pion, the spectra of the code are those of the chain of Lipari et al. above.

A box has the mean energy $\gamma_\pi E^\prime$, and a pion of the energy $E_\pi$ has $\gamma_\pi = E_\pi/m_\pi$. So at any speed of the pion, a product takes on average the share $\langle E^\prime\rangle/m_\pi$ of its energy. Write $\langle E_\mathrm{e}\rangle$, $\langle E_{\nu_e}\rangle$ and $\langle E_{\nu_\mu}\rangle$ for the mean energies of the $\mathrm{e}^+$, the $\nu_e$ and the $\nu_\mu$ of the pion. This $E_\mathrm{e}$ is not the edge $E_\mathrm{e}$ above:

$$
\frac{\langle E_\mathrm{e}\rangle}{E_\pi} = \frac{3}{20} + \frac{r}{5},\qquad \frac{\langle E_{\nu_e}\rangle}{E_\pi} = \frac{1}{5} + \frac{r}{10},\qquad \frac{\langle E_{\nu_\mu}\rangle}{E_\pi} = \frac{1 - r}{2}.
$$

With $r$ = 0.5731, the $\mathrm{e}^+$ and the $\bar\nu_\mu$ take 0.2646 each. The $\nu_e$ takes 0.2573, and the $\nu_\mu$ of the pion 0.2135. The four shares sum to 1. The chain of Lipari et al. gives the same shares.

The method `SlowPionDecays.build` puts the products of one pion of each node on the grids of their particles, and `SlowPionDecays.decay` sums them over the nodes. The docstring of the struct gives the grids and their units. Each piece of a box goes to the two grid points around its mean energy. The struct `Points` drops a product outside its grid.

## In a time step

The method `SimulationManager._pp_low_energy_part` in [manager.mojo](../../../src/am3_mojo/simulation/manager.mojo) makes the pions of a step, and then the products of those of the nodes. The pions on the grid join AM³'s pions of the $\mathrm{pp}$ collisions (`AM3.get_pions_proton_proton` in [am3class.mojo](../../../src/am3_mojo/api/am3class.mojo)). The $\mathrm{e}^\pm$ of the decays at once join the pairs of the $\mathrm{pp}$ collisions (`AM3.get_pairs_proton_proton`). Their neutrinos join those of the $\mathrm{pp}$ collisions. Their photons join the photons of the $\pi^0$ decays (`AM3.get_photons_pi0_decay_proton_proton`). `AM3.get_pions_proton_proton_low_energy`, `AM3.get_neutrinos_proton_proton_low_energy` and `AM3.get_photons_pi0_decay_proton_proton_low_energy` give the pions, neutrinos and photons of this model alone.

The method `AM3.set_process_pp_low_energy` in [am3class.mojo](../../../src/am3_mojo/api/am3class.mojo) switches the model, which is on by default. It needs AM³'s $\mathrm{pp}$ process with its emission. The decays at once of the $\pi^\pm$ need the decay of the pions. The products of their muons also need the decay of the muons. The model makes $\pi^0$ only with `AM3.set_process_pp_emission_pi0_into_cascade`. Otherwise, the photons of Kafexhiu et al. stand for the $\pi^0$ of all protons.
