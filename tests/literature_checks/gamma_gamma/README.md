# Muon and pion pairs from photon–photon collisions

Above a center-of-momentum energy of $2m_\mu c^2$, two photons make a muon pair, $\gamma\gamma \to \mu^+\mu^-$. Here $m_\mu$ is the muon mass and $c$ is the speed of light. Above $2m_\pi c^2$, with $m_\pi$ the mass of the charged pion, they also make a pair of charged pions, $\gamma\gamma \to \pi^+\pi^-$. Above $2m_{\pi^0}c^2$, with $m_{\pi^0}$ the mass of the neutral pion, they make a pair of neutral pions, $\gamma\gamma \to \pi^0\pi^0$.

For the muons, this page starts from the Landau & Lifshitz volume on quantum electrodynamics ([Berestetskii, Lifshitz & Pitaevskii (1982)](https://doi.org/10.1016/C2009-0-24486-2)), §88. It compares their photon loss with AM³'s rate for $\gamma\gamma \to \mathrm e^+\mathrm e^-$ ([Klinger et al. (2024)](https://arxiv.org/abs/2312.13371)). For the pions, [Kłusek-Gawenda & Szczurek (2013)](https://arxiv.org/abs/1302.4204) give the amplitude of point-like pions and the width of the $f_2(1270)$ resonance. [PDG 2026](https://pdg.lbl.gov/2026/) gives the parameters of this resonance. The page fits a model to the measured cross sections of the charged pions ([Pion pairs](#pion-pairs)). For the neutral pions, it takes the resonance alone and compares it with the measured cross sections ([Neutral pion pairs](#neutral-pion-pairs)).

From these sources, the page derives the equations and tables that the Mojo code uses, with the corresponding struct and function. The module [gamma_gamma.py](gamma_gamma.py) checks every step: `.venv/bin/python tests/literature_checks/common/run.py gamma_gamma`.

## Notation

Energies are in units of $m_ec^2$, as in the code, with $m_e$ the electron mass. Below, $\hbar = c = 1$, with $\hbar$ the reduced Planck constant. A photon has the energy $e$, and $\mu = m_\mu/m_e$ is the muon mass in units of the electron mass. The square of the energy in the center-of-momentum (cm) frame is $s$, in units of $m_e^2$.

In the cm frame, each muon has the energy $\sqrt{s}/2$ and the velocity $v$. Its direction makes the angle $\theta$ with that of a photon. The page writes $u = v\cos\theta$ and $\xi = 1 - v^2 = 4\mu^2/s$. The code calls $\xi$ `eps` and $v$ `beta`. Cross sections are in units of the Thomson cross section $\sigma_T = 8\pi r_e^2/3$, with $r_e$ the classical electron radius. Rates are in units of $\sigma_Tc$, the code's units for the photons.

## Muon pairs

### Annihilation and pair formation

[Berestetskii, Lifshitz & Pitaevskii](https://doi.org/10.1016/C2009-0-24486-2) give the angular distribution of the photons of $\mathrm e^+\mathrm e^- \to \gamma\gamma$ in the cm frame (their eq. 88.13, p. 370):

$$
d\sigma = \frac{r_e^2m^2}{4\varepsilon\vert\mathbf p\vert}\left[\frac{\varepsilon^2 + \mathbf p^2(1 + \sin^2\theta)}{\varepsilon^2 - \mathbf p^2\cos^2\theta} - 2\frac{\mathbf p^4\sin^4\theta}{(\varepsilon^2 - \mathbf p^2\cos^2\theta)^2}\right]do.
$$

Here the electron and the positron each have the energy $\varepsilon$ and the momentum $\mathbf p$. The angle $\theta$ lies between the momenta of the electron and of one photon. The cross section into the element of solid angle $d{o}$ is $d\sigma$. The electron has the mass $m$ and the classical radius $r_e = e^2/m$, with $e$ its charge in Gaussian units. Their eq. 88.15 (p. 370) gives the total cross section:

$$
\sigma = \pi r_e^2\thinspace\frac{1 - v^2}{4v}\left[\frac{3 - v^4}{v}\ln\frac{1 + v}{1 - v} - 2(2 - v^2)\right].
$$

The velocity is $v = \vert\mathbf p\vert/\varepsilon$. The two photons are identical, so the total counts each pair of directions once.

The Problem to §88 (p. 371) finds the cross section of the inverse process, pair formation by two photons (after Breit and Wheeler, 1934). Both processes have the same squared amplitudes. Write $\sigma_\mathrm{ann}$ for the cross section of the annihilation and $\sigma_\mathrm{form}$ for that of the pair formation. In the cm frame, $d\sigma_\mathrm{form} = v^2\thinspace d\sigma_\mathrm{ann}$. The electron and the positron are not identical, so the total is not halved:

$$
\sigma_\mathrm{form} = 2v^2\sigma_\mathrm{ann} = \frac{1}{2}\pi r_e^2(1 - v^2)\left[(3 - v^4)\ln\frac{1 + v}{1 - v} - 2v(2 - v^2)\right].
$$

For two photons of energies $\omega_1$ and $\omega_2$ that move in opposite directions, the Problem gives $v = (1 - m^2/\omega_1\omega_2)^{1/2}$. For a muon pair, $m$ is the muon mass. The radius $r_e = e^2/m$ is then that of the muon, $e^2/m_\mu = r_e/\mu$ with the electron's $r_e$. This cross section is the lowest order of quantum electrodynamics (QED). It leaves out the radiative corrections of order $\alpha$, the fine-structure constant.

### In the variables of the code

In the cm frame of the muon pair, $\varepsilon = \sqrt{s}/2$ and $\vert\mathbf p\vert = v\varepsilon$. The solid angle is $do = 2\pi\thinspace d\cos\theta = 2\pi\thinspace du/v$. Eq. 88.13 times $v^2$ then gives the distribution of the muons in $u$. In the code's units, with $s$ in units of $m_e^2$ and $\sigma$ in units of $\sigma_T$, it is:

$$
s^2\frac{d\sigma}{du} = \frac{3\mu^2}{\xi}\thinspace A(u),\qquad A(u) = -1 + \frac{2(1 + \xi)}{1 - u^2} - \frac{2\xi^2}{(1 - u^2)^2}.
$$

Here $A$ holds the dependence of the distribution on $u$. The function `lepton_coef` in [muons.mojo](../../../src/am3_mojo/physics/gamma_gamma/muons.mojo) gives $3\mu^2A(u)/\xi$ as the coefficients of 1, $1/(1 - u^2)$ and $1/(1 - u^2)^2$. The integral of $A$ over $u$ is:

$$
\int_{-v}^{v}A(u)\thinspace du = (3 - v^4)\ln\frac{1 + v}{1 - v} - 2v(2 - v^2).
$$

So $s^2\sigma$ is $3\mu^2/\xi$ times this integral. With the radius $r_e/\mu$ and $\pi r_e^2 = 3\sigma_T/8$, this is $\sigma_\mathrm{form}$ for a muon pair.

The function $A({u})$ is even in $u$, so each muon has the same distribution. QED keeps parity, and the photons are unpolarized. So the muons of each charge have both helicities alike. The helicity is the spin along the direction of motion. The code puts half of each charge into its left-handed muons and half into its right-handed ones.

## Pion pairs

In this section, $\mu = m_\pi/m_e$ is the mass of the charged pion in units of the electron mass. The velocity of each pion in the cm frame is $v$. The page keeps $u = v\cos\theta$ and $\xi = 1 - v^2 = 4\mu^2/s$, with $\theta$ the angle between a pion and a photon. In the formulas of the resonance, energies are in GeV. This section is about the charged pions. The neutral pions have their own section ([Neutral pion pairs](#neutral-pion-pairs)).

### Born term

Charged pions have spin zero. For point-like pions, scalar QED gives the amplitude of $\gamma\gamma \to \pi^+\pi^-$. This lowest-order amplitude is the Born term. It is the sum of a contact term and two terms of the exchange of a pion between the photons. In these two, either pion is next to the first photon. [Kłusek-Gawenda & Szczurek](https://arxiv.org/abs/1302.4204) write the three terms in their eqs. 2.1 to 2.3, and their sum, eq. 2.4, is:

$$
\mathcal M = e^2\varepsilon_{1\mu}\varepsilon_{2\nu}\left[2g^{\mu\nu} + \frac{(2p_-^\mu - q_1^\mu)(2p_+^\nu - q_2^\nu)}{(q_1 - p_-)^2 - m_\pi^2} + \frac{(2p_+^\mu - q_1^\mu)(2p_-^\nu - q_2^\nu)}{(q_1 - p_+)^2 - m_\pi^2}\right].
$$

The photons have the momenta $q_1$ and $q_2$ and the polarizations $\varepsilon_1$ and $\varepsilon_2$. The pions have the momenta $p_+$ and $p_{-}$. Here $e$ is the charge of the pion in Heaviside-Lorentz units, and $g^{\mu\nu}$ is the metric tensor. In this equation, $\mu$ and $\nu$ are Lorentz indices, not the mass, and the sum runs over them.

In the denominators, Kłusek-Gawenda & Szczurek write $t$ and $u$ and do not define them. Only $t = (q_1 - p_-)^2$ and $u = (q_1 - p_+)^2$ make the sum gauge invariant, as their eq. 2.6 states. So the page writes them out, and below, $u$ is again $v\cos\theta$. Over the polarizations of the photons, the mean of the squared amplitude is:

$$
\frac{1}{4}\sum\vert\mathcal M\vert^2 = 2e^4A_\pi(u),\qquad A_\pi(u) = 1 - \frac{2\xi}{1 - u^2} + \frac{2\xi^2}{(1 - u^2)^2}.
$$

Here $A_\pi$ holds the dependence of this mean on $u$. The two photons have the total helicity 0 or 2 along the collision axis. The squared amplitudes of the two cases are:

$$
\vert\mathcal M_0\vert^2 = \frac{4e^4\xi^2}{(1 - u^2)^2},\qquad \vert\mathcal M_2\vert^2 = 4e^4\left(1 - \frac{\xi}{1 - u^2}\right)^2.
$$

The subscript of $\mathcal M$ is the total helicity. So $A_\pi$ is $(\vert\mathcal M_0\vert^2 + \vert\mathcal M_2\vert^2)/4e^4$. In the cm frame, $d\sigma/d\Omega$ $= v\langle\vert\mathcal M\vert^2\rangle/(64\pi^2s)$, with $d\Omega = 2\pi\thinspace du/v$ and $e^2 = 4\pi\alpha$. Here $\langle\vert\mathcal M\vert^2\rangle$ is the mean above, $d\Omega$ is the element of solid angle and $s$ is not yet in units of $m_e^2$. In the code's units, the Born cross section of the pions then has the distribution:

$$
s^2\frac{d\sigma_B}{du} = \frac{3\mu^2}{2\xi}\thinspace A_\pi(u).
$$

$A_\pi$ is even in $u$, so both pions have the same distribution. Its integral over $u$ is:

$$
\int_{-v}^{v}A_\pi(u)\thinspace du = 2v(2 - v^2) - (1 - v^4)\ln\frac{1 + v}{1 - v}.
$$

### The model

The model adds two cross sections. The first is the Born term, times a factor $F({s})$ for pions of finite size. The second is the resonance $f_2(1270)$, which decays into two pions:

$$
\frac{d\sigma}{du} = F(s)\frac{d\sigma_B}{du} + \frac{d\sigma_{f_2}}{du},\qquad F(s) = \left[1 + \left(\frac{s}{s_0}\right)^4\right]^{-1/2}.
$$

Here $s$ and $s_0$ are in GeV². The scale $s_0$ is the only free parameter of the fit, and $\sigma_{f_2}$ is the cross section of the $f_2$. Near the threshold, $F = 1$, and the Born term holds. At large $s$, $F$ falls as $(s_0/s)^2$.

The measured cross sections fall in this way. Above a cm energy of 2 GeV, the ratio of each data set to the Born term falls as $s^{-1.98}$ ([Fit to the data](#fit-to-the-data)).

The pion model adds cross sections, not amplitudes. It leaves out the $f_0(500)$, the $f_0(980)$ and the resonances above 1.5 GeV. Its fit to the data has $\chi^2$ = 1159 for 292 points.

Two photons make the $f_2$ mostly in the state of helicity 2: PDG 2026 gives 0.037 for the ratio of helicity 0 to helicity 2. It then decays into two pions with the angular distribution $\vert Y_2^2(\theta)\vert^2$, which is proportional to $\sin^4\theta$. Here $Y_2^2$ is the spherical harmonic of degree 2 and order 2. With $\cos\theta = u/v$, this is:

$$
\frac{d\sigma_{f_2}}{du} = \frac{15}{16}\thinspace\sigma_{f_2}\frac{(v^2 - u^2)^2}{v^5}.
$$

The cross section $\sigma_{f_2}$ is a relativistic Breit-Wigner, the line shape of a resonance. The $f_2$ has the spin $J = 2$, the mass $M$, the width $\Gamma(W)$ and the width $\Gamma_{\gamma\gamma}$ into two photons. Here $W = \sqrt s$, and $B_{+-}$ is the share of its decays into $\pi^+\pi^-$:

$$
\sigma_{f_2} = \frac{8\pi(2J + 1)\Gamma_{\gamma\gamma}B_{+-}\Gamma(W)M^2}{W^2\left[(W^2 - M^2)^2 + M^2\Gamma(W)^2\right]},\qquad B_{+-} = \frac{2}{3}B_{\pi\pi}.
$$

Here $B_{\pi\pi}$ is the share of its decays into two pions of any charge. Times $(\hbar c)^2$, $\sigma_{f_2}$ is in cm². The $f_2$ decays into two pions in a D wave, with the orbital angular momentum 2. Its width therefore grows as $p^5$ above the threshold, with the momentum $p$ of the pions in the cm frame. The Blatt-Weisskopf factor of Kłusek-Gawenda & Szczurek's eq. 2.14 then damps it, with their radius $R = 1$ fm:

$$
\Gamma(W) = \Gamma\left(\frac{p}{p_R}\right)^5\frac{M}{W}\thinspace\frac{(Rp_R)^4 + 3(Rp_R)^2 + 9}{(Rp)^4 + 3(Rp)^2 + 9},\qquad p = \left(\frac{W^2}{4} - m_\pi^2\right)^{1/2}.
$$

The momentum $p_R$ is $p$ at $W = M$, and $\Gamma$ is the width at $W = M$. Their eq. 2.13 has the first power of $p/p_R$, and no $M/W$. For a narrow resonance, the integral of $\sigma_{f_2}$ over $W^2$ is Low's formula:

$$
\int\sigma_{f_2}\thinspace dW^2 = \frac{8\pi^2(2J + 1)\Gamma_{\gamma\gamma}B_{+-}}{M}.
$$

At its peak, $W = M$, $\sigma_{f_2}$ is $8\pi(2J + 1)\Gamma_{\gamma\gamma}B_{+-}/(M^2\Gamma)$, which is 236 nb. The functions `pion_coef`, `f2_term` and `f2_width` in [pions.mojo](../../../src/am3_mojo/physics/gamma_gamma/pions.mojo) hold the model. Their parameters are:

| Parameter | Value | Source |
|---|---|---|
| $M$ | 1.2754 GeV | PDG 2026: 1275.4 ± 0.8 MeV, our average |
| $\Gamma$ | 0.1866 GeV | PDG 2026: 186.6 MeV, our fit |
| $\Gamma_{\gamma\gamma}$ | 2.6 keV | PDG 2026: 2.6 ± 0.5 keV, our fit |
| $B_{\pi\pi}$ | 0.843 | PDG 2026: 84.3 %, our fit |
| $R$ | 1 fm | Kłusek-Gawenda & Szczurek 2013 |
| $s_0$ | 1.3 GeV² | the fit below |

The values of [PDG 2026](https://pdg.lbl.gov/2026/listings/rpp2026-list-f2-1270.pdf) come from its fit of the $f_2(1270)$, which adds the measured widths and branching fractions. The width of that fit is $186.6^{+2.8}_ {-2.2}$ MeV. The listing also gives the mean of the measured widths, $185.8^{+2.8}_ {-2.1}$ MeV. The ratio of $\pi^+\pi^-$ to $\pi\pi$ is 2/3, as the $f_2$ has isospin zero.

### Fit to the data

The data are the cross sections of $\gamma\gamma \to \pi^+\pi^-$ at $\vert\cos\theta\vert \lt 0.6$, measured at $\mathrm e^+\mathrm e^-$ colliders. Their HEPData records give them in bins of $W$:

| Data set | Record | $W$ from (GeV) | to (GeV) | Points | Data (nb GeV) | Model (nb GeV) | $\chi^2$ |
|---|---|---|---|---|---|---|---|
| Boyer et al. 1990 (Mark II) | ins304882, Table 1 | 0.355 | 1.59 | 92 | 133.7 | 145.0 | 599 |
| Behrend et al. 1992 (CELLO) | ins345437, Table 1 | 0.7625 | 1.95 | 35 | 101.5 | 89.9 | 139 |
| Mori et al. 2007 (Belle) | ins749358, Table 1 | 0.8025 | 1.4975 | 140 | 93.9 | 80.6 | 372 |
| Nakazawa et al. 2005 (Belle) | ins667712, Table 1 | 2.45 | 4.05 | 17 | 0.44 | 0.35 | 47 |
| Heister et al. 2003 (ALEPH) | ins626022, Table 3 | 2.125 | 5.25 | 8 | 1.11 | 0.83 | 2 |

The columns Data and Model give the integrals of the cross section over $W$ on the points of each set. For the model, they hold the share of the cross section at $\vert\cos\theta\vert \lt 0.6$: the integral of $A_\pi$ from $-0.6{v}$ to $0.6{v}$, and 0.884 of $\sigma_{f_2}$.

The fit varies only $s_0$, and $\chi^2$ is 1159 for the 292 points. The best $s_0$ is 1.305 GeV², and $s_0 = 1.3$ GeV² raises $\chi^2$ by less than 0.1.

The model misses the narrow peak of the data at the $f_2$. The three sets that cover it peak at 247, 275 and 308 nb (Mark II, CELLO and Mori et al.). The model peaks at 234 nb, at $W$ = 1.264 GeV. In each of the three sets, the data lie above the model between 1.0 and 1.2 GeV, and below it between 1.35 and 1.6 GeV.

Below 2 GeV, the integrals of the data are 0.92 to 1.17 times those of the model. Above 2 GeV, they are 1.25 and 1.33 times. The model has no $f_0(980)$, whose clear signal Mori et al. observed in their data.

The data cover $\vert\cos\theta\vert \lt 0.6$. Beyond, the model takes its own angular distributions. Between 3.0 and 4.1 GeV, Nakazawa et al. (2005) measured a distribution close to $\sin^{-4}\theta$. Below 3.0 GeV, it is steeper still. Above 2.4 GeV, the Born term varies by less than 2 % over $\vert\cos\theta\vert \lt 0.6$.

Above 5.25 GeV, there are no data in the fit. The model falls as $W^{-6}$. Between 3.0 and 4.1 GeV, Nakazawa et al. fitted $W^{-7.9}$ to their data, with an error of 1.6 in the power.

## Neutral pion pairs

In this section, $\mu = m_{\pi^0}/m_e$ is the mass of the neutral pion in units of the electron mass. The velocity of each $\pi^0$ in the cm frame is $v$, and $u = v\cos\theta$, as for the charged pions.

### The resonance alone

The $\pi^0$ has no charge. So photons do not couple to point-like $\pi^0$, and $\gamma\gamma \to \pi^0\pi^0$ has no Born term. The model is the $f_2(1270)$ alone. It has the parameters of the charged pions ([The model](#the-model)) and no free parameter:

$$
\frac{d\sigma_{00}}{du} = \frac{15}{16}\thinspace\sigma_{00}\frac{(v^2 - u^2)^2}{v^5},\qquad \sigma_{00} = \frac{8\pi(2J + 1)\Gamma_{\gamma\gamma}B_{00}\Gamma_0(W)M^2}{W^2\left[(W^2 - M^2)^2 + M^2\Gamma_0(W)^2\right]},\qquad B_{00} = \frac{1}{3}B_{\pi\pi}.
$$

Here $\sigma_{00}$ is the cross section of $\gamma\gamma \to \pi^0\pi^0$, and $B_{00}$ is the share of the decays of the $f_2$ into $\pi^0\pi^0$. The $f_2$ has isospin zero, so $\pi^0\pi^0$ is 1/3 of its decays into two pions, and $B_{+-} + B_{00} = B_{\pi\pi}$. The width $\Gamma_0(W)$ is $\Gamma(W)$ of the charged pions with the mass of the $\pi^0$ in $p$ and $p_R$. At $W = M$, $\Gamma_0$ is $\Gamma$, and $\sigma_{00}$ is $8\pi(2J + 1)\Gamma_{\gamma\gamma}B_{00}/(M^2\Gamma)$, which is 118 nb. This is half of the peak of $\sigma_{f_2}$.

The two $\pi^0$ of a pair are identical particles. The distribution above is that of one $\pi^0$ of each pair, so its integral over $u$ from $-v$ to $v$ is $\sigma_{00}$. The other $\pi^0$ of the pair has $-u$, and the distribution is even in $u$. So the collisions make the $\pi^0$ with twice this distribution:

$$
\frac{d\sigma_{\pi^0}}{du} = 2\thinspace\frac{d\sigma_{00}}{du},\qquad \int_{-v}^{v}\frac{d\sigma_{\pi^0}}{du}\thinspace du = 2\sigma_{00}.
$$

Here $d\sigma_{\pi^0}/du$ is the number of $\pi^0$ per unit of $u$, per unit of the flux of the photons. The photon loss takes $\sigma_{00}$, and the source of the $\pi^0$ takes $d\sigma_{\pi^0}/du$. The functions `neutral_pion_coef`, `f2_term` and `f2_width` in [pions.mojo](../../../src/am3_mojo/physics/gamma_gamma/pions.mojo) hold the model.

The model leaves out everything but the $f_2$: the S wave of the low energies, the $f_0(980)$, the resonances above 1.5 GeV and the continuum of the high energies.

### Comparison with the data

The data are the cross sections of $\gamma\gamma \to \pi^0\pi^0$ at $\vert\cos\theta\vert \lt 0.8$, measured by Crystal Ball (Marsiske et al. 1990) and by Belle (Uehara et al. 2009). The page does not take them from their HEPData records. It reads them from the right panel of Fig. 9 of [Kłusek-Gawenda & Szczurek](https://arxiv.org/abs/1302.4204), which draws the points of both measurements:

| Data set | $W$ from (GeV) | to (GeV) | Points | Peak (nb) | Data (nb GeV) | Model (nb GeV) |
|---|---|---|---|---|---|---|
| Marsiske et al. 1990 (Crystal Ball) | 0.275 | 1.925 | 32 | 134 | 50.1 | 33.1 |
| Uehara et al. 2009 (Belle) | 0.73 | 4.05 | 83 | 153 | 43.9 | 32.0 |

The column Peak gives the largest cross section of each set. The columns Data and Model give the integrals of the cross section over $W$ on its points. The model takes the share of $\sigma_{00}$ at $\vert\cos\theta\vert \lt 0.8$, which is 0.983. Nothing is fitted.

The model is too low. It peaks at 117 nb, at $W$ = 1.266 GeV. Between 1.0 and 1.5 GeV, the two sets integrate to 1.29 and 1.27 times the model (Crystal Ball and Belle). Between 0.7 and 1.0 GeV, the factors are 1.20 and 1.04. Below 0.7 GeV, the Crystal Ball set integrates to 3.5 times the model: there, the data hold the S wave, which the model leaves out. Between 1.5 and 2.0 GeV, the factors are 5.3 and 3.1. Above 2.0 GeV, the Belle set integrates to 7.6 times the model.

The photon loss takes the integral of $s\sigma$ over $s$ ([Photon loss](#photon-loss)), which is $2\int W^3\sigma\thinspace dW$. On the points of each set, the data give 1.77 times this integral of the model. So for photons far above the threshold, the model gives a little more than half of the rate that these data give.

The data cover $\vert\cos\theta\vert \lt 0.8$. Beyond, the model takes its own angular distribution, $\sin^4\theta$. Above 4.05 GeV, there are no data in the comparison.

## Photon loss

The derivation below holds for both pairs. In this section, $\mu$ is the mass of the muon or of the pion in units of $m_e$. For the muons, the rate takes the closed form of AM³'s kernel.

### Rate in an isotropic photon field

A photon of energy $e_1$ meets a photon of energy $e_2$ at the angle of cosine $c$ between their directions. In this subsection, $c$ is this cosine, not the speed of light. Their cm frame has $s = 2e_1e_2(1 - c)$. Per unit density of the photons $e_2$, they collide at the rate $(1 - c)\thinspace\sigma(s)$, in units of the speed of light. Over the isotropic directions of the photons $e_2$, the mean of this rate is:

$$
\frac{1}{2}\int_{-1}^{1}(1 - c)\thinspace\sigma(2e_1e_2(1 - c))\thinspace dc = \frac{\Psi(4e_1e_2)}{8e_1^2e_2^2},\qquad \Psi(U) = \int_{4\mu^2}^{U}s\thinspace\sigma(s)\thinspace ds.
$$

Here $\Psi$ is the integral of the cross section, weighted with $s$, up to the limit $U$. Below the threshold $s = 4\mu^2$, the cross section is zero. Photons $e_1$ are thus lost at the rate:

$$
\alpha(e_1) = \int d\ln e_2\thinspace n(e_2)\thinspace\frac{\Psi(4e_1e_2)}{8e_1^2e_2^2}.
$$

Here $n(e_2)$ is the density of the photons per unit $\ln e_2$, in the code's units. The rate $\alpha(e_1)$ is not the fine-structure constant.

### AM³'s rate for electron pairs

The AM³ paper ([Klinger et al.](https://arxiv.org/abs/2312.13371)) gives the loss of the photons of energy $\varepsilon_2$ on the photons of energy $\varepsilon_1$. Both energies are in units of $m_ec^2$. It writes this loss with a kernel $R_{\gamma,\mathrm{pair}}$, which holds a function $\bar\varphi$ given below:

$$
R_{\gamma,\mathrm{pair}}(\varepsilon_2, \varepsilon_1) = \frac{3}{8}\thinspace\frac{\sigma_Tc}{\varepsilon_2^2\varepsilon_1^2}\thinspace\bar\varphi(z, y),\qquad y = \varepsilon_2\varepsilon_1 - 1,\qquad z = \frac{\sqrt{y + 1} + \sqrt{y}}{\sqrt{y + 1} - \sqrt{y}}.
$$

The paper calls $y$ and $z$ $v$ and $u$. The page renames them, as it uses $v$ and $u$ for the muons. The function $\bar\varphi$ is:

$$
\bar\varphi(z, y) = \left[2y + (1 + y)^{-1}\right]\ln z - \ln^2z - \frac{2(2y + 1)y^{1/2}}{(y + 1)^{1/2}} + 4\ln z\thinspace\ln(1 + z) + 4D(z).
$$

Here $\mathrm{Li}_ 2$ is the dilogarithm, and $D(z) = -\mathrm{Li}_ 2(-1) + \mathrm{Li}_ 2(-z)$. The paper adds $\pi^2/3$ to $4{D}(z)$, which is a misprint ([Misprints of the AM³ paper](../../reference/README.md#misprints-of-the-am-paper)). The printed $\bar\varphi$ is $\pi^2/3$ at the threshold $y = 0$, where the rate is zero. AM³'s code has the correct form.

The cross section scales with the mass. For the muon, $\sigma$ at $s$ equals $\sigma$ of the electron at $s/\mu^2$, divided by $\mu^2$. So the rate of the page is AM³'s kernel at $\mu = 1$. For muons, it is:

$$
\frac{\Psi(4e_1e_2)}{8e_1^2e_2^2} = \frac{3\mu^2}{8e_1^2e_2^2}\thinspace\bar\varphi(z, y),\qquad y = \frac{e_1e_2}{\mu^2} - 1.
$$

## Energies of the products

Take two photons $e_1 \ge e_2$ that move in opposite directions. Their cm frame then moves along the photon $e_1$, with the velocity $\left(e_1 - e_2\right)/(e_1 + e_2)$. In the cm frame, let $\theta$ be the angle between the muon and the photon $e_1$. The muon then has the energy:

$$
E = \frac{e_1 + e_2}{2} + \frac{e_1 - e_2}{2}\thinspace u,\qquad x = \frac{1 + u}{2}.
$$

For $e_2 \ll e_1$, the muon takes the share $x$ of the energy $e_1 + e_2$. The code takes this share for every pair of photons. So the two muons take $x$ and $1 - {x}$ of the energy of both photons, also for $e_1 \approx e_2$. For photons of similar energies, the spread of the muons in energy is thus too wide, but their number and energy are right. The pions take their shares in the same way ([The pions](#the-pions)).

## On the grid

The photon grid has the step $\Delta$ in $\ln e$. Its bin $j$ has the energy $e_j$ and the photon density $n_j$. The muons and the pions go to the hadron grid, which has the same step and starts at 1 GeV.

### The photon loss

The code integrates the distribution of the muons over $u$ and $s$. Write $\tau = (\ln(s/4\mu^2))^{1/2}$, which is $T$ at $s = U$. Then $d\ln s = 2\tau\thinspace d\tau$ and $v = (1 - e^{-\tau^2})^{1/2}$. In $e^{-\tau^2}$ and in the exponentials below, $e$ is the base of the natural logarithm, not an energy. So:

$$
\Psi(U) = \int_0^{T}2\tau\thinspace d\tau\int_{-v}^{v}s^2\frac{d\sigma}{du}\thinspace du,\qquad \tau = \left(\ln\frac{s}{4\mu^2}\right)^{1/2}.
$$

Near the threshold, $v$ grows as $\tau$, so the integrand is smooth in $\tau$. Each interval of $\tau$ takes an 8-point Gauss-Legendre rule (the function `gg_init_work` in [gamma_gamma.mojo](../../../src/am3_mojo/physics/gamma_gamma/gamma_gamma.mojo)). For two photons of the bins $i$ and $j$, $e_i e_j$ depends only on the index $m = i + j$. The kernel is thus a Hankel matrix, as AM³'s kernel of $\gamma\gamma \to \mathrm e^+\mathrm e^-$:

$$
t_m = \frac{\Psi(U_m)}{8E_m^2},\qquad \alpha_i = \Delta\sum_jt_{i+j}n_j,\qquad E_m = e_ie_j,\qquad U_m = 4E_m.
$$

Here $t_m$ is the kernel, and $\alpha_i$ is the loss rate of the photons of bin $i$. The product of the two photon energies is $E_m$, and $U_m$ is the limit $U$ of $\Psi$ for it. The method `GGChannel.build_kernels` in [gamma_gamma.mojo](../../../src/am3_mojo/physics/gamma_gamma/gamma_gamma.mojo) computes $t_m$, and the method `GGChannel.photon_loss` computes $\alpha_i$. The unit tests compare $t_m$ with the integral of the cross section over $s$.

### Tables

For each $m$, the code collects the shares of one muon on the points $x_k = e^{-k\Delta}$, with $k \ge 0$. A muon of share $x$ goes to the two points around it, with the weights $\Lambda_k(x)$ (the function `_add_shares` in [common.mojo](../../../src/am3_mojo/physics/gamma_gamma/common.mojo)). These are linear in $x$ between two points. So $\sum_k\Lambda_k = 1$ and $\sum_kx_k\Lambda_k = x$. The table holds:

$$
H_m(k) = \frac{1}{8E_m^2}\int_{4\mu^2}^{U_m}\frac{ds}{s}\int_{-v}^{v}s^2\frac{d\sigma}{du}\thinspace\Lambda_k\left(\frac{1 + u}{2}\right)du.
$$

So the table keeps the number and the energy of the muons: $\sum_kH_m(k) = t_m$, and $\sum_kx_kH_m(k) = t_m/2$ as $A$ is even. Write $\bar x = 1 - x$. The integrals over $u$ between two points are analytic (the function `_g01` in [common.mojo](../../../src/am3_mojo/physics/gamma_gamma/common.mojo)):

$$
\int\frac{du}{1 - u^2} = \frac{1}{2}\ln\frac{x}{\bar x},\qquad \int\frac{du}{(1 - u^2)^2} = \frac{1}{8}\left(-\frac{1}{x} + \frac{1}{\bar x} + 2\ln\frac{x}{\bar x}\right).
$$

With the factor $x$, they are:

$$
\int\frac{x\thinspace du}{1 - u^2} = -\frac{1}{2}\ln\bar x,\qquad \int\frac{x\thinspace du}{(1 - u^2)^2} = \frac{1}{8}\left(\ln\frac{x}{\bar x} + \frac{1}{\bar x}\right).
$$

### Sources

The collision of the photons $i \ge j$ counts once, and half of it for $i = j$. It makes one $\mu^+$ and one $\mu^-$. Per unit time and volume, each charge gets these muons:

$$
Q_{ij}(k) = \Delta^2c_{ij}\thinspace n_in_j\thinspace H_{i+j}(k),\qquad c_{ij} = 1 - \frac{1}{2}\delta_{ij}.
$$

The factor $c_{ij}$ counts each collision once. Here $\delta_{ij}$ is 1 for $i = j$ and 0 otherwise. These muons have the energy $x_k(e_i + e_j)$. With $d = i - j$, this energy is $e_i(1 + e^{-d\Delta})x_k$. The hadron grid has the points $e^{p\Delta}$ GeV, with $p$ an integer. On this grid, the energy $e_i(1 + e^{-d\Delta})$ lies at $\varphi_d$ plus the index of $e_i$:

$$
\varphi_d = \frac{1}{\Delta}\ln\frac{m_ec^2(1 + e^{-d\Delta})}{1\thinspace\mathrm{GeV}},\qquad a_d = \lfloor\varphi_d\rfloor,\qquad w_d = \frac{e^{\Delta\varphi_d}e^{-\Delta a_d} - 1}{e^\Delta - 1}.
$$

Here $\lfloor\thinspace\rfloor$ rounds down to an integer. The point $a_d$ (plus the index of $e_i$, minus $k$) takes $1 - w_d$ of the muons, and the point above takes $w_d$. These weights keep their number and their energy (the method `GGPairs.set_grid` in [pairs.mojo](../../../src/am3_mojo/physics/gamma_gamma/pairs.mojo)).

The method `GGChannel.products` in [gamma_gamma.mojo](../../../src/am3_mojo/physics/gamma_gamma/gamma_gamma.mojo) adds up the sources. The docstrings of this file and of [pairs.mojo](../../../src/am3_mojo/physics/gamma_gamma/pairs.mojo) describe how it takes the sum over $i$, $j$ and $k$. The unit tests compare the sources with the direct sum. The sum over $k$ divided by $\Delta$ is the source per unit $\ln E$. The hadron grid starts at 1 GeV, and the muons below it are lost. Near the threshold, a muon pair from two photons of similar energies has about $2m_\mu c^2$, which is below the grid.

The muons join AM³'s muons from pion decays, with the same cooling and decay. Their decays feed the neutrinos. They also feed the $\mathrm e^\pm$, which join those of $\gamma\gamma \to \mathrm e^+\mathrm e^-$. The photon loss joins that of $\gamma\gamma \to \mathrm e^+\mathrm e^-$.

### The pions

The code makes the pions as the muons ([Tables](#tables) and [Sources](#sources)), with the model's distribution in $u$. The function `pion_coef` in [pions.mojo](../../../src/am3_mojo/physics/gamma_gamma/pions.mojo) gives it in the form of the struct `GGCoef` in [common.mojo](../../../src/am3_mojo/physics/gamma_gamma/common.mojo). The $f_2$ is narrow on the grid. So the Gauss-Legendre rule over $\tau$ also takes breaks around its peak (the docstring of [gamma_gamma.mojo](../../../src/am3_mojo/physics/gamma_gamma/gamma_gamma.mojo), Tables). The unit tests compare $t_m$ with the integral of the model's cross section over $s$, and $H_m(k)$ with its distribution in $u$.

The pions join AM³'s pions, with the same cooling and decay. Their decays feed the muons and the neutrinos. The photon loss joins that of the muon pairs. Pions below 1 GeV are lost, as are the muons.

### The neutral pions

The code makes the tables of the $\pi^0$ as those of the charged pions, with the distribution $d\sigma_{00}/du$ ([The resonance alone](#the-resonance-alone)). The function `neutral_pion_coef` in [pions.mojo](../../../src/am3_mojo/physics/gamma_gamma/pions.mojo) gives it in the form of the struct `GGCoef`. The unit tests compare $t_m$ with the integral of $\sigma_{00}$ over $s$, and $H_m(k)$ with the distribution in $u$.

A table $H_m(k)$ holds one $\pi^0$ per collision. So the source of the $\pi^0$ is twice the source that the tables give. The method `SimulationManager.Pass_Coeff_PI` in [manager.mojo](../../../src/am3_mojo/simulation/manager.mojo) adds it to the $\pi^0$ of the other processes.

AM³ does not evolve the $\pi^0$: they decay at once. Their photons join the photons of the $\pi^0$ decays, as a component of their own next to those of the photo-hadronic and the pp origin. The pairs of their Dalitz decays ([Dalitz decay](../pion_dalitz/README.md)) join the $\mathrm e^\pm$ of $\gamma\gamma \to \mathrm e^+\mathrm e^-$, as do the $\mathrm e^\pm$ of the muon decays. The photon loss joins that of the muon pairs. $\pi^0$ below 1 GeV are lost.

### In a time step

The switches `AM3.set_process_muon_pair_production`, `AM3.set_process_pion_pair_production` and `AM3.set_process_neutral_pion_pair_production` in [am3class.mojo](../../../src/am3_mojo/api/am3class.mojo) turn the three processes on. The processes act only with the hadronic processes on (the switch `AM3.set_process_hadronic`). The hadronic processes evolve the muons and the charged pions and compute the decays of the $\pi^0$. The method `SimulationManager.init_kernels` in [manager.mojo](../../../src/am3_mojo/simulation/manager.mojo) builds the tables of the three processes with the method `GammaGamma.initialize_kernels` in [gamma_gamma.mojo](../../../src/am3_mojo/physics/gamma_gamma/gamma_gamma.mojo). If a process is switched on after `SimulationManager.init_kernels`, it stays inactive. The methods `SimulationManager.muons_gg_active`, `SimulationManager.pions_gg_active` and `SimulationManager.neutral_pions_gg_active` apply these conditions.

In each time step, the method `SimulationManager.Calc_GG` computes the photon loss and the sources (see `GammaGamma.Calc_GG`). The methods `SimulationManager.Pass_Coeff_Phot`, `SimulationManager.Calc_Coeff_MU` and `SimulationManager.Pass_Coeff_PI` then add them to the kinetic equations of the photons, the muons and the pions. The photon loss is in AM³'s code units, and the sources are in cm and s (`RATE_SSC` in `GGChannel.products`).
