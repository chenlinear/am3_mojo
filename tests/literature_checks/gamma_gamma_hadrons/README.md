# Hadrons from photon–photon collisions

Two photons of high energy can turn into hadrons, the particles that feel the strong force. Near the threshold, the hadrons are one pair of pions, which has its own page ([Muon and pion pairs](../gamma_gamma/README.md)). Above a few GeV, a collision makes many hadrons at once, $\gamma\gamma \to$ hadrons.

The cross section of this page is the fit of the Particle Data Group to the data ([PDG 2016](https://doi.org/10.1088/1674-1137/40/10/100001)). The spectrum of the pions comes from the pions that [Boyarski et al. (1976)](https://doi.org/10.1103/PhysRevD.14.1733) measured for photons on protons. From these sources, the page derives the loss of the photons and the source of the pions. It also names the struct and the functions of the Mojo code that use each result. The module [gamma_gamma_hadrons.py](gamma_gamma_hadrons.py) checks every step: `.venv/bin/python tests/literature_checks/common/run.py gamma_gamma_hadrons`.

## Cross section

### The fit of the PDG

Let $\sqrt s$ be the total energy of the two photons in their center-of-momentum (cm) frame. At high energies, a photon can act as a hadron, such as the $\rho^0$ meson. The [PDG](https://doi.org/10.1088/1674-1137/40/10/100001) fits the total cross sections of many collisions of hadrons and photons with one formula (Sec. 51, pp. 8 and 9, the model HPR1R2). For the total cross section $\sigma_{\gamma\gamma}$ of two photons, the formula is:

$$
\sigma_{\gamma\gamma}(s) = \delta^2\left[H\ln^2\frac{s}{s_M} + P\right] + R_1\left(\frac{s}{s_M}\right)^{-\eta_1},\qquad s_M = (2m_\rho + M)^2.
$$

The bracket holds what remains of the cross section of two protons at high energies: a constant $P$ and a term of the size $H$ that grows with $s$. Each photon brings one factor $\delta$, which takes the bracket from protons to photons. The last term, with the size $R_1$ and the power $\eta_1$, falls with $s$. The scale $s_M$ holds the mass of the $\rho(770)$, $m_\rho$ = 0.77526 GeV ([PDG 2026](https://pdg.lbl.gov/2026/)), and a mass $M$. This mass also sets $H = \pi(\hbar c)^2/M^2$, where $\hbar$ is the reduced Planck constant and $c$ is the speed of light. The parameters are:

| Parameter | Value |
|---|---|
| $M$ | 2.1206 ± 0.0094 GeV |
| $H$ | 0.2720 ± 0.0024 mb |
| $\eta_1$ | 0.4473 ± 0.0077 |
| $\delta$ | $(3.063 \pm 0.014) \times 10^{-3}$ |
| $P$ | 34.41 ± 0.13 mb |
| $R_1$ | $(-4 \pm 17) \times 10^{-6}$ mb |

Where the review goes from protons to photons, it prints $\pi H$ in place of $H$. This is a misprint, because $H$ already holds the factor $\pi$. The function `hadron_sigma` in [hadrons.mojo](../../../src/am3_mojo/physics/gamma_gamma/hadrons.mojo) evaluates $\sigma_{\gamma\gamma}$. It is 322 nb at $\sqrt s$ = 1.5 GeV and 318 nb at 3 GeV. At higher energies it grows, to 331 nb at 10 GeV and 434 nb at 100 GeV.

### Comparison with the data

The PDG lists 52 measured cross sections ([data file](https://pdg.lbl.gov/2026/hadronic-xsections/rpp2022-gammagamma_hadrons.dat)), from $\sqrt s$ = 1.5 GeV to 159 GeV. The fit uses the data from 5 GeV on. The table compares the two energy ranges with the fit:

| $\sqrt s$ [GeV] | Points | Mean of data/fit | $\chi^2$ |
|---|---|---|---|
| 1.5 to 4.5 | 14 | 1.12 ± 0.05 | 31.6 |
| 5 to 159 | 38 | 0.98 ± 0.02 | 30.0 |

The code takes the fit from $\sqrt s$ = 1.5 GeV on, where the data start. Below 5 GeV, it is thus about 12 % lower than the mean of the data, whose points scatter by more than their errors.

A part of these collisions makes just one pair of pions. The code has these pairs already, from the models of the page [Muon and pion pairs](../gamma_gamma/README.md#pion-pairs). The cross sections of $\pi^+\pi^-$ and $\pi^0\pi^0$ add up to 51 nb at 1.5 GeV, 4.9 nb at 2 GeV and 0.4 nb at 3 GeV. In the loss of the photons, the cross section has the weight $s$ ([Loss of the photons](#loss-of-the-photons)). Integrated from 1.5 GeV to 3 GeV with this weight, the pairs are 1 % of the hadrons. So the code does not subtract them.

## Pions of a photon

### The measured spectrum

[Boyarski et al.](https://doi.org/10.1103/PhysRevD.14.1733) sent photons of 18 GeV onto hydrogen and measured the particles that continue in the direction of the photon. Let $E$ and $p$ be the energy and the momentum of such a particle. Its mass is $m$, and its momentum across the direction of the photon is $p_\perp$. From here on, $c = 1$. With the transverse mass $\mu = (p_\perp^2 + m^2)^{1/2}$, the paper fits the invariant cross section, which is the same in all frames (its Table X):

$$
E\frac{d^3\sigma}{dp^3} = 1000\sum_{n=1}^{4}\left(A_n + B_ne^{-(C_np_\perp)^2}\right)(1 - x')^ne^{-D\mu}.
$$

The variable $x' = p_\parallel^\ast/p_{\max}^\ast$ is the momentum along the photon in the cm frame, in units of the largest one that $p_\perp$ allows. For this largest momentum, the paper takes a final state of three particles with the smallest possible masses (p. 38). For the $\pi^+$, the reaction is $\gamma\mathrm p \to \pi^+\pi^0\mathrm n$. The fits for the pions have the coefficients $A_n$ and $B_n$ in μb/GeV² and $C_n$ and $D$ in GeV⁻¹:

| $n$ | $A_n(\pi^+)$ | $B_n(\pi^+)$ | $C_n(\pi^+)$ | $A_n(\pi^-)$ | $B_n(\pi^-)$ | $C_n(\pi^-)$ |
|---|---|---|---|---|---|---|
| 1 | 5.423 | −5.007 | 1.276 | 1.154 | −0.319 | 1.395 |
| 2 | −8.576 | 12.207 | 1.766 | −0.531 | 1.906 | 2.775 |
| 3 | 8.593 | −20.98 | 2.299 | 0.899 | −8.877 | 2.796 |
| 4 | −3.962 | 13.67 | 2.450 | −0.992 | 7.709 | 2.580 |

The exponent has $D$ = 7.139 GeV⁻¹ for the $\pi^+$ and 6.597 GeV⁻¹ for the $\pi^-$. Up to $p_\perp$ = 1 GeV, the fit of the $\pi^+$ gives each of the measured cross sections within 17 %. The fit of the $\pi^-$ gives them within 14 %. On average, both fits are within 1 % of the data.

### From the proton to a second photon

The paper states a common prediction of several models: in the direction of the photon, the spectra do not depend on the target (p. 3). So a second photon can take the place of the proton. The pions per collision are the invariant cross section divided by the total cross section $\sigma$. Write $N$ for the number of pions of one charge per collision. The rapidity $y$ gives the energy $E^\ast = \mu\cosh y$ and the momentum $p_\parallel^\ast = \mu\sinh y$ in the cm frame. Then $dp_\parallel^\ast/E^\ast = dy$, so:

$$
\frac{dN}{dy\thinspace d^2p_\perp} = \frac{1}{\sigma}E\frac{d^3\sigma}{dp^3}.
$$

The two photons are alike, so each of them makes the same pions in its own direction. Charge conjugation turns a $\pi^+$ into a $\pi^-$, but it leaves the two photons as they are. So both charges have the same spectrum. On a proton, the two spectra differ through terms that change their sign under charge conjugation (p. 44). These terms drop out of the mean of the two fits. The code takes this mean for each charge, and also for the $\pi^0$.

The lightest final state of three hadrons is now $\pi^+\pi^-\pi^0$. Let $m_\pi$ and $m_{\pi^0}$ be the masses of the charged and of the neutral pion. If the two other pions move together, with the mass $m_\pi + m_{\pi^0}$, a charged pion has the largest momentum. This momentum is:

$$
p_{\max}^\ast = \left[\frac{\left(s + m_\pi^2 - (m_\pi + m_{\pi^0})^2\right)^2}{4s} - \mu^2\right]^{1/2}.
$$

The code takes the same function of $x^\prime$ and $p_\perp$ at all energies. This is Feynman scaling. The paper finds it to be a poor approximation at large $p_\perp$ (p. 17), but fewer than 3 % of the pions have $p_\perp$ above 0.8 GeV. The struct `PionFit` in [hadrons.mojo](../../../src/am3_mojo/physics/gamma_gamma/hadrons.mojo) evaluates the mean of the two fits, and the function `pion_p_max` evaluates $p_{\max}^\ast$.

### Energy of a pion

Let $k_1$ and $k_2$ be the four-momenta of the two photons, with $(k_1 + k_2)^2 = s$. The four-momentum $p$ of a pion has a share $z_1$ of the first and a share $z_2$ of the second:

$$
p = z_1k_1 + z_2k_2 + p_\perp,\qquad z_1z_2 = \frac{\mu^2}{s}.
$$

Here $p_\perp$ is the part of the four-momentum at right angles to $k_1$ and $k_2$. The second relation follows from $p^2 = m_\pi^2$. The four-momentum is conserved, so the shares $z_1$ of all hadrons of a collision add up to 1, and so do the shares $z_2$. In the cm frame, $E^\ast + p_\parallel^\ast = \mu e^y$ and $E^\ast - p_\parallel^\ast = \mu e^{-y}$, so the shares are:

$$
z_1 = \frac{\mu}{\sqrt s}e^{y},\qquad z_2 = \frac{\mu}{\sqrt s}e^{-y}.
$$

In the frame of the source, the photons have the energies $e_1$ and $e_2$. All directions of $p_\perp$ around the axis of the collision are equally likely, so $p_\perp$ adds no energy on average. The mean energy of the pions with the shares $z_1$ and $z_2$ is then:

$$
E = z_1e_1 + z_2e_2,\qquad z_1e_1\cdot z_2e_2 = \mu^2\frac{e_1e_2}{s}.
$$

For photons that meet head-on, $s = 4e_1e_2$, and the product of the two terms is $\mu^2/4$. Over all directions of the photons, weighted with their rate at a constant cross section, its mean is $\mu^2/2$. The mean of $\mu^2$ is 0.15 GeV² at $\sqrt s$ = 5 GeV and above. So for a pion of 1 GeV, the smaller of the two terms is about 0.08 GeV. At higher energies, it falls as $1/{E}$.

The code thus takes the larger term alone, $E = ze$. Here $e$ is the energy of one photon, and $z$ is the share of this photon.

### Spectrum of the shares

At a constant $\mu$, the shares have $dy = dz/z$. With $d^2p_\perp = 2\pi\mu\thinspace d\mu$, the number of pions with the share $z$ of a photon follows:

$$
z\frac{dN}{dz} = \frac{2\pi}{\sigma}\int\mu\thinspace d\mu\thinspace F(\vert x'\vert, \mu),\qquad x' = \frac{\mu}{p_{\max}^\ast}\sinh\left(\ln\frac{z\sqrt s}{\mu}\right).
$$

Here $F$ is the mean of the two fits. For $x' \gt 0$, the pion moves in the direction of the photon. For $x' \lt 0$, it moves in the direction of the other photon, which makes the same pions.

The code makes no hadrons but pions. It gives them all the energy of the photons, as AM³ does in pp collisions:

$$
3\int_0^1z\frac{dN}{dz}\thinspace dz = 1.
$$

This condition takes the place of the factor $1/\sigma$. For photons of 18.3 GeV on protons, the PDG lists $\sigma$ = 116.9 μb ([data file](https://pdg.lbl.gov/2026/hadronic-xsections/rpp2022-gammap_total.dat)). With this $\sigma$, the left side is 0.99 at $\sqrt s$ = 6 GeV, which is close to the 5.9 GeV of the measurement. It is 1.00 from 10 GeV on. At lower energies, it is smaller: 0.95 at 3 GeV, 0.87 at 2 GeV and 0.75 at 1.5 GeV.

The paper also fits the kaons, the protons and the antiprotons. In the direction of the photon, the pions then have 86 % of the energy of the hadrons, the kaons 9 % and the baryons 5 %. The code gives this energy to the pions. At 5.9 GeV, the fits of all hadrons together hold 13 % more energy than the photons. So the spectrum is uncertain by about this amount.

The number of pions is:

| $\sqrt s$ [GeV] | 1.5 | 2 | 3 | 6 | 10 | 30 | 100 |
|---|---|---|---|---|---|---|---|
| Charged pions per collision | 2.7 | 3.2 | 4.0 | 5.7 | 7.2 | 10.9 | 15.2 |

The function `pion_spectrum` in [hadrons.mojo](../../../src/am3_mojo/physics/gamma_gamma/hadrons.mojo) computes the spectrum with this condition.

## Loss of the photons

From here on, the photon energies are in units of $m_ec^2$, and $s$ is in units of $m_e^2c^4$, with $m_e$ the electron mass. The rate in an isotropic photon field is that of the page on pairs ([Rate in an isotropic photon field](../gamma_gamma/README.md#rate-in-an-isotropic-photon-field)). With $\sigma_{\gamma\gamma}$, photons of the energy $e_1$ are lost at the rate (here with the speed of light $c$):

$$
\alpha(e_1) = c\int d\ln e_2\thinspace\frac{n_\gamma(e_2)}{8e_1^2e_2^2}\int_{s_0}^{4e_1e_2}s\thinspace\sigma_{\gamma\gamma}(s)\thinspace ds.
$$

Here $n_\gamma(e_2)$ is the density of the photons per unit $\ln e_2$, and $s_0$ is the value of $s$ at 1.5 GeV.

## Source of the pions

The spectrum $dN/d{z}$ changes with $s$, mostly for the slow pions. The code computes it at ten energies $\sqrt{s_t}$, the nodes. The first one is 1.5 GeV, and each one is 1.6 times the one before, up to 103 GeV. Write $dN_t/d{z}$ for the spectrum at the node $t$. Between two nodes, the code takes the spectrum linear in $\ln s$:

$$
\frac{dN}{dz} = \sum_tw_t(s)\thinspace\frac{dN_t}{dz},\qquad w_{t + 1}(s) = 1 - w_t(s) = \frac{\ln(s/s_t)}{\ln(s_{t + 1}/s_t)}.
$$

The weights $w_t$ add up to 1, so the spectrum keeps the energy of the photons. It has at most 1.3 % too many pions, and $z\thinspace dN/dz$ is wrong by at most 4 % of its maximum. Above the last node, the code keeps the spectrum of this node. There, $dN/d{z}$ changes by less than 2 % for $z \gt 10^{-3}$.

Let $\alpha_t(e)$ be the rate $\alpha(e)$ with the weight $w_t(s)$ inside the integral over $s$. A lost photon $e$ makes pions of the energies $E = ze$. So the source of the pions of each charge, per unit energy, volume and time, is:

$$
Q(E) = \sum_t\int d\ln e\thinspace\frac{n_\gamma(e)}{e}\thinspace\alpha_t(e)\thinspace\frac{dN_t}{dz}\left(\frac{E}{e}\right).
$$

A collision takes away two photons. So $Q$ holds each of its pions twice, at the energies $z_{1}e_1$ and $z_{2}e_2$. The product of these energies is about 0.1 GeV². The hadron grid of the code starts at 1 GeV, so only one of them can be on it.

## On the grid

The photon grid of the code (`AM3Arrays` in [arrays.mojo](../../../src/am3_mojo/model/arrays.mojo)) has a constant step in $\ln e$. The rate $\alpha_t(e_1)$ takes the photons $e_2$ with a factor that depends only on $e_{1}e_2$, and so only on the sum of the two bins. The method `GGHadrons._build_loss` in [hadrons.mojo](../../../src/am3_mojo/physics/gamma_gamma/hadrons.mojo) computes this factor for each node. The docstring of the file says how five sums over the photons serve the rates of all nodes.

The hadron grid has the same step. The method `GGHadrons._build_pions` shares each pion between the two bins around its energy, so that the number and the energy are kept. Write $K_{lj}^t$ for the number of pions of one charge that a photon of the photon bin $j$ gives to the hadron bin $l$. The source is then

$$
E_lQ(E_l) = \sum_t\sum_jK_{lj}^t\thinspace\alpha_{tj}n_j,\qquad 3\sum_lE_lK_{lj}^t = e_j.
$$

Here $E_l$ and $e_j$ are the energies of the two bins, in the same unit. The photons of the bin $j$ have the density $n_j = n_\gamma(e_j)$, and $\alpha_{tj} = \alpha_t(e_j)$. The second relation counts all pions. The code loses those below 1 GeV, as it loses those of the pion pairs.

In each time step, the methods `GGHadrons.photon_loss` and `GGHadrons.products` compute the rates and this source. The methods `SimulationManager.Pass_Coeff_Phot` and `SimulationManager.Pass_Coeff_PI` in [manager.mojo](../../../src/am3_mojo/simulation/manager.mojo) add them to the kinetic equations of the photons and the pions. The charged pions then cool and decay as the pions of the other processes do. The $\pi^0$ decay at once. `AM3.get_pions_gamma_gamma_hadrons`, `AM3.get_neutrinos_gamma_gamma_hadrons` and `AM3.get_photons_pi0_decay_gamma_gamma_hadrons` in [am3class.mojo](../../../src/am3_mojo/api/am3class.mojo) give the charged pions, the neutrinos and the photons of the $\pi^0$ of this process alone.
