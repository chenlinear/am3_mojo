# The Dalitz decay of the neutral pion

A neutral pion decays into two photons, $\pi^0 \to \gamma\gamma$, in 98.823 % of its decays. In (1.174 ± 0.035) % of them, one of the two photons is virtual and makes an electron-positron pair: the Dalitz decay $\pi^0 \to \mathrm{e}^+\mathrm{e}^-\gamma$. Both values are those of the Particle Data Group ([PDG 2026](https://pdg.lbl.gov/2026/), $\pi^0$ listing, p. 2). They are the branching fractions of the two decay modes. This decay makes electrons and positrons ($\mathrm{e}^\pm$) directly, without a second interaction of a photon.

This page starts from the decay rate of [Kroll & Wada (1955)](https://doi.org/10.1103/PhysRev.98.1355) and the form factor of PDG 2026. The form factor gives the change of the decay amplitude with the mass of the pair. From the two, the page derives the tables that am3_mojo uses, with the corresponding function. The module [pion_dalitz.py](pion_dalitz.py) checks every step: `.venv/bin/python tests/literature_checks/common/run.py pion_dalitz`.

## The decay

### Mass of the pair

Write $s$ for the squared mass of the $\mathrm{e}^+\mathrm{e}^-$ pair, in units with the speed of light $c = 1$. The pair has at least the mass of its two particles and at most the mass of the pion.

[Kroll & Wada](https://doi.org/10.1103/PhysRev.98.1355) give the rate of the Dalitz decay per unit of the mass of the pair (eq. 13). It is of the lowest order of quantum electrodynamics. Their variable is the mass $\sqrt{s}$, and their rate holds the measure $d\sqrt{s}/\sqrt{s}$. Write $m_{\pi^0}$ for the mass of the neutral pion. In the variable $x = s/m_{\pi^0}^2$ of this page, this measure is $d{x}/(2{x})$. Over the rate $\Gamma_{\gamma\gamma}$ of the decay into two photons, the rate per unit of $x$ is

$$
\frac{1}{\Gamma_{\gamma\gamma}}\frac{d\Gamma}{dx} = \frac{2\alpha}{3\pi}\thinspace\frac{(1 - x)^3}{x}\left(1 + \frac{2r^2}{x}\right)\left(1 - \frac{4r^2}{x}\right)^{1/2}F(x)^2,\qquad x = \frac{s}{m_{\pi^0}^2},\qquad r = \frac{m_e}{m_{\pi^0}}.
$$

Here $d\Gamma/d{x}$ is the rate of the Dalitz decay per unit of $x$, and $\alpha$ is the fine-structure constant. The mass of the electron is $m_e$, and $r$ is its ratio to the mass of the pion. The variable $x$ runs from $4r^2$ to 1. The form factor $F({x})$ describes the vertex of the pion with a real and a virtual photon. Kroll & Wada take this vertex as a constant, $F = 1$. This page adds the factor $F(x)^2$.

[PDG 2026](https://pdg.lbl.gov/2026/) gives the form factor in its linear form, with the measured slope $a$ ($\pi^0$ listing, p. 6):

$$
F(x) = 1 + ax,\qquad a = 0.0332 \pm 0.0029.
$$

The rate falls as $1/{x}$ above the threshold, so most pairs have a mass of a few electron masses. The mean of $x$ is 0.0330. This page writes $\langle x\rangle$ for this mean. The function `dalitz_mass_weight` in [pion_dalitz.mojo](../../../src/am3_mojo/physics/decay/pion_dalitz.mojo) computes this rate per unit $\ln x$. The values of the branching fraction of the Dalitz decay and of the slope are `BR_PI0_DALITZ` and `PI0_FORM_FACTOR_SLOPE` in the same file.

### Branching fraction

The integral of the rate over $x$ gives the rate $\Gamma_{\mathrm{e}^+\mathrm{e}^-\gamma}$ of the Dalitz decay over the rate of the decay into two photons:

$$
\frac{\Gamma_{\mathrm{e}^+\mathrm{e}^-\gamma}}{\Gamma_{\gamma\gamma}} = \int_{4r^2}^{1}\frac{1}{\Gamma_{\gamma\gamma}}\frac{d\Gamma}{dx}\thinspace dx = 1.1877 \times 10^{-2}.
$$

The value holds for the masses and the fine-structure constant of the code, `MASS_PI0`, `MASS_E` and `ALPHA` in [constants.mojo](../../../src/am3_mojo/utils/constants.mojo). Without the form factor ($a = 0$), the ratio is $1.1851 \times 10^{-2}$. For this case, Kroll & Wada give the closed form $(2\alpha/3\pi)\thinspace[\ln(m_{\pi^0}^2/m_e^2) - 7/2]$ and the value 0.0118 (eq. 13). The closed form leaves out terms of the order $r^2$ and agrees with the integral to $3 \times 10^{-5}$. The branching fractions of PDG 2026 give 1.174/98.823 = $(1.188 \pm 0.035) \times 10^{-2}$. So the rate agrees with the measured ratio to 0.02 %, far within the error of the measurement. am3_mojo takes the shape of the spectrum from the rate above and the number of the decays from the measured branching fraction, $B$ = 0.01174. It leaves out the radiative corrections to the spectrum. It also leaves out the rarer decays $\pi^0 \to \mathrm{e}^+\mathrm{e}^-\mathrm{e}^+\mathrm{e}^-$ ($3.3 \times 10^{-5}$) and $\pi^0 \to \mathrm{e}^+\mathrm{e}^-$ ($6.5 \times 10^{-8}$). These two branching fractions are from the same page of PDG 2026.

### Angle of the positron

The virtual photon has the spin 1. Its helicity is the component of its spin along its direction. In the rest frame of the pion, this helicity is +1 or −1, never 0. Kroll & Wada state this as: the longitudinal part of the source of the photon vanishes for the decay of the pion (their p. 1358).

Their eq. 8 gives the distribution of the pairs in the mass $\sqrt{s}$ and in a second variable $y$. This $y$ is the energy of the positron minus the energy of the electron, over the momentum of the pair. All three are taken in the rest frame of the pion. Without the longitudinal part, eq. 8 gives the pairs of one mass the distribution

$$
\frac{dN}{dy} \propto 1 + y^2 + \frac{4m_e^2}{s}.
$$

Here $N$ is the number of the pairs. In the rest frame of the pair, the positron has the speed $\beta = (1 - 4m_e^2/s)^{1/2}$. In that frame, it moves at the angle $\theta$ to the direction that the pair has in the rest frame of the pion. The electron moves the opposite way. The Lorentz boost to the rest frame of the pion then gives the two energies the difference $\beta\cos\theta$ times the momentum of the pair. So $y = \beta\cos\theta$, and the [next section](#energies-in-the-rest-frame-of-the-pion) gives the two energies. With $\beta^2 = 1 - 4m_e^2/s$, the distribution of the angle is

$$
\frac{dN}{d\cos\theta} \propto 1 + \cos^2\theta + \frac{4m_e^2}{s}\sin^2\theta.
$$

This is the angular distribution of a pair from a transverse virtual photon, a photon of helicity +1 or −1. For a pair far above its threshold, the distribution is $1 + \cos^2\theta$. At the threshold, it is even. The function `dalitz_tables` in [pion_dalitz.mojo](../../../src/am3_mojo/physics/decay/pion_dalitz.mojo) takes the angles of the positrons from this distribution.

### Energies in the rest frame of the pion

A star marks the energies and momenta in the rest frame of the pion. In this frame, the photon and the pair have opposite momenta. Conservation of energy and momentum gives the photon the energy $E_\gamma^\ast$. The pair has the momentum $E_\gamma^\ast$ and the energy $m_{\pi^0} - E_\gamma^\ast$. The Lorentz boost from the rest frame of the pair gives a positron at the angle $\theta$ the energy $E_+^\ast$:

$$
E_\gamma^\ast = \frac{m_{\pi^0}}{2}(1 - x),\qquad E_+^\ast = \frac{m_{\pi^0}}{4}\left[(1 + x) + (1 - x)\beta\cos\theta\right],\qquad \beta = \left(1 - \frac{4r^2}{x}\right)^{1/2}.
$$

Here $\beta$ is the speed of the positron in the rest frame of the pair, written in $x$ and $r$. The electron has the energy of a positron at the angle $\pi - \theta$. The angular distribution is the same for $\theta$ and $\pi - \theta$, so the electrons have the spectrum of the positrons.

## In the simulation

### Energy fractions

The pion has no spin, so each product is isotropic in its rest frame. The pions of the simulation are fast: their energy $E_{\pi^0}$ is far above $m_{\pi^0}$.

A product has the energy $E^\ast$ and the momentum $p^\ast$ in the rest frame of the pion. There it moves at the angle $\theta^\ast$ to the direction of the pion. The Lorentz boost of a fast pion gives the product the energy $E$ in the simulation, with $E/E_{\pi^0}$ $= (E^\ast + p^\ast\cos\theta^\ast)/m_{\pi^0}$. The cosine is uniform between −1 and 1. So the energy $E$ is evenly distributed between two limits:

$$
\frac{E^\ast - p^\ast}{m_{\pi^0}} \le \frac{E}{E_{\pi^0}} \le \frac{E^\ast + p^\ast}{m_{\pi^0}}.
$$

For the photon, $p^\ast = E_\gamma^\ast$, so its energy fraction runs from 0 to $1 - {x}$. On average, the photon takes the fraction $(1 - \langle x\rangle)/2$ = 0.4835 of the energy of the pion, and the pair takes 0.5165.

The function `dalitz_tables` in [pion_dalitz.mojo](../../../src/am3_mojo/physics/decay/pion_dalitz.mojo) makes two tables with these distributions: the photons and the positrons of one decay in bins of the energy fraction. The bin $q$ is centered on the fraction $e^{-q\Delta}$, where $\Delta$ is the step of the grids in the logarithm of the energy. The docstrings of the struct `_UniformBins` and of the function describe the shares of the bins and the quadrature. Each table sums to 1. The tables hold the energy of the pion to $7 \times 10^{-4}$, because a bin counts its particles at its center. The method `PionDecay.initialize_kernels` in [pions.mojo](../../../src/am3_mojo/physics/decay/pions.mojo) puts the tables on the energy grids of the simulation.

### In a time step

The method `PionDecay.Calc_PItoG` in [pions.mojo](../../../src/am3_mojo/physics/decay/pions.mojo) makes the photons of the $\pi^0$ of a step. With the Dalitz decay, the share $1 - {B}$ of the pions makes two photons each, as in AM³. The share $B$ makes one photon each, with the table of the Dalitz photons. So a pion makes $2 - {B}$ photons. The method `PionDecay.Calc_PItoE` makes the positrons of the share $B$, and the electrons are as many.

The pairs join the $\mathrm{e}^\pm$ of the decays of their origin: the components `AM3.get_pairs_photopion` and `AM3.get_pairs_proton_proton` in [am3class.mojo](../../../src/am3_mojo/api/am3class.mojo). `AM3.get_pairs_pion_dalitz` gives the pairs of all origins. The method `AM3.set_process_pion_dalitz_decay` switches the decay. It is on by default, and it acts only with the hadronic processes and the decay of the pions.

### The photons of the proton-proton collisions

AM³ makes most photons of the proton-proton collisions directly, from a parametrization of the photon spectrum. These photons come without their pions. The $2 - {B}$ photons of a pion come with $B$ pairs. So $N_\gamma$ such photons come with $N_{\mathrm{e}^+\mathrm{e}^-}$ pairs:

$$
\frac{N_{\mathrm{e}^+\mathrm{e}^-}}{N_\gamma} = \frac{B}{2 - B}.
$$

The method `PionDecay.add_pairs_of_photons` in [pions.mojo](../../../src/am3_mojo/physics/decay/pions.mojo) adds these pairs. The photons stay as they are. A pair gets the energy of a photon, and its positron takes the fraction

$$
z = \frac{1 + \beta\cos\theta}{2}
$$

of it. This is the limit of a pair without mass, $x \to 0$ in the energies above. A third table of `dalitz_tables` holds the distribution of $z$. On average, each of the $2 - {B}$ photons of a pion has the fraction 0.4999 of its energy. A true pair has the fraction $(1 + \langle x\rangle)/2$ = 0.5165. So these pairs get 3 % too little energy. They are 0.6 % of the photons.
