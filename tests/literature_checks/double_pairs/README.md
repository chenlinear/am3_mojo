# Double pair production

Two photons of high energy can make two electron–positron pairs in one collision, $\gamma\gamma \to 2\mathrm e^+2\mathrm e^-$. This process is called double pair production. The cross section of a single pair, $\gamma\gamma \to \mathrm e^+\mathrm e^-$, falls with the energy of the collision. That of two pairs goes to a constant. So at the highest energies, most collisions of photons make two pairs.

This page starts from the cross section that [Heiter et al. (2018)](https://arxiv.org/abs/1710.11406) use and from the energies of the particles that [Demidov & Kalashev (2009)](https://arxiv.org/abs/0812.0859) computed. From them, the page derives the loss of the photons and the spectrum of the electrons and positrons ($\mathrm e^\pm$) that the Mojo code uses. It names the struct and the functions of the code. The module [double_pairs.py](double_pairs.py) checks every step: `.venv/bin/python tests/literature_checks/common/run.py double_pairs`.

## Cross section

Let $\sqrt s$ be the total energy of the two photons in their center-of-momentum (cm) frame. [Heiter et al.](https://arxiv.org/abs/1710.11406) (their Sec. 4.3) take the cross section $\sigma_{4e}$ of double pair production after [Brown et al. (1973)](https://doi.org/10.1103/PhysRevD.8.3083):

$$
\sigma_{4e}(s) = \sigma_\infty\left(1 - \frac{16m_e^2c^4}{s}\right)^6,\qquad \sigma_\infty = 6.45\ \mu\mathrm{b}.
$$

Here $\sigma_\infty$ is the limit at high energies, $m_e$ is the electron mass, and $c$ is the speed of light. Below the threshold $s = 16m_e^2c^4$, the cross section is zero. At the threshold, $\sqrt s$ is the rest energy of the four particles. The cross section reaches half of its limit at $\sqrt s$ = 6.2 MeV. A single pair is more likely than two pairs up to $\sqrt s$ = 0.74 GeV, where the two cross sections are equal. The function `double_pair_sigma` in [double_pairs.mojo](../../../src/am3_mojo/physics/gamma_gamma/double_pairs.mojo) evaluates $\sigma_{4e}$.

## Energies of the electrons and positrons

### In the cm frame

[Demidov & Kalashev](https://arxiv.org/abs/0812.0859) computed the momenta of the four particles from the matrix elements of the process (their Sec. 2). At high energies, nearly all particles move along the axis of the collision. Let $\Theta^\ast$ be the angle between an electron and this axis. At $\sqrt s$ = 1 GeV, 96.8 % of the electrons have $1 - \vert\cos\Theta^\ast\vert \lt 1/50$. Only about one collision in $10^3$ sends two particles of the same charge in the same direction. So one pair follows each photon.

Let $E^\ast$ be the energy of a particle in the cm frame. The paper writes the cross section per unit of this energy as (its eq. 1):

$$
\frac{d\sigma}{dE^\ast} = \frac{\sigma_{4e}(s)}{\sqrt s}\thinspace\phi(r),\qquad r = \frac{2E^\ast}{\sqrt s}.
$$

Here $r$ is the energy in units of the largest possible one, $\sqrt s/2$, and the function $\phi(r)$ is the shape of the distribution. Each of the four particles has this distribution. Their total energy $\sqrt s$ and their number then fix two integrals (its eqs. 2 and 3):

$$
\int_0^1r\phi(r)\thinspace dr = 1,\qquad \int_0^1\phi(r)\thinspace dr = 2.
$$

For $s \to \infty$, the paper fits its results with a function that has both integrals (its eq. 4):

$$
\phi(r) = \frac{5}{3} + (2r - 1)^2.
$$

Between $\sqrt s$ = 0.1 GeV and 10 GeV, the computed distributions change only near $r = 0$ and $r = 1$. The code takes the fit at all energies.

### In the frame of the source

In the cm frame, each photon has the energy $\sqrt s/2$. So a pair has the energy and the direction of the photon that it follows. At high energies, the mass of the pair and its momentum across the axis are small. The pair then has the four-momentum of its photon, and so it has the energy of its photon in every frame.

In the frame of the source, let $e$ be the energy of a photon. Let $E$ be the energy of the electron of its pair. Both are in units of $m_ec^2$. The electron keeps its share $r$ of the energy of the pair:

$$
E = re,\qquad \frac{dn}{dr} = \frac{\phi(r)}{2}.
$$

Here $n$ is the number of electrons per photon, so the integral of $dn/d{r}$ is 1. The positron of the pair has the same distribution, and the mean energy of each of the two is $e/2$.

A photon with $e \lt 2$ has less energy than its pair at rest. Let two photons $e_1$ and $e_2$ meet head-on. The pair that follows $e_2$ has the mass $M$ (in units of $m_e$) and the momentum $p_T$ across the axis (in units of $m_{e}c$). The sum and the difference of the energy and the momentum along the axis are both conserved. Up to terms of the order $1/e_1$, the energy of this pair is thus:

$$
E_2 = e_2 + \frac{M^2 + p_T^2}{4e_2}.
$$

The second term comes from the photon $e_1$. It is the share $(M^2 + p_T^2)/(4e_1e_2)$ of $e_1$. In the same units, $s = 4e_1e_2$, so this share is small at high energies, and the code leaves it out. A photon with $e \gt 2$ makes a pair of its own energy, and a photon with $e \lt 2$ makes none. [Demidov & Kalashev](https://arxiv.org/abs/0812.0859) also leave out the pair of the photon of the lower energy (their Sec. 3).

Near the threshold, the energy $r{e}$ of an $\mathrm e^\pm$ can be below its rest energy. So the code takes a share that goes from 0 to 1 between the rest energy of one particle and that of the other:

$$
r = \frac{E - 1}{e - 2}.
$$

For $e \gg 2$, this is $E/e$ again. The mean energy stays $e/2$, because $\phi(r)$ is symmetric about $r = 1/2$. The function `double_pair_spectrum` in [double_pairs.mojo](../../../src/am3_mojo/physics/gamma_gamma/double_pairs.mojo) evaluates $\phi(r)/2$.

## Loss of the photons

The photons of the code have no preferred direction. The mean rate at which a photon $e_1$ collides with the photons $e_2$ is derived on the $\gamma\gamma$ page ([Rate in an isotropic photon field](../gamma_gamma/README.md#rate-in-an-isotropic-photon-field)). With $\sigma_{4e}$, the photons $e_1$ are lost at the rate:

$$
\alpha(e_1) = c\int d\ln e_2\thinspace n_\gamma(e_2)\thinspace\frac{\Psi(4e_1e_2)}{8e_1^2e_2^2},\qquad \Psi(U) = \int_{16}^{U}s\thinspace\sigma_{4e}(s)\thinspace ds.
$$

Here $n_\gamma(e_2)$ is the density of the photons per unit $\ln e_2$, and $s$ is in units of $m_e^2c^4$. The function $\Psi$ is the integral of the cross section, weighted with $s$. Its limit $U$ is the largest $s$ of two photons, that of a head-on collision. This is eq. 9 of [Demidov & Kalashev](https://arxiv.org/abs/0812.0859). For $U \gg 16$, $\Psi(U)$ goes to $\sigma_\infty U^2/2$. The fraction in $\alpha$ then goes to $\sigma_\infty$, so the rate is $\sigma_\infty c$ times the density of the photons.

On photons of a single energy, the loss to two pairs exceeds the loss to one pair where the product of the two photon energies is above 0.27 GeV². For photons of 1 eV, this holds above 0.27 EeV.

## On the grid

The photon grid of the code (`AM3Arrays` in [arrays.mojo](../../../src/am3_mojo/model/arrays.mojo)) has a constant step $\Delta$ in $\ln e$. So the fraction in $\alpha$ depends only on the sum of the bins of the two photons. The method `DoublePairs._build_loss` in [double_pairs.mojo](../../../src/am3_mojo/physics/gamma_gamma/double_pairs.mojo) computes $\Psi$ for each such sum.

The method `DoublePairs._build_pairs` gives the electrons of the pairs to the lepton bins. It uses the function `deposit_lepton` in [lepton_deposit.mojo](../../../src/am3_mojo/model/lepton_deposit.mojo) (see [Compton scattering on the grid](../target_gas/README.md#compton-scattering-on-the-grid) on the target gas page). Write $K_{lj}$ for the number of electrons that a photon of the photon bin $j$ gives to the lepton bin $l$. The electrons then have the source

$$
e_lQ(e_l) = \sum_jK_{lj}\thinspace\alpha_jn_j,\qquad \sum_lK_{lj} = 1,\qquad \sum_le_lK_{lj} = \frac{e_j}{2}.
$$

Here $e_l$ and $e_j$ are the energies of the two bins. The photons of the bin $j$ have the density $n_j = n_\gamma(e_j)$ and the loss rate $\alpha_j$. The source $Q$ is the number of electrons per unit energy, volume and time. The positrons have the same source.

So each photon above $e = 2$ that is lost leaves one electron and one positron, which together have its energy. For photons just above $e = 2$, the two sums over $l$ are smaller. There, the code leaves out the $\mathrm e^\pm$ in the lepton bins 0 and 1, as on the target gas page.

In each time step, the method `DoublePairs.Calc_Double_Pairs` computes the loss rate of the photons and this source. The methods `SimulationManager.Pass_Coeff_Phot` and `SimulationManager.Pass_Coeff_Lep` in [manager.mojo](../../../src/am3_mojo/simulation/manager.mojo) add them to the kinetic equations. The pairs join those of $\gamma\gamma \to \mathrm e^+\mathrm e^-$. `AM3.get_pairs_double` in [am3class.mojo](../../../src/am3_mojo/api/am3class.mojo) gives them alone.
