# The target gas

The proton-proton ($\mathrm{pp}$) collisions of AM³ take a target of $n_p$ protons per unit volume. am3_mojo takes this target as a gas of fully ionized hydrogen: free protons and free electrons. The gas holds $n_e$ electrons per unit volume. The two densities are separate inputs: am3_mojo does not take $n_e$ equal to $n_p$.

In this gas, the electrons and positrons ($\mathrm{e}^\pm$) of the simulation radiate bremsstrahlung on the protons and on the electrons. Bremsstrahlung is the radiation of a charge that the field of another charge deflects. The protons and the $\mathrm{e}^\pm$ of the simulation also lose energy to the gas electrons in Coulomb collisions, the elastic collisions of two charges. The photons of the simulation scatter on the gas electrons (Compton scattering). They also make $\mathrm{e}^\pm$ pairs on the protons and on the electrons of the gas.

[Blumenthal & Gould (1970)](https://doi.org/10.1103/RevModPhys.42.237) give the bremsstrahlung cross section, and [Dermer, Miller & Li (1996)](https://arxiv.org/abs/astro-ph/9508069) give the Coulomb loss. The page compares its results with those of [Sarazin (1999)](https://arxiv.org/abs/astro-ph/9901061) and of [Vurm & Poutanen (2009)](https://arxiv.org/abs/0807.2540). For the photons, the page takes the cross sections of Klein & Nishina and of Bethe & Heitler from [Berestetskii, Lifshitz & Pitaevskii (1982)](https://doi.org/10.1016/C2009-0-24486-2). [Maximon (1968)](https://doi.org/10.6028/jres.072B.011) gives two series for the total cross section of Bethe & Heitler. From these sources, the page derives the kernels and rates of am3_mojo, and it names the struct or function of each. The module [target_gas.py](target_gas.py) checks every step: `.venv/bin/python tests/literature_checks/common/run.py target_gas`.

## Bremsstrahlung

### Cross section

An electron radiates bremsstrahlung on a charge $Z{e}$, with the charge number $Z$ and the elementary charge $e$. [Blumenthal & Gould](https://doi.org/10.1103/RevModPhys.42.237) give the cross section in the extreme relativistic limit (their eq. 3.1):

$$
d\sigma = 4Z^2\alpha r_0^2\thinspace\frac{d\omega}{\omega}\thinspace\frac{1}{E_i^2}\left(E_i^2 + E_f^2 - \frac{2}{3}E_iE_f\right)\left(\ln\frac{2E_iE_f}{mc^2\hbar\omega} - \frac{1}{2}\right).
$$

The electron has the total energy $E_i$ before it emits a photon of energy $\hbar\omega$ and $E_f = E_i - \hbar\omega$ after. The cross section $d\sigma$ is for a photon of angular frequency $\omega$ in the interval $d\omega$, and $\hbar$ is the reduced Planck constant. Here $\alpha$ is the fine-structure constant, and $r_0$ is the classical electron radius. The electron has the mass $m$, and $c$ is the speed of light.

The extreme relativistic limit needs $E_i \gg mc^2$ and $E_f \gg mc^2$. This form holds for a bare charge, with no bound electrons that screen its field. The gas is fully ionized, so its charges are bare.

Take the energies in units of $mc^2$: the Lorentz factor $\gamma = E_i/mc^2$ of the electron and the photon energy $\epsilon = \hbar\omega/mc^2$. Then $d\omega/\omega = d\ln\epsilon$. On a proton ($Z = 1$), this gives the cross section per unit $\ln\epsilon$:

$$
\frac{d\sigma}{d\ln\epsilon} = 4\alpha r_0^2\thinspace\frac{\gamma^2 + \gamma_f^2 - \frac{2}{3}\gamma\gamma_f}{\gamma^2}\left(\ln\frac{2\gamma\gamma_f}{\epsilon} - \frac{1}{2}\right),\qquad \gamma_f = \gamma - \epsilon.
$$

Here $\gamma_f$ is the Lorentz factor of the electron after the emission. The function `brems_cross_section` in [bremsstrahlung.mojo](../../../src/am3_mojo/physics/target_gas/bremsstrahlung.mojo) computes this cross section in units of $\alpha r_0^2$. A positron radiates as an electron does. Below $\gamma \approx 2$, and for photons that leave the $\mathrm{e}^\pm$ near rest, eq. 3.1 is only approximate. When the gas has about as many electrons as protons, the [Coulomb losses](#coulomb-losses) are much larger there than the bremsstrahlung loss. A gas with far fewer electrons has smaller Coulomb losses, and a gas without electrons has none.

### The electrons of the gas

The $\mathrm{e}^\pm$ also radiate on the electrons of the gas. [Blumenthal & Gould](https://doi.org/10.1103/RevModPhys.42.237) show that in the extreme relativistic limit, the bremsstrahlung on an electron at rest equals that on a proton (their Sec. 3.4). So am3_mojo takes the cross section above for each proton and for each electron of the gas. The gas holds $n_p + n_e$ of these charges per unit volume.

[Blumenthal & Gould](https://doi.org/10.1103/RevModPhys.42.237) give the energy loss in a completely ionized medium. It counts $Z(Z + 1)$ per nucleus: $Z^2$ for the nucleus and $Z$ for its electrons (their eq. 3.53):

$$
-\frac{dE}{dt} = 4\alpha r_0^2c\left(\sum n_ZZ(Z + 1)\right)\left(\ln 2E_i - \frac{1}{3}\right)E_i.
$$

Here $E$ is the energy of the electron, and $t$ is the time. The sum runs over the kinds of nuclei, and $n_{Z}$ is the density of the nuclei of charge $Z$. The $E_i$ in the logarithm is in units of $mc^2$.

Eq. 3.53 takes a neutral medium: each nucleus comes with its $Z$ electrons, so the electron density is $\sum n_ZZ$. In general, the nuclei give $\sum n_ZZ^2$, because the cross section of eq. 3.1 has the factor $Z^2$. An electron counts as a proton does, so $n_e$ electrons per unit volume give $n_e$. For the neutral medium, the two add up to the sum of eq. 3.53:

$$
\sum n_ZZ^2 + \sum n_ZZ = \sum n_ZZ(Z + 1).
$$

The nuclei of am3_mojo's gas are protons, so $Z = 1$ and $n_Z = n_p$, and $n_e$ is an input. So am3_mojo takes the sum $\sum n_ZZ^2 + n_e$ = $n_p + n_e$. For neutral hydrogen, $n_e = n_p$, this is $2 n_p$, the sum of eq. 3.53.

### Energy loss

An $\mathrm{e}^\pm$ of Lorentz factor $\gamma$ emits $(n_p + n_e)\thinspace c\thinspace d\sigma/d\ln\epsilon$ photons per unit time and per unit $\ln\epsilon$. Each photon takes the energy $\epsilon$ from it. Write $u = \epsilon/\gamma$ for the photon's share of the energy. In the extreme relativistic limit, $u$ runs from 0 to 1. This gives the energy loss:

$$
-\frac{1}{\gamma}\frac{d\gamma}{dt} = (n_p + n_e)\thinspace c\int_0^1 4\alpha r_0^2\thinspace P(u)\left(\ln\frac{2\gamma(1 - u)}{u} - \frac{1}{2}\right)du,\qquad P(u) = 1 + (1 - u)^2 - \frac{2}{3}(1 - u).
$$

Here $P$ is the factor $(E_i^2 + E_f^2 - 2E_iE_f/3)/E_i^2$ of eq. 3.1 in terms of $u$. Its two integrals are

$$
\int_0^1 P(u)\thinspace du = 1,\qquad \int_0^1 P(u)\ln\frac{1 - u}{u}\thinspace du = \frac{1}{6}.
$$

So the loss is

$$
-\frac{1}{\gamma}\frac{d\gamma}{dt} = 4\alpha r_0^2\thinspace c\thinspace(n_p + n_e)\left(\ln 2\gamma - \frac{1}{3}\right).
$$

For $n_e = n_p$, this is eq. 3.53 with the sum $2 n_p$. [Dermer, Miller & Li](https://arxiv.org/abs/astro-ph/9508069) use this form of the loss for a fully ionized hydrogen plasma. Their plasma is neutral: it holds one electron per proton, and they write $n_p$ for its density. Their eq. 33 gives the loss as a time scale:

$$
\frac{t_{ff}}{t_{dyn}} \cong \frac{\pi}{3\alpha_f\tau_p[\ln(2\gamma) - 1/3]}.
$$

Here $t_{ff} = -\gamma/(d\gamma/dt)$ is the loss time, and $\alpha_f = \alpha$. The Thomson cross section is $\sigma_T = 8\pi r_0^2/3$. A region of radius $R$ has the dynamical time $t_{dyn} = R/c$ and the Thomson depth $\tau_p = n_p\sigma_TR$. The loss above gives this time scale for $n_e = n_p$. [Sarazin (1999)](https://arxiv.org/abs/astro-ph/9901061) gives the loss in a gas with 10% helium by number (his eq. 10):

$$
b_\mathrm{brem}(\gamma) \approx 1.51 \times 10^{-16}n_e\gamma[\ln(\gamma) + 0.36]\ \mathrm{s}^{-1}.
$$

Here $b_\mathrm{brem} = -d\gamma/dt$ is the loss rate, and the electron density $n_e$ is in cm⁻³. Eq. 3.53 gives it for a neutral gas.

Write $n_\mathrm{H}$ and $n_\mathrm{He}$ for the densities of the hydrogen and the helium nuclei. For $n_\mathrm{He} = 0.1n_\mathrm{H}$, the sum is $2.6n_\mathrm{H}$, and the gas holds $n_e = 1.2n_\mathrm{H}$ electrons. The nuclei give $1.4n_\mathrm{H}$ of the sum, and the electrons give $1.2n_\mathrm{H}$. So the factor of $n_e\gamma$ is $4\alpha r_0^2c \times 2.6/1.2$ = $1.506 \times 10^{-16}$ cm³ s⁻¹. The constant is $\ln 2 - 1/3$ = 0.360.

am3_mojo takes the bremsstrahlung loss as continuous. But an $\mathrm{e}^\pm$ is likely to lose a large part of its energy to one photon. [Blumenthal & Gould](https://doi.org/10.1103/RevModPhys.42.237) treat this discrete loss in their Sec. 5.4.

## Coulomb losses

### Loss rate

[Dermer, Miller & Li](https://arxiv.org/abs/astro-ph/9508069) (their Sec. 3.2) write the Coulomb loss of an electron in a plasma of density $n_p$ as

$$
-\dot\gamma_{Coul} = 4\pi n_pr_e^2c\ln\Lambda/\beta.
$$

The left side is the rate at which the Lorentz factor $\gamma$ of the electron falls. The Coulomb logarithm $\ln\Lambda$ is the logarithm of the largest over the smallest impact parameter of the collisions. They cite Gould (1972) for accurate forms of it. Here $r_e = r_0$, and $\beta c$ is the electron's speed. Their plasma is neutral, so their $n_p$ is also the density of its electrons.

The loss holds for $\beta \gg (3\theta_e)^{1/2}$ (their text after eq. 32). Here $\theta_e$ is the temperature of the plasma electrons in units of $m_ec^2/k_B$, where $m_e$ is the electron mass and $k_{B}$ is the Boltzmann constant. So the gas must be cold, and the particle must be fast. With $4\pi r_e^2 = (3/2)\sigma_T$, a particle of speed $\beta c$ loses the energy

$$
-\frac{dE}{dt} = \frac{3}{2}\sigma_Tm_ec^3n_e\frac{\ln\Lambda}{\beta}
$$

to the electrons of the gas. Here $E$ is the total energy of the particle, and $n_e$ is the electron density of the gas, an input of am3_mojo. For $n_e = n_p$, this is the loss of [Dermer, Miller & Li](https://arxiv.org/abs/astro-ph/9508069) times $m_ec^2$.

A particle also loses energy to the protons of the gas, which have the mass $m_p$. Per proton, this loss is smaller by about $m_e/m_p$ = 1/1836. am3_mojo leaves it out, so $n_p$ does not enter the loss. This holds while $n_e$ is far above $n_p/1836$.

The mass of the particle enters only through $\ln\Lambda$. The function `coulomb_loss` in [coulomb.mojo](../../../src/am3_mojo/physics/target_gas/coulomb.mojo) computes this loss over $E$ for the protons and the $\mathrm{e}^\pm$ of the simulation. The pions, muons and kaons decay long before they lose energy to the gas. So am3_mojo leaves out their losses in the gas.

For protons, [Dermer, Miller & Li](https://arxiv.org/abs/astro-ph/9508069) use eq. 4.22 of Mannheim & Schlickeiser (1994) as a time scale (their eq. 29):

$$
\frac{t_{Coul}}{t_{dyn}} \cong 49\thinspace\frac{(3.8\theta_{pl}^{3/2} + \beta^3)(\gamma - 1)}{\tau_p\beta^2\Lambda_{25}}.
$$

Here $\theta_{pl}$ is the temperature of the plasma in units of $m_ec^2/k_B$, and $\ln\Lambda = 25\Lambda_{25}$. They write $\Lambda$ for the Coulomb logarithm itself, the $\ln\Lambda$ of this page. The time scale $t_{Coul}$ is the time in which a proton of Lorentz factor $\gamma$ and speed $\beta c$ loses its kinetic energy. In a cold plasma, $\theta_{pl} \to 0$. Take $n_e = n_p$, as in their neutral plasma. With $t_{Coul} = (\gamma - 1)m_pc^2/(-dE/dt)$, the loss above then gives

$$
\frac{t_{Coul}}{t_{dyn}} = \frac{2m_p}{75m_e}\thinspace\frac{\beta(\gamma - 1)}{\tau_p\Lambda_{25}},
$$

and $2 m_p/(75 m_e)$ = 48.96. For electrons, $t_{Coul} = (\gamma - 1)m_ec^2/(-dE/dt)$ gives their eq. 32:

$$
\frac{t_{Coul}}{t_{dyn}} \cong \frac{2(p - \beta)}{75\tau_p\Lambda_{25}},
$$

with the momentum $p = \beta\gamma$ in units of $m_e c$. The loss is in proportion to $n_e$. So at another $n_e$ and the same $\Lambda_{25}$, both time scales are longer by the factor $n_p/n_e$.

[Vurm & Poutanen (2009)](https://arxiv.org/abs/0807.2540) give the rate of energy exchange between electrons, after Nayakshin & Melia (1998). An electron of Lorentz factor $\gamma$ meets the electrons of Lorentz factor $\gamma_1$. They change its $\gamma$ at the rate $a$ per unit of their density. The integral $\chi$ runs over the Lorentz factors of the relative motion that the directions of the two allow (their App. F, eqs. F1 and F3):

$$
a(\gamma, \gamma_1) = \frac{3}{4}\thinspace\frac{c\sigma_T\ln\Lambda}{\gamma\gamma_1pp_1}(\gamma_1 - \gamma)\chi(\gamma, \gamma_1),\qquad \chi(\gamma, \gamma_1) = \int_{\gamma_{rel}^-}^{\gamma_{rel}^+}\frac{\gamma_{rel}^2}{p_{rel}(\gamma_{rel} - 1)}\thinspace d\gamma_{rel}.
$$

Here $p$ and $p_1$ are the momenta of the two electrons in units of $m_e c$. The Lorentz factor of one electron in the rest frame of the other is $\gamma_{rel}$, and $p_{rel}$ is its momentum there. The limits are $\gamma_{rel}^\pm = \gamma\gamma_1 \pm pp_1$ (their eq. F5), and $p_{rel} = (\gamma_{rel}^2 - 1)^{1/2}$. The rate $d\gamma/dt$ is the integral of $a$ over the density of the electrons of energy $\gamma_1$. For electrons at rest, the rate is

$$
\lim_{\gamma_1 \to 1}a(\gamma, \gamma_1) = -\frac{3}{2}\thinspace\frac{c\sigma_T\ln\Lambda}{\beta},
$$

the loss above. They take $\ln\Lambda \sim 20$.

### Coulomb logarithm

The Coulomb logarithm compares the largest and the smallest impact parameter of the collisions (see [Loss rate](#loss-rate)). am3_mojo takes the largest as $v/\omega_p$, where $v$ is the speed and $\omega_p$ is the plasma frequency of the gas electrons. Beyond it, the plasma screens the field. It takes the smallest as $\hbar/p^\ast$, the reduced wavelength of the collision in its center-of-momentum frame. In units with $c = 1$:

$$
\ln\Lambda = \ln\frac{\beta p^\ast}{\hbar\omega_p},\qquad p^\ast = \frac{m_ep}{\sqrt{s}},\qquad s = m^2 + m_e^2 + 2m_eE,\qquad \hbar\omega_p = \hbar\left(\frac{4\pi n_ee^2}{m_e}\right)^{1/2}.
$$

A particle meets a gas electron at rest. It has the mass $m$, here not only that of an electron, the total energy $E$ and the momentum $p$. The invariant mass of the pair is $\sqrt{s}$, and $p^\ast$ is the momentum of each in their center-of-momentum frame. The form of $\omega_p$ holds in Gaussian units. The functions `coulomb_log` and `plasma_energy` in [coulomb.mojo](../../../src/am3_mojo/physics/target_gas/coulomb.mojo) compute $\ln\Lambda$ and $\hbar\omega_p$. For electrons, $m = m_e$ and $E = \gamma m_e$, so

$$
p^\ast = m_e\left(\frac{\gamma - 1}{2}\right)^{1/2}.
$$

[Sarazin (1999)](https://arxiv.org/abs/astro-ph/9901061) gives the Coulomb loss of relativistic electrons after Rephaeli (1979) (his eq. 9):

$$
b_\mathrm{Coul}(\gamma) \approx 1.2 \times 10^{-12}n_e\left[1.0 + \frac{\ln(\gamma/n_e)}{75}\right]\ \mathrm{s}^{-1}.
$$

Here $b_\mathrm{Coul} = -d\gamma/dt$ is the loss rate. The density $n_e$ is in cm⁻³. For $\gamma \gg 1$, $\beta \to 1$ and $\gamma - 1 \to \gamma$, the model above gives the same form:

$$
-\frac{d\gamma}{dt} = \frac{3}{2}\sigma_Tc\thinspace n_e\left(\ln\frac{m_e}{\sqrt{2}\thinspace\hbar\omega_1} + \frac{1}{2}\ln\frac{\gamma}{n_e}\right).
$$

Here $\hbar\omega_1$ is $\hbar\omega_p$ at $n_e$ = 1 cm⁻³. The model's factor of $n_e$ is $1.10 \times 10^{-12}$ s⁻¹, and its logarithm has the divisor 73.6. So the model's loss is 8% below eq. 9 at $\gamma = 10^3$ and $n_e = 10^{-3}$ cm⁻³. For electrons, the model gives $\ln\Lambda$ = 22.9 at $\gamma = 2$ and $n_e = 10^{12}$ cm⁻³. It gives $\ln\Lambda$ = 49.5 at $\gamma = 10^8$ and $n_e = 10^{-3}$ cm⁻³. [Dermer, Miller & Li](https://arxiv.org/abs/astro-ph/9508069) and Mannheim & Schlickeiser take $\ln\Lambda = 25\Lambda_{25}$, and [Vurm & Poutanen](https://arxiv.org/abs/0807.2540) take about 20.

## Compton scattering of the photons

### Cross section

A photon of the simulation scatters on an electron of the gas, $\gamma\mathrm{e} \to \gamma\mathrm{e}$, where $\gamma$ is the symbol of the photon. The electron is at rest before the scattering. [Berestetskii, Lifshitz & Pitaevskii](https://doi.org/10.1016/C2009-0-24486-2) give the cross section of Klein & Nishina in terms of the energy of the scattered photon (their eq. 86.10):

$$
d\sigma = \pi r_e^2\thinspace\frac{m\thinspace d\omega'}{\omega^2}\left[\frac{\omega}{\omega'} + \frac{\omega'}{\omega} + \left(\frac{m}{\omega'} - \frac{m}{\omega}\right)^2 - 2m\left(\frac{1}{\omega'} - \frac{1}{\omega}\right)\right].
$$

The photon has the energy $\omega$ before the scattering and $\omega'$ after. The units are those of the book: $\hbar = c = 1$. Here $m$ is again the electron mass. The energy $\omega'$ runs from $\omega/(1 + 2\omega/m)$ to $\omega$ (their eq. 86.11). The photon is scattered by the angle $\vartheta$, with $1/\omega' - 1/\omega = (1 - \cos\vartheta)/m$ (their eq. 86.8).

Take the photon energy in units of $mc^2$, $\epsilon = \omega/m$. Write $x = \omega'/\omega$ for the share of its energy that the photon keeps, and $\mu = \cos\vartheta$. With $\pi r_e^2 = (3/8)\sigma_T$, the cross section per unit $x$ is

$$
\frac{d\sigma}{dx} = \frac{3\sigma_T}{8\epsilon}\left(x + \frac{1}{x} - 1 + \mu^2\right),\qquad \mu = 1 - \frac{1}{\epsilon}\left(\frac{1}{x} - 1\right).
$$

The share $x$ runs from $1/(1 + 2\epsilon)$ to 1. The function `kn_spectrum` in [compton.mojo](../../../src/am3_mojo/physics/target_gas/compton.mojo) computes $x\thinspace d\sigma/dx$ in units of $\sigma_T$. The integral over $x$ is the total cross section $\sigma_\mathrm{KN}$:

$$
\sigma_\mathrm{KN} = \frac{3\sigma_T}{4}\left[\frac{1 + \epsilon}{\epsilon^3}\left(\frac{2\epsilon(1 + \epsilon)}{1 + 2\epsilon} - \ln(1 + 2\epsilon)\right) + \frac{\ln(1 + 2\epsilon)}{2\epsilon} - \frac{1 + 3\epsilon}{(1 + 2\epsilon)^2}\right].
$$

It equals eq. 86.16 of [Berestetskii, Lifshitz & Pitaevskii](https://doi.org/10.1016/C2009-0-24486-2), whose variable is $2\epsilon$ in this frame (their eq. 86.19). For $\epsilon \ll 1$, it is the Thomson cross section $\sigma_T$ (their eq. 86.17). For $\epsilon \gg 1$, it falls as $(3\sigma_T/8\epsilon)(\ln 2\epsilon + 1/2)$ (their eq. 86.18).

### Energy of the photon and of the electron

A scattered photon keeps its number. It gives the energy $\epsilon(1 - x)$ to the electron, which leaves the gas with the Lorentz factor $\gamma = 1 + \epsilon(1 - x)$. For $\epsilon \ll 1$, the photon loses the share $\epsilon$ of its energy per scattering, on average:

$$
\lim_{\epsilon \to 0}\frac{1}{\epsilon\thinspace\sigma_T}\int_{1/(1 + 2\epsilon)}^{1}(1 - x)\thinspace\frac{d\sigma}{dx}\thinspace dx = 1.
$$

So in the Thomson limit, the photons lose energy at the rate $-d\epsilon/dt = \epsilon^2\sigma_Tn_ec$.

The cross section holds for an electron at rest. So the photons must be far above the thermal energy of the gas, $\epsilon \gg k_BT/m_ec^2$, where $T$ is the temperature of the gas. am3_mojo leaves out the energy that softer photons gain from the gas electrons (thermal Comptonization). It leaves out induced scattering, the scattering that the photons of the final state stimulate. It also leaves out double Compton scattering, in which the electron emits a second photon. This process is smaller by a factor of order $\alpha$.

The scattering changes the direction of a photon. The photons of the simulation are isotropic, so this changes nothing in the box. But a region whose Thomson depth $n_e\sigma_TR$ is above 1 holds its photons for longer than $R/c$. am3_mojo does not change the escape of the photons: the model holds while the Thomson depth is below 1.

## Pair production by the photons

### Cross section on the protons

A photon of more than twice the rest energy of an electron makes an $\mathrm{e}^+\mathrm{e}^-$ pair in the Coulomb field of a proton, $\gamma\mathrm p\to\mathrm p\thinspace\mathrm e^+\mathrm e^-$. [Berestetskii, Lifshitz & Pitaevskii](https://doi.org/10.1016/C2009-0-24486-2) give the cross section of Bethe & Heitler, differential in the energy of the positron (their eq. 94.2). For a charge $Z = 1$, with all energies and momenta in units of $mc^2$ and $m{c}$:

$$
\frac{d\sigma}{dE_+} = \alpha r_e^2\thinspace\frac{p_+p_-}{k^3}\left[-\frac{4}{3} - 2E_+E_-\frac{p_+^2 + p_-^2}{p_+^2p_-^2} + \frac{l_+E_-}{p_+^3} + \frac{l_-E_+}{p_-^3} - \frac{l_+l_-}{p_+p_-} + L\left(\frac{k^2}{p_+^3p_-^3}\left(E_+^2E_-^2 + p_+^2p_-^2\right) - \frac{8}{3}\frac{E_+E_-}{p_+p_-} - \frac{k}{2p_+p_-}\left(\frac{E_+E_- - p_+^2}{p_+^3}l_+ + \frac{E_+E_- - p_-^2}{p_-^3}l_- + \frac{2kE_+E_-}{p_+^2p_-^2}\right)\right)\right].
$$

The photon has the energy $k$. The positron has the total energy $E_+$ and the momentum $p_+ = (E_+^2 - 1)^{1/2}$. The electron has $E_- = k - E_+$ and $p_- = (E_-^2 - 1)^{1/2}$: the proton takes momentum but no energy. The three logarithms are

$$
l_\pm = 2\ln(E_\pm + p_\pm),\qquad L = 2\ln\frac{E_+E_- + p_+p_- + 1}{k}.
$$

The book writes them as $l_\pm = \ln[(E_\pm + p_\pm)/(E_\pm - p_\pm)]$ and $L = \ln[(E_+E_- + p_+p_- + 1)/(E_+E_- - p_+p_- + 1)]$, and it collects the terms of $L$ in another order. The function `bh_pair_spectrum` in [pair_production.mojo](../../../src/am3_mojo/physics/target_gas/pair_production.mojo) computes $d\sigma/dE_+$ in units of $\alpha r_e^2$. The cross section is symmetric in $E_+$ and $E_{-}$.

The form is the Born approximation for a point charge that no electrons screen. The gas is fully ionized, so its protons are bare. The Born approximation needs $Z\alpha/v_\pm \ll 1$ (their text after eq. 94.2). Here $v_\pm$ are the speeds of the positron and the electron in units of $c$. So it fails right at the threshold, where the pair is slow (their p. 411). Elsewhere, the Coulomb corrections are of order $(\alpha Z)^2$: below 0.1% for hydrogen. am3_mojo leaves them out, with the radiative corrections of order $\alpha$.

The integral over $E_+$ from 1 to $k - 1$ is the total cross section $\sigma_p$. Far above the threshold, [Berestetskii, Lifshitz & Pitaevskii](https://doi.org/10.1016/C2009-0-24486-2) give it as (their eq. 94.6)

$$
\sigma_p = \frac{28}{9}\alpha r_e^2\left(\ln 2k - \frac{109}{42}\right).
$$

[Maximon (1968)](https://doi.org/10.6028/jres.072B.011) gives two series for the total cross section at any energy. The first series holds near the threshold. This page takes it up to $k = 4$. Its parameter $\rho$ is 0 at the threshold:

$$
\sigma_p = \alpha r_e^2\thinspace\frac{2\pi}{3}\left(\frac{k - 2}{k}\right)^3\left(1 + \frac{\rho}{2} + \frac{23}{40}\rho^2 + \frac{11}{60}\rho^3 + \frac{29}{960}\rho^4\right),\qquad \rho = \frac{2k - 4}{2 + k + 2\sqrt{2k}}.
$$

The second series holds above $k = 4$:

$$
\sigma_p = \alpha r_e^2\left[\frac{28}{9}\ln 2k - \frac{218}{27} + \left(\frac{2}{k}\right)^2\left(6\ln 2k - \frac{7}{2} + \frac{2}{3}\ln^3 2k - \ln^2 2k - \frac{\pi^2}{3}\ln 2k + 2\zeta(3) + \frac{\pi^2}{6}\right) - \left(\frac{2}{k}\right)^4\left(\frac{3}{16}\ln 2k + \frac{1}{8}\right) - \left(\frac{2}{k}\right)^6\left(\frac{29}{2304}\ln 2k - \frac{77}{13824}\right)\right].
$$

Here $\zeta$ is the Riemann zeta function. These are his eqs. 10 and 12 (his p. 81). His unit of the cross section is $Z^2\alpha r_e^2$ (his eq. 2), which is $\alpha r_e^2$ for a proton. The expansion parameter $\rho$ is that of his eq. 8, $\rho = 2\eta/(1 + \sqrt{1 - \eta^2})$, with the $\eta = (k - 2)/(k + 2)$ of his eq. 7 (his p. 80).

The module [target_gas.py](target_gas.py) compares both series with the integral of the differential cross section above: they agree to $1.1 \times 10^{-4}$ from $k$ = 2.01 to $10^5$. The largest difference is at $k = 4$, where this page ends the first series. There, the first series is $1.04 \times 10^{-4}$ below the integral, and the second series is $4.7 \times 10^{-5}$ above it. Maximon gives the errors $-1.1 \times 10^{-4}$ and $+4.4 \times 10^{-5}$ there (his p. 81). For $k \le 3$ and $k \ge 5$, the series and the integral agree to $10^{-5}$. The first two terms of the second series are eq. 94.6.

### The same cross section in AM³'s Bethe–Heitler process

AM³'s Bethe–Heitler process, $\mathrm p\gamma\to\mathrm p\thinspace\mathrm e^+\mathrm e^-$ on the photons of the source, is this process in the frame of a fast proton. There, a photon of the source has the energy $k$. The code boosts the pair from this frame to the frame of the source. So it needs the cross section in the energy and in the angle of the electron. The function `bh_sigma_W` in [electrons.mojo](../../../src/am3_mojo/physics/proton_gamma/electrons.mojo) computes this cross section, $W(k, E_-, \xi)$, in units of $\alpha r_e^2/2$. Here $\xi$ is the cosine of the angle between the electron and the photon.

Eq. 94.1 of [Berestetskii, Lifshitz & Pitaevskii](https://doi.org/10.1016/C2009-0-24486-2) is the same cross section in the directions of both particles. So $W$ is its integral over the direction of the positron. The pairs in the gas need no boost, because the protons of the gas are at rest. So `bh_pair_spectrum` has no angle. The integral of $W$ over the angle is the spectrum above, at $E_+ = k - E_-$:

$$
\frac{\alpha r_e^2}{2}\int_{-1}^{1} W(k, E_-, \xi)\thinspace d\xi = \frac{d\sigma}{dE_+}.
$$

The module [target_gas.py](target_gas.py) integrates eq. 94.1 over the directions of both particles. The result agrees with the spectrum above to $10^{-10}$ at 10 points from $k$ = 2.01 to 20.

The AM³ paper ([Klinger et al.](https://arxiv.org/abs/2312.13371)) gives the rate of the pairs the factor $3\alpha\sigma_Tc/(16\pi)$. This is $c\thinspace\alpha r_e^2/2$, the unit of $W$ times $c$ (`k_inj_rate` in `electrons.mojo`). The docstring of [pair_production.mojo](../../../src/am3_mojo/physics/target_gas/pair_production.mojo) says why the two functions stay apart.

### Cross section on the electrons

A photon also makes a pair in the field of a gas electron, $\gamma\mathrm e\to\mathrm e\thinspace\mathrm e^+\mathrm e^-$. This is triplet pair production on an electron at rest, with the threshold $k = 4$. am3_mojo takes its total cross section $\sigma_e$ from the tables of the [triplet page](../triplet/README.md#cross-section), at the photon energy $k$. So the photons of energy $k$ make pairs at the rate

$$
\frac{1}{t_\mathrm{pair}} = c\left[n_p\thinspace\sigma_p(k) + n_e\thinspace\sigma_e(k)\right].
$$

Here $t_\mathrm{pair}$ is the mean time in which a photon makes a pair. Far above the threshold, $\sigma_e$ comes close to $\sigma_p$. Near the threshold, it is far below.

am3_mojo makes two approximations for the pairs on the electrons. First, the pair takes the Bethe–Heitler spectrum at the same photon energy, with the whole energy of the photon. Second, the electron that was hit stays in the gas.

In fact, the three leptons move together at the threshold (see [Kinematics](../triplet/README.md#kinematics) on the triplet page). Each then has a third of the total energy $k + 1$, so its Lorentz factor is 5/3. The electron that was hit thus takes the kinetic energy 2/3, which is 1/6 of the photon's energy. Far above the threshold, it takes a share of order $1/{k}$. Near the threshold, the exchange between the two electrons also changes the spectrum.

The gas is hydrogen: am3_mojo leaves out the pair production on helium and on heavier nuclei.

## On the grid

### Bremsstrahlung on the grid

The lepton grid and the photon grid of the code (`AM3Arrays` in [arrays.mojo](../../../src/am3_mojo/model/arrays.mojo)) have the same step $\Delta$ = 0.1 in $\ln\gamma$ and in $\ln\epsilon$. The lepton bin $i$ is at $\gamma_i = e^{i\Delta}$, and the photon bins are at whole powers of $e^{\Delta}$ too.

The function `brems_kernel` in [bremsstrahlung.mojo](../../../src/am3_mojo/physics/target_gas/bremsstrahlung.mojo) builds the emission of one $\mathrm{e}^\pm$ of each lepton bin $i$ into each photon bin $k$. Here $k$ is a number and not a photon energy. Write $K_{ki}$ for this kernel, which is for one charge of the gas per cm³, a proton or an electron. The lepton bin $i$ has the Lorentz factor $\gamma_i$, and the photon bin $k$ has the photon energy $\epsilon_k$. The cross section ends at the cut $\epsilon = \gamma_i - 1$, where $\gamma_f = 1$. A photon bin whose upper edge lies below the cut takes the cross section at its energy $\epsilon_k$:

$$
K_{ki} = c\thinspace\frac{d\sigma}{d\ln\epsilon}(\gamma_i, \epsilon_k).
$$

The bin of the cut takes the energy of its photons below the cut, as photons of the energy $\epsilon_k$:

$$
K_{ki} = \frac{c}{\epsilon_k\Delta}\int_{\ln\epsilon_k - \Delta/2}^{\ln(\gamma_i - 1)}\epsilon\thinspace\frac{d\sigma}{d\ln\epsilon}(\gamma_i, \epsilon)\thinspace d\ln\epsilon.
$$

The photons of this bin carry the most energy. For comparison, take the cross section at the bin energy for every bin whose energy is below the cut. For $\gamma$ from $10^3$ to $10^8$, the loss is then 2% to 4% below the closed form of the [energy loss](#energy-loss). One $\mathrm{e}^\pm$ of bin $i$ emits $(n_p + n_e)\thinspace K_{ki}$ photons per unit time and per unit $\ln\epsilon$ into bin $k$. The $\mathrm{e}^\pm$ lose the energy of the photons that they emit:

$$
-\frac{1}{\gamma_i}\frac{d\gamma_i}{dt} = \frac{(n_p + n_e)\Delta}{\gamma_i}\sum_k\epsilon_kK_{ki}.
$$

So the photons get exactly the energy that the $\mathrm{e}^\pm$ lose. am3_mojo leaves out free-free absorption, the inverse of bremsstrahlung. The struct `TargetGas` in [target_gas.mojo](../../../src/am3_mojo/physics/target_gas/target_gas.mojo) scales the loss and the photons with the sum $n_p + n_e$.

The grid loss ends at the cut, $\gamma_f = 1$, where eq. 3.1 ends. The closed form of the [energy loss](#energy-loss) takes $u$ up to 1, as eq. 3.53 does. Between the cut and $u = 1$, the logarithm of eq. 3.1 falls below 1/2, and the integral of the cross section over this range is negative. So the grid loss is above the closed form by a term that falls as $1/\gamma$:

$$
\lim_{\gamma \to \infty}\gamma\left[\int_0^{1 - 1/\gamma}P(u)\left(\ln\frac{2\gamma(1 - u)}{u} - \frac{1}{2}\right)du - \ln 2\gamma + \frac{1}{3}\right] = \frac{3}{2} - \ln 2.
$$

For $n_e = n_p$, the closed form is eq. 3.53. Compare the integral of eq. 3.1 up to the cut with it. The integral exceeds eq. 3.53 by 2.8% at $\gamma$ = 10 and by 0.16% at $\gamma$ = 100.

### Coulomb losses on the grid

The method `TargetGas.set_density` in [target_gas.mojo](../../../src/am3_mojo/physics/target_gas/target_gas.mojo) evaluates the function `coulomb_loss` at the grid energies of the protons and the $\mathrm{e}^\pm$, with the electron density $n_e$. Without electrons in the gas, am3_mojo has no Coulomb loss, whatever $n_p$ is. The lepton bin 0 ($\gamma = 1$) has no loss. AM³'s solver keeps the lepton bins 0 and 1 empty.

### Compton scattering on the grid

The function `compton_kernels` in [compton.mojo](../../../src/am3_mojo/physics/target_gas/compton.mojo) integrates the cross section over $\ln x$ for the photons of each bin $j$, of energy $\epsilon_j$. A node of this quadrature stands for photons that keep the share $x$ of their energy. The grid has the energies $\epsilon_j e^{-m\Delta}$, where $m$ is now a whole number and not a mass. Take the $m$ with $e^{-(m + 1)\Delta} \lt x \le e^{-m\Delta}$. The photons of the node go to the bins $j - m$ and $j - m - 1$. The lower bin gets the share $s$, here not a squared mass:

$$
s = \frac{e^{-m\Delta} - x}{e^{-m\Delta}\left(1 - e^{-\Delta}\right)}.
$$

The upper bin gets the rest. These shares keep the number of the photons and their energy:

$$
(1 - s)\thinspace e^{-m\Delta} + s\thinspace e^{-(m + 1)\Delta} = x.
$$

The recoil electron of the node has the Lorentz factor $\gamma = 1 + \epsilon_j(1 - x)$. The function `deposit_lepton_row` in [lepton_deposit.mojo](../../../src/am3_mojo/model/lepton_deposit.mojo) gives it to the two lepton bins around $\gamma$, again with the shares that keep the number and the energy. So the electrons get exactly the energy that the photons lose.

Photons that stay in their bin are neither removed nor added. The photons of bin $j$ leave it at the rate $n_ec\thinspace\sigma_\mathrm{out}$, where $\sigma_\mathrm{out}$ counts each node with $s$ for $m = 0$ and with 1 for $m \ge 1$. For $\epsilon \ll 1$, a scattering moves a photon by far less than one bin, and every node has $m = 0$. Then the shares give the mean loss of the Thomson limit:

$$
s\left(1 - e^{-\Delta}\right) = 1 - x\quad\text{at}\quad m = 0.
$$

Each photon that moves down one bin loses the share $1 - e^{-\Delta}$ of its energy. So the photons lose the energy $n_ec\int(1 - x)\thinspace(d\sigma/dx)\thinspace dx$ per unit time and per unit of their energy, the loss of the [cross section](#energy-of-the-photon-and-of-the-electron). The method `AM3.get_t_photon_gas_compton` in [am3class.mojo](../../../src/am3_mojo/api/am3class.mojo) returns the time between two scatterings, $1/(n_e\sigma_\mathrm{KN}c)$, not the time in which a photon leaves its bin.

AM³'s solver keeps the lepton bins 0 and 1 empty. So `deposit_lepton_row` leaves out the shares of these two bins: these electrons stay in the gas, and their energy leaves the simulation. A recoil electron below the lepton bin 1 ($\gamma \lt e^{\Delta}$ = 1.105, a kinetic energy of 54 keV) is left out whole. One between the bins 1 and 2 ($\gamma \lt e^{2\Delta}$ = 1.221, a kinetic energy of 113 keV) is left out in part. The photons below $\epsilon$ = 0.288 make only electrons below the bin 1.

While the gas annihilation acts, the electrons that cool below the grid join a store of cold electrons. The [page of the annihilation in the gas](../gas_annihilation/README.md#the-cold-electrons-and-positrons) describes this store. The recoil electrons must not join it, because they come out of the gas, and the gas keeps its density $n_e$. So the step follows them apart, as the density `P_recoil_ele` in [particles.mojo](../../../src/am3_mojo/model/particles.mojo). This density is a part of the electrons, and `AM3.get_electrons` holds it too.

The recoils that cool below the grid go back to the gas. The method `SimulationManager.Calc_Lep` in [manager.mojo](../../../src/am3_mojo/simulation/manager.mojo) takes them out of the feed of the cold electrons. The setter `AM3.set_current_densities_electrons` keeps in each bin at most the set electrons as recoils.

Without this rule, the scatterings make electrons. Take a closed box with $n_e = 10^8$ cm⁻³ and a photon line at 418 keV. Its cold electrons then reach three times $n_e$ after $10^5$ s. With the rule, they stay at 0, because no other process of the box makes electrons.

### Pair production on the grid

The function `pair_kernel` in [pair_production.mojo](../../../src/am3_mojo/physics/target_gas/pair_production.mojo) integrates $d\sigma/dE_+$ for the photons of each bin above $k = 2$, where $k$ is again the photon energy. The nodes are in $y = \ln(E_+ - 1)$, from $E_+ - 1 = 10^{-4}\min(1, k/2 - 1)$ to $E_+ = k/2$. The cross section is symmetric, so each node stands for a positron at $E_+$ and for one at $k - E_+$. The part below the lower limit is less than $10^{-5}$ of the cross section.

The function `deposit_lepton_row` gives each positron to the two lepton bins around its energy. The sum of the nodes is the total cross section $\sigma_p$ of the bin. So the pairs of a photon on a proton carry exactly the photon's energy, up to the shares of the lepton bins 0 and 1. The function `deposit_lepton_row` leaves these out, as for the recoil electrons. The positrons that cool below the grid annihilate at rest, and make the 511 keV line: see [the page of the annihilation in the gas](../gas_annihilation/README.md).

The method `TripletPairProduction.sigma_on_photon_grid` in [triplet.mojo](../../../src/am3_mojo/physics/electron_gamma/triplet.mojo) computes the cross section $\sigma_e$ on the grid from the triplet tables. The method `TargetGas.pair_density` in [target_gas.mojo](../../../src/am3_mojo/physics/target_gas/target_gas.mojo) gives the density $n_p + n_e\thinspace\sigma_e/\sigma_p$, with which the kernel makes the pairs on the protons and on the electrons. The method `AM3.get_t_photon_gas_pair_production` in [am3class.mojo](../../../src/am3_mojo/api/am3class.mojo) returns $t_\mathrm{pair}$.

### In a time step

The methods `AM3.set_pp_target_proton_density` and `AM3.set_target_electron_density` in [am3class.mojo](../../../src/am3_mojo/api/am3class.mojo) set the densities $n_p$ and $n_e$ of the gas in cm⁻³. Both densities are 0 by default, and `AM3.get_target_electron_density` returns $n_e$. For neutral ionized hydrogen, set both densities to the same value. When the sum $n_p + n_e$ is above 0, bremsstrahlung acts, and the photons make pairs. When $n_e$ is above 0, the Coulomb losses and the Compton scattering of the photons act.

The methods `AM3.set_process_bremsstrahlung`, `AM3.set_process_coulomb_losses`, `AM3.set_process_gas_compton` and `AM3.set_process_gas_pair_production` switch the four processes on and off. All four are on by default. The methods `AM3.set_process_bremsstrahlung_emission` and `AM3.set_process_bremsstrahlung_cooling` switch the photons and the loss of bremsstrahlung. The method `AM3.set_process_gas_compton_emission` switches the recoil electrons, and `AM3.set_process_gas_pair_production_emission` switches the pairs.

A step computes the scattered photons, the recoil electrons and the pairs from the photons at its start. The photons lose those that leave their bins and those that make pairs within the step. So a step keeps the number of the scattered photons to first order in the share of the photons that scatter in it. The docstring of `TargetGas` in [target_gas.mojo](../../../src/am3_mojo/physics/target_gas/target_gas.mojo) names the methods of a step and the units of their rates.

The getters return the products as components:

- `AM3.get_photons_bremsstrahlung` returns the bremsstrahlung photons.
- `AM3.get_photons_gas_compton` returns the scattered photons that enter a bin.
- `AM3.get_pairs_target_gas` returns the recoil electrons and the pairs, which the solver evolves with the other $\mathrm{e}^\pm$.
- `AM3.get_photons_target_gas_pairs_syn` and `AM3.get_photons_target_gas_pairs_compton` return the synchrotron and inverse-Compton photons of this component.

The methods `AM3.get_t_pair_bremsstrahlung`, `AM3.get_t_pair_coulomb` and `AM3.get_t_proton_coulomb` return the loss times of the $\mathrm{e}^\pm$ and the protons.
