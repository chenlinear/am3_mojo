# Pairs from photons in the magnetic field

In a magnetic field, a photon of high energy can turn into an electron and a positron, $\gamma \to \mathrm e^+\mathrm e^-$. A free photon cannot do this, because a pair of its energy has less than its momentum. The field takes the rest of the momentum. The process is the counterpart of the synchrotron emission in the quantum regime. There, an electron or a positron ($\mathrm e^\pm$) gives a large share of its energy to a single photon.

This page starts from the rate of [Elkina et al. (2011)](https://arxiv.org/abs/1010.4528), which is also that of the book of [Berestetskii, Lifshitz & Pitaevskii](https://doi.org/10.1016/C2009-0-24486-2) (their §91). From it, the page derives the rate, the spectrum and the pairs of a time step that the Mojo code uses. It names the struct and the functions of the code. From §90 of the book, it then derives the energy that the $\mathrm e^\pm$ lose in the quantum regime. The module [magnetic_pairs.py](magnetic_pairs.py) checks every step: `.venv/bin/python tests/literature_checks/common/run.py magnetic_pairs`.

## The rate in a constant field

### Spectrum of the pair

Take a photon of the energy $\varepsilon_\gamma$ in a magnetic field $B$. The angle between its direction and the field is $\theta$. The pairs depend on one number, the quantum parameter $\chi_\gamma$ of the photon (eq. 2 of [Elkina et al.](https://arxiv.org/abs/1010.4528) without an electric field):

$$
\chi_\gamma = \epsilon\thinspace b\sin\theta,\qquad \epsilon = \frac{\varepsilon_\gamma}{m_ec^2},\qquad b = \frac{B}{B_\mathrm{cr}},\qquad B_\mathrm{cr} = \frac{m_e^2c^3}{e\hbar} = 4.414 \times 10^{13}\ \mathrm{G}.
$$

Here $m_e$ is the electron mass, $e$ is the elementary charge, $c$ is the speed of light, and $\hbar$ is the reduced Planck constant. The energy $\epsilon$ is that of the photon in units of $m_ec^2$, and $b$ is the field in units of the critical field $B_\mathrm{cr}$. The critical field is the one in which the quantum of an electron's gyration, $\hbar eB/(m_ec)$, equals the electron's rest energy. [Elkina et al.](https://arxiv.org/abs/1010.4528) give the rate $W$ at which a photon makes pairs, per unit energy $\varepsilon_e$ of the electron (their eq. 3):

$$
\frac{dW}{d\varepsilon_e} = \frac{\alpha m_e^2c^4}{\hbar\varepsilon_\gamma^2}\left[\int_x^\infty\mathrm{Ai}(t)\thinspace dt + \left(\frac{2}{x} - \chi_\gamma\sqrt{x}\right)\mathrm{Ai}'(x)\right],\qquad x = \left(\frac{\chi_\gamma}{\chi_e\chi_e'}\right)^{2/3}.
$$

Here $\alpha$ is the fine-structure constant, $\mathrm{Ai}$ is the Airy function, $\mathrm{Ai}'$ is its derivative, and $x$ is their argument. The electron has the quantum parameter $\chi_e = \chi_\gamma\varepsilon_e/\varepsilon_\gamma$, and the positron has the rest, $\chi_e' = \chi_\gamma - \chi_e$. This is eq. 91.8 of [Berestetskii, Lifshitz & Pitaevskii](https://doi.org/10.1016/C2009-0-24486-2) (p. 387). It is the rate of unpolarized photons, so am3_mojo leaves out the polarization of the synchrotron photons. The equation holds in fields far below $B_\mathrm{cr}$ and for pairs whose two particles move almost at the speed of light. Near the threshold, the rate is smaller, which matters only in fields above about 0.1 $B_\mathrm{cr}$ ([Story & Baring 2014](https://arxiv.org/abs/1406.2767), their Sec. 2).

### The same spectrum with Bessel functions

The modified Bessel functions $K_\nu$ of the order $\nu$, at the argument $\xi$, replace the Airy function:

$$
\mathrm{Ai}(x) = \frac{1}{\pi}\sqrt{\frac{x}{3}}\thinspace K_{1/3}(\xi),\qquad \mathrm{Ai}'(x) = -\frac{x}{\sqrt{3}\thinspace\pi}\thinspace K_{2/3}(\xi),\qquad \xi = \frac{2}{3}x^{3/2}.
$$

With $d\xi = \sqrt{x}\thinspace dx$, the integral of $\mathrm{Ai}$ from $x$ is the integral of $K_{1/3}$ from $\xi$, divided by $\sqrt{3}\thinspace\pi$. Let $\epsilon_+$ and $\epsilon_-$ be the energies of the positron and the electron in units of $m_ec^2$, with $\epsilon_+ + \epsilon_- = \epsilon$. The code takes the logarithm $v$ of their ratio as the variable. The product $p$ of their shares of the energy is then:

$$
v = \ln\frac{\epsilon_+}{\epsilon_-},\qquad p = \frac{\epsilon_+\epsilon_-}{\epsilon^2} = \frac{1}{4\cosh^2(v/2)},\qquad \left\vert\frac{d\epsilon_-}{dv}\right\vert = \epsilon\thinspace p.
$$

In these variables, $x^{3/2} = 1/(\chi_\gamma p)$, and eq. 3 becomes:

$$
\frac{dW}{dv} = \frac{\alpha m_ec^2}{\sqrt{3}\thinspace\pi\hbar\thinspace\epsilon}\left[(1 - 2p)\thinspace K_{2/3}(\xi) + p\int_\xi^\infty K_{1/3}(t)\thinspace dt\right],\qquad \xi = \frac{2}{3\chi_\gamma p}.
$$

If the electron and the positron change places, $v \to -v$, the spectrum does not change.

### Limits of the total rate

[Elkina et al.](https://arxiv.org/abs/1010.4528) give the total rate for small and for large $\chi_\gamma$ (their eqs. 6a and 6b):

$$
W \approx 0.23\thinspace\frac{\alpha m_e^2c^4}{\hbar\varepsilon_\gamma}\thinspace\chi_\gamma e^{-8/(3\chi_\gamma)}\quad(\chi_\gamma \ll 1),\qquad W \approx 0.38\thinspace\frac{\alpha m_e^2c^4}{\hbar\varepsilon_\gamma}\thinspace\chi_\gamma^{2/3}\quad(\chi_\gamma \gg 1).
$$

The integral of $dW/d{v}$ over $v$ has both limits. The factor 0.23 is $3\sqrt{3}/(16\sqrt{2})$ (eq. 91.11 of [Berestetskii, Lifshitz & Pitaevskii](https://doi.org/10.1016/C2009-0-24486-2), p. 388). The exponential function shuts the process off at small $\chi_\gamma$.

## Photons of all directions

The photons of the code have no preferred direction. So the code takes the average over the directions, with $\mu = \cos\theta$. The quantum parameter of a photon that moves across the field is $\chi_\perp = \epsilon b$. Let $z = \xi\sin\theta$ be the value of $\xi$ for such a photon. Only the two functions of $\xi$ depend on the direction. The average of $K_{2/3}$ is $\bar K$, and that of the integral of $K_{1/3}$ is $\bar I$:

$$
\bar K(z) = \int_0^1K_{2/3}\negthinspace\left(\frac{z}{\sin\theta}\right)d\mu = \int_0^\infty\frac{K_{2/3}(z\cosh u)}{\cosh^2u}\thinspace du,
$$

$$
\bar I(z) = \int_0^1\left[\int_{z/\sin\theta}^\infty K_{1/3}(t)\thinspace dt\right]d\mu = z\int_0^\infty K_{1/3}(z\cosh u)\left(\cosh u - \frac{1}{\cosh u}\right)du.
$$

The second forms have the variable $u$ with $\mu = \tanh u$, so $1/\sin\theta = \cosh u$ and $d\mu = du/\cosh^2u$. The second form of $\bar I$ also follows from an integration by parts. The function `mean_k13_integral` in [pair_production.mojo](../../../src/am3_mojo/physics/magnetic_field/pair_production.mojo) computes it.

The average $\bar K$ has a closed form. With $y = z\cosh u$, the factor $1/\cosh^2u$ is $z^2/y^2$. The recurrence relation of the Bessel functions is $K_{\nu+1}(y) - K_{\nu-1}(y) = (2\nu/y)\thinspace K_\nu(y)$ ([DLMF 10.29.1](https://dlmf.nist.gov/10.29.E1)). Applied twice, it takes the factor $1/y^2$ away:

$$
\frac{K_{2/3}(y)}{y^2} = \frac{9}{40}\thinspace K_{8/3}(y) - \frac{9}{8}\thinspace K_{4/3}(y) + \frac{9}{10}\thinspace K_{2/3}(y).
$$

The integral of each term over $u$ is the square of a Bessel function ([DLMF 10.32.17](https://dlmf.nist.gov/10.32.E17) with two equal orders):

$$
\int_0^\infty K_{2\nu}(z\cosh u)\thinspace du = \frac{1}{2}\thinspace K_\nu^2(z/2).
$$

So the average is

$$
\bar K(z) = \frac{9z^2}{80}\left[K_{4/3}^2(z/2) - 5\thinspace K_{2/3}^2(z/2) + 4\thinspace K_{1/3}^2(z/2)\right].
$$

The function `mean_k23` in [specfun.mojo](../../../src/am3_mojo/utils/specfun.mojo) computes this form. The code takes $\bar K$ and $\bar I$ from tables. Below the tables, it takes their limits for $z \to 0$ (`XI_MIN` in [pair_production.mojo](../../../src/am3_mojo/physics/magnetic_field/pair_production.mojo)). So the code computes this rate for photons of any $\chi_\perp$.

A photon of the energy $\epsilon$ then makes a pair at the rate

$$
\frac{1}{t_\mathrm{pair}} = \frac{2\alpha m_ec^2}{\sqrt{3}\thinspace\pi\hbar\thinspace\epsilon}\int_0^\infty\left[(1 - 2p)\thinspace\bar K(z) + p\thinspace\bar I(z)\right]dv,\qquad z = \frac{2}{3\chi_\perp p} = \frac{8\cosh^2(v/2)}{3\chi_\perp}.
$$

Here $t_\mathrm{pair}$ is the mean time until a photon makes a pair. The factor 2 stands for the negative $v$. The rate is the field times a function $T$ of $\chi_\perp$ alone:

$$
\frac{1}{t_\mathrm{pair}} = \frac{\alpha m_ec^2}{\hbar}\thinspace b\thinspace T(\chi_\perp) = 1.283 \times 10^5\ \mathrm{s}^{-1}\thinspace\frac{B}{1\ \mathrm{G}}\thinspace T(\chi_\perp).
$$

| $\chi_\perp$ | 0.1 | 0.2 | 0.5 | 1 | 3 | 10 | 100 | $10^4$ |
|---|---|---|---|---|---|---|---|---|
| $T(\chi_\perp)$ | $1.36 \times 10^{-13}$ | $1.11 \times 10^{-7}$ | $4.50 \times 10^{-4}$ | $7.56 \times 10^{-3}$ | 0.0490 | 0.0828 | 0.0619 | 0.0148 |

A photon has $\chi_\perp = 1$ when $\varepsilon_\gamma B$ is $2.26 \times 10^{19}$ eV G. The process sets in sharply. In a field of $10^4$ G, a photon of $\chi_\perp$ = 0.1 (0.23 PeV) lives for 1.6 hours, and one of $\chi_\perp$ = 0.2 (0.45 PeV) lives for 7 ms.

## On the grid

The method `MagneticPairs.initialize_kernels` in [pair_production.mojo](../../../src/am3_mojo/physics/magnetic_field/pair_production.mojo) integrates the rate over $v$ for the photons of each bin $j$, which have the energy $\epsilon_j$. The integral ends where the particle of the lower energy is at rest. So photons below $2\thinspace m_ec^2$ make no pairs. The function `deposit_lepton` in [lepton_deposit.mojo](../../../src/am3_mojo/model/lepton_deposit.mojo) gives the electrons to the lepton bins (see [Compton scattering on the grid](../target_gas/README.md#compton-scattering-on-the-grid) on the target gas page).

Write $K_{lj}$ for the rate at which a photon of the bin $j$ makes electrons in the lepton bin $l$. The electrons then have the source

$$
\epsilon_lQ(\epsilon_l) = \sum_jK_{lj}\thinspace\epsilon_jN_\gamma(\epsilon_j),\qquad \sum_lK_{lj} = \frac{1}{t_\mathrm{pair}(\epsilon_j)},\qquad \sum_l2\epsilon_lK_{lj} = \frac{\epsilon_j}{t_\mathrm{pair}(\epsilon_j)}.
$$

Here $\epsilon_l$ is the energy of the lepton bin $l$, and $N_\gamma$ is the density of the photons per unit energy. The source $Q$ is the number of electrons per unit energy, volume and time. The positrons have the same source. So each photon that is lost leaves one electron and one positron, which together have its energy.

## In a time step

A time step has the length $\Delta t$ and starts at the time $t$. Within it, AM³ takes the source $S$ and the loss rate $1/\tau$ of the photons as constant. The rate $1/\tau$ includes $1/t_\mathrm{pair}$ and the losses to all other processes. The density at the end of the step is then (eq. B75 of [Klinger et al. 2024](https://arxiv.org/abs/2312.13371), who write $\epsilon$ for $S$ and $\alpha$ for $1/\tau$):

$$
N_\gamma(t + \Delta t) = N_\gamma(t)\thinspace e^{-\Delta t/\tau} + S\tau\left(1 - e^{-\Delta t/\tau}\right).
$$

Photons of large $\chi_\perp$ live much shorter than a step. In a field of $10^4$ G, a photon of 1 PeV lives for 3.5 μs. With the density at the start of the step, the source gives each such photon $\Delta t/t_\mathrm{pair}$ pairs. So the code takes the source $Q$ from the mean density $\bar N_\gamma$ over the step. The equation above holds for a step of any length. So the mean is, with $h = \Delta t/\tau$:

$$
\bar N_\gamma = N_\gamma(t)\thinspace\phi(h) + S\Delta t\thinspace\psi(h),\qquad \phi(h) = \frac{1 - e^{-h}}{h},\qquad \psi(h) = \frac{1 - \phi(h)}{h}.
$$

The number $h\bar N_\gamma$ is then exactly what the step loses, $N_\gamma(t) + S\Delta t - N_\gamma(t + \Delta t)$. Each of these photons leaves a pair with the probability $\tau/t_\mathrm{pair}$.

The method `MagneticPairs.Calc_Magnetic_Pairs` in [pair_production.mojo](../../../src/am3_mojo/physics/magnetic_field/pair_production.mojo) computes $\bar N_\gamma$ and $Q$. The function `_shares_of_step` there gives $\phi$ and $\psi$. The method takes $S$ and the losses to the other processes from the step before. The methods `SimulationManager.Pass_Coeff_Phot` and `SimulationManager.Pass_Coeff_Lep` in [manager.mojo](../../../src/am3_mojo/simulation/manager.mojo) add the rate $1/t_\mathrm{pair}$ and the source $Q$ to the kinetic equations. The pairs join those of $\gamma\gamma \to \mathrm e^+\mathrm e^-$. `AM3.get_pairs_magnetic` in [am3class.mojo](../../../src/am3_mojo/api/am3class.mojo) gives them alone.

## The synchrotron photons need the quantum regime

The pairs radiate synchrotron photons, which can make pairs again. Let $\chi_e$ be the quantum parameter of an $\mathrm e^\pm$, defined as that of the photon. By default, AM³ takes the synchrotron spectrum of classical electrodynamics. Half of its power is in photons above the critical energy, which is $1.5\thinspace\chi_e$ times the energy of the $\mathrm e^\pm$. So for $\chi_e$ above 2/3, more than half of the power is in photons of more energy than the $\mathrm e^\pm$ itself.

With the pairs of these photons, the energy of the particles grows with each generation. The quantum spectrum ends at the energy of the $\mathrm e^\pm$. So the method `SimulationManager.magnetic_pairs_on` in [manager.mojo](../../../src/am3_mojo/simulation/manager.mojo) takes the pairs only with the quantum regime of the emission.

## The energy loss in the quantum regime

The $\mathrm e^\pm$ lose the energy of the photons that they emit. In the quantum regime, these photons have the spectrum of eq. 1 of [Elkina et al.](https://arxiv.org/abs/1010.4528). The integral of the photon energy over this spectrum is the power $I$ of one $\mathrm e^\pm$. The book of [Berestetskii, Lifshitz & Pitaevskii](https://doi.org/10.1016/C2009-0-24486-2) gives it in this form (eq. 90.25, p. 383):

$$
I = -\frac{\alpha m_e^2c^4\chi_e^2}{2\hbar}\int_0^\infty\frac{4 + 5\thinspace\chi_e x^{3/2} + 4\thinspace\chi_e^2x^3}{(1 + \chi_e x^{3/2})^4}\thinspace x\thinspace\mathrm{Ai}'(x)\thinspace dx.
$$

Here $\chi_e x^{3/2}$ is the energy of the photon over the energy that the $\mathrm e^\pm$ keeps. For $\chi_e \ll 1$, this is the classical power, $I_\mathrm{cl} = 2\alpha m_e^2c^4\chi_e^2/(3\hbar)$. With the $\xi$ and the form of $\mathrm{Ai}'$ above, the power becomes

$$
I = \frac{\sqrt{3}\thinspace\alpha m_e^2c^4\chi_e^2}{4\pi\hbar}\int_0^\infty\xi\thinspace K_{2/3}(\xi)\thinspace q\left(\frac{3}{2}\chi_e\xi\right)d\xi,\qquad q(a) = \frac{4 + 5a + 4a^2}{(1 + a)^4}.
$$

Like the photons, the $\mathrm e^\pm$ of the code have no preferred direction. An $\mathrm e^\pm$ of the Lorentz factor $\gamma$ that moves across the field has the quantum parameter $\chi_\perp = \gamma b$. At the angle $\theta$ to the field, it has $\chi_e = \chi_\perp\sin\theta$. With $z = \xi\sin\theta$ as above, $\chi_e\xi$ is $\chi_\perp z$, and $\chi_e^2\thinspace\xi\thinspace d\xi$ is $\chi_\perp^2z\thinspace dz$. So only $K_{2/3}$ depends on the direction, and its average is $\bar K(z)$. In the classical power, the average of $\sin^2\theta$ is 2/3. The quantum regime thus multiplies the classical loss by

$$
G(\chi_\perp) = \frac{\langle I\rangle}{\langle I_\mathrm{cl}\rangle} = \frac{9\sqrt{3}}{16\pi}\int_0^\infty z\thinspace\bar K(z)\thinspace q\left(\frac{3}{2}\chi_\perp z\right)dz.
$$

The angle brackets stand for the average over the directions.

| $\chi_\perp$ | 0.001 | 0.01 | 0.1 | 1 | 10 | 100 | $10^4$ |
|---|---|---|---|---|---|---|---|
| $G(\chi_\perp)$ | 0.995 | 0.951 | 0.682 | 0.205 | 0.0225 | $1.38 \times 10^{-3}$ | $3.24 \times 10^{-6}$ |

For $\chi_\perp \gg 1$, the power grows only as $\chi_\perp^{2/3}$ (eq. 90.27 of the book, p. 384), so $G$ falls as $\chi_\perp^{-4/3}$. The critical field grows with the square of the mass of the particle. So a heavier particle of the mass $m$ has $\chi_\perp = \gamma b\thinspace(m_e/m)^2$. The code takes the same function $G$ for it.

The struct `QuantumLoss` in [syn_cooling.mojo](../../../src/am3_mojo/physics/magnetic_field/syn_cooling.mojo) computes $G$. The method `SolverAlgorithm._syn_rate` in [solver.mojo](../../../src/am3_mojo/solver/solver.mojo) multiplies the classical loss by $G$.
