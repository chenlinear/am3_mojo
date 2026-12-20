# Neutrons from pp collisions

A proton that collides with a proton of the target gas can turn into a neutron. Neutrons also collide with the gas, where they make the same products as protons. This page writes $\mathrm{pp}$ for a collision of two protons and $\mathrm{pn}$ for a collision of a proton and a neutron.

The page starts from the neutrons that [Anticic et al. (2009)](https://arxiv.org/abs/0904.2708) (NA49) measured in $\mathrm{pp}$ collisions at a beam momentum of 158 GeV/c. The mesons and hyperons of [Anticic et al. (2010)](https://arxiv.org/abs/1004.1889) (NA49) check the number of the neutrons. The cross sections come from [Kafexhiu et al. (2014)](https://arxiv.org/abs/1406.7369) and from the review of the Particle Data Group, [PDG 2016](https://doi.org/10.1088/1674-1137/40/10/100001). From these sources, the page derives the spectrum of the neutrons, the rates of the nucleons and the kernel of the Mojo code. It also names the struct and the functions that use each result. The module [pp_neutrons.py](pp_neutrons.py) checks every step: `.venv/bin/python tests/literature_checks/common/run.py pp_neutrons`.

## Neutrons of a collision

### The measured neutrons

[Anticic et al. (2009)](https://arxiv.org/abs/0904.2708) give the number of neutrons as a function of Feynman's variable (their eq. 2, p. 1):

$$
x_F = \frac{p_L}{\sqrt{s}/2}.
$$

Here $p_L$ is the momentum of a particle along the beam, and $\sqrt{s}$ is the energy of the collision. Both are taken in the center-of-momentum frame, in which the two protons have opposite momenta. At 158 GeV/c, $\sqrt{s}$ is 17.3 GeV.

A collision has two hemispheres. The particles of $x_F \gt 0$ move along with the beam proton, and those of $x_F \lt 0$ with the target proton. Table 11 of the paper (p. 57) gives $dn/dx_{F}$ for $x_F \gt 0$. This is the number of neutrons per inelastic collision and per unit $x_F$.

am3_mojo needs the neutrons into which the beam proton turns. They differ from the measured ones in two ways. The measured neutrons include those that the collision made in pairs with antibaryons (p. 55). They leave out the neutrons from the decays of hyperons, the baryons with strange quarks (p. 16). So the page takes off the first kind and adds the second.

am3_mojo leaves out the neutrons of the other hemisphere, into which the target proton turns. They take 5 % of the beam proton's energy at 10 GeV, 0.5 % at 158 GeV/c, and less at higher energies.

### Neutrons of baryon pairs

[Anticic et al. (2009)](https://arxiv.org/abs/0904.2708) give the relative numbers of the pairs of a baryon and an antibaryon (their Table 10, p. 56). A bar marks the antiparticle:

| Pair | $\bar{\mathrm p}\mathrm n$ | $\bar{\mathrm p}\mathrm p$ | $\bar{\mathrm n}\mathrm n$ | $\bar{\mathrm n}\mathrm p$ |
|---|---|---|---|---|
| Relative number | 0.5 | 1 | 1 | 1.5 |

So the pairs hold as many neutrons as antiprotons:

$$
\frac{\mathrm n_\mathrm{pair}}{\bar{\mathrm p}} = \frac{0.5 + 1}{0.5 + 1} = 1.
$$

In this ratio and in the sums below, the symbol of a particle stands for its number per collision. The page therefore subtracts the measured antiprotons (Table 9, p. 50) from the measured neutrons at the same $x_F$.

### Neutrons of hyperon decays

The [hyperon page](../hyperons/README.md#the-spectrum-above-100-gev) gives the spectrum of the hyperons $\Lambda$ and $\Sigma^0$ together, written $\Lambda + \Sigma^0$. In its leading part $F({x})$, the beam proton turns into a hyperon. Here $x$ is the energy of the hyperon in units of the energy of the beam proton. The number of $\Lambda + \Sigma^0$ per collision in $d{x}$ is $F(x)\thinspace dx$. The other part of the spectrum makes pairs of hyperons and antihyperons, which stay out here.

Per $\Lambda + \Sigma^0$, the [decays](../hyperons/README.md#decays) of all hyperons make $N_{Y}$ = 0.730 neutrons. These have the energy $\epsilon_Y$ = 0.593, in units of the energy of the $\Lambda + \Sigma^0$. So a neutron has the mean share $z = \epsilon_Y/N_Y$ = 0.812 of the energy of its hyperon. The fit below gives this share to all of them. A neutron at $x$ then comes from a hyperon at $x/{z}$:

$$
\frac{dn}{dx} = \frac{N_Y}{z}\thinspace F\negthinspace\left(\frac{x}{z}\right).
$$

The hyperon page also relates $x$ to $x_F$. That relation turns $dn/{dx}$ into $dn/dx_{F}$. Here it takes the mass of the neutron, no momentum across the beam, and $\sqrt{s}/2$ for the momentum $p^\ast$ of the beam proton.

### The fit

The neutrons of the beam proton are the measured neutrons, less the antiprotons, plus the neutrons of the hyperon decays:

| $x_F$ | 0.1 | 0.2 | 0.3 | 0.4 | 0.5 | 0.6 | 0.75 | 0.9 |
|---|---|---|---|---|---|---|---|---|
| Measured neutrons | 0.481 | 0.407 | 0.378 | 0.325 | 0.325 | 0.293 | 0.286 | 0.215 |
| Their error [%] | 20.8 | 14.7 | 13.2 | 11.5 | 12.3 | 10.2 | 10.5 | 27.9 |
| Antiprotons | 0.0825 | 0.0277 | 0.0073 | 0.0016 | 0 | 0 | 0 | 0 |
| Neutrons of hyperon decays | 0.0489 | 0.0640 | 0.0659 | 0.0591 | 0.0466 | 0.0307 | 0.0061 | 0 |
| Neutrons of the beam proton | 0.447 | 0.443 | 0.437 | 0.383 | 0.372 | 0.324 | 0.292 | 0.215 |

The first four rows are numbers per unit $x_F$ or their errors. am3_mojo fits a straight line to the last row by least squares, with the errors of the measured neutrons. The line has the value $A$ at $x_F$ = 0 and the slope $-B$:

$$
\frac{dn}{dx_F} = A - Bx_F,\qquad A = 0.5104,\qquad B = 0.3018.
$$

The squared deviations from the line, in units of the errors, add up to $\chi^2$ = 0.63 for the eight points. The function `pp_neutron_density` in [neutrons.mojo](../../../src/am3_mojo/physics/proton_proton/neutrons.mojo) evaluates this line. The number of neutrons per collision is then:

$$
f_n = \int_0^1\frac{dn}{dx_F}\thinspace dx_F = A - \frac{B}{2} = 0.3595.
$$

If the points err independently, $f_n$ has an error of 0.015. But the errors are mainly systematic (p. 57). If all points err by one standard deviation in the same direction, $f_n$ changes by 0.041.

### Baryon number and charge

Two conserved numbers check the neutrons. Let $\nu_p$, $\nu_n$ and $\nu_Y$ be the numbers of protons, neutrons and hyperons in one hemisphere, without those of the pairs. The pairs have no baryon number, so the sum of the three must be 1:

- [Anticic et al. (2009)](https://arxiv.org/abs/0904.2708) find 1.1623 protons and 0.0386 antiprotons per collision in both hemispheres (p. 55). The pairs hold 5/3 protons per antiproton. So half of the other protons gives $\nu_p$ = 0.549.
- A line through the measured neutrons less the antiprotons gives $\nu_n$ = 0.319, without the hyperon decays.
- The leading part $F({x})$ holds 0.0487 $\Lambda + \Sigma^0$ per collision, with 1.638 hyperons for each of them. This gives $\nu_Y$ = 0.080.

These values give:

$$
\nu_p + \nu_n + \nu_Y = 0.948.
$$

The missing 0.052 compares with the 0.041 by which a common error of the neutron points changes $\nu_n$.

The charge number of a hemisphere is also 1. The protons hold $\nu_p$ of it. The rest is in the pairs, the mesons and the charged hyperons. In the pairs, $\bar{\mathrm n}\mathrm p$ has the charge number 1 and $\bar{\mathrm p}\mathrm n$ has −1, which leaves 2/3 per antiproton. The difference of the baryon number and the charge number does not hold $\nu_p$:

$$
\nu_n = \frac{1}{2}\left[\frac{2}{3}\bar{\mathrm p} + (\pi^+ - \pi^-) + (\mathrm K^+ - \mathrm K^-) + (\Sigma^+ - \Sigma^-)\right] - \nu_Y = 0.329.
$$

The bracket holds the numbers of antiprotons, charged pions $\pi^\pm$, charged kaons $\mathrm K^\pm$ and charged hyperons $\Sigma^\pm$ in both hemispheres. [Anticic et al. (2010)](https://arxiv.org/abs/1004.1889) give 3.018 $\pi^+$, 2.360 $\pi^-$, 0.2267 $\mathrm K^+$ and 0.1303 $\mathrm K^-$ per collision (p. 42). They also give 0.054 $\Sigma^+$ and 0.016 $\Sigma^-$ (p. 43). A shift of the $\pi^+$ and the $\pi^-$ by 1.5 % in opposite directions, which they consider possible (p. 44), changes $\nu_n$ by 0.040. So the charge agrees with the measured $\nu_n$ of 0.319.

### Other energies

am3_mojo takes the same line at all energies of the beam proton. This independence of the energy at a fixed $x_F$ is called Feynman scaling. [Anticic et al. (2009)](https://arxiv.org/abs/0904.2708) find it for the number of protons at $x_F$ = 0.1 to 0.3, up to $\sqrt{s}$ = 200 GeV (pp. 47 and 49). They also compare their neutrons with those of collisions of photons and protons, at a mean $\sqrt{s}$ of about 130 GeV (p. 59). For $x_F$ = 0.45 to 0.7, the two agree within 7 to 8 % (p. 62).

At larger $x_F$, the numbers fall with rising energy. The protons show the size of this decrease from $\sqrt{s}$ = 8 GeV to 63 GeV (p. 42). It is a few percent at $x_F$ = 0.75 and almost 40 % at $x_F$ = 0.90 to 0.95. The line has 21 % of its neutrons, with 41 % of their energy, above $x_F$ = 0.7. A decrease that grows linearly from zero at $x_F$ = 0.7 to 40 % at 0.9, and then stays, takes 5 % of the neutrons. These have 11 % of the energy of all neutrons.

At low energies, most inelastic collisions make a $\Delta$, a resonance that decays into a nucleon and a pion. Its superscript is its charge number. By isospin symmetry, $\mathrm{pp} \to \mathrm n\Delta^{++}$ is three times as frequent as $\mathrm{pp} \to \mathrm p\Delta^+$. A $\Delta^{++}$ always decays into $\mathrm p\pi^+$, and a $\Delta^+$ decays into $\mathrm n\pi^+$ in 1/3 of the cases. The neutrons per proton are then:

$$
\frac{1}{2}\left(\frac{3}{4} + \frac{1}{4}\cdot\frac{1}{3}\right) = \frac{5}{12}.
$$

This is 16 % more than $f_n$.

Near the threshold, a neutron cannot reach the momentum $\sqrt{s}/2$. So am3_mojo takes $x_F = p_L/p_{\max}$ with the largest momentum $p_{\max}$ of a neutron in the center-of-momentum frame. The lightest products with a neutron are those of $\mathrm{pp} \to \mathrm p\mathrm n\pi^+$. If the proton and the pion of this reaction move together, the neutron has its largest momentum:

$$
p_{\max} = \left\lbrace\frac{\left[s - (m_p + m_\pi + m_n)^2\right]\left[s - (m_p + m_\pi - m_n)^2\right]}{4s}\right\rbrace^{1/2},\qquad s = 2m_p(m_p + E_p).
$$

Here $m_p$, $m_n$ and $m_\pi$ are the masses of the proton, the neutron and the charged pion. The beam proton has the energy $E_p$. Masses and momenta are given as energies. At 158 GeV/c, $p_{\max}$ is 0.7 % less than $\sqrt{s}/2$. The function `pp_neutron_p_max` in [neutrons.mojo](../../../src/am3_mojo/physics/proton_proton/neutrons.mojo) evaluates $p_{\max}$.

### Energy of a neutron

The rapidity $y$ of a particle measures its velocity along the beam. For the energy $E$ and the momentum $p$ along the beam, it is $\ln[(E + p)/(E - p)]/2$. In a frame that moves along the beam, the rapidities of all particles shift by the same number. In the lab, the target proton has the rapidity zero, and in the center-of-momentum frame, the two protons have opposite rapidities. So this frame has half the rapidity of the beam proton, $y_\mathrm{cm}$. A neutron of the rapidity $y^\ast$ in this frame then has the energy $E_n$ in the lab:

$$
E_n = m_n\cosh(y^\ast + y_\mathrm{cm}),\qquad m_n\sinh y^\ast = x_Fp_{\max},\qquad y_\mathrm{cm} = \frac{1}{2}\ln\frac{E_p + p_p}{m_p}.
$$

Here $p_p$ is the momentum of the beam proton. These equations leave out the neutron's momentum $p_T$ across the beam, which follows that of the protons ([Anticic et al. 2009](https://arxiv.org/abs/0904.2708), p. 58). With the mean $p_T^2$ of the protons (Table 9, p. 50), $E_n$ rises by 6 % at $x_F$ = 0.1 and 158 GeV/c. The energy of all neutrons together rises by 0.8 % at 158 GeV/c, and by 5 % at $E_p$ = 10 GeV.

The neutrons take this share of the energy of the beam proton:

$$
\epsilon_n(E_p) = \int_0^1\frac{E_n}{E_p}\thinspace\frac{dn}{dx_F}\thinspace dx_F.
$$

At high energies, $E_n$ is $x_{F}E_p$, and $\epsilon_n$ is $A/2 - B/3$ = 0.1546. At lower energies, $\epsilon_n$ is larger:

| $E_p$ [GeV] | 2 | 5 | 10 | 100 | 1000 |
|---|---|---|---|---|---|
| $\epsilon_n$ | 0.257 | 0.207 | 0.186 | 0.160 | 0.155 |

## Rates of the nucleons

### Collisions of protons and neutrons

Let the gas have $n_H$ protons per unit volume. A nucleon of the energy $E$ then collides at the rate $\Gamma(E) = n_Hc\thinspace\sigma_\mathrm{inel}(E)$. Here $c$ is the speed of light, and $\sigma_\mathrm{inel}$ is the inelastic cross section. For both nucleons, am3_mojo takes the cross section of AM³'s protons. It is eq. 1 of [Kafexhiu et al. (2014)](https://arxiv.org/abs/1406.7369) in its version for the charged pions, as on the [kaon page](../kaons/README.md#the-source).

The [PDG 2016](https://doi.org/10.1088/1674-1137/40/10/100001) fits the total cross sections of $\mathrm{pn}$ and $\mathrm{pp}$ collisions (p. 9). The two fits differ by at most 1.1 % for $\sqrt{s} \ge$ 5 GeV.

By isospin symmetry, a neutron that hits a neutron makes protons as a proton that hits a proton makes neutrons. The nucleon that is hit matters little. The particles of one hemisphere hardly depend on the kind of particle that comes from the other side ([Anticic et al. 2009](https://arxiv.org/abs/0904.2708), p. 64). So am3_mojo turns neutrons into protons with the same line and at the same rate as protons into neutrons.

The other products of a neutron are the isospin mirror of those of a proton. The $\pi^+$ and the $\pi^-$ trade places, and so do the $\mathrm K^+$ and the $\mathrm K^0$. AM³'s protons make as many $\pi^+$ as $\pi^-$, so these pions are their own mirror. am3_mojo leaves out the exchange for all other products.

The [kaon page](../kaons/README.md#the-kaon-spectra) gives the spectra of the kaons of a proton. From $10^3$ to $10^6$ GeV, its charged kaons have 11 to 13 % more energy than its neutral ones. So the charged kaons of neutrons have 11 to 13 % too much energy.

So the sources of all products take the sum of the protons and the neutrons. The method `ProtonProton.set_beam` in [proton_proton.mojo](../../../src/am3_mojo/physics/proton_proton/proton_proton.mojo) makes this sum.

### Loss of energy

In AM³, the protons lose the energy of the products continuously. Let $\kappa$ be the share of a nucleon's energy that the products of a collision take on average. A nucleon of the energy $E$ then has to lose the energy $\Gamma\kappa E$ per unit time. If a proton turns into a neutron, the energy $E$ leaves the protons at once, and the neutron brings back $E_n$. All other protons lose energy continuously, at the rate $L{E}$. The balance is:

$$
\Gamma\kappa E = \Gamma\left(f_n - \epsilon_n\right)E + LE.
$$

So the continuous loss is smaller than without the neutrons:

$$
L = \Gamma\left[\kappa - (f_n - \epsilon_n)\right].
$$

At high energies, $f_n - \epsilon_n$ is 0.205. The method `PPNeutrons.rates_into` in [neutrons.mojo](../../../src/am3_mojo/physics/proton_proton/neutrons.mojo) gives two rates. These are $\Gamma f_n$, at which the nucleons change their type, and $\Gamma(f_n - \epsilon_n)$, which the continuous loss leaves out.

## On the grid

The grid of the hadrons has the energies $E_i$ in equal steps of $\ln E$. A proton of the energy $E_j$ makes neutrons of the energies $E_n$ between these points. The hat function $h_i(E)$ shares them. It rises linearly from 0 at $E_{i-1}$ to 1 at $E_i$, and it falls back to 0 at $E_{i+1}$. With densities per unit $\ln E$, the source of the neutrons is:

$$
E_iQ_n(E_i) = n_H\sum_jK_{ij}\thinspace E_jN_p(E_j),\qquad K_{ij} = c\thinspace\sigma_\mathrm{inel}(E_j)\int_0^1h_i(E_n)\thinspace\frac{dn}{dx_F}\thinspace dx_F.
$$

Here $N_p$ is the number of protons per unit volume and energy. The source $Q_n$ is the number of neutrons that they make per unit volume, time and energy. Between the ends of the grid, the hat functions add up to 1, and $\sum_iE_ih_i(E) = E$. So the kernel $K_{ij}$ keeps the number and the energy of the neutrons:

$$
\sum_iK_{ij} = c\thinspace\sigma_\mathrm{inel}(E_j)\thinspace f_n,\qquad \sum_iK_{ij}\thinspace\frac{E_i}{E_j} = c\thinspace\sigma_\mathrm{inel}(E_j)\thinspace\epsilon_n(E_j).
$$

The lowest energy of the grid is 1 GeV, and no neutron lies below it. The smallest $E_n$ is $m_n\cosh y_\mathrm{cm}$, for a neutron at rest in the center-of-momentum frame. At the threshold of $\mathrm{pp} \to \mathrm p\mathrm n\pi^+$, this is 1.010 GeV, and it grows with $E_p$.

Most entries $K_{ij}$ are sums of four products, each of a factor of $i$ and a factor of $j$. To show this, let $V = e^{y^\ast + y_\mathrm{cm}}$, so that $E_n = m_n(V + 1/V)/2$. Then $x_F$ is:

$$
x_F = aV - \frac{b}{V},\qquad a = \frac{m_ne^{-y_\mathrm{cm}}}{2p_{\max}},\qquad b = \frac{m_ne^{y_\mathrm{cm}}}{2p_{\max}}.
$$

Here $a$ and $b$ depend on the proton alone. So the number of neutrons per unit $V$ has four terms, each a factor of the proton times a power of $V$:

$$
\frac{dn}{dx_F}\thinspace\frac{dx_F}{dV} = Aa - Ba^2V + \frac{Ab}{V^2} + \frac{Bb^2}{V^3}.
$$

The hat function $h_i$ depends on $V$ alone. So where the spectrum of the proton covers the whole hat function, each term gives one of the products. The method `PPNeutrons.build_kernels` in [neutrons.mojo](../../../src/am3_mojo/physics/proton_proton/neutrons.mojo) computes the factors, and the other entries at the two ends of a spectrum. In a step, the method `PPNeutrons.sources` takes the sum over $j$, as the docstring of the module describes. The same kernel turns the density of the neutrons into the source of the protons. `AM3.get_neutrons_proton_proton` in [am3class.mojo](../../../src/am3_mojo/api/am3class.mojo) gives the neutrons that protons make in $\mathrm{pp}$ collisions.
