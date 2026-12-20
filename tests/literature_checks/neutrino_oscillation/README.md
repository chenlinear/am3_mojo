# Neutrino oscillation

On their way to an observer, neutrinos oscillate: a neutrino that is made as one flavor is found as any of the three. With `oscillated=True`, every getter of a neutrino flavor gives this flavor after these oscillations, averaged over the distance. The getter mixes the three densities at its call, so the option costs nothing in a time step.

This page starts from two sources of the Particle Data Group ([PDG 2026](https://pdg.lbl.gov/2026/)). Its review of neutrino masses, mixing and oscillations gives the oscillation probability and the mixing matrix. Its neutrino mixing listing gives the measured parameters. From them, the page derives the probabilities that the getters use. The module [neutrino_oscillation.py](neutrino_oscillation.py) checks every step of this page: `.venv/bin/python tests/literature_checks/common/run.py neutrino_oscillation`.

## Averaged oscillations

### Oscillation probability

There are three flavors $a = \mathrm{e}, \mu, \tau$, whose neutrinos are $\nu_e$, $\nu_\mu$ and $\nu_\tau$. There are three states $i = 1, 2, 3$ of definite mass $m_i$. The mixing matrix $U$ links the flavors to these states. A neutrino of flavor $a$ and energy $E$ is a sum of the three mass states, with the coefficients $U_{ai}^\ast$ (eq. 14.35 of the review). The star marks the complex conjugate.

The matrix is unitary: the squares $\vert U_{ai}\vert^2$ of each row and of each column add up to one. After a distance $L$ in vacuum, the neutrino is found as flavor $b$ with the probability

$$
P_{ab}(L) = \left\vert\sum_i U_{ai}^\ast U_{bi}\thinspace e^{-i\phi_i}\right\vert^2,\qquad \phi_i = \frac{m_i^2L}{2E},
$$

in units with the reduced Planck constant $\hbar$ and the speed of light $c$ set to 1. Here $\phi_i$ is the phase of the mass state $i$. The $i$ in front of it is the imaginary unit. This is the standard result for ultra-relativistic neutrinos (eqs. 14.35 to 14.38 of the review). Eq. 14.37 gives the probability as the squared sum over the mass states. Each state is a plane wave with the energy of eq. 14.38, which holds the term $m_i^2/(2E)$.

Only the differences of the phases count. Two mass states come apart by one full turn of the phase over the oscillation length (eq. 14.41 of the review)

$$
L_{ij} = \frac{4\pi E}{\Delta m_{ij}^2},\qquad \Delta m_{ij}^2 = m_i^2 - m_j^2.
$$

Here $\Delta m_{ij}^2$ is the difference of the squared masses of the states $i$ and $j$. The smaller of the two measured differences is $\Delta m_{21}^2$ = $7.60 \times 10^{-5}$ eV² ([PDG 2026](https://pdg.lbl.gov/2026/), neutrino mixing listing, p. 24). For $E$ = 1 PeV, its oscillation length is $3.3 \times 10^{15}$ cm, or 0.001 pc. The other lengths are shorter.

### Average over the distance

A source beyond the Solar System is many oscillation lengths away. The energies within one bin of the grid then have phase differences that spread over many turns. The mean over these phases keeps only the terms of the squared sum in which a mass state meets itself:

$$
P_{ab} = \sum_i \vert U_{ai}\vert^2\thinspace\vert U_{bi}\vert^2.
$$

Here $P_{ab}$, without an argument, is the average of $P_{ab}(L)$. It does not depend on $L$ or $E$. It is symmetric in $a$ and $b$, and it is the same for antineutrinos, whose matrix is $U^\ast$. Each row and each column of $P_{ab}$ adds up to one, because $U$ is unitary. So the mixing keeps the number of neutrinos at each energy. The function `oscillation_probabilities` in [neutrino_oscillation.mojo](../../../src/am3_mojo/physics/propagation/neutrino_oscillation.mojo) computes this sum from the squares $\vert U_{ai}\vert^2$.

### Mixing matrix

In the standard form of $U$, three mixing angles $\theta_{12}$, $\theta_{23}$, $\theta_{13}$ and a phase $\delta$ set the matrix. Write $s_{ij} = \sin\theta_{ij}$ and $c_{ij} = \cos\theta_{ij}$. The review of [PDG 2026](https://pdg.lbl.gov/2026/) gives this form in its eq. 14.34 (p. 7):

$$
U = \begin{pmatrix} c_{12}c_{13} & s_{12}c_{13} & s_{13}e^{-i\delta} \cr -s_{12}c_{23} - c_{12}s_{13}s_{23}e^{i\delta} & c_{12}c_{23} - s_{12}s_{13}s_{23}e^{i\delta} & c_{13}s_{23} \cr s_{12}s_{23} - c_{12}s_{13}c_{23}e^{i\delta} & -c_{12}s_{23} - s_{12}s_{13}c_{23}e^{i\delta} & c_{13}c_{23} \end{pmatrix}.
$$

The rows are the flavors e, μ and τ, and the columns are the mass states 1, 2 and 3. The elements of the first row and of the third column are products, so their squared absolute values are the products of the squares. Each of the four other elements is a sum of two terms, and the phase $\delta$ stands in one of them. Its squared absolute value is the sum of the two squares and of a cross term with $\cos\delta$. The squares of the first two rows are

$$
\vert U_{e1}\vert^2 = c_{12}^2c_{13}^2,\qquad \vert U_{e2}\vert^2 = s_{12}^2c_{13}^2,\qquad \vert U_{e3}\vert^2 = s_{13}^2,
$$

$$
\vert U_{\mu 1}\vert^2 = s_{12}^2c_{23}^2 + c_{12}^2s_{23}^2s_{13}^2 + J,\qquad \vert U_{\mu 2}\vert^2 = c_{12}^2c_{23}^2 + s_{12}^2s_{23}^2s_{13}^2 - J,\qquad \vert U_{\mu 3}\vert^2 = s_{23}^2c_{13}^2,
$$

$$
J = 2s_{12}c_{12}s_{23}c_{23}s_{13}\cos\delta.
$$

Here $J$ is the cross term. The third row follows from the two others, because each column adds up to one:

$$
\vert U_{\tau i}\vert^2 = 1 - \vert U_{ei}\vert^2 - \vert U_{\mu i}\vert^2.
$$

The term $J$ is the only place where the phase $\delta$ enters. If neutrinos are their own antiparticles (Majorana particles), $U$ has two more phases. These Majorana phases drop out of all squares, and so out of the oscillation probability (the review, p. 9). The function `mixing_squares` in [neutrino_oscillation.mojo](../../../src/am3_mojo/physics/propagation/neutrino_oscillation.mojo) computes these nine squares.

### Parameters

The mass ordering says whether the state 3 is the heaviest (normal) or the lightest (inverted). Here it only selects the value of $\sin^2\theta_{23}$. The values are those of [PDG 2026](https://pdg.lbl.gov/2026/) (neutrino mixing listing), with the pages of the listing:

| Parameter | Value | Page |
|---|---|---|
| $\sin^2\theta_{12}$ | 0.307 ± 0.012 | 19 |
| $\sin^2\theta_{23}$, normal mass ordering | 0.533 ± 0.018 | 29 |
| $\sin^2\theta_{23}$, inverted mass ordering | 0.523 +0.031 −0.027 | 29 |
| $\sin^2\theta_{13}$ | 0.0217 ± 0.0007 | 45 |
| $\delta$ | (1.21 +0.19 −0.17) π | 52 |

In the code, these values are the constants `SIN2_THETA12`, `SIN2_THETA23`, `SIN2_THETA23_INVERTED`, `SIN2_THETA13` and `DELTA_CP` in [constants.mojo](../../../src/am3_mojo/utils/constants.mojo). With these values, the probabilities $P_{ab}$ are:

| Normal ordering | to $\nu_e$ | to $\nu_\mu$ | to $\nu_\tau$ |
|---|---|---|---|
| from $\nu_e$ | 0.550 | 0.192 | 0.258 |
| from $\nu_\mu$ | 0.192 | 0.426 | 0.382 |
| from $\nu_\tau$ | 0.258 | 0.382 | 0.361 |

| Inverted ordering | to $\nu_e$ | to $\nu_\mu$ | to $\nu_\tau$ |
|---|---|---|---|
| from $\nu_e$ | 0.550 | 0.196 | 0.254 |
| from $\nu_\mu$ | 0.196 | 0.422 | 0.382 |
| from $\nu_\tau$ | 0.254 | 0.382 | 0.364 |

The decays of charged pions make $\nu_e$, $\nu_\mu$ and $\nu_\tau$ in the ratio 1 : 2 : 0. Such a source gives the fractions 0.311, 0.348 and 0.340 after the oscillations (normal ordering).

## In the code

For each flavor $b$, a getter gives the density

$$
n_b^{\rm osc}(E) = \sum_a P_{ab}\thinspace n_a(E),
$$

where $n_a$ is the density of the neutrinos of flavor $a$ in the source. The antineutrinos mix among themselves in the same way. The $\nu_\tau$ of the source are those of the charm and bottom decays. A getter of one origin or one parent, such as `get_muon_neutrinos_kaon_decay_photopion`, mixes the three flavors of this origin or parent. A flavor that the origin or parent does not make is zero in the source, and it has a getter too. For example, `get_tau_neutrinos_kaon_decay_photopion(oscillated=True)` gives the $\nu_\tau$ that the $\nu_e$ and $\nu_\mu$ of these kaon decays oscillate into.

The getters are all 123 getters of one neutrino flavor, for example `get_muon_neutrinos(oscillated=True)`. The keyword `oscillated` is `False` by default. The 20 getters of all flavors, such as `get_neutrinos`, take the keyword too, and it changes nothing there. `get_neutrino_oscillation_probabilities` returns the nine $P_{ab}$, and `set_neutrino_mass_ordering_inverted` selects the ordering. The help texts of these methods give the details. The method `AM3._nu_flavor` in [am3class.mojo](../../../src/am3_mojo/api/am3class.mojo) applies the $P_{ab}$.
