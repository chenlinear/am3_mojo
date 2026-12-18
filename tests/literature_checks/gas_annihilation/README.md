# Annihilation of positrons with the electrons of the gas

The positrons of the simulation annihilate with the electrons of the target gas. This gas is fully ionized hydrogen with $n_e$ electrons per unit volume (see [the target gas](../target_gas/README.md)). A fast positron annihilates in flight with an electron at rest. A positron that lost its energy in Coulomb collisions comes to rest in the gas. There it annihilates directly, or it first forms positronium, the bound state of an electron and a positron.

For the annihilation in flight, this page starts from the rate and the photon spectrum of [Svensson (1982)](https://ui.adsabs.harvard.edu/abs/1982ApJ...258..321S). [The annihilation page](../annihilation/README.md) derives them. [Aharonian & Atoyan (2000)](https://arxiv.org/abs/astro-ph/0009009) give the same spectrum in another form. For the positrons at rest, the page takes the rates of [von der Linden et al. (2023)](https://arxiv.org/abs/2306.17110). It takes the recombination of hydrogen from the fit of [Hui & Gnedin (1997)](https://arxiv.org/abs/astro-ph/9612232). The photon spectrum of ortho-positronium is that of [Ore & Powell (1949)](https://doi.org/10.1103/PhysRev.75.1696), as [Manohar & Ruiz-Femenía (2004)](https://arxiv.org/abs/hep-ph/0311002) print it.

From these sources, the page derives the rates and the photon sources of am3_mojo, and it names the struct or function of each. The module [gas_annihilation.py](gas_annihilation.py) checks every step: `.venv/bin/python tests/literature_checks/common/run.py gas_annihilation`.

## In flight

### Rate

Energies are in units of $mc^2$, with the electron mass $m$ and the speed of light $c$. A positron has the Lorentz factor $\gamma$, the speed $\beta c$ and the momentum $p = \beta\gamma$ in units of $m{c}$. The electrons of the gas are at rest, so $\gamma$ is also the Lorentz factor of the positron in the rest frame of the electron. [Svensson](https://ui.adsabs.harvard.edu/abs/1982ApJ...258..321S) writes this Lorentz factor $\gamma_r$.

The rate $\overline{v\sigma}$ of a positron per unit density of the electrons is the cross section times the relative speed. It is the average over the directions of the two. Svensson gives it for the Lorentz factors of the positron and the electron. On an electron at rest, it is $\overline{v\sigma}(\gamma, 1) = c\beta\sigma$ (his p. 328).

Here $\sigma$ is Dirac's cross section, his eq. 6. Its argument is the Lorentz factor of each particle in the center-of-momentum frame of the two, $\gamma_{cm} = [(\gamma + 1)/2]^{1/2}$ (eq. 1a, see [Cross section](../annihilation/README.md#cross-section)). In the rest frame of the electron, Dirac's cross section has the form below, with the classical electron radius $r_e$. So a positron annihilates with the gas at the rate $\nu$.

$$
\nu = n_ec\beta\sigma,\qquad \sigma = \frac{\pi r_e^2}{\gamma + 1}\left[\frac{\gamma^2 + 4\gamma + 1}{\gamma^2 - 1}\ln\left(\gamma + \sqrt{\gamma^2 - 1}\right) - \frac{\gamma + 3}{\sqrt{\gamma^2 - 1}}\right].
$$

For a slow positron, $c\beta\sigma$ tends to $\pi r_e^2 c$ (Svensson's eq. 19a). The Coulomb attraction raises this rate at rest (see [Direct annihilation](#direct-annihilation)). The function `ann_rate` in [annihilation.mojo](../../../src/am3_mojo/physics/electron_positron/annihilation.mojo) computes $\overline{v\sigma}(\gamma, 1)$ in units of $\sigma_T c$, with the Thomson cross section $\sigma_T$. The lepton grid has the Lorentz factors $\gamma_i = e^{i\Delta}$, with the step $\Delta$ = 0.1 in $\ln\gamma$. The method `GasAnnihilation.initialize_kernels` in [gas_annihilation.mojo](../../../src/am3_mojo/physics/electron_positron/gas_annihilation.mojo) evaluates the rate at these points.

### Photons

A photon has the energy $\varepsilon$. [Aharonian & Atoyan](https://arxiv.org/abs/astro-ph/0009009) give the spectrum $q_\mathrm{ann}$ of the photons of a positron that annihilates in flight with the electrons at rest (their eqs. 19–20). It is the number of the photons per unit time and per unit $\varepsilon$:

$$
q_\mathrm{ann}(\varepsilon) = \frac{\pi r_e^2cn_e}{\gamma p}\left[\left(\frac{\varepsilon}{\gamma + 1 - \varepsilon} + \frac{\gamma + 1 - \varepsilon}{\varepsilon}\right) + 2\left(\frac{1}{\varepsilon} + \frac{1}{\gamma + 1 - \varepsilon}\right) - \left(\frac{1}{\varepsilon} + \frac{1}{\gamma + 1 - \varepsilon}\right)^2\right],\qquad \gamma + 1 - p \le 2\varepsilon \le \gamma + 1 + p.
$$

This is [Svensson](https://ui.adsabs.harvard.edu/abs/1982ApJ...258..321S)'s eq. 41 times $n_e$, with his $k$ for $\varepsilon$ and his $\gamma_r$ for $\gamma$ (see [One particle at rest](../annihilation/README.md#one-particle-at-rest)). The two ranges are the same. Over its range, the spectrum holds two photons per annihilation, with the energy $\gamma + 1$ of the positron and the electron:

$$
\int q_\mathrm{ann}\thinspace d\varepsilon = 2\nu,\qquad \int\varepsilon\thinspace q_\mathrm{ann}\thinspace d\varepsilon = (\gamma + 1)\thinspace\nu.
$$

The method `GasAnnihilation._flight_row` in [gas_annihilation.mojo](../../../src/am3_mojo/physics/electron_positron/gas_annihilation.mojo) integrates the spectrum over each photon bin in closed form. It takes the primitives $P({k})$ of the number and $E({k})$ of the energy of the photons from [the annihilation page](../annihilation/README.md#one-particle-at-rest) (the function `ann_at_rest_segment` in [annihilation.mojo](../../../src/am3_mojo/physics/electron_positron/annihilation.mojo)). The photons of each bin go to the two grid points around their mean energy, with the shares that keep their number and their energy. At $\gamma$ = 1, both photons have the energy 1: they are the 511 keV line.

The method scales each row to two photons. So the photons of a row keep the number $2\nu$ of the rate that `ann_rate` gives, whatever the error of the rate is. The photons below the photon grid count in the two. So on a grid that starts above the softest photons, these photons leave with their energy, as in AM³'s annihilation of the pairs. A row then never holds more energy than its annihilation.

### On the grid

The lepton grid holds the densities $N_i^+$ and $N_i^-$ of the positrons and the electrons per unit $\ln\gamma$ in the bin $i$. Write $R_i = \overline{v\sigma}(\gamma_i, 1)$ for the rate of a particle of the bin $i$ per unit density of its partners at rest. The row $K_{il}$ holds the photons of one annihilation of the bin $i$ in the photon bin $l$, two in all. A positron of the bin $i$ annihilates with the gas at the rate $\Gamma_i$. The photons of these annihilations have the source $\dot n_l$. It is their number per unit time and per unit $\ln\varepsilon$ in the photon bin $l$:

$$
\Gamma_i = n_eR_i,\qquad \dot n_l = n_e\sum_iN_i^+R_iK_{il}.
$$

The method `GasAnnihilation.flight` in [gas_annihilation.mojo](../../../src/am3_mojo/physics/electron_positron/gas_annihilation.mojo) computes the two terms. The solver takes $\Gamma_i$ as a sink of the positrons over the whole step. The source takes the positrons at the start of the step. So a long step makes too many photons (see `Limits` in the docstring of [gas_annihilation.mojo](../../../src/am3_mojo/physics/electron_positron/gas_annihilation.mojo)).

The electrons and positrons of the grid also annihilate in flight with the cold ones below the grid. The solver takes these annihilations as sinks too, at the cold densities of the start of the step. The step of the cold ones corrects them for its own densities. It makes their photons with the same rows $K_{il}$ (see [The cold electrons and positrons](#the-cold-electrons-and-positrons)).

## At rest

### Cooling below the grid

AM³'s solver keeps the lepton bins 0 and 1 empty. The lower edge of the bin 2 is at $\gamma = e^{1.5\Delta}$ = 1.16, a kinetic energy of 83 keV. AM³ lets the electrons and positrons that cool below this edge leave the simulation. With this process, they join the cold electrons and positrons instead. These are at rest, at the temperature $T$ of the gas.

The solver gives the densities $N_i^0$ before the step and $N_i^1$ after it. The step has the length $\delta t$. In it, the bin $i$ has the source $q_i$ and the sink rate $a_i$. The sink rate holds the moves of the slow Compton scattering out of the bin, which the solver takes as a sink. The source holds the particles that these moves bring into the bin (see [the slow Compton page](../slow_compton/README.md#in-a-time-step)).

The cooling coefficient $A_i$ of the bin $i$ is the rate $\vert d\ln\gamma/dt\vert$ of its cooling, with the time $t$. The solver's cooling moves the particles of the bin $i$ to the bin below at the rate $\vert A_i\vert/(1 - e^{-\Delta})$. The reason is that the bin below is lower by the share $1 - e^{-\Delta}$ in energy. The sink and the cooling act on the same density, so the loss $L_i$ of the bin $i$ splits in the ratio of their rates. The part of the cooling is the inflow $F_i$ of the bin below:

$$
L_i = N_i^0 - N_i^1 + q_i\thinspace\delta t + F_{i+1},\qquad F_i = L_i\thinspace\frac{\vert A_i\vert/(1 - e^{-\Delta})}{a_i + \vert A_i\vert/(1 - e^{-\Delta})}.
$$

The sum runs down from the top of the grid, and $F_2\Delta$ is the number per unit volume that cooled below the grid. The split holds exactly where the solver takes its donor-cell equations or the cooling alone. In regime 3 of [step.mojo](../../../src/am3_mojo/solver/step.mojo), the solver takes the escape and the cooling along the characteristics. There, the split is an approximation.

The function `cooled_below_grid` in [cold_pairs.mojo](../../../src/am3_mojo/model/cold_pairs.mojo) computes $F_2$. Its docstring gives the rule for the bins that only escape (regime 1). The electrons and positrons that the Compton scattering of slow particles moves below the grid join the cold ones too (see [the slow Compton page](../slow_compton/README.md)).

### Direct annihilation

At rest, a positron and an electron of the gas move with their thermal speeds. Their Coulomb attraction raises the rate of their annihilation above $\pi r_e^2cn_e$. Write $k_B$ for the Boltzmann constant, $\alpha$ for the fine-structure constant and $Ry = \alpha^2mc^2/2$ for the Rydberg unit of energy. [von der Linden et al.](https://arxiv.org/abs/2306.17110) give the rate $\Gamma_d$ of a positron in an electron gas, after Crannell et al. (1976) (their eq. 5.1 and the sentence after it):

$$
\Gamma_d = \pi r_0^2cn_eJ(a),\qquad J(a) = \frac{4a}{\pi^{1/2}}\int_0^\infty\frac{xe^{-x}}{1 - e^{-a/x}}\thinspace dx,\qquad a = \sqrt{\frac{2\pi^2Ry}{k_BT}}.
$$

Their $r_0$ is $r_e$. The factor $J$ is the Sommerfeld factor of the Coulomb attraction, averaged over the thermal speeds. Its parameter $a$ compares the attraction with the thermal energy $k_{B}T$. The integration variable $x$ stands for the relative speed of the two particles, in units of its most probable value.

The integrand of $J$ as printed, with $e^{-x}$, is a misprint. For $a \to 0$, the attraction vanishes and $J$ must tend to 1. With $e^{-x}$, it tends to $8/\sqrt{\pi}$ = 4.51. The derivation gives $e^{-x^2}$:

Two particles of the mass $m$ at the temperature $T$ have the relative speed $v$ of one particle with the reduced mass $m/2$. Its distribution is that of Maxwell, with the most probable speed $v_\mathrm{th} = (4k_BT/m)^{1/2}$. Write $x = v/v_\mathrm{th}$, and write $P$ (here not the primitive above) for the share of the pairs that are slower than $x$. Its distribution is

$$
\frac{dP}{dx} = \frac{4}{\sqrt{\pi}}x^2e^{-x^2}.
$$

At low speed, Dirac's rate $v\sigma$ is $\pi r_e^2c$. The Coulomb attraction multiplies it by the Sommerfeld factor $S = 2\pi\eta/(1 - e^{-2\pi\eta})$, with the Sommerfeld parameter $\eta = \alpha c/v$. With $2\pi\eta = a/x$, the mean over the distribution is the rate coefficient $\langle\sigma v\rangle_\mathrm{da}$ of the direct annihilation. It is the rate per positron and per unit density of the electrons:

$$
\langle\sigma v\rangle_\mathrm{da} = \pi r_e^2cJ(a),\qquad J(a) = \frac{4a}{\sqrt{\pi}}\int_0^\infty\frac{xe^{-x^2}}{1 - e^{-a/x}}\thinspace dx,\qquad a = \frac{2\pi\alpha c}{v_\mathrm{th}} = \pi\alpha\left(\frac{mc^2}{k_BT}\right)^{1/2}.
$$

This $a$ equals that of von der Linden et al., because $2\pi^2Ry = \pi^2\alpha^2mc^2$. For $a \to 0$, $J \to 1$. For $a \gg 1$, $J \to 2a/\sqrt{\pi}$, and the rate grows as $T^{-1/2}$ towards low temperatures. At $T = 10^4$ K, $a$ = 17.7 and $J$ = 19.9. The functions `sommerfeld_parameter`, `sommerfeld_mean` and `direct_rate` in [gas_annihilation.mojo](../../../src/am3_mojo/physics/electron_positron/gas_annihilation.mojo) compute $a$, $J$ and $\langle\sigma v\rangle_\mathrm{da}$.

### Radiative recombination into positronium

A cold positron can also capture an electron of the gas into positronium and emit a photon. This is radiative recombination. [von der Linden et al.](https://arxiv.org/abs/2306.17110) give its rate per positron as $n_e\alpha_\mathrm{Ps}$. Here $\alpha_\mathrm{Ps}$ is the recombination coefficient $\alpha_\mathrm{H}$ of hydrogen with the electron mass $m_e$ replaced by $m_e/2$ (their eq. 5.2, after Gould 1989). Write $\hbar$ for the reduced Planck constant and $e$ for the elementary charge, in Gaussian units. A function $\phi$ sums the captures into the levels of the atom, and $\bar g$ is a mean Gaunt factor. Their eq. 5.3 is

$$
\alpha_\mathrm{Ps} = 256\cdot 3^{-3/2}\alpha^3\pi\left(\frac{\hbar^2}{m_ee^2}\right)^2\sqrt{\frac{4k_BT}{\pi m_e}}\thinspace\frac{Ry}{2k_BT}\thinspace\phi\left(\frac{Ry}{2k_BT}\right)\bar{g}\left(\frac{Ry}{2k_BT}\right).
$$

Here $m_e = m$, and $Ry = m_ee^4/(2\hbar^2)$. The coefficient of hydrogen for the electron mass $m_e$ is this formula with $2m_{e}$ for $m_e$. With $2m_{e}$ for $m_e$ and $2{T}$ for $T$, the formula is a quarter of itself, for any $\phi$ and $\bar g$. So

$$
\alpha_\mathrm{Ps}(T) = 4\thinspace\alpha_\mathrm{H}(2T).
$$

Halving the mass doubles the Bohr radius, so the cross sections grow by 4. It also halves the Rydberg energy, so positronium at $T$ is hydrogen at $2{T}$. At the same $k_{B}T/Ry$, the speeds are the same.

[Hui & Gnedin](https://arxiv.org/abs/astro-ph/9612232) fit the case A recombination coefficient of hydrogen, which counts the captures into all levels (their pp. 27–28). Write $T_\mathrm{HI}$ for the ionization energy of hydrogen as a temperature, and $\lambda$ for twice its ratio to $T$:

$$
\alpha_\mathrm{H} = 1.269\times 10^{-13}\thinspace\frac{\lambda^{1.503}}{\left[1 + (\lambda/0.522)^{0.470}\right]^{1.923}}\ \mathrm{cm^3\thinspace s^{-1}},\qquad \lambda = \frac{2T_\mathrm{HI}}{T},\qquad T_\mathrm{HI} = 157807\ \mathrm{K}.
$$

The fit holds to 2% from 3 K to $10^9$ K. So it holds for positronium from 1.5 K to $5 \times 10^8$ K. At $2{T}$, $\lambda = T_\mathrm{HI}/T$. The function `positronium_rate` in [gas_annihilation.mojo](../../../src/am3_mojo/physics/electron_positron/gas_annihilation.mojo) computes $4\thinspace\alpha_\mathrm{H}(2T)$ in units of $\sigma_Tc$, with `T_HI` of [constants.mojo](../../../src/am3_mojo/utils/constants.mojo). Case A fits a gas in which the photons of the captures into the ground level escape.

### Shares of the two ways

The coefficients of the two ways add up to the rate coefficient $k$ of a cold positron. From here on, $k$ is this coefficient and not a photon energy. So it annihilates with the gas at the rate $n_{e}k$, and the share $f$ of these annihilations goes through positronium:

$$
k = \alpha_\mathrm{Ps} + \langle\sigma v\rangle_\mathrm{da},\qquad f = \frac{\alpha_\mathrm{Ps}}{\alpha_\mathrm{Ps} + \langle\sigma v\rangle_\mathrm{da}}.
$$

The method `GasAnnihilation.set_temperature` in [gas_annihilation.mojo](../../../src/am3_mojo/physics/electron_positron/gas_annihilation.mojo) computes $k$ and $f$. With the code's constants:

| $T$ (K) | $\alpha_\mathrm{Ps}$ (cm³ s⁻¹) | $\langle\sigma v\rangle_\mathrm{da}$ (cm³ s⁻¹) | $f$ |
|---|---|---|---|
| 30 | $4.667 \times 10^{-11}$ | $2.720 \times 10^{-12}$ | 0.94493 |
| $10^4$ | $1.0351 \times 10^{-12}$ | $1.4898 \times 10^{-13}$ | 0.87418 |
| $10^5$ | $1.5114 \times 10^{-13}$ | $4.7505 \times 10^{-14}$ | 0.76086 |
| $10^6$ | $1.3293 \times 10^{-14}$ | $1.7723 \times 10^{-14}$ | 0.42859 |
| $10^7$ | $7.0769 \times 10^{-16}$ | $1.0182 \times 10^{-14}$ | 0.064988 |
| $10^8$ | $2.7629 \times 10^{-17}$ | $8.2612 \times 10^{-15}$ | 0.0033333 |

The two rates are equal at $T$ = $6.97 \times 10^5$ K, where $k_{B}T$ = 60.1 eV. [von der Linden et al.](https://arxiv.org/abs/2306.17110) find that the recombination exceeds the direct annihilation below 59 eV (their p. 19).

### Photons at rest

Positronium forms in its four spin states with equal weights. The one state of spin 0, para-positronium, decays into two photons of the energy 1. The three states of spin 1, ortho-positronium, decay into three photons. The direct annihilation at rest makes two photons of the energy 1. So an annihilation at rest makes $N_\mathrm{line}$ photons in the 511 keV line and $N_\mathrm{cont}$ photons of ortho-positronium:

$$
N_\mathrm{line} = 2(1 - f) + \frac{2f}{4} = 2 - \frac{3f}{2},\qquad N_\mathrm{cont} = \frac{3\cdot 3f}{4} = \frac{9f}{4}.
$$

All photons together carry the energy 2: the line has $N_\mathrm{line}$ times 1, and each of the $3{f}/4$ decays of ortho-positronium has the energy 2.

### Spectrum of ortho-positronium

[Manohar & Ruiz-Femenía](https://arxiv.org/abs/hep-ph/0311002) print the spectrum of [Ore & Powell](https://doi.org/10.1103/PhysRev.75.1696) (their eqs. 16 and 17, in units with $\hbar = c = 1$). It is the rate $\Gamma_{3\gamma}$ of the decay into three photons per unit $x$, which is now the energy of one of the photons:

$$
\frac{d\Gamma_{3\gamma}}{dx} = \frac{4m\alpha^6}{9\pi}\left[\frac{2 - x}{x} + \frac{(1 - x)x}{(2 - x)^2} - \frac{2(1 - x)^2\ln(1 - x)}{(2 - x)^3} + \frac{2(1 - x)\ln(1 - x)}{x^2}\right],\qquad \Gamma_{3\gamma} = \frac{2(\pi^2 - 9)m\alpha^6}{9\pi}.
$$

Their eq. 16 integrates to their eq. 17, so it counts one photon per decay. The three photons are alike. So the number $N$ of the photons of one decay has the spectrum

$$
\frac{dN}{dx} = \frac{3}{\Gamma_{3\gamma}}\frac{d\Gamma_{3\gamma}}{dx},\qquad \int_0^1\frac{dN}{dx}\thinspace dx = 3,\qquad \int_0^1x\thinspace\frac{dN}{dx}\thinspace dx = 2.
$$

The prefactor of the bracket in $dN/d{x}$ is $6/(\pi^2 - 9)$. For $x \to 0$, the bracket is $5{x}/6$ (their eq. 18). The function `ore_powell` in [gas_annihilation.mojo](../../../src/am3_mojo/physics/electron_positron/gas_annihilation.mojo) computes $dN/d{x}$. Below $x$ = 0.05, the terms of the bracket cancel to many digits, and the function takes the Taylor series of the bracket to $x^{11}$.

Manohar & Ruiz-Femenía show that the spectrum holds for photons far above the binding energy of positronium, $\alpha^2/4$ in units of $mc^2$. Below it, the true spectrum falls faster. The photons below $10^{-4}$ are less than $10^{-8}$ of all.

The method `GasAnnihilation._build_ortho` integrates $dN/d{x}$ over each photon bin below $x$ = 1. The spectrum has a kink like $(1 - x)\ln(1 - x)$ at $x$ = 1, so the method cuts the top bin there.

### The cold electrons and positrons

The cold positrons and electrons have the densities $n_c^+$ and $n_c^-$. They join from the grid at the rates $F^\pm$ per unit volume. They leave by escape and dilution at the rate $a_2$ of the bin 2, the slowest particles of the grid. The cold positrons also annihilate with the gas. So the linear loss rate of the cold positrons is $l_+ = a_2 + kn_e$, and that of the cold electrons is $l_- = a_2$.

The cold positrons and electrons annihilate with each other at the rate $kn_c^+n_c^-$. They also annihilate in flight with the electrons and positrons of the grid, at the rates $S^\pm$:

$$
\frac{dn_c^+}{dt} = F^+ - l_+n_c^+ - kn_c^+n_c^- - S^+,\qquad \frac{dn_c^-}{dt} = F^- - l_-n_c^- - kn_c^+n_c^- - S^-,\qquad S^\pm = n_c^\pm\Delta\sum_iN_i^\mp R_i.
$$

A step of the length $\delta t$ starts from the densities $x_0$ and $y_0$ of the cold positrons and electrons. It ends with $x_1$ and $y_1$. The feed $F^\pm\delta t$ of the step comes in evenly over the step. The step holds the product $n_c^+n_c^-$ at $x_1 y_1$. Over the step, it holds the cold partners of the grid at their densities at its end. These are $x_1$ for the electrons of the grid and $y_1$ for its positrons.

The solver's step of the grid comes first, and it takes the annihilations with the cold particles as sinks. So a steady state of the grid does not depend on $\delta t$. The solver does not know the cold densities of the step, so it takes those of its start as guesses: $\hat x$ for the partners of the electrons of the grid, and $\hat y$ for those of its positrons. The sink of the bin $i$ of the electrons holds $R_i\hat x$, and that of the positrons holds $R_i\hat y$ (`GasAnnihilation.flight`). Then the step of the cold particles corrects the annihilations of each bin for the density $z$ of its partners at its end.

Take a bin $i$ of the electrons or of the positrons, with the guess $\hat z$ of its partners. It holds $N_i$ after the solver's step. Its loss $L_i$ in the step splits in the ratio of its rates, as in [Cooling below the grid](#cooling-below-the-grid). The rate $r_i$ of all its losses holds its sink, its cooling and the moves of the slow Compton scattering. The loss is $r_i$ times the integral of the density over the step, so $b_i = R_iL_i/r_i$ is $R_i$ times that integral. The annihilations with the partners took $C_i = b_i\hat z$ of the loss, and the other losses took $O_i = L_i - C_i$.

At the partner density $z$, the bin keeps $N_i^\prime(z)$, and the annihilations with the partners take $D_i(z)$ of it in the step. The coefficient $\beta_i$, here not a speed, is $b_i$ per particle of the bin. Above the guess, the particles of the other losses count too. So in the step, the cold positrons lose $L_+(x_1)$ to the grid, and the cold electrons lose $L_-(y_1)$:

$$
L_\pm(z) = \Delta\sum_iD_i^\mp(z),\qquad D_i(z) = N_i + C_i - N_i^\prime(z),\qquad N_i^\prime(z) = N_i\thinspace\frac{1 + \beta_i\hat z}{1 + \beta_i z},
$$

$$
\beta_i = \frac{b_i}{N_i}\quad (z \le \hat z),\qquad \beta_i = \frac{b_i}{N_i + O_i}\quad (z \gt \hat z).
$$

Here $D_i^-$ are the terms of the electrons of the grid, and $D_i^+$ those of its positrons. The losses that the solver passed on stay as it passed them on. The cooling fed the bins below and the cold particles, and the particles that escaped left. So the annihilations take the rest of $N_i + C_i$. At $z = \hat z$, the bin keeps $N_i$ and loses $C_i$: the solver's step stands.

Below the guess, the bin is one cell of backward Euler with the annihilations alone: it holds $N_i + C_i$, and it keeps $(N_i + C_i)/(1 + \beta_i z)$ of it. The particles that the partners do not take stay in the bin. In an exact step, they cool or escape like the others of the bin. But the feed of the cold particles is fixed before their step. So the step cannot pass them on, and they cool or escape in the next step.

Above the guess, the bin is one cell of backward Euler with all its losses, $N_i + L_i = N_i^\prime\thinspace(1 + (O_i + b_iz)/N_i)$, and it pays the extra annihilations from its density. Its $\beta_i$ is at most $R_i/(r_i - R_i\hat z)$, the rate coefficient over the rate of the other losses. So it keeps at least the share $r_i/(r_i + R_i(z - \hat z))$ of $N_i$, the ratio of its steady states at $z$ and at $\hat z$, however long the step.

$D_i(0)$ = 0, and $D_i$ rises and is concave in $z$ on both sides of $\hat z$. At $\hat z$, its slope above is $\left(N_i + C_i\right)/(N_i + L_i)$ times its slope below. So $L_\pm$ rise and are concave too. The grid loses $C_i$ in the solver's step and $N_i - N_i^\prime(z)$ in the correction, together $D_i(z)$, the number that the cold particles lose to it. $C_i$ is the solver's count where the split of the loss is exact. In regime 3, it is an approximation, as the feed $F^\pm$ is.

Write $\tau_\pm = l_\pm\delta t$ and $g(\tau) = (1 - e^{-\tau})/\tau$, with $g({0})$ = 1. With the feed, the product and the losses to the grid held constant, the equations have an exact solution over the step. Take a density $n$ with the loss rate $l$ and a constant source $c$, here not the speed of light. Its equation $dn/ds = c - l\thinspace n$, with $n_0$ at the time 0, has the solution $n_0e^{-ls} + c(1 - e^{-ls})/l$ at the time $s$. At $s = \delta t$, it gives the step:

$$
x_1 = x_0e^{-\tau_+} + g(\tau_+)\left[F^+\delta t - k\delta t\thinspace x_1y_1 - L_+(x_1)\right],\qquad y_1 = y_0e^{-\tau_-} + g(\tau_-)\left[F^-\delta t - k\delta t\thinspace x_1y_1 - L_-(y_1)\right].
$$

Without the annihilations, the step is exact for a constant feed at any $\delta t$. Without the feed and the annihilations, the cold particles decay as $e^{-\tau_\pm}$ in a step. A steady state of the equations is a steady state of the step, with $S^\pm\delta t$ as the losses $L_\pm$ of the step. There, each bracket is $\tau_\pm$ times its density, and the step gives that density back.

Each annihilation takes one positron and one electron. The term $k\delta t\thinspace x_1y_1$ is the same in both equations. The grid loses $L_+(x_1)$ electrons and $L_-(y_1)$ positrons, the numbers that the cold particles lose to it. So the annihilations keep the charge of the cold particles and the grid together, at any $\delta t$.

The annihilations at rest need the mean $\bar x$ of the cold positrons over the step. The solution above has the mean:

$$
\bar x = x_0g(\tau_+) + \left[F^+\delta t - k\delta t\thinspace x_1y_1 - L_+(x_1)\right]h(\tau_+),\qquad h(\tau) = \frac{1 - g(\tau)}{\tau}.
$$

With it, the step keeps the balance of the cold positrons. The linear losses take $\tau_+\bar x$, and the annihilations with the cold electrons and the grid take exactly the rest:

$$
x_0 + F^+\delta t - x_1 = \tau_+\bar x + k\delta t\thinspace x_1y_1 + L_+(x_1).
$$

The function `_phi2` in [cold_pairs.mojo](../../../src/am3_mojo/model/cold_pairs.mojo) gives $h$. Near $\tau$ = 0, the two terms of $1 - g(\tau)$ cancel. So below $\vert\tau\vert$ = 0.1, the function takes 14 terms of the series of $h$. Their coefficients are $(-1)^n/{(n + 2)!}$, for $n$ from 0 up.

The annihilations at rest of the step have the rate $\dot N_\mathrm{rest}$. The cold positrons annihilate with the gas at the rate $k n_e$, and with the cold electrons at the rate that the step holds constant:

$$
\dot N_\mathrm{rest} = kn_e\bar x + kx_1y_1.
$$

At $\delta t$ = 0, $\bar x = x_1$, and the rate is $kx_1(n_e + y_1)$.

The function `cold_pair_step` in [cold_pairs.mojo](../../../src/am3_mojo/model/cold_pairs.mojo) solves the two equations of the step. Write $X = x_0e^{-\tau_+} + g(\tau_+)F^+\delta t$ and $Y = y_0e^{-\tau_-} + g(\tau_-)F^-\delta t$ for the densities without the annihilations. Also write $c_\pm = k\delta t\thinspace g(\tau_\pm)$.

The equation of the electrons is then $y_1(1 + c_-x_1) + g(\tau_-)L_-(y_1) = Y$. Its left side rises in $y_1$. So for each $x_1$, it has one root $y_1$ (the function `_inner`). This root falls as $x_1$ rises, but the product $x_1 y_1$ rises.

The equation of the positrons is $x_1 + c_+x_1y_1 + g(\tau_+)L_+(x_1) = X$. Its left side rises in $x_1$, so it has one root from 0 to $X$. The two functions find their roots by Newton iterations in a bracket.

The losses $L_\pm$ are 0 at 0 and concave, so they rise at most as fast as at 0. Both equations have the form $z(1 + c) + gL(z) = T$ for the density $z$, with the factor $g$ and the losses $L$ of the equation. Here $T$ is its right side $X$ or $Y$, not the temperature. So the root lies above $T/(1 + c + gL'(0))$. For the electrons, $c$ is $c_-x_1$, and for the positrons, $c$ is $c_+Y$, as $y_1 \le Y$.

With this bound, the function `_split` shrinks a bracket of many decades in a few steps. The iteration on $x_1$ starts from the root without the grid (the function `_start`). There, $L_\pm = 0$ and $y_1 = Y/(1 + c_-x_1)$, so $x_1$ solves a quadratic equation:

$$
c_-x_1^2 + (1 + c_+Y - c_-X)\thinspace x_1 - X = 0.
$$

The product of its roots is $-X/c_{-}$, which is negative, so it has one positive root. Write $u = x_1/X$ and $\beta = 1 + c_+Y - c_-X$, here not a speed. The function takes the positive root in a form without cancellation for either sign of $\beta$:

$$
u = \frac{2}{\beta + \sqrt{\beta^2 + 4c_-X}}\quad (\beta \ge 0),\qquad u = \frac{\sqrt{\beta^2 + 4c_-X} - \beta}{2c_-X}\quad (\beta \lt 0).
$$

Before it squares $\beta$ and $2\sqrt{c_-X}$, it divides both by the larger of the two. So no square overflows. The docstring of `_start` and the comments in `cold_pair_step` give the cases in which $c_{-}X$, $c_+Y$ or $c_{-}$ itself overflows.

The method `LossSplit.partners` in [cold_pairs.mojo](../../../src/am3_mojo/model/cold_pairs.mojo) gives the terms of the bins (the struct `PartnerTerms`). The struct `GridPartners` sums $L_\pm$ and its slope over the bins of the grid. With $u$ now for $\beta_i z$, each side of $\hat z$ is a sum of the shares $u/(1 + u)$ of backward Euler: $D_i = (N_i + C_i)\thinspace u/(1 + u)$ below, and $D_i = c_i + N_i(1 + \beta_i\hat z)\thinspace u/(1 + u)$ above, with $c_i = C_iO_i/(N_i + O_i)$ (the struct `_Shares`).

Some bins have $u$ of at most $10^{-6}$ at the largest $z$ of their side, which is $X$ or $Y$, and at most $\hat z$ below. These bins take the series $u - u^2 + u^3$ of $u/(1 + u)$, as three sums. Its relative error is $u^3$, at most $10^{-18}$.

The method `SimulationManager._step_cold_pairs` in [manager.mojo](../../../src/am3_mojo/simulation/manager.mojo) calls `cold_pair_step` after the step of the electrons and positrons. It takes the feed $F^\pm\delta t$ of `cooled_below_grid`. The feed of the electrons leaves out the recoils of gas Compton, which go back to the gas (see [the target gas](../target_gas/README.md#compton-scattering-on-the-grid)). The step also takes off the cold particles that the photons kick back onto the grid (see [the slow Compton page](../slow_compton/README.md#the-cold-electrons-and-positrons)).

Then the method `GasAnnihilation.exchange` in [gas_annihilation.mojo](../../../src/am3_mojo/physics/electron_positron/gas_annihilation.mojo) gives the shares that the bins keep: $N_i^\prime(x_1)/N_i$ for the electrons and $N_i^\prime(y_1)/N_i$ for the positrons (the function `partner_keep`). It takes the share as $(1/\beta_i + \hat z)/(1/\beta_i + z)$, so that no product overflows, and the share is 1 at $z = \hat z$. The method `_step_cold_pairs` scales the rows of the electrons and of the positrons with these shares.

The photons of the annihilations with the cold particles join those in flight. They are those of the solver's step and those of the correction. Their source $\dot n_l^\prime$ is a rate over the step (the function `partner_count`):

$$
\dot n_l^\prime = \sum_i\frac{D_i^-(x_1) + D_i^+(y_1)}{\delta t}\thinspace K_{il}.
$$

So they are the photons of the pairs that the step takes, at any $\delta t$. The method `GasAnnihilation.rest` adds the photons at rest to those in flight. The $N_\mathrm{line}$ photons of each annihilation at rest go into the photon bin of the energy 1. The $3{f}/4$ decays of ortho-positronium of each add the binned spectrum. So the photons at rest and those of the cold partners come from the annihilations of the same step.

The solver keeps the photon bins 0 and 1 empty. If the photon grid starts above 418 keV, two bins below 511 keV, the line falls into one of them. It is then lost, and `AM3.init_kernels` prints a warning.

## In the simulation

The method `AM3.set_process_gas_annihilation` in [am3class.mojo](../../../src/am3_mojo/api/am3class.mojo) switches the process, and `AM3.set_process_gas_annihilation_emission` switches its photons. Both are on by default. The process needs `AM3.set_process_merge_positrons_into_electrons(False)`, the default, because the step must tell the positrons from the electrons. It must be on before `AM3.init_kernels`, which makes its rows.

The method `AM3.set_target_gas_temperature` sets $T$, which is $10^4$ K by default, and `AM3.get_positronium_fraction` returns $f$. The methods `AM3.get_cold_electron_density` and `AM3.get_cold_positron_density` return $n_c^-$ and $n_c^+$. The photons in flight and at rest are the component `AM3.get_photons_gas_annihilation`. Without the process, the electrons and positrons below the grid leave, as in AM³.
