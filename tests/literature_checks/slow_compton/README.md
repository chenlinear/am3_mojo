# Compton scattering by slow electrons and positrons

A photon that scatters off an electron or a positron ($\mathrm{e}^\pm$) changes its energy. On this page, all energies are in units of the electron rest energy $m_e c^2$. Here $m_e$ is the electron mass, and $c$ is the speed of light. AM³ describes this inverse-Compton scattering with the kernel of [Jones (1968)](https://doi.org/10.1103/PhysRev.167.1159), which holds for $\mathrm{e}^\pm$ far above their rest energy. Below the Lorentz factor 10, am3_mojo takes the exact kernel of [Sarkar, Chluba & Lee (2019)](https://doi.org/10.1093/mnras/stz2794) for isotropic photons and $\mathrm{e}^\pm$. This page calls the paper SCL19. Its equation numbers are those of [arXiv:1905.00868](https://arxiv.org/abs/1905.00868) in its version 2.

This page starts from the kinetic equation and the kernel of SCL19. It derives the forms that am3_mojo evaluates and points to the structs and functions that use them. These are in [slow_compton.mojo](../../../src/am3_mojo/physics/electron_gamma/slow_compton.mojo), unless the page names another file for them or for the method that uses them. It also shows why AM³'s kernel makes too few photons at low Lorentz factors. The module [slow_compton.py](slow_compton.py) reads this page and the sources, and checks the derivations: `.venv/bin/python tests/literature_checks/common/run.py slow_compton`.

## The kernel

### The kinetic equation

A photon of energy $\omega_0$ meets an $\mathrm{e}^\pm$ with the Lorentz factor $\gamma_0$. The momentum of the $\mathrm{e}^\pm$ is $p_0 = (\gamma_0^2 - 1)^{1/2}$, in units of $m_e c$. The photons and the $\mathrm{e}^\pm$ move in all directions with equal probability: they are isotropic. SCL19 measure the time by the Thomson optical depth $\tau = \int cN_e\sigma_T\thinspace dt$. Here $t$ is the time, $N_e$ is the density of the $\mathrm{e}^\pm$, and $\sigma_T$ is the Thomson cross section. The kernel $P(\omega_0 \to \omega)$ is the rate at which a photon scatters from the energy $\omega_0$ to $\omega$. It is a rate per unit $\tau$ and per unit $\omega$. For $\mathrm{e}^\pm$ of one momentum, SCL19 write it $P(\omega_0 \to \omega, p_0)$. The photons have the occupation numbers $n_0 = n(\omega_0)$ and $n = n(\omega)$, the numbers of photons in each quantum state at the two energies. Their kinetic equation is (SCL19, eq. 2):

$$
\frac{dn_0}{d\tau} = \int\left[\frac{\omega^2}{\omega_0^2}P(\omega \to \omega_0)n(1 + n_0) - P(\omega_0 \to \omega)n_0(1 + n)\right]d\omega.
$$

The factors $1 + {n}$ and $1 + n_0$ are the induced scattering, which matters only close to equilibrium. am3_mojo leaves it out. The number of photons per unit energy is $N(\omega) \propto \omega^2 n(\omega)$. Without the induced scattering, the equation for $N_0 = N(\omega_0)$ and $N = N(\omega)$ becomes:

$$
\frac{dN_0}{d\tau} = \int P(\omega \to \omega_0)N\thinspace d\omega - \Sigma_0 N_0,\qquad \Sigma_0 = \int P(\omega_0 \to \omega)\thinspace d\omega.
$$

The first term counts the photons that scatter into the energy $\omega_0$, and the second those that leave it. Here $\Sigma_0$ is the zeroth moment of the kernel (SCL19, eq. 6): the cross section in units of $\sigma_T$. The integral of the equation over $\omega_0$ holds the same double integral twice, with the names of the two energies swapped and with opposite signs. So

$$
\int\frac{dN_0}{d\tau}\thinspace d\omega_0 = 0.
$$

A scattering keeps the number of the photons, as SCL19 note after their eq. 2. The rows of the kernel in am3_mojo keep this property ([On the grid](#on-the-grid)).

### Energies after the scattering

The $\mathrm{e}^\pm$ moves with the speed $\beta_0 = p_0/\gamma_0$, in units of $c$. Let $\mu_0$ and $\mu$ be the cosines of the angles between its direction and the directions of the photon before and after the scattering. Let $\mu_\mathrm{sc}$ be the cosine of the angle between the two photons. The scattered photon has the energy (SCL19, eq. 7):

$$
\omega = \frac{1 - \beta_0\mu_0}{1 - \beta_0\mu}\thinspace\frac{\omega_0}{1 + (\omega_0/\gamma_0)(1 - \mu_\mathrm{sc})/(1 - \beta_0\mu)}.
$$

The $\mathrm{e}^\pm$ keeps the rest of the energy. It leaves with the Lorentz factor $\gamma = \gamma_0 + \omega_0 - \omega$ and the momentum (SCL19, eq. 11b):

$$
p = \sqrt{p_0^2 + 2\gamma_0(\omega_0 - \omega) + (\omega_0 - \omega)^2}.
$$

If the photon moves along with the $\mathrm{e}^\pm$ and scatters back, it gets its lowest energy $\omega_\mathrm{min}$. This is the case $\mu_0 = 1$ and $\mu = \mu_\mathrm{sc} = -1$. A photon that meets the $\mathrm{e}^\pm$ head-on and scatters back gets the energy $\omega_\mathrm{c}$. Its angles are $\mu_0 = -1$, $\mu = 1$ and $\mu_\mathrm{sc} = -1$. With these angles, eq. 7 gives (SCL19, eqs. 8 and 9b):

$$
\omega_\mathrm{min} = \frac{(\gamma_0 - p_0)\omega_0}{\gamma_0 + p_0 + 2\omega_0},\qquad \omega_\mathrm{c} = \frac{(\gamma_0 + p_0)\omega_0}{\gamma_0 - p_0 + 2\omega_0}.
$$

The text of SCL19 gives $\mu = \mu_\mathrm{sc} = 1$ for $\omega_\mathrm{c}$. But a photon that moves against the $\mathrm{e}^\pm$ before the scattering and along it after the scattering turns around. So the cosine between the two photons is −1, and only this cosine gives their eq. 9b.

The photon can also take all the kinetic energy of the $\mathrm{e}^\pm$, which is then left at rest. The photon then has the energy $\omega_\mathrm{t} = \gamma_0 + \omega_0 - 1$. If $\omega_0 \gt (1 + p_0 - \gamma_0)/2$, this is the largest energy. Otherwise the angles cannot reach it, and the largest energy is $\omega_\mathrm{c}$ (SCL19, eq. 9a). At $\omega_0 = (1 + p_0 - \gamma_0)/2$, the two are equal, $\omega_\mathrm{c} = \omega_\mathrm{t}$, so the largest energy $\omega_\mathrm{max}$ does not jump. The struct `Support` holds $\omega_\mathrm{min}$, $\omega_\mathrm{c}$ and $\omega_\mathrm{max}$ as `lo`, `wc` and `hi`.

### The zones

The kernel changes its form at $\omega = \omega_\mathrm{c}$ and at $\omega = \omega_0$. SCL19 find its only cusps and corners at these two energies. They split the energies of the scattered photon into three zones (SCL19, eq. 10). Zone I runs from $\omega_\mathrm{min}$ to the lower of the two. Zone II runs from there to the higher one. Zone III runs from there to $\omega_\mathrm{max}$. Which of the two is lower follows from:

$$
\omega_\mathrm{c} - \omega_0 = \frac{2\omega_0(p_0 - \omega_0)}{\gamma_0 - p_0 + 2\omega_0}.
$$

For $p_0 \le \omega_0$, this gives $\omega_\mathrm{c} \le \omega_0$, as SCL19 state before their eq. 12. If $\omega_\mathrm{max} = \omega_\mathrm{c}$, zone III is empty. `Support` holds the ends of zone II as `b1` and `b2`.

In each zone, SCL19 write the kernel with one function $\mathcal{G}$ (their eqs. 12 and 13):

$$
P(\omega_0 \to \omega, p_0) = \frac{3}{8\gamma_0 p_0\omega_0^2}\thinspace\mathcal{G}(\omega_0^\ast, \omega^\ast, \kappa).
$$

Its arguments depend on the zone. They are two photon energies, $\omega_0^\ast$ and $\omega^\ast$, and $\kappa$. Here $\kappa$ is the momentum $p_0$ or $p$, or half a sum of momenta and photon energies. Besides $\omega$, $\omega_0$, $p$ and $p_0$, they take four more quantities. Two are the mean photon energies $\bar\omega$ and $\bar\omega_0$, with the product $\omega\omega_0$. The other two are such half sums, the values $\kappa_1$ and $\kappa_2$ of SCL19's function $\Lambda$ (their eqs. 11g and 11h):

$$
\bar\omega = \left(\frac{\omega\omega_0(\gamma + p)}{\gamma_0 + p_0}\right)^{1/2},\qquad \bar\omega_0 = \left(\frac{\omega\omega_0(\gamma_0 + p_0)}{\gamma + p}\right)^{1/2},\qquad \kappa_1 = \frac{p_0 - p + \omega_0 + \omega}{2},\qquad \kappa_2 = \frac{p - p_0 + \omega + \omega_0}{2}.
$$

The zones take these arguments:

| Zone | $\omega_\mathrm{c} \le \omega_0$ (eq. 12) | $\omega_\mathrm{c} \gt \omega_0$ (eq. 13) |
|---|---|---|
| I | $\mathcal{G}(\bar\omega_0, \bar\omega, \kappa_1)$ | $\mathcal{G}(\bar\omega_0, \bar\omega, \kappa_1)$ |
| II | $\mathcal{G}(\omega, \omega_0, p_0)$ | $\mathcal{G}(\bar\omega, \bar\omega_0, \kappa_2)$ |
| III | $\mathcal{G}(\omega_0, \omega, p)$ | $\mathcal{G}(\omega_0, \omega, p)$ |

The method `Kernel.at` picks the zone from `b1` and `b2`. Between them, it takes the head-on form of eq. 13 if $\omega_\mathrm{c} \gt \omega_0$, and the form of eq. 12 otherwise.

### The function G

SCL19 build $\mathcal{G}$ from two functions of one number $x$ (their eqs. 11e and 11f):

$$
\mathcal{S}(x) = \frac{\sinh^{-1}\sqrt{x}}{\sqrt{x}} = \frac{\sin^{-1}\sqrt{-x}}{\sqrt{-x}},\qquad \mathcal{F}(x) = \mathcal{S}(x) - \sqrt{1 + x}.
$$

The first form of $\mathcal{S}$ is real for $x \gt 0$, and the second for $x \lt 0$. They are the same function, because $\sinh^{-1}(i\theta) = i\sin^{-1}\theta$ for a real $\theta$, with the imaginary unit $i$. SCL19 name two more quantities $\lambda_\pm$ (their eqs. 11c and 11d). They are the squared momentum, $E^2 - 1$, of an $\mathrm{e}^\pm$ at the energies $E = \gamma_0 + \omega_0$ and $E = \gamma_0 - \omega$. This page writes $x_\pm$ for the arguments of the two functions in their eq. 11a:

$$
\lambda_+ = p_0^2 + 2\gamma_0\omega_0 + \omega_0^2,\qquad \lambda_- = p_0^2 - 2\gamma_0\omega + \omega^2,\qquad x_+ = \frac{\kappa^2\lambda_+}{(\omega^\ast)^2},\qquad x_- = \frac{\kappa^2\lambda_-}{(\omega_0^\ast)^2}.
$$

With these, the function is (SCL19, eq. 11a):

$$
\mathcal{G}(\omega_0^\ast, \omega^\ast, \kappa) = \kappa\left[2 + (\omega^\ast - \omega_0^\ast)^2\frac{1 + \omega\omega_0}{\omega^2\omega_0^2} + 2\left(\frac{\mathcal{S}(x_+)}{\omega^\ast} - \frac{\mathcal{S}(x_-)}{\omega_0^\ast}\right) + (1 + \omega\omega_0)\left(\frac{\mathcal{F}(x_+)}{\omega^\ast\lambda_+} - \frac{\mathcal{F}(x_-)}{\omega_0^\ast\lambda_-}\right)\right].
$$

The quantity $\lambda_+$ is positive at all energies, and $\lambda_-$ is 0 at $\omega = \gamma_0 \pm 1$. SCL19 note that this causes no pole. There $\mathcal{F}(x_-)/\lambda_-$ stays finite, because $\mathcal{F}(x) \approx -2x/3$ for small $x$ (their eq. 11j).

### The kernel as am3_mojo evaluates it

The code divides by neither $\lambda_-$ nor $x_\pm$. It takes $\hat{\mathcal{F}}(x) = \mathcal{F}(x)/x$. The definition of $x_+$ gives $\mathcal{F}(x_+)/(\omega^\ast\lambda_+)$ $= \hat{\mathcal{F}}(x_+)\kappa^2/(\omega^\ast)^3$, and that of $x_{-}$ the same for the second term. So

$$
\mathcal{G} = \kappa\left[2 + d^2(1 + \omega\omega_0) + 2\left(\frac{\mathcal{S}(x_+)}{\omega^\ast} - \frac{\mathcal{S}(x_-)}{\omega_0^\ast}\right) + (1 + \omega\omega_0)\kappa^2\left(\frac{\hat{\mathcal{F}}(x_+)}{(\omega^\ast)^3} - \frac{\hat{\mathcal{F}}(x_-)}{(\omega_0^\ast)^3}\right)\right],\qquad d = \frac{\omega^\ast - \omega_0^\ast}{\omega\omega_0}.
$$

The function `_G` evaluates this form, with its three terms `t1`, `t2` and `t3`. The function `scl_SF` returns $\mathcal{S}(x)$ and $\hat{\mathcal{F}}(x)$. Let $r = \sqrt{\vert x\vert}$ and $q = \sqrt{1 + x}$. For $x \gt 0$, the function takes $\sinh^{-1}r = \ln(r + q)$. For $x \lt 0$, it takes $\sin^{-1}r$. Then $\hat{\mathcal{F}}(x) = (\mathcal{S}(x) - q)/x$. For zone I and the head-on form, `Kernel.at` writes the two mean energies with two factors $s$ and $r$ (not the $r$ of `scl_SF`):

$$
\bar\omega = sr,\qquad \bar\omega_0 = s/r,\qquad s = \sqrt{\omega\omega_0},\qquad r = \sqrt{\frac{\gamma + p}{\gamma_0 + p_0}}.
$$

So $\bar\omega\bar\omega_0 = \omega\omega_0$, as SCL19 note. The prefactor $3/(8\gamma_0 p_0\omega_0^2)$ and $\lambda_+$ do not depend on $\omega$. The struct `Kernel` computes them once for each $\omega_0$ and $\gamma_0$, as `pre` and `lp`.

In zone I, $\kappa_1 = (p_0 - p + \omega_0 + \omega)/2$ goes to 0 at $\omega_\mathrm{min}$, where $p = p_0 + \omega_0 + \omega$. For $\omega_0 \gg 1$, it is there the difference of two large numbers, which loses its digits in double precision. The definition of $p$ (eq. 11b) gives the first relation below. So the code takes the second form, which has no such difference:

$$
(p_0 + \omega_0 + \omega)^2 - p^2 = 2(\gamma_0 + p_0 + 2\omega_0)(\omega - \omega_\mathrm{min}),\qquad \kappa_1 = \frac{(\gamma_0 + p_0 + 2\omega_0)(\omega - \omega_\mathrm{min})}{p_0 + \omega_0 + \omega + p}.
$$

`Kernel` keeps $\gamma_0 + p_0 + 2\omega_0$ as `k1`.

### Small arguments

At small $\vert x\vert$, the closed form of $\hat{\mathcal{F}}$ loses digits, because $\mathcal{S}(x)$ and $\sqrt{1 + x}$ are both close to 1. Below $\vert x\vert = 0.05$ (`SERIES_X`), `scl_SF` therefore sums the first 12 terms of the Taylor series of $\mathcal{S}$ and $\hat{\mathcal{F}}$. Their coefficients are `S_SERIES` and `F_SERIES`, here written with the numbers $b_n$:

$$
\mathcal{S}(x) = \sum_{n=0}^{\infty}\frac{(-1)^n b_n}{2n + 1}x^n,\qquad \hat{\mathcal{F}}(x) = \sum_{n=0}^{\infty}\frac{(-1)^{n+1}4(n + 1)b_{n+1}}{(2n + 1)(2n + 3)}x^n,\qquad b_n = \frac{(2n)!}{4^n(n!)^2}.
$$

The series of $\mathcal{S}$ follows from the binomial series $(1 + t^2)^{-1/2}$ $= \sum_n (-1)^n b_n t^{2n}$ in a variable $t$. Its integral over $t$ from 0 to $\sqrt{x}$ is $\sinh^{-1}\sqrt{x}$, and each power $t^{2n}$ gives $x^n/(2n + 1)$ after the division by $\sqrt{x}$. The series of $\sqrt{1 + x}$ has the terms $(-1)^{n+1}b_n x^n/(2n - 1)$. Its first term cancels that of $\mathcal{S}$, so $\hat{\mathcal{F}}$ is a power series too. The first four terms of $\mathcal{S}$ and the first three of $\hat{\mathcal{F}}$ are SCL19's $\mathcal{S}_ \mathrm{low}(x)$ and $\mathcal{F}_ \mathrm{low}(x)/x$ (their eqs. 11i and 11j). At $\vert x\vert = 0.05$, the first term left out is $1.6 \times 10^{-18}$ for $\mathcal{S}$ and $2.9 \times 10^{-18}$ for $\hat{\mathcal{F}}$. Both are far below the rounding of double precision. There, $\mathcal{S}(x) - \sqrt{1 + x}$ is 31 times (at $x$ = 0.05) and 29 times (at $x$ = −0.05) smaller than $\sqrt{1 + x}$. So the closed form of $\hat{\mathcal{F}}$ loses about 1.5 of its 16 digits there.

### Electrons and positrons at rest

For $p_0 \to 0$, both $\omega_\mathrm{min}$ and $\omega_\mathrm{c}$ go to $\omega_0/(1 + 2\omega_0)$, and $\omega_\mathrm{max}$ goes to $\omega_0$. So only zone II remains, with $\kappa = p_0$ in $\mathcal{G}$. Then $x_\pm \propto p_0^2$ goes to 0, $\mathcal{S}(x_\pm)$ to 1 and $\mathcal{F}(x_\pm)/\lambda_\pm$ to 0. The factor $p_0$ of $\mathcal{G}$ cancels that of the prefactor, and the kernel becomes SCL19's $P_\mathrm{recoil}$ (their eq. 15):

$$
P(\omega_0 \to \omega, 0) = \frac{3}{8\omega_0^2}\left[2 + (\omega - \omega_0)^2\frac{1 + \omega\omega_0}{\omega^2\omega_0^2} + 2\left(\frac{1}{\omega_0} - \frac{1}{\omega}\right)\right] = \frac{3}{8\omega_0^2}\left(y + \frac{1}{y} - 1 + \mu_\mathrm{sc}^2\right),\qquad y = \frac{\omega}{\omega_0},\qquad \mu_\mathrm{sc} = 1 - \frac{1}{\omega_0}\left(\frac{1}{y} - 1\right).
$$

For an $\mathrm{e}^\pm$ at rest, eq. 7 gives the Compton formula $1/\omega - 1/\omega_0 = 1 - \mu_\mathrm{sc}$, which is the cosine $\mu_\mathrm{sc}$ above. So the second form is the Klein–Nishina cross section per unit $\omega$, in units of $\sigma_T$. The [target gas page](../target_gas/README.md#compton-scattering-of-the-photons) derives it per unit $y$, which it calls $x$, for the electrons of the gas. In am3_mojo, the cold $\mathrm{e}^\pm$ scatter with it too ([The cold electrons and positrons](#the-cold-electrons-and-positrons)).

### The cross section

SCL19 give $\Sigma_0$ in closed form (their eq. 23):

$$
\Sigma_0 = \frac{3}{8\gamma_0\omega_0}\left[\frac{4\gamma_0 + 9\omega_0 + 2\gamma_0\omega_0^2}{4p_0\omega_0^2}\ln\frac{\alpha_+}{\alpha_-} - \frac{1}{2}\left(1 + \frac{1}{\eta} - \left(1 - \frac{2}{\omega_0^2}\right)\ln\eta\right) + \frac{D}{p_0\omega_0}\right],\qquad \alpha_\pm = 1 + 2(\gamma_0 \pm p_0)\omega_0,\qquad \eta = \alpha_+\alpha_-.
$$

Here $D$ is $\mathrm{Li}_ 2(1 - \alpha_+)$ minus $\mathrm{Li}_ 2(1 - \alpha_-)$, with the dilogarithm $\mathrm{Li}_ 2$. The arguments of $\mathrm{Li}_ 2$ are negative, so $D$ is real. SCL19 write the real part of $D$, and they name $\eta$ and $D$ as $\lambda$ and $\mathcal{F}$, which this page uses for other quantities. For $\mathrm{e}^\pm$ at rest, eq. 23 is the Klein–Nishina cross section, as SCL19 state. For $\omega_0 \to 0$, it is 1 at all $p_0$. In the Thomson limit, an $\mathrm{e}^\pm$ scatters with the Thomson cross section at any speed (SCL19, eq. 19). For small $\omega_0$ and $p_0$, eq. 23 has the series (SCL19, eq. 24)

$$
\Sigma_0 = 1 - 2\omega_0 + \frac{26}{5}\omega_0^2 - \frac{133}{10}\omega_0^3 + \frac{1144}{35}\omega_0^4 - \frac{544}{7}\omega_0^5 - \left(\frac{5}{3} - \frac{52}{5}\omega_0 + \frac{931}{20}\omega_0^2\right)\omega_0 p_0^2 + \frac{7}{12}\omega_0 p_0^4 + \ldots
$$

It holds all the terms up to the total order 5 in $\omega_0$ and $p_0$. The integral of the kernel above over $\omega$, from $\omega_\mathrm{min}$ to $\omega_\mathrm{max}$, is eq. 23. The module integrates the kernel of this page with at least 30 digits. For $\omega_0$ from $10^{-3}$ to $10^3$ and $\gamma_0$ from 1.22 to 9.97, the integral is eq. 23 to $10^{-25}$.

### Low photon energies

For small $\omega_0$, the terms of $\mathcal{G}$ nearly cancel. In units of the largest value of the kernel, its largest term is $1.24/\omega_0$ at $\gamma_0$ = 1.22 and $0.31/\omega_0$ at $\gamma_0$ = 9.97. Double precision rounds each number by up to $1.1 \times 10^{-16}$ of its value. With the few roundings of each term, the general form loses up to about $10^{-15}/\omega_0$ of the largest value. Below $\gamma_0\omega_0 = 4 \times 10^{-8}$, `Kernel` therefore takes the Doppler kernel of SCL19 (their eq. 18), which has no such cancellation. It leaves out the recoil and the Klein–Nishina corrections, and it holds for $\gamma_0\omega_0 \ll 1$. Let $t = \omega/\omega_0$ be the ratio of the photon energies, and $t_\mathrm{m} = (\gamma_0 + p_0)/(\gamma_0 - p_0)$ its largest value. The Doppler kernel is

$$
P_\mathrm{D}(\omega_0 \to \omega) = \frac{3}{8\omega_0}\left(\frac{1 + t}{p_0^5}\left[\frac{3 + 2p_0^2}{2p_0}\left(\vert\ln t\vert - \ln t_\mathrm{m}\right) + \frac{3 + 3p_0^2 + p_0^4}{\gamma_0}\right] - \frac{\vert 1 - t\vert}{4p_0^6 t}\left[1 + (10 + 8p_0^2 + 4p_0^4)t + t^2\right]\right)
$$

for $1/t_\mathrm{m} \lt t \lt t_\mathrm{m}$, and 0 outside. Its integral over $\omega$ is 1 (SCL19, eq. 19), the limit of eq. 23 for $\omega_0 \to 0$. Because $(\gamma_0 - p_0)(\gamma_0 + p_0) = 1$, the end of the support is $t_\mathrm{m} = (\gamma_0 + p_0)^2$. The code writes the kernel as

$$
P_\mathrm{D} = \frac{3}{8\omega_0}\left((1 + t)\left[d_A\left(\vert\ln t\vert - \ln t_\mathrm{m}\right) + d_B\right] - d_C\frac{\vert 1 - t\vert}{t}\left(1 + d_D t + t^2\right)\right),\qquad d_A = \frac{3 + 2p_0^2}{2p_0^6},\qquad d_B = \frac{3 + 3p_0^2 + p_0^4}{\gamma_0 p_0^5},\qquad d_C = \frac{1}{4p_0^6},\qquad d_D = 10 + 8p_0^2 + 4p_0^4.
$$

The struct `Kernel` computes $3/(8\omega_0)$, $\ln t_\mathrm{m}$ and $d_A$ to $d_D$ once, as `pre`, `ln_tm`, `dA`, `dB`, `dC` and `dD`. For $P_\mathrm{D}$, its support runs from $\omega_0/t_\mathrm{m}$ to $\omega_0 t_\mathrm{m}$. Both `b1` and `b2` are then $\omega_0$, where $P_\mathrm{D}$ has its cusp. The switch is a choice of the code (`DOPPLER_LIMIT`):

$$
P = P_\mathrm{D}\quad\text{for}\quad\gamma_0\omega_0 \lt 4 \times 10^{-8}.
$$

The module compares the Doppler kernel with the exact kernel at 40 or more digits. It takes the $\gamma_0$ of each $\mathrm{e}^\pm$ bin that am3_mojo gives the exact kernel ([In a time step](#in-a-time-step)). The Doppler kernel misses the exact kernel by $5.7\gamma_0\omega_0$ of its largest value at $\gamma_0$ = 1.22, and by $4.1\gamma_0\omega_0$ at $\gamma_0$ = 9.97. The error is largest at the top end of the support. At the switch, this error and the loss of about $10^{-15}/\omega_0$ are both at most $2.5 \times 10^{-7}$ of the largest value.

## AM³'s kernel at low Lorentz factors

AM³ takes the kernel of Jones in the form of eq. 2.48 of [Blumenthal & Gould (1970)](https://doi.org/10.1103/RevModPhys.42.237), BG70 below. BG70 derive it for $\gamma_0 \gg 1$. For $2\gamma_0\omega_0 \lt 10^{-3}$, AM³ takes its Thomson limit, BG70's eqs. 2.42 to 2.45. In the units of this page, this kernel is

$$
P_\mathrm{J}(\omega_0 \to \omega) = \frac{3}{4\gamma_0^2\omega_0}\left(2q\ln q + 1 + q - 2q^2\right),\qquad q = \frac{\omega}{4\gamma_0^2\omega_0}.
$$

Here $q$ is the energy of the scattered photon as a share of $4\gamma_0^2\omega_0$. The function `Comp.s_diff_th` in [inverse_compton.mojo](../../../src/am3_mojo/physics/electron_gamma/inverse_compton.mojo) evaluates it. AM³ takes it only for $\omega \gt \omega_0$, for the photons that gain energy. Its upper end $4\gamma_0^2\omega_0/(1 + 4\gamma_0\omega_0)$ is $4\gamma_0^2\omega_0$ in this limit. Its photon sink takes the cross section $\sigma_T$ for each $\mathrm{e}^\pm$ in this limit. So the photons made for each photon removed are

$$
\int_{\omega_0}^{4\gamma_0^2\omega_0}P_\mathrm{J}\thinspace d\omega = 1 - 3a - 3a^2\ln a + 2a^3,\qquad a = \frac{1}{4\gamma_0^2}.
$$

Here $a$ is the $q$ of a photon that keeps its energy, $\omega = \omega_0$. The integral over all $q$ from 0 to 1 is 1. The part below $q = a$ belongs to the photons that lose energy, which AM³ leaves out. For large $\gamma_0$, it goes as $3a = 3/(4\gamma_0^2)$. At $\gamma_0$ = 1.22, it is 0.34. The grids of AM³ have the step $\Delta = 0.1$ in $\ln\omega$. AM³ evaluates the kernel at the photon grid points $\omega_m = \omega_0 e^{m\Delta}$, with $m \ge 1$. Each point takes the width $\omega_m\Delta$ of its bin. So for each photon removed, AM³ makes this number of photons, with the sum over $q_m \lt 1$:

$$
\sum_{m \ge 1}3q_m\left(2q_m\ln q_m + 1 + q_m - 2q_m^2\right)\Delta,\qquad q_m = \frac{e^{m\Delta}}{4\gamma_0^2}.
$$

The sum does not depend on $\omega_0$. At the grid points $\gamma_0 = e^{j\Delta}$ of the $\mathrm{e}^\pm$, with $j$ = 2, 4, 7, 16 and 23:

| $\gamma_0$ | AM³ (the sum) | the integral | am3_mojo |
|---|---|---|---|
| 1.2214 | 0.6433 | 0.6572 | 1 |
| 1.4918 | 0.7376 | 0.7486 | 1 |
| 2.0138 | 0.8398 | 0.8473 | 1 |
| 4.9530 | 0.9686 | 0.9709 | 1 |
| 9.9742 | 0.9914 | 0.9926 | 1 |

The last column is 1, because the rows of am3_mojo keep the number of the photons ([The rows of the kernel](#the-rows-of-the-kernel)).

## On the grid

### The rows of the kernel

The grids of the photons and of the $\mathrm{e}^\pm$ have the step $\Delta$ in $\ln\omega$ and in $\ln\gamma$, as in AM³. Here $\gamma$ is the Lorentz factor of any $\mathrm{e}^\pm$. The photons of a bin sit at its grid energy, and so do the $\mathrm{e}^\pm$. The photon bin $l$ is at $\omega = e^{(l - 280)\Delta}$, and the $\mathrm{e}^\pm$ bin $j$ at $\gamma = e^{j\Delta}$. For each photon grid point $\omega_0$ and each $\mathrm{e}^\pm$ grid point $\gamma_0$, the function `slow_row` computes where the scattered photons and $\mathrm{e}^\pm$ go. Its row holds rates per unit time and per unit densities.

The function cuts the support from $\omega_\mathrm{min}$ to $\omega_\mathrm{max}$ into cells. The cuts are at the ends of zone II and at the photon grid points. More cuts are at the energies $\omega = \gamma_0 + \omega_0 - \gamma_k$, where the $\mathrm{e}^\pm$ lands on its grid point $\gamma_k$. A cell takes pieces of at most 0.1 in $\ln\omega$ (`CELL`), with 4 Gauss–Legendre nodes each (`N_NODES`). Over a piece, the photons have the cross section $\sigma_\mathrm{p} = \int P\thinspace d\omega$ and the mean energy $\omega_\mathrm{m}$ $= \int\omega P\thinspace d\omega/\sigma_\mathrm{p}$. (Its upright index stands for the mean. The grid points $\omega_m$ above have a number $m$.)

The photons of a piece go to the two photon grid points $\omega_k \le \omega_\mathrm{m} \lt \omega_{k+1}$ around its mean energy. They take the shares $1 - {f}$ and $f$, with $f = (\omega_\mathrm{m} - \omega_k)/(\omega_{k+1} - \omega_k)$ (`_shares`). These shares keep the number and the energy of the photons. The piece lies between the two grid points, where the share of a photon is linear in its energy:

$$
\int\left(1 - \frac{\omega - \omega_k}{\omega_{k+1} - \omega_k}\right)P\thinspace d\omega = \sigma_\mathrm{p}\left(1 - \frac{\omega_\mathrm{m} - \omega_k}{\omega_{k+1} - \omega_k}\right).
$$

So the shares of the mean energy are the mean shares of the photons of the piece. This is why the cells end at the grid points. The $\mathrm{e}^\pm$ takes the rest of the energy, $\gamma_0 + \omega_0 - \omega_\mathrm{m}$, and goes to its two grid points in the same way. So the photons lose exactly the energy that the $\mathrm{e}^\pm$ gain. For the $\mathrm{e}^\pm$, `_shares` takes the shares from two differences, not from the energy $\gamma_0 + \omega_0 - \omega_\mathrm{m}$. The share of $\gamma_{k+1}$ comes from $(\gamma_0 - \gamma_k) + (\omega_0 - \omega_\mathrm{m})$. The share of $\gamma_k$ comes from $(\gamma_{k+1} - \gamma_0) - (\omega_0 - \omega_\mathrm{m})$. Each difference is divided by $\gamma_{k+1} - \gamma_k$. For the photon bin 0 and the $\mathrm{e}^\pm$ bin 2, the energy change $\omega_0 - \omega_\mathrm{m}$ is about $10^{-12}$. In double precision, the sum $\gamma_0 + \omega_0 - \omega_\mathrm{m}$ keeps only about 4 of its digits.

The photons of a piece below the lowest photon grid point leave the grid. A share that stays in the bin of the photon changes nothing, so `slow_row` leaves it out of the row and out of the sink. Above the highest grid point, all the photons of a piece go to that point. The sink of a row, `leave`, is the sum of the shares that go to the other bins or below the grid. So each row keeps the number of the photons, as the kinetic equation does.

The cross sections of its pieces add up to $\Sigma_0$, eq. 23, or 1 for the Doppler kernel, but for the error of the quadrature. The quadrature gives the entries of a row to $2.4 \times 10^{-6}$ of the largest entry of the row. The comment of `N_NODES` says how this was measured.

### The edges of the support

At the ends of the support and of zone II, the kernel can change fast. At the top end $\omega_\mathrm{t}$, $p$ and the kernel go as $(\omega_\mathrm{t} - \omega)^{1/2}$. Where $\omega_\mathrm{c}$ is the top end, the kernel goes to 0 linearly there, but its slope changes tenfold close to $\omega_\mathrm{c}$. For $\gamma_0$ = 2.01 and $\omega_0$ = 0.333, $P/(\omega_\mathrm{c} - \omega)$ is 2.45 at 0.1 of the support below $\omega_\mathrm{c}$. It is 20.6 at $10^{-3}$ and 23.9 at $10^{-5}$ of the support. A Gauss–Legendre rule converges slowly for such functions. So the function `_piece` takes the nearest edges below and above each piece: the ends of the support, $\omega_0$ and $\omega_\mathrm{c}$. A piece that is closer to an edge than its own width takes the variable $v$ of `_moments`. It is the square root of the distance from that edge:

$$
\omega = \omega_\mathrm{e} \pm v^2,\qquad d\omega = 2v\thinspace dv.
$$

Here $\omega_\mathrm{e}$ is the edge. The function `_moments` splits the distances of the piece from the edge into 4 parts (`EDGE_LEVELS`), each 0.1 of the one before (`EDGE_RATIO`). Each part takes the 4 nodes in $v$. A kernel $P \propto \vert\omega - \omega_\mathrm{e}\vert^{1/2}$ becomes $P\thinspace d\omega \propto 2v^2\thinspace dv$, a polynomial in $v$. A rule of 4 nodes integrates the polynomials up to the degree 7 exactly.

### In a time step

The method `SlowCompton.initialize_kernels` builds the rows for every photon bin and for the $\mathrm{e}^\pm$ bins from 2 up to the bin below $j_s$. The method `SlowCompton.first_fast_bin` gives $j_s$, the first grid point at or above $\gamma_0 = 10$ (`GAMMA_SLOW`): $j_s = 24$, at $\gamma_0$ = 11.02. So the exact kernel takes the bins from $\gamma_0$ = 1.22 to 9.97, and AM³'s kernel those from $j_s$ up. The bins 0 and 1 of the solver stay empty.

`SlowCompton.initialize_kernels` also stores the rows as the tables that a step reads. The docstring of `SlowCompton` gives their layout. The table `ph` holds the photons that go to each photon bin. The table `mv` holds the moves of the $\mathrm{e}^\pm$ by two bins or more. The two tables hold the entries times $2^{64}$ (`KERNEL_EXP`), as Float32 numbers. The rounding changes an entry by at most $2^{-24}$ of its value, about $6 \times 10^{-8}$. The sinks `leave` and the moves to the next bins, `down` and `up`, stay Float64.

The sink of a row is the sum of its stored entries and of the photons that leave the grid. So each row keeps the number of the photons exactly. The rounding changes the energy balance of a row a little. The energy that its photons gain and the energy that its $\mathrm{e}^\pm$ lose then differ. Take the sum of the energy changes of the photons of the row, with each change counted as positive. The rounding of the photon entries changes the energy by at most $2^{-24}$ of this sum. The moves of the $\mathrm{e}^\pm$ in the table `mv` change the energy of a piece by its mean change at most. This change is not above the sum for its photons. So their rounding adds at most as much. Together, the rounding makes a difference of at most $2 \times 2^{-24}$ of the sum, about $1.2 \times 10^{-7}$. This holds where no photons pile up at the highest grid point.

A photon of $\omega_0 \ge 30$ (`FAR_W0`) scatters in the Klein-Nishina regime. Its shares in the photon bins far below it, and its moves of the $\mathrm{e}^\pm$ there, change smoothly with its bin $l$. So a fit replaces these entries of the tables (`SlowCompton._fit_far`), where it holds to $10^{-6}$ of the largest entry of the row (`FAR_TOL`). For the entries that go to a bin from the photon bins $l \ge b$, the fit is a sum of 8 powers, $\sum_qc_qx_{l-b}^{q+1}$. Here $c_q$ are the coefficients, $q$ runs from 0 to 7, and $x_i = e^{-i\Delta}$. The comment of `FAR_W0` gives the first bin $b$ of a fit and what the fits change.

A step then needs the sums $s_q(b)$ of $x_{l-b}^{q+1}n_l$ over the photons $n_l$ of the bins $l \ge b$. For each $q$, one pass from the top bin down gives them for all $b$ (`SlowCompton._far_sums`):

$$
s_q(b) = x_1^{q+1}s_q(b + 1) + n_b.
$$

The sink of a row takes the fits in place of the entries that they replace (`SlowCompton._far_sinks`). So each row still keeps the number of the photons.

In each step, `SlowCompton.photons_part` turns the rows into the photon source `q_gamma` and the photon sink `a_gamma`, for a part of the photon bins. The parts take the $\mathrm{e}^\pm$ after their step. The method `SlowCompton.leptons` takes the photons at the start of the step. It sums the moves of the $\mathrm{e}^\pm$ of each bin $j$, at the grid point $\gamma_j$ (`SlowCompton._moves_of`). These are the rates $r_\downarrow$ and $r_\uparrow$ to the next bins below and above, and the rates to the bins further away. The moves to the next bins change the energy of an $\mathrm{e}^\pm$ at a mean rate, the numerator below. If this rate is negative, the solver takes it as the cooling of the bin:

$$
\frac{d\ln\gamma}{dt} = \frac{r_\uparrow(\gamma_{j+1} - \gamma_j) - r_\downarrow(\gamma_j - \gamma_{j-1})}{\gamma_j}.
$$

In `SlowCompton._moves_of`, `A_cool` is the rate divided by $\gamma_j - \gamma_{j-1}$ and multiplied by $1 - e^{-\Delta}$. This is the same, because $\gamma_j - \gamma_{j-1} = \gamma_j(1 - e^{-\Delta})$. The solver treats this cooling implicitly, in place of AM³'s inverse-Compton cooling of these bins (`SolverAlgorithm.slow_ic` in [solver.mojo](../../../src/am3_mojo/solver/solver.mojo)). A positive rate moves the $\mathrm{e}^\pm$ up one bin, at the rate divided by $\gamma_{j+1} - \gamma_j$. The net move keeps the mean change of the energy. It leaves out the spread of the energies between the neighbouring bins, the diffusion that thermal Comptonization needs. In the bins of the exact kernel, `AM3.get_t_pair_compton` reports the mean change of $\ln\gamma$ per unit time by all moves of the bin (`A_mean`). It reports no cooling where the photons heat.

The other moves of the bin $j$ are the net move up and the moves by two bins or more. They take the $\mathrm{e}^\pm$ out of the bin at the rate $R_j$, the sum of their rates (`move_sum`). The solver takes $R_j$ as a sink of the bin over the whole step (`SolverAlgorithm.slow_move`). Its test for escape alone (regime 1) leaves $R_j$ out (`StepPlan.set_rates` in [step.mojo](../../../src/am3_mojo/solver/step.mojo)). The $\mathrm{e}^\pm$ that leave the bin $j$ go to the bins $m$ of its moves, in proportion to their rates. Their shares $s_{jm}$ add up to 1 with the share $b_j$ below the grid (`SlowCompton.move_shares`).

Let $\delta t$ be the length of a time step. Write $z_j\delta t$ for the $\mathrm{e}^\pm$ per unit $\ln\gamma$ that the moves take out of the bin $j$ in a step. They arrive in the bin $m$ as the source $z_js_{jm}$. The step of the solver is linear in its source, so it ends at this density $n_1$ of the $\mathrm{e}^\pm$, per unit $\ln\gamma$:

$$
n_1 = u + \sum_jz_jv_j.
$$

Here $u$ is the step without this source. The step $v_j$ starts from no $\mathrm{e}^\pm$ and takes the source $s_j$ alone, the shares $s_{jm}$ of all bins $m$. Write $n_0$ for the density at the start of the step, $q$ for the source and $a$ for the sink rate. The index $j$ marks their values in the bin $j$. The loss of the bin $j$ in the step is $L_j = n_{0,j} - n_{1,j} + q_j\delta t$, plus the inflow from the bin above. The function `cooled_below_grid` in [cold_pairs.mojo](../../../src/am3_mojo/model/cold_pairs.mojo) splits this loss in the ratio of the rates ([Cooling below the grid](../gas_annihilation/README.md#cooling-below-the-grid)). With the cooling $A_j$ of the bin, $d\ln\gamma/dt$, the moves take this part of the loss (`LossSplit`):

$$
D_j = \frac{R_jL_j}{a_j + R_j + \vert A_j\vert/(1 - e^{-\Delta})}.
$$

Write $D_j(u)$ and $D_j(v_k)$ for this part in the steps $u$ and $v_k$. It is linear in the step. So the condition $z_j\delta t = D_j$ gives one equation for each bin with moves, with a matrix $W$:

$$
(1 - W)\thinspace z = z_u,\qquad W_{jk} = \frac{D_j(v_k)}{\delta t},\qquad z_{u,j} = \frac{D_j(u)}{\delta t}.
$$

The source $s_k$ brings at most $1 - b_k$ of an $\mathrm{e}^\pm$ per unit time into the bins that the solver evolves. Some of them are still there at the end of the step, so the moves of the step take out less. Write $\rho$ for the largest $R_j\delta t$, the largest share of a bin that the moves take in a step. The moves take out at most the share $\rho$ of the $\mathrm{e}^\pm$ that the step brings in. So a column of $W$ adds up to less than $1 - b_k$, and to at most $\rho(1 - b_k)$. Write $z^\ast$ for the solution of these equations. The method `SimulationManager._evolve_moving` in [manager.mojo](../../../src/am3_mojo/simulation/manager.mojo) reaches the moves in one of two ways. Up to $\rho$ = 0.1 (`MOVES_AT_START`), the step guesses the rates $z_j$ of the moves, with a factor $c_j$ (see below). It then corrects the bins that they leave by $d_j$:

$$
z_j = c_jR_jn_{0,j},\qquad d_j = (D_j - z_j\delta t)(1 - b_j).
$$

Here $R_jn_{0,j}$ is the rate of the moves at the start of the step. The solver steps the electrons, the positrons and their components as rows. The rows of the same sink have the same rates. While a process annihilates the $\mathrm{e}^\pm$, each charge has a sink of its own. Otherwise, all rows have the same sink. The totals of a sink are its rows of the electrons, the positrons or both. A sink without such a row takes all its rows as totals. Its other rows are its components.

The factor $c_j$ is the ratio of the moves of the last step to those at its start, both summed over the totals (`moves_ratio`). All rows of a sink share $c_j$. It lies between 0.25 and 4 (`MOVES_RATIO_LOW` and `MOVES_RATIO_HIGH`), and it is 1 where the last step gives no ratio. The docstring of `SimulationManager._evolve_moving` says why the guess takes this ratio.

One solution of the rows with the source of the guess then gives the moves $D_j$ of the step. A total takes them from its split. Their rate $D_j/\delta t$ differs from $z^\ast$ by $W(z - z^\ast)$, so by at most $\rho$ times the error of the guess. Each component takes a share of the moves of the totals (`SimulationManager._moves_by_share`, see below). The moves below the grid take the share $b_j$ of the moves of a row. Of the rest, the guess brought $z_j(1 - b_j)\delta t$ into the grid. So the bin $j$ takes back the difference $d_j$, and its source takes $d_j/\delta t$ (`SimulationManager._settle_moves`). The loss of each bin, and the $\mathrm{e}^\pm$ that cool below the grid, then stay those of the solver's step.

So the $\mathrm{e}^\pm$ that the solver moves out of the bin $j$ add up, $D_j = z_j(1 - b_j)\delta t + D_jb_j + d_j$. The step thus keeps their number. It places them as the step of $z^\ast$ does, but for the error of the guess. The moves of the bin $j$ take about $(z_j - z^\ast_j)(1 - b_j)\delta t$ more $\mathrm{e}^\pm$ to their targets than in that step. In a steady state, the ratio of the last step holds, so the guess is the solution, and $d_j$ = 0. The correction must not leave a bin below 0, beyond $10^{-15}$ of the $\mathrm{e}^\pm$ of its row (`MOVES_ROUNDING`). Otherwise, the rows start the step again in the other way.

Above $\rho$ = 0.1, the step takes the other way at once. There, the solver computes $u$ and the $v_j$ with its plan for the rates of the row (`run_evolution` in [evolve.mojo](../../../src/am3_mojo/simulation/evolve.mojo)). A total takes $z_u$ from its split. Each component takes a share of the $z_u$ of the totals, at the densities of $u$. Then each row takes the solution $z^\ast$ of its equations (`SimulationManager._solve_moves`). The elimination needs no pivots, as the columns of $W$ add up to less than 1 (`lu_columns_dominant` and `lu_solve` in [linalg.mojo](../../../src/am3_mojo/utils/linalg.mojo)).

After either way, $c_j$ takes the ratio of the moves of the step, $D_j/\delta t$ or $z^\ast_j$, to $R_jn_{0,j}$. Both are sums over the totals of the sink. The method `SimulationManager.Calc_Lep` calls `_evolve_moving` while the $\mathrm{e}^\pm$ have moves and $\delta t \gt 0$.

So where the split of the loss is exact, both ways keep the number of the $\mathrm{e}^\pm$. A steady state then does not depend on the time step or on the way. The split is exact where the solver takes the donor-cell equations (regime 2), escape alone or cooling alone. The exception is a window of regime 4 that loses its pile-up ([Kept as in AM³](../../reference/README.md#kept-as-in-am)). Such a window is a run of bins with the cooling alone along the characteristics. The chain of the inflows then passes that loss down, and the moves of the bins below take it. So they bring these $\mathrm{e}^\pm$ back onto the grid.

In a box with an escape time of $10^4$ s, hard photons move the $\mathrm{e}^\pm$ of the lowest bins. Its steady number of $\mathrm{e}^\pm$ is the same to $2 \times 10^{-11}$ of its value at $\delta t$ from 3 s to 300 s. At 3 s, every step takes the first way, and at 300 s, the second. The docstring of `SimulationManager._evolve_moving` gives more such results.

The split is approximate where the solver steps along the characteristics with the escape (regime 3). There, the cooling moves the $\mathrm{e}^\pm$ by ten bins or more in a step, and the escape matters too. Ten is the default of `AM3.set_solver_threshold_matrix`. The loss of a bin can then come out below 0. The moves take such a loss as it is, so they stay linear in the densities (`LossSplit.run`).

This error and rounding can also give an entry of $W$ or of $z_u$ below 0 in the second way. The step takes 0 for it. Then $W$ has no entry below 0.

The error of the split can also make a column of $W$ add up to $1 - b_k$ or more. But the moves take an $\mathrm{e}^\pm$ out at a rate of at most $\rho/\delta t$, and once at most. Take an $\mathrm{e}^\pm$ that $s_k$ brings in at the time $t$ of the step. The moves take it out with a chance of at most $1 - e^{-\rho(1 - t/\delta t)}$. Over the step, the mean of this chance is $1 - (1 - e^{-\rho})/\rho$, below 1. Such a column takes the bound $(1 - b_k)(1 - (1 - e^{-\rho})/\rho)$ instead (`SimulationManager._solve_moves`). So the columns of $W$ add up to less than 1. Then $(1 - W)^{-1}$ is the sum of the powers of $W$, with no entry below 0. With $z_u$ at least 0, no $z^\ast_j$ comes out below 0.

Each component takes a share of the moves of the totals of a bin (`SimulationManager._moves_by_share`). Its share is the integral of its density over the step, divided by that of the totals. The rows of a sink have the same rates, so these shares are exact where the integrals are. Write $k_j = \vert A_j\vert/(1 - e^{-\Delta})$ for the rate at which the cooling moves the $\mathrm{e}^\pm$ of the bin $j$ to the bin below. The rate of all losses of the bin is $r_j = a_j + R_j + k_j$. Let $x = r_j\delta t$, $\phi_1 = (1 - e^{-x})/x$ and $\phi_2 = (x - 1 + e^{-x})/x^2$. Let $\phi_3 = (x^2/2 - x + 1 - e^{-x})/x^3$. Take the source of the bin and its inflow from the bin above as $F_0 + gt/\delta t$, with $t$ the time in the step. In the donor-cell equations, the bin then ends at $n_{1,j} = n_{0,j}e^{-x} + (F_0\phi_1 + g\phi_2)\delta t$. With $F_0$ from this end, the integral of its density over the step is (`LossSplit.integral`):

$$
I_j = \delta t\left(n_{0,j}\phi_1 + (n_{1,j} - n_{0,j}e^{-x})\frac{\phi_2}{\phi_1} + g\delta t\left(\phi_3 - \frac{\phi_2^2}{\phi_1}\right)\right).
$$

The cooling of the bin above gives $g = k_{j+1}(n_{1,j+1} - n_{0,j+1})$ (`LossSplit.ramp`). So $I_j$ is exact where the inflow changes linearly in the step, and for escape alone. It is linear in the densities, and the components add up to the totals. So the shares of the components add up to 1.

With $g$ = 0, $I_j$ is at least 0 for densities at least 0. Its factor of $n_{0,j}$ is then $(1 - (1 + x)e^{-x})/(x^2\phi_1)$, and that of $n_{1,j}$ is $\phi_2/\phi_1$. Take an empty bin below an empty bin that starts to fill. Its inflow then grows linearly from 0. There, $I_j$ with $g$ = 0 comes out 3/2 to 2 times too large, from small to large $x$.

At a steep front of $\mathrm{e}^\pm$ that cool into the bin, the inflow grows faster. Then $I_j$ can come out below 0 for a row of a sink. All rows of the sink then take $I_j$ with $g$ = 0 in that bin (`SimulationManager._held`). The chain of the totals can also pass moves down through bins that no row holds $\mathrm{e}^\pm$ in. Such a bin takes the shares of the nearest bin above that holds $\mathrm{e}^\pm$, because it moves the inflow from there. So no share is below 0, and the shares add up to 1 in both cases.

The loss $L_j$ of a bin is a difference of nearly equal numbers where the step changes the bin little. In the tail of a spectrum, below bins that hold many more $\mathrm{e}^\pm$, it carries the rounding of those bins. This rounding can outgrow the loss. So the chain of the inflows carries a bound of its rounding. Where the bound exceeds 0.01 of the loss (`LOSS_TRUST`), the bin takes a local estimate, $r_j$ times $I_j$ with $g$ = 0 (`LossSplit._local`). The estimate holds the rounding of the bin alone, and it is exact in a steady state. The docstring of `LossSplit.run` gives the bound, and the bins that take the estimate or keep a loss of 0.

The shares add up in both ways, so the components keep their sum. A component keeps its own number where its shares are exact. Take the components of the pairs and the electrons of the neutron decay in the scenario `leptohadronic_all`. They add up to the pairs (`AM3.get_pairs`) to $2.1 \times 10^{-12}$ of the value of a bin.

The shares are exact where the inflow into a bin changes linearly in the step. Compare the spectra with those of a split for each row, which is exact at the peak in regime 2. In `leptohadronic_all`, the injected pairs then differ by at most $5.3 \times 10^{-4}$. With $g$ = 0, an inflow that does not change in the step, they differ by $1.4 \times 10^{-3}$. The docstring of `SimulationManager._moves_by_share` gives the other results of these comparisons.

While the step follows the cold $\mathrm{e}^\pm$, the moves below the grid go to them, the share $b_j$ of $D_j$ or of $z^\ast_j\delta t$. Otherwise these $\mathrm{e}^\pm$ leave the grid. A move into the top bin is a source there, and the solver keeps that bin empty. So these $\mathrm{e}^\pm$ leave the grid, as the $\gamma\gamma$ pairs above it do (`slow_row`).

The methods `SimulationManager._slow_compton_cooling` and `SimulationManager._slow_compton_photon_rates` pass the rates to the solvers and to the photons. With the exact kernel on, AM³'s photon sink and emission take the $\mathrm{e}^\pm$ from $j_s$ up (`SimulationManager._slow_top`).

### The cold electrons and positrons

The $\mathrm{e}^\pm$ below the grid, $\gamma \lt 1.16$, are the cold ones of [cold_pairs.mojo](../../../src/am3_mojo/model/cold_pairs.mojo). They exist while the step follows the gas annihilation (`AM3.set_process_gas_annihilation`). They scatter the photons as electrons at rest, with the Klein–Nishina kernel above. The method `TargetGas.Calc_Compton_at_rest` in [target_gas.mojo](../../../src/am3_mojo/physics/target_gas/target_gas.mojo) gives the scattered photons and the recoiling $\mathrm{e}^\pm$ of one electron at rest. A scattering gives the $\mathrm{e}^\pm$ the kinetic energy $\omega_0 - \omega$, so hard photons kick some of them back onto the grid.

Let $r_\mathrm{k}$ be the rate at which the photons kick one cold $\mathrm{e}^\pm$ onto the grid, the sum of `q_rest_recoil` over the grid. In a step, the kicks drain the cold $\mathrm{e}^\pm$ of the step start as $e^{-r_\mathrm{k}t}$. With $x = r_\mathrm{k}\delta t$, the step kicks the share $1 - e^{-x}$ of them onto the grid, with the spectrum of the recoils. Over the step, they hold on average the share $\phi = (1 - e^{-x})/x$ of their start, with $\phi$ = 1 at $x$ = 0. So the kicked $\mathrm{e}^\pm$ enter the grid at the rate $r_\mathrm{k}\phi$ times the cold $\mathrm{e}^\pm$ of the step start. The photons scatter on the same mean, $\phi$ times the cold $\mathrm{e}^\pm$ of the step start (`cold_mean`). So they lose the energy that the kicked $\mathrm{e}^\pm$ take, and that of the recoils that stay below the grid.

The kicked $\mathrm{e}^\pm$ join the target-gas component of the pairs. The step of the cold $\mathrm{e}^\pm$ takes them out of the store (`SimulationManager._step_cold_pairs`). The feed of a step joins the cold $\mathrm{e}^\pm$ at its end, so the photons kick it only in the next step. Where the kicked $\mathrm{e}^\pm$ come back within a step, a step longer than $1/r_\mathrm{k}$ thus kicks too few of them. The methods `SimulationManager._cold_kicks` and `SimulationManager._slow_compton_photon_rates` compute the kicks and the photons.

Take a closed box with a photon line at $4m_ec^2$. In its steady state, the photons lose 1.2 times the energy of the kicks at every time step from 3 s to $3 \times 10^4$ s. The rest of their loss heats the $\mathrm{e}^\pm$ of the grid.

### Switches

The method `AM3.set_process_slow_electron_compton` in [am3class.mojo](../../../src/am3_mojo/api/am3class.mojo) switches the process. It is on by default, and it needs `AM3.set_process_electron_compton`. Set it before `AM3.init_kernels`. The photons are the component `AM3.get_photons_slow_electron_compton`. As for AM³'s kernel, the photons follow `AM3.set_process_electron_compton_emission`, the cooling of the $\mathrm{e}^\pm$ follows `AM3.set_process_electron_compton_cooling`, and the photon loss follows `AM3.set_process_compton_photon_energy_loss`.
