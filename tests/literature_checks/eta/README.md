# Eta mesons

Photo-hadronic interactions (of nucleons with photons) and proton-proton ($\mathrm{pp}$) collisions make $\eta$ mesons. The $\eta$ decay at once, and their [decays](#decays) make pions ($\pi^\pm$ and $\pi^0$) and photons ($\gamma$). This page starts from the photo-hadronic interactions of [Hümmer et al. (2010)](https://arxiv.org/abs/1002.1310) and the $\mathrm{pp}$ pions of [Kelner et al. (2006)](https://arxiv.org/abs/astro-ph/0606058), which AM³ uses. It takes the $\eta$ of both from measured cross sections and spectra, which the sections cite. The data module [eta_photoproduction.py](../../support/measured/eta_photoproduction.py) holds the photo-hadronic ones. The listings of the Particle Data Group ([PDG 2026](https://pdg.lbl.gov/2026/)) give the width and the decays of the $\eta$.

From these sources, the page derives the equations and tables that the Mojo code uses, and it names the struct or function for each. The module [eta_production.py](eta_production.py) checks every step: `.venv/bin/python tests/literature_checks/common/run.py eta_production`.

## Production in photo-hadronic interactions

AM³'s photo-hadronic interactions follow [Hümmer et al. (2010)](https://arxiv.org/abs/1002.1310). The [kaon page](../kaons/README.md#production-in-photo-hadronic-interactions) describes their framework. To these interactions, this page adds the reactions $\gamma\mathrm p \to \eta\mathrm p$ of a proton $\mathrm p$ and $\gamma\mathrm n \to \eta\mathrm n$ of a neutron $\mathrm n$. In them, the nucleon keeps its type. At higher photon energies, it also adds $\eta$ to Hümmer et al.'s [multi-pion types](#the-multi-pion-types).

[Hümmer et al.](https://arxiv.org/abs/1002.1310) take their resonances from the event generator SOPHIA ([Mücke et al. 2000](https://arxiv.org/abs/astro-ph/9903478)). Their Table 2 gives the resonance N(1535) the branching ratio 45 % into their pion channel. In SOPHIA, N(1535) also decays into a nucleon and an $\eta$ ($\mathrm N\eta$), with 55 % (Mücke et al.'s Table 4). Hümmer et al. have no $\eta$, so their model lacks this branch. SOPHIA's N(1535) peaks at 27.244 μb on a proton (Mücke et al.'s Table 2). So its $\mathrm N\eta$ branch peaks at 15.0 μb. The measured $\gamma\mathrm p \to \eta\mathrm p$ peaks at 16.0 μb, at the photon energy $\epsilon_r$ = 0.781 GeV in the rest frame of the nucleon. So the code's $\eta$ take the place of the missing branch and count nothing twice.

### The steps

As for the two-body kaon channels, the code takes these reactions in steps of the photon energy $\epsilon_r$ in the rest frame of the nucleon. In each step, the cross section is constant. So a step has the response function of the kaon page's section [Channels of constant cross section](../kaons/README.md#channels-of-constant-cross-section). A step's cross section is the mean of the measured cross section over the step. The $\eta$ takes the fraction $\chi$ of the energy of the nucleon. A step's $\chi$ is the mean over the step, weighted by the cross section. The function `pg_eta_steps` in [eta.mojo](../../../src/am3_mojo/physics/proton_gamma/eta.mojo) holds the table, one `PGEtaStep` per row.

| $\epsilon_r$ [GeV] | $\gamma\mathrm p \to \eta\mathrm p$ | $\gamma\mathrm n \to \eta\mathrm n$ |
|---|---|---|
| 0.708–0.75 | 11.1 μb, $\chi = 0.371$ | 8.98 μb, 0.371 |
| 0.75–0.85 | 14.9 μb, 0.378 | 9.77 μb, 0.378 |
| 0.85–1.0 | 7.26 μb, 0.388 | 5.78 μb, 0.388 |
| 1.0–1.25 | 3.06 μb, 0.403 | 3.87 μb, 0.402 |
| 1.25–1.65 | 2.09 μb, 0.418 | 1.96 μb, 0.418 |
| 1.65–2.2 | 1.34 μb, 0.435 | 1.21 μb, 0.435 |
| 2.2–3.0 | 0.757 μb, 0.449 | 0.680 μb, 0.449 |
| 3.0–5.0 | 0.301 μb, 0.463 | 0.271 μb, 0.463 |

The thresholds are $\epsilon_r$ = 0.7078 GeV for the proton and 0.7076 GeV for the neutron. So the first step starts just above both. As for the kaons, the last step ends at 5 GeV. Above this energy, the [multi-pion types](#the-multi-pion-types) make the $\eta$.

### The energy fraction of an η

An $\eta$ takes the energy fraction of a two-body kaon (the kaon page's section [The energy fraction of a two-body kaon](../kaons/README.md#the-energy-fraction-of-a-two-body-kaon)). The nucleon takes the place of the hyperon, and the $\eta$ that of the kaon. In the center-of-momentum frame, the $\eta$ leaves at the angle $\theta$ to the photon. With the mean $\langle\cos\theta\rangle = 0$, the fraction is:

$$
\chi = \frac{s-m_N^2+m_\eta^2}{2s},\qquad s = m_N^2 + 2m_N\epsilon_r.
$$

Here $s$ is the squared energy in the center-of-momentum frame. The masses of the nucleon and the $\eta$ are $m_N$ and $m_\eta$. For the pions of their resonances, Hümmer et al. also take $\langle\cos\theta\rangle \simeq 0$ (their Sec. 3.2). Near threshold, the resonance N(1535) makes most of the $\eta$. It has spin 1/2, so it decays isotropically. Above 1.5 GeV, the $\eta$ go mainly forward ([Crede et al. 2005](https://arxiv.org/abs/hep-ex/0311045)). This lowers their $\chi$, as it does for the kaons. The code keeps $\langle\cos\theta\rangle = 0$, so above 1.5 GeV its $\chi$ is too large.

### The data

Three experiments measured the cross section of $\gamma\mathrm p \to \eta\mathrm p$:

| Data | $\epsilon_r$ [GeV] | Points | HEPData |
|---|---|---|---|
| [McNicoll et al. (2010)](https://arxiv.org/abs/1007.0777), Crystal Ball at MAMI | 0.7104–1.3948 | 120 | [ins860725](https://www.hepdata.net/record/ins860725), Table 1 |
| [Crede et al. (2009)](https://arxiv.org/abs/0909.1248), CBELSA/TAPS | 0.875–2.525 | 34 | [ins836340](https://www.hepdata.net/record/ins836340), Table 55 |
| [Crede et al. (2005)](https://arxiv.org/abs/hep-ex/0311045), CB-ELSA | 0.774–2.887 | 36 | [ins633776](https://www.hepdata.net/record/ins633776), Table 1 |

The ranges run from the center of the first bin to that of the last. As on the kaon page, the cross section follows the first of these rules that applies:

1. Within the data, each data set is interpolated linearly between its bins. Where several data sets cover an energy, their values are averaged.
2. Between the threshold and the first bin, the cross section rises linearly from zero.
3. Above 2.887 GeV, where the data end, the cross section falls as a power law of the photon energy $E$, $\propto E^{-2.20}$. The law is fitted to the 26 points of the last GeV of data.

[Braunschweig et al. (1970)](https://www.hepdata.net/record/ins63065) measured $\gamma\mathrm p \to \eta\mathrm p$ at the photon energies 4 and 6 GeV (HEPData Tables 1 and 2). They give the cross section $d\sigma/dt$ per unit of $t$, the squared four-momentum that the nucleon takes. They measured up to $\vert t\vert$ = 1.37 GeV² at 4 GeV and 1.18 GeV² at 6 GeV. Over these ranges, their $d\sigma/dt$ integrates to 0.241 and 0.114 μb. These values lie 14 % and 1 % below the power law. Their normalization has an error of 19 %.

[Werthmüller et al. (2014)](https://arxiv.org/abs/1407.6974) measured both reactions on deuterium, in the same bins of the energy $W$ in the center-of-momentum frame. Their 44 bins run from $W$ = 1.4925 to 1.875 GeV ([ins1308107](https://www.hepdata.net/record/ins1308107), tables gp-tcs and gn-tcs). A proton of these $W$ meets photons of $\epsilon_r$ = 0.718–1.404 GeV. The cross section of $\gamma\mathrm p \to \eta\mathrm p$ is $\sigma_p$, and that of $\gamma\mathrm n \to \eta\mathrm n$ is $\sigma_n$. The factor $R$ is the ratio of Werthmüller et al.'s two cross sections, $\sigma_n$ over $\sigma_p$, in a bin, at the $\epsilon_r$ of a proton. The code takes $\sigma_n = R\thinspace\sigma_p$. It takes the ratio, not the neutron's cross section itself, because the effects of the deuteron largely cancel in it. Below their first bin, $R$ is that of the first bin, 0.900. Above their last bin, $R$ is the ratio of their mean cross sections over their last 0.6 GeV, 0.899. This is rule 3 of the kaon page. Over their last 0.2 GeV, this ratio is 0.997. The neutron has a narrow peak that the proton lacks, and $R$ reaches 1.79 at $W$ = 1.675 GeV. Through this peak, the neutron's cross section exceeds the proton's in the step 1.0–1.25 GeV.

### The multi-pion types

[Hümmer et al.](https://arxiv.org/abs/1002.1310) describe the production of two or more pions by the types M1–M7 of their Table 6. The kaon page's section [Kaons in multi-pion production](../kaons/README.md#kaons-in-multi-pion-production) introduces them. Each type covers a range of $\epsilon_r$ and has one cross section $\sigma$ there. Its pions have a low-energy and a leading part, each with its own number of pions and energy fraction. The types name only pions. This page adds $\eta$ to M4–M7, the types above $\epsilon_r$ = 5 GeV.

Two measured ratios fix these $\eta$. The first is the number of the $\eta$ over that of the $\pi^0$, $r_N$. The second is the ratio of their energies, $r_E$. [Aguilar-Benitez et al. (1991)](https://doi.org/10.1007/BF01551452) (NA27) measured both mesons in $\mathrm{pp}$ collisions at the beam momentum 400 GeV/c. In a type, as in these collisions, the energetic mesons come from a nucleon. NA27's $\pi^0$ include those of the decays of their $\eta$. Hümmer et al. take the $\pi^0$ of their types from SOPHIA, which also lets its unstable particles decay ([Mücke et al. 2000](https://arxiv.org/abs/astro-ph/9903478)).

Per collision, NA27 find 0.30 ± 0.02 $\eta$ and 3.87 ± 0.12 $\pi^0$ (their Table 4). So am3_mojo takes $r_N$ = 0.078, with an error of 0.006. Feynman's $x_F$ is the momentum of a meson along the beam, over its largest value, in the center-of-momentum frame. The energies follow from the cross sections per unit $x_F$ of the two mesons, their spectra $d\sigma/dx_F$. These are Tables 6 and 2 of NA27's [HEPData record](https://www.hepdata.net/record/ins314091). The record gives the centers of their bins right, but most edges wrong. So the sums take contiguous bins around these centers. Weighted with $x_F$, the spectra add up to 0.494 mb for the $\eta$ above $x_F$ = 0.021 and to 3.02 mb for the $\pi^0$ above 0.006. Their ratio is 0.164 ± 0.011. The energy of a meson also includes its momentum across the beam, $p_T$, which NA27's $d\sigma/dp_T^2$ give (Tables 58 and 54). With it, the ratio of the energies is 0.155. So am3_mojo takes $r_E$ = 0.16.

Data at other energies agree with $r_N$. The energy of a collision in the center-of-momentum frame is $\sqrt{s}$. At $\sqrt{s}$ = 3.18 GeV, [Agakishiev et al. (2012)](https://arxiv.org/abs/1112.3607) (HADES) measured 1.14 ± 0.2 mb for the $\eta$ and 18 ± 2.7 mb for the $\pi^0$ in $\mathrm{pp}$ collisions (their Table 1). M4 starts at $\sqrt{s}$ = 3.20 GeV. HADES's ratio is 0.063 ± 0.015, 1.0 standard deviation below $r_N$. M7 ends at $\sqrt{s}$ = 3.1 TeV. The ratios of ALICE at 2.76 and 8 TeV, which the section [The spectrum above 100 GeV](#the-spectrum-above-100-gev) gives, lie within 1.1 standard deviations of $r_N$. So the code uses the same $r_N$ and $r_E$ in the four types.

Per interaction, the low part of a type makes $M_l$ $\pi^0$ with the energy fraction $\chi_l$. Its leading part makes $M_h$ $\pi^0$ with the fraction $\chi_h$. The leading $\eta$ take the fraction $\chi_h$ too, and $r_E$ of the energy of the leading $\pi^0$. So their number is $M_h^\eta = r_E M_h$. The low $\eta$ take the rest of the number and of the energy. Their number $M_l^\eta$ and their energy fraction $\chi_l^\eta$ are:

$$
M_l^\eta = r_N\left(M_l + M_h\right) - r_E M_h,\qquad \chi_l^\eta = \frac{r_E\thinspace\chi_l M_l}{M_l^\eta}.
$$

A type makes the same $\pi^0$ from a proton and from a neutron, so its $\eta$ are the same too:

| Type, $\epsilon_r$ [GeV] | $\sigma$ [μb] | $M_l^\eta$, $\chi_l^\eta$ | $M_h^\eta$, $\chi_h$ |
|---|---|---|---|
| M4, 5–50 | 120 | 0.0945, 0.164 | 0.0256, 0.35 |
| M5, 50–500 | 120 | 0.218, 0.0441 | 0.0320, 0.5 |
| M6, 500–5000 | 120 | 0.378, 0.0152 | 0.0432, 0.5 |
| M7, $5000\text{–}5 \times 10^6$ | 120 | 0.571, 0.00426 | 0.0416, 0.6 |

The function `_multi_pion_eta` in [eta.mojo](../../../src/am3_mojo/physics/proton_gamma/eta.mojo) evaluates the two equations, and `pg_eta_steps` adds the two parts of each type to its list.

Below 5 GeV, the code makes no $\eta$ with pions, such as those of $\gamma\mathrm p \to \eta\pi^0\mathrm p$. The ratio $r_N$ gives 7.0 μb of $\eta$ for M3 (1.5–5 GeV). This is an upper estimate, as $r_N$ falls toward the threshold of these reactions.

### The source and the products

The $\eta$ source is that of the kaon page's section [The kaon source](../kaons/README.md#the-kaon-source). Its cross section $\sigma$ and its $\chi$ are those of a step or of a part of a type. Per unit $\ln E_\eta$, the source of the $\eta$ of energy $E_\eta$ is:

$$
E_\eta\thinspace Q_\eta(E_\eta) = \sum_{c,N} M_{c,N}\thinspace\Big[E_N N_N\thinspace t_{c,N}^{-1}\Big]_ {E_N = E_\eta/\chi_{c,N}}.
$$

Here $Q_\eta$ is the source of the $\eta$ per unit energy and time. A nucleon $N$ of energy $E_{N}$ interacts in the step or part $c$ at the rate $t_{c,N}^{-1}$. Each interaction makes $M_{c,N}$ $\eta$ with the energy fraction $\chi_{c,N}$. A step makes one $\eta$, and a part makes the number of the table above. The density of these nucleons per unit energy is $N_{N}$. The method `PGEta.sources` in [eta.mojo](../../../src/am3_mojo/physics/proton_gamma/eta.mojo) shares these $\eta$ between two hadron bins, as for the kaons.

The $\eta$ then decay at once. From here on, $E$ is the energy of any particle, and $\Delta$ is the step of the grids in $\ln E$. A product $q$ of the decay takes the fraction $x_k = e^{-k\Delta}$ of the energy of the $\eta$, with an integer $k$. The table $T_{\eta\to q}(x_k)$ of the section [On the grid](#on-the-grid) holds the number of products $q$ per $\eta$ and per unit logarithm of this fraction. An $\eta$ in the hadron bin $l$ makes the products $q$ in the bin $l-k$ of their grid. Per unit $\ln E$, it makes $T_{\eta\to q}(x_k)\thinspace\Delta$ of them there. The hadron grid starts at 1 GeV, and the code drops the $\eta$ below it with their products. So the steps make no $\eta$ from nucleons below 2.2–2.7 GeV, by step.

The $\pi^\pm$ of the decays join the pions of the photo-hadronic interactions. As all photo-hadronic $\pi^0$, their $\pi^0$ decay into photons at once. These photons join the photons of the photo-hadronic $\pi^0$ decays, and so do the photons of the $\eta$ decays.

### Energy bookkeeping

The two-body kaon channels are not in AM³'s kernels for the nucleons' energy loss and re-injection, and neither are the steps of the $\eta$. So the energy of these $\eta$ is not taken from the nucleons. In their Sec. 4.5, [Hümmer et al.](https://arxiv.org/abs/1002.1310) also neglect the effect of their channel of the kaon $\mathrm K^+$ on the cooling of the nucleons. At every photon energy, these $\eta$ carry at most 3.5 % of the energy of AM³'s pions of the same interactions for a proton. For a neutron, they carry at most 2.5 %.

The $\eta$ of the multi-pion types take the place of pions instead, as the kaons do (the kaon page's sections [Energy bookkeeping](../kaons/README.md#energy-bookkeeping) and [Charge bookkeeping](../kaons/README.md#charge-bookkeeping)). The $\eta$ of a type take the energy $r_E\left(\chi_l M_l + \chi_h M_h\right)$, in units of the energy of the nucleon. This is 4.9, 5.8, 6.2 and 6.3 % of the energy of all pions of M4, M5, M6 and M7. The code leaves out this share of the type's pions, with no net charge, because the $\eta$ are neutral. So the nucleons lose what they lose in AM³. The decays of the $\eta$ give a part of the energy back to pions, and more of it to photons. The photons of these types then gain 6.7–8.0 % in energy, and their charged pions lose 3.6–4.3 %. The method `PGEta.set_pion_cuts` in [eta.mojo](../../../src/am3_mojo/physics/proton_gamma/eta.mojo) computes the shares for each pion, and `PGEta.cut_pions` applies them.

## Production in pp collisions

AM³ makes its pions in $\mathrm{pp}$ collisions with the pion spectrum of [Kelner, Aharonian & Bugayov (2006)](https://arxiv.org/abs/astro-ph/0606058) above a transition energy $E_t$. Below $E_t$, it uses a $\delta$-functional approximation. In this approximation, all pions of a collision have one energy. am3_mojo makes the $\eta$ in the same two ranges of the proton energy. Per $\mathrm{pp}$ collision, the $\eta$ are about 0.08 of the $\pi^0$.

### The spectrum above 100 GeV

As on the [hyperon page](../hyperons/README.md), $x = E_\eta/E_p$ is the share of the proton energy $E_p$ that an $\eta$ of energy $E_\eta$ takes. The number of $\eta$ per inelastic collision in $d{x}$ is $F_\eta(x, E_p)\thinspace dx$. Above the transition energy $E_t$ = 100 GeV of AM³'s pions, am3_mojo takes:

$$
F_\eta(x, E_p) = c_\eta\left(0.55 + 0.028\ln x\right)\left(1 - \frac{m_\eta}{xE_p}\right)F_\pi(x, E_p).
$$

Without the factor $c_\eta$, this is eq. 13 of [Kelner, Aharonian & Bugayov (2006)](https://arxiv.org/abs/astro-ph/0606058), their fit to the $\eta$ of the event generator SIBYLL. The factor $c_\eta$ is a constant, which am3_mojo fits to measured data below. Here $F_\pi$ is the pion spectrum of their eq. 12, which gives AM³'s pions, with the $\pi^0$ mass in its threshold factor. The mass of the $\eta$ is $m_\eta$. The code sets $F_\eta = 0$ for $xE_p \le m_\eta$ and for $x \ge 1$. It also sets $F_\eta = 0$ below $x = 2.9 \times 10^{-9}$, where $0.55 + 0.028\ln x$ is negative. This matters only above $E_p = 1.9 \times 10^8$ GeV. The function `pp_eta_F` in [eta.mojo](../../../src/am3_mojo/physics/proton_proton/eta.mojo) gives $F_\eta$.

A measurement at the beam momentum 400 GeV/c tests eq. 13. At 400 GeV/c, Kelner et al.'s eq. 13 gives 0.928 $\eta$ per collision. [Aguilar-Benitez et al. (1991)](https://doi.org/10.1007/BF01551452) (NA27) measured 0.30 ± 0.02 there (their Table 4, p. 12 of the preprint CERN-PPE/91-21). So am3_mojo fits the factor $c_\eta$ to NA27's spectrum $d\sigma/dx_F$ of the $\eta$ at 400 GeV/c, where $\sqrt{s}$ = 27.4 GeV. The spectrum has ten bins from $x_F$ = 0.021 to 1, Table 6 of their [HEPData record](https://www.hepdata.net/record/ins314091) (their Fig. 17). The record gives the centers of the bins right, but its edges lie 100 half widths from the centers. The fit takes the edges 0.021, 0.05, 0.10, 0.15, 0.20, 0.3, 0.4, 0.5, 0.6, 0.8 and 1.0. The bins then add up to 4.04 mb, and NA27 measured 4.03 ± 0.26 mb for $x_F$ > 0.021 (p. 9). The fit divides by NA27's inelastic cross section of 32.8 mb (p. 3).

NA27's $\eta$ hold those of the decays of a heavier meson, the $\eta'$, so am3_mojo makes them too. It makes no other products of the $\eta'$.

The fit converts $x_F$ into $x$ as the hyperon page does (its section [The spectrum above 100 GeV](../hyperons/README.md#the-spectrum-above-100-gev)), with one transverse mass $m_T$. Here $m_T^2 = m_\eta^2 + p_T^2$, with the transverse momentum $p_T$ of the $\eta$. For the largest momentum in $x_F$, the fit takes the momentum $p^\ast$ of the beam proton in the center-of-momentum frame, as the hyperon page does. With $\sqrt{s}/2$ in its place, $c_\eta$ changes by 0.2 %. NA27's $d\sigma/dp_T^2$ of the $\eta$ (Table 58 of the same record, their Fig. 20) gives a mean transverse mass 0.237 GeV above $m_\eta$. The record's first eight bins of $p_T^2$ have the same fault as the bins of $x_F$. The fit takes $m_T = m_\eta$ + 0.24 GeV. With 0.20 or 0.28 GeV in place of 0.24 GeV, $c_\eta$ changes by 2 %. The fit weights each bin by its error. Its $\chi^2$ is the sum over the bins of the squared deviations, each in units of its error:

| $c_\eta$ | $\chi^2$ | Points |
|---|---|---|
| 0.3234 | 12.38 | 10 |

The bin from $x_F$ = 0.05 to 0.10 lies 2.3 standard deviations above the spectrum. The other nine lie within 1.4 standard deviations of it. The spectrum gives these numbers of $\eta$ per collision:

| $E_p$ [GeV] | $10^2$ | $10^3$ | $10^4$ | $10^5$ | $10^6$ | $10^8$ |
|---|---|---|---|---|---|---|
| $\eta$ | 0.188 | 0.384 | 0.626 | 0.905 | 1.20 | 1.77 |

Other data check the spectrum:

- At 400 GeV/c, the spectrum gives 0.300 $\eta$ per collision. NA27 extrapolate their own fit to $x_F$ = 0 and find 0.30 ± 0.02 (Table 4).
- [Jancso et al. (1977)](https://www.hepdata.net/record/ins119346) give 0.92 ± 0.58 $\eta$ per collision at $\sqrt{s}$ = 53 GeV (HEPData Table 4). The spectrum gives 0.423, 0.9 standard deviations below.
- At mid-rapidity, a particle's velocity along the beam is close to zero in the center-of-momentum frame. [Acharya et al. (2018)](https://arxiv.org/abs/1708.08745) (ALICE) give the ratio of the $\eta$ and $\pi^0$ yields at mid-rapidity (their Table 6, p. 20). It is 0.050 ± 0.025 at $\sqrt{s}$ = 8 TeV and 0.139 ± 0.078 at 2.76 TeV, the errors added in quadrature. At mid-rapidity, an $\eta$ of transverse mass $m_T$ has $x \approx m_T/\sqrt{s}$. ALICE's mean transverse momenta of the $\eta$ are 0.929 GeV/c at 8 TeV and 0.647 GeV/c at 2.76 TeV. At these $x$, $F_\eta/F_\pi$ is 0.097 and 0.105. This is 1.9 standard deviations above their ratio at 8 TeV and 0.4 below it at 2.76 TeV. These $x$ lie below $10^{-3}$, where Kelner et al. do not test their $F_\pi$.

AM³'s pions come from SIBYLL, but am3_mojo fits its $\eta$ to NA27. At 400 GeV/c, $F_\pi$ gives 2.73 $\pi^0$ per collision. NA27 measured 3.87 ± 0.12 (Table 4), 0.36 of them from the decays of their $\eta$.

### Below 100 GeV

As for the [hyperons](../hyperons/README.md#below-100-gev), a $\delta$-functional approximation applies below $E_t$. The proton has the mass $m_p$ and the kinetic energy $T_p = E_p-m_p$. The center-of-momentum frame has the Lorentz factor $\gamma_\mathrm{cm} = (E_p + m_p)/\sqrt{s}$. The mean $x$ of $F_\eta(x, E_t)$ is $\langle x\rangle$. So the factor $K_\eta = E_t\langle x\rangle/(E_t-m_p)$ is the mean fraction of $T_p$ per $\eta$ at $E_t$. Each collision makes $\tilde n_\eta$ $\eta$ of the energy $E_\eta = \max(K_\eta T_p, \gamma_\mathrm{cm}m_\eta)$. The floor $\gamma_\mathrm{cm}m_\eta$ is the energy of an $\eta$ at rest in the center-of-momentum frame, and it takes over below $E_p$ = 23.9 GeV. The number per collision is:

$$
\tilde n_\eta(E_p) = n_t\left(\frac{1 - s_\mathrm{th}/s}{1 - s_\mathrm{th}/s_t}\right)^{a_\eta}\left(\frac{s}{s_t}\right)^{b_\eta},\qquad n_t = \int_0^1F_\eta(x, E_t)\thinspace dx,\qquad s = 2m_p^2 + 2m_pE_p.
$$

Here $s$ is the squared energy of the $\mathrm{pp}$ collision in the center-of-momentum frame. Its value at $E_t$ is $s_t$, and its value at the threshold is $s_\mathrm{th}$. The exponents are $a_\eta$ and $b_\eta$. The threshold of $\mathrm{pp} \to \mathrm{pp}\eta$ is $\sqrt{s_\mathrm{th}} = 2m_p + m_\eta$, at the beam momentum 1.98 GeV/c. At $E_t$, $\tilde n_\eta$ equals the $n_t$ of the spectrum, so the number of $\eta$ per collision is continuous. The spectrum gives $n_t$ = 0.1879, $\langle x\rangle$ = 0.08604 and $K_\eta$ = 0.08685. The inelastic cross section of $\mathrm{pp}$ collisions is $\sigma_\mathrm{inel}$, that of the hyperon page (its section [On the grid](../hyperons/README.md#on-the-grid)). The exponents $a_\eta$ = 1.214 and $b_\eta$ = 0.7499 are a least-squares fit to six cross sections of $\mathrm{pp} \to \mathrm{pp}\eta$ over $\sigma_\mathrm{inel}$:

- [Bergdolt et al. (1993)](https://www.hepdata.net/record/ins364575): 90 ± 15, 790 ± 120 and 3460 ± 690 nb at $T_p$ = 1.260, 1.265 and 1.300 GeV (HEPData Table 1).
- [Balestra et al. (2004)](https://www.hepdata.net/record/ins653991) (DISTO): 85.0 ± 3.6, 115.1 ± 4.9 and 135.0 ± 5.9 μb at $T_p$ = 2.15, 2.50 and 2.85 GeV. These values are the means of their cross sections per unit of the solid angle $\Omega$ of the $\eta$, $4\pi\thinspace d\sigma/d\Omega$ (HEPData Table 6).

Here $\sigma_\mathrm{inel}$ is eq. 1 of [Kafexhiu et al. (2014)](https://arxiv.org/abs/1406.7369) in its version for the charged pions, as in the code (see the [kaon page](../kaons/README.md)). The fit weights each point by its error, and it has $\chi^2$ = 34.8. The point at 1.265 GeV lies 4.1 standard deviations above it. At 69 GeV/c, the fit gives 0.140 $\eta$ per collision, a cross section of 4.32 mb. NA27 cite an upper limit of 6 mb there (p. 12).

The cross sections below $E_t$ are those of $\mathrm{pp} \to \mathrm{pp}\eta$. Other final states, such as $\mathrm{pp}\pi^0\eta$, open from $T_p$ = 1.61 GeV.

The functions `pp_eta_moments`, `pp_eta_mult_fit` and `pp_eta_sqrt_s_th` in [eta.mojo](../../../src/am3_mojo/physics/proton_proton/eta.mojo) give $n_t$ and the mean $x$ at $E_t$, the fit $\tilde n_\eta$ and the threshold.

### Counting nothing twice

Kelner et al. add the photons of the $\eta$ decays to those of their $F_\pi$, the chain $\eta \to 3\pi^0 \to 6\gamma$ included (their Sec. 4.1). So their $F_\pi$ holds no $\pi^0$ of $\eta$ decays. AM³ takes its $\pi^\pm$ from $F_\pi$ too, so these hold no $\pi^\pm$ of $\eta$ decays.

By default, AM³'s photons of the $\mathrm{pp}$ collisions are those of [Kafexhiu et al. (2014)](https://arxiv.org/abs/1406.7369), with the multiplicity of SIBYLL. This multiplicity is the mean number of $\pi^0$ per collision. Kafexhiu et al. compute this multiplicity from the spectra of the $\pi^0$ and $\eta$ of Kelner et al. (the caption of their Fig. 4). Their fit of it (their eq. 7 and Table 4) counts each $\eta$ of Kelner et al.'s eq. 13 as one $\pi^0$:

| $\pi^0$ per collision at $E_p$ [GeV] | $10^2$ | $10^3$ | $10^4$ | $10^5$ | $10^6$ |
|---|---|---|---|---|---|
| Kafexhiu et al., SIBYLL | 2.485 | 4.467 | 7.384 | 11.09 | 14.96 |
| $\pi^0$ and $\eta$ of Kelner et al. | 2.512 | 4.575 | 7.440 | 11.11 | 15.54 |
| $\pi^0$ and 1.208 $\pi^0$ per $\eta$ | 2.632 | 4.822 | 7.843 | 11.69 | 16.31 |

The second row agrees with the first within 4 %. The third row, with the $\pi^0$ of the $\eta$ decays, lies 5 to 9 % above it. So these photons hold the $\eta$ of Kelner et al.'s eq. 13, about three times the $\eta$ of am3_mojo. So when the $\mathrm{pp}$ $\pi^0$ go into the cascade, the photons of am3_mojo's $\eta$ join them, and in the other mode they do not. AM³ takes these $\pi^0$ from $F_\pi$, which holds no $\eta$.

### Energy bookkeeping of pp collisions

The protons lose the energy of the products, as for the hyperons (the hyperon page's section [Energy bookkeeping](../hyperons/README.md#energy-bookkeeping)). The fraction of $E_p$ in the products that the solver keeps is $\kappa_\eta$. With the density $n_H$ of the target protons and the speed of light $c$, AM³'s energy-loss rate of $\mathrm{pp}$ collisions gains $-n_Hc\thinspace\sigma_\mathrm{inel}\kappa_\eta$. Above $E_t$, $\kappa_\eta$ is about 0.9954 times the share $\int_0^1xF_\eta\thinspace dx$ of $E_p$ that the $\eta$ take. This is 0.0161 at 100 GeV and 0.0201 at $10^6$ GeV. The protons lose this energy whatever the mode of the photons. AM³'s loss rate counts the energy of its pions only. The method `ProtonProton.Calc_PP_ProtonLoss` in [proton_proton.mojo](../../../src/am3_mojo/physics/proton_proton/proton_proton.mojo) adds the term.

## Evolution

am3_mojo does not evolve the $\eta$. The $\eta$ decays at once: its width of 1.31 keV ([PDG 2026](https://pdg.lbl.gov/2026/), $\eta$ listing p. 1) is a mean life of $5.0 \times 10^{-19}$ s. So the $\eta$ decay where they are made. The code adds their products to the sources of the pions and photons ([The source and the products](#the-source-and-the-products), [On the grid](#on-the-grid)).

The user can also inject $\eta$ (`set_injection_rate_eta`). They decay at once too, by the same modes. No interaction made them, so only the totals take their products. Here the code also keeps the electron-positron pairs of $\eta \to \mathrm e^+\mathrm e^-\gamma$, because no energy budget of an interaction leaves them out. The struct `InjectedDecays` in [decay/injected.mojo](../../../src/am3_mojo/physics/decay/injected.mojo) computes the products.

The method `AM3.set_process_eta` in [am3class.mojo](../../../src/am3_mojo/api/am3class.mojo) turns the $\eta$ on (default on). The photo-hadronic $\eta$ also need photo-pion production with its emission, which the methods `AM3.set_process_photopion` and `AM3.set_process_photopion_emission` turn on. The $\eta$ of $\mathrm{pp}$ collisions also need these collisions with their emission, which `AM3.set_process_pp` and `AM3.set_process_pp_emission` turn on. The methods `SimulationManager.eta_pg_active` and `SimulationManager.eta_pp_active` in [manager.mojo](../../../src/am3_mojo/simulation/manager.mojo) combine these switches with the switch of the hadronic processes, `AM3.set_process_hadronic`. In each time step, `SimulationManager.Calc_Coeff_PI` starts the sources `ProtonGamma.Calc_PG_EtaSrc` in [proton_gamma.mojo](../../../src/am3_mojo/physics/proton_gamma/proton_gamma.mojo) and `ProtonProton.Calc_PP_EtaSrc` in [proton_proton.mojo](../../../src/am3_mojo/physics/proton_proton/proton_proton.mojo).

## Decays

The $\eta$ decays into pions, photons and electron-positron pairs ($\mathrm e^+\mathrm e^-$). The code takes its [PDG 2026](https://pdg.lbl.gov/2026/) modes of 0.5 % and above, which the [charm page](../charm/README.md#short-lived-products) lists. These are $\gamma\gamma$, $3\pi^0$, $\pi^+\pi^-\pi^0$, $\pi^+\pi^-\gamma$ and $\mathrm e^+\mathrm e^-\gamma$, renormalized to their sum, 0.99916. The three-body modes are flat in phase space, as on the charm page. Per $\eta$, the decays make:

| Product | Per $\eta$ | Energy, in units of the energy of the $\eta$ |
|---|---|---|
| $\pi^+$ | 0.2732 | 0.09396 |
| $\pi^-$ | 0.2732 | 0.09396 |
| $\pi^0$ | 1.208 | 0.4016 |
| $\gamma$ | 0.8377 | 0.4059 |
| $\mathrm e^+\mathrm e^-$ pairs | 0.006966 | 0.004644 |

The pions and photons carry 0.9954 of the energy of the $\eta$. The $\mathrm e^+\mathrm e^-$ pairs of $\eta \to \mathrm e^+\mathrm e^-\gamma$ are dropped. They take 0.46 % of the energy of the $\eta$. The $\pi^0$ decay into two photons at once. So an $\eta$ makes 3.254 photons with 0.807 of its energy. Kelner et al. give about 3.2 photons with 0.81 of the energy (their Sec. 4.1). They also find that the spectrum of the pions in the frame of the $\eta$ changes its photons by 5 % at most.

In $\mathrm{pp}$ collisions, the $\pi^\pm$ of the decays join AM³'s $\mathrm{pp}$ pions, which decay into muons and neutrinos as AM³'s do. The method `AM3.set_process_pp_emission_pi0_into_cascade` in [am3class.mojo](../../../src/am3_mojo/api/am3class.mojo) sets whether the $\mathrm{pp}$ $\pi^0$ go into the cascade. When they do, the photons of the $\eta$ decays and of their $\pi^0$ join the photons of these $\pi^0$. When they do not, am3_mojo drops them ([Counting nothing twice](#counting-nothing-twice)). The section [The source and the products](#the-source-and-the-products) gives the products of the photo-hadronic $\eta$.

### On the grid

In $\mathrm{pp}$ collisions, the source of the products is that of the hyperon page (its section [On the grid](../hyperons/README.md#on-the-grid)). There, $F_\eta$ takes the place of the hyperons' spectrum $F_{Y}$. The table $T_{\eta\to q}(x_k)$ of the $\eta$ takes the place of the table $D_q$ of their products. Below $E_t$, $\tilde n_\eta$, $E_\eta$ and $K_\eta$ take the places of the hyperons' number per collision $\tilde n_Y$, energy $E_{Y}$ and factor $K_{Y}$. The hadron grid starts at 1 GeV, and the code drops the $\eta$ below it with their products. Below $E_p$ = 5.3 GeV, $E_\eta$ lies below 1 GeV, so the code makes no $\eta$ there. The function `short_lived_tables` in [decay/short_lived.mojo](../../../src/am3_mojo/physics/decay/short_lived.mojo) builds the table. As for the hyperons, the struct `PPEta` in [eta.mojo](../../../src/am3_mojo/physics/proton_proton/eta.mojo) builds and applies one matrix for the source of the $\eta$. The struct `AtOnceDecay` in [at_once_decay.mojo](../../../src/am3_mojo/model/at_once_decay.mojo) gives the products.
