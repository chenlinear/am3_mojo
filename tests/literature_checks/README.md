# Literature checks

This folder derives the [added processes](../../README.md#added-processes) from the papers they come from to the Mojo code. Nothing here is part of the test suite (`make test`).

## What it holds

Each process has a folder with its README, called its page, and the derivation checks of that page. The page starts with the equations and tables of the cited papers. From them, it derives the equations and tables that the Mojo code uses, and it names the struct or function that uses each of them. The docstrings of the Mojo files list what the code leaves out, under `Limits`. The Python module next to a page reads the page and the papers' TeX and PDF files. It makes sure that the derivations are correct.

The module of a page has the name of its folder, unless the list names another one:
- [slow_compton/](slow_compton/README.md)
- [annihilation/](annihilation/README.md)
- [triplet/](triplet/README.md)
- [magnetic_pairs/](magnetic_pairs/README.md)
- [double_pairs/](double_pairs/README.md)
- [gamma_gamma/](gamma_gamma/README.md)
- [gamma_gamma_hadrons/](gamma_gamma_hadrons/README.md)
- [target_gas/](target_gas/README.md)
- [gas_annihilation/](gas_annihilation/README.md)
- [pp_low_energy/](pp_low_energy/README.md)
- [pion_dalitz/](pion_dalitz/README.md)
- [pp_neutrons/](pp_neutrons/README.md)
- [neutron_decay/](neutron_decay/README.md)
- [kaons/](kaons/README.md): `kaon_production.py` and `kaon_decays.py`. Two scripts, `multibody_strangeness.py` and `m4_steps.py`, compare tables of the code with measured data.
- [eta/](eta/README.md): `eta_production.py`.
- [hyperons/](hyperons/README.md): `hyperon_production.py`.
- [charm/](charm/README.md): `charm_production.py` and `charm_decays.py`. `pdg_charm.py` transcribes the [PDG](https://pdg.lbl.gov/2026/) listings of the decays.
- [bottom/](bottom/README.md)
- [neutrino_oscillation/](neutrino_oscillation/README.md): the flavors that the neutrino getters give with `oscillated=True`.
- `common/`: the code that the derivation checks share.

A module's docstring names its sources. Each check's docstring says what the check proves. A script's docstring says what it compares and with which data.

## How the derivation checks work

A page gives each symbol its meaning before it uses the symbol, or in the sentence right after the display equation that brings it in.

A derivation check finds its equation on the page by a pin, a piece of its LaTeX that occurs exactly once there. It proves the equation from its source: exactly with sympy where it can, otherwise with mpmath to 50 digits at random points in every branch. An edited equation thus fails its check.

The source's side comes from the paper's TeX in `knowledge/papers/`, a local folder that git ignores. Without that folder, the comparison with the source passes as "not re-checked". With the folder, a source that is missing from it fails its check. A source without TeX is a PDF file in the same folder, and a check reads the cited page of it.

The text of a PDF page does not show the layout of a formula (`common/pdf.py`). So for such a formula, the check reads only the words around it or its equation number. Nothing then compares the form of the equation with the PDF. The docstring of the check, or a comment in the module, says so. Some sources have no file that the checks can read, so their transcriptions stay as typed:
- Richman & Burchat (a PostScript file)
- the row of Haug's Table 1 on the triplet page (the PDF holds it as a picture)
- the abstracts of Kichimi et al. and Ansorge et al. on the hyperon page
- the measurements of PEC and NA14/2 on the charm page

`common/inventory.py` lists every equation of the pages with its source, its relation to the source and its check. Its docstring defines the six relations and says when the inventory fails.

The checks compare the pages with the papers, not with the Mojo code. They take masses, constants, grid steps and tables of numbers from the Mojo files, as the inputs of the derivations. Three checks also derive numbers that the `Limits` of a Mojo docstring give: `ga.grid`, `pl.threshold` and `osc.table`. Each page names the struct or function that uses an equation, and the unit tests compare the compiled code with the pages. Some sentences of the pages and of the `Limits` give results of runs of the compiled code. No check reads these results.

The checks found misprints in these sources. The pages correct the misprints:
- [Sarkar, Chluba & Lee (2019)](https://arxiv.org/abs/1905.00868), the angles of $\omega_\mathrm{c}$ in the text after eq. 9 ([Compton scattering by slow electrons and positrons](slow_compton/README.md#energies-after-the-scattering)).
- [Svensson (1982)](https://ui.adsabs.harvard.edu/abs/1982ApJ...258..321S), eq. 6 ([annihilation](annihilation/README.md#cross-section)).
- [Lee, Lyubyakin & Stotsky (2021)](https://doi.org/10.1007/JHEP01%282021%29144), eqs. 4.3 and 4.5 ([triplet pair production](triplet/README.md#cross-section)).
- [Patrignani et al. (2016)](https://doi.org/10.1088/1674-1137/40/10/100001) (PDG), Sec. 51, p. 9, the $\pi H$ of the fit for two photons ([hadrons from two photons](gamma_gamma_hadrons/README.md#the-fit-of-the-pdg)).
- [von der Linden et al. (2023)](https://arxiv.org/abs/2306.17110), the integrand of $J$ after eq. 5.1 ([annihilation in the gas](gas_annihilation/README.md#direct-annihilation)).
- [Moskalenko & Strong (1998)](https://arxiv.org/abs/astro-ph/9710124), $\gamma_\Delta^\ast$ after eq. B1 ([pions of pp collisions below 11 GeV](pp_low_energy/README.md#the-isobar-model)).
- [Kelner, Aharonian & Bugayov (2006)](https://arxiv.org/abs/astro-ph/0606058), eq. 76 ([kaons](kaons/README.md#the-kaon-spectra)).
- [Lipari, Lusignoli & Meloni (2007)](https://arxiv.org/abs/0704.0718), eq. 19 ([kaon decays](kaons/README.md#muon-helicity)).

The $\gamma\gamma$ page also corrects the function $\bar\varphi$ of [Klinger et al. (2024)](https://arxiv.org/abs/2312.13371), App. A.3 ([AM³'s rate for electron pairs](gamma_gamma/README.md#ams-rate-for-electron-pairs)). The printed $\bar\varphi$ is $\pi^2/3$ too large. [Misprints of the AM³ paper](../reference/README.md#misprints-of-the-am-paper) gives this misprint, and `gg.phibar` checks it.

## Running them

`make literature_checks` runs the derivation checks, the inventory, the two kaon scripts and `tools/ky_angular_extract.py` (`run_literature_checks.py`). It writes their outputs to `results/literature_checks/`, and the output of the tool to `results/tools/`. The checks and scripts need scipy, mpmath, sympy and pypdf, which `uv sync` installs with the rest of the [development set-up](../../README.md#development-set-up). To run one of them, run its command from the repository root:

```bash
.venv/bin/python tests/literature_checks/common/run.py                  # every derivation check
.venv/bin/python tests/literature_checks/common/run.py annihilation     # the checks of one module
.venv/bin/python tests/literature_checks/common/inventory.py
.venv/bin/python tests/literature_checks/kaons/m4_steps.py              # a script
```
