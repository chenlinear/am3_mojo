# am3_mojo

am3_mojo is the [AM³](https://gitlab.desy.de/am3/am3) code for lepto-hadronic interactions, written in [Mojo](https://www.modular.com/mojo) with the Python interface of AM³ v1.2.0. For the same physics, it runs a step 101.9x to 292.8x faster on 4 threads than the serial C++ AM³. It also sets up its kernels up to 740.2x faster and uses up to 42.3x less memory. With the same fixes and constants in the C++ code, the fluxes of the two codes agree to $10^{-6}$ or better.

am3_mojo also adds twenty-four processes that AM³ does not have. The [table below](#added-processes) gives the switches and getters of each:
- $\mathrm e^\pm$ and photons: Compton scattering by slow and cold $\mathrm e^\pm$ (exact kernel), electron-positron annihilation, triplet pair production, and pairs from single photons in the magnetic field
- Two photons: double pair production, muon pairs, charged and neutral pion pairs, and hadrons above 1.5 GeV
- The target gas of the $\mathrm{pp}$ collisions: bremsstrahlung, Coulomb losses, the annihilation of positrons (also through positronium), and Compton scattering and pair production of the photons
- Nucleons and pions: the pions of $\mathrm{pp}$ collisions of protons below 11 GeV, the neutrons of $\mathrm{pp}$ collisions, neutron decay, and the Dalitz decay of the neutral pion
- Heavier hadrons: kaons, $\eta$ mesons, hyperons, charm hadrons and bottom hadrons
- Neutrino oscillation

The first twenty-three processes have switches and are on by default. With them switched off, am3_mojo has the physics of AM³. On 4 threads, they make a step take 194% to 288% more time. Neutrino oscillation has no switch. On request, the neutrino getters mix the three flavors after the neutrinos leave the source, and no step changes.

```python
import am3_mojo
a = am3_mojo.AM3()
a.set_process_pp(True)          # switch processes on/off
a.init_kernels()                # build the interaction kernels (once)
a.set_mag_field(10.0)           # source parameters
a.set_escape_timescale(3.3e4)
a.set_powerlaw_injection_parameters_protons(4.2e45, 1e46, 1.9e9, 1.9e9, 9.4e16, 2.0, 2.0, 1.0)
for _ in range(800):
    a.evolve_step()
E, photons = a.get_egrid_photons(), a.get_photons()   # E [eV], E dN/dE dV [cm^-3]
```

## Installation

You can install am3_mojo in two ways. Most users need only the first.

| | Install am3_mojo only | Development set-up |
|---|---|---|
| What you get | `import am3_mojo` in your Python environment | also the tests, the C++ reference, benchmarks, plots and the checks against the literature |
| Python | 3.14 with pip (or uv) | uv, which installs Python 3.14 |
| `make`, `git`, `curl` | not needed | needed (`git` and `curl` download the C++ AM³ and its dependencies) |
| Mojo | installed by pip (see below) | installed by `uv sync` |
| C/C++ compiler | a C compiler (Mojo uses it to link) | needed (to link, and to build the C++ reference) |

am3_mojo needs macOS on Apple Silicon or Linux on ARM64 or x86-64. All its tests pass on:
- macOS 27 (Apple M5).
- Ubuntu 22.04 on ARM64, in a virtual machine on that Mac: [Lima](https://github.com/lima-vm/lima) 2.3.1 with Apple's Virtualization framework.
- Ubuntu 22.04 on x86-64, in the same virtual machine, compiled for `x86-64-v3` (see below).

On Linux, [Mojo needs](https://mojolang.org/docs/requirements/):
- glibc 2.34 or newer, for example Ubuntu 22.04 or newer.
- The C++ library (libstdc++) of GCC 12 or newer. Mojo's page does not name it. Without it, `import am3_mojo` fails with a message that names `GLIBCXX_3.4.30`. Red Hat Enterprise Linux 9 and Rocky Linux 9 have that of GCC 11.
- An x86-64 CPU with AVX2 and FMA (the level x86-64-v3, from about 2013 on). Or an ARM64 CPU from the Neoverse N1 on.
- 8 GB of memory.

On Ubuntu, `sudo apt install build-essential git curl` installs the compilers and tools of the table.

### Install am3_mojo only

pip compiles am3_mojo for the CPU of your machine in about 30 s:

```bash
# an unpacked copy of the repository, `uv pip install` works the same way.
pip install ./am3_mojo
```

Then make sure that the installation works:

```bash
python -c "import am3_mojo; print(am3_mojo.__version__, am3_mojo.AM3())"
```

On an older CPU, this installation can stop with "Illegal instruction". If you use one installation on several CPUs, compile it for the oldest one:

```bash
AM3_MOJO_TARGET_CPU=x86-64-v3 pip install ./am3_mojo
```

`apple-m1` is for all Apple Silicon Macs that Mojo supports, `neoverse-n1` is for all ARM64 CPUs, and `x86-64-v3` is for all x86-64 CPUs. `make` reads the same variable. When the variable changes, `make` compiles the module again. So set it for each `make` command.

pip also installs `numpy` and `mojo-compiler==1.3.0`. am3_mojo loads the Mojo runtime libraries from the `mojo-compiler` of its own `site-packages` only (`tools/mojo_build_backend.py` tells why). So keep both packages in one environment.

If `mojo-compiler==1.3.0` is already in another `site-packages`, pip installs am3_mojo alone. Then `import am3_mojo` fails with "Library not loaded: @rpath/libKGENCompilerRTShared.dylib" (or the Linux equivalent). This can happen in a virtual environment made with `--system-site-packages`, in a `--user` install, or with `pip install --target` and `--no-deps`. In that case, run `pip install --ignore-installed mojo-compiler==1.3.0` in the environment of am3_mojo.

### Development set-up

```bash
git clone https://github.com/chenlinear/am3_mojo && cd am3_mojo
uv sync            # .venv with Python 3.14, Mojo 1.3.0, numpy, and the packages of the tests
                   # and of the checks (see below)
make build         # compile the module -> build/am3_mojo.so  (about 30 s)
make install       # make `import am3_mojo` work anywhere in .venv (the tests and checks
                   # find build/ without it)
```

After `make install`, make sure that the installation works:

```bash
.venv/bin/python -c "import am3_mojo; print(am3_mojo.__version__, am3_mojo.AM3())"
```

[Tests, reference comparison and benchmarks](#tests-reference-comparison-and-benchmarks) describes the tests and the literature checks.

## Using am3_mojo

The 383 methods of AM³ keep their names, arguments and docstrings. am3_mojo corrects the docstrings of AM³ that misstate the code, and AM³'s 15 getters of neutrino spectra take the keyword `oscillated` of the [added processes](#added-processes). Another 419 methods belong to these processes. So the [AM³ documentation](https://am3.readthedocs.io/en/latest/) applies, and `help` shows the documentation of each method, for example `help(am3_mojo.AM3.set_process_pp)`.

Switches (`set_process_…()`, the setters that turn a process on or off) are Python booleans: `set_process_pp(True)`, `get_process_escape() -> True`. Any other value raises an exception. The same holds for every other setter whose signature in `help()` takes a `bool`, for example `set_verbosity_level`. So to run the examples of AM³, replace `import am3` with `import am3_mojo as am3`. Then replace `1` and `0` with `True` and `False` in the calls of these setters.

Numbers and array values must be finite integers or floats, not masked, and in range. For example, densities, injection rates and the magnetic field must not be negative. A value out of range raises an exception and leaves the object as it was. [tests/reference/README.md](tests/reference/README.md) lists every check and its limit.

### Threads and batches

By default, am3_mojo runs one thread on each performance core (4 on an M5). On Linux, only the cores that the process is allowed to use count, for example those of a cluster job. But a CPU quota, such as that of `docker run --cpus=2`, does not count. So set the number of threads yourself there: on 8 cores with a quota of 2 CPUs, the default took 4.7 times as long per step as 2 threads. The environment variable `AM3_MOJO_THREADS=N` sets $N$ threads, and `AM3_MOJO_THREADS=1` runs serially.

A component is a part of a species with its own spectrum. Components with the same rates and solver configuration evolve together, up to 4 at a time, one in each lane of the SIMD registers. `AM3_MOJO_LANES=K` (1 to 4) sets a smaller number. The results are bitwise identical for any $N$ and $K$. am3_mojo reports an invalid value of either variable and uses the default, and it caps $N$ at the number of logical CPUs.

A process forked after the import has no threads of the pool, so am3_mojo runs serially in it. This applies to `os.fork()` and to `multiprocessing` with the fork or forkserver start method (forkserver is the default on Linux). A worker started with spawn imports am3_mojo again and has the threads. `src/am3_mojo/utils/parallel.mojo` describes the pool.

### Kernels and `clear_am3()`

`init_kernels()` builds the kernels and is the expensive part of a run. As in AM³, it ends with `clear_am3()`. `clear_am3()` sets the particle densities, the injection, escape and extra-cooling rates and all coefficient arrays to zero. The estimated maximum energies return to their defaults. The kernels, the switches and the scalar parameters stay, for example $B$, the expansion timescale, the $\mathrm{pp}$ density and the time step.

So after `init_kernels()` and after each `clear_am3()`, set the escape, the injection and the extra-cooling arrays again. Until then, `get_escape_timescale()` and `get_powerlaw_injection_parameters_*()` report the old values. With `set_estimate_max_energies(True)`, am3_mojo computes the power-law injection again from the stored parameters, from the second step on.

To run several simulations with one set of kernels:

```python
a = am3_mojo.AM3(); <switches>; a.init_kernels()      # once
for p in parameter_sets:
    a.clear_am3()                    # particles, injection, escape and extra-cooling arrays -> 0
    a.set_mag_field(p.B)             # the next step rebuilds only the field-dependent synchrotron kernels
    a.set_escape_timescale(p.t_esc)  # escape rates must be set again after clear_am3()
    a.set_powerlaw_injection_parameters_electrons(...)   # injection
    for _ in range(n):
        a.evolve_step()
```

A reused object returns the same values as a fresh object in every getter, bit for bit (`tests/unit/test_reuse.py`). The figures show `leptohadronic_all`, one of the simulations of the [comparison with AM³](#reference-comparison). A single object makes four runs. Run 1 is the simulation itself (`tests/support/scenarios.py`), runs 2 and 3 have other parameters, and run 4 repeats run 1.

Two kinds of runs are wrong on purpose. One leaves out `clear_am3()`, and the other does not set the escape again after `clear_am3()`. The gray squares and the thin gray lines give the scale. They show the deviation of am3_mojo without the added processes from the [patched C++ AM³](#reference-comparison).

![Kernel reuse: deviations and times](results/plots/reuse_summary.png)

The second figure shows the photons of each run (top) and their deviations (bottom). The blue points at the bottom hold the photons, $\mathrm e^\pm$, protons and neutrinos.

![Kernel reuse in leptohadronic_all](results/plots/reuse_leptohadronic.png)

<a id="added-processes"></a>
## The added processes

| Process | Switches (default `True`) | Spectra | Timescales |
|---|---|---|---|
| Compton scattering by slow $\mathrm e^\pm$ ($\gamma \lt 10$) and cold $\mathrm e^\pm$ | `set_process_slow_electron_compton`. It follows AM³'s switches of $\mathrm e^\pm$ inverse Compton. | `get_photons_slow_electron_compton()`. The cold $\mathrm e^\pm$ that photons kick back onto the grid join `get_pairs_target_gas()`. | none of its own: below $\gamma = 10$, AM³'s `get_t_pair_compton()` takes its mean energy loss, and `get_t_photon_compton()` takes its photon loss |
| $\mathrm e^+\mathrm e^- \to \gamma\gamma$ | `set_process_pair_annihilation`† | `get_photons_pair_annihilation()` | `get_t_electron_annihilation()`, `get_t_positron_annihilation()` |
| $\mathrm e^\pm\gamma$ $\to \mathrm e^\pm\mathrm e^+\mathrm e^-$ | `set_process_triplet_pair_production`† | `get_pairs_triplet()`, its photons `get_photons_triplet_pairs_…()` (`syn`, `compton`, `syn_compton`) | `get_t_pair_triplet()`, `get_t_photon_triplet()` |
| $\gamma \to \mathrm e^+\mathrm e^-$ in the magnetic field | `set_process_magnetic_pair_production`. It needs AM³'s `set_process_quantum_syn` (default `False`). | `get_pairs_magnetic()`, a part of `get_pairs_annihilation()`, its photons `get_photons_magnetic_pairs_…()` (`syn`, `compton`, `syn_compton`) | `get_t_photon_magnetic_pair()` |
| $\gamma\gamma \to 2\mathrm e^+2\mathrm e^-$ | `set_process_double_pair_production` | `get_pairs_double()`, a part of `get_pairs_annihilation()`, its photons `get_photons_double_pairs_…()` (`syn`, `compton`, `syn_compton`) | `get_t_photon_double_pair()` |
| $\gamma\gamma \to \mu^+\mu^-$ | `set_process_muon_pair_production` | `get_muons_gamma_gamma()`, `get_mu_…_gamma_gamma()` (`plus_left`, `plus_right`, `minus_left`, `minus_right`), `get_neutrinos_muon_decay_gamma_gamma()` | `get_t_photon_muon_pair()` |
| $\gamma\gamma \to \pi^+\pi^-$ | `set_process_pion_pair_production` | `get_pions_gamma_gamma()`, `get_pion_plus_gamma_gamma()`, `get_pion_minus_gamma_gamma()`, `get_neutrinos_pion_decay_gamma_gamma()` | `get_t_photon_pion_pair()` |
| $\gamma\gamma \to \pi^0\pi^0$ | `set_process_neutral_pion_pair_production` | `get_photons_pi0_decay_gamma_gamma()`, a part of AM³'s `get_photons_pi0_decay()` | `get_t_photon_neutral_pion_pair()` |
| $\gamma\gamma \to$ hadrons | `set_process_gamma_gamma_hadrons` | `get_pions_gamma_gamma_hadrons()`, `get_pion_plus_gamma_gamma_hadrons()`, `get_pion_minus_gamma_gamma_hadrons()`, `get_neutrinos_gamma_gamma_hadrons()`, `get_photons_pi0_decay_gamma_gamma_hadrons()`. Each spectrum is a part of that of the getter without `_hadrons`, for example `get_pions_gamma_gamma()`. | `get_t_photon_gamma_gamma_hadrons()` |
| bremsstrahlung in the target gas | `set_process_bremsstrahlung`† | `get_photons_bremsstrahlung()` | `get_t_pair_bremsstrahlung()` |
| Coulomb losses in the target gas | `set_process_coulomb_losses` | none | `get_t_pair_coulomb()`, `get_t_proton_coulomb()` |
| $\mathrm e^+$ annihilation with the electrons of the gas and with cold electrons | `set_process_gas_annihilation`, and under it `set_process_gas_annihilation_emission`. `set_target_gas_temperature` (default $10^4$ K) sets the share of positronium. | `get_photons_gas_annihilation()`, `get_cold_electron_density()`, `get_cold_positron_density()`, `get_positronium_fraction()` | none |
| Compton scattering in the target gas | `set_process_gas_compton`, and under it `set_process_gas_compton_emission` | `get_photons_gas_compton()`, the recoil electrons in `get_pairs_target_gas()`, its photons `get_photons_target_gas_pairs_…()` (`syn`, `compton`, `syn_compton`) | `get_t_photon_gas_compton()` |
| pair production in the target gas | `set_process_gas_pair_production`, and under it `set_process_gas_pair_production_emission` | the pairs in `get_pairs_target_gas()` | `get_t_photon_gas_pair_production()` |
| pions of $\mathrm{pp}$ collisions of protons below 11 GeV | `set_process_pp_low_energy`. It needs AM³'s `set_process_pp_emission`. | `get_pions_proton_proton_low_energy()`, `get_pion_plus_proton_proton_low_energy()`, `get_pion_minus_proton_proton_low_energy()`, `get_neutrinos_proton_proton_low_energy()`, `get_photons_pi0_decay_proton_proton_low_energy()`. Each spectrum is a part of that of the getter without `_low_energy`, for example `get_pions_proton_proton()`. The pions below the hadron grid decay at once, so only their products count. | none |
| $\pi^0 \to \mathrm e^+\mathrm e^-\gamma$ | `set_process_pion_dalitz_decay` | `get_pairs_pion_dalitz()`, its photons `get_photons_pion_dalitz_pairs_…()` (`syn`, `compton`, `syn_compton`). The pairs are also in `get_pairs_photopion()`, `get_pairs_proton_proton()` or, for the $\pi^0$ of two photons, `get_pairs_annihilation()`. | none |
| neutrons of $\mathrm{pp}$ collisions | `set_process_pp_neutrons` | `get_neutrons_proton_proton()`, a part of AM³'s `get_neutrons()` | `get_t_proton_pp_neutrons()`, `get_t_neutron_proton_proton()` |
| $\mathrm n \to \mathrm p\thinspace\mathrm e^-\bar\nu_e$ | `set_process_neutron_decay` | `get_electrons_neutron_decay()`, its photons `get_photons_neutron_decay_electrons_…()` (`syn`, `compton`, `syn_compton`), `get_electron_anti_neutrinos_neutron_decay()` | `get_t_neutron_decay()` |
| kaons | `set_process_kaons`, and under it `set_process_kaon_syn`†, `set_process_kaon_compton`† and `set_process_kaon_decay` | `get_kaons()` (charged), and per species: `get_kaon_plus()`, `get_kaon_minus()`, `get_kaon_0S()`, `get_kaon_0L()`. Their photons and neutrinos: `get_photons_kaons_syn()`, `get_photons_kaons_compton()`, `get_neutrinos_kaon_decay_…()` | `get_t_kaon_…()` (`escape`, `neutral_escape`, `syn`, `compton`, `decay`, `0S_decay`, `0L_decay`, `extra_cooling`), `set_t_kaon_extra_cooling()` |
| $\eta$ mesons | `set_process_eta` | `get_neutrinos_eta_decay_…()` | none |
| hyperons | `set_process_hyperons` | `get_neutrinos_hyperon_decay_proton_proton()` | none |
| charm hadrons | `set_process_charm`, and under it `set_process_charm_syn`†, `set_process_charm_compton`† and `set_process_charm_decay`. The option `set_process_charm_pp_fractions` (default `False`) is described below. | `get_charm_hadrons()` (all eight), and per species: `get_D_plus()`, `get_D_minus()`, `get_D_zero()`, `get_anti_D_zero()`, `get_Ds_plus()`, `get_Ds_minus()`, `get_Lambda_c_plus()`, `get_anti_Lambda_c_minus()`. Their photons and neutrinos: `get_photons_charm_syn()`, `get_photons_charm_compton()`, `get_neutrinos_charm_decay_…()`, `get_tau_neutrinos()`, `get_tau_anti_neutrinos()` | `get_t_charm_…()` (`escape`, `neutral_escape`, `syn`, `compton`, `extra_cooling`), `get_t_D_plus_decay()`, `get_t_D_zero_decay()`, `get_t_Ds_decay()`, `get_t_Lambda_c_decay()`, `set_t_charm_extra_cooling()` |
| bottom hadrons | `set_process_bottom` | `get_charm_hadrons_bottom_decay_proton_proton()`, a part of `get_charm_hadrons()`, and `get_neutrinos_bottom_decay_proton_proton()`, a part of `get_neutrinos_charm_decay_proton_proton()`. Their other products join those of the charm hadrons of $\mathrm{pp}$ collisions. | none (they decay where they are made) |
| neutrino oscillation | none. `set_neutrino_mass_ordering_inverted` (default `False`) selects the mass ordering | the keyword `oscillated=True` of every neutrino getter, `get_neutrino_oscillation_probabilities()` | none |

† This switch has two sub-switches, `…_emission` and `…_cooling`, for its emission alone and its energy loss alone. They act only while the main switch is on.

Each switch has a getter (`get_process_…`). The docstrings (`help()`) give the physics of each process, what it needs and what each array holds. Note these points before a run:
- Set the switches before `init_kernels()`, which builds the kernels. A process that you switch on later can stay inactive without a message, as in AM³. For photo-pion production and the hadronic processes, `evolve_step()` raises an exception instead.
- AM³'s own `set_process_annihilation`, `get_pairs_annihilation()` and `get_t_photon_annihilation()` belong to $\gamma\gamma$ pair production, not to electron-positron annihilation.
- Where the table calls a spectrum a part of another one, the other one holds it too. So do not add the two.
- The target gas has a proton density (`set_pp_target_proton_density`, also the target of the $\mathrm{pp}$ collisions) and an electron density (`set_target_electron_density`). Both are 0 by default, so the gas has no effect until you set them.
- If you switch on `set_process_quantum_syn` for the pairs in the magnetic field, switch on `set_process_quantum_syn_cooling` too. Only with both do the $\mathrm e^\pm$ lose the energy that they emit.
- In Compton scattering, a slow $\mathrm e^\pm$ gets only the mean change of its energy, not the spread that thermal Comptonization needs ([derivation](tests/literature_checks/slow_compton/README.md#in-a-time-step)).
- Protons below 11 GeV keep AM³'s energy loss in $\mathrm{pp}$ collisions ([Kept as in AM³](tests/reference/README.md#kept-as-in-am)). If their number per unit energy falls as $E^{-2}$ to $E^{-3}$, their products carry only 0.6 to 0.7 of this loss.
- The pions, muons, $\mathrm e^\pm$ and photons of the kaon, $\eta$, hyperon, charm and bottom decays join the AM³ arrays of their origin: `…_photopion` or `…_proton_proton`.
- You can set and inject kaons, charm hadrons and $\nu_\tau$ as you can AM³'s particles, for example with `set_current_densities_kaon_plus()` and `set_injection_rate_D_plus()`. These particles have no origin, so only the totals hold them and their decay products. The products of a step come from the hadrons that are left at its end. So hadrons that you set vanish almost without products in a step much longer than their lifetime. Use the injection rate for a source. The $\eta$ mesons, hyperons and bottom hadrons decay at once, so you can only inject them, for example with `set_injection_rate_Lambda()`. Their decay products also join only the totals.
- `set_process_charm_pp_fractions(True)` takes the charm hadron fractions that ALICE measured in $\mathrm{pp}$ collisions. The measurement covers only 0.4% of the energy of the charm quarks, so this option is off by default ([comparison](tests/literature_checks/charm/README.md#fractions-measured-in-pp-collisions)).
- `get_neutrinos_<parent>_decay_<origin>()` gives the neutrinos from the decays of one parent: `pion`, `muon`, `kaon`, `eta`, `hyperon`, `charm` or `bottom`. Those of `charm` include those of `bottom`. The origin is the interaction that makes the parent: `photopion`, `proton_proton` or `gamma_gamma`. Each getter also exists for each flavor, for example `get_muon_anti_neutrinos_kaon_decay_photopion()`.
- Every getter of a neutrino spectrum takes the keyword `oscillated`, which is `False` by default. With `oscillated=True`, a getter of one flavor gives this flavor after oscillations in vacuum, averaged over the distance ([derivation](tests/literature_checks/neutrino_oscillation/README.md)).

### Derivations and checks

Each added process has a folder in [tests/literature_checks/](tests/literature_checks/README.md). Its README derives the equations and tables of the Mojo code from those of the cited papers. The Python checks show that each derivation is correct, exactly with sympy or to 50 digits with mpmath.

### Effect on a simulation

`results/plots/added_processes_leptohadronic_all.png` (`make plots`) compares the neutrinos and photons of am3_mojo with and without the added processes in the `leptohadronic_all` scenario. A scenario is one of the four test simulations in `tests/support/scenarios.py`.

![Effect of the added processes](results/plots/added_processes_leptohadronic_all.png)

The broken lines are the components of the run with the added processes. In each panel but (d), they add up to the total (blue), except those that are a part of another line:
- The neutrinos of the bottom hadrons are a part of those of the charm hadrons of $\mathrm{pp}$ collisions.
- The neutrinos of $\gamma\gamma \to$ hadrons are a part of those of all $\gamma\gamma$ collisions.
- The neutrinos of protons below 11 GeV are a part of those of all $\mathrm{pp}$ collisions.
- The decay $\pi^0 \to \mathrm e^+\mathrm e^-\gamma$ makes $\mathrm e^\pm$. Their photons are a part of those of the decays in $\mathrm p\gamma$ interactions and $\mathrm{pp}$ collisions.

Each added process that makes particles has a line, with one exception: the neutrons of $\mathrm{pp}$ collisions are in the lines of $\mathrm n \to \mathrm p\thinspace\mathrm e^-\bar\nu_e$, which hold the neutrons of all origins. The Coulomb losses make no particles. The photons of the charm hadrons, and those of the $\pi^0$ from $\gamma\gamma$ collisions, lie below the range of panel (e). So its legend leaves them out.

Kaon decays extend the $\nu_e$ and $\nu_\mu$ spectra beyond the cutoff of AM³. At the highest energies, pions and muons lose their energy to synchrotron radiation before they decay, but the heavier, shorter-lived charged kaons decay first. [Baerwald, Hümmer & Winter (2011)](https://arxiv.org/abs/1009.4010) describe this effect, and [Petropoulou et al. (2014)](https://arxiv.org/abs/1405.2091) describe it for the $\nu_e$ from $\mathrm{K}^0$ decays.

<a id="tests-reference-comparison-and-benchmarks"></a>
## Tests, reference comparison and benchmarks

Everything runs through `make`, and `make help` lists the targets. To run all the tests and all the literature checks:

```bash
make reference          # once: download and build the C++ AM³ for the reference tests
make test               # all tests
make literature_checks  # the literature checks, outputs in results/literature_checks/
```

| Command | What it does | Needs | Time (on Apple M5) |
|---|---|---|---|
| `make format` | formats the Mojo code (`mojo format`) and the Python code of `tests/` and `tools/` (`ruff format`) | | 30 s the first time, then under 1 s |
| `make reference` | downloads and builds the C++ AM³, original and patched (see below) | internet, C++ compiler | 1–2 min (once) |
| `make test-unit` | tests of am3_mojo on its own (224) | `make build` | 1 min |
| `make test-reference` | compares am3_mojo with the C++ AM³ (6) | `make reference` | under 1 min |
| `make test-asserts` | the unit tests on a build with the bounds checks and assertions of Mojo (`build-asserts/`) | | 2 min (+ the compile) |
| `make guardalloc` | builds `build/guardalloc.dylib`, an allocator for debugging. When Mojo code accesses memory past the end of a block or in a freed block, it stops the process. `tools/guardalloc.c` tells how to use the allocator. | macOS | 1 s |
| `make test` | all tests (230). If the reference is not built, or was built from another `am3_fixes.patch`, pytest skips the reference tests. | | 1.5 min |
| `make benchmark` | timings, memory and per-stage profiles vs the C++ AM³, and the ratios of step time, set-up time and peak memory to their limits | `make reference` | 8 min |
| `make plots` | comparison, kernel-reuse and added-process figures | `make reference` | 1.5 min |
| `make literature_checks` | the derivation checks and scripts of `tests/literature_checks/`, and `tools/ky_angular_extract.py` (outputs in `results/literature_checks/` and `results/tools/`) | | 1.5 min |
| `make all` | format + build + reference + test + benchmark + plots + literature_checks | | 15 min (+ reference build) |

The targets write their results to `results/`. The repository keeps these tables and plots:
- `reference/summary.md`: the deviation table. Only a passing run of all four scenarios on `build/` and the default C++ reference (`tests/reference/work/`) writes it.
- `benchmark/benchmark.md` and `benchmark/benchmark.json`: step and set-up times, and memory.
- `benchmark/stages_<scenario>.md`: per-stage profiles.
- `benchmark/speed_limit.md`, `benchmark/speed_limit.json` and `benchmark/speed_limit_<scenario>.md`: the limits of the step time, the set-up time and the peak memory, and the ratio of each to its limit.
- `plots/*.png`: the figures of this README. `make plots` also saves each one as a PDF, which git ignores.

<a id="reference-comparison"></a>
### Comparison with the original C++ AM³ (`tests/reference`)

`make reference` compiles two serial builds of the C++ AM³ v1.2.0, the original and a copy with `am3_fixes.patch`. This patch gives AM³ the constants of am3_mojo and most of its bug fixes. The reference tests and the benchmark compare am3_mojo with the patched build, with the [added processes](#added-processes) switched off. So both codes solve the same equations. In the reference tests, the fluxes must agree to $10^{-6}$ relative. [tests/reference/README.md](tests/reference/README.md#comparison-with-the-c-code) describes the builds and the full criterion.

`make plots` draws the comparison, with the original C++ build beside the patched one. `deviation_vs_time.png` plots the worst deviation of am3_mojo from each build over all fluxes, at every checkpoint of the four scenarios.

![Worst deviation at every checkpoint](results/plots/deviation_vs_time.png)

`spectra_<scenario>.png` overlays the spectra of am3_mojo and both C++ builds at the first checkpoint (pale) and at the last one (dark). Below them, it shows the deviation of am3_mojo from each build at the last checkpoint, in every energy bin that the [criterion](tests/reference/README.md#criterion) covers. At the tick 0, the two codes give the same bits.

`blazar_simple`:

![Spectra of blazar_simple](results/plots/spectra_blazar_simple.png)

`leptohadronic_all`, with every process on:

![Spectra of leptohadronic_all](results/plots/spectra_leptohadronic_all.png)

`ssc_external`, a leptonic synchrotron self-Compton model with an external photon field, so without protons and neutrinos:

![Spectra of ssc_external](results/plots/spectra_ssc_external.png)

`exotic`, a test of rarely used parts of AM³: the full $\gamma\gamma$ pair kernel, the QGSJET model of the $\mathrm{pp}$ pions with their $\pi^0$ in the cascade, and a magnetic field that changes mid-run:

![Spectra of exotic](results/plots/spectra_exotic.png)

<a id="performance"></a>
## Performance: am3_mojo vs the C++ AM³

`make benchmark` runs every scenario three times, in one fresh process per code and scenario. It reports the fastest run and the peak memory of one simulation. The ratios use the unrounded values. The benchmarks ran on an Apple M5 (4 performance and 6 efficiency cores, 16 GB).

The C++ AM³ is the patched serial (single-threaded) Release build of `make reference` (clang, `-O3`). [tests/reference/README.md](tests/reference/README.md) describes each difference, and [tests/benchmark/README.md](tests/benchmark/README.md) explains the improvements in am3_mojo.

Time per evolution step:

| Scenario | C++ AM³ (1 thread) | am3_mojo (1 thread / 4 threads) | Speed-up over C++ (1 thread / 4 threads) | With the added processes (1 thread / 4 threads) | Extra time (1 thread / 4 threads) |
|---|---|---|---|---|---|
| `blazar_simple` | 11.48 ms | 0.156 ms / 0.087 ms | 73.4x / 132.2x | 0.779 ms / 0.295 ms | +399% / +239% |
| `leptohadronic_all` | 16.41 ms | 0.234 ms / 0.116 ms | 70.0x / 141.3x | 1.120 ms / 0.450 ms | +378% / +288% |
| `ssc_external` | 2.97 ms | 0.044 ms / 0.029 ms | 68.2x / 101.9x | 0.174 ms / 0.086 ms | +299% / +194% |
| `exotic` | 18.10 ms | 0.136 ms / 0.062 ms | 132.9x / 292.8x | 0.586 ms / 0.230 ms | +330% / +272% |

Of the added processes, only slow Compton, triplet and double pair production act in `ssc_external`. Its $\mathrm{e}^\pm$ are merged, so they do not annihilate. Its synchrotron emission is classical, and it has no hadrons.

Kernel set-up and peak memory, with am3_mojo on 4 threads. The set-up time counts `init_kernels()`, `set_mag_field()` before the steps, and the first step. The C++ code builds the kernels that depend on the field in `set_mag_field()`, and am3_mojo builds them in the first step.

| Scenario | Kernel set-up (`init_kernels`, `set_mag_field` and the first step), C++ → am3_mojo | Peak memory, C++ → am3_mojo | Added processes: set-up, memory |
|---|---|---|---|
| `blazar_simple` | 16.18 s → 0.02 s (740.2x) | 2.88 GB → 0.07 GB (42.3x) | +0.16 s, +64 MB |
| `leptohadronic_all` | 16.90 s → 0.03 s (581.7x) | 2.88 GB → 0.07 GB (39.7x) | +0.19 s, +74 MB |
| `ssc_external` | 0.16 s → 0.01 s (15.7x) | 2.07 GB → 0.06 GB (33.0x) | +0.09 s, +41 MB |
| `exotic` | 2.39 s → 0.08 s (30.6x) | 1.01 GB → 0.07 GB (13.8x) | +0.11 s, +32 MB |

The peak memory varies by up to about 10 MB from run to run.

`results/benchmark/speed_limit.md` gives the ratio of the time and the memory to their limits. A step cannot take less time than its arithmetic takes at the peak rates of the cores. [tests/benchmark/README.md](tests/benchmark/README.md#how-close-a-step-is-to-the-limit-of-the-machine) describes the method.

## License, credits and citation

am3_mojo uses the BSD 3-Clause license of AM³ (`LICENSE`), with the copyright notice of the original authors.

If you use am3_mojo, please cite both the [AM³ paper](https://arxiv.org/abs/2312.13371) (Klinger et al., ApJS 275, 4, 2024) and this repository. [CITATION.cff](CITATION.cff) has the same information.

```bibtex
@article{klinger2023am3,
  author        = {Klinger, Marc and Rudolph, Annika and Rodrigues, Xavier and Yuan, Chengchao
                   and Fichet de Clairfontaine, Gaëtan and Fedynitch, Anatoli and Winter, Walter
                   and Pohl, Martin and Gao, Shan},
  title         = {{AM$^3$: An Open-Source Tool for Time-Dependent Lepto-Hadronic Modeling
                   of Astrophysical Sources}},
  journal       = {Astrophys. J. Suppl.},
  volume        = {275},
  pages         = {4},
  year          = {2024},
  doi           = {10.3847/1538-4365/ad725c},
  eprint        = {2312.13371},
  archivePrefix = {arXiv},
  primaryClass  = {astro-ph.HE}
}

@software{am3_mojo,
  author  = {Chen Li},
  title   = {{am3\_mojo}},
  version = {0.2.0},
  year    = {2026},
  url     = {https://github.com/chenlinear/am3_mojo}
}
```

The numerical treatment comes from S. Gao, M. Pohl, W. Winter, *On the direct correlation between gamma-rays and PeV neutrinos from blazars*, ApJ 843, 109 (2017), [arXiv:1610.05306](https://arxiv.org/abs/1610.05306).
