"""Generate src/am3_mojo_module.mojo, the Python extension module `am3_mojo`.

Its class `AM3` has the methods, argument types and docstrings of the AM3 v1.2.0
Python interface (tools/am3_api.json). An introspection of the original
pybind11 module gave that file. The file also has am3_mojo's notes on
get_electron_neutrinos and get_muon_neutrinos. The class also has the methods
of the added processes (tools/am3_mojo_api.json, same format).

The script formats the module with `mojo format`, like the rest of the Mojo
code. It calls the `mojo` next to the Python that runs it (.venv/bin/mojo).

The generated module records a digest of the generator and of the two API
descriptions. With `--check`, the script exits with status 1 if the module
came from other ones. tools/mojo_build_backend.py runs this check before it
compiles.

usage: .venv/bin/python tools/gen_bindings.py [--check]
"""

import argparse, hashlib, json, os, re, subprocess, sys, tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "src", "am3_mojo_module.mojo")


def inputs_digest():
    h = hashlib.sha256()
    for f in ("gen_bindings.py", "am3_api.json", "am3_mojo_api.json"):
        with open(os.path.join(ROOT, "tools", f), "rb") as fh:
            h.update(fh.read())
    return h.hexdigest()


INPUTS_LINE = "# inputs sha256 "
ap = argparse.ArgumentParser(
    description="Generate src/am3_mojo_module.mojo from tools/am3_api.json and"
    " tools/am3_mojo_api.json."
)
ap.add_argument(
    "--check",
    action="store_true",
    help="Write nothing. Exit with status 1 if the module came from another"
    " generator or other API descriptions.",
)
if ap.parse_args().check:
    with open(OUT, encoding="utf-8") as f:
        sys.exit(0 if INPUTS_LINE + inputs_digest() + "\n" in f.read() else 1)
MODULE = "am3_mojo"
VERSION = "0.2.0"
API_VERSION = "1.0.1"
api = json.load(
    open(os.path.join(ROOT, "tools", "am3_api.json"), encoding="utf-8")
)
ext = json.load(
    open(os.path.join(ROOT, "tools", "am3_mojo_api.json"), encoding="utf-8")
)
clash = {n for n, _ in api} & {n for n, _ in ext}
if clash:
    raise SystemExit(
        f"am3_mojo_api.json redefines AM3 methods: {sorted(clash)}"
    )
api = api + ext
api = [(n, d.replace("am3.AM3", f"{MODULE}.AM3")) for n, d in api]


def mojo_str(s):
    s = s.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")
    return '"' + s + '"'


F = "typing.SupportsFloat | typing.SupportsIndex"

# The on/off switches are Python bools. In AM3, get_verbosity_level returns a
# float. Here, it returns a bool.
BOOL_RET_OVERRIDE = {"get_verbosity_level"}


def bool_doc(doc):
    lines = doc.split("\n")
    for i, l in enumerate(lines[1:], 1):
        l = re.sub(r"\bset to 0/1 \(off/on\)", "set to False/True (off/on)", l)
        l = re.sub(
            r"\b0 \(([^()]*(?:\([^()]*\)[^()]*)*)\) / 1 \(",
            r"False (\1) / True (",
            l,
        )
        l = re.sub(r"\b0=([^,]*), 1=", r"False=\1, True=", l)
        l = l.replace("(1=yes, 0=no)", "(True=yes, False=no)")
        l = re.sub(r"Default:\s*0$", "Default: False", l)
        l = l.replace("Setting to zero turns off", "Setting to False turns off")
        lines[i] = l
    return "\n".join(lines)


# The profiler also has slots for the added processes: stages, and parts of
# AM3's stages.
PROFILED = (
    "36 sub-steps profiled in the evolution of one step",
    "56 sub-steps profiled in the evolution of one step (AM3's 36, then 20 of"
    " the added processes). A step without the hadronic part gives 0 for the"
    " sub-steps that it skips.",
)
# A clear zeroes the profiled times, as in a fresh object (AM3 keeps them).
PROFILED_LAST = (
    " sub-steps that it skips.\n",
    " sub-steps that it skips. The times are those of the last step with the"
    " profiler on (set_profile_timing). On a fresh object and after a clear"
    " (clear_am3, clear_particle_densities), they are 0 until such a step.\n",
)

# AM3's docstring has the two treatments the wrong way round (ProtonProton.h has
# them right). The value 0 applies the direct kernel, and 1 sends the pi0 into
# the cascade.
PI0_CASCADE = (
    "Set to 0 (use same treatment as for photopion) / 1 (use Kaafexhiu et al."
    " 2014 treatment with direct kernel from protons)",
    "Set to 0 (use Kafexhiu et al. 2014 treatment with direct kernel from"
    " protons) / 1 (use same treatment as for photopion)",
)

# AM3's docstrings give 100 as the default of the matrix threshold, but both
# codes set it to 10 (SimulationManager.cc).
THRESHOLD_MATRIX = ("Default:  100\n", "Default:  10\n")
# AM3's docstrings of the two dominance thresholds swap their effects (the
# comments of AM3's Solver.cc have them right). The solver ignores the cooling
# of a bin where it is below threshold_esc_dom times the escape. Where a step
# cools a bin's particles by threshold_matrix bins or more, it solves the bin
# analytically. It then leaves out the escape where that is below
# threshold_cool_dom times the cooling. The matrix threshold picks the step of a
# bin within the same time step, by its Courant number |A| dt/dx at the bin's
# lower edge. am3_mojo also limits the bins that take the matrix (_X_MOST in
# solver/step.mojo). If a matrix threshold below 0.5 applies, the bins that the
# cooling moves by less than half a bin take the analytic step. This step stops
# their cooling or counts their particles twice. So a lower threshold acts as
# 0.5 (_find_regimes in solver/step.mojo).
THRESHOLD_COOL_DOM = (
    "between the escape and cooling terms below which cooling is ignored.",
    "between the escape and cooling terms below which escape is ignored,"
    " where the cooling moves the particles by threshold_matrix bins or more"
    " in a time step.",
)
THRESHOLD_ESC_DOM = (
    "between the cooling and cooling terms below which escape is ignored.",
    "between the cooling and escape terms below which cooling is ignored.",
)
# Only the bins whose cooling the solver ignores take the exact step of escape
# and injection (StepPlan._plan_escape). The solver's test is strict: at 0, no
# bin takes that step. The weakly cooling bins where escape dominates then take
# the Chang & Cooper step, which is not exact for them. So am3_mojo rejects 0
# and below.
ESC_DOM_RANGE = (
    "Default:  1e-2\n",
    "Default:  1e-2\nRange: above 0. Where the solver ignores the cooling, a"
    " bin takes the exact step of escape and injection. So a lower value is"
    " not more exact. A value below the default hands the weakly cooling bins"
    " where escape dominates to the Chang & Cooper step. This step is not"
    " exact for them. At 0 or below, all of them take that step. So the range"
    " starts above 0. A value so small that its product with a bin's escape"
    " rate falls below the solver's floor of 1e-150 acts as 0 for that bin.\n",
)
THRESHOLD_MATRIX_STEP = (
    "Threshold level of the fraction between the threshold_matrix/A and dt/dx"
    " below which we switch to analytic step in the following time step.",
    "Threshold level of the number of bins by which the cooling moves the"
    " particles in a time step, |A| dt/dx. Below it, the solver takes the"
    " Chang & Cooper matrix for a bin. At or above it, the solver takes an"
    " analytic step. The choice applies in the same time step. At the default"
    " threshold_esc_dom, a bin that the particles leave more than 500 times"
    " per time step takes the analytic step at any matrix threshold. The count"
    " includes cooling and escape. So a threshold above 476 acts as 476. One"
    " below 0.5 acts as 0.5: the analytic step is not right for bins that the"
    " cooling moves by less than half a bin.",
)

# AM3's docstring gives a time step of 0.01 of the escape timescale. Both codes
# set 1e-3 of the constructor's escape timescale, 1e6 s (RunParams.cc). They
# keep it when the escape timescale changes. Outside the range, a solver's step
# is not a normal double, so am3_mojo rejects it.
TIME_STEP = (
    "Default: 0.01 * escape_timescale\n",
    "Default: 1e3 (1e-3 * the default escape_timescale). It does not follow"
    " set_escape_timescale.\nRange: 0, or 2.2250738585072014e-308 to"
    " 4.890868100201192e285 s. Outside this range, a solver's step underflows"
    " or overflows: the hadron solvers count in seconds, and the e+- and"
    " photon solvers count in units of 2.7e-23 s.\n",
)

# AM3's docstring says that the minimum IC photon energy applies only with
# set_lep_optimizer_on and is 1e-3 eV by default. Both codes always use it, by
# default at point 100 of the photon grid (SimulationManager.cc).
COMPTON_EMIN = (
    "This parameter is only used when set_lep_optimizer_on is turned on.\n"
    "Default: 1e-3 eV\n",
    "The code uses it with and without set_lep_optimizer_on, which sets it to"
    " 1e-3 eV.\nDefault: 7.8e-3 eV\n",
)

# AM3's docstring prints a backslash and an n instead of a line break. These
# protons are also one of the two parts of the target gas.
PP_DENSITY = (
    "[cm-3].\\nDefault",
    (
        "[cm-3].\nThey are also the protons of the target gas. Electrons and"
        " positrons radiate bremsstrahlung on them"
        " (`set_process_bremsstrahlung`), and the photons make pairs in their"
        " field (`set_process_gas_pair_production`). The electrons of the gas"
        " have their own density (`set_target_electron_density`). The code"
        " does not take it equal to this one.\nDefault"
    ),
)

# AM3's docstrings say that the acceleration factors apply only with the
# estimates on. Both codes read them in the acceleration timescales and in the
# estimates of estimate_max_*_energy() whatever the switch. The switch decides
# only whether the steps take the estimates. Below the smallest normal double,
# the electron factor can make the acceleration rate 0/0 without a field. So
# am3_mojo rejects such factors, also for the protons.
ACCEL = "This is only used when set_estimate_max_energies has been tuned on.\n"
ACCEL_SWITCH = (
    " That switch decides only whether the steps use the estimate.\n"
    "Range: 2.2250738585072014e-308 (the smallest normal double) or more"
)
ELECTRON_ACCEL = (
    ACCEL,
    "With set_estimate_max_energies on or off, it sets the"
    " acceleration timescales (get_t_pair_acceleration) and the estimate of"
    " estimate_max_electron_energy()." + ACCEL_SWITCH + ". Below it, the"
    " acceleration rate can be NaN without a field.\n",
)
PROTON_ACCEL = (
    ACCEL,
    "With set_estimate_max_energies on or off, it sets the"
    " acceleration timescales (get_t_proton_acceleration) and the estimate of"
    " estimate_max_proton_energy()." + ACCEL_SWITCH + ", as for the electron"
    " factor.\n",
)

# The e+e- annihilation and the gas annihilation need the positrons apart, so
# the merge stops them (SimulationManager.pair_annihilation_active and
# gas_annihilation_active). Their switches and getters stay on. Without the
# gas annihilation, the step keeps no cold e+- (cold_pairs_on). AM3's
# docstring presents the merge as a gain of speed only.
MERGE = (
    "Turning this on leads to a small improvement in performance.\n",
    "Turning this on leads to a small improvement in performance. It also"
    " stops the processes that need the positrons apart, although their"
    " switches stay on: e+e- annihilation (set_process_pair_annihilation)"
    " and the annihilation of positrons with electrons at rest"
    " (set_process_gas_annihilation). No pairs annihilate. The e+- that cool"
    " below the grid leave it, as in AM3, so the step keeps no cold e+-"
    " (get_cold_electron_density).\n",
)

# AM3's docstrings name six of the eight values that the power-law getters
# return: those of the setters (AM3.cc).
POWERLAW = (
    "luminosity, minimum energy, break energy, maximum energy, spectral index"
    " below the break, and spectral index above the break.",
    "region volume [cm^3], injection luminosity [erg/s], minimum energy [eV],"
    " break energy [eV], maximum energy [eV], spectral index below the break,"
    " spectral index above the break, and exponential cutoff steepness.",
)

# evolve_step raises for photo-pion production switched on after an init_kernels
# without it, because init_kernels builds its kernels. An init_kernels with the
# process off keeps the photo-pion and pp kernels that an earlier one built on
# the same grid (as AM3 does). So the process then acts.
KEPT = (
    " If an earlier `init_kernels` on the same grid built its kernels, it uses"
    " them instead."
)
PHOTOPION = (
    "Master switch for photopion production.\n",
    "Master switch for photopion production. Set it before `init_kernels`:"
    " switched on after an `init_kernels` without it, `evolve_step` raises."
    + KEPT
    + "\n",
)

# AM3's docstrings say that the e- and e+ are not updated while the positrons
# are merged. Both codes split the merged pairs after every merged step
# (SimulationManager.cc).
MERGED = (
    "If `get_process_merge_positrons_into_electrons() == 1`, this array will"
    " not be updated; the densities of electrons and positrons can only be"
    " checked via get_pairs().\n",
    "If `get_process_merge_positrons_into_electrons() == 1`, each step splits"
    " the merged pairs of each bin into electrons and positrons. The ratio is"
    " that of the bin's electrons and positrons before the merge (all"
    " electrons where there were none).\n",
)

# AM3's docstrings say that the maximum target-photon energies of inverse
# Compton and Bethe-Heitler pair production apply only with
# set_lep/had_optimizer_on. They say the same of the minimum proton energy of
# Bethe-Heitler pair production and give 1 MeV and 1 TeV as the defaults. Both
# codes always use these limits, by default at m_e c^2 and at point 70 of the
# hadron grid, 1.1 TeV (SimulationManager.cc).
COMPTON_EMAX = (
    "This parameter is only used when set_lep_optimizer_on is turned on.\n"
    "Default: 1MeV (approx. m_e c^2)\n",
    "The code uses it with and without set_lep_optimizer_on, which sets it to"
    " 1 MeV.\nDefault: 511 keV (m_e c^2)\n",
)
BH_PROTONS_MIN = (
    "This parameter is only used when set_had_optimizer_on is tuned on.\n"
    "Default: 1 TeV\n",
    "The code uses it with and without set_had_optimizer_on, which sets it to"
    " 1 TeV.\nDefault: 1.1 TeV\n",
)
# The first overload of this setter describes another parameter, of the
# gamma-gamma kernel.
BH_PHOTON_MAX = (
    "optimisation of full kernel of injection of lepton pairs due to gamma"
    " gamma pair annihilation: factor above threshold energy where to stop"
    " kernel\nThis parameter is only used when set_had_optimizer_on is tuned"
    " on.\nDefault: 1e6\n",
    "For fast version of Bethe-Heitler e-production: max. target photon"
    " energy\nThe code uses it with and without set_had_optimizer_on, which"
    " sets it to 1 MeV.\nDefault: 511 keV (m_e c^2)\n",
)
BH_PHOTON_MAX_2 = (
    "This parameter is only used when set_had_optimizer_on is tuned on.\n"
    "Default: 1 MeV (approx. m_e c^2)\n",
    "The code uses it with and without set_had_optimizer_on, which sets it to"
    " 1 MeV.\nDefault: 511 keV (m_e c^2)\n",
)
PHOTOPION_MAX = (
    "Default: 1 MeV (approx. m_e c^2)\n",
    "Default: 511 keV (m_e c^2)\n",
)

# AM3 stores the grid switches in C++ bools, which read as True whatever the
# user sets (AM3.cc). So AM3's every-2nd-grid-point code is unreachable, and
# am3_mojo always uses the full grid.
GRID = (
    "the switch always reads as True (AM3 stores it in a C++ bool) and the code"
    " uses the full grid: AM3's every-2nd-grid-point option is unreachable.\n"
)
COMPTON_EMISSION_GRID = (
    "0=full photon out grid, 1=every 2nd photon grid point + interpolation.\n"
    "This parameter is only used when set_lep_optimizer_on is turned on.\n",
    GRID,
)
COMPTON_TARGET_GRID = (
    "0=full target grid, 1=every 2nd target grid point.\nThis parameter is"
    " only used when set_lep_optimizer_on is turned on.\n",
    GRID,
)
PHOTOPION_GRID = (
    " 0=full target grid, 1=every 2nd target grid point\n",
    " " + GRID,
)
BH_PAIRS_GRID = (
    "0=full electrons and positrons out grid, 1=every 2nd electrons and"
    " positrons grid point + interpolation\nThis parameter is only used when"
    " set_had_optimizer_on is tuned on.\n",
    GRID,
)

# AM3's docstrings do not say that init_kernels ends with clear_am3 (both
# codes). So init_kernels drops the escape, injection and extra-cooling rates
# set before it. A fresh object has no escape until set_escape_timescale
# computes the rates from the stored escape timescale. The escape-fraction
# setters do the same for their species.
INIT_KERNELS = (
    "on the sizes of the energy grids.\n",
    "on the sizes of the energy grids.\nIt ends with clear_am3(): set the"
    " escape timescale, the injection and the escape and extra-cooling arrays"
    " after it.\n",
)
ESCAPE_DEFAULT = (
    "Default: 1e6.\n",
    "Default: 1e6. The escape rates follow it from this call on: a fresh"
    " object, init_kernels() and clear_am3() leave them zero. A"
    " set_escape_fraction_* call also sets the rates of its species from the"
    " stored value.\n",
)

# AM3's docstring names only the densities and the injection rates. clear_am3
# also zeroes the escape and extra-cooling arrays and the rates that the
# processes computed (both codes), and am3_mojo resets the estimated maximum
# energies.
CLEAR_AM3 = (
    "Set all current particle densities and injection rates to zero.\n",
    "Set to zero all current particle densities, the injection, escape and"
    " extra-cooling arrays and the rates that the processes computed. Also"
    " reset the estimated maximum energies to those of a fresh object.\n",
)

# With parse_sed off, the steps evolve only the totals. If the user switches
# parse_sed on after such a step, am3_mojo starts the components from zero.
# (AM3 evolves them on from the values that they kept, which then no longer add
# up to the totals.)
PARSE_SED = (
    "while for efficiency it should be turned off.\n",
    "while for efficiency it should be turned off.\nSteps with it off evolve"
    " only the totals. If you switch it on after such a step, the components"
    " start from zero and count the particles from the next step on.\n",
)

# The two methods take no argument. They switch a selection on, and no call
# switches it off again.
OPTIMIZER_LEP = (
    "Include or exclude leptonic optimization routines.\nSetting to 1 turns"
    " on the necessary selection of switches for optimization of leptonic"
    " processes.\nSet to 0 (off) / 1 (on)\n",
    "Turn on the selection of switches and limits that optimizes the leptonic"
    " processes.\nThe method takes no argument: to go back, set the switches"
    " and limits one by one.\n",
)
OPTIMIZER_HAD = (
    "Include or exclude hadronic optimization routines. Setting to 1 turns on"
    " the necessary selection of switches for optimization of hadronic"
    " processes.\nSet to 0 (off) / 1 (on)\n",
    "Turn on the selection of switches and limits that optimizes the hadronic"
    " processes.\nThe method takes no argument: to go back, set the switches"
    " and limits one by one.\n",
)
# The approximation puts the pairs of an absorbed photon in 15 equal shares on
# 14 lepton bins. Eight shares go from half the photon energy up, and seven go
# from there down. AM3's verbose output calls it "8bin".
EIGHT_BIN = ("14-bin approx.", "eight-bin approx.")
# AM3's docstring gives a volume the unit cm-3.
VOLUME = ("region volume [cm-3]", "region volume [cm3]")
PAIR_EMISSION = (
    " [s]\n",
    " [s]\nWith positrons tracked apart, it is the electrons over the"
    " electrons' part of the source.\n",
)
# The e+- of photons in the magnetic field and of double pair production join
# those of gamma gamma -> e+ e-.
PAIR_EMISSION_PHOTONS = (
    " part of the source.\n",
    " part of the source.\nThe source also holds the e+- of magnetic pair"
    " production (`set_process_magnetic_pair_production`) and of double pair"
    "\nproduction (`set_process_double_pair_production`).\n",
)
QUANTUM_PAIRS = (
    "Turning it off leads to an improvement in performance.\n",
    "Turning it off leads to an improvement in performance.\nThe energy loss"
    " has its own switch, `set_process_quantum_syn_cooling`.\nThe pair"
    " production of photons in the magnetic field"
    " (`set_process_magnetic_pair_production`) acts only with it.\n",
)
# AM3's docstrings do not say that the two switches belong together.
QUANTUM_COOLING = (
    "cooling of all charged particles.\n",
    "cooling of all charged particles.\nSet it together with"
    " `set_process_quantum_syn`: with only one of the two, the e+- do not lose"
    " the energy that they emit.\n",
)
# The component also holds the e+- of added processes, which AM3's docstring
# cannot name.
PAIRS_OF_PHOTONS = (
    "for pair produced electrons and positrons\n",
    "for pair produced electrons and positrons\n"
    "It also holds the e+- of magnetic pair production"
    " (`set_process_magnetic_pair_production`) and of double pair production"
    "\n(`set_process_double_pair_production`). `get_pairs_magnetic` and"
    " `get_pairs_double` give each of these alone.\nIt holds the e+- of the"
    " decays of the muons and pions of the photon-photon origin too"
    "\n(`get_muons_gamma_gamma`, `get_photons_pi0_decay_gamma_gamma`).\n",
)
PAIR_EMISSION_DECAY = (
    " [s]\n",
    " [s]\nWith positrons tracked apart, it is the electrons over the"
    " electrons' part of the source.\nThe getter needs parse_sed on: with it"
    " off, this source is part of the total only and the timescale is"
    " infinite.\n",
)
DECAY_OFF = (
    " [s]\n",
    " [s]\nThe timescale is infinite (1e200 s) while the decay or the hadronic"
    " processes are off.\n",
)
# AM3's adiabatic loss getters report three times the expansion timescale
# whatever the switches. am3_mojo's getters follow the switches, as its other
# loss getters do. The e+- rates are in code units, so the e+- getter's value
# for no loss is 2.7e177 s.
ADIABATIC_PAIRS = (
    " [s]\n",
    " [s]\nIt is three times the expansion timescale. It is infinite"
    " (2.7e177 s) while the adiabatic cooling is off.\n",
)
ADIABATIC_PROTONS = (
    " [s]\n",
    " [s]\nIt is three times the expansion timescale. It is infinite (1e200 s)"
    " while the adiabatic cooling or the hadronic processes are off.\n",
)
# Below gamma = 10, slow Compton moves e+- by many bins at once. So its solver
# cooling (the net move to the next bin) misses most of the loss. The getter
# takes the mean energy change of all moves (SlowCompton.A_mean). A gain is not
# a cooling time, so such bins report none.
PAIR_COMPTON = (
    " [s]\n",
    " [s]\nBelow a Lorentz factor of 10, with set_process_slow_electron_compton,"
    " it takes the mean energy loss of all the scatterings of the exact"
    " kernel. Where the e+- gain energy from the photons on average, it is"
    " infinite (2.7e177 s).\n",
)

# AM3's docstring gives no range. am3_mojo raises outside the range, and with pp
# on, init_kernels raises when the pp transition energy lies above the hadron
# grid. The photon bound is the electron rest energy itself (MEC2_EV). With
# "511 keV" as the stated bound, a value slightly below 511 keV meets that
# bound and still raises.
GRID_RANGE = (
    "max. energy for all particles [eV]\n",
    "max. energy for all particles [eV]\nRange: 1e-100 eV <= min. photon"
    " energy < 510998.95 eV (the electron rest energy), 1e-100 eV <= min."
    " neutrino energy < 1 GeV and 10 GeV <= max. energy < 1e80 eV. With pp"
    " collisions on, init_kernels() also needs the pp transition energy"
    " (set_pp_transition_energy_to_delta_approx, by default 100 GeV) on the"
    " hadron grid. With the default, this needs a max. energy of 110 GeV or"
    " more. For a smaller grid, lower the transition energy or switch pp"
    " off.\n",
)

# AM3's docstring gives no limit. With pp on, init_kernels and evolve_step
# raise for a transition energy above the hadron grid.
PP_TRANSITION = (
    "Default: 1e11\n",
    "Default: 1e11\nWith pp collisions on, it must lie on the hadron grid"
    " (update_energy_grid). For an energy above the grid's top,"
    " init_kernels() raises. If you set it after init_kernels(), the next"
    " evolve_step() raises. An energy within 1e-9 of a grid point counts as"
    " that point. A negative value stands for 1e11.\n",
)

# init_kernels builds the kernels of these four processes only with them on,
# as in AM3. If the user switches them on after it, they make nothing, as most
# added processes do. (The pairs in the magnetic field, the Coulomb losses, the
# pions of pp collisions below 11 GeV and the Dalitz decay of the pi0 start in
# the next step.) Photo-pion production raises (PHOTOPION). pp collisions act
# on the kernels of an earlier init_kernels on the same grid (KEPT). AM3's
# docstrings do not say so.
LATE = (
    " Set it before `init_kernels`: switched on after an `init_kernels`"
    " without it, it stays inactive."
)
PP_LATE = (
    "Master switch for proton-proton interactions.\n",
    "Master switch for proton-proton interactions." + LATE + KEPT + "\n",
)
BH_LATE = (
    "Master switch for Bethe-Heitler pair production (p gamma-> p e+ e-).\n",
    "Master switch for Bethe-Heitler pair production (p gamma-> p e+ e-)."
    + LATE
    + "\n",
)
GG_LATE = (
    "Master switch for photon-photon annihilation and resulting pair"
    " production (gamma gamma-> e+ e-). \n",
    "Master switch for photon-photon annihilation and resulting pair"
    " production (gamma gamma-> e+ e-)." + LATE + "\n",
)
IC_LATE = (
    "Master switch for electron/positron inverse Compton emission and"
    " cooling.\n",
    "Master switch for electron/positron inverse Compton emission and"
    " cooling." + LATE + "\n",
)

# AM3's docstrings give no range. For an energy more than one bin below a grid,
# AM3 returns a negative index, which numpy counts from the end of an array. Up
# to one bin below, it returns 0. am3_mojo raises below the grid's first point.
# Above the top point, the index is that of the point at or below the energy,
# as on the grid. So it reaches the grid's size only one bin above.
GRID_INDEX = (
    "grid array index\n",
    "grid array index\nThe method raises for an energy below the grid's first"
    " point. An energy one bin or more above the grid's top point gives the"
    " grid's size or more.\n",
)

# AM3's docstring says that the master switch turns off the switches of the
# protons, pions and muons. The text breaks off after "while". The switches
# keep their values, and the master switch gates their processes (both codes).
# init_kernels builds no hadronic kernel without it. So evolve_step raises if
# the user switches it on after such an init_kernels.
HADRONIC = (
    "Setting to zero turns off all switches belonging to protons, pions and"
    " muons, while \n",
    "Setting to False turns off all processes of the protons, neutrons, pions,"
    " muons, neutrinos, kaons and charm hadrons, while their own switches keep"
    " their values. The steps then leave these particles as they are, and no"
    " photons or e+- come from them. Set it before `init_kernels`: switched on"
    " after an `init_kernels` without it, `evolve_step` raises.\n",
)
# AM3's docstrings of the photons of the pp pairs name the photo-pion pairs
# (copied from get_photons_photo_pion_pairs_*). AM3.h names the p-p pairs.
PP_PAIRS = ("from photopion prduction", "from proton-proton interactions")
# AM3's docstring of this getter is that of get_process_annihilation_cooling,
# about the gamma-gamma photon loss. The switch gates the photo-pion energy
# loss of the protons and neutrons (both codes).
PHOTOPION_COOLING = (
    "the photon disappearance term due to photon-photon interactions",
    "the photo-pion energy loss of the protons and neutrons",
)
# AM3's docstring gives the two sub-switches the effects of the gamma-gamma
# ones (get_process_annihilation's text). The cooling switch gates the protons'
# Bethe-Heitler energy loss (both codes).
BH_SWITCHES = (
    "pair emission and photon annihilation",
    "pair emission and proton cooling",
)
# AM3's docstrings describe another process, a Compton scattering in which the
# photons give energy to the e+-. In both codes, the switch only removes the
# photons that e+- inverse Compton scatters out of their bin (aficG in
# Pass_Coeff_Phot). The e+- gain no energy from it.
COMPTON_PHOTON_LOSS = (
    "Include photon energy losses due to electron/positron scattering. As"
    " opposed to inverse Compton, this is the 'regular' Compton scattering"
    " where the photons transfer energy to the electrons and positrons.\n",
    "Include the photon loss of electron/positron inverse Compton: each"
    " scattering removes its photon from its energy bin. With it off, the"
    " step adds the scattered photons but removes none, so the number of"
    " photons grows. The electrons and positrons gain no energy from it. It"
    " acts only with the master switch `set_process_electron_compton` on.\n",
)
COMPTON_PHOTON_LOSS_GETTER = (
    "photon energy losses from direct Compton",
    "the photon loss of electron/positron inverse Compton",
)
# AM3's docstrings name two getters that do not exist.
MUON_SYN = (
    "`get_process_muon_emission()` and `get_process_muon_cooling()`",
    "`get_process_muon_syn_emission()` and `get_process_muon_syn_cooling()`",
)
MUON_COMPTON = (
    "`get_process_muon_emission()` and `get_process_muon_cooling()`",
    "`get_process_muon_compton_emission()` and"
    " `get_process_muon_compton_cooling()`",
)

# Steps with parse_sed off do not evolve AM3's components, but they evolve the
# tau neutrinos of the charm decays (get_tau_neutrinos).
NU_TAU = (
    "neutrinos and anti-neutrinos of all flavors\n",
    "neutrinos and anti-neutrinos of all flavors\nAfter steps with"
    " `set_process_parse_sed(False)`, which evolve only the totals, the"
    " array leaves out the tau neutrinos of the charm decays (see"
    " `get_tau_neutrinos`). Once parse_sed is on again, its other neutrinos"
    " count from then on, and its tau neutrinos from the start of the run.\n",
)

# AM3's docstrings give the energy loss of the expansion its timescale. In both
# codes, the adiabatic loss takes three times this timescale, as for
# relativistic particles in a volume that grows at the rate 1/t_exp
# (Expansion.cc). The dilution, which AM3's texts leave out, takes t_exp
# itself. The default is the constructor's escape timescale. It stays when
# set_escape_timescale changes the escape timescale (RunParams.cc).
EXPANSION = (
    "This leads to an energy-independent energy loss term for all charged"
    " particles with the same timescale.\n",
    "It dilutes all particles on this timescale (set_process_expansion), and"
    " gives the charged ones an energy-independent energy loss on three times"
    " this timescale (set_process_adiabatic_cooling).\n",
)
EXPANSION_DEFAULT = (
    "Default: same value as `escape_timescale`.\nDefault:  1e6\n",
    "Default: 1e6 (the default escape_timescale). It does not follow"
    " set_escape_timescale.\n",
)

# The kaons and charm hadrons have no escape setters of their own. The charged
# ones take the escape rates of the charged pions, and the neutral ones those of
# the neutrons (SimulationManager._kaon_charm_escape_cooling).
PION_ESCAPE_SHARED = (
    "It also sets the escape of the charged kaons (K+-) and charm hadrons"
    " (D+-, Ds+-, Lambda_c+ and anti-Lambda_c-). They have no escape setter"
    " of their own.\n"
)
NEUTRON_ESCAPE_SHARED = (
    "It also sets the escape of the neutral kaons (K0_S and K0_L) and charm"
    " mesons (D0 and anti-D0). They have no escape setter of their own.\n"
)
PION_ESCAPE = (
    "pions as an array. [s]\n",
    "pions as an array. [s]\n" + PION_ESCAPE_SHARED,
)
PION_ESCAPE_FRACTION = (
    "partial pion confinement.\n",
    "partial pion confinement.\n" + PION_ESCAPE_SHARED,
)
NEUTRON_ESCAPE = (
    "neutrons as an array. [s]\n",
    "neutrons as an array. [s]\n" + NEUTRON_ESCAPE_SHARED,
)
NEUTRON_ESCAPE_FRACTION = (
    "partial neutron confinement.\n",
    "partial neutron confinement.\n" + NEUTRON_ESCAPE_SHARED,
)

# Some decays make photons without a pi0. Whatever the pion decay switch,
# SimulationManager._decay_photons adds these photons to the pi0-decay photons
# of their origin. The pp collisions add those of the eta decays only while the
# pp pi0 go into the cascade. In the other mode, AM3's pp photons already hold
# them. AM3's texts name the pi0 only.
ADDED_PHOTONS = (
    " the photons that the eta, pp hyperon and charm decays make without a"
    " pi0. Examples are eta -> gamma gamma and Sigma0 -> Lambda gamma. The pp"
    " eta add theirs only while the pp pi0 go into the cascade. Otherwise"
    " AM3's pp photons hold them. With pion decay off, it holds only these.\n"
)
# The total is the sum of the three components. The third holds the pi0 of
# gamma gamma -> pi0 pi0.
PI0_PHOTONS = (
    "pi0 decays\n",
    "pi0 decays\nIt is the sum of `get_photons_pi0_decay_photopion`,"
    " `get_photons_pi0_decay_proton_proton` and"
    " `get_photons_pi0_decay_gamma_gamma`.\nIt also holds" + ADDED_PHOTONS,
)
PI0_PHOTONS_PHOTOPION = (
    "photopion-produced pi0 decays\n",
    (
        "photopion-produced pi0 decays\nIt also holds the photons that the eta"
        " and charm decays of photo-hadronic interactions make without a pi0."
        " An example is eta -> gamma gamma. With pion decay off, it holds only"
        " these.\n"
    ),
)
PI0_PHOTONS_PROTON_PROTON = (
    "pp-produced pi0 decays\n",
    (
        "pp-produced pi0 decays\nIt also holds the photons that the eta,"
        " hyperon and charm decays of pp collisions make without a pi0."
        " Examples are eta -> gamma gamma and Sigma0 -> Lambda gamma. The eta"
        " add theirs only while the pp pi0 go into the cascade. Otherwise AM3's"
        " pp photons hold them. With pion decay off, it holds only these.\n"
    ),
)
PI0_INJECTION = (
    "neutral pion decay [s]\n",
    "neutral pion decay [s]\nThe injection also holds" + ADDED_PHOTONS,
)

# AM3's docstring names only the densities. am3_mojo also resets the estimated
# maximum energies, and the timescale getters report no rate of the last run. So
# a run from new densities starts as on a fresh object. The decay getters of the
# neutrons, kaons and charm hadrons also follow the decay tables that the last
# init_kernels built for the switches of that time. Hadrons left after a
# switch-off still decay.
CLEAR_DENSITIES = (
    "Set all current particle densities to zero.\n",
    "Set all current particle densities to zero, and reset the estimated"
    " maximum energies to those of a fresh object. Until the next step, every"
    " timescale getter reports what a fresh object with the same settings"
    " reports, both now and at init_kernels(). The decay getters of the"
    " neutrons, kaons and charm hadrons need the latter: they follow the decay"
    " tables that init_kernels() builds. The injection, escape and"
    " extra-cooling arrays stay as they are (clear_am3 zeroes them too).\n",
)

CORRECTIONS = {
    "update_energy_grid": [GRID_RANGE],
    "set_process_pp": [PP_LATE],
    "set_process_bethe_heitler": [BH_LATE],
    "set_process_annihilation": [GG_LATE],
    "set_process_electron_compton": [IC_LATE],
    "set_process_quantum_syn": [QUANTUM_PAIRS],
    "set_process_quantum_syn_cooling": [QUANTUM_COOLING],
    "eV_to_lep_grid_index": [GRID_INDEX],
    "eV_to_photon_grid_index": [GRID_INDEX],
    "eV_to_had_grid_index": [GRID_INDEX],
    "eV_to_neutrino_grid_index": [GRID_INDEX],
    "set_pp_transition_energy_to_delta_approx": [PP_TRANSITION],
    "set_lep_optimizer_on": [OPTIMIZER_LEP],
    "set_had_optimizer_on": [OPTIMIZER_HAD],
    "set_optimize_annihilation_pair_emission": [EIGHT_BIN],
    "set_powerlaw_injection_parameters_electrons": [VOLUME],
    "set_powerlaw_injection_parameters_protons": [VOLUME],
    "get_t_pair_emission_from_injection": [PAIR_EMISSION],
    "get_pairs_annihilation": [PAIRS_OF_PHOTONS],
    "get_t_pair_emission_from_annihilation": [
        PAIR_EMISSION,
        PAIR_EMISSION_PHOTONS,
    ],
    "get_t_pair_emission_from_bethe_heitler": [PAIR_EMISSION],
    "get_t_pair_emission_from_photopion": [PAIR_EMISSION_DECAY],
    "get_t_pair_emission_from_proton_proton": [PAIR_EMISSION_DECAY],
    "get_t_pion_decay": [DECAY_OFF],
    "get_t_muon_decay": [DECAY_OFF],
    "get_t_pair_adiabatic": [ADIABATIC_PAIRS],
    "get_t_pair_compton": [PAIR_COMPTON],
    "get_t_proton_adiabatic": [ADIABATIC_PROTONS],
    "clear_am3": [CLEAR_AM3],
    "set_process_parse_sed": [PARSE_SED],
    "get_profiled_times": [PROFILED, PROFILED_LAST],
    "init_kernels": [INIT_KERNELS],
    "set_escape_timescale": [ESCAPE_DEFAULT],
    "get_profiled_time_labels": [PROFILED],
    "set_process_pp_emission_pi0_into_cascade": [PI0_CASCADE],
    "set_solver_threshold_matrix": [THRESHOLD_MATRIX, THRESHOLD_MATRIX_STEP],
    "get_solver_threshold_matrix": [THRESHOLD_MATRIX],
    "set_solver_threshold_cool_dom": [THRESHOLD_COOL_DOM],
    "set_solver_threshold_esc_dom": [THRESHOLD_ESC_DOM, ESC_DOM_RANGE],
    "set_electron_accel_factor": [ELECTRON_ACCEL],
    "set_proton_accel_factor": [PROTON_ACCEL],
    "set_process_merge_positrons_into_electrons": [MERGE],
    "set_solver_time_step": [TIME_STEP],
    "set_optimize_compton_emission_emin": [COMPTON_EMIN],
    "set_optimize_compton_target_emax": [COMPTON_EMAX],
    "set_optimize_bethe_heitler_incoming_protons_min": [BH_PROTONS_MIN],
    "set_optimize_bethe_heitler_target_photon_max": [
        BH_PHOTON_MAX,
        BH_PHOTON_MAX_2,
    ],
    "set_optimize_photopion_target_photon_max": [PHOTOPION_MAX],
    "set_optimize_compton_emission_grid": [COMPTON_EMISSION_GRID],
    "set_optimize_compton_target_grid": [COMPTON_TARGET_GRID],
    "set_optimize_photopion_target_photon_grid": [PHOTOPION_GRID],
    "set_optimize_bethe_heitler_outgoing_pairs_grid": [BH_PAIRS_GRID],
    "get_powerlaw_injection_parameters_electrons": [POWERLAW],
    "get_powerlaw_injection_parameters_protons": [POWERLAW],
    "set_pp_target_proton_density": [PP_DENSITY],
    "set_process_photopion": [PHOTOPION],
    "get_electrons": [MERGED],
    "get_positrons": [MERGED],
    "set_process_hadronic": [HADRONIC],
    "get_photons_proton_proton_pairs_syn": [PP_PAIRS],
    "get_photons_proton_proton_pairs_compton": [PP_PAIRS],
    "get_photons_proton_proton_pairs_syn_compton": [PP_PAIRS],
    "get_process_photopion_cooling": [PHOTOPION_COOLING],
    "get_process_bethe_heitler": [BH_SWITCHES],
    "get_process_muon_syn": [MUON_SYN],
    "get_process_muon_compton": [MUON_COMPTON],
    "set_process_compton_photon_energy_loss": [COMPTON_PHOTON_LOSS],
    "get_process_compton_photon_energy_loss": [COMPTON_PHOTON_LOSS_GETTER],
    "get_neutrinos_photopion": [NU_TAU],
    "get_neutrinos_proton_proton": [NU_TAU],
    "set_expansion_timescale": [EXPANSION, EXPANSION_DEFAULT],
    "get_expansion_timescale": [EXPANSION],
    "set_t_pion_escape": [PION_ESCAPE],
    "set_escape_fraction_pions": [PION_ESCAPE_FRACTION],
    "set_t_neutron_escape": [NEUTRON_ESCAPE],
    "set_escape_fraction_neutrons": [NEUTRON_ESCAPE_FRACTION],
    "get_photons_pi0_decay": [PI0_PHOTONS],
    "get_photons_pi0_decay_photopion": [PI0_PHOTONS_PHOTOPION],
    "get_photons_pi0_decay_proton_proton": [PI0_PHOTONS_PROTON_PROTON],
    "get_t_photon_emission_from_pi0": [PI0_INJECTION],
    "clear_particle_densities": [CLEAR_DENSITIES],
}

I = "typing.SupportsInt | typing.SupportsIndex"
NU_GETTER = re.compile(
    r"get_((?:electron|muon|tau)_(?:anti_)?)?neutrinos(_\w+)?$"
)
OSCILLATED = ", *, oscillated: bool = False"
OSCILLATED_FLAVOR = (
    "\n\nWith `oscillated=True`, the array holds this flavor after neutrino"
    " oscillations. The option mixes the three\nflavors that the getters of"
    " this name give (with `electron`, `muon` and `tau`). The probabilities"
    " are those of\n`get_neutrino_oscillation_probabilities`: oscillations in"
    " vacuum, averaged over the distance and the energy,\nas for any source"
    " beyond the Solar System. A flavor that these particles do not make"
    " counts as zero.\nThe three flavors add up to the same total as before"
    " the mixing. The densities stay those in the source:\nthe option applies"
    " no distance, redshift or Doppler factor."
    " Default: False (the flavor as the source makes it).\n"
)
OSCILLATED_ALL = (
    "\n\nThe keyword `oscillated` (True or False, default: False) is that of"
    " the getters of one flavor. It\nchanges nothing here: neutrino"
    " oscillations keep the sum of the three flavors.\n"
)
funcs = []
regs = []
for name, doc in api:
    for old, new in CORRECTIONS.get(name, []):
        assert doc.count(old) == 1, name
        doc = doc.replace(old, new)
    if name in BOOL_RET_OVERRIDE:
        doc = doc.replace(
            f"{name}(self: {MODULE}.AM3) -> float",
            f"{name}(self: {MODULE}.AM3) -> bool",
            1,
        )
    nu = NU_GETTER.match(name)
    if nu:
        if OSCILLATED not in doc.split("\n")[0]:
            # Only the signatures of AM3's getters lack the keyword.
            doc = doc.replace(") -> ", OSCILLATED + ") -> ", 1)
        doc = doc.rstrip("\n") + (
            OSCILLATED_FLAVOR if nu.group(1) else OSCILLATED_ALL
        )
    first = doc.strip().split("\n")[0]
    if first.endswith("-> bool") or "arg0: bool" in first:
        doc = bool_doc(doc)
    if "Overloaded function" in doc or first.startswith(name + "(*args"):
        # This pybind11 overload set holds two identical definitions, so the
        # script takes the first signature.
        m = re.search(
            r"1\. " + name + r"\(self: " + re.escape(MODULE) + r"\.AM3([^\n]*)",
            doc,
        )
        sig = "(" + m.group(1)
    else:
        sig = re.sub(r"^\w+\(self: " + re.escape(MODULE) + r"\.AM3", "(", first)
    args_part, ret = sig.replace(OSCILLATED, "").rsplit(" -> ", 1)
    args = [
        a.strip()
        for a in args_part.strip("()").lstrip(",").split(", arg")
        if a.strip()
    ]
    types = [a.split(": ", 1)[1] for a in args]
    pnames = [f"a{k}" for k in range(len(types))]
    conv = []
    for p, t in zip(pnames, types):
        if t == "bool":
            conv.append(f'_to_bool({p}, "{name}")')
        elif t == F:
            conv.append(f'_to_f64({p}, "{name}")')
        elif t == I:
            conv.append(f'_to_int({p}, "{name}")')
        elif "ArrayLike" in t:
            conv.append(f"_to_vec({p})")
        else:
            raise SystemExit(f"unknown arg type {t} in {name}")
    if nu and nu.group(1):
        conv.append(f'_oscillated(kwargs, "{name}")')
    call = f"self_[].{name}(" + ", ".join(conv) + ")"
    if ret == "None":
        body = f"    {call}\n    return PythonObject(None)"
    elif ret in ("bool", "float", "int"):
        body = f"    return PythonObject({call})"
    elif ret.startswith("numpy.typing.NDArray"):
        body = f"    return _to_numpy({call})"
    elif ret.startswith("tuple["):
        body = (
            f"    var t = {call}\n    return Python.tuple(t[0], t[1], "
            "t[2], t[3], t[4], t[5], t[6], t[7])"
        )
    elif ret == "list[float]":
        body = f"    return _to_pylist_f({call})"
    elif ret == "list[str]":
        body = f"    return _to_pylist_s({call})"
    else:
        raise SystemExit(f"unknown ret {ret} in {name}")
    params = "".join(f", {p}: PythonObject" for p in pnames)
    if nu:
        params += ", var **kwargs: PythonObject"
        if not nu.group(1):
            # The binding checks the keyword. It returns the sum of the flavors,
            # which oscillations keep.
            body = f'    _ = _oscillated(kwargs, "{name}")\n' + body
    funcs.append(
        f"def _b_{name}(self_: Pointer[AM3, MutUnsafeAnyOrigin]{params}) "
        f"raises -> PythonObject:\n{body}\n"
    )
    regs.append(
        f'        _ = t.def_method[_b_{name}]("{name}", '
        f"docstring={mojo_str(doc)})"
    )

head = '''"""Generated by tools/gen_bindings.py. Do not edit it by hand."""

INPUTS_LINE

from std.collections.dict import StringDict
from std.os import getenv, setenv, unsetenv, abort
from std.python import Python, PythonObject
from std.python.bindings import PythonModuleBuilder
from std.python.numpy import copy_to_numpy_array
from std.runtime import initialize_runtime
from am3_mojo.api.am3class import AM3
from am3_mojo.utils.buffers import Vec
from am3_mojo.utils.parallel import note_runtime_start

def _to_bool(o: PythonObject, name: StaticString) raises -> Bool:
    var b = Python.import_module("builtins")
    if Bool(py=b.isinstance(o, b.bool)):
        return Bool(py=o)
    raise Error(String(name, "(): expected True or False, got ", \
String(b.repr(o))))

def _oscillated(
    kwargs: StringDict[PythonObject], name: StaticString
) raises -> Bool:
    var value = False
    for e in kwargs.items():
        if e.key != "oscillated":
            raise Error(
                String(name, "(): unexpected keyword argument '", e.key, "'")
            )
        value = _to_bool(e.value, name)
    return value

# Mojo's runtime sets these at the C level when its Python interop
# initializes during import. Child processes see them, but os.environ does
# not. If they stay in place, PYTHONEXECUTABLE=/usr/bin/python3 makes every
# Python subprocess started after the import (subprocess with sys.executable,
# multiprocessing workers) run outside the virtual environment.
# PyInit_am3_mojo restores the previous values.
comptime _N_ENV = 3
comptime _UNSET = "\\x01<unset>"

def _env_key(i: Int) -> String:
    if i == 0:
        return "PYTHONEXECUTABLE"
    elif i == 1:
        return "PYTHONPATH"
    return "MOJO_PYTHON_LIBRARY"

def _save_env() -> List[String]:
    var saved = List[String]()
    for i in range(_N_ENV):
        saved.append(getenv(_env_key(i), _UNSET))
    return saved^

def _restore_env(saved: List[String]):
    for i in range(_N_ENV):
        if saved[i] == _UNSET:
            _ = unsetenv(_env_key(i))
        else:
            _ = setenv(_env_key(i), saved[i], True)

# The threads of Mojo's runtime spin for a while after each task before they
# sleep. The pool of am3_mojo.utils.parallel keeps its own workers spinning
# between the sections of a step and ends their tasks when the sections stop.
# After that, the runtime's spin only takes CPU time while the process does
# other work between the steps. It does not make a step faster. The runtime
# reads this variable when it starts. If the user did not set it,
# PyInit_am3_mojo sets it to 0 while the runtime starts.
comptime _BUSY_WAIT = "MODULAR_THREAD_BUSY_WAIT_US"

# An array of Python objects can hold itself, so the unwrapping of 0-d arrays
# stops after this many levels.
comptime _NESTING = 64

def _check_real(o: PythonObject, name: StaticString) raises -> PythonObject:
    """Only real numbers pass, as in an array (_to_vec). Python and numpy
    convert True to 1. That picks, for example, pp pion model 1 or a field of
    1 G without a word. numpy keeps the real part of a complex number with
    only a warning. The float() of a 0-d array of strings or bytes parses
    them. So only numpy's kinds of real numbers pass. The test reads the kind,
    not isinstance, because numpy scalars and 0-d arrays are no instances of
    bool, complex or str. A 0-d array counts as its item, also when that item
    is another 0-d array, so that it raises as its item does. A subclass of
    numpy's array raises: the item of a masked value is the number under its
    mask. A Python object that numpy cannot type, such as a Fraction or a
    Decimal, goes to the conversion, which takes only numbers."""
    var b = Python.import_module("builtins")
    var np = Python.import_module("numpy")
    var op = Python.import_module("operator")
    var x = o
    for _ in range(_NESTING):
        if not Bool(py=op.is_(b.type(x), np.ndarray)) or Int(py=x.ndim) != 0:
            break
        x = x.item()
    var a = np.asarray(x)
    var kind = String(a.dtype.kind)
    if kind == "c":
        raise Error(String(name, "(): expected a real number, got ", \
String(b.repr(x))))
    if Bool(py=b.isinstance(x, np.ndarray)) or Int(py=a.ndim) != 0 or (
        kind != "f" and kind != "i" and kind != "u" and kind != "O"
    ):
        raise Error(String(name, "(): expected a number, got ", \
String(b.repr(x))))
    return x

def _to_f64(o: PythonObject, name: StaticString) raises -> Float64:
    return Float64(py=_check_real(o, name))

def _to_int(o: PythonObject, name: StaticString) raises -> Int:
    # AM3's pybind11 module takes integers only, so floats and strings raise.
    var x = _check_real(o, name)
    return Int(py=Python.import_module("operator").index(x))

def _booleans_among_numbers(o: PythonObject) raises -> Bool:
    """numpy converts a list that mixes booleans with numbers to an array of
    numbers, True to 1. So the kind of the array does not show the booleans."""
    var b = Python.import_module("builtins")
    var np = Python.import_module("numpy")
    var types = b.set(b.map(b.type, o))
    if Bool(py=types.__contains__(b.bool)) or Bool(
        py=types.__contains__(np.bool_)
    ):
        return True
    if Bool(py=types.__contains__(np.ndarray)):
        for x in o:
            if Bool(py=b.isinstance(x, np.ndarray)) and String(
                x.dtype.kind
            ) == "b":
                return True
    return False

def _objects_to_vec(a: PythonObject) raises -> Vec:
    """numpy keeps a list as Python objects if one of its numbers is an
    integer beyond 64 bits, a Fraction or a Decimal. Its values are then
    numbers if the setters of numbers take them (_check_real), and they
    convert as there."""
    var b = Python.import_module("builtins")
    var v = Vec(length=Int(py=a.size), fill=0.0)
    var i = 0
    for x in a:
        var y: PythonObject
        try:
            y = _check_real(x, "_to_vec")
        except:
            raise Error(String("array element ", i, " is ", \
String(b.repr(x)), ", not a real number"))
        v[i] = Float64(py=y)
        i += 1
    return v^

def _to_vec(o: PythonObject) raises -> Vec:
    var b = Python.import_module("builtins")
    var np = Python.import_module("numpy")
    # This is the one conversion of a list, because np.ndim converts a list
    # too.
    var a0 = np.asarray(o)
    # ascontiguousarray makes scalars 1-d, so the test reads a0.
    if Int(py=a0.ndim) != 1:
        raise Error("Number of dimensions must be one and/ or array size \
is wrong")
    # A subclass of numpy's array raises, as for the setters of numbers,
    # because the data of a masked array hold numbers under its mask.
    var is_array = Bool(py=b.isinstance(o, np.ndarray))
    if is_array and not Bool(
        py=Python.import_module("operator").is_(b.type(o), np.ndarray)
    ):
        raise Error(String("expected an array of real numbers, got a ", \
String(b.type(o).__name__)))
    var kind = String(a0.dtype.kind)
    if kind == "O" and not is_array:
        return _objects_to_vec(a0)
    # Only real numbers pass, as for the setters of numbers. The conversion
    # drops the imaginary part of a complex number.
    if kind != "f" and kind != "i" and kind != "u":
        raise Error(String("expected an array of real numbers, got one of ", \
String(a0.dtype)))
    if not is_array and _booleans_among_numbers(o):
        raise Error("expected an array of real numbers, got booleans among \
numbers")
    var arr = np.ascontiguousarray(a0, dtype=np.float64)
    var n = Int(py=arr.size)
    var v = Vec(length=n, fill=0.0)
    if n > 0:
        var src = arr.ctypes.data.unsafe_get_as_pointer[DType.float64]()
        for i in range(n):
            v[i] = src[unsafe_offset=i]
    # The numpy array must outlive the reads through its pointer.
    _ = arr
    return v^

def _to_numpy(v: Vec) raises -> PythonObject:
    return copy_to_numpy_array(Span(v))

def _to_pylist_f(v: Vec) raises -> PythonObject:
    var l = Python.list()
    for i in range(len(v)):
        l.append(PythonObject(v[i]))
    return l

# Without this guard, AM3.__init__ on an object that holds an AM3 already
# writes a new AM3 over it. It does not free the kernels and arrays of the old
# one (100 MB a call), and it resets the state without a message. A method of
# an object that __init__ has not run on yet raises. `probe` is such a method.
# The guard takes the name and module of the method that it replaces. So help()
# and the message of a call with arguments name AM3.__init__, not
# once.<locals>.__init__.
comptime _INIT_ONCE = """
def once(init, probe):
    def __init__(self):
        "Create one zone with the default settings. It takes no arguments."
        try:
            probe(self)
        except Exception:
            fresh = True
        else:
            fresh = False
        if not fresh:
            raise Exception(
                "AM3.__init__() on an object that is initialized already:"
                " create a new AM3 instead"
            )
        init(self)
    __init__.__qualname__ = "AM3.__init__"
    __init__.__module__ = "am3_mojo"
    return __init__
"""

def _to_pylist_s(v: List[String]) raises -> PythonObject:
    var l = Python.list()
    for i in range(len(v)):
        l.append(PythonObject(v[i]))
    return l

'''
tail = """
@export
def PyInit_am3_mojo() abi("C") -> PythonObject:
    var env = _save_env()
    # Without this variable, Mojo's runtime runs the first python3 on the PATH
    # to find a Python library, and a PATH without one (a Linux that has no
    # Python of its own) stops the process. am3_mojo needs no library: the
    # Python that imports it has all the functions.
    _ = setenv("MOJO_PYTHON_LIBRARY", "", False)
    var spin = getenv(_BUSY_WAIT, _UNSET)
    if spin == _UNSET:
        _ = setenv(_BUSY_WAIT, "0", True)
    initialize_runtime()
    # (a process forked after this has none of the runtime's threads: its
    #  parallel sections run serially, src/am3_mojo/utils/parallel.mojo)
    note_runtime_start()
    if spin == _UNSET:
        _ = unsetenv(_BUSY_WAIT)
    try:
        var m = PythonModuleBuilder("am3_mojo")
        ref t = m.add_type[AM3]("am3_mojo.AM3")
        _ = t.def_init_defaultable[AM3]()
%s
        var mod = m.finalize()
        # The type is registered as "am3_mojo.AM3" so that its __module__ is
        # "am3_mojo".
        var cls = mod.__getattr__("am3_mojo.AM3")
        mod.__setattr__("AM3", cls)
        cls.__setattr__(
            "__doc__",
            PythonObject(
                "One zone of a lepto-hadronic source. Choose the processes and"
                " the energy grid, call init_kernels(), set the parameters, then"
                " advance it with evolve_step()."
            ),
        )
        var builtins = Python.import_module("builtins")
        var ns = Python.dict()
        _ = builtins.exec(PythonObject(_INIT_ONCE), ns)
        cls.__setattr__(
            "__init__",
            ns["once"](
                cls.__getattr__("__init__"),
                cls.__getattr__("get_verbosity_level"),
            ),
        )
        _ = builtins.delattr(mod, "am3_mojo.AM3")
        mod.__setattr__(
            "__doc__",
            PythonObject(
                "The particles and the radiation of a lepto-hadronic source"
                " over time. The class AM3 holds one zone of the source."
            ),
        )
        mod.__setattr__("__version__", PythonObject("%s"))
        mod.__setattr__("AM3_API_VERSION", PythonObject("%s"))
        _restore_env(env)
        return mod
    except e:
        abort(String("error creating Python Mojo module:", e))
""" % ("\n".join(regs), VERSION, API_VERSION)
head = head.replace("INPUTS_LINE", INPUTS_LINE + inputs_digest())
# A run that fails must leave the module as it was. If the script writes in
# place and fails, an unformatted or cut module with the new digest passes
# --check from then on.
with tempfile.TemporaryDirectory(dir=os.path.dirname(OUT)) as tmp:
    new = os.path.join(tmp, os.path.basename(OUT))
    with open(new, "w", encoding="utf-8") as f:
        f.write(head + "\n".join(funcs) + tail)
    subprocess.run(
        [
            os.path.join(os.path.dirname(sys.executable), "mojo"),
            "format",
            "-q",
            new,
        ],
        check=True,
    )
    os.replace(new, OUT)
print(len(funcs), "bindings")
