"""Implementations (each imported in its own process):
mojo        am3_mojo, built by `make build` into build/ (or AM3_MOJO_BUILD,
            for example build-asserts/ for `make test-asserts`)
mojo-am3    the same module with the added processes switched off
            (EXTENSION_SWITCHES): AM3's physics, for every comparison with the
            C++ code
cpp         the original C++ AM3, built by `make reference`
cpp-fixed   the original with am3_mojo's fixes of AM3 bugs and its PDG 2026
            constants (tests/reference/am3_fixes.patch), also built by
            `make reference`: the like-for-like reference
"""

import filecmp, hashlib, importlib, os, sys, sysconfig

ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
TESTS = os.path.join(ROOT, "tests")
SUPPORT = os.path.join(TESTS, "support")
# The folders of the derivation modules are the same as verify.FOLDERS of
# tests/literature_checks/common/verify.py.
DERIVATIONS = [
    os.path.join(TESTS, "literature_checks", f)
    for f in (
        "common",
        "slow_compton",
        "annihilation",
        "triplet",
        "magnetic_pairs",
        "double_pairs",
        "gamma_gamma",
        "gamma_gamma_hadrons",
        "target_gas",
        "gas_annihilation",
        "pp_low_energy",
        "pion_dalitz",
        "pp_neutrons",
        "neutron_decay",
        "kaons",
        "eta",
        "hyperons",
        "charm",
        "bottom",
        "neutrino_oscillation",
    )
]
REFERENCE_WORK = os.environ.get(
    "AM3_REFERENCE_DIR", os.path.join(TESTS, "reference", "work")
)
# Another C++ build (AM3_REFERENCE_DIR) is a variant too, because the published
# tables and figures come from the default one.
OTHER_REFERENCE = os.path.realpath(REFERENCE_WORK) != os.path.realpath(
    os.path.join(TESTS, "reference", "work")
)

MOJO_BUILD = os.path.join(ROOT, os.environ.get("AM3_MOJO_BUILD", "build"))
# A variant module (AM3_MOJO_BUILD) needs its own sources in AM3_MOJO_SRC for
# the harness-based tests to test it.
MOJO_SRC = os.path.join(ROOT, os.environ.get("AM3_MOJO_SRC", "src"))
# A build in another folder than build/ caches its raw outputs apart from those
# that the figures read (results/runs-build-asserts/, ...).
CACHE_SUFFIX = (
    ""
    if os.path.realpath(MOJO_BUILD)
    == os.path.realpath(os.path.join(ROOT, "build"))
    else "-" + os.path.basename(os.path.normpath(MOJO_BUILD))
)
# Another C++ build (AM3_REFERENCE_DIR) caches the outputs of the C++ apart as
# well (results/runs-reference-<hash>/, ...). The name has a hash of its folder,
# because two such folders can have one name.
REFERENCE_SUFFIX = (
    "-reference-"
    + hashlib.sha256(os.path.realpath(REFERENCE_WORK).encode()).hexdigest()[:8]
    if OTHER_REFERENCE
    else ""
)
MOJO_ASSERT = os.environ.get("AM3_MOJO_ASSERT", "none")

IMPLEMENTATIONS = {
    "mojo": (MOJO_BUILD, "am3_mojo"),
    "mojo-am3": (MOJO_BUILD, "am3_mojo"),
    "cpp": (
        os.path.join(REFERENCE_WORK, "build", "serial", "libpython"),
        "am3",
    ),
    "cpp-fixed": (
        os.path.join(REFERENCE_WORK, "build", "fixed", "libpython"),
        "am3",
    ),
}
LABELS = {
    "mojo": "am3_mojo",
    "mojo-am3": "am3_mojo (AM3 processes only)",
    "cpp": "C++ AM3",
    "cpp-fixed": "C++ AM3 (with the fixes of am3_fixes.patch)",
}

# This is the one order of the switches of the added processes. The code, the
# printed tables, the tests and the pages use it (tests/unit/test_structure.py
# checks it). The order goes from the light particles to the heavy ones:
#   1. the e+-
#   2. the photons, first in the magnetic field, then in collisions with each
#      other, by the mass of the products
#   3. the target gas, for the e+- and then for the photons
#   4. the hadrons that AM3 has, by mass: the pi0, then the neutron
#   5. the new hadrons, by mass: kaons, eta, hyperons, charm, bottom
# A particle's production comes before its decay. Neutrino oscillation, which
# has no switch, acts after the source and comes last. A new process takes its
# place in this list first.
EXTENSION_SWITCHES = [
    "set_process_slow_electron_compton",
    "set_process_pair_annihilation",
    "set_process_triplet_pair_production",
    "set_process_magnetic_pair_production",
    "set_process_double_pair_production",
    "set_process_muon_pair_production",
    "set_process_pion_pair_production",
    "set_process_neutral_pion_pair_production",
    "set_process_gamma_gamma_hadrons",
    "set_process_bremsstrahlung",
    "set_process_coulomb_losses",
    "set_process_gas_annihilation",
    "set_process_gas_compton",
    "set_process_gas_pair_production",
    "set_process_pp_low_energy",
    "set_process_pion_dalitz_decay",
    "set_process_pp_neutrons",
    "set_process_neutron_decay",
    "set_process_kaons",
    "set_process_eta",
    "set_process_hyperons",
    "set_process_charm",
    "set_process_bottom",
]


def _module_files(impl):
    """The module files are untagged (`am3_mojo.so`, as Mojo builds it) or
    tagged for this Python. An example of a tagged file is
    `am3.cpython-314-darwin.so`, as pybind11 builds the C++ reference."""
    path, name = IMPLEMENTATIONS[impl]
    if not os.path.isdir(path):
        return []
    names = {name + ".so", name + sysconfig.get_config_var("EXT_SUFFIX")}
    return [os.path.join(path, f) for f in os.listdir(path) if f in names]


def available(impl):
    return bool(_module_files(impl))


def built_from_another_patch():
    """tests/reference/setup_reference.sh keeps the patch that it applied as
    work/src-fixed/.patch."""
    applied = os.path.join(REFERENCE_WORK, "src-fixed", ".patch")
    patch = os.path.join(TESTS, "reference", "am3_fixes.patch")
    return os.path.isfile(applied) and not filecmp.cmp(
        patch, applied, shallow=False
    )


def module_fingerprint(impl):
    """Two builds can have directories of one name, and a copy can put a module
    back with its old time. Path, size and modification time together still
    tell them apart."""
    return "\n".join(
        f"{os.path.realpath(f)} {os.path.getsize(f)} {os.stat(f).st_mtime_ns}"
        for f in sorted(_module_files(impl))
    )


def load(impl):
    """A process must load only one implementation."""
    path, name = IMPLEMENTATIONS[impl]
    if not available(impl):
        raise RuntimeError(
            f"{LABELS[impl]} is not built for this Python "
            f"({path}); see README.md"
        )
    sys.path.insert(0, path)
    return importlib.import_module(name)


def new_am3(impl):
    obj = load(impl).AM3()
    if impl == "mojo-am3":
        for setter in EXTENSION_SWITCHES:
            getattr(obj, setter)(False)
    return obj


def load_derivation(name):
    """The importing script's own directory stays first on sys.path."""
    for path in reversed(DERIVATIONS):
        if path not in sys.path:
            sys.path.insert(1, path)
    return importlib.import_module(name)


def published_dir(*parts):
    """The default builds (build/ and tests/reference/work/) write the
    published tables and figures. A variant (AM3_MOJO_BUILD or
    AM3_REFERENCE_DIR) stops instead of replacing them."""
    for var, other in (
        ("AM3_MOJO_BUILD", CACHE_SUFFIX),
        ("AM3_REFERENCE_DIR", OTHER_REFERENCE),
    ):
        if other:
            raise SystemExit(
                f"{var}={os.environ[var]}: results/"
                f"{'/'.join(parts)} holds the default builds' results"
            )
    return results_dir(*parts)


def results_dir(*parts):
    d = os.path.join(ROOT, "results", *parts)
    os.makedirs(d, exist_ok=True)
    return d
