"""This script runs the derivation checks of the named modules (default: every
module of verify.MODULES). The checks take about 1 min on an Apple M5.
Run from the repository root:
  .venv/bin/python tests/literature_checks/common/run.py [module ...]
For example, `run.py kaon_decays charm_decays` runs only the checks of
kaons/kaon_decays.py and charm/charm_decays.py.
"""

import re, sys, time

import verify

# The full stop of these words does not end a sentence ("eq. 6",
# "Hümmer et al.'s", "p. 324", "prop. to").
ABBREVIATIONS = {
    "eq",
    "eqs",
    "p",
    "pp",
    "fig",
    "figs",
    "al",
    "prop",
    "e.g",
    "i.e",
    "cf",
    "vs",
}


def first_sentence(doc):
    """A full stop after an abbreviation or in an ellipsis does not end the
    sentence. The dot of a spaced dot product, p_a . p_b, does not end it
    either."""
    text = " ".join(doc.split())
    for m in re.finditer(r"(\S+)\.(?=\s|$)", text):
        word = m.group(1).lstrip("(").lower()
        if word not in ABBREVIATIONS and not word.endswith(".."):
            return text[: m.end()]
    return text


def run(names):
    verify.load_modules(names)
    # A module that imports another module registers the checks of that module
    # first. The stable sort puts them back in the order of the modules.
    checks = sorted(
        (
            (entry_id, f)
            for entry_id, f in verify.CHECKS.items()
            if f.__module__ in names
        ),
        key=lambda c: verify.MODULES.index(c[1].__module__),
    )
    failed = 0
    for entry_id, f in checks:
        t0 = time.time()
        results = f()
        print(
            f"{entry_id}: {first_sentence(f.__doc__)} "
            f"({time.time() - t0:.1f} s)"
        )
        for r in results:
            print(f"  {'ok  ' if r.ok else 'FAIL'} {r.what}: {r.detail}")
            failed += not r.ok
    print(f"\n{len(checks)} checks, {failed} failed results")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    run(sys.argv[1:] or verify.MODULES)
