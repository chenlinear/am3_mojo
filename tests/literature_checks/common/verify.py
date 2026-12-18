"""The derivation checks use two equivalence tests: exact (sympy) and numeric
(mpmath, at sample points).
"""

import functools, importlib, random, re, sys
from dataclasses import dataclass, field
from pathlib import Path

import mpmath as mp
import sympy as sp

import latex

# run.py and inventory.py print the modules in this order.
MODULES = [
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
    "kaon_production",
    "kaon_decays",
    "eta_production",
    "hyperon_production",
    "charm_production",
    "charm_decays",
    "bottom",
    "neutrino_oscillation",
]
# tests/support/paths.py lists these folders too.
FOLDERS = ("common",) + latex.PROCESSES
CHECKS = {}


def load_modules(names=MODULES):
    """The import registers the modules' checks in CHECKS."""
    unknown = [n for n in names if n not in MODULES]
    if unknown:
        sys.exit(
            f"no derivation module {', '.join(unknown)}; the modules: "
            f"{' '.join(MODULES)}"
        )
    base = Path(__file__).resolve().parents[1]
    for folder in reversed(FOLDERS):
        if str(base / folder) not in sys.path:
            sys.path.insert(1, str(base / folder))
    return [importlib.import_module(n) for n in names]


def derivation(entry_id):
    def register(f):
        if entry_id in CHECKS:
            raise ValueError(f"two derivation checks for {entry_id}")
        CHECKS[entry_id] = f
        return f

    return register


@dataclass
class Result:
    what: str
    ok: bool
    detail: str


@dataclass
class Entry:
    """Constraints on the fields:
    pin       must occur exactly once in its page
    relation  must be one of inventory.RELATIONS
    file      must be a key of latex.FILES
    also      inventory.py sets it from the ALSO of the module"""

    id: str
    pin: str
    relation: str
    source: str
    paper: str = ""
    note: str = ""
    file: str = field(kw_only=True)
    also: tuple = ()


SVENSSON = "scan ApJ-258-321_Svensson-1982.pdf"
PDG_N = "PDF PDG-2026_listing_n.pdf"
PDG = "PDF PDG-2026_listing_K-plus-minus.pdf, _K-zero-L.pdf"
PDG_C = (
    "PDF PDG-2026_listing_D-plus-minus.pdf, _D-zero.pdf, "
    "_Ds-plus-minus.pdf, _lambdac-plus.pdf"
)
RB = "PostScript RMP-67-893_Richman-Burchat-1995_UCSB-HEP-95-08.ps"


def zero_numerator(expr):
    """If the numerator is 0, expr is identically zero.

    For roots and logarithms of Lorentz factors, first substitute a rational
    parametrization that makes the roots perfect squares. For example, use
    gamma = (v^2 + v^-2)/2 (then p = (v^2 - v^-2)/2 and ln(gamma + p) = 2 ln v)
    with v = 1 + w, where w is a positive symbol. sympy then knows that every
    factor that it takes out of a root is positive."""

    def root(p):
        return sp.powdenest(sp.sqrt(sp.factor(p.base)), force=True) ** (
            2 * p.exp
        )

    e = expr.replace(
        lambda a: isinstance(a, sp.acosh),
        lambda a: sp.log(a.args[0] + sp.sqrt(a.args[0] ** 2 - 1)),
    )
    e = e.replace(
        lambda a: isinstance(a, sp.asinh),
        lambda a: sp.log(a.args[0] + sp.sqrt(a.args[0] ** 2 + 1)),
    )
    e = e.replace(
        lambda a: isinstance(a, sp.atanh),
        lambda a: sp.log((1 + a.args[0]) / (1 - a.args[0])) / 2,
    )
    for _ in range(3):
        e = e.replace(
            lambda p: p.is_Pow and p.exp.is_Rational and p.exp.q == 2, root
        )
    e = e.replace(
        lambda a: isinstance(a, sp.log),
        lambda a: sp.expand_log(sp.log(sp.factor(a.args[0])), force=True),
    )
    logs = sorted(e.atoms(sp.log), key=str)
    e = e.xreplace({lg: sp.Symbol(f"_log{i}") for i, lg in enumerate(logs)})
    return sp.expand(sp.numer(sp.together(e)))


def exact(what, difference):
    n = zero_numerator(difference)
    return Result(
        what,
        n == 0,
        "exact: 0" if n == 0 else f"exact: not zero ({str(n)[:100]})",
    )


def exact_fails(what, difference):
    """The difference must NOT be zero, because the form that a source prints
    is wrong."""
    n = zero_numerator(difference)
    return Result(
        what,
        n != 0,
        "exact: not zero, as it must be"
        if n != 0
        else "exact: 0, but must differ",
    )


def absent(what, name, folder=None):
    """The folder of the source `name` (default latex.PAPERS, knowledge/papers/)
    is git-ignored. Without the folder, the Result is "not re-checked" (it
    passes). With the folder, a missing file is a failure (someone renamed or
    deleted the file, or never copied it)."""
    folder = latex.PAPERS if folder is None else folder
    where = folder.relative_to(latex.ROOT)
    if not folder.is_dir():
        return Result(what, True, f"not re-checked: no {where}/")
    return Result(what, False, f"{name} is not in {where}/")


def in_source(what, name, *snippets):
    # This guard catches, for example, a pin that the caller passed for the
    # source. The search never finds such a name.
    if not re.fullmatch(r"[\w.+-]+", name):
        return Result(what, False, f"not a file name: {name}")
    found = latex.in_paper(name, *snippets)
    if found is None:
        return absent(what, name)
    return Result(
        what,
        found,
        f"in the TeX source {name}" if found else f"not found in {name}",
    )


def in_pdf(what, name, page, *snippets, first=1):
    import pdf

    try:
        lost = pdf.missing(name, page, *snippets, first=first)
    except IndexError as error:
        return Result(what, False, str(error))
    if lost is None:
        return absent(what, name)
    return Result(
        what,
        not lost,
        f"p. {page} of {name}"
        if not lost
        else f"not on p. {page} of {name}: {' | '.join(lost)[:200]}",
    )


def _flat_page(what, name, page, first):
    import pdf

    try:
        text = pdf.page_text(name, page, first)
    except IndexError as error:
        return None, Result(what, False, str(error))
    if text is None:
        return None, absent(what, name)
    return pdf.flat(text), None


def in_pdf_order(what, name, page, *pieces, first=1, gap=60):
    """The text of a scan garbles the fraction bars, the roots and the integral
    signs of an equation. So a check can often read only the words before an
    equation, its polynomials and its number."""
    import pdf

    text, failed = _flat_page(what, name, page, first)
    if failed:
        return failed
    found = re.search(
        f".{{0,{gap}}}".join(re.escape(pdf.flat(p)) for p in pieces), text
    )
    return Result(
        what,
        bool(found),
        f"p. {page} of {name}"
        if found
        else f"not in this order on p. {page} of {name}: "
        + " ... ".join(pieces)[:200],
    )


def in_pdf_pattern(what, name, page, pattern, first=1):
    """A pattern serves where the PDF prints something between the parts of a
    row that the transcription does not hold."""
    text, failed = _flat_page(what, name, page, first)
    if failed:
        return failed
    found = re.search(pattern, text)
    return Result(
        what,
        found is not None,
        f"p. {page} of {name}"
        if found
        else f"not on p. {page} of {name}: {pattern[:160]}",
    )


def split_number(text):
    s = text.strip().strip("$").strip()
    m = re.fullmatch(
        r"([-+]?[\d.]+)(?:\s*\\times\s*10\^\{?(-?\d+)\}?|[eE]([-+]?\d+))?", s
    )
    if m is None:
        raise ValueError(f"not a number: {text}")
    return m.group(1), int(m.group(2) or m.group(3) or 0)


def rounds_to(value, text):
    mantissa, power = split_number(text)
    decimals = len(mantissa.split(".")[1]) if "." in mantissa else 0
    scale = sp.Integer(10) ** power
    return bool(
        abs(sp.Rational(sp.sympify(value)) - sp.Rational(mantissa) * scale)
        <= sp.Rational(1, 2) * sp.Integer(10) ** -decimals * scale
    )


def max_rel(f, g, points, dps=50):
    """If either side is not finite at a point, the result is infinite. Without
    that rule, max() drops a NaN ratio."""
    worst = mp.mpf(0)
    with mp.workdps(dps):
        for args in points:
            a, b = f(*args), g(*args)
            if not (mp.isfinite(a) and mp.isfinite(b)):
                return mp.inf
            scale = max(abs(a), abs(b), mp.mpf(10) ** (-dps))
            worst = max(worst, abs(a - b) / scale)
    return worst


def worst_of(values):
    """If a deviation is NaN, the result is infinite. If the other argument is
    NaN, max() keeps its first argument. With max(), a running maximum drops a
    NaN deviation, and its check passes."""
    worst = None
    for v in values:
        # A SymPy NaN equals itself.
        if v != v or v is sp.nan:
            return mp.inf if isinstance(v, mp.mpf) else float("inf")
        worst = v if worst is None or v > worst else worst
    if worst is None:
        raise ValueError("worst_of() of no deviations")
    return worst


def numeric(what, f, g, points, dps=50, tol=None):
    tol = mp.mpf(10) ** (10 - dps) if tol is None else tol
    worst = max_rel(f, g, points, dps)
    return Result(
        what,
        worst <= tol,
        f"numeric: max rel. difference {mp.nstr(worst, 3)} at "
        f"{len(points)} points, {dps} digits",
    )


def mdot(a, b):
    return a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3]


@functools.cache
def dirac():
    I2, Z2 = sp.eye(2), sp.zeros(2)
    pauli = [
        sp.Matrix([[0, 1], [1, 0]]),
        sp.Matrix([[0, -sp.I], [sp.I, 0]]),
        sp.Matrix([[1, 0], [0, -1]]),
    ]
    gam = [sp.Matrix(sp.BlockMatrix([[I2, Z2], [Z2, -I2]]))] + [
        sp.Matrix(sp.BlockMatrix([[Z2, s_], [-s_, Z2]])) for s_ in pauli
    ]
    return gam, sp.I * gam[0] * gam[1] * gam[2] * gam[3], sp.eye(4)


def slash(a):
    gam = dirac()[0]
    return a[0] * gam[0] - a[1] * gam[1] - a[2] * gam[2] - a[3] * gam[3]


def log_uniform(rng, lo, hi):
    return mp.mpf(lo) * (mp.mpf(hi) / lo) ** mp.mpf(rng.random())


def rng(seed=1):
    return random.Random(seed)
