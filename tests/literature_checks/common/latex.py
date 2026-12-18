"""The checks read their README side from the file, so an edited equation goes
through its check again. The checks assert verbatim what the parser cannot
read (evaluation brackets, limits, min).

In `to_sympy`, a function that is neither elementary nor in `funcs` is an
error (`\\gamma(x)` is the gamma function). `normalise` first rewrites
`\\ln^2 2k`, which is ln(k)^22 to sympy. Unless `funcs` names it, a symbol
before parentheses (`k(S - k)`, a call to sympy) is a product. `\\log` is the
natural logarithm, as parse_latex reads it (the check of the fit of Koers et
al. substitutes the log10 of the README).

The folder knowledge/papers/ is git-ignored. Without the tarball of a paper,
`in_paper` returns None. The module that uses a source without TeX (a scan, a
book) transcribes it in the notation of the paper, with page and equation
numbers.
"""

import csv, gzip, importlib, io, re, sys, tarfile, warnings
from functools import lru_cache
from pathlib import Path

import sympy as sp
from sympy.core.function import AppliedUndef
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_application,
    implicit_multiplication,
    parse_expr,
    standard_transformations,
)

warnings.filterwarnings("ignore", message=".*antlr4.*")
from sympy.parsing.latex import parse_latex

ROOT = Path(__file__).resolve().parents[3]
PROCESSES = (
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
FILES = {
    p: ROOT / "tests" / "literature_checks" / p / "README.md" for p in PROCESSES
}
PAPERS = ROOT / "knowledge" / "papers"
HEPDATA = ROOT / "knowledge" / "HEPData"
LEE = "arXiv-2010.15430v1.tar.gz"  # Lee, Lyubyakin & Stotsky
VURM = "arXiv-0807.2540v2.tar.gz"  # Vurm & Poutanen
HAYEN = "arXiv-1709.07530v2.tar.gz"  # Hayen et al.
HUEMMER = "arXiv-1002.1310v3.tar.gz"  # Hümmer et al.
KOERS = "arXiv-hep-ph0611219v1.tar.gz"  # Koers et al.
KELNER = "arXiv-astro-ph0606058v1.tar.gz"  # Kelner et al.
NA49 = "arXiv-1004.1889v1.tar.gz"  # Anticic et al. (NA49)
LIPARI = "arXiv-0704.0718v1.tar.gz"  # Lipari, Lusignoli & Meloni
ELEMENTARY = (
    sp.log,
    sp.exp,
    sp.sin,
    sp.cos,
    sp.tan,
    sp.asin,
    sp.acos,
    sp.atan,
    sp.sinh,
    sp.cosh,
    sp.tanh,
    sp.asinh,
    sp.acosh,
    sp.atanh,
)
PLACEHOLDER = "\\Omega_{%d}"
FUNCTION = "\\Phi_{%d}"

LINK = re.compile(r"\[([^\]]*)\]\([^)\s]*\)")


def text(file):
    """In Markdown, this function reduces links to their text, so that citation
    links do not break the pins. No link stands inside the mathematics."""
    path = FILES.get(file, file)
    t = path.read_text()
    return LINK.sub(r"\1", t) if path.suffix == ".md" else t


def line(pin, file):
    t = text(file)
    n = t.count(pin)
    if n != 1:
        raise LookupError(f"{file}: found {n} times: {pin}")
    start = t.rfind("\n", 0, t.index(pin)) + 1
    end = t.find("\n", start)
    return t[start : end if end >= 0 else len(t)]


def display(pin, file):
    s = line(pin, file)
    t = text(file)
    i = t.index(pin)
    start, end = t.rfind("\n", 0, i) + 1, t.find("\n", i)
    above = t[: max(start - 1, 0)].rsplit("\n", 1)[-1] if start else ""
    below = t[end + 1 :].split("\n", 1)[0] if end >= 0 else ""
    if above.strip() != "$$" or below.strip() != "$$":
        raise ValueError(f"not a display equation: {s.strip()[:80]}")
    return s.strip()


def inline(math, file):
    line("$" + math + "$", file)
    return math


def table(head, file):
    t = text(file)
    block = t[t.index(line(head, file)) :].split("\n\n")[0].splitlines()[2:]
    return [
        [c.strip() for c in ln.strip().strip("|").split("|")] for ln in block
    ]


def after(prefix, file):
    return between(line(prefix, file), prefix, "$")


class page:
    def __init__(self, file):
        if file not in FILES:
            raise KeyError(f"no page {file}; the pages: {', '.join(FILES)}")
        self.file = file

    def __getattr__(self, name):
        return getattr(sys.modules[__name__], name)

    def text(self, file=None):
        return text(self.file if file is None else file)

    def line(self, pin, file=None):
        return line(pin, self.file if file is None else file)

    def inline(self, math, file=None):
        return inline(math, self.file if file is None else file)

    def display(self, pin, file=None):
        return display(pin, self.file if file is None else file)

    def table(self, head, file=None):
        return table(head, self.file if file is None else file)

    def after(self, prefix, file=None):
        return after(prefix, self.file if file is None else file)


def tex_source(name):
    path = PAPERS / name
    if not path.exists():
        return None
    try:
        with tarfile.open(path) as tar:
            return "\n".join(
                tar.extractfile(m).read().decode("latin-1")
                for m in tar.getmembers()
                if m.isfile() and m.name.endswith(".tex")
            )
    except tarfile.ReadError:  # The paper is one gzipped .tex file.
        return gzip.open(path).read().decode("latin-1")


def tar_member(name, member):
    path = PAPERS / name
    if not path.exists():
        return None
    with tarfile.open(path) as tar:
        return tar.extractfile(member).read().decode("latin-1")


def contains(text, *snippets):
    if text is None:
        return None
    flat = re.sub(r"\s+", "", text)
    return all(re.sub(r"\s+", "", s) in flat for s in snippets)


def in_paper(name, *snippets):
    return contains(tex_source(name), *snippets)


def measured(name):
    tests = str(ROOT / "tests")
    if tests not in sys.path:
        sys.path.insert(0, tests)
    return importlib.import_module("support.measured." + name)


@lru_cache(None)
def hepdata(ins):
    files = sorted(HEPDATA.glob(f"HEPData-{ins}-v*csv.tgz"))
    if not files:
        return None
    out = {}
    with tarfile.open(files[-1]) as tar:
        for member in tar.getmembers():
            if not member.name.endswith(".csv"):
                continue
            blocks, reaction, header = [], None, None
            for line in io.TextIOWrapper(
                tar.extractfile(member), encoding="utf-8"
            ):
                line = line.strip()
                if line.startswith("#: RE"):
                    reaction, header = line.split(",")[-1], None
                elif line and not line.startswith("#"):
                    values = next(csv.reader([line]))
                    if header is None:
                        header = values
                        blocks.append((reaction, header, []))
                    else:
                        blocks[-1][2].append(values)
                elif not line:
                    header = None
            out[member.name.rsplit("/", 1)[-1][:-4]] = blocks
    return out


def hepdata_yaml(ins, table):
    """This function is for the HEPData records on file as YAML only."""
    files = sorted(HEPDATA.glob(f"HEPData-{ins}-v*yaml.tgz"))
    if not files:
        return None
    with tarfile.open(files[-1]) as tar:
        (member,) = [
            m for m in tar.getmembers() if m.name.endswith(f"/{table}.yaml")
        ]
        values, _, bins = (
            tar.extractfile(member)
            .read()
            .decode()
            .partition("independent_variables:")
        )
    cells = re.findall(r"symerror: ([^}]+)\}\s+value: (\S+)", values)
    edges = re.findall(r"\{high: ([^,]+), low: ([^}]+)\}", bins)
    assert len(cells) == len(edges) > 0, (ins, table)
    return tuple((lo, hi, v, e) for (e, v), (hi, lo) in zip(cells, edges))


def _depths(tex):
    depth, out = 0, []
    for ch in tex:
        if ch in "})]":
            depth -= 1
        out.append(depth)
        if ch in "{([":
            depth += 1
    return out


def split_top(tex, sep):
    d, pieces, last, i = _depths(tex), [], 0, 0
    while True:
        i = tex.find(sep, i)
        if i < 0:
            break
        if d[i] == 0:
            pieces.append(tex[last:i])
            last = i + len(sep)
        i += len(sep)
    pieces.append(tex[last:])
    return pieces


def parts(tex):
    out = [tex]
    for sep in (r",\qquad", r",\quad", r"\qquad"):
        out = [q for p in out for q in split_top(p, sep)]
    return [p.strip().rstrip(".,").strip() for p in out if p.strip()]


def part(tex, start):
    found = [p for p in parts(tex) if p.startswith(start)]
    if len(found) != 1:
        raise LookupError(f"{len(found)} parts start with {start}")
    return found[0]


def sides(p):
    return [s.strip() for s in split_top(p, "=")]


def between(tex, left, right):
    i = tex.index(left) + len(left)
    return tex[i : tex.index(right, i)]


def instantiate(tex, sign):
    a, b = ("+", "-") if sign > 0 else ("-", "+")
    return tex.replace(r"\pm", a).replace(r"\mp", b)


def normalise(tex):
    tex = re.sub(
        r"\\(thinspace|thickspace|negthinspace|textstyle|displaystyle|[,;!])",
        " ",
        tex,
    )
    # In the physics package, \qty(...) is (...).
    tex = re.sub(r"\\qty\s*(?=[(\[])", "", tex)
    tex = re.sub(r"\\mathrm\{\\?log\}", r"\\ln", tex)
    tex = re.sub(r"\{([^{}]*)\\over([^{}]*)\}", r"\\frac{\1}{\2}", tex)
    tex = re.sub(r"\\(left|right|[Bb]igg?[lr]?)(?![A-Za-z])", "", tex)
    tex = tex.replace("\\ ", " ").replace(r"\qquad", " ").replace(r"\quad", " ")
    tex = re.sub(r"\\[td]frac", r"\\frac", tex)
    tex = re.sub(r"\\frac(\d)(\d)", r"\\frac{\1}{\2}", tex)
    tex = re.sub(r"\\sqrt\s*(\d)", r"\\sqrt{\1}", tex)
    tex = re.sub(
        r"\\ln\s*\^\s*\{?(\d)\}?\s*(\([^()]*\)|\{[^{}]*\}|[0-9A-Za-z]+)",
        r"(\\ln{\2})^{\1}",
        tex,
    )
    tex = re.sub(r"\\ln\{(\([^()]*\)|\{[^{}]*\})\}", r"\\ln\1", tex)
    return _slash_groups(tex.replace("[", "(").replace("]", ")"))


def _slash_groups(tex):
    """a/(b) c is (a/(b)) c, as physics texts mean it. Without this rewrite,
    parse_latex reads a/((b) c)."""
    out, i = [], 0
    while i < len(tex):
        j = i + 1
        while tex[i] == "/" and j < len(tex) and tex[j] == " ":
            j += 1
        if tex[i] == "/" and j < len(tex) and tex[j] == "(":
            depth, end = 0, j
            for end in range(j, len(tex)):
                depth += {"(": 1, ")": -1}.get(tex[end], 0)
                if depth == 0:
                    break
            out.append(r"\cdot\frac{1}{" + tex[j : end + 1] + "}")
            i = end + 1
        else:
            out.append(tex[i])
            i += 1
    return "".join(out)


def _replace_token(tex, token, repl, call=False):
    """This function does not replace a letter token (m, p_+) inside a command
    name (the c of \\cdot). It replaces a token next to other letters (mc^2 is
    m c^2)."""
    out, i, count, n = [], 0, 0, len(token)

    def fits(j):
        if not tex.startswith(token, j):
            return False
        after = tex[j + n :].lstrip()
        if call and not after.startswith("("):
            return False
        return not (
            token.startswith("\\")
            and token[-1].isalpha()
            and tex[j + n : j + n + 1].isalpha()
        )

    while i < len(tex):
        if fits(i):
            out.append(repl)
            i += n
            count += 1
        elif tex[i] == "\\":
            cmd = re.match(r"\\([A-Za-z]+|.)", tex[i:]).group(0)
            out.append(cmd)
            i += len(cmd)
        else:
            out.append(tex[i])
            i += 1
    return "".join(out), count


@lru_cache(None)
def _parsed(tex):
    """The derivation checks parse most of their strings more than once, and
    parse_latex took half of their run time. Its results are immutable SymPy
    objects, so the checks can share them."""
    return parse_latex(tex, strict=True)


def to_sympy(tex, tokens, funcs=None, sign=None):
    funcs = funcs or {}
    if sign is not None:
        tex = instantiate(tex, sign)
    tex = normalise(tex)
    calls = {}
    for n, name in enumerate(sorted(funcs, key=len, reverse=True)):
        tex = _replace_token(tex, name, FUNCTION % n, call=True)[0]
        calls["Phi_{%d}" % n] = funcs[name]
    targets = {}
    for n, token in enumerate(sorted(tokens, key=len, reverse=True)):
        tex, count = _replace_token(tex, token, " " + PLACEHOLDER % n + " ")
        if count:
            targets[sp.Symbol(PLACEHOLDER.replace("\\", "") % n)] = sp.sympify(
                tokens[token]
            )
    # A symbol before parentheses multiplies them: n (a/b)^{1/2} is not the call
    # n(a/b), square-rooted. So does pi: pi (a/b)^2 is not the call pi(a/b),
    # squared.
    tex = re.sub(r"(\\Omega_\{\d+\}|\\pi(?![A-Za-z]))\s*\(", r"\1\\cdot(", tex)
    # A comma or full stop at the end belongs to the sentence. Anything else
    # left unparsed is an error. (The lenient parser drops what follows the
    # first complete expression, for example a dangling sign.)
    tex = re.sub(r"(?<!\\)[,.]\s*$", "", tex)
    expr = _parsed(tex)
    for f in sorted(expr.atoms(AppliedUndef), key=lambda f: -sp.count_ops(f)):
        name = f.func.__name__
        if name in calls:
            continue
        if len(f.args) != 1:
            raise ValueError(f"unexpected function {f} in {tex}")
        expr = expr.xreplace({f: sp.Symbol(name) * f.args[0]})
    expr = expr.xreplace(targets).xreplace(
        {sp.Symbol("pi"): sp.pi, sp.Symbol("e"): sp.E}
    )
    expr = expr.replace(
        lambda x: (
            isinstance(x, sp.log) and len(x.args) == 2 and x.args[1] == sp.E
        ),
        lambda x: sp.log(x.args[0]),
    )
    allowed = set().union(*[v.free_symbols for v in targets.values()])
    unknown = expr.free_symbols - allowed
    if unknown:
        raise ValueError(
            f"symbols without a token: {sorted(map(str, unknown))} in {tex}"
        )
    given_undef = {
        f.func.__name__ for v in targets.values() for f in v.atoms(AppliedUndef)
    }  # for example N(E_N) as a token
    for f in expr.atoms(AppliedUndef):
        if f.func.__name__ not in calls and f.func.__name__ not in given_undef:
            raise ValueError(f"unexpected function {f} in {tex}")
    given = tuple(
        {type(f) for v in targets.values() for f in v.atoms(sp.Function)}
    )  # for example zeta(3) as a token
    for f in expr.atoms(sp.Function) - expr.atoms(AppliedUndef):
        if not isinstance(f, ELEMENTARY + given):
            raise ValueError(
                f"unexpected function {f.func} in {tex} "
                "(a symbol read as a function?)"
            )
    for name, call in calls.items():
        expr = expr.replace(sp.Function(name), call)
    return _evaluated(expr)


def _evaluated(e):
    """parse_latex builds unevaluated expressions (an exponent -1/2 stays
    Mul(-1, 1/2)). This function rebuilds them node by node with evaluation on,
    so they take the canonical form of sympy."""
    return e if e.is_Atom else e.func(*[_evaluated(a) for a in e.args])


PLAIN = standard_transformations + (
    implicit_multiplication,
    implicit_application,
    convert_xor,
)


def plain(tex, tokens):
    """A digit can precede a token: 2k is 2 k."""
    names = {"ln": sp.log, "exp": sp.exp, "sqrt": sp.sqrt, "pi": sp.pi}
    for n, token in enumerate(sorted(tokens, key=len, reverse=True)):
        tex, count = re.subn(
            r"(?<![A-Za-z_])" + re.escape(token) + r"(?![A-Za-z0-9_])",
            f" Tok{n}x ",
            tex,
        )
        if count:
            names[f"Tok{n}x"] = sp.sympify(tokens[token])
    return parse_expr(
        tex.replace("[", "(").replace("]", ")"),
        local_dict=names,
        transformations=PLAIN,
    )
