"""The derivation checks, the scripts and the tests read the code's constants
from here (src/am3_mojo/utils/constants.mojo, which cites PDG 2026 for each)."""

import os, re

import sympy as sp

import latex as L

# These are the sources under test, as MOJO_SRC of tests/support/paths.py gives
# them.
SRC = L.ROOT / os.environ.get("AM3_MOJO_SRC", "src") / "am3_mojo"
PATH = SRC / "utils" / "constants.mojo"


def definitions():
    lines = PATH.read_text().splitlines()
    out = {}
    for i, line in enumerate(lines):
        m = re.match(r"comptime (\w+): Float64 = (.*)", line)
        if m:
            expr, j = m.group(2).split("#")[0], i
            while expr.count("(") > expr.count(")"):
                j += 1
                expr += " " + lines[j].split("#")[0]
            out[m.group(1)] = " ".join(expr.split())
    return out


def read(names):
    defs, values = definitions(), {}

    def value(n):
        if n not in values:
            used = set(re.findall(r"(?<![\w.])[A-Za-z_]\w*", defs[n])) - {
                "sqrt"
            }
            values[n] = sp.sympify(
                defs[n],
                locals={**{u: value(u) for u in used}, "sqrt": sp.sqrt},
                rational=True,
            )
        return values[n]

    return {n: value(n) for n in names}


def source(rel):
    return (SRC / rel).read_text()


def in_docstring(rel, pattern):
    """The Limits of the docstrings at the top of some Mojo files give a
    formula or numbers that a check derives. This function reads the docstring
    as one line, so a new line break does not matter."""
    doc = re.match(r'"""(.*?)"""', source(rel), re.S).group(1)
    found = list(re.finditer(pattern, " ".join(doc.split())))
    if len(found) != 1:
        raise LookupError(f"{rel}: found {len(found)} times: {pattern}")
    return found[0].groups()


def function(rel, name, num=float, **names):
    """The function `name` must be a top-level function of Float64 values that
    only does arithmetic. Its Mojo lines then are Python, except for `var` and
    the types."""
    lines = source(rel).splitlines()
    i = next(n for n, l in enumerate(lines) if l.startswith(f"def {name}("))
    j = i + 1
    while j < len(lines) and (not lines[j] or lines[j].startswith(" ")):
        j += 1
    text = "\n".join(lines[i:j])
    head, body = text.split(") -> Float64:\n", 1)
    doc = re.match(r'\s*"""[\s\S]*?"""', body)
    if doc:
        body = body[doc.end() :]
    body = re.sub(r"\bvar ", "", body)
    body = re.sub(
        r"(?<![\w.])\d+\.\d*(?:e[-+]?\d+)?",
        lambda m: f'_num("{m.group(0)}")',
        body,
    )
    scope = {"_num": num, **names}
    exec(head.replace(": Float64", "") + "):\n" + body, scope)
    return scope[name]
