"""multibody_strangeness.py compares its derived rows with the code's kaon
tables, which this module reads from kaons.mojo and pion_tables.mojo of
src/am3_mojo/physics/proton_gamma/. That script puts tests/ on sys.path, and
the import of `support` below needs this path."""

import re
from pathlib import Path

from support.paths import MOJO_SRC

PHYSICS = Path(MOJO_SRC, "am3_mojo", "physics")


def _rows(name):
    src = (PHYSICS / "proton_gamma" / "kaons.mojo").read_text()
    block = re.search(
        rf"var {name}: List\[Array\[Float64, 10\]\] = "
        r"\[(.*?)\n    \]",
        src,
        re.S,
    ).group(1)
    return [
        [float(v) for v in row.split(",")]
        for row in re.findall(r"\[([^\[\]]+)\]", block)
    ]


def two_body_steps():
    return _rows("ky")


def code_mpi():
    return _rows("mpi")


def code_it3(name):
    text = (PHYSICS / "proton_gamma" / "pion_tables.mojo").read_text()
    body = re.search(
        rf"comptime _{name}: Array\[Float64, 14\] = \[(.*?)\]", text, re.S
    ).group(1)
    return [float(v) for v in body.replace("\n", " ").split(",") if v.strip()]
