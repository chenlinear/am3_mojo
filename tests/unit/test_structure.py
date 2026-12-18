"""These tests guard the order of the functions in four structs of
src/am3_mojo and of the methods in the two API descriptions. They read both
from the text of the files. They also guard the order of the added processes,
the imports of the physics modules and the constructors.

The functions of each section of the structs are in alphabetical order, case
ignored. The structs are AM3 (api/am3class.mojo), SimulationManager
(simulation/manager.mojo), RunParams (model/runparams.mojo) and AM3Arrays
(model/arrays.mojo). The methods of tools/am3_api.json and
tools/am3_mojo_api.json have the same order. The docstring of
test_struct_functions_are_in_alphabetical_order gives the rules of this order
in full.
"""

import json
import os
import re

import pytest
from support.output import captured
from support.paths import (
    DERIVATIONS,
    EXTENSION_SWITCHES,
    MOJO_SRC,
    ROOT,
    new_am3,
)

PACKAGE = os.path.join(MOJO_SRC, "am3_mojo")
ORDERED = [
    ("api/am3class.mojo", "AM3", 8, 500),
    ("simulation/manager.mojo", "SimulationManager", 16, 100),
    ("model/runparams.mojo", "RunParams", 1, 2),
    ("model/arrays.mojo", "AM3Arrays", 2, 14),
]
BANNER_EDGE = re.compile(r"^    # -{20,}$")
METHOD = re.compile(r"^    def (\w+)[(\[]")


def struct_sections(rel, struct):
    sections, in_struct, in_banner = [], False, False
    with open(os.path.join(PACKAGE, rel), encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if line[:1] not in ("", " ", "#", ")"):
                assert not in_banner
                in_struct = line.startswith(f"struct {struct}(")
                if in_struct:
                    sections.append(["the top of the struct", []])
                continue
            if not in_struct:
                continue
            if BANNER_EDGE.match(line):
                in_banner = not in_banner
                if in_banner:
                    sections.append([None, []])
                continue
            if in_banner and line.startswith("    #"):
                sections[-1][0] = sections[-1][0] or line[5:].strip() or None
                continue
            in_banner = False  # (a line of dashes alone is a banner too)
            if line.startswith("    def "):
                m = METHOD.match(line)
                assert m, line
                sections[-1][1].append(m.group(1))
    assert sections, struct
    return sections


@pytest.mark.parametrize("rel, struct, n_sections, least", ORDERED)
def test_struct_functions_are_in_alphabetical_order(
    rel, struct, n_sections, least
):
    """The rules of the order of the functions.

    This test checks:

    * In each struct of ORDERED, the functions of a section are in
      alphabetical order of their names, case ignored: the order of
      `sorted(names, key=str.lower)`. So an underscore comes before every
      letter, and `__init__` and the private helpers stand first in their
      section (`_add_into` and `_with_chains` before `eV_to_had_grid_index`).
      A capital letter sorts as its small letter (`get_D_minus` after
      `get_charm_hadrons`, `Calc_K` between `any_kaons_evolved` and
      `kaon_chain_evolved`).
    * A section starts at a banner: a line of dashes, alone or with comment
      lines and a second line of dashes. The functions above the first banner
      are a section too. The order holds inside a section, not from one
      section to the next. Each struct has the number of sections that
      ORDERED gives.
    * No function name is in a struct twice.

    The test cannot check these rules, which the code also follows:

    * A function moves with its decorators and with the comment lines
      directly above it.
    * A comment or docstring names the function that it means. It does not
      point at a neighbor ("the same as above"), because a new function
      changes the neighbor. The banner of a section says what holds for its
      group of functions.

    The rules do not order the fields of a struct or the functions inside a
    function. They also do not order the other structs of these files
    (CoolingKey, KernelRows) or the functions outside a struct. A struct comes
    under the rules with an entry in ORDERED.

    The entries of the API descriptions tools/am3_api.json and
    tools/am3_mojo_api.json have the same order
    (test_api_descriptions_are_in_alphabetical_order). tools/gen_bindings.py
    writes src/am3_mojo_module.mojo from them, so its bindings stand in the
    order of the first file, then of the second."""
    sections = struct_sections(rel, struct)
    names = [name for _, section in sections for name in section]
    assert len(sections) == n_sections, [title for title, _ in sections]
    assert len(names) >= least, len(names)
    assert len(set(names)) == len(names)
    for title, section in sections:
        assert section == sorted(section, key=str.lower), title


def test_api_descriptions_are_in_alphabetical_order():
    """tools/am3_api.json and tools/am3_mojo_api.json must list each method
    once, in alphabetical order. test_struct_functions_are_in_alphabetical_order
    gives the rules in full."""
    for file in ("am3_api.json", "am3_mojo_api.json"):
        with open(os.path.join(ROOT, "tools", file), encoding="utf-8") as f:
            names = [name for name, _ in json.load(f)]
        assert len(names) > 200, file
        assert len(set(names)) == len(names), file
        assert names == sorted(names, key=str.lower), file


ADDED = [name.removeprefix("set_process_") for name in EXTENSION_SWITCHES]
PHYSICS_IMPORT = re.compile(
    r"^\s*(?:from|import)\s+(\.+|am3_mojo\.physics\b)([\w.]*)", re.M
)


def source(*rel):
    with open(os.path.join(*rel), encoding="utf-8") as f:
        return f.read()


def added_in(text, pattern):
    seen = []
    for m in re.finditer(pattern, text, re.M):
        if m.group(1) in ADDED and m.group(1) not in seen:
            seen.append(m.group(1))
    return seen


def test_added_processes_have_one_order():
    """support.paths.EXTENSION_SWITCHES gives the order of the added
    processes. The switches of SimulationManager have it where the struct
    declares them, where it sets their defaults and where it prints them
    (print_process_switches). The table of the README has it too. So do the
    folders of the literature checks (support.paths.DERIVATIONS and the list
    of tests/literature_checks/README.md). A page that holds several
    processes has the place of its first one."""
    manager = source(PACKAGE, "simulation", "manager.mojo")
    table = manager[manager.index("    def print_process_switches(") :]
    table = table[: table.index("\n    def ", 1)]
    readme = source(ROOT, "README.md")
    for where, found in (
        ("fields", added_in(manager, r"^    var process_(\w+): Bool$")),
        (
            "defaults",
            added_in(
                manager, r"^        self\.process_(\w+) = (?:True|False)$"
            ),
        ),
        ("switch table", added_in(table, r"self\.process_(\w+)\b")),
        ("README", added_in(readme, r"^\|[^|]*\| `set_process_(\w+)`")),
    ):
        assert found == ADDED, where
    pages = {
        "slow_electron_compton": "slow_compton",
        "pair_annihilation": "annihilation",
        "triplet_pair_production": "triplet",
        "magnetic_pair_production": "magnetic_pairs",
        "double_pair_production": "double_pairs",
        "muon_pair_production": "gamma_gamma",
        "gamma_gamma_hadrons": "gamma_gamma_hadrons",
        "bremsstrahlung": "target_gas",
        "gas_annihilation": "gas_annihilation",
        "pp_low_energy": "pp_low_energy",
        "pion_dalitz_decay": "pion_dalitz",
        "pp_neutrons": "pp_neutrons",
        "neutron_decay": "neutron_decay",
        "kaons": "kaons",
        "eta": "eta",
        "hyperons": "hyperons",
        "charm": "charm",
        "bottom": "bottom",
    }
    folders = [pages[name] for name in ADDED if name in pages]
    folders.append("neutrino_oscillation")
    listed = [os.path.basename(path) for path in DERIVATIONS]
    assert listed == ["common"] + folders
    index = source(ROOT, "tests", "literature_checks", "README.md")
    links = re.findall(r"\]\((\w+)/README\.md\)", index)
    assert list(dict.fromkeys(f for f in links if f in folders)) == folders


def table_rows(text, head):
    """In a table that init_kernels prints, a section has an indent of 2 and a
    row has an indent of 4. The lines that continue a row start in a later
    column."""
    lines = text.split("\n")
    start = next(i for i, line in enumerate(lines) if line.startswith(head))
    rows, section = [], None
    for line in lines[start + 1 :]:
        if not line.strip():
            break
        if line.startswith("    ") and line[4] != " ":
            rows.append((section, line[4:34].rstrip()))
        elif line.startswith("  ") and line[2] != " ":
            section = line[2:34].rstrip()
            rows.append((section, None))
    assert len(rows) > 20, head
    return rows


def test_init_kernels_prints_its_tables_in_one_order():
    """With the verbosity on, init_kernels prints the switch table, the
    parameters and the kernel table. The kernel table has the sections and
    the rows of the switch table, in its order, without the rows that have no
    kernels of their own. No section has the same row twice. Each row gives
    the state of its kernels: `built`, or `kept` in a second init_kernels.
    `later` is the state of the kernels that take the magnetic field, which
    the first step builds. One line of the reset closes the output. No line is
    wider than 80 columns."""
    a = new_am3("mojo")
    a.set_verbosity_level(True)
    first, second = captured(a.init_kernels), captured(a.init_kernels)
    for text in (first, second):
        assert max(len(line) for line in text.split("\n")) <= 80
        heads = [line for line in text.split("\n") if line[:1].strip()]
        assert [h.split("  ")[0] for h in heads] == [
            "Initializing the am3_mojo kernels",
            "Process switches at step 0",
            "Parameters (comoving frame)",
            "Kernels",
            "Reset (clear_am3)",
        ]
        switches = table_rows(text, "Process switches")
        kernels = table_rows(text, "Kernels")
        for table in (switches, kernels):
            assert len(set(table)) == len(table)
        remaining = iter(switches)
        assert all(row in remaining for row in kernels)
        states = set()
        for line in text[text.index("\nKernels") :].split("\n")[2:]:
            if line.startswith("  ") and len(line) > 34 and line[4] != " ":
                states.add(line[34:40].strip())
            elif line.startswith("    ") and line[4] != " ":
                raise AssertionError(line)  # (a row without a state)
        assert states <= {"built", "kept", "later"}
        assert ("kept" in states) == (text is second)
    labels = [label for _, label in table_rows(first, "Kernels")]
    assert "gamma gamma -> pi0 pi0" in labels


def test_physics_modules_import_within_their_folder():
    """Every module of src/am3_mojo/physics is in a folder, and it imports no
    physics module outside this folder (physics/__init__.mojo gives the rule).
    Shared ids and particle properties are in model/, and the data that one
    process needs from another go through simulation/manager.mojo."""
    physics = os.path.join(PACKAGE, "physics")
    loose = [f for f in os.listdir(physics) if f.endswith(".mojo")]
    assert loose == ["__init__.mojo"]
    checked = 0
    for folder, _, files in os.walk(physics):
        own = os.path.relpath(folder, physics)
        for file in files:
            if not file.endswith(".mojo"):
                continue
            checked += 1
            for m in PHYSICS_IMPORT.finditer(source(folder, file)):
                assert m.group(1) == "am3_mojo.physics", (file, m.group(0))
                target = m.group(2).strip(".").split(".")[0]
                assert target == own, (file, m.group(0))
    assert checked > 40


LOOP = re.compile(r"^ *(?:comptime )?(?:for|while)\b")
OWNS_NOTHING = ("Int", "Float64", "Bool")


def statements(text):
    """The statements of Mojo code, one per line, without the docstrings, the
    comments and the contents of the strings."""
    text = re.sub(r'""".*?"""', "", text, flags=re.S)
    text = re.sub(r'"[^"\n]*"', '""', text)
    lines, depth = [], 0
    for line in re.sub(r"#.*", "", text).split("\n"):
        if depth:
            lines[-1] += " " + line.strip()
        elif line.strip():
            lines.append(line)
        depth += len(re.findall(r"[(\[{]", line)) - len(
            re.findall(r"[)\]}]", line)
        )
    assert depth == 0
    return lines


def block(lines, i):
    """lines[i] and the lines of its body."""
    indent = [len(line) - len(line.lstrip()) for line in lines]
    end = i + 1
    while end < len(lines) and indent[end] > indent[i]:
        end += 1
    return lines[i:end]


def fields_set_too_late(init, types):
    """The fields that own memory and get their first value in or after a loop
    within a loop. Each `for` of a list comprehension is a loop too."""
    known, late, nested = set(), [], False
    for i, line in enumerate(init):
        around = [
            j
            for j in range(i + 1)
            if LOOP.match(init[j]) and i < j + len(block(init, j))
        ]
        clauses = re.findall(r"\bfor\b", LOOP.sub("", line))
        nested = nested or len(around) + len(clauses) > 1
        target = line.split(" = ")[0].strip()
        if target == "self":
            known.update(types)
        if not re.fullmatch(r"[\w.]+(?:, [\w.]+)*", target):
            continue
        for name in re.findall(r"\bself\.(\w+)(?![\w.])", target):
            if name not in known and nested and types[name] not in OWNS_NOTHING:
                late.append(name)
            known.add(name)
    return late


def test_constructors_set_their_fields_before_nested_loops():
    """Mojo 1.3.0 breaks a constructor that has a loop within a loop and uses
    `self` there. It destroys the fields that the constructor has not set yet,
    so a List frees an address that no one allocated. Then the process aborts,
    or it goes on with broken memory. The loops can also use `self` through a
    reference or a pointer, which is hard to see in the text. So a constructor
    must set every field that owns memory before any loop within a loop.
    To see whether a newer Mojo still needs this rule, set `conv`, `afPG_convP`
    and `afPG_convN` of PGHyperons after the loops: with the error, AM3()
    aborts."""
    example = """
    def __init__(out self, n: Int):
        self.rows = List[List[Int]]()
        for i in range(n):
            self.rows.append([i * j for j in range(n)])
        self.a, self.b = (List[Int](), 0)
"""
    types = {"rows": "List[List[Int]]", "a": "List[Int]", "b": "Int"}
    assert fields_set_too_late(statements(example), types) == ["a"]
    checked = 0
    for folder, _, files in os.walk(PACKAGE):
        for file in files:
            if not file.endswith(".mojo"):
                continue
            lines = statements(source(folder, file))
            for i, line in enumerate(lines):
                if not line.startswith("struct "):
                    continue
                struct = block(lines, i)
                types = dict(
                    re.findall(
                        r"^    var (\w+): (.+)$", "\n".join(struct), re.M
                    )
                )
                for k, line in enumerate(struct):
                    if re.match(r"    def __init__\b", line):
                        checked += 1
                        late = fields_set_too_late(block(struct, k), types)
                        assert late == [], (file, struct[0])
    assert checked > 100
