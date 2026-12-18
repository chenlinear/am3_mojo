"""Run the literature checks (`make literature_checks`).

usage: .venv/bin/python tests/literature_checks/run_literature_checks.py
       [-j N] [--out DIR] [name ...]
Each script's output goes to DIR/literature_checks/<name>.txt, and a tool's
output goes to DIR/tools/<name>.txt (DIR: results/ by default). The script
prints the exit code and run time of each and writes them to
DIR/literature_checks/summary.txt.
If a script failed, the exit status is 1.
"""

import argparse, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(
    1, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
)
from support.cli import whole_number
from support.paths import ROOT

L = "tests/literature_checks/"
# The longest scripts come first, for the parallel runs.
SCRIPTS = {
    "derivations": [L + "common/run.py"],
    "kaon_production_multibody_strangeness": [
        L + "kaons/multibody_strangeness.py"
    ],
    "kaon_production_m4_steps": [L + "kaons/m4_steps.py"],
    "ky_angular_extract": ["tools/ky_angular_extract.py"],
    "derivations_inventory": [L + "common/inventory.py"],
}


def output(out, name, args):
    return os.path.join(
        out,
        "tools" if args[0].startswith("tools/") else "literature_checks",
        name + ".txt",
    )


def run(name, args, out):
    t0 = time.time()
    with open(output(out, name, args), "w") as f:
        f.write("$ " + " ".join(args) + "\n")
        f.flush()
        rc = subprocess.run(
            [sys.executable] + args,
            cwd=ROOT,
            stdout=f,
            stderr=subprocess.STDOUT,
        ).returncode
    line = (
        f"{name:40s} {'ok' if rc == 0 else f'FAILED (exit {rc})':16s} "
        f"{time.time() - t0:7.1f} s"
    )
    print(line, flush=True)
    return line, rc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "-j", type=whole_number, default=6, help="scripts run in parallel"
    )
    ap.add_argument(
        "--out",
        default=os.path.join(ROOT, "results"),
        help="the folder of literature_checks/ and tools/",
    )
    ap.add_argument("names", nargs="*", help="run only these (default: all)")
    a = ap.parse_args()
    unknown = [name for name in a.names if name not in SCRIPTS]
    if unknown:
        ap.error(f"unknown script(s): {', '.join(unknown)}")
    for folder in ("literature_checks", "tools"):
        os.makedirs(os.path.join(a.out, folder), exist_ok=True)
    todo = [
        (name, args)
        for name, args in SCRIPTS.items()
        if not a.names or name in a.names
    ]
    with ThreadPoolExecutor(a.j) as ex:
        res = list(ex.map(lambda t: run(*t, a.out), todo))
    lines = [line for line, _ in res]
    with open(
        os.path.join(a.out, "literature_checks", "summary.txt"), "w"
    ) as f:
        f.write("\n".join(lines) + "\n")
    failed = [line for line, rc in res if rc != 0]
    print(
        f"\n{len(res) - len(failed)} of {len(res)} scripts ran without "
        f"error; outputs in {os.path.join(a.out, 'literature_checks')}/ and "
        f"{os.path.join(a.out, 'tools')}/"
    )
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
