import os, subprocess, tempfile

import numpy as np

from support.paths import MOJO_ASSERT, MOJO_SRC, ROOT, TESTS

MOJO = os.path.join(ROOT, ".venv", "bin", "mojo")
# The programs must be for the CPU that make builds the module for. Some tests
# compare the two to rounding, and a CPU with fused multiply-adds rounds in
# another way than one without.
CPU = os.environ.get("AM3_MOJO_TARGET_CPU")
CPU_FLAGS = ["--target-cpu", CPU, "--target-features", ""] if CPU else []


def stdout_of(cmd, **kw):
    """The compiler writes its errors to stderr. A bounds check of ASSERT=all
    writes its message to stdout. So a failure shows the ends of both."""
    r = subprocess.run(cmd, capture_output=True, text=True, **kw)
    if r.returncode != 0:
        raise RuntimeError(
            f"{subprocess.CalledProcessError(r.returncode, cmd)}\n"
            f"stdout:\n{r.stdout[-3000:]}\nstderr:\n{r.stderr[-3000:]}"
        )
    return r.stdout


def build(source, out_dir):
    path = (
        source
        if source.endswith(".mojo")
        else os.path.join(TESTS, "harness", source + ".mojo")
    )
    exe = os.path.join(str(out_dir), os.path.basename(path)[: -len(".mojo")])
    stdout_of(
        [
            MOJO,
            "build",
            "-D",
            "ASSERT=" + MOJO_ASSERT,
            *CPU_FLAGS,
            "-I",
            MOJO_SRC,
            path,
            "-o",
            exe,
        ]
    )
    return exe


def output(exe, *args, text=False):
    out = stdout_of([exe, *map(str, args)])
    return out.splitlines() if text else np.array(out.split(), dtype=float)


def run(name, out_dir, *args, text=False):
    return output(build(name, out_dir), *args, text=text)


# The names are those of test_added_processes.py. The pi0 decay at once, so
# their photons count among the photons.
BUDGET_PRODUCTS = (
    "pi+",
    "pi-",
    "mu+L",
    "mu+R",
    "mu-L",
    "mu-R",
    "K+",
    "K-",
    "K0S",
    "K0L",
    "p",
    "n",
    "e-",
    "e+",
    "nu_e",
    "anti-nu_e",
    "nu_mu",
    "anti-nu_mu",
    "nu_tau",
    "anti-nu_tau",
    "gamma",
)
BUDGET_PARTS = (
    "pi+",
    "pi-",
    "mu+L",
    "mu+R",
    "mu-L",
    "mu-R",
    "pairs",
    "nu_e",
    "anti-nu_e",
    "nu_mu",
    "anti-nu_mu",
    "nu_tau",
    "anti-nu_tau",
    "gamma",
)


def decay_budgets(out_dir):
    lines = run("decay_budget_mojo", out_dir, text=True)
    out, n = {}, 5 + 2 * len(BUDGET_PRODUCTS)
    for ln in lines[lines.index("budgets") + 1 :]:
        v = np.array(ln.split(), dtype=float)
        assert v.size == n + 3 * len(BUDGET_PARTS)
        # The origin 2 stands for the hadrons that the user sets.
        origin, kind, species = (int(x) for x in v[:3])
        out[4 * kind + species, origin] = dict(
            lost=v[3:5],
            made=dict(zip(BUDGET_PRODUCTS, v[5:n].reshape(-1, 2))),
            parts=dict(zip(BUDGET_PARTS, v[n:].reshape(-1, 3))),
        )
    assert len(out) == 36
    return out


def neutron_decay_kernels(out_dir):
    v = run("neutron_decay_mojo", out_dir)
    nh, nl, nn = (int(x) for x in v[:3])
    Eh, El, En, Ke, Knu, ps0, ps1 = np.split(
        v[3:], np.cumsum([nh, nl, nn, nl * nh, nn * nh, nh])
    )
    assert ps1.size == nh
    return dict(
        Eh=Eh,
        El=El,
        En=En,
        Ke=Ke.reshape(nh, nl).T,
        Knu=Knu.reshape(nh, nn).T,
        ps0=ps0,
        ps1=ps1,
    )


class Triplet:
    def __init__(self, out_dir=None):
        if out_dir is None:
            self._tmp = tempfile.TemporaryDirectory()
            out_dir = self._tmp.name
        self.exe = build("triplet_mojo", out_dir)
        v = self._run("tables")
        n = int(v[0])
        assert len(v) == 1 + 2 * n
        self.k, self.sig = v[1::2], v[2::2]

    def _run(self, mode, *values):
        return output(self.exe, mode, *(repr(float(x)) for x in values))

    def rows(self):
        v = self._run("rows")
        m0, dl, nq = int(v[0]), v[1], int(v[2])
        P, R, L, W, o = np.zeros(nq), np.zeros(nq), np.zeros(nq), ([], []), 3
        for q in range(nq):
            P[q], R[q], L[q], nd = v[o], v[o + 1], v[o + 2], int(v[o + 3])
            o += 4
            for r in range(2):
                W[r].append(v[o : o + nd])
                o += nd
        assert o == len(v)
        return dict(P=P, R=R, L=L, W=W, m0=m0, dl=dl)
