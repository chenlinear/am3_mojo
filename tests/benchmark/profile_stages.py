"""The script times each stage of one evolution step in the C++ AM3 (serial,
with the fixes of tests/reference/am3_fixes.patch) and in am3_mojo (4 threads).

usage: python tests/benchmark/profile_stages.py [--scenario blazar_simple]
The script writes results/benchmark/stages_<scenario>.md.

The profiler slots nest. AM3's slots 0-20 are the stages of a step, and 21-35
are parts of slot 18 ("calc. coeff. photon"). Of the slots that am3_mojo adds,
only those of ADDED_STAGES are stages. The others hold parts of the stages.

On several threads, the stages of a step of am3_mojo overlap. With the profiler
on, they run one after the other, so that a slot times its own stage alone. So
the stages add up to more than the time of a step. That time comes from runs
without the profiler, as in benchmark.py (tests/support/time_scenario.py).

The parts of slot 18 are the tasks of parallel sections. So on several threads,
their times can add up to more than the time of the stage.

The profiler averages 300 steps after 20 warm-up steps. The time of a step
averages every step except the first, which counts as set-up.
"""

import argparse, os, sys

sys.path.insert(
    1, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
)
from support.paths import available, published_dir
from support.runs import profile_scenario, time_scenario

ADDED_STAGES = (
    "photon-photon muon pairs and hadrons",
    "bremsstrahlung and Coulomb losses",
    "neutron decay",
    "calc. coeff. kaon",
    "evolve kaon",
    "calc. coeff. charm",
    "evolve charm",
)
PHOTON_COEFF, PHOTON_PARTS = 18, range(21, 36)
STEPS = 300
REPEATS = 3
OVERLAP = (
    "On several threads, the stages of a step overlap. The profiler times each "
    "stage alone, so they add up to more than a step."
)


def stages(labels):
    """`labels` must be those of am3_mojo, which adds the slots of
    ADDED_STAGES."""
    return [*range(21), *map(labels.index, ADDED_STAGES)]


def step_ms(impl, scenario, env):
    d = time_scenario(impl, scenario, REPEATS, env)
    return 1e3 * min(d["evolve"]) / d["steps"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default="blazar_simple")
    a = ap.parse_args()
    # This call comes before the runs, because it stops a variant.
    out = published_dir("benchmark")
    if not available("cpp-fixed"):
        sys.exit("C++ reference not built: run `make reference`")
    threads = {"AM3_MOJO_THREADS": "4"}
    cpp = profile_scenario("cpp-fixed", a.scenario, STEPS)
    moj = profile_scenario("mojo-am3", a.scenario, STEPS, threads)
    ms = lambda r, k: r["ms"][k] if k < len(r["ms"]) else 0.0
    label = lambda k: moj["labels"][k]
    path = os.path.join(out, f"stages_{a.scenario}.md")

    def row(f, k, name):
        c, m = ms(cpp, k), ms(moj, k)
        if c >= 0.02 or m >= 0.02:
            f.write(
                f"| {name} | {c:.3f} ms | {m:.3f} ms | "
                f"{c / m if m > 0 else float('inf'):.1f}x |\n"
            )

    with open(path, "w") as f:
        f.write(
            "| Stage | C++ AM3 (serial) | am3_mojo, 4 threads | Speed-up |\n"
            "|---|---|---|---|\n"
        )
        for k in sorted(stages(moj["labels"]), key=lambda k: -ms(cpp, k)):
            row(f, k, label(k))
            if k == PHOTON_COEFF:
                for j in sorted(PHOTON_PARTS, key=lambda j: -ms(cpp, j)):
                    row(
                        f,
                        j,
                        "&nbsp;&nbsp;&nbsp;↳ "
                        + label(j).replace("photon coeff: ", ""),
                    )
        f.write("| (stages below 0.02 ms in both codes omitted) | | | |\n")
        tc = step_ms("cpp-fixed", a.scenario, {})
        tm = step_ms("mojo-am3", a.scenario, threads)
        f.write(
            f"| **a step** | **{tc:.3f} ms** | **{tm:.3f} ms** | "
            f"**{tc / tm:.1f}x** |\n\n{OVERLAP}\n"
        )
    print(open(path).read())


if __name__ == "__main__":
    main()
