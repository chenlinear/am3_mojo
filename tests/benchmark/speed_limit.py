"""How close a step of am3_mojo and its kernel set-up are to the fastest that
this machine allows. Also, how close its peak memory is to what a simulation
holds.

The limit of a stage is the time that its arithmetic takes when every core in
use runs it at its peak rate. Nothing else costs time:

    limit = sum over the kinds of operation of
            operations / (threads x rate of one core)

- The operations of every profiler slot come from the counting build
  (`build-count/`, src/am3_mojo/utils/count.mojo). They are the multiply-adds,
  by what each one reads from memory, and the calls of the C math library. Two
  multiply-adds with float32 sums count as one, because a register holds twice
  as many of them. The vector functions of src/am3_mojo/utils/vmath.mojo count
  as the multiply-adds of their polynomials. The operations are a property of
  the code and the scenario, not of the machine.
- The rates come from speed_limit_rates.mojo, which this script builds and runs
  on this machine. It runs alone. It also runs in as many copies at once as the
  run has threads, for the rate of one core while the others are busy. The
  highest of RATE_RUNS measurements counts.
- The times of the stages come from the profiler of the default build, the
  fastest of REPEATS runs. The time of a step comes from runs without the
  profiler, because the stages overlap on several threads (profile_stages.py).
- The kernel set-up is init_kernels, set_mag_field before the first step, and
  the first step, as in benchmark.py (tests/support/setup_scenario.py). Its
  arithmetic is mostly the calls of the C math library in the kernels' entries.
  Every call counts at the rate of exp, expm1 and log, the calls of the solver.
  The set-up also calls slower ones (log1p, asinh, sinh, cosh).

The ratio is time / limit: 1 is the best, and 2 is a step that takes twice the
time of its limit. It is an upper limit of how far the code is from the
machine's limit. The limit does not count a stage's other work, so its true
limit is higher. That work is the solver's branches, divisions and table
look-ups, the arithmetic between the set-up's library calls, and the hand-over
of work to the threads. The stage tables give the parts of "calc. coeff. photon"
for one thread only. On several threads, these parts overlap also with the
profiler on.

The limit of the peak memory is what a simulation holds when its run ends: its
kernels and its arrays (tests/support/memory_scenario.py measures it). The peak
adds the Python process with the module, and the memory that the set-up needs
for a short time. As in benchmark.py, the processes read Python's bytecode from
a cache that an untimed run fills first. So the peak does not depend on the
bytecode caches of the environment.

usage: python tests/benchmark/speed_limit.py [--threads 4]
The script stops if build/ or build-count/ is older than one of its sources
(the Makefile's prerequisites). Run `make build build-count` first, as
`make benchmark` does.
The script writes results/benchmark/speed_limit.json (with every profiler slot
of every run) and speed_limit.md (the step, the set-up and the memory). It also
writes speed_limit_<scenario>.md (the stages of a step of each scenario, AM3's
processes).
"""

import argparse, json, os, platform, re, subprocess, sys, tempfile

sys.path.insert(
    1, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
)
from profile_stages import (
    OVERLAP,
    PHOTON_COEFF,
    PHOTON_PARTS,
    REPEATS,
    STEPS,
    stages,
    step_ms,
)
from support import harness
from support.cli import whole_number
from support.paths import MOJO_SRC, ROOT, published_dir
from support.runs import memory_scenario, profile_scenario, setup_scenario
from support.scenarios import SCENARIOS

HERE = os.path.dirname(os.path.abspath(__file__))
COUNT_BUILD = "build-count"
RATE_RUNS = 3
KIND_TEXT = {
    "block": "multiply-add, few values read",
    "kernel": "multiply-add, one value read",
    "pair": "multiply-add, two values read",
    "libm": "call of the C maths library",
}


def sources():
    found = [
        os.path.join(d, f)
        for d, _, files in os.walk(os.path.join(ROOT, "src"))
        for f in files
        if f.endswith(".mojo")
    ]
    mojo = os.path.join(ROOT, ".venv", "bin", "mojo")
    return found + [mojo] * os.path.exists(mojo)


def kinds():
    with open(os.path.join(MOJO_SRC, "am3_mojo", "utils", "count.mojo")) as f:
        found = re.findall(r"^comptime OPS_(\w+) = (\d+)", f.read(), re.M)
    names = [name.lower() for name, _ in found]
    assert [int(k) for _, k in found] == list(range(len(names))), found
    return names


def machine():
    name = platform.processor() or platform.machine()
    try:
        if sys.platform == "darwin":
            name = harness.stdout_of(
                ["sysctl", "-n", "machdep.cpu.brand_string"]
            ).strip()
        else:
            with open("/proc/cpuinfo") as f:
                models = re.findall(r"^model name\s*:\s*(.+)$", f.read(), re.M)
            name = models[0] if models else name
    except OSError, RuntimeError:
        pass  # The name is only a label of the tables.
    system = (
        f"macOS {platform.mac_ver()[0]}"
        if sys.platform == "darwin"
        else f"{platform.system()} {platform.release()}"
    )
    return (
        f"{name} ({platform.machine()}, {os.cpu_count()} logical CPUs), "
        f"{system}"
    )


def measure_rates(exe, copies):
    runs = [
        subprocess.Popen([exe], stdout=subprocess.PIPE, text=True)
        for _ in range(copies)
    ]
    texts = [p.communicate()[0] for p in runs]
    # A run that fails can print nothing or no JSON, so the exit codes come
    # before the parse.
    for p, text in zip(runs, texts):
        if p.returncode:
            raise RuntimeError(f"{exe} failed ({p.returncode}):\n{text}")
    outs = [json.loads(t.strip().splitlines()[-1]) for t in texts]
    return {k: sum(o[k] for o in outs) / copies for k in outs[0]}


def peak_rates(exe, copies):
    """Another process that takes a core for a moment lowers a rate, and
    nothing raises one. So the highest of RATE_RUNS measurements counts."""
    runs = [measure_rates(exe, copies) for _ in range(RATE_RUNS)]
    return {k: max(r[k] for r in runs) for k in runs[0]}


def count_ops(impl, scenario, names):
    """In a counting build, the profiler's "nanoseconds" are operations. So its
    milliseconds per step are millions of operations per step."""
    return {
        name: [
            1e6 * v
            for v in profile_scenario(
                impl,
                scenario,
                STEPS,
                {
                    "AM3_MOJO_BUILD": COUNT_BUILD,
                    "AM3_COUNT_KIND": str(k),
                    "AM3_MOJO_THREADS": "1",
                },
            )["ms"]
        ]
        for k, name in enumerate(names)
    }


def time_stages(impl, scenario, threads):
    runs = [
        profile_scenario(
            impl, scenario, STEPS, {"AM3_MOJO_THREADS": str(threads)}
        )
        for _ in range(REPEATS)
    ]
    slots = stages(runs[0]["labels"])
    return min(runs, key=lambda r: sum(r["ms"][k] for k in slots))


def count_setup(impl, scenario, names):
    ops = setup_scenario(
        impl,
        scenario,
        {"AM3_MOJO_BUILD": COUNT_BUILD, "AM3_MOJO_THREADS": "1"},
        len(names),
    )["operations"]
    return dict(zip(names, ops))


def time_setup(impl, scenario, threads):
    return 1e3 * min(
        setup_scenario(impl, scenario, {"AM3_MOJO_THREADS": str(threads)})[
            "seconds"
        ]
        for _ in range(REPEATS)
    )


def limit_ms(ops, rates, threads, slots):
    return 1e3 * sum(
        ops[name][k] / (threads * rates[name]) for name in ops for k in slots
    )


def ratio(time, limit):
    return f"{time / limit:.1f}x" if time > 0 and limit > 0 else "–"


def write_stages(path, labels, cells, steps):
    cols = list(steps)
    slots = stages(labels)

    def row(name, values, bold=""):
        out = f"| {bold}{name}{bold} |"
        for n in cols:
            if n in values:
                t, lim = values[n]
                out += (
                    f" {bold}{t:.3f} ms{bold} | {bold}{lim:.3f} ms{bold} |"
                    f" {bold}{ratio(t, lim)}{bold} |"
                )
            else:
                out += " | | |"
        return out + "\n"

    shown = lambda k: max(cells(k, 1)[0], cells(k, cols[-1])[0]) >= 0.005
    with open(path, "w") as f:
        f.write(
            "| Stage |"
            + "".join(
                f" Time, {n} thread{'s' * (n > 1)} | Limit | Time / limit |"
                for n in cols
            )
            + "\n|"
            + "---|" * (1 + 3 * len(cols))
            + "\n"
        )
        for k in sorted(slots, key=lambda k: -cells(k, cols[-1])[0]):
            if shown(k):
                f.write(row(labels[k], {n: cells(k, n) for n in cols}))
            if k == PHOTON_COEFF:
                for j in sorted(PHOTON_PARTS, key=lambda j: -cells(j, 1)[0]):
                    if shown(j):
                        name = labels[j].replace("photon coeff: ", "")
                        f.write(
                            row(f"&nbsp;&nbsp;&nbsp;↳ {name}", {1: cells(j, 1)})
                        )
        f.write(
            "| (stages below 0.005 ms omitted) |" + " | | |" * len(cols) + "\n"
        )
        total = {
            n: (t, sum(cells(k, n)[1] for k in slots)) for n, t in steps.items()
        }
        f.write(row("a step", total, "**"))
        if len(cols) > 1:
            f.write(f"\n{OVERLAP}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=whole_number, default=4)
    threads = min(ap.parse_args().threads, os.cpu_count() or 1)
    # This call comes before the runs, because it stops a variant.
    out = published_dir("benchmark")
    # The operations come from build-count/ and the times from build/, and
    # `make build` and `make test` rebuild build/ alone. A module older than
    # one of its sources can come from other code. The ratios then divide one
    # code's operations by another code's times.
    newest = max(sources(), key=os.path.getmtime)
    for d in ("build", COUNT_BUILD):
        module = os.path.join(ROOT, d, "am3_mojo.so")
        if not os.path.isfile(module):
            sys.exit(f"{d}/ not built: run `make build {COUNT_BUILD}`")
        if os.path.getmtime(module) < os.path.getmtime(newest):
            sys.exit(
                f"{d}/ is older than {os.path.relpath(newest, ROOT)}: "
                f"run `make build {COUNT_BUILD}`"
            )
    names = kinds()
    counts = sorted({1, threads})  # The tables give 1 thread first.
    with tempfile.TemporaryDirectory() as tmp:
        exe = harness.build(os.path.join(HERE, "speed_limit_rates.mojo"), tmp)
        rates = {n: peak_rates(exe, n) for n in counts}
    assert set(rates[1]) == set(names), (rates[1], names)
    runs = [
        (f"am3_mojo{added}, {n} thread{'s' * (n > 1)}", impl, n)
        for added, impl in (("", "mojo-am3"), (" + added processes", "mojo"))
        for n in counts
    ]
    cache = tempfile.TemporaryDirectory()
    bytecode = {
        "PYTHONDONTWRITEBYTECODE": "",
        "PYTHONPYCACHEPREFIX": cache.name,
    }
    memory_scenario("mojo", next(iter(SCENARIOS)), bytecode)
    res = {}
    for sc in SCENARIOS:
        ops = {
            impl: count_ops(impl, sc, names) for impl in ("mojo-am3", "mojo")
        }
        setup = {
            impl: count_setup(impl, sc, names) for impl in ("mojo-am3", "mojo")
        }
        timed = {}
        for label, impl, n in runs:
            t = timed[label] = time_stages(impl, sc, n)
            slots = stages(t["labels"])
            res.setdefault(sc, {})[label] = dict(
                ms_per_step=step_ms(impl, sc, {"AM3_MOJO_THREADS": str(n)}),
                limit_ms=limit_ms(ops[impl], rates[n], n, slots),
                ops_per_step={
                    name: sum(ops[impl][name][k] for k in slots)
                    for name in names
                },
                setup_ms=time_setup(impl, sc, n),
                setup_limit_ms=1e3
                * sum(
                    setup[impl][name] / (n * rates[n][name]) for name in names
                ),
                setup_ops=setup[impl],
                **{
                    key + "_mb": v / 1e6
                    for key, v in memory_scenario(
                        impl, sc, {"AM3_MOJO_THREADS": str(n), **bytecode}
                    ).items()
                },
                stages={
                    t["labels"][k]: dict(
                        ms=ms, limit_ms=limit_ms(ops[impl], rates[n], n, [k])
                    )
                    for k, ms in enumerate(t["ms"])
                    if ms > 0
                },
            )
        by_threads = {
            n: timed[label] for label, impl, n in runs if impl == "mojo-am3"
        }
        write_stages(
            os.path.join(out, f"speed_limit_{sc}.md"),
            by_threads[1]["labels"],
            lambda k, n: (
                by_threads[n]["ms"][k],
                limit_ms(ops["mojo-am3"], rates[n], n, [k]),
            ),
            {
                n: res[sc][label]["ms_per_step"]
                for label, impl, n in runs
                if impl == "mojo-am3"
            },
        )
    with open(os.path.join(out, "speed_limit.json"), "w") as f:
        json.dump(
            dict(
                machine=machine(),
                threads=threads,
                rates={str(n): r for n, r in rates.items()},
                scenarios=res,
            ),
            f,
            indent=2,
        )
    path = os.path.join(out, "speed_limit.md")
    with open(path, "w") as f:
        f.write(f"Machine: {machine()}.\n\n")
        busy = f" With {threads} cores busy |" * (threads > 1)
        f.write(
            f"| Peak rate of one core (billion per second) | Alone |{busy}\n"
            "|---|---|" + "---|" * (threads > 1) + "\n"
        )
        for name in names:
            f.write(
                f"| {KIND_TEXT[name]} |"
                + "".join(f" {r[name] / 1e9:.2f} |" for r in rates.values())
                + "\n"
            )
        for title, what, value, limit, unit, digits in (
            ("Evolution step", "time", "ms_per_step", "limit_ms", "ms", 3),
            (
                "Kernel set-up (`init_kernels`, `set_mag_field` and the first"
                " step)",
                "time",
                "setup_ms",
                "setup_limit_ms",
                "ms",
                2,
            ),
            ("Peak memory", "peak", "peak_mb", "held_mb", "MB", 2),
        ):
            f.write(
                f"\n**{title}**\n\n| Scenario |"
                + "".join(
                    f" {label}: {what} | Limit | {what.capitalize()} / limit |"
                    for label, _, _ in runs
                )
                + "\n|---|"
                + "---|---|---|" * len(runs)
                + "\n"
            )
            for sc in SCENARIOS:
                f.write(f"| {sc} |")
                for label, _, _ in runs:
                    x = res[sc][label]
                    f.write(
                        f" {x[value]:.{digits}f} {unit} |"
                        f" {x[limit]:.{digits}f} {unit} |"
                        f" {ratio(x[value], x[limit])} |"
                    )
                f.write("\n")
        process = [x["process_mb"] for r in res.values() for x in r.values()]
        f.write(
            "\nLimit of a time: the counted arithmetic at the peak rates of "
            "the cores in use. Limit of the memory: what a simulation holds "
            "when its run ends. A process with the module and no simulation "
            f"takes {min(process):.1f}–{max(process):.1f} MB. Ratios: 1 is "
            "the best.\n"
        )
    print(open(path).read())


if __name__ == "__main__":
    main()
