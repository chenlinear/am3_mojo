"""Plot the difference between re-initializing the kernels for every simulation
and reusing them (am3_mojo), in the scenario leptohadronic_all.

usage: python tests/plots/plot_reuse.py

The script uses the runs of tests/support/reuse_runner.py (its modes and
CONFIGS) in results/reuse/. It runs the missing ones.

The C++ AM3 (cpp-fixed, if built) has only AM3's processes. So the script
compares mojo-am3 with it, and the C++ run is the reference.

Figures: results/plots/reuse_leptohadronic, reuse_summary (.png and .pdf)
The figures have no titles, because the README describes them.
"""

import os, sys

import numpy as np

sys.path.insert(
    1, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
)
from support.compare import FLOOR, compare, mismatches
from support.paths import available, published_dir
from support.reuse_runner import CONFIGS
from support.runs import config, run_reuse
from deviation import (
    BAND,
    C_MOJO,
    E2_LABEL,
    E_LABEL,
    IDENT,
    SMALL,
    WIDTH,
    code,
    decades,
    deviation_axis,
    even_rows,
    legend_below,
    plt,
    rel,
    save,
    tint,
)

FIGS = published_dir("plots")
SCENARIO = "leptohadronic_all"
RUNS = [
    ("mojo", "fresh"),
    ("mojo", "reused"),
    ("mojo", "no_clear"),
    ("mojo", "no_escape_reset"),
    ("mojo-am3", "reused"),
    ("cpp", "reused"),
]
N_CONFIGS = len(CONFIGS)
SPECIES = [
    ("get_photons", "get_egrid_photons"),
    ("get_pairs", "get_egrid_lep"),
    ("get_protons", "get_egrid_had"),
    ("get_neutrinos", "get_egrid_neutrinos"),
]
# The figures draw larger differences at this value, and infinite ones too. A
# difference is infinite where only one of the two runs has particles in a bin.
OFF_SCALE = 1e4
OFF_POWER, POWERS = round(np.log10(OFF_SCALE)), (-12, -8, -4, 0)
C_CPP = "0.55"
FRESH = code("init_kernels()") + " before each run"
REUSED = "kernels reused"
REUSED_ALL = (
    f"deviation with {REUSED} " + r"($\gamma$, $\mathrm{e}^{\pm}$, p, $\nu$)"
)
CPP = "am3_mojo vs. C++ AM$^3$, for scale"
WRONG = [
    ("mojo", "no_clear", "#882255", "^", "wrong: no " + code("clear_am3()")),
    ("mojo", "no_escape_reset", "#dd7a00", "v", "wrong: escape not set again"),
]


def ensure_runs():
    D = {}
    for impl, mode in RUNS:
        real = "cpp-fixed" if impl == "cpp" else impl
        if available(real):
            D[impl, mode] = run_reuse(real, SCENARIO, mode)
    return D


def worst(R, T, k, names=None, cpp=False):
    o = compare(config(R, k), config(T, k), FLOOR, cpp)

    def picked(n):
        return names is None or n.split()[0] in names

    if any(picked(n) for n in mismatches(o)):
        return np.inf
    return max(
        [IDENT] + [d for d, n in o["flux"] + o["timescale"] if picked(n)]
    )


def worsts(D, impl, mode, names=None):
    if impl == "cpp":
        return [
            worst(D[impl, mode], D["mojo-am3", "reused"], k, names, cpp=True)
            for k in range(N_CONFIGS)
        ]
    return [
        worst(D["mojo", "fresh"], D[impl, mode], k, names)
        for k in range(N_CONFIGS)
    ]


def settings(c):
    def power(x):
        digits, exponent = f"{x:e}".split("e")
        factor = "" if float(digits) == 1 else rf"{float(digits):g} \times "
        return (
            "0$" if x == 0 else rf"{factor}10^{{{int(exponent)}}}$ cm$^{{-3}}$"
        )

    crossings = lambda x: ("" if x == 1 else rf"{x:g}\,") + "R/c$"
    return "\n".join(
        (
            f"$B = {c['B']:g}$ G",
            r"$t_\mathrm{esc} = " + crossings(c["t_esc"]),
            r"$t_\mathrm{exp} = " + crossings(c["t_exp"]),
            r"$n_\mathrm{p} = " + power(c["n_pp"]),
            r"$\Delta t = " + crossings(c["dt"]),
        )
    )


def plot_runs(D):
    F, U, CP = D["mojo", "fresh"], D["mojo", "reused"], D.get(("cpp", "reused"))
    fig, axes = plt.subplots(
        2,
        N_CONFIGS,
        figsize=(WIDTH, 3.5),
        sharex=True,
        sharey="row",
        layout="constrained",
        gridspec_kw=dict(height_ratios=[1.45, 1]),
    )
    peaks = []
    for k in range(N_CONFIGS):
        ax, axd = axes[0, k], axes[1, k]
        E = F[f"{k}/get_egrid_photons"]
        f = F[f"{k}/get_photons"]
        peaks.append(np.max(E * f))
        ax.loglog(E, E * f, **BAND, label=FRESH)
        # The first run has no run before it, so nothing can go wrong in it.
        for impl, mode, colour, _, name in WRONG if k > 0 else ():
            x = D[impl, mode][f"{k}/get_photons"]
            peaks.append(np.max(E * x))
            ax.loglog(E, E * x, color=colour, lw=0.9, label=name)
            axd.plot(
                E, np.minimum(rel(f, x, E), OFF_SCALE), color=colour, lw=0.9
            )
        ax.loglog(
            E,
            E * U[f"{k}/get_photons"],
            color=C_MOJO,
            lw=1.1,
            ls=(0, (3, 1.6)),
            label=REUSED,
        )
        again = " (as run 1)" if k == N_CONFIGS - 1 else ""
        ax.set_title(f"({'abcd'[k]})  run {k + 1}{again}")
        ax.text(
            0.5,
            0.05,
            settings(CONFIGS[k]),
            transform=ax.transAxes,
            ha="center",
            va="bottom",
            fontsize=SMALL,
            linespacing=1.3,
        )
        # The C++ code has only AM3's processes, so the figure compares
        # mojo-am3 with it.
        if CP is not None:
            axd.plot(
                E,
                rel(
                    CP[f"{k}/get_photons"],
                    D["mojo-am3", "reused"][f"{k}/get_photons"],
                    E,
                ),
                color=C_CPP,
                lw=0.6,
                label=CPP,
            )
        for getter, grid in SPECIES:
            Eg = F[f"{k}/{grid}"]
            axd.plot(
                Eg,
                np.minimum(
                    rel(F[f"{k}/{getter}"], U[f"{k}/{getter}"], Eg), OFF_SCALE
                ),
                ls="none",
                marker="o",
                ms=1.4,
                color=C_MOJO,
                label=REUSED_ALL,
            )
        deviation_axis(axd, POWERS, OFF_POWER)
        axd.set_xlabel(E_LABEL)
    # The axis starts at the floor of the comparison for the faintest run, and
    # it holds the wrong runs, which are brighter.
    axes[0, 0].set_ylim(min(peaks) * FLOOR, max(peaks) * 10)
    decades(axes[0, 0].yaxis)
    decades(axes[1, 0].xaxis)
    axes[0, 0].set_ylabel(E2_LABEL)
    axes[1, 0].set_ylabel("deviation")
    fig.align_ylabels()
    # The second run has every line. The species share one entry, and the wrong
    # runs have theirs from the upper row.
    key = {}
    for ax in axes[:, 1]:
        for line, name in zip(*ax.get_legend_handles_labels()):
            key.setdefault(name, line)
    names = [
        name
        for name in (FRESH, REUSED, *(w[-1] for w in WRONG), REUSED_ALL, CPP)
        if name in key
    ]
    legend_below(fig, [key[name] for name in names], names, ncol=3)
    written = save(fig, FIGS, "reuse_leptohadronic")
    plt.close(fig)
    return written


def plot_summary(D):
    fig, (ax, axt) = plt.subplots(
        1,
        2,
        figsize=(WIDTH, 2.35),
        layout="constrained",
        gridspec_kw=dict(width_ratios=[1.6, 1]),
    )
    runs = np.arange(1, N_CONFIGS + 1)
    styles = [
        ("mojo", "reused", C_MOJO, "o", REUSED),
        ("cpp", "reused", C_CPP, "s", CPP),
    ] + WRONG
    for i, (impl, mode, colour, marker, name) in enumerate(styles):
        if (impl, mode) not in D:
            continue
        w = worsts(D, impl, mode, [g for g, _ in SPECIES])
        ax.plot(
            # Side by side, equal values do not hide each other.
            runs + 0.12 * (i - 1.5),
            np.minimum(w, OFF_SCALE),
            ls="none",
            marker=marker,
            ms=4,
            mew=0,
            color=colour,
            label=name,
        )
    deviation_axis(ax, POWERS, OFF_POWER)
    ax.set_title(f"(a)  {code(SCENARIO)}")
    ax.set_xticks(runs)
    ax.set_xlabel(f"run (run {N_CONFIGS} repeats run 1)")
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(0.5, N_CONFIGS + 0.5)
    ax.set_ylabel("worst deviation")

    seconds = lambda mode, name: float(D["mojo", mode][name])
    init = code("init_kernels()")
    bars = (
        (
            seconds("fresh", "__init_s"),
            BAND["color"],
            f"{init}, {N_CONFIGS} calls",
        ),
        (seconds("reused", "__init_s"), C_MOJO, f"{init}, 1 call"),
        (
            seconds("reused", "__evolve_s"),
            tint(C_MOJO, 0.35),
            f"evolving the {N_CONFIGS} runs",
        ),
    )
    for i, (t, colour, name) in enumerate(bars):
        axt.bar(i, t, 0.9, color=colour, label=name)
        axt.annotate(
            f"{t:.2f}",
            (i, t),
            (0, 1.5),
            textcoords="offset points",
            ha="center",
            fontsize=SMALL,
        )
    axt.set_title(f"(b)  time for the {N_CONFIGS} runs")
    axt.set_xticks([1], [code(SCENARIO)])
    axt.tick_params(axis="x", length=0)
    axt.set_xlim(-1.2, 3.2)
    # Above the bars, there is room for the legend.
    axt.set_ylim(0, max(t for t, *_ in bars) * 1.9)
    axt.set_ylabel("time [s]")
    even_rows(axt.legend(loc="upper right", borderaxespad=0.5))
    legend_below(fig, *ax.get_legend_handles_labels(), ncol=4, handlelength=1.2)
    written = save(fig, FIGS, "reuse_summary")
    plt.close(fig)
    return written


def main():
    D = ensure_runs()
    written = plot_runs(D) + plot_summary(D)
    print(
        f"{SCENARIO}: worst relative difference from re-initialising "
        "(all getters;\nam3_mojo without the added processes against the C++ "
        "AM3, which has only AM3's):"
    )
    for i, m in RUNS[1:]:
        if (i, m) in D and i != "mojo-am3":
            print(
                f"  {i:4s} {m:16s} "
                + "  ".join(
                    "identical" if x == IDENT else f"{x:9.1e}"
                    for x in worsts(D, i, m)
                )
            )
    print("figures:\n  " + "\n  ".join(written))


if __name__ == "__main__":
    main()
