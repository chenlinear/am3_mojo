"""Plot am3_mojo against the C++ AM3, patched (with the fixes of
tests/reference/am3_fixes.patch, as in the reference tests) and original.

The original has no criterion, because am3_mojo fixes its bugs
(tests/reference/README.md).

Where only one of the two codes has particles in a bin, the deviation is
infinite. So the figures draw the deviations from OFF_SCALE up at the top tick.
A deviation of 0, the same bits in both codes, is at the bottom tick.

The figures have no titles, because the README describes them.

usage: python tests/plots/plot_spectra.py
The script uses the runs that the reference tests cache in results/runs/ (it
runs whatever is missing).
Figures: results/plots/spectra_<scenario>, deviation_vs_time (.png and .pdf)
"""

import os, sys

import numpy as np
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

sys.path.insert(
    1, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
)
from support.compare import FLOOR, RTOL, deviations, grid_of, kind, merged
from support.paths import published_dir
from support.runs import cached_scenario, checkpoints
from support.scenarios import SCENARIOS
from deviation import (
    BAND,
    C_MOJO,
    E2_LABEL,
    E_LABEL,
    IDENT,
    WIDTH,
    code,
    decades,
    deviation_axis,
    legend_below,
    plt,
    rel,
    save,
    tint,
)

# mojo-am3 and the C++ AM3 have no nu_tau.
SPECIES = [
    ("get_photons", "get_egrid_photons", r"$\gamma$"),
    ("get_pairs", "get_egrid_lep", r"$\mathrm{e}^{-} + \mathrm{e}^{+}$"),
    ("get_protons", "get_egrid_had", r"$\mathrm{p}$"),
    (
        "get_neutrinos",
        "get_egrid_neutrinos",
        r"$\nu_e + \bar{\nu}_e + \nu_\mu + \bar{\nu}_\mu$",
    ),
]
OFF_SCALE = 1e2
C_ORIGINAL = "#d55e00"
PALE = 0.45  # the share of the color in the lines of the first checkpoint
# The original leaves these empty where the positrons are merged into the
# electrons. It evolves only all pairs, which am3_mojo and the patched C++ split
# into these.
EMPTY_IN_ORIGINAL_IF_MERGED = ("get_electrons", "get_positrons")


def draw_criterion(ax):
    ax.axhline(RTOL, color="k", lw=0.8, ls=(0, (5, 2.5)), zorder=1.5)


def deviation_key(ls="none"):
    """The legend entries of the deviations, whose marks a line of the style
    `ls` connects."""
    mojo = dict(color=C_MOJO, marker="o", ms=2.6, ls=ls)
    original = dict(color=C_ORIGINAL, marker="x", ms=3, ls=ls)
    limit = dict(color="k", lw=0.8, ls=(0, (5, 2.5)))
    return [
        (Line2D([], [], **mojo), "am3_mojo vs. patched AM$^3$"),
        (Line2D([], [], **original), "am3_mojo vs. original AM$^3$"),
        (Line2D([], [], **limit), "criterion for patched AM$^3$"),
    ]


def worst_flux(R, T, step, original=False):
    """With `original`, the function leaves out EMPTY_IN_ORIGINAL_IF_MERGED
    where the positrons are merged, because get_pairs holds their particles.
    Without this exception, they deviate infinitely in every bin. A flux that
    T lacks or holds in another shape is an infinite deviation, because
    compare() lists it as a mismatch."""
    w = 0.0
    for k in R.files:
        if (
            k.startswith(f"{step:06d}/")
            and kind(k) == "flux"
            and not (
                original
                and k.split("/")[-1] in EMPTY_IN_ORIGINAL_IF_MERGED
                and merged(R, k)
            )
        ):
            if k not in T.files or R[k].shape != T[k].shape:
                return np.inf
            E = grid_of(R, k, R[k].size) if R[k].ndim == 1 else None
            d = deviations(R[k], T[k], FLOOR, E)
            if d:
                w = max(w, d[0])
    return max(w, IDENT)


def lines_of_codes(share):
    """The lines of the patched AM3, the original AM3 and am3_mojo. They lie on
    top of each other, so a wide, a thin and a broken line show all three."""
    return (
        dict(BAND, color=tint(BAND["color"], share)),
        dict(color=tint(C_ORIGINAL, share), lw=0.9),
        dict(color=tint(C_MOJO, share), lw=1.1, ls=(0, (3, 1.6))),
    )


def plot_scenario(sc, R, O, M, outdir):
    steps = checkpoints(R)
    first, last = steps[0], steps[-1]
    at = lambda D, step, name: D[f"{step:06d}/{name}"]
    # A scenario without hadrons has no panels for them.
    species = [s for s in SPECIES if np.any(at(R, last, s[0]) > 0)]
    fig, axes = plt.subplots(
        2,
        len(species),
        figsize=(WIDTH, 3.35),
        sharex="col",
        layout="constrained",
        gridspec_kw=dict(height_ratios=[1.45, 1]),
    )
    for c, (getter, grid, label) in enumerate(species):
        ax, axd = axes[0, c], axes[1, c]
        # The photon and e+/- grids of the original differ, because of its
        # constants.
        E, EO = at(R, last, grid), at(O, last, grid)
        ref, mojo = at(R, last, getter), at(M, last, getter)
        for step, share in ((first, PALE), (last, 1)):
            patched, original, dashed = lines_of_codes(share)
            ax.loglog(E, E * at(R, step, getter), **patched)
            ax.loglog(EO, EO * at(O, step, getter), **original)
            ax.loglog(E, E * at(M, step, getter), **dashed)
        # The axis shows the range that the reference tests check.
        pk = np.max(E * ref)
        ax.set_ylim(pk * FLOOR, pk * 10)
        decades(ax.yaxis)
        ax.set_title(f"({'abcd'[c]})  {label}")
        bins = []
        for x, d, colour, marker, ms in (
            (EO, rel(at(O, last, getter), mojo, EO), C_ORIGINAL, "x", 1.8),
            (E, rel(ref, mojo, E), C_MOJO, "o", 1.1),
        ):
            axd.plot(
                x,
                np.minimum(d, OFF_SCALE),
                ls="none",
                marker=marker,
                ms=ms,
                mew=0.45,
                color=colour,
            )
            bins.append(x[np.isfinite(d) | np.isinf(d)])
        draw_criterion(axd)
        deviation_axis(axd, (-14, -10, -6, -2), round(np.log10(OFF_SCALE)))
        # The axis covers the bins that the criterion covers.
        bins = np.concatenate(bins)
        pad = (bins.max() / bins.min()) ** 0.03
        axd.set_xlim(bins.min() / pad, bins.max() * pad)
        decades(axd.xaxis)
        axd.set_xlabel(E_LABEL)
        if c:
            axd.tick_params(labelleft=False)
    axes[0, 0].set_ylabel(E2_LABEL)
    axes[1, 0].set_ylabel(f"deviation at step {last}")
    fig.align_ylabels()
    samples = lambda share: tuple(
        Line2D([], [], **line) for line in lines_of_codes(share)
    )
    codes = ("C++ AM$^3$, patched", "C++ AM$^3$, original", "am3_mojo")
    key = [
        *zip(samples(1), codes),
        (samples(PALE), f"pale: step {first}"),
        (samples(1), f"dark: step {last}"),
        (Line2D([], [], ls="none"), ""),  # (fills the second column)
        *deviation_key(),
    ]
    legend_below(
        fig,
        *zip(*key),
        ncol=3,
        handler_map={tuple: HandlerTuple(ndivide=None, pad=0.3)},
    )
    written = save(fig, outdir, f"spectra_{sc}")
    plt.close(fig)
    return written


def main():
    outdir = published_dir("plots")
    written = []
    fig, axes = plt.subplots(
        1,
        len(SCENARIOS),
        figsize=(WIDTH, 1.9),
        sharey=True,
        layout="constrained",
    )
    for c, (ax, sc) in enumerate(zip(axes, SCENARIOS)):
        R, O, M = (
            cached_scenario("cpp-fixed", sc),
            cached_scenario("cpp", sc),
            cached_scenario("mojo-am3", sc),
        )
        written += plot_scenario(sc, R, O, M, outdir)
        steps = checkpoints(R)
        for reference, original, colour, marker, ms in (
            (R, False, C_MOJO, "o", 2.6),
            (O, True, C_ORIGINAL, "x", 3),
        ):
            ax.semilogy(
                steps,
                [
                    min(worst_flux(reference, M, s, original), OFF_SCALE)
                    for s in steps
                ],
                marker=marker,
                ms=ms,
                color=colour,
            )
        draw_criterion(ax)
        ax.set_title(f"({'abcd'[c]})  {code(sc)}")
        ax.set_xlabel("time step")
        ax.set_xlim(0, 1.08 * steps[-1])
        ax.xaxis.set_major_locator(MaxNLocator(4, steps=[1, 2, 4, 5, 10]))
        deviation_axis(
            ax, (-6, -4, -2, 0), round(np.log10(OFF_SCALE)), zero=False
        )
    axes[0].set_ylabel("worst deviation")
    legend_below(fig, *zip(*deviation_key("-")), ncol=3)
    written += save(fig, outdir, "deviation_vs_time")
    print("\n".join(written))


if __name__ == "__main__":
    main()
