"""The style that the figures share, and the deviation that they plot.

The figures are for a paper with one column of text. Each one takes the full
text width at its true size, so the text and the lines print at the sizes that
this module and the scripts give in points. Include the PDFs without scaling.

The labels are matplotlib mathtext, with upright Latin particle symbols as in
the README."""

import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.offsetbox import DrawingArea
from matplotlib.ticker import FixedLocator, NullFormatter

from support.compare import FLOOR, checked, two_sided

# The text width of the paper in inches (160 mm). The layouts also fit widths
# from 6.2 to 7.0 inches.
WIDTH = 6.3
SMALL = 7.5  # the smallest text, in points

plt.rcParams.update(
    {
        # The STIX fonts come with matplotlib, so every computer draws the
        # same figures. They match the Times of many papers, and they are
        # narrow, so the text stays large.
        "font.family": "STIXGeneral",
        "mathtext.fontset": "stix",
        "font.size": 8,
        "axes.titlesize": 8,
        "legend.fontsize": SMALL,
        # Journals reject Type 3 fonts, which matplotlib embeds by default.
        "pdf.fonttype": 42,
        "axes.linewidth": 0.6,
        "axes.labelpad": 2,
        "axes.titlepad": 4,
        "lines.linewidth": 1.0,
        "lines.markeredgewidth": 0.6,
        # A wide line ends at its last point too. So all samples of a legend
        # have the same length, and none touches the box.
        "lines.solid_capstyle": "butt",
        "grid.color": "0.9",
        "grid.linewidth": 0.4,
        "axes.axisbelow": True,
        # Each legend has a box with the square corners of the axes. Its line is
        # thinner and gray, so that the panels stand out more than the boxes.
        "legend.fancybox": False,
        "legend.edgecolor": "0.5",
        "legend.framealpha": 1,
        "patch.linewidth": 0.5,
        "legend.borderpad": 0.5,
        "legend.columnspacing": 1.6,
        "legend.handlelength": 2.4,
        "legend.handletextpad": 0.6,
        "legend.labelspacing": 0.15,
        "figure.constrained_layout.h_pad": 0.03,
        # The PDF puts the y labels a little further out than the PNG does.
        "figure.constrained_layout.w_pad": 0.035,
        # The PNG has the 300 dots per inch that journals ask for.
        "figure.dpi": 300,
    }
)
# With ticks on all four sides, the reader needs no grid to read a spectrum.
for axis, side in (("xtick", "top"), ("ytick", "right")):
    plt.rcParams.update(
        {
            f"{axis}.direction": "in",
            f"{axis}.{side}": True,
            f"{axis}.major.size": 3.5,
            f"{axis}.minor.size": 1.8,
            f"{axis}.major.width": 0.6,
            f"{axis}.minor.width": 0.4,
            f"{axis}.major.pad": 2.5,
        }
    )

# These two have the same color in every figure: am3_mojo, and the result that a
# figure compares it with. That one is a wide band behind the other lines.
C_MOJO = "#0072b2"
BAND = dict(color="0.72", lw=2.8)
E2_LABEL = r"$E^2\,dN/(dE\,dV)$ [eV cm$^{-3}$]"
E_LABEL = r"$E$ [eV]"

IDENT = 1e-18  # The log axes draw bitwise-identical values at this value.


def rel(ref, x, E=None):
    out = np.full(ref.shape, np.nan)
    sig = checked(ref, x, FLOOR, E)
    out[sig] = two_sided(ref[sig], x[sig])
    return np.where(out == 0.0, IDENT, out)


def tint(color, share):
    """The color mixed with white. Unlike a transparent color, it looks the
    same over every other line, and in print."""
    return tuple(1 - share * (1 - c) for c in to_rgb(color))


def decades(axis, most=3.6):
    """Matplotlib leaves out the minor ticks of a long log axis. This function
    puts one at each decade, and the labels so far apart that they do not
    touch."""
    lo, hi = np.log10(axis.get_view_interval())
    step = next(s for s in range(1, 99) if (hi - lo) / s <= most)
    first = int(np.ceil(lo - 1e-9))
    every = np.arange(first, int(np.floor(hi + 1e-9)) + 1)
    axis.set_major_locator(FixedLocator(10.0 ** every[every % step == 0]))
    axis.set_minor_locator(FixedLocator(10.0 ** every[every % step != 0]))
    axis.set_minor_formatter(NullFormatter())


def code(name):
    """A name of the code, in the typewriter letters of the README."""
    return rf"$\mathtt{{{name.replace('_', chr(92) + '_')}}}$"


def deviation_axis(ax, powers, top, zero=True):
    """The two ends of the axis are no values of its log scale, so their
    ticks name them. At 0, the two codes give the same bits. From 10^top up,
    the axis shows only that a deviation is at least so large. It is infinite
    where only one of the codes has particles."""
    ax.set_yscale("log")
    ends = [IDENT] if zero else []
    ax.set_yticks(
        [*ends, *(10.0**p for p in powers), 10.0**top],
        [
            *("0" for _ in ends),
            *(f"$10^{{{p}}}$" for p in powers),
            rf"$\geq\!10^{{{top}}}$",
        ],
    )
    lowest = -16 if zero else powers[0] - 1
    ax.set_yticks(
        [10.0**p for p in range(lowest, top) if p not in powers], minor=True
    )
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_ylim(IDENT / 8 if zero else 10.0**lowest / 2, 10.0 ** (top + 0.9))
    ax.grid(axis="y")
    if not zero:
        return
    # The gap in the frame shows that the scale does not go down to 0.
    gap = [10.0**-17.3, 10.0**-16.7]
    for x in (0, 1):
        at = dict(transform=ax.get_yaxis_transform(), clip_on=False)
        ax.plot([x, x], gap, color="w", lw=1.6, zorder=5, **at)
        stroke = dict(marker=[(-1, -0.4), (1, 0.4)], ms=4.5, mew=0.6)
        ax.plot([x, x], gap, ls="none", color="k", zorder=6, **stroke, **at)


def even_rows(legend):
    """matplotlib fits each row of a legend to its own text. So the rows of two
    columns are not in line, and a legend is longer in the PDF, which rounds
    the heights up. This function gives every row the height of a text with a
    superscript."""
    for sample in legend.findobj(DrawingArea):
        sample.height, sample.ydescent = 1.2 * SMALL, 0.27 * SMALL


def legend_below(fig, handles, labels, **kw):
    """The legend of the figure, below the panels and as wide as all of them."""
    legend = fig.legend(
        handles,
        labels,
        loc="outside lower center",
        mode="expand",
        borderaxespad=0,
        **kw,
    )
    even_rows(legend)
    # The layout leaves room for a legend only while the legend has no place of
    # its own. So the layout comes first, and the panels then stay in place.
    fig.draw_without_rendering()
    fig.set_layout_engine("none")
    places = [ax.get_position() for ax in fig.axes]
    left, right = min(p.x0 for p in places), max(p.x1 for p in places)
    bottom = 0.02 / fig.get_figheight()  # (room for the line of the box)
    legend.set_bbox_to_anchor((left, bottom, right - left, 1))


def save(fig, outdir, name):
    """The README shows the PNG, and a paper takes the PDF. The function keeps
    the size of the figure. If it cut the margins off (bbox_inches="tight"),
    each figure would have another width, and a paper would scale the text of
    each one differently."""
    paths = [os.path.join(outdir, name + ext) for ext in (".png", ".pdf")]
    for path in paths:
        fig.savefig(path)
    return paths
