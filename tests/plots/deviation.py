"""The figures' labels are matplotlib mathtext, with upright Latin particle
symbols as in the README."""

import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from support.compare import FLOOR, checked, two_sided

# The frames, ticks and lines are thick, so the reader can read them at the
# width of the README.
plt.rcParams.update(
    {
        "font.size": 15,
        # The legend needs a visible box and room for the thicker dashes.
        "legend.edgecolor": "0.5",
        "legend.handlelength": 2.5,
        "axes.linewidth": 1.5,
        "xtick.major.width": 1.5,
        "ytick.major.width": 1.5,
        "xtick.minor.width": 1.2,
        "ytick.minor.width": 1.2,
        "lines.linewidth": 2.2,
        "lines.markeredgewidth": 1.5,
    }
)

IDENT = 1e-18  # The log axes draw bitwise-identical values at this value.


def rel(ref, x, E=None):
    out = np.full(ref.shape, np.nan)
    sig = checked(ref, x, FLOOR, E)
    out[sig] = two_sided(ref[sig], x[sig])
    return np.where(out == 0.0, IDENT, out)


def save(fig, outdir, name):
    """The README shows the PNG. The PDF holds the same figure as vector
    graphics, which stay sharp at any size."""
    paths = [os.path.join(outdir, name + ext) for ext in (".png", ".pdf")]
    for path in paths:
        fig.savefig(path, dpi=130, bbox_inches="tight")
    return paths
