"""Effect of the added processes on the neutrinos and photons of
leptohadronic_all: am3_mojo with them (the default) and without them
(`mojo-am3`, AM3's physics).

The broken lines are the components of the default run. In each panel but that
of the three flavors, they add up to the total, except those that are a part of
other lines:
  * The neutrinos of the bottom hadrons are a part of those of the charm
    hadrons of pp collisions.
  * The neutrinos of gamma gamma -> hadrons are a part of those of the
    gamma-gamma origin.
  * The neutrinos of the protons below 11 GeV are a part of those of pp
    collisions.
  * The photons of the Dalitz pairs are a part of those of the decays in
    p-gamma interactions and pp collisions.

The photons have two panels, because one legend for all their lines needs more
colors than a reader can tell apart. The first panel splits all photons by the
particles and processes that make them. The second one splits the synchrotron
and inverse-Compton photons of the e+- by the origin of the e+-.

Each added process that makes particles has a line, with these exceptions:
  * The neutrons of pp collisions are in the lines of the neutron decay,
    which hold the neutrons of all origins.
  * The e+- of the decays join AM3's pairs of their origin. Only those of the
    neutrons and the pi0 have lines for the photons that they radiate.
  * The photons of the eta and hyperon decays join the pi0-decay photons of
    their origin.
  * The protons below 11 GeV make no pi0 here, because
    set_process_pp_emission_pi0_into_cascade is off. The photons of Kafexhiu
    et al. (2014) stand for the pi0 of all pp collisions.
The Coulomb losses make no particles.

The legends leave out the lines that never reach the range of their panel,
which the script prints. These are the photons of the charm hadrons and those of
the pi0 of photon-photon collisions.

Only the charm and bottom decays make nu_tau, so AM3's physics has none. The
panel of their ratio says so. The pp eta and hyperons make about as many
neutrinos, so their dotted lines lie on top of each other.

The flavor ratio has a linear axis, because the shares after oscillations lie
between 0.2 and 0.52. The nu_tau of the source (a share below 1e-5) then lie
on the zero line.

The figure has no title, because the README describes it. It takes a whole page
of a paper, with some room for the caption.

usage: python tests/plots/plot_added_processes.py
The script uses the runs cached in results/runs/ (it runs whatever is missing).
Figure: results/plots/added_processes_leptohadronic_all (.png and .pdf)
"""

import os, sys

import numpy as np
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.text import Text
from matplotlib.textpath import TextPath

sys.path.insert(
    1, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
)
from support.compare import FLOOR, significant
from support.paths import published_dir
from support.runs import cached_scenario, checkpoints
from deviation import (
    BAND,
    C_MOJO,
    E2_LABEL,
    E_LABEL,
    SMALL,
    WIDTH,
    decades,
    even_rows,
    plt,
    save,
    tint,
)

# The colors of the neutrino panels. In the photon panels, the pions, muons,
# kaons and charm hadrons keep them, and the entries hold the other colors.
# A reader must be able to tell the colors of a legend apart. So two colors of
# the default run in a legend differ by an OKLab Delta E (x 100) of at least 15.
# As protanopes and deuteranopes see them, they differ by at least 9.6 (Machado,
# Oliveira & Fernandes 2009, severity 1).
COLOURS = {
    "p-gamma pions": "#6e6800",
    "pp pions": "#6e6800",
    "gamma-gamma pions": "#6e6800",
    "p-gamma muons": "#04b7d8",
    "pp muons": "#04b7d8",
    "gamma-gamma muons": "#04b7d8",
    # This red is pinker than that of the nu_e. For protanopes, tab:red is too
    # near the pions.
    "neutron decay": "#d92d6f",
    "p-gamma kaons": "#a866fd",
    "pp kaons": "#a866fd",
    "p-gamma eta": "#8f0161",
    "pp eta": "#8f0161",
    "pp hyperons": "#2401f7",
    "p-gamma charm": "#bd8c00",
    "pp charm": "#bd8c00",
    # These three are the free colors of the neutrino legend that are neither
    # near black nor too pale for a thin line.
    "pp bottom": "#5a2d00",
    "pp low energy": "#5a00a5",
    "gamma-gamma hadrons": "#d28796",
}
# The dashes and dots are longer than those of matplotlib, which merge into a
# line at the width of these lines.
DASHED, DOTTED, DASH_DOT = (
    (0, (4, 1.6)),
    (0, (1.2, 1.6)),
    (0, (5, 1.6, 1.2, 1.6)),
)
ORIGIN_LS = {"pp": DOTTED, "gamma-gamma": DASH_DOT}
# An entry of the photon legends has one line or several, each with its style.
# The words of the entry name them in this order.
STYLES = (DASHED, DOTTED, DASH_DOT)
# No other line has this style of a dash and two dots, so the reader can tell
# the lines after oscillations apart.
OSCILLATED = (4, 1.5, 1, 1.5, 1, 1.5)
ORIGINS = {
    "p-gamma": "photopion",
    "pp": "proton_proton",
    "gamma-gamma": "gamma_gamma",
}
# The nu_tau have the color of their parents, the charm hadrons.
FLAVOURS = {
    "electron": ("#d62728", "e"),
    "muon": (C_MOJO, r"\mu"),
    "tau": ("#bd8c00", r"\tau"),
}
THIN, TOTAL = 0.8, dict(color=C_MOJO, lw=1.2)
NU = lambda a: rf"$\nu_{a} + \bar{{\nu}}_{a}$"
PG, PP = r"$\mathrm{p}\gamma$", "pp"
EE = r"\mathrm{e}^{+}\mathrm{e}^{-}"
N_DECAY = r"$\mathrm{n} \to \mathrm{p}\,\mathrm{e}^{-}\bar{\nu}_e$"
NU_XLIM, GAMMA_XLIM, YLIM = (1e3, 5e19), (2e-7, 5e19), (1e4, 1e16)

# The layout in inches, from the upper left corner of the figure. The panels
# form a grid with one gap in both directions. The panels of a row share their
# y axes, so the numbers stand only at the left end of the row. The ratio of the
# photons alone has another scale than the panel to its left. So its numbers
# stand at the right end, which leaves the grid even.
HEIGHT = 7.91
LEFT, RIGHT, GAP = 0.47, WIDTH - 0.38, 0.1
PANEL = (RIGHT - LEFT - 2 * GAP) / 3
COLUMNS = [LEFT + i * (PANEL + GAP) for i in range(3)]
ROWS, SPECTRUM, RATIO = (0.45, 3.72), 1.45, 0.52
LEGENDS = [y + SPECTRUM + GAP + RATIO + 0.37 for y in ROWS]

SCENARIO = "leptohadronic_all"
# The origins of the e+-. The getters of the photons have these names. The
# magnetic, double and Dalitz pairs are a part of AM3's origins.
PAIRS = (
    "injected_electrons",
    "bethe_heitler_pairs",
    "annihilation_pairs",
    "photo_pion_pairs",
    "proton_proton_pairs",
    "triplet_pairs",
    "target_gas_pairs",
    "neutron_decay_electrons",
)


def style(process):
    return dict(
        color=COLOURS[process],
        lw=THIN,
        ls=ORIGIN_LS.get(process.split()[0], DASHED),
    )


def lines_of(entries):
    """The lines of the entries of a photon legend. An entry has a label, a
    color, and its lines by style."""
    return [
        (dict(color=colour, lw=THIN, ls=ls), line)
        for _, colour, lines in entries
        for ls, line in lines.items()
    ]


def key_of(entries, E, columns=()):
    """The entries for a photon legend. Each of the styles in `columns` has a
    column of its own. The reader does not look for a line that the panel does
    not show, so the legend leaves it out."""
    key = []
    for label, colour, lines in entries:
        if all(np.max(E * line) < YLIM[0] for line in lines.values()):
            print(f"below the range of the panel: {label}")
            continue
        samples = tuple(
            Line2D(
                [], [], color=colour, lw=THIN, ls=ls if ls in lines else "none"
            )
            for ls in columns or lines
        )
        key.append((samples, label))
    return key


def axes_at(fig, x, y, height):
    return fig.add_axes(
        (x / WIDTH, 1 - (y + height) / HEIGHT, PANEL / WIDTH, height / HEIGHT)
    )


class Heading:
    """It draws a string in the place of a sample. So a heading starts where the
    samples of its column start."""

    def legend_artist(self, legend, text, size, box):
        artist = Text(0, 0, text, size=size)
        box.add_artist(artist)
        # A legend makes room for a sample, not for a longer text.
        box.width = TextPath((0, 0), text, size).get_extents().x1
        return artist


def heading(text):
    """An entry with the text in the place of a sample, and without a label."""
    return text, ""


def legend_at(fig, x, y, entries, width=0, **kw):
    """A box with the entries, each a (line, label) or a heading. Its upper left
    corner is at x and y. Without a width, the box is as wide as the entries."""
    legend = fig.legend(
        *zip(*entries),
        mode="expand" if width else None,
        **{
            "loc": "upper left",
            "bbox_to_anchor": (x / WIDTH, 1 - y / HEIGHT, width / WIDTH, 0),
            "handlelength": 2.2,
            "labelspacing": 0,
            "borderaxespad": 0,
            "handler_map": {
                tuple: HandlerTuple(ndivide=None, pad=0.4),
                str: Heading(),
            },
            **kw,
        },
    )
    even_rows(legend)


def spectrum_panel(ax, axr, E, f, am3, comps):
    if np.any(am3 > 0):
        ax.plot(E, E * am3, **BAND)
        sig = significant(am3, FLOOR, E) & (am3 > 0)
        r = np.where(sig, f / np.where(sig, am3, 1.0), np.nan)
        axr.axhline(1, color="k", lw=0.5)
        axr.plot(E, r, **TOTAL)
    else:
        axr.text(
            0.5,
            0.5,
            "none without the added processes",
            transform=axr.transAxes,
            ha="center",
            va="center",
        )
    ax.plot(E, E * f, **TOTAL)
    for line, comp in comps:
        ax.plot(E, E * comp, **line)


def shares(phis, E):
    tot = sum(phis.values())
    sig = significant(tot, FLOOR, E) & (tot > 0)
    return {
        fl: np.where(sig, phi / np.where(sig, tot, 1.0), np.nan)
        for fl, phi in phis.items()
    }


def flavour_panel(ax, axr, E, f, am3, oscillated):
    fs, am3s, osc = shares(f, E), shares(am3, E), shares(oscillated, E)
    # The wide lines come first, so that they hide no thin line.
    for fl, (colour, _) in FLAVOURS.items():
        if np.any(am3[fl] > 0):
            line = dict(BAND, color=tint(colour, 0.35))
            ax.plot(E, E * am3[fl], **line)
            axr.plot(E, am3s[fl], **line)
    for k, (fl, (colour, _)) in enumerate(FLAVOURS.items()):
        ax.plot(E, E * f[fl], color=colour, lw=TOTAL["lw"])
        axr.plot(E, fs[fl], color=colour, lw=TOTAL["lw"])
        after = dict(color=colour, lw=THIN)
        # After oscillations, the three fluxes differ by up to a factor of
        # 2.4, and by at most 12 % from 1e9 to 1e15 eV. On this axis, their
        # lines lie on top of each other there and close together elsewhere.
        # So each flavor draws its dash and two dots in its own third of a
        # longer period, and all three show.
        period = sum(OSCILLATED)
        apart = OSCILLATED[:-1] + (OSCILLATED[-1] + 2 * period,)
        ax.plot(E, E * oscillated[fl], ls=(period * k, apart), **after)
        axr.plot(E, osc[fl], ls=(0, OSCILLATED), **after)
    axr.set_ylim(-0.04, 1.12)
    axr.set_yticks([0, 1 / 3, 2 / 3, 1], ["0", "1/3", "2/3", "1"])
    # At this place, the label is clear of the lines.
    axr.text(
        0.51,
        0.9,
        r"$f_e + \,f_\mu + \,f_\tau = 1$",
        transform=axr.get_yaxis_transform(),
        ha="center",
        va="center",
    )
    return [
        *(
            (
                Line2D([], [], color=colour, lw=TOTAL["lw"]),
                NU(a) + ("" if np.any(am3[fl] > 0) else " (none in AM$^3$)"),
            )
            for fl, (colour, a) in FLAVOURS.items()
        ),
        (
            tuple(
                Line2D([], [], **dict(BAND, color=tint(colour, 0.35)))
                for fl, (colour, _) in FLAVOURS.items()
                if np.any(am3[fl] > 0)
            ),
            "without the added processes",
        ),
        (
            Line2D([], [], color="k", lw=THIN, ls=(0, OSCILLATED)),
            "after oscillations",
        ),
    ]


def main():
    out = published_dir("plots")  # (before the runs, to stop a variant early)
    F = cached_scenario("mojo", SCENARIO)
    A = cached_scenario("mojo-am3", SCENARIO)
    st = f"{checkpoints(F)[-1]:06d}"
    g = lambda d, name: d[f"{st}/{name}"]
    nu_e = lambda d, c="": (
        g(d, f"get_electron_neutrinos{c}")
        + g(d, f"get_electron_anti_neutrinos{c}")
    )
    nu_mu = lambda d, c="": (
        g(d, f"get_muon_neutrinos{c}") + g(d, f"get_muon_anti_neutrinos{c}")
    )
    nu_tau_of = lambda d, c: (
        g(d, f"get_tau_neutrinos{c}") + g(d, f"get_tau_anti_neutrinos{c}")
    )  # (no total getter)
    nu_tau = lambda d: (
        nu_tau_of(d, "_charm_decay_photopion")
        + nu_tau_of(d, "_charm_decay_proton_proton")
    )

    def parents(nu, *names, origins=("p-gamma", "pp")):
        return [
            (
                style(f"{o} {n}"),
                nu(F, f"_{n.removesuffix('s')}_decay_{ORIGINS[o]}"),
            )
            for n in names
            for o in origins
        ]

    # Each of these lines holds all neutrinos of a process: those of its pions
    # and of their muons, or of all decays of the bottom hadrons.
    of_process = lambda nu: [
        (style("pp bottom"), nu(F, "_bottom_decay_proton_proton")),
        (style("gamma-gamma hadrons"), nu(F, "_gamma_gamma_hadrons")),
        (style("pp low energy"), nu(F, "_proton_proton_low_energy")),
    ]
    # The photon-photon collisions make pions and muons only, so these parents
    # have all three origins.
    all_origins = ("p-gamma", "pp", "gamma-gamma")
    at_once = lambda nu: (
        parents(nu, "eta") + parents(nu, "hyperons", origins=("pp",))
    )
    syn = lambda name: g(F, f"get_photons_{name}_syn")
    ic = lambda name: g(F, f"get_photons_{name}_compton")
    syn_ic = lambda name, d=F: g(d, f"get_photons_{name}_syn_compton")
    radiation = lambda name: {DASHED: syn(name), DOTTED: ic(name)}
    # With the added processes, the inverse Compton of the slow e+- is not in
    # AM3's components, but a component of its own.
    slow = lambda d: g(d, "get_photons_slow_electron_compton")
    pair_photons = lambda d: sum(syn_ic(name, d) for name in PAIRS) + slow(d)
    photon_entries = [
        (
            rf"$\mathrm{{e}}^{{\pm}}$: syn., IC, ${EE} \to \gamma\gamma$",
            "#f00069",
            {
                DASHED: sum(syn(name) for name in PAIRS),
                DOTTED: sum(ic(name) for name in PAIRS) + slow(F),
                DASH_DOT: g(F, "get_photons_pair_annihilation"),
            },
        ),
        ("protons: syn., IC", "#78001e", radiation("protons")),
        (
            r"$\pi^{\pm}$: syn., IC",
            COLOURS["p-gamma pions"],
            radiation("pions"),
        ),
        (
            r"$\mu^{\pm}$: syn., IC",
            COLOURS["p-gamma muons"],
            radiation("muons"),
        ),
        ("kaons: syn., IC", COLOURS["p-gamma kaons"], radiation("kaons")),
        (
            "charm hadrons: syn., IC",
            COLOURS["p-gamma charm"],
            radiation("charm"),
        ),
        (
            r"$\pi^0$ decays: in " + PG + ", in " + PP,
            "#4b0096",
            {
                DASHED: g(F, "get_photons_pi0_decay_photopion"),
                DOTTED: g(F, "get_photons_pi0_decay_proton_proton"),
            },
        ),
        (
            r"$\pi^0$ decays: in $\gamma\gamma$",
            "#4b0096",
            {DASH_DOT: g(F, "get_photons_pi0_decay_gamma_gamma")},
        ),
    ]
    gas_entries = [
        (
            "bremsstrahlung",
            "k",
            {DASHED: g(F, "get_photons_bremsstrahlung")},
        ),
        (
            "Compton scattering",
            "k",
            {DOTTED: g(F, "get_photons_gas_compton")},
        ),
        (
            r"$\mathrm{e}^{+}$ annihilation,",  # (its label has a second row)
            "k",
            {DASH_DOT: g(F, "get_photons_gas_annihilation")},
        ),
    ]
    decays = COLOURS["p-gamma muons"]
    pair_entries = [
        (
            rf"$\gamma\gamma \to {EE}$",
            "k",
            # AM3's component holds the magnetic and double pairs too. It also
            # holds the e+- of the decays after photon-photon collisions.
            {
                DASHED: syn_ic("annihilation_pairs")
                - syn_ic("magnetic_pairs")
                - syn_ic("double_pairs")
            },
        ),
        (
            r"$\gamma\gamma \to 2\mathrm{e}^{+}2\mathrm{e}^{-}$",
            "#b67000",
            {DASHED: syn_ic("double_pairs")},
        ),
        (
            rf"$\gamma \to {EE}$ in the magnetic field",
            "#5a00a5",
            {DASHED: syn_ic("magnetic_pairs")},
        ),
        (
            rf"$\mathrm{{e}}^{{\pm}}\gamma \to \mathrm{{e}}^{{\pm}}{EE}$",
            "#0c6422",
            {DASHED: syn_ic("triplet_pairs")},
        ),
        (
            r"$\gamma$ in the target gas",
            "#1cba64",
            {DASHED: syn_ic("target_gas_pairs")},
        ),
        (
            rf"$\mathrm{{p}}\gamma \to \mathrm{{p}}\,{EE}$",
            "#691e4b",
            {DASHED: syn_ic("bethe_heitler_pairs")},
        ),
        (
            "decays in " + PG + " interactions",
            decays,
            {DASHED: syn_ic("photo_pion_pairs")},
        ),
        (
            "decays in " + PP + " collisions",
            decays,
            {DOTTED: syn_ic("proton_proton_pairs")},
        ),
        (
            rf"of these, $\pi^0 \to {EE}\gamma$",
            decays,
            {DASH_DOT: syn_ic("pion_dalitz_pairs")},
        ),
        (
            N_DECAY,
            "#d92d6f",
            {DASHED: syn_ic("neutron_decay_electrons")},
        ),
        (
            r"injected $\mathrm{e}^{-}$",
            "#0000f0",
            {DASHED: syn_ic("injected_electrons")},
        ),
        (
            r"slow ($\gamma_\mathrm{e} < 10$) and cold $\mathrm{e}^{\pm}$, IC",
            "#8d6cff",
            {DASHED: slow(F)},
        ),
    ]
    spectra = [
        # (the pion decays make no nu_e)
        (
            NU("e"),
            "get_egrid_neutrinos",
            nu_e,
            parents(nu_e, "muons", origins=all_origins)
            + [
                (
                    style("neutron decay"),
                    g(F, "get_electron_anti_neutrinos_neutron_decay"),
                )
            ]
            + parents(nu_e, "kaons")
            + at_once(nu_e)
            + parents(nu_e, "charm")
            + of_process(nu_e),
        ),
        (
            NU(r"\mu"),
            "get_egrid_neutrinos",
            nu_mu,
            parents(nu_mu, "pions", "muons", origins=all_origins)
            + parents(nu_mu, "kaons")
            + at_once(nu_mu)
            + parents(nu_mu, "charm")
            + of_process(nu_mu),
        ),
        (
            NU(r"\tau"),
            "get_egrid_neutrinos",
            nu_tau,
            parents(nu_tau_of, "charm") + of_process(nu_tau_of)[:1],
        ),
        (
            r"$\gamma$",
            "get_egrid_photons",
            lambda d: g(d, "get_photons"),
            lines_of(photon_entries + gas_entries),
        ),
        (
            r"$\gamma$ of $\mathrm{e}^{\pm}$ (syn. and IC)",
            "get_egrid_photons",
            pair_photons,
            lines_of(pair_entries),
        ),
    ]
    fig = plt.figure(figsize=(WIDTH, HEIGHT))

    def panel(i, title, xlim, ratio="with/without"):
        """The panel i of the figure, with its axis of ratios below it."""
        x, y = COLUMNS[i % 3], ROWS[i // 3]
        ax = axes_at(fig, x, y, SPECTRUM)
        axr = axes_at(fig, x, y + SPECTRUM + GAP, RATIO)
        for a in (ax, axr):
            a.set(xscale="log", xlim=xlim)
            decades(a.xaxis, 4.4)
            a.tick_params(labelleft=i % 3 == 0)
        ax.set(yscale="log", ylim=YLIM)
        decades(ax.yaxis)
        ax.set_title(f"({'abcdef'[i]})  {title}")
        ax.tick_params(labelbottom=False)
        axr.set_xlabel(E_LABEL)
        if i % 3 == 0:
            ax.set_ylabel(E2_LABEL)
            axr.set_ylabel(ratio, fontsize=SMALL)
            # The labels of both axes stand in one line.
            for a in (ax, axr):
                a.yaxis.set_label_coords(-0.3 / PANEL, 0.5)
        elif i == 5:
            # This axis is also that of panel 4.
            axr.tick_params(labelright=True)
            axr.yaxis.set_label_position("right")
            axr.set_ylabel(ratio, fontsize=SMALL)
        return ax, axr

    # Panel 3 shows all flavors.
    for i, (title, grid, total, comps) in zip((0, 1, 2, 4, 5), spectra):
        neutrinos = grid == "get_egrid_neutrinos"
        ax, axr = panel(i, title, NU_XLIM if neutrinos else GAMMA_XLIM)
        spectrum_panel(ax, axr, g(F, grid), total(F), total(A), comps)
        if neutrinos:
            axr.set(yscale="log", ylim=(0.4, 6e5), yticks=[1, 1e2, 1e4])
        else:
            # From about 1e16 eV on, the pairs in the magnetic field absorb the
            # photons. The line of all photons leaves the panel at 1.2e16 eV,
            # that of the photons of the e+- at 2.6e15 eV. At 2e16 eV, both
            # ratios are 0.01. An axis down to the end of the lines hides the
            # changes of a few percent at the other energies.
            axr.set(ylim=(0.885, 1.055), yticks=[0.9, 0.95, 1])
    ax, axr = panel(
        3, "all neutrino flavors", NU_XLIM, r"flavor ratio $f_\alpha$"
    )
    flavours = lambda d: {
        "electron": nu_e(d),
        "muon": nu_mu(d),
        "tau": nu_tau(d),
    }
    # The cached runs hold only the getters without arguments. So the script
    # mixes the flavors as the getters with oscillated=True do
    # (test_every_neutrino_getter_takes_oscillated in
    # tests/unit/test_added_processes.py).
    P = g(F, "get_neutrino_oscillation_probabilities").reshape(3, 3)
    at_source = flavours(F)
    oscillated = {
        fl: sum(P[a, b] * at_source[other] for a, other in enumerate(FLAVOURS))
        for b, fl in enumerate(FLAVOURS)
    }
    flavour_key = flavour_panel(
        ax,
        axr,
        g(F, "get_egrid_neutrinos"),
        flavours(F),
        flavours(A),
        oscillated,
    )

    key = lambda label, **line: (Line2D([], [], **line), label)
    colour = lambda process: dict(color=COLOURS[process], lw=2)
    black = lambda ls: dict(color="k", lw=THIN, ls=ls)
    legend_at(
        fig,
        (LEFT + RIGHT) / 2,
        0.02,
        [
            key("without the added processes (as AM$^3$)", **BAND),
            key("am3_mojo (with them, the default)", **TOTAL),
        ],
        loc="upper center",
        ncol=2,
    )
    # The legend of the panels (a) to (c) has four columns of four rows.
    legend_at(
        fig,
        LEFT,
        LEGENDS[0],
        [
            heading("color: neutrinos from"),
            key(r"$\pi^{\pm}$ decays", **colour("p-gamma pions")),
            key(r"$\mu^{\pm}$ decays", **colour("p-gamma muons")),
            key(N_DECAY, **colour("neutron decay")),
            key("kaon decay chains", **colour("p-gamma kaons")),
            key(r"$\eta$ decay chains", **colour("p-gamma eta")),
            key("hyperon decay chains", **colour("pp hyperons")),
            key("charm decay chains", **colour("p-gamma charm")),
            heading("line: made in"),
            key(PG + " interactions", **black(DASHED)),
            key(PP + " collisions", **black(DOTTED)),
            key(
                r"$\gamma\gamma \to \mu^{+}\mu^{-}$, $\pi^{+}\pi^{-}$, hadrons",
                **black(DASH_DOT),
            ),
            heading("parts of these lines"),
            key("bottom decay chains, " + PP, **style("pp bottom")),
            key("protons below 11 GeV, " + PP, **style("pp low energy")),
            key(
                r"$\gamma\gamma \to \mathrm{hadrons}$",
                **style("gamma-gamma hadrons"),
            ),
        ],
        width=RIGHT - LEFT,
        ncol=4,
    )
    # Each of the others is as wide as the panel above it.
    E, y = g(F, "get_egrid_photons"), LEGENDS[1]
    legend_at(fig, COLUMNS[0], y, flavour_key, width=PANEL)
    legend_at(
        fig,
        COLUMNS[1],
        y,
        [
            heading("syn.: synchrotron,"),
            heading("IC: inverse Compton"),
            *key_of(photon_entries, E, STYLES),
            heading("target gas:"),
            *key_of(gas_entries, E, STYLES),
            key(r"also on cold $\mathrm{e}^{-}$", ls="none"),
        ],
        width=PANEL,
        # (long enough for a sample of each style)
        handlelength=5.5,
    )
    legend_at(
        fig,
        COLUMNS[2],
        y,
        [
            heading(r"origin of the $\mathrm{e}^{\pm}$"),
            *key_of(pair_entries, E),
        ],
        width=PANEL,
    )
    written = save(fig, out, f"added_processes_{SCENARIO}")
    print("\n".join(written))


if __name__ == "__main__":
    main()
