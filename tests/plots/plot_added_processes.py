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

Only the charm and bottom decays make nu_tau, so AM3's physics has none, and
the nu_tau panel has no ratio. The pp eta and hyperons make about as many
neutrinos, so their dotted lines lie on top of each other.

The flavor ratio has a linear axis, because the shares after oscillations lie
between 0.2 and 0.52. The nu_tau of the source (a share below 1e-5) then lie
on the zero line.

The figure has no title, because the README describes it.

usage: python tests/plots/plot_added_processes.py
The script uses the runs cached in results/runs/ (it runs whatever is missing).
Figure: results/plots/added_processes_leptohadronic_all (.png and .pdf)
"""

import os, sys

import numpy as np
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D

sys.path.insert(
    1, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
)
from support.compare import FLOOR, significant
from support.paths import published_dir
from support.runs import cached_scenario, checkpoints
from deviation import plt, save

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
    "p-gamma charm": "goldenrod",
    "pp charm": "goldenrod",
    # These three are the free colors of the neutrino legend that are neither
    # near black nor too pale for a thin line.
    "pp bottom": "#5a2d00",
    "pp low energy": "#5a00a5",
    "gamma-gamma hadrons": "#d28796",
}
ORIGIN_LS = {"pp": ":", "gamma-gamma": "-."}
# An entry of the photon legends has one line or several, each with its style.
# The words of the entry name them in this order.
STYLES = ("--", ":", "-.")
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
    "electron": ("tab:red", "e"),
    "muon": ("#1f77b4", r"\mu"),
    "tau": ("goldenrod", r"\tau"),
}
TOTAL = "#1f77b4"
WITHOUT = dict(color="k", lw=4.5, alpha=0.3)
E2_LABEL = r"$E^2\,dN/dE\,dV$" + "\n" + r"[eV cm$^{-3}$]"
E_LABEL = r"$E$ [eV]"
NU = lambda a: rf"$\nu_{a} + \bar{{\nu}}_{a}$"
WITHOUT_LABEL = r"without the added processes (as AM$^3$)"
PG, PP = r"$\mathrm{p}\gamma$", r"$\mathrm{pp}$"
GG = r"$\gamma\gamma \to \mu^{+}\mu^{-}$, $\pi^{+}\pi^{-}$, hadrons"
GG_HADRONS = r"$\gamma\gamma \to$ hadrons"
TRIPLET = (
    r"$\mathrm{e}^{\pm}\gamma \to "
    r"\mathrm{e}^{\pm}\mathrm{e}^{+}\mathrm{e}^{-}$"
)
N_DECAY = r"$\mathrm{n} \to \mathrm{p}\,\mathrm{e}^{-}\bar{\nu}_e$"
NU_XLIM, NU_YLIM = (1e3, 1e21), (1e4, 1e16)
NU_XTICKS = np.logspace(3, 21, 7)
GAMMA_XLIM, GAMMA_YLIM = (1e-7, 1e21), (1e4, 1e16)
GAMMA_XTICKS = np.logspace(-7, 21, 5)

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
        lw=1.8,
        ls=ORIGIN_LS.get(process.split()[0], "--"),
    )


def lines_of(entries):
    """The lines of the entries of a photon legend. An entry has a label, a
    color, and its lines by style."""
    return [
        (dict(color=colour, lw=1.8, ls=ls), line)
        for _, colour, lines in entries
        for ls, line in lines.items()
    ]


def key_of(entries, E):
    """The photon legend. Where an entry has several lines, each style has a
    column of its own."""
    several = any(len(lines) > 1 for _, _, lines in entries)
    key = []
    for label, colour, lines in entries:
        samples = tuple(
            Line2D(
                [], [], color=colour, lw=1.8, ls=ls if ls in lines else "none"
            )
            for ls in (STYLES if several else lines)
        )
        # Without this note, the reader looks for lines that the panel does not
        # show.
        if all(np.max(E * line) < GAMMA_YLIM[0] for line in lines.values()):
            label += " (below the range of the panel)"
        key.append((samples, label))
    return key


def legend_in(axl, entries, handlelength=1.5, **kw):
    """The layout leaves the legend out, because in the layout a wide legend
    narrows the panels. axl spans one column, because axes across columns
    widen the space between all columns."""
    axl.axis("off")
    axl.legend(
        *zip(*entries),
        loc="upper center",
        bbox_to_anchor=(0.5, 1),
        fontsize=12,
        labelspacing=0.3,
        handlelength=handlelength,
        handletextpad=0.5,
        handler_map={tuple: HandlerTuple(ndivide=None)},
        **kw,
    ).set_in_layout(False)


def spectrum_panel(ax, axr, title, E, f, am3, comps):
    pk = np.max(E * f)
    if np.any(am3 > 0):
        ax.loglog(E, E * am3, **WITHOUT)
    ax.loglog(E, E * f, color=TOTAL, lw=2.4)
    for line, comp in comps:
        ax.loglog(E, E * comp, **line)
    ax.set_ylim(pk * 1e-12, pk * 10)
    ax.set_title(title)
    ax.grid(alpha=0.25)
    sig = significant(am3, FLOOR, E) & (am3 > 0)
    if sig.any():
        r = np.where(sig, f / np.where(sig, am3, 1.0), np.nan)
        axr.axhline(1, color="k", lw=1.2)
        axr.semilogx(E, r, color=TOTAL, lw=2.2)
        if np.nanmax(r) / np.nanmin(r) > 3:
            axr.set_yscale("log")
        else:
            axr.ticklabel_format(axis="y", useOffset=False)
    else:
        axr.text(
            0.5,
            0.5,
            "no ratio: no " + r"$\nu_\tau$" + " without\nthe added processes",
            transform=axr.transAxes,
            ha="center",
            va="center",
        )
        axr.set_yticks([])
    axr.grid(alpha=0.25)
    axr.set_xlabel(E_LABEL)


def shares(phis, E):
    tot = sum(phis.values())
    sig = significant(tot, FLOOR, E) & (tot > 0)
    return {
        fl: np.where(sig, phi / np.where(sig, tot, 1.0), np.nan)
        for fl, phi in phis.items()
    }


def flavour_panel(ax, axr, E, f, am3, oscillated):
    pk = max(np.max(E * phi) for phi in f.values())
    fs, am3s, osc = shares(f, E), shares(am3, E), shares(oscillated, E)
    without = []
    for k, (fl, (colour, a)) in enumerate(FLAVOURS.items()):
        has = np.any(am3[fl] > 0)
        if has:
            line = dict(WITHOUT, color=colour)
            without += ax.loglog(E, E * am3[fl], **line)
            axr.semilogx(E, am3s[fl], **line)
        ax.loglog(
            E,
            E * f[fl],
            color=colour,
            lw=2.4,
            label=NU(a)
            + (" (default)" if has else r" (default; AM$^3$ has none)"),
        )
        axr.semilogx(E, fs[fl], color=colour, lw=2.2)
        after = dict(color=colour, lw=1.6)
        # After oscillations, the three fluxes differ by up to a factor of
        # 2.4, and by at most 12 % from 1e9 to 1e15 eV. On this axis, their
        # lines lie on top of each other there and close together elsewhere.
        # So each flavor draws its dash and two dots in its own third of a
        # longer period, and all three show.
        period = sum(OSCILLATED)
        apart = OSCILLATED[:-1] + (OSCILLATED[-1] + 2 * period,)
        ax.loglog(E, E * oscillated[fl], ls=(period * k, apart), **after)
        axr.semilogx(E, osc[fl], ls=(0, OSCILLATED), **after)
    ax.set_ylim(pk * 1e-12, pk * 10)
    ax.set_title(NU(r"\alpha") + r", $\alpha = e, \mu, \tau$")
    ax.grid(alpha=0.25)
    handles, labels = ax.get_legend_handles_labels()
    axr.set_ylim(0, 1)
    axr.set_yticks([0, 1 / 3, 2 / 3, 1], ["0", "1/3", "2/3", "1"])
    # At this place, the label is clear of the lines.
    axr.text(
        0.53,
        0.5,
        r"$f_e + f_\mu + f_\tau = 1$",
        transform=axr.transAxes,
        ha="center",
        va="center",
    )
    axr.grid(alpha=0.25)
    axr.set_xlabel(E_LABEL)
    return (
        [(tuple(without), WITHOUT_LABEL)]
        + list(zip(handles, labels))
        + [
            (
                Line2D([], [], color="k", lw=1.6, ls=(0, OSCILLATED)),
                "after oscillations",
            )
        ]
    )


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
    radiation = lambda name: {"--": syn(name), ":": ic(name)}
    # With the added processes, the inverse Compton of the slow e+- is not in
    # AM3's components, but a component of its own.
    slow = lambda d: g(d, "get_photons_slow_electron_compton")
    pair_photons = lambda d: sum(syn_ic(name, d) for name in PAIRS) + slow(d)
    photon_entries = [
        (
            r"$\mathrm{e}^{\pm}$: synchrotron (syn.), inverse Compton (IC), "
            r"$\mathrm{e}^{+}\mathrm{e}^{-} \to \gamma\gamma$",
            "#f00069",
            {
                "--": sum(syn(name) for name in PAIRS),
                ":": sum(ic(name) for name in PAIRS) + slow(F),
                "-.": g(F, "get_photons_pair_annihilation"),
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
            r"$\pi^0$ decays: in " + PG + ", " + PP,
            "#4b0096",
            {
                "--": g(F, "get_photons_pi0_decay_photopion"),
                ":": g(F, "get_photons_pi0_decay_proton_proton"),
            },
        ),
        (
            r"$\pi^0$ decays: in $\gamma\gamma$",
            "#4b0096",
            {"-.": g(F, "get_photons_pi0_decay_gamma_gamma")},
        ),
        (
            r"target gas: $\mathrm{e}^{\pm}$ bremsstrahlung, "
            + "Compton scattering,\n"
            + r"$\mathrm{e}^{+}$ annihilation "
            + r"(also with cold $\mathrm{e}^{-}$)",
            "k",
            {
                "--": g(F, "get_photons_bremsstrahlung"),
                ":": g(F, "get_photons_gas_compton"),
                "-.": g(F, "get_photons_gas_annihilation"),
            },
        ),
    ]
    decays = COLOURS["p-gamma muons"]
    pair_entries = [
        (
            r"from $\gamma\gamma \to \mathrm{e}^{+}\mathrm{e}^{-}$",
            "k",
            # AM3's component holds the magnetic and double pairs too. It also
            # holds the e+- of the decays after photon-photon collisions.
            {
                "--": syn_ic("annihilation_pairs")
                - syn_ic("magnetic_pairs")
                - syn_ic("double_pairs")
            },
        ),
        (
            r"from $\gamma\gamma \to 2\mathrm{e}^{+}2\mathrm{e}^{-}$",
            "#e08a00",
            {"--": syn_ic("double_pairs")},
        ),
        (
            r"from $\gamma \to \mathrm{e}^{+}\mathrm{e}^{-}$"
            + " in the magnetic field",
            "#5a00a5",
            {"--": syn_ic("magnetic_pairs")},
        ),
        ("from " + TRIPLET, "#0c6422", {"--": syn_ic("triplet_pairs")}),
        (
            r"from $\gamma$ in the target gas",
            "#07dda0",
            {"--": syn_ic("target_gas_pairs")},
        ),
        (
            r"from $\mathrm{p}\gamma \to "
            r"\mathrm{p}\,\mathrm{e}^{+}\mathrm{e}^{-}$",
            "#691e4b",
            {"--": syn_ic("bethe_heitler_pairs")},
        ),
        (
            "from decays in " + PG + " interactions",
            decays,
            {"--": syn_ic("photo_pion_pairs")},
        ),
        (
            "from decays in " + PP + " collisions",
            decays,
            {":": syn_ic("proton_proton_pairs")},
        ),
        (
            r"of these, from $\pi^0 \to \mathrm{e}^{+}\mathrm{e}^{-}\gamma$",
            decays,
            {"-.": syn_ic("pion_dalitz_pairs")},
        ),
        (
            "from " + N_DECAY,
            "#d92d6f",
            {"--": syn_ic("neutron_decay_electrons")},
        ),
        (
            r"injected $\mathrm{e}^{-}$",
            "#0000f0",
            {"--": syn_ic("injected_electrons")},
        ),
        (
            r"IC of slow ($\gamma < 10$) and cold $\mathrm{e}^{\pm}$",
            "#8d6cff",
            {"--": slow(F)},
        ),
    ]
    spectra = {
        # (the pion decays make no nu_e)
        (0, 0): (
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
        (0, 1): (
            NU(r"\mu"),
            "get_egrid_neutrinos",
            nu_mu,
            parents(nu_mu, "pions", "muons", origins=all_origins)
            + parents(nu_mu, "kaons")
            + at_once(nu_mu)
            + parents(nu_mu, "charm")
            + of_process(nu_mu),
        ),
        (0, 2): (
            NU(r"\tau"),
            "get_egrid_neutrinos",
            nu_tau,
            parents(nu_tau_of, "charm") + of_process(nu_tau_of)[:1],
        ),
        (1, 1): (
            r"$\gamma$",
            "get_egrid_photons",
            lambda d: g(d, "get_photons"),
            lines_of(photon_entries),
        ),
        (1, 2): (
            r"$\gamma$ of $\mathrm{e}^{\pm}$ (syn. + IC)",
            "get_egrid_photons",
            pair_photons,
            lines_of(pair_entries),
        ),
    }
    key = lambda label, **line: (Line2D([], [], **line), label)
    colour = lambda process: dict(color=COLOURS[process], lw=3.5)
    totals = [
        key(WITHOUT_LABEL, **WITHOUT),
        key("am3_mojo (default)", color=TOTAL, lw=2.4),
    ]
    # The line of an entry with "of these" is a part of the line before it.
    nu_key = totals + [
        key(r"from $\pi^{\pm}$ decays", **colour("p-gamma pions")),
        key(r"from $\mu^{\pm}$ decays", **colour("p-gamma muons")),
        key("from " + N_DECAY, **colour("neutron decay")),
        key("from kaon decay chains", **colour("p-gamma kaons")),
        key(r"from $\eta$ decay chains", **colour("p-gamma eta")),
        key("from hyperon decay chains", **colour("pp hyperons")),
        key("from charm hadron decay chains", **colour("p-gamma charm")),
        key("of these, from bottom hadrons", **style("pp bottom")),
        key("in " + PG + " interactions", color="k", lw=1.8, ls="--"),
        key("in " + PP + " collisions", color="k", lw=1.8, ls=":"),
        key("of these, with protons below 11 GeV", **style("pp low energy")),
        key("in " + GG, color="k", lw=1.8, ls="-."),
        key("of these, in " + GG_HADRONS, **style("gamma-gamma hadrons")),
    ]
    # Each row of panels has a row of ratios and a row of legends below it.
    fig = plt.figure(figsize=(15.5, 17.4), layout="constrained")
    rows = fig.add_gridspec(6, 3, height_ratios=[2.8, 1.2, 1.25, 2.8, 1.5, 3.1])

    def panel(r, c):
        ax = fig.add_subplot(rows[3 * r, c])
        axr = fig.add_subplot(rows[3 * r + 1, c], sharex=ax)
        ax.tick_params(labelbottom=False)
        return ax, axr

    for (r, c), (title, grid, total, comps) in spectra.items():
        ax, axr = panel(r, c)
        spectrum_panel(
            ax,
            axr,
            title,
            g(F, grid),
            total(F),
            total(A),
            comps,
        )
        if grid == "get_egrid_neutrinos":
            # (the ratio below shares the x axis)
            ax.set(xlim=NU_XLIM, ylim=NU_YLIM, xticks=NU_XTICKS)
        elif grid == "get_egrid_photons":
            ax.set(xlim=GAMMA_XLIM, ylim=GAMMA_YLIM, xticks=GAMMA_XTICKS)
            # From about 1e16 eV on, the pairs in the magnetic field absorb the
            # photons. The line of all photons leaves the panel at 1.2e16 eV,
            # that of the photons of the e+- at 2.5e15 eV. At 2e16 eV, both
            # ratios are 0.01. An axis down to the end of the lines hides the
            # changes of a few percent at the other energies.
            axr.set(yscale="linear", ylim=(0.9, 1.05))
        if c == 0:
            ax.set_ylabel(E2_LABEL)
        if (r, c) != (0, 2):  # (the nu_tau have no ratio)
            axr.set_ylabel("with /\nwithout")
    ax, axr = panel(1, 0)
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
    ax.set(xlim=NU_XLIM, ylim=NU_YLIM, xticks=NU_XTICKS)
    ax.set_ylabel(E2_LABEL)
    axr.set_ylabel("flavour\n" + r"ratio $f_\alpha$")
    legend_in(fig.add_subplot(rows[2, 1]), nu_key, ncol=3)
    legend_in(fig.add_subplot(rows[5, 0]), flavour_key)
    E = g(F, "get_egrid_photons")
    # (wide enough for a sample of each style)
    legend_in(
        fig.add_subplot(rows[5, 1]),
        totals + key_of(photon_entries, E),
        handlelength=6.5,
    )
    legend_in(fig.add_subplot(rows[5, 2]), totals + key_of(pair_entries, E))
    written = save(fig, out, f"added_processes_{SCENARIO}")
    print("\n".join(written))


if __name__ == "__main__":
    main()
