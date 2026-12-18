"""Effect of the added processes on leptohadronic_all: am3_mojo with them (the
default) and without them (`mojo-am3`, AM3's physics).

A process has a line only if a getter gives its particles. So these have no
line:
  * The pairs from photons in the magnetic field and the double pairs join
    AM3's gamma-gamma pair component. So do the e+- of the gamma-gamma muons
    and the Dalitz pairs of the pi0 of gamma-gamma collisions.
  * The Coulomb losses make no particles.
  * The pairs of the pi0 Dalitz decays and the products of the bottom hadrons
    have no getters. The neutrinos of the bottom decays count with the charm
    hadrons of pp collisions.
  * The neutrons of pp collisions join AM3's neutrons. The products of their
    decays count with those of the other neutrons.
  * The photons of the eta and hyperon decays join the pi0-decay photons of
    their origin.

Only the charm and bottom decays make nu_tau, so AM3's physics has none, and
the nu_tau panel has no ratio. The pp eta and hyperons make about as many
neutrinos, so their dotted lines lie on top of each other.

The flavor ratio has a linear axis, because the shares after oscillations lie
between 0.2 and 0.52. The nu_tau of the source (a share below 1e-5) then lie
on the zero line.

The figure has no title, because the README describes it.

usage: python tests/plots/plot_added_processes.py
The script uses the runs cached in results/runs/ (it runs whatever is missing).
Figure: results/plots/added_processes_leptohadronic_all.png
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
from deviation import plt

# A reader must be able to tell the colors of a legend apart. So two colors of
# the default run in a legend differ by an OKLab Delta E (x 100) of at least 15.
# As protanopes and deuteranopes see them, they differ by at least 9.6 (Machado,
# Oliveira & Fernandes 2009, severity 1).
COLOURS = {
    # The only free colors of the photon legend: this violet between those of
    # the gas Compton and the kaons, and a dark red that is not black.
    "slow Compton": "#8d6cff",
    "gas annihilation": "#5c0405",
    "p-gamma pions": "#6e6800",
    "pp pions": "#6e6800",
    "p-gamma muons": "#04b7d8",
    "pp muons": "#04b7d8",
    "annihilation": "#de6000",
    "triplet": "#0c6422",
    "gamma-gamma muons": "#04b7d8",
    "gamma-gamma pions": "#6e6800",
    # The photons of the pi0 of gamma-gamma collisions have the color of the
    # pions and the line style of the photon-photon origin.
    "gamma-gamma pi0": "#6e6800",
    "bremsstrahlung": "k",
    "gas Compton": "#2401f7",
    "gas pairs": "#07dda0",
    # This red is pinker than that of the nu_e. For protanopes, tab:red is too
    # near the triplet and the pions, and in normal vision it is too near the
    # annihilation.
    "neutron decay": "#d92d6f",
    "p-gamma kaons": "#a866fd",
    "pp kaons": "#a866fd",
    "kaon synchrotron": "#d97fc6",
    "kaon inverse Compton": "#653a85",
    "p-gamma eta": "#8f0161",
    "pp eta": "#8f0161",
    "pp hyperons": "#2401f7",
    "p-gamma charm": "goldenrod",
    "pp charm": "goldenrod",
    "charm radiation": "goldenrod",
}
ORIGIN_LS = {"pp": ":", "gamma-gamma": "-."}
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
TRIPLET = (
    r"$\mathrm{e}^{\pm}\gamma \to "
    r"\mathrm{e}^{\pm}\mathrm{e}^{+}\mathrm{e}^{-}$"
)
N_DECAY = r"$\mathrm{n} \to \mathrm{p}\,\mathrm{e}^{-}\bar{\nu}_e$"
# The {} after a bar keeps the charge at the height of the others, because
# mathtext raises a script after an accent.
KAONS = (
    r"$\mathrm{K}^{\pm}$, $\mathrm{K}^0_\mathrm{S}$ and "
    r"$\mathrm{K}^0_\mathrm{L}$"
)
CHARM = (
    r"$\mathrm{D}^{\pm}$, $\mathrm{D}^0$, $\bar{\mathrm{D}}{}^0$, "
    r"$\mathrm{D}_s^{\pm}$, $\Lambda_c^{+}$ and $\bar{\Lambda}{}_c^{-}$"
)
CHARGED_CHARM = (
    r"$\mathrm{D}^{\pm}$, $\mathrm{D}_s^{\pm}$, $\Lambda_c^{+}$ "
    r"and $\bar{\Lambda}{}_c^{-}$"
)
NU_XLIM, NU_YLIM = (1e3, 1e21), (1e4, 1e16)
NU_XTICKS = np.logspace(3, 21, 7)
GAMMA_YLIM = (1e4, 1e16)

SCENARIO = "leptohadronic_all"


def style(process):
    return dict(
        color=COLOURS[process],
        lw=1.8,
        ls=ORIGIN_LS.get(process.split()[0], "--"),
    )


def legend_in(axl, entries, loc="center", **kw):
    """The layout leaves the legend out, because in the layout a wide legend
    narrows the panels. axl spans one column, because axes across columns
    widen the space between all columns."""
    axl.axis("off")
    axl.legend(
        *zip(*entries),
        loc=loc,
        bbox_to_anchor=dict(center=(0.5, 0.5), right=(1, 0.5))[loc.split()[-1]],
        fontsize=12,
        handlelength=1.5,
        handletextpad=0.5,
        **kw,
    ).set_in_layout(False)


def spectrum_panel(ax, axr, title, E, f, am3, comps):
    pk = np.max(E * f)
    if np.any(am3 > 0):
        ax.loglog(E, E * am3, **WITHOUT)
    ax.loglog(E, E * f, color=TOTAL, lw=2.4)
    for process, comp in comps:
        ax.loglog(E, E * comp, **style(process))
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
            (f"{o} {n}", nu(F, f"_{n.removesuffix('s')}_decay_{ORIGINS[o]}"))
            for n in names
            for o in origins
        ]

    # The photon-photon collisions make pions and muons only, so these parents
    # have all three origins.
    all_origins = ("p-gamma", "pp", "gamma-gamma")
    at_once = lambda nu: (
        parents(nu, "eta") + parents(nu, "hyperons", origins=("pp",))
    )
    pi0_photons = g(F, "get_photons_pi0_decay_gamma_gamma")
    charm_photons = g(F, "get_photons_charm_syn") + g(
        F, "get_photons_charm_compton"
    )
    spectra = {
        # (the pion decays make no nu_e)
        (0, 0): (
            NU("e"),
            "get_egrid_neutrinos",
            nu_e,
            parents(nu_e, "muons", origins=all_origins)
            + [("neutron decay", "get_electron_anti_neutrinos_neutron_decay")]
            + parents(nu_e, "kaons")
            + at_once(nu_e)
            + parents(nu_e, "charm"),
        ),
        (0, 1): (
            NU(r"\mu"),
            "get_egrid_neutrinos",
            nu_mu,
            parents(nu_mu, "pions", "muons", origins=all_origins)
            + parents(nu_mu, "kaons")
            + at_once(nu_mu)
            + parents(nu_mu, "charm"),
        ),
        (0, 2): (
            NU(r"\tau"),
            "get_egrid_neutrinos",
            nu_tau,
            parents(nu_tau_of, "charm"),
        ),
        (1, 1): (
            r"$\gamma$",
            "get_egrid_photons",
            lambda d: g(d, "get_photons"),
            [
                ("slow Compton", "get_photons_slow_electron_compton"),
                ("annihilation", "get_photons_pair_annihilation"),
                ("triplet", "get_photons_triplet_pairs_syn_compton"),
                ("gamma-gamma pi0", pi0_photons),
                ("bremsstrahlung", "get_photons_bremsstrahlung"),
                ("gas annihilation", "get_photons_gas_annihilation"),
                ("gas Compton", "get_photons_gas_compton"),
                ("gas pairs", "get_photons_target_gas_pairs_syn_compton"),
                (
                    "neutron decay",
                    "get_photons_neutron_decay_electrons_syn_compton",
                ),
                ("kaon synchrotron", "get_photons_kaons_syn"),
                ("kaon inverse Compton", "get_photons_kaons_compton"),
                ("charm radiation", charm_photons),
            ],
        ),
        (1, 2): (
            r"$\mathrm{e}^{-} + \mathrm{e}^{+}$",
            "get_egrid_lep",
            lambda d: g(d, "get_pairs"),
            [
                ("triplet", "get_pairs_triplet"),
                ("gas pairs", "get_pairs_target_gas"),
                ("neutron decay", "get_electrons_neutron_decay"),
            ],
        ),
    }
    key = lambda label, **line: (Line2D([], [], **line), label)
    colour = lambda process: dict(color=COLOURS[process], lw=3.5)
    totals = [
        key(WITHOUT_LABEL, **WITHOUT),
        key("am3_mojo (default)", color=TOTAL, lw=2.4),
    ]
    nu_key = totals + [
        key(r"from $\pi^{\pm}$ decays", **colour("p-gamma pions")),
        key(r"from $\mu^{\pm}$ decays", **colour("p-gamma muons")),
        key("from " + N_DECAY, **colour("neutron decay")),
        key("from " + KAONS + " decay chains", **colour("p-gamma kaons")),
        key(r"from $\eta$ decay chains", **colour("p-gamma eta")),
        key("from hyperon decay chains", **colour("pp hyperons")),
        key("from " + CHARM + "\ndecay chains", **colour("p-gamma charm")),
        key("in " + PG + " interactions", color="k", lw=1.8, ls="--"),
        key("in " + PP + " collisions", color="k", lw=1.8, ls=":"),
        key("in " + GG, color="k", lw=1.8, ls="-."),
    ]
    # Without this note, the legend has an entry for a line that the reader
    # cannot find: the charm radiation is too faint for the photon panel. The
    # same holds for the photons of the pi0 of gamma-gamma collisions.
    below = lambda photons: (
        np.max(g(F, "get_egrid_photons") * photons) < GAMMA_YLIM[0]
    )
    faint = "\n" + r"(below the range of the $\gamma$ panel)"
    charm_label = "from " + CHARGED_CHARM + "\nsynchrotron + IC"
    if below(charm_photons):
        charm_label += faint
    pi0_label = (
        r"from $\gamma\gamma \to \pi^0\pi^0$, hadrons"
        + "\n"
        + r"($\gamma$ of the $\pi^0$ decays)"
    )
    if below(pi0_photons):
        pi0_label += faint
    photon_key = totals + [
        key(
            r"$\gamma$ that Compton scattering by the slow"
            + "\n"
            + r"($\gamma < 10$) and cold $\mathrm{e}^{\pm}$ moved",
            **style("slow Compton"),
        ),
        key(
            r"from $\mathrm{e}^{+}\mathrm{e}^{-} \to \gamma\gamma$",
            **style("annihilation"),
        ),
        key(
            "from " + TRIPLET + "\n" + r"($\gamma$: syn. + IC of the pairs)",
            **style("triplet"),
        ),
        key(pi0_label, **style("gamma-gamma pi0")),
        key(
            r"from $\mathrm{e}^{\pm}$ bremsstrahlung" + "\nin the target gas",
            **style("bremsstrahlung"),
        ),
        key(
            r"from the $\mathrm{e}^{+}$ that annihilate with the"
            + "\n"
            + r"electrons of the target gas and cold $\mathrm{e}^{-}$",
            **style("gas annihilation"),
        ),
        key(
            r"$\gamma$ that Compton scattering" + "\nin the target gas moved",
            **style("gas Compton"),
        ),
        key(
            r"from the $\mathrm{e}^{\pm}$ that $\gamma$ make in the target"
            + "\n"
            + r"gas ($\gamma$: syn. + IC of these $\mathrm{e}^{\pm}$)",
            **style("gas pairs"),
        ),
        key(
            "from "
            + N_DECAY
            + "\n"
            + r"($\gamma$: syn. + IC of the $\mathrm{e}^{-}$)",
            **style("neutron decay"),
        ),
        key(
            r"from $\mathrm{K}^{\pm}$ synchrotron", **style("kaon synchrotron")
        ),
        key(
            r"from $\mathrm{K}^{\pm}$ inverse Compton",
            **style("kaon inverse Compton"),
        ),
        key(charm_label, **style("charm radiation")),
    ]

    fig = plt.figure(figsize=(15.5, 18.2), layout="constrained")
    rows = fig.add_gridspec(6, 3, height_ratios=[2.8, 1.3, 1.15, 2.8, 1.7, 3.2])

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
            [
                (process, g(F, comp) if isinstance(comp, str) else comp)
                for process, comp in comps
            ],
        )
        if grid == "get_egrid_neutrinos":
            # (the ratio below shares the x axis)
            ax.set(xlim=NU_XLIM, ylim=NU_YLIM, xticks=NU_XTICKS)
        elif grid == "get_egrid_photons":
            ax.set_ylim(GAMMA_YLIM)
            # From about 1e16 eV on, the pairs in the magnetic field absorb the
            # photons. The line leaves the panel at 1.2e16 eV, and at 2e16 eV
            # the ratio is 0.01. An axis down to the end of the line hides the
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
    legend_in(fig.add_subplot(rows[2, 1]), nu_key, ncol=4)
    legend_in(
        fig.add_subplot(rows[5, 0]),
        flavour_key,
        handler_map={tuple: HandlerTuple(ndivide=None)},
    )
    legend_in(fig.add_subplot(rows[5, 2]), photon_key, "center right", ncol=2)
    path = os.path.join(out, f"added_processes_{SCENARIO}.png")
    fig.savefig(path, dpi=130, bbox_inches="tight")
    print(path)


if __name__ == "__main__":
    main()
