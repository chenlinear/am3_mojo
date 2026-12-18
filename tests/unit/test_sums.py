"""The sums that take fewer operations agree with the sums over all entries.

A step replaces most products of a matrix and a spectrum by running sums, by a
few smooth functions or by split sums (tests/benchmark/README.md). Most sums are
in Float32, whose rounding is 6e-8. The test takes all sums of a step together,
on spectra that cover more decades than a Float32 (up to 90 decades), and on
lines.
"""

import numpy as np
import pytest

from support.compare import FLOOR, RTOL, significant
from support.scenarios import dump_state
from support.setups import new
from support.units import DLNE

# The products of these processes are not proportional to the density of one
# species. In gas annihilation, the cold e+ annihilate with the cold e-.
NOT_LINEAR = (
    "ssa",
    "annihilation",
    "pair_annihilation",
    "double_pair_production",
    "muon_pair_production",
    "pion_pair_production",
    "neutral_pion_pair_production",
    "gamma_gamma_hadrons",
    "gas_annihilation",
)


def spectra(E):
    i = np.arange(E.size)
    x = i / E.size
    shapes = [
        np.exp(-np.exp(np.minimum(DLNE * (i - cut * E.size), 700.0))) / E
        for cut in (0.45, 0.55, 0.65, 0.75)
    ]
    shapes += [np.where((x > 0.2) & (x < 0.7), 1.0 / E, 0.0)]
    shapes += [10.0 ** (-decades * x) for decades in (40, 60, 80, 90)]
    shapes += [np.where(i % 17 == 3, 1.0, 0.0)]
    return np.array([y / np.max(y * E) for y in shapes])


@pytest.mark.parametrize(
    "species, others, off, arrays",
    [
        pytest.param("protons", ("photons",), (), 140, id="protons"),
        pytest.param(
            "electrons",
            ("photons",),
            ("magnetic_pair_production", "gas_compton", "gas_pair_production"),
            8,
            id="electrons",
        ),
        pytest.param(
            "photons",
            ("protons", "electrons"),
            ("electron_syn", "proton_syn", "bremsstrahlung", "pp"),
            80,
            id="photons",
        ),
    ],
)
def test_products_of_spectra(species, others, off, arrays):
    """In a very short step, the products of a species are proportional to its
    density. So the products of a spectrum are the sums of those of its single
    bins. This holds for all sums of a step at once, also where a spectrum
    covers more decades than a Float32, ends without a cutoff, or has lines.

    Each case compares the arrays that are empty without the species (`off` are
    processes of the other species that fill them otherwise). The photons case
    leaves out the photons that its products scatter, because they grow with the
    square of the density."""
    a = new(off=NOT_LINEAR + off, dt=1e-9, quantum_syn=species != "photons")
    a.set_mag_field(1.0)
    a.set_pp_target_proton_density(1e10)
    a.set_target_electron_density(1e10)
    grids = {
        "protons": a.get_egrid_had(),
        "electrons": a.get_egrid_lep(),
        "photons": a.get_egrid_photons(),
    }
    E = grids[species]

    def step(density):
        a.clear_am3()
        for name in others:
            getattr(a, "set_current_densities_" + name)(1e10 / grids[name])
        getattr(a, "set_current_densities_" + species)(density)
        a.evolve_step()

    step(np.zeros(E.size))
    names = [
        k
        for k, v in dump_state(a).items()
        if v.ndim == 1
        and not v.any()
        and not k.startswith("get_t_")
        and k != "get_" + species
        and not (
            species == "photons"
            and k.endswith("compton")
            and k != "get_photons_gas_compton"
            and "protons" not in k
        )
    ]
    whole = []
    shapes = spectra(E)
    for density in shapes:
        step(density)
        whole.append({k: getattr(a, k)() for k in names})
    names = [k for k in names if any(y[k].any() for y in whole)]
    assert len(names) >= arrays
    sums = {k: np.zeros((len(shapes), whole[0][k].size)) for k in names}
    for density in np.identity(E.size):
        step(density)
        for k in names:
            sums[k] += np.outer(shapes @ density, getattr(a, k)())
    worst = {}
    for k in names:
        for c, y in enumerate(sums[k]):
            sel = significant(y, FLOOR, np.exp(np.arange(y.size) * DLNE))
            wrong = np.abs(whole[c][k] - y)[sel] / y[sel]
            worst[k, c] = np.max(wrong, initial=0.0)
    assert {k: v for k, v in worst.items() if not v < RTOL} == {}
