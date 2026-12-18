"""The criterion of tests/reference/README.md, "Criterion".

The arrays are E dN/dE per ln E (particle number), and flux plots show E^2 dN/dE
(energy).

Arrays must have the same shape. compare() makes five allowances for a C++
reference:
  * SHORTER_IN_AM3: AM3 returns the two neutrino timescales with the length of
    the hadron grid (tests/reference/README.md, "Bugs of AM3 v1.2.0 that
    am3_mojo fixes"). compare() takes these two on the common bins.
  * UNITS_IN_AM3: AM3 returns the optimization getters in the units of the
    grid. compare() compares them in eV.
  * MERGED_IN_AM3: the e+- emission timescales with merged positrons differ by
    design. compare() leaves them out.
  * DECAYS_IN_AM3: compare() leaves out the pion and muon decay times while the
    hadronic processes or their decay are off.
  * ADIABATIC_IN_AM3: compare() leaves out the adiabatic loss times while
    adiabatic cooling is off. For the protons, it also leaves them out while
    the hadronic processes are off.
"""

import numpy as np

from support.units import DLNE
from support.units import MEC2_EV

RTOL, FLOOR = 1e-6, 1e-12
# Most sums of a step are in Float32, whose rounding is 6e-8. Such a sum agrees
# with the one in Float64 to SUM_RTOL (tests/benchmark/README.md).
SUM_RTOL = 3e-7


def kind(name):
    getter = name.split("/")[-1]
    return (
        "timescale"
        if getter.startswith("get_t_")
        else "grid"
        if getter.startswith(
            ("get_egrid_", "get_powerlaw_injection_parameters_")
        )
        else "flux"
    )


# AM3 returns the arrays of these getters shorter than am3_mojo does (module
# docstring).
SHORTER_IN_AM3 = ("get_t_neutrino_escape", "get_t_neutrino_extra_cooling")
# AM3 returns these getters in the units of the grid, m_e c^2 or GeV. am3_mojo
# returns them in eV (tests/reference/README.md).
UNITS_IN_AM3 = {
    "get_optimize_compton_emission_emin": MEC2_EV,
    "get_optimize_compton_target_emax": MEC2_EV,
    "get_optimize_bethe_heitler_incoming_protons_min": 1e9,
    "get_optimize_bethe_heitler_target_photon_max": MEC2_EV,
    "get_optimize_photopion_target_photon_max": MEC2_EV,
}

# These getters differ by design in a run that merges the positrons into the
# electrons. AM3 divides the electrons, which it does not evolve then. am3_mojo
# divides all pairs (tests/reference/README.md).
MERGED_IN_AM3 = "get_t_pair_emission_from_"


def merged(container, key):
    pre = key.rsplit("/", 1)[0] + "/" if "/" in key else ""
    k = pre + "get_process_merge_positrons_into_electrons"
    return k in container.files and bool(container[k])


# These getters differ by design while the hadronic processes or their decay
# are off. AM3 reports the decay times. am3_mojo reports none (1e200 s), because
# no pion or muon decays then (tests/reference/README.md).
DECAYS_IN_AM3 = {
    "get_t_pion_decay": ("hadronic", "pion_decay"),
    "get_t_muon_decay": ("hadronic", "muon_decay"),
}

# These getters differ by design while one of their switches is off. AM3
# reports the adiabatic loss time of the expansion, 3 t_exp, whatever the
# switches are. am3_mojo reports no rate, because nothing cools adiabatically
# then (tests/reference/README.md). The hadrons cool adiabatically only in the
# hadronic part of a step.
ADIABATIC_IN_AM3 = {
    "get_t_pair_adiabatic": ("adiabatic_cooling",),
    "get_t_proton_adiabatic": ("adiabatic_cooling", "hadronic"),
}


# These timescales are a density over its source. In a bin without a visible
# density, they compare the numerical floors of the two solvers.
EMISSION_OF = {
    "get_t_photon_emission_from_": "get_photons",
    "get_t_pair_emission_from_": "get_pairs",
}


def switched_off(container, key, process):
    pre = key.rsplit("/", 1)[0] + "/" if "/" in key else ""
    k = pre + "get_process_" + process
    return k in container and not bool(container[k])


def same_in_ev(name, r, t):
    """AM3's value r and am3_mojo's t must be the same grid point, to the
    rounding of the unit conversion."""
    f = UNITS_IN_AM3[name.split("/")[-1]]
    return np.allclose(t, np.asarray(r, float) * f, rtol=1e-15, atol=0.0)


def grid_of(container, key, n):
    """AM3's grids share the bin width, so any n-bin grid gives E up to a
    constant factor."""
    pre = key.rsplit("/", 1)[0] + "/" if "/" in key else ""
    for g in container.files:
        if (
            g.startswith(pre)
            and g[len(pre) :].startswith("get_egrid_")
            and "/" not in g[len(pre) :]
        ):
            E = np.asarray(container[g], float)
            if E.shape == (n,) and np.all(E > 0):
                return E
    return np.exp(DLNE * np.arange(n))


def significant(r, floor, E=None):
    a = np.abs(np.asarray(r, float))
    fin = np.isfinite(a)
    sig = np.zeros(a.shape, bool)
    if not fin.any():
        return sig
    if np.max(a[fin]) > 0:
        sig |= fin & (a > floor * np.max(a[fin]))
    if E is not None:
        e = np.where(fin, a * E, 0.0)
        if np.max(e) > 0:
            sig |= fin & (e > floor * np.max(e))
    return sig


def checked(r, t, floor, E=None):
    return (
        significant(r, floor, E)
        | significant(t, floor, E)
        | ~(np.isfinite(r) & np.isfinite(t))
    )


def relative(r, t):
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(
            np.isfinite(r) & np.isfinite(t), np.abs(t / r - 1.0), np.inf
        )


def two_sided(r, t):
    """The function takes relative() both ways, because |t/r - 1| stays below 1
    however far t lies below r."""
    return np.maximum(relative(r, t), relative(t, r))


def short(ts, floor):
    pos = np.isfinite(ts) & (ts > 0)
    return pos & significant(
        np.where(pos, 1.0 / np.where(pos, ts, 1.0), 0.0), floor
    )


def emission_bins(R, T, key, floor):
    pre, name = key.rsplit("/", 1) if "/" in key else ("", key)
    for start, getter in EMISSION_OF.items():
        k = f"{pre}/{getter}" if pre else getter
        if name.startswith(start) and k in R and k in T:
            return checked(R[k], T[k], floor, grid_of(R, k, R[k].size))
    return None


def deviations(r, t, floor, E=None, rate=False, bins=None):
    """A timescale matters where it is short, in either code, as a flux matters
    where it is large. So with rate=True (timescales), the checked bins are
    those where the rate 1/r or 1/t is above `floor` of its largest. `bins`
    can leave out some of them (emission_bins)."""
    if r.size <= 1:
        return None
    if rate:
        sig = (
            short(r, floor)
            | short(t, floor)
            | ~(np.isfinite(r) & np.isfinite(t))
        )
    else:
        sig = checked(r, t, floor, E)
    if bins is not None:
        sig &= bins
    return two_sided(r[sig], t[sig]).max(initial=0.0), int(sig.sum())


def compare(R, T, floor, cpp=True):
    out = dict(flux=[], timescale=[], grid=[], shape=[], missing=[])
    # Every reference array must exist in the test. The function does not
    # compare arrays that only the test has (added processes).
    for k in sorted(R.files):
        if k not in T:
            out["missing"].append(k)
            continue
        r, t = R[k], T[k]
        name = k.split("/")[-1]
        if r.shape != t.shape:
            if (
                cpp
                and name in SHORTER_IN_AM3
                and r.ndim == t.ndim == 1
                and r.size < t.size
            ):
                t = t[: r.size]
            else:
                out["shape"].append(f"{k} {r.shape} vs {t.shape}")
                continue
        if cpp and name.startswith(MERGED_IN_AM3) and merged(R, k):
            continue
        if cpp and any(
            switched_off(R, k, p) for p in DECAYS_IN_AM3.get(name, ())
        ):
            continue
        if cpp and any(
            switched_off(R, k, p) for p in ADIABATIC_IN_AM3.get(name, ())
        ):
            continue
        if cpp and name in UNITS_IN_AM3:
            if not same_in_ev(k, r, t):
                out["grid"].append((float(np.max(np.abs(t - r))), k))
            continue
        kd = kind(k)
        if kd == "grid" or r.size <= 1:
            if not np.array_equal(r, t, equal_nan=True):
                out["grid"].append((float(np.max(np.abs(t - r))), k))
            continue
        if kd == "timescale":
            bins = emission_bins(R, T, k, floor)
            d = deviations(r, t, floor, rate=True, bins=bins)
        else:
            E = grid_of(R, k, r.size) if r.ndim == 1 else None
            d = deviations(r, t, floor, E)
        out[kd].append((d[0], k))
    for key in ("flux", "timescale", "grid"):
        out[key].sort(reverse=True)
    return out


def worst(o, key):
    return o[key][0] if o[key] else (0.0, "-")


def mismatches(o):
    return o["missing"] + o["shape"] + [k for _, k in o["grid"]]
