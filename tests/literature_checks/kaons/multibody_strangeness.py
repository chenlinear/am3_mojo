"""Photo-hadronic kaons, kaons/README.md "Kaons in multi-pion production". The
script derives the kaons of the multi-pion types M2 (0.9-1.5 GeV) and M3
(1.5-5 GeV) from the measured photoproduction of strange particles on protons.
If the code's rows of M2 and M3 are not the ones derived here, the script
fails. The kaons of M4 come from the measurement at 20 GeV
(tests/support/measured/strange_20gev.py). The two-body reactions
gamma N -> K Lambda, K Sigma are channels of their own in the code. So the
multi-pion kaons are those made with further particles. Strangeness balance
and the measured strange particles give the multiplicities. eps_r is the
photon energy in the rest frame of the proton.

  * M2 from the three-body reactions. Below the threshold of gamma N -> K Lambda
    pi (1.15 GeV), only the two-body reactions make a kaon. An antikaon comes
    only with a kaon pair, from 1.51 GeV on, so M2 makes none. kaons/README.md
    gives these thresholds from its s. Of the three-body reactions of protons
    below 1.5 GeV, SAPHIR measured gamma p -> K+ Sigma+- pi-+ (Schulday et al.
    2010, arXiv:1011.0823, Tables 2-4, and HEPData ins875421). CBELSA/TAPS
    measured K0 pi0 Sigma+ (Nanova et al. 2008, arXiv:0803.2146, Fig. 13, and
    HEPData ins781382), and ABBHHM (the
    Aachen-Berlin-Bonn-Hamburg-Heidelberg-Muenchen collaboration, Erbe et al.
    1969, Phys. Rev. 188, 2060) measured K0 Lambda pi+ (Fig. 29). The script
    estimates the unmeasured partners of these reactions from them. It takes
    K+ Lambda pi0 as 0.5 to 1 times K0 Lambda pi+. It takes K+ Sigma0 pi0 and
    K0 Sigma0 pi+ each as K0 pi0 Sigma+. ABBHHM give a single value,
    0.74 +- 0.34 mubarn for 1.2-1.7 GeV. The script counts it either evenly
    over that range or only above 1.42 GeV, the threshold of Sigma(1385) K. For
    each species, the code takes the mean of the three-body cross sections of
    protons over the photon energies from 1.15 to 1.5 GeV. The weight is
    1/eps_r, so the mean is over ln eps_r. The code then takes the middle of
    the range that the choices above give: 0.43 mubarn of K+ and 0.51 mubarn of
    K0. These values over the cross section of M2, 85 mubarn, give the row of
    M2: 0.0051 K+ and 0.0060 K0 per interaction.
  * M3 from ABBHHM's events. ABBHHM exposed a hydrogen bubble chamber to a
    bremsstrahlung beam of photons up to 5.8 GeV. They found 1312 events with
    strange particles (Table VI), 1185 of them with a visible decay of a
    strange particle. The beam's photon spectrum falls about as 1/E with the
    photon energy E, the eps_r of a proton at rest. So the events of a reaction
    count the integral int sigma dE/E of its cross section sigma. After the
    correction for the decays not seen (p. 2074), the two-body events match the
    code's two-body steps at 145 events per mubarn of int sigma dE/E. The
    events with a hyperon and further particles then correspond to
    int sigma dE/E = 7.1 mubarn up to 5.8 GeV. M3 has two steps, 1.5-2.5 and
    2.5-5 GeV.
  * The two steps of M3. As for M2, a step's value is the mean over its photon
    energies with the weight 1/eps_r. The events with a kaon pair follow the
    cross section of gamma p -> p K+ K- (ABBHHM's Table V). The script scales
    this cross section by the number of all such events per p K+ K- event. The
    lower step counts only the reactions without a pion, because those with a
    pion start at 1.8 GeV. So these events give 0.6 mubarn in the lower step
    and 3.4-4.1 mubarn in the upper one. For the events with a hyperon and
    further particles at 1.5-2.5 GeV, the reactions with measured cross
    sections (ABBHHM's read off its Fig. 29) make 2.2 mubarn. Here SAPHIR's
    Sigma+- K+ pi-+ replace ABBHHM's. The script counts the CBELSA/TAPS cross
    section together with the third of their K*0 Sigma+ that decays into
    K0 pi0 (K0PI0). Their paper gives that channel separately above 1.85 GeV.
    With the unmeasured partners and the other reactions with two pions, these
    events give 3.9-4.4 mubarn in the lower step. The rest of them, from 2.5 up
    to 5.8 GeV, give 5.5-5.8 mubarn in the upper step. With ABBHHM's kaons per
    event of each kind (Table VI), the middles of these ranges give ABBHHM's
    steps. At 1.5-2.5 GeV, these are 2.76, 2.05, 0.30 and 0.34 mubarn of K+,
    K0, K- and anti-K0. At 2.5-5 GeV, they are 5.32, 4.08, 1.95 and
    1.83 mubarn.
  * The factors of M3 from SLAC and DESY. Two other experiments saw more events
    with strange particles than ABBHHM. The SLAC 82-inch bubble chamber, with
    photons of one energy, measured the cross section of the events with a
    visible decay of a strange particle. It is 4.4 +- 0.9, 8.1 +- 0.5 and
    8.7 +- 0.4 mubarn at 1.44, 2.8 and 4.7 GeV (Ballam et al. 1972,
    Phys. Rev. D 5, 545, Table V). At 9.3 GeV, it is 9.8 +- 0.4 mubarn (Bingham
    et al. 1973, Phys. Rev. D 8, 1277, Table IV). The DESY streamer chamber,
    with tagged photons, gives lower limits in eight bins from 1.6 to 6.3 GeV
    (Struczinski et al. 1976, Nucl. Phys. B 108, 45, Table 2, p. 52, not in the
    HEPData record).
  * The code's factors. The code takes ABBHHM's mix of reactions and kaon
    species, and the number of kaons from all three experiments. An experiment's
    factor on ABBHHM's multi-pion kaons is a ratio of visible decays. The
    script integrates each over the step with the weight 1/eps_r. The numerator
    is the experiment's visible decays less those of the code's two-body kaons.
    The denominator is the visible decays of ABBHHM's multi-pion kaons and of
    the hyperons that come with them. In the two steps, the factor is 1.38 and
    1.53 for SLAC and 1 for ABBHHM. For DESY it is 1.37 and 1.45. If DESY
    lost no decay, it is at least 1.21 and 1.32. The code takes the middle of
    the range of these three factors, 1.19 and 1.27. It then raises this
    middle to the least that DESY allows: 1.21 and 1.32. ABBHHM's steps times
    these factors, over the cross section of M3, 120 mubarn, give the rows of
    M3.

The script also derives the shares of ABBHHM's events that
tests/support/measured/strange_20gev.py uses at 20 GeV. If the module's values
are not the derived ones, the script fails."""

import math, os, sys

sys.path.insert(
    1, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
)
from code_tables import code_it3, code_mpi, two_body_steps
from support.code_decays import code_short_lived, key
from support.measured import strange_20gev as g20
from support.paths import load_derivation

derivation = load_derivation("kaon_production")
kaon_decays = load_derivation("kaon_decays")

MP, MKP, MK0, MLAM, MSIG1385 = (
    derivation.MASS[q] for q in ("p", "K+", "K0", "Lambda", "Sigma*+")
)
threshold = derivation.threshold

SIG3, EM3, EX3 = (code_it3(n) for n in ("IT3sig", "IT3Em", "IT3Ex"))
KY = two_body_steps()
MPI = code_mpi()
START = min(r[1] for r in MPI)
M2 = (EM3[2], EX3[2])
M3_STEPS = sorted(tuple(r[1:3]) for r in MPI if int(r[0]) == 2)
ABB_TOP = 5.8  # the top of ABBHHM's photon spectrum [GeV]
SPECIES = ("K+", "K0", "K-", "anti-K0")
fmt = lambda v, d=2: ", ".join(f"{x:.{d}f}" for x in v)


def step(table, e, col=2):
    for r in table:
        if r[0] <= e < r[1]:
            return r[col]
    return 0.0


def two_body(e):
    return step(KY, e, 6), step(KY, e, 7)


def multi(e):
    for row in MPI:
        if row[1] <= e < row[2]:
            return tuple(SIG3[2 * int(row[0])] * m for m in row[3:7])
    return 0.0, 0.0, 0.0, 0.0


hyp = lambda c: c[0] + c[1] - c[2] - c[3]
kkbar = lambda c: c[2] + c[3]


def mean(f, a, b, alpha):
    """The weight e^-alpha is the weight of e in the interaction rate of a
    nucleon in a photon field n(eps) ~ eps^-alpha."""
    s = w = 0.0
    for i in range(6000):
        e = a + (b - a) * (i + 0.5) / 6000
        s += f(e) * e ** (-alpha)
        w += e ** (-alpha)
    return s / w


def lnint(f, a, b):
    return mean(f, a, b, 1) * math.log(b / a)


E_Y1385 = threshold(MP, MK0, MSIG1385)

print(f"== M2 ({M2[0]:g}-{M2[1]:g} GeV), with kaons from {START:g} GeV")

# SAPHIR (Schulday et al. 2010, HEPData ins875421): cross sections [mub] in
# bins of the photon energy [GeV]. The errors include the error of the
# background subtraction.
# gamma p -> K+ Sigma- pi+ (HEPData Table 1, the paper's Table 2):
SAPHIR_SM = [
    (1.3, 1.4, 0.0028, 0.0026),
    (1.4, 1.5, 0.029, 0.0061),
    (1.5, 1.6, 0.1121, 0.0095),
    (1.6, 1.7, 0.1322, 0.0137),
    (1.7, 1.8, 0.1597, 0.0113),
    (1.8, 1.9, 0.1894, 0.0152),
    (1.9, 2.0, 0.179, 0.0152),
    (2.0, 2.1, 0.2322, 0.0141),
    (2.1, 2.2, 0.2761, 0.0177),
    (2.2, 2.3, 0.2727, 0.0179),
    (2.3, 2.4, 0.2865, 0.0194),
    (2.4, 2.5, 0.2595, 0.03),
    (2.5, 2.6, 0.3339, 0.0243),
]
# gamma p -> K+ Sigma+ pi- (HEPData Table 2, the paper's Tables 3-4): the whole
# cross section from Sigma+ -> n pi+ and from Sigma+ -> p pi0, then their
# errors. The source prints the last p pi0 error as 0. The script does not use
# that bin.
SAPHIR_SP = [
    (1.3, 1.4, 0.0116, 0.0067, 0.0076, 0.0113),
    (1.4, 1.5, 0.072, 0.0367, 0.0191, 0.0347),
    (1.5, 1.6, 0.1644, 0.1075, 0.0275, 0.0538),
    (1.6, 1.7, 0.2314, 0.3395, 0.0419, 0.0496),
    (1.7, 1.8, 0.4005, 0.3817, 0.0359, 0.0519),
    (1.8, 1.9, 0.5377, 0.5983, 0.0448, 0.0605),
    (1.9, 2.0, 0.7802, 0.7209, 0.0559, 0.0662),
    (2.0, 2.1, 0.6789, 0.7605, 0.0641, 0.0794),
    (2.1, 2.2, 0.6861, 0.9128, 0.065, 0.0662),
    (2.2, 2.3, 0.8147, 0.9323, 0.0726, 0.0816),
    (2.3, 2.4, 0.9029, 0.8905, 0.0894, 0.1151),
    (2.4, 2.5, 0.6359, 0.7702, 0.0806, 0.1115),
    (2.5, 2.6, 0.7302, 0.9037, 0.0868, 0.0),
]
SAPHIR_SP_MEAN = [
    (lo, hi, 0.5 * (a + b), 0.5 * math.hypot(ea, eb))
    for lo, hi, a, b, ea, eb in SAPHIR_SP
]
# CBELSA/TAPS (Nanova et al. 2008, HEPData ins781382, with statistical errors).
# First gamma p -> K0 pi0 Sigma+ (Table 13, the paper's Fig. 13), without
# K*0 Sigma+ above 1.85 GeV (sigma_Sigma - sigma_SigmaK*, the paper's Sec. 6.2
# and the counts of its Table 1). Then gamma p -> K*0 Sigma+ (Table 12). A third
# of the K*0 decay into K0 pi0.
CBELSA_K0PI0 = [
    (1.4, 1.5, 0.085, 0.034),
    (1.5, 1.7, 0.0975, 0.0224),
    (1.7, 1.85, 0.1511, 0.0294),
    (1.85, 2.0, 0.1734, 0.0445),
    (2.0, 2.15, 0.2743, 0.0457),
    (2.15, 2.3, 0.2774, 0.0703),
    (2.3, 2.5, 0.2496, 0.051),
]
CBELSA_KSTAR = [
    (1.85, 2.0, 0.2648, 0.0576),
    (2.0, 2.15, 0.4414, 0.0883),
    (2.15, 2.3, 0.5301, 0.0846),
    (2.3, 2.5, 0.5192, 0.0762),
]
# The whole final state K0 pi0 Sigma+ adds the errors as independent. Above
# 1.85 GeV, Tables 13 and 12 are anti-correlated, so this overstates the error.
# The script does not use the error there.
# Isospin gives the share of the K*0 that decay into K0 pi0.
K0PI0 = 1 / 3
CBELSA_K0 = [
    (
        lo,
        hi,
        s
        + sum(
            k * K0PI0 for l2, h2, k, _ in CBELSA_KSTAR if (l2, h2) == (lo, hi)
        ),
        math.hypot(
            e,
            sum(
                ek * K0PI0
                for l2, h2, _, ek in CBELSA_KSTAR
                if (l2, h2) == (lo, hi)
            ),
        ),
    )
    for lo, hi, s, e in CBELSA_K0PI0
]
# ABBHHM (Erbe et al. 1969), Fig. 29, read off to about 0.02 mub. On its own
# tick marks, the Lambda K0 pi+ panel puts its threshold arrow at
# 1.17-1.19 GeV. The true threshold is 1.168 GeV.
ABB_LK0PIP = [
    (1.2, 1.7, 0.74, 0.34),
    (1.7, 2.0, 1.43, 0.59),
    (2.0, 3.5, 0.80, 0.26),
    (3.5, 5.8, 0.22, 0.14),
]
ABB_LKPPIPPIM = [
    (1.45, 2.0, 0.03, 0.035),
    (2.0, 2.5, 0.36, 0.14),
    (2.5, 3.0, 0.29, 0.15),
    (3.0, 3.5, 0.47, 0.125),
    (3.5, 5.8, 0.27, 0.09),
]
# ABBHHM, Table V: gamma p -> p K+ K-
ABB_PKK = [
    (1.58, 2.0, 0.21, 0.07),
    (2.0, 2.5, 0.47, 0.12),
    (2.5, 3.0, 0.54, 0.14),
    (3.0, 3.5, 1.06, 0.23),
    (3.5, 4.0, 0.64, 0.19),
    (4.0, 4.5, 0.97, 0.26),
    (4.5, 5.0, 1.11, 0.30),
    (5.0, 5.8, 0.92, 0.26),
]


def three_body(e, r, lam):
    """This sum is for protons at the photon energy e < 1.5 GeV. The
    sources are SAPHIR (K+ Sigma+- pi-+), CBELSA/TAPS (K0 pi0 Sigma+) and
    ABBHHM's value for 1.2-1.7 GeV (K0 Lambda pi+ = lam(e))."""
    k0s = step(CBELSA_K0, e)
    return (
        step(SAPHIR_SP_MEAN, e) + step(SAPHIR_SM, e) + k0s + r * lam(e),
        2 * k0s + lam(e),
    )


lo, hi, sig, err = ABB_LK0PIP[0]
# The form `late` is zero below the threshold of Sigma+(1385) K0. Most of the
# reaction goes through that channel there (the paper's Table VII:
# 0.68 +- 0.48 mub for 1.42-2.0 GeV).
flat = lambda e: sig if lo <= e < hi else 0.0
late = lambda e: (
    sig * math.log(hi / lo) / math.log(hi / E_Y1385)
    if E_Y1385 <= e < hi
    else 0.0
)
print(
    "  measured three-body production on protons, mean over"
    f" {START:g}-{M2[1]:g} GeV [mub]. K0 Lambda pi+ = {sig:.2f}"
    f" +- {err:.2f} mub for"
)
print(
    f"  {lo}-{hi} GeV (ABBHHM), taken as constant over that bin or as zero"
    f" below the Sigma(1385) K threshold, {E_Y1385:.2f} GeV;"
)
print("  K+ Lambda pi0 = 0.5 ... 1 x K0 Lambda pi+:")

kp_vals, k0_vals = (
    [
        mean(lambda e: three_body(e, r, lam)[i], START, M2[1], 1)
        for lam in (late, flat)
        for r in (0.5, 1.0)
    ]
    for i in (0, 1)
)
m2_mid = [0.5 * (min(v) + max(v)) for v in (kp_vals, k0_vals)]
print(
    "    the middle with the weight 1/E, which the code takes:"
    f" K+ {min(kp_vals):.3f}-{max(kp_vals):.3f}, middle {m2_mid[0]:.3f}"
    f" ({m2_mid[0] / SIG3[2]:.4f} per interaction of {SIG3[2]:g} mub);"
    f" K0 {min(k0_vals):.3f}-{max(k0_vals):.3f}, middle {m2_mid[1]:.3f}"
    f" ({m2_mid[1] / SIG3[2]:.4f}); together {sum(m2_mid):.3f}"
)
m2_want = [round(x / SIG3[2], 4) for x in m2_mid] + [0.0, 0.0]
m2_have = next(r[3:7] for r in MPI if int(r[0]) == 1)
m2_same = all(abs(w - h) < 5e-5 for w, h in zip(m2_want, m2_have))
print(
    f"    per interaction (K+, K0, K-, anti-K0): {fmt(m2_want, 4)}; the code"
    f" {fmt(m2_have, 4)}" + (" (the same)" if m2_same else " (DIFFERENT)")
)

print(f"\n== M3 ({M3_STEPS[0][0]:g}-{M3_STEPS[-1][1]:g} GeV)")
# The visibility is the branching ratio into charged particles over ABBHHM's
# correction for decays outside the bubble chamber or too close to the vertex.
# The branching ratios are Lambda -> p pi- (the code's,
# physics/decay/short_lived.mojo) and K0_S -> pi+ pi- (as in kaons/README.md,
# where a K0 is a K0_S half the time).
# V_KCH is an estimate: few K+- decay in the chamber.
LAMBDA_MODES = code_short_lived()["Lambda"]
# The code renormalizes the table to its sum.
BR_LAMBDA = float(
    sum(md["br"] for md in LAMBDA_MODES if md["fs"] == key(["p", "pi-"]))
    / sum(md["br"] for md in LAMBDA_MODES)
)
BR_K0_PIPI = (
    float(derivation.numeric_neutral()(1.0, 0.0))
    * kaon_decays.branching_ratios()["K0S"][r"$\pi^+\pi^-$"]
)
V_LAM = BR_LAMBDA / 1.08
V_K0 = BR_K0_PIPI / 1.11
V_SIGP, V_SIGM, V_KCH = 1 / 1.24, 1 / 1.11, 0.05


def vis(*p):
    q = 1.0
    for x in p:
        q *= 1.0 - x
    return 1.0 - q


# ABBHHM, Table VI. The events are those with a visible decay (column B, with
# the ambiguous ones apportioned). p K+ K- and p K+ K- pi+ pi- include the
# events without a visible decay (107 and 20), which ABBHHM found by
# kinematics and ionization. (Sigma0, Lambda) is ABBHHM's brace of Sigma0 over
# Lambda (either hyperon).
TABLE_VI = [
    ("Lambda K+", 186, (1, 0, 0, 0), vis(V_LAM), "2"),
    ("Sigma+ K0", 18, (0, 1, 0, 0), vis(V_SIGP, V_K0), "2"),
    ("Sigma0 K+", 102, (1, 0, 0, 0), vis(V_LAM), "2"),
    ("p K+ K-", 5 + 107, (1, 0, 1, 0), 1.0, "KK"),
    ("p K0 anti-K0 (pi0 ...)", 31, (0, 1, 0, 1), vis(V_K0, V_K0), "KK"),
    ("Lambda K0 pi+", 122, (0, 1, 0, 0), vis(V_LAM, V_K0), "Y"),
    ("Sigma+ K+ pi-", 54, (1, 0, 0, 0), vis(V_SIGP), "Y"),
    ("Sigma0 K0 pi+", 16, (0, 1, 0, 0), vis(V_LAM, V_K0), "Y"),
    ("Sigma- K+ pi+", 34, (1, 0, 0, 0), vis(V_SIGM), "Y"),
    ("n K+ anti-K0 (pi0 ...)", 23, (1, 0, 0, 1), vis(V_K0, V_KCH), "KK"),
    ("Sigma+ K0 pi0 (pi0 ...)", 18, (0, 1, 0, 0), vis(V_SIGP, V_K0), "Y"),
    ("(Sigma0, Lambda) K+ pi0 (pi0 ...)", 173, (1, 0, 0, 0), vis(V_LAM), "Y"),
    ("p K+ anti-K0 pi-", 8, (1, 0, 0, 1), vis(V_K0, V_KCH), "KK"),
    ("p K0 K- pi+", 19, (0, 1, 1, 0), vis(V_K0, V_KCH), "KK"),
    ("Lambda K+ pi+ pi-", 38, (1, 0, 0, 0), vis(V_LAM), "Y"),
    ("Sigma+ K0 pi+ pi-", 13, (0, 1, 0, 0), vis(V_SIGP, V_K0), "Y"),
    ("Sigma0 K+ pi+ pi-", 6, (1, 0, 0, 0), vis(V_LAM), "Y"),
    ("Sigma- K0 pi+ pi+", 10, (0, 1, 0, 0), vis(V_SIGM, V_K0), "Y"),
    ("p K0 anti-K0 pi0 (pi0 ...)", 5, (0, 1, 0, 1), vis(V_K0, V_K0), "KK"),
    # An event of this reaction is visible only when a K+- decays in the
    # chamber.
    ("n K+ K- pi+ (pi0 ...)", 7, (1, 0, 1, 0), vis(V_KCH, V_KCH), "KK?"),
    ("n K0 anti-K0 pi+ (pi0 ...)", 12, (0, 1, 0, 1), vis(V_K0, V_K0), "KK"),
    ("Sigma+ K+ pi- pi0 (pi0 ...)", 31, (1, 0, 0, 0), vis(V_SIGP), "Y"),
    (
        "(Sigma0, Lambda) K0 pi+ pi0 (pi0 ...)",
        107,
        (0, 1, 0, 0),
        vis(V_LAM, V_K0),
        "Y",
    ),
    ("Sigma- K+ pi+ pi0 (pi0 ...)", 13, (1, 0, 0, 0), vis(V_SIGM), "Y"),
    # The paper prints Xi- K+ anti-K0 pi+, which violates strangeness.
    ("Xi- K+ K0 pi+ (pi0 ...)", 1, (1, 1, 0, 0), 0.95, "Y"),
    ("p K+ K- pi+ pi-", 5 + 20, (1, 0, 1, 0), 1.0, "KK"),
    ("Lambda K0 pi+ pi+ pi-", 7, (0, 1, 0, 0), vis(V_LAM, V_K0), "Y"),
    ("Sigma- K+ pi+ pi+ pi-", 1, (1, 0, 0, 0), vis(V_SIGM), "Y"),
    ("p K+ anti-K0 pi- pi0 (pi0 ...)", 4, (1, 0, 0, 1), vis(V_K0, V_KCH), "KK"),
    ("p K0 anti-K0 pi+ pi- (pi0 ...)", 18, (0, 1, 0, 1), vis(V_K0, V_K0), "KK"),
    ("p K0 K- pi+ pi0 (pi0 ...)", 5, (0, 1, 1, 0), vis(V_K0, V_KCH), "KK"),
    ("n K+ anti-K0 pi+ pi- (pi0 ...)", 6, (1, 0, 0, 1), vis(V_K0, V_KCH), "KK"),
    ("n K0 K- pi+ pi+ (pi0 ...)", 3, (0, 1, 1, 0), vis(V_K0, V_KCH), "KK"),
    (
        "Sigma+ K0 pi+ pi- pi0 (pi0 ...)",
        19,
        (0, 1, 0, 0),
        vis(V_SIGP, V_K0),
        "Y",
    ),
    (
        "(Sigma0, Lambda) K+ pi+ pi- pi0 (pi0 ...)",
        23,
        (1, 0, 0, 0),
        vis(V_LAM),
        "Y",
    ),
    (
        "(Sigma0, Lambda) K0 pi+ pi+ pi- pi0 (pi0 ...)",
        21,
        (0, 1, 0, 0),
        vis(V_LAM, V_K0),
        "Y",
    ),
    (
        "Sigma- K0 pi+ pi+ pi0 (pi0 ...)",
        13,
        (0, 1, 0, 0),
        vis(V_SIGM, V_K0),
        "Y",
    ),
    (
        "p K+ K- pi+ pi- pi0 (pi0 ...)",
        2,
        (1, 0, 1, 0),
        vis(V_KCH, V_KCH),
        "KK?",
    ),
    (
        "n K0 anti-K0 pi+ pi+ pi- (pi0 ...)",
        1,
        (0, 1, 0, 1),
        vis(V_K0, V_K0),
        "KK",
    ),
    (
        "Sigma+ K0 pi+ pi+ pi- pi- (pi0 ...)",
        5,
        (0, 1, 0, 0),
        vis(V_SIGP, V_K0),
        "Y",
    ),
]
# These are the sums of the paper's table.
assert sum(n for _, n, _, _, _ in TABLE_VI) == 1185 + 107 + 20
CLASSES = ("2", "Y", "KK", "KK?")
seen = {c: sum(n for _, n, _, _, cls in TABLE_VI if cls == c) for c in CLASSES}
made = {
    c: sum(n / v for _, n, _, v, cls in TABLE_VI if cls == c) for c in CLASSES
}
kaons = {
    c: [
        sum(n / v * k[i] for _, n, k, v, cls in TABLE_VI if cls == c)
        for i in range(4)
    ]
    for c in CLASSES
}
corrected = lambda *names: sum(
    n / v for nm, n, _, v, _ in TABLE_VI if nm in names
)
print(
    f"  ABBHHM, Table VI: {sum(seen.values())} events: two-body {seen['2']},"
    f" with a hyperon and further particles {seen['Y']}, with K anti-K"
    f" {seen['KK'] + seen['KK?']} ({seen['KK?']} of them in two reactions"
    " seen only when a K+- decays)"
)
print(
    f"    corrected for the decays that are not seen: {made['2']:.0f},"
    f" {made['Y']:.0f} and {made['KK']:.0f} (+ {made['KK?']:.0f} for those"
    " two reactions)"
)
ln2 = sum((r[6] + r[7]) * math.log(r[1] / r[0]) for r in KY)
per_event = ln2 / made["2"]
print(
    "    int sigma dE/E of the code's two-body steps (protons):"
    f" {ln2:.2f} mub, so {1 / per_event:.0f} events per mub"
)
data_Y = per_event * made["Y"]
m_Y = lambda e: hyp(multi(e))
print(
    f"    int sigma dE/E up to {ABB_TOP:g} GeV, with a hyperon and further"
    f" particles: {data_Y:.2f} mub"
)
LAMBDA_OR_SIGMA0 = ("Lambda", "Sigma0", "(Sigma0, Lambda)")
lam, sgp, sgm = (
    sum(
        n / v
        for nm, n, _, v, cls in TABLE_VI
        if cls == "Y" and nm.startswith(h)
    )
    for h in (LAMBDA_OR_SIGMA0, "Sigma+", "Sigma-")
)
fl, fp, fm = (x / (lam + sgp + sgm) for x in (lam, sgp, sgm))
print(
    "    hyperons of the events with further particles: Lambda or Sigma0"
    f" {fl:.2f}, Sigma+ {fp:.2f}, Sigma- {fm:.2f}"
)
V_Y = fl * V_LAM + fp * V_SIGP + fm * V_SIGM

print("  the two steps of M3 from ABBHHM [mub]:")
(LO1, LO2), (HI1, HI2) = M3_STEPS
L_LO, L_HI = math.log(LO2 / LO1), math.log(ABB_TOP / HI1)
step_mean = lambda table, a, b: (
    lnint(lambda e: step(table, e), a, b) / math.log(b / a)
)
# The lower step counts only the K anti-K events without further particles,
# because those with a pion start at 1.8 GeV.
THREE = ("p K+ K-", "p K0 anti-K0 (pi0 ...)", "n K+ anti-K0 (pi0 ...)")
kk_lo = step_mean(ABB_PKK, LO1, LO2) * corrected(*THREE) / corrected("p K+ K-")
kk_hi = [
    step_mean(ABB_PKK, HI1, HI2) * x / corrected("p K+ K-")
    for x in (made["KK"], made["KK"] + made["KK?"])
]
# The lower step with a hyperon leaves out the reactions with three pions (from
# 1.7-1.9 GeV on). SAPHIR's Sigma+- K+ pi-+ cover the step in ten bins, and
# ABBHHM's cover it in two.
MEASURED = (ABB_LK0PIP, SAPHIR_SP_MEAN, SAPHIR_SM, ABB_LKPPIPPIM, CBELSA_K0)
TWO_PIONS = (
    "Sigma+ K0 pi+ pi-",
    "Sigma0 K+ pi+ pi-",
    "Sigma- K0 pi+ pi+",
    "Sigma+ K+ pi- pi0 (pi0 ...)",
    "(Sigma0, Lambda) K0 pi+ pi0 (pi0 ...)",
    "Sigma- K+ pi+ pi0 (pi0 ...)",
)
assert all(
    any(nm == name and cls == "Y" for nm, _, _, _, cls in TABLE_VI)
    for name in TWO_PIONS
)
y_meas = sum(step_mean(t, LO1, LO2) for t in MEASURED)
STEP_LO, STEP_HI = f"{LO1:g}-{LO2:g} GeV", f"{HI1:g}-{HI2:g} GeV"
partners = [
    r * step_mean(ABB_LK0PIP, LO1, LO2) + 2 * step_mean(CBELSA_K0, LO1, LO2)
    for r in (0.5, 1.0)
]
two_pions = (
    step_mean(ABB_LKPPIPPIM, LO1, LO2)
    * corrected(*TWO_PIONS)
    / corrected("Lambda K+ pi+ pi-")
)
y_lo = [y_meas + x + two_pions for x in partners]
y_hi = lambda lower: (data_Y - lnint(m_Y, *M2) - lower * L_LO) / L_HI
print(
    f"    {STEP_LO}, with a hyperon and further particles: {y_meas:.1f} in the"
    f" measured reactions, + {partners[0]:.1f}-{partners[1]:.1f} for their"
    f" three-body partners, + {two_pions:.1f} for the other reactions with"
    f" two pions: {y_lo[0]:.1f}-{y_lo[1]:.1f}"
)
print(f"    {STEP_LO}, with K anti-K: {kk_lo:.2f}")
print(
    f"    {STEP_HI}, with a hyperon and further particles"
    f" (the rest of the events up to {ABB_TOP:g} GeV):"
    f" {y_hi(y_lo[1]):.1f}-{y_hi(y_lo[0]):.1f}"
)
print(f"    {STEP_HI}, with K anti-K: {kk_hi[0]:.1f}-{kk_hi[1]:.1f}")
k_y = [kaons["Y"][i] / made["Y"] for i in range(4)]
k_three = [
    sum(n / v * k[i] for nm, n, k, v, _ in TABLE_VI if nm in THREE)
    / corrected(*THREE)
    for i in range(4)
]
k_kk = [
    [kaons["KK"][i] / made["KK"] for i in range(4)],
    [
        (kaons["KK"][i] + kaons["KK?"][i]) / (made["KK"] + made["KK?"])
        for i in range(4)
    ],
]
print(
    f"    kaons per event: with a hyperon K+ {k_y[0]:.2f}, K0 {k_y[1]:.2f};"
    f" with K anti-K: K+ {k_kk[0][0]:.2f}, K0 {k_kk[0][1]:.2f},"
    f" K- {k_kk[0][2]:.2f}, anti-K0 {k_kk[0][3]:.2f}"
    f" (without further particles: {fmt(k_three)})"
)


# strange_20gev.py takes these K0 shares by hyperon for 20 GeV.
def k0_share_of(prefixes, classes=("Y",)):
    k0 = sum(
        n / v * k[1]
        for nm, n, k, v, cls in TABLE_VI
        if cls in classes and nm.startswith(prefixes)
    )
    kk = sum(
        n / v * (k[0] + k[1])
        for nm, n, k, v, cls in TABLE_VI
        if cls in classes and nm.startswith(prefixes)
    )
    return k0 / kk


k0_by_hyperon = {
    "Lambda or Sigma0": k0_share_of(LAMBDA_OR_SIGMA0),
    "Sigma+": k0_share_of("Sigma+"),
    "Sigma-": k0_share_of("Sigma-"),
}
print(
    "    K0 among the kaons of the events with a hyperon and further"
    " particles: "
    + ", ".join(f"with {h} {v:.2f}" for h, v in k0_by_hyperon.items())
)
# strange_20gev.py gives the shares of these events to two decimals.
pair_share = lambda k, i: k[i] / (k[i - 1] + k[i])
for name, value in (
    ("LAMBDA_SHARE_ABBHHM", fl),
    ("K0_SHARE_LAMBDA", k0_by_hyperon["Lambda or Sigma0"]),
    ("K0_SHARE_SIGMA_PLUS", k0_by_hyperon["Sigma+"]),
    ("K0_SHARE_SIGMA_MINUS", k0_by_hyperon["Sigma-"]),
    ("K0_SHARE", pair_share(k_kk[0], 1)),
    ("K0_SHARE_ALL", pair_share(k_kk[1], 1)),
):
    assert f"{getattr(g20, name)}" == f"{value:.2f}", (
        name,
        value,
        getattr(g20, name),
    )
assert [f"{v}" for v in g20.ANTI_K0_SHARE_RANGE] == [
    f"{v:.2f}" for v in sorted(pair_share(k, 3) for k in k_kk)
]
y_mid = 0.5 * (y_lo[0] + y_lo[1])
mid_lo = [y_mid * k_y[i] + kk_lo * k_three[i] for i in range(4)]
mid_hi = [
    y_hi(y_mid) * k_y[i] + 0.5 * (kk_hi[0] * k_kk[0][i] + kk_hi[1] * k_kk[1][i])
    for i in range(4)
]
print(
    "    ABBHHM's steps, the middle of the ranges [mub] (per interaction,"
    f" of {SIG3[4]:g} mub):"
)
for label, d in ((STEP_LO, mid_lo), (STEP_HI, mid_hi)):
    print(
        f"      {label}: "
        + ", ".join(
            f"{name} {x:.2f} ({x / SIG3[4]:.4f})" for x, name in zip(d, SPECIES)
        )
        + f"; with a hyperon {hyp(d):.2f}, with K anti-K {kkbar(d):.2f}"
    )

# SLAC: (E [GeV], events with a visible decay of a strange particle [mub],
# error)
SLAC = [(1.44, 4.4, 0.9), (2.8, 8.1, 0.5), (4.7, 8.7, 0.4), (9.3, 9.8, 0.4)]
print(
    "  the probability of a visible decay: Lambda -> p pi-"
    f" {V_LAM:.2f}, K0 -> pi+ pi- {V_K0:.2f}, Sigma+ {V_SIGP:.2f}, Sigma-"
    f" {V_SIGM:.2f}, K+- {V_KCH}; a hyperon of the events with further"
    f" particles {V_Y:.2f}"
)


def code_visible(e, mf=multi, v=None):
    v_lam, v_k0, v_sigp, v_sigm, v_kch = v or (
        V_LAM,
        V_K0,
        V_SIGP,
        V_SIGM,
        V_KCH,
    )
    v_y = fl * v_lam + fp * v_sigp + fm * v_sigm
    tb = two_body(e)
    kp, k0, km, k0b = mf(e)
    f0 = k0 / (kp + k0) if kp + k0 else 0.0
    v2 = tb[0] * v_lam + tb[1] * vis(v_sigp, v_k0)
    vy = (kp + k0 - km - k0b) * (
        (1 - f0) * vis(v_y, v_kch) + f0 * vis(v_y, v_k0)
    )
    vkk = km * ((1 - f0) * vis(v_kch, v_kch) + f0 * vis(v_k0, v_kch)) + k0b * (
        (1 - f0) * vis(v_k0, v_kch) + f0 * vis(v_k0, v_k0)
    )
    return v2, vy, vkk


E_THR = threshold(MP, MKP, MLAM)
PTS = [(E_THR, 0.0)] + [(e, v) for e, v, _ in SLAC]


def slac_visible(e):
    for (e1, v1), (e2, v2) in zip(PTS[:-1], PTS[1:]):
        if e1 <= e <= e2:
            return v1 + (v2 - v1) * math.log(e / e1) / math.log(e2 / e1)
    return 0.0


# DESY's events with a visible decay (V or kink) of a strange particle
# (Struczinski et al. 1976, Table 2, p. 52), normalized to a fit of the
# published total cross sections. They are lower limits, because they have no
# correction for decays outside the visible volume or within the vertex
# resolution (p. 51). With no decay lost, the visibilities are the branching
# ratios alone (K+- still 0.05).
DESY_VISIBLE = [
    (1.6, 1.9, 5.2, 0.6),
    (1.9, 2.1, 5.9, 0.7),
    (2.1, 2.3, 5.9, 0.7),
    (2.3, 2.6, 6.9, 0.6),
    (2.6, 3.25, 6.5, 0.5),
    (3.25, 4.0, 9.1, 0.8),
    (4.0, 5.0, 8.4, 0.8),
    (5.0, 6.3, 8.7, 0.9),
]
V_NO_LOSS = (BR_LAMBDA, BR_K0_PIPI, 1.0, 1.0, V_KCH)


def abbhhm_multi(e):
    return (
        tuple(mid_lo)
        if LO1 <= e < LO2
        else tuple(mid_hi)
        if HI1 <= e < HI2
        else multi(e)
    )


def step_factor(measured, parts, v=None):
    two = sum(
        lnint(lambda e: code_visible(e, abbhhm_multi, v)[0], lo, hi)
        for lo, hi in parts
    )
    many = sum(
        lnint(lambda e: sum(code_visible(e, abbhhm_multi, v)[1:]), lo, hi)
        for lo, hi in parts
    )
    return (measured - two) / many


print(
    "  the factors on the multi-pion kaons of ABBHHM's steps of M3 from the"
    " three experiments, and the code's steps:"
)
same = True
for (a, b), mid in zip(M3_STEPS, (mid_lo, mid_hi)):
    f_slac = step_factor(lnint(slac_visible, a, b), [(a, b)])
    cover = [
        (max(lo, a), min(hi, b), val)
        for lo, hi, val, _ in DESY_VISIBLE
        if min(hi, b) > max(lo, a)
    ]
    measured = sum(val * math.log(hi / lo) for lo, hi, val in cover)
    f_desy, f_floor = (
        step_factor(measured, [(lo, hi) for lo, hi, _ in cover], v)
        for v in (None, V_NO_LOSS)
    )
    span = (min(1.0, f_slac, f_desy), max(1.0, f_slac, f_desy))
    f = round(max(0.5 * sum(span), f_floor), 2)
    want = [round(x * f / SIG3[4], 4) for x in mid]
    have = next(r[3:7] for r in MPI if int(r[0]) == 2 and r[1] == a)
    ok = all(abs(w - h) < 5e-5 for w, h in zip(want, have))
    same &= ok
    print(
        f"    {a}-{b} GeV: ABBHHM 1, SLAC {f_slac:.2f}, DESY {f_desy:.2f}"
        f" (at least {f_floor:.2f}); the middle {0.5 * sum(span):.2f}:"
        f" the code takes {f:.2f}: {fmt(want, 4)} per interaction; the code"
        f" {fmt(have, 4)}" + (" (the same)" if ok else " (DIFFERENT)")
    )
assert m2_same and same
