"""The total cross section of gamma gamma -> hadrons: the 52 measured points
that the Particle Data Group lists in rpp2022-gammagamma_hadrons.dat
(https://pdg.lbl.gov/2026/hadronic-xsections/). The page on hadrons from two
photons compares the fit of the PDG with them
(tests/literature_checks/gamma_gamma_hadrons/README.md). Its derivation module
compares this file with the local copy of the PDG's file in knowledge/papers/
(git-ignored).

Each row is (W, sigma, random, systematic, reference). W [GeV] is the total
energy of the two photons in their center-of-momentum frame, sigma [nb] is the
cross section, and random [nb] is its statistical error. systematic holds the
upper and the lower systematic error [%]. The references are:
BARU92       Baru et al. 1992, Z. Phys. C 53, 219
BERGER84     Berger et al. 1984, Phys. Lett. B 149, 421
BINTINGER85  Bintinger et al. 1985, Phys. Rev. Lett. 54, 763
AIHARA90     Aihara et al. 1990, Phys. Rev. D 41, 2667
L3_97        Acciarri et al. 1997, Phys. Lett. B 408, 450
OPAL00       Abbiendi et al. 2000, Eur. Phys. J. C 14, 199
L3_01        Acciarri et al. 2001, Phys. Lett. B 519, 33
"""

import numpy as np

ROWS = (
    (1.5, 606, 100, (10, 10), "BARU92"),
    (1.75, 627, 160, (0, 0), "BERGER84"),
    (2, 352, 49, (9.9, 9.9), "BARU92"),
    (2.5, 355, 41, (0, 0), "BINTINGER85"),
    (2.5, 471, 12, (23, 23), "AIHARA90"),
    (2.5, 356, 42, (9.3, 9.3), "BARU92"),
    (2.5, 489, 54, (0, 0), "BERGER84"),
    (3, 260, 37, (8.5, 8.5), "BARU92"),
    (3.5, 352, 59, (12, 12), "BARU92"),
    (3.5, 312, 43, (0, 0), "BINTINGER85"),
    (3.5, 479, 16, (21, 21), "AIHARA90"),
    (3.5, 369, 62, (0, 0), "BERGER84"),
    (4, 214, 64, (13, 13), "BARU92"),
    (4.5, 415, 56, (17, 17), "BINTINGER85"),
    (5, 408, 16, (21, 21), "AIHARA90"),
    (5, 293, 56, (0, 0), "BERGER84"),
    (5.5, 445, 65, (17, 17), "BINTINGER85"),
    (6, 340, 4.6, (12, 12), "L3_97"),
    (6.5, 352, 67, (17, 17), "BINTINGER85"),
    (6.7, 397.2, 0.5, (11, 11), "L3_01"),
    (7, 218, 66, (0, 0), "BERGER84"),
    (7, 331, 24, (21, 21), "AIHARA90"),
    (7.5, 398, 83, (17, 17), "BINTINGER85"),
    (8, 327, 4.4, (11, 11), "L3_97"),
    (8.5, 320, 77, (17, 17), "BINTINGER85"),
    (9, 254, 100, (0, 0), "BERGER84"),
    (9, 391, 24, (21, 21), "AIHARA90"),
    (9.5, 544, 110, (17, 17), "BINTINGER85"),
    (10.5, 264, 88, (17, 17), "BINTINGER85"),
    (11, 310, 3.3, (8.5, 8.5), "L3_97"),
    (12, 349, 100, (23, 23), "BINTINGER85"),
    (12.3, 365.2, 0.4, (7.3, 7.3), "L3_01"),
    (14, 322, 97, (23, 23), "BINTINGER85"),
    (15, 303, 3.8, (28, 28), "L3_97"),
    (15, 362, 3, (12, 12), "OPAL00"),
    (17.5, 310, 95, (23, 23), "BINTINGER85"),
    (20, 303, 3.8, (8.6, 8.6), "L3_97"),
    (22.7, 354.4, 0.5, (7.2, 7.2), "L3_01"),
    (27, 310, 4.4, (9.5, 9.5), "L3_97"),
    (27.5, 372, 3, (13, 13), "OPAL00"),
    (35, 329, 6, (9.7, 9.7), "L3_97"),
    (37.8, 374.8, 0.8, (8.8, 8.8), "L3_01"),
    (43, 345, 7.9, (11, 11), "L3_97"),
    (45, 414, 4, (12, 12), "OPAL00"),
    (51, 364, 10, (12, 12), "L3_97"),
    (54.8, 411.5, 1.1, (10, 10), "L3_01"),
    (65, 373, 9.5, (13, 13), "L3_97"),
    (67.5, 439, 5, (12, 12), "OPAL00"),
    (80.2, 470.3, 1.4, (12, 12), "L3_01"),
    (95, 464, 7, (18, 15), "OPAL00"),
    (120.4, 572, 3.3, (19, 19), "L3_01"),
    (158.7, 734.1, 8.7, (31, 31), "L3_01"),
)


def points():
    W, sigma, random = np.array([row[:3] for row in ROWS]).T
    systematic = np.array([max(row[3]) for row in ROWS]) / 100.0 * sigma
    return W, sigma, np.hypot(random, systematic)
