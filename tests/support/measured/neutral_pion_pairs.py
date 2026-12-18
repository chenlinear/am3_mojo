"""Two-photon production of neutral pion pairs, gamma gamma -> pi0 pi0: the
measured cross sections at |cos theta*| < 0.8 that the photon-photon page
compares with its model (tests/literature_checks/gamma_gamma/README.md,
"Neutral pion pairs").

The values are not those of the HEPData records. They are the markers of the
right panel of Fig. 9 of Kłusek-Gawenda & Szczurek (2013, arXiv:1302.4204v2).
The file sig_W_sum_pi0pi0.eps of the TeX source draws the measured points at
integer device coordinates. tests/literature_checks/gamma_gamma/
gamma_gamma.py reads the same markers from the local copy of the source in
knowledge/papers/ (git-ignored) and compares them with this file.

Each row is (W, x, y). W [GeV] is the center of the bin of the pi0 pi0 mass
(the two-photon cm energy). x and y are the device coordinates of the marker.
The major ticks of the figure put W = 0 at x = 340 and 1 GeV at every 302
units, so a marker lies within one unit (0.0033 GeV) of 340 + 302 W. The frame
spans y = 328 (0.01 nb) to y = 2080 (1000 nb) on a logarithmic scale, so one
unit of y is 0.66 % of the cross section.

MARSISKE  Marsiske et al. 1990 (Crystal Ball), Phys. Rev. D 41, 3324: bins of
          0.05 GeV. The figure draws them as blue circles.
UEHARA    Uehara et al. 2009 (Belle), Phys. Rev. D 79, 052009: bins of 0.02
          GeV up to 1.8 GeV, 0.04 GeV up to 2.4 GeV and 0.1 GeV above, without
          the region of the chi_c0 and chi_c2 (3.3 to 3.6 GeV). The figure
          draws them as orange squares.

This file holds no errors, because the figure draws error bars only where
they are longer than the marker. `trapezoid` gives the integrals of the page's
table.
"""

import numpy as np

X_ZERO, X_PER_GEV = 340, 302
Y_LOW, Y_HIGH = 328, 2080  # 0.01 nb and 1000 nb
LOG_LOW, LOG_HIGH = -2, 3

MARSISKE = (
    (0.275, 423, 1232),
    (0.325, 438, 1232),
    (0.375, 453, 1349),
    (0.425, 469, 1372),
    (0.475, 484, 1358),
    (0.525, 499, 1375),
    (0.575, 514, 1356),
    (0.625, 529, 1408),
    (0.675, 544, 1373),
    (0.725, 559, 1336),
    (0.775, 574, 1365),
    (0.825, 589, 1332),
    (0.875, 604, 1406),
    (0.925, 620, 1497),
    (0.975, 635, 1529),
    (1.025, 650, 1538),
    (1.075, 665, 1572),
    (1.125, 680, 1615),
    (1.175, 695, 1727),
    (1.225, 710, 1765),
    (1.275, 725, 1774),
    (1.325, 740, 1733),
    (1.375, 755, 1629),
    (1.425, 771, 1617),
    (1.475, 786, 1577),
    (1.525, 801, 1432),
    (1.575, 816, 1419),
    (1.625, 831, 1459),
    (1.675, 846, 1457),
    (1.775, 876, 1448),
    (1.825, 891, 1498),
    (1.925, 922, 1408),
)

UEHARA = (
    (0.73, 561, 1331),
    (0.75, 567, 1311),
    (0.77, 573, 1311),
    (0.79, 579, 1319),
    (0.81, 585, 1334),
    (0.83, 591, 1345),
    (0.85, 597, 1354),
    (0.87, 603, 1371),
    (0.89, 609, 1394),
    (0.91, 615, 1404),
    (0.93, 621, 1435),
    (0.95, 627, 1491),
    (0.97, 633, 1536),
    (0.99, 639, 1538),
    (1.01, 645, 1511),
    (1.03, 651, 1500),
    (1.05, 657, 1517),
    (1.07, 663, 1538),
    (1.09, 669, 1559),
    (1.11, 675, 1585),
    (1.13, 681, 1618),
    (1.15, 688, 1651),
    (1.17, 694, 1685),
    (1.19, 700, 1720),
    (1.21, 706, 1752),
    (1.23, 712, 1777),
    (1.25, 718, 1792),
    (1.27, 724, 1794),
    (1.29, 730, 1783),
    (1.31, 736, 1761),
    (1.33, 742, 1731),
    (1.35, 748, 1697),
    (1.37, 754, 1662),
    (1.39, 760, 1630),
    (1.41, 766, 1602),
    (1.43, 772, 1577),
    (1.45, 778, 1553),
    (1.47, 784, 1529),
    (1.49, 790, 1499),
    (1.51, 796, 1462),
    (1.53, 802, 1427),
    (1.55, 808, 1408),
    (1.57, 814, 1408),
    (1.59, 820, 1412),
    (1.61, 826, 1412),
    (1.63, 832, 1406),
    (1.65, 839, 1398),
    (1.67, 845, 1393),
    (1.69, 851, 1389),
    (1.71, 857, 1380),
    (1.73, 863, 1364),
    (1.75, 869, 1346),
    (1.77, 875, 1335),
    (1.79, 881, 1332),
    (1.82, 890, 1323),
    (1.86, 902, 1317),
    (1.90, 914, 1314),
    (1.94, 926, 1309),
    (1.98, 938, 1295),
    (2.02, 950, 1270),
    (2.06, 962, 1233),
    (2.10, 974, 1188),
    (2.14, 987, 1144),
    (2.18, 999, 1109),
    (2.22, 1011, 1089),
    (2.26, 1023, 1079),
    (2.30, 1035, 1072),
    (2.34, 1047, 1063),
    (2.38, 1059, 1049),
    (2.45, 1080, 1031),
    (2.55, 1110, 988),
    (2.65, 1141, 954),
    (2.75, 1171, 907),
    (2.85, 1201, 869),
    (2.95, 1231, 832),
    (3.05, 1261, 801),
    (3.15, 1292, 768),
    (3.25, 1322, 755),
    (3.65, 1443, 576),
    (3.75, 1473, 561),
    (3.85, 1503, 535),
    (3.95, 1533, 505),
    (4.05, 1563, 505),
)

SETS = (
    ("Marsiske et al. 1990 (Crystal Ball)", "circles", MARSISKE),
    ("Uehara et al. 2009 (Belle)", "squares", UEHARA),
)


def sigma(y):
    y = np.asarray(y, float)
    return 10.0 ** (
        LOG_LOW + (y - Y_LOW) * (LOG_HIGH - LOG_LOW) / (Y_HIGH - Y_LOW)
    )


def points(rows):
    a = np.array(rows, dtype=float)
    return a[:, 0], sigma(a[:, 2])


def trapezoid(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    return float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(x)))
