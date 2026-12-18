"""Pions of photons on protons, gamma p -> pi+- X, in the hemisphere of the
photon: the invariant cross sections that Boyarski et al. (1976, Phys. Rev. D
14, 1733) measured at a photon energy of 18 GeV on hydrogen. The page on
hadrons from two photons takes their fit to these data
(tests/literature_checks/gamma_gamma_hadrons/README.md).

The rows are those of Tables IV (pi+) and V (pi-) of the preprint
SLAC-PUB-1694 (pp. 75 and 76), a scan. The characters that its text layer
gives for the cross sections have errors, so the numbers here come from the
picture. Both tables have the same kinematic points. Where one of them prints
an angle that differs in the last digit, the row has that of Table IV.

Each row is (theta, p, plus, minus). theta [deg] and p [GeV/c] are the angle
and the momentum of the pion in the laboratory frame. plus and minus are the
cross sections E d^3 sigma/dp^3 [microbarn/GeV^2] of the pi+ and the pi-, each
with its random and its systematic error.
"""

import numpy as np

K = 18.0  # the photon energy [GeV]

ROWS = (
    (1.485, 4.159, (80.8, 1.7, 3.7), (73.2, 1.6, 3.1)),
    (1.485, 6.390, (59.1, 2.8, 1.6), (58.1, 2.6, 1.5)),
    (2.983, 4.248, (74.5, 1.6, 3.1), (68.7, 1.3, 2.6)),
    (1.485, 9.415, (42.9, 0.8, 1.0), (42.3, 1.0, 1.0)),
    (1.485, 11.790, (30.8, 0.4, 0.8), (28.1, 0.4, 0.7)),
    (2.985, 6.390, (44.0, 2.2, 1.1), (38.8, 2.2, 1.0)),
    (4.485, 4.405, (49.1, 1.3, 1.9), (44.5, 1.3, 1.6)),
    (1.485, 14.309, (14.6, 0.1, 0.4), (12.6, 0.1, 0.4)),
    (2.985, 9.616, (14.7, 0.4, 0.4), (12.8, 0.3, 0.3)),
    (4.485, 6.363, (18.3, 0.6, 0.5), (15.1, 0.7, 0.4)),
    (5.985, 4.773, (21.1, 0.4, 0.7), (18.9, 0.3, 0.6)),
    (7.985, 3.583, (24.9, 0.9, 1.2), (21.5, 0.7, 0.9)),
    (9.985, 2.869, (22.8, 1.1, 1.5), (22.9, 0.9, 1.2)),
    (2.985, 11.990, (5.62, 0.19, 0.15), (4.34, 0.15, 0.12)),
    (7.985, 5.142, (5.76, 0.11, 0.19), (4.90, 0.09, 0.15)),
    (2.985, 14.615, (1.57, 0.04, 0.05), (0.975, 0.024, 0.031)),
    (4.485, 9.971, (2.88, 0.06, 0.08), (2.14, 0.05, 0.06)),
    (17.985, 2.902, (1.33, 0.08, 0.09), (1.19, 0.05, 0.08)),
    (3.832, 14.900, (0.422, 0.007, 0.014), (0.217, 0.005, 0.007)),
    (4.485, 12.736, (0.578, 0.023, 0.017), (0.369, 0.009, 0.011)),
    (4.967, 11.504, (0.710, 0.019, 0.020), (0.497, 0.013, 0.014)),
    (5.985, 9.557, (0.731, 0.024, 0.020), (0.622, 0.019, 0.017)),
    (6.802, 8.414, (0.846, 0.033, 0.023), (0.725, 0.027, 0.019)),
    (7.985, 7.175, (0.855, 0.013, 0.024), (0.748, 0.020, 0.021)),
    (9.985, 5.749, (0.841, 0.023, 0.027), (0.791, 0.020, 0.023)),
    (11.985, 4.800, (0.733, 0.041, 0.028), (0.735, 0.030, 0.025)),
    (14.984, 3.854, (0.803, 0.045, 0.037), (0.707, 0.039, 0.031)),
    (17.984, 3.226, (0.734, 0.028, 0.043), (0.661, 0.020, 0.041)),
    (20.987, 2.780, (0.757, 0.055, 0.053), (0.614, 0.051, 0.049)),
    (4.485, 15.154, (0.102, 0.002, 0.004), (0.0512, 0.0013, 0.0018)),
    (10.762, 6.408, (0.241, 0.012, 0.007), (0.216, 0.009, 0.006)),
    (17.986, 3.873, (0.207, 0.010, 0.012), (0.179, 0.010, 0.010)),
    (5.985, 13.190, (3.64e-2, 1.6e-3, 1.2e-3), (2.76e-2, 1.4e-3, 9e-4)),
    (11.539, 6.980, (5.85e-2, 3.8e-3, 1.7e-3), (6.21e-2, 3.7e-3, 1.8e-3)),
    (17.987, 4.520, (5.10e-2, 6.4e-3, 2.5e-3), (4.52e-2, 5.9e-3, 2.2e-3)),
    (7.986, 11.486, (1.19e-2, 5e-4, 4e-4), (1.01e-2, 5e-4, 3e-4)),
    (9.986, 9.204, (1.80e-2, 1.2e-3, 5e-4), (1.44e-2, 1.3e-3, 4e-4)),
    (11.985, 7.686, (1.76e-2, 1.0e-3, 5e-4), (1.54e-2, 9e-4, 5e-4)),
    (14.984, 6.172, (1.85e-2, 2.1e-3, 6e-4), (1.37e-2, 2.1e-3, 4e-4)),
    (17.987, 5.168, (1.52e-2, 1.9e-3, 6e-4), (1.30e-2, 1.4e-3, 5e-4)),
    (20.985, 4.455, (1.25e-2, 2.2e-3, 7e-4), (5.99e-3, 2.57e-3, 3.5e-4)),
    (12.702, 8.166, (4.67e-3, 4.6e-4, 1.4e-4), (3.80e-3, 5.5e-4, 1.1e-4)),
    (13.148, 8.773, (1.38e-3, 1.8e-4, 5e-5), (1.33e-3, 1.6e-4, 4e-5)),
    (17.987, 6.462, (7.82e-4, 2.89e-4, 2.9e-5), (7.18e-4, 3.04e-4, 2.5e-5)),
)


def points(charge, m_p, m_pi):
    theta, p = np.array([row[:2] for row in ROWS]).T
    value = np.array([row[2 if charge == "plus" else 3] for row in ROWS]).T
    s = m_p**2 + 2.0 * m_p * K
    along, across = p * np.cos(np.radians(theta)), p * np.sin(np.radians(theta))
    energy = np.sqrt(p**2 + m_pi**2)
    # The cm frame moves with the velocity K/(K + m_p).
    boosted = ((K + m_p) * along - K * energy) / np.sqrt(s)
    return s, boosted, across, *value
