"""Triplet pair production gamma + e- -> e- + e- + e+ at lowest order in QED,
from the full matrix element.

The code keeps four-vectors in light-cone components (p+, p-, px, py), with
p+- = E +- pz and the photon along +z. In these components, small invariants
(p.k = p- k+/2, momentum transfers) never come from cancellations. The spinors
are Lepage-Brodsky light-front spinors in the chiral representation, whose
components are bounded by sqrt(p+) or m/sqrt(p+).

For an ultra-relativistic incoming electron in the lab, the lab energy fraction
of a product is the invariant x = (p.k)/(p1.k) = p-/m (independent of the
photon direction).
"""

import numpy as np


# ------------------------------------------------------------------------------
# light-cone four-vectors
# ------------------------------------------------------------------------------
def dot(a, b):
    return (
        0.5 * (a[..., 0] * b[..., 1] + a[..., 1] * b[..., 0])
        - a[..., 2] * b[..., 2]
        - a[..., 3] * b[..., 3]
    )


def onshell(plus, px, py, m=1.0):
    return np.stack([plus, (m * m + px * px + py * py) / plus, px, py], axis=-1)


# ------------------------------------------------------------------------------
# Dirac algebra, chiral representation, spinor index order (L1, L2, R1, R2)
# ------------------------------------------------------------------------------
def slash(a):
    ap, am, ax, ay = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    cm = ax - 1j * ay
    cp = ax + 1j * ay
    S = np.zeros(a.shape[:-1] + (4, 4), dtype=complex)
    S[..., 0, 2], S[..., 0, 3], S[..., 1, 2], S[..., 1, 3] = am, -cm, -cp, ap
    S[..., 2, 0], S[..., 2, 1], S[..., 3, 0], S[..., 3, 1] = ap, cm, cp, am
    return S


def u_spinors(p, m=1.0):
    sp = np.sqrt(p[..., 0])
    pc = p[..., 2] + 1j * p[..., 3]
    zero = np.zeros_like(pc)
    up = (
        np.stack([m + zero, zero, p[..., 0] + zero, pc], axis=-1)
        / sp[..., None]
    )
    um = (
        np.stack([-np.conj(pc), p[..., 0] + zero, zero, m + zero], axis=-1)
        / sp[..., None]
    )
    return np.stack([up, um], axis=-2)


def v_spinors(p, m=1.0):
    """u(p, s) with m -> -m satisfies (pslash + m) v = 0."""
    return u_spinors(p, -m)


def bar(u):
    c = np.conj(u)
    return np.concatenate([c[..., 2:4], c[..., 0:2]], axis=-1)


def current(ub, w):
    uR1, uR2, uL1, uL2 = ub[..., 0], ub[..., 1], ub[..., 2], ub[..., 3]
    wL1, wL2, wR1, wR2 = w[..., 0], w[..., 1], w[..., 2], w[..., 3]
    Jp = 2.0 * (uL2 * wL2 + uR1 * wR1)
    Jm = 2.0 * (uL1 * wL1 + uR2 * wR2)
    Jx = -(uL1 * wL2 + uL2 * wL1) + (uR1 * wR2 + uR2 * wR1)
    Jy = -(-1j * uL1 * wL2 + 1j * uL2 * wL1) + (
        -1j * uR1 * wR2 + 1j * uR2 * wR1
    )
    return np.stack([Jp, Jm, Jx, Jy], axis=-1)


ID4 = np.eye(4, dtype=complex)


# ------------------------------------------------------------------------------
# matrix element
# ------------------------------------------------------------------------------
def amplitude_sq_fast(p1, k, p2, p3, p4, d):
    """The function takes the invariants and the light-cone differences of the
    propagator numerators from `d`, where they are accurate."""
    N = p1.shape[0]
    u1 = u_spinors(p1)
    u2 = u_spinors(p2)
    u3 = u_spinors(p3)
    v4 = v_spinors(p4)
    b2, b3 = bar(u2), bar(u3)
    e1 = np.zeros((N, 4))
    e1[:, 2] = 1.0
    e2 = np.zeros((N, 4))
    e2[:, 3] = 1.0
    P1k = slash(p1 + k) + ID4
    P3k = slash(d["p3mk"]) + ID4
    K4 = slash(d["kmp4"]) + ID4
    P2k = slash(d["p2mk"]) + ID4
    D1 = (2.0 * d["kp1"])[:, None, None]
    D3 = (-2.0 * d["kp3"])[:, None, None]
    D4 = (-2.0 * d["kp4"])[:, None, None]
    D2 = (-2.0 * d["kp2"])[:, None, None]

    def cur(bA, w):
        return current(bA[:, :, None, :], w[:, None, :, :])

    J21, J31 = cur(b2, u1), cur(b3, u1)
    J34, J24 = cur(b3, v4), cur(b2, v4)
    S21, S31, S34, S24 = slash(J21), slash(J31), slash(J34), slash(J24)
    total = np.zeros(N)
    for eps in (e1, e2):
        E = slash(eps)
        EP3, EP2 = E @ P3k / D3, E @ P2k / D2
        K4E, P1E = K4 @ E / D4, P1k @ E / D1
        XB23 = EP3[:, None, None] @ S21 + S21 @ K4E[:, None, None]
        XA23 = S34 @ P1E[:, None, None] + EP2[:, None, None] @ S34
        XB32 = EP2[:, None, None] @ S31 + S31 @ K4E[:, None, None]
        XA32 = S24 @ P1E[:, None, None] + EP3[:, None, None] @ S24
        mB23 = (
            np.einsum("nci,nbaij,ndj->nabcd", b3, XB23, v4)
            / d["t23"][:, None, None, None, None]
        )
        mA23 = (
            np.einsum("nbi,ncdij,naj->nabcd", b2, XA23, u1)
            / d["s34"][:, None, None, None, None]
        )
        mB32 = (
            np.einsum("nbi,ncaij,ndj->nabcd", b2, XB32, v4)
            / d["t32"][:, None, None, None, None]
        )
        mA32 = (
            np.einsum("nci,nbdij,naj->nabcd", b3, XA32, u1)
            / d["s24"][:, None, None, None, None]
        )
        amp = mB23 + mA23 - mB32 - mA32
        total += np.sum(amp.real**2 + amp.imag**2, axis=(1, 2, 3, 4))
    return total
