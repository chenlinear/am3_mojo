"""Photo-hadronic kaons, kaons/README.md "Kaons in multi-pion production": the
strange particles measured at 20 GeV, from which the kaons of type M4
(5-50 GeV) follow. The SLAC Hybrid Facility Photon Collaboration measured them
(Abe et al. 1985, Phys. Rev. D 32, 2869: cross sections, and Abe et al. 1984,
Phys. Rev. D 29, 1877: K0_S distributions). The data module
tests/support/measured/strange_20gev.py holds these data and computes the two
steps of M4 from them. tests/unit/test_added_processes.py compares the code's
steps with them.

The script compares the values of the data module with the HEPData records
ins213727 (the cross sections of 1985) and ins190724 (the K0_S distributions
of 1984 in x, z and pT^2). Without knowledge/HEPData, it compares nothing."""

import os, sys

import numpy as np

sys.path.insert(
    1, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
)
from support.measured import strange_20gev as g20
from support.paths import load_derivation

L = load_derivation("latex")
hepdata = L.hepdata

print(
    "The values of tests/support/measured/strange_20gev.py against the"
    " HEPData records:"
)
rec84, rec85 = hepdata("ins190724"), hepdata("ins213727")
assert not L.HEPDATA.is_dir() or (rec84 is not None and rec85 is not None), (
    "knowledge/HEPData lacks the records ins190724 and ins213727"
)
if rec84 is None or rec85 is None:
    print(
        "  (not checked: knowledge/HEPData does not have the records"
        " ins190724 and ins213727)"
    )
else:

    def same(name, table, values, edges):
        rows = np.array(rec84[table][0][2], float)
        ok = np.allclose(
            rows[:, 3], values, rtol=1e-9, atol=1e-12
        ) and np.allclose(list(rows[:, 1]) + [rows[-1, 2]], edges)
        print(
            f"  Abe et al. 1984, {name}: {'the same' if ok else 'DIFFERENT'}"
            f" ({len(rows)} values)"
        )
        return ok

    ok = same(
        "K0_S in x (Table III; HEPData Table 1)",
        "Table1",
        g20.F_K0S,
        g20.X_EDGES,
    )
    ok &= same(
        "K0_S in z (Table V; HEPData Table 4)",
        "Table4",
        g20.DNDZ_K0S,
        g20.Z_EDGES,
    )
    ok &= same(
        "K0_S in pT^2 (Table VI; HEPData Table 7)",
        "Table7",
        g20.DSDPT2_K0S,
        g20.PT2_EDGES,
    )
    want = {
        "GAMMA P --> KS X": g20.K0S,
        "GAMMA P --> LAMBDA X": g20.LAMBDA,
        "GAMMA P --> LAMBDABAR X": g20.ANTI_LAMBDA,
        "GAMMA P --> XI- X": g20.XI_MINUS,
        "GAMMA P --> XIBAR+ X": g20.ANTI_XI_PLUS,
        "GAMMA P --> SIGMA0 X": g20.SIGMA0,
        "GAMMA P --> SIGMA(1385P13)+ X": g20.SIGMA1385_PLUS,
        "GAMMA P --> SIGMA(1385P13)- X": g20.SIGMA1385_MINUS,
    }
    got = {r: rows[0] for r, _, rows in rec85["Table1"]}
    ok85 = all(
        abs(float(got[r][3]) - v) < 1e-9 and abs(float(got[r][4]) - e) < 1e-9
        for r, (v, e) in want.items()
    )
    ok85 &= got["GAMMA P --> OMEGA- X"][3] == "<%g" % g20.OMEGA_MINUS_LIMIT
    print(
        f"  Abe et al. 1985, the {len(got)} cross sections (HEPData Table 1):"
        f" {'the same' if ok85 else 'DIFFERENT'}"
    )
    assert ok and ok85
