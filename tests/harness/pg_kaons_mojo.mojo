"""The program prints am3_mojo's kaon production channels (the two-body steps
gamma N -> K Y and the multi-pion types' kaons). Then it prints AM3's 14
multi-pion entries (tests/unit/test_added_processes.py)."""

from am3_mojo.physics.proton_gamma.kaons import pg_kaon_channels
from am3_mojo.physics.proton_gamma.pion_tables import IT3kai, IT3sig


def main():
    for ch in pg_kaon_channels():
        var line = String(ch.emin, " ", ch.emax)
        for s in range(4):
            line += String(" ", ch.chi_p[s])
        for s in range(4):
            line += String(" ", ch.chi_n[s])
        for s in range(4):
            line += String(" ", ch.mp[s])
        for s in range(4):
            line += String(" ", ch.mn[s])
        line += String(" ", ch.sigma, " ", ch.mtype)
        print(line)
    for it in range(14):
        print("pi", IT3sig(it), IT3kai(it))
