"""The program prints am3_mojo's tables of the Dalitz decay pi0 -> e+ e- gamma
(tests/unit/test_added_processes.py).

Argument: the grid step (default 0.1)."""

from std.sys import argv
from am3_mojo.physics.decay.pion_dalitz import dalitz_tables
from am3_mojo.utils.buffers import zeros


def main() raises:
    var args = argv()
    var dlnE = 0.1
    if len(args) > 1:
        dlnE = Float64(String(args[1]))
    var K = 400
    var Fg = zeros(K)
    var Fe = zeros(K)
    var Fz = zeros(K)
    dalitz_tables(dlnE, Fg, Fe, Fz)
    print(K)
    for v in Fg:
        print(v)
    for v in Fe:
        print(v)
    for v in Fz:
        print(v)
