"""The program prints am3_mojo's kaon or charm decay kernels for the grid step
dlnE (tests/unit/test_added_processes.py: kaon 0.1 200, charm 0.1 400).

Arguments: kaon|charm dlnE K."""

from std.sys import argv

from am3_mojo.physics.decay.charm import charm_decay_tables
from am3_mojo.physics.decay.kaons import kaon_decay_tables
from am3_mojo.utils.buffers import Vec


def main() raises:
    var args = argv()
    var dlnE = Float64(String(args[2]))
    var kmax = Int(String(args[3]))
    var T: List[Vec]
    if args[1] == "kaon":
        T = kaon_decay_tables(dlnE, kmax)
    else:
        T = charm_decay_tables(dlnE, kmax)
    for v in T:
        for x in v:
            print(x)
