"""The program prints am3_mojo's number_split at each position x
(tests/unit/test_fixes.py).

Arguments: the bin width dlnE, then the positions x in bins."""

from std.sys import argv

from am3_mojo.utils.specfun import number_split


def main() raises:
    var args = argv()
    var dlnE = Float64(String(args[1]))
    for k in range(2, len(args)):
        var s = number_split(Float64(String(args[k])), dlnE)
        print(s[0], s[1])
