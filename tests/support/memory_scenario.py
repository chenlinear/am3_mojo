"""This script measures the memory of one scenario with one implementation. Run
it in its own process.

usage: python tests/support/memory_scenario.py --impl IMPL --scenario NAME
It prints one JSON line, in bytes:
{"process": ..., "peak": ..., "held": ...}

`held` is the memory that a simulation holds when its run ends. The allocator
of the Mojo runtime gives no figures, and it keeps the memory that a simulation
frees. So the script keeps the first simulation and runs EXTRA more. Each one
takes the memory that the set-up of the one before freed, and the process grows
by the memory that one simulation holds.
"""

import argparse, gc, json, os, resource, sys

sys.path.insert(1, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from support.output import silenced
from support.paths import load, new_am3
from support.scenarios import SCENARIOS

EXTRA = 2


def peak_rss():
    gc.collect()
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # The result is in bytes. Linux reports KiB.
    return rss if sys.platform == "darwin" else rss * 1024


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--impl", required=True)
    ap.add_argument("--scenario", required=True)
    a = ap.parse_args()
    load(a.impl)
    peaks, kept = [peak_rss()], []
    for _ in range(1 + EXTRA):
        obj = new_am3(a.impl)
        with silenced():
            for checkpoint in SCENARIOS[a.scenario](obj):
                pass
        del checkpoint
        kept.append(obj)
        peaks.append(peak_rss())
    print(
        json.dumps(
            dict(
                process=peaks[0],
                peak=peaks[1],
                held=(peaks[-1] - peaks[1]) / EXTRA,
            )
        )
    )


if __name__ == "__main__":
    main()
