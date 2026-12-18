"""This script times the kernel set-up of one scenario with one implementation,
as time_scenario.py counts it. Run it in its own process.

usage: python tests/support/setup_scenario.py --impl IMPL --scenario NAME
       [--kinds K]
It prints one JSON line: {"seconds": s}. With --kinds, the build must be a
counting build (src/am3_mojo/utils/count.mojo). The line is then
{"operations": [...]}: the operations of the set-up, for its first K kinds.
"""

import argparse, json, os, sys

import numpy as np

sys.path.insert(1, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from support.cli import whole_number
from support.output import silenced
from support.paths import new_am3
from support.scenarios import SCENARIOS
from support.time_scenario import Timed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--impl", required=True)
    ap.add_argument("--scenario", required=True)
    ap.add_argument("--kinds", type=whole_number)
    a = ap.parse_args()
    obj = new_am3(a.impl)
    if a.kinds:
        # While the profiler is off, a counting build gives the operations of
        # the process so far in the first slots.
        obj = Timed(obj, lambda: np.array(obj.get_profiled_times()[: a.kinds]))
    else:
        obj = Timed(obj)
    with silenced():
        next(SCENARIOS[a.scenario](obj, n_steps=1, every=1))
    if a.kinds:
        print(json.dumps({"operations": obj.t_init.tolist()}))
    else:
        print(json.dumps({"seconds": obj.t_init}))


if __name__ == "__main__":
    main()
